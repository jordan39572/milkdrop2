#include "engine/preset/milk_preset.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_map>

namespace md::preset {

namespace {

std::string Trim(std::string_view s) {
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n')) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n')) {
        --end;
    }
    return std::string(s.substr(start, end - start));
}

std::string TrimRightCrLf(std::string_view s) {
    size_t end = s.size();
    while (end > 0 && (s[end - 1] == '\r' || s[end - 1] == '\n')) --end;
    return std::string(s.substr(0, end));
}

float ParseFloat(const std::string& v, float fallback) {
    if (v.empty()) return fallback;
    char* end = nullptr;
    const float f = std::strtof(v.c_str(), &end);
    return (end != v.c_str()) ? f : fallback;
}

int ParseInt(const std::string& v, int fallback) {
    if (v.empty()) return fallback;
    char* end = nullptr;
    const long i = std::strtol(v.c_str(), &end, 10);
    return (end != v.c_str()) ? static_cast<int>(i) : fallback;
}

bool ParseBool(const std::string& v, bool fallback) {
    if (v.empty()) return fallback;
    return ParseInt(v, fallback ? 1 : 0) != 0;
}

// Parses numbered key prefix like "per_frame_12" -> index 12
bool MatchIndexedPrefix(const std::string& key, std::string_view prefix, int& out_idx) {
    if (key.size() <= prefix.size()) return false;
    if (key.compare(0, prefix.size(), prefix) != 0) return false;
    for (size_t i = prefix.size(); i < key.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(key[i]))) return false;
    }
    out_idx = std::atoi(key.c_str() + prefix.size());
    return out_idx >= 1;
}

std::string JoinCodeLines(const std::map<int, std::string>& lines, bool strip_backtick) {
    std::string out;
    bool has_non_ws = false;
    for (const auto& [idx, raw] : lines) {
        std::string line = raw;
        if (strip_backtick && !line.empty() && line[0] == '`') {
            line.erase(line.begin());
        }
        for (char c : line) {
            if (!std::isspace(static_cast<unsigned char>(c))) {
                has_non_ws = true;
                break;
            }
        }
        out += line;
        out += '\n';
    }
    return has_non_ws ? out : std::string{};
}

}  // namespace

bool LoadMilkPresetFromFile(const std::filesystem::path& path, MilkPreset& out, std::string* out_error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (out_error) *out_error = "Unable to open preset file: " + path.string();
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    out.source_path = path;
    std::string name = path.stem().string();
    return ParseMilkPresetFromString(ss.str(), name, out, out_error);
}

bool ParseMilkPresetFromString(const std::string& content, const std::string& preset_name,
                               MilkPreset& out, std::string* out_error) {
    out = MilkPreset{};
    out.name = preset_name;

    std::unordered_map<std::string, std::string> kv;
    std::map<int, std::string> pf_init_lines;
    std::map<int, std::string> pf_lines;
    std::map<int, std::string> pp_lines;
    std::map<int, std::string> warp_lines;
    std::map<int, std::string> comp_lines;

    std::array<std::map<int, std::string>, kMaxCustomWaves> wave_init_lines;
    std::array<std::map<int, std::string>, kMaxCustomWaves> wave_pf_lines;
    std::array<std::map<int, std::string>, kMaxCustomWaves> wave_pp_lines;
    std::array<std::map<int, std::string>, kMaxCustomShapes> shape_init_lines;
    std::array<std::map<int, std::string>, kMaxCustomShapes> shape_pf_lines;

    std::istringstream iss(content);
    std::string line;
    bool saw_any_kv = false;

    while (std::getline(iss, line)) {
        line = TrimRightCrLf(line);
        if (line.empty()) continue;

        // Strip UTF-8 BOM on first line if present
        if (line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }

        if (line[0] == '[') continue;  // [preset00]

        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;

        const std::string key = Trim(std::string_view(line).substr(0, eq));
        const std::string val = line.substr(eq + 1);
        if (key.empty()) continue;
        saw_any_kv = true;

        int idx = 0;
        if (MatchIndexedPrefix(key, "per_frame_init_", idx)) {
            pf_init_lines[idx] = val;
        } else if (MatchIndexedPrefix(key, "per_frame_", idx)) {
            pf_lines[idx] = val;
        } else if (MatchIndexedPrefix(key, "per_pixel_", idx)) {
            pp_lines[idx] = val;
        } else if (MatchIndexedPrefix(key, "warp_", idx)) {
            warp_lines[idx] = val;
        } else if (MatchIndexedPrefix(key, "comp_", idx)) {
            comp_lines[idx] = val;
        } else if (key.size() > 6 && key.compare(0, 5, "wave_") == 0 &&
                   key[5] >= '0' && key[5] < ('0' + kMaxCustomWaves) && key[6] == '_') {
            const int w = key[5] - '0';
            const std::string rest = key.substr(7);
            if (MatchIndexedPrefix(rest, "init", idx)) wave_init_lines[w][idx] = val;
            else if (MatchIndexedPrefix(rest, "per_frame", idx)) wave_pf_lines[w][idx] = val;
            else if (MatchIndexedPrefix(rest, "per_point", idx)) wave_pp_lines[w][idx] = val;
        } else if (key.size() > 7 && key.compare(0, 6, "shape_") == 0 &&
                   key[6] >= '0' && key[6] < ('0' + kMaxCustomShapes) && key[7] == '_') {
            const int s = key[6] - '0';
            const std::string rest = key.substr(8);
            if (MatchIndexedPrefix(rest, "init", idx)) shape_init_lines[s][idx] = val;
            else if (MatchIndexedPrefix(rest, "per_frame", idx)) shape_pf_lines[s][idx] = val;
        } else {
            kv[key] = Trim(val);
        }
    }

    if (!saw_any_kv) {
        if (out_error) *out_error = "Preset file contains no key=value entries.";
        return false;
    }

    auto get_f = [&](const char* k, float def) {
        auto it = kv.find(k);
        return (it != kv.end()) ? ParseFloat(it->second, def) : def;
    };
    auto get_i = [&](const char* k, int def) {
        auto it = kv.find(k);
        return (it != kv.end()) ? ParseInt(it->second, def) : def;
    };
    auto get_b = [&](const char* k, bool def) {
        auto it = kv.find(k);
        return (it != kv.end()) ? ParseBool(it->second, def) : def;
    };

    out.preset_version = get_i("MILKDROP_PRESET_VERSION", 100);
    out.ps_version = get_i("PSVERSION", 0);
    out.warp_ps_version = get_i("PSVERSION_WARP", out.ps_version);
    out.comp_ps_version = get_i("PSVERSION_COMP", out.ps_version);
    out.rating = get_f("fRating", 3.0f);

    out.gamma_adj = get_f("fGammaAdj", 2.0f);
    out.video_echo_zoom = get_f("fVideoEchoZoom", 2.0f);
    out.video_echo_alpha = get_f("fVideoEchoAlpha", 0.0f);
    out.video_echo_orientation = get_i("nVideoEchoOrientation", 0);
    out.decay = get_f("fDecay", 0.98f);

    out.wave_mode = get_i("nWaveMode", 0);
    out.additive_waves = get_b("bAdditiveWaves", false);
    out.wave_dots = get_b("bWaveDots", false);
    out.wave_thick = get_b("bWaveThick", false);
    out.mod_wave_alpha_by_volume = get_b("bModWaveAlphaByVolume", false);
    out.maximize_wave_color = get_b("bMaximizeWaveColor", true);
    out.tex_wrap = get_b("bTexWrap", true);
    out.darken_center = get_b("bDarkenCenter", false);
    out.red_blue_stereo = get_b("bRedBlueStereo", false);
    out.brighten = get_b("bBrighten", false);
    out.darken = get_b("bDarken", false);
    out.solarize = get_b("bSolarize", false);
    out.invert = get_b("bInvert", false);

    out.wave_alpha = get_f("fWaveAlpha", 0.8f);
    out.wave_scale = get_f("fWaveScale", 1.0f);
    out.wave_smoothing = get_f("fWaveSmoothing", 0.75f);
    out.wave_param = get_f("fWaveParam", 0.0f);
    out.mod_wave_alpha_start = get_f("fModWaveAlphaStart", 0.75f);
    out.mod_wave_alpha_end = get_f("fModWaveAlphaEnd", 0.95f);
    out.warp_anim_speed = get_f("fWarpAnimSpeed", 1.0f);
    out.warp_scale = get_f("fWarpScale", 1.0f);
    out.zoom_exponent = get_f("fZoomExponent", 1.0f);
    out.shader = get_f("fShader", 0.0f);

    out.zoom = get_f("zoom", 1.0f);
    out.rot = get_f("rot", 0.0f);
    out.cx = get_f("cx", 0.5f);
    out.cy = get_f("cy", 0.5f);
    out.dx = get_f("dx", 0.0f);
    out.dy = get_f("dy", 0.0f);
    out.warp = get_f("warp", 1.0f);
    out.sx = get_f("sx", 1.0f);
    out.sy = get_f("sy", 1.0f);

    out.wave_r = get_f("wave_r", 1.0f);
    out.wave_g = get_f("wave_g", 1.0f);
    out.wave_b = get_f("wave_b", 1.0f);
    out.wave_x = get_f("wave_x", 0.5f);
    out.wave_y = get_f("wave_y", 0.5f);

    out.ob_size = get_f("ob_size", 0.01f);
    out.ob_r = get_f("ob_r", 0.0f);
    out.ob_g = get_f("ob_g", 0.0f);
    out.ob_b = get_f("ob_b", 0.0f);
    out.ob_a = get_f("ob_a", 0.0f);

    out.ib_size = get_f("ib_size", 0.01f);
    out.ib_r = get_f("ib_r", 0.25f);
    out.ib_g = get_f("ib_g", 0.25f);
    out.ib_b = get_f("ib_b", 0.25f);
    out.ib_a = get_f("ib_a", 0.0f);

    out.mv_x = get_f("nMotionVectorsX", 12.0f);
    out.mv_y = get_f("nMotionVectorsY", 9.0f);
    out.mv_dx = get_f("mv_dx", 0.0f);
    out.mv_dy = get_f("mv_dy", 0.0f);
    out.mv_l = get_f("mv_l", 0.9f);
    out.mv_r = get_f("mv_r", 1.0f);
    out.mv_g = get_f("mv_g", 1.0f);
    out.mv_b = get_f("mv_b", 1.0f);
    out.mv_a = get_f("mv_a", 0.0f);

    out.blur1_min = get_f("b1n", 0.0f);
    out.blur2_min = get_f("b2n", 0.0f);
    out.blur3_min = get_f("b3n", 0.0f);
    out.blur1_max = get_f("b1x", 1.0f);
    out.blur2_max = get_f("b2x", 1.0f);
    out.blur3_max = get_f("b3x", 1.0f);
    out.blur1_edge_darken = get_f("b1ed", 0.25f);

    // Custom waves 0..3
    for (int i = 0; i < kMaxCustomWaves; ++i) {
        auto& w = out.waves[i];
        const std::string p = "wavecode_" + std::to_string(i) + "_";
        w.enabled = get_b((p + "enabled").c_str(), false);
        w.samples = std::clamp(get_i((p + "samples").c_str(), 512), 2, 512);
        w.sep = std::clamp(get_i((p + "sep").c_str(), 0), 0, 256);
        w.spectrum = get_b((p + "bSpectrum").c_str(), false);
        w.use_dots = get_b((p + "bUseDots").c_str(), false);
        w.draw_thick = get_b((p + "bDrawThick").c_str(), false);
        w.additive = get_b((p + "bAdditive").c_str(), false);
        w.scaling = get_f((p + "scaling").c_str(), 1.0f);
        w.smoothing = get_f((p + "smoothing").c_str(), 0.5f);
        w.r = get_f((p + "r").c_str(), 1.0f);
        w.g = get_f((p + "g").c_str(), 1.0f);
        w.b = get_f((p + "b").c_str(), 1.0f);
        w.a = get_f((p + "a").c_str(), 1.0f);

        w.init_code = JoinCodeLines(wave_init_lines[i], false);
        w.per_frame_code = JoinCodeLines(wave_pf_lines[i], false);
        w.per_point_code = JoinCodeLines(wave_pp_lines[i], false);
    }

    // Custom shapes 0..3
    for (int i = 0; i < kMaxCustomShapes; ++i) {
        auto& s = out.shapes[i];
        const std::string p = "shapecode_" + std::to_string(i) + "_";
        s.enabled = get_b((p + "enabled").c_str(), false);
        s.sides = std::clamp(get_i((p + "sides").c_str(), 4), 3, 100);
        s.additive = get_b((p + "additive").c_str(), false);
        s.thick_outline = get_b((p + "thickOutline").c_str(), false);
        s.textured = get_b((p + "textured").c_str(), false);
        s.num_inst = std::clamp(get_i((p + "num_inst").c_str(), 1), 1, 1024);
        s.x = get_f((p + "x").c_str(), 0.5f);
        s.y = get_f((p + "y").c_str(), 0.5f);
        s.rad = get_f((p + "rad").c_str(), 0.1f);
        s.ang = get_f((p + "ang").c_str(), 0.0f);
        s.tex_ang = get_f((p + "tex_ang").c_str(), 0.0f);
        s.tex_zoom = get_f((p + "tex_zoom").c_str(), 1.0f);
        s.r = get_f((p + "r").c_str(), 1.0f);
        s.g = get_f((p + "g").c_str(), 0.0f);
        s.b = get_f((p + "b").c_str(), 0.0f);
        s.a = get_f((p + "a").c_str(), 1.0f);
        s.r2 = get_f((p + "r2").c_str(), 0.0f);
        s.g2 = get_f((p + "g2").c_str(), 1.0f);
        s.b2 = get_f((p + "b2").c_str(), 0.0f);
        s.a2 = get_f((p + "a2").c_str(), 0.0f);
        s.border_r = get_f((p + "border_r").c_str(), 1.0f);
        s.border_g = get_f((p + "border_g").c_str(), 1.0f);
        s.border_b = get_f((p + "border_b").c_str(), 1.0f);
        s.border_a = get_f((p + "border_a").c_str(), 0.1f);

        s.init_code = JoinCodeLines(shape_init_lines[i], false);
        s.per_frame_code = JoinCodeLines(shape_pf_lines[i], false);
    }

    out.per_frame_init_code = JoinCodeLines(pf_init_lines, false);
    out.per_frame_code = JoinCodeLines(pf_lines, false);
    out.per_pixel_code = JoinCodeLines(pp_lines, false);
    out.warp_shader_code = JoinCodeLines(warp_lines, true);
    out.comp_shader_code = JoinCodeLines(comp_lines, true);

    return true;
}

}  // namespace md::preset
