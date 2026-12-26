#include "engine/preset/eel_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>

// Required host mutex hooks for projectm-eval global memory
namespace {
std::mutex g_projectm_eval_mutex;
}  // namespace

extern "C" void projectm_eval_memory_host_lock_mutex() {
    g_projectm_eval_mutex.lock();
}

extern "C" void projectm_eval_memory_host_unlock_mutex() {
    g_projectm_eval_mutex.unlock();
}

namespace md::preset {

namespace {

float SafeFloat(double v, float fallback = 0.0f) {
    return std::isfinite(v) ? static_cast<float>(v) : fallback;
}

}  // namespace

PresetEelRuntime::PresetEelRuntime() = default;

PresetEelRuntime::~PresetEelRuntime() {
    Shutdown();
}

void PresetEelRuntime::RegisterCommonVars(projectm_eval_context* ctx, CommonAudioVars& out) {
    auto reg = [&](const char* name) { return projectm_eval_context_register_variable(ctx, name); };
    out.time = reg("time");
    out.fps = reg("fps");
    out.frame = reg("frame");
    out.progress = reg("progress");
    out.bass = reg("bass");
    out.mid = reg("mid");
    out.treb = reg("treb");
    out.bass_att = reg("bass_att");
    out.mid_att = reg("mid_att");
    out.treb_att = reg("treb_att");

    // Next-gen MilkDrop Next audio extensions
    out.kick = reg("kick");
    out.snare = reg("snare");
    out.hihat = reg("hihat");
    out.sub_bass = reg("sub_bass");
    out.onset = reg("onset");
    out.bpm = reg("bpm");
    out.beat_phase = reg("beat_phase");
    out.bar_phase = reg("bar_phase");
    out.is_drop = reg("is_drop");
    out.buildup = reg("buildup");
    out.stereo_width = reg("stereo_width");
    out.stereo_pan = reg("stereo_pan");
    out.stem_drums = reg("stem_drums");
    out.stem_bass = reg("stem_bass");
    out.stem_vocals = reg("stem_vocals");
    out.stem_other = reg("stem_other");

    for (int i = 0; i < kNumQVars; ++i) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "q%d", i + 1);
        out.q[i] = reg(buf);
    }
}

void PresetEelRuntime::PopulateCommonVars(CommonAudioVars& dst, const md::audio::AudioFrame& audio,
                                          float time, float fps, uint32_t frame, float progress) {
    *dst.time = time;
    *dst.fps = fps;
    *dst.frame = static_cast<double>(frame);
    *dst.progress = progress;
    *dst.bass = audio.bass;
    *dst.mid = audio.mid;
    *dst.treb = audio.treb;
    *dst.bass_att = audio.bass_att;
    *dst.mid_att = audio.mid_att;
    *dst.treb_att = audio.treb_att;

    *dst.kick = audio.kick_env;
    *dst.snare = audio.snare_env;
    *dst.hihat = audio.hihat_env;
    *dst.sub_bass = audio.sub_bass;
    *dst.onset = audio.onset;
    *dst.bpm = audio.bpm;
    *dst.beat_phase = audio.beat_phase;
    *dst.bar_phase = audio.bar_phase;
    *dst.is_drop = audio.is_drop;
    *dst.buildup = audio.buildup;
    *dst.stereo_width = audio.stereo_width;
    *dst.stereo_pan = audio.stereo_pan;
    *dst.stem_drums = audio.stems.drums;
    *dst.stem_bass = audio.stems.bass;
    *dst.stem_vocals = audio.stems.vocals;
    *dst.stem_other = audio.stems.other;
}

std::string PresetEelRuntime::StripEelComments(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    bool in_comment = false;
    for (size_t i = 0; i < src.size(); ++i) {
        const char c = src[i];
        if (in_comment) {
            if (c == '\n') {
                in_comment = false;
                out.push_back('\n');
            }
        } else {
            if ((c == '/' && i + 1 < src.size() && src[i + 1] == '/') ||
                (c == '\\' && i + 1 < src.size() && src[i + 1] == '\\')) {
                in_comment = true;
                ++i;
            } else {
                out.push_back(c);
            }
        }
    }
    return out;
}

projectm_eval_code* PresetEelRuntime::CompileOrRecordError(projectm_eval_context* ctx,
                                                           const std::string& code, const char* tag) {
    const std::string clean = StripEelComments(code);
    bool non_ws = false;
    for (char c : clean) {
        if (!std::isspace(static_cast<unsigned char>(c)) && c != ';') {
            non_ws = true;
            break;
        }
    }
    if (!non_ws) return nullptr;

    projectm_eval_code* handle = projectm_eval_code_compile(ctx, clean.c_str());
    if (!handle) {
        int line = 0, col = 0;
        const char* err = projectm_eval_get_error(ctx, &line, &col);
        errors_ += std::string("[") + tag + "] EEL error L" + std::to_string(line) + ":" +
                   std::to_string(col) + ": " + (err ? err : "unknown") + "\n";
    }
    return handle;
}

bool PresetEelRuntime::Init(const MilkPreset& preset) {
    Shutdown();
    errors_.clear();
    std::memset(global_regs_, 0, sizeof(global_regs_));
    q_after_init_.fill(0.0);
    monitor_after_init_ = 0.0;

    global_mem_ = projectm_eval_memory_buffer_create();
    pf_ctx_ = projectm_eval_context_create(global_mem_, &global_regs_);
    pv_ctx_ = projectm_eval_context_create(global_mem_, &global_regs_);
    if (!pf_ctx_ || !pv_ctx_) {
        Shutdown();
        return false;
    }

    auto reg_pf = [&](const char* n) { return projectm_eval_context_register_variable(pf_ctx_, n); };
    auto reg_pv = [&](const char* n) { return projectm_eval_context_register_variable(pv_ctx_, n); };

    RegisterCommonVars(pf_ctx_, pf_audio_);
    RegisterCommonVars(pv_ctx_, pv_audio_);

    pf_zoom_ = reg_pf("zoom"); pf_zoomexp_ = reg_pf("zoomexp"); pf_rot_ = reg_pf("rot"); pf_warp_ = reg_pf("warp");
    pf_cx_ = reg_pf("cx"); pf_cy_ = reg_pf("cy"); pf_dx_ = reg_pf("dx"); pf_dy_ = reg_pf("dy");
    pf_sx_ = reg_pf("sx"); pf_sy_ = reg_pf("sy");
    pf_decay_ = reg_pf("decay"); pf_gamma_ = reg_pf("gamma");
    pf_wave_a_ = reg_pf("wave_a"); pf_wave_r_ = reg_pf("wave_r"); pf_wave_g_ = reg_pf("wave_g"); pf_wave_b_ = reg_pf("wave_b");
    pf_wave_x_ = reg_pf("wave_x"); pf_wave_y_ = reg_pf("wave_y"); pf_wave_mystery_ = reg_pf("wave_mystery"); pf_wave_mode_ = reg_pf("wave_mode");
    pf_wave_usedots_ = reg_pf("wave_usedots"); pf_wave_thick_ = reg_pf("wave_thick");
    pf_wave_additive_ = reg_pf("wave_additive"); pf_wave_brighten_ = reg_pf("wave_brighten");
    pf_darken_center_ = reg_pf("darken_center"); pf_wrap_ = reg_pf("wrap");
    pf_invert_ = reg_pf("invert"); pf_brighten_ = reg_pf("brighten"); pf_darken_ = reg_pf("darken"); pf_solarize_ = reg_pf("solarize");
    pf_echo_zoom_ = reg_pf("echo_zoom"); pf_echo_alpha_ = reg_pf("echo_alpha"); pf_echo_orient_ = reg_pf("echo_orient");
    pf_ob_size_ = reg_pf("ob_size"); pf_ob_r_ = reg_pf("ob_r"); pf_ob_g_ = reg_pf("ob_g"); pf_ob_b_ = reg_pf("ob_b"); pf_ob_a_ = reg_pf("ob_a");
    pf_ib_size_ = reg_pf("ib_size"); pf_ib_r_ = reg_pf("ib_r"); pf_ib_g_ = reg_pf("ib_g"); pf_ib_b_ = reg_pf("ib_b"); pf_ib_a_ = reg_pf("ib_a");
    pf_mv_x_ = reg_pf("mv_x"); pf_mv_y_ = reg_pf("mv_y"); pf_mv_dx_ = reg_pf("mv_dx"); pf_mv_dy_ = reg_pf("mv_dy"); pf_mv_l_ = reg_pf("mv_l");
    pf_mv_r_ = reg_pf("mv_r"); pf_mv_g_ = reg_pf("mv_g"); pf_mv_b_ = reg_pf("mv_b"); pf_mv_a_ = reg_pf("mv_a");
    pf_monitor_ = reg_pf("monitor");
    pf_meshx_ = reg_pf("meshx"); pf_meshy_ = reg_pf("meshy");
    pf_pixelsx_ = reg_pf("pixelsx"); pf_pixelsy_ = reg_pf("pixelsy");
    pf_aspectx_ = reg_pf("aspectx"); pf_aspecty_ = reg_pf("aspecty");
    pf_blur1min_ = reg_pf("blur1_min"); pf_blur2min_ = reg_pf("blur2_min"); pf_blur3min_ = reg_pf("blur3_min");
    pf_blur1max_ = reg_pf("blur1_max"); pf_blur2max_ = reg_pf("blur2_max"); pf_blur3max_ = reg_pf("blur3_max");
    pf_blur1_edge_darken_ = reg_pf("blur1_edge_darken");

    pv_zoom_ = reg_pv("zoom"); pv_zoomexp_ = reg_pv("zoomexp"); pv_rot_ = reg_pv("rot"); pv_warp_ = reg_pv("warp");
    pv_cx_ = reg_pv("cx"); pv_cy_ = reg_pv("cy"); pv_dx_ = reg_pv("dx"); pv_dy_ = reg_pv("dy");
    pv_sx_ = reg_pv("sx"); pv_sy_ = reg_pv("sy");
    pv_x_ = reg_pv("x"); pv_y_ = reg_pv("y"); pv_rad_ = reg_pv("rad"); pv_ang_ = reg_pv("ang");
    pv_meshx_ = reg_pv("meshx"); pv_meshy_ = reg_pv("meshy");
    pv_pixelsx_ = reg_pv("pixelsx"); pv_pixelsy_ = reg_pv("pixelsy");
    pv_aspectx_ = reg_pv("aspectx"); pv_aspecty_ = reg_pv("aspecty");

    // 1. Preset per_frame_init (runs once)
    if (!preset.per_frame_init_code.empty()) {
        // Seed defaults before init code executes
        *pf_zoom_ = preset.zoom; *pf_zoomexp_ = preset.zoom_exponent; *pf_rot_ = preset.rot; *pf_warp_ = preset.warp;
        *pf_cx_ = preset.cx; *pf_cy_ = preset.cy; *pf_dx_ = preset.dx; *pf_dy_ = preset.dy;
        *pf_sx_ = preset.sx; *pf_sy_ = preset.sy;
        *pf_decay_ = preset.decay; *pf_gamma_ = preset.gamma_adj;
        *pf_audio_.fps = 60.0;
        *pf_meshx_ = 64.0; *pf_meshy_ = 48.0;
        *pf_pixelsx_ = 1280.0; *pf_pixelsy_ = 1280.0;
        *pf_aspectx_ = 1.0; *pf_aspecty_ = 1.0;

        if (auto* init_code = CompileOrRecordError(pf_ctx_, preset.per_frame_init_code, "per_frame_init")) {
            projectm_eval_code_execute(init_code);
            for (int i = 0; i < kNumQVars; ++i) q_after_init_[i] = *pf_audio_.q[i];
            monitor_after_init_ = *pf_monitor_;
            projectm_eval_code_destroy(init_code);
        }
    }

    // 2. Preset per_frame & per_pixel
    pf_code_ = CompileOrRecordError(pf_ctx_, preset.per_frame_code, "per_frame");
    pv_code_ = CompileOrRecordError(pv_ctx_, preset.per_pixel_code, "per_pixel");

    // 3. Custom waves 0..3
    for (int i = 0; i < kMaxCustomWaves; ++i) {
        const auto& desc = preset.waves[i];
        if (!desc.enabled) continue;
        auto& w = waves_[i];
        w.pf_ctx = projectm_eval_context_create(global_mem_, &global_regs_);
        w.pp_ctx = projectm_eval_context_create(global_mem_, &global_regs_);
        RegisterCommonVars(w.pf_ctx, w.pf_audio);
        RegisterCommonVars(w.pp_ctx, w.pp_audio);
        for (int t = 0; t < kNumTVars; ++t) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "t%d", t + 1);
            w.pf_t[t] = projectm_eval_context_register_variable(w.pf_ctx, buf);
            w.pp_t[t] = projectm_eval_context_register_variable(w.pp_ctx, buf);
            w.t_after_init[t] = 0.0;
        }
        auto rpf = [&](const char* n) { return projectm_eval_context_register_variable(w.pf_ctx, n); };
        auto rpp = [&](const char* n) { return projectm_eval_context_register_variable(w.pp_ctx, n); };
        w.pf_r = rpf("r"); w.pf_g = rpf("g"); w.pf_b = rpf("b"); w.pf_a = rpf("a"); w.pf_samples = rpf("samples");
        w.pp_sample = rpp("sample"); w.pp_val1 = rpp("value1"); w.pp_val2 = rpp("value2");
        w.pp_x = rpp("x"); w.pp_y = rpp("y");
        w.pp_r = rpp("r"); w.pp_g = rpp("g"); w.pp_b = rpp("b"); w.pp_a = rpp("a");

        if (!desc.init_code.empty()) {
            for (int q = 0; q < kNumQVars; ++q) *w.pf_audio.q[q] = q_after_init_[q];
            if (auto* ic = CompileOrRecordError(w.pf_ctx, desc.init_code, "wave_init")) {
                projectm_eval_code_execute(ic);
                for (int t = 0; t < kNumTVars; ++t) w.t_after_init[t] = *w.pf_t[t];
                projectm_eval_code_destroy(ic);
            }
        }
        w.pf_code = CompileOrRecordError(w.pf_ctx, desc.per_frame_code, "wave_pf");
        w.pp_code = CompileOrRecordError(w.pp_ctx, desc.per_point_code, "wave_pp");
    }

    // 4. Custom shapes 0..3
    for (int i = 0; i < kMaxCustomShapes; ++i) {
        const auto& desc = preset.shapes[i];
        if (!desc.enabled) continue;
        auto& s = shapes_[i];
        s.pf_ctx = projectm_eval_context_create(global_mem_, &global_regs_);
        RegisterCommonVars(s.pf_ctx, s.pf_audio);
        for (int t = 0; t < kNumTVars; ++t) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "t%d", t + 1);
            s.pf_t[t] = projectm_eval_context_register_variable(s.pf_ctx, buf);
            s.t_after_init[t] = 0.0;
        }
        auto rs = [&](const char* n) { return projectm_eval_context_register_variable(s.pf_ctx, n); };
        s.x = rs("x"); s.y = rs("y"); s.rad = rs("rad"); s.ang = rs("ang");
        s.tex_zoom = rs("tex_zoom"); s.tex_ang = rs("tex_ang");
        s.sides = rs("sides"); s.additive = rs("additive"); s.textured = rs("textured"); s.thick = rs("thick");
        s.num_inst = rs("num_inst"); s.instance = rs("instance");
        s.r = rs("r"); s.g = rs("g"); s.b = rs("b"); s.a = rs("a");
        s.r2 = rs("r2"); s.g2 = rs("g2"); s.b2 = rs("b2"); s.a2 = rs("a2");
        s.border_r = rs("border_r"); s.border_g = rs("border_g"); s.border_b = rs("border_b"); s.border_a = rs("border_a");

        if (!desc.init_code.empty()) {
            for (int q = 0; q < kNumQVars; ++q) *s.pf_audio.q[q] = q_after_init_[q];
            if (auto* ic = CompileOrRecordError(s.pf_ctx, desc.init_code, "shape_init")) {
                projectm_eval_code_execute(ic);
                for (int t = 0; t < kNumTVars; ++t) s.t_after_init[t] = *s.pf_t[t];
                projectm_eval_code_destroy(ic);
            }
        }
        s.pf_code = CompileOrRecordError(s.pf_ctx, desc.per_frame_code, "shape_pf");
    }

    return true;
}

void PresetEelRuntime::Shutdown() {
    for (auto& w : waves_) {
        if (w.pf_code) { projectm_eval_code_destroy(w.pf_code); w.pf_code = nullptr; }
        if (w.pp_code) { projectm_eval_code_destroy(w.pp_code); w.pp_code = nullptr; }
        if (w.pf_ctx) { projectm_eval_context_destroy(w.pf_ctx); w.pf_ctx = nullptr; }
        if (w.pp_ctx) { projectm_eval_context_destroy(w.pp_ctx); w.pp_ctx = nullptr; }
    }
    for (auto& s : shapes_) {
        if (s.pf_code) { projectm_eval_code_destroy(s.pf_code); s.pf_code = nullptr; }
        if (s.pf_ctx) { projectm_eval_context_destroy(s.pf_ctx); s.pf_ctx = nullptr; }
    }
    if (pf_code_) { projectm_eval_code_destroy(pf_code_); pf_code_ = nullptr; }
    if (pv_code_) { projectm_eval_code_destroy(pv_code_); pv_code_ = nullptr; }
    if (pf_ctx_) { projectm_eval_context_destroy(pf_ctx_); pf_ctx_ = nullptr; }
    if (pv_ctx_) { projectm_eval_context_destroy(pv_ctx_); pv_ctx_ = nullptr; }
    if (global_mem_) { projectm_eval_memory_buffer_destroy(global_mem_); global_mem_ = nullptr; }
}

EvaluatedFrameState PresetEelRuntime::EvalPerFrame(const MilkPreset& preset,
                                                   const md::audio::AudioFrame& audio,
                                                   float time, float fps, uint32_t frame, float progress,
                                                   uint32_t mesh_x, uint32_t mesh_y,
                                                   uint32_t pixels_x, uint32_t pixels_y,
                                                   float aspect_x, float aspect_y) {
    EvaluatedFrameState out{};
    if (!pf_ctx_) return out;

    PopulateCommonVars(pf_audio_, audio, time, fps, frame, progress);
    for (int i = 0; i < kNumQVars; ++i) *pf_audio_.q[i] = q_after_init_[i];
    *pf_monitor_ = monitor_after_init_;

    *pf_zoom_ = preset.zoom;
    *pf_zoomexp_ = preset.zoom_exponent;
    *pf_rot_ = preset.rot;
    *pf_warp_ = preset.warp;
    *pf_cx_ = preset.cx;
    *pf_cy_ = preset.cy;
    *pf_dx_ = preset.dx;
    *pf_dy_ = preset.dy;
    *pf_sx_ = preset.sx;
    *pf_sy_ = preset.sy;
    *pf_decay_ = preset.decay;
    *pf_gamma_ = preset.gamma_adj;
    *pf_wave_a_ = preset.wave_alpha;
    *pf_wave_r_ = preset.wave_r;
    *pf_wave_g_ = preset.wave_g;
    *pf_wave_b_ = preset.wave_b;
    *pf_wave_x_ = preset.wave_x;
    *pf_wave_y_ = preset.wave_y;
    *pf_wave_mystery_ = preset.wave_param;
    *pf_wave_mode_ = static_cast<double>(preset.wave_mode);
    *pf_wave_usedots_ = preset.wave_dots ? 1.0 : 0.0;
    *pf_wave_thick_ = preset.wave_thick ? 1.0 : 0.0;
    *pf_wave_additive_ = preset.additive_waves ? 1.0 : 0.0;
    *pf_wave_brighten_ = preset.maximize_wave_color ? 1.0 : 0.0;
    *pf_darken_center_ = preset.darken_center ? 1.0 : 0.0;
    *pf_wrap_ = preset.tex_wrap ? 1.0 : 0.0;
    *pf_invert_ = preset.invert ? 1.0 : 0.0;
    *pf_brighten_ = preset.brighten ? 1.0 : 0.0;
    *pf_darken_ = preset.darken ? 1.0 : 0.0;
    *pf_solarize_ = preset.solarize ? 1.0 : 0.0;
    *pf_echo_zoom_ = preset.video_echo_zoom;
    *pf_echo_alpha_ = preset.video_echo_alpha;
    *pf_echo_orient_ = static_cast<double>(preset.video_echo_orientation);
    *pf_ob_size_ = preset.ob_size; *pf_ob_r_ = preset.ob_r; *pf_ob_g_ = preset.ob_g; *pf_ob_b_ = preset.ob_b; *pf_ob_a_ = preset.ob_a;
    *pf_ib_size_ = preset.ib_size; *pf_ib_r_ = preset.ib_r; *pf_ib_g_ = preset.ib_g; *pf_ib_b_ = preset.ib_b; *pf_ib_a_ = preset.ib_a;
    *pf_mv_x_ = preset.mv_x; *pf_mv_y_ = preset.mv_y; *pf_mv_dx_ = preset.mv_dx; *pf_mv_dy_ = preset.mv_dy; *pf_mv_l_ = preset.mv_l;
    *pf_mv_r_ = preset.mv_r; *pf_mv_g_ = preset.mv_g; *pf_mv_b_ = preset.mv_b; *pf_mv_a_ = preset.mv_a;
    *pf_meshx_ = static_cast<double>(mesh_x);
    *pf_meshy_ = static_cast<double>(mesh_y);
    *pf_pixelsx_ = static_cast<double>(pixels_x);
    *pf_pixelsy_ = static_cast<double>(pixels_y);
    *pf_aspectx_ = aspect_x;
    *pf_aspecty_ = aspect_y;
    *pf_blur1min_ = preset.blur1_min; *pf_blur2min_ = preset.blur2_min; *pf_blur3min_ = preset.blur3_min;
    *pf_blur1max_ = preset.blur1_max; *pf_blur2max_ = preset.blur2_max; *pf_blur3max_ = preset.blur3_max;
    *pf_blur1_edge_darken_ = preset.blur1_edge_darken;

    if (pf_code_) {
        projectm_eval_code_execute(pf_code_);
    }

    // Prepare per-vertex read-only variables once per frame
    PopulateCommonVars(pv_audio_, audio, time, fps, frame, progress);
    for (int i = 0; i < kNumQVars; ++i) {
        const double qv = std::isfinite(*pf_audio_.q[i]) ? *pf_audio_.q[i] : 0.0;
        out.q[i] = static_cast<float>(qv);
        *pv_audio_.q[i] = qv;
    }
    *pv_meshx_ = static_cast<double>(mesh_x);
    *pv_meshy_ = static_cast<double>(mesh_y);
    *pv_pixelsx_ = static_cast<double>(pixels_x);
    *pv_pixelsy_ = static_cast<double>(pixels_y);
    *pv_aspectx_ = aspect_x;
    *pv_aspecty_ = aspect_y;

    out.zoom = std::clamp(SafeFloat(*pf_zoom_, 1.0f), 0.05f, 20.0f);
    out.zoomexp = std::clamp(SafeFloat(*pf_zoomexp_, 1.0f), 0.01f, 100.0f);
    out.rot = SafeFloat(*pf_rot_, 0.0f);
    out.warp = SafeFloat(*pf_warp_, 0.0f);
    out.cx = SafeFloat(*pf_cx_, 0.5f);
    out.cy = SafeFloat(*pf_cy_, 0.5f);
    out.dx = SafeFloat(*pf_dx_, 0.0f);
    out.dy = SafeFloat(*pf_dy_, 0.0f);
    out.sx = SafeFloat(*pf_sx_, 1.0f);
    out.sy = SafeFloat(*pf_sy_, 1.0f);
    if (std::fabs(out.sx) < 1e-4f) out.sx = 1.0f;
    if (std::fabs(out.sy) < 1e-4f) out.sy = 1.0f;

    out.decay = std::clamp(SafeFloat(*pf_decay_, 0.98f), 0.0f, 1.0f);
    out.gamma = std::clamp(SafeFloat(*pf_gamma_, 2.0f), 0.05f, 10.0f);
    out.wave_a = SafeFloat(*pf_wave_a_, 0.0f);
    out.wave_r = SafeFloat(*pf_wave_r_, 1.0f);
    out.wave_g = SafeFloat(*pf_wave_g_, 1.0f);
    out.wave_b = SafeFloat(*pf_wave_b_, 1.0f);
    out.wave_x = SafeFloat(*pf_wave_x_, 0.5f);
    out.wave_y = SafeFloat(*pf_wave_y_, 0.5f);
    out.wave_mystery = SafeFloat(*pf_wave_mystery_, 0.0f);
    out.wave_mode = static_cast<int>(SafeFloat(*pf_wave_mode_, 0.0f));
    out.wave_usedots = (*pf_wave_usedots_ != 0.0);
    out.wave_thick = (*pf_wave_thick_ != 0.0);
    out.wave_additive = (*pf_wave_additive_ != 0.0);
    out.wave_brighten = (*pf_wave_brighten_ != 0.0);
    out.darken_center = (*pf_darken_center_ != 0.0);
    out.wrap = (*pf_wrap_ != 0.0);
    out.invert = (*pf_invert_ != 0.0);
    out.brighten = (*pf_brighten_ != 0.0);
    out.darken = (*pf_darken_ != 0.0);
    out.solarize = (*pf_solarize_ != 0.0);
    out.echo_zoom = std::clamp(SafeFloat(*pf_echo_zoom_, 1.0f), 0.1f, 20.0f);
    out.echo_alpha = std::clamp(SafeFloat(*pf_echo_alpha_, 0.0f), 0.0f, 1.0f);
    out.echo_orient = static_cast<int>(SafeFloat(*pf_echo_orient_, 0.0f)) & 3;
    out.ob_size = SafeFloat(*pf_ob_size_, 0.0f); out.ob_r = SafeFloat(*pf_ob_r_, 0.0f);
    out.ob_g = SafeFloat(*pf_ob_g_, 0.0f); out.ob_b = SafeFloat(*pf_ob_b_, 0.0f); out.ob_a = SafeFloat(*pf_ob_a_, 0.0f);
    out.ib_size = SafeFloat(*pf_ib_size_, 0.0f); out.ib_r = SafeFloat(*pf_ib_r_, 0.0f);
    out.ib_g = SafeFloat(*pf_ib_g_, 0.0f); out.ib_b = SafeFloat(*pf_ib_b_, 0.0f); out.ib_a = SafeFloat(*pf_ib_a_, 0.0f);
    out.mv_x = SafeFloat(*pf_mv_x_, 0.0f); out.mv_y = SafeFloat(*pf_mv_y_, 0.0f);
    out.mv_dx = SafeFloat(*pf_mv_dx_, 0.0f); out.mv_dy = SafeFloat(*pf_mv_dy_, 0.0f); out.mv_l = SafeFloat(*pf_mv_l_, 0.9f);
    out.mv_r = SafeFloat(*pf_mv_r_, 1.0f); out.mv_g = SafeFloat(*pf_mv_g_, 1.0f); out.mv_b = SafeFloat(*pf_mv_b_, 1.0f); out.mv_a = SafeFloat(*pf_mv_a_, 0.0f);
    out.blur1_min = SafeFloat(*pf_blur1min_, 0.0f); out.blur2_min = SafeFloat(*pf_blur2min_, 0.0f); out.blur3_min = SafeFloat(*pf_blur3min_, 0.0f);
    out.blur1_max = SafeFloat(*pf_blur1max_, 1.0f); out.blur2_max = SafeFloat(*pf_blur2max_, 1.0f); out.blur3_max = SafeFloat(*pf_blur3max_, 1.0f);
    out.blur1_edge_darken = SafeFloat(*pf_blur1_edge_darken_, 0.25f);
    return out;
}

EvaluatedVertexWarp PresetEelRuntime::EvalPerVertex(const EvaluatedFrameState& pf,
                                                    float x, float y, float rad, float ang) {
    EvaluatedVertexWarp v{};
    v.zoom = pf.zoom; v.zoomexp = pf.zoomexp; v.rot = pf.rot; v.warp = pf.warp;
    v.cx = pf.cx; v.cy = pf.cy; v.dx = pf.dx; v.dy = pf.dy; v.sx = pf.sx; v.sy = pf.sy;
    if (!pv_code_ || !pv_ctx_) return v;

    *pv_x_ = x; *pv_y_ = y; *pv_rad_ = rad; *pv_ang_ = ang;
    *pv_zoom_ = pf.zoom; *pv_zoomexp_ = pf.zoomexp; *pv_rot_ = pf.rot; *pv_warp_ = pf.warp;
    *pv_cx_ = pf.cx; *pv_cy_ = pf.cy; *pv_dx_ = pf.dx; *pv_dy_ = pf.dy; *pv_sx_ = pf.sx; *pv_sy_ = pf.sy;

    projectm_eval_code_execute(pv_code_);

    v.zoom = std::clamp(SafeFloat(*pv_zoom_, pf.zoom), 0.05f, 20.0f);
    v.zoomexp = std::clamp(SafeFloat(*pv_zoomexp_, pf.zoomexp), 0.01f, 100.0f);
    v.rot = SafeFloat(*pv_rot_, pf.rot);
    v.warp = SafeFloat(*pv_warp_, pf.warp);
    v.cx = SafeFloat(*pv_cx_, pf.cx);
    v.cy = SafeFloat(*pv_cy_, pf.cy);
    v.dx = SafeFloat(*pv_dx_, pf.dx);
    v.dy = SafeFloat(*pv_dy_, pf.dy);
    v.sx = SafeFloat(*pv_sx_, pf.sx);
    v.sy = SafeFloat(*pv_sy_, pf.sy);
    if (std::fabs(v.sx) < 1e-4f) v.sx = 1.0f;
    if (std::fabs(v.sy) < 1e-4f) v.sy = 1.0f;
    return v;
}

EvaluatedShapeInstance PresetEelRuntime::EvalCustomShape(const MilkPreset& preset, int shape_idx, int inst_idx,
                                                         const EvaluatedFrameState& pf,
                                                         const md::audio::AudioFrame& audio,
                                                         float time, float fps, uint32_t frame, float progress) {
    EvaluatedShapeInstance out{};
    if (shape_idx < 0 || shape_idx >= kMaxCustomShapes) return out;
    const auto& desc = preset.shapes[shape_idx];
    auto& s = shapes_[shape_idx];

    out.sides = desc.sides; out.additive = desc.additive; out.textured = desc.textured; out.thick = desc.thick_outline;
    out.x = desc.x; out.y = desc.y; out.rad = desc.rad; out.ang = desc.ang;
    out.tex_ang = desc.tex_ang; out.tex_zoom = desc.tex_zoom;
    out.r = desc.r; out.g = desc.g; out.b = desc.b; out.a = desc.a;
    out.r2 = desc.r2; out.g2 = desc.g2; out.b2 = desc.b2; out.a2 = desc.a2;
    out.border_r = desc.border_r; out.border_g = desc.border_g; out.border_b = desc.border_b; out.border_a = desc.border_a;

    if (!s.pf_ctx || !s.pf_code) return out;

    PopulateCommonVars(s.pf_audio, audio, time, fps, frame, progress);
    for (int i = 0; i < kNumQVars; ++i) *s.pf_audio.q[i] = pf.q[i];
    for (int t = 0; t < kNumTVars; ++t) *s.pf_t[t] = s.t_after_init[t];

    *s.x = desc.x; *s.y = desc.y; *s.rad = desc.rad; *s.ang = desc.ang;
    *s.tex_zoom = desc.tex_zoom; *s.tex_ang = desc.tex_ang;
    *s.sides = desc.sides; *s.additive = desc.additive ? 1.0 : 0.0;
    *s.textured = desc.textured ? 1.0 : 0.0; *s.thick = desc.thick_outline ? 1.0 : 0.0;
    *s.num_inst = desc.num_inst; *s.instance = inst_idx;
    *s.r = desc.r; *s.g = desc.g; *s.b = desc.b; *s.a = desc.a;
    *s.r2 = desc.r2; *s.g2 = desc.g2; *s.b2 = desc.b2; *s.a2 = desc.a2;
    *s.border_r = desc.border_r; *s.border_g = desc.border_g; *s.border_b = desc.border_b; *s.border_a = desc.border_a;

    projectm_eval_code_execute(s.pf_code);

    out.sides = std::clamp(static_cast<int>(SafeFloat(*s.sides, static_cast<float>(desc.sides))), 3, 100);
    out.additive = (*s.additive != 0.0);
    out.textured = (*s.textured != 0.0);
    out.thick = (*s.thick != 0.0);
    out.x = SafeFloat(*s.x, desc.x); out.y = SafeFloat(*s.y, desc.y);
    out.rad = SafeFloat(*s.rad, desc.rad); out.ang = SafeFloat(*s.ang, desc.ang);
    out.tex_ang = SafeFloat(*s.tex_ang, desc.tex_ang);
    out.tex_zoom = SafeFloat(*s.tex_zoom, desc.tex_zoom);
    if (std::fabs(out.tex_zoom) < 1e-4f) out.tex_zoom = 1.0f;
    out.r = SafeFloat(*s.r, desc.r); out.g = SafeFloat(*s.g, desc.g); out.b = SafeFloat(*s.b, desc.b); out.a = SafeFloat(*s.a, desc.a);
    out.r2 = SafeFloat(*s.r2, desc.r2); out.g2 = SafeFloat(*s.g2, desc.g2); out.b2 = SafeFloat(*s.b2, desc.b2); out.a2 = SafeFloat(*s.a2, desc.a2);
    out.border_r = SafeFloat(*s.border_r, desc.border_r); out.border_g = SafeFloat(*s.border_g, desc.border_g);
    out.border_b = SafeFloat(*s.border_b, desc.border_b); out.border_a = SafeFloat(*s.border_a, desc.border_a);
    return out;
}

int PresetEelRuntime::BeginCustomWave(const MilkPreset& preset, int wave_idx,
                                      const EvaluatedFrameState& pf,
                                      const md::audio::AudioFrame& audio,
                                      float time, float fps, uint32_t frame, float progress,
                                      float& out_r, float& out_g, float& out_b, float& out_a) {
    if (wave_idx < 0 || wave_idx >= kMaxCustomWaves) return 0;
    const auto& desc = preset.waves[wave_idx];
    auto& w = waves_[wave_idx];
    out_r = desc.r; out_g = desc.g; out_b = desc.b; out_a = desc.a;
    int samples = std::clamp(desc.samples - desc.sep, 2, 512);
    if (!w.pf_ctx || !w.pp_ctx) return samples;

    PopulateCommonVars(w.pf_audio, audio, time, fps, frame, progress);
    PopulateCommonVars(w.pp_audio, audio, time, fps, frame, progress);
    for (int i = 0; i < kNumQVars; ++i) *w.pf_audio.q[i] = pf.q[i];
    for (int t = 0; t < kNumTVars; ++t) *w.pf_t[t] = w.t_after_init[t];
    *w.pf_r = desc.r; *w.pf_g = desc.g; *w.pf_b = desc.b; *w.pf_a = desc.a;
    *w.pf_samples = samples;

    if (w.pf_code) {
        projectm_eval_code_execute(w.pf_code);
    }

    for (int i = 0; i < kNumQVars; ++i) *w.pp_audio.q[i] = *w.pf_audio.q[i];
    for (int t = 0; t < kNumTVars; ++t) *w.pp_t[t] = *w.pf_t[t];

    out_r = SafeFloat(*w.pf_r, desc.r);
    out_g = SafeFloat(*w.pf_g, desc.g);
    out_b = SafeFloat(*w.pf_b, desc.b);
    out_a = SafeFloat(*w.pf_a, desc.a);
    samples = std::clamp(static_cast<int>(SafeFloat(*w.pf_samples, static_cast<float>(samples))), 2, 512);
    return samples;
}

EvaluatedWavePoint PresetEelRuntime::EvalCustomWavePoint(int wave_idx, float sample_t, float val1, float val2,
                                                         float base_r, float base_g, float base_b, float base_a) {
    EvaluatedWavePoint pt{};
    pt.x = sample_t;
    pt.y = 0.5f + val1;
    pt.r = base_r; pt.g = base_g; pt.b = base_b; pt.a = base_a;
    auto& w = waves_[wave_idx];
    if (!w.pp_ctx || !w.pp_code) return pt;

    *w.pp_sample = sample_t;
    *w.pp_val1 = val1;
    *w.pp_val2 = val2;
    *w.pp_x = 0.5 + val1;
    *w.pp_y = 0.5 + val2;
    *w.pp_r = base_r; *w.pp_g = base_g; *w.pp_b = base_b; *w.pp_a = base_a;

    projectm_eval_code_execute(w.pp_code);

    pt.x = SafeFloat(*w.pp_x, sample_t);
    pt.y = SafeFloat(*w.pp_y, 0.5f);
    pt.r = SafeFloat(*w.pp_r, base_r);
    pt.g = SafeFloat(*w.pp_g, base_g);
    pt.b = SafeFloat(*w.pp_b, base_b);
    pt.a = SafeFloat(*w.pp_a, base_a);
    return pt;
}

}  // namespace md::preset
