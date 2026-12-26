#include "engine/shader/milk_hlsl_compiler.h"

#include "engine/shader/shader_compiler.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace md::shader {

namespace {

std::string ToLower(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

bool IsIdentChar(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

// Strip // and /* */ comments while preserving newlines so error line numbers stay readable.
std::string StripComments(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    bool line_comment = false;
    bool block_comment = false;
    for (size_t i = 0; i < src.size(); ++i) {
        const char c = src[i];
        const char next = (i + 1 < src.size()) ? src[i + 1] : '\0';
        if (line_comment) {
            if (c == '\n') {
                line_comment = false;
                out.push_back('\n');
            }
        } else if (block_comment) {
            if (c == '*' && next == '/') {
                block_comment = false;
                ++i;
            } else if (c == '\n') {
                out.push_back('\n');
            }
        } else {
            if (c == '/' && next == '/') {
                line_comment = true;
                ++i;
            } else if (c == '/' && next == '*') {
                block_comment = true;
                ++i;
            } else {
                out.push_back(c);
            }
        }
    }
    return out;
}

struct ParsedSamplerRef {
    std::string tex_var;      // e.g. "_t_main", "_t_blur1", "_t_noise_hq", "_t_disk0"
    std::string sampler_var;  // e.g. "_s_fw", "_s_fc", "_s_pw", "_s_pc"
    bool is_3d = false;
    int blur_level = 0;       // 0 if not blur, 1..3 for blur1..blur3
};

class SamplerResolver {
public:
    ParsedSamplerRef Resolve(const std::string& raw_ident) {
        std::string name = raw_ident;
        // Strip leading "sampler_" (case-insensitive)
        const std::string lower = ToLower(name);
        if (lower.rfind("sampler_", 0) == 0) {
            name = name.substr(8);
        }

        // Check optional filter/wrap prefix (FW_, FC_, PW_, PC_, WF_, CF_, WP_, CP_)
        bool bilinear = true;
        bool wrap = true;
        bool explicit_mode = false;
        if (name.size() > 3 && name[2] == '_') {
            const std::string p = ToLower(name.substr(0, 2));
            if (p == "fw" || p == "wf") { explicit_mode = true; bilinear = true;  wrap = true;  }
            else if (p == "fc" || p == "cf") { explicit_mode = true; bilinear = true;  wrap = false; }
            else if (p == "pw" || p == "wp") { explicit_mode = true; bilinear = false; wrap = true;  }
            else if (p == "pc" || p == "cp") { explicit_mode = true; bilinear = false; wrap = false; }
            if (explicit_mode) {
                name = name.substr(3);
            }
        }

        const std::string root = ToLower(name);
        ParsedSamplerRef res{};

        if (root == "main") {
            res.tex_var = "_t_main";
        } else if (root == "blur1") {
            res.tex_var = "_t_blur1";
            res.blur_level = 1;
            if (!explicit_mode) { bilinear = true; wrap = false; }
        } else if (root == "blur2") {
            res.tex_var = "_t_blur2";
            res.blur_level = 2;
            if (!explicit_mode) { bilinear = true; wrap = false; }
        } else if (root == "blur3") {
            res.tex_var = "_t_blur3";
            res.blur_level = 3;
            if (!explicit_mode) { bilinear = true; wrap = false; }
        } else if (root == "noise_lq") {
            res.tex_var = "_t_noise_lq";
        } else if (root == "noise_lq_lite") {
            res.tex_var = "_t_noise_lq_lite";
        } else if (root == "noise_mq") {
            res.tex_var = "_t_noise_mq";
        } else if (root == "noise_hq") {
            res.tex_var = "_t_noise_hq";
        } else if (root == "noisevol_lq") {
            res.tex_var = "_t_noisevol_lq";
            res.is_3d = true;
        } else if (root == "noisevol_hq") {
            res.tex_var = "_t_noisevol_hq";
            res.is_3d = true;
        } else {
            // Custom disk texture (or rand00..rand15)
            const int slot = RegisterDiskTexture(root);
            res.tex_var = "_t_disk" + std::to_string(slot);
        }

        if (bilinear && wrap) res.sampler_var = "_s_fw";
        else if (bilinear && !wrap) res.sampler_var = "_s_fc";
        else if (!bilinear && wrap) res.sampler_var = "_s_pw";
        else res.sampler_var = "_s_pc";

        highest_blur_ = std::max(highest_blur_, res.blur_level);
        return res;
    }

    int RegisterDiskTexture(const std::string& root_lower) {
        // Normalize randXX_prefix by rand slot so texsize_rand00 matches sampler_rand00_smalltiled
        std::string key = root_lower;
        bool is_rand = false;
        int rand_slot = -1;
        std::string rand_prefix;
        if (root_lower.size() >= 6 && root_lower.compare(0, 4, "rand") == 0 &&
            std::isdigit(static_cast<unsigned char>(root_lower[4])) &&
            std::isdigit(static_cast<unsigned char>(root_lower[5])) &&
            (root_lower.size() == 6 || root_lower[6] == '_')) {
            is_rand = true;
            rand_slot = std::atoi(root_lower.substr(4, 2).c_str());
            if (root_lower.size() > 7) rand_prefix = root_lower.substr(7);
            key = root_lower.substr(0, 6);
        }

        auto it = disk_map_.find(key);
        if (it != disk_map_.end()) {
            // If prefix arrived later, record it
            if (is_rand && !rand_prefix.empty() && disk_list_[it->second].rand_prefix.empty()) {
                disk_list_[it->second].rand_prefix = rand_prefix;
            }
            return it->second;
        }

        if (disk_list_.size() >= MilkHlslCompiler::kMaxDiskTextureSlots) {
            return static_cast<int>(MilkHlslCompiler::kMaxDiskTextureSlots - 1);
        }

        const int slot = static_cast<int>(disk_list_.size());
        DiskTextureRequest req;
        req.root_name = root_lower;
        req.is_random = is_rand;
        req.rand_slot = rand_slot;
        req.rand_prefix = rand_prefix;
        disk_list_.push_back(std::move(req));
        disk_map_[key] = slot;
        return slot;
    }

    const std::vector<DiskTextureRequest>& DiskTextures() const { return disk_list_; }
    int HighestBlur() const { return highest_blur_; }
    const std::unordered_map<std::string, int>& DiskMap() const { return disk_map_; }

private:
    std::vector<DiskTextureRequest> disk_list_;
    std::unordered_map<std::string, int> disk_map_;
    int highest_blur_ = 0;
};

// Rewrites tex2D(sampler_X, ...) / tex3D(sampler_X, ...) / tex2Dlod(...) calls using balanced parens.
std::string RewriteTextureCalls(const std::string& src, SamplerResolver& resolver) {
    std::string out;
    out.reserve(src.size() + 256);

    const char* kTargets[] = {"tex2dlod", "tex2dbias", "tex2dgrad", "tex2dproj", "tex3dlod", "tex2d", "tex3d"};

    size_t i = 0;
    while (i < src.size()) {
        // Only match identifiers starting on a word boundary (case-insensitive for DX9 tex2d/tex2D/tex3d/tex3D!)
        const bool word_start = (i == 0) || !IsIdentChar(src[i - 1]);
        std::string matched_fn;
        if (word_start && (src[i] == 't' || src[i] == 'T')) {
            for (const char* fn : kTargets) {
                const size_t len = std::strlen(fn);
                if (i + len <= src.size() && ToLower(std::string_view(src.data() + i, len)) == fn) {
                    // Must be followed by optional whitespace + '('
                    size_t p = i + len;
                    while (p < src.size() && std::isspace(static_cast<unsigned char>(src[p]))) ++p;
                    if (p < src.size() && src[p] == '(') {
                        matched_fn = fn;
                        break;
                    }
                }
            }
        }

        if (matched_fn.empty()) {
            out.push_back(src[i++]);
            continue;
        }

        // Advance to '('
        size_t open_p = i + matched_fn.size();
        while (open_p < src.size() && src[open_p] != '(') ++open_p;

        // Parse first argument (up to top-level ',' inside this call)
        size_t arg0_start = open_p + 1;
        size_t p = arg0_start;
        int depth = 0;
        size_t comma_pos = std::string::npos;
        size_t close_p = std::string::npos;
        while (p < src.size()) {
            if (src[p] == '(') ++depth;
            else if (src[p] == ')') {
                if (depth == 0) {
                    close_p = p;
                    break;
                }
                --depth;
            } else if (src[p] == ',' && depth == 0 && comma_pos == std::string::npos) {
                comma_pos = p;
            }
            ++p;
        }

        if (comma_pos == std::string::npos || close_p == std::string::npos) {
            out.push_back(src[i++]);
            continue;
        }

        std::string arg0 = src.substr(arg0_start, comma_pos - arg0_start);
        // Trim arg0
        size_t a0s = 0, a0e = arg0.size();
        while (a0s < a0e && std::isspace(static_cast<unsigned char>(arg0[a0s]))) ++a0s;
        while (a0e > a0s && std::isspace(static_cast<unsigned char>(arg0[a0e - 1]))) --a0e;
        arg0 = arg0.substr(a0s, a0e - a0s);

        // Recursively rewrite nested texture calls in remaining arguments!
        std::string rest_args = RewriteTextureCalls(src.substr(comma_pos + 1, close_p - comma_pos - 1), resolver);

        // Only rewrite if arg0 looks like a MilkDrop sampler identifier (starts with sampler_ or known token)
        const std::string arg0_low = ToLower(arg0);
        if (arg0_low.rfind("sampler_", 0) == 0 || arg0_low == "main" || arg0_low == "blur1" ||
            arg0_low == "blur2" || arg0_low == "blur3") {
            const ParsedSamplerRef ref = resolver.Resolve(arg0);
            std::string helper;
            if (matched_fn == "tex3d" || matched_fn == "tex3dlod" || ref.is_3d) {
                helper = (matched_fn == "tex3dlod") ? "_md_tex3Dlod" : "_md_tex3D";
            } else if (matched_fn == "tex2dlod") {
                helper = "_md_tex2Dlod";
            } else if (matched_fn == "tex2dgrad") {
                helper = "_md_tex2Dgrad";
            } else {
                helper = "_md_tex2D";
            }
            out += helper + "(" + ref.tex_var + ", " + ref.sampler_var + ", " + rest_args + ")";
        } else {
            // Preserve unknown custom function sampler parameter untouched
            out += matched_fn + "(" + arg0 + ", " + rest_args + ")";
        }

        i = close_p + 1;
    }

    return out;
}

// Strips top-level MilkDrop declarations that our Vulkan prelude already provides
// (`sampler sampler_foo;`, `sampler2D sampler_foo;`, `sampler3D ...;`, `float4 texsize_foo;`)
// and collects any texsize_ identifiers referenced in the body.
std::string StripLegacyDeclarationsAndCollectTexSizes(const std::string& src,
                                                      SamplerResolver& resolver,
                                                      std::vector<std::string>& out_texsize_names) {
    std::string out;
    out.reserve(src.size());

    std::istringstream iss(src);
    std::string line;
    while (std::getline(iss, line)) {
        // Trim leading whitespace for declaration check
        size_t s = 0;
        while (s < line.size() && std::isspace(static_cast<unsigned char>(line[s]))) ++s;
        std::string_view trimmed(line.data() + s, line.size() - s);

        bool strip_line = false;
        // Strip `sampler ...;` / `sampler2D ...;` / `sampler3D ...;` / `uniform sampler...;`
        std::string_view check = trimmed;
        if (check.rfind("uniform ", 0) == 0) check.remove_prefix(8);
        while (!check.empty() && std::isspace(static_cast<unsigned char>(check.front()))) check.remove_prefix(1);

        if ((check.rfind("sampler ", 0) == 0 || check.rfind("sampler\t", 0) == 0 ||
             check.rfind("sampler2D ", 0) == 0 || check.rfind("sampler2D\t", 0) == 0 ||
             check.rfind("sampler3D ", 0) == 0 || check.rfind("sampler3D\t", 0) == 0) &&
            check.find('(') == std::string_view::npos && check.find(';') != std::string_view::npos) {
            // Pre-register any sampler_ identifier on this declaration line so disk texture order is preserved
            size_t pos = check.find("sampler_");
            if (pos != std::string_view::npos) {
                size_t end = pos;
                while (end < check.size() && IsIdentChar(check[end])) ++end;
                resolver.Resolve(std::string(check.substr(pos, end - pos)));
            }
            strip_line = true;
        }

        // Strip `float4 texsize_<name>;`
        if (!strip_line && (check.rfind("float4 ", 0) == 0 || check.rfind("float4\t", 0) == 0) &&
            check.find("texsize_") != std::string_view::npos &&
            check.find('=') == std::string_view::npos &&
            check.find('(') == std::string_view::npos &&
            check.find(';') != std::string_view::npos) {
            strip_line = true;
        }

        // Strip DX9 `M_PI` redefinitions that conflict with our prelude macros
        if (!strip_line && trimmed.rfind("#define M_PI", 0) == 0) {
            strip_line = true;
        }

        if (strip_line) {
            out += '\n';
        } else {
            out += line;
            out += '\n';
        }
    }

    // Scan for every `texsize_<name>` identifier referenced in the shader
    for (size_t i = 0; i < out.size(); ++i) {
        if ((i == 0 || !IsIdentChar(out[i - 1])) && out.compare(i, 8, "texsize_") == 0) {
            size_t end = i + 8;
            while (end < out.size() && IsIdentChar(out[end])) ++end;
            std::string ident = out.substr(i, end - i);
            if (std::find(out_texsize_names.begin(), out_texsize_names.end(), ident) == out_texsize_names.end()) {
                out_texsize_names.push_back(ident);
            }
            i = end;
        }
    }

    return out;
}

// Promotes top-level DX9 mutable variable declarations before `shader_body` to `static`
// so Vulkan HLSL (glslang) does not place them in a read-only $Global uniform buffer.
std::string PromoteTopLevelMutableGlobals(const std::string& prefix) {
    if (prefix.empty()) return prefix;
    static const char* kTypes[] = {
        "float4x4", "float3x3", "float2x2", "float4x3", "float3x4",
        "float4", "float3", "float2", "float",
        "half4", "half3", "half2", "half",
        "int4", "int3", "int2", "int",
        "uint4", "uint3", "uint2", "uint",
        "bool4", "bool3", "bool2", "bool"
    };

    std::ostringstream out;
    std::istringstream iss(prefix);
    std::string line;
    int brace_depth = 0;
    while (std::getline(iss, line)) {
        std::string processed = line;
        if (brace_depth == 0) {
            size_t s = 0;
            while (s < line.size() && std::isspace(static_cast<unsigned char>(line[s]))) ++s;
            std::string_view tr(line.data() + s, line.size() - s);

            if (!tr.empty() && tr[0] != '#' &&
                tr.rfind("static ", 0) != 0 && tr.rfind("static\t", 0) != 0 &&
                tr.rfind("const ", 0) != 0 && tr.rfind("uniform ", 0) != 0 &&
                tr.rfind("struct ", 0) != 0) {
                for (const char* ty : kTypes) {
                    const size_t tlen = std::strlen(ty);
                    if (tr.size() > tlen && tr.compare(0, tlen, ty) == 0 &&
                        std::isspace(static_cast<unsigned char>(tr[tlen]))) {
                        // Distinguish variable declaration (`float2 a, b;`) from function definition (`float3 cloud(...) {`):
                        // If a ';' appears before any '{', AND either no '(' appears before '=' / ';' -> it's a variable!
                        const size_t eq_pos = tr.find('=');
                        const size_t semi_pos = tr.find(';');
                        const size_t paren_pos = tr.find('(');
                        const size_t brace_pos = tr.find('{');
                        const bool has_semi = (semi_pos != std::string_view::npos);
                        const bool is_func = (brace_pos != std::string_view::npos && (!has_semi || brace_pos < semi_pos)) ||
                                             (paren_pos != std::string_view::npos &&
                                              (eq_pos == std::string_view::npos || paren_pos < eq_pos));
                        if (!is_func) {
                            processed = line.substr(0, s) + "static " + line.substr(s);
                        }
                        break;
                    }
                }
            }
        }
        for (char c : line) {
            if (c == '{') ++brace_depth;
            else if (c == '}' && brace_depth > 0) --brace_depth;
        }
        out << processed << "\n";
    }
    return out.str();
}

// Rewrites `shader_body { ... }` into Vulkan HLSL `float4 PSMain(...) : SV_Target0 { float3 ret = ...; ... return float4(ret, _vDiffuse.w); }`
bool ExpandShaderBody(const std::string& src, MilkShaderKind kind, std::string& out_expanded) {
    // Find standalone `shader_body` token
    size_t sb_pos = std::string::npos;
    for (size_t i = 0; i + 11 <= src.size(); ++i) {
        if (src.compare(i, 11, "shader_body") == 0 &&
            (i == 0 || !IsIdentChar(src[i - 1])) &&
            (i + 11 == src.size() || !IsIdentChar(src[i + 11]))) {
            sb_pos = i;
            break;
        }
    }

    std::string prefix;
    std::string body_inner;
    std::string suffix;

    if (sb_pos != std::string::npos) {
        prefix = PromoteTopLevelMutableGlobals(src.substr(0, sb_pos));
        size_t brace_open = src.find('{', sb_pos + 11);
        if (brace_open == std::string::npos) return false;

        int depth = 0;
        size_t brace_close = std::string::npos;
        for (size_t i = brace_open; i < src.size(); ++i) {
            if (src[i] == '{') ++depth;
            else if (src[i] == '}') {
                --depth;
                if (depth == 0) {
                    brace_close = i;
                    break;
                }
            }
        }
        if (brace_close == std::string::npos) return false;

        body_inner = src.substr(brace_open + 1, brace_close - brace_open - 1);
        suffix = src.substr(brace_close + 1);
    } else {
        // Fallback: preset omitted `shader_body` keyword and wrote raw statements directly
        body_inner = src;
    }

    std::ostringstream ss;
    ss << prefix << "\n";
    ss << "struct PSInput {\n";
    ss << "    [[vk::location(0)]] float4 _vDiffuse : COLOR0;\n";
    ss << "    [[vk::location(1)]] float4 _uv       : TEXCOORD0;\n";
    ss << "    [[vk::location(2)]] float2 _rad_ang  : TEXCOORD1;\n";
    ss << "};\n\n";
    ss << "float4 PSMain(PSInput _in) : SV_Target0 {\n";
    ss << "    _l_qa = _qa; _l_qb = _qb; _l_qc = _qc; _l_qd = _qd;\n";
    ss << "    _l_qe = _qe; _l_qf = _qf; _l_qg = _qg; _l_qh = _qh;\n";
    ss << "    _l_c2 = _c2; _l_c3 = _c3; _l_c4 = _c4;\n";
    ss << "    float4 _vDiffuse = _in._vDiffuse;\n";
    ss << "    float2 uv = _in._uv.xy;\n";
    if (kind == MilkShaderKind::Warp) {
        ss << "    float2 uv_orig = _in._uv.zw;\n";
    } else {
        ss << "    float2 uv_orig = _in._uv.xy;\n";
    }
    ss << "    float rad = _in._rad_ang.x;\n";
    ss << "    float ang = _in._rad_ang.y;\n";
    ss << "    float3 hue_shader = _in._vDiffuse.xyz;\n";
    ss << "    float3 ret = float3(0.0, 0.0, 0.0);\n";
    ss << "    {\n";
    ss << body_inner << "\n";
    ss << "    }\n";
    ss << "    return float4(max(ret, float3(0.0, 0.0, 0.0)), _vDiffuse.w);\n";
    ss << "}\n";
    ss << suffix << "\n";

    out_expanded = ss.str();
    return true;
}

std::string BuildVulkanHlslPrelude(const SamplerResolver& resolver,
                                   const std::vector<std::string>& texsize_names) {
    std::ostringstream p;
    p << R"HLSL(
// =============================================================================
// MilkDrop Next — Vulkan HLSL Compatibility Prelude (Bindings 0..18, Set 0)
// =============================================================================
[[vk::binding(0, 0)]] cbuffer MilkDropUBO {
    float4 _c0;  // aspect_x, aspect_y, 1/aspect_x, 1/aspect_y
    float4 _c1;  // reserved
    float4 _c2;  // time, fps, frame, progress
    float4 _c3;  // bass, mid, treb, vol
    float4 _c4;  // bass_att, mid_att, treb_att, vol_att
    float4 _c5;  // scale1, bias1, scale2, bias2
    float4 _c6;  // scale3, bias3, blur1_min, blur1_max
    float4 _c7;  // texsize_main (w, h, 1/w, 1/h)
    float4 _c8;  // roam_cos
    float4 _c9;  // roam_sin
    float4 _c10; // slow_roam_cos
    float4 _c11; // slow_roam_sin
    float4 _c12; // mip_x, mip_y, mip_avg, 0
    float4 _c13; // blur2_min, blur2_max, blur3_min, blur3_max
    float4 _qa;  // q1..q4
    float4 _qb;  // q5..q8
    float4 _qc;  // q9..q12
    float4 _qd;  // q13..q16
    float4 _qe;  // q17..q20
    float4 _qf;  // q21..q24
    float4 _qg;  // q25..q28
    float4 _qh;  // q29..q32
    float4 rand_frame;
    float4 rand_preset;
    float4 _ts_noise_lq;
    float4 _ts_noise_lq_lite;
    float4 _ts_noise_mq;
    float4 _ts_noise_hq;
    float4 _ts_noisevol_lq;
    float4 _ts_noisevol_hq;
    float4 _ts_disk0;
    float4 _ts_disk1;
    float4 _ts_disk2;
    float4 _ts_disk3;
    float4 _md_ext0; // kick, snare, hihat, is_drop
    float4 _md_ext1; // bpm, beat_phase, bar_phase, buildup
    float4 _md_ext2; // stem_drums, stem_bass, stem_vocals, stem_other
    float4 _md_ext3; // stereo_width, stereo_pan, sub_bass, onset
    float4x4 rot_s1;
    float4x4 rot_s2;
    float4x4 rot_s3;
    float4x4 rot_s4;
    float4x4 rot_d1;
    float4x4 rot_d2;
    float4x4 rot_d3;
    float4x4 rot_d4;
    float4x4 rot_f1;
    float4x4 rot_f2;
    float4x4 rot_f3;
    float4x4 rot_f4;
    float4x4 rot_vf1;
    float4x4 rot_vf2;
    float4x4 rot_vf3;
    float4x4 rot_vf4;
    float4x4 rot_uf1;
    float4x4 rot_uf2;
    float4x4 rot_uf3;
    float4x4 rot_uf4;
    float4x4 rot_rand1;
    float4x4 rot_rand2;
    float4x4 rot_rand3;
    float4x4 rot_rand4;
};

[[vk::binding(1, 0)]]  SamplerState _s_fw;
[[vk::binding(2, 0)]]  SamplerState _s_fc;
[[vk::binding(3, 0)]]  SamplerState _s_pw;
[[vk::binding(4, 0)]]  SamplerState _s_pc;
[[vk::binding(5, 0)]]  Texture2D _t_main;
[[vk::binding(6, 0)]]  Texture2D _t_blur1;
[[vk::binding(7, 0)]]  Texture2D _t_blur2;
[[vk::binding(8, 0)]]  Texture2D _t_blur3;
[[vk::binding(9, 0)]]  Texture2D _t_noise_lq;
[[vk::binding(10, 0)]] Texture2D _t_noise_lq_lite;
[[vk::binding(11, 0)]] Texture2D _t_noise_mq;
[[vk::binding(12, 0)]] Texture2D _t_noise_hq;
[[vk::binding(13, 0)]] Texture3D _t_noisevol_lq;
[[vk::binding(14, 0)]] Texture3D _t_noisevol_hq;
[[vk::binding(15, 0)]] Texture2D _t_disk0;
[[vk::binding(16, 0)]] Texture2D _t_disk1;
[[vk::binding(17, 0)]] Texture2D _t_disk2;
[[vk::binding(18, 0)]] Texture2D _t_disk3;

// Overloaded DX9 tex2D/tex3D shims (handles implicit float -> float2 and float3/4 -> float2!)
float4 _md_tex2D(Texture2D t, SamplerState s, float2 c) { return t.Sample(s, c); }
float4 _md_tex2D(Texture2D t, SamplerState s, float c)  { return t.Sample(s, float2(c, c)); }
float4 _md_tex2D(Texture2D t, SamplerState s, float3 c) { return t.Sample(s, c.xy); }
float4 _md_tex2D(Texture2D t, SamplerState s, float4 c) { return t.Sample(s, c.xy); }
float4 _md_tex2Dlod(Texture2D t, SamplerState s, float4 c) { return t.SampleLevel(s, c.xy, c.w); }
float4 _md_tex2Dgrad(Texture2D t, SamplerState s, float2 c, float2 dx, float2 dy) { return t.SampleGrad(s, c, dx, dy); }
float4 _md_tex3D(Texture3D t, SamplerState s, float3 c) { return t.Sample(s, c); }
float4 _md_tex3D(Texture3D t, SamplerState s, float4 c) { return t.Sample(s, c.xyz); }
float4 _md_tex3D(Texture3D t, SamplerState s, float2 c) { return t.Sample(s, float3(c, 0.0)); }
float4 _md_tex3D(Texture3D t, SamplerState s, float c)  { return t.Sample(s, float3(c, c, c)); }
float4 _md_tex3Dlod(Texture3D t, SamplerState s, float4 c) { return t.SampleLevel(s, c.xyz, c.w); }

// Mutable thread-local copies of frequently reassigned DX9 uniform registers (q1..q32, time/audio)
static float4 _l_qa, _l_qb, _l_qc, _l_qd, _l_qe, _l_qf, _l_qg, _l_qh;
static float4 _l_c2, _l_c3, _l_c4;

// Classic MilkDrop 2 math & uniform macros
#define M_PI 3.14159265359
#define M_PI_2 6.28318530718
#define M_INV_PI_2 0.159154943091895

#define aspect        _c0
#define time          _l_c2.x
#define fps           _l_c2.y
#define frame         _l_c2.z
#define progress      _l_c2.w
#define bass          _l_c3.x
#define mid           _l_c3.y
#define treb          _l_c3.z
#define vol           _l_c3.w
#define bass_att      _l_c4.x
#define mid_att       _l_c4.y
#define treb_att      _l_c4.z
#define vol_att       _l_c4.w
#define scale1        _c5.x
#define bias1         _c5.y
#define scale2        _c5.z
#define bias2         _c5.w
#define scale3        _c6.x
#define bias3         _c6.y
#define texsize       _c7
#define roam_cos      _c8
#define roam_sin      _c9
#define slow_roam_cos _c10
#define slow_roam_sin _c11
#define mip_x         _c12.x
#define mip_y         _c12.y
#define mip_avg       _c12.z
#define blur1_min     _c6.z
#define blur1_max     _c6.w
#define blur2_min     _c13.x
#define blur2_max     _c13.y
#define blur3_min     _c13.z
#define blur3_max     _c13.w

#define q1  _l_qa.x
#define q2  _l_qa.y
#define q3  _l_qa.z
#define q4  _l_qa.w
#define q5  _l_qb.x
#define q6  _l_qb.y
#define q7  _l_qb.z
#define q8  _l_qb.w
#define q9  _l_qc.x
#define q10 _l_qc.y
#define q11 _l_qc.z
#define q12 _l_qc.w
#define q13 _l_qd.x
#define q14 _l_qd.y
#define q15 _l_qd.z
#define q16 _l_qd.w
#define q17 _l_qe.x
#define q18 _l_qe.y
#define q19 _l_qe.z
#define q20 _l_qe.w
#define q21 _l_qf.x
#define q22 _l_qf.y
#define q23 _l_qf.z
#define q24 _l_qf.w
#define q25 _l_qg.x
#define q26 _l_qg.y
#define q27 _l_qg.z
#define q28 _l_qg.w
#define q29 _l_qh.x
#define q30 _l_qh.y
#define q31 _l_qh.z
#define q32 _l_qh.w

// Next-gen MilkDrop Next uniforms available to enhanced presets
#define md_kick        _md_ext0.x
#define md_snare       _md_ext0.y
#define md_hihat       _md_ext0.z
#define md_is_drop     _md_ext0.w
#define md_bpm         _md_ext1.x
#define md_beat_phase  _md_ext1.y
#define md_bar_phase   _md_ext1.z
#define md_buildup     _md_ext1.w
#define md_stem_drums  _md_ext2.x
#define md_stem_bass   _md_ext2.y
#define md_stem_vocals _md_ext2.z
#define md_stem_other  _md_ext2.w
#define md_stereo_width _md_ext3.x
#define md_stereo_pan   _md_ext3.y
#define md_sub_bass     _md_ext3.z
#define md_onset        _md_ext3.w

// Built-in texsize_* aliases
#define texsize_main          _c7
#define texsize_noise_lq      _ts_noise_lq
#define texsize_noise_lq_lite _ts_noise_lq_lite
#define texsize_noise_mq      _ts_noise_mq
#define texsize_noise_hq      _ts_noise_hq
#define texsize_noisevol_lq   _ts_noisevol_lq
#define texsize_noisevol_hq   _ts_noisevol_hq

float lum(float c)  { return c; }
float lum(float2 c) { return dot(c, float2(0.5, 0.5)); }
float lum(float3 c) { return dot(c, float3(0.32, 0.49, 0.29)); }
float lum(float4 c) { return dot(c.xyz, float3(0.32, 0.49, 0.29)); }
float3 GetPixel(float2 u) { return _t_main.Sample(_s_fw, u).xyz; }
float3 GetBlur1(float2 u) { return _t_blur1.Sample(_s_fc, u).xyz * scale1 + bias1; }
float3 GetBlur2(float2 u) { return _t_blur2.Sample(_s_fc, u).xyz * scale2 + bias2; }
float3 GetBlur3(float2 u) { return _t_blur3.Sample(_s_fc, u).xyz * scale3 + bias3; }
)HLSL";

    // Map any preset-specific `texsize_<custom>` identifiers to their allocated disk texture slot!
    for (const auto& ts_ident : texsize_names) {
        const std::string low = ToLower(ts_ident);
        if (low == "texsize_main" || low == "texsize_noise_lq" || low == "texsize_noise_lq_lite" ||
            low == "texsize_noise_mq" || low == "texsize_noise_hq" ||
            low == "texsize_noisevol_lq" || low == "texsize_noisevol_hq") {
            continue;
        }
        std::string root = low.substr(8);
        // Handle randXX_prefix matching
        if (root.size() >= 6 && root.compare(0, 4, "rand") == 0 &&
            std::isdigit(static_cast<unsigned char>(root[4])) &&
            std::isdigit(static_cast<unsigned char>(root[5]))) {
            root = root.substr(0, 6);
        }
        auto it = resolver.DiskMap().find(root);
        if (it != resolver.DiskMap().end()) {
            p << "#define " << ts_ident << " _ts_disk" << it->second << "\n";
        } else {
            p << "#define " << ts_ident << " _ts_noise_mq\n";
        }
    }

    p << "\n";
    return p.str();
}

// Simple in-memory SPIR-V cache so switching back to a previously compiled preset is instantaneous
std::mutex g_cache_mutex;
std::unordered_map<std::string, MilkShaderCompileResult> g_shader_cache;

}  // namespace

std::string MilkHlslCompiler::GenerateDefaultWarpBody(float decay, bool tex_wrap) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "shader_body\n"
        "{\n"
        "    ret = tex2D(sampler%s_main, uv).xyz;\n"
        "    ret *= %.4f;\n"
        "}\n",
        tex_wrap ? "" : "_fc",
        std::clamp(decay, 0.0f, 1.0f));
    return std::string(buf);
}

std::string MilkHlslCompiler::GenerateDefaultCompBody(float gamma, float echo_alpha, float echo_zoom,
                                                      int echo_orient, float hue_shader,
                                                      bool brighten, bool darken, bool solarize, bool invert) {
    std::ostringstream ss;
    ss << "shader_body\n{\n";
    if (echo_alpha > 0.001f) {
        const float ox = (echo_orient % 2) ? -1.0f : 1.0f;
        const float oy = (echo_orient >= 2) ? -1.0f : 1.0f;
        const float inv_z = 1.0f / std::max(echo_zoom, 0.05f);
        ss << "    float2 uv_echo = (uv - 0.5) * " << inv_z << " * float2(" << ox << ", " << oy << ") + 0.5;\n";
        ss << "    ret = lerp(tex2D(sampler_fc_main, uv).xyz, tex2D(sampler_fc_main, uv_echo).xyz, "
           << std::clamp(echo_alpha, 0.0f, 1.0f) << ");\n";
    } else {
        ss << "    ret = tex2D(sampler_fc_main, uv).xyz;\n";
    }
    ss << "    ret *= " << std::clamp(gamma, 0.1f, 8.0f) << ";\n";
    if (hue_shader > 0.001f) {
        ss << "    ret *= lerp(float3(1.0, 1.0, 1.0), hue_shader, " << std::clamp(hue_shader, 0.0f, 1.0f) << ");\n";
    }
    if (brighten) ss << "    ret = sqrt(max(ret, 0.0));\n";
    if (darken)   ss << "    ret = ret * ret;\n";
    if (solarize) ss << "    ret = ret * (1.0 - ret) * 4.0;\n";
    if (invert)   ss << "    ret = 1.0 - ret;\n";
    ss << "}\n";
    return ss.str();
}

MilkShaderCompileResult MilkHlslCompiler::Compile(MilkShaderKind kind, const std::string& milk_shader_body) {
    const std::string cache_key = (kind == MilkShaderKind::Warp ? "W:" : "C:") + milk_shader_body;
    {
        std::lock_guard<std::mutex> lock(g_cache_mutex);
        auto it = g_shader_cache.find(cache_key);
        if (it != g_shader_cache.end()) {
            return it->second;
        }
    }

    MilkShaderCompileResult res;
    SamplerResolver resolver;

    // 1. Strip comments
    std::string work = StripComments(milk_shader_body);

    // 2. Strip legacy sampler/texsize declarations and collect texsize_* usages
    std::vector<std::string> texsize_names;
    work = StripLegacyDeclarationsAndCollectTexSizes(work, resolver, texsize_names);

    // 3. Rewrite tex2D/tex3D calls to bound Vulkan Texture + SamplerState shims
    work = RewriteTextureCalls(work, resolver);

    // Also note GetBlur1/2/3 usage so renderer knows which blur levels to run
    if (work.find("GetBlur3") != std::string::npos) resolver.Resolve("sampler_blur3");
    else if (work.find("GetBlur2") != std::string::npos) resolver.Resolve("sampler_blur2");
    else if (work.find("GetBlur1") != std::string::npos) resolver.Resolve("sampler_blur1");

    // 4. Expand `shader_body { ... }` into Vulkan HLSL PSMain
    std::string expanded;
    if (!ExpandShaderBody(work, kind, expanded)) {
        res.ok = false;
        res.log = "Malformed shader_body block (unmatched braces).";
        return res;
    }

    // 5. Assemble final Vulkan HLSL and compile to SPIR-V via glslang HLSL frontend
    res.generated_hlsl = BuildVulkanHlslPrelude(resolver, texsize_names) + expanded;
    res.disk_textures = resolver.DiskTextures();
    res.highest_blur_used = resolver.HighestBlur();

    auto spv = ShaderCompiler::CompileHLSL(ShaderStage::Fragment, res.generated_hlsl, "PSMain");
    res.ok = spv.ok;
    res.spirv = std::move(spv.spirv);
    res.log = std::move(spv.log);

    if (res.ok) {
        std::lock_guard<std::mutex> lock(g_cache_mutex);
        if (g_shader_cache.size() > 512) g_shader_cache.clear();
        g_shader_cache[cache_key] = res;
    }
    return res;
}

}  // namespace md::shader
