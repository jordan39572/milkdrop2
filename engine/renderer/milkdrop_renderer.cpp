#include "engine/renderer/milkdrop_renderer.h"

#include "engine/shader/milk_hlsl_compiler.h"
#include "engine/shader/shader_compiler.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

namespace md::renderer {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr uint32_t kCompGridX = 32;
constexpr uint32_t kCompGridY = 24;

// -----------------------------------------------------------------------------
// Built-in Vulkan GLSL 450 Shaders
// -----------------------------------------------------------------------------

// Unified vertex shader for MilkDrop Warp & Comp grids (matches MilkHlslCompiler's PSInput!)
const char* kMilkGridVertGlsl = R"GLSL(
#version 450
layout(location = 0) in vec2 inPos;
layout(location = 1) in vec4 inDiffuse;
layout(location = 2) in vec4 inUv;
layout(location = 3) in vec2 inRadAng;

layout(location = 0) out vec4 vDiffuse;
layout(location = 1) out vec4 vUv;
layout(location = 2) out vec2 vRadAng;

void main() {
    gl_Position = vec4(inPos, 0.0, 1.0);
    vDiffuse = inDiffuse;
    vUv = inUv;
    vRadAng = inRadAng;
}
)GLSL";

// Built-in Showcase Warp Fragment Shader (used when no .milk preset is active)
const char* kShowcaseWarpFragGlsl = R"GLSL(
#version 450
layout(location = 0) in vec4 vDiffuse;
layout(location = 1) in vec4 vUv;
layout(location = 2) in vec2 vRadAng;

layout(location = 0) out vec4 outColor;

layout(std140, set = 0, binding = 0) uniform PostFxUBO {
    vec4 time_params;
    vec4 legacy_audio;
    vec4 onset_params;
    vec4 stem_params;
    vec4 music_params;
    vec4 stereo_params;
    vec4 postfx_params;
    vec4 quality_params;
    vec4 texsize_main;
} u;

layout(set = 0, binding = 1) uniform sampler2D sampler_main;
layout(set = 0, binding = 2) uniform sampler2D sampler_blur1;
layout(set = 0, binding = 3) uniform sampler2D sampler_noise2d;
layout(set = 0, binding = 4) uniform sampler3D sampler_noise3d;

vec3 hsv2rgb(vec3 c) {
    vec3 p = abs(fract(c.xxx + vec3(0.0, 2.0/3.0, 1.0/3.0)) * 6.0 - 3.0);
    return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}

void main() {
    float t = u.time_params.x;
    int scene = int(u.time_params.w + 0.5);
    float kick = u.onset_params.x;
    float snare = u.onset_params.y;
    float drop = u.onset_params.w;
    float s_drums = u.stem_params.x;
    float s_vocals = u.stem_params.z;
    float decay = u.stereo_params.z;
    float warp_scale = u.stereo_params.w;

    vec2 uv = vUv.xy;
    vec2 uv_orig = vUv.zw;
    float rad = vRadAng.x;

    vec3 n3 = texture(sampler_noise3d, vec3(uv_orig * 1.4, t * 0.08 + kick * 0.03)).xyz - 0.5;
    vec2 n2 = texture(sampler_noise2d, uv_orig * 2.2 + vec2(t * 0.03, -t * 0.02)).xy - 0.5;

    if (scene == 0) {
        uv += vec2(-n3.y, n3.x) * (0.0045 + 0.006 * kick) * warp_scale;
    } else if (scene == 1) {
        float ripple = sin(rad * 18.0 - t * 4.5 - kick * 4.0) * 0.0025 * (0.5 + s_drums);
        uv += normalize(uv - 0.5 + 1e-4) * ripple * warp_scale + n2 * 0.003 * warp_scale;
    } else if (scene == 2) {
        vec3 b = texture(sampler_blur1, uv_orig).rgb;
        float lum = dot(b, vec3(0.299, 0.587, 0.114));
        vec2 grad = vec2(cos(lum * 6.2831 + t * 0.6), sin(lum * 6.2831 + t * 0.6));
        uv += (grad * 0.0042 + n3.xy * 0.007) * (0.7 + 0.5 * kick + 0.4 * s_vocals) * warp_scale;
    } else if (scene == 3) {
        vec2 cell = fract(uv_orig * 8.0) - 0.5;
        uv += cell * (0.003 + 0.010 * kick + 0.012 * drop) * warp_scale;
    } else {
        uv += n3.xy * (0.0038 + 0.003 * s_vocals) * warp_scale;
    }

    float split = (0.0008 + 0.0032 * kick + 0.0055 * drop) * u.postfx_params.w;
    vec2 dir = normalize(uv - 0.5 + 1e-4);
    vec3 prev;
    prev.r = texture(sampler_main, uv + dir * split).r;
    prev.g = texture(sampler_main, uv).g;
    prev.b = texture(sampler_main, uv - dir * split).b;

    vec3 blur_fb = texture(sampler_blur1, uv).rgb;
    vec3 col = mix(prev, blur_fb, 0.07 + 0.05 * snare);

    float beat_boost = 1.0 + 0.045 * kick + 0.08 * drop;
    col *= clamp(decay * beat_boost, 0.80, 0.996);

    float hue = fract(t * 0.05 + rad * 0.35 + u.music_params.z * 0.25 + float(scene) * 0.21);
    vec3 accent = hsv2rgb(vec3(hue, 0.78, 1.0));
    col += accent * (0.004 * s_vocals + 0.008 * drop) * exp(-rad * 2.2);

    outColor = vec4(clamp(col, vec3(0.0), vec3(8.0)), 1.0);
}
)GLSL";

const char* kPrimVertGlsl = R"GLSL(
#version 450
layout(location = 0) in vec2 inPos;
layout(location = 1) in vec4 inColor;
layout(location = 0) out vec4 vColor;
void main() {
    gl_Position = vec4(inPos, 0.0, 1.0);
    vColor = inColor;
}
)GLSL";

const char* kPrimFragGlsl = R"GLSL(
#version 450
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 outColor;
void main() {
    outColor = vColor;
}
)GLSL";

const char* kTexShapeVertGlsl = R"GLSL(
#version 450
layout(location = 0) in vec2 inPos;
layout(location = 1) in vec2 inUv;
layout(location = 2) in vec4 inColor;
layout(location = 0) out vec2 vUv;
layout(location = 1) out vec4 vColor;
void main() {
    gl_Position = vec4(inPos, 0.0, 1.0);
    vUv = inUv;
    vColor = inColor;
}
)GLSL";

const char* kTexShapeFragGlsl = R"GLSL(
#version 450
layout(location = 0) in vec2 vUv;
layout(location = 1) in vec4 vColor;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D uTex;
void main() {
    vec4 t = texture(uTex, vUv);
    outColor = vec4(t.rgb * vColor.rgb, vColor.a);
}
)GLSL";

const char* kFullscreenVertGlsl = R"GLSL(
#version 450
layout(location = 0) out vec2 vUv;
void main() {
    vec2 pos = vec2((gl_VertexIndex == 1) ? 3.0 : -1.0,
                    (gl_VertexIndex == 2) ? 3.0 : -1.0);
    gl_Position = vec4(pos, 0.0, 1.0);
    vUv = pos * 0.5 + 0.5;
}
)GLSL";

const char* kBlurFragGlsl = R"GLSL(
#version 450
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D uSrc;
layout(push_constant) uniform BlurPC {
    vec4 texel_size;
} pc;
void main() {
    vec2 ts = pc.texel_size.xy * pc.texel_size.z;
    vec3 c  = texture(uSrc, vUv).rgb * 0.25;
    c += texture(uSrc, vUv + vec2(-ts.x, -ts.y)).rgb * 0.125;
    c += texture(uSrc, vUv + vec2( ts.x, -ts.y)).rgb * 0.125;
    c += texture(uSrc, vUv + vec2(-ts.x,  ts.y)).rgb * 0.125;
    c += texture(uSrc, vUv + vec2( ts.x,  ts.y)).rgb * 0.125;
    c += texture(uSrc, vUv + vec2( 2.0 * ts.x, 0.0)).rgb * 0.0625;
    c += texture(uSrc, vUv + vec2(-2.0 * ts.x, 0.0)).rgb * 0.0625;
    c += texture(uSrc, vUv + vec2(0.0,  2.0 * ts.y)).rgb * 0.0625;
    c += texture(uSrc, vUv + vec2(0.0, -2.0 * ts.y)).rgb * 0.0625;
    outColor = vec4(max(c, vec3(0.0)), 1.0);
}
)GLSL";

// Final HDR Post-FX Finish Pass for .milk Presets (blends classic MilkDrop output with beat-reactive HDR bloom + ACES!)
const char* kPresetPostFxFragGlsl = R"GLSL(
#version 450
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

layout(std140, set = 0, binding = 0) uniform PostFxUBO {
    vec4 time_params;
    vec4 legacy_audio;
    vec4 onset_params;
    vec4 stem_params;
    vec4 music_params;
    vec4 stereo_params;
    vec4 postfx_params;
    vec4 quality_params;
    vec4 texsize_main;
} u;

layout(set = 0, binding = 1) uniform sampler2D sampler_comp;
layout(set = 0, binding = 2) uniform sampler2D sampler_blur0;
layout(set = 0, binding = 3) uniform sampler2D sampler_blur1;
layout(set = 0, binding = 4) uniform sampler2D sampler_blur2;
layout(set = 0, binding = 5) uniform sampler2D sampler_blur3;
layout(set = 0, binding = 6) uniform sampler2D sampler_blur4;
layout(set = 0, binding = 7) uniform sampler2D sampler_blur5;
layout(set = 0, binding = 8) uniform sampler2D sampler_noise2d;

vec3 ACESFilm(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    float t = u.time_params.x;
    float aspect = u.time_params.z;
    float kick = u.onset_params.x;
    float snare = u.onset_params.y;
    float drop = u.onset_params.w;
    float buildup = u.music_params.w;

    float bloom_str = u.postfx_params.x;
    float bloom_thresh = u.postfx_params.y;
    float exposure = u.postfx_params.z;
    float chroma_str = u.postfx_params.w;
    float vignette_str = u.quality_params.x;
    float bloom_taps = u.quality_params.y;
    float halation = u.quality_params.z;
    float hdr_enhance = clamp(u.quality_params.w, 0.0, 1.0);

    vec2 p = vUv - 0.5;
    float rad = length(vec2(p.x * aspect, p.y));

    // Subtle kick & drop zoom punch when HDR Enhance > 0
    float cam_zoom = 1.0 / (1.0 + (0.018 * kick + 0.05 * drop) * hdr_enhance);
    vec2 uv = p * cam_zoom + 0.5;

    // Chromatic punch on heavy kicks & drops
    float ca = (0.001 + 0.007 * kick + 0.016 * drop) * chroma_str * hdr_enhance * rad;
    vec2 ca_dir = normalize(p + 1e-4) * ca;

    vec3 base_col;
    base_col.r = texture(sampler_comp, uv + ca_dir).r;
    base_col.g = texture(sampler_comp, uv).g;
    base_col.b = texture(sampler_comp, uv - ca_dir).b;

    // Authentic classic MilkDrop output (gamma-space pass-through)
    vec3 classic_col = clamp(base_col, 0.0, 1.0);

    // Beat-reactive HDR Bloom from the 6-level RGBA16F blur pyramid
    vec3 b0 = texture(sampler_blur0, uv).rgb;
    vec3 b1 = texture(sampler_blur1, uv).rgb;
    vec3 b2 = texture(sampler_blur2, uv).rgb;
    vec3 b3 = texture(sampler_blur3, uv).rgb;
    vec3 b4 = texture(sampler_blur4, uv).rgb;
    vec3 b5 = texture(sampler_blur5, uv).rgb;

    vec3 bloom = max(b0 - bloom_thresh, vec3(0.0)) * 0.30 +
                 max(b1 - bloom_thresh * 0.85, vec3(0.0)) * 0.26 +
                 max(b2 - bloom_thresh * 0.70, vec3(0.0)) * 0.22;
    if (bloom_taps >= 4.0) bloom += max(b3 - bloom_thresh * 0.55, vec3(0.0)) * 0.18;
    if (bloom_taps >= 5.0) bloom += max(b4 - bloom_thresh * 0.45, vec3(0.0)) * 0.14;
    if (bloom_taps >= 6.0) bloom += max(b5 - bloom_thresh * 0.35, vec3(0.0)) * 0.10;

    float dyn_bloom = bloom_str * (1.0 + 0.45 * kick + 0.85 * drop + 0.20 * snare);
    // Treat classic preset colors in perceptual space -> linearize gently before ACES
    vec3 linear_hdr = pow(max(base_col, vec3(0.0)), vec3(1.65)) + bloom * dyn_bloom;
    if (halation > 0.5) {
        linear_hdr += vec3(1.12, 0.80, 0.58) * max(b3 + b4 - 0.7, vec3(0.0)) * 0.10 * (1.0 + 0.5 * kick);
    }

    float vig = 1.0 - smoothstep(0.50, 1.38, rad) * (vignette_str + 0.12 * buildup) * hdr_enhance;
    vec3 enhanced = pow(ACESFilm(linear_hdr * exposure * (1.0 + 0.08 * kick + 0.16 * drop)), vec3(1.0 / 2.0));
    vec3 final_col = mix(classic_col, enhanced, hdr_enhance) * vig;

    float dither = (texture(sampler_noise2d, vUv * 5.0 + fract(t)).r - 0.5) / 255.0;
    outColor = vec4(clamp(final_col + dither, 0.0, 1.0), 1.0);
}
)GLSL";

// Showcase mode composite shader (from Phase 1)
const char* kShowcaseCompFragGlsl = R"GLSL(
#version 450
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

layout(std140, set = 0, binding = 0) uniform PostFxUBO {
    vec4 time_params;
    vec4 legacy_audio;
    vec4 onset_params;
    vec4 stem_params;
    vec4 music_params;
    vec4 stereo_params;
    vec4 postfx_params;
    vec4 quality_params;
    vec4 texsize_main;
} u;

layout(set = 0, binding = 1) uniform sampler2D sampler_main;
layout(set = 0, binding = 2) uniform sampler2D sampler_blur0;
layout(set = 0, binding = 3) uniform sampler2D sampler_blur1;
layout(set = 0, binding = 4) uniform sampler2D sampler_blur2;
layout(set = 0, binding = 5) uniform sampler2D sampler_blur3;
layout(set = 0, binding = 6) uniform sampler2D sampler_blur4;
layout(set = 0, binding = 7) uniform sampler2D sampler_blur5;
layout(set = 0, binding = 8) uniform sampler2D sampler_noise2d;

vec3 ACESFilm(vec3 x) {
    const float a = 2.51; const float b = 0.03; const float c = 2.43; const float d = 0.59; const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec2 KaleidoUV(vec2 uv, float segments, float rot) {
    vec2 p = uv - 0.5;
    float r = length(p);
    float a = atan(p.y, p.x) + rot;
    float seg = 6.2831853 / segments;
    a = abs(mod(a, seg) - seg * 0.5);
    return vec2(cos(a), sin(a)) * r + 0.5;
}

void main() {
    float t = u.time_params.x;
    int scene = int(u.time_params.w + 0.5);
    float kick = u.onset_params.x;
    float snare = u.onset_params.y;
    float drop = u.onset_params.w;
    float s_vocals = u.stem_params.z;
    float buildup = u.music_params.w;

    float bloom_str = u.postfx_params.x;
    float bloom_thresh = u.postfx_params.y;
    float exposure = u.postfx_params.z;
    float chroma_str = u.postfx_params.w;
    float vignette_str = u.quality_params.x;
    float bloom_taps = u.quality_params.y;
    float halation = u.quality_params.z;

    vec2 p = vUv - 0.5;
    float rad = length(vec2(p.x * u.time_params.z, p.y));
    float cam_zoom = 1.0 / (1.0 + 0.035 * kick + 0.08 * drop - 0.03 * buildup);
    vec2 uv = p * cam_zoom + 0.5;

    if (scene == 1) uv = KaleidoUV(uv, 6.0, t * 0.12 + kick * 0.08);
    else if (scene == 3) uv = mix(uv, abs(uv - 0.5) * 1.4 + 0.15, 0.22 + 0.15 * snare);

    float ca = (0.002 + 0.011 * kick + 0.022 * drop) * chroma_str * rad;
    vec2 ca_dir = normalize(p + 1e-4) * ca;

    vec3 main_col;
    main_col.r = texture(sampler_main, uv + ca_dir).r;
    main_col.g = texture(sampler_main, uv).g;
    main_col.b = texture(sampler_main, uv - ca_dir).b;

    vec2 echo_uv = (uv - 0.5) * 0.88 + 0.5;
    vec3 echo_col = texture(sampler_main, vec2(1.0 - echo_uv.x, echo_uv.y)).rgb;
    main_col = mix(main_col, max(main_col, echo_col * 0.75), 0.18 + 0.12 * s_vocals);

    vec3 b0 = texture(sampler_blur0, uv).rgb;
    vec3 b1 = texture(sampler_blur1, uv).rgb;
    vec3 b2 = texture(sampler_blur2, uv).rgb;
    vec3 b3 = texture(sampler_blur3, uv).rgb;
    vec3 b4 = texture(sampler_blur4, uv).rgb;
    vec3 b5 = texture(sampler_blur5, uv).rgb;

    vec3 bloom = max(b0 - bloom_thresh, vec3(0.0)) * 0.35 +
                 max(b1 - bloom_thresh * 0.85, vec3(0.0)) * 0.30 +
                 max(b2 - bloom_thresh * 0.70, vec3(0.0)) * 0.25;
    if (bloom_taps >= 4.0) bloom += max(b3 - bloom_thresh * 0.55, vec3(0.0)) * 0.22;
    if (bloom_taps >= 5.0) bloom += max(b4 - bloom_thresh * 0.45, vec3(0.0)) * 0.18;
    if (bloom_taps >= 6.0) bloom += max(b5 - bloom_thresh * 0.35, vec3(0.0)) * 0.15;

    vec3 hdr = main_col + bloom * bloom_str * (1.0 + 0.45 * kick + 0.90 * drop + 0.25 * snare);
    if (halation > 0.5) hdr += vec3(1.15, 0.78, 0.55) * max(b3 + b4 - 0.6, vec3(0.0)) * 0.14;
    hdr *= 1.0 - smoothstep(0.45, 1.35, rad) * (vignette_str + 0.18 * buildup);

    vec3 srgb = pow(ACESFilm(hdr * exposure * (1.0 + 0.12 * kick + 0.22 * drop)), vec3(1.0 / 2.2));
    float dither = (texture(sampler_noise2d, vUv * 5.0 + fract(t)).r - 0.5) / 255.0;
    outColor = vec4(clamp(srgb + dither, 0.0, 1.0), 1.0);
}
)GLSL";

glm::vec3 HsvToRgb(float h, float s, float v) {
    h = h - std::floor(h);
    const float c = v * s;
    const float x = c * (1.0f - std::fabs(std::fmod(h * 6.0f, 2.0f) - 1.0f));
    const float m = v - c;
    glm::vec3 rgb(0.0f);
    switch (static_cast<int>(h * 6.0f) % 6) {
        case 0: rgb = {c, x, 0}; break;
        case 1: rgb = {x, c, 0}; break;
        case 2: rgb = {0, c, x}; break;
        case 3: rgb = {0, x, c}; break;
        case 4: rgb = {x, 0, c}; break;
        default: rgb = {c, 0, x}; break;
    }
    return rgb + glm::vec3(m);
}

float Rand01() {
    static std::mt19937 rng{0xBEEF2026u};
    static std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    return dist(rng);
}

void ComputeSafeBlurMinMax(const md::preset::EvaluatedFrameState& pf, float bmin[3], float bmax[3]) {
    bmin[0] = pf.blur1_min; bmin[1] = pf.blur2_min; bmin[2] = pf.blur3_min;
    bmax[0] = pf.blur1_max; bmax[1] = pf.blur2_max; bmax[2] = pf.blur3_max;
    constexpr float kMinGap = 0.1f;
    if (bmax[0] - bmin[0] < kMinGap) { bmin[0] = 0.0f; bmax[0] = 1.0f; }
    bmin[1] = std::max(bmin[0], bmin[1]); bmax[1] = std::min(bmax[0], bmax[1]);
    if (bmax[1] - bmin[1] < kMinGap) { bmin[1] = bmin[0]; bmax[1] = bmax[0]; }
    bmin[2] = std::max(bmin[1], bmin[2]); bmax[2] = std::min(bmax[1], bmax[2]);
    if (bmax[2] - bmin[2] < kMinGap) { bmin[2] = bmin[1]; bmax[2] = bmax[1]; }
}

}  // namespace

const char* ShowcaseSceneName(ShowcaseScene scene) {
    switch (scene) {
        case ShowcaseScene::NeonBassVortex:         return "Neon Bass Vortex";
        case ShowcaseScene::KaleidoscopeHyperspace: return "Kaleidoscope Hyperspace";
        case ShowcaseScene::LiquidChromaticPlasma:  return "Liquid Chromatic Plasma";
        case ShowcaseScene::SubwooferShockwaveGrid: return "Subwoofer Shockwave Grid";
        case ShowcaseScene::CosmicAmbientDrift:     return "Cosmic Ambient Drift";
        default:                                    return "Unknown";
    }
}

MilkDropRenderer::MilkDropRenderer(VulkanContext& ctx) : ctx_(ctx), tex_mgr_(ctx) {}

MilkDropRenderer::~MilkDropRenderer() {
    Shutdown();
}

bool MilkDropRenderer::Init(QualityTier initial_tier) {
    current_tier_ = initial_tier;
    cpu_prim_add_.reserve(kMaxPrimVertices);
    cpu_prim_alpha_.reserve(kMaxPrimVertices);
    cpu_tex_add_.reserve(kMaxTexShapeVertices);
    cpu_tex_alpha_.reserve(kMaxTexShapeVertices);

    if (!tex_mgr_.Init()) {
        last_error_ = "TextureManager::Init failed.";
        return false;
    }
    if (!CreateOffscreenRenderPasses()) return false;
    if (!CreateDescriptorInfrastructure()) return false;

    for (uint32_t i = 0; i < VulkanContext::kMaxFramesInFlight; ++i) {
        auto mk_host_buf = [&](VkDeviceSize sz, VkBufferUsageFlags usage, AllocatedBuffer& out) {
            return ctx_.CreateBuffer(sz, usage,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, out, true);
        };
        if (!mk_host_buf(sizeof(PostFxUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, postfx_ubo_[i]) ||
            !mk_host_buf(sizeof(PrimVertex) * kMaxPrimVertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, prim_add_vbo_[i]) ||
            !mk_host_buf(sizeof(PrimVertex) * kMaxPrimVertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, prim_alpha_vbo_[i]) ||
            !mk_host_buf(sizeof(TexShapeVertex) * kMaxTexShapeVertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, tex_shape_add_vbo_[i]) ||
            !mk_host_buf(sizeof(TexShapeVertex) * kMaxTexShapeVertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, tex_shape_alpha_vbo_[i]) ||
            !mk_host_buf(sizeof(MilkGridVertex) * (kCompGridX + 1) * (kCompGridY + 1), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, comp_vbo_[i])) {
            last_error_ = "Failed to allocate per-frame dynamic buffers.";
            return false;
        }
    }

    // Build static Comp grid index buffer (32x24 cells)
    {
        const uint32_t cols = kCompGridX + 1;
        cpu_comp_verts_.resize(cols * (kCompGridY + 1));
        std::vector<uint32_t> idx;
        idx.reserve(kCompGridX * kCompGridY * 6);
        for (uint32_t y = 0; y < kCompGridY; ++y) {
            for (uint32_t x = 0; x < kCompGridX; ++x) {
                const uint32_t i0 = y * cols + x, i1 = i0 + 1, i2 = i0 + cols, i3 = i2 + 1;
                idx.push_back(i0); idx.push_back(i2); idx.push_back(i1);
                idx.push_back(i1); idx.push_back(i2); idx.push_back(i3);
            }
        }
        comp_index_count_ = static_cast<uint32_t>(idx.size());
        if (!ctx_.CreateBuffer(sizeof(uint32_t) * idx.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                               comp_ibo_, true)) {
            last_error_ = "Failed to allocate comp index buffer.";
            return false;
        }
        std::memcpy(comp_ibo_.mapped, idx.data(), sizeof(uint32_t) * idx.size());
    }

    if (!CreateCorePipelines()) return false;
    if (!CreateQualityDependentResources()) return false;
    return true;
}

void MilkDropRenderer::Shutdown() {
    ctx_.WaitIdle();
    DestroyPresetSlot(old_preset_);
    DestroyPresetSlot(curr_preset_);
    DestroyQualityDependentResources();
    DestroyCorePipelines();

    const VkDevice dev = ctx_.Device();
    if (dev != VK_NULL_HANDLE) {
        if (milk_grid_vs_mod_) { vkDestroyShaderModule(dev, milk_grid_vs_mod_, nullptr); milk_grid_vs_mod_ = VK_NULL_HANDLE; }
        for (uint32_t i = 0; i < VulkanContext::kMaxFramesInFlight; ++i) {
            ctx_.DestroyBuffer(postfx_ubo_[i]);
            ctx_.DestroyBuffer(prim_add_vbo_[i]);
            ctx_.DestroyBuffer(prim_alpha_vbo_[i]);
            ctx_.DestroyBuffer(tex_shape_add_vbo_[i]);
            ctx_.DestroyBuffer(tex_shape_alpha_vbo_[i]);
            ctx_.DestroyBuffer(comp_vbo_[i]);
        }
        ctx_.DestroyBuffer(comp_ibo_);
        if (core_desc_pool_) { vkDestroyDescriptorPool(dev, core_desc_pool_, nullptr); core_desc_pool_ = VK_NULL_HANDLE; }
        auto ddsl = [&](VkDescriptorSetLayout& l) { if (l) { vkDestroyDescriptorSetLayout(dev, l, nullptr); l = VK_NULL_HANDLE; } };
        ddsl(milk_dsl_);
        ddsl(showcase_warp_dsl_);
        ddsl(tex_shape_dsl_);
        ddsl(blur_dsl_);
        ddsl(postfx_dsl_);
        if (hdr_render_pass_) { vkDestroyRenderPass(dev, hdr_render_pass_, nullptr); hdr_render_pass_ = VK_NULL_HANDLE; }
    }
    tex_mgr_.Shutdown();
}

void MilkDropRenderer::SetTextureSearchDirs(const std::vector<std::filesystem::path>& dirs) {
    tex_mgr_.SetSearchDirectories(dirs);
}

bool MilkDropRenderer::SetQualityTier(QualityTier tier) {
    if (tier == current_tier_) return true;
    ctx_.WaitIdle();
    current_tier_ = tier;
    DestroyQualityDependentResources();
    if (!CreateQualityDependentResources()) return false;
    if (curr_preset_) UpdatePresetSlotDescriptorSets(*curr_preset_);
    if (old_preset_) UpdatePresetSlotDescriptorSets(*old_preset_);
    return true;
}

bool MilkDropRenderer::OnSwapchainRecreated() {
    ctx_.WaitIdle();
    DestroyCorePipelines();
    if (!CreateCorePipelines()) return false;
    if (CurrentProfile().match_viewport_up_to_cap) {
        DestroyQualityDependentResources();
        if (!CreateQualityDependentResources()) return false;
        if (curr_preset_) UpdatePresetSlotDescriptorSets(*curr_preset_);
        if (old_preset_) UpdatePresetSlotDescriptorSets(*old_preset_);
    }
    return true;
}

void MilkDropRenderer::AddWarpImpulse(glm::vec2 uv, glm::vec2 delta_uv, float radius) {
    if (glm::length(delta_uv) < 1e-5f) return;
    if (impulses_.size() >= 32) impulses_.erase(impulses_.begin());
    WarpImpulse imp;
    imp.pos = glm::clamp(uv, glm::vec2(0.0f), glm::vec2(1.0f));
    imp.vel = glm::clamp(delta_uv * 2.4f, glm::vec2(-0.18f), glm::vec2(0.18f));
    imp.radius = radius;
    imp.max_age = 0.65f;
    impulses_.push_back(imp);
}

void MilkDropRenderer::NextScene() {
    scene_ = static_cast<ShowcaseScene>((static_cast<int>(scene_) + 1) % static_cast<int>(ShowcaseScene::Count));
    scene_timer_ = 0.0f;
}

void MilkDropRenderer::PrevScene() {
    const int n = static_cast<int>(ShowcaseScene::Count);
    scene_ = static_cast<ShowcaseScene>((static_cast<int>(scene_) + n - 1) % n);
    scene_timer_ = 0.0f;
}

void MilkDropRenderer::RandomScene() {
    static std::mt19937 rng{0x4D4432u};
    const int n = static_cast<int>(ShowcaseScene::Count);
    int next = static_cast<int>(scene_);
    if (n > 1) {
        std::uniform_int_distribution<int> dist(0, n - 2);
        const int r = dist(rng);
        next = (r >= next) ? (r + 1) : r;
    }
    scene_ = static_cast<ShowcaseScene>(next);
    scene_timer_ = 0.0f;
}

bool MilkDropRenderer::CreateOffscreenRenderPasses() {
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &ref;

    VkSubpassDependency deps[2]{};
    deps[0] = {VK_SUBPASS_EXTERNAL, 0, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
               VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, 0};
    deps[1] = {0, VK_SUBPASS_EXTERNAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, 0};

    VkRenderPassCreateInfo rp_ci{};
    rp_ci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rp_ci.attachmentCount = 1;
    rp_ci.pAttachments = &att;
    rp_ci.subpassCount = 1;
    rp_ci.pSubpasses = &subpass;
    rp_ci.dependencyCount = 2;
    rp_ci.pDependencies = deps;

    if (vkCreateRenderPass(ctx_.Device(), &rp_ci, nullptr, &hdr_render_pass_) != VK_SUCCESS) {
        last_error_ = "Failed to create HDR16F render pass.";
        return false;
    }
    return true;
}

bool MilkDropRenderer::CreateDescriptorInfrastructure() {
    const VkDevice dev = ctx_.Device();
    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;

    // 1. Unified 19-binding MilkDrop HLSL layout (matches MilkHlslCompiler prelude!)
    VkDescriptorSetLayoutBinding milk_b[19]{};
    milk_b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    for (uint32_t i = 1; i <= 4; ++i) {
        milk_b[i] = {i, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    }
    for (uint32_t i = 5; i <= 18; ++i) {
        milk_b[i] = {i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    }
    dsl_ci.bindingCount = 19;
    dsl_ci.pBindings = milk_b;
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &milk_dsl_) != VK_SUCCESS) return false;

    // 2. Showcase warp layout: 1 UBO + 4 combined image samplers
    VkDescriptorSetLayoutBinding sw_b[5]{};
    sw_b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    for (uint32_t i = 1; i <= 4; ++i) {
        sw_b[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    }
    dsl_ci.bindingCount = 5;
    dsl_ci.pBindings = sw_b;
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &showcase_warp_dsl_) != VK_SUCCESS) return false;

    // 3. Textured shape layout: 1 combined image sampler
    VkDescriptorSetLayoutBinding ts_b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    dsl_ci.bindingCount = 1;
    dsl_ci.pBindings = &ts_b;
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &tex_shape_dsl_) != VK_SUCCESS) return false;

    // 4. Blur layout: 1 combined image sampler
    VkDescriptorSetLayoutBinding blur_b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    dsl_ci.bindingCount = 1;
    dsl_ci.pBindings = &blur_b;
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &blur_dsl_) != VK_SUCCESS) return false;

    // 5. Post-FX layout: 1 UBO + 8 combined image samplers
    VkDescriptorSetLayoutBinding pf_b[9]{};
    pf_b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    for (uint32_t i = 1; i <= 8; ++i) {
        pf_b[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    }
    dsl_ci.bindingCount = 9;
    dsl_ci.pBindings = pf_b;
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &postfx_dsl_) != VK_SUCCESS) return false;

    // Core descriptor pool
    VkDescriptorPoolSize pool_sizes[2]{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 192}
    };
    VkDescriptorPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_ci.maxSets = 48;
    pool_ci.poolSizeCount = 2;
    pool_ci.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(dev, &pool_ci, nullptr, &core_desc_pool_) != VK_SUCCESS) return false;

    auto alloc = [&](VkDescriptorSetLayout layout, VkDescriptorSet& out) -> bool {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = core_desc_pool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        return vkAllocateDescriptorSets(dev, &ai, &out) == VK_SUCCESS;
    };

    for (uint32_t f = 0; f < VulkanContext::kMaxFramesInFlight; ++f) {
        if (!alloc(postfx_dsl_, postfx_sets_preset_[f])) return false;
        for (uint32_t p = 0; p < 2; ++p) {
            if (!alloc(showcase_warp_dsl_, showcase_warp_sets_[f][p])) return false;
            if (!alloc(postfx_dsl_, postfx_sets_showcase_[f][p])) return false;
        }
    }
    for (uint32_t p = 0; p < 2; ++p) {
        if (!alloc(tex_shape_dsl_, tex_shape_sets_[p])) return false;
        for (uint32_t l = 0; l < kMaxBlurLevels; ++l) {
            if (!alloc(blur_dsl_, blur_sets_[p][l])) return false;
        }
    }

    // Pipeline layout for all dynamically compiled MilkDrop HLSL warp & comp pipelines
    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &milk_dsl_;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &milk_pipe_layout_) != VK_SUCCESS) return false;

    // Shared MilkDrop grid vertex shader module
    auto vs_res = md::shader::ShaderCompiler::CompileGLSL(md::shader::ShaderStage::Vertex, kMilkGridVertGlsl);
    if (!vs_res.ok) {
        last_error_ = "Failed to compile MilkDrop grid VS: " + vs_res.log;
        return false;
    }
    milk_grid_vs_mod_ = ctx_.CreateShaderModule(vs_res.spirv);
    return milk_grid_vs_mod_ != VK_NULL_HANDLE;
}

VkPipeline MilkDropRenderer::CreateMilkPixelPipeline(const std::vector<uint32_t>& frag_spirv, bool alpha_blend) {
    const VkDevice dev = ctx_.Device();
    VkShaderModule fs_mod = ctx_.CreateShaderModule(frag_spirv);
    if (!fs_mod) return VK_NULL_HANDLE;

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = milk_grid_vs_mod_;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs_mod;
    stages[1].pName = "PSMain";

    VkVertexInputBindingDescription bind{0, sizeof(MilkGridVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[4]{
        {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(MilkGridVertex, pos)},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(MilkGridVertex, diffuse)},
        {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(MilkGridVertex, uv)},
        {3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(MilkGridVertex, rad_ang)},
    };
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &bind;
    vi.vertexAttributeDescriptionCount = 4;
    vi.pVertexAttributeDescriptions = attrs;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rast{};
    rast.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rast.polygonMode = VK_POLYGON_MODE_FILL;
    rast.cullMode = VK_CULL_MODE_NONE;
    rast.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rast.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    if (alpha_blend) {
        cba.blendEnable = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
    }

    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn_ci{};
    dyn_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn_ci.dynamicStateCount = 2;
    dyn_ci.pDynamicStates = dyn;

    VkGraphicsPipelineCreateInfo gp{};
    gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp.stageCount = 2;
    gp.pStages = stages;
    gp.pVertexInputState = &vi;
    gp.pInputAssemblyState = &ia;
    gp.pViewportState = &vp;
    gp.pRasterizationState = &rast;
    gp.pMultisampleState = &ms;
    gp.pColorBlendState = &cb;
    gp.pDynamicState = &dyn_ci;
    gp.layout = milk_pipe_layout_;
    gp.renderPass = hdr_render_pass_;

    VkPipeline pipe = VK_NULL_HANDLE;
    vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gp, nullptr, &pipe);
    vkDestroyShaderModule(dev, fs_mod, nullptr);
    return pipe;
}

bool MilkDropRenderer::CreateCorePipelines() {
    const VkDevice dev = ctx_.Device();

    auto compile_mod = [&](md::shader::ShaderStage st, const char* src, const char* lbl) -> VkShaderModule {
        auto r = md::shader::ShaderCompiler::CompileGLSL(st, src);
        if (!r.ok) {
            last_error_ = std::string("Core shader compile failed (") + lbl + "): " + r.log;
            return VK_NULL_HANDLE;
        }
        return ctx_.CreateShaderModule(r.spirv);
    };

    VkShaderModule sw_fs = compile_mod(md::shader::ShaderStage::Fragment, kShowcaseWarpFragGlsl, "showcase_warp");
    VkShaderModule prim_vs = compile_mod(md::shader::ShaderStage::Vertex, kPrimVertGlsl, "prim_vs");
    VkShaderModule prim_fs = compile_mod(md::shader::ShaderStage::Fragment, kPrimFragGlsl, "prim_fs");
    VkShaderModule ts_vs = compile_mod(md::shader::ShaderStage::Vertex, kTexShapeVertGlsl, "tex_shape_vs");
    VkShaderModule ts_fs = compile_mod(md::shader::ShaderStage::Fragment, kTexShapeFragGlsl, "tex_shape_fs");
    VkShaderModule full_vs = compile_mod(md::shader::ShaderStage::Vertex, kFullscreenVertGlsl, "full_vs");
    VkShaderModule blur_fs = compile_mod(md::shader::ShaderStage::Fragment, kBlurFragGlsl, "blur_fs");
    VkShaderModule pf_fs = compile_mod(md::shader::ShaderStage::Fragment, kPresetPostFxFragGlsl, "preset_postfx");
    VkShaderModule sc_fs = compile_mod(md::shader::ShaderStage::Fragment, kShowcaseCompFragGlsl, "showcase_comp");

    auto cleanup = [&]() {
        for (auto m : {sw_fs, prim_vs, prim_fs, ts_vs, ts_fs, full_vs, blur_fs, pf_fs, sc_fs}) {
            if (m) vkDestroyShaderModule(dev, m, nullptr);
        }
    };
    if (!sw_fs || !prim_vs || !prim_fs || !ts_vs || !ts_fs || !full_vs || !blur_fs || !pf_fs || !sc_fs) {
        cleanup();
        return false;
    }

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1; pl_ci.pSetLayouts = &showcase_warp_dsl_;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &showcase_warp_pipe_layout_) != VK_SUCCESS) { cleanup(); return false; }

    pl_ci.setLayoutCount = 0; pl_ci.pSetLayouts = nullptr;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &prim_pipe_layout_) != VK_SUCCESS) { cleanup(); return false; }

    pl_ci.setLayoutCount = 1; pl_ci.pSetLayouts = &tex_shape_dsl_;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &tex_shape_pipe_layout_) != VK_SUCCESS) { cleanup(); return false; }

    VkPushConstantRange blur_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(BlurPushConstants)};
    pl_ci.setLayoutCount = 1; pl_ci.pSetLayouts = &blur_dsl_;
    pl_ci.pushConstantRangeCount = 1; pl_ci.pPushConstantRanges = &blur_pcr;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &blur_pipe_layout_) != VK_SUCCESS) { cleanup(); return false; }

    pl_ci.setLayoutCount = 1; pl_ci.pSetLayouts = &postfx_dsl_;
    pl_ci.pushConstantRangeCount = 0; pl_ci.pPushConstantRanges = nullptr;
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &postfx_pipe_layout_) != VK_SUCCESS) { cleanup(); return false; }

    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn_ci{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn};
    VkPipelineViewportStateCreateInfo vp_ci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
    VkPipelineRasterizationStateCreateInfo rast{};
    rast.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rast.polygonMode = VK_POLYGON_MODE_FILL;
    rast.cullMode = VK_CULL_MODE_NONE;
    rast.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rast.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};

    VkPipelineColorBlendAttachmentState blend_opaque{};
    blend_opaque.colorWriteMask = 0xF;
    VkPipelineColorBlendAttachmentState blend_add{};
    blend_add.colorWriteMask = 0xF; blend_add.blendEnable = VK_TRUE;
    blend_add.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA; blend_add.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    blend_add.colorBlendOp = VK_BLEND_OP_ADD;
    blend_add.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; blend_add.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    blend_add.alphaBlendOp = VK_BLEND_OP_ADD;
    VkPipelineColorBlendAttachmentState blend_alpha = blend_add;
    blend_alpha.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend_alpha.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;

    auto make_pipe = [&](VkShaderModule vs, VkShaderModule fs,
                         const VkPipelineVertexInputStateCreateInfo& vi,
                         const VkPipelineColorBlendAttachmentState& cba,
                         VkPipelineLayout layout, VkRenderPass rp, VkPipeline& out_p) -> bool {
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
        st[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.stageCount = 2; gp.pStages = st; gp.pVertexInputState = &vi; gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vp_ci; gp.pRasterizationState = &rast; gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cb; gp.pDynamicState = &dyn_ci; gp.layout = layout; gp.renderPass = rp;
        return vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gp, nullptr, &out_p) == VK_SUCCESS;
    };

    // Showcase warp pipeline
    VkVertexInputBindingDescription grid_bind{0, sizeof(MilkGridVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription grid_attrs[4]{
        {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(MilkGridVertex, pos)},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(MilkGridVertex, diffuse)},
        {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(MilkGridVertex, uv)},
        {3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(MilkGridVertex, rad_ang)},
    };
    VkPipelineVertexInputStateCreateInfo grid_vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &grid_bind, 4, grid_attrs};
    if (!make_pipe(milk_grid_vs_mod_, sw_fs, grid_vi, blend_opaque, showcase_warp_pipe_layout_, hdr_render_pass_, showcase_warp_pipeline_)) { cleanup(); return false; }

    // Untextured primitives (additive + alpha)
    VkVertexInputBindingDescription prim_bind{0, sizeof(PrimVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription prim_attrs[2]{
        {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(PrimVertex, pos)},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(PrimVertex, color)},
    };
    VkPipelineVertexInputStateCreateInfo prim_vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &prim_bind, 2, prim_attrs};
    if (!make_pipe(prim_vs, prim_fs, prim_vi, blend_add, prim_pipe_layout_, hdr_render_pass_, prim_additive_pipeline_) ||
        !make_pipe(prim_vs, prim_fs, prim_vi, blend_alpha, prim_pipe_layout_, hdr_render_pass_, prim_alpha_pipeline_)) { cleanup(); return false; }

    // Textured shapes (additive + alpha)
    VkVertexInputBindingDescription ts_bind{0, sizeof(TexShapeVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription ts_attrs[3]{
        {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(TexShapeVertex, pos)},
        {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(TexShapeVertex, uv)},
        {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(TexShapeVertex, color)},
    };
    VkPipelineVertexInputStateCreateInfo ts_vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &ts_bind, 3, ts_attrs};
    if (!make_pipe(ts_vs, ts_fs, ts_vi, blend_add, tex_shape_pipe_layout_, hdr_render_pass_, tex_shape_additive_pipeline_) ||
        !make_pipe(ts_vs, ts_fs, ts_vi, blend_alpha, tex_shape_pipe_layout_, hdr_render_pass_, tex_shape_alpha_pipeline_)) { cleanup(); return false; }

    // Fullscreen blur + Preset PostFX + Showcase Comp
    VkPipelineVertexInputStateCreateInfo empty_vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    if (!make_pipe(full_vs, blur_fs, empty_vi, blend_opaque, blur_pipe_layout_, hdr_render_pass_, blur_pipeline_) ||
        !make_pipe(full_vs, pf_fs, empty_vi, blend_opaque, postfx_pipe_layout_, ctx_.SwapchainRenderPass(), postfx_pipeline_) ||
        !make_pipe(full_vs, sc_fs, empty_vi, blend_opaque, postfx_pipe_layout_, ctx_.SwapchainRenderPass(), postfx_showcase_pipeline_)) {
        cleanup();
        return false;
    }

    cleanup();
    return true;
}

void MilkDropRenderer::DestroyCorePipelines() {
    const VkDevice dev = ctx_.Device();
    if (dev == VK_NULL_HANDLE) return;
    auto dp = [&](VkPipeline& p) { if (p) { vkDestroyPipeline(dev, p, nullptr); p = VK_NULL_HANDLE; } };
    auto dpl = [&](VkPipelineLayout& l) { if (l) { vkDestroyPipelineLayout(dev, l, nullptr); l = VK_NULL_HANDLE; } };

    dp(showcase_warp_pipeline_);
    dp(prim_additive_pipeline_);
    dp(prim_alpha_pipeline_);
    dp(tex_shape_additive_pipeline_);
    dp(tex_shape_alpha_pipeline_);
    dp(blur_pipeline_);
    dp(postfx_pipeline_);
    dp(postfx_showcase_pipeline_);

    dpl(showcase_warp_pipe_layout_);
    dpl(prim_pipe_layout_);
    dpl(tex_shape_pipe_layout_);
    dpl(blur_pipe_layout_);
    dpl(postfx_pipe_layout_);
}

bool MilkDropRenderer::CreateQualityDependentResources() {
    const QualityProfile& prof = CurrentProfile();
    const VkDevice dev = ctx_.Device();

    fb_width_ = prof.feedback_width;
    fb_height_ = prof.feedback_height;
    if (prof.match_viewport_up_to_cap) {
        const VkExtent2D sc = ctx_.SwapchainExtent();
        fb_width_ = std::clamp(std::max(prof.feedback_width, sc.width), 1024u, 3840u);
        fb_height_ = std::clamp(std::max(prof.feedback_height, sc.height), 1024u, 2160u);
    }

    const VkImageUsageFlags hdr_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    auto make_fb = [&](const AllocatedImage& img, VkFramebuffer& out_fb) -> bool {
        VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fci.renderPass = hdr_render_pass_; fci.attachmentCount = 1; fci.pAttachments = &img.view;
        fci.width = img.width; fci.height = img.height; fci.layers = 1;
        return vkCreateFramebuffer(dev, &fci, nullptr, &out_fb) == VK_SUCCESS;
    };

    for (uint32_t i = 0; i < 2; ++i) {
        if (!ctx_.CreateImage2D(fb_width_, fb_height_, VK_FORMAT_R16G16B16A16_SFLOAT, hdr_usage, vs_targets_[i]) ||
            !make_fb(vs_targets_[i], vs_fbs_[i])) {
            last_error_ = "Failed to allocate HDR16F ping-pong targets.";
            return false;
        }
    }
    if (!ctx_.CreateImage2D(fb_width_, fb_height_, VK_FORMAT_R16G16B16A16_SFLOAT, hdr_usage, comp_target_) ||
        !make_fb(comp_target_, comp_fb_)) {
        last_error_ = "Failed to allocate HDR16F composite target.";
        return false;
    }

    uint32_t bw = std::max(fb_width_ / 2, 16u);
    uint32_t bh = std::max(fb_height_ / 2, 16u);
    for (uint32_t l = 0; l < kMaxBlurLevels; ++l) {
        if (!ctx_.CreateImage2D(bw, bh, VK_FORMAT_R16G16B16A16_SFLOAT, hdr_usage, blur_targets_[l]) ||
            !make_fb(blur_targets_[l], blur_fbs_[l])) {
            last_error_ = "Failed to allocate HDR16F blur pyramid targets.";
            return false;
        }
        bw = std::max(bw / 2, 8u);
        bh = std::max(bh / 2, 8u);
    }

    ctx_.ImmediateSubmit([&](VkCommandBuffer cmd) {
        const VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        auto clear_img = [&](const AllocatedImage& img) {
            VulkanContext::TransitionImageLayout(cmd, img.image,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
            VulkanContext::TransitionImageLayout(cmd, img.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        };
        clear_img(vs_targets_[0]);
        clear_img(vs_targets_[1]);
        clear_img(comp_target_);
        for (uint32_t l = 0; l < kMaxBlurLevels; ++l) clear_img(blur_targets_[l]);
    });

    const uint32_t cols = prof.mesh_x + 1;
    const uint32_t rows = prof.mesh_y + 1;
    cpu_warp_verts_.resize(cols * rows);
    std::vector<uint32_t> indices;
    indices.reserve(static_cast<size_t>(prof.mesh_x) * prof.mesh_y * 6);
    for (uint32_t y = 0; y < prof.mesh_y; ++y) {
        for (uint32_t x = 0; x < prof.mesh_x; ++x) {
            const uint32_t i0 = y * cols + x, i1 = i0 + 1, i2 = i0 + cols, i3 = i2 + 1;
            indices.push_back(i0); indices.push_back(i2); indices.push_back(i1);
            indices.push_back(i1); indices.push_back(i2); indices.push_back(i3);
        }
    }
    warp_index_count_ = static_cast<uint32_t>(indices.size());

    for (uint32_t i = 0; i < VulkanContext::kMaxFramesInFlight; ++i) {
        if (!ctx_.CreateBuffer(sizeof(MilkGridVertex) * cpu_warp_verts_.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                               warp_vbo_[i], true)) return false;
    }
    if (!ctx_.CreateBuffer(sizeof(uint32_t) * indices.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                           warp_ibo_, true)) return false;
    std::memcpy(warp_ibo_.mapped, indices.data(), sizeof(uint32_t) * indices.size());

    UpdateCoreDescriptorSets();
    return true;
}

void MilkDropRenderer::DestroyQualityDependentResources() {
    const VkDevice dev = ctx_.Device();
    if (dev == VK_NULL_HANDLE) return;

    for (uint32_t i = 0; i < 2; ++i) {
        if (vs_fbs_[i]) { vkDestroyFramebuffer(dev, vs_fbs_[i], nullptr); vs_fbs_[i] = VK_NULL_HANDLE; }
        ctx_.DestroyImage(vs_targets_[i]);
    }
    if (comp_fb_) { vkDestroyFramebuffer(dev, comp_fb_, nullptr); comp_fb_ = VK_NULL_HANDLE; }
    ctx_.DestroyImage(comp_target_);
    for (uint32_t l = 0; l < kMaxBlurLevels; ++l) {
        if (blur_fbs_[l]) { vkDestroyFramebuffer(dev, blur_fbs_[l], nullptr); blur_fbs_[l] = VK_NULL_HANDLE; }
        ctx_.DestroyImage(blur_targets_[l]);
    }
    for (uint32_t i = 0; i < VulkanContext::kMaxFramesInFlight; ++i) ctx_.DestroyBuffer(warp_vbo_[i]);
    ctx_.DestroyBuffer(warp_ibo_);
    warp_index_count_ = 0;
}

void MilkDropRenderer::UpdateCoreDescriptorSets() {
    const VkDevice dev = ctx_.Device();
    const uint32_t active_blurs = std::clamp(CurrentProfile().blur_levels, 1u, kMaxBlurLevels);

    std::vector<VkWriteDescriptorSet> writes;
    std::vector<VkDescriptorBufferInfo> bufs;
    std::vector<VkDescriptorImageInfo> imgs;
    writes.reserve(192); bufs.reserve(32); imgs.reserve(192);

    auto add_ubo = [&](VkDescriptorSet dst, uint32_t b, VkBuffer buf, VkDeviceSize sz) {
        bufs.push_back({buf, 0, sz});
        writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dst, b, 0, 1,
                          VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bufs.back(), nullptr});
    };
    auto add_img = [&](VkDescriptorSet dst, uint32_t b, VkImageView view, VkSampler smp) {
        imgs.push_back({smp, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dst, b, 0, 1,
                          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imgs.back(), nullptr, nullptr});
    };

    for (uint32_t f = 0; f < VulkanContext::kMaxFramesInFlight; ++f) {
        // Preset Post-FX set reads comp_target_ + Blur[0..5]
        add_ubo(postfx_sets_preset_[f], 0, postfx_ubo_[f].buffer, sizeof(PostFxUBO));
        add_img(postfx_sets_preset_[f], 1, comp_target_.view, tex_mgr_.SamplerFC());
        for (uint32_t l = 0; l < kMaxBlurLevels; ++l) {
            add_img(postfx_sets_preset_[f], 2 + l, blur_targets_[std::min(l, active_blurs - 1)].view, tex_mgr_.SamplerFC());
        }
        add_img(postfx_sets_preset_[f], 8, tex_mgr_.NoiseMQ().image.view, tex_mgr_.SamplerFW());

        for (uint32_t p = 0; p < 2; ++p) {
            // Showcase warp set
            add_ubo(showcase_warp_sets_[f][p], 0, postfx_ubo_[f].buffer, sizeof(PostFxUBO));
            add_img(showcase_warp_sets_[f][p], 1, vs_targets_[p].view, tex_mgr_.SamplerFW());
            add_img(showcase_warp_sets_[f][p], 2, blur_targets_[0].view, tex_mgr_.SamplerFC());
            add_img(showcase_warp_sets_[f][p], 3, tex_mgr_.NoiseMQ().image.view, tex_mgr_.SamplerFW());
            add_img(showcase_warp_sets_[f][p], 4, tex_mgr_.NoiseVolLQ().image.view, tex_mgr_.SamplerFW());

            // Showcase composite set
            add_ubo(postfx_sets_showcase_[f][p], 0, postfx_ubo_[f].buffer, sizeof(PostFxUBO));
            add_img(postfx_sets_showcase_[f][p], 1, vs_targets_[p].view, tex_mgr_.SamplerFC());
            for (uint32_t l = 0; l < kMaxBlurLevels; ++l) {
                add_img(postfx_sets_showcase_[f][p], 2 + l, blur_targets_[std::min(l, active_blurs - 1)].view, tex_mgr_.SamplerFC());
            }
            add_img(postfx_sets_showcase_[f][p], 8, tex_mgr_.NoiseMQ().image.view, tex_mgr_.SamplerFW());
        }
    }

    for (uint32_t p = 0; p < 2; ++p) {
        add_img(tex_shape_sets_[p], 0, vs_targets_[p].view, tex_mgr_.SamplerFW());
        add_img(blur_sets_[p][0], 0, vs_targets_[p].view, tex_mgr_.SamplerFC());
        for (uint32_t l = 1; l < kMaxBlurLevels; ++l) {
            add_img(blur_sets_[p][l], 0, blur_targets_[l - 1].view, tex_mgr_.SamplerFC());
        }
    }

    vkUpdateDescriptorSets(dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void MilkDropRenderer::UpdatePresetSlotDescriptorSets(LoadedPresetSlot& slot) {
    const VkDevice dev = ctx_.Device();
    const uint32_t active_blurs = std::clamp(CurrentProfile().blur_levels, 1u, kMaxBlurLevels);

    // Map MilkDrop blur1/blur2/blur3 cleanly across the available blur pyramid
    const VkImageView blur1_v = blur_targets_[std::min(1u, active_blurs - 1)].view;
    const VkImageView blur2_v = blur_targets_[std::min(3u, active_blurs - 1)].view;
    const VkImageView blur3_v = blur_targets_[std::min(5u, active_blurs - 1)].view;

    std::vector<VkWriteDescriptorSet> writes;
    std::vector<VkDescriptorBufferInfo> bufs;
    std::vector<VkDescriptorImageInfo> imgs;
    writes.reserve(160); bufs.reserve(16); imgs.reserve(160);

    auto write_slot_set = [&](VkDescriptorSet dst, VkBuffer ubo_buf, VkImageView main_view,
                              const std::array<const GpuTextureInfo*, 4>& disk_tex) {
        bufs.push_back({ubo_buf, 0, sizeof(MilkDropShaderUBO)});
        writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dst, 0, 0, 1,
                          VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bufs.back(), nullptr});

        const VkSampler smps[4] = {tex_mgr_.SamplerFW(), tex_mgr_.SamplerFC(), tex_mgr_.SamplerPW(), tex_mgr_.SamplerPC()};
        for (uint32_t i = 0; i < 4; ++i) {
            imgs.push_back({smps[i], VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED});
            writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dst, 1 + i, 0, 1,
                              VK_DESCRIPTOR_TYPE_SAMPLER, &imgs.back(), nullptr, nullptr});
        }

        const VkImageView views[14] = {
            main_view, blur1_v, blur2_v, blur3_v,
            tex_mgr_.NoiseLQ().image.view, tex_mgr_.NoiseLQLite().image.view,
            tex_mgr_.NoiseMQ().image.view, tex_mgr_.NoiseHQ().image.view,
            tex_mgr_.NoiseVolLQ().image.view, tex_mgr_.NoiseVolHQ().image.view,
            disk_tex[0] ? disk_tex[0]->image.view : tex_mgr_.NoiseMQ().image.view,
            disk_tex[1] ? disk_tex[1]->image.view : tex_mgr_.NoiseMQ().image.view,
            disk_tex[2] ? disk_tex[2]->image.view : tex_mgr_.NoiseMQ().image.view,
            disk_tex[3] ? disk_tex[3]->image.view : tex_mgr_.NoiseMQ().image.view
        };
        for (uint32_t i = 0; i < 14; ++i) {
            imgs.push_back({VK_NULL_HANDLE, views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dst, 5 + i, 0, 1,
                              VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &imgs.back(), nullptr, nullptr});
        }
    };

    for (uint32_t f = 0; f < VulkanContext::kMaxFramesInFlight; ++f) {
        for (uint32_t p = 0; p < 2; ++p) {
            write_slot_set(slot.warp_sets[f][p], slot.warp_ubo[f].buffer, vs_targets_[p].view, slot.warp_disk_tex);
            write_slot_set(slot.comp_sets[f][p], slot.comp_ubo[f].buffer, vs_targets_[p].view, slot.comp_disk_tex);
        }
    }

    vkUpdateDescriptorSets(dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void MilkDropRenderer::DestroyPresetSlot(std::unique_ptr<LoadedPresetSlot>& slot) {
    if (!slot) return;
    const VkDevice dev = ctx_.Device();
    if (dev != VK_NULL_HANDLE) {
        if (slot->warp_pipe) vkDestroyPipeline(dev, slot->warp_pipe, nullptr);
        if (slot->warp_blend_pipe) vkDestroyPipeline(dev, slot->warp_blend_pipe, nullptr);
        if (slot->comp_pipe) vkDestroyPipeline(dev, slot->comp_pipe, nullptr);
        if (slot->comp_blend_pipe) vkDestroyPipeline(dev, slot->comp_blend_pipe, nullptr);
        if (slot->desc_pool) vkDestroyDescriptorPool(dev, slot->desc_pool, nullptr);
        for (uint32_t f = 0; f < VulkanContext::kMaxFramesInFlight; ++f) {
            ctx_.DestroyBuffer(slot->warp_ubo[f]);
            ctx_.DestroyBuffer(slot->comp_ubo[f]);
        }
    }
    slot.reset();
}

bool MilkDropRenderer::LoadMilkPreset(const md::preset::MilkPreset& preset, float blend_seconds) {
    auto slot = std::make_unique<LoadedPresetSlot>();
    slot->preset = preset;
    slot->start_time = anim_time_;
    slot->rand_preset = {Rand01(), Rand01(), Rand01(), Rand01()};

    // Initialize MilkDrop 20 preset rotation/translation matrices (matches state.cpp::RandomizePresetVars)
    for (int i = 0; i < 20; ++i) {
        slot->xlate[i] = {Rand01(), Rand01(), Rand01()};
        slot->rot_base[i] = {Rand01() * kTwoPi, Rand01() * kTwoPi, Rand01() * kTwoPi};
        float speed_scale = 1.0f;
        if (i < 4) speed_scale = 0.02f;
        else if (i < 8) speed_scale = 0.08f;
        else if (i < 12) speed_scale = 0.25f;
        else if (i < 16) speed_scale = 0.75f;
        else speed_scale = 2.0f;
        slot->rot_speed[i] = {(Rand01() - 0.5f) * speed_scale,
                              (Rand01() - 0.5f) * speed_scale,
                              (Rand01() - 0.5f) * speed_scale};
    }

    // 1. Compile EEL2 equations
    slot->eel.Init(preset);
    if (!slot->eel.CompiledCleanly()) {
        slot->diagnostics += slot->eel.Errors();
    }

    // 2. Compile Warp HLSL -> SPIR-V (or synthesize authentic MD1 default warp shader)
    md::shader::MilkShaderCompileResult warp_res;
    if (preset.HasCustomWarpShader()) {
        warp_res = md::shader::MilkHlslCompiler::Compile(md::shader::MilkShaderKind::Warp, preset.warp_shader_code);
        slot->custom_warp_ok = warp_res.ok;
        if (!warp_res.ok) {
            slot->warp_fallback = true;
            slot->diagnostics += "[Warp HLSL fallback] " + warp_res.log + "\n";
        }
    }
    if (!warp_res.ok) {
        const std::string def_warp = md::shader::MilkHlslCompiler::GenerateDefaultWarpBody(preset.decay, preset.tex_wrap);
        warp_res = md::shader::MilkHlslCompiler::Compile(md::shader::MilkShaderKind::Warp, def_warp);
    }

    // 3. Compile Comp HLSL -> SPIR-V (or synthesize authentic MD1 default comp shader)
    md::shader::MilkShaderCompileResult comp_res;
    if (preset.HasCustomCompShader()) {
        comp_res = md::shader::MilkHlslCompiler::Compile(md::shader::MilkShaderKind::Comp, preset.comp_shader_code);
        slot->custom_comp_ok = comp_res.ok;
        if (!comp_res.ok) {
            slot->comp_fallback = true;
            slot->diagnostics += "[Comp HLSL fallback] " + comp_res.log + "\n";
        }
    }
    if (!comp_res.ok) {
        const std::string def_comp = md::shader::MilkHlslCompiler::GenerateDefaultCompBody(
            preset.gamma_adj, preset.video_echo_alpha, preset.video_echo_zoom,
            preset.video_echo_orientation, preset.shader,
            preset.brighten, preset.darken, preset.solarize, preset.invert);
        comp_res = md::shader::MilkHlslCompiler::Compile(md::shader::MilkShaderKind::Comp, def_comp);
    }

    if (!warp_res.ok || !comp_res.ok) {
        last_error_ = "Failed to compile even fallback MilkDrop shaders.";
        return false;
    }

    slot->highest_blur_used = std::max(warp_res.highest_blur_used, comp_res.highest_blur_used);

    // 4. Resolve custom disk textures from Textures/
    size_t disk_count = 0;
    for (size_t i = 0; i < std::min<size_t>(4, warp_res.disk_textures.size()); ++i) {
        slot->warp_disk_tex[i] = &tex_mgr_.ResolveDiskTexture(warp_res.disk_textures[i]);
        ++disk_count;
    }
    for (size_t i = 0; i < std::min<size_t>(4, comp_res.disk_textures.size()); ++i) {
        slot->comp_disk_tex[i] = &tex_mgr_.ResolveDiskTexture(comp_res.disk_textures[i]);
        ++disk_count;
    }

    // 5. Allocate per-slot Vulkan pipelines, UBOs, and descriptor pool
    slot->warp_pipe = CreateMilkPixelPipeline(warp_res.spirv, false);
    slot->warp_blend_pipe = CreateMilkPixelPipeline(warp_res.spirv, true);
    slot->comp_pipe = CreateMilkPixelPipeline(comp_res.spirv, false);
    slot->comp_blend_pipe = CreateMilkPixelPipeline(comp_res.spirv, true);
    if (!slot->warp_pipe || !slot->warp_blend_pipe || !slot->comp_pipe || !slot->comp_blend_pipe) {
        DestroyPresetSlot(slot);
        last_error_ = "Failed to build Vulkan pipelines for preset.";
        return false;
    }

    for (uint32_t f = 0; f < VulkanContext::kMaxFramesInFlight; ++f) {
        if (!ctx_.CreateBuffer(sizeof(MilkDropShaderUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                               slot->warp_ubo[f], true) ||
            !ctx_.CreateBuffer(sizeof(MilkDropShaderUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                               slot->comp_ubo[f], true)) {
            DestroyPresetSlot(slot);
            return false;
        }
    }

    VkDescriptorPoolSize pool_sizes[3]{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 64},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 256}
    };
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = 16;
    pool_ci.poolSizeCount = 3;
    pool_ci.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(ctx_.Device(), &pool_ci, nullptr, &slot->desc_pool) != VK_SUCCESS) {
        DestroyPresetSlot(slot);
        return false;
    }

    for (uint32_t f = 0; f < VulkanContext::kMaxFramesInFlight; ++f) {
        for (uint32_t p = 0; p < 2; ++p) {
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = slot->desc_pool;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = &milk_dsl_;
            if (vkAllocateDescriptorSets(ctx_.Device(), &ai, &slot->warp_sets[f][p]) != VK_SUCCESS ||
                vkAllocateDescriptorSets(ctx_.Device(), &ai, &slot->comp_sets[f][p]) != VK_SUCCESS) {
                DestroyPresetSlot(slot);
                return false;
            }
        }
    }
    UpdatePresetSlotDescriptorSets(*slot);

    // 6. Swap into active slot (with smooth crossfade from previous preset!)
    ctx_.WaitIdle();
    const float dur = (blend_seconds >= 0.0f) ? blend_seconds : post_fx_.blend_duration;
    if (curr_preset_ && dur > 0.05f) {
        DestroyPresetSlot(old_preset_);
        old_preset_ = std::move(curr_preset_);
        blend_elapsed_ = 0.0f;
        blend_total_ = dur;
    } else {
        DestroyPresetSlot(old_preset_);
        DestroyPresetSlot(curr_preset_);
        blend_elapsed_ = 1.0f;
        blend_total_ = 0.0f;
    }
    curr_preset_ = std::move(slot);
    scene_timer_ = 0.0f;

    preset_status_ = ActivePresetStatus{};
    preset_status_.active = true;
    preset_status_.name = curr_preset_->preset.name;
    preset_status_.eel_ok = curr_preset_->eel.CompiledCleanly();
    preset_status_.custom_warp_ok = curr_preset_->custom_warp_ok;
    preset_status_.custom_comp_ok = curr_preset_->custom_comp_ok;
    preset_status_.warp_used_fallback = curr_preset_->warp_fallback;
    preset_status_.comp_used_fallback = curr_preset_->comp_fallback;
    preset_status_.warp_ps_version = curr_preset_->preset.warp_ps_version;
    preset_status_.comp_ps_version = curr_preset_->preset.comp_ps_version;
    preset_status_.disk_textures_bound = disk_count;
    preset_status_.blend_progress = old_preset_ ? 0.0f : 1.0f;
    preset_status_.diagnostics = curr_preset_->diagnostics;
    return true;
}

void MilkDropRenderer::ClearMilkPreset() {
    ctx_.WaitIdle();
    DestroyPresetSlot(old_preset_);
    DestroyPresetSlot(curr_preset_);
    preset_status_ = ActivePresetStatus{};
}

void MilkDropRenderer::FillMilkShaderUBO(MilkDropShaderUBO& out, const LoadedPresetSlot& slot,
                                         const md::preset::EvaluatedFrameState& pf,
                                         const md::audio::AudioFrame& audio,
                                         const std::array<const GpuTextureInfo*, 4>& disk_tex,
                                         float fps, float progress) {
    const VkExtent2D sc = ctx_.SwapchainExtent();
    float aspect_x = 1.0f, aspect_y = 1.0f;
    if (sc.width > sc.height) aspect_y = static_cast<float>(sc.height) / static_cast<float>(std::max(sc.width, 1u));
    else aspect_x = static_cast<float>(sc.width) / static_cast<float>(std::max(sc.height, 1u));

    float bmin[3], bmax[3];
    ComputeSafeBlurMinMax(pf, bmin, bmax);

    const float t_preset = std::fmod(anim_time_ - slot.start_time, 10000.0f);
    const float t = anim_time_;
    const float mip_x = std::log2(static_cast<float>(fb_width_));
    const float mip_y = std::log2(static_cast<float>(fb_height_));

    out._c[0] = {aspect_x, aspect_y, 1.0f / aspect_x, 1.0f / aspect_y};
    out._c[1] = {0.0f, 0.0f, 0.0f, 0.0f};
    out._c[2] = {t_preset, fps, static_cast<float>(frame_counter_), progress};
    out._c[3] = {audio.bass, audio.mid, audio.treb, (audio.bass + audio.mid + audio.treb) * 0.33333f};
    out._c[4] = {audio.bass_att, audio.mid_att, audio.treb_att, (audio.bass_att + audio.mid_att + audio.treb_att) * 0.33333f};
    // Blur scale/bias: since our HDR16F blur targets store unclipped linear values, scale=1, bias=0 preserves exact brightness
    out._c[5] = {1.0f, 0.0f, 1.0f, 0.0f};
    out._c[6] = {1.0f, 0.0f, bmin[0], bmax[0]};
    out._c[7] = {static_cast<float>(fb_width_), static_cast<float>(fb_height_),
                 1.0f / static_cast<float>(fb_width_), 1.0f / static_cast<float>(fb_height_)};
    out._c[8]  = {0.5f + 0.5f * std::cos(t * 0.329f + 1.2f), 0.5f + 0.5f * std::cos(t * 1.293f + 3.9f),
                  0.5f + 0.5f * std::cos(t * 5.070f + 2.5f), 0.5f + 0.5f * std::cos(t * 20.051f + 5.4f)};
    out._c[9]  = {0.5f + 0.5f * std::sin(t * 0.329f + 1.2f), 0.5f + 0.5f * std::sin(t * 1.293f + 3.9f),
                  0.5f + 0.5f * std::sin(t * 5.070f + 2.5f), 0.5f + 0.5f * std::sin(t * 20.051f + 5.4f)};
    out._c[10] = {0.5f + 0.5f * std::cos(t * 0.0050f + 2.7f), 0.5f + 0.5f * std::cos(t * 0.0085f + 5.3f),
                  0.5f + 0.5f * std::cos(t * 0.0133f + 4.5f), 0.5f + 0.5f * std::cos(t * 0.0217f + 3.8f)};
    out._c[11] = {0.5f + 0.5f * std::sin(t * 0.0050f + 2.7f), 0.5f + 0.5f * std::sin(t * 0.0085f + 5.3f),
                  0.5f + 0.5f * std::sin(t * 0.0133f + 4.5f), 0.5f + 0.5f * std::sin(t * 0.0217f + 3.8f)};
    out._c[12] = {mip_x, mip_y, 0.5f * (mip_x + mip_y), 0.0f};
    out._c[13] = {bmin[1], bmax[1], bmin[2], bmax[2]};

    for (int i = 0; i < 8; ++i) {
        out._q[i] = {pf.q[i * 4 + 0], pf.q[i * 4 + 1], pf.q[i * 4 + 2], pf.q[i * 4 + 3]};
    }

    out.rand_frame = {Rand01(), Rand01(), Rand01(), Rand01()};
    out.rand_preset = slot.rand_preset;

    auto ts_vec = [](const GpuTextureInfo& ti) -> glm::vec4 {
        const float w = static_cast<float>(std::max(ti.width, 1u));
        const float h = static_cast<float>(std::max(ti.height, 1u));
        return {w, h, 1.0f / w, 1.0f / h};
    };
    out.ts_noise_lq = ts_vec(tex_mgr_.NoiseLQ());
    out.ts_noise_lq_lite = ts_vec(tex_mgr_.NoiseLQLite());
    out.ts_noise_mq = ts_vec(tex_mgr_.NoiseMQ());
    out.ts_noise_hq = ts_vec(tex_mgr_.NoiseHQ());
    out.ts_noisevol_lq = ts_vec(tex_mgr_.NoiseVolLQ());
    out.ts_noisevol_hq = ts_vec(tex_mgr_.NoiseVolHQ());
    for (int i = 0; i < 4; ++i) {
        out.ts_disk[i] = disk_tex[i] ? ts_vec(*disk_tex[i]) : out.ts_noise_mq;
    }

    out.md_ext[0] = {audio.kick_env, audio.snare_env, audio.hihat_env, audio.is_drop};
    out.md_ext[1] = {audio.bpm, audio.beat_phase, audio.bar_phase, audio.buildup};
    out.md_ext[2] = {audio.stems.drums, audio.stems.bass, audio.stems.vocals, audio.stems.other};
    out.md_ext[3] = {audio.stereo_width, audio.stereo_pan, audio.sub_bass, audio.onset};

    for (int i = 0; i < 20; ++i) {
        glm::mat4 m(1.0f);
        m = glm::rotate(m, slot.rot_base[i].x + slot.rot_speed[i].x * t, glm::vec3(1, 0, 0));
        m = glm::translate(m, slot.xlate[i]);
        m = glm::rotate(m, slot.rot_base[i].z + slot.rot_speed[i].z * t, glm::vec3(0, 0, 1));
        m = glm::rotate(m, slot.rot_base[i].y + slot.rot_speed[i].y * t, glm::vec3(0, 1, 0));
        out.rot_mat[i] = m;
    }
    for (int i = 20; i < 24; ++i) {
        glm::mat4 m(1.0f);
        m = glm::rotate(m, Rand01() * kTwoPi, glm::vec3(1, 0, 0));
        m = glm::translate(m, glm::vec3(Rand01(), Rand01(), Rand01()));
        m = glm::rotate(m, Rand01() * kTwoPi, glm::vec3(0, 0, 1));
        m = glm::rotate(m, Rand01() * kTwoPi, glm::vec3(0, 1, 0));
        out.rot_mat[i] = m;
    }
}

void MilkDropRenderer::BuildPresetWarpMesh(LoadedPresetSlot& curr, const md::preset::EvaluatedFrameState& curr_pf,
                                           LoadedPresetSlot* old_slot, const md::preset::EvaluatedFrameState* old_pf,
                                           float blend_t, float dt, uint32_t frame_idx) {
    for (auto& imp : impulses_) imp.age += dt;
    impulses_.erase(std::remove_if(impulses_.begin(), impulses_.end(),
                                   [](const WarpImpulse& i) { return i.age >= i.max_age; }),
                    impulses_.end());

    const QualityProfile& prof = CurrentProfile();
    const uint32_t cols = prof.mesh_x + 1;
    const uint32_t rows = prof.mesh_y + 1;

    const VkExtent2D sc = ctx_.SwapchainExtent();
    float aspect_x = 1.0f, aspect_y = 1.0f;
    if (sc.width > sc.height) aspect_y = static_cast<float>(sc.height) / static_cast<float>(std::max(sc.width, 1u));
    else aspect_x = static_cast<float>(sc.width) / static_cast<float>(std::max(sc.height, 1u));
    const float inv_ax = 1.0f / aspect_x;
    const float inv_ay = 1.0f / aspect_y;

    auto eval_uv = [&](LoadedPresetSlot& sl, const md::preset::EvaluatedFrameState& pf,
                       float ndc_x, float ndc_y, float u_orig, float v_orig, float rad, float ang) -> glm::vec2 {
        const auto vw = sl.eel.EvalPerVertex(pf, u_orig * aspect_x + 0.5f * (1.0f - aspect_x),
                                             v_orig * aspect_y + 0.5f * (1.0f - aspect_y), rad, ang);

        const float fWarpTime = anim_time_ * sl.preset.warp_anim_speed;
        const float fWarpScaleInv = 1.0f / std::max(sl.preset.warp_scale, 0.001f);
        const float f0 = 11.68f + 4.0f * std::cos(fWarpTime * 1.413f + 10.0f);
        const float f1 =  8.77f + 3.0f * std::cos(fWarpTime * 1.113f + 7.0f);
        const float f2 = 10.54f + 3.0f * std::cos(fWarpTime * 1.233f + 3.0f);
        const float f3 = 11.49f + 4.0f * std::cos(fWarpTime * 0.933f + 5.0f);

        // Exact MilkDrop 2 per-vertex warp equation (milkdropfs.cpp:1878-1922)
        const float fZoom2 = std::pow(vw.zoom, std::pow(vw.zoomexp, rad * 2.0f - 1.0f));
        const float fZoom2Inv = 1.0f / std::max(fZoom2, 0.01f);

        // Note: in Vulkan ndc_y=-1 is top (v=0), matching MilkDrop's -m_verts.y in D3D9!
        float u = ndc_x * aspect_x * 0.5f * fZoom2Inv + 0.5f;
        float v = ndc_y * aspect_y * 0.5f * fZoom2Inv + 0.5f;

        u = (u - vw.cx) / vw.sx + vw.cx;
        v = (v - vw.cy) / vw.sy + vw.cy;

        const float w_amt = vw.warp * post_fx_.warp_intensity;
        const float d3d_y = -ndc_y;
        u += w_amt * 0.0035f * std::sin(fWarpTime * 0.333f + fWarpScaleInv * (ndc_x * f0 - d3d_y * f3));
        v += w_amt * 0.0035f * std::cos(fWarpTime * 0.375f - fWarpScaleInv * (ndc_x * f2 + d3d_y * f1));
        u += w_amt * 0.0035f * std::cos(fWarpTime * 0.753f - fWarpScaleInv * (ndc_x * f1 - d3d_y * f2));
        v += w_amt * 0.0035f * std::sin(fWarpTime * 0.825f + fWarpScaleInv * (ndc_x * f0 + d3d_y * f3));

        const float u2 = u - vw.cx;
        const float v2 = v - vw.cy;
        const float cr = std::cos(vw.rot);
        const float sr = std::sin(vw.rot);
        u = u2 * cr - v2 * sr + vw.cx;
        v = u2 * sr + v2 * cr + vw.cy;

        u -= vw.dx;
        v -= vw.dy;

        u = (u - 0.5f) * inv_ax + 0.5f;
        v = (v - 0.5f) * inv_ay + 0.5f;
        return {u, v};
    };

    // Smooth cosine blend alpha for preset crossfade
    const float blend_smooth = 0.5f - 0.5f * std::cos(std::clamp(blend_t, 0.0f, 1.0f) * kPi);

    for (uint32_t y = 0; y < rows; ++y) {
        const float v_orig = static_cast<float>(y) / static_cast<float>(prof.mesh_y);
        const float ndc_y = v_orig * 2.0f - 1.0f;
        for (uint32_t x = 0; x < cols; ++x) {
            const float u_orig = static_cast<float>(x) / static_cast<float>(prof.mesh_x);
            const float ndc_x = u_orig * 2.0f - 1.0f;

            const float dx = ndc_x * aspect_x;
            const float dy = -ndc_y * aspect_y;
            const float rad = std::sqrt(dx * dx + dy * dy);
            float ang = std::atan2(dy, dx);
            if (ang < 0.0f) ang += kTwoPi;

            glm::vec2 uv = eval_uv(curr, curr_pf, ndc_x, ndc_y, u_orig, v_orig, rad, ang);
            float alpha = 1.0f;
            if (old_slot && old_pf) {
                const glm::vec2 uv_old = eval_uv(*old_slot, *old_pf, ndc_x, ndc_y, u_orig, v_orig, rad, ang);
                // Radial organic wave wipe during crossfade
                const float local_mix = std::clamp(blend_smooth * 1.4f - rad * 0.28f + 0.08f * std::sin(ang * 3.0f), 0.0f, 1.0f);
                uv = glm::mix(uv_old, uv, local_mix);
                alpha = local_mix;
            }

            // Interactive mouse / VR hand warp-grid impulse injection!
            for (const auto& imp : impulses_) {
                const float life = 1.0f - (imp.age / imp.max_age);
                const glm::vec2 d = glm::vec2(u_orig, v_orig) - imp.pos;
                const float dist2 = glm::dot(d, d);
                const float r2 = imp.radius * imp.radius;
                if (dist2 < r2 * 4.0f) {
                    const float falloff = std::exp(-dist2 / std::max(r2, 1e-4f)) * life * life;
                    const glm::vec2 swirl(-d.y, d.x);
                    uv.x -= (imp.vel.x + swirl.x * 0.35f) * falloff;
                    uv.y -= (imp.vel.y + swirl.y * 0.35f) * falloff;
                }
            }

            auto& vert = cpu_warp_verts_[y * cols + x];
            vert.pos = {ndc_x, ndc_y};
            vert.diffuse = {1.0f, 1.0f, 1.0f, alpha};
            vert.uv = {uv.x, uv.y, u_orig, v_orig};
            vert.rad_ang = {rad, ang};
        }
    }

    std::memcpy(warp_vbo_[frame_idx].mapped, cpu_warp_verts_.data(),
                cpu_warp_verts_.size() * sizeof(MilkGridVertex));
}

void MilkDropRenderer::BuildCompGrid(uint32_t frame_idx, float blend_alpha) {
    const uint32_t cols = kCompGridX + 1;
    const uint32_t rows = kCompGridY + 1;
    const VkExtent2D sc = ctx_.SwapchainExtent();
    float aspect_x = 1.0f, aspect_y = 1.0f;
    if (sc.width > sc.height) aspect_y = static_cast<float>(sc.height) / static_cast<float>(std::max(sc.width, 1u));
    else aspect_x = static_cast<float>(sc.width) / static_cast<float>(std::max(sc.height, 1u));

    const float t = anim_time_;
    // Classic MilkDrop corner hue shader (animated slowly across corners)
    const glm::vec3 c_tl = 0.6f + 0.4f * glm::vec3(std::sin(t * 0.29f), std::sin(t * 0.37f + 2.0f), std::sin(t * 0.43f + 4.0f));
    const glm::vec3 c_tr = 0.6f + 0.4f * glm::vec3(std::sin(t * 0.31f + 1.0f), std::sin(t * 0.41f + 3.0f), std::sin(t * 0.23f + 5.0f));
    const glm::vec3 c_bl = 0.6f + 0.4f * glm::vec3(std::sin(t * 0.35f + 2.0f), std::sin(t * 0.27f + 4.0f), std::sin(t * 0.39f + 1.0f));
    const glm::vec3 c_br = 0.6f + 0.4f * glm::vec3(std::sin(t * 0.25f + 3.0f), std::sin(t * 0.33f + 5.0f), std::sin(t * 0.47f + 2.0f));

    for (uint32_t y = 0; y < rows; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(kCompGridY);
        const float ndc_y = v * 2.0f - 1.0f;
        for (uint32_t x = 0; x < cols; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(kCompGridX);
            const float ndc_x = u * 2.0f - 1.0f;
            const float dx = ndc_x * aspect_x;
            const float dy = -ndc_y * aspect_y;
            const float rad = std::sqrt(dx * dx + dy * dy);
            float ang = std::atan2(dy, dx);
            if (ang < 0.0f) ang += kTwoPi;

            const glm::vec3 hue = glm::mix(glm::mix(c_tl, c_tr, u), glm::mix(c_bl, c_br, u), v);
            auto& vert = cpu_comp_verts_[y * cols + x];
            vert.pos = {ndc_x, ndc_y};
            vert.diffuse = {hue, blend_alpha};
            vert.uv = {u, v, u, v};
            vert.rad_ang = {rad, ang};
        }
    }
    std::memcpy(comp_vbo_[frame_idx].mapped, cpu_comp_verts_.data(),
                cpu_comp_verts_.size() * sizeof(MilkGridVertex));
}

void MilkDropRenderer::EmitQuad(std::vector<PrimVertex>& verts, float x0, float y0, float x1, float y1, glm::vec4 color) {
    if (verts.size() + 6 > kMaxPrimVertices) return;
    verts.push_back({{x0, y0}, color});
    verts.push_back({{x1, y0}, color});
    verts.push_back({{x0, y1}, color});
    verts.push_back({{x1, y0}, color});
    verts.push_back({{x1, y1}, color});
    verts.push_back({{x0, y1}, color});
}

void MilkDropRenderer::EmitRibbon(std::vector<PrimVertex>& verts, const std::vector<glm::vec2>& pts,
                                  const std::vector<glm::vec4>& colors, float half_width_x, float half_width_y,
                                  bool closed) {
    const size_t n = pts.size();
    if (n < 2) return;
    const size_t segs = closed ? n : (n - 1);
    for (size_t i = 0; i < segs; ++i) {
        if (verts.size() + 6 > kMaxPrimVertices) break;
        const size_t j = (i + 1) % n;
        const glm::vec2 p0 = pts[i], p1 = pts[j];
        glm::vec2 dir = p1 - p0;
        const float len = glm::length(dir);
        glm::vec2 perp = (len > 1e-5f) ? glm::vec2(-dir.y / len, dir.x / len) : glm::vec2(0.0f, 1.0f);
        const glm::vec2 off(perp.x * half_width_x, perp.y * half_width_y);

        verts.push_back({p0 + off, colors[i]});
        verts.push_back({p0 - off, colors[i]});
        verts.push_back({p1 + off, colors[j]});
        verts.push_back({p1 + off, colors[j]});
        verts.push_back({p0 - off, colors[i]});
        verts.push_back({p1 - off, colors[j]});
    }
}

void MilkDropRenderer::EmitRing(std::vector<PrimVertex>& verts, glm::vec2 center, float radius_x, float radius_y,
                                int segments, float thickness, glm::vec4 color, float rotation) {
    if (segments < 3) return;
    std::vector<glm::vec2> pts(static_cast<size_t>(segments));
    std::vector<glm::vec4> cols(static_cast<size_t>(segments), color);
    for (int i = 0; i < segments; ++i) {
        const float a = rotation + (static_cast<float>(i) / static_cast<float>(segments)) * kTwoPi;
        pts[static_cast<size_t>(i)] = center + glm::vec2(std::cos(a) * radius_x, std::sin(a) * radius_y);
    }
    EmitRibbon(verts, pts, cols, thickness, thickness, true);
}

void MilkDropRenderer::BuildPresetForeground(LoadedPresetSlot& slot, const md::preset::EvaluatedFrameState& pf,
                                             const md::audio::AudioFrame& audio, float alpha_mult,
                                             float time, float fps, float progress) {
    const auto& preset = slot.preset;
    const float px_w = 2.0f / static_cast<float>(std::max(fb_width_, 1u));
    const float px_h = 2.0f / static_cast<float>(std::max(fb_height_, 1u));
    const VkExtent2D sc = ctx_.SwapchainExtent();
    float aspect_x = 1.0f, aspect_y = 1.0f;
    if (sc.width > sc.height) aspect_y = static_cast<float>(sc.height) / static_cast<float>(std::max(sc.width, 1u));
    else aspect_x = static_cast<float>(sc.width) / static_cast<float>(std::max(sc.height, 1u));
    const float inv_ax = 1.0f / aspect_x;
    const float inv_ay = 1.0f / aspect_y;
    const float thick_scale = CurrentProfile().waveform_thickness;

    // 1. Darken Center spot (classic MilkDrop feature)
    if (pf.darken_center) {
        const float r = 0.05f;
        const int segs = 12;
        for (int i = 0; i < segs && cpu_prim_alpha_.size() + 3 <= kMaxPrimVertices; ++i) {
            const float a0 = (static_cast<float>(i) / segs) * kTwoPi;
            const float a1 = (static_cast<float>(i + 1) / segs) * kTwoPi;
            cpu_prim_alpha_.push_back({{0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.14f * alpha_mult}});
            cpu_prim_alpha_.push_back({{std::cos(a0) * r * aspect_y, std::sin(a0) * r}, {0.0f, 0.0f, 0.0f, 0.0f}});
            cpu_prim_alpha_.push_back({{std::cos(a1) * r * aspect_y, std::sin(a1) * r}, {0.0f, 0.0f, 0.0f, 0.0f}});
        }
    }

    // 2. Outer & Inner Borders (ob_* and ib_*)
    auto draw_border = [&](float b_size, float inner_offset, glm::vec4 col) {
        if (col.a <= 0.001f || b_size <= 0.0005f) return;
        const float o0 = -1.0f + inner_offset * 2.0f;
        const float o1 =  1.0f - inner_offset * 2.0f;
        const float i0 = o0 + b_size * 2.0f;
        const float i1 = o1 - b_size * 2.0f;
        EmitQuad(cpu_prim_alpha_, o0, o0, o1, i0, col);  // top
        EmitQuad(cpu_prim_alpha_, o0, i1, o1, o1, col);  // bottom
        EmitQuad(cpu_prim_alpha_, o0, i0, i0, i1, col);  // left
        EmitQuad(cpu_prim_alpha_, i1, i0, o1, i1, col);  // right
    };
    const float ob_sz = std::clamp(pf.ob_size, 0.0f, 0.5f);
    const float ib_sz = std::clamp(pf.ib_size, 0.0f, 0.5f);
    draw_border(ob_sz, 0.0f, {pf.ob_r, pf.ob_g, pf.ob_b, std::clamp(pf.ob_a, 0.0f, 1.0f) * alpha_mult});
    draw_border(ib_sz, ob_sz, {pf.ib_r, pf.ib_g, pf.ib_b, std::clamp(pf.ib_a, 0.0f, 1.0f) * alpha_mult});

    // 3. Motion Vectors (mv_x/y/dx/dy/l/rgba)
    if (pf.mv_a > 0.004f && pf.mv_x > 0.5f && pf.mv_y > 0.5f) {
        const int nx = std::clamp(static_cast<int>(pf.mv_x), 1, 64);
        const int ny = std::clamp(static_cast<int>(pf.mv_y), 1, 48);
        const glm::vec4 mv_col{pf.mv_r, pf.mv_g, pf.mv_b, std::clamp(pf.mv_a, 0.0f, 1.0f) * alpha_mult};
        const float hw = px_w * 0.9f * thick_scale;
        const float hh = px_h * 0.9f * thick_scale;
        for (int iy = 0; iy < ny; ++iy) {
            const float fy = (static_cast<float>(iy) + 0.5f) / static_cast<float>(ny) - pf.mv_dy;
            if (fy <= 0.001f || fy >= 0.999f) continue;
            for (int ix = 0; ix < nx; ++ix) {
                const float fx = (static_cast<float>(ix) + 0.5f) / static_cast<float>(nx) + pf.mv_dx;
                if (fx <= 0.001f || fx >= 0.999f) continue;
                const float x0 = fx * 2.0f - 1.0f;
                const float y0 = fy * 2.0f - 1.0f;
                const float dx = (pf.dx + (fx - pf.cx) * (1.0f - 1.0f / std::max(pf.zoom, 0.2f))) * pf.mv_l * 2.0f;
                const float dy = (pf.dy + (fy - pf.cy) * (1.0f - 1.0f / std::max(pf.zoom, 0.2f))) * pf.mv_l * 2.0f;
                const std::vector<glm::vec2> seg = {{x0, y0}, {x0 + dx + px_w, y0 + dy + px_h}};
                const std::vector<glm::vec4> cols = {mv_col, mv_col};
                EmitRibbon(cpu_prim_alpha_, seg, cols, hw, hh, false);
            }
        }
    }

    // 4. Custom Shapes 0..3 (both untextured radial gradient & textured from VS[prev] + outline border!)
    for (int i = 0; i < md::preset::kMaxCustomShapes; ++i) {
        const auto& sdesc = preset.shapes[i];
        if (!sdesc.enabled) continue;
        const int inst_count = std::clamp(sdesc.num_inst, 1, 256);
        for (int inst = 0; inst < inst_count; ++inst) {
            const auto sh = slot.eel.EvalCustomShape(preset, i, inst, pf, audio, time, fps, frame_counter_, progress);
            const float cx = sh.x * 2.0f - 1.0f;
            const float cy = sh.y * 2.0f - 1.0f;
            const glm::vec4 c_in{sh.r, sh.g, sh.b, std::clamp(sh.a, 0.0f, 1.0f) * alpha_mult};
            const glm::vec4 c_out{sh.r2, sh.g2, sh.b2, std::clamp(sh.a2, 0.0f, 1.0f) * alpha_mult};

            std::vector<glm::vec2> ring_pts(static_cast<size_t>(sh.sides));
            std::vector<glm::vec2> ring_uvs(static_cast<size_t>(sh.sides));
            for (int j = 0; j < sh.sides; ++j) {
                const float frac = static_cast<float>(j) / static_cast<float>(sh.sides);
                const float a = frac * kTwoPi + sh.ang + kPi * 0.25f;
                const float ta = frac * kTwoPi + sh.tex_ang + kPi * 0.25f;
                ring_pts[j] = {cx + sh.rad * std::cos(a) * aspect_y, cy - sh.rad * std::sin(a)};
                ring_uvs[j] = {0.5f + 0.5f * std::cos(ta) / sh.tex_zoom * aspect_y,
                               0.5f - 0.5f * std::sin(ta) / sh.tex_zoom};
            }

            if (sh.textured) {
                auto& dst = sh.additive ? cpu_tex_add_ : cpu_tex_alpha_;
                for (int j = 0; j < sh.sides && dst.size() + 3 <= kMaxTexShapeVertices; ++j) {
                    const int jn = (j + 1) % sh.sides;
                    dst.push_back({{cx, cy}, {0.5f, 0.5f}, c_in});
                    dst.push_back({ring_pts[j], ring_uvs[j], c_out});
                    dst.push_back({ring_pts[jn], ring_uvs[jn], c_out});
                }
            } else {
                auto& dst = sh.additive ? cpu_prim_add_ : cpu_prim_alpha_;
                for (int j = 0; j < sh.sides && dst.size() + 3 <= kMaxPrimVertices; ++j) {
                    const int jn = (j + 1) % sh.sides;
                    dst.push_back({{cx, cy}, c_in});
                    dst.push_back({ring_pts[j], c_out});
                    dst.push_back({ring_pts[jn], c_out});
                }
            }

            // Shape outline border
            if (sh.border_a > 0.002f) {
                auto& dst = sh.additive ? cpu_prim_add_ : cpu_prim_alpha_;
                const glm::vec4 bcol{sh.border_r, sh.border_g, sh.border_b, std::clamp(sh.border_a, 0.0f, 1.0f) * alpha_mult};
                const std::vector<glm::vec4> bcols(ring_pts.size(), bcol);
                const float bw = (sh.thick ? 2.0f : 1.0f) * px_w * thick_scale;
                const float bh = (sh.thick ? 2.0f : 1.0f) * px_h * thick_scale;
                EmitRibbon(dst, ring_pts, bcols, bw, bh, true);
            }
        }
    }

    // 5. Custom Waves 0..3 (per-frame + per-point EEL2 + smoothing + spectrum/waveform)
    for (int i = 0; i < md::preset::kMaxCustomWaves; ++i) {
        const auto& wdesc = preset.waves[i];
        if (!wdesc.enabled) continue;

        float br = wdesc.r, bg = wdesc.g, bb = wdesc.b, ba = wdesc.a;
        const int n_samples = slot.eel.BeginCustomWave(preset, i, pf, audio, time, fps, frame_counter_, progress,
                                                       br, bg, bb, ba);
        if (n_samples < 2) continue;

        const float mult = (wdesc.spectrum ? 0.15f : 0.48f) * wdesc.scaling * preset.wave_scale;
        const float sm = std::pow(std::clamp(wdesc.smoothing, 0.0f, 0.99f) * 0.98f, 0.5f);
        const float inv_sm = 1.0f - sm;

        std::vector<float> v1(static_cast<size_t>(n_samples));
        std::vector<float> v2(static_cast<size_t>(n_samples));
        for (int j = 0; j < n_samples; ++j) {
            const size_t src_idx = wdesc.spectrum
                ? std::min<size_t>((static_cast<size_t>(j) * md::audio::AudioFrame::kSpectrumBins) / static_cast<size_t>(n_samples),
                                   md::audio::AudioFrame::kSpectrumBins - 1)
                : std::min<size_t>((static_cast<size_t>(j) * md::audio::AudioFrame::kWaveformSamples) / static_cast<size_t>(n_samples),
                                   md::audio::AudioFrame::kWaveformSamples - 1);
            v1[j] = wdesc.spectrum ? audio.spec_l[src_idx] : audio.wave_l[src_idx];
            v2[j] = wdesc.spectrum ? audio.spec_r[src_idx] : audio.wave_r[src_idx];
        }
        // Bidirectional exponential smoothing (matches milkdropfs.cpp:2652-2664)
        for (int j = 1; j < n_samples; ++j) {
            v1[j] = v1[j] * inv_sm + v1[j - 1] * sm;
            v2[j] = v2[j] * inv_sm + v2[j - 1] * sm;
        }
        for (int j = n_samples - 2; j >= 0; --j) {
            v1[j] = v1[j] * inv_sm + v1[j + 1] * sm;
            v2[j] = v2[j] * inv_sm + v2[j + 1] * sm;
        }

        std::vector<glm::vec2> pts(static_cast<size_t>(n_samples));
        std::vector<glm::vec4> cols(static_cast<size_t>(n_samples));
        const float inv_n = 1.0f / static_cast<float>(n_samples - 1);
        for (int j = 0; j < n_samples; ++j) {
            const auto wp = slot.eel.EvalCustomWavePoint(i, static_cast<float>(j) * inv_n,
                                                         v1[j] * mult, v2[j] * mult, br, bg, bb, ba);
            pts[j] = {(wp.x * 2.0f - 1.0f) * inv_ax, (wp.y * 2.0f - 1.0f) * inv_ay};
            cols[j] = {wp.r, wp.g, wp.b, std::clamp(wp.a, 0.0f, 1.0f) * alpha_mult};
        }

        auto& dst = wdesc.additive ? cpu_prim_add_ : cpu_prim_alpha_;
        const float hw = (wdesc.draw_thick ? 2.2f : 1.15f) * px_w * thick_scale;
        const float hh = (wdesc.draw_thick ? 2.2f : 1.15f) * px_h * thick_scale;
        if (wdesc.use_dots) {
            for (size_t j = 0; j < pts.size(); ++j) {
                EmitQuad(dst, pts[j].x - hw, pts[j].y - hh, pts[j].x + hw, pts[j].y + hh, cols[j]);
            }
        } else {
            EmitRibbon(dst, pts, cols, hw, hh, false);
        }
    }

    // 6. Built-in MilkDrop Main Waveform (nWaveMode 0..7)
    float w_alpha = pf.wave_a;
    if (preset.mod_wave_alpha_by_volume) {
        const float vol = (audio.bass + audio.mid + audio.treb) * 0.33333f;
        const float span = std::max(preset.mod_wave_alpha_end - preset.mod_wave_alpha_start, 0.001f);
        w_alpha *= std::clamp((vol - preset.mod_wave_alpha_start) / span, 0.0f, 1.0f);
    }
    w_alpha = std::clamp(w_alpha, 0.0f, 1.0f) * alpha_mult;
    if (w_alpha > 0.004f) {
        glm::vec3 wc{pf.wave_r, pf.wave_g, pf.wave_b};
        if (pf.wave_brighten) {
            const float mx = std::max({wc.r, wc.g, wc.b, 0.001f});
            wc /= mx;
        }
        const glm::vec4 wcol{wc, w_alpha};
        constexpr size_t kPts = 256;
        std::vector<glm::vec2> pts(kPts);
        std::vector<glm::vec4> cols(kPts, wcol);
        const float cx = pf.wave_x * 2.0f - 1.0f;
        const float cy = pf.wave_y * 2.0f - 1.0f;
        const float sc_w = preset.wave_scale * 0.38f;
        const int mode = pf.wave_mode & 7;
        bool closed = false;

        for (size_t j = 0; j < kPts; ++j) {
            const float f = static_cast<float>(j) / static_cast<float>(kPts - 1);
            const size_t si = (j * md::audio::AudioFrame::kWaveformSamples) / kPts;
            const float wl = audio.wave_l[si] * sc_w;
            const float wr = audio.wave_r[si] * sc_w;
            if (mode == 0) {  // Circular wave
                closed = true;
                const float a = f * kTwoPi + pf.wave_mystery * kPi;
                const float r = 0.45f + wl * 0.55f;
                pts[j] = {cx + std::cos(a) * r * aspect_y, cy - std::sin(a) * r};
            } else if (mode == 1) {  // X-Y Lissajous spiral
                const float a = f * kTwoPi * 2.0f;
                const float r = 0.32f + wl * 0.45f;
                pts[j] = {cx + std::cos(a + wr * 2.0f) * r * aspect_y, cy - std::sin(a - wl * 2.0f) * r};
            } else if (mode == 2 || mode == 3) {  // Centered XY stereo scope
                pts[j] = {cx + wl * 1.15f * aspect_y, cy - wr * 1.15f};
            } else if (mode == 4) {  // Derivative line
                pts[j] = {-0.9f + f * 1.8f, cy + wl};
            } else if (mode == 5) {  // Exploding stereo scatter
                const float a = f * kTwoPi;
                pts[j] = {cx + (wl + std::cos(a) * 0.15f) * aspect_y, cy + (wr + std::sin(a) * 0.15f)};
            } else if (mode == 6) {  // Vertical / angled spectrum-like line
                pts[j] = {-0.85f + f * 1.7f, cy + (wl + wr) * 0.5f};
            } else {  // Dual horizontal stereo wave
                const float off = (j < kPts / 2) ? -0.18f : 0.18f;
                const float f2 = (j < kPts / 2) ? (f * 2.0f) : ((f - 0.5f) * 2.0f);
                pts[j] = {-0.9f + f2 * 1.8f, cy + off + ((j < kPts / 2) ? wl : wr)};
            }
        }

        auto& dst = pf.wave_additive ? cpu_prim_add_ : cpu_prim_alpha_;
        const float hw = (pf.wave_thick ? 2.4f : 1.25f) * px_w * thick_scale;
        const float hh = (pf.wave_thick ? 2.4f : 1.25f) * px_h * thick_scale;
        if (pf.wave_usedots) {
            for (size_t j = 0; j < kPts; ++j) {
                EmitQuad(dst, pts[j].x - hw, pts[j].y - hh, pts[j].x + hw, pts[j].y + hh, wcol);
            }
        } else {
            EmitRibbon(dst, pts, cols, hw, hh, closed);
        }
    }

    // 7. Optional Next-Gen Stem & Tactile Impulse Overlays (user dialable from 0.0 pure .milk to 2.0!)
    if (post_fx_.stem_overlay > 0.01f && alpha_mult > 0.5f) {
        const float sv = post_fx_.stem_overlay;
        const float hue = std::fmod(time * 0.06f + audio.bar_phase * 0.25f, 1.0f);
        if (audio.is_drop > 0.15f) {
            const float dr = 0.10f + (1.0f - audio.is_drop) * 0.85f;
            EmitRing(cpu_prim_add_, {0.0f, 0.0f}, dr * aspect_y, dr, 48, 0.010f * thick_scale,
                     {HsvToRgb(hue, 0.55f, 2.5f * audio.is_drop * sv), audio.is_drop * 0.85f}, time);
        } else if (audio.kick_env > 0.45f) {
            const float kr = 0.16f + audio.beat_phase * 0.65f;
            EmitRing(cpu_prim_add_, {0.0f, 0.0f}, kr * aspect_y, kr, 48, 0.005f * thick_scale,
                     {HsvToRgb(hue + 0.5f, 0.85f, 1.1f * audio.kick_env * sv), audio.kick_env * 0.55f}, 0.0f);
        }
    }
    // Interactive mouse / VR hand touch sparkles
    for (const auto& imp : impulses_) {
        const float life = 1.0f - (imp.age / imp.max_age);
        const glm::vec2 ndc = imp.pos * 2.0f - 1.0f;
        const float r = 0.016f + 0.036f * (1.0f - life);
        EmitRing(cpu_prim_add_, ndc, r * aspect_y, r, 16, 0.005f * thick_scale,
                 {HsvToRgb(std::fmod(time * 0.15f + imp.age, 1.0f), 0.85f, 2.2f * life), life * 0.85f}, time * 3.0f);
    }
}

void MilkDropRenderer::BuildShowcaseWarpMesh(const md::audio::AudioFrame& audio, float dt, uint32_t frame_idx) {
    for (auto& imp : impulses_) imp.age += dt;
    impulses_.erase(std::remove_if(impulses_.begin(), impulses_.end(),
                                   [](const WarpImpulse& i) { return i.age >= i.max_age; }),
                    impulses_.end());

    const QualityProfile& prof = CurrentProfile();
    const uint32_t cols = prof.mesh_x + 1;
    const uint32_t rows = prof.mesh_y + 1;
    const float aspect = static_cast<float>(fb_width_) / static_cast<float>(std::max(fb_height_, 1u));
    const float t = anim_time_;
    const float w_int = post_fx_.warp_intensity;

    float zoom = 1.016f + 0.048f * audio.kick_env + 0.085f * audio.is_drop;
    float rot = 0.010f * std::sin(t * 0.42f) + 0.028f * audio.stereo_pan + 0.020f * audio.snare_env;
    float warp_amp = (0.010f + 0.018f * audio.onset + 0.012f * audio.stems.drums) * w_int;
    float cx = 0.5f + 0.06f * audio.stereo_pan;
    float cy = 0.5f + 0.04f * std::sin(t * 0.6f);

    if (scene_ == ShowcaseScene::KaleidoscopeHyperspace) { zoom += 0.014f; rot *= 1.5f; warp_amp *= 1.25f; }
    else if (scene_ == ShowcaseScene::LiquidChromaticPlasma) { zoom -= 0.006f; warp_amp *= 1.55f; }
    else if (scene_ == ShowcaseScene::SubwooferShockwaveGrid) { zoom += 0.022f + 0.03f * audio.kick_env; }

    for (uint32_t y = 0; y < rows; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(prof.mesh_y);
        const float ndc_y = v * 2.0f - 1.0f;
        for (uint32_t x = 0; x < cols; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(prof.mesh_x);
            const float ndc_x = u * 2.0f - 1.0f;
            const float dx = (u - cx) * aspect;
            const float dy = (v - cy);
            const float rad = std::sqrt(dx * dx + dy * dy);
            const float ang = std::atan2(dy, dx);

            const float local_zoom = std::pow(zoom, std::pow(0.85f, rad * 1.4f));
            const float local_rot = rot + 0.035f * audio.stems.vocals * std::sin(rad * 4.0f - t * 1.8f);
            const float inv_z = 1.0f / std::max(local_zoom, 0.25f);
            const float ca = std::cos(-local_rot), sa = std::sin(-local_rot);
            const float rx = (u - cx) * inv_z, ry = (v - cy) * inv_z;
            float wu = cx + rx * ca - ry * sa;
            float wv = cy + rx * sa + ry * ca;

            const float w1 = std::sin(t * 1.15f + rad * 7.5f - ang * 2.0f);
            const float w2 = std::cos(t * 0.85f + u * 6.0f - v * 5.0f);
            wu += warp_amp * (0.045f * w1 + 0.030f * w2);
            wv += warp_amp * (0.045f * std::cos(t * 1.05f + rad * 6.5f + ang * 2.0f) - 0.030f * w1);

            for (const auto& imp : impulses_) {
                const float life = 1.0f - (imp.age / imp.max_age);
                const glm::vec2 d = glm::vec2(u, v) - imp.pos;
                const float dist2 = glm::dot(d, d);
                const float r2 = imp.radius * imp.radius;
                if (dist2 < r2 * 4.0f) {
                    const float falloff = std::exp(-dist2 / std::max(r2, 1e-4f)) * life * life;
                    const glm::vec2 swirl(-d.y, d.x);
                    wu -= (imp.vel.x + swirl.x * 0.35f) * falloff;
                    wv -= (imp.vel.y + swirl.y * 0.35f) * falloff;
                }
            }

            auto& vert = cpu_warp_verts_[y * cols + x];
            vert.pos = {ndc_x, ndc_y};
            vert.diffuse = {1.0f, 1.0f, 1.0f, 1.0f};
            vert.uv = {wu, wv, u, v};
            vert.rad_ang = {rad, ang};
        }
    }
    std::memcpy(warp_vbo_[frame_idx].mapped, cpu_warp_verts_.data(),
                cpu_warp_verts_.size() * sizeof(MilkGridVertex));
}

void MilkDropRenderer::BuildShowcasePrimitives(const md::audio::AudioFrame& audio, uint32_t frame_idx) {
    cpu_prim_add_.clear();
    cpu_prim_alpha_.clear();
    cpu_tex_add_.clear();
    cpu_tex_alpha_.clear();

    const float aspect = static_cast<float>(fb_width_) / static_cast<float>(std::max(fb_height_, 1u));
    const float inv_aspect = 1.0f / std::max(aspect, 0.25f);
    const float t = anim_time_;
    const float thick_scale = CurrentProfile().waveform_thickness;
    const float base_hue = std::fmod(t * 0.065f + audio.bar_phase * 0.25f + static_cast<float>(scene_) * 0.19f, 1.0f);
    const float hdr_punch = 1.15f + 1.35f * audio.kick_env + 2.20f * audio.is_drop;

    constexpr size_t kWavePts = 192;
    std::vector<glm::vec2> wpts(kWavePts);
    std::vector<glm::vec4> wcols(kWavePts);
    const float wave_amp = 0.28f + 0.22f * audio.kick_env + 0.16f * audio.stems.drums;

    const float base_r = 0.32f + 0.14f * audio.kick_env + 0.18f * audio.is_drop;
    for (size_t i = 0; i < kWavePts; ++i) {
        const float f = static_cast<float>(i) / static_cast<float>(kWavePts);
        const size_t sidx = (i * md::audio::AudioFrame::kWaveformSamples) / kWavePts;
        const float sample = 0.5f * (audio.wave_l[sidx] + audio.wave_r[sidx]);
        const float a = f * kTwoPi + t * 0.5f;
        const float r = base_r + sample * wave_amp * 0.45f;
        wpts[i] = {std::cos(a) * r * inv_aspect, std::sin(a) * r};
        wcols[i] = {HsvToRgb(base_hue + f * 0.35f, 0.88f, hdr_punch), 0.92f};
    }
    EmitRibbon(cpu_prim_add_, wpts, wcols, 0.0065f * thick_scale * inv_aspect, 0.0065f * thick_scale, true);

    if (audio.kick_env > 0.08f || audio.is_drop > 0.08f) {
        const float r = (0.14f + audio.beat_phase * 0.72f) * (1.0f + 0.25f * audio.is_drop);
        EmitRing(cpu_prim_add_, {0.0f, 0.0f}, r * inv_aspect, r, 64, 0.008f * thick_scale,
                 {HsvToRgb(base_hue + 0.52f, 0.90f, 1.5f + 2.0f * audio.is_drop), 0.85f}, t * 0.4f);
    }
    if (!cpu_prim_add_.empty()) {
        std::memcpy(prim_add_vbo_[frame_idx].mapped, cpu_prim_add_.data(), sizeof(PrimVertex) * cpu_prim_add_.size());
    }
}

bool MilkDropRenderer::RenderFrame(const md::audio::AudioFrame& audio, float dt_seconds,
                                   const OverlayCallback& overlay_cb) {
    const float dt = std::clamp(dt_seconds, 0.001f, 0.1f);
    anim_time_ += dt;
    scene_timer_ += dt;
    ++frame_counter_;

    // Advance preset crossfade timer
    bool is_blending = false;
    float blend_t = 1.0f;
    if (old_preset_ && blend_total_ > 0.01f) {
        blend_elapsed_ += dt;
        blend_t = std::clamp(blend_elapsed_ / blend_total_, 0.0f, 1.0f);
        if (blend_t >= 1.0f) {
            ctx_.WaitIdle();
            DestroyPresetSlot(old_preset_);
            blend_total_ = 0.0f;
        } else {
            is_blending = true;
        }
    }
    preset_status_.blend_progress = blend_t;

    FrameContext frame{};
    if (!ctx_.BeginFrame(frame)) return false;

    const uint32_t f = frame.frame_index;
    const uint32_t prev_pp = ping_pong_;
    const uint32_t curr_pp = ping_pong_ ^ 1u;
    const QualityProfile& prof = CurrentProfile();
    const VkExtent2D sc_ext = ctx_.SwapchainExtent();
    const float aspect = static_cast<float>(sc_ext.width) / static_cast<float>(std::max(sc_ext.height, 1u));
    const float fps = 1.0f / std::max(dt, 0.001f);

    // Populate Post-FX UBO (shared by Preset Post-FX & Showcase shaders)
    PostFxUBO pf_ubo{};
    pf_ubo.time_params = {anim_time_, dt, aspect, static_cast<float>(scene_)};
    pf_ubo.legacy_audio = {audio.bass, audio.mid, audio.treb, audio.bass_att};
    pf_ubo.onset_params = {audio.kick_env, audio.snare_env, audio.hihat_env, audio.is_drop};
    pf_ubo.stem_params = {audio.stems.drums, audio.stems.bass, audio.stems.vocals, audio.stems.other};
    pf_ubo.music_params = {audio.bpm, audio.beat_phase, audio.bar_phase, audio.buildup};
    pf_ubo.stereo_params = {audio.stereo_width, audio.stereo_pan, post_fx_.feedback_decay, post_fx_.warp_intensity};
    pf_ubo.postfx_params = {post_fx_.bloom_strength, post_fx_.bloom_threshold, post_fx_.exposure,
                            prof.enable_chromatic_punch ? post_fx_.chromatic_punch : 0.0f};
    pf_ubo.quality_params = {post_fx_.vignette, static_cast<float>(prof.bloom_taps),
                             prof.enable_halation ? 1.0f : 0.0f, post_fx_.hdr_enhance};
    pf_ubo.texsize_main = {static_cast<float>(fb_width_), static_cast<float>(fb_height_),
                           1.0f / static_cast<float>(fb_width_), 1.0f / static_cast<float>(fb_height_)};
    std::memcpy(postfx_ubo_[f].mapped, &pf_ubo, sizeof(PostFxUBO));

    const VkCommandBuffer cmd = frame.cmd;
    const VkClearValue clear_black{{{0.0f, 0.0f, 0.0f, 1.0f}}};
    const VkDeviceSize zero_off = 0;

    auto set_vp = [&](uint32_t w, uint32_t h) {
        VkViewport vp{0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {w, h}};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
    };

    if (curr_preset_) {
        // =====================================================================
        // FULL .MILK PRESET PIPELINE
        // =====================================================================
        float ax = 1.0f, ay = 1.0f;
        if (sc_ext.width > sc_ext.height) ay = static_cast<float>(sc_ext.height) / static_cast<float>(std::max(sc_ext.width, 1u));
        else ax = static_cast<float>(sc_ext.width) / static_cast<float>(std::max(sc_ext.height, 1u));
        const float progress = std::clamp(scene_timer_ / 18.0f, 0.0f, 1.0f);

        const auto curr_pf = curr_preset_->eel.EvalPerFrame(
            curr_preset_->preset, audio, anim_time_, fps, frame_counter_, progress,
            prof.mesh_x, prof.mesh_y, fb_width_, fb_height_, ax, ay);

        md::preset::EvaluatedFrameState old_pf{};
        if (is_blending && old_preset_) {
            old_pf = old_preset_->eel.EvalPerFrame(
                old_preset_->preset, audio, anim_time_, fps, frame_counter_, 1.0f,
                prof.mesh_x, prof.mesh_y, fb_width_, fb_height_, ax, ay);
        }

        // Upload MilkDrop shader UBOs for curr (and old if blending)
        MilkDropShaderUBO ubo_tmp{};
        FillMilkShaderUBO(ubo_tmp, *curr_preset_, curr_pf, audio, curr_preset_->warp_disk_tex, fps, progress);
        std::memcpy(curr_preset_->warp_ubo[f].mapped, &ubo_tmp, sizeof(MilkDropShaderUBO));
        FillMilkShaderUBO(ubo_tmp, *curr_preset_, curr_pf, audio, curr_preset_->comp_disk_tex, fps, progress);
        std::memcpy(curr_preset_->comp_ubo[f].mapped, &ubo_tmp, sizeof(MilkDropShaderUBO));
        if (is_blending && old_preset_) {
            FillMilkShaderUBO(ubo_tmp, *old_preset_, old_pf, audio, old_preset_->warp_disk_tex, fps, 1.0f);
            std::memcpy(old_preset_->warp_ubo[f].mapped, &ubo_tmp, sizeof(MilkDropShaderUBO));
            FillMilkShaderUBO(ubo_tmp, *old_preset_, old_pf, audio, old_preset_->comp_disk_tex, fps, 1.0f);
            std::memcpy(old_preset_->comp_ubo[f].mapped, &ubo_tmp, sizeof(MilkDropShaderUBO));
        }

        // Build per-vertex EEL2 warp mesh + borders + motion vectors + waves + custom shapes!
        BuildPresetWarpMesh(*curr_preset_, curr_pf, is_blending ? old_preset_.get() : nullptr,
                            is_blending ? &old_pf : nullptr, blend_t, dt, f);

        cpu_prim_add_.clear();
        cpu_prim_alpha_.clear();
        cpu_tex_add_.clear();
        cpu_tex_alpha_.clear();
        if (is_blending && old_preset_) {
            BuildPresetForeground(*old_preset_, old_pf, audio, 1.0f - blend_t, anim_time_, fps, 1.0f);
            BuildPresetForeground(*curr_preset_, curr_pf, audio, blend_t, anim_time_, fps, progress);
        } else {
            BuildPresetForeground(*curr_preset_, curr_pf, audio, 1.0f, anim_time_, fps, progress);
        }

        if (!cpu_prim_add_.empty())   std::memcpy(prim_add_vbo_[f].mapped, cpu_prim_add_.data(), sizeof(PrimVertex) * cpu_prim_add_.size());
        if (!cpu_prim_alpha_.empty()) std::memcpy(prim_alpha_vbo_[f].mapped, cpu_prim_alpha_.data(), sizeof(PrimVertex) * cpu_prim_alpha_.size());
        if (!cpu_tex_add_.empty())    std::memcpy(tex_shape_add_vbo_[f].mapped, cpu_tex_add_.data(), sizeof(TexShapeVertex) * cpu_tex_add_.size());
        if (!cpu_tex_alpha_.empty())  std::memcpy(tex_shape_alpha_vbo_[f].mapped, cpu_tex_alpha_.data(), sizeof(TexShapeVertex) * cpu_tex_alpha_.size());

        BuildCompGrid(f, is_blending ? blend_t : 1.0f);

        // PASS 1: Warp Shader + Foreground Elements -> VS[curr_pp] (HDR16F)
        {
            VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            rp.renderPass = hdr_render_pass_; rp.framebuffer = vs_fbs_[curr_pp];
            rp.renderArea = {{0, 0}, {fb_width_, fb_height_}};
            rp.clearValueCount = 1; rp.pClearValues = &clear_black;
            vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
            set_vp(fb_width_, fb_height_);

            vkCmdBindVertexBuffers(cmd, 0, 1, &warp_vbo_[f].buffer, &zero_off);
            vkCmdBindIndexBuffer(cmd, warp_ibo_.buffer, 0, VK_INDEX_TYPE_UINT32);
            if (is_blending && old_preset_) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, old_preset_->warp_pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, milk_pipe_layout_, 0, 1, &old_preset_->warp_sets[f][prev_pp], 0, nullptr);
                vkCmdDrawIndexed(cmd, warp_index_count_, 1, 0, 0, 0);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, curr_preset_->warp_blend_pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, milk_pipe_layout_, 0, 1, &curr_preset_->warp_sets[f][prev_pp], 0, nullptr);
                vkCmdDrawIndexed(cmd, warp_index_count_, 1, 0, 0, 0);
            } else {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, curr_preset_->warp_pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, milk_pipe_layout_, 0, 1, &curr_preset_->warp_sets[f][prev_pp], 0, nullptr);
                vkCmdDrawIndexed(cmd, warp_index_count_, 1, 0, 0, 0);
            }

            // Textured shapes (sampling VS[prev_pp])
            if (!cpu_tex_alpha_.empty()) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tex_shape_alpha_pipeline_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tex_shape_pipe_layout_, 0, 1, &tex_shape_sets_[prev_pp], 0, nullptr);
                vkCmdBindVertexBuffers(cmd, 0, 1, &tex_shape_alpha_vbo_[f].buffer, &zero_off);
                vkCmdDraw(cmd, static_cast<uint32_t>(cpu_tex_alpha_.size()), 1, 0, 0);
            }
            if (!cpu_tex_add_.empty()) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tex_shape_additive_pipeline_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tex_shape_pipe_layout_, 0, 1, &tex_shape_sets_[prev_pp], 0, nullptr);
                vkCmdBindVertexBuffers(cmd, 0, 1, &tex_shape_add_vbo_[f].buffer, &zero_off);
                vkCmdDraw(cmd, static_cast<uint32_t>(cpu_tex_add_.size()), 1, 0, 0);
            }
            // Untextured borders, motion vectors, shapes & waves
            if (!cpu_prim_alpha_.empty()) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, prim_alpha_pipeline_);
                vkCmdBindVertexBuffers(cmd, 0, 1, &prim_alpha_vbo_[f].buffer, &zero_off);
                vkCmdDraw(cmd, static_cast<uint32_t>(cpu_prim_alpha_.size()), 1, 0, 0);
            }
            if (!cpu_prim_add_.empty()) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, prim_additive_pipeline_);
                vkCmdBindVertexBuffers(cmd, 0, 1, &prim_add_vbo_[f].buffer, &zero_off);
                vkCmdDraw(cmd, static_cast<uint32_t>(cpu_prim_add_.size()), 1, 0, 0);
            }
            vkCmdEndRenderPass(cmd);
        }

        // PASS 2: 6-Level HDR16F Blur Pyramid (feeds sampler_blur1..3 AND HDR Bloom!)
        const uint32_t blur_count = std::clamp(prof.blur_levels, 1u, kMaxBlurLevels);
        for (uint32_t lvl = 0; lvl < blur_count; ++lvl) {
            const auto& dst_img = blur_targets_[lvl];
            const auto& src_img = (lvl == 0) ? vs_targets_[curr_pp] : blur_targets_[lvl - 1];
            VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            rp.renderPass = hdr_render_pass_; rp.framebuffer = blur_fbs_[lvl];
            rp.renderArea = {{0, 0}, {dst_img.width, dst_img.height}};
            rp.clearValueCount = 1; rp.pClearValues = &clear_black;
            vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
            set_vp(dst_img.width, dst_img.height);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blur_pipeline_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blur_pipe_layout_, 0, 1, &blur_sets_[curr_pp][lvl], 0, nullptr);
            BlurPushConstants pc{{1.0f / static_cast<float>(src_img.width), 1.0f / static_cast<float>(src_img.height),
                                  1.25f + 0.15f * static_cast<float>(lvl), static_cast<float>(lvl)}};
            vkCmdPushConstants(cmd, blur_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRenderPass(cmd);
        }

        // PASS 3: Preset Comp Shader -> comp_target_ (HDR16F)
        {
            VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            rp.renderPass = hdr_render_pass_; rp.framebuffer = comp_fb_;
            rp.renderArea = {{0, 0}, {fb_width_, fb_height_}};
            rp.clearValueCount = 1; rp.pClearValues = &clear_black;
            vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
            set_vp(fb_width_, fb_height_);
            vkCmdBindVertexBuffers(cmd, 0, 1, &comp_vbo_[f].buffer, &zero_off);
            vkCmdBindIndexBuffer(cmd, comp_ibo_.buffer, 0, VK_INDEX_TYPE_UINT32);
            if (is_blending && old_preset_) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, old_preset_->comp_pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, milk_pipe_layout_, 0, 1, &old_preset_->comp_sets[f][curr_pp], 0, nullptr);
                vkCmdDrawIndexed(cmd, comp_index_count_, 1, 0, 0, 0);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, curr_preset_->comp_blend_pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, milk_pipe_layout_, 0, 1, &curr_preset_->comp_sets[f][curr_pp], 0, nullptr);
                vkCmdDrawIndexed(cmd, comp_index_count_, 1, 0, 0, 0);
            } else {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, curr_preset_->comp_pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, milk_pipe_layout_, 0, 1, &curr_preset_->comp_sets[f][curr_pp], 0, nullptr);
                vkCmdDrawIndexed(cmd, comp_index_count_, 1, 0, 0, 0);
            }
            vkCmdEndRenderPass(cmd);
        }

        // PASS 4: Final Beat-Reactive HDR Bloom + Post-FX + Dear ImGui Overlay -> Swapchain
        {
            VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            rp.renderPass = ctx_.SwapchainRenderPass(); rp.framebuffer = frame.swapchain_fb;
            rp.renderArea = {{0, 0}, sc_ext};
            rp.clearValueCount = 1; rp.pClearValues = &clear_black;
            vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
            set_vp(sc_ext.width, sc_ext.height);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, postfx_pipeline_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, postfx_pipe_layout_, 0, 1, &postfx_sets_preset_[f], 0, nullptr);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            if (overlay_cb) overlay_cb(cmd);
            vkCmdEndRenderPass(cmd);
        }
    } else {
        // =====================================================================
        // BUILT-IN SHOWCASE MODE (fallback when no .milk preset is active)
        // =====================================================================
        BuildShowcaseWarpMesh(audio, dt, f);
        BuildShowcasePrimitives(audio, f);

        {
            VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            rp.renderPass = hdr_render_pass_; rp.framebuffer = vs_fbs_[curr_pp];
            rp.renderArea = {{0, 0}, {fb_width_, fb_height_}};
            rp.clearValueCount = 1; rp.pClearValues = &clear_black;
            vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
            set_vp(fb_width_, fb_height_);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, showcase_warp_pipeline_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, showcase_warp_pipe_layout_, 0, 1, &showcase_warp_sets_[f][prev_pp], 0, nullptr);
            vkCmdBindVertexBuffers(cmd, 0, 1, &warp_vbo_[f].buffer, &zero_off);
            vkCmdBindIndexBuffer(cmd, warp_ibo_.buffer, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, warp_index_count_, 1, 0, 0, 0);
            if (!cpu_prim_add_.empty()) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, prim_additive_pipeline_);
                vkCmdBindVertexBuffers(cmd, 0, 1, &prim_add_vbo_[f].buffer, &zero_off);
                vkCmdDraw(cmd, static_cast<uint32_t>(cpu_prim_add_.size()), 1, 0, 0);
            }
            vkCmdEndRenderPass(cmd);
        }

        const uint32_t blur_count = std::clamp(prof.blur_levels, 1u, kMaxBlurLevels);
        for (uint32_t lvl = 0; lvl < blur_count; ++lvl) {
            const auto& dst_img = blur_targets_[lvl];
            const auto& src_img = (lvl == 0) ? vs_targets_[curr_pp] : blur_targets_[lvl - 1];
            VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            rp.renderPass = hdr_render_pass_; rp.framebuffer = blur_fbs_[lvl];
            rp.renderArea = {{0, 0}, {dst_img.width, dst_img.height}};
            rp.clearValueCount = 1; rp.pClearValues = &clear_black;
            vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
            set_vp(dst_img.width, dst_img.height);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blur_pipeline_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blur_pipe_layout_, 0, 1, &blur_sets_[curr_pp][lvl], 0, nullptr);
            BlurPushConstants pc{{1.0f / static_cast<float>(src_img.width), 1.0f / static_cast<float>(src_img.height),
                                  1.25f + 0.15f * static_cast<float>(lvl), static_cast<float>(lvl)}};
            vkCmdPushConstants(cmd, blur_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRenderPass(cmd);
        }

        {
            VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            rp.renderPass = ctx_.SwapchainRenderPass(); rp.framebuffer = frame.swapchain_fb;
            rp.renderArea = {{0, 0}, sc_ext};
            rp.clearValueCount = 1; rp.pClearValues = &clear_black;
            vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
            set_vp(sc_ext.width, sc_ext.height);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, postfx_showcase_pipeline_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, postfx_pipe_layout_, 0, 1, &postfx_sets_showcase_[f][curr_pp], 0, nullptr);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            if (overlay_cb) overlay_cb(cmd);
            vkCmdEndRenderPass(cmd);
        }
    }

    ping_pong_ = curr_pp;
    return ctx_.EndFrame(frame);
}

}  // namespace md::renderer
