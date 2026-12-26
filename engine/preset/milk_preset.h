#pragma once

#include <array>
#include <filesystem>
#include <string>

namespace md::preset {

constexpr int kMaxCustomWaves = 4;
constexpr int kMaxCustomShapes = 4;
constexpr int kNumQVars = 32;
constexpr int kNumTVars = 8;

struct CustomWaveDesc {
    bool enabled = false;
    int samples = 512;
    int sep = 0;
    bool spectrum = false;
    bool use_dots = false;
    bool draw_thick = false;
    bool additive = false;
    float scaling = 1.0f;
    float smoothing = 0.5f;
    float r = 1.0f, g = 1.0f, b = 1.0f, a = 1.0f;

    std::string init_code;
    std::string per_frame_code;
    std::string per_point_code;
};

struct CustomShapeDesc {
    bool enabled = false;
    int sides = 4;
    bool additive = false;
    bool thick_outline = false;
    bool textured = false;
    int num_inst = 1;
    float x = 0.5f, y = 0.5f;
    float rad = 0.1f, ang = 0.0f;
    float tex_ang = 0.0f, tex_zoom = 1.0f;
    float r = 1.0f, g = 0.0f, b = 0.0f, a = 1.0f;
    float r2 = 0.0f, g2 = 1.0f, b2 = 0.0f, a2 = 0.0f;
    float border_r = 1.0f, border_g = 1.0f, border_b = 1.0f, border_a = 0.1f;

    std::string init_code;
    std::string per_frame_code;
};

// Complete parsed representation of a MilkDrop 1 / MilkDrop 2 .milk preset file.
struct MilkPreset {
    std::string name;
    std::filesystem::path source_path;

    int preset_version = 200;
    int ps_version = 0;
    int warp_ps_version = 0;
    int comp_ps_version = 0;
    float rating = 3.0f;

    // Post-processing & legacy flags
    float gamma_adj = 2.0f;
    float video_echo_zoom = 2.0f;
    float video_echo_alpha = 0.0f;
    int video_echo_orientation = 0;
    float decay = 0.98f;

    // Built-in main wave
    int wave_mode = 0;
    bool additive_waves = false;
    bool wave_dots = false;
    bool wave_thick = false;
    bool mod_wave_alpha_by_volume = false;
    bool maximize_wave_color = true;
    bool tex_wrap = true;
    bool darken_center = false;
    bool red_blue_stereo = false;
    bool brighten = false;
    bool darken = false;
    bool solarize = false;
    bool invert = false;

    float wave_alpha = 0.8f;
    float wave_scale = 1.0f;
    float wave_smoothing = 0.75f;
    float wave_param = 0.0f;
    float mod_wave_alpha_start = 0.75f;
    float mod_wave_alpha_end = 0.95f;
    float warp_anim_speed = 1.0f;
    float warp_scale = 1.0f;
    float zoom_exponent = 1.0f;
    float shader = 0.0f;

    // Motion / warp grid base controls
    float zoom = 1.0f;
    float rot = 0.0f;
    float cx = 0.5f;
    float cy = 0.5f;
    float dx = 0.0f;
    float dy = 0.0f;
    float warp = 1.0f;
    float sx = 1.0f;
    float sy = 1.0f;

    float wave_r = 1.0f, wave_g = 1.0f, wave_b = 1.0f;
    float wave_x = 0.5f, wave_y = 0.5f;

    // Outer & inner borders
    float ob_size = 0.01f, ob_r = 0.0f, ob_g = 0.0f, ob_b = 0.0f, ob_a = 0.0f;
    float ib_size = 0.01f, ib_r = 0.25f, ib_g = 0.25f, ib_b = 0.25f, ib_a = 0.0f;

    // Motion vectors
    float mv_x = 12.0f, mv_y = 9.0f;
    float mv_dx = 0.0f, mv_dy = 0.0f, mv_l = 0.9f;
    float mv_r = 1.0f, mv_g = 1.0f, mv_b = 1.0f, mv_a = 0.0f;

    // Blur ranges
    float blur1_min = 0.0f, blur2_min = 0.0f, blur3_min = 0.0f;
    float blur1_max = 1.0f, blur2_max = 1.0f, blur3_max = 1.0f;
    float blur1_edge_darken = 0.25f;

    std::array<CustomWaveDesc, kMaxCustomWaves> waves{};
    std::array<CustomShapeDesc, kMaxCustomShapes> shapes{};

    // EEL2 equations
    std::string per_frame_init_code;
    std::string per_frame_code;
    std::string per_pixel_code;

    // DX9 HLSL pixel shader bodies (empty = MilkDrop 1 default warp/comp shader)
    std::string warp_shader_code;
    std::string comp_shader_code;

    bool HasCustomWarpShader() const { return !warp_shader_code.empty(); }
    bool HasCustomCompShader() const { return !comp_shader_code.empty(); }
};

bool LoadMilkPresetFromFile(const std::filesystem::path& path, MilkPreset& out, std::string* out_error = nullptr);
bool ParseMilkPresetFromString(const std::string& content, const std::string& preset_name,
                               MilkPreset& out, std::string* out_error = nullptr);

}  // namespace md::preset
