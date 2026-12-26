#pragma once

#include "engine/audio/beat_analyzer.h"
#include "engine/preset/milk_preset.h"

#include <projectm-eval.h>

#include <array>
#include <cstdint>
#include <string>

namespace md::preset {

// Evaluated per-frame preset outputs used by warp mesh, borders, waves, shapes, and shaders.
struct EvaluatedFrameState {
    float zoom = 1.0f, zoomexp = 1.0f, rot = 0.0f, warp = 1.0f;
    float cx = 0.5f, cy = 0.5f, dx = 0.0f, dy = 0.0f, sx = 1.0f, sy = 1.0f;
    float decay = 0.98f, gamma = 2.0f;
    float wave_a = 0.8f, wave_r = 1.0f, wave_g = 1.0f, wave_b = 1.0f;
    float wave_x = 0.5f, wave_y = 0.5f, wave_mystery = 0.0f;
    int wave_mode = 0;
    bool wave_usedots = false, wave_thick = false, wave_additive = false, wave_brighten = true;
    bool darken_center = false, wrap = true, invert = false, brighten = false, darken = false, solarize = false;
    float echo_zoom = 2.0f, echo_alpha = 0.0f;
    int echo_orient = 0;
    float ob_size = 0.01f, ob_r = 0.0f, ob_g = 0.0f, ob_b = 0.0f, ob_a = 0.0f;
    float ib_size = 0.01f, ib_r = 0.25f, ib_g = 0.25f, ib_b = 0.25f, ib_a = 0.0f;
    float mv_x = 12.0f, mv_y = 9.0f, mv_dx = 0.0f, mv_dy = 0.0f, mv_l = 0.9f;
    float mv_r = 1.0f, mv_g = 1.0f, mv_b = 1.0f, mv_a = 0.0f;
    float blur1_min = 0.0f, blur2_min = 0.0f, blur3_min = 0.0f;
    float blur1_max = 1.0f, blur2_max = 1.0f, blur3_max = 1.0f;
    float blur1_edge_darken = 0.25f;
    std::array<float, kNumQVars> q{};
};

struct EvaluatedVertexWarp {
    float zoom = 1.0f, zoomexp = 1.0f, rot = 0.0f, warp = 1.0f;
    float cx = 0.5f, cy = 0.5f, dx = 0.0f, dy = 0.0f, sx = 1.0f, sy = 1.0f;
};

struct EvaluatedShapeInstance {
    int sides = 4;
    bool additive = false, textured = false, thick = false;
    float x = 0.5f, y = 0.5f, rad = 0.1f, ang = 0.0f;
    float tex_ang = 0.0f, tex_zoom = 1.0f;
    float r = 1.0f, g = 0.0f, b = 0.0f, a = 1.0f;
    float r2 = 0.0f, g2 = 1.0f, b2 = 0.0f, a2 = 0.0f;
    float border_r = 1.0f, border_g = 1.0f, border_b = 1.0f, border_a = 0.0f;
};

struct EvaluatedWavePoint {
    float x = 0.5f, y = 0.5f;
    float r = 1.0f, g = 1.0f, b = 1.0f, a = 1.0f;
};

// Portable EEL2 runtime (backed by projectm-eval) executing all preset, wave, and shape equations.
class PresetEelRuntime {
public:
    PresetEelRuntime();
    ~PresetEelRuntime();

    PresetEelRuntime(const PresetEelRuntime&) = delete;
    PresetEelRuntime& operator=(const PresetEelRuntime&) = delete;

    // Compiles all EEL2 programs and executes init equations once.
    // Returns false only if catastrophic allocation failed; individual equation syntax errors are collected in Errors().
    bool Init(const MilkPreset& preset);
    void Shutdown();

    bool HasPerPixelCode() const { return pv_code_ != nullptr; }
    bool CompiledCleanly() const { return errors_.empty(); }
    const std::string& Errors() const { return errors_; }

    // Runs preset per_frame equations and prepares per_vertex read-only vars.
    EvaluatedFrameState EvalPerFrame(const MilkPreset& preset,
                                     const md::audio::AudioFrame& audio,
                                     float time, float fps, uint32_t frame, float progress,
                                     uint32_t mesh_x, uint32_t mesh_y,
                                     uint32_t pixels_x, uint32_t pixels_y,
                                     float aspect_x, float aspect_y);

    // Evaluates per_pixel equations for one vertex of the warp grid.
    EvaluatedVertexWarp EvalPerVertex(const EvaluatedFrameState& pf, float x, float y, float rad, float ang);

    // Evaluates custom shape `shape_idx`, instance `inst_idx`.
    EvaluatedShapeInstance EvalCustomShape(const MilkPreset& preset, int shape_idx, int inst_idx,
                                           const EvaluatedFrameState& pf,
                                           const md::audio::AudioFrame& audio,
                                           float time, float fps, uint32_t frame, float progress);

    // Prepares custom wave `wave_idx` per_frame and returns sample count to evaluate.
    int BeginCustomWave(const MilkPreset& preset, int wave_idx,
                        const EvaluatedFrameState& pf,
                        const md::audio::AudioFrame& audio,
                        float time, float fps, uint32_t frame, float progress,
                        float& out_r, float& out_g, float& out_b, float& out_a);

    // Evaluates one point of custom wave `wave_idx`.
    EvaluatedWavePoint EvalCustomWavePoint(int wave_idx, float sample_t, float val1, float val2,
                                           float base_r, float base_g, float base_b, float base_a);

private:
    struct CommonAudioVars {
        PRJM_EVAL_F *time = nullptr, *fps = nullptr, *frame = nullptr, *progress = nullptr;
        PRJM_EVAL_F *bass = nullptr, *mid = nullptr, *treb = nullptr;
        PRJM_EVAL_F *bass_att = nullptr, *mid_att = nullptr, *treb_att = nullptr;
        // Next-gen MilkDrop Next musical brain extensions (available to new .milk presets!)
        PRJM_EVAL_F *kick = nullptr, *snare = nullptr, *hihat = nullptr, *sub_bass = nullptr;
        PRJM_EVAL_F *onset = nullptr, *bpm = nullptr, *beat_phase = nullptr, *bar_phase = nullptr;
        PRJM_EVAL_F *is_drop = nullptr, *buildup = nullptr, *stereo_width = nullptr, *stereo_pan = nullptr;
        PRJM_EVAL_F *stem_drums = nullptr, *stem_bass = nullptr, *stem_vocals = nullptr, *stem_other = nullptr;
        std::array<PRJM_EVAL_F*, kNumQVars> q{};
    };

    struct WaveContext {
        projectm_eval_context* pf_ctx = nullptr;
        projectm_eval_context* pp_ctx = nullptr;
        projectm_eval_code* pf_code = nullptr;
        projectm_eval_code* pp_code = nullptr;
        CommonAudioVars pf_audio{};
        CommonAudioVars pp_audio{};
        std::array<PRJM_EVAL_F*, kNumTVars> pf_t{};
        std::array<PRJM_EVAL_F*, kNumTVars> pp_t{};
        std::array<double, kNumTVars> t_after_init{};
        PRJM_EVAL_F *pf_r = nullptr, *pf_g = nullptr, *pf_b = nullptr, *pf_a = nullptr, *pf_samples = nullptr;
        PRJM_EVAL_F *pp_sample = nullptr, *pp_val1 = nullptr, *pp_val2 = nullptr;
        PRJM_EVAL_F *pp_x = nullptr, *pp_y = nullptr;
        PRJM_EVAL_F *pp_r = nullptr, *pp_g = nullptr, *pp_b = nullptr, *pp_a = nullptr;
    };

    struct ShapeContext {
        projectm_eval_context* pf_ctx = nullptr;
        projectm_eval_code* pf_code = nullptr;
        CommonAudioVars pf_audio{};
        std::array<PRJM_EVAL_F*, kNumTVars> pf_t{};
        std::array<double, kNumTVars> t_after_init{};
        PRJM_EVAL_F *x = nullptr, *y = nullptr, *rad = nullptr, *ang = nullptr;
        PRJM_EVAL_F *tex_zoom = nullptr, *tex_ang = nullptr;
        PRJM_EVAL_F *sides = nullptr, *additive = nullptr, *textured = nullptr, *thick = nullptr;
        PRJM_EVAL_F *num_inst = nullptr, *instance = nullptr;
        PRJM_EVAL_F *r = nullptr, *g = nullptr, *b = nullptr, *a = nullptr;
        PRJM_EVAL_F *r2 = nullptr, *g2 = nullptr, *b2 = nullptr, *a2 = nullptr;
        PRJM_EVAL_F *border_r = nullptr, *border_g = nullptr, *border_b = nullptr, *border_a = nullptr;
    };

    static void RegisterCommonVars(projectm_eval_context* ctx, CommonAudioVars& out);
    static void PopulateCommonVars(CommonAudioVars& dst, const md::audio::AudioFrame& audio,
                                   float time, float fps, uint32_t frame, float progress);
    static std::string StripEelComments(const std::string& src);
    projectm_eval_code* CompileOrRecordError(projectm_eval_context* ctx, const std::string& code, const char* tag);

    // Preset-wide shared gmegabuf + reg00..reg99
    projectm_eval_mem_buffer global_mem_ = nullptr;
    PRJM_EVAL_F global_regs_[100]{};

    // Per-frame & per-vertex contexts
    projectm_eval_context* pf_ctx_ = nullptr;
    projectm_eval_context* pv_ctx_ = nullptr;
    projectm_eval_code* pf_code_ = nullptr;
    projectm_eval_code* pv_code_ = nullptr;
    CommonAudioVars pf_audio_{};
    CommonAudioVars pv_audio_{};

    // Per-frame built-ins
    PRJM_EVAL_F *pf_zoom_ = nullptr, *pf_zoomexp_ = nullptr, *pf_rot_ = nullptr, *pf_warp_ = nullptr;
    PRJM_EVAL_F *pf_cx_ = nullptr, *pf_cy_ = nullptr, *pf_dx_ = nullptr, *pf_dy_ = nullptr, *pf_sx_ = nullptr, *pf_sy_ = nullptr;
    PRJM_EVAL_F *pf_decay_ = nullptr, *pf_gamma_ = nullptr;
    PRJM_EVAL_F *pf_wave_a_ = nullptr, *pf_wave_r_ = nullptr, *pf_wave_g_ = nullptr, *pf_wave_b_ = nullptr;
    PRJM_EVAL_F *pf_wave_x_ = nullptr, *pf_wave_y_ = nullptr, *pf_wave_mystery_ = nullptr, *pf_wave_mode_ = nullptr;
    PRJM_EVAL_F *pf_wave_usedots_ = nullptr, *pf_wave_thick_ = nullptr, *pf_wave_additive_ = nullptr, *pf_wave_brighten_ = nullptr;
    PRJM_EVAL_F *pf_darken_center_ = nullptr, *pf_wrap_ = nullptr, *pf_invert_ = nullptr, *pf_brighten_ = nullptr, *pf_darken_ = nullptr, *pf_solarize_ = nullptr;
    PRJM_EVAL_F *pf_echo_zoom_ = nullptr, *pf_echo_alpha_ = nullptr, *pf_echo_orient_ = nullptr;
    PRJM_EVAL_F *pf_ob_size_ = nullptr, *pf_ob_r_ = nullptr, *pf_ob_g_ = nullptr, *pf_ob_b_ = nullptr, *pf_ob_a_ = nullptr;
    PRJM_EVAL_F *pf_ib_size_ = nullptr, *pf_ib_r_ = nullptr, *pf_ib_g_ = nullptr, *pf_ib_b_ = nullptr, *pf_ib_a_ = nullptr;
    PRJM_EVAL_F *pf_mv_x_ = nullptr, *pf_mv_y_ = nullptr, *pf_mv_dx_ = nullptr, *pf_mv_dy_ = nullptr, *pf_mv_l_ = nullptr;
    PRJM_EVAL_F *pf_mv_r_ = nullptr, *pf_mv_g_ = nullptr, *pf_mv_b_ = nullptr, *pf_mv_a_ = nullptr;
    PRJM_EVAL_F *pf_monitor_ = nullptr;
    PRJM_EVAL_F *pf_meshx_ = nullptr, *pf_meshy_ = nullptr, *pf_pixelsx_ = nullptr, *pf_pixelsy_ = nullptr;
    PRJM_EVAL_F *pf_aspectx_ = nullptr, *pf_aspecty_ = nullptr;
    PRJM_EVAL_F *pf_blur1min_ = nullptr, *pf_blur2min_ = nullptr, *pf_blur3min_ = nullptr;
    PRJM_EVAL_F *pf_blur1max_ = nullptr, *pf_blur2max_ = nullptr, *pf_blur3max_ = nullptr;
    PRJM_EVAL_F *pf_blur1_edge_darken_ = nullptr;

    // Per-vertex built-ins
    PRJM_EVAL_F *pv_zoom_ = nullptr, *pv_zoomexp_ = nullptr, *pv_rot_ = nullptr, *pv_warp_ = nullptr;
    PRJM_EVAL_F *pv_cx_ = nullptr, *pv_cy_ = nullptr, *pv_dx_ = nullptr, *pv_dy_ = nullptr, *pv_sx_ = nullptr, *pv_sy_ = nullptr;
    PRJM_EVAL_F *pv_x_ = nullptr, *pv_y_ = nullptr, *pv_rad_ = nullptr, *pv_ang_ = nullptr;
    PRJM_EVAL_F *pv_meshx_ = nullptr, *pv_meshy_ = nullptr, *pv_pixelsx_ = nullptr, *pv_pixelsy_ = nullptr;
    PRJM_EVAL_F *pv_aspectx_ = nullptr, *pv_aspecty_ = nullptr;

    std::array<double, kNumQVars> q_after_init_{};
    double monitor_after_init_ = 0.0;

    std::array<WaveContext, kMaxCustomWaves> waves_{};
    std::array<ShapeContext, kMaxCustomShapes> shapes_{};
    std::string errors_;
};

}  // namespace md::preset
