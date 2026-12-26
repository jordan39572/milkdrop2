#pragma once

#include "engine/audio/fft.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace md::audio {

// User-tunable musical reactivity and stem-mixing controls (live from the VJ Deck).
struct ReactivityConfig {
    float punch = 1.45f;              // [0.0 .. 2.5] Transient punch injection into legacy & next-gen signals
    float sensitivity = 1.15f;        // [0.5 .. 2.5] Overall onset/flux sensitivity
    float dynamic_expansion = 0.75f;  // [0.0 .. 1.5] Defeats loudness-war compression on modern tracks
    float drums_gain = 1.25f;         // Per-stem routing fader
    float bass_gain = 1.20f;
    float vocals_gain = 1.00f;
    float other_gain = 0.85f;
    bool adaptive_genre_mode = true;  // Auto-adapts threshold/compression across ambient -> EDM/metal
};

struct StemEstimate {
    float drums = 0.0f;   // Percussive transients (kick/snare/hats)
    float bass = 0.0f;    // Low-end harmonic & sub-bass sustain
    float vocals = 0.0f;  // Center-panned harmonic mid-band
    float other = 0.0f;   // Stereo instruments / synth / guitars
};

// Pluggable stem separation backend (Tier-1 Causal HPSS built-in; Phase 3 plugs in ONNX Runtime DirectML/XNNPACK).
class IStemBackend {
public:
    virtual ~IStemBackend() = default;
    virtual const char* Name() const = 0;
    virtual StemEstimate Update(const float* mag_mid, const float* mag_side, size_t num_bins, float sample_rate) = 0;
};

// Complete per-frame audio analysis output consumed by legacy .milk presets, next-gen shaders, Auto-DJ & VR.
struct AudioFrame {
    static constexpr size_t kWaveformSamples = 576;  // Matches MilkDrop 2 waveform resolution
    static constexpr size_t kSpectrumBins = 512;     // Matches MilkDrop 2 spectrum resolution

    // Time & frequency buffers (normalized float32 stereo)
    std::array<float, kWaveformSamples> wave_l{};
    std::array<float, kWaveformSamples> wave_r{};
    std::array<float, kSpectrumBins> spec_l{};
    std::array<float, kSpectrumBins> spec_r{};

    // Supercharged legacy MilkDrop 2 bands (average ~1.0, spikes cleanly to 2.5-4.5+ on punchy beats!)
    float bass = 1.0f;
    float mid = 1.0f;
    float treb = 1.0f;
    float bass_att = 1.0f;
    float mid_att = 1.0f;
    float treb_att = 1.0f;

    // 6 perceptual frequency bands (normalized relative energy)
    float sub_bass = 0.0f;     // 20 - 80 Hz
    float kick_band = 0.0f;    // 80 - 180 Hz
    float low_mid = 0.0f;      // 180 - 500 Hz
    float vocal_mid = 0.0f;    // 500 - 2500 Hz
    float snare_pres = 0.0f;   // 2500 - 6000 Hz
    float air_hihat = 0.0f;    // 6000 - 16000 Hz

    // Zero-lag (<5 ms fast-path) spectral-flux onset envelopes [0..1+]
    float kick_env = 0.0f;
    float snare_env = 0.0f;
    float hihat_env = 0.0f;
    float groove_env = 0.0f;   // Broadband 5-band SuperFlux musical onset (works on acoustic/piano/syncopated!)
    float onset = 0.0f;        // Combined percussive + groove onset envelope
    bool beat_triggered = false;

    // 4-stem separation levels [0..2+]
    StemEstimate stems{};

    // Tempo, musical phrasing, buildups & drops
    float bpm = 120.0f;
    float bpm_confidence = 0.0f;  // [0..1] Calibrated SNR x phase-coherence confidence
    float beat_phase = 0.0f;      // [0..1) within current beat
    float bar_phase = 0.0f;       // [0..1) within current 4-beat bar
    float beat_pulse = 0.0f;      // Sharp pulse locked to BPM phase
    float buildup = 0.0f;         // [0..1] Rising tension/snare-roll detector
    float is_drop = 0.0f;         // [0..1] Decaying impact flag on musical drop

    // Stereo field & loudness dynamics
    float rms = 0.0f;
    float crest_factor = 1.0f;    // Peak/RMS ratio (low = brickwalled EDM/metal, high = dynamic/ambient)
    float stereo_width = 0.0f;    // [0..1] Side / (Mid + Side)
    float stereo_pan = 0.0f;      // [-1..+1] Left (-1) to Right (+1)
};

struct TempoDiagnostics {
    float max_inst = 0.0f;
    float bg_median = 0.0f;
    float bg_mad = 0.0f;
    float z_score = 0.0f;
    float phase_coh = 0.0f;
    float lock_stability = 0.0f;
};

// Hybrid Dual-Path Musical Brain:
// - Audio-clocked 100 Hz (10 ms hop) 5-band SuperFlux Onset Novelty Function (immune to render FPS!)
// - Dual-stream zero-mean Pearson Comb-Filter Tempogram (60-190 BPM, 0.5 BPM bins, scale-adaptive
//   swing tolerance, beat-occupancy octave disambiguation, temporal lock stability, global phase PLL)
// - Fast-path dual-resolution STFT (1024 + 4096) + adaptive dynamic-range expander + Causal HPSS stems.
class BeatAnalyzer {
public:
    explicit BeatAnalyzer(uint32_t sample_rate = 48000);

    void Reset();
    void SetStemBackend(std::unique_ptr<IStemBackend> backend);
    const char* StemBackendName() const;

    // Pushes new stereo samples and updates the analyzed AudioFrame for the current render tick.
    const AudioFrame& Process(const float* in_l, const float* in_r, size_t num_frames,
                              float dt_seconds, const ReactivityConfig& config);

    const AudioFrame& CurrentFrame() const { return frame_; }
    const TempoDiagnostics& LastDiagnostics() const { return diag_; }

private:
    static constexpr size_t kFastFftSize = 1024;
    static constexpr size_t kBassFftSize = 4096;

    // Strictly audio-sample-clocked 100 Hz ODF & Tempogram constants
    static constexpr float kOdfRateHz = 100.0f;
    static constexpr size_t kOdfHistoryLen = 900;     // 9.0 seconds @ 100 Hz (10-28 full beats!)
    static constexpr float kMinBpm = 60.0f;
    static constexpr float kMaxBpm = 190.0f;
    static constexpr float kBpmStep = 0.5f;
    static constexpr size_t kNumBpmBins = 261;        // (190 - 60) / 0.5 + 1

    void StepOdfHop();
    void UpdateTempogramAndPhase();
    void UpdateSpectralFluxAndOnsets(float dt, float agc_gain, bool has_new_audio, const ReactivityConfig& cfg);
    void UpdatePhaseOscillatorAndDrops(float dt);

    uint32_t sample_rate_ = 48000;
    size_t odf_hop_samples_ = 480;  // sample_rate_ / 100
    size_t odf_sample_accum_ = 0;
    uint64_t frame_index_ = 0;

    // Rolling 4096-sample stereo history buffer
    std::vector<float> hist_l_;
    std::vector<float> hist_r_;
    size_t hist_write_ = 0;

    // Scratch contiguous windows for FFT
    std::vector<float> win_fast_l_;
    std::vector<float> win_fast_r_;
    std::vector<float> win_fast_mid_;
    std::vector<float> win_fast_side_;
    std::vector<float> win_bass_mono_;
    std::vector<float> win_odf_mono_;

    RealFFT fft_fast_{kFastFftSize};
    RealFFT fft_bass_{kBassFftSize};
    RealFFT fft_odf_{kFastFftSize};

    std::vector<float> mag_fast_l_;
    std::vector<float> mag_fast_r_;
    std::vector<float> mag_fast_mid_;
    std::vector<float> mag_fast_side_;
    std::vector<float> mag_bass_;
    std::vector<float> prev_mag_fast_;
    std::vector<float> prev_mag_bass_;

    // Audio-clocked 100 Hz SuperFlux ODF state
    std::vector<float> mag_odf_;
    std::vector<float> prev_mag_odf_;
    std::array<float, 5> odf_band_mean_{};
    std::array<float, 5> odf_band_scale_{};
    std::array<float, kOdfHistoryLen> odf_ring_{};
    std::array<float, kOdfHistoryLen> odf_low_ring_{};
    std::array<float, kOdfHistoryLen> odf_high_ring_{};
    std::array<float, kOdfHistoryLen> odf_rms_ring_{};
    size_t odf_write_ = 0;
    size_t odf_filled_ = 0;
    size_t odf_hops_since_eval_ = 0;
    float latest_odf_val_ = 0.0f;
    float odf_running_mean_ = 0.05f;
    float odf_running_var_ = 0.002f;
    float odf_agc_rms_ = 0.08f;
    float groove_cooldown_ = 0.0f;

    // Tempogram belief & phase-lock state
    std::array<float, kNumBpmBins> tempo_belief_{};
    bool tempo_initialized_ = false;
    float bpm_estimate_ = 120.0f;
    float raw_bpm_confidence_ = 0.0f;
    float target_beat_phase_ = 0.0f;
    float phase_coherence_ = 0.0f;
    float phase_target_age_sec_ = 0.0f;
    bool have_phase_target_ = false;
    float silence_sec_ = 0.0f;
    float tempo_lock_stability_ = 0.0f;
    TempoDiagnostics diag_{};

    // Adaptive baselines & per-frame flux tracking
    std::array<float, 6> band_avg_{};
    std::array<float, 3> legacy_long_avg_{0.25f, 0.25f, 0.25f};
    std::array<float, 3> legacy_att_{1.0f, 1.0f, 1.0f};
    float flux_kick_avg_ = 0.05f;
    float flux_kick_var_ = 0.002f;
    float flux_snare_avg_ = 0.05f;
    float flux_snare_var_ = 0.002f;
    float flux_hat_avg_ = 0.04f;
    float flux_hat_var_ = 0.002f;
    float kick_cooldown_ = 0.0f;
    float snare_cooldown_ = 0.0f;
    float hat_cooldown_ = 0.0f;
    float agc_rms_ = 0.15f;

    // Beat/bar phase & drop detector state
    float beat_phase_ = 0.0f;
    int beat_in_bar_ = 0;
    float energy_short_ = 0.0f;
    float energy_long_ = 0.15f;
    float pre_drop_tension_ = 0.0f;
    float drop_cooldown_ = 0.0f;
    float bass_drought_sec_ = 0.0f;

    std::unique_ptr<IStemBackend> stem_backend_;
    AudioFrame frame_{};
};

}  // namespace md::audio
