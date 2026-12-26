#pragma once

#include "engine/audio/audio_source.h"

#include <atomic>
#include <cstdint>

namespace md::audio {

enum class SynthGroove : int {
    EdmDrop = 0,     // 128 BPM four-on-the-floor kick, offbeat hats, supersaw chords, 16-beat buildup/drop
    Trap808 = 1,     // 90 BPM sub-bass 808s, crisp snare on 2&4, hi-hat rolls, centered vocal formant
    AmbientPulse = 2 // 96 BPM quiet stereo pads + warm pulses (tests adaptive dynamic-range expansion)
};

// Deterministic real-time stereo musical synthesizer for testing DSP/visuals without external audio.
class SyntheticAudioSource final : public IAudioSource {
public:
    explicit SyntheticAudioSource(uint32_t sample_rate = 48000);

    bool Start() override;
    void Stop() override;
    bool IsRunning() const override { return running_.load(std::memory_order_relaxed); }
    uint32_t SampleRate() const override { return sample_rate_; }
    std::string Name() const override { return "Synthetic Beat Generator"; }

    size_t PullStereo(float* out_l, float* out_r, size_t max_frames) override;

    void SetGroove(SynthGroove groove) { groove_.store(static_cast<int>(groove), std::memory_order_relaxed); }
    SynthGroove Groove() const { return static_cast<SynthGroove>(groove_.load(std::memory_order_relaxed)); }

    void SetBpm(float bpm) { bpm_.store(bpm, std::memory_order_relaxed); }
    float Bpm() const { return bpm_.load(std::memory_order_relaxed); }

    void SetMasterGain(float gain) { gain_.store(gain, std::memory_order_relaxed); }
    float MasterGain() const { return gain_.load(std::memory_order_relaxed); }

    void TriggerManualDrop() { manual_drop_trigger_.store(true, std::memory_order_relaxed); }

    // Advance directly by `num_frames` (used in unit tests without wall-clock coupling).
    void RenderFrames(float* out_l, float* out_r, size_t num_frames);

private:
    float NextNoise();

    uint32_t sample_rate_ = 48000;
    std::atomic<bool> running_{false};
    std::atomic<int> groove_{static_cast<int>(SynthGroove::EdmDrop)};
    std::atomic<float> bpm_{128.0f};
    std::atomic<float> gain_{0.85f};
    std::atomic<bool> manual_drop_trigger_{false};

    uint64_t sample_cursor_ = 0;
    uint32_t rng_state_ = 0x13579BDFu;
    double synth_phase_l_ = 0.0;
    double synth_phase_r_ = 0.0;
    double vocal_phase_ = 0.0;
    double sub_phase_ = 0.0;
    double last_pull_time_sec_ = -1.0;
};

}  // namespace md::audio
