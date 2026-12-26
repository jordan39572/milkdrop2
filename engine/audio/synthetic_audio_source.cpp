#include "engine/audio/synthetic_audio_source.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace md::audio {

namespace {
constexpr double kTwoPi = 6.28318530717958647692;

double NowSeconds() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double>(clock::now() - t0).count();
}
}  // namespace

SyntheticAudioSource::SyntheticAudioSource(uint32_t sample_rate)
    : sample_rate_(sample_rate) {}

bool SyntheticAudioSource::Start() {
    running_.store(true, std::memory_order_relaxed);
    last_pull_time_sec_ = NowSeconds();
    return true;
}

void SyntheticAudioSource::Stop() {
    running_.store(false, std::memory_order_relaxed);
}

float SyntheticAudioSource::NextNoise() {
    uint32_t x = rng_state_;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state_ = x;
    return (static_cast<float>(x & 0x00FFFFFFu) / 8388608.0f) - 1.0f;
}

size_t SyntheticAudioSource::PullStereo(float* out_l, float* out_r, size_t max_frames) {
    if (!IsRunning() || !out_l || !out_r || max_frames == 0) return 0;

    const double now = NowSeconds();
    if (last_pull_time_sec_ < 0.0) {
        last_pull_time_sec_ = now;
        return 0;
    }

    double dt = now - last_pull_time_sec_;
    if (dt < 0.0) dt = 0.0;
    if (dt > 0.1) dt = 0.1;  // clamp stalls

    const size_t wanted = static_cast<size_t>(dt * static_cast<double>(sample_rate_));
    const size_t count = std::min(wanted, max_frames);
    if (count == 0) return 0;

    last_pull_time_sec_ += static_cast<double>(count) / static_cast<double>(sample_rate_);
    RenderFrames(out_l, out_r, count);
    return count;
}

void SyntheticAudioSource::RenderFrames(float* out_l, float* out_r, size_t num_frames) {
    const SynthGroove groove = Groove();
    const double sr = static_cast<double>(sample_rate_);
    const double bpm = std::clamp(static_cast<double>(Bpm()), 50.0, 200.0);
    const double beats_per_sec = bpm / 60.0;
    const float master_gain = std::clamp(MasterGain(), 0.0f, 1.5f);

    if (manual_drop_trigger_.exchange(false, std::memory_order_relaxed)) {
        // Snap cursor to beat 16 (start of drop phrase)
        const double sec_per_beat = 60.0 / bpm;
        sample_cursor_ = static_cast<uint64_t>(16.0 * sec_per_beat * sr);
    }

    for (size_t i = 0; i < num_frames; ++i) {
        const double t = static_cast<double>(sample_cursor_) / sr;
        const double beat_total = t * beats_per_sec;
        const double beat_frac = beat_total - std::floor(beat_total);
        const int beat_in_bar = static_cast<int>(std::floor(beat_total)) % 4;
        const int beat_in_phrase = static_cast<int>(std::floor(beat_total)) % 32;

        float l = 0.0f;
        float r = 0.0f;

        if (groove == SynthGroove::EdmDrop) {
            // 32-beat structure: beats 0..7 verse, 8..15 buildup (snare roll + riser, no kick), 16..31 heavy drop!
            const bool is_buildup = (beat_in_phrase >= 8 && beat_in_phrase < 16);
            const bool is_drop = (beat_in_phrase >= 16);

            // Kick on every beat except buildup
            if (!is_buildup) {
                const double kick_t = beat_frac / beats_per_sec;
                const double kick_env = std::exp(-kick_t * 14.0);
                const double kick_freq = 48.0 + 135.0 * std::exp(-kick_t * 42.0);
                sub_phase_ += kTwoPi * kick_freq / sr;
                const float kick = static_cast<float>(std::sin(sub_phase_) * kick_env * (is_drop ? 0.95 : 0.72));
                l += kick;
                r += kick;
            } else {
                // Snare roll doubling speed across buildup
                const double roll_div = (beat_in_phrase >= 14) ? 8.0 : (beat_in_phrase >= 12 ? 4.0 : 2.0);
                const double roll_frac = std::fmod(beat_total * roll_div, 1.0);
                const float roll_env = static_cast<float>(std::exp(-roll_frac * 18.0));
                const float buildup_prog = static_cast<float>(beat_in_phrase - 8 + beat_frac) / 8.0f;
                const float snare = NextNoise() * roll_env * (0.25f + 0.45f * buildup_prog);
                const float riser_freq = 220.0f + 1600.0f * buildup_prog * buildup_prog;
                synth_phase_l_ += kTwoPi * riser_freq / sr;
                const float riser = static_cast<float>(std::sin(synth_phase_l_)) * 0.22f * buildup_prog;
                l += snare + riser;
                r += snare - riser * 0.6f;
            }

            // Crisp offbeat hi-hat
            const double hat_frac = std::fmod(beat_total + 0.5, 1.0);
            const float hat_env = static_cast<float>(std::exp(-hat_frac * 45.0));
            const float hat = NextNoise() * hat_env * (is_drop ? 0.30f : 0.16f);
            l += hat * 0.85f;
            r += hat * 1.15f;

            // Stereo supersaw lead/chords (side-chained on kick)
            const double chord_roots[4] = {110.0, 130.81, 146.83, 164.81};
            const double root = chord_roots[(beat_in_phrase / 4) % 4];
            const float sidechain = is_buildup ? 0.5f : static_cast<float>(std::min(1.0, beat_frac * 2.5));
            synth_phase_l_ += kTwoPi * (root * 2.003) / sr;
            synth_phase_r_ += kTwoPi * (root * 2.997) / sr;
            const float pad_l = static_cast<float>(std::tanh(1.8 * std::sin(synth_phase_l_))) * 0.24f * sidechain;
            const float pad_r = static_cast<float>(std::tanh(1.8 * std::sin(synth_phase_r_))) * 0.24f * sidechain;
            l += pad_l * (is_drop ? 1.35f : 0.7f);
            r += pad_r * (is_drop ? 1.35f : 0.7f);

            // Centered vocal-range melodic pulse on drops
            if (is_drop) {
                const double vfreq = root * 4.0 * (1.0 + 0.012 * std::sin(t * 28.0));
                vocal_phase_ += kTwoPi * vfreq / sr;
                const float v_env = 0.5f + 0.5f * static_cast<float>(std::sin(beat_total * kTwoPi * 0.5));
                const float vocal = static_cast<float>(std::sin(vocal_phase_) + 0.45 * std::sin(vocal_phase_ * 2.0)) *
                                    0.18f * v_env;
                l += vocal;
                r += vocal;
            }
        } else if (groove == SynthGroove::Trap808) {
            // Deep 808 on beat 0 and syncopated 2.5
            const double bar_pos = std::fmod(beat_total, 4.0);
            double kick_age = 10.0;
            if (bar_pos < 1.5) kick_age = bar_pos / beats_per_sec;
            else if (bar_pos >= 2.5) kick_age = (bar_pos - 2.5) / beats_per_sec;

            if (kick_age < 1.2) {
                const double env = std::exp(-kick_age * 3.8);
                const double freq = 42.0 + 95.0 * std::exp(-kick_age * 36.0);
                sub_phase_ += kTwoPi * freq / sr;
                const float boom = static_cast<float>(std::tanh(1.6 * std::sin(sub_phase_)) * env * 0.85);
                l += boom;
                r += boom;
            }

            // Snare/clap on beats 1 and 3 (2 & 4 in 1-based)
            if (beat_in_bar == 1 || beat_in_bar == 3) {
                const double st = beat_frac / beats_per_sec;
                const float s_env = static_cast<float>(std::exp(-st * 24.0));
                const float tone = static_cast<float>(std::sin(kTwoPi * 210.0 * st)) * 0.45f;
                const float clap = (NextNoise() * 0.65f + tone) * s_env * 0.72f;
                l += clap;
                r += clap;
            }

            // Fast 16th/32nd trap hi-hat rolls
            const double hat_div = (beat_in_bar == 3 && beat_frac > 0.5) ? 8.0 : 4.0;
            const double hf = std::fmod(beat_total * hat_div, 1.0);
            const float hat = NextNoise() * static_cast<float>(std::exp(-hf * 55.0)) * 0.24f;
            l += hat * 1.1f;
            r += hat * 0.9f;

            // Center vocal formant melody (800-1400 Hz)
            const double vfreq = (beat_in_bar < 2) ? 620.0 : 780.0;
            vocal_phase_ += kTwoPi * vfreq / sr;
            const float vocal = static_cast<float>(std::sin(vocal_phase_)) * 0.20f *
                                (0.4f + 0.6f * static_cast<float>(std::sin(beat_total * 1.5)));
            l += vocal;
            r += vocal;
        } else {
            // AmbientPulse: quiet dynamic signal with wide stereo pan + soft low pulse
            const float pan = 0.5f + 0.45f * static_cast<float>(std::sin(t * 0.45));
            synth_phase_l_ += kTwoPi * 220.0 / sr;
            synth_phase_r_ += kTwoPi * 329.63 / sr;
            const float pad_a = static_cast<float>(std::sin(synth_phase_l_)) * 0.14f;
            const float pad_b = static_cast<float>(std::sin(synth_phase_r_)) * 0.12f;

            // Gentle heartbeat pulse every 2 beats
            const double pulse_frac = std::fmod(beat_total * 0.5, 1.0);
            const double pt = pulse_frac / (beats_per_sec * 0.5);
            sub_phase_ += kTwoPi * (55.0 + 35.0 * std::exp(-pt * 18.0)) / sr;
            const float pulse = static_cast<float>(std::sin(sub_phase_) * std::exp(-pt * 6.5) * 0.28);

            l += pulse + pad_a * (1.0f - pan) + pad_b * pan;
            r += pulse + pad_a * pan + pad_b * (1.0f - pan);
        }

        // Gentle soft clip
        out_l[i] = std::tanh(l * master_gain);
        out_r[i] = std::tanh(r * master_gain);
        ++sample_cursor_;
    }
}

}  // namespace md::audio
