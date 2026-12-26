#include "engine/audio/beat_analyzer.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace md::audio {

namespace {

constexpr float kEps = 1e-6f;

// Causal Harmonic-Percussive Source Separation (HPSS) + Mid/Side vocal isolation backend.
// Runs in <0.1 ms per frame on any CPU (Intel UHD 620 laptop & Quest ARM64).
class CausalHpssStemBackend final : public IStemBackend {
public:
    static constexpr size_t kHistoryFrames = 11;
    static constexpr size_t kBins = 256;

    CausalHpssStemBackend() {
        spec_hist_.assign(kHistoryFrames * kBins, 0.0f);
    }

    const char* Name() const override { return "Causal HPSS + Mid/Side (Tier 1)"; }

    StemEstimate Update(const float* mag_mid, const float* mag_side, size_t num_bins, float sample_rate) override {
        const size_t bins = std::min(num_bins, kBins);
        const size_t row = write_row_ * kBins;
        for (size_t b = 0; b < bins; ++b) {
            spec_hist_[row + b] = mag_mid[b] + 0.5f * mag_side[b];
        }
        write_row_ = (write_row_ + 1) % kHistoryFrames;
        filled_ = std::min(filled_ + 1, kHistoryFrames);

        const float bin_hz = sample_rate / static_cast<float>((num_bins - 1) * 2);

        float drums_e = 0.0f;
        float bass_e = 0.0f;
        float vocals_e = 0.0f;
        float other_e = 0.0f;

        std::array<float, kHistoryFrames> t_buf{};
        std::array<float, 9> f_buf{};

        // Evaluate the latest frame (causal: uses past kHistoryFrames frames only)
        const size_t cur_row = ((write_row_ + kHistoryFrames - 1) % kHistoryFrames) * kBins;

        for (size_t b = 1; b < bins; ++b) {
            const float cur = spec_hist_[cur_row + b];
            const float freq = static_cast<float>(b) * bin_hz;

            // Temporal median -> harmonic estimate (stable across frames)
            for (size_t t = 0; t < filled_; ++t) {
                t_buf[t] = spec_hist_[t * kBins + b];
            }
            std::nth_element(t_buf.begin(), t_buf.begin() + filled_ / 2, t_buf.begin() + filled_);
            const float harm = t_buf[filled_ / 2];

            // Frequency median -> percussive estimate (broadband vertical ridge)
            const size_t f_lo = (b >= 4) ? (b - 4) : 1;
            const size_t f_hi = std::min(bins - 1, b + 4);
            size_t f_cnt = 0;
            for (size_t fb = f_lo; fb <= f_hi; ++fb) {
                f_buf[f_cnt++] = spec_hist_[cur_row + fb];
            }
            std::nth_element(f_buf.begin(), f_buf.begin() + f_cnt / 2, f_buf.begin() + f_cnt);
            const float perc = f_buf[f_cnt / 2];

            // Soft Wiener masks (p = 2)
            const float h2 = harm * harm;
            const float p2 = perc * perc;
            const float denom = h2 + p2 + kEps;
            const float m_perc = p2 / denom;
            const float m_harm = h2 / denom;

            const float perc_val = cur * m_perc;
            const float harm_val = cur * m_harm;

            // Distribute into 4 musical stems
            drums_e += perc_val;

            if (freq < 180.0f) {
                // Sub-bass & bass guitar/808 live below 180 Hz
                bass_e += harm_val * 1.4f + perc_val * 0.35f;
            } else if (freq >= 250.0f && freq <= 4200.0f) {
                // Center-panned harmonic energy favors lead vocals; stereo side energy favors instruments
                const float mid_v = mag_mid[b];
                const float side_v = mag_side[b];
                const float center_ratio = std::clamp((mid_v - side_v * 0.75f) / (mid_v + side_v + kEps), 0.0f, 1.0f);
                vocals_e += harm_val * center_ratio;
                other_e += harm_val * (1.0f - center_ratio);
            } else {
                other_e += harm_val;
            }
        }

        // Smooth adaptive normalization so each stem stays musical across tracks
        auto norm_stem = [](float raw, float& avg) {
            const float target = std::max(raw, 0.002f);
            avg = avg * 0.992f + target * 0.008f;
            return std::clamp(raw / std::max(avg, 0.004f), 0.0f, 3.0f);
        };

        StemEstimate est;
        est.drums = norm_stem(drums_e, avg_drums_);
        est.bass = norm_stem(bass_e, avg_bass_);
        est.vocals = norm_stem(vocals_e, avg_vocals_);
        est.other = norm_stem(other_e, avg_other_);
        return est;
    }

private:
    std::vector<float> spec_hist_;
    size_t write_row_ = 0;
    size_t filled_ = 0;
    float avg_drums_ = 0.25f;
    float avg_bass_ = 0.25f;
    float avg_vocals_ = 0.20f;
    float avg_other_ = 0.20f;
};

float BandMean(const std::vector<float>& mag, float bin_hz, float f_lo, float f_hi) {
    const size_t max_bin = mag.size() - 1;
    const size_t b0 = std::clamp<size_t>(static_cast<size_t>(f_lo / bin_hz), 1, max_bin);
    const size_t b1 = std::clamp<size_t>(static_cast<size_t>(std::ceil(f_hi / bin_hz)), b0 + 1, max_bin + 1);
    float sum = 0.0f;
    for (size_t b = b0; b < b1; ++b) {
        sum += mag[b];
    }
    return sum / static_cast<float>(b1 - b0);
}

float BandFlux(const std::vector<float>& cur, const std::vector<float>& prev, float bin_hz, float f_lo, float f_hi) {
    const size_t max_bin = cur.size() - 1;
    const size_t b0 = std::clamp<size_t>(static_cast<size_t>(f_lo / bin_hz), 1, max_bin);
    const size_t b1 = std::clamp<size_t>(static_cast<size_t>(std::ceil(f_hi / bin_hz)), b0 + 1, max_bin + 1);
    float flux = 0.0f;
    for (size_t b = b0; b < b1; ++b) {
        // Log-compressed half-wave rectified spectral flux (robust across loudness levels)
        const float d = std::log1p(cur[b] * 24.0f) - std::log1p(prev[b] * 24.0f);
        if (d > 0.0f) flux += d;
    }
    return flux / static_cast<float>(b1 - b0);
}

float SmoothExp(float current, float target, float tau_sec, float dt) {
    const float alpha = 1.0f - std::exp(-dt / std::max(tau_sec, 0.001f));
    return current + (target - current) * alpha;
}

}  // namespace

BeatAnalyzer::BeatAnalyzer(uint32_t sample_rate)
    : sample_rate_(sample_rate),
      hist_l_(kBassFftSize, 0.0f),
      hist_r_(kBassFftSize, 0.0f),
      win_fast_l_(kFastFftSize, 0.0f),
      win_fast_r_(kFastFftSize, 0.0f),
      win_fast_mid_(kFastFftSize, 0.0f),
      win_fast_side_(kFastFftSize, 0.0f),
      win_bass_mono_(kBassFftSize, 0.0f),
      mag_fast_l_(fft_fast_.NumBins(), 0.0f),
      mag_fast_r_(fft_fast_.NumBins(), 0.0f),
      mag_fast_mid_(fft_fast_.NumBins(), 0.0f),
      mag_fast_side_(fft_fast_.NumBins(), 0.0f),
      mag_bass_(fft_bass_.NumBins(), 0.0f),
      prev_mag_fast_(fft_fast_.NumBins(), 0.0f),
      prev_mag_bass_(fft_bass_.NumBins(), 0.0f),
      stem_backend_(std::make_unique<CausalHpssStemBackend>()) {
    Reset();
}

void BeatAnalyzer::Reset() {
    frame_index_ = 0;
    std::fill(hist_l_.begin(), hist_l_.end(), 0.0f);
    std::fill(hist_r_.begin(), hist_r_.end(), 0.0f);
    hist_write_ = 0;
    std::fill(prev_mag_fast_.begin(), prev_mag_fast_.end(), 0.0f);
    std::fill(prev_mag_bass_.begin(), prev_mag_bass_.end(), 0.0f);
    band_avg_.fill(0.08f);
    legacy_long_avg_.fill(0.35f);
    legacy_att_.fill(1.0f);
    onset_hist_.fill(0.0f);
    dt_hist_.fill(1.0f / 60.0f);
    onset_write_ = 0;
    bpm_estimate_ = 120.0f;
    bpm_recalc_timer_ = 0.0f;
    beat_phase_ = 0.0f;
    beat_in_bar_ = 0;
    energy_short_ = 0.0f;
    energy_long_ = 0.15f;
    pre_drop_tension_ = 0.0f;
    drop_cooldown_ = 0.0f;
    bass_drought_sec_ = 0.0f;
    agc_rms_ = 0.15f;
    frame_ = AudioFrame{};
}

void BeatAnalyzer::SetStemBackend(std::unique_ptr<IStemBackend> backend) {
    if (backend) {
        stem_backend_ = std::move(backend);
    }
}

const char* BeatAnalyzer::StemBackendName() const {
    return stem_backend_ ? stem_backend_->Name() : "None";
}

const AudioFrame& BeatAnalyzer::Process(const float* in_l, const float* in_r, size_t num_frames,
                                        float dt_seconds, const ReactivityConfig& config) {
    const float dt = std::clamp(dt_seconds, 0.001f, 0.1f);
    ++frame_index_;

    // 1. Append incoming stereo audio to 4096-sample rolling history
    if (in_l && in_r && num_frames > 0) {
        for (size_t i = 0; i < num_frames; ++i) {
            hist_l_[hist_write_] = in_l[i];
            hist_r_[hist_write_] = in_r[i];
            hist_write_ = (hist_write_ + 1) % kBassFftSize;
        }
    }

    // 2. Extract contiguous fast (1024) & bass (4096) windows + loudness & stereo telemetry
    double sum_sq = 0.0;
    double sum_l2 = 0.0;
    double sum_r2 = 0.0;
    double sum_m2 = 0.0;
    double sum_s2 = 0.0;
    float peak = 0.0f;

    for (size_t i = 0; i < kBassFftSize; ++i) {
        const size_t idx = (hist_write_ + i) % kBassFftSize;
        const float l = hist_l_[idx];
        const float r = hist_r_[idx];
        win_bass_mono_[i] = 0.5f * (l + r);

        if (i >= kBassFftSize - kFastFftSize) {
            const size_t fi = i - (kBassFftSize - kFastFftSize);
            win_fast_l_[fi] = l;
            win_fast_r_[fi] = r;
            const float m = 0.5f * (l + r);
            const float s = 0.5f * (l - r);
            win_fast_mid_[fi] = m;
            win_fast_side_[fi] = s;

            sum_l2 += static_cast<double>(l * l);
            sum_r2 += static_cast<double>(r * r);
            sum_m2 += static_cast<double>(m * m);
            sum_s2 += static_cast<double>(s * s);
            sum_sq += 0.5 * static_cast<double>(l * l + r * r);
            peak = std::max(peak, std::max(std::fabs(l), std::fabs(r)));
        }
    }

    const float rms = std::sqrt(static_cast<float>(sum_sq / static_cast<double>(kFastFftSize)));
    frame_.rms = rms;
    const float raw_crest = (rms > 0.002f) ? (peak / rms) : 1.0f;
    frame_.crest_factor = SmoothExp(frame_.crest_factor, std::clamp(raw_crest, 1.0f, 8.0f), 0.5f, dt);

    // Stereo width & pan
    const float m_rms = std::sqrt(static_cast<float>(sum_m2 / static_cast<double>(kFastFftSize)));
    const float s_rms = std::sqrt(static_cast<float>(sum_s2 / static_cast<double>(kFastFftSize)));
    const float l_rms = std::sqrt(static_cast<float>(sum_l2 / static_cast<double>(kFastFftSize)));
    const float r_rms = std::sqrt(static_cast<float>(sum_r2 / static_cast<double>(kFastFftSize)));
    frame_.stereo_width = SmoothExp(frame_.stereo_width, s_rms / (m_rms + s_rms + 0.002f), 0.12f, dt);
    frame_.stereo_pan = SmoothExp(frame_.stereo_pan, (r_rms - l_rms) / (r_rms + l_rms + 0.002f), 0.08f, dt);

    // Slow AGC gain (normalizes quiet ambient without boosting floor noise)
    const float agc_target = std::max(rms, 0.015f);
    agc_rms_ = SmoothExp(agc_rms_, agc_target, (agc_target > agc_rms_) ? 1.2f : 3.5f, dt);
    const float agc_gain = (rms > 0.003f) ? std::clamp(0.22f / std::max(agc_rms_, 0.02f), 0.5f, 6.0f) : 0.0f;

    // Populate MilkDrop 2 compatible 576-sample stereo waveform
    for (size_t i = 0; i < AudioFrame::kWaveformSamples; ++i) {
        const size_t fi = kFastFftSize - AudioFrame::kWaveformSamples + i;
        frame_.wave_l[i] = std::clamp(win_fast_l_[fi] * std::min(agc_gain, 2.5f), -1.5f, 1.5f);
        frame_.wave_r[i] = std::clamp(win_fast_r_[fi] * std::min(agc_gain, 2.5f), -1.5f, 1.5f);
    }

    // 3. Dual-Resolution STFT
    fft_fast_.ComputeMagnitude(win_fast_l_.data(), mag_fast_l_.data());
    fft_fast_.ComputeMagnitude(win_fast_r_.data(), mag_fast_r_.data());
    fft_fast_.ComputeMagnitude(win_fast_mid_.data(), mag_fast_mid_.data());
    fft_fast_.ComputeMagnitude(win_fast_side_.data(), mag_fast_side_.data());
    fft_bass_.ComputeMagnitude(win_bass_mono_.data(), mag_bass_.data());

    // Populate 512-bin stereo spectrum (perceptually log-scaled for visuals)
    const size_t spec_n = std::min(AudioFrame::kSpectrumBins, mag_fast_l_.size() - 1);
    for (size_t i = 0; i < spec_n; ++i) {
        frame_.spec_l[i] = std::log1p(mag_fast_l_[i + 1] * agc_gain * 10.0f);
        frame_.spec_r[i] = std::log1p(mag_fast_r_[i + 1] * agc_gain * 10.0f);
    }

    // 4. Perceptual bands + spectral-flux onset detectors
    UpdateSpectralFluxAndOnsets(dt, config);

    // 5. Tier-1 Causal HPSS (or pluggable ONNX neural) 4-stem separation
    if (stem_backend_) {
        const StemEstimate raw_stems =
            stem_backend_->Update(mag_fast_mid_.data(), mag_fast_side_.data(), mag_fast_mid_.size(),
                                  static_cast<float>(sample_rate_));
        frame_.stems.drums = SmoothExp(frame_.stems.drums, raw_stems.drums * config.drums_gain, 0.035f, dt);
        frame_.stems.bass = SmoothExp(frame_.stems.bass, raw_stems.bass * config.bass_gain, 0.06f, dt);
        frame_.stems.vocals = SmoothExp(frame_.stems.vocals, raw_stems.vocals * config.vocals_gain, 0.08f, dt);
        frame_.stems.other = SmoothExp(frame_.stems.other, raw_stems.other * config.other_gain, 0.08f, dt);
    }

    // 6. BPM / Beat-Phase / Bar-Phase + Buildup/Drop Detection
    UpdateTempoAndDrops(dt);

    // 7. Retroactive Reactivity Mixer -> Supercharged Legacy bass/mid/treb for all .milk presets!
    // Dynamic expansion automatically boosts contrast more strongly on brickwalled tracks (low crest factor).
    float compression_boost = 1.0f;
    if (config.adaptive_genre_mode) {
        // Crest ~1.5-2.5 (brickwalled EDM/metal) -> up to +45% extra contrast; crest ~5+ (acoustic) -> gentle
        const float brickwall = std::clamp((4.2f - frame_.crest_factor) / 2.5f, 0.0f, 1.0f);
        compression_boost = 1.0f + brickwall * 0.45f * config.dynamic_expansion;
    }

    const float punch = config.punch * compression_boost;

    // Combine perceptual bands + stem weighting + sharp onset punch so legacy presets EXPLODE on kicks/drops!
    const float raw_bass = (frame_.sub_bass * 0.55f + frame_.kick_band * 0.45f) *
                           (0.65f + 0.35f * config.bass_gain) +
                           frame_.kick_env * 1.45f * punch * config.drums_gain +
                           frame_.is_drop * 1.20f * punch;

    const float raw_mid = (frame_.low_mid * 0.30f + frame_.vocal_mid * 0.50f + frame_.snare_pres * 0.20f) *
                          (0.60f + 0.40f * config.vocals_gain) +
                          frame_.snare_env * 1.15f * punch * config.drums_gain +
                          frame_.stems.vocals * 0.28f;

    const float raw_treb = (frame_.snare_pres * 0.40f + frame_.air_hihat * 0.60f) *
                           (0.65f + 0.35f * config.other_gain) +
                           frame_.hihat_env * 1.05f * punch * config.drums_gain +
                           frame_.snare_env * 0.45f * punch;

    const float raw_bands[3] = {raw_bass, raw_mid, raw_treb};
    float out_imm[3] = {1.0f, 1.0f, 1.0f};

    const bool silent = (rms < 0.0025f);
    for (int i = 0; i < 3; ++i) {
        if (silent) {
            out_imm[i] = 0.0f;
            legacy_att_[i] = SmoothExp(legacy_att_[i], 0.0f, 0.25f, dt);
        } else {
            legacy_long_avg_[i] = SmoothExp(legacy_long_avg_[i], std::max(raw_bands[i], 0.08f), 2.5f, dt);
            float rel = raw_bands[i] / std::max(legacy_long_avg_[i], 0.08f);

            // Nonlinear dynamic-range expander around 1.0: preserves quiet passages while amplifying beats!
            if (rel > 1.0f && config.dynamic_expansion > 0.01f) {
                rel = 1.0f + std::pow(rel - 1.0f, 1.0f + 0.35f * config.dynamic_expansion) *
                                 (1.0f + 0.45f * config.dynamic_expansion);
            }
            out_imm[i] = std::clamp(rel, 0.0f, 6.0f);

            const float tau = (out_imm[i] > legacy_att_[i]) ? 0.04f : 0.18f;
            legacy_att_[i] = SmoothExp(legacy_att_[i], out_imm[i], tau, dt);
        }
    }

    frame_.bass = out_imm[0];
    frame_.mid = out_imm[1];
    frame_.treb = out_imm[2];
    frame_.bass_att = legacy_att_[0];
    frame_.mid_att = legacy_att_[1];
    frame_.treb_att = legacy_att_[2];

    // Save spectra for next frame's flux calculation
    prev_mag_fast_ = mag_fast_mid_;
    prev_mag_bass_ = mag_bass_;

    return frame_;
}

void BeatAnalyzer::UpdateSpectralFluxAndOnsets(float dt, const ReactivityConfig& cfg) {
    const float fast_bin_hz = static_cast<float>(sample_rate_) / static_cast<float>(kFastFftSize);
    const float bass_bin_hz = static_cast<float>(sample_rate_) / static_cast<float>(kBassFftSize);

    // 6 perceptual bands: high-res 4096 FFT for sub/kick, fast 1024 FFT for mid/highs
    const float raw[6] = {
        BandMean(mag_bass_, bass_bin_hz, 20.0f, 80.0f),
        BandMean(mag_bass_, bass_bin_hz, 80.0f, 180.0f),
        BandMean(mag_fast_mid_, fast_bin_hz, 180.0f, 500.0f),
        BandMean(mag_fast_mid_, fast_bin_hz, 500.0f, 2500.0f),
        BandMean(mag_fast_mid_, fast_bin_hz, 2500.0f, 6000.0f),
        BandMean(mag_fast_mid_, fast_bin_hz, 6000.0f, 16000.0f),
    };

    float norm[6];
    for (int i = 0; i < 6; ++i) {
        band_avg_[i] = SmoothExp(band_avg_[i], std::max(raw[i], 0.004f), 2.0f, dt);
        norm[i] = (frame_.rms > 0.0025f) ? std::clamp(raw[i] / std::max(band_avg_[i], 0.004f), 0.0f, 5.0f) : 0.0f;
    }

    frame_.sub_bass = norm[0];
    frame_.kick_band = norm[1];
    frame_.low_mid = norm[2];
    frame_.vocal_mid = norm[3];
    frame_.snare_pres = norm[4];
    frame_.air_hihat = norm[5];

    // Half-wave rectified spectral flux per percussive range
    const float f_kick = BandFlux(mag_bass_, prev_mag_bass_, bass_bin_hz, 30.0f, 180.0f);
    const float f_snare = BandFlux(mag_fast_mid_, prev_mag_fast_, fast_bin_hz, 180.0f, 4500.0f);
    const float f_hat = BandFlux(mag_fast_mid_, prev_mag_fast_, fast_bin_hz, 5500.0f, 16000.0f);

    auto update_onset = [&](float flux, float& mean, float& var, float& cooldown, float& env,
                            float min_gap_sec, float decay_tau, float thresh_k) -> bool {
        mean = SmoothExp(mean, flux, 0.45f, dt);
        const float diff = flux - mean;
        var = SmoothExp(var, diff * diff, 0.65f, dt);
        const float stddev = std::sqrt(std::max(var, 1e-6f));

        cooldown = std::max(0.0f, cooldown - dt);
        env = SmoothExp(env, 0.0f, decay_tau, dt);

        const float thresh = mean + stddev * (thresh_k / std::max(cfg.sensitivity, 0.35f));
        if (frame_.rms > 0.004f && flux > thresh && flux > 0.015f && cooldown <= 0.0f) {
            const float strength = std::clamp((flux - mean) / (stddev * 2.2f + 0.02f), 0.35f, 1.5f);
            env = std::max(env, strength);
            cooldown = min_gap_sec;
            return true;
        }
        return false;
    };

    const bool kick_hit = update_onset(f_kick, flux_kick_avg_, flux_kick_var_, kick_cooldown_,
                                       frame_.kick_env, 0.16f, 0.13f, 1.35f);
    const bool snare_hit = update_onset(f_snare, flux_snare_avg_, flux_snare_var_, snare_cooldown_,
                                        frame_.snare_env, 0.13f, 0.10f, 1.50f);
    update_onset(f_hat, flux_hat_avg_, flux_hat_var_, hat_cooldown_,
                 frame_.hihat_env, 0.06f, 0.06f, 1.45f);

    frame_.beat_triggered = kick_hit || (snare_hit && frame_.snare_env > 0.85f);
    const float combined_onset = std::max({frame_.kick_env, frame_.snare_env * 0.85f, frame_.hihat_env * 0.55f});
    frame_.onset = combined_onset;

    // Record onset strength for autocorrelation BPM tracker
    onset_hist_[onset_write_] = f_kick * 1.4f + f_snare * 0.7f + (kick_hit ? 0.5f : 0.0f);
    dt_hist_[onset_write_] = dt;
    onset_write_ = (onset_write_ + 1) % kOnsetHistoryLen;
}

void BeatAnalyzer::UpdateTempoAndDrops(float dt) {
    // 1. Periodically estimate BPM via lag autocorrelation over onset history (70..180 BPM)
    bpm_recalc_timer_ += dt;
    if (bpm_recalc_timer_ >= 0.35f && frame_index_ > 40) {
        bpm_recalc_timer_ = 0.0f;

        float avg_dt = 0.0f;
        for (float d : dt_hist_) avg_dt += d;
        avg_dt /= static_cast<float>(kOnsetHistoryLen);
        const float fps = 1.0f / std::max(avg_dt, 0.005f);

        // Unroll circular onset buffer into linear order
        std::array<float, kOnsetHistoryLen> sig{};
        float mean = 0.0f;
        for (size_t i = 0; i < kOnsetHistoryLen; ++i) {
            sig[i] = onset_hist_[(onset_write_ + i) % kOnsetHistoryLen];
            mean += sig[i];
        }
        mean /= static_cast<float>(kOnsetHistoryLen);
        for (float& v : sig) v = std::max(0.0f, v - mean * 0.75f);

        const int lag_min = std::max(4, static_cast<int>(std::round(fps * 60.0f / 180.0f)));
        const int lag_max = std::min(static_cast<int>(kOnsetHistoryLen / 2),
                                     static_cast<int>(std::round(fps * 60.0f / 70.0f)));

        float best_score = 0.0f;
        float second_score = 0.0f;
        int best_lag = lag_min;

        for (int lag = lag_min; lag <= lag_max; ++lag) {
            float corr = 0.0f;
            float norm_e = 0.0f;
            for (size_t i = static_cast<size_t>(lag); i < kOnsetHistoryLen; ++i) {
                corr += sig[i] * sig[i - static_cast<size_t>(lag)];
                norm_e += sig[i] * sig[i];
            }
            // Prefer musical tempo prior centered around ~120 BPM to reduce octave errors
            const float cand_bpm = fps * 60.0f / static_cast<float>(lag);
            const float prior = 0.85f + 0.15f * std::exp(-0.5f * std::pow((cand_bpm - 122.0f) / 38.0f, 2.0f));
            const float score = (norm_e > 1e-4f) ? (corr / (norm_e + 1e-4f)) * prior : 0.0f;
            if (score > best_score) {
                second_score = best_score;
                best_score = score;
                best_lag = lag;
            }
        }

        if (best_score > 0.12f) {
            const float detected_bpm = std::clamp(fps * 60.0f / static_cast<float>(best_lag), 70.0f, 180.0f);
            bpm_estimate_ = bpm_estimate_ * 0.80f + detected_bpm * 0.20f;
            frame_.bpm_confidence = SmoothExp(frame_.bpm_confidence,
                                              std::clamp((best_score - second_score * 0.5f) * 2.5f, 0.0f, 1.0f),
                                              0.6f, 0.35f);
        } else {
            frame_.bpm_confidence = SmoothExp(frame_.bpm_confidence, 0.0f, 1.5f, 0.35f);
        }
    }

    frame_.bpm = bpm_estimate_;

    // 2. Advance beat & 4-beat bar phase oscillator with gentle PLL nudge toward real kick hits
    const float beats_per_sec = bpm_estimate_ / 60.0f;
    beat_phase_ += dt * beats_per_sec;

    if (frame_.kick_env > 0.75f && kick_cooldown_ > 0.13f) {
        // Gentle phase pull toward 0 (or 1) when a crisp kick lands
        const float err = (beat_phase_ > 0.5f) ? (1.0f - beat_phase_) : -beat_phase_;
        beat_phase_ += err * 0.18f;
    }

    while (beat_phase_ >= 1.0f) {
        beat_phase_ -= 1.0f;
        beat_in_bar_ = (beat_in_bar_ + 1) % 4;
    }
    if (beat_phase_ < 0.0f) beat_phase_ += 1.0f;

    frame_.beat_phase = beat_phase_;
    frame_.bar_phase = (static_cast<float>(beat_in_bar_) + beat_phase_) * 0.25f;
    frame_.beat_pulse = std::exp(-beat_phase_ * 6.5f);

    // 3. Buildup & Musical Drop Detection
    const float low_energy = frame_.sub_bass * 0.6f + frame_.kick_band * 0.4f;
    const float high_tension = frame_.snare_env * 0.6f + frame_.hihat_env * 0.4f + frame_.snare_pres * 0.25f;
    energy_short_ = SmoothExp(energy_short_, low_energy + high_tension * 0.4f, 0.35f, dt);
    energy_long_ = SmoothExp(energy_long_, std::max(energy_short_, 0.15f), 5.0f, dt);

    // Track bass drought / buildup tension (low sub-bass + rising snare/high activity)
    if (low_energy < 0.65f && frame_.rms > 0.01f) {
        bass_drought_sec_ = std::min(bass_drought_sec_ + dt, 8.0f);
        const float tension_drive = std::clamp(high_tension * 0.65f + bass_drought_sec_ * 0.18f, 0.0f, 1.0f);
        pre_drop_tension_ = SmoothExp(pre_drop_tension_, tension_drive, 0.8f, dt);
    } else {
        // Bass returned! Check if this is a true musical drop!
        if ((bass_drought_sec_ > 1.2f || pre_drop_tension_ > 0.52f) &&
            frame_.kick_env > 0.65f && low_energy > 1.35f && drop_cooldown_ <= 0.0f) {
            frame_.is_drop = 1.0f;
            drop_cooldown_ = 3.5f;
            beat_in_bar_ = 0;  // Snap bar phase to Beat 1 on the drop!
            beat_phase_ = 0.0f;
        }
        bass_drought_sec_ = std::max(0.0f, bass_drought_sec_ - dt * 2.5f);
        pre_drop_tension_ = SmoothExp(pre_drop_tension_, 0.0f, 0.35f, dt);
    }

    drop_cooldown_ = std::max(0.0f, drop_cooldown_ - dt);
    frame_.buildup = pre_drop_tension_;
    frame_.is_drop = SmoothExp(frame_.is_drop, 0.0f, 0.45f, dt);
}

}  // namespace md::audio
