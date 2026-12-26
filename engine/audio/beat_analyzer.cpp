#include "engine/audio/beat_analyzer.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace md::audio {

namespace {

constexpr float kEps = 1e-6f;
constexpr float kTwoPi = 6.28318530717958647692f;

// Causal Harmonic-Percussive Source Separation (HPSS) + Mid/Side vocal isolation backend.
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

        const size_t cur_row = ((write_row_ + kHistoryFrames - 1) % kHistoryFrames) * kBins;

        for (size_t b = 1; b < bins; ++b) {
            const float cur = spec_hist_[cur_row + b];
            const float freq = static_cast<float>(b) * bin_hz;

            for (size_t t = 0; t < filled_; ++t) t_buf[t] = spec_hist_[t * kBins + b];
            std::nth_element(t_buf.begin(), t_buf.begin() + filled_ / 2, t_buf.begin() + filled_);
            const float harm = t_buf[filled_ / 2];

            const size_t f_lo = (b >= 4) ? (b - 4) : 1;
            const size_t f_hi = std::min(bins - 1, b + 4);
            size_t f_cnt = 0;
            for (size_t fb = f_lo; fb <= f_hi; ++fb) f_buf[f_cnt++] = spec_hist_[cur_row + fb];
            std::nth_element(f_buf.begin(), f_buf.begin() + f_cnt / 2, f_buf.begin() + f_cnt);
            const float perc = f_buf[f_cnt / 2];

            const float h2 = harm * harm;
            const float p2 = perc * perc;
            const float denom = h2 + p2 + kEps;
            const float perc_val = cur * (p2 / denom);
            const float harm_val = cur * (h2 / denom);

            drums_e += perc_val;

            if (freq < 180.0f) {
                bass_e += harm_val * 1.4f + perc_val * 0.35f;
            } else if (freq >= 250.0f && freq <= 4200.0f) {
                const float mid_v = mag_mid[b];
                const float side_v = mag_side[b];
                const float center_ratio = std::clamp((mid_v - side_v * 0.75f) / (mid_v + side_v + kEps), 0.0f, 1.0f);
                vocals_e += harm_val * center_ratio;
                other_e += harm_val * (1.0f - center_ratio);
            } else {
                other_e += harm_val;
            }
        }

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
    for (size_t b = b0; b < b1; ++b) sum += mag[b];
    return sum / static_cast<float>(b1 - b0);
}

// SuperFlux (Böck & Widmer): 3-bin max filter on previous frame suppresses vibrato false positives!
float SuperFluxBand(const std::vector<float>& cur, const std::vector<float>& prev,
                    float bin_hz, float f_lo, float f_hi, float log_gamma = 120.0f) {
    const size_t max_bin = cur.size() - 1;
    const size_t b0 = std::clamp<size_t>(static_cast<size_t>(f_lo / bin_hz), 1, max_bin);
    const size_t b1 = std::clamp<size_t>(static_cast<size_t>(std::ceil(f_hi / bin_hz)), b0 + 1, max_bin + 1);
    float flux = 0.0f;
    for (size_t b = b0; b < b1; ++b) {
        const float p_lo = (b > 0) ? prev[b - 1] : prev[b];
        const float p_hi = (b < max_bin) ? prev[b + 1] : prev[b];
        const float prev_max = std::max({p_lo, prev[b], p_hi});
        const float d = std::log1p(cur[b] * log_gamma) - std::log1p(prev_max * log_gamma);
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
      odf_hop_samples_(std::max<size_t>(1, static_cast<size_t>(std::round(static_cast<float>(sample_rate) / kOdfRateHz)))),
      hist_l_(kBassFftSize, 0.0f),
      hist_r_(kBassFftSize, 0.0f),
      win_fast_l_(kFastFftSize, 0.0f),
      win_fast_r_(kFastFftSize, 0.0f),
      win_fast_mid_(kFastFftSize, 0.0f),
      win_fast_side_(kFastFftSize, 0.0f),
      win_bass_mono_(kBassFftSize, 0.0f),
      win_odf_mono_(kFastFftSize, 0.0f),
      mag_fast_l_(fft_fast_.NumBins(), 0.0f),
      mag_fast_r_(fft_fast_.NumBins(), 0.0f),
      mag_fast_mid_(fft_fast_.NumBins(), 0.0f),
      mag_fast_side_(fft_fast_.NumBins(), 0.0f),
      mag_bass_(fft_bass_.NumBins(), 0.0f),
      prev_mag_fast_(fft_fast_.NumBins(), 0.0f),
      prev_mag_bass_(fft_bass_.NumBins(), 0.0f),
      mag_odf_(fft_odf_.NumBins(), 0.0f),
      prev_mag_odf_(fft_odf_.NumBins(), 0.0f),
      stem_backend_(std::make_unique<CausalHpssStemBackend>()) {
    Reset();
}

void BeatAnalyzer::Reset() {
    frame_index_ = 0;
    odf_sample_accum_ = 0;
    std::fill(hist_l_.begin(), hist_l_.end(), 0.0f);
    std::fill(hist_r_.begin(), hist_r_.end(), 0.0f);
    hist_write_ = 0;
    std::fill(prev_mag_fast_.begin(), prev_mag_fast_.end(), 0.0f);
    std::fill(prev_mag_bass_.begin(), prev_mag_bass_.end(), 0.0f);
    std::fill(prev_mag_odf_.begin(), prev_mag_odf_.end(), 0.0f);

    odf_band_mean_.fill(0.02f);
    odf_band_scale_.fill(0.05f);
    odf_ring_.fill(0.0f);
    odf_low_ring_.fill(0.0f);
    odf_high_ring_.fill(0.0f);
    odf_rms_ring_.fill(0.0f);
    odf_write_ = 0;
    odf_filled_ = 0;
    odf_hops_since_eval_ = 0;
    latest_odf_val_ = 0.0f;
    odf_running_mean_ = 0.05f;
    odf_running_var_ = 0.002f;
    odf_agc_rms_ = 0.08f;
    groove_cooldown_ = 0.0f;

    tempo_belief_.fill(0.0f);
    tempo_initialized_ = false;
    bpm_estimate_ = 120.0f;
    raw_bpm_confidence_ = 0.0f;
    target_beat_phase_ = 0.0f;
    phase_coherence_ = 0.0f;
    phase_target_age_sec_ = 0.0f;
    have_phase_target_ = false;
    silence_sec_ = 0.0f;
    tempo_lock_stability_ = 0.0f;
    diag_ = TempoDiagnostics{};

    band_avg_.fill(0.08f);
    legacy_long_avg_.fill(0.35f);
    legacy_att_.fill(1.0f);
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
    if (backend) stem_backend_ = std::move(backend);
}

const char* BeatAnalyzer::StemBackendName() const {
    return stem_backend_ ? stem_backend_->Name() : "None";
}

// Runs strictly every 10.0 ms of audio (480 samples @ 48 kHz), completely independent of render FPS!
void BeatAnalyzer::StepOdfHop() {
    double sum_sq = 0.0;
    const size_t start = (hist_write_ + kBassFftSize - kFastFftSize) % kBassFftSize;
    for (size_t i = 0; i < kFastFftSize; ++i) {
        const size_t idx = (start + i) % kBassFftSize;
        const float m = 0.5f * (hist_l_[idx] + hist_r_[idx]);
        win_odf_mono_[i] = m;
        if (i >= kFastFftSize - odf_hop_samples_) {
            sum_sq += static_cast<double>(m * m);
        }
    }
    const float hop_rms = std::sqrt(static_cast<float>(sum_sq / static_cast<double>(odf_hop_samples_)));
    constexpr float kHopDt = 1.0f / kOdfRateHz;

    // Audio-clocked AGC normalizes quiet (-30 dBFS) loopback streams and loud brickwalled masters alike!
    if (hop_rms > 0.0005f) {
        odf_agc_rms_ = SmoothExp(odf_agc_rms_, hop_rms, (hop_rms > odf_agc_rms_) ? 0.6f : 2.5f, kHopDt);
    }
    const float agc = (hop_rms > 0.0005f) ? std::clamp(0.18f / std::max(odf_agc_rms_, 0.004f), 0.4f, 40.0f) : 0.0f;
    for (float& s : win_odf_mono_) s *= agc;

    fft_odf_.ComputeMagnitude(win_odf_mono_.data(), mag_odf_.data());

    const float bin_hz = static_cast<float>(sample_rate_) / static_cast<float>(kFastFftSize);
    // 5 perceptual sub-bands capturing kicks, snares, guitar strums, piano chords, vocals, and cymbals!
    static constexpr float kBandEdges[6] = {30.0f, 160.0f, 750.0f, 2800.0f, 6500.0f, 16000.0f};
    static constexpr float kBandWeights[5] = {1.35f, 1.15f, 1.05f, 0.90f, 0.65f};

    float odf_total = 0.0f;
    float odf_low = 0.0f;
    float odf_high = 0.0f;
    float active_weight_sum = 0.0f;

    if (hop_rms > 0.0005f) {
        for (int b = 0; b < 5; ++b) {
            const float raw = SuperFluxBand(mag_odf_, prev_mag_odf_, bin_hz,
                                            kBandEdges[b], kBandEdges[b + 1], 140.0f);
            // Local moving baseline removes sustained/steady noise, isolating pure rhythmic attacks!
            odf_band_mean_[b] = SmoothExp(odf_band_mean_[b], raw, 0.28f, kHopDt);
            const float excess = std::max(0.0f, raw - odf_band_mean_[b] * 0.85f);
            odf_band_scale_[b] = SmoothExp(odf_band_scale_[b], std::max(excess, 0.015f), 2.2f, kHopDt);

            // Only give full normalization weight to bands with real activity (prevents empty bass band noise)
            const float band_presence = std::clamp(odf_band_scale_[b] / 0.04f, 0.25f, 1.0f);
            const float norm_excess = std::clamp(excess / std::max(odf_band_scale_[b], 0.03f), 0.0f, 6.0f);
            const float w = kBandWeights[b] * band_presence;

            odf_total += norm_excess * w;
            active_weight_sum += w;
            if (b == 0) odf_low += norm_excess * 1.45f;        // Sub/kick backbone
            else if (b == 1) odf_low += norm_excess * 0.55f;   // Snare body & bass articulation
            else if (b == 3) odf_high += norm_excess * 1.0f;   // Snare crack / pick attack (2.8 - 6.5 kHz)
            else if (b == 4) odf_high += norm_excess * 0.85f;  // Hi-hat / ride / shaker (6.5 - 16 kHz)
        }
        if (active_weight_sum > 0.1f) {
            odf_total /= active_weight_sum;
        }
        silence_sec_ = 0.0f;
    } else {
        silence_sec_ = std::min(silence_sec_ + kHopDt, 10.0f);
        if (silence_sec_ > 2.5f) {
            // Reset tempo belief cleanly after sustained silence (e.g. switching songs)
            tempo_belief_.fill(0.0f);
            tempo_initialized_ = false;
            raw_bpm_confidence_ = 0.0f;
            tempo_lock_stability_ = 0.0f;
            have_phase_target_ = false;
        }
    }

    prev_mag_odf_ = mag_odf_;

    odf_ring_[odf_write_] = odf_total;
    odf_low_ring_[odf_write_] = odf_low;
    odf_high_ring_[odf_write_] = odf_high;
    odf_rms_ring_[odf_write_] = hop_rms;
    odf_write_ = (odf_write_ + 1) % kOdfHistoryLen;
    odf_filled_ = std::min(odf_filled_ + 1, kOdfHistoryLen);
    latest_odf_val_ = odf_total;

    ++odf_hops_since_eval_;
    // Evaluate Tempogram & global beat phase every 25 hops (= 0.25 s) once we have >= 2.2 s of audio
    if (odf_hops_since_eval_ >= 25 && odf_filled_ >= 220 && silence_sec_ < 0.8f) {
        odf_hops_since_eval_ = 0;
        UpdateTempogramAndPhase();
    }
}

void BeatAnalyzer::UpdateTempogramAndPhase() {
    const size_t N = std::min(odf_filled_, kOdfHistoryLen);
    if (N < 220) return;

    // 1. Unroll circular 100 Hz ODF buffers (full 5-band, sub/kick low-band, snare/hat high-band)
    std::array<float, kOdfHistoryLen> raw{};
    std::array<float, kOdfHistoryLen> low{};
    std::array<float, kOdfHistoryLen> high{};
    float active_rms_cnt = 0.0f;
    for (size_t i = 0; i < N; ++i) {
        const size_t idx = (odf_write_ + kOdfHistoryLen - N + i) % kOdfHistoryLen;
        raw[i] = odf_ring_[idx];
        low[i] = odf_low_ring_[idx];
        high[i] = odf_high_ring_[idx];
        if (odf_rms_ring_[idx] > 0.0006f) active_rms_cnt += 1.0f;
    }

    if (active_rms_cnt < 100.0f) {
        raw_bpm_confidence_ = 0.0f;
        return;
    }

    // Local mean subtraction (window = ±15 hops = ±150 ms) sharpens peaks & removes continuous reverb/pad floor
    auto prepare_odf = [&](const std::array<float, kOdfHistoryLen>& src,
                           std::array<float, kOdfHistoryLen>& out_pos,
                           std::array<float, kOdfHistoryLen>& out_zero_mean) -> float {
        float running = 0.0f;
        constexpr int kWin = 15;
        for (int i = 0; i < std::min<int>(kWin, static_cast<int>(N)); ++i) running += src[static_cast<size_t>(i)];
        double sum = 0.0;
        for (size_t i = 0; i < N; ++i) {
            if (i + kWin < N) running += src[i + kWin];
            if (i > static_cast<size_t>(kWin)) running -= src[i - kWin - 1];
            const size_t lo = (i > static_cast<size_t>(kWin)) ? (i - kWin) : 0;
            const size_t hi = std::min(N - 1, i + kWin);
            const float local_mean = running / static_cast<float>(hi - lo + 1);

            // Mild recency taper: oldest sample weight 0.65 -> newest 1.0 (tracks DJ tempo transitions cleanly!)
            const float recency = 0.65f + 0.35f * (static_cast<float>(i) / static_cast<float>(N - 1));
            const float v = std::max(0.0f, src[i] - local_mean * 0.90f) * recency;
            out_pos[i] = v;
            sum += static_cast<double>(v);
        }
        const float mean_v = static_cast<float>(sum / static_cast<double>(N));
        float energy = 0.0f;
        for (size_t i = 0; i < N; ++i) {
            const float z = out_pos[i] - mean_v;
            out_zero_mean[i] = z;
            energy += z * z;
        }
        return energy;
    };

    std::array<float, kOdfHistoryLen> sig{};
    std::array<float, kOdfHistoryLen> sig_zm{};
    std::array<float, kOdfHistoryLen> low_pos{};
    std::array<float, kOdfHistoryLen> low_zm{};
    std::array<float, kOdfHistoryLen> high_pos{};
    std::array<float, kOdfHistoryLen> high_zm{};

    const float energy_full = prepare_odf(raw, sig, sig_zm);
    const float energy_low = prepare_odf(low, low_pos, low_zm);
    const float energy_high = prepare_odf(high, high_pos, high_zm);

    if (energy_full < 0.04f) {
        raw_bpm_confidence_ = 0.0f;
        return;
    }

    // 2. Tri-Stream Zero-Mean Pearson Autocorrelation for lags 14 .. 410 (0.14 s .. 4.10 s @ 100 Hz).
    // Fusing full-band (acoustic/piano/jazz) + kick/bass (cuts through lead vocals & distorted guitars)
    // + snare/hi-hat (cuts through heavy bass/reverb walls)!
    constexpr int kMinLag = 14;
    const int kMaxLag = std::min<int>(410, static_cast<int>(N) - 40);
    std::array<float, 420> acf{};
    const bool use_low_stream = (energy_low > 0.12f);
    const bool use_high_stream = (energy_high > 0.12f);

    auto pearson_at = [&](const std::array<float, kOdfHistoryLen>& z, int lag, float overlap_w) -> float {
        float num = 0.0f, e0 = 0.0f, e1 = 0.0f;
        for (size_t i = static_cast<size_t>(lag); i < N; ++i) {
            const float a = z[i];
            const float b = z[i - static_cast<size_t>(lag)];
            num += a * b;
            e0 += a * a;
            e1 += b * b;
        }
        return std::max(0.0f, num / (std::sqrt(e0 * e1) + 1e-4f)) * overlap_w;
    };

    for (int lag = kMinLag; lag <= kMaxLag; ++lag) {
        const size_t len = N - static_cast<size_t>(lag);
        const float overlap_w = std::sqrt(static_cast<float>(len) / static_cast<float>(N));

        const float r_full = pearson_at(sig_zm, lag, overlap_w);
        const float r_low = use_low_stream ? pearson_at(low_zm, lag, overlap_w) : 0.0f;
        const float r_high = use_high_stream ? pearson_at(high_zm, lag, overlap_w) : 0.0f;

        const float best_r = std::max({r_full, r_low * 0.96f, r_high * 0.88f});
        const float mean_r = (r_full + r_low + r_high) / (1.0f + (use_low_stream ? 1.0f : 0.0f) + (use_high_stream ? 1.0f : 0.0f));
        acf[static_cast<size_t>(lag)] = 0.72f * best_r + 0.28f * mean_r;
    }

    // Scale-adaptive Gaussian-weighted MAX lookup: zero dilution of sharp peaks AND zero short-vs-long lag bias,
    // while cleanly capturing ±1.8% live human drummer micro-drift at 2*T and 4*T!
    auto acf_at = [&](float f_lag) -> float {
        const int center = static_cast<int>(std::round(f_lag));
        if (center < kMinLag || center > kMaxLag) return 0.0f;
        const float sigma = std::clamp(f_lag * 0.020f, 1.40f, 3.6f);
        const int radius = std::clamp(static_cast<int>(std::ceil(sigma * 1.5f)), 2, 5);
        const float inv_2s2 = 0.5f / (sigma * sigma);
        float best = 0.0f;
        for (int d = -radius; d <= radius; ++d) {
            const int idx = center + d;
            if (idx < kMinLag || idx > kMaxLag) continue;
            const float dist = static_cast<float>(idx) - f_lag;
            const float w = std::exp(-dist * dist * inv_2s2);
            best = std::max(best, acf[static_cast<size_t>(idx)] * w);
        }
        return best;
    };

    // 3. Harmonic-Folded Comb-Filter Tempogram across 60..190 BPM (0.5 BPM bins)
    std::array<float, kNumBpmBins> inst_score{};
    std::array<float, kNumBpmBins> raw_comb{};
    float max_inst = 0.0f;
    size_t inst_best_bin = 0;

    for (size_t bi = 0; bi < kNumBpmBins; ++bi) {
        const float bpm = kMinBpm + static_cast<float>(bi) * kBpmStep;
        const float T = (60.0f * kOdfRateHz) / bpm;  // Beat period in 100 Hz hops

        const float r1 = acf_at(T);
        const float r2 = acf_at(2.0f * T);
        const float r3 = acf_at(3.0f * T);
        const float r4 = acf_at(4.0f * T);
        const float r_half = (0.5f * T >= static_cast<float>(kMinLag)) ? acf_at(0.5f * T) : 0.0f;

        // Multi-harmonic comb: binary meter multiples (T, 2T, 4T, T/2) capture 4/4 straight kicks,
        // backbeats, syncopated funk/hip-hop, half-time trap/reggae, and 8th-note strums cleanly.
        // Only credit triple meter (3T) when it clearly dominates 4T (true 3/4 waltz, avoiding 4/3 funk aliases!).
        const float waltz_bonus = (r3 > r4 * 1.35f && r3 > r2 * 1.15f) ? (0.14f * r3) : 0.0f;
        float comb = 0.42f * r1 + 0.30f * r2 + 0.20f * r4 + 0.08f * r_half + waltz_bonus;
        raw_comb[bi] = comb;

        // Ellis perceptual tempo prior (log-normal centered around 116 BPM, sigma = 0.61 octaves)
        const float log_ratio = std::log2(bpm / 116.0f);
        const float prior = std::exp(-0.5f * (log_ratio * log_ratio) / (0.61f * 0.61f));

        // Mild penalty if fundamental r1 is weak while r2 dominates (prevents false 2x double-time on slow ballads!)
        if (r1 < r2 * 0.48f && bpm > 135.0f) {
            comb *= 0.72f;
        }
        // Penalize 4/3 polyrhythmic aliases whose 4-beat bar correlation (r4) is weak compared to 3-beat lag
        if (r4 < r1 * 0.45f && bpm > 130.0f) {
            comb *= 0.85f;
        }

        const float score = std::max(0.0f, comb * (0.44f + 0.56f * prior));
        inst_score[bi] = score;
        if (score > max_inst) {
            max_inst = score;
            inst_best_bin = bi;
        }
    }

    if (max_inst < 0.02f) {
        raw_bpm_confidence_ = 0.0f;
        tempo_lock_stability_ *= 0.85f;
        return;
    }

    // 4. Direct Beat-Occupancy Octave Disambiguation on Top Local Peaks!
    // Evaluates real pulse-train alignment for a period T and checks whether every beat is occupied
    // vs alternating empty beats (which exposes false double-time) or strong half-beat hits (false half-time).
    auto eval_pulse_fit = [&](float bpm, float& out_phase_hops, float& out_coherence, float& out_evenness) {
        const float T = (60.0f * kOdfRateHz) / bpm;
        const size_t recent_len = std::min<size_t>(N, 500);  // Last 5.0 seconds
        const size_t base = N - recent_len;
        const int steps = std::clamp(static_cast<int>(std::round(T)), 20, 120);

        float best_val = -1.0f;
        float mean_val = 0.0f;
        float best_phi = 0.0f;
        float best_even = 0.0f;
        float best_odd = 0.0f;

        for (int s = 0; s < steps; ++s) {
            const float phi = (static_cast<float>(s) / static_cast<float>(steps)) * T;
            float even_e = 0.0f;
            float odd_e = 0.0f;
            float w_total = 0.0f;
            int beat_k = 0;
            for (float pos = static_cast<float>(recent_len - 1) - phi; pos >= 0.0f; pos -= T, ++beat_k) {
                const int idx = static_cast<int>(std::round(pos));
                const float rec_w = 0.5f + 0.5f * (pos / static_cast<float>(recent_len));
                // Sample a narrow ±2 hop (±20 ms) window around each beat tick (tolerant to human swing!)
                float local_peak = 0.0f;
                for (int d = -2; d <= 2; ++d) {
                    const int k = idx + d;
                    if (k >= 0 && k < static_cast<int>(recent_len)) {
                        const float kw = (d == 0) ? 1.0f : (std::abs(d) == 1 ? 0.78f : 0.42f);
                        const float val = sig[base + static_cast<size_t>(k)] + 0.25f * low[base + static_cast<size_t>(k)];
                        local_peak = std::max(local_peak, val * kw);
                    }
                }
                if ((beat_k & 1) == 0) even_e += local_peak * rec_w;
                else odd_e += local_peak * rec_w;
                w_total += rec_w;
            }
            const float val = (even_e + odd_e) / std::max(w_total, 1e-4f);
            mean_val += val;
            if (val > best_val) {
                best_val = val;
                best_phi = phi;
                best_even = even_e;
                best_odd = odd_e;
            }
        }
        mean_val /= static_cast<float>(steps);
        out_phase_hops = best_phi;
        out_coherence = (best_val > 1e-4f) ? std::clamp((best_val - mean_val) / (best_val + mean_val * 0.35f), 0.0f, 1.0f) : 0.0f;
        const float hi = std::max(best_even, best_odd);
        const float lo = std::min(best_even, best_odd);
        out_evenness = (hi > 1e-4f) ? (lo / hi) : 0.0f;
    };

    // 5. Update Smooth Temporal Belief Distribution over [60..190 BPM]
    const float blend = tempo_initialized_ ? 0.22f : 1.0f;
    for (size_t bi = 0; bi < kNumBpmBins; ++bi) {
        const float norm_s = inst_score[bi] / max_inst;
        tempo_belief_[bi] = tempo_belief_[bi] * (1.0f - blend) + norm_s * blend;
    }
    tempo_initialized_ = true;

    // Pick peak bin in belief vector
    size_t best_bin = 0;
    float best_belief = -1.0f;
    for (size_t bi = 0; bi < kNumBpmBins; ++bi) {
        if (tempo_belief_[bi] > best_belief) {
            best_belief = tempo_belief_[bi];
            best_bin = bi;
        }
    }

    // Parabolic sub-bin interpolation for ~0.1 BPM precision!
    float refined_bin = static_cast<float>(best_bin);
    if (best_bin > 0 && best_bin + 1 < kNumBpmBins) {
        const float y0 = tempo_belief_[best_bin - 1];
        const float y1 = tempo_belief_[best_bin];
        const float y2 = tempo_belief_[best_bin + 1];
        const float denom = (y0 - 2.0f * y1 + y2);
        if (std::fabs(denom) > 1e-5f) {
            refined_bin += std::clamp(0.5f * (y0 - y2) / denom, -0.5f, 0.5f);
        }
    }
    float cand_bpm = std::clamp(kMinBpm + refined_bin * kBpmStep, kMinBpm, kMaxBpm);

    // Check 0.5x octave & 0.75x (4/3 dotted-8th / tresillo syncopation) metrical aliases!
    float best_phi = 0.0f, best_coh = 0.0f, best_even = 0.0f;
    eval_pulse_fit(cand_bpm, best_phi, best_coh, best_even);
    bool metrical_override = false;

    // (a) Half-tempo check: if alternating beats are nearly empty (evenness < 0.35), half-tempo is the true pulse (e.g. 78 BPM piano!)
    if (best_even < 0.35f && cand_bpm * 0.5f >= kMinBpm) {
        const float half_bpm = cand_bpm * 0.5f;
        const size_t hbin = static_cast<size_t>(std::round((half_bpm - kMinBpm) / kBpmStep));
        if (hbin < kNumBpmBins && tempo_belief_[hbin] > best_belief * 0.45f) {
            float h_phi = 0.0f, h_coh = 0.0f, h_even = 0.0f;
            eval_pulse_fit(half_bpm, h_phi, h_coh, h_even);
            if (h_coh >= best_coh * 0.85f) {
                cand_bpm = half_bpm;
                best_phi = h_phi;
                best_coh = h_coh;
                best_even = h_even;
                metrical_override = true;
            }
        }
    }

    // (b) 4/3 dotted-8th / tresillo syncopation disambiguation (e.g. 112 BPM funk showing 149.3, or 72.5 half-time trap showing 96.7):
    // True 4/4 tempo has a decisively stronger 4-beat bar repeat (acf(4*T)) than its 4/3 alias (where 4*T' = 3 beats)!
    if (cand_bpm * 0.75f >= kMinBpm) {
        const float sub34_bpm = cand_bpm * 0.75f;
        const float T_cand = (60.0f * kOdfRateHz) / cand_bpm;
        const float T_sub = (60.0f * kOdfRateHz) / sub34_bpm;
        const float bar_cand = acf_at(4.0f * T_cand);
        const float bar_sub = acf_at(4.0f * T_sub);
        const int sbin_center = static_cast<int>(std::round((sub34_bpm - kMinBpm) / kBpmStep));
        float sub_belief = 0.0f;
        for (int d = -2; d <= 2; ++d) {
            const int k = sbin_center + d;
            if (k >= 0 && k < static_cast<int>(kNumBpmBins)) sub_belief = std::max(sub_belief, tempo_belief_[k]);
        }
        if (sub_belief > best_belief * 0.30f &&
            bar_sub > bar_cand * 1.30f &&
            bar_sub > 0.14f) {
            cand_bpm = sub34_bpm;
            eval_pulse_fit(cand_bpm, best_phi, best_coh, best_even);
            metrical_override = true;
        }
    }

    // Hysteresis against wild jumps during short fills, while allowing metrical alias corrections & DJ tempo transitions
    const float rel_diff = std::fabs(cand_bpm - bpm_estimate_) / std::max(bpm_estimate_, 60.0f);
    if (odf_filled_ < 360 || rel_diff < 0.08f) {
        bpm_estimate_ = bpm_estimate_ * 0.72f + cand_bpm * 0.28f;
    } else if (metrical_override) {
        bpm_estimate_ = cand_bpm;
    } else {
        // Check if current tempo's belief has dropped well below the new candidate
        const size_t cur_bin = static_cast<size_t>(std::clamp(std::round((bpm_estimate_ - kMinBpm) / kBpmStep),
                                                              0.0f, static_cast<float>(kNumBpmBins - 1)));
        float cur_local = 0.0f;
        for (int d = -4; d <= 4; ++d) {
            const int k = static_cast<int>(cur_bin) + d;
            if (k >= 0 && k < static_cast<int>(kNumBpmBins)) cur_local = std::max(cur_local, tempo_belief_[k]);
        }
        if (best_belief > cur_local * 1.18f) {
            bpm_estimate_ = cand_bpm;
        }
    }

    // 6. True Real-World Calibrated Confidence:
    // Combines (a) Zero-mean Pearson tempogram Z-score (robust SNR in MAD units above off-harmonic background),
    //          (b) Peak excess above background median (rejects flat swells/drones!),
    //          (c) Pulse-train phase coherence, and
    //          (d) Temporal lock stability (only credited when instantaneous peak has real SNR!).
    std::array<float, kNumBpmBins> bg{};
    size_t bg_cnt = 0;
    for (size_t bi = 0; bi < kNumBpmBins; ++bi) {
        const float b = kMinBpm + static_cast<float>(bi) * kBpmStep;
        const bool near_peak = (std::fabs(b - cand_bpm) < 7.0f) ||
                               (std::fabs(b - cand_bpm * 0.5f) < 5.0f) ||
                               (std::fabs(b - cand_bpm * 2.0f) < 10.0f) ||
                               (std::fabs(b - cand_bpm * 1.5f) < 6.0f);
        if (!near_peak) bg[bg_cnt++] = raw_comb[bi];
    }
    float bg_median = 0.0f;
    float bg_mad = 0.01f;
    if (bg_cnt > 4) {
        std::nth_element(bg.begin(), bg.begin() + bg_cnt / 2, bg.begin() + bg_cnt);
        bg_median = bg[bg_cnt / 2];
        std::array<float, kNumBpmBins> dev{};
        for (size_t i = 0; i < bg_cnt; ++i) dev[i] = std::fabs(bg[i] - bg_median);
        std::nth_element(dev.begin(), dev.begin() + bg_cnt / 2, dev.begin() + bg_cnt);
        bg_mad = std::max(dev[bg_cnt / 2] * 1.4826f, 0.008f);
    }

    // Look up peak raw_comb at cand_bpm (±1 bin max)
    const int cbin = std::clamp(static_cast<int>(std::round((cand_bpm - kMinBpm) / kBpmStep)),
                                0, static_cast<int>(kNumBpmBins) - 1);
    float peak_comb = raw_comb[static_cast<size_t>(cbin)];
    if (cbin > 0) peak_comb = std::max(peak_comb, raw_comb[static_cast<size_t>(cbin - 1)]);
    if (cbin + 1 < static_cast<int>(kNumBpmBins)) peak_comb = std::max(peak_comb, raw_comb[static_cast<size_t>(cbin + 1)]);

    // Peak EXCESS above background median + robust Z-score cleanly separate true beats from swells/drones!
    const float peak_excess = std::max(0.0f, peak_comb - bg_median);
    const float z_score = peak_excess / bg_mad;

    const float inst_bpm = kMinBpm + static_cast<float>(inst_best_bin) * kBpmStep;
    auto bpm_agrees = [](float a, float b) {
        const float r = a / std::max(b, 30.0f);
        return (std::fabs(r - 1.0f) < 0.055f) || (std::fabs(r - 0.5f) < 0.035f) || (std::fabs(r - 2.0f) < 0.10f);
    };
    const bool inst_locked = bpm_agrees(inst_bpm, bpm_estimate_) && (z_score > 4.2f) && (peak_excess > 0.07f);
    tempo_lock_stability_ = tempo_lock_stability_ * 0.86f + (inst_locked ? 0.14f : 0.0f);

    const float snr_score = std::clamp((z_score - 2.8f) / 5.5f, 0.0f, 1.0f);
    const float excess_score = std::clamp((peak_excess - 0.035f) / 0.145f, 0.0f, 1.0f);
    const float phase_score = std::clamp((best_coh - 0.15f) / 0.33f, 0.0f, 1.0f);

    // Multiplicative gates reject flat ambient swells (low Z-score) & beatless noise (low phase coherence / low excess)
    const float snr_gate = std::clamp((z_score - 2.3f) / 3.1f, 0.0f, 1.0f);
    const float excess_gate = std::clamp((peak_excess - 0.030f) / 0.052f, 0.0f, 1.0f);
    const float coh_gate = std::clamp((best_coh - 0.18f) / 0.20f, 0.0f, 1.0f);
    const float gate = snr_gate * excess_gate * (0.35f + 0.65f * coh_gate);

    raw_bpm_confidence_ = std::clamp(
        (0.38f * snr_score + 0.24f * excess_score + 0.20f * phase_score + 0.18f * tempo_lock_stability_) * gate,
        0.0f, 1.0f);

    diag_.max_inst = peak_comb;
    diag_.bg_median = bg_median;
    diag_.bg_mad = bg_mad;
    diag_.z_score = z_score;
    diag_.phase_coh = best_coh;
    diag_.lock_stability = tempo_lock_stability_;

    // 7. Convert optimal phase lag `best_phi` (hops since last beat) into [0..1) phase target
    const float T_final = (60.0f * kOdfRateHz) / bpm_estimate_;
    target_beat_phase_ = std::fmod(best_phi / T_final, 1.0f);
    if (target_beat_phase_ < 0.0f) target_beat_phase_ += 1.0f;
    phase_coherence_ = best_coh;
    phase_target_age_sec_ = 0.0f;
    have_phase_target_ = true;
}

const AudioFrame& BeatAnalyzer::Process(const float* in_l, const float* in_r, size_t num_frames,
                                        float dt_seconds, const ReactivityConfig& config) {
    const float dt = std::clamp(dt_seconds, 0.001f, 0.1f);
    ++frame_index_;

    // 1. Append incoming stereo audio to rolling 4096-sample buffer & clock exact 100 Hz ODF hops!
    if (in_l && in_r && num_frames > 0) {
        for (size_t i = 0; i < num_frames; ++i) {
            hist_l_[hist_write_] = in_l[i];
            hist_r_[hist_write_] = in_r[i];
            hist_write_ = (hist_write_ + 1) % kBassFftSize;

            ++odf_sample_accum_;
            if (odf_sample_accum_ >= odf_hop_samples_) {
                odf_sample_accum_ -= odf_hop_samples_;
                StepOdfHop();
            }
        }
    }

    // 2. Extract contiguous fast (1024) & bass (4096) windows + loudness & stereo telemetry
    double sum_sq = 0.0, sum_l2 = 0.0, sum_r2 = 0.0, sum_m2 = 0.0, sum_s2 = 0.0;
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

    const float m_rms = std::sqrt(static_cast<float>(sum_m2 / static_cast<double>(kFastFftSize)));
    const float s_rms = std::sqrt(static_cast<float>(sum_s2 / static_cast<double>(kFastFftSize)));
    const float l_rms = std::sqrt(static_cast<float>(sum_l2 / static_cast<double>(kFastFftSize)));
    const float r_rms = std::sqrt(static_cast<float>(sum_r2 / static_cast<double>(kFastFftSize)));
    frame_.stereo_width = SmoothExp(frame_.stereo_width, s_rms / (m_rms + s_rms + 0.002f), 0.12f, dt);
    frame_.stereo_pan = SmoothExp(frame_.stereo_pan, (r_rms - l_rms) / (r_rms + l_rms + 0.002f), 0.08f, dt);

    const float agc_target = std::max(rms, 0.004f);
    agc_rms_ = SmoothExp(agc_rms_, agc_target, (agc_target > agc_rms_) ? 0.6f : 2.5f, dt);
    const float agc_gain = (rms > 0.0005f) ? std::clamp(0.22f / std::max(agc_rms_, 0.004f), 0.5f, 40.0f) : 0.0f;

    for (size_t i = 0; i < AudioFrame::kWaveformSamples; ++i) {
        const size_t fi = kFastFftSize - AudioFrame::kWaveformSamples + i;
        frame_.wave_l[i] = std::clamp(win_fast_l_[fi] * std::min(agc_gain, 3.0f), -1.5f, 1.5f);
        frame_.wave_r[i] = std::clamp(win_fast_r_[fi] * std::min(agc_gain, 3.0f), -1.5f, 1.5f);
    }

    // 3. Dual-Resolution STFT
    fft_fast_.ComputeMagnitude(win_fast_l_.data(), mag_fast_l_.data());
    fft_fast_.ComputeMagnitude(win_fast_r_.data(), mag_fast_r_.data());
    fft_fast_.ComputeMagnitude(win_fast_mid_.data(), mag_fast_mid_.data());
    fft_fast_.ComputeMagnitude(win_fast_side_.data(), mag_fast_side_.data());
    fft_bass_.ComputeMagnitude(win_bass_mono_.data(), mag_bass_.data());

    const size_t spec_n = std::min(AudioFrame::kSpectrumBins, mag_fast_l_.size() - 1);
    for (size_t i = 0; i < spec_n; ++i) {
        frame_.spec_l[i] = std::log1p(mag_fast_l_[i + 1] * agc_gain * 10.0f);
        frame_.spec_r[i] = std::log1p(mag_fast_r_[i + 1] * agc_gain * 10.0f);
    }

    // 4. Perceptual bands + fast-path spectral-flux & broadband groove onsets
    UpdateSpectralFluxAndOnsets(dt, agc_gain, (in_l && in_r && num_frames > 0), config);

    // 5. Tier-1 Causal HPSS 4-stem separation
    if (stem_backend_) {
        const StemEstimate raw_stems =
            stem_backend_->Update(mag_fast_mid_.data(), mag_fast_side_.data(), mag_fast_mid_.size(),
                                  static_cast<float>(sample_rate_));
        frame_.stems.drums = SmoothExp(frame_.stems.drums, raw_stems.drums * config.drums_gain, 0.035f, dt);
        frame_.stems.bass = SmoothExp(frame_.stems.bass, raw_stems.bass * config.bass_gain, 0.06f, dt);
        frame_.stems.vocals = SmoothExp(frame_.stems.vocals, raw_stems.vocals * config.vocals_gain, 0.08f, dt);
        frame_.stems.other = SmoothExp(frame_.stems.other, raw_stems.other * config.other_gain, 0.08f, dt);
    }

    // 6. Phase-locked oscillator + buildup/drop detector
    UpdatePhaseOscillatorAndDrops(dt);

    // 7. Retroactive Reactivity Mixer -> Supercharged Legacy bass/mid/treb for all .milk presets!
    float compression_boost = 1.0f;
    if (config.adaptive_genre_mode) {
        const float brickwall = std::clamp((4.2f - frame_.crest_factor) / 2.5f, 0.0f, 1.0f);
        compression_boost = 1.0f + brickwall * 0.45f * config.dynamic_expansion;
    }

    const float punch = config.punch * compression_boost;
    // Phase-locked subtle musical groove assist (makes acoustic/syncopated/soft tracks pulse cleanly on the beat!)
    const float locked_pulse = frame_.beat_pulse * frame_.bpm_confidence * 0.40f;

    const float raw_bass = (frame_.sub_bass * 0.55f + frame_.kick_band * 0.45f) *
                           (0.65f + 0.35f * config.bass_gain) +
                           (frame_.kick_env * 1.40f + frame_.groove_env * 0.55f + locked_pulse) * punch * config.drums_gain +
                           frame_.is_drop * 1.25f * punch;

    const float raw_mid = (frame_.low_mid * 0.30f + frame_.vocal_mid * 0.50f + frame_.snare_pres * 0.20f) *
                          (0.60f + 0.40f * config.vocals_gain) +
                          (frame_.snare_env * 1.05f + frame_.groove_env * 0.50f) * punch * config.drums_gain +
                          frame_.stems.vocals * 0.28f;

    const float raw_treb = (frame_.snare_pres * 0.40f + frame_.air_hihat * 0.60f) *
                           (0.65f + 0.35f * config.other_gain) +
                           (frame_.hihat_env * 1.05f + frame_.snare_env * 0.45f) * punch * config.drums_gain;

    const float raw_bands[3] = {raw_bass, raw_mid, raw_treb};
    float out_imm[3] = {1.0f, 1.0f, 1.0f};

    const bool silent = (rms < 0.0005f);
    for (int i = 0; i < 3; ++i) {
        if (silent) {
            out_imm[i] = 0.0f;
            legacy_att_[i] = SmoothExp(legacy_att_[i], 0.0f, 0.25f, dt);
        } else {
            legacy_long_avg_[i] = SmoothExp(legacy_long_avg_[i], std::max(raw_bands[i], 0.08f), 2.5f, dt);
            float rel = raw_bands[i] / std::max(legacy_long_avg_[i], 0.08f);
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

    prev_mag_fast_ = mag_fast_mid_;
    prev_mag_bass_ = mag_bass_;
    return frame_;
}

void BeatAnalyzer::UpdateSpectralFluxAndOnsets(float dt, float agc_gain, bool has_new_audio, const ReactivityConfig& cfg) {
    const float fast_bin_hz = static_cast<float>(sample_rate_) / static_cast<float>(kFastFftSize);
    const float bass_bin_hz = static_cast<float>(sample_rate_) / static_cast<float>(kBassFftSize);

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
        const float scaled = raw[i] * agc_gain;
        band_avg_[i] = SmoothExp(band_avg_[i], std::max(scaled, 0.004f), 2.0f, dt);
        norm[i] = (frame_.rms > 0.0005f) ? std::clamp(scaled / std::max(band_avg_[i], 0.004f), 0.0f, 5.0f) : 0.0f;
    }

    frame_.sub_bass = norm[0];
    frame_.kick_band = norm[1];
    frame_.low_mid = norm[2];
    frame_.vocal_mid = norm[3];
    frame_.snare_pres = norm[4];
    frame_.air_hihat = norm[5];

    if (!has_new_audio) {
        // High-refresh display frame between WASAPI packets: decay envelopes smoothly without diluting flux baselines
        kick_cooldown_ = std::max(0.0f, kick_cooldown_ - dt);
        snare_cooldown_ = std::max(0.0f, snare_cooldown_ - dt);
        hat_cooldown_ = std::max(0.0f, hat_cooldown_ - dt);
        groove_cooldown_ = std::max(0.0f, groove_cooldown_ - dt);
        frame_.kick_env = SmoothExp(frame_.kick_env, 0.0f, 0.13f, dt);
        frame_.snare_env = SmoothExp(frame_.snare_env, 0.0f, 0.10f, dt);
        frame_.hihat_env = SmoothExp(frame_.hihat_env, 0.0f, 0.06f, dt);
        frame_.groove_env = SmoothExp(frame_.groove_env, 0.0f, 0.12f, dt);
        frame_.beat_triggered = false;
        frame_.onset = std::max({frame_.kick_env, frame_.snare_env * 0.85f, frame_.groove_env * 0.90f, frame_.hihat_env * 0.55f});
        return;
    }

    // SuperFlux per percussive band (AGC-normalized & vibrato-immune!)
    const float flux_gamma = 40.0f * std::max(agc_gain, 0.5f);
    const float f_kick = SuperFluxBand(mag_bass_, prev_mag_bass_, bass_bin_hz, 30.0f, 180.0f, flux_gamma);
    const float f_snare = SuperFluxBand(mag_fast_mid_, prev_mag_fast_, fast_bin_hz, 180.0f, 4500.0f, flux_gamma);
    const float f_hat = SuperFluxBand(mag_fast_mid_, prev_mag_fast_, fast_bin_hz, 5500.0f, 16000.0f, flux_gamma);

    auto update_onset = [&](float flux, float& mean, float& var, float& cooldown, float& env,
                            float min_gap_sec, float decay_tau, float thresh_k, float min_floor) -> bool {
        mean = SmoothExp(mean, flux, 0.45f, dt);
        const float diff = flux - mean;
        var = SmoothExp(var, diff * diff, 0.65f, dt);
        const float stddev = std::sqrt(std::max(var, 1e-6f));

        cooldown = std::max(0.0f, cooldown - dt);
        env = SmoothExp(env, 0.0f, decay_tau, dt);

        const float thresh = mean + stddev * (thresh_k / std::max(cfg.sensitivity, 0.35f));
        if (frame_.rms > 0.0006f && flux > thresh && flux > min_floor && cooldown <= 0.0f) {
            const float strength = std::clamp((flux - mean) / (stddev * 2.1f + 0.02f), 0.35f, 1.5f);
            env = std::max(env, strength);
            cooldown = min_gap_sec;
            return true;
        }
        return false;
    };

    const bool kick_hit = update_onset(f_kick, flux_kick_avg_, flux_kick_var_, kick_cooldown_,
                                       frame_.kick_env, 0.16f, 0.13f, 1.30f, 0.012f);
    const bool snare_hit = update_onset(f_snare, flux_snare_avg_, flux_snare_var_, snare_cooldown_,
                                        frame_.snare_env, 0.13f, 0.10f, 1.45f, 0.012f);
    update_onset(f_hat, flux_hat_avg_, flux_hat_var_, hat_cooldown_,
                 frame_.hihat_env, 0.06f, 0.06f, 1.40f, 0.010f);

    // Broadband 5-band musical groove onset (catches acoustic guitar, piano, vocals, syncopated bass!)
    const bool groove_hit = update_onset(latest_odf_val_, odf_running_mean_, odf_running_var_, groove_cooldown_,
                                         frame_.groove_env, 0.15f, 0.12f, 1.25f, 0.18f);

    frame_.beat_triggered = kick_hit || (snare_hit && frame_.snare_env > 0.80f) || (groove_hit && frame_.groove_env > 0.85f);
    frame_.onset = std::max({frame_.kick_env, frame_.snare_env * 0.85f, frame_.groove_env * 0.90f, frame_.hihat_env * 0.55f});
}

void BeatAnalyzer::UpdatePhaseOscillatorAndDrops(float dt) {
    frame_.bpm = bpm_estimate_;
    frame_.bpm_confidence = SmoothExp(frame_.bpm_confidence, raw_bpm_confidence_, 0.50f, dt);

    const float beats_per_sec = bpm_estimate_ / 60.0f;
    beat_phase_ += dt * beats_per_sec;

    // 1. Continuous PLL nudge toward global phase-correlation estimate (locks cleanly even on syncopated tracks!)
    if (have_phase_target_ && frame_.bpm_confidence > 0.25f) {
        phase_target_age_sec_ += dt;
        const float expected_phase = std::fmod(target_beat_phase_ + phase_target_age_sec_ * beats_per_sec, 1.0f);
        float err = expected_phase - std::fmod(beat_phase_, 1.0f);
        if (err > 0.5f) err -= 1.0f;
        if (err < -0.5f) err += 1.0f;
        beat_phase_ += err * std::clamp(dt * (2.5f + 3.5f * phase_coherence_), 0.0f, 0.35f);
    }

    // 2. Micro-nudge toward real zero-lag kick/groove hits when close to beat boundary
    if ((frame_.kick_env > 0.70f && kick_cooldown_ > 0.13f) ||
        (frame_.groove_env > 0.85f && groove_cooldown_ > 0.12f)) {
        const float cur_p = std::fmod(beat_phase_, 1.0f);
        const float err = (cur_p > 0.5f) ? (1.0f - cur_p) : -cur_p;
        if (std::fabs(err) < 0.22f) {
            beat_phase_ += err * 0.16f;
        }
    }

    while (beat_phase_ >= 1.0f) {
        beat_phase_ -= 1.0f;
        beat_in_bar_ = (beat_in_bar_ + 1) % 4;
    }
    while (beat_phase_ < 0.0f) beat_phase_ += 1.0f;

    frame_.beat_phase = beat_phase_;
    frame_.bar_phase = (static_cast<float>(beat_in_bar_) + beat_phase_) * 0.25f;
    frame_.beat_pulse = std::exp(-beat_phase_ * 6.5f);

    // 3. Buildup & Musical Drop Detection
    const float low_energy = frame_.sub_bass * 0.6f + frame_.kick_band * 0.4f;
    const float high_tension = frame_.snare_env * 0.6f + frame_.hihat_env * 0.4f + frame_.snare_pres * 0.25f;
    energy_short_ = SmoothExp(energy_short_, low_energy + high_tension * 0.4f, 0.35f, dt);
    energy_long_ = SmoothExp(energy_long_, std::max(energy_short_, 0.15f), 5.0f, dt);

    if (low_energy < 0.65f && frame_.rms > 0.008f) {
        bass_drought_sec_ = std::min(bass_drought_sec_ + dt, 8.0f);
        const float tension_drive = std::clamp(high_tension * 0.65f + bass_drought_sec_ * 0.18f, 0.0f, 1.0f);
        pre_drop_tension_ = SmoothExp(pre_drop_tension_, tension_drive, 0.8f, dt);
    } else {
        if ((bass_drought_sec_ > 1.2f || pre_drop_tension_ > 0.52f) &&
            (frame_.kick_env > 0.60f || frame_.groove_env > 0.70f) &&
            low_energy > 1.30f && drop_cooldown_ <= 0.0f) {
            frame_.is_drop = 1.0f;
            drop_cooldown_ = 3.5f;
            beat_in_bar_ = 0;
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
