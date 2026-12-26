#include "engine/audio/fft.h"

#include <cmath>

namespace md::audio {

namespace {
constexpr float kTwoPi = 6.28318530717958647692f;
}  // namespace

RealFFT::RealFFT(size_t fft_size) {
    Resize(fft_size);
}

void RealFFT::Resize(size_t fft_size) {
    size_t n = 16;
    while (n < fft_size) n <<= 1;
    n_ = n;

    bit_rev_.resize(n_);
    window_.resize(n_);
    real_.assign(n_, 0.0f);
    imag_.assign(n_, 0.0f);

    // Precompute bit-reversal indices
    unsigned int bits = 0;
    for (size_t tmp = n_; tmp > 1; tmp >>= 1) ++bits;

    for (size_t i = 0; i < n_; ++i) {
        size_t x = i;
        size_t r = 0;
        for (unsigned int b = 0; b < bits; ++b) {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        bit_rev_[i] = r;
    }

    // Periodic Hann window (coherent gain = 0.5)
    for (size_t i = 0; i < n_; ++i) {
        window_[i] = 0.5f * (1.0f - std::cos(kTwoPi * static_cast<float>(i) / static_cast<float>(n_)));
    }

    // Precompute stage twiddle factors
    twiddle_cos_.resize(n_ / 2);
    twiddle_sin_.resize(n_ / 2);
    for (size_t i = 0; i < n_ / 2; ++i) {
        const float angle = -kTwoPi * static_cast<float>(i) / static_cast<float>(n_);
        twiddle_cos_[i] = std::cos(angle);
        twiddle_sin_[i] = std::sin(angle);
    }
}

void RealFFT::ComputeMagnitude(const float* time_samples, float* out_magnitudes) {
    if (!time_samples || !out_magnitudes || n_ == 0) return;

    for (size_t i = 0; i < n_; ++i) {
        const size_t rev = bit_rev_[i];
        real_[rev] = time_samples[i] * window_[i];
        imag_[rev] = 0.0f;
    }

    for (size_t len = 2; len <= n_; len <<= 1) {
        const size_t half = len >> 1;
        const size_t step = n_ / len;
        for (size_t base = 0; base < n_; base += len) {
            for (size_t k = 0; k < half; ++k) {
                const size_t tw_idx = k * step;
                const float wr = twiddle_cos_[tw_idx];
                const float wi = twiddle_sin_[tw_idx];

                const size_t i0 = base + k;
                const size_t i1 = i0 + half;

                const float tr = wr * real_[i1] - wi * imag_[i1];
                const float ti = wr * imag_[i1] + wi * real_[i1];

                real_[i1] = real_[i0] - tr;
                imag_[i1] = imag_[i0] - ti;
                real_[i0] += tr;
                imag_[i0] += ti;
            }
        }
    }

    // Scale by 4/N (2/N for single-sided spectrum * 2 for Hann window coherent gain)
    const float scale = 4.0f / static_cast<float>(n_);
    const size_t bins = n_ / 2 + 1;
    out_magnitudes[0] = std::fabs(real_[0]) * (scale * 0.5f);
    for (size_t k = 1; k < bins - 1; ++k) {
        out_magnitudes[k] = std::sqrt(real_[k] * real_[k] + imag_[k] * imag_[k]) * scale;
    }
    out_magnitudes[bins - 1] = std::fabs(real_[bins - 1]) * (scale * 0.5f);
}

}  // namespace md::audio
