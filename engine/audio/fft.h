#pragma once

#include <cstddef>
#include <vector>

namespace md::audio {

// Clean, zero-dependency radix-2 Cooley-Tukey real-to-magnitude FFT with Hann windowing.
class RealFFT {
public:
    explicit RealFFT(size_t fft_size = 1024);

    void Resize(size_t fft_size);
    size_t Size() const { return n_; }
    size_t NumBins() const { return n_ / 2 + 1; }

    // Computes single-sided magnitude spectrum (length NumBins()) from `n_` time-domain samples.
    // Normalized so a unit-amplitude sine wave peaks near 1.0.
    void ComputeMagnitude(const float* time_samples, float* out_magnitudes);

private:
    size_t n_ = 0;
    std::vector<size_t> bit_rev_;
    std::vector<float> window_;
    std::vector<float> twiddle_cos_;
    std::vector<float> twiddle_sin_;
    std::vector<float> real_;
    std::vector<float> imag_;
};

}  // namespace md::audio
