#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace md::audio {

class IAudioSource {
public:
    virtual ~IAudioSource() = default;

    virtual bool Start() = 0;
    virtual void Stop() = 0;
    virtual bool IsRunning() const = 0;
    virtual uint32_t SampleRate() const = 0;
    virtual std::string Name() const = 0;

    // Pulls up to max_frames stereo samples at SampleRate(). Returns count written.
    virtual size_t PullStereo(float* out_l, float* out_r, size_t max_frames) = 0;
};

}  // namespace md::audio
