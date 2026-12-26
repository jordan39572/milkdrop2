#pragma once

#include "engine/audio/audio_source.h"
#include "engine/audio/ring_buffer.h"

#include <atomic>
#include <mutex>
#include <string>
#include <thread>

namespace md::audio {

// Captures Windows system playback audio via WASAPI Loopback (48 kHz float32 stereo).
class WasapiLoopbackSource final : public IAudioSource {
public:
    explicit WasapiLoopbackSource(uint32_t target_sample_rate = 48000);
    ~WasapiLoopbackSource() override;

    bool Start() override;
    void Stop() override;
    bool IsRunning() const override { return running_.load(std::memory_order_acquire); }
    uint32_t SampleRate() const override { return target_sample_rate_; }
    std::string Name() const override;

    size_t PullStereo(float* out_l, float* out_r, size_t max_frames) override;

    std::string LastError() const;

private:
    void CaptureThreadMain();
    void SetError(const std::string& err);

    uint32_t target_sample_rate_ = 48000;
    StereoRingBuffer ring_{65536};

    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::thread thread_;

    mutable std::mutex info_mutex_;
    std::string device_name_ = "Windows System Audio (WASAPI Loopback)";
    std::string last_error_;
};

}  // namespace md::audio
