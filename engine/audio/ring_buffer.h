#pragma once

#include <atomic>
#include <cstddef>
#include <vector>

namespace md::audio {

// Lock-free single-producer single-consumer (SPSC) stereo float ring buffer.
// Capacity must be a power of two.
class StereoRingBuffer {
public:
    explicit StereoRingBuffer(size_t capacity_frames = 32768) {
        size_t cap = 1;
        while (cap < capacity_frames) cap <<= 1;
        capacity_ = cap;
        mask_ = cap - 1;
        left_.assign(capacity_, 0.0f);
        right_.assign(capacity_, 0.0f);
    }

    void Clear() {
        read_pos_.store(0, std::memory_order_relaxed);
        write_pos_.store(0, std::memory_order_relaxed);
    }

    size_t Capacity() const { return capacity_; }

    size_t AvailableToRead() const {
        const size_t w = write_pos_.load(std::memory_order_acquire);
        const size_t r = read_pos_.load(std::memory_order_relaxed);
        return w - r;
    }

    size_t AvailableToWrite() const {
        const size_t w = write_pos_.load(std::memory_order_relaxed);
        const size_t r = read_pos_.load(std::memory_order_acquire);
        return capacity_ - (w - r);
    }

    // Producer: pushes stereo frames, dropping oldest samples if full so real-time latency stays bounded.
    size_t Push(const float* in_l, const float* in_r, size_t count) {
        size_t w = write_pos_.load(std::memory_order_relaxed);
        size_t r = read_pos_.load(std::memory_order_acquire);

        if (count > capacity_) {
            in_l += (count - capacity_);
            in_r += (count - capacity_);
            count = capacity_;
        }

        const size_t free_space = capacity_ - (w - r);
        if (count > free_space) {
            // Advance read cursor to keep most recent audio (real-time visualization prefers fresh data).
            read_pos_.store(w + count - capacity_, std::memory_order_release);
        }

        for (size_t i = 0; i < count; ++i) {
            const size_t idx = (w + i) & mask_;
            left_[idx] = in_l[i];
            right_[idx] = in_r[i];
        }
        write_pos_.store(w + count, std::memory_order_release);
        return count;
    }

    // Consumer: pops up to max_frames stereo samples.
    size_t Pop(float* out_l, float* out_r, size_t max_frames) {
        const size_t w = write_pos_.load(std::memory_order_acquire);
        const size_t r = read_pos_.load(std::memory_order_relaxed);
        const size_t avail = w - r;
        const size_t to_read = (avail < max_frames) ? avail : max_frames;

        for (size_t i = 0; i < to_read; ++i) {
            const size_t idx = (r + i) & mask_;
            out_l[i] = left_[idx];
            out_r[i] = right_[idx];
        }
        read_pos_.store(r + to_read, std::memory_order_release);
        return to_read;
    }

private:
    size_t capacity_ = 0;
    size_t mask_ = 0;
    std::vector<float> left_;
    std::vector<float> right_;
    alignas(64) std::atomic<size_t> read_pos_{0};
    alignas(64) std::atomic<size_t> write_pos_{0};
};

}  // namespace md::audio
