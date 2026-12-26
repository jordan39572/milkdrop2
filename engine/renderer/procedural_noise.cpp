#include "engine/renderer/procedural_noise.h"

#include <algorithm>
#include <cmath>

namespace md::renderer {

namespace {

uint32_t Hash3(uint32_t x, uint32_t y, uint32_t z, uint32_t seed) {
    uint32_t h = seed ^ (x * 374761393u) ^ (y * 668265263u) ^ (z * 2147483647u);
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

float HashFloat(uint32_t x, uint32_t y, uint32_t z, uint32_t seed) {
    return static_cast<float>(Hash3(x, y, z, seed) & 0x00FFFFFFu) / 16777215.0f;
}

float Smooth(float t) { return t * t * (3.0f - 2.0f * t); }

float ValueNoise2DPeriodic(float u, float v, uint32_t period, uint32_t seed) {
    const float fx = u * static_cast<float>(period);
    const float fy = v * static_cast<float>(period);
    const uint32_t x0 = static_cast<uint32_t>(std::floor(fx)) % period;
    const uint32_t y0 = static_cast<uint32_t>(std::floor(fy)) % period;
    const uint32_t x1 = (x0 + 1) % period;
    const uint32_t y1 = (y0 + 1) % period;
    const float tx = Smooth(fx - std::floor(fx));
    const float ty = Smooth(fy - std::floor(fy));

    const float c00 = HashFloat(x0, y0, 0, seed);
    const float c10 = HashFloat(x1, y0, 0, seed);
    const float c01 = HashFloat(x0, y1, 0, seed);
    const float c11 = HashFloat(x1, y1, 0, seed);

    const float a = c00 + (c10 - c00) * tx;
    const float b = c01 + (c11 - c01) * tx;
    return a + (b - a) * ty;
}

float ValueNoise3DPeriodic(float u, float v, float w, uint32_t period, uint32_t seed) {
    const float fx = u * static_cast<float>(period);
    const float fy = v * static_cast<float>(period);
    const float fz = w * static_cast<float>(period);
    const uint32_t x0 = static_cast<uint32_t>(std::floor(fx)) % period;
    const uint32_t y0 = static_cast<uint32_t>(std::floor(fy)) % period;
    const uint32_t z0 = static_cast<uint32_t>(std::floor(fz)) % period;
    const uint32_t x1 = (x0 + 1) % period;
    const uint32_t y1 = (y0 + 1) % period;
    const uint32_t z1 = (z0 + 1) % period;

    const float tx = Smooth(fx - std::floor(fx));
    const float ty = Smooth(fy - std::floor(fy));
    const float tz = Smooth(fz - std::floor(fz));

    auto sample = [&](uint32_t z) {
        const float c00 = HashFloat(x0, y0, z, seed);
        const float c10 = HashFloat(x1, y0, z, seed);
        const float c01 = HashFloat(x0, y1, z, seed);
        const float c11 = HashFloat(x1, y1, z, seed);
        const float a = c00 + (c10 - c00) * tx;
        const float b = c01 + (c11 - c01) * tx;
        return a + (b - a) * ty;
    };

    const float s0 = sample(z0);
    const float s1 = sample(z1);
    return s0 + (s1 - s0) * tz;
}

uint8_t ToByte(float v) {
    return static_cast<uint8_t>(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f));
}

}  // namespace

std::vector<uint8_t> ProceduralNoise::GenerateTileableNoise2D(uint32_t size, uint32_t seed, int octaves) {
    std::vector<uint8_t> pixels(static_cast<size_t>(size) * size * 4);
    for (uint32_t y = 0; y < size; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(size);
        for (uint32_t x = 0; x < size; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(size);
            const size_t idx = (static_cast<size_t>(y) * size + x) * 4;
            for (int ch = 0; ch < 4; ++ch) {
                float sum = 0.0f;
                float amp = 0.5f;
                float norm = 0.0f;
                uint32_t period = 8;
                for (int o = 0; o < octaves; ++o) {
                    sum += ValueNoise2DPeriodic(u, v, period, seed + static_cast<uint32_t>(ch * 97 + o * 31)) * amp;
                    norm += amp;
                    amp *= 0.5f;
                    period *= 2;
                }
                pixels[idx + ch] = ToByte(sum / norm);
            }
        }
    }
    return pixels;
}

std::vector<uint8_t> ProceduralNoise::GenerateTileableNoise3D(uint32_t size, uint32_t seed) {
    std::vector<uint8_t> pixels(static_cast<size_t>(size) * size * size * 4);
    for (uint32_t z = 0; z < size; ++z) {
        const float w = static_cast<float>(z) / static_cast<float>(size);
        for (uint32_t y = 0; y < size; ++y) {
            const float v = static_cast<float>(y) / static_cast<float>(size);
            for (uint32_t x = 0; x < size; ++x) {
                const float u = static_cast<float>(x) / static_cast<float>(size);
                const size_t idx = ((static_cast<size_t>(z) * size + y) * size + x) * 4;
                for (int ch = 0; ch < 4; ++ch) {
                    const float n1 = ValueNoise3DPeriodic(u, v, w, 4, seed + static_cast<uint32_t>(ch * 53));
                    const float n2 = ValueNoise3DPeriodic(u, v, w, 8, seed + static_cast<uint32_t>(ch * 53 + 17));
                    pixels[idx + ch] = ToByte(n1 * 0.65f + n2 * 0.35f);
                }
            }
        }
    }
    return pixels;
}

}  // namespace md::renderer
