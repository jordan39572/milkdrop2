#pragma once

#include <cstdint>
#include <vector>

namespace md::renderer {

// Generates seamless tileable RGBA8 procedural noise textures matching MilkDrop 2's built-in noise samplers
// (sampler_noise_lq, sampler_noise_hq, sampler_noisevol_lq) without requiring external disk assets.
class ProceduralNoise {
public:
    static std::vector<uint8_t> GenerateTileableNoise2D(uint32_t size, uint32_t seed, int octaves = 3);
    static std::vector<uint8_t> GenerateTileableNoise3D(uint32_t size, uint32_t seed);
};

}  // namespace md::renderer
