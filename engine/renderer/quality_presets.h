#pragma once

#include <volk.h>

#include <cstdint>

namespace md::renderer {

enum class QualityTier : int {
    Integrated = 0,  // Intel UHD 620 / Quest 2 battery-friendly (fast, crisp 60+ FPS)
    Balanced = 1,    // Mid-range desktop / Quest 2 & 3 balanced
    High = 2,        // Dedicated GPU / Quest 3 high fidelity
    Ultra = 3        // High-end desktop GPU (up to 4K HDR feedback, 128x96 warp mesh, full-res bloom)
};

struct QualityProfile {
    QualityTier tier = QualityTier::Balanced;
    const char* name = "Balanced";
    const char* description = "";

    uint32_t feedback_width = 1280;
    uint32_t feedback_height = 1280;
    bool match_viewport_up_to_cap = false;  // Ultra scales feedback up to native viewport (up to 4K)

    uint32_t mesh_x = 64;
    uint32_t mesh_y = 48;

    uint32_t blur_levels = 6;       // Up to 6 half-res pyramid stages (Blur0..5)
    uint32_t bloom_taps = 4;        // How many blur mip levels contribute to HDR bloom
    float waveform_thickness = 1.0f;
    bool enable_chromatic_punch = true;
    bool enable_halation = false;
};

const QualityProfile& GetQualityProfile(QualityTier tier);
QualityTier AutoDetectQualityTier(const VkPhysicalDeviceProperties& props, VkDeviceSize device_local_vram_bytes);

}  // namespace md::renderer
