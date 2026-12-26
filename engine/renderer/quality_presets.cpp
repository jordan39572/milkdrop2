#include "engine/renderer/quality_presets.h"

#include <algorithm>

namespace md::renderer {

namespace {

const QualityProfile kProfiles[4] = {
    {
        QualityTier::Integrated,
        "Integrated / Performance",
        "Optimized for Intel UHD 620 & mobile GPUs (896x896 HDR16F, 48x36 warp mesh, 4-stage blur)",
        896, 896, false,
        48, 36,
        4, 3,
        1.0f, true, false
    },
    {
        QualityTier::Balanced,
        "Balanced",
        "Crisp everyday desktop & Quest VR target (1280x1280 HDR16F, 64x48 warp mesh, 6-stage blur)",
        1280, 1280, false,
        64, 48,
        6, 4,
        1.15f, true, false
    },
    {
        QualityTier::High,
        "High",
        "Dedicated GPU fidelity (2048x2048 HDR16F, 96x72 warp mesh, full 6-stage HDR bloom)",
        2048, 2048, false,
        96, 72,
        6, 5,
        1.30f, true, true
    },
    {
        QualityTier::Ultra,
        "Ultra (High-End)",
        "Uncapped desktop powerhouse (up to 3840x2160 HDR16F, 128x96 warp mesh, full 6-stage bloom + halation)",
        2560, 2560, true,
        128, 96,
        6, 6,
        1.50f, true, true
    }
};

}  // namespace

const QualityProfile& GetQualityProfile(QualityTier tier) {
    const int idx = std::clamp(static_cast<int>(tier), 0, 3);
    return kProfiles[idx];
}

QualityTier AutoDetectQualityTier(const VkPhysicalDeviceProperties& props, VkDeviceSize device_local_vram_bytes) {
    constexpr VkDeviceSize kGiB = 1024ULL * 1024ULL * 1024ULL;
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        if (device_local_vram_bytes >= 8 * kGiB) return QualityTier::Ultra;
        if (device_local_vram_bytes >= 4 * kGiB) return QualityTier::High;
        return QualityTier::Balanced;
    }
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
        return QualityTier::Integrated;
    }
    return QualityTier::Balanced;
}

}  // namespace md::renderer
