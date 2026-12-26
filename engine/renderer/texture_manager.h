#pragma once

#include "engine/renderer/vulkan_context.h"
#include "engine/shader/milk_hlsl_compiler.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace md::renderer {

struct GpuTextureInfo {
    AllocatedImage image{};
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;
    uint64_t last_used_tick = 0;
};

// Manages MilkDrop's 6 built-in procedural noise textures, 4 Vulkan sampler states (FW/FC/PW/PC),
// and on-demand LRU-cached disk textures (.jpg/.png/.bmp/.tga) from Textures/.
class TextureManager {
public:
    explicit TextureManager(VulkanContext& ctx);
    ~TextureManager();

    bool Init();
    void Shutdown();

    void SetSearchDirectories(const std::vector<std::filesystem::path>& dirs);
    size_t IndexedDiskTextureCount() const { return indexed_files_.size(); }

    // Resolves a preset's disk texture request (or falls back cleanly to noise_mq).
    const GpuTextureInfo& ResolveDiskTexture(const md::shader::DiskTextureRequest& req);

    // Samplers matching MilkDrop FW/FC/PW/PC modes
    VkSampler SamplerFW() const { return sampler_fw_; }
    VkSampler SamplerFC() const { return sampler_fc_; }
    VkSampler SamplerPW() const { return sampler_pw_; }
    VkSampler SamplerPC() const { return sampler_pc_; }

    // Built-in procedural noise textures
    const GpuTextureInfo& NoiseLQ() const { return noise_lq_; }
    const GpuTextureInfo& NoiseLQLite() const { return noise_lq_lite_; }
    const GpuTextureInfo& NoiseMQ() const { return noise_mq_; }
    const GpuTextureInfo& NoiseHQ() const { return noise_hq_; }
    const GpuTextureInfo& NoiseVolLQ() const { return noisevol_lq_; }
    const GpuTextureInfo& NoiseVolHQ() const { return noisevol_hq_; }

private:
    bool UploadImage2D(const uint8_t* rgba, uint32_t w, uint32_t h, GpuTextureInfo& out);
    bool UploadImage3D(const uint8_t* rgba, uint32_t w, uint32_t h, uint32_t d, GpuTextureInfo& out);
    void EvictIfNeeded();

    VulkanContext& ctx_;
    VkSampler sampler_fw_ = VK_NULL_HANDLE;  // Linear + Repeat
    VkSampler sampler_fc_ = VK_NULL_HANDLE;  // Linear + Clamp
    VkSampler sampler_pw_ = VK_NULL_HANDLE;  // Nearest + Repeat
    VkSampler sampler_pc_ = VK_NULL_HANDLE;  // Nearest + Clamp

    GpuTextureInfo noise_lq_{};
    GpuTextureInfo noise_lq_lite_{};
    GpuTextureInfo noise_mq_{};
    GpuTextureInfo noise_hq_{};
    GpuTextureInfo noisevol_lq_{};
    GpuTextureInfo noisevol_hq_{};

    // Indexed disk texture stems (lowercased) -> full path
    std::unordered_map<std::string, std::filesystem::path> indexed_files_;
    std::vector<std::string> indexed_names_;

    // GPU-loaded disk texture cache (LRU eviction at kMaxCachedDiskTextures)
    static constexpr size_t kMaxCachedDiskTextures = 48;
    std::unordered_map<std::string, GpuTextureInfo> disk_cache_;
    uint64_t use_tick_ = 0;
    uint32_t rng_state_ = 0x51A7C0DEu;
};

}  // namespace md::renderer
