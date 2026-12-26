#include "engine/renderer/texture_manager.h"

#include "engine/renderer/procedural_noise.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#include <stb_image.h>

#include <algorithm>
#include <cctype>
#include <cstring>

namespace md::renderer {

namespace {

std::string ToLower(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

bool IsImageExtension(const std::filesystem::path& p) {
    const std::string ext = ToLower(p.extension().string());
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".tga";
}

}  // namespace

TextureManager::TextureManager(VulkanContext& ctx) : ctx_(ctx) {}

TextureManager::~TextureManager() {
    Shutdown();
}

bool TextureManager::Init() {
    const VkDevice dev = ctx_.Device();

    auto make_sampler = [&](VkFilter filter, VkSamplerAddressMode addr, VkSampler& out) -> bool {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = filter;
        sci.minFilter = filter;
        sci.mipmapMode = (filter == VK_FILTER_LINEAR) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = addr;
        sci.addressModeV = addr;
        sci.addressModeW = addr;
        sci.maxLod = 1.0f;
        return vkCreateSampler(dev, &sci, nullptr, &out) == VK_SUCCESS;
    };

    if (!make_sampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, sampler_fw_) ||
        !make_sampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, sampler_fc_) ||
        !make_sampler(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT, sampler_pw_) ||
        !make_sampler(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, sampler_pc_)) {
        return false;
    }

    // Generate all 6 built-in MilkDrop 2 procedural noise textures
    auto n_lq = ProceduralNoise::GenerateTileableNoise2D(256, 1001u, 1);
    auto n_lq_lite = ProceduralNoise::GenerateTileableNoise2D(32, 2002u, 1);
    auto n_mq = ProceduralNoise::GenerateTileableNoise2D(256, 3003u, 3);
    auto n_hq = ProceduralNoise::GenerateTileableNoise2D(256, 4004u, 5);
    auto nv_lq = ProceduralNoise::GenerateTileableNoise3D(32, 5005u);
    auto nv_hq = ProceduralNoise::GenerateTileableNoise3D(32, 6006u);

    if (!UploadImage2D(n_lq.data(), 256, 256, noise_lq_) ||
        !UploadImage2D(n_lq_lite.data(), 32, 32, noise_lq_lite_) ||
        !UploadImage2D(n_mq.data(), 256, 256, noise_mq_) ||
        !UploadImage2D(n_hq.data(), 256, 256, noise_hq_) ||
        !UploadImage3D(nv_lq.data(), 32, 32, 32, noisevol_lq_) ||
        !UploadImage3D(nv_hq.data(), 32, 32, 32, noisevol_hq_)) {
        return false;
    }

    return true;
}

void TextureManager::Shutdown() {
    const VkDevice dev = ctx_.Device();
    if (dev == VK_NULL_HANDLE) return;

    for (auto& [k, tex] : disk_cache_) {
        ctx_.DestroyImage(tex.image);
    }
    disk_cache_.clear();

    ctx_.DestroyImage(noise_lq_.image);
    ctx_.DestroyImage(noise_lq_lite_.image);
    ctx_.DestroyImage(noise_mq_.image);
    ctx_.DestroyImage(noise_hq_.image);
    ctx_.DestroyImage(noisevol_lq_.image);
    ctx_.DestroyImage(noisevol_hq_.image);

    auto ds = [&](VkSampler& s) { if (s) { vkDestroySampler(dev, s, nullptr); s = VK_NULL_HANDLE; } };
    ds(sampler_fw_);
    ds(sampler_fc_);
    ds(sampler_pw_);
    ds(sampler_pc_);
}

void TextureManager::SetSearchDirectories(const std::vector<std::filesystem::path>& dirs) {
    indexed_files_.clear();
    indexed_names_.clear();

    std::error_code ec;
    for (const auto& dir : dirs) {
        if (dir.empty() || !std::filesystem::is_directory(dir, ec)) continue;
        for (auto it = std::filesystem::recursive_directory_iterator(
                 dir, std::filesystem::directory_options::skip_permission_denied, ec);
             it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
            if (ec || !it->is_regular_file(ec)) continue;
            const auto& p = it->path();
            if (!IsImageExtension(p)) continue;
            const std::string stem = ToLower(p.stem().string());
            if (indexed_files_.find(stem) == indexed_files_.end()) {
                indexed_files_[stem] = p;
                indexed_names_.push_back(stem);
            }
        }
    }
    std::sort(indexed_names_.begin(), indexed_names_.end());
}

const GpuTextureInfo& TextureManager::ResolveDiskTexture(const md::shader::DiskTextureRequest& req) {
    ++use_tick_;

    std::string chosen_stem = ToLower(req.root_name);
    if (req.is_random) {
        if (!indexed_names_.empty()) {
            std::vector<const std::string*> matches;
            const std::string pref = ToLower(req.rand_prefix);
            for (const auto& name : indexed_names_) {
                if (pref.empty() || name.rfind(pref, 0) == 0) {
                    matches.push_back(&name);
                }
            }
            if (matches.empty()) {
                for (const auto& name : indexed_names_) matches.push_back(&name);
            }
            rng_state_ ^= rng_state_ << 13;
            rng_state_ ^= rng_state_ >> 17;
            rng_state_ ^= rng_state_ << 5;
            chosen_stem = *matches[rng_state_ % matches.size()];
        } else {
            return noise_mq_;
        }
    }

    auto cached = disk_cache_.find(chosen_stem);
    if (cached != disk_cache_.end()) {
        cached->second.last_used_tick = use_tick_;
        return cached->second;
    }

    auto file_it = indexed_files_.find(chosen_stem);
    if (file_it == indexed_files_.end()) {
        return noise_mq_;
    }

    int w = 0, h = 0, comp = 0;
    const std::string path_str = file_it->second.string();
    stbi_uc* pixels = stbi_load(path_str.c_str(), &w, &h, &comp, 4);
    if (!pixels || w <= 0 || h <= 0) {
        if (pixels) stbi_image_free(pixels);
        return noise_mq_;
    }

    EvictIfNeeded();
    GpuTextureInfo info{};
    const bool ok = UploadImage2D(pixels, static_cast<uint32_t>(w), static_cast<uint32_t>(h), info);
    stbi_image_free(pixels);
    if (!ok) {
        return noise_mq_;
    }

    info.last_used_tick = use_tick_;
    auto [ins_it, inserted] = disk_cache_.emplace(chosen_stem, info);
    return ins_it->second;
}

bool TextureManager::UploadImage2D(const uint8_t* rgba, uint32_t w, uint32_t h, GpuTextureInfo& out) {
    if (!ctx_.CreateImage2D(w, h, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, out.image)) {
        return false;
    }
    const VkDeviceSize sz = static_cast<VkDeviceSize>(w) * h * 4;
    AllocatedBuffer stage{};
    if (!ctx_.CreateBuffer(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                           stage, true)) {
        ctx_.DestroyImage(out.image);
        return false;
    }
    std::memcpy(stage.mapped, rgba, static_cast<size_t>(sz));

    const bool ok = ctx_.ImmediateSubmit([&](VkCommandBuffer cmd) {
        VulkanContext::TransitionImageLayout(cmd, out.image.image,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = {w, h, 1};
        vkCmdCopyBufferToImage(cmd, stage.buffer, out.image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        VulkanContext::TransitionImageLayout(cmd, out.image.image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    });

    ctx_.DestroyBuffer(stage);
    if (!ok) {
        ctx_.DestroyImage(out.image);
        return false;
    }
    out.width = w;
    out.height = h;
    out.depth = 1;
    return true;
}

bool TextureManager::UploadImage3D(const uint8_t* rgba, uint32_t w, uint32_t h, uint32_t d, GpuTextureInfo& out) {
    if (!ctx_.CreateImage3D(w, h, d, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, out.image)) {
        return false;
    }
    const VkDeviceSize sz = static_cast<VkDeviceSize>(w) * h * d * 4;
    AllocatedBuffer stage{};
    if (!ctx_.CreateBuffer(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                           stage, true)) {
        ctx_.DestroyImage(out.image);
        return false;
    }
    std::memcpy(stage.mapped, rgba, static_cast<size_t>(sz));

    const bool ok = ctx_.ImmediateSubmit([&](VkCommandBuffer cmd) {
        VulkanContext::TransitionImageLayout(cmd, out.image.image,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = {w, h, d};
        vkCmdCopyBufferToImage(cmd, stage.buffer, out.image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        VulkanContext::TransitionImageLayout(cmd, out.image.image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    });

    ctx_.DestroyBuffer(stage);
    if (!ok) {
        ctx_.DestroyImage(out.image);
        return false;
    }
    out.width = w;
    out.height = h;
    out.depth = d;
    return true;
}

void TextureManager::EvictIfNeeded() {
    while (disk_cache_.size() >= kMaxCachedDiskTextures) {
        auto oldest = disk_cache_.begin();
        for (auto it = disk_cache_.begin(); it != disk_cache_.end(); ++it) {
            if (it->second.last_used_tick < oldest->second.last_used_tick) {
                oldest = it;
            }
        }
        ctx_.WaitIdle();
        ctx_.DestroyImage(oldest->second.image);
        disk_cache_.erase(oldest);
    }
}

}  // namespace md::renderer
