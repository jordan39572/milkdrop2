#pragma once

#include "engine/renderer/quality_presets.h"

#include <volk.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace md::renderer {

struct AllocatedBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct AllocatedImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
};

struct FrameContext {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFramebuffer swapchain_fb = VK_NULL_HANDLE;
    uint32_t image_index = 0;
    uint32_t frame_index = 0;
};

class VulkanContext {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2;

    using SurfaceFactory = std::function<VkSurfaceKHR(VkInstance)>;

    VulkanContext() = default;
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    bool Init(const std::vector<const char*>& instance_extensions,
              const SurfaceFactory& surface_factory,
              uint32_t width, uint32_t height, bool vsync = true);
    void Shutdown();

    bool RecreateSwapchain(uint32_t width, uint32_t height, bool vsync);

    bool BeginFrame(FrameContext& out_frame);
    bool EndFrame(const FrameContext& frame);
    void WaitIdle() const;

    // Resource helpers
    bool CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                      VkMemoryPropertyFlags mem_props, AllocatedBuffer& out, bool map = false) const;
    void DestroyBuffer(AllocatedBuffer& buf) const;

    bool CreateImage2D(uint32_t width, uint32_t height, VkFormat format,
                       VkImageUsageFlags usage, AllocatedImage& out) const;
    bool CreateImage3D(uint32_t width, uint32_t height, uint32_t depth, VkFormat format,
                       VkImageUsageFlags usage, AllocatedImage& out) const;
    void DestroyImage(AllocatedImage& img) const;

    bool ImmediateSubmit(const std::function<void(VkCommandBuffer)>& fn) const;
    static void TransitionImageLayout(VkCommandBuffer cmd, VkImage image,
                                      VkImageLayout old_layout, VkImageLayout new_layout,
                                      VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                                      VkAccessFlags src_access, VkAccessFlags dst_access);

    VkShaderModule CreateShaderModule(const std::vector<uint32_t>& spirv) const;
    uint32_t FindMemoryType(uint32_t type_filter, VkMemoryPropertyFlags props) const;

    // Accessors
    VkInstance Instance() const { return instance_; }
    VkPhysicalDevice PhysicalDevice() const { return physical_device_; }
    VkDevice Device() const { return device_; }
    VkQueue GraphicsQueue() const { return graphics_queue_; }
    uint32_t GraphicsQueueFamily() const { return graphics_queue_family_; }
    VkRenderPass SwapchainRenderPass() const { return swapchain_render_pass_; }
    VkExtent2D SwapchainExtent() const { return swapchain_extent_; }
    VkFormat SwapchainFormat() const { return swapchain_format_; }
    uint32_t SwapchainImageCount() const { return static_cast<uint32_t>(swapchain_images_.size()); }
    uint32_t ApiVersion() const { return api_version_; }
    bool IsVsync() const { return vsync_; }

    const VkPhysicalDeviceProperties& DeviceProps() const { return device_props_; }
    VkDeviceSize DeviceLocalVramBytes() const { return device_local_vram_; }
    QualityTier DetectedQualityTier() const { return detected_tier_; }
    std::string DeviceName() const { return device_props_.deviceName; }
    std::string LastError() const { return last_error_; }

private:
    bool CreateSwapchainInternal(uint32_t width, uint32_t height, bool vsync);
    void DestroySwapchainInternal();

    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue graphics_queue_ = VK_NULL_HANDLE;
    uint32_t graphics_queue_family_ = 0;
    uint32_t api_version_ = VK_API_VERSION_1_2;

    VkPhysicalDeviceProperties device_props_{};
    VkDeviceSize device_local_vram_ = 0;
    QualityTier detected_tier_ = QualityTier::Balanced;

    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer frame_cmds_[kMaxFramesInFlight]{};
    VkSemaphore image_avail_sems_[kMaxFramesInFlight]{};
    VkFence in_flight_fences_[kMaxFramesInFlight]{};
    uint32_t current_frame_ = 0;

    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swapchain_format_ = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D swapchain_extent_{};
    VkRenderPass swapchain_render_pass_ = VK_NULL_HANDLE;
    std::vector<VkImage> swapchain_images_;
    std::vector<VkImageView> swapchain_views_;
    std::vector<VkFramebuffer> swapchain_fbs_;
    std::vector<VkSemaphore> render_finished_sems_;
    bool vsync_ = true;

    std::string last_error_;
};

}  // namespace md::renderer
