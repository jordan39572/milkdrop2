#include "engine/renderer/vulkan_context.h"

#include <algorithm>
#include <cstring>
#include <set>

namespace md::renderer {

VulkanContext::~VulkanContext() {
    Shutdown();
}

bool VulkanContext::Init(const std::vector<const char*>& instance_extensions,
                         const SurfaceFactory& surface_factory,
                         uint32_t width, uint32_t height, bool vsync) {
    if (volkInitialize() != VK_SUCCESS) {
        last_error_ = "volkInitialize() failed: Vulkan driver (vulkan-1.dll) not found.";
        return false;
    }

    uint32_t supported_api = VK_API_VERSION_1_1;
    if (vkEnumerateInstanceVersion) {
        vkEnumerateInstanceVersion(&supported_api);
    }
    api_version_ = std::min(supported_api, VK_API_VERSION_1_3);

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "MilkDrop Next";
    app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.pEngineName = "MilkDrop Next Engine";
    app_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.apiVersion = api_version_;

    // Enable Khronos validation layer in Debug builds only if installed on host
    std::vector<const char*> layers;
#ifndef NDEBUG
    uint32_t layer_count = 0;
    vkEnumerateInstanceLayerProperties(&layer_count, nullptr);
    std::vector<VkLayerProperties> avail_layers(layer_count);
    vkEnumerateInstanceLayerProperties(&layer_count, avail_layers.data());
    for (const auto& lp : avail_layers) {
        if (std::strcmp(lp.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
            layers.push_back("VK_LAYER_KHRONOS_validation");
            break;
        }
    }
#endif

    VkInstanceCreateInfo inst_ci{};
    inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_ci.pApplicationInfo = &app_info;
    inst_ci.enabledExtensionCount = static_cast<uint32_t>(instance_extensions.size());
    inst_ci.ppEnabledExtensionNames = instance_extensions.data();
    inst_ci.enabledLayerCount = static_cast<uint32_t>(layers.size());
    inst_ci.ppEnabledLayerNames = layers.data();

    if (vkCreateInstance(&inst_ci, nullptr, &instance_) != VK_SUCCESS) {
        last_error_ = "vkCreateInstance() failed.";
        return false;
    }
    volkLoadInstance(instance_);

    surface_ = surface_factory(instance_);
    if (surface_ == VK_NULL_HANDLE) {
        last_error_ = "Failed to create VkSurfaceKHR.";
        Shutdown();
        return false;
    }

    // Enumerate & score physical devices
    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr);
    if (dev_count == 0) {
        last_error_ = "No Vulkan-capable GPU found.";
        Shutdown();
        return false;
    }

    std::vector<VkPhysicalDevice> devices(dev_count);
    vkEnumeratePhysicalDevices(instance_, &dev_count, devices.data());

    int best_score = -1;
    VkPhysicalDevice best_dev = VK_NULL_HANDLE;
    uint32_t best_qf = 0;
    VkPhysicalDeviceProperties best_props{};
    VkDeviceSize best_vram = 0;

    for (VkPhysicalDevice dev : devices) {
        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &qf_count, qfs.data());

        int chosen_qf = -1;
        for (uint32_t i = 0; i < qf_count; ++i) {
            VkBool32 present_ok = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(dev, i, surface_, &present_ok);
            if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present_ok) {
                chosen_qf = static_cast<int>(i);
                break;
            }
        }
        if (chosen_qf < 0) continue;

        // Check VK_KHR_swapchain support
        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(dev, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> exts(ext_count);
        vkEnumerateDeviceExtensionProperties(dev, nullptr, &ext_count, exts.data());
        bool has_swapchain = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) {
                has_swapchain = true;
                break;
            }
        }
        if (!has_swapchain) continue;

        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(dev, &props);

        VkPhysicalDeviceMemoryProperties mem_props{};
        vkGetPhysicalDeviceMemoryProperties(dev, &mem_props);
        VkDeviceSize local_vram = 0;
        for (uint32_t h = 0; h < mem_props.memoryHeapCount; ++h) {
            if (mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                local_vram = std::max(local_vram, mem_props.memoryHeaps[h].size);
            }
        }

        int score = 100;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 10000;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 2000;
        score += static_cast<int>(local_vram / (256ULL * 1024ULL * 1024ULL));

        if (score > best_score) {
            best_score = score;
            best_dev = dev;
            best_qf = static_cast<uint32_t>(chosen_qf);
            best_props = props;
            best_vram = local_vram;
        }
    }

    if (best_dev == VK_NULL_HANDLE) {
        last_error_ = "No suitable Vulkan device supporting graphics & swapchain found.";
        Shutdown();
        return false;
    }

    physical_device_ = best_dev;
    graphics_queue_family_ = best_qf;
    device_props_ = best_props;
    device_local_vram_ = best_vram;
    detected_tier_ = AutoDetectQualityTier(device_props_, device_local_vram_);

    const float queue_priority = 1.0f;
    VkDeviceQueueCreateInfo queue_ci{};
    queue_ci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_ci.queueFamilyIndex = graphics_queue_family_;
    queue_ci.queueCount = 1;
    queue_ci.pQueuePriorities = &queue_priority;

    const char* dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkPhysicalDeviceFeatures features{};

    VkDeviceCreateInfo dev_ci{};
    dev_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_ci.queueCreateInfoCount = 1;
    dev_ci.pQueueCreateInfos = &queue_ci;
    dev_ci.enabledExtensionCount = 1;
    dev_ci.ppEnabledExtensionNames = dev_exts;
    dev_ci.pEnabledFeatures = &features;

    if (vkCreateDevice(physical_device_, &dev_ci, nullptr, &device_) != VK_SUCCESS) {
        last_error_ = "vkCreateDevice() failed.";
        Shutdown();
        return false;
    }
    volkLoadDevice(device_);
    vkGetDeviceQueue(device_, graphics_queue_family_, 0, &graphics_queue_);

    // Command pool & per-frame sync
    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_ci.queueFamilyIndex = graphics_queue_family_;
    if (vkCreateCommandPool(device_, &pool_ci, nullptr, &command_pool_) != VK_SUCCESS) {
        last_error_ = "vkCreateCommandPool() failed.";
        Shutdown();
        return false;
    }

    VkCommandBufferAllocateInfo alloc_ci{};
    alloc_ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_ci.commandPool = command_pool_;
    alloc_ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_ci.commandBufferCount = kMaxFramesInFlight;
    if (vkAllocateCommandBuffers(device_, &alloc_ci, frame_cmds_) != VK_SUCCESS) {
        last_error_ = "vkAllocateCommandBuffers() failed.";
        Shutdown();
        return false;
    }

    VkSemaphoreCreateInfo sem_ci{};
    sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fence_ci{};
    fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fence_ci.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        if (vkCreateSemaphore(device_, &sem_ci, nullptr, &image_avail_sems_[i]) != VK_SUCCESS ||
            vkCreateFence(device_, &fence_ci, nullptr, &in_flight_fences_[i]) != VK_SUCCESS) {
            last_error_ = "Failed to create frame synchronization primitives.";
            Shutdown();
            return false;
        }
    }

    if (!CreateSwapchainInternal(width, height, vsync)) {
        Shutdown();
        return false;
    }
    return true;
}

void VulkanContext::Shutdown() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        DestroySwapchainInternal();

        for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
            if (image_avail_sems_[i]) vkDestroySemaphore(device_, image_avail_sems_[i], nullptr);
            if (in_flight_fences_[i]) vkDestroyFence(device_, in_flight_fences_[i], nullptr);
            image_avail_sems_[i] = VK_NULL_HANDLE;
            in_flight_fences_[i] = VK_NULL_HANDLE;
        }
        if (command_pool_) {
            vkDestroyCommandPool(device_, command_pool_, nullptr);
            command_pool_ = VK_NULL_HANDLE;
        }
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }

    if (surface_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

bool VulkanContext::CreateSwapchainInternal(uint32_t width, uint32_t height, bool vsync) {
    vsync_ = vsync;

    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device_, surface_, &caps);
    if (caps.currentExtent.width == 0 && width == 0) return false;

    uint32_t fmt_count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &fmt_count, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(fmt_count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &fmt_count, formats.data());

    VkSurfaceFormatKHR chosen_fmt = formats[0];
    for (const auto& f : formats) {
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosen_fmt = f;
            break;
        }
    }

    uint32_t pm_count = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_device_, surface_, &pm_count, nullptr);
    std::vector<VkPresentModeKHR> modes(pm_count);
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_device_, surface_, &pm_count, modes.data());

    VkPresentModeKHR chosen_mode = VK_PRESENT_MODE_FIFO_KHR;
    if (!vsync) {
        for (auto m : modes) {
            if (m == VK_PRESENT_MODE_MAILBOX_KHR) {
                chosen_mode = m;
                break;
            }
            if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) {
                chosen_mode = m;
            }
        }
    }

    VkExtent2D extent{};
    if (caps.currentExtent.width != UINT32_MAX) {
        extent = caps.currentExtent;
    } else {
        extent.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (extent.width == 0 || extent.height == 0) return false;

    uint32_t image_count = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && image_count > caps.maxImageCount) {
        image_count = caps.maxImageCount;
    }

    VkSwapchainCreateInfoKHR sc_ci{};
    sc_ci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sc_ci.surface = surface_;
    sc_ci.minImageCount = image_count;
    sc_ci.imageFormat = chosen_fmt.format;
    sc_ci.imageColorSpace = chosen_fmt.colorSpace;
    sc_ci.imageExtent = extent;
    sc_ci.imageArrayLayers = 1;
    sc_ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sc_ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sc_ci.preTransform = caps.currentTransform;
    sc_ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sc_ci.presentMode = chosen_mode;
    sc_ci.clipped = VK_TRUE;

    if (vkCreateSwapchainKHR(device_, &sc_ci, nullptr, &swapchain_) != VK_SUCCESS) {
        last_error_ = "vkCreateSwapchainKHR() failed.";
        return false;
    }

    swapchain_format_ = chosen_fmt.format;
    swapchain_extent_ = extent;

    uint32_t sc_img_count = 0;
    vkGetSwapchainImagesKHR(device_, swapchain_, &sc_img_count, nullptr);
    swapchain_images_.resize(sc_img_count);
    vkGetSwapchainImagesKHR(device_, swapchain_, &sc_img_count, swapchain_images_.data());

    // Render pass for final swapchain composite + Dear ImGui overlay
    VkAttachmentDescription color_att{};
    color_att.format = swapchain_format_;
    color_att.samples = VK_SAMPLE_COUNT_1_BIT;
    color_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color_att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color_att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color_att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    color_att.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    VkAttachmentReference color_ref{};
    color_ref.attachment = 0;
    color_ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color_ref;

    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.srcAccessMask = 0;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo rp_ci{};
    rp_ci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rp_ci.attachmentCount = 1;
    rp_ci.pAttachments = &color_att;
    rp_ci.subpassCount = 1;
    rp_ci.pSubpasses = &subpass;
    rp_ci.dependencyCount = 1;
    rp_ci.pDependencies = &dep;

    if (vkCreateRenderPass(device_, &rp_ci, nullptr, &swapchain_render_pass_) != VK_SUCCESS) {
        last_error_ = "vkCreateRenderPass() for swapchain failed.";
        return false;
    }

    swapchain_views_.resize(sc_img_count);
    swapchain_fbs_.resize(sc_img_count);
    render_finished_sems_.resize(sc_img_count);

    VkSemaphoreCreateInfo sem_ci{};
    sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    for (uint32_t i = 0; i < sc_img_count; ++i) {
        VkImageViewCreateInfo iv_ci{};
        iv_ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        iv_ci.image = swapchain_images_[i];
        iv_ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        iv_ci.format = swapchain_format_;
        iv_ci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        iv_ci.subresourceRange.levelCount = 1;
        iv_ci.subresourceRange.layerCount = 1;
        if (vkCreateImageView(device_, &iv_ci, nullptr, &swapchain_views_[i]) != VK_SUCCESS) {
            last_error_ = "vkCreateImageView() for swapchain failed.";
            return false;
        }

        VkFramebufferCreateInfo fb_ci{};
        fb_ci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fb_ci.renderPass = swapchain_render_pass_;
        fb_ci.attachmentCount = 1;
        fb_ci.pAttachments = &swapchain_views_[i];
        fb_ci.width = swapchain_extent_.width;
        fb_ci.height = swapchain_extent_.height;
        fb_ci.layers = 1;
        if (vkCreateFramebuffer(device_, &fb_ci, nullptr, &swapchain_fbs_[i]) != VK_SUCCESS) {
            last_error_ = "vkCreateFramebuffer() for swapchain failed.";
            return false;
        }

        if (vkCreateSemaphore(device_, &sem_ci, nullptr, &render_finished_sems_[i]) != VK_SUCCESS) {
            last_error_ = "vkCreateSemaphore() for swapchain failed.";
            return false;
        }
    }
    return true;
}

void VulkanContext::DestroySwapchainInternal() {
    for (auto sem : render_finished_sems_) {
        if (sem) vkDestroySemaphore(device_, sem, nullptr);
    }
    render_finished_sems_.clear();

    for (auto fb : swapchain_fbs_) {
        if (fb) vkDestroyFramebuffer(device_, fb, nullptr);
    }
    swapchain_fbs_.clear();

    for (auto iv : swapchain_views_) {
        if (iv) vkDestroyImageView(device_, iv, nullptr);
    }
    swapchain_views_.clear();

    if (swapchain_render_pass_) {
        vkDestroyRenderPass(device_, swapchain_render_pass_, nullptr);
        swapchain_render_pass_ = VK_NULL_HANDLE;
    }
    if (swapchain_) {
        vkDestroySwapchainKHR(device_, swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
    swapchain_images_.clear();
}

bool VulkanContext::RecreateSwapchain(uint32_t width, uint32_t height, bool vsync) {
    if (width == 0 || height == 0) return false;
    vkDeviceWaitIdle(device_);
    DestroySwapchainInternal();
    return CreateSwapchainInternal(width, height, vsync);
}

bool VulkanContext::BeginFrame(FrameContext& out_frame) {
    vkWaitForFences(device_, 1, &in_flight_fences_[current_frame_], VK_TRUE, UINT64_MAX);

    uint32_t img_idx = 0;
    const VkResult res = vkAcquireNextImageKHR(
        device_, swapchain_, UINT64_MAX, image_avail_sems_[current_frame_], VK_NULL_HANDLE, &img_idx);
    if (res == VK_ERROR_OUT_OF_DATE_KHR) {
        return false;
    }
    if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR) {
        return false;
    }

    vkResetFences(device_, 1, &in_flight_fences_[current_frame_]);
    vkResetCommandBuffer(frame_cmds_[current_frame_], 0);

    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(frame_cmds_[current_frame_], &begin_info);

    out_frame.cmd = frame_cmds_[current_frame_];
    out_frame.swapchain_fb = swapchain_fbs_[img_idx];
    out_frame.image_index = img_idx;
    out_frame.frame_index = current_frame_;
    return true;
}

bool VulkanContext::EndFrame(const FrameContext& frame) {
    vkEndCommandBuffer(frame.cmd);

    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &image_avail_sems_[frame.frame_index];
    submit.pWaitDstStageMask = &wait_stage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &frame.cmd;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &render_finished_sems_[frame.image_index];

    if (vkQueueSubmit(graphics_queue_, 1, &submit, in_flight_fences_[frame.frame_index]) != VK_SUCCESS) {
        return false;
    }

    VkPresentInfoKHR present{};
    present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &render_finished_sems_[frame.image_index];
    present.swapchainCount = 1;
    present.pSwapchains = &swapchain_;
    present.pImageIndices = &frame.image_index;

    const VkResult res = vkQueuePresentKHR(graphics_queue_, &present);
    current_frame_ = (current_frame_ + 1) % kMaxFramesInFlight;

    if (res == VK_ERROR_OUT_OF_DATE_KHR || res == VK_SUBOPTIMAL_KHR) {
        return false;
    }
    return res == VK_SUCCESS;
}

void VulkanContext::WaitIdle() const {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
    }
}

uint32_t VulkanContext::FindMemoryType(uint32_t type_filter, VkMemoryPropertyFlags props) const {
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem_props);
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool VulkanContext::CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                 VkMemoryPropertyFlags mem_props, AllocatedBuffer& out, bool map) const {
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(device_, &bci, nullptr, &out.buffer) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemoryType(req.memoryTypeBits, mem_props);
    if (mai.memoryTypeIndex == UINT32_MAX) {
        vkDestroyBuffer(device_, out.buffer, nullptr);
        out.buffer = VK_NULL_HANDLE;
        return false;
    }

    if (vkAllocateMemory(device_, &mai, nullptr, &out.memory) != VK_SUCCESS) {
        vkDestroyBuffer(device_, out.buffer, nullptr);
        out.buffer = VK_NULL_HANDLE;
        return false;
    }

    vkBindBufferMemory(device_, out.buffer, out.memory, 0);
    out.size = size;
    if (map) {
        vkMapMemory(device_, out.memory, 0, size, 0, &out.mapped);
    }
    return true;
}

void VulkanContext::DestroyBuffer(AllocatedBuffer& buf) const {
    if (buf.mapped && buf.memory) {
        vkUnmapMemory(device_, buf.memory);
        buf.mapped = nullptr;
    }
    if (buf.buffer) {
        vkDestroyBuffer(device_, buf.buffer, nullptr);
        buf.buffer = VK_NULL_HANDLE;
    }
    if (buf.memory) {
        vkFreeMemory(device_, buf.memory, nullptr);
        buf.memory = VK_NULL_HANDLE;
    }
    buf.size = 0;
}

bool VulkanContext::CreateImage2D(uint32_t width, uint32_t height, VkFormat format,
                                  VkImageUsageFlags usage, AllocatedImage& out) const {
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {width, height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (vkCreateImage(device_, &ici, nullptr, &out.image) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, out.image, &req);

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(device_, &mai, nullptr, &out.memory) != VK_SUCCESS) {
        vkDestroyImage(device_, out.image, nullptr);
        out.image = VK_NULL_HANDLE;
        return false;
    }
    vkBindImageMemory(device_, out.image, out.memory, 0);

    VkImageViewCreateInfo iv_ci{};
    iv_ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    iv_ci.image = out.image;
    iv_ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    iv_ci.format = format;
    iv_ci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    iv_ci.subresourceRange.levelCount = 1;
    iv_ci.subresourceRange.layerCount = 1;
    if (vkCreateImageView(device_, &iv_ci, nullptr, &out.view) != VK_SUCCESS) {
        DestroyImage(out);
        return false;
    }

    out.format = format;
    out.width = width;
    out.height = height;
    out.depth = 1;
    return true;
}

bool VulkanContext::CreateImage3D(uint32_t width, uint32_t height, uint32_t depth, VkFormat format,
                                  VkImageUsageFlags usage, AllocatedImage& out) const {
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_3D;
    ici.format = format;
    ici.extent = {width, height, depth};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (vkCreateImage(device_, &ici, nullptr, &out.image) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, out.image, &req);

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(device_, &mai, nullptr, &out.memory) != VK_SUCCESS) {
        vkDestroyImage(device_, out.image, nullptr);
        out.image = VK_NULL_HANDLE;
        return false;
    }
    vkBindImageMemory(device_, out.image, out.memory, 0);

    VkImageViewCreateInfo iv_ci{};
    iv_ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    iv_ci.image = out.image;
    iv_ci.viewType = VK_IMAGE_VIEW_TYPE_3D;
    iv_ci.format = format;
    iv_ci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    iv_ci.subresourceRange.levelCount = 1;
    iv_ci.subresourceRange.layerCount = 1;
    if (vkCreateImageView(device_, &iv_ci, nullptr, &out.view) != VK_SUCCESS) {
        DestroyImage(out);
        return false;
    }

    out.format = format;
    out.width = width;
    out.height = height;
    out.depth = depth;
    return true;
}

void VulkanContext::DestroyImage(AllocatedImage& img) const {
    if (img.view) {
        vkDestroyImageView(device_, img.view, nullptr);
        img.view = VK_NULL_HANDLE;
    }
    if (img.image) {
        vkDestroyImage(device_, img.image, nullptr);
        img.image = VK_NULL_HANDLE;
    }
    if (img.memory) {
        vkFreeMemory(device_, img.memory, nullptr);
        img.memory = VK_NULL_HANDLE;
    }
    img.width = img.height = img.depth = 0;
}

bool VulkanContext::ImmediateSubmit(const std::function<void(VkCommandBuffer)>& fn) const {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = command_pool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device_, &ai, &cmd) != VK_SUCCESS) return false;

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    fn(cmd);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(device_, &fci, nullptr, &fence);

    const VkResult res = vkQueueSubmit(graphics_queue_, 1, &si, fence);
    if (res == VK_SUCCESS) {
        vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
    }
    vkDestroyFence(device_, fence, nullptr);
    vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
    return res == VK_SUCCESS;
}

void VulkanContext::TransitionImageLayout(VkCommandBuffer cmd, VkImage image,
                                          VkImageLayout old_layout, VkImageLayout new_layout,
                                          VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                                          VkAccessFlags src_access, VkAccessFlags dst_access) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;
    barrier.srcAccessMask = src_access;
    barrier.dstAccessMask = dst_access;

    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

VkShaderModule VulkanContext::CreateShaderModule(const std::vector<uint32_t>& spirv) const {
    if (spirv.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = spirv.size() * sizeof(uint32_t);
    ci.pCode = spirv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &ci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

}  // namespace md::renderer
