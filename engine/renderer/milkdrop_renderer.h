#pragma once

#include "engine/audio/beat_analyzer.h"
#include "engine/preset/eel_runtime.h"
#include "engine/preset/milk_preset.h"
#include "engine/renderer/quality_presets.h"
#include "engine/renderer/texture_manager.h"
#include "engine/renderer/vulkan_context.h"

#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace md::renderer {

enum class ShowcaseScene : int {
    NeonBassVortex = 0,
    KaleidoscopeHyperspace = 1,
    LiquidChromaticPlasma = 2,
    SubwooferShockwaveGrid = 3,
    CosmicAmbientDrift = 4,
    Count = 5
};

const char* ShowcaseSceneName(ShowcaseScene scene);

struct PostFxConfig {
    float bloom_strength = 0.52f;     // Beat-reactive HDR bloom intensity
    float bloom_threshold = 0.80f;    // HDR luminance knee
    float exposure = 1.05f;           // Filmic exposure
    float chromatic_punch = 0.65f;    // Radial RGB split on kicks & drops
    float vignette = 0.20f;           // Subtle edge framing
    float feedback_decay = 0.962f;    // Used in Showcase mode
    float warp_intensity = 1.0f;      // Warp multiplier
    float stem_overlay = 0.35f;       // Optional next-gen stem overlay on top of presets (0 = pure classic .milk)
    float hdr_enhance = 0.75f;        // Blend between pure MilkDrop output (0) and HDR Bloom + ACES (1)
    float blend_duration = 2.2f;      // Smooth preset crossfade duration in seconds
    bool auto_cycle = false;          // Auto-switch on drops / phrases
};

// Interactive warp-grid velocity impulse (driven by mouse on Windows or hands/controllers in VR!)
struct WarpImpulse {
    glm::vec2 pos{0.5f, 0.5f};
    glm::vec2 vel{0.0f, 0.0f};
    float radius = 0.14f;
    float age = 0.0f;
    float max_age = 0.55f;
};

struct ActivePresetStatus {
    bool active = false;
    std::string name;
    bool eel_ok = true;
    bool custom_warp_ok = false;
    bool custom_comp_ok = false;
    bool warp_used_fallback = false;
    bool comp_used_fallback = false;
    int warp_ps_version = 0;
    int comp_ps_version = 0;
    size_t disk_textures_bound = 0;
    float blend_progress = 1.0f;
    std::string diagnostics;
};

class MilkDropRenderer {
public:
    static constexpr uint32_t kMaxBlurLevels = 6;
    static constexpr uint32_t kMaxPrimVertices = 65536;
    static constexpr uint32_t kMaxTexShapeVertices = 16384;

    using OverlayCallback = std::function<void(VkCommandBuffer)>;

    explicit MilkDropRenderer(VulkanContext& ctx);
    ~MilkDropRenderer();

    bool Init(QualityTier initial_tier);
    void Shutdown();

    // Hot-swappable quality tier (Integrated -> Ultra) without restarting
    bool SetQualityTier(QualityTier tier);
    QualityTier CurrentQualityTier() const { return current_tier_; }
    const QualityProfile& CurrentProfile() const { return GetQualityProfile(current_tier_); }
    uint32_t FeedbackWidth() const { return fb_width_; }
    uint32_t FeedbackHeight() const { return fb_height_; }

    void SetTextureSearchDirs(const std::vector<std::filesystem::path>& dirs);
    size_t IndexedTextureCount() const { return tex_mgr_.IndexedDiskTextureCount(); }

    // Loads a .milk preset, compiling EEL2 + DX9 HLSL->SPIR-V shaders and initiating smooth crossfade.
    bool LoadMilkPreset(const md::preset::MilkPreset& preset, float blend_seconds = -1.0f);
    void ClearMilkPreset();  // Returns to built-in Showcase scenes
    bool IsPresetMode() const { return curr_preset_ != nullptr; }
    const ActivePresetStatus& PresetStatus() const { return preset_status_; }

    bool OnSwapchainRecreated();
    void AddWarpImpulse(glm::vec2 uv, glm::vec2 delta_uv, float radius = 0.14f);

    void SetScene(ShowcaseScene scene) { scene_ = scene; }
    ShowcaseScene CurrentScene() const { return scene_; }
    void NextScene();
    void PrevScene();
    void RandomScene();

    PostFxConfig& PostFx() { return post_fx_; }
    const PostFxConfig& PostFx() const { return post_fx_; }

    bool RenderFrame(const md::audio::AudioFrame& audio, float dt_seconds, const OverlayCallback& overlay_cb);

    std::string LastError() const { return last_error_; }

private:
    // Unified vertex format for BOTH Warp grid & Comp grid (matches MilkDrop HLSL PSInput!)
    struct MilkGridVertex {
        glm::vec2 pos;      // location 0: NDC [-1..1]
        glm::vec4 diffuse;  // location 1: COLOR0 (hue_shader.rgb, blend_alpha)
        glm::vec4 uv;       // location 2: TEXCOORD0 (xy = warped uv, zw = uv_orig)
        glm::vec2 rad_ang;  // location 3: TEXCOORD1 (rad, ang)
    };

    struct PrimVertex {
        glm::vec2 pos;
        glm::vec4 color;
    };

    struct TexShapeVertex {
        glm::vec2 pos;
        glm::vec2 uv;
        glm::vec4 color;
    };

    // Exact std140/cbuffer layout matching MilkHlslCompiler's MilkDropUBO (binding 0)!
    struct alignas(16) MilkDropShaderUBO {
        glm::vec4 _c[14];
        glm::vec4 _q[8];
        glm::vec4 rand_frame;
        glm::vec4 rand_preset;
        glm::vec4 ts_noise_lq;
        glm::vec4 ts_noise_lq_lite;
        glm::vec4 ts_noise_mq;
        glm::vec4 ts_noise_hq;
        glm::vec4 ts_noisevol_lq;
        glm::vec4 ts_noisevol_hq;
        glm::vec4 ts_disk[4];
        glm::vec4 md_ext[4];
        glm::mat4 rot_mat[24];
    };

    // Built-in showcase / post-FX UBO
    struct alignas(16) PostFxUBO {
        glm::vec4 time_params;     // x=time, y=dt, z=aspect, w=scene_id
        glm::vec4 legacy_audio;    // x=bass, y=mid, z=treb, w=bass_att
        glm::vec4 onset_params;    // x=kick_env, y=snare_env, z=hihat_env, w=is_drop
        glm::vec4 stem_params;     // x=drums, y=bass, z=vocals, w=other
        glm::vec4 music_params;    // x=bpm, y=beat_phase, z=bar_phase, w=buildup
        glm::vec4 stereo_params;   // x=stereo_width, y=stereo_pan, z=feedback_decay, w=warp_intensity
        glm::vec4 postfx_params;   // x=bloom_strength, y=bloom_threshold, z=exposure, w=chromatic_punch
        glm::vec4 quality_params;  // x=vignette, y=bloom_taps, z=enable_halation, w=hdr_enhance
        glm::vec4 texsize_main;    // x=fb_w, y=fb_h, z=1/fb_w, w=1/fb_h
    };

    struct BlurPushConstants {
        glm::vec4 texel_size;
    };

    struct LoadedPresetSlot {
        md::preset::MilkPreset preset;
        md::preset::PresetEelRuntime eel;
        VkPipeline warp_pipe = VK_NULL_HANDLE;
        VkPipeline warp_blend_pipe = VK_NULL_HANDLE;
        VkPipeline comp_pipe = VK_NULL_HANDLE;
        VkPipeline comp_blend_pipe = VK_NULL_HANDLE;

        // Per-slot uniform buffers & descriptor sets [frame_in_flight][ping_pong] for warp & comp
        AllocatedBuffer warp_ubo[VulkanContext::kMaxFramesInFlight]{};
        AllocatedBuffer comp_ubo[VulkanContext::kMaxFramesInFlight]{};
        VkDescriptorPool desc_pool = VK_NULL_HANDLE;
        VkDescriptorSet warp_sets[VulkanContext::kMaxFramesInFlight][2]{};
        VkDescriptorSet comp_sets[VulkanContext::kMaxFramesInFlight][2]{};

        std::array<const GpuTextureInfo*, 4> warp_disk_tex{};
        std::array<const GpuTextureInfo*, 4> comp_disk_tex{};

        glm::vec4 rand_preset{0.5f};
        glm::vec3 xlate[20]{};
        glm::vec3 rot_base[20]{};
        glm::vec3 rot_speed[20]{};
        float start_time = 0.0f;

        bool custom_warp_ok = false;
        bool custom_comp_ok = false;
        bool warp_fallback = false;
        bool comp_fallback = false;
        int highest_blur_used = 3;
        std::string diagnostics;
    };

    bool CreateOffscreenRenderPasses();
    bool CreateDescriptorInfrastructure();
    bool CreateCorePipelines();
    bool CreateQualityDependentResources();
    void DestroyQualityDependentResources();
    void DestroyCorePipelines();
    void DestroyPresetSlot(std::unique_ptr<LoadedPresetSlot>& slot);
    void UpdateCoreDescriptorSets();
    void UpdatePresetSlotDescriptorSets(LoadedPresetSlot& slot);

    VkPipeline CreateMilkPixelPipeline(const std::vector<uint32_t>& frag_spirv, bool alpha_blend);
    void FillMilkShaderUBO(MilkDropShaderUBO& out, const LoadedPresetSlot& slot,
                           const md::preset::EvaluatedFrameState& pf,
                           const md::audio::AudioFrame& audio,
                           const std::array<const GpuTextureInfo*, 4>& disk_tex,
                           float fps, float progress);

    // Preset mode geometry builders
    void BuildPresetWarpMesh(LoadedPresetSlot& curr, const md::preset::EvaluatedFrameState& curr_pf,
                             LoadedPresetSlot* old_slot, const md::preset::EvaluatedFrameState* old_pf,
                             float blend_t, float dt, uint32_t frame_idx);
    void BuildPresetForeground(LoadedPresetSlot& slot, const md::preset::EvaluatedFrameState& pf,
                               const md::audio::AudioFrame& audio, float alpha_mult,
                               float time, float fps, float progress);
    void BuildCompGrid(uint32_t frame_idx, float blend_alpha);

    // Showcase fallback builders
    void BuildShowcaseWarpMesh(const md::audio::AudioFrame& audio, float dt, uint32_t frame_idx);
    void BuildShowcasePrimitives(const md::audio::AudioFrame& audio, uint32_t frame_idx);

    void EmitRibbon(std::vector<PrimVertex>& verts, const std::vector<glm::vec2>& pts,
                    const std::vector<glm::vec4>& colors, float half_width_x, float half_width_y, bool closed);
    void EmitRing(std::vector<PrimVertex>& verts, glm::vec2 center, float radius_x, float radius_y,
                  int segments, float thickness, glm::vec4 color, float rotation = 0.0f);
    void EmitQuad(std::vector<PrimVertex>& verts, float x0, float y0, float x1, float y1, glm::vec4 color);

    VulkanContext& ctx_;
    TextureManager tex_mgr_;
    QualityTier current_tier_ = QualityTier::Balanced;
    uint32_t fb_width_ = 1280;
    uint32_t fb_height_ = 1280;
    ShowcaseScene scene_ = ShowcaseScene::NeonBassVortex;
    PostFxConfig post_fx_{};

    float anim_time_ = 0.0f;
    float scene_timer_ = 0.0f;
    uint32_t frame_counter_ = 0;
    uint32_t ping_pong_ = 0;
    std::vector<WarpImpulse> impulses_;

    // Active & crossfading .milk presets
    std::unique_ptr<LoadedPresetSlot> curr_preset_;
    std::unique_ptr<LoadedPresetSlot> old_preset_;
    float blend_elapsed_ = 0.0f;
    float blend_total_ = 0.0f;
    ActivePresetStatus preset_status_{};

    // Offscreen HDR16F render passes & targets
    VkRenderPass hdr_render_pass_ = VK_NULL_HANDLE;       // Clear -> SHADER_READ_ONLY
    AllocatedImage vs_targets_[2]{};
    VkFramebuffer vs_fbs_[2]{};
    AllocatedImage comp_target_{};                         // Intermediate HDR16F comp output for Post-FX!
    VkFramebuffer comp_fb_ = VK_NULL_HANDLE;
    AllocatedImage blur_targets_[kMaxBlurLevels]{};
    VkFramebuffer blur_fbs_[kMaxBlurLevels]{};

    // Per-frame-in-flight buffers
    AllocatedBuffer postfx_ubo_[VulkanContext::kMaxFramesInFlight]{};

    AllocatedBuffer warp_vbo_[VulkanContext::kMaxFramesInFlight]{};
    AllocatedBuffer warp_ibo_{};
    uint32_t warp_index_count_ = 0;

    AllocatedBuffer comp_vbo_[VulkanContext::kMaxFramesInFlight]{};
    AllocatedBuffer comp_ibo_{};
    uint32_t comp_index_count_ = 0;

    AllocatedBuffer prim_add_vbo_[VulkanContext::kMaxFramesInFlight]{};
    AllocatedBuffer prim_alpha_vbo_[VulkanContext::kMaxFramesInFlight]{};
    AllocatedBuffer tex_shape_add_vbo_[VulkanContext::kMaxFramesInFlight]{};
    AllocatedBuffer tex_shape_alpha_vbo_[VulkanContext::kMaxFramesInFlight]{};

    std::vector<MilkGridVertex> cpu_warp_verts_;
    std::vector<MilkGridVertex> cpu_comp_verts_;
    std::vector<PrimVertex> cpu_prim_add_;
    std::vector<PrimVertex> cpu_prim_alpha_;
    std::vector<TexShapeVertex> cpu_tex_add_;
    std::vector<TexShapeVertex> cpu_tex_alpha_;

    // Shared MilkDrop Grid Vertex Shader module (reused across all dynamic preset pipelines!)
    VkShaderModule milk_grid_vs_mod_ = VK_NULL_HANDLE;

    // Descriptors & Layouts
    VkDescriptorPool core_desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout milk_dsl_ = VK_NULL_HANDLE;       // Unified 19-binding MilkDrop HLSL layout
    VkDescriptorSetLayout showcase_warp_dsl_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout tex_shape_dsl_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout blur_dsl_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout postfx_dsl_ = VK_NULL_HANDLE;

    VkDescriptorSet showcase_warp_sets_[VulkanContext::kMaxFramesInFlight][2]{};
    VkDescriptorSet tex_shape_sets_[2]{};
    VkDescriptorSet blur_sets_[2][kMaxBlurLevels]{};
    VkDescriptorSet postfx_sets_preset_[VulkanContext::kMaxFramesInFlight]{};
    VkDescriptorSet postfx_sets_showcase_[VulkanContext::kMaxFramesInFlight][2]{};

    // Pipeline layouts & core pipelines
    VkPipelineLayout milk_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout showcase_warp_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout prim_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout tex_shape_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout blur_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout postfx_pipe_layout_ = VK_NULL_HANDLE;

    VkPipeline showcase_warp_pipeline_ = VK_NULL_HANDLE;
    VkPipeline prim_additive_pipeline_ = VK_NULL_HANDLE;
    VkPipeline prim_alpha_pipeline_ = VK_NULL_HANDLE;
    VkPipeline tex_shape_additive_pipeline_ = VK_NULL_HANDLE;
    VkPipeline tex_shape_alpha_pipeline_ = VK_NULL_HANDLE;
    VkPipeline blur_pipeline_ = VK_NULL_HANDLE;
    VkPipeline postfx_pipeline_ = VK_NULL_HANDLE;
    VkPipeline postfx_showcase_pipeline_ = VK_NULL_HANDLE;

    std::string last_error_;
};

}  // namespace md::renderer
