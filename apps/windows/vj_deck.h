#pragma once

#include "engine/audio/beat_analyzer.h"
#include "engine/audio/synthetic_audio_source.h"
#include "engine/preset/preset_library.h"
#include "engine/renderer/milkdrop_renderer.h"
#include "engine/renderer/vulkan_context.h"

#include <string>
#include <vector>

namespace md::app {

enum class AudioSourceMode : int {
    WasapiLoopback = 0,
    SyntheticGenerator = 1
};

struct VjDeckState {
    bool visible = true;
    bool show_compact_hud = true;
    AudioSourceMode audio_mode = AudioSourceMode::WasapiLoopback;
    bool vsync = true;
    bool vsync_changed = false;
    bool audio_mode_changed = false;
    bool quality_tier_changed = false;
    md::renderer::QualityTier requested_tier = md::renderer::QualityTier::Balanced;

    // Preset browser state
    bool preset_locked = false;
    bool auto_advance_presets = false;
    bool rescan_requested = false;
    bool switch_to_showcase_requested = false;
    int selected_preset_idx = -1;       // Index into PresetLibrary::Entries()
    int load_preset_idx = -1;           // Pending load request (-1 = none)
    int selected_category_idx = 0;      // Index into PresetLibrary::Categories()
    char search_buf[128]{};
    char folder_buf[512]{};
    bool filter_dirty = true;
    std::vector<size_t> filtered_indices;

    float fps = 60.0f;
    float frame_ms = 16.6f;
    std::string active_audio_name;
    std::string audio_error;
};

class VjDeckUI {
public:
    static void ApplyTheme();

    void Draw(VjDeckState& state,
              const md::renderer::VulkanContext& ctx,
              md::renderer::MilkDropRenderer& renderer,
              const md::preset::PresetLibrary& library,
              const md::audio::AudioFrame& audio,
              md::audio::ReactivityConfig& reactivity,
              md::audio::SyntheticAudioSource& synth,
              const char* stem_backend_name);
};

}  // namespace md::app
