#include "apps/windows/vj_deck.h"

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cstdio>

namespace md::app {

void VjDeckUI::ApplyTheme() {
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 8.0f;
    style.FrameRounding = 5.0f;
    style.GrabRounding = 4.0f;
    style.PopupRounding = 6.0f;
    style.ScrollbarRounding = 6.0f;
    style.WindowPadding = ImVec2(12.0f, 10.0f);
    style.FramePadding = ImVec2(7.0f, 4.0f);
    style.ItemSpacing = ImVec2(8.0f, 5.0f);

    ImVec4* c = style.Colors;
    c[ImGuiCol_WindowBg] = ImVec4(0.05f, 0.06f, 0.09f, 0.86f);
    c[ImGuiCol_ChildBg] = ImVec4(0.08f, 0.09f, 0.13f, 0.72f);
    c[ImGuiCol_Border] = ImVec4(0.24f, 0.48f, 0.72f, 0.42f);
    c[ImGuiCol_FrameBg] = ImVec4(0.11f, 0.14f, 0.20f, 0.85f);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.18f, 0.25f, 0.36f, 0.90f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.22f, 0.35f, 0.52f, 1.00f);
    c[ImGuiCol_TitleBg] = ImVec4(0.06f, 0.08f, 0.14f, 0.92f);
    c[ImGuiCol_TitleBgActive] = ImVec4(0.10f, 0.18f, 0.32f, 0.95f);
    c[ImGuiCol_SliderGrab] = ImVec4(0.28f, 0.78f, 1.00f, 0.92f);
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.48f, 0.90f, 1.00f, 1.00f);
    c[ImGuiCol_Button] = ImVec4(0.16f, 0.32f, 0.54f, 0.85f);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.24f, 0.48f, 0.78f, 0.95f);
    c[ImGuiCol_ButtonActive] = ImVec4(0.32f, 0.62f, 0.95f, 1.00f);
    c[ImGuiCol_Header] = ImVec4(0.16f, 0.32f, 0.52f, 0.75f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.24f, 0.48f, 0.75f, 0.85f);
    c[ImGuiCol_PlotHistogram] = ImVec4(0.26f, 0.82f, 1.00f, 0.95f);
    c[ImGuiCol_PlotLines] = ImVec4(0.95f, 0.42f, 0.88f, 1.00f);
}

void VjDeckUI::Draw(VjDeckState& state,
                    const md::renderer::VulkanContext& ctx,
                    md::renderer::MilkDropRenderer& renderer,
                    const md::preset::PresetLibrary& library,
                    const md::audio::AudioFrame& audio,
                    md::audio::ReactivityConfig& reactivity,
                    md::audio::SyntheticAudioSource& synth,
                    const char* stem_backend_name) {
    const auto& pstatus = renderer.PresetStatus();

    // Subtle corner status pill when VJ Deck is hidden
    if (!state.visible) {
        if (state.show_compact_hud) {
            ImGui::SetNextWindowPos(ImVec2(14.0f, 14.0f), ImGuiCond_Always);
            ImGui::SetNextWindowBgAlpha(0.58f);
            ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                     ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                     ImGuiWindowFlags_NoNav;
            if (ImGui::Begin("##CompactHud", nullptr, flags)) {
                const char* active_label = pstatus.active ? pstatus.name.c_str()
                                                          : md::renderer::ShowcaseSceneName(renderer.CurrentScene());
                ImGui::Text("%s | %.0f FPS | %.0f BPM %s| [Tab] VJ Deck | [Space] Next | [R] Random",
                            active_label, state.fps, audio.bpm,
                            state.preset_locked ? "[LOCK] " : "");
            }
            ImGui::End();
        }
        return;
    }

    ImGui::SetNextWindowPos(ImVec2(16.0f, 16.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(445.0f, 690.0f), ImGuiCond_FirstUseEver);

    if (!ImGui::Begin("MilkDrop Next — Live VJ Deck  [Tab to hide]", &state.visible)) {
        ImGui::End();
        return;
    }

    // -------------------------------------------------------------------------
    // 1. Performance, GPU & Quality Tier Switcher
    // -------------------------------------------------------------------------
    const auto& prof = renderer.CurrentProfile();
    ImGui::TextColored(ImVec4(0.45f, 0.88f, 1.0f, 1.0f), "%.1f FPS (%.2f ms)", state.fps, state.frame_ms);
    ImGui::SameLine();
    ImGui::TextDisabled("| %s", ctx.DeviceName().c_str());

    const char* tier_names[4] = {
        "Integrated / Performance",
        "Balanced",
        "High",
        "Ultra (High-End)"
    };
    int tier_idx = static_cast<int>(renderer.CurrentQualityTier());
    ImGui::SetNextItemWidth(220.0f);
    if (ImGui::Combo("Quality Tier", &tier_idx, tier_names, 4)) {
        state.requested_tier = static_cast<md::renderer::QualityTier>(tier_idx);
        state.quality_tier_changed = true;
    }
    ImGui::SameLine();
    if (ImGui::Checkbox("VSync", &state.vsync)) {
        state.vsync_changed = true;
    }
    ImGui::TextDisabled("HDR16F %ux%u | Warp %ux%u | Blur %u | Disk Tex: %zu",
                        renderer.FeedbackWidth(), renderer.FeedbackHeight(),
                        prof.mesh_x, prof.mesh_y, prof.blur_levels,
                        renderer.IndexedTextureCount());

    ImGui::Separator();

    // -------------------------------------------------------------------------
    // Tabbed Workspace: Presets | Audio & Stems | Post-FX
    // -------------------------------------------------------------------------
    if (ImGui::BeginTabBar("VjDeckTabs")) {
        // =====================================================================
        // TAB 1: .MILK PRESET BROWSER (handles 9,795+ presets cleanly!)
        // =====================================================================
        if (ImGui::BeginTabItem("Presets (.milk)")) {
            auto& fx = renderer.PostFx();

            // Active Preset Status & Badges
            if (pstatus.active) {
                ImGui::TextWrapped("%s", pstatus.name.c_str());
                auto badge = [](const char* text, ImVec4 col) {
                    ImGui::TextColored(col, "[%s]", text);
                    ImGui::SameLine();
                };
                badge(pstatus.eel_ok ? "EEL OK" : "EEL WARN",
                      pstatus.eel_ok ? ImVec4(0.35f, 0.95f, 0.55f, 1.0f) : ImVec4(1.0f, 0.72f, 0.25f, 1.0f));
                badge(pstatus.warp_used_fallback ? "WARP FALLBACK"
                                                 : (pstatus.custom_warp_ok ? "WARP HLSL" : "WARP MD1"),
                      pstatus.warp_used_fallback ? ImVec4(1.0f, 0.55f, 0.25f, 1.0f) : ImVec4(0.38f, 0.85f, 1.0f, 1.0f));
                badge(pstatus.comp_used_fallback ? "COMP FALLBACK"
                                                 : (pstatus.custom_comp_ok ? "COMP HLSL" : "COMP MD1"),
                      pstatus.comp_used_fallback ? ImVec4(1.0f, 0.55f, 0.25f, 1.0f) : ImVec4(0.38f, 0.85f, 1.0f, 1.0f));
                if (pstatus.disk_textures_bound > 0) {
                    char tbuf[32];
                    std::snprintf(tbuf, sizeof(tbuf), "TEX:%zu", pstatus.disk_textures_bound);
                    badge(tbuf, ImVec4(0.85f, 0.55f, 1.0f, 1.0f));
                }
                ImGui::NewLine();
                if (pstatus.blend_progress < 0.999f) {
                    ImGui::ProgressBar(pstatus.blend_progress, ImVec2(-1.0f, 6.0f), "");
                }
                if (!pstatus.diagnostics.empty()) {
                    if (ImGui::TreeNode("Shader / EEL Diagnostics")) {
                        ImGui::TextWrapped("%s", pstatus.diagnostics.c_str());
                        ImGui::TreePop();
                    }
                }
            } else {
                ImGui::TextColored(ImVec4(0.85f, 0.75f, 0.35f, 1.0f),
                                   "Built-in Showcase Mode: %s",
                                   md::renderer::ShowcaseSceneName(renderer.CurrentScene()));
            }

            // Quick transport & crossfade controls
            if (ImGui::Button("Prev [Bksp]") && !state.filtered_indices.empty()) {
                int pos = 0;
                for (size_t i = 0; i < state.filtered_indices.size(); ++i) {
                    if (static_cast<int>(state.filtered_indices[i]) == state.selected_preset_idx) { pos = static_cast<int>(i); break; }
                }
                pos = (pos - 1 + static_cast<int>(state.filtered_indices.size())) % static_cast<int>(state.filtered_indices.size());
                state.load_preset_idx = static_cast<int>(state.filtered_indices[pos]);
            }
            ImGui::SameLine();
            if (ImGui::Button("Next [Space]") && !state.filtered_indices.empty()) {
                int pos = -1;
                for (size_t i = 0; i < state.filtered_indices.size(); ++i) {
                    if (static_cast<int>(state.filtered_indices[i]) == state.selected_preset_idx) { pos = static_cast<int>(i); break; }
                }
                pos = (pos + 1) % static_cast<int>(state.filtered_indices.size());
                state.load_preset_idx = static_cast<int>(state.filtered_indices[pos]);
            }
            ImGui::SameLine();
            if (ImGui::Button("Random [R]") && !state.filtered_indices.empty()) {
                static uint32_t rng = 0x20261226u;
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                state.load_preset_idx = static_cast<int>(state.filtered_indices[rng % state.filtered_indices.size()]);
            }
            ImGui::SameLine();
            if (ImGui::Button("Showcase")) {
                state.switch_to_showcase_requested = true;
            }

            ImGui::SetNextItemWidth(160.0f);
            ImGui::SliderFloat("Blend (s)", &fx.blend_duration, 0.0f, 5.0f, "%.1fs");
            ImGui::SameLine();
            ImGui::Checkbox("Lock [L]", &state.preset_locked);
            ImGui::SameLine();
            ImGui::Checkbox("Auto-Drop", &state.auto_advance_presets);

            ImGui::Separator();

            // Folder path & rescan
            ImGui::SetNextItemWidth(-76.0f);
            if (ImGui::InputText("##Folder", state.folder_buf, sizeof(state.folder_buf), ImGuiInputTextFlags_EnterReturnsTrue)) {
                state.rescan_requested = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Rescan", ImVec2(-1.0f, 0.0f))) {
                state.rescan_requested = true;
            }

            // Category dropdown & search filter
            const auto& cats = library.Categories();
            if (!cats.empty()) {
                state.selected_category_idx = std::clamp(state.selected_category_idx, 0, static_cast<int>(cats.size()) - 1);
                ImGui::SetNextItemWidth(155.0f);
                if (ImGui::BeginCombo("##Cat", cats[state.selected_category_idx].c_str())) {
                    for (int i = 0; i < static_cast<int>(cats.size()); ++i) {
                        const bool sel = (i == state.selected_category_idx);
                        if (ImGui::Selectable(cats[i].c_str(), sel)) {
                            state.selected_category_idx = i;
                            state.filter_dirty = true;
                        }
                        if (sel) ImGui::SetItemDefaultFocus();
                    }
                    ImGui::EndCombo();
                }
                ImGui::SameLine();
            }
            ImGui::SetNextItemWidth(-1.0f);
            if (ImGui::InputTextWithHint("##Search", "Search presets...", state.search_buf, sizeof(state.search_buf))) {
                state.filter_dirty = true;
            }

            if (state.filter_dirty) {
                const std::string cat = (!cats.empty()) ? cats[state.selected_category_idx] : "All";
                state.filtered_indices = library.Filter(cat, state.search_buf);
                state.filter_dirty = false;
            }

            ImGui::TextDisabled("Showing %zu of %zu presets", state.filtered_indices.size(), library.Entries().size());

            // Virtualized list (smooth 60+ FPS with 10,000+ presets!)
            const auto& entries = library.Entries();
            if (ImGui::BeginChild("PresetListChild", ImVec2(0.0f, -24.0f), ImGuiChildFlags_Borders)) {
                ImGuiListClipper clipper;
                clipper.Begin(static_cast<int>(state.filtered_indices.size()));
                while (clipper.Step()) {
                    for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
                        const size_t idx = state.filtered_indices[static_cast<size_t>(row)];
                        const bool is_sel = (static_cast<int>(idx) == state.selected_preset_idx && pstatus.active);
                        ImGui::PushID(static_cast<int>(idx));
                        if (ImGui::Selectable(entries[idx].display_path.c_str(), is_sel)) {
                            state.load_preset_idx = static_cast<int>(idx);
                        }
                        ImGui::PopID();
                    }
                }
            }
            ImGui::EndChild();

            ImGui::EndTabItem();
        }

        // =====================================================================
        // TAB 2: AUDIO SOURCE, MUSICAL BRAIN & STEM FADERS
        // =====================================================================
        if (ImGui::BeginTabItem("Audio & Stems")) {
            int mode = static_cast<int>(state.audio_mode);
            if (ImGui::RadioButton("Windows System Audio (WASAPI)", &mode, 0)) {
                state.audio_mode = AudioSourceMode::WasapiLoopback;
                state.audio_mode_changed = true;
            }
            ImGui::SameLine();
            if (ImGui::RadioButton("Synthetic Beats", &mode, 1)) {
                state.audio_mode = AudioSourceMode::SyntheticGenerator;
                state.audio_mode_changed = true;
            }

            ImGui::TextDisabled("Active: %s", state.active_audio_name.c_str());
            if (!state.audio_error.empty()) {
                ImGui::TextColored(ImVec4(1.0f, 0.45f, 0.35f, 1.0f), "%s", state.audio_error.c_str());
            } else if (state.audio_mode == AudioSourceMode::WasapiLoopback && audio.rms < 0.003f) {
                ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.35f, 1.0f), "No system audio — play music or ");
                ImGui::SameLine();
                if (ImGui::SmallButton("Use Synth Beats")) {
                    state.audio_mode = AudioSourceMode::SyntheticGenerator;
                    state.audio_mode_changed = true;
                }
            }

            if (state.audio_mode == AudioSourceMode::SyntheticGenerator) {
                const char* grooves[3] = {
                    "EDM 128 BPM (Buildup -> Drop)",
                    "Trap 808 90 BPM (Sub + Vocal)",
                    "Ambient Dynamic (Quiet Stereo)"
                };
                int g = static_cast<int>(synth.Groove());
                if (ImGui::Combo("Test Groove", &g, grooves, 3)) {
                    synth.SetGroove(static_cast<md::audio::SynthGroove>(g));
                    if (g == 0) synth.SetBpm(128.0f);
                    else if (g == 1) synth.SetBpm(90.0f);
                    else synth.SetBpm(96.0f);
                }
                float sbpm = synth.Bpm();
                if (ImGui::SliderFloat("Synth BPM", &sbpm, 70.0f, 175.0f, "%.0f BPM")) synth.SetBpm(sbpm);
                float sgain = synth.MasterGain();
                if (ImGui::SliderFloat("Synth Gain", &sgain, 0.1f, 1.25f, "%.2f")) synth.SetMasterGain(sgain);
                if (ImGui::Button("TRIGGER DROP NOW", ImVec2(-1.0f, 26.0f))) synth.TriggerManualDrop();
            }

            ImGui::Separator();

            ImGui::Text("BPM: %.1f (conf %.0f%%) | Crest: %.2f | Width: %.0f%%",
                        audio.bpm, audio.bpm_confidence * 100.0f, audio.crest_factor, audio.stereo_width * 100.0f);
            if (audio.is_drop > 0.15f) {
                ImGui::SameLine();
                ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.25f, 1.0f), " DROP!");
            } else if (audio.buildup > 0.35f) {
                ImGui::SameLine();
                ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.25f, 1.0f), " BUILDUP");
            }
            ImGui::ProgressBar(audio.bar_phase, ImVec2(-1.0f, 9.0f), "");

            auto meter = [](const char* label, float val, float max_v, ImVec4 col) {
                ImGui::PushStyleColor(ImGuiCol_PlotHistogram, col);
                char overlay[32];
                std::snprintf(overlay, sizeof(overlay), "%s %.2f", label, val);
                ImGui::ProgressBar(std::clamp(val / max_v, 0.0f, 1.0f), ImVec2(-1.0f, 15.0f), overlay);
                ImGui::PopStyleColor();
            };

            ImGui::Columns(2, "meters_cols", false);
            meter("Kick", audio.kick_env, 1.5f, ImVec4(1.0f, 0.28f, 0.42f, 1.0f));
            meter("Snare", audio.snare_env, 1.5f, ImVec4(1.0f, 0.72f, 0.22f, 1.0f));
            meter("Groove", audio.groove_env, 1.5f, ImVec4(0.95f, 0.42f, 0.92f, 1.0f));
            meter("Legacy Bass", audio.bass, 4.0f, ImVec4(0.75f, 0.35f, 1.0f, 1.0f));
            ImGui::NextColumn();
            meter("Drums", audio.stems.drums, 2.5f, ImVec4(1.0f, 0.38f, 0.32f, 1.0f));
            meter("Bass", audio.stems.bass, 2.5f, ImVec4(0.55f, 0.42f, 1.0f, 1.0f));
            meter("Vocals", audio.stems.vocals, 2.5f, ImVec4(0.28f, 0.88f, 1.0f, 1.0f));
            meter("Other", audio.stems.other, 2.5f, ImVec4(0.35f, 0.92f, 0.52f, 1.0f));
            ImGui::Columns(1);
            ImGui::TextDisabled("Stem Engine: %s", stem_backend_name);

            ImGui::PlotLines("##wave", audio.wave_l.data(), 192, 0, nullptr, -1.2f, 1.2f, ImVec2(-1.0f, 34.0f));
            std::array<float, 48> bins{};
            for (size_t i = 0; i < bins.size(); ++i) {
                const size_t idx = static_cast<size_t>(std::pow(static_cast<float>(i) / 47.0f, 2.1f) * 320.0f);
                bins[i] = audio.spec_l[std::min(idx, md::audio::AudioFrame::kSpectrumBins - 1)];
            }
            ImGui::PlotHistogram("##spec", bins.data(), static_cast<int>(bins.size()), 0, nullptr, 0.0f, 3.0f,
                                 ImVec2(-1.0f, 36.0f));

            ImGui::Separator();
            ImGui::SliderFloat("Master Punch", &reactivity.punch, 0.0f, 2.5f, "%.2f");
            ImGui::SliderFloat("Onset Sensitivity", &reactivity.sensitivity, 0.5f, 2.5f, "%.2f");
            ImGui::SliderFloat("Dynamic Expansion", &reactivity.dynamic_expansion, 0.0f, 1.5f, "%.2f");
            ImGui::Checkbox("Adaptive Genre Profiling", &reactivity.adaptive_genre_mode);
            ImGui::SliderFloat("Drums Fader", &reactivity.drums_gain, 0.0f, 2.5f, "%.2f");
            ImGui::SliderFloat("Bass Fader", &reactivity.bass_gain, 0.0f, 2.5f, "%.2f");
            ImGui::SliderFloat("Vocals Fader", &reactivity.vocals_gain, 0.0f, 2.5f, "%.2f");
            ImGui::SliderFloat("Other Fader", &reactivity.other_gain, 0.0f, 2.5f, "%.2f");

            ImGui::EndTabItem();
        }

        // =====================================================================
        // TAB 3: HDR POST-FX & SHOWCASE SCENES
        // =====================================================================
        if (ImGui::BeginTabItem("HDR Post-FX")) {
            auto& fx = renderer.PostFx();
            ImGui::SliderFloat("HDR Enhance (0=Classic)", &fx.hdr_enhance, 0.0f, 1.0f, "%.2f");
            ImGui::SliderFloat("HDR Bloom", &fx.bloom_strength, 0.0f, 2.0f, "%.2f");
            ImGui::SliderFloat("Bloom Knee", &fx.bloom_threshold, 0.1f, 2.0f, "%.2f");
            ImGui::SliderFloat("Exposure", &fx.exposure, 0.4f, 2.5f, "%.2f");
            ImGui::SliderFloat("Chromatic Punch", &fx.chromatic_punch, 0.0f, 2.5f, "%.2f");
            ImGui::SliderFloat("Warp Intensity", &fx.warp_intensity, 0.0f, 2.5f, "%.2f");
            ImGui::SliderFloat("Stem Overlays (0=Pure)", &fx.stem_overlay, 0.0f, 2.0f, "%.2f");
            ImGui::SliderFloat("Vignette", &fx.vignette, 0.0f, 0.8f, "%.2f");

            ImGui::Separator();
            ImGui::TextDisabled("Built-in Showcase Fallback:");
            const char* scene_names[5] = {
                "Neon Bass Vortex", "Kaleidoscope Hyperspace",
                "Liquid Chromatic Plasma", "Subwoofer Shockwave Grid", "Cosmic Ambient Drift"
            };
            int sc = static_cast<int>(renderer.CurrentScene());
            if (ImGui::Combo("Showcase Scene", &sc, scene_names, 5)) {
                renderer.SetScene(static_cast<md::renderer::ShowcaseScene>(sc));
                state.switch_to_showcase_requested = true;
            }
            ImGui::SliderFloat("Showcase Decay", &fx.feedback_decay, 0.88f, 0.992f, "%.3f");
            ImGui::EndTabItem();
        }

        ImGui::EndTabBar();
    }

    ImGui::TextDisabled("Drag canvas: Warp Ripple | Space/R: Next/Random | 1-4: Quality | F11: Fullscreen");
    ImGui::End();
}

}  // namespace md::app
