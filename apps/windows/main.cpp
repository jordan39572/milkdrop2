#include "apps/windows/vj_deck.h"
#include "engine/audio/beat_analyzer.h"
#include "engine/audio/synthetic_audio_source.h"
#include "engine/audio/wasapi_loopback.h"
#include "engine/preset/milk_preset.h"
#include "engine/preset/preset_library.h"
#include "engine/renderer/milkdrop_renderer.h"
#include "engine/renderer/vulkan_context.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

namespace {

void CheckImGuiVkResult(VkResult err) {
    if (err != VK_SUCCESS) {
        std::cerr << "[ImGui Vulkan] Error code: " << static_cast<int>(err) << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool smoke_test = false;
    bool force_synth = false;
    int smoke_frames = 30;
    std::filesystem::path explicit_presets_dir;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--smoke-test") == 0) {
            smoke_test = true;
            force_synth = true;
        } else if (std::strcmp(argv[i], "--synth") == 0) {
            force_synth = true;
        } else if (std::strcmp(argv[i], "--presets") == 0 && i + 1 < argc) {
            explicit_presets_dir = argv[++i];
        }
    }

    const std::filesystem::path exe_dir =
        (argc > 0 && argv[0]) ? std::filesystem::weakly_canonical(argv[0]).parent_path()
                              : std::filesystem::current_path();

    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS)) {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << "\n";
        return 1;
    }

    const SDL_WindowFlags win_flags = SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
    SDL_Window* window = SDL_CreateWindow("MilkDrop Next — Vulkan HDR Visualizer", 1280, 720, win_flags);
    if (!window) {
        std::cerr << "SDL_CreateWindow failed: " << SDL_GetError() << "\n";
        SDL_Quit();
        return 1;
    }

    Uint32 ext_count = 0;
    const char* const* sdl_exts = SDL_Vulkan_GetInstanceExtensions(&ext_count);
    if (!sdl_exts || ext_count == 0) {
        std::cerr << "SDL_Vulkan_GetInstanceExtensions failed: " << SDL_GetError() << "\n";
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }
    std::vector<const char*> instance_exts(sdl_exts, sdl_exts + ext_count);

    int fb_w = 1280, fb_h = 720;
    SDL_GetWindowSizeInPixels(window, &fb_w, &fb_h);

    md::renderer::VulkanContext vk_ctx;
    auto surface_factory = [window](VkInstance inst) -> VkSurfaceKHR {
        VkSurfaceKHR surf = VK_NULL_HANDLE;
        if (!SDL_Vulkan_CreateSurface(window, inst, nullptr, &surf)) {
            std::cerr << "SDL_Vulkan_CreateSurface failed: " << SDL_GetError() << "\n";
            return VK_NULL_HANDLE;
        }
        return surf;
    };

    if (!vk_ctx.Init(instance_exts, surface_factory, static_cast<uint32_t>(fb_w), static_cast<uint32_t>(fb_h), true)) {
        std::cerr << "VulkanContext::Init failed: " << vk_ctx.LastError() << "\n";
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    const auto detected_tier = vk_ctx.DetectedQualityTier();
    std::cout << "[MilkDrop Next] GPU: " << vk_ctx.DeviceName()
              << " | Auto Quality Tier: " << md::renderer::GetQualityProfile(detected_tier).name << "\n";

    md::renderer::MilkDropRenderer renderer(vk_ctx);
    if (!renderer.Init(detected_tier)) {
        std::cerr << "MilkDropRenderer::Init failed: " << renderer.LastError() << "\n";
        vk_ctx.Shutdown();
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    // Auto-discover .milk presets & Textures/ directories
    md::preset::PresetLibrary library;
    const size_t found_presets = library.AutoDiscover(exe_dir, explicit_presets_dir);
    renderer.SetTextureSearchDirs(library.TextureSearchDirs());
    std::cout << "[MilkDrop Next] Discovered " << found_presets << " .milk presets"
              << (library.ActiveRoot().empty() ? "" : (" in " + library.ActiveRoot().string()))
              << " | Indexed disk textures: " << renderer.IndexedTextureCount() << "\n";

    // Initialize Dear ImGui (SDL3 + Vulkan via volk)
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    md::app::VjDeckUI::ApplyTheme();

    ImGui_ImplSDL3_InitForVulkan(window);

    ImGui_ImplVulkan_InitInfo init_info{};
    init_info.ApiVersion = vk_ctx.ApiVersion();
    init_info.Instance = vk_ctx.Instance();
    init_info.PhysicalDevice = vk_ctx.PhysicalDevice();
    init_info.Device = vk_ctx.Device();
    init_info.QueueFamily = vk_ctx.GraphicsQueueFamily();
    init_info.Queue = vk_ctx.GraphicsQueue();
    init_info.DescriptorPoolSize = 32;
    init_info.MinImageCount = std::max(2u, vk_ctx.SwapchainImageCount());
    init_info.ImageCount = vk_ctx.SwapchainImageCount();
    init_info.PipelineInfoMain.RenderPass = vk_ctx.SwapchainRenderPass();
    init_info.PipelineInfoMain.Subpass = 0;
    init_info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    init_info.CheckVkResultFn = CheckImGuiVkResult;

    if (!ImGui_ImplVulkan_Init(&init_info)) {
        std::cerr << "ImGui_ImplVulkan_Init failed.\n";
        renderer.Shutdown();
        vk_ctx.Shutdown();
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    // Audio sources & Dual-Path Beat Analyzer
    md::audio::WasapiLoopbackSource wasapi(48000);
    md::audio::SyntheticAudioSource synth(48000);
    md::audio::BeatAnalyzer analyzer(48000);
    md::audio::ReactivityConfig reactivity{};
    md::app::VjDeckUI vj_ui;
    md::app::VjDeckState ui_state{};
    ui_state.requested_tier = detected_tier;
    ui_state.audio_mode = force_synth ? md::app::AudioSourceMode::SyntheticGenerator
                                      : md::app::AudioSourceMode::WasapiLoopback;
    if (!library.ActiveRoot().empty()) {
        std::snprintf(ui_state.folder_buf, sizeof(ui_state.folder_buf), "%s", library.ActiveRoot().string().c_str());
    }
    ui_state.filtered_indices = library.Filter("All", "");
    ui_state.filter_dirty = false;

    std::mt19937 rng{std::random_device{}()};
    float time_since_preset_switch = 0.0f;

    auto load_preset_by_index = [&](int idx, float blend_override = -1.0f) {
        if (idx < 0 || static_cast<size_t>(idx) >= library.Entries().size()) return;
        const auto& entry = library.Entries()[static_cast<size_t>(idx)];
        md::preset::MilkPreset preset;
        std::string err;
        if (md::preset::LoadMilkPresetFromFile(entry.full_path, preset, &err)) {
            if (renderer.LoadMilkPreset(preset, blend_override)) {
                ui_state.selected_preset_idx = idx;
                time_since_preset_switch = 0.0f;
            }
        } else {
            std::cerr << "[Preset Load Error] " << err << "\n";
        }
    };

    auto pick_initial_preset = [&]() {
        if (library.Entries().empty()) return;
        // Pick a vibrant initial preset (skip "! Transition" black-fade helpers if possible)
        for (size_t i = 0; i < library.Entries().size(); ++i) {
            if (library.Entries()[i].category != "! Transition") {
                load_preset_by_index(static_cast<int>(i), 0.0f);
                return;
            }
        }
        load_preset_by_index(0, 0.0f);
    };
    pick_initial_preset();

    md::audio::IAudioSource* active_source = nullptr;
    auto activate_audio = [&](md::app::AudioSourceMode mode) {
        if (active_source) active_source->Stop();
        if (mode == md::app::AudioSourceMode::WasapiLoopback) {
            wasapi.Start();
            active_source = &wasapi;
        } else {
            synth.Start();
            active_source = &synth;
        }
        ui_state.audio_mode = mode;
    };
    activate_audio(ui_state.audio_mode);

    std::vector<float> audio_l(4096);
    std::vector<float> audio_r(4096);

    bool running = true;
    bool fullscreen = false;
    bool dragging = false;
    glm::vec2 last_drag_uv(0.5f, 0.5f);
    bool need_swapchain_recreate = false;
    int rendered_frames = 0;

    auto prev_time = std::chrono::steady_clock::now();

    auto step_preset = [&](int delta, bool random_pick) {
        if (ui_state.filtered_indices.empty()) {
            if (random_pick) renderer.RandomScene();
            else if (delta > 0) renderer.NextScene();
            else renderer.PrevScene();
            return;
        }
        if (random_pick) {
            std::uniform_int_distribution<size_t> d(0, ui_state.filtered_indices.size() - 1);
            load_preset_by_index(static_cast<int>(ui_state.filtered_indices[d(rng)]));
            return;
        }
        int pos = -1;
        for (size_t i = 0; i < ui_state.filtered_indices.size(); ++i) {
            if (static_cast<int>(ui_state.filtered_indices[i]) == ui_state.selected_preset_idx) {
                pos = static_cast<int>(i);
                break;
            }
        }
        const int n = static_cast<int>(ui_state.filtered_indices.size());
        pos = (pos < 0) ? 0 : ((pos + delta) % n + n) % n;
        load_preset_by_index(static_cast<int>(ui_state.filtered_indices[static_cast<size_t>(pos)]));
    };

    while (running) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            ImGui_ImplSDL3_ProcessEvent(&ev);

            if (ev.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (ev.type == SDL_EVENT_WINDOW_RESIZED || ev.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED) {
                need_swapchain_recreate = true;
            } else if (ev.type == SDL_EVENT_KEY_DOWN && !ev.key.repeat) {
                const SDL_Keycode key = ev.key.key;
                if (key == SDLK_ESCAPE) {
                    running = false;
                } else if (key == SDLK_TAB || (!io.WantCaptureKeyboard && (key == SDLK_M || key == SDLK_F1))) {
                    ui_state.visible = !ui_state.visible;
                } else if (key == SDLK_F11 || (key == SDLK_RETURN && (ev.key.mod & SDL_KMOD_ALT))) {
                    fullscreen = !fullscreen;
                    SDL_SetWindowFullscreen(window, fullscreen);
                } else if (!io.WantCaptureKeyboard) {
                    if (key == SDLK_SPACE || key == SDLK_RIGHT || key == SDLK_N) {
                        step_preset(+1, false);
                    } else if (key == SDLK_BACKSPACE || key == SDLK_LEFT || key == SDLK_P) {
                        step_preset(-1, false);
                    } else if (key == SDLK_R) {
                        step_preset(0, true);
                    } else if (key == SDLK_L || key == SDLK_SCROLLLOCK) {
                        ui_state.preset_locked = !ui_state.preset_locked;
                    } else if (key == SDLK_1) {
                        ui_state.requested_tier = md::renderer::QualityTier::Integrated;
                        ui_state.quality_tier_changed = true;
                    } else if (key == SDLK_2) {
                        ui_state.requested_tier = md::renderer::QualityTier::Balanced;
                        ui_state.quality_tier_changed = true;
                    } else if (key == SDLK_3) {
                        ui_state.requested_tier = md::renderer::QualityTier::High;
                        ui_state.quality_tier_changed = true;
                    } else if (key == SDLK_4) {
                        ui_state.requested_tier = md::renderer::QualityTier::Ultra;
                        ui_state.quality_tier_changed = true;
                    }
                }
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN && ev.button.button == SDL_BUTTON_LEFT && !io.WantCaptureMouse) {
                dragging = true;
                int w = 1, h = 1;
                SDL_GetWindowSize(window, &w, &h);
                last_drag_uv = {ev.button.x / std::max(w, 1), ev.button.y / std::max(h, 1)};
                renderer.AddWarpImpulse(last_drag_uv, {0.015f, -0.015f}, 0.16f);
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_UP && ev.button.button == SDL_BUTTON_LEFT) {
                dragging = false;
            } else if (ev.type == SDL_EVENT_MOUSE_MOTION && dragging && !io.WantCaptureMouse) {
                int w = 1, h = 1;
                SDL_GetWindowSize(window, &w, &h);
                const glm::vec2 uv(ev.motion.x / std::max(w, 1), ev.motion.y / std::max(h, 1));
                renderer.AddWarpImpulse(uv, uv - last_drag_uv, 0.14f);
                last_drag_uv = uv;
            }
        }

        // Process VJ Deck actions
        if (ui_state.rescan_requested) {
            ui_state.rescan_requested = false;
            library.ScanDirectory(ui_state.folder_buf);
            renderer.SetTextureSearchDirs(library.TextureSearchDirs());
            ui_state.selected_category_idx = 0;
            ui_state.selected_preset_idx = -1;
            ui_state.filter_dirty = true;
            ui_state.filtered_indices = library.Filter("All", ui_state.search_buf);
            if (!library.Entries().empty()) pick_initial_preset();
        }
        if (ui_state.switch_to_showcase_requested) {
            ui_state.switch_to_showcase_requested = false;
            renderer.ClearMilkPreset();
        }
        if (ui_state.load_preset_idx >= 0) {
            const int target = ui_state.load_preset_idx;
            ui_state.load_preset_idx = -1;
            load_preset_by_index(target);
        }
        if (ui_state.audio_mode_changed) {
            ui_state.audio_mode_changed = false;
            activate_audio(ui_state.audio_mode);
        }
        if (ui_state.quality_tier_changed) {
            ui_state.quality_tier_changed = false;
            renderer.SetQualityTier(ui_state.requested_tier);
        }
        if (ui_state.vsync_changed) {
            ui_state.vsync_changed = false;
            need_swapchain_recreate = true;
        }

        if (need_swapchain_recreate) {
            SDL_GetWindowSizeInPixels(window, &fb_w, &fb_h);
            if (fb_w > 0 && fb_h > 0) {
                if (vk_ctx.RecreateSwapchain(static_cast<uint32_t>(fb_w), static_cast<uint32_t>(fb_h), ui_state.vsync)) {
                    ImGui_ImplVulkan_SetMinImageCount(std::max(2u, vk_ctx.SwapchainImageCount()));
                    ImGui_ImplVulkan_PipelineInfo pinfo{};
                    pinfo.RenderPass = vk_ctx.SwapchainRenderPass();
                    pinfo.Subpass = 0;
                    pinfo.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
                    ImGui_ImplVulkan_CreateMainPipeline(&pinfo);
                    renderer.OnSwapchainRecreated();
                    need_swapchain_recreate = false;
                }
            } else {
                SDL_Delay(16);
                continue;
            }
        }

        const auto now = std::chrono::steady_clock::now();
        const float dt = std::clamp(std::chrono::duration<float>(now - prev_time).count(), 0.001f, 0.1f);
        prev_time = now;
        time_since_preset_switch += dt;
        ui_state.frame_ms = ui_state.frame_ms * 0.90f + (dt * 1000.0f) * 0.10f;
        ui_state.fps = 1000.0f / std::max(ui_state.frame_ms, 0.1f);

        size_t pulled = 0;
        if (smoke_test) {
            pulled = 800;
            synth.RenderFrames(audio_l.data(), audio_r.data(), pulled);
        } else if (active_source) {
            pulled = active_source->PullStereo(audio_l.data(), audio_r.data(), audio_l.size());
        }
        const auto& audio_frame = analyzer.Process(audio_l.data(), audio_r.data(), pulled, dt, reactivity);

        // Musical Drop / Phrase-synced Auto-Advance!
        if (ui_state.auto_advance_presets && !ui_state.preset_locked && !ui_state.filtered_indices.empty()) {
            if ((audio_frame.is_drop > 0.85f && time_since_preset_switch > 6.0f) ||
                (time_since_preset_switch > 22.0f && audio_frame.bar_phase < 0.05f)) {
                step_preset(0, true);
            }
        }

        ui_state.active_audio_name = active_source ? active_source->Name() : "None";
        ui_state.audio_error = (ui_state.audio_mode == md::app::AudioSourceMode::WasapiLoopback)
                                   ? wasapi.LastError()
                                   : "";

        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        vj_ui.Draw(ui_state, vk_ctx, renderer, library, audio_frame, reactivity, synth, analyzer.StemBackendName());

        ImGui::Render();
        ImDrawData* draw_data = ImGui::GetDrawData();

        const bool presented = renderer.RenderFrame(audio_frame, dt, [&](VkCommandBuffer cmd) {
            ImGui_ImplVulkan_RenderDrawData(draw_data, cmd);
        });
        if (!presented) need_swapchain_recreate = true;

        ++rendered_frames;
        if (smoke_test) {
            // Halfway through smoke test, crossfade to a second real .milk preset!
            if (rendered_frames == smoke_frames / 2 && library.Entries().size() > 1) {
                step_preset(+1, false);
            }
            if (rendered_frames >= smoke_frames) {
                std::cout << "[Smoke Test] Rendered " << rendered_frames
                          << " frames | Active preset: "
                          << (renderer.PresetStatus().active ? renderer.PresetStatus().name : "Showcase")
                          << " | EEL=" << (renderer.PresetStatus().eel_ok ? "OK" : "WARN")
                          << " | WarpHLSL=" << (renderer.PresetStatus().custom_warp_ok ? "OK" : "MD1/FB")
                          << " | CompHLSL=" << (renderer.PresetStatus().custom_comp_ok ? "OK" : "MD1/FB")
                          << "\n";
                running = false;
            }
        }
    }

    if (active_source) active_source->Stop();
    vk_ctx.WaitIdle();
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    renderer.Shutdown();
    vk_ctx.Shutdown();
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
