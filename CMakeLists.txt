cmake_minimum_required(VERSION 3.24)
project(milkdrop_next VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(FetchContent)
enable_testing()

# ------------------------------------------------------------------------------
# Dependencies via FetchContent (no external Vulkan SDK required to build)
# ------------------------------------------------------------------------------

# 1. Vulkan Headers (matches volk 1.4.350)
FetchContent_Declare(
    vulkan_headers
    GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
    GIT_TAG        v1.4.350
    GIT_SHALLOW    TRUE
)

# 2. volk (dynamic Vulkan loader for Windows vulkan-1.dll & Android libvulkan.so)
set(VOLK_INSTALL OFF CACHE BOOL "" FORCE)
if(WIN32)
    set(VOLK_STATIC_DEFINES "VK_USE_PLATFORM_WIN32_KHR" CACHE STRING "" FORCE)
elseif(ANDROID)
    set(VOLK_STATIC_DEFINES "VK_USE_PLATFORM_ANDROID_KHR" CACHE STRING "" FORCE)
endif()
FetchContent_Declare(
    volk
    GIT_REPOSITORY https://github.com/zeux/volk.git
    GIT_TAG        1.4.350
    GIT_SHALLOW    TRUE
)

# 3. GLM (math library)
set(GLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLM_BUILD_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    GIT_TAG        1.0.3
    GIT_SHALLOW    TRUE
)

# 4. SDL3 (cross-platform windowing + Vulkan surface)
set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_TESTS OFF CACHE BOOL "" FORCE)
set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SDL_AUDIO OFF CACHE BOOL "" FORCE)
set(SDL_CAMERA OFF CACHE BOOL "" FORCE)
set(SDL_HAPTIC OFF CACHE BOOL "" FORCE)
set(SDL_JOYSTICK OFF CACHE BOOL "" FORCE)
set(SDL_SENSOR OFF CACHE BOOL "" FORCE)
set(SDL_DIALOG OFF CACHE BOOL "" FORCE)
set(SDL_RENDER OFF CACHE BOOL "" FORCE)
set(SDL_OPENGL OFF CACHE BOOL "" FORCE)
set(SDL_OPENGLES OFF CACHE BOOL "" FORCE)
set(SDL_DIRECTX OFF CACHE BOOL "" FORCE)
set(SDL_VULKAN ON CACHE BOOL "" FORCE)
FetchContent_Declare(
    SDL3
    GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
    GIT_TAG        release-3.4.22
    GIT_SHALLOW    TRUE
)

# 5. Dear ImGui (Live VJ Deck UI)
FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG        v1.93.1
    GIT_SHALLOW    TRUE
)

# 6. glslang (in-process GLSL 450 & HLSL -> SPIR-V runtime shader compiler)
set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(ENABLE_HLSL ON CACHE BOOL "" FORCE)
set(ENABLE_GLSLANG_BINARIES OFF CACHE BOOL "" FORCE)
set(ENABLE_SPVREMAPPER OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
set(ALLOW_EXTERNAL_SPIRV_TOOLS OFF CACHE BOOL "" FORCE)
set(SKIP_GLSLANG_INSTALL ON CACHE BOOL "" FORCE)
FetchContent_Declare(
    glslang
    GIT_REPOSITORY https://github.com/KhronosGroup/glslang.git
    GIT_TAG        16.7.0
    GIT_SHALLOW    TRUE
)

# 7. projectm-eval (portable MIT-licensed NS-EEL2 VM for x64 + Quest ARM64)
set(PROJECTM_EVAL_FLOAT_SIZE "8" CACHE STRING "" FORCE)
set(BUILD_NS_EEL_SHIM OFF CACHE BOOL "" FORCE)
set(BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(ENABLE_PROJECTM_EVAL_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    projectm_eval
    GIT_REPOSITORY https://github.com/projectM-visualizer/projectm-eval.git
    GIT_TAG        v1.0.8
    GIT_SHALLOW    TRUE
)

# 8. stb (header-only stb_image for .milk custom disk textures: jpg/png/tga/bmp)
FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG        21866938dc8288aec83f31bb02e655a0d3847cd7
)

# 9. dr_libs (single-header public-domain WAV/MP3/FLAC decoders for BPM benchmark & audio playback)
FetchContent_Declare(
    dr_libs
    GIT_REPOSITORY https://github.com/mackron/dr_libs.git
    GIT_TAG        dfbebc36e7a17a0f9511798c1bd77d96f0e74413
)

# Make Vulkan-Headers available BEFORE volk so volk discovers TARGET Vulkan-Headers
FetchContent_MakeAvailable(vulkan_headers)
FetchContent_MakeAvailable(volk glm SDL3 glslang projectm_eval)

FetchContent_GetProperties(imgui)
if(NOT imgui_POPULATED)
    FetchContent_Populate(imgui)
endif()

FetchContent_GetProperties(stb)
if(NOT stb_POPULATED)
    FetchContent_Populate(stb)
endif()

FetchContent_GetProperties(dr_libs)
if(NOT dr_libs_POPULATED)
    FetchContent_Populate(dr_libs)
endif()

# Build Dear ImGui static library with SDL3 + Vulkan (volk) backends
add_library(imgui_sdl3_vk STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
)
target_include_directories(imgui_sdl3_vk PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)
target_compile_definitions(imgui_sdl3_vk PUBLIC
    IMGUI_IMPL_VULKAN_USE_VOLK
    VK_NO_PROTOTYPES
)
target_link_libraries(imgui_sdl3_vk PUBLIC
    SDL3::SDL3-static
    volk::volk
    Vulkan::Headers
)

# Common compiler settings helper
function(md_apply_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W3 /utf-8 /permissive-)
        target_compile_definitions(${target_name} PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wno-unused-parameter)
    endif()
endfunction()

# ------------------------------------------------------------------------------
# Engine Libraries
# ------------------------------------------------------------------------------

# 1. Audio & Dual-Path Beat / Stem Analysis
set(MD_AUDIO_SOURCES
    engine/audio/fft.cpp
    engine/audio/synthetic_audio_source.cpp
    engine/audio/beat_analyzer.cpp
)
if(WIN32)
    list(APPEND MD_AUDIO_SOURCES engine/audio/wasapi_loopback.cpp)
endif()

add_library(md_audio STATIC ${MD_AUDIO_SOURCES})
target_include_directories(md_audio PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
if(WIN32)
    target_link_libraries(md_audio PUBLIC ole32 avrt)
endif()
md_apply_warnings(md_audio)

# 2. Runtime Shader Compiler (GLSL 450 & MilkDrop DX9-HLSL -> SPIR-V via glslang)
add_library(md_shader STATIC
    engine/shader/shader_compiler.cpp
    engine/shader/milk_hlsl_compiler.cpp
)
target_include_directories(md_shader PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${glslang_SOURCE_DIR}
)
target_link_libraries(md_shader PUBLIC
    glslang::glslang
    glslang::SPIRV
    glslang::glslang-default-resource-limits
)
md_apply_warnings(md_shader)

# 3. MilkDrop Preset Engine (.milk parser, portable EEL2 VM, preset library scanner)
add_library(md_preset STATIC
    engine/preset/milk_preset.cpp
    engine/preset/eel_runtime.cpp
    engine/preset/preset_library.cpp
)
target_include_directories(md_preset PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(md_preset PUBLIC
    projectM::Eval
    glm::glm
    md_audio
)
md_apply_warnings(md_preset)

# 4. Shared Vulkan HDR Feedback Renderer
add_library(md_renderer STATIC
    engine/renderer/quality_presets.cpp
    engine/renderer/procedural_noise.cpp
    engine/renderer/texture_manager.cpp
    engine/renderer/vulkan_context.cpp
    engine/renderer/milkdrop_renderer.cpp
)
target_include_directories(md_renderer PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${stb_SOURCE_DIR}
)
target_compile_definitions(md_renderer PUBLIC VK_NO_PROTOTYPES)
target_link_libraries(md_renderer PUBLIC
    volk::volk
    Vulkan::Headers
    glm::glm
    md_audio
    md_shader
    md_preset
)
md_apply_warnings(md_renderer)

# ------------------------------------------------------------------------------
# Windows Standalone Host App (SDL3 + Vulkan + Dear ImGui Live VJ Deck)
# ------------------------------------------------------------------------------
if(WIN32)
    add_executable(milkdrop_next
        apps/windows/main.cpp
        apps/windows/vj_deck.cpp
    )
    target_include_directories(milkdrop_next PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(milkdrop_next PRIVATE
        md_renderer
        md_preset
        md_audio
        md_shader
        SDL3::SDL3-static
        imgui_sdl3_vk
    )
    md_apply_warnings(milkdrop_next)
endif()

# ------------------------------------------------------------------------------
# Unit Tests (Phase 1 DSP + Phase 2 .milk / EEL2 / DX9-HLSL Corpus Benchmark)
# ------------------------------------------------------------------------------
add_executable(md_tests
    tests/phase1_tests.cpp
)
target_include_directories(md_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(md_tests PRIVATE
    md_audio
    md_shader
    md_renderer
)
md_apply_warnings(md_tests)
add_test(NAME phase1_tests COMMAND md_tests WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(md_phase2_tests
    tests/phase2_tests.cpp
)
target_include_directories(md_phase2_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(md_phase2_tests PRIVATE
    md_preset
    md_shader
    md_audio
)
md_apply_warnings(md_phase2_tests)
add_test(NAME phase2_tests COMMAND md_phase2_tests WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(md_bpm_bench
    tests/bpm_benchmark.cpp
)
target_include_directories(md_bpm_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${dr_libs_SOURCE_DIR}
)
target_link_libraries(md_bpm_bench PRIVATE
    md_audio
)
md_apply_warnings(md_bpm_bench)
add_test(NAME bpm_benchmark COMMAND md_bpm_bench WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
