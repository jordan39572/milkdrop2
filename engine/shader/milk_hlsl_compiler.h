#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace md::shader {

enum class MilkShaderKind {
    Warp,
    Comp
};

// Describes a disk texture referenced by a MilkDrop shader (bound to t_disk0..t_disk3).
struct DiskTextureRequest {
    std::string root_name;   // e.g. "clouds", "sunrise", or "rand00_smalltiled"
    bool is_random = false;
    int rand_slot = -1;
    std::string rand_prefix;
};

struct MilkShaderCompileResult {
    bool ok = false;
    std::vector<uint32_t> spirv;
    std::vector<DiskTextureRequest> disk_textures;  // Up to 4 slots (bindings 15..18)
    int highest_blur_used = 0;                      // 0..3 (for blur1/blur2/blur3)
    std::string generated_hlsl;                     // Diagnostic copy of final Vulkan HLSL
    std::string log;
};

// Compiles legacy MilkDrop 2 DX9 HLSL warp & comp pixel shader bodies directly to Vulkan SPIR-V.
// Also synthesizes MilkDrop 1 default warp/comp shaders when a preset omits custom shader code.
class MilkHlslCompiler {
public:
    static constexpr size_t kMaxDiskTextureSlots = 4;

    static MilkShaderCompileResult Compile(MilkShaderKind kind, const std::string& milk_shader_body);

    // Synthesizes MilkDrop 1 default warp shader body (matches plugin.cpp::GenWarpPShaderText).
    static std::string GenerateDefaultWarpBody(float decay, bool tex_wrap);

    // Synthesizes MilkDrop 1 default composite shader body (matches plugin.cpp::GenCompPShaderText).
    static std::string GenerateDefaultCompBody(float gamma, float echo_alpha, float echo_zoom,
                                               int echo_orient, float hue_shader,
                                               bool brighten, bool darken, bool solarize, bool invert);
};

}  // namespace md::shader
