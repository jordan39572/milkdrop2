#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace md::shader {

enum class ShaderStage {
    Vertex,
    Fragment,
    Compute
};

struct CompileResult {
    bool ok = false;
    std::vector<uint32_t> spirv;
    std::string log;
};

// Thread-safe in-process GLSL 450 & HLSL -> Vulkan SPIR-V compiler powered by glslang.
class ShaderCompiler {
public:
    static void EnsureInitialized();

    static CompileResult CompileGLSL(ShaderStage stage, const std::string& glsl_source,
                                     const std::string& entry_point = "main");

    static CompileResult CompileHLSL(ShaderStage stage, const std::string& hlsl_source,
                                     const std::string& entry_point = "PSMain");
};

}  // namespace md::shader
