#include "engine/shader/shader_compiler.h"

#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <SPIRV/GlslangToSpv.h>

#include <mutex>

namespace md::shader {

namespace {

EShLanguage ToEshStage(ShaderStage stage) {
    switch (stage) {
        case ShaderStage::Vertex:   return EShLangVertex;
        case ShaderStage::Fragment: return EShLangFragment;
        case ShaderStage::Compute:  return EShLangCompute;
    }
    return EShLangFragment;
}

std::once_flag g_glslang_init_flag;
std::mutex g_compile_mutex;

CompileResult CompileInternal(glslang::EShSource source_lang, ShaderStage stage,
                              const std::string& source, const std::string& entry_point) {
    ShaderCompiler::EnsureInitialized();
    std::lock_guard<std::mutex> lock(g_compile_mutex);

    CompileResult out;
    const EShLanguage esh_stage = ToEshStage(stage);
    glslang::TShader shader(esh_stage);

    const char* src_ptr = source.c_str();
    const int src_len = static_cast<int>(source.size());
    shader.setStringsWithLengths(&src_ptr, &src_len, 1);
    shader.setEntryPoint(entry_point.c_str());
    shader.setSourceEntryPoint(entry_point.c_str());

    const int default_ver = (source_lang == glslang::EShSourceHlsl) ? 100 : 450;
    shader.setEnvInput(source_lang, esh_stage, glslang::EShClientVulkan, default_ver);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_2);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_5);

    if (source_lang == glslang::EShSourceHlsl) {
        shader.setAutoMapBindings(false);
        shader.setAutoMapLocations(false);
        shader.setInvertY(false);
    }

    const TBuiltInResource* resources = GetDefaultResources();
    EShMessages messages = static_cast<EShMessages>(EShMsgSpvRules | EShMsgVulkanRules);
    if (source_lang == glslang::EShSourceHlsl) {
        messages = static_cast<EShMessages>(messages | EShMsgReadHlsl | EShMsgHlslDX9Compatible |
                                            EShMsgHlslOffsets | EShMsgRelaxedErrors);
    }

    if (!shader.parse(resources, default_ver, false, messages)) {
        out.ok = false;
        out.log = std::string(source_lang == glslang::EShSourceHlsl ? "HLSL parse error:\n" : "GLSL parse error:\n") +
                  shader.getInfoLog() + "\n" + shader.getInfoDebugLog();
        return out;
    }

    glslang::TProgram program;
    program.addShader(&shader);
    if (!program.link(messages)) {
        out.ok = false;
        out.log = std::string("Shader link error:\n") + program.getInfoLog() + "\n" + program.getInfoDebugLog();
        return out;
    }

    glslang::SpvOptions spv_options;
    spv_options.validate = false;
    spv_options.disableOptimizer = true;
    spv_options.optimizeSize = false;

    spv::SpvBuildLogger logger;
    glslang::GlslangToSpv(*program.getIntermediate(esh_stage), out.spirv, &logger, &spv_options);

    out.log = logger.getAllMessages();
    out.ok = !out.spirv.empty();
    if (!out.ok && out.log.empty()) {
        out.log = "GlslangToSpv produced empty SPIR-V output.";
    }
    return out;
}

}  // namespace

void ShaderCompiler::EnsureInitialized() {
    std::call_once(g_glslang_init_flag, []() {
        glslang::InitializeProcess();
    });
}

CompileResult ShaderCompiler::CompileGLSL(ShaderStage stage, const std::string& glsl_source,
                                          const std::string& entry_point) {
    return CompileInternal(glslang::EShSourceGlsl, stage, glsl_source, entry_point);
}

CompileResult ShaderCompiler::CompileHLSL(ShaderStage stage, const std::string& hlsl_source,
                                          const std::string& entry_point) {
    return CompileInternal(glslang::EShSourceHlsl, stage, hlsl_source, entry_point);
}

}  // namespace md::shader
