#include "engine/audio/beat_analyzer.h"
#include "engine/preset/eel_runtime.h"
#include "engine/preset/milk_preset.h"
#include "engine/preset/preset_library.h"
#include "engine/shader/milk_hlsl_compiler.h"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <map>
#include <vector>

namespace {

int g_failures = 0;

void Check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
}

void TestBundledStarterPresets() {
    const std::filesystem::path starter_dir = "assets/presets";
    md::preset::PresetLibrary lib;
    const size_t n = lib.ScanDirectory(starter_dir);
    Check(n >= 2, "Found bundled starter .milk presets in assets/presets");

    md::audio::AudioFrame audio{};
    audio.bass = 2.2f;
    audio.mid = 1.1f;
    audio.treb = 0.9f;
    audio.kick_env = 0.85f;
    audio.stems.vocals = 1.2f;
    audio.is_drop = 0.9f;

    for (const auto& entry : lib.Entries()) {
        md::preset::MilkPreset p;
        std::string err;
        const bool parsed = md::preset::LoadMilkPresetFromFile(entry.full_path, p, &err);
        Check(parsed, ("Parsed starter preset: " + entry.name).c_str());

        md::preset::PresetEelRuntime eel;
        Check(eel.Init(p) && eel.CompiledCleanly(), ("EEL2 compiled cleanly: " + entry.name).c_str());

        const auto pf = eel.EvalPerFrame(p, audio, 1.5f, 60.0f, 90, 0.25f, 64, 48, 1280, 1280, 1.0f, 1.0f);
        Check(std::isfinite(pf.zoom) && pf.zoom > 0.5f && pf.zoom < 3.0f,
              ("Per-frame EEL evaluation sane: " + entry.name).c_str());

        const std::string warp_src = p.HasCustomWarpShader()
            ? p.warp_shader_code
            : md::shader::MilkHlslCompiler::GenerateDefaultWarpBody(p.decay, p.tex_wrap);
        const std::string comp_src = p.HasCustomCompShader()
            ? p.comp_shader_code
            : md::shader::MilkHlslCompiler::GenerateDefaultCompBody(
                  p.gamma_adj, p.video_echo_alpha, p.video_echo_zoom, p.video_echo_orientation,
                  p.shader, p.brighten, p.darken, p.solarize, p.invert);

        auto wres = md::shader::MilkHlslCompiler::Compile(md::shader::MilkShaderKind::Warp, warp_src);
        auto cres = md::shader::MilkHlslCompiler::Compile(md::shader::MilkShaderKind::Comp, comp_src);
        if (!wres.ok) std::cerr << "  Warp err (" << entry.name << "): " << wres.log << "\n";
        if (!cres.ok) std::cerr << "  Comp err (" << entry.name << "): " << cres.log << "\n";
        Check(wres.ok && !wres.spirv.empty() && wres.spirv[0] == 0x07230203u,
              ("Warp HLSL->SPIR-V compiled: " + entry.name).c_str());
        Check(cres.ok && !cres.spirv.empty() && cres.spirv[0] == 0x07230203u,
              ("Comp HLSL->SPIR-V compiled: " + entry.name).c_str());
    }
}

void BenchmarkUserPresetCorpus() {
    const std::filesystem::path user_dir = "build/windows-release/presets";
    if (!std::filesystem::exists(user_dir)) {
        std::cout << "[INFO] Skipping user corpus benchmark (no presets at " << user_dir.string() << ")\n";
        return;
    }

    md::preset::PresetLibrary lib;
    const size_t total = lib.ScanDirectory(user_dir);
    std::cout << "[INFO] User corpus discovered: " << total << " .milk presets across "
              << (lib.Categories().size() - 1) << " categories.\n";
    Check(total > 0, "PresetLibrary recursively scanned user corpus");

    // Sample ~200 evenly distributed presets across all categories
    constexpr size_t kSampleTarget = 200;
    const size_t stride = std::max<size_t>(1, total / kSampleTarget);

    size_t tested = 0, parsed_ok = 0, eel_ok = 0;
    size_t custom_warp_total = 0, custom_warp_ok = 0;
    size_t custom_comp_total = 0, custom_comp_ok = 0;
    std::vector<std::string> sample_failures;

    for (size_t i = 0; i < total && tested < kSampleTarget; i += stride) {
        const auto& e = lib.Entries()[i];
        ++tested;

        md::preset::MilkPreset p;
        if (!md::preset::LoadMilkPresetFromFile(e.full_path, p)) continue;
        ++parsed_ok;

        md::preset::PresetEelRuntime eel;
        if (eel.Init(p) && eel.CompiledCleanly()) {
            ++eel_ok;
        } else if (sample_failures.size() < 12) {
            sample_failures.push_back("[EEL] " + e.display_path + " => " + eel.Errors());
        }

        if (p.HasCustomWarpShader()) {
            ++custom_warp_total;
            auto wr = md::shader::MilkHlslCompiler::Compile(md::shader::MilkShaderKind::Warp, p.warp_shader_code);
            if (wr.ok) ++custom_warp_ok;
            else if (sample_failures.size() < 12) {
                sample_failures.push_back("[WARP] " + e.display_path + " => " + wr.log.substr(0, 260));
            }
        }
        if (p.HasCustomCompShader()) {
            ++custom_comp_total;
            auto cr = md::shader::MilkHlslCompiler::Compile(md::shader::MilkShaderKind::Comp, p.comp_shader_code);
            if (cr.ok) ++custom_comp_ok;
            else if (sample_failures.size() < 12) {
                sample_failures.push_back("[COMP] " + e.display_path + " => " + cr.log.substr(0, 260));
            }
        }
    }

    const double eel_pct = tested ? (100.0 * eel_ok / tested) : 100.0;
    const double warp_pct = custom_warp_total ? (100.0 * custom_warp_ok / custom_warp_total) : 100.0;
    const double comp_pct = custom_comp_total ? (100.0 * custom_comp_ok / custom_comp_total) : 100.0;

    std::cout << "\n=== REAL-WORLD CORPUS COMPATIBILITY REPORT (" << tested << " sampled presets) ===\n"
              << "  Parsed:      " << parsed_ok << "/" << tested << "\n"
              << "  EEL2 VM:     " << eel_ok << "/" << tested << " (" << eel_pct << "%)\n"
              << "  Warp HLSL:   " << custom_warp_ok << "/" << custom_warp_total << " (" << warp_pct << "%)\n"
              << "  Comp HLSL:   " << custom_comp_ok << "/" << custom_comp_total << " (" << comp_pct << "%)\n";

    if (!sample_failures.empty()) {
        std::cout << "\n--- Sample Diagnostics (first " << sample_failures.size() << ") ---\n";
        for (const auto& f : sample_failures) {
            std::cout << f << "\n";
        }
    }

    Check(parsed_ok == tested, "100% of sampled .milk presets parsed cleanly");
    Check(eel_pct >= 85.0, "Portable EEL2 compile pass rate >= 85% across real corpus");
    Check(warp_pct >= 75.0, "DX9 Warp HLSL -> SPIR-V compile pass rate >= 75% across real corpus");
    Check(comp_pct >= 75.0, "DX9 Comp HLSL -> SPIR-V compile pass rate >= 75% across real corpus");
}

}  // namespace

int main() {
    TestBundledStarterPresets();
    BenchmarkUserPresetCorpus();

    if (g_failures == 0) {
        std::cout << "\nALL PHASE 2 TESTS PASSED!\n";
        return 0;
    }
    std::cerr << "\n" << g_failures << " TEST(S) FAILED!\n";
    return 1;
}
