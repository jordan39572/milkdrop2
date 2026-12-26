#include "engine/audio/beat_analyzer.h"
#include "engine/audio/fft.h"
#include "engine/audio/ring_buffer.h"
#include "engine/audio/synthetic_audio_source.h"
#include "engine/renderer/procedural_noise.h"
#include "engine/renderer/quality_presets.h"
#include "engine/shader/shader_compiler.h"

#include <cmath>
#include <iostream>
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

void TestRingBuffer() {
    md::audio::StereoRingBuffer rb(1024);
    std::vector<float> l(300), r(300);
    for (size_t i = 0; i < 300; ++i) {
        l[i] = static_cast<float>(i);
        r[i] = -static_cast<float>(i);
    }
    rb.Push(l.data(), r.data(), 300);
    Check(rb.AvailableToRead() == 300, "StereoRingBuffer push count matches");

    std::vector<float> ol(300), or_(300);
    const size_t got = rb.Pop(ol.data(), or_.data(), 300);
    Check(got == 300 && ol[0] == 0.0f && ol[299] == 299.0f && or_[299] == -299.0f,
          "StereoRingBuffer preserves exact stereo sample order");
}

void TestFFTAccuracy() {
    constexpr float kSr = 48000.0f;
    constexpr size_t kN = 4096;
    constexpr float kFreq = 58.59375f;  // Exact bin 5 at 48000/4096 = 11.71875 Hz/bin

    md::audio::RealFFT fft(kN);
    std::vector<float> sig(kN);
    for (size_t i = 0; i < kN; ++i) {
        sig[i] = std::sin(6.283185307f * kFreq * static_cast<float>(i) / kSr);
    }
    std::vector<float> mag(fft.NumBins());
    fft.ComputeMagnitude(sig.data(), mag.data());

    size_t peak_bin = 0;
    float peak_val = 0.0f;
    for (size_t b = 1; b < mag.size(); ++b) {
        if (mag[b] > peak_val) {
            peak_val = mag[b];
            peak_bin = b;
        }
    }
    Check(peak_bin == 5 && peak_val > 0.90f && peak_val < 1.10f,
          "4096-pt RealFFT resolves 58.6 Hz sub-bass bin accurately with unit gain");
}

void TestPerceptualBandIsolation() {
    constexpr uint32_t kSr = 48000;
    md::audio::BeatAnalyzer analyzer(kSr);
    md::audio::ReactivityConfig cfg{};

    // Feed 55 Hz pure sub-bass tone for 0.5 seconds
    std::vector<float> buf(800);
    for (int f = 0; f < 30; ++f) {
        for (size_t i = 0; i < buf.size(); ++i) {
            const float t = static_cast<float>(f * buf.size() + i) / static_cast<float>(kSr);
            buf[i] = 0.6f * std::sin(6.283185307f * 55.0f * t);
        }
        analyzer.Process(buf.data(), buf.data(), buf.size(), 1.0f / 60.0f, cfg);
    }
    const auto& sub_frame = analyzer.CurrentFrame();
    Check(sub_frame.sub_bass > sub_frame.air_hihat * 5.0f,
          "55 Hz sub-bass cleanly isolates into sub_bass without leaking into air_hihat");

    // Reset and feed 10 kHz hi-hat tone
    analyzer.Reset();
    for (int f = 0; f < 30; ++f) {
        for (size_t i = 0; i < buf.size(); ++i) {
            const float t = static_cast<float>(f * buf.size() + i) / static_cast<float>(kSr);
            buf[i] = 0.6f * std::sin(6.283185307f * 10000.0f * t);
        }
        analyzer.Process(buf.data(), buf.data(), buf.size(), 1.0f / 60.0f, cfg);
    }
    const auto& hi_frame = analyzer.CurrentFrame();
    Check(hi_frame.air_hihat > hi_frame.sub_bass * 5.0f,
          "10 kHz tone cleanly isolates into air_hihat without leaking into sub_bass");
}

void TestBeatOnsetBpmAndStems() {
    constexpr uint32_t kSr = 48000;
    md::audio::SyntheticAudioSource synth(kSr);
    synth.SetGroove(md::audio::SynthGroove::EdmDrop);
    synth.SetBpm(128.0f);

    md::audio::BeatAnalyzer analyzer(kSr);
    md::audio::ReactivityConfig cfg{};

    std::vector<float> l(800), r(800);  // 60 fps @ 48 kHz
    int beat_triggers = 0;
    float max_kick = 0.0f;
    float max_legacy_bass = 0.0f;
    float max_drums_stem = 0.0f;
    float max_drop = 0.0f;
    bool all_finite = true;

    // Simulate 10 seconds (600 frames) covering verse -> buildup -> drop!
    for (int f = 0; f < 600; ++f) {
        synth.RenderFrames(l.data(), r.data(), l.size());
        const auto& fr = analyzer.Process(l.data(), r.data(), l.size(), 1.0f / 60.0f, cfg);
        if (fr.beat_triggered) ++beat_triggers;
        max_kick = std::max(max_kick, fr.kick_env);
        max_legacy_bass = std::max(max_legacy_bass, fr.bass);
        max_drums_stem = std::max(max_drums_stem, fr.stems.drums);
        max_drop = std::max(max_drop, fr.is_drop);
        if (!std::isfinite(fr.bass) || !std::isfinite(fr.bpm) || !std::isfinite(fr.stems.drums)) {
            all_finite = false;
        }
    }

    const float final_bpm = analyzer.CurrentFrame().bpm;
    std::cout << "  [Info] 10s EDM 128 BPM run: triggers=" << beat_triggers
              << ", max_kick=" << max_kick
              << ", max_legacy_bass=" << max_legacy_bass
              << ", max_drums_stem=" << max_drums_stem
              << ", max_drop=" << max_drop
              << ", est_bpm=" << final_bpm << "\n";

    Check(all_finite, "BeatAnalyzer outputs stay strictly finite across full 10s track");
    Check(beat_triggers >= 8, "Spectral-flux onset detector triggers beats rhythmically on EDM groove");
    Check(max_kick > 0.55f, "Fast-path kick envelope spikes cleanly on kicks");
    Check(max_legacy_bass > 2.0f, "Retroactive Reactivity Mixer punches legacy bass > 2.0 on hits");
    Check(max_drums_stem > 0.8f, "Causal HPSS detects strong percussive drums stem");
    Check(max_drop > 0.5f, "Drop detector fires on EDM buildup -> drop transition");
    Check(final_bpm >= 110.0f && final_bpm <= 146.0f, "BPM tracker locks near 128 BPM");
}

void TestQualityTierAutoDetect() {
    constexpr VkDeviceSize kGiB = 1024ULL * 1024ULL * 1024ULL;
    VkPhysicalDeviceProperties props{};
    props.deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    Check(md::renderer::AutoDetectQualityTier(props, 2 * kGiB) == md::renderer::QualityTier::Integrated,
          "Integrated GPU (e.g. UHD 620) auto-selects Integrated quality preset");

    props.deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    Check(md::renderer::AutoDetectQualityTier(props, 6 * kGiB) == md::renderer::QualityTier::High,
          "6 GB discrete GPU auto-selects High quality preset");
    Check(md::renderer::AutoDetectQualityTier(props, 12 * kGiB) == md::renderer::QualityTier::Ultra,
          "12 GB discrete GPU auto-selects Ultra (High-End) quality preset");
}

void TestProceduralNoiseAndShaderCompiler() {
    auto n2 = md::renderer::ProceduralNoise::GenerateTileableNoise2D(64, 42, 3);
    auto n3 = md::renderer::ProceduralNoise::GenerateTileableNoise3D(16, 99);
    Check(n2.size() == 64 * 64 * 4 && n3.size() == 16 * 16 * 16 * 4,
          "Procedural 2D & 3D noise generators produce exact expected RGBA8 buffer sizes");

    const char* valid_fs = R"GLSL(
#version 450
layout(location = 0) out vec4 outColor;
void main() { outColor = vec4(1.0, 0.5, 0.25, 1.0); }
)GLSL";
    auto ok_res = md::shader::ShaderCompiler::CompileGLSL(md::shader::ShaderStage::Fragment, valid_fs);
    Check(ok_res.ok && !ok_res.spirv.empty() && ok_res.spirv[0] == 0x07230203u,
          "glslang compiles GLSL 450 to valid SPIR-V magic header");

    auto bad_res = md::shader::ShaderCompiler::CompileGLSL(md::shader::ShaderStage::Fragment, "#version 450\nvoid main(){ syntax error }");
    Check(!bad_res.ok && !bad_res.log.empty(),
          "glslang cleanly rejects malformed GLSL with diagnostic log");
}

}  // namespace

int main() {
    TestRingBuffer();
    TestFFTAccuracy();
    TestPerceptualBandIsolation();
    TestBeatOnsetBpmAndStems();
    TestQualityTierAutoDetect();
    TestProceduralNoiseAndShaderCompiler();

    if (g_failures == 0) {
        std::cout << "\nALL PHASE 1 TESTS PASSED!\n";
        return 0;
    }
    std::cerr << "\n" << g_failures << " TEST(S) FAILED!\n";
    return 1;
}
