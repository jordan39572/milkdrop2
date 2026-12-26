# Changelog

All notable changes to **MilkDrop Next** are documented in this file.

## 2026-12-26 — Beat Detection, BPM Confidence & Live WASAPI Loopback Refinement

### Fixed
- **Live WASAPI Loopback Silence-Gap Chopping (`engine/audio/wasapi_loopback.cpp`):** Fixed a critical capture bug where `CaptureThreadMain()` pushed 5 ms of zero-silence into the ring buffer whenever `GetNextPacketSize()` returned `0` between normal 10 ms shared-mode Windows audio packets. Silence is now injected only after `> 60 ms` of genuine idle playback, and non-48 kHz output devices (e.g., 44.1 / 96 kHz) now use a continuous phase-coherent fractional resampler.
- **High-Refresh Onset Baseline Guard (`engine/audio/beat_analyzer.cpp`):** Prevented duplicate FFT frames (`num_frames == 0` between WASAPI packets on 120–240 Hz displays) from diluting spectral-flux onset baselines.
- **CTest Working Directory (`CMakeLists.txt`):** Set `WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}` on CTest targets so `ctest --test-dir build/windows-release` resolves bundled presets and corpus paths reliably.

### Improved
- **Audio-Sample-Clocked 100 Hz 5-Band SuperFlux ODF (`engine/audio/beat_analyzer.h`, `engine/audio/beat_analyzer.cpp`):** Decoupled tempo tracking from render FPS completely by clocking onset detection every 10 ms of audio (480 samples @ 48 kHz) with 3-bin vibrato suppression (`SuperFluxBand`), per-band adaptive local baselines, and audio-clocked AGC effective down to `-30 dBFS`.
- **Tri-Stream Zero-Mean Pearson Comb-Filter Tempogram:** Replaced single-stream uncentered autocorrelation with a 9.0-second tri-stream zero-mean Pearson autocorrelation fusing full-band (acoustic/piano/jazz), kick/bass (`30–750 Hz`, cutting through vocals and distorted guitars), and snare/hi-hat (`2.8–16 kHz`) streams. Added scale-adaptive Gaussian-weighted max lag lookup (handling ±1.8% live human drummer drift without diluting sharp peaks), binary meter folding with conditional 3/4 waltz detection, and `0.5x` / `4/3` syncopation disambiguation down to 60 BPM.
- **Calibrated Real-Music Confidence & Global Phase PLL:** Replaced adjacent-lag ratio scoring with robust off-harmonic MAD Z-score SNR, peak excess above background median, pulse-train phase coherence, and temporal lock stability. Added broadband `groove_env` reactivity and global phase-correlation PLL tracking.
- **VJ Deck Groove Meter (`apps/windows/vj_deck.cpp`):** Surfaced the broadband `Groove` onset meter in the Audio & Stems tab.

### Added & Verified
- **Multi-Genre & Real-Audio Benchmark (`tests/bpm_benchmark.cpp`, `dr_libs`):** Added `md_bpm_bench` with 21 automated synthetic multi-genre tracks (tested under steady 60 FPS and 35–144 FPS jitter, including drumless acoustic/piano/strings, 3/4 waltz, muffled lo-fi, `-30 dBFS` quiet loopback, DJ tempo transitions, and ambient negative control) plus CLI support for benchmarking real `.mp3` / `.wav` / `.flac` files and directories.
- **Real-Music Verification:** Tested against 24 real Creative Commons MP3 recordings downloaded across 13 genres + live human-vocal indie bands + beatless dark ambient drones: 19/19 ground-truth BPM tracks locked accurately (17/19 at `88.8%–100.0%` confidence, median `99.4%`), Archive.org live vocal indie pop reached `93.8%`, and real dark ambient drones properly stayed at `0.8%–9.8%`. All 3 CTest suites (`phase1_tests`, `phase2_tests`, `bpm_benchmark`) and `milkdrop_next.exe --smoke-test` pass.

## 2026-12-26 — Phase 1 & Phase 2: Modern Vulkan HDR Core & Full `.milk` Preset Engine (`7a6116e`)

- Built standalone C++20 / Vulkan 1.2+ HDR renderer (`RGBA16F` feedback ping-pong, 6-level blur pyramid, HDR bloom + ACES tonemap, `volk` dynamic loader) with tiered GPU quality presets (`Integrated`, `Balanced`, `High`, `Ultra` + GPU auto-detect).
- Added WASAPI loopback capture, synthetic audio generator, dual-resolution STFT, Causal HPSS 4-stem separation, and Dear ImGui Live VJ Deck.
- Added full `.milk` preset parser, portable EEL2 VM (`projectm-eval`), DX9 HLSL (`ps_2_0`/`ps_3_0`) → SPIR-V translation (`glslang`), custom disk texture indexing (`stb_image`), smooth preset crossfades, and virtualized 10k+ preset browser (validated against 9,795-preset Cream of the Crop corpus: 100% parse, 98.5% EEL2, 95.0% Warp HLSL, 98.7% Comp HLSL).
