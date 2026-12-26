#include "engine/audio/beat_analyzer.h"

#define DR_WAV_IMPLEMENTATION
#define DR_MP3_IMPLEMENTATION
#define DR_FLAC_IMPLEMENTATION
#include <dr_flac.h>
#include <dr_mp3.h>
#include <dr_wav.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kSr = 48000;
constexpr double kTwoPi = 6.28318530717958647692;

struct StereoTrack {
    std::string name;
    float true_bpm = 0.0f;           // 0 = negative control / unknown real file
    bool allow_octave_match = false; // e.g. trap half-time 145 vs 72.5 BPM
    bool is_negative_control = false;
    float min_expected_conf = 0.50f;
    std::vector<float> left;
    std::vector<float> right;
};

// Lightweight deterministic PRNG
struct Rng {
    uint32_t s = 0x9E3779B9u;
    float NextSigned() {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        return (static_cast<float>(s & 0x00FFFFFFu) / 8388608.0f) - 1.0f;
    }
    float Next01() { return 0.5f * (NextSigned() + 1.0f); }
};

// Simple 1-pole lowpass / highpass helpers for realistic instrument timbres
void AddKick(StereoTrack& tr, double start_sec, float amp, float f_start = 155.0f, float f_end = 48.0f, float decay = 13.0f) {
    const size_t i0 = static_cast<size_t>(std::max(0.0, start_sec) * kSr);
    const size_t len = static_cast<size_t>(0.38 * kSr);
    double ph = 0.0;
    for (size_t i = 0; i < len && i0 + i < tr.left.size(); ++i) {
        const double t = static_cast<double>(i) / kSr;
        const double freq = f_end + (f_start - f_end) * std::exp(-t * 38.0);
        ph += kTwoPi * freq / kSr;
        const float env = static_cast<float>(std::exp(-t * decay));
        const float click = static_cast<float>(std::exp(-t * 220.0)) * 0.25f;
        const float v = (static_cast<float>(std::sin(ph)) + click) * env * amp;
        tr.left[i0 + i] += v;
        tr.right[i0 + i] += v;
    }
}

void AddSnare(StereoTrack& tr, Rng& rng, double start_sec, float amp, float body_hz = 205.0f, float decay = 19.0f, float pan = 0.0f) {
    const size_t i0 = static_cast<size_t>(std::max(0.0, start_sec) * kSr);
    const size_t len = static_cast<size_t>(0.26 * kSr);
    float lp = 0.0f;
    const float gl = std::sqrt(0.5f * (1.0f - pan));
    const float gr = std::sqrt(0.5f * (1.0f + pan));
    for (size_t i = 0; i < len && i0 + i < tr.left.size(); ++i) {
        const double t = static_cast<double>(i) / kSr;
        const float n = rng.NextSigned();
        lp = lp * 0.45f + n * 0.55f;
        const float wire = (n - lp * 0.6f) * static_cast<float>(std::exp(-t * decay));
        const float body = static_cast<float>(std::sin(kTwoPi * body_hz * t) * std::exp(-t * (decay * 1.3)));
        const float v = (wire * 0.72f + body * 0.50f) * amp;
        tr.left[i0 + i] += v * gl;
        tr.right[i0 + i] += v * gr;
    }
}

void AddCymbal(StereoTrack& tr, double start_sec, float amp, float decay = 48.0f, float pan = 0.15f) {
    static Rng rng{0xC1BA1234u};
    const size_t i0 = static_cast<size_t>(std::max(0.0, start_sec) * kSr);
    const size_t len = static_cast<size_t>(std::min(0.65, 5.0 / decay) * kSr);
    float prev = 0.0f;
    const float gl = std::sqrt(0.5f * (1.0f - pan));
    const float gr = std::sqrt(0.5f * (1.0f + pan));
    for (size_t i = 0; i < len && i0 + i < tr.left.size(); ++i) {
        const double t = static_cast<double>(i) / kSr;
        const float n = rng.NextSigned();
        const float hp = n - prev * 0.88f;
        prev = n;
        const float ring = 0.3f * static_cast<float>(std::sin(kTwoPi * 7420.0 * t) + std::sin(kTwoPi * 10310.0 * t));
        const float v = (hp * 0.75f + ring * 0.25f) * static_cast<float>(std::exp(-t * decay)) * amp;
        tr.left[i0 + i] += v * gl;
        tr.right[i0 + i] += v * gr;
    }
}

// Plucked Karplus-Strong / harmonic string chord (realistic acoustic guitar / piano / funk clav / walking bass!)
void AddPluckedNote(StereoTrack& tr, Rng& rng, double start_sec, float freq_hz, float amp,
                    float dur_sec, float brightness = 0.7f, float pan = 0.0f) {
    const size_t i0 = static_cast<size_t>(std::max(0.0, start_sec) * kSr);
    const size_t len = static_cast<size_t>(dur_sec * kSr);
    const size_t period = std::clamp<size_t>(static_cast<size_t>(kSr / std::max(freq_hz, 35.0f)), 4, 2048);
    std::vector<float> dl(period, 0.0f);
    for (size_t k = 0; k < period; ++k) {
        dl[k] = rng.NextSigned() * brightness + std::sin(static_cast<float>(k) / period * static_cast<float>(kTwoPi)) * (1.0f - brightness);
    }
    const float gl = std::sqrt(0.5f * (1.0f - pan));
    const float gr = std::sqrt(0.5f * (1.0f + pan));
    size_t pos = 0;
    const float damp = 0.991f + 0.006f * (1.0f - brightness);
    for (size_t i = 0; i < len && i0 + i < tr.left.size(); ++i) {
        const float cur = dl[pos];
        const float nxt = dl[(pos + 1) % period];
        dl[pos] = 0.5f * (cur + nxt) * damp;
        pos = (pos + 1) % period;
        const float attack = std::min(1.0f, static_cast<float>(i) / 140.0f);
        const float rel = (i > len - 400) ? static_cast<float>(len - i) / 400.0f : 1.0f;
        const float v = cur * amp * attack * rel;
        tr.left[i0 + i] += v * gl;
        tr.right[i0 + i] += v * gr;
    }
}

void AddVibratoVocalAndPad(StereoTrack& tr, float root_hz, float amp, float vibrato_hz = 5.6f) {
    double p1 = 0.0, p2 = 0.0, pv = 0.0;
    for (size_t i = 0; i < tr.left.size(); ++i) {
        const double t = static_cast<double>(i) / kSr;
        const double vfreq = root_hz * 2.0 * (1.0 + 0.018 * std::sin(kTwoPi * vibrato_hz * t));
        pv += kTwoPi * vfreq / kSr;
        p1 += kTwoPi * root_hz / kSr;
        p2 += kTwoPi * (root_hz * 1.498) / kSr;
        const float swell = 0.55f + 0.45f * static_cast<float>(std::sin(t * 0.7));
        const float voc = static_cast<float>(std::sin(pv) + 0.5 * std::sin(pv * 2.0) + 0.25 * std::sin(pv * 3.0)) * amp * 0.45f * swell;
        const float pad_l = static_cast<float>(std::sin(p1)) * amp * 0.35f;
        const float pad_r = static_cast<float>(std::sin(p2)) * amp * 0.35f;
        tr.left[i] += voc + pad_l;
        tr.right[i] += voc + pad_r;
    }
}

// Bowed string / legato synth chord with slow 55ms attack (tests non-percussive classical/synthwave!)
void AddBowedString(StereoTrack& tr, double start_sec, float freq_hz, float amp, float dur_sec, float pan = 0.0f) {
    const size_t i0 = static_cast<size_t>(std::max(0.0, start_sec) * kSr);
    const size_t len = static_cast<size_t>(dur_sec * kSr);
    const float gl = std::sqrt(0.5f * (1.0f - pan));
    const float gr = std::sqrt(0.5f * (1.0f + pan));
    double ph = 0.0;
    for (size_t i = 0; i < len && i0 + i < tr.left.size(); ++i) {
        const double t = static_cast<double>(i) / kSr;
        const double vib = 1.0 + 0.006 * std::sin(kTwoPi * 5.4 * t);
        ph += kTwoPi * freq_hz * vib / kSr;
        const float attack = std::min(1.0f, static_cast<float>(t / 0.055));  // 55 ms bowed rise!
        const float rel = std::min(1.0f, static_cast<float>((dur_sec - t) / 0.070));
        const float env = attack * std::max(rel, 0.0f);
        // Warm saw-like string harmonics
        const float s = static_cast<float>(std::sin(ph) + 0.48 * std::sin(2.0 * ph) +
                                           0.28 * std::sin(3.0 * ph) + 0.14 * std::sin(4.0 * ph)) * 0.55f;
        const float v = s * env * amp;
        tr.left[i0 + i] += v * gl;
        tr.right[i0 + i] += v * gr;
    }
}

void ApplyLowpassInPlace(StereoTrack& tr, float alpha = 0.22f) {
    float ll = 0.0f, lr = 0.0f;
    for (size_t i = 0; i < tr.left.size(); ++i) {
        ll += alpha * (tr.left[i] - ll);
        lr += alpha * (tr.right[i] - lr);
        tr.left[i] = ll;
        tr.right[i] = lr;
    }
}

void ApplyMasteringLimiter(StereoTrack& tr, float drive = 1.0f) {
    for (size_t i = 0; i < tr.left.size(); ++i) {
        tr.left[i] = std::tanh(tr.left[i] * drive);
        tr.right[i] = std::tanh(tr.right[i] * drive);
    }
}

StereoTrack MakeEmpty(const std::string& name, float bpm, double dur_sec, float min_conf = 0.50f,
                      bool octave_ok = false, bool neg = false) {
    StereoTrack tr;
    tr.name = name;
    tr.true_bpm = bpm;
    tr.min_expected_conf = min_conf;
    tr.allow_octave_match = octave_ok;
    tr.is_negative_control = neg;
    const size_t n = static_cast<size_t>(dur_sec * kSr);
    tr.left.assign(n, 0.0f);
    tr.right.assign(n, 0.0f);
    return tr;
}

// Builds 15 comprehensive test tracks (14 diverse musical genres + 1 non-rhythmic negative control)!
std::vector<StereoTrack> BuildSongTestSuite() {
    std::vector<StereoTrack> songs;
    Rng rng;

    // 1. EDM Four-on-the-Floor (128 BPM)
    {
        auto tr = MakeEmpty("01. EDM Four-on-the-Floor (128 BPM)", 128.0f, 16.0, 0.70f);
        const double spb = 60.0 / 128.0;
        for (int b = 0; b * spb < 15.8; ++b) {
            AddKick(tr, b * spb, 0.85f);
            AddCymbal(tr, (b + 0.5) * spb, 0.30f, 45.0f, 0.25f);
            if (b % 2 == 1) AddSnare(tr, rng, b * spb, 0.45f, 220.0f, 22.0f);
        }
        AddVibratoVocalAndPad(tr, 220.0f, 0.24f);
        ApplyMasteringLimiter(tr, 1.35f);
        songs.push_back(std::move(tr));
    }

    // 2. Brickwalled Loudness-War Dubstep Half-Time (140 BPM)
    {
        auto tr = MakeEmpty("02. Brickwalled Dubstep Half-Time (140 BPM)", 140.0f, 16.0, 0.55f, true);
        const double spb = 60.0 / 140.0;
        for (int b = 0; b * spb < 15.8; ++b) {
            const int bm = b % 4;
            if (bm == 0) AddKick(tr, b * spb, 1.0f, 140.0f, 46.0f, 11.0f);
            if (bm == 2) AddSnare(tr, rng, b * spb, 0.95f, 195.0f, 14.0f);
            if (bm == 3 && (b / 4) % 2 == 1) AddKick(tr, (b + 0.5) * spb, 0.75f);
            AddCymbal(tr, b * spb, 0.28f, 55.0f);
            AddCymbal(tr, (b + 0.5) * spb, 0.22f, 55.0f);
        }
        // Heavy wobble bass + extreme brickwall drive = 3.2!
        double ph = 0.0;
        for (size_t i = 0; i < tr.left.size(); ++i) {
            const double t = static_cast<double>(i) / kSr;
            const double lfo = 0.5 + 0.5 * std::sin(kTwoPi * (140.0 / 60.0) * 1.0 * t);
            ph += kTwoPi * (55.0 + 18.0 * lfo) / kSr;
            const float w = static_cast<float>(std::tanh(2.5 * std::sin(ph))) * 0.55f * static_cast<float>(lfo);
            tr.left[i] += w;
            tr.right[i] += w * 0.9f;
        }
        ApplyMasteringLimiter(tr, 3.2f);
        songs.push_back(std::move(tr));
    }

    // 3. Hip-Hop Boom-Bap Syncopated (92 BPM)
    {
        auto tr = MakeEmpty("03. Boom-Bap Hip-Hop Syncopated (92 BPM)", 92.0f, 16.0, 0.60f);
        const double spb = 60.0 / 92.0;
        for (int bar = 0; bar * 4 * spb < 15.6; ++bar) {
            const double t0 = bar * 4.0 * spb;
            AddKick(tr, t0 + 0.0 * spb, 0.90f, 130.0f, 48.0f, 10.0f);
            AddKick(tr, t0 + 0.75 * spb, 0.65f, 125.0f, 48.0f, 12.0f);
            AddSnare(tr, rng, t0 + 1.0 * spb, 0.85f, 185.0f, 18.0f);
            AddKick(tr, t0 + 2.5 * spb, 0.82f, 130.0f, 48.0f, 11.0f);
            AddSnare(tr, rng, t0 + 3.0 * spb, 0.88f, 190.0f, 18.0f);
            for (int e = 0; e < 8; ++e) AddCymbal(tr, t0 + e * 0.5 * spb, (e % 2 == 0) ? 0.22f : 0.14f, 60.0f);
        }
        AddVibratoVocalAndPad(tr, 293.66f, 0.25f, 5.2f);
        ApplyMasteringLimiter(tr, 1.4f);
        songs.push_back(std::move(tr));
    }

    // 4. Trap 808 Half-Time w/ 32nd Hi-Hat Rolls (145 BPM / 72.5 half-time)
    {
        auto tr = MakeEmpty("04. Trap 808 + Hi-Hat Rolls (145 BPM)", 145.0f, 16.0, 0.55f, true);
        const double spb = 60.0 / 145.0;
        for (int bar = 0; bar * 4 * spb < 15.6; ++bar) {
            const double t0 = bar * 4.0 * spb;
            AddKick(tr, t0 + 0.0 * spb, 0.95f, 110.0f, 40.0f, 4.0f);
            AddKick(tr, t0 + 1.5 * spb, 0.78f, 105.0f, 42.0f, 4.5f);
            AddSnare(tr, rng, t0 + 2.0 * spb, 0.88f, 240.0f, 22.0f);
            AddKick(tr, t0 + 3.25 * spb, 0.70f, 100.0f, 38.0f, 5.0f);
            for (int e = 0; e < 8; ++e) AddCymbal(tr, t0 + e * 0.5 * spb, 0.20f, 65.0f);
            // Rapid 32nd-note hi-hat roll on beat 3.5..4.0
            for (int r = 0; r < 4; ++r) AddCymbal(tr, t0 + (3.5 + r * 0.125) * spb, 0.24f, 75.0f);
        }
        AddVibratoVocalAndPad(tr, 329.63f, 0.20f);
        ApplyMasteringLimiter(tr, 1.8f);
        songs.push_back(std::move(tr));
    }

    // 5. Classic Rock Live Drums with +-14ms Human Timing Jitter & Fills (118 BPM)
    {
        auto tr = MakeEmpty("05. Live Rock Drums + Jitter + Guitars (118 BPM)", 118.0f, 16.0, 0.55f);
        const double spb = 60.0 / 118.0;
        auto jit = [&]() { return static_cast<double>(rng.NextSigned()) * 0.014; };  // +-14 ms human drummer!
        for (int bar = 0; bar * 4 * spb < 15.5; ++bar) {
            const double t0 = bar * 4.0 * spb;
            const bool fill_bar = (bar % 4 == 3);
            AddKick(tr, t0 + 0.0 * spb + jit(), 0.78f);
            AddSnare(tr, rng, t0 + 1.0 * spb + jit(), 0.82f, 195.0f, 16.0f);
            AddKick(tr, t0 + 2.0 * spb + jit(), 0.72f);
            AddKick(tr, t0 + 2.5 * spb + jit(), 0.58f);
            if (!fill_bar) {
                AddSnare(tr, rng, t0 + 3.0 * spb + jit(), 0.85f, 195.0f, 16.0f);
            } else {
                // Tom/snare fill on beat 3..4
                AddSnare(tr, rng, t0 + 3.0 * spb + jit(), 0.65f, 150.0f, 14.0f);
                AddSnare(tr, rng, t0 + 3.33 * spb + jit(), 0.70f, 130.0f, 14.0f);
                AddSnare(tr, rng, t0 + 3.66 * spb + jit(), 0.78f, 110.0f, 14.0f);
            }
            for (int e = 0; e < 8; ++e) AddCymbal(tr, t0 + e * 0.5 * spb + jit() * 0.5, 0.24f, 24.0f, -0.3f);
            // Distorted power-chord guitar strums on beats 1 & 2.5
            const float root = (bar % 2 == 0) ? 110.0f : 146.83f;
            AddPluckedNote(tr, rng, t0 + 0.0 * spb, root, 0.45f, 1.2f, 0.9f, -0.4f);
            AddPluckedNote(tr, rng, t0 + 0.0 * spb, root * 1.5f, 0.35f, 1.2f, 0.9f, 0.4f);
            AddPluckedNote(tr, rng, t0 + 2.0 * spb, root * 1.25f, 0.40f, 1.0f, 0.85f, 0.3f);
        }
        ApplyMasteringLimiter(tr, 2.0f);
        songs.push_back(std::move(tr));
    }

    // 6. Fast Metal / Punk Double-Kick + Dense Guitars (166 BPM)
    {
        auto tr = MakeEmpty("06. Fast Metal Double-Kick (166 BPM)", 166.0f, 16.0, 0.55f, true);
        const double spb = 60.0 / 166.0;
        for (int b = 0; b * spb < 15.8; ++b) {
            AddKick(tr, b * spb, 0.75f, 160.0f, 55.0f, 18.0f);
            AddKick(tr, (b + 0.5) * spb, 0.50f, 150.0f, 55.0f, 20.0f);
            if (b % 2 == 1) AddSnare(tr, rng, b * spb, 0.90f, 220.0f, 20.0f);
            AddCymbal(tr, b * spb, 0.32f, 18.0f, 0.2f);
            AddPluckedNote(tr, rng, b * spb, 98.0f, 0.40f, 0.35f, 0.95f, (b % 2 == 0) ? -0.5f : 0.5f);
        }
        ApplyMasteringLimiter(tr, 2.8f);
        songs.push_back(std::move(tr));
    }

    // 7. Funk / Disco Syncopated Slap Bass & Ghost Snares (112 BPM)
    {
        auto tr = MakeEmpty("07. Funk Syncopated Bass + Clav (112 BPM)", 112.0f, 16.0, 0.60f);
        const double spb = 60.0 / 112.0;
        for (int bar = 0; bar * 4 * spb < 15.5; ++bar) {
            const double t0 = bar * 4.0 * spb;
            AddKick(tr, t0 + 0.0 * spb, 0.80f);
            AddKick(tr, t0 + 1.75 * spb, 0.65f);
            AddKick(tr, t0 + 2.5 * spb, 0.72f);
            AddSnare(tr, rng, t0 + 1.0 * spb, 0.82f, 215.0f, 22.0f);
            AddSnare(tr, rng, t0 + 3.0 * spb, 0.84f, 215.0f, 22.0f);
            AddSnare(tr, rng, t0 + 2.25 * spb, 0.32f, 215.0f, 28.0f);  // ghost snare!
            for (int s = 0; s < 16; ++s) {
                AddCymbal(tr, t0 + s * 0.25 * spb, (s % 4 == 0) ? 0.24f : 0.12f, 62.0f, 0.35f);
            }
            // Funky slap bass & syncopated clavinet
            AddPluckedNote(tr, rng, t0 + 0.0 * spb, 82.4f, 0.62f, 0.45f, 0.75f, 0.0f);
            AddPluckedNote(tr, rng, t0 + 0.75 * spb, 110.0f, 0.52f, 0.35f, 0.80f, 0.0f);
            AddPluckedNote(tr, rng, t0 + 1.5 * spb, 98.0f, 0.50f, 0.35f, 0.80f, 0.0f);
            AddPluckedNote(tr, rng, t0 + 2.5 * spb, 123.5f, 0.55f, 0.40f, 0.82f, 0.0f);
            AddPluckedNote(tr, rng, t0 + 0.5 * spb, 440.0f, 0.32f, 0.25f, 0.88f, -0.45f);
            AddPluckedNote(tr, rng, t0 + 2.25 * spb, 523.25f, 0.32f, 0.25f, 0.88f, 0.45f);
        }
        ApplyMasteringLimiter(tr, 1.3f);
        songs.push_back(std::move(tr));
    }

    // 8. Acoustic Guitar Strumming — ZERO DRUMS! (104 BPM)
    {
        auto tr = MakeEmpty("08. Acoustic Guitar Strumming - NO DRUMS (104 BPM)", 104.0f, 16.0, 0.50f);
        const double spb = 60.0 / 104.0;
        const float chords[4][3] = {
            {196.0f, 246.94f, 293.66f},
            {146.83f, 220.0f, 293.66f},
            {164.81f, 246.94f, 329.63f},
            {130.81f, 196.0f, 261.63f}
        };
        for (int bar = 0; bar * 4 * spb < 15.5; ++bar) {
            const double t0 = bar * 4.0 * spb;
            const auto& ch = chords[bar % 4];
            // Classic folk/pop strum pattern: D - D U - U D U (beats 0, 1, 1.5, 2.5, 3, 3.5)
            const double strums[6] = {0.0, 1.0, 1.5, 2.5, 3.0, 3.5};
            const float amps[6] = {0.55f, 0.48f, 0.30f, 0.38f, 0.50f, 0.30f};
            for (int k = 0; k < 6; ++k) {
                for (int s = 0; s < 3; ++s) {
                    AddPluckedNote(tr, rng, t0 + strums[k] * spb + s * 0.008, ch[s], amps[k], 0.85f, 0.72f, (s - 1) * 0.25f);
                }
            }
        }
        AddVibratoVocalAndPad(tr, 329.63f, 0.14f, 5.8f);  // Singing vibrato vocal on top!
        ApplyMasteringLimiter(tr, 1.15f);
        songs.push_back(std::move(tr));
    }

    // 9. Soft Piano Ballad — NO DRUMS, Quiet Dynamics (78 BPM)
    {
        auto tr = MakeEmpty("09. Soft Piano Ballad - NO DRUMS Quiet (78 BPM)", 78.0f, 18.0, 0.45f, true);
        const double spb = 60.0 / 78.0;
        const float roots[4] = {130.81f, 110.0f, 87.31f, 98.0f};
        for (int b = 0; b * spb < 17.5; ++b) {
            const float r = roots[(b / 4) % 4];
            const float accent = (b % 4 == 0) ? 0.28f : ((b % 2 == 0) ? 0.22f : 0.17f);
            AddPluckedNote(tr, rng, b * spb, r, accent, 1.1f, 0.40f, -0.2f);
            AddPluckedNote(tr, rng, b * spb + 0.004, r * 2.0f, accent * 0.85f, 1.0f, 0.45f, 0.0f);
            AddPluckedNote(tr, rng, b * spb + 0.008, r * 2.5f, accent * 0.75f, 0.9f, 0.45f, 0.2f);
        }
        ApplyMasteringLimiter(tr, 1.0f);
        songs.push_back(std::move(tr));
    }

    // 10. Drum & Bass / Jungle Breakbeat (172 BPM)
    {
        auto tr = MakeEmpty("10. Drum & Bass Breakbeat (172 BPM)", 172.0f, 16.0, 0.55f, true);
        const double spb = 60.0 / 172.0;
        for (int bar = 0; bar * 4 * spb < 15.6; ++bar) {
            const double t0 = bar * 4.0 * spb;
            AddKick(tr, t0 + 0.0 * spb, 0.90f);
            AddSnare(tr, rng, t0 + 1.0 * spb, 0.88f, 235.0f, 24.0f);
            AddKick(tr, t0 + 2.5 * spb, 0.85f);
            AddSnare(tr, rng, t0 + 3.0 * spb, 0.90f, 235.0f, 24.0f);
            AddSnare(tr, rng, t0 + 1.75 * spb, 0.45f, 260.0f, 30.0f);
            AddSnare(tr, rng, t0 + 3.75 * spb, 0.42f, 260.0f, 30.0f);
            for (int e = 0; e < 8; ++e) AddCymbal(tr, t0 + e * 0.5 * spb, 0.25f, 60.0f);
        }
        ApplyMasteringLimiter(tr, 1.7f);
        songs.push_back(std::move(tr));
    }

    // 11. Reggae / Dub One-Drop — NO KICK ON BEAT 1! (82 BPM)
    {
        auto tr = MakeEmpty("11. Reggae One-Drop - No Beat-1 Kick (82 BPM)", 82.0f, 18.0, 0.50f, true);
        const double spb = 60.0 / 82.0;
        for (int bar = 0; bar * 4 * spb < 17.5; ++bar) {
            const double t0 = bar * 4.0 * spb;
            // Iconic One-Drop: NO kick on beat 0! Kick + rimshot snare drop on beat 2!
            AddKick(tr, t0 + 2.0 * spb, 0.92f, 115.0f, 44.0f, 9.0f);
            AddSnare(tr, rng, t0 + 2.0 * spb, 0.72f, 310.0f, 28.0f);
            // Skank guitar chops on the upbeats (0.5, 1.5, 2.5, 3.5)
            for (int b = 0; b < 4; ++b) {
                AddCymbal(tr, t0 + b * spb, 0.16f, 55.0f);
                AddPluckedNote(tr, rng, t0 + (b + 0.5) * spb, 392.0f, 0.45f, 0.16f, 0.85f, 0.35f);
                AddPluckedNote(tr, rng, t0 + (b + 0.5) * spb, 493.88f, 0.38f, 0.16f, 0.85f, -0.35f);
            }
            // Dub bassline on 0 and 2.5
            AddPluckedNote(tr, rng, t0 + 0.0 * spb, 65.4f, 0.65f, 0.7f, 0.35f, 0.0f);
            AddPluckedNote(tr, rng, t0 + 2.5 * spb, 73.4f, 0.55f, 0.5f, 0.35f, 0.0f);
        }
        ApplyMasteringLimiter(tr, 1.25f);
        songs.push_back(std::move(tr));
    }

    // 12. Swing Jazz Trio — Swung Ride + Walking Upright Bass + Piano Comping (132 BPM)
    {
        auto tr = MakeEmpty("12. Swing Jazz Trio - Swung Ride + Walking Bass (132 BPM)", 132.0f, 16.0, 0.50f);
        const double spb = 60.0 / 132.0;
        const float walk_notes[8] = {87.31f, 98.0f, 110.0f, 116.54f, 130.81f, 116.54f, 110.0f, 98.0f};
        for (int b = 0; b * spb < 15.6; ++b) {
            const double tb = b * spb;
            // Walking upright bass on every quarter note!
            AddPluckedNote(tr, rng, tb, walk_notes[b % 8], 0.62f, 0.42f, 0.42f, -0.15f);
            // Classic swung ride cymbal: Ding, Ding-a, Ding, Ding-a (triplet 0.67 swing!)
            AddCymbal(tr, tb, 0.32f, 22.0f, 0.4f);
            if (b % 2 == 1) {
                AddCymbal(tr, tb + 0.67 * spb, 0.24f, 34.0f, 0.4f);
                AddCymbal(tr, tb, 0.22f, 48.0f, -0.35f);  // hi-hat chick on 2 & 4
            }
            // Syncopated piano comping
            if (b % 4 == 0 || b % 4 == 2) {
                AddPluckedNote(tr, rng, tb + 0.67 * spb, 349.23f, 0.28f, 0.35f, 0.55f, 0.3f);
                AddPluckedNote(tr, rng, tb + 0.67 * spb, 440.0f, 0.25f, 0.35f, 0.55f, 0.3f);
            }
        }
        ApplyMasteringLimiter(tr, 1.15f);
        songs.push_back(std::move(tr));
    }

    // 13. House Groove with 4-Bar Drumless Breakdown & Drop (124 BPM)
    {
        auto tr = MakeEmpty("13. House w/ 4-Bar Breakdown -> Drop (124 BPM)", 124.0f, 20.0, 0.65f);
        const double spb = 60.0 / 124.0;
        for (int b = 0; b * spb < 19.8; ++b) {
            const bool breakdown = (b >= 16 && b < 24);  // 2-bar (8 beats) drumless pad breakdown
            if (!breakdown) {
                AddKick(tr, b * spb, 0.85f);
                AddCymbal(tr, (b + 0.5) * spb, 0.28f, 45.0f);
                if (b % 2 == 1) AddSnare(tr, rng, b * spb, 0.55f, 220.0f, 22.0f);
            }
        }
        AddVibratoVocalAndPad(tr, 196.0f, 0.26f);
        ApplyMasteringLimiter(tr, 1.4f);
        songs.push_back(std::move(tr));
    }

    // 14. DJ Tempo Transition (116 BPM -> 128 BPM halfway through!)
    {
        auto tr = MakeEmpty("14. DJ Tempo Transition (116 -> 128 BPM)", 128.0f, 22.0, 0.60f);
        double t = 0.0;
        int b = 0;
        while (t < 21.6) {
            const double cur_bpm = (t < 9.5) ? 116.0 : 128.0;
            const double spb = 60.0 / cur_bpm;
            AddKick(tr, t, 0.85f);
            if (b % 2 == 1) AddSnare(tr, rng, t, 0.55f);
            AddCymbal(tr, t + 0.5 * spb, 0.26f, 45.0f);
            t += spb;
            ++b;
        }
        ApplyMasteringLimiter(tr, 1.3f);
        songs.push_back(std::move(tr));
    }

    // 15. Classical 3/4 Waltz — Triple Meter, NO DRUMS (96 BPM)
    {
        auto tr = MakeEmpty("15. Classical 3/4 Waltz - NO DRUMS (96 BPM)", 96.0f, 18.0, 0.55f);
        const double spb = 60.0 / 96.0;
        const float bass_roots[4] = {130.81f, 98.0f, 110.0f, 146.83f};
        for (int bar = 0; bar * 3 * spb < 17.4; ++bar) {
            const double t0 = bar * 3.0 * spb;
            const float r = bass_roots[bar % 4];
            // Beat 1: deep piano/cello bass (OOM)
            AddPluckedNote(tr, rng, t0 + 0.0 * spb, r, 0.55f, 0.70f, 0.42f, -0.2f);
            // Beats 2 & 3: crisp mid chords (PAH - PAH)
            for (int k = 1; k <= 2; ++k) {
                AddPluckedNote(tr, rng, t0 + k * spb, r * 2.0f, 0.36f, 0.35f, 0.52f, 0.15f);
                AddPluckedNote(tr, rng, t0 + k * spb + 0.003, r * 2.5f, 0.32f, 0.35f, 0.52f, 0.25f);
                AddPluckedNote(tr, rng, t0 + k * spb + 0.006, r * 3.0f, 0.28f, 0.35f, 0.52f, -0.15f);
            }
        }
        ApplyMasteringLimiter(tr, 1.15f);
        songs.push_back(std::move(tr));
    }

    // 16. Lo-Fi Hip-Hop — Muffled Low-Pass Drums + Dusty Vinyl Crackle + Lazy Swing (84 BPM)
    {
        auto tr = MakeEmpty("16. Lo-Fi Hip-Hop Muffled + Vinyl + Swing (84 BPM)", 84.0f, 18.0, 0.55f, true);
        const double spb = 60.0 / 84.0;
        for (int bar = 0; bar * 4 * spb < 17.4; ++bar) {
            const double t0 = bar * 4.0 * spb;
            AddKick(tr, t0 + 0.0 * spb, 0.85f, 105.0f, 46.0f, 11.0f);
            AddKick(tr, t0 + 2.60 * spb, 0.65f, 100.0f, 46.0f, 12.0f);  // lazy late offbeat kick!
            AddSnare(tr, rng, t0 + 1.03 * spb, 0.70f, 175.0f, 16.0f);   // J Dilla ~20ms late snare!
            AddSnare(tr, rng, t0 + 3.02 * spb, 0.72f, 175.0f, 16.0f);
            for (int e = 0; e < 8; ++e) {
                const double swing_off = (e % 2 == 1) ? 0.08 : 0.0;
                AddCymbal(tr, t0 + (e * 0.5 + swing_off) * spb, 0.16f, 55.0f);
            }
            // Warm Rhodes chord on beats 0 and 2
            const float root = (bar % 2 == 0) ? 220.0f : 174.61f;
            AddPluckedNote(tr, rng, t0 + 0.0 * spb, root, 0.35f, 1.4f, 0.28f, -0.25f);
            AddPluckedNote(tr, rng, t0 + 0.0 * spb, root * 1.25f, 0.30f, 1.4f, 0.28f, 0.25f);
            AddPluckedNote(tr, rng, t0 + 2.0 * spb, root * 1.50f, 0.28f, 1.2f, 0.28f, 0.15f);
        }
        // Heavy lo-fi low-pass filter (muffles transients!) + continuous vinyl crackle & hiss
        ApplyLowpassInPlace(tr, 0.18f);
        for (size_t i = 0; i < tr.left.size(); ++i) {
            const float hiss = rng.NextSigned() * 0.025f;
            const float pop = (rng.Next01() > 0.9992f) ? (rng.NextSigned() * 0.22f) : 0.0f;
            tr.left[i] += hiss + pop;
            tr.right[i] += hiss * 0.9f + pop * 0.7f;
        }
        ApplyMasteringLimiter(tr, 1.4f);
        songs.push_back(std::move(tr));
    }

    // 17. Latin Reggaeton / Dembow Syncopation (96 BPM)
    {
        auto tr = MakeEmpty("17. Reggaeton / Dembow Tresillo Groove (96 BPM)", 96.0f, 16.0, 0.60f);
        const double spb = 60.0 / 96.0;
        for (int bar = 0; bar * 4 * spb < 15.6; ++bar) {
            const double t0 = bar * 4.0 * spb;
            // Classic dembow: 4-on-floor kick + 3+3+2 syncopated snare (0.75, 1.5, 2.75, 3.5)
            for (int b = 0; b < 4; ++b) AddKick(tr, t0 + b * spb, 0.88f, 130.0f, 50.0f, 12.0f);
            AddSnare(tr, rng, t0 + 0.75 * spb, 0.82f, 240.0f, 24.0f);
            AddSnare(tr, rng, t0 + 1.50 * spb, 0.78f, 220.0f, 24.0f);
            AddSnare(tr, rng, t0 + 2.75 * spb, 0.82f, 240.0f, 24.0f);
            AddSnare(tr, rng, t0 + 3.50 * spb, 0.78f, 220.0f, 24.0f);
            AddPluckedNote(tr, rng, t0 + 0.0 * spb, 146.83f, 0.42f, 0.5f, 0.65f, -0.3f);
            AddPluckedNote(tr, rng, t0 + 1.5 * spb, 174.61f, 0.38f, 0.5f, 0.65f, 0.3f);
        }
        AddVibratoVocalAndPad(tr, 293.66f, 0.22f);
        ApplyMasteringLimiter(tr, 1.6f);
        songs.push_back(std::move(tr));
    }

    // 18. Shoegaze / Dream Pop — Buried Drums under Loud Dense Wall of Guitars & Pads (122 BPM)
    {
        auto tr = MakeEmpty("18. Shoegaze Wall-of-Sound Buried Drums (122 BPM)", 122.0f, 16.0, 0.50f);
        const double spb = 60.0 / 122.0;
        // Loud continuous washed-out guitars & vocal drone
        AddVibratoVocalAndPad(tr, 196.0f, 0.52f, 4.8f);
        AddVibratoVocalAndPad(tr, 293.66f, 0.42f, 6.1f);
        for (int bar = 0; bar * 4 * spb < 15.6; ++bar) {
            const double t0 = bar * 4.0 * spb;
            // Drums intentionally buried quiet (-9 dB under guitar wash!)
            AddKick(tr, t0 + 0.0 * spb, 0.34f);
            AddKick(tr, t0 + 2.0 * spb, 0.30f);
            AddKick(tr, t0 + 2.5 * spb, 0.26f);
            AddSnare(tr, rng, t0 + 1.0 * spb, 0.36f, 195.0f, 14.0f);
            AddSnare(tr, rng, t0 + 3.0 * spb, 0.36f, 195.0f, 14.0f);
            for (int e = 0; e < 8; ++e) AddCymbal(tr, t0 + e * 0.5 * spb, 0.14f, 16.0f, 0.2f);
            AddPluckedNote(tr, rng, t0 + 0.0 * spb, 196.0f, 0.38f, 1.8f, 0.85f, -0.5f);
            AddPluckedNote(tr, rng, t0 + 2.0 * spb, 246.94f, 0.36f, 1.8f, 0.85f, 0.5f);
        }
        ApplyMasteringLimiter(tr, 2.2f);
        songs.push_back(std::move(tr));
    }

    // 19. Classical Bowed Strings Ostinato — Slow 55ms Attack, NO DRUMS (108 BPM)
    {
        auto tr = MakeEmpty("19. Classical Bowed Strings - Slow Attack (108 BPM)", 108.0f, 18.0, 0.50f);
        const double spb = 60.0 / 108.0;
        const float cello_notes[8] = {130.81f, 146.83f, 164.81f, 196.0f, 174.61f, 164.81f, 146.83f, 130.81f};
        for (int b = 0; b * spb < 17.4; ++b) {
            const float f = cello_notes[b % 8];
            const float accent = (b % 4 == 0) ? 0.55f : 0.40f;
            AddBowedString(tr, b * spb, f, accent, static_cast<float>(spb * 0.88), -0.3f);
            AddBowedString(tr, b * spb, f * 2.0f, accent * 0.55f, static_cast<float>(spb * 0.82), 0.3f);
        }
        ApplyMasteringLimiter(tr, 1.1f);
        songs.push_back(std::move(tr));
    }

    // 20. Quiet Volume (-30 dBFS) Indie Rock — Simulates 10-15% Windows System Volume! (115 BPM)
    {
        auto tr = MakeEmpty("20. Quiet -30 dBFS Loopback Indie Rock (115 BPM)", 115.0f, 16.0, 0.60f);
        const double spb = 60.0 / 115.0;
        for (int bar = 0; bar * 4 * spb < 15.6; ++bar) {
            const double t0 = bar * 4.0 * spb;
            AddKick(tr, t0 + 0.0 * spb, 0.80f);
            AddKick(tr, t0 + 2.0 * spb, 0.72f);
            AddSnare(tr, rng, t0 + 1.0 * spb, 0.80f);
            AddSnare(tr, rng, t0 + 3.0 * spb, 0.82f);
            for (int e = 0; e < 8; ++e) AddCymbal(tr, t0 + e * 0.5 * spb, 0.22f, 42.0f);
            AddPluckedNote(tr, rng, t0 + 0.0 * spb, 164.81f, 0.40f, 1.0f, 0.75f, -0.3f);
            AddPluckedNote(tr, rng, t0 + 2.0 * spb, 196.0f, 0.38f, 1.0f, 0.75f, 0.3f);
        }
        ApplyMasteringLimiter(tr, 1.3f);
        // Scale down by -30 dB (x0.0316)!
        for (size_t i = 0; i < tr.left.size(); ++i) {
            tr.left[i] *= 0.0316f;
            tr.right[i] *= 0.0316f;
        }
        songs.push_back(std::move(tr));
    }

    // 21. Negative Control — Pure Unmodulated Ambient Drone (NO Beat!)
    {
        auto tr = MakeEmpty("21. [Negative Control] Pure Ambient Drone (No Beat)", 0.0f, 14.0, 0.0f, false, true);
        AddVibratoVocalAndPad(tr, 146.83f, 0.30f, 4.5f);
        for (size_t i = 0; i < tr.left.size(); ++i) {
            tr.left[i] += rng.NextSigned() * 0.02f;
            tr.right[i] += rng.NextSigned() * 0.02f;
        }
        songs.push_back(std::move(tr));
    }

    return songs;
}

struct EvalResult {
    float final_bpm = 0.0f;
    float avg_conf_second_half = 0.0f;
    float max_legacy_bass = 0.0f;
    float avg_onset = 0.0f;
    int beat_triggers = 0;
    float avg_peak_comb = 0.0f;
    float avg_z_score = 0.0f;
    float avg_phase_coh = 0.0f;
    float avg_lock_stab = 0.0f;
    bool passed = false;
};

EvalResult RunTrackThroughAnalyzer(const StereoTrack& tr, bool jitter_fps) {
    md::audio::BeatAnalyzer analyzer(kSr);
    md::audio::ReactivityConfig cfg{};

    const size_t total = tr.left.size();
    size_t cursor = 0;
    int frame_i = 0;

    double conf_sum = 0.0;
    double comb_sum = 0.0, z_sum = 0.0, coh_sum = 0.0, stab_sum = 0.0;
    int conf_cnt = 0;
    double onset_sum = 0.0;
    int onset_cnt = 0;
    float max_bass = 0.0f;
    int triggers = 0;

    // Simulate realistic render frame cadence (either 60 FPS or wildly varying 35..144 FPS!)
    const size_t jitter_hops[5] = {333, 800, 1370, 533, 960};

    while (cursor < total) {
        const size_t chunk = std::min(total - cursor, jitter_fps ? jitter_hops[frame_i % 5] : static_cast<size_t>(800));
        const float dt = static_cast<float>(chunk) / static_cast<float>(kSr);

        const auto& fr = analyzer.Process(tr.left.data() + cursor, tr.right.data() + cursor, chunk, dt, cfg);
        cursor += chunk;
        ++frame_i;

        if (cursor >= total / 2) {
            conf_sum += fr.bpm_confidence;
            const auto& d = analyzer.LastDiagnostics();
            comb_sum += d.max_inst;
            z_sum += d.z_score;
            coh_sum += d.phase_coh;
            stab_sum += d.lock_stability;
            ++conf_cnt;
        }
        onset_sum += fr.onset;
        ++onset_cnt;
        max_bass = std::max(max_bass, fr.bass);
        if (fr.beat_triggered) ++triggers;
    }

    EvalResult r;
    r.final_bpm = analyzer.CurrentFrame().bpm;
    r.avg_conf_second_half = conf_cnt ? static_cast<float>(conf_sum / conf_cnt) : 0.0f;
    r.avg_peak_comb = conf_cnt ? static_cast<float>(comb_sum / conf_cnt) : 0.0f;
    r.avg_z_score = conf_cnt ? static_cast<float>(z_sum / conf_cnt) : 0.0f;
    r.avg_phase_coh = conf_cnt ? static_cast<float>(coh_sum / conf_cnt) : 0.0f;
    r.avg_lock_stab = conf_cnt ? static_cast<float>(stab_sum / conf_cnt) : 0.0f;
    r.max_legacy_bass = max_bass;
    r.avg_onset = onset_cnt ? static_cast<float>(onset_sum / onset_cnt) : 0.0f;
    r.beat_triggers = triggers;

    if (tr.is_negative_control) {
        // Negative control MUST report low confidence (< 0.40) so we know confidence is genuinely calibrated!
        r.passed = (r.avg_conf_second_half < 0.40f);
    } else if (tr.true_bpm > 0.0f) {
        auto close_to = [](float est, float target) {
            return std::fabs(est - target) / target <= 0.04f;  // Within +-4% accuracy!
        };
        bool bpm_ok = close_to(r.final_bpm, tr.true_bpm);
        if (!bpm_ok && tr.allow_octave_match) {
            bpm_ok = close_to(r.final_bpm, tr.true_bpm * 0.5f) || close_to(r.final_bpm, tr.true_bpm * 2.0f);
        }
        const bool conf_ok = (r.avg_conf_second_half >= tr.min_expected_conf);
        const bool punch_ok = (r.max_legacy_bass >= 1.65f);
        r.passed = bpm_ok && conf_ok && punch_ok;
    } else {
        r.passed = true;
    }
    return r;
}

// Decodes real .wav / .mp3 / .flac files into 48 kHz stereo float for CLI testing
bool LoadAudioFileTo48kStereo(const std::filesystem::path& path, StereoTrack& out) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    std::vector<float> interleaved;
    uint32_t channels = 0;
    uint32_t sr = 0;
    uint64_t frames = 0;

    if (ext == ".wav") {
        float* data = drwav_open_file_and_read_pcm_frames_f32(path.string().c_str(), &channels, &sr, &frames, nullptr);
        if (!data) return false;
        interleaved.assign(data, data + frames * channels);
        drwav_free(data, nullptr);
    } else if (ext == ".mp3") {
        drmp3_config cfg{};
        float* data = drmp3_open_file_and_read_pcm_frames_f32(path.string().c_str(), &cfg, &frames, nullptr);
        if (!data) return false;
        channels = cfg.channels;
        sr = cfg.sampleRate;
        interleaved.assign(data, data + frames * channels);
        drmp3_free(data, nullptr);
    } else if (ext == ".flac") {
        float* data = drflac_open_file_and_read_pcm_frames_f32(path.string().c_str(), &channels, &sr, &frames, nullptr);
        if (!data) return false;
        interleaved.assign(data, data + frames * channels);
        drflac_free(data, nullptr);
    } else {
        return false;
    }

    if (frames < 4096 || channels == 0 || sr == 0) return false;

    // Analyze up to first 60 seconds (enough to lock any song cleanly)
    const uint64_t max_src_frames = std::min<uint64_t>(frames, static_cast<uint64_t>(sr) * 60);
    const double ratio = static_cast<double>(sr) / static_cast<double>(kSr);
    const size_t out_frames = static_cast<size_t>(static_cast<double>(max_src_frames) / ratio);

    out = StereoTrack{};
    out.name = path.filename().string();
    out.left.resize(out_frames);
    out.right.resize(out_frames);

    for (size_t i = 0; i < out_frames; ++i) {
        const double sp = static_cast<double>(i) * ratio;
        const size_t i0 = std::min<size_t>(static_cast<size_t>(sp), static_cast<size_t>(max_src_frames - 1));
        const size_t i1 = std::min<size_t>(i0 + 1, static_cast<size_t>(max_src_frames - 1));
        const float frac = static_cast<float>(sp - static_cast<double>(i0));

        const float l0 = interleaved[i0 * channels];
        const float l1 = interleaved[i1 * channels];
        const float r0 = (channels >= 2) ? interleaved[i0 * channels + 1] : l0;
        const float r1 = (channels >= 2) ? interleaved[i1 * channels + 1] : l1;
        out.left[i] = l0 + (l1 - l0) * frac;
        out.right[i] = r0 + (r1 - r0) * frac;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    // Optional CLI mode: pass a real audio file or folder of .mp3/.wav/.flac songs!
    if (argc > 1) {
        std::filesystem::path target(argv[1]);
        std::vector<std::filesystem::path> files;
        if (std::filesystem::is_regular_file(target)) {
            files.push_back(target);
        } else if (std::filesystem::is_directory(target)) {
            for (const auto& entry : std::filesystem::recursive_directory_iterator(target)) {
                if (!entry.is_regular_file()) continue;
                std::string ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (ext == ".mp3" || ext == ".wav" || ext == ".flac") files.push_back(entry.path());
            }
        }
        std::cout << "=== REAL AUDIO FILE BPM & BEAT BENCHMARK (" << files.size() << " files) ===\n";
        for (const auto& f : files) {
            StereoTrack tr;
            if (!LoadAudioFileTo48kStereo(f, tr)) {
                std::cout << "[SKIP] " << f.filename().string() << " (decode failed)\n";
                continue;
            }
            const auto res = RunTrackThroughAnalyzer(tr, false);
            std::printf("%-46s | BPM: %5.1f | Conf: %5.1f%% | Pk:%.2f Z:%4.1f Coh:%.2f Stb:%.2f\n",
                        tr.name.substr(0, 46).c_str(), res.final_bpm, res.avg_conf_second_half * 100.0f,
                        res.avg_peak_comb, res.avg_z_score, res.avg_phase_coh, res.avg_lock_stab);
        }
        return 0;
    }

    // Automated 21-Track Multi-Genre Benchmark Suite (tested at BOTH steady 60 FPS and erratic 35-144 FPS!)
    auto songs = BuildSongTestSuite();
    int failures = 0;

    std::cout << "==================================================================================================\n";
    std::cout << "  MILKDROP NEXT — 21-TRACK MULTI-GENRE BPM & BEAT DETECTION BENCHMARK\n";
    std::cout << "==================================================================================================\n";
    std::printf("%-55s | %6s | %6s | %6s | %7s | %s\n",
                "Track", "True", "EstBPM", "Conf%", "MaxBass", "Status");
    std::cout << "--------------------------------------------------------------------------------------------------\n";

    for (size_t i = 0; i < songs.size(); ++i) {
        // Test half of the songs with erratic 35..144 FPS chunk jitter to prove FPS immunity!
        const bool jitter = (i % 2 == 1);
        const auto res = RunTrackThroughAnalyzer(songs[i], jitter);
        if (!res.passed) ++failures;

        char true_buf[16];
        if (songs[i].is_negative_control) std::snprintf(true_buf, sizeof(true_buf), "NONE");
        else std::snprintf(true_buf, sizeof(true_buf), "%.1f", songs[i].true_bpm);

        std::printf("%-55s | %6s | %6.1f | %5.1f%% | %7.2f | %s%s (Pk:%.2f Z:%4.1f)\n",
                    songs[i].name.c_str(), true_buf, res.final_bpm,
                    res.avg_conf_second_half * 100.0f, res.max_legacy_bass,
                    res.passed ? "PASS" : "FAIL",
                    jitter ? " (jitter-FPS)" : "",
                    res.avg_peak_comb, res.avg_z_score);
    }
    std::cout << "==================================================================================================\n";

    if (failures == 0) {
        std::cout << "ALL " << songs.size() << " TRACKS PASSED!\n";
        return 0;
    }
    std::cerr << failures << " / " << songs.size() << " TRACK(S) FAILED!\n";
    return 1;
}
