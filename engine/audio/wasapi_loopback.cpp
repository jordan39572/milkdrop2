#include "engine/audio/wasapi_loopback.h"

#ifdef _WIN32

#include <windows.h>
#include <initguid.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <avrt.h>
#include <propkeydef.h>
#include <functiondiscoverykeys_devpkey.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace md::audio {

namespace {

template <typename T>
void SafeRelease(T*& ptr) {
    if (ptr) {
        ptr->Release();
        ptr = nullptr;
    }
}

std::string WideToUtf8(const wchar_t* wide) {
    if (!wide || !*wide) return {};
    const int len = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 1) return {};
    std::string out(static_cast<size_t>(len - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide, -1, out.data(), len, nullptr, nullptr);
    return out;
}

bool IsFloatFormat(const WAVEFORMATEX* fmt) {
    if (fmt->wFormatTag == WAVE_FORMAT_IEEE_FLOAT) return true;
    if (fmt->wFormatTag == WAVE_FORMAT_EXTENSIBLE && fmt->cbSize >= 22) {
        const auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(fmt);
        return IsEqualGUID(ext->SubFormat, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT) != 0;
    }
    return false;
}

bool IsPcmFormat(const WAVEFORMATEX* fmt) {
    if (fmt->wFormatTag == WAVE_FORMAT_PCM) return true;
    if (fmt->wFormatTag == WAVE_FORMAT_EXTENSIBLE && fmt->cbSize >= 22) {
        const auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(fmt);
        return IsEqualGUID(ext->SubFormat, KSDATAFORMAT_SUBTYPE_PCM) != 0;
    }
    return false;
}

}  // namespace

WasapiLoopbackSource::WasapiLoopbackSource(uint32_t target_sample_rate)
    : target_sample_rate_(target_sample_rate) {}

WasapiLoopbackSource::~WasapiLoopbackSource() {
    Stop();
}

bool WasapiLoopbackSource::Start() {
    if (running_.load(std::memory_order_acquire)) return true;
    stop_requested_.store(false, std::memory_order_release);
    ring_.Clear();
    SetError("");
    running_.store(true, std::memory_order_release);
    thread_ = std::thread(&WasapiLoopbackSource::CaptureThreadMain, this);
    return true;
}

void WasapiLoopbackSource::Stop() {
    stop_requested_.store(true, std::memory_order_release);
    if (thread_.joinable()) {
        thread_.join();
    }
    running_.store(false, std::memory_order_release);
}

std::string WasapiLoopbackSource::Name() const {
    std::lock_guard<std::mutex> lock(info_mutex_);
    return device_name_;
}

std::string WasapiLoopbackSource::LastError() const {
    std::lock_guard<std::mutex> lock(info_mutex_);
    return last_error_;
}

void WasapiLoopbackSource::SetError(const std::string& err) {
    std::lock_guard<std::mutex> lock(info_mutex_);
    last_error_ = err;
}

size_t WasapiLoopbackSource::PullStereo(float* out_l, float* out_r, size_t max_frames) {
    if (!out_l || !out_r || max_frames == 0) return 0;
    return ring_.Pop(out_l, out_r, max_frames);
}

void WasapiLoopbackSource::CaptureThreadMain() {
    const HRESULT hr_co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool co_init = SUCCEEDED(hr_co);

    DWORD task_index = 0;
    HANDLE mmcss = AvSetMmThreadCharacteristicsW(L"Pro Audio", &task_index);

    std::vector<float> tmp_l;
    std::vector<float> tmp_r;
    std::vector<float> resamp_l;
    std::vector<float> resamp_r;

    while (!stop_requested_.load(std::memory_order_acquire)) {
        IMMDeviceEnumerator* enumerator = nullptr;
        IMMDevice* device = nullptr;
        IAudioClient* audio_client = nullptr;
        IAudioCaptureClient* capture_client = nullptr;
        WAVEFORMATEX* mix_fmt = nullptr;

        HRESULT hr = CoCreateInstance(
            __uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
            __uuidof(IMMDeviceEnumerator), reinterpret_cast<void**>(&enumerator));
        if (FAILED(hr) || !enumerator) {
            SetError("Failed to create MMDeviceEnumerator.");
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            continue;
        }

        hr = enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &device);
        if (FAILED(hr) || !device) {
            SetError("No default Windows audio output device found.");
            SafeRelease(enumerator);
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            continue;
        }

        // Fetch friendly device name for UI display
        IPropertyStore* props = nullptr;
        if (SUCCEEDED(device->OpenPropertyStore(STGM_READ, &props)) && props) {
            PROPVARIANT var_name;
            PropVariantInit(&var_name);
            if (SUCCEEDED(props->GetValue(PKEY_Device_FriendlyName, &var_name)) &&
                var_name.vt == VT_LPWSTR && var_name.pwszVal) {
                std::lock_guard<std::mutex> lock(info_mutex_);
                device_name_ = "WASAPI: " + WideToUtf8(var_name.pwszVal);
            }
            PropVariantClear(&var_name);
            SafeRelease(props);
        }

        hr = device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                              reinterpret_cast<void**>(&audio_client));
        if (FAILED(hr) || !audio_client) {
            SetError("Failed to activate WASAPI IAudioClient.");
            SafeRelease(device);
            SafeRelease(enumerator);
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            continue;
        }

        hr = audio_client->GetMixFormat(&mix_fmt);
        if (FAILED(hr) || !mix_fmt) {
            SetError("Failed to query WASAPI mix format.");
            SafeRelease(audio_client);
            SafeRelease(device);
            SafeRelease(enumerator);
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            continue;
        }

        const REFERENCE_TIME buffer_duration = 400000;  // 40 ms
        hr = audio_client->Initialize(
            AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_LOOPBACK,
            buffer_duration, 0, mix_fmt, nullptr);
        if (FAILED(hr)) {
            SetError("Failed to initialize WASAPI loopback client.");
            CoTaskMemFree(mix_fmt);
            SafeRelease(audio_client);
            SafeRelease(device);
            SafeRelease(enumerator);
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            continue;
        }

        hr = audio_client->GetService(__uuidof(IAudioCaptureClient),
                                      reinterpret_cast<void**>(&capture_client));
        if (FAILED(hr) || !capture_client) {
            SetError("Failed to acquire IAudioCaptureClient.");
            CoTaskMemFree(mix_fmt);
            SafeRelease(audio_client);
            SafeRelease(device);
            SafeRelease(enumerator);
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            continue;
        }

        hr = audio_client->Start();
        if (FAILED(hr)) {
            SetError("Failed to start WASAPI loopback stream.");
            SafeRelease(capture_client);
            CoTaskMemFree(mix_fmt);
            SafeRelease(audio_client);
            SafeRelease(device);
            SafeRelease(enumerator);
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            continue;
        }

        SetError("");

        const uint32_t src_rate = mix_fmt->nSamplesPerSec;
        const uint16_t channels = std::max<uint16_t>(1, mix_fmt->nChannels);
        const bool is_float = IsFloatFormat(mix_fmt);
        const bool is_pcm = IsPcmFormat(mix_fmt);
        const uint16_t bits = mix_fmt->wBitsPerSample;

        bool device_lost = false;
        while (!stop_requested_.load(std::memory_order_acquire) && !device_lost) {
            UINT32 packet_len = 0;
            hr = capture_client->GetNextPacketSize(&packet_len);
            if (hr == AUDCLNT_E_DEVICE_INVALIDATED) {
                device_lost = true;
                break;
            }
            if (FAILED(hr)) break;

            if (packet_len == 0) {
                // Inject quiet silence frames on idle output so trails decay smoothly
                constexpr size_t kIdleFrames = 240;  // 5 ms @ 48 kHz
                tmp_l.assign(kIdleFrames, 0.0f);
                tmp_r.assign(kIdleFrames, 0.0f);
                ring_.Push(tmp_l.data(), tmp_r.data(), kIdleFrames);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }

            while (packet_len > 0 && !stop_requested_.load(std::memory_order_acquire)) {
                BYTE* data = nullptr;
                UINT32 frames_avail = 0;
                DWORD flags = 0;
                hr = capture_client->GetBuffer(&data, &frames_avail, &flags, nullptr, nullptr);
                if (hr == AUDCLNT_E_DEVICE_INVALIDATED) {
                    device_lost = true;
                    break;
                }
                if (FAILED(hr)) {
                    device_lost = true;
                    break;
                }

                tmp_l.resize(frames_avail);
                tmp_r.resize(frames_avail);

                if ((flags & AUDCLNT_BUFFERFLAGS_SILENT) || !data) {
                    std::fill(tmp_l.begin(), tmp_l.end(), 0.0f);
                    std::fill(tmp_r.begin(), tmp_r.end(), 0.0f);
                } else if (is_float && bits == 32) {
                    const auto* f = reinterpret_cast<const float*>(data);
                    for (UINT32 i = 0; i < frames_avail; ++i) {
                        const float ch0 = f[i * channels];
                        const float ch1 = (channels >= 2) ? f[i * channels + 1] : ch0;
                        tmp_l[i] = ch0;
                        tmp_r[i] = ch1;
                    }
                } else if (is_pcm && bits == 16) {
                    const auto* s = reinterpret_cast<const int16_t*>(data);
                    constexpr float kScale = 1.0f / 32768.0f;
                    for (UINT32 i = 0; i < frames_avail; ++i) {
                        const float ch0 = static_cast<float>(s[i * channels]) * kScale;
                        const float ch1 = (channels >= 2) ? static_cast<float>(s[i * channels + 1]) * kScale : ch0;
                        tmp_l[i] = ch0;
                        tmp_r[i] = ch1;
                    }
                } else if (is_pcm && bits == 32) {
                    const auto* s = reinterpret_cast<const int32_t*>(data);
                    constexpr float kScale = 1.0f / 2147483648.0f;
                    for (UINT32 i = 0; i < frames_avail; ++i) {
                        const float ch0 = static_cast<float>(s[i * channels]) * kScale;
                        const float ch1 = (channels >= 2) ? static_cast<float>(s[i * channels + 1]) * kScale : ch0;
                        tmp_l[i] = ch0;
                        tmp_r[i] = ch1;
                    }
                } else {
                    std::fill(tmp_l.begin(), tmp_l.end(), 0.0f);
                    std::fill(tmp_r.begin(), tmp_r.end(), 0.0f);
                }

                capture_client->ReleaseBuffer(frames_avail);

                if (src_rate == target_sample_rate_ || frames_avail < 2) {
                    ring_.Push(tmp_l.data(), tmp_r.data(), frames_avail);
                } else {
                    // Linear resample to target_sample_rate_ (48 kHz)
                    const double ratio = static_cast<double>(src_rate) / static_cast<double>(target_sample_rate_);
                    const size_t out_count = std::max<size_t>(
                        1, static_cast<size_t>(std::round(static_cast<double>(frames_avail) / ratio)));
                    resamp_l.resize(out_count);
                    resamp_r.resize(out_count);
                    for (size_t o = 0; o < out_count; ++o) {
                        const double src_pos = static_cast<double>(o) * ratio;
                        const size_t i0 = std::min<size_t>(static_cast<size_t>(src_pos), frames_avail - 1);
                        const size_t i1 = std::min<size_t>(i0 + 1, frames_avail - 1);
                        const float frac = static_cast<float>(src_pos - static_cast<double>(i0));
                        resamp_l[o] = tmp_l[i0] + (tmp_l[i1] - tmp_l[i0]) * frac;
                        resamp_r[o] = tmp_r[i0] + (tmp_r[i1] - tmp_r[i0]) * frac;
                    }
                    ring_.Push(resamp_l.data(), resamp_r.data(), out_count);
                }

                hr = capture_client->GetNextPacketSize(&packet_len);
                if (FAILED(hr)) {
                    device_lost = true;
                    break;
                }
            }
        }

        audio_client->Stop();
        SafeRelease(capture_client);
        CoTaskMemFree(mix_fmt);
        SafeRelease(audio_client);
        SafeRelease(device);
        SafeRelease(enumerator);

        if (device_lost && !stop_requested_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }
    }

    if (mmcss) AvRevertMmThreadCharacteristics(mmcss);
    if (co_init) CoUninitialize();
    running_.store(false, std::memory_order_release);
}

}  // namespace md::audio

#endif  // _WIN32
