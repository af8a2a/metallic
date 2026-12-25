#include "Editor/WindowsDisplayLuminance.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <SDL3/SDL.h>
#include <Windows.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <spdlog/spdlog.h>
#include <optional>
#include <string_view>
#include <vector>

namespace metallic::editor_app_detail {
namespace {

using Microsoft::WRL::ComPtr;
using render::Error;
using render::makeError;
using render::Result;

// DXGI names a GDI source. SDR white belongs to its DisplayConfig target,
// not to the adapter, the primary display or the SDL window at creation.
Result<uint32_t> querySDRWhiteLevel(std::wstring_view deviceName)
{
    constexpr int kMaxDisplayConfigRetries = 8;
    UINT32 pathCount = 0, modeCount = 0;
    std::vector<DISPLAYCONFIG_PATH_INFO> paths;
    std::vector<DISPLAYCONFIG_MODE_INFO> modes;
    bool queried = false;
    for (int attempt = 0; attempt < kMaxDisplayConfigRetries; ++attempt) {
        if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &pathCount, &modeCount) != ERROR_SUCCESS) {
            return makeError(Error::Failure);
        }
        paths.resize(pathCount);
        modes.resize(modeCount);
        const auto status = QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &pathCount, paths.data(),
            &modeCount, modes.data(), nullptr);
        if (status == ERROR_INSUFFICIENT_BUFFER) { continue; } // Topology changed between queries.
        if (status != ERROR_SUCCESS) { return makeError(Error::Failure); }
        paths.resize(pathCount);
        queried = true;
        break;
    }
    if (!queried) { return makeError(Error::OutOfDate); }

    std::optional<uint32_t> level;
    bool hadSourceNameError = false;
    for (const auto& path : paths) {
        DISPLAYCONFIG_SOURCE_DEVICE_NAME source{};
        source.header = {DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME, sizeof(source),
            path.sourceInfo.adapterId, path.sourceInfo.id};
        if (DisplayConfigGetDeviceInfo(&source.header) != ERROR_SUCCESS) {
            hadSourceNameError = true;
            continue;
        }
        if (deviceName != source.viewGdiDeviceName) { continue; }
        DISPLAYCONFIG_SDR_WHITE_LEVEL white{};
        white.header = {DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, sizeof(white),
            path.targetInfo.adapterId, path.targetInfo.id};
        if (DisplayConfigGetDeviceInfo(&white.header) != ERROR_SUCCESS || !white.SDRWhiteLevel) {
            return makeError(Error::Unsupported);
        }
        // A cloned source may drive targets with different reference whites.
        if (level && *level != white.SDRWhiteLevel) { return makeError(Error::Unsupported); }
        level = white.SDRWhiteLevel;
    }
    if (!level) { return makeError(hadSourceNameError ? Error::Failure : Error::OutOfDate); }
    return *level;
}

Result<DXGI_OUTPUT_DESC1> queryOutput(HMONITOR monitor)
{
    // A cached factory can describe the previous desktop after an HDR toggle.
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) { return makeError(Error::Failure); }
    for (UINT i = 0; ; ++i) {
        ComPtr<IDXGIAdapter1> adapter;
        const auto adapterResult = factory->EnumAdapters1(i, &adapter);
        if (adapterResult == DXGI_ERROR_NOT_FOUND) { return makeError(Error::Unsupported); }
        if (FAILED(adapterResult)) { return makeError(Error::Failure); }
        for (UINT j = 0; ; ++j) {
            ComPtr<IDXGIOutput> output;
            const auto outputResult = adapter->EnumOutputs(j, &output);
            if (outputResult == DXGI_ERROR_NOT_FOUND) { break; }
            if (FAILED(outputResult)) { return makeError(Error::Failure); }
            DXGI_OUTPUT_DESC desc{};
            if (FAILED(output->GetDesc(&desc))) { return makeError(Error::Failure); }
            if (!desc.AttachedToDesktop || desc.Monitor != monitor) { continue; }
            ComPtr<IDXGIOutput6> output6;
            if (FAILED(output.As(&output6))) { return makeError(Error::Unsupported); }
            DXGI_OUTPUT_DESC1 hdr{};
            if (FAILED(output6->GetDesc1(&hdr))) { return makeError(Error::Failure); }
            if (hdr.Monitor != monitor || !hdr.AttachedToDesktop) { return makeError(Error::OutOfDate); }
            return hdr;
        }
    }
}

} // namespace

render::Result<render::DisplayLuminanceCapabilities> windowsDisplayLuminance(SDL_Window* window)
{
    const auto hwnd = static_cast<HWND>(SDL_GetPointerProperty(SDL_GetWindowProperties(window),
        SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
    if (!hwnd) { return makeError(Error::Failure); }
    const auto monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONULL);
    if (!monitor) { return makeError(Error::OutOfDate); }
    const auto output = queryOutput(monitor);
    if (!output) { return makeError(output.error()); }
    const bool hdr = output->ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    const auto white = querySDRWhiteLevel(output->DeviceName);
    if (!white) {
        spdlog::warn("[DisplayOutput] Current monitor SDR white unavailable: {}", render::resultToString(white));
    }
    return render::displayLuminanceFromWindows(hdr, white.value_or(0), output->MaxLuminance);
}

} // namespace metallic::editor_app_detail
