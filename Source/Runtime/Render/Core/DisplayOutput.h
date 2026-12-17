#pragma once

#include "Runtime/Render/GAPI/RHITypes.h"

#include <algorithm>
#include <cmath>
#include <optional>

namespace metallic::render {

// Texture encoding is explicit: float storage alone does not imply scene radiance.
enum class DisplayColorEncoding : uint8_t {
    sRGB,
    ExposedLinear,
    scRGB,
    SceneLinear, // Current scene working space; unbounded scene-referred radiance.
    DisplayLinearRec709, // Display-referred Rec.709/D65; bypass scene exposure and grading.
};

inline constexpr float kScRGBReferenceWhiteNits = 80.0f;
inline constexpr float kMaximumDisplayNits = 10000.0f;

struct DisplayOutputParameters {
    DisplayOutputMode mode = DisplayOutputMode::SDR;
    float paperWhiteNits = 203.0f;
    float peakNits = 1000.0f;
    float exposureEV = 0.0f;
    bool calibrationPattern = false;

    bool valid() const
    {
        return (mode == DisplayOutputMode::SDR_sRGB || isHDROutput(mode)) &&
            std::isfinite(paperWhiteNits) && paperWhiteNits >= kScRGBReferenceWhiteNits && paperWhiteNits <= kMaximumDisplayNits &&
            std::isfinite(peakNits) && peakNits >= paperWhiteNits && peakNits <= kMaximumDisplayNits &&
            std::isfinite(exposureEV) && exposureEV >= -20.0f && exposureEV <= 20.0f;
    }

    bool operator==(const DisplayOutputParameters&) const = default;
};

struct DisplayLuminanceCapabilities {
    bool hdrEnabled = false;
    std::optional<float> sdrWhiteNits = std::nullopt;
    std::optional<float> reportedPeakNits = std::nullopt;

    bool exceedsReportedPeak(float nits) const
    {
        return reportedPeakNits && nits > *reportedPeakNits;
    }
};

// DisplayConfig reports white in thousandths of scRGB reference white. DXGI
// reports peak in absolute nits, independent of whether white is available.
inline DisplayLuminanceCapabilities displayLuminanceFromWindows(
    bool hdrEnabled, uint32_t sdrWhiteLevel, float maxLuminance)
{
    DisplayLuminanceCapabilities display{.hdrEnabled = hdrEnabled};
    if (sdrWhiteLevel != 0) {
        display.sdrWhiteNits = kScRGBReferenceWhiteNits * sdrWhiteLevel / 1000.0f;
    }
    if (hdrEnabled && std::isfinite(maxLuminance) && maxLuminance > 0.0f) {
        display.reportedPeakNits = maxLuminance;
    }
    return display;
}

// SDL reports SDR white in scRGB units and headroom relative to that white.
inline DisplayLuminanceCapabilities displayLuminanceFromScRGB(
    bool hdrEnabled, float sdrWhiteLevel, float hdrHeadroom)
{
    DisplayLuminanceCapabilities display{.hdrEnabled = hdrEnabled};
    const float sdrWhiteNits = sdrWhiteLevel * kScRGBReferenceWhiteNits;
    if (std::isfinite(sdrWhiteNits) && sdrWhiteNits > 0.0f) {
        display.sdrWhiteNits = sdrWhiteNits;
        if (hdrEnabled && std::isfinite(hdrHeadroom) && hdrHeadroom > 1.0f) {
            const float peakNits = sdrWhiteNits * hdrHeadroom;
            if (std::isfinite(peakNits)) { display.reportedPeakNits = peakNits; }
        }
    }
    return display;
}

inline DisplayOutputParameters withSystemPaperWhite(
    DisplayOutputParameters output, const DisplayLuminanceCapabilities& display)
{
    if (display.sdrWhiteNits && *display.sdrWhiteNits >= kScRGBReferenceWhiteNits &&
        *display.sdrWhiteNits <= kMaximumDisplayNits) {
        output.paperWhiteNits = *display.sdrWhiteNits;
        output.peakNits = std::max(output.peakNits, output.paperWhiteNits);
    }
    return output;
}

inline std::optional<float> usableReportedDisplayPeak(
    DisplayOutputParameters output, const DisplayLuminanceCapabilities& display)
{
    if (!display.reportedPeakNits) { return std::nullopt; }
    output.peakNits = *display.reportedPeakNits;
    return output.valid() ? display.reportedPeakNits : std::nullopt;
}

} // namespace metallic::render
