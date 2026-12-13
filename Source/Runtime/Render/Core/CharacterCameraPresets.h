#pragma once

#include "json.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>

namespace metallic::render {

enum class CharacterCameraPreset : uint8_t {
    FullBodyFront = 0,
    UpperBodyBust,
    FaceCloseup,
    SideProfile,
    BackDetail,
    LowAngleRunway,
    Count
};

struct CharacterCameraControls {
    CharacterCameraPreset activePreset = CharacterCameraPreset::FullBodyFront;
    float focalLengthMm = 50.0f;           // 35mm full-frame equivalent [24..150 mm]
    float orbitAzimuthOffsetDeg = 0.0f;    // Interactive / turntable horizontal orbit [-180..180 deg]
    float orbitElevationOffsetDeg = 0.0f;  // Interactive vertical orbit [-25..35 deg]
    float distanceScale = 1.0f;            // Framing zoom multiplier [0.55..1.80]
    float targetHeightOffsetM = 0.0f;      // Vertical framing pan [-0.25..0.25 m]
    bool turntableEnabled = false;
    float turntableSpeedDegPerSec = 18.0f; // Continuous 360 deg turntable angular speed [-60..60 deg/s]
    bool turntablePauseOnDrag = true;
    bool turntableSyncLightRig = false;
    // M5.4A Damped World Root Motion Follow-Camera
    bool followCharacterRoot = true;       // Track character's live world root XZ position (no-op at origin when InPlace)
    bool followCharacterHeading = false;   // Optional third-person heading follow (orbits smoothly with root yaw)
    float followDampingTauSec = 0.24f;     // Exponential smoothing tau in seconds [0.0..1.0] (0 = rigid lock)
};

inline const char* characterCameraPresetName(CharacterCameraPreset preset)
{
    switch (preset) {
    case CharacterCameraPreset::FullBodyFront:  return "fullbody";
    case CharacterCameraPreset::UpperBodyBust:  return "bust";
    case CharacterCameraPreset::FaceCloseup:    return "closeup";
    case CharacterCameraPreset::SideProfile:    return "profile";
    case CharacterCameraPreset::BackDetail:     return "back";
    case CharacterCameraPreset::LowAngleRunway: return "runway";
    default:                                    return "fullbody";
    }
}

inline const char* characterCameraPresetLabel(CharacterCameraPreset preset)
{
    switch (preset) {
    case CharacterCameraPreset::FullBodyFront:  return "Full Body";
    case CharacterCameraPreset::UpperBodyBust:  return "Upper Bust";
    case CharacterCameraPreset::FaceCloseup:    return "Face Close-Up";
    case CharacterCameraPreset::SideProfile:    return "Side Profile";
    case CharacterCameraPreset::BackDetail:     return "Back Detail";
    case CharacterCameraPreset::LowAngleRunway: return "Runway Low";
    default:                                    return "Full Body";
    }
}

inline float characterCameraDefaultFocalMm(CharacterCameraPreset preset)
{
    switch (preset) {
    case CharacterCameraPreset::FullBodyFront:  return 50.0f;
    case CharacterCameraPreset::UpperBodyBust:  return 85.0f;
    case CharacterCameraPreset::FaceCloseup:    return 85.0f;
    case CharacterCameraPreset::SideProfile:    return 85.0f;
    case CharacterCameraPreset::BackDetail:     return 50.0f;
    case CharacterCameraPreset::LowAngleRunway: return 35.0f;
    default:                                    return 50.0f;
    }
}

inline bool parseCharacterCameraPreset(std::string_view text, CharacterCameraPreset& outPreset)
{
    std::string key;
    key.reserve(text.size());
    for (unsigned char c : text) {
        if (std::isalnum(c)) {
            key.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    if (key == "fullbody" || key == "full" || key == "front" || key == "fullbodyfront") {
        outPreset = CharacterCameraPreset::FullBodyFront;
        return true;
    }
    if (key == "bust" || key == "upper" || key == "upperbody" || key == "upperbodybust" || key == "half" || key == "halfbody") {
        outPreset = CharacterCameraPreset::UpperBodyBust;
        return true;
    }
    if (key == "closeup" || key == "face" || key == "facecloseup" || key == "portrait" || key == "macro") {
        outPreset = CharacterCameraPreset::FaceCloseup;
        return true;
    }
    if (key == "profile" || key == "side" || key == "sideprofile") {
        outPreset = CharacterCameraPreset::SideProfile;
        return true;
    }
    if (key == "back" || key == "rear" || key == "backdetail") {
        outPreset = CharacterCameraPreset::BackDetail;
        return true;
    }
    if (key == "runway" || key == "low" || key == "lowangle" || key == "lowanglerunway" || key == "hero") {
        outPreset = CharacterCameraPreset::LowAngleRunway;
        return true;
    }
    return false;
}

// Convert 35mm full-frame focal length (24mm sensor height) to vertical FOV in degrees.
inline double focalLengthMmToVerticalFovDeg(float focalLengthMm)
{
    constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
    const double clampedMm = std::clamp(static_cast<double>(focalLengthMm), 16.0, 200.0);
    return 2.0 * std::atan(12.0 / clampedMm) * kRadToDeg;
}

inline float wrapAngleDeg180(float deg)
{
    float wrapped = std::fmod(deg + 180.0f, 360.0f);
    if (wrapped < 0.0f) {
        wrapped += 360.0f;
    }
    return wrapped - 180.0f;
}

// Evaluate a character look-dev camera JSON with photographic dolly-zoom framing lock:
// changing focalLengthMm (e.g. 35mm -> 85mm -> 135mm) automatically scales camera distance
// so the subject retains consistent framing height while gaining genuine telephoto compression.
// Optional M5.4A rootWorldOffset & rootHeadingYawDeg translate/orbit the camera anchor cleanly
// with live World Root Motion when followCharacterRoot / followCharacterHeading are enabled.
inline nlohmann::json evaluateCharacterCameraPreset(
    const CharacterCameraControls& controls,
    float highHeelLiftY,
    bool isMetricFullBody,
    const std::array<double, 3>& rootWorldOffset = {0.0, 0.0, 0.0},
    double rootHeadingYawDeg = 0.0)
{
    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    const double liftY = std::isfinite(highHeelLiftY) ? std::clamp<double>(highHeelLiftY, 0.0, 0.35) : 0.0;

    std::array<double, 3> target{0.0, 0.90 + liftY * 0.50, 0.0};
    double baseAzimuthDeg = 10.0;
    double baseElevationDeg = 2.5;
    double baseDistance = 3.95;
    const double defaultFocalMm = static_cast<double>(characterCameraDefaultFocalMm(controls.activePreset));

    if (isMetricFullBody) {
        switch (controls.activePreset) {
        case CharacterCameraPreset::FullBodyFront:
            target = {0.0, 0.91 + liftY * 0.50, 0.0};
            baseAzimuthDeg = 10.0;
            baseElevationDeg = 2.5;
            baseDistance = 3.95;
            break;
        case CharacterCameraPreset::UpperBodyBust:
            target = {0.0, 1.46 + liftY, 0.02};
            baseAzimuthDeg = -12.0;
            baseElevationDeg = 4.0;
            baseDistance = 1.92;
            break;
        case CharacterCameraPreset::FaceCloseup:
            target = {0.0, 1.572 + liftY, 0.04};
            baseAzimuthDeg = -8.0;
            baseElevationDeg = 2.0;
            baseDistance = 1.04;
            break;
        case CharacterCameraPreset::SideProfile:
            target = {0.0, 1.49 + liftY, 0.01};
            baseAzimuthDeg = 78.0;
            baseElevationDeg = 2.5;
            baseDistance = 1.80;
            break;
        case CharacterCameraPreset::BackDetail:
            target = {0.0, 1.18 + liftY * 0.72, -0.02};
            baseAzimuthDeg = 158.0;
            baseElevationDeg = 5.0;
            baseDistance = 2.68;
            break;
        case CharacterCameraPreset::LowAngleRunway:
            target = {0.0, 0.96 + liftY * 0.52, 0.0};
            baseAzimuthDeg = -18.0;
            baseElevationDeg = -7.5;
            baseDistance = 2.82;
            break;
        default:
            break;
        }
    } else {
        // Portrait bust scale (e.g. AnniePortrait / BisquePortrait, head centered near Y=0.06)
        switch (controls.activePreset) {
        case CharacterCameraPreset::FullBodyFront:
            target = {0.0, 0.04, 0.0};
            baseAzimuthDeg = 12.0;
            baseElevationDeg = 3.0;
            baseDistance = 2.45;
            break;
        case CharacterCameraPreset::UpperBodyBust:
            target = {0.0, 0.08, 0.04};
            baseAzimuthDeg = -12.0;
            baseElevationDeg = 3.0;
            baseDistance = 3.10;
            break;
        case CharacterCameraPreset::FaceCloseup:
            target = {0.0, 0.14, 0.10};
            baseAzimuthDeg = -8.0;
            baseElevationDeg = 2.0;
            baseDistance = 2.05;
            break;
        case CharacterCameraPreset::SideProfile:
            target = {0.0, 0.10, 0.02};
            baseAzimuthDeg = 78.0;
            baseElevationDeg = 2.5;
            baseDistance = 3.00;
            break;
        case CharacterCameraPreset::BackDetail:
            target = {0.0, 0.06, -0.04};
            baseAzimuthDeg = 160.0;
            baseElevationDeg = 5.0;
            baseDistance = 2.45;
            break;
        case CharacterCameraPreset::LowAngleRunway:
            target = {0.0, 0.06, 0.02};
            baseAzimuthDeg = -18.0;
            baseElevationDeg = -8.0;
            baseDistance = 1.95;
            break;
        default:
            break;
        }
    }

    const double baseFovDeg = focalLengthMmToVerticalFovDeg(static_cast<float>(defaultFocalMm));
    const double fovDeg = focalLengthMmToVerticalFovDeg(controls.focalLengthMm);
    const double dollyScale =
        std::tan(baseFovDeg * 0.5 * kDegToRad) / std::max(std::tan(fovDeg * 0.5 * kDegToRad), 1e-4);

    const double dist = std::clamp(
        baseDistance * dollyScale * std::clamp<double>(controls.distanceScale, 0.45, 2.20),
        0.18,
        24.0);
    const double headingYawOffset = (controls.followCharacterHeading && std::isfinite(rootHeadingYawDeg))
        ? rootHeadingYawDeg
        : 0.0;
    const double azRad = (baseAzimuthDeg + static_cast<double>(controls.orbitAzimuthOffsetDeg) + headingYawOffset) * kDegToRad;
    const double elRad = std::clamp(baseElevationDeg + static_cast<double>(controls.orbitElevationOffsetDeg), -45.0, 65.0) * kDegToRad;

    const double heightOffset = std::clamp<double>(controls.targetHeightOffsetM, -0.45, 0.45) *
        (isMetricFullBody ? 1.0 : 2.5);
    target[1] += heightOffset;

    if (controls.followCharacterRoot) {
        if (std::isfinite(rootWorldOffset[0])) { target[0] += rootWorldOffset[0]; }
        if (std::isfinite(rootWorldOffset[1])) { target[1] += rootWorldOffset[1]; }
        if (std::isfinite(rootWorldOffset[2])) { target[2] += rootWorldOffset[2]; }
    }

    const double cosEl = std::cos(elRad);
    const double sinEl = std::sin(elRad);
    const std::array<double, 3> eye{
        target[0] + dist * cosEl * std::sin(azRad),
        std::max(isMetricFullBody ? 0.06 : -2.0, target[1] + dist * sinEl),
        target[2] + dist * cosEl * std::cos(azRad),
    };

    return nlohmann::json{
        {"eye", eye},
        {"center", target},
        {"up", {0.0, 1.0, 0.0}},
        {"fovDegrees", fovDeg},
        {"projection", "perspective"},
        {"znear", isMetricFullBody ? 0.02 : 0.01},
        {"zfar", 100.0},
    };
}

} // namespace metallic::render
