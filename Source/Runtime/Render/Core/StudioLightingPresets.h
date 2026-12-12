#pragma once

#include "Runtime/Scene/SceneEnvironment.h"
#include "Runtime/Scene/SceneLighting.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace metallic::render {

enum class StudioLightingPreset : uint8_t {
    SceneDefault = 0,
    DualRimWarmCool = 1,
    SoftboxBeauty = 2,
    DramaticSideRim = 3,
    GoldenHour = 4,
    NeonCyberDuo = 5,
};

struct StudioLightingControls {
    StudioLightingPreset preset = StudioLightingPreset::SceneDefault;
    float rigAzimuthOffsetDeg = 0.0f;   // Rotates studio light rig around world +Y [-180..180]
    float keyIntensityScale = 1.0f;     // Scale on primary key lights [0..2.5]
    float rimIntensityScale = 1.0f;     // Scale on rim/accent/fill lights [0..2.5]
    float envIntensityScale = 1.0f;     // Scale on HDRI environment intensity [0..2.5]
    float envRotationOffsetDeg = 0.0f;  // Additional HDRI yaw offset [-180..180]
    float exposureOffsetEV = 0.0f;      // Additional EV100 offset [-2.0..+2.0]

    bool isDefaultUnmodified() const
    {
        return preset == StudioLightingPreset::SceneDefault &&
            std::abs(rigAzimuthOffsetDeg) < 1e-4f &&
            std::abs(keyIntensityScale - 1.0f) < 1e-4f &&
            std::abs(rimIntensityScale - 1.0f) < 1e-4f &&
            std::abs(envIntensityScale - 1.0f) < 1e-4f &&
            std::abs(envRotationOffsetDeg) < 1e-4f &&
            std::abs(exposureOffsetEV) < 1e-4f;
    }

    bool operator==(const StudioLightingControls&) const = default;
};

inline const char* studioLightingPresetName(StudioLightingPreset preset)
{
    switch (preset) {
    case StudioLightingPreset::SceneDefault:    return "Scene Default";
    case StudioLightingPreset::DualRimWarmCool: return "Dual Rim (Warm/Cool)";
    case StudioLightingPreset::SoftboxBeauty:   return "Softbox Studio";
    case StudioLightingPreset::DramaticSideRim: return "Dramatic Side Rim";
    case StudioLightingPreset::GoldenHour:      return "Golden Hour";
    case StudioLightingPreset::NeonCyberDuo:    return "Neon Cyber Duo";
    }
    return "Scene Default";
}

inline bool parseStudioLightingPreset(std::string_view token, StudioLightingPreset& outPreset)
{
    std::string low;
    low.reserve(token.size());
    for (unsigned char ch : token) {
        if (ch == '_' || ch == ' ') {
            low.push_back('-');
        } else {
            low.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    if (low == "default" || low == "scene" || low == "scene-default") {
        outPreset = StudioLightingPreset::SceneDefault;
        return true;
    }
    if (low == "dual-rim" || low == "dualrim" || low == "warm-cool" || low == "dual-rim-warm-cool") {
        outPreset = StudioLightingPreset::DualRimWarmCool;
        return true;
    }
    if (low == "softbox" || low == "soft" || low == "beauty" || low == "softbox-beauty" || low == "softbox-studio") {
        outPreset = StudioLightingPreset::SoftboxBeauty;
        return true;
    }
    if (low == "dramatic" || low == "dramatic-rim" || low == "dramatic-side-rim" || low == "side-rim" || low == "backlight") {
        outPreset = StudioLightingPreset::DramaticSideRim;
        return true;
    }
    if (low == "golden" || low == "golden-hour" || low == "sunset") {
        outPreset = StudioLightingPreset::GoldenHour;
        return true;
    }
    if (low == "neon" || low == "cyber" || low == "neon-cyber" || low == "neon-cyber-duo") {
        outPreset = StudioLightingPreset::NeonCyberDuo;
        return true;
    }
    return false;
}

inline void evaluateStudioLightingPreset(
    const StudioLightingControls& controls,
    const scene::LightingSettings& authoredLighting,
    const scene::EnvironmentSettings& authoredEnvironment,
    float characterLiftMeters,
    scene::LightingSettings& outLighting,
    scene::EnvironmentSettings& outEnvironment)
{
    constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
    const float liftY = std::clamp(std::isfinite(characterLiftMeters) ? characterLiftMeters : 0.0f, 0.0f, 0.35f);
    const float keyScale = std::clamp(controls.keyIntensityScale, 0.0f, 3.0f);
    const float rimScale = std::clamp(controls.rimIntensityScale, 0.0f, 3.0f);
    const float envScale = std::clamp(controls.envIntensityScale, 0.0f, 3.0f);
    const float azRad = controls.rigAzimuthOffsetDeg * kDegToRad;
    const float cosAz = std::cos(azRad);
    const float sinAz = std::sin(azRad);

    auto rotateY = [&](float3 v) -> float3 {
        return float3(
            v.x * cosAz + v.z * sinAz,
            v.y,
            -v.x * sinAz + v.z * cosAz);
    };

    auto aimDir = [](float3 from, float3 to) -> float3 {
        const float3 d = to - from;
        const float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
        return (len > 1e-5f) ? (d * (1.0f / len)) : float3(0.0f, -1.0f, 0.0f);
    };

    auto addRect = [&](
        const char* name,
        float3 pos,
        float3 target,
        float3 color,
        float width,
        float height,
        float luminance,
        bool isKey,
        float range = 12.0f) {
        scene::RectLight rl{};
        rl.name = name;
        const float3 rPos = rotateY(pos);
        const float3 rTarget = rotateY(target);
        rl.position = rPos;
        rl.direction = aimDir(rPos, rTarget);
        rl.color = color;
        rl.width = width;
        rl.height = height;
        rl.luminance = std::max(0.0f, luminance * (isKey ? keyScale : rimScale));
        rl.range = range;
        rl.enabled = (rl.luminance > 1e-4f);
        outLighting.rectLights.push_back(std::move(rl));
    };

    auto addSpot = [&](
        const char* name,
        float3 pos,
        float3 target,
        float3 color,
        float intensityCd,
        float innerConeRad,
        float outerConeRad,
        bool isKey,
        float range = 11.0f) {
        scene::PunctualLight pl{};
        pl.name = name;
        pl.properties.type = "spot";
        pl.properties.color = color;
        pl.properties.intensityUnit = scene::LightUnit::Candela;
        pl.properties.intensity = std::max(0.0, double(intensityCd) * double(isKey ? keyScale : rimScale));
        pl.properties.range = range;
        pl.properties.innerConeAngle = innerConeRad;
        pl.properties.outerConeAngle = outerConeRad;
        const float3 rPos = rotateY(pos);
        const float3 rTarget = rotateY(target);
        pl.position = rPos;
        pl.direction = aimDir(rPos, rTarget);
        pl.enabled = (pl.properties.intensity > 1e-4);
        outLighting.lights.push_back(std::move(pl));
    };

    outEnvironment = authoredEnvironment;
    outLighting = authoredLighting;
    outLighting.exposureEV100 = std::clamp(authoredLighting.exposureEV100 + controls.exposureOffsetEV, -16.0f, 16.0f);

    if (controls.preset == StudioLightingPreset::SceneDefault) {
        // Apply optional live azimuth / intensity overrides cleanly on top of scene's authored rig
        if (std::abs(controls.rigAzimuthOffsetDeg) > 1e-4f ||
            std::abs(keyScale - 1.0f) > 1e-4f ||
            std::abs(rimScale - 1.0f) > 1e-4f) {
            for (size_t i = 0; i < outLighting.rectLights.size(); ++i) {
                auto& rl = outLighting.rectLights[i];
                rl.position = rotateY(rl.position);
                rl.direction = rotateY(rl.direction);
                const bool isKey = (i == 0u) || (rl.position.z >= 0.0f);
                rl.luminance = std::max(0.0f, rl.luminance * (isKey ? keyScale : rimScale));
            }
            for (auto& pl : outLighting.lights) {
                pl.position = rotateY(pl.position);
                pl.direction = rotateY(pl.direction);
                const bool isKey = (pl.position.z >= 0.0f);
                pl.properties.intensity = std::max(0.0, pl.properties.intensity * double(isKey ? keyScale : rimScale));
            }
        }
        outEnvironment.intensity = std::max(0.0f, authoredEnvironment.intensity * envScale);
        outEnvironment.rotationDegrees = authoredEnvironment.rotationDegrees + controls.envRotationOffsetDeg;
        scene::normalizePunctualLightIdentities(outLighting);
        return;
    }

    // Build curated portrait studio lighting preset from clean slate (preserving authored exposure & HDRI path)
    outLighting.lights.clear();
    outLighting.rectLights.clear();
    outLighting.autoExposure = authoredLighting.autoExposure;

    float baseEnvIntensity = authoredEnvironment.intensity;
    float baseEnvRotOffset = 0.0f;

    switch (controls.preset) {
    case StudioLightingPreset::DualRimWarmCool:
        // Warm 3/4 front key + glowing warm amber left-back hair rim + cool icy-cyan right-back silhouette rim
        baseEnvIntensity = 0.42f;
        baseEnvRotOffset = 0.0f;
        addRect("Studio Warm Key Softbox",
            float3(1.55f, 2.05f + liftY, 2.15f), float3(0.0f, 1.28f + liftY, 0.0f),
            float3(1.00f, 0.94f, 0.86f), 1.45f, 1.95f, 6.8f, /*isKey=*/true);
        addSpot("Warm Amber Hair Rim Spot",
            float3(1.35f, 2.18f + liftY, -1.60f), float3(0.0f, 1.48f + liftY, 0.0f),
            float3(1.00f, 0.70f, 0.38f), 16.0f, 0.38f, 0.84f, /*isKey=*/false);
        addRect("Cool Cyan Rim Softbox",
            float3(-1.55f, 1.62f + liftY, -1.65f), float3(0.0f, 1.15f + liftY, 0.0f),
            float3(0.42f, 0.74f, 1.00f), 1.25f, 1.95f, 7.6f, /*isKey=*/false);
        break;

    case StudioLightingPreset::SoftboxBeauty:
        // High-key airy fashion beauty lighting: broad wrap key + soft frontal fill + overhead hairliner
        baseEnvIntensity = 0.82f;
        baseEnvRotOffset = 15.0f;
        addRect("Beauty Main Softbox",
            float3(0.85f, 2.22f + liftY, 2.35f), float3(0.0f, 1.32f + liftY, 0.0f),
            float3(1.00f, 0.98f, 0.96f), 2.25f, 2.40f, 5.8f, /*isKey=*/true);
        addRect("Beauty Soft Fill",
            float3(-1.65f, 1.48f + liftY, 2.15f), float3(0.0f, 1.18f + liftY, 0.0f),
            float3(0.95f, 0.97f, 1.00f), 2.00f, 2.15f, 3.0f, /*isKey=*/false);
        addRect("Overhead Hairliner Softbox",
            float3(0.00f, 2.75f + liftY, -0.55f), float3(0.0f, 1.50f + liftY, 0.0f),
            float3(1.00f, 0.97f, 0.93f), 1.85f, 0.85f, 3.5f, /*isKey=*/false);
        break;

    case StudioLightingPreset::DramaticSideRim:
        // Low-key chiaroscuro side strip key + crisp tungsten-gold back-side rim igniting hair & ear SSS translucency
        baseEnvIntensity = 0.16f;
        baseEnvRotOffset = -15.0f;
        addRect("Rembrandt Side Strip Key",
            float3(2.10f, 1.92f + liftY, 0.90f), float3(0.0f, 1.35f + liftY, 0.0f),
            float3(1.00f, 0.92f, 0.82f), 0.78f, 1.45f, 11.5f, /*isKey=*/true);
        addSpot("Dramatic Backlight Rim Spot",
            float3(-1.30f, 2.15f + liftY, -1.95f), float3(0.0f, 1.50f + liftY, 0.0f),
            float3(1.00f, 0.87f, 0.70f), 22.0f, 0.34f, 0.76f, /*isKey=*/false);
        addRect("Silhouette Back Edge Strip",
            float3(-1.55f, 1.12f + liftY, -1.75f), float3(0.0f, 0.85f + liftY, 0.0f),
            float3(0.72f, 0.85f, 1.00f), 0.68f, 2.15f, 7.2f, /*isKey=*/false);
        break;

    case StudioLightingPreset::GoldenHour:
        // Warm low-angle sunset key + backlit hair halo + cool blue sky fill
        baseEnvIntensity = 0.34f;
        baseEnvRotOffset = -45.0f;
        addSpot("Golden Sunset Key",
            float3(2.55f, 1.82f + liftY, 1.75f), float3(0.0f, 1.25f + liftY, 0.0f),
            float3(1.00f, 0.74f, 0.44f), 30.0f, 0.55f, 1.05f, /*isKey=*/true, 14.0f);
        addSpot("Golden Hair Halo Backlight",
            float3(-1.60f, 2.22f + liftY, -1.85f), float3(0.0f, 1.50f + liftY, 0.0f),
            float3(1.00f, 0.64f, 0.30f), 21.0f, 0.40f, 0.88f, /*isKey=*/false, 12.0f);
        addRect("Twilight Cool Sky Fill",
            float3(-2.10f, 1.92f + liftY, 1.65f), float3(0.0f, 1.25f + liftY, 0.0f),
            float3(0.56f, 0.76f, 1.00f), 2.25f, 2.25f, 3.1f, /*isKey=*/false);
        break;

    case StudioLightingPreset::NeonCyberDuo:
        // High-fashion magenta/cyan editorial split with neutral eye catchlight & clean dark studio backdrop
        baseEnvIntensity = 0.13f;
        baseEnvRotOffset = 0.0f;
        addRect("Rose Magenta Key",
            float3(1.80f, 1.95f + liftY, 1.55f), float3(0.0f, 1.28f + liftY, 0.0f),
            float3(1.00f, 0.34f, 0.66f), 1.20f, 1.90f, 10.2f, /*isKey=*/true);
        addRect("Electric Cyan Rim",
            float3(-1.75f, 1.85f + liftY, -1.20f), float3(0.0f, 1.28f + liftY, 0.0f),
            float3(0.18f, 0.88f, 1.00f), 1.15f, 2.05f, 11.2f, /*isKey=*/false);
        addSpot("Neutral Cornea Catchlight",
            float3(0.32f, 1.82f + liftY, 2.20f), float3(0.0f, 1.55f + liftY, 0.0f),
            float3(1.00f, 0.96f, 0.94f), 3.6f, 0.30f, 0.72f, /*isKey=*/true, 9.0f);
        break;

    case StudioLightingPreset::SceneDefault:
        break;
    }

    outEnvironment.intensity = std::max(0.0f, baseEnvIntensity * envScale);
    outEnvironment.rotationDegrees = authoredEnvironment.rotationDegrees + baseEnvRotOffset + controls.envRotationOffsetDeg;
    scene::normalizePunctualLightIdentities(outLighting);
}

} // namespace metallic::render
