#pragma once

#include "Runtime/Environment/CelestialPhotometry.h"
#include "Runtime/Scene/SceneLighting.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <span>

namespace metallic::scene {

struct PunctualLightPreset {
    const char* id = "";
    const char* label = "";
    const char* description = "";
    float3 color{1.0f, 1.0f, 1.0f};
    LightUnit intensityUnit = LightUnit::Lumens;
    double intensity = 800.0;
    double sourceRadius = 0.03;
    double innerConeAngle = 0.0;
    double outerConeAngle = 0.7853981633974483;
};

struct RectLightPreset {
    const char* id = "";
    const char* label = "";
    const char* description = "";
    float3 color{1.0f, 1.0f, 1.0f};
    float width = 1.0f;
    float height = 1.0f;
    float luminance = 1500.0f; // cd/m^2 (nits)
};

inline double rectLightLuminousFluxLumens(const RectLight& light)
{
    if (!std::isfinite(light.width) || !std::isfinite(light.height) || !std::isfinite(light.luminance) ||
        light.width <= 0.0f || light.height <= 0.0f || light.luminance <= 0.0f) {
        return 0.0;
    }
    return std::numbers::pi_v<double> * double(light.width) * double(light.height) * double(light.luminance);
}

inline std::span<const PunctualLightPreset> pointLightPresets()
{
    static const std::array<PunctualLightPreset, 9> kPresets = [] {
        auto make = [](const char* id, const char* label, const char* description,
            float kelvin, LightUnit unit, double intensity, double sourceRadius) {
            return PunctualLightPreset{
                .id = id,
                .label = label,
                .description = description,
                .color = environment::kelvinToLinearRec709(kelvin),
                .intensityUnit = unit,
                .intensity = intensity,
                .sourceRadius = sourceRadius,
            };
        };
        return std::array<PunctualLightPreset, 9>{{
            make("candle", "Candle Flame (15 lm, 1900K)",
                "Warm flickering candle output (~15 lumens, 1900K).",
                1900.0f, LightUnit::Lumens, 15.0, 0.015),
            make("incandescent-40w", "40W Incandescent Bulb (450 lm, 2700K)",
                "Soft warm bedside / accent bulb (450 lm, 2700K).",
                2700.0f, LightUnit::Lumens, 450.0, 0.03),
            make("incandescent-60w", "60W Incandescent Bulb (800 lm, 2700K)",
                "Standard household warm bulb (800 lm, 2700K).",
                2700.0f, LightUnit::Lumens, 800.0, 0.03),
            make("tungsten-100w", "100W Tungsten / Halogen (1,600 lm, 3000K)",
                "Bright indoor warm halogen bulb (1,600 lm, 3000K).",
                3000.0f, LightUnit::Lumens, 1600.0, 0.04),
            make("warm-led", "Warm White LED (1,100 lm, 3500K)",
                "Modern residential warm LED lamp (1,100 lm, 3500K).",
                3500.0f, LightUnit::Lumens, 1100.0, 0.035),
            make("office-led", "Neutral Office LED (2,500 lm, 4000K)",
                "Commercial neutral-white interior fixture (2,500 lm, 4000K).",
                4000.0f, LightUnit::Lumens, 2500.0, 0.06),
            make("daylight-bulb", "Daylight Bulb (1,600 lm, 5500K)",
                "Neutral daylight-balanced lamp (1,600 lm, 5500K).",
                5500.0f, LightUnit::Lumens, 1600.0, 0.04),
            make("sodium-streetlamp", "Sodium Street Lamp (15,000 lm, 2200K)",
                "High-pressure sodium amber street light (15,000 lm, 2200K).",
                2200.0f, LightUnit::Lumens, 15000.0, 0.12),
            make("led-streetlamp", "LED Street Lamp (12,000 lm, 4500K)",
                "Outdoor municipal LED street fixture (12,000 lm, 4500K).",
                4500.0f, LightUnit::Lumens, 12000.0, 0.15),
        }};
    }();
    return kPresets;
}

inline std::span<const PunctualLightPreset> spotLightPresets()
{
    static const std::array<PunctualLightPreset, 7> kPresets = [] {
        constexpr double kDegToRad = std::numbers::pi_v<double> / 180.0;
        auto make = [](const char* id, const char* label, const char* description,
            float kelvin, LightUnit unit, double intensity, double sourceRadius,
            double innerDeg, double outerDeg) {
            return PunctualLightPreset{
                .id = id,
                .label = label,
                .description = description,
                .color = environment::kelvinToLinearRec709(kelvin),
                .intensityUnit = unit,
                .intensity = intensity,
                .sourceRadius = sourceRadius,
                .innerConeAngle = innerDeg * kDegToRad,
                .outerConeAngle = outerDeg * kDegToRad,
            };
        };
        return std::array<PunctualLightPreset, 7>{{
            make("desk-lamp", "Desk / Reading Spot (450 lm, 3000K)",
                "Warm localized task spot (450 lm, 20-45 deg cone).",
                3000.0f, LightUnit::Lumens, 450.0, 0.04, 20.0, 45.0),
            make("gallery-track", "Gallery Track Spot (1,200 lm, 3200K)",
                "Focused architectural accent spotlight (1,200 lm, 12-24 deg cone).",
                3200.0f, LightUnit::Lumens, 1200.0, 0.03, 12.0, 24.0),
            make("recessed-downlight", "Recessed Downlight LED (1,000 lm, 4000K)",
                "Ceiling architectural downlight (1,000 lm, 25-55 deg cone).",
                4000.0f, LightUnit::Lumens, 1000.0, 0.06, 25.0, 55.0),
            make("stage-fresnel", "Stage Fresnel Spot (15,000 lm, 3200K)",
                "Theatrical tungsten Fresnel spotlight (15,000 lm, 10-25 deg cone).",
                3200.0f, LightUnit::Lumens, 15000.0, 0.10, 10.0, 25.0),
            make("studio-key-spot", "Studio Key Spot (20,000 lm, 5600K)",
                "Daylight-balanced studio key spot (20,000 lm, 18-38 deg cone).",
                5600.0f, LightUnit::Lumens, 20000.0, 0.12, 18.0, 38.0),
            make("car-headlight", "Car Headlight (30,000 cd, 5500K)",
                "High-intensity automotive low/high beam (30,000 cd, 8-22 deg cone).",
                5500.0f, LightUnit::Candela, 30000.0, 0.07, 8.0, 22.0),
            make("flashlight", "Flashlight Beam (8,000 cd, 6500K)",
                "Tight cool-white handheld beam (8,000 cd, 6-18 deg cone).",
                6500.0f, LightUnit::Candela, 8000.0, 0.025, 6.0, 18.0),
        }};
    }();
    return kPresets;
}

inline std::span<const RectLightPreset> rectLightPresets()
{
    static const std::array<RectLightPreset, 8> kPresets = [] {
        auto make = [](const char* id, const char* label, const char* description,
            float kelvin, float width, float height, float luminance) {
            return RectLightPreset{
                .id = id,
                .label = label,
                .description = description,
                .color = environment::kelvinToLinearRec709(kelvin),
                .width = width,
                .height = height,
                .luminance = luminance,
            };
        };
        return std::array<RectLightPreset, 8>{{
            make("studio-softbox", "Studio Softbox (1.0x1.0m, 1500 nit, 5500K)",
                "Classic portrait / product daylight softbox (~4,712 lm).",
                5500.0f, 1.0f, 1.0f, 1500.0f),
            make("overhead-scrim", "Large Overhead Scrim (2.0x1.2m, 800 nit, 5600K)",
                "Broad soft studio overhead diffuser (~6,032 lm).",
                5600.0f, 2.0f, 1.2f, 800.0f),
            make("tungsten-softbox", "Warm Tungsten Softbox (0.9x0.6m, 1200 nit, 3200K)",
                "Warm cinematic indoor key softbox (~2,036 lm).",
                3200.0f, 0.9f, 0.6f, 1200.0f),
            make("office-led-panel", "Office Ceiling LED Panel (1.2x0.6m, 2200 nit, 4000K)",
                "Standard 2x4ft commercial LED troffer (~4,976 lm).",
                4000.0f, 1.2f, 0.6f, 2200.0f),
            make("led-rim-tube", "LED Tube / Rim Strip (1.2x0.08m, 4000 nit, 6000K)",
                "Narrow specular rim / accent tube (~1,206 lm).",
                6000.0f, 1.2f, 0.08f, 4000.0f),
            make("window-portal", "Daylight Window Portal (1.5x2.0m, 3500 nit, 6500K)",
                "Sky-lit interior window area fill (~32,987 lm).",
                6500.0f, 1.5f, 2.0f, 3500.0f),
            make("warm-cove-strip", "Warm Architectural Cove (1.0x0.1m, 2500 nit, 2700K)",
                "Warm linear architectural cove / indirect accent (~785 lm).",
                2700.0f, 1.0f, 0.1f, 2500.0f),
            make("monitor-glow", "Monitor / Display Glow (0.6x0.34m, 300 nit, 6500K)",
                "Typical 300-nit SDR desktop display emission (~192 lm).",
                6500.0f, 0.6f, 0.34f, 300.0f),
        }};
    }();
    return kPresets;
}

inline void applyPunctualLightPreset(PunctualLight& light, const PunctualLightPreset& preset)
{
    auto& p = light.properties;
    p.color = preset.color;
    p.intensityUnit = preset.intensityUnit;
    p.intensity = preset.intensity;
    p.sourceRadius = preset.sourceRadius;
    if (p.type == "spot") {
        p.innerConeAngle = preset.innerConeAngle;
        p.outerConeAngle = preset.outerConeAngle;
    }
}

inline const PunctualLightPreset* findMatchingPunctualLightPreset(
    const PunctualLight& light,
    std::span<const PunctualLightPreset> presets)
{
    const auto& p = light.properties;
    const double lightSI = lightIntensitySI(p.type, p.intensityUnit, p.intensity, p.innerConeAngle, p.outerConeAngle);
    if (!std::isfinite(lightSI)) { return nullptr; }
    const auto near = [](double a, double b, double absTol, double relTol = 1e-3) {
        return std::abs(a - b) <= absTol + relTol * std::max(std::abs(a), std::abs(b));
    };
    const bool isSpot = p.type == "spot";
    for (const auto& preset : presets) {
        if (isSpot) {
            if (!near(p.innerConeAngle, preset.innerConeAngle, 1e-3) ||
                !near(p.outerConeAngle, preset.outerConeAngle, 1e-3)) {
                continue;
            }
        }
        const double presetSI = lightIntensitySI(p.type, preset.intensityUnit, preset.intensity,
            isSpot ? preset.innerConeAngle : p.innerConeAngle,
            isSpot ? preset.outerConeAngle : p.outerConeAngle);
        if (near(lightSI, presetSI, 1e-3) &&
            near(p.color.x, preset.color.x, 2e-3) &&
            near(p.color.y, preset.color.y, 2e-3) &&
            near(p.color.z, preset.color.z, 2e-3) &&
            near(p.sourceRadius, preset.sourceRadius, 1e-4)) {
            return &preset;
        }
    }
    return nullptr;
}

inline void applyRectLightPreset(RectLight& light, const RectLightPreset& preset)
{
    light.color = preset.color;
    light.width = preset.width;
    light.height = preset.height;
    light.luminance = preset.luminance;
}

inline const RectLightPreset* findMatchingRectLightPreset(
    const RectLight& light,
    std::span<const RectLightPreset> presets)
{
    const auto near = [](float a, float b, float absTol, float relTol = 1e-3f) {
        return std::abs(a - b) <= absTol + relTol * std::max(std::abs(a), std::abs(b));
    };
    for (const auto& preset : presets) {
        if (near(light.luminance, preset.luminance, 1e-2f) &&
            near(light.width, preset.width, 1e-3f) &&
            near(light.height, preset.height, 1e-3f) &&
            near(light.color.x, preset.color.x, 2e-3f) &&
            near(light.color.y, preset.color.y, 2e-3f) &&
            near(light.color.z, preset.color.z, 2e-3f)) {
            return &preset;
        }
    }
    return nullptr;
}

} // namespace metallic::scene
