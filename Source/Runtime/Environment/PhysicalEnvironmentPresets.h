#pragma once

#include "Runtime/Environment/WorldEnvironment.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>

namespace metallic::environment {

struct PhysicalEnvironmentPreset {
    const char* id = "";
    const char* label = "";
    const char* description = "";

    // Sun authoring
    bool sunEnabled = true;
    bool sunCastShadowsOnAtmosphere = true;
    float sunElevationDegrees = 65.0f;
    float sunAzimuthDegrees = 160.0f;
    CelestialIrradianceMode sunIrradianceMode = CelestialIrradianceMode::Photometric;
    float3 sunColor{1.0f, 1.0f, 1.0f};
    float sunIlluminance = 120000.0f;
    float3 sunTopOfAtmosphereIrradiance = kDefaultSunTOAIrradiance;
    float sunAngularRadius = kDefaultSunAngularRadiusRadians;

    // Moon authoring
    bool moonEnabled = false;
    bool moonCastShadowsOnAtmosphere = false;
    float moonElevationDegrees = 45.0f;
    float moonAzimuthDegrees = 145.0f;
    CelestialIrradianceMode moonIrradianceMode = CelestialIrradianceMode::Photometric;
    float3 moonColor{1.0f, 1.0f, 1.0f};
    float moonIlluminance = 0.27f;
    float3 moonTopOfAtmosphereIrradiance = kDefaultMoonTOAIrradiance;
    float moonAngularRadius = kDefaultMoonAngularRadiusRadians;

    // Atmosphere scattering parameters (planet geometry and aerial range are preserved).
    float rayleighScaleHeightKm = 8.0f;
    float mieScaleHeightKm = 1.2f;
    float mieAnisotropy = 0.8f;
    float3 groundAlbedo{0.3f, 0.3f, 0.3f};

    // Weather / haze / cloud parameters (layout scales, wind, seed and voxel clouds are preserved).
    bool cloudEnabled = false;
    float cloudCoverage = 0.0f;
    float cloudDensity = 1.0f;
    float aerosolDensity = 1.0f;
    float humidity = 0.0f;
    float precipitation = 0.0f;

    // Physical exposure guidance (Lmax = 2^EV100 cd/m^2).
    float exposureEV100 = 14.0f;
    float autoExposureCompensation = 0.0f;
    float autoExposureMinEV100 = -10.0f;
    float autoExposureMaxEV100 = 20.0f;
};

inline std::span<const PhysicalEnvironmentPreset> physicalEnvironmentPresets()
{
    static const std::array<PhysicalEnvironmentPreset, 6> kPresets = [] {
        auto makePreset = [](
            const char* id,
            const char* label,
            const char* description,
            bool sunEnabled,
            bool sunShadows,
            float sunElDeg,
            float sunAzDeg,
            float3 sunColor,
            float sunLux,
            float sunAngularRadius,
            bool moonEnabled,
            bool moonShadows,
            float moonElDeg,
            float moonAzDeg,
            float3 moonColor,
            float moonLux,
            float mieScaleHeightKm,
            float mieAnisotropy,
            float3 groundAlbedo,
            bool cloudEnabled,
            float cloudCoverage,
            float cloudDensity,
            float aerosolDensity,
            float humidity,
            float precipitation,
            float exposureEV100,
            float autoMinEV100,
            float autoMaxEV100) {
            PhysicalEnvironmentPreset p;
            p.id = id;
            p.label = label;
            p.description = description;
            p.sunEnabled = sunEnabled;
            p.sunCastShadowsOnAtmosphere = sunShadows;
            p.sunElevationDegrees = sunElDeg;
            p.sunAzimuthDegrees = sunAzDeg;
            p.sunIrradianceMode = CelestialIrradianceMode::Photometric;
            p.sunColor = sunColor;
            p.sunIlluminance = sunLux;
            p.sunTopOfAtmosphereIrradiance = celestialPhotometricToSpectrum(sunColor, sunLux);
            p.sunAngularRadius = sunAngularRadius;
            p.moonEnabled = moonEnabled;
            p.moonCastShadowsOnAtmosphere = moonShadows;
            p.moonElevationDegrees = moonElDeg;
            p.moonAzimuthDegrees = moonAzDeg;
            p.moonIrradianceMode = CelestialIrradianceMode::Photometric;
            p.moonColor = moonColor;
            p.moonIlluminance = moonLux;
            p.moonTopOfAtmosphereIrradiance = celestialPhotometricToSpectrum(moonColor, moonLux);
            p.moonAngularRadius = kDefaultMoonAngularRadiusRadians;
            p.rayleighScaleHeightKm = 8.0f;
            p.mieScaleHeightKm = mieScaleHeightKm;
            p.mieAnisotropy = mieAnisotropy;
            p.groundAlbedo = groundAlbedo;
            p.cloudEnabled = cloudEnabled;
            p.cloudCoverage = cloudCoverage;
            p.cloudDensity = cloudDensity;
            p.aerosolDensity = aerosolDensity;
            p.humidity = humidity;
            p.precipitation = precipitation;
            p.exposureEV100 = exposureEV100;
            p.autoExposureCompensation = 0.0f;
            p.autoExposureMinEV100 = autoMinEV100;
            p.autoExposureMaxEV100 = autoMaxEV100;
            return p;
        };

        return std::array<PhysicalEnvironmentPreset, 6>{{
            makePreset(
                "clear-noon",
                "Clear Noon (EV 14.0)",
                "High 65 deg sun (120 klux, 5800K), clean low-haze sky, light scattered clouds, EV100 14.0.",
                true, true, 65.0f, 160.0f, kelvinToLinearRec709(5800.0f), 120000.0f, kDefaultSunAngularRadiusRadians,
                false, false, -30.0f, 340.0f, kelvinToLinearRec709(4100.0f), 0.27f,
                1.2f, 0.78f, float3(0.30f, 0.30f, 0.30f),
                true, 0.25f, 0.85f, 0.8f, 0.10f, 0.0f,
                14.0f, -10.0f, 20.0f),
            makePreset(
                "crisp-afternoon",
                "Crisp Afternoon (EV 13.5)",
                "35 deg afternoon sun (110 klux, 5500K), balanced Earth scattering, moderate clouds, EV100 13.5.",
                true, true, 35.0f, 235.0f, kelvinToLinearRec709(5500.0f), 110000.0f, kDefaultSunAngularRadiusRadians,
                false, false, -20.0f, 55.0f, kelvinToLinearRec709(4100.0f), 0.27f,
                1.2f, 0.80f, float3(0.30f, 0.29f, 0.28f),
                true, 0.35f, 1.0f, 1.0f, 0.20f, 0.0f,
                13.5f, -10.0f, 20.0f),
            makePreset(
                "golden-hour",
                "Golden Hour (EV 12.0)",
                "Low 7.5 deg sun (115 klux, 5200K TOA) with warm Mie horizon halo, wispy clouds, EV100 12.0.",
                true, true, 7.5f, 260.0f, kelvinToLinearRec709(5200.0f), 115000.0f, 0.00490f,
                false, false, 18.0f, 80.0f, kelvinToLinearRec709(6500.0f), 0.20f,
                1.5f, 0.86f, float3(0.28f, 0.24f, 0.20f),
                true, 0.40f, 0.90f, 1.8f, 0.35f, 0.0f,
                12.0f, -10.0f, 20.0f),
            makePreset(
                "overcast-haze",
                "Overcast Haze (EV 11.0)",
                "Soft 3 deg sun disk (35 klux, 6500K), humid hazy Mie scattering, overcast cloud deck, EV100 11.0.",
                true, true, 42.0f, 195.0f, kelvinToLinearRec709(6500.0f), 35000.0f, 0.05236f,
                false, false, -25.0f, 15.0f, kelvinToLinearRec709(6500.0f), 0.15f,
                2.0f, 0.72f, float3(0.25f, 0.26f, 0.28f),
                true, 0.82f, 1.35f, 3.2f, 0.70f, 0.15f,
                11.0f, -10.0f, 20.0f),
            makePreset(
                "blue-hour-twilight",
                "Blue Hour Twilight (EV 5.0)",
                "Sun 2.5 deg below horizon for deep twilight sky glow + rising moon (0.35 lux), EV100 5.0.",
                true, false, -2.5f, 275.0f, kelvinToLinearRec709(5800.0f), 100000.0f, kDefaultSunAngularRadiusRadians,
                true, true, 28.0f, 105.0f, kelvinToLinearRec709(7500.0f), 0.35f,
                1.3f, 0.82f, float3(0.18f, 0.20f, 0.24f),
                true, 0.30f, 0.80f, 1.2f, 0.25f, 0.0f,
                5.0f, -10.0f, 20.0f),
            makePreset(
                "clear-moonlit-night",
                "Clear Moonlit Night (EV -4.0)",
                "Clear night sky lit by a 45 deg moon (0.50 lux, 8500K) with low aerosol haze, EV100 -4.0.",
                false, false, -35.0f, 320.0f, kelvinToLinearRec709(5800.0f), 120000.0f, kDefaultSunAngularRadiusRadians,
                true, true, 45.0f, 145.0f, kelvinToLinearRec709(8500.0f), 0.50f,
                1.1f, 0.76f, float3(0.15f, 0.16f, 0.20f),
                false, 0.15f, 0.70f, 0.7f, 0.15f, 0.0f,
                -4.0f, -10.0f, 20.0f),
        }};
    }();
    return kPresets;
}

// Applies a holistic physical environment preset to WorldEnvironment while
// preserving scene-specific planet geometry, aerial range, cloud layout/wind,
// voxel cloud bounds, astronomy clock/location, and volumetric fog volumes.
inline void applyPhysicalEnvironmentPreset(WorldEnvironment& world, const PhysicalEnvironmentPreset& preset)
{
    world.source = EnvironmentSource::PhysicalAtmosphere;
    world.astronomy.mode = AstronomyMode::Manual;

    auto& sun = world.sun;
    sun.enabled = preset.sunEnabled;
    sun.castShadowsOnAtmosphere = preset.sunCastShadowsOnAtmosphere;
    sun.direction = celestialDirectionFromElevationAzimuth(preset.sunElevationDegrees, preset.sunAzimuthDegrees);
    sun.irradianceMode = preset.sunIrradianceMode;
    sun.color = preset.sunColor;
    sun.illuminance = preset.sunIlluminance;
    sun.topOfAtmosphereIrradiance = preset.sunTopOfAtmosphereIrradiance;
    sun.angularRadius = preset.sunAngularRadius;

    auto& moon = world.moon;
    moon.enabled = preset.moonEnabled;
    moon.castShadowsOnAtmosphere = preset.moonCastShadowsOnAtmosphere;
    moon.direction = celestialDirectionFromElevationAzimuth(preset.moonElevationDegrees, preset.moonAzimuthDegrees);
    moon.irradianceMode = preset.moonIrradianceMode;
    moon.color = preset.moonColor;
    moon.illuminance = preset.moonIlluminance;
    moon.topOfAtmosphereIrradiance = preset.moonTopOfAtmosphereIrradiance;
    moon.angularRadius = preset.moonAngularRadius;

    // Reset spectral medium coefficients to canonical Earth baselines so weather
    // aerosol/humidity scaling produces predictable scattering, while preserving
    // scene planet placement and aerial perspective distances.
    const AtmosphereState defaults{};
    auto& atmosphere = world.atmosphere;
    atmosphere.rayleighScattering = defaults.rayleighScattering;
    atmosphere.rayleighScaleHeightKm = preset.rayleighScaleHeightKm;
    atmosphere.mieScattering = defaults.mieScattering;
    atmosphere.mieExtinction = defaults.mieExtinction;
    atmosphere.mieScaleHeightKm = preset.mieScaleHeightKm;
    atmosphere.mieAnisotropy = preset.mieAnisotropy;
    atmosphere.ozoneAbsorption = defaults.ozoneAbsorption;
    atmosphere.ozoneCenterAltitudeKm = defaults.ozoneCenterAltitudeKm;
    atmosphere.ozoneWidthKm = defaults.ozoneWidthKm;
    atmosphere.groundAlbedo = preset.groundAlbedo;

    auto& weather = world.weather;
    weather.cloudEnabled = preset.cloudEnabled;
    weather.cloudCoverage = preset.cloudCoverage;
    weather.cloudDensity = preset.cloudDensity;
    weather.aerosolDensity = preset.aerosolDensity;
    weather.humidity = preset.humidity;
    weather.precipitation = preset.precipitation;

    const float atmosphereHeight = atmosphere.topRadiusKm - atmosphere.bottomRadiusKm;
    if (atmosphereHeight > 0.0f && weather.cloudEnabled && weather.cloudTopAltitudeKm > atmosphereHeight) {
        weather.cloudTopAltitudeKm = atmosphereHeight;
        weather.cloudBaseAltitudeKm = std::min(weather.cloudBaseAltitudeKm,
            std::nextafter(atmosphereHeight, 0.0f));
    }
}

inline const PhysicalEnvironmentPreset* findMatchingPhysicalEnvironmentPreset(
    const WorldEnvironment& world,
    float exposureEV100,
    bool checkExposure = true)
{
    if (world.source != EnvironmentSource::PhysicalAtmosphere ||
        world.astronomy.mode != AstronomyMode::Manual) {
        return nullptr;
    }
    const auto near = [](float a, float b, float absTol, float relTol = 1e-3f) {
        return std::abs(a - b) <= absTol + relTol * std::max(std::abs(a), std::abs(b));
    };
    const auto near3 = [&](const float3& a, const float3& b, float absTol) {
        return near(a.x, b.x, absTol) && near(a.y, b.y, absTol) && near(a.z, b.z, absTol);
    };
    const auto dirMatches = [](const float3& dir, float elDeg, float azDeg) {
        const float3 expected = celestialDirectionFromElevationAzimuth(elDeg, azDeg);
        const double len = std::sqrt(double(dir.x) * dir.x + double(dir.y) * dir.y + double(dir.z) * dir.z);
        if (len < 1e-6) { return false; }
        const double dotVal = (double(dir.x) * expected.x + double(dir.y) * expected.y + double(dir.z) * expected.z) / len;
        return dotVal >= 0.9999; // Within ~0.8 deg.
    };

    for (const auto& preset : physicalEnvironmentPresets()) {
        if (checkExposure && !near(exposureEV100, preset.exposureEV100, 0.05f, 0.0f)) { continue; }
        if (world.sun.enabled != preset.sunEnabled || world.moon.enabled != preset.moonEnabled) { continue; }
        if (preset.sunEnabled) {
            if (world.sun.irradianceMode != preset.sunIrradianceMode ||
                !near(world.sun.illuminance, preset.sunIlluminance, 1e-2f) ||
                !near3(world.sun.color, preset.sunColor, 2e-3f) ||
                !near(world.sun.angularRadius, preset.sunAngularRadius, 1e-4f) ||
                !dirMatches(world.sun.direction, preset.sunElevationDegrees, preset.sunAzimuthDegrees)) {
                continue;
            }
        }
        if (preset.moonEnabled) {
            if (world.moon.irradianceMode != preset.moonIrradianceMode ||
                !near(world.moon.illuminance, preset.moonIlluminance, 1e-3f) ||
                !near3(world.moon.color, preset.moonColor, 2e-3f) ||
                !near(world.moon.angularRadius, preset.moonAngularRadius, 1e-4f) ||
                !dirMatches(world.moon.direction, preset.moonElevationDegrees, preset.moonAzimuthDegrees)) {
                continue;
            }
        }
        if (!near(world.atmosphere.mieScaleHeightKm, preset.mieScaleHeightKm, 1e-3f) ||
            !near(world.atmosphere.mieAnisotropy, preset.mieAnisotropy, 1e-3f) ||
            !near3(world.atmosphere.groundAlbedo, preset.groundAlbedo, 2e-3f) ||
            world.weather.cloudEnabled != preset.cloudEnabled ||
            !near(world.weather.cloudCoverage, preset.cloudCoverage, 1e-3f) ||
            !near(world.weather.cloudDensity, preset.cloudDensity, 1e-3f) ||
            !near(world.weather.aerosolDensity, preset.aerosolDensity, 1e-3f) ||
            !near(world.weather.humidity, preset.humidity, 1e-3f) ||
            !near(world.weather.precipitation, preset.precipitation, 1e-3f)) {
            continue;
        }
        return &preset;
    }
    return nullptr;
}

} // namespace metallic::environment
