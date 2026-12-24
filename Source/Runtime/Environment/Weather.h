#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

#ifdef _MSC_VER
#include <intrin.h>
#endif

#include "Runtime/Environment/Atmosphere.h"

namespace metallic::environment {

inline constexpr float kMinCloudLayoutKm = 0.01f;
inline constexpr float kMaxCloudLayoutKm = 1e5f;

enum class CloudShadingModel : uint32_t {
    Analytical = 0u,
    Neural = 1u,
};

struct VoxelCloudBounds {
    float3 minimumMetres;
    float3 maximumMetres;

    bool operator==(const VoxelCloudBounds& other) const
    {
        return minimumMetres.x == other.minimumMetres.x && minimumMetres.y == other.minimumMetres.y &&
            minimumMetres.z == other.minimumMetres.z && maximumMetres.x == other.maximumMetres.x &&
            maximumMetres.y == other.maximumMetres.y && maximumMetres.z == other.maximumMetres.z;
    }
};

struct WeatherState {
    bool cloudEnabled = false;
    float cloudCoverage = 0.0f;
    float cloudDensity = 1.0f; // Dimensionless cloud extinction multiplier.
    float cloudBaseAltitudeKm = 1.5f;
    float cloudTopAltitudeKm = 4.0f;
    float cloudExtinctionPerKm = 8.0f;
    float cloudPatternWorldSizeKm = 256.0f; // Horizontal period of the cloud material's layout texture.
    float cloudVerticalNoiseWorldSizeKm = 256.0f; // Vertical coordinate scale of the 3D material noise.
    float cloudDetailWorldSizeKm = 0.0f; // Isotropic period of the separate erosion noise. Zero selects the original material.
    float cloudDetailErosion = 0.15f; // Zero shows the body alone when separate detail sampling is enabled.
    float cloudWarpStrength = 1.0f; // Fine coordinate distortion in the original cloud material.
    float cloudWarpDetailScale = 1.0f; // World-space period multiplier for the fine warp.
    float2 cloudPatternOffsetKm{0.0f, 0.0f}; // Translation of the entire cloud field along world X/Z.
    float cloudShadowExtentKm = 32.0f; // Half-width of each directional cloud shadow projection.
    float aerosolDensity = 1.0f; // Multiplier of authored Mie density.
    float humidity = 0.0f; // Relative humidity, used by the growth approximation.
    float precipitation = 0.0f; // Normalized precipitation state.
    float windSpeed = 0.0f; // Metres per real second, independent of clock pause.
    float2 windDirection{1.0f, 0.0f}; // Horizontal ENU X/Z; normalized on evaluation.
    uint32_t noiseSeed = 0;
    std::optional<VoxelCloudBounds> voxelCloud; // Local density volume in world metres.
    CloudShadingModel cloudShadingModel = CloudShadingModel::Analytical;
    uint32_t cloudNeuralProfile = 1u; // 0=Performance, 1=Balanced, 2=Quality.

    bool operator==(const WeatherState& other) const
    {
        return cloudEnabled == other.cloudEnabled && cloudCoverage == other.cloudCoverage &&
            cloudDensity == other.cloudDensity && cloudBaseAltitudeKm == other.cloudBaseAltitudeKm &&
            cloudTopAltitudeKm == other.cloudTopAltitudeKm && cloudExtinctionPerKm == other.cloudExtinctionPerKm &&
            cloudPatternWorldSizeKm == other.cloudPatternWorldSizeKm && cloudVerticalNoiseWorldSizeKm == other.cloudVerticalNoiseWorldSizeKm &&
            cloudDetailWorldSizeKm == other.cloudDetailWorldSizeKm && cloudDetailErosion == other.cloudDetailErosion &&
            cloudWarpStrength == other.cloudWarpStrength && cloudWarpDetailScale == other.cloudWarpDetailScale &&
            cloudPatternOffsetKm.x == other.cloudPatternOffsetKm.x && cloudPatternOffsetKm.y == other.cloudPatternOffsetKm.y &&
            cloudShadowExtentKm == other.cloudShadowExtentKm &&
            aerosolDensity == other.aerosolDensity && humidity == other.humidity &&
            precipitation == other.precipitation && windSpeed == other.windSpeed &&
            windDirection.x == other.windDirection.x && windDirection.y == other.windDirection.y &&
            noiseSeed == other.noiseSeed && voxelCloud == other.voxelCloud &&
            cloudShadingModel == other.cloudShadingModel &&
            cloudNeuralProfile == other.cloudNeuralProfile;
    }
};

inline bool validWeatherState(const WeatherState& weather)
{
    if (weather.voxelCloud) {
        const auto& [minimum, maximum] = *weather.voxelCloud;
        const auto validAxis = [](float low, float high) {
            // The volume sampler divides by the extent in GPU world kilometres.
            const float extentKm = high * 0.001f - low * 0.001f;
            return extentKm > 0.0f && std::isnormal(extentKm);
        };
        if (!validAxis(minimum.x, maximum.x) || !validAxis(minimum.y, maximum.y) ||
            !validAxis(minimum.z, maximum.z)) { return false; }
    }
    const auto range = [](float value, float low, float high) {
        return std::isfinite(value) && value >= low && value <= high;
    };
    return (weather.cloudShadingModel == CloudShadingModel::Analytical ||
            weather.cloudShadingModel == CloudShadingModel::Neural) &&
        weather.cloudNeuralProfile <= 2u &&
        range(weather.cloudCoverage, 0.0f, 1.0f) && range(weather.cloudDensity, 0.0f, 100.0f) &&
        range(weather.cloudBaseAltitudeKm, 0.0f, 1e5f) && range(weather.cloudTopAltitudeKm, 0.0f, 1e5f) &&
        weather.cloudTopAltitudeKm > weather.cloudBaseAltitudeKm &&
        range(weather.cloudPatternWorldSizeKm, kMinCloudLayoutKm, kMaxCloudLayoutKm) &&
        range(weather.cloudVerticalNoiseWorldSizeKm, kMinCloudLayoutKm, kMaxCloudLayoutKm) &&
        (weather.cloudDetailWorldSizeKm == 0.0f || range(weather.cloudDetailWorldSizeKm, kMinCloudLayoutKm, kMaxCloudLayoutKm)) &&
        range(weather.cloudDetailErosion, 0.0f, 1.0f) &&
        range(weather.cloudWarpStrength, 0.0f, 1.0f) && range(weather.cloudWarpDetailScale, 0.25f, 8.0f) &&
        range(weather.cloudPatternOffsetKm.x, -kMaxCloudLayoutKm, kMaxCloudLayoutKm) &&
        range(weather.cloudPatternOffsetKm.y, -kMaxCloudLayoutKm, kMaxCloudLayoutKm) &&
        range(weather.cloudShadowExtentKm, kMinCloudLayoutKm, kMaxCloudLayoutKm) &&
        range(weather.cloudExtinctionPerKm, 0.0f, 1000.0f) && range(weather.aerosolDensity, 0.0f, 100.0f) &&
        range(weather.humidity, 0.0f, 1.0f) && range(weather.precipitation, 0.0f, 1.0f) &&
        range(weather.windSpeed, 0.0f, 1000.0f) && std::isfinite(weather.windDirection.x) &&
        std::isfinite(weather.windDirection.y) &&
        double(weather.windDirection.x) * weather.windDirection.x +
            double(weather.windDirection.y) * weather.windDirection.y >= 1e-12;
}

inline bool weatherMovesClouds(EnvironmentSource source, const WeatherState& weather)
{
    return source == EnvironmentSource::PhysicalAtmosphere && weather.cloudEnabled && weather.windSpeed > 0.0f &&
        weather.cloudCoverage > 0.0f && weather.cloudDensity > 0.0f && weather.cloudExtinctionPerKm > 0.0f;
}

inline bool cloudRegionFitsAtmosphere(EnvironmentSource source, const AtmosphereState& atmosphere, const WeatherState& weather)
{
    const bool active = source == EnvironmentSource::PhysicalAtmosphere && weather.cloudEnabled &&
        weather.cloudCoverage > 0.0f && weather.cloudDensity > 0.0f && weather.cloudExtinctionPerKm > 0.0f;
    if (!active) { return true; }
    if (double(weather.cloudTopAltitudeKm) > double(atmosphere.topRadiusKm) - atmosphere.bottomRadiusKm) { return false; }
    if (!weather.voxelCloud) { return true; }

    // Validate the authored placement before wind transports the volume.
    const auto& [minimum, maximum] = *weather.voxelCloud;
    double nearestSquared = 0.0;
    double farthestSquared = 0.0;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const double center = atmosphere.planetCenter[axis];
        const double lo = minimum.a[axis];
        const double hi = maximum.a[axis];
        const double nearest = std::clamp(center, lo, hi) - center;
        const double farthest = std::max(std::abs(lo - center), std::abs(hi - center));
        nearestSquared += nearest * nearest;
        farthestSquared += farthest * farthest;
    }
    const double base = (double(atmosphere.bottomRadiusKm) + weather.cloudBaseAltitudeKm) * 1000.0;
    const double top = (double(atmosphere.bottomRadiusKm) + weather.cloudTopAltitudeKm) * 1000.0;
    return nearestSquared >= base * base && farthestSquared <= top * top;
}

inline float2 normalizedWeatherWindDirection(const WeatherState& weather)
{
    const double length = std::hypot(double(weather.windDirection.x), double(weather.windDirection.y));
    return length >= 1e-6 && std::isfinite(length)
        ? float2(float(weather.windDirection.x / length), float(weather.windDirection.y / length))
        : float2(1.0f, 0.0f);
}

inline AtmosphereState evaluateWeatherAtmosphere(const AtmosphereState& authored, const WeatherState& weather)
{
    AtmosphereState result = authored;
    // Bounded, phenomenological hygroscopic growth; this is not a forecast or
    // a measured aerosol composition. Default dry weather preserves B exactly.
    float scale = weather.aerosolDensity * (1.0f + 3.0f * weather.humidity * weather.humidity);
    // Preserve spectral ratios and single-scattering albedo at the validated
    // coefficient ceiling rather than independently clipping scattering.
    const float maximumExtinction = std::max({authored.mieExtinction.x, authored.mieExtinction.y,
        authored.mieExtinction.z});
    if (maximumExtinction > 0.0f) {
        scale = std::min(scale, 1000.0f / maximumExtinction);
    }
    result.mieScattering = authored.mieScattering * scale;
    result.mieExtinction = authored.mieExtinction * scale;
    return result;
}

} // namespace metallic::environment
