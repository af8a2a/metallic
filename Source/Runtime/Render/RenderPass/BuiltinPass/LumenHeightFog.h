#pragma once

#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/Environment/CelestialLighting.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace metallic::render::builtin_pass {

// Shared C++/Slang ABI for analytical dual-layer exponential height fog along Lumen rays.
// Reference: UE6 LumenTracingCommon.ush (GetFogOnRay / GetFogOnLuminance) and
// HeightFogCommon.ush (PreComputeFogOriginFactor / CalculateLineIntegralShared / GetExponentialHeightFog).
struct alignas(16) ShaderLumenHeightFogParams {
    // {densityCm, heightFalloffCm, heightCm, startDistanceCm}
    std::array<float, 4> layer0{};
    // {secondDensityCm, secondHeightFalloffCm, secondHeightCm, phaseG}
    std::array<float, 4> layer1{};
    // {albedo.r, albedo.g, albedo.b, enabled (1.0f when active, 0.0f otherwise)}
    std::array<float, 4> albedoAndFlags{};
    // {emissive.r, emissive.g, emissive.b, 0.0f} in scene working color space
    std::array<float, 4> emissive{};
    // {toSunDir.x, toSunDir.y, toSunDir.z, directionalScatteringIntensity}
    std::array<float, 4> lightDirection{};
    // {sunIrradiance.r, sunIrradiance.g, sunIrradiance.b, 0.0f} in scene working color space
    std::array<float, 4> lightColor{};

    bool operator==(const ShaderLumenHeightFogParams&) const = default;
};
using LumenHeightFogParams = ShaderLumenHeightFogParams;

static_assert(sizeof(ShaderLumenHeightFogParams) == 96);
static_assert(alignof(ShaderLumenHeightFogParams) == 16);
static_assert(offsetof(ShaderLumenHeightFogParams, layer0) == 0);
static_assert(offsetof(ShaderLumenHeightFogParams, layer1) == 16);
static_assert(offsetof(ShaderLumenHeightFogParams, albedoAndFlags) == 32);
static_assert(offsetof(ShaderLumenHeightFogParams, emissive) == 48);
static_assert(offsetof(ShaderLumenHeightFogParams, lightDirection) == 64);
static_assert(offsetof(ShaderLumenHeightFogParams, lightColor) == 80);
static_assert(std::is_trivially_copyable_v<ShaderLumenHeightFogParams>);

inline ShaderLumenHeightFogParams packLumenHeightFogParams(
    const environment::EnvironmentSnapshot& env, bool enabled)
{
    const auto& fog = env.volumetricFog;
    const float extinctionScale = std::max(fog.extinctionScale, 0.0f);
    const float density0 = std::max((fog.density / 1000.0f) * extinctionScale, 0.0f);
    const float density1 = std::max((fog.secondDensity / 1000.0f) * extinctionScale, 0.0f);
    if (!enabled || !fog.enabled || (density0 <= 0.0f && density1 <= 0.0f)) {
        return {};
    }

    ShaderLumenHeightFogParams params{};
    params.layer0 = {
        density0,
        std::max(fog.heightFalloff / 1000.0f, 0.0f),
        fog.heightMeters * 100.0f,
        std::max(fog.startDistanceMeters * 100.0f, 0.0f),
    };
    params.layer1 = {
        density1,
        std::max(fog.secondHeightFalloff / 1000.0f, 0.0f),
        (fog.heightMeters + fog.secondHeightOffsetMeters) * 100.0f,
        std::clamp(fog.scatteringDistribution, -0.99f, 0.99f),
    };

    const auto albedo = color::fromLinearRec709({fog.albedo.x, fog.albedo.y, fog.albedo.z});
    params.albedoAndFlags = {
        std::max(albedo[0], 0.0f),
        std::max(albedo[1], 0.0f),
        std::max(albedo[2], 0.0f),
        1.0f,
    };

    const auto emissive = color::fromLinearRec709({fog.emissive.x, fog.emissive.y, fog.emissive.z});
    params.emissive = {
        std::max(emissive[0], 0.0f),
        std::max(emissive[1], 0.0f),
        std::max(emissive[2], 0.0f),
        0.0f,
    };

    const auto sun = buildCelestialLightRecords(env)[0];
    if ((sun.flags & kGPUCelestialLightEnabled) != 0u && fog.directionalScatteringIntensity > 0.0f) {
        const float dx = -sun.direction[0];
        const float dy = -sun.direction[1];
        const float dz = -sun.direction[2];
        const float lenSq = dx * dx + dy * dy + dz * dz;
        if (lenSq > 1e-12f) {
            const float invLen = 1.0f / std::sqrt(lenSq);
            params.lightDirection = {
                dx * invLen,
                dy * invLen,
                dz * invLen,
                fog.directionalScatteringIntensity,
            };
            params.lightColor = {
                std::max(sun.irradiance[0], 0.0f),
                std::max(sun.irradiance[1], 0.0f),
                std::max(sun.irradiance[2], 0.0f),
                0.0f,
            };
        }
    }
    return params;
}

struct LumenHeightFogHistoryKey {
    std::array<float, 4> layer0{};
    std::array<float, 4> layer1{};
    std::array<float, 4> albedoAndFlags{};
    std::array<float, 4> emissive{};
    float directionalScatteringIntensity = 0.0f;

    bool operator==(const LumenHeightFogHistoryKey&) const = default;
};

// Exclude smooth sun direction/irradiance from the reflection history key so rotating
// the sun with volumetric fog enabled does not hard-reset reflection accumulation.
inline LumenHeightFogHistoryKey lumenHeightFogHistoryKey(const ShaderLumenHeightFogParams& params)
{
    return {
        .layer0 = params.layer0,
        .layer1 = params.layer1,
        .albedoAndFlags = params.albedoAndFlags,
        .emissive = params.emissive,
        .directionalScatteringIntensity = params.lightDirection[3],
    };
}

} // namespace metallic::render::builtin_pass
