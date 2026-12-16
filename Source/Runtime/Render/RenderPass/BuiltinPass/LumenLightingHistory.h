#pragma once

#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Core/HistoryResources.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <string>
#include <string_view>

namespace metallic::render::builtin_pass {

inline bool lumenGlobalSunLightingChanged(float previousMax, float currentMax)
{
    // UE 5.7.4 LumenSceneRendering.cpp, UpdateGlobalLightingState.
    const float ratio = std::max(previousMax, 0.00001f) / std::max(currentMax, 0.00001f);
    return ratio > 4.0f || ratio < 0.25f;
}

struct LumenCelestialMotionSample {
    bool valid = false;
    std::array<float, 3> direction{};
    float irradianceMax = 0.0f;
    bool cloudMotionActive = false;
    double elapsedSeconds = 0.0;
    float cloudWindSpeed = 0.0f;
};

inline LumenCelestialMotionSample sampleLumenCelestialMotion(
    const environment::EnvironmentSnapshot& env, float irradianceMax)
{
    const bool cloudMotion = environment::weatherMovesClouds(env.source, env.weather);
    const double elapsed = std::isfinite(env.elapsedSeconds) ? env.elapsedSeconds : 0.0;
    const float windSpeed = std::max(env.weather.windSpeed, 0.0f);
    const auto extract = [&](const environment::CelestialLight& light) -> LumenCelestialMotionSample {
        if (!light.enabled) { return {false, {}, 0.0f, cloudMotion, elapsed, windSpeed}; }
        const float dx = light.direction.x;
        const float dy = light.direction.y;
        const float dz = light.direction.z;
        const float lenSq = dx * dx + dy * dy + dz * dz;
        if (!std::isfinite(lenSq) || lenSq <= 1e-12f) { return {false, {}, 0.0f, cloudMotion, elapsed, windSpeed}; }
        const float invLen = 1.0f / std::sqrt(lenSq);
        return {true, {dx * invLen, dy * invLen, dz * invLen}, std::max(irradianceMax, 0.0f),
            cloudMotion, elapsed, windSpeed};
    };
    if (auto sun = extract(env.celestial[0]); sun.valid) { return sun; }
    return extract(env.celestial[1]);
}

class LumenCelestialFastUpdateTracker {
public:
    void reset()
    {
        hasPrevious_ = false;
        previous_ = {};
        decayed_ = 0.0f;
    }

    float update(const LumenCelestialMotionSample& current, bool historyValid, float decayRate = 0.65f)
    {
        if (!historyValid || !hasPrevious_) {
            previous_ = current;
            hasPrevious_ = true;
            decayed_ = 0.0f;
            return 0.0f;
        }
        float angularDrive = 0.0f;
        if (previous_.valid && current.valid) {
            const float cosAngle = std::clamp(
                previous_.direction[0] * current.direction[0] +
                previous_.direction[1] * current.direction[1] +
                previous_.direction[2] * current.direction[2], -1.0f, 1.0f);
            const float angleDeg = std::acos(cosAngle) * (180.0f / std::numbers::pi_v<float>);
            angularDrive = std::clamp((angleDeg - 0.05f) / 1.45f, 0.0f, 1.0f);
        }
        float irradianceDrive = 0.0f;
        const float peakIrradiance = std::max({previous_.irradianceMax, current.irradianceMax, 1e-5f});
        const float relativeChange = std::abs(current.irradianceMax - previous_.irradianceMax) / peakIrradiance;
        if (previous_.valid || current.valid) {
            irradianceDrive = std::clamp((relativeChange - 0.01f) / 0.34f, 0.0f, 1.0f);
        }
        float cloudDrive = 0.0f;
        if (previous_.cloudMotionActive && current.cloudMotionActive) {
            const double deltaSeconds = std::abs(current.elapsedSeconds - previous_.elapsedSeconds);
            const double travelMetres = deltaSeconds * double(current.cloudWindSpeed);
            // Smooth cloud-shadow advection ramps up fast convergence without pinning
            // continuous breezy scenes at the minimum 6-frame window.
            cloudDrive = std::clamp(static_cast<float>((travelMetres - 0.01) / 1.5), 0.0f, 0.75f);
        }
        const float instant = std::max({angularDrive, irradianceDrive, cloudDrive});
        decayed_ = std::max(instant, decayed_ * std::clamp(decayRate, 0.0f, 0.99f));
        if (decayed_ < 0.02f) { decayed_ = 0.0f; }
        previous_ = current;
        return decayed_;
    }

    void triggerBurst() { decayed_ = 1.0f; }
    float currentAmount() const { return decayed_; }

private:
    bool hasPrevious_ = false;
    LumenCelestialMotionSample previous_{};
    float decayed_ = 0.0f;
};

inline std::array<std::string, 2> lumenTemporalHistoryNames(std::string_view producer)
{
    const auto prefix = "LumenTemporalHistory." + std::string(producer) + ".";
    return {prefix + "state", prefix + "geometry"};
}

inline Result<> ensureLumenTemporalHistory(HistoryResourceManager& history,
    const std::array<std::string, 2>& names, uint32_t width, uint32_t height, bool preserveGeometryMotion = false)
{
    constexpr std::array formats{Format::R32Sfloat, Format::RGBA32Sfloat};
    for (size_t index = 0; index < names.size(); ++index) {
        const TextureDesc desc{
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
            .format = formats[index],
            .width = width, .height = height, .depth = 1, .mipCount = 1, .layerCount = 1,
            .memoryLocation = MemoryLocation::Device,
        };
        if (auto result = history.ensureTexture(names[index], desc, {}, preserveGeometryMotion); !result) { return result; }
    }
    return {};
}

} // namespace metallic::render::builtin_pass
