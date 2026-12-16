#pragma once

#include "Runtime/Render/Core/HistoryResources.h"

#include <algorithm>
#include <array>
#include <string>
#include <string_view>

namespace metallic::render::builtin_pass {

inline bool lumenGlobalSunLightingChanged(float previousMax, float currentMax)
{
    // UE 5.7.4 LumenSceneRendering.cpp, UpdateGlobalLightingState.
    const float ratio = std::max(previousMax, 0.00001f) / std::max(currentMax, 0.00001f);
    return ratio > 4.0f || ratio < 0.25f;
}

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
