#pragma once

// Shared C++ / Slang parameter ABI for ScreenSpaceDiffuseGIPass
// (half-res 1-bounce screen-space diffuse GI + temporal filter + bilateral SRAO/GI composite).
#ifdef __cplusplus
#include "Runtime/Render/Core/ResourceRegistry.h"
#include <cstddef>
#include <cstdint>
namespace metallic::render {
using SSGIUInt = uint32_t;
using SSGISampledFloat4 = GPUResourceHandle<ResourceViewKind::SampledImage>;
using SSGISampledFloat2 = GPUResourceHandle<ResourceViewKind::SampledImage>;
using SSGISampledFloat = GPUResourceHandle<ResourceViewKind::SampledImage>;
using SSGISampledUInt = GPUResourceHandle<ResourceViewKind::SampledImage>;
using SSGIStorageFloat4 = GPUResourceHandle<ResourceViewKind::StorageImage>;
using SSGIStorageUInt = GPUResourceHandle<ResourceViewKind::StorageImage>;
using SSGIBufferView = GPUResourceHandle<ResourceViewKind::RawBuffer>;
using SSGIBufferSH = GPUResourceHandle<ResourceViewKind::RawBuffer>;

inline constexpr SSGIUInt kSSGIFlagHistoryValid = 1u << 0u;
inline constexpr SSGIUInt kSSGIFlagPreExposedHdr = 1u << 1u;
inline constexpr SSGIUInt kSSGIFlagHasMotion = 1u << 2u;
inline constexpr SSGIUInt kSSGIFlagHasShortRangeAO = 1u << 3u;
inline constexpr SSGIUInt kSSGIFlagHasSkySH = 1u << 4u;
inline constexpr SSGIUInt kSSGIFlagEnableGI = 1u << 5u;
#else
namespace Metallic {
typealias SSGIUInt = uint;
typealias SSGISampledFloat4 = ResourceHandle<Texture2D<float4>>;
typealias SSGISampledFloat2 = ResourceHandle<Texture2D<float2>>;
typealias SSGISampledFloat = ResourceHandle<Texture2D<float>>;
typealias SSGISampledUInt = ResourceHandle<Texture2D<uint>>;
typealias SSGIStorageFloat4 = ResourceHandle<RWTexture2D<float4>>;
typealias SSGIStorageUInt = ResourceHandle<RWTexture2D<uint>>;
typealias SSGIBufferView = ResourceHandle<StructuredBuffer<ViewConstants>>;
typealias SSGIBufferSH = ResourceHandle<StructuredBuffer<float4>>;

static const SSGIUInt kSSGIFlagHistoryValid = 1u << 0u;
static const SSGIUInt kSSGIFlagPreExposedHdr = 1u << 1u;
static const SSGIUInt kSSGIFlagHasMotion = 1u << 2u;
static const SSGIUInt kSSGIFlagHasShortRangeAO = 1u << 3u;
static const SSGIUInt kSSGIFlagHasSkySH = 1u << 4u;
static const SSGIUInt kSSGIFlagEnableGI = 1u << 5u;
#endif

struct ScreenSpaceDiffuseGIParams {
    SSGISampledFloat4 sceneColor;
    SSGISampledFloat depth;
    SSGISampledFloat4 normal;
    SSGISampledFloat4 diffuseAlbedo;
    SSGISampledFloat2 motionVectors;
    SSGISampledUInt shortRangeAORaw;
    SSGISampledFloat2 blueNoiseVec2;
    SSGISampledFloat4 halfColorDepthRead;
    SSGISampledFloat4 rawGIRead;
    SSGISampledFloat4 prevGI;
    SSGISampledUInt prevAO;
    SSGISampledUInt prevGeometry;
    SSGISampledFloat4 filteredGIRead;
    SSGISampledUInt filteredAORead;
    SSGISampledUInt filteredGeomRead;
    SSGIStorageFloat4 halfColorDepthWrite;
    SSGIStorageFloat4 rawGIWrite;
    SSGIStorageFloat4 currGIWrite;
    SSGIStorageUInt currAOWrite;
    SSGIStorageUInt currGeomWrite;
    SSGIStorageFloat4 colorOut;
    SSGIBufferView view;
    SSGIBufferSH skySH;
    SSGIUInt fullWidth;
    SSGIUInt fullHeight;
    SSGIUInt halfWidth;
    SSGIUInt halfHeight;
    SSGIUInt flags;
    SSGIUInt rayCount;
    SSGIUInt stepsPerRay;
    SSGIUInt frameIndex;
    float hdrPreExposure;
    float prevToCurrExposureScale;
    float fireflyMaxLuminance;
    float giIntensity;
    float aoStrength;
    float maxTraceDistance;
    float maxScreenFraction;
    float thicknessMeters;
    float relativeThickness;
    float maxHistoryFrames;
    float fadeStartDistance;
    float fadeEndDistance;
    float envIntensity;
    float envCosYaw;
    float envSinYaw;
    SSGIUInt padding0;
    SSGIUInt padding1;
};

#ifdef __cplusplus
inline constexpr uint64_t kScreenSpaceDiffuseGIABI = 0x5353474900010001ull;
static_assert(sizeof(ScreenSpaceDiffuseGIParams) == 192 &&
    offsetof(ScreenSpaceDiffuseGIParams, sceneColor) == 0 &&
    offsetof(ScreenSpaceDiffuseGIParams, depth) == 4 &&
    offsetof(ScreenSpaceDiffuseGIParams, normal) == 8 &&
    offsetof(ScreenSpaceDiffuseGIParams, diffuseAlbedo) == 12 &&
    offsetof(ScreenSpaceDiffuseGIParams, motionVectors) == 16 &&
    offsetof(ScreenSpaceDiffuseGIParams, shortRangeAORaw) == 20 &&
    offsetof(ScreenSpaceDiffuseGIParams, blueNoiseVec2) == 24 &&
    offsetof(ScreenSpaceDiffuseGIParams, halfColorDepthRead) == 28 &&
    offsetof(ScreenSpaceDiffuseGIParams, rawGIRead) == 32 &&
    offsetof(ScreenSpaceDiffuseGIParams, prevGI) == 36 &&
    offsetof(ScreenSpaceDiffuseGIParams, prevAO) == 40 &&
    offsetof(ScreenSpaceDiffuseGIParams, prevGeometry) == 44 &&
    offsetof(ScreenSpaceDiffuseGIParams, filteredGIRead) == 48 &&
    offsetof(ScreenSpaceDiffuseGIParams, filteredAORead) == 52 &&
    offsetof(ScreenSpaceDiffuseGIParams, filteredGeomRead) == 56 &&
    offsetof(ScreenSpaceDiffuseGIParams, halfColorDepthWrite) == 60 &&
    offsetof(ScreenSpaceDiffuseGIParams, rawGIWrite) == 64 &&
    offsetof(ScreenSpaceDiffuseGIParams, currGIWrite) == 68 &&
    offsetof(ScreenSpaceDiffuseGIParams, currAOWrite) == 72 &&
    offsetof(ScreenSpaceDiffuseGIParams, currGeomWrite) == 76 &&
    offsetof(ScreenSpaceDiffuseGIParams, colorOut) == 80 &&
    offsetof(ScreenSpaceDiffuseGIParams, view) == 84 &&
    offsetof(ScreenSpaceDiffuseGIParams, skySH) == 88 &&
    offsetof(ScreenSpaceDiffuseGIParams, fullWidth) == 92 &&
    offsetof(ScreenSpaceDiffuseGIParams, fullHeight) == 96 &&
    offsetof(ScreenSpaceDiffuseGIParams, halfWidth) == 100 &&
    offsetof(ScreenSpaceDiffuseGIParams, halfHeight) == 104 &&
    offsetof(ScreenSpaceDiffuseGIParams, flags) == 108 &&
    offsetof(ScreenSpaceDiffuseGIParams, rayCount) == 112 &&
    offsetof(ScreenSpaceDiffuseGIParams, stepsPerRay) == 116 &&
    offsetof(ScreenSpaceDiffuseGIParams, frameIndex) == 120 &&
    offsetof(ScreenSpaceDiffuseGIParams, hdrPreExposure) == 124 &&
    offsetof(ScreenSpaceDiffuseGIParams, prevToCurrExposureScale) == 128 &&
    offsetof(ScreenSpaceDiffuseGIParams, fireflyMaxLuminance) == 132 &&
    offsetof(ScreenSpaceDiffuseGIParams, giIntensity) == 136 &&
    offsetof(ScreenSpaceDiffuseGIParams, aoStrength) == 140 &&
    offsetof(ScreenSpaceDiffuseGIParams, maxTraceDistance) == 144 &&
    offsetof(ScreenSpaceDiffuseGIParams, maxScreenFraction) == 148 &&
    offsetof(ScreenSpaceDiffuseGIParams, thicknessMeters) == 152 &&
    offsetof(ScreenSpaceDiffuseGIParams, relativeThickness) == 156 &&
    offsetof(ScreenSpaceDiffuseGIParams, maxHistoryFrames) == 160 &&
    offsetof(ScreenSpaceDiffuseGIParams, fadeStartDistance) == 164 &&
    offsetof(ScreenSpaceDiffuseGIParams, fadeEndDistance) == 168 &&
    offsetof(ScreenSpaceDiffuseGIParams, envIntensity) == 172 &&
    offsetof(ScreenSpaceDiffuseGIParams, envCosYaw) == 176 &&
    offsetof(ScreenSpaceDiffuseGIParams, envSinYaw) == 180 &&
    offsetof(ScreenSpaceDiffuseGIParams, padding0) == 184 &&
    offsetof(ScreenSpaceDiffuseGIParams, padding1) == 188);
#endif
} // namespace metallic::render (C++) / Metallic (Slang)
