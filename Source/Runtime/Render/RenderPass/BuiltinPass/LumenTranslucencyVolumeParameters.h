#pragma once

#ifdef __cplusplus
#include "Runtime/Render/Core/RenderView.h"
#include "LumenGlobalTraceBindings.h"
#include "LumenHardwareRayTracing.h"
#include "LumenSky.h"

namespace metallic::render::builtin_pass {
using VolumeTraceBindings = ShaderLumenGlobalTraceBindings;
using VolumeHardwareTraceBindings = ShaderLumenHardwareTraceBindings;
using VolumeHardwareMaterialBindings = ShaderLumenHardwareMaterialBindings;
using VolumeFloat3 = std::array<float, 3>;
using VolumeFloat4 = std::array<float, 4>;
using VolumeUInt4 = std::array<uint32_t, 4>;
using VolumeBuffer = ShaderBuffer;
using VolumeClipmapBuffer = ShaderBuffer;
using VolumeSampler = ShaderSampler;
using VolumeDepth = ShaderSampledImage;
using VolumeDepthOut = ShaderStorageImage;
using VolumeNoise = ShaderSampledImage;
using VolumeImage2D = ShaderSampledImage;
using VolumeRGB = ShaderSampledImage;
using VolumeRGBOut = ShaderStorageImage;
#else
namespace Metallic.Lumen {
typealias VolumeTraceBindings = LumenGlobalTraceBindings;
#if defined(METALLIC_LUMEN_TRANSLUCENCY_HWRT) && METALLIC_LUMEN_TRANSLUCENCY_HWRT
typealias VolumeHardwareTraceBindings = LumenHardwareTraceBindings;
typealias VolumeHardwareMaterialBindings = LumenHardwareMaterialBindings;
#endif
typealias VolumeFloat3 = float3;
typealias VolumeFloat4 = float4;
typealias VolumeUInt4 = uint4;
typealias VolumeBuffer = ResourceHandle<StructuredBuffer<uint>>;
typealias VolumeClipmapBuffer = ResourceHandle<StructuredBuffer<LumenRadianceCacheClipmap>>;
typealias VolumeSampler = SamplerHandle;
typealias VolumeDepth = ResourceHandle<Texture2D<float>>;
typealias VolumeDepthOut = ResourceHandle<RWTexture2D<float>>;
typealias VolumeNoise = ResourceHandle<Texture2D<float2>>;
typealias VolumeImage2D = ResourceHandle<Texture2D<float4>>;
typealias VolumeRGB = ResourceHandle<Texture3D<float4>>;
typealias VolumeRGBOut = ResourceHandle<RWTexture3D<float4>>;
#endif

struct LumenTranslucencyVolumeParameters {
    ViewCameraConstants camera;
    ViewCameraConstants previousCamera;
    VolumeUInt4 grid; // active XYZ, pixel size
    VolumeUInt4 tracing; // clipmaps, blue-noise frame, allocated slices, spatial filter enabled
    VolumeFloat3 frameJitter;
    float maxRayIntensity;
    VolumeUInt4 wrcConfig; // wrcEnabled, clipmapBias, temporalReprojection, temporalHistoryValid
    VolumeFloat4 lightingTemporal; // skylightLeaking, invFullSkylightLeakingDistance, temporalWeight, previousActiveSlices
    VolumeUInt4 traceAmortization; // raysPerFroxel (9 or 3), directionPhase (0..2), unused, unused
    VolumeFloat4 traceBounds; // maxTraceDistance, unused, unused, unused
    LumenSkyParameters sky;
    VolumeTraceBindings scene;
    VolumeNoise blueNoise;
    VolumeDepth depth, maxVisibleDepth;
    VolumeDepthOut maxVisibleDepthOut;
    VolumeRGB trace, filtered;
    VolumeRGBOut traceOut, filteredOut, ambientOut, directionalOut;
    VolumeBuffer cacheIndirection;
    VolumeClipmapBuffer cacheClipmaps;
    VolumeImage2D cacheRadiance;
    VolumeSampler cacheSampler;
    VolumeRGB ambientHistory, directionalHistory;
    VolumeSampler historySampler;
    VolumeRGBOut ambientHistoryOut, directionalHistoryOut;
    VolumeRGBOut ambientUnfilteredOut, directionalUnfilteredOut;
};

#if defined(__cplusplus) || (defined(METALLIC_LUMEN_TRANSLUCENCY_HWRT) && METALLIC_LUMEN_TRANSLUCENCY_HWRT)
#ifdef __cplusplus
struct alignas(16) LumenTranslucencyVolumeHardwareParameters {
#else
struct LumenTranslucencyVolumeHardwareParameters {
#endif
    VolumeHardwareTraceBindings hwScene;
    LumenTranslucencyVolumeParameters volume;
};

#ifdef __cplusplus
struct alignas(16) LumenTranslucencyVolumeHardwareMaterialParameters {
#else
struct LumenTranslucencyVolumeHardwareMaterialParameters {
#endif
    VolumeHardwareTraceBindings hwScene;
    VolumeHardwareMaterialBindings hwMaterial;
    LumenTranslucencyVolumeParameters volume;
};
#endif

#ifdef __cplusplus
constexpr uint64_t kLumenTranslucencyVolumeABI = 0x4c54564f00000006ull;
constexpr uint64_t kLumenTranslucencyVolumeHardwareABI = 0x4c54564f00000007ull;
constexpr uint64_t kLumenTranslucencyVolumeHardwareMaterialABI = 0x4c54564f00000008ull;
static_assert(offsetof(LumenTranslucencyVolumeParameters, previousCamera) == 80);
static_assert(offsetof(LumenTranslucencyVolumeParameters, maxRayIntensity) == 204);
static_assert(offsetof(LumenTranslucencyVolumeParameters, wrcConfig) == 208);
static_assert(offsetof(LumenTranslucencyVolumeParameters, lightingTemporal) == 224);
static_assert(offsetof(LumenTranslucencyVolumeParameters, traceAmortization) == 240);
static_assert(offsetof(LumenTranslucencyVolumeParameters, traceBounds) == 256);
static_assert(offsetof(LumenTranslucencyVolumeParameters, scene) == 288);
static_assert(offsetof(LumenTranslucencyVolumeParameters, cacheIndirection) == 372);
static_assert(offsetof(LumenTranslucencyVolumeParameters, ambientHistory) == 388);
static_assert(offsetof(LumenTranslucencyVolumeParameters, directionalUnfilteredOut) == 412);
static_assert(sizeof(LumenTranslucencyVolumeParameters) == 416);
static_assert(offsetof(LumenTranslucencyVolumeHardwareParameters, hwScene) == 0);
static_assert(offsetof(LumenTranslucencyVolumeHardwareParameters, volume) == 64);
static_assert(sizeof(LumenTranslucencyVolumeHardwareParameters) == 480);
static_assert(offsetof(LumenTranslucencyVolumeHardwareMaterialParameters, hwScene) == 0);
static_assert(offsetof(LumenTranslucencyVolumeHardwareMaterialParameters, hwMaterial) == 64);
static_assert(offsetof(LumenTranslucencyVolumeHardwareMaterialParameters, volume) == 144);
static_assert(sizeof(LumenTranslucencyVolumeHardwareMaterialParameters) == 560);
#endif
} // namespace metallic::render::builtin_pass (C++) / Metallic.Lumen (Slang)
