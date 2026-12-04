#pragma once

#ifdef __cplusplus
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include <array>
#include <cstddef>

namespace metallic::render {
using CloudViewFloat2 = std::array<float, 2>;
using CloudViewFloat4 = std::array<float, 4>;
using CloudViewUInt2 = std::array<uint32_t, 2>;
using CloudViewUInt = uint32_t;
using CloudViewColorIn = ShaderSampledImage;
using CloudViewScalarIn = ShaderSampledImage;
using CloudViewColorOut = ShaderStorageImage;
using CloudViewDepthPairIn = ShaderSampledImage;
using CloudViewDepthPairOut = ShaderStorageImage;
using CloudViewScalarOut = ShaderStorageImage;
using CloudViewCountIn = ShaderSampledImage;
using CloudViewCountOut = ShaderStorageImage;
using CloudViewAtmosphere = ShaderBuffer;
using CloudViewBuffer = ShaderBuffer;
using CloudViewVoxelIn = ShaderSampledImage;
using CloudViewVoxelOut = ShaderStorageImage;
using CloudViewSampler = GPUSamplerHandle;
#else
import ShaderCore;
import AtmosphereTypes;
using Metallic;
namespace Metallic {
typealias CloudViewFloat2 = float2;
typealias CloudViewFloat4 = float4;
typealias CloudViewUInt2 = uint2;
typealias CloudViewUInt = uint;
typealias CloudViewColorIn = ResourceHandle<Texture2D<float4>>;
typealias CloudViewScalarIn = ResourceHandle<Texture2D<float>>;
typealias CloudViewColorOut = ResourceHandle<RWTexture2D<float4>>;
typealias CloudViewDepthPairIn = ResourceHandle<Texture2D<float2>>;
typealias CloudViewDepthPairOut = ResourceHandle<RWTexture2D<float2>>;
typealias CloudViewScalarOut = ResourceHandle<RWTexture2D<float>>;
typealias CloudViewCountIn = ResourceHandle<Texture2D<uint>>;
typealias CloudViewCountOut = ResourceHandle<RWTexture2D<uint>>;
typealias CloudViewAtmosphere = ResourceHandle<StructuredBuffer<GPUAtmosphereParameters>>;
typealias CloudViewBuffer = ResourceHandle<ByteAddressBuffer>;
typealias CloudViewVoxelIn = ResourceHandle<Texture3D<float2>>;
typealias CloudViewVoxelOut = ResourceHandle<RWTexture3D<float2>>;
typealias CloudViewSampler = SamplerHandle;
#endif

struct VolumetricCloudViewParams {
    ViewCameraConstants camera;
    CloudViewFloat2 jitter;
    CloudViewColorIn sceneColor;
    CloudViewScalarIn depth;
    CloudViewAtmosphere atmosphereParameters;
    CloudViewColorIn transmittanceLut, multiScatteringLut;
    CloudViewBuffer aerialPerspective, worldShadowFaces;
    CloudViewUInt shadowMask;
    CloudViewScalarIn blueNoise;
    CloudViewColorOut color, scattering;
    CloudViewScalarOut transmittance, cloudDepth;
    CloudViewUInt skyVisible;
    ViewCameraConstants previousCamera;
    CloudViewUInt2 tracingPixelOffset;
    CloudViewUInt noiseFrameIndex;
    float invDistanceToSampleCountMax; // Reciprocal metres.
    CloudViewColorIn currentFar, currentNear, currentDepth;
    CloudViewColorIn previousFar, previousNear, previousDepth;
    CloudViewColorOut writeFar, writeNear, writeDepth;
    CloudViewDepthPairIn currentRepresentativeDepth, previousRepresentativeDepth;
    CloudViewDepthPairOut writeRepresentativeDepth;
    CloudViewUInt viewRaySampleMaxCount, shadowViewRaySampleMaxCount;
    CloudViewCountIn previousStaticSampleCount;
    CloudViewCountOut writeStaticSampleCount;
    CloudViewUInt staticSamplePhase;
    CloudViewUInt skySpatialFilter;
    CloudViewUInt historyDivisor, traceStorageStride;
    CloudViewFloat4 farShadowGridMinKm, farShadowGridInvExtentKm;
    CloudViewVoxelIn farShadowCache;
    CloudViewSampler farShadowSampler;
    CloudViewUInt voxelTraceMode;
    CloudViewUInt staticSampleCount;
};

struct VolumetricCloudFarShadowParams {
    CloudViewFloat4 observerPlanetBottom, observerWorldTop;
    CloudViewFloat4 cloudAdvection, cloudDetailSampling;
    CloudViewFloat4 farShadowGridMinKm, farShadowGridInvExtentKm;
    CloudViewAtmosphere atmosphereParameters;
    CloudViewVoxelOut writeFarShadowCache;
    CloudViewUInt shadowViewRaySampleMaxCount;
    CloudViewUInt phase, phaseCount;
};

#ifdef __cplusplus
inline constexpr uint32_t kCloudStaticBaseStrata = 4;
inline constexpr uint32_t kCloudFarShadowWidth = 256, kCloudFarShadowHeight = 32;
inline constexpr float kCloudSplitDistanceMeters = 500.0f;
inline constexpr uint32_t kVoxelCloudTraceFixed = 0, kVoxelCloudTraceSkipEmpty = 1, kVoxelCloudTraceAdaptive = 2;
inline constexpr uint64_t kVolumetricCloudViewABI = 0x56434c440000000bull;
inline constexpr uint64_t kVolumetricCloudFarShadowABI = 0x5643465300000002ull;
static_assert(offsetof(VolumetricCloudViewParams, sceneColor) == 88);
static_assert(offsetof(VolumetricCloudViewParams, cloudDepth) == 136);
static_assert(offsetof(VolumetricCloudViewParams, previousCamera) == 144);
static_assert(offsetof(VolumetricCloudViewParams, invDistanceToSampleCountMax) == 236);
static_assert(offsetof(VolumetricCloudViewParams, writeFar) == 264);
static_assert(offsetof(VolumetricCloudViewParams, writeRepresentativeDepth) == 284);
static_assert(offsetof(VolumetricCloudViewParams, viewRaySampleMaxCount) == 288);
static_assert(offsetof(VolumetricCloudViewParams, shadowViewRaySampleMaxCount) == 292);
static_assert(offsetof(VolumetricCloudViewParams, previousStaticSampleCount) == 296);
static_assert(offsetof(VolumetricCloudViewParams, staticSamplePhase) == 304);
static_assert(offsetof(VolumetricCloudViewParams, skySpatialFilter) == 308);
static_assert(offsetof(VolumetricCloudViewParams, historyDivisor) == 312);
static_assert(offsetof(VolumetricCloudViewParams, traceStorageStride) == 316);
static_assert(offsetof(VolumetricCloudViewParams, farShadowGridMinKm) == 320);
static_assert(offsetof(VolumetricCloudViewParams, farShadowCache) == 352);
static_assert(offsetof(VolumetricCloudViewParams, farShadowSampler) == 356);
static_assert(offsetof(VolumetricCloudViewParams, voxelTraceMode) == 360);
static_assert(offsetof(VolumetricCloudViewParams, staticSampleCount) == 364);
static_assert(sizeof(VolumetricCloudViewParams) == 368);
static_assert(offsetof(VolumetricCloudFarShadowParams, farShadowGridMinKm) == 64);
static_assert(offsetof(VolumetricCloudFarShadowParams, atmosphereParameters) == 96);
static_assert(offsetof(VolumetricCloudFarShadowParams, phaseCount) == 112);
static_assert(sizeof(VolumetricCloudFarShadowParams) == 116);
#else
static const uint kCloudStaticBaseStrata = 4u;
static const uint kCloudFarShadowWidth = 256u, kCloudFarShadowHeight = 32u;
static const float kCloudSplitDistanceMeters = 500.0f;
static const uint kVoxelCloudTraceFixed = 0u, kVoxelCloudTraceSkipEmpty = 1u, kVoxelCloudTraceAdaptive = 2u;
#endif
} // namespace metallic::render (C++) / Metallic (Slang)
