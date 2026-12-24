#pragma once

#ifdef __cplusplus
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include <array>
#include <cstddef>

#define CLOUD_VIEW_PUBLIC
namespace metallic::render {
using CloudViewFloat2 = std::array<float, 2>;
using CloudViewFloat4 = std::array<float, 4>;
using CloudViewUInt2 = std::array<uint32_t, 2>;
using CloudViewUInt4 = std::array<uint32_t, 4>;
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
#define CLOUD_VIEW_PUBLIC public
import ShaderCore;
import AtmosphereTypes;
using Metallic;
namespace Metallic {
typealias CloudViewFloat2 = float2;
typealias CloudViewFloat4 = float4;
typealias CloudViewUInt2 = uint2;
typealias CloudViewUInt4 = uint4;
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
typealias CloudViewVoxelIn = ResourceHandle<Texture3D<float4>>;
typealias CloudViewVoxelOut = ResourceHandle<RWTexture3D<float4>>;
typealias CloudViewSampler = SamplerHandle;
#endif

CLOUD_VIEW_PUBLIC struct VolumetricCloudViewParams {
    CLOUD_VIEW_PUBLIC ViewCameraConstants camera;
    CLOUD_VIEW_PUBLIC CloudViewFloat2 jitter;
    CLOUD_VIEW_PUBLIC CloudViewColorIn sceneColor;
    CLOUD_VIEW_PUBLIC CloudViewScalarIn depth;
    CLOUD_VIEW_PUBLIC CloudViewAtmosphere atmosphereParameters;
    CLOUD_VIEW_PUBLIC CloudViewColorIn transmittanceLut, multiScatteringLut;
    CLOUD_VIEW_PUBLIC CloudViewBuffer aerialPerspective, worldShadowFaces;
    CLOUD_VIEW_PUBLIC CloudViewUInt shadowMask;
    CLOUD_VIEW_PUBLIC CloudViewScalarIn blueNoise;
    CLOUD_VIEW_PUBLIC CloudViewColorOut color, scattering;
    CLOUD_VIEW_PUBLIC CloudViewScalarOut transmittance, cloudDepth;
    CLOUD_VIEW_PUBLIC CloudViewUInt skyVisible;
    CLOUD_VIEW_PUBLIC ViewCameraConstants previousCamera;
    CLOUD_VIEW_PUBLIC CloudViewUInt2 tracingPixelOffset;
    CLOUD_VIEW_PUBLIC CloudViewUInt noiseFrameIndex;
    CLOUD_VIEW_PUBLIC float invDistanceToSampleCountMax; // Reciprocal metres.
    CLOUD_VIEW_PUBLIC CloudViewColorIn currentFar, currentNear, currentDepth;
    CLOUD_VIEW_PUBLIC CloudViewColorIn previousFar, previousNear, previousDepth;
    CLOUD_VIEW_PUBLIC CloudViewColorOut writeFar, writeNear, writeDepth;
    CLOUD_VIEW_PUBLIC CloudViewDepthPairIn currentRepresentativeDepth, previousRepresentativeDepth;
    CLOUD_VIEW_PUBLIC CloudViewDepthPairOut writeRepresentativeDepth;
    CLOUD_VIEW_PUBLIC CloudViewUInt viewRaySampleMaxCount, shadowViewRaySampleMaxCount;
    CLOUD_VIEW_PUBLIC CloudViewCountIn previousStaticSampleCount;
    CLOUD_VIEW_PUBLIC CloudViewCountOut writeStaticSampleCount;
    CLOUD_VIEW_PUBLIC CloudViewUInt staticSamplePhase;
    CLOUD_VIEW_PUBLIC CloudViewUInt skySpatialFilter;
    CLOUD_VIEW_PUBLIC CloudViewUInt historyDivisor, traceStorageStride;
    CLOUD_VIEW_PUBLIC CloudViewFloat4 farShadowGridMinKm, farShadowGridInvExtentKm;
    CLOUD_VIEW_PUBLIC CloudViewVoxelIn farShadowCache;
    CLOUD_VIEW_PUBLIC CloudViewSampler farShadowSampler;
    CLOUD_VIEW_PUBLIC CloudViewUInt voxelTraceMode;
    CLOUD_VIEW_PUBLIC CloudViewUInt staticSampleCount;
    CLOUD_VIEW_PUBLIC float hdrPreExposure;
    CLOUD_VIEW_PUBLIC CloudViewUInt preExposedHdr;
    CLOUD_VIEW_PUBLIC CloudViewUInt shadingMode;
    CLOUD_VIEW_PUBLIC CloudViewBuffer neuralWeightBuffer;
    CLOUD_VIEW_PUBLIC CloudViewColorIn neuralEnvLutTexture;
    CLOUD_VIEW_PUBLIC CloudViewUInt neuralEvalFlags;
    CLOUD_VIEW_PUBLIC CloudViewUInt neuralReserved1;
    CLOUD_VIEW_PUBLIC CloudViewUInt neuralReserved2;
    CLOUD_VIEW_PUBLIC CloudViewUInt4 neuralWeightOffsets0;
    CLOUD_VIEW_PUBLIC CloudViewUInt4 neuralWeightOffsets1;
    CLOUD_VIEW_PUBLIC CloudViewUInt4 neuralBiasOffsets0;
    CLOUD_VIEW_PUBLIC CloudViewUInt4 neuralBiasOffsets1;
    CLOUD_VIEW_PUBLIC CloudViewFloat4 neuralPhaseWeightsAlbedo; // xyz = phaseWeights[0..2], w = singleScatteringAlbedo
    CLOUD_VIEW_PUBLIC CloudViewFloat4 neuralPhaseGAndCap;       // xyz = phaseG[0..2], w = whiteFurnaceCap
    CLOUD_VIEW_PUBLIC CloudViewFloat4 neuralShadingScales;      // x = multiScatterScale, y = ambientScale, z = groundBounceScale, w = expShift
};

CLOUD_VIEW_PUBLIC struct CloudNeuralEnvironmentLutParams {
    CLOUD_VIEW_PUBLIC CloudViewAtmosphere atmosphereParameters;
    CLOUD_VIEW_PUBLIC CloudViewColorIn transmittanceLut;
    CLOUD_VIEW_PUBLIC CloudViewColorIn multiScatteringLut;
    CLOUD_VIEW_PUBLIC CloudViewColorOut outputLut;
};

CLOUD_VIEW_PUBLIC struct VolumetricCloudFarShadowParams {
    CLOUD_VIEW_PUBLIC CloudViewFloat4 observerPlanetBottom, observerWorldTop;
    CLOUD_VIEW_PUBLIC CloudViewFloat4 cloudAdvection, cloudDetailSampling;
    CLOUD_VIEW_PUBLIC CloudViewFloat4 farShadowGridMinKm, farShadowGridInvExtentKm;
    CLOUD_VIEW_PUBLIC CloudViewAtmosphere atmosphereParameters;
    CLOUD_VIEW_PUBLIC CloudViewVoxelOut writeFarShadowCache;
    CLOUD_VIEW_PUBLIC CloudViewUInt shadowViewRaySampleMaxCount;
    CLOUD_VIEW_PUBLIC CloudViewUInt phase, phaseCount;
};

#ifdef __cplusplus
inline constexpr uint32_t kCloudStaticBaseStrata = 4;
inline constexpr uint32_t kCloudFarShadowWidth = 128, kCloudFarShadowHeight = 32;
inline constexpr float kCloudSplitDistanceMeters = 500.0f;
inline constexpr uint32_t kVoxelCloudTraceFixed = 0, kVoxelCloudTraceSkipEmpty = 1, kVoxelCloudTraceAdaptive = 2;
inline constexpr uint32_t kCloudShadingAnalytical = 0, kCloudShadingNeural = 1;
inline constexpr uint32_t kCloudNeuralEnvLutWidth = 9;
inline constexpr uint32_t kCloudNeuralFlagMultiScatterStride2 = 1u << 0u;
inline constexpr uint32_t kCloudNeuralFlagFarShadowStride4 = 1u << 1u;
inline constexpr uint32_t kCloudNeuralFlagEarlyOutT015 = 1u << 2u;
inline constexpr uint64_t kVolumetricCloudViewABI = 0x56434c440000000eull;
inline constexpr uint64_t kVolumetricCloudFarShadowABI = 0x5643465300000004ull;
inline constexpr uint64_t kCloudNeuralEnvironmentLutABI = 0x56434e4500000001ull;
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
static_assert(offsetof(VolumetricCloudViewParams, hdrPreExposure) == 368);
static_assert(offsetof(VolumetricCloudViewParams, preExposedHdr) == 372);
static_assert(offsetof(VolumetricCloudViewParams, shadingMode) == 376);
static_assert(offsetof(VolumetricCloudViewParams, neuralWeightBuffer) == 380);
static_assert(offsetof(VolumetricCloudViewParams, neuralEnvLutTexture) == 384);
static_assert(offsetof(VolumetricCloudViewParams, neuralEvalFlags) == 388);
static_assert(offsetof(VolumetricCloudViewParams, neuralWeightOffsets0) == 400);
static_assert(offsetof(VolumetricCloudViewParams, neuralWeightOffsets1) == 416);
static_assert(offsetof(VolumetricCloudViewParams, neuralBiasOffsets0) == 432);
static_assert(offsetof(VolumetricCloudViewParams, neuralBiasOffsets1) == 448);
static_assert(offsetof(VolumetricCloudViewParams, neuralPhaseWeightsAlbedo) == 464);
static_assert(offsetof(VolumetricCloudViewParams, neuralPhaseGAndCap) == 480);
static_assert(offsetof(VolumetricCloudViewParams, neuralShadingScales) == 496);
static_assert(sizeof(VolumetricCloudViewParams) == 512);
static_assert(offsetof(CloudNeuralEnvironmentLutParams, outputLut) == 12);
static_assert(sizeof(CloudNeuralEnvironmentLutParams) == 16);
static_assert(offsetof(VolumetricCloudFarShadowParams, farShadowGridMinKm) == 64);
static_assert(offsetof(VolumetricCloudFarShadowParams, atmosphereParameters) == 96);
static_assert(offsetof(VolumetricCloudFarShadowParams, phaseCount) == 112);
static_assert(sizeof(VolumetricCloudFarShadowParams) == 116);
#else
public static const uint kCloudStaticBaseStrata = 4u;
public static const uint kCloudFarShadowWidth = 128u, kCloudFarShadowHeight = 32u;
public static const float kCloudSplitDistanceMeters = 500.0f;
public static const uint kVoxelCloudTraceFixed = 0u, kVoxelCloudTraceSkipEmpty = 1u, kVoxelCloudTraceAdaptive = 2u;
public static const uint kCloudShadingAnalytical = 0u, kCloudShadingNeural = 1u;
public static const uint kCloudNeuralEnvLutWidth = 9u;
public static const uint kCloudNeuralFlagMultiScatterStride2 = 1u << 0u;
public static const uint kCloudNeuralFlagFarShadowStride4 = 1u << 1u;
public static const uint kCloudNeuralFlagEarlyOutT015 = 1u << 2u;
#endif
#undef CLOUD_VIEW_PUBLIC
} // namespace metallic::render (C++) / Metallic (Slang)
