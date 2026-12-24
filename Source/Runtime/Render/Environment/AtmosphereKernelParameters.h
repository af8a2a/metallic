#pragma once

// CPU/Slang ABI. All transport coefficients and radiance spectra use samples
// at 680, 550 and 440 nm; conversion to the working color space occurs once.
#ifdef __cplusplus
#include "Runtime/Render/Core/ResourceRegistry.h"
#include <array>
#include <cstddef>
namespace metallic::render {
using AtmosphereFloat4 = std::array<float, 4>;
using AtmosphereUInt4 = std::array<uint32_t, 4>;
using AtmosphereUInt = uint32_t;
using AtmosphereBuffer = GPUBufferSpan;
using AtmosphereSampledImage = ShaderSampledImage;
using AtmosphereStorageImage = ShaderStorageImage;
using AtmosphereStorageImage3D = ShaderStorageImage;
#define ATMOSPHERE_PUBLIC
#else
import ShaderCore;
using Metallic;
namespace Metallic {
typealias AtmosphereFloat4 = float4;
typealias AtmosphereUInt4 = uint4;
typealias AtmosphereUInt = uint;
typealias AtmosphereBuffer = RWBufferSpan<float4>;
typealias AtmosphereSampledImage = ResourceHandle<Texture2D<float4>>;
typealias AtmosphereStorageImage = ResourceHandle<RWTexture2D<float4>>;
typealias AtmosphereStorageImage3D = ResourceHandle<RWTexture3D<float4>>;
#define ATMOSPHERE_PUBLIC public
#endif

#ifdef __cplusplus
struct alignas(16) GPUAtmosphereParameters {
#else
public struct GPUAtmosphereParameters {
#endif
    ATMOSPHERE_PUBLIC AtmosphereFloat4 observerPlanetBottom; // Observer relative to centre, km; bottom radius.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 observerWorldTop;     // World origin metres; top radius.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 rayleighScaleHeight;
    ATMOSPHERE_PUBLIC AtmosphereFloat4 mieScatteringScaleHeight;
    ATMOSPHERE_PUBLIC AtmosphereFloat4 mieExtinctionAnisotropy;
    ATMOSPHERE_PUBLIC AtmosphereFloat4 ozoneCenter;
    ATMOSPHERE_PUBLIC AtmosphereFloat4 groundOzoneWidth;
    ATMOSPHERE_PUBLIC AtmosphereFloat4 sunDirectionRadius;   // Direction toward source; angular radius.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 sunIrradianceEnabled; // TOA W/m^2/nm; enabled.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 moonDirectionRadius;
    ATMOSPHERE_PUBLIC AtmosphereFloat4 moonIrradianceEnabled;
    ATMOSPHERE_PUBLIC AtmosphereFloat4 settings;             // Aerial range km, physical enabled, start depth km, cloud lighting image index (asuint).
    ATMOSPHERE_PUBLIC AtmosphereFloat4 cloudLayer;           // Base/top km; coverage; density multiplier.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 cloudOptics;          // Grey extinction/km; albedo; material PhaseG; enabled.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 cloudAdvection;       // X/Z wind offset km; Y horizontal pattern period km; W noise seed bits.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 cloudShadowCentre;    // Snapped Sun anchor, planet km; map half extent km.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 cloudShadowBudget;    // Sun/Moon samples; active mask; dominant slot.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 weatherComposition;   // Aerosol, humidity, precipitation, wrapped elapsed.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 moonToSun;            // ENU incident direction at Moon; automatic phase.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 moonPhase;            // Phase angle; illuminated fraction; Lambert flux.
    ATMOSPHERE_PUBLIC AtmosphereUInt4 cloudShapeResources;   // Pattern 2D, profile 2D, noise 3D, linear wrap sampler.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 cloudShadowMoonAnchor; // Snapped Moon anchor, planet km; shadow atlas index (asuint).
    ATMOSPHERE_PUBLIC AtmosphereFloat4 cloudShapeTransform;   // X/Z translation km; vertical noise scale km; reserved.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 cloudShadowNearExtensionKm; // Sun/Moon extension beyond the original light-side plane.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 cloudDetailSampling; // Separate: period km, erosion, wind UV. Original: 0, warp attenuation, frequency offset from 1, 0.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 voxelCloudMinKm;       // World-space minimum km; W selects the voxel density field.
    ATMOSPHERE_PUBLIC AtmosphereFloat4 voxelCloudMaxKm;       // World-space maximum km; W carries neural cloud shading flags (asuint; 0=Analytical).
    ATMOSPHERE_PUBLIC AtmosphereUInt4 voxelCloudResources;   // Density texture 3D, linear clamp sampler, conservative traversal grid, reserved.
};

#ifdef __cplusplus
struct alignas(16) AtmospherePrecomputeParams {
#else
public struct AtmospherePrecomputeParams {
#endif
    ATMOSPHERE_PUBLIC AtmosphereBuffer parameters;
    ATMOSPHERE_PUBLIC AtmosphereSampledImage transmittance;
    ATMOSPHERE_PUBLIC AtmosphereSampledImage multiScattering;
    ATMOSPHERE_PUBLIC AtmosphereSampledImage skyView;
    ATMOSPHERE_PUBLIC AtmosphereSampledImage sourceMip;
    ATMOSPHERE_PUBLIC AtmosphereStorageImage output;
    ATMOSPHERE_PUBLIC AtmosphereBuffer aerial;
    ATMOSPHERE_PUBLIC AtmosphereUInt worldShadowFaces; // Directional VSM face table for shadowed view kernels.
    ATMOSPHERE_PUBLIC AtmosphereUInt4 dimensions; // x,y,z; mode (capture=0,mip=1).
    ATMOSPHERE_PUBLIC AtmosphereStorageImage3D aerialVolume; // Optional 32x32x64 RGBA16F volume (radiance + transmittance).
    ATMOSPHERE_PUBLIC AtmosphereSampledImage cloudNeuralEnvLut; // Optional 9x1 RGBA32F spectral EVNCS environment LUT.
    ATMOSPHERE_PUBLIC AtmosphereUInt cloudNeuralBindings; // Optional GPUCloudNeuralBindings ByteAddressBuffer handle.
    ATMOSPHERE_PUBLIC AtmosphereUInt aerialVolumePadding2;
};

#ifdef __cplusplus
struct alignas(16) AerialPerspectiveCacheParams {
#else
public struct AerialPerspectiveCacheParams {
#endif
    ATMOSPHERE_PUBLIC AtmosphereUInt state;
    ATMOSPHERE_PUBLIC AtmosphereUInt worldShadowFaces;
    ATMOSPHERE_PUBLIC AtmosphereUInt hasHistory;
    ATMOSPHERE_PUBLIC AtmosphereUInt padding;
    ATMOSPHERE_PUBLIC AtmosphereUInt4 groupsAndLightMask;
    ATMOSPHERE_PUBLIC AtmosphereUInt4 environmentAndOutput; // Two 64-bit allocation identities.
};

#ifdef __cplusplus
struct alignas(16) SkyViewDispatchParams {
#else
public struct SkyViewDispatchParams {
#endif
    ATMOSPHERE_PUBLIC AtmosphereUInt materialBins;
    ATMOSPHERE_PUBLIC AtmosphereUInt indirect;
    ATMOSPHERE_PUBLIC AtmosphereUInt padding0;
    ATMOSPHERE_PUBLIC AtmosphereUInt padding1;
    ATMOSPHERE_PUBLIC AtmosphereUInt4 groups; // x, y, z; w unused.
};

// View kernels use dimensions.w bits 0 and 1 for Sun/Moon VSM visibility.
#ifdef __cplusplus
inline constexpr uint32_t kAtmosphereSeparateViewClouds = 4u;
#else
public static const uint kAtmosphereSeparateViewClouds = 4u;
#endif

#ifdef __cplusplus
inline constexpr uint64_t kAtmospherePrecomputeABI = 0x41544d4f53500005ull;
inline constexpr uint64_t kAerialPerspectiveCacheABI = 0x41544d4f53500002ull;
inline constexpr uint64_t kSkyViewDispatchABI = 0x41544d4f53500003ull;
inline constexpr uint32_t kAerialPerspectiveCacheStateBytes = 48;
static_assert(sizeof(GPUAtmosphereParameters) == 448 && alignof(GPUAtmosphereParameters) == 16);
static_assert(offsetof(GPUAtmosphereParameters, cloudLayer) == 192 && offsetof(GPUAtmosphereParameters, moonPhase) == 304);
static_assert(offsetof(GPUAtmosphereParameters, cloudShapeResources) == 320);
static_assert(offsetof(GPUAtmosphereParameters, cloudShapeTransform) == 352);
static_assert(offsetof(GPUAtmosphereParameters, cloudShadowNearExtensionKm) == 368);
static_assert(offsetof(GPUAtmosphereParameters, cloudDetailSampling) == 384);
static_assert(offsetof(GPUAtmosphereParameters, voxelCloudMinKm) == 400);
static_assert(offsetof(GPUAtmosphereParameters, voxelCloudResources) == 432);
static_assert(sizeof(AtmospherePrecomputeParams) == 80 && offsetof(AtmospherePrecomputeParams, dimensions) == 48 &&
    offsetof(AtmospherePrecomputeParams, aerialVolume) == 64 &&
    offsetof(AtmospherePrecomputeParams, cloudNeuralEnvLut) == 68 &&
    offsetof(AtmospherePrecomputeParams, cloudNeuralBindings) == 72);
static_assert(sizeof(AerialPerspectiveCacheParams) == 48 && offsetof(AerialPerspectiveCacheParams, environmentAndOutput) == 32);
static_assert(sizeof(SkyViewDispatchParams) == 32 && offsetof(SkyViewDispatchParams, groups) == 16);
#endif
#undef ATMOSPHERE_PUBLIC
} // namespace metallic::render (C++) / Metallic (Slang)
