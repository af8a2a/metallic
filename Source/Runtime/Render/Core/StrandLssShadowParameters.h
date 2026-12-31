#pragma once
#ifdef __cplusplus
#include "Runtime/Render/Core/GroomRayTracingParameters.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/StrandParameters.h"
#include <cstddef>
#include <cstdint>
namespace metallic::render {
#define STRAND_LSS_FLOAT4(name) float name[4]{}
#define STRAND_LSS_UINT4(name) uint32_t name[4]{}
using StrandLssUInt = uint32_t;
using StrandLssUInt64 = uint64_t;
using StrandLssHotBuf = GPUBufferSpan;
using StrandLssFrameBuf = GPUBufferSpan;
using StrandLssRecordBuf = GPUBufferSpan;
using StrandLssCountsTex = GPUResourceHandle<ResourceViewKind::StorageImage>;
using StrandLssSampledDepth = GPUResourceHandle<ResourceViewKind::SampledImage>;
using StrandLssSampled3D = GPUResourceHandle<ResourceViewKind::SampledImage>;
using StrandLssSampledArray = GPUResourceHandle<ResourceViewKind::SampledImage>;
using StrandLssSampledMetaArray = GPUResourceHandle<ResourceViewKind::SampledImage>;
using StrandLssStorageArray = GPUResourceHandle<ResourceViewKind::StorageImage>;
using StrandLssStorageMetaArray = GPUResourceHandle<ResourceViewKind::StorageImage>;
using StrandLssSampler = GPUSamplerHandle;
#else
import ShaderCore;
using Metallic;
namespace Metallic {
#define STRAND_LSS_FLOAT4(name) float4 name
#define STRAND_LSS_UINT4(name) uint4 name
typealias StrandLssUInt = uint;
typealias StrandLssUInt64 = uint64_t;
typealias StrandLssHotBuf = BufferSpan<StrandSegmentHot>;
typealias StrandLssFrameBuf = BufferSpan<StrandFrame>;
typealias StrandLssRecordBuf = BufferSpan<StrandVisibilityRecord>;
typealias StrandLssCountsTex = ResourceHandle<RWTexture2D<uint4>>;
typealias StrandLssSampledDepth = ResourceHandle<Texture2D<float>>;
typealias StrandLssSampled3D = ResourceHandle<Texture3D<float4>>;
typealias StrandLssSampledArray = ResourceHandle<Texture2DArray<float4>>;
typealias StrandLssSampledMetaArray = ResourceHandle<Texture2DArray<uint2>>;
typealias StrandLssStorageArray = ResourceHandle<RWTexture2DArray<float4>>;
typealias StrandLssStorageMetaArray = ResourceHandle<RWTexture2DArray<uint2>>;
typealias StrandLssSampler = SamplerHandle;
#endif

static const StrandLssUInt kStrandLssFilterOff = 0u;
static const StrandLssUInt kStrandLssFilterSpatial = 1u;
static const StrandLssUInt kStrandLssFilterTemporal = 2u;
static const StrandLssUInt kStrandLssFilterSpatiotemporal = 3u;

static const StrandLssUInt kStrandLssDynFlagHistoryReset = 1u << 0u;
static const StrandLssUInt kStrandLssDynFlagCameraMoved = 1u << 1u;
static const StrandLssUInt kStrandLssDynFlagHasOpaqueDepth = 1u << 2u;
static const StrandLssUInt kStrandLssDynFlagHasVolumeMask = 1u << 3u;
static const StrandLssUInt kStrandLssDynFlagEnableRimNeural = 1u << 4u;
static const StrandLssUInt kStrandLssDynFlagUseLssHardware = 1u << 5u;
static const StrandLssUInt kStrandLssDynFlagHasSecondary = 1u << 6u;
static const StrandLssUInt kStrandLssDynFlagHasSeparateSun = 1u << 7u;
static const StrandLssUInt kStrandLssDynFlagOpaqueDepthLinear = 1u << 8u;

// Matches kMeshletStreamTLASMaskGroom = (1u << 4) in MeshletStreamBLAS.h
static const StrandLssUInt kStrandLssTlasMaskGroom = 0x10u;
static const StrandLssUInt kStrandLssTlasMaskOpaque = 0xEFu;

#ifdef __cplusplus
struct alignas(16) StrandLssShadowParams
#else
struct StrandLssShadowParams
#endif
{
    StrandLssHotBuf segmentsHot;               // [  0.. 11]
    StrandLssFrameBuf frame;                   // [ 12.. 23]
    StrandLssRecordBuf records;                // [ 24.. 35]
    StrandLssCountsTex counts;                 // [ 36.. 39]
    StrandLssUInt64 sceneTlas;                 // [ 40.. 47]
    StrandLssSampledDepth opaqueDepth;         // [ 48.. 51]
    StrandLssSampled3D opticalVolumeMask;      // [ 52.. 55]
    StrandLssSampler linearSampler;            // [ 56.. 59]
    StrandLssSampledArray lssKeyIn;            // [ 60.. 63]
    StrandLssSampledArray lssAuxIn;            // [ 64.. 67]
    StrandLssSampledArray lssHistKeyPrev;      // [ 68.. 71]
    StrandLssSampledArray lssHistAuxPrev;      // [ 72.. 75]
    StrandLssSampledMetaArray lssHistMetaPrev; // [ 76.. 79]
    StrandLssStorageArray outLssKey;           // [ 80.. 83]
    StrandLssStorageArray outLssAux;           // [ 84.. 87]
    StrandLssStorageArray outLssHistKeyCurr;   // [ 88.. 91]
    StrandLssStorageArray outLssHistAuxCurr;   // [ 92.. 95]
    StrandLssStorageMetaArray outLssHistMetaCurr; // [ 96.. 99]
    StrandLssUInt pad0;                        // [100..103]
    StrandLssUInt pad1;                        // [104..107]
    StrandLssUInt pad2;                        // [108..111]
    STRAND_LSS_FLOAT4(keyDirIntensity);        // [112..127] xyz=wiKey, w=hasKey (0|1)
    STRAND_LSS_FLOAT4(rimDirIntensity);        // [128..143] xyz=wiRim, w=hasRim (0|1)
    STRAND_LSS_FLOAT4(sunDirIntensity);        // [144..159] xyz=wiSun, w=hasSeparateSun (0|1)
    STRAND_LSS_FLOAT4(sunAngleParams);         // [160..175] x=keyRad, y=rimRad, z=extraSunRad, w=windMotion
    STRAND_LSS_FLOAT4(filterParams);           // [176..191] x=camMotion[0..1], y=densityScale, z=maxHits(8), w=hairOnOpaqueStrength
    STRAND_LSS_UINT4(flags);                   // [192..207] x=frameIdx, y=filterMode, z=dynFlags, w=(maxHistLen&0xFF)|((auxLayers&3)<<8)
};

#ifdef __cplusplus
inline constexpr uint64_t kStrandLssShadowABI = 0x5354524c53533031ull; // "STRLSS01"
static_assert(sizeof(StrandLssShadowParams) == 208 &&
    offsetof(StrandLssShadowParams, segmentsHot) == 0 &&
    offsetof(StrandLssShadowParams, frame) == 12 &&
    offsetof(StrandLssShadowParams, records) == 24 &&
    offsetof(StrandLssShadowParams, counts) == 36 &&
    offsetof(StrandLssShadowParams, sceneTlas) == 40 &&
    offsetof(StrandLssShadowParams, opaqueDepth) == 48 &&
    offsetof(StrandLssShadowParams, outLssHistMetaCurr) == 96 &&
    offsetof(StrandLssShadowParams, keyDirIntensity) == 112 &&
    offsetof(StrandLssShadowParams, flags) == 192);
#endif
#undef STRAND_LSS_FLOAT4
#undef STRAND_LSS_UINT4
} // namespace metallic::render (C++) / Metallic (Slang)
