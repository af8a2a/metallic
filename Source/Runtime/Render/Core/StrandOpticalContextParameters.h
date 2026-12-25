#pragma once
#ifdef __cplusplus
#include "Runtime/Render/Core/GroomSimulationParameters.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/StrandParameters.h"
#include <cstddef>
namespace metallic::render {
#define STRAND_OPT_FLOAT4(name) \
    float name[4]               \
    {                           \
    }
using StrandOptUInt = uint32_t;
using StrandOptHotROBuf = GPUBufferSpan;
using StrandOptFrameROBuf = GPUBufferSpan;
using StrandOptDensityRWBuf = GPUBufferSpan;
using StrandOptLutRWTex3D = GPUResourceHandle<ResourceViewKind::StorageImage>;
#else
namespace Metallic {
#define STRAND_OPT_FLOAT4(name) float4 name
typealias StrandOptUInt = uint;
typealias StrandOptHotROBuf = BufferSpan<StrandSegmentHot>;
typealias StrandOptFrameROBuf = BufferSpan<StrandFrame>;
typealias StrandOptDensityRWBuf = RWBufferSpan<uint>;
typealias StrandOptLutRWTex3D = ResourceHandle<RWTexture3D<float4>>;
#endif

static const StrandOptUInt kStrandOpticalContextDim = 48u;
static const StrandOptUInt kStrandOpticalContextVoxels =
    kStrandOpticalContextDim * kStrandOpticalContextDim * kStrandOpticalContextDim;
static const float kStrandOpticalContextDensityFixedScale = 1024.0f;

#ifdef __cplusplus
struct alignas(16) StrandOpticalContextParams
#else
struct StrandOpticalContextParams
#endif
{
    StrandOptHotROBuf segmentsHot;
    StrandOptFrameROBuf frame;
    StrandOptDensityRWBuf densityGrid;          // 48^3 fixed-point (1/1024 m^-1) atomic extinction grid
    StrandOptLutRWTex3D outOpticalContextLut;   // 48^3 RGBA16F (tauUp, tauDown, tauAvg, localSigmaT)
    StrandOptUInt segmentCount;
    StrandOptUInt colliderCount;
    STRAND_OPT_FLOAT4(boundsMinScale);          // xyz: boundsMin, w: optical calibration multiplier
    STRAND_OPT_FLOAT4(invExtentCharD);          // xyz: 1 / (boundsMax - boundsMin), w: charDiameter D_groom
    STRAND_OPT_FLOAT4(voxelSizeAndInvVol);      // xyz: (dx, dy, dz), w: 1 / (dx * dy * dz)
    GroomSimColliderCapsule colliders[kGroomMaxColliders];
};

#ifdef __cplusplus
inline constexpr uint64_t kStrandOpticalContextABI = 0x5354524f50544331ull; // "STROPTC1"
static_assert(sizeof(StrandOpticalContextParams) == 352 &&
              offsetof(StrandOpticalContextParams, boundsMinScale) == 48 &&
              offsetof(StrandOpticalContextParams, colliders) == 96);
#endif

#undef STRAND_OPT_FLOAT4
}
