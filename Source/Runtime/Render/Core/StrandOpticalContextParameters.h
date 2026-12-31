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
using StrandOptFloatROBuf = GPUBufferSpan;
using StrandOptLutRWTex3D = GPUResourceHandle<ResourceViewKind::StorageImage>;
using StrandOptSampled2D = GPUResourceHandle<ResourceViewKind::SampledImage>;
#else
namespace Metallic {
#define STRAND_OPT_FLOAT4(name) float4 name
typealias StrandOptUInt = uint;
typealias StrandOptHotROBuf = BufferSpan<StrandSegmentHot>;
typealias StrandOptFrameROBuf = BufferSpan<StrandFrame>;
typealias StrandOptDensityRWBuf = RWBufferSpan<uint>;
typealias StrandOptFloatROBuf = BufferSpan<float>;
typealias StrandOptLutRWTex3D = ResourceHandle<RWTexture3D<float4>>;
typealias StrandOptSampled2D = ResourceHandle<Texture2D<float4>>;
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
    StrandOptLutRWTex3D outOpticalContextLut;   // 48^3 RGBA16F (tauUp, tauDown, tauAvg, macroSkyVis)
    StrandOptUInt segmentCount;
    StrandOptUInt colliderCount;
    STRAND_OPT_FLOAT4(boundsMinScale);          // xyz: boundsMin, w: optical calibration multiplier
    STRAND_OPT_FLOAT4(invExtentCharD);          // xyz: 1 / (boundsMax - boundsMin), w: charDiameter D_groom
    STRAND_OPT_FLOAT4(voxelSizeAndInvVol);      // xyz: (dx, dy, dz), w: 1 / (dx * dy * dz)
    StrandOptSampled2D opaqueDomDepth;          // Optional 2x2 hardware opaque DOM depth atlas for generic visual-hull carving
    StrandOptUInt useOpaqueDomHull;             // 1 when carving solid body interior from multi-view opaqueDomDepth
    StrandOptLutRWTex3D outOpticalVolumeMask;   // Optional 48^3 RGBA16F (.r=smoothed localSigmaT [m^-1], .g=solidMask [0|1])
    StrandOptUInt hasVolumeMask;                // 1 when outOpticalVolumeMask is bound and written
    GroomSimColliderCapsule colliders[kGroomMaxColliders];
    StrandOptFloatROBuf skyProbeDepth;          // Optional 4-tile upper-hemisphere external-architecture depth probes
    StrandOptUInt skyProbeResolution;           // Per-tile resolution (e.g. 64) when active, 0 when open sky
    StrandDomView skyViews[4];                  // Orthographic external-sky probe views (+Y, back-left, back-right, front)
};

#ifdef __cplusplus
inline constexpr uint64_t kStrandOpticalContextABI = 0x5354524f50544334ull; // "STROPTC4"
static_assert(sizeof(StrandOpticalContextParams) == 640 &&
              offsetof(StrandOpticalContextParams, boundsMinScale) == 48 &&
              offsetof(StrandOpticalContextParams, opaqueDomDepth) == 96 &&
              offsetof(StrandOpticalContextParams, outOpticalVolumeMask) == 104 &&
              offsetof(StrandOpticalContextParams, colliders) == 112 &&
              offsetof(StrandOpticalContextParams, skyProbeDepth) == 368 &&
              offsetof(StrandOpticalContextParams, skyViews) == 384);
#endif

#undef STRAND_OPT_FLOAT4
}
