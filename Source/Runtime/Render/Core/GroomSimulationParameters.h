#pragma once
#ifdef __cplusplus
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/StrandParameters.h"
namespace metallic::render {
#define GROOM_SIM_FLOAT4(name)                                                                                         \
    float name[4]                                                                                                      \
    {                                                                                                                  \
    }
#define GROOM_SIM_UINT4(name)                                                                                          \
    uint32_t name[4]                                                                                                   \
    {                                                                                                                  \
    }
using GroomSimUInt = uint32_t;
#else
namespace Metallic {
#define GROOM_SIM_FLOAT4(name) float4 name
#define GROOM_SIM_UINT4(name) uint4 name
typealias GroomSimUInt = uint;
#endif

static const GroomSimUInt kGroomMaxGuidePoints = 64u;
static const GroomSimUInt kGroomMaxColliders = 4u;

struct GroomSimGuideCurve
{
    GroomSimUInt pointOffset;
    GroomSimUInt pointCount;
    GroomSimUInt instanceIndex;
    GroomSimUInt flags;
};

struct GroomSimGuidePoint
{
    GROOM_SIM_FLOAT4(restPosInvMass); // xyz: world-space rest position, w: invMass (0 = pinned root)
    GROOM_SIM_FLOAT4(restMeta);       // x: rest segment len L1, y: rest 2-ring bend len L2, z: radius, w: normalized u
};

struct GroomSimGuideState
{
    GROOM_SIM_FLOAT4(currPos);  // xyz: current simulated world position, w: valid flag
    GROOM_SIM_FLOAT4(prevPos);  // xyz: previous-frame simulated world position, w: unused
    GROOM_SIM_FLOAT4(velocity); // xyz: current world velocity, w: unused
};

struct GroomSimSegmentBinding
{
    GROOM_SIM_UINT4(guideIndices);       // xyz: 3 bound guide curve indices, w: flags (bit 0 = hasGuideBinding)
    GROOM_SIM_FLOAT4(guideWeightsClump); // xyz: normalized weights (sum = 1), w: clumpWeight [0, 1]
};

struct GroomSimColliderCapsule
{
    GROOM_SIM_FLOAT4(p0Radius); // xyz: capsule endpoint A (or sphere center), w: radius A (<= 0 disables collider)
    GROOM_SIM_FLOAT4(p1Radius); // xyz: capsule endpoint B (same as A for sphere), w: radius B
};

#ifdef __cplusplus
using GroomSimGuideCurvesBuf = GPUBufferSpan;
using GroomSimGuideRestBuf = GPUBufferSpan;
using GroomSimGuideStateRWBuf = GPUBufferSpan;
using GroomSimGuideStateROBuf = GPUBufferSpan;
using GroomSimBindingsBuf = GPUBufferSpan;
using GroomSimStrandHotROBuf = GPUBufferSpan;
using GroomSimStrandColdROBuf = GPUBufferSpan;
using GroomSimStrandHotRWBuf = GPUBufferSpan;
using GroomSimStrandColdRWBuf = GPUBufferSpan;
#else
typealias GroomSimGuideCurvesBuf = BufferSpan<GroomSimGuideCurve>;
typealias GroomSimGuideRestBuf = BufferSpan<GroomSimGuidePoint>;
typealias GroomSimGuideStateRWBuf = RWBufferSpan<GroomSimGuideState>;
typealias GroomSimGuideStateROBuf = BufferSpan<GroomSimGuideState>;
typealias GroomSimBindingsBuf = BufferSpan<GroomSimSegmentBinding>;
typealias GroomSimStrandHotROBuf = BufferSpan<StrandSegmentHot>;
typealias GroomSimStrandColdROBuf = BufferSpan<StrandSegmentCold>;
typealias GroomSimStrandHotRWBuf = RWBufferSpan<StrandSegmentHot>;
typealias GroomSimStrandColdRWBuf = RWBufferSpan<StrandSegmentCold>;
#endif

#ifdef __cplusplus
struct alignas(16) GroomSimulateGuidesParams
#else
struct GroomSimulateGuidesParams
#endif
{
    GroomSimGuideCurvesBuf guideCurves;
    GroomSimGuideRestBuf guideRestPoints;
    GroomSimGuideStateRWBuf guideState;
    GroomSimUInt guideCount;
    GroomSimUInt substeps;
    GroomSimUInt constraintIters;
    GroomSimUInt resetState;
    GroomSimUInt colliderCount;
    GroomSimUInt pad0;
    GroomSimUInt pad1;
    GROOM_SIM_FLOAT4(gravityDt);      // xyz: gravity m/s^2, w: frame deltaTime (s)
    GROOM_SIM_FLOAT4(windParams);     // xyz: wind acceleration m/s^2, w: turbulence amplitude [0..2]
    GROOM_SIM_FLOAT4(simParams0);     // x: damping (1/s), y: stretchCompliance, z: bendCompliance, w: rootStiffness
    GROOM_SIM_FLOAT4(simParams1);     // x: simTime (s), y: collisionMargin (m), z: friction [0..1], w: maxSpeed (m/s)
    GroomSimColliderCapsule colliders[kGroomMaxColliders];
};

#ifdef __cplusplus
struct alignas(16) GroomInterpolateStrandsParams
#else
struct GroomInterpolateStrandsParams
#endif
{
    GroomSimStrandHotROBuf restHot;
    GroomSimStrandColdROBuf restCold;
    GroomSimGuideCurvesBuf guideCurves;
    GroomSimGuideRestBuf guideRestPoints;
    GroomSimGuideStateROBuf guideState;
    GroomSimBindingsBuf segmentBindings;
    GroomSimStrandHotRWBuf outHot;
    GroomSimStrandColdRWBuf outCold;
    GroomSimUInt segmentCount;
    GroomSimUInt guideCount;
    GroomSimUInt pad0;
    GroomSimUInt pad1;
    GROOM_SIM_FLOAT4(interpParams); // x: clumpScale [0..1], y: motionScale [0..2], z: reserved, w: reserved
};

#ifdef __cplusplus
inline constexpr uint64_t kGroomSimulateGuidesABI = 0x47524f4f4d53494dull;     // "GROOMSIM"
inline constexpr uint64_t kGroomInterpolateStrandsABI = 0x47524f4f4d494e54ull; // "GROOMINT"
static_assert(sizeof(GroomSimGuideCurve) == 16);
static_assert(sizeof(GroomSimGuidePoint) == 32);
static_assert(sizeof(GroomSimGuideState) == 48);
static_assert(sizeof(GroomSimSegmentBinding) == 32);
static_assert(sizeof(GroomSimColliderCapsule) == 32);
static_assert(sizeof(GroomSimulateGuidesParams) == 256 && offsetof(GroomSimulateGuidesParams, gravityDt) == 64);
static_assert(sizeof(GroomInterpolateStrandsParams) == 128 && offsetof(GroomInterpolateStrandsParams, interpParams) == 112);
#endif

#undef GROOM_SIM_FLOAT4
#undef GROOM_SIM_UINT4
}
