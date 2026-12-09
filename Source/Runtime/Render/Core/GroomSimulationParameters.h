#pragma once
#ifdef __cplusplus
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/StrandParameters.h"
#include <cstddef>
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
static const GroomSimUInt kGroomMaxColliders = 8u;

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

struct GroomSimGuideDisp
{
    // Split-pair 32B layout: [0..guidePointCount) stores (currDisp, prevDisp);
    // [guidePointCount..2*guidePointCount) stores (restCurr, restPrev), read only when clump > 0.
    GROOM_SIM_FLOAT4(currVal);
    GROOM_SIM_FLOAT4(prevVal);
};

struct GroomSimSegmentBinding
{
    // xyz: 3 bound guide curve indices
    // w: bit 0 = hasGuideBinding, bit 31 = hasScalpBinding, bits [30:1] = strandScalpBindingIndex
    GROOM_SIM_UINT4(guideIndices);
    GROOM_SIM_FLOAT4(guideWeightsClump); // xyz: normalized weights (sum = 1), w: clumpWeight [0, 1]
};

struct GroomSimScalpBinding
{
    GROOM_SIM_UINT4(triMeta);       // x: triangleIndex, y: vertexBase, z: indexBase, w: flags (bit 0 = bound)
    GROOM_SIM_FLOAT4(baryOffset);   // x: u, y: v, z: rootOffset, w: 0
    GROOM_SIM_FLOAT4(restPosition); // xyz: world-space rest root triangle point, w: 0
    GROOM_SIM_FLOAT4(restNormal);   // xyz: world-space rest triangle normal, w: 0
    GROOM_SIM_FLOAT4(restTangent);  // xyz: world-space rest triangle tangent, w: 0
};

struct GroomSimColliderCapsule
{
    // Tapered capsule/sphere: p0Radius = (ax, ay, az, rA > 0), p1Radius = (bx, by, bz, rB >= 0).
    // Ellipsoid:              p0Radius = (cx, cy, cz, -1.0),   p1Radius = (rx, ry, rz, 0.0).
    // Disabled:               p0Radius.w == 0.0 and p1Radius.w <= 0.0.
    GROOM_SIM_FLOAT4(p0Radius);
    GROOM_SIM_FLOAT4(p1Radius);
};

#ifdef __cplusplus
using GroomSimGuideCurvesBuf = GPUBufferSpan;
using GroomSimGuideRestBuf = GPUBufferSpan;
using GroomSimGuideStateRWBuf = GPUBufferSpan;
using GroomSimGuideStateROBuf = GPUBufferSpan;
using GroomSimGuideDispRWBuf = GPUBufferSpan;
using GroomSimGuideDispROBuf = GPUBufferSpan;
using GroomSimBindingsBuf = GPUBufferSpan;
using GroomSimScalpBindingsBuf = GPUBufferSpan;
using GroomSimUIntROBuf = GPUBufferSpan;
using GroomSimFloat4ROBuf = GPUBufferSpan;
using GroomSimFloat4RWBuf = GPUBufferSpan;
using GroomSimStrandHotROBuf = GPUBufferSpan;
using GroomSimStrandColdROBuf = GPUBufferSpan;
using GroomSimStrandHotRWBuf = GPUBufferSpan;
using GroomSimStrandColdRWBuf = GPUBufferSpan;
#else
typealias GroomSimGuideCurvesBuf = BufferSpan<GroomSimGuideCurve>;
typealias GroomSimGuideRestBuf = BufferSpan<GroomSimGuidePoint>;
typealias GroomSimGuideStateRWBuf = RWBufferSpan<GroomSimGuideState>;
typealias GroomSimGuideStateROBuf = BufferSpan<GroomSimGuideState>;
typealias GroomSimGuideDispRWBuf = RWBufferSpan<GroomSimGuideDisp>;
typealias GroomSimGuideDispROBuf = BufferSpan<GroomSimGuideDisp>;
typealias GroomSimBindingsBuf = BufferSpan<GroomSimSegmentBinding>;
typealias GroomSimScalpBindingsBuf = BufferSpan<GroomSimScalpBinding>;
typealias GroomSimUIntROBuf = BufferSpan<uint>;
typealias GroomSimFloat4ROBuf = BufferSpan<float4>;
typealias GroomSimFloat4RWBuf = RWBufferSpan<float4>;
typealias GroomSimStrandHotROBuf = BufferSpan<StrandSegmentHot>;
typealias GroomSimStrandColdROBuf = BufferSpan<StrandSegmentCold>;
typealias GroomSimStrandHotRWBuf = RWBufferSpan<StrandSegmentHot>;
typealias GroomSimStrandColdRWBuf = RWBufferSpan<StrandSegmentCold>;
#endif

#ifdef __cplusplus
struct alignas(16) GroomDeformScalpParams
#else
struct GroomDeformScalpParams
#endif
{
    GroomSimFloat4ROBuf restVertices; // [0..V-1]: world-space rest scalp vertex positions
    GroomSimFloat4RWBuf outVertices;  // [0..V-1]: curr deformed positions, [V..2V-1]: prev deformed positions
    GroomSimUInt vertexCount;
    GroomSimUInt deformEnabled;
    GroomSimUInt resetState;
    GroomSimUInt pad0;
    GroomSimUInt pad1;
    GroomSimUInt pad2;
    GROOM_SIM_FLOAT4(pivotYaw);        // xyz: head pivot world position, w: static yaw (rad)
    GROOM_SIM_FLOAT4(pitchRollBulgeT); // x: static pitch (rad), y: static roll (rad), z: radial bulge (m), w: simTime (s)
    GROOM_SIM_FLOAT4(motionAmpSpeed);  // x: yawAmp (rad), y: pitchAmp (rad), z: rollAmp (rad), w: angular speed (rad/s)
};

#ifdef __cplusplus
struct alignas(16) GroomSimulateGuidesParams
#else
struct GroomSimulateGuidesParams
#endif
{
    GroomSimGuideCurvesBuf guideCurves;
    GroomSimGuideRestBuf guideRestPoints;
    GroomSimGuideStateRWBuf guideState;
    GroomSimScalpBindingsBuf guideScalpBindings;
    GroomSimUIntROBuf scalpIndices;
    GroomSimFloat4ROBuf scalpVertices; // [0..V-1]: curr deformed scalp vertices
    GroomSimUInt guideCount;
    GroomSimUInt substeps;
    GroomSimUInt constraintIters;
    GroomSimUInt resetState;
    GroomSimUInt colliderCount;
    GroomSimUInt hasScalpDeform;
    GroomSimUInt scalpVertexCount;
    GroomSimUInt pad0;
    GroomSimUInt pad1;
    GroomSimUInt pad2;
    GROOM_SIM_FLOAT4(gravityDt);  // xyz: gravity m/s^2, w: frame deltaTime (s)
    GROOM_SIM_FLOAT4(windParams); // xyz: wind acceleration m/s^2, w: turbulence amplitude [0..2]
    GROOM_SIM_FLOAT4(simParams0); // x: damping (1/s), y: stretchCompliance, z: bendCompliance, w: rootStiffness
    GROOM_SIM_FLOAT4(simParams1); // x: simTime (s), y: collisionMargin (m), z: friction [0..1], w: maxSpeed (m/s)
    GroomSimColliderCapsule colliders[kGroomMaxColliders];
};

#ifdef __cplusplus
struct alignas(16) GroomPrepareGuideDispParams
#else
struct GroomPrepareGuideDispParams
#endif
{
    GroomSimGuideCurvesBuf guideCurves;
    GroomSimGuideRestBuf guideRestPoints;
    GroomSimGuideStateROBuf guideState;
    GroomSimScalpBindingsBuf guideScalpBindings;
    GroomSimUIntROBuf scalpIndices;
    GroomSimFloat4ROBuf scalpVertices; // [0..V-1]: curr deformed, [V..2V-1]: prev deformed
    GroomSimGuideDispRWBuf outGuideDisp;
    GroomSimUInt guideCount;
    GroomSimUInt hasScalpDeform;
    GroomSimUInt scalpVertexCount;
    GroomSimUInt guidePointCount;
    GroomSimUInt pad1;
    GroomSimUInt pad2;
    GroomSimUInt pad3;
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
    GroomSimGuideDispROBuf guideDisp;
    GroomSimBindingsBuf segmentBindings;
    GroomSimStrandHotRWBuf outHot;
    GroomSimStrandColdRWBuf outCold;
    GroomSimScalpBindingsBuf strandScalpBindings;
    GroomSimUIntROBuf scalpIndices;
    GroomSimFloat4ROBuf scalpVertices; // [0..V-1]: curr deformed, [V..2V-1]: prev deformed
    GroomSimUInt segmentCount;
    GroomSimUInt guideCount;
    GroomSimUInt hasScalpDeform;
    GroomSimUInt scalpVertexCount;
    GroomSimUInt colliderCount;
    GroomSimUInt guidePointCount;
    GROOM_SIM_FLOAT4(interpParams); // x: clumpScale [0..1], y: motionScale [0..2], z: collisionMargin (m), w: reserved
    GroomSimColliderCapsule colliders[kGroomMaxColliders];
};

#ifdef __cplusplus
inline constexpr uint64_t kGroomDeformScalpABI = 0x47524f4f4d53434cull;        // "GROOMSCL"
inline constexpr uint64_t kGroomSimulateGuidesABI = 0x47524f4f4d53494full;     // "GROOMSIO" (v3 8-collider)
inline constexpr uint64_t kGroomPrepareGuideDispABI = 0x47524f4f4d474451ull;   // "GROOMGDQ" (v2 split 32B pair)
inline constexpr uint64_t kGroomInterpolateStrandsABI = 0x47524f4f4d494e58ull; // "GROOMINX" (v5 split 32B disp/rest)
static_assert(sizeof(GroomSimGuideCurve) == 16);
static_assert(sizeof(GroomSimGuidePoint) == 32);
static_assert(sizeof(GroomSimGuideState) == 48);
static_assert(sizeof(GroomSimGuideDisp) == 32);
static_assert(sizeof(GroomSimSegmentBinding) == 32);
static_assert(sizeof(GroomSimScalpBinding) == 80);
static_assert(sizeof(GroomSimColliderCapsule) == 32);
static_assert(sizeof(GroomDeformScalpParams) == 96 && offsetof(GroomDeformScalpParams, pivotYaw) == 48);
static_assert(sizeof(GroomSimulateGuidesParams) == 432 && offsetof(GroomSimulateGuidesParams, gravityDt) == 112);
static_assert(sizeof(GroomPrepareGuideDispParams) == 112);
static_assert(sizeof(GroomInterpolateStrandsParams) == 416 && offsetof(GroomInterpolateStrandsParams, interpParams) == 144);
#endif

#undef GROOM_SIM_FLOAT4
#undef GROOM_SIM_UINT4
}
