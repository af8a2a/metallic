#language slang 2026
module StrandOpticalContext;

import ShaderCore;
import Material;
using Metallic;
using Metallic.Material;
#include "../../../Source/Runtime/Render/Core/StrandParameters.h"
#include "../../../Source/Runtime/Render/Core/GroomSimulationParameters.h"
#include "../../../Source/Runtime/Render/Core/StrandOpticalContextParameters.h"
import ParameterRoot;

// GPU 48^3 Lebedev-14 3D Optical Context LUT Baker for Neural Hair Multiple Scattering.
// Matches neural_hair_ms_design.md §3.2 & §4.2 while supporting live XPBD-simulated strands
// and arbitrary anatomical head colliders fitted by GroomSubsystem.

static const float kOptPiOver4 = 0.7853981633974483f;
static const float kOptTauMax = 12.0f;
static const float kOptMinTrans = 6.14421235332821e-6f; // exp(-12.0)
static const uint kOptColliderSolidBit = 0x80000000u;
static const uint kOptDensityMask = 0x7FFFFFFFu;

float3 optStrandPosition(float3 p, float u, float phase, float amplitude)
{
    return p + float3(sin(phase) * amplitude * u, 0.0f, 0.0f);
}

void optAtomicAdd(RWBufferSpan<uint> span, uint index, uint value)
{
    if (value == 0u || !span.contains(index)) {
        return;
    }
    uint prev;
    resolveUniform(span.resource).InterlockedAdd(span.byteOffset + index * 4u, value, prev);
}

// Analytical SDF matching GroomSimulation.slang collider convention:
//   - Ellipsoid:       p0Radius = (cx, cy, cz, -1.0), p1Radius = (rx, ry, rz, 0.0)
//   - Tapered capsule: p0Radius = (ax, ay, az, rA > 0), p1Radius = (bx, by, bz, rB >= 0)
float evalSingleColliderSdf(float3 p, GroomSimColliderCapsule col)
{
    if (col.p0Radius.w < -0.5f) {
        float3 r = max(col.p1Radius.xyz, float3(1e-4f));
        float3 q = (p - col.p0Radius.xyz) / r;
        float k0 = length(q);
        if (k0 < 1e-6f) {
            return -min(r.x, min(r.y, r.z));
        }
        float k1 = length(q / r);
        return k0 * (k0 - 1.0f) / max(k1, 1e-6f);
    }
    if (col.p0Radius.w <= 0.0f && col.p1Radius.w <= 0.0f) {
        return 1e6f;
    }
    float3 a = col.p0Radius.xyz;
    float3 b = col.p1Radius.xyz;
    float rA = max(col.p0Radius.w, 0.0f);
    float rB = max(col.p1Radius.w, 0.0f);
    float3 ab = b - a;
    float abLenSq = dot(ab, ab);
    float t = abLenSq > 1e-10f ? saturate(dot(p - a, ab) / abLenSq) : 0.0f;
    float3 closest = a + ab * t;
    float radius = lerp(rA, rB, t);
    return length(p - closest) - radius;
}

float evalHeadCollidersSdf(StrandOpticalContextParams p, float3 worldPos)
{
    uint count = min(p.colliderCount, kGroomMaxColliders);
    float d = 1e6f;
    for (uint i = 0u; i < count; ++i) {
        d = min(d, evalSingleColliderSdf(worldPos, p.colliders[i]));
    }
    return d;
}

float3 evalHeadCollidersGrad(StrandOpticalContextParams p, float3 worldPos, float eps)
{
    float gx = evalHeadCollidersSdf(p, worldPos + float3(eps, 0.0f, 0.0f)) -
               evalHeadCollidersSdf(p, worldPos - float3(eps, 0.0f, 0.0f));
    float gy = evalHeadCollidersSdf(p, worldPos + float3(0.0f, eps, 0.0f)) -
               evalHeadCollidersSdf(p, worldPos - float3(0.0f, eps, 0.0f));
    float gz = evalHeadCollidersSdf(p, worldPos + float3(0.0f, 0.0f, eps)) -
               evalHeadCollidersSdf(p, worldPos - float3(0.0f, 0.0f, eps));
    float3 g = float3(gx, gy, gz);
    float len2 = dot(g, g);
    return len2 > 1e-12f ? (g * rsqrt(len2)) : float3(0.0f, 1.0f, 0.0f);
}

float3 optProjectToDomView(float3 pWS, StrandDomView v)
{
    float3 rel = pWS - v.originSlab.xyz;
    float x = dot(rel, v.rightHalfX.xyz) / max(v.rightHalfX.w, 1e-6f);
    float y = dot(rel, v.upHalfY.xyz) / max(v.upHalfY.w, 1e-6f);
    float z = dot(rel, v.fwdHalfZ.xyz);
    return float3(x * 0.5f + 0.5f, y * 0.5f + 0.5f, z);
}

// Generic multi-view visual-hull solid body classifier using the hardware opaque DOM depth atlas.
// Any voxel strictly behind the opaque front surface in ALL active DOM views lies inside the solid
// body mesh (spheres, animal bodies, garment bases, multi-bust galleries) without manual colliders.
bool isInsideOpaqueDomVisualHull(StrandOpticalContextParams p, StrandFrame f, float3 worldPos, float marginWorld)
{
    uint views = min(f.domViewCount, kStrandMaxDomViews);
    if (p.useOpaqueDomHull == 0u || f.hasDom == 0u || views < 2u || f.domResolution == 0u) {
        return false;
    }
    int res = int(f.domResolution);
    Texture2D<float4> opaqueTex = resolveUniform(p.opaqueDomDepth);
    for (uint v = 0u; v < views; ++v) {
        StrandDomView dv = f.domViews[v];
        float3 dc = optProjectToDomView(worldPos, dv);
        if (dc.x <= 0.0f || dc.y <= 0.0f || dc.x >= 1.0f || dc.y >= 1.0f) {
            return false;
        }
        int2 tileOrigin = int2(int((v & 1u) * f.domResolution), int((v >> 1u) * f.domResolution));
        int2 cell = clamp(int2(floor(dc.xy * float(res))), int2(0), int2(res - 1));
        float rawDepth = opaqueTex.Load(int3(tileOrigin + cell, 0)).x;
        if (rawDepth >= 0.999999f) {
            return false;
        }
        float zSpan = max(dv.fwdHalfZ.w * kStrandOpaqueDomZSpanScale, kStrandOpaqueDomZSpanMin);
        float zOpaque = (rawDepth * 2.0f - 1.0f) * zSpan;
        if ((dc.z - zOpaque) <= marginWorld) {
            return false;
        }
    }
    return true;
}

// Evaluates external macro-scene sky visibility [0, 1] from 4 upper-hemisphere architectural
// depth probes (Zenith +Y, Upper Back-Left, Upper Back-Right, Upper Front). Only external
// ceilings/shelves/walls are rasterized into skyProbeDepth, so open studio scenes return 1.0
// with zero double-counting of head/body self-occlusion.
float evalExternalMacroSkyVisibility(StrandOpticalContextParams p, float3 worldPos)
{
    if (p.skyProbeResolution == 0u) {
        return 1.0f;
    }
    int res = int(p.skyProbeResolution);
    uint tilePixels = p.skyProbeResolution * p.skyProbeResolution;
    static const float kSkyWeights[4] = { 0.34f, 0.22f, 0.22f, 0.22f };
    static const int2 kPcfOffsets[5] = {
        int2(0, 0), int2(-3, -3), int2(3, -3), int2(-3, 3), int2(3, 3),
    };
    float visSum = 0.0f;
    for (uint v = 0u; v < 4u; ++v) {
        StrandDomView dv = p.skyViews[v];
        float3 dc = optProjectToDomView(worldPos, dv);
        float tileVis = 1.0f;
        if (dc.x > 0.0f && dc.y > 0.0f && dc.x < 1.0f && dc.y < 1.0f) {
            int2 baseCell = clamp(int2(floor(dc.xy * float(res))), int2(0), int2(res - 1));
            float zSpan = max(dv.fwdHalfZ.w * kStrandOpaqueDomZSpanScale, kStrandOpaqueDomZSpanMin);
            uint tileBase = v * tilePixels;
            float tapSum = 0.0f;
            [unroll] for (uint ti = 0u; ti < 5u; ++ti) {
                int2 c = clamp(baseCell + kPcfOffsets[ti], int2(0), int2(res - 1));
                float rawDepth = p.skyProbeDepth.load(tileBase + uint(c.y * res + c.x));
                float tapVis = 1.0f;
                if (rawDepth < 0.999999f) {
                    float zOpaque = (rawDepth * 2.0f - 1.0f) * zSpan;
                    tapVis = 1.0f - smoothstep(0.012f, 0.048f, dc.z - zOpaque);
                }
                tapSum += tapVis;
            }
            tileVis = tapSum * 0.20f;
        }
        visSum += kSkyWeights[v] * tileVis;
    }
    return saturate(visSum);
}

// Pass 0: Clear 48^3 fixed-point extinction grid and pre-bake solid body/head bit once per voxel.
[shader("compute")]
[numthreads(256, 1, 1)]
void strandOpticalContextClearMain(uint3 tid : SV_DispatchThreadID)
{
    StrandOpticalContextParams p = getParameters<StrandOpticalContextParams>();
    if (tid.x >= kStrandOpticalContextVoxels) {
        return;
    }
    uint initVal = 0u;
    if (p.colliderCount > 0u || p.useOpaqueDomHull != 0u) {
        uint dimU = kStrandOpticalContextDim;
        uint ix = tid.x % dimU;
        uint tmp = tid.x / dimU;
        uint iy = tmp % dimU;
        uint iz = tmp / dimU;
        float3 worldPos = p.boundsMinScale.xyz + (float3(float(ix), float(iy), float(iz)) + 0.5f) * p.voxelSizeAndInvVol.xyz;
        bool isSolid = false;
        if (p.colliderCount > 0u) {
            isSolid = evalHeadCollidersSdf(p, worldPos) < 0.0f;
        } else {
            StrandFrame f = p.frame.load(0);
            float minVox = min(p.voxelSizeAndInvVol.x, min(p.voxelSizeAndInvVol.y, p.voxelSizeAndInvVol.z));
            float marginWorld = max(0.55f * minVox, 0.008f);
            isSolid = isInsideOpaqueDomVisualHull(p, f, worldPos, marginWorld);
        }
        if (isSolid) {
            initVal = kOptColliderSolidBit;
        }
    }
    p.densityGrid.store(tid.x, initVal);
}

// Pass 1: Splat active strand segments into 48^3 extinction grid via mass-conserving nearest-voxel atomics.
[shader("compute")]
[numthreads(128, 1, 1)]
void strandOpticalContextSplatMain(uint3 tid : SV_DispatchThreadID)
{
    StrandOpticalContextParams p = getParameters<StrandOpticalContextParams>();
    if (tid.x >= p.segmentCount) {
        return;
    }

    StrandFrame f = p.frame.load(0);
    StrandSegmentHot s = p.segmentsHot.load(tid.x);

    float lodVis = smoothstep(s.params.w, s.params.w + 0.03125f, f.density);
    if (lodVis <= 1e-4f || s.params.z <= 1e-4f) {
        return;
    }

    float3 a = optStrandPosition(s.a.xyz, s.params.x, f.phase, f.amplitude);
    float3 b = optStrandPosition(s.b.xyz, s.params.y, f.phase, f.amplitude);
    float segLen = length(b - a);
    if (segLen <= 1e-6f) {
        return;
    }

    float dimF = float(kStrandOpticalContextDim);
    float3 boundsMin = p.boundsMinScale.xyz;
    float3 invExtent = p.invExtentCharD.xyz;
    float calScale = max(p.boundsMinScale.w, 0.01f);

    float3 uvwA = (a - boundsMin) * invExtent;
    float3 uvwB = (b - boundsMin) * invExtent;
    float3 gridDelta = (uvwB - uvwA) * dimF;
    uint steps = uint(clamp(ceil(length(gridDelta)), 1.0f, 8.0f));

    // Dimensionally exact mean projected fiber area / voxel volume [m^-1], LOD-conserving.
    float avgRadius = 0.5f * (s.a.w + s.b.w) * max(f.lodParams.x, 1.0f);
    float effectiveOpacity = s.params.z * max(f.lodParams.z, 1.0f) * lodVis;
    float totalProjArea = kOptPiOver4 * (2.0f * avgRadius) * segLen * effectiveOpacity * calScale;
    float sigmaPerStep = (totalProjArea / float(steps)) * p.voxelSizeAndInvVol.w;
    uint addFixed = min(uint(round(sigmaPerStep * kStrandOpticalContextDensityFixedScale)), 0x00FFFFFFu);
    if (addFixed == 0u) {
        return;
    }

    int dimI = int(kStrandOpticalContextDim);
    uint dimU = kStrandOpticalContextDim;
    float invSteps = 1.0f / float(steps);

    for (uint st = 0u; st < steps; ++st) {
        float t = (float(st) + 0.5f) * invSteps;
        float3 uvw = lerp(uvwA, uvwB, t);
        if (any(uvw < float3(0.0f)) || any(uvw >= float3(1.0f))) {
            continue;
        }
        int3 ic = clamp(int3(floor(uvw * dimF)), int3(0), int3(dimI - 1));
        uint idx = (uint(ic.z) * dimU + uint(ic.y)) * dimU + uint(ic.x);
        optAtomicAdd(p.densityGrid, idx, addFixed);
    }
}

// Pass 2: Exact 14-ray Lebedev degree-5 spherical cubature integrating (tauUp, tauDown, tauAvg, localSigmaT).
[shader("compute")]
[numthreads(8, 8, 8)]
void strandOpticalContextIntegrateMain(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= kStrandOpticalContextDim ||
        tid.y >= kStrandOpticalContextDim ||
        tid.z >= kStrandOpticalContextDim) {
        return;
    }

    StrandOpticalContextParams p = getParameters<StrandOpticalContextParams>();
    uint dimU = kStrandOpticalContextDim;
    int dimI = int(dimU);
    float dimF = float(dimU);
    uint vIdx = (tid.z * dimU + tid.y) * dimU + tid.x;
    uint selfRaw = p.densityGrid.load(vIdx);
    float localSigmaT = float(selfRaw & kOptDensityMask) * (1.0f / kStrandOpticalContextDensityFixedScale);

    float3 boundsMin = p.boundsMinScale.xyz;
    float3 invExtent = p.invExtentCharD.xyz;
    float3 voxelSize = p.voxelSizeAndInvVol.xyz;
    float charD = max(p.invExtentCharD.w, 0.05f);
    float3 toGrid = invExtent * dimF;

    float3 gx0 = float3(tid) + 0.5f;
    float3 worldPos = boundsMin + gx0 * voxelSize;

    float macroSkyVis = evalExternalMacroSkyVisibility(p, worldPos);

    // Solid head/body collider handling: empty deep interior saturates at 12.0; thin skin-adjacent
    // layer AND any voxel containing splatted hair/fur segments project just outside the solid body
    // surface so GPU trilinear filtering has zero black/OOD bleed. Preserve continuous macroSkyVis in
    // .w for interior voxels so trilinear filtering across skin/body boundaries never bleeds 0.0.
    // For generic opaque-DOM visual hulls, any voxel containing splatted fur (localSigmaT > 0) is
    // strictly open fur space (preventing concave eye-socket/cheek pockets from falsely triggering
    // deep-interior tau=12 saturation).
    bool hasAnalyticColliders = p.colliderCount > 0u;
    bool hasColliders = hasAnalyticColliders || (p.useOpaqueDomHull != 0u);
    int3 startCell = int3(tid);
    bool selfIsSolid = hasAnalyticColliders
        ? ((selfRaw & kOptColliderSolidBit) != 0u)
        : (((selfRaw & kOptColliderSolidBit) != 0u) && ((selfRaw & kOptDensityMask) == 0u));

    // Write 48^3 companion volume-density & solid-head mask for Schema v3/v4 -wo back-ray marching
    // and LSS saturated tail continuation (.r = 7-tap cross-smoothed localSigmaT, .g = solidMask [0|1]).
    if (p.hasVolumeMask != 0u) {
        if (hasColliders && selfIsSolid) {
            resolveUniform(p.outOpticalVolumeMask)[tid] = float4(0.0f, 1.0f, 0.0f, 0.0f);
        } else {
            int3 tc = int3(tid);
            static const int3 kSmoothOffsets[6] = {
                int3(1, 0, 0), int3(-1, 0, 0),
                int3(0, 1, 0), int3(0, -1, 0),
                int3(0, 0, 1), int3(0, 0, -1),
            };
            float neighSum = 0.0f;
            [unroll] for (uint ni = 0u; ni < 6u; ++ni) {
                int3 nc = tc + kSmoothOffsets[ni];
                if (nc.x >= 0 && nc.x < dimI && nc.y >= 0 && nc.y < dimI && nc.z >= 0 && nc.z < dimI) {
                    uint nIdx = (uint(nc.z) * dimU + uint(nc.y)) * dimU + uint(nc.x);
                    uint nRaw = p.densityGrid.load(nIdx);
                    bool nSolid = hasColliders && (hasAnalyticColliders
                        ? ((nRaw & kOptColliderSolidBit) != 0u)
                        : (((nRaw & kOptColliderSolidBit) != 0u) && ((nRaw & kOptDensityMask) == 0u)));
                    if (!nSolid) {
                        neighSum += float(nRaw & kOptDensityMask) * (1.0f / kStrandOpticalContextDensityFixedScale);
                    }
                }
            }
            float smoothSigmaT = 0.50f * localSigmaT + (1.0f / 12.0f) * neighSum;
            resolveUniform(p.outOpticalVolumeMask)[tid] = float4(smoothSigmaT, 0.0f, 0.0f, 0.0f);
        }
    }

    if (hasColliders && selfIsSolid) {
        if (hasAnalyticColliders) {
            float sdf = evalHeadCollidersSdf(p, worldPos);
            if (sdf < -0.055f * charD && localSigmaT <= 1e-4f) {
                resolveUniform(p.outOpticalContextLut)[tid] = float4(kOptTauMax, kOptTauMax, kOptTauMax, macroSkyVis);
                return;
            }
            float3 grad = evalHeadCollidersGrad(p, worldPos, max(0.003f * charD, 0.001f));
            worldPos = worldPos + grad * (0.004f * charD - sdf);
            gx0 = (worldPos - boundsMin) * toGrid;
            startCell = int3(floor(gx0));
        } else {
            // Discrete 6-neighbor solid-hull boundary test & outward normal projection.
            int3 tc = int3(tid);
            float3 outDir = float3(0.0f);
            bool allSolidNeighbors = true;
            static const int3 kFaceOffsets[6] = {
                int3(1, 0, 0), int3(-1, 0, 0),
                int3(0, 1, 0), int3(0, -1, 0),
                int3(0, 0, 1), int3(0, 0, -1),
            };
            [unroll] for (uint ni = 0u; ni < 6u; ++ni) {
                int3 nc = tc + kFaceOffsets[ni];
                bool nSolid = false;
                if (nc.x >= 0 && nc.x < dimI && nc.y >= 0 && nc.y < dimI && nc.z >= 0 && nc.z < dimI) {
                    uint nIdx = (uint(nc.z) * dimU + uint(nc.y)) * dimU + uint(nc.x);
                    uint nRaw = p.densityGrid.load(nIdx);
                    nSolid = ((nRaw & kOptColliderSolidBit) != 0u) && ((nRaw & kOptDensityMask) == 0u);
                }
                if (!nSolid) {
                    allSolidNeighbors = false;
                    outDir += float3(kFaceOffsets[ni]);
                }
            }
            if (allSolidNeighbors) {
                resolveUniform(p.outOpticalContextLut)[tid] = float4(kOptTauMax, kOptTauMax, kOptTauMax, macroSkyVis);
                return;
            }
            float len2 = dot(outDir, outDir);
            float3 grad = len2 > 1e-6f ? (outDir * rsqrt(len2)) : float3(0.0f, 1.0f, 0.0f);
            gx0 = gx0 + grad * 0.75f;
            startCell = clamp(int3(floor(gx0)), int3(0), int3(dimI - 1));
        }
    }

    static const float kInvSqrt3 = 0.5773502691896258f;
    static const float kWAxis = 1.0f / 15.0f;
    static const float kWDiag = 3.0f / 40.0f;
    static const float3 kLebedevDirs[14] = {
        float3(0.0f, 1.0f, 0.0f),   // 0: +Y (tauUp)
        float3(0.0f, -1.0f, 0.0f),  // 1: -Y (tauDown)
        float3(1.0f, 0.0f, 0.0f),   // 2: +X
        float3(-1.0f, 0.0f, 0.0f),  // 3: -X
        float3(0.0f, 0.0f, 1.0f),   // 4: +Z
        float3(0.0f, 0.0f, -1.0f),  // 5: -Z
        float3(kInvSqrt3, kInvSqrt3, kInvSqrt3),
        float3(kInvSqrt3, kInvSqrt3, -kInvSqrt3),
        float3(kInvSqrt3, -kInvSqrt3, kInvSqrt3),
        float3(kInvSqrt3, -kInvSqrt3, -kInvSqrt3),
        float3(-kInvSqrt3, kInvSqrt3, kInvSqrt3),
        float3(-kInvSqrt3, kInvSqrt3, -kInvSqrt3),
        float3(-kInvSqrt3, -kInvSqrt3, kInvSqrt3),
        float3(-kInvSqrt3, -kInvSqrt3, -kInvSqrt3),
    };

    float tauUp = 0.0f;
    float tauDown = 0.0f;
    float sumTrans = 0.0f;
    int maxSteps = int(dimU) * 2 + 2;

    for (uint k = 0u; k < 14u; ++k) {
        float3 dir = kLebedevDirs[k];
        float3 dirInGrid = dir * toGrid;
        float gridSpeed = max(length(dirInGrid), 1e-5f);
        float stepWorld = 0.90f / gridSpeed;
        float3 stepGrid = dirInGrid * stepWorld;

        float3 g = gx0 + 0.5f * stepGrid;
        float tau = 0.0f;

        for (int st = 0; st < maxSteps; ++st) {
            int3 ic = int3(floor(g));
            if (ic.x < 0 || ic.x >= dimI ||
                ic.y < 0 || ic.y >= dimI ||
                ic.z < 0 || ic.z >= dimI) {
                break;
            }
            uint idx = (uint(ic.z) * dimU + uint(ic.y)) * dimU + uint(ic.x);
            uint raw = p.densityGrid.load(idx);
            bool hitSolid = hasAnalyticColliders
                ? ((raw & kOptColliderSolidBit) != 0u)
                : (((raw & kOptColliderSolidBit) != 0u) && ((raw & kOptDensityMask) == 0u));
            if (hasColliders && st >= 1 && hitSolid &&
                any(ic != int3(tid)) && any(ic != startCell)) {
                tau = kOptTauMax;
                break;
            }
            float sigma = float(raw & kOptDensityMask) * (1.0f / kStrandOpticalContextDensityFixedScale);
            tau += sigma * stepWorld;
            if (tau >= kOptTauMax) {
                tau = kOptTauMax;
                break;
            }
            g += stepGrid;
        }

        if (k == 0u) { tauUp = tau; }
        else if (k == 1u) { tauDown = tau; }

        float w = (k < 6u) ? kWAxis : kWDiag;
        sumTrans += w * exp(-tau);
    }

    float tauAvg = clamp(-log(max(sumTrans, kOptMinTrans)), 0.0f, kOptTauMax);
    resolveUniform(p.outOpticalContextLut)[tid] = float4(tauUp, tauDown, tauAvg, macroSkyVis);
}
