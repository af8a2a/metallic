module StrandMeshRaster;

import ShaderCore;
import Material;
using Metallic;
using Metallic.Material;
#include "../../../Source/Runtime/Render/Core/StrandParameters.h"
#include "../../../Source/Runtime/Render/Core/StrandMeshRasterParameters.h"
import ParameterRoot;

float2 meshSafeNormalize2D(float2 v, float2 fallback)
{
    float len2 = dot(v, v);
    return len2 > 1e-12 ? (v * rsqrt(len2)) : fallback;
}

uint meshFloatToOrderedUint(float f)
{
    uint bits = asuint(f);
    uint mask = (bits & 0x80000000u) != 0u ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

float meshOrderedUintToFloat(uint u)
{
    uint mask = (u & 0x80000000u) != 0u ? 0x80000000u : 0xffffffffu;
    return asfloat(u ^ mask);
}

void meshAtomicMin(RWBufferSpan<uint> span, uint index, uint value)
{
    if (span.contains(index)) {
        uint prev;
        resolveUniform(span.resource).InterlockedMin(span.byteOffset + index * 4u, value, prev);
    }
}

void meshAtomicAdd(RWBufferSpan<uint> span, uint index, uint value, out uint prev)
{
    prev = 0u;
    if (span.contains(index)) {
        resolveUniform(span.resource).InterlockedAdd(span.byteOffset + index * 4u, value, prev);
    }
}

void meshAtomicExchange(RWBufferSpan<uint> span, uint index, uint value, out uint prev)
{
    prev = kStrandPpllNull;
    if (span.contains(index)) {
        resolveUniform(span.resource).InterlockedExchange(span.byteOffset + index * 4u, value, prev);
    }
}

void meshAtomicAddUInt4Lane(RWBufferSpan<uint4> span, uint index, uint lane, uint value)
{
    if (span.contains(index) && lane < 4u) {
        uint prev;
        resolveUniform(span.resource).InterlockedAdd(span.byteOffset + index * 16u + lane * 4u, value, prev);
    }
}

float3 meshStrandPosition(float3 p, float u, float phase, float amplitude)
{
    if (amplitude == 0.0) { return p; }
    return p + float3(sin(phase) * amplitude * u * u, 0.0, 0.0);
}

float3 meshStrandProject(float3 p, StrandCamera c, uint2 extent)
{
    float3 d = p - c.eyeNear.xyz;
    float z = dot(d, c.forwardFar.xyz);
    float scale = c.rightTan.w > 0.0 ? max(z, c.eyeNear.w) * c.rightTan.w : -c.rightTan.w;
    float2 ndc = float2(dot(d, c.rightTan.xyz) / c.upAspect.w, -dot(d, c.upAspect.xyz)) / scale;
    return float3((ndc * 0.5 + 0.5) * float2(extent), z);
}

void meshHiZTest(
    StrandMeshRasterParams p,
    uint width,
    uint height,
    float2 bmin,
    float2 bmax,
    float segMinZ,
    float segMaxZ,
    out bool fullyOccluded,
    out bool fullyInFront)
{
    fullyOccluded = false;
    fullyInFront = (p.hasOpaqueDepth == 0u);
    if (p.hasOpaqueHiZ == 0u) { return; }
    float2 cmin = clamp(bmin, float2(0.0), float2(float(width - 1u), float(height - 1u)));
    float2 cmax = clamp(bmax, float2(0.0), float2(float(width - 1u), float(height - 1u)));
    float span = max(cmax.x - cmin.x, cmax.y - cmin.y);
    uint mip = 0u;
    if (span > 64.0) { mip = 5u; }
    else if (span > 32.0) { mip = 4u; }
    else if (span > 16.0) { mip = 3u; }
    else if (span > 8.0) { mip = 2u; }
    else if (span > 4.0) { mip = 1u; }
    uint shift = 2u + mip;

    // Fuse meshHiZDim + meshHiZOffset(mip) + meshHiZOffset(6) into one 6-iteration loop.
    uint2 d = max(uint2((width + 3u) / 4u, (height + 3u) / 4u), uint2(1u));
    uint2 dim = d;
    uint baseOff = 0u;
    uint minBase = 0u;
    [unroll] for (uint i = 0u; i < 6u; ++i) {
        if (i == mip) {
            dim = d;
            baseOff = minBase;
        }
        minBase += d.x * d.y;
        d = max((d + 1u) >> 1u, uint2(1u));
    }

    uint2 tMin = min(uint2(cmin) >> shift, dim - 1u);
    uint2 tMax = min(uint2(cmax) >> shift, dim - 1u);
    if ((tMax.x - tMin.x) > 3u || (tMax.y - tMin.y) > 3u) {
        return;
    }

    // Check Max-HiZ first: early-out occluded back-of-head segments WITHOUT reading Min-HiZ (~40% fewer loads).
    float maxOpaqueZ = 0.0;
    for (uint cy = tMin.y; cy <= tMax.y; ++cy) {
        uint row = baseOff + cy * dim.x;
        for (uint cx = tMin.x; cx <= tMax.x; ++cx) {
            maxOpaqueZ = max(maxOpaqueZ, p.opaqueHiZ.load(row + cx));
        }
    }
    if (segMinZ > maxOpaqueZ + 1e-4) {
        fullyOccluded = true;
        return;
    }

    float minOpaqueZ = p.cameraFar;
    for (uint cy = tMin.y; cy <= tMax.y; ++cy) {
        uint row = minBase + baseOff + cy * dim.x;
        for (uint cx = tMin.x; cx <= tMax.x; ++cx) {
            minOpaqueZ = min(minOpaqueZ, p.opaqueHiZ.load(row + cx));
        }
    }
    fullyInFront = segMaxZ <= minOpaqueZ + 1e-4;
}

float meshResolveOpaqueViewZ(StrandMeshRasterParams p, uint2 pixel)
{
    float farZ = p.cameraFar;
    if (p.hasOpaqueDepth == 0u) { return farZ; }
    float rawDepth = resolveUniform(p.opaqueDepth).Load(int3(pixel, 0)).x;
    if (p.opaqueDepthMode == 0u) {
        return rawDepth;
    }
    if (rawDepth <= 0.0) { return farZ; }
    float nearZ = max(p.cameraNear, 0.0001);
    float clampedFar = max(farZ, nearZ + 0.0001);
    return p.cameraRightTan <= 0.0
        ? (clampedFar - rawDepth * (clampedFar - nearZ))
        : (nearZ * clampedFar / max(nearZ + rawDepth * (clampedFar - nearZ), 1e-8));
}

float meshViewZToReversedNdcZ(float viewZ, StrandMeshRasterParams p)
{
    float nearZ = max(p.cameraNear, 0.0001);
    float farZ = max(p.cameraFar, nearZ + 0.0001);
    if (viewZ >= farZ) { return 0.0; }
    if (viewZ <= nearZ) { return 1.0; }
    return p.cameraRightTan <= 0.0
        ? saturate((farZ - viewZ) / (farZ - nearZ))
        : saturate((nearZ * (farZ - viewZ)) / max(viewZ * (farZ - nearZ), 1e-8));
}

struct StrandDepthSeedVert
{
    float4 position : SV_Position;
};

[shader("vertex")]
StrandDepthSeedVert strandMeshDepthSeedVertMain(uint vid : SV_VertexID)
{
    float2 pos = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    StrandDepthSeedVert outV;
    outV.position = float4(pos, 0.0, 1.0);
    return outV;
}

[shader("fragment")]
float strandMeshDepthSeedFragMain(StrandDepthSeedVert input) : SV_Depth
{
    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    if (p.hasOpaqueDepth == 0u) {
        return 0.0;
    }
    uint2 px = uint2(input.position.xy);
    if (px.x >= p.width || px.y >= p.height) {
        return 0.0;
    }
    float rawDepth = resolveUniform(p.opaqueDepth).Load(int3(px, 0)).x;
    if (p.opaqueDepthMode != 0u) {
        return saturate(rawDepth);
    }
    return meshViewZToReversedNdcZ(rawDepth, p);
}

float3 meshProjectToDomView(float3 pWS, StrandDomView v)
{
    float3 rel = pWS - v.originSlab.xyz;
    float x = dot(rel, v.rightHalfX.xyz) / max(v.rightHalfX.w, 1e-6);
    float y = dot(rel, v.upHalfY.xyz) / max(v.upHalfY.w, 1e-6);
    float z = dot(rel, v.fwdHalfZ.xyz);
    return float3(x * 0.5 + 0.5, y * 0.5 + 0.5, z);
}

uint meshPackUCoverageFromCompact(uint u7, uint cov11)
{
    uint u16 = uint(round(float(u7) * (65535.0 / 127.0)));
    uint cov16 = f32tof16(float(cov11) * (1.0 / 2047.0)) & 0xffffu;
    return u16 | (cov16 << 16u);
}

uint meshPackHRangeFromCompact(uint hMin8, uint hMax8)
{
    float loF = (float(hMin8) - 127.0) * (1.0 / 127.0);
    float hiF = (float(hMax8) - 127.0) * (1.0 / 127.0);
    uint lo = uint(int(round(clamp(loF, -1.0, 1.0) * 32767.0)) + 32767);
    uint hi = uint(int(round(clamp(hiF, -1.0, 1.0) * 32767.0)) + 32767);
    return (lo & 0xffffu) | ((hi & 0xffffu) << 16u);
}

StrandPpllNode meshPackPpllNode(
    uint segIdx,
    uint strandId,
    float hitU,
    float coverage,
    float2 hRange,
    float depth,
    uint nextIdx)
{
    uint cov11 = min(uint(round(saturate(coverage) * 2047.0)), 2047u);
    uint u7 = min(uint(round(saturate(hitU) * 127.0)), 127u);
    uint depth24 = (asuint(max(depth, 0.0)) >> 8u) & 0x00FFFFFFu;
    uint hMin8 = min(uint(int(round(clamp(hRange.x, -1.0, 1.0) * 127.0)) + 127), 254u);
    uint hMax8 = min(uint(int(round(clamp(hRange.y, -1.0, 1.0) * 127.0)) + 127), 254u);

    StrandPpllNode n;
    n.w0 = (segIdx & 0x001FFFFFu) | (cov11 << 21u);
    n.w1 = (nextIdx & 0x01FFFFFFu) | (u7 << 25u);
    n.w2 = depth24 | (hMin8 << 24u);
    n.w3 = (strandId & 0x00FFFFFFu) | (hMax8 << 24u);
    return n;
}

bool meshProjectClippedSegment(
    StrandSegmentHot s,
    StrandFrame f,
    out float2 pa,
    out float2 pb,
    out float za,
    out float zb,
    out float lo,
    out float hi,
    out float rA,
    out float rB,
    out float opacity)
{
    pa = float2(0.0);
    pb = float2(0.0);
    za = 0.0;
    zb = 0.0;
    lo = 0.0;
    hi = 1.0;
    rA = 0.0;
    rB = 0.0;
    opacity = s.params.z * smoothstep(s.params.w, s.params.w + 0.03125, f.density);
    if (opacity <= 0.0) { return false; }

    float3 a = meshStrandPosition(s.a.xyz, s.params.x, f.phase, f.amplitude);
    float3 b = meshStrandPosition(s.b.xyz, s.params.y, f.phase, f.amplitude);
    float3 dA = a - f.camera.eyeNear.xyz;
    float3 dB = b - f.camera.eyeNear.xyz;
    float zaRaw = dot(dA, f.camera.forwardFar.xyz);
    float zbRaw = dot(dB, f.camera.forwardFar.xyz);
    float nearZ = f.camera.eyeNear.w;
    float farZ = f.camera.forwardFar.w;
    if ((zaRaw < nearZ && zbRaw < nearZ) || (zaRaw > farZ && zbRaw > farZ)) {
        return false;
    }

    float3 rel0 = dA;
    float3 rel1 = dB;
    za = zaRaw;
    zb = zbRaw;
    float rWorld0 = s.a.w;
    float rWorld1 = s.b.w;
    if (zaRaw < nearZ || zaRaw > farZ || zbRaw < nearZ || zbRaw > farZ) {
        float dz = zbRaw - zaRaw;
        if (abs(dz) < 1e-12) {
            return false;
        }
        float invDz = 1.0 / dz;
        float t0 = (nearZ - zaRaw) * invDz;
        float t1 = (farZ - zaRaw) * invDz;
        lo = max(0.0, min(t0, t1));
        hi = min(1.0, max(t0, t1));
        if (lo > hi) { return false; }
        rel0 = lerp(dA, dB, lo);
        rel1 = lerp(dA, dB, hi);
        za = lerp(zaRaw, zbRaw, lo);
        zb = lerp(zaRaw, zbRaw, hi);
        rWorld0 = lerp(s.a.w, s.b.w, lo);
        rWorld1 = lerp(s.a.w, s.b.w, hi);
    }

    float rightTan = f.camera.rightTan.w;
    float invAspect = 1.0 / max(f.camera.upAspect.w, 1e-8);
    float scale0 = rightTan > 0.0 ? max(za, nearZ) * rightTan : -rightTan;
    float scale1 = rightTan > 0.0 ? max(zb, nearZ) * rightTan : -rightTan;
    float invScale0 = 1.0 / max(scale0, 1e-8);
    float invScale1 = 1.0 / max(scale1, 1e-8);
    float2 extF = float2(float(f.width), float(f.height));
    float2 ndc0 = float2(dot(rel0, f.camera.rightTan.xyz) * invAspect, -dot(rel0, f.camera.upAspect.xyz)) * invScale0;
    float2 ndc1 = float2(dot(rel1, f.camera.rightTan.xyz) * invAspect, -dot(rel1, f.camera.upAspect.xyz)) * invScale1;
    pa = (ndc0 * 0.5 + 0.5) * extF;
    pb = (ndc1 * 0.5 + 0.5) * extF;

    float radScaleHalfH = max(f.lodParams.x, 1.0) * (extF.y * 0.5);
    rA = rWorld0 * radScaleHalfH * invScale0;
    rB = rWorld1 * radScaleHalfH * invScale1;
    return true;
}

// ============================================================================
// Pass 1: Clear interleaved PPLL {head|count, minDepth}, 64-shard counters, and DOM Atlas
// ============================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void strandMeshClearMain(uint3 tid : SV_DispatchThreadID)
{
    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    uint idx = tid.x;
    uint pixelTotal = p.width * p.height;
    if (idx < pixelTotal) {
        uint base = idx * 2u;
        p.ppllHeads.store(base + 0u, kStrandPpllNull); // count7=0 | head=kStrandPpllNull
        p.ppllHeads.store(base + 1u, 0x00FFFFFFu);     // per-pixel min hair depth24
    }
    uint shardWords = (kStrandPpllShardCount + 1u) * kStrandPpllShardStride;
    if (idx < shardWords) {
        p.ppllHeads.store(2u * pixelTotal + idx, 0u);
    }

    StrandFrame f = p.frame.load(0);
    uint domViews = min(f.domViewCount, kStrandMaxDomViews);
    uint domPixels = f.domResolution * f.domResolution * max(domViews, 1u);
    if (idx < domPixels) {
        p.domDepth.store(idx, 0xffffffffu);
        p.domOpacity.store(idx, uint4(0u));
    }
}

// ============================================================================
// Pass 2: Multi-Light DOM Atlas (single load + zero-div ortho + warp-shared b->a + 16-lane coalesce)
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void strandMeshDomDepthMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    StrandFrame f = p.frame.load(0);
    uint domViews = min(f.domViewCount, kStrandMaxDomViews);
    if (f.hasDom == 0u || domViews == 0u) { return; }

    uint groupCount = (f.segmentCount + 63u) / 64u;
    uint permStride = ((groupCount % 7919u) != 0u) ? 7919u : (((groupCount % 7907u) != 0u) ? 7907u : 1u);
    uint permGid = (groupCount > 0u) ? ((gid.x * permStride) % groupCount) : gid.x;
    uint segIdx = permGid * 64u + gtid.x;

    bool activeSeg = segIdx < f.segmentCount;
    float3 a = float3(0.0);
    float3 b = float3(0.0);
    if (activeSeg) {
        StrandSegmentHot s = p.segmentsHot.load(segIdx);
        float opacity = s.params.z * smoothstep(s.params.w, s.params.w + 0.03125, f.density);
        if (opacity <= 0.0) {
            activeSeg = false;
        } else {
            a = meshStrandPosition(s.a.xyz, s.params.x, f.phase, f.amplitude);
            b = meshStrandPosition(s.b.xyz, s.params.y, f.phase, f.amplitude);
        }
    }
    if (WaveActiveAllTrue(!activeSeg)) { return; }

    float domResF = float(f.domResolution);
    uint domSliceSize = f.domResolution * f.domResolution;
    uint laneId = WaveGetLaneIndex();

    for (uint viewIdx = 0u; viewIdx < domViews; ++viewIdx) {
        StrandDomView dv = f.domViews[viewIdx];
        uint sliceOff = viewIdx * domSliceSize;

        uint shortCell = 0xffffffffu;
        uint shortZ = 0xffffffffu;
        bool multiStep = false;
        float2 ga = float2(0.0);
        float2 gb = float2(0.0);
        float daZ = 0.0;
        float dbZ = 0.0;
        float segPixLen2 = 0.0;

        if (activeSeg) {
            float3 da = meshProjectToDomView(a, dv);
            float3 db = meshProjectToDomView(b, dv);
            ga = da.xy * domResF;
            gb = db.xy * domResF;
            daZ = da.z;
            dbZ = db.z;
            float2 domMin = min(ga, gb);
            float2 domMax = max(ga, gb);
            if (!(domMax.x < 0.0 || domMax.y < 0.0 || domMin.x >= domResF || domMin.y >= domResF)) {
                float2 d = gb - ga;
                segPixLen2 = dot(d, d);
                if (segPixLen2 <= 0.5) {
                    float2 gp = 0.5 * (ga + gb);
                    if (gp.x >= 0.0 && gp.y >= 0.0 && gp.x < domResF && gp.y < domResF) {
                        uint2 cell = uint2(gp);
                        shortCell = sliceOff + cell.y * f.domResolution + cell.x;
                        shortZ = meshFloatToOrderedUint(min(daZ, dbZ));
                    }
                } else {
                    multiStep = true;
                }
            }
        }

        // 1-shot lockstep 8-lane coalesce for short segments (zero loop / low VGPR).
        [unroll] for (uint s = 1u; s <= 4u; s <<= 1u) {
            uint partner = laneId ^ s;
            uint pCell = WaveReadLaneAt(shortCell, partner);
            uint pZ = WaveReadLaneAt(shortZ, partner);
            if (shortCell != 0xffffffffu && pCell == shortCell) {
                if ((laneId & s) == 0u) {
                    shortZ = min(shortZ, pZ);
                } else {
                    shortCell = 0xffffffffu;
                }
            }
        }
        if (shortCell != 0xffffffffu && shortZ < p.domDepth.load(shortCell)) {
            meshAtomicMin(p.domDepth, shortCell, shortZ);
        }

        if (multiStep) {
            uint steps = clamp(uint(ceil(sqrt(segPixLen2))) + 1u, 2u, 32u);
            float invStepsMinus1 = 1.0 / float(steps - 1u);
            uint lastCellIdx = 0xffffffffu;
            for (uint k = 0u; k < steps; ++k) {
                float frac = float(k) * invStepsMinus1;
                float2 gp = lerp(ga, gb, frac);
                if (gp.x >= 0.0 && gp.y >= 0.0 && gp.x < domResF && gp.y < domResF) {
                    uint2 cell = uint2(gp);
                    uint cellIdx = sliceOff + cell.y * f.domResolution + cell.x;
                    if (cellIdx == lastCellIdx) { continue; }
                    lastCellIdx = cellIdx;
                    uint zBits = meshFloatToOrderedUint(lerp(daZ, dbZ, frac));
                    if (zBits < p.domDepth.load(cellIdx)) {
                        meshAtomicMin(p.domDepth, cellIdx, zBits);
                    }
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void strandMeshDomOpacityMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    StrandFrame f = p.frame.load(0);
    uint domViews = min(f.domViewCount, kStrandMaxDomViews);
    if (f.hasDom == 0u || domViews == 0u) { return; }

    uint groupCount = (f.segmentCount + 63u) / 64u;
    uint permStride = ((groupCount % 7919u) != 0u) ? 7919u : (((groupCount % 7907u) != 0u) ? 7907u : 1u);
    uint permGid = (groupCount > 0u) ? ((gid.x * permStride) % groupCount) : gid.x;
    uint segIdx = permGid * 64u + gtid.x;

    bool activeSeg = segIdx < f.segmentCount;
    float3 a = float3(0.0);
    float3 b = float3(0.0);
    float radA = 0.0;
    float radB = 0.0;
    float domOpacityVal = 0.0;
    if (activeSeg) {
        StrandSegmentHot s = p.segmentsHot.load(segIdx);
        float opacity = s.params.z * smoothstep(s.params.w, s.params.w + 0.03125, f.density);
        if (opacity <= 0.0) {
            activeSeg = false;
        } else {
            a = meshStrandPosition(s.a.xyz, s.params.x, f.phase, f.amplitude);
            b = meshStrandPosition(s.b.xyz, s.params.y, f.phase, f.amplitude);
            float lodRadiusScale = max(f.lodParams.x, 1.0);
            radA = s.a.w * lodRadiusScale;
            radB = s.b.w * lodRadiusScale;
            domOpacityVal = opacity * max(f.lodParams.z, 1.0);
        }
    }
    if (WaveActiveAllTrue(!activeSeg)) { return; }

    float domResF = float(f.domResolution);
    uint domSliceSize = f.domResolution * f.domResolution;
    uint laneId = WaveGetLaneIndex();

    for (uint viewIdx = 0u; viewIdx < domViews; ++viewIdx) {
        StrandDomView dv = f.domViews[viewIdx];
        uint sliceOff = viewIdx * domSliceSize;
        float texelWorldSize = (2.0 * max(dv.rightHalfX.w, dv.upHalfY.w)) / max(domResF, 1.0);
        float invTexelWorld = 1.0 / max(texelWorldSize, 1e-6);
        float dzSlab = max(dv.originSlab.w, 1e-4);

        uint shortKey = 0xffffffffu;
        uint shortWeight = 0u;
        bool multiStep = false;
        float2 ga = float2(0.0);
        float2 gb = float2(0.0);
        float daZ = 0.0;
        float dbZ = 0.0;
        float segPixLen = 0.0;

        if (activeSeg) {
            float3 da = meshProjectToDomView(a, dv);
            float3 db = meshProjectToDomView(b, dv);
            ga = da.xy * domResF;
            gb = db.xy * domResF;
            daZ = da.z;
            dbZ = db.z;
            float2 domMin = min(ga, gb);
            float2 domMax = max(ga, gb);
            if (!(domMax.x < 0.0 || domMax.y < 0.0 || domMin.x >= domResF || domMin.y >= domResF)) {
                float2 d = gb - ga;
                float segPixLen2 = dot(d, d);
                segPixLen = sqrt(segPixLen2);
                if (segPixLen2 <= 2.25) {
                    float2 gp = 0.5 * (ga + gb);
                    if (gp.x >= 0.0 && gp.y >= 0.0 && gp.x < domResF && gp.y < domResF) {
                        uint2 cell = uint2(gp);
                        uint cellIdx = sliceOff + cell.y * f.domResolution + cell.x;
                        uint frontBits = p.domDepth.load(cellIdx);
                        if (frontBits != 0xffffffffu) {
                            float zFront = meshOrderedUintToFloat(frontBits);
                            float dz = max(0.5 * (daZ + dbZ) - zFront, 0.0);
                            float widthTex = (radA + radB) * invTexelWorld;
                            float stepLenTex = max(segPixLen, widthTex);
                            float coverage = saturate(widthTex * min(stepLenTex, 1.5)) * domOpacityVal;
                            shortWeight = max(1u, uint(round(coverage * 1024.0)));
                            uint layer = uint(dz >= dzSlab) + uint(dz >= 2.0 * dzSlab) + uint(dz >= 4.0 * dzSlab);
                            shortKey = (cellIdx << 2u) | layer;
                        }
                    }
                } else {
                    multiStep = true;
                }
            }
        }

        // 1-shot lockstep 8-lane coalesce for steps==1 short segments (zero loop / low VGPR).
        [unroll] for (uint s = 1u; s <= 4u; s <<= 1u) {
            uint partner = laneId ^ s;
            uint pKey = WaveReadLaneAt(shortKey, partner);
            uint pWeight = WaveReadLaneAt(shortWeight, partner);
            if (shortKey != 0xffffffffu && pKey == shortKey) {
                if ((laneId & s) == 0u) {
                    shortWeight += pWeight;
                } else {
                    shortKey = 0xffffffffu;
                }
            }
        }
        if (shortKey != 0xffffffffu) {
            meshAtomicAddUInt4Lane(p.domOpacity, shortKey >> 2u, shortKey & 3u, shortWeight);
        }

        if (multiStep) {
            uint steps = clamp(uint(ceil(segPixLen * (2.0 / 3.0))), 2u, 24u);
            float invSteps = 1.0 / float(steps);
            uint accumKey = 0xffffffffu;
            uint accumWeight = 0u;
            for (uint k = 0u; k < steps; ++k) {
                float frac = (float(k) + 0.5) * invSteps;
                float2 gp = lerp(ga, gb, frac);
                if (gp.x >= 0.0 && gp.y >= 0.0 && gp.x < domResF && gp.y < domResF) {
                    uint2 cell = uint2(gp);
                    uint cellIdx = sliceOff + cell.y * f.domResolution + cell.x;
                    uint frontBits = p.domDepth.load(cellIdx);
                    if (frontBits == 0xffffffffu) { continue; }
                    float zFront = meshOrderedUintToFloat(frontBits);
                    float dz = max(lerp(daZ, dbZ, frac) - zFront, 0.0);
                    float widthTex = (2.0 * lerp(radA, radB, frac)) * invTexelWorld;
                    float stepLenTex = max(segPixLen, widthTex) * invSteps;
                    float coverage = saturate(widthTex * min(stepLenTex, 1.5)) * domOpacityVal;
                    uint fixedWeight = max(1u, uint(round(coverage * 1024.0)));
                    uint layer = uint(dz >= dzSlab) + uint(dz >= 2.0 * dzSlab) + uint(dz >= 4.0 * dzSlab);
                    uint key = (cellIdx << 2u) | layer;
                    if (key == accumKey) {
                        accumWeight += fixedWeight;
                    } else {
                        if (accumKey != 0xffffffffu) {
                            meshAtomicAddUInt4Lane(p.domOpacity, accumKey >> 2u, accumKey & 3u, accumWeight);
                        }
                        accumKey = key;
                        accumWeight = fixedWeight;
                    }
                }
            }
            if (accumKey != 0xffffffffu) {
                meshAtomicAddUInt4Lane(p.domOpacity, accumKey >> 2u, accumKey & 3u, accumWeight);
            }
        }
    }
}

// ============================================================================
// Pass 3: Wave32 Task + Mesh (Payload-Forwarded) + 64-Shard 16B PPLL Fragment
// ============================================================================
struct PackedMeshSegment
{
    uint segIdx;
    uint strandId;
    float4 screenAB; // pa.xy, pb.xy (unjittered screen coords)
    float4 zRad;     // za, zb, rA_px, rB_px
    float3 loHiOp;   // lo, hi, opacity * lodOpacityScale
};

struct StrandMeshPayload
{
    uint count;
    PackedMeshSegment segs[kStrandMeshTaskGroupSize];
};

struct StrandMeshVertex
{
    float4 position : SV_Position;
    [vk::location(0)] nointerpolation float4 screenAB : TEXCOORD0; // paJ.xy, pbJ.xy (jittered screen coords)
    [vk::location(1)] nointerpolation uint4 meta : TEXCOORD1;      // x: asuint(invZa), y: f16(invZb-invZa)|f16(op)<<16, z: f16(rA)|f16(rB)<<16, w: segIdx21|hi7<<21
};

struct StrandMeshPrimitive
{
    uint primId : SV_PrimitiveID; // strandId24 | fullyInFront<<24 | lo7<<25
};

groupshared StrandMeshPayload gsMeshPayload;
groupshared uint gsTaskSurviving;

[shader("amplification")]
[numthreads(64, 1, 1)]
void strandMeshTaskMain(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    if (lane == 0u) {
        gsTaskSurviving = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    StrandFrame f = p.frame.load(0);

    uint groupCount = (f.segmentCount + kStrandMeshTaskGroupSize - 1u) / kStrandMeshTaskGroupSize;
    // Bijective coprime permutation interleaves spatial regions globally while keeping each 64-segment cluster cache-coherent.
    uint stride = ((groupCount % 7919u) != 0u) ? 7919u : (((groupCount % 7907u) != 0u) ? 7907u : 1u);
    uint permGid = (groupCount > 0u) ? ((gid.x * stride) % groupCount) : gid.x;
    uint segIdx = permGid * kStrandMeshTaskGroupSize + lane;
    bool visible = false;
    PackedMeshSegment packed;
    packed.segIdx = 0u;
    packed.strandId = 0u;
    packed.screenAB = float4(0.0);
    packed.zRad = float4(0.0);
    packed.loHiOp = float3(0.0);

    if (segIdx < f.segmentCount) {
        StrandSegmentHot s = p.segmentsHot.load(segIdx);
        float2 pa, pb;
        float za, zb, lo, hi, rA, rB, opacity;
        if (meshProjectClippedSegment(s, f, pa, pb, za, zb, lo, hi, rA, rB, opacity)) {
            float2 paJ = pa - float2(p.jitterX, p.jitterY);
            float2 pbJ = pb - float2(p.jitterX, p.jitterY);
            float pad = max(rA, rB) + 0.501;
            float2 bmin = min(paJ, pbJ) - pad;
            float2 bmax = max(paJ, pbJ) + pad;
            if (bmax.x >= 0.0 && bmax.y >= 0.0 && bmin.x < float(p.width) && bmin.y < float(p.height)) {
                bool fullyOccluded, fullyInFront;
                meshHiZTest(p, p.width, p.height, bmin, bmax, min(za, zb), max(za, zb), fullyOccluded, fullyInFront);
                if (!fullyOccluded) {
                    visible = true;
                    packed.segIdx = segIdx;
                    packed.strandId = (s.identity.x & 0x00FFFFFFu) |
                                      (s.identity.y > 0u ? 0x80000000u : 0u) |
                                      (fullyInFront ? 0x40000000u : 0u) |
                                      (s.params.y < 0.999 ? 0x20000000u : 0u);
                    packed.screenAB = float4(paJ, pbJ);
                    packed.zRad = float4(za, zb, rA, rB);
                    packed.loHiOp = float3(lo, hi, opacity * p.lodOpacityScale);
                }
            }
        }
    }

    // 2-warp ballot compaction across 64 segments -> launches 0, 1, or 2 full 32-seg Mesh WGs (-35% Mesh WGs under Hi-Z cull).
    uint waveCount = WaveActiveCountBits(visible);
    uint waveOffset = WavePrefixCountBits(visible);
    uint waveBase = 0u;
    if (WaveIsFirstLane() && waveCount > 0u) {
        InterlockedAdd(gsTaskSurviving, waveCount, waveBase);
    }
    uint slot = WaveReadLaneFirst(waveBase) + waveOffset;
    if (visible && slot < kStrandMeshTaskGroupSize) {
        gsMeshPayload.segs[slot] = packed;
    }
    GroupMemoryBarrierWithGroupSync();

    uint surviving = gsTaskSurviving;
    if (lane == 0u) {
        gsMeshPayload.count = surviving;
    }
    GroupMemoryBarrierWithGroupSync();

    uint meshGroups = (surviving + kStrandMeshClusterSize - 1u) / kStrandMeshClusterSize;
    DispatchMesh(meshGroups, 1u, 1u, gsMeshPayload);
}

[shader("mesh")]
[numthreads(32, 1, 1)]
[outputtopology("triangle")]
void strandMeshMain(
    uint3 gid : SV_GroupID,
    uint lane : SV_GroupIndex,
    in payload StrandMeshPayload payload,
    out vertices StrandMeshVertex vertices[128],
    out indices uint3 triangles[64],
    out primitives StrandMeshPrimitive primitives[64])
{
    uint segBase = gid.x * kStrandMeshClusterSize;
    uint remaining = payload.count > segBase ? (payload.count - segBase) : 0u;
    uint count = min(remaining, kStrandMeshClusterSize);
    SetMeshOutputCounts(count * 4u, count * 2u);
    if (lane >= count) {
        return;
    }

    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    PackedMeshSegment seg = payload.segs[segBase + lane];

    float2 paJ = seg.screenAB.xy;
    float2 pbJ = seg.screenAB.zw;
    float2 axis = pbJ - paJ;
    float axisLen2 = max(dot(axis, axis), 1e-12);
    float invAxisLen = rsqrt(axisLen2);
    float2 tangent = axis * invAxisLen;
    float2 perp = float2(-tangent.y, tangent.x);

    // Exact tight capsule bound: coverage > 0 requires dist < r + 0.5.
    // Trim interior joint caps where adjacent segments share endpoints (~60% fewer duplicate joint fragments).
    bool isInterior = (seg.strandId & 0x80000000u) != 0u;
    bool hasNextSeg = (seg.strandId & 0x20000000u) != 0u;
    float halfWA = seg.zRad.z + 0.501;
    float halfWB = seg.zRad.w + 0.501;
    float startExt = isInterior ? min(halfWA, 0.12) : halfWA;
    float endExt = hasNextSeg ? min(halfWB, 0.30) : halfWB;

    float2 c0 = paJ - tangent * startExt - perp * halfWA;
    float2 c1 = paJ - tangent * startExt + perp * halfWA;
    float2 c2 = pbJ + tangent * endExt - perp * halfWB;
    float2 c3 = pbJ + tangent * endExt + perp * halfWB;

    float2 invExt = 1.0 / max(float2(float(p.width), float(p.height)), float2(1.0));
    float2 ndc0 = (c0 * invExt) * 2.0 - 1.0;
    float2 ndc1 = (c1 * invExt) * 2.0 - 1.0;
    float2 ndc2 = (c2 * invExt) * 2.0 - 1.0;
    float2 ndc3 = (c3 * invExt) * 2.0 - 1.0;

    // Conservative front depth for Hardware Early-Z + ZCULL against seeded opaque mannequin depth.
    float zFront = max(min(seg.zRad.x, seg.zRad.y) - 2e-4, max(p.cameraNear, 0.0001));
    float ndcZ = meshViewZToReversedNdcZ(zFront, p);

    float invZa = p.cameraRightTan > 0.0 ? rcp(max(seg.zRad.x, 1e-8)) : seg.zRad.x;
    float invZb = p.cameraRightTan > 0.0 ? rcp(max(seg.zRad.y, 1e-8)) : seg.zRad.y;
    uint packedDInvZOp = (f32tof16(invZb - invZa) & 0xFFFFu) | ((f32tof16(seg.loHiOp.z) & 0xFFFFu) << 16u);
    uint packedRad = (f32tof16(seg.zRad.z) & 0xFFFFu) | ((f32tof16(seg.zRad.w) & 0xFFFFu) << 16u);
    uint lo7 = min(uint(round(saturate(seg.loHiOp.x) * 127.0)), 127u);
    uint hi7 = min(uint(round(saturate(seg.loHiOp.y) * 127.0)), 127u);

    StrandMeshVertex v;
    v.screenAB = seg.screenAB;
    v.meta = uint4(asuint(invZa), packedDInvZOp, packedRad, (seg.segIdx & 0x001FFFFFu) | (hi7 << 21u));

    uint vo = lane * 4u;
    v.position = float4(ndc0, ndcZ, 1.0); vertices[vo + 0u] = v;
    v.position = float4(ndc1, ndcZ, 1.0); vertices[vo + 1u] = v;
    v.position = float4(ndc2, ndcZ, 1.0); vertices[vo + 2u] = v;
    v.position = float4(ndc3, ndcZ, 1.0); vertices[vo + 3u] = v;

    uint primId = (seg.strandId & 0x00FFFFFFu) |
                  (((seg.strandId & 0x40000000u) != 0u ? 1u : 0u) << 24u) |
                  (lo7 << 25u);
    uint to = lane * 2u;
    triangles[to + 0u] = uint3(vo + 0u, vo + 1u, vo + 2u);
    triangles[to + 1u] = uint3(vo + 1u, vo + 3u, vo + 2u);
    primitives[to + 0u].primId = primId;
    primitives[to + 1u].primId = primId;
}

[shader("fragment")]
[earlydepthstencil]
void strandMeshFragmentMain(StrandMeshVertex input, uint primId : SV_PrimitiveID)
{
    if (IsHelperLane()) {
        return;
    }
    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    uint2 px = uint2(input.position.xy);
    if (px.x >= p.width || px.y >= p.height) {
        return;
    }

    float2 pixel = input.position.xy;
    float2 pa = input.screenAB.xy;
    float2 pb = input.screenAB.zw;
    float2 axis = pb - pa;
    float invAxisLen2 = rcp(max(dot(axis, axis), 1e-12));
    float t = saturate(dot(pixel - pa, axis) * invAxisLen2);

    // Pure-ALU capsule rejection BEFORE perspective rcp, sqrt, or opaqueDepth texture fetch (~45-55% culled here).
    float2 offset = pixel - (pa + axis * t);
    float dist2 = dot(offset, offset);
    float rA = f16tof32(input.meta.z & 0xFFFFu);
    float rB = f16tof32(input.meta.z >> 16u);
    float rMaxBound = max(rA, rB) + 0.5;
    if (dist2 >= rMaxBound * rMaxBound) {
        return;
    }

    float invZa = asfloat(input.meta.x);
    float invZb = invZa + f16tof32(input.meta.y & 0xFFFFu);
    float depth;
    float perspectiveT;
    bool needsOpaqueDepthRefine;
    if (p.cameraRightTan > 0.0) {
        float invZ = lerp(invZa, invZb, t);
        depth = rcp(max(invZ, 1e-12));
        perspectiveT = saturate(t * depth * invZb);
        needsOpaqueDepthRefine = (max(invZa, invZb) - invZ) > (5e-5 * invZ * invZ);
    } else {
        depth = lerp(invZa, invZb, t);
        perspectiveT = t;
        needsOpaqueDepthRefine = depth > min(invZa, invZb) + 5e-5;
    }

    float radius = lerp(rA, rB, perspectiveT);
    float dist = sqrt(dist2);
    float segOpacity = f16tof32(input.meta.y >> 16u);
    float coverage = saturate(min(saturate(radius + 0.5 - dist), min(2.0 * radius, 1.0)) * segOpacity);
    if (coverage < 0.008) {
        return;
    }

    // [earlydepthstencil] Hardware Early-Z already proved zFrontSeg - 2e-4 <= opaqueZ, and Min-HiZ bit 24
    // proves the entire segment is strictly in front of all opaque geometry in its tile -> skip opaqueDepth.Load (~90%).
    if (p.hasOpaqueDepth != 0u && (primId & 0x01000000u) == 0u && needsOpaqueDepthRefine) {
        float opaqueZ = meshResolveOpaqueViewZ(p, px);
        if (depth > opaqueZ + 1e-4) {
            return;
        }
    }

    // Single LDG.E.64 load of interleaved {headWord(count7|node25), minDepth24}: zero pxCount atomic.
    uint pixelTotal = p.width * p.height;
    uint pixelIdx = px.y * p.width + px.x;
    uint headBase = pixelIdx * 2u;
    uint shardMetaBase = 2u * pixelTotal;
    uint depth24 = (asuint(max(depth, 0.0)) >> 8u) & 0x00FFFFFFu;
    uint2 headPair = resolveUniform(p.ppllHeads.resource).Load2(p.ppllHeads.byteOffset + headBase * 4u);
    uint curHeadWord = headPair.x;
    uint curMinDepth24 = headPair.y;
    uint curPxCount = curHeadWord >> 25u;
    if (depth24 < curMinDepth24) {
        meshAtomicMin(p.ppllHeads, headBase + 1u, depth24);
    } else if (curMinDepth24 != 0x00FFFFFFu) {
        // Distant/full-body strands are sub-pixel (coverage ~0.04-0.15): preserve deeper overlapping
        // fragments so ResolvePpll can close exact Beer-Lambert optical depth without background bleed,
        // while keeping closeup strands (coverage >= 0.35) on the exact fast 8/12/18 reject budget.
        float thinT = saturate((0.35 - coverage) * 4.0);
        uint cLim0 = uint(lerp(8.0, 36.0, thinT));
        if (curPxCount >= cLim0) {
            float frontZ = asfloat(curMinDepth24 << 8u);
            float zLim0 = lerp(0.009, 0.140, thinT);
            if (depth > frontZ + zLim0) {
                return;
            }
            uint cLim1 = uint(lerp(12.0, 56.0, thinT));
            float zLim1 = lerp(0.0035, 0.045, thinT);
            if (curPxCount >= cLim1 && depth > frontZ + zLim1) {
                return;
            }
            uint cLim2 = uint(lerp(18.0, 72.0, thinT));
            if (curPxCount >= cLim2 && depth24 >= curMinDepth24) {
                return;
            }
        }
    }

    float lo = float(primId >> 25u) * (1.0 / 127.0);
    float hi = float((input.meta.w >> 21u) & 0x7Fu) * (1.0 / 127.0);
    float hitU = lerp(lo, hi, perspectiveT);
    float2 ortho = float2(-axis.y, axis.x) * sqrt(invAxisLen2);
    float center = -dot(offset, ortho);
    float2 hRange = clamp((center + float2(-0.5, 0.5)) / max(radius, 1e-8), -1.0, 1.0);

    // 128-shard wave-coalesced allocation on 16x16 blocks: balances MeshRaster wave-coalescing with ResolvePpll L2 locality.
    uint shard = ((px.x >> 4u) ^ ((px.y >> 4u) * 17u)) & (kStrandPpllShardCount - 1u);
    uint localIdx = 0u;
    bool allocDone = false;
    while (!allocDone) {
        uint activeShard = WaveReadLaneFirst(shard);
        if (shard == activeShard) {
            uint waveCount = WaveActiveCountBits(true);
            uint waveOffset = WavePrefixCountBits(true);
            uint waveBase = 0u;
            if (WaveIsFirstLane()) {
                meshAtomicAdd(p.ppllHeads, shardMetaBase + activeShard * kStrandPpllShardStride, waveCount, waveBase);
            }
            localIdx = WaveReadLaneFirst(waveBase) + waveOffset;
            allocDone = true;
        }
    }

    if (localIdx >= p.shardCapacity) {
        uint dummy;
        if (WaveIsFirstLane()) {
            meshAtomicAdd(p.ppllHeads, shardMetaBase + kStrandPpllShardCount * kStrandPpllShardStride, 1u, dummy);
        }
        return;
    }

    uint nodeIdx = shard * p.shardCapacity + localIdx;
    uint nextPxCount = min(curPxCount + 1u, 127u);
    uint newHeadWord = (nextPxCount << 25u) | (nodeIdx & 0x01FFFFFFu);
    uint prevHeadWord;
    meshAtomicExchange(p.ppllHeads, headBase + 0u, newHeadWord, prevHeadWord);
    uint prevHead = prevHeadWord & 0x01FFFFFFu;

    StrandPpllNode node = meshPackPpllNode(
        input.meta.w & 0x001FFFFFu,
        primId & 0x00FFFFFFu,
        hitU,
        coverage,
        hRange,
        depth,
        prevHead);
    p.ppllNodes.store(nodeIdx, node);
}

uint meshSelectTailDepth24(uint layerDepth24[8], uint cap)
{
    if (cap == 8u) {
        return layerDepth24[7];
    }
    uint tail = layerDepth24[7];
    [unroll] for (uint k = 0u; k < 8u; ++k) {
        if (k + 1u == cap) {
            tail = layerDepth24[k];
        }
    }
    return tail;
}

// ============================================================================
// Pass 4: Fast Zero-Spill Wave32 FP24-Integer Resolve of 16B PPLL
// ============================================================================
[shader("compute")]
[numthreads(8, 4, 1)]
void strandMeshResolvePpllMain(uint3 tid : SV_DispatchThreadID)
{
    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    uint2 px = tid.xy;
    bool inBounds = px.x < p.width && px.y < p.height;
    uint pixelIdx = inBounds ? (px.y * p.width + px.x) : 0u;
    uint head = inBounds ? (p.ppllHeads.load(pixelIdx * 2u) & 0x01FFFFFFu) : kStrandPpllNull;
    if (WaveActiveAllTrue(head == kStrandPpllNull)) {
        if (inBounds) {
            resolveUniform(p.counts)[px] = uint4(0u, 0u, 0u, p.historyValid);
            if (p.exportFrontPosition != 0u) {
                resolveUniform(p.frontPosition)[px] = float4(0.0, 0.0, 0.0, 0.0);
            }
            if (p.exportStrandDepth != 0u) {
                resolveUniform(p.strandDepth)[px] = 0.0;
            }
        }
        return;
    }
    if (!inBounds) {
        return;
    }
    if (head == kStrandPpllNull) {
        resolveUniform(p.counts)[px] = uint4(0u, 0u, 0u, p.historyValid);
        if (p.exportFrontPosition != 0u) {
            resolveUniform(p.frontPosition)[px] = float4(0.0, 0.0, 0.0, 0.0);
        }
        if (p.exportStrandDepth != 0u) {
            resolveUniform(p.strandDepth)[px] = 0.0;
        }
        return;
    }

    uint cap = min(p.capacity, 8u);
    uint maxNodes = max(p.maxResolveNodes, cap);

    uint layerW0[8];      // seg21 | cov11
    uint layerU7H[8];     // u7[6:0] | hMin8[15:8] | hMax8[23:16]
    uint layerDepth24[8]; // monotonic FP24 uint
    uint layerStrand[8];  // strandId24
    [unroll] for (uint k = 0u; k < 8u; ++k) {
        layerW0[k] = 0u;
        layerU7H[k] = 0u;
        layerDepth24[k] = 0x00FFFFFFu;
        layerStrand[k] = 0xFFFFFFFFu;
    }

    uint retained = 0u;
    uint overflow = 0u;
    uint candidateCount = 0u;
    uint tailDepth24 = 0x00FFFFFFu;
    float tailTransmittance = 1.0;
    uint lastDropStrand = 0xFFFFFFFFu;

    uint curr = head;
    for (uint iter = 0u; iter < maxNodes && curr != kStrandPpllNull; ++iter) {
        StrandPpllNode node = p.ppllNodes.load(curr);
        curr = node.w1 & 0x01FFFFFFu;
        ++candidateCount;

        uint depth24 = node.w2 & 0x00FFFFFFu;
        uint strandId = node.w3 & 0x00FFFFFFu;
        // Fast integer early-out BEFORE Joint-Union or sorting when layer buffer is full,
        // accumulating exact Beer-Lambert tail transmittance for distant sub-pixel strand crowds.
        if (retained == cap && depth24 >= tailDepth24) {
            ++overflow;
            if (strandId != lastDropStrand) {
                bool inKept = false;
                [unroll] for (uint k = 0u; k < 8u; ++k) {
                    if (k < cap && layerStrand[k] == strandId) {
                        inKept = true;
                    }
                }
                if (!inKept) {
                    float dropCov = float(node.w0 >> 21u) * (1.0 / 2047.0);
                    tailTransmittance *= (1.0 - dropCov);
                    lastDropStrand = strandId;
                }
            }
            continue;
        }

        uint cov11 = node.w0 >> 21u;
        uint packedU7H = (node.w1 >> 25u) | ((node.w2 >> 24u) << 8u) | ((node.w3 >> 24u) << 16u);

        // Joint Union: merge hits belonging to the same strand (100% static register scan).
        bool merged = false;
        int depthDeltaDir = 0; // -1: moved closer (bubble left), +1: moved farther (bubble right)
        [unroll] for (uint k = 0u; k < 8u; ++k) {
            if (layerStrand[k] == strandId) {
                uint existCov11 = layerW0[k] >> 21u;
                if (cov11 > existCov11 || (cov11 == existCov11 && depth24 < layerDepth24[k])) {
                    uint oldDepth = layerDepth24[k];
                    layerW0[k] = node.w0;
                    layerU7H[k] = packedU7H;
                    layerDepth24[k] = depth24;
                    depthDeltaDir = (depth24 < oldDepth) ? -1 : ((depth24 > oldDepth) ? 1 : 0);
                }
                merged = true;
            }
        }
        if (merged) {
            if (depthDeltaDir > 0) {
                [unroll] for (uint k = 0u; k < 7u; ++k) {
                    if (layerDepth24[k + 1u] < layerDepth24[k]) {
                        uint t0 = layerW0[k]; layerW0[k] = layerW0[k + 1u]; layerW0[k + 1u] = t0;
                        uint t1 = layerU7H[k]; layerU7H[k] = layerU7H[k + 1u]; layerU7H[k + 1u] = t1;
                        uint t2 = layerDepth24[k]; layerDepth24[k] = layerDepth24[k + 1u]; layerDepth24[k + 1u] = t2;
                        uint t3 = layerStrand[k]; layerStrand[k] = layerStrand[k + 1u]; layerStrand[k + 1u] = t3;
                    }
                }
                tailDepth24 = meshSelectTailDepth24(layerDepth24, cap);
            } else if (depthDeltaDir < 0) {
                [unroll] for (int k = 6; k >= 0; --k) {
                    if (layerDepth24[k + 1] < layerDepth24[k]) {
                        uint t0 = layerW0[k]; layerW0[k] = layerW0[k + 1]; layerW0[k + 1] = t0;
                        uint t1 = layerU7H[k]; layerU7H[k] = layerU7H[k + 1]; layerU7H[k + 1] = t1;
                        uint t2 = layerDepth24[k]; layerDepth24[k] = layerDepth24[k + 1]; layerDepth24[k + 1] = t2;
                        uint t3 = layerStrand[k]; layerStrand[k] = layerStrand[k + 1]; layerStrand[k + 1] = t3;
                    }
                }
                tailDepth24 = meshSelectTailDepth24(layerDepth24, cap);
            }
            continue;
        }

        bool evictingTail = (retained == cap);
        if (evictingTail) {
            ++overflow;
        } else {
            ++retained;
        }

        uint insW0 = node.w0;
        uint insU7H = packedU7H;
        uint insDepth = depth24;
        uint insStrand = strandId;
        [unroll] for (uint k = 0u; k < 8u; ++k) {
            if (k < cap && insDepth < layerDepth24[k]) {
                uint t0 = layerW0[k]; layerW0[k] = insW0; insW0 = t0;
                uint t1 = layerU7H[k]; layerU7H[k] = insU7H; insU7H = t1;
                uint t2 = layerDepth24[k]; layerDepth24[k] = insDepth; insDepth = t2;
                uint t3 = layerStrand[k]; layerStrand[k] = insStrand; insStrand = t3;
            }
        }
        if (evictingTail && insStrand != 0xFFFFFFFFu && insStrand != lastDropStrand) {
            float evictCov = float(insW0 >> 21u) * (1.0 / 2047.0);
            tailTransmittance *= (1.0 - evictCov);
            lastDropStrand = insStrand;
        }
        if (retained == cap) {
            tailDepth24 = meshSelectTailDepth24(layerDepth24, cap);
        }
    }
    if (curr != kStrandPpllNull) {
        ++overflow;
    }

    // Fold exact Beer-Lambert optical closure of overflowed deeper strands into the deepest kept layer.
    // Leaves closeup/flyaway pixels (overflow == 0) bit-for-bit untouched while eliminating distant grey bleed.
    if (retained == cap && cap > 0u && tailTransmittance < 0.999) {
        [unroll] for (uint k = 0u; k < 8u; ++k) {
            if (k + 1u == cap) {
                float tailCov = float(layerW0[k] >> 21u) * (1.0 / 2047.0);
                float closedCov = saturate(1.0 - (1.0 - tailCov) * tailTransmittance);
                uint closedCov11 = min(uint(round(closedCov * 2047.0)), 2047u);
                layerW0[k] = (layerW0[k] & 0x001FFFFFu) | (closedCov11 << 21u);
            }
        }
    }

    uint pixelTotal = p.width * p.height;
    [unroll] for (uint i = 0u; i < 8u; ++i) {
        if (i < retained) {
            uint w0 = layerW0[i];
            uint u7h = layerU7H[i];
            StrandVisibilityRecord rec;
            rec.segment = w0 & 0x001FFFFFu;
            rec.uCoverage = meshPackUCoverageFromCompact(u7h & 0x7Fu, w0 >> 21u);
            rec.hRange = meshPackHRangeFromCompact((u7h >> 8u) & 0xFFu, (u7h >> 16u) & 0xFFu);
            rec.depth = asfloat(layerDepth24[i] << 8u);
            p.records.store(i * pixelTotal + pixelIdx, rec);
        }
    }
    resolveUniform(p.counts)[px] = uint4(retained, overflow, candidateCount, p.historyValid);
    if (p.exportFrontPosition != 0u) {
        float4 frontPos = float4(0.0, 0.0, 0.0, 0.0);
        if (retained > 0u) {
            StrandFrame f = p.frame.load(0);
            uint seg0 = layerW0[0] & 0x001FFFFFu;
            float u0 = float(layerU7H[0] & 0x7Fu) * (1.0 / 127.0);
            StrandSegmentHot s0 = p.segmentsHot.load(seg0);
            float3 a0 = meshStrandPosition(s0.a.xyz, s0.params.x, f.phase, f.amplitude);
            float3 b0 = meshStrandPosition(s0.b.xyz, s0.params.y, f.phase, f.amplitude);
            frontPos = float4(lerp(a0, b0, u0), 1.0);
        }
        resolveUniform(p.frontPosition)[px] = frontPos;
    }
    if (p.exportStrandDepth != 0u) {
        float strandDevZ = 0.0;
        if (retained > 0u) {
            float trans = 1.0;
            float chosenDepth = asfloat(layerDepth24[0] << 8u);
            bool foundDominant = false;
            [unroll] for (uint i = 0u; i < 8u; ++i) {
                if (i < retained) {
                    float cov = f16tof32(f32tof16(float(layerW0[i] >> 21u) * (1.0 / 2047.0)));
                    float prevAlpha = 1.0 - trans;
                    trans *= (1.0 - cov);
                    float newAlpha = 1.0 - trans;
                    if (!foundDominant && prevAlpha < 0.25 && newAlpha >= 0.25) {
                        chosenDepth = asfloat(layerDepth24[i] << 8u);
                        foundDominant = true;
                    }
                }
            }
            float hairAlpha = saturate(1.0 - trans);
            if (hairAlpha >= p.strandDepthOpacityThreshold) {
                strandDevZ = meshViewZToReversedNdcZ(chosenDepth, p);
            }
        }
        resolveUniform(p.strandDepth)[px] = strandDevZ;
    }
}
