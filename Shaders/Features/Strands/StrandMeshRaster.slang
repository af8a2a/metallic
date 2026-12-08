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

uint2 meshHiZDim(uint width, uint height, uint mip)
{
    uint2 d = max(uint2((width + 3u) / 4u, (height + 3u) / 4u), uint2(1u));
    [unroll] for (uint i = 0u; i < 6u; ++i) {
        if (i < mip) {
            d = max((d + 1u) >> 1u, uint2(1u));
        }
    }
    return d;
}

uint meshHiZOffset(uint width, uint height, uint mip)
{
    uint off = 0u;
    uint2 d = max(uint2((width + 3u) / 4u, (height + 3u) / 4u), uint2(1u));
    [unroll] for (uint i = 0u; i < 6u; ++i) {
        if (i < mip) {
            off += d.x * d.y;
            d = max((d + 1u) >> 1u, uint2(1u));
        }
    }
    return off;
}

bool meshHiZOccluded(StrandMeshRasterParams p, StrandFrame f, float2 bmin, float2 bmax, float segMinZ)
{
    if (p.hasOpaqueHiZ == 0u) { return false; }
    float2 cmin = clamp(bmin, float2(0.0), float2(float(f.width - 1u), float(f.height - 1u)));
    float2 cmax = clamp(bmax, float2(0.0), float2(float(f.width - 1u), float(f.height - 1u)));
    float span = max(cmax.x - cmin.x, cmax.y - cmin.y);
    uint mip = 0u;
    if (span > 64.0) { mip = 5u; }
    else if (span > 32.0) { mip = 4u; }
    else if (span > 16.0) { mip = 3u; }
    else if (span > 8.0) { mip = 2u; }
    else if (span > 4.0) { mip = 1u; }
    uint shift = 2u + mip;
    uint2 dim = meshHiZDim(f.width, f.height, mip);
    uint2 tMin = min(uint2(cmin) >> shift, dim - 1u);
    uint2 tMax = min(uint2(cmax) >> shift, dim - 1u);
    if ((tMax.x - tMin.x) > 3u || (tMax.y - tMin.y) > 3u) {
        return false;
    }
    uint baseOff = meshHiZOffset(f.width, f.height, mip);
    float maxOpaqueZ = 0.0;
    for (uint cy = tMin.y; cy <= tMax.y; ++cy) {
        for (uint cx = tMin.x; cx <= tMax.x; ++cx) {
            maxOpaqueZ = max(maxOpaqueZ, p.opaqueHiZ.load(baseOff + cy * dim.x + cx));
        }
    }
    return segMinZ > maxOpaqueZ + 1e-4;
}

float meshResolveOpaqueViewZ(StrandMeshRasterParams p, StrandFrame f, uint2 pixel)
{
    float farZ = f.camera.forwardFar.w;
    if (p.hasOpaqueDepth == 0u) { return farZ; }
    float rawDepth = resolveUniform(p.opaqueDepth).Load(int3(pixel, 0)).x;
    if (p.opaqueDepthMode == 0u) {
        return rawDepth;
    }
    if (rawDepth <= 0.0) { return farZ; }
    float nearZ = max(f.camera.eyeNear.w, 0.0001);
    float clampedFar = max(farZ, nearZ + 0.0001);
    return f.camera.rightTan.w <= 0.0
        ? (clampedFar - rawDepth * (clampedFar - nearZ))
        : (nearZ * clampedFar / max(nearZ + rawDepth * (clampedFar - nearZ), 1e-8));
}

float3 meshProjectToDomView(float3 pWS, StrandDomView v)
{
    float3 rel = pWS - v.originSlab.xyz;
    float x = dot(rel, v.rightHalfX.xyz) / max(v.rightHalfX.w, 1e-6);
    float y = dot(rel, v.upHalfY.xyz) / max(v.upHalfY.w, 1e-6);
    float z = dot(rel, v.fwdHalfZ.xyz);
    return float3(x * 0.5 + 0.5, y * 0.5 + 0.5, z);
}

uint meshPackUCoverage(float u, float coverage)
{
    uint u16 = uint(round(saturate(u) * 65535.0));
    uint cov16 = f32tof16(saturate(coverage)) & 0xffffu;
    return u16 | (cov16 << 16u);
}

float meshUnpackCoverage(uint packed)
{
    return f16tof32(packed >> 16u);
}

uint meshPackHRange(float2 hRange)
{
    uint lo = uint(int(round(clamp(hRange.x, -1.0, 1.0) * 32767.0)) + 32767);
    uint hi = uint(int(round(clamp(hRange.y, -1.0, 1.0) * 32767.0)) + 32767);
    return (lo & 0xffffu) | ((hi & 0xffffu) << 16u);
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
    float zaRaw = dot(a - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz);
    float zbRaw = dot(b - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz);
    float dz = zbRaw - zaRaw;
    if (abs(dz) < 1e-12) {
        if (zaRaw < f.camera.eyeNear.w || zaRaw > f.camera.forwardFar.w) { return false; }
    } else {
        float t0 = (f.camera.eyeNear.w - zaRaw) / dz;
        float t1 = (f.camera.forwardFar.w - zaRaw) / dz;
        lo = max(0.0, min(t0, t1));
        hi = min(1.0, max(t0, t1));
        if (lo > hi) { return false; }
    }

    float3 p0 = meshStrandProject(lerp(a, b, lo), f.camera, uint2(f.width, f.height));
    float3 p1 = meshStrandProject(lerp(a, b, hi), f.camera, uint2(f.width, f.height));
    pa = p0.xy;
    pb = p1.xy;
    za = p0.z;
    zb = p1.z;

    float lodRadScale = max(f.lodParams.x, 1.0);
    float scale0 = f.camera.rightTan.w > 0.0 ? max(za, f.camera.eyeNear.w) * f.camera.rightTan.w : -f.camera.rightTan.w;
    float scale1 = f.camera.rightTan.w > 0.0 ? max(zb, f.camera.eyeNear.w) * f.camera.rightTan.w : -f.camera.rightTan.w;
    rA = lerp(s.a.w, s.b.w, lo) * lodRadScale * float(f.height) * 0.5 / max(scale0, 1e-8);
    rB = lerp(s.a.w, s.b.w, hi) * lodRadScale * float(f.height) * 0.5 / max(scale1, 1e-8);
    return true;
}

// ============================================================================
// Pass 1: Clear PPLL heads/counters and Multi-Light DOM Atlas
// ============================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void strandMeshClearMain(uint3 tid : SV_DispatchThreadID)
{
    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    StrandFrame f = p.frame.load(0);
    uint idx = tid.x;
    uint pixelTotal = f.width * f.height;
    if (idx < pixelTotal) {
        p.ppllHeads.store(idx, kStrandPpllNull);
    } else if (idx == pixelTotal || idx == pixelTotal + 1u) {
        p.ppllHeads.store(idx, 0u);
    }

    uint domViews = min(f.domViewCount, kStrandMaxDomViews);
    uint domPixels = f.domResolution * f.domResolution * max(domViews, 1u);
    if (idx < domPixels) {
        p.domDepth.store(idx, 0xffffffffu);
        p.domOpacity.store(idx, uint4(0u));
    }
}

// ============================================================================
// Pass 2: Multi-Light DOM Atlas (all active views 0..domViewCount-1)
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void strandMeshDomDepthMain(uint3 tid : SV_DispatchThreadID)
{
    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    StrandFrame f = p.frame.load(0);
    uint segIdx = tid.x;
    uint viewIdx = tid.y;
    uint domViews = min(f.domViewCount, kStrandMaxDomViews);
    if (f.hasDom == 0u || segIdx >= f.segmentCount || viewIdx >= domViews) { return; }

    StrandSegmentHot s = p.segmentsHot.load(segIdx);
    float opacity = s.params.z * smoothstep(s.params.w, s.params.w + 0.03125, f.density);
    if (opacity <= 0.0) { return; }

    float3 a = meshStrandPosition(s.a.xyz, s.params.x, f.phase, f.amplitude);
    float3 b = meshStrandPosition(s.b.xyz, s.params.y, f.phase, f.amplitude);
    StrandDomView dv = f.domViews[viewIdx];
    float3 da = meshProjectToDomView(a, dv);
    float3 db = meshProjectToDomView(b, dv);
    float domResF = float(f.domResolution);
    float2 ga = da.xy * domResF;
    float2 gb = db.xy * domResF;
    float2 domMin = min(ga, gb);
    float2 domMax = max(ga, gb);
    if (domMax.x < 0.0 || domMax.y < 0.0 || domMin.x >= domResF || domMin.y >= domResF) { return; }

    uint sliceOff = viewIdx * (f.domResolution * f.domResolution);
    float segPixLen = length(gb - ga);
    uint steps = clamp(uint(ceil(segPixLen)) + 1u, 1u, 32u);
    uint lastCellIdx = 0xffffffffu;
    for (uint k = 0u; k < steps; ++k) {
        float frac = steps > 1u ? float(k) / float(steps - 1u) : 0.5;
        float2 gp = lerp(ga, gb, frac);
        if (gp.x >= 0.0 && gp.y >= 0.0 && gp.x < domResF && gp.y < domResF) {
            uint2 cell = uint2(gp);
            uint cellIdx = sliceOff + cell.y * f.domResolution + cell.x;
            float z = lerp(da.z, db.z, frac);
            uint zBits = meshFloatToOrderedUint(z);
            if (cellIdx != lastCellIdx || zBits < p.domDepth.load(cellIdx)) {
                lastCellIdx = cellIdx;
                if (zBits < p.domDepth.load(cellIdx)) {
                    meshAtomicMin(p.domDepth, cellIdx, zBits);
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void strandMeshDomOpacityMain(uint3 tid : SV_DispatchThreadID)
{
    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    StrandFrame f = p.frame.load(0);
    uint segIdx = tid.x;
    uint viewIdx = tid.y;
    uint domViews = min(f.domViewCount, kStrandMaxDomViews);
    if (f.hasDom == 0u || segIdx >= f.segmentCount || viewIdx >= domViews) { return; }

    StrandSegmentHot s = p.segmentsHot.load(segIdx);
    float opacity = s.params.z * smoothstep(s.params.w, s.params.w + 0.03125, f.density);
    if (opacity <= 0.0) { return; }

    float3 a = meshStrandPosition(s.a.xyz, s.params.x, f.phase, f.amplitude);
    float3 b = meshStrandPosition(s.b.xyz, s.params.y, f.phase, f.amplitude);
    StrandDomView dv = f.domViews[viewIdx];
    float3 da = meshProjectToDomView(a, dv);
    float3 db = meshProjectToDomView(b, dv);
    float domResF = float(f.domResolution);
    float2 ga = da.xy * domResF;
    float2 gb = db.xy * domResF;
    float2 domMin = min(ga, gb);
    float2 domMax = max(ga, gb);
    if (domMax.x < 0.0 || domMax.y < 0.0 || domMin.x >= domResF || domMin.y >= domResF) { return; }

    uint sliceOff = viewIdx * (f.domResolution * f.domResolution);
    float segPixLen = length(gb - ga);
    uint steps = clamp(uint(ceil(segPixLen)) + 1u, 1u, 32u);
    float texelWorldSize = (2.0 * max(dv.rightHalfX.w, dv.upHalfY.w)) / max(domResF, 1.0);
    float dzSlab = max(dv.originSlab.w, 1e-4);
    float domOpacityVal = opacity * max(f.lodParams.z, 1.0);
    for (uint k = 0u; k < steps; ++k) {
        float frac = steps > 1u ? float(k) / float(steps - 1u) : 0.5;
        float2 gp = lerp(ga, gb, frac);
        if (gp.x >= 0.0 && gp.y >= 0.0 && gp.x < domResF && gp.y < domResF) {
            uint2 cell = uint2(gp);
            uint cellIdx = sliceOff + cell.y * f.domResolution + cell.x;
            uint frontBits = p.domDepth.load(cellIdx);
            if (frontBits == 0xffffffffu) { continue; }
            float zFront = meshOrderedUintToFloat(frontBits);
            float z = lerp(da.z, db.z, frac);
            float dz = max(z - zFront, 0.0);
            float radiusWS = lerp(s.a.w, s.b.w, frac);
            float coverage = saturate((2.0 * radiusWS) / max(texelWorldSize, 1e-6)) * domOpacityVal;
            uint fixedWeight = max(1u, uint(round(coverage * 1024.0)));
            uint layer = 3u;
            if (dz < dzSlab) { layer = 0u; }
            else if (dz < 2.0 * dzSlab) { layer = 1u; }
            else if (dz < 4.0 * dzSlab) { layer = 2u; }
            meshAtomicAddUInt4Lane(p.domOpacity, cellIdx, layer, fixedWeight);
        }
    }
}

// ============================================================================
// Pass 3: Task + Mesh + Fragment Hardware Rasterization into PPLL
// ============================================================================
struct StrandMeshPayload
{
    uint count;
    uint segIndices[kStrandMeshClusterSize];
};

struct StrandMeshVertex
{
    float4 position : SV_Position;
    [vk::location(0)] nointerpolation uint2 segStrandId : TEXCOORD0; // x: segIdx, y: strandId
    [vk::location(1)] nointerpolation float4 screenAB : TEXCOORD1;  // pa.xy, pb.xy (unjittered screen coords)
    [vk::location(2)] nointerpolation float4 zLoHi : TEXCOORD2;     // za, zb, lo, hi
    [vk::location(3)] nointerpolation float4 radOp : TEXCOORD3;     // rawRadiusA, rawRadiusB, opacity, lodRadiusScale
};

groupshared StrandMeshPayload gsMeshPayload;

[shader("amplification")]
[numthreads(32, 1, 1)]
void strandMeshTaskMain(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    StrandFrame f = p.frame.load(0);

    if (lane == 0u) {
        gsMeshPayload.count = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint segIdx = gid.x * kStrandMeshClusterSize + lane;
    bool visible = false;
    if (segIdx < f.segmentCount) {
        StrandSegmentHot s = p.segmentsHot.load(segIdx);
        float2 pa, pb;
        float za, zb, lo, hi, rA, rB, opacity;
        if (meshProjectClippedSegment(s, f, pa, pb, za, zb, lo, hi, rA, rB, opacity)) {
            float2 paJ = pa - f.jitter.xy;
            float2 pbJ = pb - f.jitter.xy;
            float pad = max(rA, rB) + 1.0;
            float2 bmin = min(paJ, pbJ) - pad;
            float2 bmax = max(paJ, pbJ) + pad;
            if (bmax.x >= 0.0 && bmax.y >= 0.0 && bmin.x < float(f.width) && bmin.y < float(f.height)) {
                if (!meshHiZOccluded(p, f, bmin, bmax, min(za, zb))) {
                    visible = true;
                }
            }
        }
    }

    if (visible) {
        uint slot;
        InterlockedAdd(gsMeshPayload.count, 1u, slot);
        if (slot < kStrandMeshClusterSize) {
            gsMeshPayload.segIndices[slot] = segIdx;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint surviving = min(gsMeshPayload.count, kStrandMeshClusterSize);
    uint meshGroups = (surviving + 15u) >> 4u; // 0, 1, or 2 mesh groups of <=16 segments (<=64 verts / 32 tris)
    DispatchMesh(meshGroups, 1u, 1u, gsMeshPayload);
}

[shader("mesh")]
[numthreads(16, 1, 1)]
[outputtopology("triangle")]
void strandMeshMain(
    uint3 gid : SV_GroupID,
    uint lane : SV_GroupIndex,
    in payload StrandMeshPayload payload,
    out vertices StrandMeshVertex vertices[64],
    out indices uint3 triangles[32])
{
    uint base = gid.x * 16u;
    uint total = min(payload.count, kStrandMeshClusterSize);
    uint count = total > base ? min(total - base, 16u) : 0u;
    SetMeshOutputCounts(count * 4u, count * 2u);
    if (lane >= count) {
        return;
    }

    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    StrandFrame f = p.frame.load(0);
    uint segIdx = payload.segIndices[base + lane];
    StrandSegmentHot s = p.segmentsHot.load(segIdx);

    float2 pa, pb;
    float za, zb, lo, hi, rA, rB, opacity;
    bool ok = meshProjectClippedSegment(s, f, pa, pb, za, zb, lo, hi, rA, rB, opacity);

    float2 paJ = pa - f.jitter.xy;
    float2 pbJ = pb - f.jitter.xy;
    float2 delta = pbJ - paJ;
    float2 tangent = meshSafeNormalize2D(delta, float2(1.0, 0.0));
    float2 perp = float2(-tangent.y, tangent.x);
    // Tight capsule bound: coverage > 0 requires dist < r + 0.5; clamp >= 0.65 so sub-pixel hair is >= 1.3px wide.
    float halfWA = max(rA + 0.55, 0.65);
    float halfWB = max(rB + 0.55, 0.65);

    float2 c0 = paJ - tangent * halfWA - perp * halfWA;
    float2 c1 = paJ - tangent * halfWA + perp * halfWA;
    float2 c2 = pbJ + tangent * halfWB - perp * halfWB;
    float2 c3 = pbJ + tangent * halfWB + perp * halfWB;

    float2 invExt = 1.0 / max(float2(float(f.width), float(f.height)), float2(1.0));
    float2 ndc0 = ok ? ((c0 * invExt) * 2.0 - 1.0) : float2(-2.0, -2.0);
    float2 ndc1 = ok ? ((c1 * invExt) * 2.0 - 1.0) : float2(-2.0, -2.0);
    float2 ndc2 = ok ? ((c2 * invExt) * 2.0 - 1.0) : float2(-2.0, -2.0);
    float2 ndc3 = ok ? ((c3 * invExt) * 2.0 - 1.0) : float2(-2.0, -2.0);

    StrandMeshVertex vBase;
    vBase.segStrandId = uint2(segIdx, s.identity.x);
    vBase.screenAB = float4(pa, pb);
    vBase.zLoHi = float4(za, zb, lo, hi);
    vBase.radOp = float4(s.a.w, s.b.w, opacity, max(f.lodParams.x, 1.0));

    uint vo = lane * 4u;
    vertices[vo + 0u] = vBase;
    vertices[vo + 0u].position = float4(ndc0, 0.5, 1.0);
    vertices[vo + 1u] = vBase;
    vertices[vo + 1u].position = float4(ndc1, 0.5, 1.0);
    vertices[vo + 2u] = vBase;
    vertices[vo + 2u].position = float4(ndc2, 0.5, 1.0);
    vertices[vo + 3u] = vBase;
    vertices[vo + 3u].position = float4(ndc3, 0.5, 1.0);

    uint to = lane * 2u;
    triangles[to + 0u] = uint3(vo + 0u, vo + 1u, vo + 2u);
    triangles[to + 1u] = uint3(vo + 1u, vo + 3u, vo + 2u);
}

[shader("fragment")]
void strandMeshFragmentMain(StrandMeshVertex input)
{
    if (IsHelperLane()) {
        return;
    }
    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    StrandFrame f = p.frame.load(0);
    uint2 px = uint2(input.position.xy);
    if (px.x >= f.width || px.y >= f.height) {
        return;
    }

    float2 pixel = input.position.xy + f.jitter.xy;
    float2 pa = input.screenAB.xy;
    float2 pb = input.screenAB.zw;
    float za = input.zLoHi.x;
    float zb = input.zLoHi.y;
    float lo = input.zLoHi.z;
    float hi = input.zLoHi.w;

    float2 axis = pb - pa;
    float t = saturate(dot(pixel - pa, axis) / max(dot(axis, axis), 1e-12));
    float perspectiveT = f.camera.rightTan.w > 0.0
        ? (t / max(zb, 1e-8)) / max((1.0 - t) / max(za, 1e-8) + t / max(zb, 1e-8), 1e-12)
        : t;
    float hitU = lerp(lo, hi, perspectiveT);
    float depth = lerp(za, zb, perspectiveT);

    // Early opaque depth reject before allocating a PPLL node.
    if (p.hasOpaqueDepth != 0u) {
        float opaqueZ = meshResolveOpaqueViewZ(p, f, px);
        if (depth > opaqueZ + 1e-4) {
            return;
        }
    }

    float scale = f.camera.rightTan.w > 0.0 ? depth * f.camera.rightTan.w : -f.camera.rightTan.w;
    float radius = lerp(input.radOp.x, input.radOp.y, hitU) * input.radOp.w * float(f.height) * 0.5 / max(scale, 1e-8);
    float2 offset = pixel - lerp(pa, pb, t);
    float lodOpacityScale = max(f.lodParams.y, 1.0);
    float coverage = saturate(min(saturate(radius + 0.5 - length(offset)), min(2.0 * radius, 1.0)) *
                              input.radOp.z * lodOpacityScale);
    if (coverage <= 0.0) {
        return;
    }

    float2 ortho = meshSafeNormalize2D(float2(-axis.y, axis.x), float2(1.0, 0.0));
    float center = -dot(offset, ortho);
    float2 hRange = clamp((center + float2(-0.5, 0.5)) / max(radius, 1e-8), -1.0, 1.0);

    uint pixelTotal = f.width * f.height;
    uint waveCount = WaveActiveCountBits(true);
    uint waveOffset = WavePrefixCountBits(true);
    uint waveBase = 0u;
    if (WaveIsFirstLane()) {
        meshAtomicAdd(p.ppllHeads, pixelTotal, waveCount, waveBase);
    }
    uint nodeIdx = WaveReadLaneFirst(waveBase) + waveOffset;
    if (nodeIdx >= p.maxPpllNodes) {
        uint dummy;
        if (WaveIsFirstLane()) {
            meshAtomicAdd(p.ppllHeads, pixelTotal + 1u, waveCount, dummy);
        }
        return;
    }

    uint pixelIdx = px.y * f.width + px.x;
    uint prevHead;
    meshAtomicExchange(p.ppllHeads, pixelIdx, nodeIdx, prevHead);

    StrandPpllNode node;
    node.segment = input.segStrandId.x;
    node.strandId = input.segStrandId.y;
    node.uCoverage = meshPackUCoverage(hitU, coverage);
    node.hRange = meshPackHRange(hRange);
    node.depth = depth;
    node.next = prevHead;
    p.ppllNodes.store(nodeIdx, node);
}

// ============================================================================
// Pass 4: Resolve Per-Pixel Linked List into sorted bounded StrandVisibilityRecord[capacity]
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void strandMeshResolvePpllMain(uint3 tid : SV_DispatchThreadID)
{
    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    StrandFrame f = p.frame.load(0);
    uint2 px = tid.xy;
    if (px.x >= f.width || px.y >= f.height) {
        return;
    }

    uint pixelIdx = px.y * f.width + px.x;
    uint head = p.ppllHeads.load(pixelIdx);
    if (head == kStrandPpllNull) {
        resolveUniform(p.counts)[px] = uint4(0u, 0u, 0u, f.historyValid);
        return;
    }

    uint cap = min(f.capacity, 8u);
    uint maxNodes = max(p.maxResolveNodes, cap);
    StrandVisibilityRecord layers[8];
    uint layerStrandIds[8];
    [unroll] for (uint k = 0u; k < 8u; ++k) {
        layers[k].segment = 0u;
        layers[k].uCoverage = 0u;
        layers[k].hRange = 0u;
        layers[k].depth = 1e30;
        layerStrandIds[k] = 0xffffffffu;
    }
    uint retained = 0u;
    uint overflow = 0u;
    uint candidateCount = 0u;
    float tailDepth = 1e30;

    uint curr = head;
    for (uint iter = 0u; iter < maxNodes && curr != kStrandPpllNull; ++iter) {
        StrandPpllNode node = p.ppllNodes.load(curr);
        curr = node.next;
        ++candidateCount;

        uint strandId = node.strandId;
        float cov = meshUnpackCoverage(node.uCoverage);

        // Joint Union: merge hits belonging to the same strand (100% static unrolled register scan).
        bool merged = false;
        bool depthChanged = false;
        [unroll] for (uint k = 0u; k < 8u; ++k) {
            if (layerStrandIds[k] == strandId) {
                float existCov = meshUnpackCoverage(layers[k].uCoverage);
                if (cov > existCov || (cov == existCov && node.depth < layers[k].depth)) {
                    layers[k].segment = node.segment;
                    layers[k].uCoverage = node.uCoverage;
                    layers[k].hRange = node.hRange;
                    layers[k].depth = node.depth;
                    depthChanged = true;
                }
                merged = true;
            }
        }
        if (merged) {
            if (depthChanged) {
                // Static adjacent bubble up + down to restore ascending depth order in registers.
                [unroll] for (uint k = 0u; k < 7u; ++k) {
                    if (layers[k + 1u].depth < layers[k].depth) {
                        StrandVisibilityRecord tr = layers[k];
                        layers[k] = layers[k + 1u];
                        layers[k + 1u] = tr;
                        uint ts = layerStrandIds[k];
                        layerStrandIds[k] = layerStrandIds[k + 1u];
                        layerStrandIds[k + 1u] = ts;
                    }
                }
                [unroll] for (int k = 6; k >= 0; --k) {
                    if (layers[k + 1].depth < layers[k].depth) {
                        StrandVisibilityRecord tr = layers[k];
                        layers[k] = layers[k + 1];
                        layers[k + 1] = tr;
                        uint ts = layerStrandIds[k];
                        layerStrandIds[k] = layerStrandIds[k + 1];
                        layerStrandIds[k + 1] = ts;
                    }
                }
                [unroll] for (uint k = 0u; k < 8u; ++k) {
                    if (k + 1u == cap) { tailDepth = layers[k].depth; }
                }
            }
            continue;
        }

        if (retained == cap) {
            ++overflow;
            if (node.depth >= tailDepth) {
                continue;
            }
        } else {
            ++retained;
        }

        // Static unrolled register-resident sorted insert (zero dynamic indexing / stack spill).
        StrandVisibilityRecord ins;
        ins.segment = node.segment;
        ins.uCoverage = node.uCoverage;
        ins.hRange = node.hRange;
        ins.depth = node.depth;
        uint insStrand = strandId;
        [unroll] for (uint k = 0u; k < 8u; ++k) {
            if (k < cap && ins.depth < layers[k].depth) {
                StrandVisibilityRecord tr = layers[k];
                layers[k] = ins;
                ins = tr;
                uint ts = layerStrandIds[k];
                layerStrandIds[k] = insStrand;
                insStrand = ts;
            }
        }
        [unroll] for (uint k = 0u; k < 8u; ++k) {
            if (k + 1u == cap) { tailDepth = layers[k].depth; }
        }
    }
    if (curr != kStrandPpllNull) {
        ++overflow;
    }

    uint baseOut = pixelIdx * f.capacity;
    [unroll] for (uint i = 0u; i < 8u; ++i) {
        if (i < retained) {
            p.records.store(baseOut + i, layers[i]);
        }
    }
    resolveUniform(p.counts)[px] = uint4(retained, overflow, candidateCount, f.historyValid);
}
