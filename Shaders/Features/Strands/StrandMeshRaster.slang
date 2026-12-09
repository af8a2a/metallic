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

bool meshHiZOccluded(StrandMeshRasterParams p, uint width, uint height, float2 bmin, float2 bmax, float segMinZ)
{
    if (p.hasOpaqueHiZ == 0u) { return false; }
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
    uint2 dim = meshHiZDim(width, height, mip);
    uint2 tMin = min(uint2(cmin) >> shift, dim - 1u);
    uint2 tMax = min(uint2(cmax) >> shift, dim - 1u);
    if ((tMax.x - tMin.x) > 3u || (tMax.y - tMin.y) > 3u) {
        return false;
    }
    uint baseOff = meshHiZOffset(width, height, mip);
    float maxOpaqueZ = 0.0;
    for (uint cy = tMin.y; cy <= tMax.y; ++cy) {
        for (uint cx = tMin.x; cx <= tMax.x; ++cx) {
            maxOpaqueZ = max(maxOpaqueZ, p.opaqueHiZ.load(baseOff + cy * dim.x + cx));
        }
    }
    return segMinZ > maxOpaqueZ + 1e-4;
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
// Pass 1: Clear PPLL heads, 64-shard counters, and Multi-Light DOM Atlas
// ============================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void strandMeshClearMain(uint3 tid : SV_DispatchThreadID)
{
    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    uint idx = tid.x;
    uint pixelTotal = p.width * p.height;
    if (idx < pixelTotal) {
        p.ppllHeads.store(idx, kStrandPpllNull);
        p.ppllHeads.store(pixelTotal + idx, 0x00FFFFFFu); // per-pixel min hair depth24
        p.ppllHeads.store(2u * pixelTotal + idx, 0u);     // per-pixel accepted PPLL count
    }
    uint shardWords = (kStrandPpllShardCount + 1u) * kStrandPpllShardStride;
    if (idx < shardWords) {
        p.ppllHeads.store(3u * pixelTotal + idx, 0u);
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
            if (cellIdx == lastCellIdx) { continue; }
            lastCellIdx = cellIdx;
            float z = lerp(da.z, db.z, frac);
            uint zBits = meshFloatToOrderedUint(z);
            if (zBits < p.domDepth.load(cellIdx)) {
                meshAtomicMin(p.domDepth, cellIdx, zBits);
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
    uint steps = clamp(uint(ceil(segPixLen)), 1u, 32u);
    float lodRadiusScale = max(f.lodParams.x, 1.0);
    float texelWorldSize = (2.0 * max(dv.rightHalfX.w, dv.upHalfY.w)) / max(domResF, 1.0);
    float invTexelWorld = 1.0 / max(texelWorldSize, 1e-6);
    float dzSlab = max(dv.originSlab.w, 1e-4);
    float domOpacityVal = opacity * max(f.lodParams.z, 1.0);
    for (uint k = 0u; k < steps; ++k) {
        // Midpoint Riemann integration avoids double-counting shared vertices across adjacent segments
        // and keeps DOM optical depth invariant to segment subdivision.
        float frac = (float(k) + 0.5) / float(steps);
        float2 gp = lerp(ga, gb, frac);
        if (gp.x >= 0.0 && gp.y >= 0.0 && gp.x < domResF && gp.y < domResF) {
            uint2 cell = uint2(gp);
            uint cellIdx = sliceOff + cell.y * f.domResolution + cell.x;
            uint frontBits = p.domDepth.load(cellIdx);
            if (frontBits == 0xffffffffu) { continue; }
            float zFront = meshOrderedUintToFloat(frontBits);
            float z = lerp(da.z, db.z, frac);
            float dz = max(z - zFront, 0.0);
            float radiusWS = lerp(s.a.w, s.b.w, frac) * lodRadiusScale;
            float widthTex = (2.0 * radiusWS) * invTexelWorld;
            float stepLenTex = max(segPixLen, widthTex) / float(steps);
            float coverage = saturate(widthTex * min(stepLenTex, 1.5)) * domOpacityVal;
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
    PackedMeshSegment segs[kStrandMeshClusterSize];
};

struct StrandMeshVertex
{
    float4 position : SV_Position;
    [vk::location(0)] nointerpolation uint2 segStrandId : TEXCOORD0;   // x: segIdx, y: strandId24
    [vk::location(1)] nointerpolation float4 screenAB : TEXCOORD1;     // pa.xy, pb.xy (unjittered)
    [vk::location(2)] nointerpolation float4 zRad : TEXCOORD2;         // za, zb, rA_px, rB_px
    [vk::location(3)] nointerpolation float4 loHiOpInvAxis : TEXCOORD3; // lo, hi, opacity*lodOp, 1/dot(axis,axis)
};

groupshared StrandMeshPayload gsMeshPayload;

[shader("amplification")]
[numthreads(32, 1, 1)]
void strandMeshTaskMain(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    StrandFrame f = p.frame.load(0);

    uint groupCount = (f.segmentCount + kStrandMeshClusterSize - 1u) / kStrandMeshClusterSize;
    // Bijective coprime permutation interleaves spatial regions globally while keeping each 32-segment cluster cache-coherent.
    uint stride = ((groupCount % 7919u) != 0u) ? 7919u : (((groupCount % 7907u) != 0u) ? 7907u : 1u);
    uint permGid = (groupCount > 0u) ? ((gid.x * stride) % groupCount) : gid.x;
    uint segIdx = permGid * kStrandMeshClusterSize + lane;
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
                if (!meshHiZOccluded(p, p.width, p.height, bmin, bmax, min(za, zb))) {
                    visible = true;
                    packed.segIdx = segIdx;
                    packed.strandId = (s.identity.x & 0x00FFFFFFu) | (s.identity.y > 0u ? 0x80000000u : 0u);
                    packed.screenAB = float4(pa, pb);
                    packed.zRad = float4(za, zb, rA, rB);
                    packed.loHiOp = float3(lo, hi, opacity * p.lodOpacityScale);
                }
            }
        }
    }

    // Wave32 ballot compaction: zero groupshared atomics.
    uint surviving = WaveActiveCountBits(visible);
    uint slot = WavePrefixCountBits(visible);
    if (lane == 0u) {
        gsMeshPayload.count = surviving;
    }
    if (visible && slot < kStrandMeshClusterSize) {
        gsMeshPayload.segs[slot] = packed;
    }
    GroupMemoryBarrierWithGroupSync();

    // Full Wave32 mesh group emits all <=32 surviving segments in 1 workgroup (128 verts / 64 tris).
    uint meshGroups = surviving > 0u ? 1u : 0u;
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
    out indices uint3 triangles[64])
{
    uint count = min(payload.count, kStrandMeshClusterSize);
    SetMeshOutputCounts(count * 4u, count * 2u);
    if (lane >= count) {
        return;
    }

    StrandMeshRasterParams p = getParameters<StrandMeshRasterParams>();
    PackedMeshSegment seg = payload.segs[lane];

    float2 pa = seg.screenAB.xy;
    float2 pb = seg.screenAB.zw;
    float2 paJ = pa - float2(p.jitterX, p.jitterY);
    float2 pbJ = pb - float2(p.jitterX, p.jitterY);
    float2 axis = pb - pa;
    float axisLen2 = max(dot(axis, axis), 1e-12);
    float2 tangent = axis * rsqrt(axisLen2);
    float2 perp = float2(-tangent.y, tangent.x);

    // Exact tight capsule bound: coverage > 0 requires dist < r + 0.5.
    // Interior segments (bit 31 set) share vertex A with the previous segment's B cap, so trim backward cap to 0.18 px.
    bool isInterior = (seg.strandId & 0x80000000u) != 0u;
    float halfWA = seg.zRad.z + 0.501;
    float halfWB = seg.zRad.w + 0.501;
    float startExt = isInterior ? min(halfWA, 0.18) : halfWA;

    float2 c0 = paJ - tangent * startExt - perp * halfWA;
    float2 c1 = paJ - tangent * startExt + perp * halfWA;
    float2 c2 = pbJ + tangent * halfWB - perp * halfWB;
    float2 c3 = pbJ + tangent * halfWB + perp * halfWB;

    float2 invExt = 1.0 / max(float2(float(p.width), float(p.height)), float2(1.0));
    float2 ndc0 = (c0 * invExt) * 2.0 - 1.0;
    float2 ndc1 = (c1 * invExt) * 2.0 - 1.0;
    float2 ndc2 = (c2 * invExt) * 2.0 - 1.0;
    float2 ndc3 = (c3 * invExt) * 2.0 - 1.0;

    // Conservative front depth for Hardware Early-Z + ZCULL against seeded opaque mannequin + core-hair front-slab depth.
    float zFront = max(min(seg.zRad.x, seg.zRad.y) - 2e-4, max(p.cameraNear, 0.0001));
    float ndcZ = meshViewZToReversedNdcZ(zFront, p);

    StrandMeshVertex vBase;
    vBase.segStrandId = uint2(seg.segIdx, seg.strandId & 0x00FFFFFFu);
    vBase.screenAB = seg.screenAB;
    vBase.zRad = seg.zRad;
    vBase.loHiOpInvAxis = float4(seg.loHiOp, 1.0 / axisLen2);

    uint vo = lane * 4u;
    vertices[vo + 0u] = vBase;
    vertices[vo + 0u].position = float4(ndc0, ndcZ, 1.0);
    vertices[vo + 1u] = vBase;
    vertices[vo + 1u].position = float4(ndc1, ndcZ, 1.0);
    vertices[vo + 2u] = vBase;
    vertices[vo + 2u].position = float4(ndc2, ndcZ, 1.0);
    vertices[vo + 3u] = vBase;
    vertices[vo + 3u].position = float4(ndc3, ndcZ, 1.0);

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
    uint2 px = uint2(input.position.xy);
    if (px.x >= p.width || px.y >= p.height) {
        return;
    }

    float2 pixel = input.position.xy + float2(p.jitterX, p.jitterY);
    float2 pa = input.screenAB.xy;
    float2 pb = input.screenAB.zw;
    float za = input.zRad.x;
    float zb = input.zRad.y;

    float2 axis = pb - pa;
    float t = saturate(dot(pixel - pa, axis) * input.loHiOpInvAxis.w);
    float perspectiveT = p.cameraRightTan > 0.0
        ? (t / max(zb, 1e-8)) / max((1.0 - t) / max(za, 1e-8) + t / max(zb, 1e-8), 1e-12)
        : t;
    float depth = lerp(za, zb, perspectiveT);

    // Hardware Early-Z already rejected segments with min(za, zb) > opaqueZ + 2e-4.
    // Refine exact per-fragment depth clip for segments grazing the opaque surface.
    if (p.hasOpaqueDepth != 0u) {
        float opaqueZ = meshResolveOpaqueViewZ(p, px);
        if (depth > opaqueZ + 1e-4) {
            return;
        }
    }

    float radius = lerp(input.zRad.z, input.zRad.w, perspectiveT);
    float2 offset = pixel - lerp(pa, pb, t);
    float dist = length(offset);
    float coverage = saturate(min(saturate(radius + 0.5 - dist), min(2.0 * radius, 1.0)) * input.loHiOpInvAxis.z);
    if (coverage <= 0.0) {
        return;
    }

    // Per-pixel front-depth + count gate: rejects deep hidden interior layers BEFORE allocating PPLL nodes,
    // preventing close-up/macro PPLL pool overflow while ALWAYS admitting closer frontmost strands.
    uint pixelTotal = p.width * p.height;
    uint pixelIdx = px.y * p.width + px.x;
    uint depth24 = (asuint(max(depth, 0.0)) >> 8u) & 0x00FFFFFFu;
    uint curMinDepth24 = p.ppllHeads.load(pixelTotal + pixelIdx);
    if (depth24 < curMinDepth24) {
        meshAtomicMin(p.ppllHeads, pixelTotal + pixelIdx, depth24);
        curMinDepth24 = depth24;
    }
    uint curPxCount = p.ppllHeads.load(2u * pixelTotal + pixelIdx);
    if (curPxCount >= 12u && curMinDepth24 != 0x00FFFFFFu) {
        float frontZ = asfloat(curMinDepth24 << 8u);
        if (depth > frontZ + 0.012) {
            return;
        }
        if (curPxCount >= 18u && depth > frontZ + 0.004) {
            return;
        }
        if (curPxCount >= 28u && depth24 >= curMinDepth24) {
            return;
        }
    }
    if (curPxCount < 32u) {
        uint prevPxCnt;
        meshAtomicAdd(p.ppllHeads, 2u * pixelTotal + pixelIdx, 1u, prevPxCnt);
    }

    float hitU = lerp(input.loHiOpInvAxis.x, input.loHiOpInvAxis.y, perspectiveT);
    float2 ortho = meshSafeNormalize2D(float2(-axis.y, axis.x), float2(1.0, 0.0));
    float center = -dot(offset, ortho);
    float2 hRange = clamp((center + float2(-0.5, 0.5)) / max(radius, 1e-8), -1.0, 1.0);

    // 64-shard striped wave-coalesced allocation (uniform spatial hash on 4x4 pixel blocks).
    uint shardMetaBase = 3u * pixelTotal;
    uint shard = ((px.x >> 2u) ^ ((px.y >> 2u) * 17u)) & (kStrandPpllShardCount - 1u);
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
    uint prevHead;
    meshAtomicExchange(p.ppllHeads, pixelIdx, nodeIdx, prevHead);

    StrandPpllNode node = meshPackPpllNode(
        input.segStrandId.x,
        input.segStrandId.y,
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
    if (px.x >= p.width || px.y >= p.height) {
        return;
    }

    uint pixelIdx = px.y * p.width + px.x;
    uint head = p.ppllHeads.load(pixelIdx);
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

    uint curr = head;
    for (uint iter = 0u; iter < maxNodes && curr != kStrandPpllNull; ++iter) {
        StrandPpllNode node = p.ppllNodes.load(curr);
        curr = node.w1 & 0x01FFFFFFu;
        ++candidateCount;

        uint depth24 = node.w2 & 0x00FFFFFFu;
        // Fast integer early-out BEFORE Joint-Union or sorting when layer buffer is full.
        if (retained == cap && depth24 >= tailDepth24) {
            ++overflow;
            continue;
        }

        uint strandId = node.w3 & 0x00FFFFFFu;
        uint cov11 = node.w0 >> 21u;
        uint packedU7H = (node.w1 >> 25u) | ((node.w2 >> 24u) << 8u) | ((node.w3 >> 24u) << 16u);

        // Joint Union: merge hits belonging to the same strand (100% static register scan).
        bool merged = false;
        bool depthChanged = false;
        [unroll] for (uint k = 0u; k < 8u; ++k) {
            if (layerStrand[k] == strandId) {
                uint existCov11 = layerW0[k] >> 21u;
                if (cov11 > existCov11 || (cov11 == existCov11 && depth24 < layerDepth24[k])) {
                    layerW0[k] = node.w0;
                    layerU7H[k] = packedU7H;
                    layerDepth24[k] = depth24;
                    depthChanged = true;
                }
                merged = true;
            }
        }
        if (merged) {
            if (depthChanged) {
                [unroll] for (uint k = 0u; k < 7u; ++k) {
                    if (layerDepth24[k + 1u] < layerDepth24[k]) {
                        uint t0 = layerW0[k]; layerW0[k] = layerW0[k + 1u]; layerW0[k + 1u] = t0;
                        uint t1 = layerU7H[k]; layerU7H[k] = layerU7H[k + 1u]; layerU7H[k + 1u] = t1;
                        uint t2 = layerDepth24[k]; layerDepth24[k] = layerDepth24[k + 1u]; layerDepth24[k + 1u] = t2;
                        uint t3 = layerStrand[k]; layerStrand[k] = layerStrand[k + 1u]; layerStrand[k + 1u] = t3;
                    }
                }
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

        if (retained == cap) {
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
        tailDepth24 = meshSelectTailDepth24(layerDepth24, cap);
    }
    if (curr != kStrandPpllNull) {
        ++overflow;
    }

    uint baseOut = pixelIdx * p.capacity;
    [unroll] for (uint i = 0u; i < 8u; ++i) {
        if (i < retained) {
            uint w0 = layerW0[i];
            uint u7h = layerU7H[i];
            StrandVisibilityRecord rec;
            rec.segment = w0 & 0x001FFFFFu;
            rec.uCoverage = meshPackUCoverageFromCompact(u7h & 0x7Fu, w0 >> 21u);
            rec.hRange = meshPackHRangeFromCompact((u7h >> 8u) & 0xFFu, (u7h >> 16u) & 0xFFu);
            rec.depth = asfloat(layerDepth24[i] << 8u);
            p.records.store(baseOut + i, rec);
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
