#language slang 2026
implementing GPUDriven;

#include "../../Interop/StreamPatchSplit.h"

namespace Metallic.GPUDriven
{
// ============================================================================
// UE6 Nanite Adaptive Micropoly Tessellation Common
// (mirrors NaniteSplit.usf::DisplaceBounds + NaniteTessellation.ush)
// ============================================================================

public static const uint kStreamPatchBaryMax            = METALLIC_STREAM_PATCH_BARY_MAX;
public static const uint kStreamPatchLeafFlagSwDice     = METALLIC_STREAM_PATCH_LEAF_FLAG_SW_DICE;
public static const uint kStreamPatchFlagFrustumCull    = METALLIC_STREAM_PATCH_FLAG_ENABLE_FRUSTUM_CULL;
public static const uint kStreamPatchFlagHzbCull        = METALLIC_STREAM_PATCH_FLAG_ENABLE_HZB_CULL;
public static const uint kStreamPatchFlagRecordOccluded = METALLIC_STREAM_PATCH_FLAG_RECORD_OCCLUDED;
public static const uint kStreamPatchFlagSeedOccluded   = METALLIC_STREAM_PATCH_FLAG_SEED_FROM_OCCLUDED;
public static const uint kStreamPatchFlagConeBounds     = METALLIC_STREAM_PATCH_FLAG_APPLY_CONE_BOUNDS;
public static const uint kStreamPatchDeferLegacyFlag    = METALLIC_STREAM_PATCH_DEFER_LEGACY_FLAG;
public static const uint kStreamPatchDiceFlagLatePass   = METALLIC_STREAM_PATCH_DICE_FLAG_LATE_PASS;
public static const uint kVsmSkipDisplacedStreamFlag    = METALLIC_VSM_SKIP_DISPLACED_STREAM_FLAG;

public uint packStreamPatchRecordTri(uint recordIndex, uint triIndex)
{
    return (recordIndex << 7u) | (triIndex & 0x7fu);
}

public uint unpackStreamPatchRecord(uint packedRecordTri)
{
    return packedRecordTri >> 7u;
}

public uint unpackStreamPatchTri(uint packedRecordTri)
{
    return packedRecordTri & 0x7fu;
}

public float3 unpackStreamPatchBary(uint encoded)
{
    float2 yz = float2(encoded & 0xffffu, encoded >> 16u) * (1.0 / float(kStreamPatchBaryMax));
    return float3(1.0 - yz.x - yz.y, yz);
}

public uint midpointStreamPatchBary(uint a, uint b)
{
    // Exact dyadic midpoint at BarycentricMax = 32768 (lossless up to 15 recursive levels).
    return (((a & 0xffffu) + (b & 0xffffu)) >> 1u) |
        ((((a >> 16u) + (b >> 16u)) >> 1u) << 16u);
}

public bool streamPatchPointAfter(float3 a, float3 b)
{
    return a.x > b.x || (a.x == b.x && (a.y > b.y || (a.y == b.y && a.z > b.z)));
}

public float3 evalStreamPatchCorner(uint encodedBary, float3 p[3])
{
    float3 b = unpackStreamPatchBary(encodedBary);
    uint zero = b.z == 0.0 ? 2u : (b.x == 0.0 ? 0u : (b.y == 0.0 ? 1u : 3u));
    if (zero < 3u) {
        uint a = (zero + 1u) % 3u;
        uint c = (zero + 2u) % 3u;
        if (streamPatchPointAfter(p[a], p[c])) { uint t = a; a = c; c = t; }
        return lerp(p[a], p[c], b[c]);
    }
    return p[0] * b.x + p[1] * b.y + p[2] * b.z;
}

// Boundary-snapped 15-bit dyadic domain mapping (matches VisibilityTessellation::tessPatchDomain
// at BarycentricMax = 32768) so SW Micropoly Dice, HW Mesh Hybrid, and SW Resolve agree
// bit-for-bit on shared edges across adjacent patches of different depths.
public float3 streamPatchLeafDomain(float3 local, uint3 rates, uint3 patch, float3 source[3])
{
    float3 corners[3];
    corners[0] = unpackStreamPatchBary(patch.x);
    corners[1] = unpackStreamPatchBary(patch.y);
    corners[2] = unpackStreamPatchBary(patch.z);
    uint zero = local.z < 1e-7 ? 2u : (local.x < 1e-7 ? 0u : (local.y < 1e-7 ? 1u : 3u));
    if (zero < 3u) {
        uint a = (zero + 1u) % 3u;
        uint b = (zero + 2u) % 3u;
        uint rate = max(rates[a], 1u);
        uint step = uint(round(local[b] * float(rate)));
        if (streamPatchPointAfter(evalStreamPatchCorner(patch[a], source), evalStreamPatchCorner(patch[b], source))) {
            uint t = a; a = b; b = t;
            step = rate - step;
        }
        return lerp(corners[a], corners[b], float(step) / float(rate));
    }
    return corners[0] * local.x + corners[1] * local.y + corners[2] * local.z;
}

// Single unified clip projection from ViewConstants.currentBasis (bit-exact with
// RasterCluster.slang::streamProjectWorldToClip for HW/SW seam parity).
public float4 streamPatchWorldToClip(float3 worldPosition, ViewConstants view)
{
    float3 delta = worldPosition - view.current.eye.xyz;
    float viewZ = dot(delta, view.currentBasis.forward.xyz);
    bool ortho = view.currentBasis.upHalfFov.w > 0.5;
    float nearZ = max(view.current.clipOrtho.x, 0.0001);
    float farZ = max(view.current.clipOrtho.y, nearZ + 0.0001);
    float depth = conservativeProjectDepth(viewZ, nearZ, farZ, ortho);
    float clipX = dot(delta, view.currentBasis.rightHalfFov.xyz) * view.currentBasis.projection.x;
    float clipY = dot(delta, view.currentBasis.upHalfFov.xyz) * view.currentBasis.projection.y;
    float4 clip = ortho ? float4(clipX, clipY, depth, 1.0) : float4(clipX, clipY, depth * viewZ, viewZ);
    if (view.frame.z != 0u) {
        clip.xy -= 2.0 * float2(view.jitter.x * view.currentBasis.forward.w,
            -view.jitter.y * view.currentBasis.rightHalfFov.w) * clip.w;
    }
    clip.y = -clip.y;
    return clip;
}

// Crack-free red/green dyadic split (1 marked edge -> 2, 2 marked -> 3, 3 marked -> 4).
// Never splits an unmarked exterior edge, so neighboring triangles at different depths
// never introduce T-junctions.
public uint splitStreamPatchChildren(uint3 patch, uint mask, out uint3 children[4])
{
    if (mask == 7u) {
        uint ab = midpointStreamPatchBary(patch.x, patch.y);
        uint bc = midpointStreamPatchBary(patch.y, patch.z);
        uint ca = midpointStreamPatchBary(patch.z, patch.x);
        children[0] = uint3(patch.x, ab, ca);
        children[1] = uint3(ab, patch.y, bc);
        children[2] = uint3(ca, bc, patch.z);
        children[3] = uint3(ab, bc, ca);
        return 4u;
    }
    for (uint i = 0u; i < 2u && mask != 1u && mask != 3u; ++i) {
        patch = patch.yzx;
        mask = (mask >> 1u) | ((mask & 1u) << 2u);
    }
    uint ab = midpointStreamPatchBary(patch.x, patch.y);
    children[0] = uint3(patch.x, ab, patch.z);
    if (mask == 1u) {
        children[1] = uint3(ab, patch.y, patch.z);
        return 2u;
    }
    uint bc = midpointStreamPatchBary(patch.y, patch.z);
    children[1] = uint3(ab, bc, patch.z);
    children[2] = uint3(ab, patch.y, bc);
    return 3u;
}

// Exact UE6 NaniteSplit.usf::DisplaceBounds
// [Niessner and Loop 2021, "Patch-Based Occlusion Culling for Hardware Tessellation"]
// Tightly expands an AABB [boundsMin, boundsMax] along all unit displacement vectors
// contained in the normal cone (coneCenter, coneCos) over [displacementMin, displacementMax].
public void streamPatchDisplaceBounds(
    float3 coneCenter,
    float coneCos,
    float displacementMin,
    float displacementMax,
    inout float3 boundsMin,
    inout float3 boundsMax)
{
    float cosClamped = clamp(coneCos, -1.0, 1.0);
    float3 absCenter = abs(coneCenter);
    float3 A = cosClamped * absCenter;
    float3 B = sqrt(saturate(1.0 - cosClamped * cosClamped) * saturate(1.0 - absCenter * absCenter));

    float3 capMin = A - B;
    float3 capMax = A + B;
    capMax = select(absCenter >= cosClamped, float3(1.0, 1.0, 1.0), capMax);

    float3 p00 = capMin * displacementMin;
    float3 p01 = capMin * displacementMax;
    float3 p10 = capMax * displacementMin;
    float3 p11 = capMax * displacementMax;
    float3 dispMin3 = min(min(p00, p01), min(p10, p11));
    float3 dispMax3 = max(max(p00, p01), max(p10, p11));

    boundsMin += select(coneCenter >= 0.0, dispMin3, -dispMax3);
    boundsMax += select(coneCenter >= 0.0, dispMax3, -dispMin3);
}

uint streamPatchHzbMipDim(uint baseDim, uint mip)
{
    uint d = max(baseDim, 1u);
    for (uint i = 0u; i < mip; ++i) {
        d = max(1u, (d + 1u) / 2u);
    }
    return d;
}

uint streamPatchHzbMipOffset(uint width, uint height, uint mip)
{
    uint offset = 0u;
    uint w = max(width, 1u);
    uint h = max(height, 1u);
    for (uint i = 0u; i < mip; ++i) {
        offset += w * h;
        w = max(1u, (w + 1u) / 2u);
        h = max(1u, (h + 1u) / 2u);
    }
    return offset;
}

// Projects a world-space Cone-Displaced AABB to clip space and tests:
//   1. Conservative 6-plane frustum culling (outFrustumCulled)
//   2. Conservative 2x2-tap HZB reverse-Z occlusion culling (outHzbOccluded)
// Also returns outMaxScreenExtentPx for SW Micropoly Dice vs HW Mesh classification.
public void streamPatchCullWorldAABB(
    float3 boundsMin,
    float3 boundsMax,
    ViewConstants vc,
    uint width,
    uint height,
    uint hzbBufferHandle,
    uint hzbMipCount,
    bool enableFrustumCull,
    bool enableHzbCull,
    out bool outFrustumCulled,
    out bool outHzbOccluded,
    out float outMaxScreenExtentPx)
{
    outFrustumCulled = false;
    outHzbOccluded = false;
    outMaxScreenExtentPx = 1e6;

    float2 viewport = float2(max(width, 1u), max(height, 1u));
    float3 eye = vc.current.eye.xyz;
    float3 right = vc.currentBasis.rightHalfFov.xyz;
    float3 up = vc.currentBasis.upHalfFov.xyz;
    float3 forward = vc.currentBasis.forward.xyz;
    float projX = vc.currentBasis.projection.x;
    float projY = vc.currentBasis.projection.y;
    bool ortho = vc.currentBasis.upHalfFov.w > 0.5;
    float zNear = max(vc.current.clipOrtho.x, 1e-4);
    float zFar = max(vc.current.clipOrtho.y, zNear + 1e-4);

    uint outLeft = 0u, outRight = 0u, outBottom = 0u, outTop = 0u, outNear = 0u, outFar = 0u;
    bool crossesNear = false;
    float2 minPx = float2(1e9, 1e9);
    float2 maxPx = float2(-1e9, -1e9);
    float maxReverseZ = 0.0;

    [unroll]
    for (uint c = 0u; c < 8u; ++c) {
        float3 wp = float3(
            (c & 1u) != 0u ? boundsMax.x : boundsMin.x,
            (c & 2u) != 0u ? boundsMax.y : boundsMin.y,
            (c & 4u) != 0u ? boundsMax.z : boundsMin.z);
        float3 d = wp - eye;
        float vx = dot(d, right) * projX;
        float vy = dot(d, up) * projY;
        float vz = dot(d, forward);

        float clipW = ortho ? 1.0 : vz;
        float depth = conservativeProjectDepth(vz, zNear, zFar, ortho);

        if (clipW <= 0.0 || vz <= zNear) { crossesNear = true; }
        if (vx < -abs(clipW)) { ++outLeft; }
        if (vx >  abs(clipW)) { ++outRight; }
        if (vy < -abs(clipW)) { ++outBottom; }
        if (vy >  abs(clipW)) { ++outTop; }
        if (vz < zNear) { ++outNear; }
        if (vz > zFar)  { ++outFar; }

        if (clipW > 1e-5) {
            float invW = 1.0 / clipW;
            float2 ndc = float2(vx * invW, -vy * invW); // Vulkan Y-down
            float2 px = (ndc * 0.5 + 0.5) * viewport;
            minPx = min(minPx, px);
            maxPx = max(maxPx, px);
            maxReverseZ = max(maxReverseZ, saturate(depth));
        }
    }

    if (enableFrustumCull &&
        (outLeft == 8u || outRight == 8u || outBottom == 8u || outTop == 8u || outNear == 8u || outFar == 8u)) {
        outFrustumCulled = true;
        return;
    }

    if (crossesNear || !all(isfinite(minPx)) || !all(isfinite(maxPx))) {
        return;
    }

    // 1-pixel guard covers raster rounding and subpixel jitter.
    float2 rectMin = clamp(minPx - 1.0, float2(0.0, 0.0), viewport - 1.0);
    float2 rectMax = clamp(maxPx + 1.0, float2(0.0, 0.0), viewport - 1.0);
    outMaxScreenExtentPx = max(rectMax.x - rectMin.x, rectMax.y - rectMin.y);

    if (!enableHzbCull || hzbBufferHandle == 0xffffffffu || hzbMipCount == 0u) {
        return;
    }

    uint mipLevel = min(
        hzbMipCount - 1u,
        outMaxScreenExtentPx > 1.0 ? uint(ceil(log2(outMaxScreenExtentPx))) : 0u);
    uint mipWidth = streamPatchHzbMipDim(width, mipLevel);
    uint mipHeight = streamPatchHzbMipDim(height, mipLevel);
    float mipScale = exp2(-float(mipLevel));
    uint2 minTexel = min(uint2(rectMin * mipScale), uint2(mipWidth - 1u, mipHeight - 1u));
    uint2 maxTexel = min(uint2(rectMax * mipScale), uint2(mipWidth - 1u, mipHeight - 1u));
    if (any(maxTexel - minTexel > 1u)) {
        return;
    }

    uint mipOffset = streamPatchHzbMipOffset(width, height, mipLevel);
    let hzb = resolveUniform(ResourceHandle<StructuredBuffer<float>>(hzbBufferHandle));
    float d00 = hzb[mipOffset + minTexel.y * mipWidth + minTexel.x];
    float d10 = hzb[mipOffset + minTexel.y * mipWidth + maxTexel.x];
    float d01 = hzb[mipOffset + maxTexel.y * mipWidth + minTexel.x];
    float d11 = hzb[mipOffset + maxTexel.y * mipWidth + maxTexel.x];
    outHzbOccluded = conservativeDepthOccluded(maxReverseZ, float4(d00, d10, d01, d11));
}

} // namespace Metallic.GPUDriven
