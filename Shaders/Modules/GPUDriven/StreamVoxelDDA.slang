#language slang 2026
implementing GPUDriven;

#include "../../Interop/StreamVoxel.h"

namespace Metallic.GPUDriven
{
public static const uint kStreamVoxelVisibilityBit = METALLIC_STREAM_VOXEL_VISIBILITY_BIT;
public static const uint kStreamVoxelRecordFlag    = METALLIC_STREAM_VOXEL_RECORD_FLAG;
public static const uint kStreamVoxelRecordMask    = METALLIC_STREAM_VOXEL_RECORD_MASK;
public static const uint kStreamVoxelInvalidIndex  = METALLIC_STREAM_VOXEL_INVALID_INDEX;
public static const uint kStreamVoxelInstFlagVisible = METALLIC_STREAM_VOXEL_INST_FLAG_VISIBLE;
public static const uint kStreamVoxelInstFlagAssemblyProxy = METALLIC_STREAM_VOXEL_INST_FLAG_ASSEMBLY_PROXY;
public static const uint kStreamVoxelDynamicInstBit = METALLIC_STREAM_VOXEL_DYNAMIC_INST_BIT;

// ============================================================================
// UE6 Nanite Voxels: 4x4x4 64-bit Brick Decode & Branchless DDA (Voxel.ush)
// ============================================================================

public uint packStreamVoxelVisibilityId(uint visibleBrickIndex, uint voxelLocalIndex)
{
    return kStreamVoxelVisibilityBit |
        (((visibleBrickIndex + 1u) & kStreamVoxelRecordMask) << kVisibilityTriangleBits) |
        (voxelLocalIndex & 0x3fu);
}

public bool isStreamVoxelRecord(uint recordIndex)
{
    return (recordIndex & kStreamVoxelRecordFlag) != 0u;
}

public uint streamVoxelVisibleBrickIndex(uint recordIndex)
{
    return recordIndex & kStreamVoxelRecordMask;
}

public struct DecodedStreamVoxelBrick
{
    public uint2 reverseBrickBits; // bit (63 - voxelIndex) == 1 if occupied
    public uint3 brickMax;         // 1..4 per axis
    public int3 startPos;          // signed 19-bit voxel-grid origin
    public uint vertOffset;        // local offset into cluster attribute slice
    public uint boneIndex;         // optional single bone index
};

internal int signExtend19(uint v)
{
    uint masked = v & 0x7ffffu;
    return int(masked << 13u) >> 13;
}

// Mirrors UE6 NaniteDataDecode.ush::DecodeBrick (20 B brick layout).
public DecodedStreamVoxelBrick decodeStreamVoxelBrick(StreamVoxelBrick raw)
{
    DecodedStreamVoxelBrick b;
    b.reverseBrickBits = uint2(raw.reverseBrickBitsLo, raw.reverseBrickBitsHi);
    b.brickMax = uint3(
        (raw.packedBrickMaxStartPos0 >> 0u) & 3u,
        (raw.packedBrickMaxStartPos0 >> 2u) & 3u,
        (raw.packedBrickMaxStartPos0 >> 4u) & 3u) + 1u;
    uint sx = (raw.packedBrickMaxStartPos0 >> 6u) & 0x7ffffu;
    uint sy = ((raw.packedBrickMaxStartPos0 >> 25u) & 0x7fu) | ((raw.packedStartPos1 & 0xfffu) << 7u);
    uint sz = (raw.packedStartPos1 >> 12u) & 0x7ffffu;
    b.startPos = int3(signExtend19(sx), signExtend19(sy), signExtend19(sz));
    b.vertOffset = raw.packedVertOffsetBone & 0xffffu;
    b.boneIndex = raw.packedVertOffsetBone >> 16u;
    return b;
}

// UE6 Voxel.ush::PrefixSum64 on forward occupancy bits (bit i = voxel i, reversed from reverseBrickBits).
public uint2 streamVoxelForwardOccupancyBits(uint2 reverseBrickBits)
{
    return uint2(reversebits(reverseBrickBits.y), reversebits(reverseBrickBits.x));
}

public uint streamVoxelPrefixSum64(uint2 reverseBrickBits, uint voxelIndex)
{
    uint2 occ = streamVoxelForwardOccupancyBits(reverseBrickBits);
    uint mask = (1u << (voxelIndex & 31u)) - 1u;
    uint offset = countbits(occ.x & (voxelIndex < 32u ? mask : 0xffffffffu));
    offset += countbits(occ.y & (voxelIndex < 32u ? 0u : mask));
    return offset;
}

public float3 streamVoxelUnpackNormal(uint packed)
{
    int sx = int(packed << 16u) >> 16;
    int sy = int(packed) >> 16;
    float2 f = clamp(float2(float(sx), float(sy)) / 32767.0, -1.0, 1.0);
    float3 n = float3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    if (n.z < 0.0) {
        float2 oldXY = n.xy;
        n.x = (1.0 - abs(oldXY.y)) * (oldXY.x >= 0.0 ? 1.0 : -1.0);
        n.y = (1.0 - abs(oldXY.x)) * (oldXY.y >= 0.0 ? 1.0 : -1.0);
    }
    return safeNormalize(n, float3(0.0, 1.0, 0.0));
}

public float2 streamVoxelUnpackUV(uint packed)
{
    return float2(f16tof32(packed & 0xffffu), f16tof32(packed >> 16u));
}

// UE6 NaniteDataDecode.ush::GetVoxelBillboardQuadScales coverage preservation formula.
public float3 streamVoxelCoverageScale(float3 numVoxelsPerAxis, float occupancy)
{
    float occ = clamp(occupancy, 0.0, 0.9999);
    return 1.0 - exp2(numVoxelsPerAxis * log2(max(1.0 - occ, 1e-6)));
}

public float2 streamVoxelIntersectBox(float3 ro, float3 invDir, float3 bMin, float3 bMax)
{
    float3 t0 = (bMin - ro) * invDir;
    float3 t1 = (bMax - ro) * invDir;
    float3 tSmall = min(t0, t1);
    float3 tBig = max(t0, t1);
    float tEnter = max(max(tSmall.x, tSmall.y), tSmall.z);
    float tExit = min(min(tBig.x, tBig.y), tBig.z);
    return float2(max(tEnter, 0.0), tExit);
}

// Branchless 4x4x4 64-bit Occupancy Brick DDA (UE6 Voxel.ush::StepDDA + NaniteRasterizer.usf::ProcessBrickPixel).
// Ray is expressed in Brick-local voxel coordinates [0, brickMax] (each voxel is a unit cube [0,1]^3).
public bool streamVoxelTraceBrickDDA(
    float3 rayOrigin,
    float3 rayDir,
    uint2 reverseBrickBits,
    uint3 brickMax,
    float bias,
    out uint outVoxelIndex,
    out float outHitT)
{
    outVoxelIndex = 0u;
    outHitT = 0.0;

    const float eps = 1e-7;
    float3 safeDir = float3(
        abs(rayDir.x) < eps ? (rayDir.x >= 0.0 ? eps : -eps) : rayDir.x,
        abs(rayDir.y) < eps ? (rayDir.y >= 0.0 ? eps : -eps) : rayDir.y,
        abs(rayDir.z) < eps ? (rayDir.z >= 0.0 ? eps : -eps) : rayDir.z);
    float3 invDir = 1.0 / safeDir;

    float2 hitInterval = streamVoxelIntersectBox(rayOrigin, invDir, float3(0.0), float3(brickMax));
    if (hitInterval.x >= hitInterval.y) {
        return false;
    }

    float tCurr = hitInterval.x + bias;
    float tEnd = hitInterval.y - bias;
    if (tCurr >= tEnd) {
        tCurr = 0.5 * (hitInterval.x + hitInterval.y);
        tEnd = hitInterval.y;
    }

    float3 pos = rayOrigin + safeDir * tCurr;
    int3 voxel = clamp(int3(floor(pos)), int3(0, 0, 0), int3(brickMax) - int3(1, 1, 1));
    int3 stepDir = int3(
        safeDir.x >= 0.0 ? 1 : -1,
        safeDir.y >= 0.0 ? 1 : -1,
        safeDir.z >= 0.0 ? 1 : -1);
    int3 indexStep = int3(stepDir.x, stepDir.y * 4, stepDir.z * 16);
    uint voxelIdx = uint(voxel.x + voxel.y * 4 + voxel.z * 16);

    float3 nextBound = float3(voxel) + float3(
        safeDir.x >= 0.0 ? 1.0 : 0.0,
        safeDir.y >= 0.0 ? 1.0 : 0.0,
        safeDir.z >= 0.0 ? 1.0 : 0.0);
    float3 tNext = (nextBound - rayOrigin) * invDir;
    float3 tDelta = abs(invDir);

    // At most 3 + 3 + 3 + 1 = 10 voxel traversals inside a 4x4x4 brick.
    [unroll]
    for (uint iter = 0u; iter < 10u; ++iter) {
        // UE6 single-shift MSB occupancy test on reverseBrickBits:
        // voxelIdx in [0..31] tests reverseBrickBits.y (MSB = bit 0), [32..63] tests reverseBrickBits.x.
        uint word = voxelIdx < 32u ? reverseBrickBits.y : reverseBrickBits.x;
        int hitSign = int(word << (voxelIdx & 31u));
        if (hitSign < 0) {
            float tNextMin = min(tNext.x, min(tNext.y, tNext.z));
            outVoxelIndex = voxelIdx;
            outHitT = 0.5 * (tCurr + min(tNextMin, hitInterval.y));
            return true;
        }

        // Branchless UE6 NANITE_PLATFORM_RASTER_VOXEL_BRANCHLESS_DDA_STEP
        float tStep = min(tNext.x, min(tNext.y, tNext.z));
        bool bX = tNext.x <= min(tNext.y, tNext.z);
        bool bY = !bX && (tNext.y <= tNext.z);
        bool bZ = !bX && !bY;

        tCurr = tStep;
        if (tCurr >= tEnd) {
            break;
        }
        voxel.x += bX ? stepDir.x : 0;
        voxel.y += bY ? stepDir.y : 0;
        voxel.z += bZ ? stepDir.z : 0;
        if (voxel.x < 0 || voxel.y < 0 || voxel.z < 0 ||
            voxel.x >= int(brickMax.x) || voxel.y >= int(brickMax.y) || voxel.z >= int(brickMax.z)) {
            break;
        }
        voxelIdx = uint(int(voxelIdx) + (bX ? indexStep.x : (bY ? indexStep.y : indexStep.z)));
        tNext.x += bX ? tDelta.x : 0.0;
        tNext.y += bY ? tDelta.y : 0.0;
        tNext.z += bZ ? tDelta.z : 0.0;
    }
    return false;
}

} // namespace Metallic.GPUDriven
