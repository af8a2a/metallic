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
public static const uint kStreamVoxelClusterFlagHasUvDensity = METALLIC_STREAM_VOXEL_CLUSTER_FLAG_HAS_UV_DENSITY;
public static const uint kStreamVoxelDynamicInstBit = METALLIC_STREAM_VOXEL_DYNAMIC_INST_BIT;
public static const uint kStreamVoxelRayInstanceIdBit = METALLIC_STREAM_VOXEL_RAY_INSTANCE_BIT;
public static const uint kStreamVoxelRayDynamicBit    = METALLIC_STREAM_VOXEL_RAY_DYNAMIC_BIT;
public static const uint kStreamVoxelRayIndexMask     = METALLIC_STREAM_VOXEL_RAY_INDEX_MASK;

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
// When softEdgeNoise in [0, 1] is provided (temporal far-LOD foliage proxies), grazing rays through the
// outer cube corners stochastically continue through the brick to soften square silhouettes under TAA/DLSS.
public bool streamVoxelTraceBrickDDACoverage(
    float3 rayOrigin,
    float3 rayDir,
    uint2 reverseBrickBits,
    uint3 brickMax,
    float bias,
    float baseIgn,
    bool useSoftEdge,
    uint attrBase,
    uint attrCount,
    uint attributesBufferHandle,
    out uint outVoxelIndex,
    out float outHitT)
{
    outVoxelIndex = 0u;
    outHitT = 0.0;

    // Branchless zero-guard preserving sign (3 ops instead of 6 branches).
    const float eps = 1e-7;
    float3 safeDir = asfloat(asuint(max(abs(rayDir), float3(eps, eps, eps))) | (asuint(rayDir) & 0x80000000u));
    float3 invDir = 1.0 / safeDir;

    float2 hitInterval = streamVoxelIntersectBox(rayOrigin, invDir, float3(0.0), float3(brickMax));
    if (hitInterval.x >= hitInterval.y) {
        return false;
    }

    float tCurr = hitInterval.x + bias;
    float tEnd = hitInterval.y - bias;
    if (tCurr >= tEnd) {
        tCurr = 0.5 * (hitInterval.x + hitInterval.y);
        tEnd = hitInterval.y - max((hitInterval.y - hitInterval.x) * 1e-5, 1e-6);
    }

    // UE6 Voxel.ush::StartDDA: track only uint voxelIdx + tCurr + tNext (no int3 voxel in loop -> -3 VGPRs).
    float3 pos = rayOrigin + safeDir * tCurr;
    int3 initVoxel = clamp(int3(floor(pos)), int3(0, 0, 0), int3(brickMax) - int3(1, 1, 1));
    bool3 isPos = safeDir >= 0.0;
    int3 indexStep = select(isPos, int3(1, 4, 16), int3(-1, -4, -16));
    uint voxelIdx = uint(initVoxel.x + initVoxel.y * 4 + initVoxel.z * 16);

    float3 nextBound = float3(initVoxel) + select(isPos, float3(1.0, 1.0, 1.0), float3(0.0, 0.0, 0.0));
    float3 tNext = (nextBound - rayOrigin) * invDir;
    float3 tDelta = abs(invDir);

    // At most 3 + 3 + 3 + 1 = 10 voxel traversals inside a 4x4x4 brick.
    // Keep rolled (no [unroll]) to minimize register pressure and I-cache footprint.
    for (uint iter = 0u; iter < 10u; ++iter) {
        // UE6 single-shift MSB occupancy test on reverseBrickBits:
        // voxelIdx in [0..31] tests reverseBrickBits.y (MSB = bit 0), [32..63] tests reverseBrickBits.x.
        uint word = voxelIdx < 32u ? reverseBrickBits.y : reverseBrickBits.x;
        if (int(word << (voxelIdx & 31u)) < 0) {
            bool accepted = true;
            if (useSoftEdge || attrBase != 0xffffffffu) {
                float acceptProb = 1.0;
                if (attrBase != 0xffffffffu && attributesBufferHandle != 0xffffffffu) {
                    uint attrIdx = attrBase + streamVoxelPrefixSum64(reverseBrickBits, voxelIdx);
                    if (attrIdx < attrCount) {
                        let attributes = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelAttribute>>(attributesBufferHandle));
                        uint covU16 = attributes[attrIdx].packedMeta & 0xffffu;
                        // Fast-path: solid bark trunks, rocks, and dense interior cores (cov >= 0.992) stay opaque.
                        if (covU16 < 65000u) {
                            acceptProb = float(covU16) * (1.0 / 65535.0);
                        }
                    }
                }
                if (useSoftEdge) {
                    float3 vCenter = float3(
                        float(voxelIdx & 3u),
                        float((voxelIdx >> 2u) & 3u),
                        float(voxelIdx >> 4u)) + 0.5;
                    float3 toCenter = vCenter - rayOrigin;
                    float invDirLenSq = 1.0 / max(dot(safeDir, safeDir), 1e-12);
                    float tProj = dot(toCenter, safeDir) * invDirLenSq;
                    float3 diff = (rayOrigin + safeDir * tProj) - vCenter;
                    float rDistSq = dot(diff, diff);
                    if (rDistSq > 0.1936) {
                        // sqrt-free quadratic rDistSq falloff matching ((0.74 - sqrt(rDistSq)) / 0.30)^2.
                        // Combine via min() rather than multiply so sparse foliage voxels (cov < 1.0)
                        // are not double-thinned at grazing cube corners.
                        float edgeProb = saturate((0.5476 - rDistSq) * 2.8248588);
                        acceptProb = min(acceptProb, edgeProb * edgeProb);
                    }
                }
                if (acceptProb < 0.999) {
                    // Cranley-Patterson golden-ratio shift of IGN preserves blue-noise spatial
                    // stratification per voxel while decorrelating consecutive DDA steps along a ray.
                    float stepNoise = frac(baseIgn + float(voxelIdx) * 0.61803398875 + float(iter) * 0.38196601125);
                    accepted = stepNoise <= acceptProb;
                }
            }
            if (accepted) {
                float tNextMin = min(tNext.x, min(tNext.y, tNext.z));
                outVoxelIndex = voxelIdx;
                // Bias written voxel depth near the entry face rather than deep cell midpoint
                // so 10-40 cm mid/far voxels do not recess behind fallback triangle shadow shells.
                outHitT = lerp(tCurr, min(tNextMin, hitInterval.y), 0.15);
                return true;
            }
        }

        // Branchless UE6 NANITE_PLATFORM_RASTER_VOXEL_BRANCHLESS_DDA_STEP
        float tYZ = min(tNext.y, tNext.z);
        float tStep = min(tNext.x, tYZ);
        tCurr = tStep;
        if (tCurr >= tEnd) {
            break;
        }
        bool bX = tNext.x <= tYZ;
        bool bY = !bX && (tNext.y <= tNext.z);
        bool bZ = !bX && !bY;

        voxelIdx = uint(int(voxelIdx) + (bX ? indexStep.x : (bY ? indexStep.y : indexStep.z)));
        if (voxelIdx >= 64u) {
            break;
        }
        tNext.x += bX ? tDelta.x : 0.0;
        tNext.y += bY ? tDelta.y : 0.0;
        tNext.z += bZ ? tDelta.z : 0.0;
    }
    return false;
}

public bool streamVoxelTraceBrickDDASoft(
    float3 rayOrigin,
    float3 rayDir,
    uint2 reverseBrickBits,
    uint3 brickMax,
    float bias,
    float softEdgeNoise,
    out uint outVoxelIndex,
    out float outHitT)
{
    return streamVoxelTraceBrickDDACoverage(
        rayOrigin, rayDir, reverseBrickBits, brickMax, bias,
        softEdgeNoise >= 0.0 ? softEdgeNoise : 0.0,
        softEdgeNoise >= 0.0,
        0xffffffffu, 0u, 0xffffffffu,
        outVoxelIndex, outHitT);
}

public bool streamVoxelTraceBrickDDA(
    float3 rayOrigin,
    float3 rayDir,
    uint2 reverseBrickBits,
    uint3 brickMax,
    float bias,
    out uint outVoxelIndex,
    out float outHitT)
{
    return streamVoxelTraceBrickDDASoft(
        rayOrigin, rayDir, reverseBrickBits, brickMax, bias, -1.0, outVoxelIndex, outHitT);
}

// RayQuery-bounded 4x4x4 Brick DDA in Brick-local voxel coordinates [0, brickMax].
// Clamps traversal strictly to [rayTMin, rayTMax) so procedural RayQuery hits never
// self-intersect below TMin or overwrite a closer committed hit above rayTMax.
public bool streamVoxelTraceBrickDDARange(
    float3 rayOrigin,
    float3 rayDir,
    uint2 reverseBrickBits,
    uint3 brickMax,
    float rayTMin,
    float rayTMax,
    out uint outVoxelIndex,
    out float outHitT)
{
    outVoxelIndex = 0u;
    outHitT = rayTMax;
    if (!(rayTMax > rayTMin)) {
        return false;
    }

    const float eps = 1e-7;
    float3 safeDir = float3(
        abs(rayDir.x) < eps ? (rayDir.x >= 0.0 ? eps : -eps) : rayDir.x,
        abs(rayDir.y) < eps ? (rayDir.y >= 0.0 ? eps : -eps) : rayDir.y,
        abs(rayDir.z) < eps ? (rayDir.z >= 0.0 ? eps : -eps) : rayDir.z);
    float3 invDir = 1.0 / safeDir;

    float2 boxInterval = streamVoxelIntersectBox(rayOrigin, invDir, float3(0.0), float3(brickMax));
    float tEnter = max(boxInterval.x, rayTMin);
    float tExit = min(boxInterval.y, rayTMax);
    if (tEnter >= tExit) {
        return false;
    }

    // Small inward nudge inside brick bounds avoids boundary floor() snap out-of-range.
    float stepEps = min(1e-4 / max(length(safeDir), 1e-4), 0.25 * (tExit - tEnter));
    float tCurr = tEnter + stepEps;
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

    [unroll]
    for (uint iter = 0u; iter < 10u; ++iter) {
        uint word = voxelIdx < 32u ? reverseBrickBits.y : reverseBrickBits.x;
        int hitSign = int(word << (voxelIdx & 31u));
        if (hitSign < 0) {
            float tNextMin = min(tNext.x, min(tNext.y, tNext.z));
            float hitT = iter == 0u ? tEnter : tCurr;
            hitT = clamp(hitT, rayTMin, min(tNextMin, tExit));
            if (hitT < rayTMax) {
                outVoxelIndex = voxelIdx;
                outHitT = hitT;
                return true;
            }
            return false;
        }

        float tStep = min(tNext.x, min(tNext.y, tNext.z));
        bool bX = tNext.x <= min(tNext.y, tNext.z);
        bool bY = !bX && (tNext.y <= tNext.z);
        bool bZ = !bX && !bY;

        tCurr = tStep;
        if (tCurr >= tExit) {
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

// Loads a static or dynamic StreamVoxelInstance from a StreamVoxelRayGeometry BDA sidecar.
public bool streamVoxelLoadRayInstanceBDA(
    StreamVoxelRayGeometry geom,
    uint rayInstanceId,
    out StreamVoxelInstance outInst)
{
    outInst = (StreamVoxelInstance)0;
    if ((geom.flags & 1u) == 0u || geom.clusters == 0u || geom.bricks == 0u) {
        return false;
    }
    bool isDynamic = (rayInstanceId & kStreamVoxelRayDynamicBit) != 0u;
    uint instIdx = rayInstanceId & kStreamVoxelRayIndexMask;
    if (isDynamic) {
        if (geom.dynamicInstances == 0u || instIdx >= geom.dynamicInstanceCapacity) {
            return false;
        }
        outInst = ((StreamVoxelInstance*)geom.dynamicInstances)[instIdx];
    } else {
        if (geom.staticInstances == 0u || instIdx >= geom.staticInstanceCount) {
            return false;
        }
        outInst = ((StreamVoxelInstance*)geom.staticInstances)[instIdx];
    }
    return (outInst.flags & kStreamVoxelInstFlagVisible) != 0u && outInst.clusterIndex < geom.clusterCount;
}

// Evaluates exact 4x4x4 Brick DDA for a CANDIDATE_PROCEDURAL_PRIMITIVE RayQuery hit
// using the hardware object-space ray (CandidateObjectRayOrigin/Direction).
public bool streamVoxelIntersectCandidateBDA(
    StreamVoxelRayGeometry geom,
    uint candidateInstanceId,
    uint localBrickIndex,
    float3 objRayOrigin,
    float3 objRayDir,
    float tMin,
    float tMax,
    out uint outVoxelLocalIndex,
    out float outHitT)
{
    outVoxelLocalIndex = 0u;
    outHitT = tMax;
    StreamVoxelInstance inst;
    if (!streamVoxelLoadRayInstanceBDA(geom, candidateInstanceId, inst)) {
        return false;
    }
    StreamVoxelCluster cluster = ((StreamVoxelCluster*)geom.clusters)[inst.clusterIndex];
    if (localBrickIndex >= cluster.brickCount || cluster.voxelSize <= 0.0) {
        return false;
    }
    uint brickIdx = cluster.brickOffset + localBrickIndex;
    if (brickIdx >= geom.brickCount) {
        return false;
    }
    StreamVoxelBrick rawBrick = ((StreamVoxelBrick*)geom.bricks)[brickIdx];
    if ((rawBrick.reverseBrickBitsLo | rawBrick.reverseBrickBitsHi) == 0u) {
        return false;
    }
    DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(rawBrick);
    float rcpVoxelSize = 1.0 / max(cluster.voxelSize, 1e-6);
    float3 roLocal = objRayOrigin * rcpVoxelSize - float3(brick.startPos);
    float3 rdLocal = objRayDir * rcpVoxelSize;
    return streamVoxelTraceBrickDDARange(
        roLocal, rdLocal, brick.reverseBrickBits, brick.brickMax, tMin, tMax, outVoxelLocalIndex, outHitT);
}

// Decodes object-space normal, UV, and resolved materialIndex for a committed procedural voxel hit.
public bool streamVoxelDecodeRayHitBDA(
    StreamVoxelRayGeometry geom,
    uint committedInstanceId,
    uint localBrickIndex,
    uint voxelLocalIndex,
    out float3 outLocalNormal,
    out float2 outUV,
    out uint outMaterialIndex)
{
    outLocalNormal = float3(0.0, 1.0, 0.0);
    outUV = float2(0.0, 0.0);
    outMaterialIndex = 0u;
    StreamVoxelInstance inst;
    if (!streamVoxelLoadRayInstanceBDA(geom, committedInstanceId, inst)) {
        return false;
    }
    StreamVoxelCluster cluster = ((StreamVoxelCluster*)geom.clusters)[inst.clusterIndex];
    if (localBrickIndex >= cluster.brickCount) {
        return false;
    }
    uint brickIdx = cluster.brickOffset + localBrickIndex;
    if (brickIdx >= geom.brickCount) {
        return false;
    }
    DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(((StreamVoxelBrick*)geom.bricks)[brickIdx]);
    uint attrIdx = cluster.attrBaseOffset + brick.vertOffset +
        streamVoxelPrefixSum64(brick.reverseBrickBits, voxelLocalIndex & 63u);
    uint resolvedMat = inst.materialOverrideIndex != kStreamVoxelInvalidIndex
        ? inst.materialOverrideIndex
        : cluster.materialIndex;
    if (geom.attributes != 0u && attrIdx < geom.attributeCount) {
        StreamVoxelAttribute attr = ((StreamVoxelAttribute*)geom.attributes)[attrIdx];
        outLocalNormal = streamVoxelUnpackNormal(attr.packedNormal);
        outUV = streamVoxelUnpackUV(attr.packedUV);
        if (attr.materialIndex != kStreamVoxelInvalidIndex &&
            inst.materialOverrideIndex == kStreamVoxelInvalidIndex) {
            resolvedMat = attr.materialIndex;
        }
    }
    outMaterialIndex = resolvedMat;
    return true;
}

} // namespace Metallic.GPUDriven
