#language slang 2026
implementing GPUDriven;

namespace Metallic.GPUDriven
{
// ============================================================================
// Pipeline-Native Nanite / Stream Skinning (Immutable Resident Pages)
// ============================================================================
// Mirrors Source/Runtime/Render/Core/StreamSkinningParameters.h bit-for-bit.
// Shared across HW Mesh, OIT Mesh, ToonOverlay Mesh, SW Compute Raster,
// Cooperative SW Raster, Exact Cluster Classification, and Visibility Deferred
// Surface Decode so HW/SW silhouettes and temporal motion vectors are bit-exact.

public static const uint kStreamSkinFlagEnabled           = 1u << 0u;
public static const uint kStreamSkinFlagDualQuaternion    = 1u << 1u;
public static const uint kStreamSkinFlagProceduralWind    = 1u << 2u;
public static const uint kStreamSkinFlagRecomputeTangents = 1u << 3u;
public static const uint kStreamSkinFlagRecomputeAbsolute = 1u << 4u;

public struct StreamSkinningBone
{
    public float4 row0;
    public float4 row1;
    public float4 row2;
    public float4 dqReal;
    public float4 dqDual;
};

public struct StreamSkinningVertexWeight
{
    public uint joints01;
    public uint joints23;
    public uint weights01;
    public uint weights23;
};

public struct StreamSkinningInstanceHeader
{
    public uint flags;
    public uint boneCount;
    public uint currBoneOffset;
    public uint prevBoneOffset;
    public float boundsPadding;
    public float windPhase;
    public float prevWindPhase;
    public float windStrength;
};

public struct StreamSkinningHandles
{
    public uint instancesBuffer;
    public uint bonesBuffer;
    public uint weightsBuffer;
    public uint pageTableBuffer;
};

float3 streamSkinSafeNormalize(float3 v, float3 fallback)
{
    float l2 = dot(v, v);
    return l2 > 1e-12 ? (v * rsqrt(l2)) : fallback;
}

float3 streamSkinQuatRotate(float4 q, float3 v)
{
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

public StreamSkinningInstanceHeader loadStreamSkinInstance(uint instancesBufferHandle, uint gpuSceneInstanceIndex)
{
    StreamSkinningInstanceHeader header = (StreamSkinningInstanceHeader)0;
    if (instancesBufferHandle == 0xffffffffu) { return header; }
    StructuredBuffer<StreamSkinningInstanceHeader> headers =
        resolveUniform(ResourceHandle<StructuredBuffer<StreamSkinningInstanceHeader>>(instancesBufferHandle));
    uint count, stride;
    headers.GetDimensions(count, stride);
    if (gpuSceneInstanceIndex >= count) { return header; }
    return headers[gpuSceneInstanceIndex];
}

void evaluateProceduralWindDeform(
    StreamSkinningInstanceHeader header,
    bool usePrevious,
    float3 localPos,
    float3 localNormal,
    float3 localTangent,
    bool deformFrame,
    out float3 outPos,
    out float3 outNormal,
    out float3 outTangent)
{
    float h = max(localPos.y, 0.0);
    float denom = 1.0 + 0.25 * h;
    float bend = (h * h) / denom;
    float phase = usePrevious ? header.prevWindPhase : header.windPhase;
    float amp = header.windStrength;
    float sx = sin(phase + localPos.z * 0.7) * amp;
    float sz = cos(phase * 0.73 + localPos.x * 0.7) * (amp * 0.6);
    outPos = localPos + float3(sx * bend, -0.15 * (sx * sx + sz * sz) * bend, sz * bend);
    outNormal = localNormal;
    outTangent = localTangent;
    if (deformFrame && h > 1e-4) {
        // Approximate local column-frame shear from d(outPos)/dy so foliage normals
        // tilt consistently with bending stems/branches.
        float dbendDy = (h * (2.0 + 0.25 * h)) / (denom * denom);
        float dxDy = sx * dbendDy;
        float dzDy = sz * dbendDy;
        // Inverse-transpose of shear matrix [[1, dxDy, 0], [0, 1, 0], [0, dzDy, 1]]
        // maps normal (nx, ny, nz) -> (nx, ny - dxDy*nx - dzDy*nz, nz).
        outNormal = streamSkinSafeNormalize(
            float3(localNormal.x, localNormal.y - dxDy * localNormal.x - dzDy * localNormal.z, localNormal.z),
            localNormal);
        float3 shearedTan = float3(
            localTangent.x + dxDy * localTangent.y,
            localTangent.y,
            localTangent.z + dzDy * localTangent.y);
        outTangent = streamSkinSafeNormalize(shearedTan - outNormal * dot(outNormal, shearedTan), localTangent);
    }
}

void evaluateSkeletalDeform(
    StreamSkinningHandles handles,
    StreamSkinningInstanceHeader header,
    uint pageIndex,
    uint pageVertexIndex,
    bool usePrevious,
    float3 localPos,
    float3 localNormal,
    float3 localTangent,
    bool deformFrame,
    out float3 outPos,
    out float3 outNormal,
    out float3 outTangent)
{
    outPos = localPos;
    outNormal = localNormal;
    outTangent = localTangent;
    if (header.boneCount == 0u ||
        handles.bonesBuffer == 0xffffffffu ||
        handles.weightsBuffer == 0xffffffffu ||
        handles.pageTableBuffer == 0xffffffffu) {
        return;
    }

    StructuredBuffer<uint> pageTable =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(handles.pageTableBuffer));
    uint pageTableCount, pageTableStride;
    pageTable.GetDimensions(pageTableCount, pageTableStride);
    if (pageIndex >= pageTableCount) { return; }
    uint weightBase = pageTable[pageIndex];
    if (weightBase == 0xffffffffu) { return; }

    StructuredBuffer<StreamSkinningVertexWeight> weightsBuf =
        resolveUniform(ResourceHandle<StructuredBuffer<StreamSkinningVertexWeight>>(handles.weightsBuffer));
    uint weightCount, weightStride;
    weightsBuf.GetDimensions(weightCount, weightStride);
    uint weightIdx = weightBase + pageVertexIndex;
    if (weightIdx >= weightCount) { return; }

    StreamSkinningVertexWeight vw = weightsBuf[weightIdx];
    float4 w = float4(
        float(vw.weights01 & 0xffffu),
        float((vw.weights01 >> 16u) & 0xffffu),
        float(vw.weights23 & 0xffffu),
        float((vw.weights23 >> 16u) & 0xffffu)) * (1.0 / 65535.0);
    float wSum = w.x + w.y + w.z + w.w;
    if (wSum < 1e-6) { return; }
    w /= wSum;

    uint4 joints = uint4(
        vw.joints01 & 0xffffu,
        (vw.joints01 >> 16u) & 0xffffu,
        vw.joints23 & 0xffffu,
        (vw.joints23 >> 16u) & 0xffffu);
    uint maxBone = header.boneCount - 1u;
    uint boneBase = usePrevious ? header.prevBoneOffset : header.currBoneOffset;
    uint4 bi = boneBase + min(joints, uint4(maxBone));

    StructuredBuffer<StreamSkinningBone> bones =
        resolveUniform(ResourceHandle<StructuredBuffer<StreamSkinningBone>>(handles.bonesBuffer));

    if ((header.flags & kStreamSkinFlagDualQuaternion) != 0u) {
        StreamSkinningBone b0 = bones[bi.x];
        float4 q0 = b0.dqReal;
        float4 dqR = q0 * w.x;
        float4 dqD = b0.dqDual * w.x;
        if (w.y > 0.0) {
            StreamSkinningBone b1 = bones[bi.y];
            float s1 = dot(q0, b1.dqReal) < 0.0 ? -w.y : w.y;
            dqR += b1.dqReal * s1;
            dqD += b1.dqDual * s1;
        }
        if (w.z > 0.0) {
            StreamSkinningBone b2 = bones[bi.z];
            float s2 = dot(q0, b2.dqReal) < 0.0 ? -w.z : w.z;
            dqR += b2.dqReal * s2;
            dqD += b2.dqDual * s2;
        }
        if (w.w > 0.0) {
            StreamSkinningBone b3 = bones[bi.w];
            float s3 = dot(q0, b3.dqReal) < 0.0 ? -w.w : w.w;
            dqR += b3.dqReal * s3;
            dqD += b3.dqDual * s3;
        }
        float invLen = rsqrt(max(dot(dqR, dqR), 1e-12));
        dqR *= invLen;
        dqD *= invLen;
        dqD -= dot(dqR, dqD) * dqR;
        float3 trans = 2.0 * (dqR.w * dqD.xyz - dqD.w * dqR.xyz + cross(dqR.xyz, dqD.xyz));
        outPos = streamSkinQuatRotate(dqR, localPos) + trans;
        if (deformFrame) {
            outNormal = streamSkinSafeNormalize(streamSkinQuatRotate(dqR, localNormal), localNormal);
            outTangent = streamSkinSafeNormalize(streamSkinQuatRotate(dqR, localTangent), localTangent);
        }
    } else {
        StreamSkinningBone b0 = bones[bi.x];
        float4 r0 = b0.row0 * w.x;
        float4 r1 = b0.row1 * w.x;
        float4 r2 = b0.row2 * w.x;
        if (w.y > 0.0) {
            StreamSkinningBone b1 = bones[bi.y];
            r0 += b1.row0 * w.y; r1 += b1.row1 * w.y; r2 += b1.row2 * w.y;
        }
        if (w.z > 0.0) {
            StreamSkinningBone b2 = bones[bi.z];
            r0 += b2.row0 * w.z; r1 += b2.row1 * w.z; r2 += b2.row2 * w.z;
        }
        if (w.w > 0.0) {
            StreamSkinningBone b3 = bones[bi.w];
            r0 += b3.row0 * w.w; r1 += b3.row1 * w.w; r2 += b3.row2 * w.w;
        }
        float4 p4 = float4(localPos, 1.0);
        outPos = float3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
        if (deformFrame) {
            outNormal = streamSkinSafeNormalize(float3(dot(r0.xyz, localNormal), dot(r1.xyz, localNormal), dot(r2.xyz, localNormal)), localNormal);
            outTangent = streamSkinSafeNormalize(float3(dot(r0.xyz, localTangent), dot(r1.xyz, localTangent), dot(r2.xyz, localTangent)), localTangent);
        }
    }
}

public void deformStreamLocalVertex(
    StreamSkinningHandles handles,
    StreamSkinningInstanceHeader header,
    uint pageIndex,
    uint pageVertexIndex,
    bool usePrevious,
    float3 localPos,
    float3 localNormal,
    float3 localTangent,
    bool deformFrame,
    out float3 outPos,
    out float3 outNormal,
    out float3 outTangent)
{
    outPos = localPos;
    outNormal = localNormal;
    outTangent = localTangent;
    if ((header.flags & kStreamSkinFlagEnabled) == 0u) { return; }

    if (header.boneCount > 0u) {
        evaluateSkeletalDeform(handles, header, pageIndex, pageVertexIndex, usePrevious,
            outPos, outNormal, outTangent, deformFrame, outPos, outNormal, outTangent);
    }
    if ((header.flags & kStreamSkinFlagProceduralWind) != 0u) {
        evaluateProceduralWindDeform(header, usePrevious,
            outPos, outNormal, outTangent, deformFrame, outPos, outNormal, outTangent);
    }
}

public float3 deformStreamLocalPosition(
    StreamSkinningHandles handles,
    StreamSkinningInstanceHeader header,
    uint pageIndex,
    uint pageVertexIndex,
    bool usePrevious,
    float3 localPos)
{
    if ((header.flags & kStreamSkinFlagEnabled) == 0u) { return localPos; }
    float3 outPos, ignoredN, ignoredT;
    deformStreamLocalVertex(handles, header, pageIndex, pageVertexIndex, usePrevious,
        localPos, float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), false,
        outPos, ignoredN, ignoredT);
    return outPos;
}

// ============================================================================
// Buffer Device Address (BDA) Variants for CLAS Skinning & Ray Hit Decoding
// ============================================================================
// Shares exact DQS/LBS/wind math with the bindless handle path without adding
// extra descriptors to Ray Tracing or Lumen HWRT parameter packets.

public StreamSkinningInstanceHeader loadStreamSkinInstanceBDA(
    uint64_t skinInstancesAddr,
    uint instanceCount,
    uint gpuSceneInstanceIndex)
{
    StreamSkinningInstanceHeader header = (StreamSkinningInstanceHeader)0;
    if (skinInstancesAddr == 0u || gpuSceneInstanceIndex >= instanceCount) { return header; }
    return ((StreamSkinningInstanceHeader*)skinInstancesAddr)[gpuSceneInstanceIndex];
}

void evaluateSkeletalDeformBDA(
    uint64_t skinBonesAddr,
    uint boneCount,
    uint64_t skinWeightsAddr,
    uint weightCount,
    uint64_t skinPageTableAddr,
    uint pageCount,
    StreamSkinningInstanceHeader header,
    uint pageIndex,
    uint pageVertexIndex,
    bool usePrevious,
    float3 localPos,
    float3 localNormal,
    float3 localTangent,
    bool deformFrame,
    out float3 outPos,
    out float3 outNormal,
    out float3 outTangent)
{
    outPos = localPos;
    outNormal = localNormal;
    outTangent = localTangent;
    if (header.boneCount == 0u ||
        skinBonesAddr == 0u || boneCount == 0u ||
        skinWeightsAddr == 0u || weightCount == 0u ||
        skinPageTableAddr == 0u || pageIndex >= pageCount) {
        return;
    }

    uint weightBase = ((uint*)skinPageTableAddr)[pageIndex];
    if (weightBase == 0xffffffffu) { return; }
    uint weightIdx = weightBase + pageVertexIndex;
    if (weightIdx >= weightCount) { return; }

    StreamSkinningVertexWeight vw = ((StreamSkinningVertexWeight*)skinWeightsAddr)[weightIdx];
    float4 w = float4(
        float(vw.weights01 & 0xffffu),
        float((vw.weights01 >> 16u) & 0xffffu),
        float(vw.weights23 & 0xffffu),
        float((vw.weights23 >> 16u) & 0xffffu)) * (1.0 / 65535.0);
    float wSum = w.x + w.y + w.z + w.w;
    if (wSum < 1e-6) { return; }
    w /= wSum;

    uint4 joints = uint4(
        vw.joints01 & 0xffffu,
        (vw.joints01 >> 16u) & 0xffffu,
        vw.joints23 & 0xffffu,
        (vw.joints23 >> 16u) & 0xffffu);
    uint maxBone = header.boneCount - 1u;
    uint boneBase = usePrevious ? header.prevBoneOffset : header.currBoneOffset;
    uint4 bi = min(boneBase + min(joints, uint4(maxBone)), uint4(boneCount - 1u));

    let bones = (StreamSkinningBone*)skinBonesAddr;
    if ((header.flags & kStreamSkinFlagDualQuaternion) != 0u) {
        StreamSkinningBone b0 = bones[bi.x];
        float4 q0 = b0.dqReal;
        float4 dqR = q0 * w.x;
        float4 dqD = b0.dqDual * w.x;
        if (w.y > 0.0) {
            StreamSkinningBone b1 = bones[bi.y];
            float s1 = dot(q0, b1.dqReal) < 0.0 ? -w.y : w.y;
            dqR += b1.dqReal * s1;
            dqD += b1.dqDual * s1;
        }
        if (w.z > 0.0) {
            StreamSkinningBone b2 = bones[bi.z];
            float s2 = dot(q0, b2.dqReal) < 0.0 ? -w.z : w.z;
            dqR += b2.dqReal * s2;
            dqD += b2.dqDual * s2;
        }
        if (w.w > 0.0) {
            StreamSkinningBone b3 = bones[bi.w];
            float s3 = dot(q0, b3.dqReal) < 0.0 ? -w.w : w.w;
            dqR += b3.dqReal * s3;
            dqD += b3.dqDual * s3;
        }
        float invLen = rsqrt(max(dot(dqR, dqR), 1e-12));
        dqR *= invLen;
        dqD *= invLen;
        dqD -= dot(dqR, dqD) * dqR;
        float3 trans = 2.0 * (dqR.w * dqD.xyz - dqD.w * dqR.xyz + cross(dqR.xyz, dqD.xyz));
        outPos = streamSkinQuatRotate(dqR, localPos) + trans;
        if (deformFrame) {
            outNormal = streamSkinSafeNormalize(streamSkinQuatRotate(dqR, localNormal), localNormal);
            outTangent = streamSkinSafeNormalize(streamSkinQuatRotate(dqR, localTangent), localTangent);
        }
    } else {
        StreamSkinningBone b0 = bones[bi.x];
        float4 r0 = b0.row0 * w.x;
        float4 r1 = b0.row1 * w.x;
        float4 r2 = b0.row2 * w.x;
        if (w.y > 0.0) {
            StreamSkinningBone b1 = bones[bi.y];
            r0 += b1.row0 * w.y; r1 += b1.row1 * w.y; r2 += b1.row2 * w.y;
        }
        if (w.z > 0.0) {
            StreamSkinningBone b2 = bones[bi.z];
            r0 += b2.row0 * w.z; r1 += b2.row1 * w.z; r2 += b2.row2 * w.z;
        }
        if (w.w > 0.0) {
            StreamSkinningBone b3 = bones[bi.w];
            r0 += b3.row0 * w.w; r1 += b3.row1 * w.w; r2 += b3.row2 * w.w;
        }
        float4 p4 = float4(localPos, 1.0);
        outPos = float3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
        if (deformFrame) {
            outNormal = streamSkinSafeNormalize(float3(dot(r0.xyz, localNormal), dot(r1.xyz, localNormal), dot(r2.xyz, localNormal)), localNormal);
            outTangent = streamSkinSafeNormalize(float3(dot(r0.xyz, localTangent), dot(r1.xyz, localTangent), dot(r2.xyz, localTangent)), localTangent);
        }
    }
}

public void deformStreamLocalVertexBDA(
    uint64_t skinBonesAddr,
    uint boneCount,
    uint64_t skinWeightsAddr,
    uint weightCount,
    uint64_t skinPageTableAddr,
    uint pageCount,
    StreamSkinningInstanceHeader header,
    uint pageIndex,
    uint pageVertexIndex,
    bool usePrevious,
    float3 localPos,
    float3 localNormal,
    float3 localTangent,
    bool deformFrame,
    out float3 outPos,
    out float3 outNormal,
    out float3 outTangent)
{
    outPos = localPos;
    outNormal = localNormal;
    outTangent = localTangent;
    if ((header.flags & kStreamSkinFlagEnabled) == 0u) { return; }

    if (header.boneCount > 0u) {
        evaluateSkeletalDeformBDA(skinBonesAddr, boneCount, skinWeightsAddr, weightCount,
            skinPageTableAddr, pageCount, header, pageIndex, pageVertexIndex, usePrevious,
            outPos, outNormal, outTangent, deformFrame, outPos, outNormal, outTangent);
    }
    if ((header.flags & kStreamSkinFlagProceduralWind) != 0u) {
        evaluateProceduralWindDeform(header, usePrevious,
            outPos, outNormal, outTangent, deformFrame, outPos, outNormal, outTangent);
    }
}

public float3 deformStreamLocalPositionBDA(
    uint64_t skinBonesAddr,
    uint boneCount,
    uint64_t skinWeightsAddr,
    uint weightCount,
    uint64_t skinPageTableAddr,
    uint pageCount,
    StreamSkinningInstanceHeader header,
    uint pageIndex,
    uint pageVertexIndex,
    bool usePrevious,
    float3 localPos)
{
    if ((header.flags & kStreamSkinFlagEnabled) == 0u) { return localPos; }
    float3 outPos, ignoredN, ignoredT;
    deformStreamLocalVertexBDA(skinBonesAddr, boneCount, skinWeightsAddr, weightCount,
        skinPageTableAddr, pageCount, header, pageIndex, pageVertexIndex, usePrevious,
        localPos, float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), false,
        outPos, ignoredN, ignoredT);
    return outPos;
}

} // namespace Metallic.GPUDriven
