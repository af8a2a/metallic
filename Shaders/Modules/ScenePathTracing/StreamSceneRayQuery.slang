implementing SceneRayTraversal;

import Core;
import GPUDriven;
import Material;
import MaterialProgram;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
using Metallic;
using Metallic.GPUDriven;
using Metallic.Material;
using Metallic.SceneSurface;
using Metallic.ScenePath;
import StreamRayGeometry;
#if METALLIC_PT_RAY_PIPELINE
import StreamRayHit;
#endif
using Metallic.StreamGeometry;

namespace Metallic.ScenePathTracing
{
#include "../../Interop/MeshletStreamBLAS.h"

#if SHARC_UPDATE
public RaytracingAccelerationStructure sceneAccelerationStructure()
{
    return resolveAccelerationStructure(getSceneResourceParameters().scene);
}
#else
public RaytracingAccelerationStructure sceneAccelerationStructure()
{
    return resolveAccelerationStructure(getSceneResourceParameterField<uint64_t>(kSceneSceneOffset));
}
#endif

public bool streamRayGeometryChanged()
{
#if SHARC_UPDATE
    StructuredBuffer<uint> changes = resolveBuffer<StructuredBuffer<uint>>(getSceneResourceParameters().rayStreamChanges);
#else
    StructuredBuffer<uint> changes = resolveBuffer<StructuredBuffer<uint>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneRayStreamChangesOffset));
#endif
    return changes[METALLIC_STREAM_BLAS_SEMANTIC_CHANGE_WORD] != 0u;
}

public float3 accumulateStreamPathTrace(uint2 pixel, float3 color, ScenePathTracePush push)
{
    // Actual cut changes reset globally, including offscreen geometry that can
    // affect reflections and shadows. AS address changes do not change radiance.
    // Store the effective frame count in history so a GPU reset remains valid
    // on the following frame, independently of the CPU accumulation counter.
    float count = 1.0;
    if (push.hasHistory != 0u && !streamRayGeometryChanged()) {
        float4 previous = sceneHistoryPrevious()[pixel];
        count = min(previous.a + 1.0, 16777216.0);
        color = lerp(previous.rgb, color, rcp(count));
    }
    sceneHistoryCurrent()[pixel] = float4(color, count);
    return color;
}

public bool streamRayAlphaAccepts(uint instanceIndex, uint clusterId, uint triangle, float2 bary,
    Ray ray, float t, ScenePathTracePush push)
{
    uint materialIndex;
    if (!streamRayMaterialIndex(instanceIndex, materialIndex)) { return false; }
    if (materialIndex >= sceneMaterialCount()) { return false; }
    MaterialCoverageParameters material = sceneMaterialCoverageParameters(loadSceneMaterial(materialIndex));
    if (material.alphaMode < 0.5) { return true; }
    float2 texcoord = streamRayTexcoord(clusterId, triangle, bary);
    return evaluateSceneCoverage(materialIndex, material, texcoord, push).accepted;
}

public bool streamRayLoadVoxelSidecar(out StreamVoxelRayGeometry outGeom)
{
    outGeom = (StreamVoxelRayGeometry)0;
#if SHARC_UPDATE
    StructuredBuffer<uint> changes = resolveBuffer<StructuredBuffer<uint>>(getSceneResourceParameters().rayStreamChanges);
#else
    StructuredBuffer<uint> changes = resolveBuffer<StructuredBuffer<uint>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneRayStreamChangesOffset));
#endif
    uint count, stride;
    changes.GetDimensions(count, stride);
    if (count < METALLIC_STREAM_BLAS_HEADER_WORDS) { return false; }
    uint64_t address = uint64_t(changes[METALLIC_STREAM_BLAS_VOXEL_ADDRESS_WORD]) |
        (uint64_t(changes[METALLIC_STREAM_BLAS_VOXEL_ADDRESS_WORD + 1u]) << 32u);
    if (address == 0u) { return false; }
    outGeom = *((StreamVoxelRayGeometry*)address);
    return (outGeom.flags & 1u) != 0u;
}

float3 transformStreamVoxelNormalToWorld(float3x4 objectToWorld, float3 localNormal, float3 fallback)
{
    float3 w0 = mul(objectToWorld, float4(1.0, 0.0, 0.0, 0.0));
    float3 w1 = mul(objectToWorld, float4(0.0, 1.0, 0.0, 0.0));
    float3 w2 = mul(objectToWorld, float4(0.0, 0.0, 1.0, 0.0));
    float3 c0 = cross(w1, w2);
    float3 c1 = cross(w2, w0);
    float3 c2 = cross(w0, w1);
    float detSign = dot(w0, c0) < 0.0 ? -1.0 : 1.0;
    float3 worldN = (c0 * localNormal.x + c1 * localNormal.y + c2 * localNormal.z) * detSign;
    float len2 = dot(worldN, worldN);
    return len2 > 1e-24 ? worldN * rsqrt(len2) : fallback;
}

public bool decodeStreamVoxelRayHit(
    StreamVoxelRayGeometry geom,
    uint committedInstanceId,
    uint localBrickIndex,
    uint voxelLocalIndex,
    float3x4 objectToWorld,
    Ray ray,
    float hitT,
    out HitInfo hit)
{
    hit = (HitInfo)0;
    float3 localN;
    float2 uv;
    uint matIdx;
    if (!streamVoxelDecodeRayHitBDA(geom, committedInstanceId, localBrickIndex, voxelLocalIndex, localN, uv, matIdx)) {
        return false;
    }
    float3 worldN = transformStreamVoxelNormalToWorld(objectToWorld, localN, -ray.direction);
    if (dot(worldN, ray.direction) > 0.0) {
        worldN = -worldN;
    }
    float3 refAxis = abs(worldN.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(refAxis, worldN));
    float3 bitangent = cross(worldN, tangent);

    hit.t = hitT;
    hit.position = ray.origin + ray.direction * hitT;
    hit.geometryNormal = worldN;
    hit.normal = worldN;
    hit.tangent = float4(tangent, 1.0);
    hit.bitangent = bitangent;
    hit.texcoord = uv;
    hit.materialIndex = matIdx;
    hit.instanceIndex = committedInstanceId;
    hit.primitiveIndex = localBrickIndex;
    hit.triangleIndex = voxelLocalIndex;
    hit.rayConeLodConstant = 0.0;
    hit.frontFace = true;
    return true;
}

#if !METALLIC_PT_RAY_PIPELINE
// The host flag belongs to the same immutable material publication as the
// bound material buffer. All materials use builtin opaque, nontransmitting
// transport; no Coverage callbacks or ordered material hits are needed.
public bool traceStrictOpaqueShadow(Ray ray, float nearDistance, float farDistance)
{
    // The transport caller accepts t < farDistance. Keep the original interval:
    // shrinking TMax by one ULP can reject an intersection accepted by the
    // original traversal even when its reported float t is below farDistance.
    if (farDistance <= nearDistance) { return false; }
    RayDesc desc;
    desc.Origin = ray.origin;
    desc.Direction = ray.direction;
    desc.TMin = nearDistance;
    desc.TMax = farDistance;

    StreamVoxelRayGeometry voxelGeom;
    if (streamRayLoadVoxelSidecar(voxelGeom)) {
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
        query.TraceRayInline(sceneAccelerationStructure(),
            RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xff, desc);
        while (query.Proceed()) {
            uint candType = query.CandidateType();
            if (candType == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                query.CommitNonOpaqueTriangleHit();
            } else if (candType == CANDIDATE_PROCEDURAL_PRIMITIVE &&
                (query.CandidateInstanceID() & kStreamVoxelRayInstanceIdBit) != 0u) {
                uint candVoxelIdx = 0u;
                float candT = query.CommittedRayT();
                if (streamVoxelIntersectCandidateBDA(
                        voxelGeom,
                        query.CandidateInstanceID(),
                        query.CandidatePrimitiveIndex(),
                        query.CandidateObjectRayOrigin(),
                        query.CandidateObjectRayDirection(),
                        desc.TMin,
                        query.CommittedRayT(),
                        candVoxelIdx,
                        candT)) {
                    query.CommitProceduralPrimitiveHit(candT);
                }
            }
        }
        return query.CommittedStatus() != COMMITTED_NOTHING && query.CommittedRayT() < farDistance;
    }

    {
        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
        query.TraceRayInline(sceneAccelerationStructure(),
            RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xff, desc);
        while (query.Proceed()) {}
        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) { return false; }
        if (query.CommittedRayT() < farDistance) { return true; }
    }
    // An endpoint chosen by first-hit traversal must not hide a nearer blocker.
    // Only this boundary case repeats closest traversal; no surface is decoded.
    RayQuery<RAY_FLAG_FORCE_OPAQUE> boundaryQuery;
    boundaryQuery.TraceRayInline(sceneAccelerationStructure(), RAY_FLAG_FORCE_OPAQUE, 0xff, desc);
    while (boundaryQuery.Proceed()) {}
    return boundaryQuery.CommittedStatus() == COMMITTED_TRIANGLE_HIT &&
        boundaryQuery.CommittedRayT() < farDistance;
}
#endif

#if defined(METALLIC_GROOM_RAY_TRACING) && METALLIC_GROOM_RAY_TRACING
public uint decodeGroomSegmentMaterialIndex(uint segIdx)
{
    ByteAddressBuffer segs = sceneGroomSegmentsBuffer();
    uint4 identity = segs.Load4(segIdx * 64u + 48u);
    return kGroomMaterialIndexBit | (identity.z & 0x7fffffffu);
}

public bool intersectGroomSegmentRay(uint segIdx, Ray ray, float tMin, float tMax, out float outHitT)
{
    outHitT = tMax;
    ByteAddressBuffer segs = sceneGroomSegmentsBuffer();
    uint base = segIdx * 64u;
    float4 a = asfloat(segs.Load4(base + 0u));
    float4 b = asfloat(segs.Load4(base + 16u));
    float4 params = asfloat(segs.Load4(base + 32u));
    if (params.z <= 0.0) { return false; }

    float3 p0 = a.xyz;
    float r0 = max(a.w, 1e-5);
    float3 p1 = b.xyz;
    float r1 = max(b.w, 1e-5);
    float3 d = ray.direction;
    float3 v = p1 - p0;
    float dr = r1 - r0;
    float3 w = ray.origin - p0;

    float bestT = tMax;
    bool hitAny = false;

    float vv = dot(v, v);
    float k2 = vv - dr * dr;
    if (k2 > 1e-12) {
        float invK2 = 1.0 / k2;
        float u0 = (dot(v, w) + r0 * dr) * invK2;
        float u1 = dot(v, d) * invK2;
        float3 q0 = w - v * u0;
        float3 q1 = d - v * u1;
        float rho0 = r0 + dr * u0;
        float rho1 = dr * u1;
        float A = dot(q1, q1) - rho1 * rho1;
        float B = dot(q0, q1) - rho0 * rho1;
        if (abs(A) > 1e-12) {
            // Shift ray evaluation to closest approach tCenter = -B/A to avoid
            // FP32 catastrophic cancellation in B^2 - A*C on sub-pixel hair radii.
            float tCenter = -B / A;
            float3 qTc = q0 + q1 * tCenter;
            float rhoTc = rho0 + rho1 * tCenter;
            float delta2 = -(dot(qTc, qTc) - rhoTc * rhoTc) / A;
            if (delta2 >= 0.0) {
                float delta = sqrt(delta2);
                float tNear = tCenter - delta;
                float tFar = tCenter + delta;
                float uNear = u0 + tNear * u1;
                if (tNear >= tMin && tNear < bestT && uNear >= 0.0 && uNear <= 1.0 && (r0 + dr * uNear) > 0.0) {
                    bestT = tNear;
                    hitAny = true;
                } else {
                    float uFar = u0 + tFar * u1;
                    if (tFar >= tMin && tFar < bestT && uFar >= 0.0 && uFar <= 1.0 && (r0 + dr * uFar) > 0.0) {
                        bestT = tFar;
                        hitAny = true;
                    }
                }
            }
        }
    }

    [unroll] for (uint cap = 0u; cap < 2u; ++cap) {
        float3 c = cap == 0u ? p0 : p1;
        float r = cap == 0u ? r0 : r1;
        float3 oc = ray.origin - c;
        float tCenter = -dot(oc, d);
        float3 perp = oc + d * tCenter;
        float discS = r * r - dot(perp, perp);
        if (discS >= 0.0) {
            float s = sqrt(discS);
            float tS = tCenter - s;
            if (tS < tMin) { tS = tCenter + s; }
            if (tS >= tMin && tS < bestT) {
                bestT = tS;
                hitAny = true;
            }
        }
    }

    outHitT = bestT;
    return hitAny;
}

public bool decodeGroomRayHit(uint segIdx, Ray ray, float hitT, out HitInfo hit)
{
    hit = (HitInfo)0;
    ByteAddressBuffer segs = sceneGroomSegmentsBuffer();
    uint base = segIdx * 64u;
    float4 a = asfloat(segs.Load4(base + 0u));
    float4 b = asfloat(segs.Load4(base + 16u));
    float4 params = asfloat(segs.Load4(base + 32u));
    uint4 identity = segs.Load4(base + 48u);

    float3 p0 = a.xyz;
    float3 p1 = b.xyz;
    float3 axis = p1 - p0;
    float axisLen2 = dot(axis, axis);
    float3 tangent = axisLen2 > 1e-12 ? (axis * rsqrt(axisLen2)) : float3(0.0, 1.0, 0.0);

    float3 pos = ray.origin + ray.direction * hitT;
    float u = axisLen2 > 1e-12 ? saturate(dot(pos - p0, axis) / axisLen2) : 0.5;
    float3 spinePos = lerp(p0, p1, u);
    float3 radial = pos - spinePos;
    radial -= tangent * dot(radial, tangent);
    float radialLen2 = dot(radial, radial);
    float3 normalFallback = -ray.direction - tangent * dot(-ray.direction, tangent);
    float fallbackLen2 = dot(normalFallback, normalFallback);
    float3 tangentOrtho = abs(tangent.z) < 0.99
        ? normalize(cross(tangent, float3(0.0, 0.0, 1.0)))
        : normalize(cross(tangent, float3(1.0, 0.0, 0.0)));
    float3 geoNormal = radialLen2 > 1e-14
        ? (radial * rsqrt(radialLen2))
        : (fallbackLen2 > 1e-12 ? (normalFallback * rsqrt(fallbackLen2)) : tangentOrtho);
    float3 bitangent = cross(geoNormal, tangent);
    float bitanLen2 = dot(bitangent, bitangent);
    bitangent = bitanLen2 > 1e-12 ? (bitangent * rsqrt(bitanLen2)) : float3(1.0, 0.0, 0.0);

    hit.t = hitT;
    hit.position = pos;
    hit.geometryNormal = geoNormal;
    hit.normal = geoNormal;
    hit.tangent = float4(tangent, 1.0);
    hit.bitangent = bitangent;
    hit.texcoord = float2(lerp(params.x, params.y, u), 0.5);
    hit.materialIndex = kGroomMaterialIndexBit | (identity.z & 0x7fffffffu);
    hit.instanceIndex = kGroomRayInstanceIdBit;
    hit.primitiveIndex = segIdx;
    hit.triangleIndex = segIdx;
    hit.rayConeLodConstant = 0.0;
    hit.frontFace = dot(geoNormal, ray.direction) <= 0.0;
    return true;
}
#endif

public struct StreamRawHit
{
    public uint instanceId;
    public uint clusterId;
    public uint primitiveId;
    public float2 barycentrics;
    public float t;
};

public bool traceStreamClosest(Ray ray, float nearDistance, float farDistance, ScenePathTracePush push,
    out HitInfo hit, out bool opaqueShadow, bool classifyShadow, bool occlusionOnly, out StreamRawHit rawHit)
{
    hit = (HitInfo)0;
    rawHit = (StreamRawHit)0;
    opaqueShadow = false;
    RayDesc desc;
    desc.Origin = ray.origin; desc.Direction = ray.direction;
    desc.TMin = nearDistance; desc.TMax = farDistance;
    uint instanceIndex, clusterId, triangle;
    float2 bary;
    float hitT;
    // TLAS instances select hardware opaque traversal or software Coverage.
    // Ray flags must not override that classification.
#if METALLIC_PT_RAY_PIPELINE
    StreamRayHit payload = (StreamRayHit)0;
    payload.t = -1.0;
    // One shared triangle hit group and miss record. Keep full closest-hit
    // traversal even for shadows: transparent media are integrated in order
    // by the existing caller, never accumulated in unordered any-hit callbacks.
    TraceRay(sceneAccelerationStructure(), RAY_FLAG_NONE, 0xff, 0, 0, 0, desc, payload);
    if (payload.t < 0.0) { return false; }
    if (occlusionOnly) { return true; }
    instanceIndex = payload.instanceId;
    clusterId = payload.clusterId;
    triangle = payload.primitiveId;
    bary = payload.barycentrics;
    hitT = payload.t;
#elif (defined(METALLIC_SCENE_STRICT_OPAQUE_SHADOWS) && METALLIC_SCENE_STRICT_OPAQUE_SHADOWS) || (defined(METALLIC_SCENE_NO_ALPHA_COVERAGE) && METALLIC_SCENE_NO_ALPHA_COVERAGE)
    StreamVoxelRayGeometry voxelGeom;
    bool hasVoxel = streamRayLoadVoxelSidecar(voxelGeom);
    if (!hasVoxel) {
        RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
        query.TraceRayInline(sceneAccelerationStructure(), RAY_FLAG_FORCE_OPAQUE, 0xff, desc);
        while (query.Proceed()) {}
        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) { return false; }
        // Coverage is already accepted; shadow callers need no committed surface.
        if (occlusionOnly) { return true; }
        instanceIndex = query.CommittedInstanceID();
        clusterId = uint(query.CommittedClusterID());
        triangle = query.CommittedPrimitiveIndex();
        bary = query.CommittedTriangleBarycentrics();
        hitT = query.CommittedRayT();
    } else {
        uint bestVoxelLocalIdx = 0u;
        float bestVoxelT = desc.TMax;
        RayQuery<RAY_FLAG_NONE> query;
        query.TraceRayInline(sceneAccelerationStructure(), RAY_FLAG_NONE, 0xff, desc);
        while (query.Proceed()) {
            uint candType = query.CandidateType();
            if (candType == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                query.CommitNonOpaqueTriangleHit();
            } else if (candType == CANDIDATE_PROCEDURAL_PRIMITIVE &&
                (query.CandidateInstanceID() & kStreamVoxelRayInstanceIdBit) != 0u) {
                uint candVoxelIdx = 0u;
                float candT = query.CommittedRayT();
                if (streamVoxelIntersectCandidateBDA(
                        voxelGeom,
                        query.CandidateInstanceID(),
                        query.CandidatePrimitiveIndex(),
                        query.CandidateObjectRayOrigin(),
                        query.CandidateObjectRayDirection(),
                        desc.TMin,
                        query.CommittedRayT(),
                        candVoxelIdx,
                        candT)) {
                    if (candT < bestVoxelT) {
                        bestVoxelT = candT;
                        bestVoxelLocalIdx = candVoxelIdx;
                    }
                    query.CommitProceduralPrimitiveHit(candT);
                }
            }
        }
        uint committedStatus = query.CommittedStatus();
        if (committedStatus == COMMITTED_NOTHING) { return false; }
        if (committedStatus == COMMITTED_PROCEDURAL_PRIMITIVE_HIT &&
            (query.CommittedInstanceID() & kStreamVoxelRayInstanceIdBit) != 0u) {
            hitT = query.CommittedRayT();
            if (occlusionOnly) { return true; }
            uint voxelInstId = query.CommittedInstanceID();
            uint localBrickIdx = query.CommittedPrimitiveIndex();
            rawHit.instanceId = voxelInstId;
            rawHit.clusterId = 0u;
            rawHit.primitiveId = localBrickIdx;
            rawHit.barycentrics = float2(0.0);
            rawHit.t = hitT;
            if (!decodeStreamVoxelRayHit(voxelGeom, voxelInstId, localBrickIdx, bestVoxelLocalIdx,
                    query.CommittedObjectToWorld3x4(), ray, hitT, hit)) {
                return false;
            }
            if (classifyShadow) {
                SceneMaterialData material = loadSceneMaterial(hit.materialIndex);
                opaqueShadow = material.textureParams.w <= 1.5 && material.glassParams.x == 0.0;
            }
            return true;
        }
        if (committedStatus != COMMITTED_TRIANGLE_HIT) { return false; }
        if (occlusionOnly) { return true; }
        instanceIndex = query.CommittedInstanceID();
        clusterId = uint(query.CommittedClusterID());
        triangle = query.CommittedPrimitiveIndex();
        bary = query.CommittedTriangleBarycentrics();
        hitT = query.CommittedRayT();
    }
#else
    StreamVoxelRayGeometry voxelGeom;
    bool hasVoxel = streamRayLoadVoxelSidecar(voxelGeom);
    uint bestVoxelLocalIdx = 0u;
    float bestVoxelT = desc.TMax;

    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(sceneAccelerationStructure(), RAY_FLAG_NONE, 0xff, desc);
    while (query.Proceed()) {
        uint candType = query.CandidateType();
        if (candType == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            streamRayAlphaAccepts(query.CandidateInstanceID(), uint(query.CandidateClusterID()),
                query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), ray, query.CandidateTriangleRayT(), push)) {
            query.CommitNonOpaqueTriangleHit();
        }
#if defined(METALLIC_GROOM_RAY_TRACING) && METALLIC_GROOM_RAY_TRACING
        else if (candType == CANDIDATE_PROCEDURAL_PRIMITIVE &&
            (query.CandidateInstanceID() & kGroomRayInstanceIdBit) != 0u) {
            float candT;
            if (intersectGroomSegmentRay(query.CandidatePrimitiveIndex(), ray, desc.TMin, query.CommittedRayT(), candT)) {
                query.CommitProceduralPrimitiveHit(candT);
            }
        }
#endif
        else if (hasVoxel && candType == CANDIDATE_PROCEDURAL_PRIMITIVE &&
            (query.CandidateInstanceID() & kStreamVoxelRayInstanceIdBit) != 0u) {
            uint candVoxelIdx = 0u;
            float candT = query.CommittedRayT();
            if (streamVoxelIntersectCandidateBDA(
                    voxelGeom,
                    query.CandidateInstanceID(),
                    query.CandidatePrimitiveIndex(),
                    query.CandidateObjectRayOrigin(),
                    query.CandidateObjectRayDirection(),
                    desc.TMin,
                    query.CommittedRayT(),
                    candVoxelIdx,
                    candT)) {
                if (candT < bestVoxelT) {
                    bestVoxelT = candT;
                    bestVoxelLocalIdx = candVoxelIdx;
                }
                query.CommitProceduralPrimitiveHit(candT);
            }
        }
    }
    uint committedStatus = query.CommittedStatus();
    if (committedStatus == COMMITTED_NOTHING) { return false; }
#if defined(METALLIC_GROOM_RAY_TRACING) && METALLIC_GROOM_RAY_TRACING
    if ((query.CommittedInstanceID() & kGroomRayInstanceIdBit) != 0u) {
        hitT = query.CommittedRayT();
        if (occlusionOnly) { return true; }
        uint segIdx = query.CommittedPrimitiveIndex();
        rawHit.instanceId = query.CommittedInstanceID();
        rawHit.clusterId = 0u;
        rawHit.primitiveId = segIdx;
        rawHit.barycentrics = float2(0.0);
        rawHit.t = hitT;
        if (classifyShadow) {
            opaqueShadow = true;
            hit.t = hitT;
            hit.materialIndex = decodeGroomSegmentMaterialIndex(segIdx);
            return true;
        }
        return decodeGroomRayHit(segIdx, ray, hitT, hit);
    }
#endif
    if (committedStatus == COMMITTED_PROCEDURAL_PRIMITIVE_HIT && hasVoxel &&
        (query.CommittedInstanceID() & kStreamVoxelRayInstanceIdBit) != 0u) {
        hitT = query.CommittedRayT();
        if (occlusionOnly) { return true; }
        uint voxelInstId = query.CommittedInstanceID();
        uint localBrickIdx = query.CommittedPrimitiveIndex();
        rawHit.instanceId = voxelInstId;
        rawHit.clusterId = 0u;
        rawHit.primitiveId = localBrickIdx;
        rawHit.barycentrics = float2(0.0);
        rawHit.t = hitT;
        if (!decodeStreamVoxelRayHit(voxelGeom, voxelInstId, localBrickIdx, bestVoxelLocalIdx,
                query.CommittedObjectToWorld3x4(), ray, hitT, hit)) {
            return false;
        }
        if (classifyShadow) {
            SceneMaterialData material = loadSceneMaterial(hit.materialIndex);
            opaqueShadow = material.textureParams.w <= 1.5 && material.glassParams.x == 0.0;
        }
        return true;
    }
    if (committedStatus != COMMITTED_TRIANGLE_HIT) { return false; }
    // Coverage is already accepted; shadow callers need no committed surface.
    if (occlusionOnly) { return true; }
    instanceIndex = query.CommittedInstanceID();
    clusterId = uint(query.CommittedClusterID());
    triangle = query.CommittedPrimitiveIndex();
    bary = query.CommittedTriangleBarycentrics();
    hitT = query.CommittedRayT();
#endif
    rawHit.instanceId = instanceIndex;
    rawHit.clusterId = clusterId;
    rawHit.primitiveId = triangle;
    rawHit.barycentrics = bary;
    rawHit.t = hitT;
    if (classifyShadow) {
        uint materialIndex;
        if (!streamRayMaterialIndex(instanceIndex, materialIndex)) { return false; }
        SceneMaterialData material = loadSceneMaterial(materialIndex);
        opaqueShadow = material.textureParams.w <= 1.5 && material.glassParams.x == 0.0;
        if (opaqueShadow) {
            // Published stream BLASes retain resident geometry until traversal completes.
            // TLAS classification or candidate Coverage accepted the material.
            // The shadow consumer checks distance before rejecting opaque hits.
            hit.t = hitT;
            hit.materialIndex = materialIndex;
            return true;
        }
    }
    return streamRaySurface(instanceIndex, clusterId, triangle, bary, ray, hitT,
        push.bitangentFlip, hit, classifyShadow, METALLIC_STREAM_CLAS_CLUSTER_STRIDE, true);
}

public bool traceStreamClosest(Ray ray, float nearDistance, float farDistance, ScenePathTracePush push,
    out HitInfo hit, out bool opaqueShadow, bool classifyShadow, bool occlusionOnly = false)
{
    StreamRawHit unusedRawHit;
    return traceStreamClosest(ray, nearDistance, farDistance, push, hit, opaqueShadow, classifyShadow, occlusionOnly, unusedRawHit);
}

public bool traceStreamClosest(Ray ray, float nearDistance, float farDistance, ScenePathTracePush push,
    out HitInfo hit, bool occlusionOnly = false)
{
    bool unusedOpaqueShadow;
    return traceStreamClosest(ray, nearDistance, farDistance, push, hit, unusedOpaqueShadow, false, occlusionOnly);
}

public bool traceShadow(float3 origin, float3 direction, float maxDistance, ScenePathTracePush push)
{
#if METALLIC_REALTIME_DEFERRED
    return false;
#else
    Ray ray; ray.origin = origin; ray.direction = direction;
    HitInfo hit;
    return traceStreamClosest(ray, 0.001, max(maxDistance, 0.001), push, hit, true);
#endif
}

public bool traceClosestImpl(Ray ray, float tMin, float tMax, ScenePathTracePush push, bool classifyShadow,
    out bool opaqueShadow, out HitInfo hit)
{
    opaqueShadow = false;
#if METALLIC_REALTIME_DEFERRED
    hit = (HitInfo)0;
    return false;
#else
    return traceStreamClosest(ray, max(tMin, 1.0e-5), max(tMax, 0.001),
        push, hit, opaqueShadow, classifyShadow);
#endif
}

public bool traceClosest(Ray ray, float tMin, float tMax, ScenePathTracePush push, out HitInfo hit)
{
    bool unusedOpaqueShadow;
    return traceClosestImpl(ray, tMin, tMax, push, false, unusedOpaqueShadow, hit);
}

public bool traceClosest(Ray ray, ScenePathTracePush push, out HitInfo hit)
{
    ViewCameraConstants camera = sceneView().current;
    return traceClosest(ray, camera.clipOrtho.x, camera.clipOrtho.y, push, hit);
}

public bool traceClosestWithRawHit(Ray ray, float tMin, float tMax, ScenePathTracePush push, out HitInfo hit, out StreamRawHit rawHit)
{
    bool unusedOpaqueShadow = false;
#if METALLIC_REALTIME_DEFERRED
    hit = (HitInfo)0;
    rawHit = (StreamRawHit)0;
    return false;
#else
    return traceStreamClosest(ray, max(tMin, 1.0e-5), max(tMax, 0.001),
        push, hit, unusedOpaqueShadow, false, false, rawHit);
#endif
}

public bool traceClosestWithRawHit(Ray ray, ScenePathTracePush push, out HitInfo hit, out StreamRawHit rawHit)
{
    ViewCameraConstants camera = sceneView().current;
    return traceClosestWithRawHit(ray, camera.clipOrtho.x, camera.clipOrtho.y, push, hit, rawHit);
}

public bool traceClosestShadow(Ray ray, float tMin, float tMax, ScenePathTracePush push, out bool opaqueShadow, out HitInfo hit)
{
    // Ordered traversal is essential for nested media and transparent layers.
    // Opaque hits provide only t/materialIndex; transparent hits provide the
    // position, geometric normal, UV and facing needed by shadow transport.
    return traceClosestImpl(ray, tMin, tMax, push, true, opaqueShadow, hit);
}

public bool traceClosestShadow(Ray ray, ScenePathTracePush push, out bool opaqueShadow, out HitInfo hit)
{
    ViewCameraConstants camera = sceneView().current;
    return traceClosestShadow(ray, camera.clipOrtho.x, camera.clipOrtho.y, push, opaqueShadow, hit);
}
} // namespace Metallic.ScenePathTracing
