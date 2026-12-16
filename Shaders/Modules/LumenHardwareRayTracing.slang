#language slang 2026
module LumenHardwareRayTracing;

import ShaderCore;
import LumenSurfaceCache;
import GPUDriven;
#include "../Interop/StreamCLASTessellation.h"

using Metallic;
using Metallic.GPUDriven;

namespace Metallic.Lumen
{
public static const uint kLumenHWRTGroomInstanceIdBit  = 0x00800000u;

public static const uint kLumenHWRTInstanceDoubleSided = 1u << 0;
public static const uint kLumenHWRTInstanceAlphaMasked = 1u << 1;
public static const uint kLumenHWRTInstanceAlphaBlend  = 1u << 2;
public static const uint kLumenHWRTInstanceVisible     = 1u << 3;
public static const uint kLumenHWRTInstanceCastShadow  = 1u << 4;
public static const uint kLumenHWRTInstanceMoving      = 1u << 5;

public static const uint kLumenHWRTFlagGpuSceneOpaque  = 1u << 0;
public static const uint kLumenHWRTFlagHasTessSidecar  = 1u << 1;
public static const uint kLumenHWRTFlagAllowGroomHits  = 1u << 2;

public struct LumenHWRTInstanceMeta
{
    public uint objectId;
    public uint flags;
};

// 64-byte bindless parameter block matching C++ ShaderLumenHardwareTraceBindings.
public struct LumenHardwareTraceBindings
{
    public uint64_t tlas;
    public ResourceHandle<StructuredBuffer<LumenHWRTInstanceMeta>> instanceMeta;
    public ResourceHandle<StructuredBuffer<uint>> streamPages;
    public ResourceHandle<StructuredBuffer<uint2>> streamPageTable;
    public ResourceHandle<StructuredBuffer<uint>> streamChanges;
    public ResourceHandle<StructuredBuffer<SurfaceCacheCard>> cards;
    public ResourceHandle<StructuredBuffer<uint>> cardScene;
    public ResourceHandle<Texture2D<float>> cardDepth;
    public ResourceHandle<Texture2D<float4>> cardLighting;
    public SamplerHandle sampler;
    public uint instanceMetaCount;
    public uint flags;
    public float skipBackFaceHitDistance;
    public float skipTwoSidedHitDistance;
    public float defaultSurfaceCacheBias;
};

public struct LumenHardwareTraceScene
{
    public RaytracingAccelerationStructure tlas;
    public StructuredBuffer<LumenHWRTInstanceMeta> instanceMeta;
    public StructuredBuffer<uint> streamPages;
    public StructuredBuffer<uint2> streamPageTable;
    public ResourceHandle<StructuredBuffer<uint>> streamChanges;
    public LumenSurfaceCache cache;
    public uint instanceMetaCount;
    public uint flags;
    public float skipBackFaceHitDistance;
    public float skipTwoSidedHitDistance;
    public float defaultSurfaceCacheBias;
};

public struct LumenHardwareRayInput
{
    public float3 origin;
    public float tMin;
    public float3 direction;
    public float tMax;
    public float surfaceCacheBias;
    public float minSurfaceCacheDistance;
    public uint instanceMask;
    public bool avoidSelfIntersections;
    public bool sampleSurfaceCache;
};

public struct LumenHardwareRayResult
{
    public bool bHit;
    public bool bFrontFace;
    public bool bTwoSided;
    public bool bValidSurfaceCache;
    public bool bIsMoving;
    public float hitDistance;
    public float3 hitPosition;
    public float3 geometryWorldNormal;
    public float3 radiance;
    public uint objectId;
    public uint instanceId;
    public uint dominantCardIndex;
    public float2 cardAtlasUV;
    public float4 cardTexelWeights;
};

public LumenHardwareTraceScene resolveLumenHardwareTraceScene(LumenHardwareTraceBindings bindings)
{
    LumenHardwareTraceScene scene;
    scene.tlas = resolveDescriptor(DescriptorHandle<RaytracingAccelerationStructure>(
        uint2(uint(bindings.tlas), uint(bindings.tlas >> 32u))));
    scene.instanceMeta = resolveUniform(bindings.instanceMeta);
    scene.streamPages = resolveUniform(bindings.streamPages);
    scene.streamPageTable = resolveUniform(bindings.streamPageTable);
    scene.streamChanges = bindings.streamChanges;
    StructuredBuffer<uint> cardScene = resolveUniform(bindings.cardScene);
    SamplerState linearSampler = resolveUniform(bindings.sampler);
    scene.cache = {resolveUniform(bindings.cards), resolveUniform(bindings.cardDepth),
        resolveUniform(bindings.cardLighting), linearSampler, cardScene, cardScene[0], cardScene[1]};
    scene.instanceMetaCount = bindings.instanceMetaCount;
    scene.flags = bindings.flags;
    scene.skipBackFaceHitDistance = bindings.skipBackFaceHitDistance;
    scene.skipTwoSidedHitDistance = bindings.skipTwoSidedHitDistance;
    scene.defaultSurfaceCacheBias = bindings.defaultSurfaceCacheBias;
    return scene;
}

bool decodeLumenHardwareTessellationTriangle(LumenHardwareTraceScene scene, uint clusterId, uint triangle,
    out float3 a, out float3 b, out float3 c)
{
    a = b = c = float3(0.0f);
    if ((scene.flags & kLumenHWRTFlagHasTessSidecar) == 0u || scene.streamChanges.index == 0xffffffffu) {
        return false;
    }
    StructuredBuffer<uint> changes = resolveUniform(scene.streamChanges);
    uint count, stride;
    changes.GetDimensions(count, stride);
    if (count < METALLIC_STREAM_BLAS_HEADER_WORDS) {
        return false;
    }
    uint64_t address = uint64_t(changes[METALLIC_STREAM_BLAS_TESS_ADDRESS_WORD]) |
        (uint64_t(changes[METALLIC_STREAM_BLAS_TESS_ADDRESS_WORD + 1u]) << 32u);
    if (address == 0u) {
        return false;
    }
    StreamCLASTessellationGeometry geometry = *((StreamCLASTessellationGeometry*)address);
    if (clusterId < geometry.baseClusterId || clusterId - geometry.baseClusterId >= geometry.maxPatches) {
        return false;
    }
    uint index = clusterId - geometry.baseClusterId;
    uint3 indices = ((uint3*)geometry.triangles)[index * METALLIC_TESS_TRIANGLES_PER_PATCH + triangle];
    StreamCLASTessellationVertex v0 = ((StreamCLASTessellationVertex*)geometry.vertices)[index * METALLIC_TESS_VERTICES_PER_PATCH + indices.x];
    StreamCLASTessellationVertex v1 = ((StreamCLASTessellationVertex*)geometry.vertices)[index * METALLIC_TESS_VERTICES_PER_PATCH + indices.y];
    StreamCLASTessellationVertex v2 = ((StreamCLASTessellationVertex*)geometry.vertices)[index * METALLIC_TESS_VERTICES_PER_PATCH + indices.z];
    a = float3(v0.x, v0.y, v0.z);
    b = float3(v1.x, v1.y, v1.z);
    c = float3(v2.x, v2.y, v2.z);
    return true;
}

float3 transformLumenHitNormalToWorld(float3x4 objectToWorld, float3 localNormal, float3 fallback)
{
    float3 w0 = mul(objectToWorld, float4(1.0f, 0.0f, 0.0f, 0.0f));
    float3 w1 = mul(objectToWorld, float4(0.0f, 1.0f, 0.0f, 0.0f));
    float3 w2 = mul(objectToWorld, float4(0.0f, 0.0f, 1.0f, 0.0f));
    float3 c0 = cross(w1, w2);
    float3 c1 = cross(w2, w0);
    float3 c2 = cross(w0, w1);
    float detSign = dot(w0, c0) < 0.0f ? -1.0f : 1.0f;
    float3 worldN = (c0 * localNormal.x + c1 * localNormal.y + c2 * localNormal.z) * detSign;
    float len2 = dot(worldN, worldN);
    return len2 > 1e-24f ? worldN * rsqrt(len2) : fallback;
}

bool acceptLumenHardwareCandidate(LumenHardwareTraceScene scene, uint candidateInstanceId, bool visibilityRay)
{
    if ((candidateInstanceId & kLumenHWRTGroomInstanceIdBit) != 0u ||
        candidateInstanceId >= scene.instanceMetaCount) {
        return false;
    }
    LumenHWRTInstanceMeta meta = scene.instanceMeta[candidateInstanceId];
    // Tier A (aligned with UE6 LumenMinimalRayAnyHitShader): skip AlphaBlend translucents.
    if ((meta.flags & kLumenHWRTInstanceAlphaBlend) != 0u) {
        return false;
    }
    if (visibilityRay && (meta.flags & kLumenHWRTInstanceCastShadow) == 0u) {
        return false;
    }
    return true;
}

struct LumenMinimalHardwareHit
{
    bool bHit;
    bool bFrontFace;
    bool bTwoSided;
    bool bIsMoving;
    bool bIsGroomOrUnbacked;
    float hitT;
    float3 outwardWorldNormal;
    uint objectId;
    uint instanceId;
};

LumenMinimalHardwareHit traceLumenHardwareMinimalRay(
    LumenHardwareTraceScene scene,
    float3 origin,
    float3 direction,
    float tMin,
    float tMax,
    uint instanceMask)
{
    LumenMinimalHardwareHit hit = (LumenMinimalHardwareHit)0;
    hit.hitT = tMax;
    hit.objectId = 0xffffffffu;
    hit.instanceId = 0xffffffffu;
    if (!(tMax > tMin)) {
        return hit;
    }

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = max(tMin, 0.0f);
    ray.TMax = tMax;

    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(scene.tlas, RAY_FLAG_NONE, instanceMask, ray);
    while (query.Proceed()) {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            acceptLumenHardwareCandidate(scene, query.CandidateInstanceID(), false)) {
            query.CommitNonOpaqueTriangleHit();
        }
    }

    uint status = query.CommittedStatus();
    if (status == COMMITTED_NOTHING) {
        return hit;
    }

    hit.bHit = true;
    hit.hitT = query.CommittedRayT();
    hit.instanceId = query.CommittedInstanceID();

    if (status != COMMITTED_TRIANGLE_HIT ||
        (hit.instanceId & kLumenHWRTGroomInstanceIdBit) != 0u ||
        hit.instanceId >= scene.instanceMetaCount) {
        hit.bIsGroomOrUnbacked = true;
        hit.bFrontFace = true;
        hit.outwardWorldNormal = -direction;
        return hit;
    }

    LumenHWRTInstanceMeta meta = scene.instanceMeta[hit.instanceId];
    hit.objectId = meta.objectId;
    hit.bTwoSided = (meta.flags & kLumenHWRTInstanceDoubleSided) != 0u;
    hit.bIsMoving = (meta.flags & kLumenHWRTInstanceMoving) != 0u;

    float3 a = float3(0.0f);
    float3 b = float3(0.0f);
    float3 c = float3(0.0f);
#if defined(METALLIC_LUMEN_HWRT_POSITION_FETCH) && METALLIC_LUMEN_HWRT_POSITION_FETCH
    float3 verts[3] = query.CommittedGetIntersectionTriangleVertexPositions();
    a = verts[0];
    b = verts[1];
    c = verts[2];
    bool decoded = true;
#else
    uint clusterId = uint(query.CommittedClusterID());
    uint triangleIndex = query.CommittedPrimitiveIndex();
    bool decoded = decodeLumenHardwareTessellationTriangle(scene, clusterId, triangleIndex, a, b, c);
    if (!decoded) {
        uint pageIndex = clusterId >> METALLIC_STREAM_CLAS_CLUSTER_SHIFT;
        uint localCluster = clusterId & (METALLIC_STREAM_CLAS_CLUSTER_STRIDE - 1u);
        StreamTriangleDecodeContext decodeCtx;
        decoded = decodeStreamCommittedTriangleAtPage(
            pageIndex, localCluster, triangleIndex,
            scene.streamPages, scene.streamPageTable, a, b, c, decodeCtx);
    }
#endif

    if (decoded) {
        float3 localN = cross(b - a, c - a);
        float localLen2 = dot(localN, localN);
        if (localLen2 > 0.0f) {
            hit.outwardWorldNormal = transformLumenHitNormalToWorld(
                query.CommittedObjectToWorld3x4(), localN * rsqrt(localLen2), -direction);
        } else {
            hit.outwardWorldNormal = -direction;
        }
    } else {
        hit.outwardWorldNormal = -direction;
    }
    hit.bFrontFace = dot(hit.outwardWorldNormal, -direction) >= 0.0f;
    return hit;
}

// Fast occlusion / visibility ray for ReSTIR Temporal Validation, Spatial Visibility, and shadows.
// Returns true if occluded (blocked), false if visible (clear).
public bool traceLumenHardwareVisibilityRay(
    LumenHardwareTraceScene scene,
    float3 origin,
    float3 direction,
    float tMin,
    float tMax,
    uint instanceMask = 0xffu)
{
    if (!(tMax > tMin)) {
        return false;
    }
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = max(tMin, 0.0f);
    ray.TMax = tMax;

    const uint rayFlags = RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    RayQuery<rayFlags> query;
    query.TraceRayInline(scene.tlas, rayFlags, instanceMask, ray);
    while (query.Proceed()) {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            acceptLumenHardwareCandidate(scene, query.CandidateInstanceID(), true)) {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    return query.CommittedStatus() != COMMITTED_NOTHING;
}

// Shared inline RayQuery + Surface Cache evaluation (aligned with UE6 TraceSurfaceCacheRay).
public LumenHardwareRayResult traceLumenHardwareRaySurfaceCache(
    LumenHardwareTraceScene scene,
    LumenHardwareRayInput input)
{
    LumenHardwareRayResult result = (LumenHardwareRayResult)0;
    result.hitDistance = input.tMax;
    result.objectId = 0xffffffffu;
    result.instanceId = 0xffffffffu;
    result.dominantCardIndex = 0xffffffffu;

    uint mask = input.instanceMask != 0u ? input.instanceMask : 0xffu;
    float rayTMin = max(input.tMin, 0.0f);
    LumenMinimalHardwareHit hit = traceLumenHardwareMinimalRay(
        scene, input.origin, input.direction, rayTMin, input.tMax, mask);

    // UE6 AVOID_SELF_INTERSECTIONS_MODE_RETRACE: single retrace on short backface or two-sided self-hits.
    if (input.avoidSelfIntersections && hit.bHit && !hit.bIsGroomOrUnbacked) {
        float skipDistance = -1.0f;
        if (hit.bTwoSided) {
            if (hit.hitT < scene.skipTwoSidedHitDistance) {
                skipDistance = hit.hitT + 0.001f;
            }
        } else if (!hit.bFrontFace) {
            if (hit.hitT < scene.skipBackFaceHitDistance) {
                skipDistance = scene.skipBackFaceHitDistance;
            }
        }
        if (skipDistance > rayTMin && skipDistance < input.tMax) {
            hit = traceLumenHardwareMinimalRay(
                scene, input.origin, input.direction, skipDistance, input.tMax, mask);
        }
    }

    if (!hit.bHit) {
        return result;
    }

    result.bHit = true;
    result.bFrontFace = hit.bFrontFace;
    result.bTwoSided = hit.bTwoSided;
    result.bIsMoving = hit.bIsMoving;
    result.hitDistance = hit.hitT;
    result.hitPosition = input.origin + input.direction * hit.hitT;
    result.objectId = hit.objectId;
    result.instanceId = hit.instanceId;
    // Flip toward incident ray for two-sided backface hits so shading & SurfaceCache sample the facing side.
    result.geometryWorldNormal = (hit.bTwoSided && !hit.bFrontFace)
        ? -hit.outwardWorldNormal
        : hit.outwardWorldNormal;

    if (!input.sampleSurfaceCache || hit.bIsGroomOrUnbacked) {
        return result;
    }

    // Single-sided backface hit: return dark hit (blocks leaks, never samples exterior card).
    if (!hit.bFrontFace && !hit.bTwoSided) {
        return result;
    }

    // UE6 MinTraceDistanceToSampleSurfaceCache: suppress near-field GI feedback loops cleanly.
    if (hit.hitT < input.minSurfaceCacheDistance) {
        result.bValidSurfaceCache = true;
        result.radiance = float3(0.0f);
        return result;
    }

    float surfaceCacheBias = input.surfaceCacheBias > 0.0f
        ? input.surfaceCacheBias
        : scene.defaultSurfaceCacheBias;
    LumenCardSampleAccumulator acc = initLumenCardSampleAccumulator();
    sampleLumenMeshCards(scene.cache, hit.objectId, result.hitPosition, result.geometryWorldNormal,
        surfaceCacheBias, acc);
    if (acc.sampleWeightSum > 0.0f) {
        result.bValidSurfaceCache = true;
        result.radiance = evaluateLumenCardRadiance(acc);
        result.dominantCardIndex = acc.cardIndex;
        result.cardAtlasUV = acc.physicalAtlasUV;
        result.cardTexelWeights = acc.texelWeights;
    }
    return result;
}
} // namespace Metallic.Lumen
