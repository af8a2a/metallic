#language slang 2026
module SceneShadowQueries;
import Core;
import GPUDriven;
import NRDEncoding;
using Metallic.Interop.NRDEncoding;
import Material;
import MaterialProgram;
import MaterialTextureDecode;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import StreamRayGeometry;
import StreamTextureSampling;
using Metallic;
using Metallic.GPUDriven;
using Metallic.Material;
using Metallic.SceneSurface;
using Metallic.ScenePath;
using Metallic.StreamGeometry;
import SceneRayTraversal;
using Metallic.ScenePathTracing;

#ifndef METALLIC_SHADOW_BINARY_VISIBILITY
#define METALLIC_SHADOW_BINARY_VISIBILITY 0
#endif
#ifndef METALLIC_SHADOW_RAY_CAPTURE
#define METALLIC_SHADOW_RAY_CAPTURE 0
#endif
#ifndef METALLIC_SHADOW_NO_CUSTOM_COVERAGE
#define METALLIC_SHADOW_NO_CUSTOM_COVERAGE 0
#endif
#ifndef METALLIC_SHADOW_STRICT_OPAQUE
#define METALLIC_SHADOW_STRICT_OPAQUE 0
#endif

namespace Metallic.SceneShadowQueries
{
#include "../Interop/MeshletStreamBLAS.h"
#if METALLIC_SHADOW_RAY_CAPTURE
#include "../Interop/ShadowRayCapture.h"
#endif

// Beyond this distance along a shadow ray in binary-visibility mode, sub-pixel
// alpha-mask leaf pores are smaller than the solar disk penumbra; commit directly
// without material/UV/texture decode.
static const float kShadowRayFarOpaqueCommitT = 80.0;

public struct ShadowGeometryPush
{
    public uint materialTextureCount;
#if METALLIC_SHADOW_RAY_CAPTURE
    public uint padding;
    public uint64_t outputAddress;
#endif
};

internal bool shadowRayHasTessellation()
{
    let changes = resolveBuffer<StructuredBuffer<uint>>(
        getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneRayStreamChangesOffset));
    uint count, stride;
    changes.GetDimensions(count, stride);
    if (count < METALLIC_STREAM_BLAS_HEADER_WORDS) { return false; }
    uint64_t address = uint64_t(changes[METALLIC_STREAM_BLAS_TESS_ADDRESS_WORD]) |
        (uint64_t(changes[METALLIC_STREAM_BLAS_TESS_ADDRESS_WORD + 1u]) << 32u);
    return address != 0u;
}

internal bool shadowRayAlphaAccepts(
    uint instanceIndex,
    uint clusterId,
    uint triangle,
    float2 bary,
    ScenePathTracePush push,
    inout uint tessState,
    inout uint cachedInstanceCount,
    inout uint cachedMaterialCount)
{
    let instances = resolveBuffer<StructuredBuffer<StreamInstance>>(
        getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneRayStreamInstancesOffset));
    if (cachedInstanceCount == 0xffffffffu) {
        uint count, stride;
        instances.GetDimensions(count, stride);
        cachedInstanceCount = count;
    }
    if (instanceIndex >= cachedInstanceCount) { return false; }
    uint materialIndex = instances[instanceIndex].materialIndex;
    if (cachedMaterialCount == 0xffffffffu) {
        cachedMaterialCount = sceneMaterialCount();
    }
    if (materialIndex >= cachedMaterialCount) { return false; }
    // Load only the coverage fields from SceneMaterialData instead of copying the full struct.
    let materials = sceneMaterials();
    float alphaMode = materials[materialIndex].textureParams.w;
    if (alphaMode < 0.5) { return true; }
    float baseAlpha = materials[materialIndex].baseColor.a;
    float cutoff = materials[materialIndex].params.z;
#if !METALLIC_SHADOW_NO_CUSTOM_COVERAGE
    bool hasProgram = materials[materialIndex].attenuationColor.w > 0.5;
#endif
    MaterialTextureInfo baseColorTexture = materials[materialIndex].baseColorTexture;

    if (tessState == 0u) {
        tessState = shadowRayHasTessellation() ? 2u : 1u;
    }
    float2 texcoord;
    if (tessState == 2u) {
        texcoord = streamRayTexcoord(clusterId, triangle, bary);
    } else {
        uint2 address = streamRayClusterAddress(clusterId);
        let pages = resolveBuffer<StructuredBuffer<uint>>(
            getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneRayStreamPagesOffset));
        let pageTable = resolveBuffer<StructuredBuffer<uint2>>(
            getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneRayStreamPageTableOffset));
        float2 uv[3];
        decodeStreamTexcoordsAtPage(address.x, address.y, triangle, pages, pageTable, uv);
        float3 weights = float3(1.0 - bary.x - bary.y, bary);
        texcoord = uv[0] * weights.x + uv[1] * weights.y + uv[2] * weights.z;
    }

#if !METALLIC_SHADOW_NO_CUSTOM_COVERAGE
    if (hasProgram) {
        MaterialCoverageParameters material;
        material.baseAlpha = baseAlpha;
        material.cutoff = cutoff;
        material.alphaMode = alphaMode;
        material.hasProgram = true;
        material.baseColorTexture = baseColorTexture;
        return evaluateSceneCoverage(materialIndex, material, texcoord, push).accepted;
    }
#endif
    float opacity = baseAlpha;
    if (baseColorTexture.textureIndex < push.materialTextureCount) {
        float mip = ceil(materialTextureSamplingFloor(baseColorTexture.textureIndex));
        float2 mappedUv = transformMaterialUv(baseColorTexture, texcoord);
        opacity *= sceneMaterialTexture(baseColorTexture.textureIndex)
            .SampleLevel(sceneMaterialSampler(), mappedUv, mip).a;
    }
    opacity = saturate(opacity);
    return alphaMode > 1.5 ? (opacity > 0.0) : (opacity >= saturate(cutoff));
}

#if METALLIC_SHADOW_BINARY_VISIBILITY && !METALLIC_SHADOW_RAY_CAPTURE
static const uint kShadowRayInstanceMask = 0xfbu; // Cull AlphaBlend (0x04); retain Opaque|Masked|CastShadow|Groom & 0xff fixtures.

public bool traceGeometryShadowOccludedStrictOpaque(float3 origin, float3 direction, float maxDistance)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.001;
    ray.TMax = max(maxDistance, ray.TMin);

    // FORCE_OPAQUE handles standalone fixtures that emit FORCE_NO_OPAQUE without GPUScene flags.
    const uint kFlags = RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;
    RayQuery<kFlags> query;
    query.TraceRayInline(sceneAccelerationStructure(), kFlags, kShadowRayInstanceMask, ray);
    while (query.Proceed()) {}
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

public bool traceGeometryShadowOccludedFarOpaque(float3 origin, float3 direction, float maxDistance)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.001;
    ray.TMax = max(maxDistance, ray.TMin);

    // Hardware-cull FORCE_NO_OPAQUE TLAS instances (procedural voxel AABB proxies
    // and distant masked leaf cards) at the TLAS instance node for maximum RT throughput.
    const uint kFlags = RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;
    RayQuery<kFlags> query;
    query.TraceRayInline(sceneAccelerationStructure(), kFlags, kShadowRayInstanceMask, ray);
    while (query.Proceed()) {}
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

public bool traceGeometryShadowOccluded(float3 origin, float3 direction, float maxDistance)
{
#if METALLIC_SHADOW_STRICT_OPAQUE
    return traceGeometryShadowOccludedStrictOpaque(origin, direction, maxDistance);
#else
    ShadowGeometryPush geometry = getConstants<ShadowGeometryPush>();
    ScenePathTracePush push = (ScenePathTracePush)0;
    push.materialTextureCount = geometry.materialTextureCount;
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.001;
    ray.TMax = max(maxDistance, ray.TMin);

    // Binary visibility: terminate on first opaque or accepted alpha-masked blocker,
    // and skip procedural voxel AABBs in HW (this path only commits triangle hits).
    const uint kFlags = RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;
    RayQuery<kFlags> query;
    query.TraceRayInline(sceneAccelerationStructure(), kFlags, kShadowRayInstanceMask, ray);
    uint tessState = 0u;
    uint cachedInstanceCount = 0xffffffffu;
    uint cachedMaterialCount = 0xffffffffu;
    while (query.Proceed()) {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if (query.CandidateTriangleRayT() >= kShadowRayFarOpaqueCommitT ||
                shadowRayAlphaAccepts(query.CandidateInstanceID(), uint(query.CandidateClusterID()),
                    query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(),
                    push, tessState, cachedInstanceCount, cachedMaterialCount)) {
                return true;
            }
        }
    }
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
#endif
}
#endif

public float traceGeometryShadow(float3 origin, float3 direction, float maxDistance
#if METALLIC_SHADOW_RAY_CAPTURE
    , inout ShadowRayCaptureRecord capture
#endif
)
{
    ShadowGeometryPush geometry = getConstants<ShadowGeometryPush>();
    ScenePathTracePush push = (ScenePathTracePush)0;
    push.materialTextureCount = geometry.materialTextureCount;
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.001;
    ray.TMax = max(maxDistance, ray.TMin);
#if METALLIC_SHADOW_RAY_CAPTURE
    capture.originX = ray.Origin.x; capture.originY = ray.Origin.y; capture.originZ = ray.Origin.z;
    capture.tMin = ray.TMin;
    capture.directionX = ray.Direction.x; capture.directionY = ray.Direction.y; capture.directionZ = ray.Direction.z;
    capture.tMax = ray.TMax;
    capture.active = 1u;
    // Preserve exact capture queryFlags=0, queryMask=0xff for diagnostic verification.
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(sceneAccelerationStructure(), RAY_FLAG_NONE, 0xff, ray);
    Ray surfaceRay; surfaceRay.origin = origin; surfaceRay.direction = direction;
    while (query.Proceed()) {
        ++capture.proceedCalls;
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) { ++capture.nonOpaqueCandidates; }
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            streamRayAlphaAccepts(query.CandidateInstanceID(), uint(query.CandidateClusterID()),
                query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), surfaceRay,
                query.CandidateTriangleRayT(), push)) {
            query.CommitNonOpaqueTriangleHit();
            ++capture.acceptedCandidates;
        }
    }
    ++capture.proceedCalls; // Includes the final false return, even for fully opaque traversal.
    capture.hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 1u : 0u;
    if (capture.hit != 0u) {
        capture.rawCommittedT = query.CommittedRayT();
        capture.instanceId = query.CommittedInstanceID();
        capture.clusterId = uint(query.CommittedClusterID());
        capture.primitiveId = query.CommittedPrimitiveIndex();
    }
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT
        ? min(query.CommittedRayT(), kNRDFP16Max - 1.0) : kNRDFP16Max;
#else
    // Shared closest-hit shadow query (used by SIGMA and MaterialCoverageProbe).
    // Retain mask 0xff so BLEND coverage tests match reference traversal; skip
    // procedural voxel AABBs (never committed here). Use HW sampler only when bound.
    const uint kFlags = RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;
    RayQuery<kFlags> query;
    query.TraceRayInline(sceneAccelerationStructure(), kFlags, 0xff, ray);
    bool hasMaterialSampler = getSceneResourceParameterField<SamplerHandle>(kSceneMaterialSamplerOffset).index != 0xffffffffu;
    if (hasMaterialSampler) {
        uint tessState = 0u;
        uint cachedInstanceCount = 0xffffffffu;
        uint cachedMaterialCount = 0xffffffffu;
        while (query.Proceed()) {
            if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
                shadowRayAlphaAccepts(query.CandidateInstanceID(), uint(query.CandidateClusterID()),
                    query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(),
                    push, tessState, cachedInstanceCount, cachedMaterialCount)) {
                query.CommitNonOpaqueTriangleHit();
            }
        }
    } else {
        Ray surfaceRay; surfaceRay.origin = origin; surfaceRay.direction = direction;
        while (query.Proceed()) {
            if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
                streamRayAlphaAccepts(query.CandidateInstanceID(), uint(query.CandidateClusterID()),
                    query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), surfaceRay,
                    query.CandidateTriangleRayT(), push)) {
                query.CommitNonOpaqueTriangleHit();
            }
        }
    }
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT
        ? min(query.CommittedRayT(), kNRDFP16Max - 1.0) : kNRDFP16Max;
#endif
}

}
