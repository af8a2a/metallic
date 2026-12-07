implementing SceneRayTraversal;

import Core;
import Material;
import MaterialProgram;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
using Metallic;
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
#else
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(sceneAccelerationStructure(), RAY_FLAG_NONE, 0xff, desc);
    while (query.Proceed()) {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            streamRayAlphaAccepts(query.CandidateInstanceID(), uint(query.CandidateClusterID()),
                query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), ray, query.CandidateTriangleRayT(), push)) {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) { return false; }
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
    return traceStreamClosest(ray, max(tMin, 0.0001), max(tMax, 0.001),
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

public bool traceClosestWithRawHit(Ray ray, ScenePathTracePush push, out HitInfo hit, out StreamRawHit rawHit)
{
    bool unusedOpaqueShadow = false;
#if METALLIC_REALTIME_DEFERRED
    hit = (HitInfo)0;
    rawHit = (StreamRawHit)0;
    return false;
#else
    ViewCameraConstants camera = sceneView().current;
    return traceStreamClosest(ray, max(camera.clipOrtho.x, 0.0001), max(camera.clipOrtho.y, 0.001),
        push, hit, unusedOpaqueShadow, false, false, rawHit);
#endif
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
