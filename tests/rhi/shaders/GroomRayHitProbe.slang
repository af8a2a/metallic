#language slang 2026
module GroomRayHitProbe;

import Core;
import Material;
import ScenePathTypes;
import SceneSurface;
import SceneRayTraversal;
using Metallic;
using Metallic.Material;
using Metallic.SceneSurface;
using Metallic.ScenePathTracing;

// Exercises the production Groom RT curve intersection and hit-decoding path
// (StreamSceneRayQuery.slang: intersectGroomSegmentRay + decodeGroomRayHit via traceClosest)
// against real AABB procedural and hardware LSS curve BLASes.
[shader("compute")]
[numthreads(32, 1, 1)]
void groomRayHitProbeMain(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<float4> rayInputs = resolveBuffer<StructuredBuffer<float4>>(
        getResourceParameters<SceneGroomResourceParameters>().scene.lights);
    RWStructuredBuffer<float4> outHits = resolveBuffer<RWStructuredBuffer<float4>>(
        getResourceParameters<SceneGroomResourceParameters>().scene.probeOutput);

    uint inputCount = 0u;
    uint inputStride = 0u;
    rayInputs.GetDimensions(inputCount, inputStride);
    uint rayCount = inputCount / 2u;
    if (id.x >= rayCount) { return; }

    float4 origMin = rayInputs[id.x * 2u + 0u];
    float4 dirMax = rayInputs[id.x * 2u + 1u];
    Ray ray;
    ray.origin = origMin.xyz;
    ray.direction = dirMax.xyz;

    ScenePathTracePush push = {};
    HitInfo hit;
    bool found = traceClosest(ray, origMin.w, dirMax.w, push, hit);

    uint base = id.x * 4u;
    if (found) {
        outHits[base + 0u] = float4(1.0, hit.t, hit.texcoord.x, hit.frontFace ? 1.0 : 0.0);
        outHits[base + 1u] = float4(hit.position, float(hit.primitiveIndex));
        outHits[base + 2u] = float4(hit.geometryNormal, dot(hit.geometryNormal, hit.tangent.xyz));
        outHits[base + 3u] = float4(hit.tangent.xyz, length(hit.bitangent));
    } else {
        outHits[base + 0u] = float4(0.0, 0.0, 0.0, 0.0);
        outHits[base + 1u] = float4(0.0, 0.0, 0.0, 0.0);
        outHits[base + 2u] = float4(0.0, 0.0, 0.0, 0.0);
        outHits[base + 3u] = float4(0.0, 0.0, 0.0, 0.0);
    }
}
