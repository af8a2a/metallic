#language slang 2026
module OpenPBRGuidesCore;

import Core;
import Lighting;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import SceneSurfaceMaterial;
import OpenPBRSurface;
import SceneRayTraversal;
__exported import SceneGuideOutput;

namespace Metallic.OpenPBRPathTracing
{
using Metallic;
using Metallic.Lighting;
using Metallic.ScenePath;
using Metallic.SceneSurface;
using Metallic.SceneOpenPBR;
using Metallic.ScenePathTracing;

public DLSSRRGuideData evaluateOpenPbrDlssRrGuides(
    Ray ray,
    RayCone rayCone,
    float2 samplePixel,
    ScenePathTracePush push,
    inout uint seed,
    bool primaryFound,
    HitInfo hit)
{
    ViewConstants view = sceneView();
    DLSSRRGuideData data = makeDefaultDlssRrGuideData(view.current);

    if (!primaryFound) {
        data.motionVector = skyMotionVectorToPrevious(
            ray.direction,
            samplePixel,
            view);
        return data;
    }

    rayCone = propagateRayCone(rayCone, hit.t);
    SceneSurfaceSummary summary = evaluateSceneSurfaceGuides(hit, push, rayCone, ray.direction, seed);
    float roughness = clamp(summary.roughness, 0.001, 1.0);
    data.albedo = summary.albedo;
    data.normal = Metallic::safeNormalize(hit.normal, hit.geometryNormal);
    float nDotV = saturate(dot(data.normal, -ray.direction));
    data.specularAlbedo = saturate(approxSpecularIntegralGGX(summary.guideSpecularReflectance, roughness * roughness, nDotV));
    data.roughness = roughness;
    float3 motionWorldPos = hit.position;
#if defined(METALLIC_GROOM_RAY_TRACING) && METALLIC_GROOM_RAY_TRACING
    if ((hit.materialIndex & kGroomMaterialIndexBit) != 0u) {
        motionWorldPos = resolveGroomPreviousWorldPosition(hit.primitiveIndex, hit.position);
    }
#endif
    data.motionVector = motionVectorToPrevious(motionWorldPos, samplePixel, view);
    data.linearDepth = cameraLinearDepth(hit.position, view);
    return data;
}

#if !SHARC_UPDATE
public void writeOpenPbrPathColor(uint2 pixel, float3 color, ScenePathTracePush push)
{
    color = push.debugView != kOpenPBRDebugViewFinal
        ? openPbrDisplayDebugColor(push, color) : max(color, float3(0.0));

    if (push.enableAccumulation != 0u) {
        color = accumulateStreamPathTrace(pixel, color, push);
    }

    sceneOutput()[pixel] = float4(color * (push.outputLinear != 0u ? 1.0 : lightingExposure(sceneLights())), 1.0);
}

public void evaluateAndWriteOpenPbrPrimaryGuides(uint2 pixel, Ray ray, RayCone rayCone,
    ScenePathTracePush push, bool found, HitInfo primaryHit)
{
    // This stream and material program belong to guides. Do not consume the
    // path seed or reuse its closure: texture filtering and normal policies differ.
    uint guideSeed = hash(pixel.x + pixel.y * max(push.width, 1u) +
        (push.sampleFrame + 1u) * 0x85ebca6bu);
    DLSSRRGuideData guides = evaluateOpenPbrDlssRrGuides(ray, rayCone,
        float2(pixel) + float2(0.5), push, guideSeed, found, primaryHit);
    writeDlssRrPrimaryGuides(pixel, guides, push);
}

// Keep the established one-ray stage unchanged; only authored hit data escapes.
public bool queryOpenPbrPrimaryStage(uint2 pixel, Ray ray, RayCone rayCone,
    ScenePathTracePush push, out HitInfo primaryHit)
{
    bool found = traceClosest(ray, push, primaryHit);
    evaluateAndWriteOpenPbrPrimaryGuides(pixel, ray, rayCone, push, found, primaryHit);
    return found;
}

// Compacted primary-stage query: traces the primary ray, writes primary guides,
// resolves sky misses immediately (so Pass 2 skips them), and returns the raw
// stream hit coordinates for 32-byte compaction of active surface pixels.
public bool queryOpenPbrPrimaryStageCompacted(uint2 pixel, Ray ray, RayCone rayCone,
    ScenePathTracePush push, out StreamRawHit rawHit)
{
    HitInfo primaryHit;
    bool found = traceClosestWithRawHit(ray, push, primaryHit, rawHit);
    evaluateAndWriteOpenPbrPrimaryGuides(pixel, ray, rayCone, push, found, primaryHit);
    if (!found) {
        float3 missColor = push.debugView != kOpenPBRDebugViewFinal
            ? float3(0.0)
            : environmentRadiance(ray.direction, push, true, ray.origin);
        writeOpenPbrPathColor(pixel, missColor, push);
        writeGuideSpecularHitDistance(pixel, 0.0);
    }
    return found;
}
#endif

} // namespace Metallic.OpenPBRPathTracing
