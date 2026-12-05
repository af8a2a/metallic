#language slang 2026
module OpenPBRGuidesCore;

import Core;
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
    DLSSRRGuideData data = makeDefaultDlssRrGuideData(push);

    if (!primaryFound) {
        data.motionVector = skyMotionVectorToPrevious(
            ray.direction,
            samplePixel,
            push);
        return data;
    }

    rayCone = propagateRayCone(rayCone, hit.t);
    SceneSurfaceSummary summary = evaluateSceneSurfaceGuides(hit, push, rayCone, ray.direction, seed);
    float roughness = clamp(summary.roughness, 0.001, 1.0);
    data.albedo = summary.albedo;
    data.normal = Metallic.ScenePath::safeNormalize(hit.normal, hit.geometryNormal);
    float nDotV = saturate(dot(data.normal, -ray.direction));
    data.specularAlbedo = saturate(approxSpecularIntegralGGX(summary.guideSpecularReflectance, roughness * roughness, nDotV));
    data.roughness = roughness;
    data.motionVector = motionVectorToPrevious(hit.position, samplePixel, push);
    data.linearDepth = cameraLinearDepth(hit.position, push);
    return data;
}

#if !SHARC_UPDATE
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
#endif

} // namespace Metallic.OpenPBRPathTracing
