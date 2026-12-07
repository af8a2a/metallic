implementing OpenPBRPathTracing;

import Core;
import ScenePathTypes;
import ScenePathMath;
#if METALLIC_PT_SPLIT_PRIMARY
import OpenPBRPrimaryHit;
#endif
using Metallic;
using Metallic.ScenePath;

namespace Metallic.OpenPBRPathTracing
{
#if !SHARC_UPDATE
// One-ray continuation shares the unified bounce loop in pathTraceOpenPBRCore.
// Passing hasSuppliedPrimary=true and capturePrimaryQuery=false lets Slang fold
// away multi-sample query capture and guide writeback at compile time, keeping
// only the compact single-ray continuation state live.
#if !METALLIC_PT_SPLIT_PRIMARY
public float3 pathTraceOpenPbrSingleSample(uint2 pixel, Ray ray, RayCone rayCone,
    ScenePathTracePush push, uint seed, out float specularHitDistance)
{
    HitInfo primaryHit;
    bool found = queryOpenPbrPrimaryStage(pixel, ray, rayCone, push, primaryHit);
    OpenPBRPrimaryQuery unusedQuery = {};
    return pathTraceOpenPBRCore(ray, rayCone, push, seed, specularHitDistance,
        true, found, primaryHit, false, unusedQuery, false, uint2(0xffffffffu));
}
#else
// Compacted 1D continuation pass: only surface-hit pixels enqueued by
// OpenPBRPrimaryGuides are launched via indirect dispatch; sky misses have
// already written their guides, output color, and zero specular hit distance.
public void dispatchOpenPbrPrimarySplitContinuation(uint activeIndex)
{
    if (activeIndex >= Metallic.OpenPBRPrimaryHit::loadOpenPbrActivePrimaryHitCount()) {
        return;
    }
    ScenePathTracePush basePush = getConstants<ScenePathTracePush>();
    uint2 pixel;
    Ray ray;
    RayCone rayCone;
    HitInfo primaryHit;
    bool found = Metallic.OpenPBRPrimaryHit::loadOpenPbrActivePrimaryHit(
        activeIndex, basePush, pixel, ray, rayCone, primaryHit);
    ScenePathTracePush push = withTextureFeedbackSampling(basePush, pixel);
    uint seed = hash(
        pixel.x +
        pixel.y * push.width +
        (push.sampleFrame + 1u) * 0x9e3779b9u);
    float specularHitDistance = 0.0;
    OpenPBRPrimaryQuery unusedQuery = {};
    float3 color = pathTraceOpenPBRCore(ray, rayCone, push, seed, specularHitDistance,
        true, found, primaryHit, false, unusedQuery, false, uint2(0xffffffffu));
    writeOpenPbrPathColor(pixel, color, push);
    writeGuideSpecularHitDistance(pixel, specularHitDistance);
}
#endif
#endif
} // namespace Metallic.OpenPBRPathTracing
