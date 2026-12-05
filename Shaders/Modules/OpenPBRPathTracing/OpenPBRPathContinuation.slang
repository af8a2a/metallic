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
public float3 pathTraceOpenPbrSingleSample(uint2 pixel, Ray ray, RayCone rayCone,
    ScenePathTracePush push, uint seed, out float specularHitDistance)
{
    HitInfo primaryHit;
#if METALLIC_PT_SPLIT_PRIMARY
    bool found = Metallic.OpenPBRPrimaryHit::loadOpenPbrPrimaryHit(pixel, push, primaryHit);
#else
    bool found = queryOpenPbrPrimaryStage(pixel, ray, rayCone, push, primaryHit);
#endif
    OpenPBRPrimaryQuery unusedQuery = {};
    return pathTraceOpenPBRCore(ray, rayCone, push, seed, specularHitDistance,
        true, found, primaryHit, false, unusedQuery, uint2(0xffffffffu));
}
#endif
} // namespace Metallic.OpenPBRPathTracing
