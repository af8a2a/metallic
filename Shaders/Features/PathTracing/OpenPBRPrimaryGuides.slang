#language slang 2026
module OpenPBRPrimaryGuides;

import Core;
import ScenePathTypes;
import ScenePathMath;
import SceneRayTraversal;
import OpenPBRGuidesCore;
import OpenPBRPrimaryHit;

using Metallic;
using Metallic.ScenePath;
using Metallic.ScenePathTracing;
using Metallic.OpenPBRPathTracing;
using Metallic.OpenPBRPrimaryHit;

#if METALLIC_TEXTURE_FEEDBACK_WAVE
[MaximallyReconverges]
#endif
[shader("compute")]
[numthreads(8, 8, 1)]
void openPbrPrimaryGuidesMain(uint3 id : SV_DispatchThreadID)
{
    ScenePathTracePush push = withTextureFeedbackSampling(getConstants<ScenePathTracePush>(), id.xy);
    uint2 pixel = id.xy;
    bool inBounds = pixel.x < push.width && pixel.y < push.height;
    StreamRawHit rawHit = (StreamRawHit)0;
    bool found = false;
    if (inBounds) {
        ViewConstants view = sceneView();
        float2 jitter = float2(0.5, 0.5) + view.jitter.xy;
        float2 samplePixel = float2(pixel) + jitter;
        Ray ray;
        ray.origin = rayOriginFromPixel(samplePixel, view.current);
        ray.direction = rayDirectionFromPixel(samplePixel, view.current);
        RayCone rayCone = primaryRayConeFromPixel(samplePixel, view.current);
        found = queryOpenPbrPrimaryStageCompacted(pixel, ray, rayCone, push, rawHit);
    }
    // Keep all wave lanes reconverged for subgroup ballot compaction.
    appendOpenPbrActivePrimaryHit(inBounds && found, pixel, rawHit);
}
