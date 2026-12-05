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
        float2 jitter = float2(0.5, 0.5) + float2(push.jitterOffsetX, push.jitterOffsetY);
        float2 samplePixel = float2(pixel) + jitter;
        Ray ray;
        ray.origin = rayOriginFromPixel(samplePixel, push);
        ray.direction = rayDirectionFromPixel(samplePixel, push);
        RayCone rayCone = primaryRayConeFromPixel(samplePixel, push);
        found = queryOpenPbrPrimaryStageCompacted(pixel, ray, rayCone, push, rawHit);
    }
    // Keep all wave lanes reconverged for subgroup ballot compaction.
    appendOpenPbrActivePrimaryHit(inBounds && found, pixel, rawHit);
}
