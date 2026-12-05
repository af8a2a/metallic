#language slang 2026
module OpenPBRWavefrontPrimary;

import Core;
import Material;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import SceneRayTraversal;
import OpenPBRGuidesCore;
import OpenPBRWavefrontState;

using Metallic;
using Metallic.Material;
using Metallic.ScenePath;
using Metallic.SceneSurface;
using Metallic.ScenePathTracing;
using Metallic.OpenPBRPathTracing;
using Metallic.OpenPBRWavefront;

[MaximallyReconverges]
[shader("compute")]
[numthreads(8, 8, 1)]
void openPbrWavefrontPrimaryMain(uint3 id : SV_DispatchThreadID)
{
    ScenePathTracePush push = withTextureFeedbackSampling(getConstants<ScenePathTracePush>(), id.xy);
    uint2 pixel = id.xy;
    bool inBounds = pixel.x < push.width && pixel.y < push.height;
    StreamRawHit rawHit = (StreamRawHit)0;
    bool isOpaque = false;
    bool isComplex = false;

    if (inBounds) {
        ViewConstants view = sceneView();
        float2 jitter = float2(0.5, 0.5) + view.jitter.xy;
        float2 samplePixel = float2(pixel) + jitter;
        Ray ray;
        ray.origin = rayOriginFromPixel(samplePixel, view.current);
        ray.direction = rayDirectionFromPixel(samplePixel, view.current);
        RayCone rayCone = primaryRayConeFromPixel(samplePixel, view.current);

        HitInfo primaryHit;
        bool found = traceClosestWithRawHit(ray, push, primaryHit, rawHit);
        evaluateAndWriteOpenPbrPrimaryGuides(pixel, ray, rayCone, push, found, primaryHit);
        if (!found) {
            float3 missColor = push.debugView != kOpenPBRDebugViewFinal
                ? float3(0.0)
                : environmentRadiance(ray.direction, push, true, ray.origin);
            writeOpenPbrPathColor(pixel, missColor, push);
            writeGuideSpecularHitDistance(pixel, 0.0);
        } else {
            SceneMaterialData transport = loadSceneMaterial(primaryHit.materialIndex);
            bool fastOpaque = isOpenPbrFastOpaqueMaterial(transport, push, primaryHit.materialIndex);
            isOpaque = fastOpaque;
            isComplex = !fastOpaque;
        }
    }

    // Keep all wave lanes reconverged for subgroup ballot compaction into the two material queues.
    appendWavefrontHitToQueue(kSceneWavefrontOpaqueHitsOffset, isOpaque, pixel, rawHit, kWavefrontPrimaryRayIndex);
    appendWavefrontHitToQueue(kSceneWavefrontComplexHitsOffset, isComplex, pixel, rawHit, kWavefrontPrimaryRayIndex);
}
