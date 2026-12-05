#language slang 2026
module ScenePathTraceGuides;
import Core;
import Material;
import MaterialProgram;
import OpenPBRMaterialParameters;
import RTXCRMaterialParameters;
import Lighting;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import Atmosphere;
using Metallic;
using Metallic.Material;
using Metallic.Lighting;
using Metallic.SceneSurface;
using Metallic.ScenePath;

import ScenePathTracing;
using Metallic.ScenePathTracing;

import SceneStandardGuides;
using Metallic.SceneStandardGuides;

#if METALLIC_TEXTURE_FEEDBACK_WAVE
[MaximallyReconverges]
#endif
[shader("compute")]
[numthreads(8, 8, 1)]
void scenePathTraceGuidesMain(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    ScenePathTracePush push = withTextureFeedbackSampling(getConstants<ScenePathTracePush>(), dispatchThreadId.xy);
    uint2 pixel = dispatchThreadId.xy;
    if (pixel.x >= push.width || pixel.y >= push.height) {
        return;
    }

    uint samples = clamp(push.samples, 1u, 16u);
    uint seed = hash(
        pixel.x +
        pixel.y * push.width +
        (push.sampleFrame + 1u) * 0x9e3779b9u);
    float3 color = float3(0.0, 0.0, 0.0);
    ViewConstants view = sceneView();
    DLSSRRGuideData guides = makeDefaultDlssRrGuideData(view.current);
    float firstSampleSpecularHitDistance = 0.0;
    PathTraceCacheContext cache = makeCacheContext();
    for (uint sampleIndex = 0u; sampleIndex < samples; ++sampleIndex) {
        float2 jitter = float2(0.5, 0.5) + view.jitter.xy;
        float2 samplePixel = float2(pixel) + jitter;

        Ray ray;
        ray.origin = rayOriginFromPixel(samplePixel, view.current);
        ray.direction = rayDirectionFromPixel(samplePixel, view.current);
        RayCone rayCone = primaryRayConeFromPixel(samplePixel, view.current);
        float sampleSpecularHitDistance;
        Metallic.Atmosphere::AtmosphereSegment primaryAerial;
        bool primaryFound;
        HitInfo primaryHit;
        color += pathTrace(ray, rayCone, push, cache, seed, sampleSpecularHitDistance, primaryAerial, primaryFound, primaryHit);

        if (sampleIndex == 0u) {
            firstSampleSpecularHitDistance = sampleSpecularHitDistance;
            guides = evaluateStandardDlssRrGuidesFromPrimaryHit(
                ray,
                rayCone,
                float2(pixel) + float2(0.5, 0.5),
                push,
                view,
                seed,
                primaryFound,
                primaryHit);
            guides.specularHitDistance = firstSampleSpecularHitDistance;
        }
    }
    color /= float(samples);
    color = max(color, float3(0.0, 0.0, 0.0));

    if (push.enableAccumulation != 0u) {
        color = accumulateStreamPathTrace(pixel, color, push);
    }

    sceneOutput()[pixel] = float4(color * (push.outputLinear != 0u ? 1.0 : lightingExposure(resolveBuffer<StructuredBuffer<GPUPunctualLight>>(getSceneResourceParameters().lights))), 1.0);
    writeDlssRrGuides(pixel, guides, push);
}
