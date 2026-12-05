implementing OpenPBRPathTracing;

import Core;
import Lighting;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import OpenPBRSurface;
import SceneRayTraversal;
using Metallic;
using Metallic.Lighting;
using Metallic.SceneSurface;
using Metallic.ScenePath;
using Metallic.SceneOpenPBR;
using Metallic.ScenePathTracing;

namespace Metallic.OpenPBRPathTracing
{
// Guide evaluation and DLSS-RR output helpers are exported from OpenPBRGuidesCore
// (and SceneGuideOutput) via OpenPBRPathTracing.slang.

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

internal void writeOpenPbrDisplayOutput(uint2 pixel, float3 color, bool debugViewEnabled, ScenePathTracePush push)
{
    if (debugViewEnabled) {
        color = openPbrDisplayDebugColor(push, color);
    } else if (push.outputLinear == 0u) {
        color = Metallic.WorkingColor::toLinearRec709(color);
        color *= lightingExposure(sceneLights());
        color = color / (color + float3(1.0, 1.0, 1.0));
        color = pow(max(color, float3(0.0, 0.0, 0.0)), 1.0 / 2.2);
        color = saturate(color);
    }

    if (push.enableAccumulation != 0u && !debugViewEnabled) {
        color = accumulateStreamPathTrace(pixel, color, push);
    }

    sceneOutput()[pixel] = float4(color, 1.0);
}
#endif

#if !SHARC_UPDATE && METALLIC_PT_SINGLE_SAMPLE
internal void dispatchOpenPbrRayQuerySingleSampleGuides(uint3 dispatchThreadId, ScenePathTracePush push)
{
    push = withTextureFeedbackSampling(push, dispatchThreadId.xy);
    uint2 pixel = dispatchThreadId.xy;
    if (pixel.x >= push.width || pixel.y >= push.height) {
        return;
    }
    uint seed = hash(
        pixel.x +
        pixel.y * push.width +
        (push.sampleFrame + 1u) * 0x9e3779b9u);
    float2 jitter = float2(0.5, 0.5) + float2(push.jitterOffsetX, push.jitterOffsetY);
    float2 samplePixel = float2(pixel) + jitter;
    Ray ray;
    ray.origin = rayOriginFromPixel(samplePixel, push);
    ray.direction = rayDirectionFromPixel(samplePixel, push);
    RayCone rayCone = primaryRayConeFromPixel(samplePixel, push);
    float specularHitDistance;
    float3 color = pathTraceOpenPbrSingleSample(pixel, ray, rayCone, push, seed, specularHitDistance);
    writeOpenPbrPathColor(pixel, color, push);
    writeGuideSpecularHitDistance(pixel, specularHitDistance);
}
#endif

public void dispatchOpenPbrRayQueryPathTraceGuides(uint3 dispatchThreadId)
{
#if SHARC_UPDATE
    // Sparse cache training never touches the full-resolution RR inputs.
    dispatchOpenPbrRayQueryPathTrace(dispatchThreadId);
#elif METALLIC_PT_SINGLE_SAMPLE
    dispatchOpenPbrRayQuerySingleSampleGuides(dispatchThreadId, getConstants<ScenePathTracePush>());
#elif METALLIC_PT_GUIDE_SPECIALIZATION
    dispatchOpenPbrRayQueryPathTracePolicy(dispatchThreadId, getConstants<ScenePathTracePush>(), kOpenPBRGuideExportEnabled);
#else
    dispatchOpenPbrRayQueryPathTracePolicy(dispatchThreadId, getConstants<ScenePathTracePush>(), true);
#endif
}
} // namespace Metallic.OpenPBRPathTracing
