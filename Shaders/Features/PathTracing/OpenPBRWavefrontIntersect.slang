#language slang 2026
module OpenPBRWavefrontIntersect;

import Core;
import Lighting;
import Material;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import SceneRayTraversal;
import OpenPBRSurface;
import OpenPBRGuidesCore;
import OpenPBRWavefrontState;

using Metallic;
using Metallic.Lighting;
using Metallic.Material;
using Metallic.ScenePath;
using Metallic.SceneSurface;
using Metallic.ScenePathTracing;
using Metallic.SceneOpenPBR;
using Metallic.OpenPBRPathTracing;
using Metallic.OpenPBRWavefront;

[MaximallyReconverges]
[shader("compute")]
[numthreads(64, 1, 1)]
void openPbrWavefrontIntersectMain(uint3 id : SV_DispatchThreadID)
{
    uint rayIndex = id.x;
    uint activeCount = loadWavefrontQueueCount(kSceneWavefrontRayQueueInOffset);
    bool active = rayIndex < activeCount;
    uint2 pixel = uint2(0u);
    StreamRawHit rawHit = (StreamRawHit)0;
    bool isOpaque = false;
    bool isComplex = false;

    if (active) {
        ScenePathTracePush basePush = getConstants<ScenePathTracePush>();
        WavefrontRayRecord rayRec = loadWavefrontRayIn(rayIndex);
        pixel = rayRec.pixel;
        ScenePathTracePush push = withTextureFeedbackSampling(basePush, pixel);

        HitInfo hit;
        bool found = traceClosestWithRawHit(rayRec.ray, 1.0e-5, sceneView().current.clipOrtho.y, push, hit, rawHit);
        if (!found) {
            WavefrontPathState state = loadWavefrontPathState(pixel, push.width);
            if (push.debugView != kOpenPBRDebugViewFinal) {
                finishWavefrontPath(pixel, float3(0.0), state.specularHitDistance,
                    false, state.primaryEndpoint, push, false);
            } else {
                if (wavefrontCaptureSpecHit(rayRec.flags)) {
                    state.specularHitDistance = 65504.0;
                }
                bool prevDelta = wavefrontPrevDelta(rayRec.flags);
                float misWeight = environmentBsdfMisWeight(push, state.previousBsdfPdf, rayRec.ray.direction, prevDelta);
                float3 missRadiance = environmentRadiance(rayRec.ray.direction, push, false, primaryOriginForPixel(pixel, push)) * misWeight;
                if (prevDelta && push.environmentMode != kEnvironmentModeDisabled) {
                    missRadiance += physicalDeltaMissDisks(getSceneEnvironmentResources(),
                        rayRec.ray.direction, rayRec.ray.origin) * max(push.environmentIntensity, 0.0);
                }
                state.radiance += state.throughput * missRadiance;
                finishWavefrontPath(pixel, state.radiance, state.specularHitDistance,
                    wavefrontPrimarySurface(rayRec.flags), state.primaryEndpoint, push, true);
            }
        } else {
            // Any ray currently inside a dielectric medium (interiorStackCount > 0)
            // routes to Complex so volume attenuation and exterior IOR remain exact.
            bool fastOpaque = (wavefrontStackCount(rayRec.flags) == 0u) &&
                isOpenPbrFastOpaqueMaterial(loadSceneMaterial(hit.materialIndex), push, hit.materialIndex);
            isOpaque = fastOpaque;
            isComplex = !fastOpaque;
        }
    }

    appendWavefrontHitToQueue(kSceneWavefrontOpaqueHitsOffset, isOpaque, pixel, rawHit, rayIndex);
    appendWavefrontHitToQueue(kSceneWavefrontComplexHitsOffset, isComplex, pixel, rawHit, rayIndex);
}
