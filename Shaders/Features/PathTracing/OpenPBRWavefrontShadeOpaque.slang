#language slang 2026
module OpenPBRWavefrontShadeOpaque;

import Core;
import Material;
import MaterialProgram;
import OpenPBRMaterialParameters;
import Lighting;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import OpenPBR;
import OpenPBRClosure;
import OpenPBRSurface;
import SurfaceLighting;
import SceneRayTraversal;
import ScenePathCache;
import OpenPBRGuidesCore;
import OpenPBRShadowTransmittance;
import OpenPBRPathTracing;
import OpenPBRWavefrontState;

using Metallic;
using Metallic.Material;
using Metallic.Lighting;
using Metallic.SceneSurface;
using Metallic.ScenePath;
using Metallic.OpenPBR;
using Metallic.SceneOpenPBR;
using Metallic.ScenePathTracing;
using Metallic.OpenPBRPathTracing;
using Metallic.OpenPBRWavefront;

[MaximallyReconverges]
[shader("compute")]
[numthreads(64, 1, 1)]
void openPbrWavefrontShadeOpaqueMain(uint3 id : SV_DispatchThreadID)
{
    uint hitIndex = id.x;
    uint activeCount = loadWavefrontQueueCount(kSceneWavefrontOpaqueHitsOffset);
    bool emitNextRay = false;
    uint2 outPixel = uint2(0u);
    Ray outRay = (Ray)0;
    uint outFlags = 0u;

    if (hitIndex < activeCount) {
        ScenePathTracePush basePush = getConstants<ScenePathTracePush>();
        uint2 pixel;
        Ray ray;
        uint rayIndex;
        uint rayFlags;
        HitInfo hit;
        bool validHit = loadWavefrontHitFromQueue(kSceneWavefrontOpaqueHitsOffset, hitIndex, basePush,
            pixel, ray, rayIndex, rayFlags, hit);
        if (validHit) {
            ScenePathTracePush push = withTextureFeedbackSampling(basePush, pixel);
            uint maxDepth = clamp(push.maxDepth, 1u, 32u);
            uint depth = wavefrontDepth(rayFlags);
            bool primaryHit = (rayIndex == kWavefrontPrimaryRayIndex);

            bool previousScatterDelta, primarySurface, captureSpecularHitDistance;
            WavefrontPathState state = beginWavefrontShadeState(primaryHit, pixel, rayFlags,
                hit.position, true, push,
                previousScatterDelta, primarySurface, captureSpecularHitDistance);
            if (!primaryHit && captureSpecularHitDistance) {
                state.specularHitDistance = hit.t;
                captureSpecularHitDistance = false;
            }

            state.rayCone = propagateRayCone(state.rayCone, hit.t);
            bool terminated = luminanceMax(state.throughput) <= 0.000001;

            if (!terminated) {
                RayMaterialWork work = sceneRayMaterialWork(hit, state.rayCone, ray.direction, state.seed, depth, false);
                var program = makeOpenPBRMaterialProgram(hit.rayConeLodConstant, push, state.rayCone, ray.direction, state.seed, false, true);
                let evaluated = evaluateRaySurface(program, work);
                let materialEval = evaluated.closure;
                OpenPBRMaterialParameters material = program.program.material;
                program.program.applyEvaluatedFrame(hit);
                state.seed = program.program.seed;

                float3 viewDirection = Metallic::safeNormalize(-ray.direction, hit.normal);
                OpenPBRInteriorStack emptyStack = makeOpenPBRInteriorStack();
                uint replacedMask = 0u;
#if SHARC_QUERY
                if (!primaryHit && openPbrCacheQueryActive()) {
                    OpenPBRCacheContext cache = makeOpenPbrPathCacheContext();
                    if (openPbrCacheCanQuery(cache, hit, state.rayCone, depth, previousScatterDelta)) {
                        OpenPBRCacheAddress cacheAddress = openPbrCacheAddress(
                            cache, hit, materialEval.inputs, material, emptyStack, viewDirection);
                        if (cacheAddress.eligibleMask != 0u) {
                            float3 cachedRadiance;
                            replacedMask = openPbrCacheQuery(cache, cacheAddress, cachedRadiance);
                            state.radiance += state.throughput * cachedRadiance;
                            if ((replacedMask | cacheAddress.absentMask) == 3u) {
                                terminated = true;
                            }
                        }
                    }
                }
#endif
                if (!terminated) {
                    PathSurfaceLights lights;
                    lights.push = push;
                    lights.hit = hit;
                    lights.surfaceIor = openPbrMaterialIor(material);
                    lights.transmittingSurface = false;
                    lights.interiorStack = emptyStack;
                    lights.viewDirection = viewDirection;
                    lights.seed = state.seed;

                    OpenPBRDirectLighting directLighting;
                    float3 emission;
                    EnvironmentLightSample lightSample;
                    bool sampledEnvironment;
                    float lightBsdfPdf = 0.0;
                    OpenPBRDiffuseSpecular lightComponents = openPBRMakeZeroDiffuseSpecular();
                    OpenPBRDiffuseSpecular scatterComponents = openPBRMakeZeroDiffuseSpecular();
                    BSDFWeightSample scatter = BSDFWeightSample();

                    {
                        SurfaceSamplingContext sampling;
                        sampling.throughput = state.throughput;
                        sampling.wavelengths = OpenPBRBaseRGBWavelengthsNm;
                        sampling.exteriorIor = OpenPBRVacuumIor;
                        let prepared = prepareRaySurface(materialEval, work, sampling);

                        emission = max(prepared.emission(), float3(0.0));
                        if (material.emissive.w != 0.0) {
                            state.radiance += state.throughput * emission;
                            terminated = true;
                        } else {
                            directLighting = openPbrPrepareDirectAndEnvComponents(
                                prepared, lights, replacedMask, push, state.seed,
                                sampledEnvironment, lightSample, lightBsdfPdf, lightComponents);
                            scatter = prepared.sampleWeightedComponents(
                                float3(rand(state.seed), rand(state.seed), rand(state.seed)), scatterComponents);
                        }
                    }

                    if (!terminated) {
                        OpenPBRDiffuseSpecular localComponents = openPbrResolveDirectComponents(directLighting, lights);
                        if (sampledEnvironment) {
                            float3 lightWeight = openPBRGetSumOfDiffuseSpecular(lightComponents);
                            float3 shadowTransmittance = (lightBsdfPdf > 0.0 && luminanceMax(lightWeight) > 0.0)
                                ? openPbrEnvironmentShadowTransmittance(hit, lightSample.direction, emptyStack, push)
                                : float3(0.0);
                            if (luminanceMax(shadowTransmittance) > 0.0) {
                                float lightMisWeight = environmentLightMisWeight(
                                    push, lightSample.pdfSolidAngle, lightBsdfPdf);
                                float3 incident = materialEval.occlusion * shadowTransmittance *
                                    (lightSample.radiance * lightMisWeight / max(lightSample.pdfSolidAngle, 0.000001));
                                localComponents = openPBRAddDiffuseSpecular(
                                    localComponents, openPBRScaleDiffuseSpecular(lightComponents, incident));
                            }
                        }

                        state.radiance += state.throughput * (emission + openPBRGetSumOfDiffuseSpecular(localComponents));

                        scatterComponents = openPbrSelectComponents(scatterComponents, replacedMask);
                        scatter.weight = openPBRGetSumOfDiffuseSpecular(scatterComponents);
                        if (scatter.pdf <= 0.0 || scatter.flags == 0u) {
                            terminated = true;
                        } else {
                            if (depth == 0u) {
                                captureSpecularHitDistance =
                                    bool(scatter.flags & kBSDFReflection) &&
                                    bool(scatter.flags & (kBSDFGlossy | kBSDFDelta));
                            }
                            float3 sampledDirection = Metallic::safeNormalize(scatter.wiWS, hit.normal);
                            state.throughput *= max(scatter.weight, float3(0.0));
                            state.previousBsdfPdf = scatter.pdf;
                            previousScatterDelta = bool(scatter.flags & kBSDFDelta);
                            if (!previousScatterDelta) {
                                state.rayCone = expandRayConeAfterScatter(state.rayCone, state.previousBsdfPdf);
                            }
                            ray.origin = offsetRay(hit.position, openPbrRayOffsetNormal(sampledDirection, hit.geometryNormal));
                            ray.direction = sampledDirection;

                            float rrScale;
                            if (!openPbrRussianRouletteContinue(depth, state.throughput, state.seed, rrScale) ||
                                depth + 1u >= maxDepth || luminanceMax(state.throughput) <= 0.000001) {
                                terminated = true;
                            }
                        }
                    }
                }
            }

            if (terminated) {
                finishWavefrontPath(pixel, state.radiance, state.specularHitDistance,
                    primarySurface, state.primaryEndpoint, push, true);
            } else {
                state.flags = packWavefrontFlags(depth + 1u, 0u, 0u,
                    previousScatterDelta, captureSpecularHitDistance, primarySurface);
                state.interiorStackSlot = kWavefrontInvalidStackSlot;
                storeWavefrontPathState(pixel, push.width, state);

                emitNextRay = true;
                outPixel = pixel;
                outRay = ray;
                outFlags = state.flags;
            }
        }
    }

    appendWavefrontRayOut(emitNextRay, outPixel, outRay, outFlags);
}
