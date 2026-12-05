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

            float3 radiance;
            float3 throughput;
            uint seed;
            float previousBsdfPdf;
            bool previousScatterDelta;
            float3 primaryEndpoint;
            bool primarySurface;
            float specularHitDistance;
            bool captureSpecularHitDistance;
            RayCone rayCone;

            if (primaryHit) {
                ViewConstants view = sceneView();
                float2 jitter = float2(0.5, 0.5) + view.jitter.xy;
                rayCone = primaryRayConeFromPixel(float2(pixel) + jitter, view.current);
                radiance = float3(0.0);
                throughput = float3(1.0);
                seed = hash(pixel.x + pixel.y * push.width + (push.sampleFrame + 1u) * 0x9e3779b9u);
                previousBsdfPdf = 0.0;
                previousScatterDelta = true;
                primaryEndpoint = hit.position;
                primarySurface = true;
                specularHitDistance = 0.0;
                captureSpecularHitDistance = false;
            } else {
                WavefrontPathState state = loadWavefrontPathState(pixel, push.width);
                radiance = state.radiance;
                throughput = state.throughput;
                seed = state.seed;
                previousBsdfPdf = state.previousBsdfPdf;
                previousScatterDelta = wavefrontPrevDelta(rayFlags);
                primaryEndpoint = state.primaryEndpoint;
                primarySurface = wavefrontPrimarySurface(rayFlags);
                specularHitDistance = state.specularHitDistance;
                captureSpecularHitDistance = wavefrontCaptureSpecHit(rayFlags);
                rayCone = state.rayCone;
                if (captureSpecularHitDistance) {
                    specularHitDistance = hit.t;
                    captureSpecularHitDistance = false;
                }
            }

            rayCone = propagateRayCone(rayCone, hit.t);
            bool terminated = luminanceMax(throughput) <= 0.000001;

            if (!terminated) {
                RayMaterialWork work = sceneRayMaterialWork(hit, rayCone, ray.direction, seed, depth, false);
                var program = makeOpenPBRMaterialProgram(hit.rayConeLodConstant, push, rayCone, ray.direction, seed, false, true);
                let evaluated = evaluateRaySurface(program, work);
                let materialEval = evaluated.closure;
                OpenPBRMaterialParameters material = program.program.material;
                program.program.applyEvaluatedFrame(hit);
                seed = program.program.seed;

                float3 viewDirection = Metallic.ScenePath::safeNormalize(-ray.direction, hit.normal);
                OpenPBRInteriorStack emptyStack = makeOpenPBRInteriorStack();
                uint replacedMask = 0u;
#if SHARC_QUERY
                if (!primaryHit && openPbrCacheQueryActive()) {
                    OpenPBRCacheContext cache = makeOpenPbrPathCacheContext();
                    if (openPbrCacheCanQuery(cache, hit, rayCone, depth, previousScatterDelta)) {
                        OpenPBRCacheAddress cacheAddress = openPbrCacheAddress(
                            cache, hit, materialEval.inputs, material, emptyStack, viewDirection);
                        if (cacheAddress.eligibleMask != 0u) {
                            float3 cachedRadiance;
                            replacedMask = openPbrCacheQuery(cache, cacheAddress, cachedRadiance);
                            radiance += throughput * cachedRadiance;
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
                    lights.seed = seed;

                    OpenPBRDirectLighting directLighting;
                    float3 emission;
                    EnvironmentLightSample lightSample;
                    bool sampledEnvironment;
                    float lightBsdfPdf = 0.0;
                    OpenPBRDiffuseSpecular lightComponents = openPBRMakeZeroDiffuseSpecular();
                    OpenPBRDiffuseSpecular scatterComponents = openPBRMakeZeroDiffuseSpecular();
                    BSDFWeightSample scatter = (BSDFWeightSample)0;

                    {
                        SurfaceSamplingContext sampling;
                        sampling.throughput = throughput;
                        sampling.wavelengths = OpenPBRBaseRGBWavelengthsNm;
                        sampling.exteriorIor = OpenPBRVacuumIor;
                        let prepared = prepareRaySurface(materialEval, work, sampling);

                        emission = max(prepared.emission(), float3(0.0));
                        if (material.emissive.w != 0.0) {
                            radiance += throughput * emission;
                            terminated = true;
                        } else {
                            directLighting = openPbrPrepareDirectAndEnvComponents(
                                prepared, lights, replacedMask, push, seed,
                                sampledEnvironment, lightSample, lightBsdfPdf, lightComponents);
                            scatter = prepared.sampleWeightedComponents(
                                float3(rand(seed), rand(seed), rand(seed)), scatterComponents);
                        }
                    }

                    if (!terminated) {
                        OpenPBRDiffuseSpecular localComponents = openPbrResolveDirectComponents(directLighting, lights);
                        if (sampledEnvironment) {
                            float3 lightWeight = openPBRGetSumOfDiffuseSpecular(lightComponents);
                            float3 shadowTransmittance = float3(0.0);
                            if (lightBsdfPdf > 0.0 && luminanceMax(lightWeight) > 0.0) {
                                float3 shadowOrigin = offsetRay(
                                    hit.position,
                                    openPbrRayOffsetNormal(lightSample.direction, hit.geometryNormal));
                                if (openPbrDebugFlag(push, kOpenPBRDebugDisableShadows)) {
                                    shadowTransmittance = float3(1.0);
                                } else if (openPbrDebugFlag(push, kOpenPBRDebugUseOpaqueShadows)) {
                                    shadowTransmittance = traceShadow(shadowOrigin, lightSample.direction, 10000.0, push)
                                        ? float3(0.0) : float3(1.0);
                                } else {
                                    shadowTransmittance = openPbrShadowTransmittance(
                                        shadowOrigin, lightSample.direction, 10000.0, emptyStack, push);
                                }
                            }
                            if (luminanceMax(shadowTransmittance) > 0.0) {
                                float lightMisWeight = environmentLightMisWeight(
                                    push, lightSample.pdfSolidAngle, lightBsdfPdf);
                                float3 incident = materialEval.occlusion * shadowTransmittance *
                                    (lightSample.radiance * lightMisWeight / max(lightSample.pdfSolidAngle, 0.000001));
                                localComponents = openPBRAddDiffuseSpecular(
                                    localComponents, openPBRScaleDiffuseSpecular(lightComponents, incident));
                            }
                        }

                        radiance += throughput * (emission + openPBRGetSumOfDiffuseSpecular(localComponents));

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
                            float3 sampledDirection = Metallic.ScenePath::safeNormalize(scatter.wiWS, hit.normal);
                            throughput *= max(scatter.weight, float3(0.0));
                            previousBsdfPdf = scatter.pdf;
                            previousScatterDelta = bool(scatter.flags & kBSDFDelta);
                            if (!previousScatterDelta) {
                                rayCone = expandRayConeAfterScatter(rayCone, previousBsdfPdf);
                            }
                            ray.origin = offsetRay(hit.position, openPbrRayOffsetNormal(sampledDirection, hit.geometryNormal));
                            ray.direction = sampledDirection;

                            if (depth >= 2u) {
                                float continueProbability = min(luminanceMax(throughput) + 0.05, 0.92);
                                if (rand(seed) > continueProbability) {
                                    terminated = true;
                                } else {
                                    throughput /= max(continueProbability, 0.001);
                                }
                            }
                            if (!terminated && (depth + 1u >= maxDepth || luminanceMax(throughput) <= 0.000001)) {
                                terminated = true;
                            }
                        }
                    }
                }
            }

            if (terminated) {
                finishWavefrontPath(pixel, radiance, specularHitDistance,
                    primarySurface, primaryEndpoint, push, true);
            } else {
                uint nextFlags = packWavefrontFlags(depth + 1u, 0u, 0u,
                    previousScatterDelta, captureSpecularHitDistance, primarySurface);
                WavefrontPathState nextState;
                nextState.radiance = radiance;
                nextState.seed = seed;
                nextState.throughput = throughput;
                nextState.previousBsdfPdf = previousBsdfPdf;
                nextState.primaryEndpoint = primaryEndpoint;
                nextState.specularHitDistance = specularHitDistance;
                nextState.rayCone = rayCone;
                nextState.flags = nextFlags;
                nextState.interiorStackSlot = kWavefrontInvalidStackSlot;
                storeWavefrontPathState(pixel, push.width, nextState);

                emitNextRay = true;
                outPixel = pixel;
                outRay = ray;
                outFlags = nextFlags;
            }
        }
    }

    appendWavefrontRayOut(emitNextRay, outPixel, outRay, outFlags);
}
