#language slang 2026
module OpenPBRWavefrontShadeComplex;

import Core;
import Material;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import SceneRayTraversal;
import OpenPBRSurface;
import OpenPBRGuidesCore;
import OpenPBRShadowTransmittance;
import SceneFiberPath;
import OpenPBRPathTracing;
import OpenPBRWavefrontState;

using Metallic;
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
void openPbrWavefrontShadeComplexMain(uint3 id : SV_DispatchThreadID)
{
    uint hitIndex = id.x;
    uint activeCount = loadWavefrontQueueCount(kSceneWavefrontComplexHitsOffset);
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
        bool found = loadWavefrontHitFromQueue(kSceneWavefrontComplexHitsOffset, hitIndex, basePush,
            pixel, ray, rayIndex, rayFlags, hit);
        if (found) {
            ScenePathTracePush push = withTextureFeedbackSampling(basePush, pixel);
            uint maxDepth = clamp(push.maxDepth, 1u, 32u);
            uint depth = wavefrontDepth(rayFlags);
            uint alphaLayers = wavefrontAlphaLayers(rayFlags);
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
            uint stackSlot;
            OpenPBRInteriorStack interiorStack;

            if (primaryHit) {
                ViewConstants view = sceneView();
                float2 jitter = float2(0.5, 0.5) + view.jitter.xy;
                rayCone = primaryRayConeFromPixel(float2(pixel) + jitter, view.current);
                radiance = float3(0.0);
                throughput = float3(1.0);
                seed = hash(pixel.x + pixel.y * push.width + (push.sampleFrame + 1u) * 0x9e3779b9u);
                previousBsdfPdf = 0.0;
                previousScatterDelta = true;
                primaryEndpoint = float3(0.0);
                primarySurface = false;
                specularHitDistance = 0.0;
                captureSpecularHitDistance = false;
                stackSlot = kWavefrontInvalidStackSlot;
                interiorStack = makeOpenPBRInteriorStack();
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
                stackSlot = state.interiorStackSlot;
                interiorStack = loadWavefrontInteriorStack(stackSlot, wavefrontStackCount(rayFlags));
            }

#if SHARC_QUERY
            OpenPBRCacheContext cache = makeOpenPbrPathCacheContext();
#endif
            float3 primaryOrigin = primaryOriginForPixel(pixel, push);
            OpenPBRPathControl control = OpenPBRPathControl.Stop;

            // Single-vertex shading: handle rare stochastic alpha-blend pass-through in a
            // small pre-loop so the heavy OpenPBR/Fiber/Slab shader stays completely linear.
            bool alphaTerminated = false;
            bool skipInitialPrep = false;
            if (push.debugView == kOpenPBRDebugViewFinal) {
                [loop]
                while (found && alphaLayers < 16u) {
                    SceneMaterialData alphaTransport = loadSceneMaterial(hit.materialIndex);
                    if (alphaTransport.textureParams.w <= 1.5) { break; }
                    if (captureSpecularHitDistance) {
                        specularHitDistance = hit.t;
                        captureSpecularHitDistance = false;
                    }
                    if (depth == 0u) { primaryEndpoint = hit.position; primarySurface = true; }
                    rayCone = propagateRayCone(rayCone, hit.t);
                    if (!openPbrDebugFlag(push, kOpenPBRDebugDisableVolumeAttenuation)) {
                        throughput *= openPbrVolumeTransmittance(interiorStack, hit.t);
                    }
                    if (luminanceMax(throughput) <= 0.000001) {
                        alphaTerminated = true;
                        break;
                    }
                    float alpha = evaluateSceneCoverage(hit.materialIndex,
                        sceneMaterialCoverageParameters(alphaTransport), hit.texcoord, push).opacity;
                    if (rand(seed) < alpha) {
                        skipInitialPrep = true;
                        break;
                    }
                    if (++alphaLayers >= 16u) {
                        alphaTerminated = true;
                        break;
                    }
                    ray.origin = offsetRay(hit.position, openPbrRayOffsetNormal(ray.direction, hit.geometryNormal));
                    if (depth == 0u) { primarySurface = false; }
                    found = traceClosest(ray, push, hit);
                }
            }

            if (alphaTerminated) {
                control = OpenPBRPathControl.Stop;
            } else if (!found) {
                // Only reachable if alpha-blend pass-through exited into the sky.
                if (push.debugView != kOpenPBRDebugViewFinal) {
                    radiance = float3(0.0);
                    control = OpenPBRPathControl.Return;
                } else {
                    if (captureSpecularHitDistance) {
                        specularHitDistance = 65504.0;
                        captureSpecularHitDistance = false;
                    }
                    float misWeight = depth == 0u ? 1.0
                        : environmentBsdfMisWeight(push, previousBsdfPdf, ray.direction, previousScatterDelta);
                    float3 missRadiance = environmentRadiance(ray.direction, push, depth == 0u, primaryOrigin) * misWeight;
                    if (depth > 0u && previousScatterDelta && push.environmentMode != kEnvironmentModeDisabled) {
                        missRadiance += physicalDeltaMissDisks(getSceneEnvironmentResources(),
                            ray.direction, ray.origin) * max(push.environmentIntensity, 0.0);
                    }
                    radiance += throughput * missRadiance;
                    control = OpenPBRPathControl.Stop;
                }
            } else {
                if (!skipInitialPrep) {
                    if (captureSpecularHitDistance) {
                        specularHitDistance = hit.t;
                        captureSpecularHitDistance = false;
                    }
                    if (depth == 0u) { primaryEndpoint = hit.position; primarySurface = true; }
                    rayCone = propagateRayCone(rayCone, hit.t);
                    if (!openPbrDebugFlag(push, kOpenPBRDebugDisableVolumeAttenuation)) {
                        throughput *= openPbrVolumeTransmittance(interiorStack, hit.t);
                    }
                }
                if (luminanceMax(throughput) <= 0.000001) {
                    control = OpenPBRPathControl.Stop;
                } else {
                    SceneMaterialData transport = loadSceneMaterial(hit.materialIndex);
                    if (materialDomain(transport) == kMaterialDomainFiber) {
                        const float3 stableNormal = hit.normal;
                        if (dot(hit.normal, ray.direction) > 0) { hit.normal = -hit.normal; }
                        bool continued = shadeSceneFiber(sceneFiberParameters(transport), hit, stableNormal, push, depth,
                            ray, rayCone, seed, throughput, radiance, previousBsdfPdf, previousScatterDelta);
                        control = continued ? OpenPBRPathControl.Next : OpenPBRPathControl.Stop;
                    } else {
#if METALLIC_CUSTOM_MATERIALS
                        uint family = sceneSurfaceMaterialFamily(hit.materialIndex);
                        if (family == 1u) {
                            var material = makeSceneSlabMaterialProgram<SceneSingleSlabModel>(hit.rayConeLodConstant, push, rayCone, ray.direction, seed, false, true);
                            control = shadeSlabSurfacePathVertex(material, hit, push, ray, rayCone, seed, depth,
                                radiance, throughput, previousBsdfPdf, previousScatterDelta,
                                interiorStack, captureSpecularHitDistance
#if SHARC_QUERY
                                , cache
#endif
                            );
                        } else if (family == 2u) {
                            var material = makeSceneSlabMaterialProgram<SceneDualSlabModel>(hit.rayConeLodConstant, push, rayCone, ray.direction, seed, false, true);
                            control = shadeSlabSurfacePathVertex(material, hit, push, ray, rayCone, seed, depth,
                                radiance, throughput, previousBsdfPdf, previousScatterDelta,
                                interiorStack, captureSpecularHitDistance
#if SHARC_QUERY
                                , cache
#endif
                            );
                        } else
#endif
                        {
                            control = shadeOpenPBRSurfacePathVertex(hit, push,
                                ray, rayCone, seed, depth, radiance, throughput, previousBsdfPdf,
                                previousScatterDelta, interiorStack, captureSpecularHitDistance
#if SHARC_QUERY
                                , cache
#endif
                            );
                        }
                    }
                }
            }

            if (control == OpenPBRPathControl.Return) {
                finishWavefrontPath(pixel, radiance, specularHitDistance,
                    false, primaryEndpoint, push, false);
            } else if (control == OpenPBRPathControl.Stop || (depth + 1u) >= maxDepth) {
                finishWavefrontPath(pixel, radiance, specularHitDistance,
                    primarySurface, primaryEndpoint, push, true);
            } else {
                if (interiorStack.count > 0u) {
                    storeWavefrontInteriorStack(stackSlot, interiorStack);
                }
                uint nextFlags = packWavefrontFlags(depth + 1u, alphaLayers, interiorStack.count,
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
                nextState.interiorStackSlot = stackSlot;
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
