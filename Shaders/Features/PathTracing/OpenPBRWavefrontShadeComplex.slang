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

            bool previousScatterDelta, primarySurface, captureSpecularHitDistance;
            WavefrontPathState state = beginWavefrontShadeState(primaryHit, pixel, rayFlags,
                float3(0.0), false, push,
                previousScatterDelta, primarySurface, captureSpecularHitDistance);
            OpenPBRInteriorStack interiorStack = primaryHit
                ? makeOpenPBRInteriorStack()
                : loadWavefrontInteriorStack(state.interiorStackSlot, wavefrontStackCount(rayFlags));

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
                        state.specularHitDistance = hit.t;
                        captureSpecularHitDistance = false;
                    }
                    if (depth == 0u) { state.primaryEndpoint = hit.position; primarySurface = true; }
                    state.rayCone = propagateRayCone(state.rayCone, hit.t);
                    if (!openPbrDebugFlag(push, kOpenPBRDebugDisableVolumeAttenuation)) {
                        state.throughput *= openPbrVolumeTransmittance(interiorStack, hit.t);
                    }
                    if (luminanceMax(state.throughput) <= 0.000001) {
                        alphaTerminated = true;
                        break;
                    }
                    float alpha = evaluateSceneCoverage(hit.materialIndex,
                        sceneMaterialCoverageParameters(alphaTransport), hit.texcoord, push).opacity;
                    if (rand(state.seed) < alpha) {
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
                    state.radiance = float3(0.0);
                    control = OpenPBRPathControl.Return;
                } else {
                    if (captureSpecularHitDistance) {
                        state.specularHitDistance = 65504.0;
                        captureSpecularHitDistance = false;
                    }
                    state.radiance += state.throughput * openPbrComputeMissRadiance(
                        ray, depth, state.previousBsdfPdf, previousScatterDelta, primaryOrigin, push);
                    control = OpenPBRPathControl.Stop;
                }
            } else {
                if (!skipInitialPrep) {
                    if (captureSpecularHitDistance) {
                        state.specularHitDistance = hit.t;
                        captureSpecularHitDistance = false;
                    }
                    if (depth == 0u) { state.primaryEndpoint = hit.position; primarySurface = true; }
                    state.rayCone = propagateRayCone(state.rayCone, hit.t);
                    if (!openPbrDebugFlag(push, kOpenPBRDebugDisableVolumeAttenuation)) {
                        state.throughput *= openPbrVolumeTransmittance(interiorStack, hit.t);
                    }
                }
                if (luminanceMax(state.throughput) <= 0.000001) {
                    control = OpenPBRPathControl.Stop;
                } else {
                    SceneMaterialData transport = loadSceneMaterial(hit.materialIndex);
                    if (materialDomain(transport) == kMaterialDomainFiber) {
                        const float3 stableNormal = hit.normal;
                        if (dot(hit.normal, ray.direction) > 0) { hit.normal = -hit.normal; }
                        bool continued = shadeSceneFiber(sceneFiberParameters(transport), hit, stableNormal, push, depth,
                            ray, state.rayCone, state.seed, state.throughput, state.radiance, state.previousBsdfPdf, previousScatterDelta);
                        control = continued ? OpenPBRPathControl.Next : OpenPBRPathControl.Stop;
                    } else {
#if METALLIC_CUSTOM_MATERIALS
                        uint family = sceneSurfaceMaterialFamily(hit.materialIndex);
                        if (family == 1u) {
                            var material = makeSceneSlabMaterialProgram<SceneSingleSlabModel>(hit.rayConeLodConstant, push, state.rayCone, ray.direction, state.seed, false, true);
                            control = shadeSlabSurfacePathVertex(material, hit, push, ray, state.rayCone, state.seed, depth,
                                state.radiance, state.throughput, state.previousBsdfPdf, previousScatterDelta,
                                interiorStack, captureSpecularHitDistance
#if SHARC_QUERY
                                , cache
#endif
                            );
                        } else if (family == 2u) {
                            var material = makeSceneSlabMaterialProgram<SceneDualSlabModel>(hit.rayConeLodConstant, push, state.rayCone, ray.direction, state.seed, false, true);
                            control = shadeSlabSurfacePathVertex(material, hit, push, ray, state.rayCone, state.seed, depth,
                                state.radiance, state.throughput, state.previousBsdfPdf, previousScatterDelta,
                                interiorStack, captureSpecularHitDistance
#if SHARC_QUERY
                                , cache
#endif
                            );
                        } else
#endif
                        {
                            control = shadeOpenPBRSurfacePathVertex(hit, push,
                                ray, state.rayCone, state.seed, depth, state.radiance, state.throughput, state.previousBsdfPdf,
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
                finishWavefrontPath(pixel, state.radiance, state.specularHitDistance,
                    false, state.primaryEndpoint, push, false);
            } else if (control == OpenPBRPathControl.Stop || (depth + 1u) >= maxDepth) {
                finishWavefrontPath(pixel, state.radiance, state.specularHitDistance,
                    primarySurface, state.primaryEndpoint, push, true);
            } else {
                if (interiorStack.count > 0u) {
                    storeWavefrontInteriorStack(state.interiorStackSlot, interiorStack);
                }
                state.flags = packWavefrontFlags(depth + 1u, alphaLayers, interiorStack.count,
                    previousScatterDelta, captureSpecularHitDistance, primarySurface);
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
