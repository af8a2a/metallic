module LumenReflectionTemporal;

import ShaderCore;
import ParameterRoot;
import LumenScreenTrace;
import LumenReflectionSampling;

using Metallic;
using Metallic.Lumen;

struct LumenReflectionTemporalParams
{
    ResourceHandle<Texture2D<float4>> position, normal, specular, previousPosition;
    ResourceHandle<Texture2D<float4>> resolvedReflections;
    ResourceHandle<Texture2D<float>> resolvedHitDistance;
    ResourceHandle<Texture2D<float4>> previousLighting;
    ResourceHandle<Texture2D<float>> previousDepth, previousAge;
    ResourceHandle<RWTexture2D<float4>> temporalReflections;
    ResourceHandle<RWTexture2D<float2>> temporalState;
    ResourceHandle<RWTexture2D<float4>> currentLighting;
    ResourceHandle<RWTexture2D<float>> currentDepth, currentAge;
    uint width, height;
    ViewCameraConstants currentCamera, previousCamera;
    uint historyValid, dynamicReprojection, frameIndex;
    float globalLightingFastUpdate;
    ResourceHandle<Texture2D<float>> sceneDepth;
    ResourceHandle<Texture2D<float2>> motionVectors;
    float2 currentJitter, previousJitter;
    uint fastFlags; // bit 0: useSceneDepth, bit 1: useMotionVectors, bit 2: fastPath
    ResourceHandle<StructuredBuffer<uint>> tileMask;
#if defined(METALLIC_LUMEN_REFLECTION_TILED_DENOISE)
    ResourceHandle<StructuredBuffer<uint>> activeTiles, workCounts;
    uint maxDispatchX, countOffset;
#endif
};

static const uint kReflectionTemporalUseSceneDepth    = 1u << 0u;
static const uint kReflectionTemporalUseMotionVectors = 1u << 1u;
static const uint kReflectionTemporalFastPath         = 1u << 2u;

static const uint kReflectionTemporalTileSize = 8u;
static const int kReflectionTemporalTileBorder = 2;
static const uint kReflectionTemporalSharedSize = kReflectionTemporalTileSize + 2u * kReflectionTemporalTileBorder;
static const float kReflectionHistoryDistanceThreshold = 0.03f;
groupshared uint2 sharedResolvedSpecularYCoCg[kReflectionTemporalSharedSize][kReflectionTemporalSharedSize];

// UE6 LumenReflectionDenoiserTemporal.usf, PackLighting / UnpackLighting.
uint2 packReflectionLighting(float4 value)
{
    return uint2(
        f32tof16(value.x) | (f32tof16(value.y) << 16u),
        f32tof16(value.z) | (f32tof16(value.w) << 16u));
}

float4 unpackReflectionLighting(uint2 packed)
{
    return float4(
        f16tof32(packed.x & 0xffffu),
        f16tof32(packed.x >> 16u),
        f16tof32(packed.y & 0xffffu),
        f16tof32(packed.y >> 16u));
}

// UE 5.7.4 LumenReflectionDenoiserCommon.ush.
float3 reflectionRGBToYCoCg(float3 rgb)
{
    float y = dot(rgb, float3(0.25f, 0.5f, 0.25f));
    float co = dot(rgb, float3(0.5f, 0.0f, -0.5f));
    float cg = dot(rgb, float3(-0.25f, 0.5f, -0.25f));
    return float3(y, co, cg);
}

float3 reflectionYCoCgToRGB(float3 ycocg)
{
    float y = ycocg.x;
    float co = ycocg.y;
    float cg = ycocg.z;
    return float3(y + co - cg, y + cg, y - co - cg);
}

struct ReflectionNeighborhood
{
    float3 center, extent;
};

ReflectionNeighborhood getReflectionNeighborhood(uint2 localCoord, float3 centerSample)
{
    centerSample = reflectionRGBToYCoCg(centerSample);
    float weightSum = 1.0f;
    float3 sampleSum = centerSample;
    float3 sampleSqSum = centerSample * centerSample;

    const int kernelSize = 2;
    for (int y = -kernelSize; y <= kernelSize; ++y) {
        for (int x = -kernelSize; x <= kernelSize; ++x) {
            bool center = x == 0 && y == 0;
            bool corner = abs(x) == kernelSize && abs(y) == kernelSize;
            if (!center && !corner) {
                float4 neighbor = unpackReflectionLighting(
                    sharedResolvedSpecularYCoCg[kReflectionTemporalTileBorder + int(localCoord.x) + x]
                        [kReflectionTemporalTileBorder + int(localCoord.y) + y]);
                sampleSum += neighbor.xyz;
                sampleSqSum += neighbor.xyz * neighbor.xyz;
                weightSum += neighbor.w;
            }
        }
    }

    float3 m1 = sampleSum / weightSum;
    float3 m2 = sampleSqSum / weightSum;
    float3 variance = max(m2 - m1 * m1, 0.0f);
    return {m1, sqrt(variance)};
}

struct ReflectionLightingHistory
{
    bool valid;
    float3 specular;
    float secondMoment, numFramesAccumulated;
};

// UE LumenReflectionDenoiserTemporal.usf, GetLightingHistory. Load the four taps in Gather.wzxy order.
ReflectionLightingHistory getReflectionLightingHistory(LumenReflectionTemporalParams params,
    ScreenTraceProjection previous, float3 historyScreenPosition, bool fromReflectHit,
    float3 translatedWorldPosition, float3 sceneWorldNormal, float noise)
{
    ReflectionLightingHistory history = {};
    float2 historyUV = screenTraceScreenUV(historyScreenPosition.xy);
    if (!(all(historyUV >= 0.0f) && all(historyUV <= 1.0f))) { return history; }

    int2 extent = int2(params.width, params.height);
    float2 invExtent = 1.0f / float2(extent);
    // A one-pixel axis has only one point-clamped sample.
    float2 inset = min(0.51f, float2(extent) * 0.5f);
    historyUV = clamp(historyUV, inset * invExtent, (float2(extent) - inset) * invExtent);
    float2 historyTexel = historyUV * float2(extent) - 0.5f;
    int2 pixel = int2(floor(historyTexel));
    float2 bilinear = frac(historyTexel);
    float4 weights = float4(
        (1.0f - bilinear.y) * (1.0f - bilinear.x),
        (1.0f - bilinear.y) * bilinear.x,
        bilinear.y * (1.0f - bilinear.x),
        bilinear.y * bilinear.x);
    int2 taps[4] = {
        clamp(pixel, 0, extent - 1), clamp(pixel + int2(1, 0), 0, extent - 1),
        clamp(pixel + int2(0, 1), 0, extent - 1), clamp(pixel + int2(1, 1), 0, extent - 1)
    };

    // The reference disables REFLECT_HIT_DEPTH_TEST. Only surface history compares scene depth.
    if (!fromReflectHit) {
        let previousDepth = resolveUniform(params.previousDepth);
        float4 sampleDepth = float4(previousDepth.Load(int3(taps[0], 0)), previousDepth.Load(int3(taps[1], 0)),
            previousDepth.Load(int3(taps[2], 0)), previousDepth.Load(int3(taps[3], 0)));
        float depth = screenTraceConvertFromDeviceZ(previous, historyScreenPosition.z);
        float threshold = kReflectionHistoryDistanceThreshold * lerp(0.5f, 1.5f, noise);
        float3 v = normalize(-translatedWorldPosition);
        threshold /= clamp(saturate(dot(v, sceneWorldNormal)), 0.1f, 1.0f);
        float4 distanceToHistory = abs(sampleDepth - depth);
        weights *= select(distanceToHistory >= depth * threshold, 0.0f, 1.0f);
    }

    if (!any(weights > 0.01f)) { return history; }

    let previousLighting = resolveUniform(params.previousLighting);
    float4 specularAndSecondMoment = 0.0f;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        if (weights[i] > 0.0f) {
            float4 sampleHistory = previousLighting.Load(int3(taps[i], 0));
            if (isReflectionLightingValid(sampleHistory.rgb)) {
                sampleHistory.rgb = reflectionRGBToDenoiserSpace(sampleHistory.rgb);
                specularAndSecondMoment += sampleHistory * weights[i];
            } else {
                weights[i] = 0.0f;
            }
        }
    }

    history.valid = any(weights > 0.01f);
    if (history.valid) {
        float invWeightSum = 1.0f / dot(weights, 1.0f);
        specularAndSecondMoment *= invWeightSum;
        history.specular = specularAndSecondMoment.rgb;
        history.secondMoment = specularAndSecondMoment.w;

        let previousAge = resolveUniform(params.previousAge);
        float ageWeighted = 0.0f;
        [unroll]
        for (uint i = 0u; i < 4u; ++i) {
            if (weights[i] > 0.0f) {
                ageWeighted += previousAge.Load(int3(taps[i], 0)) * weights[i];
            }
        }
        history.numFramesAccumulated = (ageWeighted * 32.0f) * invWeightSum;
    }
    return history;
}

float3 previousReflectionScreenPosition(ScreenTraceProjection previous, float3 worldPosition)
{
    float4 previousClip = screenTraceWorldToClip(previous, worldPosition);
    return previousClip.xyz / previousClip.w;
}

// UE6 LumenReflectionDenoiserTemporal.usf, opaque permutation.
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReflectionTemporalMain(uint3 thread : SV_DispatchThreadID, uint3 local : SV_GroupThreadID,
    uint3 group : SV_GroupID)
{
    LumenReflectionTemporalParams params = getParameters<LumenReflectionTemporalParams>();
#if defined(METALLIC_LUMEN_REFLECTION_TILED_DENOISE)
    const uint tileCount = resolveUniform(params.workCounts)[params.countOffset];
    const uint tileIndex = group.y * min(tileCount, params.maxDispatchX) + group.x;
    const bool tileValid = tileIndex < tileCount;
    const uint tile = tileValid ? resolveUniform(params.activeTiles)[tileIndex] : 0u;
    const uint2 tileOrigin = uint2(tile & 0xfffu, tile >> 12u) * kReflectionTemporalTileSize;
    const uint2 pixel = tileOrigin + local.xy;
#else
    const bool tileValid = true;
    const uint2 tileOrigin = group.xy * kReflectionTemporalTileSize;
    const uint2 pixel = thread.xy;
#endif
    uint2 extent = uint2(params.width, params.height);
    let resolved = resolveUniform(params.resolvedReflections);
    const bool fastPath = (params.fastFlags & kReflectionTemporalFastPath) != 0u;
    const uint tilesX = (params.width + 7u) >> 3u;
    if (tileValid) {
        for (uint y = local.y; y < kReflectionTemporalSharedSize; y += kReflectionTemporalTileSize) {
            for (uint x = local.x; x < kReflectionTemporalSharedSize; x += kReflectionTemporalTileSize) {
                int2 coord = int2(tileOrigin + uint2(x, y)) - kReflectionTemporalTileBorder;
                float4 ycocgAndWeight = 0.0f;
                bool corner = (x == 0u || x + 1u == kReflectionTemporalSharedSize) &&
                    (y == 0u || y + 1u == kReflectionTemporalSharedSize);
                if (!corner && all(coord >= 0) && all(coord < int2(extent))) {
                    bool tileActive = true;
                    if (fastPath) {
                        const bool inCenterTile = (x >= uint(kReflectionTemporalTileBorder) &&
                                                   x < uint(kReflectionTemporalTileBorder) + kReflectionTemporalTileSize &&
                                                   y >= uint(kReflectionTemporalTileBorder) &&
                                                   y < uint(kReflectionTemporalTileBorder) + kReflectionTemporalTileSize);
                        if (!inCenterTile) {
                            uint2 nTile = uint2(coord) >> 3u;
                            tileActive = resolveUniform(params.tileMask)[nTile.y * tilesX + nTile.x] != 0u;
                        }
                    }
                    if (tileActive) {
                        float3 sample = resolved.Load(int3(coord, 0)).rgb;
                        if (isReflectionLightingValid(sample)) {
                            ycocgAndWeight = float4(reflectionRGBToYCoCg(reflectionRGBToDenoiserSpace(sample)), 1.0f);
                        }
                    }
                }
                sharedResolvedSpecularYCoCg[x][y] = packReflectionLighting(ycocgAndWeight);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (!tileValid || any(pixel >= extent)) { return; }
    const bool useSceneDepth = (params.fastFlags & kReflectionTemporalUseSceneDepth) != 0u;
    float4 centerResolved = resolved.Load(int3(pixel, 0));
    float3 specularLighting = centerResolved.rgb;
    float secondMoment = 0.0f;
    float numFramesAccumulated = 0.0f;
    uint historyMethod = 0u;
    float sceneDepth = 0.0f;
    float3 jitteredWorldPos = 0.0f;
    if (useSceneDepth) {
        float dz = resolveUniform(params.sceneDepth).Load(int3(pixel, 0));
        if (dz > 0.0f) {
            float nearP = params.currentCamera.clipOrtho.x;
            float farP = params.currentCamera.clipOrtho.y;
            sceneDepth = params.currentCamera.upProjection.w > 0.5f
                ? lerp(farP, nearP, dz)
                : (nearP * farP) / (nearP + dz * (farP - nearP));
        }
    } else {
        float4 position = resolveUniform(params.position).Load(int3(pixel, 0));
        jitteredWorldPos = position.xyz;
        sceneDepth = position.w;
    }

    if (isReflectionLightingValid(specularLighting)) {
        specularLighting = reflectionRGBToDenoiserSpace(specularLighting);
        float luminance = WorkingColor.luminance(specularLighting);
        secondMoment = luminance * luminance;

        if (params.historyValid != 0u) {
            ScreenTraceProjection current = makeScreenTraceProjection(params.currentCamera, 0.0f);
            ScreenTraceProjection previous = makeScreenTraceProjection(params.previousCamera, 0.0f);
            float2 screenUV = (float2(pixel) + 0.5f) / float2(extent);
            float2 screenPosition = screenTraceScreenPosition(screenUV);
            float3 worldPosition = screenTraceScreenToWorld(current, screenPosition, sceneDepth);
            float3 translatedWorldPosition = worldPosition - params.currentCamera.eye.xyz;
            float3 motionOffset = 0.0f;
            if (params.dynamicReprojection != 0u) {
                if (useSceneDepth) {
                    float2 jitteredScreen = screenPosition + (params.currentJitter / float2(extent)) * float2(2.0f, -2.0f);
                    jitteredWorldPos = screenTraceScreenToWorld(current, jitteredScreen, sceneDepth);
                }
                if ((params.fastFlags & kReflectionTemporalUseMotionVectors) != 0u) {
                    float2 mv = resolveUniform(params.motionVectors).Load(int3(pixel, 0));
                    float2 currJitteredUV = (float2(pixel) + 0.5f + params.currentJitter) / float2(extent);
                    float2 prevScreenXY = screenTraceScreenPosition(currJitteredUV + mv);
                    float3 staticPrevScreen = previousReflectionScreenPosition(previous, jitteredWorldPos);
                    motionOffset = float3(prevScreenXY - staticPrevScreen.xy, 0.0f);
                } else {
                    float4 previousPosition = resolveUniform(params.previousPosition).Load(int3(pixel, 0));
                    if (previousPosition.w > 0.0f) {
                        // Apply only the object-motion part of receiver velocity to the virtual hit projection.
                        motionOffset = previousReflectionScreenPosition(previous, previousPosition.xyz) -
                            previousReflectionScreenPosition(previous, jitteredWorldPos);
                    }
                }
            }

            float roughness = resolveUniform(params.specular).Load(int3(pixel, 0)).w;
            float s = saturate(1.0f - roughness);
            float dominantDirectionFactor = s * (sqrt(s) + roughness);
            float3 normal = normalize(resolveUniform(params.normal).Load(int3(pixel, 0)).xyz);
            float noise = screenTraceNoise(float2(pixel), float(params.frameIndex % 8u));

            ReflectionLightingHistory hitHistory = {};
            if (dominantDirectionFactor > 0.5f) {
                float hitDistance = (fastPath
                    ? centerResolved.a
                    : resolveUniform(params.resolvedHitDistance).Load(int3(pixel, 0))) * 0.01f;
                float3 virtualHit = screenTraceScreenToWorld(current, screenPosition, sceneDepth + hitDistance);
                float3 historyScreen = previousReflectionScreenPosition(previous, virtualHit) + motionOffset;
                hitHistory = getReflectionLightingHistory(params, previous, historyScreen, true,
                    translatedWorldPosition, normal, noise);
            }

            float3 surfaceHistoryScreen = previousReflectionScreenPosition(previous, worldPosition) + motionOffset;
            ReflectionLightingHistory surfaceHistory = getReflectionLightingHistory(params, previous,
                surfaceHistoryScreen, false, translatedWorldPosition, normal, noise);

            float maxFramesAccumulated = getReflectionMaxFramesAccumulated(roughness);
            if (params.globalLightingFastUpdate > 0.0f) {
                float fastMaxFrames = min(maxFramesAccumulated, 4.0f);
                maxFramesAccumulated = lerp(maxFramesAccumulated, fastMaxFrames, saturate(params.globalLightingFastUpdate));
            }
            if (surfaceHistory.valid || hitHistory.valid) {
                bool reconstructedSample = false;
#if defined(METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X)
                if (any(pixel % 2u != lumenReflectionScreenTileJitter(pixel / 2u, params.frameIndex))) {
                    reconstructedSample = true;
                }
#endif

                float3 hitYCoCg = reflectionRGBToYCoCg(hitHistory.specular);
                float3 surfaceYCoCg = reflectionRGBToYCoCg(surfaceHistory.specular);
                ReflectionNeighborhood neighborhood = getReflectionNeighborhood(local.xy, specularLighting);
                if (reconstructedSample) {
                    neighborhood.extent *= 2.0f;
                }

                float3 clampedHitYCoCg = clamp(hitYCoCg, neighborhood.center - neighborhood.extent,
                    neighborhood.center + neighborhood.extent);
                float3 clampedSurfaceYCoCg = clamp(surfaceYCoCg, neighborhood.center - neighborhood.extent,
                    neighborhood.center + neighborhood.extent);

                float hitError = length(neighborhood.center - hitYCoCg);
                float surfaceError = length(neighborhood.center - surfaceYCoCg);

                float surfaceHistoryAlpha = 0.0f;
                if (!hitHistory.valid) {
                    surfaceHistoryAlpha = 1.0f;
                } else if (surfaceHistory.valid && hitError > surfaceError + 0.01f) {
                    surfaceHistoryAlpha = 0.8f;
                }

                float3 historyYCoCg = lerp(hitYCoCg, surfaceYCoCg, surfaceHistoryAlpha);
                float3 clampedHistoryYCoCg = lerp(clampedHitYCoCg, clampedSurfaceYCoCg, surfaceHistoryAlpha);

                float normalizedDistance = length(abs(clampedHistoryYCoCg - historyYCoCg) / max(neighborhood.extent, 0.1f));
                float confidence = saturate(1.0f - normalizedDistance);
                float3 clampedHistoryLighting = reflectionYCoCgToRGB(clampedHistoryYCoCg);
                float clampedSecondMoment = lerp(hitHistory.secondMoment, surfaceHistory.secondMoment, surfaceHistoryAlpha);

                confidence = 0.75f * confidence + 0.25f;
                bool useSurfaceHistory = surfaceHistoryAlpha > 0.5f;
                historyMethod = useSurfaceHistory ? 2u : 1u;
                float baseNumFrames = useSurfaceHistory ? surfaceHistory.numFramesAccumulated : hitHistory.numFramesAccumulated;
                numFramesAccumulated = min(baseNumFrames * confidence + 1.0f, maxFramesAccumulated);
                float alpha = 1.0f / (numFramesAccumulated + (reconstructedSample ? 4.0f : 0.0f));
                specularLighting = lerp(clampedHistoryLighting, specularLighting, alpha);
                secondMoment = lerp(clampedSecondMoment, secondMoment, alpha);
            }
        }

        specularLighting = max(WorkingColor.sanitizeRadiance(specularLighting), 0.0f);
        secondMoment = max(isfinite(secondMoment) ? secondMoment : 0.0f, 0.0f);
        specularLighting = reflectionDenoiserSpaceToRGB(specularLighting);
    }

    if (!fastPath) {
        float fade = centerResolved.a;
        resolveUniform(params.temporalReflections)[pixel] = float4(specularLighting, fade);
        resolveUniform(params.temporalState)[pixel] = float2(numFramesAccumulated, float(historyMethod));
    }
    resolveUniform(params.currentLighting)[pixel] = float4(specularLighting, secondMoment);
    resolveUniform(params.currentDepth)[pixel] = sceneDepth;
    resolveUniform(params.currentAge)[pixel] = numFramesAccumulated / 32.0f;
}
