module VolumetricCloudView;

// METALLIC_CLOUD_SHADING_MODE:
//   -1 (default): compile both Analytical and Neural paths (selected via p.shadingMode)
//    0: Analytical-only (dead-strips NeuralCloudShading / MLP / vertical optical depth)
//    1: Neural-only (dead-strips Analytical 3-octave shading)
//    2: Neural Froxel-only (ultra-light volume lookup + analytic dominant SS; dead-strips MLP/shadows/voxels)
#ifndef METALLIC_CLOUD_SHADING_MODE
#define METALLIC_CLOUD_SHADING_MODE -1
#endif

#ifndef METALLIC_CLOUD_SHELL_ONLY
#define METALLIC_CLOUD_SHELL_ONLY 0
#endif

import ShaderCore;
import ParameterRoot;
import Atmosphere;
import AtmosphereVirtualShadowMap;
import Clouds;
import SimpleVolumetricCloud;
import CloudLightEnvironment;
import VolumetricCloudLighting;
#if METALLIC_CLOUD_SHADING_MODE != 0
import NeuralCloudShading;
#endif
import VolumetricCloudViewTrace;
import LumenProbeMath;
import LumenScreenTrace;
import VolumetricCloudComposite;
using Metallic;
using Metallic.Atmosphere;
using Metallic.Clouds;
using Metallic.Lumen;

__include "VolumetricCloudViewFarShadow.slang";
__include "VolumetricCloudViewTemporal.slang";

// Reference: UE 5.7.4 NvRTX VolumetricCloud.usf, DistanceFromCloudLayerEntryPoint.
static const float kStopTracingTransmittance = 0.005f;
static const float kStopTracingTransmittanceFast = 0.015f;
static const float kCloudNeuralSkipTinyMsWeight = 0.003f;
static const float kVoxelCloudViewStepMeters = 16.0f;

float cloudStopTracingTransmittance(VolumetricCloudViewParams p)
{
#if METALLIC_CLOUD_SHADING_MODE == 0
    return kStopTracingTransmittance;
#else
    bool isNeural =
#if METALLIC_CLOUD_SHADING_MODE == 1 || METALLIC_CLOUD_SHADING_MODE == 2
        true;
#else
        p.shadingMode == kCloudShadingNeural;
#endif
    return (isNeural && (p.neuralEvalFlags & kCloudNeuralFlagEarlyOutT015) != 0u)
        ? kStopTracingTransmittanceFast
        : kStopTracingTransmittance;
#endif
}

uint voxelCloudWholeSteps(float distanceMeters, uint remainingSteps)
{
    // Round down from the boundary with room for the FP32 ray and cell-exit math.
    // The last discarded midpoint is then another half step inside the empty span.
    float conservativeSteps = max(0.0f, distanceMeters - 0.125f) / kVoxelCloudViewStepMeters;
    return uint(min(conservativeSteps, float(remainingSteps)));
}

uint voxelCloudCellMergeLimit(GPUAtmosphereParameters a, float2 bodyBounds)
{
    // Billow erosion can only lower the body. Use the maximum possible threshold
    // to bound the low end without reading the detail texture for step selection.
    float maxErosion = a.cloudDetailSampling.x > 0.0f ? 0.3f * a.cloudDetailSampling.y : 0.0f;
    float minBody = saturate((bodyBounds.x - maxErosion) / (1.0f - maxErosion));
    if (minBody <= 0.0f) { return 1u; }
    float extinctionScale = a.cloudOptics.x * 0.001f * a.cloudLayer.w;
    float minExtinction = saturate(minBody * extinctionScale);
    float maxExtinction = saturate(bodyBounds.y * extinctionScale);
    float variation = maxExtinction - minExtinction;
    // Limit both the optical depth of a merged interval and its range over the
    // cell. Keep the reference step in mixed cells and at sharp cloud edges.
    float stepFraction = max(maxExtinction * (kVoxelCloudViewStepMeters / 0.5f),
        variation * (kVoxelCloudViewStepMeters / 0.04f));
    return stepFraction * 3.0f <= 1.0f ? 3u : (stepFraction * 2.0f <= 1.0f ? 2u : 1u);
}

#if METALLIC_CLOUD_SHADING_MODE != 1 && METALLIC_CLOUD_SHADING_MODE != 2
float3 cloudDirectTransmittance<let allowVoxelCloud : bool>(VolumetricCloudViewParams p,
    GPUAtmosphereParameters a, float3 positionKm, float3 lightDir, uint lightIndex,
    float3 illuminance, DirectionalAtmosphereShadow shadow, float tKm)
{
    if (all(illuminance <= 0.0f)) { return 0.0f; }
    float opaqueShadow = shadow.visibility(tKm);
    if (opaqueShadow == 0.0f) { return 0.0f; }
    return opaqueShadow * cloudViewShadowTransmittance<allowVoxelCloud>(p, a, positionKm, lightDir, lightIndex);
}
#endif

#if METALLIC_CLOUD_SHADING_MODE != 0 && METALLIC_CLOUD_SHADING_MODE != 2
// Single-loop (tauNear, tauSun) optical depths for neural shading:
// reuses RGBA16F farShadowCache inside +-32 km (outside 500 m camera fade) and
// optionally caches the smooth far shadow tail in registers every 4th hit outside +-32 km.
float2 cloudViewShadowOpticalDepths<let allowVoxelCloud : bool>(
    VolumetricCloudViewParams p, GPUAtmosphereParameters a, float3 positionKm,
    float3 lightDir, uint lightIndex, CloudFarShadowSample farSample, bool voxelCloud,
    bool refreshInRayFar, inout float inRayFarTau, inout bool hasInRayFarTau)
{
    uint sampleCount = p.shadowViewRaySampleMaxCount;
    if (allowVoxelCloud && voxelCloud) {
        return cloudShadowNearAndTotalOpticalDepth<true>(a, positionKm, lightDir, sampleCount);
    }

    bool canUseFsc = farSample.blend > 0.0f;
    if (canUseFsc) {
        float split = float(kCloudNearShadowTaps) / float(max(sampleCount, 1u));
        float nearestT = clamp(-dot(farSample.relativeKm, lightDir),
            kCloudShadowLengthKm * split * split, kCloudShadowLengthKm);
        float3 nearest = farSample.relativeKm + nearestT * lightDir;
        if (dot(nearest, nearest) < kCloudCameraFadeKm * kCloudCameraFadeKm) {
            canUseFsc = false;
        }
    }

    float fscFarTau = lightIndex == 0u ? farSample.sunFarTau : farSample.moonFarTau;
    bool fullFsc = canUseFsc && (farSample.blend >= 0.999f);
    bool useInRayCached = !fullFsc && !refreshInRayFar && hasInRayFarTau;
    bool needFullTail = !fullFsc && !useInRayCached;

    uint clampedSamples = max(sampleCount, 1u);
    uint nearTaps = min(kCloudNearShadowTaps, clampedSamples);
    uint endTap = needFullTail ? clampedSamples : nearTaps;
    bool leftNearLayer = false;
    float2 nearAndTotal = cloudShadowOpticalDepthRangeSplit(
        a, positionKm, lightDir, clampedSamples, 0u, endTap, false, leftNearLayer);

    float nearTau = nearAndTotal.x;
    float farTau;
    if (fullFsc) {
        farTau = fscFarTau;
        if (!leftNearLayer) {
            inRayFarTau = fscFarTau;
            hasInRayFarTau = true;
        }
    } else if (needFullTail) {
        float exactFarTau = max(nearAndTotal.y - nearTau, 0.0f);
        farTau = canUseFsc ? lerp(exactFarTau, fscFarTau, farSample.blend) : exactFarTau;
        if (!leftNearLayer) {
            inRayFarTau = farTau;
            hasInRayFarTau = true;
        }
    } else {
        farTau = canUseFsc ? lerp(inRayFarTau, fscFarTau, farSample.blend) : inRayFarTau;
    }
    float totalTau = nearTau + (leftNearLayer ? 0.0f : farTau);
    return float2(nearTau, totalTau);
}
#endif

#if METALLIC_CLOUD_SHADING_MODE == 2
float cloudFroxelMax3(float3 v)
{
    return max(v.x, max(v.y, v.z));
}

void resolveCloudFroxelCelestialRoles(
    float3 sunBase, float3 sunMid, float3 sunTop,
    float3 moonBase, float3 moonMid, float3 moonTop,
    out bool dominantIsSun, out bool hasDominant)
{
    float sunPeak = max(cloudFroxelMax3(sunBase), max(cloudFroxelMax3(sunMid), cloudFroxelMax3(sunTop)));
    float moonPeak = max(cloudFroxelMax3(moonBase), max(cloudFroxelMax3(moonMid), cloudFroxelMax3(moonTop)));
    float domPeak = max(sunPeak, moonPeak);
    hasDominant = domPeak > 1e-12f;
    dominantIsSun = (sunPeak >= moonPeak) && (sunPeak > 1e-12f);
}

// 4-texel horizon-rim anti-bleed UV snap executed ONCE per ray outside the raymarch loop:
// prevents hardware 3D trilinear filtering from blending valid sky froxels with empty ground columns.
float2 snapCloudFroxelScreenUV(Texture2D<float2> rangeTex, uint2 gridDimsXY, float2 screenUV)
{
    float2 gridF = float2(gridDimsXY);
    float2 halfTexel = 0.5f / gridF;
    float2 clampedUV = clamp(screenUV, halfTexel, 1.0f - halfTexel);
    float2 texPos = clampedUV * gridF - 0.5f;
    int2 maxCol = int2(gridDimsXY) - 1;
    int2 c00 = clamp(int2(floor(texPos)), int2(0), maxCol);
    int2 c10 = min(c00 + int2(1, 0), maxCol);
    int2 c01 = min(c00 + int2(0, 1), maxCol);
    int2 c11 = min(c00 + int2(1, 1), maxCol);

    float2 r00 = rangeTex.Load(int3(c00, 0));
    float2 r10 = rangeTex.Load(int3(c10, 0));
    float2 r01 = rangeTex.Load(int3(c01, 0));
    float2 r11 = rangeTex.Load(int3(c11, 0));
    bool v00 = r00.y > r00.x;
    bool v10 = r10.y > r10.x;
    bool v01 = r01.y > r01.x;
    bool v11 = r11.y > r11.x;

    if ((v00 && v10 && v01 && v11) || (!v00 && !v10 && !v01 && !v11)) {
        return clampedUV;
    }

    float2 f = saturate(texPos - float2(c00));
    if (v00 && v10 && !v01 && !v11) {
        return (float2(texPos.x, float(c00.y)) + 0.5f) / gridF;
    }
    if (v01 && v11 && !v00 && !v10) {
        return (float2(texPos.x, float(c01.y)) + 0.5f) / gridF;
    }
    if (v00 && v01 && !v10 && !v11) {
        return (float2(float(c00.x), texPos.y) + 0.5f) / gridF;
    }
    if (v10 && v11 && !v00 && !v01) {
        return (float2(float(c10.x), texPos.y) + 0.5f) / gridF;
    }

    uint validCount = uint(v00) + uint(v10) + uint(v01) + uint(v11);
    if (validCount == 3u) {
        if (!v11) {
            float2 snapped = (f.x >= f.y) ? float2(texPos.x, float(c00.y)) : float2(float(c00.x), texPos.y);
            return (snapped + 0.5f) / gridF;
        }
        if (!v01) {
            float2 snapped = ((1.0f - f.x) >= f.y) ? float2(texPos.x, float(c00.y)) : float2(float(c10.x), texPos.y);
            return (snapped + 0.5f) / gridF;
        }
        if (!v10) {
            float2 snapped = (f.x >= (1.0f - f.y)) ? float2(texPos.x, float(c01.y)) : float2(float(c00.x), texPos.y);
            return (snapped + 0.5f) / gridF;
        }
        float2 snapped = ((1.0f - f.x) >= (1.0f - f.y)) ? float2(texPos.x, float(c01.y)) : float2(float(c10.x), texPos.y);
        return (snapped + 0.5f) / gridF;
    }

    float w00 = v00 ? (1.0f - f.x) * (1.0f - f.y) : -1.0f;
    float w10 = v10 ? f.x * (1.0f - f.y) : -1.0f;
    float w01 = v01 ? (1.0f - f.x) * f.y : -1.0f;
    float w11 = v11 ? f.x * f.y : -1.0f;
    int2 best = c00;
    float bestW = w00;
    if (w10 > bestW) { bestW = w10; best = c10; }
    if (w01 > bestW) { bestW = w01; best = c01; }
    if (w11 > bestW) { best = c11; }
    return (float2(best) + 0.5f) / gridF;
}
#endif

CloudViewIntegral traceViewCloud<
    let traceNearSegment : bool,
    let traceFarSegment : bool,
    let integratePixelArea : bool,
    let allowVoxelCloud : bool>(
    VolumetricCloudViewParams p, GPUAtmosphereParameters a, ScreenTraceProjection camera, float3 originKm,
    float3 direction, float maximumDistanceKm, float stepNoise, DirectionalAtmosphereShadow shadow,
    float closestDepthMeters, float2 froxelScreenUV, out CloudViewIntegral closest, out float noCloudDepthKm)
{
    CloudViewIntegral result = CloudViewIntegral::empty();
    closest = result;
    noCloudDepthKm = maximumDistanceKm;
    float groundKm = groundDistance(a, originKm, direction);
    if (groundKm >= 0.0f) { maximumDistanceKm = min(maximumDistanceKm, groundKm); }
    // March the first cloud interval in UE's default distance-from-entry mode.
#if METALLIC_CLOUD_SHADING_MODE == 2
    // Preserve the unclamped spherical shell interval (matching Stage F0a froxelRange) before
    // opaque-depth or split near/far clamping so Z slices stay world-aligned in front of terrain.
    float skyMaxDistanceKm = (groundKm >= 0.0f) ? groundKm : 1e9f;
    float2 shellRange = Clouds::intervals(a, originKm, direction, skyMaxDistanceKm).xy;
    if (shellRange.x < 0.0f || shellRange.y <= shellRange.x || shellRange.x > 350.0f) { return result; }
    float shellTMinKm = shellRange.x;
    float shellTMaxKm = shellTMinKm + min(50.0f, shellRange.y - shellTMinKm);
    float2 range = float2(shellRange.x, min(shellRange.y, maximumDistanceKm));
    if (range.y <= range.x) { return result; }
#else
    float2 range = Clouds::intervals(a, originKm, direction, maximumDistanceKm).xy;
    if (range.x < 0.0f || range.y <= range.x || range.x > 350.0f) { return result; }
#endif

    float tMin = range.x * 1000.0f;
    float tMax = tMin + min(50000.0f, (range.y - range.x) * 1000.0f);
#if METALLIC_CLOUD_SHADING_MODE != 2
    float neuralChordKm = clamp((tMax - tMin) * 0.001f, 0.0f, 50.0f);
#endif
    if (traceNearSegment) { tMax = min(tMax, kCloudSplitDistanceMeters); }
    if (traceFarSegment) { tMin = max(tMin, kCloudSplitDistanceMeters); }
    noCloudDepthKm = tMax * 0.001f;
    if ((traceNearSegment || traceFarSegment) && tMax <= tMin) { return result; }
    bool voxelCloud = allowVoxelCloud && !traceNearSegment && !traceFarSegment && voxelCloudEnabled(a);
    float lengthMeters = tMax - tMin;
    uint stepCount = voxelCloud ? uint(ceil(lengthMeters / kVoxelCloudViewStepMeters)) :
        uint(max(2.0f, float(p.viewRaySampleMaxCount) * saturate(lengthMeters * p.invDistanceToSampleCountMax)));
    if (traceNearSegment) {
        // Bound the per-pixel work to eight samples across the 500 m near segment.
        const float nearSamplesPerMeter = 8.0f / kCloudSplitDistanceMeters;
        stepCount = min(p.viewRaySampleMaxCount, uint(clamp(ceil(lengthMeters * nearSamplesPerMeter), 2.0f, 8.0f)));
    }
    uint fullStepCount = voxelCloud ? uint(lengthMeters / kVoxelCloudViewStepMeters) : 0u;
    float stepMeters = voxelCloud ? kVoxelCloudViewStepMeters : lengthMeters / float(stepCount);
    float t = tMin + stepNoise * stepMeters;
    // One final output pixel in cloud texture coordinates at unit view-plane depth.
    // Orthographic half extents are metres. Perspective half extents are slopes.
    float texelsPerDepth = 0.0f;
    float3 diagonalA = 0.0f, diagonalB = 0.0f;
    if (integratePixelArea && !(allowVoxelCloud && voxelCloudEnabled(a)) && a.cloudDetailSampling.x == 0.0f) {
        float2 pixelSize = 2.0f * camera.halfExtent / p.camera.viewport.yz;
        float3 periodKm = float3(a.cloudAdvection.yy, a.cloudShapeTransform.z);
        float3 pixelX = camera.right.xzy * pixelSize.x / periodKm;
        float3 pixelY = camera.up.xzy * pixelSize.y / periodKm;
        float3 frequency = simpleCloudFinestFrequency(a.cloudDetailSampling.yz);
        texelsPerDepth = kCloudNoiseTextureSize * max(length(pixelX * frequency), length(pixelY * frequency));
        diagonalA = pixelX + pixelY;
        diagonalB = pixelX - pixelY;
    }
    float cosView = dot(direction, camera.forward);
    float3 localEntryKm = 0.0f;
    bool accelerated = false;
    uint3 gridSize = 0u;
    float3 cellSizeKm = 0.0f;
    float3 inverseDirection = 0.0f;
    float3 forwardFace = 0.0f;
    float minCellSizeKm = 0.0f;
    uint cellEndStep = 0u;
    uint cellMergeLimit = 1u;
    if (allowVoxelCloud) {
        localEntryKm = voxelCloud ? voxelCloudLocalPositionKm(a, originKm) + direction * (tMin * 0.001f) : 0.0f;
        accelerated = voxelCloud && p.voxelTraceMode != kVoxelCloudTraceFixed;
        if (accelerated) {
            let gridHandle = ResourceHandle<Texture3D<float2>>(a.voxelCloudResources.z);
            resolveUniform(gridHandle).GetDimensions(gridSize.x, gridSize.y, gridSize.z);
            cellSizeKm = (a.voxelCloudMaxKm.xyz - a.voxelCloudMinKm.xyz) / float3(gridSize);
            inverseDirection = 1.0f / select(direction == 0.0f, float3(1.0f), direction);
            forwardFace = select(direction > 0.0f, float3(1.0f), float3(0.0f));
            minCellSizeKm = min(cellSizeKm.x, min(cellSizeKm.y, cellSizeKm.z));
        }
    }

#if METALLIC_CLOUD_SHADING_MODE == 0
    bool neuralShading = false;
#elif METALLIC_CLOUD_SHADING_MODE == 1 || METALLIC_CLOUD_SHADING_MODE == 2
    bool neuralShading = true;
#else
    bool neuralShading = p.shadingMode == kCloudShadingNeural;
#endif
    float stopTransmittance = cloudStopTracingTransmittance(p);

#if METALLIC_CLOUD_SHADING_MODE != 1 && METALLIC_CLOUD_SHADING_MODE != 2
    float3 sunIlluminance = 0.0f;
    float3 moonIlluminance = 0.0f;
    float3 sunPhase = 0.0f;
    float3 moonPhase = 0.0f;
    float3 distantSky = 0.0f;
    if (!neuralShading) {
        sunIlluminance = cloudAtmosphereLightIlluminanceOnGround(a, 0u);
        moonIlluminance = cloudAtmosphereLightIlluminanceOnGround(a, 1u);
        sunPhase = cloudPhaseOrders(dot(a.sunDirectionRadius.xyz, direction), a.cloudOptics.z);
        moonPhase = cloudPhaseOrders(dot(a.moonDirectionRadius.xyz, direction), a.cloudOptics.z);
        distantSky = cloudDistantSkyLuminance(a) * kCloudMaterialAmbientOcclusion;
    }
#endif

#if METALLIC_CLOUD_SHADING_MODE != 0 && METALLIC_CLOUD_SHADING_MODE != 2
    float3 neuralSunBase = 0.0f, neuralSunMid = 0.0f, neuralSunTop = 0.0f;
    float3 neuralMoonBase = 0.0f, neuralMoonMid = 0.0f, neuralMoonTop = 0.0f;
    CloudNeuralEnvRadiance neuralEnv = {};
    bool neuralSunActive = false;
    bool neuralMoonActive = false;
    float neuralCloudThicknessMeters = 1.0f;
    CloudNeuralOptics neuralOptics = makeCloudNeuralOptics(
        p.neuralPhaseWeightsAlbedo, p.neuralPhaseGAndCap, p.neuralShadingScales);
    bool useMsStride2 = (p.neuralEvalFlags & kCloudNeuralFlagMultiScatterStride2) != 0u;
    bool useFarShadowStride4 = (p.neuralEvalFlags & kCloudNeuralFlagFarShadowStride4) != 0u;
    uint neuralHitCount = 0u;
    bool hasCachedMs = false;
    bool hasCachedMsSecondary = false;
    bool cachedMsPrimaryWasSun = false;
    bool cachedMsPrimaryHadCelestial = false;
    CloudNeuralMlpOutput cachedMsPrimary = {};
    CloudNeuralMlpOutput cachedMsSecondary = {};
    bool hasCachedFarTau0 = false;
    bool hasCachedFarTau1 = false;
    float cachedFarTau0 = 0.0f;
    float cachedFarTau1 = 0.0f;
    if (neuralShading) {
        let envLut = resolveUniform(p.neuralEnvLutTexture);
        neuralSunBase = envLut.Load(int3(0, 0, 0)).rgb;
        neuralSunMid = envLut.Load(int3(1, 0, 0)).rgb;
        neuralSunTop = envLut.Load(int3(2, 0, 0)).rgb;
        neuralMoonBase = envLut.Load(int3(3, 0, 0)).rgb;
        neuralMoonMid = envLut.Load(int3(4, 0, 0)).rgb;
        neuralMoonTop = envLut.Load(int3(5, 0, 0)).rgb;
        neuralEnv.zenith = envLut.Load(int3(6, 0, 0)).rgb;
        neuralEnv.horizon = envLut.Load(int3(7, 0, 0)).rgb;
        neuralEnv.ground = envLut.Load(int3(8, 0, 0)).rgb;
        neuralSunActive = any(max(max(neuralSunBase, neuralSunMid), neuralSunTop) > 1e-6f);
        neuralMoonActive = any(max(max(neuralMoonBase, neuralMoonMid), neuralMoonTop) > 1e-6f);
        neuralCloudThicknessMeters = voxelCloud
            ? max((a.voxelCloudMaxKm.y - a.voxelCloudMinKm.y) * 1000.0f, 1.0f)
            : max((a.cloudLayer.y - a.cloudLayer.x) * 1000.0f, 1.0f);
    }
#endif

#if METALLIC_CLOUD_SHADING_MODE == 2
    float2 froxelUV = snapCloudFroxelScreenUV(
        resolveUniform(p.froxelRange), p.froxelGridDims.xy, froxelScreenUV);
    float froxelInvSpanKm = rcp(max(shellTMaxKm - shellTMinKm, 1e-4f));
    static const float kFroxelHalfZ = 0.5f / float(kCloudFroxelDepth);
    let froxelEnvLut = resolveUniform(p.neuralEnvLutTexture);
    float3 froxelSunBase = froxelEnvLut.Load(int3(0, 0, 0)).rgb;
    float3 froxelSunMid = froxelEnvLut.Load(int3(1, 0, 0)).rgb;
    float3 froxelSunTop = froxelEnvLut.Load(int3(2, 0, 0)).rgb;
    float3 froxelMoonBase = froxelEnvLut.Load(int3(3, 0, 0)).rgb;
    float3 froxelMoonMid = froxelEnvLut.Load(int3(4, 0, 0)).rgb;
    float3 froxelMoonTop = froxelEnvLut.Load(int3(5, 0, 0)).rgb;
    bool dominantIsSun, hasDominant;
    resolveCloudFroxelCelestialRoles(
        froxelSunBase, froxelSunMid, froxelSunTop,
        froxelMoonBase, froxelMoonMid, froxelMoonTop,
        dominantIsSun, hasDominant);
    float3 domBase = dominantIsSun ? froxelSunBase : froxelMoonBase;
    float3 domMid = dominantIsSun ? froxelSunMid : froxelMoonMid;
    float3 domTop = dominantIsSun ? froxelSunTop : froxelMoonTop;
    float3 domDir = dominantIsSun ? a.sunDirectionRadius.xyz : a.moonDirectionRadius.xyz;
    float domPhaseAlbedo = hasDominant
        ? (p.neuralPhaseWeightsAlbedo.w * cloudNeuralPhase(
            dot(direction, domDir), p.neuralPhaseWeightsAlbedo.xyz, p.neuralPhaseGAndCap.xyz))
        : 0.0f;
    var domShadow = shadow;
    if (hasDominant) {
        domShadow.selectLight(dominantIsSun ? 0u : 1u, direction, 0.0f);
    }
#else
    var sunShadow = shadow;
    var moonShadow = shadow;
    sunShadow.selectLight(0u, direction, 0.0f);
    moonShadow.selectLight(1u, direction, 0.0f);
#endif
    [loop]
    for (uint step = 0; step < stepCount && result.transmittance >= stopTransmittance;) {
        uint advance = 1u;
        float segmentMeters = stepMeters;
        float sampleMeters = t;
        float sampleFromEntryMeters = 0.0f;
        if (allowVoxelCloud && voxelCloud) {
            float segmentStart = float(step) * stepMeters;
            if (accelerated && step < fullStepCount) {
                if (step >= cellEndStep) {
                    let gridHandle = ResourceHandle<Texture3D<float2>>(a.voxelCloudResources.z);
                    float3 localKm = localEntryKm + direction * (segmentStart * 0.001f);
                    int3 cell = clamp(int3(floor(localKm / cellSizeKm)), int3(0), int3(gridSize) - 1);
                    float2 bodyBounds = resolveUniform(gridHandle).Load(int4(cell, 0));
                    float3 exitPlaneKm = (float3(cell) + forwardFace) * cellSizeKm;
                    float3 exitDistanceKm = select(direction == 0.0f, float3(1e30f), (exitPlaneKm - localKm) * inverseDirection);
                    float cellExitMeters = min(exitDistanceKm.x, min(exitDistanceKm.y, exitDistanceKm.z)) * 1000.0f;
                    uint remainingSteps = fullStepCount - step;
                    uint stepsInCell = voxelCloudWholeSteps(cellExitMeters, remainingSteps);
                    cellEndStep = step + max(1u, stepsInCell);
                    cellMergeLimit = 1u;
                    if (bodyBounds.y == 0.0f) {
                        // This empty cell and the distance to any occupied cell are
                        // independent conservative bounds, so the larger is also safe.
                        float emptyMeters = max(cellExitMeters, bodyBounds.x * minCellSizeKm * 1000.0f);
                        uint skip = voxelCloudWholeSteps(emptyMeters, remainingSteps);
                        if (skip > 0u) {
                            step += skip;
                            continue;
                        }
                    } else if (p.voxelTraceMode == kVoxelCloudTraceAdaptive && stepsInCell > 1u) {
                        cellMergeLimit = voxelCloudCellMergeLimit(a, bodyBounds);
                    }
                }
                advance = min(cellMergeLimit, cellEndStep - step);
            }
            segmentMeters = min(stepMeters * float(advance), lengthMeters - segmentStart);
            sampleFromEntryMeters = segmentStart + 0.5f * segmentMeters;
            sampleMeters = tMin + sampleFromEntryMeters;
        }
        float tKm = sampleMeters * 0.001f;
        float3 positionKm = originKm + direction * tKm;
        float extinction;
        if (allowVoxelCloud && voxelCloud) {
            extinction = voxelCloudExtinctionLocal(a, localEntryKm + direction * (sampleFromEntryMeters * 0.001f),
                min(segmentMeters, stepMeters) * 0.001f);
        } else if (integratePixelArea) {
            float pixelDepth = camera.orthographic ? 0.001f : tKm * cosView;
            float warpTexels = pixelDepth * texelsPerDepth;
            if (warpTexels > 1.0f) {
                // Two-point Gauss quadrature on each pixel axis: +/- 1 / (2 sqrt(3)).
                float radius = 0.288675135f * pixelDepth * smoothstep(1.0f, 2.0f, warpTexels);
                extinction = cloudPixelExtinctionPerMeter(a, positionKm, diagonalA * radius, diagonalB * radius);
            } else {
                extinction = cloudShellExtinctionPerMeter(a, positionKm, stepMeters * 0.001f);
            }
        } else {
            extinction = cloudShellExtinctionPerMeter(a, positionKm, stepMeters * 0.001f);
        }
        if (extinction > 0.0f) {
#if METALLIC_CLOUD_SHADING_MODE == 2
            float zNorm = clamp((tKm - shellTMinKm) * froxelInvSpanKm, kFroxelHalfZ, 1.0f - kFroxelHalfZ);
            float4 frox = resolveUniform(p.froxelHistory).SampleLevel(
                resolveUniform(p.froxelSampler), float3(froxelUV, zNorm), 0.0f);
            float3 sourceRadiance = frox.rgb * p.froxelInvRadianceScale;
            if (hasDominant) {
                float h = saturate(cloudNormalizedHeight(a, positionKm));
                float3 domIllum = interpolateCloudNeuralIlluminance(domBase, domMid, domTop, h);
                float domVsm = domShadow.visibility(tKm);
                sourceRadiance += (domVsm * frox.a * domPhaseAlbedo) * domIllum;
            }
            float stepTransmittance = cloudNeuralTransmittance(extinction * segmentMeters);
            float stepWeight = result.transmittance * (1.0f - stepTransmittance);
            result.luminance += stepWeight * sourceRadiance;
            result.depthWeightedSum += sampleMeters * stepWeight;
            result.depthWeightsSum += stepWeight;
            result.transmittance *= stepTransmittance;
#endif
#if METALLIC_CLOUD_SHADING_MODE != 1 && METALLIC_CLOUD_SHADING_MODE != 2
            if (!neuralShading) {
                float3 sunT = 0.0f;
                float3 moonT = 0.0f;
                [loop]
                for (uint lightIndex = 0u; lightIndex < 2u; ++lightIndex) {
                    float3 lightDir = lightIndex == 0u ? a.sunDirectionRadius.xyz : a.moonDirectionRadius.xyz;
                    float3 illum = lightIndex == 0u ? sunIlluminance : moonIlluminance;
                    DirectionalAtmosphereShadow lightShadow = lightIndex == 0u ? sunShadow : moonShadow;
                    float3 directT = cloudDirectTransmittance<allowVoxelCloud>(
                        p, a, positionKm, lightDir, lightIndex, illum, lightShadow, tKm);
                    if (lightIndex == 0u) { sunT = directT; } else { moonT = directT; }
                }
                float3 scatteringOrders = cloudScatteringOrders(a.cloudOptics.y, extinction);
                float3 extinctionOrders = cloudExtinctionOrders(extinction);
                float depthWeightScale = (allowVoxelCloud && voxelCloud) ? segmentMeters * (1.0f / kVoxelCloudViewStepMeters) : 1.0f;
                [unroll]
                for (int ms = 2; ms >= 0; --ms) {
                    float3 incident = sunT[ms] * sunIlluminance * sunPhase[ms];
                    incident += moonT[ms] * moonIlluminance * moonPhase[ms];
                    if (ms == 0) { incident += distantSky; }
                    result.integrateOrder(sampleMeters, segmentMeters, extinctionOrders[ms], incident * scatteringOrders[ms],
                        uint(ms), depthWeightScale);
                }
            }
#endif
#if METALLIC_CLOUD_SHADING_MODE != 0 && METALLIC_CLOUD_SHADING_MODE != 2
            if (neuralShading) {
                float3 upDir = (allowVoxelCloud && voxelCloud) ? float3(0.0f, 1.0f, 0.0f) : normalize(positionKm);
                float h = (allowVoxelCloud && voxelCloud)
                    ? saturate((localEntryKm.y + direction.y * (sampleFromEntryMeters * 0.001f)) /
                        max(a.voxelCloudMaxKm.y - a.voxelCloudMinKm.y, 0.001f))
                    : saturate(cloudNormalizedHeight(a, positionKm));
                float3 sampleSunIllum = neuralSunActive
                    ? interpolateCloudNeuralIlluminance(neuralSunBase, neuralSunMid, neuralSunTop, h) : 0.0f;
                float3 sampleMoonIllum = neuralMoonActive
                    ? interpolateCloudNeuralIlluminance(neuralMoonBase, neuralMoonMid, neuralMoonTop, h) : 0.0f;
                float sunVis = any(sampleSunIllum > 1e-6f) ? sunShadow.visibility(tKm) : 0.0f;
                float moonVis = any(sampleMoonIllum > 1e-6f) ? moonShadow.visibility(tKm) : 0.0f;
                bool sunContrib = sunVis > 0.0f && any(sampleSunIllum > 1e-6f);
                bool moonContrib = moonVis > 0.0f && any(sampleMoonIllum > 1e-6f);
                bool hasCelestial = sunContrib || moonContrib;
                bool evaluateSecondary = sunContrib && moonContrib;

                // Always compute exact primary step transmittance and weight on every occupied step.
                float stepTransmittance = cloudNeuralTransmittance(extinction * segmentMeters);
                float stepOpacity = 1.0f - stepTransmittance;
                float stepWeight = result.transmittance * stepOpacity;

                CloudFarShadowSample farSample = {};
                bool outsideFadeSphere = false;
                if (!voxelCloud && p.farShadowCache.index != 0xffffffffu) {
                    farSample = sampleCloudFarShadowAndVerticalOpticalDepths(p, a, positionKm);
                    outsideFadeSphere = dot(farSample.relativeKm, farSample.relativeKm) >=
                        kCloudCameraFadeKm * kCloudCameraFadeKm;
                }

                bool primaryChanged = !hasCachedMs ||
                    (cachedMsPrimaryWasSun != sunContrib) ||
                    (cachedMsPrimaryHadCelestial != hasCelestial) ||
                    (evaluateSecondary && !hasCachedMsSecondary);
                bool refreshMs = !useMsStride2 || primaryChanged ||
                    (((neuralHitCount & 1u) == 0u) && (stepWeight >= kCloudNeuralSkipTinyMsWeight));

                // Skip uncached 4-tap vertical optical depths when reusing cached multi-scattering.
                float2 verticalTau = 0.0f;
                if (refreshMs) {
                    if (farSample.blend >= 0.999f && outsideFadeSphere) {
                        verticalTau = float2(farSample.tauUp, farSample.tauDown);
                    } else {
                        float2 exactVerticalTau = cloudVerticalOpticalDepths<allowVoxelCloud>(a, positionKm, upDir);
                        verticalTau = (farSample.blend > 0.0f && outsideFadeSphere)
                            ? lerp(exactVerticalTau, float2(farSample.tauUp, farSample.tauDown), farSample.blend)
                            : exactVerticalTau;
                    }
                }
                let weightBuffer = resolveUniform(p.neuralWeightBuffer);

                // Keep a single call site for BOTH cloudViewShadowOpticalDepths and evaluateCloudNeuralMlp
                // to minimize register pressure and SPIR-V code size across CoopVec and Portable backends.
                uint lightPassCount = evaluateSecondary ? 2u : 1u;
                float3 sourceRadiance = 0.0f;
                [loop]
                for (uint lightPass = 0u; lightPass < lightPassCount; ++lightPass) {
                    bool isSunPass = (lightPass == 0u) ? sunContrib : false;
                    bool isMoonPass = (lightPass == 0u) ? (!sunContrib && moonContrib) : true;
                    bool hasLight = isSunPass || isMoonPass;
                    uint lightIndex = isSunPass ? 0u : 1u;
                    float3 passIllum = isSunPass ? sampleSunIllum : (isMoonPass ? sampleMoonIllum : float3(0.0f));
                    float passVis = isSunPass ? sunVis : (isMoonPass ? moonVis : 0.0f);
                    float3 passDir = isMoonPass ? a.moonDirectionRadius.xyz : a.sunDirectionRadius.xyz;

                    float2 passTau = float2(0.0f, verticalTau.x);
                    if (hasLight) {
                        bool hasCachedFar = (lightIndex == 0u) ? hasCachedFarTau0 : hasCachedFarTau1;
                        float cachedFar = (lightIndex == 0u) ? cachedFarTau0 : cachedFarTau1;
                        bool refreshFar = !useFarShadowStride4 || !hasCachedFar || ((neuralHitCount & 3u) == 0u);
                        passTau = cloudViewShadowOpticalDepths<allowVoxelCloud>(
                            p, a, positionKm, passDir, lightIndex, farSample, voxelCloud,
                            refreshFar, cachedFar, hasCachedFar);
                        if (lightIndex == 0u) {
                            cachedFarTau0 = cachedFar;
                            hasCachedFarTau0 = hasCachedFar;
                        } else {
                            cachedFarTau1 = cachedFar;
                            hasCachedFarTau1 = hasCachedFar;
                        }
                    }

                    CloudNeuralMlpOutput mlpOut;
                    float vSun;
                    float vNear;
                    float mu;
                    if (refreshMs) {
                        float features[16];
                        float unusedStepT;
                        buildCloudNeuralFeatures(h, passTau.y, passTau.x, verticalTau.x, verticalTau.y,
                            neuralChordKm, neuralCloudThicknessMeters, extinction, segmentMeters,
                            direction, passDir, upDir, features, vSun, vNear, unusedStepT);
                        mu = features[10];
                        mlpOut = evaluateCloudNeuralMlp(features, weightBuffer,
                            p.neuralWeightOffsets0, p.neuralWeightOffsets1,
                            p.neuralBiasOffsets0, p.neuralBiasOffsets1,
                            neuralOptics);
                        if (lightPass == 0u) {
                            cachedMsPrimary = mlpOut;
                            hasCachedMs = true;
                            cachedMsPrimaryWasSun = sunContrib;
                            cachedMsPrimaryHadCelestial = hasCelestial;
                        } else {
                            cachedMsSecondary = mlpOut;
                            hasCachedMsSecondary = true;
                        }
                    } else {
                        vSun = cloudNeuralTransmittance(passTau.y);
                        vNear = cloudNeuralTransmittance(passTau.x);
                        mu = clamp(dot(direction, passDir), -1.0f, 1.0f);
                        mlpOut = (lightPass == 0u) ? cachedMsPrimary : cachedMsSecondary;
                    }

                    // Analytic single-scattering uses exact current-step vSun, albedo, phase, and illuminance;
                    // multi-scattering uses current-step vNear interpolation over cached/fresh dual-head outputs.
                    sourceRadiance += evaluateNeuralCloudCelestialInScatteringFromTransmittance(
                        passIllum, passVis, vSun, vNear, mu,
                        mlpOut.phiDirectMs, mlpOut.phiIndirectMs, neuralOptics);
                    if (lightPass == 0u) {
                        sourceRadiance += evaluateNeuralCloudEnvInScattering(
                            neuralEnv, mlpOut.psiZenith, mlpOut.psiHorizon, mlpOut.psiGround, neuralOptics);
                    }
                }

                result.luminance += stepWeight * sourceRadiance;
                result.depthWeightedSum += sampleMeters * stepWeight;
                result.depthWeightsSum += stepWeight;
                result.transmittance *= stepTransmittance;
                ++neuralHitCount;
            }
#endif
            // The near integral is the prefix of the same march, including its sample jitter.
            if (sampleMeters <= closestDepthMeters) {
                float previousT = closest.transmittance;
                closest = result;
                if (sampleMeters == closestDepthMeters) { closest.transmittance = previousT; }
            }
        }
        step += advance;
        t += stepMeters;
    }
    return result;
}

AtmosphereSegment cloudAerialPerspective(VolumetricCloudViewParams p, GPUAtmosphereParameters a,
    float3 originMeters, float3 originKm, float3 direction, float distanceMeters, DirectionalAtmosphereShadow shadow)
{
    float distanceKm = distanceMeters * 0.001f;
    if (distanceKm <= a.settings.z) {
        AtmosphereSegment result;
        result.radiance = 0.0f;
        result.transmittance = 1.0f;
        return result;
    }
    if (p.aerialPerspective.index != 0xffffffffu && all(originMeters == a.observerWorldTop.xyz) &&
        distanceKm <= a.settings.x) {
        BufferSpan<float4> aerial = {p.aerialPerspective, 0u, 32u * 32u * 32u * 2u};
        return aerialPerspective(a, aerial, originMeters + direction * distanceMeters);
    }
    return integrateAerialPerspective(a, resolveUniform(p.transmittanceLut), resolveUniform(p.multiScatteringLut),
        originKm, direction, distanceKm - a.settings.z, shadow, false);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void volumetricCloudViewMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<VolumetricCloudViewParams>();
    uint2 size = uint2(p.camera.viewport.yz);
    if (any(id.xy >= size)) { return; }
    uint2 pixel = id.xy;
    float4 background = resolveUniform(p.sceneColor).Load(int3(pixel, 0));
    float deviceDepth = resolveUniform(p.depth).Load(int3(pixel, 0));
    float3 radiance = 0.0f;
    float transmittance = 1.0f;
    float cloudDepthMeters = 0.0f;
    if (deviceDepth > 0.0f || p.skyVisible != 0u) {
        GPUAtmosphereParameters a = resolveUniform(p.atmosphereParameters)[0];
        ScreenTraceProjection camera = makeScreenTraceProjection(p.camera, p.jitter);
        float2 screenUV = (float2(pixel) + 0.5f + p.jitter) / float2(size);
        float2 screen = screenTraceScreenPosition(screenUV);
        float2 offset = screen * camera.halfExtent;
        float3 rayOffset = camera.right * offset.x + camera.up * offset.y;
        float3 direction = camera.orthographic ? camera.forward : normalize(camera.forward + rayOffset);
        float3 originMeters = camera.orthographic ? camera.eye + rayOffset : camera.eye;
        float3 originKm = worldToAtmosphereKm(a, originMeters);
        float distanceKm = deviceDepth > 0.0f ?
            screenTraceConvertFromDeviceZ(camera, deviceDepth) * 0.001f / dot(direction, camera.forward) : 1e9f;
        let shadow = DirectionalAtmosphereShadow::forRay(p.worldShadowFaces.index, p.shadowMask, originMeters);
        // Freeze UE's blue-noise phase in this full-resolution view without history.
        float stepNoise = lumenProbeBlueNoiseScalar(resolveUniform(p.blueNoise), pixel, 0u);
        CloudViewIntegral closest;
        float noCloudDepthKm;
#if METALLIC_CLOUD_SHELL_ONLY || METALLIC_CLOUD_SHADING_MODE == 2
        static const bool kAllowFullResVoxelCloud = false;
#else
        static const bool kAllowFullResVoxelCloud = true;
#endif
        CloudViewIntegral cloud = traceViewCloud<false, false, true, kAllowFullResVoxelCloud>(
            p, a, camera, originKm, direction, distanceKm, stepNoise, shadow, -1.0f, screenUV, closest, noCloudDepthKm);
        if (cloud.depthWeightsSum > 0.0f) {
            cloudDepthMeters = cloud.representativeDepthMeters();
            AtmosphereSegment aerial = cloudAerialPerspective(p, a, originMeters, originKm, direction, cloudDepthMeters, shadow);
            // UE VolumetricCloud.usf applies AP over cloud coverage at the representative depth.
            radiance = aerial.radiance * (1.0f - cloud.transmittance) +
                aerial.transmittance * spectralToWorking(cloud.luminance);
            float stopTransmittance = cloudStopTracingTransmittance(p);
            transmittance = cloud.transmittance < stopTransmittance ? 0.0f : cloud.transmittance;
        }
    }
    float3 cloudRadiance = p.preExposedHdr != 0u ? (radiance * p.hdrPreExposure) : radiance;
    float3 composed = cloudRadiance + transmittance * background.rgb;
    if (p.preExposedHdr != 0u) {
        cloudRadiance = min(max(cloudRadiance, 0.0f), 65000.0f);
        composed = min(max(composed, 0.0f), 65000.0f);
    }
    resolveUniform(p.scattering)[pixel] = float4(cloudRadiance, 1.0f - transmittance);
    resolveUniform(p.transmittance)[pixel] = transmittance;
    resolveUniform(p.cloudDepth)[pixel] = cloudDepthMeters;
    resolveUniform(p.color)[pixel] = float4(composed, background.a);
}
