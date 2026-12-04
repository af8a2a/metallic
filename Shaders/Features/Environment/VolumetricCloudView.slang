module VolumetricCloudView;

import ShaderCore;
import ParameterRoot;
import Atmosphere;
import AtmosphereVirtualShadowMap;
import Clouds;
import SimpleVolumetricCloud;
import CloudLightEnvironment;
import VolumetricCloudLighting;
import VolumetricCloudViewTrace;
import LumenProbeMath;
import LumenScreenTrace;
using Metallic;
using Metallic.Atmosphere;
using Metallic.Clouds;
using Metallic.Lumen;

#include "../../../Source/Runtime/Render/Environment/VolumetricCloudViewParameters.h"
__include "VolumetricCloudViewFarShadow.slang";
__include "VolumetricCloudViewTemporal.slang";

// Reference: UE 5.7.4 NvRTX VolumetricCloud.usf, DistanceFromCloudLayerEntryPoint.
static const float kStopTracingTransmittance = 0.005f;
static const float kVoxelCloudViewStepMeters = 16.0f;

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

float3 cloudDirectTransmittance(VolumetricCloudViewParams p, GPUAtmosphereParameters a, float3 positionKm,
    float3 lightDir, uint lightIndex, float3 illuminance, DirectionalAtmosphereShadow shadow, float tKm)
{
    if (all(illuminance <= 0.0f)) { return 0.0f; }
    float opaqueShadow = shadow.visibility(tKm);
    if (opaqueShadow == 0.0f) { return 0.0f; }
    return opaqueShadow * cloudViewShadowTransmittance(p, a, positionKm, lightDir, lightIndex);
}

CloudViewIntegral traceViewCloud<let traceNearSegment : bool, let traceFarSegment : bool, let integratePixelArea : bool>(
    VolumetricCloudViewParams p, GPUAtmosphereParameters a, ScreenTraceProjection camera, float3 originKm,
    float3 direction, float maximumDistanceKm, float stepNoise, DirectionalAtmosphereShadow shadow,
    float closestDepthMeters, out CloudViewIntegral closest, out float noCloudDepthKm)
{
    CloudViewIntegral result = CloudViewIntegral::empty();
    closest = result;
    noCloudDepthKm = maximumDistanceKm;
    float groundKm = groundDistance(a, originKm, direction);
    if (groundKm >= 0.0f) { maximumDistanceKm = min(maximumDistanceKm, groundKm); }
    // March the first cloud interval in UE's default distance-from-entry mode.
    float2 range = Clouds::intervals(a, originKm, direction, maximumDistanceKm).xy;
    if (range.x < 0.0f || range.y <= range.x || range.x > 350.0f) { return result; }

    float tMin = range.x * 1000.0f;
    float tMax = tMin + min(50000.0f, (range.y - range.x) * 1000.0f);
    if (traceNearSegment) { tMax = min(tMax, kCloudSplitDistanceMeters); }
    if (traceFarSegment) { tMin = max(tMin, kCloudSplitDistanceMeters); }
    noCloudDepthKm = tMax * 0.001f;
    if ((traceNearSegment || traceFarSegment) && tMax <= tMin) { return result; }
    bool voxelCloud = !traceNearSegment && !traceFarSegment && voxelCloudEnabled(a);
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
    if (integratePixelArea && !voxelCloudEnabled(a) && a.cloudDetailSampling.x == 0.0f) {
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
    float3 localEntryKm = voxelCloud ? voxelCloudLocalPositionKm(a, originKm) + direction * (tMin * 0.001f) : 0.0f;
    bool accelerated = voxelCloud && p.voxelTraceMode != kVoxelCloudTraceFixed;
    let gridHandle = ResourceHandle<Texture3D<float2>>(a.voxelCloudResources.z);
    uint3 gridSize = 0u;
    float3 cellSizeKm = 0.0f;
    float3 inverseDirection = 0.0f;
    float3 forwardFace = 0.0f;
    float minCellSizeKm = 0.0f;
    if (accelerated) {
        resolveUniform(gridHandle).GetDimensions(gridSize.x, gridSize.y, gridSize.z);
        cellSizeKm = (a.voxelCloudMaxKm.xyz - a.voxelCloudMinKm.xyz) / float3(gridSize);
        inverseDirection = 1.0f / select(direction == 0.0f, float3(1.0f), direction);
        forwardFace = select(direction > 0.0f, float3(1.0f), float3(0.0f));
        minCellSizeKm = min(cellSizeKm.x, min(cellSizeKm.y, cellSizeKm.z));
    }
    uint cellEndStep = 0u;
    uint cellMergeLimit = 1u;
    float3 sunIlluminance = cloudAtmosphereLightIlluminanceOnGround(a, 0u);
    float3 moonIlluminance = cloudAtmosphereLightIlluminanceOnGround(a, 1u);
    float3 sunPhase = cloudPhaseOrders(dot(a.sunDirectionRadius.xyz, direction), a.cloudOptics.z);
    float3 moonPhase = cloudPhaseOrders(dot(a.moonDirectionRadius.xyz, direction), a.cloudOptics.z);
    float3 distantSky = cloudDistantSkyLuminance(a) * kCloudMaterialAmbientOcclusion;
    var sunShadow = shadow;
    var moonShadow = shadow;
    sunShadow.selectLight(0u, direction, 0.0f);
    moonShadow.selectLight(1u, direction, 0.0f);
    [loop]
    for (uint step = 0; step < stepCount;) {
        uint advance = 1u;
        float segmentMeters = stepMeters;
        float sampleMeters = t;
        float sampleFromEntryMeters = 0.0f;
        if (voxelCloud) {
            float segmentStart = float(step) * stepMeters;
            if (accelerated && step < fullStepCount) {
                if (step >= cellEndStep) {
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
        float pixelDepth = camera.orthographic ? 0.001f : tKm * cosView;
        float warpTexels = pixelDepth * texelsPerDepth;
        if (voxelCloud) {
            extinction = voxelCloudExtinctionLocal(a, localEntryKm + direction * (sampleFromEntryMeters * 0.001f),
                min(segmentMeters, stepMeters) * 0.001f);
        } else if (integratePixelArea && warpTexels > 1.0f) {
            // Two-point Gauss quadrature on each pixel axis: +/- 1 / (2 sqrt(3)).
            float radius = 0.288675135f * pixelDepth * smoothstep(1.0f, 2.0f, warpTexels);
            extinction = cloudPixelExtinctionPerMeter(a, positionKm, diagonalA * radius, diagonalB * radius);
        } else {
            extinction = density(a, positionKm, stepMeters * 0.001f) * a.cloudOptics.x * 0.001f;
        }
        if (extinction > 0.0f) {
            float3 sunT = cloudDirectTransmittance(p, a, positionKm, a.sunDirectionRadius.xyz, 0u, sunIlluminance, sunShadow, tKm);
            float3 moonT = cloudDirectTransmittance(p, a, positionKm, a.moonDirectionRadius.xyz, 1u, moonIlluminance, moonShadow, tKm);
            float3 scatteringOrders = cloudScatteringOrders(a.cloudOptics.y, extinction);
            float3 extinctionOrders = cloudExtinctionOrders(extinction);
            float depthWeightScale = voxelCloud ? segmentMeters * (1.0f / kVoxelCloudViewStepMeters) : 1.0f;
            [unroll]
            for (int ms = 2; ms >= 0; --ms) {
                float3 incident = sunT[ms] * sunIlluminance * sunPhase[ms];
                incident += moonT[ms] * moonIlluminance * moonPhase[ms];
                if (ms == 0) { incident += distantSky; }
                result.integrateOrder(sampleMeters, segmentMeters, extinctionOrders[ms], incident * scatteringOrders[ms],
                    uint(ms), depthWeightScale);
            }
            // The near integral is the prefix of the same march, including its sample jitter.
            if (sampleMeters <= closestDepthMeters) {
                float previousT = closest.transmittance;
                closest = result;
                if (sampleMeters == closestDepthMeters) { closest.transmittance = previousT; }
            }
            if (result.transmittance < kStopTracingTransmittance) { break; }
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
void clearCloudViewMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<VolumetricCloudViewParams>();
    if (any(id.xy >= uint2(p.camera.viewport.yz))) { return; }
    resolveUniform(p.scattering)[id.xy] = 0.0f;
    resolveUniform(p.transmittance)[id.xy] = 1.0f;
    resolveUniform(p.cloudDepth)[id.xy] = 0.0f;
    resolveUniform(p.color)[id.xy] = resolveUniform(p.sceneColor).Load(int3(id.xy, 0));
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
        float2 screen = screenTraceScreenPosition((float2(pixel) + 0.5f + p.jitter) / float2(size));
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
        CloudViewIntegral cloud = traceViewCloud<false, false, true>(p, a, camera, originKm, direction, distanceKm, stepNoise, shadow,
            -1.0f, closest, noCloudDepthKm);
        if (cloud.depthWeightsSum > 0.0f) {
            cloudDepthMeters = cloud.representativeDepthMeters();
            AtmosphereSegment aerial = cloudAerialPerspective(p, a, originMeters, originKm, direction, cloudDepthMeters, shadow);
            // UE VolumetricCloud.usf applies AP over cloud coverage at the representative depth.
            radiance = aerial.radiance * (1.0f - cloud.transmittance) +
                aerial.transmittance * spectralToWorking(cloud.luminance);
            transmittance = cloud.transmittance < kStopTracingTransmittance ? 0.0f : cloud.transmittance;
        }
    }
    resolveUniform(p.scattering)[pixel] = float4(radiance, 1.0f - transmittance);
    resolveUniform(p.transmittance)[pixel] = transmittance;
    resolveUniform(p.cloudDepth)[pixel] = cloudDepthMeters;
    resolveUniform(p.color)[pixel] = float4(radiance + transmittance * background.rgb, background.a);
}
