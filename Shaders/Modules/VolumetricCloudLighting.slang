#language slang 2026
module VolumetricCloudLighting;

import AtmosphereTypes;
import Clouds;
import SimpleVolumetricCloud;

namespace Metallic.Clouds
{
// UE 5.7.4 m_SimpleVolumetricCloud_Inst, default non-storm material.
// Each lane of an order vector is a scattering octave of the grey medium.
public static const uint kCloudShadowSampleCount = 10u;
public static const float kCloudMaterialAmbientOcclusion = 0.5f;
static const float kCloudPi = 3.14159265358979323846f;

float henyeyGreensteinPhase(float g, float cosTheta)
{
    float numer = 1.0f - g * g;
    float denom = 1.0f + g * g + 2.0f * g * cosTheta;
    return numer / (4.0f * kCloudPi * denom * sqrt(denom));
}

public float3 cloudPhaseOrders(float phaseCosTheta, float phaseG)
{
    // VolumetricCloud.usf SamplePhaseFunction uses the inward view-ray convention.
    float phaseA = henyeyGreensteinPhase(clamp(phaseG, -0.999f, 0.999f), -phaseCosTheta);
    float phaseB = henyeyGreensteinPhase(0.166667f, -phaseCosTheta);
    float phase = phaseA + 0.575f * (phaseB - phaseA);
    float isotropic = 1.0f / (4.0f * kCloudPi);
    float msPhaseFactor = 0.18f;
    return float3(phase, lerp(isotropic, phase, msPhaseFactor), lerp(isotropic, phase, msPhaseFactor * msPhaseFactor));
}

// VolumetricCloud.usf SetupParticipatingMediaContext. Each successive octave
// multiplies the preceding coefficient by the squared previous factor.
float3 cloudCoefficientOrders(float base, float msFactor)
{
    float3 coefficients;
    coefficients[0] = base;
    [unroll]
    for (int ms = 1; ms < 3; ++ms) {
        coefficients[ms] = coefficients[ms - 1] * msFactor;
        msFactor *= msFactor;
    }
    return coefficients;
}

public float3 cloudScatteringOrders(float albedo, float extinctionPerMeter)
{
    return cloudCoefficientOrders(albedo * extinctionPerMeter, 0.666667f);
}

public float3 cloudExtinctionOrders(float extinctionPerMeter)
{
    return cloudCoefficientOrders(extinctionPerMeter, 0.25f);
}

public static const float kCloudShadowLengthKm = 15.0f;
public static const uint kCloudNearShadowTaps = 2u;

// Spherical-shell extinction evaluation without pulling voxel cloud traversal into shell-only kernels.
public float cloudShellExtinctionPerMeter(GPUAtmosphereParameters p, float3 positionKm, float sampleSpanKm = 0.0f)
{
    float h = cloudNormalizedHeight(p, positionKm);
    if (!cloudMaterialContainsHeight(h)) { return 0.0f; }
    float3 cameraRelativeKm = positionKm - p.observerPlanetBottom.xyz;
    float4 conservative = cloudConservativeDensity(p, cameraRelativeKm, h, sampleSpanKm);
    if (conservative.x <= 0.0f) { return 0.0f; }
    return cloudMaterialExtinction(p, conservative, length(cameraRelativeKm));
}

// Integrate a [firstTap, endTap) subset of the quadratically spaced shadow ray in a single loop,
// returning (nearTau for taps < nearTaps, totalTau for [firstTap, endTap)).
// leftNearLayer is set when the ray exits the cloud layer during taps < nearTaps.
public float2 cloudShadowOpticalDepthRangeSplit(GPUAtmosphereParameters p, float3 positionKm, float3 lightDir,
    uint sampleCount, uint firstTap, uint endTap, bool unfaded, out bool leftNearLayer)
{
    // VolumetricCloud.usf, MATERIAL_VOLUMETRIC_ADVANCED_RAYMARCH_VOLUME_SHADOW.
    uint clampedSamples = max(sampleCount, 1u);
    uint nearTaps = min(kCloudNearShadowTaps, clampedSamples);
    float invShadowStepCount = 1.0f / float(clampedSamples);
    float shadowT = float(firstTap) * invShadowStepCount;
    float previousNormT = shadowT * shadowT;
    float nearAcc = 0.0f;
    float totalAcc = 0.0f;
    leftNearLayer = false;
    [loop]
    for (uint tap = firstTap; tap < endTap; ++tap) {
        shadowT += invShadowStepCount;
        float currentNormT = shadowT * shadowT;
        float deltaNormT = currentNormT - previousNormT;
        float shadowSampleDistance = kCloudShadowLengthKm * (previousNormT + deltaNormT * 0.5f);
        float3 sampleKm = positionKm + lightDir * shadowSampleDistance;
        previousNormT = currentNormT;

        float h = saturate(cloudNormalizedHeight(p, sampleKm));
        // Outside the outer sphere an outward ray cannot enter the cloud again.
        if (h >= 1.0f && dot(lightDir, sampleKm) >= 0.0f) {
            if (tap < nearTaps) { leftNearLayer = true; }
            break;
        }
        float3 cameraRelativeKm = sampleKm - p.observerPlanetBottom.xyz;
        float4 conservative = cloudConservativeDensity(p, cameraRelativeKm, h, kCloudShadowLengthKm * deltaNormT);
        if (conservative.x <= 0.0f) { continue; }
        if (h <= 0.0f || h >= 1.0f) {
            if (tap < nearTaps) { leftNearLayer = true; }
            break;
        }
        if (cloudMaterialContainsHeight(h)) {
            float extinction = cloudMaterialExtinction(p, conservative, unfaded ? kCloudCameraFadeKm : length(cameraRelativeKm));
            totalAcc += extinction * deltaNormT;
            if (tap < nearTaps) { nearAcc = totalAcc; }
        }
    }
    float scaleMeters = kCloudShadowLengthKm * 1000.0f;
    return float2(nearAcc * scaleMeters, totalAcc * scaleMeters);
}

public float3 cloudShadowTransmittanceOrders<let allowVoxelCloud : bool>(GPUAtmosphereParameters p,
    float3 positionKm, float3 lightDir, uint sampleCount)
{
    if (allowVoxelCloud && voxelCloudEnabled(p)) {
        float tau = opticalDepth(p, positionKm, lightDir, kCloudShadowLengthKm, sampleCount);
        return exp(-cloudExtinctionOrders(tau));
    }

    uint clampedSamples = max(sampleCount, 1u);
    bool leftNearLayer;
    float tau = cloudShadowOpticalDepthRangeSplit(p, positionKm, lightDir, clampedSamples,
        0u, clampedSamples, false, leftNearLayer).y;
    return exp(-cloudExtinctionOrders(tau));
}

public float3 cloudShadowTransmittanceOrders(GPUAtmosphereParameters p, float3 positionKm, float3 lightDir,
    uint sampleCount)
{
    return cloudShadowTransmittanceOrders<true>(p, positionKm, lightDir, sampleCount);
}

public float cloudShadowFarOpticalDepth(GPUAtmosphereParameters p, float3 positionKm, float3 lightDir, uint sampleCount)
{
    uint clampedSamples = max(sampleCount, 1u);
    bool leftNearLayer;
    return cloudShadowOpticalDepthRangeSplit(p, positionKm, lightDir, clampedSamples,
        kCloudNearShadowTaps, clampedSamples, true, leftNearLayer).y;
}

public float3 cloudShadowNearTransmittanceOrders(GPUAtmosphereParameters p, float3 positionKm, float3 lightDir,
    uint sampleCount, float farOpticalDepth)
{
    uint clampedSamples = max(sampleCount, 1u);
    uint nearTaps = min(kCloudNearShadowTaps, clampedSamples);
    bool leftNearLayer;
    float nearOpticalDepth = cloudShadowOpticalDepthRangeSplit(p, positionKm, lightDir, clampedSamples,
        0u, nearTaps, false, leftNearLayer).x;
    float tau = nearOpticalDepth + (leftNearLayer ? 0.0f : farOpticalDepth);
    return exp(-cloudExtinctionOrders(tau));
}

float2 voxelCloudShadowNearAndTotalOpticalDepth(GPUAtmosphereParameters p, float3 positionKm, float3 lightDir,
    uint sampleCount)
{
    float2 range = intervals(p, positionKm, lightDir, kCloudShadowLengthKm).xy;
    if (range.x < 0.0f || range.y <= range.x) { return float2(0.0f, 0.0f); }

    uint clampedSamples = clamp(sampleCount, 1u, 64u);
    uint nearTaps = min(kCloudNearShadowTaps, clampedSamples);
    float spanKm = range.y - range.x;
    float invCount = 1.0f / float(clampedSamples);
    float shadowT = 0.0f;
    float previousNormT = 0.0f;
    float3 localOriginKm = voxelCloudLocalPositionKm(p, positionKm);
    float nearTau = 0.0f;
    float totalTau = 0.0f;
    [loop]
    for (uint tap = 0u; tap < clampedSamples; ++tap) {
        shadowT += invCount;
        float currentNormT = shadowT * shadowT;
        float deltaNormT = currentNormT - previousNormT;
        float sampleDistanceKm = range.x + spanKm * (previousNormT + deltaNormT * 0.5f);
        float stepKm = spanKm * deltaNormT;
        previousNormT = currentNormT;

        float extinction = voxelCloudExtinctionLocal(p, localOriginKm + lightDir * sampleDistanceKm, stepKm);
        totalTau += extinction * (stepKm * 1000.0f);
        if (tap < nearTaps) { nearTau = totalTau; }
    }
    return min(float2(nearTau, totalTau), float2(80.0f, 80.0f));
}

// Compute both near (taps [0, kCloudNearShadowTaps)) and total (taps [0, sampleCount))
// cloud self-shadow optical depth in a single pass with zero redundant taps.
public float2 cloudShadowNearAndTotalOpticalDepth<let allowVoxelCloud : bool>(GPUAtmosphereParameters p,
    float3 positionKm, float3 lightDir, uint sampleCount)
{
    if (allowVoxelCloud && voxelCloudEnabled(p)) {
        return voxelCloudShadowNearAndTotalOpticalDepth(p, positionKm, lightDir, sampleCount);
    }

    uint clampedSamples = max(sampleCount, 1u);
    bool leftNearLayer;
    return cloudShadowOpticalDepthRangeSplit(p, positionKm, lightDir, clampedSamples,
        0u, clampedSamples, false, leftNearLayer);
}

public float2 cloudShadowNearAndTotalOpticalDepth(GPUAtmosphereParameters p, float3 positionKm, float3 lightDir,
    uint sampleCount)
{
    return cloudShadowNearAndTotalOpticalDepth<true>(p, positionKm, lightDir, sampleCount);
}

// Combine 2 near self-shadow taps with cached far optical depth from farShadowCache.
public float2 cloudShadowNearAndCachedOpticalDepth(GPUAtmosphereParameters p, float3 positionKm, float3 lightDir,
    uint sampleCount, float farOpticalDepth)
{
    uint clampedSamples = max(sampleCount, 1u);
    uint nearTaps = min(kCloudNearShadowTaps, clampedSamples);
    bool leftNearLayer;
    float nearOpticalDepth = cloudShadowOpticalDepthRangeSplit(p, positionKm, lightDir, clampedSamples,
        0u, nearTaps, false, leftNearLayer).x;
    float totalOpticalDepth = nearOpticalDepth + (leftNearLayer ? 0.0f : farOpticalDepth);
    return float2(nearOpticalDepth, totalOpticalDepth);
}

// Compact 4-tap looped coarse-mip vertical optical depths: x = tauUp (+upDir to top), y = tauDown (-upDir to base).
// Supports both planetary spherical shell clouds and local 3D voxel clouds while avoiding 4x inlined density copies.
public float2 cloudVerticalOpticalDepths<let allowVoxelCloud : bool>(GPUAtmosphereParameters p,
    float3 positionKm, float3 upDir)
{
    if (allowVoxelCloud && voxelCloudEnabled(p)) {
        float3 localKm = voxelCloudLocalPositionKm(p, positionKm);
        float extentYKm = max(p.voxelCloudMaxKm.y - p.voxelCloudMinKm.y, 0.001f);
        float distUpKm = max(extentYKm - localKm.y, 0.0f);
        float distDownKm = max(localKm.y, 0.0f);
        float tauUp = 0.0f;
        float tauDown = 0.0f;
        [loop]
        for (uint tap = 0u; tap < 4u; ++tap) {
            bool isUp = tap < 2u;
            float distKm = isUp ? distUpKm : distDownKm;
            if (distKm <= 1e-5f) { continue; }
            float frac = ((tap & 1u) == 0u) ? 0.25f : 0.75f;
            float signedOffsetKm = (isUp ? distKm : -distKm) * frac;
            float stepKm = 0.5f * distKm;
            float e = voxelCloudExtinctionLocal(p, localKm + float3(0.0f, signedOffsetKm, 0.0f), stepKm);
            float contrib = e * (stepKm * 1000.0f);
            if (isUp) { tauUp += contrib; } else { tauDown += contrib; }
        }
        return min(float2(tauUp, tauDown), float2(80.0f, 80.0f));
    }

    float altitudeKm = length(positionKm) - p.observerPlanetBottom.w;
    float distUpKm = max(p.cloudLayer.y - altitudeKm, 0.0f);
    float distDownKm = max(altitudeKm - p.cloudLayer.x, 0.0f);
    float tauUp = 0.0f;
    float tauDown = 0.0f;
    [loop]
    for (uint tap = 0u; tap < 4u; ++tap) {
        bool isUp = tap < 2u;
        float distKm = isUp ? distUpKm : distDownKm;
        if (distKm <= 1e-5f) { continue; }
        float frac = ((tap & 1u) == 0u) ? 0.25f : 0.75f;
        float signedOffsetKm = (isUp ? distKm : -distKm) * frac;
        float stepKm = 0.5f * distKm;
        float e = cloudShellExtinctionPerMeter(p, positionKm + upDir * signedOffsetKm, stepKm);
        float contrib = e * (stepKm * 1000.0f);
        if (isUp) { tauUp += contrib; } else { tauDown += contrib; }
    }
    return min(float2(tauUp, tauDown), float2(80.0f, 80.0f));
}

public float2 cloudVerticalOpticalDepths(GPUAtmosphereParameters p, float3 positionKm, float3 upDir)
{
    return cloudVerticalOpticalDepths<true>(p, positionKm, upDir);
}

// Analytic integral of one scattering order across a single path segment.
public float3 integrateCloudScattering(float3 extinctionPerMeter, float3 scatteredLuminancePerMeter,
    float stepMeters, out float3 segmentTransmittance)
{
    float3 safeExtinction = max(0.000001f, extinctionPerMeter);
    segmentTransmittance = exp(-safeExtinction * stepMeters);
    return (scatteredLuminancePerMeter - scatteredLuminancePerMeter * segmentTransmittance) / safeExtinction;
}
} // namespace Metallic.Clouds
