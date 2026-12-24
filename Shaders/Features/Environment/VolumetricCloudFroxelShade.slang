#language slang 2026
module VolumetricCloudFroxelShade;

import ShaderCore;
import ParameterRoot;
import Atmosphere;
import AtmosphereVirtualShadowMap;
import Clouds;
import SimpleVolumetricCloud;
import VolumetricCloudLighting;
import NeuralCloudShading;
import LumenScreenTrace;
import VolumetricCloudComposite;

using Metallic;
using Metallic.Atmosphere;
using Metallic.Clouds;
using Metallic.Lumen;

// Stage F1: Standalone indirect-dispatched EVNCS neural shading kernel for active + halo froxels.
// Supports METALLIC_CLOUD_NEURAL_COOPVEC={0,1}, METALLIC_CLOUD_NEURAL_HIDDEN_DIM={16,32,48,64},
// METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS={2,3,4} with a single MLP call site and zero raymarch overhead.

static const uint3 kFroxelFarShadowDims = uint3(kCloudFarShadowWidth, kCloudFarShadowHeight, kCloudFarShadowWidth);

struct FroxelFarShadowSample
{
    float blend;
    float3 relativeKm;
    float sunFarTau;
    float moonFarTau;
    float tauUp;
    float tauDown;
};

float froxelMax3(float3 v)
{
    return max(v.x, max(v.y, v.z));
}

void resolveCloudFroxelCelestialRoles(
    float3 sunBase, float3 sunMid, float3 sunTop,
    float3 moonBase, float3 moonMid, float3 moonTop,
    out bool dominantIsSun, out bool hasDominant, out bool hasMinor)
{
    float sunPeak = max(froxelMax3(sunBase), max(froxelMax3(sunMid), froxelMax3(sunTop)));
    float moonPeak = max(froxelMax3(moonBase), max(froxelMax3(moonMid), froxelMax3(moonTop)));
    float domPeak = max(sunPeak, moonPeak);
    float minPeak = min(sunPeak, moonPeak);
    hasDominant = domPeak > 1e-12f;
    dominantIsSun = (sunPeak >= moonPeak) && (sunPeak > 1e-12f);
    // Evaluate minor light only when >= 0.01% of dominant peak (skips 2nd MLP on daytime moon
    // while keeping twilight dual-light exact to >80 dB).
    hasMinor = (minPeak > 1e-12f) && (minPeak >= 1e-4f * domPeak);
}

FroxelFarShadowSample sampleFroxelFarShadow(CloudFroxelParams p, GPUAtmosphereParameters a, float3 positionKm)
{
    FroxelFarShadowSample result = {};
    result.relativeKm = positionKm - a.observerPlanetBottom.xyz;
    if (p.farShadowCache.index == 0xffffffffu) {
        return result;
    }

    float3 worldKm = result.relativeKm + a.observerWorldTop.xyz * 0.001f;
    float3 uv = (worldKm - p.farShadowGridMinKm.xyz) * p.farShadowGridInvExtentKm.xyz;
    float3 edge = min(uv, 1.0f - uv) * float3(kFroxelFarShadowDims) - 0.5f;
    float weight = saturate(min(min(edge.x, edge.y), edge.z));
    result.blend = weight;
    if (weight > 0.0f) {
        float4 cached = resolveUniform(p.farShadowCache).SampleLevel(
            resolveUniform(p.linearClampSampler), uv, 0.0f);
        result.sunFarTau = cached.x;
        result.moonFarTau = cached.y;
        result.tauUp = cached.z;
        result.tauDown = cached.w;
    }
    return result;
}

float2 froxelShadowOpticalDepths(
    CloudFroxelParams p, GPUAtmosphereParameters a, float3 positionKm,
    float3 lightDir, uint lightIndex, FroxelFarShadowSample farSample)
{
    uint clampedSamples = max(p.shadowViewRaySampleMaxCount, 1u);
    bool canUseFsc = farSample.blend > 0.0f;
    if (canUseFsc) {
        float split = float(kCloudNearShadowTaps) / float(clampedSamples);
        float nearestT = clamp(-dot(farSample.relativeKm, lightDir),
            kCloudShadowLengthKm * split * split, kCloudShadowLengthKm);
        float3 nearest = farSample.relativeKm + nearestT * lightDir;
        if (dot(nearest, nearest) < kCloudCameraFadeKm * kCloudCameraFadeKm) {
            canUseFsc = false;
        }
    }

    float fscFarTau = (lightIndex == 0u) ? farSample.sunFarTau : farSample.moonFarTau;
    bool fullFsc = canUseFsc && (farSample.blend >= 0.999f);
    uint nearTaps = min(kCloudNearShadowTaps, clampedSamples);
    uint endTap = fullFsc ? nearTaps : clampedSamples;
    bool leftNearLayer = false;
    float2 nearAndTotal = cloudShadowOpticalDepthRangeSplit(
        a, positionKm, lightDir, clampedSamples, 0u, endTap, false, leftNearLayer);

    float nearTau = nearAndTotal.x;
    float farTau;
    if (fullFsc) {
        farTau = fscFarTau;
    } else {
        float exactFarTau = max(nearAndTotal.y - nearTau, 0.0f);
        farTau = canUseFsc ? lerp(exactFarTau, fscFarTau, farSample.blend) : exactFarTau;
    }
    float totalTau = nearTau + (leftNearLayer ? 0.0f : farTau);
    return float2(nearTau, totalTau);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cloudFroxelShadeMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<CloudFroxelParams>();
    let activeBuf = resolveUniform(p.activeFroxels);
    uint activeCount = min(activeBuf[0], kCloudFroxelMaxCount);
    if (id.x >= activeCount) { return; }

    uint packed = activeBuf[1u + id.x];
    uint3 coord = uint3(packed & 0xffu, (packed >> 8u) & 0xffu, (packed >> 16u) & 0xffu);
    uint3 gridDims = p.gridDimsAndSteps.xyz;
    if (any(coord >= gridDims)) { return; }

    float2 rangeKm = resolveUniform(p.froxelRange).Load(int3(int2(coord.xy), 0));
    if (rangeKm.y <= rangeKm.x) {
        resolveUniform(p.writeFroxelRaw)[coord] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }

    GPUAtmosphereParameters a = resolveUniform(p.atmosphereParameters)[0];
    ScreenTraceProjection cam = makeScreenTraceProjection(p.camera, 0.0f);
    float2 uvJit = (float2(coord.xy) + p.jitterAndAlpha.xy) / float2(gridDims.xy);
    float2 offset = screenTraceScreenPosition(uvJit) * cam.halfExtent;
    float3 dirJit = normalize(cam.forward + cam.right * offset.x + cam.up * offset.y);
    float3 originKm = worldToAtmosphereKm(a, cam.eye);

    float zNormJit = (float(coord.z) + p.jitterAndAlpha.z) / float(gridDims.z);
    float tKm = lerp(rangeKm.x, rangeKm.y, zNormJit);
    float3 positionKm = originKm + dirJit * tKm;
    float3 upDir = normalize(positionKm);
    float h = saturate(cloudNormalizedHeight(a, positionKm));

    float sliceMeters = max((rangeKm.y - rangeKm.x) * (1000.0f / float(gridDims.z)), 1.0f);
    float chordKm = clamp(rangeKm.y - rangeKm.x, 0.0f, 50.0f);
    float cloudThicknessMeters = max((a.cloudLayer.y - a.cloudLayer.x) * 1000.0f, 1.0f);
    float localExt = cloudShellExtinctionPerMeter(a, positionKm, sliceMeters * 0.001f);
    float nominalEdgeExt = 0.05f * (a.cloudOptics.x * 0.001f * a.cloudLayer.w);
    // Keep 1-voxel halo froxels inside the EVNCS training distribution so trilinear filtering never bleeds black.
    float featureSigmaT = max(localExt, nominalEdgeExt);
    float featureSegmentMeters = min(sliceMeters,
        max(chordKm * 1000.0f / float(max(p.gridDimsAndSteps.w, 2u)), 16.0f));

    FroxelFarShadowSample farSample = sampleFroxelFarShadow(p, a, positionKm);
    bool outsideFadeSphere = dot(farSample.relativeKm, farSample.relativeKm) >=
        kCloudCameraFadeKm * kCloudCameraFadeKm;
    float2 verticalTau;
    if (farSample.blend >= 0.999f && outsideFadeSphere) {
        verticalTau = float2(farSample.tauUp, farSample.tauDown);
    } else {
        float2 exactVerticalTau = cloudVerticalOpticalDepths<false>(a, positionKm, upDir);
        verticalTau = (farSample.blend > 0.0f && outsideFadeSphere)
            ? lerp(exactVerticalTau, float2(farSample.tauUp, farSample.tauDown), farSample.blend)
            : exactVerticalTau;
    }

    let envLut = resolveUniform(p.neuralEnvLutTexture);
    float3 sunBase = envLut.Load(int3(0, 0, 0)).rgb;
    float3 sunMid = envLut.Load(int3(1, 0, 0)).rgb;
    float3 sunTop = envLut.Load(int3(2, 0, 0)).rgb;
    float3 moonBase = envLut.Load(int3(3, 0, 0)).rgb;
    float3 moonMid = envLut.Load(int3(4, 0, 0)).rgb;
    float3 moonTop = envLut.Load(int3(5, 0, 0)).rgb;
    CloudNeuralEnvRadiance neuralEnv;
    neuralEnv.zenith = envLut.Load(int3(6, 0, 0)).rgb;
    neuralEnv.horizon = envLut.Load(int3(7, 0, 0)).rgb;
    neuralEnv.ground = envLut.Load(int3(8, 0, 0)).rgb;

    bool dominantIsSun, hasDominant, hasMinor;
    resolveCloudFroxelCelestialRoles(sunBase, sunMid, sunTop, moonBase, moonMid, moonTop,
        dominantIsSun, hasDominant, hasMinor);

    CloudNeuralOptics optics = makeCloudNeuralOptics(
        p.neuralPhaseWeightsAlbedo, p.neuralPhaseGAndCap, p.neuralShadingScales);
    let weightBuffer = resolveUniform(p.neuralWeightBuffer);
    let baseShadow = DirectionalAtmosphereShadow::forRay(p.worldShadowFaces.index, p.shadowMask, cam.eye);

    float3 jMsAndEnv = 0.0f;
    float vDominant = 0.0f;
    uint lightPassCount = hasMinor ? 2u : 1u;
    [loop]
    for (uint lightPass = 0u; lightPass < lightPassCount; ++lightPass) {
        bool isDomPass = (lightPass == 0u);
        bool isSunPass = isDomPass ? (hasDominant ? dominantIsSun : true) : !dominantIsSun;
        bool hasLight = isDomPass ? hasDominant : hasMinor;
        uint lightIndex = isSunPass ? 0u : 1u;
        float3 passDir = isSunPass ? a.sunDirectionRadius.xyz : a.moonDirectionRadius.xyz;
        float3 passIllum = 0.0f;
        if (hasLight) {
            passIllum = isSunPass
                ? interpolateCloudNeuralIlluminance(sunBase, sunMid, sunTop, h)
                : interpolateCloudNeuralIlluminance(moonBase, moonMid, moonTop, h);
        }

        float2 passTau = float2(0.0f, verticalTau.x);
        if (hasLight) {
            passTau = froxelShadowOpticalDepths(p, a, positionKm, passDir, lightIndex, farSample);
        }

        float features[16];
        float vSun, vNear, unusedStepT;
        buildCloudNeuralFeatures(h, passTau.y, passTau.x, verticalTau.x, verticalTau.y,
            chordKm, cloudThicknessMeters, featureSigmaT, featureSegmentMeters,
            dirJit, passDir, upDir, features, vSun, vNear, unusedStepT);
        CloudNeuralMlpOutput mlpOut = evaluateCloudNeuralMlp(features, weightBuffer,
            p.neuralWeightOffsets0, p.neuralWeightOffsets1,
            p.neuralBiasOffsets0, p.neuralBiasOffsets1,
            optics);

        float passVis = 0.0f;
        if (hasLight && any(passIllum > 0.0f)) {
            var lightShadow = baseShadow;
            lightShadow.selectLight(lightIndex, dirJit, 0.0f);
            passVis = lightShadow.visibility(tKm);
        }

        if (isDomPass) {
            if (hasDominant) {
                float phiMs = lerp(mlpOut.phiIndirectMs, mlpOut.phiDirectMs, vNear) * optics.multiScatterScale;
                jMsAndEnv += (passVis * phiMs) * passIllum;
                vDominant = vSun;
            }
            jMsAndEnv += evaluateNeuralCloudEnvInScattering(
                neuralEnv, mlpOut.psiZenith, mlpOut.psiHorizon, mlpOut.psiGround, optics);
        } else {
            float muMinor = features[10];
            jMsAndEnv += evaluateNeuralCloudCelestialInScatteringFromTransmittance(
                passIllum, passVis, vSun, vNear, muMinor,
                mlpOut.phiDirectMs, mlpOut.phiIndirectMs, optics);
        }
    }

    float3 scaled = clamp(max(jMsAndEnv, 0.0f) * p.radianceScales.x, 0.0f, 65000.0f);
    float4 outVal = float4(scaled, saturate(vDominant));
    if (!all(isfinite(outVal))) {
        outVal = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    resolveUniform(p.writeFroxelRaw)[coord] = outVal;
}
