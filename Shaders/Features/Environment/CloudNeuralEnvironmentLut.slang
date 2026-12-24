#language slang 2026
module CloudNeuralEnvironmentLut;

import ShaderCore;
import ParameterRoot;
import Atmosphere;
import Clouds;
import VolumetricCloudComposite;

using Metallic;
using Metallic.Atmosphere;
using Metallic.Clouds;

// 9-texel RGBA32F spectral (680, 550, 440 nm) environment LUT for EVNCS:
//   0..2: Sun spectral illuminance at cloud base (h=0), mid (h=0.5), top (h=1)
//   3..5: Moon spectral illuminance at cloud base, mid, top
//   6:    Zenith-weighted (w.y) upper-hemisphere sky spectral radiance
//   7:    Horizon-weighted (1 - w.y) upper-hemisphere sky spectral radiance
//   8:    Sunlit ground-albedo bounce spectral radiance attenuated to cloud base
static const uint kSkyDirectionCount = 64u;
static const uint kSkyStepCount = 12u;
static const float kGoldenAngle = 2.399963229728653f;

groupshared float3 gSkyZenithSum[kCloudNeuralEnvLutWidth];
groupshared float3 gSkyHorizonSum[kCloudNeuralEnvLutWidth];
groupshared float gSkyZenithWeightSum[kCloudNeuralEnvLutWidth];
groupshared float gSkyHorizonWeightSum[kCloudNeuralEnvLutWidth];

float3 directSourceIlluminanceAtAltitude(
    GPUAtmosphereParameters a,
    Texture2D<float4> transmittanceLut,
    float3 upDir,
    float altitudeKm,
    float3 lightDir,
    float4 irradianceEnabled)
{
    if (irradianceEnabled.w <= 0.0f || all(irradianceEnabled.xyz <= 0.0f)) {
        return float3(0.0f);
    }
    float3 positionKm = upDir * (a.observerPlanetBottom.w + altitudeKm);
    float3 transmittance = transmittanceToSource(a, transmittanceLut, positionKm, lightDir);
    return max(irradianceEnabled.xyz, 0.0f) * max(irradianceEnabled.w, 0.0f) * transmittance;
}

float3 verticalAtmosphereTransmittance(GPUAtmosphereParameters a, float3 upDir, float altitudeKm)
{
    if (altitudeKm <= 0.0f) {
        return float3(1.0f);
    }
    const uint kSteps = 8u;
    float dt = altitudeKm / float(kSteps);
    float3 opticalDepth = float3(0.0f);
    for (uint step = 0u; step < kSteps; ++step) {
        float hKm = (float(step) + 0.5f) * dt;
        Medium medium = sampleMedium(a, upDir * (a.observerPlanetBottom.w + hKm));
        opticalDepth += medium.extinction * dt;
    }
    return exp(-min(opticalDepth, float3(80.0f)));
}

// Integrate 12-step gas single + multi-scattering radiance along an upper-hemisphere
// direction from cloud mid-altitude (no cloud medium, no celestial source disks).
float3 integrateUpperSkyDirection(
    GPUAtmosphereParameters a,
    Texture2D<float4> transmittanceLut,
    Texture2D<float4> multiScatteringLut,
    float3 originKm,
    float3 direction)
{
    float beginDistance, endDistance;
    bool hitsGround;
    if (!atmosphereInterval(a, originKm, direction, 1e9f, beginDistance, endDistance, hitsGround)) {
        return float3(0.0f);
    }

    bool sunActive = a.sunIrradianceEnabled.w > 0.0f && any(a.sunIrradianceEnabled.xyz > 0.0f);
    bool moonActive = a.moonIrradianceEnabled.w > 0.0f && any(a.moonIrradianceEnabled.xyz > 0.0f);
    if (!sunActive && !moonActive) {
        return float3(0.0f);
    }

    float3 sunDir = a.sunDirectionRadius.xyz;
    float3 moonDir = a.moonDirectionRadius.xyz;
    float3 sunIrr = max(a.sunIrradianceEnabled.xyz, 0.0f) * max(a.sunIrradianceEnabled.w, 0.0f);
    float3 moonIrr = max(a.moonIrradianceEnabled.xyz, 0.0f) * max(a.moonIrradianceEnabled.w, 0.0f);
    float mieG = a.mieExtinctionAnisotropy.w;
    float sunRayPhase = rayleighPhase(dot(direction, sunDir));
    float sunMiePhase = miePhase(dot(direction, sunDir), mieG);
    float moonRayPhase = rayleighPhase(dot(direction, moonDir));
    float moonMiePhase = miePhase(dot(direction, moonDir), mieG);

    float3 radiance = float3(0.0f);
    float3 throughput = float3(1.0f);
    for (uint step = 0u; step < kSkyStepCount; ++step) {
        float u0 = float(step) / float(kSkyStepCount);
        float u1 = float(step + 1u) / float(kSkyStepCount);
        float t0 = lerp(beginDistance, endDistance, u0 * u0);
        float t1 = lerp(beginDistance, endDistance, u1 * u1);
        float dt = t1 - t0;
        float3 pointKm = originKm + direction * (0.5f * (t0 + t1));
        Medium medium = sampleMedium(a, pointKm);
        float3 scattered = medium.rayleigh + medium.mie;
        float3 integral = scatteringIntegral(medium.extinction, dt);
        float3 stepTransmittance = exp(-min(medium.extinction * dt, float3(80.0f)));

        float3 source = float3(0.0f);
        if (sunActive) {
            float3 sunT = transmittanceToSource(a, transmittanceLut, pointKm, sunDir);
            float3 sunSingle = sunT * (medium.rayleigh * sunRayPhase + medium.mie * sunMiePhase);
            float3 sunMulti = sampleMulti(a, multiScatteringLut, pointKm, sunDir) * scattered;
            source += sunIrr * (sunSingle + sunMulti);
        }
        if (moonActive) {
            float3 moonT = transmittanceToSource(a, transmittanceLut, pointKm, moonDir);
            float3 moonSingle = moonT * (medium.rayleigh * moonRayPhase + medium.mie * moonMiePhase);
            float3 moonMulti = sampleMulti(a, multiScatteringLut, pointKm, moonDir) * scattered;
            source += moonIrr * (moonSingle + moonMulti);
        }

        radiance += throughput * integral * source;
        throughput *= stepTransmittance;
    }
    return max(radiance, 0.0f);
}

void resolveCloudAltitudesKm(GPUAtmosphereParameters a, out float baseAltKm, out float midAltKm, out float topAltKm)
{
    if (voxelCloudEnabled(a)) {
        float3 centerKm = 0.5f * (a.voxelCloudMinKm.xyz + a.voxelCloudMaxKm.xyz);
        float3 baseWorldKm = float3(centerKm.x, a.voxelCloudMinKm.y, centerKm.z);
        float3 topWorldKm = float3(centerKm.x, a.voxelCloudMaxKm.y, centerKm.z);
        float3 basePlanetKm = a.observerPlanetBottom.xyz + (baseWorldKm - a.observerWorldTop.xyz * 0.001f);
        float3 topPlanetKm = a.observerPlanetBottom.xyz + (topWorldKm - a.observerWorldTop.xyz * 0.001f);
        baseAltKm = max(length(basePlanetKm) - a.observerPlanetBottom.w, 0.002f);
        topAltKm = max(length(topPlanetKm) - a.observerPlanetBottom.w, baseAltKm + 0.001f);
    } else {
        baseAltKm = max(a.cloudLayer.x, 0.002f);
        topAltKm = max(a.cloudLayer.y, baseAltKm + 0.001f);
    }
    midAltKm = 0.5f * (baseAltKm + topAltKm);
}

[shader("compute")]
[numthreads(9, 1, 1)]
void cloudNeuralEnvironmentLutMain(uint3 id : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID)
{
    let p = getParameters<CloudNeuralEnvironmentLutParams>();
    GPUAtmosphereParameters a = resolveUniform(p.atmosphereParameters)[0];
    let transmittanceLut = resolveUniform(p.transmittanceLut);
    let multiScatteringLut = resolveUniform(p.multiScatteringLut);

    float3 up, east, north;
    radialBasis(a, up, east, north);

    float baseAltKm, midAltKm, topAltKm;
    resolveCloudAltitudesKm(a, baseAltKm, midAltKm, topAltKm);

    // Distribute the 64 upper-hemisphere Fibonacci sky rays across all 9 threads in the group.
    uint tid = groupThreadId.x;
    float3 midOriginKm = up * (a.observerPlanetBottom.w + midAltKm);
    float3 localZenith = float3(0.0f);
    float3 localHorizon = float3(0.0f);
    float localZenithWeight = 0.0f;
    float localHorizonWeight = 0.0f;

    [loop]
    for (uint sampleIndex = tid; sampleIndex < kSkyDirectionCount; sampleIndex += kCloudNeuralEnvLutWidth) {
        float wy = (float(sampleIndex) + 0.5f) * (1.0f / float(kSkyDirectionCount));
        float horizontal = sqrt(max(1.0f - wy * wy, 0.0f));
        float azimuth = float(sampleIndex) * kGoldenAngle;
        float3 direction = wy * up + horizontal * (cos(azimuth) * east + sin(azimuth) * north);
        float3 skyRadiance = integrateUpperSkyDirection(a, transmittanceLut, multiScatteringLut,
            midOriginKm, direction);
        float wZenith = wy;
        float wHorizon = 1.0f - wy;
        localZenith += wZenith * skyRadiance;
        localHorizon += wHorizon * skyRadiance;
        localZenithWeight += wZenith;
        localHorizonWeight += wHorizon;
    }

    gSkyZenithSum[tid] = localZenith;
    gSkyHorizonSum[tid] = localHorizon;
    gSkyZenithWeightSum[tid] = localZenithWeight;
    gSkyHorizonWeightSum[tid] = localHorizonWeight;
    GroupMemoryBarrierWithGroupSync();

    if (id.x >= kCloudNeuralEnvLutWidth) {
        return;
    }

    float3 result = float3(0.0f);
    if (id.x < 3u) {
        float altKm = id.x == 0u ? baseAltKm : (id.x == 1u ? midAltKm : topAltKm);
        result = directSourceIlluminanceAtAltitude(a, transmittanceLut, up, altKm,
            a.sunDirectionRadius.xyz, a.sunIrradianceEnabled);
    } else if (id.x < 6u) {
        float altKm = id.x == 3u ? baseAltKm : (id.x == 4u ? midAltKm : topAltKm);
        result = directSourceIlluminanceAtAltitude(a, transmittanceLut, up, altKm,
            a.moonDirectionRadius.xyz, a.moonIrradianceEnabled);
    } else {
        float3 totalZenith = float3(0.0f);
        float3 totalHorizon = float3(0.0f);
        float totalZenithWeight = 0.0f;
        float totalHorizonWeight = 0.0f;
        [unroll]
        for (uint i = 0u; i < kCloudNeuralEnvLutWidth; ++i) {
            totalZenith += gSkyZenithSum[i];
            totalHorizon += gSkyHorizonSum[i];
            totalZenithWeight += gSkyZenithWeightSum[i];
            totalHorizonWeight += gSkyHorizonWeightSum[i];
        }
        float3 skyZenith = totalZenith / max(totalZenithWeight, 1e-6f);
        float3 skyHorizon = totalHorizon / max(totalHorizonWeight, 1e-6f);

        if (id.x == 6u) {
            result = skyZenith;
        } else if (id.x == 7u) {
            result = skyHorizon;
        } else {
            // Lambertian ground bounce illuminated by direct Sun/Moon + cosine-weighted upper sky,
            // attenuated along the vertical column from ground to cloud base.
            float3 sunGroundIrr = directSourceIlluminanceAtAltitude(a, transmittanceLut, up, 0.002f,
                a.sunDirectionRadius.xyz, a.sunIrradianceEnabled) * max(dot(up, a.sunDirectionRadius.xyz), 0.0f);
            float3 moonGroundIrr = directSourceIlluminanceAtAltitude(a, transmittanceLut, up, 0.002f,
                a.moonDirectionRadius.xyz, a.moonIrradianceEnabled) * max(dot(up, a.moonDirectionRadius.xyz), 0.0f);
            float3 groundAlbedo = max(a.groundOzoneWidth.xyz, 0.0f);
            float3 groundToBaseT = verticalAtmosphereTransmittance(a, up, baseAltKm);
            result = (groundAlbedo * (1.0f / kPi)) * (sunGroundIrr + moonGroundIrr + kPi * skyZenith) * groundToBaseT;
        }
    }

    resolveUniform(p.outputLut)[uint2(id.x, 0u)] = float4(max(result, 0.0f), 1.0f);
}
