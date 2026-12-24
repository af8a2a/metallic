module SkyView;

import Atmosphere;
import AtmosphereVirtualShadowMap;
#ifndef METALLIC_SKYVIEW_CLOUD_NEURAL
#define METALLIC_SKYVIEW_CLOUD_NEURAL 0
#endif

#if METALLIC_SKYVIEW_CLOUD_NEURAL
import ShaderCore;
import Clouds;
import VolumetricCloudLighting;
import NeuralCloudShading;
using Metallic.Clouds;
#endif
using Metallic;
using Metallic.Atmosphere;

[[vk::push_constant]] ConstantBuffer<AtmospherePrecomputeParams> gParams;

#if METALLIC_SKYVIEW_CLOUD_NEURAL
public struct NeuralAtmosphereCloudShading : IAtmosphereCloudShading
{
    public static const bool kUsesCustomCloudIntegrator = true;

    public CloudNeuralBindingBlock bindings;
    public float3 sunBase;
    public float3 sunMid;
    public float3 sunTop;
    public float3 moonBase;
    public float3 moonMid;
    public float3 moonTop;
    public CloudNeuralEnvRadiance env;
    public bool sunActive;
    public bool moonActive;
    public bool voxelCloud;
    public float cloudThicknessMeters;

    static NeuralAtmosphereCloudShading create(
        GPUAtmosphereParameters p,
        ResourceHandle<Texture2D<float4>> envLutHandle,
        uint bindingsBufferIndex)
    {
        NeuralAtmosphereCloudShading state = {};
        // Use StructuredBuffer<uint4> for the 128-byte GPUCloudNeuralBindings header so
        // Slang 2026 under spvDescriptorHeapEXT keeps ByteAddressBuffer typed as uint[]
        // for the MLP weightBuffer rather than aliasing it to v4uint[].
        let bindingsBuffer = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(bindingsBufferIndex));
        state.bindings.weightOffsets0 = bindingsBuffer[0];
        state.bindings.weightOffsets1 = bindingsBuffer[1];
        state.bindings.biasOffsets0 = bindingsBuffer[2];
        state.bindings.biasOffsets1 = bindingsBuffer[3];
        state.bindings.optics = makeCloudNeuralOpticsFromBindings(
            asfloat(bindingsBuffer[4]),
            asfloat(bindingsBuffer[5]),
            asfloat(bindingsBuffer[6]));
        uint4 bufferAndDims = bindingsBuffer[7];
        state.bindings.weightBufferIndex = bufferAndDims.x;
        state.bindings.hiddenDim = bufferAndDims.y;
        state.bindings.hiddenLayerCount = bufferAndDims.z;
        state.bindings.flags = bufferAndDims.w;

        let envLut = resolveUniform(envLutHandle);
        state.sunBase = envLut.Load(int3(0, 0, 0)).rgb;
        state.sunMid = envLut.Load(int3(1, 0, 0)).rgb;
        state.sunTop = envLut.Load(int3(2, 0, 0)).rgb;
        state.moonBase = envLut.Load(int3(3, 0, 0)).rgb;
        state.moonMid = envLut.Load(int3(4, 0, 0)).rgb;
        state.moonTop = envLut.Load(int3(5, 0, 0)).rgb;
        state.env.zenith = envLut.Load(int3(6, 0, 0)).rgb;
        state.env.horizon = envLut.Load(int3(7, 0, 0)).rgb;
        state.env.ground = envLut.Load(int3(8, 0, 0)).rgb;
        state.sunActive = any(max(max(state.sunBase, state.sunMid), state.sunTop) > 1e-6f);
        state.moonActive = any(max(max(state.moonBase, state.moonMid), state.moonTop) > 1e-6f);
        state.voxelCloud = voxelCloudEnabled(p);
        state.cloudThicknessMeters = state.voxelCloud
            ? max((p.voxelCloudMaxKm.y - p.voxelCloudMinKm.y) * 1000.0f, 1.0f)
            : max((p.cloudLayer.y - p.cloudLayer.x) * 1000.0f, 1.0f);
        return state;
    }

    [mutating] public void beginRay(GPUAtmosphereParameters p, float3 direction, float4 cloudRanges, uint sourceSlot) {}

    public void shadeCloudStep(
        GPUAtmosphereParameters p,
        float3 pointKm,
        float3 direction,
        float3 sourceDirection,
        float3 sourceIrradiance,
        float visibility,
        float cloudExtinctionPerMeter,
        float stepMeters,
        float cloudRegionSpanKm,
        float3 gasExtinctionPerKm,
        float3 gasSourcePerKm,
        uint sourceSlot,
        inout float3 radiance,
        inout float3 transmittance)
    {
        bool isSun = sourceSlot == 0u;
        bool slotActive = isSun ? sunActive : moonActive;
        bool includeEnv = isSun ? (sunActive || !moonActive) : (!sunActive && moonActive);
        bool envHasEnergy = includeEnv && any(max(max(env.zenith, env.horizon), env.ground) > 1e-6f);

        float3 sourceRadiance = float3(0.0f);
        if (slotActive || envHasEnergy) {
            float3 upDir = voxelCloud ? float3(0.0f, 1.0f, 0.0f) : normalize(pointKm);
            float h = voxelCloud
                ? saturate(voxelCloudLocalPositionKm(p, pointKm).y / max(p.voxelCloudMaxKm.y - p.voxelCloudMinKm.y, 0.001f))
                : saturate(cloudNormalizedHeight(p, pointKm));
            float3 sampleIllum = float3(0.0f);
            if (slotActive) {
                sampleIllum = isSun
                    ? interpolateCloudNeuralIlluminance(sunBase, sunMid, sunTop, h)
                    : interpolateCloudNeuralIlluminance(moonBase, moonMid, moonTop, h);
            }
            bool celestialContrib = visibility > 0.0f && any(sampleIllum > 1e-6f);
            float2 verticalTau = cloudVerticalOpticalDepths(p, pointKm, upDir);
            float2 shadowTau = celestialContrib
                ? cloudShadowNearAndTotalOpticalDepth(p, pointKm, sourceDirection, kCloudShadowSampleCount)
                : float2(0.0f, verticalTau.x);

            float features[16];
            float vSun;
            float vNear;
            float stepTransmittance;
            buildCloudNeuralFeatures(
                h,
                shadowTau.y,
                shadowTau.x,
                verticalTau.x,
                verticalTau.y,
                clamp(cloudRegionSpanKm, 0.0f, 50.0f),
                cloudThicknessMeters,
                cloudExtinctionPerMeter,
                stepMeters,
                direction,
                sourceDirection,
                upDir,
                features,
                vSun,
                vNear,
                stepTransmittance);

            let weightBuffer = resolveUniform(ResourceHandle<ByteAddressBuffer>(bindings.weightBufferIndex));
            CloudNeuralMlpOutput mlpOut = evaluateCloudNeuralMlp(
                features,
                weightBuffer,
                bindings.weightOffsets0,
                bindings.weightOffsets1,
                bindings.biasOffsets0,
                bindings.biasOffsets1,
                bindings.optics);

            if (celestialContrib) {
                sourceRadiance += evaluateNeuralCloudCelestialInScatteringFromTransmittance(
                    sampleIllum,
                    visibility,
                    vSun,
                    vNear,
                    features[10],
                    mlpOut.phiDirectMs,
                    mlpOut.phiIndirectMs,
                    bindings.optics);
            }
            if (includeEnv) {
                sourceRadiance += evaluateNeuralCloudEnvInScattering(
                    env,
                    mlpOut.psiZenith,
                    mlpOut.psiHorizon,
                    mlpOut.psiGround,
                    bindings.optics);
            }
        }

        float3 totalExtPerMeter = gasExtinctionPerKm * 0.001f + cloudExtinctionPerMeter;
        float3 totalInScatteringPerMeter = gasSourcePerKm * 0.001f + cloudExtinctionPerMeter * sourceRadiance;
        float3 stepT;
        float3 luminance = integrateCloudScattering(totalExtPerMeter, totalInScatteringPerMeter, stepMeters, stepT);
        radiance += transmittance * luminance;
        transmittance *= stepT;
    }
};
#endif

void buildSkyViewTexel<TShadow : IAtmosphereLightShadow>(uint2 id, GPUAtmosphereParameters p, TShadow shadow,
    bool includeViewCloudMedium = true)
{
    float3 direction = skyDirectionFromUV(p, (float2(id.xy) + 0.5) / float2(gParams.dimensions.xy));
#if METALLIC_SKYVIEW_CLOUD_NEURAL
    NeuralAtmosphereCloudShading cloudShading = {};
    if (includeViewCloudMedium && Metallic.Clouds::enabled(p)) {
        cloudShading = NeuralAtmosphereCloudShading::create(p, gParams.cloudNeuralEnvLut, gParams.cloudNeuralBindings);
    }
    SpectralSegment integrated = integrateEnvironment(p, resolveUniform(gParams.transmittance),
        resolveUniform(gParams.multiScattering), p.observerPlanetBottom.xyz, direction, 1e9, true, shadow,
        cloudShading, 0.0, includeViewCloudMedium);
#else
    SpectralSegment integrated = integrateEnvironment(p, resolveUniform(gParams.transmittance),
        resolveUniform(gParams.multiScattering), p.observerPlanetBottom.xyz, direction, 1e9, true, shadow, 0.0, includeViewCloudMedium);
#endif
    float3 radiance = spectralToWorking(integrated.radiance);
    // No source disks: sky capture, SH, PDF and GGX own scattering only.
    resolveUniform(gParams.output)[id.xy] = float4(max(radiance, 0.0), 1.0);
}

[numthreads(8, 8, 1)]
void skyViewMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gParams.dimensions.xy)) { return; }
    buildSkyViewTexel(id.xy, loadParameters(gParams.parameters), UnshadowedAtmosphere());
}

[numthreads(8, 8, 1)]
void shadowedSkyViewMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gParams.dimensions.xy)) { return; }
    GPUAtmosphereParameters p = loadParameters(gParams.parameters);
    let shadow = DirectionalAtmosphereShadow::forRay(gParams.worldShadowFaces, gParams.dimensions.w, p.observerWorldTop.xyz);
    buildSkyViewTexel(id.xy, p, shadow, (gParams.dimensions.w & kAtmosphereSeparateViewClouds) == 0u);
}
