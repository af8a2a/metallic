#language slang 2026
implementing Lighting;

import Core;
import Atmosphere;
import AtmosphereTypes;
import Clouds;
import CloudShadowMap;
using Metallic;

#ifndef METALLIC_DEFERRED_FAST_PATH
#define METALLIC_DEFERRED_FAST_PATH 0
#endif
#ifndef METALLIC_PHYSICAL_ATMOSPHERE
#define METALLIC_PHYSICAL_ATMOSPHERE 1
#endif

namespace Metallic.Lighting
{
public bool loadPhysicalAtmosphere(EnvironmentResourceParameters resources, out GPUAtmosphereParameters parameters)
{
    parameters = {};
#if !METALLIC_PHYSICAL_ATMOSPHERE
    return false;
#else
    if (resources.atmosphereParameters.index == 0xffffffffu) { return false; }
    let buffer = resolveBuffer<StructuredBuffer<GPUAtmosphereParameters>>(resources.atmosphereParameters);
    uint count, stride;
    buffer.GetDimensions(count, stride);
    if (count == 0u) { return false; }
    parameters = buffer[0];
    return parameters.settings.y > 0.5;
#endif
}

public float3 physicalCelestialIrradiance(GPUAtmosphereParameters atmosphere, Texture2D<float4> transmittance,
    ResourceHandle<Texture2D<float4>> cloudShadow, uint slot, float3 worldPosition)
{
    float3 positionKm = Metallic.Atmosphere::worldToAtmosphereKm(atmosphere, worldPosition);
    float cloudT = 1.0;
    if (cloudShadow.index == 0xffffffffu ||
        !Metallic.Atmosphere::tryCloudShadowMap(atmosphere, resolveUniform(cloudShadow), positionKm, slot, cloudT)) {
        cloudT = Metallic.Clouds::transmittance(atmosphere, positionKm,
            slot == 0u ? atmosphere.sunDirectionRadius.xyz : atmosphere.moonDirectionRadius.xyz);
    }
    return Metallic.Atmosphere::solarIrradiance(atmosphere, transmittance, positionKm, slot, cloudT);
}

#if METALLIC_DEFERRED_FAST_PATH
public float3 physicalCelestialIrradianceSampled(StructuredBuffer<GPUAtmosphereParameters> atmosBuffer,
    Texture2D<float4> transmittance, SamplerState linearClamp,
    ResourceHandle<Texture2D<float4>> cloudShadow, uint slot, float3 worldPosition)
{
    float4 observerPlanetBottom = atmosBuffer[0].observerPlanetBottom;
    float4 observerWorldTop = atmosBuffer[0].observerWorldTop;
    float3 positionKm = observerPlanetBottom.xyz + (worldPosition - observerWorldTop.xyz) * 0.001;
    float3 direction = slot == 0u ? atmosBuffer[0].sunDirectionRadius.xyz : atmosBuffer[0].moonDirectionRadius.xyz;
    float4 source = slot == 0u ? atmosBuffer[0].sunIrradianceEnabled : atmosBuffer[0].moonIrradianceEnabled;

    float4 cloudOptics = atmosBuffer[0].cloudOptics;
    float4 cloudLayer = atmosBuffer[0].cloudLayer;
    bool cloudsActive = cloudOptics.w > 0.5 && cloudLayer.z > 0.0 && cloudLayer.w > 0.0 && cloudOptics.x > 0.0;
    float cloudT = 1.0;
    if (cloudsActive) {
        if (cloudShadow.index != 0xffffffffu) {
            float shadowMask = atmosBuffer[0].cloudShadowBudget.z;
            if ((uint(shadowMask) & (1u << slot)) != 0u) {
                float4 centre = atmosBuffer[0].cloudShadowCentre;
                float3 anchor = slot == 0u ? centre.xyz : atmosBuffer[0].cloudShadowMoonAnchor.xyz;
                float nearExt = atmosBuffer[0].cloudShadowNearExtensionKm[slot];
                let projection = Metallic.Clouds::CloudShadowProjection::forLight(anchor, direction, centre.w, nearExt);
                float3 receiver = projection.project(positionKm);
                float farKm = projection.farDepthKm();
                if (!any(receiver.xy < 0.0f) && !any(receiver.xy > 1.0f) && receiver.z >= 0.0f && receiver.z <= farKm) {
                    SamplerHandle cloudSampler = SamplerHandle(atmosBuffer[0].cloudShapeResources.w);
                    float4 column = Metallic.Clouds::sampleShadowColumn(cloudSampler, resolveUniform(cloudShadow), receiver.xy, slot);
                    if (column.w <= 0.0f) {
                        cloudT = Metallic.Clouds::receiverTransmittance(column.xyz, receiver.z);
                    }
                }
            }
        }
    }

    bool aboveAtmosphere = false;
    float3 trans = Metallic.Atmosphere::transmittanceToSourceSampled(
        observerPlanetBottom.w, observerWorldTop.w, transmittance, linearClamp, positionKm, direction, aboveAtmosphere);
    return Metallic.Atmosphere::spectralToWorking(source.xyz * source.w * trans) * cloudT;
}
#else
public float3 physicalCelestialIrradianceSampled(GPUAtmosphereParameters atmosphere,
    Texture2D<float4> transmittance, SamplerState linearClamp,
    ResourceHandle<Texture2D<float4>> cloudShadow, uint slot, float3 worldPosition)
{
    float4 observerPlanetBottom = atmosphere.observerPlanetBottom;
    float4 observerWorldTop = atmosphere.observerWorldTop;
    float3 positionKm = observerPlanetBottom.xyz + (worldPosition - observerWorldTop.xyz) * 0.001;
    float3 direction = slot == 0u ? atmosphere.sunDirectionRadius.xyz : atmosphere.moonDirectionRadius.xyz;
    float4 source = slot == 0u ? atmosphere.sunIrradianceEnabled : atmosphere.moonIrradianceEnabled;

    float4 cloudOptics = atmosphere.cloudOptics;
    float4 cloudLayer = atmosphere.cloudLayer;
    bool cloudsActive = cloudOptics.w > 0.5 && cloudLayer.z > 0.0 && cloudLayer.w > 0.0 && cloudOptics.x > 0.0;
    float cloudT = 1.0;
    if (cloudsActive) {
        bool hitCloudMap = false;
        if (cloudShadow.index != 0xffffffffu) {
            float shadowMask = atmosphere.cloudShadowBudget.z;
            if ((uint(shadowMask) & (1u << slot)) != 0u) {
                float4 centre = atmosphere.cloudShadowCentre;
                float3 anchor = slot == 0u ? centre.xyz : atmosphere.cloudShadowMoonAnchor.xyz;
                float nearExt = atmosphere.cloudShadowNearExtensionKm[slot];
                let projection = Metallic.Clouds::CloudShadowProjection::forLight(anchor, direction, centre.w, nearExt);
                float3 receiver = projection.project(positionKm);
                float farKm = projection.farDepthKm();
                if (!any(receiver.xy < 0.0f) && !any(receiver.xy > 1.0f) && receiver.z >= 0.0f && receiver.z <= farKm) {
                    SamplerHandle cloudSampler = SamplerHandle(atmosphere.cloudShapeResources.w);
                    float4 column = Metallic.Clouds::sampleShadowColumn(cloudSampler, resolveUniform(cloudShadow), receiver.xy, slot);
                    if (column.w <= 0.0f) {
                        cloudT = Metallic.Clouds::receiverTransmittance(column.xyz, receiver.z);
                        hitCloudMap = true;
                    }
                }
            }
        }
        if (!hitCloudMap) {
            cloudT = Metallic.Clouds::transmittance(atmosphere, positionKm, direction);
        }
    }

    bool aboveAtmosphere = false;
    float3 trans = Metallic.Atmosphere::transmittanceToSourceSampled(
        observerPlanetBottom.w, observerWorldTop.w, transmittance, linearClamp, positionKm, direction, aboveAtmosphere);
    if (aboveAtmosphere) {
        trans = Metallic.Atmosphere::integrateTransmittance(atmosphere, positionKm, direction);
    }
    return Metallic.Atmosphere::spectralToWorking(source.xyz * source.w * trans) * cloudT;
}
#endif

public PunctualLightSample sampleCelestialLightAtPosition(StructuredBuffer<GPUCelestialLight> lights,
    uint slot, float3 worldPosition, SamplerState linearClamp)
{
    PunctualLightSample result = sampleCelestialLight(lights, slot);
#if !METALLIC_PHYSICAL_ATMOSPHERE
    return result;
#else
    if (!any(result.illuminance > 0.0)) { return result; }
#if SHARC_UPDATE
    let resources = getSceneResourceParameters().environment;
#else
    let resources = getSceneResourceParameterField<EnvironmentResourceParameters>(kSceneEnvironmentOffset);
#endif
#if METALLIC_DEFERRED_FAST_PATH
    if (resources.transmittance.index != 0xffffffffu && resources.atmosphereParameters.index != 0xffffffffu) {
        let atmosBuffer = resolveBuffer<StructuredBuffer<GPUAtmosphereParameters>>(resources.atmosphereParameters);
        uint count, stride;
        atmosBuffer.GetDimensions(count, stride);
        if (count != 0u && atmosBuffer[0].settings.y > 0.5) {
            result.illuminance = physicalCelestialIrradianceSampled(atmosBuffer, resolveUniform(resources.transmittance),
                linearClamp, resources.cloudShadow, slot, worldPosition);
        }
    }
#else
    // Load atmosphere parameters once inside loadPhysicalAtmosphere so the
    // optional buffer handle does not stay live across downstream branches
    // (avoids speculative uniform-load hoisting on absent sentinel 0xffffffffu).
    GPUAtmosphereParameters atmosphere;
    if (resources.transmittance.index != 0xffffffffu && loadPhysicalAtmosphere(resources, atmosphere)) {
        result.illuminance = physicalCelestialIrradianceSampled(atmosphere, resolveUniform(resources.transmittance),
            linearClamp, resources.cloudShadow, slot, worldPosition);
    }
#endif
    return result;
#endif
}

public PunctualLightSample sampleCelestialLightAtPosition(StructuredBuffer<GPUCelestialLight> lights,
    uint slot, float3 worldPosition)
{
    PunctualLightSample result = sampleCelestialLight(lights, slot);
#if !METALLIC_PHYSICAL_ATMOSPHERE
    return result;
#else
    if (!any(result.illuminance > 0.0)) { return result; }
    GPUAtmosphereParameters atmosphere;
#if SHARC_UPDATE
    let resources = getSceneResourceParameters().environment;
#else
    let resources = getSceneResourceParameterField<EnvironmentResourceParameters>(kSceneEnvironmentOffset);
#endif
    if (resources.transmittance.index != 0xffffffffu && loadPhysicalAtmosphere(resources, atmosphere)) {
        result.illuminance = physicalCelestialIrradiance(atmosphere, resolveUniform(resources.transmittance),
            resources.cloudShadow, slot, worldPosition);
    }
    return result;
#endif
}

public float3 physicalVisibleEnvironment<TShadow : Metallic.Atmosphere::IAtmosphereLightShadow>(
    EnvironmentResourceParameters resources, float3 direction, float3 primaryWorldOrigin, TShadow shadow,
    bool includeViewCloudMedium = true)
{
#if !METALLIC_PHYSICAL_ATMOSPHERE
    return float3(0.0);
#else
    GPUAtmosphereParameters atmosphere;
    if (resources.skyView.index == 0xffffffffu || resources.transmittance.index == 0xffffffffu ||
        !loadPhysicalAtmosphere(resources, atmosphere)) { return float3(0.0); }
    // The independent view pass applies its line-of-sight transmittance to both celestial disks.
    GPUAtmosphereParameters diskAtmosphere = atmosphere;
    if (!includeViewCloudMedium) { diskAtmosphere.cloudOptics.w = 0.0; }
    if (any(primaryWorldOrigin != atmosphere.observerWorldTop.xyz)) {
        if (resources.multiScattering.index == 0xffffffffu) { return float3(0.0); }
        float3 positionKm = Metallic.Atmosphere::worldToAtmosphereKm(atmosphere, primaryWorldOrigin);
        let integrated = Metallic.Atmosphere::integrateEnvironment(atmosphere, resolveUniform(resources.transmittance),
            resolveUniform(resources.multiScattering), positionKm, direction, 1e9, true, shadow, 0.0, includeViewCloudMedium);
        return max(Metallic.Atmosphere::spectralToWorking(integrated.radiance), 0.0) +
            Metallic.Atmosphere::visibleSourceDisks(diskAtmosphere, resolveUniform(resources.transmittance), positionKm, direction);
    }
    return Metallic.Atmosphere::visibleSky(diskAtmosphere, resolveUniform(resources.skyView),
        resolveUniform(resources.transmittance), direction, true);
#endif
}

public float3 physicalVisibleEnvironment(EnvironmentResourceParameters resources, float3 direction, float3 primaryWorldOrigin,
    bool includeViewCloudMedium = true)
{
    return physicalVisibleEnvironment(resources, direction, primaryWorldOrigin,
        Metallic.Atmosphere::UnshadowedAtmosphere(), includeViewCloudMedium);
}

public bool physicalEnvironmentEnabled(EnvironmentResourceParameters resources)
{
#if !METALLIC_PHYSICAL_ATMOSPHERE
    return false;
#else
    if (resources.atmosphereParameters.index == 0xffffffffu) { return false; }
    let buffer = resolveBuffer<StructuredBuffer<GPUAtmosphereParameters>>(resources.atmosphereParameters);
    uint count, stride;
    buffer.GetDimensions(count, stride);
    return count != 0u && buffer[0].settings.y > 0.5;
#endif
}

public float physicalNrdInversePreExposure(EnvironmentResourceParameters resources)
{
    GPUAtmosphereParameters atmosphere;
    if (!loadPhysicalAtmosphere(resources, atmosphere)) { return 1.0; }
    float3 spectrum = max(atmosphere.sunIrradianceEnabled.xyz, 0.0) * atmosphere.sunIrradianceEnabled.w +
        max(atmosphere.moonIrradianceEnabled.xyz, 0.0) * atmosphere.moonIrradianceEnabled.w;
    // Absolute transform coefficients bound every attenuated three-band
    // spectrum, including cases where extinction removes a negative RGB term.
    float3 irradianceBound =
        abs(WorkingColor::toLinearRec709(Metallic.Atmosphere::spectralToWorking(float3(1.0, 0.0, 0.0)))) * spectrum.x +
        abs(WorkingColor::toLinearRec709(Metallic.Atmosphere::spectralToWorking(float3(0.0, 1.0, 0.0)))) * spectrum.y +
        abs(WorkingColor::toLinearRec709(Metallic.Atmosphere::spectralToWorking(float3(0.0, 0.0, 1.0)))) * spectrum.z;
    float peakIrradiance = max(irradianceBound.x, max(irradianceBound.y, irradianceBound.z));
    // SceneRTXDI.evaluateDeltaLight uses a normalized power lobe with exponent
    // <=128, so nDotL * (power+2)/(2*pi) * pow(nDotH,power) <=130/(2*pi).
    // RELAX also stores second moments in FP16; External/NRD/README.md's HDR
    // guidance recommends RGB <=250. A target of 64 leaves fourfold radiance
    // headroom, keeping its square below 65504. Update this bound with the BRDF.
    const float peakBsdf = 130.0 / (2.0 * 3.14159265358979323846);
    return max(1.0, peakIrradiance * peakBsdf / 64.0);
}

public Metallic.Atmosphere::AtmosphereSegment physicalAerialSegment<TShadow : Metallic.Atmosphere::IAtmosphereLightShadow>(
    EnvironmentResourceParameters resources, ResourceHandle<Texture3D<float4>> aerialVolume, SamplerHandle aerialSampler,
    float3 worldEndpoint, float3 primaryWorldOrigin, TShadow shadow, bool includeViewCloudMedium = true)
{
    Metallic.Atmosphere::AtmosphereSegment result;
    result.radiance = float3(0.0);
    result.transmittance = float3(1.0);
#if !METALLIC_PHYSICAL_ATMOSPHERE
    return result;
#elif METALLIC_DEFERRED_FAST_PATH
    if (resources.atmosphereParameters.index == 0xffffffffu) { return result; }
    let atmosBuffer = resolveBuffer<StructuredBuffer<GPUAtmosphereParameters>>(resources.atmosphereParameters);
    uint atmosCount, atmosStride;
    atmosBuffer.GetDimensions(atmosCount, atmosStride);
    if (atmosCount == 0u) { return result; }
    float4 settings = atmosBuffer[0].settings;
    if (settings.y <= 0.5) { return result; }
    float4 observerWorldTop = atmosBuffer[0].observerWorldTop;
    float3 deltaKm = (worldEndpoint - primaryWorldOrigin) * 0.001;
    float distanceKm = length(deltaKm);
    if (distanceKm < 1e-7 || distanceKm <= settings.z) { return result; }
    float4 observerPlanetBottom = atmosBuffer[0].observerPlanetBottom;
    // Fast-path contract: perspective camera matching observerWorldTop, scene bounds strictly inside
    // maxAerialDistanceKm, and 3D aerialPerspective volume + sampler bound.
    return Metallic.Atmosphere::aerialPerspectiveVolume(observerPlanetBottom, observerWorldTop, settings,
        resolveUniform(aerialVolume), resolveUniform(aerialSampler), worldEndpoint);
#else
    // Load atmosphere parameters once inside loadPhysicalAtmosphere so the
    // optional buffer handle does not stay live across downstream branches
    // (avoids speculative uniform-load hoisting on absent sentinel 0xffffffffu).
    GPUAtmosphereParameters atmosphere;
    if (!loadPhysicalAtmosphere(resources, atmosphere)) { return result; }
    float4 settings = atmosphere.settings;
    float4 observerWorldTop = atmosphere.observerWorldTop;
    float3 deltaKm = (worldEndpoint - primaryWorldOrigin) * 0.001;
    float distanceKm = length(deltaKm);
    if (distanceKm < 1e-7 || distanceKm <= settings.z) { return result; }
    float4 observerPlanetBottom = atmosphere.observerPlanetBottom;
    bool differentOrigin = any(primaryWorldOrigin != observerWorldTop.xyz);
    if ((differentOrigin || distanceKm > settings.x) && resources.transmittance.index != 0xffffffffu &&
        resources.multiScattering.index != 0xffffffffu) {
        return Metallic.Atmosphere::integrateAerialPerspective(atmosphere, resolveUniform(resources.transmittance),
            resolveUniform(resources.multiScattering), Metallic.Atmosphere::worldToAtmosphereKm(atmosphere, primaryWorldOrigin),
            deltaKm / distanceKm, distanceKm - settings.z, shadow, includeViewCloudMedium);
    }
    if (aerialVolume.index != 0xffffffffu && aerialSampler.index != 0xffffffffu) {
        return Metallic.Atmosphere::aerialPerspectiveVolume(observerPlanetBottom, observerWorldTop, settings,
            resolveUniform(aerialVolume), resolveUniform(aerialSampler), worldEndpoint);
    }
    if (resources.aerialPerspective.index == 0xffffffffu) { return result; }
    let buffer = resolveBuffer<StructuredBuffer<float4>>(resources.aerialPerspective);
    uint count, stride;
    buffer.GetDimensions(count, stride);
    if (count < 32u * 32u * 32u * 2u) { return result; }
    BufferSpan<float4> span = {resources.aerialPerspective, 0u, count};
    return Metallic.Atmosphere::aerialPerspective(observerPlanetBottom, observerWorldTop, settings, span, worldEndpoint);
#endif
}

public Metallic.Atmosphere::AtmosphereSegment physicalAerialSegment(
    EnvironmentResourceParameters resources, ResourceHandle<Texture3D<float4>> aerialVolume, SamplerHandle aerialSampler,
    float3 worldEndpoint, float3 primaryWorldOrigin)
{
    return physicalAerialSegment(resources, aerialVolume, aerialSampler, worldEndpoint, primaryWorldOrigin,
        Metallic.Atmosphere::UnshadowedAtmosphere(), true);
}

public Metallic.Atmosphere::AtmosphereSegment physicalAerialSegment<TShadow : Metallic.Atmosphere::IAtmosphereLightShadow>(
    EnvironmentResourceParameters resources, float3 worldEndpoint, float3 primaryWorldOrigin, TShadow shadow,
    bool includeViewCloudMedium = true)
{
    return physicalAerialSegment(resources, ResourceHandle<Texture3D<float4>>(0xffffffffu), SamplerHandle(0xffffffffu),
        worldEndpoint, primaryWorldOrigin, shadow, includeViewCloudMedium);
}

public Metallic.Atmosphere::AtmosphereSegment physicalAerialSegment(EnvironmentResourceParameters resources,
    float3 worldEndpoint, float3 primaryWorldOrigin)
{
    return physicalAerialSegment(resources, worldEndpoint, primaryWorldOrigin, Metallic.Atmosphere::UnshadowedAtmosphere());
}

public float3 applyPrimaryAerialPerspective(float3 radiance, float3 worldEndpoint, float3 primaryWorldOrigin)
{
    let resources = getSceneResourceParameterField<EnvironmentResourceParameters>(kSceneEnvironmentOffset);
    let segment = physicalAerialSegment(resources, worldEndpoint, primaryWorldOrigin);
    return segment.transmittance * radiance + segment.radiance;
}
} // namespace Metallic.Lighting
