#language slang 2026
module VisibilityBufferLighting;

import WorkingColor;
import Core;
using Metallic;
import Lighting;
using Metallic.Lighting;
import OpenPBRSurface;
import SceneSurface;
import TerrainVirtualTexture;
import ScenePathTypes;
import ScenePathMath;
import SceneSurfaceMaterial;
import Material;
import MaterialProgram;
import OpenPBR;
import OpenPBRClosure;
import OpenPBRMaterialParameters;
import SurfaceLighting;
import VirtualShadowMapCommon;
import VirtualShadowMapWorld;
import ClusteredSurfaceLighting;
import RectLightLTC;
#include "../../Source/Runtime/Render/Shadow/VirtualShadowMapLights.h"
using Metallic.SceneOpenPBR;
using Metallic.SceneSurface;
using Metallic.ScenePath;
using Metallic.Material;
using Metallic.OpenPBR;
using Metallic.Lighting;

#ifndef METALLIC_DEFERRED_LUMEN_RECEIVERS
#define METALLIC_DEFERRED_LUMEN_RECEIVERS 0
#endif
#ifndef METALLIC_DEFERRED_SUBSURFACE_BUFFERS
#define METALLIC_DEFERRED_SUBSURFACE_BUFFERS 0
#endif
#if METALLIC_DEFERRED_LUMEN_RECEIVERS
import LumenProbeMath;
#endif

namespace Metallic.VisibilityLighting
{

#ifndef MATERIAL_CLASS
#define MATERIAL_CLASS -1
#endif

#ifndef METALLIC_DEFERRED_FAST_PATH
#define METALLIC_DEFERRED_FAST_PATH 0
#endif

#ifndef METALLIC_PROGRAM_HAS_COAT
#if (defined(METALLIC_OPENPBR_CUSTOM_LAYERS) && METALLIC_OPENPBR_CUSTOM_LAYERS) || (!defined(METALLIC_OPENPBR_CUSTOM_LAYERS) && METALLIC_CUSTOM_MATERIALS)
#define METALLIC_PROGRAM_HAS_COAT 1
#else
#define METALLIC_PROGRAM_HAS_COAT 0
#endif
#endif

#ifndef METALLIC_PROGRAM_HAS_FUZZ
#if (defined(METALLIC_OPENPBR_CUSTOM_LAYERS) && METALLIC_OPENPBR_CUSTOM_LAYERS) || (!defined(METALLIC_OPENPBR_CUSTOM_LAYERS) && METALLIC_CUSTOM_MATERIALS)
#define METALLIC_PROGRAM_HAS_FUZZ 1
#else
#define METALLIC_PROGRAM_HAS_FUZZ 0
#endif
#endif

#ifndef METALLIC_PROGRAM_HAS_SSS
#define METALLIC_PROGRAM_HAS_SSS METALLIC_CUSTOM_MATERIALS
#endif

#ifndef METALLIC_PROGRAM_HAS_ANISO
#define METALLIC_PROGRAM_HAS_ANISO METALLIC_CUSTOM_MATERIALS
#endif

#ifndef METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES
#if METALLIC_REALTIME_DEFERRED && METALLIC_CUSTOM_MATERIALS && !METALLIC_DEFERRED_FAST_PATH
#define METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES 1
#else
#define METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES 0
#endif
#endif

#ifndef METALLIC_PROGRAM_HAS_NUMERICAL_ENV
#if !METALLIC_CUSTOM_MATERIALS
#define METALLIC_PROGRAM_HAS_NUMERICAL_ENV 0
#elif defined(MATERIAL_CLOSURE_FAMILY) && MATERIAL_CLOSURE_FAMILY == 0
#define METALLIC_PROGRAM_HAS_NUMERICAL_ENV (METALLIC_PROGRAM_HAS_COAT || METALLIC_PROGRAM_HAS_FUZZ || METALLIC_PROGRAM_HAS_ANISO || METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES)
#else
#define METALLIC_PROGRAM_HAS_NUMERICAL_ENV 1
#endif
#endif

public static const bool kExportLumenReceivers = METALLIC_DEFERRED_LUMEN_RECEIVERS != 0;
public static const bool kExportSubsurfaceBuffers = METALLIC_DEFERRED_SUBSURFACE_BUFFERS != 0;

public struct DeferredLumenReceiver
{
    public float4 positionAndDepth;
    public float3 normal;
    public float3 diffuse;
#if METALLIC_DEFERRED_LUMEN_AO_ALBEDO
    public float3 diffuseAlbedo;
#endif
#if METALLIC_DEFERRED_LUMEN_SPECULAR
    public float4 specularAndRoughness;
#endif
#if METALLIC_DEFERRED_SUBSURFACE_BUFFERS
    public float4 subsurfaceDiffuseAndRadius;
    public float4 subsurfaceNormalAndDepth;
#endif
};

[ForceInline]
float3 lumenReceiverDiffuse(float3 diffuseColor, float materialAO)
{
#if METALLIC_DEFERRED_LUMEN_RECEIVERS
    return diffuseColor * Metallic.Lumen::lumenDistantIlluminationRescale(diffuseColor) * materialAO;
#else
    return diffuseColor * materialAO;
#endif
}

#ifndef METALLIC_DEFERRED_RUNTIME_PRECISION
#define METALLIC_DEFERRED_RUNTIME_PRECISION 0
#endif
#if METALLIC_DEFERRED_RUNTIME_PRECISION && METALLIC_WORKING_SPACE_ACESCG
public typedef float DeferredWeight;
public typedef float3 DeferredColor;
public typedef float DeferredInput;
#else
#ifndef METALLIC_DEFERRED_FP16
#define METALLIC_DEFERRED_FP16 1
#endif
#if METALLIC_DEFERRED_FP16
public typedef half DeferredWeight;
public typedef Metallic.WorkingColor::BoundedEnergyColor DeferredColor;
public typedef Metallic.WorkingColor::BoundedEnergyInput DeferredInput;
#else
// FP32 reference for precision regressions; the same shading algorithm.
public typedef float DeferredWeight;
public typedef float3 DeferredColor;
public typedef float DeferredInput;
#endif
#endif

#if METALLIC_DEFERRED_RUNTIME_PRECISION && METALLIC_WORKING_SPACE_ACESCG
[SpecializationConstant]
public const bool kDeferredUseFP16Precision = false;

float deferredPrecisionRoundTrip(float x, bool useFP16Precision)
{
    if (useFP16Precision) {
        return unpackHalf2x16ToFloat(packHalf2x16(float2(x, 0.0f))).x;
    }
    return x;
}
#endif

#define gEnvironmentIrradianceSH resolveBuffer<StructuredBuffer<float4>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneEnvironmentIrradianceSHOffset))


#define gRealtimeShadow resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneShadowVisibilityOffset))
#define gRealtimeShadowParameters resolveBuffer<StructuredBuffer<ShadowParameters>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneShadowParametersOffset))
#define gRealtimeMoonShadow resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneMoonShadowVisibilityOffset))
#define gRealtimeMoonShadowParameters resolveBuffer<StructuredBuffer<ShadowParameters>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneMoonShadowParametersOffset))
#define gEnvironmentSpecular resolveBuffer<StructuredBuffer<float4>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kScenePreviousEnvironmentIrradianceSHOffset))

public float3 realtimeEnvironmentSpecular(float3 direction, float roughness, ScenePathTracePush push)
{
    float3 local = environmentLocalDirectionToWorld(direction, -push.environmentRotationRadians);
    float level = saturate(roughness) * float(kEnvironmentFilterLayers - 1u);
    uint lo = uint(floor(level)), hi = min(lo + 1u, kEnvironmentFilterLayers - 1u);
    let textureHandle = getSceneResourceParameterField<ResourceHandle<Texture2DArray<float4>>>(kSceneEnvironmentSpecularTextureOffset);
    if (textureHandle.index != 0xffffffffu) {
        let source = resolveUniform(textureHandle);
        let samplerState = resolveUniform(getSceneResourceParameterField<SamplerHandle>(kSceneEnvironmentSpecularSamplerOffset));
        float2 uv = environmentFilterUv(local);
        // Mirror reflections retain the original HDRI, including its full HDR range.
        float3 a = lo == 0u ? environmentIndirectRadiance(direction, push)
            : environmentFilterLayer(source, samplerState, uv, lo) * push.environmentIntensity;
        float3 b = environmentFilterLayer(source, samplerState, uv, hi) * push.environmentIntensity;
        return lerp(a, b, frac(level));
    }
    // RGBA32F linear filtering is optional on Vulkan devices.
    // Retain the original HDRI resolution for mirror reflections.
    float3 a = lo == 0u ? environmentIndirectRadiance(direction, push)
        : environmentFilterLayer(gEnvironmentSpecular, local, lo) * push.environmentIntensity;
    float3 b = environmentFilterLayer(gEnvironmentSpecular, local, hi) * push.environmentIntensity;
    return lerp(a, b, frac(level));
}

public float3 environmentDiffuseIrradiance(float3 normal, ScenePathTracePush push)
{
    if (push.environmentMode == kEnvironmentModeDisabled || push.environmentIntensity <= 0.0) { return float3(0.0); }
    float3 localNormal = environmentLocalDirectionToWorld(normal, -push.environmentRotationRadians);
    SH::IrradianceL2RGB environment = SH::loadIrradianceL2RGB(gEnvironmentIrradianceSH);
    float3 irradiance = environment.evaluate(localNormal);
    return max(irradiance, float3(0.0)) * push.environmentIntensity;
}

public void environmentDiffuseIrradiancePair(float3 normal, ScenePathTracePush push, out float3 irrN, out float3 irrOpp)
{
    if (push.environmentMode == kEnvironmentModeDisabled || push.environmentIntensity <= 0.0) {
        irrN = float3(0.0);
        irrOpp = float3(0.0);
        return;
    }
    float3 localNormal = environmentLocalDirectionToWorld(normal, -push.environmentRotationRadians);
    SH::IrradianceL2RGB environment = SH::loadIrradianceL2RGB(gEnvironmentIrradianceSH);
    irrN = max(environment.evaluate(localNormal), float3(0.0)) * push.environmentIntensity;
    irrOpp = max(environment.evaluate(-localNormal), float3(0.0)) * push.environmentIntensity;
}

public struct RasterLightVisibility : IClusteredLightVisibility
{
    public uint debugFlags;
    public float3 position;
    public float2 pixel;

    public float3 evaluate(SurfaceLightSample light)
    {
#if METALLIC_DEFERRED_FAST_PATH
        // Fast-path contract: debugFlags == 0, VSM multi-light table bound, celestial directional lights only.
        let table = resolveUniform(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneVirtualShadowLightsOffset));
        uint headerCount = table.Load(4u);
        uint index = light.source & ~kCelestialSourceBit;
        if (index >= headerCount) { return float3(1); }
        uint entryOffset = 64u + index * 64u;
        if (table.Load(entryOffset + 28u) != 1u) { return float3(1); }
        uint baseLayer = table.Load(entryOffset + 8u);
        let shadows = resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2DArray<float>>>(kSceneVirtualShadowsOffset));
        return float3(shadows.Load(int4(uint2(pixel), baseLayer, 0)));
#else
        if ((debugFlags & kOpenPBRDebugDisableShadows) != 0u) { return float3(1); }
        let tableHandle = getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneVirtualShadowLightsOffset);
        if (tableHandle.index != 0xffffffffu) {
            let table = resolveUniform(tableHandle);
            // A connected multi-light publication owns this domain, including
            // explicit disabled/budget-rejected entries; legacy pins are ignored.
            // VirtualShadowMapLightsHeader::count is at byte offset 4.
            uint headerCount = table.Load(4u);
            uint index = (light.source & kCelestialSourceBit) != 0u
                ? light.source & ~kCelestialSourceBit : light.source + kCelestialLightCount;
            if (index >= headerCount) { return float3(1); }
            uint entryOffset = 64u + index * 64u;
            // VirtualShadowMapLightEntry::status is at byte offset 28.
            if (table.Load(entryOffset + 28u) != 1u) { return float3(1); }
            // VirtualShadowMapLightEntry::kind (offset 4) and baseLayer (offset 8).
            uint2 kindAndBaseLayer = table.Load2(entryOffset + 4u);
            uint face = 0u;
            // VirtualShadowMapLightsHeader::reserved[0] is at byte offset 56; positionRange[0..2] at entryOffset + 32.
            if (kindAndBaseLayer.x == 2u && (table.Load(56u) & 1u) == 0u) {
                float3 lightPosition = asfloat(table.Load3(entryOffset + 32u));
                face = Metallic.Shadow::virtualShadowMapPointFace(position - lightPosition);
            }
            let shadows = resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2DArray<float>>>(kSceneVirtualShadowsOffset));
            return float3(shadows.Load(int4(uint2(pixel), kindAndBaseLayer.y + face, 0)));
        }
        ShadowParameters shadow = gRealtimeShadowParameters[0];
        if (shadow.control.x != 0u && light.source == shadow.control.z) {
            float encoded = gRealtimeShadow.Load(int3(uint2(pixel), 0));
            return float3(encoded * encoded);
        }
        if (light.source == celestialSourceIdentity(1u)) {
            ShadowParameters moon = gRealtimeMoonShadowParameters[0];
            if (moon.control.x != 0u && moon.control.z == celestialSourceIdentity(1u)) {
                float encoded = gRealtimeMoonShadow.Load(int3(uint2(pixel), 0));
                return float3(encoded * encoded);
            }
        }
        return float3(1);
#endif
    }
};

[ForceInline]
internal float3 evaluateDeferredDiffuse(
    DeferredWeight diffuseWeight, DeferredColor baseColor, DeferredColor specularWeight,
    float occlusion, float3 normal, ScenePathTracePush push,
    bool replaceDiffuse, bool useEnvironmentDiffuse, inout DeferredLumenReceiver receiver)
{
    DeferredColor diffuseColor = baseColor * diffuseWeight * (DeferredColor(1.0) - specularWeight);
    if (replaceDiffuse) {
        receiver.diffuse = lumenReceiverDiffuse(float3(diffuseColor), occlusion);
#if METALLIC_DEFERRED_LUMEN_AO_ALBEDO
        receiver.diffuseAlbedo = float3(diffuseColor);
#endif
    }
    return useEnvironmentDiffuse ? (environmentDiffuseIrradiance(normal, push) / kPi * float3(diffuseColor)) : float3(0.0);
}

[ForceInline]
public float3 shadeSceneVisibilitySurface<TProgram : ISceneSurfaceMaterialProgram>(inout Material<TProgram> program, Ray ray, HitInfo hit, RayCone cone,
    float2 samplePixel, ScenePathTracePush push, inout uint seed, inout DeferredLumenReceiver receiver, int fixedMetalness,
    bool opaquePrimary, bool useRectLights)
{
    // Aerial perspective and shadow-debug overrides are applied in the dedicated
    // VisibilityBufferAerialComposite pass so material shading variants do not
    // inline atmospheric raymarch fallbacks.
    let evaluated = program.evaluate(sceneSurfaceMaterialContextForRay(hit, cone, ray.direction, false),
        sceneMaterialInstanceRef(hit.materialIndex));
    program.program.applyEvaluatedFrame(hit);
    seed = program.program.evaluatedSeed();
    SceneSurfaceSummary summary = program.program.surfaceSummary();
    if (summary.unlit) { return summary.baseColor; }
    float3 viewDirection = -ray.direction;
    RasterLightVisibility visibility;
    visibility.debugFlags = push.debugFlags;
    visibility.position = hit.position;
    visibility.pixel = samplePixel;
    var lights = makeClusteredSurfaceLights(visibility, hit, viewDirection, samplePixel, push, summary, useRectLights);
    SurfaceSamplingContext sampling;
    sampling.throughput = float3(1);
    sampling.wavelengths = OpenPBRBaseRGBWavelengthsNm;
    sampling.exteriorIor = OpenPBRVacuumIor;
#if METALLIC_CUSTOM_MATERIALS && (METALLIC_PROGRAM_HAS_SSS || METALLIC_PROGRAM_HAS_NUMERICAL_ENV)
#if METALLIC_PROGRAM_HAS_SSS
    const bool splitSubsurface = kExportSubsurfaceBuffers && (summary.subsurfaceWeight > 0.0) &&
        (summary.subsurfaceRadius > 0.05) && !summary.numericalEnvironment;
    float3 sssDiffuseAccum = float3(0.0);
#endif
    float3 radiance = float3(0.0);
#if METALLIC_DEFERRED_SUBSURFACE_BUFFERS && METALLIC_PROGRAM_HAS_SSS && !METALLIC_DEFERRED_FAST_PATH
    if (splitSubsurface) {
        bool preparedReady = false;
        TProgram.Closure.Prepared prepared = {};
        radiance = max(evaluated.emission, float3(0.0));
        uint lightCount = lights.count();
        [loop]
        for (uint li = 0u; li < lightCount; ++li) {
            SurfaceLightSample light = lights.sample(li);
            if (light.integrated) {
                sssDiffuseAccum += max(light.integratedDiffuse, float3(0.0));
                radiance += max(light.integratedRadiance - light.integratedDiffuse, float3(0.0));
                continue;
            }
            if (light.inverseSourcePdf <= 0.0) { continue; }
            float3 vis = lights.visibility(light);
            float3 lightFactor = light.illuminance * vis * light.inverseSourcePdf;
            float NoL = dot(hit.normal, light.direction);
            float lambert = max(NoL, 0.0);
            float3 totalDirect = float3(0.0);
            float3 lambertDiffuse = float3(0.0);
            if (NoL > 0.0 || summary.transmissionWeight > 0.0) {
                if (!preparedReady) {
                    prepared = evaluated.closure.prepare(viewDirection, TransportMode.Radiance, sampling);
                    preparedReady = true;
                }
                totalDirect = max(prepared.evalProjected(light.direction), float3(0.0)) * lightFactor;
                lambertDiffuse = min(totalDirect, (lambert / kPi) * summary.diffuseColor *
                    (float3(1.0) - summary.dielectricReflectance) * lightFactor);
            }
            float3 wrapRGB = evaluateSkinChromaticWrap(NoL, summary.subsurfaceRadius, summary.subsurfaceColor);
            float3 wrapDelta = (wrapRGB - float3(lambert)) * summary.subsurfaceWeight * (summary.diffuseColor / kPi);
            float backScatter = pow(saturate(dot(viewDirection, -light.direction + hit.normal * 0.45)), 3.0) * saturate(0.45 - NoL);
            float3 translucency = summary.subsurfaceColor * summary.diffuseColor *
                (summary.subsurfaceWeight * saturate(summary.subsurfaceRadius) * backScatter * 0.30);
            sssDiffuseAccum += max(lambertDiffuse + (wrapDelta + translucency) * lightFactor, float3(0.0));
            radiance += max(totalDirect - lambertDiffuse, float3(0.0));
        }
    } else
#endif
    {
        let shaded = shadeEvaluatedSurface(evaluated, viewDirection, TransportMode.Radiance, sampling, lights);
        radiance = shaded.radiance;
#if METALLIC_PROGRAM_HAS_SSS && !METALLIC_DEFERRED_FAST_PATH
        if (summary.subsurfaceWeight > 0.0 && (push.debugFlags & kOpenPBRDebugDisableDirectLighting) == 0u) {
            // RectLights already applied skin chromatic wrap inside evaluateRectLightLTC;
            // disable RectLight sampling here so we only loop over punctual/celestial lights.
            lights.useRectLights = false;
            uint punctualCount = lights.count();
            [loop]
            for (uint li = 0u; li < punctualCount; ++li) {
                SurfaceLightSample light = lights.sample(li);
                if (light.integrated || light.inverseSourcePdf <= 0.0) { continue; }
                float NoL = dot(hit.normal, light.direction);
                float lambert = max(NoL, 0.0);
                float3 wrapRGB = evaluateSkinChromaticWrap(NoL, summary.subsurfaceRadius, summary.subsurfaceColor);
                float3 wrapDelta = (wrapRGB - float3(lambert)) * summary.subsurfaceWeight * (summary.diffuseColor / kPi);
                float backScatter = pow(saturate(dot(viewDirection, -light.direction + hit.normal * 0.45)), 3.0) * saturate(0.45 - NoL);
                float3 translucency = summary.subsurfaceColor * summary.diffuseColor *
                    (summary.subsurfaceWeight * saturate(summary.subsurfaceRadius) * backScatter * 0.30);
                float3 vis = lights.visibility(light);
                radiance = max(radiance + (wrapDelta + translucency) * light.illuminance * vis * light.inverseSourcePdf, float3(0.0));
            }
        }
#endif
#if METALLIC_PROGRAM_HAS_NUMERICAL_ENV
        if (summary.numericalEnvironment) {
#if METALLIC_DEFERRED_SUBSURFACE_BUFFERS
            receiver.subsurfaceDiffuseAndRadius = float4(0.0);
            receiver.subsurfaceNormalAndDepth = float4(hit.normal, cameraLinearDepth(hit.position, sceneView()));
#endif
            return radiance + sceneSurfaceEnvironment(shaded.prepared, push) * summary.occlusion;
        }
#endif
    }
#else
    let prepared = evaluated.closure.prepare(viewDirection, TransportMode.Radiance, sampling);
    float3 emission = max(prepared.surfaceEmission(evaluated.emission), float3(0));
    float3 radiance = integrateDirectLighting(prepared, lights, emission);
#endif
    const bool hasEnvironment = push.environmentMode != kEnvironmentModeDisabled && push.environmentIntensity > 0.0;
    const bool isOpaque = (MATERIAL_CLASS >= 1 && MATERIAL_CLASS <= 3) || opaquePrimary || (summary.transmissionWeight <= 0.0);
    const bool replaceDiffuse = kExportLumenReceivers && isOpaque;
#if METALLIC_DEFERRED_RETAIN_ENVIRONMENT_DIFFUSE
    const bool useEnvironmentDiffuse = hasEnvironment;
#else
    const bool useEnvironmentDiffuse = hasEnvironment && !replaceDiffuse;
#endif
    if (hasEnvironment || replaceDiffuse) {
        float3 normal = hit.normal;
        float roughness = saturate(summary.roughness);
        float3 viewDirectionWS = viewDirection;
        float NoV = saturate(dot(normal, viewDirectionWS));

        const bool isDielectric = (MATERIAL_CLASS == 1) || (fixedMetalness == 0);
        const bool isConductor = (MATERIAL_CLASS == 2) || (fixedMetalness == 1);

#if MATERIAL_CLASS == 1
        // Dielectric class compile-time specialization: conductorFraction is 0, F0 is purely dielectric reflectance.
        float3 f0 = summary.dielectricReflectance;
#elif MATERIAL_CLASS == 2
        // Conductor class compile-time specialization: conductorFraction is 1, F0 is purely baseColor.
        float3 f0 = summary.baseColor;
#else
        DeferredInput conductorFraction = DeferredInput(summary.conductorFraction);
        float3 f0 = isDielectric ? summary.dielectricReflectance :
            (isConductor ? summary.baseColor : lerp(summary.dielectricReflectance, summary.baseColor, conductorFraction));
#endif

        DeferredColor specularWeight = DeferredColor(saturate(approxSpecularIntegralGGX(f0,
            max(roughness * roughness, 0.0001), NoV)));

#if METALLIC_CUSTOM_MATERIALS && METALLIC_PROGRAM_HAS_SSS && !METALLIC_DEFERRED_FAST_PATH
        const bool skinWrapDiffuse = useEnvironmentDiffuse && (summary.subsurfaceWeight > 0.0);
        const bool evalBaseEnvDiffuse = useEnvironmentDiffuse && !skinWrapDiffuse;
        float3 cachedEnvIrrN = float3(0.0);
        bool hasCachedEnvIrrN = false;
#else
        const bool evalBaseEnvDiffuse = useEnvironmentDiffuse;
#endif
#if MATERIAL_CLASS == 1
        // Dielectric: conductorFraction is 0, surfaceTransmission is 0 (opaque).
#if METALLIC_DEFERRED_RUNTIME_PRECISION && METALLIC_WORKING_SPACE_ACESCG
        DeferredWeight diffuseWeight = deferredPrecisionRoundTrip(DeferredWeight(saturate(summary.diffuseWeight)), kDeferredUseFP16Precision);
#else
        DeferredWeight diffuseWeight = DeferredWeight(saturate(summary.diffuseWeight));
#endif
        float3 diffuse = evaluateDeferredDiffuse(diffuseWeight, DeferredColor(summary.baseColor), specularWeight,
            summary.occlusion, normal, push, replaceDiffuse, evalBaseEnvDiffuse, receiver);
#elif MATERIAL_CLASS == 2
        // Conductor: zero diffuse contribution.
        float3 diffuse = float3(0.0);
#else
        float3 diffuse = float3(0.0);
        if (!isConductor) {
            DeferredInput surfaceTransmission = DeferredInput(saturate(summary.surfaceTransmission));
#if METALLIC_DEFERRED_RUNTIME_PRECISION && METALLIC_WORKING_SPACE_ACESCG
            bool useFP16Precision = kDeferredUseFP16Precision;
            DeferredWeight diffuseWeight = deferredPrecisionRoundTrip(DeferredWeight(saturate(summary.diffuseWeight)), useFP16Precision) *
                (DeferredWeight(1.0) - conductorFraction) * (isOpaque ? DeferredWeight(1.0) : (DeferredWeight(1.0) - surfaceTransmission));
            diffuseWeight = deferredPrecisionRoundTrip(diffuseWeight, useFP16Precision);
#else
            DeferredWeight diffuseWeight = DeferredWeight(saturate(summary.diffuseWeight)) *
                (DeferredWeight(1.0) - conductorFraction) * (isOpaque ? DeferredWeight(1.0) : (DeferredWeight(1.0) - surfaceTransmission));
#endif
            diffuse = evaluateDeferredDiffuse(diffuseWeight, DeferredColor(summary.baseColor), specularWeight,
                summary.occlusion, normal, push, replaceDiffuse, evalBaseEnvDiffuse, receiver);
        }
#endif
#if METALLIC_CUSTOM_MATERIALS && METALLIC_PROGRAM_HAS_SSS && !METALLIC_DEFERRED_FAST_PATH
        if (skinWrapDiffuse) {
            float3 irrN;
            float3 irrOpp;
            environmentDiffuseIrradiancePair(normal, push, irrN, irrOpp);
            cachedEnvIrrN = irrN;
            hasCachedEnvIrrN = true;
            float3 irrAvg = 0.5 * (irrN + irrOpp);
            float3 wrapBlend = clamp(summary.subsurfaceRadius, 0.0, 2.0) * float3(0.32, 0.14, 0.06) * summary.subsurfaceWeight;
            float3 skinIrr = lerp(irrN, irrAvg, wrapBlend);
            float3 warmBoost = lerp(float3(1.0), summary.subsurfaceColor * 1.35, 0.25);
            skinIrr = lerp(skinIrr, skinIrr * warmBoost, summary.subsurfaceWeight * 0.30);
            diffuse = (skinIrr / kPi) * summary.diffuseColor * (float3(1.0) - float3(specularWeight));
        }
#endif

        if (replaceDiffuse) {
            receiver.positionAndDepth = float4(hit.position, cameraLinearDepth(hit.position, sceneView()));
            receiver.normal = normal;
#if METALLIC_DEFERRED_LUMEN_SPECULAR
            if (!summary.numericalEnvironment) {
                receiver.specularAndRoughness = float4(float3(specularWeight) * summary.occlusion, roughness);
            }
#endif
        }
        if (!hasEnvironment) {
#if METALLIC_DEFERRED_SUBSURFACE_BUFFERS
            receiver.subsurfaceNormalAndDepth = float4(hit.normal, cameraLinearDepth(hit.position, sceneView()));
#if METALLIC_CUSTOM_MATERIALS && METALLIC_PROGRAM_HAS_SSS
            receiver.subsurfaceDiffuseAndRadius = splitSubsurface
                ? float4(max(sssDiffuseAccum, float3(0.0)), summary.subsurfaceWeight * summary.subsurfaceRadius)
                : float4(0.0);
#else
            receiver.subsurfaceDiffuseAndRadius = float4(0.0);
#endif
#endif
            return radiance;
        }

        float3 specular = 0.0;
#if METALLIC_DEFERRED_FAST_PATH && METALLIC_DEFERRED_LUMEN_RECEIVERS && METALLIC_DEFERRED_LUMEN_SPECULAR && !METALLIC_CUSTOM_MATERIALS && MATERIAL_CLASS >= 1 && MATERIAL_CLASS <= 3
        // Fast-path contract: physical atmosphere is enabled and Lumen owns opaque specular composition.
#else
#if METALLIC_DEFERRED_LUMEN_SPECULAR
        // Lumen composes the specular response for opaque physical-atmosphere receivers.
        if (!(replaceDiffuse && !summary.numericalEnvironment && physicalEnvironmentEnabled(getSceneEnvironmentResources())))
#endif
        {
            specular = realtimeEnvironmentSpecular(reflect(-viewDirectionWS, normal), roughness, push) * float3(specularWeight);
        }
#endif
#if METALLIC_CUSTOM_MATERIALS && (METALLIC_PROGRAM_HAS_COAT || METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES) && !METALLIC_DEFERRED_FAST_PATH
        if (summary.coatWeight > 0.0) {
            float3 coatN = dot(summary.coatNormal, summary.coatNormal) > 0.5 ? summary.coatNormal : normal;
            float NoVc = saturate(dot(coatN, viewDirectionWS));
            float coatIor = max(summary.coatIOR, 1.0);
            float f0c = (coatIor - 1.0) / (coatIor + 1.0);
            f0c *= f0c;
            float3 coatSpecWeight = saturate(approxSpecularIntegralGGX(float3(f0c),
                max(summary.coatRoughness * summary.coatRoughness, 0.0001), NoVc)) * summary.coatWeight;
            float3 coatIBL = realtimeEnvironmentSpecular(reflect(-viewDirectionWS, coatN), summary.coatRoughness, push) * coatSpecWeight;
            diffuse *= (float3(1.0) - coatSpecWeight);
            specular = specular * (float3(1.0) - coatSpecWeight) + coatIBL;
        }
#endif
#if METALLIC_CUSTOM_MATERIALS && METALLIC_PROGRAM_HAS_FUZZ && !METALLIC_DEFERRED_FAST_PATH
        if (summary.fuzzWeight > 0.0) {
            float fuzzPower = lerp(2.2, 4.0, 1.0 - summary.fuzzRoughness);
            float fuzzRim = pow(1.0 - NoV, fuzzPower);
#if METALLIC_PROGRAM_HAS_SSS
            float3 fuzzIrr = hasCachedEnvIrrN ? cachedEnvIrrN : environmentDiffuseIrradiance(normal, push);
#else
            float3 fuzzIrr = environmentDiffuseIrradiance(normal, push);
#endif
            float3 fuzzIBL = (fuzzIrr / kPi) *
                summary.fuzzColor * (summary.fuzzWeight * fuzzRim * 0.42);
            // Keep grazing peach-fuzz sheen in specular so SSSS never blurs silhouette sheen.
            specular += fuzzIBL;
        }
#endif

#if MATERIAL_CLASS >= 1 && MATERIAL_CLASS <= 3
        // All opaque classes (Dielectric, Conductor, General Opaque) are compile-time guaranteed zero transmission.
#if METALLIC_DEFERRED_SUBSURFACE_BUFFERS && METALLIC_CUSTOM_MATERIALS && METALLIC_PROGRAM_HAS_SSS
        if (splitSubsurface) {
            sssDiffuseAccum += max(diffuse * summary.occlusion, float3(0.0));
            radiance += specular * summary.occlusion;
        } else {
            radiance += (diffuse + specular) * summary.occlusion;
        }
#else
        radiance += (diffuse + specular) * summary.occlusion;
#endif
#else
        float3 transmitted = float3(0.0);
        if (!isOpaque && summary.transmissionWeight > 0.0) {
            DeferredInput surfaceTransmission = DeferredInput(saturate(summary.surfaceTransmission));
            DeferredColor transmissionColor = DeferredColor(summary.transmissionColor) * surfaceTransmission *
                (DeferredWeight(1.0) - conductorFraction) * (DeferredColor(1.0) - specularWeight);
            float ior = summary.ior;
            float3 refraction = refract(-viewDirectionWS, normal, hit.frontFace ? 1.0 / ior : ior);
            if (dot(refraction, refraction) > 0.0) {
                transmitted = realtimeEnvironmentSpecular(refraction, roughness, push) *
                    float3(transmissionColor);
            }
        }
#if METALLIC_DEFERRED_SUBSURFACE_BUFFERS && METALLIC_CUSTOM_MATERIALS && METALLIC_PROGRAM_HAS_SSS
        if (splitSubsurface) {
            sssDiffuseAccum += max(diffuse * summary.occlusion, float3(0.0));
            radiance += (specular + transmitted) * summary.occlusion;
        } else {
            radiance += (diffuse + specular + transmitted) * summary.occlusion;
        }
#else
        radiance += (diffuse + specular + transmitted) * summary.occlusion;
#endif
#endif
    }
#if METALLIC_DEFERRED_SUBSURFACE_BUFFERS
    {
        float3 sssOutNormal = hit.normal;
#if METALLIC_CUSTOM_MATERIALS && (METALLIC_PROGRAM_HAS_COAT || METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES)
#if METALLIC_PROGRAM_HAS_SSS
        if (!splitSubsurface && dot(summary.coatNormal, summary.coatNormal) > 0.5) {
#else
        if (dot(summary.coatNormal, summary.coatNormal) > 0.5) {
#endif
            // Preserve the smooth outer surface normal (e.g. convex eye cornea) for screen-space contact shadow & DOM bias.
            sssOutNormal = summary.coatNormal;
        }
#endif
        receiver.subsurfaceNormalAndDepth = float4(sssOutNormal, cameraLinearDepth(hit.position, sceneView()));
    }
#if METALLIC_CUSTOM_MATERIALS && METALLIC_PROGRAM_HAS_SSS
    receiver.subsurfaceDiffuseAndRadius = splitSubsurface
        ? float4(max(sssDiffuseAccum, float3(0.0)), summary.subsurfaceWeight * summary.subsurfaceRadius)
        : float4(0.0);
#else
    receiver.subsurfaceDiffuseAndRadius = float4(0.0);
#endif
#endif
    return radiance;
}


public struct DeferredOpenPBRContext : IOpenPBRContext
{
#if (defined(METALLIC_OPENPBR_CUSTOM_LAYERS) && METALLIC_OPENPBR_CUSTOM_LAYERS) || (!defined(METALLIC_OPENPBR_CUSTOM_LAYERS) && METALLIC_CUSTOM_MATERIALS)
    public static const bool kEnableSheenAndCoat = true;
#else
    public static const bool kEnableSheenAndCoat = false;
#endif
    public static const bool kEnableDispersion = false;
    public static const bool kEnableThinFilm = false;
    public static const bool kEnableSampling = false;
    public static bool enableSheenAndCoat() { return kEnableSheenAndCoat; }
    public static bool enableDispersion() { return false; }
    public static bool enableTranslucency() { return !(MATERIAL_CLASS >= 1 && MATERIAL_CLASS <= 3); }
    public static bool enableMetallic() { return MATERIAL_CLASS != 1; }
    public float4 sample2D(int id, float2 uv) { return sampleOpenPBRLut2D(id, uv); }
    public float4 sample3D(int id, float3 uvw) { return sampleOpenPBRLut3D(id, uvw); }
};

public struct DeferredOpenPBRMaterialSource : IOpenPBRMaterialSource
{
    public typealias Sampler = SceneDefaultMaterialTextureSampler;
    public Sampler makeSampler(ScenePathTracePush push, float isotropicLod0, bool deterministicMip0, uint seed)
    {
        return makeSceneMaterialTextureSamplerResolved(push, isotropicLod0, deterministicMip0, seed);
    }
    public bool hasTextures(Sampler sampler) { return sampler.hasTextures(); }
    public typealias Context = DeferredOpenPBRContext;
    public Context context() { return DeferredOpenPBRContext(); }
    public OpenPBRMaterialParameters loadParameters(MaterialInstanceRef instance)
    {
        return loadSceneOpenPBRMaterial(instance.parameterOffset / kSceneMaterialRecordBytes);
    }
    public ByteAddressBuffer terrainBindingBuffer() { return sceneMaterialBuffer(); }
    public bool trySampleTexture(MaterialTextureInfo textureInfo, float2 uv,
        inout Sampler sampler, inout float4 value)
    {
        return sampler.trySample(textureInfo, uv, value);
    }
    public void sampleTerrainWeightPair(MaterialTextureInfo first, MaterialTextureInfo second, float2 uv,
        MaterialTextureSampler sampler, out float4 firstWeights, out float4 secondWeights)
    {
        loadPairedTerrainWeights(first, second, uv, sampler, firstWeights, secondWeights);
    }
};

[ForceInline]
public float3 shadeVisibilitySurface(Ray ray, HitInfo hit, uint2 pixel, float2 samplePixel,
    ScenePathTracePush push, inout uint seed, inout DeferredLumenReceiver receiver,
    Metallic.TerrainVT::TerrainVTProjection terrainVTProjection, int fixedMetalness = -1, bool opaquePrimary = false)
{
    RayCone cone = propagateRayCone(primaryRayConeFromPixel(samplePixel, sceneView()), hit.t);
#if METALLIC_CUSTOM_MATERIALS && defined(MATERIAL_CLOSURE_FAMILY) && MATERIAL_CLOSURE_FAMILY == 1
    var program = makeSceneSlabMaterialProgram<SceneSingleSlabModel>(hit.rayConeLodConstant, push, cone, ray.direction, seed, true, false, MATERIAL_PROGRAM_ID);
    return shadeSceneVisibilitySurface(program, ray, hit, cone, samplePixel, push, seed, receiver, fixedMetalness, opaquePrimary, false);
#elif METALLIC_CUSTOM_MATERIALS && defined(MATERIAL_CLOSURE_FAMILY) && MATERIAL_CLOSURE_FAMILY == 2
    var program = makeSceneSlabMaterialProgram<SceneDualSlabModel>(hit.rayConeLodConstant, push, cone, ray.direction, seed, true, false, MATERIAL_PROGRAM_ID);
    return shadeSceneVisibilitySurface(program, ray, hit, cone, samplePixel, push, seed, receiver, fixedMetalness, opaquePrimary, false);
#elif METALLIC_CUSTOM_MATERIALS && defined(MATERIAL_CLOSURE_FAMILY) && MATERIAL_CLOSURE_FAMILY == 0
    Material<OpenPBRMaterialProgram<DeferredOpenPBRMaterialSource>> program = {};
    program.program.rayConeLodConstant = hit.rayConeLodConstant;
    program.program.push = push;
    program.program.rayCone = cone;
    program.program.rayDirection = ray.direction;
    program.program.seed = seed;
    program.program.faceForwardNormal = true;
    program.program.applyDebugNormalOverrides = false;
    program.program.fixedMetalness = fixedMetalness;
    program.program.opaquePrimary = opaquePrimary;
    program.program.rasterPixel = pixel;
#if METALLIC_TERRAIN_VT && METALLIC_REALTIME_DEFERRED
    program.program.terrainVTProjection = terrainVTProjection;
#endif
    program.program.rasterSourceMaterial = hit.materialIndex;
    return shadeSceneVisibilitySurface(program, ray, hit, cone, samplePixel, push, seed, receiver, fixedMetalness, opaquePrimary, true);
#else
#if METALLIC_CUSTOM_MATERIALS
#if defined(MATERIAL_PROGRAM_ID)
    uint specializedProgram = MATERIAL_PROGRAM_ID;
#else
    uint specializedProgram = 0u;
#endif
    uint family = sceneSurfaceMaterialFamily(hit.materialIndex, specializedProgram);
    if (family == 1u) {
        var program = makeSceneSlabMaterialProgram<SceneSingleSlabModel>(hit.rayConeLodConstant, push, cone, ray.direction, seed, true, false, specializedProgram);
        return shadeSceneVisibilitySurface(program, ray, hit, cone, samplePixel, push, seed, receiver, fixedMetalness, opaquePrimary, false);
    }
    if (family == 2u) {
        var program = makeSceneSlabMaterialProgram<SceneDualSlabModel>(hit.rayConeLodConstant, push, cone, ray.direction, seed, true, false, specializedProgram);
        return shadeSceneVisibilitySurface(program, ray, hit, cone, samplePixel, push, seed, receiver, fixedMetalness, opaquePrimary, false);
    }
#endif
    Material<OpenPBRMaterialProgram<DeferredOpenPBRMaterialSource>> program = {};
    program.program.rayConeLodConstant = hit.rayConeLodConstant;
    program.program.push = push;
    program.program.rayCone = cone;
    program.program.rayDirection = ray.direction;
    program.program.seed = seed;
    program.program.faceForwardNormal = true;
    program.program.applyDebugNormalOverrides = false;
    program.program.fixedMetalness = fixedMetalness;
    program.program.opaquePrimary = opaquePrimary;
    program.program.rasterPixel = pixel;
#if METALLIC_TERRAIN_VT && METALLIC_REALTIME_DEFERRED
    program.program.terrainVTProjection = terrainVTProjection;
#endif
    // The GPUScene fallback has no authored receiver material. Retain its
    // sentinel before material evaluation translates the byte offset back to an ID.
    program.program.rasterSourceMaterial = hit.materialIndex;
    return shadeSceneVisibilitySurface(program, ray, hit, cone, samplePixel, push, seed, receiver, fixedMetalness, opaquePrimary, true);
#endif
}
} // namespace Metallic.VisibilityLighting
