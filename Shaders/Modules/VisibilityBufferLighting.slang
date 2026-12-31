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

#ifndef METALLIC_DEFERRED_TERRAIN_ONLY
#define METALLIC_DEFERRED_TERRAIN_ONLY 0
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
    public float layerTransmittance;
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
    float3 local = push.environmentRotationRadians == 0.0f ? direction
        : environmentLocalDirectionToWorld(direction, -push.environmentRotationRadians);
    float level = saturate(roughness) * float(kEnvironmentFilterLayers - 1u);
    uint lo = uint(floor(level)), hi = min(lo + 1u, kEnvironmentFilterLayers - 1u);
    float blend = frac(level);
    let textureHandle = getSceneResourceParameterField<ResourceHandle<Texture2DArray<float4>>>(kSceneEnvironmentSpecularTextureOffset);
    if (textureHandle.index != 0xffffffffu) {
        let source = resolveUniform(textureHandle);
        let samplerState = resolveUniform(getSceneResourceParameterField<SamplerHandle>(kSceneEnvironmentSpecularSamplerOffset));
        float2 uv = environmentFilterUv(local);
        if (lo > 0u) {
            float3 a = environmentFilterLayer(source, samplerState, uv, lo);
            if (hi == lo || blend <= 1e-4) { return a * push.environmentIntensity; }
            float3 b = environmentFilterLayer(source, samplerState, uv, hi);
            return lerp(a, b, blend) * push.environmentIntensity;
        }
        // Mirror reflections retain the original HDRI, including its full HDR range.
        float3 a = environmentIndirectRadiance(direction, push);
        if (hi == lo || blend <= 1e-4) { return a; }
        float3 b = environmentFilterLayer(source, samplerState, uv, hi) * push.environmentIntensity;
        return lerp(a, b, blend);
    }
    // RGBA32F linear filtering is optional on Vulkan devices.
    // Retain the original HDRI resolution for mirror reflections.
    if (lo > 0u) {
        float3 a = environmentFilterLayer(gEnvironmentSpecular, local, lo);
        if (hi == lo || blend <= 1e-4) { return a * push.environmentIntensity; }
        float3 b = environmentFilterLayer(gEnvironmentSpecular, local, hi);
        return lerp(a, b, blend) * push.environmentIntensity;
    }
    float3 a = environmentIndirectRadiance(direction, push);
    if (hi == lo || blend <= 1e-4) { return a; }
    float3 b = environmentFilterLayer(gEnvironmentSpecular, local, hi) * push.environmentIntensity;
    return lerp(a, b, blend);
}

public float3 environmentDiffuseIrradiance(float3 normal, ScenePathTracePush push)
{
    if (push.environmentMode == kEnvironmentModeDisabled || push.environmentIntensity <= 0.0) { return float3(0.0); }
    float3 d = push.environmentRotationRadians == 0.0f ? normal
        : environmentLocalDirectionToWorld(normal, -push.environmentRotationRadians);
    let sh = gEnvironmentIrradianceSH;
    float3 irradiance = sh[0].xyz * 0.2820947918f;
    irradiance += sh[1].xyz * (0.4886025119f * d.y);
    irradiance += sh[2].xyz * (0.4886025119f * d.z);
    irradiance += sh[3].xyz * (0.4886025119f * d.x);
    irradiance += sh[4].xyz * (1.0925484306f * d.x * d.y);
    irradiance += sh[5].xyz * (1.0925484306f * d.y * d.z);
    irradiance += sh[6].xyz * (0.3153915653f * (3.0f * d.z * d.z - 1.0f));
    irradiance += sh[7].xyz * (1.0925484306f * d.x * d.z);
    irradiance += sh[8].xyz * (0.5462742153f * (d.x * d.x - d.y * d.y));
    return max(irradiance, float3(0.0f)) * push.environmentIntensity;
}

public void environmentDiffuseIrradiancePair(float3 normal, ScenePathTracePush push, out float3 irrN, out float3 irrOpp)
{
    if (push.environmentMode == kEnvironmentModeDisabled || push.environmentIntensity <= 0.0) {
        irrN = float3(0.0);
        irrOpp = float3(0.0);
        return;
    }
    float3 d = push.environmentRotationRadians == 0.0f ? normal
        : environmentLocalDirectionToWorld(normal, -push.environmentRotationRadians);
    let sh = gEnvironmentIrradianceSH;
    // Stream L0+L2 (even) and L1 (odd) directly without keeping all 27 SH floats live in registers.
    float3 even = sh[0].xyz * 0.2820947918f;
    even += sh[4].xyz * (1.0925484306f * d.x * d.y);
    even += sh[5].xyz * (1.0925484306f * d.y * d.z);
    even += sh[6].xyz * (0.3153915653f * (3.0f * d.z * d.z - 1.0f));
    even += sh[7].xyz * (1.0925484306f * d.x * d.z);
    even += sh[8].xyz * (0.5462742153f * (d.x * d.x - d.y * d.y));
    float3 odd = sh[1].xyz * (0.4886025119f * d.y)
               + sh[2].xyz * (0.4886025119f * d.z)
               + sh[3].xyz * (0.4886025119f * d.x);
    irrN = max(even + odd, float3(0.0f)) * push.environmentIntensity;
    irrOpp = max(even - odd, float3(0.0f)) * push.environmentIntensity;
}

public struct RasterLightVisibility : IClusteredLightVisibility
{
    public uint debugFlags;
    public float3 position;
    public float2 pixel;

    public float3 evaluate(SurfaceLightSample light)
    {
#if METALLIC_DEFERRED_FAST_PATH
        // Fast-path contract: debugFlags == 0, supports VSM or RT shadows (celestial + small punctual lights).
        let tableHandle = getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneVirtualShadowLightsOffset);
        if (tableHandle.index != 0xffffffffu) {
            let table = resolveUniform(tableHandle);
            uint headerCount = table.Load(4u);
            uint index = (light.source & kCelestialSourceBit) != 0u
                ? (light.source & ~kCelestialSourceBit) : (light.source + kCelestialLightCount);
            if (index >= headerCount) { return float3(1); }
            uint entryOffset = 64u + index * 64u;
            if (table.Load(entryOffset + 28u) != 1u) { return float3(1); }
            uint baseLayer = table.Load(entryOffset + 8u);
            let shadows = resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2DArray<float>>>(kSceneVirtualShadowsOffset));
            return float3(shadows.Load(int4(uint2(pixel), baseLayer, 0)));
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
internal uint packFoliageTint(float3 tintWeight)
{
    uint3 q = uint3(saturate(tintWeight) * 1023.0f + 0.5f);
    return q.x | (q.y << 10u) | (q.z << 20u);
}

[ForceInline]
internal float3 unpackFoliageTint(uint packed)
{
    return float3(float(packed & 1023u), float((packed >> 10u) & 1023u), float((packed >> 20u) & 1023u)) * (1.0f / 1023.0f);
}

[ForceInline]
internal float3 evaluateDeferredDiffuseWithFoliage(
    DeferredWeight diffuseWeight, DeferredColor baseColor, DeferredColor specularWeight,
    uint packedFoliageTint, float foliageDielectricScale, float occlusion, float3 normal, ScenePathTracePush push,
    bool replaceDiffuse, bool useEnvironmentDiffuse, inout DeferredLumenReceiver receiver)
{
    DeferredColor diffuseColor = baseColor * diffuseWeight * (DeferredColor(1.0) - specularWeight);
    if (replaceDiffuse) {
        receiver.diffuse = lumenReceiverDiffuse(float3(diffuseColor), occlusion);
#if METALLIC_DEFERRED_LUMEN_AO_ALBEDO
        receiver.diffuseAlbedo = float3(diffuseColor);
#endif
    }
    if (!useEnvironmentDiffuse) { return float3(0.0); }
    float3 irrN;
    float3 irrOpp;
    environmentDiffuseIrradiancePair(normal, push, irrN, irrOpp);
    float3 result = (irrN * OpenPBRRcpPi) * float3(diffuseColor);
    if (packedFoliageTint != 0u) {
        // UE6 SkyLightingDiffuseShared.ush: TwoSidedFoliage adds backface (-N) sky SH * SubsurfaceColor.
        result += (irrOpp * OpenPBRRcpPi) * (float3(baseColor) * (unpackFoliageTint(packedFoliageTint) * foliageDielectricScale));
    }
    return result;
}

[ForceInline]
internal float3 evaluateTwoSidedFoliageTransmission(
    float cosOut, float3 viewDirection, float3 lightDir, float3 foliageSubsurfaceColor)
{
    // UE6 TwoSidedBxDF (ShadingModels.ush / SubstrateEvaluation.ush):
    // Energy-conserving wrapped diffuse (Wrap = 0.5) * GGX forward-scatter phase (a = 0.6, a2 = 0.36).
    float wrapNoL = saturate((-cosOut + 0.5f) * (1.0f / 2.25f));
    float negVoL = saturate(-dot(viewDirection, lightDir));
    float d = fma(-0.64f, negVoL * negVoL, 1.0f);
    float scatter = (0.36f * OpenPBRRcpPi) / (d * d);
    return (wrapNoL * scatter) * foliageSubsurfaceColor;
}

#if METALLIC_DEFERRED_FAST_PATH && !METALLIC_CUSTOM_MATERIALS && MATERIAL_CLASS >= 1 && MATERIAL_CLASS <= 3
[ForceInline]
float fastIsoSmithG1Denom(float cosTheta, float alpha2, float oneMinusAlpha2)
{
    // Exact algebraic rewrite of 2 / G1(cosTheta) = (cosTheta + sqrt(alpha2 + (1 - alpha2) * cos2)) / cosTheta;
    // returns denominator factor (cosTheta + sqrt(...)) so G1(V)*G1(L)/(4*cosV) = cosL / (denV * denL) with 1 division.
    return cosTheta + openPBRFastSqrt(max(alpha2 + oneMinusAlpha2 * (cosTheta * cosTheta), 0.0f));
}

[ForceInline]
float evaluateFastScalarVisibility(uint lightSource, uint2 pixel)
{
    let tableHandle = getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneVirtualShadowLightsOffset);
    if (tableHandle.index != 0xffffffffu) {
        let table = resolveUniform(tableHandle);
        uint headerCount = table.Load(4u);
        uint index = (lightSource & kCelestialSourceBit) != 0u
            ? (lightSource & ~kCelestialSourceBit) : (lightSource + kCelestialLightCount);
        if (index >= headerCount) { return 1.0f; }
        uint entryOffset = 64u + index * 64u;
        if (table.Load(entryOffset + 28u) != 1u) { return 1.0f; }
        uint baseLayer = table.Load(entryOffset + 8u);
        let shadows = resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2DArray<float>>>(kSceneVirtualShadowsOffset));
        return shadows.Load(int4(pixel, baseLayer, 0));
    }
    ShadowParameters shadow = gRealtimeShadowParameters[0];
    if (shadow.control.x != 0u && lightSource == shadow.control.z) {
        float encoded = gRealtimeShadow.Load(int3(pixel, 0));
        return encoded * encoded;
    }
    if (lightSource == celestialSourceIdentity(1u)) {
        ShadowParameters moon = gRealtimeMoonShadowParameters[0];
        if (moon.control.x != 0u && moon.control.z == celestialSourceIdentity(1u)) {
            float encoded = gRealtimeMoonShadow.Load(int3(pixel, 0));
            return encoded * encoded;
        }
    }
    return 1.0f;
}

#if MATERIAL_CLASS != 2
// Zero-sqrt, low-VGPR analytic fit to Adobe OpenPBR opaque-dielectric energy complement LUTs (#3/#4)
// over ior in [1.0, 2.5], roughness in [0, 1], cosTheta in [0, 1] using basis
// T(mu) = (1 - w0) - w1*(1-mu)^3 - w2*(1-mu)^6 with exact hemispherical average
// T_avg = 1 - (w0 + 0.1*w1 + w2/28) (exact at ior=1, float32 mean C*cos_out error 0.0018).
// Extrapolation beyond ior=2.5 matches openPBRExtrapolateTableValueBeyondIorMaxIfNeeded.
// Pre-multiplies evalScale into the 3 polynomial weights so per-light evaluation takes 5 FP32 ops (0 sqrt, 0 div).
[ForceInline]
float3 initFastDielectricCompPoly(float relativeIor, float roughness, float alpha, float cosIn, out float evalScaleOut)
{
    float iorClamped = clamp(relativeIor, 1.0f, OpenPBRIorMax);
    float s = (iorClamped - 1.0f) / (iorClamped + 1.0f);
    float f0 = s * s;
    float ar = alpha * roughness;
    float sr = s * roughness;
    float w0 = f0 * (1.063216f + 0.357634f * roughness - 0.776674f * alpha - 0.184601f * s) /
        (1.0f + 0.628440f * ar);
    float w1 = s * (-0.335420f + 12.213018f * s - 22.037920f * f0 + 23.356522f * roughness - 1.734082f * alpha - 44.210728f * sr) /
        (1.0f + 2.409999f * s + 2.534540f * roughness + 40.064636f * ar);
    float w2 = s * (23.436125f - 73.595352f * s + 80.0f * f0 - 51.463455f * roughness + 23.412926f * alpha + 59.484501f * sr) /
        (1.0f + 9.728901f * s + 25.203552f * ar);
    float xIn = 1.0f - saturate(cosIn);
    float xIn3 = xIn * xIn * xIn;
    float tIn = saturate((1.0f - w0) - xIn3 * (w1 + xIn3 * w2));
    float tAvg = saturate(1.0f - (w0 + 0.1f * w1 + (1.0f / 28.0f) * w2));
    float iorScale = openPBRExtrapolateTableValueBeyondIorMaxIfNeeded(1.0f, relativeIor);
    float untintedNum = tIn * iorScale;
    float untintedDen = tAvg * iorScale;
    float evalScale = (untintedNum / openPBRClampAverageEnergyComplementAboveZero(untintedDen)) * iorScale;
    evalScaleOut = evalScale;
    return float3(1.0f - w0, -w1, -w2) * evalScale;
}
#endif

[ForceInline]
float3 evaluateFastOpaqueOpenPBRDirect(
    OpenPBRResolvedInputs inputs, float3 emission, float3 hitPosition,
    float3 viewDirection, uint2 pixel
#if MATERIAL_CLASS != 2 && !METALLIC_DEFERRED_TERRAIN_ONLY
    , uint packedFoliageTint
#endif
    )
{
    float3 normal_ff = inputs.geometry_basis.n;
    float cos_in = dot(viewDirection, normal_ff);
    bool back_facing = cos_in < 0.0f;
    if (back_facing) {
        normal_ff = -normal_ff;
        cos_in = -cos_in;
    }
    float3 radiance = back_facing ? float3(0.0f) : max(emission, float3(0.0f));
    float roughness = saturate(inputs.specular_roughness);
    float alpha = max(roughness * roughness, 1e-6f);
    float alpha2 = alpha * alpha;
    float oneMinusAlpha2 = 1.0f - alpha2;

#if MATERIAL_CLASS == 1
    float3 diffuse_albedo = inputs.base_color;
    float3 scale_opaque = inputs.specular_color;
#elif MATERIAL_CLASS == 2
    float darkened_metal = inputs.specular_weight;
#else
    float metalness = inputs.base_metalness;
    float opaque_dielectric = metalness < 1.0f ? (1.0f - metalness) : 0.0f;
    float darkened_metal = metalness > 0.0f ? (metalness * inputs.specular_weight) : 0.0f;
    float3 diffuse_albedo = opaque_dielectric > 0.0f ? (inputs.base_color * opaque_dielectric) : float3(0.0f);
    float3 scale_opaque = opaque_dielectric > 0.0f ? (inputs.specular_color * opaque_dielectric) : float3(0.0f);
#endif

    let celestial = resolveBuffer<StructuredBuffer<GPUCelestialLight>>(
        getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneEnvironmentOffset));
    let linearClamp = resolveUniform(
        getSceneResourceParameterField<SamplerHandle>(kSceneOpenPBRLUTSamplerOffset));
    uint punctualCount = resolveBuffer<StructuredBuffer<ClusterLightGridParams>>(
        getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneLightGridParamsOffset))[0].counts.y;
    uint totalLights = kCelestialLightCount + punctualCount;

    bool brdfReady = false;
    float g1VDenom = 1.0f;
#if MATERIAL_CLASS != 2
    float relative_ior = 1.0f;
    float diffuseEvalScale = 0.0f;
    float3 diffuseCompPoly = float3(0.0f);
#endif
#if MATERIAL_CLASS != 1
    float uv_alpha = 0.0f;
    float3 metalMmsScale = float3(0.0f);
    float metalMmsFactorIn = 0.0f;
#endif

    [loop]
    for (uint li = 0u; li < totalLights; ++li) {
        float3 lightDir;
        float3 illuminance;
        float cos_out;
        if (li < kCelestialLightCount) {
            PunctualLightSample baseLight = sampleCelestialLight(celestial, li);
            if (!any(baseLight.illuminance > 0.0f)) { continue; }
            cos_out = dot(normal_ff, baseLight.direction);
#if MATERIAL_CLASS != 2 && !METALLIC_DEFERRED_TERRAIN_ONLY
            if (cos_out <= 0.0f && packedFoliageTint == 0u) { continue; }
#else
            if (cos_out <= 0.0f) { continue; }
#endif
            float vis = evaluateFastScalarVisibility(celestialSourceIdentity(li), pixel);
            if (vis <= 0.0f) { continue; }
            PunctualLightSample fullLight = sampleCelestialLightAtPosition(celestial, li, hitPosition, linearClamp);
            if (!any(fullLight.illuminance > 0.0f)) { continue; }
            lightDir = fullLight.direction;
            illuminance = fullLight.illuminance * vis;
        } else {
            uint pi = li - kCelestialLightCount;
            let punctual = resolveBuffer<StructuredBuffer<GPUPunctualLight>>(
                getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneLightGridLightsOffset));
            GPUPunctualLight pLight = punctual[pi];
            if (pLight.directionType.w < 0.5f) { continue; }
            float3 delta = pLight.positionRange.xyz - hitPosition;
            float distSq = dot(delta, delta);
            float dist = sqrt(max(distSq, 1e-12f));
            lightDir = delta / dist;
            cos_out = dot(normal_ff, lightDir);
#if MATERIAL_CLASS != 2 && !METALLIC_DEFERRED_TERRAIN_ONLY
            if (cos_out <= 0.0f && packedFoliageTint == 0u) { continue; }
#else
            if (cos_out <= 0.0f) { continue; }
#endif
            float attenuation = 1.0f / max(distSq, 1e-6f);
            if (pLight.positionRange.w > 0.0f) {
                float ratio = dist / pLight.positionRange.w;
                float r2 = ratio * ratio;
                attenuation *= saturate(1.0f - r2 * r2);
            }
            if (pLight.directionType.w > 1.5f) {
                float cosine = dot(-lightDir, pLight.directionType.xyz);
                float cone = saturate((cosine - pLight.spot.y) / max(pLight.spot.x - pLight.spot.y, 1e-7f));
                attenuation *= cone * cone;
            }
            float3 baseIlluminance = pLight.colorIntensity.rgb * (pLight.colorIntensity.w * attenuation);
            if (!any(baseIlluminance > 0.0f)) { continue; }
            float vis = evaluateFastScalarVisibility(pi, pixel);
            if (vis <= 0.0f) { continue; }
            illuminance = baseIlluminance * vis;
        }

        if (cos_out > 0.0f) {
            if (!brdfReady) {
                g1VDenom = fastIsoSmithG1Denom(cos_in, alpha2, oneMinusAlpha2);
#if MATERIAL_CLASS != 2
                relative_ior = (inputs.specular_weight == 1.0f) ? inputs.specular_ior
                    : openPBRApplySpecularWeightToIor(inputs.specular_ior, inputs.specular_weight);
                if (openPBRIsNonZero3(diffuse_albedo)) {
                    diffuseCompPoly = initFastDielectricCompPoly(relative_ior, roughness, alpha, cos_in, diffuseEvalScale);
                }
#endif
#if MATERIAL_CLASS != 1
                if (darkened_metal > 0.0f && alpha >= OpenPBRMinAlphaWithVisibleEnergyLoss) {
                    float3 avgF = openPBRMetalAverageFresnelWithF82Tint(inputs.base_color, inputs.specular_color);
                    metalMmsScale = openPBRSquare(avgF) * darkened_metal;
                    if (openPBRIsNonZero3(metalMmsScale)) {
                        uv_alpha = openPBRRemapExactIndex(openPBRAlphaToExactIndex(alpha));
                        float uv_cos_in = openPBRRemapExactIndex(openPBRCosThetaToExactIndex(cos_in));
                        float e_in = sampleOpenPBRLut2D(5, float2(uv_cos_in, uv_alpha)).r;
                        float e_avg = sampleOpenPBRLut2D(6, float2(uv_alpha, 0.5f)).r;
                        metalMmsFactorIn = e_in / openPBRClampAverageEnergyComplementAboveZero(e_avg);
                    }
                }
#endif
                brdfReady = true;
            }

            float3 brdf = float3(0.0f);
            if (cos_in > 0.0f) {
                float3 halfVec = openPBRFastNormalize(viewDirection + lightDir);
                float idoth = abs(dot(viewDirection, halfVec));
                float ndoth = dot(normal_ff, halfVec);
                float denom = 1.0f + ndoth * ndoth * (alpha2 - 1.0f);
                float g1LDenom = fastIsoSmithG1Denom(cos_out, alpha2, oneMinusAlpha2);
                float specScale = (alpha2 * cos_out) / max(OpenPBRPi * denom * denom * g1VDenom * g1LDenom, 1e-30f);
                float3 F = float3(0.0f);
#if MATERIAL_CLASS != 2
                if (any(scale_opaque > float3(0.0f))) {
                    F += scale_opaque * openPBRFresnel(relative_ior, idoth);
                }
#endif
#if MATERIAL_CLASS != 1
                if (darkened_metal > 0.0f) {
                    F += darkened_metal * openPBRMetalSchlickWithF82Tint(inputs.base_color, inputs.specular_color, idoth);
                }
#endif
                brdf += specScale * F;
            }
#if MATERIAL_CLASS != 1
            if (openPBRIsNonZero3(metalMmsScale)) {
                float uv_cos_out = openPBRRemapExactIndex(openPBRCosThetaToExactIndex(cos_out));
                float e_out = sampleOpenPBRLut2D(5, float2(uv_cos_out, uv_alpha)).r;
                float tab = min(metalMmsFactorIn * e_out, openPBRSafeDivide(1.0f, cos_out, 0.0f));
                brdf += metalMmsScale * (tab * OpenPBRRcpPi * cos_out);
            }
#endif
#if MATERIAL_CLASS != 2
            if (diffuseEvalScale > 0.0f) {
                float xOut = 1.0f - saturate(cos_out);
                float xOut3 = xOut * xOut * xOut;
                float comp_out = clamp(diffuseCompPoly.x + xOut3 * (diffuseCompPoly.y + xOut3 * diffuseCompPoly.z), 0.0f, diffuseEvalScale);
                brdf += (diffuse_albedo * OpenPBRRcpPi) * (comp_out * cos_out);
            }
#endif
            radiance += max(brdf, float3(0.0f)) * illuminance;
        }
#if MATERIAL_CLASS != 2 && !METALLIC_DEFERRED_TERRAIN_ONLY
        if (packedFoliageTint != 0u && cos_out < 0.5f) {
            radiance += evaluateTwoSidedFoliageTransmission(
                cos_out, viewDirection, lightDir, diffuse_albedo * unpackFoliageTint(packedFoliageTint)) * illuminance;
        }
#endif
    }
    return radiance;
}
#endif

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
    receiver.layerTransmittance = summary.layerTransmittance;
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
#if !METALLIC_CUSTOM_MATERIALS && MATERIAL_CLASS != 2 && !METALLIC_DEFERRED_TERRAIN_ONLY
    uint packedFoliageTint = 0u;
    {
        SceneMaterialData rawMat = sceneMaterials()[hit.materialIndex];
        if (rawMat.params.w > 0.5f && rawMat.diffuseTransmission.w > 0.0f &&
            rawMat.glassParams.x <= 0.0f && rawMat.textureParams.w <= 1.5f) {
            packedFoliageTint = packFoliageTint(max(rawMat.diffuseTransmission.rgb, float3(0.0f)) * saturate(rawMat.diffuseTransmission.w));
        }
    }
#endif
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
#elif METALLIC_DEFERRED_FAST_PATH
    float3 radiance = max(evaluated.emission, float3(0));
    let celestial = resolveBuffer<StructuredBuffer<GPUCelestialLight>>(
        getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneEnvironmentOffset));
    let linearClamp = resolveUniform(
        getSceneResourceParameterField<SamplerHandle>(kSceneOpenPBRLUTSamplerOffset));
    uint punctualCount = resolveBuffer<StructuredBuffer<ClusterLightGridParams>>(
        getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneLightGridParamsOffset))[0].counts.y;
    uint totalLights = kCelestialLightCount + punctualCount;
    bool preparedReady = false;
    TProgram.Closure.Prepared prepared = {};
    const bool isOpaqueDirect = (MATERIAL_CLASS >= 1 && MATERIAL_CLASS <= 3) || opaquePrimary;
    [loop]
    for (uint li = 0u; li < totalLights; ++li) {
        float3 lightDir;
        float3 illuminance;
        float cos_out;
        if (li < kCelestialLightCount) {
            PunctualLightSample baseLight = sampleCelestialLight(celestial, li);
            if (!any(baseLight.illuminance > 0.0f)) { continue; }
            cos_out = dot(hit.normal, baseLight.direction);
#if !METALLIC_CUSTOM_MATERIALS && MATERIAL_CLASS != 2 && !METALLIC_DEFERRED_TERRAIN_ONLY
            if (isOpaqueDirect && cos_out <= 0.0f && packedFoliageTint == 0u) { continue; }
#else
            if (isOpaqueDirect && cos_out <= 0.0f) { continue; }
#endif
            SurfaceLightSample lightSample = {};
            lightSample.source = celestialSourceIdentity(li);
            lightSample.direction = baseLight.direction;
            lightSample.distance = baseLight.distance;
            float3 vis = visibility.evaluate(lightSample);
            if (max(vis.x, max(vis.y, vis.z)) <= 0.0f) { continue; }
            PunctualLightSample fullLight = sampleCelestialLightAtPosition(celestial, li, hit.position, linearClamp);
            if (!any(fullLight.illuminance > 0.0f)) { continue; }
            lightDir = fullLight.direction;
            illuminance = fullLight.illuminance * vis;
        } else {
            uint pi = li - kCelestialLightCount;
            let punctual = resolveBuffer<StructuredBuffer<GPUPunctualLight>>(
                getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneLightGridLightsOffset));
            GPUPunctualLight pLight = punctual[pi];
            if (pLight.directionType.w < 0.5f) { continue; }
            float3 delta = pLight.positionRange.xyz - hit.position;
            float distSq = dot(delta, delta);
            float dist = sqrt(max(distSq, 1e-12f));
            lightDir = delta / dist;
            cos_out = dot(hit.normal, lightDir);
#if !METALLIC_CUSTOM_MATERIALS && MATERIAL_CLASS != 2 && !METALLIC_DEFERRED_TERRAIN_ONLY
            if (isOpaqueDirect && cos_out <= 0.0f && packedFoliageTint == 0u) { continue; }
#else
            if (isOpaqueDirect && cos_out <= 0.0f) { continue; }
#endif
            float attenuation = 1.0f / max(distSq, 1e-6f);
            if (pLight.positionRange.w > 0.0f) {
                float ratio = dist / pLight.positionRange.w;
                float r2 = ratio * ratio;
                attenuation *= saturate(1.0f - r2 * r2);
            }
            if (pLight.directionType.w > 1.5f) {
                float cosine = dot(-lightDir, pLight.directionType.xyz);
                float cone = saturate((cosine - pLight.spot.y) / max(pLight.spot.x - pLight.spot.y, 1e-7f));
                attenuation *= cone * cone;
            }
            float3 baseIlluminance = pLight.colorIntensity.rgb * (pLight.colorIntensity.w * attenuation);
            if (!any(baseIlluminance > 0.0f)) { continue; }
            SurfaceLightSample lightSample = {};
            lightSample.source = pi;
            lightSample.direction = lightDir;
            lightSample.distance = dist;
            float3 vis = visibility.evaluate(lightSample);
            if (max(vis.x, max(vis.y, vis.z)) <= 0.0f) { continue; }
            illuminance = baseIlluminance * vis;
        }
        if (!isOpaqueDirect || cos_out > 0.0f) {
            if (!preparedReady) {
                prepared = evaluated.closure.prepare(viewDirection, TransportMode.Radiance, sampling);
                preparedReady = true;
            }
            float3 weight = max(prepared.evalProjected(lightDir), float3(0.0f));
            radiance += weight * illuminance;
        }
#if !METALLIC_CUSTOM_MATERIALS && MATERIAL_CLASS != 2 && !METALLIC_DEFERRED_TERRAIN_ONLY
        if (packedFoliageTint != 0u && cos_out < 0.5f) {
            float3 foliageSss = summary.baseColor * (unpackFoliageTint(packedFoliageTint) * (1.0f - saturate(summary.conductorFraction)));
            radiance += evaluateTwoSidedFoliageTransmission(cos_out, viewDirection, lightDir, foliageSss) * illuminance;
        }
#endif
    }
#else
    let prepared = evaluated.closure.prepare(viewDirection, TransportMode.Radiance, sampling);
    float3 emission = max(prepared.surfaceEmission(evaluated.emission), float3(0));
    float3 radiance = integrateDirectLighting(prepared, lights, emission);
#if !METALLIC_CUSTOM_MATERIALS && MATERIAL_CLASS != 2 && !METALLIC_DEFERRED_TERRAIN_ONLY
    if (packedFoliageTint != 0u && (push.debugFlags & kOpenPBRDebugDisableDirectLighting) == 0u) {
        lights.useRectLights = false;
        uint lightCount = lights.count();
        float3 foliageSss = summary.baseColor * (unpackFoliageTint(packedFoliageTint) * (1.0f - saturate(summary.conductorFraction)));
        [loop]
        for (uint li = 0u; li < lightCount; ++li) {
            SurfaceLightSample light = lights.sample(li);
            if (light.integrated || light.inverseSourcePdf <= 0.0f) { continue; }
            float cosOut = dot(hit.normal, light.direction);
            if (cosOut >= 0.5f) { continue; }
            float3 vis = lights.visibility(light);
            if (max(vis.x, max(vis.y, vis.z)) <= 0.0f) { continue; }
            radiance += evaluateTwoSidedFoliageTransmission(cosOut, viewDirection, light.direction, foliageSss) *
                light.illuminance * vis * light.inverseSourcePdf;
        }
    }
#endif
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
        float NoV = max(dot(normal, viewDirectionWS), 0.06);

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
#if !METALLIC_CUSTOM_MATERIALS && !METALLIC_DEFERRED_TERRAIN_ONLY
        float3 diffuse = evaluateDeferredDiffuseWithFoliage(diffuseWeight, DeferredColor(summary.baseColor), specularWeight,
            packedFoliageTint, 1.0f, summary.occlusion, normal, push, replaceDiffuse, evalBaseEnvDiffuse, receiver);
#else
        float3 diffuse = evaluateDeferredDiffuse(diffuseWeight, DeferredColor(summary.baseColor), specularWeight,
            summary.occlusion, normal, push, replaceDiffuse, evalBaseEnvDiffuse, receiver);
#endif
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
#if !METALLIC_CUSTOM_MATERIALS && !METALLIC_DEFERRED_TERRAIN_ONLY
            diffuse = evaluateDeferredDiffuseWithFoliage(diffuseWeight, DeferredColor(summary.baseColor), specularWeight,
                packedFoliageTint, 1.0f - float(conductorFraction), summary.occlusion, normal, push, replaceDiffuse, evalBaseEnvDiffuse, receiver);
#else
            diffuse = evaluateDeferredDiffuse(diffuseWeight, DeferredColor(summary.baseColor), specularWeight,
                summary.occlusion, normal, push, replaceDiffuse, evalBaseEnvDiffuse, receiver);
#endif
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

#if METALLIC_DEFERRED_FAST_PATH && !METALLIC_CUSTOM_MATERIALS && MATERIAL_CLASS >= 1 && MATERIAL_CLASS <= 3
[ForceInline]
float3 shadeFastOpaqueOpenPBRVisibilitySurface(
    inout Material<OpenPBRMaterialProgram<DeferredOpenPBRMaterialSource>> program,
    Ray ray, HitInfo hit, RayCone cone, uint2 pixel, ScenePathTracePush push,
    ViewConstants view, inout uint seed, inout DeferredLumenReceiver receiver, int fixedMetalness)
{
    let evaluated = program.evaluate(sceneSurfaceMaterialContextForRay(hit, cone, ray.direction, false),
        sceneMaterialInstanceRef(hit.materialIndex));
    program.program.applyEvaluatedFrame(hit);
    seed = program.program.evaluatedSeed();
    SceneSurfaceSummary summary = program.program.surfaceSummary();
    if (summary.unlit) { return summary.baseColor; }

    float3 viewDirection = -ray.direction;
#if MATERIAL_CLASS != 2 && !METALLIC_DEFERRED_TERRAIN_ONLY
    uint packedFoliageTint = (program.program.material.params.w > 0.5f && program.program.material.diffuseTransmission.w > 0.0f)
        ? packFoliageTint(max(program.program.material.diffuseTransmission.rgb, float3(0.0f)) *
            saturate(program.program.material.diffuseTransmission.w))
        : 0u;
    float3 radiance = evaluateFastOpaqueOpenPBRDirect(
        evaluated.closure.inputs, evaluated.emission, hit.position, viewDirection, pixel, packedFoliageTint);
#else
    float3 radiance = evaluateFastOpaqueOpenPBRDirect(
        evaluated.closure.inputs, evaluated.emission, hit.position, viewDirection, pixel);
#endif

    const bool hasEnvironment = push.environmentMode != kEnvironmentModeDisabled && push.environmentIntensity > 0.0;
    const bool replaceDiffuse = kExportLumenReceivers;
#if METALLIC_DEFERRED_RETAIN_ENVIRONMENT_DIFFUSE
    const bool useEnvironmentDiffuse = hasEnvironment;
#else
    const bool useEnvironmentDiffuse = hasEnvironment && !replaceDiffuse;
#endif
    if (hasEnvironment || replaceDiffuse) {
        float3 normal = hit.normal;
        float roughness = saturate(summary.roughness);
        float NoV = max(dot(normal, viewDirection), 0.06);
#if MATERIAL_CLASS == 1
        float3 f0 = summary.dielectricReflectance;
#elif MATERIAL_CLASS == 2
        float3 f0 = summary.baseColor;
#else
        const bool isDielectric = (fixedMetalness == 0);
        const bool isConductor = (fixedMetalness == 1);
        DeferredInput conductorFraction = DeferredInput(summary.conductorFraction);
        float3 f0 = isDielectric ? summary.dielectricReflectance :
            (isConductor ? summary.baseColor : lerp(summary.dielectricReflectance, summary.baseColor, conductorFraction));
#endif
        DeferredColor specularWeight = DeferredColor(saturate(approxSpecularIntegralGGX(f0,
            max(roughness * roughness, 0.0001), NoV)));
#if MATERIAL_CLASS == 1
#if METALLIC_DEFERRED_RUNTIME_PRECISION && METALLIC_WORKING_SPACE_ACESCG
        DeferredWeight diffuseWeight = deferredPrecisionRoundTrip(DeferredWeight(saturate(summary.diffuseWeight)), kDeferredUseFP16Precision);
#else
        DeferredWeight diffuseWeight = DeferredWeight(saturate(summary.diffuseWeight));
#endif
#if !METALLIC_DEFERRED_TERRAIN_ONLY
        float3 diffuse = evaluateDeferredDiffuseWithFoliage(diffuseWeight, DeferredColor(summary.baseColor), specularWeight,
            packedFoliageTint, 1.0f, summary.occlusion, normal, push, replaceDiffuse, useEnvironmentDiffuse, receiver);
#else
        float3 diffuse = evaluateDeferredDiffuse(diffuseWeight, DeferredColor(summary.baseColor), specularWeight,
            summary.occlusion, normal, push, replaceDiffuse, useEnvironmentDiffuse, receiver);
#endif
#elif MATERIAL_CLASS == 2
        float3 diffuse = float3(0.0);
#else
        float3 diffuse = float3(0.0);
        if (!isConductor) {
#if METALLIC_DEFERRED_RUNTIME_PRECISION && METALLIC_WORKING_SPACE_ACESCG
            bool useFP16Precision = kDeferredUseFP16Precision;
            DeferredWeight diffuseWeight = deferredPrecisionRoundTrip(DeferredWeight(saturate(summary.diffuseWeight)), useFP16Precision) *
                (DeferredWeight(1.0) - conductorFraction);
            diffuseWeight = deferredPrecisionRoundTrip(diffuseWeight, useFP16Precision);
#else
            DeferredWeight diffuseWeight = DeferredWeight(saturate(summary.diffuseWeight)) *
                (DeferredWeight(1.0) - conductorFraction);
#endif
#if !METALLIC_DEFERRED_TERRAIN_ONLY
            diffuse = evaluateDeferredDiffuseWithFoliage(diffuseWeight, DeferredColor(summary.baseColor), specularWeight,
                packedFoliageTint, 1.0f - float(conductorFraction), summary.occlusion, normal, push, replaceDiffuse, useEnvironmentDiffuse, receiver);
#else
            diffuse = evaluateDeferredDiffuse(diffuseWeight, DeferredColor(summary.baseColor), specularWeight,
                summary.occlusion, normal, push, replaceDiffuse, useEnvironmentDiffuse, receiver);
#endif
        }
#endif
        if (replaceDiffuse) {
            receiver.positionAndDepth = float4(hit.position, cameraLinearDepth(hit.position, view));
            receiver.normal = normal;
#if METALLIC_DEFERRED_LUMEN_SPECULAR
            if (!summary.numericalEnvironment) {
                receiver.specularAndRoughness = float4(float3(specularWeight) * summary.occlusion, roughness);
            }
#endif
        }
        if (!hasEnvironment) { return radiance; }
        float3 specular = 0.0;
#if !(METALLIC_DEFERRED_LUMEN_RECEIVERS && METALLIC_DEFERRED_LUMEN_SPECULAR)
        specular = realtimeEnvironmentSpecular(reflect(-viewDirection, normal), roughness, push) * float3(specularWeight);
#endif
        radiance += (diffuse + specular) * summary.occlusion;
    }
    return radiance;
}
#endif

[ForceInline]
public float3 shadeVisibilitySurface(Ray ray, HitInfo hit, uint2 pixel, float2 samplePixel,
    ScenePathTracePush push, ViewConstants view, inout uint seed, inout DeferredLumenReceiver receiver,
    Metallic.TerrainVT::TerrainVTProjection terrainVTProjection, int fixedMetalness = -1, bool opaquePrimary = false)
{
    RayCone cone = propagateRayCone(primaryRayConeFromPixel(samplePixel, view), hit.t);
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
#if METALLIC_DEFERRED_FAST_PATH && !METALLIC_CUSTOM_MATERIALS && MATERIAL_CLASS >= 1 && MATERIAL_CLASS <= 3
    return shadeFastOpaqueOpenPBRVisibilitySurface(program, ray, hit, cone, pixel, push, view, seed, receiver, fixedMetalness);
#else
    return shadeSceneVisibilitySurface(program, ray, hit, cone, samplePixel, push, seed, receiver, fixedMetalness, opaquePrimary, true);
#endif
#endif
}

[ForceInline]
public float3 shadeVisibilitySurface(Ray ray, HitInfo hit, uint2 pixel, float2 samplePixel,
    ScenePathTracePush push, inout uint seed, inout DeferredLumenReceiver receiver,
    Metallic.TerrainVT::TerrainVTProjection terrainVTProjection, int fixedMetalness = -1, bool opaquePrimary = false)
{
    return shadeVisibilitySurface(ray, hit, pixel, samplePixel, push, sceneView(), seed, receiver,
        terrainVTProjection, fixedMetalness, opaquePrimary);
}
} // namespace Metallic.VisibilityLighting
