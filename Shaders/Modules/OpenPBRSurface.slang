#language slang 2026
module OpenPBRSurface;

import Core;
import OpenPBR;
import OpenPBRClosure;
import OpenPBRTextureLUT;
import MaterialProgram;
import SurfaceLighting;
import SceneSurface;
import SceneSurfaceMaterial;
import Material;
import OpenPBRMaterialParameters;
import RTXCRMaterialParameters;
import ScenePathTypes;
import ScenePathMath;
import MaterialTextureDecode;
import TerrainCliffNoise;
#ifndef METALLIC_PT_OPAQUE_ONLY
#define METALLIC_PT_OPAQUE_ONLY 0
#endif
#if METALLIC_TERRAIN_VT && METALLIC_REALTIME_DEFERRED
import TerrainVirtualTexture;
#endif
import Lighting;
import WorkingColor;
#if METALLIC_REALTIME_DEFERRED
import ProjectedDecals;
import CharacterDynamicWrinkles;
#endif
#if METALLIC_CUSTOM_MATERIALS
import SlabClosure;
__include "GF2ToonSurface.slang";
#endif

#ifndef METALLIC_DEFERRED_FAST_PATH
#define METALLIC_DEFERRED_FAST_PATH 0
#endif

#ifndef METALLIC_DEFERRED_TERRAIN_ONLY
#define METALLIC_DEFERRED_TERRAIN_ONLY 0
#endif

#ifndef METALLIC_DEFERRED_NO_TERRAIN_LAYERS
#define METALLIC_DEFERRED_NO_TERRAIN_LAYERS 0
#endif

#ifndef METALLIC_DEFERRED_VOXEL_ONLY
#define METALLIC_DEFERRED_VOXEL_ONLY 0
#endif

#ifndef METALLIC_DEFERRED_TRIANGLE_ONLY
#define METALLIC_DEFERRED_TRIANGLE_ONLY 0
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

#ifndef METALLIC_PROGRAM_HAS_VIEW_DIR_TS
#define METALLIC_PROGRAM_HAS_VIEW_DIR_TS METALLIC_CUSTOM_MATERIALS
#endif

#ifndef METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES
#if METALLIC_REALTIME_DEFERRED && METALLIC_CUSTOM_MATERIALS && !METALLIC_DEFERRED_FAST_PATH
#define METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES 1
#else
#define METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES 0
#endif
#endif

namespace Metallic.SceneOpenPBR
{
using Metallic;
using Metallic.Material;
using Metallic.OpenPBR;
using Metallic.Lighting;
using Metallic.SceneSurface;



[ForceInline]
public float4 sampleOpenPBRLut2D(int lutId, float2 uv)
{
    let resources = getSceneResourceParameterField<SceneOpenPBRLUTResourceParameters>(kSceneOpenPBRLUTsOffset);
    let texture = ResourceHandle<Texture2D<float4>>(
        resolveUniform(resources.openPBRLut2D.resource).Load<uint>(
            resources.openPBRLut2D.byteOffset + openPBRLut2DSlot(lutId) * sizeof(uint)));
    return sampleOpenPBRTexture2D(resolveUniform(texture), resolveUniform(resources.openPBRLutSampler), uv);
}

[ForceInline]
public float4 sampleOpenPBRLut3D(int lutId, float3 uvw)
{
    let resources = getSceneResourceParameterField<SceneOpenPBRLUTResourceParameters>(kSceneOpenPBRLUTsOffset);
    let texture = ResourceHandle<Texture3D<float4>>(
        resolveUniform(resources.openPBRLut3D.resource).Load<uint>(
            resources.openPBRLut3D.byteOffset + openPBRLut3DSlot(lutId) * sizeof(uint)));
    return sampleOpenPBRTexture3D(resolveUniform(texture), resolveUniform(resources.openPBRLutSampler), uvw);
}

// The closure module receives a statically specialized BSDF LUT context.
// Tests can supply a concrete context without importing this program's resources.
public struct SceneOpenPBRContext : IOpenPBRContext
{
#if (defined(METALLIC_OPENPBR_CUSTOM_LAYERS) && METALLIC_OPENPBR_CUSTOM_LAYERS) || (!defined(METALLIC_OPENPBR_CUSTOM_LAYERS) && METALLIC_CUSTOM_MATERIALS)
    public static const bool kEnableSheenAndCoat = true;
#else
    public static const bool kEnableSheenAndCoat = false;
#endif
    public static const bool kEnableDispersion = false;
    public static const bool kEnableThinFilm = false;
    public static const bool kEnableSampling = true;
    public static bool enableSheenAndCoat()
    {
        return kEnableSheenAndCoat;
    }
    public static bool enableDispersion() { return false; }
    public static bool enableTranslucency() { return true; }
    public static bool enableMetallic() { return true; }
    public float4 sample2D(int id, float2 uv) { return sampleOpenPBRLut2D(id, uv); }
    public float4 sample3D(int id, float3 uvw) { return sampleOpenPBRLut3D(id, uvw); }
};
#if METALLIC_PT_OPAQUE_ONLY
public struct SceneOpenPBROpaqueContext : IOpenPBRContext
{
    public static const bool kEnableSheenAndCoat = SceneOpenPBRContext.kEnableSheenAndCoat;
    public static const bool kEnableDispersion = false;
    public static const bool kEnableThinFilm = false;
    public static const bool kEnableSampling = true;
    public static bool enableSheenAndCoat() { return SceneOpenPBRContext.enableSheenAndCoat(); }
    public static bool enableDispersion() { return false; }
    public static bool enableTranslucency() { return false; }
    public static bool enableMetallic() { return true; }
    public float4 sample2D(int id, float2 uv) { return sampleOpenPBRLut2D(id, uv); }
    public float4 sample3D(int id, float3 uvw) { return sampleOpenPBRLut3D(id, uvw); }
};
public typealias SceneOpenPBRActiveContext = SceneOpenPBROpaqueContext;
#else
public typealias SceneOpenPBRActiveContext = SceneOpenPBRContext;
#endif
public typealias SceneOpenPBRClosure = OpenPBRClosure<SceneOpenPBRActiveContext>;
public typealias SceneOpenPBRPreparedClosure = OpenPBRPreparedClosure<SceneOpenPBRActiveContext>;


public static const uint kOpenPBRDebugViewFinal = 0u;
public static const uint kOpenPBRDebugViewGeometryNormal = 1u;
public static const uint kOpenPBRDebugViewShadingNormal = 2u;
public static const uint kOpenPBRDebugViewMappedNormal = 3u;
public static const uint kOpenPBRDebugViewTangent = 4u;
public static const uint kOpenPBRDebugViewBitangent = 5u;
public static const uint kOpenPBRDebugViewTangentHandedness = 6u;
public static const uint kOpenPBRDebugViewTexcoord = 7u;
public static const uint kOpenPBRDebugViewFrontFace = 8u;
public static const uint kOpenPBRDebugViewMaterial = 9u;
public static const uint kOpenPBRDebugViewInstance = 10u;
public static const uint kOpenPBRDebugViewTriangle = 11u;
public static const uint kOpenPBRDebugViewBaseColor = 12u;
public static const uint kOpenPBRDebugViewNormalTexture = 13u;
public static const uint kOpenPBRDebugViewShadowTransmittance = 14u;
public static const uint kOpenPBRDebugViewShadingSide = 15u;
public static const uint kOpenPBRDebugViewRoughness = 16u;
public static const uint kOpenPBRDebugDisableNormalMap = 1u << 0u;
public static const uint kOpenPBRDebugForceGeometryNormal = 1u << 1u;
public static const uint kOpenPBRDebugDisableMaterialTextures = 1u << 2u;
public static const uint kOpenPBRDebugDisableDirectLighting = 1u << 3u;
public static const uint kOpenPBRDebugUseOpaqueShadows = 1u << 4u;
public static const uint kOpenPBRDebugDisableTransmission = 1u << 5u;
public static const uint kOpenPBRDebugDisableShadows = 1u << 6u;
public static const uint kOpenPBRDebugDisableVolumeAttenuation = 1u << 7u;

public bool openPbrDebugFlag(ScenePathTracePush push, uint flag)
{
    return (push.debugFlags & flag) != 0u;
}

public float3 openPbrDebugIdColor(uint id)
{
    uint value = Metallic::hash(id + 1u);
    return float3(
        float(value & 0xffu),
        float((value >> 8u) & 0xffu),
        float((value >> 16u) & 0xffu)) / 255.0;
}

// Statically supplied resource access. The test provider uses actual GPU data
// and counts logical texture reads without adding counters to production.
public interface ISceneMaterialTextureSource
{
    public associatedtype Sampler : IMaterialTextureSampler;
    public Sampler makeSampler(ScenePathTracePush push, float isotropicLod0, bool deterministicMip0, uint seed);
    public bool hasTextures(Sampler sampler);
    // The provider owns slot validity; leaves value untouched and returns false when unbound.
    // Callers supply a sampler with resolved isotropicLod0 unless deterministicMip0.
    public bool trySampleTexture(MaterialTextureInfo textureInfo, float2 uv,
        inout Sampler sampler, inout float4 value);
    public void sampleTerrainWeightPair(MaterialTextureInfo first, MaterialTextureInfo second, float2 uv,
        MaterialTextureSampler sampler, out float4 firstWeights, out float4 secondWeights);
};

public interface IOpenPBRMaterialSource : ISceneMaterialTextureSource
{
    public associatedtype Context : IOpenPBRContext;
    public Context context();
    public OpenPBRMaterialParameters loadParameters(MaterialInstanceRef instance);
    public ByteAddressBuffer terrainBindingBuffer();
};

public struct SceneMaterialTextureSource : ISceneMaterialTextureSource
{
    public typealias Sampler = SceneDefaultMaterialTextureSampler;
    public Sampler makeSampler(ScenePathTracePush push, float isotropicLod0, bool deterministicMip0, uint seed)
    {
        return makeSceneMaterialTextureSamplerResolved(push, isotropicLod0, deterministicMip0, seed);
    }
    public bool hasTextures(Sampler sampler) { return sampler.hasTextures(); }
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

public struct SceneOpenPBRMaterialSource : IOpenPBRMaterialSource
{
    public typealias Sampler = SceneDefaultMaterialTextureSampler;
    public Sampler makeSampler(ScenePathTracePush push, float isotropicLod0, bool deterministicMip0, uint seed)
    {
        return makeSceneMaterialTextureSamplerResolved(push, isotropicLod0, deterministicMip0, seed);
    }
    public bool hasTextures(Sampler sampler) { return sampler.hasTextures(); }
    public typealias Context = SceneOpenPBRActiveContext;
    public Context context() { return SceneOpenPBRActiveContext(); }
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

internal void applySceneSurfaceNormalSample(inout EvaluatedSurfaceFrame frame, float3 geometryNormal,
    inout float4 normalSample, float normalScale,
    ScenePathTracePush push, float3 rayDirection, bool faceForwardNormal, bool applyDebugNormalOverrides)
{
    if (applyDebugNormalOverrides && (openPbrDebugFlag(push, kOpenPBRDebugDisableNormalMap) ||
        openPbrDebugFlag(push, kOpenPBRDebugDisableMaterialTextures))) {
        normalSample = float4(0.5, 0.5, 1.0, 1.0);
    }
    frame.normal = applyNormalMap(frame.normal, geometryNormal, frame.tangent, frame.bitangent,
        normalSample, normalScale);
    if (applyDebugNormalOverrides && openPbrDebugFlag(push, kOpenPBRDebugForceGeometryNormal)) {
        frame.normal = geometryNormal;
        float3 referenceAxis = abs(frame.normal.z) < 0.999 ? float3(0, 0, 1) : float3(0, 1, 0);
        float3 fallbackTangent = Metallic::safeNormalize(cross(referenceAxis, frame.normal), float3(1, 0, 0));
        float3 tangent = frame.tangent.xyz - frame.normal * dot(frame.normal, frame.tangent.xyz);
        tangent = Metallic::safeNormalize(tangent, fallbackTangent);
        float tangentSign = frame.tangent.w >= 0.0 ? 1.0 : -1.0;
        frame.tangent = float4(tangent, tangentSign);
        frame.bitangent = Metallic::safeNormalize(cross(frame.normal, tangent) * tangentSign,
            cross(frame.normal, fallbackTangent));
    }
    // Apply the per-pass face-forward policy only after authored TBN mapping.
    if (faceForwardNormal) {
        frame.normal = faceForwardShadingNormal(frame.normal, geometryNormal, rayDirection);
#if METALLIC_REALTIME_DEFERRED
        frame.normal = ensureShadingNormalVisible(frame.normal, -rayDirection, 0.06);
#endif
    }
}

internal void resolveSceneSurfaceNormalFrame<TSource : ISceneMaterialTextureSource>(
    inout EvaluatedSurfaceFrame frame, float3 geometryNormal, float2 texcoord,
    MaterialTextureInfo normalTexture, float normalScale,
    ScenePathTracePush push, float3 rayDirection,
    bool faceForwardNormal, bool applyDebugNormalOverrides,
    TSource source, inout TSource.Sampler sampler, out float4 normalSample)
{
    normalSample = float4(0.5, 0.5, 1.0, 1.0);
    if (source.hasTextures(sampler)) {
        source.trySampleTexture(normalTexture, texcoord, sampler, normalSample);
    }
    applySceneSurfaceNormalSample(frame, geometryNormal, normalSample, normalScale, push, rayDirection,
        faceForwardNormal, applyDebugNormalOverrides);
}

public void resolveSceneSurfaceNormal<TSource : ISceneMaterialTextureSource>(
    inout HitInfo hit, MaterialTextureInfo normalTexture, float normalScale,
    ScenePathTracePush push, float3 rayDirection,
    bool faceForwardNormal, bool applyDebugNormalOverrides,
    TSource source, inout TSource.Sampler sampler, out float4 normalSample)
{
    EvaluatedSurfaceFrame frame = {hit.normal, hit.tangent, hit.bitangent};
    resolveSceneSurfaceNormalFrame(frame, hit.geometryNormal, hit.texcoord, normalTexture, normalScale,
        push, rayDirection, faceForwardNormal, applyDebugNormalOverrides, source, sampler, normalSample);
    hit.normal = frame.normal;
    hit.tangent = frame.tangent;
    hit.bitangent = frame.bitangent;
}

public struct TerrainLayerSurfaceValues
{
    public float3 baseColor;
    public float roughness;
    public float3 normalTS;
    public bool enabled;
};

internal struct TerrainCliffProjection
{
    float3 weights;
    float3 phase;
    float tint;
    float worldLod;
};

internal static const float kTerrainWeightCutoff = 0.001f;

internal TerrainCliffProjection terrainCliffProjection(SurfaceMaterialContext context, RayCone rayCone, float3 rayDirection)
{
    TerrainCliffProjection projection;
    float3 absNormal = abs(context.shadingNormalWS);
    float3 absNormal2 = absNormal * absNormal;
    float3 axes = absNormal2 * absNormal2 * absNormal2;
    float3 weights = axes / ((axes.x + axes.z) + axes.y);
    weights = select(weights < float3(kTerrainWeightCutoff), float3(0.0f), weights);
    projection.weights = weights / ((weights.x + weights.z) + weights.y);
    // Cycles authored the noise and its color channels in X, Z, Y order.
    float4 phaseTint = Metallic.TerrainCliff.cliffPhaseAndTint(context.positionWS.xzy);
    projection.phase = phaseTint.xzy;
    projection.tint = phaseTint.w;
    float grazing = sqrt(max(abs(dot(rayDirection, context.geometryNormalWS)), 0.000001));
    projection.worldLod = Metallic.ScenePath.safeLog2(max(abs(rayCone.width), 0.000001) / grazing);
    return projection;
}

internal MaterialTextureInfo terrainProjectionTexture(MaterialTextureInfo texture)
{
    // Projection coordinates already include the tile scale and phase. Keep the color flags.
    texture.transform0.xyz = float3(1.0, 0.0, 0.0);
    texture.transform1.xyz = float3(0.0, 1.0, 0.0);
    return texture;
}

internal float3 terrainProjectedNormal(float3 normal, float3 axisU, float3 axisV, float3 sample, float strength)
{
    // The source normal node uses the unwarped UV basis. The affine chart's
    // +U tangent follows constant V on the smooth terrain tangent plane.
    float handedness = dot(cross(axisU, axisV), normal) < 0.0 ? -1.0 : 1.0;
    float3 tangent = Metallic::safeNormalize(cross(axisV, normal) * handedness, axisU);
    float3 bitangent = cross(normal, tangent) * handedness;
    float3 decoded = 2.0 * (sample - 0.5);
    decoded.xy *= strength;
    decoded.z = lerp(1.0, decoded.z, saturate(strength));
    return Metallic::safeNormalize(tangent * decoded.x + bitangent * decoded.y + normal * decoded.z, normal);
}

internal float sampleTerrainRoughness<TSource : ISceneMaterialTextureSource>(
    MaterialTextureInfo texture, bool packed, float4 normalSample, bool normalSampled, float2 uv,
    TSource source, inout TSource.Sampler sampler)
{
    if (packed && sampler.usesDeterministicFilter()) {
#if !METALLIC_DEFERRED_FAST_PATH
        // Preserve the random dimensions consumed by an independent deterministic sample.
        if (normalSampled) { sampler.advanceDeterministicRng(); }
#endif
        return normalSample.a;
    }
    float4 roughness = float4(1.0);
    source.trySampleTexture(texture, uv, sampler, roughness);
    return packed ? roughness.a : roughness.r;
}

[ForceInline]
internal void accumulateTerrainCliffLayer<TSource : ISceneMaterialTextureSource>(
    TerrainLayerTextureBindings layer, bool packed, TerrainCliffProjection projection, float weight,
    SurfaceMaterialContext context, TSource source, inout TSource.Sampler sampler, inout TerrainLayerSurfaceValues values)
{
    // Order of authored UV charts is XZ, XY, ZY in Metallic's Y-up coordinates.
    const uint3 normalAxes = uint3(1u, 2u, 0u);
    const uint3 uAxes = uint3(0u, 0u, 2u);
    const uint3 vAxes = uint3(2u, 1u, 1u);
    const float3 basis[3] = {float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1)};
    let colorTexture = terrainProjectionTexture(layer.baseColor);
    let normalTexture = terrainProjectionTexture(layer.normal);
    let roughnessTexture = terrainProjectionTexture(layer.roughness);
    float3 mappedNormal = float3(0.0);
    float baseWorldLod = projection.worldLod + 0.5 * Metallic.ScenePath.safeLog2(layer.triplanar.x * layer.triplanar.y);
    for (uint chart = 0u; chart < 3u; ++chart) {
        uint axis = normalAxes[chart];
        float contribution = weight * projection.weights[axis];
        if (contribution < kTerrainWeightCutoff) { continue; }
        uint u = uAxes[chart];
        uint v = vAxes[chart];
        float2 uv = float2(context.positionWS[u], context.positionWS[v]) * layer.triplanar.xy +
            float2(projection.phase[u], projection.phase[v]);
        // Source image UVs increase up. The engine reads PNG rows from the top.
        uv.y = -uv.y;
        TSource.Sampler chartSampler = sampler;
        chartSampler.setLod0(baseWorldLod + 0.5 * Metallic.ScenePath.safeLog2(abs(context.geometryNormalWS[axis])));
        float4 color = float4(1.0);
        bool colorSampled = source.trySampleTexture(colorTexture, uv, chartSampler, color);
        float3 linearColor = colorSampled ? materialTextureColor(color.rgb, colorTexture.transform0.w) : float3(1.0);
        values.baseColor += contribution * lerp(layer.triplanarBaseColor.rgb, linearColor, layer.triplanar.w) * projection.tint;
        float4 normal = float4(0.5, 0.5, 1.0, 1.0);
        bool normalSampled = source.trySampleTexture(normalTexture, uv, chartSampler, normal);
        mappedNormal += contribution * terrainProjectedNormal(context.shadingNormalWS, basis[u], basis[v], normal.xyz, layer.triplanar.z);
        float roughness = sampleTerrainRoughness(roughnessTexture, packed, normal, normalSampled, uv, source, chartSampler);
        uint chartSeed = 0u;
        chartSampler.writeBackSeed(chartSeed);
        sampler.setSeed(chartSeed);
        values.roughness += contribution * roughness;
    }
    // Preserve the existing OpenPBR mapped-normal and debug path. Converting
    // the sum to the hit's basis preserves the world-space blend.
    values.normalTS += float3(dot(mappedNormal, context.tangentWS.xyz), dot(mappedNormal, context.bitangentWS()), dot(mappedNormal, context.shadingNormalWS));
}

internal TerrainLayerSurfaceValues evaluateTerrainLayerSurfaceContext<TSource : ISceneMaterialTextureSource>(
    ByteAddressBuffer layerMaterials, uint byteOffset, SurfaceMaterialContext context, ScenePathTracePush push, RayCone rayCone,
    float3 rayDirection, TSource source, inout uint seed)
{
    TSource.Sampler sampler = source.makeSampler(push, context.isotropicLod0, false, seed);
    let bindings = layerMaterials.Load<TerrainLayerMaterialHeader>(byteOffset);
    float4 sampledWeights[2];
    if (bindings.settings.z == 2u) {
        source.sampleTerrainWeightPair(bindings.weightMaps[0], bindings.weightMaps[1], context.texCoord0,
            sampler.asDeterministic(), sampledWeights[0], sampledWeights[1]);
    } else {
        sampledWeights[0] = float4(0.0);
        source.trySampleTexture(bindings.weightMaps[0], context.texCoord0, sampler, sampledWeights[0]);
        sampledWeights[1] = float4(0.0);
    }
    float4 layerWeights[2] = {float4(0.0), float4(0.0)};
    for (uint i = 0u; i < bindings.settings.x; ++i) {
        uint slot = bindings.weightSlots[i / 4u][i % 4u];
        layerWeights[i / 4u][i % 4u] = max(sampledWeights[slot / 4u][slot % 4u], 0.0);
    }
    float total = dot(layerWeights[0], float4(1.0)) + dot(layerWeights[1], float4(1.0));
    if (total > 0.0) {
        float invTotal = 1.0 / total;
        layerWeights[0] *= invTotal;
        layerWeights[1] *= invTotal;
        layerWeights[0] = select(layerWeights[0] < float4(kTerrainWeightCutoff), float4(0.0), layerWeights[0]);
        layerWeights[1] = select(layerWeights[1] < float4(kTerrainWeightCutoff), float4(0.0), layerWeights[1]);
        float prunedTotal = dot(layerWeights[0], float4(1.0)) + dot(layerWeights[1], float4(1.0));
        if (prunedTotal > 0.0) {
            float invPruned = 1.0 / prunedTotal;
            layerWeights[0] *= invPruned;
            layerWeights[1] *= invPruned;
        }
    } else {
        uint defaultLayer = bindings.settings.y;
        layerWeights[defaultLayer / 4u][defaultLayer % 4u] = 1.0;
    }

    TerrainLayerSurfaceValues values = {};
    values.enabled = true;
    const float3 neutralNormal = float3(0.0, 0.0, 1.0);
    TerrainCliffProjection projection = {};
    bool projectionResolved = false;
    for (uint i = 0u; i < bindings.settings.x; ++i) {
        float weight = layerWeights[i / 4u][i % 4u];
        if (weight == 0.0) { continue; }
        let layer = layerMaterials.Load<TerrainLayerTextureBindings>(
            byteOffset + sizeof(TerrainLayerMaterialHeader) + i * sizeof(TerrainLayerTextureBindings));
        bool packed = (bindings.settings.w & (1u << (kTerrainPackedRoughnessShift + i))) != 0u;
        if ((bindings.settings.w & (1u << i)) != 0u) {
            if (!projectionResolved) {
                projection = terrainCliffProjection(context, rayCone, rayDirection);
                projectionResolved = true;
            }
            accumulateTerrainCliffLayer(layer, packed, projection, weight, context, source, sampler, values);
            continue;
        }
        float4 colorSample = float4(1.0);
        bool colorSampled = source.trySampleTexture(layer.baseColor, context.texCoord0, sampler, colorSample);
        values.baseColor += weight * (colorSampled ? materialTextureColor(colorSample.rgb, layer.baseColor.transform0.w)
            : float3(1.0));
        float4 normalSample = float4(0.5, 0.5, 1.0, 1.0);
        bool normalSampled = source.trySampleTexture(layer.normal, context.texCoord0, sampler, normalSample);
        values.normalTS += weight * Metallic::safeNormalize(normalSample.xyz * 2.0 - 1.0, neutralNormal);
        float roughness = sampleTerrainRoughness(layer.roughness, packed, normalSample, normalSampled, context.texCoord0, source, sampler);
        values.roughness += weight * roughness;
    }
    sampler.writeBackSeed(seed);
    values.normalTS = Metallic::safeNormalize(values.normalTS, neutralNormal);
    return values;
}

public TerrainLayerSurfaceValues evaluateTerrainLayerSurface<TSource : ISceneMaterialTextureSource>(
    ByteAddressBuffer layerMaterials, uint byteOffset, HitInfo hit, ScenePathTracePush push, RayCone rayCone,
    float3 rayDirection, TextureFootprint footprint, TSource source, inout uint seed)
{
    return evaluateTerrainLayerSurfaceContext(layerMaterials, byteOffset, sceneSurfaceMaterialContext(hit, footprint),
        push, rayCone, rayDirection, source, seed);
}

internal float3 modulateSceneMaterialColor(float3 workingFactor, float3 textureSample,
    MaterialTextureInfo textureInfo, bool sampled, bool disableTextures)
{
    // CPU-authored factors already use the working color space. A fallback is
    // the multiplicative identity, with no texture flags or color conversion.
    if (!sampled || disableTextures) { return workingFactor; }
    return materialTextureModulate(workingFactor, textureSample, textureInfo.transform0.w);
}

internal OpenPBRClosure<TSource.Context> resolveOpenPBRInputsResolved<TSource : IOpenPBRMaterialSource>(
    SurfaceMaterialContext context,
    uint materialIndex,
    inout EvaluatedSurfaceFrame frame,
    inout OpenPBRMaterialParameters material,
    ScenePathTracePush push,
    RayCone rayCone,
    float3 rayDirection,
    inout TSource.Sampler sampler, TSource source, float3 authoredNormal, bool faceForwardNormal,
    int fixedMetalness = -1, bool opaquePrimary = false, uint2 rasterPixel = uint2(0),
    uint rasterSourceMaterial = 0xffffffffu,
    TerrainLayerSurfaceValues terrain = {},
    float specularAaVariance = 0.0)
{
#if METALLIC_CUSTOM_MATERIALS
    MaterialValueTextureContext valueContext;
    valueContext.normalizedRayLod = sampler.lod0();
    valueContext.textureCount = push.materialTextureCount;
#if METALLIC_PROGRAM_HAS_VIEW_DIR_TS || METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES
    {
        float3 smoothN = Metallic::safeNormalize(authoredNormal, context.geometryNormalWS);
        if (faceForwardNormal) { smoothN = faceForwardShadingNormal(smoothN, context.geometryNormalWS, rayDirection); }
        float3 refAxis = abs(smoothN.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
        float3 fallbackT = Metallic::safeNormalize(cross(refAxis, smoothN), float3(1.0, 0.0, 0.0));
        float3 orthoT = Metallic::safeNormalize(frame.tangent.xyz - smoothN * dot(smoothN, frame.tangent.xyz), fallbackT);
        float tSign = frame.tangent.w >= 0.0 ? 1.0 : -1.0;
        float3 orthoB = Metallic::safeNormalize(frame.bitangent - smoothN * dot(smoothN, frame.bitangent), cross(smoothN, orthoT) * tSign);
        float3 viewWS = -rayDirection;
        valueContext.viewDirectionTS = Metallic::safeNormalize(
            float3(dot(viewWS, orthoT), dot(viewWS, orthoB), dot(viewWS, smoothN)),
            float3(0.0, 0.0, 1.0));
    }
#else
    valueContext.viewDirectionTS = float3(0.0, 0.0, 1.0);
#endif
    MaterialValueOpenPBRInputs surface = defaultMaterialValueOpenPBRInputs();
    float2 materialEvalUv = context.texCoord0;
#if METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES
    if (!openPbrDebugFlag(push, kOpenPBRDebugDisableMaterialTextures)) {
        materialEvalUv = Metallic.CharacterWrinkles::computeDynamicEyeRefractedUv(
            materialIndex, context.texCoord0, valueContext.viewDirectionTS);
    }
#endif
    material = evaluateMaterialValue(materialIndex, context.positionWS, context.geometryNormalWS, materialEvalUv, material, valueContext, surface);
#if METALLIC_PROGRAM_HAS_COAT || METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES
    float3 coatNormalWS = frame.normal;
#endif
    if (surface.hasNormal && !openPbrDebugFlag(push, kOpenPBRDebugDisableNormalMap) &&
        !openPbrDebugFlag(push, kOpenPBRDebugDisableMaterialTextures) &&
        !openPbrDebugFlag(push, kOpenPBRDebugForceGeometryNormal)) {
        // Graph normals replace the legacy map, using stable authored TBN before face-forward.
        frame.normal = applyNormalMap(authoredNormal, context.geometryNormalWS, frame.tangent, frame.bitangent,
            float4(Metallic::safeNormalize(surface.normalTS, float3(0,0,1)) * 0.5 + 0.5, 1), 1.0);
        if (faceForwardNormal) { frame.normal = faceForwardShadingNormal(frame.normal, context.geometryNormalWS, rayDirection); }
#if METALLIC_PROGRAM_HAS_COAT || METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES
        coatNormalWS = frame.normal;
#endif
    }
#if METALLIC_PROGRAM_HAS_COAT
    if (surface.hasCoatNormal && !openPbrDebugFlag(push, kOpenPBRDebugDisableNormalMap) &&
        !openPbrDebugFlag(push, kOpenPBRDebugDisableMaterialTextures) &&
        !openPbrDebugFlag(push, kOpenPBRDebugForceGeometryNormal)) {
        coatNormalWS = applyNormalMap(authoredNormal, context.geometryNormalWS, frame.tangent, frame.bitangent,
            float4(Metallic::safeNormalize(surface.coatNormalTS, float3(0,0,1)) * 0.5 + 0.5, 1), 1.0);
        if (faceForwardNormal) { coatNormalWS = faceForwardShadingNormal(coatNormalWS, context.geometryNormalWS, rayDirection); }
    }
#endif
#endif
    bool baseColorSampled = false;
    bool emissiveSampled = false;
    bool specularColorSampled = false;
    float4 baseColorSample = float4(1.0);
    float4 metallicRoughnessSample = float4(1.0);
    float4 emissiveSample = float4(1.0);
    float4 occlusionSample = float4(1.0);
    float4 transmissionSample = float4(1.0);
    float4 specularSample = float4(1.0);
    float4 specularColorSample = float4(1.0);
#if !METALLIC_DEFERRED_TERRAIN_ONLY
    if (source.hasTextures(sampler)) {
        bool mrSampled = false;
#if METALLIC_DEFERRED_FAST_PATH && METALLIC_TERRAIN_VT
        if (!terrain.enabled) {
            baseColorSampled = source.trySampleTexture(material.baseColorTexture, context.texCoord0, sampler, baseColorSample);
            mrSampled = source.trySampleTexture(material.metallicRoughnessTexture, context.texCoord0, sampler, metallicRoughnessSample);
        }
#else
        baseColorSampled = source.trySampleTexture(material.baseColorTexture, context.texCoord0, sampler, baseColorSample);
        mrSampled = source.trySampleTexture(material.metallicRoughnessTexture, context.texCoord0, sampler, metallicRoughnessSample);
#endif
        emissiveSampled = source.trySampleTexture(material.emissiveTexture, context.texCoord0, sampler, emissiveSample);
        bool reuseOcclusionFromMR = mrSampled &&
            (material.occlusionTexture.textureIndex == material.metallicRoughnessTexture.textureIndex) &&
            all(material.occlusionTexture.transform0 == material.metallicRoughnessTexture.transform0) &&
            all(material.occlusionTexture.transform1 == material.metallicRoughnessTexture.transform1);
        if (reuseOcclusionFromMR) {
            occlusionSample = metallicRoughnessSample;
        } else {
            source.trySampleTexture(material.occlusionTexture, context.texCoord0, sampler, occlusionSample);
        }
        if (!opaquePrimary) {
            source.trySampleTexture(material.transmissionTexture, context.texCoord0, sampler, transmissionSample);
        }
        if (fixedMetalness != 1) {
            source.trySampleTexture(material.specularTexture, context.texCoord0, sampler, specularSample);
            specularColorSampled = source.trySampleTexture(material.specularColorTexture, context.texCoord0, sampler, specularColorSample);
        }
    }
#endif
#if METALLIC_DEFERRED_FAST_PATH
    const bool disableTextures = false;
#else
    bool disableTextures = openPbrDebugFlag(push, kOpenPBRDebugDisableMaterialTextures);
    // Keep bound-slot sampling and RNG advancement unchanged in debug mode.
    if (disableTextures) {
        baseColorSample = float4(1.0, 1.0, 1.0, 1.0);
        metallicRoughnessSample = float4(1.0, 1.0, 1.0, 1.0);
        emissiveSample = float4(1.0, 1.0, 1.0, 1.0);
        occlusionSample = float4(1.0, 1.0, 1.0, 1.0);
        transmissionSample = float4(1.0, 1.0, 1.0, 1.0);
        specularSample = specularColorSample = float4(1.0);
    }
#endif
    float3 baseColor = saturate(modulateSceneMaterialColor(material.baseColor.rgb,
        baseColorSample.rgb, material.baseColorTexture, baseColorSampled, disableTextures));
    float metallic = fixedMetalness >= 0 ? float(fixedMetalness)
        : saturate(material.params.x * metallicRoughnessSample.b);
    float roughness = clamp(material.params.y * metallicRoughnessSample.g, 0.001, 1.0);
    float transmission = opaquePrimary ? 0.0 : saturate(material.glassParams.x * transmissionSample.r);
#if !METALLIC_DEFERRED_FAST_PATH
    if (opaquePrimary || openPbrDebugFlag(push, kOpenPBRDebugDisableTransmission)) {
        transmission = 0.0;
    }
#endif
    float ior = clamp(material.glassParams.y, 1.0, 3.0);
    float3 emissive = max(modulateSceneMaterialColor(material.emissive.rgb,
        emissiveSample.rgb, material.emissiveTexture, emissiveSampled, disableTextures), float3(0.0));
#if METALLIC_CUSTOM_MATERIALS
    // Frontends author final surface inputs; texture expressions must not be multiplied twice.
    if ((surface.overrideMask & 1u) != 0u) { baseColor = material.baseColor.rgb; }
    if ((surface.overrideMask & 2u) != 0u) { metallic = saturate(material.params.x); }
    if ((surface.overrideMask & 4u) != 0u) { roughness = clamp(material.params.y, 0.001, 1.0); }
    if ((surface.overrideMask & 8u) != 0u) { emissive = material.emissive.rgb; }
#endif
    if (terrain.enabled) {
        baseColor = saturate(terrain.baseColor);
        roughness = clamp(terrain.roughness, 0.001, 1.0);
    }
#if METALLIC_REALTIME_DEFERRED
    if (specularAaVariance > 0.0) {
        float alpha = roughness * roughness;
        float alphaAA = sqrt(clamp(alpha * alpha + specularAaVariance, alpha * alpha, 1.0));
        roughness = clamp(sqrt(alphaAA), 0.001, 1.0);
    }
#endif
    if (fixedMetalness >= 0) { metallic = float(fixedMetalness); }
    if (opaquePrimary) { transmission = 0.0; }
#if METALLIC_REALTIME_DEFERRED && !METALLIC_DEFERRED_FAST_PATH
    if ((push.deferredSettings & kScenePathTraceHasDecals) != 0u &&
        material.textureParams.w < 0.5 && material.glassParams.x <= 0.0) {
        applyProjectedDecals(rasterPixel, rasterSourceMaterial, context.positionWS, context.geometryNormalWS,
            rayCone, rayDirection, push, baseColor, roughness);
    }
#endif

    OpenPBRClosure<TSource.Context> result;
    result.context = source.context();
    result.inputs = openPBRMakeDefaultResolvedInputs();
    result.occlusion = lerp(1.0, saturate(occlusionSample.r), saturate(material.textureParams.y));
    result.realtimeSubsurfaceWeight = 0.0;
    result.realtimeSubsurfaceColor = float3(1.0);
    result.realtimeSubsurfaceRadius = 0.0;

#if METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES
    // M4.3/M4.5A Dynamic Facial Wrinkles, Periocular Tear-Line Meniscus, Cheek Blush & Corneal Eye Optics
    float wrinkleCoatRoughnessDelta = 0.0;
    float periCoatWeightOverride = -1.0;
    float periCoatRoughOverride = -1.0;
    float periCoatWeightAdd = 0.0;
    bool periHasCustomCoatNormal = false;
    if (!openPbrDebugFlag(push, kOpenPBRDebugDisableNormalMap) &&
        !openPbrDebugFlag(push, kOpenPBRDebugForceGeometryNormal)) {
        // 1. HeadSkin: 6-channel dynamic wrinkles + lower-eyelid tear-line meniscus + dynamic emotional cheek blush
        let wrinkle = Metallic.CharacterWrinkles::evaluateDynamicFacialWrinkles(
            materialIndex, context.texCoord0, context.geometryNormalWS, sampler.lod0());
        if (wrinkle.active) {
            if (dot(wrinkle.normalDeltaTS, wrinkle.normalDeltaTS) > 1e-8) {
                float3 wT = Metallic::safeNormalize(
                    frame.tangent.xyz - frame.normal * dot(frame.normal, frame.tangent.xyz),
                    frame.tangent.xyz);
                float tSign = frame.tangent.w >= 0.0 ? 1.0 : -1.0;
                float3 wB = Metallic::safeNormalize(
                    frame.bitangent - frame.normal * dot(frame.normal, frame.bitangent),
                    cross(frame.normal, wT) * tSign);
                frame.normal = Metallic::safeNormalize(
                    frame.normal + wT * wrinkle.normalDeltaTS.x + wB * wrinkle.normalDeltaTS.y,
                    frame.normal);
                if (faceForwardNormal) {
                    frame.normal = faceForwardShadingNormal(frame.normal, context.geometryNormalWS, rayDirection);
                }
                // Also perturb skin oil/sebum clearcoat normal so specular sheen breaks realistically across creases
                float3 cT = Metallic::safeNormalize(
                    frame.tangent.xyz - coatNormalWS * dot(coatNormalWS, frame.tangent.xyz),
                    wT);
                float3 cB = Metallic::safeNormalize(
                    frame.bitangent - coatNormalWS * dot(coatNormalWS, frame.bitangent),
                    cross(coatNormalWS, cT) * tSign);
                coatNormalWS = Metallic::safeNormalize(
                    coatNormalWS + cT * (wrinkle.normalDeltaTS.x * 0.85) + cB * (wrinkle.normalDeltaTS.y * 0.85),
                    coatNormalWS);
                if (faceForwardNormal) {
                    coatNormalWS = faceForwardShadingNormal(coatNormalWS, context.geometryNormalWS, rayDirection);
                }
                periHasCustomCoatNormal = true;
            }
            baseColor = saturate(baseColor * wrinkle.skinColorMul);
            if (wrinkle.cavity > 1e-4) {
                result.occlusion *= (1.0 - saturate(wrinkle.cavity * 0.36));
                // Subtle warm dermal hemoglobin shadow inside compressed skin folds (never cold grey)
                float3 warmFoldTint = lerp(float3(1.0), float3(0.95, 0.81, 0.74), saturate(wrinkle.cavity * 0.52));
                baseColor *= warmFoldTint;
            }
            if (abs(wrinkle.roughnessDelta) > 1e-4 || abs(wrinkle.coatRoughDelta) > 1e-4) {
                roughness = clamp(roughness + wrinkle.roughnessDelta, 0.04, 0.98);
                wrinkleCoatRoughnessDelta = wrinkle.coatRoughDelta;
            }
            if (wrinkle.cheekBlush > 1e-4) {
                periCoatWeightAdd += 0.055 * wrinkle.cheekBlush;
            }
            if (wrinkle.tearLineWetness > 1e-4) {
                float tw = saturate(wrinkle.tearLineWetness);
                roughness = lerp(roughness, 0.14, tw * 0.75);
                periCoatWeightOverride = lerp(saturate(surface.coatWeight + periCoatWeightAdd), 0.90, tw);
                periCoatRoughOverride = lerp(clamp(surface.coatRoughness + wrinkleCoatRoughnessDelta, 0.02, 0.95), 0.028, tw);
            }
            if (wrinkle.debugAlpha > 1e-4) {
                baseColor = lerp(baseColor, saturate(wrinkle.debugTint), saturate(wrinkle.debugAlpha * 0.82));
            }
        }

        // 2. Eyes: Corneal convex dome clearcoat, concave iris stroma normal, Limbus dark ring, Iris Caustics & dynamic lid shadow
        let eyeOpt = Metallic.CharacterWrinkles::evaluateDynamicEyeOptics(
            materialIndex, context.texCoord0, valueContext.viewDirectionTS, context.geometryNormalWS, baseColor, sampler.lod0());
        if (eyeOpt.active) {
            baseColor = saturate(baseColor * eyeOpt.baseColorMul + eyeOpt.irisCausticAdd);
            float tSign = frame.tangent.w >= 0.0 ? 1.0 : -1.0;
            if (dot(eyeOpt.irisStromaNormalDeltaTS, eyeOpt.irisStromaNormalDeltaTS) > 1e-8) {
                float3 eT = Metallic::safeNormalize(
                    frame.tangent.xyz - frame.normal * dot(frame.normal, frame.tangent.xyz),
                    frame.tangent.xyz);
                float3 eB = Metallic::safeNormalize(
                    frame.bitangent - frame.normal * dot(frame.normal, frame.bitangent),
                    cross(frame.normal, eT) * tSign);
                frame.normal = Metallic::safeNormalize(
                    frame.normal + eT * eyeOpt.irisStromaNormalDeltaTS.x + eB * eyeOpt.irisStromaNormalDeltaTS.y,
                    frame.normal);
                if (faceForwardNormal) {
                    frame.normal = faceForwardShadingNormal(frame.normal, context.geometryNormalWS, rayDirection);
                }
            }
            if (dot(eyeOpt.corneaCoatNormalDeltaTS, eyeOpt.corneaCoatNormalDeltaTS) > 1e-8) {
                float3 domeBaseN = Metallic::safeNormalize(authoredNormal, context.geometryNormalWS);
                if (faceForwardNormal) {
                    domeBaseN = faceForwardShadingNormal(domeBaseN, context.geometryNormalWS, rayDirection);
                }
                float3 cT = Metallic::safeNormalize(
                    frame.tangent.xyz - domeBaseN * dot(domeBaseN, frame.tangent.xyz),
                    frame.tangent.xyz);
                float3 cB = Metallic::safeNormalize(
                    frame.bitangent - domeBaseN * dot(domeBaseN, frame.bitangent),
                    cross(domeBaseN, cT) * tSign);
                coatNormalWS = Metallic::safeNormalize(
                    domeBaseN + cT * eyeOpt.corneaCoatNormalDeltaTS.x + cB * eyeOpt.corneaCoatNormalDeltaTS.y,
                    domeBaseN);
                if (faceForwardNormal) {
                    coatNormalWS = faceForwardShadingNormal(coatNormalWS, context.geometryNormalWS, rayDirection);
                }
                periHasCustomCoatNormal = true;
            }
            periCoatWeightOverride = eyeOpt.coatWeightTarget;
            periCoatRoughOverride = eyeOpt.coatRoughnessTarget;
            if (eyeOpt.debugAlpha > 1e-4) {
                baseColor = lerp(baseColor, saturate(eyeOpt.debugTint), saturate(eyeOpt.debugAlpha * 0.80));
            }
        }
    }
#endif

    result.inputs.base_weight = 1.0;
    result.inputs.base_color = baseColor;
    // glTF specifies a Lambertian diffuse lobe, independently of GGX roughness.
    result.inputs.base_diffuse_roughness = 0.0;
    result.inputs.base_metalness = metallic;

    const float dielectricSpecularWeight = saturate(material.specular.w * specularSample.a);
    result.inputs.specular_weight = (fixedMetalness == 1) ? 1.0
        : ((fixedMetalness == 0) ? dielectricSpecularWeight : lerp(dielectricSpecularWeight, 1.0, metallic));
    const float3 dielectricSpecularColor = (fixedMetalness == 1) ? float3(1.0)
        : saturate(modulateSceneMaterialColor(material.specular.rgb,
            specularColorSample.rgb, material.specularColorTexture, specularColorSampled, disableTextures));
    result.inputs.specular_color = (fixedMetalness == 1) ? float3(1.0)
        : ((fixedMetalness == 0) ? dielectricSpecularColor : lerp(dielectricSpecularColor, float3(1.0), metallic));
    result.inputs.specular_roughness = roughness;
    result.inputs.specular_roughness_anisotropy = 0.0;
    result.inputs.specular_ior = ior;
    result.inputs.specular_anisotropy_rotation_cos_sin = float2(1.0, 0.0);

    result.inputs.transmission_weight = (fixedMetalness == 1 || opaquePrimary) ? 0.0 : transmission * (1.0 - metallic);
    result.inputs.transmission_color = (!opaquePrimary && result.inputs.transmission_weight > 0.0) ? powColor(baseColor, 0.5) : float3(1.0);
    result.inputs.transmission_depth = 0.0;
    result.inputs.transmission_scatter = float3(0.0, 0.0, 0.0);
    result.inputs.transmission_scatter_anisotropy = 0.0;

    result.inputs.subsurface_weight = 0.0;

    if (material.emissive.w != 0.0) {
        // KHR_materials_unlit: base color is the final radiance, independent of lights.
        result.inputs.base_weight = 0.0;
        result.inputs.specular_weight = 0.0;
        result.inputs.transmission_weight = 0.0;
        emissive = baseColor;
    }
    float emissionLuminance = luminanceMax(emissive);
    result.inputs.emission_luminance = emissionLuminance;
    result.inputs.emission_color = emissionLuminance > 0.0 ? emissive / emissionLuminance : float3(1.0, 1.0, 1.0);

    result.inputs.geometry_opacity = saturate(material.baseColor.a * baseColorSample.a);
    result.inputs.geometry_thin_walled = false;
#if METALLIC_DEFERRED_FAST_PATH && METALLIC_DEFERRED_VOXEL_ONLY && !METALLIC_CUSTOM_MATERIALS
    result.inputs.geometry_basis = openPBRMakeBasis(
        Metallic::safeNormalize(frame.normal, context.geometryNormalWS),
        float3(1.0, 0.0, 0.0),
        float3(0.0, 1.0, 0.0));
#else
    result.inputs.geometry_basis = openPBRMakeBasis(
        Metallic::safeNormalize(frame.normal, context.geometryNormalWS),
        Metallic::safeNormalize(frame.tangent.xyz, float3(1.0, 0.0, 0.0)),
        Metallic::safeNormalize(frame.bitangent, float3(0.0, 1.0, 0.0)));
#endif
#if METALLIC_CUSTOM_MATERIALS
#if METALLIC_PROGRAM_HAS_COAT || METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES
#if METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES
    const bool useCoatBasis = surface.hasCoatNormal || periHasCustomCoatNormal;
#else
    const bool useCoatBasis = surface.hasCoatNormal;
#endif
    result.inputs.geometry_coat_basis = useCoatBasis
        ? openPBRMakeBasis(
              Metallic::safeNormalize(coatNormalWS, context.geometryNormalWS),
              Metallic::safeNormalize(frame.tangent.xyz, float3(1.0, 0.0, 0.0)),
              Metallic::safeNormalize(frame.bitangent, float3(0.0, 1.0, 0.0)))
        : result.inputs.geometry_basis;
#if METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES
    result.inputs.coat_weight = (periCoatWeightOverride >= 0.0)
        ? saturate(periCoatWeightOverride)
        : saturate(surface.coatWeight + periCoatWeightAdd);
    result.inputs.coat_roughness = (periCoatRoughOverride >= 0.0)
        ? clamp(periCoatRoughOverride, 0.004, 0.95)
        : clamp(surface.coatRoughness + wrinkleCoatRoughnessDelta, 0.02, 0.95);
#else
    result.inputs.coat_weight = surface.coatWeight;
    result.inputs.coat_roughness = surface.coatRoughness;
#endif
    result.inputs.coat_ior = surface.coatIOR;
#else
    result.inputs.geometry_coat_basis = result.inputs.geometry_basis;
#endif
    result.inputs.base_diffuse_roughness = surface.baseDiffuseRoughness;
#if METALLIC_PROGRAM_HAS_FUZZ
    result.inputs.fuzz_weight = surface.fuzzWeight;
    result.inputs.fuzz_color = surface.fuzzColor;
    result.inputs.fuzz_roughness = surface.fuzzRoughness;
#endif
#if METALLIC_PROGRAM_HAS_ANISO
    result.inputs.specular_roughness_anisotropy = surface.specularAnisotropy;
    result.inputs.specular_anisotropy_rotation_cos_sin = dot(surface.anisotropyTangent, surface.anisotropyTangent) > 1e-12
        ? normalize(surface.anisotropyTangent) : float2(1, 0);
#endif
#if METALLIC_PROGRAM_HAS_SSS
    result.realtimeSubsurfaceWeight = surface.subsurfaceWeight;
    result.realtimeSubsurfaceColor = surface.subsurfaceColor;
    result.realtimeSubsurfaceRadius = surface.subsurfaceRadius;
#endif
    // Explicit OpenPBR volume color is applied by the interior stack, without
    // the legacy glTF base-color surface tint being applied a second time.
    if (surface.volumeColor) { result.inputs.transmission_color = float3(1); }
#endif
    return result;
}

internal bool materialNeedsRayFootprint(bool hasTextures, bool deterministicMip0)
{
#if METALLIC_CUSTOM_MATERIALS
    // Generated texture expressions have their own sampling policies, including
    // ray-cone LOD, independently of the legacy glass texture policy.
    return hasTextures;
#else
    return hasTextures && !deterministicMip0;
#endif
}

public OpenPBRClosure<TSource.Context> resolveOpenPBRInputs<TSource : IOpenPBRMaterialSource>(
    inout HitInfo hit, inout OpenPBRMaterialParameters material,
    ScenePathTracePush push, RayCone rayCone, float3 rayDirection,
    inout uint seed, TSource source, TextureFootprint footprint, float3 authoredNormal, bool faceForwardNormal)
{
    bool deterministicMip0 = materialNeedsDeterministicTextureMip0(material);
    TSource.Sampler sampler = source.makeSampler(push, footprint.isotropicLod0, deterministicMip0, seed);
    if (materialNeedsRayFootprint(source.hasTextures(sampler), deterministicMip0)) {
        footprint = resolveRayConeTextureFootprint(hit, rayCone, rayDirection, footprint);
        sampler.setLod0(footprint.isotropicLod0);
    }
    SurfaceMaterialContext context = sceneSurfaceMaterialContext(hit, footprint);
    EvaluatedSurfaceFrame frame = {hit.normal, hit.tangent, hit.bitangent};
    let closure = resolveOpenPBRInputsResolved(context, hit.materialIndex, frame, material, push, rayCone, rayDirection, sampler,
        source, authoredNormal, faceForwardNormal);
    hit.normal = frame.normal;
    hit.tangent = frame.tangent;
    hit.bitangent = frame.bitangent;
    sampler.writeBackSeed(seed);
    return closure;
}

// Program-local source state is discarded after evaluate. Closures contain only
// resolved numeric inputs; stochastic filtering never advances inside lighting.
public struct OpenPBRMaterialProgramImpl<TSource : IOpenPBRMaterialSource> : ISceneSurfaceMaterialProgram
{
    public typealias Closure = OpenPBRClosure<TSource.Context>;
    public TSource source;
    public ScenePathTracePush push;
    public RayCone rayCone;
    public float3 rayDirection;
    public float rayConeLodConstant;
    public uint seed;
    public bool faceForwardNormal;
    public bool applyDebugNormalOverrides;
    public int fixedMetalness;
    public bool opaquePrimary;
    public uint2 rasterPixel;
    public uint rasterSourceMaterial;
#if METALLIC_TERRAIN_VT && METALLIC_REALTIME_DEFERRED
    public Metallic.TerrainVT::TerrainVTProjection terrainVTProjection;
#endif
    public OpenPBRMaterialParameters material;
    public EvaluatedSurfaceFrame frame;
    public float4 normalSample;
    public SceneSurfaceSummary summary;
    public void applyEvaluatedFrame(inout HitInfo hit)
    {
        hit.normal = frame.normal;
        hit.tangent = frame.tangent;
        hit.bitangent = frame.bitangent;
    }
    public uint evaluatedSeed() { return seed; }
    public float4 sampledNormal() { return normalSample; }
    public SceneSurfaceSummary surfaceSummary() { return summary; }

    [mutating]
    public SurfaceMaterialResult<Closure> evaluate(SurfaceMaterialContext context, MaterialInstanceRef instance)
    {
        material = source.loadParameters(instance);
        uint materialIndex = instance.parameterOffset / kSceneMaterialRecordBytes;
        frame.normal = context.shadingNormalWS;
        frame.tangent = context.tangentWS;
        frame.bitangent = context.bitangentWS();
#if METALLIC_PT_OPAQUE_ONLY
        const bool effectiveOpaquePrimary = true;
        const bool deterministicMip0 = false;
        TSource.Sampler sampler = source.makeSampler(push, context.isotropicLod0, false, seed);
        const bool needsMaterialFootprint = materialNeedsRayFootprint(source.hasTextures(sampler), false);
        const bool terrainLayersEnabled = false;
        const bool terrainVTEnabled = false;
#else
        const bool effectiveOpaquePrimary = opaquePrimary;
        const bool deterministicMip0 = !opaquePrimary && materialNeedsDeterministicTextureMip0(material);
        TSource.Sampler sampler = source.makeSampler(push, context.isotropicLod0, deterministicMip0, seed);
#if METALLIC_DEFERRED_TERRAIN_ONLY && METALLIC_REALTIME_DEFERRED
#if METALLIC_TERRAIN_VT
        const bool needsMaterialFootprint = false;
        const bool terrainVTEnabled = context.isFrontFace() && context.geometryNormalWS.y > 0.0f;
#else
        const bool needsMaterialFootprint = materialNeedsRayFootprint(source.hasTextures(sampler), deterministicMip0);
        const bool terrainVTEnabled = false;
#endif
        const bool terrainLayersEnabled = true;
#else
#if METALLIC_DEFERRED_NO_TERRAIN_LAYERS || METALLIC_DEFERRED_VOXEL_ONLY
        const bool needsMaterialFootprint = materialNeedsRayFootprint(source.hasTextures(sampler), deterministicMip0);
        const bool terrainLayersEnabled = false;
        const bool terrainVTEnabled = false;
#else
        const bool needsMaterialFootprint = materialNeedsRayFootprint(source.hasTextures(sampler), deterministicMip0);
        const bool terrainLayersEnabled = material.terrainLayerOffset != 0u
#if !METALLIC_DEFERRED_FAST_PATH
            && !openPbrDebugFlag(push, kOpenPBRDebugDisableMaterialTextures)
#endif
            ;
#if METALLIC_TERRAIN_VT && METALLIC_REALTIME_DEFERRED
        const bool terrainVTEnabled = terrainLayersEnabled && context.isFrontFace() && context.geometryNormalWS.y > 0.0f
#if !METALLIC_DEFERRED_FAST_PATH
            && usesDeterministicMaterialFiltering(push)
#endif
            ;
#else
        const bool terrainVTEnabled = false;
#endif
#endif
#endif
#endif
        TextureFootprint footprint = context.textureFootprint();
        if (needsMaterialFootprint || terrainVTEnabled) {
            footprint = resolveRayConeTextureFootprint(rayConeLodConstant, context.geometryNormalWS, rayCone, rayDirection, footprint);
            if (needsMaterialFootprint) {
                context.setTextureFootprint(footprint);
                sampler.setLod0(footprint.isotropicLod0);
            }
        }
        TerrainLayerSurfaceValues terrain = {};
        float specularAaVariance = 0.0;
#if !METALLIC_PT_OPAQUE_ONLY
        if (terrainLayersEnabled) {
            terrain.normalTS = float3(0.0f, 0.0f, 1.0f);
#if METALLIC_TERRAIN_VT && METALLIC_REALTIME_DEFERRED
            float4 normalRoughness;
            if (terrainVTEnabled &&
                Metallic.TerrainVT::sampleTerrainVirtualTexture(context.texCoord0, footprint, terrainVTProjection,
                    context.geometryNormalWS, rayDirection,
                    rasterPixel, push.sampleFrame, terrain.baseColor, normalRoughness)) {
                terrain.normalTS = Metallic::safeNormalize(normalRoughness.xyz, float3(0.0f, 0.0f, 1.0f));
                terrain.roughness = normalRoughness.w;
                terrain.enabled = true;
            }
#endif
#if !(METALLIC_DEFERRED_FAST_PATH && METALLIC_TERRAIN_VT)
            if (!terrain.enabled) {
                uint terrainSeed = seed;
                sampler.writeBackSeed(terrainSeed);
                terrain = evaluateTerrainLayerSurfaceContext(source.terrainBindingBuffer(), material.terrainLayerOffset, context,
                    push, rayCone, rayDirection, source, terrainSeed);
                sampler.setSeed(terrainSeed);
            }
#endif
#if METALLIC_DEFERRED_FAST_PATH
            normalSample = float4(terrain.normalTS * 0.5 + 0.5, 1.0);
#else
            normalSample = openPbrDebugFlag(push, kOpenPBRDebugDisableNormalMap)
                ? float4(0.5, 0.5, 1.0, 1.0) : float4(terrain.normalTS * 0.5 + 0.5, 1.0);
#endif
            applySceneSurfaceNormalSample(frame, context.geometryNormalWS, normalSample, 1.0, push, rayDirection,
                faceForwardNormal, applyDebugNormalOverrides);
        }
#if !(METALLIC_DEFERRED_TERRAIN_ONLY && METALLIC_REALTIME_DEFERRED)
        else {
#if METALLIC_REALTIME_DEFERRED
#if METALLIC_DEFERRED_VOXEL_ONLY
            // Voxel-only deferred kernel: bypass tangent-space normal maps and map encoded
            // sub-voxel normal spread to matching macro GGX variance.
            normalSample = float4(0.5, 0.5, 1.0, 1.0);
            frame.normal = Metallic::safeNormalize(frame.normal, context.geometryNormalWS);
            if (faceForwardNormal) {
                frame.normal = faceForwardShadingNormal(frame.normal, context.geometryNormalWS, rayDirection);
                frame.normal = ensureShadingNormalVisible(frame.normal, -rayDirection, 0.06);
            }
            float voxelSpread = saturate(abs(context.tangentWS.w) * (1.0 / 0.49));
            specularAaVariance = voxelSpread * 0.25;
#elif METALLIC_DEFERRED_TRIANGLE_ONLY
            // Triangle-only deferred kernel: compile out voxel normal branch completely.
            bool normalSampled = false;
            normalSample = float4(0.5, 0.5, 1.0, 1.0);
            if (source.hasTextures(sampler)) {
                normalSampled = source.trySampleTexture(material.normalTexture, context.texCoord0, sampler, normalSample);
            }
            applySceneSurfaceNormalSample(frame, context.geometryNormalWS, normalSample, material.textureParams.x,
                push, rayDirection, faceForwardNormal, applyDebugNormalOverrides);
            if (normalSampled && material.textureParams.x > 0.0) {
                // Toksvig MIP normal-length variance + normal-map slope deviation widens GGX roughness
                // smoothly as normal-mapped foliage shrinks toward voxel scale (eliminating silvery sparkles).
                float3 rawTS = float3(normalSample.xy * 2.0 - 1.0, normalSample.z * 2.0 - 1.0);
                rawTS.xy *= max(material.textureParams.x, 0.0);
                float rawLen = clamp(length(rawTS), 0.15, 1.0);
                float toksvigVar = (1.0 - rawLen) / rawLen;
                float normalDev = 1.0 - saturate(abs(dot(frame.normal, context.geometryNormalWS)));
                specularAaVariance = min(toksvigVar * 1.5 + normalDev * 0.25, 0.5);
            }
#else
            // Voxel surface decode encodes abs(tangent.w) < 0.5 (triangles always use +/-1.0).
            // Bypass tangent-space normal maps on voxels (no UV-aligned tangent frame) and map
            // encoded sub-voxel normal spread to matching macro GGX variance.
            const bool isVoxelHit = abs(context.tangentWS.w) < 0.5;
            if (isVoxelHit) {
                normalSample = float4(0.5, 0.5, 1.0, 1.0);
                frame.normal = Metallic::safeNormalize(frame.normal, context.geometryNormalWS);
                if (faceForwardNormal) {
                    frame.normal = faceForwardShadingNormal(frame.normal, context.geometryNormalWS, rayDirection);
                    frame.normal = ensureShadingNormalVisible(frame.normal, -rayDirection, 0.06);
                }
                float voxelSpread = saturate(abs(context.tangentWS.w) * (1.0 / 0.49));
                specularAaVariance = voxelSpread * 0.25;
            } else {
                bool normalSampled = false;
                normalSample = float4(0.5, 0.5, 1.0, 1.0);
                if (source.hasTextures(sampler)) {
                    normalSampled = source.trySampleTexture(material.normalTexture, context.texCoord0, sampler, normalSample);
                }
                applySceneSurfaceNormalSample(frame, context.geometryNormalWS, normalSample, material.textureParams.x,
                    push, rayDirection, faceForwardNormal, applyDebugNormalOverrides);
                if (normalSampled && material.textureParams.x > 0.0) {
                    // Toksvig MIP normal-length variance + normal-map slope deviation widens GGX roughness
                    // smoothly as normal-mapped foliage shrinks toward voxel scale (eliminating silvery sparkles).
                    float3 rawTS = float3(normalSample.xy * 2.0 - 1.0, normalSample.z * 2.0 - 1.0);
                    rawTS.xy *= max(material.textureParams.x, 0.0);
                    float rawLen = clamp(length(rawTS), 0.15, 1.0);
                    float toksvigVar = (1.0 - rawLen) / rawLen;
                    float normalDev = 1.0 - saturate(abs(dot(frame.normal, context.geometryNormalWS)));
                    specularAaVariance = min(toksvigVar * 1.5 + normalDev * 0.25, 0.5);
                }
            }
#endif
#else
            resolveSceneSurfaceNormalFrame(frame, context.geometryNormalWS, context.texCoord0,
                material.normalTexture, material.textureParams.x, push,
                rayDirection, faceForwardNormal, applyDebugNormalOverrides, source, sampler, normalSample);
#endif
        }
#endif
#else
        resolveSceneSurfaceNormalFrame(frame, context.geometryNormalWS, context.texCoord0,
            material.normalTexture, material.textureParams.x, push,
            rayDirection, faceForwardNormal, applyDebugNormalOverrides, source, sampler, normalSample);
#endif
        SurfaceMaterialResult<Closure> result = (SurfaceMaterialResult<Closure>)0;
        result.closure = resolveOpenPBRInputsResolved(context, materialIndex, frame, material, push, rayCone, rayDirection, sampler, source,
            context.shadingNormalWS, faceForwardNormal, fixedMetalness, effectiveOpaquePrimary,
            rasterPixel, rasterSourceMaterial, terrain, specularAaVariance);
        sampler.writeBackSeed(seed);
        result.emission = result.closure.inputs.emission_luminance * result.closure.inputs.emission_color;
        result.flags = 0u;
        summary = summarizeOpenPBRSurface(result.closure, material.emissive.w != 0.0);
        return result;
    }
};

public typealias OpenPBRMaterialProgram<TSource : IOpenPBRMaterialSource> = OpenPBRMaterialProgramImpl<TSource>;

public typealias SceneOpenPBRMaterialProgram = OpenPBRMaterialProgram<SceneOpenPBRMaterialSource>;

public uint sceneSurfaceMaterialFamily(uint materialIndex, uint specializedProgram = 0u)
{
#if METALLIC_CUSTOM_MATERIALS
    return materialClosureFamily(materialIndex, specializedProgram);
#else
    return 0u;
#endif
}

#if METALLIC_CUSTOM_MATERIALS
// Each static model produces only its own closure. Family selection belongs to
// the renderer's hit/pass boundary, outside material evaluation and lighting.
public interface ISceneSlabModel
{
    public associatedtype Closure : ISurfaceClosure;
    public Closure resolve(SlabMaterialInputs inputs, EvaluatedSurfaceFrame frame);
};

internal void loadSceneCharacterHeadBasisWS(out float3 headForwardWS, out float3 headRightWS)
{
#if defined(METALLIC_REALTIME_DEFERRED) && METALLIC_REALTIME_DEFERRED
    Metallic.CharacterWrinkles::loadCharacterHeadBasisWS(headForwardWS, headRightWS);
#else
    headForwardWS = float3(0.0, 0.0, 1.0);
    headRightWS = float3(1.0, 0.0, 0.0);
#endif
}

internal float3 resolveSceneSlabNormal(float4 normalTS, EvaluatedSurfaceFrame frame)
{
    if (normalTS.w <= 0.5) { return frame.normal; }
    float3 n = frame.tangent.xyz * normalTS.x + frame.bitangent * normalTS.y + frame.normal * normalTS.z;
    return dot(n, n) > 1e-12 ? normalize(n) : frame.normal;
}

public struct SceneSingleSlabModel : ISceneSlabModel
{
    public typealias Closure = SingleSlabClosure;
    public Closure resolve(SlabMaterialInputs inputs, EvaluatedSurfaceFrame frame)
    {
        Closure closure;
        closure.slab = inputs.first;
        closure.normal = float4(resolveSceneSlabNormal(inputs.firstNormalTS, frame), 0.0);
        closure.tangent = frame.tangent;
        bool isToon = (inputs.first.fuzzColor.w >= 1.5 && inputs.first.fuzzColor.w <= 2.5);
        if (isToon && inputs.second.diffuseRoughness.z > 1e-4) {
            float3 headFwdWS, headRightWS;
            loadSceneCharacterHeadBasisWS(headFwdWS, headRightWS);
            closure.normal.w = packStylizedFaceSdf(
                inputs.second.diffuseRoughness.x,
                inputs.second.diffuseRoughness.y,
                inputs.second.diffuseRoughness.z);
            closure.tangent = packStylizedHeadBasis(headFwdWS, headRightWS);
        } else if (isToon) {
            closure.normal.w = packStylizedAuxParam(inputs.second.diffuseRoughness.w, 0.0);
        } else if (inputs.first.fuzzColor.w == float(kSlabCustomKernelGF2Toon)) {
            closure.normal.w = inputs.second.diffuseRoughness.w;
        }
        return closure;
    }
};

public struct SceneDualSlabModel : ISceneSlabModel
{
    public typealias Closure = DualSlabClosure;
    public Closure resolve(SlabMaterialInputs inputs, EvaluatedSurfaceFrame frame)
    {
        Closure closure;
        closure.first = inputs.first;
        closure.second = inputs.second;
        closure.firstNormal = float4(resolveSceneSlabNormal(inputs.firstNormalTS, frame), 0.0);
        closure.secondNormal = float4(resolveSceneSlabNormal(inputs.secondNormalTS, frame), 0.0);
        closure.tangent = frame.tangent;
        closure.control = inputs.control;
        bool isToon = (inputs.control.x < 0.5) &&
            (inputs.first.fuzzColor.w >= 1.5 && inputs.first.fuzzColor.w <= 2.5);
        if (isToon && inputs.second.diffuseRoughness.z > 1e-4) {
            float3 headFwdWS, headRightWS;
            loadSceneCharacterHeadBasisWS(headFwdWS, headRightWS);
            closure.firstNormal.w = packStylizedFaceSdf(
                inputs.second.diffuseRoughness.x,
                inputs.second.diffuseRoughness.y,
                inputs.second.diffuseRoughness.z);
            closure.tangent = packStylizedHeadBasis(headFwdWS, headRightWS);
        } else if (isToon) {
            closure.firstNormal.w = packStylizedAuxParam(inputs.second.diffuseRoughness.w, 0.0);
        } else if (inputs.first.fuzzColor.w == float(kSlabCustomKernelGF2Toon)) {
            closure.firstNormal.w = inputs.second.diffuseRoughness.w;
        }
        return closure;
    }
};

public struct SceneSlabMaterialProgram<TModel : ISceneSlabModel> : ISceneSurfaceMaterialProgram
{
    public typealias Closure = TModel.Closure;
    public TModel model;
    public uint specializedProgramId;
    public ScenePathTracePush push;
    public RayCone rayCone;
    public float3 rayDirection;
    public float rayConeLodConstant;
    public uint seed;
    public bool faceForwardNormal;
    public bool applyDebugNormalOverrides;
    public EvaluatedSurfaceFrame frame;
    public float4 normalSample;
    public SceneSurfaceSummary summary;

    public void applyEvaluatedFrame(inout HitInfo hit)
    {
        hit.normal = frame.normal;
        hit.tangent = frame.tangent;
        hit.bitangent = frame.bitangent;
    }
    public uint evaluatedSeed() { return seed; }
    public float4 sampledNormal() { return normalSample; }
    public SceneSurfaceSummary surfaceSummary() { return summary; }

    [mutating]
    public SurfaceMaterialResult<Closure> evaluate(SurfaceMaterialContext context, MaterialInstanceRef instance)
    {
        uint materialIndex = instance.parameterOffset / kSceneMaterialRecordBytes;
        frame.normal = context.shadingNormalWS;
        frame.tangent = context.tangentWS;
        frame.bitangent = context.bitangentWS();
        if (sceneHasMaterialTextures(push)) {
            context.setTextureFootprint(resolveRayConeTextureFootprint(rayConeLodConstant, context.geometryNormalWS,
                rayCone, rayDirection, context.textureFootprint()));
        }
        let transport = loadSceneMaterial(materialIndex);
        SceneMaterialTextureSource textureSource;
        SceneMaterialTextureSource.Sampler sampler = textureSource.makeSampler(push, context.isotropicLod0, false, seed);
        resolveSceneSurfaceNormalFrame(frame, context.geometryNormalWS, context.texCoord0,
            transport.normalTexture, transport.textureParams.x, push,
            rayDirection, faceForwardNormal, applyDebugNormalOverrides, textureSource, sampler, normalSample);
        sampler.writeBackSeed(seed);
        MaterialValueTextureContext valueContext;
        valueContext.normalizedRayLod = context.isotropicLod0;
        valueContext.textureCount = push.materialTextureCount;
        {
            float3 smoothN = Metallic::safeNormalize(frame.normal, context.geometryNormalWS);
            float3 refAxis = abs(smoothN.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
            float3 fallbackT = Metallic::safeNormalize(cross(refAxis, smoothN), float3(1.0, 0.0, 0.0));
            float3 orthoT = Metallic::safeNormalize(frame.tangent.xyz - smoothN * dot(smoothN, frame.tangent.xyz), fallbackT);
            float tSign = frame.tangent.w >= 0.0 ? 1.0 : -1.0;
            float3 orthoB = Metallic::safeNormalize(frame.bitangent - smoothN * dot(smoothN, frame.bitangent), cross(smoothN, orthoT) * tSign);
            float3 viewWS = -rayDirection;
            valueContext.viewDirectionTS = Metallic::safeNormalize(
                float3(dot(viewWS, orthoT), dot(viewWS, orthoB), dot(viewWS, smoothN)),
                float3(0.0, 0.0, 1.0));
        }
        var values = evaluateMaterialSlab(materialIndex, context.positionWS, context.geometryNormalWS, context.texCoord0,
            sceneMaterialValueParameters(transport), valueContext, specializedProgramId);
        SurfaceMaterialResult<Closure> result = (SurfaceMaterialResult<Closure>)0;
        summary = summarizeSlabSurface(values.inputs);
        if (values.inputs.first.fuzzColor.w == float(kSlabCustomKernelGF2Toon)) {
            float3 forward, right;
            loadSceneCharacterHeadBasisWS(forward, right);
            resolveGF2Toon(values.inputs, summary, values.emission, frame, sceneMaterialValueParameters(transport),
                materialIndex, transport.terrainLayerBinding.z & 7u, context.texCoord0, valueContext,
                -rayDirection, forward, right, context.shadingNormalWS);
        }
        result.closure = model.resolve(values.inputs, frame);
        if (values.inputs.firstNormalTS.w > 0.5) {
            frame.normal = resolveSceneSlabNormal(values.inputs.firstNormalTS, frame);
        }
        // Smooth FaceSkin shading normal toward a gentle front-upward anime dome for Lumen GI
        // (eliminates 3D clay-doll under-eye / under-cheek / nasolabial GI hollowing without touching photoreal paths).
        bool isToonFaceSdf = (values.inputs.control.x < 0.5) &&
            (values.inputs.first.fuzzColor.w >= 1.5 && values.inputs.first.fuzzColor.w <= 2.5) &&
            (values.inputs.second.diffuseRoughness.z > 1e-4);
        if (isToonFaceSdf) {
            float3 headFwdWS, headRightWS;
            loadSceneCharacterHeadBasisWS(headFwdWS, headRightWS);
            float3 headUpWS = Metallic::safeNormalize(cross(headFwdWS, headRightWS), float3(0.0, 1.0, 0.0));
            float sideComp = dot(frame.normal, headRightWS);
            float3 animeFaceNormal = Metallic::safeNormalize(
                headFwdWS * 0.78 + headUpWS * 0.26 + headRightWS * (sideComp * 0.42),
                headFwdWS);
            float smoothWeight = saturate(values.inputs.second.diffuseRoughness.z) * 0.78;
            frame.normal = Metallic::safeNormalize(lerp(frame.normal, animeFaceNormal, smoothWeight), animeFaceNormal);
        }
        result.emission = values.emission;
        return result;
    }
};

public typealias SceneSingleSlabMaterialProgram = SceneSlabMaterialProgram<SceneSingleSlabModel>;
public typealias SceneDualSlabMaterialProgram = SceneSlabMaterialProgram<SceneDualSlabModel>;

public Material<SceneSlabMaterialProgram<TModel>> makeSceneSlabMaterialProgram<TModel : ISceneSlabModel>(
    float rayConeLodConstant, ScenePathTracePush push, RayCone rayCone, float3 rayDirection, uint seed,
    bool faceForwardNormal, bool debugNormalOverrides, uint specializedProgram = 0u)
{
    Material<SceneSlabMaterialProgram<TModel>> material = (Material<SceneSlabMaterialProgram<TModel>>)0;
    material.program.specializedProgramId = specializedProgram;
    material.program.rayConeLodConstant = rayConeLodConstant;
    material.program.push = push;
    material.program.rayCone = rayCone;
    material.program.rayDirection = rayDirection;
    material.program.seed = seed;
    material.program.faceForwardNormal = faceForwardNormal;
    material.program.applyDebugNormalOverrides = debugNormalOverrides;
    return material;
}
#endif

#if METALLIC_CUSTOM_MATERIALS
public float sceneEnvironmentRadicalInverse(uint index, uint base)
{
    float value = 0.0;
    float scale = 1.0 / float(base);
    while (index != 0u) {
        value += float(index % base) * scale;
        index /= base;
        scale /= float(base);
    }
    return value;
}

// Integrate the actual layered/anisotropic BSDF where split-sum IBL is insufficient.
// These passes have no temporal accumulation. Share deterministic quadrature across
// pixels instead of decorrelating a few samples into high-variance spatial noise.
public float3 sceneSurfaceEnvironment<TPrepared : IPreparedSurfaceClosure>(TPrepared prepared, ScenePathTracePush push)
{
    if (push.environmentMode == kEnvironmentModeDisabled || push.environmentIntensity <= 0.0) { return float3(0); }
    float3 radiance = float3(0);
    uint count = max(push.samples, 1u);
    // Reuse the environment importance distribution, with the same directions
    // at every pixel. MIS covers small HDR emitters as well as narrow BSDF lobes.
    // The procedural sky sampler represents only its key light, so it cannot
    // be combined with an integral of the full sky using this estimator.
    bool useEnvironmentMis = push.environmentMode == kEnvironmentModeMap;
    uint environmentSeed = 0x51ed270bu;
    for (uint i = 0u; i < count; ++i) {
        if (useEnvironmentMis) {
            EnvironmentLightSample light;
            if (sampleEnvironmentLight(push, environmentSeed, light)) {
                float bsdfPdf = prepared.pdf(light.direction);
                radiance += evaluateSurfaceProjected(prepared, light.direction) * light.radiance *
                    (misPowerHeuristic(light.pdfSolidAngle, bsdfPdf) / light.pdfSolidAngle);
            }
        }
        float3 random = float3((float(i) + 0.5) / float(count),
            sceneEnvironmentRadicalInverse(i + 1u, 2u), sceneEnvironmentRadicalInverse(i + 1u, 3u));
        BSDFWeightSample scatter = sampleSurfaceWeight(prepared, random);
        if (scatter.pdf > 0.0 && scatter.flags != 0u) {
            float misWeight = useEnvironmentMis
                ? environmentBsdfMisWeight(push, scatter.pdf, scatter.wiWS, (scatter.flags & kBSDFDelta) != 0u)
                : 1.0;
            radiance += max(scatter.weight, float3(0)) * environmentIndirectRadiance(scatter.wiWS, push) * misWeight;
        }
    }
    return radiance / float(count);
}
#endif

public Material<SceneOpenPBRMaterialProgram> makeOpenPBRMaterialProgram(float rayConeLodConstant, ScenePathTracePush push,
    RayCone rayCone, float3 rayDirection, uint seed, bool faceForwardNormal, bool debugNormalOverrides)
{
    Material<SceneOpenPBRMaterialProgram> material = {};
    material.program.rayConeLodConstant = rayConeLodConstant;
    material.program.push = push;
    material.program.rayCone = rayCone;
    material.program.rayDirection = rayDirection;
    material.program.seed = seed;
    material.program.faceForwardNormal = faceForwardNormal;
    material.program.applyDebugNormalOverrides = debugNormalOverrides;
    material.program.fixedMetalness = -1;
    return material;
}

public SceneSurfaceSummary evaluateSceneSurfaceSummary<TProgram : ISceneSurfaceMaterialProgram>(
    inout Material<TProgram> material, SurfaceMaterialContext context, MaterialInstanceRef instance,
    inout HitInfo hit, inout uint seed)
{
    material.evaluate(context, instance);
    material.program.applyEvaluatedFrame(hit);
    seed = material.program.evaluatedSeed();
    return material.program.surfaceSummary();
}

public SceneSurfaceSummary evaluateSceneSurfaceGuides(inout HitInfo hit, ScenePathTracePush push,
    RayCone rayCone, float3 rayDirection, inout uint seed)
{
#if !defined(METALLIC_SCENE_HAS_FIBER) || METALLIC_SCENE_HAS_FIBER
    let transport = loadSceneMaterial(hit.materialIndex);
    if (materialDomain(transport) == kMaterialDomainFiber) {
        hit.normal = faceForwardShadingNormal(Metallic::safeNormalize(hit.normal, hit.geometryNormal),
            hit.geometryNormal, rayDirection);
        return summarizeFiberGuides(sceneFiberParameters(transport));
    }
#endif
    let context = sceneSurfaceMaterialContextForRay(hit, rayCone, rayDirection, false);
    let instance = sceneMaterialInstanceRef(hit.materialIndex);
#if METALLIC_CUSTOM_MATERIALS
    uint family = sceneSurfaceMaterialFamily(hit.materialIndex);
    if (family != 0u) {
        var material = makeSceneSlabMaterialProgram<SceneDualSlabModel>(hit.rayConeLodConstant, push, rayCone, rayDirection, seed, true, false);
        return evaluateSceneSurfaceSummary(material, context, instance, hit, seed);
    }
#endif
    var material = makeOpenPBRMaterialProgram(hit.rayConeLodConstant, push, rayCone, rayDirection, seed, true, false);
    return evaluateSceneSurfaceSummary(material, context, instance, hit, seed);
}

public float3 openPbrPrimaryDebugColor(
    ScenePathTracePush push,
    HitInfo hit,
    float3 shadingNormal,
    float4 normalSample,
    SceneSurfaceSummary summary,
    float3 rayDirection)
{
    if (push.debugView == kOpenPBRDebugViewGeometryNormal) {
        return hit.geometryNormal * 0.5 + 0.5;
    }
    if (push.debugView == kOpenPBRDebugViewShadingNormal) {
        return shadingNormal * 0.5 + 0.5;
    }
    if (push.debugView == kOpenPBRDebugViewMappedNormal) {
        return hit.normal * 0.5 + 0.5;
    }
    if (push.debugView == kOpenPBRDebugViewTangent) {
        return Metallic::safeNormalize(hit.tangent.xyz, float3(1.0, 0.0, 0.0)) * 0.5 + 0.5;
    }
    if (push.debugView == kOpenPBRDebugViewBitangent) {
        return Metallic::safeNormalize(hit.bitangent, float3(0.0, 1.0, 0.0)) * 0.5 + 0.5;
    }
    if (push.debugView == kOpenPBRDebugViewTangentHandedness) {
        return hit.tangent.w >= 0.0
            ? float3(0.1, 0.9, 0.2)
            : float3(0.9, 0.1, 0.2);
    }
    if (push.debugView == kOpenPBRDebugViewTexcoord) {
        return float3(frac(hit.texcoord), 0.0);
    }
    if (push.debugView == kOpenPBRDebugViewFrontFace) {
        return hit.frontFace
            ? float3(0.1, 0.9, 0.2)
            : float3(0.9, 0.1, 0.2);
    }
    if (push.debugView == kOpenPBRDebugViewMaterial) {
        return openPbrDebugIdColor(hit.materialIndex);
    }
    if (push.debugView == kOpenPBRDebugViewInstance) {
        return openPbrDebugIdColor(hit.instanceIndex);
    }
    if (push.debugView == kOpenPBRDebugViewTriangle) {
        return openPbrDebugIdColor(hit.triangleIndex);
    }
    if (push.debugView == kOpenPBRDebugViewBaseColor) {
        return Metallic.WorkingColor::toLinearRec709(summary.baseColor);
    }
    if (push.debugView == kOpenPBRDebugViewNormalTexture) {
        return normalSample.rgb;
    }
    if (push.debugView == kOpenPBRDebugViewRoughness) {
        return float3(summary.roughness);
    }
    if (push.debugView == kOpenPBRDebugViewShadingSide) {
        return dot(hit.normal, -rayDirection) >= 0.0
            ? float3(0.1, 0.9, 0.2)
            : float3(0.9, 0.1, 0.2);
    }
    return float3(1.0, 0.0, 1.0);
}

public float3 openPbrDisplayDebugColor(ScenePathTracePush push, float3 color)
{
    // BaseColor is already display-linear Rec.709; normal/ID values are display code values.
    if (push.debugView == kOpenPBRDebugViewShadowTransmittance) {
        color = Metallic.WorkingColor::toLinearRec709(color);
    }
    return saturate(color);
}

} // namespace Metallic.SceneOpenPBR
