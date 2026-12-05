implementing SceneSurface;

import Core;
import Material;
import MaterialTextureDecode;
import MaterialValueTextureSampling;
import ScenePathTypes;
import ScenePathMath;
import StreamTextureSampling;

#ifndef METALLIC_DEFERRED_STOCHASTIC_FILTERING
#define METALLIC_DEFERRED_STOCHASTIC_FILTERING 0
#endif

#if !METALLIC_REALTIME_DEFERRED || METALLIC_DEFERRED_STOCHASTIC_FILTERING
#ifndef STF_SHADER_STAGE
#define STF_SHADER_STAGE 6
#endif
#ifndef STF_SHADER_MODEL_MAJOR
#define STF_SHADER_MODEL_MAJOR 6
#endif
#ifndef STF_SHADER_MODEL_MINOR
#define STF_SHADER_MODEL_MINOR 6
#endif
#ifndef STF_ALLOW_WAVE_READ
#define STF_ALLOW_WAVE_READ 0
#endif
#include "../../../External/Rtxtf/STFSamplerState.hlsli"
#endif

namespace Metallic.SceneSurface
{
using Metallic;
using Metallic.Material;
using Metallic.ScenePath;

public bool hasMaterialTexture(MaterialTextureInfo textureInfo, ScenePathTracePush push)
{
    return textureInfo.textureIndex < push.materialTextureCount;
}

// ScenePathTraceResources reserves descriptor 0 for its white fallback and
// maps authored textures to indices >= 1. This is a scene-provider contract,
// not a rule for raw sampling APIs or custom texture sources.
public bool sceneHasMaterialTextures(ScenePathTracePush push)
{
    return push.materialTextureCount > 1u;
}

public TextureFootprint resolveRayConeTextureFootprint(
    float rayConeLodConstant,
    float3 geometryNormal,
    RayCone rayCone,
    float3 rayDirection,
    TextureFootprint footprint)
{
    if ((footprint.flags & kTextureFootprintIsotropic0) == 0u) {
        float normalTerm = sqrt(max(abs(dot(rayDirection, geometryNormal)), 0.000001));
        footprint.isotropicLod0 = rayConeLodConstant + safeLog2(max(abs(rayCone.width), 0.000001) / normalTerm);
        footprint.flags |= kTextureFootprintIsotropic0;
    }
    return footprint;
}

public TextureFootprint resolveRayConeTextureFootprint(
    HitInfo hit,
    RayCone rayCone,
    float3 rayDirection,
    TextureFootprint footprint)
{
    return resolveRayConeTextureFootprint(hit.rayConeLodConstant, hit.geometryNormal, rayCone, rayDirection, footprint);
}

public float textureDimensionLod(float term)
{
    // NPOT CPU/GPU log2 rounding can straddle mip boundaries. Preserve the
    // original GPU arithmetic for those dimensions without querying the image.
    return term >= 0.0 ? term : 0.5 * safeLog2(-term);
}

public float materialSourceTextureLod(MaterialTextureInfo textureInfo, float normalizedLod, float uvBias)
{
    return clamp((normalizedLod + textureDimensionLod(textureInfo.sourceLodTerm)) + uvBias,
        0.0, float(max(textureInfo.sourceMipCount, 1u) - 1u));
}

public float materialResidentTextureLod(TextureSamplingMetadata metadata, float normalizedLod, float uvBias)
{
    // Actual tail dimensions preserve NPOT rounding and axes saturated at one.
    // Subtracting firstMip from source LOD would change those footprints.
    return clamp((normalizedLod + textureDimensionLod(metadata.residentLodTerm)) + uvBias,
        0.0, float(max(metadata.residentMipCount, 1u) - 1u));
}

public static const uint kMaterialTextureCountMask = 0x1fffffffu;
public static const uint kMaterialTextureSamplerFeedback = 1u << 31u;
public static const uint kMaterialTextureSamplerDeterministicMip0 = 1u << 30u;
public static const uint kMaterialTextureSamplerDeterministicFilter = 1u << 29u;

public bool usesDeterministicMaterialFiltering(ScenePathTracePush push)
{
#if METALLIC_REALTIME_DEFERRED
#if METALLIC_DEFERRED_STOCHASTIC_FILTERING
    return (push.debugFlags & 256u) == 0u;
#else
    return true;
#endif
#else
    return false;
#endif
}

internal uint packMaterialTextureCountAndFlags(
    uint textureCount,
    bool feedbackEnabled,
    bool deterministicMip0,
    bool deterministicFilter)
{
    return (textureCount & kMaterialTextureCountMask) |
        (feedbackEnabled ? kMaterialTextureSamplerFeedback : 0u) |
        (deterministicMip0 ? kMaterialTextureSamplerDeterministicMip0 : 0u) |
        (deterministicFilter ? kMaterialTextureSamplerDeterministicFilter : 0u);
}

#if !METALLIC_REALTIME_DEFERRED || METALLIC_DEFERRED_STOCHASTIC_FILTERING
// Public API composition for the fixed material STF policy. No vendor changes.
// Load addressing follows Rtxtf/STFSamplerStateImpl.hlsli:1825-1832;
// NVIDIA's original 2025 copyright/license notice remains in that pinned owner.
// The same public sample-position API executes the original stochastic math.
internal float4 loadMaterialSTFTextureFromSamplePosition(
    inout STF_SamplerState samplerState,
    Texture2D<float4> texture,
    float2 uv,
    float mipLevel,
    uint width,
    uint height,
    uint numberOfLevels)
{
    float3 samplePos = samplerState.Texture2DGetSamplePosLevel(width, height, numberOfLevels, uv, mipLevel);
    uint lod = uint(samplePos.z);
    width = width >> lod;
    height = height >> lod;

    bool isBorder = false;
    const float2 pixelIndex = uint2(width, height) * STF_ApplyAddressingMode2D(
        samplePos.xy, uint2(width, height), samplerState.GetAddressingModes().xy, isBorder);
    return texture.Load(uint3((uint)pixelIndex.x, (uint)pixelIndex.y, lod));
}

internal STF_SamplerState makeMaterialStfSampler(uint accumulationFrame, inout uint seed)
{
    STF_SamplerState samplerState = STF_SamplerState::Create(rand4(seed));
    samplerState.SetFrameIndex(accumulationFrame);
    samplerState.SetFilterType(STF_FILTER_TYPE_LINEAR);
    samplerState.SetMagMethod(STF_MAGNIFICATION_METHOD_NONE);
    samplerState.SetAnisoMethod(STF_ANISO_LOD_METHOD_NONE);
    samplerState.SetAddressingModes(uint3(STF_ADDRESS_MODE_WRAP, STF_ADDRESS_MODE_WRAP, STF_ADDRESS_MODE_WRAP));
    samplerState.SetReseedOnSample(false);
    return samplerState;
}

internal float4 sampleResidentTexelStf(
    uint textureIndex,
    float2 mappedUv,
    TextureSamplingMetadata metadata,
    float mipLevel,
    uint accumulationFrame,
    inout uint seed)
{
    STF_SamplerState samplerState = makeMaterialStfSampler(accumulationFrame, seed);
    return loadMaterialSTFTextureFromSamplePosition(samplerState,
        sceneMaterialTexture(textureIndex), mappedUv, max(mipLevel, max(metadata.samplingFloor, 0.0)),
        metadata.residentWidth, metadata.residentHeight, metadata.residentMipCount);
}
#endif

public float materialTextureSamplingFloor(uint textureIndex)
{
    return streamTextureSamplingFloor(sceneTextureSamplingMetadata(), textureIndex);
}

internal float4 sampleResidentTexelMip0(
    uint textureIndex,
    float2 mappedUv,
    TextureSamplingMetadata metadata)
{
    float mipFloor = max(metadata.samplingFloor, 0.0);
    float2 wrappedUv = frac(mappedUv);
#if METALLIC_REALTIME_DEFERRED
    // Glass explicitly requests deterministic finest-available sampling in
    // both comparison modes, including the streaming publication floor.
    return sampleResidentMaterialTexture(sceneMaterialTexture(textureIndex),
        sceneMaterialSampler(), wrappedUv, 0.0, mipFloor);
#else
    uint mip = uint(ceil(mipFloor));
    uint width = max(metadata.residentWidth >> mip, 1u);
    uint height = max(metadata.residentHeight >> mip, 1u);
    uint2 texel = min(uint2(wrappedUv * float2(width, height)), uint2(width - 1u, height - 1u));
    return sceneMaterialTexture(textureIndex).Load(int3(texel, mip));
#endif
}

internal float prepareMaterialTextureSample(
    MaterialTextureInfo info,
    float2 uv,
    TextureSamplingMetadata metadata,
    float isotropicLod0,
    bool feedbackEnabled,
    bool mip0,
    out float2 mappedUv)
{
    float uvBias = mip0 ? 0.0 : textureTransformLodBias(info);
    // The host publishes metadata for every material slot with its image generation.
    // Demand and sampling reuse the per-hit footprint and per-slot UV transform.
    if (feedbackEnabled && streamTextureDemandEnabled(metadata)) {
        uint wantedMip = mip0 ? 0u : uint(floor(materialSourceTextureLod(info, isotropicLod0, uvBias)));
        recordTextureDemand(sceneTextureDemandMip(), sceneTextureDemandHits(), info.textureIndex, wantedMip);
    }
    mappedUv = transformMaterialUv(info, uv);
    return mip0 ? 0.0 : materialResidentTextureLod(metadata, isotropicLod0, uvBias);
}

// Static polymorphism interface for per-hit material texture sampling contexts.
// Concrete implementations carry only the scalar state needed by their policy
// (4 B Mip0, 8 B deterministic/hardware-filtered, 16 B stochastic STF).
public interface IMaterialTextureSampler
{
    public bool hasTextures();
    public bool hasTexture(MaterialTextureInfo info);
    public bool feedbackEnabled();
    public bool usesDeterministicFilter();
    public float lod0();
    [mutating] public void setLod0(float lod);
    public MaterialTextureSampler asDeterministic();
    [mutating] public void advanceDeterministicRng();
    [mutating] public void setSeed(uint value);
    public void writeBackSeed(inout uint outSeed);
    [mutating] public bool trySample(MaterialTextureInfo info, float2 uv, inout float4 value);
};

// 4-byte deterministic Mip0 sampler (shadow transmittance and Mip0 probes).
public struct Mip0MaterialTextureSampler : IMaterialTextureSampler
{
    // bits [0..28]: materialTextureCount, bit 31: feedbackEnabled.
    public uint countAndFlags;

    public uint textureCount() { return countAndFlags & kMaterialTextureCountMask; }
    public bool hasTextures() { return textureCount() > 1u; }
    public bool hasTexture(MaterialTextureInfo info) { return info.textureIndex < textureCount(); }
    public bool feedbackEnabled() { return (countAndFlags & kMaterialTextureSamplerFeedback) != 0u; }
    public bool usesDeterministicFilter() { return true; }
    public float lod0() { return 0.0; }
    [mutating] public void setLod0(float lod) {}
    public MaterialTextureSampler asDeterministic()
    {
        MaterialTextureSampler result;
        result.isotropicLod0 = 0.0;
        result.countAndFlags = countAndFlags | kMaterialTextureSamplerDeterministicMip0;
        return result;
    }
    [mutating] public void advanceDeterministicRng() {}
    [mutating] public void setSeed(uint value) {}
    public void writeBackSeed(inout uint outSeed) {}

    [mutating]
    public bool trySample(MaterialTextureInfo info, float2 uv, inout float4 value)
    {
        if (!hasTexture(info)) { return false; }

        uint textureIndex = info.textureIndex;
        TextureSamplingMetadata metadata = sceneTextureSamplingMetadata()[textureIndex];
        if (feedbackEnabled() && streamTextureDemandEnabled(metadata)) {
            recordTextureDemand(sceneTextureDemandMip(), sceneTextureDemandHits(), textureIndex, 0u);
        }
        float2 mappedUv = transformMaterialUv(info, uv);
        float4 raw = sampleResidentTexelMip0(textureIndex, mappedUv, metadata);
        value = decodeMaterialTextureSample(raw, info.transform0.w);
        return true;
    }
};

// 8-byte deterministic / hardware-filtered sampler (Deferred, Debug, Terrain weights).
public struct MaterialTextureSampler : IMaterialTextureSampler
{
    public float isotropicLod0;
    // bits [0..28]: materialTextureCount, bit 30: deterministicMip0, bit 31: feedbackEnabled.
    public uint countAndFlags;

    public uint textureCount() { return countAndFlags & kMaterialTextureCountMask; }
    public bool hasTextures() { return textureCount() > 1u; }
    public bool hasTexture(MaterialTextureInfo info) { return info.textureIndex < textureCount(); }
    public bool feedbackEnabled() { return (countAndFlags & kMaterialTextureSamplerFeedback) != 0u; }
    public bool deterministicMip0() { return (countAndFlags & kMaterialTextureSamplerDeterministicMip0) != 0u; }
    public bool usesDeterministicFilter() { return true; }
    public float lod0() { return isotropicLod0; }
    [mutating] public void setLod0(float lod) { isotropicLod0 = lod; }
    public MaterialTextureSampler asDeterministic() { return this; }
    [mutating] public void advanceDeterministicRng() {}
    [mutating] public void setSeed(uint value) {}
    public void writeBackSeed(inout uint outSeed) {}

    [mutating]
    public bool trySample(MaterialTextureInfo info, float2 uv, inout float4 value)
    {
        if (!hasTexture(info)) { return false; }

        uint textureIndex = info.textureIndex;
        TextureSamplingMetadata metadata = sceneTextureSamplingMetadata()[textureIndex];
        bool mip0 = deterministicMip0();
        float2 mappedUv;
        float mipLevel = prepareMaterialTextureSample(info, uv, metadata, isotropicLod0, feedbackEnabled(), mip0, mappedUv);
        float4 raw = mip0
            ? sampleResidentTexelMip0(textureIndex, mappedUv, metadata)
            : sampleResidentMaterialTexture(sceneMaterialTexture(textureIndex),
                sceneMaterialSampler(), mappedUv, mipLevel, max(metadata.samplingFloor, 0.0));
        value = decodeMaterialTextureSample(raw, info.transform0.w);
        return true;
    }
};

#if !METALLIC_REALTIME_DEFERRED || METALLIC_DEFERRED_STOCHASTIC_FILTERING
// 16-byte stochastic texture filtering (STF) sampler (PathTracing and Deferred STF comparison).
public struct StochasticMaterialTextureSampler : IMaterialTextureSampler
{
    public MaterialTextureSampler base;
    public uint accumulationFrame;
    public uint seed;

    public bool hasTextures() { return base.hasTextures(); }
    public bool hasTexture(MaterialTextureInfo info) { return base.hasTexture(info); }
    public bool feedbackEnabled() { return base.feedbackEnabled(); }
    public bool deterministicMip0() { return base.deterministicMip0(); }
    public bool usesDeterministicFilter()
    {
#if METALLIC_REALTIME_DEFERRED
        return (base.countAndFlags & kMaterialTextureSamplerDeterministicFilter) != 0u;
#else
        return false;
#endif
    }
    public float lod0() { return base.isotropicLod0; }
    [mutating] public void setLod0(float lod) { base.isotropicLod0 = lod; }
    public MaterialTextureSampler asDeterministic() { return base; }
    [mutating] public void advanceDeterministicRng() { rand4(seed); }
    [mutating] public void setSeed(uint value) { seed = value; }
    public void writeBackSeed(inout uint outSeed) { outSeed = seed; }

    [mutating]
    public bool trySample(MaterialTextureInfo info, float2 uv, inout float4 value)
    {
        if (!hasTexture(info)) { return false; }

        uint textureIndex = info.textureIndex;
        TextureSamplingMetadata metadata = sceneTextureSamplingMetadata()[textureIndex];
        bool mip0 = deterministicMip0();
        float2 mappedUv;
        float mipLevel = prepareMaterialTextureSample(info, uv, metadata, base.isotropicLod0, feedbackEnabled(), mip0, mappedUv);
        float mipFloor = max(metadata.samplingFloor, 0.0);
        float4 raw;
        if (mip0) {
            raw = sampleResidentTexelMip0(textureIndex, mappedUv, metadata);
        }
#if METALLIC_REALTIME_DEFERRED
        else if (usesDeterministicFilter()) {
            // Preserve the subsequent lighting/feedback random dimensions when
            // comparing filtering modes; only the texture estimator changes.
            rand4(seed);
            raw = sampleResidentMaterialTexture(sceneMaterialTexture(textureIndex),
                sceneMaterialSampler(), mappedUv, mipLevel, mipFloor);
        }
#endif
        else {
            uint localSeed = seed;
            raw = sampleResidentTexelStf(textureIndex, mappedUv, metadata, mipLevel, accumulationFrame, localSeed);
            seed = localSeed;
        }
        value = decodeMaterialTextureSample(raw, info.transform0.w);
        return true;
    }
};
#endif

public Mip0MaterialTextureSampler makeMip0MaterialTextureSampler(ScenePathTracePush push)
{
    Mip0MaterialTextureSampler sampler;
    sampler.countAndFlags = packMaterialTextureCountAndFlags(
        push.materialTextureCount, push.textureFeedbackEnabled != 0u, false, false);
    return sampler;
}

public MaterialTextureSampler makeDeterministicMaterialTextureSamplerResolved(
    ScenePathTracePush push,
    float isotropicLod0,
    bool deterministicMip0 = false)
{
    MaterialTextureSampler sampler;
    sampler.isotropicLod0 = isotropicLod0;
    sampler.countAndFlags = packMaterialTextureCountAndFlags(
        push.materialTextureCount, push.textureFeedbackEnabled != 0u, deterministicMip0, false);
    return sampler;
}

public MaterialTextureSampler makeDeterministicMaterialTextureSampler(
    HitInfo hit,
    RayCone rayCone,
    float3 rayDirection,
    ScenePathTracePush push,
    bool deterministicMip0 = false,
    TextureFootprint footprint = (TextureFootprint)0)
{
    if (!deterministicMip0 && sceneHasMaterialTextures(push)) {
        footprint = resolveRayConeTextureFootprint(hit, rayCone, rayDirection, footprint);
    }
    return makeDeterministicMaterialTextureSamplerResolved(push, footprint.isotropicLod0, deterministicMip0);
}

#if !METALLIC_REALTIME_DEFERRED || METALLIC_DEFERRED_STOCHASTIC_FILTERING
public StochasticMaterialTextureSampler makeStochasticMaterialTextureSamplerResolved(
    ScenePathTracePush push,
    float isotropicLod0,
    bool deterministicMip0,
    uint seed)
{
    StochasticMaterialTextureSampler sampler;
    sampler.base.isotropicLod0 = isotropicLod0;
    sampler.base.countAndFlags = packMaterialTextureCountAndFlags(
        push.materialTextureCount,
        push.textureFeedbackEnabled != 0u,
        deterministicMip0,
        usesDeterministicMaterialFiltering(push));
    sampler.accumulationFrame = push.accumulationFrame;
    sampler.seed = seed;
    return sampler;
}

public StochasticMaterialTextureSampler makeStochasticMaterialTextureSampler(
    HitInfo hit,
    RayCone rayCone,
    float3 rayDirection,
    ScenePathTracePush push,
    bool deterministicMip0,
    uint seed,
    TextureFootprint footprint = (TextureFootprint)0)
{
    if (!deterministicMip0 && sceneHasMaterialTextures(push)) {
        footprint = resolveRayConeTextureFootprint(hit, rayCone, rayDirection, footprint);
    }
    return makeStochasticMaterialTextureSamplerResolved(push, footprint.isotropicLod0, deterministicMip0, seed);
}
#endif

#if METALLIC_REALTIME_DEFERRED && !METALLIC_DEFERRED_STOCHASTIC_FILTERING
public typealias SceneDefaultMaterialTextureSampler = MaterialTextureSampler;
public SceneDefaultMaterialTextureSampler makeSceneMaterialTextureSamplerResolved(
    ScenePathTracePush push,
    float isotropicLod0,
    bool deterministicMip0,
    uint seed)
{
    return makeDeterministicMaterialTextureSamplerResolved(push, isotropicLod0, deterministicMip0);
}
#else
public typealias SceneDefaultMaterialTextureSampler = StochasticMaterialTextureSampler;
public SceneDefaultMaterialTextureSampler makeSceneMaterialTextureSamplerResolved(
    ScenePathTracePush push,
    float isotropicLod0,
    bool deterministicMip0,
    uint seed)
{
    return makeStochasticMaterialTextureSamplerResolved(push, isotropicLod0, deterministicMip0, seed);
}
#endif

} // namespace Metallic.SceneSurface
