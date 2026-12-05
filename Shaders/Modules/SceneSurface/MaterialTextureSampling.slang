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
    HitInfo hit,
    RayCone rayCone,
    float3 rayDirection,
    TextureFootprint footprint)
{
    if ((footprint.flags & kTextureFootprintIsotropic0) == 0u) {
        float normalTerm = sqrt(max(abs(dot(rayDirection, hit.geometryNormal)), 0.000001));
        footprint.isotropicLod0 = hit.rayConeLodConstant + safeLog2(max(abs(rayCone.width), 0.000001) / normalTerm);
        footprint.flags |= kTextureFootprintIsotropic0;
    }
    return footprint;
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

public static const uint kMaterialTextureSamplerFeedback = 1u << 0u;
public static const uint kMaterialTextureSamplerDeterministicMip0 = 1u << 1u;
public static const uint kMaterialTextureSamplerDeterministicFilter = 1u << 2u;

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
#endif

public float materialTextureSamplingFloor(uint textureIndex)
{
    return streamTextureSamplingFloor(sceneTextureSamplingMetadata(), textureIndex);
}

internal float4 sampleResidentTexel(
    uint textureIndex,
    float2 mappedUv,
    TextureSamplingMetadata metadata,
    float mipLevel,
    bool deterministicMip0,
    bool deterministicFilter,
    uint accumulationFrame,
    inout uint seed)
{
    float mipFloor = max(metadata.samplingFloor, 0.0);
    if (deterministicMip0) {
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
#if METALLIC_REALTIME_DEFERRED
#if !METALLIC_DEFERRED_STOCHASTIC_FILTERING
    rand4(seed);
    return sampleResidentMaterialTexture(sceneMaterialTexture(textureIndex),
        sceneMaterialSampler(), mappedUv, mipLevel, mipFloor);
#else
    if (deterministicFilter) {
        // Preserve the subsequent lighting/feedback random dimensions when
        // comparing filtering modes; only the texture estimator changes.
        rand4(seed);
        return sampleResidentMaterialTexture(sceneMaterialTexture(textureIndex),
            sceneMaterialSampler(), mappedUv, mipLevel, mipFloor);
    }
#endif
#endif
#if !METALLIC_REALTIME_DEFERRED || METALLIC_DEFERRED_STOCHASTIC_FILTERING
    STF_SamplerState samplerState = makeMaterialStfSampler(accumulationFrame, seed);
    return loadMaterialSTFTextureFromSamplePosition(samplerState,
        sceneMaterialTexture(textureIndex), mappedUv, max(mipLevel, mipFloor),
        metadata.residentWidth, metadata.residentHeight, metadata.residentMipCount);
#endif
}

// Per-hit texture sampling context holding the resolved ray-cone LOD and
// uniform frame/filtering flags so multi-slot material evaluation avoids
// passing push constants, hit/cone structs, and footprints on every slot.
public struct MaterialTextureSampler
{
    public float isotropicLod0;
    public uint materialTextureCount;
    public uint accumulationFrame;
    public uint flags;
    public uint seed;

    public bool hasTextures() { return materialTextureCount > 1u; }
    public bool hasTexture(MaterialTextureInfo info) { return info.textureIndex < materialTextureCount; }
    public bool feedbackEnabled() { return (flags & kMaterialTextureSamplerFeedback) != 0u; }
    public bool deterministicMip0() { return (flags & kMaterialTextureSamplerDeterministicMip0) != 0u; }
    public bool deterministicFilter() { return (flags & kMaterialTextureSamplerDeterministicFilter) != 0u; }

    [mutating]
    public float4 sample(MaterialTextureInfo info, float2 uv, float4 fallback, out bool sampled)
    {
        sampled = hasTexture(info);
        if (!sampled) { return fallback; }

        uint textureIndex = info.textureIndex;
        TextureSamplingMetadata metadata = sceneTextureSamplingMetadata()[textureIndex];
        bool mip0 = deterministicMip0();
        float uvBias = mip0 ? 0.0 : textureTransformLodBias(info);
        // The host publishes metadata for every material slot with its image generation.
        // Demand and sampling reuse the per-hit footprint and per-slot UV transform.
        if (feedbackEnabled() && streamTextureDemandEnabled(metadata)) {
            uint wantedMip = mip0 ? 0u : uint(floor(materialSourceTextureLod(info, isotropicLod0, uvBias)));
            recordTextureDemand(sceneTextureDemandMip(), sceneTextureDemandHits(), textureIndex, wantedMip);
        }
        float mipLevel = mip0 ? 0.0 : materialResidentTextureLod(metadata, isotropicLod0, uvBias);
        float2 mappedUv = transformMaterialUv(info, uv);
        uint localSeed = seed;
        float4 raw = sampleResidentTexel(textureIndex, mappedUv, metadata, mipLevel,
            mip0, deterministicFilter(), accumulationFrame, localSeed);
        seed = localSeed;
        return decodeMaterialTextureSample(raw, info.transform0.w);
    }

    [mutating]
    public float4 sample(MaterialTextureInfo info, float2 uv, float4 fallback)
    {
        bool ignored;
        return sample(info, uv, fallback, ignored);
    }
};

public MaterialTextureSampler makeMaterialTextureSamplerResolved(
    ScenePathTracePush push,
    float isotropicLod0,
    bool deterministicMip0,
    uint seed)
{
    MaterialTextureSampler sampler;
    sampler.isotropicLod0 = isotropicLod0;
    sampler.materialTextureCount = push.materialTextureCount;
    sampler.accumulationFrame = push.accumulationFrame;
    sampler.flags =
        (push.textureFeedbackEnabled != 0u ? kMaterialTextureSamplerFeedback : 0u) |
        (deterministicMip0 ? kMaterialTextureSamplerDeterministicMip0 : 0u) |
        (usesDeterministicMaterialFiltering(push) ? kMaterialTextureSamplerDeterministicFilter : 0u);
    sampler.seed = seed;
    return sampler;
}

public MaterialTextureSampler makeMaterialTextureSampler(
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
    return makeMaterialTextureSamplerResolved(push, footprint.isotropicLod0, deterministicMip0, seed);
}

public float4 loadMaterialTextureMip0(
    MaterialTextureInfo textureInfo,
    float2 uv,
    float4 fallback,
    ScenePathTracePush push)
{
    MaterialTextureSampler sampler = makeMaterialTextureSamplerResolved(push, 0.0, true, 0u);
    return sampler.sample(textureInfo, uv, fallback);
}

} // namespace Metallic.SceneSurface
