module LumenSurfaceCache;

#include "../Interop/LumenCardUpdate.h"

namespace Metallic.Lumen
{
public struct SurfaceCacheCard
{
    public float4 origin;
    public float4 axisX;
    public float4 axisY;
    public float4 axisZ;
    public uint4 metadata;
};

public float3 decodeSurfaceCacheNormal(SurfaceCacheCard card, float2 encodedNormal)
{
    float3 cardSpaceNormal;
    cardSpaceNormal.xy = encodedNormal * 2.0f - 1.0f;
    cardSpaceNormal.z = sqrt(max(1.0f - dot(cardSpaceNormal.xy, cardSpaceNormal.xy), 0.0001f));
    return normalize(card.axisX.xyz * cardSpaceNormal.x + card.axisY.xyz * cardSpaceNormal.y +
        card.axisZ.xyz * cardSpaceNormal.z);
}

// UE 5.7.4 LumenCardCommon.ush GetCardLocalPosition/GetCardWorldPosition,
// using the tile texel center to address the resident card.
public float3 surfaceCacheWorldPosition(SurfaceCacheCard card, float2 cardUV, float depth)
{
    cardUV.x = 1.0f - cardUV.x;
    float3 localPosition;
    localPosition.xy = float2(card.axisX.w, card.axisY.w) * (1.0f - 2.0f * cardUV);
    localPosition.z = -(2.0f * depth - 1.0f) * card.axisZ.w;
    return card.axisX.xyz * localPosition.x + card.axisY.xyz * localPosition.y +
        card.axisZ.xyz * localPosition.z + card.origin.xyz;
}

public struct LumenSurfaceCache
{
    public StructuredBuffer<SurfaceCacheCard> cards;
    public Texture2D<float> depth;
    public Texture2D<float4> lighting;
    public SamplerState sampler;
    public StructuredBuffer<uint> scene;
    public uint cardCount;
    public uint tileResolution;
};

public struct LumenCardSampleAccumulator
{
    public float sampleWeightSum;
    public float3 lightingSum;
    public uint cardIndex;
    public float maxSampleWeight;
    public float2 physicalAtlasUV;
    public float4 texelWeights;
};

public LumenCardSampleAccumulator initLumenCardSampleAccumulator()
{
    LumenCardSampleAccumulator accumulator = (LumenCardSampleAccumulator)0;
    accumulator.cardIndex = ~0u;
    return accumulator;
}

struct LumenCardSample
{
    float2 physicalAtlasUV;
    float4 texelBilinearWeights;
};

// UE 5.7.4 LumenSurfaceCacheSampling.ush:108, with one resident tile per card.
LumenCardSample computeSurfaceCacheSample(uint tileResolution, uint tilesPerRow, float2 physicalAtlasSize,
    float2 invPhysicalAtlasSize, uint cardIndex, float2 localSamplePosition, float2 localExtent)
{
    float2 cardUV = min(saturate(float2(+0.5f, -0.5f) * (localSamplePosition / localExtent) + 0.5f), 0.999999f);
    uint2 atlasBias = uint2(cardIndex % tilesPerRow, cardIndex / tilesPerRow) * tileResolution;
    float subTexelPrecisionBias = 1.0f / 512.0f;
    float2 coordInTile = clamp(cardUV * float(tileResolution), 0.5f,
        float(tileResolution) - 0.5f - subTexelPrecisionBias);
    float2 physicalAtlasUV = (coordInTile + float2(atlasBias)) * invPhysicalAtlasSize;
    float2 fracUV = frac(physicalAtlasUV * physicalAtlasSize + 0.5f + subTexelPrecisionBias);

    LumenCardSample sample;
    sample.physicalAtlasUV = physicalAtlasUV;
    sample.texelBilinearWeights.x = (1.0f - fracUV.x) * fracUV.y;
    sample.texelBilinearWeights.y = fracUV.x * fracUV.y;
    sample.texelBilinearWeights.z = fracUV.x * (1.0f - fracUV.y);
    sample.texelBilinearWeights.w = (1.0f - fracUV.x) * (1.0f - fracUV.y);
    return sample;
}

// UE 5.7.4 LumenSurfaceCacheSampling.ush:246.
float3 sampleSurfaceCacheAtlas(Texture2D<float4> atlas, SamplerState sampler, float2 atlasUV, float4 texelWeights)
{
    float4 sampleX4 = atlas.GatherRed(sampler, atlasUV);
    float4 sampleY4 = atlas.GatherGreen(sampler, atlasUV);
    float4 sampleZ4 = atlas.GatherBlue(sampler, atlasUV);
    float3 sample;
    sample.x = dot(sampleX4, texelWeights);
    sample.y = dot(sampleY4, texelWeights);
    sample.z = dot(sampleZ4, texelWeights);
    return sample;
}

// UE 5.7.4 LumenSurfaceCacheSampling.ush:258, opaque mesh cards and final lighting.
void sampleLumenCard(LumenSurfaceCache cache, uint tilesPerRow, float2 physicalAtlasSize, float2 invPhysicalAtlasSize,
    SurfaceCacheCard card, uint cardIndex, float3 worldPosition, float normalWeight, float surfaceCacheBias,
    inout LumenCardSampleAccumulator accumulator)
{
    float3 offset = worldPosition - card.origin.xyz;
    float3 cardSpacePosition = float3(dot(offset, card.axisX.xyz), dot(offset, card.axisY.xyz), dot(offset, card.axisZ.xyz));
    float3 localExtent = float3(card.axisX.w, card.axisY.w, card.axisZ.w);
    if (!all(abs(cardSpacePosition) <= localExtent + 0.5f * surfaceCacheBias)) {
        return;
    }

    cardSpacePosition.xy = clamp(cardSpacePosition.xy, -localExtent.xy, localExtent.xy);
    LumenCardSample cardSample = computeSurfaceCacheSample(
        cache.tileResolution, tilesPerRow, physicalAtlasSize, invPhysicalAtlasSize,
        cardIndex, cardSpacePosition.xy, localExtent.xy);
    float4 texelDepths = cache.depth.GatherRed(cache.sampler, cardSample.physicalAtlasUV);
    float normalizedHitDistance = -(cardSpacePosition.z / localExtent.z) * 0.5f + 0.5f;
    float biasThreshold = surfaceCacheBias / localExtent.z;
    float invBiasFalloff = 1.0f / (0.25f * biasThreshold);
    float4 texelVisibility = select(
        texelDepths < 1.0f,
        1.0f - saturate((abs(normalizedHitDistance - texelDepths) - biasThreshold) * invBiasFalloff),
        float4(0.0f));

    float4 texelWeights = cardSample.texelBilinearWeights * texelVisibility;
    float texelWeightSum = dot(texelWeights, 1.0f);
    float cardSampleWeight = normalWeight * texelWeightSum;
    if (cardSampleWeight > 0.0f) {
        texelWeights *= (1.0f / texelWeightSum);
        float3 finalLighting = sampleSurfaceCacheAtlas(cache.lighting, cache.sampler, cardSample.physicalAtlasUV, texelWeights);
        accumulator.lightingSum += finalLighting * cardSampleWeight;
        accumulator.sampleWeightSum += cardSampleWeight;
        if (cardSampleWeight > accumulator.maxSampleWeight) {
            accumulator.cardIndex = cardIndex;
            accumulator.physicalAtlasUV = cardSample.physicalAtlasUV;
            accumulator.texelWeights = texelWeights;
            accumulator.maxSampleWeight = cardSampleWeight;
        }
    }
}

// UE 5.7.4 LumenSurfaceCacheSampling.ush:476. Baked cards are cardinal in mesh space, so the signed
// mesh-axis projection uses the card's world-space Z axis, including mirrored instances.
public void sampleLumenMeshCards(LumenSurfaceCache cache, uint objectId, float3 worldPosition, float3 worldNormal,
    float surfaceCacheBias, inout LumenCardSampleAccumulator accumulator)
{
    uint words, stride;
    cache.scene.GetDimensions(words, stride);

    uint first = 0u;
    uint end = cache.cardCount;
    bool filterObjectId = true;
    uint2 atlasDims = uint2(0u, 0u);

    if (words >= kLumenCardSceneRangeBase && cache.scene[kLumenCardSceneHeaderWords] == kLumenCardSceneRangeTag) {
        uint rangeCount = cache.scene[kLumenCardSceneRangeCount];
        if (rangeCount <= (words - kLumenCardSceneRangeBase) / kLumenCardSceneRangeStride) {
            uint directBase = kLumenCardSceneRangeBase + rangeCount * kLumenCardSceneRangeStride;
            bool resolvedDirect = false;
            if (directBase + kLumenCardSceneDirectHeaderWords <= words &&
                cache.scene[directBase] == kLumenCardSceneDirectTag) {
                uint directCount = cache.scene[directBase + kLumenCardSceneDirectObjectCountOffset];
                if (objectId >= directCount) {
                    return;
                }
                uint entryWord = directBase + kLumenCardSceneDirectHeaderWords + objectId;
                if (entryWord < words) {
                    uint packed = cache.scene[entryWord];
                    if (packed == 0u) {
                        return;
                    }
                    if ((packed & kLumenCardSceneDirectMultiRangeBit) == 0u) {
                        first = packed & 0xffffu;
                        end = first + ((packed >> 16u) & 0x7fffu);
                        atlasDims = uint2(
                            cache.scene[directBase + kLumenCardSceneDirectAtlasWidthOffset],
                            cache.scene[directBase + kLumenCardSceneDirectAtlasHeightOffset]);
                        filterObjectId = false;
                        resolvedDirect = true;
                    }
                }
            }

            if (!resolvedDirect) {
                if (rangeCount == 0u) {
                    return;
                }
                uint lo = 0u;
                uint hi = rangeCount;
                while (lo < hi) {
                    const uint middle = lo + (hi - lo) / 2u;
                    const uint word = kLumenCardSceneRangeBase + middle * kLumenCardSceneRangeStride;
                    if (cache.scene[word] < objectId) { lo = middle + 1u; }
                    else { hi = middle; }
                }
                if (lo >= rangeCount || cache.scene[kLumenCardSceneRangeBase + lo * kLumenCardSceneRangeStride] != objectId) {
                    return;
                }
                const uint firstWord = kLumenCardSceneRangeBase + lo * kLumenCardSceneRangeStride;
                first = cache.scene[firstWord + 1u];
                end = cache.scene[firstWord + 2u];
                filterObjectId = false;
                for (uint idx = lo + 1u; idx < rangeCount; ++idx) {
                    const uint word = kLumenCardSceneRangeBase + idx * kLumenCardSceneRangeStride;
                    if (cache.scene[word] != objectId) { break; }
                    first = min(first, cache.scene[word + 1u]);
                    end = max(end, cache.scene[word + 2u]);
                    filterObjectId = true;
                }
            }
        }
    }

    if (atlasDims.x == 0u) {
        cache.depth.GetDimensions(atlasDims.x, atlasDims.y);
    }
    uint tilesPerRow = atlasDims.x / cache.tileResolution;
    float2 physicalAtlasSize = float2(atlasDims);
    float2 invPhysicalAtlasSize = 1.0f / physicalAtlasSize;

    // Single unified loop guarantees only one inlined copy of sampleLumenCard to minimize VGPR pressure.
    for (uint cardIndex = first; cardIndex < end; ++cardIndex) {
        SurfaceCacheCard card = cache.cards[cardIndex];
        if (filterObjectId && card.metadata.x != objectId) {
            continue;
        }
        float normalProjection = dot(worldNormal, card.axisZ.xyz);
        if (normalProjection > 0.0f) {
            float normalWeight = normalProjection * normalProjection;
            sampleLumenCard(cache, tilesPerRow, physicalAtlasSize, invPhysicalAtlasSize, card, cardIndex,
                worldPosition, normalWeight, surfaceCacheBias, accumulator);
        }
    }
}

// UE 5.7.4 EvaluateRayHitFromCardSampleAccumulator, final outgoing radiance only.
public float3 evaluateLumenCardRadiance(LumenCardSampleAccumulator accumulator)
{
    return accumulator.sampleWeightSum > 0.0f ? accumulator.lightingSum / accumulator.sampleWeightSum : float3(0.0f);
}
} // namespace Metallic.Lumen
