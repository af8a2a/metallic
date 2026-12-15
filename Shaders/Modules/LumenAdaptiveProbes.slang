module LumenAdaptiveProbes;

import LumenProbeMath;

namespace Metallic.Lumen
{
public static const uint kLumenProbeDownsampleFactor = 16u;
public static const uint kLumenProbeGatherResolution = 8u;
#if defined(METALLIC_LUMEN_TRACE_RESOLUTION_16)
public static const uint kLumenProbeTraceResolution = 16u;
#else
public static const uint kLumenProbeTraceResolution = 8u;
#endif
public static const uint kLumenProbeSlotsPerTile = 9u;
public static const uint kLumenAdaptiveProbesPerTile = kLumenProbeSlotsPerTile - 1u;
public static const uint kLumenIrradianceProbeResolution = 6u;
public static const uint kLumenIrradianceProbeWithBorderResolution = kLumenIrradianceProbeResolution + 2u;
public static const uint kLumenProbeSlotsPerTileAxis = 3u;
public static const uint kLumenIrradianceProbeTileStride = kLumenProbeSlotsPerTileAxis * kLumenIrradianceProbeWithBorderResolution;
public static const uint kLumenInvalidProbe = ~0u;

static const float kProbeInterpolationDepthWeight = -10000.0f;
static const float kProbeInterpolationDepthWeightFallback = -1000.0f;
static const float kMinProbeInterpolationWeight = 0.01f;

public struct LumenProbeSample
{
    public uint4 indices;
    public float4 weights;
    public float4 fallbackWeights;
    public bool lightingValid;
};

public uint lumenProbeIndex(uint2 tile, uint slot, uint probeWidth)
{
    return (tile.y * probeWidth + tile.x) * kLumenProbeSlotsPerTile + slot;
}

public uint lumenPackedUniformProbeIndex(uint2 tile, uint probeWidth)
{
    return tile.y * probeWidth + tile.x;
}

public uint2 lumenPackedProbeAtlasCoord(uint probeIndex, uint probeWidth)
{
    return uint2(probeIndex % probeWidth, probeIndex / probeWidth);
}

// A screen tile owns one uniform and eight adaptive slots, packed into 3x3 bordered probes.
public uint2 lumenProbeAtlasCoord(uint probeIndex, uint probeWidth)
{
    uint tile = probeIndex / kLumenProbeSlotsPerTile;
    uint slot = probeIndex % kLumenProbeSlotsPerTile;
    return uint2(tile % probeWidth, tile / probeWidth) * kLumenProbeSlotsPerTileAxis
        + uint2(slot % kLumenProbeSlotsPerTileAxis, slot / kLumenProbeSlotsPerTileAxis);
}

public uint lumenProbeGatherAddress(uint probeIndex, uint2 ray)
{
    return (probeIndex * kLumenProbeGatherResolution + ray.y) * kLumenProbeGatherResolution + ray.x;
}

public uint lumenProbeTraceAddress(uint probeIndex, uint2 ray)
{
    return (probeIndex * kLumenProbeTraceResolution + ray.y) * kLumenProbeTraceResolution + ray.x;
}

// UE6 LumenScreenProbeGather.cpp: Rank-1 lattice (i, 3i mod 8) indexed by bit-reversed frameIndex % 8.
uint2 probeTileJitter(uint frameIndex)
{
    const uint latticeIndex = reversebits(frameIndex & 7u) >> 29u;
    return uint2((latticeIndex * kLumenProbeDownsampleFactor) / 8u,
        (((3u * latticeIndex) & 7u) * kLumenProbeDownsampleFactor) / 8u);
}

// UE6 GetScreenTileCoord, centered for adaptive probes and clamped to valid tiles.
public uint2 lumenScreenTileCoord(uint2 probePixel, uint2 probeSize, uint frameIndex)
{
    const int2 tileOffset = int2(probePixel) - int2(probeTileJitter(frameIndex)) + int(kLumenProbeDownsampleFactor / 2u);
    return min(uint2(max(tileOffset, 0)) / kLumenProbeDownsampleFactor, probeSize - 1u);
}

public uint2 lumenUniformProbePosition(uint2 tile, uint2 viewSize, uint frameIndex)
{
    return min(tile * kLumenProbeDownsampleFactor + probeTileJitter(frameIndex), viewSize - 1u);
}

public uint2 adaptiveProbePosition(uint2 tile, uint sampleIndex, uint frameIndex)
{
    uint2 uniformPosition = tile * kLumenProbeDownsampleFactor + probeTileJitter(frameIndex);
    uint2 sampleSeed = lumenRand3DPCG16(int3(tile, frameIndex & 7u)).xy;
    int2 sampleOffset = int2(clamp(lumenHammersley16(sampleIndex, kLumenAdaptiveProbesPerTile, sampleSeed) *
        kLumenProbeDownsampleFactor, 0.0f, float(kLumenProbeDownsampleFactor - 1u)));
    return uint2(int2(uniformPosition) - int(kLumenProbeDownsampleFactor / 2u) + sampleOffset);
}

uint2 firstUniformCorner(uint2 pixel, float2 noiseOffset, uint2 viewSize, uint2 probeSize, uint frameIndex, out uint2 screenCoord)
{
    screenCoord = uint2(clamp(float2(pixel) - float2(probeTileJitter(frameIndex)) + noiseOffset, 0.0f, float2(viewSize) - 1.0f));
    return min(screenCoord / kLumenProbeDownsampleFactor, max(probeSize, 2u) - 2u);
}

uint2 uniformCornerTile(uint2 firstCorner, uint corner, uint2 probeSize)
{
    return min(firstCorner + uint2(corner % 2u, corner / 2u), probeSize - 1u);
}

// UE6 CalculateUniformUpsampleInterpolationWeights for opaque material mip 0.
LumenProbeSample calculateUniformProbeWeights(uint2 pixel, float2 noiseOffset, uint2 viewSize, uint2 probeSize, float4 receiver,
    float3 normal, Texture2D<float4> position, uint frameIndex, out uint2 firstCorner)
{
    uint2 screenCoord;
    firstCorner = firstUniformCorner(pixel, noiseOffset, viewSize, probeSize, frameIndex, screenCoord);
    const uint bilinearExpand = 1u;
    float2 bilinear = float2(screenCoord - firstCorner * kLumenProbeDownsampleFactor + bilinearExpand) /
        float(kLumenProbeDownsampleFactor + 2u * bilinearExpand);

    float4 interpolationWeights = float4((1.0f - bilinear.y) * (1.0f - bilinear.x), (1.0f - bilinear.y) * bilinear.x,
        bilinear.y * (1.0f - bilinear.x), bilinear.y * bilinear.x);
    LumenProbeSample sample;
    sample.lightingValid = false;
    sample.weights = interpolationWeights;
    sample.fallbackWeights = interpolationWeights;
    float4 scenePlane = float4(normal, dot(receiver.xyz, normal));
    [unroll]
    for (uint corner = 0u; corner < 4u; ++corner) {
        uint2 tile = uniformCornerTile(firstCorner, corner, probeSize);
        sample.indices[corner] = lumenProbeIndex(tile, 0u, probeSize.x);
        float4 probe = position.Load(int3(lumenUniformProbePosition(tile, viewSize, frameIndex), 0));
        float planeDistance = abs(dot(float4(probe.xyz, -1.0f), scenePlane));
        float relativeDepthDifference = planeDistance / receiver.w;
        float relativeDepthDifferenceSq = relativeDepthDifference * relativeDepthDifference;
        sample.weights[corner] *= probe.w > 0.0f ? exp2(kProbeInterpolationDepthWeight * relativeDepthDifferenceSq) : 0.0f;
        sample.fallbackWeights[corner] *= probe.w > 0.0f ? exp2(kProbeInterpolationDepthWeightFallback * relativeDepthDifferenceSq) : 0.0f;
    }
    return sample;
}

// UE6 GetAdaptiveProbeInterpolationWeight, PLANE_WEIGHTING opaque branch.
float2 getAdaptiveProbeWeight(float2 screenCoord, float4 scenePlane, float sceneDepth, uint2 probePixel, float3 probePosition)
{
    float planeDistance = abs(dot(float4(probePosition, -1.0f), scenePlane));
    float relativeDepthDifference = planeDistance / sceneDepth;
    float relativeDepthDifferenceSq = relativeDepthDifference * relativeDepthDifference;
    float depthWeight = exp2(kProbeInterpolationDepthWeight * relativeDepthDifferenceSq);
    float fallbackDepthWeight = exp2(kProbeInterpolationDepthWeightFallback * relativeDepthDifferenceSq);
    float2 distanceToScreenProbe = abs(float2(probePixel) - screenCoord);
    const float2 tent = 1.0f - saturate(distanceToScreenProbe / float(kLumenProbeDownsampleFactor));
    const float cornerWeight = tent.x * tent.y;
    return float2(depthWeight * cornerWeight, fallbackDepthWeight * cornerWeight);
}

// UE 5.7.4 ScreenProbeAdaptivePlacementMarkCS. Positions and linear depth come from Deferred.
public bool markAdaptiveProbe(uint2 pixel, uint2 viewSize, uint2 probeSize, Texture2D<float4> position,
    Texture2D<float4> normal, uint frameIndex, out float4 receiver, out float3 receiverNormal, out uint2 firstCorner)
{
    receiver = 0.0f;
    receiverNormal = 0.0f;
    firstCorner = uint2(0u);
    if (any(pixel >= viewSize)) {
        return false;
    }
    receiver = position.Load(int3(pixel, 0));
    if (receiver.w <= 0.0f) {
        return false;
    }
    receiverNormal = normalize(normal.Load(int3(pixel, 0)).xyz);
    LumenProbeSample sample = calculateUniformProbeWeights(pixel, float2(0.0f), viewSize, probeSize, receiver, receiverNormal,
        position, frameIndex, firstCorner);
    return dot(sample.weights, 1.0f) < kMinProbeInterpolationWeight;
}

// UE 5.7.4 ScreenProbeAdaptivePlacementSpawnCS, reading Metallic's tile placement masks.
public bool shouldSpawnPackedAdaptiveProbe(uint2 pixel, uint sampleIndex, uint2 viewSize, uint2 probeSize,
    Texture2D<float4> position, Texture2D<float4> normal, RWStructuredBuffer<uint> placementMasks, uint frameIndex)
{
    uint2 screenCoord;
    uint2 firstCorner = firstUniformCorner(pixel, float2(0.0f), viewSize, probeSize, frameIndex, screenCoord);
    float4 receiver = position.Load(int3(pixel, 0));
    float3 receiverNormal = normalize(normal.Load(int3(pixel, 0)).xyz);
    float4 scenePlane = float4(receiverNormal, dot(receiver.xyz, receiverNormal));
    float4 cornerWeights = 0.0f;
    for (uint corner = 0u; corner < 4u; ++corner) {
        uint2 cornerTile = uniformCornerTile(firstCorner, corner, probeSize);
        uint cornerPlacementMask = placementMasks[lumenPackedUniformProbeIndex(cornerTile, probeSize.x)];
        while (cornerPlacementMask != 0u) {
            const uint cornerSampleIndex = uint(firstbitlow(cornerPlacementMask));
            const uint cornerBitMask = 1u << cornerSampleIndex;
            cornerPlacementMask ^= cornerBitMask;
            if (cornerSampleIndex >= sampleIndex) {
                break;
            }
            uint2 cornerPixel = adaptiveProbePosition(cornerTile, cornerSampleIndex, frameIndex);
            float3 cornerPosition = position.Load(int3(cornerPixel, 0)).xyz;
            const float2 weight = getAdaptiveProbeWeight(float2(pixel), scenePlane, receiver.w, cornerPixel, cornerPosition);
            cornerWeights[corner] = max(cornerWeights[corner], weight.x);
            if (dot(cornerWeights, 1.0f) >= kMinProbeInterpolationWeight) {
                return false;
            }
        }
    }
    return true;
}

// UE 5.7.4 ScreenProbeAdaptivePlacementSpawnCS. Evaluate the lower-index Mark predicates
// from read-only guides, and write deterministic tile-local slots instead of a global compacted atlas.
public uint2 placeLumenAdaptiveProbe(uint2 tile, uint slot, uint2 viewSize, uint2 probeSize,
    Texture2D<float4> position, Texture2D<float4> normal, uint frameIndex)
{
    const uint2 invalid = uint2(kLumenInvalidProbe);
    if (slot == 0u) {
        uint2 uniformPixel = lumenUniformProbePosition(tile, viewSize, frameIndex);
        return position.Load(int3(uniformPixel, 0)).w > 0.0f ? uniformPixel : invalid;
    }

    uint sampleIndex = slot - 1u;
    uint2 pixel = adaptiveProbePosition(tile, sampleIndex, frameIndex);
    float4 receiver;
    float3 receiverNormal;
    uint2 firstCorner;
    if (!markAdaptiveProbe(pixel, viewSize, probeSize, position, normal, frameIndex, receiver, receiverNormal, firstCorner)) {
        return invalid;
    }

    float4 scenePlane = float4(receiverNormal, dot(receiver.xyz, receiverNormal));
    float4 cornerWeights = 0.0f;
    for (uint corner = 0u; corner < 4u; ++corner) {
        uint2 cornerTile = uniformCornerTile(firstCorner, corner, probeSize);
        for (uint candidate = 0u; candidate < sampleIndex; ++candidate) {
            uint2 cornerPixel = adaptiveProbePosition(cornerTile, candidate, frameIndex);
            float4 cornerReceiver;
            float3 cornerNormal;
            uint2 unusedCorner;
            if (markAdaptiveProbe(cornerPixel, viewSize, probeSize, position, normal, frameIndex, cornerReceiver,
                    cornerNormal, unusedCorner)) {
                float2 weight = getAdaptiveProbeWeight(float2(pixel), scenePlane, receiver.w, cornerPixel, cornerReceiver.xyz);
                cornerWeights[corner] = max(cornerWeights[corner], weight.x);
                if (dot(cornerWeights, 1.0f) >= kMinProbeInterpolationWeight) {
                    return invalid;
                }
            }
        }
    }
    return pixel;
}

void normalizeLumenProbeSample(inout LumenProbeSample sample)
{
    float weightSum = dot(sample.weights, 1.0f);
    sample.lightingValid = weightSum >= kMinProbeInterpolationWeight;
    if (!sample.lightingValid) {
        sample.weights = sample.fallbackWeights;
        weightSum = dot(sample.weights, 1.0f);
        sample.lightingValid = weightSum >= kMinProbeInterpolationWeight;
    }
    if (sample.lightingValid) {
        sample.weights /= max(weightSum, kMinProbeInterpolationWeight);
    } else {
        sample.weights = 0.0f;
    }
}

// UE6 CalculateUpsampleInterpolationWeights. Substitute the best adaptive probe for a weak uniform corner.
public LumenProbeSample calculateLumenAdaptiveInterpolation(uint2 pixel, float2 noiseOffset, uint2 viewSize, uint2 probeSize, float4 receiver,
    float3 normal, Texture2D<float4> position, StructuredBuffer<uint2> probes, uint frameIndex)
{
    uint2 firstCorner;
    LumenProbeSample sample = calculateUniformProbeWeights(pixel, noiseOffset, viewSize, probeSize, receiver, normal, position,
        frameIndex, firstCorner);
    float4 scenePlane = float4(normal, dot(receiver.xyz, normal));
    const float2 adaptiveWeightCoord = clamp(float2(pixel) + noiseOffset, 0.0f, float2(viewSize) - 1.0f);
    [unroll]
    for (uint corner = 0u; corner < 4u; ++corner) {
        if (sample.weights[corner] >= kMinProbeInterpolationWeight) {
            continue;
        }
        uint2 tile = uniformCornerTile(firstCorner, corner, probeSize);
        for (uint slot = 1u; slot < kLumenProbeSlotsPerTile; ++slot) {
            uint index = lumenProbeIndex(tile, slot, probeSize.x);
            uint2 probePixel = probes[index];
            if (probePixel.x == kLumenInvalidProbe) {
                continue;
            }
            float3 probePosition = position.Load(int3(probePixel, 0)).xyz;
            const float2 weight = getAdaptiveProbeWeight(adaptiveWeightCoord, scenePlane, receiver.w, probePixel, probePosition);
            if (weight.x > sample.weights[corner]) {
                sample.weights[corner] = weight.x;
                sample.fallbackWeights[corner] = weight.y;
                sample.indices[corner] = index;
            }
        }
    }

    normalizeLumenProbeSample(sample);
    return sample;
}

// UE6 CalculateUpsampleInterpolationWeights with a global adaptive suffix and a per-tile reverse list.
public LumenProbeSample calculateLumenPackedAdaptiveInterpolation(uint2 pixel, float2 noiseOffset, uint2 viewSize, uint2 probeSize,
    float4 receiver, float3 normal, Texture2D<float4> position, StructuredBuffer<uint2> probes,
    StructuredBuffer<uint> tileCounts, StructuredBuffer<uint> tileIndices, uint frameIndex)
{
    uint2 firstCorner;
    LumenProbeSample sample = calculateUniformProbeWeights(pixel, noiseOffset, viewSize, probeSize, receiver, normal, position,
        frameIndex, firstCorner);
    const uint uniformCount = probeSize.x * probeSize.y;
    float4 scenePlane = float4(normal, dot(receiver.xyz, normal));
    const float2 adaptiveWeightCoord = clamp(float2(pixel) + noiseOffset, 0.0f, float2(viewSize) - 1.0f);
    [unroll]
    for (uint corner = 0u; corner < 4u; ++corner) {
        uint2 tile = uniformCornerTile(firstCorner, corner, probeSize);
        uint tileIndex = lumenPackedUniformProbeIndex(tile, probeSize.x);
        sample.indices[corner] = tileIndex;
        if (sample.weights[corner] < kMinProbeInterpolationWeight) {
            uint count = tileCounts[tileIndex];
            for (uint listIndex = 0u; listIndex < count; ++listIndex) {
                uint index = uniformCount + tileIndices[tileIndex * kLumenAdaptiveProbesPerTile + listIndex];
                uint2 probePixel = probes[index];
                float3 probePosition = position.Load(int3(probePixel, 0)).xyz;
                const float2 weight = getAdaptiveProbeWeight(adaptiveWeightCoord, scenePlane, receiver.w, probePixel, probePosition);
                if (weight.x > sample.weights[corner]) {
                    sample.weights[corner] = weight.x;
                    sample.fallbackWeights[corner] = weight.y;
                    sample.indices[corner] = index;
                }
            }
        }
    }
    normalizeLumenProbeSample(sample);
    return sample;
}
} // namespace Metallic.Lumen
