#language slang 2026
module StreamTextureSampling;

namespace Metallic
{

// The host publishes one immutable entry per bound texture slot for this frame.
// Width/height describe the actual resident texture, including NPOT mip tails.
public struct TextureSamplingMetadata
{
    public float samplingFloor;
    // Exact POT dimension LOD, or negative resident pixel area for GPU log2.
    public float residentLodTerm;
    public uint residentWidth;
    public uint residentHeight;
    public uint residentMipCount;
    public uint residentFirstMipAndFlags;
};

public bool streamTextureDemandEnabled(TextureSamplingMetadata metadata)
{
    return (metadata.residentFirstMipAndFlags & 0x80000000u) != 0u;
}

#if METALLIC_TEXTURE_FEEDBACK_WAVE_HISTOGRAM && !METALLIC_TEXTURE_FEEDBACK_WAVE
#error METALLIC_TEXTURE_FEEDBACK_WAVE_HISTOGRAM requires METALLIC_TEXTURE_FEEDBACK_WAVE
#endif

public static const uint kTextureFeedbackWaveHistogramBuckets = 64u;
public static const uint kTextureFeedbackWaveHistogramWords = 4u + 2u * kTextureFeedbackWaveHistogramBuckets;

// The caller validates the record and all participating lanes use the same buffer.
// METALLIC_TEXTURE_FEEDBACK_WAVE (and its [MaximallyReconverges] compute entry attribute)
// is diagnostic-only (default off; not adopted for production - see Documentation/TextureFeedbackWave.md).
// Production compute path tracing retains per-lane atomics in the #else path.
public void recordTextureDemand(RWStructuredBuffer<uint> demandMip, RWStructuredBuffer<uint> demandHits,
    uint textureIndex, uint wantedMip)
{
#if METALLIC_TEXTURE_FEEDBACK_WAVE
    bool pending = true;
#if METALLIC_TEXTURE_FEEDBACK_WAVE_HISTOGRAM
    uint activeLanes = WaveActiveCountBits(true);
    uint subgroupSize = WaveGetLaneCount();
    uint distinctKeys = 0u;
#endif
    for (;;) {
        uint key = WaveActiveMin(pending ? textureIndex : 0xffffffffu);
        if (key == 0xffffffffu) { break; }
#if METALLIC_TEXTURE_FEEDBACK_WAVE_HISTOGRAM
        distinctKeys += 1u;
#endif
        bool selected = pending && textureIndex == key;
        uint mip = WaveActiveMin(selected ? wantedMip : 0xffffffffu);
        uint hits = WaveActiveSum(selected ? 1u : 0u);
        if (WaveIsFirstLane()) {
            uint ignored;
            InterlockedMin(demandMip[key], mip, ignored);
            InterlockedAdd(demandHits[key], hits, ignored);
        }
        pending = pending && !selected;
    }
#if METALLIC_TEXTURE_FEEDBACK_WAVE_HISTOGRAM
    if (WaveIsFirstLane() && distinctKeys > 0u) {
        uint totalWords = 0u;
        uint stride = 0u;
        demandHits.GetDimensions(totalWords, stride);
        if (totalWords >= kTextureFeedbackWaveHistogramWords) {
            uint base = totalWords - kTextureFeedbackWaveHistogramWords;
            uint ignored;
            InterlockedAdd(demandHits[base + 0u], 1u, ignored);
            InterlockedAdd(demandHits[base + 1u], activeLanes, ignored);
            InterlockedAdd(demandHits[base + 2u], distinctKeys, ignored);
            InterlockedMax(demandHits[base + 3u], subgroupSize, ignored);
            uint keyBucket = min(distinctKeys, kTextureFeedbackWaveHistogramBuckets) - 1u;
            uint laneBucket = min(max(activeLanes, 1u), kTextureFeedbackWaveHistogramBuckets) - 1u;
            InterlockedAdd(demandHits[base + 4u + keyBucket], 1u, ignored);
            InterlockedAdd(demandHits[base + 4u + kTextureFeedbackWaveHistogramBuckets + laneBucket], 1u, ignored);
        }
    }
#endif
#elif defined(METALLIC_REALTIME_DEFERRED) && METALLIC_REALTIME_DEFERRED && defined(METALLIC_DEFERRED_FAST_PATH) && METALLIC_DEFERRED_FAST_PATH
    uint firstTex = WaveReadLaneFirst(textureIndex);
    uint activeMask = WaveActiveBallot(true).x;
    if (WaveActiveBallot(textureIndex == firstTex).x == activeMask) {
        uint minMip = WaveActiveMin(wantedMip);
        uint hits = countbits(activeMask);
        if (WaveIsFirstLane()) {
            uint ignored;
            InterlockedMin(demandMip[firstTex], minMip, ignored);
            InterlockedAdd(demandHits[firstTex], hits, ignored);
        }
        return;
    }
    uint ignored;
    InterlockedMin(demandMip[textureIndex], wantedMip, ignored);
    InterlockedAdd(demandHits[textureIndex], 1u, ignored);
#else
    uint ignored;
    InterlockedMin(demandMip[textureIndex], wantedMip, ignored);
    InterlockedAdd(demandHits[textureIndex], 1u, ignored);
#endif
}

// Trusted scene entry: callers retain the material texture-index check, and
// host validation ties metadata/demand counts to the same texture snapshot.
public float streamTextureSamplingFloor(StructuredBuffer<TextureSamplingMetadata> metadata, uint textureIndex)
{
    return max(metadata[textureIndex].samplingFloor, 0.0);
}

// Diagnostic and deterministic coverage paths request the finest source mip;
// publication and memory budgets still control which mip is available this frame.
public void requestStreamTextureMip0(StructuredBuffer<TextureSamplingMetadata> metadata,
    RWStructuredBuffer<uint> demandMip, RWStructuredBuffer<uint> demandHits, uint textureIndex)
{
    if (streamTextureDemandEnabled(metadata[textureIndex])) {
        recordTextureDemand(demandMip, demandHits, textureIndex, 0u);
    }
}
} // namespace Metallic
