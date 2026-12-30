#language slang 2026
implementing GPUDriven;

namespace Metallic.GPUDriven
{
public static const uint kHybridBinCount = 5u;
public static const uint kHybridHardwareBin = 0u;
public static const uint kHybridHardwareAlphaBin = 1u;
public static const uint kHybridHardwareTwoSidedBin = 2u;
public static const uint kHybridSoftwareDualArgsSlot = 3u;
public static const uint kHybridSoftwareBin = 4u;
public static const uint kHybridBinHeaderWords = 16u;
public static const uint kHybridDispatchWidth = 65535u;

// Hybrid bin header word indices (words 0..4 hold the five bin counters).
public static const uint kHybridBinCapacityWord = 5u;
public static const uint kHybridBinWidthWord = 6u;
public static const uint kHybridBinHeightWord = 7u;
public static const uint kHybridBinMaxPixelsWord = 8u;
public static const uint kHybridBinSkipEmptyLateWord = 9u;
public static const uint kHybridBinSubpixelBitsWord = 10u;
public static const uint kHybridBinPixelBufferWord = 11u;
public static const uint kHybridBinCandidateCountWord = 12u;
public static const uint kHybridBinMaxGroupClustersWord = 13u;
public static const uint kHybridBinOverflowWord = 14u;
public static const uint kHybridBinActiveGroupCountWord = 15u;

// HybridPush::streamMode bitmask.
public static const uint kHybridStreamModeEnabled = 1u << 0u;
public static const uint kHybridStreamModeTessellation = 1u << 1u;
public static const uint kHybridStreamModeUnconditionalResolve = 1u << 2u;
public static const uint kHybridStreamModeSplitHardware = 1u << 3u;
public static const uint kHybridStreamModeDualWave32 = 1u << 4u;

// Header: five counters, capacity, width, height, maxPixels, empty late bin flag,
// subpixelBits, producer pixel descriptor, candidate count, max group clusters,
// overflow, active group count (the last group fields are stream-only).
// For eligible late phases reset enables word 9; cull finalization replaces it
// with the empty result before histogram, prefix and scatter consume the bins.
// Lists contain original record indices, never a reordered visibility namespace.
public uint hybridFlatGroup(uint3 group)
{
    return group.x + group.y * kHybridDispatchWidth;
}

public bool hybridBinRecord(StructuredBuffer<uint> bins, uint bin, uint item, out uint record)
{
    record = 0u;
    uint capacity = bins[kHybridBinCapacityWord];
    if (item >= min(bins[bin], capacity)) { return false; }
    record = bins[kHybridBinHeaderWords + bin * capacity + item];
    return true;
}

// Overflow stream stages retain their complete phase masks instead of emitting
// a truncated list. HW scans the original record namespace; stable IDs survive.
public bool hybridStreamHardwareRecord(StructuredBuffer<uint> bins, uint item, out uint record)
{
    if (bins[kHybridBinOverflowWord] == 0u) { return hybridBinRecord(bins, kHybridHardwareBin, item, record); }
    record = item;
    uint maxGroupClusters = bins[kHybridBinMaxGroupClustersWord];
    if (item >= bins[kHybridBinActiveGroupCountWord] * maxGroupClusters) { return false; }
    return (bins[kHybridBinHeaderWords + item / maxGroupClusters] & (1u << (item % maxGroupClusters))) != 0u;
}

public bool hybridStreamHardwareBinRecord(StructuredBuffer<uint> bins, uint bin, uint item, out uint record)
{
    if (bins[kHybridBinOverflowWord] == 0u) { return hybridBinRecord(bins, bin, item, record); }
    if (bin != kHybridHardwareAlphaBin) { record = 0u; return false; }
    record = item;
    uint maxGroupClusters = bins[kHybridBinMaxGroupClustersWord];
    if (item >= bins[kHybridBinActiveGroupCountWord] * maxGroupClusters) { return false; }
    return (bins[kHybridBinHeaderWords + item / maxGroupClusters] & (1u << (item % maxGroupClusters))) != 0u;
}

public static const uint kHybridBinBlockSize = 128u;
public uint hybridCandidateBase(uint capacity) { return kHybridBinHeaderWords + kHybridBinCount * capacity; }
public uint hybridRankBase(uint capacity) { return hybridCandidateBase(capacity) + 2u * capacity; }
public uint hybridBlockBase(uint capacity) { return hybridRankBase(capacity) + capacity; }

// Stream culling aliases four of the five output-list words per capacity
// item with compact classification work (candidate, vertex base, counts,
// triangle base). Header word 0 temporarily counts this work. Stable binning
// consumes original candidate tags and overwrites both regions afterwards.
// During stream culling header 1/2 count metadata SW/forced HW shortcuts;
// those diagnostic counters are also overwritten by stable binning.
public uint hybridStreamClassifyBase(uint item) { return kHybridBinHeaderWords + 4u * item; }

// Per-active-group retry masks for stream early/late culling. At most capacity groups.
public uint hybridRetryBase(uint capacity) { return hybridBlockBase(capacity) + ((capacity + 127u) / 128u) * kHybridBinCount; }

// 8x8 tiled pixelBuffer address for 8-aligned framebuffers (1920x1080, 1280x720, 640x480, 64x64).
// Zero extra buffer allocation; falls back to linear layout for odd test extents (e.g. 97x73).
public uint hybridPixelBufferAddress(uint2 pixel, uint width, uint height)
{
    if (((width | height) & 7u) == 0u) {
        uint tilesX = width >> 3u;
        return (((pixel.y >> 3u) * tilesX + (pixel.x >> 3u)) << 6u) |
            ((pixel.y & 7u) << 3u) | (pixel.x & 7u);
    }
    return pixel.y * width + pixel.x;
}

// Classification writes one unique slot per input. Stable GPU compaction keeps
// equal-depth hardware primitives in the original submission order.
public void hybridClassifyCluster(RWStructuredBuffer<uint> bins, uint bin, uint record, uint candidate)
{
    if (candidate >= bins[kHybridBinCandidateCountWord]) { return; }
    uint offset = hybridCandidateBase(bins[kHybridBinCapacityWord]) + candidate * 2u;
    bins[offset] = record;
    bins[offset + 1u] = bin;
}
} // namespace Metallic.GPUDriven
