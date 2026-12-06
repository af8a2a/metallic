#language slang 2026
module StreamGapAllocator;

namespace Metallic.GPUDriven
{
// Shared segregated free-list topology for GPU stream BLAS and CLAS arena allocators.
// Raw 8-uint ABI mirrored on the host.
public struct StreamGap
{
    public uint offset, size, previous, next;
    public uint binPrevious, binNext, free, unusedNext;
};

public static const uint kStreamGapInvalid = 0xffffffffu;

[ForceInline]
public uint streamGapNewNode(uint* state, StreamGap* gaps, uint nextNodeWord, uint freeNodeWord)
{
    uint id = state[freeNodeWord];
    if (id != kStreamGapInvalid) {
        state[freeNodeWord] = gaps[id].unusedNext;
    } else {
        id = state[nextNodeWord];
        state[nextNodeWord] = id + 1u;
    }
    return id;
}

[ForceInline]
public void streamGapReleaseNode(uint* state, StreamGap* gaps, uint freeNodeWord, uint id)
{
    gaps[id].unusedNext = state[freeNodeWord];
    state[freeNodeWord] = id;
}

[ForceInline]
public void streamGapRemoveFree(uint* state, StreamGap* gaps, uint bin, uint id)
{
    StreamGap gap = gaps[id];
    if (gap.binPrevious != kStreamGapInvalid) {
        gaps[gap.binPrevious].binNext = gap.binNext;
    } else {
        state[bin] = gap.binNext;
    }
    if (gap.binNext != kStreamGapInvalid) {
        gaps[gap.binNext].binPrevious = gap.binPrevious;
    }
    gaps[id].free = 0u;
}

[ForceInline]
public void streamGapInsertFree(uint* state, StreamGap* gaps, uint bin, uint id)
{
    uint head = state[bin];
    gaps[id].binPrevious = kStreamGapInvalid;
    gaps[id].binNext = head;
    gaps[id].free = 1u;
    if (head != kStreamGapInvalid) {
        gaps[head].binPrevious = id;
    }
    state[bin] = id;
}

[ForceInline]
public uint streamGapSplitAfterTake(
    uint* state, StreamGap* gaps, uint nextNodeWord, uint freeNodeWord, uint tailWord,
    uint id, StreamGap gap, uint takeSize)
{
    uint remainder = streamGapNewNode(state, gaps, nextNodeWord, freeNodeWord);
    StreamGap rest = { gap.offset + takeSize, gap.size - takeSize, id, gap.next,
                       kStreamGapInvalid, kStreamGapInvalid, 0u, kStreamGapInvalid };
    gaps[remainder] = rest;
    if (gap.next != kStreamGapInvalid) {
        gaps[gap.next].previous = remainder;
    } else {
        state[tailWord] = remainder;
    }
    gaps[id].next = remainder;
    gaps[id].size = takeSize;
    return remainder;
}

[ForceInline]
public uint streamGapMergeLeft(uint* state, StreamGap* gaps, uint freeNodeWord, uint tailWord, uint id, uint previous)
{
    gaps[previous].size += gaps[id].size;
    gaps[previous].next = gaps[id].next;
    if (gaps[id].next != kStreamGapInvalid) {
        gaps[gaps[id].next].previous = previous;
    } else {
        state[tailWord] = previous;
    }
    streamGapReleaseNode(state, gaps, freeNodeWord, id);
    return previous;
}

[ForceInline]
public void streamGapMergeRight(uint* state, StreamGap* gaps, uint freeNodeWord, uint tailWord, uint id, uint next)
{
    gaps[id].size += gaps[next].size;
    gaps[id].next = gaps[next].next;
    if (gaps[next].next != kStreamGapInvalid) {
        gaps[gaps[next].next].previous = id;
    } else {
        state[tailWord] = id;
    }
    streamGapReleaseNode(state, gaps, freeNodeWord, next);
}

} // namespace Metallic.GPUDriven
