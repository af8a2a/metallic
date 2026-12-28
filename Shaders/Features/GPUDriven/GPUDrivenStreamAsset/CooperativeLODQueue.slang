#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;

// Opt-in frontier tail diagnostics and persistent work-stealing instance queue.

// Frontier tail buffer header layout (64 header words + 8 words/instance).
static const uint kFTVisibleInstances = 0u;
static const uint kFTReadyInstances = 1u;
static const uint kFTNonEmptyTested = 2u;
static const uint kFTNonEmptyActive = 3u;
static const uint kFTSumVisited = 4u;
static const uint kFTSumEffective = 5u;
static const uint kFTSumTiles = 6u;
static const uint kFTSumTested = 7u;
static const uint kFTSumActive = 8u;
static const uint kFTSumWaveBatches = 9u;
static const uint kFTSumCrossLODBarriers = 10u;
static const uint kFTMaxVisited = 11u;
static const uint kFTMaxEffective = 12u;
static const uint kFTMaxTiles = 13u;
static const uint kFTMaxTested = 14u;
static const uint kFTMaxActive = 15u;
static const uint kFTMaxWaveBatches = 16u;
static const uint kFTSumEmittedGroups = 17u;
static const uint kFTEmittedInstances = 18u;
static const uint kFTMaxEmittedGroups = 19u;
static const uint kFTTestedGroupsHistBase = 20u;
static const uint kFTTestedTilesHistBase = 32u;
static const uint kFTEffectiveNodesHistBase = 44u;
static const uint kFTWaveBatchesHistBase = 56u;

// Persistent frontier queue header layout (16 header words + 2 * capacity entries).
static const uint kFQHeavyCount = 0u;
static const uint kFQLightCount = 1u;
static const uint kFQFrontierCursor = 2u;
static const uint kFQL0TileCount = 3u;
static const uint kFQL0TileCursor = 4u;
static const uint kFQL0TileOverflow = 5u;
static const uint kFQSplitInstanceCount = 6u;
static const uint kFQSplitCompactCursor = 7u;
static const uint kFQMaskCursor = 8u;
static const uint kFQEmitCursor = 9u;
static const uint kFQOverflowFlag = 10u;
static const uint kFQL0TilesEnqueuedStat = 11u;
static const uint kFQL0TilesProcessedStat = 12u;
static const uint kFQL0TilesOverflowStat = 13u;
static const uint kFQWorkersUsedStat = 14u;
static const uint kFQTotalClaimed = 15u;

struct FrontierTraversalStats
{
    uint visited, effectiveNodes, testedTiles, tested, waveBatches, crossLODBarriers;
};

struct CooperativeInstanceQueue
{
    bool persistent, queueOverflow, directPending;
    uint directInstanceIndex, heavyCount, capacity, totalWork, cursorWord;
};

// --- Frontier Tail Diagnostics ---

uint frontierTailGroupsBin(uint value)
{
    return value == 0u ? 0u : value <= 4u ? 1u : min(11u, uint(firstbithigh(value - 1u)));
}

uint frontierTailCountBin(uint value)
{
    return value == 0u ? 0u : value == 1u ? 1u : min(11u, uint(firstbithigh(value - 1u)) + 2u);
}

uint frontierTailBatchBin(uint value)
{
    return value == 0u ? 0u : value <= 2u ? 1u : min(7u, uint(firstbithigh(value - 1u)) + 1u);
}

void recordFrontierTailActiveCompletion(GPUDrivenStreamAssetParams params, uint instanceIndex,
    uint activeCount, bool ready)
{
    let tail = bindBuffer<RWStructuredBuffer<uint>>(params.frontierTailBuffer);
    uint instBase = kStreamFrontierTailHeaderWords + instanceIndex * kStreamFrontierTailInstanceWords;
    tail[instBase + 4u] = activeCount;
    if (ready) { InterlockedAdd(tail[kFTReadyInstances], 1u); }
    if (activeCount != 0u) { InterlockedAdd(tail[kFTNonEmptyActive], 1u); }
    InterlockedAdd(tail[kFTSumActive], activeCount);
    InterlockedMax(tail[kFTMaxActive], activeCount);
}

void recordFrontierTailTraversal(GPUDrivenStreamAssetParams params, uint instanceIndex,
    FrontierTraversalStats stats, uint activeCount, bool ready, bool includeActiveCompletion)
{
    let tail = bindBuffer<RWStructuredBuffer<uint>>(params.frontierTailBuffer);
    uint instBase = kStreamFrontierTailHeaderWords + instanceIndex * kStreamFrontierTailInstanceWords;
    tail[instBase + 0u] = stats.visited;
    tail[instBase + 1u] = stats.effectiveNodes;
    tail[instBase + 2u] = stats.testedTiles;
    tail[instBase + 3u] = stats.tested;
    tail[instBase + 5u] = stats.waveBatches;
    tail[instBase + 6u] = stats.crossLODBarriers;

    InterlockedAdd(tail[kFTVisibleInstances], 1u);
    if (stats.tested != 0u) { InterlockedAdd(tail[kFTNonEmptyTested], 1u); }
    InterlockedAdd(tail[kFTSumVisited], stats.visited);
    InterlockedAdd(tail[kFTSumEffective], stats.effectiveNodes);
    InterlockedAdd(tail[kFTSumTiles], stats.testedTiles);
    InterlockedAdd(tail[kFTSumTested], stats.tested);
    InterlockedAdd(tail[kFTSumWaveBatches], stats.waveBatches);
    InterlockedAdd(tail[kFTSumCrossLODBarriers], stats.crossLODBarriers);
    InterlockedMax(tail[kFTMaxVisited], stats.visited);
    InterlockedMax(tail[kFTMaxEffective], stats.effectiveNodes);
    InterlockedMax(tail[kFTMaxTiles], stats.testedTiles);
    InterlockedMax(tail[kFTMaxTested], stats.tested);
    InterlockedMax(tail[kFTMaxWaveBatches], stats.waveBatches);
    InterlockedAdd(tail[kFTTestedGroupsHistBase + frontierTailGroupsBin(stats.tested)], 1u);
    InterlockedAdd(tail[kFTTestedTilesHistBase + frontierTailCountBin(stats.testedTiles)], 1u);
    InterlockedAdd(tail[kFTEffectiveNodesHistBase + frontierTailCountBin(stats.effectiveNodes)], 1u);
    InterlockedAdd(tail[kFTWaveBatchesHistBase + frontierTailBatchBin(stats.waveBatches)], 1u);

    if (includeActiveCompletion) {
        recordFrontierTailActiveCompletion(params, instanceIndex, activeCount, ready);
    }
}

void recordFrontierTailEmit(GPUDrivenStreamAssetParams params, uint instanceIndex, uint emittedGroups)
{
    if (emittedGroups == 0u) { return; }
    let tail = bindBuffer<RWStructuredBuffer<uint>>(params.frontierTailBuffer);
    uint instBase = kStreamFrontierTailHeaderWords + instanceIndex * kStreamFrontierTailInstanceWords;
    tail[instBase + 7u] = emittedGroups;
    InterlockedAdd(tail[kFTSumEmittedGroups], emittedGroups);
    InterlockedAdd(tail[kFTEmittedInstances], 1u);
    InterlockedMax(tail[kFTMaxEmittedGroups], emittedGroups);
}

// --- Persistent Work-Stealing Instance Queue ---

void enqueuePersistentFrontierInstance(GPUDrivenStreamAssetParams params, uint instanceIndex,
    GPUDrivenStreamAssetPrimitive primitive)
{
    let fqueue = bindBuffer<RWStructuredBuffer<uint>>(params.frontierQueueBuffer);
    uint cap = params.frontierQueueCapacity;
    uint totalSlot;
    InterlockedAdd(fqueue[kFQTotalClaimed], 1u, totalSlot);
    if (totalSlot >= cap) {
        InterlockedOr(fqueue[kFQOverflowFlag], 1u);
        return;
    }
    bool heavy = primitive.lodTileOffset != 0xffffffffu &&
        primitive.groupCount > kStreamFrontierHeavyGroupThreshold;
    uint slot;
    if (heavy) {
        InterlockedAdd(fqueue[kFQHeavyCount], 1u, slot);
        fqueue[kStreamFrontierQueueHeaderWords + slot] = instanceIndex;
    } else {
        InterlockedAdd(fqueue[kFQLightCount], 1u, slot);
        fqueue[kStreamFrontierQueueHeaderWords + cap - 1u - slot] = instanceIndex;
    }
}

uint resolvePersistentFrontierInstance(RWStructuredBuffer<uint> fqueue, uint workIndex,
    uint heavyCount, uint cap, bool queueOverflow)
{
    if (queueOverflow) { return workIndex; }
    if (workIndex < heavyCount) { return fqueue[kStreamFrontierQueueHeaderWords + workIndex]; }
    return fqueue[kStreamFrontierQueueHeaderWords + cap - 1u - (workIndex - heavyCount)];
}

bool initCooperativeInstanceQueue(uint3 workgroup, GPUDrivenStreamAssetPush push,
    GPUDrivenStreamAssetParams params, uint persistentCursorWord, out CooperativeInstanceQueue queue)
{
    queue = {};
    queue.persistent = persistentCursorWord != 0xffffffffu && streamPersistentFrontierQueueEnabled(params);
    if (queue.persistent) {
        let fqueue = bindBuffer<RWStructuredBuffer<uint>>(params.frontierQueueBuffer);
        queue.queueOverflow = fqueue[kFQOverflowFlag] != 0u;
        queue.capacity = params.frontierQueueCapacity;
        queue.heavyCount = fqueue[kFQHeavyCount];
        uint lightCount = fqueue[kFQLightCount];
        queue.totalWork = queue.queueOverflow ? params.sceneInstanceCount : (queue.heavyCount + lightCount);
        queue.cursorWord = persistentCursorWord;
        return queue.totalWork != 0u;
    }
    if (!resolveDirectInstanceIndex(workgroup, push, params, queue.directInstanceIndex)) { return false; }
    queue.directPending = true;
    return true;
}

[ForceInline]
bool nextCooperativeInstance<let kWidth : uint>(inout CooperativeInstanceQueue queue,
    GPUDrivenStreamAssetParams params, uint lane, out uint instanceIndex)
{
    if (!queue.persistent) {
        if (!queue.directPending) { instanceIndex = 0u; return false; }
        queue.directPending = false;
        instanceIndex = queue.directInstanceIndex;
        return true;
    }
    let fqueue = bindBuffer<RWStructuredBuffer<uint>>(params.frontierQueueBuffer);
    uint workIndex = cooperativeClaimAtomic<kWidth>(fqueue, queue.cursorWord, lane);
    if (workIndex >= queue.totalWork) { instanceIndex = 0u; return false; }
    instanceIndex = resolvePersistentFrontierInstance(
        fqueue, workIndex, queue.heavyCount, queue.capacity, queue.queueOverflow);
    return true;
}
