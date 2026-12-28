#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;
import WaveWorkDistribution;

// =============================================================================
// Wave-Distributed Demand Traversal and Demand Statistics
// =============================================================================

// Demand header words [0..18] precede the demand bitset at kStreamDemandStatsWords.
static const uint kDemandClaimCursorWord = 0u;
static const uint kDemandProcessedTasksWord = 1u;
static const uint kDemandVisitedNodesWord = 2u;
static const uint kDemandTestedGroupsWord = 3u;
static const uint kDemandMaxVisitedWord = 4u;
static const uint kDemandMaxTestedWord = 5u;
static const uint kDemandNonEmptyTasksWord = 6u;
static const uint kDemandWaveSlotsWord = 7u;
static const uint kDemandHistogramBaseWord = 8u;
static const uint kDemandTaskCountWord = 16u;
static const uint kDemandCompletedFlagWord = 17u;
static const uint kDemandTotalTestedMirrorWord = 18u;

// Register-only worker counters (uint4 pair avoids local-memory spill of uint[8]).
struct DemandWorkerStats
{
    uint processed, visitedTotal, testedTotal, maxVisited, maxTested, nonempty, slots;
    uint4 histLo;
    uint4 histHi;
};

// Compact per-lane traversal cursor: stores only the fields touched across the
// refill/batch loops to keep live VGPR count low and avoid local-memory spills.
struct DemandTaskCursor
{
    uint instanceIndex, tile, end, visited, tested;
    bool haveTask, exhausted;
    float3 world0, world1, world2, world3;
    float instanceScale;
    uint lodTileOffset, groupOffset, groupCount, demandGroupBits;
};

[ForceInline]
uint demandTaskTestedBin(uint tested)
{
    return tested == 0u ? 0u : tested <= 8u ? 1u : min(7u, uint(firstbithigh(tested - 1u)) - 1u);
}

[ForceInline]
void recordCompletedDemandTask(inout DemandWorkerStats stats, uint visited, uint tested)
{
    stats.visitedTotal += visited;
    stats.testedTotal += tested;
    stats.maxVisited = max(stats.maxVisited, visited);
    stats.maxTested = max(stats.maxTested, tested);
    stats.nonempty += tested != 0u ? 1u : 0u;
    uint bin = demandTaskTestedBin(tested);
    stats.histLo.x += bin == 0u ? 1u : 0u;
    stats.histLo.y += bin == 1u ? 1u : 0u;
    stats.histLo.z += bin == 2u ? 1u : 0u;
    stats.histLo.w += bin == 3u ? 1u : 0u;
    stats.histHi.x += bin == 4u ? 1u : 0u;
    stats.histHi.y += bin == 5u ? 1u : 0u;
    stats.histHi.z += bin == 6u ? 1u : 0u;
    stats.histHi.w += bin == 7u ? 1u : 0u;
}

// O(1) wave-coalesced demand bitset publication + single-lane leaf-path election.
// Relies on waveWorkNext's invariant: lanes belonging to a source leaf are contiguous
// starting at (wLane == 0 || localItem == 0), and their demand bits descend by 1/lane.
[ForceInline]
bool publishWaveDemandAndElectLeaf(
    RWStructuredBuffer<uint> demand,
    bool activeItem,
    bool wanted,
    uint localItem,
    uint source,
    uint demandBit)
{
    uint waveSize = WaveGetLaneCount();
    if (waveSize <= 32u) {
        uint wLane = WaveGetLaneIndex();
        uint wantedBits = WaveActiveBallot(wanted).x;
        if (wantedBits == 0u) { return false; }

        // 1. Coalesce each contiguous (source, 32-bit word) run into one InterlockedOr.
        bool isSegStart = wLane == 0u || (activeItem && localItem == 0u);
        bool isWordRunStart = isSegStart || (activeItem && (demandBit & 31u) == 31u);
        uint runStarts = WaveActiveBallot(isWordRunStart).x;
        if (isWordRunStart && activeItem) {
            uint afterStarts = wLane < 31u ? (runStarts & (~0u << (wLane + 1u))) : 0u;
            uint nextStart = afterStarts != 0u ? firstbitlow(afterStarts) : 32u;
            uint runLen = nextStart - wLane;
            uint lenMask = runLen >= 32u ? 0xffffffffu : ((1u << runLen) - 1u);
            uint runWanted = (wantedBits >> wLane) & lenMask;
            if (runWanted != 0u) {
                uint mergedMask = reversebits(runWanted) >> (31u - (demandBit & 31u));
                InterlockedOr(demand[kStreamDemandStatsWords + (demandBit >> 5u)], mergedMask);
            }
        }

        // 2. Elect the first wanted lane in each contiguous source segment.
        uint segStarts = WaveActiveBallot(isSegStart).x;
        if (!wanted) { return false; }
        uint beforeMask = (1u << wLane) - 1u;
        uint selfAndBefore = beforeMask | (1u << wLane);
        uint mySegStart = firstbithigh(segStarts & selfAndBefore);
        uint earlierInSeg = beforeMask & (~0u << mySegStart);
        return (wantedBits & earlierInSeg) == 0u;
    }

    // Wave64+ fallback (AMD): direct fire-and-forget group bit OR + uniform/converged leaf election.
    if (wanted) {
        InterlockedOr(demand[kStreamDemandStatsWords + (demandBit >> 5u)], 1u << (demandBit & 31u));
    }
    if (!WaveActiveAnyTrue(wanted)) { return false; }
    if (WaveActiveAllTrue(source == WaveReadLaneFirst(source))) {
        return wanted && WavePrefixCountBits(wanted) == 0u;
    }
    bool remaining = wanted;
    bool elected = false;
    while (WaveActiveAnyTrue(remaining)) {
        uint targetSource = WaveActiveMin(remaining ? source : 0xffffffffu);
        bool match = remaining && source == targetSource;
        if (match && WavePrefixCountBits(match) == 0u) { elected = true; }
        if (match) { remaining = false; }
    }
    return elected;
}

// Propagate leaf demand upward to the root; stop at any already-marked ancestor.
[ForceInline]
void publishDemandTilePath(StructuredBuffer<uint> topology, RWStructuredBuffer<uint> demand,
    uint tileBits, uint parentTable, uint ownerLeaf)
{
    for (uint node = ownerLeaf; node != 0xffffffffu; node = topology[parentTable + node]) {
        uint nodeBit = tileBits + node;
        uint mask = 1u << (nodeBit & 31u);
        uint previous;
        InterlockedOr(demand[kStreamDemandStatsWords + (nodeBit >> 5u)], mask, previous);
        if ((previous & mask) != 0u) { break; }
    }
}

// Cold path for non-resident pages: reloads group/instance from L1 only on page miss so
// neither struct stays live in registers across the hot resident path.
void requestDemandedGroupPageCold(
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<uint> requests,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<GPUDrivenStreamAssetInstance> instances,
    GPUDrivenStreamAssetParams params,
    uint groupIndex,
    uint owner,
    uint pageIndex,
    uint pageLastFrame,
    StreamDemandCameraCache cam)
{
    uint table = requests[kStreamRequestPriorityTableOffsetWord];
    if (table != 0u) {
        float benefit = streamGroupScreenBenefit(groups[groupIndex], instances[owner], params,
            cam.eye, cam.direction, cam.projection);
        InterlockedMax(requests[table + pageIndex], asuint(benefit));
    }
    if (pageLastFrame != params.frameIndex) {
        requestStreamPageLoad(pageTable, requests, params, pageIndex);
    }
}

[ForceInline]
void flushDemandWorkerStats(RWStructuredBuffer<uint> demand, DemandWorkerStats stats,
    uint3 workgroup, uint lane)
{
    uint p = WaveActiveSum(stats.processed);
    uint v = WaveActiveSum(stats.visitedTotal);
    uint t = WaveActiveSum(stats.testedTotal);
    uint mv = WaveActiveMax(stats.maxVisited);
    uint mt = WaveActiveMax(stats.maxTested);
    uint n = WaveActiveSum(stats.nonempty);
    if (WaveIsFirstLane()) {
        if (p != 0u) { InterlockedAdd(demand[kDemandProcessedTasksWord], p); }
        if (v != 0u) { InterlockedAdd(demand[kDemandVisitedNodesWord], v); }
        if (t != 0u) {
            InterlockedAdd(demand[kDemandTestedGroupsWord], t);
            InterlockedAdd(demand[kDemandTotalTestedMirrorWord], t);
        }
        if (mv != 0u) { InterlockedMax(demand[kDemandMaxVisitedWord], mv); }
        if (mt != 0u) { InterlockedMax(demand[kDemandMaxTestedWord], mt); }
        if (n != 0u) { InterlockedAdd(demand[kDemandNonEmptyTasksWord], n); }
        if (stats.slots != 0u) { InterlockedAdd(demand[kDemandWaveSlotsWord], stats.slots); }
    }
    if (workgroup.x == 0u && workgroup.y == 0u && lane == 0u) {
        demand[kDemandCompletedFlagWord] = 1u;
    }
    uint h0 = WaveActiveSum(stats.histLo.x);
    uint h1 = WaveActiveSum(stats.histLo.y);
    uint h2 = WaveActiveSum(stats.histLo.z);
    uint h3 = WaveActiveSum(stats.histLo.w);
    uint h4 = WaveActiveSum(stats.histHi.x);
    uint h5 = WaveActiveSum(stats.histHi.y);
    uint h6 = WaveActiveSum(stats.histHi.z);
    uint h7 = WaveActiveSum(stats.histHi.w);
    if (WaveIsFirstLane()) {
        if (h0 != 0u) { InterlockedAdd(demand[kDemandHistogramBaseWord + 0u], h0); }
        if (h1 != 0u) { InterlockedAdd(demand[kDemandHistogramBaseWord + 1u], h1); }
        if (h2 != 0u) { InterlockedAdd(demand[kDemandHistogramBaseWord + 2u], h2); }
        if (h3 != 0u) { InterlockedAdd(demand[kDemandHistogramBaseWord + 3u], h3); }
        if (h4 != 0u) { InterlockedAdd(demand[kDemandHistogramBaseWord + 4u], h4); }
        if (h5 != 0u) { InterlockedAdd(demand[kDemandHistogramBaseWord + 5u], h5); }
        if (h6 != 0u) { InterlockedAdd(demand[kDemandHistogramBaseWord + 6u], h6); }
        if (h7 != 0u) { InterlockedAdd(demand[kDemandHistogramBaseWord + 7u], h7); }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void streamDistributedDemandMain(uint3 workgroup : SV_GroupID, uint lane : SV_GroupIndex,
    uniform GPUDrivenStreamAssetPush push)
{
    GPUDrivenStreamAssetParams params =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetParams>>(push.paramsBuffer))[0];
    if (params.demandBuffer == 0xffffffffu) { return; }

    let demand = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.demandBuffer));
    if (push.activeBuildPhase == kActiveBuildPhaseDemandReset) {
        uint size, stride;
        demand.GetDimensions(size, stride);
        uint index = (workgroup.x + workgroup.y * 65535u) * 64u + lane;
        if (index < size) { demand[index] = 0u; }
        return;
    }

    uint taskCount = demand[kDemandTaskCountWord];
    if (taskCount == 0u) {
        if (workgroup.x == 0u && workgroup.y == 0u && lane == 0u) {
            demand[kDemandCompletedFlagWord] = 1u;
        }
        return;
    }

    let state = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.lodStateBuffer));
    let instances = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetInstance>>(push.instanceBuffer));
    let primitives = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetPrimitive>>(push.primitiveBuffer));
    let groups = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetGroup>>(push.groupBuffer));
    let topology = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(params.lodTopologyBuffer));
    let pageTable = resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer));
    let requests = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.requestBuffer));
    let tasks = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetTraversalWorkItem>>(push.traversalWorkBuffer));

    StreamDemandCameraCache cam = streamBuildDemandCameraCache(params);
    bool rayEnabled = streamRayLodEnabled(params);
    uint waveSize = WaveGetLaneCount();
    uint workerWaves = max((max(params.traversalWorkerCount, waveSize) + waveSize - 1u) / waveSize, 1u);
    uint lastClaimEnd = 0u;
    bool globalEmpty = false;
    bool sawHeavyLeaf = false;

    DemandWorkerStats stats = {};
    DemandTaskCursor cursor = {};
    cursor.instanceIndex = 0xffffffffu;

    for (;;) {
        uint firstGroup = 0u, count = 0u, leaf = 0u;

        // Refill empty lanes across task boundaries while adaptively throttling wave claim
        // size so skewed heavy-tail tasks spread across all worker waves instead of piling
        // into a few waves, and stop refilling once a full wave batch is ready.
        for (uint refill = 0u; refill < 8u && WaveActiveSum(count) < waveSize &&
                WaveActiveAnyTrue(count == 0u && !cursor.exhausted); ++refill) {
            bool wantTask = count == 0u && !cursor.exhausted && cursor.tile == cursor.end;
            bool needTask = false;
            uint firstTask = 0u;
            uint wantRank = 0u;

            if (!globalEmpty && WaveActiveAnyTrue(wantTask)) {
                uint remainingTasks = taskCount > lastClaimEnd ? (taskCount - lastClaimEnd) : 0u;
                uint perWave = remainingTasks / workerWaves;
                uint dynamicCap = min(perWave, max(perWave >> 1u, 4u));
                uint claimCap = sawHeavyLeaf ? 1u : clamp(dynamicCap, 1u, waveSize);
                wantRank = WavePrefixCountBits(wantTask);
                needTask = wantTask && wantRank < claimCap;
                uint claims = WaveActiveCountBits(needTask);
                if (WaveIsFirstLane() && claims != 0u) {
                    InterlockedAdd(demand[kDemandClaimCursorWord], claims, firstTask);
                }
                firstTask = WaveReadLaneFirst(firstTask);
                if (claims != 0u) {
                    lastClaimEnd = firstTask + claims;
                    if (lastClaimEnd >= taskCount) { globalEmpty = true; }
                }
            }

            if (needTask || (globalEmpty && wantTask)) {
                if (cursor.haveTask) {
                    recordCompletedDemandTask(stats, cursor.visited, cursor.tested);
                }
                uint task = needTask ? (firstTask + wantRank) : taskCount;
                cursor.haveTask = task < taskCount;
                cursor.exhausted = !cursor.haveTask;
                cursor.visited = 0u;
                cursor.tested = 0u;
                if (cursor.haveTask) {
                    ++stats.processed;
                    GPUDrivenStreamAssetTraversalWorkItem work = tasks[task];
                    // Reuse compact per-instance fields across adjacent tasks of the same instance.
                    if (work.instanceIndex != cursor.instanceIndex) {
                        cursor.instanceIndex = work.instanceIndex;
                        GPUDrivenStreamAssetInstance inst = instances[work.instanceIndex];
                        cursor.world0 = inst.world0.xyz;
                        cursor.world1 = inst.world1.xyz;
                        cursor.world2 = inst.world2.xyz;
                        cursor.world3 = inst.world3.xyz;
                        cursor.instanceScale = streamInstanceAffineScale(inst.world0, inst.world1, inst.world2);
                        GPUDrivenStreamAssetPrimitive prim = primitives[inst.primitiveIndex];
                        cursor.lodTileOffset = prim.lodTileOffset;
                        cursor.groupOffset = prim.groupOffset;
                        cursor.groupCount = prim.groupCount;
                        cursor.demandGroupBits = topology[params.demandInstanceOffsetsOffset + work.instanceIndex * 4u];
                    }
                    cursor.tile = work.nodeIndex;
                    cursor.end = topology[cursor.lodTileOffset + 1u +
                        cursor.tile * kStreamLodBvhNodeWords + kStreamLodBvhEscapeWord];
                }
            }

            if (count == 0u && !cursor.exhausted) {
                while (cursor.tile < cursor.end) {
                    uint offset = cursor.lodTileOffset + 1u + cursor.tile * kStreamLodBvhNodeWords;
                    ++cursor.visited;
                    if (!streamLodBvhNeedsFineCached(topology, offset,
                            cursor.world0, cursor.world1, cursor.world2, cursor.world3,
                            cursor.instanceScale, cam, params)) {
                        cursor.tile = topology[offset + kStreamLodBvhEscapeWord];
                        continue;
                    }
                    ++cursor.tile;
                    count = topology[offset + kStreamLodBvhGroupCountWord];
                    if (count != 0u) {
                        leaf = cursor.tile - 1u;
                        firstGroup = cursor.groupOffset + topology[offset + kStreamLodBvhGroupOffsetWord] + count - 1u;
                        break;
                    }
                }
                cursor.tested += count;
            }
        }

        if (!WaveActiveAnyTrue(count != 0u) && WaveActiveAllTrue(cursor.exhausted)) { break; }
        if (WaveActiveMax(count) >= waveSize) { sawHeavyLeaf = true; }

        // Flatten productive leaves across the wave with minimal live state.
        WaveWorkDistribution work = waveWorkBegin(count);
        for (uint batch = 0u; batch < work.total; batch += waveSize) {
            uint item = batch + WaveGetLaneIndex();
            uint localItem;
            uint source = waveWorkNext(work, batch, localItem);

            uint groupIndex = WaveReadLaneAt(firstGroup, source) - localItem;
            uint owner = WaveReadLaneAt(cursor.instanceIndex, source);
            uint ownerLeaf = WaveReadLaneAt(leaf, source);
            uint ownerGroupOffset = WaveReadLaneAt(cursor.groupOffset, source);
            uint ownerDemandGroupBits = WaveReadLaneAt(cursor.demandGroupBits, source);
            uint ownerTileOffset = WaveReadLaneAt(cursor.lodTileOffset, source);
            float ownerScale = WaveReadLaneAt(cursor.instanceScale, source);
            uint ownerGroupCount = rayEnabled ? WaveReadLaneAt(cursor.groupCount, source) : 0u;

            bool activeItem = item < work.total;
            bool wanted = false;
            uint demandBit = 0u;
            uint pageIndex = 0u;

            if (activeItem) {
                // Issue group & instance loads together; drop both structs before wave publish.
                GPUDrivenStreamAssetGroup group = groups[groupIndex];
                GPUDrivenStreamAssetInstance ownerInstance = instances[owner];
                uint localGroup = groupIndex - ownerGroupOffset;
                demandBit = ownerDemandGroupBits + localGroup;
                uint ownerStateBase = rayEnabled ? topology[params.lodInstanceOffsetsOffset + owner] : 0u;

                wanted = streamLodGroupDemandCached(group,
                    ownerInstance.world0.xyz, ownerInstance.world1.xyz,
                    ownerInstance.world2.xyz, ownerInstance.world3.xyz,
                    ownerScale, cam, params, state, ownerStateBase, ownerGroupCount, localGroup);
                if (wanted) { pageIndex = group.pageIndex; }
            }

            // 1. O(1) coalesced demand bitset OR + single-lane leaf-path election (zero loops on Wave32).
            bool elected = publishWaveDemandAndElectLeaf(demand, activeItem, wanted, localItem, source, demandBit);

            // 2. Issue pageTable load BEFORE leaf-path atomics and consume it AFTER to overlap latency (MLP).
            GPUDrivenStreamAssetPageTableEntry pageEntry = {};
            if (wanted) { pageEntry = pageTable[pageIndex]; }

            if (elected) {
                uint tileBits = topology[params.demandInstanceOffsetsOffset + owner * 4u + 1u];
                uint parentTable = ownerTileOffset + 1u + topology[ownerTileOffset] * kStreamLodBvhNodeWords;
                publishDemandTilePath(topology, demand, tileBits, parentTable, ownerLeaf);
            }

            // 3. Residency frame stamp (skipping already-stamped pages) or cold load request.
            if (wanted) {
                if (streamPageAvailable(streamPageState(pageEntry))) {
                    if (pageEntry.lastRequestFrame < params.frameIndex) {
                        markStreamPageDemand(pageTable, params, pageIndex);
                    }
                } else {
                    requestDemandedGroupPageCold(pageTable, requests, groups, instances,
                        params, groupIndex, owner, pageIndex, pageEntry.lastRequestFrame, cam);
                }
            }

            if (WaveIsFirstLane()) { stats.slots += waveSize; }
        }
    }

    flushDemandWorkerStats(demand, stats, workgroup, lane);
}
