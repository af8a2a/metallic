#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;

// Workgroup-cooperative safe-frontier evaluation and opt-in L0 tile split/compaction.

struct FrontierInstanceContext
{
    uint instanceIndex, groupOffset, lodTileOffset, tiles;
    uint base, sparse, demandGroupBitBase, demandTileBitBase;
    bool mirrorActive, useDemandBuffer, telemetryEnabled, telemetryContinuous, splitL0;
};

struct FrontierTraversalResult
{
    uint count, localRoots, enqueuedL0Tiles, firstL0Tile;
    bool localMissingRoot;
    FrontierTraversalStats stats;
};

[ForceInline]
bool areGroupParentsActive(StructuredBuffer<uint> topology, RWStructuredBuffer<uint> state,
    uint groupOffset, uint base, uint parentOffset, uint parentCount,
    bool mirrorActive, bool readMirrorAtomically)
{
    for (uint parent = 0u; parent < parentCount; ++parent) {
        uint localParent = topology[parentOffset + parent] - groupOffset;
        uint parentActive;
        if (mirrorActive) {
            uint bits;
            if (readMirrorAtomically) {
                // Coarse levels can share a 32-bit word between parent and child bits.
                InterlockedOr(g_CooperativeActiveBits[localParent >> 5u], 0u, bits);
            } else {
                // Level 0 never writes g_CooperativeActiveBits, so plain LDS loads are race-free.
                bits = g_CooperativeActiveBits[localParent >> 5u];
            }
            parentActive = bits & (1u << (localParent & 31u));
        } else {
            parentActive = state[base + localParent * 2u];
        }
        if (parentActive == 0u) { return false; }
    }
    return true;
}

// Production fast path: precomputed demand bits and no transition telemetry.
// Loads only the needed group fields together and overlaps the global pageTable
// load with parent reachability lookups for maximum memory-level parallelism.
[ForceInline]
bool evaluateDemandBufferedGroup(StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<uint> topology, StructuredBuffer<uint> demand,
    RWStructuredBuffer<uint> state, RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    GPUDrivenStreamAssetParams params, uint groupOffset, uint base, uint demandGroupBitBase,
    uint localGroup, uint level, bool mirrorActive, inout uint localRoots, inout bool localMissingRoot)
{
    uint groupIndex = groupOffset + localGroup;
    bool demanded = readDemandBit(demand, demandGroupBitBase + localGroup);
    uint pageIndex = groups[groupIndex].pageIndex;
    uint flags = groups[groupIndex].flags;
    uint parentOffset = groups[groupIndex].parentOffset;
    uint parentCount = groups[groupIndex].parentCount;
    bool terminal = (flags & kStreamGroupFlagTerminal) != 0u;
    if (!demanded && !terminal) { return false; }

    // Issue pageTable load before parent traversal so global latency overlaps
    // with topology/LDS parent checks without an intervening branch stall.
    bool pageInRange = pageIndex < params.scenePageCount;
    GPUDrivenStreamAssetPageTableEntry pageEntry = {};
    if (pageInRange) { pageEntry = pageTable[pageIndex]; }

    bool parentsActive = demanded && areGroupParentsActive(topology, state, groupOffset, base,
        parentOffset, parentCount, mirrorActive, level > 0u);
    bool drawable = streamPageEntryDrawable(pageEntry, pageIndex, pageInRange, params);

    if (terminal) {
        localRoots += 1u;
        if (!drawable) { localMissingRoot = true; }
    }
    bool active = parentsActive && drawable;
    if (active) {
        state[base + localGroup * 2u] = 1u;
        if (mirrorActive && level > 0u) {
            InterlockedOr(g_CooperativeActiveBits[localGroup >> 5u], 1u << (localGroup & 31u));
        }
    }
    return active;
}

// Inline demand and/or transition telemetry path.
bool evaluateInlineDemandGroup(StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<uint> topology, RWStructuredBuffer<uint> state,
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<uint> requests, GPUDrivenStreamAssetParams params,
    GPUDrivenStreamAssetInstance instance, GPUDrivenStreamAssetPrimitive primitive,
    StreamLODCamera cam, FrontierInstanceContext ctx, uint localGroup, uint level,
    inout uint localRoots, inout bool localMissingRoot)
{
    GPUDrivenStreamAssetGroup group = groups[primitive.groupOffset + localGroup];
    bool terminal = (group.flags & kStreamGroupFlagTerminal) != 0u;
    bool parentsActive = areGroupParentsActive(topology, state, primitive.groupOffset, ctx.base,
        group.parentOffset, group.parentCount, ctx.mirrorActive, level > 0u);

    bool demanded;
    if (ctx.useDemandBuffer) {
        let demand = bindBuffer<StructuredBuffer<uint>>(params.demandBuffer);
        demanded = readDemandBit(demand, ctx.demandGroupBitBase + localGroup);
    } else {
        demanded = streamLodGroupDemand(group, instance, cam.eye, cam.direction, cam.projection,
            cam.manualLevel, params, state, ctx.base, primitive.groupCount, localGroup);
        if (demanded) {
            updateInlineGroupPageDemand(pageTable, requests, params, group, instance, cam);
        }
    }

    bool pageInRange = group.pageIndex < params.scenePageCount;
    GPUDrivenStreamAssetPageTableEntry pageEntry = {};
    if (pageInRange) { pageEntry = pageTable[group.pageIndex]; }
    bool drawable = streamPageEntryDrawable(pageEntry, group.pageIndex, pageInRange, params);
    bool active = parentsActive && demanded && drawable;
    observeStreamLodGroup(state, topology, primitive, group, instance, ctx.base, localGroup,
        demanded, drawable, active, ctx.telemetryContinuous, params);

    if (active) {
        state[ctx.base + localGroup * 2u] = 1u;
        if (ctx.mirrorActive && level > 0u) {
            InterlockedOr(g_CooperativeActiveBits[localGroup >> 5u], 1u << (localGroup & 31u));
        }
    }
    if (terminal) {
        localRoots += 1u;
        if (!drawable) { localMissingRoot = true; }
    }
    return active;
}

bool tryEnqueuePersistentL0Tile<let kWidth : uint>(GPUDrivenStreamAssetPush push,
    GPUDrivenStreamAssetParams params, uint instanceIndex, uint currentTile, uint lane)
{
    let fqueue = bindBuffer<RWStructuredBuffer<uint>>(params.frontierQueueBuffer);
    uint tileSlot = cooperativeClaimAtomic<kWidth>(fqueue, kFQL0TileCount, lane);
    if (tileSlot < params.traversalWorkCapacity) {
        if (lane == 0u) {
            let tasks = bindBuffer<RWStructuredBuffer<GPUDrivenStreamAssetTraversalWorkItem>>(push.traversalWorkBuffer);
            GPUDrivenStreamAssetTraversalWorkItem work = { instanceIndex, currentTile, 0u, 0u };
            tasks[tileSlot] = work;
            InterlockedAdd(fqueue[kFQL0TilesEnqueuedStat], 1u);
        }
        return true;
    }
    if (lane == 0u) {
        InterlockedAdd(fqueue[kFQL0TileOverflow], 1u);
        InterlockedAdd(fqueue[kFQL0TilesOverflowStat], 1u);
    }
    return false;
}

// Production fast-path traversal: precomputed demand bits, no telemetry, no live FP/camera state.
FrontierTraversalResult traverseFastDemandFrontier<let kWidth : uint>(
    FrontierInstanceContext ctx, uint lane, GPUDrivenStreamAssetPush push,
    GPUDrivenStreamAssetParams params, StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<uint> topology, RWStructuredBuffer<uint> state,
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable)
{
    let demand = bindBuffer<StructuredBuffer<uint>>(params.demandBuffer);
    FrontierTraversalResult res = {};
    res.firstL0Tile = 0xffffffffu;

    uint previousLevel = 0xffffffffu;
    bool levelDirty = false;
    bool needCrossLODBarrier = false;

    for (uint tile = 0u; tile < ctx.tiles;) {
        uint offset = ctx.lodTileOffset + 1u + tile * kStreamLodBvhNodeWords;
        ++res.stats.visited;
        if (!readDemandBit(demand, ctx.demandTileBitBase + tile)) {
            tile = topology[offset + kLODBVHEscapeWord];
            continue;
        }
        ++res.stats.effectiveNodes;
        uint currentTile = tile;
        ++tile;

        uint tileCount = topology[offset + kLODBVHGroupCountWord];
        if (tileCount == 0u) { continue; }

        ++res.stats.testedTiles;
        uint level = topology[offset + kLODBVHLevelWord];
        if (previousLevel != 0xffffffffu && level != previousLevel) {
            ++res.stats.crossLODBarriers;
            if (levelDirty) { needCrossLODBarrier = true; }
        }
        previousLevel = level;
        res.stats.waveBatches += (tileCount + kWidth - 1u) / kWidth;

        bool appendSparse = true;
        if (ctx.splitL0 && level == 0u) {
            if (tryEnqueuePersistentL0Tile<kWidth>(push, params, ctx.instanceIndex, currentTile, lane)) {
                if (res.firstL0Tile == 0xffffffffu) { res.firstL0Tile = currentTile; }
                ++res.enqueuedL0Tiles;
                res.stats.tested += tileCount;
                continue;
            }
            // Queue exhausted: evaluate remaining L0 tiles inline; skip sparse append
            // if earlier L0 tiles were enqueued (Pass 3 compacts all L0 tiles in order).
            appendSparse = (res.enqueuedL0Tiles == 0u);
        }

        // Publish coarser-level active flags before evaluating any finer LOD level.
        if (needCrossLODBarrier) {
            if (ctx.mirrorActive) { GroupMemoryBarrierWithGroupSync(); }
            else { AllMemoryBarrierWithGroupSync(); }
            needCrossLODBarrier = false;
            levelDirty = false;
        }

        uint tileGroupBase = topology[offset + kLODBVHGroupOffsetWord];
        for (uint first = 0u; first < tileCount; first += kWidth) {
            uint tileLane = first + lane;
            uint localGroup = tileGroupBase + tileCount - 1u - min(tileLane, tileCount - 1u);
            bool active = tileLane < tileCount && evaluateDemandBufferedGroup(
                groups, topology, demand, state, pageTable, params,
                ctx.groupOffset, ctx.base, ctx.demandGroupBitBase, localGroup, level,
                ctx.mirrorActive, res.localRoots, res.localMissingRoot);
            if (appendSparse) {
                uint added;
                uint rank = cooperativeBoolPrefix<kWidth>(active, lane, added);
                if (active) { state[ctx.sparse + kLODSparseItemsOffset + res.count + rank] = localGroup; }
                res.count += added;
                if (added != 0u) { levelDirty = true; }
            }
        }
        res.stats.tested += tileCount;
    }
    return res;
}

// Inline-demand and/or transition-telemetry traversal (no L0 tile splitting).
FrontierTraversalResult traverseInlineDemandFrontier<let kWidth : uint>(
    FrontierInstanceContext ctx, uint lane, GPUDrivenStreamAssetParams params,
    GPUDrivenStreamAssetInstance instance, GPUDrivenStreamAssetPrimitive primitive,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups, StructuredBuffer<uint> topology,
    RWStructuredBuffer<uint> state, RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<uint> requests)
{
    StreamLODCamera lodCamera = {};
    if (!ctx.useDemandBuffer) {
        uint manual = streamGpuLodSelectionEnabled(params) ? 0xffffffffu : params.selectedLodLevel;
        lodCamera = buildStreamLODCamera(params.culling, params.lodPixelError, manual);
    }

    FrontierTraversalResult res = {};
    res.firstL0Tile = 0xffffffffu;
    uint previousLevel = 0xffffffffu;
    bool levelDirty = false;

    for (uint tile = 0u; tile < ctx.tiles;) {
        uint offset = primitive.lodTileOffset + 1u + tile * kStreamLodBvhNodeWords;
        ++res.stats.visited;

        bool visit = ctx.useDemandBuffer
            ? readDemandBit(bindBuffer<StructuredBuffer<uint>>(params.demandBuffer), ctx.demandTileBitBase + tile)
            : streamLodBvhNeedsFine(topology, offset, instance,
                lodCamera.eye, lodCamera.direction, lodCamera.projection, lodCamera.manualLevel, params);
        if (!visit) {
            tile = topology[offset + kLODBVHEscapeWord];
            continue;
        }
        ++res.stats.effectiveNodes;
        ++tile;

        uint tileCount = topology[offset + kLODBVHGroupCountWord];
        if (tileCount == 0u) { continue; }

        ++res.stats.testedTiles;
        uint level = topology[offset + kLODBVHLevelWord];
        if (previousLevel != 0xffffffffu && level != previousLevel) {
            ++res.stats.crossLODBarriers;
            if (ctx.telemetryEnabled) {
                AllMemoryBarrierWithGroupSync();
                levelDirty = false;
            } else if (levelDirty) {
                if (ctx.mirrorActive) { GroupMemoryBarrierWithGroupSync(); }
                else { AllMemoryBarrierWithGroupSync(); }
                levelDirty = false;
            }
        }
        previousLevel = level;
        res.stats.waveBatches += (tileCount + kWidth - 1u) / kWidth;

        uint tileGroupBase = topology[offset + kLODBVHGroupOffsetWord];
        for (uint first = 0u; first < tileCount; first += kWidth) {
            uint tileLane = first + lane;
            uint localGroup = tileGroupBase + tileCount - 1u - min(tileLane, tileCount - 1u);
            bool active = tileLane < tileCount && evaluateInlineDemandGroup(
                groups, topology, state, pageTable, requests, params, instance, primitive,
                lodCamera, ctx, localGroup, level, res.localRoots, res.localMissingRoot);
            uint added;
            uint rank = cooperativeBoolPrefix<kWidth>(active, lane, added);
            if (active) { state[ctx.sparse + kLODSparseItemsOffset + res.count + rank] = localGroup; }
            res.count += added;
            if (added != 0u) { levelDirty = true; }
        }
        res.stats.tested += tileCount;
    }
    return res;
}

void runCooperativeFrontierInstance<let kWidth : uint>(uint instanceIndex, uint lane,
    GPUDrivenStreamAssetPush push, GPUDrivenStreamAssetParams params,
    bool allowL0TileSplit, bool persistentMode, bool frustumCullActive, float displacementBound)
{
    let instances = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetInstance>>(push.instanceBuffer);
    let primitives = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetPrimitive>>(push.primitiveBuffer);
    let groups = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetGroup>>(push.groupBuffer);
    let topology = bindBuffer<StructuredBuffer<uint>>(params.lodTopologyBuffer);
    let state = bindBuffer<RWStructuredBuffer<uint>>(params.lodStateBuffer);
    let pageTable = bindBuffer<RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer);

    uint header = instanceIndex * 4u;
    uint primitiveIndex = instances[instanceIndex].primitiveIndex;
    uint visibleWord = instances[instanceIndex].visible;
    uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
    if (primitiveIndex >= params.scenePrimitiveCount) {
        if (lane < 4u) { state[header + lane] = 0u; }
        return;
    }

    uint lodTileOffset = primitives[primitiveIndex].lodTileOffset;
    uint groupCount = primitives[primitiveIndex].groupCount;
    uint groupOffset = primitives[primitiveIndex].groupOffset;
    if (lodTileOffset == 0xffffffffu) {
        if (lane == 0u) {
            buildStreamLodFrontier(instanceIndex, instances, primitives, groups, topology, state,
                pageTable, bindBuffer<RWStructuredBuffer<uint>>(push.requestBuffer), params, push);
        }
        return;
    }
    if (base == 0xffffffffu) {
        if (lane < 4u) { state[header + lane] = 0u; }
        return;
    }

    bool splitFrontier = streamSplitFrontierEnabled(params);
    bool telemetryEnabled = streamLodTransitionTelemetryEnabled(params);
    bool visible = visibleWord != 0u;
    uint sparse = base + groupCount * 2u;

    if (!splitFrontier) {
        clearInstanceSparseState<kWidth>(state, base, header, groupCount, visible, lane, params);
    }
    if (visible && frustumCullActive) {
        float4 bounds = instances[instanceIndex].boundsCenterRadius;
        if (!streamSphereInsideFrustum(bounds.xyz,
                max(bounds.w, 0.000001) + displacementBound, currentStreamCamera(params))) {
            visible = false;
        }
    }

    bool telemetryContinuous = false;
    if (telemetryEnabled) {
        uint continuous = 0u;
        if (lane == 0u) {
            continuous = beginStreamLodTelemetry(state, base, groupCount, visible, params) ? 1u : 0u;
        }
        telemetryContinuous = cooperativeBroadcast<kWidth>(continuous, lane) != 0u;
    }

    // Invisible instances exit before touching LDS or device barriers.
    if (!visible) { return; }

    bool useDemandBuffer = params.demandBuffer != 0xffffffffu;
    bool fastDemandPath = useDemandBuffer && !telemetryEnabled;
    bool mirrorActive = groupCount <= kCooperativeActiveBitCapacity;
    if (mirrorActive) {
        uint words = (groupCount + 31u) / 32u;
        for (uint word = lane; word < words; word += kWidth) { g_CooperativeActiveBits[word] = 0u; }
    }

    // Overlap read-only topology metadata loads with the LDS zero barrier.
    FrontierInstanceContext ctx = {};
    ctx.instanceIndex = instanceIndex;
    ctx.groupOffset = groupOffset;
    ctx.lodTileOffset = lodTileOffset;
    ctx.tiles = topology[lodTileOffset];
    ctx.base = base;
    ctx.sparse = sparse;
    ctx.mirrorActive = mirrorActive;
    ctx.useDemandBuffer = useDemandBuffer;
    ctx.telemetryEnabled = telemetryEnabled;
    ctx.telemetryContinuous = telemetryContinuous;
    ctx.splitL0 = allowL0TileSplit && splitFrontier &&
        groupCount > kStreamFrontierHeavyGroupThreshold && params.traversalWorkCapacity != 0u;
    if (useDemandBuffer) {
        uint demandMeta = params.demandInstanceOffsetsOffset + instanceIndex * 4u;
        ctx.demandGroupBitBase = topology[demandMeta];
        ctx.demandTileBitBase = topology[demandMeta + 1u];
    }

    if (!splitFrontier) { AllMemoryBarrierWithGroupSync(); }
    else if (mirrorActive) { GroupMemoryBarrierWithGroupSync(); }

    FrontierTraversalResult res;
    if (fastDemandPath) {
        res = traverseFastDemandFrontier<kWidth>(ctx, lane, push, params, groups, topology, state, pageTable);
    } else {
        GPUDrivenStreamAssetInstance instance = instances[instanceIndex];
        instance.visible = 1u;
        GPUDrivenStreamAssetPrimitive primitive = primitives[primitiveIndex];
        res = traverseInlineDemandFrontier<kWidth>(ctx, lane, params, instance, primitive, groups,
            topology, state, pageTable, bindBuffer<RWStructuredBuffer<uint>>(push.requestBuffer));
    }

    uint totalRoots;
    bool anyMissingRoot;
    cooperativeReduceRoots<kWidth>(res.localRoots, res.localMissingRoot, lane, totalRoots, anyMissingRoot);

    bool splitHandOff = res.enqueuedL0Tiles != 0u;
    bool ready = !anyMissingRoot;
    if (!splitHandOff && !splitFrontier) {
        AllMemoryBarrierWithGroupSync();
        computeCooperativeMasks<kWidth>(groups, topology, state, groupOffset,
            header, base, sparse, res.count, ready, lane);
    }

    if (lane == 0u) {
        state[sparse + kLODSparseActiveCountWord] = res.count;
        state[sparse + kLODSparseVisitedNodesWord] = res.stats.visited;
        state[sparse + kLODSparseTestedGroupsWord] = res.stats.tested;
        if (splitHandOff) {
            state[header + kLODStateOutputOrFirstL0Word] = res.firstL0Tile;
            state[header + kLODStateRootCountWord] = totalRoots;
            state[header + kLODStateReadyFlagsWord] = anyMissingRoot ? 1u : 0u;
            let fqueue = bindBuffer<RWStructuredBuffer<uint>>(params.frontierQueueBuffer);
            uint splitSlot;
            InterlockedAdd(fqueue[kFQSplitInstanceCount], 1u, splitSlot);
            if (splitSlot < params.frontierQueueCapacity) {
                fqueue[kStreamFrontierQueueHeaderWords + params.frontierQueueCapacity + splitSlot] = instanceIndex;
            }
        } else {
            state[header + kLODStateRootCountWord] = ready ? totalRoots : 0u;
            state[header + kLODStateReadyFlagsWord] = ready ? kLODStateReadyBit : 0u;
            if (!useDemandBuffer && params.demandStatsBuffer != 0xffffffffu) {
                let statsBuf = bindBuffer<RWStructuredBuffer<uint>>(params.demandStatsBuffer);
                InterlockedAdd(statsBuf[kDemandStatsTestedGroupsWord], res.stats.tested);
            }
        }
        if (streamFrontierTailDiagnosticsEnabled(params)) {
            recordFrontierTailTraversal(params, instanceIndex, res.stats,
                splitHandOff ? 0u : res.count, splitHandOff ? false : ready, !splitHandOff);
        }
    }

    // Prevent LDS WAR hazard between consecutive persistent instances on Wave32.
    if (kWidth == 32u && persistentMode && mirrorActive) { GroupMemoryBarrierWithGroupSync(); }
}

// --- Persistent Pass 2 (L0 Tile Workers) & Pass 3 (Deterministic Sparse Compaction) ---

void runPersistentFrontierTiles<let kWidth : uint>(uint lane,
    GPUDrivenStreamAssetPush push, GPUDrivenStreamAssetParams params)
{
    if (!streamPersistentFrontierQueueEnabled(params) || params.demandBuffer == 0xffffffffu) { return; }
    let fqueue = bindBuffer<RWStructuredBuffer<uint>>(params.frontierQueueBuffer);
    uint totalTiles = min(fqueue[kFQL0TileCount], params.traversalWorkCapacity);
    if (totalTiles == 0u) { return; }

    let tasks = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetTraversalWorkItem>>(push.traversalWorkBuffer);
    let instances = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetInstance>>(push.instanceBuffer);
    let primitives = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetPrimitive>>(push.primitiveBuffer);
    let groups = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetGroup>>(push.groupBuffer);
    let topology = bindBuffer<StructuredBuffer<uint>>(params.lodTopologyBuffer);
    let demand = bindBuffer<StructuredBuffer<uint>>(params.demandBuffer);
    let state = bindBuffer<RWStructuredBuffer<uint>>(params.lodStateBuffer);
    let pageTable = bindBuffer<RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer);

    for (;;) {
        uint tileWorkIndex = cooperativeClaimAtomic<kWidth>(fqueue, kFQL0TileCursor, lane);
        if (tileWorkIndex >= totalTiles) { break; }

        GPUDrivenStreamAssetTraversalWorkItem item = tasks[tileWorkIndex];
        uint instanceIndex = item.instanceIndex;
        uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
        if (base == 0xffffffffu) { continue; }

        uint primitiveIndex = instances[instanceIndex].primitiveIndex;
        uint lodTileOffset = primitives[primitiveIndex].lodTileOffset;
        uint groupOffset = primitives[primitiveIndex].groupOffset;
        uint demandGroupBitBase = topology[params.demandInstanceOffsetsOffset + instanceIndex * 4u];

        uint offset = lodTileOffset + 1u + item.nodeIndex * kStreamLodBvhNodeWords;
        uint tileGroupBase = topology[offset + kLODBVHGroupOffsetWord];
        uint tileCount = topology[offset + kLODBVHGroupCountWord];

        uint localRoots = 0u;
        bool localMissing = false;
        for (uint first = 0u; first < tileCount; first += kWidth) {
            uint tileLane = first + lane;
            if (tileLane < tileCount) {
                uint localGroup = tileGroupBase + tileCount - 1u - tileLane;
                evaluateDemandBufferedGroup(groups, topology, demand, state, pageTable, params,
                    groupOffset, base, demandGroupBitBase, localGroup, 0u, false, localRoots, localMissing);
            }
        }

        uint tileRoots;
        bool tileMissing;
        cooperativeReduceRoots<kWidth>(localRoots, localMissing, lane, tileRoots, tileMissing);
        if (lane == 0u) {
            uint header = instanceIndex * 4u;
            if (tileRoots != 0u) { InterlockedAdd(state[header + kLODStateRootCountWord], tileRoots); }
            if (tileMissing) { InterlockedOr(state[header + kLODStateReadyFlagsWord], 1u); }
            InterlockedAdd(fqueue[kFQL0TilesProcessedStat], 1u);
        }
    }
}

void runPersistentFrontierCompact<let kWidth : uint>(uint lane,
    GPUDrivenStreamAssetPush push, GPUDrivenStreamAssetParams params)
{
    if (!streamPersistentFrontierQueueEnabled(params) || params.demandBuffer == 0xffffffffu) { return; }
    let fqueue = bindBuffer<RWStructuredBuffer<uint>>(params.frontierQueueBuffer);
    uint splitCount = min(fqueue[kFQSplitInstanceCount], params.frontierQueueCapacity);
    if (splitCount == 0u) { return; }

    let instances = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetInstance>>(push.instanceBuffer);
    let primitives = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetPrimitive>>(push.primitiveBuffer);
    let topology = bindBuffer<StructuredBuffer<uint>>(params.lodTopologyBuffer);
    let demand = bindBuffer<StructuredBuffer<uint>>(params.demandBuffer);
    let state = bindBuffer<RWStructuredBuffer<uint>>(params.lodStateBuffer);

    for (;;) {
        uint splitIndex = cooperativeClaimAtomic<kWidth>(fqueue, kFQSplitCompactCursor, lane);
        if (splitIndex >= splitCount) { break; }

        uint instanceIndex = fqueue[kStreamFrontierQueueHeaderWords + params.frontierQueueCapacity + splitIndex];
        uint header = instanceIndex * 4u;
        uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
        if (base == 0xffffffffu) {
            if (lane < 4u) { state[header + lane] = 0u; }
            continue;
        }

        uint primitiveIndex = instances[instanceIndex].primitiveIndex;
        uint groupCount = primitives[primitiveIndex].groupCount;
        uint lodTileOffset = primitives[primitiveIndex].lodTileOffset;
        uint sparse = base + groupCount * 2u;

        // Broadcast header words on Wave32 so lane 0's trailing updates cannot WAR-race.
        uint count = kWidth == 32u
            ? WaveReadLaneFirst(state[sparse + kLODSparseActiveCountWord])
            : state[sparse + kLODSparseActiveCountWord];
        uint firstL0Tile = kWidth == 32u
            ? WaveReadLaneFirst(state[header + kLODStateOutputOrFirstL0Word])
            : state[header + kLODStateOutputOrFirstL0Word];
        uint demandTileBitBase = topology[params.demandInstanceOffsetsOffset + instanceIndex * 4u + 1u];
        uint tiles = topology[lodTileOffset];

        for (uint tile = firstL0Tile; tile < tiles;) {
            uint offset = lodTileOffset + 1u + tile * kStreamLodBvhNodeWords;
            if (!readDemandBit(demand, demandTileBitBase + tile)) {
                tile = topology[offset + kLODBVHEscapeWord];
                continue;
            }
            ++tile;
            uint tileCount = topology[offset + kLODBVHGroupCountWord];
            if (tileCount == 0u || topology[offset + kLODBVHLevelWord] != 0u) { continue; }

            uint tileGroupBase = topology[offset + kLODBVHGroupOffsetWord];
            for (uint first = 0u; first < tileCount; first += kWidth) {
                uint tileLane = first + lane;
                uint localGroup = tileGroupBase + tileCount - 1u - min(tileLane, tileCount - 1u);
                bool active = tileLane < tileCount && state[base + localGroup * 2u] != 0u;
                uint added;
                uint rank = cooperativeBoolPrefix<kWidth>(active, lane, added);
                if (active) { state[sparse + kLODSparseItemsOffset + count + rank] = localGroup; }
                count += added;
            }
        }

        if (kWidth == 64u) { GroupMemoryBarrierWithGroupSync(); }
        if (lane == 0u) {
            uint roots = state[header + kLODStateRootCountWord];
            bool ready = state[header + kLODStateReadyFlagsWord] == 0u;
            state[sparse + kLODSparseActiveCountWord] = count;
            state[header + kLODStateOutputOrFirstL0Word] = 0u;
            state[header + kLODStateRootCountWord] = ready ? roots : 0u;
            state[header + kLODStateReadyFlagsWord] = ready ? kLODStateReadyBit : 0u;
            if (streamFrontierTailDiagnosticsEnabled(params)) {
                recordFrontierTailActiveCompletion(params, instanceIndex, count, ready);
            }
        }
    }
}
