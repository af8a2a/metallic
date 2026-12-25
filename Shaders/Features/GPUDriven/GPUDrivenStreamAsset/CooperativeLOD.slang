#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;

// Workgroup-cooperative LOD frontier, masking and prefetch.
public groupshared uint g_CooperativeWaveCounts[64];
public groupshared uint g_CooperativeRoots;
public groupshared uint g_CooperativeTelemetryContinuous;
public groupshared uint g_CooperativeMissingRoots;
public groupshared uint g_CooperativeWorkItem;
public groupshared uint g_CooperativeTileSlot;
public static const uint kCooperativeActiveWordCount = 128u;
public groupshared uint g_CooperativeActiveBits[kCooperativeActiveWordCount];

uint frontierTailGroupsBin(uint value)
{
    if (value == 0u) { return 0u; }
    if (value <= 4u) { return 1u; }
    return min(11u, uint(firstbithigh(value - 1u)));
}

uint frontierTailCountBin(uint value)
{
    if (value == 0u) { return 0u; }
    if (value == 1u) { return 1u; }
    return min(11u, uint(firstbithigh(value - 1u)) + 2u);
}

uint frontierTailBatchBin(uint value)
{
    if (value == 0u) { return 0u; }
    if (value <= 2u) { return 1u; }
    return min(7u, uint(firstbithigh(value - 1u)) + 1u);
}

void recordFrontierTailTraversal(GPUDrivenStreamAssetParams params, uint instanceIndex,
    uint visited, uint effectiveNodes, uint testedTiles, uint tested, uint activeCount,
    uint waveBatches, uint crossLodBarriers, bool ready, bool includeActiveCompletion)
{
    RWStructuredBuffer<uint> tail =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.frontierTailBuffer));
    uint instBase = kStreamFrontierTailHeaderWords + instanceIndex * kStreamFrontierTailInstanceWords;
    tail[instBase + 0u] = visited;
    tail[instBase + 1u] = effectiveNodes;
    tail[instBase + 2u] = testedTiles;
    tail[instBase + 3u] = tested;
    tail[instBase + 5u] = waveBatches;
    tail[instBase + 6u] = crossLodBarriers;
    InterlockedAdd(tail[0], 1u);
    if (tested != 0u) { InterlockedAdd(tail[2], 1u); }
    InterlockedAdd(tail[4], visited);
    InterlockedAdd(tail[5], effectiveNodes);
    InterlockedAdd(tail[6], testedTiles);
    InterlockedAdd(tail[7], tested);
    InterlockedAdd(tail[9], waveBatches);
    InterlockedAdd(tail[10], crossLodBarriers);
    InterlockedMax(tail[11], visited);
    InterlockedMax(tail[12], effectiveNodes);
    InterlockedMax(tail[13], testedTiles);
    InterlockedMax(tail[14], tested);
    InterlockedMax(tail[16], waveBatches);
    InterlockedAdd(tail[20u + frontierTailGroupsBin(tested)], 1u);
    InterlockedAdd(tail[32u + frontierTailCountBin(testedTiles)], 1u);
    InterlockedAdd(tail[44u + frontierTailCountBin(effectiveNodes)], 1u);
    InterlockedAdd(tail[56u + frontierTailBatchBin(waveBatches)], 1u);
    if (includeActiveCompletion) {
        tail[instBase + 4u] = activeCount;
        if (ready) { InterlockedAdd(tail[1], 1u); }
        if (activeCount != 0u) { InterlockedAdd(tail[3], 1u); }
        InterlockedAdd(tail[8], activeCount);
        InterlockedMax(tail[15], activeCount);
    }
}

void recordFrontierTailActiveCompletion(GPUDrivenStreamAssetParams params, uint instanceIndex,
    uint activeCount, bool ready)
{
    RWStructuredBuffer<uint> tail =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.frontierTailBuffer));
    uint instBase = kStreamFrontierTailHeaderWords + instanceIndex * kStreamFrontierTailInstanceWords;
    tail[instBase + 4u] = activeCount;
    if (ready) { InterlockedAdd(tail[1], 1u); }
    if (activeCount != 0u) { InterlockedAdd(tail[3], 1u); }
    InterlockedAdd(tail[8], activeCount);
    InterlockedMax(tail[15], activeCount);
}

void recordFrontierTailEmit(GPUDrivenStreamAssetParams params, uint instanceIndex, uint emittedGroups)
{
    if (emittedGroups == 0u) { return; }
    RWStructuredBuffer<uint> tail =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.frontierTailBuffer));
    uint instBase = kStreamFrontierTailHeaderWords + instanceIndex * kStreamFrontierTailInstanceWords;
    tail[instBase + 7u] = emittedGroups;
    InterlockedAdd(tail[17], emittedGroups);
    InterlockedAdd(tail[18], 1u);
    InterlockedMax(tail[19], emittedGroups);
}

void enqueuePersistentFrontierInstance(GPUDrivenStreamAssetParams params, uint instanceIndex,
    GPUDrivenStreamAssetPrimitive primitive)
{
    RWStructuredBuffer<uint> fqueue =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.frontierQueueBuffer));
    uint cap = params.frontierQueueCapacity;
    uint totalSlot;
    InterlockedAdd(fqueue[15], 1u, totalSlot);
    if (totalSlot < cap) {
        if (primitive.lodTileOffset != 0xffffffffu && primitive.groupCount > kStreamFrontierHeavyGroupThreshold) {
            uint slot;
            InterlockedAdd(fqueue[0], 1u, slot);
            fqueue[kStreamFrontierQueueHeaderWords + slot] = instanceIndex;
        } else {
            uint slot;
            InterlockedAdd(fqueue[1], 1u, slot);
            fqueue[kStreamFrontierQueueHeaderWords + cap - 1u - slot] = instanceIndex;
        }
    } else {
        InterlockedOr(fqueue[10], 1u);
    }
}

uint resolvePersistentFrontierInstance(RWStructuredBuffer<uint> fqueue, uint workIndex,
    uint heavyCount, uint cap, bool queueOverflow)
{
    if (queueOverflow) { return workIndex; }
    if (workIndex < heavyCount) { return fqueue[kStreamFrontierQueueHeaderWords + workIndex]; }
    return fqueue[kStreamFrontierQueueHeaderWords + cap - 1u - (workIndex - heavyCount)];
}

// Stable workgroup scan, with no fixed subgroup size assumption.
uint streamCooperativePrefix(uint value, uint lane, out uint total)
{
    uint wave = lane / WaveGetLaneCount();
    uint waves = (64u + WaveGetLaneCount() - 1u) / WaveGetLaneCount();
    uint prefix = WavePrefixSum(value);
    uint sum = WaveActiveSum(value);
    if (WaveIsFirstLane()) { g_CooperativeWaveCounts[wave] = sum; }
    GroupMemoryBarrierWithGroupSync();
    total = 0u;
    for (uint i = 0u; i < waves; ++i) {
        uint count = g_CooperativeWaveCounts[i];
        if (i < wave) { prefix += count; }
        total += count;
    }
    GroupMemoryBarrierWithGroupSync();
    return prefix;
}

void streamCooperativeMasks(StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<uint> topology, RWStructuredBuffer<uint> state,
    GPUDrivenStreamAssetPrimitive primitive, uint header, uint base, uint sparse,
    uint count, bool ready, uint lane, uint cooperativeWidth)
{
    uint selected = 0u;
    if (ready) {
        for (uint index = lane; index < count; index += cooperativeWidth) {
            uint localGroup = state[sparse + 4u + index];
            GPUDrivenStreamAssetGroup group = groups[primitive.groupOffset + localGroup];
            uint mask = 0u;
            for (uint cluster = 0u; cluster < group.clusterCount; ++cluster) {
                uint refined = topology[group.clusterRefinedOffset + cluster];
                if (refined == kInvalidClusterIndex || state[base + (refined - primitive.groupOffset) * 2u] == 0u) { mask |= 1u << cluster; }
            }
            state[base + localGroup * 2u + 1u] = mask;
            selected += mask != 0u ? 1u : 0u;
        }
    }
    uint totalSelected;
    if (cooperativeWidth == 32u) {
        totalSelected = WaveActiveSum(selected);
    } else {
        streamCooperativePrefix(selected, lane, totalSelected);
    }
    if (lane == 0u) { state[header] = totalSelected; }
}

[ForceInline]
void streamCooperativeMaskInstance(uint instanceIndex, uint lane, uint cooperativeWidth,
    GPUDrivenStreamAssetParams params,
    StructuredBuffer<GPUDrivenStreamAssetInstance> instances,
    StructuredBuffer<GPUDrivenStreamAssetPrimitive> primitives,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<uint> topology,
    RWStructuredBuffer<uint> state)
{
    GPUDrivenStreamAssetInstance instance = instances[instanceIndex];
    uint header = instanceIndex * 4u;
    if (instance.primitiveIndex >= params.scenePrimitiveCount) {
        if (lane < 4u) { state[header + lane] = 0u; }
        return;
    }
    GPUDrivenStreamAssetPrimitive primitive = primitives[instance.primitiveIndex];
    if (primitive.lodTileOffset == 0xffffffffu) { return; }
    uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
    if (base == 0xffffffffu) { return; }
    uint sparse = base + primitive.groupCount * 2u;
    uint count = state[sparse];
    bool ready = state[header + 3u] != 0u;
    bool terminalOnly = ready && count == state[header + 2u];
    bool diagnostic = streamTerminalMaskDiagnosticsEnabled(params) && params.demandStatsBuffer != 0xffffffffu;
    if (diagnostic && lane == 0u) {
        RWStructuredBuffer<uint> stats = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.demandStatsBuffer));
        if (ready) { InterlockedAdd(stats[29], 1u); }
        if (terminalOnly) { InterlockedAdd(stats[30], 1u); }
    }
    if (terminalOnly) {
        // Split Frontier has published every active group and all ready
        // terminals. Equal counts prove that no refined group is active.
        // This does not imply absent fine demand: residency may block it.
        uint clusters = 0u;
        for (uint index = lane; index < count; index += cooperativeWidth) {
            uint localGroup = state[sparse + 4u + index];
            uint clusterCount = groups[primitive.groupOffset + localGroup].clusterCount;
            state[base + localGroup * 2u + 1u] = clusterCount == 32u ? 0xffffffffu : (1u << clusterCount) - 1u;
            if (diagnostic) { clusters += clusterCount; }
        }
        if (diagnostic) {
            uint total = WaveActiveSum(clusters);
            if (WaveIsFirstLane() && total != 0u) {
                RWStructuredBuffer<uint> stats = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.demandStatsBuffer));
                InterlockedAdd(stats[31], total);
            }
        }
        if (lane == 0u) { state[header] = count; }
        return;
    }
    streamCooperativeMasks(groups, topology, state, primitive, header, base, sparse,
        count, ready, lane, cooperativeWidth);
}

[ForceInline]
void streamCooperativeEmitInstance(uint instanceIndex, uint lane, uint cooperativeWidth,
    GPUDrivenStreamAssetParams params,
    StructuredBuffer<GPUDrivenStreamAssetInstance> instances,
    StructuredBuffer<GPUDrivenStreamAssetPrimitive> primitives,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<uint> topology,
    RWStructuredBuffer<uint> state,
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader> activeHeader)
{
    GPUDrivenStreamAssetInstance instance = instances[instanceIndex];
    uint header = instanceIndex * 4u;
    if (instance.primitiveIndex >= params.scenePrimitiveCount) {
        if (lane < 4u) { state[header + lane] = 0u; }
        return;
    }
    GPUDrivenStreamAssetPrimitive primitive = primitives[instance.primitiveIndex];
    if (primitive.lodTileOffset == 0xffffffffu) {
        if (lane == 0u) {
            emitStreamLodFrontier(instanceIndex, instances, primitives, groups, topology, state, pageTable, activeGroups, activeHeader, params);
        }
        return;
    }
    if (state[header + 3u] == 0u || activeHeader[0].padding1 != 0u) { return; }
    uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
    if (base == 0xffffffffu) { return; }
    uint sparse = base + primitive.groupCount * 2u;
    uint count = state[sparse];
    uint outputStart = state[header + 1u];
    uint output = outputStart;
    bool fallback = (state[header + 3u] & 2u) != 0u;
    for (uint first = 0u; first < count; first += cooperativeWidth) {
        uint index = first + lane;
        GPUDrivenStreamAssetGroup source;
        uint mask = 0u;
        if (index < count) {
            uint localGroup = state[sparse + 4u + count - 1u - index];
            source = groups[primitive.groupOffset + localGroup];
            mask = state[base + localGroup * 2u + 1u];
            if (fallback) { mask = (source.flags & 1u) == 0u ? 0u :
                (source.clusterCount == 32u ? 0xffffffffu : (1u << source.clusterCount) - 1u); }
        }
        uint emitted;
        uint offset;
        if (cooperativeWidth == 32u) {
            uint activeFlag = mask != 0u ? 1u : 0u;
            offset = WavePrefixSum(activeFlag);
            emitted = WaveActiveSum(activeFlag);
        } else {
            offset = streamCooperativePrefix(mask != 0u ? 1u : 0u, lane, emitted);
        }
        if (mask != 0u) {
            uint localGroup = state[sparse + 4u + count - 1u - index];
            selectStreamLodTelemetry(state, base, primitive.groupCount, localGroup, mask,
                (source.flags & kStreamGroupFlagTerminal) != 0u, fallback, params);
            GPUDrivenStreamAssetActiveGroup group;
            group.pageDeviceOffsetBytes = streamPageDeviceOffset(pageTable[source.pageIndex]);
            group.pageIndex = source.pageIndex;
            group.clusterCount = source.clusterCount;
            group.primitiveIndex = source.primitiveIndex;
            group.lodLevel = source.lodLevel;
            group.materialIndex = instance.materialIndex;
            group.clusterSelectionMask = mask;
            group.flags = kActiveGroupResident;
            group.instanceIndex = instanceIndex;
            group.gpuSceneInstanceIndex = instance.gpuSceneInstanceIndex;
            group.padding1 = 0u; group.padding2 = 0u;
            group.world0 = instance.world0; group.world1 = instance.world1;
            group.world2 = instance.world2; group.world3 = instance.world3;
            activeGroups[output + offset] = group;
        }
        output += emitted;
    }
    if (lane == 0u && streamFrontierTailDiagnosticsEnabled(params)) {
        recordFrontierTailEmit(params, instanceIndex, output - outputStart);
    }
}

[ForceInline]
void streamCooperativeFrontierInstance(uint instanceIndex, uint lane, uint cooperativeWidth,
    GPUDrivenStreamAssetPush push, GPUDrivenStreamAssetParams params,
    StructuredBuffer<GPUDrivenStreamAssetInstance> instances,
    StructuredBuffer<GPUDrivenStreamAssetPrimitive> primitives,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<uint> topology,
    RWStructuredBuffer<uint> state,
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<uint> requests,
    bool allowL0TileSplit)
{
    GPUDrivenStreamAssetInstance instance = instances[instanceIndex];
    uint header = instanceIndex * 4u;
    if (instance.primitiveIndex >= params.scenePrimitiveCount) {
        if (lane < 4u) { state[header + lane] = 0u; }
        return;
    }
    GPUDrivenStreamAssetPrimitive primitive = primitives[instance.primitiveIndex];
    if (primitive.lodTileOffset == 0xffffffffu) {
        if (lane == 0u) {
            buildStreamLodFrontier(instanceIndex, instances, primitives, groups, topology, state, pageTable, requests, params, push);
        }
        return;
    }
    uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
    if (base == 0xffffffffu) {
        if (lane < 4u) { state[header + lane] = 0u; }
        return;
    }
    uint sparse = base + primitive.groupCount * 2u;
    if (!streamSplitFrontierEnabled(params)) {
        uint previousCount = state[sparse];
        GroupMemoryBarrierWithGroupSync();
        for (uint index = lane; index < previousCount; index += cooperativeWidth) {
            uint localGroup = state[sparse + 4u + index];
            state[base + localGroup * 2u] = 0u;
            state[base + localGroup * 2u + 1u] = 0u;
        }
        if (lane < 4u) { state[header + lane] = 0u; state[sparse + lane] = 0u; }
        if (lane == 0u) { prepareStreamRayLodHistory(state, base, primitive.groupCount, instance.visible != 0u, params); }
    }
    bool mirrorActive = primitive.groupCount <= kCooperativeActiveWordCount * 32u;
    if (lane == 0u) { g_CooperativeRoots = 0u; g_CooperativeMissingRoots = 0u; }
    if (mirrorActive) {
        uint words = (primitive.groupCount + 31u) / 32u;
        for (uint word = lane; word < words; word += cooperativeWidth) {
            g_CooperativeActiveBits[word] = 0u;
        }
    }
    AllMemoryBarrierWithGroupSync();
    if (streamGpuLodSelectionEnabled(params) && !streamRayLodEnabled(params) && push.rasterBindingsBuffer != 0xffffffffu) {
        StructuredBuffer<GPUDrivenStreamAssetRasterBindings> bindings =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
        if ((bindings[0].cullingFlags & kCullInstanceFrustum) != 0u && !streamSphereInsideFrustum(instance.boundsCenterRadius.xyz,
                max(instance.boundsCenterRadius.w, 0.000001) + bindings[0].displacementBound, currentStreamCamera(params))) { instance.visible = 0u; }
    }
    if (streamLodTransitionTelemetryEnabled(params)) {
        if (lane == 0u) {
            g_CooperativeTelemetryContinuous = beginStreamLodTelemetry(state, base, primitive.groupCount,
                instance.visible != 0u, params) ? 1u : 0u;
        }
        AllMemoryBarrierWithGroupSync();
    }
    if (instance.visible == 0u) { return; }

    float3 delta = params.culling.center.xyz - params.culling.eye.xyz;
    float3 forward = dot(delta, delta) > 1e-12 ? normalize(delta) : float3(0.0, 0.0, -1.0);
    float4 eye = float4(params.culling.eye.xyz, params.culling.clipOrtho.x);
    float4 direction = float4(forward, params.culling.upProjection.w);
    float4 projection = float4(params.culling.viewport.z, tan(params.culling.viewport.w * 0.5), params.culling.clipOrtho.z, params.lodPixelError);
    uint manual = streamGpuLodSelectionEnabled(params) ? 0xffffffffu : params.selectedLodLevel;
    uint count = 0u, tested = 0u, visited = 0u;
    uint effectiveNodes = 0u, testedTiles = 0u, waveBatches = 0u, crossLodBarriers = 0u;
    uint previousLevel = 0xffffffffu;
    uint tiles = topology[primitive.lodTileOffset];
    bool splitL0 = allowL0TileSplit &&
        params.demandBuffer != 0xffffffffu &&
        !streamLodTransitionTelemetryEnabled(params) &&
        streamSplitFrontierEnabled(params) &&
        primitive.groupCount > kStreamFrontierHeavyGroupThreshold &&
        params.traversalWorkCapacity != 0u;
    uint enqueuedL0Tiles = 0u;
    uint firstL0Tile = 0xffffffffu;

    for (uint tile = 0u; tile < tiles;) {
        uint offset = primitive.lodTileOffset + 1u + tile * kStreamLodBvhNodeWords;
        ++visited;
        bool visit;
        if (params.demandBuffer != 0xffffffffu) {
            StructuredBuffer<uint> demand = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(params.demandBuffer));
            uint bit = topology[params.demandInstanceOffsetsOffset + instanceIndex * 4u + 1u] + tile;
            visit = (demand[kStreamDemandStatsWords + (bit >> 5u)] & (1u << (bit & 31u))) != 0u;
        } else {
            visit = streamLodBvhNeedsFine(topology, offset, instance, eye, direction, projection, manual, params);
        }
        if (!visit) { tile = topology[offset + 7u]; continue; }
        ++effectiveNodes;
        uint currentTile = tile;
        ++tile;
        uint tileCount = topology[offset + 9u];
        if (tileCount == 0u) { continue; }
        ++testedTiles;
        // Ordered leaves contain one LOD level. Sibling tiles are independent;
        // only a finer level can read the active flags written by this level.
        // Telemetry reads parent blocked stamps from device memory. Otherwise
        // the mirror only needs LDS publication until the final mask barrier.
        uint level = topology[offset + 5u];
        if (previousLevel != 0xffffffffu && level != previousLevel) {
            ++crossLodBarriers;
            if (mirrorActive && !streamLodTransitionTelemetryEnabled(params)) {
                GroupMemoryBarrierWithGroupSync();
            } else {
                AllMemoryBarrierWithGroupSync();
            }
        }
        previousLevel = level;
        waveBatches += (tileCount + cooperativeWidth - 1u) / cooperativeWidth;

        bool appendSparse = true;
        if (splitL0 && level == 0u) {
            GroupMemoryBarrierWithGroupSync();
            if (lane == 0u) {
                RWStructuredBuffer<uint> fqueue =
                    resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.frontierQueueBuffer));
                uint claimedSlot;
                InterlockedAdd(fqueue[3], 1u, claimedSlot);
                g_CooperativeTileSlot = claimedSlot;
            }
            GroupMemoryBarrierWithGroupSync();
            uint tileSlot = g_CooperativeTileSlot;
            if (tileSlot < params.traversalWorkCapacity) {
                if (lane == 0u) {
                    RWStructuredBuffer<GPUDrivenStreamAssetTraversalWorkItem> tasks =
                        resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetTraversalWorkItem>>(push.traversalWorkBuffer));
                    GPUDrivenStreamAssetTraversalWorkItem work;
                    work.instanceIndex = instanceIndex;
                    work.nodeIndex = currentTile;
                    work.readyFrame = 0u;
                    work.padding0 = 0u;
                    tasks[tileSlot] = work;
                    RWStructuredBuffer<uint> fqueue =
                        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.frontierQueueBuffer));
                    InterlockedAdd(fqueue[11], 1u);
                }
                if (firstL0Tile == 0xffffffffu) { firstL0Tile = currentTile; }
                ++enqueuedL0Tiles;
                tested += tileCount;
                continue;
            }
            // Tile queue capacity exhausted: evaluate remaining L0 tiles inline.
            // If earlier L0 tiles were already enqueued, skip sparse append here
            // because Pass 3 compacts all demanded L0 tiles in exact descending order.
            if (lane == 0u) {
                RWStructuredBuffer<uint> fqueue =
                    resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.frontierQueueBuffer));
                InterlockedAdd(fqueue[5], 1u);
                InterlockedAdd(fqueue[13], 1u);
            }
            appendSparse = (enqueuedL0Tiles == 0u);
        }

        // Keep the original lane order when a 64-group leaf spans two batches.
        // Groups within this LOD are independent; publish before the finer LOD.
        for (uint first = 0u; first < tileCount; first += cooperativeWidth) {
            uint tileLane = first + lane;
            uint localGroup = topology[offset + 8u] + tileCount - 1u - min(tileLane, tileCount - 1u);
            bool active = false;
            if (tileLane < tileCount) {
                GPUDrivenStreamAssetGroup group = groups[primitive.groupOffset + localGroup];
                bool terminal = (group.flags & kStreamGroupFlagTerminal) != 0u;
                bool parentsActive = true;
                for (uint parent = 0u; parent < group.parentCount; ++parent) {
                    uint id = topology[group.parentOffset + parent];
                    uint localParent = id - primitive.groupOffset;
                    uint parentActive;
                    if (mirrorActive) {
                        // Parent and current-level child bits can share a word;
                        // an atomic read must not race with another lane's OR.
                        uint bits;
                        InterlockedOr(g_CooperativeActiveBits[localParent >> 5u], 0u, bits);
                        parentActive = bits & (1u << (localParent & 31u));
                    } else {
                        parentActive = state[base + localParent * 2u];
                    }
                    parentsActive = parentsActive && parentActive != 0u;
                }
                bool demanded;
                if (params.demandBuffer != 0xffffffffu) {
                    StructuredBuffer<uint> demand = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(params.demandBuffer));
                    uint bit = topology[params.demandInstanceOffsetsOffset + instanceIndex * 4u] + localGroup;
                    demanded = (demand[kStreamDemandStatsWords + (bit >> 5u)] & (1u << (bit & 31u))) != 0u;
                } else {
                    demanded = streamLodGroupDemand(group, instance, eye, direction, projection,
                        manual, params, state, base, primitive.groupCount, localGroup);
                    if (demanded) {
                        if (streamPageAvailable(streamPageState(pageTable[group.pageIndex]))) { markStreamPageDemand(pageTable, params, group.pageIndex); }
                        else {
                            uint table = requests[kStreamRequestPriorityTableOffsetWord];
                            if (table != 0u) {
                                float benefit = streamGroupScreenBenefit(group, instance, params, eye, direction, projection);
                                InterlockedMax(requests[table + group.pageIndex], asuint(benefit));
                            }
                            requestStreamPageLoad(pageTable, requests, params, group.pageIndex);
                        }
                    }
                }
                bool drawable = groupPageDrawable(pageTable, params, group);
                active = parentsActive && demanded && drawable;
                observeStreamLodGroup(state, topology, primitive, group, instance, base, localGroup,
                    demanded, drawable, active,
                    streamLodTransitionTelemetryEnabled(params) && g_CooperativeTelemetryContinuous != 0u, params);
                if (active) {
                    state[base + localGroup * 2u] = 1u;
                    if (mirrorActive) {
                        InterlockedOr(g_CooperativeActiveBits[localGroup >> 5u], 1u << (localGroup & 31u));
                    }
                }
                if (terminal) {
                    InterlockedAdd(g_CooperativeRoots, 1u);
                    if (!drawable) { InterlockedOr(g_CooperativeMissingRoots, 1u); }
                }
            }
            if (appendSparse) {
                uint added;
                uint rank;
                if (cooperativeWidth == 32u) {
                    // This entry is selected only for a full Wave32 workgroup.
                    rank = WavePrefixSum(active ? 1u : 0u);
                    added = WaveActiveSum(active ? 1u : 0u);
                } else {
                    rank = streamCooperativePrefix(active ? 1u : 0u, lane, added);
                }
                if (active) { state[sparse + 4u + count + rank] = localGroup; }
                count += added;
            }
        }
        tested += tileCount;
    }
    AllMemoryBarrierWithGroupSync();
    if (enqueuedL0Tiles != 0u) {
        if (lane == 0u) {
            state[sparse] = count;
            state[sparse + 1u] = visited;
            state[sparse + 2u] = tested;
            state[header + 1u] = firstL0Tile;
            state[header + 2u] = g_CooperativeRoots;
            state[header + 3u] = g_CooperativeMissingRoots;
            RWStructuredBuffer<uint> fqueue =
                resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.frontierQueueBuffer));
            uint splitSlot;
            InterlockedAdd(fqueue[6], 1u, splitSlot);
            if (splitSlot < params.frontierQueueCapacity) {
                fqueue[kStreamFrontierQueueHeaderWords + params.frontierQueueCapacity + splitSlot] = instanceIndex;
            }
            if (streamFrontierTailDiagnosticsEnabled(params)) {
                recordFrontierTailTraversal(params, instanceIndex, visited, effectiveNodes, testedTiles,
                    tested, 0u, waveBatches, crossLodBarriers, false, false);
            }
        }
        return;
    }
    if (!streamSplitFrontierEnabled(params)) {
        streamCooperativeMasks(groups, topology, state, primitive, header, base, sparse,
            count, g_CooperativeMissingRoots == 0u, lane, cooperativeWidth);
    }
    if (lane == 0u) {
        bool ready = g_CooperativeMissingRoots == 0u;
        state[sparse] = count; state[sparse + 1u] = visited; state[sparse + 2u] = tested;
        state[header + 2u] = ready ? g_CooperativeRoots : 0u;
        state[header + 3u] = ready ? 1u : 0u;
        if (params.demandBuffer == 0xffffffffu && params.demandStatsBuffer != 0xffffffffu) {
            RWStructuredBuffer<uint> stats = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.demandStatsBuffer));
            InterlockedAdd(stats[18], tested);
        }
        if (streamFrontierTailDiagnosticsEnabled(params)) {
            recordFrontierTailTraversal(params, instanceIndex, visited, effectiveNodes, testedTiles,
                tested, count, waveBatches, crossLodBarriers, ready, true);
        }
    }
}

[ForceInline]
void streamPersistentFrontierTiles(uint lane, uint cooperativeWidth,
    GPUDrivenStreamAssetPush push, GPUDrivenStreamAssetParams params,
    StructuredBuffer<GPUDrivenStreamAssetInstance> instances,
    StructuredBuffer<GPUDrivenStreamAssetPrimitive> primitives,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<uint> topology,
    RWStructuredBuffer<uint> state,
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable)
{
    if (!streamPersistentFrontierQueueEnabled(params) || params.demandBuffer == 0xffffffffu) { return; }
    RWStructuredBuffer<uint> fqueue =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.frontierQueueBuffer));
    uint totalTiles = min(fqueue[3], params.traversalWorkCapacity);
    if (totalTiles == 0u) { return; }
    StructuredBuffer<GPUDrivenStreamAssetTraversalWorkItem> tasks =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetTraversalWorkItem>>(push.traversalWorkBuffer));
    StructuredBuffer<uint> demand =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(params.demandBuffer));
    for (;;) {
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u) {
            uint claim;
            InterlockedAdd(fqueue[4], 1u, claim);
            g_CooperativeWorkItem = claim;
        }
        GroupMemoryBarrierWithGroupSync();
        uint tileWorkIndex = g_CooperativeWorkItem;
        if (tileWorkIndex >= totalTiles) { break; }
        GPUDrivenStreamAssetTraversalWorkItem item = tasks[tileWorkIndex];
        uint instanceIndex = item.instanceIndex;
        uint tileNode = item.nodeIndex;
        GPUDrivenStreamAssetInstance instance = instances[instanceIndex];
        GPUDrivenStreamAssetPrimitive primitive = primitives[instance.primitiveIndex];
        uint header = instanceIndex * 4u;
        uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
        if (base == 0xffffffffu) { continue; }
        uint offset = primitive.lodTileOffset + 1u + tileNode * kStreamLodBvhNodeWords;
        uint tileCount = topology[offset + 9u];
        uint localRoots = 0u;
        uint localMissing = 0u;
        for (uint first = 0u; first < tileCount; first += cooperativeWidth) {
            uint tileLane = first + lane;
            if (tileLane < tileCount) {
                uint localGroup = topology[offset + 8u] + tileCount - 1u - tileLane;
                GPUDrivenStreamAssetGroup group = groups[primitive.groupOffset + localGroup];
                bool terminal = (group.flags & kStreamGroupFlagTerminal) != 0u;
                bool parentsActive = true;
                for (uint parent = 0u; parent < group.parentCount; ++parent) {
                    uint localParent = topology[group.parentOffset + parent] - primitive.groupOffset;
                    parentsActive = parentsActive && state[base + localParent * 2u] != 0u;
                }
                uint bit = topology[params.demandInstanceOffsetsOffset + instanceIndex * 4u] + localGroup;
                bool demanded = (demand[kStreamDemandStatsWords + (bit >> 5u)] & (1u << (bit & 31u))) != 0u;
                bool drawable = groupPageDrawable(pageTable, params, group);
                if (parentsActive && demanded && drawable) {
                    state[base + localGroup * 2u] = 1u;
                }
                if (terminal) {
                    localRoots += 1u;
                    if (!drawable) { localMissing = 1u; }
                }
            }
        }
        uint tileRoots;
        uint tileMissing;
        if (cooperativeWidth == 32u) {
            tileRoots = WaveActiveSum(localRoots);
            tileMissing = WaveActiveSum(localMissing);
        } else {
            streamCooperativePrefix(localRoots, lane, tileRoots);
            streamCooperativePrefix(localMissing, lane, tileMissing);
        }
        if (lane == 0u) {
            if (tileRoots != 0u) { InterlockedAdd(state[header + 2u], tileRoots); }
            if (tileMissing != 0u) { InterlockedOr(state[header + 3u], 1u); }
            InterlockedAdd(fqueue[12], 1u);
        }
    }
}

[ForceInline]
void streamPersistentFrontierCompact(uint lane, uint cooperativeWidth,
    GPUDrivenStreamAssetParams params,
    StructuredBuffer<GPUDrivenStreamAssetInstance> instances,
    StructuredBuffer<GPUDrivenStreamAssetPrimitive> primitives,
    StructuredBuffer<uint> topology,
    RWStructuredBuffer<uint> state)
{
    if (!streamPersistentFrontierQueueEnabled(params) || params.demandBuffer == 0xffffffffu) { return; }
    RWStructuredBuffer<uint> fqueue =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.frontierQueueBuffer));
    uint splitCount = min(fqueue[6], params.frontierQueueCapacity);
    if (splitCount == 0u) { return; }
    StructuredBuffer<uint> demand =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(params.demandBuffer));
    for (;;) {
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u) {
            uint claim;
            InterlockedAdd(fqueue[7], 1u, claim);
            g_CooperativeWorkItem = claim;
        }
        GroupMemoryBarrierWithGroupSync();
        uint splitIndex = g_CooperativeWorkItem;
        if (splitIndex >= splitCount) { break; }
        uint instanceIndex = fqueue[kStreamFrontierQueueHeaderWords + params.frontierQueueCapacity + splitIndex];
        GPUDrivenStreamAssetInstance instance = instances[instanceIndex];
        GPUDrivenStreamAssetPrimitive primitive = primitives[instance.primitiveIndex];
        uint header = instanceIndex * 4u;
        uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
        if (base == 0xffffffffu) {
            if (lane < 4u) { state[header + lane] = 0u; }
            continue;
        }
        uint sparse = base + primitive.groupCount * 2u;
        uint count = state[sparse];
        uint firstL0Tile = state[header + 1u];
        uint tiles = topology[primitive.lodTileOffset];
        for (uint tile = firstL0Tile; tile < tiles;) {
            uint offset = primitive.lodTileOffset + 1u + tile * kStreamLodBvhNodeWords;
            uint bit = topology[params.demandInstanceOffsetsOffset + instanceIndex * 4u + 1u] + tile;
            bool visit = (demand[kStreamDemandStatsWords + (bit >> 5u)] & (1u << (bit & 31u))) != 0u;
            if (!visit) { tile = topology[offset + 7u]; continue; }
            ++tile;
            uint tileCount = topology[offset + 9u];
            if (tileCount == 0u || topology[offset + 5u] != 0u) { continue; }
            for (uint first = 0u; first < tileCount; first += cooperativeWidth) {
                uint tileLane = first + lane;
                uint localGroup = topology[offset + 8u] + tileCount - 1u - min(tileLane, tileCount - 1u);
                bool active = tileLane < tileCount && state[base + localGroup * 2u] != 0u;
                uint added;
                uint rank;
                if (cooperativeWidth == 32u) {
                    rank = WavePrefixSum(active ? 1u : 0u);
                    added = WaveActiveSum(active ? 1u : 0u);
                } else {
                    rank = streamCooperativePrefix(active ? 1u : 0u, lane, added);
                }
                if (active) { state[sparse + 4u + count + rank] = localGroup; }
                count += added;
            }
        }
        AllMemoryBarrierWithGroupSync();
        if (lane == 0u) {
            uint roots = state[header + 2u];
            bool ready = state[header + 3u] == 0u;
            state[sparse] = count;
            state[header + 1u] = 0u;
            state[header + 2u] = ready ? roots : 0u;
            state[header + 3u] = ready ? 1u : 0u;
            if (streamFrontierTailDiagnosticsEnabled(params)) {
                recordFrontierTailActiveCompletion(params, instanceIndex, count, ready);
            }
        }
    }
}

[ForceInline]
void streamCooperativeLod(uint3 workgroup, uint lane, GPUDrivenStreamAssetPush push,
    uint cooperativeWidth)
{
    StructuredBuffer<GPUDrivenStreamAssetParams> paramsHandle =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetParams>>(push.paramsBuffer));
    GPUDrivenStreamAssetParams params = paramsHandle[0];
    StructuredBuffer<GPUDrivenStreamAssetInstance> instances =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetInstance>>(push.instanceBuffer));
    StructuredBuffer<GPUDrivenStreamAssetPrimitive> primitives =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetPrimitive>>(push.primitiveBuffer));
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetGroup>>(push.groupBuffer));
    StructuredBuffer<uint> topology =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(params.lodTopologyBuffer));
    RWStructuredBuffer<uint> state =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.lodStateBuffer));
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable =
        resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer));
    RWStructuredBuffer<uint> requests =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.requestBuffer));
    RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups =
        resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader> activeHeader =
        resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader>>(push.activeHeaderBuffer));

    // Cross-instance persistent safe-frontier queue phases (opt-in diagnostic/A-B path).
    if (push.activeBuildPhase == kActiveBuildPhasePersistentFrontierTiles) {
        streamPersistentFrontierTiles(lane, cooperativeWidth, push, params, instances, primitives,
            groups, topology, state, pageTable);
        return;
    }
    if (push.activeBuildPhase == kActiveBuildPhasePersistentFrontierCompact) {
        streamPersistentFrontierCompact(lane, cooperativeWidth, params, instances, primitives,
            topology, state);
        return;
    }
    if (streamPersistentFrontierQueueEnabled(params) &&
        (push.activeBuildPhase == kActiveBuildPhasePersistentFrontier ||
         push.activeBuildPhase == kActiveBuildPhaseMask ||
         push.activeBuildPhase == kActiveBuildPhaseEmit)) {
        RWStructuredBuffer<uint> fqueue =
            resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.frontierQueueBuffer));
        bool queueOverflow = fqueue[10] != 0u;
        uint cap = params.frontierQueueCapacity;
        uint heavyCount = fqueue[0];
        uint lightCount = fqueue[1];
        uint totalWork = queueOverflow ? params.sceneInstanceCount : (heavyCount + lightCount);
        if (totalWork == 0u) { return; }
        uint cursorWord = push.activeBuildPhase == kActiveBuildPhasePersistentFrontier ? 2u
            : push.activeBuildPhase == kActiveBuildPhaseMask ? 8u : 9u;
        if (lane == 0u && push.activeBuildPhase == kActiveBuildPhasePersistentFrontier) {
            InterlockedAdd(fqueue[14], 1u);
        }
        for (;;) {
            GroupMemoryBarrierWithGroupSync();
            if (lane == 0u) {
                uint claim;
                InterlockedAdd(fqueue[cursorWord], 1u, claim);
                g_CooperativeWorkItem = claim;
            }
            GroupMemoryBarrierWithGroupSync();
            uint workIndex = g_CooperativeWorkItem;
            if (workIndex >= totalWork) { break; }
            uint instanceIndex = resolvePersistentFrontierInstance(fqueue, workIndex, heavyCount, cap, queueOverflow);
            if (push.activeBuildPhase == kActiveBuildPhasePersistentFrontier) {
                streamCooperativeFrontierInstance(instanceIndex, lane, cooperativeWidth, push, params,
                    instances, primitives, groups, topology, state, pageTable, requests, !queueOverflow);
            } else if (push.activeBuildPhase == kActiveBuildPhaseMask) {
                streamCooperativeMaskInstance(instanceIndex, lane, cooperativeWidth, params,
                    instances, primitives, groups, topology, state);
            } else {
                streamCooperativeEmitInstance(instanceIndex, lane, cooperativeWidth, params,
                    instances, primitives, groups, topology, state, pageTable, activeGroups, activeHeader);
            }
        }
        return;
    }

    uint instanceIndex = workgroup.x + workgroup.y * 65535u;
    if (push.traversalPhase != 0u && push.rasterBindingsBuffer != 0xffffffffu) {
        StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rasterBindings =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
        uint candidateCount = rasterBindings[0].candidateInstanceCount;
        if (instanceIndex >= candidateCount) { return; }
        StructuredBuffer<uint> candidateIds =
            resolveUniform(ResourceHandle<StructuredBuffer<uint>>(rasterBindings[0].candidateInstanceIdsBuffer));
        instanceIndex = candidateIds[instanceIndex];
    }
    if (instanceIndex >= params.sceneInstanceCount) { return; }
    GPUDrivenStreamAssetInstance instance = instances[instanceIndex];
    uint header = instanceIndex * 4u;
    if (instance.primitiveIndex >= params.scenePrimitiveCount) {
        if (lane < 4u && push.activeBuildPhase != kActiveBuildPhasePrefetch) { state[header + lane] = 0u; }
        return;
    }
    GPUDrivenStreamAssetPrimitive primitive = primitives[instance.primitiveIndex];
    // Request-only lookahead: parent residency still gates the actual frontier.
    // Run after all demand requests so speculation cannot consume their slots.
    if (push.activeBuildPhase == kActiveBuildPhasePrefetch) {
        uint limit = requests[kStreamRequestPrefetchLimitWord];
        if (!streamGpuLodSelectionEnabled(params) || params.prefetchParams.z == 0.0 ||
            instance.visible == 0u || primitive.lodTileOffset == 0xffffffffu || limit == 0u) { return; }
        GPUDrivenStreamAssetParams forecast = params;
        if (params.prefetchParams.w != 0.0) {
            forecast.culling.eye.xyz = params.prefetchEye.xyz;
            forecast.culling.center.xyz = params.prefetchCenter.xyz;
            forecast.culling.upProjection.xyz = params.prefetchUp.xyz;
        }
        forecast.culling.viewport.w = 2.0 * atan(tan(params.culling.viewport.w * 0.5) * params.prefetchParams.x);
        forecast.culling.clipOrtho.z *= params.prefetchParams.x;
        forecast.lodPixelError *= params.prefetchParams.y;
        if (!streamRayLodEnabled(params) && !streamSphereInsideFrustum(instance.boundsCenterRadius.xyz,
                max(instance.boundsCenterRadius.w, 0.000001), forecast.culling)) { return; }
        float3 delta = forecast.culling.center.xyz - forecast.culling.eye.xyz;
        float3 forward = dot(delta, delta) > 1e-12 ? normalize(delta) : float3(0.0, 0.0, -1.0);
        float4 eye = float4(forecast.culling.eye.xyz, params.culling.clipOrtho.x);
        float4 direction = float4(forward, params.culling.upProjection.w);
        float4 projection = float4(params.culling.viewport.z, tan(params.culling.viewport.w * 0.5), params.culling.clipOrtho.z, forecast.lodPixelError);
        uint table = requests[kStreamRequestPriorityTableOffsetWord];
        uint tiles = topology[primitive.lodTileOffset];
        for (uint tile = 0u; tile < tiles;) {
            // The CPU publishes only spare admission capacity. Stop searching
            // once it is filled instead of repeatedly reporting deferred work.
            if (requests[kStreamRequestPrefetchCounterWord] >= limit) { return; }
            uint offset = primitive.lodTileOffset + 1u + tile * kStreamLodBvhNodeWords;
            if (!streamLodBvhNeedsFine(topology, offset, instance, eye, direction, projection, 0xffffffffu, forecast)) {
                tile = topology[offset + 7u];
                continue;
            }
            ++tile;
            uint count = topology[offset + 9u];
            if (count == 0u) { continue; }
            if (lane >= count) { continue; }
            GPUDrivenStreamAssetGroup group = groups[primitive.groupOffset + topology[offset + 8u] + count - 1u - lane];
            if ((group.flags & kStreamGroupFlagTerminal) != 0u || group.pageIndex >= params.scenePageCount ||
                streamPageAvailable(streamPageState(pageTable[group.pageIndex]))) { continue; }
            uint historyBase = topology[params.lodInstanceOffsetsOffset + instanceIndex];
            if (!streamLodGroupDemand(group, instance, eye, direction, projection, 0xffffffffu,
                    forecast, state, historyBase, primitive.groupCount,
                    topology[offset + 8u] + count - 1u - lane, false)) { continue; }
            if (table != 0u) {
                float benefit = streamGroupScreenBenefit(group, instance, forecast, eye, direction, projection);
                InterlockedMax(requests[table + group.pageIndex], asuint(benefit));
            }
            uint previous;
            InterlockedMax(pageTable[group.pageIndex].lastRequestFrame, params.frameIndex, previous);
            if (previous >= params.frameIndex) { continue; }
            uint index;
            InterlockedAdd(requests[kStreamRequestPrefetchCounterWord], 1u, index);
            if (index >= limit) {
                InterlockedAdd(requests[kStreamRequestPrefetchDroppedWord], 1u);
                continue;
            }
            for (;;) {
                uint count = requests[kStreamRequestLoadCounterWord];
                if (count >= requests[kStreamRequestMaxLoadsWord]) {
                    InterlockedAdd(requests[kStreamRequestPrefetchDroppedWord], 1u);
                    break;
                }
                uint observed;
                InterlockedCompareExchange(requests[kStreamRequestLoadCounterWord], count, count + 1u, observed);
                if (observed == count) {
                    requests[kStreamRequestHeaderWords + count] = group.pageIndex | kStreamPrefetchPageTag;
                    break;
                }
            }
        }
        return;
    }
    if (push.activeBuildPhase == kActiveBuildPhaseMask) {
        streamCooperativeMaskInstance(instanceIndex, lane, cooperativeWidth, params,
            instances, primitives, groups, topology, state);
        return;
    }
    if (push.activeBuildPhase == kActiveBuildPhaseEmit) {
        streamCooperativeEmitInstance(instanceIndex, lane, cooperativeWidth, params,
            instances, primitives, groups, topology, state, pageTable, activeGroups, activeHeader);
        return;
    }
    if (push.activeBuildPhase == kActiveBuildPhaseClear) {
        if (primitive.lodTileOffset == 0xffffffffu) {
            if (streamPersistentFrontierQueueEnabled(params) && lane == 0u) {
                enqueuePersistentFrontierInstance(params, instanceIndex, primitive);
            }
            return;
        }
        uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
        if (base == 0xffffffffu) {
            if (lane < 4u) { state[header + lane] = 0u; }
            return;
        }
        uint sparse = base + primitive.groupCount * 2u;
        uint previousCount = state[sparse];
        GroupMemoryBarrierWithGroupSync();
        for (uint index = lane; index < previousCount; index += cooperativeWidth) {
            uint localGroup = state[sparse + 4u + index];
            state[base + localGroup * 2u] = 0u;
            state[base + localGroup * 2u + 1u] = 0u;
        }
        if (lane < 4u) { state[header + lane] = 0u; state[sparse + lane] = 0u; }
        if (lane == 0u) { prepareStreamRayLodHistory(state, base, primitive.groupCount, instance.visible != 0u, params); }
        if (streamGpuLodSelectionEnabled(params) && !streamRayLodEnabled(params) && push.rasterBindingsBuffer != 0xffffffffu) {
            StructuredBuffer<GPUDrivenStreamAssetRasterBindings> bindings =
                resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
            if ((bindings[0].cullingFlags & kCullInstanceFrustum) != 0u && !streamSphereInsideFrustum(instance.boundsCenterRadius.xyz,
                    max(instance.boundsCenterRadius.w, 0.000001) + bindings[0].displacementBound, currentStreamCamera(params))) { instance.visible = 0u; }
        }
        if (instance.visible == 0u) { return; }
        if (streamPersistentFrontierQueueEnabled(params) && lane == 0u) {
            enqueuePersistentFrontierInstance(params, instanceIndex, primitive);
        }
        if (params.demandBuffer != 0xffffffffu) {
            RWStructuredBuffer<uint> demand = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.demandBuffer));
            RWStructuredBuffer<GPUDrivenStreamAssetTraversalWorkItem> tasks =
                resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetTraversalWorkItem>>(push.traversalWorkBuffer));
            uint meta = params.demandInstanceOffsetsOffset + instanceIndex * 4u;
            uint first = topology[meta + 2u], count = topology[meta + 3u];
            float3 delta = params.culling.center.xyz - params.culling.eye.xyz;
            float3 forward = dot(delta, delta) > 1e-12 ? normalize(delta) : float3(0.0, 0.0, -1.0);
            float4 eye = float4(params.culling.eye.xyz, params.culling.clipOrtho.x);
            float4 direction = float4(forward, params.culling.upProjection.w);
            float4 projection = float4(params.culling.viewport.z, tan(params.culling.viewport.w * 0.5), params.culling.clipOrtho.z, params.lodPixelError);
            uint manual = streamGpuLodSelectionEnabled(params) ? 0xffffffffu : params.selectedLodLevel;
            for (uint batch = 0u; batch < count; batch += 64u) {
                uint index = batch + lane, root = 0u;
                bool wanted = false;
                if (index < count) {
                    root = topology[params.demandTaskOffset + first + index];
                    wanted = streamLodBvhNeedsFine(topology, primitive.lodTileOffset + 1u + root * kStreamLodBvhNodeWords,
                        instance, eye, direction, projection, manual, params);
                }
                // Task order has no cut/budget semantics. Reserve independently
                // per wave; a dispatch barrier publishes all payloads to workers.
                uint total = WaveActiveCountBits(wanted);
                uint rank = WavePrefixCountBits(wanted);
                uint firstTask = 0u;
                if (WaveIsFirstLane() && total != 0u) { InterlockedAdd(demand[16], total, firstTask); }
                firstTask = WaveReadLaneFirst(firstTask);
                if (wanted) {
                    GPUDrivenStreamAssetTraversalWorkItem work;
                    work.instanceIndex = instanceIndex; work.nodeIndex = root;
                    work.readyFrame = 0u; work.padding0 = 0u;
                    tasks[firstTask + rank] = work;
                }
            }
            // The lane that cleared this word also publishes the statistic;
            // no wave operation publishes another lane's device-memory stores.
            if (lane == 3u) { state[sparse + 3u] = count; }
        }
        return;
    }

    streamCooperativeFrontierInstance(instanceIndex, lane, cooperativeWidth, push, params,
        instances, primitives, groups, topology, state, pageTable, requests, false);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void streamCooperativeLodMain(uint3 workgroup : SV_GroupID, uint lane : SV_GroupIndex,
    uniform GPUDrivenStreamAssetPush push)
{
    streamCooperativeLod(workgroup, lane, push, 64u);
}

// The runtime selects this entry only for split/distributed Frontier on fixed
// Wave32 devices. Clear, Mask, Emit and Prefetch retain the 64-thread entry.
[shader("compute")]
[numthreads(32, 1, 1)]
void streamCooperativeLod32Main(uint3 workgroup : SV_GroupID, uint lane : SV_GroupIndex,
    uniform GPUDrivenStreamAssetPush push)
{
    streamCooperativeLod(workgroup, lane, push, 32u);
}

