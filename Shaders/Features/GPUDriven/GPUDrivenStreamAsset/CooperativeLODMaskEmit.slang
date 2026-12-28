#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;

// Post-frontier complementary cluster masking and active-group emission.

void computeCooperativeMasks<let kWidth : uint>(StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<uint> topology, RWStructuredBuffer<uint> state,
    uint groupOffset, uint header, uint base, uint sparse, uint count, bool ready, uint lane)
{
    if (!ready || count == 0u) {
        if (lane == 0u) { state[header + kLODStateSelectedCountWord] = 0u; }
        return;
    }
    uint selected = 0u;
    for (uint index = lane; index < count; index += kWidth) {
        uint localGroup = state[sparse + kLODSparseItemsOffset + index];
        uint groupIndex = groupOffset + localGroup;
        uint clusterCount = groups[groupIndex].clusterCount;
        uint refinedOffset = groups[groupIndex].clusterRefinedOffset;
        uint mask = 0u;
        for (uint cluster = 0u; cluster < clusterCount; ++cluster) {
            uint refined = topology[refinedOffset + cluster];
            if (refined == kInvalidClusterIndex || state[base + (refined - groupOffset) * 2u] == 0u) {
                mask |= 1u << cluster;
            }
        }
        state[base + localGroup * 2u + 1u] = mask;
        selected += mask != 0u ? 1u : 0u;
    }
    uint totalSelected = cooperativeSum<kWidth>(selected, lane);
    if (lane == 0u) { state[header + kLODStateSelectedCountWord] = totalSelected; }
}

void runCooperativeMaskInstance<let kWidth : uint>(uint instanceIndex, uint lane,
    GPUDrivenStreamAssetPush push, GPUDrivenStreamAssetParams params)
{
    let instances = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetInstance>>(push.instanceBuffer);
    let topology = bindBuffer<StructuredBuffer<uint>>(params.lodTopologyBuffer);
    let state = bindBuffer<RWStructuredBuffer<uint>>(params.lodStateBuffer);
    uint header = instanceIndex * 4u;

    // Issue instance, state header, and topology offset loads in parallel.
    uint primitiveIndex = instances[instanceIndex].primitiveIndex;
    uint rootCount = state[header + kLODStateRootCountWord];
    bool ready = state[header + kLODStateReadyFlagsWord] != 0u;
    uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
    if (primitiveIndex >= params.scenePrimitiveCount) {
        if (lane < 4u) { state[header + lane] = 0u; }
        return;
    }
    if (!ready) {
        if (lane == 0u) { state[header + kLODStateSelectedCountWord] = 0u; }
        return;
    }

    let primitives = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetPrimitive>>(push.primitiveBuffer);
    uint lodTileOffset = primitives[primitiveIndex].lodTileOffset;
    uint groupCount = primitives[primitiveIndex].groupCount;
    uint groupOffset = primitives[primitiveIndex].groupOffset;
    if (lodTileOffset == 0xffffffffu || base == 0xffffffffu) { return; }

    uint sparse = base + groupCount * 2u;
    uint count = state[sparse + kLODSparseActiveCountWord];
    bool terminalOnly = count == rootCount;
    bool diagnostic = streamTerminalMaskDiagnosticsEnabled(params) && params.demandStatsBuffer != 0xffffffffu;

    if (diagnostic && lane == 0u) {
        let stats = bindBuffer<RWStructuredBuffer<uint>>(params.demandStatsBuffer);
        InterlockedAdd(stats[kDemandStatsMaskReadyWord], 1u);
        if (terminalOnly) { InterlockedAdd(stats[kDemandStatsMaskTerminalOnlyWord], 1u); }
    }

    let groups = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetGroup>>(push.groupBuffer);
    if (terminalOnly) {
        // Equal active and terminal counts prove no refined group is active.
        uint clusters = 0u;
        for (uint index = lane; index < count; index += kWidth) {
            uint localGroup = state[sparse + kLODSparseItemsOffset + index];
            uint clusterCount = groups[groupOffset + localGroup].clusterCount;
            state[base + localGroup * 2u + 1u] = fullClusterMask(clusterCount);
            if (diagnostic) { clusters += clusterCount; }
        }
        if (diagnostic) {
            uint total = WaveActiveSum(clusters);
            if (WaveIsFirstLane() && total != 0u) {
                let stats = bindBuffer<RWStructuredBuffer<uint>>(params.demandStatsBuffer);
                InterlockedAdd(stats[kDemandStatsMaskTerminalClustersWord], total);
            }
        }
        if (lane == 0u) { state[header + kLODStateSelectedCountWord] = count; }
        return;
    }

    computeCooperativeMasks<kWidth>(groups, topology, state, groupOffset,
        header, base, sparse, count, true, lane);
}

void runCooperativeEmitInstance<let kWidth : uint>(uint instanceIndex, uint lane,
    GPUDrivenStreamAssetPush push, GPUDrivenStreamAssetParams params, bool invalidCapacity)
{
    let instances = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetInstance>>(push.instanceBuffer);
    let topology = bindBuffer<StructuredBuffer<uint>>(params.lodTopologyBuffer);
    let state = bindBuffer<RWStructuredBuffer<uint>>(params.lodStateBuffer);
    uint header = instanceIndex * 4u;

    // Issue instance, state header quad, and topology offset loads in parallel.
    uint primitiveIndex = instances[instanceIndex].primitiveIndex;
    uint selectedCount = state[header + kLODStateSelectedCountWord];
    uint outputStart = state[header + kLODStateOutputOrFirstL0Word];
    uint readyFlags = state[header + kLODStateReadyFlagsWord];
    uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
    if (primitiveIndex >= params.scenePrimitiveCount) {
        if (lane < 4u) { state[header + lane] = 0u; }
        return;
    }
    if (readyFlags == 0u || invalidCapacity) { return; }

    let primitives = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetPrimitive>>(push.primitiveBuffer);
    uint lodTileOffset = primitives[primitiveIndex].lodTileOffset;
    uint groupCount = primitives[primitiveIndex].groupCount;
    uint groupOffset = primitives[primitiveIndex].groupOffset;
    if (lodTileOffset == 0xffffffffu) {
        if (lane == 0u) {
            emitStreamLodFrontier(instanceIndex, instances, primitives,
                bindBuffer<StructuredBuffer<GPUDrivenStreamAssetGroup>>(push.groupBuffer),
                topology, state,
                bindBuffer<RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer),
                bindBuffer<RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer),
                bindBuffer<RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader>>(push.activeHeaderBuffer),
                params);
        }
        return;
    }
    if (base == 0xffffffffu) { return; }

    uint sparse = base + groupCount * 2u;
    uint count = state[sparse + kLODSparseActiveCountWord];
    bool fallback = (readyFlags & kLODStateTerminalFallbackBit) != 0u;
    if (count == 0u || (!fallback && selectedCount == 0u)) { return; }

    GPUDrivenStreamAssetInstance instance = instances[instanceIndex];
    let groups = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetGroup>>(push.groupBuffer);
    let pageTable = bindBuffer<RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer);
    let activeGroups = bindBuffer<RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer);

    uint output = outputStart;
    bool allSelected = !fallback && selectedCount == count;
    bool telemetryEnabled = streamLodTransitionTelemetryEnabled(params);

    for (uint first = 0u; first < count; first += kWidth) {
        uint index = first + lane;
        uint localGroup = 0u;
        uint mask = 0u;
        uint groupIndex = 0u;
        if (index < count) {
            localGroup = state[sparse + kLODSparseItemsOffset + count - 1u - index];
            groupIndex = groupOffset + localGroup;
            if (fallback) {
                if ((groups[groupIndex].flags & kStreamGroupFlagTerminal) != 0u) {
                    mask = fullClusterMask(groups[groupIndex].clusterCount);
                }
            } else {
                mask = state[base + localGroup * 2u + 1u];
            }
        }

        uint offset;
        uint emitted;
        if (allSelected) {
            offset = lane;
            emitted = min(kWidth, count - first);
        } else {
            offset = cooperativeBoolPrefix<kWidth>(mask != 0u, lane, emitted);
        }

        if (mask != 0u) {
            uint pageIndex = groups[groupIndex].pageIndex;
            uint clusterCount = groups[groupIndex].clusterCount;
            uint sourcePrimitive = groups[groupIndex].primitiveIndex;
            uint lodLevel = groups[groupIndex].lodLevel;
            if (telemetryEnabled) {
                bool isTerminal = (groups[groupIndex].flags & kStreamGroupFlagTerminal) != 0u;
                selectStreamLodTelemetry(state, base, groupCount, localGroup, mask, isTerminal, fallback, params);
            }
            GPUDrivenStreamAssetActiveGroup group;
            group.pageDeviceOffsetBytes = streamPageDeviceOffset(pageTable[pageIndex]);
            group.pageIndex = pageIndex;
            group.clusterCount = clusterCount;
            group.primitiveIndex = sourcePrimitive;
            group.lodLevel = lodLevel;
            group.materialIndex = instance.materialIndex;
            group.clusterSelectionMask = mask;
            group.flags = kActiveGroupResident;
            group.instanceIndex = instanceIndex;
            group.gpuSceneInstanceIndex = instance.gpuSceneInstanceIndex;
            group.padding1 = 0u;
            group.padding2 = 0u;
            group.world0 = instance.world0;
            group.world1 = instance.world1;
            group.world2 = instance.world2;
            group.world3 = instance.world3;
            activeGroups[output + offset] = group;
        }
        output += emitted;
    }

    if (lane == 0u && streamFrontierTailDiagnosticsEnabled(params)) {
        recordFrontierTailEmit(params, instanceIndex, output - outputStart);
    }
}
