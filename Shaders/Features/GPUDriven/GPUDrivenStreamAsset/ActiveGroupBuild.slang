#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;

// Active-group lifecycle and phase dispatch.
void publishActiveDrawIndirect(RWStructuredBuffer<GPUDrivenStreamAssetDrawIndirect> drawIndirect, uint groupCountX)
{
    GPUDrivenStreamAssetDrawIndirect draw = { groupCountX, 1u, 1u };
    drawIndirect[0] = draw;
    // Separate tessellation arguments: eight 16-triangle tasks per
    // cluster instead of two ordinary 64-triangle mesh workgroups.
    uint tessGroups = (groupCountX / kMeshletTriangleChunkCount) * 8u;
    draw.groupCountX = min(tessGroups, 65535u);
    draw.groupCountY = max(1u, (tessGroups + 65534u) / 65535u);
    drawIndirect[1] = draw;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gpuDrivenStreamAssetBuildActiveMain(uint3 dispatchThreadID : SV_DispatchThreadID, uniform GPUDrivenStreamAssetPush push)
{
    uint rowBase = dispatchThreadID.y * (65535u * 64u);
    // The final padded row for a near-32-bit state allocation can wrap the
    // flattened index. Those lanes must not clear or build the first entries.
    if (dispatchThreadID.x > 0xffffffffu - rowBase) { return; }
    uint threadIndex = dispatchThreadID.x + rowBase;
    let pageWords = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    let activeGroups = resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    let activeHeader = resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader>>(push.activeHeaderBuffer));
    let instances = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetInstance>>(push.instanceBuffer));
    let primitives = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetPrimitive>>(push.primitiveBuffer));
    let groups = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetGroup>>(push.groupBuffer));
    let nodes = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetNode>>(push.nodeBuffer));
    let drawIndirect = resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetDrawIndirect>>(push.drawIndirectBuffer));
    let traversalHeader = resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetTraversalHeader>>(push.traversalHeaderBuffer));
    let traversalWork = resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetTraversalWorkItem>>(push.traversalWorkBuffer));
    let pageTable = resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer));
    let requests = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.requestBuffer));
    let paramsBuffer = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetParams>>(push.paramsBuffer));

    GPUDrivenStreamAssetParams params = paramsBuffer[0];
    if (push.activeBuildPhase >= kActiveBuildPhaseFrontier && push.activeBuildPhase <= kActiveBuildPhaseInitializeLODState) {
        let topology = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(params.lodTopologyBuffer));
        let state = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.lodStateBuffer));
        if (push.activeBuildPhase == kActiveBuildPhaseInitializeLODState) {
            uint wordCount, stride;
            state.GetDimensions(wordCount, stride);
            if (threadIndex < wordCount) { state[threadIndex] = 0u; }
        } else if (push.activeBuildPhase == kActiveBuildPhasePrefix) {
            prefixStreamLodFrontier(state, activeHeader, params, threadIndex);
            if (threadIndex == 63u) {
                // Cooperative LOD never writes traversalHeader.overflowCount and Emit never
                // mutates activeHeader, so publish drawIndirect directly without a Finalize dispatch.
                GPUDrivenStreamAssetActiveHeader header = activeHeader[0];
                uint activeCount = min(header.activeGroupCount, header.activeGroupCapacity);
                publishActiveDrawIndirect(drawIndirect,
                    min(activeCount * header.maxActiveGroupClusters * kMeshletTriangleChunkCount, params.drawTaskCount));
            }
        } else if (threadIndex < params.sceneInstanceCount) {
            if (push.activeBuildPhase == kActiveBuildPhaseFrontier) {
                buildStreamLodFrontier(threadIndex, instances, primitives, groups,
                    topology, state, pageTable, requests, params, push);
            } else {
                emitStreamLodFrontier(threadIndex, instances, primitives, groups,
                    topology, state, pageTable, activeGroups, activeHeader, params);
            }
        }
        return;
    }
    if (push.activeBuildPhase == kActiveBuildPhaseReset) {
        uint priorityTable = requests[kStreamRequestPriorityTableOffsetWord];
        if (priorityTable != 0u && threadIndex < params.scenePageCount) {
            requests[priorityTable + threadIndex] = 0u;
        }
        if (params.demandStatsBuffer != 0xffffffffu && threadIndex < kStreamDemandStatsWords) {
            RWStructuredBuffer<uint> stats = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.demandStatsBuffer));
            stats[threadIndex] = 0u;
        }
        if (streamFrontierTailDiagnosticsEnabled(params)) {
            RWStructuredBuffer<uint> tail = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.frontierTailBuffer));
            uint tailWords = kStreamFrontierTailHeaderWords + params.sceneInstanceCount * kStreamFrontierTailInstanceWords;
            if (threadIndex < tailWords) { tail[threadIndex] = 0u; }
        }
        if (streamPersistentFrontierQueueEnabled(params) && threadIndex < kStreamFrontierQueueHeaderWords) {
            RWStructuredBuffer<uint> fqueue = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.frontierQueueBuffer));
            fqueue[threadIndex] = 0u;
        }
        if (threadIndex == 0u) {
            GPUDrivenStreamAssetActiveHeader header = { 0u, params.activeGroupCount, params.maxActiveGroupClusters, 0u, params.frameIndex, 0u, 0u, 0u };
            activeHeader[0] = header;
            if (params.sceneNodeCount != 0u) {
                publishActiveDrawIndirect(drawIndirect, 0u);
                GPUDrivenStreamAssetTraversalHeader traversal = { 0u, 0u, 0u, 0u, params.frameIndex, 0u, 0u, 0u };
                traversalHeader[0] = traversal;
            }
        }
        return;
    }

    if (push.activeBuildPhase == kActiveBuildPhaseFinalize) {
        if (threadIndex == 0u) {
            GPUDrivenStreamAssetActiveHeader header = activeHeader[0];
            if (params.sceneNodeCount != 0u) {
                header.overflowCount += traversalHeader[0].overflowCount;
                activeHeader[0] = header;
            }
            uint activeCount = min(header.activeGroupCount, header.activeGroupCapacity);
            publishActiveDrawIndirect(drawIndirect,
                min(activeCount * header.maxActiveGroupClusters * kMeshletTriangleChunkCount, params.drawTaskCount));
        }
        return;
    }

    if (push.activeBuildPhase == kActiveBuildPhaseSeed) {
        uint workerCount = max(params.traversalWorkerCount, 1u);
        if (threadIndex >= workerCount) {
            return;
        }
        for (uint instanceIndex = threadIndex;
             instanceIndex < params.sceneInstanceCount;
             instanceIndex += workerCount) {
            GPUDrivenStreamAssetInstance instance = instances[instanceIndex];
            if (instance.visible == 0u) {
                continue;
            }
            if (instance.primitiveIndex >= params.scenePrimitiveCount) {
                InterlockedAdd(traversalHeader[0].overflowCount, 1u);
                continue;
            }
            GPUDrivenStreamAssetPrimitive primitive = primitives[instance.primitiveIndex];
            appendInstanceFallbackGroups(
                activeGroups,
                activeHeader,
                groups,
                pageWords,
                pageTable,
                requests,
                params,
                instance,
                instanceIndex,
                primitive);
            if (primitive.nodeCount == 0u ||
                primitive.nodeOffset >= params.sceneNodeCount ||
                primitive.nodeCount > params.sceneNodeCount - primitive.nodeOffset) {
                InterlockedAdd(traversalHeader[0].overflowCount, 1u);
                continue;
            }
            enqueueActiveTraversalWork(
                traversalHeader,
                traversalWork,
                params,
                instanceIndex,
                primitive.nodeOffset);
        }
        return;
    }

    if (push.activeBuildPhase == kActiveBuildPhaseRun) {
        uint workerCount = max(params.traversalWorkerCount, 1u);
        if (threadIndex < workerCount) {
            runActiveTraversalWorker(
                activeGroups,
                activeHeader,
                traversalHeader,
                traversalWork,
                instances,
                primitives,
                groups,
                pageWords,
                nodes,
                pageTable,
                requests,
                params);
        }
        return;
    }

    if (params.sceneNodeCount != 0u) {
        uint workerCount = max(params.traversalWorkerCount, 1u);
        if (threadIndex >= workerCount) {
            return;
        }
        for (uint instanceIndex = threadIndex;
             instanceIndex < params.sceneInstanceCount;
             instanceIndex += workerCount) {
            GPUDrivenStreamAssetInstance instance = instances[instanceIndex];
            if (instance.visible != 0u) {
                buildInstanceActiveGroups(
                    activeGroups,
                    activeHeader,
                    primitives,
                    groups,
                    pageWords,
                    nodes,
                    pageTable,
                    params,
                    instance,
                    instanceIndex);
            }
        }
        return;
    }

    if (params.maxPrimitiveGroupCount == 0u) {
        return;
    }
    uint workItemIndex = threadIndex;
    uint instanceIndex = workItemIndex / params.maxPrimitiveGroupCount;
    uint localGroupIndex = workItemIndex - instanceIndex * params.maxPrimitiveGroupCount;
    if (instanceIndex >= params.sceneInstanceCount) {
        return;
    }

    GPUDrivenStreamAssetInstance instance = instances[instanceIndex];
    if (instance.visible == 0u || instance.primitiveIndex >= params.scenePrimitiveCount) {
        return;
    }

    GPUDrivenStreamAssetPrimitive primitive = primitives[instance.primitiveIndex];
    if (primitive.groupCount == 0u ||
        localGroupIndex >= primitive.groupCount ||
        primitive.groupOffset >= params.sceneGroupCount ||
        primitive.groupCount > params.sceneGroupCount - primitive.groupOffset) {
        return;
    }

    uint groupIndex = primitive.groupOffset + localGroupIndex;
    GPUDrivenStreamAssetGroup group = groups[groupIndex];
    if (group.primitiveIndex != instance.primitiveIndex ||
        group.clusterCount == 0u ||
        group.clusterCount > 32u ||
        !groupPageDrawable(pageTable, params, group)) {
        return;
    }
    uint clusterSelectionMask = buildGroupClusterSelectionMask(
        groups,
        pageWords,
        pageTable,
        params,
        instance,
        primitive,
        group);
    if (clusterSelectionMask != 0u) {
        appendActivePage(
            activeGroups,
            activeHeader,
            pageTable,
            params,
            instance,
            instanceIndex,
            group,
            clusterSelectionMask);
    }
}

