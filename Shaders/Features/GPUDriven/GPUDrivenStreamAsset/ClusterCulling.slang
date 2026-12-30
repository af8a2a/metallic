#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;

// Cluster candidate scans, visibility culling and hybrid bin admission.
public groupshared uint g_StreamCandidateWaveTotals[8];
groupshared StreamCullWorkgroupCache g_StreamCullCache;

uint streamPhaseCandidateMask(GPUDrivenStreamAssetActiveGroup group, uint index,
    RWStructuredBuffer<uint> bins, StructuredBuffer<uint> visibility, bool early)
{
    // Assembly parts are already Tier-1 & Tier-2 frustum-culled by StreamAssemblyExpand;
    // their template gpuSceneInstanceIndex may be hidden/offscreen.
    bool isAssemblyPart = (group.flags & kStreamAssemblyGroupFlagPart) != 0u;
    uint state = isAssemblyPart
        ? ((group.flags & kStreamAssemblyGroupFlagLateRecovered) != 0u
            ? kStreamInstanceVisLateVisible : kStreamInstanceVisEarlyVisible)
        : visibility[group.gpuSceneInstanceIndex];
    uint capacity = bins[kHybridBinCapacityWord];
    if (early) {
        bins[hybridRetryBase(capacity) + index] = 0u;
        return state == kStreamInstanceVisEarlyVisible ? group.clusterSelectionMask : 0u;
    }
    if (state == kStreamInstanceVisLateVisible) { return group.clusterSelectionMask; }
    return state == kStreamInstanceVisEarlyVisible ? group.clusterSelectionMask & bins[hybridRetryBase(capacity) + index] : 0u;
}

uint streamCandidateInclusiveScan(uint value, uint lane)
{
    uint laneCount = WaveGetLaneCount();
    uint waveIndex = lane / laneCount;
    uint waveInclusive = WavePrefixSum(value) + value;
    if (WaveGetLaneIndex() == laneCount - 1u) { g_StreamCandidateWaveTotals[waveIndex] = waveInclusive; }
    GroupMemoryBarrierWithGroupSync();
    uint waveOffset = 0u;
    for (uint w = 0u; w < waveIndex; ++w) { waveOffset += g_StreamCandidateWaveTotals[w]; }
    return waveInclusive + waveOffset;
}

// Setup/count/prefix/scatter use activeBuildPhase, independently of the
// early/late traversalPhase. Count and scatter scale with the actual active
// group count, not the capacity. Original group/cluster order and IDs survive.
// Before classification, bin 0 stores group masks, rank storage holds each
// group's block-local offset, and block storage holds counts/global offsets.
// All three regions are dead until stable binning, which overwrites them.
[shader("compute")]
[numthreads(128, 1, 1)]
void streamClusterPrepareMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<GPUDrivenStreamAssetActiveHeader> headers =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveHeader>>(push.activeHeaderBuffer));
    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> groups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    RWStructuredBuffer<uint> bins =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.hybridClusterBuffer));
    RWStructuredBuffer<uint> args =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.hybridQueueBuffer));
    StructuredBuffer<GPUDrivenStreamAssetRasterBindings> bindingHandle =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
    StructuredBuffer<uint> visibility =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(bindingHandle[0].instanceVisibilityBuffer));
    if (push.activeBuildPhase == 0u) {
        if (lane == 0u) {
            GPUDrivenStreamAssetActiveHeader header = headers[0];
            // The stream producer guarantees activeGroupCapacity <= capacity.
            uint count = min(header.activeGroupCount, header.activeGroupCapacity);
            bins[kHybridBinMaxGroupClustersWord] = header.maxActiveGroupClusters;
            bins[kHybridBinActiveGroupCountWord] = count;
            uint blocks = (count + 127u) / 128u;
            args[6] = min(blocks, kHybridDispatchWidth);
            args[7] = max(1u, (blocks + kHybridDispatchWidth - 1u) / kHybridDispatchWidth);
            args[8] = 1u;
        }
        return;
    }

    uint capacity = bins[kHybridBinCapacityWord];
    uint count = bins[kHybridBinActiveGroupCountWord];
    uint blocks = (count + 127u) / 128u;
    uint blockBase = hybridBlockBase(capacity);
    if (push.activeBuildPhase == 2u) {
        uint perLane = (blocks + 127u) / 128u;
        uint first = min(lane * perLane, blocks), end = min(first + perLane, blocks);
        uint total = 0u;
        for (uint block = first; block < end; ++block) { total += bins[blockBase + block]; }
        uint inclusive = streamCandidateInclusiveScan(total, lane);
        uint offset = inclusive - total;
        for (uint block = first; block < end; ++block) {
            uint blockCount = bins[blockBase + block];
            bins[blockBase + block] = offset;
            offset += blockCount;
        }
        if (lane == 127u) {
            uint totalCandidates = inclusive;
            // Never partially render a cut. Keep the phase masks and route the
            // entire stage to HW when the independent candidate budget is exceeded.
            uint candidates = totalCandidates <= capacity ? totalCandidates : 0u;
            bins[kHybridBinCandidateCountWord] = candidates;
            bins[kHybridBinOverflowWord] = totalCandidates > capacity ? totalCandidates - capacity : 0u;
            if (push.traversalPhase != 0u && bins[kHybridBinSkipEmptyLateWord] != 0u && totalCandidates > capacity) {
                bins[kHybridBinSkipEmptyLateWord] = 0u;
            }
            args[0] = min(candidates, kHybridDispatchWidth);
            args[1] = max(1u, (candidates + kHybridDispatchWidth - 1u) / kHybridDispatchWidth);
            args[2] = 1u;
            uint candidateBlocks = (candidates + 127u) / 128u;
            args[3] = min(candidateBlocks, kHybridDispatchWidth);
            args[4] = max(1u, (candidateBlocks + kHybridDispatchWidth - 1u) / kHybridDispatchWidth);
            args[5] = 1u;
            // Phase 3 scatter and cull-finalize are no-ops whenever candidates == 0
            // (including empty Late phases and overflow).
            args[9] = candidates != 0u ? min(blocks, kHybridDispatchWidth) : 0u;
            args[10] = candidates != 0u ? max(1u, (blocks + kHybridDispatchWidth - 1u) / kHybridDispatchWidth) : 1u;
            args[11] = 1u;
            args[12] = candidates != 0u ? 1u : 0u;
            args[13] = 1u;
            args[14] = 1u;
        }
        return;
    }

    uint block = hybridFlatGroup(groupID);
    if (push.activeBuildPhase == 1u) {
        GPUDrivenStreamAssetActiveHeader header = headers[0];
        count = min(header.activeGroupCount, header.activeGroupCapacity);
        blocks = (count + 127u) / 128u;
        if (block == 0u && lane == 0u) {
            bins[kHybridBinMaxGroupClustersWord] = header.maxActiveGroupClusters;
            bins[kHybridBinActiveGroupCountWord] = count;
        }
    }
    if (block >= blocks) { return; }
    uint index = block * 128u + lane;
    if (push.activeBuildPhase == 1u) {
        uint mask = 0u;
        if (index < count) {
            mask = streamPhaseCandidateMask(groups[index], index, bins, visibility, push.traversalPhase == 0u);
        }
        uint localCount = countbits(mask);
        uint inclusive = streamCandidateInclusiveScan(localCount, lane);
        uint offset = inclusive - localCount;
        if (index < count) {
            bins[kHybridBinHeaderWords + index] = mask;
            bins[hybridRankBase(capacity) + index] = offset;
        }
        if (lane == 127u) { bins[blockBase + block] = inclusive; }
    } else if (push.activeBuildPhase == 3u && index < count && bins[kHybridBinOverflowWord] == 0u) {
        uint mask = bins[kHybridBinHeaderWords + index];
        uint offset = bins[blockBase + block] + bins[hybridRankBase(capacity) + index];
        uint maxGroupClusters = bins[kHybridBinMaxGroupClustersWord];
        while (mask != 0u) {
            uint cluster = firstbitlow(mask);
            if (offset < capacity) {
                uint slot = hybridCandidateBase(capacity) + offset * 2u;
                bins[slot] = index * maxGroupClusters + cluster;
                bins[slot + 1u] = 0xffffffffu;
            }
            ++offset;
            mask &= mask - 1u;
        }
    }
}

// One lane validates/culls one candidate. Survivors carry only the geometry
// decode fields needed by classification, in the still-unused bin list storage.
// A wave reserves one range; its scheduling order is intentionally irrelevant:
// classifiers write back to original candidate slots before stable binning.
void cullStreamClusterCandidates(uint3 group, uint lane, GPUDrivenStreamAssetPush push, bool divertHardware)
{
    RWStructuredBuffer<uint> handle =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.hybridClusterBuffer));
    RWStructuredBuffer<uint> bins = handle;
    if (push.activeBuildPhase == 1u) {
        if (lane == 0u) {
            RWStructuredBuffer<uint> args =
                resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.hybridQueueBuffer));
            uint count = bins[0];
            args[0] = min(count, kHybridDispatchWidth);
            args[1] = max(1u, (count + kHybridDispatchWidth - 1u) / kHybridDispatchWidth);
            args[2] = 1u;
            if (push.traversalPhase != 0u && bins[kHybridBinSkipEmptyLateWord] != 0u) {
                // Exact, fast SW and fast HW exhaust the normal cull outputs.
                // Overflow still draws from the masks even with no survivors in the lists.
                bool empty = (count | bins[1] | bins[2] | bins[kHybridBinOverflowWord]) == 0u;
                bins[kHybridBinSkipEmptyLateWord] = empty ? 1u : 0u;
                if (empty) { args[3] = 0u; } // histogram and scatter
            }
        }
        return;
    }
    if (lane == 0u) {
        StructuredBuffer<GPUDrivenStreamAssetParams> paramsBuffer =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetParams>>(push.paramsBuffer));
        StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rasterBindingsBuffer =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
        StructuredBuffer<GPUDrivenStreamAssetActiveHeader> activeHeader =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveHeader>>(push.activeHeaderBuffer));
        GPUDrivenStreamAssetRasterBindings rb = rasterBindingsBuffer[0];
        GPUDrivenStreamAssetActiveHeader hdr = activeHeader[0];
        uint tasks = paramsBuffer[0].drawTaskCount / kMeshletTriangleChunkCount;
        uint frameIdx = paramsBuffer[0].frameIndex;
        uint currHzbIdx = frameIdx & 1u;
        StreamCullWorkgroupCache cache;
        cache.currentCam = streamBuildCullCameraCache(paramsBuffer[0].culling);
        cache.previousCam = streamBuildCullCameraCache(paramsBuffer[0].previous);
        cache.maxRecordCount = tasks;
        cache.recordBase = rb.visibleRecordBase;
        cache.recordCapacity = rb.visibleRecordCapacity != 0u ? rb.visibleRecordCapacity : tasks;
        cache.maxActiveGroupClusters = max(hdr.maxActiveGroupClusters, 1u);
        cache.activeGroupCount = min(hdr.activeGroupCount, hdr.activeGroupCapacity);
        cache.scenePageCount = paramsBuffer[0].scenePageCount;
        cache.pageBufferBytes = paramsBuffer[0].pageBufferBytes;
        cache.frameIndex = frameIdx;
        cache.gpuSceneInstanceBuffer = rb.gpuSceneInstanceBuffer;
        cache.instanceCount = 0u;
        if (rb.gpuSceneInstanceBuffer != 0xffffffffu) {
            StructuredBuffer<GPUDrivenPreviewInstance> instances =
                resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(rb.gpuSceneInstanceBuffer));
            uint count, stride;
            instances.GetDimensions(count, stride);
            cache.instanceCount = count;
        }
        cache.skinInstancesBuffer = rb.skinInstancesBuffer;
        cache.instanceVisibilityBuffer = rb.instanceVisibilityBuffer;
        cache.visibleClusterBuffer = rb.visibleClusterBuffer;
        cache.hzbHandleCurr = currHzbIdx == 0u ? rb.hzbBuffer0 : rb.hzbBuffer1;
        cache.hzbHandlePrev = currHzbIdx == 0u ? rb.hzbBuffer1 : rb.hzbBuffer0;
        cache.hzbMipCount = rb.hzbMipCount;
        cache.hzbValid = rb.hzbValid;
        cache.cullingFlags = rb.cullingFlags;
        cache.width = rb.width;
        cache.height = rb.height;
        cache.classificationFlags = rb.classificationFlags;
        cache.tessellationBuffer = rb.tessellationBuffer;
        cache.viewConstantsBuffer = rb.viewConstantsBuffer;
        cache.displacementBound = rb.displacementBound;
        g_StreamCullCache = cache;
        streamInitCullHzbMips(rb.width, rb.height, rb.hzbMipCount);
    }
    GroupMemoryBarrierWithGroupSync();
    StreamCullWorkgroupCache cache = g_StreamCullCache;

    uint candidate = hybridFlatGroup(group) * 128u + lane;
    uint capacity = bins[kHybridBinCapacityWord];
    StreamRasterCluster cluster = (StreamRasterCluster)0;
    StreamClusterCullInfo cullInfo = (StreamClusterCullInfo)0;
    bool visible = false;
    if (candidate < bins[kHybridBinCandidateCountWord]) {
        uint record = bins[hybridCandidateBase(capacity) + candidate * 2u];
        bool retryLate;
        visible = loadStreamRasterClusterForCullFast(record, cache, push, cluster, cullInfo, retryLate) && cluster.triangleCount != 0u;
        if (push.traversalPhase == 0u && retryLate) {
            uint maxGroupClusters = bins[kHybridBinMaxGroupClustersWord];
            InterlockedOr(bins[hybridRetryBase(capacity) + record / maxGroupClusters], 1u << (record % maxGroupClusters));
        }
    }
    // Zero is an internal full-HW comparison mode, never a relaxed SW limit.
    // Publish exactly the same survivors/records without a geometry-classify dispatch.
    float maxPixels = asfloat(bins[kHybridBinMaxPixelsWord]);
    if (maxPixels == 0.0) {
        if (visible) {
            uint hwBin = resolveStreamHardwareBin(cluster.instanceFlags, cullInfo.classificationFlags);
            hybridClassifyCluster(bins, hwBin, bins[hybridCandidateBase(capacity) + candidate * 2u], candidate);
        }
        return;
    }
    StructuredBuffer<ViewConstants> views =
        resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(cache.viewConstantsBuffer));
    float2 viewport = float2(bins[kHybridBinWidthWord], bins[kHybridBinHeightWord]);
    // Coverage/tessellation is a semantic HW requirement, independent of
    // the optional sphere fast path and its malformed-sphere fallback.
    bool metadataFastPath = (cullInfo.classificationFlags & kStreamClassificationDisableMetadata) == 0u;
    bool fusedHeuristic = metadataFastPath && (cullInfo.classificationFlags & kStreamClassificationFusedHeuristic) != 0u;
    bool fastHardware = false;
    bool fastSoftware = false;
    if (visible) {
        if (fusedHeuristic) {
            if (cullInfo.forceHardware) {
                fastHardware = true;
            } else {
                fastSoftware = streamSphereFusedSoftware(cullInfo, views[0], viewport, maxPixels, cluster.triangleCount);
                fastHardware = !fastSoftware;
            }
        } else {
            fastHardware = cullInfo.forceHardware && (divertHardware || metadataFastPath);
            fastSoftware = metadataFastPath && !cullInfo.forceHardware &&
                streamSphereFitsSoftware(cullInfo, views[0], viewport, maxPixels);
        }
    }
    if (fastHardware || fastSoftware) {
        uint targetBin = fastHardware
            ? resolveStreamHardwareBin(cluster.instanceFlags, cullInfo.classificationFlags)
            : kHybridSoftwareBin;
        hybridClassifyCluster(bins, targetBin,
            bins[hybridCandidateBase(capacity) + candidate * 2u], candidate);
    }
    // These counters are diagnostic until stable binning replaces all five.
    uint swCount = WaveActiveCountBits(fastSoftware), hwCount = WaveActiveCountBits(fastHardware);
    if (WaveIsFirstLane()) {
        if (swCount != 0u) { InterlockedAdd(bins[1], swCount); }
        if (hwCount != 0u) { InterlockedAdd(bins[2], hwCount); }
    }
    visible = visible && !fastHardware && !fastSoftware;
    uint count = WaveActiveCountBits(visible);
    uint offset = WavePrefixCountBits(visible);
    uint base = 0u;
    if (WaveIsFirstLane() && count != 0u) { InterlockedAdd(bins[0], count, base); }
    base = WaveReadLaneFirst(base);
    if (visible) {
        uint item = hybridStreamClassifyBase(base + offset);
        bins[item] = candidate;
        bins[item + 1u] = cluster.positionWord;
        bins[item + 2u] = cluster.vertexCount | (cluster.triangleCount << 16u) | (cluster.positionStrideWords == 3u ? 0x80000000u : 0u);
        bins[item + 3u] = cluster.triangleBaseByte;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void streamClusterCullMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    cullStreamClusterCandidates(group, lane, push, true);
}

// P0 producer/consumer pair retained for integration and sample A/B profiling.
[shader("compute")]
[numthreads(128, 1, 1)]
void streamClusterCullP0Main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    cullStreamClusterCandidates(group, lane, push, false);
}

