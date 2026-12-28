#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;

// WG64-only pre-pass and lookahead phases:
// - Clear: resets per-instance sparse LOD state, populates persistent queue, and seeds demand tasks.
// - Prefetch: speculative request-only lookahead using forecast camera bounds.

void runCooperativeClearInstance(uint instanceIndex, uint lane,
    GPUDrivenStreamAssetPush push, GPUDrivenStreamAssetParams params)
{
    let instances = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetInstance>>(push.instanceBuffer);
    let topology = bindBuffer<StructuredBuffer<uint>>(params.lodTopologyBuffer);
    let state = bindBuffer<RWStructuredBuffer<uint>>(params.lodStateBuffer);
    uint header = instanceIndex * 4u;

    // Issue instance and per-instance topology offset loads together (MLP).
    GPUDrivenStreamAssetInstance instance = instances[instanceIndex];
    uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
    if (instance.primitiveIndex >= params.scenePrimitiveCount) {
        if (lane < 4u) { state[header + lane] = 0u; }
        return;
    }

    GPUDrivenStreamAssetPrimitive primitive =
        bindBuffer<StructuredBuffer<GPUDrivenStreamAssetPrimitive>>(push.primitiveBuffer)[instance.primitiveIndex];
    if (primitive.lodTileOffset == 0xffffffffu) {
        if (streamPersistentFrontierQueueEnabled(params) && lane == 0u) {
            enqueuePersistentFrontierInstance(params, instanceIndex, primitive);
        }
        return;
    }
    if (base == 0xffffffffu) {
        if (lane < 4u) { state[header + lane] = 0u; }
        return;
    }

    clearInstanceSparseState<64u>(state, base, header, primitive.groupCount,
        instance.visible != 0u, lane, params);

    if (instance.visible != 0u && streamGpuLodSelectionEnabled(params) &&
        !streamRayLodEnabled(params) && push.rasterBindingsBuffer != 0xffffffffu) {
        GPUDrivenStreamAssetRasterBindings bindings =
            bindBuffer<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer)[0];
        if ((bindings.cullingFlags & kCullInstanceFrustum) != 0u &&
            !streamSphereInsideFrustum(instance.boundsCenterRadius.xyz,
                max(instance.boundsCenterRadius.w, 0.000001) + bindings.displacementBound,
                currentStreamCamera(params))) {
            instance.visible = 0u;
        }
    }
    if (instance.visible == 0u) { return; }

    if (streamPersistentFrontierQueueEnabled(params) && lane == 0u) {
        enqueuePersistentFrontierInstance(params, instanceIndex, primitive);
    }
    if (params.demandBuffer == 0xffffffffu) { return; }

    uint meta = params.demandInstanceOffsetsOffset + instanceIndex * 4u;
    uint first = topology[meta + 2u];
    uint count = topology[meta + 3u];
    if (count == 0u) { return; }

    let demand = bindBuffer<RWStructuredBuffer<uint>>(params.demandBuffer);
    let tasks = bindBuffer<RWStructuredBuffer<GPUDrivenStreamAssetTraversalWorkItem>>(push.traversalWorkBuffer);
    uint manual = streamGpuLodSelectionEnabled(params) ? 0xffffffffu : params.selectedLodLevel;
    StreamLODCamera cam = buildStreamLODCamera(params.culling, params.lodPixelError, manual);

    for (uint batch = 0u; batch < count; batch += 64u) {
        uint index = batch + lane;
        uint root = 0u;
        bool wanted = false;
        if (index < count) {
            root = topology[params.demandTaskOffset + first + index];
            wanted = streamLodBvhNeedsFine(topology,
                primitive.lodTileOffset + 1u + root * kStreamLodBvhNodeWords,
                instance, cam.eye, cam.direction, cam.projection, cam.manualLevel, params);
        }
        // Task order has no cut/budget semantics; reserve per wave and rely on
        // the subsequent dispatch barrier to publish all task payloads.
        uint total = WaveActiveCountBits(wanted);
        uint rank = WavePrefixCountBits(wanted);
        uint firstTask = 0u;
        if (WaveIsFirstLane() && total != 0u) {
            InterlockedAdd(demand[kDemandTaskCounterWord], total, firstTask);
        }
        firstTask = WaveReadLaneFirst(firstTask);
        if (wanted) {
            GPUDrivenStreamAssetTraversalWorkItem work = { instanceIndex, root, 0u, 0u };
            tasks[firstTask + rank] = work;
        }
    }
    // Lane 3 cleared state[sparse + 3u] above; publishing from the same lane avoids a WAW hazard.
    if (lane == 3u) { state[base + primitive.groupCount * 2u + kLODSparseDemandTasksWord] = count; }
}

void tryEnqueuePrefetchPage(RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<uint> requests, GPUDrivenStreamAssetParams params, uint pageIndex, uint limit)
{
    uint previous;
    InterlockedMax(pageTable[pageIndex].lastRequestFrame, params.frameIndex, previous);
    if (previous >= params.frameIndex) { return; }

    uint index;
    InterlockedAdd(requests[kStreamRequestPrefetchCounterWord], 1u, index);
    if (index >= limit) {
        InterlockedAdd(requests[kStreamRequestPrefetchDroppedWord], 1u);
        return;
    }

    for (;;) {
        uint count = requests[kStreamRequestLoadCounterWord];
        if (count >= requests[kStreamRequestMaxLoadsWord]) {
            InterlockedAdd(requests[kStreamRequestPrefetchDroppedWord], 1u);
            return;
        }
        uint observed;
        InterlockedCompareExchange(requests[kStreamRequestLoadCounterWord], count, count + 1u, observed);
        if (observed == count) {
            requests[kStreamRequestHeaderWords + count] = pageIndex | kStreamPrefetchPageTag;
            return;
        }
    }
}

void runCooperativePrefetchInstance(uint instanceIndex, uint lane,
    GPUDrivenStreamAssetPush push, GPUDrivenStreamAssetParams params)
{
    GPUDrivenStreamAssetInstance instance =
        bindBuffer<StructuredBuffer<GPUDrivenStreamAssetInstance>>(push.instanceBuffer)[instanceIndex];
    if (instance.primitiveIndex >= params.scenePrimitiveCount || instance.visible == 0u) { return; }

    let requests = bindBuffer<RWStructuredBuffer<uint>>(push.requestBuffer);
    uint limit = requests[kStreamRequestPrefetchLimitWord];
    GPUDrivenStreamAssetPrimitive primitive =
        bindBuffer<StructuredBuffer<GPUDrivenStreamAssetPrimitive>>(push.primitiveBuffer)[instance.primitiveIndex];
    if (!streamGpuLodSelectionEnabled(params) || params.prefetchParams.z == 0.0 ||
        primitive.lodTileOffset == 0xffffffffu || limit == 0u) {
        return;
    }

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
            max(instance.boundsCenterRadius.w, 0.000001), forecast.culling)) {
        return;
    }

    // Frustum culling uses the widened forecast camera; projected pixel error keeps
    // the un-widened camera FOV/ortho height so widening does not shrink error.
    StreamLODCamera cam = buildStreamLODCamera(forecast.culling, forecast.lodPixelError, 0xffffffffu);
    cam.projection = float4(params.culling.viewport.z, tan(params.culling.viewport.w * 0.5),
        params.culling.clipOrtho.z, forecast.lodPixelError);

    let groups = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetGroup>>(push.groupBuffer);
    let topology = bindBuffer<StructuredBuffer<uint>>(params.lodTopologyBuffer);
    let state = bindBuffer<RWStructuredBuffer<uint>>(params.lodStateBuffer);
    let pageTable = bindBuffer<RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer);

    uint table = requests[kStreamRequestPriorityTableOffsetWord];
    uint historyBase = topology[params.lodInstanceOffsetsOffset + instanceIndex];
    uint tiles = topology[primitive.lodTileOffset];

    for (uint tile = 0u; tile < tiles;) {
        // Stop searching once CPU spare prefetch capacity is filled.
        if (requests[kStreamRequestPrefetchCounterWord] >= limit) { return; }
        uint offset = primitive.lodTileOffset + 1u + tile * kStreamLodBvhNodeWords;
        if (!streamLodBvhNeedsFine(topology, offset, instance,
                cam.eye, cam.direction, cam.projection, 0xffffffffu, forecast)) {
            tile = topology[offset + kLODBVHEscapeWord];
            continue;
        }
        ++tile;
        uint count = topology[offset + kLODBVHGroupCountWord];
        if (count == 0u || lane >= count) { continue; }

        uint localGroup = topology[offset + kLODBVHGroupOffsetWord] + count - 1u - lane;
        GPUDrivenStreamAssetGroup group = groups[primitive.groupOffset + localGroup];
        if ((group.flags & kStreamGroupFlagTerminal) != 0u || group.pageIndex >= params.scenePageCount ||
            streamPageAvailable(streamPageState(pageTable[group.pageIndex]))) {
            continue;
        }
        if (!streamLodGroupDemand(group, instance, cam.eye, cam.direction, cam.projection,
                0xffffffffu, forecast, state, historyBase, primitive.groupCount, localGroup, false)) {
            continue;
        }
        if (table != 0u) {
            float benefit = streamGroupScreenBenefit(group, instance, forecast, cam.eye, cam.direction, cam.projection);
            InterlockedMax(requests[table + group.pageIndex], asuint(benefit));
        }
        tryEnqueuePrefetchPage(pageTable, requests, params, group.pageIndex, limit);
    }
}
