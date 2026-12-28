#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;

// Workgroup-cooperative LOD phase dispatch and compute entry points.
// Stage implementations live in CooperativeLOD{Common,Queue,SeedPrefetch,MaskEmit,Frontier}.slang.

void runFrontierPhase<let kWidth : uint>(uint3 workgroup, uint lane,
    GPUDrivenStreamAssetPush push, GPUDrivenStreamAssetParams params)
{
    uint cursorWord = push.activeBuildPhase == kActiveBuildPhasePersistentFrontier
        ? kFQFrontierCursor : 0xffffffffu;
    CooperativeInstanceQueue queue;
    if (!initCooperativeInstanceQueue(workgroup, push, params, cursorWord, queue)) { return; }

    if (queue.persistent && lane == 0u) {
        InterlockedAdd(bindBuffer<RWStructuredBuffer<uint>>(params.frontierQueueBuffer)[kFQWorkersUsedStat], 1u);
    }

    bool frustumCullActive = false;
    float displacementBound = 0.0;
    if (streamGpuLodSelectionEnabled(params) && !streamRayLodEnabled(params) &&
        push.rasterBindingsBuffer != 0xffffffffu) {
        GPUDrivenStreamAssetRasterBindings bindings =
            bindBuffer<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer)[0];
        frustumCullActive = (bindings.cullingFlags & kCullInstanceFrustum) != 0u;
        displacementBound = bindings.displacementBound;
    }

    bool allowL0TileSplit = queue.persistent && !queue.queueOverflow;
    uint instanceIndex;
    while (nextCooperativeInstance<kWidth>(queue, params, lane, instanceIndex)) {
        runCooperativeFrontierInstance<kWidth>(instanceIndex, lane, push, params,
            allowL0TileSplit, queue.persistent, frustumCullActive, displacementBound);
    }
}

void runMaskPhase<let kWidth : uint>(uint3 workgroup, uint lane,
    GPUDrivenStreamAssetPush push, GPUDrivenStreamAssetParams params)
{
    CooperativeInstanceQueue queue;
    if (!initCooperativeInstanceQueue(workgroup, push, params, kFQMaskCursor, queue)) { return; }
    uint instanceIndex;
    while (nextCooperativeInstance<kWidth>(queue, params, lane, instanceIndex)) {
        runCooperativeMaskInstance<kWidth>(instanceIndex, lane, push, params);
    }
}

void runEmitPhase<let kWidth : uint>(uint3 workgroup, uint lane,
    GPUDrivenStreamAssetPush push, GPUDrivenStreamAssetParams params)
{
    CooperativeInstanceQueue queue;
    if (!initCooperativeInstanceQueue(workgroup, push, params, kFQEmitCursor, queue)) { return; }
    bool invalidCapacity =
        bindBuffer<RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader>>(push.activeHeaderBuffer)[0].padding1 != 0u;
    uint instanceIndex;
    while (nextCooperativeInstance<kWidth>(queue, params, lane, instanceIndex)) {
        runCooperativeEmitInstance<kWidth>(instanceIndex, lane, push, params, invalidCapacity);
    }
}

[ForceInline]
void streamCooperativeLod<let kWidth : uint>(uint3 workgroup, uint lane, GPUDrivenStreamAssetPush push)
{
    GPUDrivenStreamAssetParams params =
        bindBuffer<StructuredBuffer<GPUDrivenStreamAssetParams>>(push.paramsBuffer)[0];
    switch (push.activeBuildPhase) {
    case kActiveBuildPhasePersistentFrontierTiles:
        runPersistentFrontierTiles<kWidth>(lane, push, params);
        return;
    case kActiveBuildPhasePersistentFrontierCompact:
        runPersistentFrontierCompact<kWidth>(lane, push, params);
        return;
    case kActiveBuildPhaseClear:
        if (kWidth == 64u) {
            uint instanceIndex;
            if (resolveDirectInstanceIndex(workgroup, push, params, instanceIndex)) {
                runCooperativeClearInstance(instanceIndex, lane, push, params);
            }
        }
        return;
    case kActiveBuildPhasePrefetch:
        if (kWidth == 64u) {
            uint instanceIndex;
            if (resolveDirectInstanceIndex(workgroup, push, params, instanceIndex)) {
                runCooperativePrefetchInstance(instanceIndex, lane, push, params);
            }
        }
        return;
    case kActiveBuildPhaseMask:
        runMaskPhase<kWidth>(workgroup, lane, push, params);
        return;
    case kActiveBuildPhaseEmit:
        runEmitPhase<kWidth>(workgroup, lane, push, params);
        return;
    default:
        runFrontierPhase<kWidth>(workgroup, lane, push, params);
        return;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void streamCooperativeLodMain(uint3 workgroup : SV_GroupID, uint lane : SV_GroupIndex,
    uniform GPUDrivenStreamAssetPush push)
{
    streamCooperativeLod<64u>(workgroup, lane, push);
}

// Selected only for fixed Wave32 devices on Frontier/Emit/Persistent phases.
// Clear and Prefetch retain the 64-thread entry and are dead-stripped here.
[shader("compute")]
[numthreads(32, 1, 1)]
void streamCooperativeLod32Main(uint3 workgroup : SV_GroupID, uint lane : SV_GroupIndex,
    uniform GPUDrivenStreamAssetPush push)
{
    streamCooperativeLod<32u>(workgroup, lane, push);
}
