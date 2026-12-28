#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;

// Shared layout constants, bindless helpers, sparse clear, and Wave/WG primitives.

// 4096-bit workgroup-local active mirror for primitives with <= 4096 groups.
static const uint kCooperativeActiveWordCount = 128u;
static const uint kCooperativeActiveBitCapacity = kCooperativeActiveWordCount * 32u;

// Per-instance 4-word header at state[instanceIndex * 4 + offset].
static const uint kLODStateSelectedCountWord = 0u;
static const uint kLODStateOutputOrFirstL0Word = 1u;
static const uint kLODStateRootCountWord = 2u;
static const uint kLODStateReadyFlagsWord = 3u;
static const uint kLODStateReadyBit = 1u << 0u;
static const uint kLODStateTerminalFallbackBit = 1u << 1u;

// Per-instance sparse list header at state[base + groupCount * 2 + offset].
static const uint kLODSparseActiveCountWord = 0u;
static const uint kLODSparseVisitedNodesWord = 1u;
static const uint kLODSparseTestedGroupsWord = 2u;
static const uint kLODSparseDemandTasksWord = 3u;
static const uint kLODSparseItemsOffset = 4u;

// MeshletLODBVHNode word offsets (16 words/node) and demand-stats words.
static const uint kLODBVHLevelWord = 5u;
static const uint kLODBVHEscapeWord = 7u;
static const uint kLODBVHGroupOffsetWord = 8u;
static const uint kLODBVHGroupCountWord = 9u;
static const uint kDemandTaskCounterWord = 16u;
static const uint kDemandStatsTestedGroupsWord = 18u;
static const uint kDemandStatsMaskReadyWord = 29u;
static const uint kDemandStatsMaskTerminalOnlyWord = 30u;
static const uint kDemandStatsMaskTerminalClustersWord = 31u;

// Workgroup shared storage; WG64-only scratch is dead-stripped in Wave32 entry.
groupshared uint g_CooperativeActiveBits[kCooperativeActiveWordCount];
groupshared uint g_CooperativeWaveCounts[64];
groupshared uint g_CooperativeWaveAux[64];
groupshared uint g_CooperativeBroadcast;

struct StreamLODCamera
{
    float4 eye;
    float4 direction;
    float4 projection;
    uint manualLevel;
};

[ForceInline]
T bindBuffer<T : IOpaqueDescriptor>(uint handle)
{
    return resolveUniform(ResourceHandle<T>(handle));
}

[ForceInline]
uint fullClusterMask(uint clusterCount)
{
    return clusterCount == 32u ? 0xffffffffu : (1u << clusterCount) - 1u;
}

[ForceInline]
bool readDemandBit(StructuredBuffer<uint> demand, uint bitIndex)
{
    return (demand[kStreamDemandStatsWords + (bitIndex >> 5u)] & (1u << (bitIndex & 31u))) != 0u;
}

[ForceInline]
bool streamPageEntryDrawable(GPUDrivenStreamAssetPageTableEntry entry, uint pageIndex,
    bool pageInRange, GPUDrivenStreamAssetParams params)
{
    if (!pageInRange || !streamPageDrawable(streamPageState(entry)) ||
        streamPageDeviceOffset(entry) == kInvalidStreamDeviceOffset) {
        return false;
    }
    if (params.rayClasPageTableBuffer != 0xffffffffu) {
        let clasPages = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetCLASPageEntry>>(params.rayClasPageTableBuffer);
        if (clasPageState(clasPages[pageIndex]) != kCLASPageStateActive) { return false; }
    }
    return true;
}

StreamLODCamera buildStreamLODCamera(ViewCameraConstants camera, float pixelError, uint manualLevel)
{
    float3 delta = camera.center.xyz - camera.eye.xyz;
    float3 forward = dot(delta, delta) > 1e-12 ? normalize(delta) : float3(0.0, 0.0, -1.0);
    StreamLODCamera cam;
    cam.eye = float4(camera.eye.xyz, camera.clipOrtho.x);
    cam.direction = float4(forward, camera.upProjection.w);
    cam.projection = float4(camera.viewport.z, tan(camera.viewport.w * 0.5), camera.clipOrtho.z, pixelError);
    cam.manualLevel = manualLevel;
    return cam;
}

bool resolveDirectInstanceIndex(uint3 workgroup, GPUDrivenStreamAssetPush push,
    GPUDrivenStreamAssetParams params, out uint instanceIndex)
{
    instanceIndex = workgroup.x + workgroup.y * 65535u;
    if (push.traversalPhase != 0u && push.rasterBindingsBuffer != 0xffffffffu) {
        let rasterBindings = bindBuffer<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer);
        if (instanceIndex >= rasterBindings[0].candidateInstanceCount) { return false; }
        let candidateIds = bindBuffer<StructuredBuffer<uint>>(rasterBindings[0].candidateInstanceIdsBuffer);
        instanceIndex = candidateIds[instanceIndex];
    }
    return instanceIndex < params.sceneInstanceCount;
}

void updateInlineGroupPageDemand(
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<uint> requests, GPUDrivenStreamAssetParams params,
    GPUDrivenStreamAssetGroup group, GPUDrivenStreamAssetInstance instance, StreamLODCamera cam)
{
    if (streamPageAvailable(streamPageState(pageTable[group.pageIndex]))) {
        markStreamPageDemand(pageTable, params, group.pageIndex);
        return;
    }
    uint table = requests[kStreamRequestPriorityTableOffsetWord];
    if (table != 0u) {
        float benefit = streamGroupScreenBenefit(group, instance, params, cam.eye, cam.direction, cam.projection);
        InterlockedMax(requests[table + group.pageIndex], asuint(benefit));
    }
    requestStreamPageLoad(pageTable, requests, params, group.pageIndex);
}

void clearInstanceSparseState<let kWidth : uint>(RWStructuredBuffer<uint> state, uint base,
    uint header, uint groupCount, bool visible, uint lane, GPUDrivenStreamAssetParams params)
{
    uint sparse = base + groupCount * 2u;
    uint previousCount = kWidth == 32u
        ? WaveReadLaneFirst(state[sparse + kLODSparseActiveCountWord])
        : state[sparse + kLODSparseActiveCountWord];
    if (kWidth != 32u) { GroupMemoryBarrierWithGroupSync(); }

    for (uint index = lane; index < previousCount; index += kWidth) {
        uint localGroup = state[sparse + kLODSparseItemsOffset + index];
        state[base + localGroup * 2u] = 0u;
        state[base + localGroup * 2u + 1u] = 0u;
    }
    if (lane < 4u) {
        state[header + lane] = 0u;
        state[sparse + lane] = 0u;
    }
    if (lane == 0u) { prepareStreamRayLodHistory(state, base, groupCount, visible, params); }
}

// --- Cooperative Wave / Workgroup Primitives ---

[ForceInline]
uint scanWaveTotals64(uint wavePrefix, uint waveSum, uint lane, out uint total)
{
    uint wave = lane / WaveGetLaneCount();
    uint waves = (64u + WaveGetLaneCount() - 1u) / WaveGetLaneCount();
    if (WaveIsFirstLane()) { g_CooperativeWaveCounts[wave] = waveSum; }
    GroupMemoryBarrierWithGroupSync();
    total = 0u;
    for (uint i = 0u; i < waves; ++i) {
        uint count = g_CooperativeWaveCounts[i];
        if (i < wave) { wavePrefix += count; }
        total += count;
    }
    GroupMemoryBarrierWithGroupSync();
    return wavePrefix;
}

// Stable 64-thread workgroup exclusive scan (also used by RTRepresentations.slang).
uint streamCooperativePrefix(uint value, uint lane, out uint total)
{
    return scanWaveTotals64(WavePrefixSum(value), WaveActiveSum(value), lane, total);
}

[ForceInline]
uint cooperativeBroadcast<let kWidth : uint>(uint valueFromLane0, uint lane)
{
    if (kWidth == 32u) { return WaveReadLaneFirst(valueFromLane0); }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) { g_CooperativeBroadcast = valueFromLane0; }
    GroupMemoryBarrierWithGroupSync();
    return g_CooperativeBroadcast;
}

[ForceInline]
uint cooperativeClaimAtomic<let kWidth : uint>(RWStructuredBuffer<uint> buffer, uint wordIndex, uint lane)
{
    uint claimed = 0u;
    if (lane == 0u) { InterlockedAdd(buffer[wordIndex], 1u, claimed); }
    return cooperativeBroadcast<kWidth>(claimed, lane);
}

[ForceInline]
uint cooperativeSum<let kWidth : uint>(uint value, uint lane)
{
    if (kWidth == 32u) { return WaveActiveSum(value); }
    uint total;
    streamCooperativePrefix(value, lane, total);
    return total;
}

[ForceInline]
uint cooperativeBoolPrefix<let kWidth : uint>(bool flag, uint lane, out uint total)
{
    uint wavePrefix = WavePrefixCountBits(flag);
    uint waveSum = WaveActiveCountBits(flag);
    if (kWidth == 32u) {
        total = waveSum;
        return wavePrefix;
    }
    return scanWaveTotals64(wavePrefix, waveSum, lane, total);
}

[ForceInline]
void cooperativeReduceRoots<let kWidth : uint>(uint localRoots, bool localMissing, uint lane,
    out uint totalRoots, out bool anyMissing)
{
    uint waveRoots = WaveActiveSum(localRoots);
    bool waveMissing = WaveActiveAnyTrue(localMissing);
    if (kWidth == 32u) {
        totalRoots = waveRoots;
        anyMissing = waveMissing;
        return;
    }
    uint wave = lane / WaveGetLaneCount();
    uint waves = (64u + WaveGetLaneCount() - 1u) / WaveGetLaneCount();
    if (WaveIsFirstLane()) {
        g_CooperativeWaveCounts[wave] = waveRoots;
        g_CooperativeWaveAux[wave] = waveMissing ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    totalRoots = 0u;
    uint missing = 0u;
    for (uint i = 0u; i < waves; ++i) {
        totalRoots += g_CooperativeWaveCounts[i];
        missing |= g_CooperativeWaveAux[i];
    }
    anyMissing = missing != 0u;
    GroupMemoryBarrierWithGroupSync();
}
