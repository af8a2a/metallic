module GPUDrivenStreamWorkload;

import ShaderCore;
using Metallic;

// Diagnostic replay only. No visibility/depth writes and no changes to production
// raster kernels. Counts coverage and attempted pixel atomics, not winning writes.
import GPUDrivenStreamAsset;
import GPUDriven;
using Metallic.GPUDriven;

import StreamRasterWorkload;

[shader("compute")]
[numthreads(64, 1, 1)]
void streamWorkloadResetMain(uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    RWStructuredBuffer<uint64_t> counters =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(push.hybridQueueBuffer));
    counters[lane] = 0;
}

internal void workloadWaveAdd64(RWStructuredBuffer<uint64_t> counters, uint index, uint64_t value)
{
    // 16-bit limbs keep each subgroup sum within uint32 even on 128 lanes.
    // Do not require shaderSubgroupExtendedTypes just for diagnostics.
    uint64_t total = uint64_t(WaveActiveSum(uint(value & 65535u))) +
        (uint64_t(WaveActiveSum(uint((value >> 16u) & 65535u))) << 16u) +
        (uint64_t(WaveActiveSum(uint((value >> 32u) & 65535u))) << 32u) +
        (uint64_t(WaveActiveSum(uint(value >> 48u))) << 48u);
    if (WaveIsFirstLane() && total != 0) { InterlockedAdd(counters[index], total); }
}

internal void workloadWaveAddSmall(RWStructuredBuffer<uint64_t> counters, uint index, uint value)
{
    uint total = WaveActiveSum(value);
    if (WaveIsFirstLane() && total != 0u) { InterlockedAdd(counters[index], uint64_t(total)); }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void streamWorkloadMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<uint> bins =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.hybridClusterBuffer));
    RWStructuredBuffer<uint64_t> handle =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(push.hybridQueueBuffer));
    RWStructuredBuffer<uint64_t> counters = handle;
    uint record;
    if (!hybridBinRecord(bins, kHybridSoftwareBin, hybridFlatGroup(group), record)) { return; }
    if (lane < WaveGetLaneCount()) {
        bool valid = loadStreamSoftwareWave(record, push);
        if (lane == 0) { g_StreamSoftwareValid = valid ? 1u : 0u; }
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_StreamSoftwareValid == 0) {
        if (lane == 0) { InterlockedAdd(counters[15], uint64_t(1)); }
        return;
    }
    uint width = bins[kHybridBinWidthWord];
    uint height = bins[kHybridBinHeightWord];
    uint subpixelBits = bins[kHybridBinSubpixelBitsWord];
    if (lane < g_StreamSoftware.vertexCount) {
        HybridScreenVertex vertex = hybridPrepareVertex(streamSoftwareClip(lane, push), float2(width, height), subpixelBits);
        g_StreamRasterWords[lane] = uint4(uint2(vertex.position), asuint(vertex.depth), 0);
    }
    GroupMemoryBarrierWithGroupSync();
    StreamRasterTriangleWorkload work = {};
    bool active = lane < g_StreamSoftware.triangleCount;
    if (active) {
        uint3 tri = streamSoftwareTriangle(lane, push);
        work = workloadTriangleDetailed(asint(g_StreamRasterWords[tri.x].xy), asint(g_StreamRasterWords[tri.y].xy),
            asint(g_StreamRasterWords[tri.z].xy), (g_StreamSoftware.instanceFlags & kInstanceDoubleSided) != 0u,
            width, height, subpixelBits);
    }
    bool accepted = active && work.visits != 0;
    uint64_t sums[14];
    sums[0] = lane == 0 ? 1 : 0; // valid clusters
    sums[1] = active ? 1 : 0; // submitted triangles, including empty/backface
    sums[2] = lane == 0 ? g_StreamSoftware.vertexCount : 0;
    sums[3] = accepted ? 1 : 0;
    sums[4] = work.visits; // bbox sample visits
    sums[5] = work.covered; // covered samples, before depth arbitration
    sums[6] = work.covered; // atomic attempts, including depth losers
    sums[7] = work.rows;
    sums[8] = active && work.visits == 0 ? 1 : 0;
    uint64_t maxRows = WaveActiveMax(uint(work.rows));
    sums[9] = WaveIsFirstLane() ? maxRows : 0;
    sums[10] = active ? 1 : 0;
    sums[11] = 1; // launched triangle lanes
    sums[12] = work.visits > 0 && work.visits <= 4 ? 1 : 0;
    sums[13] = work.visits > 4 && work.visits <= 16 ? 1 : 0;
    for (uint i = 0; i < 14; ++i) {
        workloadWaveAdd64(counters, i, sums[i]);
    }
    uint64_t maxWidth = WaveActiveMax(uint(work.width));
    if (WaveIsFirstLane() && maxWidth != 0) { InterlockedMax(counters[14], maxWidth); }

    // Extended Issue #25 attribution counters [16..63] (0 overhead when diagnostic replay is off).
    workloadWaveAddSmall(counters, 16u, (active && work.reason == kWorkloadReasonZeroArea) ? 1u : 0u);
    workloadWaveAddSmall(counters, 17u, (active && work.reason == kWorkloadReasonBackface) ? 1u : 0u);
    workloadWaveAddSmall(counters, 18u, (active && work.reason == kWorkloadReasonEmptyBounds) ? 1u : 0u);
    workloadWaveAddSmall(counters, 19u, (active && work.reason == kWorkloadReasonDegeneratePlane) ? 1u : 0u);
    workloadWaveAddSmall(counters, 20u, (accepted && work.covered == 0) ? 1u : 0u);

    bool is1x1 = accepted && work.width == 1 && work.rows == 1;
    bool isWide = accepted && work.width > 4;
    bool isSmallRect = accepted && work.width <= 4 && work.rows <= 4 && !is1x1;
    workloadWaveAddSmall(counters, 21u, is1x1 ? 1u : 0u);
    workloadWaveAddSmall(counters, 22u, isSmallRect ? 1u : 0u);
    workloadWaveAddSmall(counters, 23u, isWide ? 1u : 0u);
    workloadWaveAdd64(counters, 24u, isWide ? work.visits : 0);
    workloadWaveAdd64(counters, 25u, isWide ? work.covered : 0);
    workloadWaveAddSmall(counters, 63u, (is1x1 && work.covered == 0) ? 1u : 0u);

    uint widthBucket = accepted ? workloadDimensionBucket(uint(work.width)) : 8u;
    uint heightBucket = accepted ? workloadDimensionBucket(uint(work.rows)) : 8u;
    for (uint b = 0u; b < 8u; ++b) {
        workloadWaveAddSmall(counters, 26u + b, widthBucket == b ? 1u : 0u);
        workloadWaveAddSmall(counters, 34u + b, heightBucket == b ? 1u : 0u);
    }
    if (lane == 0u) {
        uint triBucket = workloadClusterCountBucket(g_StreamSoftware.triangleCount);
        uint vertBucket = workloadClusterCountBucket(g_StreamSoftware.vertexCount);
        InterlockedAdd(counters[42u + triBucket], uint64_t(1));
        InterlockedAdd(counters[51u + vertBucket], uint64_t(1));
        if (g_StreamSoftware.vertexCount >= 120u && g_StreamSoftware.triangleCount < 96u) {
            InterlockedAdd(counters[60u], uint64_t(1));
        }
        if (g_StreamSoftware.triangleCount >= 120u) {
            InterlockedAdd(counters[61u], uint64_t(1));
        }
    }
    uint64_t maxHeight = WaveActiveMax(uint(work.rows));
    if (WaveIsFirstLane() && maxHeight != 0) { InterlockedMax(counters[62u], maxHeight); }
}
