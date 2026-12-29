module VisibilityHybridRaster;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;
import Material;
using Metallic.Material;

struct HybridPush
{
    uint queueBuffer;
    uint pixelBuffer;
    uint argumentsBuffer;
    uint width;
    uint height;
    uint capacity;
    float maxPixels;
    uint skipEmptyLateRaster;
    uint subpixelBits;
    uint clusterBuffer;
    uint clusterArgumentsBuffer;
    uint clusterCapacity;
    uint producerPixelBuffer;
    uint inputClusterCount;
    uint streamMode;
};

[shader("compute")]
[numthreads(64, 1, 1)]
void hybridResetMain(uint3 id : SV_DispatchThreadID, uniform HybridPush push)
{
    RWStructuredBuffer<uint64_t> pixels =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(push.pixelBuffer));
    uint index = id.y * push.width + id.x;
    if (id.x < push.width && id.y < push.height) { pixels[index] = uint64_t(0); }
    if (all(id == 0u)) {
        RWStructuredBuffer<uint4> queue =
            resolveUniform(ResourceHandle<RWStructuredBuffer<uint4>>(push.queueBuffer));
        queue[0] = uint4(0u, push.capacity, push.width, push.height);
        queue[1] = uint4(push.width, push.height, asuint(push.maxPixels), push.capacity);
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void hybridArgumentsMain(uniform HybridPush push)
{
    StructuredBuffer<uint4> queue =
        resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.queueBuffer));
    RWStructuredBuffer<uint> args =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.argumentsBuffer));
    args[0] = (min(queue[0].x, push.capacity) + 63u) / 64u;
    args[1] = 1u;
    args[2] = 1u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void hybridRasterMain(uint3 id : SV_DispatchThreadID, uniform HybridPush push)
{
    StructuredBuffer<uint4> queueHandle =
        resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.queueBuffer));
    StructuredBuffer<uint4> queue = queueHandle;
    if (id.x >= min(queue[0].x, push.capacity)) { return; }
    uint offset = 2u + id.x * 4u;
    float4 c0 = asfloat(queue[offset]);
    float4 c1 = asfloat(queue[offset + 1u]);
    float4 c2 = asfloat(queue[offset + 2u]);
    uint4 payload = queue[offset + 3u];
    hybridRasterTriangle(c0, c1, c2, payload.x, payload.y != 0u,
        push.width, push.height, push.subpixelBits, push.pixelBuffer, true);
}

[shader("vertex")]
FullscreenVertexOutput hybridResolveVertexMain(uint vertex : SV_VertexID)
{
    FullscreenVertexOutput output;
    output.position = float4(float2((vertex << 1u) & 2u, vertex & 2u) * 2.0 - 1.0, 0.0, 1.0);
    return output;
}
struct HybridFragmentOutput { uint visibility : SV_Target0; float depth : SV_Depth; };
[shader("fragment")]
HybridFragmentOutput hybridResolveFragmentMain(FullscreenVertexOutput input, uniform HybridPush push)
{
    StructuredBuffer<uint64_t> pixels =
        resolveUniform(ResourceHandle<StructuredBuffer<uint64_t>>(push.pixelBuffer));
    uint64_t packed = pixels[hybridPixelBufferAddress(uint2(input.position.xy), push.width, push.height)];
    uint visibility = uint(packed);
    bool unconditional = (push.streamMode & kHybridStreamModeUnconditionalResolve) != 0u;
    if (!unconditional && visibility == 0u) { discard; }
    uint key = uint(packed >> 32u);
    HybridFragmentOutput output;
    output.visibility = visibility;
    output.depth = visibility != 0u ? asfloat(key) : 0.0;
    return output;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void hybridClusterResetMain(uniform HybridPush push)
{
    RWStructuredBuffer<uint> handle =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.clusterBuffer));
    RWStructuredBuffer<uint> bins = handle;
    bins[0] = 0u;
    bins[1] = 0u;
    bins[2] = 0u;
    bins[3] = 0u;
    bins[4] = 0u;
    bins[kHybridBinCapacityWord] = push.clusterCapacity;
    bins[kHybridBinWidthWord] = push.width;
    bins[kHybridBinHeightWord] = push.height;
    bins[kHybridBinMaxPixelsWord] = asuint(push.maxPixels);
    bins[kHybridBinSkipEmptyLateWord] = push.skipEmptyLateRaster;
    bins[kHybridBinSubpixelBitsWord] = push.subpixelBits;
    bins[kHybridBinPixelBufferWord] = push.producerPixelBuffer;
    bins[kHybridBinCandidateCountWord] = push.inputClusterCount;
    bins[kHybridBinOverflowWord] = 0u;
    if ((push.streamMode & kHybridStreamModeEnabled) == 0u) {
        bins[kHybridBinMaxGroupClustersWord] = 0u;
        bins[kHybridBinActiveGroupCountWord] = 0u;
    }
}

groupshared uint g_WaveBinCounts[8][5];
groupshared uint g_BinWaveTotals[8];

[shader("compute")]
[numthreads(128, 1, 1)]
void hybridClusterHistogramMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform HybridPush push)
{
    RWStructuredBuffer<uint> handle =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.clusterBuffer));
    RWStructuredBuffer<uint> bins = handle;
    uint block = hybridFlatGroup(group);
    uint item = block * kHybridBinBlockSize + lane;
    uint tag = 0xffffffffu;
    if (item < bins[kHybridBinCandidateCountWord]) { tag = bins[hybridCandidateBase(push.clusterCapacity) + item * 2u + 1u]; }
    uint laneCount = WaveGetLaneCount();
    uint waveIndex = lane / laneCount;
    uint numWaves = 128u / laneCount;
    uint localRank = 0u;
    [unroll]
    for (uint b = 0u; b < kHybridBinCount; ++b) {
        bool match = tag == b;
        uint prefix = WavePrefixCountBits(match);
        uint total = WaveActiveCountBits(match);
        if (match) { localRank = prefix; }
        if (WaveIsFirstLane()) { g_WaveBinCounts[waveIndex][b] = total; }
    }
    GroupMemoryBarrierWithGroupSync();
    if (tag < kHybridBinCount) {
        uint rank = localRank;
        for (uint w = 0u; w < waveIndex; ++w) { rank += g_WaveBinCounts[w][tag]; }
        bins[hybridRankBase(push.clusterCapacity) + item] = rank;
    }
    uint blockCapacity = (push.clusterCapacity + 127u) / 128u;
    if (lane < kHybridBinCount && block < (bins[kHybridBinCandidateCountWord] + 127u) / 128u) {
        uint total = 0u;
        for (uint w = 0u; w < numWaves; ++w) { total += g_WaveBinCounts[w][lane]; }
        bins[hybridBlockBase(push.clusterCapacity) + lane * blockCapacity + block] = total;
    }
}

uint prefixClusterBinBlocks(RWStructuredBuffer<uint> bins, uint bin, uint lane, uint capacity)
{
    uint blocks = (bins[kHybridBinCandidateCountWord] + 127u) / 128u;
    uint blocksPerLane = (blocks + 127u) / 128u;
    uint first = min(lane * blocksPerLane, blocks);
    uint end = min(first + blocksPerLane, blocks);
    uint base = hybridBlockBase(capacity) + bin * ((capacity + 127u) / 128u);
    uint total = 0u;
    for (uint block = first; block < end; ++block) { total += bins[base + block]; }
    uint laneCount = WaveGetLaneCount();
    uint waveIndex = lane / laneCount;
    uint waveInclusive = WavePrefixSum(total) + total;
    if (WaveGetLaneIndex() == laneCount - 1u) { g_BinWaveTotals[waveIndex] = waveInclusive; }
    GroupMemoryBarrierWithGroupSync();
    uint waveOffset = 0u;
    for (uint w = 0u; w < waveIndex; ++w) { waveOffset += g_BinWaveTotals[w]; }
    uint inclusive = waveInclusive + waveOffset;
    uint offset = inclusive - total;
    for (uint block = first; block < end; ++block) {
        uint count = bins[base + block];
        bins[base + block] = offset;
        offset += count;
    }
    return inclusive;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void hybridClusterArgumentsMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform HybridPush push)
{
    RWStructuredBuffer<uint> bins =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.clusterBuffer));
    RWStructuredBuffer<uint> args =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.clusterArgumentsBuffer));
    uint bin = group.x;
    uint count = 0u;
    if (push.skipEmptyLateRaster == 0u || bins[kHybridBinSkipEmptyLateWord] == 0u) {
        count = prefixClusterBinBlocks(bins, bin, lane, push.clusterCapacity);
    }
    if (lane == 127u) {
        bool splitHw = (push.streamMode & kHybridStreamModeSplitHardware) != 0u;
        bool dualSw = (push.streamMode & kHybridStreamModeDualWave32) != 0u;
        bool streamOverflow = (push.streamMode & kHybridStreamModeEnabled) != 0u && bins[kHybridBinOverflowWord] != 0u;
        uint overflowCount = streamOverflow
            ? bins[kHybridBinActiveGroupCountWord] * bins[kHybridBinMaxGroupClustersWord]
            : 0u;
        if (streamOverflow) {
            // Group masks remain intact: scatter/cull/classify have zero work.
            // With splitHw, route overflow strictly to the dedicated overflow HW args slot
            // so Opaque / Opaque2S / lean Masked pipelines dispatch 0 workgroups and never
            // compile the heavy overflow culling path.
            count = (!splitHw && bin == kHybridHardwareBin) ? overflowCount : 0u;
        }
        bins[bin] = count;
        uint groups = bin == kHybridSoftwareBin ? count :
            (push.streamMode & kHybridStreamModeTessellation) != 0u ? count * 8u :
            (push.streamMode & kHybridStreamModeEnabled) != 0u ? count : (count + 31u) / 32u;
        if (!(dualSw && bin == kHybridSoftwareDualArgsSlot)) {
            args[bin * 3u] = min(groups, kHybridDispatchWidth);
            args[bin * 3u + 1u] = max(1u, (groups + kHybridDispatchWidth - 1u) / kHybridDispatchWidth);
            args[bin * 3u + 2u] = 1u;
        }
        if (splitHw && bin == kHybridHardwareBin) {
            uint ovArgs = kHybridBinCount * 3u + 3u + 4u + 3u;
            uint ovGroups = streamOverflow ? overflowCount : 0u;
            args[ovArgs] = min(ovGroups, kHybridDispatchWidth);
            args[ovArgs + 1u] = max(1u, (ovGroups + kHybridDispatchWidth - 1u) / kHybridDispatchWidth);
            args[ovArgs + 2u] = 1u;
        }
        if (dualSw && bin == kHybridSoftwareBin) {
            uint dualGroups = (count + 1u) >> 1u;
            args[kHybridSoftwareDualArgsSlot * 3u] = min(dualGroups, kHybridDispatchWidth);
            args[kHybridSoftwareDualArgsSlot * 3u + 1u] = max(1u, (dualGroups + kHybridDispatchWidth - 1u) / kHybridDispatchWidth);
            args[kHybridSoftwareDualArgsSlot * 3u + 2u] = 1u;
        }
        if (push.skipEmptyLateRaster != 0u && bin == kHybridSoftwareBin) {
            uint clearArgs = kHybridBinCount * 3u;
            args[clearArgs] = count != 0u ? (push.width + 63u) / 64u : 0u;
            args[clearArgs + 1u] = push.height;
            args[clearArgs + 2u] = 1u;
            uint resolveArgs = clearArgs + 3u;
            args[resolveArgs] = 3u;
            args[resolveArgs + 1u] = count != 0u ? 1u : 0u;
            args[resolveArgs + 2u] = 0u;
            args[resolveArgs + 3u] = 0u;
            uint hzbArgs = resolveArgs + 4u;
            bool runLateHzb = bins[kHybridBinSkipEmptyLateWord] == 0u;
            args[hzbArgs] = runLateHzb ? (push.width + 63u) / 64u : 0u;
            args[hzbArgs + 1u] = runLateHzb ? (push.height + 63u) / 64u : 1u;
            args[hzbArgs + 2u] = 1u;
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void hybridClusterScatterMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform HybridPush push)
{
    uint block = hybridFlatGroup(group);
    uint item = block * kHybridBinBlockSize + lane;
    RWStructuredBuffer<uint> bins =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.clusterBuffer));
    if (item >= bins[kHybridBinCandidateCountWord]) { return; }
    uint candidate = hybridCandidateBase(push.clusterCapacity) + item * 2u;
    uint bin = bins[candidate + 1u];
    if (bin >= kHybridBinCount) { return; }
    uint blockBase = hybridBlockBase(push.clusterCapacity) + bin * ((push.clusterCapacity + 127u) / 128u);
    uint index = bins[blockBase + block] + bins[hybridRankBase(push.clusterCapacity) + item];
    if (index < push.clusterCapacity) {
        bins[kHybridBinHeaderWords + bin * push.clusterCapacity + index] = bins[candidate];
    } else {
        InterlockedAdd(bins[kHybridBinOverflowWord], 1u);
    }
}
