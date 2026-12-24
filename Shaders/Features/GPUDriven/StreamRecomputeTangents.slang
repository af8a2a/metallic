#language slang 2026
module StreamRecomputeTangents;

import ShaderCore;
import GPUDriven;
using Metallic;
using Metallic.GPUDriven;

[[vk::push_constant]] ConstantBuffer<StreamRecomputeTangentsPush> gPush;

// ============================================================================
// UE6 Nanite Recompute Tangents (mirrors NaniteRecomputeTangents.usf)
// ============================================================================
// 6-phase GPU pipeline executed between VisibilityBuffer raster and Deferred:
//   0. Reset        : zeroes state buffer and initializes recordOffsets to INVALID.
//   1. Allocate     : scans visible stream records, allocates vertex normal ranges
//                     only for visible skinned clusters flagged with RecomputeTangents.
//   2. FinalizeArgs : computes dynamic power-of-2 weldHashMask and indirect args.
//   3. ClearWeldHash: zeroes only the active slice of the 64-bit atomic Weld Hash.
//   4. Recompute    : 128-thread workgroup per visible skinned cluster; accumulates
//                     angle-weighted rest & skinned face normals, finalizes closed
//                     fans locally, and welds open boundary fans via 64-bit atomics.
//   5. Resolve      : resolves pending welded boundary vertices into 16x2 oct normals.

static const uint kRecomputeGroupSize = 128u;
static const uint kRecomputeMaxClusterVerts = 256u;
static const uint kRecomputeVertsPerThread = 2u; // 256 / 128
static const uint kRecomputeAccumComponents = 6u; // rest.xyz (0..2), skinned.xyz (3..5)
static const float kRecomputeAccumScale = 1048576.0 / 3.14159265359;

groupshared float3 gSkinnedPos[kRecomputeMaxClusterVerts];
groupshared int gAccum[kRecomputeMaxClusterVerts * kRecomputeAccumComponents];
groupshared uint gFanKeyOut[kRecomputeMaxClusterVerts];
groupshared uint gFanKeyIn[kRecomputeMaxClusterVerts];

void addRecomputeStat(RWStructuredBuffer<uint> state, uint statIdx, uint amount = 1u)
{
    if ((gPush.flags & 1u) != 0u) {
        InterlockedAdd(state[statIdx], amount);
    }
}

float recomputeCornerAngle(float3 edgeA, float3 edgeB)
{
    float lenSqProd = dot(edgeA, edgeA) * dot(edgeB, edgeB);
    if (lenSqProd <= 0.0) { return 0.0; }
    return acos(clamp(dot(edgeA, edgeB) * rsqrt(lenSqProd), -1.0, 1.0));
}

void accumulateRecomputeFace(
    float3 p0, float3 p1, float3 p2,
    uint3 idx,
    uint componentOffset,
    RWStructuredBuffer<uint> state)
{
    float3 e01 = p1 - p0;
    float3 e02 = p2 - p0;
    float3 e12 = p2 - p1;
    float3 faceN = cross(e01, e02);
    float faceLenSq = dot(faceN, faceN);
    if (faceLenSq < 1e-24) {
        addRecomputeStat(state, kStreamRecomputeStateDegenerateFaces);
        return;
    }
    float3 unitN = faceN * rsqrt(faceLenSq);
    float3 angles = float3(
        recomputeCornerAngle(e01, e02),
        recomputeCornerAngle(-e01, e12),
        recomputeCornerAngle(-e02, -e12)) * kRecomputeAccumScale;

    [unroll]
    for (uint corner = 0u; corner < 3u; ++corner) {
        int3 weighted = int3(round(unitN * angles[corner]));
        uint base = idx[corner] * kRecomputeAccumComponents + componentOffset;
        InterlockedAdd(gAccum[base + 0u], weighted.x);
        InterlockedAdd(gAccum[base + 1u], weighted.y);
        InterlockedAdd(gAccum[base + 2u], weighted.z);
    }
}

// Separate out-edge and in-edge hash sums avoid driver negated-atomic issues (UE6 design).
void addDirectedEdge(uint fromV, uint toV)
{
    InterlockedAdd(gFanKeyOut[fromV], streamRecomputeHash(toV + 1u));
    InterlockedAdd(gFanKeyIn[toV], streamRecomputeHash(fromV + 1u));
}

// Side-split 64-bit atomic Weld Hash insertion (mirrors UE6 FindOrInsertWeldSlot).
bool findOrInsertWeldSlot(
    RWStructuredBuffer<uint64_t> weldHash,
    uint weldHashMask,
    uint instanceId,
    int3 intPos,
    float3 sideNormal,
    out uint outSlot)
{
    uint h = streamRecomputeHash(instanceId * 64u + 1u);
    h = streamRecomputeHash(h ^ asuint(intPos.x));
    h = streamRecomputeHash(h ^ asuint(intPos.y));
    h = streamRecomputeHash(h ^ asuint(intPos.z));

    // Split weld by surface side so opposite-facing coincident thin shells never cancel normals.
    uint3 dirBits = uint3(
        streamRecomputeHash(h ^ 0x68e31da4u),
        streamRecomputeHash(h ^ 0xb5297a4du),
        streamRecomputeHash(h ^ 0x1b56c4e9u));
    float3 sideDir = float3(dirBits >> 8u) * (2.0 / 16777216.0) - 1.0;
    bool backSide = dot(sideNormal, sideDir) < 0.0;
    h = streamRecomputeHash(h ^ (backSide ? 0x2c1b3c6du : 0u));

    uint tagLo = streamRecomputeHash(h ^ 0x9e3779b9u) | 1u;
    uint tagHi = streamRecomputeHash(h ^ 0x85ebca6bu);
    uint64_t tag = uint64_t(tagLo) | (uint64_t(tagHi) << 32u);

    uint slot = h & weldHashMask;
    for (uint probe = 0u; probe < kStreamRecomputeMaxProbes; ++probe) {
        uint addr = slot * kStreamRecomputeWeldSlotU64s;
        uint64_t stored = weldHash[addr];
        if (stored == tag) {
            outSlot = slot;
            return true;
        }
        if (stored == 0ull || uint(stored) == tagLo) {
            uint64_t prev = 0ull;
            InterlockedCompareExchange(weldHash[addr], 0ull, tag, prev);
            if (prev == 0ull || prev == tag) {
                outSlot = slot;
                return true;
            }
        }
        slot = (slot + 1u) & weldHashMask;
    }
    outSlot = 0u;
    return false;
}

// UE6 WELD_PACKED_SUMS: 64-bit two's-complement (Skinned << 32) + Rest in one InterlockedAdd per axis.
void addWeldSums64(RWStructuredBuffer<uint64_t> weldHash, uint slot, int3 restSum, int3 skinnedSum)
{
    uint base = slot * kStreamRecomputeWeldSlotU64s + 1u;
    [unroll]
    for (uint c = 0u; c < 3u; ++c) {
        uint lo = asuint(restSum[c]);
        uint hi = asuint(skinnedSum[c]) - (restSum[c] < 0 ? 1u : 0u);
        uint64_t packed = uint64_t(lo) | (uint64_t(hi) << 32u);
        InterlockedAdd(weldHash[base + c], packed);
    }
}

void loadWeldSums64(RWStructuredBuffer<uint64_t> weldHash, uint slot, out int3 restSum, out int3 skinnedSum)
{
    uint base = slot * kStreamRecomputeWeldSlotU64s + 1u;
    [unroll]
    for (uint c = 0u; c < 3u; ++c) {
        uint64_t packed = weldHash[base + c];
        int r = asint(uint(packed));
        int s = asint(uint(packed >> 32u)) + (r < 0 ? 1 : 0);
        restSum[c] = r;
        skinnedSum[c] = s;
    }
}

// ============================================================================
// Phase 0: Reset state buffer and clear visible record normal offsets
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void streamRecomputeResetMain(uint3 dispatchID : SV_DispatchThreadID)
{
    uint idx = dispatchID.x;
    if (idx < kStreamRecomputeStateWords) {
        let state = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.stateBuffer));
        state[idx] = 0u;
    }
    if (idx < gPush.visibleRecordCapacity) {
        let recordOffsets = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.recordOffsetsBuffer));
        recordOffsets[idx] = kStreamRecomputeInvalidOffset;
    }
}

// ============================================================================
// Phase 1: Scan visible records and allocate normal ranges for skinned clusters
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void streamRecomputeAllocateMain(uint3 dispatchID : SV_DispatchThreadID)
{
    uint recordIndex = dispatchID.x;
    if (recordIndex >= gPush.visibleRecordCapacity) { return; }

    let activeHeaders = resolveUniform(ResourceHandle<StructuredBuffer<StreamActiveHeader>>(gPush.activeHeaderBuffer));
    StreamActiveHeader activeHeader = activeHeaders[0];
    uint activeGroupCount = min(activeHeader.activeGroupCount, activeHeader.activeGroupCapacity);
    uint maxPossibleRecords = activeGroupCount * activeHeader.maxActiveGroupClusters;
    if (recordIndex >= maxPossibleRecords) { return; }

    let visibleRecords = resolveUniform(ResourceHandle<StructuredBuffer<CompactStreamVisibleRecord>>(gPush.visibleRecordsBuffer));
    VisibleClusterRecord record = unpackStreamVisibleRecord(visibleRecords[recordIndex]);
    if (record.dataIndex >= activeGroupCount) { return; }

    let activeGroups = resolveUniform(ResourceHandle<StructuredBuffer<StreamActiveGroup>>(gPush.activeGroupsBuffer));
    StreamActiveGroup group = activeGroups[record.dataIndex];
    // Assembly parts use rigid/per-part transforms, not per-vertex skinning deformation.
    if ((group.flags & kStreamAssemblyGroupFlagPart) != 0u ||
        record.clusterIndex >= group.clusterCount ||
        group.gpuSceneInstanceIndex == 0xffffffffu) {
        return;
    }

    StreamSkinningInstanceHeader skinHeader =
        loadStreamSkinInstance(gPush.skinInstancesBuffer, group.gpuSceneInstanceIndex);
    const uint requiredFlags = kStreamSkinFlagEnabled | kStreamSkinFlagRecomputeTangents;
    if ((skinHeader.flags & requiredFlags) != requiredFlags) {
        return;
    }

    // Validate resident page & read cluster vertex count.
    let pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(gPush.pageTableBuffer));
    uint ptCount, ptStride;
    pageTable.GetDimensions(ptCount, ptStride);
    if (group.pageIndex >= ptCount) { return; }
    uint entry = pageTable[group.pageIndex].x;
    uint entryState = entry & kStreamPageTableStateMask;
    if (entryState != kStreamPageTableStateResident && entryState != kStreamPageTableStateLockedFallback) { return; }

    let pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.pageBuffer));
    let streamParams = resolveUniform(ResourceHandle<ByteAddressBuffer>(gPush.streamParamsBuffer));
    uint pageWordCount = streamPageWordCount(streamParams);
    uint pageWord = (entry & kStreamPageTableDeviceOffsetMask) / 4u;
    if (pageWord > pageWordCount || pageWordCount - pageWord < 28u) { return; }
    uint payloadBytes = pages[pageWord + 12u];
    uint clusterOffsetBytes = pages[pageWord + 9u];
    if (payloadBytes < 112u || record.clusterIndex >= pages[pageWord + 2u] || clusterOffsetBytes > payloadBytes) { return; }
    uint clusterWord = pageWord + clusterOffsetBytes / 4u + record.clusterIndex * 24u;
    uint vertexCount = pages[clusterWord + 1u];
    uint triangleCount = pages[clusterWord + 3u];
    if (vertexCount == 0u || vertexCount > kRecomputeMaxClusterVerts || triangleCount == 0u) { return; }

    let state = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.stateBuffer));
    uint clusterSlot = 0u;
    InterlockedAdd(state[kStreamRecomputeStateClusterCounter], 1u, clusterSlot);
    if (clusterSlot >= gPush.maxClusters) {
        InterlockedAdd(state[kStreamRecomputeStateOverflowCounter], 1u);
        return;
    }

    uint normalOffset = 0u;
    InterlockedAdd(state[kStreamRecomputeStateVertexEnd], vertexCount, normalOffset);
    if (normalOffset + vertexCount > gPush.maxVertices) {
        InterlockedAdd(state[kStreamRecomputeStateOverflowCounter], 1u);
        let recomputeClusters = resolveUniform(ResourceHandle<RWStructuredBuffer<uint2>>(gPush.recomputeClustersBuffer));
        recomputeClusters[clusterSlot] = uint2(kStreamRecomputeInvalidOffset, 0u);
        return;
    }

    let recomputeClusters = resolveUniform(ResourceHandle<RWStructuredBuffer<uint2>>(gPush.recomputeClustersBuffer));
    let recordOffsets = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.recordOffsetsBuffer));
    recomputeClusters[clusterSlot] = uint2(recordIndex, normalOffset);
    recordOffsets[recordIndex] = normalOffset;
}

// ============================================================================
// Phase 2: Finalize dynamic Weld Hash size and 3 indirect dispatch commands
// ============================================================================
[shader("compute")]
[numthreads(1, 1, 1)]
void streamRecomputeFinalizeArgsMain()
{
    let state = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.stateBuffer));
    let args = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.indirectArgsBuffer));

    uint numClusters = min(state[kStreamRecomputeStateClusterCounter], gPush.maxClusters);
    uint numVertices = min(state[kStreamRecomputeStateVertexEnd], gPush.maxVertices);
    uint numResolveGroups = (numVertices + 63u) / 64u;

    // Power-of-2 weld hash sized >= 2x allocated vertices (2-4x load factor <= 0.5).
    uint minSlots = max(numVertices, 1u) * 2u;
    uint pow2Slots = 1u << firstbithigh(max(minSlots * 2u - 1u, 1u));
    uint weldSlots = min(max(pow2Slots, kStreamRecomputeMinWeldSlots), gPush.maxWeldHashMask + 1u);
    uint weldMask = weldSlots - 1u;
    state[kStreamRecomputeStateWeldHashMask] = weldMask;
    state[kStreamRecomputeStateArgsClusters] = numClusters;
    state[kStreamRecomputeStateArgsResolve] = numResolveGroups;

    // Indirect slot 0: ClearWeldHash (skipped completely when numClusters == 0).
    uint clearU64Count = weldSlots * kStreamRecomputeWeldSlotU64s;
    uint clearGroups = numClusters > 0u ? min((clearU64Count + 63u) / 64u, 65535u) : 0u;
    args[0] = clearGroups;
    args[1] = 1u;
    args[2] = 1u;

    // Indirect slot 1: Recompute (1 workgroup per visible skinned cluster).
    args[3] = numClusters;
    args[4] = 1u;
    args[5] = 1u;

    // Indirect slot 2: Resolve (1 thread per allocated vertex).
    args[6] = numResolveGroups;
    args[7] = 1u;
    args[8] = 1u;
}

// ============================================================================
// Phase 3: Clear only the active slice of the 64-bit atomic Weld Hash
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void streamRecomputeClearWeldHashMain(uint3 dispatchID : SV_DispatchThreadID)
{
    let state = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.stateBuffer));
    uint weldSlots = state[kStreamRecomputeStateWeldHashMask] + 1u;
    uint totalU64 = weldSlots * kStreamRecomputeWeldSlotU64s;
    uint stride = min((totalU64 + 63u) / 64u, 65535u) * 64u;
    let weldHash = resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(gPush.weldHashBuffer));
    for (uint i = dispatchID.x; i < totalU64; i += stride) {
        weldHash[i] = 0ull;
    }
}

// ============================================================================
// Phase 4: Per-Cluster Angle-Weighted Face Normal Accumulation & Weld Insert
// ============================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void streamRecomputeClusterMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex)
{
    let recomputeClusters = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(gPush.recomputeClustersBuffer));
    uint2 entry = recomputeClusters[groupID.x];
    if (entry.x == kStreamRecomputeInvalidOffset) { return; }

    uint recordIndex = entry.x;
    uint normalOffset = entry.y;

    let visibleRecords = resolveUniform(ResourceHandle<StructuredBuffer<CompactStreamVisibleRecord>>(gPush.visibleRecordsBuffer));
    VisibleClusterRecord record = unpackStreamVisibleRecord(visibleRecords[recordIndex]);
    let activeGroups = resolveUniform(ResourceHandle<StructuredBuffer<StreamActiveGroup>>(gPush.activeGroupsBuffer));
    StreamActiveGroup group = activeGroups[record.dataIndex];

    let pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(gPush.pageTableBuffer));
    let pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.pageBuffer));
    uint pageWord = (pageTable[group.pageIndex].x & kStreamPageTableDeviceOffsetMask) / 4u;
    uint clusterOffsetBytes = pages[pageWord + 9u];
    uint positionOffsetBytes = pages[pageWord + 10u];
    uint triangleOffsetBytes = pages[pageWord + 11u];
    uint attrFlags = pages[pageWord + 14u];
    uint normalOffsetBytes = pages[pageWord + 16u];
    uint positionFormat = pages[pageWord + 20u];
    uint normalFormat = pages[pageWord + 21u];
    uint positionStrideWords = positionFormat == 4u ? 3u : 4u;
    bool hasNormals = (attrFlags & kStreamPayloadAttrNormal) != 0u && streamNormalStride(normalFormat) != 0u;

    uint clusterWord = pageWord + clusterOffsetBytes / 4u + record.clusterIndex * 24u;
    uint vertexOffset = pages[clusterWord + 0u];
    uint vertexCount = min(pages[clusterWord + 1u], kRecomputeMaxClusterVerts);
    uint triangleOffset = pages[clusterWord + 2u];
    uint triangleCount = pages[clusterWord + 3u];
    uint posBaseWord = pageWord + positionOffsetBytes / 4u + vertexOffset * positionStrideWords;

    StreamSkinningHandles skinHandles;
    skinHandles.instancesBuffer = gPush.skinInstancesBuffer;
    skinHandles.bonesBuffer = gPush.skinBonesBuffer;
    skinHandles.weightsBuffer = gPush.skinWeightsBuffer;
    skinHandles.pageTableBuffer = gPush.skinPageTableBuffer;
    StreamSkinningInstanceHeader skinHeader =
        loadStreamSkinInstance(gPush.skinInstancesBuffer, group.gpuSceneInstanceIndex);
    bool absoluteMode = (skinHeader.flags & kStreamSkinFlagRecomputeAbsolute) != 0u;

    let state = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.stateBuffer));
    let weldHash = resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(gPush.weldHashBuffer));
    let recomputedNormals = resolveUniform(ResourceHandle<RWStructuredBuffer<uint2>>(gPush.recomputedNormalsBuffer));
    uint weldHashMask = state[kStreamRecomputeStateWeldHashMask];

    // Pass 1: Fetch rest vertices/normals and skin every vertex of the cluster once.
    float3 threadRestPos[kRecomputeVertsPerThread];
    float3 threadImportedNormal[kRecomputeVertsPerThread];
    [unroll]
    for (uint slot = 0u; slot < kRecomputeVertsPerThread; ++slot) {
        uint v = lane + slot * kRecomputeGroupSize;
        threadRestPos[slot] = float3(0.0, 0.0, 0.0);
        threadImportedNormal[slot] = float3(0.0, 1.0, 0.0);
        if (v < vertexCount) {
            float3 restP = streamPagePosition(pages, posBaseWord + v * positionStrideWords);
            float3 restN = hasNormals
                ? streamLoadNormal(pages, pageWord, normalOffsetBytes, vertexOffset + v, normalFormat)
                : float3(0.0, 1.0, 0.0);
            float3 defP, defN, defT;
            deformStreamLocalVertex(
                skinHandles, skinHeader, group.pageIndex, vertexOffset + v, false,
                restP, restN, float3(1.0, 0.0, 0.0), absoluteMode,
                defP, defN, defT);
            gSkinnedPos[v] = defP;
            threadRestPos[slot] = restP;
            threadImportedNormal[slot] = absoluteMode ? defN : restN;

            [unroll]
            for (uint c = 0u; c < kRecomputeAccumComponents; ++c) {
                gAccum[v * kRecomputeAccumComponents + c] = 0;
            }
            gFanKeyOut[v] = 0u;
            gFanKeyIn[v] = 0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Pass 2: One thread per triangle — fan closure keys + angle-weighted rest & skinned face normals.
    for (uint tri = lane; tri < triangleCount; tri += kRecomputeGroupSize) {
        uint addr = pageWord * 4u + triangleOffsetBytes + triangleOffset + tri * 3u;
        uint byteOff = addr & 3u;
        uint w = addr >> 2u;
        uint packed = pages[w] >> (byteOff * 8u);
        if (byteOff > 1u) {
            packed |= pages[w + 1u] << ((4u - byteOff) * 8u);
        }
        uint3 idx = uint3(packed, packed >> 8u, packed >> 16u) & 255u;
        if (all(idx < vertexCount) && idx.x != idx.y && idx.y != idx.z && idx.z != idx.x) {
            addRecomputeStat(state, kStreamRecomputeStateTris);
            addDirectedEdge(idx.x, idx.y);
            addDirectedEdge(idx.y, idx.z);
            addDirectedEdge(idx.z, idx.x);

            if (!absoluteMode) {
                float3 r0 = streamPagePosition(pages, posBaseWord + idx.x * positionStrideWords);
                float3 r1 = streamPagePosition(pages, posBaseWord + idx.y * positionStrideWords);
                float3 r2 = streamPagePosition(pages, posBaseWord + idx.z * positionStrideWords);
                accumulateRecomputeFace(r0, r1, r2, idx, 0u, state);
            }
            accumulateRecomputeFace(gSkinnedPos[idx.x], gSkinnedPos[idx.y], gSkinnedPos[idx.z], idx, 3u, state);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Pass 3: One thread per vertex — finalize closed fans locally, weld open boundary fans via 64-bit Weld Hash.
    [unroll]
    for (uint slot = 0u; slot < kRecomputeVertsPerThread; ++slot) {
        uint v = lane + slot * kRecomputeGroupSize;
        if (v >= vertexCount) { continue; }

        uint base = v * kRecomputeAccumComponents;
        int3 restSum = absoluteMode
            ? int3(0, 0, 0)
            : int3(gAccum[base + 0u], gAccum[base + 1u], gAccum[base + 2u]);
        int3 skinnedSum = int3(gAccum[base + 3u], gAccum[base + 4u], gAccum[base + 5u]);
        float3 importedN = threadImportedNormal[slot];

        bool closedFan = (gFanKeyOut[v] == gFanKeyIn[v]) && (gFanKeyOut[v] != 0u);
        if (!closedFan) {
            addRecomputeStat(state, kStreamRecomputeStateOpenFans);
            // Quantize rest-pose position so shared vertices across cluster seams produce identical weld keys.
            int3 intPos = int3(round(threadRestPos[slot] * 65536.0));
            uint weldSlot = 0u;
            if (findOrInsertWeldSlot(weldHash, weldHashMask, group.gpuSceneInstanceIndex, intPos, importedN, weldSlot)) {
                addWeldSums64(weldHash, weldSlot, restSum, skinnedSum);
                float impLenSq = dot(importedN, importedN);
                float3 stashN = impLenSq > 1e-12 ? (importedN * rsqrt(impLenSq)) : float3(0.0, 1.0, 0.0);
                // Store absoluteMode bit in bit 31 of weldSlot (weldSlots <= 2^30) so Resolve knows the exact mode!
                uint taggedSlot = weldSlot | (absoluteMode ? 0x80000000u : 0u);
                recomputedNormals[normalOffset + v] = uint2(
                    taggedSlot,
                    (packRecomputedNormal15x2(stashN) << 2u) | kStreamRecomputeNormalStatePending);
                addRecomputeStat(state, kStreamRecomputeStateWeldPending);
                continue;
            }
            addRecomputeStat(state, kStreamRecomputeStateWeldInsertFailed);
        }

        float3 resolvedN;
        if (resolveRecomputedNormal(float3(restSum), float3(skinnedSum), importedN, absoluteMode, resolvedN)) {
            uint path = closedFan ? kStreamRecomputeNormalPathClosed : kStreamRecomputeNormalPathFallback;
            recomputedNormals[normalOffset + v] = uint2(
                packRecomputedNormal16x2(resolvedN),
                makeRecomputedNormalStateBits(kStreamRecomputeNormalStateFinal, path));
            addRecomputeStat(state, closedFan ? kStreamRecomputeStateFinalLocal : kStreamRecomputeStateWeldFallback);
        } else {
            recomputedNormals[normalOffset + v] = uint2(
                0u,
                makeRecomputedNormalStateBits(kStreamRecomputeNormalStateNone, kStreamRecomputeNormalPathFailed));
            addRecomputeStat(state, kStreamRecomputeStateFailed);
        }
    }
}

// ============================================================================
// Phase 5: Resolve pending welded boundary vertices across clusters
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void streamRecomputeResolveMain(uint3 dispatchID : SV_DispatchThreadID)
{
    uint v = dispatchID.x;
    let state = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.stateBuffer));
    uint vertexEnd = min(state[kStreamRecomputeStateVertexEnd], gPush.maxVertices);
    if (v >= vertexEnd) { return; }

    let recomputedNormals = resolveUniform(ResourceHandle<RWStructuredBuffer<uint2>>(gPush.recomputedNormalsBuffer));
    uint2 entry = recomputedNormals[v];
    if ((entry.y & kStreamRecomputeNormalStateMask) != kStreamRecomputeNormalStatePending) { return; }

    bool absoluteMode = (entry.x & 0x80000000u) != 0u;
    uint weldSlot = entry.x & 0x7fffffffu;
    let weldHash = resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(gPush.weldHashBuffer));
    int3 restSum, skinnedSum;
    loadWeldSums64(weldHash, weldSlot, restSum, skinnedSum);
    float3 importedN = unpackRecomputedNormal15x2(entry.y >> 2u);

    float3 resolvedN;
    if (resolveRecomputedNormal(float3(restSum), float3(skinnedSum), importedN, absoluteMode, resolvedN)) {
        recomputedNormals[v] = uint2(
            packRecomputedNormal16x2(resolvedN),
            makeRecomputedNormalStateBits(kStreamRecomputeNormalStateFinal, kStreamRecomputeNormalPathWelded));
        addRecomputeStat(state, kStreamRecomputeStateWeldResolved);
    } else {
        recomputedNormals[v] = uint2(
            0u,
            makeRecomputedNormalStateBits(kStreamRecomputeNormalStateNone, kStreamRecomputeNormalPathFailed));
        addRecomputeStat(state, kStreamRecomputeStateFailed);
    }
}
