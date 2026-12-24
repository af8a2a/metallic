#language slang 2026
module StreamPatchSplit;

import ShaderCore;
import GPUDriven;
import VisibilityTessellation;
using Metallic;
using Metallic.GPUDriven;

[[vk::push_constant]] ConstantBuffer<StreamPatchSplitPush> gPush;

// ============================================================================
// UE6 Nanite Adaptive Micropoly Tessellation — Phase 1 GPU Patch Split Queue
// (mirrors UE6 NaniteSplit.usf + NaniteTessellation.ush)
// ============================================================================
// 4-kernel Ping-Pong GPU Compute pipeline:
//   0. Reset        : zeroes StreamPatchSplitStats and indirect arguments.
//   1. Seed         : scans visible stream clusters with tessellation-enabled
//                     materials and seeds root StreamSplitPatch entries into queue 0
//                     (or re-seeds from occludedPatches for Late HZB recovery).
//   2. PrepareLevel : writes DispatchIndirect arguments for current ping-pong
//                     queue and zeroes the output ping-pong counter.
//   3. SplitStep    : evaluates each patch in parallel:
//                     - decodes & skins triangle vertices/normals
//                     - builds Niessner-Loop 2021 Cone-Displaced world AABB
//                     - performs Per-Patch Frustum + Reverse-Z HZB occlusion culling
//                     - splits recursively into 2..4 crack-free dyadic children
//                       or emits a classified StreamVisibleLeafPatch (SW Dice / HW Mesh).

uint resolvePatchMaterialIndex(StreamActiveGroup group)
{
    if ((group.flags & kStreamAssemblyGroupFlagPart) != 0u) {
        return group.materialIndex;
    }
    if (gPush.gpuSceneInstancesBuffer != 0xffffffffu && group.gpuSceneInstanceIndex != 0xffffffffu) {
        let gpuInstances = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(gPush.gpuSceneInstancesBuffer));
        return gpuInstances[group.gpuSceneInstanceIndex].identity.y;
    }
    return group.materialIndex;
}

float3 transformPatchNormalToWorld(StreamActiveGroup group, float3 localN)
{
    float3 w0 = group.world0.xyz;
    float3 w1 = group.world1.xyz;
    float3 w2 = group.world2.xyz;
    float3 c0 = cross(w1, w2);
    float3 c1 = cross(w2, w0);
    float3 c2 = cross(w0, w1);
    float detSign = dot(w0, c0) < 0.0 ? -1.0 : 1.0;
    float3 wn = (c0 * localN.x + c1 * localN.y + c2 * localN.z) * detSign;
    return safeNormalize(wn, float3(0.0, 1.0, 0.0));
}

// ============================================================================
// Phase 0: Reset stats & indirect args
// ============================================================================
[shader("compute")]
[numthreads(1, 1, 1)]
void streamPatchSplitResetMain()
{
    uint flags = gPush.flagsAndSlots & 0xffu;
    let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamPatchSplitStats>>(gPush.statsBuffer));
    let args = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.indirectArgsBuffer));

    if ((flags & kStreamPatchFlagSeedOccluded) != 0u) {
        // 2-Pass Late HZB Recovery: preserve Pass 1 totals & occludedPatches queue count,
        // reset ping-pong / leaf output counters for the Late pass, and prepare indirect Seed args.
        uint occCount = min(stats[0].occludedQueueCount, gPush.occludedCapacity);
        stats[0].lateSeededOccluded = occCount;
        stats[0].lateRecoveredLeaves = 0u;
        stats[0].visibleLeafPatches = 0u;
        stats[0].softwareDiceLeaves = 0u;
        stats[0].hardwareMeshLeaves = 0u;
        stats[0].pingPongCount0 = 0u;
        stats[0].pingPongCount1 = 0u;
        args[0] = (occCount + 63u) / 64u;
        args[1] = 1u;
        args[2] = 1u;
        return;
    }

    stats[0].seededRootPatches = 0u;
    stats[0].candidatePatches = 0u;
    stats[0].frustumCulledPatches = 0u;
    stats[0].hzbOccludedPatches = 0u;
    stats[0].splitInteriorPatches = 0u;
    stats[0].visibleLeafPatches = 0u;
    stats[0].softwareDiceLeaves = 0u;
    stats[0].hardwareMeshLeaves = 0u;
    stats[0].totalDicedTriangles = 0u;
    stats[0].maxDepthReached = 0u;
    stats[0].queueOverflowCount = 0u;
    stats[0].occludedQueueCount = 0u;
    stats[0].pingPongCount0 = 0u;
    stats[0].pingPongCount1 = 0u;
    stats[0].lateSeededOccluded = 0u;
    stats[0].lateRecoveredLeaves = 0u;

    args[0] = 0u;
    args[1] = 1u;
    args[2] = 1u;
}

// ============================================================================
// Phase 1: Seed root patches from visible tessellated clusters (or occluded queue)
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void streamPatchSplitSeedMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex, uint3 dispatchID : SV_DispatchThreadID)
{
    uint flags = gPush.flagsAndSlots & 0xffu;
    let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamPatchSplitStats>>(gPush.statsBuffer));
    let queueOut = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamSplitPatch>>(gPush.queueOutBuffer));

    if ((flags & kStreamPatchFlagSeedOccluded) != 0u) {
        uint idx = dispatchID.x;
        uint occCount = min(stats[0].occludedQueueCount, gPush.occludedCapacity);
        if (idx >= occCount) { return; }
        let occluded = resolveUniform(ResourceHandle<StructuredBuffer<StreamSplitPatch>>(gPush.occludedPatchesBuffer));
        StreamSplitPatch occPatch = occluded[idx];
        uint qIdx = 0u;
        InterlockedAdd(stats[0].pingPongCount0, 1u, qIdx);
        if (qIdx < gPush.queueCapacity) {
            queueOut[qIdx].packedRecordTri = occPatch.packedRecordTri;
            queueOut[qIdx].bary0 = occPatch.bary0;
            queueOut[qIdx].bary1 = occPatch.bary1;
            queueOut[qIdx].bary2 = occPatch.bary2;
        } else {
            InterlockedAdd(stats[0].queueOverflowCount, 1u);
        }
        return;
    }

    // 1 workgroup per visible record index; 64 lanes stride over cluster triangles (up to 128).
    uint recordIndex = groupID.x + groupID.y * 65535u;
    if (recordIndex >= gPush.visibleRecordCapacity) { return; }

    let activeHeaders = resolveUniform(ResourceHandle<StructuredBuffer<StreamActiveHeader>>(gPush.activeHeaderBuffer));
    StreamActiveHeader activeHeader = activeHeaders[0];
    uint activeGroupCount = min(activeHeader.activeGroupCount, activeHeader.activeGroupCapacity);
    uint maxGroupClusters = max(activeHeader.maxActiveGroupClusters, 1u);
    if (recordIndex >= activeGroupCount * maxGroupClusters) { return; }

    let visibleRecords = resolveUniform(ResourceHandle<StructuredBuffer<CompactStreamVisibleRecord>>(gPush.visibleRecordsBuffer));
    VisibleClusterRecord record = unpackStreamVisibleRecord(visibleRecords[recordIndex]);
    uint expectedGroup = recordIndex / maxGroupClusters;
    uint expectedCluster = recordIndex - expectedGroup * maxGroupClusters;
    if (record.dataIndex >= activeGroupCount ||
        record.dataIndex != expectedGroup ||
        record.clusterIndex != expectedCluster) {
        return;
    }

    let activeGroups = resolveUniform(ResourceHandle<StructuredBuffer<StreamActiveGroup>>(gPush.activeGroupsBuffer));
    StreamActiveGroup group = activeGroups[record.dataIndex];
    if (record.clusterIndex >= group.clusterCount ||
        record.clusterIndex >= 32u ||
        ((group.clusterSelectionMask >> record.clusterIndex) & 1u) == 0u) {
        return;
    }

    uint materialIndex = resolvePatchMaterialIndex(group);
    let tessData = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.tessellationBuffer));
    TessMaterial mat = tessMaterial(tessData, materialIndex);
    if (mat.enabled == 0u) { return; }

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
    uint triangleCount = pages[clusterWord + 3u];

    for (uint tri = lane; tri < triangleCount; tri += 64u) {
        StreamSplitPatch rootPatch;
        rootPatch.packedRecordTri = packStreamPatchRecordTri(recordIndex, tri);
        rootPatch.bary0 = 0u;
        rootPatch.bary1 = kStreamPatchBaryMax;
        rootPatch.bary2 = kStreamPatchBaryMax << 16u;
        uint qIdx = 0u;
        InterlockedAdd(stats[0].pingPongCount0, 1u, qIdx);
        if (qIdx < gPush.queueCapacity) {
            queueOut[qIdx].packedRecordTri = rootPatch.packedRecordTri;
            queueOut[qIdx].bary0 = rootPatch.bary0;
            queueOut[qIdx].bary1 = rootPatch.bary1;
            queueOut[qIdx].bary2 = rootPatch.bary2;
        } else {
            InterlockedAdd(stats[0].queueOverflowCount, 1u);
        }
        InterlockedAdd(stats[0].seededRootPatches, 1u);
    }
}

// ============================================================================
// Phase 2: Prepare DispatchIndirect args for current ping-pong level
// ============================================================================
[shader("compute")]
[numthreads(1, 1, 1)]
void streamPatchSplitPrepareLevelMain()
{
    uint inSlot = (gPush.flagsAndSlots >> 8u) & 1u;
    let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamPatchSplitStats>>(gPush.statsBuffer));
    uint inCount = inSlot == 0u ? stats[0].pingPongCount0 : stats[0].pingPongCount1;
    uint clamped = min(inCount, gPush.queueCapacity);

    // Zero the output ping-pong counter for this level before SplitStep writes to it.
    if (inSlot == 0u) {
        stats[0].pingPongCount1 = 0u;
    } else {
        stats[0].pingPongCount0 = 0u;
    }

    let args = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.indirectArgsBuffer));
    args[0] = (clamped + 63u) / 64u;
    args[1] = 1u;
    args[2] = 1u;
}

// ============================================================================
// Phase 3: Recursive Patch Split + Cone Displacement Bounds + Frustum/HZB Cull
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void streamPatchSplitStepMain(uint3 dispatchID : SV_DispatchThreadID)
{
    uint idx = dispatchID.x;
    uint flags = gPush.flagsAndSlots & 0xffu;
    uint inSlot = (gPush.flagsAndSlots >> 8u) & 1u;
    uint outSlot = inSlot ^ 1u;

    let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamPatchSplitStats>>(gPush.statsBuffer));
    uint inCount = min(inSlot == 0u ? stats[0].pingPongCount0 : stats[0].pingPongCount1, gPush.queueCapacity);
    if (idx >= inCount) { return; }

    InterlockedAdd(stats[0].candidatePatches, 1u);

    let queueIn = resolveUniform(ResourceHandle<StructuredBuffer<StreamSplitPatch>>(gPush.queueInBuffer));
    StreamSplitPatch patch = queueIn[idx];
    uint recordIndex = unpackStreamPatchRecord(patch.packedRecordTri);
    uint triIndex = unpackStreamPatchTri(patch.packedRecordTri);

    let visibleRecords = resolveUniform(ResourceHandle<StructuredBuffer<CompactStreamVisibleRecord>>(gPush.visibleRecordsBuffer));
    let activeGroups = resolveUniform(ResourceHandle<StructuredBuffer<StreamActiveGroup>>(gPush.activeGroupsBuffer));
    let pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.pageBuffer));
    let pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(gPush.pageTableBuffer));
    let streamParams = resolveUniform(ResourceHandle<ByteAddressBuffer>(gPush.streamParamsBuffer));

    VisibleClusterRecord record;
    float3 a, b, c;
    StreamTriangleDecodeContext ctx;
    if (!decodeStreamTriangle(recordIndex, triIndex, visibleRecords, activeGroups,
            pages, pageTable, streamPageWordCount(streamParams), record, a, b, c, ctx)) {
        return;
    }
    StreamActiveGroup group = activeGroups[record.dataIndex];
    uint materialIndex = resolvePatchMaterialIndex(group);

    let tessData = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.tessellationBuffer));
    TessMaterial mat = tessMaterial(tessData, materialIndex);
    if (mat.enabled == 0u) { return; }

    // Decode authored vertex normals (or fall back to geometric face normal).
    float3 faceN = safeNormalize(cross(b - a, c - a), float3(0.0, 1.0, 0.0));
    float3 localNormals[3] = {faceN, faceN, faceN};
    uint normalFormat = pages[ctx.page + 21u];
    uint normalOffsetBytes = pages[ctx.page + 16u];
    if ((ctx.flags & kStreamPayloadAttrNormal) != 0u && streamNormalStride(normalFormat) != 0u) {
        localNormals[0] = streamLoadNormal(pages, ctx.page, normalOffsetBytes, ctx.vertices.x, normalFormat);
        localNormals[1] = streamLoadNormal(pages, ctx.page, normalOffsetBytes, ctx.vertices.y, normalFormat);
        localNormals[2] = streamLoadNormal(pages, ctx.page, normalOffsetBytes, ctx.vertices.z, normalFormat);
    }

    // Apply pipeline-native StreamSkinning (LBS/DQS + Wind) when active on this instance.
    if (gPush.skinInstancesBuffer != 0xffffffffu && (group.flags & kStreamAssemblyGroupFlagPart) == 0u) {
        StreamSkinningInstanceHeader skinHeader =
            loadStreamSkinInstance(gPush.skinInstancesBuffer, group.gpuSceneInstanceIndex);
        if ((skinHeader.flags & kStreamSkinFlagEnabled) != 0u) {
            StreamSkinningHandles skinHandles;
            skinHandles.instancesBuffer = gPush.skinInstancesBuffer;
            skinHandles.bonesBuffer = gPush.skinBonesBuffer;
            skinHandles.weightsBuffer = gPush.skinWeightsBuffer;
            skinHandles.pageTableBuffer = gPush.skinPageTableBuffer;
            float3 defP, defN, defT;
            deformStreamLocalVertex(skinHandles, skinHeader, group.pageIndex, ctx.vertices.x, false,
                a, localNormals[0], float3(1.0, 0.0, 0.0), true, defP, defN, defT);
            a = defP; localNormals[0] = defN;
            deformStreamLocalVertex(skinHandles, skinHeader, group.pageIndex, ctx.vertices.y, false,
                b, localNormals[1], float3(1.0, 0.0, 0.0), true, defP, defN, defT);
            b = defP; localNormals[1] = defN;
            deformStreamLocalVertex(skinHandles, skinHeader, group.pageIndex, ctx.vertices.z, false,
                c, localNormals[2], float3(1.0, 0.0, 0.0), true, defP, defN, defT);
            c = defP; localNormals[2] = defN;
        }
    }

    float3 worldSrc[3];
    worldSrc[0] = group.world0.xyz * a.x + group.world1.xyz * a.y + group.world2.xyz * a.z + group.world3.xyz;
    worldSrc[1] = group.world0.xyz * b.x + group.world1.xyz * b.y + group.world2.xyz * b.z + group.world3.xyz;
    worldSrc[2] = group.world0.xyz * c.x + group.world1.xyz * c.y + group.world2.xyz * c.z + group.world3.xyz;

    float3 worldNrmSrc[3];
    worldNrmSrc[0] = transformPatchNormalToWorld(group, localNormals[0]);
    worldNrmSrc[1] = transformPatchNormalToWorld(group, localNormals[1]);
    worldNrmSrc[2] = transformPatchNormalToWorld(group, localNormals[2]);

    uint3 patchBary = uint3(patch.bary0, patch.bary1, patch.bary2);
    float3 patchCorners[3];
    float3 patchNormals[3];
    float3 boundsMin = float3(1e30, 1e30, 1e30);
    float3 boundsMax = float3(-1e30, -1e30, -1e30);
    float3 avgNormal = float3(0.0, 0.0, 0.0);

    [unroll]
    for (uint i = 0u; i < 3u; ++i) {
        float3 b3 = unpackStreamPatchBary(patchBary[i]);
        patchCorners[i] = evalStreamPatchCorner(patchBary[i], worldSrc);
        boundsMin = min(boundsMin, patchCorners[i]);
        boundsMax = max(boundsMax, patchCorners[i]);

        patchNormals[i] = safeNormalize(
            worldNrmSrc[0] * b3.x + worldNrmSrc[1] * b3.y + worldNrmSrc[2] * b3.z,
            worldNrmSrc[0]);
        avgNormal += patchNormals[i];
    }
    avgNormal = safeNormalize(avgNormal, patchNormals[0]);

    // Expand patch world AABB tightly via Niessner & Loop 2021 Cone Displacement Bounds.
    if ((flags & kStreamPatchFlagConeBounds) != 0u && mat.magnitude != 0.0) {
        float coneCos = min(dot(avgNormal, patchNormals[0]),
            min(dot(avgNormal, patchNormals[1]), dot(avgNormal, patchNormals[2])));
        float d0 = -mat.centre * mat.magnitude;
        float d1 = (1.0 - mat.centre) * mat.magnitude;
        float dispMin = min(d0, d1);
        float dispMax = max(d0, d1);
        streamPatchDisplaceBounds(avgNormal, coneCos, dispMin, dispMax, boundsMin, boundsMax);
    }

    let views = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(gPush.viewConstantsBuffer));
    ViewConstants vc = views[0];
    uint width = gPush.widthAndHeight & 0xffffu;
    uint height = gPush.widthAndHeight >> 16u;
    uint hzbMipCount = gPush.hzbMipAndLevel & 0xffu;
    uint level = (gPush.hzbMipAndLevel >> 8u) & 0xffu;
    uint maxSplitDepth = (gPush.hzbMipAndLevel >> 16u) & 0xffu;
    uint maxFactor = max((gPush.hzbMipAndLevel >> 24u) & 0xffu, 1u);
    float targetEdgePx = max(float(gPush.packedParams & 0xffffu) / 256.0, 0.25);
    float swMaxPatchPx = max(float(gPush.packedParams >> 16u) / 16.0, 1.0);

    bool frustumCulled = false;
    bool hzbOccluded = false;
    float maxScreenExtentPx = 0.0;
    streamPatchCullWorldAABB(
        boundsMin, boundsMax, vc, width, height,
        gPush.hzbBuffer, hzbMipCount,
        (flags & kStreamPatchFlagFrustumCull) != 0u,
        (flags & kStreamPatchFlagHzbCull) != 0u,
        frustumCulled, hzbOccluded, maxScreenExtentPx);

    if (frustumCulled) {
        InterlockedAdd(stats[0].frustumCulledPatches, 1u);
        return;
    }
    if (hzbOccluded) {
        InterlockedAdd(stats[0].hzbOccludedPatches, 1u);
        if ((flags & kStreamPatchFlagRecordOccluded) != 0u && gPush.occludedPatchesBuffer != 0xffffffffu) {
            uint occSlot = 0u;
            InterlockedAdd(stats[0].occludedQueueCount, 1u, occSlot);
            if (occSlot < gPush.occludedCapacity) {
                let occluded = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamSplitPatch>>(gPush.occludedPatchesBuffer));
                occluded[occSlot].packedRecordTri = patch.packedRecordTri;
                occluded[occSlot].bary0 = patch.bary0;
                occluded[occSlot].bary1 = patch.bary1;
                occluded[occSlot].bary2 = patch.bary2;
            }
        }
        return;
    }

    // Evaluate per-edge screen-space tessellation factors (symmetric per edge).
    float3 eye = vc.current.eye.xyz;
    float3 forward = vc.currentBasis.forward.xyz;
    bool ortho = vc.currentBasis.upHalfFov.w > 0.5;
    float pixelScale = vc.current.viewport.z / max(2.0 * length(vc.currentBasis.upHalfFov.xyz), 1e-4);
    float nearPlane = max(vc.current.clipOrtho.x, 1e-4);

    uint3 edgeRates;
    uint splitMask = 0u;
    [unroll]
    for (uint e = 0u; e < 3u; ++e) {
        uint eNext = (e + 1u) % 3u;
        uint rate = tessEdgeRate(
            patchCorners[e], patchCorners[eNext],
            eye, forward, pixelScale, nearPlane, ortho, targetEdgePx, maxFactor + 1u);
        edgeRates[e] = min(rate, maxFactor);
        if (rate > maxFactor) {
            // Guard against subdividing past 15-bit dyadic resolution.
            uint bA = patchBary[e];
            uint bB = patchBary[eNext];
            int du = abs(int(bA & 0xffffu) - int(bB & 0xffffu));
            int dv = abs(int(bA >> 16u) - int(bB >> 16u));
            if (max(du, dv) >= 2) {
                splitMask |= (1u << e);
            }
        }
    }

    if (level < maxSplitDepth && splitMask != 0u) {
        uint3 children[4];
        uint childCount = splitStreamPatchChildren(patchBary, splitMask, children);
        let queueOut = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamSplitPatch>>(gPush.queueOutBuffer));
        for (uint ci = 0u; ci < childCount; ++ci) {
            StreamSplitPatch child;
            child.packedRecordTri = patch.packedRecordTri;
            child.bary0 = children[ci].x;
            child.bary1 = children[ci].y;
            child.bary2 = children[ci].z;
            uint qIdx = 0u;
            if (outSlot == 0u) {
                InterlockedAdd(stats[0].pingPongCount0, 1u, qIdx);
            } else {
                InterlockedAdd(stats[0].pingPongCount1, 1u, qIdx);
            }
            if (qIdx < gPush.queueCapacity) {
                queueOut[qIdx].packedRecordTri = child.packedRecordTri;
                queueOut[qIdx].bary0 = child.bary0;
                queueOut[qIdx].bary1 = child.bary1;
                queueOut[qIdx].bary2 = child.bary2;
            } else {
                InterlockedAdd(stats[0].queueOverflowCount, 1u);
            }
        }
        InterlockedAdd(stats[0].splitInteriorPatches, 1u);
        return;
    }

    // Surviving leaf patch: query exact diced triangle count and classify SW Micropoly Dice vs HW Mesh.
    uint4 pattern = tessPattern(tessData, clamp(edgeRates, 1u, 8u));
    uint dicedTris = pattern.w;
    bool routeSwDice = (maxScreenExtentPx <= swMaxPatchPx);

    uint leafSlot = 0u;
    InterlockedAdd(stats[0].visibleLeafPatches, 1u, leafSlot);
    InterlockedAdd(stats[0].totalDicedTriangles, dicedTris);
    InterlockedMax(stats[0].maxDepthReached, level);
    if ((flags & kStreamPatchFlagSeedOccluded) != 0u) {
        InterlockedAdd(stats[0].lateRecoveredLeaves, 1u);
    }
    if (routeSwDice) {
        InterlockedAdd(stats[0].softwareDiceLeaves, 1u);
    } else {
        InterlockedAdd(stats[0].hardwareMeshLeaves, 1u);
    }

    if (leafSlot < gPush.leafCapacity) {
        uint packedRatesAndFlags =
            ((edgeRates.x & 0xfu) << 0u) |
            ((edgeRates.y & 0xfu) << 4u) |
            ((edgeRates.z & 0xfu) << 8u) |
            ((level & 0xfu) << 12u) |
            (routeSwDice ? kStreamPatchLeafFlagSwDice : 0u) |
            ((materialIndex & 0x7fffu) << 17u);
        uint extentQ = min(uint(round(clamp(maxScreenExtentPx, 0.0, 4095.0) * 16.0)), 65535u);
        uint packedMeta = extentQ | ((dicedTris & 0xffffu) << 16u);

        let visibleLeaves = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVisibleLeafPatch>>(gPush.visibleLeavesBuffer));
        visibleLeaves[leafSlot].packedRecordTri = patch.packedRecordTri;
        visibleLeaves[leafSlot].bary0 = patch.bary0;
        visibleLeaves[leafSlot].bary1 = patch.bary1;
        visibleLeaves[leafSlot].bary2 = patch.bary2;
        visibleLeaves[leafSlot].packedRatesAndFlags = packedRatesAndFlags;
        visibleLeaves[leafSlot].packedMeta = packedMeta;
    } else {
        InterlockedAdd(stats[0].queueOverflowCount, 1u);
    }
}
