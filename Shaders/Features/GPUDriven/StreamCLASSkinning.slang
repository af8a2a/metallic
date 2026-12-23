#language slang 2026
module StreamCLASSkinning;

import ShaderCore;
import GPUDriven;
import Features.GPUDriven.GPUDrivenStreamAsset;
using Metallic;
using Metallic.GPUDriven;

#include "../../Interop/StreamCLASSkinning.h"
#include "../../Interop/MeshletStreamBLAS.h"
#include "../../Interop/ClusterAccelerationStructure.h"

[[vk::push_constant]] ConstantBuffer<StreamCLASSkinningPush> gPush;

void hashWord(inout uint2 hash, uint word)
{
    hash.x = (hash.x ^ word) * 16777619u;
    hash.y = (hash.y + word + 0x9e3779b9u) * 2246822519u;
}

// Phase 0 (emit=false) counts resident clusters/vertices for each active skinned instance.
// Phase 2 (emit=true) emits StreamCLASSkinningClusterJob entries for admitted instances.
void walkSkinnedInstance(StreamCLASSkinningParameters p, uint instanceIndex, bool emit)
{
    let states = (StreamCLASSkinningInstanceState*)p.instanceStates;
    StreamCLASSkinningInstanceState state = (StreamCLASSkinningInstanceState)0;
    if (emit) {
        state = states[instanceIndex];
        if (state.status != 1u) { return; }
    } else {
        states[instanceIndex] = state;
    }
    if (p.enabled == 0u || p.geometry.streamInstances == 0u) { return; }

    let instance = ((GPUDrivenStreamAssetInstance*)p.geometry.streamInstances)[instanceIndex];
    if (instance.visible == 0u) { return; }

    StreamSkinningInstanceHeader skinHeader = loadStreamSkinInstanceBDA(
        p.geometry.skinInstances, p.geometry.instanceCount, instance.gpuSceneInstanceIndex);
    if ((skinHeader.flags & kStreamSkinFlagEnabled) == 0u) { return; }

    let params = *((GPUDrivenStreamAssetParams*)p.streamParams);
    let primitive = ((GPUDrivenStreamAssetPrimitive*)p.primitives)[instance.primitiveIndex];
    let representationState = (uint*)p.representationState;
    uint selected = representationState[streamRTInstanceBase(params, instanceIndex) + 2u];
    GPUDrivenStreamAssetInstanceBLAS representation = (GPUDrivenStreamAssetInstanceBLAS)0;
    if (selected != 0xffffffffu) {
        representation = ((GPUDrivenStreamAssetInstanceBLAS*)p.representations)[selected];
    }
    bool dynamic = selected != 0xffffffffu && streamBlasDynamicReady(representation);
    uint groupCount = dynamic ? representation.groupCount : primitive.fallbackGroupCount;

    let pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(p.pageDescriptor));
    let pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(p.pageTableDescriptor));
    uint pageWordCount = params.pageBufferBytes / 4u;

    uint clusterTotal = 0u;
    uint vertexTotal = 0u;
    uint2 hash = uint2(2166136261u, 0x243f6a88u);
    hashWord(hash, p.geometry.revisionLow);
    hashWord(hash, p.geometry.revisionHigh);
    hashWord(hash, skinHeader.flags);
    hashWord(hash, skinHeader.currBoneOffset);
    hashWord(hash, asuint(skinHeader.windPhase));
    hashWord(hash, asuint(skinHeader.windStrength));

    for (uint groupIndex = 0u; groupIndex < groupCount; ++groupIndex) {
        uint pageIndex, mask, clusterCount;
        if (dynamic) {
            uint4 group = ((uint4*)p.representationGroups)[representation.firstGroup + groupIndex];
            pageIndex = group.x;
            mask = group.y;
            clusterCount = group.z;
        } else {
            let group = ((GPUDrivenStreamAssetGroup*)p.groups)[primitive.fallbackGroupOffset + groupIndex];
            pageIndex = group.pageIndex;
            clusterCount = group.clusterCount;
            mask = clusterCount == 32u ? 0xffffffffu : (1u << clusterCount) - 1u;
        }

        uint2 entry = pageTable[pageIndex];
        uint entryState = entry.x & kStreamPageTableStateMask;
        if (entryState != kStreamPageTableStateResident && entryState != kStreamPageTableStateLockedFallback) {
            state.status = 3u;
            break;
        }
        uint pageWord = (entry.x & kStreamPageTableDeviceOffsetMask) / 4u;
        if (pageWord > pageWordCount || pageWordCount - pageWord < 28u) {
            state.status = 3u;
            break;
        }
        uint pageBytes = pages[pageWord + 12u];
        uint clustersOffset = pages[pageWord + 9u];
        if (pageBytes < 112u || pageBytes / 4u > pageWordCount - pageWord || clustersOffset > pageBytes) {
            state.status = 3u;
            break;
        }
        hashWord(hash, pageIndex);
        hashWord(hash, mask);

        for (uint cluster = 0u; cluster < clusterCount; ++cluster) {
            if ((mask & (1u << cluster)) == 0u) { continue; }
            uint clusterWord = pageWord + clustersOffset / 4u + cluster * 24u;
            uint vOff = pages[clusterWord + 0u];
            uint vCount = pages[clusterWord + 1u];
            uint tCount = pages[clusterWord + 3u];
            if (vCount == 0u || tCount == 0u) { continue; }

            if (clusterTotal >= p.geometry.maxClusters ||
                vCount > p.geometry.maxVertices - min(vertexTotal, p.geometry.maxVertices)) {
                state.status = 2u;
                break;
            }
            if (emit) {
                StreamCLASSkinningClusterJob job;
                job.instanceIndex = instanceIndex;
                job.pageIndex = pageIndex;
                job.localCluster = cluster;
                job.vertexOffset = state.firstVertex + vertexTotal;
                job.vertexCount = vCount;
                job.triangleCount = tCount;
                job.pageVertexOffset = vOff;
                // Preserve exact static CLAS clusterId namespace so StreamRayGeometry & Lumen HWRT
                // decode attributes/UVs/page indices from immutable pageBuffer_ with zero remapping!
                job.clusterId = pageIndex * METALLIC_STREAM_CLAS_CLUSTER_STRIDE + cluster;
                ((StreamCLASSkinningClusterJob*)p.clusterJobs)[state.firstCluster + clusterTotal] = job;
            }
            ++clusterTotal;
            vertexTotal += vCount;
        }
        if (state.status > 1u) { break; }
    }

    if (!emit) {
        state.clusterCount = clusterTotal;
        state.vertexCount = vertexTotal;
        state.hash0 = hash.x;
        state.hash1 = hash.y;
        states[instanceIndex] = state;
    }
}

void prefixSkinnedInstances(StreamCLASSkinningParameters p)
{
    uint clusterCursor = 0u;
    uint vertexCursor = 0u;
    uint buildCount = 0u;
    uint rejectedCount = 0u;
    let states = (StreamCLASSkinningInstanceState*)p.instanceStates;
    for (uint i = 0u; i < p.geometry.streamInstanceCount; ++i) {
        StreamCLASSkinningInstanceState state = states[i];
        if (state.status == 0u && state.clusterCount > 0u && state.vertexCount > 0u) {
            if (state.clusterCount <= p.geometry.maxClusters - clusterCursor &&
                state.vertexCount <= p.geometry.maxVertices - vertexCursor) {
                state.status = 1u;
                state.firstCluster = clusterCursor;
                state.firstVertex = vertexCursor;
                state.buildIndex = buildCount++;
                clusterCursor += state.clusterCount;
                vertexCursor += state.vertexCount;
            } else {
                state.status = 2u;
            }
        }
        if (state.status == 2u || state.status == 3u) {
            ++rejectedCount;
        }
        states[i] = state;
    }
    let counts = (uint*)p.counts;
    counts[0] = clusterCursor;
    counts[1] = buildCount;
    counts[2] = vertexCursor;
    counts[3] = rejectedCount;
}

// Phase 3: Deform all vertices of one skinned cluster from immutable pageBuffer_
// into tightly-packed float3 deformedVertices and write its indirect CLAS build info.
void skinClusterAndEmitClasInfo(StreamCLASSkinningParameters p, uint jobIndex, uint lane)
{
    if (jobIndex >= ((uint*)p.counts)[0]) { return; }
    let job = ((StreamCLASSkinningClusterJob*)p.clusterJobs)[jobIndex];
    let instance = ((GPUDrivenStreamAssetInstance*)p.geometry.streamInstances)[job.instanceIndex];
    StreamSkinningInstanceHeader skinHeader = loadStreamSkinInstanceBDA(
        p.geometry.skinInstances, p.geometry.instanceCount, instance.gpuSceneInstanceIndex);

    let pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(p.pageDescriptor));
    let pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(p.pageTableDescriptor));
    uint2 entry = pageTable[job.pageIndex];
    uint pageDeviceOffset = entry.x & kStreamPageTableDeviceOffsetMask;
    uint pageWord = pageDeviceOffset / 4u;
    uint clustersOffset = pages[pageWord + 9u];
    uint positionsOffset = pages[pageWord + 10u];
    uint trianglesOffset = pages[pageWord + 11u];
    uint positionFormat = pages[pageWord + 20u];
    uint posStrideWords = positionFormat == 4u ? 3u : 4u;

    uint posBaseWord = pageWord + positionsOffset / 4u + job.pageVertexOffset * posStrideWords;
    let outVerts = (float*)p.deformedVertices;
    for (uint v = lane; v < job.vertexCount; v += 64u) {
        uint w = posBaseWord + v * posStrideWords;
        float3 restPos = float3(asfloat(pages[w + 0u]), asfloat(pages[w + 1u]), asfloat(pages[w + 2u]));
        float3 deformedPos = deformStreamLocalPositionBDA(
            p.geometry.skinBones, p.geometry.boneCount,
            p.geometry.skinWeights, p.geometry.weightCount,
            p.geometry.skinPageTable, p.geometry.pageCount,
            skinHeader, job.pageIndex, job.pageVertexOffset + v, false, restPos);
        uint outIdx = (job.vertexOffset + v) * 3u;
        outVerts[outIdx + 0u] = deformedPos.x;
        outVerts[outIdx + 1u] = deformedPos.y;
        outVerts[outIdx + 2u] = deformedPos.z;
    }

    if (lane == 0u) {
        uint clusterWord = pageWord + clustersOffset / 4u + job.localCluster * 24u;
        uint triangleOffsetBytes = pages[clusterWord + 2u];
        ClusterAccelerationStructureTriangleIndirectBuildInfo info =
            (ClusterAccelerationStructureTriangleIndirectBuildInfo)0;
        info.clusterId = job.clusterId;
        info.countsAndIndexType = METALLIC_CLAS_PACK_COUNTS(
            job.triangleCount, job.vertexCount, 0u, METALLIC_CLAS_INDEX_UINT8);
        // Leave geometry flags 0 so TLAS instance opacity flags govern opaque vs alpha-masked foliage.
        info.geometryIndexAndFlags = 0u;
        info.indexAndVertexStrides = METALLIC_CLAS_PACK_STRIDES(1u, 12u);
        info.indexBufferAddress = p.pagesAddress + uint64_t(pageDeviceOffset) +
            uint64_t(trianglesOffset) + uint64_t(triangleOffsetBytes);
        info.vertexBufferAddress = p.deformedVertices + uint64_t(job.vertexOffset) * 12u;
        ((ClusterAccelerationStructureTriangleIndirectBuildInfo*)p.clasBuildInfos)[jobIndex] = info;
    }
}

void emitSkinnedBlasBuildInfo(StreamCLASSkinningParameters p, uint instanceIndex)
{
    let state = ((StreamCLASSkinningInstanceState*)p.instanceStates)[instanceIndex];
    if (state.status != 1u) { return; }
    uint64_t addr = p.clasAddresses + uint64_t(state.firstCluster) * 8u;
    ((uint4*)p.blasBuildInfos)[state.buildIndex] = uint4(state.clusterCount, 8u, uint(addr), uint(addr >> 32u));
}

void publishSkinnedInstance(StreamCLASSkinningParameters p, uint instanceIndex)
{
    let state = ((StreamCLASSkinningInstanceState*)p.instanceStates)[instanceIndex];
    if (p.enabled != 0u && state.status == 1u) {
        uint64_t blasAddr = ((uint64_t*)p.blasAddresses)[state.buildIndex];
        let tlasInstances = (GPUDrivenStreamAssetTLASInstance*)p.tlasInstances;
        tlasInstances[instanceIndex].accelerationStructureReferenceLow = uint(blasAddr);
        tlasInstances[instanceIndex].accelerationStructureReferenceHigh = uint(blasAddr >> 32u);
    }

    let history = (uint4*)p.history;
    uint4 previous = p.initializeHistory != 0u ? uint4(0u) : history[instanceIndex];
    uint4 current = (p.enabled != 0u && state.status == 1u)
        ? uint4(state.hash0, state.hash1, state.clusterCount, 1u)
        : uint4(0u);
    if (any(previous != current)) {
        InterlockedAdd(((uint*)p.blasHeader)[METALLIC_STREAM_BLAS_SEMANTIC_CHANGE_WORD], 1u);
    }
    history[instanceIndex] = current;

    if (instanceIndex == 0u) {
        let header = (uint*)p.blasHeader;
        uint builtClusters = p.enabled != 0u ? ((uint*)p.counts)[0] : 0u;
        uint builtInstances = p.enabled != 0u ? ((uint*)p.counts)[1] : 0u;
        uint64_t sidecar = (p.enabled != 0u && builtClusters > 0u) ? gPush.parameters : uint64_t(0u);
        header[METALLIC_STREAM_BLAS_SKIN_ADDRESS_WORD + 0u] = uint(sidecar);
        header[METALLIC_STREAM_BLAS_SKIN_ADDRESS_WORD + 1u] = uint(sidecar >> 32u);
        header[METALLIC_STREAM_BLAS_SKIN_ADDRESS_WORD + 2u] = builtClusters;
        header[METALLIC_STREAM_BLAS_SKIN_ADDRESS_WORD + 3u] = builtInstances;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void streamClasSkinningMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    let p = *((StreamCLASSkinningParameters*)gPush.parameters);
    uint index = group.x + group.y * 65535u;
    if (gPush.phase == 0u || gPush.phase == 2u) {
        if (lane == 0u && index < p.geometry.streamInstanceCount) {
            walkSkinnedInstance(p, index, gPush.phase == 2u);
        }
    } else if (gPush.phase == 1u) {
        if (lane == 0u) { prefixSkinnedInstances(p); }
    } else if (gPush.phase == 3u) {
        skinClusterAndEmitClasInfo(p, index, lane);
    } else if (index * 64u + lane < p.geometry.streamInstanceCount) {
        if (gPush.phase == 4u) {
            emitSkinnedBlasBuildInfo(p, index * 64u + lane);
        } else if (gPush.phase == 5u) {
            publishSkinnedInstance(p, index * 64u + lane);
        }
    }
}
