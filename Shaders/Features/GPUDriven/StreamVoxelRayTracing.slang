#language slang 2026
module StreamVoxelRayTracing;

import ShaderCore;
import GPUDriven;
using Metallic;
using Metallic.GPUDriven;

#include "../../Interop/MeshletStreamBLAS.h"

[[vk::push_constant]] ConstantBuffer<StreamVoxelRayBuildPush> gPush;

struct StreamVoxelTLASInstance
{
    float4 transform0;
    float4 transform1;
    float4 transform2;
    uint customIndexMask;
    uint shaderBindingTableFlags;
    uint accelerationStructureReferenceLow;
    uint accelerationStructureReferenceHigh;
};

// ============================================================================
// UE6 Nanite Voxels Phase 4: Procedural AABB BLAS Builder & TLAS Emitter
// ============================================================================
// Phase 0: Generates cluster-local VkAabbPositionsKHR (6 floats / brick) for
//          each 4x4x4 Brick so every StreamVoxelCluster owns one reusable
//          shared Procedural AABB BLAS (zero BLAS rebuild when instances move).
// Phase 1: Emits TLAS instances for static StreamVoxelInstance[].
// Phase 2: Emits TLAS instances for dynamic Assembly far-LOD voxel proxies.
// Phase 3: Publishes StreamVoxelRayGeometry BDA sidecar into blasHeader[40..43]
//          and bumps semanticChangeCount on revision transitions.

void writeVoxelTlasInstance(
    uint dstIndex,
    uint customIndex,
    StreamVoxelInstance inst,
    bool active,
    StructuredBuffer<uint2> clusterBlasAddresses,
    RWStructuredBuffer<StreamVoxelTLASInstance> tlasInstances)
{
    uint2 blasAddr = uint2(0u, 0u);
    uint visibilityMask = 0u;
    if (active && (inst.flags & kStreamVoxelInstFlagVisible) != 0u && inst.clusterIndex < gPush.clusterCount) {
        blasAddr = clusterBlasAddresses[inst.clusterIndex];
        if (blasAddr.x != 0u || blasAddr.y != 0u) {
            visibilityMask = gPush.tlasInstanceMask & 0xffu;
        }
    }

    // VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR (0x1) |
    // VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR (0x8) so RayQuery invokes
    // CANDIDATE_PROCEDURAL_PRIMITIVE for exact 10-step 4x4x4 Brick DDA.
    const uint instanceFlags = 0x1u | 0x8u;

    StreamVoxelTLASInstance output;
    output.transform0 = float4(inst.currWorld0[0], inst.currWorld1[0], inst.currWorld2[0], inst.currWorld3[0]);
    output.transform1 = float4(inst.currWorld0[1], inst.currWorld1[1], inst.currWorld2[1], inst.currWorld3[1]);
    output.transform2 = float4(inst.currWorld0[2], inst.currWorld1[2], inst.currWorld2[2], inst.currWorld3[2]);
    output.customIndexMask = (customIndex & 0x00ffffffu) | (visibilityMask << 24u);
    output.shaderBindingTableFlags = instanceFlags << 24u;
    output.accelerationStructureReferenceLow = blasAddr.x;
    output.accelerationStructureReferenceHigh = blasAddr.y;
    tlasInstances[dstIndex] = output;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void streamVoxelRayBuildMain(
    uint3 groupID : SV_GroupID,
    uint lane : SV_GroupIndex,
    uint3 dispatchID : SV_DispatchThreadID)
{
    if (gPush.phase == 0u) {
        uint clusterIdx = groupID.x;
        if (clusterIdx >= gPush.clusterCount) { return; }
        let clusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.clustersBuffer));
        let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(gPush.bricksBuffer));
        let aabbsOut = resolveUniform(ResourceHandle<RWStructuredBuffer<float>>(gPush.aabbsOutBuffer));

        StreamVoxelCluster cluster = clusters[clusterIdx];
        float voxelSize = max(cluster.voxelSize, 1e-6);
        for (uint localBrick = lane; localBrick < cluster.brickCount; localBrick += 64u) {
            uint brickIdx = cluster.brickOffset + localBrick;
            if (brickIdx >= gPush.brickCount) { break; }
            StreamVoxelBrick rawBrick = bricks[brickIdx];
            uint baseFloat = brickIdx * 6u;
            if ((rawBrick.reverseBrickBitsLo | rawBrick.reverseBrickBitsHi) == 0u) {
                // Inactive AABB primitive (minX = NaN per VK_KHR_acceleration_structure spec).
                float nanVal = asfloat(0x7fc00000u);
                aabbsOut[baseFloat + 0u] = nanVal;
                aabbsOut[baseFloat + 1u] = 0.0;
                aabbsOut[baseFloat + 2u] = 0.0;
                aabbsOut[baseFloat + 3u] = 0.0;
                aabbsOut[baseFloat + 4u] = 0.0;
                aabbsOut[baseFloat + 5u] = 0.0;
                continue;
            }
            DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(rawBrick);
            float3 bMin = float3(brick.startPos) * voxelSize;
            float3 bMax = float3(brick.startPos + int3(brick.brickMax)) * voxelSize;
            aabbsOut[baseFloat + 0u] = bMin.x;
            aabbsOut[baseFloat + 1u] = bMin.y;
            aabbsOut[baseFloat + 2u] = bMin.z;
            aabbsOut[baseFloat + 3u] = bMax.x;
            aabbsOut[baseFloat + 4u] = bMax.y;
            aabbsOut[baseFloat + 5u] = bMax.z;
        }
        return;
    }

    if (gPush.phase == 1u) {
        uint idx = dispatchID.x;
        if (idx >= gPush.staticInstanceCount) { return; }
        let instances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.instancesBuffer));
        let clusterBlasAddresses = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(gPush.clusterBlasAddressesBuffer));
        let tlasInstances = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelTLASInstance>>(gPush.tlasInstancesBuffer));

        uint customIndex = kStreamVoxelRayInstanceIdBit | (idx & kStreamVoxelRayIndexMask);
        writeVoxelTlasInstance(
            gPush.tlasStaticBaseOffset + idx,
            customIndex,
            instances[idx],
            gPush.enabled != 0u,
            clusterBlasAddresses,
            tlasInstances);
        return;
    }

    if (gPush.phase == 2u) {
        uint idx = dispatchID.x;
        if (idx >= gPush.tlasDynamicSlotCount) { return; }
        let clusterBlasAddresses = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(gPush.clusterBlasAddressesBuffer));
        let tlasInstances = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelTLASInstance>>(gPush.tlasInstancesBuffer));

        StreamVoxelInstance inst = (StreamVoxelInstance)0;
        bool active = false;
        if (gPush.enabled != 0u &&
            gPush.dynamicInstancesBuffer != 0xffffffffu &&
            gPush.voxelStatsBuffer != 0xffffffffu) {
            let stats = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelRasterStats>>(gPush.voxelStatsBuffer));
            uint dynCount = min(stats[0].assemblyVoxelProxies, gPush.dynamicInstanceCapacity);
            if (idx < dynCount) {
                let dynInsts = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.dynamicInstancesBuffer));
                inst = dynInsts[idx];
                active = true;
            }
        }
        uint customIndex = kStreamVoxelRayInstanceIdBit | kStreamVoxelRayDynamicBit | (idx & kStreamVoxelRayIndexMask);
        writeVoxelTlasInstance(
            gPush.tlasDynamicBaseOffset + idx,
            customIndex,
            inst,
            active,
            clusterBlasAddresses,
            tlasInstances);
        return;
    }

    if (gPush.phase == 3u) {
        if (dispatchID.x != 0u) { return; }
        if (gPush.blasHeaderBuffer == 0xffffffffu) { return; }
        let blasHeader = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.blasHeaderBuffer));
        uint64_t sidecar = gPush.enabled != 0u ? gPush.sidecarAddress : 0ull;
        blasHeader[METALLIC_STREAM_BLAS_VOXEL_ADDRESS_WORD + 0u] = uint(sidecar);
        blasHeader[METALLIC_STREAM_BLAS_VOXEL_ADDRESS_WORD + 1u] = uint(sidecar >> 32u);
        blasHeader[METALLIC_STREAM_BLAS_VOXEL_ADDRESS_WORD + 2u] = gPush.enabled != 0u ? gPush.staticInstanceCount : 0u;
        blasHeader[METALLIC_STREAM_BLAS_VOXEL_ADDRESS_WORD + 3u] = gPush.enabled != 0u ? gPush.brickCount : 0u;
        if (gPush.bumpSemanticChange != 0u) {
            InterlockedAdd(blasHeader[METALLIC_STREAM_BLAS_SEMANTIC_CHANGE_WORD], 1u);
        }
    }
}
