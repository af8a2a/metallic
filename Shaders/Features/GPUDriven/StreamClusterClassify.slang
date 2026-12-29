#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;
import GPUDriven;
using Metallic.GPUDriven;

// Classification consumes only the prevalidated geometry addresses, group index,
// and frame ViewConstants handle. Camera comes from ViewConstants; world matrix
// comes from activeGroupBuffer[groupIndex].
public struct StreamClassifyDesc
{
    public uint groupIndex;
    public uint positionWord;
    public uint triangleBaseByte;
    public uint packedCounts;
    public uint viewConstantsBuffer;
};
public groupshared StreamClassifyDesc g_StreamClassify;

uint3 streamClassifyTriangle(uint triangleBaseByte, uint vertexCount, uint triangle, StructuredBuffer<uint> pages)
{
    uint address = triangleBaseByte + triangle * 3u;
    uint3 indices = uint3(readPageByte(pages, address), readPageByte(pages, address + 1u), readPageByte(pages, address + 2u));
    // Retain the existing malformed-index fallback in the stream HW decoder.
    // Classification bounds are symmetric in triangle winding, so reflected
    // instances do not need a winding swap here.
    return uint3(indices.x < vertexCount ? indices.x : 0u,
        indices.y < vertexCount ? indices.y : 0u, indices.z < vertexCount ? indices.z : 0u);
}

void classifyStreamCluster(uint3 group, uint lane, GPUDrivenStreamAssetPush push, bool checkHardware)
{
    RWStructuredBuffer<uint> handle =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.hybridClusterBuffer));
    RWStructuredBuffer<uint> bins = handle;
    uint work = hybridFlatGroup(group);
    if (work >= bins[0]) { return; }
    uint item = hybridStreamClassifyBase(work);
    uint candidate = bins[item];
    uint record = bins[hybridCandidateBase(bins[kHybridBinCapacityWord]) + candidate * 2u];
    uint maxGroupClusters = bins[kHybridBinMaxGroupClustersWord];
    StructuredBuffer<GPUDrivenStreamAssetRasterBindings> raster =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
    uint classificationFlags = raster[0].classificationFlags;
    // P1 cull guarantees every queued item is eligible for exact classification.
    // Only the P0 comparison entry retains the dependent bindings/instance loads.
    if (checkHardware) {
        uint resolvedFlags = 0u;
        bool needsCoverage = false;
        if (raster[0].gpuSceneInstanceBuffer != 0xffffffffu) {
            StructuredBuffer<GPUDrivenStreamAssetActiveGroup> groups = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
            GPUDrivenStreamAssetActiveGroup activeGrp = groups[record / maxGroupClusters];
            if ((activeGrp.flags & (kStreamAssemblyGroupFlagPart | kStreamAssemblyGroupFlagHasMatFlags)) ==
                (kStreamAssemblyGroupFlagPart | kStreamAssemblyGroupFlagHasMatFlags)) {
                resolvedFlags = resolveStreamGroupInstanceFlags(activeGrp.flags, 0u);
            } else {
                StructuredBuffer<GPUDrivenPreviewInstance> instances = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(raster[0].gpuSceneInstanceBuffer));
                resolvedFlags = resolveStreamGroupInstanceFlags(activeGrp.flags, instances[activeGrp.gpuSceneInstanceIndex].identity.w);
            }
            needsCoverage = (resolvedFlags & kInstanceAlphaCoverage) != 0u;
        }
        if (raster[0].tessellationBuffer != 0xffffffffu || needsCoverage) {
            if (lane == 0u) {
                hybridClassifyCluster(bins, resolveStreamHardwareBin(resolvedFlags, classificationFlags), record, candidate);
            }
            return;
        }
    }
    if (lane == 0u) {
        g_StreamClassify.groupIndex = record / maxGroupClusters;
        g_StreamClassify.positionWord = bins[item + 1u];
        g_StreamClassify.triangleBaseByte = bins[item + 3u];
        g_StreamClassify.packedCounts = bins[item + 2u];
        g_StreamClassify.viewConstantsBuffer = raster[0].viewConstantsBuffer;
        g_StreamBinHardware = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    float2 viewport = float2(bins[kHybridBinWidthWord], bins[kHybridBinHeightWord]);
    uint packedCounts = g_StreamClassify.packedCounts;
    uint vertexCount = packedCounts & 0xffffu;
    uint triangleCount = (packedCounts >> 16u) & 0x7fffu;
    uint positionStrideWords = (packedCounts & 0x80000000u) != 0u ? 3u : 4u;
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> groups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    StructuredBuffer<ViewConstants> views =
        resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(g_StreamClassify.viewConstantsBuffer));
    ViewConstants view = views[0];
    uint groupIndex = g_StreamClassify.groupIndex;
    float3 w0 = groups[groupIndex].world0.xyz;
    float3 w1 = groups[groupIndex].world1.xyz;
    float3 w2 = groups[groupIndex].world2.xyz;
    float3 w3 = groups[groupIndex].world3.xyz;
    uint positionWord = g_StreamClassify.positionWord;
    bool isAssemblyPart = (groups[groupIndex].flags & kStreamAssemblyGroupFlagPart) != 0u;
    StreamSkinningHandles skinHandles = loadStreamRasterSkinHandles(push);
    StreamSkinningInstanceHeader skinHeader = isAssemblyPart
        ? (StreamSkinningInstanceHeader)0
        : loadStreamSkinInstance(skinHandles.instancesBuffer, groups[groupIndex].gpuSceneInstanceIndex);
    bool isSkinned = (skinHeader.flags & kStreamSkinFlagEnabled) != 0u;
    uint skinPageIndex = 0u;
    uint skinVertexOffset = 0u;
    if (isSkinned) {
        skinPageIndex = groups[groupIndex].pageIndex;
        StructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer));
        uint pageWord = streamPageDeviceOffset(pageTable[skinPageIndex]) / 4u;
        uint clusterOffsetBytes = pages[pageWord + 9u];
        uint clusterIndex = record - groupIndex * maxGroupClusters;
        skinVertexOffset = pages[pageWord + clusterOffsetBytes / 4u + clusterIndex * kPayloadClusterWords];
    }
    for (uint v = lane; v < vertexCount; v += 32u) {
        uint word = positionWord + v * positionStrideWords;
        float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
        if (isSkinned) {
            local = deformStreamLocalPosition(
                skinHandles, skinHeader, skinPageIndex, skinVertexOffset + v, false, local);
        }
        float3 world = w0 * local.x + w1 * local.y + w2 * local.z + w3;
        float4 clip = streamProjectWorldToClip(world, view);
        bool valid = all(isfinite(clip)) && clip.w > 0.000001 && clip.z >= 0.0 && (clip.w - clip.z) >= 0.0;
        float2 screen = valid ? (clip.xy / clip.w * 0.5 + 0.5) * viewport : float2(0.0);
        valid = valid && all(isfinite(screen)) && all(screen >= -32.0) && all(screen <= viewport + 32.0);
        g_StreamRasterClip[v] = float4(screen, valid ? 1.0 : 0.0, 0.0);
    }
    GroupMemoryBarrierWithGroupSync();
    float maxPixels = asfloat(bins[kHybridBinMaxPixelsWord]);
    uint triangleBaseByte = g_StreamClassify.triangleBaseByte;
    bool hardware = false;
    if (WaveGetLaneCount() >= 32u) {
        for (uint base = 0u; base < triangleCount; base += 32u) {
            uint t = base + lane;
            if (t < triangleCount) {
                uint3 tri = streamClassifyTriangle(triangleBaseByte, vertexCount, t, pages);
                float3 v0 = g_StreamRasterClip[tri.x].xyz;
                float3 v1 = g_StreamRasterClip[tri.y].xyz;
                float3 v2 = g_StreamRasterClip[tri.z].xyz;
                float2 extent = max(v0.xy, max(v1.xy, v2.xy)) - min(v0.xy, min(v1.xy, v2.xy));
                hardware = v0.z < 0.5 || v1.z < 0.5 || v2.z < 0.5 || max(extent.x, extent.y) > maxPixels;
            }
            if (WaveActiveAnyTrue(hardware)) {
                hardware = true;
                break;
            }
        }
        if (lane == 0u) {
            uint targetBin = kHybridSoftwareBin;
            if (hardware) {
                if ((classificationFlags & kStreamClassificationSplitHardware) != 0u) {
                    GPUDrivenStreamAssetActiveGroup activeGrp = groups[groupIndex];
                    uint instFlags = 0u;
                    if ((activeGrp.flags & (kStreamAssemblyGroupFlagPart | kStreamAssemblyGroupFlagHasMatFlags)) ==
                        (kStreamAssemblyGroupFlagPart | kStreamAssemblyGroupFlagHasMatFlags)) {
                        instFlags = resolveStreamGroupInstanceFlags(activeGrp.flags, 0u);
                    } else if (raster[0].gpuSceneInstanceBuffer != 0xffffffffu) {
                        StructuredBuffer<GPUDrivenPreviewInstance> instances =
                            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(raster[0].gpuSceneInstanceBuffer));
                        instFlags = resolveStreamGroupInstanceFlags(activeGrp.flags, instances[activeGrp.gpuSceneInstanceIndex].identity.w);
                    }
                    targetBin = resolveStreamHardwareBin(instFlags, classificationFlags);
                } else {
                    targetBin = kHybridHardwareBin;
                }
            }
            hybridClassifyCluster(bins, targetBin, record, candidate);
        }
    } else {
        for (uint t = lane; t < triangleCount && !hardware; t += 32u) {
            uint3 tri = streamClassifyTriangle(triangleBaseByte, vertexCount, t, pages);
            float3 v0 = g_StreamRasterClip[tri.x].xyz;
            float3 v1 = g_StreamRasterClip[tri.y].xyz;
            float3 v2 = g_StreamRasterClip[tri.z].xyz;
            float2 extent = max(v0.xy, max(v1.xy, v2.xy)) - min(v0.xy, min(v1.xy, v2.xy));
            hardware = v0.z < 0.5 || v1.z < 0.5 || v2.z < 0.5 || max(extent.x, extent.y) > maxPixels;
        }
        bool waveHardware = WaveActiveAnyTrue(hardware);
        if (WaveIsFirstLane() && waveHardware) { InterlockedOr(g_StreamBinHardware, 1u); }
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u) {
            uint targetBin = kHybridSoftwareBin;
            if (g_StreamBinHardware != 0u) {
                if ((classificationFlags & kStreamClassificationSplitHardware) != 0u) {
                    GPUDrivenStreamAssetActiveGroup activeGrp = groups[groupIndex];
                    uint instFlags = 0u;
                    if ((activeGrp.flags & (kStreamAssemblyGroupFlagPart | kStreamAssemblyGroupFlagHasMatFlags)) ==
                        (kStreamAssemblyGroupFlagPart | kStreamAssemblyGroupFlagHasMatFlags)) {
                        instFlags = resolveStreamGroupInstanceFlags(activeGrp.flags, 0u);
                    } else if (raster[0].gpuSceneInstanceBuffer != 0xffffffffu) {
                        StructuredBuffer<GPUDrivenPreviewInstance> instances =
                            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(raster[0].gpuSceneInstanceBuffer));
                        instFlags = resolveStreamGroupInstanceFlags(activeGrp.flags, instances[activeGrp.gpuSceneInstanceIndex].identity.w);
                    }
                    targetBin = resolveStreamHardwareBin(instFlags, classificationFlags);
                } else {
                    targetBin = kHybridHardwareBin;
                }
            }
            hybridClassifyCluster(bins, targetBin, record, candidate);
        }
    }
}


[shader("compute")]
[numthreads(32, 1, 1)]
void streamClusterBinMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    classifyStreamCluster(group, lane, push, false);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void streamClusterBinP0Main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    classifyStreamCluster(group, lane, push, true);
}
