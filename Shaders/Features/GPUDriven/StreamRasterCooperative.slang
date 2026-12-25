#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;
import GPUDriven;
using Metallic.GPUDriven;

// SW-only descriptor (28 B = 7 uints). Camera comes from ViewConstants;
// world transform comes from activeGroupBuffer[groupIndex].
// packedMeta reuses the kStreamCluster* layout from RasterCluster.slang.
public struct StreamSoftwareRasterDesc
{
    public uint groupIndex;
    public uint positionWord;
    public uint vertexOffset;
    public uint triangleByte;
    public uint recordIndex;
    public uint instanceFlags;
    public uint packedMeta;
    public uint viewConstantsBuffer;

    public property uint vertexCount { get { return (packedMeta >> kStreamClusterVertexCountShift) & kStreamClusterCountMask; } }
    public property uint triangleCount { get { return (packedMeta >> kStreamClusterTriangleCountShift) & kStreamClusterCountMask; } }
};
public groupshared StreamSoftwareRasterDesc g_StreamSoftware;
public groupshared uint g_StreamSoftwareValid;
public groupshared float4 g_StreamSoftwareClip[128];

// Called by the complete first wave only. Every load and return is wave-uniform
// (subgroup-size-independent); all waves rejoin at the caller's group barrier.
public bool loadStreamSoftwareWave(uint record, GPUDrivenStreamAssetPush push)
{
    StreamRasterCluster cluster;
    if (!loadStreamRasterCluster(record, push, cluster)) { return false; }
    if (WaveGetLaneIndex() == 0u) {
        g_StreamSoftware.groupIndex = cluster.groupIndex;
        g_StreamSoftware.positionWord = cluster.positionWord;
        g_StreamSoftware.vertexOffset = cluster.vertexOffset;
        g_StreamSoftware.triangleByte = cluster.triangleBaseByte;
        g_StreamSoftware.recordIndex = cluster.recordIndex;
        g_StreamSoftware.instanceFlags = cluster.instanceFlags;
        g_StreamSoftware.packedMeta = cluster.packedMeta;
        g_StreamSoftware.viewConstantsBuffer = cluster.viewConstantsBuffer;
    }
    return true;
}

public float4 streamSoftwareClip(uint vertex, GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> groups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    StructuredBuffer<ViewConstants> views =
        resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(g_StreamSoftware.viewConstantsBuffer));
    uint meta = g_StreamSoftware.packedMeta;
    uint positionStride = (meta & kStreamClusterFlagPositionStride3) != 0u ? 3u : 4u;
    uint word = g_StreamSoftware.positionWord + vertex * positionStride;
    float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
    uint groupIndex = g_StreamSoftware.groupIndex;
    bool isAssemblyPart = (groups[groupIndex].flags & kStreamAssemblyGroupFlagPart) != 0u;
    StreamSkinningHandles skinHandles = loadStreamRasterSkinHandles(push);
    StreamSkinningInstanceHeader skinHeader = isAssemblyPart
        ? (StreamSkinningInstanceHeader)0
        : loadStreamSkinInstance(skinHandles.instancesBuffer, groups[groupIndex].gpuSceneInstanceIndex);
    if ((skinHeader.flags & kStreamSkinFlagEnabled) != 0u) {
        local = deformStreamLocalPosition(
            skinHandles, skinHeader, groups[groupIndex].pageIndex, g_StreamSoftware.vertexOffset + vertex, false, local);
    }
    float3 worldPosition = groups[groupIndex].world0.xyz * local.x + groups[groupIndex].world1.xyz * local.y +
        groups[groupIndex].world2.xyz * local.z + groups[groupIndex].world3.xyz;
    return streamProjectWorldToClip(worldPosition, views[0]);
}

public uint3 streamSoftwareTriangle(uint triangle, GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    uint address = g_StreamSoftware.triangleByte + triangle * 3u;
    uint3 indices = uint3(readPageByte(pages, address), readPageByte(pages, address + 1u), readPageByte(pages, address + 2u));
    uint meta = g_StreamSoftware.packedMeta;
    uint vertexCount = (meta >> kStreamClusterVertexCountShift) & kStreamClusterCountMask;
    indices = uint3(indices.x < vertexCount ? indices.x : 0u,
        indices.y < vertexCount ? indices.y : 0u, indices.z < vertexCount ? indices.z : 0u);
    return (meta & kStreamClusterFlagReflected) != 0u ? indices.xzy : indices;
}

// Coalesced 1-2 dword triangle index decode (halves index buffer loads vs 3x readPageByte).
public uint3 streamSoftwareTriangleFast(StructuredBuffer<uint> pages, uint triangleByte, uint vertexCount, bool reflected, uint triangle)
{
    uint address = triangleByte + triangle * 3u;
    uint wordIdx = address >> 2u;
    uint byteOff = address & 3u;
    uint packed = pages[wordIdx] >> (byteOff * 8u);
    if (byteOff >= 2u) {
        packed |= pages[wordIdx + 1u] << ((4u - byteOff) * 8u);
    }
    uint3 indices = uint3(packed & 0xffu, (packed >> 8u) & 0xffu, (packed >> 16u) & 0xffu);
    indices = uint3(indices.x < vertexCount ? indices.x : 0u,
        indices.y < vertexCount ? indices.y : 0u, indices.z < vertexCount ? indices.z : 0u);
    return reflected ? indices.xzy : indices;
}

void rasterStreamClusterCooperative(uint3 group, uint lane, GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<uint> bins =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.hybridClusterBuffer));
    uint record;
    if (!hybridBinRecord(bins, kHybridSoftwareBin, hybridFlatGroup(group), record)) { return; }
    if (lane < WaveGetLaneCount()) {
        bool valid = loadStreamSoftwareWave(record, push);
        if (lane == 0u) { g_StreamSoftwareValid = valid ? 1u : 0u; }
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_StreamSoftwareValid == 0u) { return; }
    if (lane < g_StreamSoftware.vertexCount) { g_StreamSoftwareClip[lane] = streamSoftwareClip(lane, push); }
    GroupMemoryBarrierWithGroupSync();
    if (lane < g_StreamSoftware.triangleCount) {
        uint3 tri = streamSoftwareTriangle(lane, push);
        hybridRasterTriangle(g_StreamSoftwareClip[tri.x], g_StreamSoftwareClip[tri.y], g_StreamSoftwareClip[tri.z],
            packVisibilityId(g_StreamSoftware.recordIndex, lane), (g_StreamSoftware.instanceFlags & kInstanceDoubleSided) != 0u,
            bins[kHybridBinWidthWord], bins[kHybridBinHeightWord], bins[kHybridBinSubpixelBitsWord], bins[kHybridBinPixelBufferWord], true);
    }
}
