#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

static const uint kStreamSoftwareFlagReflected = 1u << 0u;
static const uint kStreamSoftwareFlagPositionStride3 = 1u << 1u;
static const uint kStreamSoftwareVertexCountShift = 4u;
static const uint kStreamSoftwareTriangleCountShift = 16u;
static const uint kStreamSoftwareCountMask = 0xfffu;

// SW-only descriptor (28 B = 7 uints). Camera comes from ViewConstants;
// world transform comes from activeGroupBuffer[groupIndex].
public struct StreamSoftwareRasterDesc
{
    public uint groupIndex;
    public uint positionWord;
    public uint triangleByte;
    public uint recordIndex;
    public uint instanceFlags;
    public uint packedMeta;
    public uint viewConstantsBuffer;

    public property uint vertexCount { get { return (packedMeta >> kStreamSoftwareVertexCountShift) & kStreamSoftwareCountMask; } }
    public property uint triangleCount { get { return (packedMeta >> kStreamSoftwareTriangleCountShift) & kStreamSoftwareCountMask; } }
};
public groupshared StreamSoftwareRasterDesc g_StreamSoftware;
public groupshared uint g_StreamSoftwareValid;
public groupshared float4 g_StreamSoftwareClip[128];

// Called by the complete first wave only. Every load and return is wave-uniform
// (subgroup-size-independent); all waves rejoin at the caller's group barrier.
public bool loadStreamSoftwareWave(uint record, GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<GPUDrivenStreamAssetParams> params =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetParams>>(push.paramsBuffer));
    StructuredBuffer<GPUDrivenStreamAssetActiveHeader> header =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveHeader>>(push.activeHeaderBuffer));
    StructuredBuffer<GPUDrivenStreamAssetRasterBindings> bindings =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
    uint tasks = params[0].drawTaskCount / kMeshletTriangleChunkCount;
    uint recordBase = bindings[0].visibleRecordBase;
    uint recordCapacity = bindings[0].visibleRecordCapacity;
    uint recordIndex;
    if (record >= tasks || !resolveVisibilityRecordIndex(record, recordBase,
        recordCapacity != 0u ? recordCapacity : tasks, recordIndex)) { return false; }
    uint maxClusters = max(header[0].maxActiveGroupClusters, 1u);
    uint groupIndex = record / maxClusters;
    uint clusterIndex = record - groupIndex * maxClusters;
    if (groupIndex >= min(header[0].activeGroupCount, header[0].activeGroupCapacity)) { return false; }
    uint pageCount = params[0].scenePageCount;
    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> groups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    uint pageIndex = groups[groupIndex].pageIndex;
    uint instanceIndex = groups[groupIndex].gpuSceneInstanceIndex;
    if (pageIndex >= pageCount || instanceIndex == kInvalidClusterIndex ||
        clusterIndex >= groups[groupIndex].clusterCount || clusterIndex >= 32u ||
        (groups[groupIndex].flags & (kActiveGroupLoadRequest | kActiveGroupUnloadRequest)) != 0u ||
        ((groups[groupIndex].clusterSelectionMask >> clusterIndex) & 1u) == 0u) { return false; }
    uint instanceBuffer = bindings[0].gpuSceneInstanceBuffer;
    uint instanceFlags = 0u;
    if (instanceBuffer != 0xffffffffu) {
        StructuredBuffer<GPUDrivenPreviewInstance> instances =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(instanceBuffer));
        uint count = 0u, stride;
        instances.GetDimensions(count, stride);
        if (instanceIndex >= count) { return false; }
        instanceFlags = instances[instanceIndex].identity.w;
    }
    uint pageBufferBytes = params[0].pageBufferBytes;
    StructuredBuffer<GPUDrivenStreamAssetPageTableEntry> table =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer));
    uint pageEntry = table[pageIndex].deviceOffsetAndState;
    uint state = pageEntry & kStreamPageStateMask;
    uint pageOffset = pageEntry & kStreamPageDeviceOffsetMask;
    if ((state != kStreamStateResident && state != kStreamStateLockedFallback) ||
        pageBufferBytes < kPayloadHeaderBytes || pageOffset > pageBufferBytes - kPayloadHeaderBytes) { return false; }
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    uint pageWord = pageOffset / 4u;
    // Uniform scalar loads hit the single 84-byte payload header cache line without wave shuffles.
    uint bytes = pages[pageWord + 12u];
    uint clusterCount = pages[pageWord + 2u];
    uint vertexCount = pages[pageWord + 3u];
    uint indexCount = pages[pageWord + 4u];
    uint format = pages[pageWord + 20u];
    if (bytes < kPayloadHeaderBytes || bytes > pageBufferBytes || pageOffset > pageBufferBytes - bytes ||
        clusterIndex >= clusterCount || (pages[pageWord + 14u] & kPayloadAttributePosition) == 0u ||
        (format != kPayloadFormatFloat32x4 && format != kPayloadFormatFloat32x3)) { return false; }
    uint clusterOffset = pages[pageWord + 9u];
    uint positionOffset = pages[pageWord + 10u];
    uint triangleOffset = pages[pageWord + 11u];
    uint positionStride = format == kPayloadFormatFloat32x3 ? 3u : 4u;
    if ((clusterOffset & 3u) != 0u || (positionOffset & 3u) != 0u ||
        !streamPayloadArrayRangeValid(clusterOffset, clusterCount, kPayloadClusterBytes, bytes) ||
        !streamPayloadArrayRangeValid(positionOffset, vertexCount, positionStride * 4u, bytes) ||
        !streamPayloadRangeValid(triangleOffset, indexCount, bytes)) { return false; }
    uint clusterWord = pageWord + clusterOffset / 4u + clusterIndex * kPayloadClusterWords;
    uint vertexOffset = pages[clusterWord + 0u];
    uint vertices = pages[clusterWord + 1u];
    uint triangleStart = pages[clusterWord + 2u];
    uint triangles = pages[clusterWord + 3u];
    if (vertices == 0u || vertices > kMaxMeshletVertices || vertexOffset > vertexCount || vertices > vertexCount - vertexOffset ||
        triangles > kMaxMeshletTriangles || triangleStart > indexCount || triangles > (indexCount - triangleStart) / 3u) { return false; }
    float3 w0 = groups[groupIndex].world0.xyz;
    float3 w1 = groups[groupIndex].world1.xyz;
    float3 w2 = groups[groupIndex].world2.xyz;
    uint packedMeta = (dot(cross(w0, w1), w2) < 0.0 ? kStreamSoftwareFlagReflected : 0u) |
        (positionStride == 3u ? kStreamSoftwareFlagPositionStride3 : 0u) |
        (vertices << kStreamSoftwareVertexCountShift) |
        (triangles << kStreamSoftwareTriangleCountShift);
    uint viewConstantsBuffer = bindings[0].viewConstantsBuffer;
    if (WaveGetLaneIndex() == 0u) {
        g_StreamSoftware.groupIndex = groupIndex;
        g_StreamSoftware.positionWord = pageWord + positionOffset / 4u + vertexOffset * positionStride;
        g_StreamSoftware.triangleByte = pageOffset + triangleOffset + triangleStart;
        g_StreamSoftware.recordIndex = recordIndex;
        g_StreamSoftware.instanceFlags = instanceFlags;
        g_StreamSoftware.packedMeta = packedMeta;
        g_StreamSoftware.viewConstantsBuffer = viewConstantsBuffer;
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
    uint positionStride = (meta & kStreamSoftwareFlagPositionStride3) != 0u ? 3u : 4u;
    uint word = g_StreamSoftware.positionWord + vertex * positionStride;
    float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
    uint groupIndex = g_StreamSoftware.groupIndex;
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
    uint vertexCount = (meta >> kStreamSoftwareVertexCountShift) & kStreamSoftwareCountMask;
    indices = uint3(indices.x < vertexCount ? indices.x : 0u,
        indices.y < vertexCount ? indices.y : 0u, indices.z < vertexCount ? indices.z : 0u);
    return (meta & kStreamSoftwareFlagReflected) != 0u ? indices.xzy : indices;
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
            packVisibilityId(g_StreamSoftware.recordIndex, lane), (g_StreamSoftware.instanceFlags & 2u) != 0u,
            bins[6], bins[7], bins[10], bins[11]);
    }
}
