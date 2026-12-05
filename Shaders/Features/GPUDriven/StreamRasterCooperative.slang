#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

// SW-only descriptor. No traversal/culling params, bounds, material or request state.
public struct StreamSoftwareRasterDesc
{
    public float3 eye; public float nearZ;
    public float3 right; public float farZ;
    public float3 up; public float aspect;
    public float3 forward; public float yScale;
    public float2 jitter; public float halfHeight; public uint projFlags;
    public float4 world0, world1, world2, world3;
    public uint positionWord, positionStride, vertexCount, triangleCount;
    public uint triangleByte, recordIndex, instanceFlags, renderCamera;
    public uint reflected;
};
public groupshared StreamSoftwareRasterDesc g_StreamSoftware;
public groupshared uint g_StreamSoftwareValid;
public groupshared float4 g_StreamSoftwareClip[128];

// Called by the complete first wave only. Every return is wave-uniform;
// all waves rejoin at the caller's group barrier, including rejected pages.
public bool loadStreamSoftwareWave(uint record, GPUDrivenStreamAssetPush push)
{
    uint lane = WaveGetLaneIndex();
    StructuredBuffer<GPUDrivenStreamAssetParams> params =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetParams>>(push.paramsBuffer));
    StructuredBuffer<GPUDrivenStreamAssetActiveHeader> header =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveHeader>>(push.activeHeaderBuffer));
    StructuredBuffer<GPUDrivenStreamAssetRasterBindings> bindings =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
    uint field = 0u;
    switch (lane) {
    case 0: field = params[0].drawTaskCount; break;
    case 1: field = params[0].pageBufferBytes; break;
    case 2: field = params[0].scenePageCount; break;
    case 3: field = header[0].activeGroupCount; break;
    case 4: field = header[0].activeGroupCapacity; break;
    case 5: field = header[0].maxActiveGroupClusters; break;
    case 6: field = bindings[0].visibleRecordBase; break;
    case 7: field = bindings[0].visibleRecordCapacity; break;
    case 8: field = bindings[0].gpuSceneInstanceBuffer; break;
    case 9: field = params[0].renderViewport.y > 0.0 ? 1u : 0u; break;
    }
    uint tasks = WaveReadLaneAt(field, 0u) / kMeshletTriangleChunkCount;
    uint recordCapacity = WaveReadLaneAt(field, 7u);
    uint recordIndex;
    if (record >= tasks || !resolveVisibilityRecordIndex(record, WaveReadLaneAt(field, 6u),
        recordCapacity != 0u ? recordCapacity : tasks, recordIndex)) { return false; }
    uint maxClusters = max(WaveReadLaneAt(field, 5u), 1u);
    uint groupIndex = record / maxClusters;
    uint clusterIndex = record - groupIndex * maxClusters;
    if (groupIndex >= min(WaveReadLaneAt(field, 3u), WaveReadLaneAt(field, 4u))) { return false; }
    uint pageBufferBytes = WaveReadLaneAt(field, 1u);
    uint pageCount = WaveReadLaneAt(field, 2u);
    uint instanceBuffer = WaveReadLaneAt(field, 8u);
    bool renderCamera = WaveReadLaneAt(field, 9u) != 0u;
    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> groups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    field = 0u;
    switch (lane) {
    case 0: field = groups[groupIndex].pageIndex; break;
    case 1: field = groups[groupIndex].clusterCount; break;
    case 2: field = groups[groupIndex].clusterSelectionMask; break;
    case 3: field = groups[groupIndex].flags; break;
    case 4: field = groups[groupIndex].gpuSceneInstanceIndex; break;
    }
    uint pageIndex = WaveReadLaneAt(field, 0u);
    uint instanceIndex = WaveReadLaneAt(field, 4u);
    if (pageIndex >= pageCount || instanceIndex == kInvalidClusterIndex ||
        clusterIndex >= WaveReadLaneAt(field, 1u) || clusterIndex >= 32u ||
        (WaveReadLaneAt(field, 3u) & (kActiveGroupLoadRequest | kActiveGroupUnloadRequest)) != 0u ||
        ((WaveReadLaneAt(field, 2u) >> clusterIndex) & 1u) == 0u) { return false; }
    uint instanceFlags = 0u;
    if (instanceBuffer != 0xffffffffu) {
        StructuredBuffer<GPUDrivenPreviewInstance> instances =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(instanceBuffer));
        uint count = 0u, stride;
        if (lane == 0u) { StructuredBuffer<GPUDrivenPreviewInstance> buffer = instances; buffer.GetDimensions(count, stride); }
        if (instanceIndex >= WaveReadLaneFirst(count)) { return false; }
        if (lane == 0u) { instanceFlags = instances[instanceIndex].identity.w; }
        instanceFlags = WaveReadLaneFirst(instanceFlags);
    }
    StructuredBuffer<GPUDrivenStreamAssetPageTableEntry> table =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer));
    field = lane == 0u ? table[pageIndex].deviceOffsetAndState : 0u;
    field = WaveReadLaneFirst(field);
    uint state = field & kStreamPageStateMask;
    uint pageOffset = field & kStreamPageDeviceOffsetMask;
    if ((state != kStreamStateResident && state != kStreamStateLockedFallback) ||
        pageBufferBytes < kPayloadHeaderBytes || pageOffset > pageBufferBytes - kPayloadHeaderBytes) { return false; }
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    uint pageWord = pageOffset / 4u;
    // One word per lane, coalesced header fetch. Only consume validated ranges.
    field = lane < kPayloadHeaderBytes / 4u ? pages[pageWord + lane] : 0u;
    uint bytes = WaveReadLaneAt(field, 12u);
    uint clusterCount = WaveReadLaneAt(field, 2u);
    uint vertexCount = WaveReadLaneAt(field, 3u);
    uint indexCount = WaveReadLaneAt(field, 4u);
    uint format = WaveReadLaneAt(field, 20u);
    if (bytes < kPayloadHeaderBytes || bytes > pageBufferBytes || pageOffset > pageBufferBytes - bytes ||
        clusterIndex >= clusterCount || (WaveReadLaneAt(field, 14u) & kPayloadAttributePosition) == 0u ||
        (format != kPayloadFormatFloat32x4 && format != kPayloadFormatFloat32x3)) { return false; }
    uint clusterOffset = WaveReadLaneAt(field, 9u);
    uint positionOffset = WaveReadLaneAt(field, 10u);
    uint triangleOffset = WaveReadLaneAt(field, 11u);
    uint positionStride = format == kPayloadFormatFloat32x3 ? 3u : 4u;
    if ((clusterOffset & 3u) != 0u || (positionOffset & 3u) != 0u ||
        !streamPayloadArrayRangeValid(clusterOffset, clusterCount, kPayloadClusterBytes, bytes) ||
        !streamPayloadArrayRangeValid(positionOffset, vertexCount, positionStride * 4u, bytes) ||
        !streamPayloadRangeValid(triangleOffset, indexCount, bytes)) { return false; }
    field = lane < 4u ? pages[pageWord + clusterOffset / 4u + clusterIndex * kPayloadClusterWords + lane] : 0u;
    uint vertexOffset = WaveReadLaneAt(field, 0u);
    uint vertices = WaveReadLaneAt(field, 1u);
    uint triangleStart = WaveReadLaneAt(field, 2u);
    uint triangles = WaveReadLaneAt(field, 3u);
    if (vertices == 0u || vertices > kMaxMeshletVertices || vertexOffset > vertexCount || vertices > vertexCount - vertexOffset ||
        triangles > kMaxMeshletTriangles || triangleStart > indexCount || triangles > (indexCount - triangleStart) / 3u) { return false; }
    // Disjoint writes need no wave/group shared reads before the outer barrier.
    if (lane == 0u) {
        float4 eye = renderCamera ? params[0].renderEye : params[0].eye;
        float4 center = renderCamera ? params[0].renderCenter : params[0].center;
        float4 upProjection = renderCamera ? params[0].renderUpProjection : params[0].upProjection;
        float4 viewport = renderCamera ? params[0].renderViewport : params[0].viewport;
        float4 clipOrtho = renderCamera ? params[0].renderClipOrtho : params[0].clipOrtho;
        float3 forward = safeNormalize(center.xyz - eye.xyz, float3(0, 0, -1));
        float3 cameraUp = safeNormalize(upProjection.xyz, float3(0, 1, 0));
        float3 right = safeNormalize(cross(forward, cameraUp), float3(1, 0, 0));
        float3 up = safeNormalize(cross(right, forward), float3(0, 1, 0));
        float nearZ = max(clipOrtho.x, 0.0001);
        float farZ = max(clipOrtho.y, nearZ + 0.0001);
        float aspect = max(viewport.x, 0.001);
        float halfHeight = max(clipOrtho.z * 0.5, 0.0001);
        float yScale = 1.0 / tan(clamp(viewport.w, 0.017453292, 3.12413936) * 0.5);
        g_StreamSoftware.eye = eye.xyz;
        g_StreamSoftware.nearZ = nearZ;
        g_StreamSoftware.right = right;
        g_StreamSoftware.farZ = farZ;
        g_StreamSoftware.up = up;
        g_StreamSoftware.aspect = aspect;
        g_StreamSoftware.forward = forward;
        g_StreamSoftware.yScale = yScale;
        g_StreamSoftware.jitter = renderCamera ? 2.0 * float2(eye.w, -center.w) / viewport.yz : float2(0.0);
        g_StreamSoftware.halfHeight = halfHeight;
        g_StreamSoftware.projFlags = upProjection.w > 0.5 ? 1u : 0u;
    }
    switch (lane) {
    case 5: g_StreamSoftware.world0 = groups[groupIndex].world0; break;
    case 6: g_StreamSoftware.world1 = groups[groupIndex].world1; break;
    case 7: g_StreamSoftware.world2 = groups[groupIndex].world2; break;
    case 8: g_StreamSoftware.world3 = groups[groupIndex].world3; break;
    case 9: g_StreamSoftware.positionWord = pageWord + positionOffset / 4u + vertexOffset * positionStride; break;
    case 10: g_StreamSoftware.positionStride = positionStride; break;
    case 11: g_StreamSoftware.vertexCount = vertices; break;
    case 12: g_StreamSoftware.triangleCount = triangles; break;
    case 13: g_StreamSoftware.triangleByte = pageOffset + triangleOffset + triangleStart; break;
    case 14: g_StreamSoftware.recordIndex = recordIndex; break;
    case 15: g_StreamSoftware.instanceFlags = instanceFlags; break;
    case 16: g_StreamSoftware.renderCamera = renderCamera ? 1u : 0u; break;
    case 17: {
        float3 w0 = groups[groupIndex].world0.xyz;
        float3 w1 = groups[groupIndex].world1.xyz;
        float3 w2 = groups[groupIndex].world2.xyz;
        g_StreamSoftware.reflected = dot(cross(w0, w1), w2) < 0.0 ? 1u : 0u;
        break;
    }
    }
    return true;
}

public float4 streamSoftwareClip(uint vertex, GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    uint word = g_StreamSoftware.positionWord + vertex * g_StreamSoftware.positionStride;
    float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
    float3 worldPosition = g_StreamSoftware.world0.xyz * local.x + g_StreamSoftware.world1.xyz * local.y +
        g_StreamSoftware.world2.xyz * local.z + g_StreamSoftware.world3.xyz;
    // Keep the reference transform/projection expression order and jitter signs.
    float3 delta = worldPosition - g_StreamSoftware.eye;
    float3 view = float3(dot(delta, g_StreamSoftware.right), dot(delta, g_StreamSoftware.up), dot(delta, g_StreamSoftware.forward));
    bool ortho = (g_StreamSoftware.projFlags & 1u) != 0u;
    float depth = conservativeProjectDepth(view.z, g_StreamSoftware.nearZ, g_StreamSoftware.farZ, ortho);
    float4 clip;
    if (ortho) {
        clip = float4(view.x / (g_StreamSoftware.halfHeight * g_StreamSoftware.aspect),
            view.y / g_StreamSoftware.halfHeight, depth, 1.0);
    } else {
        clip = float4(view.x * g_StreamSoftware.yScale / g_StreamSoftware.aspect,
            view.y * g_StreamSoftware.yScale, depth * view.z, view.z);
    }
    if (g_StreamSoftware.renderCamera != 0u) {
        clip.xy -= g_StreamSoftware.jitter * clip.w;
    }
    clip.y = -clip.y;
    return clip;
}

public uint3 streamSoftwareTriangle(uint triangle, GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    uint address = g_StreamSoftware.triangleByte + triangle * 3u;
    uint3 indices = uint3(readPageByte(pages, address), readPageByte(pages, address + 1u), readPageByte(pages, address + 2u));
    indices = uint3(indices.x < g_StreamSoftware.vertexCount ? indices.x : 0u,
        indices.y < g_StreamSoftware.vertexCount ? indices.y : 0u, indices.z < g_StreamSoftware.vertexCount ? indices.z : 0u);
    return g_StreamSoftware.reflected != 0u ? indices.xzy : indices;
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
