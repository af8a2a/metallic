#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

static const uint kStreamSoftwareFlagOrtho = 1u << 0u;
static const uint kStreamSoftwareFlagRenderCamera = 1u << 1u;
static const uint kStreamSoftwareFlagReflected = 1u << 2u;
static const uint kStreamSoftwareFlagPositionStride3 = 1u << 3u;

// SW-only descriptor. No traversal/culling params, bounds, material or request state.
public struct StreamSoftwareRasterDesc
{
    public float3 eye; public float nearZ;
    public float3 right; public float farZ;
    public float3 up; public float aspect;
    public float3 forward; public float yScale;
    public float2 jitter; public float halfHeight; public uint packedFlags;
    public float3 world0; public uint positionWord;
    public float3 world1; public uint triangleByte;
    public float3 world2; public uint recordIndex;
    public float3 world3; public uint instanceFlags;
    public uint vertexCount; public uint triangleCount;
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
    bool renderCamera = params[0].renderViewport.y > 0.0;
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
    float2 jitter = renderCamera ? 2.0 * float2(eye.w, -center.w) / viewport.yz : float2(0.0);
    float3 w0 = groups[groupIndex].world0.xyz;
    float3 w1 = groups[groupIndex].world1.xyz;
    float3 w2 = groups[groupIndex].world2.xyz;
    float3 w3 = groups[groupIndex].world3.xyz;
    uint packedFlags = (upProjection.w > 0.5 ? kStreamSoftwareFlagOrtho : 0u) |
        (renderCamera ? kStreamSoftwareFlagRenderCamera : 0u) |
        (dot(cross(w0, w1), w2) < 0.0 ? kStreamSoftwareFlagReflected : 0u) |
        (positionStride == 3u ? kStreamSoftwareFlagPositionStride3 : 0u);
    if (WaveGetLaneIndex() == 0u) {
        g_StreamSoftware.eye = eye.xyz;
        g_StreamSoftware.nearZ = nearZ;
        g_StreamSoftware.right = right;
        g_StreamSoftware.farZ = farZ;
        g_StreamSoftware.up = up;
        g_StreamSoftware.aspect = aspect;
        g_StreamSoftware.forward = forward;
        g_StreamSoftware.yScale = yScale;
        g_StreamSoftware.jitter = jitter;
        g_StreamSoftware.halfHeight = halfHeight;
        g_StreamSoftware.packedFlags = packedFlags;
        g_StreamSoftware.world0 = w0;
        g_StreamSoftware.positionWord = pageWord + positionOffset / 4u + vertexOffset * positionStride;
        g_StreamSoftware.world1 = w1;
        g_StreamSoftware.triangleByte = pageOffset + triangleOffset + triangleStart;
        g_StreamSoftware.world2 = w2;
        g_StreamSoftware.recordIndex = recordIndex;
        g_StreamSoftware.world3 = w3;
        g_StreamSoftware.instanceFlags = instanceFlags;
        g_StreamSoftware.vertexCount = vertices;
        g_StreamSoftware.triangleCount = triangles;
    }
    return true;
}

public float4 streamSoftwareClip(uint vertex, GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    uint flags = g_StreamSoftware.packedFlags;
    uint positionStride = (flags & kStreamSoftwareFlagPositionStride3) != 0u ? 3u : 4u;
    uint word = g_StreamSoftware.positionWord + vertex * positionStride;
    float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
    float3 worldPosition = g_StreamSoftware.world0 * local.x + g_StreamSoftware.world1 * local.y +
        g_StreamSoftware.world2 * local.z + g_StreamSoftware.world3;
    // Keep the reference transform/projection expression order and jitter signs.
    float3 delta = worldPosition - g_StreamSoftware.eye;
    float3 view = float3(dot(delta, g_StreamSoftware.right), dot(delta, g_StreamSoftware.up), dot(delta, g_StreamSoftware.forward));
    bool ortho = (flags & kStreamSoftwareFlagOrtho) != 0u;
    float depth = conservativeProjectDepth(view.z, g_StreamSoftware.nearZ, g_StreamSoftware.farZ, ortho);
    float4 clip;
    if (ortho) {
        clip = float4(view.x / (g_StreamSoftware.halfHeight * g_StreamSoftware.aspect),
            view.y / g_StreamSoftware.halfHeight, depth, 1.0);
    } else {
        clip = float4(view.x * g_StreamSoftware.yScale / g_StreamSoftware.aspect,
            view.y * g_StreamSoftware.yScale, depth * view.z, view.z);
    }
    if ((flags & kStreamSoftwareFlagRenderCamera) != 0u) {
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
    return (g_StreamSoftware.packedFlags & kStreamSoftwareFlagReflected) != 0u ? indices.xzy : indices;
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
