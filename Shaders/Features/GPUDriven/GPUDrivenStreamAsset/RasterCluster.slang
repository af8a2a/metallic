#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;
import Material;
using Metallic.Material;
import AlphaCoverage;
import MaterialTextureDecode;

public static const uint kStreamClusterVertexCountShift = 0u;
public static const uint kStreamClusterTriangleCountShift = 12u;
public static const uint kStreamClusterIndexShift = 24u;
public static const uint kStreamClusterCountMask = 0xfffu;
public static const uint kStreamClusterIndexMask = 0x1fu;
public static const uint kStreamClusterFlagPositionStride3 = 1u << 29u;
public static const uint kStreamClusterFlagReflected = 1u << 30u;
public static const uint kStreamClassificationFusedHeuristic = 1u << 1u;
public static const uint kStreamClassificationSplitHardware  = 1u << 2u;
public static const uint kStreamAssemblyGroupFlagLateRecovered = 1u << 9u;
public static const uint kStreamAssemblyGroupFlagHasMatFlags   = 1u << 10u;
public static const uint kStreamAssemblyGroupFlagDoubleSided   = 1u << 11u;
public static const uint kStreamAssemblyGroupFlagAlphaMasked   = 1u << 12u;
public static const uint kStreamAssemblyGroupFlagAlphaBlend    = 1u << 13u;
public static const uint kStreamVertexFlagAssemblyPart         = 1u << 2u;

public uint resolveStreamHardwareBin(uint instanceFlags, uint classificationFlags)
{
    if ((classificationFlags & kStreamClassificationSplitHardware) == 0u) {
        return kHybridHardwareBin;
    }
    if ((instanceFlags & kInstanceAlphaCoverage) != 0u) {
        return kHybridHardwareAlphaBin;
    }
    return (instanceFlags & kInstanceDoubleSided) != 0u
        ? kHybridHardwareTwoSidedBin
        : kHybridHardwareBin;
}

public uint resolveStreamGroupInstanceFlags(uint groupFlags, uint baseInstanceFlags)
{
    if ((groupFlags & kStreamAssemblyGroupFlagHasMatFlags) != 0u) {
        uint cleared = baseInstanceFlags & ~(kInstanceDoubleSided | kInstanceAlphaMasked | kInstanceAlphaBlend);
        uint matFlags =
            ((groupFlags & kStreamAssemblyGroupFlagDoubleSided) != 0u ? kInstanceDoubleSided : 0u) |
            ((groupFlags & kStreamAssemblyGroupFlagAlphaMasked) != 0u ? kInstanceAlphaMasked : 0u) |
            ((groupFlags & kStreamAssemblyGroupFlagAlphaBlend) != 0u ? kInstanceAlphaBlend : 0u);
        return cleared | matFlags;
    }
    return baseInstanceFlags;
}

public uint packStreamClusterMeta(uint vertexCount, uint triangleCount, uint clusterIndex, bool positionStride3, bool reflected)
{
    return ((vertexCount & kStreamClusterCountMask) << kStreamClusterVertexCountShift) |
        ((triangleCount & kStreamClusterCountMask) << kStreamClusterTriangleCountShift) |
        ((clusterIndex & kStreamClusterIndexMask) << kStreamClusterIndexShift) |
        (positionStride3 ? kStreamClusterFlagPositionStride3 : 0u) |
        (reflected ? kStreamClusterFlagReflected : 0u);
}

// Compact raster cluster descriptor (36 B = 9 uints). Camera comes from
// ViewConstants; world transform and group metadata come from activeGroupBuffer[groupIndex].
public struct StreamRasterCluster
{
    public uint groupIndex;
    public uint pageWord;
    public uint positionWord;
    public uint vertexOffset;
    public uint triangleBaseByte;
    public uint recordIndex;
    public uint instanceFlags;
    public uint packedMeta;
    public uint viewConstantsBuffer;

    public property uint vertexCount { get { return (packedMeta >> kStreamClusterVertexCountShift) & kStreamClusterCountMask; } }
    public property uint triangleCount { get { return (packedMeta >> kStreamClusterTriangleCountShift) & kStreamClusterCountMask; } }
    public property uint clusterIndex { get { return (packedMeta >> kStreamClusterIndexShift) & kStreamClusterIndexMask; } }
    public property uint positionStrideWords { get { return (packedMeta & kStreamClusterFlagPositionStride3) != 0u ? 3u : 4u; } }
    public property bool reflected { get { return (packedMeta & kStreamClusterFlagReflected) != 0u; } }
};

// Culling/classification-only side payload (28 B), kept out of groupshared raster paths.
public struct StreamClusterCullInfo
{
    public float4 worldSphere;
    public uint classificationFlags;
    public bool forceHardware;
    public float maxEdgeLength;
    public float rawSphereRadius;
};

// Workgroup-uniform scalar cache for ClusterCulling (avoids 560 B paramsBuffer[0]
// copy and repeated trig/basis setup per candidate thread).
public struct StreamCullWorkgroupCache
{
    public StreamCullCameraCache currentCam;
    public StreamCullCameraCache previousCam;
    public uint maxRecordCount;
    public uint recordBase;
    public uint recordCapacity;
    public uint maxActiveGroupClusters;
    public uint activeGroupCount;
    public uint scenePageCount;
    public uint pageBufferBytes;
    public uint frameIndex;
    public uint gpuSceneInstanceBuffer;
    public uint instanceCount;
    public uint skinInstancesBuffer;
    public uint instanceVisibilityBuffer;
    public uint visibleClusterBuffer;
    public uint hzbHandlePrev;
    public uint hzbHandleCurr;
    public uint hzbMipCount;
    public uint hzbValid;
    public uint cullingFlags;
    public uint width;
    public uint height;
    public uint classificationFlags;
    public uint tessellationBuffer;
    public uint viewConstantsBuffer;
    public float displacementBound;
};

// Projects cluster sphere onto screen bounds and reports whether all vertices
// are strictly inside near/far and guard-band [-32, viewport + 32] (clip-free).
bool streamProjectClusterSphereBounds(StreamClusterCullInfo cull, ViewConstants view, float2 viewport,
    out float2 lower, out float2 upper)
{
    lower = float2(0.0);
    upper = float2(0.0);
    if (!all(isfinite(cull.worldSphere)) || cull.worldSphere.w < 0.0) { return false; }
    float3 delta = cull.worldSphere.xyz - view.current.eye.xyz;
    float viewZ = dot(delta, view.currentBasis.forward.xyz);
    // Outward slack covers sphere/affine/view arithmetic; uncertain boundaries
    // additionally retain a 1/16 pixel margin and use the exact classifier.
    float magnitude = max(max(abs(cull.worldSphere.x), abs(cull.worldSphere.y)), abs(cull.worldSphere.z)) +
        max(max(abs(view.current.eye.x), abs(view.current.eye.y)), abs(view.current.eye.z)) + 1.0;
    float r = cull.worldSphere.w * 1.0001 + magnitude * 0.000002;
    float nearZ = max(view.current.clipOrtho.x, 0.0001);
    float farZ = max(view.current.clipOrtho.y, nearZ + 0.0001);
    if (!isfinite(viewZ) || viewZ - r <= nearZ || viewZ + r >= farZ) { return false; }
    float2 ndcCenter = float2(
        dot(delta, view.currentBasis.rightHalfFov.xyz) * view.currentBasis.projection.x,
        dot(delta, view.currentBasis.upHalfFov.xyz) * view.currentBasis.projection.y);
    float2 rInvHalf = r * float2(
        rsqrt(max(dot(view.currentBasis.rightHalfFov.xyz, view.currentBasis.rightHalfFov.xyz), 1e-12)),
        rsqrt(max(dot(view.currentBasis.upHalfFov.xyz, view.currentBasis.upHalfFov.xyz), 1e-12)));
    float2 lo, hi;
    if (view.currentBasis.upHalfFov.w > 0.5) {
        lo = ndcCenter - rInvHalf;
        hi = ndcCenter + rInvHalf;
    } else {
        // Interval division with strictly positive depth. Includes off-axis
        // perspective growth and handles reflected/nonuniform instances.
        float2 loNum = ndcCenter - rInvHalf;
        float2 hiNum = ndcCenter + rInvHalf;
        float2 a = loNum / (viewZ - r), b = loNum / (viewZ + r);
        float2 d = hiNum / (viewZ - r), e = hiNum / (viewZ + r);
        lo = min(a, b);
        hi = max(d, e);
    }
    float2 jitter = view.frame.z != 0u ? view.jitter.xy : float2(0.0);
    lower = (float2(lo.x, -hi.y) * 0.5 + 0.5) * viewport - jitter - 0.0625;
    upper = (float2(hi.x, -lo.y) * 0.5 + 0.5) * viewport - jitter + 0.0625;
    return all(isfinite(lower)) && all(isfinite(upper)) &&
        all(lower >= -32.0) && all(upper <= viewport + 32.0);
}

// A projected enclosing sphere bounds every triangle bbox, but a large sphere
// does not imply any large triangle. Only accept SW here; uncertainty falls back.
bool streamSphereFitsSoftware(StreamClusterCullInfo cull, ViewConstants view, float2 viewport, float maxPixels)
{
    float2 lower, upper;
    return streamProjectClusterSphereBounds(cull, view, viewport, lower, upper) &&
        all(upper - lower <= maxPixels);
}

// Fused O(1) SW/HW classification (UE6-style): classifies strictly clip-free,
// int32-overflow-free small-triangle clusters to SW without per-vertex classification.
public bool streamSphereFusedSoftware(StreamClusterCullInfo cull, ViewConstants view, float2 viewport,
    float maxPixels, uint triangleCount)
{
    float2 lower, upper;
    if (!streamProjectClusterSphereBounds(cull, view, viewport, lower, upper)) {
        return false;
    }
    float spherePx = max(upper.x - lower.x, upper.y - lower.y);
    // Hard 96 px cap guarantees int32 edge products (96 * 256)^2 = 604M < 2^31
    // are strictly overflow-free for all subpixelBits <= 8.
    if (spherePx > 96.0) { return false; }
    if (isfinite(cull.maxEdgeLength) && cull.maxEdgeLength > 0.0 && cull.rawSphereRadius > 1e-6) {
        float estTriPx = spherePx * min(1.0, cull.maxEdgeLength / (2.0 * cull.rawSphereRadius));
        return estTriPx <= maxPixels;
    }
    float scaleFactor = clamp(0.65 * sqrt(float(max(triangleCount, 1u))), 1.0, 8.0);
    return spherePx <= maxPixels * scaleFactor;
}

// Compact 64 B current-frame world transform + metadata (omits prevWorld0..3 to keep VGPR/LDS lean).
public struct StreamRasterWorldInfo
{
    public float3 world0;
    public uint pageIndex;
    public float3 world1;
    public uint gpuSceneInstanceIndex;
    public float3 world2;
    public uint materialIndex;
    public float3 world3;
    public uint flags;
};

// Geometry-only cluster loader for prebinned/already-visible raster & tessellation
// stages: skips params struct copy, bounding-sphere transform, frustum/cone/HZB
// culling, page requests, and unused prevWorld0..3 reads.
public bool loadStreamRasterClusterWithWorld(uint localRecordIndex, GPUDrivenStreamAssetPush push,
    out StreamRasterCluster output, out StreamRasterWorldInfo outWorld)
{
    output = (StreamRasterCluster)0;
    outWorld = (StreamRasterWorldInfo)0;
    StructuredBuffer<uint> pageWords =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    StructuredBuffer<GPUDrivenStreamAssetActiveHeader> activeHeader =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveHeader>>(push.activeHeaderBuffer));
    StructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer));
    StructuredBuffer<GPUDrivenStreamAssetParams> paramsBuffer =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetParams>>(push.paramsBuffer));
    StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rasterBindingsBuffer =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));

    uint tasks = paramsBuffer[0].drawTaskCount / kMeshletTriangleChunkCount;
    uint recordBase = rasterBindingsBuffer[0].visibleRecordBase;
    uint recordCapacity = rasterBindingsBuffer[0].visibleRecordCapacity;
    uint recordIndex = 0u;
    if (localRecordIndex >= tasks || !resolveVisibilityRecordIndex(
            localRecordIndex,
            recordBase,
            recordCapacity != 0u ? recordCapacity : tasks,
            recordIndex)) {
        return false;
    }

    uint maxActiveGroupClusters = max(activeHeader[0].maxActiveGroupClusters, 1u);
    uint activeGroupIndex = (maxActiveGroupClusters & (maxActiveGroupClusters - 1u)) == 0u
        ? (localRecordIndex >> firstbitlow(maxActiveGroupClusters))
        : (localRecordIndex / maxActiveGroupClusters);
    uint clusterIndex = localRecordIndex - activeGroupIndex * maxActiveGroupClusters;
    if (activeGroupIndex >= min(activeHeader[0].activeGroupCount, activeHeader[0].activeGroupCapacity)) {
        return false;
    }

    uint pageIndex = activeGroups[activeGroupIndex].pageIndex;
    uint instanceIndex = activeGroups[activeGroupIndex].gpuSceneInstanceIndex;
    uint groupFlags = activeGroups[activeGroupIndex].flags;
    if (pageIndex >= paramsBuffer[0].scenePageCount ||
        instanceIndex == kInvalidClusterIndex ||
        clusterIndex >= activeGroups[activeGroupIndex].clusterCount ||
        clusterIndex >= 32u ||
        (groupFlags & (kActiveGroupLoadRequest | kActiveGroupUnloadRequest)) != 0u ||
        ((activeGroups[activeGroupIndex].clusterSelectionMask >> clusterIndex) & 1u) == 0u) {
        return false;
    }

    uint instanceFlags = 0u;
    if ((groupFlags & (kStreamAssemblyGroupFlagPart | kStreamAssemblyGroupFlagHasMatFlags)) ==
        (kStreamAssemblyGroupFlagPart | kStreamAssemblyGroupFlagHasMatFlags)) {
        // Assembly parts carry validated material flags in group.flags; skip random GPUScene read.
        instanceFlags = resolveStreamGroupInstanceFlags(groupFlags, 0u);
    } else {
        uint instanceBufferHandle = rasterBindingsBuffer[0].gpuSceneInstanceBuffer;
        if (instanceBufferHandle != 0xffffffffu) {
            StructuredBuffer<GPUDrivenPreviewInstance> instances =
                resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(instanceBufferHandle));
            uint count, stride;
            instances.GetDimensions(count, stride);
            if (instanceIndex >= count) { return false; }
            instanceFlags = instances[instanceIndex].identity.w;
        }
        instanceFlags = resolveStreamGroupInstanceFlags(groupFlags, instanceFlags);
    }

    GPUDrivenStreamAssetPageTableEntry pageEntry = pageTable[pageIndex];
    uint pageState = streamPageState(pageEntry);
    uint pageDeviceOffset = streamPageDeviceOffset(pageEntry);
    uint pageBufferBytes = paramsBuffer[0].pageBufferBytes;
    if ((pageState != kStreamStateResident && pageState != kStreamStateLockedFallback) ||
        pageDeviceOffset == kInvalidStreamDeviceOffset ||
        pageBufferBytes < kPayloadHeaderBytes ||
        pageDeviceOffset > pageBufferBytes - kPayloadHeaderBytes) {
        return false;
    }

    uint pageWord = pageDeviceOffset / 4u;
    uint payloadBytes = pageWords[pageWord + 12u];
    uint clusterCount = pageWords[pageWord + 2u];
    uint payloadVertexCount = pageWords[pageWord + 3u];
    uint triangleIndexCount = pageWords[pageWord + 4u];
    uint attributeFlags = pageWords[pageWord + 14u];
    uint positionFormat = pageWords[pageWord + 20u];
    if (payloadBytes < kPayloadHeaderBytes ||
        payloadBytes > pageBufferBytes ||
        pageDeviceOffset > pageBufferBytes - payloadBytes ||
        clusterIndex >= clusterCount ||
        (attributeFlags & kPayloadAttributePosition) == 0u ||
        (positionFormat != kPayloadFormatFloat32x4 && positionFormat != kPayloadFormatFloat32x3)) {
        return false;
    }

    uint clusterOffsetBytes = pageWords[pageWord + 9u];
    uint positionOffsetBytes = pageWords[pageWord + 10u];
    uint triangleOffsetBytes = pageWords[pageWord + 11u];
    bool stride3 = positionFormat == kPayloadFormatFloat32x3;
    uint positionStrideWords = stride3 ? 3u : 4u;
    if ((clusterOffsetBytes & 3u) != 0u ||
        (positionOffsetBytes & 3u) != 0u ||
        !streamPayloadArrayRangeValid(clusterOffsetBytes, clusterCount, kPayloadClusterBytes, payloadBytes) ||
        !streamPayloadArrayRangeValid(positionOffsetBytes, payloadVertexCount, positionStrideWords * 4u, payloadBytes) ||
        !streamPayloadRangeValid(triangleOffsetBytes, triangleIndexCount, payloadBytes)) {
        return false;
    }
    uint clusterWord = pageWord + clusterOffsetBytes / 4u + clusterIndex * kPayloadClusterWords;
    uint vertexOffset = pageWords[clusterWord + 0u];
    uint vertexCount = pageWords[clusterWord + 1u];
    uint triangleOffset = pageWords[clusterWord + 2u];
    uint clusterTriangleCount = pageWords[clusterWord + 3u];
    if (vertexCount == 0u ||
        vertexCount > kMaxMeshletVertices ||
        vertexOffset > payloadVertexCount ||
        vertexCount > payloadVertexCount - vertexOffset ||
        clusterTriangleCount > kMaxMeshletTriangles ||
        triangleOffset > triangleIndexCount ||
        clusterTriangleCount * 3u > triangleIndexCount - triangleOffset) {
        return false;
    }

    float3 w0 = activeGroups[activeGroupIndex].world0.xyz;
    float3 w1 = activeGroups[activeGroupIndex].world1.xyz;
    float3 w2 = activeGroups[activeGroupIndex].world2.xyz;
    float3 w3 = activeGroups[activeGroupIndex].world3.xyz;
    bool reflected = dot(cross(w0, w1), w2) < 0.0;

    output.groupIndex = activeGroupIndex;
    output.pageWord = pageWord;
    output.positionWord = pageWord + positionOffsetBytes / 4u + vertexOffset * positionStrideWords;
    output.vertexOffset = vertexOffset;
    output.triangleBaseByte = pageDeviceOffset + triangleOffsetBytes + triangleOffset;
    output.recordIndex = recordIndex;
    output.instanceFlags = instanceFlags;
    output.packedMeta = packStreamClusterMeta(vertexCount, clusterTriangleCount, clusterIndex, stride3, reflected);
    output.viewConstantsBuffer = rasterBindingsBuffer[0].viewConstantsBuffer;
    outWorld.world0 = w0;
    outWorld.pageIndex = pageIndex;
    outWorld.world1 = w1;
    outWorld.gpuSceneInstanceIndex = instanceIndex;
    outWorld.world2 = w2;
    outWorld.materialIndex = activeGroups[activeGroupIndex].materialIndex;
    outWorld.world3 = w3;
    outWorld.flags = groupFlags;
    return true;
}

public bool loadStreamRasterCluster(uint localRecordIndex, GPUDrivenStreamAssetPush push, out StreamRasterCluster output)
{
    StreamRasterWorldInfo ignoredWorld;
    return loadStreamRasterClusterWithWorld(localRecordIndex, push, output, ignoredWorld);
}

// Fast pre-validated cluster loader for kHybridSoftwareBin consumers (already validated by
// loadStreamRasterClusterForCullFast in the same command buffer): skips paramsBuffer reads,
// 9-word payload header re-validation, and all 32-bit integer divisions.
public bool loadStreamRasterClusterPrevalidated(uint localRecordIndex, GPUDrivenStreamAssetPush push,
    out StreamRasterCluster output, out StreamRasterWorldInfo outWorld)
{
    output = (StreamRasterCluster)0;
    outWorld = (StreamRasterWorldInfo)0;
    StructuredBuffer<GPUDrivenStreamAssetActiveHeader> activeHeader =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveHeader>>(push.activeHeaderBuffer));
    uint maxActiveGroupClusters = max(activeHeader[0].maxActiveGroupClusters, 1u);
    uint activeGroupIndex = (maxActiveGroupClusters & (maxActiveGroupClusters - 1u)) == 0u
        ? (localRecordIndex >> firstbitlow(maxActiveGroupClusters))
        : (localRecordIndex / maxActiveGroupClusters);
    uint clusterIndex = localRecordIndex - activeGroupIndex * maxActiveGroupClusters;
    if (activeGroupIndex >= min(activeHeader[0].activeGroupCount, activeHeader[0].activeGroupCapacity)) {
        return false;
    }

    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    uint pageIndex = activeGroups[activeGroupIndex].pageIndex;
    uint groupFlags = activeGroups[activeGroupIndex].flags;
    uint instanceIndex = activeGroups[activeGroupIndex].gpuSceneInstanceIndex;
    float3 w0 = activeGroups[activeGroupIndex].world0.xyz;
    float3 w1 = activeGroups[activeGroupIndex].world1.xyz;
    float3 w2 = activeGroups[activeGroupIndex].world2.xyz;
    float3 w3 = activeGroups[activeGroupIndex].world3.xyz;

    StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rasterBindingsBuffer =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
    uint recordBase = rasterBindingsBuffer[0].visibleRecordBase;
    uint viewConstantsBuffer = rasterBindingsBuffer[0].viewConstantsBuffer;

    uint instanceFlags = 0u;
    if ((groupFlags & (kStreamAssemblyGroupFlagPart | kStreamAssemblyGroupFlagHasMatFlags)) ==
        (kStreamAssemblyGroupFlagPart | kStreamAssemblyGroupFlagHasMatFlags)) {
        instanceFlags = resolveStreamGroupInstanceFlags(groupFlags, 0u);
    } else {
        uint instanceBufferHandle = rasterBindingsBuffer[0].gpuSceneInstanceBuffer;
        if (instanceBufferHandle != 0xffffffffu) {
            StructuredBuffer<GPUDrivenPreviewInstance> instances =
                resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(instanceBufferHandle));
            instanceFlags = instances[instanceIndex].identity.w;
        }
        instanceFlags = resolveStreamGroupInstanceFlags(groupFlags, instanceFlags);
    }

    StructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer));
    uint pageDeviceOffset = streamPageDeviceOffset(pageTable[pageIndex]);
    uint pageWord = pageDeviceOffset >> 2u;

    StructuredBuffer<uint> pageWords =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    uint clusterOffsetBytes = pageWords[pageWord + 9u];
    uint positionOffsetBytes = pageWords[pageWord + 10u];
    uint triangleOffsetBytes = pageWords[pageWord + 11u];
    bool stride3 = pageWords[pageWord + 20u] == kPayloadFormatFloat32x3;
    uint positionStrideWords = stride3 ? 3u : 4u;

    uint clusterWord = pageWord + (clusterOffsetBytes >> 2u) + clusterIndex * kPayloadClusterWords;
    uint vertexOffset = pageWords[clusterWord + 0u];
    uint vertexCount = pageWords[clusterWord + 1u];
    uint triangleOffset = pageWords[clusterWord + 2u];
    uint clusterTriangleCount = pageWords[clusterWord + 3u];
    if (vertexCount == 0u || vertexCount > kMaxMeshletVertices || clusterTriangleCount > kMaxMeshletTriangles) {
        return false;
    }

    bool reflected = dot(cross(w0, w1), w2) < 0.0;
    output.groupIndex = activeGroupIndex;
    output.pageWord = pageWord;
    output.positionWord = pageWord + (positionOffsetBytes >> 2u) + vertexOffset * positionStrideWords;
    output.vertexOffset = vertexOffset;
    output.triangleBaseByte = pageDeviceOffset + triangleOffsetBytes + triangleOffset;
    output.recordIndex = recordBase + localRecordIndex;
    output.instanceFlags = instanceFlags;
    output.packedMeta = packStreamClusterMeta(vertexCount, clusterTriangleCount, clusterIndex, stride3, reflected);
    output.viewConstantsBuffer = viewConstantsBuffer;
    outWorld.world0 = w0;
    outWorld.pageIndex = pageIndex;
    outWorld.world1 = w1;
    outWorld.gpuSceneInstanceIndex = instanceIndex;
    outWorld.world2 = w2;
    outWorld.materialIndex = 0u;
    outWorld.world3 = w3;
    outWorld.flags = groupFlags;
    return true;
}

public bool loadStreamRasterClusterForCull(uint localRecordIndex, bool testVisibility, bool publishRecord,
    GPUDrivenStreamAssetPush push, out StreamRasterCluster output, out StreamClusterCullInfo cullInfo, out bool retryLate)
{
    retryLate = false;
    output = (StreamRasterCluster)0;
    cullInfo = (StreamClusterCullInfo)0;
    StructuredBuffer<uint> pageWords =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    StructuredBuffer<GPUDrivenStreamAssetActiveHeader> activeHeader =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveHeader>>(push.activeHeaderBuffer));
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable =
        resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer));
    StructuredBuffer<GPUDrivenStreamAssetParams> paramsBuffer =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetParams>>(push.paramsBuffer));
    RWStructuredBuffer<uint> requests =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.requestBuffer));
    StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rasterBindingsBuffer =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));

    GPUDrivenStreamAssetParams params = paramsBuffer[0];
    GPUDrivenStreamAssetRasterBindings rasterBindings = rasterBindingsBuffer[0];
    if (localRecordIndex >= params.drawTaskCount / kMeshletTriangleChunkCount) { return false; }
    uint recordCapacity = rasterBindings.visibleRecordCapacity != 0u
        ? rasterBindings.visibleRecordCapacity
        : params.drawTaskCount / kMeshletTriangleChunkCount;
    uint recordIndex = 0u;
    if (!resolveVisibilityRecordIndex(
            localRecordIndex,
            rasterBindings.visibleRecordBase,
            recordCapacity,
            recordIndex)) {
        return false;
    }

    GPUDrivenStreamAssetActiveHeader header = activeHeader[0];
    uint maxActiveGroupClusters = max(header.maxActiveGroupClusters, 1u);
    uint activeGroupIndex = localRecordIndex / maxActiveGroupClusters;
    uint clusterIndex = localRecordIndex - activeGroupIndex * maxActiveGroupClusters;
    uint activeGroupCount = min(header.activeGroupCount, header.activeGroupCapacity);
    if (activeGroupIndex >= activeGroupCount) {
        return false;
    }

    GPUDrivenStreamAssetActiveGroup group = activeGroups[activeGroupIndex];
    uint instanceFlags = 0u;
    if (rasterBindings.gpuSceneInstanceBuffer != 0xffffffffu) {
        StructuredBuffer<GPUDrivenPreviewInstance> instances =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(rasterBindings.gpuSceneInstanceBuffer));
        uint count, stride;
        instances.GetDimensions(count, stride);
        if (group.gpuSceneInstanceIndex >= count) { return false; }
        instanceFlags = instances[group.gpuSceneInstanceIndex].identity.w;
    }
    instanceFlags = resolveStreamGroupInstanceFlags(group.flags, instanceFlags);
    if (group.pageIndex >= params.scenePageCount ||
        group.gpuSceneInstanceIndex == kInvalidClusterIndex ||
        clusterIndex >= group.clusterCount ||
        clusterIndex >= 32u) {
        return false;
    }
    if ((group.flags & kActiveGroupLoadRequest) != 0u) {
        if (testVisibility && clusterIndex == 0u) {
            requestStreamPageLoad(pageTable, requests, params, group.pageIndex);
        }
        return false;
    }
    if ((group.flags & kActiveGroupUnloadRequest) != 0u) {
        if (testVisibility && clusterIndex == 0u) {
            requestStreamPageUnload(requests, params, group.pageIndex);
        }
        return false;
    }

    GPUDrivenStreamAssetPageTableEntry pageEntry = pageTable[group.pageIndex];
    uint pageState = streamPageState(pageEntry);
    uint pageDeviceOffset = streamPageDeviceOffset(pageEntry);
    if (((group.clusterSelectionMask >> clusterIndex) & 1u) == 0u ||
        ((pageState != kStreamStateResident && pageState != kStreamStateLockedFallback) ||
        pageDeviceOffset == kInvalidStreamDeviceOffset)) {
        if (testVisibility && clusterIndex == 0u) {
            requestStreamPageLoad(pageTable, requests, params, group.pageIndex);
        }
        return false;
    }
    if (params.pageBufferBytes < kPayloadHeaderBytes ||
        pageDeviceOffset > params.pageBufferBytes - kPayloadHeaderBytes) {
        return false;
    }

    uint pageWord = pageDeviceOffset / 4u;
    uint payloadBytes = pageWords[pageWord + 12u];
    if (payloadBytes < kPayloadHeaderBytes ||
        payloadBytes > params.pageBufferBytes ||
        pageDeviceOffset > params.pageBufferBytes - payloadBytes) {
        return false;
    }
    uint clusterCount = pageWords[pageWord + 2u];
    uint payloadVertexCount = pageWords[pageWord + 3u];
    uint triangleIndexCount = pageWords[pageWord + 4u];
    uint attributeFlags = pageWords[pageWord + 14u];
    uint positionFormat = pageWords[pageWord + 20u];
    if (clusterIndex >= clusterCount ||
        (attributeFlags & kPayloadAttributePosition) == 0u ||
        (positionFormat != kPayloadFormatFloat32x4 && positionFormat != kPayloadFormatFloat32x3)) {
        return false;
    }

    uint clusterOffsetBytes = pageWords[pageWord + 9u];
    uint positionOffsetBytes = pageWords[pageWord + 10u];
    uint triangleOffsetBytes = pageWords[pageWord + 11u];
    bool stride3 = positionFormat == kPayloadFormatFloat32x3;
    uint positionStrideWords = stride3 ? 3u : 4u;
    if ((clusterOffsetBytes & 3u) != 0u ||
        (positionOffsetBytes & 3u) != 0u ||
        !streamPayloadArrayRangeValid(
            clusterOffsetBytes,
            clusterCount,
            kPayloadClusterBytes,
            payloadBytes) ||
        !streamPayloadArrayRangeValid(
            positionOffsetBytes,
            payloadVertexCount,
            positionStrideWords * 4u,
            payloadBytes) ||
        !streamPayloadRangeValid(
            triangleOffsetBytes,
            triangleIndexCount,
            payloadBytes)) {
        return false;
    }
    uint clusterWord = pageWord + clusterOffsetBytes / 4u +
        clusterIndex * kPayloadClusterWords;
    uint vertexOffset = pageWords[clusterWord + 0u];
    uint vertexCount = pageWords[clusterWord + 1u];
    uint triangleOffset = pageWords[clusterWord + 2u];
    uint clusterTriangleCount = pageWords[clusterWord + 3u];
    if (vertexCount == 0u ||
        vertexCount > kMaxMeshletVertices ||
        vertexOffset > payloadVertexCount ||
        vertexCount > payloadVertexCount - vertexOffset ||
        clusterTriangleCount > kMaxMeshletTriangles ||
        triangleOffset > triangleIndexCount ||
        clusterTriangleCount * 3u > triangleIndexCount - triangleOffset) {
        return false;
    }
    float3 localSphereCenter = float3(
        asfloat(pageWords[clusterWord + 12u]),
        asfloat(pageWords[clusterWord + 13u]),
        asfloat(pageWords[clusterWord + 14u]));
    float rawSphereRadius = asfloat(pageWords[clusterWord + 15u]);
    bool isAssemblyPart = (group.flags & kStreamAssemblyGroupFlagPart) != 0u;
    StreamSkinningInstanceHeader skinHeader = isAssemblyPart
        ? (StreamSkinningInstanceHeader)0
        : loadStreamSkinInstance(rasterBindings.skinInstancesBuffer, group.gpuSceneInstanceIndex);
    bool isSkinned = (skinHeader.flags & kStreamSkinFlagEnabled) != 0u;
    float skinBoundsPad = isSkinned ? max(skinHeader.boundsPadding, 0.0) : 0.0;
    float localSphereRadius = max(rawSphereRadius, 0.0) + skinBoundsPad;
    float3 worldSphereCenter =
        group.world0.xyz * localSphereCenter.x +
        group.world1.xyz * localSphereCenter.y +
        group.world2.xyz * localSphereCenter.z +
        group.world3.xyz;
    float worldScale = conservativeTransformScale(group.world0.xyz, group.world1.xyz, group.world2.xyz);
    float worldSphereRadius = localSphereRadius * worldScale + rasterBindings.displacementBound;
    ViewCameraConstants rasterCamera = currentStreamCamera(params);
    if (testVisibility && (rasterBindings.cullingFlags & kCullMeshletFrustum) != 0u &&
        !streamSphereInsideFrustum(
            worldSphereCenter,
            worldSphereRadius,
            rasterCamera)) {
        return false;
    }

    bool reflected = dot(cross(group.world0.xyz, group.world1.xyz), group.world2.xyz) < 0.0;
    float coneCutoff = asfloat(pageWords[clusterWord + 19u]);
    if (testVisibility && !isSkinned && rasterBindings.displacementBound == 0.0 && (instanceFlags & kInstanceDoubleSided) == 0u &&
        (rasterBindings.cullingFlags & kCullMeshletNormalCone) != 0u && coneCutoff < 0.9999) {
        float3 localConeApex = float3(
            asfloat(pageWords[clusterWord + 16u]),
            asfloat(pageWords[clusterWord + 17u]),
            asfloat(pageWords[clusterWord + 18u]));
        float3 localConeAxis = float3(
            asfloat(pageWords[clusterWord + 20u]),
            asfloat(pageWords[clusterWord + 21u]),
            asfloat(pageWords[clusterWord + 22u]));
        float3 worldConeApex =
            group.world0.xyz * localConeApex.x +
            group.world1.xyz * localConeApex.y +
            group.world2.xyz * localConeApex.z +
            group.world3.xyz;
        float3 worldConeAxis = transformStreamNormal(
            group,
            localConeAxis,
            float3(0.0, 0.0, 1.0));
        // Cofactors include the determinant sign. Match the corrected raster
        // winding without changing authored normals used by material shading.
        if (reflected) {
            worldConeAxis = -worldConeAxis;
        }
        float3 viewDirection = safeNormalize(
            worldConeApex - rasterCamera.eye.xyz,
            -worldConeAxis);
        if (dot(viewDirection, worldConeAxis) >= coneCutoff) {
            return false;
        }
    }

    StructuredBuffer<uint> visibilityStates =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(rasterBindings.instanceVisibilityBuffer));
    uint instanceVisState = isAssemblyPart
        ? ((group.flags & kStreamAssemblyGroupFlagLateRecovered) != 0u
            ? kStreamInstanceVisLateVisible : kStreamInstanceVisEarlyVisible)
        : visibilityStates[group.gpuSceneInstanceIndex];
    if (testVisibility && !streamClusterVisibleInOcclusionPhase(worldSphereCenter, worldSphereRadius,
        instanceVisState, params, rasterBindings, push, retryLate,
        (instanceFlags & kInstanceToonOverlay) != 0u)) {
        return false;
    }

    RWStructuredBuffer<CompactStreamVisibleRecord> visibleClusters =
        resolveUniform(ResourceHandle<RWStructuredBuffer<CompactStreamVisibleRecord>>(rasterBindings.visibleClusterBuffer));
    if (publishRecord) {
        uint flags = ((instanceFlags & kInstanceDoubleSided) != 0u ? kCompactStreamRecordDoubleSided : 0u) |
            ((instanceFlags & kInstanceAlphaMasked) != 0u ? kCompactStreamRecordAlphaMasked : 0u);
        visibleClusters[localRecordIndex] = packStreamVisibleRecord(activeGroupIndex, clusterIndex, flags);
    }

    output.groupIndex = activeGroupIndex;
    output.pageWord = pageWord;
    output.positionWord = pageWord + positionOffsetBytes / 4u + vertexOffset * positionStrideWords;
    output.vertexOffset = vertexOffset;
    output.triangleBaseByte = pageDeviceOffset + triangleOffsetBytes + triangleOffset;
    output.recordIndex = recordIndex;
    output.instanceFlags = instanceFlags;
    output.packedMeta = packStreamClusterMeta(vertexCount, clusterTriangleCount, clusterIndex, stride3, reflected);
    output.viewConstantsBuffer = rasterBindings.viewConstantsBuffer;
    // Include cancellation in local-to-world arithmetic in the fast-path
    // slack; the culling sphere and exact classifier remain unchanged.
    float3 affineMagnitude = abs(group.world0.xyz * localSphereCenter.x) +
        abs(group.world1.xyz * localSphereCenter.y) + abs(group.world2.xyz * localSphereCenter.z) + abs(group.world3.xyz);
    float affineSlack = max(max(affineMagnitude.x, affineMagnitude.y), affineMagnitude.z) * 0.000002;
    cullInfo.worldSphere = float4(worldSphereCenter, worldSphereRadius + affineSlack);
    cullInfo.classificationFlags = rasterBindings.classificationFlags |
        ((!isfinite(rawSphereRadius) || rawSphereRadius < 0.0) ? kStreamClassificationDisableMetadata : 0u);
    cullInfo.forceHardware = (instanceFlags & (kInstanceAlphaCoverage | kInstanceToonOverlay)) != 0u || rasterBindings.tessellationBuffer != 0xffffffffu;
    cullInfo.maxEdgeLength = asfloat(pageWords[clusterWord + 9u]);
    cullInfo.rawSphereRadius = rawSphereRadius;
    return true;
}

// Fast workgroup-cached cluster cull loader used by ClusterCulling.slang:
// eliminates per-thread 560 B paramsBuffer[0] copies, camera basis trig/sqrt,
// and per-cluster HZB mip loops while preserving exact fault & visibility contracts.
public bool loadStreamRasterClusterForCullFast(uint localRecordIndex, StreamCullWorkgroupCache cache,
    GPUDrivenStreamAssetPush push, out StreamRasterCluster output, out StreamClusterCullInfo cullInfo, out bool retryLate)
{
    retryLate = false;
    output = (StreamRasterCluster)0;
    cullInfo = (StreamClusterCullInfo)0;

    if (localRecordIndex >= cache.maxRecordCount) { return false; }
    uint recordIndex = 0u;
    if (!resolveVisibilityRecordIndex(localRecordIndex, cache.recordBase, cache.recordCapacity, recordIndex)) {
        return false;
    }

    uint maxActiveGroupClusters = cache.maxActiveGroupClusters;
    uint activeGroupIndex = localRecordIndex / maxActiveGroupClusters;
    uint clusterIndex = localRecordIndex - activeGroupIndex * maxActiveGroupClusters;
    if (activeGroupIndex >= cache.activeGroupCount) {
        return false;
    }

    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    GPUDrivenStreamAssetActiveGroup group = activeGroups[activeGroupIndex];
    uint instanceFlags = 0u;
    if ((group.flags & (kStreamAssemblyGroupFlagPart | kStreamAssemblyGroupFlagHasMatFlags)) ==
        (kStreamAssemblyGroupFlagPart | kStreamAssemblyGroupFlagHasMatFlags)) {
        instanceFlags = resolveStreamGroupInstanceFlags(group.flags, 0u);
    } else {
        if (cache.gpuSceneInstanceBuffer != 0xffffffffu) {
            if (group.gpuSceneInstanceIndex >= cache.instanceCount) { return false; }
            StructuredBuffer<GPUDrivenPreviewInstance> instances =
                resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(cache.gpuSceneInstanceBuffer));
            instanceFlags = instances[group.gpuSceneInstanceIndex].identity.w;
        }
        instanceFlags = resolveStreamGroupInstanceFlags(group.flags, instanceFlags);
    }
    if (group.pageIndex >= cache.scenePageCount ||
        group.gpuSceneInstanceIndex == kInvalidClusterIndex ||
        clusterIndex >= group.clusterCount ||
        clusterIndex >= 32u) {
        return false;
    }

    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable =
        resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(push.pageTableBuffer));
    if ((group.flags & (kActiveGroupLoadRequest | kActiveGroupUnloadRequest)) != 0u) {
        if (clusterIndex == 0u) {
            StructuredBuffer<GPUDrivenStreamAssetParams> paramsBuffer =
                resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetParams>>(push.paramsBuffer));
            RWStructuredBuffer<uint> requests =
                resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.requestBuffer));
            if ((group.flags & kActiveGroupLoadRequest) != 0u) {
                requestStreamPageLoad(pageTable, requests, paramsBuffer[0], group.pageIndex);
            } else {
                requestStreamPageUnload(requests, paramsBuffer[0], group.pageIndex);
            }
        }
        return false;
    }

    GPUDrivenStreamAssetPageTableEntry pageEntry = pageTable[group.pageIndex];
    uint pageState = streamPageState(pageEntry);
    uint pageDeviceOffset = streamPageDeviceOffset(pageEntry);
    if (((group.clusterSelectionMask >> clusterIndex) & 1u) == 0u ||
        ((pageState != kStreamStateResident && pageState != kStreamStateLockedFallback) ||
        pageDeviceOffset == kInvalidStreamDeviceOffset)) {
        if (clusterIndex == 0u) {
            StructuredBuffer<GPUDrivenStreamAssetParams> paramsBuffer =
                resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetParams>>(push.paramsBuffer));
            RWStructuredBuffer<uint> requests =
                resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.requestBuffer));
            requestStreamPageLoad(pageTable, requests, paramsBuffer[0], group.pageIndex);
        }
        return false;
    }
    if (cache.pageBufferBytes < kPayloadHeaderBytes ||
        pageDeviceOffset > cache.pageBufferBytes - kPayloadHeaderBytes) {
        return false;
    }

    StructuredBuffer<uint> pageWords =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    uint pageWord = pageDeviceOffset / 4u;
    uint payloadBytes = pageWords[pageWord + 12u];
    if (payloadBytes < kPayloadHeaderBytes ||
        payloadBytes > cache.pageBufferBytes ||
        pageDeviceOffset > cache.pageBufferBytes - payloadBytes) {
        return false;
    }
    uint clusterCount = pageWords[pageWord + 2u];
    uint payloadVertexCount = pageWords[pageWord + 3u];
    uint triangleIndexCount = pageWords[pageWord + 4u];
    uint attributeFlags = pageWords[pageWord + 14u];
    uint positionFormat = pageWords[pageWord + 20u];
    if (clusterIndex >= clusterCount ||
        (attributeFlags & kPayloadAttributePosition) == 0u ||
        (positionFormat != kPayloadFormatFloat32x4 && positionFormat != kPayloadFormatFloat32x3)) {
        return false;
    }

    uint clusterOffsetBytes = pageWords[pageWord + 9u];
    uint positionOffsetBytes = pageWords[pageWord + 10u];
    uint triangleOffsetBytes = pageWords[pageWord + 11u];
    bool stride3 = positionFormat == kPayloadFormatFloat32x3;
    uint positionStrideWords = stride3 ? 3u : 4u;
    if ((clusterOffsetBytes & 3u) != 0u ||
        (positionOffsetBytes & 3u) != 0u ||
        !streamPayloadArrayRangeValid(clusterOffsetBytes, clusterCount, kPayloadClusterBytes, payloadBytes) ||
        !streamPayloadArrayRangeValid(positionOffsetBytes, payloadVertexCount, positionStrideWords * 4u, payloadBytes) ||
        !streamPayloadRangeValid(triangleOffsetBytes, triangleIndexCount, payloadBytes)) {
        return false;
    }
    uint clusterWord = pageWord + clusterOffsetBytes / 4u + clusterIndex * kPayloadClusterWords;
    uint vertexOffset = pageWords[clusterWord + 0u];
    uint vertexCount = pageWords[clusterWord + 1u];
    uint triangleOffset = pageWords[clusterWord + 2u];
    uint clusterTriangleCount = pageWords[clusterWord + 3u];
    if (vertexCount == 0u ||
        vertexCount > kMaxMeshletVertices ||
        vertexOffset > payloadVertexCount ||
        vertexCount > payloadVertexCount - vertexOffset ||
        clusterTriangleCount > kMaxMeshletTriangles ||
        triangleOffset > triangleIndexCount ||
        clusterTriangleCount * 3u > triangleIndexCount - triangleOffset) {
        return false;
    }

    float3 localSphereCenter = float3(
        asfloat(pageWords[clusterWord + 12u]),
        asfloat(pageWords[clusterWord + 13u]),
        asfloat(pageWords[clusterWord + 14u]));
    float rawSphereRadius = asfloat(pageWords[clusterWord + 15u]);
    bool isAssemblyPart = (group.flags & kStreamAssemblyGroupFlagPart) != 0u;
    bool isSkinned = false;
    float skinBoundsPad = 0.0;
    if (!isAssemblyPart && cache.skinInstancesBuffer != 0xffffffffu) {
        StreamSkinningInstanceHeader skinHeader = loadStreamSkinInstance(cache.skinInstancesBuffer, group.gpuSceneInstanceIndex);
        isSkinned = (skinHeader.flags & kStreamSkinFlagEnabled) != 0u;
        skinBoundsPad = isSkinned ? max(skinHeader.boundsPadding, 0.0) : 0.0;
    }
    float localSphereRadius = max(rawSphereRadius, 0.0) + skinBoundsPad;
    float3 worldSphereCenter =
        group.world0.xyz * localSphereCenter.x +
        group.world1.xyz * localSphereCenter.y +
        group.world2.xyz * localSphereCenter.z +
        group.world3.xyz;
    float worldScale = conservativeTransformScale(group.world0.xyz, group.world1.xyz, group.world2.xyz);
    float worldSphereRadius = localSphereRadius * worldScale + cache.displacementBound;

    if ((cache.cullingFlags & kCullMeshletFrustum) != 0u &&
        !streamSphereInsideFrustumCached(worldSphereCenter, worldSphereRadius, cache.currentCam)) {
        return false;
    }

    bool reflected = dot(cross(group.world0.xyz, group.world1.xyz), group.world2.xyz) < 0.0;
    float coneCutoff = asfloat(pageWords[clusterWord + 19u]);
    if (!isSkinned && cache.displacementBound == 0.0 && (instanceFlags & kInstanceDoubleSided) == 0u &&
        (cache.cullingFlags & kCullMeshletNormalCone) != 0u && coneCutoff < 0.9999) {
        float3 localConeApex = float3(
            asfloat(pageWords[clusterWord + 16u]),
            asfloat(pageWords[clusterWord + 17u]),
            asfloat(pageWords[clusterWord + 18u]));
        float3 localConeAxis = float3(
            asfloat(pageWords[clusterWord + 20u]),
            asfloat(pageWords[clusterWord + 21u]),
            asfloat(pageWords[clusterWord + 22u]));
        float3 worldConeApex =
            group.world0.xyz * localConeApex.x +
            group.world1.xyz * localConeApex.y +
            group.world2.xyz * localConeApex.z +
            group.world3.xyz;
        float3 worldConeAxis = transformStreamNormal(group, localConeAxis, float3(0.0, 0.0, 1.0));
        if (reflected) { worldConeAxis = -worldConeAxis; }
        float3 viewDirection = safeNormalize(worldConeApex - cache.currentCam.eye, -worldConeAxis);
        if (dot(viewDirection, worldConeAxis) >= coneCutoff) {
            return false;
        }
    }

    StructuredBuffer<uint> visibilityStates =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(cache.instanceVisibilityBuffer));
    uint instanceVisState = isAssemblyPart
        ? ((group.flags & kStreamAssemblyGroupFlagLateRecovered) != 0u
            ? kStreamInstanceVisLateVisible : kStreamInstanceVisEarlyVisible)
        : visibilityStates[group.gpuSceneInstanceIndex];
    bool early = push.traversalPhase == 0u;
    bool skipHzb = (instanceFlags & kInstanceToonOverlay) != 0u;
    if (skipHzb || (cache.cullingFlags & kCullMeshletHZB) == 0u) {
        if (instanceVisState != (early ? kStreamInstanceVisEarlyVisible : kStreamInstanceVisLateVisible)) {
            return false;
        }
    } else {
        if (early ? instanceVisState != kStreamInstanceVisEarlyVisible
                  : (instanceVisState != kStreamInstanceVisEarlyVisible && instanceVisState != kStreamInstanceVisLateVisible)) {
            return false;
        }
        bool deferred = instanceVisState == kStreamInstanceVisLateVisible || (cache.hzbValid != 0u &&
            streamSphereOccludedCached(worldSphereCenter, worldSphereRadius, cache.previousCam,
                cache.width, cache.height, cache.hzbMipCount, cache.hzbHandlePrev));
        if (early) {
            retryLate = deferred;
            if (deferred) { return false; }
        } else if (!deferred || streamSphereOccludedCached(worldSphereCenter, worldSphereRadius, cache.currentCam,
                cache.width, cache.height, cache.hzbMipCount, cache.hzbHandleCurr)) {
            return false;
        }
    }

    RWStructuredBuffer<CompactStreamVisibleRecord> visibleClusters =
        resolveUniform(ResourceHandle<RWStructuredBuffer<CompactStreamVisibleRecord>>(cache.visibleClusterBuffer));
    uint flags = ((instanceFlags & kInstanceDoubleSided) != 0u ? kCompactStreamRecordDoubleSided : 0u) |
        ((instanceFlags & kInstanceAlphaMasked) != 0u ? kCompactStreamRecordAlphaMasked : 0u);
    visibleClusters[localRecordIndex] = packStreamVisibleRecord(activeGroupIndex, clusterIndex, flags);

    output.groupIndex = activeGroupIndex;
    output.pageWord = pageWord;
    output.positionWord = pageWord + positionOffsetBytes / 4u + vertexOffset * positionStrideWords;
    output.vertexOffset = vertexOffset;
    output.triangleBaseByte = pageDeviceOffset + triangleOffsetBytes + triangleOffset;
    output.recordIndex = recordIndex;
    output.instanceFlags = instanceFlags;
    output.packedMeta = packStreamClusterMeta(vertexCount, clusterTriangleCount, clusterIndex, stride3, reflected);
    output.viewConstantsBuffer = cache.viewConstantsBuffer;
    float3 affineMagnitude = abs(group.world0.xyz * localSphereCenter.x) +
        abs(group.world1.xyz * localSphereCenter.y) + abs(group.world2.xyz * localSphereCenter.z) + abs(group.world3.xyz);
    float affineSlack = max(max(affineMagnitude.x, affineMagnitude.y), affineMagnitude.z) * 0.000002;
    cullInfo.worldSphere = float4(worldSphereCenter, worldSphereRadius + affineSlack);
    cullInfo.classificationFlags = cache.classificationFlags |
        ((!isfinite(rawSphereRadius) || rawSphereRadius < 0.0) ? kStreamClassificationDisableMetadata : 0u);
    cullInfo.forceHardware = (instanceFlags & (kInstanceAlphaCoverage | kInstanceToonOverlay)) != 0u || cache.tessellationBuffer != 0xffffffffu;
    cullInfo.maxEdgeLength = asfloat(pageWords[clusterWord + 9u]);
    cullInfo.rawSphereRadius = rawSphereRadius;
    return true;
}

public bool loadStreamRasterCluster(uint localRecordIndex, bool testVisibility, bool publishRecord,
    GPUDrivenStreamAssetPush push, out StreamRasterCluster output, out bool retryLate)
{
    StreamClusterCullInfo ignoredCull;
    return loadStreamRasterClusterForCull(localRecordIndex, testVisibility, publishRecord, push, output, ignoredCull, retryLate);
}

// Single unified clip projection from ViewConstants.currentBasis, shared by HW
// mesh shading, SW rasterization, tessellation, and exact classification so
// HW/SW cluster seams are bit-exact with zero per-cluster camera math.
public float4 streamProjectWorldToClip(float3 worldPosition, ViewConstants view)
{
    float3 delta = worldPosition - view.current.eye.xyz;
    float viewZ = dot(delta, view.currentBasis.forward.xyz);
    bool ortho = view.currentBasis.upHalfFov.w > 0.5;
    float nearZ = max(view.current.clipOrtho.x, 0.0001);
    float farZ = max(view.current.clipOrtho.y, nearZ + 0.0001);
    float depth = conservativeProjectDepth(viewZ, nearZ, farZ, ortho);
    float clipX = dot(delta, view.currentBasis.rightHalfFov.xyz) * view.currentBasis.projection.x;
    float clipY = dot(delta, view.currentBasis.upHalfFov.xyz) * view.currentBasis.projection.y;
    float4 clip = ortho ? float4(clipX, clipY, depth, 1.0) : float4(clipX, clipY, depth * viewZ, viewZ);
    if (view.frame.z != 0u) {
        clip.xy -= 2.0 * float2(view.jitter.x * view.currentBasis.forward.w, -view.jitter.y * view.currentBasis.rightHalfFov.w) * clip.w;
    }
    clip.y = -clip.y;
    return clip;
}

public StreamSkinningHandles loadStreamRasterSkinHandles(GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rh =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
    GPUDrivenStreamAssetRasterBindings b = rh[0];
    StreamSkinningHandles h;
    h.instancesBuffer = b.skinInstancesBuffer;
    h.bonesBuffer = b.skinBonesBuffer;
    h.weightsBuffer = b.skinWeightsBuffer;
    h.pageTableBuffer = b.skinPageTableBuffer;
    return h;
}

public float4 streamClusterClipWithView(StreamRasterCluster c, uint vertex, GPUDrivenStreamAssetPush push, ViewConstants view)
{
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> groups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    uint word = c.positionWord + vertex * c.positionStrideWords;
    float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
    uint groupIndex = c.groupIndex;
    bool isAssemblyPart = (groups[groupIndex].flags & kStreamAssemblyGroupFlagPart) != 0u;
    StreamSkinningHandles skinHandles = loadStreamRasterSkinHandles(push);
    StreamSkinningInstanceHeader skinHeader = isAssemblyPart
        ? (StreamSkinningInstanceHeader)0
        : loadStreamSkinInstance(skinHandles.instancesBuffer, groups[groupIndex].gpuSceneInstanceIndex);
    if ((skinHeader.flags & kStreamSkinFlagEnabled) != 0u) {
        local = deformStreamLocalPosition(
            skinHandles, skinHeader, groups[groupIndex].pageIndex, c.vertexOffset + vertex, false, local);
    }
    float3 world = groups[groupIndex].world0.xyz * local.x + groups[groupIndex].world1.xyz * local.y +
        groups[groupIndex].world2.xyz * local.z + groups[groupIndex].world3.xyz;
    return streamProjectWorldToClip(world, view);
}

public float4 streamClusterClip(StreamRasterCluster c, uint vertex, GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<ViewConstants> views =
        resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(c.viewConstantsBuffer));
    return streamClusterClipWithView(c, vertex, push, views[0]);
}

public uint3 streamClusterTriangle(StreamRasterCluster c, uint triangle, GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    uint address = c.triangleBaseByte + triangle * 3u;
    uint3 indices = uint3(readPageByte(pages, address), readPageByte(pages, address + 1u), readPageByte(pages, address + 2u));
    // Retain the existing malformed-index fallback in the stream HW decoder.
    uint vertexCount = c.vertexCount;
    indices = uint3(indices.x < vertexCount ? indices.x : 0u,
        indices.y < vertexCount ? indices.y : 0u, indices.z < vertexCount ? indices.z : 0u);
    // A reflected instance reverses projected winding. Keep authored front
    // faces front-facing in both hardware and software rasterization; the
    // visibility ID still names the original payload triangle for shading.
    return c.reflected ? indices.xzy : indices;
}

float2 streamClusterUv(StreamRasterCluster c, uint vertex, GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<uint> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    uint bytes = pages[c.pageWord + 12u], offset = pages[c.pageWord + 17u];
    if ((pages[c.pageWord + 14u] & kStreamPayloadAttrTexcoord0) == 0u || pages[c.pageWord + 22u] != 1u ||
        (offset & 3u) != 0u || offset > bytes || c.vertexOffset + vertex >= (bytes - offset) / 8u) { return float2(0); }
    uint uv = c.pageWord + offset / 4u + (c.vertexOffset + vertex) * 2u;
    return asfloat(uint2(pages[uv], pages[uv + 1u]));
}

bool streamClusterNormal(StreamRasterCluster c, uint vertex, GPUDrivenStreamAssetPush push, out float3 outNormal)
{
    StructuredBuffer<uint> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    uint bytes = pages[c.pageWord + 12u];
    uint flags = pages[c.pageWord + 14u];
    uint offset = pages[c.pageWord + 16u];
    uint format = pages[c.pageWord + 21u];
    uint stride = streamNormalStride(format);
    if ((flags & kStreamPayloadAttrNormal) == 0u || stride == 0u ||
        (offset & 3u) != 0u || offset > bytes || c.vertexOffset + vertex >= (bytes - offset) / stride) {
        outNormal = float3(0.0, 0.0, 1.0);
        return false;
    }
    outNormal = streamLoadNormal(pages, c.pageWord, offset, c.vertexOffset + vertex, format);
    return true;
}

// OIT and stochastic coverage share the working-space factor, texture view
// encoding and coverage program. Their grazing strengths remain independent.
CoverageResult streamMaterialCoverage(GPUDrivenStreamAssetRasterBindings bindings, uint coverageFlags,
    GPUDrivenPreviewMaterial material, float2 uv, out CoverageContext context, out float linearLuma)
{
    context.uv = uv; context.baseAlpha = 1.0;
    context.alphaMode = (coverageFlags & kInstanceAlphaMasked) != 0u ? 1.0 : 2.0;
    context.cutoff = material.params.z;
    MaterialInstanceRef reference = coverageInstanceRef(material.identity.z == 0xffffffffu ? 0u : material.identity.z);
    bool needsAlpha = true;
    if (bindings.coverageInputs != 0xffffffffu && material.identity.z != 0xffffffffu) {
        CoverageProgram program;
        program.inputs = resolveUniform(ResourceHandle<ByteAddressBuffer>(bindings.coverageInputs));
        needsAlpha = program.usesBaseAlpha(reference);
    }
    float4 baseSample = float4(1.0, 1.0, 1.0, 1.0);
    MaterialTextureInfo info = material.baseColorTexture;
    // GPUScene has already converted the factor into the working space.
    float3 workingBase = material.baseColor.rgb;
    if (needsAlpha && info.textureIndex < bindings.materialTextureCount &&
        bindings.materialTextureRemapBuffer != 0xffffffffu) {
        StructuredBuffer<uint> remap = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(bindings.materialTextureRemapBuffer));
        Texture2D<float4> texture = resolveNonUniform(ResourceHandle<Texture2D<float4>>(remap[info.textureIndex]));
        baseSample = sampleBaseColorCoverage(texture, transformMaterialUv(info, uv));
        if (context.alphaMode > 1.5 && material.textureParams.z > 0.0) {
            uint linearViews = remap[bindings.materialTextureCount + (info.textureIndex >> 5u)];
            uint linearBit = (linearViews >> (info.textureIndex & 31u)) & 1u;
            float flags = float(uint(info.transform0.w) | linearBit);
            workingBase = materialTextureModulate(workingBase, baseSample.rgb, flags);
        }
    }
    context.baseAlpha = material.baseColor.a * baseSample.a;
    CoverageResult coverage;
    if (bindings.coverageInputs != 0xffffffffu && material.identity.z != 0xffffffffu) {
        // Resolve inside the branch; never merge a buffer with an undefined arm.
        CoverageProgram program;
        program.inputs = resolveUniform(ResourceHandle<ByteAddressBuffer>(bindings.coverageInputs));
        coverage = program.evaluateCoverage(context, reference);
    } else {
        coverage = coverageFromOpacity(context, context.baseAlpha);
    }
    linearLuma = Metallic.WorkingColor::luminance(saturate(workingBase));
    return coverage;
}

// Analytical opacity evaluation for ALPHA_BLEND thin fabrics and sheer materials
// (used by OIT PPLL capture). Moderates grazing optical-depth thickening relative
// to single-layer stochastic dither so multi-layer double-sided sleeves and curved
// veil folds retain velvety silhouettes without turning into solid black outlines.
float streamAlphaOpacity(uint instanceOrMatIndex, float2 uv, float absNoV, bool frontFace,
    GPUDrivenStreamAssetPush push, bool isAssemblyPart = false)
{
    StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rh = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
    GPUDrivenStreamAssetRasterBindings bindings = rh[0];
    if (bindings.materialBuffer == 0xffffffffu) { return 1.0; }
    StructuredBuffer<GPUDrivenPreviewMaterial> materials = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewMaterial>>(bindings.materialBuffer));
    uint coverageFlags = 0u;
    uint matIndex = instanceOrMatIndex;
    if (isAssemblyPart) {
        uint matCount, matStride;
        materials.GetDimensions(matCount, matStride);
        if (matIndex >= matCount) { return 1.0; }
        coverageFlags = materials[matIndex].identity.w;
    } else {
        if (bindings.gpuSceneInstanceBuffer == 0xffffffffu) { return 1.0; }
        StructuredBuffer<GPUDrivenPreviewInstance> instances = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(bindings.gpuSceneInstanceBuffer));
        GPUDrivenPreviewInstance instance = instances[instanceOrMatIndex];
        coverageFlags = instance.identity.w;
        matIndex = instance.identity.y;
    }
    if ((coverageFlags & kInstanceAlphaCoverage) == 0u) { return 1.0; }
    GPUDrivenPreviewMaterial material = materials[matIndex];
    CoverageContext context;
    float linearLuma;
    CoverageResult coverage = streamMaterialCoverage(bindings, coverageFlags, material, uv, context, linearLuma);
    float oitGrazingStrength = material.textureParams.z * (frontFace ? 0.45 : 0.22);
    return grazingThinFabricOpacity(
        coverage.opacity, absNoV, linearLuma, oitGrazingStrength, material.textureParams.w);
}

// Alpha is evaluated before depth/visibility writes. Masked and blended
// clusters bypass the software queue, which has no material coverage stage.
bool streamAlphaAccepts(uint instanceOrMatIndex, float2 uv, uint2 pixel, bool frontFace, float absNoV,
    GPUDrivenStreamAssetPush push, bool isAssemblyPart = false)
{
    StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rh = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
    GPUDrivenStreamAssetRasterBindings bindings = rh[0];
    if (bindings.materialBuffer == 0xffffffffu) { return true; }
    StructuredBuffer<GPUDrivenPreviewMaterial> materials = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewMaterial>>(bindings.materialBuffer));
    uint coverageFlags = 0u;
    uint matIndex = instanceOrMatIndex;
    if (isAssemblyPart) {
        uint matCount, matStride;
        materials.GetDimensions(matCount, matStride);
        if (matIndex >= matCount) { return true; }
        coverageFlags = materials[matIndex].identity.w;
    } else {
        if (bindings.gpuSceneInstanceBuffer == 0xffffffffu) { return true; }
        StructuredBuffer<GPUDrivenPreviewInstance> instances = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(bindings.gpuSceneInstanceBuffer));
        GPUDrivenPreviewInstance instance = instances[instanceOrMatIndex];
        coverageFlags = instance.identity.w;
        matIndex = instance.identity.y;
    }
    if ((coverageFlags & kInstanceAlphaCoverage) == 0u) { return true; }
    GPUDrivenPreviewMaterial material = materials[matIndex];
    CoverageContext context;
    float linearLuma;
    CoverageResult coverage = streamMaterialCoverage(bindings, coverageFlags, material, uv, context, linearLuma);
    if (context.alphaMode > 1.5) {
        float effectiveOpacity = grazingThinFabricOpacity(
            coverage.opacity, absNoV, linearLuma, material.textureParams.z, material.textureParams.w);
        StructuredBuffer<GPUDrivenStreamAssetParams> paramsBuf =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetParams>>(push.paramsBuffer));
        uint frameIndex = paramsBuf[0].frameIndex;
        uint layerSeed = (instanceOrMatIndex << 1u) | (frontFace ? 1u : 0u);
        return coverageFromOpacityStochastic(context, effectiveOpacity, pixel, frameIndex, layerSeed).accepted;
    }
    return coverage.accepted;
}

// Used by the bounded-queue HW fallback as well as tessellation task shaders.
void publishStreamHardwareRetry(uint record, bool retryLate, GPUDrivenStreamAssetPush push)
{
    if (push.traversalPhase == 0u && retryLate) {
        RWStructuredBuffer<uint> bins =
            resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.hybridClusterBuffer));
        uint maxGroupClusters = bins[kHybridBinMaxGroupClustersWord];
        InterlockedOr(bins[hybridRetryBase(bins[kHybridBinCapacityWord]) + record / maxGroupClusters],
            1u << (record % maxGroupClusters));
    }
}

