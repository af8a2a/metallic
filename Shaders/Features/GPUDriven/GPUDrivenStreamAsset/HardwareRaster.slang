#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;

// Hardware mesh output and visibility fragment coverage.
public groupshared StreamRasterCluster g_StreamMeshCluster;
public groupshared uint g_StreamMeshValid;

// Prebinned clusters emit their complete indexed mesh in one workgroup.
// The legacy unbinned queue path retains its two 64-triangle draw slots.
public groupshared float4 g_StreamMeshClip[kMaxMeshletVertices];

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void gpuDrivenStreamAssetMeshMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex,
    out vertices GPUDrivenStreamAssetVertexOutput vertices[kMaxMeshletVertices],
    out indices uint3 triangles[kMaxMeshletTriangles],
    out primitives GPUDrivenStreamAssetPrimitiveOutput primitives[kMaxMeshletTriangles],
    uniform GPUDrivenStreamAssetPush push)
{
    uint draw = hybridFlatGroup(groupID);
    bool prebinned = push.hybridClusterBuffer != 0xffffffffu;
    uint record = prebinned ? draw : draw / kMeshletTriangleChunkCount;
    uint chunk = prebinned ? 0u : draw % kMeshletTriangleChunkCount;
    bool overflowHardware = false;
    if (prebinned) {
        StructuredBuffer<uint> bins =
            resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.hybridClusterBuffer));
        uint item = record;
        overflowHardware = bins[kHybridBinOverflowWord] != 0u;
        if (!hybridStreamHardwareRecord(bins, item, record)) { SetMeshOutputCounts(0, 0); return; }
    }
    if (lane == 0u) {
        bool retryLate = false;
        if (!prebinned || overflowHardware) {
            g_StreamMeshValid = loadStreamRasterCluster(record, true, chunk == 0u, push, g_StreamMeshCluster, retryLate) ? 1u : 0u;
        } else {
            g_StreamMeshValid = loadStreamRasterCluster(record, push, g_StreamMeshCluster) ? 1u : 0u;
        }
        if (overflowHardware) { publishStreamHardwareRetry(record, retryLate, push); }
        if (g_StreamMeshValid != 0u && (g_StreamMeshCluster.instanceFlags & kInstanceAlphaBlend) != 0u) {
            StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rh =
                resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
            if (rh[0].oitNodeCapacity != 0u) {
                // OIT pass captures ALPHA_BLEND analytically after opaque depth resolves.
                g_StreamMeshValid = 0u;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_StreamMeshValid == 0u) { SetMeshOutputCounts(0, 0); return; }
    StreamRasterCluster c = g_StreamMeshCluster;
    uint vertexCount = c.vertexCount;
    uint triangleCount = c.triangleCount;
    uint start = chunk * kMeshletTriangleChunkSize;
    if (start >= triangleCount) { SetMeshOutputCounts(0, 0); return; }
    uint count = prebinned ? triangleCount : min(triangleCount - start, kMeshletTriangleChunkSize);
    SetMeshOutputCounts(vertexCount, count);
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    StructuredBuffer<ViewConstants> views =
        resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(c.viewConstantsBuffer));
    ViewConstants view = views[0];
    uint groupIndex = c.groupIndex;
    float3 w0 = activeGroups[groupIndex].world0.xyz;
    float3 w1 = activeGroups[groupIndex].world1.xyz;
    float3 w2 = activeGroups[groupIndex].world2.xyz;
    float3 w3 = activeGroups[groupIndex].world3.xyz;
    uint instanceIndex = activeGroups[groupIndex].gpuSceneInstanceIndex;
    uint pageIndex = activeGroups[groupIndex].pageIndex;
    bool isAssemblyPart = (activeGroups[groupIndex].flags & kStreamAssemblyGroupFlagPart) != 0u;
    StreamSkinningHandles skinHandles = loadStreamRasterSkinHandles(push);
    StreamSkinningInstanceHeader skinHeader = isAssemblyPart
        ? (StreamSkinningInstanceHeader)0
        : loadStreamSkinInstance(skinHandles.instancesBuffer, instanceIndex);
    bool isSkinned = (skinHeader.flags & kStreamSkinFlagEnabled) != 0u;
    uint positionStride = c.positionStrideWords;
    bool hasAlphaCoverage = (c.instanceFlags & kInstanceAlphaCoverage) != 0u;
    bool isAlphaBlend = (c.instanceFlags & kInstanceAlphaBlend) != 0u;
    bool queueTriangles = !prebinned && push.hybridQueueBuffer != 0xffffffffu && !hasAlphaCoverage;
    uint vertexFlags = ((c.instanceFlags & kInstanceDoubleSided) != 0u ? kStreamVertexFlagDoubleSided : 0u) |
        (hasAlphaCoverage ? kStreamVertexFlagAlphaCoverage : 0u) |
        (isAssemblyPart ? kStreamVertexFlagAssemblyPart : 0u);
    uint alphaRefIndex = isAssemblyPart ? activeGroups[groupIndex].materialIndex : instanceIndex;
    bool isOrtho = view.currentBasis.upHalfFov.w > 0.5;
    float3 n0 = float3(1.0, 0.0, 0.0);
    float3 n1 = float3(0.0, 1.0, 0.0);
    float3 n2 = float3(0.0, 0.0, 1.0);
    if (isAlphaBlend) {
        n0 = cross(w1, w2);
        n1 = cross(w2, w0);
        n2 = cross(w0, w1);
    }
    for (uint vertex = lane; vertex < vertexCount; vertex += 64u) {
        uint word = c.positionWord + vertex * positionStride;
        float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
        float3 localN = float3(0.0, 0.0, 1.0);
        bool hasLocalN = isAlphaBlend && streamClusterNormal(c, vertex, push, localN);
        if (isSkinned) {
            float3 ignoredT;
            deformStreamLocalVertex(skinHandles, skinHeader, pageIndex, c.vertexOffset + vertex, false,
                local, localN, float3(1.0, 0.0, 0.0), hasLocalN, local, localN, ignoredT);
        }
        float3 world = w0 * local.x + w1 * local.y + w2 * local.z + w3;
        float4 clip = streamProjectWorldToClip(world, view);
        vertices[vertex].position = clip;
        vertices[vertex].doubleSided = vertexFlags;
        vertices[vertex].texcoord = hasAlphaCoverage ? streamClusterUv(c, vertex, push) : float2(0);
        vertices[vertex].instanceIndex = alphaRefIndex;
        float viewCos = 1.0;
        if (hasLocalN) {
            float3 worldN = n0 * localN.x + n1 * localN.y + n2 * localN.z;
            float nLenSq = dot(worldN, worldN);
            if (nLenSq > 1.0e-12) {
                worldN *= rsqrt(nLenSq);
                float3 viewDir = isOrtho
                    ? -view.currentBasis.forward.xyz
                    : normalize(view.current.eye.xyz - world);
                viewCos = dot(worldN, viewDir);
            }
        }
        vertices[vertex].viewCos = viewCos;
        if (queueTriangles) { g_StreamMeshClip[vertex] = clip; }
    }
    if (queueTriangles) { GroupMemoryBarrierWithGroupSync(); }
    bool reflected = c.reflected;
    for (uint i = lane; i < count; i += 64u) {
        uint address = c.triangleBaseByte + (start + i) * 3u;
        uint3 indices = uint3(readPageByte(pages, address), readPageByte(pages, address + 1u), readPageByte(pages, address + 2u));
        indices = uint3(indices.x < vertexCount ? indices.x : 0u,
            indices.y < vertexCount ? indices.y : 0u, indices.z < vertexCount ? indices.z : 0u);
        if (reflected) { indices = indices.xzy; }
        uint id = packVisibilityId(c.recordIndex, start + i);
        bool queued = false;
        if (queueTriangles) {
            queued = hybridEnqueueTriangle(g_StreamMeshClip[indices.x], g_StreamMeshClip[indices.y],
                g_StreamMeshClip[indices.z], id, (c.instanceFlags & kInstanceDoubleSided) != 0u,
                push.hybridQueueBuffer);
        }
        triangles[i] = queued ? uint3(0u) : indices;
        primitives[i].visibilityId = id;
    }
}

[shader("fragment")]
uint gpuDrivenStreamAssetFragmentMain(GPUDrivenStreamAssetVertexOutput input, uint visibilityId : SV_PrimitiveID,
    bool frontFace : SV_IsFrontFace,
    uniform GPUDrivenStreamAssetPush push) : SV_Target0
{
    if (!frontFace && (input.doubleSided & kStreamVertexFlagDoubleSided) == 0u) { discard; }
    if ((input.doubleSided & kStreamVertexFlagAlphaCoverage) != 0u &&
        !streamAlphaAccepts(input.instanceIndex, input.texcoord, uint2(input.position.xy), frontFace, abs(input.viewCos),
            push, (input.doubleSided & kStreamVertexFlagAssemblyPart) != 0u)) { discard; }
    return visibilityId;
}

// ============================================================================
// Analytical Per-Pixel Linked-List (PPLL) OIT Capture for ALPHA_BLEND Clusters
// ============================================================================
// oitHead[0] holds the atomic node allocator counter; oitHead[1 + y*width + x]
// holds each pixel's linked-list head (0xffffffffu = empty).

[shader("compute")]
[numthreads(256, 1, 1)]
void gpuDrivenStreamAssetOitClearMain(uint3 dispatchId : SV_DispatchThreadID, uniform GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rh =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
    GPUDrivenStreamAssetRasterBindings bindings = rh[0];
    if (bindings.oitHeadBuffer == 0xffffffffu || bindings.oitHeadCapacity == 0u) { return; }
    RWStructuredBuffer<uint> oitHead =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(bindings.oitHeadBuffer));
    uint tid = dispatchId.x;
    uint pixelCount = min(bindings.width * bindings.height, bindings.oitHeadCapacity - 1u);
    if (tid == 0u) {
        oitHead[0] = 0u;
    }
    if (tid < pixelCount) {
        oitHead[1u + tid] = 0xffffffffu;
    }
}

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void gpuDrivenStreamAssetOitMeshMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex,
    out vertices GPUDrivenStreamAssetVertexOutput vertices[kMaxMeshletVertices],
    out indices uint3 triangles[kMaxMeshletTriangles],
    out primitives GPUDrivenStreamAssetPrimitiveOutput primitives[kMaxMeshletTriangles],
    uniform GPUDrivenStreamAssetPush push)
{
    uint draw = hybridFlatGroup(groupID);
    bool prebinned = push.hybridClusterBuffer != 0xffffffffu;
    uint record = prebinned ? draw : draw / kMeshletTriangleChunkCount;
    uint chunk = prebinned ? 0u : draw % kMeshletTriangleChunkCount;
    bool overflowHardware = false;
    if (prebinned) {
        StructuredBuffer<uint> bins =
            resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.hybridClusterBuffer));
        uint item = record;
        overflowHardware = bins[kHybridBinOverflowWord] != 0u;
        if (!hybridStreamHardwareRecord(bins, item, record)) { SetMeshOutputCounts(0, 0); return; }
    }
    if (lane == 0u) {
        bool retryLate = false;
        if (!prebinned || overflowHardware) {
            // Visible cluster records and late retries were already published by gpuDrivenStreamAssetMeshMain.
            g_StreamMeshValid = loadStreamRasterCluster(record, true, false, push, g_StreamMeshCluster, retryLate) ? 1u : 0u;
        } else {
            g_StreamMeshValid = loadStreamRasterCluster(record, push, g_StreamMeshCluster) ? 1u : 0u;
        }
        if (g_StreamMeshValid != 0u && (g_StreamMeshCluster.instanceFlags & kInstanceAlphaBlend) == 0u) {
            g_StreamMeshValid = 0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_StreamMeshValid == 0u) { SetMeshOutputCounts(0, 0); return; }
    StreamRasterCluster c = g_StreamMeshCluster;
    uint vertexCount = c.vertexCount;
    uint triangleCount = c.triangleCount;
    uint start = chunk * kMeshletTriangleChunkSize;
    if (start >= triangleCount) { SetMeshOutputCounts(0, 0); return; }
    uint count = prebinned ? triangleCount : min(triangleCount - start, kMeshletTriangleChunkSize);
    SetMeshOutputCounts(vertexCount, count);
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    StructuredBuffer<ViewConstants> views =
        resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(c.viewConstantsBuffer));
    ViewConstants view = views[0];
    uint groupIndex = c.groupIndex;
    float3 w0 = activeGroups[groupIndex].world0.xyz;
    float3 w1 = activeGroups[groupIndex].world1.xyz;
    float3 w2 = activeGroups[groupIndex].world2.xyz;
    float3 w3 = activeGroups[groupIndex].world3.xyz;
    uint instanceIndex = activeGroups[groupIndex].gpuSceneInstanceIndex;
    uint pageIndex = activeGroups[groupIndex].pageIndex;
    bool isAssemblyPart = (activeGroups[groupIndex].flags & kStreamAssemblyGroupFlagPart) != 0u;
    StreamSkinningHandles skinHandles = loadStreamRasterSkinHandles(push);
    StreamSkinningInstanceHeader skinHeader = isAssemblyPart
        ? (StreamSkinningInstanceHeader)0
        : loadStreamSkinInstance(skinHandles.instancesBuffer, instanceIndex);
    bool isSkinned = (skinHeader.flags & kStreamSkinFlagEnabled) != 0u;
    uint positionStride = c.positionStrideWords;
    uint vertexFlags = ((c.instanceFlags & kInstanceDoubleSided) != 0u ? kStreamVertexFlagDoubleSided : 0u) |
        kStreamVertexFlagAlphaCoverage |
        (isAssemblyPart ? kStreamVertexFlagAssemblyPart : 0u);
    uint alphaRefIndex = isAssemblyPart ? activeGroups[groupIndex].materialIndex : instanceIndex;
    bool isOrtho = view.currentBasis.upHalfFov.w > 0.5;
    float3 n0 = cross(w1, w2);
    float3 n1 = cross(w2, w0);
    float3 n2 = cross(w0, w1);
    for (uint vertex = lane; vertex < vertexCount; vertex += 64u) {
        uint word = c.positionWord + vertex * positionStride;
        float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
        float3 localN = float3(0.0, 0.0, 1.0);
        bool hasLocalN = streamClusterNormal(c, vertex, push, localN);
        if (isSkinned) {
            float3 ignoredT;
            deformStreamLocalVertex(skinHandles, skinHeader, pageIndex, c.vertexOffset + vertex, false,
                local, localN, float3(1.0, 0.0, 0.0), hasLocalN, local, localN, ignoredT);
        }
        float3 world = w0 * local.x + w1 * local.y + w2 * local.z + w3;
        float4 clip = streamProjectWorldToClip(world, view);
        vertices[vertex].position = clip;
        vertices[vertex].doubleSided = vertexFlags;
        vertices[vertex].texcoord = streamClusterUv(c, vertex, push);
        vertices[vertex].instanceIndex = alphaRefIndex;
        float viewCos = 1.0;
        if (hasLocalN) {
            float3 worldN = n0 * localN.x + n1 * localN.y + n2 * localN.z;
            float nLenSq = dot(worldN, worldN);
            if (nLenSq > 1.0e-12) {
                worldN *= rsqrt(nLenSq);
                float3 viewDir = isOrtho
                    ? -view.currentBasis.forward.xyz
                    : normalize(view.current.eye.xyz - world);
                viewCos = dot(worldN, viewDir);
            }
        }
        vertices[vertex].viewCos = viewCos;
    }
    bool reflected = c.reflected;
    for (uint i = lane; i < count; i += 64u) {
        uint address = c.triangleBaseByte + (start + i) * 3u;
        uint3 indices = uint3(readPageByte(pages, address), readPageByte(pages, address + 1u), readPageByte(pages, address + 2u));
        indices = uint3(indices.x < vertexCount ? indices.x : 0u,
            indices.y < vertexCount ? indices.y : 0u, indices.z < vertexCount ? indices.z : 0u);
        if (reflected) { indices = indices.xzy; }
        triangles[i] = indices;
        primitives[i].visibilityId = packVisibilityId(c.recordIndex, start + i);
    }
}

[earlydepthstencil]
[shader("fragment")]
void gpuDrivenStreamAssetOitFragmentMain(GPUDrivenStreamAssetVertexOutput input, uint visibilityId : SV_PrimitiveID,
    bool frontFace : SV_IsFrontFace,
    uniform GPUDrivenStreamAssetPush push)
{
    if (!frontFace && (input.doubleSided & kStreamVertexFlagDoubleSided) == 0u) { return; }
    float opacity = streamAlphaOpacity(input.instanceIndex, input.texcoord, abs(input.viewCos), frontFace,
        push, (input.doubleSided & kStreamVertexFlagAssemblyPart) != 0u);
    if (opacity <= 0.004) { return; }
    StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rh =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
    GPUDrivenStreamAssetRasterBindings bindings = rh[0];
    if (bindings.oitHeadBuffer == 0xffffffffu || bindings.oitNodeBuffer == 0xffffffffu ||
        bindings.oitNodeCapacity == 0u || bindings.oitHeadCapacity <= 1u) { return; }
    uint2 pixel = uint2(input.position.xy);
    if (pixel.x >= bindings.width || pixel.y >= bindings.height) { return; }
    uint headSlot = 1u + pixel.y * bindings.width + pixel.x;
    if (headSlot >= bindings.oitHeadCapacity) { return; }
    RWStructuredBuffer<uint> oitHead =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(bindings.oitHeadBuffer));
    RWStructuredBuffer<uint4> oitNodes =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint4>>(bindings.oitNodeBuffer));
    uint nodeIdx;
    InterlockedAdd(oitHead[0], 1u, nodeIdx);
    if (nodeIdx >= bindings.oitNodeCapacity) { return; }
    uint prevHead;
    InterlockedExchange(oitHead[headSlot], nodeIdx, prevHead);
    uint packedOpacity = (packHalf2x16(float2(saturate(opacity), 0.0)) & 0xffffu) | (frontFace ? 0x00010000u : 0u);
    oitNodes[nodeIdx] = uint4(visibilityId, asuint(input.position.z), packedOpacity, prevHead);
}

// ============================================================================
// Stylized Toon Feature Overlay Capture (Eye / Eyebrow / Eyelash behind Bangs)
// ============================================================================
// Emits only kInstanceToonOverlay clusters into dedicated toonOverlayVisibility
// (R32Uint) + toonOverlayDepth (D32Sfloat) with standard hardware depth compare.
[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void gpuDrivenStreamAssetToonOverlayMeshMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex,
    out vertices GPUDrivenStreamAssetVertexOutput vertices[kMaxMeshletVertices],
    out indices uint3 triangles[kMaxMeshletTriangles],
    out primitives GPUDrivenStreamAssetPrimitiveOutput primitives[kMaxMeshletTriangles],
    uniform GPUDrivenStreamAssetPush push)
{
    uint draw = hybridFlatGroup(groupID);
    bool prebinned = push.hybridClusterBuffer != 0xffffffffu;
    uint record = prebinned ? draw : draw / kMeshletTriangleChunkCount;
    uint chunk = prebinned ? 0u : draw % kMeshletTriangleChunkCount;
    bool overflowHardware = false;
    if (prebinned) {
        StructuredBuffer<uint> bins =
            resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.hybridClusterBuffer));
        uint item = record;
        overflowHardware = bins[kHybridBinOverflowWord] != 0u;
        if (!hybridStreamHardwareRecord(bins, item, record)) { SetMeshOutputCounts(0, 0); return; }
    }
    if (lane == 0u) {
        bool retryLate = false;
        if (!prebinned || overflowHardware) {
            g_StreamMeshValid = loadStreamRasterCluster(record, true, false, push, g_StreamMeshCluster, retryLate) ? 1u : 0u;
        } else {
            g_StreamMeshValid = loadStreamRasterCluster(record, push, g_StreamMeshCluster) ? 1u : 0u;
        }
        if (g_StreamMeshValid != 0u && (g_StreamMeshCluster.instanceFlags & kInstanceToonOverlay) == 0u) {
            g_StreamMeshValid = 0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_StreamMeshValid == 0u) { SetMeshOutputCounts(0, 0); return; }
    StreamRasterCluster c = g_StreamMeshCluster;
    uint vertexCount = c.vertexCount;
    uint triangleCount = c.triangleCount;
    uint start = chunk * kMeshletTriangleChunkSize;
    if (start >= triangleCount) { SetMeshOutputCounts(0, 0); return; }
    uint count = prebinned ? triangleCount : min(triangleCount - start, kMeshletTriangleChunkSize);
    SetMeshOutputCounts(vertexCount, count);
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    StructuredBuffer<ViewConstants> views =
        resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(c.viewConstantsBuffer));
    ViewConstants view = views[0];
    uint groupIndex = c.groupIndex;
    float3 w0 = activeGroups[groupIndex].world0.xyz;
    float3 w1 = activeGroups[groupIndex].world1.xyz;
    float3 w2 = activeGroups[groupIndex].world2.xyz;
    float3 w3 = activeGroups[groupIndex].world3.xyz;
    uint instanceIndex = activeGroups[groupIndex].gpuSceneInstanceIndex;
    uint pageIndex = activeGroups[groupIndex].pageIndex;
    bool isAssemblyPart = (activeGroups[groupIndex].flags & kStreamAssemblyGroupFlagPart) != 0u;
    StreamSkinningHandles skinHandles = loadStreamRasterSkinHandles(push);
    StreamSkinningInstanceHeader skinHeader = isAssemblyPart
        ? (StreamSkinningInstanceHeader)0
        : loadStreamSkinInstance(skinHandles.instancesBuffer, instanceIndex);
    bool isSkinned = (skinHeader.flags & kStreamSkinFlagEnabled) != 0u;
    uint positionStride = c.positionStrideWords;
    bool hasAlphaCoverage = (c.instanceFlags & kInstanceAlphaCoverage) != 0u;
    uint vertexFlags = ((c.instanceFlags & kInstanceDoubleSided) != 0u ? kStreamVertexFlagDoubleSided : 0u) |
        (hasAlphaCoverage ? kStreamVertexFlagAlphaCoverage : 0u) |
        (isAssemblyPart ? kStreamVertexFlagAssemblyPart : 0u);
    uint alphaRefIndex = isAssemblyPart ? activeGroups[groupIndex].materialIndex : instanceIndex;
    bool isOrtho = view.currentBasis.upHalfFov.w > 0.5;
    float3 n0 = cross(w1, w2);
    float3 n1 = cross(w2, w0);
    float3 n2 = cross(w0, w1);
    for (uint vertex = lane; vertex < vertexCount; vertex += 64u) {
        uint word = c.positionWord + vertex * positionStride;
        float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
        float3 localN = float3(0.0, 0.0, 1.0);
        bool hasLocalN = hasAlphaCoverage && streamClusterNormal(c, vertex, push, localN);
        if (isSkinned) {
            float3 ignoredT;
            deformStreamLocalVertex(skinHandles, skinHeader, pageIndex, c.vertexOffset + vertex, false,
                local, localN, float3(1.0, 0.0, 0.0), hasLocalN, local, localN, ignoredT);
        }
        float3 world = w0 * local.x + w1 * local.y + w2 * local.z + w3;
        vertices[vertex].position = streamProjectWorldToClip(world, view);
        vertices[vertex].doubleSided = vertexFlags;
        vertices[vertex].texcoord = hasAlphaCoverage ? streamClusterUv(c, vertex, push) : float2(0.0);
        vertices[vertex].instanceIndex = alphaRefIndex;
        float viewCos = 1.0;
        if (hasLocalN) {
            float3 worldN = n0 * localN.x + n1 * localN.y + n2 * localN.z;
            float nLenSq = dot(worldN, worldN);
            if (nLenSq > 1.0e-12) {
                worldN *= rsqrt(nLenSq);
                float3 viewDir = isOrtho
                    ? -view.currentBasis.forward.xyz
                    : normalize(view.current.eye.xyz - world);
                viewCos = dot(worldN, viewDir);
            }
        }
        vertices[vertex].viewCos = viewCos;
    }
    bool reflected = c.reflected;
    for (uint i = lane; i < count; i += 64u) {
        uint address = c.triangleBaseByte + (start + i) * 3u;
        uint3 indices = uint3(readPageByte(pages, address), readPageByte(pages, address + 1u), readPageByte(pages, address + 2u));
        indices = uint3(indices.x < vertexCount ? indices.x : 0u,
            indices.y < vertexCount ? indices.y : 0u, indices.z < vertexCount ? indices.z : 0u);
        if (reflected) { indices = indices.xzy; }
        triangles[i] = indices;
        primitives[i].visibilityId = packVisibilityId(c.recordIndex, start + i);
    }
}


