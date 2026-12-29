#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;
import Material;
using Metallic.Material;
import AlphaCoverage;

// Hardware mesh output and visibility fragment coverage.
public groupshared StreamRasterCluster g_StreamMeshCluster;
public groupshared StreamRasterWorldInfo g_StreamMeshWorld;
public groupshared uint g_StreamMeshValid;
groupshared uint2 g_StreamMeshUvRange; // (uvWordBase, uvValidCount)

// Prebinned clusters emit their complete indexed mesh in one workgroup.
// The legacy unbinned queue path retains its two 64-triangle draw slots.
public groupshared float4 g_StreamMeshClip[kMaxMeshletVertices];

// Precomputes Local -> Clip 4x3 projection rows + reversed-Z scale for perspective clusters.
void streamBuildLocalToClipPerspective(StreamRasterWorldInfo grp, ViewConstants view,
    out float4 mx, out float4 my, out float4 mw, out float depthScale, out float farZ)
{
    float3 w0 = grp.world0;
    float3 w1 = grp.world1;
    float3 w2 = grp.world2;
    float3 relW3 = grp.world3 - view.current.eye.xyz;
    float3 fwd = view.currentBasis.forward.xyz;
    float jx = view.frame.z != 0u ? 2.0 * view.jitter.x * view.currentBasis.forward.w : 0.0;
    float jy = view.frame.z != 0u ? 2.0 * view.jitter.y * view.currentBasis.rightHalfFov.w : 0.0;
    float3 rx = view.currentBasis.rightHalfFov.xyz * view.currentBasis.projection.x - jx * fwd;
    float3 ry = -(view.currentBasis.upHalfFov.xyz * view.currentBasis.projection.y + jy * fwd);
    mw = float4(dot(w0, fwd), dot(w1, fwd), dot(w2, fwd), dot(relW3, fwd));
    mx = float4(dot(w0, rx), dot(w1, rx), dot(w2, rx), dot(relW3, rx));
    my = float4(dot(w0, ry), dot(w1, ry), dot(w2, ry), dot(relW3, ry));
    float nearZ = max(view.current.clipOrtho.x, 0.0001);
    farZ = max(view.current.clipOrtho.y, nearZ + 0.0001);
    depthScale = nearZ / (farZ - nearZ);
}

StreamRasterWorldInfo loadStreamMeshWorldFromGroup(GPUDrivenStreamAssetPush push, uint groupIndex)
{
    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    StreamRasterWorldInfo w;
    w.world0 = activeGroups[groupIndex].world0.xyz;
    w.pageIndex = activeGroups[groupIndex].pageIndex;
    w.world1 = activeGroups[groupIndex].world1.xyz;
    w.gpuSceneInstanceIndex = activeGroups[groupIndex].gpuSceneInstanceIndex;
    w.world2 = activeGroups[groupIndex].world2.xyz;
    w.materialIndex = activeGroups[groupIndex].materialIndex;
    w.world3 = activeGroups[groupIndex].world3.xyz;
    w.flags = activeGroups[groupIndex].flags;
    return w;
}

uint2 resolveStreamClusterUvRange(StreamRasterCluster c, GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    uint bytes = pages[c.pageWord + 12u];
    uint offset = pages[c.pageWord + 17u];
    if ((pages[c.pageWord + 14u] & kStreamPayloadAttrTexcoord0) != 0u &&
        pages[c.pageWord + 22u] == 1u &&
        (offset & 3u) == 0u && offset <= bytes) {
        uint totalUvs = (bytes - offset) / 8u;
        if (c.vertexOffset < totalUvs) {
            return uint2(c.pageWord + offset / 4u + c.vertexOffset * 2u, totalUvs - c.vertexOffset);
        }
    }
    return uint2(0xffffffffu, 0u);
}

// Ultra-lean opaque HW mesh shader (16 B SV_Position output, zero discard -> 100% HW Early-Z).
void runStreamOpaqueMesh<uint kBin>(uint3 groupID, uint lane,
    out vertices GPUDrivenStreamAssetOpaqueVertexOutput vertices[kMaxMeshletVertices],
    out indices uint3 triangles[kMaxMeshletTriangles],
    out primitives GPUDrivenStreamAssetPrimitiveOutput primitives[kMaxMeshletTriangles],
    GPUDrivenStreamAssetPush push)
{
    uint item = hybridFlatGroup(groupID);
    StructuredBuffer<uint> bins =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.hybridClusterBuffer));
    uint record;
    if (!hybridStreamHardwareBinRecord(bins, kBin, item, record)) { SetMeshOutputCounts(0, 0); return; }
    if (lane == 0u) {
        g_StreamMeshValid = loadStreamRasterClusterWithWorld(record, push, g_StreamMeshCluster, g_StreamMeshWorld) ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_StreamMeshValid == 0u) { SetMeshOutputCounts(0, 0); return; }
    StreamRasterCluster c = g_StreamMeshCluster;
    StreamRasterWorldInfo grp = g_StreamMeshWorld;
    uint vertexCount = c.vertexCount;
    uint triangleCount = c.triangleCount;
    SetMeshOutputCounts(vertexCount, triangleCount);

    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    StructuredBuffer<ViewConstants> views =
        resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(c.viewConstantsBuffer));
    ViewConstants view = views[0];
    bool isAssemblyPart = (grp.flags & kStreamAssemblyGroupFlagPart) != 0u;
    bool isSkinned = false;
    StreamSkinningHandles skinHandles = (StreamSkinningHandles)0;
    StreamSkinningInstanceHeader skinHeader = (StreamSkinningInstanceHeader)0;
    if (!isAssemblyPart) {
        skinHandles = loadStreamRasterSkinHandles(push);
        skinHeader = loadStreamSkinInstance(skinHandles.instancesBuffer, grp.gpuSceneInstanceIndex);
        isSkinned = (skinHeader.flags & kStreamSkinFlagEnabled) != 0u;
    }
    uint positionStride = c.positionStrideWords;
    bool isOrtho = view.currentBasis.upHalfFov.w > 0.5;
    if (!isSkinned && !isOrtho) {
        float4 mx, my, mw;
        float depthScale, farZ;
        streamBuildLocalToClipPerspective(grp, view, mx, my, mw, depthScale, farZ);
        for (uint vertex = lane; vertex < vertexCount; vertex += 64u) {
            uint word = c.positionWord + vertex * positionStride;
            float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
            float viewZ = dot(local, mw.xyz) + mw.w;
            vertices[vertex].position = float4(
                dot(local, mx.xyz) + mx.w,
                dot(local, my.xyz) + my.w,
                depthScale * (farZ - viewZ),
                viewZ);
        }
    } else {
        float3 w0 = grp.world0;
        float3 w1 = grp.world1;
        float3 w2 = grp.world2;
        float3 w3 = grp.world3;
        uint pageIndex = grp.pageIndex;
        for (uint vertex = lane; vertex < vertexCount; vertex += 64u) {
            uint word = c.positionWord + vertex * positionStride;
            float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
            if (isSkinned) {
                local = deformStreamLocalPosition(skinHandles, skinHeader, pageIndex, c.vertexOffset + vertex, false, local);
            }
            float3 world = w0 * local.x + w1 * local.y + w2 * local.z + w3;
            vertices[vertex].position = streamProjectWorldToClip(world, view);
        }
    }
    bool reflected = c.reflected;
    for (uint i = lane; i < triangleCount; i += 64u) {
        triangles[i] = streamSoftwareTriangleFast(pages, c.triangleBaseByte, vertexCount, reflected, i);
        primitives[i].visibilityId = packVisibilityId(c.recordIndex, i);
    }
}

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void gpuDrivenStreamAssetOpaqueMeshMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex,
    out vertices GPUDrivenStreamAssetOpaqueVertexOutput vertices[kMaxMeshletVertices],
    out indices uint3 triangles[kMaxMeshletTriangles],
    out primitives GPUDrivenStreamAssetPrimitiveOutput primitives[kMaxMeshletTriangles],
    uniform GPUDrivenStreamAssetPush push)
{
    runStreamOpaqueMesh<kHybridHardwareBin>(groupID, lane, vertices, triangles, primitives, push);
}

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void gpuDrivenStreamAssetOpaqueTwoSidedMeshMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex,
    out vertices GPUDrivenStreamAssetOpaqueVertexOutput vertices[kMaxMeshletVertices],
    out indices uint3 triangles[kMaxMeshletTriangles],
    out primitives GPUDrivenStreamAssetPrimitiveOutput primitives[kMaxMeshletTriangles],
    uniform GPUDrivenStreamAssetPush push)
{
    runStreamOpaqueMesh<kHybridHardwareTwoSidedBin>(groupID, lane, vertices, triangles, primitives, push);
}

[shader("fragment")]
uint gpuDrivenStreamAssetOpaqueFragmentMain(uint visibilityId : SV_PrimitiveID) : SV_Target0
{
    return visibilityId;
}

// Lean 32 B ALPHA_MASKED HW mesh + fragment pipeline for Bin 1 (zero overflow culling bloat,
// zero ALPHA_BLEND/pow/CoverageProgram/luminance/viewCos, zero Lane-0 material/TXQ stall,
// coalesced triangle decode, .a-only Po2 bitmask bilinear fetch).
[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void gpuDrivenStreamAssetMaskedMeshMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex,
    out vertices GPUDrivenStreamAssetMaskedVertexOutput vertices[kMaxMeshletVertices],
    out indices uint3 triangles[kMaxMeshletTriangles],
    out primitives GPUDrivenStreamAssetPrimitiveOutput primitives[kMaxMeshletTriangles],
    uniform GPUDrivenStreamAssetPush push)
{
    uint item = hybridFlatGroup(groupID);
    StructuredBuffer<uint> bins =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.hybridClusterBuffer));
    uint record;
    if (bins[kHybridBinOverflowWord] != 0u || !hybridBinRecord(bins, kHybridHardwareAlphaBin, item, record)) {
        SetMeshOutputCounts(0, 0);
        return;
    }
    if (lane == 0u) {
        bool valid = loadStreamRasterClusterWithWorld(record, push, g_StreamMeshCluster, g_StreamMeshWorld);
        g_StreamMeshUvRange = (valid && (g_StreamMeshCluster.instanceFlags & kInstanceAlphaCoverage) != 0u)
            ? resolveStreamClusterUvRange(g_StreamMeshCluster, push)
            : uint2(0xffffffffu, 0u);
        g_StreamMeshValid = valid ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_StreamMeshValid == 0u) { SetMeshOutputCounts(0, 0); return; }
    StreamRasterCluster c = g_StreamMeshCluster;
    StreamRasterWorldInfo grp = g_StreamMeshWorld;
    uint2 uvRange = g_StreamMeshUvRange;
    uint vertexCount = c.vertexCount;
    uint triangleCount = c.triangleCount;
    SetMeshOutputCounts(vertexCount, triangleCount);

    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    StructuredBuffer<ViewConstants> views =
        resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(c.viewConstantsBuffer));
    ViewConstants view = views[0];
    bool isAssemblyPart = (grp.flags & kStreamAssemblyGroupFlagPart) != 0u;
    bool isSkinned = false;
    StreamSkinningHandles skinHandles = (StreamSkinningHandles)0;
    StreamSkinningInstanceHeader skinHeader = (StreamSkinningInstanceHeader)0;
    if (!isAssemblyPart) {
        skinHandles = loadStreamRasterSkinHandles(push);
        skinHeader = loadStreamSkinInstance(skinHandles.instancesBuffer, grp.gpuSceneInstanceIndex);
        isSkinned = (skinHeader.flags & kStreamSkinFlagEnabled) != 0u;
    }
    uint positionStride = c.positionStrideWords;
    bool hasAlphaCoverage = (c.instanceFlags & kInstanceAlphaCoverage) != 0u;
    uint vertexFlags = ((c.instanceFlags & kInstanceDoubleSided) != 0u ? kStreamVertexFlagDoubleSided : 0u) |
        (hasAlphaCoverage ? kStreamVertexFlagAlphaCoverage : 0u) |
        (isAssemblyPart ? kStreamVertexFlagAssemblyPart : 0u);
    uint matOrInst = isAssemblyPart ? grp.materialIndex : grp.gpuSceneInstanceIndex;
    bool isOrtho = view.currentBasis.upHalfFov.w > 0.5;
    if (!isSkinned && !isOrtho) {
        float4 mx, my, mw;
        float depthScale, farZ;
        streamBuildLocalToClipPerspective(grp, view, mx, my, mw, depthScale, farZ);
        for (uint vertex = lane; vertex < vertexCount; vertex += 64u) {
            uint word = c.positionWord + vertex * positionStride;
            float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
            float viewZ = dot(local, mw.xyz) + mw.w;
            float2 uv = float2(0.0);
            if (uvRange.x != 0xffffffffu && vertex < uvRange.y) {
                uint uvW = uvRange.x + vertex * 2u;
                uv = asfloat(uint2(pages[uvW], pages[uvW + 1u]));
            }
            vertices[vertex].position = float4(
                dot(local, mx.xyz) + mx.w,
                dot(local, my.xyz) + my.w,
                depthScale * (farZ - viewZ),
                viewZ);
            vertices[vertex].texcoord = uv;
            vertices[vertex].flags = vertexFlags;
            vertices[vertex].materialOrInstance = matOrInst;
        }
    } else {
        float3 w0 = grp.world0;
        float3 w1 = grp.world1;
        float3 w2 = grp.world2;
        float3 w3 = grp.world3;
        uint pageIndex = grp.pageIndex;
        for (uint vertex = lane; vertex < vertexCount; vertex += 64u) {
            uint word = c.positionWord + vertex * positionStride;
            float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
            if (isSkinned) {
                local = deformStreamLocalPosition(skinHandles, skinHeader, pageIndex, c.vertexOffset + vertex, false, local);
            }
            float3 world = w0 * local.x + w1 * local.y + w2 * local.z + w3;
            float2 uv = float2(0.0);
            if (uvRange.x != 0xffffffffu && vertex < uvRange.y) {
                uint uvW = uvRange.x + vertex * 2u;
                uv = asfloat(uint2(pages[uvW], pages[uvW + 1u]));
            }
            vertices[vertex].position = streamProjectWorldToClip(world, view);
            vertices[vertex].texcoord = uv;
            vertices[vertex].flags = vertexFlags;
            vertices[vertex].materialOrInstance = matOrInst;
        }
    }
    bool reflected = c.reflected;
    for (uint i = lane; i < triangleCount; i += 64u) {
        triangles[i] = streamSoftwareTriangleFast(pages, c.triangleBaseByte, vertexCount, reflected, i);
        primitives[i].visibilityId = packVisibilityId(c.recordIndex, i);
    }
}

[shader("fragment")]
uint gpuDrivenStreamAssetMaskedFragmentMain(GPUDrivenStreamAssetMaskedVertexOutput input, uint visibilityId : SV_PrimitiveID,
    bool frontFace : SV_IsFrontFace,
    uniform GPUDrivenStreamAssetPush push) : SV_Target0
{
    if (!frontFace && (input.flags & kStreamVertexFlagDoubleSided) == 0u) { discard; }
    if ((input.flags & kStreamVertexFlagAlphaCoverage) != 0u) {
        StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rh =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
        uint materialBufferHandle = rh[0].materialBuffer;
        if (materialBufferHandle != 0xffffffffu) {
            StructuredBuffer<GPUDrivenPreviewMaterial> materials =
                resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewMaterial>>(materialBufferHandle));
            uint matIndex = input.materialOrInstance;
            uint coverageFlags = 0u;
            if ((input.flags & kStreamVertexFlagAssemblyPart) != 0u) {
                uint matCount, matStride;
                materials.GetDimensions(matCount, matStride);
                if (matIndex < matCount) { coverageFlags = materials[matIndex].identity.w; }
            } else {
                uint instBufHandle = rh[0].gpuSceneInstanceBuffer;
                if (instBufHandle != 0xffffffffu) {
                    StructuredBuffer<GPUDrivenPreviewInstance> instances =
                        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(instBufHandle));
                    uint4 instId = instances[matIndex].identity;
                    coverageFlags = instId.w;
                    matIndex = instId.y;
                }
            }
            if ((coverageFlags & kInstanceAlphaMasked) != 0u) {
                float cutoff = saturate(materials[matIndex].params.z);
                if (cutoff > 0.0) {
                    float alpha = materials[matIndex].baseColor.a;
                    MaterialTextureInfo info = materials[matIndex].baseColorTexture;
                    uint remapHandle = rh[0].materialTextureRemapBuffer;
                    if (info.textureIndex < rh[0].materialTextureCount && remapHandle != 0xffffffffu) {
                        StructuredBuffer<uint> remap =
                            resolveUniform(ResourceHandle<StructuredBuffer<uint>>(remapHandle));
                        Texture2D<float4> tex =
                            resolveNonUniform(ResourceHandle<Texture2D<float4>>(remap[info.textureIndex]));
                        alpha *= sampleAlphaCoverage(tex, transformMaterialUv(info, input.texcoord));
                    }
                    if (saturate(alpha) < cutoff) { discard; }
                }
            }
        }
    }
    return visibilityId;
}

void runStreamHardwareMesh<uint kBin>(uint3 groupID, uint lane,
    out vertices GPUDrivenStreamAssetVertexOutput vertices[kMaxMeshletVertices],
    out indices uint3 triangles[kMaxMeshletTriangles],
    out primitives GPUDrivenStreamAssetPrimitiveOutput primitives[kMaxMeshletTriangles],
    GPUDrivenStreamAssetPush push)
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
        bool found = (kBin == kHybridHardwareBin)
            ? hybridStreamHardwareRecord(bins, item, record)
            : hybridStreamHardwareBinRecord(bins, kBin, item, record);
        if (!found) { SetMeshOutputCounts(0, 0); return; }
    }
    if (lane == 0u) {
        bool retryLate = false;
        bool valid = false;
        if (!prebinned || overflowHardware) {
            valid = loadStreamRasterCluster(record, true, chunk == 0u, push, g_StreamMeshCluster, retryLate);
            if (valid) { g_StreamMeshWorld = loadStreamMeshWorldFromGroup(push, g_StreamMeshCluster.groupIndex); }
        } else {
            valid = loadStreamRasterClusterWithWorld(record, push, g_StreamMeshCluster, g_StreamMeshWorld);
        }
        if (overflowHardware) { publishStreamHardwareRetry(record, retryLate, push); }
        if (valid && (g_StreamMeshCluster.instanceFlags & kInstanceAlphaBlend) != 0u) {
            StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rh =
                resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
            if (rh[0].oitNodeCapacity != 0u) {
                // OIT pass captures ALPHA_BLEND analytically after opaque depth resolves.
                valid = false;
            }
        }
        g_StreamMeshUvRange = (valid && (g_StreamMeshCluster.instanceFlags & kInstanceAlphaCoverage) != 0u)
            ? resolveStreamClusterUvRange(g_StreamMeshCluster, push)
            : uint2(0xffffffffu, 0u);
        g_StreamMeshValid = valid ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_StreamMeshValid == 0u) { SetMeshOutputCounts(0, 0); return; }
    StreamRasterCluster c = g_StreamMeshCluster;
    StreamRasterWorldInfo grp = g_StreamMeshWorld;
    uint2 uvRange = g_StreamMeshUvRange;
    uint vertexCount = c.vertexCount;
    uint triangleCount = c.triangleCount;
    uint start = chunk * kMeshletTriangleChunkSize;
    if (start >= triangleCount) { SetMeshOutputCounts(0, 0); return; }
    uint count = prebinned ? triangleCount : min(triangleCount - start, kMeshletTriangleChunkSize);
    SetMeshOutputCounts(vertexCount, count);

    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    StructuredBuffer<ViewConstants> views =
        resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(c.viewConstantsBuffer));
    ViewConstants view = views[0];
    uint instanceIndex = grp.gpuSceneInstanceIndex;
    uint pageIndex = grp.pageIndex;
    bool isAssemblyPart = (grp.flags & kStreamAssemblyGroupFlagPart) != 0u;
    bool isSkinned = false;
    StreamSkinningHandles skinHandles = (StreamSkinningHandles)0;
    StreamSkinningInstanceHeader skinHeader = (StreamSkinningInstanceHeader)0;
    if (!isAssemblyPart) {
        skinHandles = loadStreamRasterSkinHandles(push);
        skinHeader = loadStreamSkinInstance(skinHandles.instancesBuffer, instanceIndex);
        isSkinned = (skinHeader.flags & kStreamSkinFlagEnabled) != 0u;
    }
    uint positionStride = c.positionStrideWords;
    bool hasAlphaCoverage = (c.instanceFlags & kInstanceAlphaCoverage) != 0u;
    bool isAlphaBlend = (c.instanceFlags & kInstanceAlphaBlend) != 0u;
    bool queueTriangles = !prebinned && push.hybridQueueBuffer != 0xffffffffu && !hasAlphaCoverage;
    uint vertexFlags = ((c.instanceFlags & kInstanceDoubleSided) != 0u ? kStreamVertexFlagDoubleSided : 0u) |
        (hasAlphaCoverage ? kStreamVertexFlagAlphaCoverage : 0u) |
        (isAssemblyPart ? kStreamVertexFlagAssemblyPart : 0u);
    uint alphaRefIndex = isAssemblyPart ? grp.materialIndex : instanceIndex;
    bool isOrtho = view.currentBasis.upHalfFov.w > 0.5;

    if (!isSkinned && !isOrtho && !isAlphaBlend) {
        float4 mx, my, mw;
        float depthScale, farZ;
        streamBuildLocalToClipPerspective(grp, view, mx, my, mw, depthScale, farZ);
        for (uint vertex = lane; vertex < vertexCount; vertex += 64u) {
            uint word = c.positionWord + vertex * positionStride;
            float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
            float viewZ = dot(local, mw.xyz) + mw.w;
            float4 clip = float4(
                dot(local, mx.xyz) + mx.w,
                dot(local, my.xyz) + my.w,
                depthScale * (farZ - viewZ),
                viewZ);
            float2 uv = float2(0.0);
            if (uvRange.x != 0xffffffffu && vertex < uvRange.y) {
                uint uvW = uvRange.x + vertex * 2u;
                uv = asfloat(uint2(pages[uvW], pages[uvW + 1u]));
            }
            vertices[vertex].position = clip;
            vertices[vertex].doubleSided = vertexFlags;
            vertices[vertex].texcoord = uv;
            vertices[vertex].instanceIndex = alphaRefIndex;
            vertices[vertex].viewCos = 1.0;
            if (queueTriangles) { g_StreamMeshClip[vertex] = clip; }
        }
    } else {
        float3 w0 = grp.world0;
        float3 w1 = grp.world1;
        float3 w2 = grp.world2;
        float3 w3 = grp.world3;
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
            float2 uv = float2(0.0);
            if (uvRange.x != 0xffffffffu && vertex < uvRange.y) {
                uint uvW = uvRange.x + vertex * 2u;
                uv = asfloat(uint2(pages[uvW], pages[uvW + 1u]));
            }
            vertices[vertex].position = clip;
            vertices[vertex].doubleSided = vertexFlags;
            vertices[vertex].texcoord = uv;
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
    }
    if (queueTriangles) { GroupMemoryBarrierWithGroupSync(); }
    bool reflected = c.reflected;
    for (uint i = lane; i < count; i += 64u) {
        uint3 indices = streamSoftwareTriangleFast(pages, c.triangleBaseByte, vertexCount, reflected, start + i);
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

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void gpuDrivenStreamAssetMeshMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex,
    out vertices GPUDrivenStreamAssetVertexOutput vertices[kMaxMeshletVertices],
    out indices uint3 triangles[kMaxMeshletTriangles],
    out primitives GPUDrivenStreamAssetPrimitiveOutput primitives[kMaxMeshletTriangles],
    uniform GPUDrivenStreamAssetPush push)
{
    runStreamHardwareMesh<kHybridHardwareBin>(groupID, lane, vertices, triangles, primitives, push);
}

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void gpuDrivenStreamAssetAlphaMeshMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex,
    out vertices GPUDrivenStreamAssetVertexOutput vertices[kMaxMeshletVertices],
    out indices uint3 triangles[kMaxMeshletTriangles],
    out primitives GPUDrivenStreamAssetPrimitiveOutput primitives[kMaxMeshletTriangles],
    uniform GPUDrivenStreamAssetPush push)
{
    runStreamHardwareMesh<kHybridHardwareAlphaBin>(groupID, lane, vertices, triangles, primitives, push);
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


