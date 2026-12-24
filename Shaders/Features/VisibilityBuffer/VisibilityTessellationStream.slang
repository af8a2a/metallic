#language slang 2026
implementing GPUDrivenStreamAsset;

struct TessVertex
{
    float4 position : SV_Position;
    [vk::location(0)] float2 uv : TEXCOORD0;
    [vk::location(1)] float2 bary : TEXCOORD1;
#if VISIBILITY_BUFFER_ALPHA_MASKED
    [vk::location(2)] nointerpolation uint material : TEXCOORD2;
#endif
    [vk::location(3)] float3 world : TEXCOORD3;
    [vk::location(5)] nointerpolation uint originalVisibilityId : TEXCOORD5;
    [vk::location(6)] nointerpolation uint debugPatchSeed : TEXCOORD6;
    [vk::location(4)] nointerpolation uint doubleSided : TEXCOORD4;
    [vk::location(7)] nointerpolation uint streamInstance : TEXCOORD7;
};

float4 tessDebugColor(TessVertex input, uint primitiveId)
{
    uint triangle = input.originalVisibilityId != 0u ? primitiveId : (primitiveId & 127u);
    uint color = tessDebugHash(input.debugPatchSeed ^ tessDebugHash(triangle + 1u));
    return float4(0.3 + 0.5 * float3(color & 255u, (color >> 8u) & 255u, (color >> 16u) & 255u) / 255.0, 1.0);
}

import ShaderCore;
using Metallic;

// Task/mesh patch path for the same active cut used by ordinary stream raster.
import VisibilityTessellation;
import GPUDriven;
using Metallic.GPUDriven;
groupshared float3 g_StreamTessSource[3];
groupshared float3 g_StreamTessNormal[3];
groupshared float2 g_StreamTessUv[3];
groupshared uint3 g_StreamTessRates;
groupshared uint4 g_StreamTessPattern;

[shader("amplification")]
[numthreads(32, 1, 1)]
void streamTessellationTask(uint3 group : SV_GroupID, uint lane : SV_GroupIndex,
    uniform GPUDrivenStreamAssetPush push)
{
    uint draw = hybridFlatGroup(group);
    uint candidate = draw / kTessTasksPerCluster;
    uint first = (draw % kTessTasksPerCluster) * kTessRootsPerTask;
    bool prebinned = push.hybridClusterBuffer != 0xffffffffu;
    uint record = candidate;
    bool valid = true;
    bool overflowHardware = false;
    if (prebinned) {
        StructuredBuffer<uint> bins = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.hybridClusterBuffer));
        overflowHardware = bins[kHybridBinOverflowWord] != 0u;
        valid = hybridStreamHardwareRecord(bins, candidate, record);
    }
    if (lane == 0u) {
        bool retry = false;
        // Only the first task publishes records and the early/late retry mask.
        if (!prebinned || overflowHardware) {
            g_StreamMeshValid = valid && loadStreamRasterCluster(record, true,
                first == 0u, push, g_StreamMeshCluster, retry) ? 1u : 0u;
        } else {
            g_StreamMeshValid = valid && loadStreamRasterCluster(record, push, g_StreamMeshCluster) ? 1u : 0u;
        }
        if (overflowHardware && first == 0u) { publishStreamHardwareRetry(record, retry, push); }
    }
    GroupMemoryBarrierWithGroupSync();
    valid = g_StreamMeshValid != 0u;
    StreamRasterCluster c = g_StreamMeshCluster;
    uint count = 0u;
    if (valid) {
        StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rh = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
        GPUDrivenStreamAssetRasterBindings bindings = rh[0];
        StructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
        StructuredBuffer<GPUDrivenPreviewInstance> instances = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(bindings.gpuSceneInstanceBuffer));
        StructuredBuffer<uint> data = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(bindings.tessellationBuffer));
        StructuredBuffer<uint> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
        GPUDrivenStreamAssetActiveGroup activeGroup = activeGroups[c.groupIndex];
        uint material = instances[activeGroup.gpuSceneInstanceIndex].identity.y;
        bool attributes = (pages[c.pageWord + 14u] & (kStreamPayloadAttrNormal | kStreamPayloadAttrTexcoord0)) ==
            (kStreamPayloadAttrNormal | kStreamPayloadAttrTexcoord0) &&
            streamNormalStride(pages[c.pageWord + 21u]) != 0u && pages[c.pageWord + 22u] == 1u;
        bool enabled = attributes && tessMaterial(data, material).enabled != 0u;
        uint triangleCount = c.triangleCount;
        uint vertexCount = c.vertexCount;
        if (lane == 0u) {
            g_TessPatches.record = record; g_TessPatches.first = first;
            g_TessPatches.count = triangleCount; g_TessPatches.material = material;
            g_TessPatches.enabled = enabled ? 1u : 0u;
        }
        if (!enabled) { count = first == 0u && lane == 0u ? 1u : 0u; }
        else if ((push.tessellationMaxSplitDepth & kStreamPatchDeferLegacyFlag) != 0u) { count = 0u; }
        else if (lane < kTessRootsPerTask && first + lane < triangleCount) {
            uint address = c.triangleBaseByte + (first + lane) * 3u;
            uint3 tri = uint3(readPageByte(pages, address), readPageByte(pages, address + 1u), readPageByte(pages, address + 2u));
            if (all(tri < vertexCount)) {
                uint positionStride = c.positionStrideWords;
                float3 source[3];
                for (uint i = 0u; i < 3u; ++i) {
                    uint p = c.positionWord + tri[i] * positionStride;
                    float3 local = asfloat(uint3(pages[p], pages[p + 1u], pages[p + 2u]));
                    source[i] = activeGroup.world0.xyz * local.x + activeGroup.world1.xyz * local.y + activeGroup.world2.xyz * local.z + activeGroup.world3.xyz;
                }
                StructuredBuffer<ViewConstants> views = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(c.viewConstantsBuffer));
                ViewConstants vc = views[0];
                TessView view;
                view.eye = vc.current.eye.xyz;
                view.forward = vc.currentBasis.forward.xyz;
                view.orthographic = vc.currentBasis.upHalfFov.w > 0.5;
                view.pixelScale = vc.current.viewport.z / max(2.0 * length(vc.currentBasis.upHalfFov.xyz), 0.0001);
                view.nearPlane = vc.current.clipOrtho.x;
                count = tessBuildLeaves(lane, source, view, push.tessellationEdgePixels, push.tessellationMaxFactor, push.tessellationMaxSplitDepth & 0xffu);
            }
        }
    }
    tessDispatchLeaves(lane, count);
}

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void streamTessellationMesh(uint3 group : SV_GroupID, uint lane : SV_GroupIndex,
    in payload TessPatchPayload payload, out vertices TessVertex vertices[128],
    out indices uint3 triangles[128], out primitives TessPrimitive primitives[128], uniform GPUDrivenStreamAssetPush push)
{
    if (lane == 0u) {
        g_StreamMeshValid = loadStreamRasterCluster(payload.record, push, g_StreamMeshCluster) ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_StreamMeshValid == 0u) { SetMeshOutputCounts(0, 0); return; }
    StreamRasterCluster c = g_StreamMeshCluster;
    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    GPUDrivenStreamAssetActiveGroup activeGroup = activeGroups[c.groupIndex];
    StructuredBuffer<ViewConstants> views =
        resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(c.viewConstantsBuffer));
    ViewConstants vc = views[0];
    if (payload.enabled == 0u) {
        uint vertexCount = c.vertexCount;
        SetMeshOutputCounts(vertexCount, payload.count);
        for (uint v = lane; v < vertexCount; v += 64u) {
            vertices[v].position = streamClusterClipWithView(c, v, push, vc);
            vertices[v].uv = float2(0); vertices[v].bary = float2(-1);
            vertices[v].streamInstance = activeGroup.gpuSceneInstanceIndex;
            vertices[v].uv = streamClusterUv(c, v, push);
            vertices[v].world = float3(0); vertices[v].doubleSided = (c.instanceFlags & kInstanceDoubleSided) != 0u;
            vertices[v].originalVisibilityId = 0u;
            vertices[v].debugPatchSeed = tessDebugHash(activeGroup.pageIndex ^ 0x9e3779b9u) ^ tessDebugHash(c.clusterIndex + 1u);
        }
        for (uint t = lane; t < payload.count; t += 64u) {
            triangles[t] = streamClusterTriangle(c, payload.first + t, push);
            primitives[t].visibilityId = packVisibilityId(c.recordIndex, payload.first + t);
        }
        return;
    }
    StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rh = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
    StructuredBuffer<uint> data = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(rh[0].tessellationBuffer));
    StructuredBuffer<uint> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    TessMaterial material = tessMaterial(data, payload.material);
    uint source = tessPayloadRoot(payload, group.x);
    uint originalTriangle = payload.first + source;
    uint leaf = group.x - (source == 0u ? 0u : payload.ends[source - 1u]);
    uint patchBase = (source * kTessLeavesPerRoot + leaf) * 3u;
    uint3 patch = uint3(payload.patches[patchBase], payload.patches[patchBase + 1u], payload.patches[patchBase + 2u]);
    // Decode in authored order; only the output index winding is reflected.
    uint address = c.triangleBaseByte + originalTriangle * 3u;
    uint3 original = uint3(readPageByte(pages, address), readPageByte(pages, address + 1u), readPageByte(pages, address + 2u));
    uint payloadBytes = pages[c.pageWord + 12u], normalOffset = pages[c.pageWord + 16u], uvOffset = pages[c.pageWord + 17u];
    uint normalFormat = pages[c.pageWord + 21u], normalStride = streamNormalStride(normalFormat);
    uint vertexCount = c.vertexCount;
    uint required = c.vertexOffset + vertexCount;
    if (any(original >= vertexCount) || (normalOffset | uvOffset) % 4u != 0u ||
        normalStride == 0u || normalOffset > payloadBytes || required > (payloadBytes - normalOffset) / max(normalStride, 1u) ||
        uvOffset > payloadBytes || required > (payloadBytes - uvOffset) / 8u) { SetMeshOutputCounts(0, 0); return; }
    bool reflected = c.reflected;
    if (lane < 3u) {
        uint v = c.vertexOffset + original[lane];
        uint p = c.positionWord + original[lane] * c.positionStrideWords;
        float3 local = asfloat(uint3(pages[p], pages[p + 1u], pages[p + 2u]));
        g_StreamTessSource[lane] = activeGroup.world0.xyz * local.x + activeGroup.world1.xyz * local.y + activeGroup.world2.xyz * local.z + activeGroup.world3.xyz;
        g_StreamTessNormal[lane] = transformStreamNormal(activeGroup, streamLoadNormal(pages,c.pageWord,normalOffset,v,normalFormat), float3(0, 1, 0)) *
            (reflected ? -1.0 : 1.0);
        uint uv = c.pageWord + uvOffset / 4u + v * 2u;
        g_StreamTessUv[lane] = asfloat(uint2(pages[uv], pages[uv + 1u]));
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        TessView view;
        view.eye = vc.current.eye.xyz;
        view.forward = vc.currentBasis.forward.xyz;
        view.orthographic = vc.currentBasis.upHalfFov.w > 0.5;
        view.pixelScale = vc.current.viewport.z / max(2.0 * length(vc.currentBasis.upHalfFov.xyz), 0.0001);
        view.nearPlane = vc.current.clipOrtho.x;
        g_StreamTessRates = tessPatchRates(patch, g_StreamTessSource, view, push.tessellationEdgePixels, push.tessellationMaxFactor);
        g_StreamTessPattern = tessPattern(data, g_StreamTessRates);
    }
    GroupMemoryBarrierWithGroupSync();
    SetMeshOutputCounts(g_StreamTessPattern.y, g_StreamTessPattern.w);
    if (lane < g_StreamTessPattern.y) {
        float3 bary = tessPatchDomain(tessBary(data, g_StreamTessPattern, lane), g_StreamTessRates, patch, g_StreamTessSource);
        float3 p, n; float2 uv;
        tessSourceDomain(bary, g_StreamTessSource, g_StreamTessNormal, g_StreamTessUv, p, n, uv);
        p += n * tessHeight(material, uv);
        float4 clip = streamProjectWorldToClip(p, vc);
        vertices[lane].streamInstance = activeGroup.gpuSceneInstanceIndex;
        vertices[lane].position = clip; vertices[lane].uv = uv;
        vertices[lane].bary = bary.yz;
        vertices[lane].world = p; vertices[lane].doubleSided = (c.instanceFlags & kInstanceDoubleSided) != 0u;
        vertices[lane].originalVisibilityId = packVisibilityId(c.recordIndex, originalTriangle);
        vertices[lane].debugPatchSeed = tessDebugPatchSeed(
            tessDebugHash(activeGroup.pageIndex ^ 0x9e3779b9u) ^ tessDebugHash(c.clusterIndex + 1u), originalTriangle, patch);
    }
    for (uint t = lane; t < g_StreamTessPattern.w; t += 64u) {
        uint3 tri = tessTriangle(data, g_StreamTessPattern, t);
        triangles[t] = reflected ? tri.xzy : tri;
        primitives[t].visibilityId = t;
    }
}

[shader("fragment")]
TessFragment streamTessellationFragment(TessVertex input, uint visibilityId : SV_PrimitiveID, bool front : SV_IsFrontFace, uniform GPUDrivenStreamAssetPush push)
{
    if (!front && input.doubleSided == 0u) { discard; }
    if (!streamAlphaAccepts(input.streamInstance, input.uv, uint2(input.position.xy), front, 1.0, push)) { discard; }
    TessFragment output;
    output.visibility = input.originalVisibilityId != 0u ? input.originalVisibilityId : visibilityId;
    output.debugColor = tessDebugColor(input, visibilityId);
    // Derivatives of the displaced plane avoid Slang's unsupported user
    // per-primitive fragment varyings (slang#7019). Preserve authored winding.
    output.domain = tessSurfaceDomain(input.bary, input.world, input.uv, front);
    return output;
}
