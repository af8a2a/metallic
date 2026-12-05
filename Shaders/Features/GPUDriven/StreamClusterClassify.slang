#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

// Classification consumes only the selected camera, instance transform and
// the cull pass's prevalidated geometry addresses. Keep the raster ABI unchanged.
public struct StreamClassifyDesc
{
    public float3 eye; public float nearZ;
    public float3 right; public float farZ;
    public float3 up; public float aspect;
    public float3 forward; public float yScale;
    public float2 jitter; public float halfHeight; public uint projFlags;
    public float4 world0, world1, world2, world3;
    public uint positionWord, positionStrideWords, vertexCount, triangleCount;
    public uint triangleBaseByte, renderCamera;
};
public groupshared StreamClassifyDesc g_StreamClassify;

// Keep the original projectPosition arithmetic, including render-camera jitter.
float4 projectStreamClassifyPosition(float3 worldPosition, StreamClassifyDesc c)
{
    float3 cameraVector = worldPosition - c.eye;
    float3 viewPosition = float3(
        dot(cameraVector, c.right),
        dot(cameraVector, c.up),
        dot(cameraVector, c.forward));

    bool ortho = (c.projFlags & 1u) != 0u;
    float ndcZ = conservativeProjectDepth(viewPosition.z, c.nearZ, c.farZ, ortho);

    if (ortho) {
        float4 clip = float4(
            viewPosition.x / (c.halfHeight * c.aspect),
            viewPosition.y / c.halfHeight,
            ndcZ,
            1.0);
        if (c.renderCamera != 0u) {
            clip.xy -= c.jitter * clip.w;
        }
        return clip;
    }

    float w = viewPosition.z;
    float4 clip = float4(
        viewPosition.x * c.yScale / c.aspect,
        viewPosition.y * c.yScale,
        ndcZ * w,
        w);
    if (c.renderCamera != 0u) {
        clip.xy -= c.jitter * clip.w;
    }
    return clip;
}

float4 streamClassifyClip(StreamClassifyDesc c, uint vertex, GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    uint word = c.positionWord + vertex * c.positionStrideWords;
    float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
    float3 world = c.world0.xyz * local.x + c.world1.xyz * local.y +
        c.world2.xyz * local.z + c.world3.xyz;
    float4 clip = projectStreamClassifyPosition(world, c);
    clip.y = -clip.y;
    return clip;
}

uint3 streamClassifyTriangle(StreamClassifyDesc c, uint triangle, GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    uint address = c.triangleBaseByte + triangle * 3u;
    uint3 indices = uint3(readPageByte(pages, address), readPageByte(pages, address + 1u), readPageByte(pages, address + 2u));
    // Retain the existing malformed-index fallback in the stream HW decoder.
    // Classification bounds are symmetric in triangle winding, so reflected
    // instances do not need a winding swap here.
    return uint3(indices.x < c.vertexCount ? indices.x : 0u,
        indices.y < c.vertexCount ? indices.y : 0u, indices.z < c.vertexCount ? indices.z : 0u);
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
    uint record = bins[hybridCandidateBase(bins[5]) + candidate * 2u];
    // P1 cull guarantees every queued item is eligible for exact classification.
    // Only the P0 comparison entry retains the dependent bindings/instance loads.
    if (checkHardware) {
        StructuredBuffer<GPUDrivenStreamAssetRasterBindings> raster = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
        bool needsCoverage = false;
        if (raster[0].gpuSceneInstanceBuffer != 0xffffffffu) {
            StructuredBuffer<GPUDrivenStreamAssetActiveGroup> groups = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
            StructuredBuffer<GPUDrivenPreviewInstance> instances = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(raster[0].gpuSceneInstanceBuffer));
            needsCoverage = (instances[groups[record / bins[13]].gpuSceneInstanceIndex].identity.w & 12u) != 0u;
        }
        if (raster[0].tessellationBuffer != 0xffffffffu || needsCoverage) {
            if (lane == 0u) { hybridClassifyCluster(bins, 0u, record, candidate); }
            return;
        }
    }
    // All fields have exactly one writer. The first subgroup spreads the
    // independent loads; the existing group barrier publishes them to all 128 lanes.
    if (lane < WaveGetLaneCount()) {
        StructuredBuffer<GPUDrivenStreamAssetParams> params =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetParams>>(push.paramsBuffer));
        StructuredBuffer<GPUDrivenStreamAssetActiveGroup> groups =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
        bool renderCamera = params[0].renderViewport.y > 0.0;
        uint groupIndex = record / bins[13];
        // Also covers subgroups smaller than the number of descriptor fields.
        for (uint field = lane; field < 10u; field += WaveGetLaneCount()) {
            switch (field) {
            case 0: {
                float4 eye = renderCamera ? params[0].renderEye : params[0].eye;
                float4 center = renderCamera ? params[0].renderCenter : params[0].center;
                float4 upProjection = renderCamera ? params[0].renderUpProjection : params[0].upProjection;
                float4 viewport = renderCamera ? params[0].renderViewport : params[0].viewport;
                float4 clipOrtho = renderCamera ? params[0].renderClipOrtho : params[0].clipOrtho;
                float3 forward = safeNormalize(center.xyz - eye.xyz, float3(0.0, 0.0, -1.0));
                float3 cameraUp = safeNormalize(upProjection.xyz, float3(0.0, 1.0, 0.0));
                float3 right = safeNormalize(cross(forward, cameraUp), float3(1.0, 0.0, 0.0));
                float3 up = safeNormalize(cross(right, forward), float3(0.0, 1.0, 0.0));
                float nearZ = max(clipOrtho.x, 0.0001);
                float farZ = max(clipOrtho.y, nearZ + 0.0001);
                float aspect = max(viewport.x, 0.001);
                float halfHeight = max(clipOrtho.z * 0.5, 0.0001);
                float yScale = 1.0 / tan(clamp(viewport.w, 0.017453292, 3.12413936) * 0.5);
                g_StreamClassify.eye = eye.xyz;
                g_StreamClassify.nearZ = nearZ;
                g_StreamClassify.right = right;
                g_StreamClassify.farZ = farZ;
                g_StreamClassify.up = up;
                g_StreamClassify.aspect = aspect;
                g_StreamClassify.forward = forward;
                g_StreamClassify.yScale = yScale;
                g_StreamClassify.jitter = renderCamera ? 2.0 * float2(eye.w, -center.w) / viewport.yz : float2(0.0);
                g_StreamClassify.halfHeight = halfHeight;
                g_StreamClassify.projFlags = upProjection.w > 0.5 ? 1u : 0u;
                break;
            }
            case 1: g_StreamClassify.world0 = groups[groupIndex].world0; break;
            case 2: g_StreamClassify.world1 = groups[groupIndex].world1; break;
            case 3: g_StreamClassify.world2 = groups[groupIndex].world2; break;
            case 4: g_StreamClassify.world3 = groups[groupIndex].world3; break;
            case 5: g_StreamClassify.positionWord = bins[item + 1u]; break;
            case 6: {
                uint counts = bins[item + 2u];
                g_StreamClassify.vertexCount = counts & 0xffffu;
                g_StreamClassify.triangleCount = (counts >> 16u) & 0x7fffu;
                g_StreamClassify.positionStrideWords = (counts & 0x80000000u) != 0u ? 3u : 4u;
                break;
            }
            case 7: g_StreamClassify.triangleBaseByte = bins[item + 3u]; break;
            case 8: g_StreamBinHardware = 0u; break;
            case 9: g_StreamClassify.renderCamera = renderCamera ? 1u : 0u; break;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    float2 viewport = float2(bins[6], bins[7]);
    uint vertexCount = g_StreamClassify.vertexCount;
    for (uint v = lane; v < vertexCount; v += 32u) {
        float4 clip = streamClassifyClip(g_StreamClassify, v, push);
        bool valid = all(isfinite(clip)) && clip.w > 0.000001 && clip.z >= 0.0 && (clip.w - clip.z) >= 0.0;
        float2 screen = valid ? (clip.xy / clip.w * 0.5 + 0.5) * viewport : float2(0.0);
        valid = valid && all(isfinite(screen)) && all(screen >= -32.0) && all(screen <= viewport + 32.0);
        g_StreamRasterClip[v] = float4(screen, valid ? 1.0 : 0.0, 0.0);
    }
    GroupMemoryBarrierWithGroupSync();
    float maxPixels = asfloat(bins[8]);
    uint triangleCount = g_StreamClassify.triangleCount;
    bool hardware = false;
    if (WaveGetLaneCount() >= 32u) {
        for (uint base = 0u; base < triangleCount; base += 32u) {
            uint t = base + lane;
            if (t < triangleCount) {
                uint3 tri = streamClassifyTriangle(g_StreamClassify, t, push);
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
        if (lane == 0u) { hybridClassifyCluster(bins, hardware ? 0u : kHybridSoftwareBin, record, candidate); }
    } else {
        for (uint t = lane; t < triangleCount && !hardware; t += 32u) {
            uint3 tri = streamClassifyTriangle(g_StreamClassify, t, push);
            float3 v0 = g_StreamRasterClip[tri.x].xyz;
            float3 v1 = g_StreamRasterClip[tri.y].xyz;
            float3 v2 = g_StreamRasterClip[tri.z].xyz;
            float2 extent = max(v0.xy, max(v1.xy, v2.xy)) - min(v0.xy, min(v1.xy, v2.xy));
            hardware = v0.z < 0.5 || v1.z < 0.5 || v2.z < 0.5 || max(extent.x, extent.y) > maxPixels;
        }
        bool waveHardware = WaveActiveAnyTrue(hardware);
        if (WaveIsFirstLane() && waveHardware) { InterlockedOr(g_StreamBinHardware, 1u); }
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u) { hybridClassifyCluster(bins, g_StreamBinHardware != 0u ? 0u : kHybridSoftwareBin, record, candidate); }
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
