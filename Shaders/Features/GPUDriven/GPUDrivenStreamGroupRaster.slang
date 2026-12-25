module GPUDrivenStreamGroupRaster;

import ShaderCore;
using Metallic;

// Production stream raster for fixed wave32 devices; 64/128 are A/B references.
import GPUDrivenStreamAsset;
import GPUDriven;
using Metallic.GPUDriven;

void rasterStreamClusterGroup(uint3 group, uint lane, GPUDrivenStreamAssetPush push, uint groupSize,
    uint variant = kHybridRasterVariantReference, bool useFastRaster = false)
{
    StructuredBuffer<uint> bins =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.hybridClusterBuffer));
    uint record;
    if (!hybridBinRecord(bins, kHybridSoftwareBin, hybridFlatGroup(group), record)) { return; }

    uint groupIndex;
    uint positionWord;
    uint vertexOffset;
    uint triangleByte;
    uint recordIndex;
    uint instanceFlags;
    uint meta;
    uint viewConstantsBuffer;
    if (groupSize == 32u) {
        // Single-warp workgroup: load wave-uniform descriptor directly in registers
        // (eliminates g_StreamSoftware LDS round-trip and 1 of 2 group barriers).
        StreamRasterCluster cluster;
        if (!loadStreamRasterCluster(record, push, cluster)) { return; }
        groupIndex = cluster.groupIndex;
        positionWord = cluster.positionWord;
        vertexOffset = cluster.vertexOffset;
        triangleByte = cluster.triangleBaseByte;
        recordIndex = cluster.recordIndex;
        instanceFlags = cluster.instanceFlags;
        meta = cluster.packedMeta;
        viewConstantsBuffer = cluster.viewConstantsBuffer;
    } else {
        if (lane < WaveGetLaneCount()) {
            bool valid = loadStreamSoftwareWave(record, push);
            if (lane == 0u) { g_StreamSoftwareValid = valid ? 1u : 0u; }
        }
        GroupMemoryBarrierWithGroupSync();
        if (g_StreamSoftwareValid == 0u) { return; }
        groupIndex = g_StreamSoftware.groupIndex;
        positionWord = g_StreamSoftware.positionWord;
        vertexOffset = g_StreamSoftware.vertexOffset;
        triangleByte = g_StreamSoftware.triangleByte;
        recordIndex = g_StreamSoftware.recordIndex;
        instanceFlags = g_StreamSoftware.instanceFlags;
        meta = g_StreamSoftware.packedMeta;
        viewConstantsBuffer = g_StreamSoftware.viewConstantsBuffer;
    }

    uint width = bins[kHybridBinWidthWord];
    uint height = bins[kHybridBinHeightWord];
    uint subpixelBits = bins[kHybridBinSubpixelBitsWord];
    uint pixelBuffer = bins[kHybridBinPixelBufferWord];

    uint vertexCount = (meta >> kStreamClusterVertexCountShift) & kStreamClusterCountMask;
    uint triangleCount = (meta >> kStreamClusterTriangleCountShift) & kStreamClusterCountMask;
    uint positionStride = (meta & kStreamClusterFlagPositionStride3) != 0u ? 3u : 4u;
    bool reflected = (meta & kStreamClusterFlagReflected) != 0u;

    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    StructuredBuffer<GPUDrivenStreamAssetActiveGroup> groups =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(push.activeGroupBuffer));
    StructuredBuffer<ViewConstants> views =
        resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(viewConstantsBuffer));
    ViewConstants view = views[0];
    float3 w0 = groups[groupIndex].world0.xyz;
    float3 w1 = groups[groupIndex].world1.xyz;
    float3 w2 = groups[groupIndex].world2.xyz;
    float3 w3 = groups[groupIndex].world3.xyz;
    bool isAssemblyPart = (groups[groupIndex].flags & kStreamAssemblyGroupFlagPart) != 0u;
    bool isSkinned = false;
    if (!isAssemblyPart) {
        StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rh =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
        uint skinInstBuf = rh[0].skinInstancesBuffer;
        if (skinInstBuf != 0xffffffffu) {
            isSkinned = (loadStreamSkinInstance(skinInstBuf, groups[groupIndex].gpuSceneInstanceIndex).flags & kStreamSkinFlagEnabled) != 0u;
        }
    }
    bool isOrtho = view.currentBasis.upHalfFov.w > 0.5;

    if (!isSkinned && !isOrtho) {
        // Hoist Local -> SubpixelScreen 4x3 projection once per cluster (9 ALU/vertex).
        // Shared across all Group32 variants for byte-exact depth/visibility parity.
        float3 fwd = view.currentBasis.forward.xyz;
        float jx = view.frame.z != 0u ? 2.0 * view.jitter.x * view.currentBasis.forward.w : 0.0;
        float jy = view.frame.z != 0u ? 2.0 * view.jitter.y * view.currentBasis.rightHalfFov.w : 0.0;
        float3 rx = view.currentBasis.rightHalfFov.xyz * view.currentBasis.projection.x - jx * fwd;
        float3 ry = -(view.currentBasis.upHalfFov.xyz * view.currentBasis.projection.y + jy * fwd);
        float3 relW3 = w3 - view.current.eye.xyz;
        float4 mw = float4(dot(w0, fwd), dot(w1, fwd), dot(w2, fwd), dot(relW3, fwd));
        float4 mx = float4(dot(w0, rx), dot(w1, rx), dot(w2, rx), dot(relW3, rx));
        float4 my = float4(dot(w0, ry), dot(w1, ry), dot(w2, ry), dot(relW3, ry));
        float subScale = float(1u << subpixelBits);
        float sx = 0.5 * float(width) * subScale;
        float sy = 0.5 * float(height) * subScale;
        mx = mx * sx + mw * sx;
        my = my * sy + mw * sy;
        float nearZ = max(view.current.clipOrtho.x, 0.0001);
        float farZ = max(view.current.clipOrtho.y, nearZ + 0.0001);
        float invRange = 1.0 / (farZ - nearZ);
        float depthA = (nearZ * farZ) * invRange;
        float depthB = -nearZ * invRange;
        for (uint vertexIndex = lane; vertexIndex < vertexCount; vertexIndex += groupSize) {
            uint word = positionWord + vertexIndex * positionStride;
            float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
            float invW = 1.0 / max(dot(local, mw.xyz) + mw.w, 1e-6);
            int2 pos = int2(floor(float2(dot(local, mx.xyz) + mx.w, dot(local, my.xyz) + my.w) * invW + 0.5));
            float depth = depthA * invW + depthB;
            g_StreamRasterWords[vertexIndex] = uint4(uint2(pos), asuint(depth), 0u);
        }
    } else {
        float2 viewport = float2(width, height);
        StreamSkinningHandles skinHandles = (StreamSkinningHandles)0;
        StreamSkinningInstanceHeader skinHeader = (StreamSkinningInstanceHeader)0;
        uint skinPageIndex = 0u;
        if (isSkinned) {
            skinHandles = loadStreamRasterSkinHandles(push);
            skinHeader = loadStreamSkinInstance(skinHandles.instancesBuffer, groups[groupIndex].gpuSceneInstanceIndex);
            skinPageIndex = groups[groupIndex].pageIndex;
        }
        for (uint vertexIndex = lane; vertexIndex < vertexCount; vertexIndex += groupSize) {
            uint word = positionWord + vertexIndex * positionStride;
            float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
            if (isSkinned) {
                local = deformStreamLocalPosition(
                    skinHandles, skinHeader, skinPageIndex, vertexOffset + vertexIndex, false, local);
            }
            float3 worldPos = w0 * local.x + w1 * local.y + w2 * local.z + w3;
            HybridScreenVertex vertex = hybridPrepareVertex(streamProjectWorldToClip(worldPos, view), viewport, subpixelBits);
            g_StreamRasterWords[vertexIndex] = uint4(uint2(vertex.position), asuint(vertex.depth), 0u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    bool doubleSided = (instanceFlags & kInstanceDoubleSided) != 0u;
    for (uint triangle = lane; triangle < triangleCount; triangle += groupSize) {
        uint3 tri = streamSoftwareTriangleFast(pages, triangleByte, vertexCount, reflected, triangle);
        HybridScreenVertex a, b, c;
        a.position = asint(g_StreamRasterWords[tri.x].xy); a.depth = asfloat(g_StreamRasterWords[tri.x].z);
        b.position = asint(g_StreamRasterWords[tri.y].xy); b.depth = asfloat(g_StreamRasterWords[tri.y].z);
        c.position = asint(g_StreamRasterWords[tri.z].xy); c.depth = asfloat(g_StreamRasterWords[tri.z].z);
        if (useFastRaster) {
            hybridRasterPreparedTriangleFast(a, b, c,
                packVisibilityId(recordIndex, triangle), doubleSided,
                width, height, subpixelBits, pixelBuffer);
        } else if (variant == kHybridRasterVariantReference) {
            hybridRasterPreparedTriangle(a, b, c,
                packVisibilityId(recordIndex, triangle), doubleSided,
                width, height, subpixelBits, pixelBuffer, false);
        } else {
            hybridRasterPreparedTriangleVariant(a, b, c,
                packVisibilityId(recordIndex, triangle), doubleSided,
                width, height, subpixelBits, pixelBuffer, variant);
        }
    }
}

// The host gates these entries on fixed subgroup size 32.
[shader("compute")]
[numthreads(32, 1, 1)]
void streamClusterRasterGroup32Main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    rasterStreamClusterGroup(group, lane, push, 32u, kHybridRasterVariantReference, true);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void streamClusterRasterGroup32MicroMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    rasterStreamClusterGroup(group, lane, push, 32u, kHybridRasterVariantMicro1x1);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void streamClusterRasterGroup32ScanlineMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    rasterStreamClusterGroup(group, lane, push, 32u, kHybridRasterVariantScanline);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void streamClusterRasterGroup32AdaptiveMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    rasterStreamClusterGroup(group, lane, push, 32u, kHybridRasterVariantAdaptive);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void streamClusterRasterGroup64Main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    rasterStreamClusterGroup(group, lane, push, 64u, kHybridRasterVariantReference);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void streamClusterRasterGroup128Main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    rasterStreamClusterGroup(group, lane, push, 128u, kHybridRasterVariantReference);
}
