module GPUDrivenStreamGroupRaster;

import ShaderCore;
using Metallic;

// Production stream raster for fixed wave32 devices; 64/128 are A/B references.
import GPUDrivenStreamAsset;
import GPUDriven;
using Metallic.GPUDriven;

void rasterStreamClusterGroup(uint3 group, uint lane, GPUDrivenStreamAssetPush push, uint groupSize, uint variant = kHybridRasterVariantReference)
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
    uint width = bins[kHybridBinWidthWord];
    uint height = bins[kHybridBinHeightWord];
    uint subpixelBits = bins[kHybridBinSubpixelBitsWord];
    uint pixelBuffer = bins[kHybridBinPixelBufferWord];
    for (uint vertexIndex = lane; vertexIndex < g_StreamSoftware.vertexCount; vertexIndex += groupSize) {
        HybridScreenVertex vertex = hybridPrepareVertex(streamSoftwareClip(vertexIndex, push), float2(width, height), subpixelBits);
        g_StreamRasterWords[vertexIndex] = uint4(uint2(vertex.position), asuint(vertex.depth), 0u);
    }
    GroupMemoryBarrierWithGroupSync();
    bool doubleSided = (g_StreamSoftware.instanceFlags & kInstanceDoubleSided) != 0u;
    for (uint triangle = lane; triangle < g_StreamSoftware.triangleCount; triangle += groupSize) {
        uint3 tri = streamSoftwareTriangle(triangle, push);
        HybridScreenVertex a, b, c;
        a.position = asint(g_StreamRasterWords[tri.x].xy); a.depth = asfloat(g_StreamRasterWords[tri.x].z);
        b.position = asint(g_StreamRasterWords[tri.y].xy); b.depth = asfloat(g_StreamRasterWords[tri.y].z);
        c.position = asint(g_StreamRasterWords[tri.z].xy); c.depth = asfloat(g_StreamRasterWords[tri.z].z);
        if (variant == kHybridRasterVariantReference) {
            hybridRasterPreparedTriangle(a, b, c,
                packVisibilityId(g_StreamSoftware.recordIndex, triangle), doubleSided,
                width, height, subpixelBits, pixelBuffer, false);
        } else {
            hybridRasterPreparedTriangleVariant(a, b, c,
                packVisibilityId(g_StreamSoftware.recordIndex, triangle), doubleSided,
                width, height, subpixelBits, pixelBuffer, variant);
        }
    }
}

// The host gates these entries on fixed subgroup size 32.
[shader("compute")]
[numthreads(32, 1, 1)]
void streamClusterRasterGroup32Main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    rasterStreamClusterGroup(group, lane, push, 32u, kHybridRasterVariantReference);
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
