module GPUDrivenStreamGroupRaster;

import ShaderCore;
using Metallic;

// Production stream raster for fixed wave32 devices; 64/128 are A/B references.
import GPUDrivenStreamAsset;
import GPUDriven;
using Metallic.GPUDriven;

// Split pos (8 B) + depth (4 B) per vertex for 2 independent Wave32 clusters/CTA (3 KB LDS total).
// Keeping pos and depth separate lets ~74% rejected triangles skip the LDS depth read completely,
// and running 2 Wave32 clusters per 64-thread CTA breaks NVIDIA's 24-CTA/SM occupancy ceiling
// (24 -> 48 warps/SM) with zero cross-warp barriers via Scope::Subgroup WARPSYNC.
groupshared int2  g_StreamPos2[2][128];
groupshared float g_StreamDepth2[2][128];

void streamGroupSubgroupBarrier()
{
    // Scope::Subgroup (3), MemorySemantics::AcquireRelease | WorkgroupMemory (0x108).
    spirv_asm {
        OpControlBarrier $(3u) $(3u) $(0x108u);
    };
}

void rasterStreamClusterWave32Fast(uint item, uint waveId, uint subLane, GPUDrivenStreamAssetPush push)
{
    StructuredBuffer<uint> bins =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.hybridClusterBuffer));
    uint record;
    if (!hybridBinRecord(bins, kHybridSoftwareBin, item, record)) { return; }

    StreamRasterCluster cluster;
    StreamRasterWorldInfo grp;
    if (!loadStreamRasterClusterWithWorld(record, push, cluster, grp)) { return; }

    uint positionWord = cluster.positionWord;
    uint vertexOffset = cluster.vertexOffset;
    uint triangleByte = cluster.triangleBaseByte;
    uint recordIndex = cluster.recordIndex;
    uint instanceFlags = cluster.instanceFlags;
    uint meta = cluster.packedMeta;
    uint viewConstantsBuffer = cluster.viewConstantsBuffer;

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
    StructuredBuffer<ViewConstants> views =
        resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(viewConstantsBuffer));
    ViewConstants view = views[0];
    float3 w0 = grp.world0;
    float3 w1 = grp.world1;
    float3 w2 = grp.world2;
    float3 w3 = grp.world3;
    bool isAssemblyPart = (grp.flags & kStreamAssemblyGroupFlagPart) != 0u;
    bool isSkinned = false;
    if (!isAssemblyPart) {
        StructuredBuffer<GPUDrivenStreamAssetRasterBindings> rh =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
        uint skinInstBuf = rh[0].skinInstancesBuffer;
        if (skinInstBuf != 0xffffffffu) {
            isSkinned = (loadStreamSkinInstance(skinInstBuf, grp.gpuSceneInstanceIndex).flags & kStreamSkinFlagEnabled) != 0u;
        }
    }
    bool isOrtho = view.currentBasis.upHalfFov.w > 0.5;

    if (!isSkinned && !isOrtho) {
        // Hoist Local -> SubpixelScreen 4x3 projection once per cluster (9 ALU/vertex).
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
        for (uint vertexIndex = subLane; vertexIndex < vertexCount; vertexIndex += 32u) {
            uint word = positionWord + vertexIndex * positionStride;
            float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
            float invW = 1.0 / max(dot(local, mw.xyz) + mw.w, 1e-6);
            int2 pos = int2(floor(float2(dot(local, mx.xyz) + mx.w, dot(local, my.xyz) + my.w) * invW + 0.5));
            float depth = depthA * invW + depthB;
            g_StreamPos2[waveId][vertexIndex] = pos;
            g_StreamDepth2[waveId][vertexIndex] = depth;
        }
    } else {
        float2 viewport = float2(width, height);
        StreamSkinningHandles skinHandles = (StreamSkinningHandles)0;
        StreamSkinningInstanceHeader skinHeader = (StreamSkinningInstanceHeader)0;
        uint skinPageIndex = 0u;
        if (isSkinned) {
            skinHandles = loadStreamRasterSkinHandles(push);
            skinHeader = loadStreamSkinInstance(skinHandles.instancesBuffer, grp.gpuSceneInstanceIndex);
            skinPageIndex = grp.pageIndex;
        }
        for (uint vertexIndex = subLane; vertexIndex < vertexCount; vertexIndex += 32u) {
            uint word = positionWord + vertexIndex * positionStride;
            float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
            if (isSkinned) {
                local = deformStreamLocalPosition(
                    skinHandles, skinHeader, skinPageIndex, vertexOffset + vertexIndex, false, local);
            }
            float3 worldPos = w0 * local.x + w1 * local.y + w2 * local.z + w3;
            HybridScreenVertex vertex = hybridPrepareVertex(streamProjectWorldToClip(worldPos, view), viewport, subpixelBits);
            g_StreamPos2[waveId][vertexIndex] = vertex.position;
            g_StreamDepth2[waveId][vertexIndex] = vertex.depth;
        }
    }
    streamGroupSubgroupBarrier();

    bool doubleSided = (instanceFlags & kInstanceDoubleSided) != 0u;
    for (uint triangle = subLane; triangle < triangleCount; triangle += 32u) {
        uint3 tri = streamSoftwareTriangleFast(pages, triangleByte, vertexCount, reflected, triangle);
        int2 p0 = g_StreamPos2[waveId][tri.x];
        int2 p1 = g_StreamPos2[waveId][tri.y];
        int2 p2 = g_StreamPos2[waveId][tri.z];
        int2 sP1, sP2, lower, upper;
        int3 bias, rowEdges;
        bool swapped;
        int area;
        if (hybridRasterSetupPosFast(p0, p1, p2, doubleSided, width, height, subpixelBits,
                sP1, sP2, swapped, area, lower, upper, bias, rowEdges)) {
            float z0 = g_StreamDepth2[waveId][tri.x];
            float z1 = g_StreamDepth2[waveId][swapped ? tri.z : tri.y];
            float z2 = g_StreamDepth2[waveId][swapped ? tri.y : tri.z];
            hybridRasterCommitFast(p0, sP1, sP2, z0, z1, z2, area, lower, upper, bias, rowEdges,
                packVisibilityId(recordIndex, triangle), width, height, subpixelBits, pixelBuffer);
        }
    }
}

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
    rasterStreamClusterWave32Fast(hybridFlatGroup(group), 0u, lane, push);
}

// Production Dual-Wave32: 2 independent 32-lane clusters per 64-thread CTA.
[shader("compute")]
[numthreads(64, 1, 1)]
void streamClusterRasterGroup32x2Main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    uint waveId = lane >> 5u;
    uint subLane = lane & 31u;
    rasterStreamClusterWave32Fast(hybridFlatGroup(group) * 2u + waveId, waveId, subLane, push);
}

// Ultra-lean unskinned-perspective Dual-Wave32 specialization: zero skinning/ortho code,
// zero UDIVs, pre-validated cluster loader, and hoisted triangle-loop constants for peak SM occupancy.
[shader("compute")]
[numthreads(64, 1, 1)]
void streamClusterRasterGroup32x2FastMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform GPUDrivenStreamAssetPush push)
{
    uint waveId = lane >> 5u;
    uint subLane = lane & 31u;
    uint item = hybridFlatGroup(group) * 2u + waveId;

    StructuredBuffer<uint> bins =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.hybridClusterBuffer));
    uint record;
    if (!hybridBinRecord(bins, kHybridSoftwareBin, item, record)) { return; }

    StreamRasterCluster cluster;
    StreamRasterWorldInfo grp;
    if (!loadStreamRasterClusterPrevalidated(record, push, cluster, grp)) { return; }

    uint width = bins[kHybridBinWidthWord];
    uint height = bins[kHybridBinHeightWord];
    uint subpixelBits = bins[kHybridBinSubpixelBitsWord];
    uint pixelBuffer = bins[kHybridBinPixelBufferWord];

    uint meta = cluster.packedMeta;
    uint vertexCount = (meta >> kStreamClusterVertexCountShift) & kStreamClusterCountMask;
    uint triangleCount = (meta >> kStreamClusterTriangleCountShift) & kStreamClusterCountMask;
    uint positionStride = (meta & kStreamClusterFlagPositionStride3) != 0u ? 3u : 4u;
    bool reflected = (meta & kStreamClusterFlagReflected) != 0u;
    uint positionWord = cluster.positionWord;

    StructuredBuffer<uint> pages =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.pageBuffer));
    StructuredBuffer<ViewConstants> views =
        resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(cluster.viewConstantsBuffer));
    ViewConstants view = views[0];

    // Hoist Local -> SubpixelScreen 4x3 projection once per cluster (9 ALU/vertex).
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
        for (uint vertexIndex = subLane; vertexIndex < vertexCount; vertexIndex += 32u) {
            uint word = positionWord + vertexIndex * positionStride;
            float3 local = float3(asfloat(pages[word]), asfloat(pages[word + 1u]), asfloat(pages[word + 2u]));
            float invW = 1.0 / max(dot(local, mw.xyz) + mw.w, 1e-6);
            int2 pos = int2(floor(float2(dot(local, mx.xyz) + mx.w, dot(local, my.xyz) + my.w) * invW + 0.5));
            g_StreamPos2[waveId][vertexIndex] = pos;
            g_StreamDepth2[waveId][vertexIndex] = depthA * invW + depthB;
        }
    }
    streamGroupSubgroupBarrier();

    // Hoist all loop-invariant raster constants & pixelBuffer handle ONCE outside the triangle loop.
    uint triangleByte = cluster.triangleBaseByte;
    uint recordIndex = cluster.recordIndex;
    bool doubleSided = (cluster.instanceFlags & kInstanceDoubleSided) != 0u;
    int scale = 1 << subpixelBits;
    int halfScale = scale >> 1;
    int2 maxPixel = int2(int(width) - 1, int(height) - 1);
    bool useTiled = ((width | height) & 7u) == 0u;
    uint tilesX = width >> 3u;
    RWStructuredBuffer<uint64_t> pixels =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(pixelBuffer));

    for (uint triangle = subLane; triangle < triangleCount; triangle += 32u) {
        uint3 tri = streamSoftwareTriangleFast(pages, triangleByte, vertexCount, reflected, triangle);
        int2 p0 = g_StreamPos2[waveId][tri.x];
        int2 p1 = g_StreamPos2[waveId][tri.y];
        int2 p2 = g_StreamPos2[waveId][tri.z];

        int2 lower = max(int2(0), (min(p0, min(p1, p2)) + (halfScale - 1)) >> int(subpixelBits));
        int2 upper = min(maxPixel, (max(p0, max(p1, p2)) - halfScale) >> int(subpixelBits));
        if (any(lower > upper)) { continue; }

        int2 d01 = p1 - p0;
        int2 d02 = p2 - p0;
        int area = d01.x * d02.y - d01.y * d02.x;
        if (area == 0 || (!doubleSided && area > 0)) { continue; }
        bool swapped = area < 0;
        if (swapped) {
            int2 tmp = p1; p1 = p2; p2 = tmp;
            area = -area;
        }

        int2 e0d = p2 - p1;
        int2 e1d = p0 - p2;
        int2 e2d = p1 - p0;
        int3 bias = int3(
            (e0d.y < 0 || (e0d.y == 0 && e0d.x > 0)) ? 0 : -1,
            (e1d.y < 0 || (e1d.y == 0 && e1d.x > 0)) ? 0 : -1,
            (e2d.y < 0 || (e2d.y == 0 && e2d.x > 0)) ? 0 : -1);
        int2 pt = lower * scale + halfScale;
        int2 q0 = pt - p1;
        int2 q1 = pt - p2;
        int2 q2 = pt - p0;
        int3 rowEdges = int3(
            e0d.x * q0.y - e0d.y * q0.x,
            e1d.x * q1.y - e1d.y * q1.x,
            e2d.x * q2.y - e2d.y * q2.x) + bias;

        bool is1x1 = all(lower == upper);
        if (is1x1 && ((rowEdges.x | rowEdges.y | rowEdges.z) < 0)) { continue; }

        float z0 = g_StreamDepth2[waveId][tri.x];
        float z1 = g_StreamDepth2[waveId][swapped ? tri.z : tri.y];
        float z2 = g_StreamDepth2[waveId][swapped ? tri.y : tri.z];
        float invArea = 1.0 / float(area);
        float d1 = (z1 - z0) * invArea;
        float d2 = (z2 - z0) * invArea;
        uint visibilityId = packVisibilityId(recordIndex, triangle);

        if (is1x1) {
            float depth = saturate(z0 + float(rowEdges.y - bias.y) * d1 + float(rowEdges.z - bias.z) * d2);
            uint ux = uint(lower.x);
            uint uy = uint(lower.y);
            uint addr = useTiled
                ? ((((uy >> 3u) * tilesX + (ux >> 3u)) << 6u) | ((uy & 7u) << 3u) | (ux & 7u))
                : (uy * width + ux);
            InterlockedMax(pixels[addr], (uint64_t(asuint(depth)) << 32u) | uint64_t(visibilityId));
            continue;
        }

        int3 stepX = -int3(e0d.y, e1d.y, e2d.y) * scale;
        int3 stepY = int3(e0d.x, e1d.x, e2d.x) * scale;
        for (int y = lower.y; y <= upper.y; ++y) {
            int3 edges = rowEdges;
            uint uy = uint(y);
            uint tileRowBase = (((uy >> 3u) * tilesX) << 6u) | ((uy & 7u) << 3u);
            uint linRowBase = uy * width;
            for (int x = lower.x; x <= upper.x; ++x) {
                if ((edges.x | edges.y | edges.z) >= 0) {
                    float depth = saturate(z0 + float(edges.y - bias.y) * d1 + float(edges.z - bias.z) * d2);
                    uint ux = uint(x);
                    uint addr = useTiled ? ((tileRowBase + ((ux >> 3u) << 6u)) | (ux & 7u)) : (linRowBase + ux);
                    InterlockedMax(pixels[addr], (uint64_t(asuint(depth)) << 32u) | uint64_t(visibilityId));
                }
                edges += stepX;
            }
            rowEdges += stepY;
        }
    }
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
