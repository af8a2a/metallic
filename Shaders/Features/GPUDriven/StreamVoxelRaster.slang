#language slang 2026
module StreamVoxelRaster;

import ShaderCore;
import GPUDriven;
using Metallic;
using Metallic.GPUDriven;

[[vk::push_constant]] ConstantBuffer<StreamVoxelRasterPush> gPush;

// indirectArgsBuffer layout: [0..127] header (512 B) + [128..128+binMultiCapacity-1] sorted multi-item indices.
// 32 sort buckets = 16 logarithmic front-to-back depth bands x {0: opaque-first, 1: porous/softEdge}.
static const uint kVoxelDepthBandCount              = 16u;
static const uint kVoxelSortBucketCount             = 32u;
static const uint kVoxelIndirectDynCullOffset       = 0u;  // [0..2]   Pass 1 dynamic CullCompact
static const uint kVoxelIndirect1x1PerspOffset      = 4u;  // [4..6]   Pass 2a 1x1 Perspective
static const uint kVoxelIndirectMultiPerspOffset    = 8u;  // [8..10]  Pass 2b Multi Perspective (32-bucket sorted)
static const uint kVoxelIndirect1x1OrthoOffset      = 12u; // [12..14] Pass 2a 1x1 Ortho
static const uint kVoxelIndirectMultiOrthoOffset    = 16u; // [16..18] Pass 2b Multi Ortho (32-bucket sorted)
static const uint kVoxelIndirectScatterOffset       = 20u; // [20..22] Pass 1.5 Depth+Opaque Scatter
static const uint kVoxelCounterVisInstWord          = 24u;
static const uint kVoxelCounterBin1x1Word           = 25u;
static const uint kVoxelCounterBinMultiWord         = 26u;
static const uint kVoxelFrameIgnOffsetWord          = 27u;
static const uint kVoxelFrameIsOrthoWord            = 28u;
static const uint kVoxelBucketCountBase             = 32u;  // [32..63]  32 sort bucket counts -> in-place prefix-sum cursors
static const uint kVoxelBucketSnapshotBase          = 64u;  // [64..95]  32 sort bucket counts snapshot (profile telemetry)
static const uint kVoxelSortedMultiOffset           = 128u; // [128..]   sorted indices into binMultiBuffer
static const uint kVoxelBinFlagSoftEdge             = 0x80000000u;
static const uint kVoxelBinFlagCoverage             = 0x40000000u;

// Pack 5-bit sortBucket (0..31) into unused high bits of packedMinPixel (x:14b [0..13], y:13b [16..28],
// matching gQueueLaneAndPx viewport invariants) so Pass 1.5 scatter reads only 4 B per item.
uint packVoxelMinPixelAndBucket(int2 minPx, uint sortBucket)
{
    uint px = uint(minPx.x) & 0x3fffu;
    uint py = uint(minPx.y) & 0x1fffu;
    return px | ((sortBucket & 3u) << 14u) | (py << 16u) | (((sortBucket >> 2u) & 7u) << 29u);
}

uint unpackVoxelSortBucket(uint packed)
{
    return ((packed >> 14u) & 3u) | ((packed >> 27u) & 28u);
}

int2 unpackVoxelMinPixel(uint packed)
{
    return int2(int(packed & 0x3fffu), int((packed >> 16u) & 0x1fffu));
}

// Pass 1 (CullCompact, 256 threads/instance) shared state (eliminates 256x redundant instance setup).
groupshared uint   gVisInstSlot;
groupshared uint   gEffectiveClusterMat;
groupshared uint   gInstanceUseSoftEdge;
groupshared uint   gInstanceIsOrtho;
groupshared uint   gInstanceDepthBand;
groupshared uint   gBrickPorousBaseWord;
groupshared float  gInstanceRevZScale;
groupshared float  gInstanceRevZBias;
groupshared float  gInstanceZNear;
groupshared float4 gPxClipOrigin;
groupshared float4 gPxClipAxisX;
groupshared float4 gPxClipAxisY;
groupshared float4 gPxClipAxisZ;
groupshared uint   gHzbMipOffset[16];
groupshared uint   gHzbMipW[16];
groupshared uint   gHzbMipH[16];

// Pass 2b (2x Wave-32 Brick-to-Pixel Work Redistribution, 64 threads/CTA = 2 independent waves/CTA).
// Breaking NVIDIA's 24-CTA/SM cap doubles SM occupancy (24 -> 48 warps/SM) while each 32-lane wave
// keeps gWaveInst (64 B -> frees 16 VGPRs!) and gBrickData (384 B -> frees 3 VGPRs!) plus its own
// 128-slot ring buffer in LDS (1920 B/CTA total, subgroup-only sync = zero cross-warp stall).
groupshared StreamVoxelVisibleInstance gWaveInst[2];
groupshared uint3 gBrickData[2][32];
groupshared uint  gQueueLaneAndPx[2][128];

uint voxelSubgroupId()
{
    return spirv_asm {
        OpCapability GroupNonUniform;
        result:$$uint = OpLoad builtin(SubgroupId:uint);
    };
}

void voxelSubgroupWorkgroupBarrier()
{
    // Scope::Subgroup (3), MemorySemantics::AcquireRelease | WorkgroupMemory (0x108).
    // Synchronizes only the 32 lanes inside this wave (compiles to WARPSYNC on NVIDIA) so
    // Wave 0 and Wave 1 never stall or deadlock each other on divergent pixel counts.
    spirv_asm {
        OpControlBarrier $(3u) $(3u) $(0x108u);
    };
}

// Shared 8x8 tiled pixelBuffer address from HybridClusterBins.slang (exact match with triangle SW raster & resolve).
uint voxelPixelAddress(uint2 pixel, uint width, uint height)
{
    return hybridPixelBufferAddress(pixel, width, height);
}

// ============================================================================
// UE6-Style 2-Pass Nanite Voxel Rasterizer (Flat Brick Queue + Wave32 Redist)
// ============================================================================
// Phase 3B best-of-all-phases architecture:
// - Pass 1 (streamVoxelCullCompactMain, [numthreads(128,1,1)]):
//     Zero pixelBuffer reads/writes (pure cull+compact -> zero L2 contention / zero spikes!).
//     Direct ViewCameraBasis clip/ray setup on Lane 0 + O(1) HZB mip table + rolled w<=0 fallback.
//     UE6 CONSTANT_DIR_RECT (2-rcp) + relative reverse-Z HZB cull + mip-0 2x2 fast path.
//     Wave-coalesced visibleBricks[] allocation + compact 16 B Bin 0 (1x1) and Bin 1 (multi-px).
// - Pass 2a (streamVoxelRaster1x1Persp/OrthoMain, [numthreads(64,1,1)]):
//     Dedicated 1-pixel flat kernel with pre-DDA Early-Z + single-voxel 1x1x1 AABB fast path.
// - Pass 2b (streamVoxelRasterMultiPersp/OrthoMain, [numthreads(32,1,1)]):
//     Single-call-site drain loop (1 copy of DDA -> 24.9 KB SPIR-V, max Blackwell SM occupancy!).
//     Wave-uniform instance fast path (loads 64 B StreamVoxelVisibleInstance ONCE per wave on ~92% waves).
//     Register-driven WaveActiveBitOr redistribution (zero gWorkEnd, zero per-batch barriers) + fire-and-forget RED.E.MAX.U64.

bool invertBasis3x3(float3 c0, float3 c1, float3 c2, out float3 r0, out float3 r1, out float3 r2)
{
    float3 x0 = cross(c1, c2);
    float det = dot(c0, x0);
    if (!isfinite(det) || abs(det) < 1e-10) {
        r0 = float3(1.0, 0.0, 0.0);
        r1 = float3(0.0, 1.0, 0.0);
        r2 = float3(0.0, 0.0, 1.0);
        return false;
    }
    float invDet = 1.0 / det;
    float3 x1 = cross(c2, c0);
    float3 x2 = cross(c0, c1);
    r0 = x0 * invDet;
    r1 = x1 * invDet;
    r2 = x2 * invDet;
    return true;
}

float4 foldViewportToPixelClip(float4 clip, float2 halfVp)
{
    return float4(clip.xy * halfVp + clip.w * halfVp, clip.z, clip.w);
}

// Exact conservative integer-pixel HZB occlusion test matching HZBSPD's ceil-divided mip pyramid.
// Eliminates +-0.5 px float padding and ceil(log2) over-coarsening -> 2-4x tighter HZB footprint per brick.
bool voxelPixelRectHzbOccluded(
    uint2 minPx,
    uint2 maxPx,
    float maxReverseZ,
    uint hzbBufferHandle,
    uint hzbMipCount)
{
    if (hzbBufferHandle == 0xffffffffu || hzbMipCount == 0u) {
        return false;
    }
    uint clampedMips = min(hzbMipCount, 16u);
    uint maxExtent = max(maxPx.x - minPx.x, maxPx.y - minPx.y);
    uint mipLevel = min(clampedMips - 1u, maxExtent > 0u ? firstbithigh(maxExtent) : 0u);
    uint mipWidth = gHzbMipW[mipLevel];
    uint mipHeight = gHzbMipH[mipLevel];
    uint2 minTexel = min(minPx >> mipLevel, uint2(mipWidth - 1u, mipHeight - 1u));
    uint2 maxTexel = min(maxPx >> mipLevel, uint2(mipWidth - 1u, mipHeight - 1u));
    if (any(maxTexel - minTexel > 1u) && (mipLevel + 1u) < clampedMips) {
        ++mipLevel;
        mipWidth = gHzbMipW[mipLevel];
        mipHeight = gHzbMipH[mipLevel];
        minTexel = min(minPx >> mipLevel, uint2(mipWidth - 1u, mipHeight - 1u));
        maxTexel = min(maxPx >> mipLevel, uint2(mipWidth - 1u, mipHeight - 1u));
    }
    if (any(maxTexel - minTexel > 1u)) {
        return false;
    }
    uint mipOffset = gHzbMipOffset[mipLevel];
    let hzb = resolveUniform(ResourceHandle<StructuredBuffer<float>>(hzbBufferHandle));
    float d00 = hzb[mipOffset + minTexel.y * mipWidth + minTexel.x];
    float d10 = hzb[mipOffset + minTexel.y * mipWidth + maxTexel.x];
    float d01 = hzb[mipOffset + maxTexel.y * mipWidth + minTexel.x];
    float d11 = hzb[mipOffset + maxTexel.y * mipWidth + maxTexel.x];
    return conservativeDepthOccluded(maxReverseZ, float4(d00, d10, d01, d11));
}

bool voxelRectHzbOccludedFast(
    float2 rectMin,
    float2 rectMax,
    float maxReverseZ,
    uint hzbBufferHandle,
    uint hzbMipCount)
{
    uint2 maxVp = uint2(max(gPush.width, 1u) - 1u, max(gPush.height, 1u) - 1u);
    uint2 minPx = min(uint2(max(floor(rectMin), float2(0.0, 0.0))), maxVp);
    uint2 maxPx = min(uint2(max(ceil(rectMax), float2(0.0, 0.0))), maxVp);
    return voxelPixelRectHzbOccluded(minPx, maxPx, maxReverseZ, hzbBufferHandle, hzbMipCount);
}

bool voxelInstanceFrustumCulled(float3 worldCenter, float worldRadius, ViewConstants view, out float3 outViewCenter)
{
    ViewCameraConstants cam = view.current;
    ViewCameraBasis basis = view.currentBasis;
    float3 d = worldCenter - cam.eye.xyz;
    float vz = dot(d, basis.forward.xyz);
    float zNear = max(cam.clipOrtho.x, 1e-4);
    float zFar = max(cam.clipOrtho.y, zNear + 1e-4);
    outViewCenter = float3(0.0, 0.0, vz);
    if (vz + worldRadius < zNear || vz - worldRadius > zFar) {
        return true;
    }

    bool isOrtho = basis.upHalfFov.w > 0.5;
    float3 rightUnit = safeNormalize(basis.rightHalfFov.xyz, float3(1.0, 0.0, 0.0));
    float3 upUnit = safeNormalize(basis.upHalfFov.xyz, float3(0.0, 1.0, 0.0));
    float3 viewCenter = float3(dot(d, rightUnit), dot(d, upUnit), vz);
    outViewCenter = viewCenter;

    if (!isOrtho) {
        float tanHalfX = max(length(basis.rightHalfFov.xyz), 1e-4);
        float tanHalfY = max(length(basis.upHalfFov.xyz), 1e-4);
        float invCosX = rsqrt(1.0 + tanHalfX * tanHalfX);
        float invCosY = rsqrt(1.0 + tanHalfY * tanHalfY);
        if (abs(viewCenter.x) * invCosX - vz * (tanHalfX * invCosX) > worldRadius) { return true; }
        if (abs(viewCenter.y) * invCosY - vz * (tanHalfY * invCosY) > worldRadius) { return true; }
    }
    return false;
}

bool voxelInstanceHzbOccluded(float3 viewCenter, float worldRadius, ViewConstants view)
{
    if (gPush.hzbBuffer == 0xffffffffu || gPush.hzbMipCount == 0u) {
        return false;
    }
    ViewCameraConstants cam = view.current;
    ViewCameraBasis basis = view.currentBasis;
    bool isOrtho = basis.upHalfFov.w > 0.5;
    float zNear = max(cam.clipOrtho.x, 1e-4);
    float zFar = max(cam.clipOrtho.y, zNear + 1e-4);
    float4 rect;
    float aspect = max(cam.viewport.x, 1e-3);
    float fovY = clamp(cam.viewport.w, 0.017453292, 3.12413936);
    float orthoH = isOrtho ? max(cam.clipOrtho.z, 2e-4) : 0.0;
    if (!conservativeSphereScreenRect(
            viewCenter, worldRadius, float2(float(gPush.width), float(gPush.height)),
            aspect, fovY, orthoH, zNear, rect)) {
        return false;
    }
    // conservativeSphereScreenRect already includes a +-1 px guard and viewport clamp (no double padding!).
    float nearestZ = max(viewCenter.z - worldRadius - max(0.002, worldRadius * 0.01), zNear);
    float maxRevZ = conservativeProjectDepth(nearestZ, zNear, zFar, isOrtho);
    return voxelRectHzbOccludedFast(rect.xy, rect.zw, maxRevZ, gPush.hzbBuffer, gPush.hzbMipCount);
}

void writeIndirectDispatch2D(RWStructuredBuffer<uint> indirectArgs, uint offset, uint groups)
{
    uint gx = min(groups, 65535u);
    uint gy = groups > 0u ? ((groups + gx - 1u) / gx) : 1u;
    indirectArgs[offset + 0u] = gx;
    indirectArgs[offset + 1u] = gy;
    indirectArgs[offset + 2u] = 1u;
}

// ============================================================================
// Phase 0 / 3 / 4: Reset counters, 32-bucket Prefix Sum & Indirect Dispatch Args
// ============================================================================
[shader("compute")]
[numthreads(32, 1, 1)]
void streamVoxelResetFinalizeMain(uint lane : SV_GroupIndex)
{
    let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelRasterStats>>(gPush.statsBuffer));
    let indirectArgs = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.indirectArgsBuffer));

    if (gPush.phase == 3u) {
        indirectArgs[kVoxelBucketCountBase + lane] = 0u;
        indirectArgs[kVoxelBucketSnapshotBase + lane] = 0u;
        if (lane == 0u) {
            StreamVoxelRasterStats zeroed = {};
            stats[0] = zeroed;
            if (gPush.proxyStatsBuffer != 0xffffffffu) {
                let proxyStats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelRasterStats>>(gPush.proxyStatsBuffer));
                proxyStats[0] = zeroed;
            }
            writeIndirectDispatch2D(indirectArgs, kVoxelIndirectDynCullOffset, 0u);
            writeIndirectDispatch2D(indirectArgs, kVoxelIndirect1x1PerspOffset, 0u);
            writeIndirectDispatch2D(indirectArgs, kVoxelIndirectMultiPerspOffset, 0u);
            writeIndirectDispatch2D(indirectArgs, kVoxelIndirect1x1OrthoOffset, 0u);
            writeIndirectDispatch2D(indirectArgs, kVoxelIndirectMultiOrthoOffset, 0u);
            writeIndirectDispatch2D(indirectArgs, kVoxelIndirectScatterOffset, 0u);
            indirectArgs[kVoxelCounterVisInstWord] = 0u;
            indirectArgs[kVoxelCounterBin1x1Word] = 0u;
            indirectArgs[kVoxelCounterBinMultiWord] = 0u;
            indirectArgs[kVoxelFrameIgnOffsetWord] = 0u;
            indirectArgs[kVoxelFrameIsOrthoWord] = 0u;
        }
        return;
    }

    if (gPush.phase == 0u) {
        indirectArgs[kVoxelBucketCountBase + lane] = 0u;
        indirectArgs[kVoxelBucketSnapshotBase + lane] = 0u;
        if (lane == 0u) {
            uint proxies = (gPush.proxyStatsBuffer != 0xffffffffu)
                ? resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelRasterStats>>(gPush.proxyStatsBuffer))[0].assemblyVoxelProxies
                : stats[0].assemblyVoxelProxies;
            StreamVoxelRasterStats cleared = {};
            cleared.assemblyVoxelProxies = proxies;
            stats[0] = cleared;
            writeIndirectDispatch2D(indirectArgs, kVoxelIndirectDynCullOffset, min(proxies, gPush.dynamicInstanceCapacity));
            writeIndirectDispatch2D(indirectArgs, kVoxelIndirect1x1PerspOffset, 0u);
            writeIndirectDispatch2D(indirectArgs, kVoxelIndirectMultiPerspOffset, 0u);
            writeIndirectDispatch2D(indirectArgs, kVoxelIndirect1x1OrthoOffset, 0u);
            writeIndirectDispatch2D(indirectArgs, kVoxelIndirectMultiOrthoOffset, 0u);
            writeIndirectDispatch2D(indirectArgs, kVoxelIndirectScatterOffset, 0u);
            indirectArgs[kVoxelCounterVisInstWord] = 0u;
            indirectArgs[kVoxelCounterBin1x1Word] = 0u;
            indirectArgs[kVoxelCounterBinMultiWord] = 0u;
            indirectArgs[kVoxelFrameIgnOffsetWord] = 0u;
            indirectArgs[kVoxelFrameIsOrthoWord] = 0u;
        }
        return;
    }

    if (gPush.phase == 4u && lane == 0u) {
        let views = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(gPush.viewConstantsBuffer));
        ViewConstants view = views[0];
        bool isOrtho = view.currentBasis.upHalfFov.w > 0.5;
        uint count1x1 = min(indirectArgs[kVoxelCounterBin1x1Word], gPush.bin1x1Capacity);
        uint countMultiRaw = min(indirectArgs[kVoxelCounterBinMultiWord], gPush.binMultiCapacity);

        // Exclusive prefix sum across 32 depth+opaque buckets (16 log-Z bands x {opaque, porous}).
        // Snapshot counts into [64..95] for telemetry and turn [32..63] into scatter write cursors.
        uint running = 0u;
        for (uint b = 0u; b < kVoxelSortBucketCount; ++b) {
            uint c = indirectArgs[kVoxelBucketCountBase + b];
            indirectArgs[kVoxelBucketSnapshotBase + b] = c;
            indirectArgs[kVoxelBucketCountBase + b] = running;
            running += c;
        }
        uint countMulti = min(countMultiRaw, running);
        indirectArgs[kVoxelCounterBinMultiWord] = countMulti;

        uint groups1x1 = (count1x1 + 63u) / 64u;
        uint groupsMulti = (countMulti + 63u) / 64u;

        writeIndirectDispatch2D(indirectArgs, kVoxelIndirectScatterOffset, groupsMulti);
        writeIndirectDispatch2D(indirectArgs, kVoxelIndirect1x1PerspOffset, isOrtho ? 0u : groups1x1);
        writeIndirectDispatch2D(indirectArgs, kVoxelIndirectMultiPerspOffset, isOrtho ? 0u : groupsMulti);
        writeIndirectDispatch2D(indirectArgs, kVoxelIndirect1x1OrthoOffset, isOrtho ? groups1x1 : 0u);
        writeIndirectDispatch2D(indirectArgs, kVoxelIndirectMultiOrthoOffset, isOrtho ? groupsMulti : 0u);
        // Keep deterministic static ordered IGN across frames so distant foliage voxels
        // never stochastically vanish/reappear frame-to-frame (Halton subpixel jitter + TAA
        // anti-aliases silhouettes cleanly without 1-spp geometry boiling).
        indirectArgs[kVoxelFrameIgnOffsetWord] = asuint(0.0);
        indirectArgs[kVoxelFrameIsOrthoWord] = isOrtho ? 1u : 0u;
    }
}

// ============================================================================
// Pass 1.5: 32-Bucket Log-Z + Opaque-First Counting Scatter (4 B read / 4 B write)
// Preserves intra-wave instance contiguity via wave-coalesced per-bucket atomics.
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void streamVoxelDepthScatterMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex)
{
    let indirectArgs = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.indirectArgsBuffer));
    uint countMulti = min(indirectArgs[kVoxelCounterBinMultiWord], gPush.binMultiCapacity);
    uint idx = (groupID.x + groupID.y * 65535u) * 64u + lane;

    bool done = (idx >= countMulti);
    uint bucket = 0u;
    if (!done) {
        let binMulti = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBinMultiItem>>(gPush.binMultiBuffer));
        bucket = unpackVoxelSortBucket(binMulti[idx].packedMinPixel);
    }

    while (WaveActiveAnyTrue(!done)) {
        if (!done) {
            uint uBucket = WaveReadLaneFirst(bucket);
            if (bucket == uBucket) {
                uint wCount = WaveActiveCountBits(true);
                uint wBase = 0u;
                if (WaveIsFirstLane()) {
                    InterlockedAdd(indirectArgs[kVoxelBucketCountBase + uBucket], wCount, wBase);
                }
                uint dst = WaveReadLaneFirst(wBase) + WavePrefixCountBits(true);
                if (dst < countMulti) {
                    indirectArgs[kVoxelSortedMultiOffset + dst] = idx;
                }
                done = true;
            }
        }
    }
}

// ============================================================================
// Pass 1: Pure Cull + UE6 CONSTANT_DIR_RECT + Wave-Coalesced Flat Binning
// ============================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void streamVoxelCullCompactMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex)
{
    let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelRasterStats>>(gPush.statsBuffer));
    uint instIdx = groupID.x + groupID.y * 65535u;
    bool isDynamicProxy = (gPush.phase == 2u);

    StreamVoxelInstance inst;
    if (!isDynamicProxy) {
        if (gPush.phase != 1u || instIdx >= gPush.staticInstanceCount || gPush.instancesBuffer == 0xffffffffu) {
            return;
        }
        let instances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.instancesBuffer));
        inst = instances[instIdx];
    } else {
        uint rawProxies = (gPush.proxyStatsBuffer != 0xffffffffu)
            ? resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelRasterStats>>(gPush.proxyStatsBuffer))[0].assemblyVoxelProxies
            : stats[0].assemblyVoxelProxies;
        uint dynamicCount = min(rawProxies, gPush.dynamicInstanceCapacity);
        if (instIdx >= dynamicCount || gPush.dynamicInstancesBuffer == 0xffffffffu) {
            return;
        }
        let dynamicInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.dynamicInstancesBuffer));
        inst = dynamicInstances[instIdx];
    }

    if ((inst.flags & kStreamVoxelInstFlagVisible) == 0u || inst.clusterIndex >= gPush.clusterCount) {
        return;
    }

    let clusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.clustersBuffer));
    StreamVoxelCluster cluster = clusters[inst.clusterIndex];
    if (cluster.brickCount == 0u || cluster.voxelSize <= 0.0) {
        return;
    }

    let indirectArgs = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.indirectArgsBuffer));
    let views = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(gPush.viewConstantsBuffer));
    let visibleInstances = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelVisibleInstance>>(gPush.visibleInstancesBuffer));

    // Lane 0 frustum-culls first, lazily builds O(1) HZB mip table only for frustum survivors,
    // HZB-culls instance, and computes shared ray/projection basis ONCE per workgroup.
    if (lane == 0u) {
        gVisInstSlot = 0xffffffffu;

        ViewConstants view = views[0];
        float3 w0 = float3(inst.currWorld0[0], inst.currWorld0[1], inst.currWorld0[2]);
        float3 w1 = float3(inst.currWorld1[0], inst.currWorld1[1], inst.currWorld1[2]);
        float3 w2 = float3(inst.currWorld2[0], inst.currWorld2[1], inst.currWorld2[2]);
        float3 w3 = float3(inst.currWorld3[0], inst.currWorld3[1], inst.currWorld3[2]);

        float3 localC = float3(cluster.boundsCenterX, cluster.boundsCenterY, cluster.boundsCenterZ);
        float3 worldC = w0 * localC.x + w1 * localC.y + w2 * localC.z + w3;
        float instScale = max(length(w0), max(length(w1), length(w2)));
        float worldR = max(cluster.boundsRadius, cluster.voxelSize) * instScale;

        float3 viewCenter;
        bool survived = !voxelInstanceFrustumCulled(worldC, worldR, view, viewCenter);
        if (survived && gPush.hzbBuffer != 0xffffffffu && gPush.hzbMipCount > 0u) {
            uint hzbMips = min(gPush.hzbMipCount, 16u);
            uint mipOffset = 0u;
            uint mw = max(gPush.width, 1u);
            uint mh = max(gPush.height, 1u);
            for (uint m = 0u; m < hzbMips; ++m) {
                gHzbMipOffset[m] = mipOffset;
                gHzbMipW[m] = mw;
                gHzbMipH[m] = mh;
                mipOffset += mw * mh;
                mw = max(1u, (mw + 1u) / 2u);
                mh = max(1u, (mh + 1u) / 2u);
            }
            survived = !voxelInstanceHzbOccluded(viewCenter, worldR, view);
        }

        float3 invR0, invR1, invR2;
        if (survived && invertBasis3x3(w0, w1, w2, invR0, invR1, invR2)) {
            uint visSlot = 0u;
            InterlockedAdd(indirectArgs[kVoxelCounterVisInstWord], 1u, visSlot);
            if (visSlot < gPush.visibleInstanceCapacity) {
                InterlockedAdd(stats[0].visibleInstances, 1u);

                float voxelSize = cluster.voxelSize;
                float rcpVoxelSize = 1.0 / voxelSize;
                float2 halfVp = 0.5 * float2(float(gPush.width), float(gPush.height));

                ViewCameraBasis basis = view.currentBasis;
                bool isOrtho = basis.upHalfFov.w > 0.5;
                float zNear = max(view.current.clipOrtho.x, 1e-4);
                float zFar = max(view.current.clipOrtho.y, zNear + 1e-4);
                float2 jitter = view.frame.z != 0u ? view.jitter.xy : float2(0.0, 0.0);
                float jx = view.frame.z != 0u ? (2.0 * view.jitter.x * basis.forward.w) : 0.0;
                float jy = view.frame.z != 0u ? (-2.0 * view.jitter.y * basis.rightHalfFov.w) : 0.0;

                float revZScale = !isOrtho ? ((zNear * zFar) / (zFar - zNear)) : (-1.0 / (zFar - zNear));
                float revZBias = !isOrtho ? (-zNear / (zFar - zNear)) : (zFar / (zFar - zNear));

                // Direct linear pixel-clip basis from ViewCameraBasis (bit-exact with streamProjectWorldToClip).
                float3 relOrigin = w3 - view.current.eye.xyz;
                float origVz = dot(relOrigin, basis.forward.xyz);
                float origW = isOrtho ? 1.0 : origVz;
                float4 c0 = float4(
                    dot(relOrigin, basis.rightHalfFov.xyz) * basis.projection.x - jx * origW,
                    -(dot(relOrigin, basis.upHalfFov.xyz) * basis.projection.y - jy * origW),
                    isOrtho ? (revZScale * origVz + revZBias) : (revZBias * origVz + revZScale),
                    origW);

                float3 ax0 = w0 * voxelSize;
                float3 ax1 = w1 * voxelSize;
                float3 ax2 = w2 * voxelSize;
                float vzX = dot(ax0, basis.forward.xyz);
                float vzY = dot(ax1, basis.forward.xyz);
                float vzZ = dot(ax2, basis.forward.xyz);
                float wX = isOrtho ? 0.0 : vzX;
                float wY = isOrtho ? 0.0 : vzY;
                float wZ = isOrtho ? 0.0 : vzZ;

                float4 cX = float4(
                    dot(ax0, basis.rightHalfFov.xyz) * basis.projection.x - jx * wX,
                    -(dot(ax0, basis.upHalfFov.xyz) * basis.projection.y - jy * wX),
                    isOrtho ? (revZScale * vzX) : (revZBias * vzX),
                    wX);
                float4 cY = float4(
                    dot(ax1, basis.rightHalfFov.xyz) * basis.projection.x - jx * wY,
                    -(dot(ax1, basis.upHalfFov.xyz) * basis.projection.y - jy * wY),
                    isOrtho ? (revZScale * vzY) : (revZBias * vzY),
                    wY);
                float4 cZ = float4(
                    dot(ax2, basis.rightHalfFov.xyz) * basis.projection.x - jx * wZ,
                    -(dot(ax2, basis.upHalfFov.xyz) * basis.projection.y - jy * wZ),
                    isOrtho ? (revZScale * vzZ) : (revZBias * vzZ),
                    wZ);

                gPxClipOrigin = foldViewportToPixelClip(c0, halfVp);
                gPxClipAxisX = foldViewportToPixelClip(cX, halfVp);
                gPxClipAxisY = foldViewportToPixelClip(cY, halfVp);
                gPxClipAxisZ = foldViewportToPixelClip(cZ, halfVp);

                float3 relEye = -relOrigin;
                float3 eyeLocal = float3(dot(invR0, relEye), dot(invR1, relEye), dot(invR2, relEye)) * rcpVoxelSize;
                float3 fwdLocal = float3(dot(invR0, basis.forward.xyz), dot(invR1, basis.forward.xyz), dot(invR2, basis.forward.xyz)) * rcpVoxelSize;
                float3 rightHalfLocal = float3(dot(invR0, basis.rightHalfFov.xyz), dot(invR1, basis.rightHalfFov.xyz), dot(invR2, basis.rightHalfFov.xyz)) * rcpVoxelSize;
                float3 upHalfLocal = float3(dot(invR0, basis.upHalfFov.xyz), dot(invR1, basis.upHalfFov.xyz), dot(invR2, basis.upHalfFov.xyz)) * rcpVoxelSize;
                float3 dRayDx = rightHalfLocal * (basis.forward.w * 2.0);
                float3 dRayDy = upHalfLocal * (-basis.rightHalfFov.w * 2.0);
                float hoistedBias = 0.015 * rsqrt(max(dot(fwdLocal, fwdLocal), 1e-8));

                StreamVoxelVisibleInstance vi;
                if (!isOrtho) {
                    float3 rdOrigin = (fwdLocal - rightHalfLocal + upHalfLocal) +
                        (0.5 + jitter.x) * dRayDx + (0.5 + jitter.y) * dRayDy;
                    vi.baseVec0 = float[4](eyeLocal.x, eyeLocal.y, eyeLocal.z, hoistedBias);
                    vi.baseVec1 = float[4](rdOrigin.x, rdOrigin.y, rdOrigin.z, revZScale);
                    vi.dRayDx   = float[4](dRayDx.x, dRayDx.y, dRayDx.z, revZBias);
                    vi.dRayDy   = float[4](dRayDy.x, dRayDy.y, dRayDy.z, zNear);
                } else {
                    float3 roOrigin = (eyeLocal - rightHalfLocal + upHalfLocal) +
                        (0.5 + jitter.x) * dRayDx + (0.5 + jitter.y) * dRayDy;
                    vi.baseVec0 = float[4](fwdLocal.x, fwdLocal.y, fwdLocal.z, hoistedBias);
                    vi.baseVec1 = float[4](roOrigin.x, roOrigin.y, roOrigin.z, revZScale);
                    vi.dRayDx   = float[4](dRayDx.x, dRayDx.y, dRayDx.z, revZBias);
                    vi.dRayDy   = float[4](dRayDy.x, dRayDy.y, dRayDy.z, zNear);
                }
                visibleInstances[visSlot] = vi;

                gInstanceRevZScale = revZScale;
                gInstanceRevZBias = revZBias;
                gEffectiveClusterMat = inst.materialOverrideIndex != kStreamVoxelInvalidIndex
                    ? inst.materialOverrideIndex
                    : cluster.materialIndex;
                // Enable Beer-Lambert coverage + soft-edge silhouette rounding for dynamic assembly proxies
                // in both TAA/DLSS and native non-TAA rendering (static ordered IGN when view.frame.z == 0u).
                gInstanceUseSoftEdge = isDynamicProxy ? 1u : 0u;
                gInstanceIsOrtho = isOrtho ? 1u : 0u;
                gInstanceZNear = zNear;
                // 16 logarithmic depth bands (UE6 NaniteClusterCulling DepthToBucket style), each split into
                // opaque-first (2*d+0) and porous/softEdge (2*d+1) for fine front-to-back Early-Z & zero-divergence opaque waves.
                float frontZ = max(viewCenter.z - worldR, zNear);
                uint depthBand = 0u;
                if (isOrtho) {
                    float t = saturate((frontZ - zNear) / max(zFar - zNear, 1e-4));
                    depthBand = min(uint(t * float(kVoxelDepthBandCount)), kVoxelDepthBandCount - 1u);
                } else {
                    float minLogZ = max(zNear, 2.0);
                    float maxLogZ = max(zFar, minLogZ * 2.0);
                    float clampedZ = clamp(frontZ, minLogZ, maxLogZ);
                    float logSpan = max(log2(maxLogZ) - log2(minLogZ), 1e-4);
                    float t = saturate((log2(clampedZ) - log2(minLogZ)) / logSpan);
                    depthBand = min(uint(t * float(kVoxelDepthBandCount)), kVoxelDepthBandCount - 1u);
                }
                gInstanceDepthBand = depthBand;

                gBrickPorousBaseWord = 0xffffffffu;
                if (isDynamicProxy && gPush.coverageBuffer != 0xffffffffu &&
                    gPush.attributeCount > 0u && gPush.brickCount > 0u) {
                    let covBuf = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.coverageBuffer));
                    uint covWords, covStride;
                    covBuf.GetDimensions(covWords, covStride);
                    uint porousBase = (gPush.attributeCount + 3u) >> 2u;
                    uint porousWords = (gPush.brickCount + 31u) >> 5u;
                    if (covWords >= porousBase + porousWords) {
                        gBrickPorousBaseWord = porousBase;
                    }
                }
                gVisInstSlot = visSlot;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint visInstSlot = gVisInstSlot;
    if (visInstSlot == 0xffffffffu) {
        return;
    }

    let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(gPush.bricksBuffer));
    let attributes = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelAttribute>>(gPush.attributesBuffer));
    let visibleBricks = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelVisibleBrick>>(gPush.visibleBricksBuffer));
    let bin1x1 = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelBin1x1Item>>(gPush.bin1x1Buffer));
    let binMulti = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelBinMultiItem>>(gPush.binMultiBuffer));

    bool hasHzb = gPush.hzbBuffer != 0xffffffffu && gPush.hzbMipCount > 0u;
    bool isOrtho = gInstanceIsOrtho != 0u;
    bool useSoftEdge = gInstanceUseSoftEdge != 0u;
    uint effectiveClusterMat = gEffectiveClusterMat;
    uint instanceDepthBand = gInstanceDepthBand;
    uint brickPorousBase = gBrickPorousBaseWord;
    float revZScale = gInstanceRevZScale;
    float revZBias = gInstanceRevZBias;
    float zNear = gInstanceZNear;
    float4 pxOrigin = gPxClipOrigin;
    float4 pxAxisX = gPxClipAxisX;
    float4 pxAxisY = gPxClipAxisY;
    float4 pxAxisZ = gPxClipAxisZ;
    float2 viewport = float2(float(gPush.width), float(gPush.height));
    int2 maxViewportPx = int2(int(gPush.width) - 1, int(gPush.height) - 1);

    // 256 threads/instance cuts 1,800-5,600 brick close-canopy cluster serial loops by 4x (eliminates Pass 1 stragglers).
    bool clusterHasBrickMatBit = (cluster.flags & kStreamVoxelClusterFlagBrickMatOverride) != 0u;
    for (uint brickBase = 0u; brickBase < cluster.brickCount; brickBase += 256u) {
        uint localBrick = brickBase + lane;
        uint brickIdx = cluster.brickOffset + localBrick;
        bool brickSurvives = false;
        bool brickHasMatOverride = true;
        int2 minPx = int2(0, 0);
        int2 maxPx = int2(-1, -1);
        uint maxCornerKey = 0u;
        uint brickVertOffset = 0u;

        if (localBrick < cluster.brickCount && brickIdx < gPush.brickCount) {
            StreamVoxelBrick rawBrick = bricks[brickIdx];
            if ((rawBrick.reverseBrickBitsLo | rawBrick.reverseBrickBitsHi) != 0u) {
                DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(rawBrick);
                brickVertOffset = brick.vertOffset;
                brickHasMatOverride = !clusterHasBrickMatBit ||
                    ((rawBrick.packedStartPos1 & kStreamVoxelBrickFlagMatOverride) != 0u);

                uint3 occMin, occMax;
                streamVoxelOccupiedBounds(brick.reverseBrickBits, occMin, occMax);
                float3 sp = float3(brick.startPos + int3(occMin));
                float3 bm = float3(occMax - occMin);
                float3 halfExt = bm * 0.5;
                float3 center = sp + halfExt;

                float2 minScreen = float2(1e9, 1e9);
                float2 maxScreen = float2(-1e9, -1e9);
                float maxCornerDepth = 0.0;
                bool anyInFront = false;
                bool anyBehind = false;

                float4 centerClip = pxOrigin + pxAxisX * center.x + pxAxisY * center.y + pxAxisZ * center.z;
                if (isOrtho) {
                    anyInFront = true;
                    float3 delta = abs(halfExt.x * pxAxisX.xyz) +
                                   abs(halfExt.y * pxAxisY.xyz) +
                                   abs(halfExt.z * pxAxisZ.xyz);
                    minScreen = centerClip.xy - delta.xy;
                    maxScreen = centerClip.xy + delta.xy;
                    maxCornerDepth = saturate(centerClip.z + delta.z);
                } else {
                    float extentW = abs(halfExt.x * pxAxisX.w) +
                                    abs(halfExt.y * pxAxisY.w) +
                                    abs(halfExt.z * pxAxisZ.w);
                    float minW = centerClip.w - extentW;
                    float maxW = centerClip.w + extentW;
                    if (minW > 1e-4) {
                        // UE6 CONSTANT_DIR_RECT conservative screen bounds (2 reciprocals vs 8 divisions).
                        anyInFront = true;
                        float2 rayShear = centerClip.xy * (1.0 / centerClip.w);
                        float2 extentXY =
                            abs(halfExt.x * (pxAxisX.xy - pxAxisX.w * rayShear)) +
                            abs(halfExt.y * (pxAxisY.xy - pxAxisY.w * rayShear)) +
                            abs(halfExt.z * (pxAxisZ.xy - pxAxisZ.w * rayShear));
                        float invMinW = 1.0 / minW;
                        float2 halfScreen = extentXY * invMinW;
                        minScreen = rayShear - halfScreen;
                        maxScreen = rayShear + halfScreen;
                        float invDepthW = minW >= zNear ? invMinW : (1.0 / zNear);
                        maxCornerDepth = saturate(revZScale * invDepthW + revZBias);
                    } else if (maxW > 1e-4) {
                        // Rolled 8-corner fallback for rare bricks straddling w = 0 (compact Pass 1 SPIR-V).
                        float4 c000 = pxOrigin + pxAxisX * sp.x + pxAxisY * sp.y + pxAxisZ * sp.z;
                        float4 cDx = pxAxisX * bm.x;
                        float4 cDy = pxAxisY * bm.y;
                        float4 cDz = pxAxisZ * bm.z;
                        for (uint corner = 0u; corner < 8u; ++corner) {
                            float4 c = c000;
                            if ((corner & 1u) != 0u) { c += cDx; }
                            if ((corner & 2u) != 0u) { c += cDy; }
                            if ((corner & 4u) != 0u) { c += cDz; }
                            if (c.w > 1e-4) {
                                anyInFront = true;
                                float invW = 1.0 / c.w;
                                float2 s = c.xy * invW;
                                minScreen = min(minScreen, s);
                                maxScreen = max(maxScreen, s);
                                maxCornerDepth = max(maxCornerDepth, saturate(c.z * invW));
                            } else {
                                anyBehind = true;
                            }
                        }
                        if (anyBehind) { maxCornerDepth = 1.0; }
                    }
                }

                if (anyInFront) {
                    // Relative reverse-Z conservative depth bias (~0.2% distance).
                    float maxCornerDepthBiased = min(maxCornerDepth * 1.002 + 1e-6, 1.0);
                    maxCornerKey = asuint(maxCornerDepthBiased);

                    minPx = !anyBehind
                        ? max(int2(ceil(minScreen - 0.501)), int2(0, 0))
                        : max(int2(floor(minScreen)), int2(0, 0));
                    maxPx = !anyBehind
                        ? min(int2(floor(maxScreen - 0.499)), maxViewportPx)
                        : min(int2(ceil(maxScreen)), maxViewportPx);

                    if (minPx.x <= maxPx.x && minPx.y <= maxPx.y) {
                        bool occluded = false;
                        if (hasHzb && !anyBehind) {
                            if (minPx.x == maxPx.x && minPx.y == maxPx.y) {
                                let hzb = resolveUniform(ResourceHandle<StructuredBuffer<float>>(gPush.hzbBuffer));
                                float hzbD = hzb[uint(minPx.y) * gPush.width + uint(minPx.x)];
                                occluded = conservativeDepthOccluded(maxCornerDepthBiased, float4(hzbD, hzbD, hzbD, hzbD));
                            } else if ((maxPx.x - minPx.x) <= 1 && (maxPx.y - minPx.y) <= 1) {
                                let hzb = resolveUniform(ResourceHandle<StructuredBuffer<float>>(gPush.hzbBuffer));
                                uint y0 = uint(minPx.y) * gPush.width;
                                uint y1 = uint(maxPx.y) * gPush.width;
                                float d00 = hzb[y0 + uint(minPx.x)];
                                float d10 = hzb[y0 + uint(maxPx.x)];
                                float d01 = hzb[y1 + uint(minPx.x)];
                                float d11 = hzb[y1 + uint(maxPx.x)];
                                occluded = conservativeDepthOccluded(maxCornerDepthBiased, float4(d00, d10, d01, d11));
                            } else {
                                occluded = voxelPixelRectHzbOccluded(
                                    uint2(minPx), uint2(maxPx), maxCornerDepthBiased, gPush.hzbBuffer, gPush.hzbMipCount);
                            }
                        }
                        if (!occluded) {
                            maxPx = min(maxPx, minPx + 128);
                            brickSurvives = true;
                        }
                    }
                }
            }
        }

        // Wave-coalesced visibleBricks[] allocation (1 global atomic per warp instead of 32!).
        uint waveVisCount = WaveActiveCountBits(brickSurvives);
        uint waveVisBase = 0u;
        if (waveVisCount > 0u) {
            if (WaveIsFirstLane()) {
                InterlockedAdd(stats[0].visibleBricks, waveVisCount, waveVisBase);
            }
            waveVisBase = WaveReadLaneFirst(waveVisBase);
        }
        uint vbSlot = waveVisBase + WavePrefixCountBits(brickSurvives);
        bool vbAllocated = brickSurvives && (vbSlot < gPush.visibleBrickCapacity);
        if (brickSurvives && !vbAllocated) {
            InterlockedAdd(stats[0].overflowBricks, 1u);
        }

        if (vbAllocated) {
            uint brickMat = effectiveClusterMat;
            if (brickHasMatOverride && inst.materialOverrideIndex == kStreamVoxelInvalidIndex && gPush.attributeCount > 0u) {
                uint firstAttrIdx = cluster.attrBaseOffset + brickVertOffset;
                if (firstAttrIdx < gPush.attributeCount) {
                    uint attrMat = attributes[firstAttrIdx].materialIndex;
                    if (attrMat != kStreamVoxelInvalidIndex) {
                        brickMat = attrMat;
                    }
                }
            }
            if (brickMat == kStreamVoxelInvalidIndex) { brickMat = 0u; }
            StreamVoxelVisibleBrick vb;
            vb.voxelInstanceIndex = isDynamicProxy ? (instIdx | kStreamVoxelDynamicInstBit) : instIdx;
            vb.brickIndex = brickIdx;
            vb.clusterIndex = inst.clusterIndex;
            vb.materialIndex = brickMat;
            visibleBricks[vbSlot] = vb;
        }

        // Check per-brick porous bit (1 bit/brick trailer in coverageBuffer: 1 cacheline covers 512 bricks)
        // so 100%-opaque trunk & dense canopy core bricks skip coverage/IGN/PrefixSum64 completely in Pass 2a/2b.
        bool brickIsPorous = useSoftEdge;
        if (vbAllocated && useSoftEdge && brickPorousBase != 0xffffffffu) {
            let covBuf = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.coverageBuffer));
            brickIsPorous = ((covBuf[brickPorousBase + (brickIdx >> 5u)] >> (brickIdx & 31u)) & 1u) != 0u;
        }

        // Bin 0: 1x1 single-pixel bricks (wave-coalesced, zero pixelBuffer access in Pass 1!).
        bool emit1x1 = vbAllocated && (minPx.x == maxPx.x && minPx.y == maxPx.y);
        uint wave1x1Count = WaveActiveCountBits(emit1x1);
        uint wave1x1Base = 0u;
        if (wave1x1Count > 0u) {
            if (WaveIsFirstLane()) {
                InterlockedAdd(indirectArgs[kVoxelCounterBin1x1Word], wave1x1Count, wave1x1Base);
            }
            wave1x1Base = WaveReadLaneFirst(wave1x1Base);
        }
        uint prefix1x1 = WavePrefixCountBits(emit1x1);
        if (emit1x1) {
            uint slot1x1 = wave1x1Base + prefix1x1;
            if (slot1x1 < gPush.bin1x1Capacity) {
                StreamVoxelBin1x1Item item;
                // Keep L2-cached u8 coverage continuous down to 1x1 bricks for porous dynamic assembly
                // proxies; 100%-opaque bricks omit kVoxelBinFlagCoverage and skip coverage loads completely.
                item.vbIndexAndFlags = (vbSlot & 0x00ffffffu) | (brickIsPorous ? kVoxelBinFlagCoverage : 0u);
                item.visInstIndex = visInstSlot;
                item.packedPixel = (uint(minPx.x) & 0xffffu) | (uint(minPx.y) << 16u);
                item.maxCornerKey = maxCornerKey;
                bin1x1[slot1x1] = item;
            }
        }

        // Bin 1: compact 16 B multi-pixel bricks in flat unsorted array (zero per-bucket overflow),
        // tagged with 5-bit sortBucket = (depthBand << 1) | porousOrSoft for Pass 1.5 32-bucket scatter.
        // <= 8x8 emitted directly; 9..32 tiled into 8x8 (caps wave length at <= 64 px/item, eliminates
        // long-pole Pass 2b stragglers, and aligns cleanly with 8x8 tiled pixelBuffer);
        // rare >32px tiled into 16x16.
        uint tilesX = 0u;
        uint tilesY = 0u;
        uint tileShift = 3u;
        uint multiItems = 0u;
        uint rectW = 0u;
        uint rectH = 0u;
        if (vbAllocated && !emit1x1) {
            rectW = uint(maxPx.x - minPx.x + 1);
            rectH = uint(maxPx.y - minPx.y + 1);
            if (rectW <= 8u && rectH <= 8u) {
                tilesX = 1u;
                tilesY = 1u;
                multiItems = 1u;
            } else if (rectW <= 32u && rectH <= 32u) {
                tileShift = 3u;
                tilesX = (rectW + 7u) >> 3u;
                tilesY = (rectH + 7u) >> 3u;
                multiItems = tilesX * tilesY;
            } else {
                tileShift = 4u;
                tilesX = (rectW + 15u) >> 4u;
                tilesY = (rectH + 15u) >> 4u;
                multiItems = tilesX * tilesY;
            }
        }
        uint waveMultiCount = WaveActiveSum(multiItems);
        uint waveMultiBase = 0u;
        if (waveMultiCount > 0u) {
            if (WaveIsFirstLane()) {
                InterlockedAdd(indirectArgs[kVoxelCounterBinMultiWord], waveMultiCount, waveMultiBase);
            }
            waveMultiBase = WaveReadLaneFirst(waveMultiBase);
        }
        uint myMultiBase = waveMultiBase + WavePrefixSum(multiItems);
        uint written = (multiItems > 0u && myMultiBase < gPush.binMultiCapacity)
            ? min(multiItems, gPush.binMultiCapacity - myMultiBase)
            : 0u;
        uint binFlags = 0u;
        uint laneCovMulti = 0u;
        uint laneSoftMulti = 0u;
        if (multiItems > 0u) {
            uint maxDim = max(rectW, rectH);
            // Apply L2-cached u8 coverage only to porous bricks. For binary-opaque multi-ray bricks
            // (sub-pixel 1.15-1.4 px voxels whose 4x4x4 diagonal bbox spans 6-9 px), keep them on
            // the zero-IGN opq fast path and reserve corner-only softEdge for genuinely large >= 10 px bricks.
            uint softEdgeMinDim = brickIsPorous ? 6u : 10u;
            binFlags = (brickIsPorous ? kVoxelBinFlagCoverage : 0u) |
                       ((useSoftEdge && (maxDim >= softEdgeMinDim)) ? kVoxelBinFlagSoftEdge : 0u);
            if ((binFlags & kVoxelBinFlagCoverage) != 0u) { laneCovMulti = written; }
            if ((binFlags & kVoxelBinFlagSoftEdge) != 0u) { laneSoftMulti = written; }
            uint sortBucket = (instanceDepthBand << 1u) | (binFlags != 0u ? 1u : 0u);
            if (tilesX == 1u && tilesY == 1u) {
                if (myMultiBase < gPush.binMultiCapacity) {
                    StreamVoxelBinMultiItem item;
                    item.vbIndexRectWFlags = (vbSlot & 0x00ffffffu) | ((rectW - 1u) << 24u) | binFlags;
                    item.visInstRectH = (visInstSlot & 0x00ffffffu) | ((rectH - 1u) << 24u);
                    item.packedMinPixel = packVoxelMinPixelAndBucket(minPx, sortBucket);
                    item.maxCornerKey = maxCornerKey;
                    binMulti[myMultiBase] = item;
                }
            } else {
                uint cursor = myMultiBase;
                uint tileSpan = (1u << tileShift) - 1u;
                for (uint ty = 0u; ty < tilesY; ++ty) {
                    int tMinY = minPx.y + int(ty << tileShift);
                    int tMaxY = min(tMinY + int(tileSpan), maxPx.y);
                    uint tH = uint(tMaxY - tMinY + 1);
                    for (uint tx = 0u; tx < tilesX; ++tx) {
                        int tMinX = minPx.x + int(tx << tileShift);
                        int tMaxX = min(tMinX + int(tileSpan), maxPx.x);
                        uint tW = uint(tMaxX - tMinX + 1);
                        if (cursor < gPush.binMultiCapacity) {
                            StreamVoxelBinMultiItem item;
                            item.vbIndexRectWFlags = (vbSlot & 0x00ffffffu) | ((tW - 1u) << 24u) | binFlags;
                            item.visInstRectH = (visInstSlot & 0x00ffffffu) | ((tH - 1u) << 24u);
                            item.packedMinPixel = packVoxelMinPixelAndBucket(int2(tMinX, tMinY), sortBucket);
                            item.maxCornerKey = maxCornerKey;
                            binMulti[cursor] = item;
                        }
                        ++cursor;
                    }
                }
            }
        }
        bool isPorousBucket = (binFlags != 0u);
        uint waveOpaqueWritten = WaveActiveSum(isPorousBucket ? 0u : written);
        uint wavePorousWritten = WaveActiveSum(isPorousBucket ? written : 0u);
        if ((waveOpaqueWritten | wavePorousWritten) != 0u && WaveIsFirstLane()) {
            uint opaqueBucket = instanceDepthBand << 1u;
            if (waveOpaqueWritten > 0u) { InterlockedAdd(indirectArgs[kVoxelBucketCountBase + opaqueBucket], waveOpaqueWritten); }
            if (wavePorousWritten > 0u) { InterlockedAdd(indirectArgs[kVoxelBucketCountBase + opaqueBucket + 1u], wavePorousWritten); }
        }
        uint waveCovMulti = WaveActiveSum(laneCovMulti);
        uint waveSoftMulti = WaveActiveSum(laneSoftMulti);
        if ((waveCovMulti | waveSoftMulti) != 0u && WaveIsFirstLane()) {
            if (waveCovMulti > 0u) { InterlockedAdd(stats[0].reserved0, waveCovMulti); }
            if (waveSoftMulti > 0u) { InterlockedAdd(stats[0].reserved1, waveSoftMulti); }
        }
    }
}

// ============================================================================
// Pass 2a: Dedicated 1x1 Single-Pixel Flat Brick Kernel (Persp / Ortho)
// ============================================================================
void rasterize1x1Bricks<let bOrtho : bool>(uint3 groupID, uint lane)
{
    let indirectArgs = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.indirectArgsBuffer));
    uint count1x1 = min(indirectArgs[kVoxelCounterBin1x1Word], gPush.bin1x1Capacity);
    uint flatGroup = groupID.x + groupID.y * 65535u;
    uint itemIdx = flatGroup * 64u + lane;

    uint tested = 0u;
    uint hit = 0u;

    if (itemIdx < count1x1) {
        let bin1x1 = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBin1x1Item>>(gPush.bin1x1Buffer));
        let pixelBuffer = resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(gPush.pixelBuffer));

        StreamVoxelBin1x1Item item = bin1x1[itemIdx];
        uint px = item.packedPixel & 0xffffu;
        uint py = item.packedPixel >> 16u;
        uint pixelAddr = voxelPixelAddress(uint2(px, py), gPush.width, gPush.height);
        uint existingKey = uint(pixelBuffer[pixelAddr] >> 32u);

        if (item.maxCornerKey > existingKey) {
            tested = 1u;
            uint vbIdx = item.vbIndexAndFlags & 0x00ffffffu;
            let visibleBricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelVisibleBrick>>(gPush.visibleBricksBuffer));
            let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(gPush.bricksBuffer));
            let visibleInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelVisibleInstance>>(gPush.visibleInstancesBuffer));

            StreamVoxelVisibleBrick vb = visibleBricks[vbIdx];
            DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(bricks[vb.brickIndex]);
            StreamVoxelVisibleInstance inst = visibleInstances[item.visInstIndex];

            float fpx = float(px);
            float fpy = float(py);
            float3 sp = float3(brick.startPos);
            float3 roLocal;
            float3 rdLocal;
            if (!bOrtho) {
                roLocal = float3(inst.baseVec0[0], inst.baseVec0[1], inst.baseVec0[2]) - sp;
                rdLocal = float3(inst.baseVec1[0], inst.baseVec1[1], inst.baseVec1[2]) +
                          fpx * float3(inst.dRayDx[0], inst.dRayDx[1], inst.dRayDx[2]) +
                          fpy * float3(inst.dRayDy[0], inst.dRayDy[1], inst.dRayDy[2]);
            } else {
                roLocal = (float3(inst.baseVec1[0], inst.baseVec1[1], inst.baseVec1[2]) +
                           fpx * float3(inst.dRayDx[0], inst.dRayDx[1], inst.dRayDx[2]) +
                           fpy * float3(inst.dRayDy[0], inst.dRayDy[1], inst.dRayDy[2])) - sp;
                rdLocal = float3(inst.baseVec0[0], inst.baseVec0[1], inst.baseVec0[2]);
            }

            uint hitVoxel = 0u;
            float hitT = 0.0;
            bool didHit = false;
            bool useCoverage = ((item.vbIndexAndFlags & kVoxelBinFlagCoverage) != 0u) &&
                               (gPush.attributeCount > 0u) &&
                               (gPush.coverageBuffer != 0xffffffffu || gPush.attributesBuffer != 0xffffffffu);
            uint attrBase = 0xffffffffu;
            float2 ignCoord = float2(0.0, 0.0);
            if (useCoverage) {
                let clusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.clustersBuffer));
                attrBase = clusters[vb.clusterIndex].attrBaseOffset + brick.vertOffset;
                float ignFrameOffset = asfloat(indirectArgs[kVoxelFrameIgnOffsetWord]);
                ignCoord = float2(fpx + ignFrameOffset, fpy + ignFrameOffset);
            }

            uint3 occMin, occMax;
            streamVoxelOccupiedBounds(brick.reverseBrickBits, occMin, occMax);
            // Generalized single-voxel brick fast path (any 1x1x1 occupied cell skips DDA completely).
            if (all((occMax - occMin) == uint3(1u, 1u, 1u))) {
                const float eps = 1e-7;
                float3 safeDir = asfloat(asuint(max(abs(rdLocal), float3(eps, eps, eps))) | (asuint(rdLocal) & 0x80000000u));
                float2 hitInterval = streamVoxelIntersectBox(roLocal, 1.0 / safeDir, float3(occMin), float3(occMax));
                if (hitInterval.x < hitInterval.y) {
                    hitVoxel = occMin.x + occMin.y * 4u + occMin.z * 16u;
                    bool accepted = true;
                    if (attrBase != 0xffffffffu && attrBase < gPush.attributeCount) {
                        float acceptProb = 1.0;
                        if (gPush.coverageBuffer != 0xffffffffu) {
                            let coverage = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.coverageBuffer));
                            uint covU8 = (coverage[attrBase >> 2u] >> ((attrBase & 3u) << 3u)) & 0xffu;
                            if (covU8 < 255u) { acceptProb = float(covU8) * (1.0 / 255.0); }
                        } else if (gPush.attributesBuffer != 0xffffffffu) {
                            let attributes = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelAttribute>>(gPush.attributesBuffer));
                            uint covU16 = attributes[attrBase].packedMeta & 0xffffu;
                            if (covU16 < 65000u) { acceptProb = float(covU16) * (1.0 / 65535.0); }
                        }
                        if (acceptProb < 0.999) {
                            float baseIgn = frac(52.9829189 * frac(dot(ignCoord, float2(0.06711056, 0.00583715))));
                            float stepNoise = frac(baseIgn + float(hitVoxel) * 0.61803398875);
                            accepted = stepNoise <= acceptProb;
                        }
                    }
                    if (accepted) {
                        hitT = lerp(hitInterval.x, hitInterval.y, 0.15);
                        didHit = true;
                    }
                }
            } else if (!useCoverage) {
                didHit = streamVoxelTraceBrickDDAFastOpaqueBounds(
                    roLocal, rdLocal, brick.reverseBrickBits, occMin, occMax, inst.baseVec0[3],
                    hitVoxel, hitT);
            } else {
                didHit = streamVoxelTraceBrickDDACoverageBounds(
                    roLocal, rdLocal, brick.reverseBrickBits, occMin, occMax, inst.baseVec0[3],
                    ignCoord, false, attrBase, gPush.attributeCount,
                    gPush.coverageBuffer, gPush.attributesBuffer,
                    hitVoxel, hitT);
            }

            if (didHit) {
                float depth = 0.0;
                bool validHit = false;
                if (!bOrtho) {
                    if (hitT > inst.dRayDy[3]) {
                        depth = saturate(inst.baseVec1[3] / hitT + inst.dRayDx[3]);
                        validHit = true;
                    }
                } else {
                    depth = saturate(inst.baseVec1[3] * hitT + inst.dRayDx[3]);
                    validHit = true;
                }
                if (validHit) {
                    uint key = asuint(depth);
                    if (key > existingKey) {
                        uint visId = packStreamVoxelVisibilityId(vbIdx, hitVoxel);
                        InterlockedMax(pixelBuffer[pixelAddr], (uint64_t(key) << 32u) | uint64_t(visId));
                        hit = 1u;
                    }
                }
            }
        }
    }

    uint waveTested = WaveActiveSum(tested);
    uint waveHits = WaveActiveSum(hit);
    if (WaveIsFirstLane()) {
        let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelRasterStats>>(gPush.statsBuffer));
        if (waveTested > 0u) { InterlockedAdd(stats[0].rasterizedPixels, waveTested); }
        if (waveHits > 0u) { InterlockedAdd(stats[0].ddaHits, waveHits); }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void streamVoxelRaster1x1PerspMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex)
{
    rasterize1x1Bricks<false>(groupID, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void streamVoxelRaster1x1OrthoMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex)
{
    rasterize1x1Bricks<true>(groupID, lane);
}

// ============================================================================
// Pass 2b: Single-Copy-DDA 2x Wave-32 Brick-to-Pixel Redistributed Raster
// ============================================================================
void drainMultiBrickBatch<let bOrtho : bool>(
    uint waveId,
    uint batchCount,
    uint queueReadOffset,
    uint lane,
    float ignFrameOffset,
    bool waveUniformInst,
    bool waveAllOpaque,
    uint laneVisInstIdx,
    uint laneVbIdx,
    uint2 laneRevBits,
    float3 laneStartPos,
    uint laneOccBoundsFlags,
    uint laneAttrBase,
    StructuredBuffer<StreamVoxelVisibleInstance> visibleInstances,
    RWStructuredBuffer<uint64_t> pixelBuffer,
    inout uint laneTested,
    inout uint laneHits)
{
    uint readIdx = (queueReadOffset + lane) & 127u;
    uint packed = gQueueLaneAndPx[waveId][readIdx];
    uint srcLane = (lane < batchCount) ? (packed & 31u) : 0u;

    // Fetch brick payload directly from wave registers via WaveReadLaneAt (zero global re-fetch!).
    uint srcVisInstIdx = waveUniformInst ? 0u : WaveReadLaneAt(laneVisInstIdx, srcLane);
    uint srcVbIdx = WaveReadLaneAt(laneVbIdx, srcLane);
    uint2 srcRevBits = uint2(WaveReadLaneAt(laneRevBits.x, srcLane), WaveReadLaneAt(laneRevBits.y, srcLane));
    float3 srcStartPos = float3(
        WaveReadLaneAt(laneStartPos.x, srcLane),
        WaveReadLaneAt(laneStartPos.y, srcLane),
        WaveReadLaneAt(laneStartPos.z, srcLane));
    uint srcOccBoundsFlags = WaveReadLaneAt(laneOccBoundsFlags, srcLane);
    uint srcAttrBase = WaveReadLaneAt(laneAttrBase, srcLane);

    if (lane < batchCount) {
        uint px = (packed >> 5u) & 0x3fffu;
        uint py = (packed >> 19u) & 0x1fffu;
        ++laneTested;

        // Read uniform instance from gWaveInst[waveId] (LDS broadcast -> frees 16 VGPRs across DDA!).
        float fpx = float(px);
        float fpy = float(py);
        float3 base0, base1, dDx, dDy;
        float bias, revZScale, revZBias, zNear;
        if (waveUniformInst) {
            base0 = float3(gWaveInst[waveId].baseVec0[0], gWaveInst[waveId].baseVec0[1], gWaveInst[waveId].baseVec0[2]);
            bias  = gWaveInst[waveId].baseVec0[3];
            base1 = float3(gWaveInst[waveId].baseVec1[0], gWaveInst[waveId].baseVec1[1], gWaveInst[waveId].baseVec1[2]);
            revZScale = gWaveInst[waveId].baseVec1[3];
            dDx   = float3(gWaveInst[waveId].dRayDx[0], gWaveInst[waveId].dRayDx[1], gWaveInst[waveId].dRayDx[2]);
            revZBias = gWaveInst[waveId].dRayDx[3];
            dDy   = float3(gWaveInst[waveId].dRayDy[0], gWaveInst[waveId].dRayDy[1], gWaveInst[waveId].dRayDy[2]);
            zNear = gWaveInst[waveId].dRayDy[3];
        } else {
            StreamVoxelVisibleInstance inst = visibleInstances[srcVisInstIdx];
            base0 = float3(inst.baseVec0[0], inst.baseVec0[1], inst.baseVec0[2]);
            bias  = inst.baseVec0[3];
            base1 = float3(inst.baseVec1[0], inst.baseVec1[1], inst.baseVec1[2]);
            revZScale = inst.baseVec1[3];
            dDx   = float3(inst.dRayDx[0], inst.dRayDx[1], inst.dRayDx[2]);
            revZBias = inst.dRayDx[3];
            dDy   = float3(inst.dRayDy[0], inst.dRayDy[1], inst.dRayDy[2]);
            zNear = inst.dRayDy[3];
        }

        float3 roLocal;
        float3 rdLocal;
        if (!bOrtho) {
            roLocal = base0 - srcStartPos;
            rdLocal = base1 + fpx * dDx + fpy * dDy;
        } else {
            roLocal = (base1 + fpx * dDx + fpy * dDy) - srcStartPos;
            rdLocal = base0;
        }

        uint3 srcOccMin = uint3(
            (srcOccBoundsFlags >> 0u) & 3u,
            (srcOccBoundsFlags >> 2u) & 3u,
            (srcOccBoundsFlags >> 4u) & 3u);
        uint3 srcOccMax = uint3(
            ((srcOccBoundsFlags >> 6u) & 3u) + 1u,
            ((srcOccBoundsFlags >> 8u) & 3u) + 1u,
            ((srcOccBoundsFlags >> 10u) & 3u) + 1u);
        bool useSoftEdge = !waveAllOpaque && ((srcOccBoundsFlags & 0x1000u) != 0u);
        uint hitVoxel = 0u;
        float hitT = 0.0;
        bool didHit;
        if (waveAllOpaque) {
            // Un-gated opaque fast path (100% of opaque-bucket waves): zero coverage/IGN/softEdge loads or ALU.
            didHit = streamVoxelTraceBrickDDAFastOpaqueBounds(
                roLocal, rdLocal, srcRevBits, srcOccMin, srcOccMax, bias, hitVoxel, hitT);
        } else {
            float2 ignCoord = float2(fpx + ignFrameOffset, fpy + ignFrameOffset);
            didHit = streamVoxelTraceBrickDDACoverageBounds(
                roLocal, rdLocal, srcRevBits, srcOccMin, srcOccMax, bias,
                ignCoord, useSoftEdge, srcAttrBase, gPush.attributeCount,
                gPush.coverageBuffer, gPush.attributesBuffer,
                hitVoxel, hitT);
        }
        if (didHit) {
            float depth = 0.0;
            bool validHit = false;
            if (!bOrtho) {
                if (hitT > zNear) {
                    depth = saturate(revZScale / hitT + revZBias);
                    validHit = true;
                }
            } else {
                depth = saturate(revZScale * hitT + revZBias);
                validHit = true;
            }
            if (validHit) {
                // Fire-and-forget RED.E.MAX.U64 on hit (avoids blocking post-hit global pixelBuffer read stall!).
                uint pixelAddr = voxelPixelAddress(uint2(px, py), gPush.width, gPush.height);
                uint key = asuint(depth);
                uint visId = packStreamVoxelVisibilityId(srcVbIdx, hitVoxel);
                InterlockedMax(pixelBuffer[pixelAddr], (uint64_t(key) << 32u) | uint64_t(visId));
                ++laneHits;
            }
        }
    }
}

void rasterizeMultiBricks<let bOrtho : bool>(uint3 groupID)
{
    uint waveId = voxelSubgroupId();
    uint lane = WaveGetLaneIndex();

    let indirectArgs = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.indirectArgsBuffer));
    uint countMulti = min(indirectArgs[kVoxelCounterBinMultiWord], gPush.binMultiCapacity);
    uint flatGroup = groupID.x + groupID.y * 65535u;
    uint sortedSlot = flatGroup * 64u + waveId * 32u + lane;
    bool hasBrick = sortedSlot < countMulti;

    uint numPixels = 0u;
    uint rectW = 1u;
    int2 minPx = int2(0, 0);
    uint maxCornerKey = 0u;
    uint laneVisInstIdx = 0u;
    uint laneVbIdx = 0u;
    bool laneUseSoftEdge = false;
    bool laneUseCoverage = false;

    if (hasBrick) {
        uint srcIdx = indirectArgs[kVoxelSortedMultiOffset + sortedSlot];
        let binMulti = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBinMultiItem>>(gPush.binMultiBuffer));
        StreamVoxelBinMultiItem item = binMulti[srcIdx];
        laneVbIdx = item.vbIndexRectWFlags & 0x00ffffffu;
        rectW = ((item.vbIndexRectWFlags >> 24u) & 31u) + 1u;
        laneUseSoftEdge = (item.vbIndexRectWFlags & kVoxelBinFlagSoftEdge) != 0u;
        laneUseCoverage = ((item.vbIndexRectWFlags & kVoxelBinFlagCoverage) != 0u) &&
                          (gPush.attributeCount > 0u) &&
                          (gPush.coverageBuffer != 0xffffffffu || gPush.attributesBuffer != 0xffffffffu);
        laneVisInstIdx = item.visInstRectH & 0x00ffffffu;
        uint rectH = ((item.visInstRectH >> 24u) & 31u) + 1u;
        minPx = unpackVoxelMinPixel(item.packedMinPixel);
        maxCornerKey = item.maxCornerKey;
        numPixels = rectW * rectH;
    }

    uint pixelPrefix = WavePrefixSum(numPixels);
    uint totalPixels = WaveActiveSum(numPixels);
    if (totalPixels == 0u) {
        return;
    }

    let visibleBricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelVisibleBrick>>(gPush.visibleBricksBuffer));
    let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(gPush.bricksBuffer));
    let visibleInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelVisibleInstance>>(gPush.visibleInstancesBuffer));
    let pixelBuffer = resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(gPush.pixelBuffer));

    uint2 laneRevBits = uint2(0u, 0u);
    float3 laneStartPos = float3(0.0);
    uint laneOccBoundsFlags = 0u;
    uint laneAttrBase = 0xffffffffu;
    uint laneClusterIdx = 0u;
    uint laneVertOffset = 0u;

    if (hasBrick) {
        StreamVoxelVisibleBrick vb = visibleBricks[laneVbIdx];
        DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(bricks[vb.brickIndex]);
        uint3 occMin, occMax;
        streamVoxelOccupiedBounds(brick.reverseBrickBits, occMin, occMax);
        laneRevBits = brick.reverseBrickBits;
        laneStartPos = float3(brick.startPos);
        laneOccBoundsFlags = (occMin.x & 3u) |
                             ((occMin.y & 3u) << 2u) |
                             ((occMin.z & 3u) << 4u) |
                             (((occMax.x - 1u) & 3u) << 6u) |
                             (((occMax.y - 1u) & 3u) << 8u) |
                             (((occMax.z - 1u) & 3u) << 10u) |
                             (laneUseSoftEdge ? 0x1000u : 0u);
        laneClusterIdx = vb.clusterIndex;
        laneVertOffset = brick.vertOffset;
    }

    bool waveAnyCoverage = WaveActiveAnyTrue(laneUseCoverage);
    bool waveAllOpaque = !waveAnyCoverage && !WaveActiveAnyTrue(laneUseSoftEdge);

    // Wave-uniform clusters[] load: ~95% of waves belong to 1 cluster -> 30x fewer global cluster loads!
    if (waveAnyCoverage) {
        let clusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.clustersBuffer));
        uint firstCluster = WaveReadLaneFirst(laneClusterIdx);
        bool waveUniformCluster = WaveActiveAllTrue(!hasBrick || (laneClusterIdx == firstCluster));
        uint uniformAttrBase = waveUniformCluster ? clusters[firstCluster].attrBaseOffset : 0u;
        if (laneUseCoverage) {
            uint clusterAttrBase = waveUniformCluster ? uniformAttrBase : clusters[laneClusterIdx].attrBaseOffset;
            laneAttrBase = clusterAttrBase + laneVertOffset;
        }
    }

    // Uniform-instance fast path: store 64 B StreamVoxelVisibleInstance ONCE in gWaveInst[waveId] (frees 16 VGPRs!).
    uint firstVisInst = WaveReadLaneFirst(laneVisInstIdx);
    bool waveUniformInst = WaveActiveAllTrue(!hasBrick || (laneVisInstIdx == firstVisInst));
    if (waveUniformInst && lane == 0u) {
        gWaveInst[waveId] = visibleInstances[firstVisInst];
    }

    // Compact active brick lanes into [0..sourceCount-1] for barrier-free register work distribution.
    uint sourceCount = WaveActiveCountBits(numPixels != 0u);
    uint workSource = lane;
    uint workEnd = pixelPrefix + numPixels;
    if (!WaveActiveAllTrue(numPixels != 0u)) {
        uint sourcesMask = WaveActiveBallot(numPixels != 0u).x;
        uint rank = min(lane, max(sourceCount, 1u) - 1u);
        uint bits = sourcesMask;
        uint src = 0u;
        [unroll]
        for (uint half = 16u; half != 0u; half >>= 1u) {
            uint lower = bits & ((1u << half) - 1u);
            uint cnt = countbits(lower);
            if (rank >= cnt) {
                rank -= cnt;
                bits >>= half;
                src += half;
            } else {
                bits = lower;
            }
        }
        workSource = (sourceCount == 0u) ? 0u : src;
        workEnd = WaveReadLaneAt(workEnd, workSource);
    }

    float ignFrameOffset = asfloat(indirectArgs[kVoxelFrameIgnOffsetWord]);
    uint intRcpW = numPixels > 0u ? uint(ceil(32768.0 / float(rectW))) : 0u;
    uint laneRectMul = (intRcpW & 0xffffu) | (uint(-int(rectW)) << 16u);
    uint lanePackedMinPx = (uint(minPx.x) & 0xffffu) | (uint(minPx.y) << 16u);
    gBrickData[waveId][lane] = uint3(laneRectMul, maxCornerKey, lanePackedMinPx);
    voxelSubgroupWorkgroupBarrier();

    uint sourceHead = 0u;
    uint queueReadOffset = 0u;
    uint queueNumElements = 0u;
    uint laneTested = 0u;
    uint laneHits = 0u;
    uint pixelBase = 0u;

    // Single-call-site drain loop: ONLY ONE copy of drainMultiBrickBatch/DDA in SPIR-V; gWaveInst/gBrickData free 19 VGPRs!
    while (pixelBase < totalPixels || queueNumElements > 0u) {
        if (pixelBase < totalPixels) {
            uint pixelIdx = pixelBase + lane;

            uint last = workEnd - pixelBase - 1u;
            bool boundary = (lane < sourceCount) && (last < 32u);
            uint low = WaveActiveBitOr(boundary ? (1u << last) : 0u);
            uint before = countbits(low & ((1u << lane) - 1u));
            uint finished = countbits(low);

            uint slot = min(sourceHead + before, max(sourceCount, 1u) - 1u);
            uint prevEndRaw = WaveReadLaneAt(workEnd, slot == 0u ? 0u : (slot - 1u));
            uint prevEnd = (slot == 0u) ? 0u : prevEndRaw;
            uint brickThread = pixelIdx - prevEnd;
            uint brickLane = WaveReadLaneAt(workSource, slot);
            sourceHead += finished;

            uint3 bData = gBrickData[waveId][brickLane];
            int brickY = int((brickThread * (bData.x & 0xffffu)) >> 15u);
            int brickX = brickY * (int(bData.x) >> 16) + int(brickThread);
            int2 pxPos = int2(int(bData.z & 0xffffu) + brickX, int(bData.z >> 16u) + brickY);
            uint brickMaxKey = bData.y;

            bool active = pixelIdx < totalPixels;
            if (active) {
                uint existingKey = uint(pixelBuffer[voxelPixelAddress(uint2(pxPos), gPush.width, gPush.height)] >> 32u);
                active = (brickMaxKey > existingKey);
            }

            if (WaveActiveAnyTrue(active)) {
                uint prefixActive = WavePrefixCountBits(active);
                if (active) {
                    uint taskIdx = queueReadOffset + queueNumElements + prefixActive;
                    gQueueLaneAndPx[waveId][taskIdx & 127u] =
                        brickLane | ((uint(pxPos.x) & 0x3fffu) << 5u) | ((uint(pxPos.y) & 0x1fffu) << 19u);
                }
                queueNumElements += WaveActiveCountBits(active);
            }
            pixelBase += 32u;
        }

        bool isFinal = (pixelBase >= totalPixels);
        if (queueNumElements >= 32u || (isFinal && queueNumElements > 0u)) {
            uint batchCount = min(queueNumElements, 32u);
            voxelSubgroupWorkgroupBarrier();
            drainMultiBrickBatch<bOrtho>(
                waveId, batchCount, queueReadOffset, lane, ignFrameOffset,
                waveUniformInst, waveAllOpaque,
                laneVisInstIdx, laneVbIdx, laneRevBits, laneStartPos, laneOccBoundsFlags, laneAttrBase,
                visibleInstances, pixelBuffer, laneTested, laneHits);
            queueNumElements -= batchCount;
            queueReadOffset += batchCount;
        }
    }

    uint waveTested = WaveActiveSum(laneTested);
    uint waveHits = WaveActiveSum(laneHits);
    if (WaveIsFirstLane()) {
        let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelRasterStats>>(gPush.statsBuffer));
        if (waveTested > 0u) { InterlockedAdd(stats[0].rasterizedPixels, waveTested); }
        if (waveHits > 0u) { InterlockedAdd(stats[0].ddaHits, waveHits); }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void streamVoxelRasterMultiPerspMain(uint3 groupID : SV_GroupID)
{
    rasterizeMultiBricks<false>(groupID);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void streamVoxelRasterMultiOrthoMain(uint3 groupID : SV_GroupID)
{
    rasterizeMultiBricks<true>(groupID);
}
