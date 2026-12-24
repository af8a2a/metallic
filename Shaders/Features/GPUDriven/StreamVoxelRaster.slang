#language slang 2026
module StreamVoxelRaster;

import ShaderCore;
import GPUDriven;
import Features.GPUDriven.GPUDrivenStreamAsset;
using Metallic;
using Metallic.GPUDriven;

[[vk::push_constant]] ConstantBuffer<StreamVoxelRasterPush> gPush;

// ============================================================================
// UE6 Nanite Voxels: GPU 4x4x4 Brick Projection & Branchless DDA Rasterizer
// ============================================================================
// Mirrors NaniteRasterizer.usf (ClusterTraceBricks + ProcessBrickPixel):
// - Phase 0: Reset per-frame raster counters (preserving assemblyVoxelProxies).
// - Phase 1: Rasterize explicit StreamVoxelInstance[].
// - Phase 2: Rasterize dynamic far-LOD Assembly Voxel Proxy instances.
// Atomically writes (reverseZ_depth32 << 32) | packStreamVoxelVisibilityId(vbIdx, voxelIdx)
// directly into VisibilityHybridRasterizer's 64-bit pixelBuffer for unified Z-merge!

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

void rasterizeVoxelInstance(
    uint instIdx,
    bool isDynamicProxy,
    StreamVoxelInstance inst,
    uint lane,
    StructuredBuffer<StreamVoxelCluster> clusters,
    StructuredBuffer<StreamVoxelBrick> bricks,
    StructuredBuffer<StreamVoxelAttribute> attributes,
    RWStructuredBuffer<StreamVoxelVisibleBrick> visibleBricks,
    RWStructuredBuffer<StreamVoxelRasterStats> stats,
    RWStructuredBuffer<uint64_t> pixelBuffer,
    ViewConstants view)
{
    if ((inst.flags & kStreamVoxelInstFlagVisible) == 0u || inst.clusterIndex >= gPush.clusterCount) {
        return;
    }
    StreamVoxelCluster cluster = clusters[inst.clusterIndex];
    if (cluster.brickCount == 0u || cluster.voxelSize <= 0.0) { return; }

    if (lane == 0u) {
        InterlockedAdd(stats[0].visibleInstances, 1u);
    }

    float3 w0 = float3(inst.currWorld0[0], inst.currWorld0[1], inst.currWorld0[2]);
    float3 w1 = float3(inst.currWorld1[0], inst.currWorld1[1], inst.currWorld1[2]);
    float3 w2 = float3(inst.currWorld2[0], inst.currWorld2[1], inst.currWorld2[2]);
    float3 w3 = float3(inst.currWorld3[0], inst.currWorld3[1], inst.currWorld3[2]);

    float3 invR0, invR1, invR2;
    if (!invertBasis3x3(w0, w1, w2, invR0, invR1, invR2)) { return; }

    float voxelSize = cluster.voxelSize;
    float rcpVoxelSize = 1.0 / voxelSize;
    float2 viewport = float2(float(gPush.width), float(gPush.height));
    uint effectiveClusterMat = inst.materialOverrideIndex != kStreamVoxelInvalidIndex
        ? inst.materialOverrideIndex
        : cluster.materialIndex;

    // 1 thread per brick inside this instance's cluster (strided by 64).
    for (uint localBrick = lane; localBrick < cluster.brickCount; localBrick += 64u) {
        uint brickIdx = cluster.brickOffset + localBrick;
        if (brickIdx >= gPush.brickCount) { break; }

        StreamVoxelBrick rawBrick = bricks[brickIdx];
        if ((rawBrick.reverseBrickBitsLo | rawBrick.reverseBrickBitsHi) == 0u) { continue; }
        DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(rawBrick);

        // Project 8 corners of Brick's local AABB to screen pixels and track conservative near depth (reverse-Z).
        float3 bMinLocal = float3(brick.startPos) * voxelSize;
        float3 bMaxLocal = float3(brick.startPos + int3(brick.brickMax)) * voxelSize;
        float2 minScreen = float2(1e9, 1e9);
        float2 maxScreen = float2(-1e9, -1e9);
        float maxCornerDepth = 0.0;
        bool anyInFront = false;
        bool anyBehind = false;
        [unroll]
        for (uint corner = 0u; corner < 8u; ++corner) {
            float3 lp = float3(
                (corner & 1u) != 0u ? bMaxLocal.x : bMinLocal.x,
                (corner & 2u) != 0u ? bMaxLocal.y : bMinLocal.y,
                (corner & 4u) != 0u ? bMaxLocal.z : bMinLocal.z);
            float3 wp = w0 * lp.x + w1 * lp.y + w2 * lp.z + w3;
            float4 clip = streamProjectWorldToClip(wp, view);
            if (clip.w > 1e-4) {
                anyInFront = true;
                float2 s = (clip.xy / clip.w * 0.5 + 0.5) * viewport;
                minScreen = min(minScreen, s);
                maxScreen = max(maxScreen, s);
                maxCornerDepth = max(maxCornerDepth, saturate(clip.z / clip.w));
            } else {
                anyBehind = true;
            }
        }
        if (!anyInFront) { continue; }
        if (anyBehind) { maxCornerDepth = 1.0; }
        uint maxCornerKey = asuint(min(maxCornerDepth + 1e-4, 1.0));

        // Expand slightly to preserve subpixel voxel coverage (UE6 micro-brick guard).
        int2 minPx = max(int2(floor(minScreen)), int2(0, 0));
        int2 maxPx = min(int2(ceil(maxScreen)), int2(int(gPush.width) - 1, int(gPush.height) - 1));
        if (minPx.x > maxPx.x || minPx.y > maxPx.y) { continue; }

        // Cap per-brick raster footprint to prevent pathological full-screen close-up stalls.
        if ((maxPx.x - minPx.x) > 128) { maxPx.x = minPx.x + 128; }
        if ((maxPx.y - minPx.y) > 128) { maxPx.y = minPx.y + 128; }

        // Lazily allocate a visible brick slot ONLY on the first pixel that actually hits
        // and passes depth test, avoiding wasted slots and non-deterministic overflow flickering.
        uint vbIdx = 0xffffffffu;
        bool brickOverflowed = false;
        uint pixelsTested = 0u;
        uint hitsHere = 0u;
        float2 jitter = view.frame.z != 0u ? view.jitter.xy : float2(0.0, 0.0);
        for (int py = minPx.y; py <= maxPx.y && !brickOverflowed; ++py) {
            uint rowBase = uint(py) * gPush.width;
            for (int px = minPx.x; px <= maxPx.x; ++px) {
                uint pixelAddr = rowBase + uint(px);
                uint existingKey = uint(pixelBuffer[pixelAddr] >> 32u);
                if (maxCornerKey <= existingKey) { continue; }

                ++pixelsTested;
                float2 pixelCenter = float2(float(px) + 0.5, float(py) + 0.5) + jitter;
                float3 roWorld = rayOriginFromPixel(pixelCenter, view);
                float3 rdWorld = rayDirectionFromPixel(pixelCenter, view);

                // Transform world ray into Brick-local voxel coordinates [0, brickMax].
                float3 relOrigin = roWorld - w3;
                float3 roLocal = float3(dot(invR0, relOrigin), dot(invR1, relOrigin), dot(invR2, relOrigin)) * rcpVoxelSize - float3(brick.startPos);
                float3 rdLocal = float3(dot(invR0, rdWorld), dot(invR1, rdWorld), dot(invR2, rdWorld)) * rcpVoxelSize;

                float bias = 0.02 / max(length(rdLocal), 1e-4);
                float softEdgeNoise = -1.0;
                if (isDynamicProxy && view.frame.z != 0u) {
                    // Spatio-temporal interleaved gradient noise for organic sub-voxel edge softening under TAA/DLSS.
                    float2 ignCoord = float2(float(px), float(py)) +
                        float2(float(view.frame.x & 63u) * 5.588238, float(view.frame.x & 63u) * 5.588238);
                    softEdgeNoise = frac(52.9829189 * frac(dot(ignCoord, float2(0.06711056, 0.00583715))));
                }
                uint hitVoxel = 0u;
                float hitT = 0.0;
                if (streamVoxelTraceBrickDDASoft(
                        roLocal, rdLocal, brick.reverseBrickBits, brick.brickMax, bias, softEdgeNoise, hitVoxel, hitT)) {
                    float3 hitWorld = roWorld + rdWorld * hitT;
                    float4 hitClip = streamProjectWorldToClip(hitWorld, view);
                    if (hitClip.w > 1e-5) {
                        float depth = saturate(hitClip.z / hitClip.w);
                        uint key = asuint(depth);
                        if (key <= existingKey) { continue; }

                        if (vbIdx == 0xffffffffu) {
                            uint allocated = 0u;
                            InterlockedAdd(stats[0].visibleBricks, 1u, allocated);
                            if (allocated >= gPush.visibleBrickCapacity) {
                                InterlockedAdd(stats[0].overflowBricks, 1u);
                                brickOverflowed = true;
                                break;
                            }
                            uint brickMat = effectiveClusterMat;
                            if (inst.materialOverrideIndex == kStreamVoxelInvalidIndex && gPush.attributeCount > 0u) {
                                uint firstAttrIdx = cluster.attrBaseOffset + brick.vertOffset;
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
                            visibleBricks[allocated] = vb;
                            vbIdx = allocated;
                        }

                        uint visId = packStreamVoxelVisibilityId(vbIdx, hitVoxel);
                        InterlockedMax(pixelBuffer[pixelAddr],
                            (uint64_t(key) << 32u) | uint64_t(visId));
                        ++hitsHere;
                    }
                }
            }
        }
        if (pixelsTested > 0u) { InterlockedAdd(stats[0].rasterizedPixels, pixelsTested); }
        if (hitsHere > 0u) { InterlockedAdd(stats[0].ddaHits, hitsHere); }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void streamVoxelRasterMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex)
{
    let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelRasterStats>>(gPush.statsBuffer));

    if (gPush.phase == 0u) {
        if (groupID.x == 0u && lane == 0u) {
            // Preserve assemblyVoxelProxies written earlier by StreamAssemblyExpand!
            uint proxies = stats[0].assemblyVoxelProxies;
            StreamVoxelRasterStats cleared = {};
            cleared.assemblyVoxelProxies = proxies;
            stats[0] = cleared;
        }
        return;
    }

    if (gPush.phase == 3u) {
        // Phase 3: Full reset (including assemblyVoxelProxies) called before StreamAssemblyExpand.
        if (groupID.x == 0u && lane == 0u) {
            StreamVoxelRasterStats zeroed = {};
            stats[0] = zeroed;
        }
        return;
    }

    uint instIdx = groupID.x + groupID.y * 65535u;
    let clusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.clustersBuffer));
    let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(gPush.bricksBuffer));
    let attributes = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelAttribute>>(gPush.attributesBuffer));
    let visibleBricks = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelVisibleBrick>>(gPush.visibleBricksBuffer));
    let pixelBuffer = resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(gPush.pixelBuffer));
    let views = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(gPush.viewConstantsBuffer));
    ViewConstants view = views[0];

    if (gPush.phase == 1u) {
        if (instIdx >= gPush.staticInstanceCount || gPush.instancesBuffer == 0xffffffffu) { return; }
        let instances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.instancesBuffer));
        rasterizeVoxelInstance(instIdx, false, instances[instIdx], lane,
            clusters, bricks, attributes, visibleBricks, stats, pixelBuffer, view);
        return;
    }

    if (gPush.phase == 2u) {
        uint dynamicCount = min(stats[0].assemblyVoxelProxies, gPush.dynamicInstanceCapacity);
        if (instIdx >= dynamicCount || gPush.dynamicInstancesBuffer == 0xffffffffu) { return; }
        let dynamicInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.dynamicInstancesBuffer));
        rasterizeVoxelInstance(instIdx, true, dynamicInstances[instIdx], lane,
            clusters, bricks, attributes, visibleBricks, stats, pixelBuffer, view);
    }
}
