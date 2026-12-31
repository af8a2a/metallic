#language slang 2026
module StreamVoxelVSM;

import ShaderCore;
import GPUDriven;
import VirtualShadowMapCommon;
using Metallic;
using Metallic.GPUDriven;
using Metallic.Shadow;

#ifndef VSM_SHARED_PHYSICAL_POOL
#define VSM_SHARED_PHYSICAL_POOL 0
#endif

[[vk::push_constant]] ConstantBuffer<StreamVoxelVSMShadowPush> gPush;

// ============================================================================
// UE6 Nanite Voxels Phase 3: VirtualShadowMap 4x4x4 Brick Shadow Rasterizer
// ============================================================================
// 1. Compute (vsmVoxelBuildWorkMain):
//    - Cooperatively tests each instance/tree's world AABB against all active
//      VSM projection levels (fine clipmaps/mips + coarse page) and early-exits
//      immediately when zero overlapped pages are resident & dirty.
//    - For voxel-backed Nanite Assemblies, automatically selects fine (152^3)
//      vs ultra-far (48^3) voxel clusters per clipmap level based on world texel
//      size, covering 100% of scene trees including off-screen shadow casters.
//    - Emits compact 32 B StreamVoxelVSMQuad records (16 quads per Mesh WG).
// 2. Mesh + Fragment (vsmVoxelShadowMeshMain / vsmVoxelShadowFragMain):
//    - Packs 16 brick quads per 64-thread Mesh workgroup (100% Wave32 occupancy,
//      up to 1,048,560 quads in one drawMeshTasksIndirect).
//    - Precomputes inverse projection + brick-local homogeneous ray endpoints
//      in the Mesh shader so the Fragment shader runs zero matrix inversions
//      and executes shifted-origin 4x4x4 DDA directly into VSM's D32 atlas.

static const uint kVSMVoxelQuadsPerWorkgroup = 16u;

groupshared uint sFineLevelMask;
groupshared uint sUfarLevelMask;

bool invertVoxelBasis3x3(float3 c0, float3 c1, float3 c2, out float3 r0, out float3 r1, out float3 r2)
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

// Exact 4x4 inverse of a VSM projection matrix M whose rows are (rowX, rowY, rowZ, rowW).
bool invertProjection4x4(VirtualShadowMapProjection p, out float4x4 invM)
{
    float4 r0 = p.rowX;
    float4 r1 = p.rowY;
    float4 r2 = p.rowZ;
    float4 r3 = p.rowW;

    float s0 = r0.x * r1.y - r1.x * r0.y;
    float s1 = r0.x * r1.z - r1.x * r0.z;
    float s2 = r0.x * r1.w - r1.x * r0.w;
    float s3 = r0.y * r1.z - r1.y * r0.z;
    float s4 = r0.y * r1.w - r1.y * r0.w;
    float s5 = r0.z * r1.w - r1.z * r0.w;

    float c5 = r2.z * r3.w - r3.z * r2.w;
    float c4 = r2.y * r3.w - r3.y * r2.w;
    float c3 = r2.y * r3.z - r3.y * r2.z;
    float c2 = r2.x * r3.w - r3.x * r2.w;
    float c1 = r2.x * r3.z - r3.x * r2.z;
    float c0 = r2.x * r3.y - r3.x * r2.y;

    float det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
    if (!isfinite(det) || abs(det) < 1e-18) {
        invM = float4x4(1.0);
        return false;
    }
    float invDet = 1.0 / det;
    invM = float4x4(
        ( r1.y * c5 - r1.z * c4 + r1.w * c3) * invDet,
        (-r0.y * c5 + r0.z * c4 - r0.w * c3) * invDet,
        ( r3.y * s5 - r3.z * s4 + r3.w * s3) * invDet,
        (-r2.y * s5 + r2.z * s4 - r2.w * s3) * invDet,

        (-r1.x * c5 + r1.z * c2 - r1.w * c1) * invDet,
        ( r0.x * c5 - r0.z * c2 + r0.w * c1) * invDet,
        (-r3.x * s5 + r3.z * s2 - r3.w * s1) * invDet,
        ( r2.x * s5 - r2.z * s2 + r2.w * s1) * invDet,

        ( r1.x * c4 - r1.y * c2 + r1.w * c0) * invDet,
        (-r0.x * c4 + r0.y * c2 - r0.w * c0) * invDet,
        ( r3.x * s4 - r3.y * s2 + r3.w * s0) * invDet,
        (-r2.x * s4 + r2.y * s2 - r2.w * s0) * invDet,

        (-r1.x * c3 + r1.y * c1 - r1.z * c0) * invDet,
        ( r0.x * c3 - r0.y * c1 + r0.z * c0) * invDet,
        (-r3.x * s3 + r3.y * s1 - r3.z * s0) * invDet,
        ( r2.x * s3 - r2.y * s1 + r2.z * s0) * invDet);
    return true;
}

float4 vsmVoxelPageBounds(uint virtualPage, VirtualShadowMapProjection proj)
{
    uint local = virtualPage - proj.page.x;
    uint2 page = uint2(local % proj.page.y, local / proj.page.y);
    float step = 2.0 / float(proj.page.y);
    return float4(float2(page) * step - 1.0, float2(page + 1u) * step - 1.0);
}

bool projectWorldAabbToVSM(
    float3 bMin,
    float3 bMax,
    VirtualShadowMapProjection proj,
    out float2 outNdcMin,
    out float2 outNdcMax)
{
    outNdcMin = float2(1e9, 1e9);
    outNdcMax = float2(-1e9, -1e9);
    uint pagesPerAxis = proj.page.y;
    if (pagesPerAxis == 0u) { return false; }

    bool perspective = proj.metric.w > 0.5;
    float zMin = 1e9;
    float zMax = -1e9;
    float wMin = 1e9;
    float wMax = -1e9;

    [unroll]
    for (uint c = 0u; c < 8u; ++c) {
        float3 wp = float3(
            (c & 1u) != 0u ? bMax.x : bMin.x,
            (c & 2u) != 0u ? bMax.y : bMin.y,
            (c & 4u) != 0u ? bMax.z : bMin.z);
        float4 clip = virtualShadowMapProjectClip(wp, proj);
        float2 xy = clip.xy;
        float z = clip.z;
        if (perspective) {
            wMin = min(wMin, clip.w);
            wMax = max(wMax, clip.w);
            float safeW = max(clip.w, max(proj.originNear.w, 1e-4));
            xy /= safeW;
            z /= safeW;
        }
        outNdcMin = min(outNdcMin, xy);
        outNdcMax = max(outNdcMax, xy);
        zMin = min(zMin, z);
        zMax = max(zMax, z);
    }

    if (perspective) {
        if (wMax <= proj.originNear.w) { return false; }
        if (wMin <= proj.originNear.w) {
            outNdcMin = float2(-1.0, -1.0);
            outNdcMax = float2(1.0, 1.0);
        }
    }
    if (any(outNdcMax < -1.0) || any(outNdcMin > 1.0) || zMax < 0.0 || zMin > 1.0) {
        return false;
    }

    float texelNdc = 2.0 / float(max(pagesPerAxis * gPush.pageSize, 1u));
    outNdcMin = clamp(outNdcMin - texelNdc, -1.0, 1.0);
    outNdcMax = clamp(outNdcMax + texelNdc, -1.0, 1.0);
    return true;
}

bool vsmVoxelDirtyLevelBounds(uint level, out uint2 dirtyLow, out uint2 dirtyHigh)
{
    dirtyLow = uint2(0u, 0u);
    dirtyHigh = uint2(0xffffffffu, 0xffffffffu);
    if (level >= gPush.clipmapCount) { return true; }
    if (gPush.statisticsBuffer != 0xffffffffu) {
        let stats = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.statisticsBuffer));
        if (stats[16] == 0u) { return false; }
    }
    if (gPush.ownersBuffer != 0xffffffffu && gPush.pageHierarchyLevelWords > 0u) {
        let owners = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.ownersBuffer));
        uint hBase = gPush.pageHierarchyOffset + level * gPush.pageHierarchyLevelWords;
        dirtyLow = uint2(owners[hBase], owners[hBase + 1u]);
        dirtyHigh = uint2(owners[hBase + 2u], owners[hBase + 3u]);
        if (any(dirtyLow > dirtyHigh)) { return false; }
    }
    return true;
}

bool levelHasAnyDirtyPage(
    uint level,
    float3 worldMin,
    float3 worldMax,
    VirtualShadowMapProjection proj,
    StructuredBuffer<uint4> pages)
{
    uint2 dirtyLow, dirtyHigh;
    if (!vsmVoxelDirtyLevelBounds(level, dirtyLow, dirtyHigh)) {
        return false;
    }
    float2 ndcMin, ndcMax;
    if (!projectWorldAabbToVSM(worldMin, worldMax, proj, ndcMin, ndcMax)) {
        return false;
    }
    uint pagesPerAxis = proj.page.y;
    float2 pageFMin = (ndcMin * 0.5 + 0.5) * float(pagesPerAxis);
    float2 pageFMax = (ndcMax * 0.5 + 0.5) * float(pagesPerAxis);
    uint2 pMin = uint2(clamp(floor(pageFMin), 0.0, float(pagesPerAxis - 1u)));
    uint2 pMax = uint2(clamp(floor(pageFMax), 0.0, float(pagesPerAxis - 1u)));
    pMin = max(pMin, dirtyLow);
    pMax = min(pMax, dirtyHigh);
    if (any(pMin > pMax)) { return false; }

    for (uint py = pMin.y; py <= pMax.y; ++py) {
        for (uint px = pMin.x; px <= pMax.x; ++px) {
            uint vPage = proj.page.x + py * pagesPerAxis + px;
            if (vPage >= gPush.totalPages) { continue; }
            uint4 entry = pages[vPage];
            if ((entry.y & 2u) != 0u && (entry.w & gPush.dirtyBitMask) != 0u &&
                entry.x < gPush.physicalPageCount) {
                return true;
            }
        }
    }
    return false;
}

void emitVSMClusterBricksForLevels(
    uint encodedInstIdx,
    uint clusterIndex,
    uint levelMask,
    float3 w0,
    float3 w1,
    float3 w2,
    float3 w3,
    uint lane,
    StructuredBuffer<StreamVoxelCluster> clusters,
    StructuredBuffer<StreamVoxelBrick> bricks,
    StructuredBuffer<VirtualShadowMapProjection> projections,
    StructuredBuffer<uint4> pages,
    RWStructuredBuffer<StreamVoxelVSMQuad> workQuads,
    RWStructuredBuffer<uint4> drawIndirect)
{
    if (levelMask == 0u || clusterIndex >= gPush.clusterCount) { return; }
    StreamVoxelCluster cluster = clusters[clusterIndex];
    if (cluster.brickCount == 0u || cluster.voxelSize <= 0.0) { return; }
    float voxelSize = cluster.voxelSize;

    for (uint localBrick = lane; localBrick < cluster.brickCount; localBrick += 64u) {
        uint brickIdx = cluster.brickOffset + localBrick;
        if (brickIdx >= gPush.brickCount) { break; }

        StreamVoxelBrick rawBrick = bricks[brickIdx];
        if ((rawBrick.reverseBrickBitsLo | rawBrick.reverseBrickBitsHi) == 0u) { continue; }
        DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(rawBrick);

        float3 bMinLocal = float3(brick.startPos) * voxelSize;
        float3 bMaxLocal = float3(brick.startPos + int3(brick.brickMax)) * voxelSize;
        float3 worldCorners[8];
        [unroll]
        for (uint c = 0u; c < 8u; ++c) {
            float3 lp = float3(
                (c & 1u) != 0u ? bMaxLocal.x : bMinLocal.x,
                (c & 2u) != 0u ? bMaxLocal.y : bMinLocal.y,
                (c & 4u) != 0u ? bMaxLocal.z : bMinLocal.z);
            worldCorners[c] = w0 * lp.x + w1 * lp.y + w2 * lp.z + w3;
        }

        uint mask = levelMask;
        while (mask != 0u) {
            uint level = firstbitlow(mask);
            mask &= mask - 1u;

            VirtualShadowMapProjection proj = projections[level];
            uint pagesPerAxis = proj.page.y;
            if (pagesPerAxis == 0u) { continue; }

            bool perspective = proj.metric.w > 0.5;
            float2 ndcMin = float2(1e9, 1e9);
            float2 ndcMax = float2(-1e9, -1e9);
            float zMin = 1e9;
            float zMax = -1e9;
            float wMin = 1e9;
            float wMax = -1e9;

            [unroll]
            for (uint c = 0u; c < 8u; ++c) {
                float4 clip = virtualShadowMapProjectClip(worldCorners[c], proj);
                float2 xy = clip.xy;
                float z = clip.z;
                if (perspective) {
                    wMin = min(wMin, clip.w);
                    wMax = max(wMax, clip.w);
                    float safeW = max(clip.w, max(proj.originNear.w, 1e-4));
                    xy /= safeW;
                    z /= safeW;
                }
                ndcMin = min(ndcMin, xy);
                ndcMax = max(ndcMax, xy);
                zMin = min(zMin, z);
                zMax = max(zMax, z);
            }

            if (perspective) {
                if (wMax <= proj.originNear.w) { continue; }
                if (wMin <= proj.originNear.w) {
                    ndcMin = float2(-1.0, -1.0);
                    ndcMax = float2(1.0, 1.0);
                }
            }
            if (any(ndcMax < -1.0) || any(ndcMin > 1.0) || zMax < 0.0 || zMin > 1.0) {
                continue;
            }

            // Pad by 1 virtual texel to guarantee sub-texel silhouette coverage.
            float texelNdc = 2.0 / float(max(pagesPerAxis * gPush.pageSize, 1u));
            ndcMin = clamp(ndcMin - texelNdc, -1.0, 1.0);
            ndcMax = clamp(ndcMax + texelNdc, -1.0, 1.0);

            float2 pageFMin = (ndcMin * 0.5 + 0.5) * float(pagesPerAxis);
            float2 pageFMax = (ndcMax * 0.5 + 0.5) * float(pagesPerAxis);
            uint2 pMin = uint2(clamp(floor(pageFMin), 0.0, float(pagesPerAxis - 1u)));
            uint2 pMax = uint2(clamp(floor(pageFMax), 0.0, float(pagesPerAxis - 1u)));
            uint2 dirtyLow, dirtyHigh;
            if (!vsmVoxelDirtyLevelBounds(level, dirtyLow, dirtyHigh)) { continue; }
            pMin = max(pMin, dirtyLow);
            pMax = min(pMax, dirtyHigh);
            if (any(pMin > pMax)) { continue; }

            for (uint py = pMin.y; py <= pMax.y; ++py) {
                for (uint px = pMin.x; px <= pMax.x; ++px) {
                    uint vPage = proj.page.x + py * pagesPerAxis + px;
                    if (vPage >= gPush.totalPages) { continue; }
                    uint4 entry = pages[vPage];
                    if ((entry.y & 2u) == 0u || (entry.w & gPush.dirtyBitMask) == 0u ||
                        entry.x >= gPush.physicalPageCount) {
                        continue;
                    }

                    float4 bounds = vsmVoxelPageBounds(vPage, proj);
                    float2 qMin = max(ndcMin, bounds.xy);
                    float2 qMax = min(ndcMax, bounds.zw);
                    if (qMax.x <= qMin.x || qMax.y <= qMin.y) { continue; }

                    float2 pageExtent = max(bounds.zw - bounds.xy, float2(1e-6, 1e-6));
                    float2 uvMin = saturate((qMin - bounds.xy) / pageExtent);
                    float2 uvMax = saturate((qMax - bounds.xy) / pageExtent);
                    uint uMinQ = uint(clamp(floor(uvMin.x * 65535.0), 0.0, 65535.0));
                    uint vMinQ = uint(clamp(floor(uvMin.y * 65535.0), 0.0, 65535.0));
                    uint uMaxQ = uint(clamp(ceil(uvMax.x * 65535.0), 0.0, 65535.0));
                    uint vMaxQ = uint(clamp(ceil(uvMax.y * 65535.0), 0.0, 65535.0));

                    uint slot = 0u;
                    InterlockedAdd(drawIndirect[0].x, 1u, slot);
                    if (slot < gPush.workQuadCapacity) {
                        StreamVoxelVSMQuad q;
                        q.voxelInstanceIndex = encodedInstIdx;
                        q.brickIndex = brickIdx;
                        q.clusterIndex = clusterIndex;
                        q.packedProjPhys = (entry.x & 0x00ffffffu) | ((level & 0xffu) << 24u);
                        q.virtualPage = vPage;
                        q.packedPageUVMin = uMinQ | (vMinQ << 16u);
                        q.packedPageUVMax = uMaxQ | (vMaxQ << 16u);
                        q.reserved0 = 0u;
                        workQuads[slot] = q;
                    } else {
                        InterlockedAdd(drawIndirect[1].x, 1u);
                    }
                }
            }
        }
    }
}

void emitVSMVoxelInstanceQuads(
    uint encodedInstIdx,
    StreamVoxelInstance inst,
    uint lane,
    StructuredBuffer<StreamVoxelCluster> clusters,
    StructuredBuffer<StreamVoxelBrick> bricks,
    StructuredBuffer<VirtualShadowMapProjection> projections,
    StructuredBuffer<uint4> pages,
    RWStructuredBuffer<StreamVoxelVSMQuad> workQuads,
    RWStructuredBuffer<uint4> drawIndirect)
{
    if (lane == 0u) {
        sFineLevelMask = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    bool active = (inst.flags & kStreamVoxelInstFlagVisible) != 0u && inst.clusterIndex < gPush.clusterCount;
    StreamVoxelCluster cluster = active ? clusters[inst.clusterIndex] : (StreamVoxelCluster)0;
    active = active && cluster.brickCount > 0u && cluster.voxelSize > 0.0;

    float3 w0 = float3(inst.currWorld0[0], inst.currWorld0[1], inst.currWorld0[2]);
    float3 w1 = float3(inst.currWorld1[0], inst.currWorld1[1], inst.currWorld1[2]);
    float3 w2 = float3(inst.currWorld2[0], inst.currWorld2[1], inst.currWorld2[2]);
    float3 w3 = float3(inst.currWorld3[0], inst.currWorld3[1], inst.currWorld3[2]);

    uint totalLevels = min(gPush.clipmapCount + 1u, 32u);
    if (active && lane < totalLevels) {
        float3 localCenter = float3(cluster.boundsCenterX, cluster.boundsCenterY, cluster.boundsCenterZ);
        float3 worldCenter = w0 * localCenter.x + w1 * localCenter.y + w2 * localCenter.z + w3;
        float maxScale = max(max(length(w0), length(w1)), max(length(w2), 1e-4));
        float worldRadius = max(cluster.boundsRadius, cluster.voxelSize * 2.0) * maxScale + cluster.voxelSize * maxScale;
        if (levelHasAnyDirtyPage(lane, worldCenter - worldRadius, worldCenter + worldRadius, projections[lane], pages)) {
            InterlockedOr(sFineLevelMask, 1u << lane);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (!active || sFineLevelMask == 0u) { return; }
    emitVSMClusterBricksForLevels(
        encodedInstIdx, inst.clusterIndex, sFineLevelMask, w0, w1, w2, w3, lane,
        clusters, bricks, projections, pages, workQuads, drawIndirect);
}

void emitVSMAssemblyVoxelQuads(
    uint asmInstIdx,
    StreamAssemblyInstance asmInst,
    uint lane,
    StructuredBuffer<StreamAssemblyDescriptor> assemblies,
    StructuredBuffer<StreamVoxelCluster> clusters,
    StructuredBuffer<StreamVoxelBrick> bricks,
    StructuredBuffer<VirtualShadowMapProjection> projections,
    StructuredBuffer<uint4> pages,
    RWStructuredBuffer<StreamVoxelVSMQuad> workQuads,
    RWStructuredBuffer<uint4> drawIndirect)
{
    if (lane == 0u) {
        sFineLevelMask = 0u;
        sUfarLevelMask = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    bool active = (asmInst.flags & 1u) != 0u && asmInst.assemblyIndex < gPush.assemblyCount;
    StreamAssemblyDescriptor desc = active ? assemblies[asmInst.assemblyIndex] : (StreamAssemblyDescriptor)0;
    uint fineIdx = active ? desc.voxelClusterIndex : kStreamVoxelInvalidIndex;
    uint ufarIdx = active ? desc.ultraFarVoxelClusterIndex : kStreamVoxelInvalidIndex;
    bool hasFine = fineIdx < gPush.clusterCount;
    bool hasUfar = ufarIdx < gPush.clusterCount;
    active = active && (hasFine || hasUfar);

    float3 w0 = float3(asmInst.currWorld0[0], asmInst.currWorld0[1], asmInst.currWorld0[2]);
    float3 w1 = float3(asmInst.currWorld1[0], asmInst.currWorld1[1], asmInst.currWorld1[2]);
    float3 w2 = float3(asmInst.currWorld2[0], asmInst.currWorld2[1], asmInst.currWorld2[2]);
    float3 w3 = float3(asmInst.currWorld3[0], asmInst.currWorld3[1], asmInst.currWorld3[2]);
    float maxScale = max(max(length(w0), length(w1)), max(length(w2), 1e-4));

    uint totalLevels = min(gPush.clipmapCount + 1u, 32u);
    if (active && lane < totalLevels) {
        float ufarVoxelSize = hasUfar ? clusters[ufarIdx].voxelSize * maxScale : 0.0;
        float fineVoxelSize = hasFine ? clusters[fineIdx].voxelSize * maxScale : ufarVoxelSize;
        float pad = max(ufarVoxelSize, fineVoxelSize) * 1.5;
        float3 localCenter = float3(desc.boundsCenterX, desc.boundsCenterY, desc.boundsCenterZ);
        float3 worldCenter = w0 * localCenter.x + w1 * localCenter.y + w2 * localCenter.z + w3;
        float worldRadius = max(desc.boundsRadius, 0.25) * maxScale + pad;

        VirtualShadowMapProjection proj = projections[lane];
        bool isCoarse = proj.page.w != 0u;
        bool perspective = proj.metric.w > 0.5;
        // Skip sub-half-texel orthographic casters (e.g. 1-2m shrubs on coarse clipmaps or
        // trees on a 50m/texel scene-wide coarse page) before emitting hundreds of voxel quads.
        bool subTexelOrtho = !perspective && (worldRadius * 2.0 < proj.metric.y * 0.5);
        if (!subTexelOrtho && levelHasAnyDirtyPage(lane, worldCenter - worldRadius, worldCenter + worldRadius, proj, pages)) {
            bool useUfar = hasUfar && (!hasFine || isCoarse ||
                (!perspective && proj.metric.y >= ufarVoxelSize * 0.45));
            if (useUfar) {
                InterlockedOr(sUfarLevelMask, 1u << lane);
            } else {
                InterlockedOr(sFineLevelMask, 1u << lane);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (!active || (sFineLevelMask | sUfarLevelMask) == 0u) { return; }

    uint encodedInstIdx = asmInstIdx | kStreamVoxelAssemblyInstBit;
    if (sFineLevelMask != 0u && hasFine) {
        emitVSMClusterBricksForLevels(
            encodedInstIdx, fineIdx, sFineLevelMask, w0, w1, w2, w3, lane,
            clusters, bricks, projections, pages, workQuads, drawIndirect);
    }
    if (sUfarLevelMask != 0u && hasUfar) {
        emitVSMClusterBricksForLevels(
            encodedInstIdx, ufarIdx, sUfarLevelMask, w0, w1, w2, w3, lane,
            clusters, bricks, projections, pages, workQuads, drawIndirect);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void vsmVoxelBuildWorkMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex)
{
    let drawIndirect = resolveUniform(ResourceHandle<RWStructuredBuffer<uint4>>(gPush.drawIndirectBuffer));

    if (gPush.phase == 0u) {
        if (groupID.x == 0u && lane == 0u) {
            drawIndirect[0] = uint4(0u, 1u, 1u, 0u); // VkDrawMeshTasksIndirectCommandEXT {groupCountX, 1, 1}, .w = clampedQuads
            drawIndirect[1] = uint4(0u, 0u, 0u, 0u); // .x = overflow, .y = rawCount
        }
        return;
    }

    if (gPush.phase == 3u) {
        if (groupID.x == 0u && lane == 0u) {
            uint rawCount = drawIndirect[0].x;
            uint maxQuads = min(gPush.workQuadCapacity, 65535u * kVSMVoxelQuadsPerWorkgroup);
            uint clampedQuads = min(rawCount, maxQuads);
            drawIndirect[0].x = (clampedQuads + kVSMVoxelQuadsPerWorkgroup - 1u) / kVSMVoxelQuadsPerWorkgroup;
            drawIndirect[0].y = 1u;
            drawIndirect[0].z = 1u;
            drawIndirect[0].w = clampedQuads;
            drawIndirect[1].y = rawCount;
        }
        return;
    }

    uint instIdx = groupID.x + groupID.y * 65535u;
    let pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(gPush.pagesBuffer));
    if (gPush.statisticsBuffer != 0xffffffffu) {
        let stats = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.statisticsBuffer));
        if (stats[16] == 0u) {
            uint coarsePage = gPush.clipmapCount * gPush.virtualPagesPerAxis * gPush.virtualPagesPerAxis;
            bool coarseDirty = coarsePage < gPush.totalPages &&
                ((pages[coarsePage].y & 2u) != 0u) &&
                ((pages[coarsePage].w & gPush.dirtyBitMask) != 0u) &&
                (pages[coarsePage].x < gPush.physicalPageCount);
            if (!coarseDirty) { return; }
        }
    }
    let clusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.clustersBuffer));
    let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(gPush.bricksBuffer));
    let projections = resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjection>>(gPush.projectionsBuffer));
    let workQuads = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelVSMQuad>>(gPush.workQuadsBuffer));

    if (gPush.phase == 1u) {
        if (instIdx >= gPush.staticInstanceCount || gPush.instancesBuffer == 0xffffffffu) { return; }
        let instances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.instancesBuffer));
        emitVSMVoxelInstanceQuads(instIdx, instances[instIdx], lane,
            clusters, bricks, projections, pages, workQuads, drawIndirect);
        return;
    }

    if (gPush.phase == 2u) {
        if (gPush.assemblyInstanceCount > 0u &&
            gPush.assembliesBuffer != 0xffffffffu &&
            gPush.assemblyInstancesBuffer != 0xffffffffu) {
            if (instIdx >= gPush.assemblyInstanceCount) { return; }
            let assemblies = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyDescriptor>>(gPush.assembliesBuffer));
            let assemblyInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyInstance>>(gPush.assemblyInstancesBuffer));
            emitVSMAssemblyVoxelQuads(instIdx, assemblyInstances[instIdx], lane,
                assemblies, clusters, bricks, projections, pages, workQuads, drawIndirect);
            return;
        }
        if (gPush.voxelStatsBuffer == 0xffffffffu || gPush.dynamicInstancesBuffer == 0xffffffffu) { return; }
        let stats = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelRasterStats>>(gPush.voxelStatsBuffer));
        uint dynamicCount = min(stats[0].assemblyVoxelProxies, gPush.dynamicInstanceCapacity);
        if (instIdx >= dynamicCount) { return; }
        let dynamicInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.dynamicInstancesBuffer));
        emitVSMVoxelInstanceQuads(instIdx | kStreamVoxelDynamicInstBit, dynamicInstances[instIdx], lane,
            clusters, bricks, projections, pages, workQuads, drawIndirect);
    }
}

struct VSMVoxelMeshVertex
{
    float4 position : SV_Position;
    float4 nearLocalH : TEXCOORD0;
    float4 farLocalH : TEXCOORD1;
    nointerpolation uint brickIndex : TEXCOORD2;
};

#if VSM_SHARED_PHYSICAL_POOL
struct VSMVoxelMeshPrimitive
{
    uint layer : SV_RenderTargetArrayIndex;
};
#endif

groupshared float4x4 sFallbackInvM[16];
groupshared float3   sFallbackInvR0[16];
groupshared float3   sFallbackInvR1[16];
groupshared float3   sFallbackInvR2[16];
groupshared uint     sFallbackValid[16];

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void vsmVoxelShadowMeshMain(
    uint3 groupID : SV_GroupID,
    uint lane : SV_GroupIndex,
    out vertices VSMVoxelMeshVertex vertices[64],
    out indices uint3 triangles[32]
#if VSM_SHARED_PHYSICAL_POOL
    , out primitives VSMVoxelMeshPrimitive primitives[32]
#endif
)
{
    let drawIndirect = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(gPush.drawIndirectBuffer));
    uint totalQuads = min(drawIndirect[0].w, gPush.workQuadCapacity);
    uint groupBase = groupID.x * kVSMVoxelQuadsPerWorkgroup;
    uint activeQuads = groupBase < totalQuads ? min(kVSMVoxelQuadsPerWorkgroup, totalQuads - groupBase) : 0u;
    SetMeshOutputCounts(activeQuads * 4u, activeQuads * 2u);

    uint localQuad = lane >> 2u;
    uint corner = lane & 3u;
    bool laneActive = localQuad < activeQuads;

    StreamVoxelVSMQuad q = (StreamVoxelVSMQuad)0;
    VirtualShadowMapProjection proj = (VirtualShadowMapProjection)0;
    StreamVoxelCluster cluster = (StreamVoxelCluster)0;
    DecodedStreamVoxelBrick brick = (DecodedStreamVoxelBrick)0;
    float3 w0 = float3(0.0), w1 = float3(0.0), w2 = float3(0.0), w3 = float3(0.0);
    uint physPage = 0u;

    if (laneActive) {
        uint quadIdx = groupBase + localQuad;
        let workQuads = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelVSMQuad>>(gPush.workQuadsBuffer));
        let projections = resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjection>>(gPush.projectionsBuffer));
        let clusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.clustersBuffer));
        let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(gPush.bricksBuffer));

        q = workQuads[quadIdx];
        physPage = q.packedProjPhys & 0x00ffffffu;
        uint projIdx = q.packedProjPhys >> 24u;
        proj = projections[projIdx];
        cluster = clusters[q.clusterIndex];
        brick = decodeStreamVoxelBrick(bricks[q.brickIndex]);

        bool isDynamic = (q.voxelInstanceIndex & kStreamVoxelDynamicInstBit) != 0u;
        bool isAssembly = (q.voxelInstanceIndex & kStreamVoxelAssemblyInstBit) != 0u;
        uint rawInstIdx = q.voxelInstanceIndex & 0x3fffffffu;
        if (isAssembly) {
            let asmInsts = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyInstance>>(gPush.assemblyInstancesBuffer));
            StreamAssemblyInstance ai = asmInsts[rawInstIdx];
            w0 = float3(ai.currWorld0[0], ai.currWorld0[1], ai.currWorld0[2]);
            w1 = float3(ai.currWorld1[0], ai.currWorld1[1], ai.currWorld1[2]);
            w2 = float3(ai.currWorld2[0], ai.currWorld2[1], ai.currWorld2[2]);
            w3 = float3(ai.currWorld3[0], ai.currWorld3[1], ai.currWorld3[2]);
        } else if (isDynamic) {
            let dynInsts = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.dynamicInstancesBuffer));
            StreamVoxelInstance vi = dynInsts[rawInstIdx];
            w0 = float3(vi.currWorld0[0], vi.currWorld0[1], vi.currWorld0[2]);
            w1 = float3(vi.currWorld1[0], vi.currWorld1[1], vi.currWorld1[2]);
            w2 = float3(vi.currWorld2[0], vi.currWorld2[1], vi.currWorld2[2]);
            w3 = float3(vi.currWorld3[0], vi.currWorld3[1], vi.currWorld3[2]);
        } else {
            let staticInsts = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.instancesBuffer));
            StreamVoxelInstance vi = staticInsts[rawInstIdx];
            w0 = float3(vi.currWorld0[0], vi.currWorld0[1], vi.currWorld0[2]);
            w1 = float3(vi.currWorld1[0], vi.currWorld1[1], vi.currWorld1[2]);
            w2 = float3(vi.currWorld2[0], vi.currWorld2[1], vi.currWorld2[2]);
            w3 = float3(vi.currWorld3[0], vi.currWorld3[1], vi.currWorld3[2]);
        }

        // Hoist 4x4 projection inverse and 3x3 instance basis inverse to 1x per quad (corner 0) instead of 4x.
        if (corner == 0u) {
            float4x4 invM = float4x4(1.0);
            float3 invR0 = float3(1.0, 0.0, 0.0);
            float3 invR1 = float3(0.0, 1.0, 0.0);
            float3 invR2 = float3(0.0, 0.0, 1.0);
            bool ok = invertProjection4x4(proj, invM) && invertVoxelBasis3x3(w0, w1, w2, invR0, invR1, invR2);
            sFallbackInvM[localQuad] = invM;
            sFallbackInvR0[localQuad] = invR0;
            sFallbackInvR1[localQuad] = invR1;
            sFallbackInvR2[localQuad] = invR2;
            sFallbackValid[localQuad] = ok ? 1u : 0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (!laneActive) {
        return;
    }

    float4x4 invM = sFallbackInvM[localQuad];
    float3 invR0 = sFallbackInvR0[localQuad];
    float3 invR1 = sFallbackInvR1[localQuad];
    float3 invR2 = sFallbackInvR2[localQuad];
    bool validTransform = sFallbackValid[localQuad] != 0u;

    float4 pageBounds = vsmVoxelPageBounds(q.virtualPage, proj);
    uint physX = physPage % gPush.physicalPagesX;
    uint physY = physPage / gPush.physicalPagesX;
#if VSM_SHARED_PHYSICAL_POOL
    uint atlasLayer = physY / gPush.physicalPagesY;
    physY = physY % gPush.physicalPagesY;
#endif

    float2 uvMin = float2(float(q.packedPageUVMin & 0xffffu), float(q.packedPageUVMin >> 16u)) * (1.0 / 65535.0);
    float2 uvMax = float2(float(q.packedPageUVMax & 0xffffu), float(q.packedPageUVMax >> 16u)) * (1.0 / 65535.0);
    float2 pageUV = float2(
        (corner & 1u) != 0u ? uvMax.x : uvMin.x,
        (corner >> 1u) != 0u ? uvMax.y : uvMin.y);
    float2 cornerNDC = lerp(pageBounds.xy, pageBounds.zw, pageUV);
    float2 atlasNDC = (float2(float(physX), float(physY)) + pageUV) *
        (2.0 / float2(float(gPush.physicalPagesX), float(gPush.physicalPagesY))) - 1.0;

    float4 nearLocalH = float4(0.0, 0.0, 0.0, 0.0);
    float4 farLocalH = float4(0.0, 0.0, 0.0, 0.0);
    if (validTransform) {
        float4 nearH = mul(invM, float4(cornerNDC.x, cornerNDC.y, 1.0, 1.0));
        float4 farH  = mul(invM, float4(cornerNDC.x, cornerNDC.y, 0.0, 1.0));
        float rcpVoxelSize = 1.0 / max(cluster.voxelSize, 1e-6);
        float3 startPos = float3(brick.startPos);
        float3 nearRel = nearH.xyz - w3 * nearH.w;
        float3 farRel  = farH.xyz  - w3 * farH.w;
        float3 nearBrick = float3(dot(invR0, nearRel), dot(invR1, nearRel), dot(invR2, nearRel)) * rcpVoxelSize - startPos * nearH.w;
        float3 farBrick  = float3(dot(invR0, farRel),  dot(invR1, farRel),  dot(invR2, farRel))  * rcpVoxelSize - startPos * farH.w;
        nearLocalH = float4(nearBrick, nearH.w);
        farLocalH  = float4(farBrick,  farH.w);
    }

    vertices[lane].position = validTransform ? float4(atlasNDC, 0.5, 1.0) : float4(2.0, 2.0, 0.0, 1.0);
    vertices[lane].nearLocalH = nearLocalH;
    vertices[lane].farLocalH = farLocalH;
    vertices[lane].brickIndex = q.brickIndex;

    if (corner < 2u) {
        uint triIdx = localQuad * 2u + corner;
        uint vBase = localQuad * 4u;
        triangles[triIdx] = corner == 0u
            ? uint3(vBase + 0u, vBase + 2u, vBase + 1u)
            : uint3(vBase + 1u, vBase + 2u, vBase + 3u);
#if VSM_SHARED_PHYSICAL_POOL
        primitives[triIdx].layer = atlasLayer;
#endif
    }
}

[shader("fragment")]
float vsmVoxelShadowFragMain(VSMVoxelMeshVertex input) : SV_Depth
{
    float nw = input.nearLocalH.w;
    float fw = input.farLocalH.w;
    if (abs(nw) < 1e-7 || abs(fw) < 1e-7) { discard; }

    float3 roLocal = input.nearLocalH.xyz / nw;
    float3 farLocal = input.farLocalH.xyz / fw;
    float3 raySpan = farLocal - roLocal;
    float rdLen = length(raySpan);
    if (rdLen < 1e-6) { discard; }
    float3 rdUnit = raySpan / rdLen;

    let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(gPush.bricksBuffer));
    DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(bricks[input.brickIndex]);

    // Shift origin to brick entry so DDA traversal keeps full float32 precision even across 2+ km shadow ranges.
    const float eps = 1e-7;
    float3 safeDir = float3(
        abs(rdUnit.x) < eps ? (rdUnit.x >= 0.0 ? eps : -eps) : rdUnit.x,
        abs(rdUnit.y) < eps ? (rdUnit.y >= 0.0 ? eps : -eps) : rdUnit.y,
        abs(rdUnit.z) < eps ? (rdUnit.z >= 0.0 ? eps : -eps) : rdUnit.z);
    float3 invDir = 1.0 / safeDir;
    float3 t0 = (float3(0.0) - roLocal) * invDir;
    float3 t1 = (float3(brick.brickMax) - roLocal) * invDir;
    float3 tMin3 = min(t0, t1);
    float3 tMax3 = max(t0, t1);
    float tBoxEnter = max(max(tMin3.x, tMin3.y), tMin3.z);
    float tBoxExit  = min(min(tMax3.x, tMax3.y), tMax3.z);
    if (tBoxExit <= max(tBoxEnter, 0.0) || tBoxEnter >= rdLen) { discard; }

    float tStart = max(tBoxEnter - 0.01, 0.0);
    float3 roNear = roLocal + rdUnit * tStart;
    float tRemain = rdLen - tStart;

    uint hitVoxel = 0u;
    float localHitT = 0.0;
    if (!streamVoxelTraceBrickDDARange(roNear, rdUnit, brick.reverseBrickBits, brick.brickMax, 0.0, tRemain, hitVoxel, localHitT)) {
        discard;
    }

    // Push shadow depth past the hit voxel's conservative front cell (~1.25 voxel units
    // along the light ray) so sunlit outer foliage cards and primary voxels do not self-shadow
    // against their own voxel proxy while preserving crisp canopy-to-ground shadows.
    float biasedHitT = min(tStart + localHitT + 1.25, rdLen);
    float u = saturate(biasedHitT / rdLen);
    float num = (1.0 - u) * fw;
    float den = num + u * nw;
    if (abs(den) < 1e-7) { discard; }
    return saturate(num / den);
}

// ============================================================================
// Compute Software Voxel Brick DDA Rasterizer for VSM (Dual-Wave32/CTA)
// ============================================================================
// Replaces HW Mesh+Fragment 2x2 quad rasterization for distant 1-2 px tree bricks
// with a 4-stage compute SW DDA pipeline + indirect D32 merge:
// 1. vsmVoxelSwBuildMain (Phases 0-3):
//    - Preserves stats[16]==0 zero-dirty early-out, dirty-page-hierarchy bounds,
//      152^3/48^3 auto-tier selection, and sub-half-texel ortho culling.
//    - Precomputes 3x3 inverse basis ONCE per active instance and analytic ortho
//      ray basis ONCE per active (instance, tier, level) — zero invertProjection4x4!
//    - Projects tight occupied bounds [occMin, occMax] with exact pixel-center coverage
//      into 16 B compact bins: Bin 1x1 (single-texel) & Bin Multi (<=16x16 tiles).
//    - Compacts touched physical pages into a dense list and emits all 4 indirect args
//      (0 WGs on clean warm frames).
// 2. vsmVoxelSwClearMain: clears atomic uint32 swDepth ONLY for touched physical pages.
// 3. vsmVoxelSwRaster1x1Main & vsmVoxelSwRasterMultiMain (concurrent InterlockedMax):
//    - 1x1: 1 thread/brick with pre-DDA Early-Z + 1x1x1 single-voxel fast path.
//    - Multi: Dual-Wave32/CTA (2 independent Wave32s, 32 bricks/wave) brick-to-pixel
//      work redistribution via LDS ring queue + pre-queue Early-Z + single-copy DDA.
// 4. vsmVoxelSwMergeMeshMain / FragMain: inside beginRendering D32Sfloat pass
//    (CompareOp::GreaterEqual), merges ONLY touched physical pages into the atlas.

struct StreamVoxelVSMSwPush
{
    uint clustersBuffer;
    uint bricksBuffer;
    uint instancesBuffer;
    uint dynamicInstancesBuffer;
    uint voxelStatsBuffer;
    uint assembliesBuffer;
    uint assemblyInstancesBuffer;
    uint projectionsBuffer;
    uint pagesBuffer;
    uint statisticsBuffer;
    uint ownersBuffer;
    uint pageHierarchyOffset;
    uint pageHierarchyLevelWords;
    uint swDepthBuffer;
    uint swBin1x1Buffer;
    uint swBinMultiBuffer;
    uint swViewBasesBuffer;
    uint swTouchedPagesBuffer;
    uint swIndirectBuffer;
    uint clusterCount;
    uint brickCount;
    uint staticInstanceCount;
    uint dynamicInstanceCapacity;
    uint assemblyCount;
    uint assemblyInstanceCount;
    uint totalPages;
    // [0..7] clipmapCount, [8..15] virtualPagesPerAxis, [16..23] pageSize,
    // [24..27] dirtyBitMask, [28..30] phase, [31] sharedPhysicalPool
    uint packedConfig;
    // [0..15] physicalPagesX, [16..31] physicalPagesY
    uint packedPhysGrid;
    uint physicalPageCount;
    uint bin1x1Capacity;
    uint binMultiCapacity;
    uint viewBasisCapacity;
};

struct StreamVoxelVSMViewBasis
{
    // Ortho:  vec0 = (roOriginBase, rdLen), vec1 = (rdUnit, tShiftVoxel),
    //         vec2 = (dRoDx, asfloat(baseVtx)), vec3 = (dRoDy, asfloat(baseVty))
    // Persp:  vec0 = (invR0_s, w3.x), vec1 = (invR1_s, w3.y),
    //         vec2 = (invR2_s, w3.z), vec3 = (0, 0, 0, 1)
    float4 vec0;
    float4 vec1;
    float4 vec2;
    float4 vec3;
};

struct StreamVoxelVSMBrickWork
{
    // w0: [0..23] brickIndex, [24..30] lxMin, [31] isPerspective
    // w1: [0..16] basisIndex, [17..23] lyMin, [24..27] rectW-1, [28..31] rectH-1
    // w2: [0..13] physPage, [14..20] pageX, [21..27] pageY, [28..31] level
    // w3: conservative reversed-Z maxDepthUint
    uint w0;
    uint w1;
    uint w2;
    uint w3;
};

[ForceInline] uint swClipmapCount(StreamVoxelVSMSwPush p) { return p.packedConfig & 0xffu; }
[ForceInline] uint swVirtualPagesPerAxis(StreamVoxelVSMSwPush p) { return (p.packedConfig >> 8u) & 0xffu; }
[ForceInline] uint swPageSize(StreamVoxelVSMSwPush p) { return (p.packedConfig >> 16u) & 0xffu; }
[ForceInline] uint swDirtyBitMask(StreamVoxelVSMSwPush p) { return (p.packedConfig >> 24u) & 0xfu; }
[ForceInline] uint swPhase(StreamVoxelVSMSwPush p) { return (p.packedConfig >> 28u) & 0x7u; }
[ForceInline] uint swPhysicalPagesX(StreamVoxelVSMSwPush p) { return p.packedPhysGrid & 0xffffu; }
[ForceInline] uint swPhysicalPagesY(StreamVoxelVSMSwPush p) { return p.packedPhysGrid >> 16u; }

uint vsmVoxelSwSubgroupId()
{
    return spirv_asm {
        OpCapability GroupNonUniform;
        result:$$uint = OpLoad builtin(SubgroupId:uint);
    };
}

void vsmVoxelSwSubgroupBarrier()
{
    // Scope::Subgroup (3), MemorySemantics::AcquireRelease | WorkgroupMemory (0x108).
    spirv_asm {
        OpControlBarrier $(3u) $(3u) $(0x108u);
    };
}

bool swDirtyLevelBounds(StreamVoxelVSMSwPush swPush, uint level, out uint2 dirtyLow, out uint2 dirtyHigh)
{
    dirtyLow = uint2(0u, 0u);
    dirtyHigh = uint2(0xffffffffu, 0xffffffffu);
    if (level >= swClipmapCount(swPush)) { return true; }
    if (swPush.statisticsBuffer != 0xffffffffu) {
        let stats = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(swPush.statisticsBuffer));
        if (stats[16] == 0u) { return false; }
    }
    if (swPush.ownersBuffer != 0xffffffffu && swPush.pageHierarchyLevelWords > 0u) {
        let owners = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(swPush.ownersBuffer));
        uint hBase = swPush.pageHierarchyOffset + level * swPush.pageHierarchyLevelWords;
        dirtyLow = uint2(owners[hBase], owners[hBase + 1u]);
        dirtyHigh = uint2(owners[hBase + 2u], owners[hBase + 3u]);
        if (any(dirtyLow > dirtyHigh)) { return false; }
    }
    return true;
}

bool swProjectWorldAabbToVSM(
    StreamVoxelVSMSwPush swPush,
    float3 bMin,
    float3 bMax,
    VirtualShadowMapProjection proj,
    out float2 outNdcMin,
    out float2 outNdcMax)
{
    outNdcMin = float2(1e9, 1e9);
    outNdcMax = float2(-1e9, -1e9);
    uint pagesPerAxis = proj.page.y;
    if (pagesPerAxis == 0u) { return false; }

    bool perspective = proj.metric.w > 0.5;
    float zMin = 1e9;
    float zMax = -1e9;
    float wMin = 1e9;
    float wMax = -1e9;

    [unroll]
    for (uint c = 0u; c < 8u; ++c) {
        float3 wp = float3(
            (c & 1u) != 0u ? bMax.x : bMin.x,
            (c & 2u) != 0u ? bMax.y : bMin.y,
            (c & 4u) != 0u ? bMax.z : bMin.z);
        float4 clip = virtualShadowMapProjectClip(wp, proj);
        float2 xy = clip.xy;
        float z = clip.z;
        if (perspective) {
            wMin = min(wMin, clip.w);
            wMax = max(wMax, clip.w);
            float safeW = max(clip.w, max(proj.originNear.w, 1e-4));
            xy /= safeW;
            z /= safeW;
        }
        outNdcMin = min(outNdcMin, xy);
        outNdcMax = max(outNdcMax, xy);
        zMin = min(zMin, z);
        zMax = max(zMax, z);
    }

    if (perspective) {
        if (wMax <= proj.originNear.w) { return false; }
        if (wMin <= proj.originNear.w) {
            outNdcMin = float2(-1.0, -1.0);
            outNdcMax = float2(1.0, 1.0);
        }
    }
    if (any(outNdcMax < -1.0) || any(outNdcMin > 1.0) || zMax < 0.0 || zMin > 1.0) {
        return false;
    }

    float texelNdc = 2.0 / float(max(pagesPerAxis * swPageSize(swPush), 1u));
    outNdcMin = clamp(outNdcMin - texelNdc, -1.0, 1.0);
    outNdcMax = clamp(outNdcMax + texelNdc, -1.0, 1.0);
    return true;
}

bool swLevelHasAnyDirtyPage(
    StreamVoxelVSMSwPush swPush,
    uint level,
    float3 worldMin,
    float3 worldMax,
    VirtualShadowMapProjection proj,
    StructuredBuffer<uint4> pages)
{
    uint2 dirtyLow, dirtyHigh;
    if (!swDirtyLevelBounds(swPush, level, dirtyLow, dirtyHigh)) {
        return false;
    }
    float2 ndcMin, ndcMax;
    if (!swProjectWorldAabbToVSM(swPush, worldMin, worldMax, proj, ndcMin, ndcMax)) {
        return false;
    }
    uint pagesPerAxis = proj.page.y;
    float2 pageFMin = (ndcMin * 0.5 + 0.5) * float(pagesPerAxis);
    float2 pageFMax = (ndcMax * 0.5 + 0.5) * float(pagesPerAxis);
    uint2 pMin = uint2(clamp(floor(pageFMin), 0.0, float(pagesPerAxis - 1u)));
    uint2 pMax = uint2(clamp(floor(pageFMax), 0.0, float(pagesPerAxis - 1u)));
    pMin = max(pMin, dirtyLow);
    pMax = min(pMax, dirtyHigh);
    if (any(pMin > pMax)) { return false; }

    uint dirtyMask = swDirtyBitMask(swPush);
    for (uint py = pMin.y; py <= pMax.y; ++py) {
        for (uint px = pMin.x; px <= pMax.x; ++px) {
            uint vPage = proj.page.x + py * pagesPerAxis + px;
            if (vPage >= swPush.totalPages) { continue; }
            uint4 entry = pages[vPage];
            if ((entry.y & 2u) != 0u && (entry.w & dirtyMask) != 0u &&
                entry.x < swPush.physicalPageCount) {
                return true;
            }
        }
    }
    return false;
}

// Per-workgroup shared state for vsmVoxelSwBuildMain (64 threads/instance).
groupshared uint   sSwFineLevelMask;
groupshared uint   sSwUfarLevelMask;
groupshared uint   sSwTouchedTotal;
groupshared uint   sSwInstValid;
groupshared float3 sSwInvR0;
groupshared float3 sSwInvR1;
groupshared float3 sSwInvR2;
groupshared uint   sSwLevelBasisIdx;
groupshared uint   sSwLevelActive;
groupshared uint2  sSwLevelDirtyLow;
groupshared uint2  sSwLevelDirtyHigh;
groupshared float3 sSwClipOrigin;
groupshared float3 sSwClipAxisX;
groupshared float3 sSwClipAxisY;
groupshared float3 sSwClipAxisZ;

void swEmitClusterBricksForLevels(
    StreamVoxelVSMSwPush swPush,
    uint clusterIndex,
    uint levelMask,
    float3 w0,
    float3 w1,
    float3 w2,
    float3 w3,
    float3 worldCenter,
    float worldRadius,
    float maxScale,
    uint lane,
    StructuredBuffer<StreamVoxelCluster> clusters,
    StructuredBuffer<StreamVoxelBrick> bricks,
    StructuredBuffer<VirtualShadowMapProjection> projections,
    StructuredBuffer<uint4> pages,
    RWStructuredBuffer<StreamVoxelVSMBrickWork> bin1x1,
    RWStructuredBuffer<StreamVoxelVSMBrickWork> binMulti,
    RWStructuredBuffer<StreamVoxelVSMViewBasis> viewBases,
    RWStructuredBuffer<uint> touchedPages,
    RWStructuredBuffer<uint> swIndirect)
{
    if (levelMask == 0u || clusterIndex >= swPush.clusterCount) { return; }
    StreamVoxelCluster cluster = clusters[clusterIndex];
    if (cluster.brickCount == 0u || cluster.voxelSize <= 0.0) { return; }
    float voxelSize = cluster.voxelSize;
    float rcpVoxelSize = 1.0 / max(voxelSize, 1e-6);
    float3 invR0s = sSwInvR0 * rcpVoxelSize;
    float3 invR1s = sSwInvR1 * rcpVoxelSize;
    float3 invR2s = sSwInvR2 * rcpVoxelSize;
    uint pageSize = swPageSize(swPush);
    uint dirtyMask = swDirtyBitMask(swPush);

    uint mask = levelMask;
    while (mask != 0u) {
        uint level = firstbitlow(mask);
        mask &= mask - 1u;

        VirtualShadowMapProjection proj = projections[level];
        uint pagesPerAxis = proj.page.y;
        bool perspective = proj.metric.w > 0.5;

        // Lane 0 prepares the per-(instance, tier, level) ray basis & affine clip basis ONCE.
        if (lane == 0u) {
            uint2 dLow = uint2(0u, 0u);
            uint2 dHigh = uint2(0u, 0u);
            bool levelOk = pagesPerAxis > 0u && swDirtyLevelBounds(swPush, level, dLow, dHigh);
            sSwLevelDirtyLow = dLow;
            sSwLevelDirtyHigh = dHigh;
            sSwLevelActive = 0u;
            sSwLevelBasisIdx = 0xffffffffu;

            if (levelOk) {
                uint basisIdx = 0u;
                InterlockedAdd(swIndirect[18], 1u, basisIdx);
                if (basisIdx < swPush.viewBasisCapacity && basisIdx < (1u << 17u)) {
                    StreamVoxelVSMViewBasis vb;
                    if (!perspective) {
                        float extent = proj.metric.x;
                        float3 xAxis = proj.rowX.xyz * extent;
                        float3 yAxis = proj.rowY.xyz * extent;
                        float rowZLen = length(proj.rowZ.xyz);
                        float depthRange = 1.0 / max(rowZLen, 1e-12);
                        float3 negZ = proj.rowZ.xyz * depthRange;
                        float3 fwdZ = -negZ;
                        float res = float(pagesPerAxis * pageSize);
                        float worldTexelSize = (2.0 * extent) / res;

                        float2 centerNDC = float2(
                            dot(proj.rowX, float4(worldCenter, 1.0)),
                            dot(proj.rowY, float4(worldCenter, 1.0)));
                        int baseVtx = clamp(int(floor((centerNDC.x * 0.5 + 0.5) * res)), 0, int(res) - 1);
                        int baseVty = clamp(int(floor((centerNDC.y * 0.5 + 0.5) * res)), 0, int(res) - 1);
                        float2 baseNDC = (float2(float(baseVtx), float(baseVty)) + 0.5) * (2.0 / res) - 1.0;

                        float3 pNearBase = xAxis * ((baseNDC.x - proj.rowX.w) * extent)
                                         + yAxis * ((baseNDC.y - proj.rowY.w) * extent)
                                         + negZ  * ((1.0 - proj.rowZ.w) * depthRange);
                        float distAlongFwd = dot(worldCenter - pNearBase, fwdZ);
                        float worldShift = clamp(
                            distAlongFwd - worldRadius - voxelSize * maxScale * 4.0,
                            0.0, depthRange * 0.999);
                        float3 pShiftedBase = pNearBase + fwdZ * worldShift;

                        float3 relBase = pShiftedBase - w3;
                        float3 roOriginBase = float3(
                            dot(invR0s, relBase),
                            dot(invR1s, relBase),
                            dot(invR2s, relBase));
                        float3 worldRaySpan = fwdZ * depthRange;
                        float3 voxelRaySpan = float3(
                            dot(invR0s, worldRaySpan),
                            dot(invR1s, worldRaySpan),
                            dot(invR2s, worldRaySpan));
                        float rdLen = length(voxelRaySpan);
                        float3 rdUnit = voxelRaySpan / max(rdLen, 1e-6);
                        float tShiftVoxel = (worldShift / depthRange) * rdLen;
                        float3 worldStepX = xAxis * worldTexelSize;
                        float3 worldStepY = yAxis * worldTexelSize;
                        float3 dRoDx = float3(
                            dot(invR0s, worldStepX),
                            dot(invR1s, worldStepX),
                            dot(invR2s, worldStepX));
                        float3 dRoDy = float3(
                            dot(invR0s, worldStepY),
                            dot(invR1s, worldStepY),
                            dot(invR2s, worldStepY));

                        vb.vec0 = float4(roOriginBase, rdLen);
                        vb.vec1 = float4(rdUnit, tShiftVoxel);
                        vb.vec2 = float4(dRoDx, asfloat(baseVtx));
                        vb.vec3 = float4(dRoDy, asfloat(baseVty));

                        float3 ax0 = w0 * voxelSize;
                        float3 ax1 = w1 * voxelSize;
                        float3 ax2 = w2 * voxelSize;
                        sSwClipOrigin = float3(
                            dot(proj.rowX, float4(w3, 1.0)),
                            dot(proj.rowY, float4(w3, 1.0)),
                            dot(proj.rowZ, float4(w3, 1.0)));
                        sSwClipAxisX = float3(
                            dot(proj.rowX.xyz, ax0),
                            dot(proj.rowY.xyz, ax0),
                            dot(proj.rowZ.xyz, ax0));
                        sSwClipAxisY = float3(
                            dot(proj.rowX.xyz, ax1),
                            dot(proj.rowY.xyz, ax1),
                            dot(proj.rowZ.xyz, ax1));
                        sSwClipAxisZ = float3(
                            dot(proj.rowX.xyz, ax2),
                            dot(proj.rowY.xyz, ax2),
                            dot(proj.rowZ.xyz, ax2));
                        sSwLevelActive = (rdLen > 1e-6) ? 1u : 0u;
                    } else {
                        vb.vec0 = float4(invR0s, w3.x);
                        vb.vec1 = float4(invR1s, w3.y);
                        vb.vec2 = float4(invR2s, w3.z);
                        vb.vec3 = float4(0.0, 0.0, 0.0, 1.0);
                        sSwLevelActive = 1u;
                    }
                    if (sSwLevelActive != 0u) {
                        viewBases[basisIdx] = vb;
                        sSwLevelBasisIdx = basisIdx;
                    }
                } else {
                    InterlockedAdd(swIndirect[19], 1u);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (sSwLevelActive == 0u || sSwLevelBasisIdx == 0xffffffffu) { continue; }
        uint basisIdx = sSwLevelBasisIdx;
        uint2 dirtyLow = sSwLevelDirtyLow;
        uint2 dirtyHigh = sSwLevelDirtyHigh;
        float3 clipOrigin = sSwClipOrigin;
        float3 clipAxisX = sSwClipAxisX;
        float3 clipAxisY = sSwClipAxisY;
        float3 clipAxisZ = sSwClipAxisZ;
        uint resU = pagesPerAxis * pageSize;
        float resF = float(resU);
        int maxTexelI = int(resU) - 1;
        uint perspBit = perspective ? 0x80000000u : 0u;

        // Uniform trip count across all 64 lanes so wave-coalesced allocations stay converged.
        for (uint brickBase = 0u; brickBase < cluster.brickCount; brickBase += 64u) {
            uint localBrick = brickBase + lane;
            uint brickIdx = cluster.brickOffset + localBrick;

            bool brickActive = false;
            int2 tMin = int2(0, 0);
            int2 tMax = int2(-1, -1);
            uint2 pMin = uint2(1u, 1u);
            uint2 pMax = uint2(0u, 0u);
            uint maxDepthUint = 0u;

            if (localBrick < cluster.brickCount && brickIdx < swPush.brickCount) {
                StreamVoxelBrick rawBrick = bricks[brickIdx];
                if ((rawBrick.reverseBrickBitsLo | rawBrick.reverseBrickBitsHi) != 0u) {
                    DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(rawBrick);
                    uint3 occMin, occMax;
                    streamVoxelOccupiedBounds(brick.reverseBrickBits, occMin, occMax);

                    float2 ndcMin, ndcMax;
                    float zMin, zMax;
                    bool inFrustum = false;
                    bool straddlesNear = false;

                    if (!perspective) {
                        float3 halfExt = float3(occMax - occMin) * 0.5;
                        float3 center = float3(brick.startPos + int3(occMin)) + halfExt;
                        float3 centerClip = clipOrigin + clipAxisX * center.x + clipAxisY * center.y + clipAxisZ * center.z;
                        float3 deltaClip = abs(halfExt.x * clipAxisX) + abs(halfExt.y * clipAxisY) + abs(halfExt.z * clipAxisZ);
                        ndcMin = centerClip.xy - deltaClip.xy;
                        ndcMax = centerClip.xy + deltaClip.xy;
                        zMin = centerClip.z - deltaClip.z;
                        zMax = centerClip.z + deltaClip.z;
                        inFrustum = !any(ndcMax < -1.0) && !any(ndcMin > 1.0) && zMax >= 0.0 && zMin <= 1.0;
                    } else {
                        float3 bMinLocal = float3(brick.startPos + int3(occMin)) * voxelSize;
                        float3 bMaxLocal = float3(brick.startPos + int3(occMax)) * voxelSize;
                        ndcMin = float2(1e9, 1e9);
                        ndcMax = float2(-1e9, -1e9);
                        zMin = 1e9;
                        zMax = -1e9;
                        float wMin = 1e9;
                        float wMax = -1e9;
                        [unroll]
                        for (uint c = 0u; c < 8u; ++c) {
                            float3 lp = float3(
                                (c & 1u) != 0u ? bMaxLocal.x : bMinLocal.x,
                                (c & 2u) != 0u ? bMaxLocal.y : bMinLocal.y,
                                (c & 4u) != 0u ? bMaxLocal.z : bMinLocal.z);
                            float3 wp = w0 * lp.x + w1 * lp.y + w2 * lp.z + w3;
                            float4 clip = virtualShadowMapProjectClip(wp, proj);
                            wMin = min(wMin, clip.w);
                            wMax = max(wMax, clip.w);
                            float safeW = max(clip.w, max(proj.originNear.w, 1e-4));
                            float2 xy = clip.xy / safeW;
                            float z = clip.z / safeW;
                            ndcMin = min(ndcMin, xy);
                            ndcMax = max(ndcMax, xy);
                            zMin = min(zMin, z);
                            zMax = max(zMax, z);
                        }
                        if (wMax > proj.originNear.w) {
                            if (wMin <= proj.originNear.w) {
                                straddlesNear = true;
                                ndcMin = float2(-1.0, -1.0);
                                ndcMax = float2(1.0, 1.0);
                                zMax = 1.0;
                            }
                            inFrustum = !any(ndcMax < -1.0) && !any(ndcMin > 1.0) && zMax >= 0.0 && zMin <= 1.0;
                        }
                    }

                    if (inFrustum) {
                        float2 texelMinF = (ndcMin * 0.5 + 0.5) * resF;
                        float2 texelMaxF = (ndcMax * 0.5 + 0.5) * resF;
                        // Exact pixel-center coverage (center = x + 0.5): eliminates wasted empty border texels
                        // and sub-texel bricks falling strictly between texel centers (which frag DDA discards anyway).
                        tMin = !straddlesNear
                            ? max(int2(ceil(texelMinF - 0.501)), int2(0, 0))
                            : int2(0, 0);
                        tMax = !straddlesNear
                            ? min(int2(floor(texelMaxF - 0.499)), int2(maxTexelI, maxTexelI))
                            : int2(maxTexelI, maxTexelI);
                        if (tMin.x <= tMax.x && tMin.y <= tMax.y) {
                            pMin = max(uint2(tMin) / pageSize, dirtyLow);
                            pMax = min(uint2(tMax) / pageSize, dirtyHigh);
                            if (all(pMin <= pMax)) {
                                maxDepthUint = asuint(saturate(zMax + 1e-4)) & 0x7fffffffu;
                                brickActive = true;
                            }
                        }
                    }
                }
            }

            // Fast common path: 1-page bricks (true for ~98% of bricks!) use wave-coalesced atomics!
            bool singlePageCandidate = brickActive && (pMin.x == pMax.x) && (pMin.y == pMax.y);
            bool singlePageValid = false;
            uint spPhys = 0u;
            uint spLxMin = 0u, spLyMin = 0u, spRectW = 0u, spRectH = 0u;
            if (singlePageCandidate) {
                uint vPage = proj.page.x + pMin.y * pagesPerAxis + pMin.x;
                if (vPage < swPush.totalPages) {
                    uint4 entry = pages[vPage];
                    if ((entry.y & 2u) != 0u && (entry.w & dirtyMask) != 0u &&
                        entry.x < swPush.physicalPageCount) {
                        uint2 pageOrig = pMin * pageSize;
                        int lx0 = max(tMin.x, int(pageOrig.x)) - int(pageOrig.x);
                        int lx1 = min(tMax.x, int(pageOrig.x + pageSize) - 1) - int(pageOrig.x);
                        int ly0 = max(tMin.y, int(pageOrig.y)) - int(pageOrig.y);
                        int ly1 = min(tMax.y, int(pageOrig.y + pageSize) - 1) - int(pageOrig.y);
                        if (lx0 <= lx1 && ly0 <= ly1) {
                            singlePageValid = true;
                            spPhys = entry.x;
                            spLxMin = uint(lx0);
                            spLyMin = uint(ly0);
                            spRectW = uint(lx1 - lx0 + 1);
                            spRectH = uint(ly1 - ly0 + 1);
                            uint bitWord = spPhys >> 5u;
                            uint bitMask = 1u << (spPhys & 31u);
                            if ((touchedPages[bitWord] & bitMask) == 0u) {
                                InterlockedOr(touchedPages[bitWord], bitMask);
                            }
                        }
                    }
                }
            }

            // Wave-coalesced Bin 1x1 emission for single-page 1x1 bricks.
            bool emit1x1 = singlePageValid && (spRectW == 1u) && (spRectH == 1u);
            uint wave1x1Count = WaveActiveCountBits(emit1x1);
            uint wave1x1Base = 0u;
            if (wave1x1Count > 0u) {
                if (WaveIsFirstLane()) {
                    InterlockedAdd(swIndirect[16], wave1x1Count, wave1x1Base);
                }
                wave1x1Base = WaveReadLaneFirst(wave1x1Base);
            }
            uint prefix1x1 = WavePrefixCountBits(emit1x1);
            if (emit1x1) {
                uint slot = wave1x1Base + prefix1x1;
                if (slot < swPush.bin1x1Capacity) {
                    StreamVoxelVSMBrickWork item;
                    item.w0 = (brickIdx & 0x00ffffffu) | ((spLxMin & 0x7fu) << 24u) | perspBit;
                    item.w1 = (basisIdx & 0x1ffffu) | ((spLyMin & 0x7fu) << 17u);
                    item.w2 = (spPhys & 0x3fffu) | ((pMin.x & 0x7fu) << 14u) | ((pMin.y & 0x7fu) << 21u) | ((level & 0xfu) << 28u);
                    item.w3 = maxDepthUint;
                    bin1x1[slot] = item;
                } else {
                    InterlockedAdd(swIndirect[19], 1u);
                }
            }

            // Wave-coalesced Bin Multi emission for single-page multi-texel bricks (sub-tiled to <=16x16).
            bool emitSingleMulti = singlePageValid && !emit1x1;
            uint tilesX = emitSingleMulti ? ((spRectW + 15u) >> 4u) : 0u;
            uint tilesY = emitSingleMulti ? ((spRectH + 15u) >> 4u) : 0u;
            uint multiCount = tilesX * tilesY;
            uint waveMultiCount = WaveActiveSum(multiCount);
            uint waveMultiBase = 0u;
            if (waveMultiCount > 0u) {
                if (WaveIsFirstLane()) {
                    InterlockedAdd(swIndirect[17], waveMultiCount, waveMultiBase);
                }
                waveMultiBase = WaveReadLaneFirst(waveMultiBase);
            }
            uint myMultiBase = waveMultiBase + WavePrefixSum(multiCount);
            if (emitSingleMulti) {
                uint cursor = myMultiBase;
                uint w2Packed = (spPhys & 0x3fffu) | ((pMin.x & 0x7fu) << 14u) | ((pMin.y & 0x7fu) << 21u) | ((level & 0xfu) << 28u);
                for (uint ty = 0u; ty < tilesY; ++ty) {
                    uint tileY0 = spLyMin + (ty << 4u);
                    uint tileH = min(16u, spLyMin + spRectH - tileY0);
                    for (uint tx = 0u; tx < tilesX; ++tx) {
                        uint tileX0 = spLxMin + (tx << 4u);
                        uint tileW = min(16u, spLxMin + spRectW - tileX0);
                        if (cursor < swPush.binMultiCapacity) {
                            StreamVoxelVSMBrickWork item;
                            item.w0 = (brickIdx & 0x00ffffffu) | ((tileX0 & 0x7fu) << 24u) | perspBit;
                            item.w1 = (basisIdx & 0x1ffffu) | ((tileY0 & 0x7fu) << 17u) | (((tileW - 1u) & 0xfu) << 24u) | (((tileH - 1u) & 0xfu) << 28u);
                            item.w2 = w2Packed;
                            item.w3 = maxDepthUint;
                            binMulti[cursor] = item;
                        } else {
                            InterlockedAdd(swIndirect[19], 1u);
                        }
                        ++cursor;
                    }
                }
            }

            // Multi-page straddling bricks (~2% of bricks): iterate overlapped dirty pages.
            if (brickActive && !singlePageCandidate) {
                for (uint py = pMin.y; py <= pMax.y; ++py) {
                    for (uint px = pMin.x; px <= pMax.x; ++px) {
                        uint vPage = proj.page.x + py * pagesPerAxis + px;
                        if (vPage >= swPush.totalPages) { continue; }
                        uint4 entry = pages[vPage];
                        if ((entry.y & 2u) == 0u || (entry.w & dirtyMask) == 0u ||
                            entry.x >= swPush.physicalPageCount) {
                            continue;
                        }
                        uint phys = entry.x;
                        uint2 pageOrig = uint2(px, py) * pageSize;
                        int lx0 = max(tMin.x, int(pageOrig.x)) - int(pageOrig.x);
                        int lx1 = min(tMax.x, int(pageOrig.x + pageSize) - 1) - int(pageOrig.x);
                        int ly0 = max(tMin.y, int(pageOrig.y)) - int(pageOrig.y);
                        int ly1 = min(tMax.y, int(pageOrig.y + pageSize) - 1) - int(pageOrig.y);
                        if (lx0 > lx1 || ly0 > ly1) { continue; }

                        uint bitWord = phys >> 5u;
                        uint bitMask = 1u << (phys & 31u);
                        if ((touchedPages[bitWord] & bitMask) == 0u) {
                            InterlockedOr(touchedPages[bitWord], bitMask);
                        }

                        uint rw = uint(lx1 - lx0 + 1);
                        uint rh = uint(ly1 - ly0 + 1);
                        uint w2Packed = (phys & 0x3fffu) | ((px & 0x7fu) << 14u) | ((py & 0x7fu) << 21u) | ((level & 0xfu) << 28u);
                        if (rw == 1u && rh == 1u) {
                            uint slot = 0u;
                            InterlockedAdd(swIndirect[16], 1u, slot);
                            if (slot < swPush.bin1x1Capacity) {
                                StreamVoxelVSMBrickWork item;
                                item.w0 = (brickIdx & 0x00ffffffu) | ((uint(lx0) & 0x7fu) << 24u) | perspBit;
                                item.w1 = (basisIdx & 0x1ffffu) | ((uint(ly0) & 0x7fu) << 17u);
                                item.w2 = w2Packed;
                                item.w3 = maxDepthUint;
                                bin1x1[slot] = item;
                            } else {
                                InterlockedAdd(swIndirect[19], 1u);
                            }
                        } else {
                            uint txN = (rw + 15u) >> 4u;
                            uint tyN = (rh + 15u) >> 4u;
                            uint slotBase = 0u;
                            InterlockedAdd(swIndirect[17], txN * tyN, slotBase);
                            uint cursor = slotBase;
                            for (uint ty = 0u; ty < tyN; ++ty) {
                                uint tileY0 = uint(ly0) + (ty << 4u);
                                uint tileH = min(16u, uint(ly0) + rh - tileY0);
                                for (uint tx = 0u; tx < txN; ++tx) {
                                    uint tileX0 = uint(lx0) + (tx << 4u);
                                    uint tileW = min(16u, uint(lx0) + rw - tileX0);
                                    if (cursor < swPush.binMultiCapacity) {
                                        StreamVoxelVSMBrickWork item;
                                        item.w0 = (brickIdx & 0x00ffffffu) | ((tileX0 & 0x7fu) << 24u) | perspBit;
                                        item.w1 = (basisIdx & 0x1ffffu) | ((tileY0 & 0x7fu) << 17u) | (((tileW - 1u) & 0xfu) << 24u) | (((tileH - 1u) & 0xfu) << 28u);
                                        item.w2 = w2Packed;
                                        item.w3 = maxDepthUint;
                                        binMulti[cursor] = item;
                                    } else {
                                        InterlockedAdd(swIndirect[19], 1u);
                                    }
                                    ++cursor;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void swEmitVoxelInstance(
    StreamVoxelVSMSwPush swPush,
    StreamVoxelInstance inst,
    uint lane,
    StructuredBuffer<StreamVoxelCluster> clusters,
    StructuredBuffer<StreamVoxelBrick> bricks,
    StructuredBuffer<VirtualShadowMapProjection> projections,
    StructuredBuffer<uint4> pages,
    RWStructuredBuffer<StreamVoxelVSMBrickWork> bin1x1,
    RWStructuredBuffer<StreamVoxelVSMBrickWork> binMulti,
    RWStructuredBuffer<StreamVoxelVSMViewBasis> viewBases,
    RWStructuredBuffer<uint> touchedPages,
    RWStructuredBuffer<uint> swIndirect)
{
    if (lane == 0u) {
        sSwFineLevelMask = 0u;
        sSwInstValid = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    bool active = (inst.flags & kStreamVoxelInstFlagVisible) != 0u && inst.clusterIndex < swPush.clusterCount;
    StreamVoxelCluster cluster = active ? clusters[inst.clusterIndex] : (StreamVoxelCluster)0;
    active = active && cluster.brickCount > 0u && cluster.voxelSize > 0.0;

    float3 w0 = float3(inst.currWorld0[0], inst.currWorld0[1], inst.currWorld0[2]);
    float3 w1 = float3(inst.currWorld1[0], inst.currWorld1[1], inst.currWorld1[2]);
    float3 w2 = float3(inst.currWorld2[0], inst.currWorld2[1], inst.currWorld2[2]);
    float3 w3 = float3(inst.currWorld3[0], inst.currWorld3[1], inst.currWorld3[2]);
    float maxScale = max(max(length(w0), length(w1)), max(length(w2), 1e-4));
    float3 localCenter = float3(cluster.boundsCenterX, cluster.boundsCenterY, cluster.boundsCenterZ);
    float3 worldCenter = w0 * localCenter.x + w1 * localCenter.y + w2 * localCenter.z + w3;
    float worldRadius = max(cluster.boundsRadius, cluster.voxelSize * 2.0) * maxScale + cluster.voxelSize * maxScale;

    uint activeDirtyMask = swIndirect[28];
    uint totalLevels = min(swClipmapCount(swPush) + 1u, 32u);
    if (active && lane < totalLevels && ((activeDirtyMask & (1u << lane)) != 0u)) {
        if (swLevelHasAnyDirtyPage(swPush, lane, worldCenter - worldRadius, worldCenter + worldRadius, projections[lane], pages)) {
            InterlockedOr(sSwFineLevelMask, 1u << lane);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (!active || sSwFineLevelMask == 0u) { return; }

    if (lane == 0u) {
        float3 invR0, invR1, invR2;
        bool ok = invertVoxelBasis3x3(w0, w1, w2, invR0, invR1, invR2);
        sSwInvR0 = invR0;
        sSwInvR1 = invR1;
        sSwInvR2 = invR2;
        sSwInstValid = ok ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (sSwInstValid == 0u) { return; }

    swEmitClusterBricksForLevels(
        swPush, inst.clusterIndex, sSwFineLevelMask, w0, w1, w2, w3, worldCenter, worldRadius, maxScale, lane,
        clusters, bricks, projections, pages, bin1x1, binMulti, viewBases, touchedPages, swIndirect);
}

void swEmitAssemblyInstance(
    StreamVoxelVSMSwPush swPush,
    StreamAssemblyInstance asmInst,
    uint lane,
    StructuredBuffer<StreamAssemblyDescriptor> assemblies,
    StructuredBuffer<StreamVoxelCluster> clusters,
    StructuredBuffer<StreamVoxelBrick> bricks,
    StructuredBuffer<VirtualShadowMapProjection> projections,
    StructuredBuffer<uint4> pages,
    RWStructuredBuffer<StreamVoxelVSMBrickWork> bin1x1,
    RWStructuredBuffer<StreamVoxelVSMBrickWork> binMulti,
    RWStructuredBuffer<StreamVoxelVSMViewBasis> viewBases,
    RWStructuredBuffer<uint> touchedPages,
    RWStructuredBuffer<uint> swIndirect)
{
    if (lane == 0u) {
        sSwFineLevelMask = 0u;
        sSwUfarLevelMask = 0u;
        sSwInstValid = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    bool active = (asmInst.flags & 1u) != 0u && asmInst.assemblyIndex < swPush.assemblyCount;
    StreamAssemblyDescriptor desc = active ? assemblies[asmInst.assemblyIndex] : (StreamAssemblyDescriptor)0;
    uint fineIdx = active ? desc.voxelClusterIndex : kStreamVoxelInvalidIndex;
    uint ufarIdx = active ? desc.ultraFarVoxelClusterIndex : kStreamVoxelInvalidIndex;
    bool hasFine = fineIdx < swPush.clusterCount;
    bool hasUfar = ufarIdx < swPush.clusterCount;
    active = active && (hasFine || hasUfar);

    float3 w0 = float3(asmInst.currWorld0[0], asmInst.currWorld0[1], asmInst.currWorld0[2]);
    float3 w1 = float3(asmInst.currWorld1[0], asmInst.currWorld1[1], asmInst.currWorld1[2]);
    float3 w2 = float3(asmInst.currWorld2[0], asmInst.currWorld2[1], asmInst.currWorld2[2]);
    float3 w3 = float3(asmInst.currWorld3[0], asmInst.currWorld3[1], asmInst.currWorld3[2]);
    float maxScale = max(max(length(w0), length(w1)), max(length(w2), 1e-4));

    float ufarVoxelSize = hasUfar ? clusters[ufarIdx].voxelSize * maxScale : 0.0;
    float fineVoxelSize = hasFine ? clusters[fineIdx].voxelSize * maxScale : ufarVoxelSize;
    float pad = max(ufarVoxelSize, fineVoxelSize) * 1.5;
    float3 localCenter = float3(desc.boundsCenterX, desc.boundsCenterY, desc.boundsCenterZ);
    float3 worldCenter = w0 * localCenter.x + w1 * localCenter.y + w2 * localCenter.z + w3;
    float worldRadius = max(desc.boundsRadius, 0.25) * maxScale + pad;

    uint activeDirtyMask = swIndirect[28];
    uint totalLevels = min(swClipmapCount(swPush) + 1u, 32u);
    if (active && lane < totalLevels && ((activeDirtyMask & (1u << lane)) != 0u)) {
        VirtualShadowMapProjection proj = projections[lane];
        bool isCoarse = proj.page.w != 0u;
        bool perspective = proj.metric.w > 0.5;
        bool subTexelOrtho = !perspective && (worldRadius * 2.0 < proj.metric.y * 0.5);
        if (!subTexelOrtho && swLevelHasAnyDirtyPage(swPush, lane, worldCenter - worldRadius, worldCenter + worldRadius, proj, pages)) {
            bool useUfar = hasUfar && (!hasFine || isCoarse ||
                (!perspective && proj.metric.y >= ufarVoxelSize * 0.45));
            if (useUfar) {
                InterlockedOr(sSwUfarLevelMask, 1u << lane);
            } else {
                InterlockedOr(sSwFineLevelMask, 1u << lane);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (!active || (sSwFineLevelMask | sSwUfarLevelMask) == 0u) { return; }

    if (lane == 0u) {
        float3 invR0, invR1, invR2;
        bool ok = invertVoxelBasis3x3(w0, w1, w2, invR0, invR1, invR2);
        sSwInvR0 = invR0;
        sSwInvR1 = invR1;
        sSwInvR2 = invR2;
        sSwInstValid = ok ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (sSwInstValid == 0u) { return; }

    if (sSwFineLevelMask != 0u && hasFine) {
        swEmitClusterBricksForLevels(
            swPush, fineIdx, sSwFineLevelMask, w0, w1, w2, w3, worldCenter, worldRadius, maxScale, lane,
            clusters, bricks, projections, pages, bin1x1, binMulti, viewBases, touchedPages, swIndirect);
    }
    if (sSwUfarLevelMask != 0u && hasUfar) {
        swEmitClusterBricksForLevels(
            swPush, ufarIdx, sSwUfarLevelMask, w0, w1, w2, w3, worldCenter, worldRadius, maxScale, lane,
            clusters, bricks, projections, pages, bin1x1, binMulti, viewBases, touchedPages, swIndirect);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void vsmVoxelSwBuildMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex, uniform StreamVoxelVSMSwPush swPush)
{
    let swIndirect = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(swPush.swIndirectBuffer));
    let touchedPages = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(swPush.swTouchedPagesBuffer));
    uint bitWords = (swPush.physicalPageCount + 31u) >> 5u;
    uint phase = swPhase(swPush);

    if (phase == 0u) {
        uint tid = groupID.x * 64u + lane;
        if (tid < bitWords) {
            touchedPages[tid] = 0u;
        }
        if (tid < 20u) {
            swIndirect[tid] = 0u;
        }
        if (groupID.x == 0u) {
            if (lane == 0u) {
                sSwFineLevelMask = 0u;
            }
            GroupMemoryBarrierWithGroupSync();
            uint clipmaps = swClipmapCount(swPush);
            uint totalLevels = min(clipmaps + 1u, 32u);
            if (lane < totalLevels) {
                bool levelDirty = false;
                if (lane < clipmaps) {
                    uint2 dLow, dHigh;
                    levelDirty = swDirtyLevelBounds(swPush, lane, dLow, dHigh);
                } else {
                    let pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(swPush.pagesBuffer));
                    uint vpa = swVirtualPagesPerAxis(swPush);
                    uint coarsePage = clipmaps * vpa * vpa;
                    levelDirty = coarsePage < swPush.totalPages &&
                        ((pages[coarsePage].y & 2u) != 0u) &&
                        ((pages[coarsePage].w & swDirtyBitMask(swPush)) != 0u) &&
                        (pages[coarsePage].x < swPush.physicalPageCount);
                }
                if (levelDirty) {
                    InterlockedOr(sSwFineLevelMask, 1u << lane);
                }
            }
            GroupMemoryBarrierWithGroupSync();
            if (lane == 0u) {
                uint activeMask = sSwFineLevelMask;
                swIndirect[28] = activeMask;
                bool hasDirty = activeMask != 0u;
                // [20..22]: Phase 1 GPU-gated dispatchIndirect (0 WGs on clean frames).
                uint x1 = 0u, y1 = 1u;
                if (hasDirty && swPush.staticInstanceCount > 0u && swPush.instancesBuffer != 0xffffffffu) {
                    x1 = min(swPush.staticInstanceCount, 65535u);
                    y1 = (swPush.staticInstanceCount + x1 - 1u) / x1;
                }
                swIndirect[20] = x1;
                swIndirect[21] = y1;
                swIndirect[22] = 1u;
                swIndirect[23] = 0u;
                // [24..26]: Phase 2 GPU-gated dispatchIndirect (0 WGs on clean frames).
                uint x2 = 0u, y2 = 1u;
                if (hasDirty) {
                    if (swPush.assemblyInstanceCount > 0u &&
                        swPush.assembliesBuffer != 0xffffffffu &&
                        swPush.assemblyInstancesBuffer != 0xffffffffu) {
                        x2 = min(swPush.assemblyInstanceCount, 65535u);
                        y2 = (swPush.assemblyInstanceCount + x2 - 1u) / x2;
                    } else if (swPush.dynamicInstancesBuffer != 0xffffffffu &&
                        swPush.voxelStatsBuffer != 0xffffffffu &&
                        swPush.dynamicInstanceCapacity > 0u) {
                        x2 = min(swPush.dynamicInstanceCapacity, 4096u);
                        y2 = 1u;
                    }
                }
                swIndirect[24] = x2;
                swIndirect[25] = y2;
                swIndirect[26] = 1u;
                swIndirect[27] = 0u;
            }
        }
        return;
    }

    if (phase == 3u) {
        if (lane == 0u) {
            sSwTouchedTotal = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint wordBase = 0u; wordBase < bitWords; wordBase += 64u) {
            uint wordIdx = wordBase + lane;
            uint bits = (wordIdx < bitWords) ? touchedPages[wordIdx] : 0u;
            uint cnt = countbits(bits);
            if (cnt > 0u) {
                uint dstBase = 0u;
                InterlockedAdd(sSwTouchedTotal, cnt, dstBase);
                uint basePage = wordIdx << 5u;
                while (bits != 0u) {
                    uint b = firstbitlow(bits);
                    bits &= bits - 1u;
                    uint phys = basePage + b;
                    if (phys < swPush.physicalPageCount && dstBase < swPush.physicalPageCount) {
                        touchedPages[bitWords + dstBase] = phys;
                        ++dstBase;
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u) {
            uint touched = min(sSwTouchedTotal, swPush.physicalPageCount);
            uint count1x1 = min(swIndirect[16], swPush.bin1x1Capacity);
            uint countMulti = min(swIndirect[17], swPush.binMultiCapacity);
            // [0..3]: Clear dispatchIndirect (1 WG/touched page)
            swIndirect[0] = touched;
            swIndirect[1] = 1u;
            swIndirect[2] = 1u;
            swIndirect[3] = touched;
            // [4..7]: Raster1x1 dispatchIndirect (64 bricks/WG)
            swIndirect[4] = (count1x1 + 63u) >> 6u;
            swIndirect[5] = 1u;
            swIndirect[6] = 1u;
            swIndirect[7] = count1x1;
            // [8..11]: RasterMulti dispatchIndirect (64 bricks = 2 x Wave32/WG)
            swIndirect[8] = (countMulti + 63u) >> 6u;
            swIndirect[9] = 1u;
            swIndirect[10] = 1u;
            swIndirect[11] = countMulti;
            // [12..15]: Merge drawMeshTasksIndirect (16 page quads/WG)
            swIndirect[12] = (touched + 15u) >> 4u;
            swIndirect[13] = 1u;
            swIndirect[14] = 1u;
            swIndirect[15] = touched;
        }
        return;
    }

    uint instIdx = groupID.x + groupID.y * 65535u;
    let pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(swPush.pagesBuffer));
    if (swPush.statisticsBuffer != 0xffffffffu) {
        let stats = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(swPush.statisticsBuffer));
        if (stats[16] == 0u) {
            uint vpa = swVirtualPagesPerAxis(swPush);
            uint coarsePage = swClipmapCount(swPush) * vpa * vpa;
            bool coarseDirty = coarsePage < swPush.totalPages &&
                ((pages[coarsePage].y & 2u) != 0u) &&
                ((pages[coarsePage].w & swDirtyBitMask(swPush)) != 0u) &&
                (pages[coarsePage].x < swPush.physicalPageCount);
            if (!coarseDirty) { return; }
        }
    }

    let clusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(swPush.clustersBuffer));
    let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(swPush.bricksBuffer));
    let projections = resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjection>>(swPush.projectionsBuffer));
    let bin1x1 = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelVSMBrickWork>>(swPush.swBin1x1Buffer));
    let binMulti = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelVSMBrickWork>>(swPush.swBinMultiBuffer));
    let viewBases = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelVSMViewBasis>>(swPush.swViewBasesBuffer));

    if (phase == 1u) {
        if (instIdx >= swPush.staticInstanceCount || swPush.instancesBuffer == 0xffffffffu) { return; }
        let instances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(swPush.instancesBuffer));
        swEmitVoxelInstance(swPush, instances[instIdx], lane,
            clusters, bricks, projections, pages, bin1x1, binMulti, viewBases, touchedPages, swIndirect);
        return;
    }

    if (phase == 2u) {
        if (swPush.assemblyInstanceCount > 0u &&
            swPush.assembliesBuffer != 0xffffffffu &&
            swPush.assemblyInstancesBuffer != 0xffffffffu) {
            if (instIdx >= swPush.assemblyInstanceCount) { return; }
            let assemblies = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyDescriptor>>(swPush.assembliesBuffer));
            let assemblyInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyInstance>>(swPush.assemblyInstancesBuffer));
            swEmitAssemblyInstance(swPush, assemblyInstances[instIdx], lane,
                assemblies, clusters, bricks, projections, pages, bin1x1, binMulti, viewBases, touchedPages, swIndirect);
            return;
        }
        if (swPush.voxelStatsBuffer == 0xffffffffu || swPush.dynamicInstancesBuffer == 0xffffffffu) { return; }
        let stats = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelRasterStats>>(swPush.voxelStatsBuffer));
        uint dynamicCount = min(stats[0].assemblyVoxelProxies, swPush.dynamicInstanceCapacity);
        if (instIdx >= dynamicCount) { return; }
        let dynamicInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(swPush.dynamicInstancesBuffer));
        swEmitVoxelInstance(swPush, dynamicInstances[instIdx], lane,
            clusters, bricks, projections, pages, bin1x1, binMulti, viewBases, touchedPages, swIndirect);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void vsmVoxelSwClearMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex, uniform StreamVoxelVSMSwPush swPush)
{
    let swIndirect = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(swPush.swIndirectBuffer));
    uint touchedCount = swIndirect[3];
    if (groupID.x >= touchedCount) { return; }

    let touchedPages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(swPush.swTouchedPagesBuffer));
    uint bitWords = (swPush.physicalPageCount + 31u) >> 5u;
    uint physPage = touchedPages[bitWords + groupID.x];
    uint pageSize = swPageSize(swPush);
    uint pageArea = pageSize * pageSize;
    uint baseAddr = physPage * pageArea;

    let swDepth = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(swPush.swDepthBuffer));
    for (uint i = lane; i < pageArea; i += 256u) {
        swDepth[baseAddr + i] = 0u;
    }
}

// Single-pixel brick DDA + exact +1.25 voxel bias + guarded InterlockedMax (shared by 1x1 and Multi).
void swTraceAndWriteVoxelTexel(
    StreamVoxelVSMSwPush swPush,
    bool isPersp,
    uint physPage,
    uint pageX,
    uint pageY,
    uint level,
    uint lx,
    uint ly,
    uint2 revBits,
    float3 startPos,
    uint3 brickMax,
    uint3 occMin,
    uint3 occMax,
    StreamVoxelVSMViewBasis basis,
    StructuredBuffer<VirtualShadowMapProjection> projections,
    RWStructuredBuffer<uint> swDepth)
{
    uint pageSize = swPageSize(swPush);
    uint addr = (physPage * pageSize + ly) * pageSize + lx;
    uint prevDepth = swDepth[addr];
    const float eps = 1e-7;

    if (!isPersp) {
        uint vtx = pageX * pageSize + lx;
        uint vty = pageY * pageSize + ly;
        int baseVtx = asint(basis.vec2.w);
        int baseVty = asint(basis.vec3.w);
        float3 roShifted = basis.vec0.xyz
                         + float(int(vtx) - baseVtx) * basis.vec2.xyz
                         + float(int(vty) - baseVty) * basis.vec3.xyz
                         - startPos;
        float3 rdUnit = basis.vec1.xyz;
        float rdLen = basis.vec0.w;
        float tShiftVoxel = basis.vec1.w;

        float3 safeDir = float3(
            abs(rdUnit.x) < eps ? (rdUnit.x >= 0.0 ? eps : -eps) : rdUnit.x,
            abs(rdUnit.y) < eps ? (rdUnit.y >= 0.0 ? eps : -eps) : rdUnit.y,
            abs(rdUnit.z) < eps ? (rdUnit.z >= 0.0 ? eps : -eps) : rdUnit.z);
        float3 invDir = 1.0 / safeDir;
        float3 t0 = (float3(occMin) - roShifted) * invDir;
        float3 t1 = (float3(occMax) - roShifted) * invDir;
        float3 tMin3 = min(t0, t1);
        float3 tMax3 = max(t0, t1);
        float tBoxEnter = max(max(tMin3.x, tMin3.y), tMin3.z);
        float tBoxExit  = min(min(tMax3.x, tMax3.y), tMax3.z);
        float tMinClip = -tShiftVoxel;
        float tMaxClip = rdLen - tShiftVoxel;
        if (tBoxExit <= max(tBoxEnter, tMinClip) || tBoxEnter >= tMaxClip) { return; }

        float earliestFromNear = max(tShiftVoxel + tBoxEnter, 0.0);
        float rcpRdLen = 1.0 / max(rdLen, 1e-6);
        float maxPossibleDepth = saturate(1.0 - min(earliestFromNear + 1.25, rdLen) * rcpRdLen);
        uint maxKey = asuint(min(maxPossibleDepth + 1e-5, 1.0)) & 0x7fffffffu;
        if (maxKey <= prevDepth) { return; }

        float tFromNear;
        if (all((occMax - occMin) == uint3(1u, 1u, 1u))) {
            // Single-voxel brick: box entry IS exact voxel entry (zero DDA loop!).
            tFromNear = earliestFromNear;
        } else {
            float tStart = max(tBoxEnter - 0.01, tMinClip);
            float3 roNear = roShifted + rdUnit * tStart;
            float tRemain = tMaxClip - tStart;
            uint hitVoxel = 0u;
            float localHitT = 0.0;
            if (!streamVoxelTraceBrickDDARange(roNear, rdUnit, revBits, brickMax, 0.0, tRemain, hitVoxel, localHitT)) {
                return;
            }
            tFromNear = tShiftVoxel + tStart + localHitT;
        }

        float biasedHitT = min(tFromNear + 1.25, rdLen);
        float depth = saturate(1.0 - biasedHitT * rcpRdLen);
        uint depthUint = asuint(depth) & 0x7fffffffu;
        if (depthUint > prevDepth) {
            InterlockedMax(swDepth[addr], depthUint);
        }
        return;
    }

    // Perspective local-light fallback (spot/point lights).
    VirtualShadowMapProjection proj = projections[level];
    float4x4 invM;
    if (!invertProjection4x4(proj, invM)) { return; }
    float step = 2.0 / float(max(proj.page.y, 1u));
    float4 pageBounds = float4(float2(float(pageX), float(pageY)) * step - 1.0,
        float2(float(pageX + 1u), float(pageY + 1u)) * step - 1.0);
    float2 pageUV = (float2(float(lx), float(ly)) + 0.5) / float(pageSize);
    float2 ndc = lerp(pageBounds.xy, pageBounds.zw, pageUV);

    float4 nearH = mul(invM, float4(ndc.x, ndc.y, 1.0, 1.0));
    float4 farH  = mul(invM, float4(ndc.x, ndc.y, 0.0, 1.0));
    if (abs(nearH.w) < 1e-7 || abs(farH.w) < 1e-7) { return; }

    float3 w3 = float3(basis.vec0.w, basis.vec1.w, basis.vec2.w);
    float3 nearRel = nearH.xyz / nearH.w - w3;
    float3 farRel  = farH.xyz  / farH.w  - w3;
    float3 roLocal = float3(dot(basis.vec0.xyz, nearRel), dot(basis.vec1.xyz, nearRel), dot(basis.vec2.xyz, nearRel)) - startPos;
    float3 farLocal = float3(dot(basis.vec0.xyz, farRel), dot(basis.vec1.xyz, farRel), dot(basis.vec2.xyz, farRel)) - startPos;
    float3 raySpan = farLocal - roLocal;
    float rdLen = length(raySpan);
    if (rdLen < 1e-6) { return; }
    float3 rdUnit = raySpan / rdLen;

    float3 safeDir = float3(
        abs(rdUnit.x) < eps ? (rdUnit.x >= 0.0 ? eps : -eps) : rdUnit.x,
        abs(rdUnit.y) < eps ? (rdUnit.y >= 0.0 ? eps : -eps) : rdUnit.y,
        abs(rdUnit.z) < eps ? (rdUnit.z >= 0.0 ? eps : -eps) : rdUnit.z);
    float3 invDir = 1.0 / safeDir;
    float3 t0 = (float3(occMin) - roLocal) * invDir;
    float3 t1 = (float3(occMax) - roLocal) * invDir;
    float3 tMin3 = min(t0, t1);
    float3 tMax3 = max(t0, t1);
    float tBoxEnter = max(max(tMin3.x, tMin3.y), tMin3.z);
    float tBoxExit  = min(min(tMax3.x, tMax3.y), tMax3.z);
    if (tBoxExit <= max(tBoxEnter, 0.0) || tBoxEnter >= rdLen) { return; }

    float tStart = max(tBoxEnter - 0.01, 0.0);
    float3 roNear = roLocal + rdUnit * tStart;
    float tRemain = rdLen - tStart;
    uint hitVoxel = 0u;
    float localHitT = 0.0;
    if (!streamVoxelTraceBrickDDARange(roNear, rdUnit, revBits, brickMax, 0.0, tRemain, hitVoxel, localHitT)) {
        return;
    }

    float biasedHitT = min(tStart + localHitT + 1.25, rdLen);
    float u = saturate(biasedHitT / rdLen);
    float num = (1.0 - u) * farH.w;
    float den = num + u * nearH.w;
    if (abs(den) < 1e-7) { return; }
    float depth = saturate(num / den);
    uint depthUint = asuint(depth) & 0x7fffffffu;
    if (depthUint > prevDepth) {
        InterlockedMax(swDepth[addr], depthUint);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void vsmVoxelSwRaster1x1Main(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex, uniform StreamVoxelVSMSwPush swPush)
{
    let swIndirect = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(swPush.swIndirectBuffer));
    uint count1x1 = swIndirect[7];
    uint itemIdx = groupID.x * 64u + lane;
    if (itemIdx >= count1x1) { return; }

    let bin1x1 = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelVSMBrickWork>>(swPush.swBin1x1Buffer));
    let swDepth = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(swPush.swDepthBuffer));
    StreamVoxelVSMBrickWork item = bin1x1[itemIdx];

    uint physPage = item.w2 & 0x3fffu;
    uint lx = (item.w0 >> 24u) & 0x7fu;
    uint ly = (item.w1 >> 17u) & 0x7fu;
    uint pageSize = swPageSize(swPush);
    uint addr = (physPage * pageSize + ly) * pageSize + lx;
    if (item.w3 <= swDepth[addr]) { return; }

    let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(swPush.bricksBuffer));
    let viewBases = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelVSMViewBasis>>(swPush.swViewBasesBuffer));
    let projections = resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjection>>(swPush.projectionsBuffer));

    uint brickIdx = item.w0 & 0x00ffffffu;
    bool isPersp = (item.w0 & 0x80000000u) != 0u;
    uint basisIdx = item.w1 & 0x1ffffu;
    uint pageX = (item.w2 >> 14u) & 0x7fu;
    uint pageY = (item.w2 >> 21u) & 0x7fu;
    uint level = item.w2 >> 28u;

    DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(bricks[brickIdx]);
    uint3 occMin, occMax;
    streamVoxelOccupiedBounds(brick.reverseBrickBits, occMin, occMax);
    StreamVoxelVSMViewBasis basis = viewBases[basisIdx];

    swTraceAndWriteVoxelTexel(
        swPush, isPersp, physPage, pageX, pageY, level, lx, ly,
        brick.reverseBrickBits, float3(brick.startPos), brick.brickMax, occMin, occMax,
        basis, projections, swDepth);
}

// Dual-Wave32/CTA (64T = 2 independent Wave32s) brick-to-pixel work redistribution.
groupshared StreamVoxelVSMViewBasis gSwWaveBasis[2];
groupshared uint4 gSwBrickData[2][32];
groupshared uint  gSwQueue[2][128];

void drainVsmVoxelSwBatch(
    StreamVoxelVSMSwPush swPush,
    uint waveId,
    uint batchCount,
    uint queueReadOffset,
    uint lane,
    bool waveUniformBasis,
    uint laneBasisIdx,
    uint2 laneRevBits,
    float3 laneStartPos,
    uint laneBrickOccPacked,
    StructuredBuffer<StreamVoxelVSMViewBasis> viewBases,
    StructuredBuffer<VirtualShadowMapProjection> projections,
    RWStructuredBuffer<uint> swDepth)
{
    uint readIdx = (queueReadOffset + lane) & 127u;
    uint packed = gSwQueue[waveId][readIdx];
    uint srcLane = (lane < batchCount) ? (packed & 31u) : 0u;

    uint srcBasisIdx = waveUniformBasis ? 0u : WaveReadLaneAt(laneBasisIdx, srcLane);
    uint2 srcRevBits = uint2(WaveReadLaneAt(laneRevBits.x, srcLane), WaveReadLaneAt(laneRevBits.y, srcLane));
    float3 srcStartPos = float3(
        WaveReadLaneAt(laneStartPos.x, srcLane),
        WaveReadLaneAt(laneStartPos.y, srcLane),
        WaveReadLaneAt(laneStartPos.z, srcLane));
    uint srcBrickOcc = WaveReadLaneAt(laneBrickOccPacked, srcLane);

    if (lane < batchCount) {
        uint lx = (packed >> 5u) & 0x7fu;
        uint ly = (packed >> 12u) & 0x7fu;
        uint4 bData = gSwBrickData[waveId][srcLane];
        uint physPage = (bData.z >> 14u) & 0x3fffu;
        uint pageX = bData.w & 0x7fu;
        uint pageY = (bData.w >> 7u) & 0x7fu;
        uint level = (bData.w >> 14u) & 0xfu;
        bool isPersp = (bData.w & 0x80000000u) != 0u;

        uint3 occMin = uint3(
            (srcBrickOcc >> 0u) & 3u,
            (srcBrickOcc >> 2u) & 3u,
            (srcBrickOcc >> 4u) & 3u);
        uint3 occMax = uint3(
            ((srcBrickOcc >> 6u) & 3u) + 1u,
            ((srcBrickOcc >> 8u) & 3u) + 1u,
            ((srcBrickOcc >> 10u) & 3u) + 1u);
        uint3 brickMax = uint3(
            ((srcBrickOcc >> 12u) & 3u) + 1u,
            ((srcBrickOcc >> 14u) & 3u) + 1u,
            ((srcBrickOcc >> 16u) & 3u) + 1u);

        StreamVoxelVSMViewBasis basis = waveUniformBasis ? gSwWaveBasis[waveId] : viewBases[srcBasisIdx];
        swTraceAndWriteVoxelTexel(
            swPush, isPersp, physPage, pageX, pageY, level, lx, ly,
            srcRevBits, srcStartPos, brickMax, occMin, occMax,
            basis, projections, swDepth);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void vsmVoxelSwRasterMultiMain(uint3 groupID : SV_GroupID, uniform StreamVoxelVSMSwPush swPush)
{
    uint waveId = vsmVoxelSwSubgroupId();
    uint lane = WaveGetLaneIndex();

    let swIndirect = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(swPush.swIndirectBuffer));
    uint countMulti = swIndirect[11];
    uint itemIdx = groupID.x * 64u + waveId * 32u + lane;
    bool hasBrick = itemIdx < countMulti;

    uint numPixels = 0u;
    uint rectW = 1u;
    uint lxMin = 0u, lyMin = 0u;
    uint physPage = 0u, pageX = 0u, pageY = 0u, level = 0u;
    bool isPersp = false;
    uint maxDepthUint = 0u;
    uint laneBasisIdx = 0u;
    uint laneBrickIdx = 0u;

    if (hasBrick) {
        let binMulti = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelVSMBrickWork>>(swPush.swBinMultiBuffer));
        StreamVoxelVSMBrickWork item = binMulti[itemIdx];
        laneBrickIdx = item.w0 & 0x00ffffffu;
        lxMin = (item.w0 >> 24u) & 0x7fu;
        isPersp = (item.w0 & 0x80000000u) != 0u;
        laneBasisIdx = item.w1 & 0x1ffffu;
        lyMin = (item.w1 >> 17u) & 0x7fu;
        rectW = ((item.w1 >> 24u) & 0xfu) + 1u;
        uint rectH = ((item.w1 >> 28u) & 0xfu) + 1u;
        physPage = item.w2 & 0x3fffu;
        pageX = (item.w2 >> 14u) & 0x7fu;
        pageY = (item.w2 >> 21u) & 0x7fu;
        level = item.w2 >> 28u;
        maxDepthUint = item.w3;
        numPixels = rectW * rectH;
    }

    uint pixelPrefix = WavePrefixSum(numPixels);
    uint totalPixels = WaveActiveSum(numPixels);
    if (totalPixels == 0u) { return; }

    let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(swPush.bricksBuffer));
    let viewBases = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelVSMViewBasis>>(swPush.swViewBasesBuffer));
    let projections = resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjection>>(swPush.projectionsBuffer));
    let swDepth = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(swPush.swDepthBuffer));

    uint2 laneRevBits = uint2(0u, 0u);
    float3 laneStartPos = float3(0.0);
    uint laneBrickOccPacked = 0u;

    if (hasBrick) {
        DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(bricks[laneBrickIdx]);
        uint3 occMin, occMax;
        streamVoxelOccupiedBounds(brick.reverseBrickBits, occMin, occMax);
        laneRevBits = brick.reverseBrickBits;
        laneStartPos = float3(brick.startPos);
        laneBrickOccPacked = (occMin.x & 3u) |
                             ((occMin.y & 3u) << 2u) |
                             ((occMin.z & 3u) << 4u) |
                             (((occMax.x - 1u) & 3u) << 6u) |
                             (((occMax.y - 1u) & 3u) << 8u) |
                             (((occMax.z - 1u) & 3u) << 10u) |
                             (((brick.brickMax.x - 1u) & 3u) << 12u) |
                             (((brick.brickMax.y - 1u) & 3u) << 14u) |
                             (((brick.brickMax.z - 1u) & 3u) << 16u);
    }

    uint firstBasis = WaveReadLaneFirst(laneBasisIdx);
    bool waveUniformBasis = WaveActiveAllTrue(!hasBrick || (laneBasisIdx == firstBasis));
    if (waveUniformBasis && lane == 0u) {
        gSwWaveBasis[waveId] = viewBases[firstBasis];
    }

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

    uint intRcpW = numPixels > 0u ? uint(ceil(32768.0 / float(rectW))) : 0u;
    uint laneRectMul = (intRcpW & 0xffffu) | (uint(-int(rectW)) << 16u);
    uint laneLocPhys = (lxMin & 0x7fu) | ((lyMin & 0x7fu) << 7u) | ((physPage & 0x3fffu) << 14u);
    uint lanePageLvl = (pageX & 0x7fu) | ((pageY & 0x7fu) << 7u) | ((level & 0xfu) << 14u) | (isPersp ? 0x80000000u : 0u);
    gSwBrickData[waveId][lane] = uint4(laneRectMul, maxDepthUint, laneLocPhys, lanePageLvl);
    vsmVoxelSwSubgroupBarrier();

    uint pageSize = swPageSize(swPush);
    uint sourceHead = 0u;
    uint queueReadOffset = 0u;
    uint queueNumElements = 0u;
    uint pixelBase = 0u;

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

            uint4 bData = gSwBrickData[waveId][brickLane];
            int brickY = int((brickThread * (bData.x & 0xffffu)) >> 15u);
            int brickX = brickY * (int(bData.x) >> 16) + int(brickThread);
            uint lx = (bData.z & 0x7fu) + uint(brickX);
            uint ly = ((bData.z >> 7u) & 0x7fu) + uint(brickY);
            uint pPhys = (bData.z >> 14u) & 0x3fffu;
            uint brickMaxKey = bData.y;

            bool active = pixelIdx < totalPixels;
            if (active) {
                uint existingKey = swDepth[(pPhys * pageSize + ly) * pageSize + lx];
                active = (brickMaxKey > existingKey);
            }

            if (WaveActiveAnyTrue(active)) {
                uint prefixActive = WavePrefixCountBits(active);
                if (active) {
                    uint taskIdx = queueReadOffset + queueNumElements + prefixActive;
                    gSwQueue[waveId][taskIdx & 127u] =
                        brickLane | ((lx & 0x7fu) << 5u) | ((ly & 0x7fu) << 12u);
                }
                queueNumElements += WaveActiveCountBits(active);
            }
            pixelBase += 32u;
        }

        bool isFinal = (pixelBase >= totalPixels);
        if (queueNumElements >= 32u || (isFinal && queueNumElements > 0u)) {
            uint batchCount = min(queueNumElements, 32u);
            vsmVoxelSwSubgroupBarrier();
            drainVsmVoxelSwBatch(
                swPush, waveId, batchCount, queueReadOffset, lane,
                waveUniformBasis, laneBasisIdx, laneRevBits, laneStartPos, laneBrickOccPacked,
                viewBases, projections, swDepth);
            queueNumElements -= batchCount;
            queueReadOffset += batchCount;
        }
    }
}

struct VSMVoxelSwMergeVertex
{
    float4 position : SV_Position;
    nointerpolation uint physPage : TEXCOORD0;
    nointerpolation uint2 pageOriginPx : TEXCOORD1;
};

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void vsmVoxelSwMergeMeshMain(
    uint3 groupID : SV_GroupID,
    uint lane : SV_GroupIndex,
    out vertices VSMVoxelSwMergeVertex vertices[64],
    out indices uint3 triangles[32]
#if VSM_SHARED_PHYSICAL_POOL
    , out primitives VSMVoxelMeshPrimitive primitives[32]
#endif
    , uniform StreamVoxelVSMSwPush swPush)
{
    let swIndirect = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(swPush.swIndirectBuffer));
    uint touchedCount = swIndirect[15];
    uint groupBase = groupID.x * 16u;
    uint activeQuads = groupBase < touchedCount ? min(16u, touchedCount - groupBase) : 0u;
    SetMeshOutputCounts(activeQuads * 4u, activeQuads * 2u);

    uint localQuad = lane >> 2u;
    uint corner = lane & 3u;
    if (localQuad >= activeQuads) { return; }

    let touchedPages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(swPush.swTouchedPagesBuffer));
    uint bitWords = (swPush.physicalPageCount + 31u) >> 5u;
    uint physPage = touchedPages[bitWords + groupBase + localQuad];

    uint physPagesX = swPhysicalPagesX(swPush);
    uint physPagesY = swPhysicalPagesY(swPush);
    uint pageSize = swPageSize(swPush);
    uint physX = physPage % physPagesX;
    uint physY = physPage / physPagesX;
#if VSM_SHARED_PHYSICAL_POOL
    uint atlasLayer = physY / physPagesY;
    physY = physY % physPagesY;
#endif

    float2 pageUV = float2((corner & 1u) != 0u ? 1.0 : 0.0, (corner >> 1u) != 0u ? 1.0 : 0.0);
    float2 atlasNDC = (float2(float(physX), float(physY)) + pageUV) *
        (2.0 / float2(float(physPagesX), float(physPagesY))) - 1.0;

    vertices[lane].position = float4(atlasNDC, 0.5, 1.0);
    vertices[lane].physPage = physPage;
    vertices[lane].pageOriginPx = uint2(physX * pageSize, physY * pageSize);

    if (corner < 2u) {
        uint triIdx = localQuad * 2u + corner;
        uint vBase = localQuad * 4u;
        triangles[triIdx] = corner == 0u
            ? uint3(vBase + 0u, vBase + 2u, vBase + 1u)
            : uint3(vBase + 1u, vBase + 2u, vBase + 3u);
#if VSM_SHARED_PHYSICAL_POOL
        primitives[triIdx].layer = atlasLayer;
#endif
    }
}

[shader("fragment")]
float vsmVoxelSwMergeFragMain(VSMVoxelSwMergeVertex input, uniform StreamVoxelVSMSwPush swPush) : SV_Depth
{
    uint pageSize = swPageSize(swPush);
    uint2 local = uint2(input.position.xy) - input.pageOriginPx;
    if (local.x >= pageSize || local.y >= pageSize) { discard; }
    let swDepth = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(swPush.swDepthBuffer));
    uint d = swDepth[(input.physPage * pageSize + local.y) * pageSize + local.x];
    if (d == 0u) { discard; }
    return asfloat(d);
}
