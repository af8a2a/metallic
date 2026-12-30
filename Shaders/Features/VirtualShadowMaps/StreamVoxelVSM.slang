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
    if (localQuad >= activeQuads) {
        return;
    }

    uint quadIdx = groupBase + localQuad;
    let workQuads = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelVSMQuad>>(gPush.workQuadsBuffer));
    let projections = resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjection>>(gPush.projectionsBuffer));
    let clusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.clustersBuffer));
    let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(gPush.bricksBuffer));

    StreamVoxelVSMQuad q = workQuads[quadIdx];
    uint physPage = q.packedProjPhys & 0x00ffffffu;
    uint projIdx = q.packedProjPhys >> 24u;
    VirtualShadowMapProjection proj = projections[projIdx];
    StreamVoxelCluster cluster = clusters[q.clusterIndex];
    DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(bricks[q.brickIndex]);

    float3 w0, w1, w2, w3;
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

    float4x4 invM;
    float3 invR0, invR1, invR2;
    bool validTransform = invertProjection4x4(proj, invM) && invertVoxelBasis3x3(w0, w1, w2, invR0, invR1, invR2);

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
