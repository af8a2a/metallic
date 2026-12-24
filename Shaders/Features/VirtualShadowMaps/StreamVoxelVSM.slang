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
// 1. Compute (vsmVoxelBuildWorkMain): projects each visible 4x4x4 Brick against
//    all active VSM projection levels (fine clipmaps/mips + coarse page) and
//    emits one StreamVoxelVSMQuad per overlapped resident dirty physical page.
// 2. Mesh + Fragment (vsmVoxelShadowMeshMain / vsmVoxelShadowFragMain):
//    draws each Brick quad directly into VSM's D32_SFLOAT physical atlas with
//    hardware reverse-Z CompareOp::GreaterEqual, evaluating branchless 10-step
//    4x4x4 DDA per texel to merge seamlessly with triangle VSM shadows.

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

void emitVSMVoxelInstanceQuads(
    uint instIdx,
    bool isDynamicProxy,
    StreamVoxelInstance inst,
    uint lane,
    StructuredBuffer<StreamVoxelCluster> clusters,
    StructuredBuffer<StreamVoxelBrick> bricks,
    StructuredBuffer<VirtualShadowMapProjection> projections,
    StructuredBuffer<uint4> pages,
    RWStructuredBuffer<StreamVoxelVSMQuad> workQuads,
    RWStructuredBuffer<uint4> drawIndirect)
{
    if ((inst.flags & kStreamVoxelInstFlagVisible) == 0u || inst.clusterIndex >= gPush.clusterCount) {
        return;
    }
    StreamVoxelCluster cluster = clusters[inst.clusterIndex];
    if (cluster.brickCount == 0u || cluster.voxelSize <= 0.0) { return; }

    float3 w0 = float3(inst.currWorld0[0], inst.currWorld0[1], inst.currWorld0[2]);
    float3 w1 = float3(inst.currWorld1[0], inst.currWorld1[1], inst.currWorld1[2]);
    float3 w2 = float3(inst.currWorld2[0], inst.currWorld2[1], inst.currWorld2[2]);
    float3 w3 = float3(inst.currWorld3[0], inst.currWorld3[1], inst.currWorld3[2]);
    float voxelSize = cluster.voxelSize;
    uint encodedInstIdx = isDynamicProxy ? (instIdx | kStreamVoxelDynamicInstBit) : instIdx;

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

        // Test every active VSM projection level (0..clipmapCount-1 fine levels + clipmapCount coarse page).
        uint totalLevels = gPush.clipmapCount + 1u;
        for (uint level = 0u; level < totalLevels; ++level) {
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

                    uint slot = 0u;
                    InterlockedAdd(drawIndirect[0].x, 1u, slot);
                    if (slot < gPush.workQuadCapacity) {
                        StreamVoxelVSMQuad q;
                        q.voxelInstanceIndex = encodedInstIdx;
                        q.brickIndex = brickIdx;
                        q.clusterIndex = inst.clusterIndex;
                        q.projectionIndex = level;
                        q.physicalPage = entry.x;
                        q.virtualPage = vPage;
                        q.ndcMinX = qMin.x;
                        q.ndcMinY = qMin.y;
                        q.ndcMaxX = qMax.x;
                        q.ndcMaxY = qMax.y;
                        q.reserved0 = 0u;
                        q.reserved1 = 0u;
                        workQuads[slot] = q;
                    } else {
                        InterlockedAdd(drawIndirect[1].x, 1u);
                    }
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void vsmVoxelBuildWorkMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex)
{
    let drawIndirect = resolveUniform(ResourceHandle<RWStructuredBuffer<uint4>>(gPush.drawIndirectBuffer));

    if (gPush.phase == 0u) {
        if (groupID.x == 0u && lane == 0u) {
            drawIndirect[0] = uint4(0u, 1u, 1u, 0u); // VkDrawMeshTasksIndirectCommandEXT {groupCountX, 1, 1}
            drawIndirect[1] = uint4(0u, 0u, 0u, 0u); // overflow counter
        }
        return;
    }

    if (gPush.phase == 3u) {
        if (groupID.x == 0u && lane == 0u) {
            uint rawCount = drawIndirect[0].x;
            uint clamped = min(rawCount, min(gPush.workQuadCapacity, 65535u));
            drawIndirect[0].x = clamped;
            drawIndirect[0].y = 1u;
            drawIndirect[0].z = 1u;
            drawIndirect[0].w = rawCount; // preserve exact emitted count for telemetry
        }
        return;
    }

    uint instIdx = groupID.x + groupID.y * 65535u;
    let clusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.clustersBuffer));
    let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(gPush.bricksBuffer));
    let projections = resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjection>>(gPush.projectionsBuffer));
    let pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(gPush.pagesBuffer));
    let workQuads = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelVSMQuad>>(gPush.workQuadsBuffer));

    if (gPush.phase == 1u) {
        if (instIdx >= gPush.staticInstanceCount || gPush.instancesBuffer == 0xffffffffu) { return; }
        let instances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.instancesBuffer));
        emitVSMVoxelInstanceQuads(instIdx, false, instances[instIdx], lane,
            clusters, bricks, projections, pages, workQuads, drawIndirect);
        return;
    }

    if (gPush.phase == 2u) {
        if (gPush.voxelStatsBuffer == 0xffffffffu || gPush.dynamicInstancesBuffer == 0xffffffffu) { return; }
        let stats = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelRasterStats>>(gPush.voxelStatsBuffer));
        uint dynamicCount = min(stats[0].assemblyVoxelProxies, gPush.dynamicInstanceCapacity);
        if (instIdx >= dynamicCount) { return; }
        let dynamicInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.dynamicInstancesBuffer));
        emitVSMVoxelInstanceQuads(instIdx, true, dynamicInstances[instIdx], lane,
            clusters, bricks, projections, pages, workQuads, drawIndirect);
    }
}

struct VSMVoxelMeshVertex
{
    float4 position : SV_Position;
    float2 projNDC : TEXCOORD0;
    nointerpolation uint quadIndex : TEXCOORD1;
};

#if VSM_SHARED_PHYSICAL_POOL
struct VSMVoxelMeshPrimitive
{
    uint layer : SV_RenderTargetArrayIndex;
};
#endif

[shader("mesh")]
[numthreads(4, 1, 1)]
[outputtopology("triangle")]
void vsmVoxelShadowMeshMain(
    uint3 groupID : SV_GroupID,
    uint lane : SV_GroupIndex,
    out vertices VSMVoxelMeshVertex vertices[4],
    out indices uint3 triangles[2]
#if VSM_SHARED_PHYSICAL_POOL
    , out primitives VSMVoxelMeshPrimitive primitives[2]
#endif
)
{
    uint quadIdx = groupID.x;
    if (quadIdx >= gPush.workQuadCapacity) {
        SetMeshOutputCounts(0u, 0u);
        return;
    }
    let workQuads = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelVSMQuad>>(gPush.workQuadsBuffer));
    let projections = resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjection>>(gPush.projectionsBuffer));
    StreamVoxelVSMQuad q = workQuads[quadIdx];
    VirtualShadowMapProjection proj = projections[q.projectionIndex];

    SetMeshOutputCounts(4u, 2u);

    float4 pageBounds = vsmVoxelPageBounds(q.virtualPage, proj);
    float2 pageExtent = max(pageBounds.zw - pageBounds.xy, float2(1e-6, 1e-6));

    uint physX = q.physicalPage % gPush.physicalPagesX;
    uint physY = q.physicalPage / gPush.physicalPagesX;
#if VSM_SHARED_PHYSICAL_POOL
    uint atlasLayer = physY / gPush.physicalPagesY;
    physY = physY % gPush.physicalPagesY;
#endif

    float2 cornerNDC = float2(
        (lane & 1u) != 0u ? q.ndcMaxX : q.ndcMinX,
        (lane >> 1u) != 0u ? q.ndcMaxY : q.ndcMinY);
    float2 pageUV = saturate((cornerNDC - pageBounds.xy) / pageExtent);
    float2 atlasNDC = (float2(float(physX), float(physY)) + pageUV) *
        (2.0 / float2(float(gPush.physicalPagesX), float(gPush.physicalPagesY))) - 1.0;

    vertices[lane].position = float4(atlasNDC, 0.5, 1.0);
    vertices[lane].projNDC = cornerNDC;
    vertices[lane].quadIndex = quadIdx;

    if (lane < 2u) {
        triangles[lane] = lane == 0u ? uint3(0u, 2u, 1u) : uint3(1u, 2u, 3u);
#if VSM_SHARED_PHYSICAL_POOL
        primitives[lane].layer = atlasLayer;
#endif
    }
}

[shader("fragment")]
float vsmVoxelShadowFragMain(VSMVoxelMeshVertex input) : SV_Depth
{
    let workQuads = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelVSMQuad>>(gPush.workQuadsBuffer));
    let projections = resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjection>>(gPush.projectionsBuffer));
    let clusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.clustersBuffer));
    let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(gPush.bricksBuffer));

    StreamVoxelVSMQuad q = workQuads[input.quadIndex];
    VirtualShadowMapProjection proj = projections[q.projectionIndex];

    float4x4 invM;
    if (!invertProjection4x4(proj, invM)) { discard; }

    float4 nearH = mul(invM, float4(input.projNDC.x, input.projNDC.y, 1.0, 1.0));
    float4 farH  = mul(invM, float4(input.projNDC.x, input.projNDC.y, 0.0, 1.0));
    if (abs(nearH.w) < 1e-7 || abs(farH.w) < 1e-7) { discard; }

    float3 roWorld = nearH.xyz / nearH.w;
    float3 farWorld = farH.xyz / farH.w;
    float3 raySpan = farWorld - roWorld;
    float spanLen = length(raySpan);
    if (spanLen < 1e-6) { discard; }
    float3 rdWorld = raySpan / spanLen;

    bool isDynamic = (q.voxelInstanceIndex & kStreamVoxelDynamicInstBit) != 0u;
    uint rawInstIdx = q.voxelInstanceIndex & ~kStreamVoxelDynamicInstBit;
    StreamVoxelInstance inst;
    if (isDynamic) {
        let dynInsts = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.dynamicInstancesBuffer));
        inst = dynInsts[rawInstIdx];
    } else {
        let staticInsts = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.instancesBuffer));
        inst = staticInsts[rawInstIdx];
    }

    StreamVoxelCluster cluster = clusters[q.clusterIndex];
    DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(bricks[q.brickIndex]);

    float3 w0 = float3(inst.currWorld0[0], inst.currWorld0[1], inst.currWorld0[2]);
    float3 w1 = float3(inst.currWorld1[0], inst.currWorld1[1], inst.currWorld1[2]);
    float3 w2 = float3(inst.currWorld2[0], inst.currWorld2[1], inst.currWorld2[2]);
    float3 w3 = float3(inst.currWorld3[0], inst.currWorld3[1], inst.currWorld3[2]);

    float3 invR0, invR1, invR2;
    if (!invertVoxelBasis3x3(w0, w1, w2, invR0, invR1, invR2)) { discard; }

    float rcpVoxelSize = 1.0 / max(cluster.voxelSize, 1e-6);
    float3 relOrigin = roWorld - w3;
    float3 roLocal = float3(dot(invR0, relOrigin), dot(invR1, relOrigin), dot(invR2, relOrigin)) * rcpVoxelSize - float3(brick.startPos);
    float3 rdLocal = float3(dot(invR0, rdWorld), dot(invR1, rdWorld), dot(invR2, rdWorld)) * rcpVoxelSize;

    float bias = 0.02 / max(length(rdLocal), 1e-4);
    uint hitVoxel = 0u;
    float hitT = 0.0;
    if (!streamVoxelTraceBrickDDA(roLocal, rdLocal, brick.reverseBrickBits, brick.brickMax, bias, hitVoxel, hitT)) {
        discard;
    }

    float3 hitWorld = roWorld + rdWorld * hitT;
    float4 hitClip = virtualShadowMapProjectClip(hitWorld, proj);
    if (hitClip.w <= 1e-6) { discard; }
    return saturate(hitClip.z / hitClip.w);
}
