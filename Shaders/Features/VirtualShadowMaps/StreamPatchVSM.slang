#language slang 2026
module StreamPatchVSM;

import ShaderCore;
import GPUDriven;
import VisibilityTessellation;
import VirtualShadowMapCommon;
using Metallic;
using Metallic.GPUDriven;
using Metallic.Shadow;

#ifndef VSM_SHARED_PHYSICAL_POOL
#define VSM_SHARED_PHYSICAL_POOL 0
#endif

[[vk::push_constant]] ConstantBuffer<StreamPatchVSMPush> gPush;

// ============================================================================
// UE6 Nanite Adaptive Micropoly Displacement Phase 3: VirtualShadowMap Shadows
// ============================================================================
// 1. Compute (vsmPatchBuildWorkMain):
//    - Scans stream shadow caster candidates (including off-screen & skinned casters)
//      with displacement-enabled materials.
//    - Evaluates per-patch Niessner-Loop Cone Displacement Bounds in light space.
//    - Adaptively splits triangles in each dirty VSM clipmap's texel space
//      (15-bit dyadic domain, up to maxSplitDepth = 6) and emits per-dirty-page
//      StreamPatchVSMWorkItem entries + VkDrawMeshTasksIndirectCommandEXT.
// 2. Mesh + Fragment (vsmPatchShadowMeshMain / vsmPatchShadowFragMain):
//    - Cooperative LDS vertex displacement + light-space projection directly into
//      VSM's D32_SFLOAT physical page pool with exact per-page UV clipping.

struct VSMStreamInstance
{
    uint primitiveIndex;
    uint materialIndex;
    uint visible;
    uint gpuSceneInstanceIndex;
    float4 world0;
    float4 world1;
    float4 world2;
    float4 world3;
    float4 boundsCenterRadius;
};

struct DecodedVSMTriangle
{
    float3 worldPos[3];
    float3 worldNrm[3];
    float2 uv[3];
    uint materialIndex;
    bool reflected;
};

[ForceInline]
float4 vsmPatchPageBounds(uint virtualPage, VirtualShadowMapProjection proj)
{
    uint local = virtualPage - proj.page.x;
    uint2 page = uint2(local % proj.page.y, local / proj.page.y);
    float step = 2.0 / float(proj.page.y);
    return float4(float2(page) * step - 1.0, float2(page + 1u) * step - 1.0);
}

[ForceInline]
bool decodeVSMDisplacedTriangle(
    uint4 candidate,
    uint triIndex,
    out DecodedVSMTriangle outTri)
{
    outTri = (DecodedVSMTriangle)0;
    let instances = resolveUniform(ResourceHandle<StructuredBuffer<VSMStreamInstance>>(gPush.instancesBuffer));
    VSMStreamInstance inst = instances[candidate.x];
    if (inst.visible == 0u) { return false; }

    let pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.pageBuffer));
    let pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(gPush.pageTableBuffer));
    float3 a, b, c;
    StreamTriangleDecodeContext ctx;
    if (!decodeStreamTriangleAtPage(candidate.y, candidate.z, triIndex,
            pages, pageTable, gPush.pageWordCount, a, b, c, ctx)) {
        return false;
    }

    float3 normals[3];
    float2 uvs[3];
    float4 tangents[3];
    decodeStreamAttributes(pages, ctx, normals, uvs, tangents, true);

    float3 localPos[3] = {a, b, c};
    if (gPush.skinInstancesBuffer != 0xffffffffu && (inst.visible & 2u) == 0u) {
        StreamSkinningInstanceHeader skinHeader =
            loadStreamSkinInstance(gPush.skinInstancesBuffer, inst.gpuSceneInstanceIndex);
        if ((skinHeader.flags & kStreamSkinFlagEnabled) != 0u) {
            StreamSkinningHandles skinHandles;
            skinHandles.instancesBuffer = gPush.skinInstancesBuffer;
            skinHandles.bonesBuffer = gPush.skinBonesBuffer;
            skinHandles.weightsBuffer = gPush.skinWeightsBuffer;
            skinHandles.pageTableBuffer = gPush.skinPageTableBuffer;
            [unroll]
            for (uint i = 0u; i < 3u; ++i) {
                float3 defP, defN, defT;
                deformStreamLocalVertex(skinHandles, skinHeader, candidate.y, ctx.vertices[i], false,
                    localPos[i], normals[i], float3(1.0, 0.0, 0.0), true, defP, defN, defT);
                localPos[i] = defP;
                normals[i] = defN;
            }
        }
    }

    float3 w0 = inst.world0.xyz;
    float3 w1 = inst.world1.xyz;
    float3 w2 = inst.world2.xyz;
    float3 w3 = inst.world3.xyz;
    float3 c0 = cross(w1, w2);
    float3 c1 = cross(w2, w0);
    float3 c2 = cross(w0, w1);
    bool reflected = dot(w0, c0) < 0.0;

    [unroll]
    for (uint i = 0u; i < 3u; ++i) {
        float3 lp = localPos[i];
        outTri.worldPos[i] = w0 * lp.x + w1 * lp.y + w2 * lp.z + w3;
        float3 wn = c0 * normals[i].x + c1 * normals[i].y + c2 * normals[i].z;
        if (reflected) { wn = -wn; }
        outTri.worldNrm[i] = safeNormalize(wn, float3(0.0, 1.0, 0.0));
        outTri.uv[i] = uvs[i];
    }
    outTri.materialIndex = inst.materialIndex;
    outTri.reflected = reflected;
    return true;
}

[ForceInline]
bool projectPatchBoundsToVSMLevel(
    float3 boundsMin,
    float3 boundsMax,
    VirtualShadowMapProjection proj,
    out uint2 outPMin,
    out uint2 outPMax)
{
    outPMin = uint2(0u, 0u);
    outPMax = uint2(0u, 0u);
    uint pagesPerAxis = proj.page.y;
    if (pagesPerAxis == 0u) { return false; }

    bool perspective = proj.metric.w > 0.5;
    float2 ndcMin = float2(1e9, 1e9);
    float2 ndcMax = float2(-1e9, -1e9);
    float zMin = 1e9;
    float zMax = -1e9;
    float wMin = 1e9;
    float wMax = -1e9;

    [unroll]
    for (uint c = 0u; c < 8u; ++c) {
        float3 wp = float3(
            (c & 1u) != 0u ? boundsMax.x : boundsMin.x,
            (c & 2u) != 0u ? boundsMax.y : boundsMin.y,
            (c & 4u) != 0u ? boundsMax.z : boundsMin.z);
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
        ndcMin = min(ndcMin, xy);
        ndcMax = max(ndcMax, xy);
        zMin = min(zMin, z);
        zMax = max(zMax, z);
    }

    if (perspective) {
        if (wMax <= proj.originNear.w) { return false; }
        if (wMin <= proj.originNear.w) {
            ndcMin = float2(-1.0, -1.0);
            ndcMax = float2(1.0, 1.0);
        }
    }
    if (any(ndcMax < -1.0) || any(ndcMin > 1.0) || zMax < 0.0 || zMin > 1.0) {
        return false;
    }

    float texelNdc = 2.0 / float(max(pagesPerAxis * gPush.pageSize, 1u));
    ndcMin = clamp(ndcMin - texelNdc, -1.0, 1.0);
    ndcMax = clamp(ndcMax + texelNdc, -1.0, 1.0);

    float2 pageFMin = (ndcMin * 0.5 + 0.5) * float(pagesPerAxis);
    float2 pageFMax = (ndcMax * 0.5 + 0.5) * float(pagesPerAxis);
    outPMin = uint2(clamp(floor(pageFMin), 0.0, float(pagesPerAxis - 1u)));
    outPMax = uint2(clamp(floor(pageFMax), 0.0, float(pagesPerAxis - 1u)));
    return true;
}

[ForceInline]
uint vsmShadowEdgeRate(
    float3 a,
    float3 b,
    VirtualShadowMapProjection proj,
    float targetTexels,
    uint maximum)
{
    bool perspective = proj.metric.w > 0.5;
    float4 ca = virtualShadowMapProjectClip(a, proj);
    float4 cb = virtualShadowMapProjectClip(b, proj);
    float2 na = perspective ? (ca.xy / max(ca.w, max(proj.originNear.w, 1e-4))) : ca.xy;
    float2 nb = perspective ? (cb.xy / max(cb.w, max(proj.originNear.w, 1e-4))) : cb.xy;
    float virtualRes = float(max(proj.page.y * gPush.pageSize, 1u));
    float edgeTexels = length(nb - na) * 0.5 * virtualRes;
    float rate = ceil(edgeTexels / max(targetTexels, 0.5));
    return uint(clamp(rate, 1.0, float(maximum)));
}

// ============================================================================
// Phase 0/1/2 Compute: Build adaptive per-dirty-page displaced shadow work items
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void vsmPatchBuildWorkMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex)
{
    let drawIndirect = resolveUniform(ResourceHandle<RWStructuredBuffer<uint4>>(gPush.drawIndirectBuffer));
    let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamPatchVSMStats>>(gPush.statsBuffer));

    if (gPush.phase == 0u) {
        if (groupID.x == 0u && lane == 0u) {
            drawIndirect[0] = uint4(0u, 1u, 1u, 0u);
            drawIndirect[1] = uint4(0u, 0u, 0u, 0u);
            stats[0].evaluatedClusters = 0u;
            stats[0].evaluatedRootTriangles = 0u;
            stats[0].emittedWorkItems = 0u;
            stats[0].dicedShadowTriangles = 0u;
            stats[0].dirtyPagesHit = 0u;
            stats[0].overflowItems = 0u;
            stats[0].maxSplitDepthReached = 0u;
            stats[0].reserved0 = 0u;
        }
        return;
    }

    if (gPush.phase == 2u) {
        if (groupID.x == 0u && lane == 0u) {
            uint rawCount = drawIndirect[0].x;
            uint clamped = min(rawCount, min(gPush.workItemCapacity, 65535u));
            drawIndirect[0].x = clamped;
            drawIndirect[0].y = 1u;
            drawIndirect[0].z = 1u;
            drawIndirect[0].w = rawCount;
        }
        return;
    }

    // Phase 1: 1 workgroup per stream candidate cluster; 64 lanes stride over triangles.
    uint candidateIndex = groupID.x + groupID.y * 65535u;
    if (candidateIndex >= gPush.candidateCount) { return; }

    let candidates = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(gPush.candidatesBuffer));
    uint4 candidate = candidates[candidateIndex];
    let instances = resolveUniform(ResourceHandle<StructuredBuffer<VSMStreamInstance>>(gPush.instancesBuffer));
    VSMStreamInstance inst = instances[candidate.x];
    if (inst.visible == 0u) { return; }

    let tessData = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.tessellationBuffer));
    TessMaterial mat = tessMaterial(tessData, inst.materialIndex);
    if (mat.enabled == 0u) { return; }

    // Validate resident page & read cluster triangle count.
    let pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(gPush.pageTableBuffer));
    uint ptCount, ptStride;
    pageTable.GetDimensions(ptCount, ptStride);
    if (candidate.y >= ptCount) { return; }
    uint entry = pageTable[candidate.y].x;
    if ((entry & 7u) != 2u && (entry & 7u) != 3u) { return; }
    uint pageWord = (entry & 0xfffffff8u) / 4u;
    if (pageWord > gPush.pageWordCount || gPush.pageWordCount - pageWord < 28u) { return; }
    let pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.pageBuffer));
    uint payloadBytes = pages[pageWord + 12u];
    uint clusterOffsetBytes = pages[pageWord + 9u];
    if (payloadBytes < 112u || candidate.z >= pages[pageWord + 2u] || clusterOffsetBytes > payloadBytes) { return; }
    uint clusterWord = pageWord + clusterOffsetBytes / 4u + candidate.z * 24u;
    uint triCount = pages[clusterWord + 3u];

    if (lane == 0u) {
        InterlockedAdd(stats[0].evaluatedClusters, 1u);
    }

    let projections = resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjection>>(gPush.projectionsBuffer));
    let vsmPages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(gPush.pagesBuffer));
    let workItems = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamPatchVSMWorkItem>>(gPush.workItemsBuffer));

    float targetTexels = max(float(gPush.packedParams & 0xffffu) / 256.0, 0.5);
    uint maxSplitDepth = min((gPush.packedParams >> 16u) & 0xffu, 5u);
    uint maxFactor = clamp((gPush.packedParams >> 24u) & 0xffu, 1u, 8u);
    float d0 = -mat.centre * mat.magnitude;
    float d1 = (1.0 - mat.centre) * mat.magnitude;
    float dispMin = min(d0, d1);
    float dispMax = max(d0, d1);
    uint totalLevels = gPush.clipmapCount + 1u;

    for (uint tri = lane; tri < triCount; tri += 64u) {
        DecodedVSMTriangle src;
        if (!decodeVSMDisplacedTriangle(candidate, tri, src)) { continue; }
        InterlockedAdd(stats[0].evaluatedRootTriangles, 1u);

        // Compute root triangle Cone Displacement Bounds once for fast level/page rejection.
        float3 rootMin = min(src.worldPos[0], min(src.worldPos[1], src.worldPos[2]));
        float3 rootMax = max(src.worldPos[0], max(src.worldPos[1], src.worldPos[2]));
        float3 rootAvgN = safeNormalize(src.worldNrm[0] + src.worldNrm[1] + src.worldNrm[2], src.worldNrm[0]);
        float rootConeCos = min(dot(rootAvgN, src.worldNrm[0]),
            min(dot(rootAvgN, src.worldNrm[1]), dot(rootAvgN, src.worldNrm[2])));
        streamPatchDisplaceBounds(rootAvgN, rootConeCos, dispMin, dispMax, rootMin, rootMax);

        for (uint level = 0u; level < totalLevels; ++level) {
            VirtualShadowMapProjection proj = projections[level];
            uint2 rootPMin, rootPMax;
            if (!projectPatchBoundsToVSMLevel(rootMin, rootMax, proj, rootPMin, rootPMax)) { continue; }

            // Quick dirty-page existence check before running adaptive subdivision on this level.
            bool anyDirty = false;
            for (uint py = rootPMin.y; py <= rootPMax.y && !anyDirty; ++py) {
                for (uint px = rootPMin.x; px <= rootPMax.x; ++px) {
                    uint vp = proj.page.x + py * proj.page.y + px;
                    if (vp < gPush.totalPages) {
                        uint4 pe = vsmPages[vp];
                        if ((pe.y & 2u) != 0u && (pe.w & gPush.dirtyBitMask) != 0u && pe.x < gPush.physicalPageCount) {
                            anyDirty = true;
                            break;
                        }
                    }
                }
            }
            if (!anyDirty) { continue; }

            // Texel-adaptive bounded DFS recursive dyadic split (15-bit BarycentricMax = 32768).
            // Stack holds at most 1 + 3 * maxSplitDepth (max 16) nodes.
            uint4 stack[16];
            stack[0] = uint4(0u, kStreamPatchBaryMax, kStreamPatchBaryMax << 16u, 0u);
            uint sp = 1u;

            while (sp > 0u) {
                uint4 node = stack[--sp];
                uint3 patchBary = node.xyz;
                uint depth = node.w;

                float3 corners[3];
                float3 patchNormals[3];
                float3 bMin = float3(1e30, 1e30, 1e30);
                float3 bMax = float3(-1e30, -1e30, -1e30);
                float3 avgN = float3(0.0, 0.0, 0.0);

                [unroll]
                for (uint i = 0u; i < 3u; ++i) {
                    float3 b3 = unpackStreamPatchBary(patchBary[i]);
                    corners[i] = evalStreamPatchCorner(patchBary[i], src.worldPos);
                    bMin = min(bMin, corners[i]);
                    bMax = max(bMax, corners[i]);
                    patchNormals[i] = safeNormalize(
                        src.worldNrm[0] * b3.x + src.worldNrm[1] * b3.y + src.worldNrm[2] * b3.z,
                        src.worldNrm[0]);
                    avgN += patchNormals[i];
                }
                avgN = safeNormalize(avgN, patchNormals[0]);
                float coneCos = min(dot(avgN, patchNormals[0]),
                    min(dot(avgN, patchNormals[1]), dot(avgN, patchNormals[2])));
                streamPatchDisplaceBounds(avgN, coneCos, dispMin, dispMax, bMin, bMax);

                uint2 pMin, pMax;
                if (!projectPatchBoundsToVSMLevel(bMin, bMax, proj, pMin, pMax)) { continue; }

                // Evaluate symmetric light-space texel edge rates.
                uint3 rates;
                uint splitMask = 0u;
                [unroll]
                for (uint e = 0u; e < 3u; ++e) {
                    uint eNext = (e + 1u) % 3u;
                    uint rate = vsmShadowEdgeRate(corners[e], corners[eNext], proj, targetTexels, maxFactor + 1u);
                    rates[e] = min(rate, maxFactor);
                    if (depth < maxSplitDepth && rate > maxFactor) {
                        uint bA = patchBary[e];
                        uint bB = patchBary[eNext];
                        int du = abs(int(bA & 0xffffu) - int(bB & 0xffffu));
                        int dv = abs(int(bA >> 16u) - int(bB >> 16u));
                        if (max(du, dv) >= 2) { splitMask |= (1u << e); }
                    }
                }

                if (splitMask != 0u && sp + 4u <= 16u) {
                    uint3 children[4];
                    uint childCount = splitStreamPatchChildren(patchBary, splitMask, children);
                    for (uint ci = childCount; ci > 0u; --ci) {
                        stack[sp++] = uint4(children[ci - 1u], depth + 1u);
                    }
                    continue;
                }

                // Leaf patch: emit one work item per overlapped resident dirty physical page.
                uint4 pattern = tessPattern(tessData, clamp(rates, 1u, 8u));
                uint dicedTris = pattern.w;
                uint packedRatesAndMat =
                    ((rates.x & 0xfu) << 0u) |
                    ((rates.y & 0xfu) << 4u) |
                    ((rates.z & 0xfu) << 8u) |
                    ((src.materialIndex & 0xffffu) << 16u);
                InterlockedMax(stats[0].maxSplitDepthReached, depth);

                for (uint py = pMin.y; py <= pMax.y; ++py) {
                    for (uint px = pMin.x; px <= pMax.x; ++px) {
                        uint vp = proj.page.x + py * proj.page.y + px;
                        if (vp >= gPush.totalPages) { continue; }
                        uint4 pe = vsmPages[vp];
                        if ((pe.y & 2u) == 0u || (pe.w & gPush.dirtyBitMask) == 0u || pe.x >= gPush.physicalPageCount) {
                            continue;
                        }
                        uint slot = 0u;
                        InterlockedAdd(drawIndirect[0].x, 1u, slot);
                        InterlockedAdd(stats[0].dirtyPagesHit, 1u);
                        if (slot < gPush.workItemCapacity) {
                            // Scalar field writes for Native Descriptor Heap (VK_EXT_descriptor_heap) safety.
                            workItems[slot].candidateIndex = candidateIndex;
                            workItems[slot].triIndex = tri;
                            workItems[slot].bary0 = patchBary.x;
                            workItems[slot].bary1 = patchBary.y;
                            workItems[slot].bary2 = patchBary.z;
                            workItems[slot].projectionIndex = level;
                            workItems[slot].virtualPage = vp;
                            workItems[slot].physicalPage = pe.x;
                            workItems[slot].packedRatesAndMat = packedRatesAndMat;
                            workItems[slot].reserved0 = 0u;
                            workItems[slot].reserved1 = 0u;
                            workItems[slot].reserved2 = 0u;
                            InterlockedAdd(stats[0].emittedWorkItems, 1u);
                            InterlockedAdd(stats[0].dicedShadowTriangles, dicedTris);
                        } else {
                            InterlockedAdd(drawIndirect[1].x, 1u);
                            InterlockedAdd(stats[0].overflowItems, 1u);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Phase 3 Mesh + Fragment: Direct VSM Physical Page Depth Rasterization
// ============================================================================
struct VSMPatchMeshVertex
{
    float4 position : SV_Position;
    [vk::location(0)] float2 pageUV : TEXCOORD0;
};

#if VSM_SHARED_PHYSICAL_POOL
struct VSMPatchMeshPrimitive
{
    uint layer : SV_RenderTargetArrayIndex;
};
#endif

groupshared float3 g_VsmWorld[3];
groupshared float3 g_VsmNormal[3];
groupshared float2 g_VsmUv[3];
groupshared uint3  g_VsmPatchBary;
groupshared uint3  g_VsmRates;
groupshared uint4  g_VsmPattern;
groupshared uint   g_VsmMaterial;
groupshared uint   g_VsmProjIndex;
groupshared uint   g_VsmVirtualPage;
groupshared uint   g_VsmPhysicalPage;
groupshared uint   g_VsmFlags; // bit 0: valid, bit 1: reflected

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void vsmPatchShadowMeshMain(
    uint3 groupID : SV_GroupID,
    uint lane : SV_GroupIndex,
    out vertices VSMPatchMeshVertex vertices[64],
    out indices uint3 triangles[128]
#if VSM_SHARED_PHYSICAL_POOL
    , out primitives VSMPatchMeshPrimitive primitives[128]
#endif
)
{
    let tessData = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.tessellationBuffer));
    if (lane == 0u) {
        g_VsmFlags = 0u;
        uint itemIdx = groupID.x;
        if (itemIdx < gPush.workItemCapacity) {
            let workItems = resolveUniform(ResourceHandle<StructuredBuffer<StreamPatchVSMWorkItem>>(gPush.workItemsBuffer));
            StreamPatchVSMWorkItem item = workItems[itemIdx];
            let candidates = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(gPush.candidatesBuffer));
            DecodedVSMTriangle src;
            if (item.candidateIndex < gPush.candidateCount &&
                decodeVSMDisplacedTriangle(candidates[item.candidateIndex], item.triIndex, src)) {
                g_VsmWorld[0] = src.worldPos[0];
                g_VsmWorld[1] = src.worldPos[1];
                g_VsmWorld[2] = src.worldPos[2];
                g_VsmNormal[0] = src.worldNrm[0];
                g_VsmNormal[1] = src.worldNrm[1];
                g_VsmNormal[2] = src.worldNrm[2];
                g_VsmUv[0] = src.uv[0];
                g_VsmUv[1] = src.uv[1];
                g_VsmUv[2] = src.uv[2];
                g_VsmPatchBary = uint3(item.bary0, item.bary1, item.bary2);
                g_VsmRates = clamp(uint3(
                    (item.packedRatesAndMat >> 0u) & 0xfu,
                    (item.packedRatesAndMat >> 4u) & 0xfu,
                    (item.packedRatesAndMat >> 8u) & 0xfu), 1u, 8u);
                g_VsmPattern = tessPattern(tessData, g_VsmRates);
                g_VsmMaterial = item.packedRatesAndMat >> 16u;
                g_VsmProjIndex = item.projectionIndex;
                g_VsmVirtualPage = item.virtualPage;
                g_VsmPhysicalPage = item.physicalPage;
                g_VsmFlags = 1u | (src.reflected ? 2u : 0u);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if ((g_VsmFlags & 1u) == 0u) {
        SetMeshOutputCounts(0u, 0u);
        return;
    }

    uint vertCount = min(g_VsmPattern.y, 64u);
    uint triCount = min(g_VsmPattern.w, 128u);
    SetMeshOutputCounts(vertCount, triCount);

    let projections = resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjection>>(gPush.projectionsBuffer));
    VirtualShadowMapProjection proj = projections[g_VsmProjIndex];
    TessMaterial mat = tessMaterial(tessData, g_VsmMaterial);
    bool perspective = proj.metric.w > 0.5;
    bool reflected = (g_VsmFlags & 2u) != 0u;

    float4 pageBounds = vsmPatchPageBounds(g_VsmVirtualPage, proj);
    float2 pageExtent = max(pageBounds.zw - pageBounds.xy, float2(1e-6, 1e-6));
    uint physX = g_VsmPhysicalPage % gPush.physicalPagesX;
    uint physY = g_VsmPhysicalPage / gPush.physicalPagesX;
#if VSM_SHARED_PHYSICAL_POOL
    uint atlasLayer = physY / gPush.physicalPagesY;
    physY = physY % gPush.physicalPagesY;
#endif
    float2 atlasScale = 2.0 / float2(float(gPush.physicalPagesX), float(gPush.physicalPagesY));

    if (lane < vertCount) {
        float3 localBary = tessBary(tessData, g_VsmPattern, lane);
        float3 bary = streamPatchLeafDomain(localBary, g_VsmRates, g_VsmPatchBary, g_VsmWorld);
        float3 p, n;
        float2 uv;
        tessSourceDomain(bary, g_VsmWorld, g_VsmNormal, g_VsmUv, p, n, uv);
        p += n * tessHeight(mat, uv);

        float4 clip = virtualShadowMapProjectClip(p, proj);
        float invW = perspective ? (1.0 / max(clip.w, 1e-6)) : 1.0;
        float2 ndc = clip.xy * invW;
        float depth = saturate(clip.z * invW);
        float2 pageUV = (ndc - pageBounds.xy) / pageExtent;
        float2 atlasNDC = (float2(float(physX), float(physY)) + pageUV) * atlasScale - 1.0;
        vertices[lane].position = float4(atlasNDC, depth, 1.0);
        vertices[lane].pageUV = pageUV;
    }

    for (uint t = lane; t < triCount; t += 64u) {
        uint3 tri = tessTriangle(tessData, g_VsmPattern, t);
        triangles[t] = reflected ? tri.xzy : tri;
#if VSM_SHARED_PHYSICAL_POOL
        primitives[t].layer = atlasLayer;
#endif
    }
}

[shader("fragment")]
void vsmPatchShadowFragMain(VSMPatchMeshVertex input)
{
    if (any(input.pageUV < 0.0) || any(input.pageUV > 1.0)) {
        discard;
    }
}
