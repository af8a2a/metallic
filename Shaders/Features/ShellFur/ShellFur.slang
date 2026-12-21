#language slang 2026
module ShellFur;

import ShaderCore;
import VirtualShadowMapWorld;
import RTXCRHair;
import ParameterRoot;

using Metallic;
using Metallic.Shadow;

#include "../../../Source/Runtime/Render/Core/ShellFurParameters.h"
__include "ShellFurCommon.slang";

struct ShellFurTaskPayload
{
    uint clusterIndex;
    uint activeShells;
    uint maxShells;
    uint fixedLayerIndex; // Used in renderMode==1 (height-monotonic global layer order via Task gid.y)
};

struct ShellFurMeshVertex
{
    float4 position : SV_Position;
    [vk::location(0)] float3 worldPos : TEXCOORD0;
    [vk::location(1)] float3 macroNormalW : TEXCOORD1;
    [vk::location(2)] float3 hairTangentW : TEXCOORD2;
    [vk::location(3)] float3 tangentW : TEXCOORD3;
    [vk::location(4)] float3 bitangentW : TEXCOORD4;
    [vk::location(5)] float2 uv : TEXCOORD5;
    [vk::location(6)] float shellHeight : TEXCOORD6;
    [vk::location(7)] nointerpolation uint instanceIndex : TEXCOORD7;
    [vk::location(8)] nointerpolation float shellDh : TEXCOORD8;
    [vk::location(9)] nointerpolation float lodRatio : TEXCOORD9;
};

struct ShellFurFinTaskPayload
{
    uint finClusterIndex;
    uint activeEdgeCount;
    uint edgeIndices[16];
    float edgeFades[16];
};

struct ShellFurFinVertex
{
    float4 position : SV_Position;
    [vk::location(0)] float3 worldPos : TEXCOORD0;
    [vk::location(1)] float3 macroNormalW : TEXCOORD1;
    [vk::location(2)] float3 hairTangentW : TEXCOORD2;
    [vk::location(3)] float2 uv : TEXCOORD3;
    [vk::location(4)] float finHeight : TEXCOORD4;
    [vk::location(5)] float finArcCoord : TEXCOORD5;
    [vk::location(6)] nointerpolation float finFade : TEXCOORD6;
    [vk::location(7)] nointerpolation uint instanceIndex : TEXCOORD7;
};

struct ShellFurDeferredOut
{
    uint4 furVis0 : SV_Target0;   // x: (inst+1) | (var8<<16) | (cov8<<24), y: packedNormal, z: packedTangent, w: packedHalf2(uv)
    float4 furVis1 : SV_Target1;  // xyz: worldPos, w: hitShellHeight
};

groupshared ShellFurTaskPayload gsShellFurPayload;
groupshared ShellFurFinTaskPayload gsShellFurFinPayload;
groupshared uint gsFinActiveCount;
groupshared uint gsFinClusterVisible;
groupshared float gsFinLodFade;

// Task Shader: 1 workgroup per ShellFurCluster (x) [and globalLayer (y) in Alpha-Blend mode].
// Performs frustum culling + screen-space fur-length adaptive shell LOD with height-monotonic blend mapping.
[shader("amplification")]
[numthreads(1, 1, 1)]
void shellFurTaskMain(uint3 gid : SV_GroupID)
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    uint clusterIndex = gid.x;
    if (clusterIndex >= p.clusterCount) {
        DispatchMesh(0u, 1u, 1u, gsShellFurPayload);
        return;
    }

    // In FinsOnly debug view (6), skip shells cleanly so only Silhouette Fins render.
    if (p.debugView == 6u) {
        DispatchMesh(0u, 1u, 1u, gsShellFurPayload);
        return;
    }

    ShellFurCluster cluster = p.clusters.load(clusterIndex);
    uint instIndex = cluster.meta.x;
    if (instIndex >= p.instanceCount) {
        DispatchMesh(0u, 1u, 1u, gsShellFurPayload);
        return;
    }

    ShellFurInstanceGPU inst = p.instances.load(instIndex);
    if (inst.modeFlags.w == 0u || inst.modeFlags.x == 0u || inst.shellParams0.x <= 1e-5) {
        DispatchMesh(0u, 1u, 1u, gsShellFurPayload);
        return;
    }

    ShellFurCamera cam = p.camera.load(0);
    float3 worldCenter = sfTransformPoint(
        inst.worldRow0, inst.worldRow1, inst.worldRow2, cluster.localBoundingSphere.xyz);
    float worldScale = sfMaxScale3(inst.worldRow0, inst.worldRow1, inst.worldRow2);
    float furLen = inst.shellParams0.x;
    float worldRadius = cluster.localBoundingSphere.w * worldScale + furLen * 1.65;

    float3 rel = worldCenter - cam.eyeNear.xyz;
    float viewZ = dot(rel, cam.forwardFar.xyz);
    float zNear = max(cam.eyeNear.w, 1e-4);
    float zFar = max(cam.forwardFar.w, zNear + 1e-3);

    // 1. Conservative frustum culling against fur-expanded sphere.
    if (viewZ + worldRadius < zNear || viewZ - worldRadius > zFar) {
        if (p.hasStatsBuffer != 0u && gid.y == 0u) {
            InterlockedAdd(resolveUniform(p.statsBuffer)[2], 1u);
        }
        DispatchMesh(0u, 1u, 1u, gsShellFurPayload);
        return;
    }

    bool isOrtho = cam.rightTan.w < 0.0;
    float halfH = isOrtho ? (-cam.rightTan.w) : (max(viewZ, zNear) * cam.rightTan.w);
    float halfW = halfH * max(cam.upAspect.w, 1e-3);
    float viewX = abs(dot(rel, cam.rightTan.xyz));
    float viewY = abs(dot(rel, cam.upAspect.xyz));
    if (viewX > halfW + worldRadius * 1.35 || viewY > halfH + worldRadius * 1.35) {
        if (p.hasStatsBuffer != 0u && gid.y == 0u) {
            InterlockedAdd(resolveUniform(p.statsBuffer)[2], 1u);
        }
        DispatchMesh(0u, 1u, 1u, gsShellFurPayload);
        return;
    }

    // 2. Conservative Cluster Normal-Cone Backface Culling (preserves grazing silhouettes via 0.22 rad bend margin).
    if (p.enableNormalConeCull != 0u && cluster.normalCone.w < 1.45) {
        float3 coneAxisW = sfSafeNormalize(
            sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, cluster.normalCone.xyz),
            float3(0.0, 1.0, 0.0));
        if (sfIsNormalConeBackfacing(worldCenter, worldRadius, coneAxisW, cluster.normalCone.w, cam.eyeNear.xyz, 0.22)) {
            if (p.hasStatsBuffer != 0u && gid.y == 0u) {
                InterlockedAdd(resolveUniform(p.statsBuffer)[4], 1u);
            }
            DispatchMesh(0u, 1u, 1u, gsShellFurPayload);
            return;
        }
    }

    // 3. Conservative Previous-Frame Reversed-Z HZB Occlusion Culling.
    if (p.enableHzbCull != 0u && p.hasPrevHzb != 0u) {
        float3 prevWorldCenter = sfTransformPoint(
            inst.prevWorldRow0, inst.prevWorldRow1, inst.prevWorldRow2, cluster.localBoundingSphere.xyz);
        if (sfIsOccludedByPrevHzb(p, cam, prevWorldCenter, worldRadius)) {
            if (p.hasStatsBuffer != 0u && gid.y == 0u) {
                InterlockedAdd(resolveUniform(p.statsBuffer)[5], 1u);
            }
            DispatchMesh(0u, 1u, 1u, gsShellFurPayload);
            return;
        }
    }

    uint maxShells = clamp(inst.modeFlags.x, 1u, kShellFurMaxShellCount);
    uint activeShells = maxShells;
    if (p.enableAdaptiveLod != 0u && p.height > 0u) {
        // Measure projected fur length at the cluster's nearest point to camera so close clusters stay full quality.
        float viewZNear = max(viewZ - cluster.localBoundingSphere.w * worldScale, zNear);
        float halfHNear = isOrtho ? (-cam.rightTan.w) : (viewZNear * cam.rightTan.w);
        float projectedFurPixels = (furLen / max(2.0 * halfHNear, 1e-4)) * float(p.height);
        float lodFullPx = max(inst.finLodParams.z, 2.0);
        float lodCullPx = max(inst.finLodParams.w, 0.0);
        if (projectedFurPixels < lodCullPx) {
            if (p.hasStatsBuffer != 0u && gid.y == 0u) {
                InterlockedAdd(resolveUniform(p.statsBuffer)[2], 1u);
            }
            DispatchMesh(0u, 1u, 1u, gsShellFurPayload);
            return;
        }
        float lodT = saturate((projectedFurPixels - lodCullPx) / max(lodFullPx - lodCullPx, 1.0));
        uint minShells = (projectedFurPixels < 2.2) ? 1u : 4u;
        activeShells = clamp(uint(ceil(lerp(float(minShells), float(maxShells), sqrt(lodT)))), minShells, maxShells);
    }

    gsShellFurPayload.clusterIndex = clusterIndex;
    gsShellFurPayload.activeShells = activeShells;
    gsShellFurPayload.maxShells = maxShells;
    if (p.renderMode == 1u) {
        // Hardware Alpha-Blend: height-monotonic global layer mapping guarantees layer height h advances
        // in lockstep across neighboring clusters even when their adaptive activeShells differ!
        uint globalLayer = gid.y;
        uint slot = (globalLayer * activeShells) / maxShells;
        uint prevSlot = (globalLayer > 0u) ? (((globalLayer - 1u) * activeShells) / maxShells) : 0xFFFFFFFFu;
        if (globalLayer >= maxShells || slot == prevSlot || slot >= activeShells) {
            DispatchMesh(0u, 1u, 1u, gsShellFurPayload);
            return;
        }
        if (p.hasStatsBuffer != 0u) {
            InterlockedAdd(resolveUniform(p.statsBuffer)[0], 1u);
            if (slot == 0u) {
                InterlockedAdd(resolveUniform(p.statsBuffer)[1], activeShells);
            }
        }
        gsShellFurPayload.fixedLayerIndex = slot;
        DispatchMesh(1u, 1u, 1u, gsShellFurPayload);
    } else {
        if (p.hasStatsBuffer != 0u) {
            InterlockedAdd(resolveUniform(p.statsBuffer)[0], activeShells);
            InterlockedAdd(resolveUniform(p.statsBuffer)[1], activeShells);
        }
        gsShellFurPayload.fixedLayerIndex = 0u;
        DispatchMesh(activeShells, 1u, 1u, gsShellFurPayload);
    }
}

// Indexed Meshlet Mesh Shader: 64 lanes process up to 64 unique vertices + 64 triangles per (meshlet, shellLayer).
// Evaluates Bindless maps and shell displacement ONCE per shared vertex (~3x vertex reduction vs unindexed tris).
[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void shellFurMeshMain(
    uint3 gid : SV_GroupID,
    uint lane : SV_GroupIndex,
    in payload ShellFurTaskPayload payload,
    out vertices ShellFurMeshVertex outVertices[64],
    out indices uint3 outTriangles[64])
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    ShellFurCluster cluster = p.clusters.load(payload.clusterIndex);
    uint vertCount = min(cluster.ranges.y, kShellFurClusterMaxVertices);
    uint triCount = min(cluster.ranges.w, kShellFurClusterMaxTriangles);
    SetMeshOutputCounts(vertCount, triCount);

    if (lane < vertCount) {
        uint instIndex = cluster.meta.x;
        ShellFurInstanceGPU inst = p.instances.load(instIndex);
        ShellFurCamera cam = p.camera.load(0);

        uint activeShells = max(payload.activeShells, 1u);
        uint layerIndex = (p.renderMode == 1u)
            ? payload.fixedLayerIndex               // Hardware Alpha-Blend: height-monotonic inner -> outer
            : (activeShells - 1u - gid.x);          // Deferred Stochastic: outer -> inner for Early-Z

        float h = sfShellHeight(layerIndex, activeShells, inst.shellParams0.y);
        float dh = 1.0 / float(activeShells);

        uint vIdx = p.meshletVertices.load(cluster.ranges.x + lane);
        ShellFurVertex src = p.vertices.load(vIdx);

        float3 baseWorldPos = sfTransformPoint(
            inst.worldRow0, inst.worldRow1, inst.worldRow2, src.positionLength.xyz);
        float3 smoothNormalW = sfSafeNormalize(
            sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, src.smoothNormalV.xyz),
            float3(0.0, 1.0, 0.0));
        float3 shadingNormalW = sfSafeNormalize(
            sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, src.shadingNormalU.xyz),
            smoothNormalW);
        float3 tangentW = sfSafeNormalize(
            sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, src.tangent.xyz),
            float3(1.0, 0.0, 0.0));
        tangentW = sfSafeNormalize(tangentW - smoothNormalW * dot(tangentW, smoothNormalW), float3(1.0, 0.0, 0.0));
        float3 bitangentW = cross(smoothNormalW, tangentW) * (src.tangent.w >= 0.0 ? 1.0 : -1.0);

        float2 vUv = float2(src.shadingNormalU.w, src.smoothNormalV.w);
        float4 ldVert = sfSampleLengthDensityMap(p, inst, vUv);
        float vertLenWeight = src.positionLength.w * max(ldVert.r * ldVert.a, 0.12);
        float3 combDirW;
        float combScale;
        float gravScale;
        sfSampleCombFlow(p, inst, vUv, smoothNormalW, tangentW, bitangentW, combDirW, combScale, gravScale);

        float3 worldPos;
        float3 hairTangentW;
        sfEvaluateShellDisplacement(
            inst, baseWorldPos, smoothNormalW, vertLenWeight, combDirW, combScale, gravScale, h, false, worldPos, hairTangentW);

        ShellFurMeshVertex mv;
        mv.position = sfProjectClip(worldPos, cam, p.jitter.xy, uint2(p.width, p.height));
        mv.worldPos = worldPos;
        mv.macroNormalW = shadingNormalW;
        mv.hairTangentW = hairTangentW;
        mv.tangentW = tangentW;
        mv.bitangentW = bitangentW;
        mv.uv = vUv;
        mv.shellHeight = h;
        mv.instanceIndex = instIndex;
        mv.shellDh = dh;
        mv.lodRatio = float(max(payload.maxShells, 1u)) / float(activeShells);
        outVertices[lane] = mv;
    }

    if (lane < triCount) {
        uint packed = p.meshletTriangles.load(cluster.ranges.z + lane);
        outTriangles[lane] = uint3(packed & 0xFFu, (packed >> 8u) & 0xFFu, (packed >> 16u) & 0xFFu);
    }
}

// Silhouette Fin Task Shader: 16 lanes evaluate 16 position-welded edges per fin cluster in parallel,
// compacting only true silhouette / grazing-angle edges into a single Mesh Shader dispatch.
[shader("amplification")]
[numthreads(16, 1, 1)]
void shellFurFinTaskMain(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    if (lane == 0u) {
        gsFinActiveCount = 0u;
        gsFinClusterVisible = 0u;
        gsFinLodFade = 0.0;
        gsShellFurFinPayload.finClusterIndex = gid.x;
        gsShellFurFinPayload.activeEdgeCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (p.enableFins == 0u || gid.x >= p.finClusterCount) {
        GroupMemoryBarrierWithGroupSync();
        DispatchMesh(0u, 1u, 1u, gsShellFurFinPayload);
        return;
    }

    ShellFurFinCluster fcluster = p.finClusters.load(gid.x);
    uint instIndex = fcluster.ranges.z;
    if (instIndex >= p.instanceCount) {
        GroupMemoryBarrierWithGroupSync();
        DispatchMesh(0u, 1u, 1u, gsShellFurFinPayload);
        return;
    }

    ShellFurInstanceGPU inst = p.instances.load(instIndex);
    ShellFurCamera cam = p.camera.load(0);

    if (lane == 0u) {
        float finOpacity = inst.finLodParams.x;
        float furLen = inst.shellParams0.x;
        if (inst.modeFlags.w != 0u && finOpacity > 1e-3 && furLen > 1e-5) {
            float3 worldCenter = sfTransformPoint(
                inst.worldRow0, inst.worldRow1, inst.worldRow2, fcluster.localBoundingSphere.xyz);
            float worldScale = sfMaxScale3(inst.worldRow0, inst.worldRow1, inst.worldRow2);
            float worldRadius = fcluster.localBoundingSphere.w * worldScale + furLen * 1.65;
            float3 rel = worldCenter - cam.eyeNear.xyz;
            float viewZ = dot(rel, cam.forwardFar.xyz);
            float zNear = max(cam.eyeNear.w, 1e-4);
            float zFar = max(cam.forwardFar.w, zNear + 1e-3);
            if (viewZ + worldRadius >= zNear && viewZ - worldRadius <= zFar) {
                bool isOrtho = cam.rightTan.w < 0.0;
                float halfH = isOrtho ? (-cam.rightTan.w) : (max(viewZ, zNear) * cam.rightTan.w);
                float halfW = halfH * max(cam.upAspect.w, 1e-3);
                float viewX = abs(dot(rel, cam.rightTan.xyz));
                float viewY = abs(dot(rel, cam.upAspect.xyz));
                if (viewX <= halfW + worldRadius * 1.35 && viewY <= halfH + worldRadius * 1.35) {
                    bool culled = false;
                    if (p.enableNormalConeCull != 0u && fcluster.normalCone.w < 1.45) {
                        float3 coneAxisW = sfSafeNormalize(
                            sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, fcluster.normalCone.xyz),
                            float3(0.0, 1.0, 0.0));
                        float finMargin = asin(clamp(inst.finLodParams.y, 0.05, 0.90)) + 0.14;
                        if (sfIsNormalConeBackfacing(worldCenter, worldRadius, coneAxisW, fcluster.normalCone.w, cam.eyeNear.xyz, finMargin)) {
                            culled = true;
                        }
                    }
                    if (!culled && p.enableHzbCull != 0u && p.hasPrevHzb != 0u) {
                        float3 prevWorldCenter = sfTransformPoint(
                            inst.prevWorldRow0, inst.prevWorldRow1, inst.prevWorldRow2, fcluster.localBoundingSphere.xyz);
                        if (sfIsOccludedByPrevHzb(p, cam, prevWorldCenter, worldRadius)) {
                            culled = true;
                        }
                    }
                    if (culled) {
                        if (p.hasStatsBuffer != 0u) {
                            InterlockedAdd(resolveUniform(p.statsBuffer)[6], 1u);
                        }
                    } else {
                        float viewZNear = max(viewZ - fcluster.localBoundingSphere.w * worldScale, zNear);
                        float halfHNear = isOrtho ? (-cam.rightTan.w) : (viewZNear * cam.rightTan.w);
                        float projectedFurPx = (p.height > 0u) ? ((furLen / max(2.0 * halfHNear, 1e-4)) * float(p.height)) : 16.0;
                        float lodFade = (p.enableAdaptiveLod != 0u) ? saturate((projectedFurPx - 1.25) / 3.0) : 1.0;
                        if (lodFade > 0.01) {
                            gsFinClusterVisible = 1u;
                            gsFinLodFade = lodFade;
                        }
                    }
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (gsFinClusterVisible != 0u && lane < fcluster.ranges.y) {
        uint edgeIdx = fcluster.ranges.x + lane;
        ShellFurFinEdge edge = p.finEdges.load(edgeIdx);
        ShellFurVertex va = p.vertices.load(edge.vertexInstanceFlags.x);
        ShellFurVertex vb = p.vertices.load(edge.vertexInstanceFlags.y);

        float3 p0W = sfTransformPoint(inst.worldRow0, inst.worldRow1, inst.worldRow2, va.positionLength.xyz);
        float3 p1W = sfTransformPoint(inst.worldRow0, inst.worldRow1, inst.worldRow2, vb.positionLength.xyz);
        float3 midW = 0.5 * (p0W + p1W);
        float3 viewDir = sfSafeNormalize(cam.eyeNear.xyz - midW, float3(0.0, 0.0, 1.0));
        float3 edgeDir = sfSafeNormalize(p1W - p0W, float3(1.0, 0.0, 0.0));

        float3 n0W = sfSafeNormalize(sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, edge.faceNormal0Length.xyz), float3(0.0, 1.0, 0.0));
        float3 n1W = sfSafeNormalize(sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, edge.faceNormal1Coord.xyz), n0W);

        bool isBoundary = (edge.vertexInstanceFlags.w & kShellFurFinEdgeFlagBoundary) != 0u;
        float d0 = dot(n0W, viewDir);
        float d1 = dot(n1W, viewDir);
        float grazingThresh = clamp(inst.finLodParams.y, 0.05, 0.95);
        bool isSilhouette = !isBoundary && (d0 * d1 <= 0.02);
        float minAbsNdotV = isBoundary ? abs(d0) : min(abs(d0), abs(d1));
        float maxNdotV = isBoundary ? d0 : max(d0, d1);
        bool isGrazing = (maxNdotV > -0.18) && (minAbsNdotV < grazingThresh);

        // Fade out fins viewed nearly edge-on to avoid thin quad slivers.
        float edgeAlign = abs(dot(edgeDir, viewDir));
        float edgeViewFade = 1.0 - smoothstep(0.82, 0.97, edgeAlign);

        if ((isSilhouette || isGrazing) && edgeViewFade > 0.02) {
            float grazingFade = isSilhouette ? 1.0 : smoothstep(grazingThresh, grazingThresh * 0.22, minAbsNdotV);
            float fade = saturate(grazingFade * edgeViewFade * gsFinLodFade);
            if (fade > 0.02) {
                uint outSlot = 0u;
                InterlockedAdd(gsFinActiveCount, 1u, outSlot);
                if (outSlot < kShellFurFinClusterMaxEdges) {
                    gsShellFurFinPayload.edgeIndices[outSlot] = edgeIdx;
                    gsShellFurFinPayload.edgeFades[outSlot] = fade;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint activeCount = min(gsFinActiveCount, kShellFurFinClusterMaxEdges);
    if (lane == 0u) {
        gsShellFurFinPayload.activeEdgeCount = activeCount;
        if (p.hasStatsBuffer != 0u && activeCount > 0u) {
            InterlockedAdd(resolveUniform(p.statsBuffer)[3], activeCount);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    DispatchMesh(activeCount > 0u ? 1u : 0u, 1u, 1u, gsShellFurFinPayload);
}

// Silhouette Fin Mesh Shader: up to 16 active grazing edges -> 2-segment curved fins (96 verts, 64 tris).
[shader("mesh")]
[numthreads(16, 1, 1)]
[outputtopology("triangle")]
void shellFurFinMeshMain(
    uint3 gid : SV_GroupID,
    uint lane : SV_GroupIndex,
    in payload ShellFurFinTaskPayload payload,
    out vertices ShellFurFinVertex outVertices[96],
    out indices uint3 outTriangles[64])
{
    uint activeCount = min(payload.activeEdgeCount, kShellFurFinClusterMaxEdges);
    SetMeshOutputCounts(activeCount * 6u, activeCount * 4u);
    if (lane >= activeCount) {
        return;
    }

    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    ShellFurFinEdge edge = p.finEdges.load(payload.edgeIndices[lane]);
    uint instIndex = edge.vertexInstanceFlags.z;
    ShellFurInstanceGPU inst = p.instances.load(instIndex);
    ShellFurCamera cam = p.camera.load(0);

    float worldScale = sfMaxScale3(inst.worldRow0, inst.worldRow1, inst.worldRow2);
    float edgeLenW = max(edge.faceNormal0Length.w * worldScale, 1e-4);
    float arcBase = edge.faceNormal1Coord.w * 0.25;
    float finFade = payload.edgeFades[lane];

    uint vIdxPair[2] = { edge.vertexInstanceFlags.x, edge.vertexInstanceFlags.y };
    float hLevels[3] = { 0.0, 0.5, 1.0 };

    uint baseV = lane * 6u;
    [unroll] for (uint e = 0u; e < 2u; ++e) {
        ShellFurVertex src = p.vertices.load(vIdxPair[e]);
        float3 baseWorldPos = sfTransformPoint(inst.worldRow0, inst.worldRow1, inst.worldRow2, src.positionLength.xyz);
        float3 smoothNormalW = sfSafeNormalize(
            sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, src.smoothNormalV.xyz),
            float3(0.0, 1.0, 0.0));
        float3 shadingNormalW = sfSafeNormalize(
            sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, src.shadingNormalU.xyz),
            smoothNormalW);
        float3 tangentW = sfSafeNormalize(
            sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, src.tangent.xyz),
            float3(1.0, 0.0, 0.0));
        tangentW = sfSafeNormalize(tangentW - smoothNormalW * dot(tangentW, smoothNormalW), float3(1.0, 0.0, 0.0));
        float3 bitangentW = cross(smoothNormalW, tangentW) * (src.tangent.w >= 0.0 ? 1.0 : -1.0);

        float2 vUv = float2(src.shadingNormalU.w, src.smoothNormalV.w);
        float4 ldVert = sfSampleLengthDensityMap(p, inst, vUv);
        float vertLenWeight = src.positionLength.w * max(ldVert.r * ldVert.a, 0.12);
        float3 combDirW;
        float combScale;
        float gravScale;
        sfSampleCombFlow(p, inst, vUv, smoothNormalW, tangentW, bitangentW, combDirW, combScale, gravScale);

        [unroll] for (uint r = 0u; r < 3u; ++r) {
            float h = hLevels[r];
            float3 worldPos;
            float3 hairTangentW;
            sfEvaluateShellDisplacement(
                inst, baseWorldPos, smoothNormalW, vertLenWeight, combDirW, combScale, gravScale, h, false, worldPos, hairTangentW);

            ShellFurFinVertex fv;
            fv.position = sfProjectClip(worldPos, cam, p.jitter.xy, uint2(p.width, p.height));
            fv.worldPos = worldPos;
            fv.macroNormalW = shadingNormalW;
            fv.hairTangentW = hairTangentW;
            fv.uv = vUv;
            fv.finHeight = h;
            fv.finArcCoord = arcBase + float(e) * edgeLenW;
            fv.finFade = finFade;
            fv.instanceIndex = instIndex;
            outVertices[baseV + r * 2u + e] = fv;
        }
    }

    uint baseT = lane * 4u;
    outTriangles[baseT + 0u] = uint3(baseV + 0u, baseV + 1u, baseV + 2u);
    outTriangles[baseT + 1u] = uint3(baseV + 1u, baseV + 3u, baseV + 2u);
    outTriangles[baseT + 2u] = uint3(baseV + 2u, baseV + 3u, baseV + 4u);
    outTriangles[baseT + 3u] = uint3(baseV + 3u, baseV + 5u, baseV + 4u);
}

// Path 1 Fragment Shader: Deferred Stochastic Cutout (Early-Z outer->inner -> compact Fur V-Buffer).
[shader("fragment")]
ShellFurDeferredOut shellFurDeferredFragmentMain(ShellFurMeshVertex input)
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    ShellFurInstanceGPU inst = p.instances.load(input.instanceIndex);
    ShellFurCamera cam = p.camera.load(0);

    float3 viewDirW = sfSafeNormalize(cam.eyeNear.xyz - input.worldPos, float3(0.0, 0.0, 1.0));
    float2 duvdx = ddx(input.uv);
    float2 duvdy = ddy(input.uv);
    float uvFootprint = max(length(duvdx), length(duvdy));

    float hitH = input.shellHeight;
    ShellFurDensitySample sample = sfSampleFurWithMicroParallax(
        p,
        inst,
        input.uv,
        input.shellHeight,
        input.shellDh,
        viewDirW,
        sfSafeNormalize(input.macroNormalW, float3(0.0, 1.0, 0.0)),
        sfSafeNormalize(input.tangentW, float3(1.0, 0.0, 0.0)),
        sfSafeNormalize(input.bitangentW, float3(0.0, 0.0, 1.0)),
        uvFootprint,
        hitH);

    // Spatio-temporal blue-noise stochastic alpha test with LOD optical-depth compensation.
    uint2 pixel = uint2(input.position.xy);
    float threshold = sfTemporalNoise(pixel + uint2(uint(hitH * 37.0) * 13u, uint(hitH * 53.0) * 7u), p.frameIndex);
    float compensatedCov = sfCompensateLodAlpha(sample.coverage, input.lodRatio);
    float effectiveCov = saturate(compensatedCov * max(p.lumenGiParams.z, 0.25));
    if (effectiveCov <= 0.02 || effectiveCov < threshold) {
        discard;
    }

    // Perturb analytical hair tangent slightly with local helical curl slope.
    float3 hairT = sfSafeNormalize(
        input.hairTangentW + input.tangentW * sample.curlSlope.x + input.bitangentW * sample.curlSlope.y,
        input.hairTangentW);

    uint varU8 = uint(round(saturate(sample.variation) * 255.0)) & 0xFFu;
    float covOrLod = (p.debugView == 5u) ? saturate(1.0 / max(input.lodRatio, 1.0)) : effectiveCov;
    uint covU8 = uint(round(saturate(covOrLod) * 255.0)) & 0xFFu;
    uint packedUv = (f32tof16(input.uv.x) & 0xFFFFu) | ((f32tof16(input.uv.y) & 0xFFFFu) << 16u);

    ShellFurDeferredOut output;
    output.furVis0 = uint4(
        ((input.instanceIndex + 1u) & 0xFFFFu) | (varU8 << 16u) | (covU8 << 24u),
        sfPackOctUnit(input.macroNormalW),
        sfPackOctUnit(hairT),
        packedUv);
    output.furVis1 = float4(input.worldPos, hitH);
    return output;
}

// Path 1 Fin Fragment Shader: Deferred Stochastic Silhouette Fins writing identical Fur V-Buffer format.
[shader("fragment")]
ShellFurDeferredOut shellFurFinDeferredFragmentMain(ShellFurFinVertex input)
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    ShellFurInstanceGPU inst = p.instances.load(input.instanceIndex);

    float arcFootprint = max(abs(ddx(input.finArcCoord)), abs(ddy(input.finArcCoord)));
    float finCov = 0.0;
    float finVar = 0.5;
    sfSampleFinDensity(p, inst, input.uv, input.finArcCoord, input.finHeight, arcFootprint, finCov, finVar);

    float effectiveCov = saturate(finCov * input.finFade * inst.finLodParams.x * max(p.lumenGiParams.z, 0.25));
    uint2 pixel = uint2(input.position.xy);
    float threshold = sfTemporalNoise(pixel + uint2(19u, 41u), p.frameIndex);
    if (effectiveCov <= 0.02 || effectiveCov < threshold) {
        discard;
    }

    uint varU8 = uint(round(saturate(finVar) * 255.0)) & 0xFFu;
    uint covU8 = uint(round(saturate(effectiveCov) * 255.0)) & 0xFFu;
    uint packedUv = (f32tof16(input.uv.x) & 0xFFFFu) | ((f32tof16(input.uv.y) & 0xFFFFu) << 16u);

    ShellFurDeferredOut output;
    output.furVis0 = uint4(
        ((input.instanceIndex + 1u) & 0xFFFFu) | (varU8 << 16u) | (covU8 << 24u),
        sfPackOctUnit(input.macroNormalW),
        sfPackOctUnit(input.hairTangentW),
        packedUv);
    output.furVis1 = float4(input.worldPos, saturate(input.finHeight));
    return output;
}

// Path 2 Fragment Shader: Hardware Premultiplied Alpha-Blended Shells (inner->outer, RHI ColorBlendState).
[shader("fragment")]
float4 shellFurBlendFragmentMain(ShellFurMeshVertex input) : SV_Target0
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    ShellFurInstanceGPU inst = p.instances.load(input.instanceIndex);
    ShellFurCamera cam = p.camera.load(0);

    float3 viewDirW = sfSafeNormalize(cam.eyeNear.xyz - input.worldPos, float3(0.0, 0.0, 1.0));
    float2 duvdx = ddx(input.uv);
    float2 duvdy = ddy(input.uv);
    float uvFootprint = max(length(duvdx), length(duvdy));

    float hitH = input.shellHeight;
    ShellFurDensitySample sample = sfSampleFurWithMicroParallax(
        p,
        inst,
        input.uv,
        input.shellHeight,
        input.shellDh,
        viewDirW,
        sfSafeNormalize(input.macroNormalW, float3(0.0, 1.0, 0.0)),
        sfSafeNormalize(input.tangentW, float3(1.0, 0.0, 0.0)),
        sfSafeNormalize(input.bitangentW, float3(0.0, 0.0, 1.0)),
        uvFootprint,
        hitH);

    // Per-shell opacity with LOD optical-depth compensation and smooth tip taper.
    float tipSoftness = lerp(0.92, 0.52, pow(saturate(hitH), 1.35));
    float baseAlpha = saturate(sample.coverage * tipSoftness * max(p.lumenGiParams.z, 0.25));
    float alpha = sfCompensateLodAlpha(baseAlpha, input.lodRatio);
    if (alpha < 0.005) {
        discard;
    }

    if (p.debugView == 4u) {
        return float4(float3(alpha, alpha * hitH, 1.0 - hitH) * alpha, alpha);
    }
    if (p.debugView == 5u) {
        float lodNorm = saturate(1.0 / max(input.lodRatio, 1.0));
        float3 heat = lerp(float3(0.1, 0.35, 0.95), lerp(float3(0.15, 0.85, 0.35), float3(0.95, 0.25, 0.1), saturate(lodNorm * 2.0 - 1.0)), saturate(lodNorm * 2.0));
        return float4(heat * alpha, alpha);
    }

    float3 hairT = sfSafeNormalize(
        input.hairTangentW + input.tangentW * sample.curlSlope.x + input.bitangentW * sample.curlSlope.y,
        input.hairTangentW);

    float2 screenUv = input.position.xy / max(float2(p.width, p.height), float2(1.0));
    float viewDepthM = max(dot(input.worldPos - cam.eyeNear.xyz, cam.forwardFar.xyz), cam.eyeNear.w);

    float3 radiance = sfEvaluateShading(
        p, inst, input.worldPos, input.macroNormalW, hairT, input.uv, hitH, sample.variation, screenUv, viewDepthM);

    // Output premultiplied alpha for ColorBlendAttachmentState::premultipliedAlphaBlend().
    return float4(radiance * alpha, alpha);
}

// Path 2 Fin Fragment Shader: Hardware Premultiplied Alpha-Blended Silhouette Fins.
[shader("fragment")]
float4 shellFurFinBlendFragmentMain(ShellFurFinVertex input) : SV_Target0
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    ShellFurInstanceGPU inst = p.instances.load(input.instanceIndex);
    ShellFurCamera cam = p.camera.load(0);

    float arcFootprint = max(abs(ddx(input.finArcCoord)), abs(ddy(input.finArcCoord)));
    float finCov = 0.0;
    float finVar = 0.5;
    sfSampleFinDensity(p, inst, input.uv, input.finArcCoord, input.finHeight, arcFootprint, finCov, finVar);

    float rootSoftFade = (p.debugView == 6u) ? 1.0 : smoothstep(0.08, 0.36, input.finHeight);
    float alpha = saturate(finCov * input.finFade * inst.finLodParams.x * 0.50 * rootSoftFade * max(p.lumenGiParams.z, 0.25));
    if (alpha < 0.005) {
        discard;
    }

    if (p.debugView == 6u) {
        float3 finColor = lerp(float3(0.05, 0.75, 0.95), float3(1.0, 0.85, 0.2), saturate(input.finHeight));
        return float4(finColor * alpha, alpha);
    }

    float2 screenUv = input.position.xy / max(float2(p.width, p.height), float2(1.0));
    float viewDepthM = max(dot(input.worldPos - cam.eyeNear.xyz, cam.forwardFar.xyz), cam.eyeNear.w);
    float3 radiance = sfEvaluateShading(
        p, inst, input.worldPos, input.macroNormalW, input.hairTangentW, input.uv,
        saturate(input.finHeight), finVar, screenUv, viewDepthM);

    return float4(radiance * alpha, alpha);
}

struct ShellFurSeedVertOut
{
    float4 position : SV_Position;
};

struct ShellFurColorDepthSeedOut
{
    float4 color : SV_Target0;
    float depth : SV_Depth;
};

[shader("vertex")]
ShellFurSeedVertOut shellFurSeedVertMain(uint vertexId : SV_VertexID)
{
    float2 pos = float2((vertexId == 1u) ? 3.0 : -1.0, (vertexId == 2u) ? 3.0 : -1.0);
    ShellFurSeedVertOut o;
    o.position = float4(pos, 0.0, 1.0);
    return o;
}

// Seeds reversed-Z hardware depth from opaqueDepth without touching color attachments (ColorWriteMask::None).
[shader("fragment")]
float shellFurDepthSeedFragMain(ShellFurSeedVertOut input) : SV_Depth
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    if (p.hasOpaqueDepth == 0u) {
        return 0.0;
    }
    int2 pixel = int2(input.position.xy);
    return resolveUniform(p.opaqueDepth).Load(int3(pixel, 0)).r;
}

// Seeds both HDR opaque color and reversed-Z hardware depth for Hardware Alpha-Blended Shells.
[shader("fragment")]
ShellFurColorDepthSeedOut shellFurColorDepthSeedFragMain(ShellFurSeedVertOut input)
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    int2 pixel = int2(input.position.xy);
    ShellFurColorDepthSeedOut o;
    o.color = (p.hasOpaqueColor != 0u)
        ? resolveUniform(p.opaqueColor).Load(int3(pixel, 0))
        : float4(0.0, 0.0, 0.0, 1.0);
    o.depth = (p.hasOpaqueDepth != 0u)
        ? resolveUniform(p.opaqueDepth).Load(int3(pixel, 0)).r
        : 0.0;
    return o;
}

// Path 1 Compute Shader: O(1) per-pixel deferred Shell-Fur lighting + opaque compositing + DLSS depth & motion.
[shader("compute")]
[numthreads(8, 8, 1)]
void shellFurLightingComputeMain(uint3 tid : SV_DispatchThreadID)
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    int2 pixel = int2(tid.xy);
    float4 baseColor = (p.hasOpaqueColor != 0u)
        ? resolveUniform(p.opaqueColor).Load(int3(pixel, 0))
        : float4(0.0, 0.0, 0.0, 1.0);
    float baseDepth = (p.hasOpaqueDepth != 0u)
        ? resolveUniform(p.opaqueDepth).Load(int3(pixel, 0)).r
        : 1.0;
    float2 baseMotion = (p.hasOpaqueMotion != 0u)
        ? resolveUniform(p.opaqueMotion).Load(int3(pixel, 0)).rg
        : float2(0.0, 0.0);

    uint4 vis0 = resolveUniform(p.furVis0).Load(int3(pixel, 0));
    uint encodedInst = vis0.x & 0xFFFFu;
    if (encodedInst == 0u || (encodedInst - 1u) >= p.instanceCount) {
        float3 outBase = (p.preExposedHdr != 0u)
            ? min(max(baseColor.rgb, float3(0.0)), float3(65000.0))
            : baseColor.rgb;
        resolveUniform(p.outColor)[pixel] = float4(outBase, baseColor.a);
        resolveUniform(p.outDeviceDepth)[pixel] = baseDepth;
        resolveUniform(p.outMotionVectors)[pixel] = baseMotion;
        return;
    }

    uint instIndex = encodedInst - 1u;
    ShellFurInstanceGPU inst = p.instances.load(instIndex);
    ShellFurCamera cam = p.camera.load(0);

    float4 vis1 = resolveUniform(p.furVis1).Load(int3(pixel, 0));
    float3 worldPos = vis1.xyz;
    float hitH = vis1.w;
    float3 macroNormalW = sfUnpackOctUnit(vis0.y);
    float3 hairTangentW = sfUnpackOctUnit(vis0.z);
    float strandVariation = float((vis0.x >> 16u) & 0xFFu) / 255.0;
    float coverage = float((vis0.x >> 24u) & 0xFFu) / 255.0;
    float2 uv = float2(f16tof32(vis0.w & 0xFFFFu), f16tof32(vis0.w >> 16u));

    float2 screenUv = (float2(pixel) + 0.5) / max(float2(p.width, p.height), float2(1.0));
    float viewDepthM = max(dot(worldPos - cam.eyeNear.xyz, cam.forwardFar.xyz), cam.eyeNear.w);

    float3 furRadiance;
    if (p.debugView == 4u) {
        furRadiance = float3(coverage, coverage * hitH, 1.0 - hitH);
    } else if (p.debugView == 5u) {
        float lodNorm = saturate(coverage);
        furRadiance = lerp(
            float3(0.1, 0.35, 0.95),
            lerp(float3(0.15, 0.85, 0.35), float3(0.95, 0.25, 0.1), saturate(lodNorm * 2.0 - 1.0)),
            saturate(lodNorm * 2.0));
    } else if (p.debugView == 6u) {
        furRadiance = lerp(float3(0.15, 0.85, 0.95), float3(1.0, 0.65, 0.15), saturate(hitH));
    } else {
        furRadiance = sfEvaluateShading(
            p, inst, worldPos, macroNormalW, hairTangentW, uv, hitH, strandVariation, screenUv, viewDepthM);
    }

    // Reconstruct previous world position using exact spring lag + spatial wind flutter + rigid transform delta.
    float3 combDirFallback = sfTangentCombDir(macroNormalW, inst.combDirWindFreq.xyz);
    float3 currFlutter = sfEvaluateSpatialWindFlutter(
        inst, worldPos, macroNormalW, combDirFallback, 1.0, inst.gravityTime.w);
    float3 prevFlutter = sfEvaluateSpatialWindFlutter(
        inst, worldPos, macroNormalW, combDirFallback, 1.0, inst.prevForcePrevTime.w);
    float3 forceDelta = (inst.prevForcePrevTime.xyz - inst.gravityTime.xyz) + (prevFlutter - currFlutter);
    float3 prevWorldPos = worldPos + forceDelta * (hitH * hitH);
    float3 currOrigin = float3(inst.worldRow0.w, inst.worldRow1.w, inst.worldRow2.w);
    float3 prevOrigin = float3(inst.prevWorldRow0.w, inst.prevWorldRow1.w, inst.prevWorldRow2.w);
    prevWorldPos += (prevOrigin - currOrigin);

    float2 furMotion = sfComputeMotionVectorUV(worldPos, prevWorldPos, cam);
    float furReversedZ = resolveUniform(p.furDepth).Load(int3(pixel, 0)).r;
    float furStdDepth = saturate(1.0 - furReversedZ);

    float3 outFur = (p.preExposedHdr != 0u)
        ? min(max(furRadiance * max(p.hdrPreExposure, 1e-6), float3(0.0)), float3(65000.0))
        : furRadiance;
    resolveUniform(p.outColor)[pixel] = float4(outFur, 1.0);
    resolveUniform(p.outDeviceDepth)[pixel] = furStdDepth;
    resolveUniform(p.outMotionVectors)[pixel] = furMotion;
}

// Conservative Reversed-Z min-depth HZB downsample compute kernel (handles both mip0 from opaqueDepth and mip[m]->mip[m+1]).
[shader("compute")]
[numthreads(8, 8, 1)]
void shellFurHzbDownsampleMain(uint3 tid : SV_DispatchThreadID)
{
    ShellFurHZBBuildParams p = getParameters<ShellFurHZBBuildParams>();
    if (tid.x >= p.dstWidth || tid.y >= p.dstHeight || p.srcWidth == 0u || p.srcHeight == 0u) {
        return;
    }

    // Exact conservative integer footprint covering all source texels mapped to this destination texel
    // (2x2 for even ratios, up to 3x3 for odd dimensions so Reversed-Z min-depth is 100% conservative).
    uint x0 = (tid.x * p.srcWidth) / p.dstWidth;
    uint x1 = min(((tid.x + 1u) * p.srcWidth + p.dstWidth - 1u) / p.dstWidth - 1u, p.srcWidth - 1u);
    uint y0 = (tid.y * p.srcHeight) / p.dstHeight;
    uint y1 = min(((tid.y + 1u) * p.srcHeight + p.dstHeight - 1u) / p.dstHeight - 1u, p.srcHeight - 1u);

    Texture2D<float> src = resolveUniform(p.srcDepth);
    float minDepth = 1.0;
    for (uint sy = y0; sy <= y1; ++sy) {
        for (uint sx = x0; sx <= x1; ++sx) {
            minDepth = min(minDepth, src.Load(int3(int(sx), int(sy), 0)));
        }
    }
    resolveUniform(p.dstMip)[int2(tid.xy)] = minDepth;
}
