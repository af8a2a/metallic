#language slang 2026
module ShellFur;

import ShaderCore;
import VirtualShadowMapCommon;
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
    float clusterMaxLen = 1.0;
    float clusterMaxCov = 1.0;
    if (cluster.meta.y != 0u) {
        clusterMaxLen = float(cluster.meta.y & 0xFFFFu) / 65535.0;
        clusterMaxCov = float(cluster.meta.y >> 16u) / 65535.0;
    }
    // Skip completely bald / zero-length clusters before projection when adaptive LOD is enabled.
    if (p.enableAdaptiveLod != 0u && (clusterMaxCov <= 0.04 || clusterMaxLen <= 0.02)) {
        if (p.hasStatsBuffer != 0u && gid.y == 0u) {
            InterlockedAdd(resolveUniform(p.statsBuffer)[2], 1u);
        }
        DispatchMesh(0u, 1u, 1u, gsShellFurPayload);
        return;
    }

    float3 worldCenter = sfTransformPoint(
        inst.worldRow0, inst.worldRow1, inst.worldRow2, cluster.localBoundingSphere.xyz);
    float worldScale = sfMaxScale3(inst.worldRow0, inst.worldRow1, inst.worldRow2);
    float furLen = inst.shellParams0.x;
    float effectiveFurLen = (p.enableAdaptiveLod != 0u) ? (furLen * max(clusterMaxLen, 0.12)) : furLen;
    float worldRadius = cluster.localBoundingSphere.w * worldScale + effectiveFurLen * 1.65;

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

    // 3. Conservative Current-Frame Reversed-Z HZB Occlusion Culling (built from current opaqueDepth).
    if (p.enableHzbCull != 0u && p.hasPrevHzb != 0u) {
        if (sfIsOccludedByCurrentHzb(p.prevHzb, p.hzbSizeMipCount, cam, worldCenter, worldRadius)) {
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
        // Measure projected local fur length at the cluster's nearest point to camera so close clusters stay full quality.
        float viewZNear = max(viewZ - cluster.localBoundingSphere.w * worldScale, zNear);
        float halfHNear = isOrtho ? (-cam.rightTan.w) : (viewZNear * cam.rightTan.w);
        float projectedFurPixels = (effectiveFurLen / max(2.0 * halfHNear, 1e-4)) * float(p.height);
        float lodFullPx = max(inst.finLodParams.z, 2.0);
        float lodCullPx = max(inst.finLodParams.w, 0.0);
        if (projectedFurPixels < lodCullPx) {
            if (p.hasStatsBuffer != 0u && gid.y == 0u) {
                InterlockedAdd(resolveUniform(p.statsBuffer)[2], 1u);
            }
            DispatchMesh(0u, 1u, 1u, gsShellFurPayload);
            return;
        }

        // View-angle (normalCone . V) adaptive shell thinning: silhouettes (sinTheta->1) keep full maxShells,
        // while front-facing clusters reduce shell count smoothly while micro-parallax & alpha compensation preserve density.
        float viewAngleScale = 1.0;
        if (cluster.normalCone.w < 1.45) {
            float3 coneAxisW = sfSafeNormalize(
                sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, cluster.normalCone.xyz),
                float3(0.0, 1.0, 0.0));
            float3 toCam = cam.eyeNear.xyz - worldCenter;
            float camDist = max(length(toCam), 1e-4);
            float axisCos = dot(coneAxisW, toCam / camDist);
            if (axisCos > 0.0) {
                float sphereAngle = asin(min(worldRadius / camDist, 1.0));
                float axisAngle = acos(clamp(axisCos, -1.0, 1.0));
                float maxTheta = min(axisAngle + cluster.normalCone.w + sphereAngle, 1.5707963);
                float maxSinTheta = sin(maxTheta);
                float frontFloor = (inst.shellParams2.z >= 0.99)
                    ? lerp(0.46, 0.56, saturate(inst.shellParams2.y * 0.45))
                    : 0.72;
                viewAngleScale = lerp(frontFloor, 1.0, smoothstep(0.18, 0.85, maxSinTheta));
            }
        }

        float lodT = saturate((projectedFurPixels - lodCullPx) / max(lodFullPx - lodCullPx, 1.0));
        uint minShells = (projectedFurPixels < 2.2) ? 1u : 4u;
        float targetShellsF = lerp(float(minShells), float(maxShells) * viewAngleScale, sqrt(lodT));
        activeShells = clamp(uint(ceil(targetShellsF)), minShells, maxShells);
    }

    float dh = 1.0 / float(max(activeShells, 1u));
    float maxNeededH = clusterMaxLen + dh * 0.5 + 0.025;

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
        // Lossless early-cull of empty outer shell layers above the cluster's precomputed local max fur length.
        if (p.enableAdaptiveLod != 0u) {
            float slotH = sfShellHeight(slot, activeShells, inst.shellParams0.y);
            if (slotH > maxNeededH) {
                DispatchMesh(0u, 1u, 1u, gsShellFurPayload);
                return;
            }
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
        uint emittedShells = activeShells;
        if (p.enableAdaptiveLod != 0u) {
            while (emittedShells > 0u &&
                   sfShellHeight(emittedShells - 1u, activeShells, inst.shellParams0.y) > maxNeededH) {
                emittedShells -= 1u;
            }
        }
        if (emittedShells == 0u) {
            DispatchMesh(0u, 1u, 1u, gsShellFurPayload);
            return;
        }
        if (p.hasStatsBuffer != 0u) {
            InterlockedAdd(resolveUniform(p.statsBuffer)[0], emittedShells);
            InterlockedAdd(resolveUniform(p.statsBuffer)[1], emittedShells);
        }
        gsShellFurPayload.fixedLayerIndex = emittedShells - 1u;
        DispatchMesh(emittedShells, 1u, 1u, gsShellFurPayload);
    }
}

ShellFurMeshVertex sfBuildShellMeshVertex(
    ShellFurPassParams p,
    ShellFurCluster cluster,
    uint lane,
    uint layerIndex,
    uint activeShells,
    uint maxShells)
{
    uint instIndex = cluster.meta.x;
    ShellFurInstanceGPU inst = p.instances.load(instIndex);
    ShellFurCamera cam = p.camera.load(0);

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
    mv.lodRatio = float(max(maxShells, 1u)) / float(activeShells);
    return mv;
}

// Indexed Meshlet Mesh Shader (Task->Mesh fallback path).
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
        uint activeShells = max(payload.activeShells, 1u);
        uint layerIndex = (p.renderMode == 1u)
            ? payload.fixedLayerIndex               // Hardware Alpha-Blend: height-monotonic inner -> outer
            : (payload.fixedLayerIndex - gid.x);    // Deferred Stochastic: outer -> inner from highest non-empty layer
        outVertices[lane] = sfBuildShellMeshVertex(
            p, cluster, lane, layerIndex, activeShells, payload.maxShells);
    }

    if (lane < triCount) {
        uint packed = p.meshletTriangles.load(cluster.ranges.z + lane);
        outTriangles[lane] = uint3(packed & 0xFFu, (packed >> 8u) & 0xFFu, (packed >> 16u) & 0xFFu);
    }
}

// Direct Mesh-Shader-Only entry point driven by Compute Pre-Cull + drawMeshTasksIndirect (no Task Shader overhead).
// Workgroups execute in linear API rasterization order: inner->outer for Blend, outer->inner + front->back for Deferred.
[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void shellFurMeshIndirectMain(
    uint3 gid : SV_GroupID,
    uint lane : SV_GroupIndex,
    out vertices ShellFurMeshVertex outVertices[64],
    out indices uint3 outTriangles[64])
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    uint totalTasks = p.indirectMeta.load(0u);
    uint strideX = max(p.indirectMeta.load(1u), 1u);
    uint taskIdx = gid.y * strideX + gid.x;
    if (taskIdx >= totalTasks) {
        SetMeshOutputCounts(0u, 0u);
        return;
    }

    uint clusterIndex = p.indirectShellTasks.load(taskIdx * 2u + 0u);
    uint packedTask = p.indirectShellTasks.load(taskIdx * 2u + 1u);
    uint layerIndex = packedTask & 0xFFu;
    uint activeShells = max((packedTask >> 8u) & 0xFFu, 1u);
    uint maxShells = max((packedTask >> 16u) & 0xFFu, 1u);

    ShellFurCluster cluster = p.clusters.load(clusterIndex);
    uint vertCount = min(cluster.ranges.y, kShellFurClusterMaxVertices);
    uint triCount = min(cluster.ranges.w, kShellFurClusterMaxTriangles);
    SetMeshOutputCounts(vertCount, triCount);

    if (lane < vertCount) {
        outVertices[lane] = sfBuildShellMeshVertex(
            p, cluster, lane, layerIndex, activeShells, maxShells);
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
    uint finClusterIndex = gid.x;
    bool validCluster = (p.enableFins != 0u);
    if (p.useIndirectPreCull != 0u) {
        uint finCount = p.indirectMeta.load(2u);
        uint finStrideX = max(p.indirectMeta.load(3u), 1u);
        uint linearIdx = gid.y * finStrideX + gid.x;
        if (linearIdx >= finCount) {
            validCluster = false;
        } else {
            finClusterIndex = p.visibleFinClusters.load(linearIdx);
        }
    }
    if (finClusterIndex >= p.finClusterCount) {
        validCluster = false;
    }

    if (lane == 0u) {
        gsFinActiveCount = 0u;
        gsFinClusterVisible = 0u;
        gsFinLodFade = 0.0;
        gsShellFurFinPayload.finClusterIndex = finClusterIndex;
        gsShellFurFinPayload.activeEdgeCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (!validCluster) {
        GroupMemoryBarrierWithGroupSync();
        DispatchMesh(0u, 1u, 1u, gsShellFurFinPayload);
        return;
    }

    ShellFurFinCluster fcluster = p.finClusters.load(finClusterIndex);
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
        float finMaxLen = 1.0;
        float finMaxCov = 1.0;
        if (fcluster.ranges.w != 0u) {
            finMaxLen = float(fcluster.ranges.w & 0xFFFFu) / 65535.0;
            finMaxCov = float(fcluster.ranges.w >> 16u) / 65535.0;
        }
        bool finHasFur = (p.enableAdaptiveLod == 0u) || (finMaxCov > 0.04 && finMaxLen > 0.02);
        if (finHasFur && inst.modeFlags.w != 0u && finOpacity > 1e-3 && furLen > 1e-5) {
            float effectiveFinLen = (p.enableAdaptiveLod != 0u) ? (furLen * max(finMaxLen, 0.12)) : furLen;
            float3 worldCenter = sfTransformPoint(
                inst.worldRow0, inst.worldRow1, inst.worldRow2, fcluster.localBoundingSphere.xyz);
            float worldScale = sfMaxScale3(inst.worldRow0, inst.worldRow1, inst.worldRow2);
            float zNear = max(cam.eyeNear.w, 1e-4);
            float viewZ = dot(worldCenter - cam.eyeNear.xyz, cam.forwardFar.xyz);
            bool isOrtho = cam.rightTan.w < 0.0;
            if (p.useIndirectPreCull != 0u) {
                // Frustum, normal-cone, and current-frame HZB culling already succeeded in shellFurFinPreCullMain.
                float viewZNear = max(viewZ - fcluster.localBoundingSphere.w * worldScale, zNear);
                float halfHNear = isOrtho ? (-cam.rightTan.w) : (viewZNear * cam.rightTan.w);
                float projectedFurPx = (p.height > 0u) ? ((effectiveFinLen / max(2.0 * halfHNear, 1e-4)) * float(p.height)) : 16.0;
                float lodFade = (p.enableAdaptiveLod != 0u) ? saturate((projectedFurPx - 1.25) / 3.0) : 1.0;
                if (lodFade > 0.01) {
                    gsFinClusterVisible = 1u;
                    gsFinLodFade = lodFade;
                }
            } else {
                float worldRadius = fcluster.localBoundingSphere.w * worldScale + effectiveFinLen * 1.65;
                float3 rel = worldCenter - cam.eyeNear.xyz;
                float zFar = max(cam.forwardFar.w, zNear + 1e-3);
                if (viewZ + worldRadius >= zNear && viewZ - worldRadius <= zFar) {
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
                            float rawThresh = clamp(inst.finLodParams.y, 0.05, 0.90);
                            float effThresh = (p.enableAdaptiveLod != 0u) ? min(rawThresh * 0.50, 0.22) : rawThresh;
                            float finMargin = asin(effThresh) + 0.12;
                            if (sfIsNormalConeBackfacing(worldCenter, worldRadius, coneAxisW, fcluster.normalCone.w, cam.eyeNear.xyz, finMargin)) {
                                culled = true;
                            }
                        }
                        if (!culled && p.enableHzbCull != 0u && p.hasPrevHzb != 0u) {
                            if (sfIsOccludedByCurrentHzb(p.prevHzb, p.hzbSizeMipCount, cam, worldCenter, worldRadius)) {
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
                            float projectedFurPx = (p.height > 0u) ? ((effectiveFinLen / max(2.0 * halfHNear, 1e-4)) * float(p.height)) : 16.0;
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
        float effGrazingThresh = (p.enableAdaptiveLod != 0u) ? min(grazingThresh * 0.50, 0.22) : grazingThresh;
        float minAbsNdotV = isBoundary ? abs(d0) : min(abs(d0), abs(d1));
        float maxNdotV = isBoundary ? d0 : max(d0, d1);
        // True silhouette edges strictly straddle the front/back horizon (opposite-sign N.V).
        bool isSilhouette = !isBoundary && (d0 * d1 <= 0.0) && (maxNdotV > 0.0);
        float backLimit = (p.enableAdaptiveLod != 0u) ? -0.04 : -0.18;
        bool isGrazing = (maxNdotV > backLimit) && (minAbsNdotV < effGrazingThresh);

        // Fade out fins viewed nearly edge-on to avoid thin quad slivers.
        float edgeAlign = abs(dot(edgeDir, viewDir));
        float edgeViewFade = 1.0 - smoothstep(0.82, 0.97, edgeAlign);

        // Screen-space projected edge-length filter suppresses dense sub-pixel micro-edge fin stacking.
        float edgeLenFade = 1.0;
        if (p.enableAdaptiveLod != 0u && p.height > 0u) {
            float edgeProjLenW = length(cross(p1W - p0W, viewDir));
            float edgeViewZ = max(dot(midW - cam.eyeNear.xyz, cam.forwardFar.xyz), max(cam.eyeNear.w, 1e-4));
            bool isOrtho = cam.rightTan.w < 0.0;
            float edgeHalfH = isOrtho ? (-cam.rightTan.w) : (edgeViewZ * cam.rightTan.w);
            float edgeScreenPx = (edgeProjLenW / max(2.0 * edgeHalfH, 1e-4)) * float(p.height);
            float minEdgePx = isSilhouette ? 1.5 : 3.2;
            edgeLenFade = smoothstep(minEdgePx, minEdgePx * 2.2, edgeScreenPx);
        }

        if ((isSilhouette || isGrazing) && edgeViewFade > 0.02 && edgeLenFade > 0.02) {
            float grazingFade = isSilhouette ? 1.0 : smoothstep(effGrazingThresh, effGrazingThresh * 0.22, minAbsNdotV);
            float fade = saturate(grazingFade * edgeViewFade * edgeLenFade * gsFinLodFade);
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

ShellFurDeferredOut sfDeferredFragmentCore(ShellFurPassParams p, ShellFurMeshVertex input)
{
    ShellFurInstanceGPU inst = p.instances.load(input.instanceIndex);
    ShellFurCamera cam = p.camera.load(0);

    float3 viewDirW = sfSafeNormalize(cam.eyeNear.xyz - input.worldPos, float3(0.0, 0.0, 1.0));
    float2 duvdx = ddx(input.uv);
    float2 duvdy = ddy(input.uv);
    float uvFootprint = sfComputeUvFootprint(duvdx, duvdy);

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

    uint var6 = uint(round(saturate(sample.variation) * 63.0)) & 0x3Fu;
    uint guard2 = uint(round(saturate(sample.guardWeight) * 3.0)) & 0x3u;
    uint varU8 = var6 | (guard2 << 6u);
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

// Path 1 Fragment Shader: Deferred Stochastic Cutout (zero UAV side-effects -> full hardware Early-Z).
[shader("fragment")]
ShellFurDeferredOut shellFurDeferredFragmentMain(ShellFurMeshVertex input)
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    return sfDeferredFragmentCore(p, input);
}

// Path 1 Instrumented Fragment Shader: Deferred Stochastic Overdraw counter with exact Early-Z rejection.
[shader("fragment")]
ShellFurDeferredOut shellFurDeferredOverdrawFragmentMain(ShellFurMeshVertex input)
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    if (!sfDeferredOverdrawEarlyZPass(p, input.position)) {
        discard;
    }
    sfRecordOverdraw(p, input.position.xy);
    ShellFurDeferredOut output = sfDeferredFragmentCore(p, input);
    sfDeferredOverdrawCommitDepth(p, input.position);
    return output;
}

ShellFurDeferredOut sfFinDeferredFragmentCore(ShellFurPassParams p, ShellFurFinVertex input)
{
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

// Path 1 Fin Fragment Shader: Deferred Stochastic Silhouette Fins writing identical Fur V-Buffer format.
[shader("fragment")]
ShellFurDeferredOut shellFurFinDeferredFragmentMain(ShellFurFinVertex input)
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    return sfFinDeferredFragmentCore(p, input);
}

// Path 1 Instrumented Fin Fragment Shader: Deferred Silhouette Fin Overdraw counter.
[shader("fragment")]
ShellFurDeferredOut shellFurFinDeferredOverdrawFragmentMain(ShellFurFinVertex input)
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    if (!sfDeferredOverdrawEarlyZPass(p, input.position)) {
        discard;
    }
    sfRecordOverdraw(p, input.position.xy);
    ShellFurDeferredOut output = sfFinDeferredFragmentCore(p, input);
    sfDeferredOverdrawCommitDepth(p, input.position);
    return output;
}

float4 sfBlendFragmentCore(ShellFurPassParams p, ShellFurMeshVertex input)
{
    ShellFurInstanceGPU inst = p.instances.load(input.instanceIndex);
    ShellFurCamera cam = p.camera.load(0);

    float3 viewDirW = sfSafeNormalize(cam.eyeNear.xyz - input.worldPos, float3(0.0, 0.0, 1.0));
    float2 duvdx = ddx(input.uv);
    float2 duvdy = ddy(input.uv);
    float uvFootprint = sfComputeUvFootprint(duvdx, duvdy);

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
        p, inst, input.worldPos, input.macroNormalW, hairT, input.uv, hitH, sample.variation, screenUv, viewDepthM, sample.guardWeight, false);

    // Output premultiplied alpha for ColorBlendAttachmentState::premultipliedAlphaBlend().
    return float4(radiance * alpha, alpha);
}

// Path 2 Fragment Shader: Hardware Premultiplied Alpha-Blended Shells (depthWrite=false -> Early-Z exact).
[shader("fragment")]
[earlydepthstencil]
float4 shellFurBlendFragmentMain(ShellFurMeshVertex input) : SV_Target0
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    return sfBlendFragmentCore(p, input);
}

// Path 2 Instrumented Fragment Shader: Hardware Early-Z post-opaque-depth overdraw counter.
[shader("fragment")]
[earlydepthstencil]
float4 shellFurBlendOverdrawFragmentMain(ShellFurMeshVertex input) : SV_Target0
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    sfRecordOverdraw(p, input.position.xy);
    return sfBlendFragmentCore(p, input);
}

// Hybrid Deferred-Core + Alpha-Tip (Sub-pass 1): Deterministic solid-core V-Buffer capture (outer->inner, Early-Z, zero lighting).
// Any shell fragment reaching the view-angle-safe opaque core threshold writes compact Fur V-Buffer + depth, letting hardware
// Early-Z reject all occluded inner layers in BOTH the core prepass and the subsequent Alpha-Tip blend pass.
ShellFurDeferredOut sfHybridCoreFragmentCore(ShellFurPassParams p, ShellFurMeshVertex input)
{
    ShellFurInstanceGPU inst = p.instances.load(input.instanceIndex);
    ShellFurCamera cam = p.camera.load(0);

    float3 viewDirW = sfSafeNormalize(cam.eyeNear.xyz - input.worldPos, float3(0.0, 0.0, 1.0));
    float2 duvdx = ddx(input.uv);
    float2 duvdy = ddy(input.uv);
    float uvFootprint = sfComputeUvFootprint(duvdx, duvdy);

    float3 macroN = sfSafeNormalize(input.macroNormalW, float3(0.0, 1.0, 0.0));
    float hitH = input.shellHeight;
    // Inner Hybrid Core runs single-step Voronoi density (outer Alpha-Tip stack keeps full multi-step micro-parallax).
    ShellFurDensitySample sample = sfSampleFurDensity(p, inst, input.uv, input.shellHeight, uvFootprint);

    float tipSoftness = lerp(0.92, 0.52, pow(saturate(hitH), 1.35));
    float baseAlpha = saturate(sample.coverage * tipSoftness * max(p.lumenGiParams.z, 0.25));
    float alpha = sfCompensateLodAlpha(baseAlpha, input.lodRatio);

    // Intrinsic geometric coverage cutoff (independent of alphaScale) so dense inner strands & undercoat
    // lock immediately into O(1) Deferred Core with hardware Early-Z, while gaps between strands stay open.
    float ndv = abs(dot(macroN, viewDirW));
    float baseCovThresh = clamp(p.lumenGiParams.w, 0.15, 0.90);
    float covThresh = lerp(max(baseCovThresh, 0.62), baseCovThresh, smoothstep(0.12, 0.42, ndv));
    if (sample.coverage < covThresh || alpha < 0.04) {
        discard;
    }

    // Preserve steep colorCurve brightness near root (never crush effectiveH to 0.0) while matching inner optical depth.
    float effectiveH = max(hitH - (1.0 - alpha) * input.shellDh * 0.35, max(hitH * 0.72, 0.025));

    // Estimate exact accumulated opacity of this core layer plus remaining inner layers down to opaque base skin
    // (accounting for denser undercoat alpha near the root so short-fur face/nose regions match Pure Alpha-Blend).
    float remainingLayers = min(hitH / max(input.shellDh, 0.015), 8.0);
    float undercoatAlpha = saturate(0.86 * max(p.lumenGiParams.z, 0.25));
    float innerLayerAlpha = saturate(max(alpha, undercoatAlpha * smoothstep(0.45, 0.12, hitH)));
    float coreAlpha = saturate(1.0 - (1.0 - alpha) * pow(max(1.0 - innerLayerAlpha, 0.05), remainingLayers));

    float3 hairT = sfSafeNormalize(
        input.hairTangentW + input.tangentW * sample.curlSlope.x + input.bitangentW * sample.curlSlope.y,
        input.hairTangentW);

    uint var6 = uint(round(saturate(sample.variation) * 63.0)) & 0x3Fu;
    uint guard2 = uint(round(saturate(sample.guardWeight) * 3.0)) & 0x3u;
    uint varU8 = var6 | (guard2 << 6u);
    uint covU8 = uint(round(coreAlpha * 255.0)) & 0xFFu;
    uint packedUv = (f32tof16(input.uv.x) & 0xFFFFu) | ((f32tof16(input.uv.y) & 0xFFFFu) << 16u);

    ShellFurDeferredOut output;
    output.furVis0 = uint4(
        ((input.instanceIndex + 1u) & 0xFFFFu) | (varU8 << 16u) | (covU8 << 24u),
        sfPackOctUnit(macroN),
        sfPackOctUnit(hairT),
        packedUv);
    output.furVis1 = float4(input.worldPos, effectiveH);
    return output;
}

[shader("fragment")]
ShellFurDeferredOut shellFurHybridCoreFragmentMain(ShellFurMeshVertex input)
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    return sfHybridCoreFragmentCore(p, input);
}

[shader("fragment")]
ShellFurDeferredOut shellFurHybridCoreOverdrawFragmentMain(ShellFurMeshVertex input)
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    if (!sfDeferredOverdrawEarlyZPass(p, input.position)) {
        discard;
    }
    sfRecordOverdraw(p, input.position.xy);
    ShellFurDeferredOut output = sfHybridCoreFragmentCore(p, input);
    sfDeferredOverdrawCommitDepth(p, input.position);
    return output;
}

// Hybrid Deferred-Core + Alpha-Tip (Sub-pass 2a): Fullscreen O(1) core lighting directly into outColor before Alpha-Tip blend.
[shader("fragment")]
float4 shellFurHybridCoreLightingFragMain(ShellFurSeedVertOut input) : SV_Target0
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    int2 pixel = int2(input.position.xy);
    float4 opaque = (p.hasOpaqueColor != 0u)
        ? resolveUniform(p.opaqueColor).Load(int3(pixel, 0))
        : float4(0.0, 0.0, 0.0, 1.0);
    uint4 vis0 = resolveUniform(p.furVis0).Load(int3(pixel, 0));
    uint encodedInst = vis0.x & 0xFFFFu;
    if (encodedInst == 0u || (encodedInst - 1u) >= p.instanceCount) {
        return opaque;
    }

    uint instIndex = encodedInst - 1u;
    ShellFurInstanceGPU inst = p.instances.load(instIndex);
    ShellFurCamera cam = p.camera.load(0);

    float4 vis1 = resolveUniform(p.furVis1).Load(int3(pixel, 0));
    float3 worldPos = vis1.xyz;
    float hitH = vis1.w;
    float3 macroNormalW = sfUnpackOctUnit(vis0.y);
    float3 hairTangentW = sfUnpackOctUnit(vis0.z);
    uint packedVarGuard = (vis0.x >> 16u) & 0xFFu;
    float strandVariation = float(packedVarGuard & 0x3Fu) / 63.0;
    float guardWeight = float((packedVarGuard >> 6u) & 0x3u) / 3.0;
    float coreAlpha = float((vis0.x >> 24u) & 0xFFu) / 255.0;
    float2 uv = float2(f16tof32(vis0.w & 0xFFFFu), f16tof32(vis0.w >> 16u));

    float2 screenUv = (float2(pixel) + 0.5) / max(float2(p.width, p.height), float2(1.0));
    float viewDepthM = max(dot(worldPos - cam.eyeNear.xyz, cam.forwardFar.xyz), cam.eyeNear.w);

    float3 radiance = sfEvaluateShading(
        p, inst, worldPos, macroNormalW, hairTangentW, uv, hitH, strandVariation, screenUv, viewDepthM, guardWeight);
    return float4(lerp(opaque.rgb, radiance, coreAlpha), 1.0);
}

float4 sfFinBlendFragmentCore(ShellFurPassParams p, ShellFurFinVertex input)
{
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
        saturate(input.finHeight), finVar, screenUv, viewDepthM, 0.0, false);

    return float4(radiance * alpha, alpha);
}

// Path 2 Fin Fragment Shader: Hardware Premultiplied Alpha-Blended Silhouette Fins.
[shader("fragment")]
[earlydepthstencil]
float4 shellFurFinBlendFragmentMain(ShellFurFinVertex input) : SV_Target0
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    return sfFinBlendFragmentCore(p, input);
}

// Path 2 Instrumented Fin Fragment Shader: Hardware Early-Z Silhouette Fin Overdraw counter.
[shader("fragment")]
[earlydepthstencil]
float4 shellFurFinBlendOverdrawFragmentMain(ShellFurFinVertex input) : SV_Target0
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    sfRecordOverdraw(p, input.position.xy);
    return sfFinBlendFragmentCore(p, input);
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

    if (p.debugView == 7u && p.hasOverdrawBuffer != 0u) {
        uint count = resolveUniform(p.overdrawBuffer)[uint(pixel.y) * p.width + uint(pixel.x)];
        float3 heat = (count == 0u)
            ? (baseColor.rgb * 0.16)
            : sfOverdrawHeatmapColor(count);
        float3 outHeat = (p.preExposedHdr != 0u && count != 0u)
            ? min(max(heat * max(p.hdrPreExposure, 1e-6), float3(0.0)), float3(65000.0))
            : heat;
        resolveUniform(p.outColor)[pixel] = float4(outHeat, 1.0);
        resolveUniform(p.outDeviceDepth)[pixel] = baseDepth;
        resolveUniform(p.outMotionVectors)[pixel] = baseMotion;
        return;
    }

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
    uint packedVarGuard = (vis0.x >> 16u) & 0xFFu;
    float strandVariation = float(packedVarGuard & 0x3Fu) / 63.0;
    float guardWeight = float((packedVarGuard >> 6u) & 0x3u) / 3.0;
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
            p, inst, worldPos, macroNormalW, hairTangentW, uv, hitH, strandVariation, screenUv, viewDepthM, guardWeight);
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

// Half-res RGBA16F opaqueColor + linearDepth mip pyramid builder for lightweight SS-FurBounce.
// Mip 0 packs foreground opaqueColor (firefly-clamped) + exact linear viewDepthM (0 = sky);
// Mip >0 applies foreground-depth-weighted downsampling so nearby wooden shelves do not smear into distant walls.
[shader("compute")]
[numthreads(8, 8, 1)]
void shellFurBounceDownsampleMain(uint3 tid : SV_DispatchThreadID)
{
    ShellFurBounceBuildParams p = getParameters<ShellFurBounceBuildParams>();
    if (tid.x >= p.dstWidth || tid.y >= p.dstHeight || p.srcWidth == 0u || p.srcHeight == 0u) {
        return;
    }

    uint x0 = (tid.x * p.srcWidth) / p.dstWidth;
    uint x1 = min(((tid.x + 1u) * p.srcWidth + p.dstWidth - 1u) / p.dstWidth - 1u, p.srcWidth - 1u);
    uint y0 = (tid.y * p.srcHeight) / p.dstHeight;
    uint y1 = min(((tid.y + 1u) * p.srcHeight + p.dstHeight - 1u) / p.dstHeight - 1u, p.srcHeight - 1u);

    Texture2D<float4> srcColor = resolveUniform(p.srcColor);
    float maxRad = max(p.maxRadiance, 0.5);

    if (p.mipLevel == 0u) {
        Texture2D<float> srcDepth = resolveUniform(p.srcDepth);
        ShellFurCamera cam = p.camera.load(0);
        float3 rgbSum = float3(0.0);
        float depthSum = 0.0;
        float wSum = 0.0;
        for (uint sy = y0; sy <= y1; ++sy) {
            for (uint sx = x0; sx <= x1; ++sx) {
                float z = srcDepth.Load(int3(int(sx), int(sy), 0));
                float linDepth = sfLinearizeReversedZ(cam, z);
                if (linDepth <= 1e-4) {
                    continue;
                }
                float3 rgb = srcColor.Load(int3(int(sx), int(sy), 0)).rgb;
                if (!all(isfinite(rgb))) {
                    continue;
                }
                rgbSum += min(max(rgb, float3(0.0)), float3(maxRad));
                depthSum += linDepth;
                wSum += 1.0;
            }
        }
        float4 outVal = (wSum > 0.0) ? float4(rgbSum / wSum, depthSum / wSum) : float4(0.0, 0.0, 0.0, 0.0);
        resolveUniform(p.dstMip)[int2(tid.xy)] = outVal;
        return;
    }

    float minDepth = 1e9;
    for (uint sy = y0; sy <= y1; ++sy) {
        for (uint sx = x0; sx <= x1; ++sx) {
            float d = srcColor.Load(int3(int(sx), int(sy), 0)).a;
            if (d > 1e-4 && isfinite(d)) {
                minDepth = min(minDepth, d);
            }
        }
    }
    if (minDepth > 1e8) {
        resolveUniform(p.dstMip)[int2(tid.xy)] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float3 rgbSum = float3(0.0);
    float depthSum = 0.0;
    float wSum = 0.0;
    for (uint sy = y0; sy <= y1; ++sy) {
        for (uint sx = x0; sx <= x1; ++sx) {
            float4 cd = srcColor.Load(int3(int(sx), int(sy), 0));
            if (cd.a <= 1e-4 || !isfinite(cd.a)) {
                continue;
            }
            float w = 1.0 / (0.18 + max(cd.a - minDepth, 0.0));
            rgbSum += min(max(cd.rgb, float3(0.0)), float3(maxRad)) * w;
            depthSum += cd.a * w;
            wSum += w;
        }
    }
    float4 outVal = (wSum > 0.0) ? float4(rgbSum / wSum, depthSum / wSum) : float4(0.0, 0.0, 0.0, 0.0);
    resolveUniform(p.dstMip)[int2(tid.xy)] = outVal;
}

// Clears the W*H per-pixel overdraw buffer, atomic reversed-Z tracker, and 260-uint histogram buffer.
[shader("compute")]
[numthreads(256, 1, 1)]
void shellFurOverdrawClearMain(uint3 tid : SV_DispatchThreadID)
{
    ShellFurOverdrawParams p = getParameters<ShellFurOverdrawParams>();
    uint idx = tid.x;
    if (idx < p.pixelCount) {
        resolveUniform(p.overdrawBuffer)[idx] = 0u;
        resolveUniform(p.overdrawDepthBuffer)[idx] = 0u;
    }
    if (idx < p.statsUintCount) {
        resolveUniform(p.histogramBuffer)[idx] = (idx == 259u) ? p.pixelCount : 0u;
    }
}

groupshared uint gsOverdrawBins[256];
groupshared uint gsOverdrawSum;
groupshared uint gsOverdrawCovered;
groupshared uint gsOverdrawMax;

// Reduces the W*H per-pixel overdraw buffer into a 256-bin histogram + sum/covered/max aggregates.
[shader("compute")]
[numthreads(256, 1, 1)]
void shellFurOverdrawReduceMain(uint3 tid : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
    ShellFurOverdrawParams p = getParameters<ShellFurOverdrawParams>();
    gsOverdrawBins[lane] = 0u;
    if (lane == 0u) {
        gsOverdrawSum = 0u;
        gsOverdrawCovered = 0u;
        gsOverdrawMax = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint idx = tid.x;
    if (idx < p.pixelCount) {
        uint count = resolveUniform(p.overdrawBuffer)[idx];
        uint bin = min(count, 255u);
        InterlockedAdd(gsOverdrawBins[bin], 1u);
        if (count > 0u) {
            InterlockedAdd(gsOverdrawSum, count);
            InterlockedAdd(gsOverdrawCovered, 1u);
            InterlockedMax(gsOverdrawMax, count);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint binCount = gsOverdrawBins[lane];
    if (binCount > 0u) {
        InterlockedAdd(resolveUniform(p.histogramBuffer)[lane], binCount);
    }
    if (lane == 0u) {
        if (gsOverdrawSum > 0u) {
            InterlockedAdd(resolveUniform(p.histogramBuffer)[256], gsOverdrawSum);
        }
        if (gsOverdrawCovered > 0u) {
            InterlockedAdd(resolveUniform(p.histogramBuffer)[257], gsOverdrawCovered);
        }
        if (gsOverdrawMax > 0u) {
            InterlockedMax(resolveUniform(p.histogramBuffer)[258], gsOverdrawMax);
        }
    }
}

// Fullscreen fragment visualizer for ShellFurBlendPass Overdraw Heatmap (debugView == 7).
[shader("fragment")]
float4 shellFurOverdrawBlendFragMain(ShellFurSeedVertOut input) : SV_Target0
{
    ShellFurPassParams p = getParameters<ShellFurPassParams>();
    uint2 px = uint2(input.position.xy);
    uint count = 0u;
    if (p.hasOverdrawBuffer != 0u && px.x < p.width && px.y < p.height) {
        count = resolveUniform(p.overdrawBuffer)[px.y * p.width + px.x];
    }
    if (count == 0u) {
        float3 base = (p.hasOpaqueColor != 0u)
            ? resolveUniform(p.opaqueColor).Load(int3(int2(px), 0)).rgb * 0.16
            : float3(0.02, 0.022, 0.028);
        return float4(base, 1.0);
    }
    float3 heat = sfOverdrawHeatmapColor(count);
    if (p.preExposedHdr != 0u) {
        heat = min(max(heat * max(p.hdrPreExposure, 1e-6), float3(0.0)), float3(65000.0));
    }
    return float4(heat, 1.0);
}

// ============================================================================
// Compute Pre-Cull + Current-Frame Per-Layer HZB + Indirect Command Generation
// ============================================================================

uint sfPreCullBucketForLayer(
    ShellFurPreCullParams p,
    uint slot,
    uint activeShells,
    uint maxShells,
    uint depthBin)
{
    uint globalLayer = (slot * maxShells + activeShells - 1u) / max(activeShells, 1u);
    globalLayer = min(globalLayer, max(p.maxShellCount, 1u) - 1u);
    if (p.renderMode == 1u) {
        // Hardware Alpha-Blend: height-monotonic global inner -> outer ordering.
        return min(globalLayer, 63u);
    }
    // Deferred Stochastic Early-Z: global outer -> inner ordering, with 4-quartile front-to-back depth order per layer.
    uint invLayer = (max(p.maxShellCount, 1u) - 1u) - globalLayer;
    return min(invLayer * 4u + min(depthBin, 3u), kShellFurPreCullMaxBuckets - 1u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void shellFurPreCullClearMain(uint3 tid : SV_DispatchThreadID)
{
    ShellFurPreCullParams p = getParameters<ShellFurPreCullParams>();
    uint idx = tid.x;
    if (idx >= kShellFurPreCullStateUints) {
        return;
    }
    uint val = 0u;
    if (idx == kShellFurStateMinViewZ) {
        val = 0x7F7FFFFFu; // +FLT_MAX
    } else if (idx == (kShellFurStateScatterCmdOffset + 1u) || idx == (kShellFurStateScatterCmdOffset + 2u)) {
        val = 1u; // scatterDispatchCmd = {0, 1, 1}
    }
    resolveUniform(p.stateBuffer)[idx] = val;
}

// Pass 1: Per-cluster frustum, normal-cone, bald-area, view-angle LOD, and current-frame per-shell-height HZB culling.
[shader("compute")]
[numthreads(64, 1, 1)]
void shellFurPreCullClustersMain(uint3 tid : SV_DispatchThreadID)
{
    ShellFurPreCullParams p = getParameters<ShellFurPreCullParams>();
    uint clusterIndex = tid.x;
    if (clusterIndex >= p.clusterCount || p.debugView == 6u) {
        return;
    }

    ShellFurCluster cluster = p.clusters.load(clusterIndex);
    uint instIndex = cluster.meta.x;
    if (instIndex >= p.instanceCount) {
        return;
    }
    ShellFurInstanceGPU inst = p.instances.load(instIndex);
    if (inst.modeFlags.w == 0u || inst.modeFlags.x == 0u || inst.shellParams0.x <= 1e-5) {
        return;
    }

    float clusterMaxLen = 1.0;
    float clusterMaxCov = 1.0;
    if (cluster.meta.y != 0u) {
        clusterMaxLen = float(cluster.meta.y & 0xFFFFu) / 65535.0;
        clusterMaxCov = float(cluster.meta.y >> 16u) / 65535.0;
    }
    if (p.enableAdaptiveLod != 0u && (clusterMaxCov <= 0.04 || clusterMaxLen <= 0.02)) {
        if (p.hasStatsBuffer != 0u) {
            InterlockedAdd(resolveUniform(p.statsBuffer)[2], 1u);
        }
        return;
    }

    ShellFurCamera cam = p.camera.load(0);
    float3 worldCenter = sfTransformPoint(
        inst.worldRow0, inst.worldRow1, inst.worldRow2, cluster.localBoundingSphere.xyz);
    float worldScale = sfMaxScale3(inst.worldRow0, inst.worldRow1, inst.worldRow2);
    float baseWorldRadius = cluster.localBoundingSphere.w * worldScale;
    float furLen = inst.shellParams0.x;
    float effectiveFurLen = (p.enableAdaptiveLod != 0u) ? (furLen * max(clusterMaxLen, 0.12)) : furLen;
    float combStrength = inst.shellParams2.y;
    float maxDisp = inst.shadingParams1.w;
    float proxyBias = max(asfloat(inst.ranges.w), 0.0);

    uint maxShells = clamp(inst.modeFlags.x, 1u, kShellFurMaxShellCount);
    uint activeShells = maxShells;

    float3 rel = worldCenter - cam.eyeNear.xyz;
    float viewZ = dot(rel, cam.forwardFar.xyz);
    float zNear = max(cam.eyeNear.w, 1e-4);
    float zFar = max(cam.forwardFar.w, zNear + 1e-3);
    bool isOrtho = cam.rightTan.w < 0.0;

    // Conservative coarse radius using precomputed clusterMaxLen height.
    float maxClusterH = (p.enableAdaptiveLod != 0u) ? saturate(clusterMaxLen + 0.05) : 1.0;
    float coarseRadius = sfShellLayerBoundingRadius(baseWorldRadius, effectiveFurLen, maxClusterH, combStrength, maxDisp, proxyBias);

    // 1. Frustum cull
    if (viewZ + coarseRadius < zNear || viewZ - coarseRadius > zFar) {
        if (p.hasStatsBuffer != 0u) {
            InterlockedAdd(resolveUniform(p.statsBuffer)[2], 1u);
        }
        return;
    }
    float halfH = isOrtho ? (-cam.rightTan.w) : (max(viewZ, zNear) * cam.rightTan.w);
    float halfW = halfH * max(cam.upAspect.w, 1e-3);
    float viewX = abs(dot(rel, cam.rightTan.xyz));
    float viewY = abs(dot(rel, cam.upAspect.xyz));
    if (viewX > halfW + coarseRadius * 1.25 || viewY > halfH + coarseRadius * 1.25) {
        if (p.hasStatsBuffer != 0u) {
            InterlockedAdd(resolveUniform(p.statsBuffer)[2], 1u);
        }
        return;
    }

    // 2. Normal-cone backface cull
    if (p.enableNormalConeCull != 0u && cluster.normalCone.w < 1.45) {
        float3 coneAxisW = sfSafeNormalize(
            sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, cluster.normalCone.xyz),
            float3(0.0, 1.0, 0.0));
        if (sfIsNormalConeBackfacing(worldCenter, coarseRadius, coneAxisW, cluster.normalCone.w, cam.eyeNear.xyz, 0.22)) {
            if (p.hasStatsBuffer != 0u) {
                InterlockedAdd(resolveUniform(p.statsBuffer)[4], 1u);
            }
            return;
        }
    }

    // 3. Adaptive shell count (distance + local max length + view-angle normalCone.V)
    float clusterMaxSinTheta = 1.0;
    if (cluster.normalCone.w < 1.45) {
        float3 coneAxisW = sfSafeNormalize(
            sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, cluster.normalCone.xyz),
            float3(0.0, 1.0, 0.0));
        float3 toCam = cam.eyeNear.xyz - worldCenter;
        float camDist = max(length(toCam), 1e-4);
        float axisCos = dot(coneAxisW, toCam / camDist);
        if (axisCos > 0.0) {
            float sphereAngle = asin(min(coarseRadius / camDist, 1.0));
            float axisAngle = acos(clamp(axisCos, -1.0, 1.0));
            float maxTheta = min(axisAngle + cluster.normalCone.w + sphereAngle, 1.5707963);
            clusterMaxSinTheta = sin(maxTheta);
        }
    }
    if (p.enableAdaptiveLod != 0u && p.height > 0u) {
        float viewZNear = max(viewZ - baseWorldRadius, zNear);
        float halfHNear = isOrtho ? (-cam.rightTan.w) : (viewZNear * cam.rightTan.w);
        float projectedFurPixels = (effectiveFurLen / max(2.0 * halfHNear, 1e-4)) * float(p.height);
        float lodFullPx = max(inst.finLodParams.z, 2.0);
        float lodCullPx = max(inst.finLodParams.w, 0.0);
        if (projectedFurPixels < lodCullPx) {
            if (p.hasStatsBuffer != 0u) {
                InterlockedAdd(resolveUniform(p.statsBuffer)[2], 1u);
            }
            return;
        }

        float viewAngleScale = 1.0;
        if (cluster.normalCone.w < 1.45) {
            float frontFloor = (inst.shellParams2.z >= 0.99)
                ? lerp(0.46, 0.56, saturate(inst.shellParams2.y * 0.45))
                : 0.72;
            viewAngleScale = lerp(frontFloor, 1.0, smoothstep(0.18, 0.85, clusterMaxSinTheta));
        }

        float lodT = saturate((projectedFurPixels - lodCullPx) / max(lodFullPx - lodCullPx, 1.0));
        uint minShells = (projectedFurPixels < 2.2) ? 1u : 4u;
        float targetShellsF = lerp(float(minShells), float(maxShells) * viewAngleScale, sqrt(lodT));
        activeShells = clamp(uint(ceil(targetShellsF)), minShells, maxShells);
    }

    // Determine highest non-empty shell slot from precomputed clusterMaxLen.
    float dh = 1.0 / float(max(activeShells, 1u));
    float maxNeededH = clusterMaxLen + dh * 0.5 + 0.025;
    uint emittedTop = activeShells;
    if (p.enableAdaptiveLod != 0u) {
        while (emittedTop > 0u &&
               sfShellHeight(emittedTop - 1u, activeShells, inst.shellParams0.y) > maxNeededH) {
            emittedTop -= 1u;
        }
    }
    if (emittedTop == 0u) {
        return;
    }
    uint maxVisibleSlot = emittedTop - 1u;
    uint minVisibleSlot = 0u;

    // Disjoint Hybrid Deferred-Core (mode 1) vs Alpha-Tip (mode 2) shell partition: Core U Tip = [0..emittedTop-1], Core ^ Tip = empty!
    if (p.hybridSplitMode != 0u) {
        if (emittedTop <= 2u) {
            if (p.hybridSplitMode == 1u) {
                return; // Very thin clusters stay 100% in Alpha-Tip.
            }
        } else {
            float baseSplitFrac = clamp(asfloat(p.hybridSplitFracBits), 0.15, 0.85);
            // Keep grazing silhouettes softer (smaller core fraction) while locking front/mid fur into O(1) Deferred Core.
            float silScale = lerp(1.0, 0.55, smoothstep(0.75, 0.96, clusterMaxSinTheta));
            float effFrac = clamp(baseSplitFrac * silScale, 0.15, 0.85);
            uint splitSlot = min(uint(floor(float(emittedTop - 1u) * effFrac)), emittedTop - 2u);
            if (p.hybridSplitMode == 1u) {
                maxVisibleSlot = splitSlot;
            } else {
                minVisibleSlot = splitSlot + 1u;
            }
        }
    }

    // 4. Current-Frame Reversed-Z HZB Occlusion Culling with exact per-shell-height bounding radius!
    if (p.enableHzbCull != 0u && p.hasHzb != 0u) {
        float topH = sfShellHeight(maxVisibleSlot, activeShells, inst.shellParams0.y);
        float topRadius = sfShellLayerBoundingRadius(baseWorldRadius, effectiveFurLen, topH, combStrength, maxDisp, proxyBias);
        if (sfIsOccludedByCurrentHzb(p.hzbTexture, p.hzbSizeMipCount, cam, worldCenter, topRadius)) {
            if (p.hasStatsBuffer != 0u) {
                InterlockedAdd(resolveUniform(p.statsBuffer)[5], 1u);
            }
            return;
        }
        // Monotonicity test: if lowest shell in our partition is visible, all outer layers are visible in O(1);
        // otherwise binary-search for the exact lowest shell layer poking out from behind the occluder!
        float loH = sfShellHeight(minVisibleSlot, activeShells, inst.shellParams0.y);
        float loRadius = (minVisibleSlot == 0u)
            ? (baseWorldRadius + proxyBias + 0.002)
            : sfShellLayerBoundingRadius(baseWorldRadius, effectiveFurLen, loH, combStrength, maxDisp, proxyBias);
        if (maxVisibleSlot > minVisibleSlot &&
            sfIsOccludedByCurrentHzb(p.hzbTexture, p.hzbSizeMipCount, cam, worldCenter, loRadius)) {
            uint lo = minVisibleSlot;
            uint hi = maxVisibleSlot;
            for (uint iter = 0u; iter < 6u && lo < hi; ++iter) {
                uint mid = (lo + hi) >> 1u;
                float midH = sfShellHeight(mid, activeShells, inst.shellParams0.y);
                float midR = sfShellLayerBoundingRadius(baseWorldRadius, effectiveFurLen, midH, combStrength, maxDisp, proxyBias);
                if (sfIsOccludedByCurrentHzb(p.hzbTexture, p.hzbSizeMipCount, cam, worldCenter, midR)) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            minVisibleSlot = lo;
        }
    }

    uint outIdx = 0u;
    InterlockedAdd(resolveUniform(p.stateBuffer)[kShellFurStateVisibleClusterCount], 1u, outIdx);
    uint groupsNeeded = (outIdx + 64u) / 64u;
    InterlockedMax(resolveUniform(p.stateBuffer)[kShellFurStateScatterCmdOffset], groupsNeeded);

    uint viewZBits = asuint(max(viewZ, 0.0));
    InterlockedMin(resolveUniform(p.stateBuffer)[kShellFurStateMinViewZ], viewZBits);
    InterlockedMax(resolveUniform(p.stateBuffer)[kShellFurStateMaxViewZ], viewZBits);

    uint packedShells =
        (activeShells & 0xFFu) |
        ((maxShells & 0xFFu) << 8u) |
        ((minVisibleSlot & 0xFFu) << 16u) |
        ((maxVisibleSlot & 0xFFu) << 24u);
    resolveUniform(p.visibleClustersBuffer)[outIdx * 4u + 0u] = clusterIndex;
    resolveUniform(p.visibleClustersBuffer)[outIdx * 4u + 1u] = packedShells;
    resolveUniform(p.visibleClustersBuffer)[outIdx * 4u + 2u] = viewZBits;
    resolveUniform(p.visibleClustersBuffer)[outIdx * 4u + 3u] = 0u;

    if (p.hasStatsBuffer != 0u) {
        uint emitted = 0u;
        if (maxVisibleSlot >= minVisibleSlot) {
            uint span = maxVisibleSlot - minVisibleSlot;
            emitted = (p.hybridSplitMode == 1u && span >= 3u) ? ((span + 1u) / 2u + 1u) : (span + 1u);
        }
        InterlockedAdd(resolveUniform(p.statsBuffer)[0], emitted);
        InterlockedAdd(resolveUniform(p.statsBuffer)[1], emitted);
    }
}

// Pass 1b: Fin cluster pre-culling using current-frame opaqueDepth HZB & tight local fur length.
[shader("compute")]
[numthreads(64, 1, 1)]
void shellFurFinPreCullMain(uint3 tid : SV_DispatchThreadID)
{
    ShellFurPreCullParams p = getParameters<ShellFurPreCullParams>();
    uint finClusterIndex = tid.x;
    if (p.enableFins == 0u || finClusterIndex >= p.finClusterCount) {
        return;
    }
    ShellFurFinCluster fcluster = p.finClusters.load(finClusterIndex);
    uint instIndex = fcluster.ranges.z;
    if (instIndex >= p.instanceCount) {
        return;
    }
    ShellFurInstanceGPU inst = p.instances.load(instIndex);
    float finOpacity = inst.finLodParams.x;
    float furLen = inst.shellParams0.x;
    if (inst.modeFlags.w == 0u || finOpacity <= 1e-3 || furLen <= 1e-5) {
        return;
    }

    float finMaxLen = 1.0;
    float finMaxCov = 1.0;
    if (fcluster.ranges.w != 0u) {
        finMaxLen = float(fcluster.ranges.w & 0xFFFFu) / 65535.0;
        finMaxCov = float(fcluster.ranges.w >> 16u) / 65535.0;
    }
    if (p.enableAdaptiveLod != 0u && (finMaxCov <= 0.04 || finMaxLen <= 0.02)) {
        return;
    }

    ShellFurCamera cam = p.camera.load(0);
    float effectiveFinLen = (p.enableAdaptiveLod != 0u) ? (furLen * max(finMaxLen, 0.12)) : furLen;
    float3 worldCenter = sfTransformPoint(
        inst.worldRow0, inst.worldRow1, inst.worldRow2, fcluster.localBoundingSphere.xyz);
    float worldScale = sfMaxScale3(inst.worldRow0, inst.worldRow1, inst.worldRow2);
    float baseRadius = fcluster.localBoundingSphere.w * worldScale;
    float maxFinH = (p.enableAdaptiveLod != 0u) ? saturate(finMaxLen + 0.05) : 1.0;
    float worldRadius = sfShellLayerBoundingRadius(
        baseRadius, effectiveFinLen, maxFinH, inst.shellParams2.y, inst.shadingParams1.w);

    float3 rel = worldCenter - cam.eyeNear.xyz;
    float viewZ = dot(rel, cam.forwardFar.xyz);
    float zNear = max(cam.eyeNear.w, 1e-4);
    float zFar = max(cam.forwardFar.w, zNear + 1e-3);
    if (viewZ + worldRadius < zNear || viewZ - worldRadius > zFar) {
        return;
    }
    bool isOrtho = cam.rightTan.w < 0.0;
    float halfH = isOrtho ? (-cam.rightTan.w) : (max(viewZ, zNear) * cam.rightTan.w);
    float halfW = halfH * max(cam.upAspect.w, 1e-3);
    float viewX = abs(dot(rel, cam.rightTan.xyz));
    float viewY = abs(dot(rel, cam.upAspect.xyz));
    if (viewX > halfW + worldRadius * 1.25 || viewY > halfH + worldRadius * 1.25) {
        return;
    }

    if (p.enableNormalConeCull != 0u && fcluster.normalCone.w < 1.45) {
        float3 coneAxisW = sfSafeNormalize(
            sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, fcluster.normalCone.xyz),
            float3(0.0, 1.0, 0.0));
        float rawThresh = clamp(inst.finLodParams.y, 0.05, 0.90);
        float effThresh = (p.enableAdaptiveLod != 0u) ? min(rawThresh * 0.50, 0.22) : rawThresh;
        float finMargin = asin(effThresh) + 0.12;
        bool finCulled = sfIsNormalConeBackfacing(worldCenter, worldRadius, coneAxisW, fcluster.normalCone.w, cam.eyeNear.xyz, finMargin);
        // Conservative front-facing fin cone cull: if EVERY normal in the cluster strictly satisfies N.V > effThresh + 0.04,
        // no edge in this cluster can straddle the silhouette or fall inside the grazing band.
        if (!finCulled) {
            float3 toCam = cam.eyeNear.xyz - worldCenter;
            float camDist = max(length(toCam), 1e-4);
            if (camDist > worldRadius * 1.05) {
                float axisCos = dot(coneAxisW, toCam / camDist);
                if (axisCos > 0.0) {
                    float axisAngle = acos(clamp(axisCos, -1.0, 1.0));
                    float sphereAngle = asin(min(worldRadius / camDist, 1.0));
                    float maxAngle = axisAngle + fcluster.normalCone.w + sphereAngle;
                    if (maxAngle < 1.5707963 && cos(maxAngle) > effThresh + 0.04) {
                        finCulled = true;
                    }
                }
            }
        }
        if (finCulled) {
            if (p.hasStatsBuffer != 0u) {
                InterlockedAdd(resolveUniform(p.statsBuffer)[6], 1u);
            }
            return;
        }
    }

    if (p.enableHzbCull != 0u && p.hasHzb != 0u) {
        if (sfIsOccludedByCurrentHzb(p.hzbTexture, p.hzbSizeMipCount, cam, worldCenter, worldRadius)) {
            if (p.hasStatsBuffer != 0u) {
                InterlockedAdd(resolveUniform(p.statsBuffer)[6], 1u);
            }
            return;
        }
    }

    float viewZNear = max(viewZ - baseRadius, zNear);
    float halfHNear = isOrtho ? (-cam.rightTan.w) : (viewZNear * cam.rightTan.w);
    float projectedFurPx = (p.height > 0u) ? ((effectiveFinLen / max(2.0 * halfHNear, 1e-4)) * float(p.height)) : 16.0;
    float lodFade = (p.enableAdaptiveLod != 0u) ? saturate((projectedFurPx - 1.25) / 3.0) : 1.0;
    if (lodFade <= 0.01) {
        return;
    }

    uint outSlot = 0u;
    InterlockedAdd(resolveUniform(p.stateBuffer)[kShellFurStateVisibleFinCount], 1u, outSlot);
    resolveUniform(p.visibleFinClustersBuffer)[outSlot] = finClusterIndex;
}

// Pass 2: Counts shell tasks per ordered bucket (Blend: inner->outer; Deferred: outer->inner + 4-quartile front->back).
[shader("compute")]
[numthreads(64, 1, 1)]
void shellFurPreCullCountBucketsMain(uint3 tid : SV_DispatchThreadID)
{
    ShellFurPreCullParams p = getParameters<ShellFurPreCullParams>();
    uint visCount = resolveUniform(p.stateBuffer)[kShellFurStateVisibleClusterCount];
    uint idx = tid.x;
    if (idx >= visCount) {
        return;
    }

    uint packedShells = resolveUniform(p.visibleClustersBuffer)[idx * 4u + 1u];
    uint activeShells = max(packedShells & 0xFFu, 1u);
    uint maxShells = max((packedShells >> 8u) & 0xFFu, 1u);
    uint minSlot = (packedShells >> 16u) & 0xFFu;
    uint maxSlot = (packedShells >> 24u) & 0xFFu;
    float viewZ = asfloat(resolveUniform(p.visibleClustersBuffer)[idx * 4u + 2u]);

    uint depthBin = 0u;
    if (p.renderMode == 0u) {
        float minZ = asfloat(resolveUniform(p.stateBuffer)[kShellFurStateMinViewZ]);
        float maxZ = asfloat(resolveUniform(p.stateBuffer)[kShellFurStateMaxViewZ]);
        float span = max(maxZ - minZ, 1e-4);
        depthBin = min(uint(saturate((viewZ - minZ) / span) * 4.0), 3u);
    }

    uint slotStep = (p.hybridSplitMode == 1u && maxSlot >= minSlot && (maxSlot - minSlot) >= 3u) ? 2u : 1u;
    for (uint slot = minSlot; slot <= maxSlot; ) {
        uint bucket = sfPreCullBucketForLayer(p, slot, activeShells, maxShells, depthBin);
        InterlockedAdd(resolveUniform(p.stateBuffer)[bucket], 1u);
        if (slot == maxSlot) {
            break;
        }
        slot = min(slot + slotStep, maxSlot);
    }
}

groupshared uint gsPreCullScan[256];

// Pass 3: Single-workgroup 256-bucket exclusive prefix sum + Indirect DrawMeshTasks command emission.
[shader("compute")]
[numthreads(256, 1, 1)]
void shellFurPreCullBuildOffsetsMain(uint lane : SV_GroupIndex)
{
    ShellFurPreCullParams p = getParameters<ShellFurPreCullParams>();
    uint myCount = resolveUniform(p.stateBuffer)[lane];
    gsPreCullScan[lane] = myCount;
    GroupMemoryBarrierWithGroupSync();

    // Hillis-Steele inclusive scan over 256 buckets.
    [unroll] for (uint stride = 1u; stride < 256u; stride <<= 1u) {
        uint val = (lane >= stride) ? gsPreCullScan[lane - stride] : 0u;
        GroupMemoryBarrierWithGroupSync();
        gsPreCullScan[lane] += val;
        GroupMemoryBarrierWithGroupSync();
    }

    uint inclusive = gsPreCullScan[lane];
    uint exclusive = inclusive - myCount;
    resolveUniform(p.stateBuffer)[256u + lane] = exclusive;
    resolveUniform(p.stateBuffer)[512u + lane] = exclusive;

    if (lane == 255u) {
        uint totalShellTasks = min(inclusive, p.maxShellTaskCapacity);
        uint shellStrideX = min(totalShellTasks, kShellFurIndirectRowStride);
        uint shellGroupsY = (totalShellTasks > 0u) ? ((totalShellTasks + shellStrideX - 1u) / shellStrideX) : 0u;
        resolveUniform(p.stateBuffer)[kShellFurStateShellCmdOffset + 0u] = (totalShellTasks > 0u) ? shellStrideX : 0u;
        resolveUniform(p.stateBuffer)[kShellFurStateShellCmdOffset + 1u] = shellGroupsY;
        resolveUniform(p.stateBuffer)[kShellFurStateShellCmdOffset + 2u] = (totalShellTasks > 0u) ? 1u : 0u;

        uint finCount = min(resolveUniform(p.stateBuffer)[kShellFurStateVisibleFinCount], p.finClusterCount);
        uint finStrideX = min(finCount, kShellFurIndirectRowStride);
        uint finGroupsY = (finCount > 0u) ? ((finCount + finStrideX - 1u) / finStrideX) : 0u;
        resolveUniform(p.stateBuffer)[kShellFurStateFinCmdOffset + 0u] = (finCount > 0u) ? finStrideX : 0u;
        resolveUniform(p.stateBuffer)[kShellFurStateFinCmdOffset + 1u] = finGroupsY;
        resolveUniform(p.stateBuffer)[kShellFurStateFinCmdOffset + 2u] = (finCount > 0u) ? 1u : 0u;

        resolveUniform(p.stateBuffer)[kShellFurStateMetaOffset + 0u] = totalShellTasks;
        resolveUniform(p.stateBuffer)[kShellFurStateMetaOffset + 1u] = max(shellStrideX, 1u);
        resolveUniform(p.stateBuffer)[kShellFurStateMetaOffset + 2u] = finCount;
        resolveUniform(p.stateBuffer)[kShellFurStateMetaOffset + 3u] = max(finStrideX, 1u);
    }
}

// Pass 4: Scatters surviving (cluster, layer) tasks into globally ordered compacted shellTasksBuffer.
[shader("compute")]
[numthreads(64, 1, 1)]
void shellFurPreCullScatterMain(uint3 tid : SV_DispatchThreadID)
{
    ShellFurPreCullParams p = getParameters<ShellFurPreCullParams>();
    uint visCount = resolveUniform(p.stateBuffer)[kShellFurStateVisibleClusterCount];
    uint idx = tid.x;
    if (idx >= visCount) {
        return;
    }

    uint clusterIndex = resolveUniform(p.visibleClustersBuffer)[idx * 4u + 0u];
    uint packedShells = resolveUniform(p.visibleClustersBuffer)[idx * 4u + 1u];
    uint activeShells = max(packedShells & 0xFFu, 1u);
    uint maxShells = max((packedShells >> 8u) & 0xFFu, 1u);
    uint minSlot = (packedShells >> 16u) & 0xFFu;
    uint maxSlot = (packedShells >> 24u) & 0xFFu;
    float viewZ = asfloat(resolveUniform(p.visibleClustersBuffer)[idx * 4u + 2u]);

    uint depthBin = 0u;
    if (p.renderMode == 0u) {
        float minZ = asfloat(resolveUniform(p.stateBuffer)[kShellFurStateMinViewZ]);
        float maxZ = asfloat(resolveUniform(p.stateBuffer)[kShellFurStateMaxViewZ]);
        float span = max(maxZ - minZ, 1e-4);
        depthBin = min(uint(saturate((viewZ - minZ) / span) * 4.0), 3u);
    }

    uint slotStep = (p.hybridSplitMode == 1u && maxSlot >= minSlot && (maxSlot - minSlot) >= 3u) ? 2u : 1u;
    for (uint slot = minSlot; slot <= maxSlot; ) {
        uint bucket = sfPreCullBucketForLayer(p, slot, activeShells, maxShells, depthBin);
        uint dst = 0u;
        InterlockedAdd(resolveUniform(p.stateBuffer)[512u + bucket], 1u, dst);
        if (dst < p.maxShellTaskCapacity) {
            uint packedTask =
                (slot & 0xFFu) |
                ((activeShells & 0xFFu) << 8u) |
                ((maxShells & 0xFFu) << 16u);
            resolveUniform(p.shellTasksBuffer)[dst * 2u + 0u] = clusterIndex;
            resolveUniform(p.shellTasksBuffer)[dst * 2u + 1u] = packedTask;
        }
        if (slot == maxSlot) {
            break;
        }
        slot = min(slot + slotStep, maxSlot);
    }
}

// ============================================================================
// World Virtual Shadow Map (VSM) Fuzzy Silhouette Shadow Caster
// Rasterizes alpha-tested fuzzy Shell-Fur silhouettes directly into allocated
// VSM physical pages (D32Sfloat Texture2DArray) before VSM projection & publish.
// ============================================================================

static const uint kShellFurVsmMaxPagesPerCluster = 64u;

struct ShellFurVSMTaskPayload
{
    uint clusterIndex;
    uint level;
    uint pageCount;
    uint shadowShellCount;
    uint packedVirtPages[kShellFurVsmMaxPagesPerCluster]; // x | (y << 16)
    uint physicalPages[kShellFurVsmMaxPagesPerCluster];
};

struct ShellFurVSMShadowVertex
{
    float4 position : SV_Position;
    [vk::location(0)] float2 uv : TEXCOORD0;
    [vk::location(1)] float2 pagePos : TEXCOORD1;
    [vk::location(2)] nointerpolation float shellHeight : TEXCOORD2;
    [vk::location(3)] nointerpolation uint instanceIndex : TEXCOORD3;
};

struct ShellFurVSMShadowPrimitive
{
    uint layer : SV_RenderTargetArrayIndex;
};

groupshared ShellFurVSMTaskPayload gsShellFurVsmPayload;
groupshared uint gsVsmScanActive;
groupshared uint gsVsmPageBase;
groupshared uint gsVsmPagesPerAxis;
groupshared uint2 gsVsmMinPage;
groupshared uint2 gsVsmSpan;
groupshared uint gsVsmPageCount;
groupshared uint gsVsmShadowShells;

uint sfVsmAtlasLayer(uint physicalPage, uint physicalPagesX, uint physicalPagesY)
{
    uint layerPages = max(physicalPagesX * physicalPagesY, 1u);
    return physicalPage < layerPages ? 0u : physicalPage / layerPages;
}

float2 sfVsmAtlasPosition(float2 pagePosition, uint physicalPage, uint physicalPagesX, uint physicalPagesY)
{
    uint px = physicalPage % max(physicalPagesX, 1u);
    uint py = physicalPage / max(physicalPagesX, 1u);
    if (physicalPagesY > 0u && py >= physicalPagesY) {
        py %= physicalPagesY;
    }
    return (float2(px, py) + pagePosition) * (2.0 / float2(max(physicalPagesX, 1u), max(physicalPagesY, 1u))) - 1.0;
}

float4 sfVsmSampleLengthDensityMap(ShellFurVSMShadowParams p, ShellFurInstanceGPU inst, float2 uv)
{
    if ((inst.textureSlots.w & kShellFurTexFlagLengthDensity) == 0u ||
        inst.textureSlots.x >= p.furTextureCount) {
        return float4(1.0, 1.0, 0.5, 1.0);
    }
    uint handleIndex = p.furTextureHandles.load(inst.textureSlots.x);
    Texture2D<float4> tex = resolveNonUniform(ResourceHandle<Texture2D<float4>>(handleIndex));
    return tex.SampleLevel(resolveUniform(p.furTextureSampler), uv, 0.0);
}

void sfVsmSampleCombFlow(
    ShellFurVSMShadowParams p,
    ShellFurInstanceGPU inst,
    float2 uv,
    float3 normalW,
    float3 tangentW,
    float3 bitangentW,
    out float3 outCombDirW,
    out float outCombScale,
    out float outGravityScale)
{
    outCombDirW = sfTangentCombDir(normalW, inst.combDirWindFreq.xyz);
    outCombScale = 1.0;
    outGravityScale = 1.0;
    if ((inst.textureSlots.w & kShellFurTexFlagCombFlow) == 0u ||
        inst.textureSlots.y >= p.furTextureCount) {
        return;
    }
    uint handleIndex = p.furTextureHandles.load(inst.textureSlots.y);
    Texture2D<float4> tex = resolveNonUniform(ResourceHandle<Texture2D<float4>>(handleIndex));
    float4 flow = tex.SampleLevel(resolveUniform(p.furTextureSampler), uv, 0.0);
    float2 dirTS = flow.rg * 2.0 - 1.0;
    float dirLenSq = dot(dirTS, dirTS);
    if (dirLenSq > 1e-4) {
        float3 mappedW = tangentW * dirTS.x + bitangentW * dirTS.y;
        outCombDirW = sfSafeNormalize(mappedW - normalW * dot(mappedW, normalW), outCombDirW);
    }
    outCombScale = saturate(flow.b);
    outGravityScale = saturate(flow.a);
}

// Task Shader: 32-lane warp-parallel dirty-page discovery per (cluster, VSM clipmap/mip level).
// Skips sub-texel distant clipmap levels and warm cached pages, dispatching fuzzy shells only into dirty physical pages.
[shader("amplification")]
[numthreads(32, 1, 1)]
void shellFurVsmShadowTaskMain(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    ShellFurVSMShadowParams p = getParameters<ShellFurVSMShadowParams>();
    if (lane == 0u) {
        gsVsmScanActive = 0u;
        gsVsmPageCount = 0u;
        gsVsmShadowShells = 0u;

        uint clusterIndex = gid.x;
        uint level = gid.y;
        if (clusterIndex < p.clusterCount && level <= p.clipmapCount && p.pageSize > 0u) {
            ShellFurCluster cluster = p.clusters.load(clusterIndex);
            uint instIndex = cluster.meta.x;
            if (instIndex < p.instanceCount) {
                ShellFurInstanceGPU inst = p.instances.load(instIndex);
                float clusterMaxLen = 1.0;
                float clusterMaxCov = 1.0;
                if (cluster.meta.y != 0u) {
                    clusterMaxLen = float(cluster.meta.y & 0xFFFFu) / 65535.0;
                    clusterMaxCov = float(cluster.meta.y >> 16u) / 65535.0;
                }
                if (inst.modeFlags.w != 0u && inst.modeFlags.x != 0u && inst.shellParams0.x > 1e-5 &&
                    clusterMaxCov > 0.04 && clusterMaxLen > 0.02) {
                    VirtualShadowMapProjection proj = resolveUniform(p.vsmProjections)[level];
                    uint pagesPerAxis = proj.page.y;
                    float effectiveFurLen = inst.shellParams0.x * max(clusterMaxLen, 0.12);
                    // Skip coarse directional clipmaps where fur length is smaller than half a shadow texel.
                    float texelWorld = (p.isLocalLight == 0u && pagesPerAxis > 0u)
                        ? ((2.0 * max(proj.metric.x, 1e-4)) / float(pagesPerAxis * p.pageSize))
                        : 0.0;
                    if (pagesPerAxis > 0u && effectiveFurLen >= texelWorld * 0.45) {
                        float3 worldCenter = sfTransformPoint(
                            inst.worldRow0, inst.worldRow1, inst.worldRow2, cluster.localBoundingSphere.xyz);
                        float worldScale = sfMaxScale3(inst.worldRow0, inst.worldRow1, inst.worldRow2);
                        float baseWorldRadius = cluster.localBoundingSphere.w * worldScale;
                        float proxyBias = asfloat(inst.ranges.w);
                        float worldRadius = sfShellLayerBoundingRadius(
                            baseWorldRadius, effectiveFurLen, 1.0, inst.shellParams2.y, inst.shadingParams1.w, proxyBias);

                        float2 minNdc = float2(1e9, 1e9);
                        float2 maxNdc = float2(-1e9, -1e9);
                        bool anyInFront = false;
                        bool anyBehindNear = false;
                        [unroll] for (uint c = 0u; c < 8u; ++c) {
                            float3 offset = float3(
                                (c & 1u) != 0u ? worldRadius : -worldRadius,
                                (c & 2u) != 0u ? worldRadius : -worldRadius,
                                (c & 4u) != 0u ? worldRadius : -worldRadius);
                            float4 clip = virtualShadowMapProjectClip(worldCenter + offset, proj);
                            if (p.isLocalLight != 0u) {
                                if (clip.w <= proj.originNear.w) {
                                    anyBehindNear = true;
                                    continue;
                                }
                                anyInFront = true;
                                float2 ndc = clip.xy / clip.w;
                                minNdc = min(minNdc, ndc);
                                maxNdc = max(maxNdc, ndc);
                            } else {
                                anyInFront = true;
                                minNdc = min(minNdc, clip.xy);
                                maxNdc = max(maxNdc, clip.xy);
                            }
                        }
                        if (anyInFront) {
                            if (anyBehindNear) {
                                minNdc = float2(-1.0, -1.0);
                                maxNdc = float2(1.0, 1.0);
                            }
                            if (!(maxNdc.x < -1.0 || minNdc.x > 1.0 || maxNdc.y < -1.0 || minNdc.y > 1.0)) {
                                float2 minPageF = floor((saturate(minNdc * 0.5 + 0.5)) * float(pagesPerAxis));
                                float2 maxPageF = floor((saturate(maxNdc * 0.5 + 0.5)) * float(pagesPerAxis));
                                uint2 minPage = min(uint2(minPageF), uint2(pagesPerAxis - 1u));
                                uint2 maxPage = min(uint2(maxPageF), uint2(pagesPerAxis - 1u));

                                uint baseShells = clamp(p.shadowShellCount, 1u, 6u);
                                uint levelShells = (level == 0u) ? baseShells : ((level == 1u) ? min(baseShells, 3u) : min(baseShells, 2u));

                                gsVsmPageBase = proj.page.x;
                                gsVsmPagesPerAxis = pagesPerAxis;
                                gsVsmMinPage = minPage;
                                gsVsmSpan = (maxPage - minPage) + uint2(1u, 1u);
                                gsVsmShadowShells = levelShells;
                                gsShellFurVsmPayload.clusterIndex = clusterIndex;
                                gsShellFurVsmPayload.level = level;
                                gsShellFurVsmPayload.shadowShellCount = levelShells;
                                gsVsmScanActive = 1u;
                            }
                        }
                    }
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (gsVsmScanActive != 0u) {
        uint spanX = gsVsmSpan.x;
        uint totalRectPages = spanX * gsVsmSpan.y;
        uint pageBase = gsVsmPageBase;
        uint pagesPerAxis = gsVsmPagesPerAxis;
        uint2 minPage = gsVsmMinPage;
        for (uint idx = lane; idx < totalRectPages; idx += 32u) {
            uint px = minPage.x + (idx % spanX);
            uint py = minPage.y + (idx / spanX);
            uint4 entry = resolveUniform(p.vsmPages)[pageBase + py * pagesPerAxis + px];
            // Only rasterize into valid AND dirty pages cleared/re-rendered this frame (bit 0 = valid, bit 1 = dirty).
            // Warm cached pages keep their exact base+fur depth with zero redundant GPU work or depth-latch drift.
            if (entry.x != 0xFFFFFFFFu && (entry.w & 3u) == 3u) {
                uint slot = 0u;
                InterlockedAdd(gsVsmPageCount, 1u, slot);
                if (slot < kShellFurVsmMaxPagesPerCluster) {
                    gsShellFurVsmPayload.packedVirtPages[slot] = px | (py << 16u);
                    gsShellFurVsmPayload.physicalPages[slot] = entry.x;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint pageCount = min(gsVsmPageCount, kShellFurVsmMaxPagesPerCluster);
    if (lane == 0u) {
        gsShellFurVsmPayload.pageCount = pageCount;
    }
    GroupMemoryBarrierWithGroupSync();

    DispatchMesh(pageCount * gsVsmShadowShells, 1u, 1u, gsShellFurVsmPayload);
}

// Mesh Shader: Projects one fur shell cluster into a single resident VSM physical page slot & array layer.
[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void shellFurVsmShadowMeshMain(
    uint3 gid : SV_GroupID,
    uint lane : SV_GroupIndex,
    in payload ShellFurVSMTaskPayload payload,
    out vertices ShellFurVSMShadowVertex outVertices[64],
    out indices uint3 outTriangles[64],
    out primitives ShellFurVSMShadowPrimitive outPrimitives[64])
{
    ShellFurVSMShadowParams p = getParameters<ShellFurVSMShadowParams>();
    uint shadowShells = max(payload.shadowShellCount, 1u);
    uint pageSlot = gid.x / shadowShells;
    uint shellIdx = gid.x % shadowShells;
    if (pageSlot >= payload.pageCount) {
        SetMeshOutputCounts(0u, 0u);
        return;
    }

    ShellFurCluster cluster = p.clusters.load(payload.clusterIndex);
    uint vertCount = min(cluster.ranges.y, kShellFurClusterMaxVertices);
    uint triCount = min(cluster.ranges.w, kShellFurClusterMaxTriangles);
    SetMeshOutputCounts(vertCount, triCount);

    uint packedVirt = payload.packedVirtPages[pageSlot];
    uint vx = packedVirt & 0xFFFFu;
    uint vy = packedVirt >> 16u;
    uint physPage = payload.physicalPages[pageSlot];
    VirtualShadowMapProjection proj = resolveUniform(p.vsmProjections)[payload.level];
    float h = (shadowShells > 1u)
        ? lerp(0.28, 0.94, float(shellIdx) / float(shadowShells - 1u))
        : 0.62;

    if (lane < vertCount) {
        uint instIndex = cluster.meta.x;
        ShellFurInstanceGPU inst = p.instances.load(instIndex);
        uint vIdx = p.meshletVertices.load(cluster.ranges.x + lane);
        ShellFurVertex src = p.vertices.load(vIdx);

        float3 baseWorldPos = sfTransformPoint(
            inst.worldRow0, inst.worldRow1, inst.worldRow2, src.positionLength.xyz);
        float3 smoothNormalW = sfSafeNormalize(
            sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, src.smoothNormalV.xyz),
            float3(0.0, 1.0, 0.0));
        float3 tangentW = sfSafeNormalize(
            sfTransformVector(inst.worldRow0, inst.worldRow1, inst.worldRow2, src.tangent.xyz),
            float3(1.0, 0.0, 0.0));
        tangentW = sfSafeNormalize(tangentW - smoothNormalW * dot(tangentW, smoothNormalW), float3(1.0, 0.0, 0.0));
        float3 bitangentW = cross(smoothNormalW, tangentW) * (src.tangent.w >= 0.0 ? 1.0 : -1.0);

        float2 vUv = float2(src.shadingNormalU.w, src.smoothNormalV.w);
        float4 ldVert = sfVsmSampleLengthDensityMap(p, inst, vUv);
        float vertLenWeight = src.positionLength.w * max(ldVert.r * ldVert.a, 0.12);
        float3 combDirW;
        float combScale;
        float gravScale;
        sfVsmSampleCombFlow(p, inst, vUv, smoothNormalW, tangentW, bitangentW, combDirW, combScale, gravScale);

        float3 worldPos;
        float3 hairTangentW;
        sfEvaluateShellDisplacement(
            inst, baseWorldPos, smoothNormalW, vertLenWeight, combDirW, combScale, gravScale, h, false, worldPos, hairTangentW);

        // Project out the toward-light extrusion component so front-facing fur shells never cause self-shadow acne
        // on the character's own sunlit skin/undercoat (which already uses analytical Beer-Lambert self-shadowing),
        // while preserving 100% of the lateral silhouette expansion perpendicular to the light for fuzzy cast shadows.
        float3 toLightW = (p.isLocalLight != 0u)
            ? sfSafeNormalize(proj.originNear.xyz - baseWorldPos, float3(0.0, 1.0, 0.0))
            : sfSafeNormalize(proj.rowZ.xyz, float3(0.0, 1.0, 0.0));
        float3 furDisp = worldPos - baseWorldPos;
        float towardLight = dot(furDisp, toLightW);
        if (towardLight > 0.0) {
            worldPos -= toLightW * (towardLight * 0.96);
        }

        float4 clip = virtualShadowMapProjectClip(worldPos, proj);
        float wSafe = (p.isLocalLight != 0u) ? max(clip.w, 1e-4) : 1.0;
        float2 ndc = clip.xy / wSafe;
        float2 pagePos = (ndc * 0.5 + 0.5) * float(proj.page.y) - float2(vx, vy);
        float2 atlasNdc = sfVsmAtlasPosition(pagePos, physPage, p.physicalPagesX, p.physicalPagesY);

        ShellFurVSMShadowVertex mv;
        mv.position = float4(atlasNdc * wSafe, clip.z, wSafe);
        mv.uv = vUv;
        mv.pagePos = pagePos;
        mv.shellHeight = h;
        mv.instanceIndex = instIndex;
        outVertices[lane] = mv;
    }

    if (lane < triCount) {
        uint packed = p.meshletTriangles.load(cluster.ranges.z + lane);
        outTriangles[lane] = uint3(packed & 0xFFu, (packed >> 8u) & 0xFFu, (packed >> 16u) & 0xFFu);
        outPrimitives[lane].layer = sfVsmAtlasLayer(physPage, p.physicalPagesX, p.physicalPagesY);
    }
}

// Depth-only Fragment Shader: Exact physical-page clipping + spatially deterministic fuzzy fur silhouette alpha test.
// Produces soft, temporally stable furry silhouette shadows under VSM PCF/SMRT filtering without cross-page bleeding.
[shader("fragment")]
void shellFurVsmShadowFragMain(ShellFurVSMShadowVertex input)
{
    if (any(input.pagePos < 0.0) || any(input.pagePos >= 1.0)) {
        discard;
    }

    ShellFurVSMShadowParams p = getParameters<ShellFurVSMShadowParams>();
    ShellFurInstanceGPU inst = p.instances.load(input.instanceIndex);

    float4 ldMask = sfVsmSampleLengthDensityMap(p, inst, input.uv);
    float lenScale = saturate(ldMask.r);
    float coverageMask = saturate(ldMask.a);
    float h = input.shellHeight;
    if (coverageMask <= 0.04 || lenScale <= 0.02 || h > lenScale + 0.02) {
        discard;
    }

    // Dual-frequency fuzzy shadow transmittance: dense inner fur casts solid soft core, outer guard tips cast wispy penumbra.
    float relH = saturate(h / max(lenScale, 0.05));
    float guardStr = saturate(inst.guardFilterParams.x);
    float baseShadowCov = lerp(0.92, 0.24 + 0.16 * guardStr, pow(relH, 1.15)) * coverageMask;

    // Modulate by macro clump + coarse strand texture so silhouette edge breaks up into realistic fur tufts.
    float tuftFreq = max(inst.shellParams1.y * 2.2, 24.0);
    float2 tuftGrid = input.uv * tuftFreq;
    int2 tb = int2(floor(tuftGrid));
    float2 tf = frac(tuftGrid);
    float2 tCenter = sfHash22(tb) * 0.56 + 0.22;
    float tuftDist = length(tf - tCenter);
    float tuftMod = lerp(1.15, 0.55, smoothstep(0.18, 0.58, tuftDist));
    float shadowCov = saturate(baseShadowCov * tuftMod * max(p.shadowDensityScale, 0.1));

    // Spatially deterministic interleaved gradient noise in VSM virtual page texel space (zero temporal boil under VSM cache!).
    float2 texelCoord = floor(input.pagePos * float(p.pageSize)) + float2(h * 19.0, h * 37.0);
    float dither = frac(52.9829189 * frac(dot(texelCoord, float2(0.06711056, 0.00583715))));
    if (shadowCov <= 0.02 || shadowCov < dither) {
        discard;
    }
}
