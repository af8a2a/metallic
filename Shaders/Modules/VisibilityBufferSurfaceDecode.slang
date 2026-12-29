#language slang 2026
module VisibilityBufferSurfaceDecode;

import Core;
import ScenePathTypes;
import ScenePathMath;
import GPUDriven;
import VisibilityBufferViewCommon;
using Metallic;
using Metallic.ScenePath;
using Metallic.GPUDriven;
using Metallic.VisibilityView;

#ifndef METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION
#define METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION 0
#endif
#ifndef METALLIC_DEFERRED_FAST_PATH
#define METALLIC_DEFERRED_FAST_PATH 0
#endif
#ifndef METALLIC_DEFERRED_VOXEL_ONLY
#define METALLIC_DEFERRED_VOXEL_ONLY 0
#endif
#ifndef METALLIC_DEFERRED_TRIANGLE_ONLY
#define METALLIC_DEFERRED_TRIANGLE_ONLY 0
#endif

namespace Metallic.VisibilitySurface
{

#define gVisDecodeVisibility resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<uint>>>(kSceneVisibilityOffset))
#define gVisDecodeVisibilityDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneVisibilityDepthOffset))
#define gVisDecodeRasterInstances resolveBuffer<StructuredBuffer<GPUDrivenPreviewInstance>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneRasterInstancesOffset))
#define gVisDecodeRasterMaterials resolveBuffer<StructuredBuffer<GPUDrivenPreviewMaterial>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneRasterMaterialsOffset))
#define gVisDecodeStreamRecords resolveBuffer<StructuredBuffer<CompactStreamVisibleRecord>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneStreamRecordsOffset))
#define gVisDecodeStreamGroups resolveBuffer<StructuredBuffer<StreamActiveGroup>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneStreamGroupsOffset))
#define gVisDecodeStreamPages resolveBuffer<StructuredBuffer<uint>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneStreamPagesOffset))
#define gVisDecodeStreamPageTable resolveBuffer<StructuredBuffer<uint2>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneStreamPageTableOffset))
#define gVisDecodeRasterFrameInfo resolveBuffer<ByteAddressBuffer>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneRasterFrameInfoOffset))
#define gVisDecodeRasterDomain resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float4>>>(kSceneRasterDomainOffset))

float3 domainNormal(float packed)
{
    uint bits = uint(packed);
    float2 xy = float2(bits & 4095u, (bits >> 12u) & 4095u) / 4095.0 * 2.0 - 1.0;
    float3 n = float3(xy, 1.0 - abs(xy.x) - abs(xy.y));
    if (n.z < 0.0) { n.xy = (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0); }
    return normalize(n);
}

float3 rasterWorldPosition(GPUDrivenPreviewInstance instance, float3 position)
{
    return instance.world0.xyz * position.x + instance.world1.xyz * position.y +
        instance.world2.xyz * position.z + instance.world3.xyz;
}

float3 rasterWorldNormal(GPUDrivenPreviewInstance instance, float3 normal)
{
    float3 c0 = cross(instance.world1.xyz, instance.world2.xyz);
    float3 c1 = cross(instance.world2.xyz, instance.world0.xyz);
    float3 c2 = cross(instance.world0.xyz, instance.world1.xyz);
    float determinant = dot(instance.world0.xyz, c0);
    // Preserve authored orientation under mirrored transforms, as the ray path does.
    return Metallic::safeNormalize((c0 * normal.x + c1 * normal.y + c2 * normal.z) *
        (determinant < 0.0 ? -1.0 : 1.0), normal);
}

float3 rasterWorldVector(GPUDrivenPreviewInstance instance, float3 v)
{
    return instance.world0.xyz * v.x + instance.world1.xyz * v.y + instance.world2.xyz * v.z;
}

float rasterHandedness(GPUDrivenPreviewInstance instance)
{
    return dot(instance.world0.xyz, cross(instance.world1.xyz, instance.world2.xyz)) < 0.0 ? -1.0 : 1.0;
}

#if METALLIC_REALTIME_DEFERRED && !METALLIC_DEFERRED_TRIANGLE_ONLY
bool reconstructStreamVoxelSurface(uint2 pixel, uint recordIndex, uint triangleIndex, Ray ray, ScenePathTracePush push,
    out HitInfo hit, out float3 previousPosition, out bool isAlphaBlend, out float outDeviceDepth)
{
    hit = (HitInfo)0;
    previousPosition = 0.0f;
    isAlphaBlend = false;
    outDeviceDepth = -1.0f;

    let vbHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneStreamVoxelVisibleBricksOffset);
    let clustersHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneStreamVoxelClustersOffset);
    let bricksHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneStreamVoxelBricksOffset);
    let attrsHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneStreamVoxelAttributesOffset);
#if !METALLIC_DEFERRED_FAST_PATH
    if (vbHandle.index == 0xffffffffu || clustersHandle.index == 0xffffffffu ||
        bricksHandle.index == 0xffffffffu || attrsHandle.index == 0xffffffffu) {
        return false;
    }
#endif

    uint vbIdx = streamVoxelVisibleBrickIndex(recordIndex);
    uint voxelLocalIndex = triangleIndex & 63u;
    let visibleBricks = resolveBuffer<StructuredBuffer<StreamVoxelVisibleBrick>>(vbHandle);
#if !METALLIC_DEFERRED_FAST_PATH
    uint vbCount, vbStride;
    visibleBricks.GetDimensions(vbCount, vbStride);
    if (vbIdx >= vbCount) { return false; }
#endif
    StreamVoxelVisibleBrick vb = visibleBricks[vbIdx];

    let clusters = resolveBuffer<StructuredBuffer<StreamVoxelCluster>>(clustersHandle);
#if !METALLIC_DEFERRED_FAST_PATH
    uint clusterCount, clusterStride;
    clusters.GetDimensions(clusterCount, clusterStride);
    if (vb.clusterIndex >= clusterCount) { return false; }
#endif
    StreamVoxelCluster cluster = clusters[vb.clusterIndex];

    let bricks = resolveBuffer<StructuredBuffer<StreamVoxelBrick>>(bricksHandle);
#if !METALLIC_DEFERRED_FAST_PATH
    uint brickCount, brickStride;
    bricks.GetDimensions(brickCount, brickStride);
    if (vb.brickIndex >= brickCount) { return false; }
#endif
    DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(bricks[vb.brickIndex]);

    bool isDynamicProxy = (vb.voxelInstanceIndex & kStreamVoxelDynamicInstBit) != 0u;
    uint rawInstIdx = vb.voxelInstanceIndex & ~kStreamVoxelDynamicInstBit;
    let instHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(
        isDynamicProxy ? kSceneStreamVoxelDynamicInstancesOffset : kSceneStreamVoxelInstancesOffset);
#if !METALLIC_DEFERRED_FAST_PATH
    if (instHandle.index == 0xffffffffu) { return false; }
#endif
    let instances = resolveBuffer<StructuredBuffer<StreamVoxelInstance>>(instHandle);
#if !METALLIC_DEFERRED_FAST_PATH
    uint instCount, instStride;
    instances.GetDimensions(instCount, instStride);
    if (rawInstIdx >= instCount) { return false; }
#endif
    StreamVoxelInstance inst = instances[rawInstIdx];

    float3 cw0 = float3(inst.currWorld0[0], inst.currWorld0[1], inst.currWorld0[2]);
    float3 cw1 = float3(inst.currWorld1[0], inst.currWorld1[1], inst.currWorld1[2]);
    float3 cw2 = float3(inst.currWorld2[0], inst.currWorld2[1], inst.currWorld2[2]);
    float3 cw3 = float3(inst.currWorld3[0], inst.currWorld3[1], inst.currWorld3[2]);

    outDeviceDepth = gVisDecodeVisibilityDepth.Load(int3(pixel, 0));
    ViewConstants view = sceneView();
    hit.t = max(rasterRayDistanceFromDepth(outDeviceDepth, ray, view), 0.0);
    hit.position = ray.origin + ray.direction * hit.t;
    previousPosition = hit.position;

    uint vx = voxelLocalIndex & 3u;
    uint vy = (voxelLocalIndex >> 2u) & 3u;
    uint vz = (voxelLocalIndex >> 4u) & 3u;
    const bool needPreviousPosition = ((push.deferredSettings & kScenePathTraceExportUpscalerGuides) != 0u) ||
        (METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION != 0);
    if (needPreviousPosition) {
        float3 pw0 = float3(inst.prevWorld0[0], inst.prevWorld0[1], inst.prevWorld0[2]);
        float3 pw1 = float3(inst.prevWorld1[0], inst.prevWorld1[1], inst.prevWorld1[2]);
        float3 pw2 = float3(inst.prevWorld2[0], inst.prevWorld2[1], inst.prevWorld2[2]);
        float3 pw3 = float3(inst.prevWorld3[0], inst.prevWorld3[1], inst.prevWorld3[2]);
        if (any(pw0 != cw0) || any(pw1 != cw1) || any(pw2 != cw2) || any(pw3 != cw3)) {
            float3 localPos = (float3(brick.startPos) + float3(float(vx) + 0.5, float(vy) + 0.5, float(vz) + 0.5)) * cluster.voxelSize;
            float3 currWorldCenter = cw0 * localPos.x + cw1 * localPos.y + cw2 * localPos.z + cw3;
            float3 prevWorldCenter = pw0 * localPos.x + pw1 * localPos.y + pw2 * localPos.z + pw3;
            previousPosition = hit.position + (prevWorldCenter - currWorldCenter);
        }
    }

    float3 localNormal = float3(0.0, 1.0, 0.0);
    float2 voxelUV = float2(0.5, 0.5);
    uint attrMat = kStreamVoxelInvalidIndex;
    uint attrMeta = 0xffffu;
    let attributes = resolveBuffer<StructuredBuffer<StreamVoxelAttribute>>(attrsHandle);
    uint attrIdx = cluster.attrBaseOffset + brick.vertOffset + streamVoxelPrefixSum64(brick.reverseBrickBits, voxelLocalIndex);
#if !METALLIC_DEFERRED_FAST_PATH
    uint attrCount, attrStride;
    attributes.GetDimensions(attrCount, attrStride);
    if (attrIdx < attrCount)
#endif
    {
        StreamVoxelAttribute attr = attributes[attrIdx];
        localNormal = streamVoxelUnpackNormal(attr.packedNormal);
        voxelUV = streamVoxelUnpackUV(attr.packedUV);
        attrMat = attr.materialIndex;
        attrMeta = attr.packedMeta;
    }

    // Coherence-scaled leaf-scale normal distribution:
    // 1) World-anchored per-voxel deterministic tilt preserves crisp foliage structure
    //    across the triangle->voxel boundary without swimming under camera motion.
    // 2) When TAA/DLSS-SR jitter is active (view.frame.z != 0u), a bounded UE6-style
    //    SGGX visible-normal (SGGX_Dvis) R2 temporal phase sample integrates the sub-voxel
    //    microflake cone smoothly over 8-16 frames while guaranteeing dot(N, V) >= 0.
    uint coherenceU8 = (attrMeta >> 24u) & 0xffu;
    float spreadNorm = (coherenceU8 > 0u && coherenceU8 < 215u)
        ? saturate((215.0 - float(coherenceU8)) * (1.0 / 165.0))
        : 0.0;
    uint voxelHash = 0u;
    if (spreadNorm > 0.0) {
        int3 gCoord = brick.startPos + int3(int(vx), int(vy), int(vz));
        uint h = uint(gCoord.x * 73856093) ^ uint(gCoord.y * 19349663) ^ uint(gCoord.z * 83492791);
        h = (h ^ (h >> 13u)) * 1274126177u;
        voxelHash = h;
        float3 jitterN = float3(
            float(h & 255u) * (1.0 / 127.5) - 1.0,
            float((h >> 8u) & 255u) * (1.0 / 127.5) - 1.0,
            float((h >> 16u) & 255u) * (1.0 / 127.5) - 1.0);
        float spatialSpread = (view.frame.z != 0u ? 0.16 : 0.22) * spreadNorm;
        localNormal = Metallic::safeNormalize(localNormal + jitterN * spatialSpread, localNormal);
    }

    float3 c0 = cross(cw1, cw2);
    float3 c1 = cross(cw2, cw0);
    float3 c2 = cross(cw0, cw1);
    float det = dot(cw0, c0);
    float3 worldNormal = Metallic::safeNormalize(
        (c0 * localNormal.x + c1 * localNormal.y + c2 * localNormal.z) * (det < 0.0 ? -1.0 : 1.0),
        float3(0.0, 1.0, 0.0));

    if (spreadNorm > 0.0 && view.frame.z != 0u) {
        // Bounded UE6 SGGX_DvisSample in tangent space around worldNormal.
        // Low-discrepancy R2 temporal sequence seeded per pixel + voxel converges cleanly
        // under lightweight TAA without static grain or visible shimmer.
        float alphaXY = 0.28 * spreadNorm;
        float3 V = -ray.direction;
        float3 N = worldNormal;
        float sN = N.z >= 0.0 ? 1.0 : -1.0;
        float aN = -1.0 / (sN + N.z);
        float bN = N.x * N.y * aN;
        float3 T = float3(1.0 + sN * N.x * N.x * aN, sN * bN, -sN * N.x);
        float3 B = float3(bN, sN + N.y * N.y * aN, -N.y);

        float3 tangentV = float3(dot(V, T), dot(V, B), max(dot(V, N), 0.05));
        float3 a = float3(alphaXY, alphaXY, 1.0);
        float3 sphereV = Metallic::safeNormalize(tangentV * a, float3(0.0, 0.0, 1.0));

        // Duff ONB around sphereV for cosine-weighted visible hemisphere sampling.
        float sV = sphereV.z >= 0.0 ? 1.0 : -1.0;
        float aV = -1.0 / (sV + sphereV.z);
        float bV = sphereV.x * sphereV.y * aV;
        float3 vB1 = float3(1.0 + sV * sphereV.x * sphereV.x * aV, sV * bV, -sV * sphereV.x);
        float3 vB2 = float3(bV, sV + sphereV.y * sphereV.y * aV, -sphereV.y);

        uint pHash = (pixel.x * 1973u + pixel.y * 9277u) ^ (voxelHash >> 8u);
        pHash = (pHash ^ (pHash >> 16u)) * 0x45d9f3bu;
        float2 baseE = float2(float(pHash & 0xffffu), float(pHash >> 16u)) * (1.0 / 65536.0);
        float2 E = frac(baseE + float(view.frame.x & 63u) * float2(0.7548776662, 0.5698402910));

        float phi = 6.28318530718 * E.y;
        float rad = sqrt(saturate(E.x));
        float z = sqrt(saturate(1.0 - E.x));
        float3 sphereM = vB1 * (rad * cos(phi)) + vB2 * (rad * sin(phi)) + sphereV * z;
        float3 tangentM = Metallic::safeNormalize(sphereM * a, float3(0.0, 0.0, 1.0));
        worldNormal = Metallic::safeNormalize(T * tangentM.x + B * tangentM.y + N * tangentM.z, worldNormal);
    }
    hit.geometryNormal = worldNormal;
    hit.normal = worldNormal;
    hit.frontFace = dot(worldNormal, -ray.direction) >= 0.0;
    hit.texcoord = voxelUV;
    // Match triangle ray-cone texture MIP footprint using the baked per-cluster local
    // UV-to-world density (0.5 * log2(uvArea / localTriArea)) minus log2(instScale).
    // Legacy/synthetic clusters without baked UV density fall back to voxelSize heuristic.
    float instScale = max(length(cw0), max(length(cw1), length(cw2)));
    float worldVoxelSize = max(cluster.voxelSize * instScale, 1e-4);
    if ((cluster.flags & kStreamVoxelClusterFlagHasUvDensity) != 0u) {
        hit.rayConeLodConstant = cluster.uvDensityLodConstant - log2(max(instScale, 1e-4));
    } else {
        hit.rayConeLodConstant = clamp(0.5 + 0.5 * log2(max(worldVoxelSize, 0.05)), -1.0, 1.5);
    }

    // Encode voxel marker + sub-voxel normal spread in hit.tangent.w in [0.0, 0.49]
    // (triangle hits always use +/-1.0) so OpenPBRSurface bypasses tangent-space normal
    // maps on voxels and widens macro GGX roughness consistently with normal-mapped leaves.
    float3 refAxis = abs(worldNormal.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
    float3 tangent = Metallic::safeNormalize(cross(refAxis, worldNormal), float3(1.0, 0.0, 0.0));
    float voxelCoherence = coherenceU8 > 0u ? (float(coherenceU8) * (1.0 / 255.0)) : 1.0;
    float voxelTangentTag = 0.49 * saturate(1.0 - voxelCoherence);
    hit.tangent = float4(tangent, voxelTangentTag);
    hit.bitangent = cross(worldNormal, tangent) * push.bitangentFlip;

    uint matIdx = inst.materialOverrideIndex != kStreamVoxelInvalidIndex
        ? inst.materialOverrideIndex
        : (attrMat != kStreamVoxelInvalidIndex ? attrMat : vb.materialIndex);
    hit.materialIndex = matIdx != kStreamVoxelInvalidIndex ? matIdx : 0u;
    hit.instanceIndex = 0u;
    hit.primitiveIndex = vb.clusterIndex;
    hit.triangleIndex = voxelLocalIndex;
    return true;
}
#endif

public bool reconstructStreamSurface(uint2 pixel, uint recordIndex, uint triangleIndex, Ray ray, ScenePathTracePush push,
    out HitInfo hit, out float3 previousPosition, out bool isAlphaBlend, out float outDeviceDepth,
    bool allowDomain = true, bool clampBarycentrics = false)
{
    hit = (HitInfo)0;
    previousPosition = 0.0f;
    isAlphaBlend = false;
    outDeviceDepth = -1.0f;
#if METALLIC_REALTIME_DEFERRED && METALLIC_DEFERRED_VOXEL_ONLY
    return reconstructStreamVoxelSurface(pixel, recordIndex, triangleIndex, ray, push, hit, previousPosition, isAlphaBlend, outDeviceDepth);
#else
#if METALLIC_REALTIME_DEFERRED && !METALLIC_DEFERRED_TRIANGLE_ONLY
    if (isStreamVoxelRecord(recordIndex)) {
        return reconstructStreamVoxelSurface(pixel, recordIndex, triangleIndex, ray, push, hit, previousPosition, isAlphaBlend, outDeviceDepth);
    }
#endif
    VisibleClusterRecord record;
    StreamActiveGroup activeGroup;
    float3 a, b, c;
    StreamTriangleDecodeContext decodeContext;
    let streamPages = gVisDecodeStreamPages;
#if METALLIC_DEFERRED_FAST_PATH
    if (!decodeStreamTriangle(recordIndex, triangleIndex, gVisDecodeStreamRecords, gVisDecodeStreamGroups,
        streamPages, gVisDecodeStreamPageTable, 0u, record, activeGroup, a, b, c, decodeContext, true)) { return false; }
#else
    if (!decodeStreamTriangle(recordIndex, triangleIndex, gVisDecodeStreamRecords, gVisDecodeStreamGroups,
        streamPages, gVisDecodeStreamPageTable, streamPageWordCount(resolveBuffer<ByteAddressBuffer>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneStreamPageCountOffset))), record, activeGroup, a, b, c, decodeContext, false)) { return false; }
#endif
    bool isAssemblyPart = (activeGroup.flags & kStreamAssemblyGroupFlagPart) != 0u;
    const bool needPreviousPosition = ((push.deferredSettings & kScenePathTraceExportUpscalerGuides) != 0u) ||
        (METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION != 0);
    GPUDrivenPreviewInstance instance = (GPUDrivenPreviewInstance)0;
    if (isAssemblyPart) {
        instance.identity = gVisDecodeRasterInstances[record.instanceIndex].identity;
        instance.world0 = activeGroup.world0;
        instance.world1 = activeGroup.world1;
        instance.world2 = activeGroup.world2;
        instance.world3 = activeGroup.world3;
        instance.previousWorld0 = activeGroup.world0;
        instance.previousWorld1 = activeGroup.world1;
        instance.previousWorld2 = activeGroup.world2;
        instance.previousWorld3 = activeGroup.world3;
#if METALLIC_REALTIME_DEFERRED
        if (needPreviousPosition && activeGroup.padding1 != kStreamAssemblyInvalidIndex) {
            let asmTransformsHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneStreamAssemblyTransformsOffset);
            if (asmTransformsHandle.index != 0xffffffffu) {
                let asmTransforms = resolveBuffer<StructuredBuffer<StreamAssemblyRuntimeTransform>>(asmTransformsHandle);
                uint tCount, tStride;
                asmTransforms.GetDimensions(tCount, tStride);
                if (activeGroup.padding1 < tCount) {
                    StreamAssemblyRuntimeTransform rt = asmTransforms[activeGroup.padding1];
                    instance.previousWorld0 = float4(rt.prevWorld0[0], rt.prevWorld0[1], rt.prevWorld0[2], rt.prevWorld0[3]);
                    instance.previousWorld1 = float4(rt.prevWorld1[0], rt.prevWorld1[1], rt.prevWorld1[2], rt.prevWorld1[3]);
                    instance.previousWorld2 = float4(rt.prevWorld2[0], rt.prevWorld2[1], rt.prevWorld2[2], rt.prevWorld2[3]);
                    instance.previousWorld3 = float4(rt.prevWorld3[0], rt.prevWorld3[1], rt.prevWorld3[2], rt.prevWorld3[3]);
                }
            }
        }
#endif
    } else {
        instance = gVisDecodeRasterInstances[record.instanceIndex];
    }
    isAlphaBlend = (instance.identity.w & kInstanceAlphaBlend) != 0u;
#if METALLIC_REALTIME_DEFERRED && !METALLIC_DEFERRED_FAST_PATH
    float3 restA = a;
    float3 restB = b;
    float3 restC = c;
    uint skinPageIndex = 0u;
    bool isPipeNativeSkinned = false;
    StreamSkinningHandles skinHandles;
    skinHandles.instancesBuffer = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneStreamSkinInstancesOffset).index;
    skinHandles.bonesBuffer = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneStreamSkinBonesOffset).index;
    skinHandles.weightsBuffer = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneStreamSkinWeightsOffset).index;
    skinHandles.pageTableBuffer = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneStreamSkinPageTableOffset).index;
    StreamSkinningInstanceHeader skinHeader = isAssemblyPart
        ? (StreamSkinningInstanceHeader)0
        : loadStreamSkinInstance(skinHandles.instancesBuffer, record.instanceIndex);
    isPipeNativeSkinned = (skinHeader.flags & kStreamSkinFlagEnabled) != 0u;
    if (isPipeNativeSkinned) {
        skinPageIndex = activeGroup.pageIndex;
        a = deformStreamLocalPosition(skinHandles, skinHeader, skinPageIndex, decodeContext.vertices.x, false, restA);
        b = deformStreamLocalPosition(skinHandles, skinHeader, skinPageIndex, decodeContext.vertices.y, false, restB);
        c = deformStreamLocalPosition(skinHandles, skinHeader, skinPageIndex, decodeContext.vertices.z, false, restC);
    }
#endif
    float3 ab = b - a;
    float3 ac = c - a;
    float3 localNormal = safeTriangleNormal(ab, ac, float3(0, 1, 0));
    float3 p = rasterWorldPosition(instance, a);
    float3 cofactor0 = cross(instance.world1.xyz, instance.world2.xyz);
    float3 cofactor1 = cross(instance.world2.xyz, instance.world0.xyz);
    float3 cofactor2 = cross(instance.world0.xyz, instance.world1.xyz);
    float worldDetSign = dot(instance.world0.xyz, cofactor0) < 0.0 ? -1.0 : 1.0;
    hit.geometryNormal = Metallic::safeNormalize(
        (cofactor0 * localNormal.x + cofactor1 * localNormal.y + cofactor2 * localNormal.z) * worldDetSign, localNormal);

    float3 e0 = rasterWorldVector(instance, ab);
    float3 e1 = rasterWorldVector(instance, ac);
    float3 crossEdges = cross(e0, e1);
    float area = dot(crossEdges, crossEdges);
    if (area < 1e-20) { return false; }

#if METALLIC_DEFERRED_FAST_PATH
    const bool hasDomain = false;
    float3 bary;
    {
        float denominator = dot(ray.direction, hit.geometryNormal);
        if (abs(denominator) < 1e-8) { return false; }
        hit.t = dot(p - ray.origin, hit.geometryNormal) / denominator;
        hit.position = ray.origin + ray.direction * hit.t;
        float2 yz = float2(dot(cross(hit.position - p, e1), crossEdges), dot(cross(e0, hit.position - p), crossEdges)) / area;
        bary = float3(1.0 - yz.x - yz.y, yz);
    }
#else
    bool hasDomain = allowDomain && ((gVisDecodeRasterFrameInfo.Load(96) & 1u) != 0u);
    float3 bary;
    float4 domain = float4(-1, -1, 0, 0);
    if (hasDomain) {
        domain = gVisDecodeRasterDomain.Load(int3(pixel, 0));
        outDeviceDepth = gVisDecodeVisibilityDepth.Load(int3(pixel, 0));
        hit.t = rasterRayDistanceFromDepth(outDeviceDepth, ray, sceneView());
        hit.position = ray.origin + ray.direction * hit.t;
        hit.geometryNormal = domainNormal(domain.w);
        // The displaced triangle supplies the shading frame in place of base-mesh normals.
        hit.normal = hit.geometryNormal;
        bary = float3(1.0 - domain.x - domain.y, domain.xy);
    } else {
        float denominator = dot(ray.direction, hit.geometryNormal);
        if (abs(denominator) < (clampBarycentrics ? 1e-6 : 1e-8)) {
            if (!clampBarycentrics) { return false; }
            bary = float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
            hit.position = rasterWorldPosition(instance, (a + b + c) * (1.0 / 3.0));
            hit.t = max(dot(hit.position - ray.origin, ray.direction), 0.0);
        } else {
            hit.t = dot(p - ray.origin, hit.geometryNormal) / denominator;
            hit.position = ray.origin + ray.direction * hit.t;
            float2 yz = float2(dot(cross(hit.position - p, e1), crossEdges), dot(cross(e0, hit.position - p), crossEdges)) / area;
            bary = float3(1.0 - yz.x - yz.y, yz);
            if (clampBarycentrics && (bary.x < 0.0 || bary.y < 0.0 || bary.z < 0.0 || !all(isfinite(bary)))) {
                bary = all(isfinite(bary)) ? max(bary, float3(0.0)) : float3(1.0 / 3.0);
                float sumBary = bary.x + bary.y + bary.z;
                bary = sumBary > 1e-6 ? (bary / sumBary) : float3(1.0 / 3.0);
                hit.position = rasterWorldPosition(instance, a * bary.x + b * bary.y + c * bary.z);
                hit.t = max(dot(hit.position - ray.origin, ray.direction), 0.0);
            }
        }
    }
#endif

    // Compute accurate previous-frame world position for both rigid-transform motion
    // and GPU-skinned per-vertex deformation, preserving raster depth/jitter when static.
    previousPosition = hit.position;
    if (needPreviousPosition) {
#if METALLIC_REALTIME_DEFERRED && !METALLIC_DEFERRED_FAST_PATH
        float3 localPosition = a * bary.x + b * bary.y + c * bary.z;
        float3 prevLocalPosition = localPosition;
        bool hasLocalMotion = false;
        if (isPipeNativeSkinned) {
            float3 pa = deformStreamLocalPosition(skinHandles, skinHeader, skinPageIndex, decodeContext.vertices.x, true, restA);
            float3 pb = deformStreamLocalPosition(skinHandles, skinHeader, skinPageIndex, decodeContext.vertices.y, true, restB);
            float3 pc = deformStreamLocalPosition(skinHandles, skinHeader, skinPageIndex, decodeContext.vertices.z, true, restC);
            prevLocalPosition = pa * bary.x + pb * bary.y + pc * bary.z;
            hasLocalMotion = true;
        } else {
            let prevTableHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneStreamPrevPageTableOffset);
            let prevPosHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneStreamPrevPositionsOffset);
            if (prevTableHandle.index != 0xffffffffu && prevPosHandle.index != 0xffffffffu) {
                uint pageIndex = activeGroup.pageIndex;
                let prevPageTable = resolveBuffer<StructuredBuffer<uint>>(prevTableHandle);
                uint prevTableCount, prevTableStride;
                prevPageTable.GetDimensions(prevTableCount, prevTableStride);
                if (pageIndex < prevTableCount) {
                    uint prevBase = prevPageTable[pageIndex];
                    if (prevBase != 0xffffffffu) {
                        let prevPositions = resolveBuffer<StructuredBuffer<float4>>(prevPosHandle);
                        float3 pa = prevPositions[prevBase + decodeContext.vertices.x].xyz;
                        float3 pb = prevPositions[prevBase + decodeContext.vertices.y].xyz;
                        float3 pc = prevPositions[prevBase + decodeContext.vertices.z].xyz;
                        prevLocalPosition = pa * bary.x + pb * bary.y + pc * bary.z;
                        hasLocalMotion = true;
                    }
                }
            }
        }
        bool hasWorldMotion = any(instance.previousWorld0.xyz != instance.world0.xyz) ||
            any(instance.previousWorld1.xyz != instance.world1.xyz) ||
            any(instance.previousWorld2.xyz != instance.world2.xyz) ||
            any(instance.previousWorld3.xyz != instance.world3.xyz);
        if (hasLocalMotion || hasWorldMotion) {
            float3 currWorldFromLocal = rasterWorldPosition(instance, localPosition);
            float3 prevWorldFromLocal =
                instance.previousWorld0.xyz * prevLocalPosition.x +
                instance.previousWorld1.xyz * prevLocalPosition.y +
                instance.previousWorld2.xyz * prevLocalPosition.z +
                instance.previousWorld3.xyz;
            previousPosition = hit.position + (prevWorldFromLocal - currWorldFromLocal);
        }
#else
        if (any(instance.previousWorld0.xyz != instance.world0.xyz) ||
            any(instance.previousWorld1.xyz != instance.world1.xyz) ||
            any(instance.previousWorld2.xyz != instance.world2.xyz) ||
            any(instance.previousWorld3.xyz != instance.world3.xyz)) {
            float3 localPosition = a * bary.x + b * bary.y + c * bary.z;
            float3 currWorldFromLocal = rasterWorldPosition(instance, localPosition);
            float3 prevWorldFromLocal =
                instance.previousWorld0.xyz * localPosition.x +
                instance.previousWorld1.xyz * localPosition.y +
                instance.previousWorld2.xyz * localPosition.z +
                instance.previousWorld3.xyz;
            previousPosition = hit.position + (prevWorldFromLocal - currWorldFromLocal);
        }
#endif
    }
    float3 normals[3]; float2 uv[3]; float4 tangents[3];
    uint attributes = decodeStreamAttributes(streamPages, decodeContext, normals, uv, tangents, !hasDomain);
#if METALLIC_REALTIME_DEFERRED && !METALLIC_DEFERRED_FAST_PATH
    if (isPipeNativeSkinned && !hasDomain) {
        float3 ignoredPos;
        float3 defN, defT;
        deformStreamLocalVertex(skinHandles, skinHeader, skinPageIndex, decodeContext.vertices.x, false,
            restA, normals[0], tangents[0].xyz, true, ignoredPos, defN, defT);
        normals[0] = defN; tangents[0].xyz = defT;
        deformStreamLocalVertex(skinHandles, skinHeader, skinPageIndex, decodeContext.vertices.y, false,
            restB, normals[1], tangents[1].xyz, true, ignoredPos, defN, defT);
        normals[1] = defN; tangents[1].xyz = defT;
        deformStreamLocalVertex(skinHandles, skinHeader, skinPageIndex, decodeContext.vertices.z, false,
            restC, normals[2], tangents[2].xyz, true, ignoredPos, defN, defT);
        normals[2] = defN; tangents[2].xyz = defT;

        if ((skinHeader.flags & kStreamSkinFlagRecomputeTangents) != 0u) {
            let offsetsHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneStreamRecomputeClusterOffsetsOffset);
            let recomputedHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneStreamRecomputeNormalsOffset);
            if (offsetsHandle.index != 0xffffffffu && recomputedHandle.index != 0xffffffffu) {
                let clusterOffsets = resolveBuffer<StructuredBuffer<uint>>(offsetsHandle);
                uint offCount, offStride;
                clusterOffsets.GetDimensions(offCount, offStride);
                if (recordIndex < offCount) {
                    uint normalBase = clusterOffsets[recordIndex];
                    if (normalBase != kStreamRecomputeInvalidOffset) {
                        let recomputedNormals = resolveBuffer<StructuredBuffer<uint2>>(recomputedHandle);
                        uint normCount, normStride;
                        recomputedNormals.GetDimensions(normCount, normStride);
                        [unroll]
                        for (uint k = 0u; k < 3u; ++k) {
                            uint slotIdx = normalBase + decodeContext.localVertices[k];
                            if (slotIdx < normCount) {
                                uint2 entry = recomputedNormals[slotIdx];
                                if ((entry.y & kStreamRecomputeNormalStateMask) == kStreamRecomputeNormalStateFinal) {
                                    float3 rn = unpackRecomputedNormal16x2(entry.x);
                                    normals[k] = rn;
                                    tangents[k].xyz = Metallic::safeNormalize(
                                        tangents[k].xyz - rn * dot(rn, tangents[k].xyz),
                                        tangents[k].xyz);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#endif
    if (!hasDomain) {
        float3 interpNormal = Metallic::safeNormalize(normals[0] * bary.x + normals[1] * bary.y + normals[2] * bary.z, localNormal);
        hit.normal = Metallic::safeNormalize(
            (cofactor0 * interpNormal.x + cofactor1 * interpNormal.y + cofactor2 * interpNormal.z) * worldDetSign, interpNormal);
    }
    hit.texcoord = uv[0] * bary.x + uv[1] * bary.y + uv[2] * bary.z;
    float2 du = uv[1] - uv[0], dv = uv[2] - uv[0];
    float det = du.x * dv.y - du.y * dv.x;
    float uvArea = abs(det);
#if METALLIC_DEFERRED_FAST_PATH
    hit.rayConeLodConstant = uvArea > 1e-7 ? 0.5 * log2(uvArea / sqrt(area)) : 0.0;
#else
    hit.rayConeLodConstant = hasDomain ? domain.z : (uvArea > 1e-7 ? 0.5 * log2(uvArea / sqrt(area)) : 0.0);
#endif

    hit.frontFace = dot(hit.geometryNormal, -ray.direction) >= 0.0;
    // Keep the authored geometric normal stable until normal map evaluation.
    float3 tangent = float3(1.0, 0.0, 0.0);
    float tangentSign = 1.0;
    bool hasAuthoredTangent = (attributes & kStreamPayloadAttrTangent) != 0u && !hasDomain;
    bool needFallbackTangent = true;
    if (hasAuthoredTangent) {
        float4 authored = tangents[0] * bary.x + tangents[1] * bary.y + tangents[2] * bary.z;
        float3 worldTangent = rasterWorldVector(instance, authored.xyz);
        float3 projectedTangent = worldTangent - hit.normal * dot(hit.normal, worldTangent);
        float projectedLenSq = dot(projectedTangent, projectedTangent);
        tangentSign = (authored.w < 0.0 ? -1.0 : 1.0) * worldDetSign;
        if (projectedLenSq > 0.00000001) {
            tangent = projectedTangent * rsqrt(projectedLenSq);
            needFallbackTangent = false;
        }
    }
    if (needFallbackTangent) {
        float3 uvTangent, uvBitangent;
        if (uvArea <= 0.0000001) {
            float3 referenceAxis = abs(hit.normal.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
            uvTangent = Metallic::safeNormalize(cross(referenceAxis, hit.normal), float3(1.0, 0.0, 0.0));
            uvBitangent = Metallic::safeNormalize(cross(hit.normal, uvTangent), float3(1.0, 0.0, 0.0));
        } else {
            float invDet = 1.0 / det;
            uvTangent = (e0 * dv.y - e1 * du.y) * invDet;
            uvBitangent = (e1 * du.x - e0 * dv.x) * invDet;
        }
        float3 axis = abs(hit.normal.z) < 0.999 ? float3(0, 0, 1) : float3(0, 1, 0);
        tangent = Metallic::safeNormalize(uvTangent - hit.normal * dot(hit.normal, uvTangent),
            Metallic::safeNormalize(cross(axis, hit.normal), float3(1, 0, 0)));
        if (!hasAuthoredTangent) {
            tangentSign = dot(cross(hit.normal, tangent), uvBitangent) < 0.0 ? -1.0 : 1.0;
        }
    }
    hit.tangent = float4(tangent, tangentSign * push.bitangentFlip);
    hit.bitangent = cross(hit.normal, tangent) * tangentSign * push.bitangentFlip;

    hit.materialIndex = isAssemblyPart
        ? activeGroup.materialIndex
        : gVisDecodeRasterMaterials[instance.identity.y].identity.z;
    hit.instanceIndex = instance.identity.z;
    hit.primitiveIndex = activeGroup.primitiveIndex;
    hit.triangleIndex = triangleIndex;
    return true;
#endif
}

public bool reconstructStreamSurface(uint2 pixel, uint recordIndex, uint triangleIndex, Ray ray, ScenePathTracePush push,
    out HitInfo hit, out float3 previousPosition, out bool isAlphaBlend, bool allowDomain = true, bool clampBarycentrics = false)
{
    float ignoredDepth;
    return reconstructStreamSurface(pixel, recordIndex, triangleIndex, ray, push, hit, previousPosition, isAlphaBlend, ignoredDepth, allowDomain, clampBarycentrics);
}

public bool reconstructStreamSurface(uint2 pixel, uint recordIndex, uint triangleIndex, Ray ray, ScenePathTracePush push,
    out HitInfo hit, out float3 previousPosition)
{
    bool isAlphaBlend;
    float ignoredDepth;
    return reconstructStreamSurface(pixel, recordIndex, triangleIndex, ray, push, hit, previousPosition, isAlphaBlend, ignoredDepth);
}

public bool reconstructVisibilitySurface(uint2 pixel, Ray ray, ScenePathTracePush push, out HitInfo hit,
    out float3 previousPosition, out bool isAlphaBlend, out float outDeviceDepth)
{
    hit = (HitInfo)0;
    previousPosition = 0.0f;
    isAlphaBlend = false;
    outDeviceDepth = -1.0f;
    uint recordIndex, triangleIndex;
    if (!unpackVisibilityId(gVisDecodeVisibility.Load(int3(pixel, 0)), recordIndex, triangleIndex)) { return false; }
    return reconstructStreamSurface(pixel, recordIndex, triangleIndex, ray, push, hit, previousPosition, isAlphaBlend, outDeviceDepth);
}

public bool reconstructVisibilitySurface(uint2 pixel, Ray ray, ScenePathTracePush push, out HitInfo hit,
    out float3 previousPosition, out bool isAlphaBlend)
{
    float ignoredDepth;
    return reconstructVisibilitySurface(pixel, ray, push, hit, previousPosition, isAlphaBlend, ignoredDepth);
}

public bool reconstructVisibilitySurface(uint2 pixel, Ray ray, ScenePathTracePush push, out HitInfo hit,
    out float3 previousPosition)
{
    bool isAlphaBlend;
    return reconstructVisibilitySurface(pixel, ray, push, hit, previousPosition, isAlphaBlend);
}

} // namespace Metallic.VisibilitySurface
