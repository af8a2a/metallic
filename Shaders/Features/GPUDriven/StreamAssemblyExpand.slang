#language slang 2026
module StreamAssemblyExpand;

import ShaderCore;
import GPUDriven;
import Features.GPUDriven.GPUDrivenStreamAsset;
using Metallic;
using Metallic.GPUDriven;

[[vk::push_constant]] ConstantBuffer<StreamAssemblyExpandPush> gPush;

static const uint kAssemblyExpandFlagLateRecovered = 1u << 9u;
static const uint kAssemblyGroupFlagHasMatFlags    = 1u << 10u;
static const uint kAssemblyGroupFlagDoubleSided    = 1u << 11u;
static const uint kAssemblyGroupFlagAlphaMasked    = 1u << 12u;
static const uint kAssemblyGroupFlagAlphaBlend     = 1u << 13u;
static const uint kExpandedCoarseBaseFallbackBit   = 0x80000000u;
// Persistent per-instance 64-bit LOD hysteresis state stored as 2 uints/instance at
// expandedAssemblies[4 + expandedAssemblyCapacity + instIdx * 2 + {0, 1}]:
// word 0: bit 0 = whole-tree coarse voxel latched; bit 1 = ultra-far voxel latched; bits 2..31 = parts 0..29.
// word 1: bits 0..31 = parts 30..61 (62-part hysteresis cap).
static const uint kAssemblyHystBitWholeCoarse      = 1u << 0u;
static const uint kAssemblyHystBitUltraFar         = 1u << 1u;
static const uint kAssemblyHystPartShift           = 2u;
static const uint kAssemblyHystAllPartsLoMask      = 0x3fffffffu;
static const uint kAssemblyHystLowParts            = 30u;
static const uint kAssemblyHystMaxParts            = 62u;

groupshared uint gAssemblyVisible;
groupshared uint gUseCoarseProxy;
groupshared uint gMaterialBufferHandle;
groupshared uint gPartHzbActive;
groupshared GPUDrivenStreamAssetRasterBindings gRasterBindings;
groupshared uint gPrevPartVoxelMaskLo;
groupshared uint gPrevPartVoxelMaskHi;
groupshared uint gNewPartVoxelMaskLo;
groupshared uint gNewPartVoxelMaskHi;
groupshared uint gBaseTransformSlot;
groupshared uint gBaseMatFlags;
groupshared uint gBaseEmitted;
groupshared uint gBaseMissing;
groupshared uint gBaseSelected;
groupshared uint gBaseCutBits[32];
groupshared uint gCoopPartCount;
groupshared uint gCoopPartLocalIdx[64];
groupshared uint gCoopPrimIndex;
groupshared uint gCoopMatOverride;
groupshared float4 gCoopCurrW0;
groupshared float4 gCoopCurrW1;
groupshared float4 gCoopCurrW2;
groupshared float4 gCoopCurrW3;
groupshared float4 gCoopPrevW0;
groupshared float4 gCoopPrevW1;
groupshared float4 gCoopPrevW2;
groupshared float4 gCoopPrevW3;

uint resolveAssemblyMaterialFlags(uint effectiveMat, uint matBufHandle)
{
    if (matBufHandle == 0xffffffffu || effectiveMat == kStreamAssemblyInvalidIndex) {
        return 0u;
    }
    StructuredBuffer<GPUDrivenPreviewMaterial> materials =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewMaterial>>(matBufHandle));
    uint matCount, matStride;
    materials.GetDimensions(matCount, matStride);
    if (effectiveMat >= matCount) { return 0u; }
    uint mFlags = materials[effectiveMat].identity.w;
    return kAssemblyGroupFlagHasMatFlags |
        ((mFlags & kInstanceDoubleSided) != 0u ? kAssemblyGroupFlagDoubleSided : 0u) |
        ((mFlags & kInstanceAlphaMasked) != 0u ? kAssemblyGroupFlagAlphaMasked : 0u) |
        ((mFlags & kInstanceAlphaBlend) != 0u ? kAssemblyGroupFlagAlphaBlend : 0u);
}

struct AssemblyCameraCache
{
    float3 eye;
    float3 forward;
    float3 right;
    float3 up;
    float zNear;
    float zFar;
    float sinX;
    float cosX;
    float sinY;
    float cosY;
    float pixelScale;
    float halfH;
    float halfW;
    bool isOrtho;
};

groupshared AssemblyCameraCache gCamCache;

AssemblyCameraCache buildAssemblyCameraCache(ViewCameraConstants cam)
{
    AssemblyCameraCache c;
    c.eye = cam.eye.xyz;
    c.forward = safeNormalize(cam.center.xyz - cam.eye.xyz, float3(0.0, 0.0, -1.0));
    float3 cameraUp = safeNormalize(cam.upProjection.xyz, float3(0.0, 1.0, 0.0));
    c.right = safeNormalize(cross(c.forward, cameraUp), float3(1.0, 0.0, 0.0));
    c.up = safeNormalize(cross(c.right, c.forward), float3(0.0, 1.0, 0.0));
    c.zNear = max(cam.clipOrtho.x, 0.0001);
    c.zFar = max(cam.clipOrtho.y, c.zNear + 0.0001);
    c.isOrtho = cam.upProjection.w > 0.5;
    float aspect = max(cam.viewport.x, 0.001);
    float viewportH = max(cam.viewport.z, 1.0);
    if (c.isOrtho) {
        float orthoH = max(cam.clipOrtho.z, 0.0001);
        c.halfH = orthoH * 0.5;
        c.halfW = c.halfH * aspect;
        c.pixelScale = viewportH / orthoH;
        c.sinX = 0.0; c.cosX = 1.0; c.sinY = 0.0; c.cosY = 1.0;
    } else {
        float halfFov = clamp(cam.viewport.w, 0.017453292, 3.12413936) * 0.5;
        c.sinY = sin(halfFov);
        c.cosY = cos(halfFov);
        float tanY = c.sinY / max(c.cosY, 1e-5);
        float tanX = tanY * aspect;
        float invLenX = rsqrt(1.0 + tanX * tanX);
        c.sinX = tanX * invLenX;
        c.cosX = invLenX;
        c.pixelScale = viewportH / (2.0 * max(tanY, 1e-4));
        c.halfH = 0.0; c.halfW = 0.0;
    }
    return c;
}

// Deterministic +/-8% per-instance / per-part stagger factor to break up synchronized
// concentric LOD transition bands across forest canopies while zooming.
float assemblyStaggerScale(uint seed)
{
    uint h = seed * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h ^= h >> 22u;
    float u = float(h & 0xffffu) * (1.0 / 65535.0);
    return 0.92 + 0.16 * u;
}

// Conservative view-frustum sphere test using hoisted camera cache.
bool assemblySphereVisible(float3 centerWorld, float radiusWorld, AssemblyCameraCache cam)
{
    if (radiusWorld <= 0.0 || !all(isfinite(centerWorld))) { return true; }
    float3 rel = centerWorld - cam.eye;
    float vz = dot(rel, cam.forward);
    if (vz + radiusWorld < cam.zNear || vz - radiusWorld > cam.zFar) { return false; }

    float vx = dot(rel, cam.right);
    float vy = dot(rel, cam.up);
    if (cam.isOrtho) {
        return abs(vx) <= cam.halfW + radiusWorld && abs(vy) <= cam.halfH + radiusWorld;
    }
    if (abs(vx) * cam.cosX - vz * cam.sinX > radiusWorld) { return false; }
    if (abs(vy) * cam.cosY - vz * cam.sinY > radiusWorld) { return false; }
    return true;
}

// Projects a world-space geometric error onto screen pixels using hoisted camera cache.
float projectAssemblyErrorPixels(float3 centerWorld, float radiusWorld, float worldError, AssemblyCameraCache cam)
{
    if (worldError <= 0.0) { return 1e9; }
    if (cam.isOrtho) {
        return worldError * cam.pixelScale;
    }
    float dist = max(length(centerWorld - cam.eye) - radiusWorld, max(cam.zNear, 0.05));
    return (worldError / dist) * cam.pixelScale;
}

uint assemblyHzbMipDim(uint baseDim, uint mip)
{
    uint d = max(baseDim, 1u);
    for (uint i = 0u; i < mip; ++i) { d = max(1u, (d + 1u) / 2u); }
    return d;
}

uint assemblyHzbMipOffset(uint width, uint height, uint mip)
{
    uint offset = 0u;
    uint w = max(width, 1u);
    uint h = max(height, 1u);
    for (uint i = 0u; i < mip; ++i) {
        offset += w * h;
        w = max(1u, (w + 1u) / 2u);
        h = max(1u, (h + 1u) / 2u);
    }
    return offset;
}

float3 assemblyWorldToView(float3 worldPosition, ViewCameraConstants camera)
{
    float3 forward = safeNormalize(camera.center.xyz - camera.eye.xyz, float3(0.0, 0.0, -1.0));
    float3 cameraUp = safeNormalize(camera.upProjection.xyz, float3(0.0, 1.0, 0.0));
    float3 right = safeNormalize(cross(forward, cameraUp), float3(1.0, 0.0, 0.0));
    float3 up = safeNormalize(cross(right, forward), float3(0.0, 1.0, 0.0));
    float3 cameraVector = worldPosition - camera.eye.xyz;
    return float3(dot(cameraVector, right), dot(cameraVector, up), dot(cameraVector, forward));
}

bool assemblySphereHzbOccluded(
    float3 centerWorld,
    float radiusWorld,
    ViewCameraConstants hzbCam,
    GPUDrivenStreamAssetRasterBindings bindings,
    uint hzbIndex)
{
    uint mipCount = min(bindings.hzbMipCount, 16u);
    uint hzbHandle = hzbIndex == 0u ? bindings.hzbBuffer0 : bindings.hzbBuffer1;
    if (mipCount == 0u || bindings.width == 0u || bindings.height == 0u ||
        hzbHandle == 0xffffffffu || radiusWorld <= 0.0 || !all(isfinite(centerWorld))) {
        return false;
    }
    float3 viewCenter = assemblyWorldToView(centerWorld, hzbCam);
    float zNear = max(hzbCam.clipOrtho.x, 0.0001);
    float zFar = max(hzbCam.clipOrtho.y, zNear + 0.0001);
    bool isOrtho = hzbCam.upProjection.w > 0.5;
    float4 rect;
    if (!conservativeSphereScreenRect(
            viewCenter, radiusWorld, float2(float(bindings.width), float(bindings.height)),
            max(hzbCam.viewport.x, 0.001), clamp(hzbCam.viewport.w, 0.017453292, 3.12413936),
            isOrtho ? max(hzbCam.clipOrtho.z, 0.0002) : 0.0, zNear, rect)) {
        return false;
    }
    float2 viewport = float2(float(max(bindings.width, 1u)), float(max(bindings.height, 1u)));
    float2 minPixels = clamp(rect.xy - 0.5, float2(0.0, 0.0), viewport - 1.0);
    float2 maxPixels = clamp(rect.zw + 0.5, float2(0.0, 0.0), viewport - 1.0);
    float maxExtent = max(maxPixels.x - minPixels.x, maxPixels.y - minPixels.y);
    uint mipLevel = min(
        mipCount - 1u,
        maxExtent > 1.0 ? uint(ceil(log2(maxExtent))) : 0u);
    uint mipWidth = assemblyHzbMipDim(bindings.width, mipLevel);
    uint mipHeight = assemblyHzbMipDim(bindings.height, mipLevel);
    float mipScale = exp2(-float(mipLevel));
    uint2 minTexel = min(uint2(minPixels * mipScale), uint2(mipWidth - 1u, mipHeight - 1u));
    uint2 maxTexel = min(uint2(maxPixels * mipScale), uint2(mipWidth - 1u, mipHeight - 1u));
    if (any(maxTexel - minTexel > 1u) && (mipLevel + 1u) < mipCount) {
        ++mipLevel;
        mipWidth = assemblyHzbMipDim(bindings.width, mipLevel);
        mipHeight = assemblyHzbMipDim(bindings.height, mipLevel);
        mipScale *= 0.5;
        minTexel = min(uint2(minPixels * mipScale), uint2(mipWidth - 1u, mipHeight - 1u));
        maxTexel = min(uint2(maxPixels * mipScale), uint2(mipWidth - 1u, mipHeight - 1u));
    }
    if (any(maxTexel - minTexel > 1u)) { return false; }
    uint mipOffset = assemblyHzbMipOffset(bindings.width, bindings.height, mipLevel);
    StructuredBuffer<float> hzb = resolveUniform(ResourceHandle<StructuredBuffer<float>>(hzbHandle));
    float d00 = hzb[mipOffset + minTexel.y * mipWidth + minTexel.x];
    float d10 = hzb[mipOffset + minTexel.y * mipWidth + maxTexel.x];
    float d01 = hzb[mipOffset + maxTexel.y * mipWidth + minTexel.x];
    float d11 = hzb[mipOffset + maxTexel.y * mipWidth + maxTexel.x];
    float depthBias = max(0.002, radiusWorld * 0.01);
    float nearestZ = max(viewCenter.z - radiusWorld - depthBias, zNear);
    float nearestDepth = conservativeProjectDepth(nearestZ, zNear, zFar, isOrtho);
    return conservativeDepthOccluded(nearestDepth, float4(d00, d10, d01, d11));
}

void transformSphereByBasis(
    float4 w0, float4 w1, float4 w2, float4 w3,
    float3 localCenter, float localRadius,
    out float3 worldCenter, out float worldRadius)
{
    worldCenter = w0.xyz * localCenter.x + w1.xyz * localCenter.y + w2.xyz * localCenter.z + w3.xyz;
    float s0 = length(w0.xyz);
    float s1 = length(w1.xyz);
    float s2 = length(w2.xyz);
    worldRadius = max(localRadius, 0.0) * max(s0, max(s1, s2));
}

void requestAssemblyPageLoad(
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    GPUDrivenStreamAssetParams params,
    uint pageIndex)
{
    if (pageIndex >= params.scenePageCount) { return; }
    uint oldRequestFrame = 0u;
    InterlockedMax(pageTable[pageIndex].lastRequestFrame, params.frameIndex, oldRequestFrame);
    if (oldRequestFrame == params.frameIndex || gPush.pageRequestsBuffer == 0xffffffffu) {
        return;
    }
    RWStructuredBuffer<uint> requests =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.pageRequestsBuffer));
    uint maxLoads = requests[kStreamRequestMaxLoadsWord];
    uint requestOffset = 0u;
    InterlockedAdd(requests[kStreamRequestLoadCounterWord], 1u, requestOffset);
    if (requestOffset < maxLoads) {
        requests[kStreamRequestHeaderWords + requestOffset] = pageIndex;
    } else {
        InterlockedAdd(requests[kStreamRequestLoadOverflowCounterWord], 1u);
        InterlockedMax(requests[kStreamRequestLastLoadOverflowFrameWord], params.frameIndex);
    }
    uint priorityTable = requests[kStreamRequestPriorityTableOffsetWord];
    if (priorityTable != 0u) {
        InterlockedMax(requests[priorityTable + pageIndex], 0x3fffffffu);
    }
}

void markAssemblyPageUsed(
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    GPUDrivenStreamAssetParams params,
    uint pageIndex)
{
    if (pageIndex < params.scenePageCount) {
        uint ignored = 0u;
        InterlockedMax(pageTable[pageIndex].lastRequestFrame, params.frameIndex, ignored);
    }
}

// Evaluates whether a single group lies on the exact Nanite DAG LOD cut for the current camera.
bool isGroupOnAssemblyDagCut(
    GPUDrivenStreamAssetGroup src,
    float4 currW0, float4 currW1, float4 currW2, float4 currW3,
    float partScale, float lodThreshold,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<uint> topology,
    GPUDrivenStreamAssetParams params,
    AssemblyCameraCache camCache)
{
    bool selfOk = (src.lodLevel == 0u);
    if (!selfOk) {
        float3 gc; float gr;
        transformSphereByBasis(currW0, currW1, currW2, currW3,
            float3(src.boundsCenterX, src.boundsCenterY, src.boundsCenterZ), src.boundsRadius, gc, gr);
        selfOk = projectAssemblyErrorPixels(gc, gr, src.maxQuadricError * partScale, camCache) <= lodThreshold;
    }
    if (!selfOk) { return false; }

    bool parentTooCoarse = ((src.flags & kStreamGroupFlagTerminal) != 0u) || (src.parentCount == 0u);
    if (!parentTooCoarse) {
        for (uint p = 0u; p < src.parentCount; ++p) {
            uint pIdx = topology[src.parentOffset + p];
            if (pIdx >= params.sceneGroupCount) { continue; }
            GPUDrivenStreamAssetGroup pg = groups[pIdx];
            float3 pc; float pr;
            transformSphereByBasis(currW0, currW1, currW2, currW3,
                float3(pg.boundsCenterX, pg.boundsCenterY, pg.boundsCenterZ), pg.boundsRadius, pc, pr);
            if (projectAssemblyErrorPixels(pc, pr, pg.maxQuadricError * partScale, camCache) > lodThreshold) {
                parentTooCoarse = true;
                break;
            }
        }
    }
    return parentTooCoarse;
}

uint allocateAssemblyTransformSlot(
    float4 prevW0, float4 prevW1, float4 prevW2, float4 prevW3,
    RWStructuredBuffer<StreamAssemblyRuntimeTransform> runtimeTransforms,
    RWStructuredBuffer<StreamAssemblyExpandStats> stats)
{
    if (gPush.runtimeTransformsBuffer == 0xffffffffu || gPush.runtimeTransformCapacity == 0u) {
        return kStreamAssemblyInvalidIndex;
    }
    uint waveCount = WaveActiveCountBits(true);
    uint waveBase = 0u;
    if (WaveIsFirstLane()) {
        InterlockedAdd(stats[0].transformCount, waveCount, waveBase);
    }
    uint allocated = WaveReadLaneFirst(waveBase) + WavePrefixCountBits(true);
    if (allocated < gPush.runtimeTransformCapacity) {
        StreamAssemblyRuntimeTransform rt;
        rt.prevWorld0 = float[4](prevW0.x, prevW0.y, prevW0.z, prevW0.w);
        rt.prevWorld1 = float[4](prevW1.x, prevW1.y, prevW1.z, prevW1.w);
        rt.prevWorld2 = float[4](prevW2.x, prevW2.y, prevW2.z, prevW2.w);
        rt.prevWorld3 = float[4](prevW3.x, prevW3.y, prevW3.z, prevW3.w);
        runtimeTransforms[allocated] = rt;
        return allocated;
    }
    uint overflowCount = WaveActiveCountBits(true);
    if (WaveIsFirstLane()) {
        InterlockedAdd(stats[0].overflowTransforms, overflowCount);
    }
    return kStreamAssemblyInvalidIndex;
}

bool writeAssemblyActiveGroupAtSlot(
    uint agSlot,
    uint activeGroupCapacity,
    GPUDrivenStreamAssetGroup src,
    GPUDrivenStreamAssetPageTableEntry pte,
    uint primitiveIndex,
    uint effectiveMat,
    uint templateInstanceIndex,
    uint templateGpuSceneInstanceIndex,
    uint tSlot,
    uint extraGroupFlags,
    float4 currW0, float4 currW1, float4 currW2, float4 currW3,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups,
    inout uint laneMaxClusters)
{
    if (agSlot >= activeGroupCapacity) {
        return false;
    }
    GPUDrivenStreamAssetActiveGroup ag;
    ag.pageDeviceOffsetBytes = streamPageDeviceOffset(pte);
    ag.pageIndex = src.pageIndex;
    ag.clusterCount = src.clusterCount;
    ag.primitiveIndex = primitiveIndex;
    ag.lodLevel = src.lodLevel;
    ag.materialIndex = effectiveMat;
    ag.clusterSelectionMask = src.clusterCount >= 32u ? 0xffffffffu : ((1u << src.clusterCount) - 1u);
    ag.flags = kActiveGroupResident | kStreamAssemblyGroupFlagPart | extraGroupFlags;
    ag.instanceIndex = templateInstanceIndex;
    ag.gpuSceneInstanceIndex = templateGpuSceneInstanceIndex;
    ag.padding1 = tSlot;
    ag.padding2 = 0u;
    ag.world0 = currW0;
    ag.world1 = currW1;
    ag.world2 = currW2;
    ag.world3 = currW3;
    activeGroups[agSlot] = ag;
    laneMaxClusters = max(laneMaxClusters, src.clusterCount);
    return true;
}

bool emitSingleAssemblyActiveGroup(
    GPUDrivenStreamAssetGroup src,
    GPUDrivenStreamAssetPageTableEntry pte,
    uint primitiveIndex,
    uint effectiveMat,
    uint templateInstanceIndex,
    uint templateGpuSceneInstanceIndex,
    uint tSlot,
    uint extraGroupFlags,
    float4 currW0, float4 currW1, float4 currW2, float4 currW3,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader> activeHeader,
    RWStructuredBuffer<StreamAssemblyExpandStats> stats,
    inout uint laneMaxClusters)
{
    uint waveCount = WaveActiveCountBits(true);
    uint waveBase = 0u;
    if (WaveIsFirstLane()) {
        InterlockedAdd(activeHeader[0].activeGroupCount, waveCount, waveBase);
    }
    uint agSlot = WaveReadLaneFirst(waveBase) + WavePrefixCountBits(true);
    if (!writeAssemblyActiveGroupAtSlot(agSlot, activeHeader[0].activeGroupCapacity, src, pte,
            primitiveIndex, effectiveMat, templateInstanceIndex, templateGpuSceneInstanceIndex,
            tSlot, extraGroupFlags, currW0, currW1, currW2, currW3, activeGroups, laneMaxClusters)) {
        uint ovf = WaveActiveCountBits(true);
        if (WaveIsFirstLane()) { InterlockedAdd(stats[0].overflowGroups, ovf); }
        return false;
    }
    return true;
}

// Single-pass per-part emission with O(1) DAG detection, automatic page-load demand,
// wave-coalesced batch slot reservation, and complete terminal-cut fallback.
void emitPrimitiveGroupsForAssembly(
    uint primitiveIndex,
    bool coarseFallbackOnly,
    uint materialOverride,
    uint templateInstanceIndex,
    uint templateGpuSceneInstanceIndex,
    uint extraGroupFlags,
    float4 currW0, float4 currW1, float4 currW2, float4 currW3,
    float4 prevW0, float4 prevW1, float4 prevW2, float4 prevW3,
    StructuredBuffer<GPUDrivenStreamAssetPrimitive> primitives,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader> activeHeader,
    RWStructuredBuffer<StreamAssemblyRuntimeTransform> runtimeTransforms,
    RWStructuredBuffer<StreamAssemblyExpandStats> stats,
    GPUDrivenStreamAssetParams params,
    AssemblyCameraCache camCache,
    inout uint laneEmittedGroups,
    inout uint laneMaxClusters)
{
    if (primitiveIndex >= params.scenePrimitiveCount) { return; }
    GPUDrivenStreamAssetPrimitive prim = primitives[primitiveIndex];
    if (prim.groupCount == 0u || prim.groupOffset >= params.sceneGroupCount) { return; }
    uint effectiveMat = materialOverride != kStreamAssemblyInvalidIndex
        ? materialOverride
        : prim.materialIndex;
    extraGroupFlags |= resolveAssemblyMaterialFlags(effectiveMat, gMaterialBufferHandle);

    uint tSlot = allocateAssemblyTransformSlot(prevW0, prevW1, prevW2, prevW3, runtimeTransforms, stats);
    uint emittedHere = 0u;
    uint agCapacity = activeHeader[0].activeGroupCapacity;

    if (!coarseFallbackOnly) {
        float partScale = max(length(currW0.xyz), max(length(currW1.xyz), length(currW2.xyz)));
        float lodThreshold = max(params.lodPixelError, 0.25);
        bool useDagCut = params.lodTopologyBuffer != 0xffffffffu &&
                         prim.lodLevelCount > 1u &&
                         groups[prim.groupOffset].parentCount > 0u;

        // Evaluate DAG cut once and cache selection for the first 128 groups in registers;
        // emit the fine cut atomically ONLY when all cut pages are resident (zero partial-cut holes!).
        uint cutMask[4] = { 0u, 0u, 0u, 0u };
        uint selectedTotal = 0u;
        uint selectedMissing = 0u;
        if (useDagCut) {
            StructuredBuffer<uint> topology =
                resolveUniform(ResourceHandle<StructuredBuffer<uint>>(params.lodTopologyBuffer));
            for (uint i = 0u; i < prim.groupCount; ++i) {
                uint gIdx = prim.groupOffset + i;
                if (gIdx >= params.sceneGroupCount) { break; }
                GPUDrivenStreamAssetGroup src = groups[gIdx];
                if (src.clusterCount == 0u || src.pageIndex >= params.scenePageCount) { continue; }
                if (!isGroupOnAssemblyDagCut(src, currW0, currW1, currW2, currW3,
                        partScale, lodThreshold, groups, topology, params, camCache)) {
                    continue;
                }
                ++selectedTotal;
                if (i < 128u) { cutMask[i >> 5u] |= (1u << (i & 31u)); }
                uint state = pageTable[src.pageIndex].deviceOffsetAndState & kStreamPageTableStateMask;
                if (state == kStreamPageTableStateResident || state == kStreamPageTableStateLockedFallback) {
                    markAssemblyPageUsed(pageTable, params, src.pageIndex);
                } else {
                    ++selectedMissing;
                    requestAssemblyPageLoad(pageTable, params, src.pageIndex);
                }
            }
            if (selectedTotal > 0u && selectedMissing == 0u) {
                uint waveBatch = WaveActiveSum(selectedTotal);
                uint waveBase = 0u;
                if (WaveIsFirstLane()) {
                    InterlockedAdd(activeHeader[0].activeGroupCount, waveBatch, waveBase);
                }
                uint agCursor = WaveReadLaneFirst(waveBase) + WavePrefixSum(selectedTotal);
                uint overflowHere = 0u;
                uint cachedLimit = min(prim.groupCount, 128u);
                for (uint w = 0u; w < 4u; ++w) {
                    uint bits = cutMask[w];
                    while (bits != 0u) {
                        uint bit = firstbitlow(bits);
                        bits &= (bits - 1u);
                        uint i = (w << 5u) + bit;
                        if (i >= cachedLimit) { break; }
                        uint gIdx = prim.groupOffset + i;
                        if (gIdx >= params.sceneGroupCount) { break; }
                        GPUDrivenStreamAssetGroup src = groups[gIdx];
                        GPUDrivenStreamAssetPageTableEntry pte = pageTable[src.pageIndex];
                        if (writeAssemblyActiveGroupAtSlot(agCursor++, agCapacity, src, pte, primitiveIndex, effectiveMat,
                                templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot, extraGroupFlags,
                                currW0, currW1, currW2, currW3, activeGroups, laneMaxClusters)) {
                            ++emittedHere;
                        } else {
                            ++overflowHere;
                        }
                    }
                }
                for (uint i = 128u; i < prim.groupCount; ++i) {
                    uint gIdx = prim.groupOffset + i;
                    if (gIdx >= params.sceneGroupCount) { break; }
                    GPUDrivenStreamAssetGroup src = groups[gIdx];
                    if (src.clusterCount == 0u || src.pageIndex >= params.scenePageCount) { continue; }
                    if (!isGroupOnAssemblyDagCut(src, currW0, currW1, currW2, currW3,
                            partScale, lodThreshold, groups, topology, params, camCache)) {
                        continue;
                    }
                    GPUDrivenStreamAssetPageTableEntry pte = pageTable[src.pageIndex];
                    if (writeAssemblyActiveGroupAtSlot(agCursor++, agCapacity, src, pte, primitiveIndex, effectiveMat,
                            templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot, extraGroupFlags,
                            currW0, currW1, currW2, currW3, activeGroups, laneMaxClusters)) {
                        ++emittedHere;
                    } else {
                        ++overflowHere;
                    }
                }
                uint waveOvf = WaveActiveSum(overflowHere);
                if (waveOvf > 0u && WaveIsFirstLane()) { InterlockedAdd(stats[0].overflowGroups, waveOvf); }
            }
        } else {
            for (uint i = 0u; i < prim.groupCount; ++i) {
                uint gIdx = prim.groupOffset + i;
                if (gIdx >= params.sceneGroupCount) { break; }
                GPUDrivenStreamAssetGroup src = groups[gIdx];
                if (src.lodLevel != 0u || src.clusterCount == 0u || src.pageIndex >= params.scenePageCount) { continue; }
                ++selectedTotal;
                uint state = pageTable[src.pageIndex].deviceOffsetAndState & kStreamPageTableStateMask;
                if (state == kStreamPageTableStateResident || state == kStreamPageTableStateLockedFallback) {
                    markAssemblyPageUsed(pageTable, params, src.pageIndex);
                } else {
                    ++selectedMissing;
                    requestAssemblyPageLoad(pageTable, params, src.pageIndex);
                }
            }
            if (selectedTotal > 0u && selectedMissing == 0u) {
                uint waveBatch = WaveActiveSum(selectedTotal);
                uint waveBase = 0u;
                if (WaveIsFirstLane()) {
                    InterlockedAdd(activeHeader[0].activeGroupCount, waveBatch, waveBase);
                }
                uint agCursor = WaveReadLaneFirst(waveBase) + WavePrefixSum(selectedTotal);
                uint overflowHere = 0u;
                for (uint i = 0u; i < prim.groupCount; ++i) {
                    uint gIdx = prim.groupOffset + i;
                    if (gIdx >= params.sceneGroupCount) { break; }
                    GPUDrivenStreamAssetGroup src = groups[gIdx];
                    if (src.lodLevel != 0u || src.clusterCount == 0u || src.pageIndex >= params.scenePageCount) { continue; }
                    GPUDrivenStreamAssetPageTableEntry pte = pageTable[src.pageIndex];
                    if (writeAssemblyActiveGroupAtSlot(agCursor++, agCapacity, src, pte, primitiveIndex, effectiveMat,
                            templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot, extraGroupFlags,
                            currW0, currW1, currW2, currW3, activeGroups, laneMaxClusters)) {
                        ++emittedHere;
                    } else {
                        ++overflowHere;
                    }
                }
                uint waveOvf = WaveActiveSum(overflowHere);
                if (waveOvf > 0u && WaveIsFirstLane()) { InterlockedAdd(stats[0].overflowGroups, waveOvf); }
            }
        }
    }

    // Complete terminal-cut fallback when coarseProxy is requested or cut pages are still streaming in.
    if (emittedHere == 0u) {
        for (uint i = 0u; i < prim.groupCount; ++i) {
            uint gIdx = prim.groupOffset + i;
            if (gIdx >= params.sceneGroupCount) { break; }
            GPUDrivenStreamAssetGroup src = groups[gIdx];
            if ((src.flags & kStreamGroupFlagTerminal) == 0u ||
                src.clusterCount == 0u || src.pageIndex >= params.scenePageCount) {
                continue;
            }
            GPUDrivenStreamAssetPageTableEntry pte = pageTable[src.pageIndex];
            uint state = pte.deviceOffsetAndState & kStreamPageTableStateMask;
            if (state != kStreamPageTableStateResident && state != kStreamPageTableStateLockedFallback) { continue; }
            markAssemblyPageUsed(pageTable, params, src.pageIndex);
            if (emitSingleAssemblyActiveGroup(src, pte, primitiveIndex, effectiveMat,
                    templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot, extraGroupFlags,
                    currW0, currW1, currW2, currW3, activeGroups, activeHeader, stats, laneMaxClusters)) {
                ++emittedHere;
            }
        }
    }

    // Legacy fallback for synthetic primitives without kStreamGroupFlagTerminal annotations.
    if (emittedHere == 0u) {
        for (uint i = 0u; i < prim.fallbackGroupCount; ++i) {
            uint gIdx = prim.fallbackGroupOffset + i;
            if (gIdx >= params.sceneGroupCount) { break; }
            GPUDrivenStreamAssetGroup src = groups[gIdx];
            if (src.clusterCount == 0u || src.pageIndex >= params.scenePageCount) { continue; }
            GPUDrivenStreamAssetPageTableEntry pte = pageTable[src.pageIndex];
            uint state = pte.deviceOffsetAndState & kStreamPageTableStateMask;
            if (state != kStreamPageTableStateResident && state != kStreamPageTableStateLockedFallback) { continue; }
            if (emitSingleAssemblyActiveGroup(src, pte, primitiveIndex, effectiveMat,
                    templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot, extraGroupFlags,
                    currW0, currW1, currW2, currW3, activeGroups, activeHeader, stats, laneMaxClusters)) {
                ++emittedHere;
            }
        }
    }

    laneEmittedGroups += emittedHere;
}

// 64-lane cooperative expansion for large base trunks & multi-group canopy parts (100-950 groups).
void emitPrimitiveCooperativeForAssembly(
    uint lane,
    uint primitiveIndex,
    uint materialOverride,
    uint templateInstanceIndex,
    uint templateGpuSceneInstanceIndex,
    uint extraGroupFlags,
    float4 currW0, float4 currW1, float4 currW2, float4 currW3,
    float4 prevW0, float4 prevW1, float4 prevW2, float4 prevW3,
    StructuredBuffer<GPUDrivenStreamAssetPrimitive> primitives,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader> activeHeader,
    RWStructuredBuffer<StreamAssemblyRuntimeTransform> runtimeTransforms,
    RWStructuredBuffer<StreamAssemblyExpandStats> stats,
    GPUDrivenStreamAssetParams params,
    AssemblyCameraCache camCache,
    inout uint laneEmittedGroups,
    inout uint laneMaxClusters)
{
    if (primitiveIndex >= params.scenePrimitiveCount) { return; }
    GPUDrivenStreamAssetPrimitive prim = primitives[primitiveIndex];
    if (prim.groupCount == 0u || prim.groupOffset >= params.sceneGroupCount) { return; }
    uint effectiveMat = materialOverride != kStreamAssemblyInvalidIndex
        ? materialOverride
        : prim.materialIndex;

    if (lane == 0u) {
        gBaseTransformSlot = allocateAssemblyTransformSlot(prevW0, prevW1, prevW2, prevW3, runtimeTransforms, stats);
        gBaseMatFlags = resolveAssemblyMaterialFlags(effectiveMat, gMaterialBufferHandle);
        gBaseEmitted = 0u;
        gBaseMissing = 0u;
        gBaseSelected = 0u;
    }
    if (lane < 32u) { gBaseCutBits[lane] = 0u; }
    GroupMemoryBarrierWithGroupSync();
    uint tSlot = gBaseTransformSlot;
    extraGroupFlags |= gBaseMatFlags;

    float partScale = max(length(currW0.xyz), max(length(currW1.xyz), length(currW2.xyz)));
    float lodThreshold = max(params.lodPixelError, 0.25);
    bool useDagCut = params.lodTopologyBuffer != 0xffffffffu &&
                     prim.lodLevelCount > 1u &&
                     groups[prim.groupOffset].parentCount > 0u;

    uint laneSelected = 0u;
    uint laneMissing = 0u;
    if (useDagCut) {
        StructuredBuffer<uint> topology =
            resolveUniform(ResourceHandle<StructuredBuffer<uint>>(params.lodTopologyBuffer));
        for (uint i = lane; i < prim.groupCount; i += 64u) {
            uint gIdx = prim.groupOffset + i;
            if (gIdx >= params.sceneGroupCount) { break; }
            GPUDrivenStreamAssetGroup src = groups[gIdx];
            if (src.clusterCount == 0u || src.pageIndex >= params.scenePageCount) { continue; }
            if (!isGroupOnAssemblyDagCut(src, currW0, currW1, currW2, currW3,
                    partScale, lodThreshold, groups, topology, params, camCache)) {
                continue;
            }
            ++laneSelected;
            if (i < 1024u) { InterlockedOr(gBaseCutBits[i >> 5u], 1u << (i & 31u)); }
            uint state = pageTable[src.pageIndex].deviceOffsetAndState & kStreamPageTableStateMask;
            if (state == kStreamPageTableStateResident || state == kStreamPageTableStateLockedFallback) {
                markAssemblyPageUsed(pageTable, params, src.pageIndex);
            } else {
                ++laneMissing;
                requestAssemblyPageLoad(pageTable, params, src.pageIndex);
            }
        }
    } else {
        for (uint i = lane; i < prim.groupCount; i += 64u) {
            uint gIdx = prim.groupOffset + i;
            if (gIdx >= params.sceneGroupCount) { break; }
            GPUDrivenStreamAssetGroup src = groups[gIdx];
            if (src.lodLevel != 0u || src.clusterCount == 0u || src.pageIndex >= params.scenePageCount) { continue; }
            ++laneSelected;
            if (i < 1024u) { InterlockedOr(gBaseCutBits[i >> 5u], 1u << (i & 31u)); }
            uint state = pageTable[src.pageIndex].deviceOffsetAndState & kStreamPageTableStateMask;
            if (state == kStreamPageTableStateResident || state == kStreamPageTableStateLockedFallback) {
                markAssemblyPageUsed(pageTable, params, src.pageIndex);
            } else {
                ++laneMissing;
                requestAssemblyPageLoad(pageTable, params, src.pageIndex);
            }
        }
    }
    uint waveSel = WaveActiveSum(laneSelected);
    uint waveMis = WaveActiveSum(laneMissing);
    if (WaveIsFirstLane()) {
        if (waveSel > 0u) { InterlockedAdd(gBaseSelected, waveSel); }
        if (waveMis > 0u) { InterlockedAdd(gBaseMissing, waveMis); }
    }
    GroupMemoryBarrierWithGroupSync();

    uint laneEmitted = 0u;
    if (gBaseSelected > 0u && gBaseMissing == 0u) {
        StructuredBuffer<uint> topology =
            resolveUniform(ResourceHandle<StructuredBuffer<uint>>(params.lodTopologyBuffer));
        for (uint i = lane; i < prim.groupCount; i += 64u) {
            uint gIdx = prim.groupOffset + i;
            if (gIdx >= params.sceneGroupCount) { break; }
            bool onCut = false;
            if (i < 1024u) {
                onCut = (gBaseCutBits[i >> 5u] & (1u << (i & 31u))) != 0u;
            } else {
                GPUDrivenStreamAssetGroup chk = groups[gIdx];
                if (chk.clusterCount != 0u && chk.pageIndex < params.scenePageCount) {
                    onCut = useDagCut
                        ? isGroupOnAssemblyDagCut(chk, currW0, currW1, currW2, currW3,
                            partScale, lodThreshold, groups, topology, params, camCache)
                        : (chk.lodLevel == 0u);
                }
            }
            if (!onCut) { continue; }
            GPUDrivenStreamAssetGroup src = groups[gIdx];
            GPUDrivenStreamAssetPageTableEntry pte = pageTable[src.pageIndex];
            if (emitSingleAssemblyActiveGroup(src, pte, primitiveIndex, effectiveMat,
                    templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot, extraGroupFlags,
                    currW0, currW1, currW2, currW3, activeGroups, activeHeader, stats, laneMaxClusters)) {
                ++laneEmitted;
            }
        }
    }
    uint waveEmit1 = WaveActiveSum(laneEmitted);
    if (waveEmit1 > 0u && WaveIsFirstLane()) { InterlockedAdd(gBaseEmitted, waveEmit1); }
    GroupMemoryBarrierWithGroupSync();

    if (gBaseEmitted == 0u) {
        laneEmitted = 0u;
        for (uint i = lane; i < prim.groupCount; i += 64u) {
            uint gIdx = prim.groupOffset + i;
            if (gIdx >= params.sceneGroupCount) { break; }
            GPUDrivenStreamAssetGroup src = groups[gIdx];
            if ((src.flags & kStreamGroupFlagTerminal) == 0u ||
                src.clusterCount == 0u || src.pageIndex >= params.scenePageCount) {
                continue;
            }
            GPUDrivenStreamAssetPageTableEntry pte = pageTable[src.pageIndex];
            uint state = pte.deviceOffsetAndState & kStreamPageTableStateMask;
            if (state != kStreamPageTableStateResident && state != kStreamPageTableStateLockedFallback) { continue; }
            markAssemblyPageUsed(pageTable, params, src.pageIndex);
            if (emitSingleAssemblyActiveGroup(src, pte, primitiveIndex, effectiveMat,
                    templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot, extraGroupFlags,
                    currW0, currW1, currW2, currW3, activeGroups, activeHeader, stats, laneMaxClusters)) {
                ++laneEmitted;
            }
        }
        uint waveEmit2 = WaveActiveSum(laneEmitted);
        if (waveEmit2 > 0u && WaveIsFirstLane()) { InterlockedAdd(gBaseEmitted, waveEmit2); }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gBaseEmitted == 0u && lane == 0u) {
        uint legacyEmitted = 0u;
        for (uint i = 0u; i < prim.fallbackGroupCount; ++i) {
            uint gIdx = prim.fallbackGroupOffset + i;
            if (gIdx >= params.sceneGroupCount) { break; }
            GPUDrivenStreamAssetGroup src = groups[gIdx];
            if (src.clusterCount == 0u || src.pageIndex >= params.scenePageCount) { continue; }
            GPUDrivenStreamAssetPageTableEntry pte = pageTable[src.pageIndex];
            uint state = pte.deviceOffsetAndState & kStreamPageTableStateMask;
            if (state != kStreamPageTableStateResident && state != kStreamPageTableStateLockedFallback) { continue; }
            if (emitSingleAssemblyActiveGroup(src, pte, primitiveIndex, effectiveMat,
                    templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot, extraGroupFlags,
                    currW0, currW1, currW2, currW3, activeGroups, activeHeader, stats, laneMaxClusters)) {
                ++legacyEmitted;
            }
        }
        gBaseEmitted = legacyEmitted;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0u) {
        laneEmittedGroups += gBaseEmitted;
    }
}

void publishAssemblyDrawIndirect(
    RWStructuredBuffer<GPUDrivenStreamAssetDrawIndirect> drawIndirect,
    uint groupCountX)
{
    GPUDrivenStreamAssetDrawIndirect draw = { groupCountX, 1u, 1u };
    drawIndirect[0] = draw;
    uint tessGroups = (groupCountX / kMeshletTriangleChunkCount) * 8u;
    draw.groupCountX = min(tessGroups, 65535u);
    draw.groupCountY = max(1u, (tessGroups + 65534u) / 65535u);
    drawIndirect[1] = draw;
}

// ============================================================================
// P1-1 Pass A: 1-Thread-Per-Assembly Tier-1 Cull, Coarse Voxel Emit & Compaction
// Eliminates 63/64 lane waste on ~89% of assemblies (culled / coarse / ultra-far)
// so Pass B (streamAssemblyExpandMain) only launches 64-lane WGs for expanded trees.
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void streamAssemblyCullCompactMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex)
{
    let paramsBuf = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetParams>>(gPush.paramsBuffer));
    GPUDrivenStreamAssetParams params = paramsBuf[0];

    if (lane == 0u) {
        gCamCache = buildAssemblyCameraCache(params.culling);
        gPartHzbActive = 0u;
        gRasterBindings = (GPUDrivenStreamAssetRasterBindings)0;
        if (gPush.rasterBindingsBuffer != 0xffffffffu) {
            let rbBuf = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(gPush.rasterBindingsBuffer));
            GPUDrivenStreamAssetRasterBindings bindings = rbBuf[0];
            if ((bindings.cullingFlags & kCullInstanceHZB) != 0u &&
                bindings.hzbMipCount > 0u && bindings.hzbValid != 0u) {
                gRasterBindings = bindings;
                gPartHzbActive = 1u;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    AssemblyCameraCache camCache = gCamCache;
    bool hzbActive = gPartHzbActive != 0u;
    GPUDrivenStreamAssetRasterBindings bindings = gRasterBindings;

    uint instIdx = (groupID.x + groupID.y * 65535u) * 64u + lane;
    bool frustumVisible = false;
    bool useCoarse = false;
    bool hasVoxelCoarseProxy = false;
    bool wantOcclude = false;
    uint prevHyst = 0u;
    bool hasHystSlot = (gPush.expandedAssembliesBuffer != 0xffffffffu && instIdx < gPush.expandedAssemblyCapacity);
    StreamAssemblyInstance inst = (StreamAssemblyInstance)0;
    StreamAssemblyDescriptor desc = (StreamAssemblyDescriptor)0;
    float3 asmWorldCenter = float3(0.0, 0.0, 0.0);
    float asmWorldRadius = 0.0;
    float instScale = 1.0;

    if (instIdx < gPush.assemblyInstanceCount) {
        let assemblyInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyInstance>>(gPush.assemblyInstancesBuffer));
        let assemblies = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyDescriptor>>(gPush.assembliesBuffer));
        inst = assemblyInstances[instIdx];
        if ((inst.flags & kStreamAssemblyInstFlagVisible) != 0u &&
            inst.assemblyIndex < gPush.assemblyCount) {
            desc = assemblies[inst.assemblyIndex];
            float4 cw0 = float4(inst.currWorld0[0], inst.currWorld0[1], inst.currWorld0[2], inst.currWorld0[3]);
            float4 cw1 = float4(inst.currWorld1[0], inst.currWorld1[1], inst.currWorld1[2], inst.currWorld1[3]);
            float4 cw2 = float4(inst.currWorld2[0], inst.currWorld2[1], inst.currWorld2[2], inst.currWorld2[3]);
            float4 cw3 = float4(inst.currWorld3[0], inst.currWorld3[1], inst.currWorld3[2], inst.currWorld3[3]);
            transformSphereByBasis(cw0, cw1, cw2, cw3,
                float3(desc.boundsCenterX, desc.boundsCenterY, desc.boundsCenterZ), desc.boundsRadius,
                asmWorldCenter, asmWorldRadius);
            if (assemblySphereVisible(asmWorldCenter, asmWorldRadius, camCache)) {
                frustumVisible = true;
                if (hasHystSlot) {
                    let expBufRead = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.expandedAssembliesBuffer));
                    prevHyst = expBufRead[4u + gPush.expandedAssemblyCapacity + instIdx * 2u];
                }
                hasVoxelCoarseProxy =
                    (desc.flags & kStreamAssemblyFlagVoxelCoarseProxy) != 0u &&
                    desc.voxelClusterIndex != kStreamAssemblyInvalidIndex;
                bool hasCoarseFallback =
                    desc.basePrimitiveIndex != kStreamAssemblyInvalidIndex ||
                    hasVoxelCoarseProxy;
                instScale = max(length(cw0.xyz), max(length(cw1.xyz), length(cw2.xyz)));
                if (hasCoarseFallback && desc.coarseSwitchError > 0.0) {
                    float projPx = projectAssemblyErrorPixels(
                        asmWorldCenter, asmWorldRadius, desc.coarseSwitchError * instScale, camCache);
                    float baseLodErr = max(params.lodPixelError, 0.25);
                    bool wasWholeCoarse = (prevHyst & kAssemblyHystBitWholeCoarse) != 0u;
                    // UE6 sub-pixel voxel switch (~1.12 px enter / ~1.36 px exit hysteresis deadband)
                    // eliminates visible multi-pixel voxel popping and camera-motion boundary oscillation.
                    float wholeBase = wasWholeCoarse
                        ? min(baseLodErr * 1.22, 1.36)
                        : min(baseLodErr, 1.12);
                    float coarseThreshold = hasVoxelCoarseProxy
                        ? (wholeBase * assemblyStaggerScale(instIdx))
                        : baseLodErr;
                    if (projPx <= coarseThreshold) {
                        useCoarse = true;
                    }
                }
                if (hzbActive) {
                    bool canRecover = (!useCoarse || desc.basePrimitiveIndex != kStreamAssemblyInvalidIndex) &&
                        gPush.occludedAssembliesBuffer != 0xffffffffu &&
                        gPush.occludedAssemblyCapacity > 0u;
                    if (canRecover) {
                        float4 pw0 = float4(inst.prevWorld0[0], inst.prevWorld0[1], inst.prevWorld0[2], inst.prevWorld0[3]);
                        float4 pw1 = float4(inst.prevWorld1[0], inst.prevWorld1[1], inst.prevWorld1[2], inst.prevWorld1[3]);
                        float4 pw2 = float4(inst.prevWorld2[0], inst.prevWorld2[1], inst.prevWorld2[2], inst.prevWorld2[3]);
                        float4 pw3 = float4(inst.prevWorld3[0], inst.prevWorld3[1], inst.prevWorld3[2], inst.prevWorld3[3]);
                        float3 prevC;
                        float prevR;
                        transformSphereByBasis(pw0, pw1, pw2, pw3,
                            float3(desc.boundsCenterX, desc.boundsCenterY, desc.boundsCenterZ), desc.boundsRadius,
                            prevC, prevR);
                        float3 unionC = 0.5 * (asmWorldCenter + prevC);
                        float unionR = max(asmWorldRadius, prevR) + 0.5 * length(asmWorldCenter - prevC);
                        uint prevHzb = (params.frameIndex & 1u) ^ 1u;
                        wantOcclude = assemblySphereHzbOccluded(unionC, unionR, params.previous, bindings, prevHzb);
                    }
                }
            }
        }
    }

    // Wave-coalesced append to occludedAssembliesBuffer (1 global atomic per warp).
    bool hzbOccluded = false;
    uint waveOccCount = WaveActiveCountBits(wantOcclude);
    if (waveOccCount > 0u && gPush.occludedAssembliesBuffer != 0xffffffffu) {
        let occ = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.occludedAssembliesBuffer));
        uint waveOccBase = 0u;
        if (WaveIsFirstLane()) {
            InterlockedAdd(occ[0], waveOccCount, waveOccBase);
        }
        waveOccBase = WaveReadLaneFirst(waveOccBase);
        uint occSlot = waveOccBase + WavePrefixCountBits(wantOcclude);
        if (wantOcclude && occSlot < gPush.occludedAssemblyCapacity) {
            occ[4u + occSlot] = instIdx;
            hzbOccluded = true;
        }
    }

    bool isVisible = frustumVisible && !hzbOccluded;
    uint waveVisCount = WaveActiveCountBits(isVisible);
    uint waveCoarseCount = WaveActiveCountBits(isVisible && useCoarse);
    if ((waveVisCount | waveCoarseCount) != 0u && WaveIsFirstLane()) {
        let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamAssemblyExpandStats>>(gPush.statsBuffer));
        if (waveVisCount > 0u) { InterlockedAdd(stats[0].visibleAssemblies, waveVisCount); }
        if (waveCoarseCount > 0u) { InterlockedAdd(stats[0].coarseProxyAssemblies, waveCoarseCount); }
    }

    bool emitVoxelProxy = isVisible && useCoarse && hasVoxelCoarseProxy &&
        gPush.voxelDynamicInstancesBuffer != 0xffffffffu &&
        gPush.voxelStatsBuffer != 0xffffffffu &&
        gPush.voxelDynamicInstanceCapacity > 0u;
    bool choseUltraFar = false;

    uint waveVoxelCount = WaveActiveCountBits(emitVoxelProxy);
    if (waveVoxelCount > 0u) {
        let voxelStats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelRasterStats>>(gPush.voxelStatsBuffer));
        uint waveVoxelBase = 0u;
        if (WaveIsFirstLane()) {
            InterlockedAdd(voxelStats[0].assemblyVoxelProxies, waveVoxelCount, waveVoxelBase);
        }
        waveVoxelBase = WaveReadLaneFirst(waveVoxelBase);
        uint vSlot = waveVoxelBase + WavePrefixCountBits(emitVoxelProxy);
        if (emitVoxelProxy && vSlot < gPush.voxelDynamicInstanceCapacity) {
            uint chosenCluster = desc.voxelClusterIndex;
            if ((desc.flags & kStreamAssemblyFlagVoxelUltraFarProxy) != 0u &&
                desc.ultraFarVoxelClusterIndex < gPush.voxelClusterCount &&
                gPush.voxelClustersBuffer != 0xffffffffu) {
                let vClusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.voxelClustersBuffer));
                float ultraVoxelSize = vClusters[desc.ultraFarVoxelClusterIndex].voxelSize;
                float ultraProjPx = projectAssemblyErrorPixels(asmWorldCenter, asmWorldRadius, ultraVoxelSize * instScale, camCache);
                bool wasUltraFar = (prevHyst & kAssemblyHystBitUltraFar) != 0u;
                float ultraBase = wasUltraFar
                    ? min(max(params.lodPixelError, 0.25) * 1.10, 1.15)
                    : min(max(params.lodPixelError, 0.25) * 0.90, 0.95);
                float ultraThreshold = ultraBase * assemblyStaggerScale(instIdx ^ 0x9e3779b9u);
                if (ultraProjPx <= ultraThreshold) {
                    chosenCluster = desc.ultraFarVoxelClusterIndex;
                    choseUltraFar = true;
                }
            }
            let voxelDyn = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelInstance>>(gPush.voxelDynamicInstancesBuffer));
            StreamVoxelInstance vi = {};
            vi.clusterIndex = chosenCluster;
            vi.materialOverrideIndex = kStreamVoxelInvalidIndex;
            vi.flags = kStreamVoxelInstFlagVisible | kStreamVoxelInstFlagAssemblyProxy;
            vi.currWorld0 = inst.currWorld0;
            vi.currWorld1 = inst.currWorld1;
            vi.currWorld2 = inst.currWorld2;
            vi.currWorld3 = inst.currWorld3;
            vi.prevWorld0 = inst.prevWorld0;
            vi.prevWorld1 = inst.prevWorld1;
            vi.prevWorld2 = inst.prevWorld2;
            vi.prevWorld3 = inst.prevWorld3;
            voxelDyn[vSlot] = vi;
        }
    }

    // Update persistent whole-tree / ultra-far hysteresis state for visible instances.
    // Latching all 62 part bits while in whole-tree voxel mode ensures zooming back in steps
    // smoothly WholeVox -> PartFineVox -> Triangles instead of flashing triangles prematurely.
    if (isVisible && hasHystSlot) {
        let expBufHyst = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.expandedAssembliesBuffer));
        uint hystAddr = 4u + gPush.expandedAssemblyCapacity + instIdx * 2u;
        uint nextHyst = prevHyst & ~(kAssemblyHystBitWholeCoarse | kAssemblyHystBitUltraFar);
        if (useCoarse) {
            nextHyst |= kAssemblyHystBitWholeCoarse | (kAssemblyHystAllPartsLoMask << kAssemblyHystPartShift);
            if (choseUltraFar) { nextHyst |= kAssemblyHystBitUltraFar; }
            expBufHyst[hystAddr + 1u] = 0xffffffffu;
        }
        expBufHyst[hystAddr] = nextHyst;
    }

    // Compact only assemblies that require 64-lane base/part expansion (or non-voxel coarse base fallback).
    bool emitExpand = isVisible && (!useCoarse || (!emitVoxelProxy && desc.basePrimitiveIndex != kStreamAssemblyInvalidIndex));
    uint waveExpandCount = WaveActiveCountBits(emitExpand);
    if (waveExpandCount > 0u && gPush.expandedAssembliesBuffer != 0xffffffffu) {
        let expBuf = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.expandedAssembliesBuffer));
        uint waveExpandBase = 0u;
        if (WaveIsFirstLane()) {
            InterlockedAdd(expBuf[0], waveExpandCount, waveExpandBase);
            if (gPush.expandedAssemblyCapacity <= 65535u) {
                uint newExpCount = min(waveExpandBase + waveExpandCount, gPush.expandedAssemblyCapacity);
                InterlockedMax(expBuf[1], newExpCount);
            }
        }
        waveExpandBase = WaveReadLaneFirst(waveExpandBase);
        uint expSlot = waveExpandBase + WavePrefixCountBits(emitExpand);
        if (emitExpand && expSlot < gPush.expandedAssemblyCapacity) {
            expBuf[4u + expSlot] = instIdx | (useCoarse ? kExpandedCoarseBaseFallbackBit : 0u);
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void streamAssemblyExpandMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex)
{
    let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamAssemblyExpandStats>>(gPush.statsBuffer));
    let activeHeader = resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader>>(gPush.activeHeaderBuffer));
    let drawIndirect = resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetDrawIndirect>>(gPush.drawIndirectBuffer));
    let paramsBuf = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetParams>>(gPush.paramsBuffer));
    GPUDrivenStreamAssetParams params = paramsBuf[0];

    if (gPush.phase == 0u) {
        if (groupID.x == 0u && lane == 0u) {
            StreamAssemblyExpandStats zeroStats = (StreamAssemblyExpandStats)0;
            stats[0] = zeroStats;
            if (gPush.voxelStatsBuffer != 0xffffffffu) {
                let voxelStats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelRasterStats>>(gPush.voxelStatsBuffer));
                voxelStats[0].assemblyVoxelProxies = 0u;
            }
            if (gPush.occludedAssembliesBuffer != 0xffffffffu) {
                let occ = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.occludedAssembliesBuffer));
                occ[0] = 0u;
                occ[1] = 0u;
                occ[2] = 1u;
                occ[3] = 1u;
            }
            if (gPush.expandedAssembliesBuffer != 0xffffffffu) {
                let expBuf = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.expandedAssembliesBuffer));
                expBuf[0] = 0u;
                expBuf[1] = 0u;
                expBuf[2] = 1u;
                expBuf[3] = 1u;
            }
        }
        return;
    }

    if (gPush.phase == 5u) {
        if (gPush.expandedAssembliesBuffer != 0xffffffffu) {
            uint idx = (groupID.x + groupID.y * 65535u) * 64u + lane;
            uint clearLimit = min(gPush.assemblyInstanceCount, gPush.expandedAssemblyCapacity);
            if (idx < clearLimit) {
                let expBuf = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.expandedAssembliesBuffer));
                uint hystAddr = 4u + gPush.expandedAssemblyCapacity + idx * 2u;
                expBuf[hystAddr] = 0u;
                expBuf[hystAddr + 1u] = 0u;
            }
        }
        return;
    }

    if (gPush.phase == 4u) {
        if (groupID.x == 0u && lane == 0u && gPush.expandedAssembliesBuffer != 0xffffffffu) {
            let expBuf = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.expandedAssembliesBuffer));
            uint expCount = min(expBuf[0], gPush.expandedAssemblyCapacity);
            expBuf[1] = min(expCount, 65535u);
            expBuf[2] = expCount != 0u ? (expCount + 65534u) / 65535u : 1u;
            expBuf[3] = 1u;
        }
        return;
    }

    if (gPush.phase == 2u) {
        if (groupID.x == 0u && lane == 0u) {
            GPUDrivenStreamAssetActiveHeader header = activeHeader[0];
            uint activeCount = min(header.activeGroupCount, header.activeGroupCapacity);
            publishAssemblyDrawIndirect(
                drawIndirect,
                min(activeCount * header.maxActiveGroupClusters * kMeshletTriangleChunkCount, params.drawTaskCount));
            if (gPush.occludedAssembliesBuffer != 0xffffffffu) {
                let occ = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.occludedAssembliesBuffer));
                uint occCount = min(occ[0], gPush.occludedAssemblyCapacity);
                occ[1] = min(occCount, 65535u);
                occ[2] = occCount != 0u ? (occCount + 65534u) / 65535u : 1u;
                occ[3] = 1u;
            }
        }
        return;
    }

    bool isLateRecovery = (gPush.phase == 3u);
    bool isCompactedEarly = (!isLateRecovery && gPush.expandedAssembliesBuffer != 0xffffffffu);
    uint extraGroupFlags = isLateRecovery ? kAssemblyExpandFlagLateRecovered : 0u;

    // Phase 1 (compacted): 1 workgroup (64 lanes) per expanded StreamAssemblyInstance from Pass A.
    // Phase 3 (late): 1 workgroup per HZB-occluded assembly from Pass A (dispatched indirect).
    uint workIdx = groupID.x + groupID.y * 65535u;
    uint instIdx = workIdx;
    bool compactedCoarseFallback = false;
    if (isLateRecovery) {
        if (gPush.occludedAssembliesBuffer == 0xffffffffu) { return; }
        let occ = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.occludedAssembliesBuffer));
        uint occCount = min(occ[0], gPush.occludedAssemblyCapacity);
        if (workIdx >= occCount) { return; }
        instIdx = occ[4u + workIdx];
    } else if (isCompactedEarly) {
        let expBuf = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.expandedAssembliesBuffer));
        uint expCount = min(expBuf[0], gPush.expandedAssemblyCapacity);
        if (workIdx >= expCount) { return; }
        uint packedEntry = expBuf[4u + workIdx];
        instIdx = packedEntry & 0x7fffffffu;
        compactedCoarseFallback = (packedEntry & kExpandedCoarseBaseFallbackBit) != 0u;
    }
    if (instIdx >= gPush.assemblyInstanceCount) { return; }

    let assemblyInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyInstance>>(gPush.assemblyInstancesBuffer));
    let assemblies = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyDescriptor>>(gPush.assembliesBuffer));
    StreamAssemblyInstance inst = assemblyInstances[instIdx];

    if (lane == 0u) {
        AssemblyCameraCache camCache0 = buildAssemblyCameraCache(params.culling);
        gCamCache = camCache0;
        gAssemblyVisible = 0u;
        gUseCoarseProxy = 0u;
        gMaterialBufferHandle = 0xffffffffu;
        gPartHzbActive = 0u;
        gRasterBindings = (GPUDrivenStreamAssetRasterBindings)0;
        if (gPush.rasterBindingsBuffer != 0xffffffffu) {
            let rbInit = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(gPush.rasterBindingsBuffer));
            GPUDrivenStreamAssetRasterBindings bindings = rbInit[0];
            gMaterialBufferHandle = bindings.materialBuffer;
            if (!isLateRecovery && (bindings.cullingFlags & kCullInstanceHZB) != 0u &&
                bindings.hzbMipCount > 0u && bindings.hzbValid != 0u) {
                gRasterBindings = bindings;
                gPartHzbActive = 1u;
            }
        }
        if (isCompactedEarly) {
            // Pass A already completed Tier-1 frustum/HZB culling and coarse voxel emission.
            gAssemblyVisible = 1u;
            gUseCoarseProxy = compactedCoarseFallback ? 1u : 0u;
        } else if ((inst.flags & kStreamAssemblyInstFlagVisible) != 0u &&
            inst.assemblyIndex < gPush.assemblyCount) {
            StreamAssemblyDescriptor desc = assemblies[inst.assemblyIndex];
            float4 cw0 = float4(inst.currWorld0[0], inst.currWorld0[1], inst.currWorld0[2], inst.currWorld0[3]);
            float4 cw1 = float4(inst.currWorld1[0], inst.currWorld1[1], inst.currWorld1[2], inst.currWorld1[3]);
            float4 cw2 = float4(inst.currWorld2[0], inst.currWorld2[1], inst.currWorld2[2], inst.currWorld2[3]);
            float4 cw3 = float4(inst.currWorld3[0], inst.currWorld3[1], inst.currWorld3[2], inst.currWorld3[3]);
            float3 asmWorldCenter;
            float asmWorldRadius;
            transformSphereByBasis(cw0, cw1, cw2, cw3,
                float3(desc.boundsCenterX, desc.boundsCenterY, desc.boundsCenterZ), desc.boundsRadius,
                asmWorldCenter, asmWorldRadius);
            if (isLateRecovery || assemblySphereVisible(asmWorldCenter, asmWorldRadius, camCache0)) {
                bool useCoarse = false;
                bool hasVoxelCoarseProxy =
                    (desc.flags & kStreamAssemblyFlagVoxelCoarseProxy) != 0u &&
                    desc.voxelClusterIndex != kStreamAssemblyInvalidIndex;
                bool hasCoarseFallback =
                    desc.basePrimitiveIndex != kStreamAssemblyInvalidIndex ||
                    hasVoxelCoarseProxy;
                if (hasCoarseFallback && desc.coarseSwitchError > 0.0) {
                    float scale = max(length(cw0.xyz), max(length(cw1.xyz), length(cw2.xyz)));
                    float projPx = projectAssemblyErrorPixels(
                        asmWorldCenter, asmWorldRadius, desc.coarseSwitchError * scale, camCache0);
                    float baseLodErr = max(params.lodPixelError, 0.25);
                    float coarseThreshold = hasVoxelCoarseProxy
                        ? (min(baseLodErr, 1.12) * assemblyStaggerScale(instIdx))
                        : baseLodErr;
                    if (projPx <= coarseThreshold) {
                        useCoarse = true;
                    }
                }

                bool hzbOccluded = false;
                if (gPush.rasterBindingsBuffer != 0xffffffffu) {
                    let rbBuf = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(gPush.rasterBindingsBuffer));
                    GPUDrivenStreamAssetRasterBindings bindings = rbBuf[0];
                    bool hzbActive = (bindings.cullingFlags & kCullInstanceHZB) != 0u &&
                        bindings.hzbMipCount > 0u && (isLateRecovery || bindings.hzbValid != 0u);
                    if (hzbActive && !isLateRecovery) {
                        gRasterBindings = bindings;
                        gPartHzbActive = 1u;
                    }
                    if (hzbActive) {
                        uint currentHzb = params.frameIndex & 1u;
                        if (!isLateRecovery) {
                            // Only Early HZB-cull assemblies that can be recovered in Phase 3 without pop-in.
                            bool canRecover = (!useCoarse || desc.basePrimitiveIndex != kStreamAssemblyInvalidIndex) &&
                                gPush.occludedAssembliesBuffer != 0xffffffffu &&
                                gPush.occludedAssemblyCapacity > 0u;
                            if (canRecover) {
                                float4 pw0 = float4(inst.prevWorld0[0], inst.prevWorld0[1], inst.prevWorld0[2], inst.prevWorld0[3]);
                                float4 pw1 = float4(inst.prevWorld1[0], inst.prevWorld1[1], inst.prevWorld1[2], inst.prevWorld1[3]);
                                float4 pw2 = float4(inst.prevWorld2[0], inst.prevWorld2[1], inst.prevWorld2[2], inst.prevWorld2[3]);
                                float4 pw3 = float4(inst.prevWorld3[0], inst.prevWorld3[1], inst.prevWorld3[2], inst.prevWorld3[3]);
                                float3 prevC;
                                float prevR;
                                transformSphereByBasis(pw0, pw1, pw2, pw3,
                                    float3(desc.boundsCenterX, desc.boundsCenterY, desc.boundsCenterZ), desc.boundsRadius,
                                    prevC, prevR);
                                float3 unionC = 0.5 * (asmWorldCenter + prevC);
                                float unionR = max(asmWorldRadius, prevR) + 0.5 * length(asmWorldCenter - prevC);
                                if (assemblySphereHzbOccluded(unionC, unionR, params.previous, bindings, currentHzb ^ 1u)) {
                                    let occ = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.occludedAssembliesBuffer));
                                    uint slot = 0u;
                                    InterlockedAdd(occ[0], 1u, slot);
                                    if (slot < gPush.occludedAssemblyCapacity) {
                                        occ[4u + slot] = instIdx;
                                        hzbOccluded = true;
                                    }
                                }
                            }
                        } else {
                            hzbOccluded = assemblySphereHzbOccluded(
                                asmWorldCenter, asmWorldRadius, params.culling, bindings, currentHzb);
                        }
                    }
                }

                if (!hzbOccluded) {
                    gAssemblyVisible = 1u;
                    InterlockedAdd(stats[0].visibleAssemblies, 1u);
                    if (useCoarse) {
                        gUseCoarseProxy = 1u;
                        InterlockedAdd(stats[0].coarseProxyAssemblies, 1u);
                    }
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gAssemblyVisible == 0u) { return; }
    AssemblyCameraCache camCache = gCamCache;

    StreamAssemblyDescriptor desc = assemblies[inst.assemblyIndex];
    let primitives = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetPrimitive>>(gPush.primitivesBuffer));
    let groups = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetGroup>>(gPush.groupsBuffer));
    let pageTable = resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry>>(gPush.pageTableBuffer));
    let activeGroups = resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup>>(gPush.activeGroupsBuffer));
    let runtimeTransforms = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamAssemblyRuntimeTransform>>(gPush.runtimeTransformsBuffer));

    float4 instCurrW0 = float4(inst.currWorld0[0], inst.currWorld0[1], inst.currWorld0[2], inst.currWorld0[3]);
    float4 instCurrW1 = float4(inst.currWorld1[0], inst.currWorld1[1], inst.currWorld1[2], inst.currWorld1[3]);
    float4 instCurrW2 = float4(inst.currWorld2[0], inst.currWorld2[1], inst.currWorld2[2], inst.currWorld2[3]);
    float4 instCurrW3 = float4(inst.currWorld3[0], inst.currWorld3[1], inst.currWorld3[2], inst.currWorld3[3]);
    float4 instPrevW0 = float4(inst.prevWorld0[0], inst.prevWorld0[1], inst.prevWorld0[2], inst.prevWorld0[3]);
    float4 instPrevW1 = float4(inst.prevWorld1[0], inst.prevWorld1[1], inst.prevWorld1[2], inst.prevWorld1[3]);
    float4 instPrevW2 = float4(inst.prevWorld2[0], inst.prevWorld2[1], inst.prevWorld2[2], inst.prevWorld2[3]);
    float4 instPrevW3 = float4(inst.prevWorld3[0], inst.prevWorld3[1], inst.prevWorld3[2], inst.prevWorld3[3]);

    if (gUseCoarseProxy != 0u) {
        if (lane == 0u) {
            bool useVoxelProxy =
                !isLateRecovery &&
                (desc.flags & kStreamAssemblyFlagVoxelCoarseProxy) != 0u &&
                desc.voxelClusterIndex != kStreamAssemblyInvalidIndex &&
                gPush.voxelDynamicInstancesBuffer != 0xffffffffu &&
                gPush.voxelStatsBuffer != 0xffffffffu &&
                gPush.voxelDynamicInstanceCapacity > 0u;
            if (useVoxelProxy) {
                let voxelStats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelRasterStats>>(gPush.voxelStatsBuffer));
                uint vSlot = 0u;
                InterlockedAdd(voxelStats[0].assemblyVoxelProxies, 1u, vSlot);
                if (vSlot < gPush.voxelDynamicInstanceCapacity) {
                    uint chosenCluster = desc.voxelClusterIndex;
                    if ((desc.flags & kStreamAssemblyFlagVoxelUltraFarProxy) != 0u &&
                        desc.ultraFarVoxelClusterIndex < gPush.voxelClusterCount &&
                        gPush.voxelClustersBuffer != 0xffffffffu) {
                        let vClusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.voxelClustersBuffer));
                        float ultraVoxelSize = vClusters[desc.ultraFarVoxelClusterIndex].voxelSize;
                        float3 asmWorldC;
                        float asmWorldR;
                        transformSphereByBasis(instCurrW0, instCurrW1, instCurrW2, instCurrW3,
                            float3(desc.boundsCenterX, desc.boundsCenterY, desc.boundsCenterZ), desc.boundsRadius,
                            asmWorldC, asmWorldR);
                        float scale = max(length(instCurrW0.xyz), max(length(instCurrW1.xyz), length(instCurrW2.xyz)));
                        float ultraProjPx = projectAssemblyErrorPixels(asmWorldC, asmWorldR, ultraVoxelSize * scale, camCache);
                        float ultraThreshold = min(max(params.lodPixelError, 0.25) * 0.90, 0.95) *
                            assemblyStaggerScale(instIdx ^ 0x9e3779b9u);
                        if (ultraProjPx <= ultraThreshold) {
                            chosenCluster = desc.ultraFarVoxelClusterIndex;
                        }
                    }
                    let voxelDyn = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelInstance>>(gPush.voxelDynamicInstancesBuffer));
                    StreamVoxelInstance vi = {};
                    vi.clusterIndex = chosenCluster;
                    // Preserve per-voxel baked materials (e.g. Bark trunk + Foliage crown) instead of overriding with baseMaterialIndex.
                    vi.materialOverrideIndex = kStreamVoxelInvalidIndex;
                    vi.flags = kStreamVoxelInstFlagVisible | kStreamVoxelInstFlagAssemblyProxy;
                    vi.currWorld0 = inst.currWorld0;
                    vi.currWorld1 = inst.currWorld1;
                    vi.currWorld2 = inst.currWorld2;
                    vi.currWorld3 = inst.currWorld3;
                    vi.prevWorld0 = inst.prevWorld0;
                    vi.prevWorld1 = inst.prevWorld1;
                    vi.prevWorld2 = inst.prevWorld2;
                    vi.prevWorld3 = inst.prevWorld3;
                    voxelDyn[vSlot] = vi;
                }
            } else if (desc.basePrimitiveIndex != kStreamAssemblyInvalidIndex) {
                uint coarseEmitted = 0u;
                uint coarseMaxClusters = 0u;
                emitPrimitiveGroupsForAssembly(
                    desc.basePrimitiveIndex, true, desc.baseMaterialIndex,
                    inst.templateInstanceIndex, inst.templateGpuSceneInstanceIndex, extraGroupFlags,
                    instCurrW0, instCurrW1, instCurrW2, instCurrW3,
                    instPrevW0, instPrevW1, instPrevW2, instPrevW3,
                    primitives, groups, pageTable, activeGroups, activeHeader,
                    runtimeTransforms, stats, params, camCache, coarseEmitted, coarseMaxClusters);
                if (coarseEmitted > 0u) { InterlockedAdd(stats[0].emittedGroups, coarseEmitted); }
                if (coarseMaxClusters > activeHeader[0].maxActiveGroupClusters) {
                    InterlockedMax(activeHeader[0].maxActiveGroupClusters, coarseMaxClusters);
                }
            }
        }
        return;
    }

    uint laneMaxClusters = 0u;
    uint laneExpandedParts = 0u;
    uint laneCulledParts = 0u;
    uint laneEmittedGroups = 0u;

    // Optional persistent base mesh (e.g. tree trunk) emitted cooperatively across all 64 lanes.
    if (desc.basePrimitiveIndex != kStreamAssemblyInvalidIndex &&
        (desc.flags & kStreamAssemblyFlagKeepBaseWhenExpanded) != 0u) {
        emitPrimitiveCooperativeForAssembly(
            lane, desc.basePrimitiveIndex, desc.baseMaterialIndex,
            inst.templateInstanceIndex, inst.templateGpuSceneInstanceIndex, extraGroupFlags,
            instCurrW0, instCurrW1, instCurrW2, instCurrW3,
            instPrevW0, instPrevW1, instPrevW2, instPrevW3,
            primitives, groups, pageTable, activeGroups, activeHeader,
            runtimeTransforms, stats, params, camCache, laneEmittedGroups, laneMaxClusters);
    }

    let parts = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyPartPlacement>>(gPush.partsBuffer));
    bool hasPartHyst = !isLateRecovery && gPush.expandedAssembliesBuffer != 0xffffffffu &&
        instIdx < gPush.expandedAssemblyCapacity;
    if (lane == 0u) {
        uint prevWord0 = 0u;
        uint prevWord1 = 0u;
        if (hasPartHyst) {
            let expBufRead = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.expandedAssembliesBuffer));
            uint hystAddr = 4u + gPush.expandedAssemblyCapacity + instIdx * 2u;
            prevWord0 = expBufRead[hystAddr];
            prevWord1 = expBufRead[hystAddr + 1u];
        }
        gPrevPartVoxelMaskLo = (prevWord0 >> kAssemblyHystPartShift) & kAssemblyHystAllPartsLoMask;
        gPrevPartVoxelMaskHi = prevWord1;
        gNewPartVoxelMaskLo = gPrevPartVoxelMaskLo;
        gNewPartVoxelMaskHi = gPrevPartVoxelMaskHi;
    }
    GroupMemoryBarrierWithGroupSync();
    uint prevPartVoxelMaskLo = gPrevPartVoxelMaskLo;
    uint prevPartVoxelMaskHi = gPrevPartVoxelMaskHi;
    uint lanePartSetBitsLo = 0u;
    uint lanePartClrBitsLo = 0u;
    uint lanePartSetBitsHi = 0u;
    uint lanePartClrBitsHi = 0u;

    // Process parts in workgroup-uniform 64-part chunks:
    // - Small parts (< 16 groups) emit directly on their lane;
    // - Heavy canopy parts (>= 16 groups, e.g. 100-161 groups in Forest) enqueue into 256 B LDS
    //   and expand cooperatively across ALL 64 lanes (eliminates 80% idle lanes + 161-step serial chains!).
    for (uint partBase = 0u; partBase < desc.partCount; partBase += 64u) {
        if (lane == 0u) { gCoopPartCount = 0u; }
        GroupMemoryBarrierWithGroupSync();

        uint localPart = partBase + lane;
        uint partIdx = desc.partOffset + localPart;
        if (localPart < desc.partCount && partIdx < gPush.partCount) {
            StreamAssemblyPartPlacement part = parts[partIdx];

            StreamAssemblyAffine3x4 currLocal = evaluateStreamAssemblyPartTransform(
                part, inst, gPush.skinBonesBuffer, gPush.skinBoneCount,
                gPush.boneInfluencesBuffer, gPush.boneInfluenceCount, false);
            float4 partCurrW0, partCurrW1, partCurrW2, partCurrW3;
            composeAssemblyWorldBasis(
                instCurrW0, instCurrW1, instCurrW2, instCurrW3, currLocal,
                partCurrW0, partCurrW1, partCurrW2, partCurrW3);

            // Tier-2 Per-Part Frustum Culling in composed world space.
            float3 partWorldCenter;
            float partWorldRadius;
            transformSphereByBasis(partCurrW0, partCurrW1, partCurrW2, partCurrW3,
                float3(part.boundsCenterX, part.boundsCenterY, part.boundsCenterZ), part.boundsRadius,
                partWorldCenter, partWorldRadius);
            bool partVisible = assemblySphereVisible(partWorldCenter, partWorldRadius, camCache);
            if (!partVisible) {
                ++laneCulledParts;
            } else {
                StreamAssemblyAffine3x4 prevLocal = evaluateStreamAssemblyPartTransform(
                    part, inst, gPush.skinBonesBuffer, gPush.skinBoneCount,
                    gPush.boneInfluencesBuffer, gPush.boneInfluenceCount, true);
                float4 partPrevW0, partPrevW1, partPrevW2, partPrevW3;
                composeAssemblyWorldBasis(
                    instPrevW0, instPrevW1, instPrevW2, instPrevW3, prevLocal,
                    partPrevW0, partPrevW1, partPrevW2, partPrevW3);

                bool handledAsPartVoxel = false;
                if (!isLateRecovery &&
                    (part.flags & kStreamAssemblyPartFlagVoxelProxy) != 0u &&
                    part.voxelClusterIndex < gPush.voxelClusterCount &&
                    gPush.voxelClustersBuffer != 0xffffffffu &&
                    gPush.voxelDynamicInstancesBuffer != 0xffffffffu &&
                    gPush.voxelStatsBuffer != 0xffffffffu &&
                    gPush.voxelDynamicInstanceCapacity > 0u) {
                    let vClusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.voxelClustersBuffer));
                    float partVoxelSize = vClusters[part.voxelClusterIndex].voxelSize;
                    float partScale = max(length(partCurrW0.xyz), max(length(partCurrW1.xyz), length(partCurrW2.xyz)));
                    float partProjPx = projectAssemblyErrorPixels(
                        partWorldCenter, partWorldRadius, partVoxelSize * partScale, camCache);
                    float baseLodErr = max(params.lodPixelError, 0.25);
                    bool wasPartVoxel = (localPart < kAssemblyHystLowParts)
                        ? (((prevPartVoxelMaskLo >> localPart) & 1u) != 0u)
                        : ((localPart < kAssemblyHystMaxParts) &&
                           (((prevPartVoxelMaskHi >> (localPart - kAssemblyHystLowParts)) & 1u) != 0u));
                    float partBaseThresh = wasPartVoxel
                        ? min(baseLodErr * 1.22, 1.40)
                        : min(baseLodErr, 1.15);
                    float partThreshold = partBaseThresh * assemblyStaggerScale(instIdx * 131u + localPart);
                    if (partProjPx <= partThreshold) {
                        if (localPart < kAssemblyHystLowParts) {
                            lanePartSetBitsLo |= (1u << localPart);
                        } else if (localPart < kAssemblyHystMaxParts) {
                            lanePartSetBitsHi |= (1u << (localPart - kAssemblyHystLowParts));
                        }
                        bool partHzbCulled = false;
                        if (gPartHzbActive != 0u) {
                            float3 partPrevCenter;
                            float partPrevRadius;
                            transformSphereByBasis(partPrevW0, partPrevW1, partPrevW2, partPrevW3,
                                float3(part.boundsCenterX, part.boundsCenterY, part.boundsCenterZ), part.boundsRadius,
                                partPrevCenter, partPrevRadius);
                            float3 unionC = 0.5 * (partWorldCenter + partPrevCenter);
                            float unionR = max(partWorldRadius, partPrevRadius) + 0.5 * length(partWorldCenter - partPrevCenter);
                            uint prevHzb = (params.frameIndex & 1u) ^ 1u;
                            partHzbCulled = assemblySphereHzbOccluded(unionC, unionR, params.previous, gRasterBindings, prevHzb);
                        }
                        if (partHzbCulled) {
                            ++laneCulledParts;
                            handledAsPartVoxel = true;
                        } else {
                            let voxelStats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelRasterStats>>(gPush.voxelStatsBuffer));
                            uint waveVoxCount = WaveActiveCountBits(true);
                            uint waveVoxBase = 0u;
                            if (WaveIsFirstLane()) {
                                InterlockedAdd(voxelStats[0].assemblyVoxelProxies, waveVoxCount, waveVoxBase);
                            }
                            uint vSlot = WaveReadLaneFirst(waveVoxBase) + WavePrefixCountBits(true);
                            if (vSlot < gPush.voxelDynamicInstanceCapacity) {
                                let voxelDyn = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelInstance>>(gPush.voxelDynamicInstancesBuffer));
                                StreamVoxelInstance vi = {};
                                vi.clusterIndex = part.voxelClusterIndex;
                                vi.materialOverrideIndex = part.materialOverrideIndex;
                                vi.flags = kStreamVoxelInstFlagVisible | kStreamVoxelInstFlagAssemblyProxy;
                                vi.currWorld0 = float[4](partCurrW0.x, partCurrW0.y, partCurrW0.z, partCurrW0.w);
                                vi.currWorld1 = float[4](partCurrW1.x, partCurrW1.y, partCurrW1.z, partCurrW1.w);
                                vi.currWorld2 = float[4](partCurrW2.x, partCurrW2.y, partCurrW2.z, partCurrW2.w);
                                vi.currWorld3 = float[4](partCurrW3.x, partCurrW3.y, partCurrW3.z, partCurrW3.w);
                                vi.prevWorld0 = float[4](partPrevW0.x, partPrevW0.y, partPrevW0.z, partPrevW0.w);
                                vi.prevWorld1 = float[4](partPrevW1.x, partPrevW1.y, partPrevW1.z, partPrevW1.w);
                                vi.prevWorld2 = float[4](partPrevW2.x, partPrevW2.y, partPrevW2.z, partPrevW2.w);
                                vi.prevWorld3 = float[4](partPrevW3.x, partPrevW3.y, partPrevW3.z, partPrevW3.w);
                                voxelDyn[vSlot] = vi;
                                ++laneExpandedParts;
                                handledAsPartVoxel = true;
                            }
                        }
                    } else if (localPart < kAssemblyHystLowParts) {
                        lanePartClrBitsLo |= (1u << localPart);
                    } else if (localPart < kAssemblyHystMaxParts) {
                        lanePartClrBitsHi |= (1u << (localPart - kAssemblyHystLowParts));
                    }
                }

                if (!handledAsPartVoxel) {
                    ++laneExpandedParts;
                    bool enqueueCoop = false;
                    if (part.partPrimitiveIndex < params.scenePrimitiveCount) {
                        enqueueCoop = (primitives[part.partPrimitiveIndex].groupCount >= 16u);
                    }
                    if (enqueueCoop) {
                        uint slot = 0u;
                        InterlockedAdd(gCoopPartCount, 1u, slot);
                        if (slot < 64u) { gCoopPartLocalIdx[slot] = localPart; }
                    } else {
                        emitPrimitiveGroupsForAssembly(
                            part.partPrimitiveIndex, false, part.materialOverrideIndex,
                            inst.templateInstanceIndex, inst.templateGpuSceneInstanceIndex, extraGroupFlags,
                            partCurrW0, partCurrW1, partCurrW2, partCurrW3,
                            partPrevW0, partPrevW1, partPrevW2, partPrevW3,
                            primitives, groups, pageTable, activeGroups, activeHeader,
                            runtimeTransforms, stats, params, camCache, laneEmittedGroups, laneMaxClusters);
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        uint coopCount = min(gCoopPartCount, 64u);
        for (uint cp = 0u; cp < coopCount; ++cp) {
            if (lane == 0u) {
                StreamAssemblyPartPlacement cPart = parts[desc.partOffset + gCoopPartLocalIdx[cp]];
                StreamAssemblyAffine3x4 cCurrLocal = evaluateStreamAssemblyPartTransform(
                    cPart, inst, gPush.skinBonesBuffer, gPush.skinBoneCount,
                    gPush.boneInfluencesBuffer, gPush.boneInfluenceCount, false);
                StreamAssemblyAffine3x4 cPrevLocal = evaluateStreamAssemblyPartTransform(
                    cPart, inst, gPush.skinBonesBuffer, gPush.skinBoneCount,
                    gPush.boneInfluencesBuffer, gPush.boneInfluenceCount, true);
                float4 cw0, cw1, cw2, cw3, pw0, pw1, pw2, pw3;
                composeAssemblyWorldBasis(instCurrW0, instCurrW1, instCurrW2, instCurrW3, cCurrLocal, cw0, cw1, cw2, cw3);
                composeAssemblyWorldBasis(instPrevW0, instPrevW1, instPrevW2, instPrevW3, cPrevLocal, pw0, pw1, pw2, pw3);
                gCoopPrimIndex = cPart.partPrimitiveIndex;
                gCoopMatOverride = cPart.materialOverrideIndex;
                gCoopCurrW0 = cw0; gCoopCurrW1 = cw1; gCoopCurrW2 = cw2; gCoopCurrW3 = cw3;
                gCoopPrevW0 = pw0; gCoopPrevW1 = pw1; gCoopPrevW2 = pw2; gCoopPrevW3 = pw3;
            }
            GroupMemoryBarrierWithGroupSync();
            emitPrimitiveCooperativeForAssembly(
                lane, gCoopPrimIndex, gCoopMatOverride,
                inst.templateInstanceIndex, inst.templateGpuSceneInstanceIndex, extraGroupFlags,
                gCoopCurrW0, gCoopCurrW1, gCoopCurrW2, gCoopCurrW3,
                gCoopPrevW0, gCoopPrevW1, gCoopPrevW2, gCoopPrevW3,
                primitives, groups, pageTable, activeGroups, activeHeader,
                runtimeTransforms, stats, params, camCache, laneEmittedGroups, laneMaxClusters);
        }
    }

    // Persist updated 62-part fine-voxel hysteresis bits across the 64-lane workgroup.
    if (hasPartHyst) {
        uint waveSetLo = WaveActiveBitOr(lanePartSetBitsLo);
        uint waveClrLo = WaveActiveBitOr(lanePartClrBitsLo);
        uint waveSetHi = WaveActiveBitOr(lanePartSetBitsHi);
        uint waveClrHi = WaveActiveBitOr(lanePartClrBitsHi);
        if (WaveIsFirstLane()) {
            if (waveSetLo != 0u) { InterlockedOr(gNewPartVoxelMaskLo, waveSetLo); }
            if (waveClrLo != 0u) { InterlockedAnd(gNewPartVoxelMaskLo, ~waveClrLo); }
            if (waveSetHi != 0u) { InterlockedOr(gNewPartVoxelMaskHi, waveSetHi); }
            if (waveClrHi != 0u) { InterlockedAnd(gNewPartVoxelMaskHi, ~waveClrHi); }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u && (gNewPartVoxelMaskLo != prevPartVoxelMaskLo || gNewPartVoxelMaskHi != prevPartVoxelMaskHi)) {
            let expBufWrite = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.expandedAssembliesBuffer));
            uint hystAddr = 4u + gPush.expandedAssemblyCapacity + instIdx * 2u;
            if (gNewPartVoxelMaskLo != prevPartVoxelMaskLo) {
                uint baseFlags = expBufWrite[hystAddr] & (kAssemblyHystBitWholeCoarse | kAssemblyHystBitUltraFar);
                expBufWrite[hystAddr] =
                    baseFlags | ((gNewPartVoxelMaskLo & kAssemblyHystAllPartsLoMask) << kAssemblyHystPartShift);
            }
            if (gNewPartVoxelMaskHi != prevPartVoxelMaskHi) {
                expBufWrite[hystAddr + 1u] = gNewPartVoxelMaskHi;
            }
        }
    }

    // Flush per-warp stats and maxActiveGroupClusters ONCE per 32 lanes (cuts hot cache-line atomics 32x-128x).
    uint waveExpanded = WaveActiveSum(laneExpandedParts);
    uint waveCulled = WaveActiveSum(laneCulledParts);
    uint waveEmitted = WaveActiveSum(laneEmittedGroups);
    uint waveMaxClusters = WaveActiveMax(laneMaxClusters);
    if (WaveIsFirstLane()) {
        if (waveExpanded > 0u) { InterlockedAdd(stats[0].expandedParts, waveExpanded); }
        if (waveCulled > 0u) { InterlockedAdd(stats[0].culledParts, waveCulled); }
        if (waveEmitted > 0u) { InterlockedAdd(stats[0].emittedGroups, waveEmitted); }
        if (waveMaxClusters > activeHeader[0].maxActiveGroupClusters) {
            InterlockedMax(activeHeader[0].maxActiveGroupClusters, waveMaxClusters);
        }
    }
}
