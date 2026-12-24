#language slang 2026
module StreamAssemblyExpand;

import ShaderCore;
import GPUDriven;
import Features.GPUDriven.GPUDrivenStreamAsset;
using Metallic;
using Metallic.GPUDriven;

[[vk::push_constant]] ConstantBuffer<StreamAssemblyExpandPush> gPush;

groupshared uint gAssemblyVisible;
groupshared uint gUseCoarseProxy;
groupshared uint gBaseTransformSlot;
groupshared uint gBaseEmitted;
groupshared uint gBaseMissing;
groupshared uint gBaseSelected;
groupshared uint gBaseCutBits[32];

// Conservative view-frustum sphere test matching GPUDrivenStreamAsset camera parameters.
bool assemblySphereVisible(float3 centerWorld, float radiusWorld, GPUDrivenStreamAssetParams params)
{
    if (radiusWorld <= 0.0 || !all(isfinite(centerWorld))) { return true; }
    ViewCameraConstants cam = params.culling;
    float3 forward = safeNormalize(cam.center.xyz - cam.eye.xyz, float3(0.0, 0.0, -1.0));
    float3 cameraUp = safeNormalize(cam.upProjection.xyz, float3(0.0, 1.0, 0.0));
    float3 right = safeNormalize(cross(forward, cameraUp), float3(1.0, 0.0, 0.0));
    float3 up = safeNormalize(cross(right, forward), float3(0.0, 1.0, 0.0));

    float3 rel = centerWorld - cam.eye.xyz;
    float vz = dot(rel, forward);
    float zNear = max(cam.clipOrtho.x, 0.0001);
    float zFar = max(cam.clipOrtho.y, zNear + 0.0001);
    if (vz + radiusWorld < zNear || vz - radiusWorld > zFar) { return false; }

    float vx = dot(rel, right);
    float vy = dot(rel, up);
    float aspect = max(cam.viewport.x, 0.001);
    if (cam.upProjection.w > 0.5) {
        float halfH = max(cam.clipOrtho.z * 0.5, 0.0001);
        float halfW = halfH * aspect;
        return abs(vx) <= halfW + radiusWorld && abs(vy) <= halfH + radiusWorld;
    }

    float halfFov = clamp(cam.viewport.w, 0.017453292, 3.12413936) * 0.5;
    float sinY = sin(halfFov);
    float cosY = cos(halfFov);
    float tanY = sinY / max(cosY, 1e-5);
    float tanX = tanY * aspect;
    float invLenX = rsqrt(1.0 + tanX * tanX);
    float sinX = tanX * invLenX;
    float cosX = invLenX;

    // Conservative frustum side planes (expanded by sphere radius).
    if (abs(vx) * cosX - vz * sinX > radiusWorld) { return false; }
    if (abs(vy) * cosY - vz * sinY > radiusWorld) { return false; }
    return true;
}

// Projects a world-space geometric error onto screen pixels for coarse-proxy LOD switching.
float projectAssemblyErrorPixels(float3 centerWorld, float radiusWorld, float worldError, GPUDrivenStreamAssetParams params)
{
    if (worldError <= 0.0) { return 1e9; }
    ViewCameraConstants cam = params.culling;
    float viewportH = max(cam.viewport.z, 1.0);
    if (cam.upProjection.w > 0.5) {
        float orthoH = max(cam.clipOrtho.z, 0.0001);
        return (worldError / orthoH) * viewportH;
    }
    float dist = max(length(centerWorld - cam.eye.xyz) - radiusWorld, max(cam.clipOrtho.x, 0.05));
    float halfFov = clamp(cam.viewport.w, 0.017453292, 3.12413936) * 0.5;
    float pixelScale = viewportH / (2.0 * max(tan(halfFov), 1e-4));
    return (worldError / dist) * pixelScale;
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
    GPUDrivenStreamAssetParams params)
{
    bool selfOk = (src.lodLevel == 0u);
    if (!selfOk) {
        float3 gc; float gr;
        transformSphereByBasis(currW0, currW1, currW2, currW3,
            float3(src.boundsCenterX, src.boundsCenterY, src.boundsCenterZ), src.boundsRadius, gc, gr);
        selfOk = projectAssemblyErrorPixels(gc, gr, src.maxQuadricError * partScale, params) <= lodThreshold;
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
            if (projectAssemblyErrorPixels(pc, pr, pg.maxQuadricError * partScale, params) > lodThreshold) {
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
    uint allocated = 0u;
    InterlockedAdd(stats[0].transformCount, 1u, allocated);
    if (allocated < gPush.runtimeTransformCapacity) {
        StreamAssemblyRuntimeTransform rt;
        rt.prevWorld0 = float[4](prevW0.x, prevW0.y, prevW0.z, prevW0.w);
        rt.prevWorld1 = float[4](prevW1.x, prevW1.y, prevW1.z, prevW1.w);
        rt.prevWorld2 = float[4](prevW2.x, prevW2.y, prevW2.z, prevW2.w);
        rt.prevWorld3 = float[4](prevW3.x, prevW3.y, prevW3.z, prevW3.w);
        runtimeTransforms[allocated] = rt;
        return allocated;
    }
    InterlockedAdd(stats[0].overflowTransforms, 1u);
    return kStreamAssemblyInvalidIndex;
}

bool emitSingleAssemblyActiveGroup(
    GPUDrivenStreamAssetGroup src,
    GPUDrivenStreamAssetPageTableEntry pte,
    uint primitiveIndex,
    uint effectiveMat,
    uint templateInstanceIndex,
    uint templateGpuSceneInstanceIndex,
    uint tSlot,
    float4 currW0, float4 currW1, float4 currW2, float4 currW3,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader> activeHeader,
    RWStructuredBuffer<StreamAssemblyExpandStats> stats)
{
    uint agSlot = 0u;
    InterlockedAdd(activeHeader[0].activeGroupCount, 1u, agSlot);
    if (agSlot >= activeHeader[0].activeGroupCapacity) {
        InterlockedAdd(stats[0].overflowGroups, 1u);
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
    ag.flags = kActiveGroupResident | kStreamAssemblyGroupFlagPart;
    ag.instanceIndex = templateInstanceIndex;
    ag.gpuSceneInstanceIndex = templateGpuSceneInstanceIndex;
    ag.padding1 = tSlot;
    ag.padding2 = 0u;
    ag.world0 = currW0;
    ag.world1 = currW1;
    ag.world2 = currW2;
    ag.world3 = currW3;
    activeGroups[agSlot] = ag;
    InterlockedMax(activeHeader[0].maxActiveGroupClusters, src.clusterCount);
    return true;
}

// Single-pass per-part emission with O(1) DAG detection, automatic page-load demand,
// and complete terminal-cut fallback when coarseProxy is requested or pages are still streaming in.
void emitPrimitiveGroupsForAssembly(
    uint primitiveIndex,
    bool coarseFallbackOnly,
    uint materialOverride,
    uint templateInstanceIndex,
    uint templateGpuSceneInstanceIndex,
    float4 currW0, float4 currW1, float4 currW2, float4 currW3,
    float4 prevW0, float4 prevW1, float4 prevW2, float4 prevW3,
    StructuredBuffer<GPUDrivenStreamAssetPrimitive> primitives,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader> activeHeader,
    RWStructuredBuffer<StreamAssemblyRuntimeTransform> runtimeTransforms,
    RWStructuredBuffer<StreamAssemblyExpandStats> stats,
    GPUDrivenStreamAssetParams params)
{
    if (primitiveIndex >= params.scenePrimitiveCount) { return; }
    GPUDrivenStreamAssetPrimitive prim = primitives[primitiveIndex];
    if (prim.groupCount == 0u || prim.groupOffset >= params.sceneGroupCount) { return; }
    uint effectiveMat = materialOverride != kStreamAssemblyInvalidIndex
        ? materialOverride
        : prim.materialIndex;

    uint tSlot = allocateAssemblyTransformSlot(prevW0, prevW1, prevW2, prevW3, runtimeTransforms, stats);
    uint emittedHere = 0u;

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
                        partScale, lodThreshold, groups, topology, params)) {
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
                        if (emitSingleAssemblyActiveGroup(src, pte, primitiveIndex, effectiveMat,
                                templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot,
                                currW0, currW1, currW2, currW3, activeGroups, activeHeader, stats)) {
                            ++emittedHere;
                        }
                    }
                }
                for (uint i = 128u; i < prim.groupCount; ++i) {
                    uint gIdx = prim.groupOffset + i;
                    if (gIdx >= params.sceneGroupCount) { break; }
                    GPUDrivenStreamAssetGroup src = groups[gIdx];
                    if (src.clusterCount == 0u || src.pageIndex >= params.scenePageCount) { continue; }
                    if (!isGroupOnAssemblyDagCut(src, currW0, currW1, currW2, currW3,
                            partScale, lodThreshold, groups, topology, params)) {
                        continue;
                    }
                    GPUDrivenStreamAssetPageTableEntry pte = pageTable[src.pageIndex];
                    if (emitSingleAssemblyActiveGroup(src, pte, primitiveIndex, effectiveMat,
                            templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot,
                            currW0, currW1, currW2, currW3, activeGroups, activeHeader, stats)) {
                        ++emittedHere;
                    }
                }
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
                for (uint i = 0u; i < prim.groupCount; ++i) {
                    uint gIdx = prim.groupOffset + i;
                    if (gIdx >= params.sceneGroupCount) { break; }
                    GPUDrivenStreamAssetGroup src = groups[gIdx];
                    if (src.lodLevel != 0u || src.clusterCount == 0u || src.pageIndex >= params.scenePageCount) { continue; }
                    GPUDrivenStreamAssetPageTableEntry pte = pageTable[src.pageIndex];
                    if (emitSingleAssemblyActiveGroup(src, pte, primitiveIndex, effectiveMat,
                            templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot,
                            currW0, currW1, currW2, currW3, activeGroups, activeHeader, stats)) {
                        ++emittedHere;
                    }
                }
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
                    templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot,
                    currW0, currW1, currW2, currW3, activeGroups, activeHeader, stats)) {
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
                    templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot,
                    currW0, currW1, currW2, currW3, activeGroups, activeHeader, stats)) {
                ++emittedHere;
            }
        }
    }

    if (emittedHere > 0u) {
        InterlockedAdd(stats[0].emittedGroups, emittedHere);
    }
}

// 64-lane cooperative expansion for large base meshes (e.g. high-poly tree trunks with 500+ groups).
void emitBasePrimitiveCooperativeForAssembly(
    uint lane,
    uint primitiveIndex,
    uint materialOverride,
    uint templateInstanceIndex,
    uint templateGpuSceneInstanceIndex,
    float4 currW0, float4 currW1, float4 currW2, float4 currW3,
    float4 prevW0, float4 prevW1, float4 prevW2, float4 prevW3,
    StructuredBuffer<GPUDrivenStreamAssetPrimitive> primitives,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader> activeHeader,
    RWStructuredBuffer<StreamAssemblyRuntimeTransform> runtimeTransforms,
    RWStructuredBuffer<StreamAssemblyExpandStats> stats,
    GPUDrivenStreamAssetParams params)
{
    if (primitiveIndex >= params.scenePrimitiveCount) { return; }
    GPUDrivenStreamAssetPrimitive prim = primitives[primitiveIndex];
    if (prim.groupCount == 0u || prim.groupOffset >= params.sceneGroupCount) { return; }
    uint effectiveMat = materialOverride != kStreamAssemblyInvalidIndex
        ? materialOverride
        : prim.materialIndex;

    if (lane == 0u) {
        gBaseTransformSlot = allocateAssemblyTransformSlot(prevW0, prevW1, prevW2, prevW3, runtimeTransforms, stats);
        gBaseEmitted = 0u;
        gBaseMissing = 0u;
        gBaseSelected = 0u;
    }
    if (lane < 32u) { gBaseCutBits[lane] = 0u; }
    GroupMemoryBarrierWithGroupSync();
    uint tSlot = gBaseTransformSlot;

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
                    partScale, lodThreshold, groups, topology, params)) {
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
    if (laneSelected > 0u) { InterlockedAdd(gBaseSelected, laneSelected); }
    if (laneMissing > 0u) { InterlockedAdd(gBaseMissing, laneMissing); }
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
                            partScale, lodThreshold, groups, topology, params)
                        : (chk.lodLevel == 0u);
                }
            }
            if (!onCut) { continue; }
            GPUDrivenStreamAssetGroup src = groups[gIdx];
            GPUDrivenStreamAssetPageTableEntry pte = pageTable[src.pageIndex];
            if (emitSingleAssemblyActiveGroup(src, pte, primitiveIndex, effectiveMat,
                    templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot,
                    currW0, currW1, currW2, currW3, activeGroups, activeHeader, stats)) {
                ++laneEmitted;
            }
        }
    }
    if (laneEmitted > 0u) { InterlockedAdd(gBaseEmitted, laneEmitted); }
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
                    templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot,
                    currW0, currW1, currW2, currW3, activeGroups, activeHeader, stats)) {
                ++laneEmitted;
            }
        }
        if (laneEmitted > 0u) { InterlockedAdd(gBaseEmitted, laneEmitted); }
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
                    templateInstanceIndex, templateGpuSceneInstanceIndex, tSlot,
                    currW0, currW1, currW2, currW3, activeGroups, activeHeader, stats)) {
                ++legacyEmitted;
            }
        }
        gBaseEmitted = legacyEmitted;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0u && gBaseEmitted > 0u) {
        InterlockedAdd(stats[0].emittedGroups, gBaseEmitted);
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
        }
        return;
    }

    // Phase 1: 1 workgroup (64 lanes) per top-level StreamAssemblyInstance.
    uint instIdx = groupID.x + groupID.y * 65535u;
    if (instIdx >= gPush.assemblyInstanceCount) { return; }

    let assemblyInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyInstance>>(gPush.assemblyInstancesBuffer));
    let assemblies = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyDescriptor>>(gPush.assembliesBuffer));
    StreamAssemblyInstance inst = assemblyInstances[instIdx];

    if (lane == 0u) {
        gAssemblyVisible = 0u;
        gUseCoarseProxy = 0u;
        if ((inst.flags & kStreamAssemblyInstFlagVisible) != 0u &&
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
            if (assemblySphereVisible(asmWorldCenter, asmWorldRadius, params)) {
                gAssemblyVisible = 1u;
                InterlockedAdd(stats[0].visibleAssemblies, 1u);
                bool hasCoarseFallback =
                    desc.basePrimitiveIndex != kStreamAssemblyInvalidIndex ||
                    ((desc.flags & kStreamAssemblyFlagVoxelCoarseProxy) != 0u &&
                     desc.voxelClusterIndex != kStreamAssemblyInvalidIndex);
                if (hasCoarseFallback && desc.coarseSwitchError > 0.0) {
                    float scale = max(length(cw0.xyz), max(length(cw1.xyz), length(cw2.xyz)));
                    float projPx = projectAssemblyErrorPixels(
                        asmWorldCenter, asmWorldRadius, desc.coarseSwitchError * scale, params);
                    if (projPx <= max(params.lodPixelError, 0.25)) {
                        gUseCoarseProxy = 1u;
                        InterlockedAdd(stats[0].coarseProxyAssemblies, 1u);
                    }
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gAssemblyVisible == 0u) { return; }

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
                        float ultraProjPx = projectAssemblyErrorPixels(asmWorldC, asmWorldR, ultraVoxelSize * scale, params);
                        if (ultraProjPx <= max(params.lodPixelError, 0.25)) {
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
                emitPrimitiveGroupsForAssembly(
                    desc.basePrimitiveIndex, true, desc.baseMaterialIndex,
                    inst.templateInstanceIndex, inst.templateGpuSceneInstanceIndex,
                    instCurrW0, instCurrW1, instCurrW2, instCurrW3,
                    instPrevW0, instPrevW1, instPrevW2, instPrevW3,
                    primitives, groups, pageTable, activeGroups, activeHeader,
                    runtimeTransforms, stats, params);
            }
        }
        return;
    }

    // Optional persistent base mesh (e.g. tree trunk) emitted cooperatively across all 64 lanes.
    if (desc.basePrimitiveIndex != kStreamAssemblyInvalidIndex &&
        (desc.flags & kStreamAssemblyFlagKeepBaseWhenExpanded) != 0u) {
        emitBasePrimitiveCooperativeForAssembly(
            lane, desc.basePrimitiveIndex, desc.baseMaterialIndex,
            inst.templateInstanceIndex, inst.templateGpuSceneInstanceIndex,
            instCurrW0, instCurrW1, instCurrW2, instCurrW3,
            instPrevW0, instPrevW1, instPrevW2, instPrevW3,
            primitives, groups, pageTable, activeGroups, activeHeader,
            runtimeTransforms, stats, params);
    }

    let parts = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyPartPlacement>>(gPush.partsBuffer));
    for (uint localPart = lane; localPart < desc.partCount; localPart += 64u) {
        uint partIdx = desc.partOffset + localPart;
        if (partIdx >= gPush.partCount) { break; }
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
        if (!assemblySphereVisible(partWorldCenter, partWorldRadius, params)) {
            InterlockedAdd(stats[0].culledParts, 1u);
            continue;
        }

        StreamAssemblyAffine3x4 prevLocal = evaluateStreamAssemblyPartTransform(
            part, inst, gPush.skinBonesBuffer, gPush.skinBoneCount,
            gPush.boneInfluencesBuffer, gPush.boneInfluenceCount, true);
        float4 partPrevW0, partPrevW1, partPrevW2, partPrevW3;
        composeAssemblyWorldBasis(
            instPrevW0, instPrevW1, instPrevW2, instPrevW3, prevLocal,
            partPrevW0, partPrevW1, partPrevW2, partPrevW3);

        // Tier-2 Mid-LOD Part Fine Voxel Switch (UE6 Two-Level Voxel Pyramid):
        // When a canopy Part's fine ~12 cm voxel projects <= lodPixelError, emit a
        // dynamic StreamVoxelInstance instead of expanding high-triangle foliage meshlets.
        if ((part.flags & kStreamAssemblyPartFlagVoxelProxy) != 0u &&
            part.voxelClusterIndex < gPush.voxelClusterCount &&
            gPush.voxelClustersBuffer != 0xffffffffu &&
            gPush.voxelDynamicInstancesBuffer != 0xffffffffu &&
            gPush.voxelStatsBuffer != 0xffffffffu &&
            gPush.voxelDynamicInstanceCapacity > 0u) {
            let vClusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.voxelClustersBuffer));
            float partVoxelSize = vClusters[part.voxelClusterIndex].voxelSize;
            float partScale = max(length(partCurrW0.xyz), max(length(partCurrW1.xyz), length(partCurrW2.xyz)));
            float partProjPx = projectAssemblyErrorPixels(
                partWorldCenter, partWorldRadius, partVoxelSize * partScale, params);
            if (partProjPx <= max(params.lodPixelError, 0.25)) {
                let voxelStats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelRasterStats>>(gPush.voxelStatsBuffer));
                uint vSlot = 0u;
                InterlockedAdd(voxelStats[0].assemblyVoxelProxies, 1u, vSlot);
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
                    InterlockedAdd(stats[0].expandedParts, 1u);
                    continue;
                }
            }
        }

        InterlockedAdd(stats[0].expandedParts, 1u);
        emitPrimitiveGroupsForAssembly(
            part.partPrimitiveIndex, false, part.materialOverrideIndex,
            inst.templateInstanceIndex, inst.templateGpuSceneInstanceIndex,
            partCurrW0, partCurrW1, partCurrW2, partCurrW3,
            partPrevW0, partPrevW1, partPrevW2, partPrevW3,
            primitives, groups, pageTable, activeGroups, activeHeader,
            runtimeTransforms, stats, params);
    }
}
