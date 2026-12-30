// Shared VSM stage implementation unit included by VirtualShadowMaps stage modules.

#include "PermutationDefaults.slang"

#if VSM_PARALLEL_STREAM_LOD
static const uint kVSMLODLdsMaxGroups = 256u;
groupshared uint gVSMLODStates[kVSMLODLdsMaxGroups];
groupshared uint gVSMLODLevelCounts[16];
groupshared uint gVSMLODChanged;
groupshared uint gVSMLODTopologyTests;
groupshared uint gVSMLODMissingPages;
static const uint kVSMLODGroupSize = 32u;
#else
static const uint kVSMLODGroupSize = 64u;
#endif

static const uint kVSMLODCompactChangedPerView = 256u;

static const float kVSMLargestError = 3.402823466e38;

VirtualShadowMapLODContextGPU vsmLODContext(uint handle)
{
    StructuredBuffer<VirtualShadowMapLODContextGPU> contexts =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapLODContextGPU>>(handle));
    return contexts[0];
}

float vsmLODWorldScale(VirtualShadowMapLODInstanceGPU instance)
{
    float3 x = instance.world0.xyz, y = instance.world1.xyz, z = instance.world2.xyz;
    return sqrt(max(dot(x, x) + abs(dot(x, y)) + abs(dot(x, z)),
        max(dot(y, y) + abs(dot(y, x)) + abs(dot(y, z)),
            dot(z, z) + abs(dot(z, x)) + abs(dot(z, y)))));
}

float vsmLODOperatorNorm(float3 x, float3 y)
{
    float xx = dot(x, x), xy = dot(x, y), yy = dot(y, y);
    return sqrt(0.5 * (xx + yy + length(float2(xx - yy, 2.0 * xy))));
}

float vsmLODProjectedError(float4 sphere, float error, VirtualShadowMapLODInstanceGPU instance,
    float scale, ShadowProjection projection, float resolution, bool hierarchy)
{
    if (error == 0.0) { return 0.0; }
    float3 center = instance.world0.xyz * sphere.x + instance.world1.xyz * sphere.y +
        instance.world2.xyz * sphere.z + instance.world3.xyz;
    float3 magnitude = abs(instance.world0.xyz) * abs(sphere.x) + abs(instance.world1.xyz) * abs(sphere.y) +
        abs(instance.world2.xyz) * abs(sphere.z) + abs(instance.world3.xyz);
    float radius = (sphere.w + error) * scale + max(magnitude.x, max(magnitude.y, magnitude.z)) * (64.0 * 1.192092896e-7);
    if (!all(isfinite(center)) || !isfinite(radius)) { return kVSMLargestError; }
    float3 x = projection.rowX.xyz, y = projection.rowY.xyz, w = projection.rowW.xyz;
    float cx = dot(projection.rowX, float4(center, 1.0));
    float cy = dot(projection.rowY, float4(center, 1.0));
    float cw = dot(projection.rowW, float4(center, 1.0));
    float wLength = length(w), minW = cw - radius * wLength;
    if (wLength != 0.0) {
        if (cw + radius * wLength < projection.originNear.w) { return 0.0; }
        if (minW <= projection.originNear.w) { return kVSMLargestError; }
    }
    if (cw + cx + radius * length(w + x) < 0.0 || cw - cx + radius * length(w - x) < 0.0 ||
        cw + cy + radius * length(w + y) < 0.0 || cw - cy + radius * length(w - y) < 0.0) { return 0.0; }
    float numerator;
    if (hierarchy) {
        float aNorm = vsmLODOperatorNorm(x, y);
        float maxClipXY = length(float2(cx, cy)) + radius * aNorm;
        numerator = aNorm + maxClipXY * wLength / minW;
    } else {
        numerator = vsmLODOperatorNorm(x - cx / cw * w, y - cy / cw * w);
    }
    float projected = error * scale * 0.5 * resolution * numerator / minW * (1.0 + radius * wLength / minW);
    return isfinite(projected) ? projected : kVSMLargestError;
}

// Each GPU task owns one complete (projection, caster) DAG. The immutable
// topology guarantees refined group IDs precede every parent owner.
[shader("compute")]
[numthreads(kVSMLODGroupSize, 1, 1)]
void vsmLODSelectMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform ShadowPush push)
{
    VirtualShadowMapLODContextGPU context = vsmLODContext(vsmCacheMetadata(push, 50u));
#if VSM_PARALLEL_STREAM_LOD
    uint instanceIndex = push.workBase + group.x, view = group.y;
#else
    uint instanceIndex = push.workBase + group.x * kVSMLODGroupSize + lane, view = group.y;
#endif
    if (instanceIndex >= context.dispatchInstanceCount || view >= context.viewCount) { return; }
    StructuredBuffer<VirtualShadowMapLODInstanceGPU> instances =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapLODInstanceGPU>>(context.instances));
    StructuredBuffer<VirtualShadowMapLODGroupGPU> groups =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapLODGroupGPU>>(context.groups));
    StructuredBuffer<VirtualShadowMapLODClusterGPU> clusters =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapLODClusterGPU>>(context.clusters));
    RWStructuredBuffer<uint> states = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.groupStates));
    RWStructuredBuffer<uint> selected = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.selected));
    RWStructuredBuffer<uint> changed = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.changed));
    bool collectStats = context.statistics != 0xffffffffu;
    VirtualShadowMapLODInstanceGPU instance = instances[instanceIndex];
    uint stateBase = view * context.groupStateCount + instance.stateOffset;
    uint selectedBase = view * context.clusterCount;
    uint stats = view * 32u;
    bool resident = (instance.flags & 1u) != 0u;
    bool protectedGeometry = (instance.flags & 2u) != 0u;
    bool baseGeometry = protectedGeometry || instance.groupCount == 0u || (resident && context.maxErrorTexels == 0.0);
    if (baseGeometry && !collectStats) {
        if (context.packedViewMask != 0u) {
            uint allViewsMask = context.viewCount >= 32u ? 0xffffffffu : ((1u << context.viewCount) - 1u);
#if VSM_PARALLEL_STREAM_LOD
            for (uint local = lane; local < instance.clusterCount; local += kVSMLODGroupSize) {
#else
            for (uint local = 0u; local < instance.clusterCount; ++local) {
#endif
                uint index = instance.clusterOffset + local;
                bool active = local < instance.baseClusterCount;
                selected[index] = active ? allViewsMask : 0u;
                if (active && !resident && instance.groupCount != 0u && context.requestsEnabled != 0u) {
                    VirtualShadowMapLODGroupGPU owner = groups[instance.groupOffset + clusters[index].group];
                    RWStructuredBuffer<uint> requests = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.pageRequests));
                    if (requests[owner.pageIndex] == 0u) { InterlockedOr(requests[owner.pageIndex], 1u); }
                }
            }
            uint differs = context.previousValid == 0u ? 1u : 0u;
#if VSM_PARALLEL_STREAM_LOD
            if (lane < context.viewCount) {
                uint v = lane;
#else
            for (uint v = 0u; v < context.viewCount; ++v) {
#endif
                changed[v * context.instanceCount + instanceIndex] = differs;
                if (differs != 0u) {
                    uint summaryBase = context.viewCount * context.instanceCount;
                    uint compactSlot;
                    InterlockedAdd(changed[summaryBase + v], 1u, compactSlot);
                    if (compactSlot < kVSMLODCompactChangedPerView) {
                        changed[summaryBase + context.viewCount + 1u + v * kVSMLODCompactChangedPerView + compactSlot] = instanceIndex;
                    }
                    if (changed[summaryBase + context.viewCount] == 0u) { changed[summaryBase + context.viewCount] = 1u; }
                }
            }
            return;
        }
#if VSM_PARALLEL_STREAM_LOD
        for (uint local = lane; local < instance.clusterCount; local += kVSMLODGroupSize) {
#else
        for (uint local = 0u; local < instance.clusterCount; ++local) {
#endif
            uint index = instance.clusterOffset + local;
            bool active = local < instance.baseClusterCount;
            selected[selectedBase + index] = active ? 1u : 0u;
            if (active && !resident && instance.groupCount != 0u && context.requestsEnabled != 0u) {
                VirtualShadowMapLODGroupGPU owner = groups[instance.groupOffset + clusters[index].group];
                RWStructuredBuffer<uint> requests = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.pageRequests));
                if (requests[owner.pageIndex] == 0u) { InterlockedOr(requests[owner.pageIndex], 1u); }
            }
        }
#if VSM_PARALLEL_STREAM_LOD
        if (lane == 0u) {
#endif
            uint differs = context.previousValid == 0u ? 1u : 0u;
            changed[view * context.instanceCount + instanceIndex] = differs;
            if (differs != 0u) {
                uint summaryBase = context.viewCount * context.instanceCount;
                uint compactSlot;
                InterlockedAdd(changed[summaryBase + view], 1u, compactSlot);
                if (compactSlot < kVSMLODCompactChangedPerView) {
                    changed[summaryBase + context.viewCount + 1u + view * kVSMLODCompactChangedPerView + compactSlot] = instanceIndex;
                }
                if (changed[summaryBase + context.viewCount] == 0u) { changed[summaryBase + context.viewCount] = 1u; }
            }
#if VSM_PARALLEL_STREAM_LOD
        }
#endif
        return;
    }
#if VSM_PARALLEL_STREAM_LOD
    // Multi-view packed bitmask fast path: one Wave32 CTA evaluates all views in
    // parallel, queries pageTable once per union-wanted group, and scans clusters[]
    // once writing a single view-bitmask uint per cluster (10x less VRAM bandwidth).
    if (context.packedViewMask != 0u && !baseGeometry && instance.groupCount <= 32u &&
        context.viewCount <= 32u && WaveGetLaneCount() >= kVSMLODGroupSize) {
        uint allViewsMask = context.viewCount >= 32u ? 0xffffffffu : ((1u << context.viewCount) - 1u);
        uint myRootBit = 0u;
        uint myPage = 0xffffffffu;
        if (lane < instance.groupCount) {
            VirtualShadowMapLODGroupGPU g = groups[instance.groupOffset + lane];
            myPage = g.pageIndex;
            if ((g.flags & 1u) != 0u || context.maxErrorTexels == 0.0) { myRootBit = 1u << lane; }
        }
        uint rootMask = WaveActiveBitOr(myRootBit);
        float scale = context.maxErrorTexels != 0.0 ? vsmLODWorldScale(instance) : 1.0;
        uint myWantedMask = 0u;
        if (lane < context.viewCount) {
            myWantedMask = rootMask;
            StructuredBuffer<uint> parents = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.parents));
            if (context.maxErrorTexels != 0.0) {
                StructuredBuffer<VirtualShadowMapLODNodeGPU> nodes =
                    resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapLODNodeGPU>>(context.nodes));
                StructuredBuffer<uint> metrics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.metrics));
                StructuredBuffer<ShadowProjection> projections = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjection>>(push.projections));
                ShadowProjection projection = projections[lane];
                float worldErrorTexels = projection.page.w != 0u ? context.worldErrorTexels : context.fineWorldErrorTexels;
                float maxWorldError = max(context.maxWorldError, worldErrorTexels * projection.metric.y);
                float resolution = float(projection.page.y * push.pageSize);
                float pruneThreshold = context.maxErrorTexels - max(context.maxErrorTexels * 1e-4, 1e-5);
                uint index = 0u;
                while (index < instance.nodeCount) {
                    VirtualShadowMapLODNodeGPU node = nodes[instance.nodeOffset + index];
                    float bound = vsmLODProjectedError(node.sphere, node.maxError, instance, scale, projection, resolution, true);
                    if (bound < pruneThreshold && (bound == 0.0 || node.maxError * scale <= maxWorldError)) {
                        index = node.escapeIndex;
                        continue;
                    }
                    for (uint local = 0u; local < node.groupCount; ++local) {
                        uint groupIndex = metrics[instance.metricOffset + node.groupOffset + local];
                        VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + groupIndex];
                        float error = vsmLODProjectedError(current.sphere, current.error, instance, scale, projection, resolution, false);
                        if (error > context.maxErrorTexels || (error > 0.0 && current.error * scale > maxWorldError)) {
                            myWantedMask |= 1u << groupIndex;
                        }
                    }
                    ++index;
                }
            }
            uint pending = myWantedMask;
            while (pending != 0u) {
                uint index = uint(firstbitlow(pending));
                pending &= pending - 1u;
                VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + index];
                for (uint parent = 0u; parent < current.parentCount; ++parent) {
                    uint pBit = 1u << parents[current.parentOffset + parent];
                    if ((myWantedMask & pBit) == 0u) {
                        myWantedMask |= pBit;
                        pending |= pBit;
                    }
                }
            }
        }
        uint unionWanted = WaveActiveBitOr(myWantedMask);
        uint myDrawableBit = 0u;
        if ((unionWanted & (1u << lane)) != 0u) {
            bool drawable = true;
            if (!resident) {
                StructuredBuffer<uint2> pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(context.pageTable));
                uint st = pageTable[myPage].x & 7u;
                drawable = st == 2u || st == 3u;
                if (context.requestsEnabled != 0u) {
                    RWStructuredBuffer<uint> requests = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.pageRequests));
                    if (requests[myPage] == 0u) { InterlockedOr(requests[myPage], 1u); }
                }
            }
            if (drawable) { myDrawableBit = 1u << lane; }
        }
        uint drawableMask = WaveActiveBitOr(myDrawableBit);
        if (lane < context.viewCount) {
            StructuredBuffer<uint> parents = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.parents));
            uint rem = myWantedMask & drawableMask;
            uint myActiveMask = 0u;
            while (rem != 0u) {
                uint index = uint(firstbithigh(rem));
                rem ^= (1u << index);
                bool active = true;
                VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + index];
                for (uint parent = 0u; parent < current.parentCount; ++parent) {
                    if ((myActiveMask & (1u << parents[current.parentOffset + parent])) == 0u) {
                        active = false;
                        break;
                    }
                }
                if (active) { myActiveMask |= 1u << index; }
            }
            gVSMLODStates[lane] = myActiveMask;
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane < instance.groupCount) {
            uint gBit = 1u << lane;
            uint activeViews = 0u;
            for (uint v = 0u; v < context.viewCount; ++v) {
                if ((gVSMLODStates[v] & gBit) != 0u) { activeViews |= 1u << v; }
            }
            gVSMLODStates[32u + lane] = activeViews;
        }
        GroupMemoryBarrierWithGroupSync();
        uint changedViews = context.previousValid == 0u ? allViewsMask : 0u;
        for (uint local = lane; local < instance.clusterCount; local += kVSMLODGroupSize) {
            uint index = instance.clusterOffset + local;
            VirtualShadowMapLODClusterGPU cluster = clusters[index];
            uint viewMask = 0u;
            if ((cluster.flags & 1u) == 0u) {
                viewMask = gVSMLODStates[32u + cluster.group];
                if (cluster.refinedGroup != 0xffffffffu) {
                    viewMask &= ~gVSMLODStates[32u + cluster.refinedGroup];
                }
            }
            selected[index] = viewMask;
            if (context.previousValid != 0u) {
                StructuredBuffer<uint> previous = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.previous));
                changedViews |= viewMask ^ previous[index];
            }
        }
        uint anyChangedViews = WaveActiveBitOr(changedViews);
        if (lane < context.viewCount) {
            uint differs = (anyChangedViews >> lane) & 1u;
            changed[lane * context.instanceCount + instanceIndex] = differs;
            if (differs != 0u) {
                uint summaryBase = context.viewCount * context.instanceCount;
                uint compactSlot;
                InterlockedAdd(changed[summaryBase + lane], 1u, compactSlot);
                if (compactSlot < kVSMLODCompactChangedPerView) {
                    changed[summaryBase + context.viewCount + 1u + lane * kVSMLODCompactChangedPerView + compactSlot] = instanceIndex;
                }
                if (changed[summaryBase + context.viewCount] == 0u) { changed[summaryBase + context.viewCount] = 1u; }
            }
        }
        return;
    }
    // Single-wave register-bitmask fast path for small DAGs (<= 32 groups, covering
    // 100% of non-Assembly terrain/rock casters in Forest): zero LDS and zero barriers
    // when statistics are unconsumed, while preserving bit-exact DAG selection.
    if (!baseGeometry && instance.groupCount <= 32u && WaveGetLaneCount() >= kVSMLODGroupSize) {
        if (collectStats && lane < 16u) { gVSMLODLevelCounts[lane] = 0u; }
        uint myRootBit = 0u;
        uint myPage = 0xffffffffu;
        if (lane < instance.groupCount) {
            VirtualShadowMapLODGroupGPU g = groups[instance.groupOffset + lane];
            myPage = g.pageIndex;
            if ((g.flags & 1u) != 0u || context.maxErrorTexels == 0.0) { myRootBit = 1u << lane; }
        }
        uint wantedMask = WaveActiveBitOr(myRootBit);
        uint metricTests = 0u, nodeVisits = 0u;
        if (lane == 0u) {
            if (collectStats && instanceIndex == 0u) {
                RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.statistics));
                statistics[stats] = 3u; statistics[stats + 1u] = 1u; statistics[stats + 2u] = 1u;
            }
            StructuredBuffer<uint> parents = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.parents));
            if (context.maxErrorTexels != 0.0) {
                StructuredBuffer<VirtualShadowMapLODNodeGPU> nodes =
                    resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapLODNodeGPU>>(context.nodes));
                StructuredBuffer<uint> metrics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.metrics));
                StructuredBuffer<ShadowProjection> projections = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjection>>(push.projections));
                ShadowProjection projection = projections[view];
                float worldErrorTexels = projection.page.w != 0u ? context.worldErrorTexels : context.fineWorldErrorTexels;
                float maxWorldError = max(context.maxWorldError, worldErrorTexels * projection.metric.y);
                float resolution = float(projection.page.y * push.pageSize);
                float scale = vsmLODWorldScale(instance);
                float pruneThreshold = context.maxErrorTexels - max(context.maxErrorTexels * 1e-4, 1e-5);
                uint index = 0u;
                while (index < instance.nodeCount) {
                    VirtualShadowMapLODNodeGPU node = nodes[instance.nodeOffset + index];
                    ++nodeVisits;
                    float bound = vsmLODProjectedError(node.sphere, node.maxError, instance, scale, projection, resolution, true);
                    if (bound < pruneThreshold && (bound == 0.0 || node.maxError * scale <= maxWorldError)) {
                        index = node.escapeIndex;
                        continue;
                    }
                    for (uint local = 0u; local < node.groupCount; ++local) {
                        uint groupIndex = metrics[instance.metricOffset + node.groupOffset + local];
                        VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + groupIndex];
                        ++metricTests;
                        float error = vsmLODProjectedError(current.sphere, current.error, instance, scale, projection, resolution, false);
                        if (error > context.maxErrorTexels || (error > 0.0 && current.error * scale > maxWorldError)) {
                            wantedMask |= 1u << groupIndex;
                        }
                    }
                    ++index;
                }
            }
            // Refined child group IDs precede parent owners; propagate upward over set bits only.
            uint pending = wantedMask;
            while (pending != 0u) {
                uint index = uint(firstbitlow(pending));
                pending &= pending - 1u;
                VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + index];
                for (uint parent = 0u; parent < current.parentCount; ++parent) {
                    uint pBit = 1u << parents[current.parentOffset + parent];
                    if ((wantedMask & pBit) == 0u) {
                        wantedMask |= pBit;
                        pending |= pBit;
                    }
                }
            }
        }
        wantedMask = WaveReadLaneFirst(wantedMask);
        uint myDrawableBit = 0u;
        uint localTopo = 0u, localMissing = 0u;
        if ((wantedMask & (1u << lane)) != 0u) {
            localTopo = 1u;
            bool drawable = true;
            if (!resident) {
                StructuredBuffer<uint2> pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(context.pageTable));
                uint st = pageTable[myPage].x & 7u;
                drawable = st == 2u || st == 3u;
                localMissing = drawable ? 0u : 1u;
                if (context.requestsEnabled != 0u) {
                    RWStructuredBuffer<uint> requests = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.pageRequests));
                    if (requests[myPage] == 0u) { InterlockedOr(requests[myPage], 1u); }
                }
            }
            if (drawable) { myDrawableBit = 1u << lane; }
        }
        uint drawableMask = WaveActiveBitOr(myDrawableBit);
        uint2 waveTopoMissing = collectStats ? WaveActiveSum(uint2(localTopo, localMissing)) : uint2(0u);
        uint regActiveMask = 0u;
        if (lane == 0u) {
            StructuredBuffer<uint> parents = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.parents));
            uint rem = drawableMask;
            while (rem != 0u) {
                uint index = uint(firstbithigh(rem));
                rem ^= (1u << index);
                bool active = true;
                VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + index];
                for (uint parent = 0u; parent < current.parentCount; ++parent) {
                    if ((regActiveMask & (1u << parents[current.parentOffset + parent])) == 0u) {
                        active = false;
                        break;
                    }
                }
                if (active) { regActiveMask |= 1u << index; }
            }
            if (collectStats) {
                RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.statistics));
                uint topologyTests = waveTopoMissing.x;
                uint missingPages = waveTopoMissing.y;
                uint prunedGroups = context.maxErrorTexels != 0.0 ? instance.metricGroupCount - metricTests : 0u;
                if (topologyTests != 0u) { InterlockedAdd(statistics[stats + 3u], topologyTests); }
                if (missingPages != 0u) { InterlockedAdd(statistics[stats + (context.requestsEnabled != 0u ? 6u : 7u)], missingPages); }
                if (missingPages != 0u || instance.groupCount == 0u) { InterlockedAdd(statistics[stats + 8u], 1u); }
                if (protectedGeometry) { InterlockedAdd(statistics[stats + 9u], 1u); }
                if (instance.baseTriangleCount != 0u) { InterlockedAdd(statistics[stats + 10u], instance.baseTriangleCount); }
                if (metricTests != 0u) { InterlockedAdd(statistics[stats + 11u], metricTests); }
                if (nodeVisits != 0u) { InterlockedAdd(statistics[stats + 12u], nodeVisits); }
                if (prunedGroups != 0u) { InterlockedAdd(statistics[stats + 13u], prunedGroups); }
            }
        }
        regActiveMask = WaveReadLaneFirst(regActiveMask);
        bool differs = context.previousValid == 0u;
        uint selectedCount = 0u, selectedSlots = 0u;
        for (uint local = lane; local < instance.clusterCount; local += kVSMLODGroupSize) {
            uint index = instance.clusterOffset + local;
            VirtualShadowMapLODClusterGPU cluster = clusters[index];
            bool active = false;
            if ((cluster.flags & 1u) == 0u) {
                active = (regActiveMask & (1u << cluster.group)) != 0u;
                if (cluster.refinedGroup != 0xffffffffu) {
                    active = active && (regActiveMask & (1u << cluster.refinedGroup)) == 0u;
                }
            }
            selected[selectedBase + index] = active ? 1u : 0u;
            if (context.previousValid != 0u) {
                StructuredBuffer<uint> previous = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.previous));
                differs = differs || (active ? 1u : 0u) != previous[selectedBase + index];
            }
            if (active && collectStats) {
                ++selectedCount;
                selectedSlots += cluster.triangleCount;
                InterlockedAdd(gVSMLODLevelCounts[min(cluster.level, 15u)], 1u);
            }
        }
        bool anyDiffers = WaveActiveAnyTrue(differs);
        uint2 waveSelected = collectStats ? WaveActiveSum(uint2(selectedCount, selectedSlots)) : uint2(0u);
        if (lane == 0u) {
            changed[view * context.instanceCount + instanceIndex] = anyDiffers ? 1u : 0u;
            if (anyDiffers) {
                uint summaryBase = context.viewCount * context.instanceCount;
                uint compactSlot;
                InterlockedAdd(changed[summaryBase + view], 1u, compactSlot);
                if (compactSlot < kVSMLODCompactChangedPerView) {
                    changed[summaryBase + context.viewCount + 1u + view * kVSMLODCompactChangedPerView + compactSlot] = instanceIndex;
                }
                if (changed[summaryBase + context.viewCount] == 0u) { changed[summaryBase + context.viewCount] = 1u; }
            }
            if (collectStats) {
                RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.statistics));
                if (waveSelected.x != 0u) { InterlockedAdd(statistics[stats + 4u], waveSelected.x); }
                if (waveSelected.y != 0u) { InterlockedAdd(statistics[stats + 5u], waveSelected.y); }
            }
        }
        if (collectStats) {
            GroupMemoryBarrierWithGroupSync();
            if (lane < 16u && gVSMLODLevelCounts[lane] != 0u) {
                RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.statistics));
                InterlockedAdd(statistics[stats + 16u + lane], gVSMLODLevelCounts[lane]);
            }
        }
        return;
    }
    bool useLdsStates = instance.groupCount <= kVSMLODLdsMaxGroups;
    if (collectStats && lane < 16u) { gVSMLODLevelCounts[lane] = 0u; }
    if (lane == 0u) {
        gVSMLODChanged = 0u;
        gVSMLODTopologyTests = 0u;
        gVSMLODMissingPages = 0u;
    }
    if (useLdsStates) {
        for (uint i = lane; i < instance.groupCount; i += kVSMLODGroupSize) {
            uint initState = 0u;
            if (!baseGeometry) {
                VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + i];
                if ((current.flags & 1u) != 0u || context.maxErrorTexels == 0.0) { initState = 1u; }
            }
            gVSMLODStates[i] = initState;
        }
        GroupMemoryBarrierWithGroupSync();
        uint metricTests = 0u, nodeVisits = 0u;
        if (lane == 0u) {
            if (collectStats && instanceIndex == 0u) {
                RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.statistics));
                statistics[stats] = 3u; statistics[stats + 1u] = 1u; statistics[stats + 2u] = 1u;
            }
            if (!baseGeometry) {
                StructuredBuffer<uint> parents = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.parents));
                if (context.maxErrorTexels != 0.0) {
                    StructuredBuffer<VirtualShadowMapLODNodeGPU> nodes =
                        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapLODNodeGPU>>(context.nodes));
                    StructuredBuffer<uint> metrics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.metrics));
                    StructuredBuffer<ShadowProjection> projections = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjection>>(push.projections));
                    ShadowProjection projection = projections[view];
                    float worldErrorTexels = projection.page.w != 0u ? context.worldErrorTexels : context.fineWorldErrorTexels;
                    float maxWorldError = max(context.maxWorldError, worldErrorTexels * projection.metric.y);
                    float resolution = float(projection.page.y * push.pageSize);
                    float scale = vsmLODWorldScale(instance);
                    float pruneThreshold = context.maxErrorTexels - max(context.maxErrorTexels * 1e-4, 1e-5);
                    uint index = 0u;
                    while (index < instance.nodeCount) {
                        VirtualShadowMapLODNodeGPU node = nodes[instance.nodeOffset + index];
                        ++nodeVisits;
                        float bound = vsmLODProjectedError(node.sphere, node.maxError, instance, scale, projection, resolution, true);
                        if (bound < pruneThreshold && (bound == 0.0 || node.maxError * scale <= maxWorldError)) {
                            index = node.escapeIndex;
                            continue;
                        }
                        for (uint local = 0u; local < node.groupCount; ++local) {
                            uint groupIndex = metrics[instance.metricOffset + node.groupOffset + local];
                            VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + groupIndex];
                            ++metricTests;
                            float error = vsmLODProjectedError(current.sphere, current.error, instance, scale, projection, resolution, false);
                            if (error > context.maxErrorTexels || (error > 0.0 && current.error * scale > maxWorldError)) {
                                gVSMLODStates[groupIndex] = 1u;
                            }
                        }
                        ++index;
                    }
                }
                for (uint index = 0u; index < instance.groupCount; ++index) {
                    if (gVSMLODStates[index] == 0u) { continue; }
                    VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + index];
                    for (uint parent = 0u; parent < current.parentCount; ++parent) {
                        gVSMLODStates[parents[current.parentOffset + parent]] = 1u;
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (!baseGeometry) {
            uint localTopo = 0u, localMissing = 0u;
            for (uint i = lane; i < instance.groupCount; i += kVSMLODGroupSize) {
                if (gVSMLODStates[i] == 0u) { continue; }
                ++localTopo;
                bool drawable = true;
                if (!resident) {
                    VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + i];
                    StructuredBuffer<uint2> pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(context.pageTable));
                    uint state = pageTable[current.pageIndex].x & 7u;
                    drawable = state == 2u || state == 3u;
                    localMissing += drawable ? 0u : 1u;
                    if (context.requestsEnabled != 0u) {
                        RWStructuredBuffer<uint> requests = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.pageRequests));
                        if (requests[current.pageIndex] == 0u) {
                            InterlockedOr(requests[current.pageIndex], 1u);
                        }
                    }
                }
                if (drawable) { gVSMLODStates[i] = 5u; }
            }
            uint2 waveCounts = WaveActiveSum(uint2(localTopo, localMissing));
            if (WaveIsFirstLane()) {
                if (waveCounts.x != 0u) { InterlockedAdd(gVSMLODTopologyTests, waveCounts.x); }
                if (waveCounts.y != 0u) { InterlockedAdd(gVSMLODMissingPages, waveCounts.y); }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0u) {
            if (!baseGeometry) {
                StructuredBuffer<uint> parents = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.parents));
                for (uint remaining = instance.groupCount; remaining != 0u; --remaining) {
                    uint index = remaining - 1u;
                    uint st = gVSMLODStates[index];
                    if (st == 0u) { continue; }
                    bool active = (st & 4u) != 0u;
                    if (active) {
                        VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + index];
                        for (uint parent = 0u; parent < current.parentCount; ++parent) {
                            if ((gVSMLODStates[parents[current.parentOffset + parent]] & 2u) == 0u) {
                                active = false;
                                break;
                            }
                        }
                    }
                    gVSMLODStates[index] = active ? 3u : 1u;
                }
            }
            if (collectStats) {
                RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.statistics));
                uint topologyTests = gVSMLODTopologyTests;
                uint missingPages = gVSMLODMissingPages;
                uint prunedGroups = context.maxErrorTexels != 0.0 && !baseGeometry ? instance.metricGroupCount - metricTests : 0u;
                if (topologyTests != 0u) { InterlockedAdd(statistics[stats + 3u], topologyTests); }
                if (missingPages != 0u) { InterlockedAdd(statistics[stats + (context.requestsEnabled != 0u ? 6u : 7u)], missingPages); }
                if (missingPages != 0u || instance.groupCount == 0u) { InterlockedAdd(statistics[stats + 8u], 1u); }
                if (protectedGeometry) { InterlockedAdd(statistics[stats + 9u], 1u); }
                if (instance.baseTriangleCount != 0u) { InterlockedAdd(statistics[stats + 10u], instance.baseTriangleCount); }
                if (metricTests != 0u) { InterlockedAdd(statistics[stats + 11u], metricTests); }
                if (nodeVisits != 0u) { InterlockedAdd(statistics[stats + 12u], nodeVisits); }
                if (prunedGroups != 0u) { InterlockedAdd(statistics[stats + 13u], prunedGroups); }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    } else if (lane == 0u) {
#else
    bool useLdsStates = false;
    bool useRegStates = instance.groupCount <= 32u;
    uint wantedMask = 0u, activeMask = 0u;
    {
#endif
        if (collectStats && instanceIndex == 0u) {
            RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.statistics));
            statistics[stats] = 3u; statistics[stats + 1u] = 1u; statistics[stats + 2u] = 1u;
        }
#if !VSM_PARALLEL_STREAM_LOD
        if (!useRegStates)
#endif
        {
            for (uint index = 0u; index < instance.groupCount; ++index) { states[stateBase + index] = 0u; }
        }
        uint metricTests = 0u, nodeVisits = 0u, topologyTests = 0u;
        uint missingPages = 0u;
        if (!baseGeometry) {
            StructuredBuffer<uint> parents = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.parents));
            for (uint index = 0u; index < instance.groupCount; ++index) {
                VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + index];
                if ((current.flags & 1u) != 0u || context.maxErrorTexels == 0.0) {
#if !VSM_PARALLEL_STREAM_LOD
                    if (useRegStates) { wantedMask |= 1u << index; } else
#endif
                    { states[stateBase + index] = 1u; }
                }
            }
            if (context.maxErrorTexels != 0.0) {
                StructuredBuffer<VirtualShadowMapLODNodeGPU> nodes =
                    resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapLODNodeGPU>>(context.nodes));
                StructuredBuffer<uint> metrics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.metrics));
                StructuredBuffer<ShadowProjection> projections = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjection>>(push.projections));
                ShadowProjection projection = projections[view];
                // Directional coarse fallback and fine clipmaps scale their depth-error
                // budgets with the view texel; both coefficients are zero for local lights.
                float worldErrorTexels = projection.page.w != 0u ? context.worldErrorTexels : context.fineWorldErrorTexels;
                float maxWorldError = max(context.maxWorldError, worldErrorTexels * projection.metric.y);
                float resolution = float(projection.page.y * push.pageSize);
                float scale = vsmLODWorldScale(instance);
                float pruneThreshold = context.maxErrorTexels - max(context.maxErrorTexels * 1e-4, 1e-5);
                uint index = 0u;
                while (index < instance.nodeCount) {
                    VirtualShadowMapLODNodeGPU node = nodes[instance.nodeOffset + index];
                    ++nodeVisits;
                    float bound = vsmLODProjectedError(node.sphere, node.maxError, instance, scale, projection, resolution, true);
                    if (bound < pruneThreshold && (bound == 0.0 || node.maxError * scale <= maxWorldError)) {
                        index = node.escapeIndex;
                        continue;
                    }
                    for (uint local = 0u; local < node.groupCount; ++local) {
                        uint groupIndex = metrics[instance.metricOffset + node.groupOffset + local];
                        VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + groupIndex];
                        ++metricTests;
                        float error = vsmLODProjectedError(current.sphere, current.error, instance, scale, projection, resolution, false);
                        if (error > context.maxErrorTexels || (error > 0.0 && current.error * scale > maxWorldError)) {
#if !VSM_PARALLEL_STREAM_LOD
                            if (useRegStates) { wantedMask |= 1u << groupIndex; } else
#endif
                            { states[stateBase + groupIndex] = 1u; }
                        }
                    }
                    ++index;
                }
            }
            // A child demanded by this view forces all owners, including owners
            // whose own metric spheres are outside the view.
            for (uint index = 0u; index < instance.groupCount; ++index) {
#if !VSM_PARALLEL_STREAM_LOD
                if (useRegStates) {
                    if ((wantedMask & (1u << index)) == 0u) { continue; }
                    VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + index];
                    for (uint parent = 0u; parent < current.parentCount; ++parent) {
                        wantedMask |= 1u << parents[current.parentOffset + parent];
                    }
                    continue;
                }
#endif
                if (states[stateBase + index] == 0u) { continue; }
                VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + index];
                for (uint parent = 0u; parent < current.parentCount; ++parent) {
                    states[stateBase + parents[current.parentOffset + parent]] = 1u;
                }
            }
            for (uint remaining = instance.groupCount; remaining != 0u; --remaining) {
                uint index = remaining - 1u;
#if !VSM_PARALLEL_STREAM_LOD
                if (useRegStates) {
                    if ((wantedMask & (1u << index)) == 0u) { continue; }
                } else
#endif
                if (states[stateBase + index] == 0u) { continue; }
                ++topologyTests;
                VirtualShadowMapLODGroupGPU current = groups[instance.groupOffset + index];
                bool drawable = true;
                if (!resident) {
                    StructuredBuffer<uint2> pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(context.pageTable));
                    uint state = pageTable[current.pageIndex].x & 7u;
                    drawable = state == 2u || state == 3u;
                    missingPages += drawable ? 0u : 1u;
                    if (context.requestsEnabled != 0u) {
                        RWStructuredBuffer<uint> requests = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.pageRequests));
                        if (requests[current.pageIndex] == 0u) {
                            InterlockedOr(requests[current.pageIndex], 1u);
                        }
                    }
                }
                bool active = drawable;
#if !VSM_PARALLEL_STREAM_LOD
                if (useRegStates) {
                    for (uint parent = 0u; parent < current.parentCount; ++parent) {
                        active = active && (activeMask & (1u << parents[current.parentOffset + parent])) != 0u;
                    }
                    if (active) { activeMask |= 1u << index; }
                } else
#endif
                {
                    for (uint parent = 0u; parent < current.parentCount; ++parent) {
                        active = active && (states[stateBase + parents[current.parentOffset + parent]] & 2u) != 0u;
                    }
                    states[stateBase + index] = active ? 3u : 1u;
                }
            }
        }
        if (collectStats) {
            RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.statistics));
            uint prunedGroups = context.maxErrorTexels != 0.0 && !baseGeometry ? instance.metricGroupCount - metricTests : 0u;
            if (topologyTests != 0u) { InterlockedAdd(statistics[stats + 3u], topologyTests); }
            if (missingPages != 0u) { InterlockedAdd(statistics[stats + (context.requestsEnabled != 0u ? 6u : 7u)], missingPages); }
            if (missingPages != 0u || instance.groupCount == 0u) { InterlockedAdd(statistics[stats + 8u], 1u); }
            if (protectedGeometry) { InterlockedAdd(statistics[stats + 9u], 1u); }
            if (instance.baseTriangleCount != 0u) { InterlockedAdd(statistics[stats + 10u], instance.baseTriangleCount); }
            if (metricTests != 0u) { InterlockedAdd(statistics[stats + 11u], metricTests); }
            if (nodeVisits != 0u) { InterlockedAdd(statistics[stats + 12u], nodeVisits); }
            if (prunedGroups != 0u) { InterlockedAdd(statistics[stats + 13u], prunedGroups); }
        }
    }
#if VSM_PARALLEL_STREAM_LOD
    // Publish lane zero's UAV group states only when exceeding LDS capacity.
    if (!useLdsStates) {
        AllMemoryBarrierWithGroupSync();
    }
#endif
#if VSM_SINGLE_SCAN_STREAM_LOD
    // The streamed cut is final for each cluster. Publish it and accumulate
    // changes, statistics and page requests in the same traversal.
    bool differs = context.previousValid == 0u;
    uint selectedCount = 0u, selectedSlots = 0u;
#else
    bool finest = resident;
#endif
#if VSM_PARALLEL_STREAM_LOD
    for (uint local = lane; local < instance.clusterCount; local += kVSMLODGroupSize) {
#else
    for (uint local = 0u; local < instance.clusterCount; ++local) {
#endif
        uint index = instance.clusterOffset + local;
        VirtualShadowMapLODClusterGPU cluster = clusters[index];
        bool active = local < instance.baseClusterCount;
        if (!baseGeometry) {
            active = false;
            if ((cluster.flags & 1u) == 0u) {
#if VSM_PARALLEL_STREAM_LOD
                uint groupSt = useLdsStates ? gVSMLODStates[cluster.group] : states[stateBase + cluster.group];
                active = (groupSt & 2u) != 0u;
                if (cluster.refinedGroup != 0xffffffffu) {
                    uint refSt = useLdsStates ? gVSMLODStates[cluster.refinedGroup] : states[stateBase + cluster.refinedGroup];
                    active = active && (refSt & 2u) == 0u;
                }
#else
                if (useRegStates) {
                    active = (activeMask & (1u << cluster.group)) != 0u;
                    if (cluster.refinedGroup != 0xffffffffu) { active = active && (activeMask & (1u << cluster.refinedGroup)) == 0u; }
                } else {
                    active = (states[stateBase + cluster.group] & 2u) != 0u;
                    if (cluster.refinedGroup != 0xffffffffu) { active = active && (states[stateBase + cluster.refinedGroup] & 2u) == 0u; }
                }
#endif
            }
        }
        selected[selectedBase + index] = active ? 1u : 0u;
#if !VSM_SINGLE_SCAN_STREAM_LOD
        if (active && cluster.level != 0u) { finest = false; }
    }
    // The authored prefix preserves original winding/order and tessellation
    // slots when a resident cut reaches the finest level.
    bool useBase = baseGeometry || finest;
    bool differs = context.previousValid == 0u;
    uint selectedCount = 0u, selectedSlots = 0u;
    for (uint local = 0u; local < instance.clusterCount; ++local) {
        uint index = instance.clusterOffset + local;
        VirtualShadowMapLODClusterGPU cluster = clusters[index];
        if (useBase) { selected[selectedBase + index] = local < instance.baseClusterCount ? 1u : 0u; }
        uint active = selected[selectedBase + index];
#endif
        if (context.previousValid != 0u) {
            StructuredBuffer<uint> previous = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.previous));
            differs = differs || active != previous[selectedBase + index];
        }
        if (active != 0u) {
            ++selectedCount; selectedSlots += cluster.triangleCount;
            if (collectStats) {
#if VSM_PARALLEL_STREAM_LOD
                InterlockedAdd(gVSMLODLevelCounts[min(cluster.level, 15u)], 1u);
#else
                RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.statistics));
                InterlockedAdd(statistics[stats + 16u + min(cluster.level, 15u)], 1u);
#endif
            }
            // When !baseGeometry, every active group already marked requests[pageIndex] above.
            if (baseGeometry && !resident && instance.groupCount != 0u && context.requestsEnabled != 0u) {
                VirtualShadowMapLODGroupGPU owner = groups[instance.groupOffset + cluster.group];
                RWStructuredBuffer<uint> requests = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.pageRequests));
                if (requests[owner.pageIndex] == 0u) {
                    InterlockedOr(requests[owner.pageIndex], 1u);
                }
            }
        }
    }
#if VSM_PARALLEL_STREAM_LOD
    if (collectStats) {
        uint3 totals = WaveActiveSum(uint3(selectedCount, selectedSlots, uint(differs)));
        if (WaveIsFirstLane()) {
            RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.statistics));
            if (totals.x != 0u) { InterlockedAdd(statistics[stats + 4u], totals.x); }
            if (totals.y != 0u) { InterlockedAdd(statistics[stats + 5u], totals.y); }
            if (totals.z != 0u) { InterlockedOr(gVSMLODChanged, 1u); }
        }
    } else {
        if (WaveActiveAnyTrue(differs) && WaveIsFirstLane()) { InterlockedOr(gVSMLODChanged, 1u); }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        changed[view * context.instanceCount + instanceIndex] = gVSMLODChanged;
        if (gVSMLODChanged != 0u) {
            uint summaryBase = context.viewCount * context.instanceCount;
            uint compactSlot;
            InterlockedAdd(changed[summaryBase + view], 1u, compactSlot);
            if (compactSlot < kVSMLODCompactChangedPerView) {
                changed[summaryBase + context.viewCount + 1u + view * kVSMLODCompactChangedPerView + compactSlot] = instanceIndex;
            }
            if (changed[summaryBase + context.viewCount] == 0u) { changed[summaryBase + context.viewCount] = 1u; }
        }
    }
    if (collectStats && lane < 16u && gVSMLODLevelCounts[lane] != 0u) {
        RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.statistics));
        InterlockedAdd(statistics[stats + 16u + lane], gVSMLODLevelCounts[lane]);
    }
#else
    changed[view * context.instanceCount + instanceIndex] = differs ? 1u : 0u;
    if (differs) {
        uint summaryBase = context.viewCount * context.instanceCount;
        uint compactSlot;
        InterlockedAdd(changed[summaryBase + view], 1u, compactSlot);
        if (compactSlot < kVSMLODCompactChangedPerView) {
            changed[summaryBase + context.viewCount + 1u + view * kVSMLODCompactChangedPerView + compactSlot] = instanceIndex;
        }
        if (changed[summaryBase + context.viewCount] == 0u) { changed[summaryBase + context.viewCount] = 1u; }
    }
    if (collectStats) {
        RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(context.statistics));
        if (selectedCount != 0u) { InterlockedAdd(statistics[stats + 4u], selectedCount); }
        if (selectedSlots != 0u) { InterlockedAdd(statistics[stats + 5u], selectedSlots); }
    }
#endif
}

bool vsmLODSelected(ShadowPush push, uint triangleIndex, uint view)
{
#if !VSM_GPU_LOD
    return true;
#else
    uint handle = vsmCacheMetadata(push, 50u);
    if (handle == 0xffffffffu) { return true; }
    if (triangleIndex >= push.triangleCount) { return false; }
    VirtualShadowMapLODContextGPU context = vsmLODContext(handle);
    if (view >= context.viewCount) { return false; }
    StructuredBuffer<uint> triangleClusters = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.triangleClusters));
    uint cluster = triangleClusters[triangleIndex >> context.triangleClusterShift];
    if (cluster == 0xffffffffu) { return false; }
    if (cluster >= context.alwaysSelectedClusterBase) { return true; }
    StructuredBuffer<uint> selected = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.selected));
    if (context.packedViewMask != 0u) {
        return (selected[cluster] & (1u << view)) != 0u;
    }
    return selected[view * context.clusterCount + cluster] != 0u;
#endif
}

bool vsmLODSelectedRange(ShadowPush push, uint firstTriangle, uint view, uint slotCount = 64u)
{
#if !VSM_GPU_LOD
    return true;
#else
    if (firstTriangle >= push.triangleCount) { return false; }
    VirtualShadowMapLODContextGPU context = vsmLODContext(vsmCacheMetadata(push, 50u));
    if (view >= context.viewCount) { return false; }
    StructuredBuffer<uint> triangleClusters = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.triangleClusters));
    StructuredBuffer<VirtualShadowMapLODClusterGPU> clusters =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapLODClusterGPU>>(context.clusters));
    StructuredBuffer<uint> selected = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.selected));
    // Authored resident triangles and appended meshlets retain their exact
    // ordering; a packed slot range may straddle several LOD cluster ranges.
    uint end = firstTriangle + min(slotCount, push.triangleCount - firstTriangle);
    uint triangle = firstTriangle;
    while (triangle < end) {
        uint slot = triangle >> context.triangleClusterShift;
        uint index = triangleClusters[slot];
        if (index == 0xffffffffu) {
            triangle = (slot + 1u) << context.triangleClusterShift;
            continue;
        }
        if (index >= context.alwaysSelectedClusterBase) { return true; }
        bool isSelected = context.packedViewMask != 0u
            ? ((selected[index] & (1u << view)) != 0u)
            : (selected[view * context.clusterCount + index] != 0u);
        if (isSelected) { return true; }
        VirtualShadowMapLODClusterGPU cluster = clusters[index];
        triangle = cluster.triangleFirst + cluster.triangleCount;
    }
    return false;
#endif
}

bool vsmLODPageChanged(ShadowPush push, uint view, uint2 page, bool coarse)
{
#if !VSM_GPU_LOD
    return false;
#else
    uint handle = vsmCacheMetadata(push, 50u);
    if (handle == 0xffffffffu) { return false; }
    VirtualShadowMapLODContextGPU context = vsmLODContext(handle);
    StructuredBuffer<uint> changed = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.changed));
    uint summaryBase = context.viewCount * context.instanceCount;
    uint changedCount = changed[summaryBase + view];
    if (changedCount == 0u) { return false; }
    if (coarse && push.lightType == 0u) { return true; }
    StructuredBuffer<VirtualShadowMapLODInstanceGPU> instances =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapLODInstanceGPU>>(context.instances));
    StructuredBuffer<ShadowProjection> projections = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjection>>(push.projections));
    ShadowProjection projection = projections[view];
    if (changedCount <= kVSMLODCompactChangedPerView) {
        uint compactBase = summaryBase + context.viewCount + 1u + view * kVSMLODCompactChangedPerView;
        for (uint i = 0u; i < changedCount; ++i) {
            VirtualShadowMapLODInstanceGPU instance = instances[changed[compactBase + i]];
            uint4 rectangle;
            if (vsmChangedBoundRect(instance.boundsMin.xyz, instance.boundsMax.xyz, projection, rectangle) &&
                all(page >= rectangle.xy) && all(page <= rectangle.zw)) { return true; }
        }
        return false;
    }
    for (uint instanceIndex = 0u; instanceIndex < context.dispatchInstanceCount; ++instanceIndex) {
        if (changed[view * context.instanceCount + instanceIndex] == 0u) { continue; }
        VirtualShadowMapLODInstanceGPU instance = instances[instanceIndex];
        uint4 rectangle;
        if (vsmChangedBoundRect(instance.boundsMin.xyz, instance.boundsMax.xyz, projection, rectangle) &&
            all(page >= rectangle.xy) && all(page <= rectangle.zw)) { return true; }
    }
    return false;
#endif
}

void vsmLODPublishChangedCasters(uint threadIndex, ShadowPush push)
{
#if VSM_GPU_LOD
    uint handle = vsmCacheMetadata(push, 50u);
    if (handle == 0xffffffffu || (push.cacheMode & 1u) == 0u) { return; }
    VirtualShadowMapLODContextGPU context = vsmLODContext(handle);
    if (threadIndex >= context.dispatchInstanceCount) { return; }
    StructuredBuffer<uint> changed = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.changed));
    uint summaryBase = context.viewCount * context.instanceCount;
    if (changed[summaryBase + context.viewCount] == 0u) { return; }
    bool differs = false;
    for (uint view = 0u; view < context.viewCount; ++view) {
        if (changed[summaryBase + view] != 0u &&
            changed[view * context.instanceCount + threadIndex] != 0u) {
            differs = true;
            break;
        }
    }
    uint waveTotal = WaveActiveSum(differs ? 1u : 0u);
    if (WaveIsFirstLane() && waveTotal != 0u) {
        vsmCacheAdd(push, kVSMCacheLODChangedCasters, waveTotal);
    }
#endif
}
