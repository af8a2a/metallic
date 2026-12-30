// Shared VSM stage implementation unit included by VirtualShadowMaps stage modules.

#include "PermutationDefaults.slang"


groupshared float3 g_vsmClusterMinimum, g_vsmClusterMaximum;
groupshared uint g_vsmClusterValid, g_vsmClusterLevelMask;

public void vsmBuildPageHierarchy(uint index, ShadowPush push)
{
#if VSM_DIRTY_PAGE_HIERARCHY
    uint bitsetWords = (push.totalPages + 31u) / 32u;
    if (index >= bitsetWords) { return; }
    StructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.statistics));
    if (statistics[16] == 0u && (push.cacheMode & 32u) == 0u) { return; }
    RWStructuredBuffer<uint> owners = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.owners));
    uint bits = owners[vsmClusterPageBitsetOffset(push) + index];
    uint pageStride = push.virtualPagesPerAxis * push.virtualPagesPerAxis;
    uint paddedAxis = vsmPageHierarchyAxis(push);
    while (bits != 0u) {
        uint page = index * 32u + uint(firstbitlow(bits));
        bits &= bits - 1u;
        // Admit/Assign publish only resident, admitted, dirty fine-page bits.
        uint level = page / pageStride;
        uint axis = push.lightType == 0u ? push.virtualPagesPerAxis : max(1u, push.virtualPagesPerAxis >> level);
        uint localPage = page % pageStride;
        uint2 xy = uint2(localPage % axis, localPage / axis);
        uint base = vsmPageHierarchyOffset(push) + level * vsmPageHierarchyLevelWords(push);
        InterlockedMin(owners[base], xy.x);
        InterlockedMin(owners[base + 1u], xy.y);
        InterlockedMax(owners[base + 2u], xy.x);
        InterlockedMax(owners[base + 3u], xy.y);
        uint mipOffset = base + 4u;
        for (uint mipAxis = paddedAxis >> 1u; mipAxis != 0u; mipAxis >>= 1u) {
            xy >>= 1u;
            uint previous;
            InterlockedOr(owners[mipOffset + xy.y * mipAxis + xy.x], 1u, previous);
            // The first writer propagates to the root. The dispatch publication
            // barrier completes that writer before any cluster consumes nodes.
            if (previous != 0u) { break; }
            mipOffset += mipAxis * mipAxis;
        }
    }
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void vsmBuildPageHierarchyMain(uint3 id : SV_DispatchThreadID,
#if VSM_BATCHED_BUILD_RASTER
    uniform ShadowPush batchPush)
#else
    uniform ShadowPush push)
#endif
{
#if VSM_BATCHED_BUILD_RASTER
    uint3 group = uint3(id.x / 64u, id.y, 0u);
    ShadowPush push;
    if (!vsmBatchComputePush(group, batchPush, push)) { return; }
    id = uint3(group.x * 64u + id.x % 64u, 0u, 0u);
#endif
    vsmBuildPageHierarchy(id.x, push);
}

#if VSM_DIRTY_PAGE_HIERARCHY
public bool vsmHierarchyOverlaps(int2 first, int2 last, ShadowProjection projection, ShadowPush push,
    bool recordDiagnostics = true)
{
    StructuredBuffer<uint> owners = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.owners));
    uint base = vsmPageHierarchyOffset(push) + projection.page.z * vsmPageHierarchyLevelWords(push);
    uint2 low = uint2(owners[base], owners[base + 1u]);
    uint2 high = uint2(owners[base + 2u], owners[base + 3u]);
    bool empty = any(low > high) || any(uint2(last) < low) || any(uint2(first) > high);
#if VSM_WORKLOAD_DIAGNOSTICS
    if (recordDiagnostics) {
        vsmBuildDiagnosticAdd(push, kVSMBuildDiagnosticClusterLevelTests, 1u);
        vsmBuildDiagnosticAdd(push, kVSMBuildDiagnosticClusterHierarchyLevelTests, 1u);
        vsmBuildDiagnosticAdd(push, kVSMBuildDiagnosticClusterHierarchyBoundsRejects, empty ? 1u : 0u);
    }
#endif
    if (empty) {
#if VSM_WORKLOAD_DIAGNOSTICS
        if (recordDiagnostics) { vsmBuildDiagnosticAdd(push, kVSMBuildDiagnosticClusterEmptyLevels, 1u); }
#endif
        return false;
    }
    uint2 clippedFirst = max(uint2(first), low), clippedLast = min(uint2(last), high);
    uint2 span = clippedLast - clippedFirst;
    uint maxSpan = max(span.x, span.y);
    // Inclusive extent <= 2^mip intersects at most two aligned cells per axis.
    uint mip = maxSpan == 0u ? 0u : uint(firstbithigh(maxSpan)) + 1u;
    uint nodeTests = 0u;
    uint flags = 0u;
    if (mip == 0u) {
        uint page = projection.page.x + clippedFirst.y * projection.page.y + clippedFirst.x;
        flags = owners[vsmClusterPageBitsetOffset(push) + (page >> 5u)] & (1u << (page & 31u));
        nodeTests = 1u;
    } else {
        uint paddedAxis = vsmPageHierarchyAxis(push);
        uint axis = paddedAxis >> mip;
        uint offset = base + 4u + vsmPageHierarchyMipOffset(paddedAxis, mip);
        uint2 start = clippedFirst >> mip, end = clippedLast >> mip;
        for (uint y = start.y; y <= end.y; ++y) {
            for (uint x = start.x; x <= end.x; ++x) {
                flags |= owners[offset + y * axis + x];
                ++nodeTests;
            }
        }
    }
#if VSM_WORKLOAD_DIAGNOSTICS
    if (recordDiagnostics) {
        vsmBuildDiagnosticAdd(push, kVSMBuildDiagnosticClusterHierarchyNodeTests, nodeTests);
        vsmBuildDiagnosticAdd(push, flags != 0u ? kVSMBuildDiagnosticClusterPageHits : kVSMBuildDiagnosticClusterEmptyLevels, 1u);
    }
#endif
    return flags != 0u;
}
#endif

#if VSM_STATIC_PAGE_HZB
bool vsmClusterVisibleInStaticHZB(int2 first, int2 last, float3 minimum, float3 maximum,
    ShadowProjection projection, StructuredBuffer<uint4> pages, ShadowPush push, bool afterStaticRaster)
{
    // Query only on a broad-phase hit. Bound the extra work on large clusters;
    // keeping a level falls back to the original per-triangle page enumeration.
    if (any(last - first >= 4)) { return true; }
    bool tested = false;
    for (int y = first.y; y <= last.y; ++y) {
        for (int x = first.x; x <= last.x; ++x) {
            uint2 xy = uint2(x, y);
            uint4 entry = pages[projection.page.x + xy.y * projection.page.y + xy.x];
            if ((entry.y & 2u) == 0u || (entry.w & (afterStaticRaster ? 2u : 10u)) == 0u) { continue; }
            // Build can use only retained static depth. After static Raster and
            // its HZB update, newly rendered complete pages also certify occlusion.
            if ((entry.w & (afterStaticRaster ? 4u : 12u)) != 4u) { return true; }
#if VSM_WORKLOAD_DIAGNOSTICS
            if (afterStaticRaster) {
                if (!tested) { vsmWorkAdd(push, kVSMWorkRasterHZBClusterLevelTests, 1u); }
            } else { vsmBuildDiagnosticAdd(push, kVSMBuildDiagnosticHZBPageTests, 1u); }
#endif
            tested = true;
            if (!vsmStaticPageHidesBounds(push, projection, xy, entry.x, minimum, maximum)) { return true; }
        }
    }
#if VSM_WORKLOAD_DIAGNOSTICS
    if (afterStaticRaster) { vsmWorkAdd(push, kVSMWorkRasterHZBRejectedLevels, uint(tested)); }
    else { vsmBuildDiagnosticAdd(push, kVSMBuildDiagnosticHZBLevelRejects, uint(tested)); }
#endif
    // A positive HMip node may contain no exact dirty pages in this rectangle.
    // Keep its original decision unless we actually proved occlusion.
    return !tested;
}

#if VSM_CLUSTER_HZB
[shader("compute")]
[numthreads(64, 1, 1)]
void vsmCullDynamicClustersHZBMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex,
#if VSM_BATCHED_BUILD_RASTER
    uniform ShadowPush batchPush)
#else
    uniform ShadowPush push)
#endif
{
#if VSM_BATCHED_BUILD_RASTER
    ShadowPush push;
    if (!vsmBatchComputePush(group, batchPush, push)) { return; }
#endif
    uint cluster = push.workBase + group.x;
    uint firstTriangle = cluster * 64u;
    if (lane == 0u) {
        uint dynamicBits = loadVirtualShadowMapDynamicMaskWord(push.geometry, cluster * 2u);
        if (push.triangleCount - firstTriangle > 32u) {
            dynamicBits |= loadVirtualShadowMapDynamicMaskWord(push.geometry, cluster * 2u + 1u);
        }
        g_vsmClusterLevelMask = 0xffffffffu;
        g_vsmClusterValid = 0u;
        if (dynamicBits != 0u) {
            float3 minimum, maximum;
            g_vsmClusterValid = uint(vsmLoadClusterBounds(push.geometry, firstTriangle, minimum, maximum));
            g_vsmClusterMinimum = minimum;
            g_vsmClusterMaximum = maximum;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_vsmClusterValid != 0u && lane <= push.clipmapCount && vsmLODSelectedRange(push, firstTriangle, lane)) {
        StructuredBuffer<ShadowProjection> projections = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjection>>(push.projections));
        StructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.pages));
        ShadowProjection projection = projections[lane];
        float3 minimum = g_vsmClusterMinimum, maximum = g_vsmClusterMaximum;
        // Enumerate a superset of the pages Build can emit for any enclosed
        // triangle. The coarse level always covers one physical page.
        float2 x = vsmHZBProjectedRange(minimum, maximum, projection.rowX);
        float2 y = vsmHZBProjectedRange(minimum, maximum, projection.rowY);
        float2 lo = float2(x.x, y.x), hi = float2(x.y, y.y);
        if (all(isfinite(lo)) && all(isfinite(hi)) && all(lo <= 1.0) && all(hi >= -1.0)) {
            int axis = int(projection.page.y);
            int2 first = min(int2(floor(saturate(lo * 0.5 + 0.5) * float(axis))), int2(axis - 1));
            int2 last = min(int2(floor(saturate(hi * 0.5 + 0.5) * float(axis))), int2(axis - 1));
            if (!vsmClusterVisibleInStaticHZB(first, last, minimum, maximum, projection, pages, push, true)) {
                InterlockedAnd(g_vsmClusterLevelMask, ~(1u << lane));
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        RWStructuredBuffer<uint> visibility = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(vsmCacheMetadata(push, 40u)));
        visibility[cluster] = g_vsmClusterLevelMask;
    }
}
#endif
#endif

bool vsmClusterNeedsLevel(float3 minimum, float3 maximum, ShadowProjection projection,
    StructuredBuffer<uint4> pages, ShadowPush push)
{
    int axis = int(projection.page.y);
    int2 first, last;
#if !VSM_DIRECTIONAL_BUILD
    if (projection.metric.w > 0.5) {
        float2 lo = float2(1e30), hi = -lo;
        uint outsideMask = 63u;
        bool anyBehindNear = false;
        bool allBehindNear = true;
        for (uint corner = 0u; corner < 8u; ++corner) {
            float3 position = float3((corner & 1u) != 0u ? maximum.x : minimum.x,
                (corner & 2u) != 0u ? maximum.y : minimum.y,
                (corner & 4u) != 0u ? maximum.z : minimum.z);
            float4 clip = vsmProjectClip(position, projection);
            outsideMask &= vsmClipOutcode(clip);
            bool behind = clip.w <= projection.originNear.w;
            anyBehindNear = anyBehindNear || behind;
            allBehindNear = allBehindNear && behind;
            if (!behind) {
                float2 projected = clip.xy / clip.w;
                lo = min(lo, projected); hi = max(hi, projected);
            }
        }
        if (outsideMask != 0u || allBehindNear) {
#if VSM_WORKLOAD_DIAGNOSTICS
            vsmRecordClusterLevel(push, 0u, kVSMBuildDiagnosticClusterOutsideLevels);
#endif
            return false;
        }
        if (anyBehindNear) {
            // Crossing the near plane expands the scan to the whole level.
            // The scan below records its single hit or miss, including actual loads.
            first = int2(0);
            last = int2(axis - 1);
        } else {
            float guard = 2.0 / float(axis);
            if (any(hi < -1.0 - guard) || any(lo > 1.0 + guard)) {
#if VSM_WORKLOAD_DIAGNOSTICS
                vsmRecordClusterLevel(push, 0u, kVSMBuildDiagnosticClusterOutsideLevels);
#endif
                return false;
            }
            first = clamp(int2(floor(saturate(lo * 0.5 + 0.5) * float(axis))) - 1, int2(0), int2(axis - 1));
            last = clamp(int2(floor(saturate(hi * 0.5 + 0.5) * float(axis))) + 1, int2(0), int2(axis - 1));
        }
    } else
#endif
    {
        float3 lo, hi;
        vsmOrthoAABBBounds(minimum, maximum, projection, lo, hi);
        // Expand independently of the world-space bound to cover projected float
        // rounding and floor-to-page boundaries.
        float guard = 2.0 / float(axis);
        if (hi.z < -1e-4 || lo.z > 1.0 + 1e-4 || any(hi.xy < -1.0 - guard) || any(lo.xy > 1.0 + guard)) {
#if VSM_WORKLOAD_DIAGNOSTICS
            vsmRecordClusterLevel(push, 0u, kVSMBuildDiagnosticClusterOutsideLevels);
#endif
            return false;
        }
        first = clamp(int2(floor(saturate(lo.xy * 0.5 + 0.5) * float(axis))) - 1, int2(0), int2(axis - 1));
        last = clamp(int2(floor(saturate(hi.xy * 0.5 + 0.5) * float(axis))) + 1, int2(0), int2(axis - 1));
    }
#if VSM_DIRTY_PAGE_HIERARCHY
#if VSM_STATIC_PAGE_HZB
    if (!vsmHierarchyOverlaps(first, last, projection, push)) { return false; }
    return vsmClusterVisibleInStaticHZB(first, last, minimum, maximum, projection, pages, push, false);
#else
    return vsmHierarchyOverlaps(first, last, projection, push);
#endif
#else
    StructuredBuffer<uint> bitset = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.owners));
    uint offset = vsmClusterPageBitsetOffset(push);
    uint cachedWord = 0xffffffffu, rawWord = 0u;
#if VSM_WORKLOAD_DIAGNOSTICS
    uint wordTests = 0u;
#endif
    for (int y = first.y; y <= last.y; ++y) {
        uint firstPage = projection.page.x + uint(y * axis + first.x);
        uint lastPage = projection.page.x + uint(y * axis + last.x);
        uint firstWord = firstPage >> 5u, lastWord = lastPage >> 5u;
        for (uint word = firstWord; word <= lastWord; ++word) {
            // Row ranges advance monotonically. Keep the unmasked word when
            // an unaligned next row shares it (for example a 127-page axis).
            if (word != cachedWord) {
                rawWord = bitset[offset + word];
                cachedWord = word;
#if VSM_WORKLOAD_DIAGNOSTICS
                ++wordTests;
#endif
            }
            uint bits = rawWord;
            if (word == firstWord) { bits &= 0xffffffffu << (firstPage & 31u); }
            if (word == lastWord) { bits &= 0xffffffffu >> (31u - (lastPage & 31u)); }
            if (bits != 0u) {
#if VSM_WORKLOAD_DIAGNOSTICS
                vsmRecordClusterLevel(push, wordTests, kVSMBuildDiagnosticClusterPageHits);
#endif
#if VSM_STATIC_PAGE_HZB
                return vsmClusterVisibleInStaticHZB(first, last, minimum, maximum, projection, pages, push, false);
#else
                return true;
#endif
            }
        }
    }
#if VSM_WORKLOAD_DIAGNOSTICS
    vsmRecordClusterLevel(push, wordTests, kVSMBuildDiagnosticClusterEmptyLevels);
#endif
    return false;
#endif
}

uint vsmCullCluster(uint firstTriangle, uint lane, ShadowPush push,
    StructuredBuffer<ShadowProjection> projections, StructuredBuffer<uint4> pages,
    bool singleWaveGroup = false, uint allowedLevelMask = 0xffffffffu, bool lodPreChecked = false)
{
    uint clusterLevel = vsmFineViewForLane(push, lane);
    bool levelAllowed = clusterLevel < push.clipmapCount && ((allowedLevelMask & (1u << clusterLevel)) != 0u);
#if !VSM_WORKLOAD_DIAGNOSTICS
    // Single-barrier Warp-0 fast path (zero barriers and zero LDS when a
    // 32-thread compact group fits inside one hardware wave).
    uint laneCount = WaveGetLaneCount();
    if (laneCount >= 8u && push.clipmapCount <= laneCount) {
        uint waveMask = 0u;
        if (lane < laneCount) {
            float3 minimum = float3(0.0), maximum = float3(0.0);
            bool valid = false;
            if (lane == 0u) {
                valid = vsmLoadClusterBounds(push.geometry, firstTriangle, minimum, maximum);
            }
            valid = WaveReadLaneFirst(valid);
            if (valid) {
                minimum = WaveReadLaneFirst(minimum);
                maximum = WaveReadLaneFirst(maximum);
                bool levelHit = false;
#if !VSM_DIRECTIONAL_BUILD && VSM_DIRTY_PAGE_HIERARCHY && !VSM_STATIC_PAGE_HZB
                if (push.lightType != 0u) {
                    ShadowProjection proj0 = projections[0];
                    uint corner = lane & 7u;
                    float3 pos = float3((corner & 1u) != 0u ? maximum.x : minimum.x,
                        (corner & 2u) != 0u ? maximum.y : minimum.y,
                        (corner & 4u) != 0u ? maximum.z : minimum.z);
                    float4 clip = vsmProjectClip(pos, proj0);
                    uint outsideMask = WaveActiveBitAnd(vsmClipOutcode(clip));
                    bool behind = clip.w <= proj0.originNear.w;
                    bool allBehindNear = WaveActiveAllTrue(behind);
                    bool anyBehindNear = WaveActiveAnyTrue(behind);
                    float2 projected = behind ? float2(0.0) : (clip.xy / clip.w);
                    float2 lo = WaveActiveMin(behind ? float2(1e30) : projected);
                    float2 hi = WaveActiveMax(behind ? float2(-1e30) : projected);
                    if (outsideMask == 0u && !allBehindNear && levelAllowed &&
                        (lodPreChecked || vsmLODSelectedRange(push, firstTriangle, clusterLevel))) {
                        ShadowProjection projection = projections[clusterLevel];
                        int axis = int(projection.page.y);
                        int2 first, last;
                        bool inBounds = true;
                        if (anyBehindNear) {
                            first = int2(0);
                            last = int2(axis - 1);
                        } else {
                            float guard = 2.0 / float(axis);
                            if (any(hi < -1.0 - guard) || any(lo > 1.0 + guard)) {
                                inBounds = false;
                            } else {
                                first = clamp(int2(floor(saturate(lo * 0.5 + 0.5) * float(axis))) - 1, int2(0), int2(axis - 1));
                                last = clamp(int2(floor(saturate(hi * 0.5 + 0.5) * float(axis))) + 1, int2(0), int2(axis - 1));
                            }
                        }
                        if (inBounds) {
                            levelHit = vsmHierarchyOverlaps(first, last, projection, push);
                        }
                    }
                } else
#endif
                if (levelAllowed && (lodPreChecked || vsmLODSelectedRange(push, firstTriangle, clusterLevel))) {
                    levelHit = vsmClusterNeedsLevel(minimum, maximum, projections[clusterLevel], pages, push);
                }
                waveMask = WaveActiveBitOr(levelHit ? (1u << clusterLevel) : 0u);
            }
            if (!singleWaveGroup || laneCount < 32u) {
                if (lane == 0u) { g_vsmClusterLevelMask = waveMask; }
            }
        }
        if (singleWaveGroup && laneCount >= 32u) {
            return waveMask;
        }
        GroupMemoryBarrierWithGroupSync();
        return g_vsmClusterLevelMask;
    }
#endif
    if (lane == 0u) {
#if VSM_WORKLOAD_DIAGNOSTICS
        vsmBuildDiagnosticAdd(push, kVSMBuildDiagnosticClusterGroups, 1u);
#endif
        g_vsmClusterLevelMask = 0u;
        float3 minimum, maximum;
        g_vsmClusterValid = vsmLoadClusterBounds(push.geometry, firstTriangle,
            minimum, maximum) ? 1u : 0u;
        g_vsmClusterMinimum = minimum;
        g_vsmClusterMaximum = maximum;
#if VSM_WORKLOAD_DIAGNOSTICS
        vsmBuildDiagnosticAdd(push, kVSMBuildDiagnosticClusterBoundsValidGroups, g_vsmClusterValid);
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_vsmClusterValid == 0u) { return 0u; }
#if VSM_WORKLOAD_DIAGNOSTICS
    // Keep the predicate's diagnostic side effects inside the lane/valid guard.
    if (levelAllowed && (lodPreChecked || vsmLODSelectedRange(push, firstTriangle, clusterLevel))) {
        if (vsmClusterNeedsLevel(g_vsmClusterMinimum, g_vsmClusterMaximum, projections[clusterLevel], pages, push)) {
            InterlockedOr(g_vsmClusterLevelMask, 1u << clusterLevel);
        }
    }
#else
    if (levelAllowed && (lodPreChecked || vsmLODSelectedRange(push, firstTriangle, clusterLevel)) &&
        vsmClusterNeedsLevel(g_vsmClusterMinimum, g_vsmClusterMaximum, projections[clusterLevel], pages, push)) {
        InterlockedOr(g_vsmClusterLevelMask, 1u << clusterLevel);
    }
#endif
    GroupMemoryBarrierWithGroupSync();
    uint levelMask = g_vsmClusterLevelMask;
#if VSM_WORKLOAD_DIAGNOSTICS
    if (lane == 0u && levelMask != 0u) { vsmBuildDiagnosticAdd(push, kVSMBuildDiagnosticClusterSurvivingGroups, 1u); }
#endif
    return levelMask;
}

#if VSM_COMPACT_BUILD
#if VSM_INSTANCE_BUILD
struct VSMInstanceRange
{
    float3 minimum;
    uint first;
    float3 maximum;
    uint count;
};

bool vsmInstanceNeedsLevel(VSMInstanceRange instance, ShadowProjection projection, ShadowPush push)
{
    StructuredBuffer<uint> owners = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.owners));
    uint base = vsmPageHierarchyOffset(push) + projection.page.z * vsmPageHierarchyLevelWords(push);
    uint2 low = uint2(owners[base], owners[base + 1u]);
    uint2 high = uint2(owners[base + 2u], owners[base + 3u]);
    if (any(low > high)) { return false; }
    if (any(instance.minimum > instance.maximum)) { return true; }
    int axis = int(projection.page.y);
    float guard = 2.0 / float(axis);
    int2 first, last;
    if (projection.metric.w > 0.5) {
        float2 lo = float2(1e30), hi = -lo;
        uint outsideMask = 63u;
        bool anyBehindNear = false;
        bool allBehindNear = true;
        for (uint corner = 0u; corner < 8u; ++corner) {
            float3 position = float3((corner & 1u) != 0u ? instance.maximum.x : instance.minimum.x,
                (corner & 2u) != 0u ? instance.maximum.y : instance.minimum.y,
                (corner & 4u) != 0u ? instance.maximum.z : instance.minimum.z);
            float4 clip = vsmProjectClip(position, projection);
            outsideMask &= vsmClipOutcode(clip);
            bool behind = clip.w <= projection.originNear.w;
            anyBehindNear = anyBehindNear || behind;
            allBehindNear = allBehindNear && behind;
            if (!behind) {
                float2 projected = clip.xy / clip.w;
                lo = min(lo, projected); hi = max(hi, projected);
            }
        }
        if (outsideMask != 0u || allBehindNear) { return false; }
        if (anyBehindNear) { return true; }
        if (any(hi < -1.0 - guard) || any(lo > 1.0 + guard)) { return false; }
        first = clamp(int2(floor(saturate(lo * 0.5 + 0.5) * float(axis))) - 1, int2(0), int2(axis - 1));
        last = clamp(int2(floor(saturate(hi * 0.5 + 0.5) * float(axis))) + 1, int2(0), int2(axis - 1));
    } else {
        // Use the same projection order and one-page rounding guard as cluster culling.
        float3 lo, hi;
        vsmOrthoAABBBounds(instance.minimum, instance.maximum, projection, lo, hi);
        if (hi.z < -1e-4 || lo.z > 1.0 + 1e-4 || any(hi.xy < -1.0 - guard) || any(lo.xy > 1.0 + guard)) { return false; }
        if (projection.page.w == 0u) {
            float minTexels = asfloat(vsmCacheMetadata(push, kVSMMinInstanceTexelsBits));
            if (minTexels > 0.0) {
                float2 texelSpan = (hi.xy - lo.xy) * (0.5 * float(axis * push.pageSize));
                if (max(texelSpan.x, texelSpan.y) < minTexels) { return false; }
            }
        }
        first = clamp(int2(floor(saturate(lo.xy * 0.5 + 0.5) * float(axis))) - 1, int2(0), int2(axis - 1));
        last = clamp(int2(floor(saturate(hi.xy * 0.5 + 0.5) * float(axis))) + 1, int2(0), int2(axis - 1));
    }
    return vsmHierarchyOverlaps(first, last, projection, push, false);
}

groupshared uint g_vsmInstanceTicketBase;
groupshared uint g_vsmEmitWarpCounts[4];

void vsmEmitInstanceRange(uint first, uint end, uint lane, ShadowPush push, uint instanceLevelMask = 0xffffffu)
{
    uint allLevelsMask = push.clipmapCount >= 24u ? 0xffffffu : ((1u << push.clipmapCount) - 1u);
    uint activeMask = instanceLevelMask & allLevelsMask;
    if (activeMask == 0u || first >= end) { return; }
    uint clusterFirst = first >> 6u;
    uint count = ((end - 1u) >> 6u) - clusterFirst + 1u;
    RWStructuredBuffer<uint> candidates = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.owners));
    uint offset = vsmCompactCandidateOffset(push);
#if VSM_GPU_LOD
    uint lodHandle = vsmCacheMetadata(push, 50u);
    if (lodHandle != 0xffffffffu) {
        VirtualShadowMapLODContextGPU lodCtx = vsmLODContext(lodHandle);
        StructuredBuffer<uint> triangleClusters =
            resolveUniform(ResourceHandle<StructuredBuffer<uint>>(lodCtx.triangleClusters));
        StructuredBuffer<uint> selected =
            resolveUniform(ResourceHandle<StructuredBuffer<uint>>(lodCtx.selected));
        uint laneCount = WaveGetLaneCount();
        uint warpIndex = lane / laneCount;
        uint warpCount = 64u / laneCount;
        for (uint chunk = 0u; chunk < count; chunk += 64u) {
            uint j = chunk + lane;
            uint slotFirst = 0u;
            uint slotLen = 0u;
            uint clusterMask = 0u;
            if (j < count) {
                uint aligned = (clusterFirst + j) * 64u;
                slotFirst = max(aligned, first);
                uint slotEnd = aligned + min(end - aligned, 64u);
                slotLen = slotEnd - slotFirst;
                uint s0 = slotFirst >> lodCtx.triangleClusterShift;
                uint s1 = (slotEnd - 1u) >> lodCtx.triangleClusterShift;
                if (s0 == s1) {
                    uint cid = triangleClusters[s0];
                    if (cid != 0xffffffffu) {
                        if (cid >= lodCtx.alwaysSelectedClusterBase) {
                            clusterMask = activeMask;
                        } else if (lodCtx.packedViewMask != 0u) {
                            clusterMask = activeMask & selected[cid];
                        } else {
                            uint m = activeMask;
                            while (m != 0u) {
                                uint lv = uint(firstbitlow(m));
                                m &= m - 1u;
                                if (lv < lodCtx.viewCount && selected[lv * lodCtx.clusterCount + cid] != 0u) {
                                    clusterMask |= (1u << lv);
                                }
                            }
                        }
                    }
                } else {
                    uint m = activeMask;
                    while (m != 0u) {
                        uint lv = uint(firstbitlow(m));
                        m &= m - 1u;
                        if (vsmLODSelectedRange(push, slotFirst, lv, slotLen)) {
                            clusterMask |= (1u << lv);
                        }
                    }
                }
            }
            bool keep = clusterMask != 0u;
            uint warpPrefix = WavePrefixCountBits(keep);
            uint warpTotal = WaveActiveCountBits(keep);
            if (WaveIsFirstLane()) { g_vsmEmitWarpCounts[warpIndex] = warpTotal; }
            GroupMemoryBarrierWithGroupSync();
            uint chunkTotal = 0u;
            uint warpOffset = 0u;
            for (uint w = 0u; w < warpCount; ++w) {
                if (w < warpIndex) { warpOffset += g_vsmEmitWarpCounts[w]; }
                chunkTotal += g_vsmEmitWarpCounts[w];
            }
            if (chunkTotal != 0u) {
                if (lane == 0u) {
                    uint slot;
                    InterlockedAdd(candidates[offset], chunkTotal, slot);
                    g_vsmInstanceTicketBase = slot;
                    RWStructuredBuffer<uint> arguments = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.arguments));
                    uint stop = slot + chunkTotal;
                    for (uint i = slot; i < stop;) {
                        uint bin = i / 65535u;
                        uint remaining = min(stop - i, 65535u - i % 65535u);
                        InterlockedMax(arguments[(push.batchCount + push.coarseBatchCount + bin) * 3u], i % 65535u + remaining);
                        i += remaining;
                    }
#if VSM_WORKLOAD_DIAGNOSTICS
                    vsmBuildDiagnosticAdd(push, kVSMBuildDiagnosticInstanceClusterTickets, chunkTotal);
#endif
                }
                GroupMemoryBarrierWithGroupSync();
                if (keep) {
                    uint ticket = offset + 1u + (g_vsmInstanceTicketBase + warpOffset + warpPrefix) * 2u;
                    candidates[ticket] = slotFirst;
                    candidates[ticket + 1u] = slotLen | (clusterMask << 8u);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        return;
    }
#endif
    if (lane == 0u) {
        uint slot;
        InterlockedAdd(candidates[offset], count, slot);
        g_vsmInstanceTicketBase = slot;
        RWStructuredBuffer<uint> arguments = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.arguments));
        // Contiguous reservations have no holes; publish the high-water mark in each indirect bin.
        uint stop = slot + count;
        for (uint i = slot; i < stop;) {
            uint bin = i / 65535u;
            uint remaining = min(stop - i, 65535u - i % 65535u);
            InterlockedMax(arguments[(push.batchCount + push.coarseBatchCount + bin) * 3u], i % 65535u + remaining);
            i += remaining;
        }
#if VSM_WORKLOAD_DIAGNOSTICS
        vsmBuildDiagnosticAdd(push, kVSMBuildDiagnosticInstanceClusterTickets, count);
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint j = lane; j < count; j += 64u) {
        uint aligned = (clusterFirst + j) * 64u;
        uint slotFirst = max(aligned, first);
        uint slotEnd = aligned + min(end - aligned, 64u);
        uint ticket = offset + 1u + (g_vsmInstanceTicketBase + j) * 2u;
        candidates[ticket] = slotFirst;
        candidates[ticket + 1u] = (slotEnd - slotFirst) | (activeMask << 8u);
    }
    // A hierarchy group may emit several consecutive instances using this reservation.
#if VSM_HIERARCHY_HZB
    GroupMemoryBarrierWithGroupSync();
#endif
}
#endif
#if VSM_INSTANCE_BUILD
[shader("compute")]
[numthreads(64, 1, 1)]
#else
[shader("compute")]
[numthreads(32, 1, 1)]
#endif
void vsmCompactMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex,
#if VSM_BATCHED_BUILD_RASTER
    uniform ShadowPush batchPush)
#else
    uniform ShadowPush push)
#endif
{
#if VSM_BATCHED_BUILD_RASTER
    ShadowPush push;
    if (!vsmBatchComputePush(group, batchPush, push)) { return; }
#endif
#if VSM_INSTANCE_BUILD
    StructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.statistics));
    uint input = push.workBase + group.x;
#if VSM_HIERARCHY_HZB
    if ((push.cacheMode & 1u) != 0u) {
        if (statistics[16] != 0u) { vsmVisitHZBSubtree(input * kVSMHierarchyHZBTreeStride, lane, false, push); }
        return;
    }
#endif
    uint first, end;
    uint emitLevelMask = 0xffffffu;
    if (statistics[16] == 0u) {
        if ((push.cacheMode & 32u) == 0u || input >= vsmCacheMetadata(push, kVSMCacheMergeClusterCount)) { return; }
        first = vsmMergeCluster(push, input).x;
        end = first + min(push.triangleCount - first, 64u);
    } else {
        if (input >= vsmCacheMetadata(push, kVSMCacheInstanceCount)) { return; }
        StructuredBuffer<VSMInstanceRange> instances = resolveUniform(ResourceHandle<StructuredBuffer<VSMInstanceRange>>(
            vsmCacheMetadata(push, kVSMCacheInstanceTable)));
        VSMInstanceRange instance = instances[input];
        StructuredBuffer<ShadowProjection> projections = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjection>>(push.projections));
        uint level = vsmFineViewForLane(push, lane);
        uint laneCount = WaveGetLaneCount();
        if (push.clipmapCount <= laneCount) {
            if (lane < laneCount) {
                bool hit = instance.count != 0u && level < push.clipmapCount &&
                    vsmInstanceNeedsLevel(instance, projections[level], push);
                uint mask = WaveActiveBitOr(hit ? (1u << level) : 0u);
                if (lane == 0u) { g_vsmClusterLevelMask = mask; }
            }
            GroupMemoryBarrierWithGroupSync();
        } else {
            if (lane == 0u) { g_vsmClusterLevelMask = 0u; }
            GroupMemoryBarrierWithGroupSync();
            if (instance.count != 0u && level < push.clipmapCount && vsmInstanceNeedsLevel(instance, projections[level], push)) {
                InterlockedOr(g_vsmClusterLevelMask, 1u << level);
            }
            GroupMemoryBarrierWithGroupSync();
        }
#if VSM_WORKLOAD_DIAGNOSTICS
        if (lane == 0u) {
            vsmBuildDiagnosticAdd(push, kVSMBuildDiagnosticInstanceTests, 1u);
            vsmBuildDiagnosticAdd(push, kVSMBuildDiagnosticInstanceRejects, uint(g_vsmClusterLevelMask == 0u));
        }
#endif
        if (g_vsmClusterLevelMask == 0u) { return; }
        emitLevelMask = g_vsmClusterLevelMask;
        first = instance.first;
        end = first + instance.count;
    }
    vsmEmitInstanceRange(first, end, lane, push, emitLevelMask);
#else
    // 32-thread compact: each group screens one 64-triangle cluster across
    // all clipmap levels (clipmapCount <= 12 <= 32) without an idle second warp.
    uint firstTriangle = push.workBase + group.x * 64u;
    if (firstTriangle >= push.triangleCount || push.enabled == 0u) { return; }
    StructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.statistics));
    if (statistics[16] == 0u && (push.cacheMode & 32u) == 0u) { return; }
    StructuredBuffer<ShadowProjection> projections = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjection>>(push.projections));
    StructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.pages));
    if (statistics[16] == 0u) {
        uint cluster = firstTriangle >> 6u;
        if (cluster >= vsmCacheMetadata(push, kVSMCacheMergeClusterCount)) { return; }
        firstTriangle = vsmMergeCluster(push, cluster).x;
    }
    uint levelMask = vsmCullCluster(firstTriangle, lane, push, projections, pages, true);
    if (lane == 0u && levelMask != 0u) {
        RWStructuredBuffer<uint> candidates = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.owners));
        uint offset = vsmCompactCandidateOffset(push);
        uint slot;
        InterlockedAdd(candidates[offset], 1u, slot);
        // At most one candidate per source group: the full source-cluster
        // capacity bounds this append and every indirect bin to 65535 groups.
        candidates[offset + 1u + slot * 2u] = firstTriangle;
        candidates[offset + 2u + slot * 2u] = levelMask;
        RWStructuredBuffer<uint> arguments = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.arguments));
        uint argument = (push.batchCount + push.coarseBatchCount + slot / 65535u) * 3u;
        InterlockedAdd(arguments[argument], 1u);
    }
#endif
}
#endif

