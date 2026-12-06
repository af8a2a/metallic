// Shared VSM stage implementation unit included by VirtualShadowMaps stage modules.

#include "PermutationDefaults.slang"

#if VSM_ONE_PASS_PROJECTION
// Common filter settings stay in push constants. Only face-specific values
// come from this table; its layout matches ShadowProjectionJob in C++.
struct ShadowProjectionJob
{
    uint pages, statistics, projections, atlas;
    uint filterMode, shadow, debug, physicalPagesX;
    uint clipmapCount, enabled, lightType, projectionFace;
    uint pointFaces, projectionFlags, samplePhase;
    float lightRange, sourceRadius, angularRadius, lodScreenRayLength;
    uint receiverGeometry, receiverLOD;
};

#endif

struct VSMProjectionReceiver
{
    float3 position;
    float linearDepth;
    bool valid;
    float searchLength;
    float3 normal;
    VSMReceiverFootprint footprint;
    bool hasNormal;
#if VSM_ONE_PASS_PROJECTION && VSM_WORKLOAD_DIAGNOSTICS
    uint normalUses;
#endif
};

bool vsmLoadProjectionReceiver(uint2 pixel, ShadowPush push, out VSMProjectionReceiver receiver)
{
    receiver = {};
    ViewConstants view = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(push.view))[0];
    VSMReceiverBasis basis = vsmMakeReceiverBasis(view);
    if (any(pixel >= uint2(basis.viewportSize))) { return false; }
    Texture2D<float> depth = resolveUniform(ResourceHandle<Texture2D<float>>(push.depth));
    receiver.valid = vsmReceiver(int2(pixel), basis, depth, receiver.position, receiver.linearDepth);
#if VSM_PROJECTION_FILTER_MODE == 0 || VSM_PROJECTION_FILTER_MODE == 1
    receiver.searchLength = 0.0;
#else
    receiver.searchLength = vsmSearchLength(receiver.position, receiver.linearDepth, basis, push);
#endif
    return true;
}

bool vsmProjectReceiver(uint3 id, ShadowPush push, inout VSMProjectionReceiver receiver,
    out float visibility, out float4 debugValue, out uint3 filterCounts
#if VSM_OPTIMIZE_PROJECTION_STATISTICS || VSM_ONE_PASS_PROJECTION
    , out uint projectionCounts
#endif
    , bool useGroupCache = false, uint pointFace = 0xffffffffu
)
{
    visibility = 1.0;
    debugValue = float4(0.0, 0.0, 0.0, 1.0);
    filterCounts = uint3(0u);
#if VSM_OPTIMIZE_PROJECTION_STATISTICS || VSM_ONE_PASS_PROJECTION
    projectionCounts = 0u;
#endif
    RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.statistics));
    Texture2D<float> depth = resolveUniform(ResourceHandle<Texture2D<float>>(push.depth));
    float3 position = receiver.position;
    float linearDepth = receiver.linearDepth;
#if VSM_DIRECTIONAL_PROJECTION
    const bool sharedPointLayer = false;
#else
    bool sharedPointLayer = (push.projectionFlags & kVSMSharedPointLayer) != 0u && push.lightType == 2u;
#endif
    if (!receiver.valid) {
#if VSM_ONE_PASS_PROJECTION
        projectionCounts |= 1u << 0u;
#elif VSM_OPTIMIZE_PROJECTION_STATISTICS
        if (push.filterMode != 0u) { projectionCounts |= 1u << 0u; }
        else InterlockedAdd(statistics[8], 1u);
#else
        InterlockedAdd(statistics[8], 1u);
#endif
        return !sharedPointLayer || push.projectionFace == 0u;
    }
#if VSM_ONE_PASS_PROJECTION
    projectionCounts |= 1u << 1u;
#elif VSM_OPTIMIZE_PROJECTION_STATISTICS
    if (push.filterMode != 0u) { projectionCounts |= 1u << 1u; }
    else InterlockedAdd(statistics[6], 1u);
#else
    InterlockedAdd(statistics[6], 1u);
#endif
    // The original per-face counters include every admitted receiver. Keep
    // those counts and the neutral stores on separate output layers.
    bool pointFaceSelected = pointFace != 0xffffffffu;
    if (pointFaceSelected && pointFace != push.projectionFace) { return !sharedPointLayer; }
    StructuredBuffer<ShadowProjection> projections = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjection>>(push.projections));
    ShadowProjection proj0 = vsmGetCachedProjection(projections, 0u, useGroupCache);
#if !VSM_DIRECTIONAL_PROJECTION
    if (!pointFaceSelected && sharedPointLayer &&
        virtualShadowMapPointFace(position - proj0.originNear.xyz) != push.projectionFace) { return false; }
#endif
    if (push.enabled == 0u) { return true; }
    bool nearPlane;
    if (!vsmReceiverDomain(position, proj0, push, nearPlane, pointFaceSelected)) {
        if (nearPlane) {
#if VSM_ONE_PASS_PROJECTION
            projectionCounts |= 1u << 2u;
#elif VSM_OPTIMIZE_PROJECTION_STATISTICS
            if (push.filterMode != 0u) { projectionCounts |= 1u << 2u; }
            else InterlockedAdd(statistics[29], 1u);
#else
            InterlockedAdd(statistics[29], 1u);
#endif
        }
        return true;
    }
    vsmWorkAdd(push, kVSMWorkProjectionReceivers, 1u);
    if (!receiver.hasNormal) {
        ViewConstants view = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(push.view))[0];
        VSMReceiverBasis basis = vsmMakeReceiverBasis(view);
        receiver.normal = vsmReceiverNormal(int2(id.xy), basis, depth, position, linearDepth);
        receiver.footprint = vsmReceiverFootprint(position, receiver.normal, linearDepth, basis, push);
        receiver.hasNormal = true;
    }
#if VSM_ONE_PASS_PROJECTION && VSM_WORKLOAD_DIAGNOSTICS
    ++receiver.normalUses;
#endif
    float3 normal = receiver.normal;
    float3 toLight = float3(0.0);
    float ndotl = 0.0;
    if (push.lightType == 0u) {
        toLight = normalize(proj0.rowZ.xyz);
        float sinAlpha = max(sin(push.angularRadius), 0.1);
        ndotl = dot(normal, toLight);
        if (ndotl < -sinAlpha) {
            visibility = 0.0;
            return true;
        }
    }
    StructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.pages));
    uint receiverLevel = vsmReceiverLevel(position, projections, push,
        vsmProjectedReceiverFootprint(position, receiver.footprint, proj0, push), useGroupCache);
    uint selectedLevel = push.clipmapCount;
    uint firstLevel = 0xffffffffu;
    uint physicalPage = 0xffffffffu;
    uint2 virtualTexel = uint2(0u);
    float3 projected = float3(0.0);
    // Any fine-work overflow invalidates the entire partial fine atlas. The
    // independent coarse draw always traverses every caster slot.
    bool allowClipmaps = statistics[5] == 0u;
#if VSM_DIRECTIONAL_PROJECTION || VSM_ONE_PASS_PROJECTION
    bool ownReceiverMapping = false;
#endif
    if (allowClipmaps) {
        for (uint level = receiverLevel; level < push.clipmapCount; ++level) {
            ShadowProjection projection = vsmGetCachedProjection(projections, level, useGroupCache);
            float3 p = vsmProjectPosition(position, projection);
            if (!vsmContains(p, projection, push.pageSize, true)) { continue; }
            if (firstLevel == 0xffffffffu) { firstLevel = level; }
            uint2 texel = vsmVirtualTexel(p, projection, push.pageSize);
            uint page = vsmVirtualPage(texel, projection, push.pageSize);
            uint mappedPhysical, mappedLevel;
#if VSM_DIRECTIONAL_PROJECTION || VSM_ONE_PASS_PROJECTION
            bool isOwnMapping;
            if (vsmLookupPropagated(position, float2(projection.rowX.w, projection.rowY.w),
                    page, p, texel, projections, pages, push, level,
                    mappedPhysical, mappedLevel, isOwnMapping, useGroupCache)) {
                if (push.lightType == 0u && level == receiverLevel && isOwnMapping) { ownReceiverMapping = true; }
#else
            if (vsmLookupPropagated(position, float2(projection.rowX.w, projection.rowY.w),
                    page, p, texel, projections, pages, push, level,
                    mappedPhysical, mappedLevel, useGroupCache)) {
#endif
                if (mappedLevel == push.clipmapCount) { break; }
                physicalPage = mappedPhysical; selectedLevel = mappedLevel;
                projected = p; virtualTexel = texel;
                break;
            }
            vsmWorkAdd(push, kVSMWorkProjectionPageTableLoads, 1u);
            uint4 entry = pages[page];
            if (entry.x == 0xffffffffu || (entry.y & 2u) == 0u || (entry.w & 1u) == 0u) { continue; }
            physicalPage = entry.x;
            selectedLevel = level;
            projected = p;
            virtualTexel = texel;
            break;
        }
    }
    if (physicalPage == 0xffffffffu) {
        ShadowProjection coarse = vsmGetCachedProjection(projections, push.clipmapCount, useGroupCache);
        projected = vsmProjectPosition(position, coarse);
        if (!vsmContains(projected, coarse, push.pageSize, false)) {
            visibility = 0.0;
            debugValue = float4(1.0, 0.0, 1.0, 1.0);
#if VSM_ONE_PASS_PROJECTION
            projectionCounts |= 1u << 3u;
#elif VSM_OPTIMIZE_PROJECTION_STATISTICS
            if (push.filterMode != 0u) { projectionCounts |= 1u << 3u; }
            else InterlockedAdd(statistics[9], 1u);
#else
            InterlockedAdd(statistics[9], 1u);
#endif
            return true;
        }
        physicalPage = pages[coarse.page.x].x;
        virtualTexel = vsmVirtualTexel(projected, coarse, push.pageSize);
#if VSM_ONE_PASS_PROJECTION
        projectionCounts |= 1u << 4u;
#elif VSM_OPTIMIZE_PROJECTION_STATISTICS
        if (push.filterMode != 0u) { projectionCounts |= 1u << 4u; }
        else InterlockedAdd(statistics[7], 1u);
#else
        InterlockedAdd(statistics[7], 1u);
#endif
        debugValue = float4(0.0, 0.0, 1.0, 1.0);
    } else {
        if (selectedLevel > firstLevel) {
#if VSM_ONE_PASS_PROJECTION
            projectionCounts |= 1u << 5u;
#elif VSM_OPTIMIZE_PROJECTION_STATISTICS
            if (push.filterMode != 0u) { projectionCounts |= 1u << 5u; }
            else InterlockedAdd(statistics[13], 1u);
#else
            InterlockedAdd(statistics[13], 1u);
#endif
        }
        debugValue = float4(float(selectedLevel + 1u) / float(push.clipmapCount), 0.5, 0.0, 1.0);
    }
#if VSM_PROJECTION_FILTER_MODE != 0
    if (VSM_PROJECTION_FILTER_MODE > 0 || push.filterMode != 0u) {
        ShadowPush trace = push;
        trace.rayLength = receiver.searchLength;
#if VSM_DIRECTIONAL_PROJECTION
        visibility = vsmFilterVisibilityDirectional(position, normal, toLight, ndotl,
            receiverLevel, id.xy, allowClipmaps, ownReceiverMapping,
            projected, virtualTexel, physicalPage,
            projections, trace, filterCounts, useGroupCache);
#elif VSM_ONE_PASS_PROJECTION
#ifndef VSM_ONE_PASS_LOCAL_FILTERED
#define VSM_ONE_PASS_LOCAL_FILTERED 1
#endif
#if VSM_ONE_PASS_LOCAL_FILTERED
        if (push.lightType == 0u) {
            visibility = vsmFilterVisibilityDirectional(position, normal, toLight, ndotl,
                receiverLevel, id.xy, allowClipmaps, ownReceiverMapping,
                projected, virtualTexel, physicalPage,
                projections, trace, filterCounts, useGroupCache);
        } else {
            visibility = vsmFilterVisibility(position, normal, receiverLevel, id.xy, projections, trace, filterCounts, useGroupCache);
        }
#else
        visibility = vsmFilterVisibilityDirectional(position, normal, toLight, ndotl,
            receiverLevel, id.xy, allowClipmaps, ownReceiverMapping,
            projected, virtualTexel, physicalPage,
            projections, trace, filterCounts, useGroupCache);
#endif
#else
        visibility = vsmFilterVisibility(position, normal, receiverLevel, id.xy, projections, trace, filterCounts, useGroupCache);
#endif
        return true;
    }
#endif
#if VSM_PROJECTION_FILTER_MODE <= 0
    ShadowProjection projection = vsmGetCachedProjection(projections, selectedLevel, useGroupCache);
    float compareDepth;
#if !VSM_DIRECTIONAL_PROJECTION
    if (projection.metric.w > 0.5) {
        compareDepth = vsmPerspectiveReceiverDepth(position, normal, virtualTexel, projection, push.pageSize);
    } else
#endif
    {
        float3 axisDepth = normalize(projection.rowZ.xyz);
        float denominator = dot(normal, axisDepth);
        float correction = 0.0;
        if (abs(denominator) > 1e-5) {
            float2 sampleNDC = (float2(virtualTexel) + 0.5) *
                (2.0 / float(projection.page.y * push.pageSize)) - 1.0;
            float2 offset = (sampleNDC - projected.xy) * projection.metric.x;
            float3 deltaXYWorld = normalize(projection.rowX.xyz) * offset.x + normalize(projection.rowY.xyz) * offset.y;
            correction = -dot(normal, deltaXYWorld) * length(projection.rowZ.xyz) / denominator;
        }
        compareDepth = projected.z + correction + projection.metric.z;
    }
    uint2 physical = vsmPhysicalPageCoord(physicalPage, push.physicalPagesX);
    uint2 texel = vsmAtlasTexel(physical, vsmPageLocalTexel(virtualTexel, push.pageSize), push.pageSize);
    VSMAtlas atlas = resolveUniform(ResourceHandle<VSMAtlas>(push.atlas));
    float storedDepth = vsmAtlasLoad(atlas, texel, push);
    vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, 1u);
    if (push.lodScreenRayLength > 0.0 && storedDepth != 0.0 && storedDepth > compareDepth) {
        float depthScale = length(projection.rowZ.xyz);
        float bias = projection.metric.z / depthScale;
        float blockerDistance = (storedDepth - compareDepth) / depthScale + bias;
        ViewConstants view = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(push.view))[0];
        float offset = vsmLODScreenRayOffset(position, normal, linearDepth, normalize(projection.rowZ.xyz),
            view, depth, push.lodScreenRayLength, blockerDistance, bias);
#if VSM_REFINED_RECEIVER
        if (compareDepth + offset * depthScale >= storedDepth &&
            !vsmAllowLODReceiverCorrection(id.xy, position, linearDepth, normalize(projection.rowZ.xyz),
                view, push.receiverGeometry, push.lodScreenRayLength)) { offset = 0.0; }
#endif
        compareDepth += offset * depthScale;
    }
    // The producer's scene-Z/far margin keeps real casters above zero. A receiver
    // plane extrapolated past the scene must not turn empty depth into a blocker.
    visibility = storedDepth == 0.0 || compareDepth >= storedDepth ? 1.0 : 0.0;
    return true;
#endif
}

// Ownership and filtering finish before either output is stored.
void vsmProjectAndStore(uint3 id, ShadowPush push, inout VSMProjectionReceiver receiver, out uint3 filterCounts
#if VSM_OPTIMIZE_PROJECTION_STATISTICS || VSM_ONE_PASS_PROJECTION
    , out uint projectionCounts
#endif
    , bool useGroupCache = false, uint pointFace = 0xffffffffu
)
{
    float visibility;
    float4 debugValue;
    if (!vsmProjectReceiver(id, push, receiver, visibility, debugValue, filterCounts
#if VSM_OPTIMIZE_PROJECTION_STATISTICS || VSM_ONE_PASS_PROJECTION
        , projectionCounts
#endif
        , useGroupCache, pointFace
    )) { return; }
    RWTexture2D<float> shadow = resolveUniform(ResourceHandle<RWTexture2D<float>>(push.shadow));
    shadow[id.xy] = visibility;
    if (push.debug != 0xffffffffu) {
        RWTexture2D<float4> debug = resolveUniform(ResourceHandle<RWTexture2D<float4>>(push.debug));
        debug[id.xy] = debugValue;
    }
}

uint2 vsmMortonPixel(uint2 dispatchPixel)
{
    uint lane = (dispatchPixel.x & 7u) + ((dispatchPixel.y & 7u) << 3u);
    uint2 xy = uint2((lane & 1u) | ((lane >> 1u) & 2u) | ((lane >> 2u) & 4u),
        ((lane >> 1u) & 1u) | ((lane >> 2u) & 2u) | ((lane >> 3u) & 4u));
    return (dispatchPixel & ~7u) + xy;
}

void vsmRecordProjectionStatistics(uint3 counts
#if VSM_OPTIMIZE_PROJECTION_STATISTICS || VSM_ONE_PASS_PROJECTION
    , uint projectionCounts
#endif
    , ShadowPush push
)
{
#if VSM_PROJECTION_FILTER_MODE == 0 && !VSM_ONE_PASS_PROJECTION
    return;
#else
#if !VSM_ONE_PASS_PROJECTION
    if (VSM_PROJECTION_FILTER_MODE < 0 && push.filterMode == 0u) { return; }
#endif
#if VSM_OPTIMIZE_PROJECTION_STATISTICS || VSM_ONE_PASS_PROJECTION
    counts.z += (projectionCounts >> 3u) & 1u;
#endif
    // Integer subgroup reductions preserve the per-face totals without a
    // workgroup barrier or shared storage.
    uint3 totals = WaveActiveSum(counts);
    RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.statistics));
    if (WaveIsFirstLane()) {
        if (totals.x != 0u) { InterlockedAdd(statistics[30], totals.x); }
        if (totals.y != 0u) { InterlockedAdd(statistics[31], totals.y); }
        if (totals.z != 0u) { InterlockedAdd(statistics[9], totals.z); }
    }
#if VSM_OPTIMIZE_PROJECTION_STATISTICS || VSM_ONE_PASS_PROJECTION
    [unroll]
    for (uint event = 0u; event < 5u; ++event) {
        uint bit = event < 3u ? event : event + 1u;
        uint total = WaveActiveSum((projectionCounts >> bit) & 1u);
        if (WaveIsFirstLane() && total != 0u) {
            uint index = event == 0u ? 8u : event == 1u ? 6u : event == 2u ? 29u : event == 3u ? 7u : 13u;
            InterlockedAdd(statistics[index], total);
        }
    }
#endif
#endif
}

#if !VSM_ONE_PASS_PROJECTION
[shader("compute")]
[numthreads(8, 8, 1)]
void vsmProjectMain(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex, uniform ShadowPush push)
{
    id.xy = vsmMortonPixel(id.xy);
    VSMProjectionReceiver receiver;
    if (!vsmLoadProjectionReceiver(id.xy, push, receiver)) { return; }
    uint3 counts = uint3(0u);
#if VSM_OPTIMIZE_PROJECTION_STATISTICS
    uint projectionCounts = 0u;
#endif
    vsmProjectAndStore(id, push, receiver, counts
#if VSM_OPTIMIZE_PROJECTION_STATISTICS
        , projectionCounts
#endif
    );
    vsmRecordProjectionStatistics(counts
#if VSM_OPTIMIZE_PROJECTION_STATISTICS
        , projectionCounts
#endif
        , push
    );
}
#else
void vsmProjectionGridAdd(uint diagnostics, uint counter, uint laneValue)
{
#if VSM_WORKLOAD_DIAGNOSTICS
    if (diagnostics == 0xffffffffu) { return; }
    uint value = WaveActiveSum(laneValue);
    if (WaveIsFirstLane() && value != 0u) {
        RWStructuredBuffer<uint> counters = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(diagnostics));
        uint previous;
        InterlockedAdd(counters[counter * 2u], value, previous);
        if (previous > 0xffffffffu - value) { InterlockedAdd(counters[counter * 2u + 1u], 1u); }
    }
#endif
}

// Specialized celestial (directional) one-pass helper: eliminates all local
// perspective/point-face logic and (for filtered directional) hard shadow fallback.
void vsmProjectOnePassCelestialJob(uint3 id, ShadowPush common, ShadowProjectionJob job, inout VSMProjectionReceiver receiver)
{
    ShadowPush push = common;
    push.pages = job.pages; push.statistics = job.statistics;
    push.projections = job.projections; push.atlas = job.atlas;
    push.filterMode = job.filterMode; push.shadow = job.shadow;
    push.debug = job.debug; push.physicalPagesX = job.physicalPagesX;
    push.clipmapCount = job.clipmapCount; push.enabled = job.enabled;
    push.lightType = 0u; push.projectionFace = 0u;
    push.pointFaces = job.pointFaces; push.projectionFlags = job.projectionFlags;
    push.lodScreenRayLength = job.lodScreenRayLength;
    push.receiverGeometry = job.receiverGeometry;
    push.receiverLOD = job.receiverLOD;
    push.samplePhase = job.samplePhase; push.lightRange = job.lightRange;
    push.sourceRadius = job.sourceRadius; push.angularRadius = job.angularRadius;

    uint3 filterCounts = uint3(0u);
    uint projectionCounts = 0u;
    float visibility = 1.0;
    float4 debugValue = float4(0.0, 0.0, 0.0, 1.0);
    bool doStore = true;

    if (!receiver.valid) {
        projectionCounts |= 1u << 0u;
    } else {
        projectionCounts |= 1u << 1u;
        if (push.enabled != 0u) {
            vsmWorkAdd(push, kVSMWorkProjectionReceivers, 1u);
            float3 position = receiver.position;
            float linearDepth = receiver.linearDepth;
            Texture2D<float> depth = resolveUniform(ResourceHandle<Texture2D<float>>(push.depth));
            if (!receiver.hasNormal) {
                ViewConstants view = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(push.view))[0];
                VSMReceiverBasis basis = vsmMakeReceiverBasis(view);
                receiver.normal = vsmReceiverNormal(int2(id.xy), basis, depth, position, linearDepth);
                receiver.footprint = vsmReceiverFootprint(position, receiver.normal, linearDepth, basis, push);
                receiver.hasNormal = true;
            }
#if VSM_WORKLOAD_DIAGNOSTICS
            ++receiver.normalUses;
#endif
            float3 normal = receiver.normal;
            StructuredBuffer<ShadowProjection> projections = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjection>>(push.projections));
            ShadowProjection proj0 = projections[0];
            float3 toLight = normalize(proj0.rowZ.xyz);
            float sinAlpha = max(sin(push.angularRadius), 0.1);
            float ndotl = dot(normal, toLight);
            if (ndotl < -sinAlpha) {
                visibility = 0.0;
            } else {
                StructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.statistics));
                StructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.pages));
                uint receiverLevel = vsmReceiverLevel(position, projections, push,
                    vsmProjectedReceiverFootprint(position, receiver.footprint, proj0, push), false);
                uint selectedLevel = push.clipmapCount;
                uint firstLevel = 0xffffffffu;
                uint physicalPage = 0xffffffffu;
                uint2 virtualTexel = uint2(0u);
                float3 projected = float3(0.0);
                bool allowClipmaps = statistics[5] == 0u;
                bool ownReceiverMapping = false;
                if (allowClipmaps) {
                    for (uint level = receiverLevel; level < push.clipmapCount; ++level) {
                        ShadowProjection projection = projections[level];
                        float3 p = vsmProjectClip(position, projection).xyz;
                        float margin = 1.0 / float(projection.page.y * push.pageSize);
                        if (!(all(p.xy >= -1.0 + margin) && all(p.xy < 1.0 - margin) && p.z >= 0.0 && p.z <= 1.0)) { continue; }
                        if (firstLevel == 0xffffffffu) { firstLevel = level; }
                        uint2 texel = uint2(floor((p.xy * 0.5 + 0.5) * float(projection.page.y * push.pageSize)));
                        uint page = vsmVirtualPage(texel, projection, push.pageSize);
                        uint mappedPhysical, mappedLevel;
                        bool isOwnMapping;
                        if (vsmLookupPropagated(position, float2(projection.rowX.w, projection.rowY.w),
                                page, p, texel, projections, pages, push, level,
                                mappedPhysical, mappedLevel, isOwnMapping, false)) {
                            if (level == receiverLevel && isOwnMapping) { ownReceiverMapping = true; }
                            if (mappedLevel == push.clipmapCount) { break; }
                            physicalPage = mappedPhysical; selectedLevel = mappedLevel;
                            projected = p; virtualTexel = texel;
                            break;
                        }
                        vsmWorkAdd(push, kVSMWorkProjectionPageTableLoads, 1u);
                        uint4 entry = pages[page];
                        if (entry.x == 0xffffffffu || (entry.y & 2u) == 0u || (entry.w & 1u) == 0u) { continue; }
                        physicalPage = entry.x; selectedLevel = level;
                        projected = p; virtualTexel = texel;
                        break;
                    }
                }
                bool outOfBounds = false;
                if (physicalPage == 0xffffffffu) {
                    ShadowProjection coarse = projections[push.clipmapCount];
                    projected = vsmProjectClip(position, coarse).xyz;
                    if (!(all(projected.xy >= -1.0) && all(projected.xy < 1.0) && projected.z >= 0.0 && projected.z <= 1.0)) {
                        visibility = 0.0;
                        debugValue = float4(1.0, 0.0, 1.0, 1.0);
                        projectionCounts |= 1u << 3u;
                        outOfBounds = true;
                    } else {
                        physicalPage = pages[coarse.page.x].x;
                        virtualTexel = uint2(floor((projected.xy * 0.5 + 0.5) * float(coarse.page.y * push.pageSize)));
                        projectionCounts |= 1u << 4u;
                        debugValue = float4(0.0, 0.0, 1.0, 1.0);
                    }
                } else {
                    if (selectedLevel > firstLevel) { projectionCounts |= 1u << 5u; }
                    debugValue = float4(float(selectedLevel + 1u) / float(push.clipmapCount), 0.5, 0.0, 1.0);
                }
                if (!outOfBounds) {
#if VSM_ONE_PASS_DIR_FILTER_MODE > 0
                    ShadowPush trace = push;
                    trace.rayLength = receiver.searchLength;
                    visibility = vsmFilterVisibilityDirectional(position, normal, toLight, ndotl,
                        receiverLevel, id.xy, allowClipmaps, ownReceiverMapping,
                        projected, virtualTexel, physicalPage,
                        projections, trace, filterCounts, false);
#else
                    if (VSM_ONE_PASS_DIR_FILTER_MODE < 0 && push.filterMode != 0u) {
                        ShadowPush trace = push;
                        trace.rayLength = receiver.searchLength;
                        visibility = vsmFilterVisibilityDirectional(position, normal, toLight, ndotl,
                            receiverLevel, id.xy, allowClipmaps, ownReceiverMapping,
                            projected, virtualTexel, physicalPage,
                            projections, trace, filterCounts, false);
                    } else {
                        ShadowProjection projection = projections[selectedLevel];
                        float3 axisDepth = normalize(projection.rowZ.xyz);
                        float denominator = dot(normal, axisDepth);
                        float correction = 0.0;
                        if (abs(denominator) > 1e-5) {
                            float2 sampleNDC = (float2(virtualTexel) + 0.5) *
                                (2.0 / float(projection.page.y * push.pageSize)) - 1.0;
                            float2 offset = (sampleNDC - projected.xy) * projection.metric.x;
                            float3 deltaXYWorld = normalize(projection.rowX.xyz) * offset.x + normalize(projection.rowY.xyz) * offset.y;
                            correction = -dot(normal, deltaXYWorld) * length(projection.rowZ.xyz) / denominator;
                        }
                        float compareDepth = projected.z + correction + projection.metric.z;
                        uint2 physical = vsmPhysicalPageCoord(physicalPage, push.physicalPagesX);
                        uint2 texel = vsmAtlasTexel(physical, vsmPageLocalTexel(virtualTexel, push.pageSize), push.pageSize);
                        VSMAtlas atlas = resolveUniform(ResourceHandle<VSMAtlas>(push.atlas));
                        float storedDepth = vsmAtlasLoad(atlas, texel, push);
                        vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, 1u);
                        if (push.lodScreenRayLength > 0.0 && storedDepth != 0.0 && storedDepth > compareDepth) {
                            float depthScale = length(projection.rowZ.xyz);
                            float bias = projection.metric.z / depthScale;
                            float blockerDistance = (storedDepth - compareDepth) / depthScale + bias;
                            ViewConstants view = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(push.view))[0];
                            float offset = vsmLODScreenRayOffset(position, normal, linearDepth, axisDepth,
                                view, depth, push.lodScreenRayLength, blockerDistance, bias);
#if VSM_REFINED_RECEIVER
                            if (compareDepth + offset * depthScale >= storedDepth &&
                                !vsmAllowLODReceiverCorrection(id.xy, position, linearDepth, axisDepth,
                                    view, push.receiverGeometry, push.lodScreenRayLength)) { offset = 0.0; }
#endif
                            compareDepth += offset * depthScale;
                        }
                        visibility = storedDepth == 0.0 || compareDepth >= storedDepth ? 1.0 : 0.0;
                    }
#endif
                }
            }
        }
    }
    if (doStore) {
        RWTexture2D<float> shadow = resolveUniform(ResourceHandle<RWTexture2D<float>>(push.shadow));
        shadow[id.xy] = visibility;
        if (push.debug != 0xffffffffu) {
            RWTexture2D<float4> debug = resolveUniform(ResourceHandle<RWTexture2D<float4>>(push.debug));
            debug[id.xy] = debugValue;
        }
    }
    vsmRecordProjectionStatistics(filterCounts, projectionCounts, push);
}

void vsmProjectOnePassLocalJob(uint3 id, ShadowPush common, ShadowProjectionJob job, inout VSMProjectionReceiver receiver,
    uint pointFace
#if VSM_LIGHT_GRID_PROJECTION
    , bool member
#endif
)
{
    ShadowPush push = common;
    push.pages = job.pages; push.statistics = job.statistics;
    push.projections = job.projections; push.atlas = job.atlas;
    push.filterMode = job.filterMode; push.shadow = job.shadow;
    push.debug = job.debug; push.physicalPagesX = job.physicalPagesX;
    push.clipmapCount = job.clipmapCount; push.enabled = job.enabled;
    push.lightType = job.lightType; push.projectionFace = job.projectionFace;
    push.pointFaces = job.pointFaces; push.projectionFlags = job.projectionFlags;
    push.lodScreenRayLength = job.lodScreenRayLength;
    push.receiverGeometry = job.receiverGeometry;
    push.receiverLOD = job.receiverLOD;
    push.samplePhase = job.samplePhase; push.lightRange = job.lightRange;
    push.sourceRadius = job.sourceRadius; push.angularRadius = job.angularRadius;
    uint3 counts = uint3(0u);
    uint projectionCounts = 0u;
#if VSM_LIGHT_GRID_PROJECTION
    if (member) {
#endif
#if !VSM_ONE_PASS_LOCAL_FILTERED
    // Local lights are all Hard: inline local hard projection with zero SMRT/PCF code.
    float visibility = 1.0;
    float4 debugValue = float4(0.0, 0.0, 0.0, 1.0);
    bool sharedPointLayer = (push.projectionFlags & kVSMSharedPointLayer) != 0u && push.lightType == 2u;
    bool doStore = true;
    if (!receiver.valid) {
        projectionCounts |= 1u << 0u;
        doStore = !sharedPointLayer || push.projectionFace == 0u;
    } else {
        projectionCounts |= 1u << 1u;
        bool pointFaceSelected = pointFace != 0xffffffffu;
        if (pointFaceSelected && pointFace != push.projectionFace) {
            doStore = !sharedPointLayer;
        } else {
            StructuredBuffer<ShadowProjection> projections = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjection>>(push.projections));
            ShadowProjection proj0 = projections[0];
            float3 position = receiver.position;
            if (!pointFaceSelected && sharedPointLayer &&
                virtualShadowMapPointFace(position - proj0.originNear.xyz) != push.projectionFace) {
                doStore = false;
            } else if (push.enabled != 0u) {
                bool nearPlane;
                if (!vsmReceiverDomain(position, proj0, push, nearPlane, pointFaceSelected)) {
                    if (nearPlane) { projectionCounts |= 1u << 2u; }
                } else {
                    vsmWorkAdd(push, kVSMWorkProjectionReceivers, 1u);
                    Texture2D<float> depth = resolveUniform(ResourceHandle<Texture2D<float>>(push.depth));
                    if (!receiver.hasNormal) {
                        ViewConstants view = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(push.view))[0];
                        VSMReceiverBasis basis = vsmMakeReceiverBasis(view);
                        receiver.normal = vsmReceiverNormal(int2(id.xy), basis, depth, position, receiver.linearDepth);
                        receiver.footprint = vsmReceiverFootprint(position, receiver.normal, receiver.linearDepth, basis, push);
                        receiver.hasNormal = true;
                    }
#if VSM_WORKLOAD_DIAGNOSTICS
                    ++receiver.normalUses;
#endif
                    StructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.statistics));
                    StructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.pages));
                    uint receiverLevel = vsmReceiverLevel(position, projections, push,
                        vsmProjectedReceiverFootprint(position, receiver.footprint, proj0, push), false);
                    uint selectedLevel = push.clipmapCount;
                    uint firstLevel = 0xffffffffu;
                    uint physicalPage = 0xffffffffu;
                    uint2 virtualTexel = uint2(0u);
                    float3 projected = float3(0.0);
                    if (statistics[5] == 0u) {
                        // Local mip levels share identical projection rows (rowX..rowW);
                        // project once and test inclusive bounds before searching levels.
                        float3 localP = vsmProjectPosition(position, proj0);
                        if (all(localP.xy >= -1.0) && all(localP.xy <= 1.0) && localP.z >= 0.0 && localP.z <= 1.0) {
                            firstLevel = receiverLevel;
                            for (uint level = receiverLevel; level < push.clipmapCount; ++level) {
                                ShadowProjection projection = projections[level];
                                float3 p = localP;
                                uint2 texel = virtualShadowMapLocalTexel(p.xy, projection.page.y * push.pageSize);
                                uint page = vsmVirtualPage(texel, projection, push.pageSize);
                                uint mappedPhysical, mappedLevel;
                                bool isOwnMapping;
                                if (vsmLookupPropagated(position, float2(projection.rowX.w, projection.rowY.w),
                                        page, p, texel, projections, pages, push, level,
                                        mappedPhysical, mappedLevel, isOwnMapping, false)) {
                                    if (mappedLevel == push.clipmapCount) { break; }
                                    physicalPage = mappedPhysical; selectedLevel = mappedLevel;
                                    projected = p; virtualTexel = texel;
                                    break;
                                }
                                vsmWorkAdd(push, kVSMWorkProjectionPageTableLoads, 1u);
                                uint4 entry = pages[page];
                                if (entry.x == 0xffffffffu || (entry.y & 2u) == 0u || (entry.w & 1u) == 0u) { continue; }
                                physicalPage = entry.x; selectedLevel = level;
                                projected = p; virtualTexel = texel;
                                break;
                            }
                        }
                    }
                    bool outOfBounds = false;
                    if (physicalPage == 0xffffffffu) {
                        ShadowProjection coarse = projections[push.clipmapCount];
                        projected = vsmProjectPosition(position, coarse);
                        if (!vsmContains(projected, coarse, push.pageSize, false)) {
                            visibility = 0.0;
                            debugValue = float4(1.0, 0.0, 1.0, 1.0);
                            projectionCounts |= 1u << 3u;
                            outOfBounds = true;
                        } else {
                            physicalPage = pages[coarse.page.x].x;
                            virtualTexel = vsmVirtualTexel(projected, coarse, push.pageSize);
                            projectionCounts |= 1u << 4u;
                            debugValue = float4(0.0, 0.0, 1.0, 1.0);
                        }
                    } else {
                        if (selectedLevel > firstLevel) { projectionCounts |= 1u << 5u; }
                        debugValue = float4(float(selectedLevel + 1u) / float(push.clipmapCount), 0.5, 0.0, 1.0);
                    }
                    if (!outOfBounds) {
                        ShadowProjection projection = projections[selectedLevel];
                        float compareDepth = vsmPerspectiveReceiverDepth(position, receiver.normal, virtualTexel, projection, push.pageSize);
                        uint2 physical = vsmPhysicalPageCoord(physicalPage, push.physicalPagesX);
                        uint2 texel = vsmAtlasTexel(physical, vsmPageLocalTexel(virtualTexel, push.pageSize), push.pageSize);
                        VSMAtlas atlas = resolveUniform(ResourceHandle<VSMAtlas>(push.atlas));
                        float storedDepth = vsmAtlasLoad(atlas, texel, push);
                        vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, 1u);
                        visibility = storedDepth == 0.0 || compareDepth >= storedDepth ? 1.0 : 0.0;
                    }
                }
            }
        }
    }
    if (doStore) {
        RWTexture2D<float> shadow = resolveUniform(ResourceHandle<RWTexture2D<float>>(push.shadow));
        shadow[id.xy] = visibility;
        if (push.debug != 0xffffffffu) {
            RWTexture2D<float4> debug = resolveUniform(ResourceHandle<RWTexture2D<float4>>(push.debug));
            debug[id.xy] = debugValue;
        }
    }
#else
    vsmProjectAndStore(id, push, receiver, counts, projectionCounts, false, pointFace);
#endif
#if VSM_LIGHT_GRID_PROJECTION
    }
#endif
    vsmRecordProjectionStatistics(counts, projectionCounts, push);
}

void vsmProjectOnePassJob(uint3 id, ShadowPush common, ShadowProjectionJob job, inout VSMProjectionReceiver receiver,
    uint pointFace
#if VSM_LIGHT_GRID_PROJECTION
    , bool member
#endif
)
{
    if (job.lightType == 0u) {
        vsmProjectOnePassCelestialJob(id, common, job, receiver);
    } else {
        vsmProjectOnePassLocalJob(id, common, job, receiver, pointFace
#if VSM_LIGHT_GRID_PROJECTION
            , member
#endif
        );
    }
}

// One lane chooses one face per point light. Jobs still advance in uniform
// face order so descriptors, adaptive ray votes and statistics stay per face.
void vsmProjectOnePassRange(uint3 id, ShadowPush common, StructuredBuffer<ShadowProjectionJob> jobs,
    uint first, uint count, inout VSMProjectionReceiver receiver, bool member, bool localOnly = false)
{
    uint pointFace = 0xffffffffu, pointGroupEnd = 0u;
    uint wavePointFaceMask = 0u;
    for (uint index = 0u; index < count; ++index) {
        ShadowProjectionJob job = jobs[first + index];
        if ((job.projectionFlags & kVSMPointGroupFirst) != 0u) {
            pointGroupEnd = index + 6u;
            if (member && receiver.valid) { pointFace = vsmPointReceiverFace(receiver.position, job.projections); }
            else { pointFace = 0xffffffffu; }
            wavePointFaceMask = WaveActiveBitOr(pointFace < 6u ? (1u << pointFace) : 0u);
        }
        bool inPointGroup = index < pointGroupEnd;
        if (inPointGroup && (job.projectionFlags & kVSMSharedPointLayer) != 0u &&
            job.projectionFace != 0u && (wavePointFaceMask & (1u << job.projectionFace)) == 0u) {
            uint validCount = WaveActiveCountBits(member && receiver.valid);
            uint skyCount = WaveActiveCountBits(member && !receiver.valid);
            if (WaveIsFirstLane() && (validCount != 0u || skyCount != 0u)) {
                RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(job.statistics));
                if (validCount != 0u) { InterlockedAdd(statistics[6], validCount); }
                if (skyCount != 0u) { InterlockedAdd(statistics[8], skyCount); }
            }
            continue;
        }
        if (localOnly) {
            vsmProjectOnePassLocalJob(id, common, job, receiver, inPointGroup ? pointFace : 0xffffffffu
#if VSM_LIGHT_GRID_PROJECTION
                , member
#endif
            );
        } else {
            vsmProjectOnePassJob(id, common, job, receiver, inPointGroup ? pointFace : 0xffffffffu
#if VSM_LIGHT_GRID_PROJECTION
                , member
#endif
            );
        }
    }
}

#if VSM_LIGHT_GRID_PROJECTION
uint2 vsmProjectionLocalMask(uint2 pixel, VSMProjectionReceiver receiver, VirtualShadowMapProjectionGrid context)
{
    uint candidatesCount, fallback;
    uint2 mask = vsmGridLocalLightMask(pixel, receiver.linearDepth, receiver.valid, context, candidatesCount, fallback);
    vsmProjectionGridAdd(context.diagnostics, kVSMGridReceiverLookups, receiver.valid ? 1u : 0u);
    vsmProjectionGridAdd(context.diagnostics, kVSMGridFallbacks, fallback);
    vsmProjectionGridAdd(context.diagnostics, kVSMGridLocalCandidates, candidatesCount);
    vsmProjectionGridAdd(context.diagnostics, kVSMGridLocalMemberships, countbits(mask.x) + countbits(mask.y));
    return mask;
}
#endif

[shader("compute")]
[numthreads(8, 8, 1)]
void vsmProjectOnePassMain(uint3 id : SV_DispatchThreadID, uniform ShadowPush common)
{
    id.xy = vsmMortonPixel(id.xy);
    VSMProjectionReceiver receiver;
    if (!vsmLoadProjectionReceiver(id.xy, common, receiver)) { return; }
    StructuredBuffer<ShadowProjectionJob> jobs = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjectionJob>>(common.geometry));
#if VSM_LIGHT_GRID_PROJECTION
    StructuredBuffer<VirtualShadowMapProjectionGrid> contexts = resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjectionGrid>>(common.arguments));
    VirtualShadowMapProjectionGrid context = contexts[0];
    // Evaluate celestial directional slots first so light-grid state is not live
    // across directional SMRT tracing, and local lights never pull in SMRT code.
    for (uint celestial = 0u; celestial < 2u; ++celestial) {
        VirtualShadowMapProjectionJobRange cRange = context.jobs[celestial];
        for (uint cIdx = 0u; cIdx < cRange.count; ++cIdx) {
            vsmProjectOnePassCelestialJob(id, common, jobs[cRange.first + cIdx], receiver);
        }
    }
    uint2 localMask = vsmProjectionLocalMask(id.xy, receiver, context);
    uint2 waveMask = uint2(WaveActiveBitOr(localMask.x), WaveActiveBitOr(localMask.y));
    // Keep every active lane on the same job: descriptor indices and integer
    // reductions remain uniform even when receivers occupy different Z cells.
    uint waveJobs = 0u, laneJobs = 0u;
    for (uint word = 0u; word < 2u; ++word) {
        uint pending = waveMask[word];
        while (pending != 0u) {
            uint bit = uint(firstbitlow(pending));
            pending &= pending - 1u;
            uint slot = 2u + word * 32u + bit;
            bool member = (localMask[word] & (1u << bit)) != 0u;
            VirtualShadowMapProjectionJobRange range = context.jobs[slot];
            waveJobs += range.count;
            laneJobs += member ? range.count : 0u;
            vsmProjectOnePassRange(id, common, jobs, range.first, range.count, receiver, member, true);
        }
    }
    vsmProjectionGridAdd(context.diagnostics, kVSMGridWaveLocalJobs, WaveIsFirstLane() ? waveJobs : 0u);
    vsmProjectionGridAdd(context.diagnostics, kVSMGridSkippedWaveLocalJobs, WaveIsFirstLane() ? context.localJobCount - waveJobs : 0u);
    vsmProjectionGridAdd(context.diagnostics, kVSMGridProjectedLaneJobs, laneJobs);
    vsmProjectionGridAdd(context.diagnostics, kVSMGridPossibleLaneJobs, context.localJobCount);
#else
    // Without a grid, every in-bounds lane visits the complete job table.
    vsmProjectOnePassRange(id, common, jobs, 0u, common.triangleCount, receiver, true);
#endif
#if VSM_WORKLOAD_DIAGNOSTICS
    if (common.arguments != 0xffffffffu) {
#if !VSM_LIGHT_GRID_PROJECTION
        VirtualShadowMapProjectionGrid context = resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjectionGrid>>(common.arguments))[0];
        vsmProjectionGridAdd(context.diagnostics, kVSMGridWaveLocalJobs, WaveIsFirstLane() ? context.localJobCount : 0u);
        vsmProjectionGridAdd(context.diagnostics, kVSMGridProjectedLaneJobs, context.localJobCount);
        vsmProjectionGridAdd(context.diagnostics, kVSMGridPossibleLaneJobs, context.localJobCount);
#endif
        vsmProjectionGridAdd(context.diagnostics, kVSMGridReceiverCenterLoads, 1u);
        vsmProjectionGridAdd(context.diagnostics, kVSMGridReceiverNormalBuilds, uint(receiver.hasNormal));
        vsmProjectionGridAdd(context.diagnostics, kVSMGridReceiverNormalUses, receiver.normalUses);
    }
#endif
}
#endif
