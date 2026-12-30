// Shared VSM stage implementation unit included by VirtualShadowMaps stage modules.

#include "PermutationDefaults.slang"

#ifndef VSM_VIEW_MARK_CELESTIAL
#define VSM_VIEW_MARK_CELESTIAL 1
#endif
#ifndef VSM_VIEW_MARK_LOCAL_FILTERED
#define VSM_VIEW_MARK_LOCAL_FILTERED 1
#endif
#ifndef VSM_VIEW_MARK_LOCAL_FILTER_MODE
#if VSM_VIEW_MARK_LOCAL_FILTERED
#define VSM_VIEW_MARK_LOCAL_FILTER_MODE 2
#else
#define VSM_VIEW_MARK_LOCAL_FILTER_MODE 0
#endif
#endif
#ifndef VSM_VIEW_MARK_HAS_POINT_LIGHTS
#define VSM_VIEW_MARK_HAS_POINT_LIGHTS 1
#endif
// Local-only hard view marking skips tiles with zero local lights before touching
// LDS mark caches or neighbor depth loads.
#if VSM_VIEW_MARK && !VSM_VIEW_MARK_CELESTIAL && !VSM_VIEW_MARK_LOCAL_FILTERED && VSM_LIGHT_GRID_PROJECTION && !VSM_RECEIVER_MASK
#define VSM_MARK_LOCAL_HARD_ONLY 1
#else
#define VSM_MARK_LOCAL_HARD_ONLY 0
#endif

#if VSM_RECEIVER_COVERAGE_DIAGNOSTICS
// Diagnostic-only observation of the directional cached Mark domain/address.
// This does not request a page or update the per-receiver cache.
uint vsmReceiverCoveragePage(float3 position, StructuredBuffer<ShadowProjection> projections,
    ShadowPush push, uint level)
{
    float4 samplePosition = float4(position, 1.0);
    float sampleZ = dot(projections[0].rowZ, samplePosition);
    uint pageAxis = push.virtualPagesPerAxis;
    float resolution = float(pageAxis * push.pageSize);
    float margin = 1.0 / resolution;
    float2 projected = float2(dot(projections[level].rowX, samplePosition),
        dot(projections[level].rowY, samplePosition));
    if (!(all(projected >= -1.0 + margin) && all(projected < 1.0 - margin) &&
        sampleZ >= 0.0 && sampleZ <= 1.0)) { return 0xffffffffu; }
    uint2 texel = uint2(floor((projected * 0.5 + 0.5) * resolution));
#if VSM_MARK_PAGE_SHIFT >= 0
    uint2 pageXY = texel >> VSM_MARK_PAGE_SHIFT;
#else
    uint2 pageXY = texel / push.pageSize;
#endif
    return level * (pageAxis * pageAxis) + pageXY.y * pageAxis + pageXY.x;
}
#endif

#if VSM_DIRECTIONAL_MARK || VSM_VIEW_MARK
#if VSM_RECEIVER_MASK
void vsmWriteReceiverMask(ShadowPush push, uint page, uint2 mask)
{
    RWStructuredBuffer<uint> owners = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.owners));
    uint offset = vsmReceiverMaskOffset(push) + page * 2u;
    if (mask.x != 0u) { InterlockedOr(owners[offset], mask.x); }
    if (mask.y != 0u) { InterlockedOr(owners[offset + 1u], mask.y); }
    vsmWorkAdd(push, kVSMWorkMarkReceiverMaskAtomicOrs, uint(mask.x != 0u) + uint(mask.y != 0u));
}

struct VSMReceiverMaskAtomic
{
    Atomic<uint> x;
    Atomic<uint> y;
};
groupshared VSMReceiverMaskAtomic gVsmReceiverMasks[kVSMMarkHashCapacity];

[inline]
bool vsmAccumulateReceiverMask(uint page, uint2 mask)
{
    uint slot;
    if (!vsmClaimMarkSlot(page, slot)) { return false; }
    if ((mask.x | mask.y) == 0u) { return true; }

    uint curX = gVsmReceiverMasks[slot].x.load(MemoryOrder.Relaxed);
    uint curY = gVsmReceiverMasks[slot].y.load(MemoryOrder.Relaxed);
    if (((curX & mask.x) == mask.x) && ((curY & mask.y) == mask.y)) {
        return true;
    }
    if ((curX & mask.x) != mask.x) {
        gVsmReceiverMasks[slot].x.or(mask.x, MemoryOrder.Relaxed);
    }
    if ((curY & mask.y) != mask.y) {
        gVsmReceiverMasks[slot].y.or(mask.y, MemoryOrder.Relaxed);
    }
    return true;
}
#endif

struct VSMDirectionalFootprintContext
{
    float3 toLight;
    float3 right;
    float3 up;
    float rayLength;
    float coneRadius;
    float texelSize;
    float3 commonPos;
};

float2 vsmDirectionalFootprintRange(float4 row, float rowLength, float3 position, VSMDirectionalFootprintContext ctx)
{
    float center = dot(row, float4(position, 1.0));
    float axial = ctx.rayLength * dot(row.xyz, ctx.toLight);
    float transverse = ctx.coneRadius * rowLength;
    float dither = 0.5 * ctx.texelSize * (abs(dot(row.xyz, ctx.right)) + abs(dot(row.xyz, ctx.up)));
    // Include the original endpoint, world-space lerp and texel dither paths.
    // The axial term also retains finite-precision XY/light-axis nonorthogonality.
    float magnitude = dot(abs(row.xyz), ctx.commonPos) + abs(row.w) + 1.0;
    float error = magnitude * (256.0 * 5.960464477539063e-8);
    float spread = transverse + dither + error;
    return float2(center + min(0.0, axial) - spread, center + max(0.0, axial) + spread);
}

float2 vsmDirectionalFootprintRange(float4 row, float3 position, VSMDirectionalFootprintContext ctx)
{
    return vsmDirectionalFootprintRange(row, length(row.xyz), position, ctx);
}

struct VSMDirectionalAxisBase
{
    float centerBase;
    float axialBase;
    float transverseDitherBase;
    float commonMagnitudeBase;
};

VSMDirectionalAxisBase vsmCreateDirectionalAxisBase(float4 firstRow, float firstRowLength, float3 position, VSMDirectionalFootprintContext ctx)
{
    VSMDirectionalAxisBase b;
    b.centerBase = dot(firstRow.xyz, position);
    b.axialBase = ctx.rayLength * dot(firstRow.xyz, ctx.toLight);
    float transverse = ctx.coneRadius * firstRowLength;
    float dither = 0.5 * ctx.texelSize * (abs(dot(firstRow.xyz, ctx.right)) + abs(dot(firstRow.xyz, ctx.up)));
    b.transverseDitherBase = transverse + dither;
    b.commonMagnitudeBase = dot(abs(firstRow.xyz), ctx.commonPos);
    return b;
}

float2 vsmDirectionalFootprintFastRange(VSMDirectionalAxisBase baseAxis, float rowW, float scale)
{
    float center = baseAxis.centerBase * scale + rowW;
    float axial = baseAxis.axialBase * scale;
    float magnitude = baseAxis.commonMagnitudeBase * scale + abs(rowW) + 1.0;
    float error = magnitude * (256.0 * 5.960464477539063e-8);
    float spread = baseAxis.transverseDitherBase * scale + error;
    return float2(center + min(0.0, axial) - spread, center + max(0.0, axial) + spread);
}

void vsmMarkDirectionalFootprint(float3 position, StructuredBuffer<ShadowProjection> projections,
    RWStructuredBuffer<uint4> pages, ShadowPush push, uint firstLevel,
    float3 toLight, float3 right, float3 up, float sinAngularRadius, inout uint3 workCounts, uint markTag = 0u)
{
    ++workCounts.x;
    // The receiver-selected texel sets dither for every sampled clipmap.
    ShadowProjection firstProj = projections[firstLevel];
    float texelSize = firstProj.metric.y;
    float coneRadius = push.rayLength * sinAngularRadius;
    VSMDirectionalFootprintContext ctx;
    ctx.toLight = toLight;
    ctx.right = right;
    ctx.up = up;
    ctx.rayLength = push.rayLength;
    ctx.coneRadius = coneRadius;
    ctx.texelSize = texelSize;
    ctx.commonPos = abs(position) + (push.rayLength + texelSize + 1.0);

    float2 depthRange = vsmDirectionalFootprintRange(projections[0].rowZ, position, ctx);
    if (all(isfinite(depthRange)) && (depthRange.y < 0.0 || depthRange.x > 1.0)) { return; }

    uint virtualPages = push.virtualPagesPerAxis;
#if VSM_MARK_PAGE_SHIFT >= 0
    uint axisTexels = virtualPages << VSM_MARK_PAGE_SHIFT;
#else
    uint axisTexels = virtualPages * push.pageSize;
#endif
    float resolution = float(axisTexels);
    uint2 defaultLastPage = uint2(virtualPages - 1u);
    uint2 defaultLastTexel = uint2(axisTexels - 1u);

    float firstInvExtent = length(firstProj.rowX.xyz);
    VSMDirectionalAxisBase baseAxisX = vsmCreateDirectionalAxisBase(firstProj.rowX, firstInvExtent, position, ctx);
    VSMDirectionalAxisBase baseAxisY = vsmCreateDirectionalAxisBase(firstProj.rowY, firstInvExtent, position, ctx);

#if VSM_RECEIVER_MASK
#if VSM_MARK_PAGE_SHIFT >= 3
    uint subShift = uint(VSM_MARK_PAGE_SHIFT - 3);
    uint subMask = push.pageSize - 1u;
#endif
#endif

    uint pagesPerLevel = virtualPages * virtualPages;
    uint minLevel = WaveActiveMin(firstLevel);
    for (uint level = minLevel; level < push.clipmapCount; ++level) {
        // Keep the wave in lockstep on the same clipmap level so projection loads
        // are scalarized and wave page deduplication / rect peeling coalesce maximally.
        float rowXw = projections[level].rowX.w;
        float rowYw = projections[level].rowY.w;
        if (level < firstLevel) { continue; }
        ++workCounts.y;
        float scale = asfloat(uint(127 - int(level - firstLevel)) << 23u);
        float2 xRange = vsmDirectionalFootprintFastRange(baseAxisX, rowXw, scale);
        float2 yRange = vsmDirectionalFootprintFastRange(baseAxisY, rowYw, scale);
        float2 low = float2(xRange.x, yRange.x), high = float2(xRange.y, yRange.y);
        uint2 firstPage = uint2(0u), lastPage = defaultLastPage;
        uint2 firstTexel = uint2(0u), lastTexel = defaultLastTexel;
        // Unbounded numerical ranges retain the full grid, never an empty request.
        if (all(isfinite(low)) && all(isfinite(high)) && all(low <= high)) {
            if (any(high < -1.0) || any(low > 1.0)) { continue; }
            // Intersect before float-to-uint conversion; one texel covers rounding
            // of the projected-domain-to-texel conversion and its floor boundary.
            float halfRes = 0.5 * resolution;
            float maxRes = resolution - 1.0;
            firstTexel = uint2(clamp(fma(clamp(low, -1.0, 1.0), float2(halfRes), float2(halfRes - 1.0)),
                0.0, maxRes));
            lastTexel = uint2(clamp(fma(clamp(high, -1.0, 1.0), float2(halfRes), float2(halfRes + 1.0)),
                0.0, maxRes));
#if VSM_MARK_PAGE_SHIFT >= 0
            firstPage = firstTexel >> VSM_MARK_PAGE_SHIFT;
            lastPage = lastTexel >> VSM_MARK_PAGE_SHIFT;
#else
            firstPage = firstTexel / push.pageSize;
            lastPage = lastTexel / push.pageSize;
#endif
        }
        uint2 pageBase = uint2(level * pagesPerLevel, virtualPages);
        if (all(firstPage == lastPage)) {
            uint page = pageBase.x + firstPage.y * pageBase.y + firstPage.x;
#if VSM_RECEIVER_MASK
#if VSM_MARK_PAGE_SHIFT >= 3
            uint2 firstSub = (firstTexel & subMask) >> subShift;
            uint2 lastSub = (lastTexel & subMask) >> subShift;
            uint2 mask = vsmReceiverRectangleMask(firstSub, lastSub);
#else
            uint2 mask = vsmReceiverTexelMask(firstTexel, lastTexel, firstPage, push.pageSize);
#endif
            if (!vsmAccumulateReceiverMask(page, mask)) {
                vsmWriteReceiverMask(push, page, mask);
                vsmPublishMarkPage(pages, page, workCounts);
            }
#else
            vsmMarkPage(pages, page, workCounts, markTag);
#endif
        } else {
#if !VSM_RECEIVER_MASK && !VSM_WORKLOAD_DIAGNOSTICS
            // Cooperatively mark shared multi-page SMRT footprints across the wave
            // so adjacent pixels do not redundantly iterate identical 2D page rectangles.
            bool pendingRect = virtualPages <= 256u;
            uint rectKey = firstPage.x | (firstPage.y << 8u) | (lastPage.x << 16u) | (lastPage.y << 24u);
            uint activeLane = WavePrefixCountBits(true);
            uint activeCount = WaveActiveCountBits(true);
            for (uint peel = 0u; peel < 4u; ++peel) {
                uint4 ballot = WaveActiveBallot(pendingRect);
                if ((ballot.x | ballot.y) == 0u) { break; }
                uint leader = ballot.x != 0u ? uint(firstbitlow(ballot.x)) : (32u + uint(firstbitlow(ballot.y)));
                uint leaderKey = WaveReadLaneAt(rectKey, leader);
                uint leaderLevel = WaveReadLaneAt(level, leader);
                uint2 leaderPageBase = WaveReadLaneAt(pageBase, leader);
                if (pendingRect && rectKey == leaderKey && level == leaderLevel) { pendingRect = false; }
                uint2 p0 = uint2(leaderKey & 0xffu, (leaderKey >> 8u) & 0xffu);
                uint2 p1 = uint2((leaderKey >> 16u) & 0xffu, leaderKey >> 24u);
                uint width = p1.x - p0.x + 1u;
                uint area = width * (p1.y - p0.y + 1u);
                for (uint idx = activeLane; idx < area; idx += activeCount) {
                    uint page = leaderPageBase.x + (p0.y + idx / width) * leaderPageBase.y + (p0.x + idx % width);
                    vsmMarkPageCached(pages, page, markTag, workCounts);
                }
            }
            if (pendingRect) {
                for (uint y = firstPage.y; y <= lastPage.y; ++y) {
                    uint rowBasePage = pageBase.x + y * pageBase.y;
                    for (uint x = firstPage.x; x <= lastPage.x; ++x) {
                        vsmMarkPage(pages, rowBasePage + x, workCounts, markTag);
                    }
                }
            }
#else
            for (uint y = firstPage.y; y <= lastPage.y; ++y) {
                uint rowBasePage = pageBase.x + y * pageBase.y;
#if VSM_RECEIVER_MASK
#if VSM_MARK_PAGE_SHIFT >= 3
                uint firstSubY = (y == firstPage.y) ? ((firstTexel.y & subMask) >> subShift) : 0u;
                uint lastSubY = (y == lastPage.y) ? ((lastTexel.y & subMask) >> subShift) : 7u;
                bool fullY = (firstSubY == 0u && lastSubY == 7u);
#endif
#endif
                for (uint x = firstPage.x; x <= lastPage.x; ++x) {
                    uint page = rowBasePage + x;
#if VSM_RECEIVER_MASK
#if VSM_MARK_PAGE_SHIFT >= 3
                    uint firstSubX = (x == firstPage.x) ? ((firstTexel.x & subMask) >> subShift) : 0u;
                    uint lastSubX = (x == lastPage.x) ? ((lastTexel.x & subMask) >> subShift) : 7u;
                    uint2 mask = (fullY && firstSubX == 0u && lastSubX == 7u) ?
                        uint2(0xffffffffu, 0xffffffffu) :
                        vsmReceiverRectangleMask(uint2(firstSubX, firstSubY), uint2(lastSubX, lastSubY));
#else
                    // Page deduplication must not discard another receiver's subtiles.
                    uint2 mask = vsmReceiverTexelMask(firstTexel, lastTexel, uint2(x, y), push.pageSize);
#endif
                    if (!vsmAccumulateReceiverMask(page, mask)) {
                        vsmWriteReceiverMask(push, page, mask);
                        vsmPublishMarkPage(pages, page, workCounts);
                    }
#else
                    vsmMarkPage(pages, page, workCounts, markTag);
#endif
                }
            }
#endif
        }
    }
}

void vsmMarkDirectionalPCFFootprint(float3 position, float3 normal, float3 toLight, float ndotl,
    StructuredBuffer<ShadowProjection> projections, RWStructuredBuffer<uint4> pages,
    ShadowPush push, uint firstLevel, inout uint3 workCounts, uint markTag = 0u)
{
    ++workCounts.x;
    if (firstLevel >= push.clipmapCount) { return; }

    ShadowProjection firstProj = projections[firstLevel];
    float z0 = dot(projections[0].rowZ, float4(position, 1.0));
    float zHalfSpan = 0.0;
    if (abs(ndotl) > 1e-5) {
        // vsmPCFPosition shifts each tap along -toLight by dot(normal, offsetXY) / ndotl.
        // Because rowX.xyz = right / extent and rowY.xyz = up / extent with metric.x = extent,
        // scaling by metric.x recovers unit right/up without normalizing rowX/rowY.
        float rowZLen = dot(projections[0].rowZ.xyz, toLight);
        float slopeScale = (abs(push.pcfRadius) * firstProj.metric.y * firstProj.metric.x * rowZLen) / abs(ndotl);
        zHalfSpan = slopeScale * (abs(dot(normal, firstProj.rowX.xyz)) + abs(dot(normal, firstProj.rowY.xyz)));
    }
    if (isfinite(z0) && isfinite(zHalfSpan) && (z0 + zHalfSpan < 0.0 || z0 - zHalfSpan > 1.0)) { return; }

    uint virtualPages = push.virtualPagesPerAxis;
#if VSM_MARK_PAGE_SHIFT >= 0
    uint axisTexels = virtualPages << VSM_MARK_PAGE_SHIFT;
#else
    uint axisTexels = virtualPages * push.pageSize;
#endif
    float resolution = float(axisTexels);
    float halfRes = 0.5 * resolution;
    float maxTexel = resolution - 1.0;
    float maxValid = resolution - 0.5;
    // Conservative texel margin covering float reassociation and near-grazing
    // light-axis nonorthogonality in vsmPCFPosition.
    const float kGuardTexels = 0.0625;

    float2 scaledBase = float2(dot(firstProj.rowX.xyz, position), dot(firstProj.rowY.xyz, position));
    float spreadBase = max(push.pcfRadius, 0.0);
    uint pagesPerLevel = virtualPages * virtualPages;
    uint levelBase = firstLevel * pagesPerLevel;
    uint minLevel = WaveActiveMin(firstLevel);

    for (uint level = minLevel; level < push.clipmapCount; ++level) {
        float2 rowW = float2(projections[level].rowX.w, projections[level].rowY.w);
        if (level < firstLevel) { continue; }
        float2 centerTexel = fma(scaledBase + rowW, float2(halfRes), float2(halfRes));
        float spreadTexels = spreadBase + kGuardTexels;
        float2 lowTexel = centerTexel - spreadTexels;
        float2 highTexel = centerTexel + spreadTexels;
        if (all(highTexel >= 0.5) && all(lowTexel < maxValid)) {
            uint2 firstTexel = uint2(floor(clamp(lowTexel, 0.0, maxTexel)));
            uint2 lastTexel = uint2(floor(clamp(highTexel, 0.0, maxTexel)));
#if VSM_MARK_PAGE_SHIFT >= 0
            uint2 firstPage = firstTexel >> VSM_MARK_PAGE_SHIFT;
            uint2 lastPage = lastTexel >> VSM_MARK_PAGE_SHIFT;
#else
            uint2 firstPage = firstTexel / push.pageSize;
            uint2 lastPage = lastTexel / push.pageSize;
#endif
            if (all(firstPage == lastPage)) {
                ++workCounts.y;
                vsmMarkPage(pages, levelBase + firstPage.y * virtualPages + firstPage.x, workCounts, markTag);
            } else {
                workCounts.y += (lastPage.x - firstPage.x + 1u) * (lastPage.y - firstPage.y + 1u);
                for (uint y = firstPage.y; y <= lastPage.y; ++y) {
                    uint rowBase = levelBase + y * virtualPages;
                    for (uint x = firstPage.x; x <= lastPage.x; ++x) {
                        vsmMarkPage(pages, rowBase + x, workCounts, markTag);
                    }
                }
            }
        } else {
            ++workCounts.y;
        }
        scaledBase *= 0.5;
        spreadBase *= 0.5;
        levelBase += pagesPerLevel;
    }
}
#endif

#if !VSM_DIRECTIONAL_MARK && !(VSM_VIEW_MARK && !VSM_VIEW_MARK_LOCAL_FILTERED)
// Local spot/point 3x3 PCF taps form an affine parallelogram in world space and
// share identical perspective rows across all local mip levels. Project the four
// corners once through proj0 to mark the unique page footprint per mip level.
void vsmMarkLocalPCFFootprint(float3 position, float3 normal, ShadowProjection proj0,
    StructuredBuffer<ShadowProjection> projections, RWStructuredBuffer<uint4> pages,
    ShadowPush push, uint firstLevel, inout uint3 workCounts, uint markTag = 0u)
{
    if (firstLevel >= push.clipmapCount) { return; }
    uint axis0 = proj0.page.y;
    uint axisR = max(1u, axis0 >> firstLevel);
    float3 origin = proj0.originNear.xyz;
#if VSM_VIEW_MARK && !VSM_VIEW_MARK_HAS_POINT_LIGHTS
    float axial = dot(proj0.rowW, float4(position, 1.0));
#else
    float3 delta = abs(position - origin);
    float axial = push.lightType == 2u ? max(delta.x, max(delta.y, delta.z)) :
        dot(proj0.rowW, float4(position, 1.0));
#endif
    float worldTexelSize = 2.0 * max(axial, proj0.originNear.w) * proj0.metric.x / float(axisR * push.pageSize);
    float scale = push.pcfRadius * worldTexelSize;

    float3 right = normalize(proj0.rowX.xyz);
    float3 up = normalize(proj0.rowY.xyz);
    float3 toLight = normalize(origin - position);
#if !VSM_VIEW_MARK || VSM_VIEW_MARK_HAS_POINT_LIGHTS
    if (push.lightType == 2u) {
        float3 forward;
        virtualShadowMapPointBasis(virtualShadowMapPointFace(position - origin), right, up, forward);
    }
#endif
    float3 stepX = right * scale;
    float3 stepY = up * scale;
    float denominator = dot(normal, toLight);
    if (abs(denominator) > 1e-5) {
        float invDenom = 1.0 / denominator;
        stepX -= toLight * (dot(normal, stepX) * invDenom);
        stepY -= toLight * (dot(normal, stepY) * invDenom);
    }

    float4 clipC = vsmProjectClip(position, proj0);
    float4 dClipX = float4(dot(proj0.rowX.xyz, stepX), dot(proj0.rowY.xyz, stepX),
                           dot(proj0.rowZ.xyz, stepX), dot(proj0.rowW.xyz, stepX));
    float4 dClipY = float4(dot(proj0.rowX.xyz, stepY), dot(proj0.rowY.xyz, stepY),
                           dot(proj0.rowZ.xyz, stepY), dot(proj0.rowW.xyz, stepY));
    float4 c00 = clipC - dClipX - dClipY;
    float4 c10 = clipC + dClipX - dClipY;
    float4 c01 = clipC - dClipX + dClipY;
    float4 c11 = clipC + dClipX + dClipY;

    bool fastFootprint = min(min(c00.w, c10.w), min(c01.w, c11.w)) > 0.0;
#if !VSM_VIEW_MARK || VSM_VIEW_MARK_HAS_POINT_LIGHTS
    if (fastFootprint && push.lightType == 2u) {
        float3 d0 = position - origin;
        fastFootprint =
            virtualShadowMapPointFace(d0 - stepX - stepY) == push.projectionFace &&
            virtualShadowMapPointFace(d0 + stepX - stepY) == push.projectionFace &&
            virtualShadowMapPointFace(d0 - stepX + stepY) == push.projectionFace &&
            virtualShadowMapPointFace(d0 + stepX + stepY) == push.projectionFace;
    }
#endif

    if (fastFootprint) {
        float3 p00 = c00.xyz / c00.w;
        float3 p10 = c10.xyz / c10.w;
        float3 p01 = c01.xyz / c01.w;
        float3 p11 = c11.xyz / c11.w;
        float3 lo = min(min(p00, p10), min(p01, p11));
        float3 hi = max(max(p00, p10), max(p01, p11));
        if (all(isfinite(lo)) && all(isfinite(hi))) {
            if (hi.z < 0.0 || lo.z > 1.0 || any(hi.xy < -1.0) || any(lo.xy > 1.0)) {
                ++workCounts.x;
                return;
            }
            // Only use the bounding-box footprint when all four corners stay
            // inside the frustum and within a tight 2x2 page neighborhood. On
            // near-grazing surfaces where plane projection stretches a corner
            // across many pages, fall back to exact per-tap marking so phantom
            // intermediate pages are never requested.
            if (all(lo.xy >= -1.0) && all(hi.xy <= 1.0) && lo.z >= 0.0 && hi.z <= 1.0) {
                float2 loUV = lo.xy * 0.5 + 0.5;
                float2 hiUV = hi.xy * 0.5 + 0.5;
                const float kGuardTexels = 0.0625;
#if VSM_MARK_PAGE_SHIFT >= 0
                uint res0 = axisR << VSM_MARK_PAGE_SHIFT;
#else
                uint res0 = axisR * push.pageSize;
#endif
                float res0F = float(res0);
                float maxTexel0 = res0F - 1.0;
                uint2 firstTexel0 = uint2(floor(clamp(loUV * res0F - kGuardTexels, 0.0, maxTexel0)));
                uint2 lastTexel0 = uint2(floor(clamp(hiUV * res0F + kGuardTexels, 0.0, maxTexel0)));
#if VSM_MARK_PAGE_SHIFT >= 0
                uint2 firstPage0 = firstTexel0 >> VSM_MARK_PAGE_SHIFT;
                uint2 lastPage0 = lastTexel0 >> VSM_MARK_PAGE_SHIFT;
#else
                uint2 firstPage0 = firstTexel0 / push.pageSize;
                uint2 lastPage0 = lastTexel0 / push.pageSize;
#endif
                if (all((lastPage0 - firstPage0) <= 1u)) {
                    ++workCounts.x;
                    bool pow2Axis0 = axis0 != 0u && (axis0 & (axis0 - 1u)) == 0u;
                    uint pagesPerLevel = push.virtualPagesPerAxis * push.virtualPagesPerAxis;
                    uint levelBase = firstLevel * pagesPerLevel;
                    for (uint level = firstLevel; level < push.clipmapCount; ++level) {
                        uint axis = max(1u, axis0 >> level);
                        uint2 firstPage, lastPage;
                        if (pow2Axis0) {
                            uint shift = level - firstLevel;
                            firstPage = min(firstPage0 >> shift, uint2(axis - 1u));
                            lastPage = min(lastPage0 >> shift, uint2(axis - 1u));
                        } else {
                            float resF = float(axis * push.pageSize);
                            float maxTexel = resF - 1.0;
                            firstPage = uint2(floor(clamp(loUV * resF - kGuardTexels, 0.0, maxTexel))) / push.pageSize;
                            lastPage = uint2(floor(clamp(hiUV * resF + kGuardTexels, 0.0, maxTexel))) / push.pageSize;
                        }
                        if (all(firstPage == lastPage)) {
                            ++workCounts.y;
                            vsmMarkPage(pages, levelBase + firstPage.y * axis + firstPage.x, workCounts, markTag);
                        } else {
                            workCounts.y += (lastPage.x - firstPage.x + 1u) * (lastPage.y - firstPage.y + 1u);
                            for (uint y = firstPage.y; y <= lastPage.y; ++y) {
                                uint rowBase = levelBase + y * axis;
                                for (uint x = firstPage.x; x <= lastPage.x; ++x) {
                                    vsmMarkPage(pages, rowBase + x, workCounts, markTag);
                                }
                            }
                        }
                        levelBase += pagesPerLevel;
                    }
                    return;
                }
            }
        }
    }

    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vsmMarkPosition(position + stepX * float(x) + stepY * float(y),
                projections, pages, push, firstLevel, workCounts, false, markTag);
        }
    }
}
#endif

struct VSMMarkReceiver
{
    VSMReceiverBasis basis;
    float3 position;
    float linearDepth;
    bool valid;
    bool hasNormal;
    float3 normal;
    VSMReceiverFootprint footprint;
};

VSMMarkReceiver vsmLoadMarkReceiverFromTile(uint2 pixel)
{
    VSMMarkReceiver receiver = {};
    receiver.basis = gVsmTileBasis;
    receiver.valid = vsmReceiverFromTile(pixel, receiver.basis, receiver.position, receiver.linearDepth);
    return receiver;
}

VSMMarkReceiver vsmLoadMarkReceiverDirect(uint2 pixel, ShadowPush push)
{
    VSMMarkReceiver receiver = {};
    ViewConstants view = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(push.view))[0];
    receiver.basis = vsmMakeReceiverBasis(view);
    Texture2D<float> depth = resolveUniform(ResourceHandle<Texture2D<float>>(push.depth));
    receiver.valid = vsmReceiver(int2(pixel), receiver.basis, depth, receiver.position, receiver.linearDepth);
    return receiver;
}

void vsmMarkReceiver(uint3 id, ShadowPush push, inout VSMMarkReceiver receiver,
    out uint3 workCounts, out uint receiverDispatch, bool pointFaceSelected = false, uint markTag = 0u)
{
    workCounts = uint3(0u);
    receiverDispatch = 0u;
    VSMReceiverBasis basis = receiver.basis;
#if VSM_RECEIVER_COVERAGE_DIAGNOSTICS
    // CPU enables this permutation only for one directional SMRT recording.
    // Every in-viewport pixel owns one record, including rejected receivers.
    if (any(id.xy >= uint2(basis.viewportSize))) { return; }
    RWStructuredBuffer<uint> coverageData = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.statistics));
    uint coverageRecord = kVSMReceiverCoverageStatisticsWordOffset +
        (id.y * uint(basis.viewportSize.y) + id.x) * kVSMReceiverCoverageRecordWords;
    coverageData[coverageRecord] = 0u;
#endif
    if (!receiver.valid) { return; }
    float3 position = receiver.position;
    float linearDepth = receiver.linearDepth;
    StructuredBuffer<ShadowProjection> projections = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjection>>(push.projections));
    ShadowProjection proj0 = projections[0];
    bool nearPlane;
#if VSM_MARK_LOCAL_HARD_ONLY || (VSM_VIEW_MARK && !VSM_VIEW_MARK_HAS_POINT_LIGHTS)
    if (!vsmReceiverDomain(position, proj0, push, nearPlane, pointFaceSelected)) { return; }
#else
    if (push.lightType == 2u && push.filterMode != 0u) {
        float3 delta = abs(position - proj0.originNear.xyz);
        if ((push.lightRange > 0.0 && length(delta) >= push.lightRange) ||
            max(delta.x, max(delta.y, delta.z)) <= proj0.originNear.w) { return; }
    } else if (!vsmReceiverDomain(position, proj0, push, nearPlane, pointFaceSelected)) { return; }
#endif
    receiverDispatch = 1u;
    RWStructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<RWStructuredBuffer<uint4>>(push.pages));
    // Resolution belongs to the receiver, independently of the filter kernel.
#if VSM_MARK_LOCAL_HARD_ONLY
    if (!receiver.hasNormal && vsmUsesReceiverFootprint(push)) {
        Texture2D<float> depth = resolveUniform(ResourceHandle<Texture2D<float>>(push.depth));
        receiver.normal = vsmReceiverNormal(int2(id.xy), basis, depth, position, linearDepth);
        receiver.footprint = vsmReceiverFootprint(position, receiver.normal, linearDepth, basis, push);
        receiver.hasNormal = true;
    }
    uint receiverLevel = vsmReceiverLevel(position, projections, push,
        vsmProjectedReceiverFootprint(position, receiver.footprint, proj0, push));
    vsmMarkPosition(position, projections, pages, push, receiverLevel, workCounts, pointFaceSelected, markTag);
    return;
#else
    if (!receiver.hasNormal && (vsmUsesReceiverFootprint(push) || push.filterMode == 1u || push.lightType == 0u)) {
        receiver.normal = vsmReceiverNormalFromTile(id.xy, basis, position, linearDepth);
        receiver.footprint = vsmReceiverFootprint(position, receiver.normal, linearDepth, basis, push);
        receiver.hasNormal = true;
    }
    float3 normal = receiver.normal;
    float3 toLight = float3(0.0);
    float sinAngularRadius = 0.0;
    float ndotl = 0.0;
#if !VSM_VIEW_MARK || VSM_VIEW_MARK_CELESTIAL
    if (push.lightType == 0u) {
        toLight = normalize(proj0.rowZ.xyz);
        sinAngularRadius = sin(push.angularRadius);
        float sinAlpha = max(sinAngularRadius, 0.1);
        ndotl = dot(normal, toLight);
        if (ndotl < -sinAlpha) { return; }
    }
#endif
    uint receiverLevel = vsmReceiverLevel(position, projections, push,
        vsmProjectedReceiverFootprint(position, receiver.footprint, proj0, push));
    if (push.filterMode == 0u) {
        vsmMarkPosition(position, projections, pages, push, receiverLevel, workCounts, pointFaceSelected, markTag);
        return;
    }
    if (push.filterMode == 1u) {
#if VSM_DIRECTIONAL_MARK || (VSM_VIEW_MARK && VSM_VIEW_MARK_CELESTIAL)
        if (VSM_DIRECTIONAL_MARK || push.lightType == 0u) {
            vsmMarkDirectionalPCFFootprint(position, normal, toLight, ndotl,
                projections, pages, push, receiverLevel, workCounts, markTag);
            return;
        }
#endif
#if !VSM_DIRECTIONAL_MARK && !(VSM_VIEW_MARK && !VSM_VIEW_MARK_LOCAL_FILTERED)
        vsmMarkLocalPCFFootprint(position, normal, proj0, projections, pages, push, receiverLevel, workCounts, markTag);
#endif
    }
#if !VSM_VIEW_MARK || VSM_VIEW_MARK_CELESTIAL || VSM_VIEW_MARK_LOCAL_FILTER_MODE == 2
    else if (push.filterMode == 2u) {
        ShadowPush trace = push;
        trace.rayLength = vsmSearchLength(position, linearDepth, basis, push);
#if VSM_RECEIVER_COVERAGE_DIAGNOSTICS
        coverageData[coverageRecord + 1u] = asuint(position.x);
        coverageData[coverageRecord + 2u] = asuint(position.y);
        coverageData[coverageRecord + 3u] = asuint(position.z);
        coverageData[coverageRecord + 4u] = asuint(trace.rayLength);
        coverageData[coverageRecord + 5u] = receiverLevel;
        coverageData[coverageRecord + 6u] = 0u;
        coverageData[coverageRecord + 7u] = 0u;
        coverageData[coverageRecord + 8u] = vsmReceiverCoveragePage(position, projections, push, receiverLevel);
        [unroll]
        for (uint level = 0u; level < kVSMReceiverCoverageLevelCapacity; ++level) {
            coverageData[coverageRecord + kVSMReceiverCoverageWitnessOffset + level] = 0xffffffffu;
        }
        coverageData[coverageRecord + kVSMReceiverCoverageLinearDepthOffset] = asuint(linearDepth);
        coverageData[coverageRecord] = 1u;
#endif
#if VSM_DIRECTIONAL_MARK || (VSM_VIEW_MARK && VSM_VIEW_MARK_CELESTIAL)
        if (VSM_DIRECTIONAL_MARK || push.lightType == 0u) {
            float3 right = normalize(cross(abs(toLight.y) < 0.95 ? float3(0, 1, 0) : float3(1, 0, 0), toLight));
            float3 up = cross(toLight, right);
            vsmMarkDirectionalFootprint(position, projections, pages, trace, receiverLevel,
                toLight, right, up, sinAngularRadius, workCounts, markTag);
            return;
        }
#endif
#if !VSM_DIRECTIONAL_MARK && !(VSM_VIEW_MARK && VSM_VIEW_MARK_LOCAL_FILTER_MODE != 2)
        uint lastPages[VSM_MARK_CACHE_LEVELS];
        [unroll]
        for (uint level = 0u; level < VSM_MARK_CACHE_LEVELS; ++level) { lastPages[level] = 0xffffffffu; }
#if VSM_LOCAL_MARK
        ShadowProjection originProjection = projections[0], receiverProjection = projections[receiverLevel];
        float3 toLight = push.lightType == 0u ? normalize(originProjection.rowZ.xyz) :
            normalize(originProjection.originNear.xyz - position);
        float3 right = normalize(cross(abs(toLight.y) < 0.95 ? float3(0, 1, 0) : float3(1, 0, 0), toLight));
        float3 up = cross(toLight, right);
        // Directional normalization must retain the receiver level's rowZ;
        // do not infer bitwise equality from scaled directions.
        float3 ditherToLight = push.lightType == 0u ? normalize(receiverProjection.rowZ.xyz) :
            normalize(receiverProjection.originNear.xyz - position);
        float3 ditherRight = normalize(cross(abs(ditherToLight.y) < 0.95 ? float3(0, 1, 0) : float3(1, 0, 0), ditherToLight));
        float3 ditherUp = cross(ditherToLight, ditherRight);
        float texelSize = vsmWorldTexelSize(position, receiverProjection, push.pageSize, push.lightType);
        float2 scramble = float2(vsmSampleRandom(id.xy, 0u, push.samplePhase), vsmSampleRandom(id.xy, 1u, push.samplePhase));
        float stepRandom = vsmSampleRandom(id.xy, 2u, push.samplePhase);
        float3 forward = float3(0.0);
        float startW = 0.0;
        if (push.lightType != 0u) {
            forward = normalize(originProjection.rowW.xyz);
            if (push.lightType == 2u) {
                float3 faceRight, faceUp;
                virtualShadowMapPointBasis(virtualShadowMapPointFace(position - originProjection.originNear.xyz), faceRight, faceUp, forward);
            }
            startW = dot(position - originProjection.originNear.xyz, forward);
        }
#endif
        float invRayCount = 1.0 / float(push.rayCount);
        float invSamplesPerRay = 1.0 / float(push.samplesPerRay);
        for (uint ray = 0u; ray < push.rayCount; ++ray) {
#if VSM_LOCAL_MARK
            float2 disk = vsmDiskSample(ray, invRayCount, scramble);
            float3 endpoint = vsmRayEndpoint(position, originProjection, trace, toLight, right * disk.x + up * disk.y);
            float2 offset = float2(vsmSampleRandom(id.xy, 3u + 2u * ray, push.samplePhase),
                vsmSampleRandom(id.xy, 4u + 2u * ray, push.samplePhase)) - 0.5;
            float3 dither = (ditherRight * offset.x + ditherUp * offset.y) * texelSize;
            float endW = push.lightType != 0u ? dot(endpoint - originProjection.originNear.xyz, forward) : 0.0;
#else
            float3 endpoint = vsmRayEndpoint(position, projections[0], trace, ray, id.xy);
            float3 dither = vsmRayDither(position, projections[receiverLevel], trace, ray, id.xy);
#endif
            for (uint step = 0u; step <= push.samplesPerRay; ++step) {
#if VSM_LOCAL_MARK
                float t = 1.0 - (float(step + 1u) - stepRandom) * invSamplesPerRay;
                float time = step == push.samplesPerRay ? 0.0 : t * t;
                if (push.lightType != 0u) { time = time * startW / lerp(endW, startW, time); }
                float3 point = lerp(position, endpoint, time);
#else
                float time = vsmRaySampleTime(step, push, id.xy, invSamplesPerRay);
                float3 point = vsmRayPosition(position, endpoint, time, projections[0], push);
#endif
                vsmMarkPosition(point + dither, projections, pages, push, receiverLevel, lastPages, workCounts, markTag);
            }
        }
#endif
    }
#endif
#endif
}

void vsmClearMarkCacheEntries(uint lane)
{
    for (uint entry = lane; entry < kVSMMarkHashCapacity; entry += 64u) {
        gVsmMarkedPages[entry].store(0xffffffffu, MemoryOrder.Relaxed);
#if (VSM_DIRECTIONAL_MARK || VSM_VIEW_MARK) && VSM_RECEIVER_MASK
        gVsmReceiverMasks[entry].x.store(0u, MemoryOrder.Relaxed);
        gVsmReceiverMasks[entry].y.store(0u, MemoryOrder.Relaxed);
#endif
    }
}

void vsmClearMarkCache(uint lane)
{
    // All 8x8 lanes initialize and synchronize before receiver/tail rejection.
    vsmClearMarkCacheEntries(lane);
    GroupMemoryBarrierWithGroupSync();
}

void vsmPublishMarkJob(uint lane, ShadowPush push, uint3 counts, uint receiverDispatch)
{
#if (VSM_DIRECTIONAL_MARK || VSM_VIEW_MARK) && VSM_RECEIVER_MASK
    // All mask contributions are complete before publishing requests and masks.
    GroupMemoryBarrierWithGroupSync();
    RWStructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<RWStructuredBuffer<uint4>>(push.pages));
    for (uint entry = lane; entry < kVSMMarkHashCapacity; entry += 64u) {
        uint page = gVsmMarkedPages[entry].load(MemoryOrder.Relaxed);
        if (page != 0xffffffffu) {
            uint2 mask = uint2(gVsmReceiverMasks[entry].x.load(MemoryOrder.Relaxed),
                gVsmReceiverMasks[entry].y.load(MemoryOrder.Relaxed));
            if (any(mask != 0u)) { vsmWriteReceiverMask(push, page, mask); }
            vsmPublishMarkPage(pages, page, counts);
        }
    }
#endif
#if VSM_WORKLOAD_DIAGNOSTICS
    uint4 totals = WaveActiveSum(uint4(counts, receiverDispatch));
    if (WaveIsFirstLane()) {
        if (totals.w != 0u) { vsmWorkAdd(push, kVSMWorkMarkReceiverDispatches, totals.w); }
        if (totals.x != 0u) { vsmWorkAdd(push, kVSMWorkMarkSamplePositions, totals.x); }
        if (totals.y != 0u) { vsmWorkAdd(push, kVSMWorkMarkLevelTests, totals.y); }
        if (totals.z != 0u) { vsmWorkAdd(push, kVSMWorkMarkPageRequests, totals.z); }
    }
#endif
}

[shader("compute")]
[numthreads(8, 8, 1)]
void vsmMarkMain(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform ShadowPush push)
{
    if (push.enabled == 0u) { return; }
    vsmClearMarkCacheEntries(lane);
    vsmStageDepthTile(group.xy, lane, push.view, push.depth);
    GroupMemoryBarrierWithGroupSync();
    VSMMarkReceiver receiver = vsmLoadMarkReceiverFromTile(id.xy);
    uint3 counts;
    uint receiverDispatch;
    vsmMarkReceiver(id, push, receiver, counts, receiverDispatch);
    vsmPublishMarkJob(lane, push, counts, receiverDispatch);
}

#if VSM_VIEW_MARK
groupshared uint gVsmMarkPointFaceMaskWarps[2][4];

uint vsmReduceGroupBitOr(uint lane, uint value, inout uint parity)
{
    uint waveVal = WaveActiveBitOr(value);
    uint laneCount = WaveGetLaneCount();
    if (laneCount >= 64u) { return waveVal; }
    uint warpIndex = lane / laneCount;
    uint slot = parity;
    parity ^= 1u;
    if (WaveIsFirstLane()) { gVsmMarkPointFaceMaskWarps[slot][warpIndex] = waveVal; }
    GroupMemoryBarrierWithGroupSync();
    uint warpCount = 64u / laneCount;
    uint total = 0u;
    for (uint w = 0u; w < warpCount; ++w) { total |= gVsmMarkPointFaceMaskWarps[slot][w]; }
    return total;
}

void vsmMarkViewFace(uint3 id, uint lane, ShadowPush push, uint jobSlot, bool member, inout VSMMarkReceiver receiver,
    bool pointFaceSelected)
{
    if (push.enabled == 0u || push.clipmapCount == 0u) { return; }
    // When receiver subtile masks are disabled and page indices fit in 22 bits,
    // tag cache keys with the face slot so the workgroup clears LDS once instead
    // of twice-barriering and clearing 256 entries per face.
#if !VSM_RECEIVER_MASK
    const bool tagged = push.totalPages < (1u << 22u) && jobSlot < 1022u;
    const uint markTag = tagged ? ((jobSlot + 1u) << 22u) : 0u;
    if (!tagged) { vsmClearMarkCache(lane); }
#else
    const bool tagged = false;
    const uint markTag = 0u;
    vsmClearMarkCache(lane);
#endif
    uint3 counts = uint3(0u);
    uint receiverDispatch = 0u;
    if (member) { vsmMarkReceiver(id, push, receiver, counts, receiverDispatch, pointFaceSelected, markTag); }
    vsmPublishMarkJob(lane, push, counts, receiverDispatch);
    if (!tagged) {
        // All lanes finish publishing this face before the next face reuses the hash.
        GroupMemoryBarrierWithGroupSync();
    }
}

void vsmMarkViewRange(uint3 id, uint lane, StructuredBuffer<ShadowPush> jobs, uint first, uint count,
    bool member, inout VSMMarkReceiver receiver, inout uint pointMaskParity)
{
#if VSM_VIEW_MARK_HAS_POINT_LIGHTS
    uint pointFace = 0xffffffffu, pointGroupEnd = 0u;
    uint pointFaceMask = 0u;
    for (uint index = 0u; index < count; ++index) {
        uint jobSlot = first + index;
        ShadowPush job = jobs[jobSlot];
        if ((job.projectionFlags & kVSMPointGroupFirst) != 0u) {
            pointGroupEnd = index + 6u;
            if (member && receiver.valid) { pointFace = vsmPointReceiverFace(receiver.position, job.projections); }
            else { pointFace = 0xffffffffu; }
            pointFaceMask = vsmReduceGroupBitOr(lane, pointFace < 6u ? (1u << pointFace) : 0u, pointMaskParity);
        }
        bool pointGroup = index < pointGroupEnd;
        if (pointGroup && (pointFaceMask & (1u << job.projectionFace)) == 0u) { continue; }
        // Every lane enters the same face job and its shared-cache barriers.
        vsmMarkViewFace(id, lane, job, jobSlot, member && (!pointGroup || pointFace == job.projectionFace), receiver, pointGroup);
    }
#else
    for (uint index = 0u; index < count; ++index) {
        uint jobSlot = first + index;
        vsmMarkViewFace(id, lane, jobs[jobSlot], jobSlot, member, receiver, false);
    }
#endif
}

#if VSM_LIGHT_GRID_PROJECTION
groupshared uint2 gVsmMarkTileMaskWarps[4];
#endif

[shader("compute")]
[numthreads(8, 8, 1)]
void vsmMarkViewMain(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform ShadowPush common)
{
#if VSM_MARK_LOCAL_HARD_ONLY
    VSMMarkReceiver receiver = vsmLoadMarkReceiverDirect(id.xy, common);
    StructuredBuffer<ShadowPush> jobs = resolveUniform(ResourceHandle<StructuredBuffer<ShadowPush>>(common.geometry));
    StructuredBuffer<VirtualShadowMapProjectionGrid> contexts =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjectionGrid>>(common.arguments));
    uint candidateCount, fallback;
    uint2 localMask = vsmGridLocalLightMask(id.xy, receiver.linearDepth, receiver.valid, contexts, candidateCount, fallback);
    uint2 laneMask = uint2(localMask.x << 2u, (localMask.y << 2u) | (localMask.x >> 30u));
    uint2 waveMask = uint2(WaveActiveBitOr(laneMask.x), WaveActiveBitOr(laneMask.y));
    uint2 tileMask = waveMask;
    uint laneCount = WaveGetLaneCount();
    if (laneCount < 64u) {
        uint warpIndex = lane / laneCount;
        if (WaveIsFirstLane()) { gVsmMarkTileMaskWarps[warpIndex] = waveMask; }
        GroupMemoryBarrierWithGroupSync();
        uint warpCount = 64u / laneCount;
        tileMask = uint2(0u);
        for (uint w = 0u; w < warpCount; ++w) { tileMask |= gVsmMarkTileMaskWarps[w]; }
    }
    // Skip LDS mark-cache clearing and all face loops on tiles with zero local lights.
    if ((tileMask.x | tileMask.y) == 0u) { return; }
    vsmClearMarkCache(lane);
    uint pointMaskParity = 0u;
    for (uint word = 0u; word < 2u; ++word) {
        uint pending = tileMask[word];
        while (pending != 0u) {
            uint bit = uint(firstbitlow(pending));
            pending &= pending - 1u;
            bool member = (laneMask[word] & (1u << bit)) != 0u;
            VirtualShadowMapProjectionJobRange range = contexts[0].jobs[word * 32u + bit];
            vsmMarkViewRange(id, lane, jobs, range.first, range.count, member, receiver, pointMaskParity);
        }
    }
#else
#if !VSM_RECEIVER_MASK
    vsmClearMarkCacheEntries(lane);
#endif
    vsmStageDepthTile(group.xy, lane, common.view, common.depth);
    GroupMemoryBarrierWithGroupSync();
    VSMMarkReceiver receiver = vsmLoadMarkReceiverFromTile(id.xy);
    StructuredBuffer<ShadowPush> jobs = resolveUniform(ResourceHandle<StructuredBuffer<ShadowPush>>(common.geometry));
    uint pointMaskParity = 0u;
#if VSM_LIGHT_GRID_PROJECTION
    StructuredBuffer<VirtualShadowMapProjectionGrid> contexts =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjectionGrid>>(common.arguments));
    uint candidateCount, fallback;
    uint2 localMask = vsmGridLocalLightMask(id.xy, receiver.linearDepth, receiver.valid, contexts, candidateCount, fallback);
    uint2 laneMask = uint2(localMask.x << 2u, (localMask.y << 2u) | (localMask.x >> 30u));
#if VSM_VIEW_MARK_CELESTIAL
    if (receiver.valid) {
        laneMask.x |= uint(contexts[0].jobs[0].count != 0u) | (uint(contexts[0].jobs[1].count != 0u) << 1u);
    }
#endif
    uint2 waveMask = uint2(WaveActiveBitOr(laneMask.x), WaveActiveBitOr(laneMask.y));
    uint2 tileMask = waveMask;
    uint laneCount = WaveGetLaneCount();
    if (laneCount < 64u) {
        uint warpIndex = lane / laneCount;
        if (WaveIsFirstLane()) { gVsmMarkTileMaskWarps[warpIndex] = waveMask; }
        GroupMemoryBarrierWithGroupSync();
        uint warpCount = 64u / laneCount;
        tileMask = uint2(0u);
        for (uint w = 0u; w < warpCount; ++w) { tileMask |= gVsmMarkTileMaskWarps[w]; }
    }
    if ((tileMask.x | tileMask.y) == 0u) { return; }
    for (uint word = 0u; word < 2u; ++word) {
        uint pending = tileMask[word];
        while (pending != 0u) {
            uint bit = uint(firstbitlow(pending));
            pending &= pending - 1u;
            bool member = (laneMask[word] & (1u << bit)) != 0u;
            VirtualShadowMapProjectionJobRange range = contexts[0].jobs[word * 32u + bit];
            vsmMarkViewRange(id, lane, jobs, range.first, range.count, member, receiver, pointMaskParity);
        }
    }
#else
    vsmMarkViewRange(id, lane, jobs, 0u, common.triangleCount, receiver.valid, receiver, pointMaskParity);
#endif
#endif
}
#endif

