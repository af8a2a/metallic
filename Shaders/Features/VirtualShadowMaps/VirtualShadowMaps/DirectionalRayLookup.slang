// Shared VSM stage implementation unit included by VirtualShadowMaps stage modules.

#include "PermutationDefaults.slang"

#if VSM_DIRECTIONAL_PROJECTION || VSM_ONE_PASS_PROJECTION
// makeProjections owns this contract: fine XY axes are dyadic, every level
// (including coarse) shares rowZ, and the separate coarse XY encloses the scene.
// Keep both origins: lookup has texel dither; receiver-plane comparison does not.
struct VSMDirectionalRayBase
{
    float3 comparisonOrigin;
    uint receiverLevel;
    uint receiverMappingOffset;
    float invDepthScale;
};

struct VSMDirectionalRay
{
    float3 lookupOrigin;
    float3 step;
};

struct VSMDirectionalRayState
{
    VSMDirectionalRayBase base;
    VSMDirectionalRay ray;
    float depthScale;

    property float3 comparisonOrigin { get { return base.comparisonOrigin; } }
    property float3 lookupOrigin { get { return ray.lookupOrigin; } }
    property float3 step { get { return ray.step; } }
    property uint receiverLevel { get { return base.receiverLevel; } }
    property float receiverDepth { get { return base.comparisonOrigin.z; } }
    property float invDepthScale { get { return base.invDepthScale; } }
    property uint receiverMappingOffset { get { return base.receiverMappingOffset; } }
};

VSMDirectionalRayBase vsmCreateDirectionalRayBase(float3 position,
    ShadowProjection first, bool allowClipmaps, ShadowPush push, uint receiverLevel)
{
    VSMDirectionalRayBase rayBase;
    rayBase.comparisonOrigin = vsmProjectPosition(position, first);
    rayBase.receiverLevel = receiverLevel;
    uint tableSize = push.clipmapCount * push.virtualPagesPerAxis * push.virtualPagesPerAxis + 1u;
    rayBase.receiverMappingOffset = tableSize + first.page.x;
    rayBase.invDepthScale = 1.0 / length(first.rowZ.xyz);
    return rayBase;
}

VSMDirectionalRayBase vsmCreateDirectionalRayBase(float3 position,
    ShadowProjection first, StructuredBuffer<uint4> pages, ShadowPush push, uint receiverLevel)
{
    StructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.statistics));
    return vsmCreateDirectionalRayBase(position, first, statistics[5] == 0u, push, receiverLevel);
}

VSMDirectionalRayState vsmCreateDirectionalRayState(float3 position, float3 endpoint, float3 dither,
    StructuredBuffer<ShadowProjection> projections, StructuredBuffer<uint4> pages, ShadowPush push, uint receiverLevel, bool useGroupCache = false)
{
    ShadowProjection first = vsmGetCachedProjection(projections, receiverLevel, useGroupCache);
    VSMDirectionalRayBase base = vsmCreateDirectionalRayBase(position, first, pages, push, receiverLevel);
    float3 direction = endpoint - position;
    VSMDirectionalRay ray;
    ray.lookupOrigin = vsmProjectPosition(position + dither, first);
    ray.step = float3(dot(first.rowX.xyz, direction), dot(first.rowY.xyz, direction), dot(first.rowZ.xyz, direction));
    VSMDirectionalRayState state;
    state.base = base;
    state.ray = ray;
    state.depthScale = length(first.rowZ.xyz);
    return state;
}

VSMDirectionalRayState vsmCreateDirectionalRayState(float3 position, float3 endpoint, float3 dither,
    StructuredBuffer<ShadowProjection> projections, ShadowPush push, uint receiverLevel, bool useGroupCache = false)
{
    StructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.pages));
    return vsmCreateDirectionalRayState(position, endpoint, dither, projections, pages, push, receiverLevel, useGroupCache);
}

float3 vsmDirectionalRayPosition(VSMDirectionalRay ray, VSMDirectionalRayBase rayBase,
    float2 sourceTranslation, float sourceExtent, float time, uint level,
    uint coarseLevel, float2 levelTranslation, float targetExtent, bool lookup)
{
    float3 position = (lookup ? ray.lookupOrigin : rayBase.comparisonOrigin) + time * ray.step;
    float scale = (level == coarseLevel) ?
        (sourceExtent / targetExtent) :
        asfloat(uint(127 - (int(level) - int(rayBase.receiverLevel))) << 23u);
    float2 translation = levelTranslation - sourceTranslation * scale;
    position.xy = position.xy * scale + translation;
    return position;
}

float3 vsmDirectionalRayPosition(VSMDirectionalRay ray, VSMDirectionalRayBase rayBase,
    ShadowProjection receiverProj, float time, uint level,
    uint coarseLevel, ShadowProjection projection, bool lookup)
{
    return vsmDirectionalRayPosition(ray, rayBase, float2(receiverProj.rowX.w, receiverProj.rowY.w), receiverProj.metric.x,
        time, level, coarseLevel, float2(projection.rowX.w, projection.rowY.w), projection.metric.x, lookup);
}

bool vsmDirectionalRayMapping(float2 sourceTranslation, uint sourcePage, inout float3 projected,
    inout uint2 texel, StructuredBuffer<ShadowProjection> projections, StructuredBuffer<uint4> pages,
    ShadowPush push, uint level, out uint2 physical, out uint targetLevel, bool useGroupCache = false)
{
    uint tableSize = push.clipmapCount * push.virtualPagesPerAxis * push.virtualPagesPerAxis + 1u;
    uint4 mapping = pages[tableSize + sourcePage];
    vsmWorkAdd(push, kVSMWorkProjectionMappingLoads, 1u);
    physical = vsmMappingPhysicalCoord(mapping.y);
    targetLevel = vsmMappingLevel(mapping.y);
    if (mapping.w == 0u) {
        vsmWorkAdd(push, kVSMWorkProjectionMappingSlowPaths, 1u);
        return false;
    }
    if (mapping.w == 1u || targetLevel == push.clipmapCount) { return true; }
    // Directional propagation publishes only own/relative tags. Unsupported
    // integer layouts publish tag zero and retain the explicit level search.
    vsmMapDirectionalAncestor(mapping, sourceTranslation, projected, texel, projections, push, level, useGroupCache);
    return true;
}

struct VSMDirectionalRayCache
{
    uint lastPage;
    uint lastPhysicalPacked;
};

[ForceInline]
uint2 vsmDirectionalAtlasTexel(uint2 physical, uint2 virtualTexel, ShadowPush push)
{
#if VSM_PROJECTION_PAGE_SHIFT >= 0
    return vsmAtlasTexel(physical, vsmPageLocalTexel(virtualTexel, push.pageSize), push.pageSize);
#else
    return vsmAtlasTexelFromVirtual(physical, virtualTexel, push.pageSize);
#endif
}

ShadowLookup vsmSampleDirectionalAtlasPage(
    uint2 physical, uint level, float3 projected, uint2 virtualTexel,
    VSMAtlas atlas, ShadowPush push)
{
    ShadowLookup result;
    result.projectionsHandle = push.projections;
    result.level = level;
    result.projected = projected;
    result.virtualTexel = virtualTexel;
    result.storedDepth = vsmAtlasLoad(atlas, vsmDirectionalAtlasTexel(physical, virtualTexel, push), push);
    vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, 1u);
    result.valid = true;
    return result;
}

ShadowLookup vsmSamplePhysicalPage(
    uint physicalPage, uint level, float3 projected, uint2 virtualTexel,
    VSMAtlas atlas, ShadowPush push)
{
    uint2 physical = vsmPhysicalPageCoord(physicalPage, push.physicalPagesX);
    return vsmSampleDirectionalAtlasPage(physical, level, projected, virtualTexel, atlas, push);
}

[noinline]
ShadowLookup vsmDirectionalRayLookupSlow(
    float3 p, uint2 texel, uint page, uint4 mapping, bool inBounds,
    float time, VSMDirectionalRay ray, VSMDirectionalRayBase rayBase,
    StructuredBuffer<ShadowProjection> projections, StructuredBuffer<uint4> pages,
    VSMAtlas atlas, ShadowPush push, inout uint3 counts, inout VSMDirectionalRayCache cache, bool useGroupCache)
{
    ShadowLookup result;
    result.projectionsHandle = push.projections;
    result.valid = false;
    result.storedDepth = 0.0;
    result.level = push.clipmapCount;
    result.projected = p;
    result.virtualTexel = texel;

    if (p.z < 0.0 || p.z > 1.0) {
        cache.lastPage = 0xffffffffu;
        return result;
    }

    ShadowProjection receiverProj = vsmGetCachedProjection(projections, rayBase.receiverLevel, useGroupCache);
    float2 sourceTranslation = float2(receiverProj.rowX.w, receiverProj.rowY.w);

    bool mappedToCoarse = false;
    if (inBounds) {
        if (mapping.w == 0u) {
            vsmWorkAdd(push, kVSMWorkProjectionMappingSlowPaths, 1u);
            vsmWorkAdd(push, kVSMWorkProjectionPageTableLoads, 1u);
            uint4 entry = pages[page];
            if (entry.x != 0xffffffffu && (entry.y & 2u) != 0u && (entry.w & 1u) != 0u) {
                return vsmSamplePhysicalPage(entry.x, rayBase.receiverLevel, p, texel, atlas, push);
            }
        } else if (vsmMappingLevel(mapping.y) == push.clipmapCount) {
            mappedToCoarse = true;
        } else {
            vsmMapDirectionalAncestor(mapping, sourceTranslation, p, texel, projections, push, rayBase.receiverLevel, useGroupCache);
            return vsmSampleDirectionalAtlasPage(vsmMappingPhysicalCoord(mapping.y), vsmMappingLevel(mapping.y),
                p, texel, atlas, push);
        }
    } else {
        cache.lastPage = 0xffffffffu;
    }

    if (!mappedToCoarse) {
        float2 basePXY = p.xy;
        bool pow2Vpa = (push.virtualPagesPerAxis & (push.virtualPagesPerAxis - 1u)) == 0u && push.virtualPagesPerAxis != 0u;
        uint vpaShift = pow2Vpa ? uint(firstbitlow(push.virtualPagesPerAxis)) : 0u;
#if VSM_PROJECTION_PAGE_SHIFT >= 0
        bool isPow2 = pow2Vpa;
        uint pageSizeShift = uint(VSM_PROJECTION_PAGE_SHIFT);
#else
        bool pow2Page = (push.pageSize & (push.pageSize - 1u)) == 0u && push.pageSize != 0u;
        bool isPow2 = pow2Vpa && pow2Page;
        uint pageSizeShift = pow2Page ? uint(firstbitlow(push.pageSize)) : 0u;
#endif
        for (uint level = rayBase.receiverLevel + 1u; level < push.clipmapCount; ++level) {
            ShadowProjection projection = projections[level];
            float2 levelTranslation = float2(projection.rowX.w, projection.rowY.w);
            uint levelPageOffset = projection.page.x;
            float scale = asfloat(uint(127 - (int(level) - int(rayBase.receiverLevel))) << 23u);
            float2 translation = levelTranslation - sourceTranslation * scale;
            float3 fallbackP = float3(basePXY * scale + translation, p.z);
            float margin = 1.0 / float(push.virtualPagesPerAxis * push.pageSize);
            if (!(all(fallbackP.xy >= -1.0 + margin) && all(fallbackP.xy < 1.0 - margin) &&
                  fallbackP.z >= 0.0 && fallbackP.z <= 1.0)) { continue; }
            uint2 fallbackTexel = uint2(floor((fallbackP.xy * 0.5 + 0.5) * float(push.virtualPagesPerAxis * push.pageSize)));
            uint fallbackPage;
            if (isPow2) {
                uint2 pageXY = fallbackTexel >> pageSizeShift;
                fallbackPage = levelPageOffset + ((pageXY.y << vpaShift) | pageXY.x);
            } else {
                uint2 pageCoord = fallbackTexel / push.pageSize;
                fallbackPage = levelPageOffset + pageCoord.y * push.virtualPagesPerAxis + pageCoord.x;
            }
            uint2 mappedPhysical;
            uint mappedLevel;
            if (vsmDirectionalRayMapping(levelTranslation, fallbackPage, fallbackP, fallbackTexel,
                    projections, pages, push, level, mappedPhysical, mappedLevel, useGroupCache)) {
                if (mappedLevel == push.clipmapCount) { break; }
                return vsmSampleDirectionalAtlasPage(mappedPhysical, mappedLevel, fallbackP, fallbackTexel, atlas, push);
            }
            vsmWorkAdd(push, kVSMWorkProjectionPageTableLoads, 1u);
            uint4 entry = pages[fallbackPage];
            if (entry.x == 0xffffffffu || (entry.y & 2u) == 0u || (entry.w & 1u) == 0u) { continue; }
            return vsmSamplePhysicalPage(entry.x, level, fallbackP, fallbackTexel, atlas, push);
        }
    }

    ShadowProjection coarse = vsmGetCachedProjection(projections, push.clipmapCount, useGroupCache);
    result.projected = vsmDirectionalRayPosition(ray, rayBase, receiverProj, time, push.clipmapCount, push.clipmapCount, coarse, true);
    if (!vsmContains(result.projected, coarse, push.pageSize, false)) { return result; }
    vsmWorkAdd(push, kVSMWorkProjectionPageTableLoads, 1u);
    uint4 coarseEntry = pages[coarse.page.x];
    bool coarseValid = (coarseEntry.y & 2u) != 0u && (coarseEntry.w & 1u) != 0u;
    if (!coarseValid) {
        ++counts.z;
        return result;
    }
    uint2 coarsePhysicalCoord = vsmPhysicalPageCoord(coarseEntry.x, push.physicalPagesX);
    uint2 coarseTexel = vsmVirtualTexel(result.projected, coarse, push.pageSize);
    ++counts.y;
    return vsmSampleDirectionalAtlasPage(coarsePhysicalCoord, push.clipmapCount, result.projected, coarseTexel, atlas, push);
}

ShadowLookup vsmDirectionalRayLookup(float time, float3 stepOffset, VSMDirectionalRay ray, VSMDirectionalRayBase rayBase,
    StructuredBuffer<ShadowProjection> projections, StructuredBuffer<uint4> pages,
    VSMAtlas atlas, ShadowPush push, inout uint3 counts, inout VSMDirectionalRayCache cache, bool useGroupCache = false)
{
    ++counts.x;
    float3 p = ray.lookupOrigin + stepOffset;
    if (p.z < 0.0 || p.z > 1.0) {
        cache.lastPage = 0xffffffffu;
        ShadowLookup invalidResult;
        invalidResult.projectionsHandle = push.projections;
        invalidResult.level = push.clipmapCount;
        invalidResult.projected = p;
        invalidResult.virtualTexel = uint2(0u);
        invalidResult.storedDepth = 0.0;
        invalidResult.valid = false;
        return invalidResult;
    }
    StructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.statistics));
    bool allowClipmaps = statistics[5] == 0u;
    float receiverRes = float(push.virtualPagesPerAxis * push.pageSize);
    float halfRes = 0.5 * receiverRes;
    float marginMax = 1.0 - (1.0 / receiverRes);
    if (allowClipmaps) {
        if (all(abs(p.xy) < marginMax)) {
            uint2 texel = uint2(fma(p.xy, float2(halfRes), float2(halfRes)));
            bool pow2Vpa = (push.virtualPagesPerAxis & (push.virtualPagesPerAxis - 1u)) == 0u && push.virtualPagesPerAxis != 0u;
            uint vpaShift = pow2Vpa ? uint(firstbitlow(push.virtualPagesPerAxis)) : 0u;
#if VSM_PROJECTION_PAGE_SHIFT >= 0
            uint2 pageCoord = texel >> VSM_PROJECTION_PAGE_SHIFT;
            uint2 localTexel = vsmPageLocalTexel(texel, push.pageSize);
            uint pageOffset = pow2Vpa ? ((pageCoord.y << vpaShift) | pageCoord.x) :
                (pageCoord.y * push.virtualPagesPerAxis + pageCoord.x);
#else
            uint2 pageCoord = texel / push.pageSize;
            uint2 localTexel = texel % push.pageSize;
            uint pageOffset = pageCoord.y * push.virtualPagesPerAxis + pageCoord.x;
#endif
            uint page = projections[rayBase.receiverLevel].page.x + pageOffset;
            vsmWorkAdd(push, kVSMWorkProjectionMappingLoads, 1u);
            if (page != cache.lastPage) {
                uint4 mapping = pages[rayBase.receiverMappingOffset + pageOffset];
                if (mapping.w == 1u) {
                    uint2 physical = vsmMappingPhysicalCoord(mapping.y);
                    cache.lastPhysicalPacked = vsmPackAtlasPage(physical, push);
                    cache.lastPage = page;
                } else {
                    cache.lastPage = 0xffffffffu;
                    return vsmDirectionalRayLookupSlow(p, texel, page, mapping, true, time, ray, rayBase, projections, pages, atlas, push, counts, cache, useGroupCache);
                }
            }
            float storedDepth = vsmLoadPackedAtlasPage(atlas, cache.lastPhysicalPacked, localTexel, push);
            vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, 1u);
            ShadowLookup result;
            result.projectionsHandle = push.projections;
            result.level = rayBase.receiverLevel;
            result.projected = p;
            result.virtualTexel = texel;
            result.storedDepth = storedDepth;
            result.valid = true;
            return result;
        }
        return vsmDirectionalRayLookupSlow(p, uint2(0u), 0u, uint4(0u), false, time, ray, rayBase, projections, pages, atlas, push, counts, cache, useGroupCache);
    }
    return vsmDirectionalRayLookupSlow(p, uint2(0u), 0u, uint4(0u), false, time, ray, rayBase, projections, pages, atlas, push, counts, cache, useGroupCache);
}

ShadowLookup vsmDirectionalRayLookup(float time, VSMDirectionalRay ray, VSMDirectionalRayBase rayBase,
    StructuredBuffer<ShadowProjection> projections, StructuredBuffer<uint4> pages,
    VSMAtlas atlas, ShadowPush push, inout uint3 counts, inout VSMDirectionalRayCache cache, bool useGroupCache = false)
{
    return vsmDirectionalRayLookup(time, time * ray.step, ray, rayBase, projections, pages, atlas, push, counts, cache, useGroupCache);
}

ShadowLookup vsmDirectionalRayLookup(float time, VSMDirectionalRay ray, VSMDirectionalRayBase rayBase,
    StructuredBuffer<ShadowProjection> projections, StructuredBuffer<uint4> pages,
    VSMAtlas atlas, ShadowPush push, inout uint3 counts, bool useGroupCache = false)
{
    VSMDirectionalRayCache localCache;
    localCache.lastPage = 0xffffffffu;
    localCache.lastPhysicalPacked = 0u;
    return vsmDirectionalRayLookup(time, ray, rayBase, projections, pages, atlas, push, counts, localCache, useGroupCache);
}

ShadowLookup vsmDirectionalRayLookup(float time, VSMDirectionalRay ray, VSMDirectionalRayBase rayBase,
    StructuredBuffer<ShadowProjection> projections, ShadowPush push, inout uint3 counts, bool useGroupCache = false)
{
    StructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.pages));
    VSMAtlas atlas = resolveUniform(ResourceHandle<VSMAtlas>(push.atlas));
    return vsmDirectionalRayLookup(time, ray, rayBase, projections, pages, atlas, push, counts, useGroupCache);
}

ShadowLookup vsmDirectionalRayLookup(float time, VSMDirectionalRayState ray,
    StructuredBuffer<ShadowProjection> projections, StructuredBuffer<uint4> pages,
    VSMAtlas atlas, ShadowPush push, inout uint3 counts, inout VSMDirectionalRayCache cache, bool useGroupCache = false)
{
    return vsmDirectionalRayLookup(time, ray.ray, ray.base, projections, pages, atlas, push, counts, cache, useGroupCache);
}

ShadowLookup vsmDirectionalRayLookup(float time, VSMDirectionalRayState ray,
    StructuredBuffer<ShadowProjection> projections, StructuredBuffer<uint4> pages,
    VSMAtlas atlas, ShadowPush push, inout uint3 counts, bool useGroupCache = false)
{
    return vsmDirectionalRayLookup(time, ray.ray, ray.base, projections, pages, atlas, push, counts, useGroupCache);
}

ShadowLookup vsmDirectionalRayLookup(float time, VSMDirectionalRayState ray,
    StructuredBuffer<ShadowProjection> projections, ShadowPush push, inout uint3 counts, bool useGroupCache = false)
{
    return vsmDirectionalRayLookup(time, ray.ray, ray.base, projections, push, counts, useGroupCache);
}

float vsmDirectionalRayDepth(float depth, VSMDirectionalRayBase rayBase)
{
    return (depth - rayBase.comparisonOrigin.z) * rayBase.invDepthScale;
}

float vsmDirectionalRayDepth(float depth, VSMDirectionalRayState ray)
{
    return vsmDirectionalRayDepth(depth, ray.base);
}

void vsmDirectionalSampleCompareAndReference(
    ShadowLookup sample, float time, float3 stepOffset, VSMDirectionalRay dirRay,
    VSMDirectionalRayBase rayBase, StructuredBuffer<ShadowProjection> projections,
    ShadowPush push, float receiverInvResolution, float coarseInvResolution,
    float2 normalSlope, float biasZ, bool useGroupCache,
    out float compare, out float reference)
{
    ShadowProjection receiverProj = vsmGetCachedProjection(projections, rayBase.receiverLevel, useGroupCache);
    if (sample.level == rayBase.receiverLevel) {
        float2 sampleNDC = fma(float2(sample.virtualTexel), float2(receiverInvResolution), float2(0.5 * receiverInvResolution - 1.0));
        float2 offset = sampleNDC - (rayBase.comparisonOrigin.xy + stepOffset.xy);
        float correction = -dot(normalSlope * receiverProj.metric.x, offset);
        float relDepth = stepOffset.z + correction + biasZ;
        compare = rayBase.comparisonOrigin.z + relDepth;
        reference = relDepth * rayBase.invDepthScale;
    } else {
        ShadowProjection projection = projections[sample.level];
        float extent = projection.metric.x;
        float3 projected = vsmDirectionalRayPosition(dirRay, rayBase, receiverProj, time, sample.level, push.clipmapCount, projection, false);
        float invResolution = (sample.level == push.clipmapCount) ? coarseInvResolution : receiverInvResolution;
        compare = vsmDirectionalComparisonDepth(projected, sample.virtualTexel,
            extent, invResolution, normalSlope, biasZ);
        reference = vsmDirectionalRayDepth(compare, rayBase);
    }
}
#endif

