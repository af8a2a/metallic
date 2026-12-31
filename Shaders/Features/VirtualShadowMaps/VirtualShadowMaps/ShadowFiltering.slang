// Shared VSM stage implementation unit included by VirtualShadowMaps stage modules.

#include "PermutationDefaults.slang"

float vsmRayDepth(float depth, ShadowProjection projection, uint2 virtualTexel, float3 receiver, uint pageSize)
{
#if VSM_DIRECTIONAL_PROJECTION
    return (depth - dot(projection.rowZ, float4(receiver, 1.0))) / length(projection.rowZ.xyz);
#else
    if (projection.metric.w < 0.5) {
        return (depth - dot(projection.rowZ, float4(receiver, 1.0))) / length(projection.rowZ.xyz);
    }
    float2 ndc = (float2(virtualTexel) + 0.5) *
        (2.0 / float(projection.page.y * pageSize)) - 1.0;
    float3 forward = normalize(projection.rowW.xyz);
    float3 texelRay = forward + projection.metric.x *
        (normalize(projection.rowX.xyz) * ndc.x + normalize(projection.rowY.xyz) * ndc.y);
    float scale = dot(projection.rowZ.xyz, forward);
    float offset = dot(projection.rowZ, float4(projection.originNear.xyz, 1.0));
    // Inverse radial depth gives every cube face the same continuous history
    // coordinate. Larger values, as for directional depth, are toward the light.
    return (depth - scale) / (offset * length(texelRay));
#endif
}

#if VSM_DIRECTIONAL_PROJECTION || VSM_ONE_PASS_PROJECTION
#ifndef VSM_ONE_PASS_DIR_FILTER_MODE
#define VSM_ONE_PASS_DIR_FILTER_MODE -1
#endif
#ifndef VSM_ONE_PASS_LOCAL_FILTER_MODE
#define VSM_ONE_PASS_LOCAL_FILTER_MODE -1
#endif
#if (VSM_PROJECTION_FILTER_MODE != 2 && VSM_PROJECTION_FILTER_MODE != 3) && (VSM_ONE_PASS_DIR_FILTER_MODE != 2 && VSM_ONE_PASS_DIR_FILTER_MODE != 3)
float vsmFilterDirectionalPCF(float3 position, float3 normal, float3 toLight, float ndotl,
    uint receiverLevel, bool allowClipmaps, bool ownReceiverMapping,
    float3 centerProjected, uint2 receiverVirtualTexel, uint receiverPhysicalPage,
    StructuredBuffer<ShadowProjection> projections, ShadowProjection receiverProj,
    ShadowPush push, inout uint3 filterCounts, bool useGroupCache,
    uint selectedLevel = 0xffffffffu, bool ownFirstLevelMapping = false)
{
    ShadowProjection proj0 = vsmGetCachedProjection(projections, 0u, useGroupCache);
    // Directional projections store rowX.xyz = right / extent, rowY.xyz = up / extent,
    // metric.x = extent, and rowZ.xyz = toLight * length(rowZ.xyz).
    float extentR = receiverProj.metric.x;
    float3 right = receiverProj.rowX.xyz * extentR;
    float3 up = receiverProj.rowY.xyz * extentR;
    float rowZLen = dot(proj0.rowZ.xyz, toLight);
    float invDenom = abs(ndotl) > 1e-5 ? (rowZLen / ndotl) : 0.0;
    float2 normalSlope = float2(dot(normal, right), dot(normal, up)) * invDenom;
    float biasZ = proj0.metric.z;
    float normalBiasTexels = vsmNormalBiasTexels(push);
    float2 normalXY = normalBiasTexels > 0.0 ? float2(dot(normal, right), dot(normal, up)) : float2(0.0);

    float receiverResolution = float(push.virtualPagesPerAxis * push.pageSize);
    float receiverHalfRes = 0.5 * receiverResolution;
    float receiverInvRes = 2.0 / receiverResolution;
    float absRadius = abs(push.pcfRadius);

    // Fast path: when center is own-mapped on receiverLevel (or on firstLevel strictly
    // outside level-1's clipmap footprint) and all 9 taps stay inside the clipmap inset,
    // depth range [0, 1], and the same physical page, sample all 9 texels directly from
    // the pre-resolved atlas page/layer with zero extra clipmap or page-table lookups.
    bool canUseSelectedFastPath = ownReceiverMapping ||
        (ownFirstLevelMapping && selectedLevel < push.clipmapCount && receiverPhysicalPage != 0xffffffffu);
    if (canUseSelectedFastPath) {
        bool sameAsReceiver = ownReceiverMapping || selectedLevel == receiverLevel;
        ShadowProjection sampleProj = sameAsReceiver ? receiverProj :
            vsmGetCachedProjection(projections, selectedLevel, useGroupCache);
        float extentS = sampleProj.metric.x;
        float levelScale = sameAsReceiver ? 1.0 : (receiverProj.metric.y / max(sampleProj.metric.y, 1e-9));
        float scaledRadius = push.pcfRadius * levelScale;
        float absScaledRadius = abs(scaledRadius);
        float2 biasedCenterProjectedXY = centerProjected.xy;
        float effectiveBiasZ = biasZ;
        if (normalBiasTexels > 0.0) {
            biasedCenterProjectedXY += normalXY * (normalBiasTexels * receiverInvRes);
            effectiveBiasZ += vsmDirectionalNormalBiasDepthZ(ndotl, normalBiasTexels, sampleProj.metric.y, rowZLen);
        }
        bool clearOfFinerLevel = sameAsReceiver ||
            any(abs(biasedCenterProjectedXY) > (0.5 + (1.0 / float(max(push.virtualPagesPerAxis, 1u))) + absScaledRadius * receiverInvRes));
        if (clearOfFinerLevel) {
            float2 centerTexelF = fma(biasedCenterProjectedXY, float2(receiverHalfRes), float2(receiverHalfRes));
            float2 lowTexelF = centerTexelF - absScaledRadius;
            float2 highTexelF = centerTexelF + absScaledRadius;
            float zHalfSpan = (abs(normalSlope.x) + abs(normalSlope.y)) * (absRadius * receiverProj.metric.y);
            if (all(lowTexelF >= 0.5) && all(highTexelF < receiverResolution - 0.5) &&
                (centerProjected.z - zHalfSpan >= 0.0) && (centerProjected.z + zHalfSpan <= 1.0)) {
                uint2 minTexel = uint2(floor(lowTexelF));
                uint2 maxTexel = uint2(floor(highTexelF));
#if VSM_PROJECTION_PAGE_SHIFT >= 0
                uint2 minPage = minTexel >> VSM_PROJECTION_PAGE_SHIFT;
                uint2 maxPage = maxTexel >> VSM_PROJECTION_PAGE_SHIFT;
                uint2 ownPage = receiverVirtualTexel >> VSM_PROJECTION_PAGE_SHIFT;
#else
                uint2 minPage = minTexel / push.pageSize;
                uint2 maxPage = maxTexel / push.pageSize;
                uint2 ownPage = receiverVirtualTexel / push.pageSize;
#endif
                if (all(minPage == maxPage) && all(minPage == ownPage)) {
                    VSMAtlas atlas = resolveUniform(ResourceHandle<VSMAtlas>(push.atlas));
                    // Scalarize physical page base & layer into SGPRs when all lanes share one page.
                    uint firstPhys = WaveReadLaneFirst(receiverPhysicalPage);
                    uint2 pageOrigin;
                    uint atlasLayer;
                    if (WaveActiveAllTrue(receiverPhysicalPage == firstPhys)) {
                        uint2 physical = vsmPhysicalPageCoord(firstPhys, push.physicalPagesX);
                        vsmAtlasPageBase(physical, push, pageOrigin, atlasLayer);
                    } else {
                        uint2 physical = vsmPhysicalPageCoord(receiverPhysicalPage, push.physicalPagesX);
                        vsmAtlasPageBase(physical, push, pageOrigin, atlasLayer);
                    }

                    float2 sampleScaledSlope = normalSlope * extentS;
                    float2 texelSlope = -sampleScaledSlope * receiverInvRes;
                    float2 centerSampleNDC = fma(float2(receiverVirtualTexel), float2(receiverInvRes),
                        float2(0.5 * receiverInvRes - 1.0));
                    float centerCompareZ = centerProjected.z -
                        dot(sampleScaledSlope, centerSampleNDC - biasedCenterProjectedXY) + effectiveBiasZ;

                    float sum = 0.0;
                    [unroll]
                    for (int y = -1; y <= 1; ++y) {
                        uint ty = uint(floor(centerTexelF.y + float(y) * scaledRadius));
                        uint localY = vsmPageLocalTexel(uint2(0u, ty), push.pageSize).y;
                        float compareRow = fma(texelSlope.y, float(int(ty) - int(receiverVirtualTexel.y)), centerCompareZ);
                        [unroll]
                        for (int x = -1; x <= 1; ++x) {
                            uint tx = uint(floor(centerTexelF.x + float(x) * scaledRadius));
                            uint localX = vsmPageLocalTexel(uint2(tx, 0u), push.pageSize).x;
                            float storedDepth = vsmAtlasLoadPage(atlas, pageOrigin, atlasLayer, uint2(localX, localY));
                            float compare = fma(texelSlope.x, float(int(tx) - int(receiverVirtualTexel.x)), compareRow);
                            sum += storedDepth == 0.0 || compare >= storedDepth ? 1.0 : 0.0;
                        }
                    }
                    filterCounts.x += 9u;
                    vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, 9u);
                    return sum / 9.0;
                } else if (maxPage.x - minPage.x <= 1u && maxPage.y - minPage.y <= 1u) {
                    // Page-boundary fast path: resolve the 2 (edge) or 4 (corner) adjacent
                    // pages directly on sampleProj once instead of running 9 clipmap searches.
                    StructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.pages));
                    uint2 pageOriginGrid[2][2] = { { uint2(0u), uint2(0u) }, { uint2(0u), uint2(0u) } };
                    uint atlasLayerGrid[2][2] = { { 0u, 0u }, { 0u, 0u } };
                    bool allMapped = true;
                    [unroll]
                    for (uint gy = 0u; gy <= 1u; ++gy) {
                        uint py = gy == 0u ? minPage.y : maxPage.y;
                        if (gy == 1u && maxPage.y == minPage.y) {
                            pageOriginGrid[1][0] = pageOriginGrid[0][0];
                            atlasLayerGrid[1][0] = atlasLayerGrid[0][0];
                            pageOriginGrid[1][1] = pageOriginGrid[0][1];
                            atlasLayerGrid[1][1] = atlasLayerGrid[0][1];
                            break;
                        }
                        [unroll]
                        for (uint gx = 0u; gx <= 1u; ++gx) {
                            uint px = gx == 0u ? minPage.x : maxPage.x;
                            if (gx == 1u && maxPage.x == minPage.x) {
                                pageOriginGrid[gy][1] = pageOriginGrid[gy][0];
                                atlasLayerGrid[gy][1] = atlasLayerGrid[gy][0];
                                break;
                            }
                            uint phys = receiverPhysicalPage;
                            if (px != ownPage.x || py != ownPage.y) {
                                uint pageIdx = sampleProj.page.x + py * sampleProj.page.y + px;
                                vsmWorkAdd(push, kVSMWorkProjectionPageTableLoads, 1u);
                                uint4 entry = pages[pageIdx];
                                if (entry.x == 0xffffffffu || (entry.y & 2u) == 0u || (entry.w & 1u) == 0u) {
                                    allMapped = false;
                                } else {
                                    phys = entry.x;
                                }
                            }
                            if (allMapped) {
                                uint2 physical = vsmPhysicalPageCoord(phys, push.physicalPagesX);
                                vsmAtlasPageBase(physical, push, pageOriginGrid[gy][gx], atlasLayerGrid[gy][gx]);
                            }
                        }
                    }
                    if (allMapped) {
                        VSMAtlas atlas = resolveUniform(ResourceHandle<VSMAtlas>(push.atlas));
                        float2 sampleScaledSlope = normalSlope * extentS;
                        float2 texelSlope = -sampleScaledSlope * receiverInvRes;
                        float2 centerSampleNDC = fma(float2(receiverVirtualTexel), float2(receiverInvRes),
                            float2(0.5 * receiverInvRes - 1.0));
                        float centerCompareZ = centerProjected.z -
                            dot(sampleScaledSlope, centerSampleNDC - biasedCenterProjectedXY) + effectiveBiasZ;
                        float sum = 0.0;
                        [unroll]
                        for (int y = -1; y <= 1; ++y) {
                            uint ty = uint(floor(centerTexelF.y + float(y) * scaledRadius));
#if VSM_PROJECTION_PAGE_SHIFT >= 0
                            uint py = ty >> VSM_PROJECTION_PAGE_SHIFT;
#else
                            uint py = ty / push.pageSize;
#endif
                            uint gy = py != minPage.y ? 1u : 0u;
                            uint localY = vsmPageLocalTexel(uint2(0u, ty), push.pageSize).y;
                            float compareRow = fma(texelSlope.y, float(int(ty) - int(receiverVirtualTexel.y)), centerCompareZ);
                            [unroll]
                            for (int x = -1; x <= 1; ++x) {
                                uint tx = uint(floor(centerTexelF.x + float(x) * scaledRadius));
#if VSM_PROJECTION_PAGE_SHIFT >= 0
                                uint px = tx >> VSM_PROJECTION_PAGE_SHIFT;
#else
                                uint px = tx / push.pageSize;
#endif
                                uint gx = px != minPage.x ? 1u : 0u;
                                uint localX = vsmPageLocalTexel(uint2(tx, 0u), push.pageSize).x;
                                float storedDepth = vsmAtlasLoadPage(atlas, pageOriginGrid[gy][gx], atlasLayerGrid[gy][gx], uint2(localX, localY));
                                float compare = fma(texelSlope.x, float(int(tx) - int(receiverVirtualTexel.x)), compareRow);
                                sum += storedDepth == 0.0 || compare >= storedDepth ? 1.0 : 0.0;
                            }
                        }
                        filterCounts.x += 9u;
                        vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, 9u);
                        return sum / 9.0;
                    }
                }
            }
        }
    }

    // Boundary / ancestor / coarse fallback: still hoist allowClipmaps, basis, and normalSlope.
    ShadowFace face = vsmFilterFace(push, 0u);
    float scale = push.pcfRadius * receiverProj.metric.y;
    float3 rightStep = right * scale;
    float3 upStep = up * scale;
    float2 normalStep = float2(dot(normal, rightStep), dot(normal, upStep));
    float3 toLightInvDenom = abs(ndotl) > 1e-5 ? (toLight / ndotl) : float3(0.0);
    float3 basePos = normalBiasTexels > 0.0 ?
        (position + (right * normalXY.x + up * normalXY.y) * (normalBiasTexels * receiverProj.metric.y)) : position;
    float sum = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float3 offset = rightStep * float(x) + upStep * float(y);
            float3 tap = basePos + (offset - toLightInvDenom * (normalStep.x * float(x) + normalStep.y * float(y)));
#if VSM_LOCAL_SMRT_STATE_REUSE && !VSM_DIRECTIONAL_PROJECTION
            VSMLocalSMRTLookupState unusedState = {};
            ShadowLookup sample = vsmFilterLookupFace(tap, push, receiverLevel, face, allowClipmaps, filterCounts, false, unusedState);
#else
            ShadowLookup sample = vsmFilterLookupFace(tap, push, receiverLevel, face, allowClipmaps, filterCounts);
#endif
            if (!sample.valid || sample.storedDepth == 0.0) {
                sum += 1.0;
            } else {
                ShadowProjection sampleProj = vsmLookupProjection(sample);
                float invRes = 2.0 / float(sampleProj.page.y * push.pageSize);
                float tapBiasZ = biasZ;
                if (normalBiasTexels > 0.0) {
                    tapBiasZ += vsmDirectionalNormalBiasDepthZ(ndotl, normalBiasTexels, sampleProj.metric.y, rowZLen);
                }
                float compare = vsmDirectionalComparisonDepth(sample.projected, sample.virtualTexel,
                    sampleProj.metric.x, invRes, normalSlope, tapBiasZ);
                sum += compare >= sample.storedDepth ? 1.0 : 0.0;
            }
        }
    }
    return sum / 9.0;
}
#endif

#if (VSM_PROJECTION_FILTER_MODE == 3 || VSM_PROJECTION_FILTER_MODE < 0) && (VSM_ONE_PASS_DIR_FILTER_MODE == 3 || VSM_ONE_PASS_DIR_FILTER_MODE == -1)
// Slow out-of-line PCSS fallback for rare clipmap-edge / unmapped-neighbor pixels.
// Kept [noinline] so Path A/B waves keep minimal VGPR footprint and high occupancy.
[noinline]
float vsmFilterDirectionalPCSSSlow(float3 position, float3 normal, float3 toLight, float3 right, float3 up,
    float ndotl, float rowZLen, float biasZ, float normalBiasTexels,
    float2 normalSlope, float texelSizeS, float tanSun, float searchRadiusTexels,
    float effectiveMaxRadiusTexels, float minRadiusTexels, float blockerConeBias,
    uint blockerSamples, uint filterSamples, float rotAngle,
    uint receiverLevel, bool allowClipmaps, ShadowPush push, inout uint3 filterCounts)
{
    ShadowFace face = vsmFilterFace(push, 0u);
    float searchRadiusWorld = searchRadiusTexels * texelSizeS;
    float2 normalXY = normalBiasTexels > 0.0 ? float2(dot(normal, right), dot(normal, up)) : float2(0.0);
    float3 basePos = normalBiasTexels > 0.0 ?
        (position + (right * normalXY.x + up * normalXY.y) * (normalBiasTexels * texelSizeS)) : position;
    float invNdotl = ndotl > 1e-4 ? (1.0 / max(ndotl, 0.25)) : 0.0;
    float invBlockerN = 1.0 / float(blockerSamples);
    float2 dir;
    sincos(rotAngle, dir.y, dir.x);
    const float kCosG = -0.737368878;
    const float kSinG = 0.675490294;

    uint blockerCount = 0u;
    float blockerDistSum = 0.0;
    bool nearHit = false;
    float coneScaleWorld = blockerConeBias * searchRadiusWorld;

    for (uint i = 0u; i < blockerSamples; ++i) {
        float r = sqrt((float(i) + 0.5) * invBlockerN);
        float2 disk = dir * r;
        dir = float2(fma(dir.x, kCosG, -dir.y * kSinG), fma(dir.x, kSinG, dir.y * kCosG));
        float3 offset = (right * disk.x + up * disk.y) * searchRadiusWorld;
        float3 tap = basePos + offset - toLight * (dot(normal, offset) * invNdotl);
#if VSM_LOCAL_SMRT_STATE_REUSE && !VSM_DIRECTIONAL_PROJECTION
        VSMLocalSMRTLookupState unusedState = {};
        ShadowLookup sample = vsmFilterLookupFace(tap, push, receiverLevel, face, allowClipmaps, filterCounts, false, unusedState);
#else
        ShadowLookup sample = vsmFilterLookupFace(tap, push, receiverLevel, face, allowClipmaps, filterCounts);
#endif
        if (sample.valid && sample.storedDepth > 0.0) {
            ShadowProjection sp = vsmLookupProjection(sample);
            float invRes = 2.0 / float(sp.page.y * push.pageSize);
            float tapBiasZ = biasZ + (normalBiasTexels > 0.0 ?
                vsmDirectionalNormalBiasDepthZ(ndotl, normalBiasTexels, sp.metric.y, rowZLen) : 0.0);
            float compare = vsmDirectionalComparisonDepth(sample.projected, sample.virtualTexel,
                sp.metric.x, invRes, normalSlope, tapBiasZ);
            if (sample.storedDepth > compare) {
                nearHit = true;
                float coneZ = coneScaleWorld * rowZLen * r;
                if (sample.storedDepth > compare + coneZ) {
                    blockerDistSum += max(sample.storedDepth - compare, 0.0) / max(rowZLen, 1e-12);
                    ++blockerCount;
                }
            }
        }
    }

    if (blockerCount == 0u && !nearHit) { return 1.0; }
    if (blockerCount == blockerSamples) { return 0.0; }

    float penumbraTexels = minRadiusTexels;
    if (blockerCount > 0u) {
        float avgDist = blockerDistSum / float(blockerCount);
        float rawTexels = (avgDist * tanSun) / max(texelSizeS, 1e-6);
        penumbraTexels = clamp(vsmTaperPCSSRadius(rawTexels, effectiveMaxRadiusTexels), minRadiusTexels, searchRadiusTexels);
    }
    float penumbraWorld = penumbraTexels * texelSizeS;
    float invFilterN = 1.0 / float(filterSamples);
    sincos(rotAngle + 1.04719755, dir.y, dir.x);
    float visSum = 0.0;

    for (uint i = 0u; i < filterSamples; ++i) {
        float r = sqrt((float(i) + 0.5) * invFilterN);
        float2 disk = dir * r;
        dir = float2(fma(dir.x, kCosG, -dir.y * kSinG), fma(dir.x, kSinG, dir.y * kCosG));
        float3 offset = (right * disk.x + up * disk.y) * penumbraWorld;
        float3 tap = basePos + offset - toLight * (dot(normal, offset) * invNdotl);
#if VSM_LOCAL_SMRT_STATE_REUSE && !VSM_DIRECTIONAL_PROJECTION
        VSMLocalSMRTLookupState unusedState = {};
        ShadowLookup sample = vsmFilterLookupFace(tap, push, receiverLevel, face, allowClipmaps, filterCounts, false, unusedState);
#else
        ShadowLookup sample = vsmFilterLookupFace(tap, push, receiverLevel, face, allowClipmaps, filterCounts);
#endif
        if (!sample.valid || sample.storedDepth == 0.0) {
            visSum += 1.0;
        } else {
            ShadowProjection sp = vsmLookupProjection(sample);
            float invRes = 2.0 / float(sp.page.y * push.pageSize);
            float tapBiasZ = biasZ + (normalBiasTexels > 0.0 ?
                vsmDirectionalNormalBiasDepthZ(ndotl, normalBiasTexels, sp.metric.y, rowZLen) : 0.0);
            float compare = vsmDirectionalComparisonDepth(sample.projected, sample.virtualTexel,
                sp.metric.x, invRes, normalSlope, tapBiasZ);
            visSum += compare >= sample.storedDepth ? 1.0 : 0.0;
        }
    }
    return visSum * invFilterN;
}

// Lean UE6-inspired directional PCSS:
// - Zero cached 112 B ShadowProjection structs live across the search/filter loops.
// - Smooth LevelTexelScale + quadratic radius taper across clipmap boundaries.
// - Rotated Vogel disk blocker search with BlockerConeBias + wave all-lit / all-umbra early-outs.
// - Single-page SGPR scalarized fast path & packed 2x2 page-boundary fast path.
float vsmFilterDirectionalPCSS(float3 position, float3 normal, float3 toLight, float ndotl,
    uint receiverLevel, uint2 pixel, bool allowClipmaps, bool ownReceiverMapping,
    float3 centerProjected, uint2 receiverVirtualTexel, uint receiverPhysicalPage,
    StructuredBuffer<ShadowProjection> projections, ShadowPush push, inout uint3 filterCounts,
    bool useGroupCache, uint selectedLevel = 0xffffffffu, bool ownFirstLevelMapping = false)
{
    // Extract uniform directional light basis from projections[0] (SGPRs) and drop the struct.
    float rowZLen;
    float biasZ;
    float3 right;
    float3 up;
    {
        ShadowProjection proj0 = vsmGetCachedProjection(projections, 0u, useGroupCache);
        rowZLen = dot(proj0.rowZ.xyz, toLight);
        biasZ = proj0.metric.z;
        right = proj0.rowX.xyz * proj0.metric.x;
        up = proj0.rowY.xyz * proj0.metric.x;
    }

    // Extract minimal scalars from the already-resolved sampleLevel projection and drop it.
    uint sampleLevel = min(selectedLevel, push.clipmapCount);
    float extentS;
    float texelSizeS;
    uint samplePageBase;
    uint sampleAxis;
    {
        ShadowProjection sampleProj = vsmGetCachedProjection(projections, sampleLevel, useGroupCache);
        extentS = sampleProj.metric.x;
        texelSizeS = sampleProj.metric.y;
        samplePageBase = sampleProj.page.x;
        sampleAxis = sampleProj.page.y;
    }

    float sampleRes = float(sampleAxis * push.pageSize);
    float sampleHalfRes = 0.5 * sampleRes;
    float sampleInvRes = 2.0 / sampleRes;

    // Clamped receiver-plane slope: exact on terrain up to 75.5 deg, prevents grazing explosion.
    float2 normalXY = float2(dot(normal, right), dot(normal, up));
    float2 normalSlope = ndotl > 1e-4 ? (normalXY * (rowZLen / max(ndotl, 0.25))) : float2(0.0);
    float2 texelSlope = -(normalSlope * extentS) * sampleInvRes;

    float normalBiasTexels = vsmNormalBiasTexels(push);
    float2 centerTexelF = fma(centerProjected.xy, float2(sampleHalfRes), float2(sampleHalfRes));
    float totalBiasZ = biasZ;
    if (normalBiasTexels > 0.0) {
        centerTexelF += normalXY * normalBiasTexels;
        totalBiasZ += vsmDirectionalNormalBiasDepthZ(ndotl, normalBiasTexels, texelSizeS, rowZLen);
    }
    float centerCompareBase = centerProjected.z + totalBiasZ + dot(texelSlope, float2(0.5, 0.5));

    // PCSS parameters packed in ShadowPush for filterMode == 3:
    // pcfRadius=maxRadiusTexels, rayLength=radiusScale, rayLengthScale=blockerConeBias,
    // maxRayAngle=minRadiusTexels, rayCount=blockerSamples, samplesPerRay=filterSamples.
    float maxRadiusTexels = max(push.pcfRadius, 0.0);
    float radiusScale = max(push.rayLength, 0.0);
    float blockerConeBias = max(push.rayLengthScale, 0.0);
    float minRadiusTexels = max(push.maxRayAngle, 0.0);
    uint blockerSamples = clamp(push.rayCount, 4u, 16u);
    uint filterSamples = clamp(push.samplesPerRay, 4u, 16u);
    float tanSun = tan(push.angularRadius) * radiusScale;

    // UE6 smooth LevelTexelScale: blends max texel radius 1x->2x across each fine clipmap
    // so world-space max penumbra is continuous across every L -> L+1 clipmap boundary.
    float levelTexelScale = 1.0;
    if (sampleLevel < push.clipmapCount) {
        float radialFrac = saturate(max(abs(centerProjected.x), abs(centerProjected.y)) * 2.0 - 1.0);
        levelTexelScale = exp2(radialFrac);
    }
    float effectiveMaxRadiusTexels = maxRadiusTexels * levelTexelScale;
    float rawMaxSearchTexels = (50.0 * tanSun) / max(texelSizeS, 1e-6);
    float searchRadiusTexels = max(vsmTaperPCSSRadius(rawMaxSearchTexels, effectiveMaxRadiusTexels), minRadiusTexels);
    if (sampleLevel == push.clipmapCount) {
        // Coarse page is a single 1x1 page (pageSize texels); cap search radius cleanly inside it.
        searchRadiusTexels = min(searchRadiusTexels, max(maxRadiusTexels, minRadiusTexels));
    }

    float rotAngle = vsmInterleavedGradientNoise(pixel, push.samplePhase) * 6.28318530718;

    bool isCoarse = sampleLevel >= push.clipmapCount;
    bool canUseDirectPages = receiverPhysicalPage != 0xffffffffu &&
        (isCoarse || ownReceiverMapping || ownFirstLevelMapping || selectedLevel < push.clipmapCount);
    if (canUseDirectPages) {
        float2 lowTexelF = centerTexelF - searchRadiusTexels;
        float2 highTexelF = centerTexelF + searchRadiusTexels;
        bool inClipmapBounds = isCoarse ||
            (all(lowTexelF >= 0.5) && all(highTexelF < sampleRes - 0.5) &&
             centerProjected.z >= 0.0 && centerProjected.z <= 1.0);
        if (inClipmapBounds) {
            float maxCoordF = sampleRes - 1.0;
            uint2 minTexel = uint2(floor(clamp(lowTexelF, 0.0, maxCoordF)));
            uint2 maxTexel = uint2(floor(clamp(highTexelF, 0.0, maxCoordF)));
#if VSM_PROJECTION_PAGE_SHIFT >= 0
            uint2 minPage = minTexel >> VSM_PROJECTION_PAGE_SHIFT;
            uint2 maxPage = maxTexel >> VSM_PROJECTION_PAGE_SHIFT;
            uint2 ownPage = receiverVirtualTexel >> VSM_PROJECTION_PAGE_SHIFT;
#else
            uint2 minPage = minTexel / push.pageSize;
            uint2 maxPage = maxTexel / push.pageSize;
            uint2 ownPage = receiverVirtualTexel / push.pageSize;
#endif
            const float kCosG = -0.737368878;
            const float kSinG = 0.675490294;
            float invBlockerN = 1.0 / float(blockerSamples);
            float coneScaleZ = blockerConeBias * (searchRadiusTexels * texelSizeS) * rowZLen;

            // Path A: Entire search + filter disk resides inside one physical page (~90% of pixels).
            if (isCoarse || (all(minPage == maxPage) && all(minPage == ownPage))) {
                VSMAtlas atlas = resolveUniform(ResourceHandle<VSMAtlas>(push.atlas));
                uint firstPhys = WaveReadLaneFirst(receiverPhysicalPage);
                uint2 pageOrigin;
                uint atlasLayer;
                if (WaveActiveAllTrue(receiverPhysicalPage == firstPhys)) {
                    uint2 physical = vsmPhysicalPageCoord(firstPhys, push.physicalPagesX);
                    vsmAtlasPageBase(physical, push, pageOrigin, atlasLayer);
                } else {
                    uint2 physical = vsmPhysicalPageCoord(receiverPhysicalPage, push.physicalPagesX);
                    vsmAtlasPageBase(physical, push, pageOrigin, atlasLayer);
                }

                float2 dir;
                sincos(rotAngle, dir.y, dir.x);
                uint blockerCount = 0u;
                float blockerDepthSum = 0.0;
                bool nearHit = false;

                for (uint i = 0u; i < blockerSamples; ++i) {
                    float r = sqrt((float(i) + 0.5) * invBlockerN);
                    float2 disk = dir * r;
                    dir = float2(fma(dir.x, kCosG, -dir.y * kSinG), fma(dir.x, kSinG, dir.y * kCosG));
                    uint2 tapTexel = uint2(floor(clamp(fma(disk, float2(searchRadiusTexels), centerTexelF), 0.0, maxCoordF)));
                    float storedDepth = vsmAtlasLoadPage(atlas, pageOrigin, atlasLayer, vsmPageLocalTexel(tapTexel, push.pageSize));
                    float compareZ = fma(texelSlope.x, float(tapTexel.x) - centerTexelF.x,
                        fma(texelSlope.y, float(tapTexel.y) - centerTexelF.y, centerCompareBase));
                    if (storedDepth > 0.0 && storedDepth > compareZ) {
                        nearHit = true;
                        if (storedDepth > fma(coneScaleZ, r, compareZ)) {
                            blockerDepthSum += storedDepth - compareZ;
                            ++blockerCount;
                        }
                    }
                }
                filterCounts.x += blockerSamples;
                vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, blockerSamples);

                // Wave-uniform all-lit / all-umbra early-outs skip penumbra filtering on ~75-85% of waves.
                if (WaveActiveAllTrue(blockerCount == 0u && !nearHit)) {
                    return 1.0;
                }
                if (WaveActiveAllTrue(blockerCount == blockerSamples)) {
                    return 0.0;
                }

                float penumbraTexels = minRadiusTexels;
                if (blockerCount > 0u) {
                    float blockerDistWorld = (blockerDepthSum / float(blockerCount)) / max(rowZLen, 1e-12);
                    float rawPenumbraTexels = (blockerDistWorld * tanSun) / max(texelSizeS, 1e-6);
                    penumbraTexels = clamp(vsmTaperPCSSRadius(rawPenumbraTexels, effectiveMaxRadiusTexels),
                        minRadiusTexels, searchRadiusTexels);
                }

                float invFilterN = 1.0 / float(filterSamples);
                sincos(rotAngle + 1.04719755, dir.y, dir.x);
                float visSum = 0.0;
                for (uint i = 0u; i < filterSamples; ++i) {
                    float r = sqrt((float(i) + 0.5) * invFilterN);
                    float2 disk = dir * r;
                    dir = float2(fma(dir.x, kCosG, -dir.y * kSinG), fma(dir.x, kSinG, dir.y * kCosG));
                    uint2 tapTexel = uint2(floor(clamp(fma(disk, float2(penumbraTexels), centerTexelF), 0.0, maxCoordF)));
                    float storedDepth = vsmAtlasLoadPage(atlas, pageOrigin, atlasLayer, vsmPageLocalTexel(tapTexel, push.pageSize));
                    float compareZ = fma(texelSlope.x, float(tapTexel.x) - centerTexelF.x,
                        fma(texelSlope.y, float(tapTexel.y) - centerTexelF.y, centerCompareBase));
                    visSum += (storedDepth == 0.0 || compareZ >= storedDepth) ? 1.0 : 0.0;
                }
                filterCounts.x += filterSamples;
                vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, filterSamples);
                return visSum * invFilterN;
            }
            // Path B: Disk straddles a 2x1 or 2x2 page boundary (~8-10% of pixels).
            // Pack the 4 resolved pages into 4 uints (4 VGPRs) to keep occupancy high.
            else if (maxPage.x - minPage.x <= 1u && maxPage.y - minPage.y <= 1u) {
                StructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.pages));
                uint packedPages[4] = { 0u, 0u, 0u, 0u };
                bool allMapped = true;
                [unroll]
                for (uint gy = 0u; gy <= 1u; ++gy) {
                    uint py = gy == 0u ? minPage.y : maxPage.y;
                    if (gy == 1u && maxPage.y == minPage.y) {
                        packedPages[2] = packedPages[0];
                        packedPages[3] = packedPages[1];
                        break;
                    }
                    [unroll]
                    for (uint gx = 0u; gx <= 1u; ++gx) {
                        uint px = gx == 0u ? minPage.x : maxPage.x;
                        if (gx == 1u && maxPage.x == minPage.x) {
                            packedPages[gy * 2u + 1u] = packedPages[gy * 2u];
                            break;
                        }
                        uint phys = receiverPhysicalPage;
                        if (px != ownPage.x || py != ownPage.y) {
                            uint pageIdx = samplePageBase + py * sampleAxis + px;
                            vsmWorkAdd(push, kVSMWorkProjectionPageTableLoads, 1u);
                            uint4 entry = pages[pageIdx];
                            if (entry.x == 0xffffffffu || (entry.y & 2u) == 0u || (entry.w & 1u) == 0u) {
                                allMapped = false;
                            } else {
                                phys = entry.x;
                            }
                        }
                        packedPages[gy * 2u + gx] = allMapped ?
                            vsmPackAtlasPage(vsmPhysicalPageCoord(phys, push.physicalPagesX), push) : 0u;
                    }
                }
                if (allMapped) {
                    VSMAtlas atlas = resolveUniform(ResourceHandle<VSMAtlas>(push.atlas));
                    float2 dir;
                    sincos(rotAngle, dir.y, dir.x);
                    uint blockerCount = 0u;
                    float blockerDepthSum = 0.0;
                    bool nearHit = false;

                    for (uint i = 0u; i < blockerSamples; ++i) {
                        float r = sqrt((float(i) + 0.5) * invBlockerN);
                        float2 disk = dir * r;
                        dir = float2(fma(dir.x, kCosG, -dir.y * kSinG), fma(dir.x, kSinG, dir.y * kCosG));
                        uint2 tapTexel = uint2(floor(clamp(fma(disk, float2(searchRadiusTexels), centerTexelF), 0.0, maxCoordF)));
#if VSM_PROJECTION_PAGE_SHIFT >= 0
                        uint2 tp = tapTexel >> VSM_PROJECTION_PAGE_SHIFT;
#else
                        uint2 tp = tapTexel / push.pageSize;
#endif
                        uint gIdx = (tp.y != minPage.y ? 2u : 0u) + (tp.x != minPage.x ? 1u : 0u);
                        float storedDepth = vsmLoadPackedAtlasPage(atlas, packedPages[gIdx], vsmPageLocalTexel(tapTexel, push.pageSize), push);
                        float compareZ = fma(texelSlope.x, float(tapTexel.x) - centerTexelF.x,
                            fma(texelSlope.y, float(tapTexel.y) - centerTexelF.y, centerCompareBase));
                        if (storedDepth > 0.0 && storedDepth > compareZ) {
                            nearHit = true;
                            if (storedDepth > fma(coneScaleZ, r, compareZ)) {
                                blockerDepthSum += storedDepth - compareZ;
                                ++blockerCount;
                            }
                        }
                    }
                    filterCounts.x += blockerSamples;
                    vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, blockerSamples);

                    if (WaveActiveAllTrue(blockerCount == 0u && !nearHit)) {
                        return 1.0;
                    }
                    if (WaveActiveAllTrue(blockerCount == blockerSamples)) {
                        return 0.0;
                    }

                    float penumbraTexels = minRadiusTexels;
                    if (blockerCount > 0u) {
                        float blockerDistWorld = (blockerDepthSum / float(blockerCount)) / max(rowZLen, 1e-12);
                        float rawPenumbraTexels = (blockerDistWorld * tanSun) / max(texelSizeS, 1e-6);
                        penumbraTexels = clamp(vsmTaperPCSSRadius(rawPenumbraTexels, effectiveMaxRadiusTexels),
                            minRadiusTexels, searchRadiusTexels);
                    }

                    float invFilterN = 1.0 / float(filterSamples);
                    sincos(rotAngle + 1.04719755, dir.y, dir.x);
                    float visSum = 0.0;
                    for (uint i = 0u; i < filterSamples; ++i) {
                        float r = sqrt((float(i) + 0.5) * invFilterN);
                        float2 disk = dir * r;
                        dir = float2(fma(dir.x, kCosG, -dir.y * kSinG), fma(dir.x, kSinG, dir.y * kCosG));
                        uint2 tapTexel = uint2(floor(clamp(fma(disk, float2(penumbraTexels), centerTexelF), 0.0, maxCoordF)));
#if VSM_PROJECTION_PAGE_SHIFT >= 0
                        uint2 tp = tapTexel >> VSM_PROJECTION_PAGE_SHIFT;
#else
                        uint2 tp = tapTexel / push.pageSize;
#endif
                        uint gIdx = (tp.y != minPage.y ? 2u : 0u) + (tp.x != minPage.x ? 1u : 0u);
                        float storedDepth = vsmLoadPackedAtlasPage(atlas, packedPages[gIdx], vsmPageLocalTexel(tapTexel, push.pageSize), push);
                        float compareZ = fma(texelSlope.x, float(tapTexel.x) - centerTexelF.x,
                            fma(texelSlope.y, float(tapTexel.y) - centerTexelF.y, centerCompareBase));
                        visSum += (storedDepth == 0.0 || compareZ >= storedDepth) ? 1.0 : 0.0;
                    }
                    filterCounts.x += filterSamples;
                    vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, filterSamples);
                    return visSum * invFilterN;
                }
            }
        }
    }

    // Path C: Out-of-line fallback for unmapped neighbor pages or clipmap boundaries.
    return vsmFilterDirectionalPCSSSlow(position, normal, toLight, right, up, ndotl, rowZLen, biasZ, normalBiasTexels,
        normalSlope, texelSizeS, tanSun, searchRadiusTexels, effectiveMaxRadiusTexels, minRadiusTexels,
        blockerConeBias, blockerSamples, filterSamples, rotAngle, receiverLevel, allowClipmaps, push, filterCounts);
}
#endif

// Single SMRT surface-continuity history step in receiver-relative world-depth space.
// Returns true when the ray is blocked and should terminate.
[ForceInline]
bool vsmStepSMRTHistory(float sampleDepth, float reference, float time, float maxSlope,
    inout bool hasHistory, inout float historyDepth, inout float historyTime,
    inout float historySlope, inout float previousReference)
{
    float diff = sampleDepth - reference;
    bool blocked;
    if (!hasHistory) {
        blocked = diff > 0.0;
        if (blocked) { return true; }
        historyDepth = sampleDepth;
        historyTime = time;
        hasHistory = true;
    } else {
        float tolerance = abs(reference - previousReference) * 1.05;
        if (diff <= tolerance) {
            blocked = diff > 0.0;
            if (sampleDepth != historyDepth) {
                float timeDelta = time - historyTime;
                historySlope = clamp((sampleDepth - historyDepth) / timeDelta, -maxSlope, maxSlope);
                historyDepth = sampleDepth;
                historyTime = time;
            }
        } else {
            float timeDelta = time - historyTime;
            float predictedSeparation = fma(historySlope, timeDelta, historyDepth) - reference;
            blocked = predictedSeparation > 0.0 && predictedSeparation <= tolerance;
        }
    }
    previousReference = reference;
    return blocked;
}

float vsmFilterVisibilityDirectional(float3 position, float3 normal, float3 toLight, float ndotl,
    uint receiverLevel, uint2 pixel, bool allowClipmaps, bool seedReceiverPage,
    float3 centerProjected, uint2 receiverVirtualTexel, uint receiverPhysicalPage,
    StructuredBuffer<ShadowProjection> projections, ShadowPush push, inout uint3 filterCounts, bool useGroupCache = false,
    uint selectedLevel = 0xffffffffu, bool ownFirstLevelMapping = false)
{
#if VSM_PROJECTION_FILTER_MODE == 1 || VSM_ONE_PASS_DIR_FILTER_MODE == 1
    ShadowProjection receiverProj = vsmGetCachedProjection(projections, receiverLevel, useGroupCache);
    return vsmFilterDirectionalPCF(position, normal, toLight, ndotl, receiverLevel,
        allowClipmaps, seedReceiverPage, centerProjected, receiverVirtualTexel, receiverPhysicalPage,
        projections, receiverProj, push, filterCounts, useGroupCache, selectedLevel, ownFirstLevelMapping);
#elif VSM_PROJECTION_FILTER_MODE == 3 || VSM_ONE_PASS_DIR_FILTER_MODE == 3
    return vsmFilterDirectionalPCSS(position, normal, toLight, ndotl, receiverLevel, pixel,
        allowClipmaps, seedReceiverPage, centerProjected, receiverVirtualTexel, receiverPhysicalPage,
        projections, push, filterCounts, useGroupCache, selectedLevel, ownFirstLevelMapping);
#else
#if (VSM_PROJECTION_FILTER_MODE == 3 || VSM_PROJECTION_FILTER_MODE < 0) && (VSM_ONE_PASS_DIR_FILTER_MODE == 3 || VSM_ONE_PASS_DIR_FILTER_MODE == -1)
    if (push.filterMode == 3u) {
        return vsmFilterDirectionalPCSS(position, normal, toLight, ndotl, receiverLevel, pixel,
            allowClipmaps, seedReceiverPage, centerProjected, receiverVirtualTexel, receiverPhysicalPage,
            projections, push, filterCounts, useGroupCache, selectedLevel, ownFirstLevelMapping);
    }
#endif
    ShadowProjection receiverProj = vsmGetCachedProjection(projections, receiverLevel, useGroupCache);
#if (VSM_PROJECTION_FILTER_MODE != 2 && VSM_PROJECTION_FILTER_MODE != 3) && (VSM_ONE_PASS_DIR_FILTER_MODE != 2 && VSM_ONE_PASS_DIR_FILTER_MODE != 3)
    if (push.filterMode == 1u) {
        return vsmFilterDirectionalPCF(position, normal, toLight, ndotl, receiverLevel,
            allowClipmaps, seedReceiverPage, centerProjected, receiverVirtualTexel, receiverPhysicalPage,
            projections, receiverProj, push, filterCounts, useGroupCache, selectedLevel, ownFirstLevelMapping);
    }
#endif
    float visibility = 0.0;
    float stepRandom = vsmSampleRandom(pixel, 2u, push.samplePhase);
    float invSamplesPerRay = 1.0 / float(push.samplesPerRay);
    float invRayCount = 1.0 / float(push.rayCount);
#if VSM_ADAPTIVE_RAY_COUNT
    uint tracedRays = push.rayCount;
#endif
    // Compute uniform light-basis quantities from projections[0] (SGPRs) and keep
    // per-level projection rows out of the 17-step inner loop to minimize VGPRs.
    ShadowProjection proj0 = vsmGetCachedProjection(projections, 0u, useGroupCache);
    float3 projRowZ = proj0.rowZ.xyz;
    float3 right = normalize(cross(abs(toLight.y) < 0.95 ? float3(0, 1, 0) : float3(1, 0, 0), toLight));
    float3 up = cross(toLight, right);
    float tanAngularRadius = tan(push.angularRadius);
    float rowZLen = dot(projRowZ, toLight);
    float biasZ = proj0.metric.z;
    float normalBiasTexels = vsmNormalBiasTexels(push);
    if (normalBiasTexels > 0.0) {
        float2 smrtNormalXY = float2(dot(normal, right), dot(normal, up));
        position += (right * smrtNormalXY.x + up * smrtNormalXY.y) * (normalBiasTexels * receiverProj.metric.y);
        biasZ += vsmDirectionalNormalBiasDepthZ(ndotl, normalBiasTexels, receiverProj.metric.y, rowZLen);
    }
    float receiverRes = float(push.virtualPagesPerAxis * push.pageSize);
    float halfRes = 0.5 * receiverRes;
    float receiverInvResolution = 2.0 / receiverRes;
    float receiverMarginMax = 1.0 - (1.0 / receiverRes);
    float coarseInvResolution = 2.0 / float(push.pageSize);
    float invDenom = abs(ndotl) > 1e-5 ? rowZLen / ndotl : 0.0;
    float2 normalSlope = float2(dot(normal, proj0.rowX.xyz * proj0.metric.x),
        dot(normal, proj0.rowY.xyz * proj0.metric.x)) * invDenom;
    StructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.pages));
    VSMAtlas atlas = resolveUniform(ResourceHandle<VSMAtlas>(push.atlas));
    VSMDirectionalRayBase rayBase = vsmCreateDirectionalRayBase(position, receiverProj, allowClipmaps, push, receiverLevel);
    VSMDirectionalRayCache rayCache;
    if (seedReceiverPage) {
        rayCache.lastPage = vsmVirtualPage(receiverVirtualTexel, receiverProj, push.pageSize);
        rayCache.lastPhysicalPacked = vsmPackAtlasPage(vsmPhysicalPageCoord(receiverPhysicalPage, push.physicalPagesX), push);
    } else {
        rayCache.lastPage = 0xffffffffu;
        rayCache.lastPhysicalPacked = 0u;
    }
    float invDepthScale = rayBase.invDepthScale;
    float negOriginDepthRef = -rayBase.comparisonOrigin.z * invDepthScale;
    float2 receiverScaledSlope = normalSlope * receiverProj.metric.x;
    float2 texelSlopeRef = (-receiverScaledSlope * receiverInvResolution) * invDepthScale;
    float2 baseOffset = float2(0.5 * receiverInvResolution - 1.0) - rayBase.comparisonOrigin.xy;
    float baseSlopeRef = (-dot(receiverScaledSlope, baseOffset) + biasZ) * invDepthScale;
    bool pow2Vpa = (push.virtualPagesPerAxis & (push.virtualPagesPerAxis - 1u)) == 0u && push.virtualPagesPerAxis != 0u;
    uint vpaShift = pow2Vpa ? uint(firstbitlow(push.virtualPagesPerAxis)) : 0u;
#if VSM_PROJECTION_PAGE_SHIFT < 0
    bool pow2Page = (push.pageSize & (push.pageSize - 1u)) == 0u && push.pageSize != 0u;
    bool pow2Layout = pow2Vpa && pow2Page;
    uint pageSizeShift = pow2Page ? uint(firstbitlow(push.pageSize)) : 0u;
    uint pageSizeMask = pow2Page ? (push.pageSize - 1u) : 0u;
#endif
    float2 diskScramble = float2(vsmSampleRandom(pixel, 0u, push.samplePhase),
        vsmSampleRandom(pixel, 1u, push.samplePhase));
    for (uint ray = 0u; ray < push.rayCount; ++ray) {
        vsmWorkAdd(push, kVSMWorkProjectionRays, 1u);
        // Load receiver-level projection rows once per ray (not held across steps).
        ShadowProjection levelProj = vsmGetCachedProjection(projections, receiverLevel, useGroupCache);
        float2 disk = vsmDiskSample(ray, invRayCount, diskScramble);
        float3 rayOffset = right * disk.x + up * disk.y;
        float3 direction = normalize(toLight + rayOffset * tanAngularRadius) * push.rayLength;
        float2 ditherOffset = float2(vsmSampleRandom(pixel, 3u + 2u * ray, push.samplePhase),
            vsmSampleRandom(pixel, 4u + 2u * ray, push.samplePhase)) - 0.5;
        float3 dither = (right * ditherOffset.x + up * ditherOffset.y) * levelProj.metric.y;
        VSMDirectionalRay dirRay;
        dirRay.lookupOrigin = rayBase.comparisonOrigin +
            float3(dot(levelProj.rowX.xyz, dither), dot(levelProj.rowY.xyz, dither), dot(projRowZ, dither));
        dirRay.step = float3(dot(levelProj.rowX.xyz, direction), dot(levelProj.rowY.xyz, direction), dot(projRowZ, direction));
        float raySlopeRef = (dirRay.step.z + dot(normalSlope * levelProj.metric.x, dirRay.step.xy)) * invDepthScale;
        float maxSlope = 0.05;
        float historyDepth = 0.0, historyTime = 0.0, historySlope = 0.0, previousReference = 0.0;
        bool hasHistory = false;
        bool blocked = false;
        float stepU = 1.0 - (1.0 - stepRandom) * invSamplesPerRay;
        // Trace back toward the receiver, including t=0. Depth discontinuities
        // can expose only the front layer: continue the preceding surface with
        // bounded slope through that gap instead of inventing an intersection.
        for (uint step = 0u; step <= push.samplesPerRay; ++step) {
            float time = step == push.samplesPerRay ? 0.0 : stepU * stepU;
            stepU -= invSamplesPerRay;
            ++filterCounts.x;
            float pZ = fma(time, dirRay.step.z, dirRay.lookupOrigin.z);
            if (pZ < 0.0 || pZ > 1.0) {
                rayCache.lastPage = 0xffffffffu;
                continue;
            }
            float2 pXY = fma(float2(time), dirRay.step.xy, dirRay.lookupOrigin.xy);

            float reference = 0.0;
            float sampleDepth = 0.0;
            bool sampleValid = false;

            if (allowClipmaps && all(abs(pXY) < receiverMarginMax)) {
                uint2 texel = uint2(fma(pXY, float2(halfRes), float2(halfRes)));
#if VSM_PROJECTION_PAGE_SHIFT >= 0
                uint2 pageCoord = texel >> VSM_PROJECTION_PAGE_SHIFT;
                uint2 localTexel = vsmPageLocalTexel(texel, push.pageSize);
                uint pageOffset = pow2Vpa ? ((pageCoord.y << vpaShift) | pageCoord.x) :
                    (pageCoord.y * push.virtualPagesPerAxis + pageCoord.x);
#else
                uint2 pageCoord = pow2Layout ? (texel >> pageSizeShift) : (texel / push.pageSize);
                uint2 localTexel = pow2Layout ? (texel & pageSizeMask) : (texel % push.pageSize);
                uint pageOffset = pow2Layout ? ((pageCoord.y << vpaShift) | pageCoord.x) :
                    (pageCoord.y * push.virtualPagesPerAxis + pageCoord.x);
#endif
                uint page = levelProj.page.x + pageOffset;
                vsmWorkAdd(push, kVSMWorkProjectionMappingLoads, 1u);
                uint2 physical = uint2(0u);
                bool isFastFine = false;
                bool isFastAncestor = false;
                uint ancestorLevel = 0u;
                uint2 ancestorTexel = uint2(0u);
                float2 ancestorTranslation = float2(0.0);
                float ancestorExtent = 0.0;

                if (page == rayCache.lastPage) {
                    isFastFine = true;
                } else {
                    uint4 mapping = pages[rayBase.receiverMappingOffset + pageOffset];
                    if (mapping.w == 1u) {
                        physical = vsmMappingPhysicalCoord(mapping.y);
                        rayCache.lastPhysicalPacked = vsmPackAtlasPage(physical, push);
                        rayCache.lastPage = page;
                        isFastFine = true;
                    } else {
                        rayCache.lastPage = 0xffffffffu;
                        ancestorLevel = vsmMappingLevel(mapping.y);
                        float3 p = float3(pXY, pZ);
                        if (mapping.w != 0u && ancestorLevel < push.clipmapCount) {
                            physical = vsmMappingPhysicalCoord(mapping.y);
                            float3 ancestorP = p;
                            ancestorTexel = texel;
                            ShadowProjection srcProj = vsmGetCachedProjection(projections, receiverLevel, useGroupCache);
                            vsmMapDirectionalAncestor(mapping, float2(srcProj.rowX.w, srcProj.rowY.w), ancestorP, ancestorTexel, projections, push, rayBase.receiverLevel, ancestorTranslation, ancestorExtent, useGroupCache);
                            isFastAncestor = true;
                        } else {
                            ShadowLookup sample = vsmDirectionalRayLookupSlow(p, texel, page, mapping, true, time, dirRay, rayBase, projections, pages, atlas, push, filterCounts, rayCache, useGroupCache);
                            if (sample.valid) {
                                sampleValid = true;
                                sampleDepth = fma(sample.storedDepth, invDepthScale, negOriginDepthRef);
                                float compare;
                                vsmDirectionalSampleCompareAndReference(sample, time, time * dirRay.step, dirRay,
                                    rayBase, projections, push, receiverInvResolution, coarseInvResolution,
                                    normalSlope, biasZ, useGroupCache, compare, reference);
                            }
                        }
                    }
                }

                if (isFastFine) {
                    float storedDepth = vsmLoadPackedAtlasPage(atlas, rayCache.lastPhysicalPacked, localTexel, push);
                    vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, 1u);
                    sampleDepth = fma(storedDepth, invDepthScale, negOriginDepthRef);
                    reference = fma(time, raySlopeRef, fma(texelSlopeRef.x, float(texel.x), fma(texelSlopeRef.y, float(texel.y), baseSlopeRef)));
                    sampleValid = true;
                } else if (isFastAncestor) {
                    uint packedAncestor = vsmPackAtlasPage(physical, push);
                    float storedDepth = vsmLoadPackedAtlasPage(atlas, packedAncestor, vsmPageLocalTexel(ancestorTexel, push.pageSize), push);
                    vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, 1u);
                    sampleDepth = fma(storedDepth, invDepthScale, negOriginDepthRef);

                    ShadowProjection srcProj = vsmGetCachedProjection(projections, receiverLevel, useGroupCache);
                    float scale = asfloat((127u - (ancestorLevel - rayBase.receiverLevel)) << 23u);
                    float2 translation = ancestorTranslation - float2(srcProj.rowX.w, srcProj.rowY.w) * scale;
                    float2 ancestorOrigin = fma(rayBase.comparisonOrigin.xy, float2(scale), translation);
                    float2 ancestorSampleNDC = fma(float2(ancestorTexel), float2(receiverInvResolution), float2(0.5 * receiverInvResolution - 1.0));
                    float2 ancestorOffset = (ancestorSampleNDC - ancestorOrigin) * ancestorExtent;
                    float ancestorCorrection = -dot(normalSlope, ancestorOffset);
                    reference = fma(time, raySlopeRef, (ancestorCorrection + biasZ) * invDepthScale);
                    sampleValid = true;
                }
            } else {
                float3 p = float3(pXY, pZ);
                ShadowLookup sample = vsmDirectionalRayLookupSlow(p, uint2(0u), 0u, uint4(0u), false, time, dirRay, rayBase, projections, pages, atlas, push, filterCounts, rayCache, useGroupCache);
                if (sample.valid) {
                    sampleValid = true;
                    sampleDepth = fma(sample.storedDepth, invDepthScale, negOriginDepthRef);
                    float compare;
                    vsmDirectionalSampleCompareAndReference(sample, time, time * dirRay.step, dirRay,
                        rayBase, projections, push, receiverInvResolution, coarseInvResolution,
                        normalSlope, biasZ, useGroupCache, compare, reference);
                }
            }

            if (!sampleValid) { continue; }
            blocked = vsmStepSMRTHistory(sampleDepth, reference, time, maxSlope,
                hasHistory, historyDepth, historyTime, historySlope, previousReference);
            if (blocked) { break; }
        }
        visibility += blocked ? 0.0 : 1.0;
#if VSM_ADAPTIVE_RAY_COUNT
        if (ray + 1u < push.rayCount) {
            // Vote only among this light's active receivers. This heuristic
            // assumes full light after one miss, or umbra after two hits in
            // every participating lane; it is not the fixed-ray estimator.
            bool keepTracing = ray == 0u ? blocked : (visibility > 0.0);
            if (!WaveActiveAnyTrue(keepTracing)) {
                tracedRays = ray + 1u;
                vsmWorkAdd(push, ray == 0u ? kVSMWorkProjectionAdaptiveLitReceivers :
                    kVSMWorkProjectionAdaptiveUmbraReceivers, 1u);
                vsmWorkAdd(push, kVSMWorkProjectionAdaptiveSavedRays, push.rayCount - tracedRays);
                break;
            }
        }
#endif
    }
#if VSM_ADAPTIVE_RAY_COUNT
    return visibility / float(tracedRays);
#else
    return visibility / float(push.rayCount);
#endif
#endif
}
#endif

#if VSM_DIRECTIONAL_PROJECTION
float vsmFilterVisibility(float3 position, float3 normal, uint receiverLevel, uint2 pixel,
    StructuredBuffer<ShadowProjection> projections, ShadowPush push, inout uint3 filterCounts, bool useGroupCache = false)
{
    StructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.statistics));
    float3 toLight = normalize(projections[0].rowZ.xyz);
    return vsmFilterVisibilityDirectional(position, normal, toLight, dot(normal, toLight), receiverLevel, pixel,
        statistics[5] == 0u, false, float3(0.0), uint2(0u), 0xffffffffu, projections, push, filterCounts, useGroupCache);
}
#else
#ifndef VSM_ONE_PASS_LOCAL_FILTER_MODE
#define VSM_ONE_PASS_LOCAL_FILTER_MODE -1
#endif

#if VSM_PROJECTION_FILTER_MODE != 2 && !(VSM_ONE_PASS_PROJECTION && VSM_ONE_PASS_LOCAL_FILTER_MODE == 2)
// Fast 3x3 PCF filter for spot lights (push.lightType == 1u). All spot mip levels
// share identical perspective rows and uniform face descriptors, eliminating
// resolveNonUniform waterfalls, repeated projection loads, and redundant page lookups.
float vsmFilterLocalSpotPCF(float3 position, float3 normal, uint receiverLevel,
    bool allowClipmaps, bool ownReceiverMapping, uint2 receiverVirtualTexel, uint receiverPhysicalPage,
    StructuredBuffer<ShadowProjection> projections, ShadowPush push, inout uint3 filterCounts, bool useGroupCache)
{
    ShadowProjection proj0 = vsmGetCachedProjection(projections, 0u, useGroupCache);
    uint axis0 = proj0.page.y;
    uint axisR = max(1u, axis0 >> receiverLevel);
#if VSM_PROJECTION_PAGE_SHIFT >= 0
    uint receiverRes = axisR << VSM_PROJECTION_PAGE_SHIFT;
#else
    uint receiverRes = axisR * push.pageSize;
#endif
    float3 origin = proj0.originNear.xyz;
    float nearPlane = proj0.originNear.w;
    float bias = proj0.metric.z;
    float tangent = proj0.metric.x;
    float tan2 = tangent * tangent;
    float3 projRight = normalize(proj0.rowX.xyz);
    float3 projUp = normalize(proj0.rowY.xyz);
    float3 projForward = normalize(proj0.rowW.xyz);
    float depthScale = dot(proj0.rowZ.xyz, projForward);
    float depthOffset = dot(proj0.rowZ, float4(origin, 1.0));
    float nF = dot(normal, projForward);
    float nR = dot(normal, projRight) * tangent;
    float nU = dot(normal, projUp) * tangent;
    float planeD0 = dot(normal, position - origin);

    float axial0 = dot(proj0.rowW, float4(position, 1.0));
    float localPcfRadius = push.filterMode == 3u ? min(push.pcfRadius, 2.0) : push.pcfRadius;
    float scale = localPcfRadius * (2.0 * max(axial0, nearPlane) * tangent / float(receiverRes));
    float3 toLight = normalize(origin - position);
    float denomL = dot(normal, toLight);
    float3 stepX = projRight * scale;
    float3 stepY = projUp * scale;
    if (abs(denomL) > 1e-5) {
        float invDenomL = 1.0 / denomL;
        stepX -= toLight * (dot(normal, stepX) * invDenomL);
        stepY -= toLight * (dot(normal, stepY) * invDenomL);
    }
    float dPlaneDX = dot(normal, stepX);
    float dPlaneDY = dot(normal, stepY);

    float4 clipC = vsmProjectClip(position, proj0);
    float4 dClipX = float4(dot(proj0.rowX.xyz, stepX), dot(proj0.rowY.xyz, stepX),
                           dot(proj0.rowZ.xyz, stepX), dot(proj0.rowW.xyz, stepX));
    float4 dClipY = float4(dot(proj0.rowX.xyz, stepY), dot(proj0.rowY.xyz, stepY),
                           dot(proj0.rowZ.xyz, stepY), dot(proj0.rowW.xyz, stepY));

    VSMAtlas atlas = resolveUniform(ResourceHandle<VSMAtlas>(push.atlas));

    // Fast path: when center is own-mapped on receiverLevel and all 9 taps stay
    // inside the spot frustum and the exact same virtual/physical page, read all
    // 9 texels directly from the resolved atlas page with zero page-table loads.
    if (ownReceiverMapping) {
        float4 c00 = clipC - dClipX - dClipY;
        float4 c10 = clipC + dClipX - dClipY;
        float4 c01 = clipC - dClipX + dClipY;
        float4 c11 = clipC + dClipX + dClipY;
        if (min(min(c00.w, c10.w), min(c01.w, c11.w)) > 0.0) {
            float3 p00 = c00.xyz / c00.w;
            float3 p10 = c10.xyz / c10.w;
            float3 p01 = c01.xyz / c01.w;
            float3 p11 = c11.xyz / c11.w;
            float3 lo = min(min(p00, p10), min(p01, p11));
            float3 hi = max(max(p00, p10), max(p01, p11));
            if (all(lo.xy >= -1.0) && all(hi.xy <= 1.0) && lo.z >= 0.0 && hi.z <= 1.0) {
                uint2 minTexel = virtualShadowMapLocalTexel(lo.xy, receiverRes);
                uint2 maxTexel = virtualShadowMapLocalTexel(hi.xy, receiverRes);
#if VSM_PROJECTION_PAGE_SHIFT >= 0
                uint2 minPage = minTexel >> VSM_PROJECTION_PAGE_SHIFT;
                uint2 maxPage = maxTexel >> VSM_PROJECTION_PAGE_SHIFT;
                uint2 centerPage = receiverVirtualTexel >> VSM_PROJECTION_PAGE_SHIFT;
#else
                uint2 minPage = minTexel / push.pageSize;
                uint2 maxPage = maxTexel / push.pageSize;
                uint2 centerPage = receiverVirtualTexel / push.pageSize;
#endif
                if (all(minPage == maxPage) && all(minPage == centerPage)) {
                    uint2 physical = vsmPhysicalPageCoord(receiverPhysicalPage, push.physicalPagesX);
                    uint2 pageOrigin;
                    uint atlasLayer;
                    vsmAtlasPageBase(physical, push, pageOrigin, atlasLayer);
                    float invRes = 2.0 / float(receiverRes);
                    float sum = 0.0;
                    [unroll]
                    for (int y = -1; y <= 1; ++y) {
                        float4 clipRow = clipC + dClipY * float(y);
                        float planeRow = planeD0 + dPlaneDY * float(y);
                        [unroll]
                        for (int x = -1; x <= 1; ++x) {
                            float4 c = clipRow + dClipX * float(x);
                            uint2 texel = virtualShadowMapLocalTexel(c.xy / c.w, receiverRes);
                            float storedDepth = vsmAtlasLoadPage(atlas, pageOrigin, atlasLayer, vsmPageLocalTexel(texel, push.pageSize));
                            if (storedDepth == 0.0) {
                                sum += 1.0;
                            } else {
                                float2 sampleNDC = fma(float2(texel) + 0.5, float2(invRes), float2(-1.0));
                                float denom = fma(nR, sampleNDC.x, fma(nU, sampleNDC.y, nF));
                                float rayLen = sqrt(fma(tan2, dot(sampleNDC, sampleNDC), 1.0));
                                float planeD = planeRow + dPlaneDX * float(x);
                                float t = abs(denom) > 1e-5 * rayLen ? (planeD / denom) : 0.0;
                                float compare;
                                if (t > 0.0 && isfinite(t)) {
                                    compare = t <= nearPlane ? 1.0 :
                                        (depthScale + depthOffset / max(t - bias / rayLen, nearPlane));
                                } else {
                                    float3 tapDelta = (position + stepX * float(x) + stepY * float(y)) - origin;
                                    float axial = c.w;
                                    compare = axial <= nearPlane ? 1.0 :
                                        (depthScale + depthOffset / max(axial * (1.0 - bias / length(tapDelta)), nearPlane));
                                }
                                sum += compare >= storedDepth ? 1.0 : 0.0;
                            }
                        }
                    }
                    filterCounts.x += 9u;
                    vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, 9u);
                    return sum / 9.0;
                }
            }
        }
    }

    // Boundary / ancestor / coarse fallback: still uses uniform spot descriptors,
    // hoisted projection math, and a 1-entry last-page cache across the 9 taps.
    StructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.pages));
    uint pagesPerLevel = push.virtualPagesPerAxis * push.virtualPagesPerAxis;
    uint tableSize = push.clipmapCount * pagesPerLevel + 1u;
    uint coarsePage = tableSize - 1u;
    uint lastSourcePage = 0xffffffffu;
    uint lastPhysicalPage = 0xffffffffu;
    uint lastTargetLevel = push.clipmapCount;
    float sum = 0.0;
    for (int y = -1; y <= 1; ++y) {
        float4 clipRow = clipC + dClipY * float(y);
        float planeRow = planeD0 + dPlaneDY * float(y);
        for (int x = -1; x <= 1; ++x) {
            ++filterCounts.x;
            float4 c = clipRow + dClipX * float(x);
            if (c.w <= 0.0) { sum += 1.0; continue; }
            float3 p = c.xyz / c.w;
            if (any(p.xy < -1.0) || any(p.xy > 1.0) || p.z < 0.0 || p.z > 1.0) { sum += 1.0; continue; }

            uint physicalPage = 0xffffffffu;
            uint targetLevel = push.clipmapCount;
            uint2 texel = uint2(0u);
            if (allowClipmaps) {
                uint2 fineTexel = virtualShadowMapLocalTexel(p.xy, receiverRes);
#if VSM_PROJECTION_PAGE_SHIFT >= 0
                uint2 pageCoord = fineTexel >> VSM_PROJECTION_PAGE_SHIFT;
#else
                uint2 pageCoord = fineTexel / push.pageSize;
#endif
                uint sourcePage = receiverLevel * pagesPerLevel + pageCoord.y * axisR + pageCoord.x;
                if (sourcePage == lastSourcePage) {
                    physicalPage = lastPhysicalPage;
                    targetLevel = lastTargetLevel;
                    if (targetLevel == receiverLevel) {
                        texel = fineTexel;
                    } else if (targetLevel < push.clipmapCount) {
                        uint targetAxis = max(1u, axis0 >> targetLevel);
#if VSM_PROJECTION_PAGE_SHIFT >= 0
                        texel = virtualShadowMapLocalTexel(p.xy, targetAxis << VSM_PROJECTION_PAGE_SHIFT);
#else
                        texel = virtualShadowMapLocalTexel(p.xy, targetAxis * push.pageSize);
#endif
                    }
                } else {
                    uint4 mapping = pages[tableSize + sourcePage];
                    vsmWorkAdd(push, kVSMWorkProjectionMappingLoads, 1u);
                    if (mapping.w == 1u) {
                        physicalPage = mapping.x;
                        targetLevel = receiverLevel;
                        texel = fineTexel;
                        lastSourcePage = sourcePage;
                        lastPhysicalPage = physicalPage;
                        lastTargetLevel = targetLevel;
                    } else if (mapping.w != 0u) {
                        uint mappedLevel = vsmMappingLevel(mapping.y);
                        if (mappedLevel < push.clipmapCount) {
                            physicalPage = mapping.x;
                            targetLevel = mappedLevel;
                            uint targetAxis = max(1u, axis0 >> targetLevel);
#if VSM_PROJECTION_PAGE_SHIFT >= 0
                            texel = virtualShadowMapLocalTexel(p.xy, targetAxis << VSM_PROJECTION_PAGE_SHIFT);
#else
                            texel = virtualShadowMapLocalTexel(p.xy, targetAxis * push.pageSize);
#endif
                            vsmWorkAdd(push, kVSMWorkProjectionMappedAncestors, 1u);
                        }
                        lastSourcePage = sourcePage;
                        lastPhysicalPage = physicalPage;
                        lastTargetLevel = targetLevel;
                    } else {
                        vsmWorkAdd(push, kVSMWorkProjectionMappingSlowPaths, 1u);
                        for (uint level = receiverLevel; level < push.clipmapCount; ++level) {
                            uint axis = max(1u, axis0 >> level);
#if VSM_PROJECTION_PAGE_SHIFT >= 0
                            uint2 lvlTexel = virtualShadowMapLocalTexel(p.xy, axis << VSM_PROJECTION_PAGE_SHIFT);
                            uint2 lvlPage = lvlTexel >> VSM_PROJECTION_PAGE_SHIFT;
#else
                            uint2 lvlTexel = virtualShadowMapLocalTexel(p.xy, axis * push.pageSize);
                            uint2 lvlPage = lvlTexel / push.pageSize;
#endif
                            uint page = level * pagesPerLevel + lvlPage.y * axis + lvlPage.x;
                            vsmWorkAdd(push, kVSMWorkProjectionPageTableLoads, 1u);
                            uint4 entry = pages[page];
                            if (entry.x == 0xffffffffu || (entry.y & 2u) == 0u || (entry.w & 1u) == 0u) { continue; }
                            physicalPage = entry.x;
                            targetLevel = level;
                            texel = lvlTexel;
                            break;
                        }
                    }
                }
            }
            if (physicalPage == 0xffffffffu) {
                vsmWorkAdd(push, kVSMWorkProjectionPageTableLoads, 1u);
                uint4 entry = pages[coarsePage];
                if ((entry.y & 2u) == 0u || (entry.w & 1u) == 0u) {
                    ++filterCounts.z;
                    sum += 1.0;
                    continue;
                }
                physicalPage = entry.x;
                targetLevel = push.clipmapCount;
                texel = virtualShadowMapLocalTexel(p.xy, push.pageSize);
                ++filterCounts.y;
            }

            uint2 physical = vsmPhysicalPageCoord(physicalPage, push.physicalPagesX);
            uint2 atlasTexel = vsmAtlasTexelFromVirtual(physical, texel, push.pageSize);
            float storedDepth = vsmAtlasLoad(atlas, atlasTexel, push);
            vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, 1u);
            if (storedDepth == 0.0) {
                sum += 1.0;
            } else {
                uint targetAxis = targetLevel == push.clipmapCount ? 1u : max(1u, axis0 >> targetLevel);
#if VSM_PROJECTION_PAGE_SHIFT >= 0
                float invRes = 2.0 / float(targetAxis << VSM_PROJECTION_PAGE_SHIFT);
#else
                float invRes = 2.0 / float(targetAxis * push.pageSize);
#endif
                float2 sampleNDC = fma(float2(texel) + 0.5, float2(invRes), float2(-1.0));
                float denom = fma(nR, sampleNDC.x, fma(nU, sampleNDC.y, nF));
                float invRayLen = rsqrt(fma(tan2, dot(sampleNDC, sampleNDC), 1.0));
                float planeD = planeRow + dPlaneDX * float(x);
                float t = abs(denom) * invRayLen > 1e-5 ? (planeD / denom) : 0.0;
                float compare;
                if (t > 0.0 && isfinite(t)) {
                    compare = t <= nearPlane ? 1.0 :
                        (depthScale + depthOffset / max(t - bias * invRayLen, nearPlane));
                } else {
                    float3 tapDelta = (position + stepX * float(x) + stepY * float(y)) - origin;
                    float axial = c.w;
                    compare = axial <= nearPlane ? 1.0 :
                        (depthScale + depthOffset / max(axial * (1.0 - bias * rsqrt(dot(tapDelta, tapDelta))), nearPlane));
                }
                sum += compare >= storedDepth ? 1.0 : 0.0;
            }
        }
    }
    return sum / 9.0;
}
#endif

float vsmFilterVisibility(float3 position, float3 normal, uint receiverLevel, uint2 pixel,
    StructuredBuffer<ShadowProjection> projections, ShadowPush push, inout uint3 filterCounts, bool useGroupCache = false)
{
    ShadowProjection receiverProj = vsmGetCachedProjection(projections, receiverLevel, useGroupCache);
#if VSM_PROJECTION_FILTER_MODE != 2 && !(VSM_ONE_PASS_PROJECTION && VSM_ONE_PASS_LOCAL_FILTER_MODE == 2)
    if (VSM_PROJECTION_FILTER_MODE == 1 || VSM_PROJECTION_FILTER_MODE == 3 ||
        (VSM_ONE_PASS_PROJECTION && VSM_ONE_PASS_LOCAL_FILTER_MODE == 1) ||
        push.filterMode == 1u || push.filterMode == 3u) {
        ShadowPush localPush = push;
        if (push.filterMode == 3u) { localPush.pcfRadius = min(push.pcfRadius, 2.0); }
        float sum = 0.0;
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                float3 tap = vsmPCFPosition(position, normal, receiverProj, localPush, int2(x, y));
                ShadowLookup sample = vsmFilterLookup(tap, localPush, receiverLevel, filterCounts);
                float compare = sample.valid ? vsmComparisonDepth(tap, normal, sample.projected,
                    sample.virtualTexel, vsmLookupProjection(sample), localPush.pageSize) : 1.0;
                sum += !sample.valid || sample.storedDepth == 0.0 || compare >= sample.storedDepth ? 1.0 : 0.0;
            }
        }
        return sum / 9.0;
    }
#endif
#if VSM_PROJECTION_FILTER_MODE == 1 || VSM_PROJECTION_FILTER_MODE == 3 || (VSM_ONE_PASS_PROJECTION && VSM_ONE_PASS_LOCAL_FILTER_MODE == 1)
    return 1.0;
#else
    float visibility = 0.0;
    float stepRandom = vsmSampleRandom(pixel, 2u, push.samplePhase);
    float invSamplesPerRay = 1.0 / float(push.samplesPerRay);
    float invRayCount = 1.0 / float(push.rayCount);
#if VSM_ADAPTIVE_RAY_COUNT
    uint tracedRays = push.rayCount;
#endif
    // A ray keeps its receiver's resolution. An angular footprint shrinks to
    // zero at contact and would request entire fine clipmaps, starving the
    // receiver pages and forcing nearly all samples onto the coarse map.
    ShadowProjection proj0 = vsmGetCachedProjection(projections, 0u, useGroupCache);
    float3 toLight = push.lightType == 0u ? normalize(proj0.rowZ.xyz) :
        normalize(proj0.originNear.xyz - position);
    float receiverTexelSize = vsmWorldTexelSize(position, receiverProj, push.pageSize, push.lightType);
    float3 right = normalize(cross(abs(toLight.y) < 0.95 ? float3(0, 1, 0) : float3(1, 0, 0), toLight));
    float3 up = cross(toLight, right);
    float tanAngularRadius = tan(push.angularRadius);
#if VSM_LOCAL_SMRT_STATE_REUSE
    bool localLight = push.lightType != 0u;
    float3 lightOrigin = proj0.originNear.xyz;
    float3 rayForward = float3(0.0);
    float rayStartW = 0.0;
    if (localLight) {
        if (push.lightType == 2u) {
            // Receiver projection has already selected or verified this face.
            float3 faceRight, faceUp;
            virtualShadowMapPointBasis(push.projectionFace, faceRight, faceUp, rayForward);
        } else {
            rayForward = normalize(proj0.rowW.xyz);
        }
        rayStartW = dot(position - lightOrigin, rayForward);
    }
    VSMLocalSMRTLookupState lookupState = {};
    lookupState.faceIndex = 0xffffffffu;
#endif
    for (uint ray = 0u; ray < push.rayCount; ++ray) {
        vsmWorkAdd(push, kVSMWorkProjectionRays, 1u);
        float2 disk = vsmDiskSample(ray, invRayCount, pixel, push.samplePhase);
        float3 rayOffset = right * disk.x + up * disk.y;
        float3 endpoint = (push.lightType == 0u) ?
            vsmRayEndpointDirectional(position, toLight, rayOffset, tanAngularRadius, push.rayLength) :
            vsmRayEndpoint(position, proj0, push, toLight, rayOffset);
#if VSM_LOCAL_SMRT_STATE_REUSE
        float rayEndW = dot(endpoint - lightOrigin, rayForward);
#endif
        float2 ditherOffset = float2(vsmSampleRandom(pixel, 3u + 2u * ray, push.samplePhase),
            vsmSampleRandom(pixel, 4u + 2u * ray, push.samplePhase)) - 0.5;
        float3 dither = (right * ditherOffset.x + up * ditherOffset.y) * receiverTexelSize;
        float maxSlope = push.lightType == 0u ? 0.05 : 0.05 * abs(
            1.0 / length(endpoint - proj0.originNear.xyz) -
            1.0 / length(position - proj0.originNear.xyz));
        float historyDepth = 0.0, historyTime = 0.0, historySlope = 0.0, previousReference = 0.0;
        bool hasHistory = false;
        bool blocked = false;
        // Trace back toward the receiver, including t=0. Depth discontinuities
        // can expose only the front layer: continue the preceding surface with
        // bounded slope through that gap instead of inventing an intersection.
        for (uint step = 0u; step <= push.samplesPerRay; ++step) {
            float time = vsmRaySampleTime(step, push, stepRandom, invSamplesPerRay);
#if VSM_LOCAL_SMRT_STATE_REUSE
            // Keep the original perspective interpolation and reselect the
            // face from the dithered point on each step.
            float worldTime = localLight ? time * rayStartW / lerp(rayEndW, rayStartW, time) : time;
            float3 point = lerp(position, endpoint, worldTime);
            ShadowLookup sample = vsmFilterLookupSMRT(point + dither, lightOrigin, push, receiverLevel,
                filterCounts, localLight, lookupState);
            if (!sample.valid) { continue; }
            ShadowProjection projection;
            if (localLight && sample.level == receiverLevel) {
                projection = lookupState.preferred;
            } else {
                projection = vsmLookupProjection(sample);
            }
#else
            float3 point = vsmRayPosition(position, endpoint, time, proj0, push);
            ShadowLookup sample = vsmFilterLookup(point + dither, push, receiverLevel, filterCounts);
            if (!sample.valid) { continue; }
            ShadowProjection projection = vsmLookupProjection(sample);
#endif
            float compare = vsmComparisonDepth(point, normal, vsmProjectPosition(point, projection),
                sample.virtualTexel, projection, push.pageSize);
            float reference = vsmRayDepth(compare, projection, sample.virtualTexel, position, push.pageSize);
            float depth = push.lightType != 0u && sample.storedDepth == 0.0 ? 0.0 :
                vsmRayDepth(sample.storedDepth, projection, sample.virtualTexel, position, push.pageSize);
            if (!hasHistory) {
                // This ordinary comparison also retains blockers beyond the
                // bounded search; there is no separate hard-shadow tail.
                blocked = depth > reference;
                historyDepth = depth; historyTime = time;
                hasHistory = true;
            } else {
                float tolerance = abs(reference - previousReference) * 1.05;
                float reconstructed = depth;
                if (depth - reference > tolerance) {
                    reconstructed = historyDepth + historySlope * (time - historyTime);
                } else if (depth != historyDepth) {
                    historySlope = clamp((depth - historyDepth) / (time - historyTime), -maxSlope, maxSlope);
                    historyDepth = depth; historyTime = time;
                }
                float separation = reconstructed - reference;
                blocked = separation > 0.0 && separation <= tolerance;
            }
            if (blocked) { break; }
            previousReference = reference;
        }
        visibility += blocked ? 0.0 : 1.0;
#if VSM_ADAPTIVE_RAY_COUNT
        if (ray + 1u < push.rayCount) {
            // Vote only among this light's active receivers. This heuristic
            // assumes full light after one miss, or umbra after two hits in
            // every participating lane; it is not the fixed-ray estimator.
            bool keepTracing = ray == 0u ? blocked : (visibility > 0.0);
            if (!WaveActiveAnyTrue(keepTracing)) {
                tracedRays = ray + 1u;
                vsmWorkAdd(push, ray == 0u ? kVSMWorkProjectionAdaptiveLitReceivers :
                    kVSMWorkProjectionAdaptiveUmbraReceivers, 1u);
                vsmWorkAdd(push, kVSMWorkProjectionAdaptiveSavedRays, push.rayCount - tracedRays);
                break;
            }
        }
#endif
    }
#if VSM_ADAPTIVE_RAY_COUNT
    return visibility / float(tracedRays);
#else
    return visibility / float(push.rayCount);
#endif
#endif
}
#endif

