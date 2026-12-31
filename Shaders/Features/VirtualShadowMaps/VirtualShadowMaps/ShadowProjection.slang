// Shared VSM stage implementation unit included by VirtualShadowMaps stage modules.

#include "PermutationDefaults.slang"

#ifndef VSM_ONE_PASS_DIR_FILTER_MODE
#define VSM_ONE_PASS_DIR_FILTER_MODE -1
#endif
#ifndef VSM_ONE_PASS_LOCAL_FILTERED
#define VSM_ONE_PASS_LOCAL_FILTERED 1
#endif
#ifndef VSM_ONE_PASS_LOCAL_FILTER_MODE
#define VSM_ONE_PASS_LOCAL_FILTER_MODE -1
#endif
// Local-only hard one-pass projection skips tiles with zero active local lights,
// so staging a 10x10 LDS depth tile and syncing every tile is net negative there.
#if VSM_ONE_PASS_PROJECTION && VSM_LIGHT_GRID_PROJECTION && VSM_ONE_PASS_DIR_FILTER_MODE == -3 && !VSM_ONE_PASS_LOCAL_FILTERED
#define VSM_PROJECTION_USES_DEPTH_TILE 0
#else
#define VSM_PROJECTION_USES_DEPTH_TILE 1
#endif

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
#if VSM_ONE_PASS_PROJECTION
    VSMReceiverFootprint footprint;
    bool hasFootprint;
#endif
    bool hasNormal;
#if VSM_ONE_PASS_PROJECTION && VSM_WORKLOAD_DIAGNOSTICS
    uint normalUses;
#endif
};

#if VSM_PROJECTION_USES_DEPTH_TILE
bool vsmLoadProjectionReceiverFromTile(uint2 pixel, ShadowPush push, out VSMProjectionReceiver receiver)
{
    receiver = {};
    VSMReceiverBasis basis = gVsmTileBasis;
    if (any(pixel >= uint2(basis.viewportSize))) { return false; }
    receiver.valid = vsmReceiverFromTile(pixel, basis, receiver.position, receiver.linearDepth);
#if VSM_PROJECTION_FILTER_MODE == 0 || VSM_PROJECTION_FILTER_MODE == 1 || VSM_PROJECTION_FILTER_MODE == 3 || (VSM_ONE_PASS_PROJECTION && (VSM_ONE_PASS_DIR_FILTER_MODE == -3 || VSM_ONE_PASS_DIR_FILTER_MODE == 0 || VSM_ONE_PASS_DIR_FILTER_MODE == 1 || VSM_ONE_PASS_DIR_FILTER_MODE == 3) && (!VSM_ONE_PASS_LOCAL_FILTERED || VSM_ONE_PASS_LOCAL_FILTER_MODE == 1))
    receiver.searchLength = 0.0;
#else
    receiver.searchLength = vsmSearchLength(receiver.position, receiver.linearDepth, basis, push);
#endif
    return true;
}
#else
bool vsmLoadProjectionReceiverDirect(uint2 pixel, ShadowPush push, out VSMProjectionReceiver receiver)
{
    receiver = {};
    ViewConstants view = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(push.view))[0];
    VSMReceiverBasis basis = vsmMakeReceiverBasis(view);
    if (any(pixel >= uint2(basis.viewportSize))) { return false; }
    Texture2D<float> depth = resolveUniform(ResourceHandle<Texture2D<float>>(push.depth));
    receiver.valid = vsmReceiver(int2(pixel), basis, depth, receiver.position, receiver.linearDepth);
    receiver.searchLength = 0.0;
    return true;
}
#endif

bool vsmSharedPointLayer(ShadowPush push)
{
    return (push.projectionFlags & kVSMSharedPointLayer) != 0u && push.lightType == 2u;
}

#if !VSM_ONE_PASS_PROJECTION || VSM_ONE_PASS_DIR_FILTER_MODE != -3
// Fast 4-tap screen-space directional contact shadow ray (UE6-inspired).
// Traces toward the sun on lit pixels to close 1-15 cm shadow bias gaps at tree
// trunks, rocks, and grass roots with tangent-plane self-shadow protection,
// thickness-based halo rejection, grazing normal fade, and IGN dithering.
float vsmDirectionalContactShadow(
    uint2 pixel, float3 position, float linearDepth, float3 normal,
    float3 toLight, float ndotl, float contactLength, ShadowPush push, Texture2D<float> depth)
{
#if VSM_PROJECTION_USES_DEPTH_TILE
    VSMReceiverBasis basis = gVsmTileBasis;
#else
    ViewConstants view = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(push.view))[0];
    VSMReceiverBasis basis = vsmMakeReceiverBasis(view);
#endif
    float viewHeight = basis.isOrtho ? (basis.orthoHalfHeight * 2.0) : (2.0 * linearDepth * basis.tanHalfFov);
    float rayLength = contactLength * viewHeight;
    if (!basis.isOrtho) {
        // Cap perspective world trace length so distant ridges never march multi-meter coarse steps.
        rayLength = min(rayLength, 2.5);
    }
    if (rayLength <= 1e-4) { return 1.0; }

    // Clip against camera near plane so backlit views looking toward the sun never invert projection.
    float rayDirZ = dot(toLight, basis.forward);
    float endZ = linearDepth + rayLength * rayDirZ;
    float minSafeZ = basis.nearPlane * 1.05;
    if (endZ < minSafeZ) {
        rayLength = max(0.0, (linearDepth - minSafeZ) / max(-rayDirZ, 1e-5));
        if (rayLength <= 1e-4) { return 1.0; }
        endZ = linearDepth + rayLength * rayDirZ;
    }

    float2 pxStart = float2(pixel) + 0.5;
    float3 endDelta = (position + toLight * rayLength) - basis.eye;
    float endHalfHeight = basis.isOrtho ? basis.orthoHalfHeight : (endZ * basis.tanHalfFov);
    float rcpAspect = 1.0 / max(dot(basis.right, basis.rightAspect), 1e-5);
    float2 endNDC = float2(dot(endDelta, basis.right) * rcpAspect, dot(endDelta, basis.up)) / max(endHalfHeight, 1e-5);
    float2 pxEnd = float2(endNDC.x * 0.5 + 0.5, 0.5 - endNDC.y * 0.5) * float2(basis.viewportSize) - basis.jitter;
    float2 pxDelta = pxEnd - pxStart;

    if (dot(pxDelta, pxDelta) < 0.25) { return 1.0; }

    float emptyDepth = basis.reversed ? 0.0 : 1.0;
#if VSM_PROJECTION_USES_DEPTH_TILE
    float startRawDepth = gVsmTileDepth[vsmDepthTileCenterIndex(pixel)];
#else
    float startRawDepth = depth.Load(int3(pixel, 0));
#endif
    float rcpStartZ = 1.0 / max(linearDepth, 1e-5);
    float rcpEndZ = 1.0 / max(endZ, 1e-5);

    float minBias = max(0.002, rayLength * 0.035);
    float maxThickness = clamp(rayLength * 2.0, 0.12, 1.0);

    float ign = vsmInterleavedGradientNoise(pixel, push.samplePhase);
    float maxOcclusion = 0.0;

    [unroll]
    for (uint step = 0u; step < 4u; ++step) {
        float t = max((float(step) + 0.2 + 0.8 * ign) * 0.25, 0.125);
        float2 samplePosF = fma(pxDelta, float2(t), pxStart);
        int2 samplePx = int2(floor(samplePosF));
        if (any(samplePx < 0) || any(samplePx >= basis.viewportSize)) { break; }
        if (all(samplePx == int2(pixel))) { continue; }

        float rawDepth = depth.Load(int3(samplePx, 0));
        if (rawDepth == emptyDepth || rawDepth == startRawDepth) { continue; }

        float sampleZ = vsmLinearDepth(rawDepth, basis);
        float rayZ = basis.isOrtho ? lerp(linearDepth, endZ, t) : (1.0 / lerp(rcpStartZ, rcpEndZ, t));
        float depthDiff = rayZ - sampleZ;

        if (depthDiff > minBias && depthDiff < maxThickness) {
            // Confirm the sampled surface lies strictly above the receiver tangent plane
            // (clearing FP32 depth/normal quantization and pixel-center snapping on sloped terrain)
            // to guarantee zero self-shadowing on flat/sloped/convex terrain or bark.
            float3 sampleWorldPos = vsmReceiverPosition(samplePx, sampleZ, basis);
            if (dot(normal, sampleWorldPos - position) > max(0.004, minBias)) {
                float thicknessFade = 1.0 - smoothstep(maxThickness * 0.6, maxThickness, depthDiff);
                float endFade = 1.0 - smoothstep(0.75, 1.0, t);
                float edgeDist = float(min(min(samplePx.x, basis.viewportSize.x - 1 - samplePx.x),
                                           min(samplePx.y, basis.viewportSize.y - 1 - samplePx.y)));
                float edgeFade = saturate(edgeDist * 0.25);
                maxOcclusion = max(maxOcclusion, thicknessFade * endFade * edgeFade);
                if (maxOcclusion >= 0.99) { break; }
            }
        }
    }

    float grazingWeight = smoothstep(0.05, 0.25, ndotl);
    return 1.0 - maxOcclusion * grazingWeight;
}
#endif

// Compile-time specialized receiver projection core shared by single-face
// vsmProjectMain and one-pass celestial/local jobs. Slang constant-folds
// kDirectionalOnly and kLocalHardOnly so specialized one-pass variants emit
// zero dead perspective or SMRT/PCF branches while maintaining a single source of truth.
bool vsmProjectReceiverCore<let kDirectionalOnly : bool, let kLocalHardOnly : bool>(
    uint3 id, ShadowPush push, inout VSMProjectionReceiver receiver,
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
    bool sharedPointLayer = !kDirectionalOnly && vsmSharedPointLayer(push);
    bool skipStats = (push.projectionFlags & kVSMProjectionSkipStatistics) != 0u;
    if (!skipStats) {
#if VSM_ONE_PASS_PROJECTION
        projectionCounts |= 1u << 1u;
#elif VSM_OPTIMIZE_PROJECTION_STATISTICS
        if (push.filterMode != 0u) { projectionCounts |= 1u << 1u; }
        else InterlockedAdd(statistics[6], 1u);
#else
        InterlockedAdd(statistics[6], 1u);
#endif
    }
    // The original per-face counters include every admitted receiver. Keep
    // those counts and the neutral stores on separate output layers.
    bool pointFaceSelected = !kDirectionalOnly && pointFace != 0xffffffffu;
    if (!kDirectionalOnly && pointFaceSelected && pointFace != push.projectionFace) { return !sharedPointLayer; }
    StructuredBuffer<ShadowProjection> projections = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjection>>(push.projections));
    ShadowProjection proj0 = vsmGetCachedProjection(projections, 0u, useGroupCache);
    if (!kDirectionalOnly && !pointFaceSelected && sharedPointLayer &&
        virtualShadowMapPointFace(position - proj0.originNear.xyz) != push.projectionFace) { return false; }
    if (push.enabled == 0u) { return true; }
    if (!kDirectionalOnly) {
        bool nearPlane;
        if (!vsmReceiverDomain(position, proj0, push, nearPlane, pointFaceSelected)) {
            if (nearPlane && !skipStats) {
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
    }
    vsmWorkAdd(push, kVSMWorkProjectionReceivers, 1u);
    if (!receiver.hasNormal) {
#if VSM_PROJECTION_USES_DEPTH_TILE
        VSMReceiverBasis basis = gVsmTileBasis;
        receiver.normal = vsmReceiverNormalFromTile(id.xy, basis, position, linearDepth);
#else
        ViewConstants view = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(push.view))[0];
        VSMReceiverBasis basis = vsmMakeReceiverBasis(view);
        receiver.normal = vsmReceiverNormal(int2(id.xy), basis, depth, position, linearDepth);
#endif
        receiver.hasNormal = true;
    }
#if VSM_ONE_PASS_PROJECTION && VSM_WORKLOAD_DIAGNOSTICS
    ++receiver.normalUses;
#endif
    float3 normal = receiver.normal;
    float3 toLight = float3(0.0);
    float ndotl = 0.0;
#if !VSM_ONE_PASS_PROJECTION || VSM_ONE_PASS_DIR_FILTER_MODE != -3
    if (kDirectionalOnly || (!kLocalHardOnly && push.lightType == 0u)) {
        // Directional geometric backface early-out runs BEFORE vsmReceiverFootprint,
        // clipmap level selection, page-table lookups, and PCF/SMRT filtering.
        // Preserves the exact -max(sin(angularRadius), 0.1) threshold on camera-facing
        // depth-buffer normals so double-sided foliage and shadow test parity stay intact.
        toLight = normalize(proj0.rowZ.xyz);
        float sinAlpha = max(sin(push.angularRadius), 0.1);
        ndotl = dot(normal, toLight);
        if (ndotl < -sinAlpha) {
            visibility = 0.0;
            return true;
        }
    }
#endif
#if VSM_ONE_PASS_PROJECTION
    if (!receiver.hasFootprint) {
#if VSM_PROJECTION_USES_DEPTH_TILE
        VSMReceiverBasis basis = gVsmTileBasis;
#else
        ViewConstants view = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(push.view))[0];
        VSMReceiverBasis basis = vsmMakeReceiverBasis(view);
#endif
        receiver.footprint = vsmReceiverFootprint(position, receiver.normal, linearDepth, basis, push);
        receiver.hasFootprint = true;
    }
    VSMReceiverFootprint receiverFootprint = receiver.footprint;
#else
#if VSM_PROJECTION_USES_DEPTH_TILE
    VSMReceiverBasis fpBasis = gVsmTileBasis;
#else
    ViewConstants fpView = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(push.view))[0];
    VSMReceiverBasis fpBasis = vsmMakeReceiverBasis(fpView);
#endif
    VSMReceiverFootprint receiverFootprint = vsmReceiverFootprint(position, normal, linearDepth, fpBasis, push);
#endif
    StructuredBuffer<uint4> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.pages));
    uint receiverLevel = vsmReceiverLevel(position, projections, push,
        vsmProjectedReceiverFootprint(position, receiverFootprint, proj0, push), useGroupCache);
    uint selectedLevel = push.clipmapCount;
    uint firstLevel = 0xffffffffu;
    uint physicalPage = 0xffffffffu;
    uint2 virtualTexel = uint2(0u);
    float3 projected = float3(0.0);
    // Any fine-work overflow invalidates the entire partial fine atlas. The
    // independent coarse draw always traverses every caster slot.
    bool allowClipmaps = statistics[5] == 0u;
    bool ownReceiverMapping = false;
    bool ownFirstLevelMapping = false;
    if (allowClipmaps) {
        if (kLocalHardOnly) {
            // Local mip levels share identical projection rows (rowX..rowW);
            // project once and test inclusive bounds before searching levels.
            float3 localP = vsmProjectPosition(position, proj0);
            if (all(localP.xy >= -1.0) && all(localP.xy <= 1.0) && localP.z >= 0.0 && localP.z <= 1.0) {
                firstLevel = receiverLevel;
                for (uint level = receiverLevel; level < push.clipmapCount; ++level) {
                    ShadowProjection projection = vsmGetCachedProjection(projections, level, useGroupCache);
                    float3 p = localP;
                    uint2 texel = virtualShadowMapLocalTexel(p.xy, projection.page.y * push.pageSize);
                    uint page = vsmVirtualPage(texel, projection, push.pageSize);
                    uint mappedPhysical, mappedLevel;
                    bool isOwnMapping;
                    if (vsmLookupPropagated(position, float2(projection.rowX.w, projection.rowY.w),
                            page, p, texel, projections, pages, push, level,
                            mappedPhysical, mappedLevel, isOwnMapping, useGroupCache)) {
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
        } else {
            for (uint level = receiverLevel; level < push.clipmapCount; ++level) {
                ShadowProjection projection = vsmGetCachedProjection(projections, level, useGroupCache);
                float3 p = kDirectionalOnly ? vsmProjectClip(position, projection).xyz : vsmProjectPosition(position, projection);
                if (kDirectionalOnly) {
                    float margin = 1.0 / float(projection.page.y * push.pageSize);
                    if (!(all(p.xy >= -1.0 + margin) && all(p.xy < 1.0 - margin) && p.z >= 0.0 && p.z <= 1.0)) { continue; }
                } else if (!vsmContains(p, projection, push.pageSize, true)) { continue; }
                if (firstLevel == 0xffffffffu) { firstLevel = level; }
                uint2 texel = kDirectionalOnly ?
                    uint2(floor((p.xy * 0.5 + 0.5) * float(projection.page.y * push.pageSize))) :
                    vsmVirtualTexel(p, projection, push.pageSize);
                uint page = vsmVirtualPage(texel, projection, push.pageSize);
                uint mappedPhysical, mappedLevel;
                bool isOwnMapping;
                if (vsmLookupPropagated(position, float2(projection.rowX.w, projection.rowY.w),
                        page, p, texel, projections, pages, push, level,
                        mappedPhysical, mappedLevel, isOwnMapping, useGroupCache)) {
                    if ((kDirectionalOnly || push.lightType == 0u || push.lightType == 1u) && isOwnMapping) {
                        if (level == receiverLevel) { ownReceiverMapping = true; }
                        if (level == firstLevel) { ownFirstLevelMapping = true; }
                    }
                    if (mappedLevel == push.clipmapCount) { break; }
                    physicalPage = mappedPhysical; selectedLevel = mappedLevel;
                    projected = p; virtualTexel = texel;
                    break;
                }
                vsmWorkAdd(push, kVSMWorkProjectionPageTableLoads, 1u);
                uint4 entry = pages[page];
                if (entry.x == 0xffffffffu || (entry.y & 2u) == 0u || (entry.w & 1u) == 0u) { continue; }
                if ((kDirectionalOnly || push.lightType == 0u || push.lightType == 1u) && level == firstLevel) {
                    ownFirstLevelMapping = true;
                }
                physicalPage = entry.x; selectedLevel = level;
                projected = p; virtualTexel = texel;
                break;
            }
        }
    }
    if (physicalPage == 0xffffffffu) {
        ShadowProjection coarse = vsmGetCachedProjection(projections, push.clipmapCount, useGroupCache);
        projected = kDirectionalOnly ? vsmProjectClip(position, coarse).xyz : vsmProjectPosition(position, coarse);
        bool inCoarse = kDirectionalOnly ?
            (all(projected.xy >= -1.0) && all(projected.xy < 1.0) && projected.z >= 0.0 && projected.z <= 1.0) :
            vsmContains(projected, coarse, push.pageSize, false);
        if (!inCoarse) {
            visibility = 0.0;
            debugValue = float4(1.0, 0.0, 1.0, 1.0);
            if (!skipStats) {
#if VSM_ONE_PASS_PROJECTION
                projectionCounts |= 1u << 3u;
#elif VSM_OPTIMIZE_PROJECTION_STATISTICS
                if (push.filterMode != 0u) { projectionCounts |= 1u << 3u; }
                else InterlockedAdd(statistics[9], 1u);
#else
                InterlockedAdd(statistics[9], 1u);
#endif
            }
            return true;
        }
        physicalPage = pages[coarse.page.x].x;
        virtualTexel = kDirectionalOnly ?
            uint2(floor((projected.xy * 0.5 + 0.5) * float(coarse.page.y * push.pageSize))) :
            vsmVirtualTexel(projected, coarse, push.pageSize);
        if (!skipStats) {
#if VSM_ONE_PASS_PROJECTION
            projectionCounts |= 1u << 4u;
#elif VSM_OPTIMIZE_PROJECTION_STATISTICS
            if (push.filterMode != 0u) { projectionCounts |= 1u << 4u; }
            else InterlockedAdd(statistics[7], 1u);
#else
            InterlockedAdd(statistics[7], 1u);
#endif
        }
        debugValue = float4(0.0, 0.0, 1.0, 1.0);
    } else {
        if (selectedLevel > firstLevel && !skipStats) {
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
    if (!kLocalHardOnly) {
#if VSM_PROJECTION_FILTER_MODE != 0
        bool runFilter = kDirectionalOnly ?
            (VSM_ONE_PASS_DIR_FILTER_MODE > 0 || (VSM_ONE_PASS_DIR_FILTER_MODE < 0 && (VSM_PROJECTION_FILTER_MODE > 0 || push.filterMode != 0u))) :
            (VSM_PROJECTION_FILTER_MODE > 0 || push.filterMode != 0u);
        if (runFilter) {
            ShadowPush trace = push;
#if VSM_PROJECTION_FILTER_MODE != 3 && !(VSM_ONE_PASS_PROJECTION && VSM_ONE_PASS_DIR_FILTER_MODE == 3 && (!VSM_ONE_PASS_LOCAL_FILTERED || VSM_ONE_PASS_LOCAL_FILTER_MODE == 1))
            if (push.filterMode != 3u) {
                trace.rayLength = receiver.searchLength;
            }
#endif
#if VSM_DIRECTIONAL_PROJECTION
            visibility = vsmFilterVisibilityDirectional(position, normal, toLight, ndotl,
                receiverLevel, id.xy, allowClipmaps, ownReceiverMapping,
                projected, virtualTexel, physicalPage,
                projections, trace, filterCounts, useGroupCache, selectedLevel, ownFirstLevelMapping);
#elif VSM_ONE_PASS_PROJECTION
#if VSM_ONE_PASS_DIR_FILTER_MODE != -3
            if (kDirectionalOnly || (VSM_ONE_PASS_LOCAL_FILTERED == 0) || push.lightType == 0u) {
                visibility = vsmFilterVisibilityDirectional(position, normal, toLight, ndotl,
                    receiverLevel, id.xy, allowClipmaps, ownReceiverMapping,
                    projected, virtualTexel, physicalPage,
                    projections, trace, filterCounts, useGroupCache, selectedLevel, ownFirstLevelMapping);
            } else
#endif
#if VSM_PROJECTION_FILTER_MODE != 2 && VSM_ONE_PASS_LOCAL_FILTER_MODE != 2
            if (push.lightType == 1u && (VSM_ONE_PASS_LOCAL_FILTER_MODE == 1 || push.filterMode == 1u || push.filterMode == 3u)) {
                visibility = vsmFilterLocalSpotPCF(position, normal, receiverLevel,
                    allowClipmaps, ownReceiverMapping, virtualTexel, physicalPage,
                    projections, trace, filterCounts, useGroupCache);
            } else
#endif
            {
                visibility = vsmFilterVisibility(position, normal, receiverLevel, id.xy, projections, trace, filterCounts, useGroupCache);
            }
#else
#if VSM_PROJECTION_FILTER_MODE != 2
            if (push.lightType == 1u && (VSM_PROJECTION_FILTER_MODE == 1 || VSM_PROJECTION_FILTER_MODE == 3 || push.filterMode == 1u || push.filterMode == 3u)) {
                visibility = vsmFilterLocalSpotPCF(position, normal, receiverLevel,
                    allowClipmaps, ownReceiverMapping, virtualTexel, physicalPage,
                    projections, trace, filterCounts, useGroupCache);
            } else
#endif
            {
                visibility = vsmFilterVisibility(position, normal, receiverLevel, id.xy, projections, trace, filterCounts, useGroupCache);
            }
#endif
#if !VSM_ONE_PASS_PROJECTION || VSM_ONE_PASS_DIR_FILTER_MODE != -3
            if ((kDirectionalOnly || push.lightType == 0u) && visibility > 0.01 && ndotl > 0.05) {
                float contactLen = vsmContactShadowLength(push);
                if (contactLen > 0.0) {
                    visibility *= vsmDirectionalContactShadow(id.xy, position, linearDepth, normal, toLight, ndotl,
                        contactLen, push, depth);
                }
            }
#endif
            return true;
        }
#endif
    }
#if VSM_PROJECTION_FILTER_MODE <= 0
    if (kDirectionalOnly && VSM_ONE_PASS_DIR_FILTER_MODE > 0) { return true; }
    ShadowProjection projection = vsmGetCachedProjection(projections, selectedLevel, useGroupCache);
    float compareDepth;
    if (kLocalHardOnly || (!kDirectionalOnly && projection.metric.w > 0.5)) {
        compareDepth = vsmPerspectiveReceiverDepth(position, normal, virtualTexel, projection, push.pageSize);
    } else {
        float3 axisDepth = normalize(projection.rowZ.xyz);
        float rowZLen = length(projection.rowZ.xyz);
        float denominator = dot(normal, axisDepth);
        float correction = 0.0;
        if (abs(denominator) > 1e-5) {
            float2 sampleNDC = (float2(virtualTexel) + 0.5) *
                (2.0 / float(projection.page.y * push.pageSize)) - 1.0;
            float2 offset = (sampleNDC - projected.xy) * projection.metric.x;
            float3 deltaXYWorld = normalize(projection.rowX.xyz) * offset.x + normalize(projection.rowY.xyz) * offset.y;
            correction = -dot(normal, deltaXYWorld) * rowZLen / denominator;
        }
        float normalBiasTexels = vsmNormalBiasTexels(push);
        float extraNormalBiasZ = normalBiasTexels > 0.0 ?
            vsmDirectionalNormalBiasDepthZ(denominator, normalBiasTexels, projection.metric.y, rowZLen) : 0.0;
        compareDepth = projected.z + correction + projection.metric.z + extraNormalBiasZ;
    }
    uint2 physical = vsmPhysicalPageCoord(physicalPage, push.physicalPagesX);
    uint2 texel = vsmAtlasTexel(physical, vsmPageLocalTexel(virtualTexel, push.pageSize), push.pageSize);
    VSMAtlas atlas = resolveUniform(ResourceHandle<VSMAtlas>(push.atlas));
    float storedDepth = vsmAtlasLoad(atlas, texel, push);
    vsmWorkAdd(push, kVSMWorkProjectionAtlasLoads, 1u);
#if VSM_REFINED_ATTRIBUTION_COUNTERS && VSM_REFINED_RECEIVER
    uint refinedDiagHandle = 0xffffffffu;
    if (!kLocalHardOnly && push.receiverGeometry != 0xffffffffu) {
        refinedDiagHandle = vsmResolveReceiverContext(push.receiverGeometry).diagCounters;
        vsmRefinedDiagAdd(refinedDiagHandle, 0u, 1u);
        if (storedDepth != 0.0 && storedDepth > compareDepth) {
            vsmRefinedDiagAdd(refinedDiagHandle, 1u, 1u);
        }
    }
#endif
    if (!kLocalHardOnly && push.lodScreenRayLength > 0.0 && storedDepth != 0.0 && storedDepth > compareDepth) {
        float depthScale = length(projection.rowZ.xyz);
        float bias = projection.metric.z / depthScale;
        float blockerDistance = (storedDepth - compareDepth) / depthScale + bias;
        ViewConstants view = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(push.view))[0];
#if VSM_REFINED_ATTRIBUTION_COUNTERS && VSM_REFINED_RECEIVER
        bool diagOrtho = view.current.upProjection.w > 0.5;
        float diagViewHeight = diagOrtho ? view.current.clipOrtho.z : 2.0 * linearDepth * tan(view.current.viewport.w * 0.5);
        if (blockerDistance - bias <= push.lodScreenRayLength * diagViewHeight) {
            vsmRefinedDiagAdd(refinedDiagHandle, 12u, 1u);
        }
#endif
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
#if !VSM_ONE_PASS_PROJECTION || VSM_ONE_PASS_DIR_FILTER_MODE != -3
    if ((kDirectionalOnly || (!kLocalHardOnly && push.lightType == 0u)) && visibility > 0.01 && ndotl > 0.05) {
        float contactLen = vsmContactShadowLength(push);
        if (contactLen > 0.0) {
            visibility *= vsmDirectionalContactShadow(id.xy, position, linearDepth, normal, toLight, ndotl,
                contactLen, push, depth);
        }
    }
#endif
    return true;
#else
    return true;
#endif
}

void vsmStoreProjection(uint2 pixel, ShadowPush push, float visibility, float4 debugValue)
{
    RWTexture2D<float> shadow = resolveUniform(ResourceHandle<RWTexture2D<float>>(push.shadow));
    shadow[pixel] = visibility;
    if (push.debug != 0xffffffffu) {
        RWTexture2D<float4> debug = resolveUniform(ResourceHandle<RWTexture2D<float4>>(push.debug));
        debug[pixel] = debugValue;
    }
}

// Ownership and filtering finish before either output is stored.
void vsmProjectAndStoreCore<let kDirectionalOnly : bool, let kLocalHardOnly : bool>(
    uint3 id, ShadowPush push, inout VSMProjectionReceiver receiver, out uint3 filterCounts
#if VSM_OPTIMIZE_PROJECTION_STATISTICS || VSM_ONE_PASS_PROJECTION
    , out uint projectionCounts
#endif
    , bool useGroupCache = false, uint pointFace = 0xffffffffu
)
{
    // A mixed wave can contain both background and projected receivers. Finish
    // background ownership and its neutral store before the foreground search.
    if (!receiver.valid) {
        filterCounts = uint3(0u);
        bool skipStats = (push.projectionFlags & kVSMProjectionSkipStatistics) != 0u;
#if VSM_ONE_PASS_PROJECTION
        projectionCounts = skipStats ? 0u : 1u;
#else
#if VSM_OPTIMIZE_PROJECTION_STATISTICS
        projectionCounts = (!skipStats && push.filterMode != 0u) ? 1u : 0u;
        if (!skipStats && push.filterMode == 0u) {
            RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.statistics));
            InterlockedAdd(statistics[8], 1u);
        }
#else
        if (!skipStats) {
            RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.statistics));
            InterlockedAdd(statistics[8], 1u);
        }
#endif
#endif
        if (kDirectionalOnly || !vsmSharedPointLayer(push) || push.projectionFace == 0u) {
            vsmStoreProjection(id.xy, push, 1.0, float4(0.0, 0.0, 0.0, 1.0));
        }
        return;
    }
    float visibility;
    float4 debugValue;
    if (!vsmProjectReceiverCore<kDirectionalOnly, kLocalHardOnly>(id, push, receiver, visibility, debugValue, filterCounts
#if VSM_OPTIMIZE_PROJECTION_STATISTICS || VSM_ONE_PASS_PROJECTION
        , projectionCounts
#endif
        , useGroupCache, pointFace
    )) { return; }
    vsmStoreProjection(id.xy, push, visibility, debugValue);
}

void vsmProjectAndStore(uint3 id, ShadowPush push, inout VSMProjectionReceiver receiver, out uint3 filterCounts
#if VSM_OPTIMIZE_PROJECTION_STATISTICS || VSM_ONE_PASS_PROJECTION
    , out uint projectionCounts
#endif
    , bool useGroupCache = false, uint pointFace = 0xffffffffu
)
{
    vsmProjectAndStoreCore<VSM_DIRECTIONAL_PROJECTION != 0, false>(id, push, receiver, filterCounts
#if VSM_OPTIMIZE_PROJECTION_STATISTICS || VSM_ONE_PASS_PROJECTION
        , projectionCounts
#endif
        , useGroupCache, pointFace
    );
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
    if ((push.projectionFlags & kVSMProjectionSkipStatistics) != 0u) { return; }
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
void vsmProjectMain(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform ShadowPush push)
{
    vsmStageDepthTile(group.xy, lane, push.view, push.depth);
    GroupMemoryBarrierWithGroupSync();
    id.xy = vsmMortonPixel(id.xy);
    VSMProjectionReceiver receiver;
    if (!vsmLoadProjectionReceiverFromTile(id.xy, push, receiver)) { return; }
    // Whole-wave sky / invalid-receiver fast-out: avoids entering projection core
    // and wave-reduction statistics when all active lanes in the Morton wave are background.
    if (WaveActiveAllTrue(!receiver.valid)) {
        if ((push.projectionFlags & kVSMProjectionSkipStatistics) == 0u) {
            uint skyCount = WaveActiveCountBits(true);
            if (WaveIsFirstLane()) {
                RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.statistics));
                InterlockedAdd(statistics[8], skyCount);
            }
        }
        if (VSM_DIRECTIONAL_PROJECTION != 0 || !vsmSharedPointLayer(push) || push.projectionFace == 0u) {
            vsmStoreProjection(id.xy, push, 1.0, float4(0.0, 0.0, 0.0, 1.0));
        }
        return;
    }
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

[ForceInline]
ShadowPush vsmPushFromProjectionJob(ShadowPush common, ShadowProjectionJob job)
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
    return push;
}

void vsmProjectOnePassCelestialJob(uint3 id, ShadowPush common, ShadowProjectionJob job, inout VSMProjectionReceiver receiver)
{
    ShadowPush push = vsmPushFromProjectionJob(common, job);
    push.lightType = 0u;
    push.projectionFace = 0u;
    uint3 filterCounts = uint3(0u);
    uint projectionCounts = 0u;
    vsmProjectAndStoreCore<true, false>(id, push, receiver, filterCounts, projectionCounts);
    vsmRecordProjectionStatistics(filterCounts, projectionCounts, push);
}

void vsmProjectOnePassLocalJob(uint3 id, ShadowPush common, ShadowProjectionJob job, inout VSMProjectionReceiver receiver,
    uint pointFace
#if VSM_LIGHT_GRID_PROJECTION
    , bool member
#endif
)
{
    ShadowPush push = vsmPushFromProjectionJob(common, job);
    uint3 counts = uint3(0u);
    uint projectionCounts = 0u;
#if VSM_LIGHT_GRID_PROJECTION
    if (member) {
#endif
#if VSM_ONE_PASS_LOCAL_FILTERED
    vsmProjectAndStoreCore<false, false>(id, push, receiver, counts, projectionCounts, false, pointFace);
#else
    vsmProjectAndStoreCore<false, true>(id, push, receiver, counts, projectionCounts, false, pointFace);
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
            if ((job.projectionFlags & kVSMProjectionSkipStatistics) == 0u) {
                uint validCount = WaveActiveCountBits(member && receiver.valid);
                uint skyCount = WaveActiveCountBits(member && !receiver.valid);
                if (WaveIsFirstLane() && (validCount != 0u || skyCount != 0u)) {
                    RWStructuredBuffer<uint> statistics = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(job.statistics));
                    if (validCount != 0u) { InterlockedAdd(statistics[6], validCount); }
                    if (skyCount != 0u) { InterlockedAdd(statistics[8], skyCount); }
                }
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
uint2 vsmProjectionLocalMask(uint2 pixel, VSMProjectionReceiver receiver,
    StructuredBuffer<VirtualShadowMapProjectionGrid> contexts)
{
    uint candidatesCount, fallback;
    uint2 mask = vsmGridLocalLightMask(pixel, receiver.linearDepth, receiver.valid, contexts, candidatesCount, fallback);
#if VSM_WORKLOAD_DIAGNOSTICS
    uint diagnostics = contexts[0].diagnostics;
    vsmProjectionGridAdd(diagnostics, kVSMGridReceiverLookups, receiver.valid ? 1u : 0u);
    vsmProjectionGridAdd(diagnostics, kVSMGridFallbacks, fallback);
    vsmProjectionGridAdd(diagnostics, kVSMGridLocalCandidates, candidatesCount);
    vsmProjectionGridAdd(diagnostics, kVSMGridLocalMemberships, countbits(mask.x) + countbits(mask.y));
#endif
    return mask;
}
#endif

[shader("compute")]
[numthreads(8, 8, 1)]
void vsmProjectOnePassMain(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint lane : SV_GroupIndex, uniform ShadowPush common)
{
#if VSM_PROJECTION_USES_DEPTH_TILE
    vsmStageDepthTile(group.xy, lane, common.view, common.depth);
    GroupMemoryBarrierWithGroupSync();
    id.xy = vsmMortonPixel(id.xy);
    VSMProjectionReceiver receiver;
    if (!vsmLoadProjectionReceiverFromTile(id.xy, common, receiver)) { return; }
#else
    id.xy = vsmMortonPixel(id.xy);
    VSMProjectionReceiver receiver;
    if (!vsmLoadProjectionReceiverDirect(id.xy, common, receiver)) { return; }
#endif
    StructuredBuffer<ShadowProjectionJob> jobs = resolveUniform(ResourceHandle<StructuredBuffer<ShadowProjectionJob>>(common.geometry));
#if VSM_LIGHT_GRID_PROJECTION
    StructuredBuffer<VirtualShadowMapProjectionGrid> contexts = resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjectionGrid>>(common.arguments));
#if VSM_ONE_PASS_DIR_FILTER_MODE != -3
    // Evaluate celestial directional slots first so light-grid state is not live
    // across directional SMRT tracing, and read directly from contexts[0] to avoid
    // copying the 544-byte grid struct onto per-thread local memory.
    for (uint celestial = 0u; celestial < 2u; ++celestial) {
        VirtualShadowMapProjectionJobRange cRange = contexts[0].jobs[celestial];
        for (uint cIdx = 0u; cIdx < cRange.count; ++cIdx) {
            vsmProjectOnePassCelestialJob(id, common, jobs[cRange.first + cIdx], receiver);
        }
    }
#endif
    uint2 localMask = vsmProjectionLocalMask(id.xy, receiver, contexts);
    uint2 waveMask = uint2(WaveActiveBitOr(localMask.x), WaveActiveBitOr(localMask.y));
#if !VSM_WORKLOAD_DIAGNOSTICS && VSM_ONE_PASS_DIR_FILTER_MODE == -3
    if ((waveMask.x | waveMask.y) == 0u) { return; }
#endif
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
            VirtualShadowMapProjectionJobRange range = contexts[0].jobs[slot];
            waveJobs += range.count;
            laneJobs += member ? range.count : 0u;
            vsmProjectOnePassRange(id, common, jobs, range.first, range.count, receiver, member, true);
        }
    }
#if VSM_WORKLOAD_DIAGNOSTICS
    uint diagnostics = contexts[0].diagnostics;
    uint localJobCount = contexts[0].localJobCount;
    vsmProjectionGridAdd(diagnostics, kVSMGridWaveLocalJobs, WaveIsFirstLane() ? waveJobs : 0u);
    vsmProjectionGridAdd(diagnostics, kVSMGridSkippedWaveLocalJobs, WaveIsFirstLane() ? localJobCount - waveJobs : 0u);
    vsmProjectionGridAdd(diagnostics, kVSMGridProjectedLaneJobs, laneJobs);
    vsmProjectionGridAdd(diagnostics, kVSMGridPossibleLaneJobs, localJobCount);
#endif
#else
    // Without a grid, every in-bounds lane visits the complete job table.
    vsmProjectOnePassRange(id, common, jobs, 0u, common.triangleCount, receiver, true);
#endif
#if VSM_WORKLOAD_DIAGNOSTICS
    if (common.arguments != 0xffffffffu) {
        StructuredBuffer<VirtualShadowMapProjectionGrid> diagContexts =
            resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapProjectionGrid>>(common.arguments));
        uint diagnostics = diagContexts[0].diagnostics;
#if !VSM_LIGHT_GRID_PROJECTION
        uint localJobCount = diagContexts[0].localJobCount;
        vsmProjectionGridAdd(diagnostics, kVSMGridWaveLocalJobs, WaveIsFirstLane() ? localJobCount : 0u);
        vsmProjectionGridAdd(diagnostics, kVSMGridProjectedLaneJobs, localJobCount);
        vsmProjectionGridAdd(diagnostics, kVSMGridPossibleLaneJobs, localJobCount);
#endif
        vsmProjectionGridAdd(diagnostics, kVSMGridReceiverCenterLoads, 1u);
        vsmProjectionGridAdd(diagnostics, kVSMGridReceiverNormalBuilds, uint(receiver.hasNormal));
        vsmProjectionGridAdd(diagnostics, kVSMGridReceiverNormalUses, receiver.normalUses);
    }
#endif
}
#endif
