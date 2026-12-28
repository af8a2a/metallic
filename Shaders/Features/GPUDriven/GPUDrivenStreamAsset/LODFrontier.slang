#language slang 2026
implementing GPUDrivenStreamAsset;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;

// =============================================================================
// 1. BVH Node Layout, Telemetry Constants, and Cached Demand Metric
// =============================================================================

// MeshletLODBVHNode: 10 metric/topology words + 6 refinement demand AABB words.
// Preorder leaves cover descending group IDs; escape links preserve parent-first
// evaluation without a stack/queue limit.
static const uint kStreamLodBvhNodeWords = 16u;
static const uint kStreamLodBvhErrorWord = 4u;
static const uint kStreamLodBvhLevelWord = 5u;
static const uint kStreamLodBvhFlagsWord = 6u;
static const uint kStreamLodBvhEscapeWord = 7u;
static const uint kStreamLodBvhGroupOffsetWord = 8u;
static const uint kStreamLodBvhGroupCountWord = 9u;
static const uint kStreamLodBvhDemandMinXWord = 10u;
static const uint kStreamLodBvhDemandMaxXWord = 13u;

// Demand statistics buffer counters used by LOD transition telemetry.
static const uint kLODTelemetryDemandedWord = 19u;
static const uint kLODTelemetryOwnBlockedWord = 20u;
static const uint kLODTelemetryDepBlockedWord = 21u;
static const uint kLODTelemetryCatchupWord = 22u;
static const uint kLODTelemetryCatchupSelectedWord = 23u;
static const uint kLODTelemetryThresholdSelectedWord = 25u;
static const uint kLODTelemetryFirstSelectedWord = 27u;

// Dispatch-invariant camera/frustum parameters shared across BVH & group demand tests.
// Every field reproduces the exact FP arithmetic of CameraCulling / MeshletLODMetric.
struct StreamDemandCameraCache
{
    float4 eye;         // (eye.xyz, zNear)
    float4 direction;   // (forward.xyz, orthoFlag)
    float4 projection;  // (viewportH, tan(fov/2), orthoHeight, pixelError)
    float perspScale;   // projection.x / max(2.0 * projection.y, 1e-6)
    uint manualLevel;

    float3 cullForward;
    float3 cullRight;
    float3 cullUp;
    float orthoHalfWidth;
    float orthoHalfHeight;
    float3 plane0; float planeLen0;
    float3 plane1; float planeLen1;
    float3 plane2; float planeLen2;
    float3 plane3; float planeLen3;
};

StreamDemandCameraCache streamBuildDemandCameraCache(GPUDrivenStreamAssetParams params)
{
    StreamDemandCameraCache cache;
    float3 delta = params.culling.center.xyz - params.culling.eye.xyz;
    float3 forward = dot(delta, delta) > 1e-12 ? normalize(delta) : float3(0.0, 0.0, -1.0);
    cache.eye = float4(params.culling.eye.xyz, params.culling.clipOrtho.x);
    cache.direction = float4(forward, params.culling.upProjection.w);
    cache.projection = float4(params.culling.viewport.z, tan(params.culling.viewport.w * 0.5),
        params.culling.clipOrtho.z, params.lodPixelError);
    cache.perspScale = cache.projection.x / max(2.0 * cache.projection.y, 1e-6);
    cache.manualLevel = streamGpuLodSelectionEnabled(params) ? 0xffffffffu : params.selectedLodLevel;

    cache.cullForward = safeNormalize(params.culling.center.xyz - params.culling.eye.xyz, float3(0.0, 0.0, -1.0));
    cache.cullRight = safeNormalize(cross(cache.cullForward, params.culling.upProjection.xyz), float3(1.0, 0.0, 0.0));
    cache.cullUp = cross(cache.cullRight, cache.cullForward);
    float guard = 1.0 + 2.0 / max(min(params.culling.viewport.y, params.culling.viewport.z), 1.0);
    float ty = tan(params.culling.viewport.w * 0.5) * guard;
    float tx = ty * params.culling.viewport.x;
    cache.orthoHalfHeight = params.culling.clipOrtho.z * 0.5 * guard;
    cache.orthoHalfWidth = cache.orthoHalfHeight * params.culling.viewport.x;
    cache.plane0 = cache.cullForward * tx + cache.cullRight; cache.planeLen0 = length(cache.plane0);
    cache.plane1 = cache.cullForward * tx - cache.cullRight; cache.planeLen1 = length(cache.plane1);
    cache.plane2 = cache.cullForward * ty + cache.cullUp;    cache.planeLen2 = length(cache.plane2);
    cache.plane3 = cache.cullForward * ty - cache.cullUp;    cache.planeLen3 = length(cache.plane3);
    return cache;
}

[ForceInline]
float streamInstanceAffineScale(float4 world0, float4 world1, float4 world2)
{
    float3 a = world0.xyz, b = world1.xyz, c = world2.xyz;
    float ab = abs(dot(a, b)), ac = abs(dot(a, c)), bc = abs(dot(b, c));
    return sqrt(max(dot(a, a) + ab + ac, max(dot(b, b) + ab + bc, dot(c, c) + ac + bc)));
}

[ForceInline]
float streamProjectedErrorCached(float4 sphere, float groupError,
    float3 a, float3 b, float3 c, float3 t, float scale,
    StreamDemandCameraCache cam, float worldBoundsPadding = 0.0)
{
    float error = groupError * scale;
    if (error <= 0.0) { return 0.0; }
    if (cam.direction.w != 0.0) { return error * cam.projection.x / max(cam.projection.z, 1e-6); }
    float3 center = a * sphere.x + b * sphere.y + c * sphere.z + t - cam.eye.xyz;
    float z = dot(center, cam.direction.xyz);
    float radius = sphere.w * scale + error + worldBoundsPadding;
    float minZ = z - radius;
    if (minZ <= cam.eye.w) { return 3.402823466e+38; }
    float radial = sqrt(max(dot(center, center) - z * z, 0.0)) + radius;
    float slope = radial / minZ;
    return error * cam.perspScale / minZ * sqrt(1.0 + slope * slope);
}

[ForceInline]
float streamRayProjectedErrorCached(float4 sphere, float groupError,
    float3 a, float3 b, float3 c, float3 t, float scale,
    StreamDemandCameraCache cam, float worldBoundsPadding = 0.0)
{
    float error = groupError * scale;
    if (error <= 0.0) { return 0.0; }
    if (cam.direction.w != 0.0) { return error * cam.projection.x / max(cam.projection.z, 1e-6); }
    float3 center = a * sphere.x + b * sphere.y + c * sphere.z + t - cam.eye.xyz;
    float distance = length(center) - (sphere.w * scale + error + worldBoundsPadding);
    if (distance <= cam.eye.w) { return 3.402823466e+38; }
    return error * cam.perspScale / distance;
}

[ForceInline]
float streamLodMetricCached(float4 sphere, float error,
    float3 a, float3 b, float3 c, float3 t, float scale,
    StreamDemandCameraCache cam, GPUDrivenStreamAssetParams params,
    bool visible, float padding = 0.0)
{
    if (!streamRayLodEnabled(params)) {
        return streamProjectedErrorCached(sphere, error, a, b, c, t, scale, cam, padding);
    }
    float projected = streamRayProjectedErrorCached(sphere, error, a, b, c, t, scale, cam, padding);
    if (visible && (params.rtLodFlags & kStreamRTLodFlagPreserveRaster) != 0u) {
        projected = max(projected, streamProjectedErrorCached(sphere, error, a, b, c, t, scale, cam, padding));
    }
    return projected;
}

[ForceInline]
bool streamDemandPlaneVisible(float3 delta, float3 a, float3 b, float3 c, float3 extent,
    float padding, float3 normal, float normalLen)
{
    float radius = dot(abs(float3(dot(a, normal), dot(b, normal), dot(c, normal))), extent);
    return dot(delta, normal) + radius + padding * normalLen >= 0.0;
}

bool streamDemandBoundsVisibleCached(float3 low, float3 high,
    float3 a, float3 b, float3 c, float3 t,
    GPUDrivenStreamAssetParams params, StreamDemandCameraCache cam)
{
    if (any(low > high) || !all(isfinite(low)) || !all(isfinite(high))) { return true; }
    float3 center = low * 0.5 + high * 0.5;
    float3 extent = high * 0.5 - low * 0.5;
    float3 delta = a * center.x + b * center.y + c * center.z + t - params.culling.eye.xyz;
    float3 magnitude = abs(a) * (abs(center.x) + extent.x) + abs(b) * (abs(center.y) + extent.y) +
        abs(c) * (abs(center.z) + extent.z) + abs(t) + abs(params.culling.eye.xyz);
    if (!all(isfinite(delta)) || !isfinite(dot(magnitude, float3(1.0, 1.0, 1.0)))) { return true; }

    float padding = dot(magnitude, float3(1.0, 1.0, 1.0)) * (32.0 * 1.1920928955078125e-7);
    float z = dot(delta, cam.cullForward);
    float rz = dot(abs(float3(dot(a, cam.cullForward), dot(b, cam.cullForward), dot(c, cam.cullForward))), extent) + padding;
    if (z + rz < params.culling.clipOrtho.x || z - rz > params.culling.clipOrtho.y) { return false; }

    if (params.culling.upProjection.w != 0.0) {
        float rx = dot(abs(float3(dot(a, cam.cullRight), dot(b, cam.cullRight), dot(c, cam.cullRight))), extent) + padding;
        float ry = dot(abs(float3(dot(a, cam.cullUp), dot(b, cam.cullUp), dot(c, cam.cullUp))), extent) + padding;
        return abs(dot(delta, cam.cullRight)) <= cam.orthoHalfWidth + rx &&
            abs(dot(delta, cam.cullUp)) <= cam.orthoHalfHeight + ry;
    }

    return streamDemandPlaneVisible(delta, a, b, c, extent, padding, cam.plane0, cam.planeLen0) &&
        streamDemandPlaneVisible(delta, a, b, c, extent, padding, cam.plane1, cam.planeLen1) &&
        streamDemandPlaneVisible(delta, a, b, c, extent, padding, cam.plane2, cam.planeLen2) &&
        streamDemandPlaneVisible(delta, a, b, c, extent, padding, cam.plane3, cam.planeLen3);
}

bool streamLodGroupDemandCached(GPUDrivenStreamAssetGroup group,
    float3 a, float3 b, float3 c, float3 t, float instanceScale,
    StreamDemandCameraCache cam, GPUDrivenStreamAssetParams params,
    RWStructuredBuffer<uint> state, uint base, uint groupCount, uint localGroup,
    bool updateHistory = true)
{
    if ((group.flags & kStreamGroupFlagTerminal) != 0u) { return true; }
    if (cam.manualLevel != 0xffffffffu) { return group.lodLevel >= cam.manualLevel; }

    bool rayEnabled = streamRayLodEnabled(params);
    bool visible = !streamGpuLodSelectionEnabled(params) ||
        streamDemandBoundsVisibleCached(
            float3(group.demandMinX, group.demandMinY, group.demandMinZ),
            float3(group.demandMaxX, group.demandMaxY, group.demandMaxZ),
            a, b, c, t, params, cam);
    if (!rayEnabled && !visible) { return false; }

    float threshold = cam.projection.w;
    if (rayEnabled) {
        threshold *= visible ? 1.0 : max(params.rtOffscreenErrorScale, 1.0);
    }
    float4 sphere = float4(group.boundsCenterX, group.boundsCenterY, group.boundsCenterZ, group.boundsRadius);
    float error = streamLodMetricCached(sphere, group.maxQuadricError, a, b, c, t,
        instanceScale, cam, params, visible);
    bool wanted = error > threshold;

    if (rayEnabled) {
        uint history = streamRayLodHistoryBase(base, groupCount);
        uint address = history + 3u + localGroup * 2u;
        if (updateHistory && !wanted &&
            error > threshold * (1.0 - clamp(params.rtLodHysteresis, 0.0, 0.9))) {
            // Explicit > preserves equality and NaN behavior.
            wanted = streamRayLodWasWanted(state, history, address);
        }
        publishStreamRayLodDemand(state, address, wanted, updateHistory, params);
    }
    return wanted;
}

bool streamLodBvhNeedsFineCached(StructuredBuffer<uint> topology, uint offset,
    float3 a, float3 b, float3 c, float3 t, float instanceScale,
    StreamDemandCameraCache cam, GPUDrivenStreamAssetParams params)
{
    if ((topology[offset + kStreamLodBvhFlagsWord] & 1u) != 0u) { return true; }
    if (cam.manualLevel != 0xffffffffu) { return topology[offset + kStreamLodBvhLevelWord] >= cam.manualLevel; }

    float4 sphere = float4(asfloat(topology[offset]), asfloat(topology[offset + 1u]),
        asfloat(topology[offset + 2u]), asfloat(topology[offset + 3u]));
    // Bound affine/view roundoff error across all centers inside this object sphere.
    float worldPadding = 0.0;
    if (cam.direction.w == 0.0) {
        float3 extent = abs(sphere.xyz) + sphere.www;
        float3 magnitude = abs(a) * extent.x + abs(b) * extent.y +
            abs(c) * extent.z + abs(t) + abs(cam.eye.xyz);
        worldPadding = (32.0 * 1.1920928955078125e-7) * (magnitude.x + magnitude.y + magnitude.z);
    }

    float threshold = cam.projection.w * (streamRayLodEnabled(params)
        ? 1.0 - clamp(params.rtLodHysteresis, 0.0, 0.9) : 1.0);
    float pruneThreshold = threshold - max(abs(threshold) * 1e-4, 1e-5);
    float error = asfloat(topology[offset + kStreamLodBvhErrorWord]);
    float upperError;

    if (streamRayLodEnabled(params) && (params.rtLodFlags & kStreamRTLodFlagPreserveRaster) != 0u) {
        upperError = streamLodMetricCached(sphere, error, a, b, c, t, instanceScale,
            cam, params, false, worldPadding);
        float offscreenThreshold = threshold * max(params.rtOffscreenErrorScale, 1.0);
        float offscreenPruneThreshold = offscreenThreshold - max(abs(offscreenThreshold) * 1e-4, 1e-5);
        if (!(upperError < offscreenPruneThreshold)) { return true; }

        float3 low = float3(asfloat(topology[offset + kStreamLodBvhDemandMinXWord]),
            asfloat(topology[offset + kStreamLodBvhDemandMinXWord + 1u]),
            asfloat(topology[offset + kStreamLodBvhDemandMinXWord + 2u]));
        float3 high = float3(asfloat(topology[offset + kStreamLodBvhDemandMaxXWord]),
            asfloat(topology[offset + kStreamLodBvhDemandMaxXWord + 1u]),
            asfloat(topology[offset + kStreamLodBvhDemandMaxXWord + 2u]));
        if (streamDemandBoundsVisibleCached(low, high, a, b, c, t, params, cam)) {
            upperError = max(upperError, streamProjectedErrorCached(sphere, error,
                a, b, c, t, instanceScale, cam, worldPadding));
        } else {
            pruneThreshold = offscreenPruneThreshold;
        }
    } else {
        upperError = streamLodMetricCached(sphere, error, a, b, c, t, instanceScale,
            cam, params, true, worldPadding);
    }
    return !(upperError < pruneThreshold);
}

// Legacy uncached entry retained for callers that pass an explicit forecast/manual camera.
bool streamLodBvhNeedsFine(StructuredBuffer<uint> topology, uint offset,
    GPUDrivenStreamAssetInstance instance, float4 eye, float4 forward,
    float4 projection, uint manualLevel, GPUDrivenStreamAssetParams params)
{
    if ((topology[offset + kStreamLodBvhFlagsWord] & 1u) != 0u) { return true; }
    if (manualLevel != 0xffffffffu) { return topology[offset + kStreamLodBvhLevelWord] >= manualLevel; }

    float4 sphere = float4(asfloat(topology[offset]), asfloat(topology[offset + 1u]),
        asfloat(topology[offset + 2u]), asfloat(topology[offset + 3u]));
    float worldPadding = 0.0;
    if (forward.w == 0.0) {
        float3 extent = abs(sphere.xyz) + sphere.www;
        float3 magnitude = abs(instance.world0.xyz) * extent.x + abs(instance.world1.xyz) * extent.y +
            abs(instance.world2.xyz) * extent.z + abs(instance.world3.xyz) + abs(eye.xyz);
        worldPadding = (32.0 * 1.1920928955078125e-7) * (magnitude.x + magnitude.y + magnitude.z);
    }
    float threshold = projection.w * (streamRayLodEnabled(params)
        ? 1.0 - clamp(params.rtLodHysteresis, 0.0, 0.9) : 1.0);
    float pruneThreshold = threshold - max(abs(threshold) * 1e-4, 1e-5);
    float error = asfloat(topology[offset + kStreamLodBvhErrorWord]);
    float upperError;
    if (streamRayLodEnabled(params) && (params.rtLodFlags & kStreamRTLodFlagPreserveRaster) != 0u) {
        upperError = streamLodMetric(sphere, error, instance, eye, forward, projection, params, false, worldPadding);
        float offscreenThreshold = threshold * max(params.rtOffscreenErrorScale, 1.0);
        float offscreenPruneThreshold = offscreenThreshold - max(abs(offscreenThreshold) * 1e-4, 1e-5);
        if (!(upperError < offscreenPruneThreshold)) { return true; }
        float3 low = float3(asfloat(topology[offset + kStreamLodBvhDemandMinXWord]),
            asfloat(topology[offset + kStreamLodBvhDemandMinXWord + 1u]),
            asfloat(topology[offset + kStreamLodBvhDemandMinXWord + 2u]));
        float3 high = float3(asfloat(topology[offset + kStreamLodBvhDemandMaxXWord]),
            asfloat(topology[offset + kStreamLodBvhDemandMaxXWord + 1u]),
            asfloat(topology[offset + kStreamLodBvhDemandMaxXWord + 2u]));
        if (streamDemandBoundsVisible(low, high, instance, params)) {
            upperError = max(upperError, meshletLodProjectedError(sphere, error,
                instance.world0, instance.world1, instance.world2, instance.world3,
                eye, forward, projection, worldPadding));
        } else {
            pruneThreshold = offscreenPruneThreshold;
        }
    } else {
        upperError = streamLodMetric(sphere, error, instance, eye, forward, projection, params, true, worldPadding);
    }
    return !(upperError < pruneThreshold);
}

// =============================================================================
// 2. LOD Transition Telemetry
// =============================================================================

// Optional telemetry follows sparse IDs and any RT demand history: two words
// per group and one full-width auto-visible frame stamp per instance.
uint streamLodHistoryBase(uint base, uint groupCount, GPUDrivenStreamAssetParams params)
{
    return base + groupCount * 3u + 4u + (streamRayLodEnabled(params)
        ? 3u + groupCount * 2u : 0u);
}

bool beginStreamLodTelemetry(RWStructuredBuffer<uint> state, uint base, uint groupCount,
    bool visible, GPUDrivenStreamAssetParams params)
{
    if (!streamLodTransitionTelemetryEnabled(params)) { return false; }
    uint address = streamLodHistoryBase(base, groupCount, params) + groupCount * 2u;
    uint previous = state[address];
    bool eligible = visible && streamGpuLodSelectionEnabled(params) &&
        (params.frameIndex & kLODTelemetryFrameMask) != 0u && params.frameIndex != 0xffffffffu;
    bool continuous = eligible && previous == params.frameIndex;
    state[address] = eligible ? params.frameIndex + 1u : 0u;
    return continuous;
}

void observeStreamLodGroup(RWStructuredBuffer<uint> state, StructuredBuffer<uint> topology,
    GPUDrivenStreamAssetPrimitive primitive, GPUDrivenStreamAssetGroup group, GPUDrivenStreamAssetInstance instance,
    uint base, uint localGroup, bool demanded, bool drawable, bool active,
    bool continuous, GPUDrivenStreamAssetParams params)
{
    if (!streamLodTransitionTelemetryEnabled(params)) { return; }
    uint history = streamLodHistoryBase(base, primitive.groupCount, params);
    uint address = history + localGroup * 2u;
    uint previous = state[address];
    uint tag = params.frameIndex & kLODTelemetryFrameMask;
    bool eligible = streamGpuLodSelectionEnabled(params) && tag != 0u && params.frameIndex != 0xffffffffu;
    bool previousObserved = eligible && (previous >> 6u) == tag - 1u &&
        (previous & kLODObservationEligible) != 0u;
    bool previousDemand = previousObserved && (previous & kLODObservedDemand) != 0u;
    bool previousSelected = previousObserved && (previous & kLODObservedSelected) != 0u;

    bool parentBlocked = false;
    for (uint parent = 0u; parent < group.parentCount; ++parent) {
        uint id = topology[group.parentOffset + parent] - primitive.groupOffset;
        if (state[history + id * 2u + 1u] == params.frameIndex + 1u) {
            parentBlocked = true;
            break;
        }
    }

    bool ownBlocked = demanded && !drawable;
    bool dependencyBlocked = demanded && drawable && parentBlocked;
    bool catchup = eligible && continuous && active && previousDemand &&
        state[address + 1u] == params.frameIndex;

    bool threshold = false;
    if (eligible && continuous && active && !previousDemand &&
        (group.flags & kStreamGroupFlagTerminal) == 0u && !streamRayLodEnabled(params)) {
        // Re-evaluate the actual preceding camera and require its refinement to be visible.
        GPUDrivenStreamAssetParams previousParams = params;
        previousParams.culling = params.previous;
        previousParams.lodPixelError = params.previousLodPixelError;
        float3 previousForward = safeNormalize(previousParams.culling.center.xyz - previousParams.culling.eye.xyz, float3(0.0, 0.0, -1.0));
        bool previouslyFine = meshletLodGroupNeedsFine(
            float4(group.boundsCenterX, group.boundsCenterY, group.boundsCenterZ, group.boundsRadius),
            group.maxQuadricError, group.lodLevel, group.flags,
            instance.world0, instance.world1, instance.world2, instance.world3,
            float4(previousParams.culling.eye.xyz, previousParams.culling.clipOrtho.x),
            float4(previousForward, previousParams.culling.upProjection.w),
            float4(previousParams.culling.viewport.z, tan(previousParams.culling.viewport.w * 0.5),
                previousParams.culling.clipOrtho.z, previousParams.lodPixelError), 0xffffffffu);
        float3 low = float3(group.demandMinX, group.demandMinY, group.demandMinZ);
        float3 high = float3(group.demandMaxX, group.demandMaxY, group.demandMaxZ);
        threshold = !previouslyFine && all(isfinite(low)) && all(isfinite(high)) && all(low <= high) &&
            streamRefinementDemandVisible(group, instance, previousParams);
    }

    state[address] = (tag << 6u) | (eligible ? kLODObservationEligible : 0u) |
        (demanded ? kLODObservedDemand : 0u) | (previousSelected ? kLODPreviouslySelected : 0u) |
        (threshold ? kLODThresholdCandidate : 0u) | (catchup ? kLODCatchupCandidate : 0u);
    if (ownBlocked || dependencyBlocked) { state[address + 1u] = params.frameIndex + 1u; }
    if ((group.flags & kStreamGroupFlagTerminal) == 0u && params.demandStatsBuffer != 0xffffffffu && eligible) {
        RWStructuredBuffer<uint> stats = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.demandStatsBuffer));
        if (demanded) { InterlockedAdd(stats[kLODTelemetryDemandedWord], 1u); }
        if (ownBlocked) { InterlockedAdd(stats[kLODTelemetryOwnBlockedWord], 1u); }
        if (dependencyBlocked) { InterlockedAdd(stats[kLODTelemetryDepBlockedWord], 1u); }
        if (catchup) { InterlockedAdd(stats[kLODTelemetryCatchupWord], 1u); }
    }
}

void selectStreamLodTelemetry(RWStructuredBuffer<uint> state, uint base, uint groupCount,
    uint localGroup, uint mask, bool terminal, bool fallback, GPUDrivenStreamAssetParams params)
{
    if (!streamLodTransitionTelemetryEnabled(params) || terminal || fallback || mask == 0u) { return; }
    uint address = streamLodHistoryBase(base, groupCount, params) + localGroup * 2u;
    uint observation = state[address];
    state[address] = observation | kLODObservedSelected;
    if (params.demandStatsBuffer == 0xffffffffu || (observation & kLODObservationEligible) == 0u) { return; }
    uint counter = (observation & kLODCatchupCandidate) != 0u ? kLODTelemetryCatchupSelectedWord :
        (observation & kLODThresholdCandidate) != 0u ? kLODTelemetryThresholdSelectedWord :
        (observation & kLODPreviouslySelected) == 0u ? kLODTelemetryFirstSelectedWord : 0u;
    if (counter != 0u) {
        RWStructuredBuffer<uint> stats = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(params.demandStatsBuffer));
        InterlockedAdd(stats[counter], 1u);
        InterlockedAdd(stats[counter + 1u], countbits(mask));
    }
}

// =============================================================================
// 3. Serial Legacy / Oracle Frontier Evaluation (BVH & Brute-Force)
// =============================================================================

[ForceInline]
bool evaluateSerialLodGroup(
    GPUDrivenStreamAssetInstance instance,
    GPUDrivenStreamAssetPrimitive primitive,
    float instanceScale,
    StreamDemandCameraCache cam,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<uint> topology,
    RWStructuredBuffer<uint> state,
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<uint> requests,
    GPUDrivenStreamAssetParams params,
    uint base,
    uint localGroup,
    bool telemetryContinuous,
    inout bool rootsReady,
    inout uint rootCount)
{
    GPUDrivenStreamAssetGroup group = groups[primitive.groupOffset + localGroup];
    bool terminal = (group.flags & kStreamGroupFlagTerminal) != 0u;
    bool parentsActive = true;
    for (uint parent = 0u; parent < group.parentCount; ++parent) {
        uint parentId = topology[group.parentOffset + parent];
        if (state[base + (parentId - primitive.groupOffset) * 2u] == 0u) {
            parentsActive = false;
            break;
        }
    }

    bool demanded = streamLodGroupDemandCached(group,
        instance.world0.xyz, instance.world1.xyz, instance.world2.xyz, instance.world3.xyz,
        instanceScale, cam, params, state, base, primitive.groupCount, localGroup);
    if (demanded) {
        GPUDrivenStreamAssetPageTableEntry pageEntry = pageTable[group.pageIndex];
        if (streamPageAvailable(streamPageState(pageEntry))) {
            if (pageEntry.lastRequestFrame < params.frameIndex) {
                markStreamPageDemand(pageTable, params, group.pageIndex);
            }
        } else if (pageEntry.lastRequestFrame != params.frameIndex) {
            requestStreamPageLoad(pageTable, requests, params, group.pageIndex);
        }
    }

    bool drawable = groupPageDrawable(pageTable, params, group);
    bool active = parentsActive && demanded && drawable;
    observeStreamLodGroup(state, topology, primitive, group, instance, base, localGroup,
        demanded, drawable, active, telemetryContinuous, params);

    if (terminal) {
        rootsReady = rootsReady && drawable;
        ++rootCount;
    }
    return active;
}

[ForceInline]
uint computeSerialGroupClusterMask(StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<uint> topology, RWStructuredBuffer<uint> state,
    uint groupOffset, uint base, uint localGroup)
{
    uint groupIndex = groupOffset + localGroup;
    uint clusterCount = groups[groupIndex].clusterCount;
    uint refinedOffset = groups[groupIndex].clusterRefinedOffset;
    uint mask = 0u;
    for (uint cluster = 0u; cluster < clusterCount; ++cluster) {
        uint refined = topology[refinedOffset + cluster];
        if (refined == kInvalidClusterIndex || state[base + (refined - groupOffset) * 2u] == 0u) {
            mask |= 1u << cluster;
        }
    }
    return mask;
}

void buildStreamLodBvhFrontier(uint instanceIndex,
    GPUDrivenStreamAssetInstance instance, GPUDrivenStreamAssetPrimitive primitive,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups, StructuredBuffer<uint> topology,
    RWStructuredBuffer<uint> state,
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<uint> requests, GPUDrivenStreamAssetParams params, bool telemetryContinuous)
{
    uint header = instanceIndex * 4u;
    uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
    uint sparse = base + primitive.groupCount * 2u;
    uint previousCount = state[sparse];
    for (uint index = 0u; index < previousCount; ++index) {
        uint localGroup = state[sparse + 4u + index];
        state[base + localGroup * 2u] = 0u;
        state[base + localGroup * 2u + 1u] = 0u;
    }
    state[sparse] = 0u;
    state[sparse + 1u] = 0u;
    state[sparse + 2u] = 0u;
    state[sparse + 3u] = 0u;
    if (instance.visible == 0u) { return; }

    StreamDemandCameraCache cam = streamBuildDemandCameraCache(params);
    float instanceScale = streamInstanceAffineScale(instance.world0, instance.world1, instance.world2);
    uint activeCount = 0u, rootCount = 0u, visitedNodes = 0u, testedGroups = 0u;
    bool rootsReady = true;

    for (uint nodeIndex = 0u; nodeIndex < primitive.lodBvhNodeCount;) {
        uint offset = primitive.lodBvhOffset + nodeIndex * kStreamLodBvhNodeWords;
        ++visitedNodes;
        if (!streamLodBvhNeedsFineCached(topology, offset,
                instance.world0.xyz, instance.world1.xyz, instance.world2.xyz, instance.world3.xyz,
                instanceScale, cam, params)) {
            nodeIndex = topology[offset + kStreamLodBvhEscapeWord];
            continue;
        }
        uint firstGroup = topology[offset + kStreamLodBvhGroupOffsetWord];
        uint groupCount = topology[offset + kStreamLodBvhGroupCountWord];
        for (uint remaining = groupCount; remaining != 0u; --remaining) {
            uint localGroup = firstGroup + remaining - 1u;
            ++testedGroups;
            if (evaluateSerialLodGroup(instance, primitive, instanceScale, cam,
                    groups, topology, state, pageTable, requests, params,
                    base, localGroup, telemetryContinuous, rootsReady, rootCount)) {
                state[base + localGroup * 2u] = 1u;
                state[sparse + 4u + activeCount++] = localGroup;
            }
        }
        ++nodeIndex;
    }

    // Keep ALL active IDs (including replaced ancestors) so sparse clearing never leaves stale flags.
    state[sparse] = activeCount;
    state[sparse + 1u] = visitedNodes;
    state[sparse + 2u] = testedGroups;

    uint selectedCount = 0u;
    if (rootsReady) {
        for (uint remaining = activeCount; remaining != 0u; --remaining) {
            uint localGroup = state[sparse + 4u + remaining - 1u];
            uint mask = computeSerialGroupClusterMask(groups, topology, state,
                primitive.groupOffset, base, localGroup);
            state[base + localGroup * 2u + 1u] = mask;
            selectedCount += mask != 0u ? 1u : 0u;
        }
    }
    state[header] = selectedCount;
    state[header + 2u] = rootsReady ? rootCount : 0u;
    state[header + 3u] = rootsReady ? 1u : 0u;
}

// Per-instance LOD state: 4 header words (count, prefix, roots, ready) followed by
// compact per-instance pairs (active flag, selected cluster mask).
void buildStreamLodFrontier(
    uint instanceIndex,
    StructuredBuffer<GPUDrivenStreamAssetInstance> instances,
    StructuredBuffer<GPUDrivenStreamAssetPrimitive> primitives,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<uint> topology,
    RWStructuredBuffer<uint> state,
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<uint> requests,
    GPUDrivenStreamAssetParams params,
    GPUDrivenStreamAssetPush push)
{
    uint header = instanceIndex * 4u;
    state[header] = 0u;
    state[header + 1u] = 0u;
    state[header + 2u] = 0u;
    state[header + 3u] = 0u;

    GPUDrivenStreamAssetInstance instance = instances[instanceIndex];
    if (instance.primitiveIndex >= params.scenePrimitiveCount) { return; }
    GPUDrivenStreamAssetPrimitive primitive = primitives[instance.primitiveIndex];

    if (instance.visible != 0u && streamGpuLodSelectionEnabled(params) &&
        !streamRayLodEnabled(params) && push.rasterBindingsBuffer != 0xffffffffu) {
        StructuredBuffer<GPUDrivenStreamAssetRasterBindings> bindings =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetRasterBindings>>(push.rasterBindingsBuffer));
        if ((bindings[0].cullingFlags & kCullInstanceFrustum) != 0u &&
            !streamSphereInsideFrustum(instance.boundsCenterRadius.xyz,
                max(instance.boundsCenterRadius.w, 0.000001) + bindings[0].displacementBound,
                currentStreamCamera(params))) {
            instance.visible = 0u;
        }
    }

    uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
    if (base == 0xffffffffu) { return; }

    prepareStreamRayLodHistory(state, base, primitive.groupCount, instance.visible != 0u, params);
    bool telemetryContinuous = beginStreamLodTelemetry(state, base, primitive.groupCount,
        instance.visible != 0u, params);

    if (primitive.lodBvhNodeCount != 0u) {
        buildStreamLodBvhFrontier(instanceIndex, instance, primitive, groups,
            topology, state, pageTable, requests, params, telemetryContinuous);
        return;
    }

    // Metadata-free fixtures retain the brute-force traversal as an oracle.
    if (instance.visible == 0u) { return; }

    StreamDemandCameraCache cam = streamBuildDemandCameraCache(params);
    float instanceScale = streamInstanceAffineScale(instance.world0, instance.world1, instance.world2);
    bool rootsReady = true;
    uint rootCount = 0u;

    // Asset validation guarantees refined < owner; reverse order visits parents first.
    for (uint remaining = primitive.groupCount; remaining != 0u; --remaining) {
        uint localGroup = remaining - 1u;
        bool active = evaluateSerialLodGroup(instance, primitive, instanceScale, cam,
            groups, topology, state, pageTable, requests, params,
            base, localGroup, telemetryContinuous, rootsReady, rootCount);
        state[base + localGroup * 2u] = active ? 1u : 0u;
        state[base + localGroup * 2u + 1u] = 0u;
    }

    uint selectedCount = 0u;
    if (rootsReady) {
        for (uint localGroup = 0u; localGroup < primitive.groupCount; ++localGroup) {
            uint mask = state[base + localGroup * 2u] != 0u
                ? computeSerialGroupClusterMask(groups, topology, state, primitive.groupOffset, base, localGroup)
                : 0u;
            state[base + localGroup * 2u + 1u] = mask;
            selectedCount += mask != 0u ? 1u : 0u;
        }
    }
    state[header] = selectedCount;
    state[header + 2u] = rootsReady ? rootCount : 0u;
    state[header + 3u] = rootsReady ? 1u : 0u;
}

// =============================================================================
// 4. Saturating Workgroup Prefix Scan & Active-Group Budgeting
// =============================================================================

// Retained public because BLASInput.slang reads g_StreamLodPrefix[63] after scanStreamLodCounts.
public groupshared uint2 g_StreamLodPrefix[64];

[ForceInline]
uint2 saturatingAddUint2(uint2 a, uint2 b, uint limit)
{
    return a + min(b, limit - a);
}

// Wave-accelerated saturating exclusive scan across 64 lanes.
// Wave64+: single-wave register scan (0 workgroup barriers).
// Wave32/smaller: in-wave register scan + 2-barrier cross-wave reduction (vs 13 barriers).
// Publishes the saturating workgroup total in both `total` and `g_StreamLodPrefix[63]` (on lane 63).
uint2 scanStreamLodCountsWithTotal(uint2 value, uint lane, uint limit, out uint2 total)
{
    uint waveSize = WaveGetLaneCount();
    uint waveLane = WaveGetLaneIndex();
    uint2 inclusive = min(value, limit);

    for (uint stride = 1u; stride < min(waveSize, 64u); stride <<= 1u) {
        uint2 prev = WaveReadLaneAt(inclusive, waveLane >= stride ? waveLane - stride : 0u);
        if (waveLane >= stride) { inclusive = saturatingAddUint2(inclusive, prev, limit); }
    }
    uint2 shifted = WaveReadLaneAt(inclusive, waveLane > 0u ? waveLane - 1u : 0u);
    uint2 exclusiveInWave = waveLane > 0u ? shifted : uint2(0u);

    if (waveSize >= 64u) {
        total = WaveReadLaneAt(inclusive, 63u);
        if (lane == 63u) { g_StreamLodPrefix[63] = total; }
        return exclusiveInWave;
    }

    uint wave = lane / waveSize;
    uint waves = (64u + waveSize - 1u) / waveSize;
    if (waveLane == waveSize - 1u || lane == 63u) { g_StreamLodPrefix[wave] = inclusive; }
    GroupMemoryBarrierWithGroupSync();

    uint2 waveOffset = uint2(0u);
    total = uint2(0u);
    for (uint w = 0u; w < waves; ++w) {
        uint2 wSum = g_StreamLodPrefix[w];
        if (w < wave) { waveOffset = saturatingAddUint2(waveOffset, wSum, limit); }
        total = saturatingAddUint2(total, wSum, limit);
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane == 63u) { g_StreamLodPrefix[63] = total; }
    return saturatingAddUint2(waveOffset, exclusiveInWave, limit);
}

uint2 scanStreamLodCounts(uint2 value, uint lane, uint limit)
{
    uint2 total;
    return scanStreamLodCountsWithTotal(value, lane, limit, total);
}

void prefixStreamLodFrontier(
    RWStructuredBuffer<uint> state,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader> activeHeader,
    GPUDrivenStreamAssetParams params, uint lane)
{
    uint perLane = (params.sceneInstanceCount + 63u) / 64u;
    uint first = min(lane * perLane, params.sceneInstanceCount);
    uint end = min(first + perLane, params.sceneInstanceCount);
    uint limit = params.activeGroupCount + 1u;

    uint2 total = uint2(0u);
    for (uint i = first; i < end; ++i) {
        uint selected = state[i * 4u];
        uint baseline = min(selected, state[i * 4u + 2u]);
        total = saturatingAddUint2(total, uint2(selected, baseline), limit);
    }

    uint2 finalAll;
    uint2 before = scanStreamLodCountsWithTotal(total, lane, limit, finalAll);
    bool overflow = finalAll.x > params.activeGroupCount;
    bool invalidCapacity = finalAll.y > params.activeGroupCount;

    if (overflow && !invalidCapacity) {
        // Reserve complete terminal coverage for every instance, then spend
        // remaining slots in stable instance order (keeping cheaper detail cuts).
        uint extra = 0u;
        for (uint i = first; i < end; ++i) {
            uint selected = state[i * 4u];
            uint baseline = min(selected, state[i * 4u + 2u]);
            extra += min(selected - baseline, limit - extra);
        }
        uint2 ignoredTotal;
        uint used = scanStreamLodCountsWithTotal(uint2(extra, 0u), lane, limit, ignoredTotal).x;
        uint spare = params.activeGroupCount - finalAll.y;

        total = uint2(0u);
        for (uint i = first; i < end; ++i) {
            uint header = i * 4u;
            uint selected = state[header];
            uint baseline = min(selected, state[header + 2u]);
            uint cost = selected - baseline;
            bool keepDetail = cost == 0u || (used <= spare && cost <= spare - used);
            used += min(cost, limit - used);
            // bit 0: complete roots ready; bit 1: emit the terminal cut.
            if (!keepDetail) { state[header + 3u] |= 2u; }
            total.x += keepDetail ? selected : baseline;
            total.y += !keepDetail ? 1u : 0u;
        }
        before = scanStreamLodCountsWithTotal(total, lane, limit, finalAll);
    }

    uint prefix = before.x;
    for (uint i = first; i < end; ++i) {
        uint header = i * 4u;
        state[header + 1u] = prefix;
        prefix += (state[header + 3u] & 2u) != 0u ? state[header + 2u] : state[header];
    }

    if (lane == 63u) {
        activeHeader[0].activeGroupCount = invalidCapacity ? 0u : finalAll.x;
        activeHeader[0].overflowCount = invalidCapacity ? 2u : (overflow ? 1u : 0u);
        activeHeader[0].padding0 = overflow ? 1u : 0u;
        activeHeader[0].padding1 = invalidCapacity ? 1u : 0u;
        activeHeader[0].padding2 = overflow && !invalidCapacity ? finalAll.y : 0u;
    }
}

// =============================================================================
// 5. Serial Active-Group Emission (Legacy / Metadata-Free Primitives)
// =============================================================================

void emitStreamLodFrontier(
    uint instanceIndex,
    StructuredBuffer<GPUDrivenStreamAssetInstance> instances,
    StructuredBuffer<GPUDrivenStreamAssetPrimitive> primitives,
    StructuredBuffer<GPUDrivenStreamAssetGroup> groups,
    StructuredBuffer<uint> topology,
    RWStructuredBuffer<uint> state,
    RWStructuredBuffer<GPUDrivenStreamAssetPageTableEntry> pageTable,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveGroup> activeGroups,
    RWStructuredBuffer<GPUDrivenStreamAssetActiveHeader> activeHeader,
    GPUDrivenStreamAssetParams params)
{
    uint header = instanceIndex * 4u;
    uint readyFlags = state[header + 3u];
    if (readyFlags == 0u || activeHeader[0].padding1 != 0u) { return; }

    GPUDrivenStreamAssetInstance instance = instances[instanceIndex];
    GPUDrivenStreamAssetPrimitive primitive = primitives[instance.primitiveIndex];
    uint base = topology[params.lodInstanceOffsetsOffset + instanceIndex];
    uint outputIndex = state[header + 1u];
    bool fallback = (readyFlags & 2u) != 0u;
    bool sparseTraversal = primitive.lodBvhNodeCount != 0u;
    uint sparse = base + primitive.groupCount * 2u;
    uint groupCount = sparseTraversal ? state[sparse] : primitive.groupCount;
    bool telemetryEnabled = streamLodTransitionTelemetryEnabled(params);

    for (uint index = 0u; index < groupCount; ++index) {
        uint localGroup = sparseTraversal ? state[sparse + 4u + groupCount - 1u - index] : index;
        uint groupIndex = primitive.groupOffset + localGroup;
        uint mask = 0u;
        if (fallback) {
            if ((groups[groupIndex].flags & kStreamGroupFlagTerminal) != 0u) {
                uint clusterCount = groups[groupIndex].clusterCount;
                mask = clusterCount == 32u ? 0xffffffffu : (1u << clusterCount) - 1u;
            }
        } else {
            mask = state[base + localGroup * 2u + 1u];
        }
        if (mask == 0u) { continue; }

        uint pageIndex = groups[groupIndex].pageIndex;
        uint clusterCount = groups[groupIndex].clusterCount;
        uint sourcePrimitive = groups[groupIndex].primitiveIndex;
        uint lodLevel = groups[groupIndex].lodLevel;
        if (telemetryEnabled) {
            bool isTerminal = (groups[groupIndex].flags & kStreamGroupFlagTerminal) != 0u;
            selectStreamLodTelemetry(state, base, primitive.groupCount, localGroup, mask,
                isTerminal, fallback, params);
        }

        GPUDrivenStreamAssetActiveGroup group;
        group.pageDeviceOffsetBytes = streamPageDeviceOffset(pageTable[pageIndex]);
        group.pageIndex = pageIndex;
        group.clusterCount = clusterCount;
        group.primitiveIndex = sourcePrimitive;
        group.lodLevel = lodLevel;
        group.materialIndex = instance.materialIndex;
        group.clusterSelectionMask = mask;
        group.flags = kActiveGroupResident;
        group.instanceIndex = instanceIndex;
        group.gpuSceneInstanceIndex = instance.gpuSceneInstanceIndex;
        group.padding1 = 0u;
        group.padding2 = 0u;
        group.world0 = instance.world0;
        group.world1 = instance.world1;
        group.world2 = instance.world2;
        group.world3 = instance.world3;
        activeGroups[outputIndex++] = group;
    }
}
