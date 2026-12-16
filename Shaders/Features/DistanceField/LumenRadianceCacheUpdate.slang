module LumenRadianceCacheUpdate;

import ShaderCore;
import ParameterRoot;
import LumenAdaptiveProbes;
import LumenRadianceCache;

using Metallic;
using Metallic.Lumen;

struct LumenRadianceCacheUpdateParams
{
    ResourceHandle<Texture2D<float4>> position;
    ResourceHandle<StructuredBuffer<uint2>> screenProbePositions;
    ResourceHandle<StructuredBuffer<LumenRadianceCacheClipmap>> clipmaps;
    ResourceHandle<StructuredBuffer<LumenRadianceCacheClipmap>> previousClipmaps;
    ResourceHandle<RWStructuredBuffer<uint>> indirection;
    ResourceHandle<StructuredBuffer<uint2>> previousAllocatedProbeData;
    ResourceHandle<RWStructuredBuffer<uint2>> allocatedProbeData;
    ResourceHandle<RWStructuredBuffer<uint>> freeList;
    ResourceHandle<RWStructuredBuffer<uint2>> probeFrames;
    ResourceHandle<RWStructuredBuffer<uint>> updateState;
    ResourceHandle<RWStructuredBuffer<float4>> traceData;
    ResourceHandle<RWStructuredBuffer<uint>> indirectArgs;
    uint gridResolution;
    uint clipmapCount;
    uint maxProbes;
    uint screenProbeCount;
    uint frameNumber;
    uint historyValid;
    uint probeTraceBudget;
    uint probeResolution;
    float3 cameraPosition;
    uint historyFirstFrame;
    uint maxProbesToTrace;
    uint tempProbeCapacity;
    uint filterBatchCount;
    ResourceHandle<RWStructuredBuffer<uint>> updateStatistics;
};

struct LumenCompactRadianceCacheMarkParams
{
    LumenRadianceCacheUpdateParams update;
    ResourceHandle<StructuredBuffer<uint>> adaptiveCount;
    uint uniformCount;
};

struct LumenRadianceCachePriorityParams
{
    ResourceHandle<RWStructuredBuffer<uint>> updateState;
    ResourceHandle<RWStructuredBuffer<uint>> indirectArgs;
    uint probeTraceBudget;
    uint globalLightingChanged;
    uint maxProbes;
};

struct LumenExtraRadianceCacheMarkParams
{
    ResourceHandle<Texture2D<float4>> extraPosition;
    ResourceHandle<StructuredBuffer<LumenRadianceCacheClipmap>> clipmaps;
    ResourceHandle<RWStructuredBuffer<uint>> indirection;
    ResourceHandle<RWStructuredBuffer<uint>> updateState;
    uint width;
    uint height;
    uint gridResolution;
    uint clipmapCount;
};

struct LumenTranslucencyRadianceCacheMarkParams
{
    ViewCameraConstants camera;
    float3 frameJitter;
    uint clipmapBias;
    ResourceHandle<Texture2D<float4>> position;
    ResourceHandle<Texture2D<float>> visibleDepth;
    ResourceHandle<StructuredBuffer<float4>> gridBuffer;
    ResourceHandle<StructuredBuffer<LumenRadianceCacheClipmap>> clipmaps;
    ResourceHandle<RWStructuredBuffer<uint>> indirection;
    ResourceHandle<RWStructuredBuffer<uint>> updateState;
    uint gridWidth;
    uint gridHeight;
    uint maxSlices;
    uint tileSize;
    uint gridResolution;
    uint clipmapCount;
};

// Compact buffer adaptation of the UE 5.7.4 allocator, update and histogram buffers.
static const uint kProbeAllocator = 0u;
static const uint kFreeListCount = 1u;
static const uint kTraceProbeCount = 2u;
static const uint kMaxUpdateBucket = 3u;
static const uint kLastBucketBudget = 4u;
static const uint kSelectedTraceCost = 5u;
static const uint kSelectedLastBucketCost = 6u;
static const uint kMinNewTraceCost = 7u;
static const uint kPriorityHistogram = 8u;
static const uint kPriorityHistogramSize = 16u;
static const uint kMarkedProbes = 24u;
static const uint kReusedMarkedProbes = 25u;
static const uint kAllocatedProbes = 26u;
static const uint kEvictedProbes = 27u;
static const uint kOverflowProbes = 28u;
static const uint kEffectivePriorityBudget = 30u;
static const uint kGlobalLightingChange = 31u;
static const uint kUpdateStateCount = 34u;

// UE6 LumenRadianceCacheUpdate.ush and LumenRadianceCache.cpp defaults.
static const uint kNeverTraced = 0u;
static const uint kDownsampledTraceCost = 1u;
static const uint kNormalTraceCost = 4u;
static const uint kKeepCachedProbesFrames = 8u;
static const float kDownsampleDistanceSq = 40.0f * 40.0f;
static const uint kGenerateTilesDispatchOffset = 0u;
static const uint kAllocatedProbeDispatchOffset = 3u;
static const uint kFilterDispatchOffset = 9u;

uint cacheGridCellCount(LumenRadianceCacheUpdateParams params)
{
    return params.gridResolution * params.gridResolution * params.gridResolution * params.clipmapCount;
}

uint3 cacheCellForAddress(uint address, LumenRadianceCacheUpdateParams params, out uint clipmapIndex)
{
    uint packedWidth = params.gridResolution * params.clipmapCount;
    uint packedX = address % packedWidth;
    clipmapIndex = packedX / params.gridResolution;
    return uint3(packedX % params.gridResolution, address / packedWidth % params.gridResolution,
        address / packedWidth / params.gridResolution);
}

bool cacheCellInBounds(int3 cell, uint gridResolution)
{
    return all(cell >= 0) && all(cell < int(gridResolution));
}

uint getProbeTraceCost(float3 cameraPosition, float3 probeWorldPosition)
{
    // UE6 LumenRadianceCacheUpdate.ush GetProbeTraceCost (Level 0 downsampled or Level 1 normal).
    float3 toCamera = cameraPosition - probeWorldPosition;
    float distanceFromCameraSq = dot(toCamera, toCamera);
    return distanceFromCameraSq >= kDownsampleDistanceSq ? kDownsampledTraceCost : kNormalTraceCost;
}

uint priorityBucketIndex(uint lastTracedFrame, uint lastUsedFrame, uint clipmapIndex)
{
    uint bucketIndex = 0u;
    if (lastTracedFrame != kNeverTraced) {
        uint framesBetweenTracedAndUsed = lastUsedFrame > lastTracedFrame ? lastUsedFrame - lastTracedFrame : 1u;
        float updateImportance = float(framesBetweenTracedAndUsed) / (float(clipmapIndex) + 1.0f);
        bucketIndex = uint(float(kPriorityHistogramSize - 1u) -
            clamp(log2(updateImportance), 0.0f, float(kPriorityHistogramSize - 2u)));
    }
    return bucketIndex;
}

// UE6 ClearProbeIndirectionCS (full 3D cold-start/reset) + ClearRadianceCacheUpdateResourcesCS.
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenClearRadianceCacheUpdateMain(uint3 thread : SV_DispatchThreadID)
{
    LumenRadianceCacheUpdateParams params = getParameters<LumenRadianceCacheUpdateParams>();
    uint index = thread.x;
    if (index < cacheGridCellCount(params)) {
        resolveUniform(params.indirection)[index] = kLumenRadianceInvalidProbe;
    }
    if (index < params.maxProbes) {
        resolveUniform(params.allocatedProbeData)[index] = uint2(0u);
    }
    if (index < kUpdateStateCount) {
        resolveUniform(params.updateState)[index] = 0u;
    }
}

// UE6 ClearProbeIndirectionCS (CLEAR_VALID_ONLY=1): sparse 1D clear of only previously allocated cells.
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenClearValidIndirectionMain(uint3 thread : SV_DispatchThreadID)
{
    LumenRadianceCacheUpdateParams params = getParameters<LumenRadianceCacheUpdateParams>();
    uint probeIndex = thread.x;
    uint allocatedProbes = min(resolveUniform(params.updateState)[kProbeAllocator], params.maxProbes);
    if (probeIndex >= allocatedProbes) {
        return;
    }
    LumenAllocatedProbeData probeData = decodeLumenAllocatedProbeData(
        resolveUniform(params.previousAllocatedProbeData)[probeIndex]);
    if (probeData.valid) {
        uint address = lumenRadianceIndirectionAddress(probeData.probeCoord, probeData.clipmapIndex,
            params.gridResolution, params.clipmapCount);
        resolveUniform(params.indirection)[address] = kLumenRadianceInvalidProbe;
    }
}

// UE6 ClearRadianceCacheUpdateResourcesCS + clear current temporal allocatedProbeData slot.
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenClearRadianceCacheStateMain(uint3 thread : SV_DispatchThreadID)
{
    LumenRadianceCacheUpdateParams params = getParameters<LumenRadianceCacheUpdateParams>();
    uint index = thread.x;
    if (index < params.maxProbes) {
        resolveUniform(params.allocatedProbeData)[index] = uint2(0u);
    }
    if (index >= kTraceProbeCount && index < kUpdateStateCount) {
        resolveUniform(params.updateState)[index] = 0u;
    }
}

void markRadianceCacheWorldPositionInClipmap(float3 worldPosition, uint clipmapIndex,
    StructuredBuffer<LumenRadianceCacheClipmap> clipmaps, RWStructuredBuffer<uint> indirection,
    RWStructuredBuffer<uint> state, uint gridResolution, uint clipmapCount)
{
    if (clipmapIndex >= clipmapCount) {
        return;
    }
    float3 probeCoord = lumenRadianceProbeCoordFloat(worldPosition, clipmaps[clipmapIndex]);
    int3 bottomCorner = int3(floor(probeCoord - 0.5f));
    [unroll]
    for (uint corner = 0u; corner < 8u; ++corner) {
        int3 cell = bottomCorner + int3(corner >> 2u, (corner >> 1u) & 1u, corner & 1u);
        if (cacheCellInBounds(cell, gridResolution)) {
            uint address = lumenRadianceIndirectionAddress(uint3(cell), clipmapIndex, gridResolution, clipmapCount);
            if (indirection[address] == kLumenRadianceInvalidProbe) {
                uint old;
                InterlockedExchange(indirection[address], kLumenRadianceUsedProbe, old);
                if (old == kLumenRadianceInvalidProbe) {
                    InterlockedAdd(state[kMarkedProbes], 1u);
                }
            }
        }
    }
}

void markRadianceCacheWorldPosition(float3 worldPosition, StructuredBuffer<LumenRadianceCacheClipmap> clipmaps,
    RWStructuredBuffer<uint> indirection, RWStructuredBuffer<uint> state, uint gridResolution, uint clipmapCount)
{
    uint clipmapIndex = lumenRadianceClipmapForPosition(worldPosition, clipmaps, 0.0f);
    markRadianceCacheWorldPositionInClipmap(worldPosition, clipmapIndex, clipmaps, indirection, state,
        gridResolution, clipmapCount);
}

// UE MarkRadianceProbesUsedByScreenProbesCS, with world meters from the Deferred receiver texture.
void markRadianceCacheProbe(LumenRadianceCacheUpdateParams params, uint index)
{
    uint2 pixel = resolveUniform(params.screenProbePositions)[index];
    if (pixel.x == kLumenInvalidProbe) {
        return;
    }
    float4 receiver = resolveUniform(params.position).Load(int3(pixel, 0));
    if (receiver.w <= 0.0f) {
        return;
    }
    markRadianceCacheWorldPosition(receiver.xyz, resolveUniform(params.clipmaps),
        resolveUniform(params.indirection), resolveUniform(params.updateState),
        params.gridResolution, params.clipmapCount);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenMarkExtraRadianceCacheProbesMain(uint3 thread : SV_DispatchThreadID)
{
    LumenExtraRadianceCacheMarkParams params = getParameters<LumenExtraRadianceCacheMarkParams>();
    if (thread.x >= params.width || thread.y >= params.height) {
        return;
    }
    float4 receiver = resolveUniform(params.extraPosition).Load(int3(thread.xy, 0));
    if (receiver.w <= 0.0f) {
        return;
    }
    markRadianceCacheWorldPosition(receiver.xyz, resolveUniform(params.clipmaps),
        resolveUniform(params.indirection), resolveUniform(params.updateState),
        params.gridResolution, params.clipmapCount);
}

// UE6 MarkRadianceProbesUsedByTranslucencyVolumeCS (ShareRadianceCacheWithOpaque + ClipmapBias).
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenMarkTranslucencyVolumeProbesMain(uint3 thread : SV_DispatchThreadID)
{
    LumenTranslucencyRadianceCacheMarkParams params = getParameters<LumenTranslucencyRadianceCacheMarkParams>();
    uint2 cellXY = thread.xy;
    if (cellXY.x >= params.gridWidth || cellXY.y >= params.gridHeight || params.maxSlices == 0u) {
        return;
    }
    float4 gridZ = params.gridBuffer.index != 0xffffffffu
        ? resolveUniform(params.gridBuffer)[0]
        : float4(0.01f, 1.0f, 4.0f, float(params.maxSlices));
    uint activeSlices = min(uint(gridZ.w), params.maxSlices);
    if (activeSlices == 0u || gridZ.x <= 0.0f || gridZ.z <= 0.0f) {
        return;
    }
    float maxVisibleDepthCm = 0.0f;
    if (params.visibleDepth.index != 0xffffffffu) {
        maxVisibleDepthCm = resolveUniform(params.visibleDepth).Load(int3(cellXY, 0));
    } else if (params.position.index != 0xffffffffu) {
        Texture2D<float4> posTex = resolveUniform(params.position);
        uint2 posSize;
        posTex.GetDimensions(posSize.x, posSize.y);
        uint pixelShift = uint(firstbithigh(max(params.tileSize, 1u)));
        uint footprint = 1u << (max(int(pixelShift) - 1, 0) + 2);
        uint2 center = min(uint2((float2(cellXY) + 0.5f) * float(1u << pixelShift)), posSize - 1u);
        uint2 low = (center / footprint) * footprint;
        uint2 high = min(low + footprint, posSize);
        float maxDepthM = 0.0f;
        bool sawSky = false;
        for (uint py = low.y; py < high.y && !sawSky; ++py) {
            for (uint px = low.x; px < high.x; ++px) {
                float d = posTex.Load(int3(px, py, 0)).w;
                if (d <= 0.0f) {
                    sawSky = true;
                    break;
                }
                maxDepthM = max(maxDepthM, d);
            }
        }
        maxVisibleDepthCm = (sawSky ? params.camera.clipOrtho.y : maxDepthM) * 100.0f;
    } else {
        return;
    }
    if (maxVisibleDepthCm <= 0.0f) {
        return;
    }
    // UE6 LumenTranslucencyVolumeLighting.usf:56: disable froxel jitter when ClipmapBias > 0.
    float3 offset = params.clipmapBias == 0u ? params.frameJitter : float3(0.5f, 0.5f, 0.5f);
    float2 uv = (float2(cellXY) + offset.xy) / float2(params.gridWidth, params.gridHeight);
    float2 ndc = (uv * 2.0f - 1.0f) * float2(1.0f, -1.0f);
    float3 forward = safeNormalize(params.camera.center.xyz - params.camera.eye.xyz, float3(0.0f, 0.0f, -1.0f));
    float3 right = safeNormalize(cross(forward, safeNormalize(params.camera.upProjection.xyz, float3(0.0f, 1.0f, 0.0f))), float3(1.0f, 0.0f, 0.0f));
    float3 up = safeNormalize(cross(right, forward), float3(0.0f, 1.0f, 0.0f));
    float3 raySlope = right * (ndc.x * params.camera.viewport.x) + up * ndc.y;
    bool ortho = params.camera.upProjection.w > 0.5f;
    float orthoHalfHeight = params.camera.clipOrtho.z * 0.5f;
    float tanHalfFov = tan(params.camera.viewport.w * 0.5f);

    StructuredBuffer<LumenRadianceCacheClipmap> clipmaps = resolveUniform(params.clipmaps);
    RWStructuredBuffer<uint> indirection = resolveUniform(params.indirection);
    RWStructuredBuffer<uint> updateState = resolveUniform(params.updateState);
    for (uint z = 0u; z < activeSlices; ++z) {
        float minVisibleDepthCm = (exp2(max(float(z) - 1.0f, 0.0f) / gridZ.z) - gridZ.y) / gridZ.x;
        if (minVisibleDepthCm >= maxVisibleDepthCm) {
            break;
        }
        float depthM = ((exp2((float(z) + offset.z) / gridZ.z) - gridZ.y) / gridZ.x) * 0.01f;
        float halfHeight = ortho ? orthoHalfHeight : depthM * tanHalfFov;
        float3 worldPosition = params.camera.eye.xyz + forward * depthM + raySlope * halfHeight;
        uint clipmapIndex = lumenRadianceClipmapForPosition(worldPosition, clipmaps, 0.0f);
        if (clipmapIndex < params.clipmapCount) {
            clipmapIndex = min(clipmapIndex + params.clipmapBias, params.clipmapCount - 1u);
            markRadianceCacheWorldPositionInClipmap(worldPosition, clipmapIndex, clipmaps,
                indirection, updateState, params.gridResolution, params.clipmapCount);
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void lumenMarkRadianceCacheProbesMain(uint3 thread : SV_DispatchThreadID)
{
    LumenRadianceCacheUpdateParams params = getParameters<LumenRadianceCacheUpdateParams>();
    if (thread.x < params.screenProbeCount) {
        markRadianceCacheProbe(params, thread.x);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void lumenMarkCompactRadianceCacheProbesMain(uint3 thread : SV_DispatchThreadID)
{
    LumenCompactRadianceCacheMarkParams params = getParameters<LumenCompactRadianceCacheMarkParams>();
    uint adaptiveCapacity = params.update.screenProbeCount - params.uniformCount;
    uint probeCount = params.uniformCount + min(resolveUniform(params.adaptiveCount)[0], adaptiveCapacity);
    if (thread.x < probeCount) {
        markRadianceCacheProbe(params.update, thread.x);
    }
}

// UE6 UpdateCacheForUsedProbesCS (1D sparse over AllocatedProbeData), retaining
// positions still used or younger than the cache lifetime and freeing all other slots.
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenRemapRadianceCacheProbesMain(uint3 thread : SV_DispatchThreadID)
{
    LumenRadianceCacheUpdateParams params = getParameters<LumenRadianceCacheUpdateParams>();
    uint probeIndex = thread.x;
    RWStructuredBuffer<uint> state = resolveUniform(params.updateState);
    if (params.historyValid == 0u || probeIndex >= min(state[kProbeAllocator], params.maxProbes)) {
        return;
    }
    LumenAllocatedProbeData probeData = decodeLumenAllocatedProbeData(
        resolveUniform(params.previousAllocatedProbeData)[probeIndex]);
    if (!probeData.valid) {
        return;
    }
    uint clipmapIndex = probeData.clipmapIndex;
    float3 worldPosition = lumenRadianceProbeWorldPosition(probeData.probeCoord,
        resolveUniform(params.previousClipmaps)[clipmapIndex]);
    int3 cell = int3(floor(lumenRadianceProbeCoordFloat(worldPosition, resolveUniform(params.clipmaps)[clipmapIndex])));
    RWStructuredBuffer<uint> indirection = resolveUniform(params.indirection);
    if (cacheCellInBounds(cell, params.gridResolution)) {
        uint address = lumenRadianceIndirectionAddress(uint3(cell), clipmapIndex, params.gridResolution, params.clipmapCount);
        uint marker = indirection[address];
        RWStructuredBuffer<uint2> probeFrames = resolveUniform(params.probeFrames);
        uint2 frames = probeFrames[probeIndex];
        if (marker == kLumenRadianceUsedProbe || params.frameNumber - frames.y < kKeepCachedProbesFrames) {
            if (marker == kLumenRadianceUsedProbe) {
                frames.y = params.frameNumber;
                probeFrames[probeIndex] = frames;
                InterlockedAdd(state[kReusedMarkedProbes], 1u);
            }
            indirection[address] = probeIndex;
            return;
        }
    }
    uint freeIndex;
    InterlockedAdd(state[kFreeListCount], 1u, freeIndex);
    resolveUniform(params.freeList)[freeIndex] = probeIndex;
    InterlockedAdd(state[kEvictedProbes], 1u);
}

// UE6 AllocateUsedProbesCS, persistent cache permutation with AllocatedProbeData caching.
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenAllocateRadianceCacheProbesMain(uint3 thread : SV_DispatchThreadID)
{
    LumenRadianceCacheUpdateParams params = getParameters<LumenRadianceCacheUpdateParams>();
    if (thread.x >= cacheGridCellCount(params)) {
        return;
    }
    RWStructuredBuffer<uint> indirection = resolveUniform(params.indirection);
    uint marker = indirection[thread.x];
    if (marker == kLumenRadianceInvalidProbe) {
        return;
    }
    RWStructuredBuffer<uint> state = resolveUniform(params.updateState);
    RWStructuredBuffer<uint2> probeFrames = resolveUniform(params.probeFrames);
    uint probeIndex = marker;
    uint2 frames;
    if (marker == kLumenRadianceUsedProbe) {
        uint freeCountBits;
        InterlockedAdd(state[kFreeListCount], 0xffffffffu, freeCountBits);
        int freeCount = asint(freeCountBits);
        if (freeCount > 0) {
            probeIndex = resolveUniform(params.freeList)[freeCount - 1];
        } else {
            InterlockedAdd(state[kProbeAllocator], 1u, probeIndex);
        }
        if (probeIndex >= params.maxProbes) {
            indirection[thread.x] = kLumenRadianceInvalidProbe;
            InterlockedAdd(state[kOverflowProbes], 1u);
            return;
        }
        frames = uint2(kNeverTraced, params.frameNumber);
        probeFrames[probeIndex] = frames;
        indirection[thread.x] = probeIndex;
        InterlockedAdd(state[kAllocatedProbes], 1u);
    } else {
        frames = probeFrames[probeIndex];
    }

    uint clipmapIndex;
    uint3 cell = cacheCellForAddress(thread.x, params, clipmapIndex);
    LumenRadianceCacheClipmap clipmap = resolveUniform(params.clipmaps)[clipmapIndex];
    float3 worldPosition = lumenRadianceProbeWorldPosition(cell, clipmap);
    uint bucket = priorityBucketIndex(frames.x, frames.y, clipmapIndex);
    uint traceCost = getProbeTraceCost(params.cameraPosition, worldPosition);
    InterlockedAdd(state[kPriorityHistogram + bucket], traceCost);
    if (bucket == 0u) {
        InterlockedAdd(state[kMinNewTraceCost], kDownsampledTraceCost);
    }
    LumenAllocatedProbeData allocatedData;
    allocatedData.probeCoord = cell;
    allocatedData.clipmapIndex = clipmapIndex;
    allocatedData.priorityBucketIndex = bucket;
    allocatedData.probeTraceCost = traceCost;
    allocatedData.valid = true;
    resolveUniform(params.allocatedProbeData)[probeIndex] = encodeLumenAllocatedProbeData(allocatedData);
}

void writeCacheDispatch(RWStructuredBuffer<uint> indirectArgs, uint offset, uint x, uint y, uint z)
{
    indirectArgs[offset] = x;
    indirectArgs[offset + 1u] = y;
    indirectArgs[offset + 2u] = z;
}

// UE6 SelectMaxPriorityBucketCS + DispatchAllocatedProbesIndirectArgs setup.
[shader("compute")]
[numthreads(1, 1, 1)]
void lumenSelectRadianceCachePriorityMain()
{
    LumenRadianceCachePriorityParams params = getParameters<LumenRadianceCachePriorityParams>();
    RWStructuredBuffer<uint> state = resolveUniform(params.updateState);
    // Clamp the normalized cost before multiplying. The saturated value exceeds all representable probe work.
    uint budget = min(params.probeTraceBudget, 0xffffffffu / kNormalTraceCost) * kNormalTraceCost;
    uint traceSum = 0u;
    uint bucketIndex = 0u;
    uint lastBucketBudget = budget;
    for (; bucketIndex < kPriorityHistogramSize; ++bucketIndex) {
        uint bucketCost = state[kPriorityHistogram + bucketIndex];
        if (traceSum + bucketCost >= budget) {
            lastBucketBudget = budget - traceSum;
            break;
        }
        traceSum += bucketCost;
    }
    state[kMaxUpdateBucket] = bucketIndex;
    state[kLastBucketBudget] = lastBucketBudget;
    state[kEffectivePriorityBudget] = params.probeTraceBudget;
    state[kGlobalLightingChange] = params.globalLightingChanged;
    uint allocatedProbes = min(state[kProbeAllocator], params.maxProbes);
    writeCacheDispatch(resolveUniform(params.indirectArgs), kAllocatedProbeDispatchOffset,
        (allocatedProbes + 63u) / 64u, 1u, 1u);
}

// UE6 AllocateProbeTracesCS (1D sparse over AllocatedProbeData) with MaxProbesToTrace clamp.
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenSelectRadianceCacheTraceProbesMain(uint3 thread : SV_DispatchThreadID)
{
    LumenRadianceCacheUpdateParams params = getParameters<LumenRadianceCacheUpdateParams>();
    uint probeIndex = thread.x;
    RWStructuredBuffer<uint> state = resolveUniform(params.updateState);
    if (probeIndex >= min(state[kProbeAllocator], params.maxProbes)) {
        return;
    }
    LumenAllocatedProbeData probeData = decodeLumenAllocatedProbeData(
        resolveUniform(params.allocatedProbeData)[probeIndex]);
    if (!probeData.valid) {
        return;
    }
    uint bucket = probeData.priorityBucketIndex;
    uint probeCost = probeData.probeTraceCost;
    uint maxBucket = state[kMaxUpdateBucket];
    if (bucket > maxBucket) {
        return;
    }
    bool forceDownsample = false;
    if (bucket == maxBucket && maxBucket > 0u) {
        uint prevLastBucketCost;
        InterlockedAdd(state[kSelectedLastBucketCost], probeCost, prevLastBucketCost);
        if (prevLastBucketCost + probeCost > state[kLastBucketBudget]) {
            return;
        }
    } else if (bucket == 0u) {
        uint prevMinNewCost;
        uint extraCost = probeCost - kDownsampledTraceCost;
        InterlockedAdd(state[kMinNewTraceCost], extraCost, prevMinNewCost);
        uint effectiveBudget = min(state[kEffectivePriorityBudget], 0xffffffffu / kNormalTraceCost);
        forceDownsample = prevMinNewCost + extraCost > effectiveBudget * kNormalTraceCost;
    }

    InterlockedAdd(state[kSelectedTraceCost], probeCost);
    uint traceIndex;
    InterlockedAdd(state[kTraceProbeCount], 1u, traceIndex);
    if (traceIndex < params.maxProbesToTrace) {
        LumenRadianceCacheClipmap clipmap = resolveUniform(params.clipmaps)[probeData.clipmapIndex];
        float3 worldPosition = lumenRadianceProbeWorldPosition(probeData.probeCoord, clipmap);
        // UE6 PackProbeTraceData, LumenRadianceCacheTracingCommon.ush (bit 30 = bFirstTrace).
        uint packedTrace = (probeData.clipmapIndex << 24u) | probeIndex;
        packedTrace |= forceDownsample ? 1u << 31u : 0u;
        RWStructuredBuffer<uint2> probeFrames = resolveUniform(params.probeFrames);
        uint2 frames = probeFrames[probeIndex];
        bool firstTrace = (bucket == 0u) || (params.historyValid == 0u) || (state[kGlobalLightingChange] != 0u);
#if defined(METALLIC_LUMEN_WRC_HISTORY)
        if (frames.x < params.historyFirstFrame) {
            firstTrace = true;
        }
#endif
        if (firstTrace) {
            packedTrace |= kLumenRadianceResetDirectionHistory;
        }
        resolveUniform(params.traceData)[traceIndex] = float4(worldPosition, asfloat(packedTrace));
        frames.x = params.frameNumber;
        probeFrames[probeIndex] = frames;
    }
}

// UE6 SetupProbeIndirectArgsCS: 1D GenerateUniformProbeTraceTilesCS + chunked TempRadianceAtlas batches.
[shader("compute")]
[numthreads(1, 1, 1)]
void lumenSetupRadianceCacheDispatchMain()
{
    LumenRadianceCacheUpdateParams params = getParameters<LumenRadianceCacheUpdateParams>();
    RWStructuredBuffer<uint> state = resolveUniform(params.updateState);
    state[kFreeListCount] = uint(clamp(asint(state[kFreeListCount]), 0, int(params.maxProbes)));
    uint allocatedProbes = min(state[kProbeAllocator], params.maxProbes);
    state[kProbeAllocator] = allocatedProbes;
    uint traceProbeCount = min(state[kTraceProbeCount], params.maxProbesToTrace);
    state[kTraceProbeCount] = traceProbeCount;
    RWStructuredBuffer<uint> indirectArgs = resolveUniform(params.indirectArgs);
    uint filterGroups = (params.probeResolution + 7u) / 8u;
    uint borderGroups = (params.probeResolution + 2u + 7u) / 8u;
    writeCacheDispatch(indirectArgs, kGenerateTilesDispatchOffset, (traceProbeCount + 63u) / 64u, 1u, 1u);
    writeCacheDispatch(indirectArgs, kAllocatedProbeDispatchOffset, (allocatedProbes + 63u) / 64u, 1u, 1u);
    for (uint batch = 0u; batch < params.filterBatchCount; ++batch) {
        uint batchStart = batch * params.tempProbeCapacity;
        uint batchProbes = traceProbeCount > batchStart
            ? min(traceProbeCount - batchStart, params.tempProbeCapacity)
            : 0u;
        writeCacheDispatch(indirectArgs, kFilterDispatchOffset + batch * 6u, filterGroups, filterGroups, batchProbes);
        writeCacheDispatch(indirectArgs, kFilterDispatchOffset + batch * 6u + 3u, borderGroups, borderGroups, batchProbes);
    }
    // VZ-3: publish 8-word LumenRadianceCacheUpdateStats contract (LumenRadianceCacheStats.h).
    RWStructuredBuffer<uint> stats = resolveUniform(params.updateStatistics);
    uint effectiveBudget = min(state[kEffectivePriorityBudget], 0xffffffffu / kNormalTraceCost);
    uint minNewCostRaw = state[kMinNewTraceCost];
    uint flags = 0u;
    if (params.historyValid != 0u) { flags |= 1u << 0u; }
    if (state[kGlobalLightingChange] != 0u) { flags |= 1u << 1u; }
    if (allocatedProbes + 1u >= params.maxProbes) { flags |= 1u << 2u; }
    if (minNewCostRaw > (effectiveBudget * kNormalTraceCost) / 2u) { flags |= 1u << 3u; }
    stats[0] = allocatedProbes;
    stats[1] = params.maxProbes;
    stats[2] = traceProbeCount;
    stats[3] = params.probeTraceBudget;
    stats[4] = (minNewCostRaw + kNormalTraceCost - 1u) / kNormalTraceCost;
    stats[5] = params.maxProbesToTrace;
    stats[6] = state[kMaxUpdateBucket];
    stats[7] = flags;
}

// Sparse 1D freshness mask for progressive/continuation history modes: hides stale probes
// from Filter and downstream Gather while AllocatedProbeData preserves full residency.
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenMaskStaleRadianceCacheIndirectionMain(uint3 thread : SV_DispatchThreadID)
{
    LumenRadianceCacheUpdateParams params = getParameters<LumenRadianceCacheUpdateParams>();
    uint probeIndex = thread.x;
    if (probeIndex >= min(resolveUniform(params.updateState)[kProbeAllocator], params.maxProbes)) {
        return;
    }
    LumenAllocatedProbeData probeData = decodeLumenAllocatedProbeData(
        resolveUniform(params.allocatedProbeData)[probeIndex]);
    if (!probeData.valid) {
        return;
    }
    if (resolveUniform(params.probeFrames)[probeIndex].x < params.historyFirstFrame) {
        uint address = lumenRadianceIndirectionAddress(probeData.probeCoord, probeData.clipmapIndex,
            params.gridResolution, params.clipmapCount);
        resolveUniform(params.indirection)[address] = kLumenRadianceInvalidProbe;
    }
}
