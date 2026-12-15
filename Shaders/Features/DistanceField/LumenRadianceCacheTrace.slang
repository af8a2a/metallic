module LumenRadianceCacheTrace;

import ShaderCore;
import ParameterRoot;
import GlobalDistanceField;
import LumenGlobalRay;
import LumenProbeMath;
import LumenRadianceCache;
import LumenSky;
#if defined(METALLIC_LUMEN_WRC_SPARSE_CONTINUATION)
import LumenSurfaceCache;
import OpenPBR;
using Metallic.OpenPBR;
#endif

using Metallic;
using Metallic.DistanceField;
using Metallic.Lumen;

typealias RadianceCacheImage = _Texture<float4, __Shape2D, 0, 0, 0, 1, 0, 0, 2>;

struct LumenRadianceCacheTraceParams
{
    LumenGlobalTraceBindings scene;
    LumenSkyParameters sky;
    ResourceHandle<StructuredBuffer<LumenRadianceCacheClipmap>> clipmaps;
    ResourceHandle<StructuredBuffer<uint>> indirection;
    ResourceHandle<StructuredBuffer<float4>> traceData;
    ResourceHandle<RWStructuredBuffer<uint>> updateState;
    ResourceHandle<RWStructuredBuffer<uint2>> traceTiles;
    ResourceHandle<RWStructuredBuffer<uint>> indirectArgs;
    ResourceHandle<RWStructuredBuffer<uint2>> rawAtlas;
    ResourceHandle<RWStructuredBuffer<uint2>> filteredAtlas;
    ResourceHandle<RadianceCacheImage> radianceAtlas;
    uint gdfClipmapCount;
    float3 cameraPosition;
    float maxTraceDistance;
    ResourceHandle<RWStructuredBuffer<uint>> directionHistory;
    uint frameNumber;
    ResourceHandle<Texture2D<float4>> cardAlbedo;
    ResourceHandle<RWStructuredBuffer<uint2>> continuationHistory;
    float continuationProbability;
};

struct RadianceCacheTraceData
{
    float3 worldCenter;
    uint clipmapIndex;
    uint probeIndex;
    bool forceDownsample;
    bool resetDirectionHistory;
};

// UE 5.7.4 LumenRadianceCacheTracingCommon.ush, GetProbeTraceData.
RadianceCacheTraceData unpackProbeTraceData(float4 packed)
{
    uint word = asuint(packed.w);
    return {packed.xyz, (word >> 24u) & 0x3fu, word & 0xffffffu, (word >> 31u) != 0u,
        (word & kLumenRadianceResetDirectionHistory) != 0u};
}

static const uint kTraceTileSize = 8u;
static const uint kTraceTileGroupStride = 128u;
static const uint kTraceTileCountWord = 29u;
static const uint kTraceDispatchOffset = 9u;
static const float kMinTraceDistance = 0.05f;
static const float kDownsampleDistanceSquared = 40.0f * 40.0f;
static const float kSpatialFilterMaxRadianceHitAngle = 0.2f;
static const float kMaxHalfFloat = 65504.0f;
static const uint kMaxDirectionHistorySamples = 8u;
static const uint kMixedDirectionHitClass = ~0u;

groupshared uint globalTraceTileOffset;

// UE 5.7.4 LumenRadianceCache.usf, GenerateProbeTraceTilesCS (FORCE_UNIFORM_TRACES).
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenRadianceCacheGenerateTilesMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    LumenRadianceCacheTraceParams params = getParameters<LumenRadianceCacheTraceParams>();
    RadianceCacheTraceData trace = unpackProbeTraceData(resolveUniform(params.traceData)[group.z]);
    LumenRadianceCacheClipmap clipmap = resolveUniform(params.clipmaps)[trace.clipmapIndex];
    float3 toCamera = params.cameraPosition - trace.worldCenter;
    float distanceFromCameraSq = dot(toCamera, toCamera);
    uint uniformLevel = 1u;
    if (distanceFromCameraSq >= kDownsampleDistanceSquared) {
        uniformLevel = 0u;
    } else if (distanceFromCameraSq < clipmap.traceSettings.w) {
        uniformLevel = 2u;
    }
    if (trace.forceDownsample) {
        uniformLevel = 0u;
    }

    uint tileResolution = (clipmap.layout.z / kTraceTileSize / 2u) << uniformLevel;
    if (tileResolution == 0u) {
        tileResolution = 1u;
        uniformLevel = 1u;
    }
    uint numTraceTiles = tileResolution * tileResolution;
    if (lane == 0u) {
        RWStructuredBuffer<uint> updateState = resolveUniform(params.updateState);
        InterlockedAdd(updateState[kTraceTileCountWord], numTraceTiles, globalTraceTileOffset);
    }
    GroupMemoryBarrierWithGroupSync();

    RWStructuredBuffer<uint2> traceTiles = resolveUniform(params.traceTiles);
    for (uint tileIndex = lane; tileIndex < numTraceTiles; tileIndex += kTraceTileSize * kTraceTileSize) {
        uint2 tile = uint2(tileIndex % tileResolution, tileIndex / tileResolution);
        uint packedTile = (tile.x & 0xffu) | ((tile.y & 0xffu) << 8u) | ((uniformLevel & 0xffu) << 16u);
        traceTiles[globalTraceTileOffset + tileIndex] = uint2(packedTile, group.z);
    }
}

// UE 5.7.4 LumenRadianceCache.usf, SetupTraceFromProbesCS (software dispatch).
[shader("compute")]
[numthreads(1, 1, 1)]
void lumenRadianceCacheTraceArgsMain()
{
    LumenRadianceCacheTraceParams params = getParameters<LumenRadianceCacheTraceParams>();
    uint tileCount = resolveUniform(params.updateState)[kTraceTileCountWord];
    RWStructuredBuffer<uint> indirectArgs = resolveUniform(params.indirectArgs);
    indirectArgs[kTraceDispatchOffset + 0u] = kTraceTileGroupStride;
    indirectArgs[kTraceDispatchOffset + 1u] = (tileCount + kTraceTileGroupStride - 1u) / kTraceTileGroupStride;
    indirectArgs[kTraceDispatchOffset + 2u] = 1u;
}

uint rawProbeAddress(uint probeIndex, uint2 texel, uint probeResolution)
{
    return (probeIndex * probeResolution + texel.y) * probeResolution + texel.x;
}

uint2 packRadianceDepth(float3 radiance, float depth)
{
    return uint2(packHalf2x16(radiance.xy), packHalf2x16(float2(radiance.z, depth)));
}

float4 unpackRadianceDepth(uint2 packed)
{
    return float4(unpackHalf2x16ToFloat(packed.x), unpackHalf2x16ToFloat(packed.y));
}

float3 accumulateDirectionRadiance(RWStructuredBuffer<uint2> rawAtlas, RWStructuredBuffer<uint> history,
    uint address, float3 radiance, float hitDistance, uint hitClass, bool reset, float minTraceDistance)
{
    if (hitClass == kMixedDirectionHitClass) {
        history[address] = 0u;
        return radiance;
    }
    uint sampleCount = 0u;
    if (!reset) {
        uint previous = history[address];
        if ((previous & 0xffu) != 0u && (previous >> 8u) == hitClass) {
            float4 old = unpackRadianceDepth(rawAtlas[address]);
            // Angular jitter changes hit depth along the same surface. Keep
            // nearby transitions out of the average and retain the new depth.
            float distanceTolerance = max(0.05f * min(hitDistance, old.w), 0.1f * minTraceDistance);
            if (abs(hitDistance - old.w) <= distanceTolerance && all(isfinite(old.xyz))) {
                sampleCount = min(previous & 0xffu, kMaxDirectionHistorySamples - 1u);
                radiance = lerp(old.xyz, radiance, rcp(float(sampleCount + 1u)));
            }
        }
    }
    history[address] = (hitClass << 8u) | (sampleCount + 1u);
    return radiance;
}

groupshared float3 sharedTraceRadiance[8][8];
groupshared float sharedTraceHitDistance[8][8];
groupshared uint sharedTraceHitClass[8][8];

#if defined(METALLIC_LUMEN_WRC_SPARSE_CONTINUATION)
static const uint kContinuationTraceCountWord = 32u;
static const uint kContinuationCoveredHitCountWord = 33u;
static const float kContinuationMinTraceDistance = 0.10f;
static const float kContinuationSurfaceBias = 0.05f;
static const float kMaxContinuationHistorySamples = 16.0f;
groupshared float4 sharedContinuation[8][8];

float3 coveredCardAlbedo(Texture2D<float4> atlas, SamplerState sampler, float2 uv, float4 weights)
{
    float4 red = atlas.GatherRed(sampler, uv);
    float4 green = atlas.GatherGreen(sampler, uv);
    float4 blue = atlas.GatherBlue(sampler, uv);
    // Surface Cache stores the square root of diffuse albedo.
    return float3(dot(red * red, weights), dot(green * green, weights), dot(blue * blue, weights));
}

// Capsaicin GI-1.2 PopulateMultibounceCells / UpdateMultibounceCells.
// Both segments sample the original Surface Cache direct radiance and emission.
float4 traceSparseContinuation(LumenRadianceCacheTraceParams params, LumenGlobalTraceScene scene,
    LumenGlobalTraceRay primary, LumenGlobalTraceResult firstHit, float4 cardWeights, uint3 random)
{
    bool eligible = firstHit.state.w == kCacheSampled && firstHit.metrics.x > primary.originAndMinDistance.w &&
        dot(firstHit.normal.xyz, primary.directionAndMaxDistance.xyz) < 0.0f;
    // Use the actual selection probability of the discrete RNG for the estimator.
    uint acceptedValues = uint(round(params.continuationProbability * 65536.0f));
    bool selected = eligible && random.x + acceptedValues >= 65536u;
    bool covered = false;
    float3 indirect = 0.0f;
    if (selected) {
        float3 normal = firstHit.normal.xyz;
        float2 directionSample = (float2(random.yz) + 0.5f) * (1.0f / 65536.0f);
        float3 direction = openPBRLocalToWorld(openPBRMakeBasis(normal), openPBRSampleUnitHemisphereCosine(directionSample));
        float3 position = primary.originAndMinDistance.xyz + primary.directionAndMaxDistance.xyz * firstHit.metrics.x;
        position += (normal + direction) * kContinuationSurfaceBias;
        LumenGlobalTraceRay ray = {float4(position, kContinuationMinTraceDistance),
            float4(direction, primary.directionAndMaxDistance.w)};
        LumenGlobalTraceResult secondHit = traceLumenGlobalRay(scene, ray);
        covered = secondHit.state.w == kCacheSampled && secondHit.metrics.x > kContinuationMinTraceDistance;
        if (covered) {
            float3 albedo = coveredCardAlbedo(resolveUniform(params.cardAlbedo), scene.cache.sampler,
                asfloat(firstHit.card.zw), cardWeights);
            // The cosine PDF cancels the projected Lambertian BRDF, leaving albedo.
            indirect = secondHit.radiance.xyz * albedo * (firstHit.metrics.w * (65536.0f / float(acceptedValues)));
        }
    }
    uint traceCount = WaveActiveCountBits(selected);
    uint coveredCount = WaveActiveCountBits(covered);
    if (WaveIsFirstLane() && traceCount > 0u) {
        RWStructuredBuffer<uint> state = resolveUniform(params.updateState);
        InterlockedAdd(state[kContinuationTraceCountWord], traceCount);
        InterlockedAdd(state[kContinuationCoveredHitCountWord], coveredCount);
    }
    return float4(indirect, float(eligible));
}

float3 accumulateContinuation(RWStructuredBuffer<uint2> rawAtlas, RWStructuredBuffer<uint2> history,
    uint address, float4 sample, float hitDistance, bool reset, float minTraceDistance)
{
    float count = 0.0f;
    if (sample.w > 0.0f) {
        if (!reset) {
            float4 previous = unpackRadianceDepth(history[address]);
            if (previous.w > 0.0f) {
                float priorDistance = unpackRadianceDepth(rawAtlas[address]).w;
                float tolerance = max(0.05f * min(hitDistance, priorDistance), 0.1f * minTraceDistance);
                if (abs(hitDistance - priorDistance) <= tolerance) {
                    count = min(previous.w, kMaxContinuationHistorySamples - 1.0f);
                    sample.xyz = lerp(previous.xyz, sample.xyz, rcp(count + 1.0f));
                }
            }
        }
        // Eligible samples that do not continue contribute zero to the running mean.
        count += 1.0f;
    }
    sample.xyz = min(sample.xyz, kMaxHalfFloat);
    history[address] = packRadianceDepth(sample.xyz, count);
    return sample.xyz;
}
#endif

// UE 5.7.4 LumenRadianceCache.usf, TraceForProbeTexel and TraceFromProbesCS.
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenRadianceCacheTraceMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    LumenRadianceCacheTraceParams params = getParameters<LumenRadianceCacheTraceParams>();
    uint tileIndex = group.y * kTraceTileGroupStride + group.x;
    if (tileIndex >= resolveUniform(params.updateState)[kTraceTileCountWord]) {
        return;
    }

    uint2 packedTile = resolveUniform(params.traceTiles)[tileIndex];
    uint2 tile = uint2(packedTile.x & 0xffu, (packedTile.x >> 8u) & 0xffu);
    uint tileLevel = (packedTile.x >> 16u) & 0xffu;
    RadianceCacheTraceData trace = unpackProbeTraceData(resolveUniform(params.traceData)[packedTile.y]);
    LumenRadianceCacheClipmap clipmap = resolveUniform(params.clipmaps)[trace.clipmapIndex];
    uint probeResolution = clipmap.layout.z;
    uint traceResolution = (probeResolution / 2u) << tileLevel;
    uint2 traceTexel = tile * kTraceTileSize + lane.xy;

    // The uniform tile allocator issues only complete 8x8 tiles. It uses level
    // one if a half-resolution probe would produce zero trace tiles.
#if defined(METALLIC_LUMEN_WRC_PROGRESSIVE)
    const bool progressive = true;
#else
    const bool progressive = false;
#endif
    float2 directionOffset = 0.5f;
    if (progressive && traceResolution >= probeResolution) {
        uint seed = (params.frameNumber * 0x9e3779b9u) ^ trace.probeIndex;
        directionOffset = (float2(lumenRand3DPCG16(int3(traceTexel, seed)).xy) + 0.5f) * (1.0f / 65536.0f);
    }
    float2 probeUV = (float2(traceTexel) + directionOffset) / float(traceResolution);
    float3 direction = lumenEquiAreaSphericalMapping(probeUV);
    float minTraceDistance = max(kMinTraceDistance, clipmap.traceSettings.x);
    LumenGlobalTraceScene scene = resolveLumenGlobalTraceScene(params.scene, params.gdfClipmapCount);
    LumenGlobalTraceRay ray = {float4(trace.worldCenter, minTraceDistance), float4(direction, params.maxTraceDistance)};
#if defined(METALLIC_LUMEN_WRC_SPARSE_CONTINUATION)
    float4 cardWeights;
    LumenGlobalTraceResult hit = traceLumenRadianceCacheGlobalRayWithCardWeights(scene, ray, cardWeights);
    // Even grids center probes at integers and odd grids at half integers.
    int3 worldCell = int3(floor(trace.worldCenter / clipmap.cornerAndCellSize.w + 0.25f));
    uint3 random = lumenRand3DPCG16(worldCell * int(traceResolution) +
        int3(traceTexel, params.frameNumber * 0x9e3779b9u + trace.clipmapIndex));
    sharedContinuation[lane.y][lane.x] = traceSparseContinuation(params, scene, ray, hit, cardWeights, random);
#else
    LumenGlobalTraceResult hit = traceLumenRadianceCacheGlobalRay(scene, ray);
#endif
    const bool opaqueHit = hit.state.x == kGlobalDistanceFieldHit;
    // LumenSoftwareRayTracing.ush, the cache's bZeroRadianceIfRayStartsInsideGeometry branch.
    const bool sampleHitRadiance = opaqueHit && hit.metrics.x > minTraceDistance;
    sharedTraceRadiance[lane.y][lane.x] = sampleHitRadiance
        ? hit.radiance.xyz
        : (!opaqueHit ? sampleLumenSky(params.sky, direction, float(traceResolution)) : 0.0f);
    sharedTraceHitDistance[lane.y][lane.x] = opaqueHit ? hit.metrics.x : params.maxTraceDistance;
    if (progressive) {
        sharedTraceHitClass[lane.y][lane.x] = (hit.state.x << 8u) | (hit.state.w << 1u) | uint(sampleHitRadiance);
    }
    GroupMemoryBarrierWithGroupSync();

    RWStructuredBuffer<uint2> rawAtlas = resolveUniform(params.rawAtlas);
    if (traceResolution < probeResolution) {
        uint upsampleFactor = probeResolution / traceResolution;
        uint2 probeTexelBase = traceTexel * upsampleFactor;
        float3 radiance = sharedTraceRadiance[lane.y][lane.x];
        float hitDistance = min(sharedTraceHitDistance[lane.y][lane.x], kMaxHalfFloat);
#if defined(METALLIC_LUMEN_WRC_SPARSE_CONTINUATION)
        radiance = min(radiance + sharedContinuation[lane.y][lane.x].xyz, kMaxHalfFloat);
#endif
        uint2 packedSample = packRadianceDepth(radiance, hitDistance);
        for (uint y = 0u; y < upsampleFactor; ++y) {
            for (uint x = 0u; x < upsampleFactor; ++x) {
                uint address = rawProbeAddress(trace.probeIndex, probeTexelBase + uint2(x, y), probeResolution);
                rawAtlas[address] = packedSample;
                // Replication fills bins without adding independent samples.
                if (progressive) { resolveUniform(params.directionHistory)[address] = 0u; }
#if defined(METALLIC_LUMEN_WRC_SPARSE_CONTINUATION)
                resolveUniform(params.continuationHistory)[address] = uint2(0u);
#endif
            }
        }
    } else {
        uint downsampleFactor = traceResolution / probeResolution;
        uint writeTileSize = kTraceTileSize / downsampleFactor;
        if (all(lane.xy < writeTileSize)) {
            float3 radiance = 0.0f;
#if defined(METALLIC_LUMEN_WRC_SPARSE_CONTINUATION)
            float4 continuation = 0.0f;
#endif
            for (uint y = 0u; y < downsampleFactor; ++y) {
                for (uint x = 0u; x < downsampleFactor; ++x) {
                    radiance += sharedTraceRadiance[lane.y * downsampleFactor + y][lane.x * downsampleFactor + x];
#if defined(METALLIC_LUMEN_WRC_SPARSE_CONTINUATION)
                    continuation += sharedContinuation[lane.y * downsampleFactor + y][lane.x * downsampleFactor + x];
#endif
                }
            }
            radiance /= float(downsampleFactor * downsampleFactor);
            float hitDistance = kMaxHalfFloat;
            uint2 sampleBase = lane.xy * downsampleFactor;
            uint hitClass = progressive ? sharedTraceHitClass[sampleBase.y][sampleBase.x] : 0u;
            for (uint y = 0u; y < downsampleFactor; ++y) {
                for (uint x = 0u; x < downsampleFactor; ++x) {
                    hitDistance = min(hitDistance, sharedTraceHitDistance[sampleBase.y + y][sampleBase.x + x]);
                    if (progressive && hitClass != sharedTraceHitClass[sampleBase.y + y][sampleBase.x + x]) {
                        hitClass = kMixedDirectionHitClass;
                    }
                }
            }
            uint2 probeTexel = writeTileSize * tile + lane.xy;
            uint address = rawProbeAddress(trace.probeIndex, probeTexel, probeResolution);
            if (progressive) {
                radiance = accumulateDirectionRadiance(rawAtlas, resolveUniform(params.directionHistory), address,
                    radiance, hitDistance, hitClass, trace.resetDirectionHistory, minTraceDistance);
            }
#if defined(METALLIC_LUMEN_WRC_SPARSE_CONTINUATION)
            continuation.xyz /= float(downsampleFactor * downsampleFactor);
            radiance = min(radiance + accumulateContinuation(rawAtlas, resolveUniform(params.continuationHistory),
                address, continuation, hitDistance, trace.resetDirectionHistory, minTraceDistance), kMaxHalfFloat);
#endif
            rawAtlas[address] = packRadianceDepth(radiance, hitDistance);
        }
    }
}

uint2 directionTexel(float3 direction, uint probeResolution)
{
    // The signed axes can map exactly to a face endpoint. Keep point sampling
    // within this physical probe rather than the following packed slot.
    return min(uint2(lumenInverseEquiAreaSphericalMapping(direction) * float(probeResolution)), probeResolution - 1u);
}

// UE 5.7.4 FastMathThirdParty.ush, acosFast.
float radianceCacheAcosFast(float inputValue)
{
    float x = abs(inputValue);
    float result = -0.156583f * x + (0.5f * kLumenProbePi);
    result *= sqrt(1.0f - x);
    return inputValue >= 0.0f ? result : kLumenProbePi - result;
}

bool radianceCacheProbeSeesPoint(RWStructuredBuffer<uint2> atlas, uint probeIndex, uint probeResolution,
    float3 rayVector)
{
    float distanceSq = dot(rayVector, rayVector);
    if (distanceSq == 0.0f) {
        return true;
    }
    uint2 occlusionTexel = directionTexel(rayVector, probeResolution);
    float depth = unpackRadianceDepth(atlas[rawProbeAddress(probeIndex, occlusionTexel, probeResolution)]).w;
    return depth * depth >= distanceSq;
}

// UE 5.7.4 LumenRadianceCache.usf, FilterProbeRadianceWithGatherCS.
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenRadianceCacheFilterMain(uint3 thread : SV_DispatchThreadID)
{
    LumenRadianceCacheTraceParams params = getParameters<LumenRadianceCacheTraceParams>();
    RadianceCacheTraceData trace = unpackProbeTraceData(resolveUniform(params.traceData)[thread.z]);
    LumenRadianceCacheClipmap clipmap = resolveUniform(params.clipmaps)[trace.clipmapIndex];
    uint probeResolution = clipmap.layout.z;
    uint2 texel = thread.xy;
    if (any(texel >= probeResolution)) {
        return;
    }

    RWStructuredBuffer<uint2> rawAtlas = resolveUniform(params.rawAtlas);
    uint atlasAddress = rawProbeAddress(trace.probeIndex, texel, probeResolution);
    float4 traceSample = unpackRadianceDepth(rawAtlas[atlasAddress]);
    float3 radiance = traceSample.xyz;
    float hitDistance = traceSample.w;
    float totalWeight = 1.0f;
    float2 probeUV = (float2(texel) + 0.5f) / float(probeResolution);
    float3 direction = lumenEquiAreaSphericalMapping(probeUV);
    int3 probeCoord = int3(floor(lumenRadianceProbeCoordFloat(trace.worldCenter, clipmap)));

    const int3 offsets[6] = {int3(-1, 0, 0), int3(1, 0, 0), int3(0, -1, 0),
        int3(0, 1, 0), int3(0, 0, -1), int3(0, 0, 1)};
    StructuredBuffer<uint> indirection = resolveUniform(params.indirection);
    for (uint offsetIndex = 0u; offsetIndex < 6u; ++offsetIndex) {
        int3 neighbor = probeCoord + offsets[offsetIndex];
        if (all(neighbor >= 0) && all(neighbor < int(clipmap.layout.x))) {
            uint neighborAddress = lumenRadianceIndirectionAddress(uint3(neighbor), trace.clipmapIndex,
                clipmap.layout.x, clipmap.layout.y);
            uint neighborIndex = indirection[neighborAddress];
            if (neighborIndex != kLumenRadianceInvalidProbe) {
                float4 neighborSample = unpackRadianceDepth(rawAtlas[rawProbeAddress(neighborIndex, texel, probeResolution)]);
                float neighborHitDistance = neighborSample.w;
                // The screen-probe radiance permutation has CalculateIrradiance disabled, so UE's offsets are zero.
                float3 neighborWorldPosition = lumenRadianceProbeWorldPosition(uint3(neighbor), clipmap);

                const float occlusionTestOffset = 2.0f * clipmap.traceSettings.x;
                float3 neighborOcclusionTestPosition = neighborWorldPosition + occlusionTestOffset * direction;
                float3 toNeighborOcclusionPosition = neighborOcclusionTestPosition - trace.worldCenter;
                float3 occlusionTestPosition = trace.worldCenter + occlusionTestOffset * direction;
                float3 toOcclusionPosition = occlusionTestPosition - neighborWorldPosition;
                float occlusionWeight = radianceCacheProbeSeesPoint(rawAtlas, trace.probeIndex, probeResolution,
                    toNeighborOcclusionPosition) && radianceCacheProbeSeesPoint(rawAtlas, neighborIndex, probeResolution,
                    toOcclusionPosition) ? 1.0f : 0.0f;

                if (hitDistance >= 0.0f) {
                    neighborHitDistance = min(neighborHitDistance, hitDistance);
                }
                float3 neighborHitPosition = neighborWorldPosition + direction * neighborHitDistance;
                float3 toNeighborHit = neighborHitPosition - trace.worldCenter;
                float toNeighborHitLength = length(toNeighborHit);
                if (toNeighborHitLength > 0.0f) {
                    float neighborAngle = radianceCacheAcosFast(clamp(dot(toNeighborHit, direction) / toNeighborHitLength, -1.0f, 1.0f));
                    float angleWeight = 1.0f - saturate(neighborAngle / kSpatialFilterMaxRadianceHitAngle);
                    float weight = angleWeight * occlusionWeight;
                    radiance += neighborSample.xyz * weight;
                    totalWeight += weight;
                }
            }
        }
    }

    resolveUniform(params.filteredAtlas)[atlasAddress] = packRadianceDepth(radiance / totalWeight, hitDistance);
}

// UE 5.7.4 LumenRadianceCache.usf, FixupBordersAndGenerateMipsCS at the default single mip.
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenRadianceCacheBordersMain(uint3 thread : SV_DispatchThreadID)
{
    LumenRadianceCacheTraceParams params = getParameters<LumenRadianceCacheTraceParams>();
    RadianceCacheTraceData trace = unpackProbeTraceData(resolveUniform(params.traceData)[thread.z]);
    LumenRadianceCacheClipmap clipmap = resolveUniform(params.clipmaps)[trace.clipmapIndex];
    uint probeResolution = clipmap.layout.z;
    const uint border = 1u;
    uint finalProbeResolution = probeResolution + 2u * border;
    uint2 finalProbeTexel = thread.xy;
    if (any(finalProbeTexel >= finalProbeResolution)) {
        return;
    }

    uint2 texel = wrapOctahedralBorder(finalProbeTexel, finalProbeResolution, border);
    uint2 probeAtlasCoord = uint2(trace.probeIndex % clipmap.layout.w, trace.probeIndex / clipmap.layout.w);
    uint2 finalAtlasCoord = finalProbeTexel + finalProbeResolution * probeAtlasCoord;
    uint2 packedRadiance = resolveUniform(params.filteredAtlas)[rawProbeAddress(trace.probeIndex, texel, probeResolution)];
    resolveUniform(params.radianceAtlas)[finalAtlasCoord] = float4(unpackRadianceDepth(packedRadiance).xyz, 0.0f);
}
