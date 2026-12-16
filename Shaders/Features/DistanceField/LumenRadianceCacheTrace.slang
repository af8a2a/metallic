module LumenRadianceCacheTrace;

import ShaderCore;
import ParameterRoot;
import GlobalDistanceField;
import LumenGlobalRay;
#if defined(METALLIC_LUMEN_WRC_HWRT)
import LumenHardwareRayTracing;
#endif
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
    uint maxProbesToTrace;
    uint probeTraceOffset;
    ResourceHandle<Texture2D<float4>> radianceAtlasRead;
    ResourceHandle<Texture2D<float>> blueNoiseScalar;
    float newDataTemporalWeight;
};

#if defined(METALLIC_LUMEN_WRC_HWRT)
struct LumenHardwareRadianceCacheTraceParams
{
    LumenHardwareTraceBindings hwScene;
#if defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK
    LumenHardwareMaterialBindings hwMaterial;
#endif
    LumenRadianceCacheTraceParams trace;
    uint pad0;
};
#endif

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
static const uint kTraceProbeCountWord = 2u;
static const uint kTraceTileCountWord = 29u;
static const uint kTraceDispatchOffset = 6u;
static const float kMinTraceDistance = 0.05f;
static const float kDownsampleDistanceSquared = 40.0f * 40.0f;
static const float kSpatialFilterMaxRadianceHitAngle = 0.2f;
static const float kMaxHalfFloat = 65504.0f;
static const uint kMaxDirectionHistorySamples = 8u;

// UE6 LumenRadianceCache.usf, GenerateUniformProbeTraceTilesCS (1D per-probe, no Level-2 supersampling).
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenRadianceCacheGenerateTilesMain(uint3 thread : SV_DispatchThreadID)
{
    LumenRadianceCacheTraceParams params = getParameters<LumenRadianceCacheTraceParams>();
    uint probeTraceIndex = thread.x;
    RWStructuredBuffer<uint> updateState = resolveUniform(params.updateState);
    if (probeTraceIndex >= min(updateState[kTraceProbeCountWord], params.maxProbesToTrace)) {
        return;
    }

    RadianceCacheTraceData trace = unpackProbeTraceData(resolveUniform(params.traceData)[probeTraceIndex]);
    LumenRadianceCacheClipmap clipmap = resolveUniform(params.clipmaps)[trace.clipmapIndex];
    float3 toCamera = params.cameraPosition - trace.worldCenter;
    float distanceFromCameraSq = dot(toCamera, toCamera);
    uint uniformLevel = (distanceFromCameraSq >= kDownsampleDistanceSquared || trace.forceDownsample) ? 0u : 1u;

    uint tileResolution = (clipmap.layout.z / kTraceTileSize / 2u) << uniformLevel;
    if (tileResolution == 0u) {
        tileResolution = 1u;
        uniformLevel = 1u;
    }
    uint numTraceTiles = tileResolution * tileResolution;
    uint globalTraceTileOffset;
    InterlockedAdd(updateState[kTraceTileCountWord], numTraceTiles, globalTraceTileOffset);

    RWStructuredBuffer<uint2> traceTiles = resolveUniform(params.traceTiles);
    for (uint tileIndex = 0u; tileIndex < numTraceTiles; ++tileIndex) {
        uint2 tile = uint2(tileIndex % tileResolution, tileIndex / tileResolution);
        uint packedTile = (tile.x & 0xffu) | ((tile.y & 0xffu) << 8u) | ((uniformLevel & 0xffu) << 16u);
        traceTiles[globalTraceTileOffset + tileIndex] = uint2(packedTile, probeTraceIndex);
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

// RC-7: pack radiance RGB (3x FP16) + UE6 R16_UINT depth metadata (hit/frontface/twoSided) into uint2.
uint2 packRawRadianceDepth(float3 radiance, LumenProbeDepth depth)
{
    uint rg = packHalf2x16(radiance.xy);
    uint b = packHalf2x16(float2(radiance.z, 0.0f)) & 0xffffu;
    return uint2(rg, b | (encodeLumenProbeDepth(depth) << 16u));
}

float3 unpackRawRadiance(uint2 packed)
{
    return float3(unpackHalf2x16ToFloat(packed.x), unpackHalf2x16ToFloat(packed.y & 0xffffu).x);
}

LumenProbeDepth unpackRawDepth(uint2 packed)
{
    return decodeLumenProbeDepth(packed.y >> 16u);
}

float3 accumulateDirectionRadiance(RWStructuredBuffer<uint2> rawAtlas, RWStructuredBuffer<uint> history,
    uint address, float3 radiance, float hitDistance, bool opaqueHit, uint hitClass, bool reset, float minTraceDistance)
{
    uint sampleCount = 0u;
    if (!reset) {
        uint previous = history[address];
        if ((previous & 0xffu) != 0u && (previous >> 8u) == hitClass) {
            uint2 oldPacked = rawAtlas[address];
            float3 oldRadiance = unpackRawRadiance(oldPacked);
            LumenProbeDepth oldDepth = unpackRawDepth(oldPacked);
            // Angular jitter changes hit depth along the same surface. Keep
            // nearby transitions out of the average and retain the new depth.
            float distanceTolerance = max(0.05f * min(hitDistance, oldDepth.hitDistance), 0.1f * minTraceDistance);
            bool depthCompatible = (!opaqueHit && !oldDepth.hit) ||
                (opaqueHit && oldDepth.hit && abs(hitDistance - oldDepth.hitDistance) <= distanceTolerance);
            if (depthCompatible && all(isfinite(oldRadiance))) {
                sampleCount = min(previous & 0xffu, kMaxDirectionHistorySamples - 1u);
                radiance = lerp(oldRadiance, radiance, rcp(float(sampleCount + 1u)));
            }
        }
    }
    history[address] = (hitClass << 8u) | (sampleCount + 1u);
    return radiance;
}

#if defined(METALLIC_LUMEN_WRC_SPARSE_CONTINUATION)
static const uint kContinuationTraceCountWord = 32u;
static const uint kContinuationCoveredHitCountWord = 33u;
static const float kContinuationMinTraceDistance = 0.10f;
static const float kContinuationSurfaceBias = 0.05f;
static const float kMaxContinuationHistorySamples = 16.0f;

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

#if defined(METALLIC_LUMEN_WRC_HWRT)
float4 traceSparseContinuationHardware(LumenRadianceCacheTraceParams params, LumenHardwareTraceScene scene,
#if defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK
    LumenHardwareMaterialScene matScene,
#endif
    float3 primaryDir, float minTraceDistance, LumenHardwareRayResult firstHit, uint3 random)
{
    bool eligible = firstHit.bHit && firstHit.bValidSurfaceCache &&
        firstHit.dominantCardIndex != 0xffffffffu && firstHit.hitDistance > minTraceDistance &&
        (firstHit.bFrontFace || firstHit.bTwoSided) &&
        dot(firstHit.geometryWorldNormal, primaryDir) < 0.0f;
    uint acceptedValues = uint(round(params.continuationProbability * 65536.0f));
    bool selected = eligible && random.x + acceptedValues >= 65536u;
    bool covered = false;
    float3 indirect = 0.0f;
    if (selected) {
        float3 normal = firstHit.geometryWorldNormal;
        float2 directionSample = (float2(random.yz) + 0.5f) * (1.0f / 65536.0f);
        float3 direction = openPBRLocalToWorld(openPBRMakeBasis(normal), openPBRSampleUnitHemisphereCosine(directionSample));
        float3 position = firstHit.hitPosition + (normal + direction) * kContinuationSurfaceBias;
        LumenHardwareRayInput secondRay;
        secondRay.origin = position;
        secondRay.tMin = kContinuationMinTraceDistance;
        secondRay.direction = direction;
        secondRay.tMax = params.maxTraceDistance;
        secondRay.surfaceCacheBias = 0.0f;
        secondRay.minSurfaceCacheDistance = kContinuationMinTraceDistance;
        secondRay.instanceMask = 0xffu;
        secondRay.avoidSelfIntersections = true;
        secondRay.sampleSurfaceCache = true;
        secondRay.forceHitLighting = false;
#if defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK
        LumenHardwareRayResult secondHit = traceLumenHardwareRaySurfaceCache(scene, matScene, secondRay);
#else
        LumenHardwareRayResult secondHit = traceLumenHardwareRaySurfaceCache(scene, secondRay);
#endif
        covered = secondHit.bHit && secondHit.bValidSurfaceCache && secondHit.hitDistance > kContinuationMinTraceDistance;
        if (covered) {
            float3 albedo = coveredCardAlbedo(resolveUniform(params.cardAlbedo), scene.cache.sampler,
                firstHit.cardAtlasUV, firstHit.cardTexelWeights);
            indirect = secondHit.radiance * albedo * (65536.0f / float(acceptedValues));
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
#endif

float3 accumulateContinuation(RWStructuredBuffer<uint2> rawAtlas, RWStructuredBuffer<uint2> history,
    uint address, float4 sample, float hitDistance, bool reset, float minTraceDistance)
{
    float count = 0.0f;
    if (sample.w > 0.0f) {
        if (!reset) {
            float4 previous = unpackRadianceDepth(history[address]);
            if (previous.w > 0.0f) {
                LumenProbeDepth priorDepth = unpackRawDepth(rawAtlas[address]);
                float tolerance = max(0.05f * min(hitDistance, priorDepth.hitDistance), 0.1f * minTraceDistance);
                if (priorDepth.hit && abs(hitDistance - priorDepth.hitDistance) <= tolerance) {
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

// UE6 LumenRadianceCache.usf / LumenRadianceCacheHardwareRayTracing.usf: direct register write, no LDS/splat.
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenRadianceCacheTraceMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
#if defined(METALLIC_LUMEN_WRC_HWRT)
    LumenHardwareRadianceCacheTraceParams hwParams = getParameters<LumenHardwareRadianceCacheTraceParams>();
    LumenRadianceCacheTraceParams params = hwParams.trace;
#else
    LumenRadianceCacheTraceParams params = getParameters<LumenRadianceCacheTraceParams>();
#endif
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
    if (any(traceTexel >= traceResolution)) {
        return;
    }

    // The uniform tile allocator issues only complete 8x8 tiles. It uses level
    // one if a half-resolution probe would produce zero trace tiles.
#if defined(METALLIC_LUMEN_WRC_PROGRESSIVE)
    const bool progressive = true;
#else
    const bool progressive = false;
#endif
    // UE6 GetProbeTraceTexelOffset: aim half-res traces at the top-left sub-texel center (0.25, 0.25)
    // so upgrading to full resolution keeps a quarter of the texels aligned.
    float2 directionOffset = traceResolution < probeResolution ? float2(0.25f) : float2(0.5f);
    if (progressive && traceResolution >= probeResolution) {
        uint seed = (params.frameNumber * 0x9e3779b9u) ^ trace.probeIndex;
        directionOffset = (float2(lumenRand3DPCG16(int3(traceTexel, seed)).xy) + 0.5f) * (1.0f / 65536.0f);
    }
    float2 probeUV = (float2(traceTexel) + directionOffset) / float(traceResolution);
    float3 direction = lumenEquiAreaSphericalMapping(probeUV);
    float minTraceDistance = max(kMinTraceDistance, clipmap.traceSettings.x);
#if defined(METALLIC_LUMEN_WRC_HWRT)
    LumenHardwareTraceScene hwScene = resolveLumenHardwareTraceScene(hwParams.hwScene);
    LumenHardwareRayInput hwRay;
    hwRay.origin = trace.worldCenter;
    hwRay.tMin = minTraceDistance;
    hwRay.direction = direction;
    hwRay.tMax = max(params.maxTraceDistance, minTraceDistance);
    hwRay.surfaceCacheBias = 0.0f;
    hwRay.minSurfaceCacheDistance = 0.0f;
    hwRay.instanceMask = 0xffu;
    // UE6 LumenRadianceCacheHardwareRayTracing.usf:334: disable backface culling / self-hit skip
    // so probes inside walls record bFrontFace=false (rejected by RC-7 Filter) without leaking.
    hwRay.avoidSelfIntersections = false;
    hwRay.sampleSurfaceCache = true;
    hwRay.forceHitLighting = false;
#if defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK
    LumenHardwareMaterialScene hwMatScene = resolveLumenHardwareMaterialScene(hwParams.hwMaterial);
    LumenHardwareRayResult hwHit = traceLumenHardwareRaySurfaceCache(hwScene, hwMatScene, hwRay);
#else
    LumenHardwareRayResult hwHit = traceLumenHardwareRaySurfaceCache(hwScene, hwRay);
#endif
#if defined(METALLIC_LUMEN_WRC_SPARSE_CONTINUATION)
    int3 worldCell = int3(floor(trace.worldCenter / clipmap.cornerAndCellSize.w + 0.25f));
    uint3 random = lumenRand3DPCG16(worldCell * int(traceResolution) +
        int3(traceTexel, params.frameNumber * 0x9e3779b9u + trace.clipmapIndex));
#if defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK
    float4 continuation = traceSparseContinuationHardware(params, hwScene, hwMatScene, direction, minTraceDistance, hwHit, random);
#else
    float4 continuation = traceSparseContinuationHardware(params, hwScene, direction, minTraceDistance, hwHit, random);
#endif
#endif
    const bool opaqueHit = hwHit.bHit;
    const bool sampleHitRadiance = opaqueHit;
    float3 radiance = sampleHitRadiance
        ? hwHit.radiance
        : sampleLumenSky(params.sky, direction, float(traceResolution));
    float hitDistance = min(opaqueHit ? hwHit.hitDistance : params.maxTraceDistance, 65503.0f);
    // RC-7 + RC-11: write genuine hardware frontface & two-sided metadata into R16_UINT depth.
    LumenProbeDepth probeDepth = {hitDistance, opaqueHit, hwHit.bFrontFace, hwHit.bTwoSided};
    uint hitClass = progressive
        ? ((uint(opaqueHit) << 8u) | (uint(hwHit.bValidSurfaceCache) << 2u) |
           (uint(hwHit.bFrontFace) << 1u) | uint(hwHit.bTwoSided))
        : 0u;
#else
    LumenGlobalTraceScene scene = resolveLumenGlobalTraceScene(params.scene, params.gdfClipmapCount);
    LumenGlobalTraceRay ray = {float4(trace.worldCenter, minTraceDistance), float4(direction, params.maxTraceDistance)};
#if defined(METALLIC_LUMEN_WRC_SPARSE_CONTINUATION)
    float4 cardWeights;
    LumenGlobalTraceResult hit = traceLumenRadianceCacheGlobalRayWithCardWeights(scene, ray, cardWeights);
    // Even grids center probes at integers and odd grids at half integers.
    int3 worldCell = int3(floor(trace.worldCenter / clipmap.cornerAndCellSize.w + 0.25f));
    uint3 random = lumenRand3DPCG16(worldCell * int(traceResolution) +
        int3(traceTexel, params.frameNumber * 0x9e3779b9u + trace.clipmapIndex));
    float4 continuation = traceSparseContinuation(params, scene, ray, hit, cardWeights, random);
#else
    LumenGlobalTraceResult hit = traceLumenRadianceCacheGlobalRay(scene, ray);
#endif
    const bool opaqueHit = hit.state.x == kGlobalDistanceFieldHit;
    // LumenSoftwareRayTracing.ush, the cache's bZeroRadianceIfRayStartsInsideGeometry branch.
    const bool sampleHitRadiance = opaqueHit && hit.metrics.x > minTraceDistance;
    float3 radiance = sampleHitRadiance
        ? hit.radiance.xyz
        : (!opaqueHit ? sampleLumenSky(params.sky, direction, float(traceResolution)) : 0.0f);
    float hitDistance = min(opaqueHit ? hit.metrics.x : params.maxTraceDistance, 65503.0f);
    LumenProbeDepth probeDepth = {hitDistance, opaqueHit, true, false};
    uint hitClass = progressive ? ((hit.state.x << 8u) | (hit.state.w << 1u) | uint(sampleHitRadiance)) : 0u;
#endif

    RWStructuredBuffer<uint2> rawAtlas = resolveUniform(params.rawAtlas);
    if (traceResolution < probeResolution) {
        uint upsampleFactor = probeResolution / traceResolution;
        uint2 probeTexelBase = traceTexel * upsampleFactor;
#if defined(METALLIC_LUMEN_WRC_SPARSE_CONTINUATION)
        radiance = min(radiance + continuation.xyz, kMaxHalfFloat);
#endif
        uint2 packedSample = packRawRadianceDepth(radiance, probeDepth);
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
        uint address = rawProbeAddress(trace.probeIndex, traceTexel, probeResolution);
        if (progressive) {
            radiance = accumulateDirectionRadiance(rawAtlas, resolveUniform(params.directionHistory), address,
                radiance, hitDistance, opaqueHit, hitClass, trace.resetDirectionHistory, minTraceDistance);
        }
#if defined(METALLIC_LUMEN_WRC_SPARSE_CONTINUATION)
        radiance = min(radiance + accumulateContinuation(rawAtlas, resolveUniform(params.continuationHistory),
            address, continuation, hitDistance, trace.resetDirectionHistory, minTraceDistance), kMaxHalfFloat);
#endif
        rawAtlas[address] = packRawRadianceDepth(radiance, probeDepth);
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
    float depth = unpackRawDepth(atlas[rawProbeAddress(probeIndex, occlusionTexel, probeResolution)]).hitDistance;
    return depth * depth >= distanceSq;
}

// UE6 LumenRadianceCache.usf, FilterProbeRadianceWithGatherCS (hit-point reprojection + R16_UINT depth +
// post-filter temporal EMA + blue-noise stochastic quantization + compact TempRadianceAtlas).
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenRadianceCacheFilterMain(uint3 thread : SV_DispatchThreadID)
{
    LumenRadianceCacheTraceParams params = getParameters<LumenRadianceCacheTraceParams>();
    uint probeTraceIndex = params.probeTraceOffset + thread.z;
    if (probeTraceIndex >= params.maxProbesToTrace) {
        return;
    }
    RadianceCacheTraceData trace = unpackProbeTraceData(resolveUniform(params.traceData)[probeTraceIndex]);
    LumenRadianceCacheClipmap clipmap = resolveUniform(params.clipmaps)[trace.clipmapIndex];
    uint probeResolution = clipmap.layout.z;
    uint2 texel = thread.xy;
    if (any(texel >= probeResolution)) {
        return;
    }

    RWStructuredBuffer<uint2> rawAtlas = resolveUniform(params.rawAtlas);
    uint atlasAddress = rawProbeAddress(trace.probeIndex, texel, probeResolution);
    uint2 rawPacked = rawAtlas[atlasAddress];
    float3 radiance = unpackRawRadiance(rawPacked);
    LumenProbeDepth selfDepth = unpackRawDepth(rawPacked);
    float hitDistance = selfDepth.hitDistance;
    float totalWeight = 1.0f;
    float2 probeUV = (float2(texel) + 0.5f) / float(probeResolution);
    float3 direction = lumenEquiAreaSphericalMapping(probeUV);
    float probeTMin = clipmap.traceSettings.x;
    float occlusionTestOffset = 2.0f * (probeTMin == 0.0f ? clipmap.cornerAndCellSize.w : probeTMin);
    float3 probeHitPosition = trace.worldCenter + direction * hitDistance;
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
                // The screen-probe radiance permutation has CalculateIrradiance disabled, so UE's offsets are zero.
                float3 neighborWorldPosition = lumenRadianceProbeWorldPosition(uint3(neighbor), clipmap);
                float3 neighborToProbeHit = probeHitPosition - neighborWorldPosition;
                float neighborToProbeHitDist = length(neighborToProbeHit);
                if (neighborToProbeHitDist > max(probeTMin, 1e-4f)) {
                    float3 neighborDir = neighborToProbeHit / neighborToProbeHitDist;
                    uint2 neighborTexel = directionTexel(neighborDir, probeResolution);
                    uint2 neighborPacked = rawAtlas[rawProbeAddress(neighborIndex, neighborTexel, probeResolution)];
                    LumenProbeDepth neighborDepth = unpackRawDepth(neighborPacked);
                    float occlusionWeight = (neighborDepth.frontface || neighborDepth.twoSided) ? 1.0f : 0.0f;
                    if (occlusionWeight > 0.0f) {
                        float3 neighborOcclusionTestPosition = neighborWorldPosition + occlusionTestOffset * direction;
                        float3 toNeighborOcclusionPosition = neighborOcclusionTestPosition - trace.worldCenter;
                        float3 occlusionTestPosition = trace.worldCenter + occlusionTestOffset * direction;
                        float3 toOcclusionPosition = occlusionTestPosition - neighborWorldPosition;
                        occlusionWeight = radianceCacheProbeSeesPoint(rawAtlas, trace.probeIndex, probeResolution,
                            toNeighborOcclusionPosition) && radianceCacheProbeSeesPoint(rawAtlas, neighborIndex, probeResolution,
                            toOcclusionPosition) ? 1.0f : 0.0f;
                    }
                    float3 neighborHitPosition = neighborWorldPosition + neighborDir * neighborDepth.hitDistance;
                    float3 toNeighborHit = neighborHitPosition - trace.worldCenter;
                    float toNeighborHitLength = length(toNeighborHit);
                    if (toNeighborHitLength > 0.0f && occlusionWeight > 0.0f) {
                        float neighborAngle = radianceCacheAcosFast(clamp(dot(toNeighborHit, direction) / toNeighborHitLength, -1.0f, 1.0f));
                        float angleWeight = 1.0f - saturate(neighborAngle / kSpatialFilterMaxRadianceHitAngle);
                        float weight = angleWeight * occlusionWeight;
                        radiance += unpackRawRadiance(neighborPacked) * weight;
                        totalWeight += weight;
                    }
                }
            }
        }
    }

    float3 filteredLighting = radiance / totalWeight;
    uint2 probeAtlasCoord = lumenRadianceProbeAtlasCoord(trace.probeIndex, clipmap.layout.w);
    // UE6 UpdateProbeLightingHistory (LumenRadianceCache.usf:827-836,980-984).
    float newDataAlpha = trace.resetDirectionHistory ? 1.0f : params.newDataTemporalWeight;
    if (newDataAlpha < 1.0f && params.radianceAtlasRead.index != 0xffffffffu) {
        uint2 finalAtlasCoord = probeAtlasCoord * (probeResolution + 2u) + 1u + texel;
        float3 historyLighting = resolveUniform(params.radianceAtlasRead).Load(int3(finalAtlasCoord, 0)).xyz;
        if (all(isfinite(historyLighting))) {
            filteredLighting = lerp(historyLighting, filteredLighting, newDataAlpha);
        }
    }
    if (!all(isfinite(filteredLighting))) {
        filteredLighting = 0.0f;
    }
    if (params.blueNoiseScalar.index != 0xffffffffu) {
        float randomScalar = lumenProbeBlueNoiseScalar(resolveUniform(params.blueNoiseScalar),
            probeAtlasCoord * probeResolution + texel, params.frameNumber & 7u);
        // RGBA16Sfloat has 10 mantissa bits (UE6 QuantizeForFloatRenderTarget).
        filteredLighting = lumenQuantizeForFloatRenderTarget(filteredLighting, randomScalar, float3(1.0f / 1024.0f));
    }
    resolveUniform(params.filteredAtlas)[rawProbeAddress(thread.z, texel, probeResolution)] =
        packRadianceDepth(filteredLighting, 0.0f);
}

// UE6 LumenRadianceCache.usf, FixupBordersAndGenerateMipsCS at the default single mip (reading compact TempRadianceAtlas).
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenRadianceCacheBordersMain(uint3 thread : SV_DispatchThreadID)
{
    LumenRadianceCacheTraceParams params = getParameters<LumenRadianceCacheTraceParams>();
    uint probeTraceIndex = params.probeTraceOffset + thread.z;
    if (probeTraceIndex >= params.maxProbesToTrace) {
        return;
    }
    RadianceCacheTraceData trace = unpackProbeTraceData(resolveUniform(params.traceData)[probeTraceIndex]);
    LumenRadianceCacheClipmap clipmap = resolveUniform(params.clipmaps)[trace.clipmapIndex];
    uint probeResolution = clipmap.layout.z;
    const uint border = 1u;
    uint finalProbeResolution = probeResolution + 2u * border;
    uint2 finalProbeTexel = thread.xy;
    if (any(finalProbeTexel >= finalProbeResolution)) {
        return;
    }

    uint2 texel = wrapOctahedralBorder(finalProbeTexel, finalProbeResolution, border);
    uint2 probeAtlasCoord = lumenRadianceProbeAtlasCoord(trace.probeIndex, clipmap.layout.w);
    uint2 finalAtlasCoord = finalProbeTexel + finalProbeResolution * probeAtlasCoord;
    uint2 packedRadiance = resolveUniform(params.filteredAtlas)[rawProbeAddress(thread.z, texel, probeResolution)];
    resolveUniform(params.radianceAtlas)[finalAtlasCoord] = float4(unpackRadianceDepth(packedRadiance).xyz, 0.0f);
}
