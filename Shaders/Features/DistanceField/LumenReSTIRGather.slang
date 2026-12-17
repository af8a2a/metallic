#language slang 2026
module LumenReSTIRGather;

import ShaderCore;
import ParameterRoot;
import ScenePathMath;
import LumenProbeMath;
import LumenProbeIntegration;
import LumenReflectionSampling;
#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
import LumenHardwareRayTracing;
import LumenSky;
import LumenHeightFog;
import LumenRadianceCache;
import LumenRadianceCacheInterpolation;
#endif
import LumenReSTIRReservoir;
import LumenScreenTrace;
#if defined(METALLIC_LUMEN_RESTIR_EXPORT_NRD) && METALLIC_LUMEN_RESTIR_EXPORT_NRD
import NRDEncoding;
#endif

using Metallic;
using Metallic.ScenePath;
using Metallic.Lumen;
#if defined(METALLIC_LUMEN_RESTIR_EXPORT_NRD) && METALLIC_LUMEN_RESTIR_EXPORT_NRD
using Metallic.Interop.NRDEncoding;
#endif

static const uint kRestirTraceFlagHasWRC      = 1u << 0u;
static const uint kRestirTraceFlagHeightFog   = 1u << 1u;

static const uint kRestirTemporalFlagHistoryValid   = 1u << 0u;
static const uint kRestirTemporalFlagHasPrevPos     = 1u << 1u;
static const uint kRestirTemporalFlagEnabled        = 1u << 2u;

static const uint kRestirVisibilityNone       = 0u;
static const uint kRestirVisibilityScreenHZB  = 1u;
static const uint kRestirVisibilityHwrtFinal  = 2u;
static const uint kRestirVisibilityHwrtLazy   = 3u;

static const uint kRestirUpsampleJitteredBilinear = 0u;
static const uint kRestirUpsampleSpiral           = 1u;
static const uint kRestirUpsamplePassthrough      = 2u;

static const uint kRestirUpsampleFlagWriteIrradiance  = 1u << 0u;
static const uint kRestirUpsampleFlagWriteRoughSpec   = 1u << 1u;
static const uint kRestirUpsampleFlagWriteVariance    = 1u << 2u;
static const uint kRestirUpsampleFlagWriteDebug       = 1u << 3u;
static const uint kRestirUpsampleFlagFastUpdate       = 1u << 4u;
static const uint kRestirUpsampleFlagHasPrevPos       = 1u << 5u;
static const uint kRestirUpsampleFlagHistoryValid     = 1u << 6u;
static const uint kRestirUpsampleFlagWriteColor       = 1u << 7u;

static const float kRestirDisocclusionVarianceCap = 0.9f;

#if (defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT) && \
    ((defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK) || \
     (defined(METALLIC_LUMEN_HWRT_HIT_LIGHTING) && METALLIC_LUMEN_HWRT_HIT_LIGHTING))
#define METALLIC_LUMEN_RESTIR_HWRT_MATERIAL 1
#endif

// Compact 8-byte downsampled receiver geometry (RG32Uint):
//   .x = asuint(linearViewDepth) (<= 0.0f marks sky/invalid)
//   .y = packRestirOct16(worldNormal)
uint2 packRestirDownsampledGeom(float linearDepth, float3 worldNormal)
{
    return uint2(asuint(linearDepth), packRestirOct16(worldNormal));
}

bool unpackRestirDownsampledGeom(uint2 packed, out float linearDepth, out float3 worldNormal)
{
    linearDepth = asfloat(packed.x);
    if (linearDepth <= 0.0f) {
        worldNormal = float3(0.0f);
        return false;
    }
    worldNormal = unpackRestirOct16(packed.y);
    return true;
}

float3 restirWorldPosFromDepth(
    ScreenTraceProjection proj, uint2 reservoirCoord, uint temporalIndex,
    uint downsampleFactor, uint2 viewSize, float linearDepth)
{
    uint2 screenCoord = restirScreenCoordFromReservoir(reservoirCoord, temporalIndex, downsampleFactor, viewSize);
    float2 screenUV = (float2(screenCoord) + 0.5f) / float2(viewSize);
    return screenTraceScreenToWorld(proj, screenTraceScreenPosition(screenUV), linearDepth);
}

#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
// 256 bytes (336 bytes with hwMaterial), 16-byte aligned (hwTrace at offset 0, heightFog at offset 64).
struct LumenReSTIRValidateParams
{
    LumenHardwareTraceBindings hwTrace;
    LumenHeightFogParams heightFog;
    LumenSkyParameters sky;
    ResourceHandle<Texture2D<uint4>> prevReservoirGeom;
    ResourceHandle<Texture2D<float4>> prevReservoirRadiance;
    ResourceHandle<Texture2D<uint2>> prevDownsampledGeom;
    ResourceHandle<RWTexture2D<uint4>> outReservoirGeom;
    ResourceHandle<RWTexture2D<float4>> outReservoirRadiance;
    ResourceHandle<StructuredBuffer<uint>> cacheIndirection;
    ResourceHandle<StructuredBuffer<LumenRadianceCacheClipmap>> cacheClipmaps;
    ResourceHandle<Texture2D<float4>> cacheRadiance;
    ResourceHandle<StructuredBuffer<ViewConstants>> view;
    uint width;
    uint height;
    uint reservoirWidth;
    uint reservoirHeight;
    uint downsampleFactor;
    uint prevTemporalIndex;
    uint flags;
    float maxTraceDistance;
    float maxRayIntensity;
    float rayBias;
    float minSurfaceCacheDistance;
#if defined(METALLIC_LUMEN_RESTIR_HWRT_MATERIAL)
    LumenHardwareMaterialBindings hwMaterial;
#endif
};

// 256 bytes (336 bytes with hwMaterial), 16-byte aligned.
struct LumenReSTIRInitialSampleParams
{
    LumenHardwareTraceBindings hwTrace;
    LumenHeightFogParams heightFog;
    LumenSkyParameters sky;
    ResourceHandle<Texture2D<float4>> position;
    ResourceHandle<Texture2D<float4>> normal;
    ResourceHandle<Texture2D<float2>> blueNoiseVec2;
    ResourceHandle<RWTexture2D<uint2>> outDownsampledGeom;
    ResourceHandle<RWTexture2D<uint4>> outReservoirGeom;
    ResourceHandle<RWTexture2D<float4>> outReservoirRadiance;
    ResourceHandle<StructuredBuffer<uint>> cacheIndirection;
    ResourceHandle<StructuredBuffer<LumenRadianceCacheClipmap>> cacheClipmaps;
    ResourceHandle<Texture2D<float4>> cacheRadiance;
    uint width;
    uint height;
    uint reservoirWidth;
    uint reservoirHeight;
    uint downsampleFactor;
    uint temporalIndex;
    uint flags;
    float maxTraceDistance;
    float maxRayIntensity;
    float rayBias;
    float minSurfaceCacheDistance;
#if defined(METALLIC_LUMEN_RESTIR_HWRT_MATERIAL)
    LumenHardwareMaterialBindings hwMaterial;
#endif
};
#endif

// 112 bytes, 16-byte aligned.
struct LumenReSTIRTemporalResampleParams
{
    ResourceHandle<Texture2D<uint4>> initReservoirGeom;
    ResourceHandle<Texture2D<float4>> initReservoirRadiance;
    ResourceHandle<Texture2D<uint2>> downsampledGeom;
    ResourceHandle<Texture2D<uint4>> prevReservoirGeom;
    ResourceHandle<Texture2D<float4>> prevReservoirRadiance;
    ResourceHandle<Texture2D<uint2>> prevDownsampledGeom;
    ResourceHandle<Texture2D<float4>> previousPosition;
    ResourceHandle<Texture2D<float>> blueNoiseScalar;
    ResourceHandle<StructuredBuffer<ViewConstants>> view;
    ResourceHandle<RWTexture2D<uint4>> outReservoirGeom;
    ResourceHandle<RWTexture2D<float4>> outReservoirRadiance;
    uint width;
    uint height;
    uint reservoirWidth;
    uint reservoirHeight;
    uint prevReservoirWidth;
    uint prevReservoirHeight;
    uint downsampleFactor;
    uint temporalIndex;
    uint prevTemporalIndex;
    uint flags;
    float maxTemporalM;
    float planeErrorThreshold;
    float normalDotThreshold;
    float globalLightingFastUpdate;
    uint padding0;
    uint padding1;
    uint padding2;
};

// 112 bytes, 16-byte aligned (pure compute base without HWRT bindings).
struct LumenReSTIRSpatialResampleBaseParams
{
    ResourceHandle<Texture2D<uint4>> inReservoirGeom;
    ResourceHandle<Texture2D<float4>> inReservoirRadiance;
    ResourceHandle<Texture2D<uint2>> downsampledGeom;
    ResourceHandle<Texture2D<float>> blueNoiseScalar;
    ResourceHandle<StructuredBuffer<ViewConstants>> view;
    ResourceHandle<RWTexture2D<uint4>> outReservoirGeom;
    ResourceHandle<RWTexture2D<float4>> outReservoirRadiance;
    ResourceHandle<StructuredBuffer<float>> closestHZB;
    ResourceHandle<StructuredBuffer<LumenScreenTraceView>> traceView;
    uint width;
    uint height;
    uint reservoirWidth;
    uint reservoirHeight;
    uint downsampleFactor;
    uint temporalIndex;
    uint passIndex;
    uint numPasses;
    uint numSamples;
    uint visibilityMode;
    uint flags;
    float kernelRadiusFraction;
    float planeErrorThreshold;
    float normalDotThreshold;
    float maxSpatialM;
    float rayBias;
    float screenTraceRelativeDepthThickness;
    float screenOcclusionMaxDistance;
    uint padding0;
};

#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
// 176 bytes (256 bytes with hwMaterial), 16-byte aligned (hwTrace at offset 0).
struct LumenReSTIRSpatialResampleHwrtParams
{
    LumenHardwareTraceBindings hwTrace;
    LumenReSTIRSpatialResampleBaseParams base;
#if defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK
    LumenHardwareMaterialBindings hwMaterial;
#endif
};
#endif

// 128 bytes (160 bytes with NRD export), 16-byte aligned.
struct LumenReSTIRUpsampleParams
{
    ResourceHandle<Texture2D<uint4>> reservoirGeom;
    ResourceHandle<Texture2D<float4>> reservoirRadiance;
    ResourceHandle<Texture2D<uint2>> downsampledGeom;
    ResourceHandle<Texture2D<float4>> position;
    ResourceHandle<Texture2D<float4>> normal;
    ResourceHandle<Texture2D<float4>> diffuse;
    ResourceHandle<Texture2D<float4>> directColor;
    ResourceHandle<Texture2D<float4>> specular;
    ResourceHandle<Texture2D<float>> blueNoiseScalar;
    ResourceHandle<StructuredBuffer<ViewConstants>> view;
    ResourceHandle<RWTexture2D<float4>> outIndirectDiffuse;
    ResourceHandle<RWTexture2D<float4>> outIndirectIrradiance;
    ResourceHandle<RWTexture2D<float4>> outRoughSpecular;
    ResourceHandle<RWTexture2D<float4>> outColor;
    ResourceHandle<RWTexture2D<float>> outResolveVariance;
    ResourceHandle<RWTexture2D<float4>> outDebug;
    uint width;
    uint height;
    uint reservoirWidth;
    uint reservoirHeight;
    uint downsampleFactor;
    uint temporalIndex;
    uint upsampleMethod;
    uint numSamples;
    uint flags;
    float kernelSize;
    float depthWeightScale;
    float normalWeightPower;
    float maxRayIntensity;
    uint padding0;
    uint padding1;
    uint padding2;
#if defined(METALLIC_LUMEN_RESTIR_EXPORT_NRD) && METALLIC_LUMEN_RESTIR_EXPORT_NRD
    ResourceHandle<Texture2D<float4>> previousPosition;
    ResourceHandle<RWTexture2D<float4>> outNrdNoisyDiffuse;
    ResourceHandle<RWTexture2D<float4>> outNrdNoisySpecular;
    ResourceHandle<RWTexture2D<float4>> outNrdNormalRoughness;
    ResourceHandle<RWTexture2D<float4>> outNrdMotionVectors;
    ResourceHandle<RWTexture2D<float>> outNrdViewZ;
    float maxTraceDistance;
    uint nrdPad0;
#endif
};

float3 clampRestirRadiance(float3 radiance, float maxRayIntensity)
{
    radiance = max(radiance, float3(0.0f));
    radiance = select(isfinite(radiance), radiance, float3(0.0f));
    float maxComponent = max(radiance.x, max(radiance.y, radiance.z));
    if (maxRayIntensity > 0.0f && maxComponent > maxRayIntensity) {
        radiance *= maxRayIntensity / maxComponent;
    }
    return radiance;
}

#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
LumenReSTIRSample traceRestirSample(
    LumenHardwareTraceScene hwScene,
#if defined(METALLIC_LUMEN_RESTIR_HWRT_MATERIAL)
    LumenHardwareMaterialScene matScene,
#endif
    LumenSkyParameters sky,
    LumenHeightFogParams heightFog,
    ResourceHandle<StructuredBuffer<uint>> cacheIndirection,
    ResourceHandle<StructuredBuffer<LumenRadianceCacheClipmap>> cacheClipmaps,
    ResourceHandle<Texture2D<float4>> cacheRadiance,
    uint traceFlags,
    float3 receiverPos,
    float receiverDepth,
    float3 receiverNormal,
    float3 rayDirection,
    float maxTraceDistance,
    float maxRayIntensity,
    float rayBias,
    float minSurfaceCacheDistance)
{
    float effectiveMaxDist = maxTraceDistance;
    bool wrcValid = false;
    LumenRadianceCacheCoverage wrcCoverage = {};
    if ((traceFlags & kRestirTraceFlagHasWRC) != 0u) {
        LumenRadianceCacheInputs cacheInputs = {
            resolveUniform(cacheIndirection),
            resolveUniform(cacheClipmaps),
            resolveUniform(cacheRadiance),
            hwScene.cache.sampler
        };
        wrcCoverage = getLumenRadianceCacheCoverage(cacheInputs, receiverPos);
        if (wrcCoverage.valid) {
            effectiveMaxDist = min(effectiveMaxDist, wrcCoverage.minTraceDistance);
            wrcValid = true;
        }
    }

    // Distance-adaptive normal bias (UE6 ApplyRayBias): prevents normal-map/FP32 self-hits on distant large-scale meshes.
    const float normalBias = max(rayBias, min(max(receiverDepth, 0.0f) * 0.0015f, 0.05f));
    LumenHardwareRayInput rayInput;
    rayInput.origin = receiverPos + receiverNormal * normalBias;
    rayInput.tMin = normalBias * 0.5f;
    rayInput.direction = rayDirection;
    rayInput.tMax = max(effectiveMaxDist, rayInput.tMin + 0.001f);
    rayInput.surfaceCacheBias = 0.0f; // use scene.defaultSurfaceCacheBias
    rayInput.minSurfaceCacheDistance = minSurfaceCacheDistance;
    rayInput.instanceMask = 0xffu;
    rayInput.avoidSelfIntersections = true;
    rayInput.sampleSurfaceCache = true;
    rayInput.forceHitLighting = false;

#if defined(METALLIC_LUMEN_RESTIR_HWRT_MATERIAL)
    LumenHardwareRayResult hit = traceLumenHardwareRaySurfaceCache(hwScene, matScene, rayInput);
#else
    LumenHardwareRayResult hit = traceLumenHardwareRaySurfaceCache(hwScene, rayInput);
#endif

    LumenReSTIRSample sample = {};
    sample.rayDirection = rayDirection;
    sample.flags = kRestirFlagValid;

    float3 lighting = float3(0.0f);
    if (hit.bHit) {
        sample.flags |= kRestirFlagHit;
        if (hit.bIsMoving) {
            sample.flags |= kRestirFlagMoving;
        }
        // Account for origin bias offset along the ray so receiverPos + dir * dist lands on hitPosition.
        float3 toHit = hit.hitPosition - receiverPos;
        float dist = length(toHit);
        sample.hitDistance = dist > 1e-4f ? dist : hit.hitDistance;
        sample.hitNormal = hit.geometryWorldNormal;
        lighting = (hit.bFrontFace || hit.bTwoSided) ? hit.radiance : float3(0.0f);
        if ((traceFlags & kRestirTraceFlagHeightFog) != 0u) {
            lighting = applyLumenHeightFog(lighting, heightFog, receiverPos, rayDirection, sample.hitDistance, true);
        }
    } else if (wrcValid) {
        sample.flags |= kRestirFlagWRC;
        sample.hitDistance = effectiveMaxDist;
        sample.hitNormal = -rayDirection;
        LumenRadianceCacheInputs cacheInputs = {
            resolveUniform(cacheIndirection),
            resolveUniform(cacheClipmaps),
            resolveUniform(cacheRadiance),
            hwScene.cache.sampler
        };
        lighting = sampleLumenRadianceCache(cacheInputs, wrcCoverage, receiverPos, rayDirection);
        if ((traceFlags & kRestirTraceFlagHeightFog) != 0u) {
            lighting = applyLumenHeightFog(lighting, heightFog, receiverPos, rayDirection, sample.hitDistance, false);
        }
    } else {
        sample.hitDistance = maxTraceDistance;
        sample.hitNormal = -rayDirection;
        lighting = sampleLumenSky(sky, rayDirection);
        if ((traceFlags & kRestirTraceFlagHeightFog) != 0u) {
            lighting = applyLumenHeightFog(lighting, heightFog, receiverPos, rayDirection, sample.hitDistance, false);
        }
    }

    sample.outgoingRadiance = clampRestirRadiance(lighting, maxRayIntensity);
    return sample;
}

// ============================================================================
// Stage 0: Periodic Hardware Validation of Temporal Reservoir History
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReSTIRValidateMain(uint3 thread : SV_DispatchThreadID)
{
    LumenReSTIRValidateParams params = getParameters<LumenReSTIRValidateParams>();
    const uint2 coord = thread.xy;
    if (any(coord >= uint2(params.reservoirWidth, params.reservoirHeight))) {
        return;
    }

    Texture2D<uint4> prevGeom = resolveUniform(params.prevReservoirGeom);
    Texture2D<float4> prevRad = resolveUniform(params.prevReservoirRadiance);
    RWTexture2D<uint4> outGeom = resolveUniform(params.outReservoirGeom);
    RWTexture2D<float4> outRad = resolveUniform(params.outReservoirRadiance);

    LumenReSTIRReservoir history = loadRestirReservoir(prevGeom, prevRad, coord);
    float histDepth = 0.0f;
    float3 histNormal = float3(0.0f);
    if (!unpackRestirDownsampledGeom(resolveUniform(params.prevDownsampledGeom).Load(int3(coord, 0)), histDepth, histNormal) ||
        history.M <= 0.0f || (history.sample.flags & kRestirFlagValid) == 0u) {
        storeRestirReservoir(outGeom, outRad, coord, initEmptyRestirReservoir());
        return;
    }

    ViewConstants view = resolveUniform(params.view)[0];
    ScreenTraceProjection prevProj = makeScreenTraceProjection(view.previous, view.jitter.zw);
    float3 histWorldPos = restirWorldPosFromDepth(
        prevProj, coord, params.prevTemporalIndex, params.downsampleFactor, uint2(params.width, params.height), histDepth);

    LumenHardwareTraceScene hwScene = resolveLumenHardwareTraceScene(params.hwTrace);
#if defined(METALLIC_LUMEN_RESTIR_HWRT_MATERIAL)
    LumenHardwareMaterialScene matScene = resolveLumenHardwareMaterialScene(params.hwMaterial);
    LumenReSTIRSample fresh = traceRestirSample(
        hwScene, matScene, params.sky, params.heightFog,
        params.cacheIndirection, params.cacheClipmaps, params.cacheRadiance,
        params.flags,
        histWorldPos, histDepth, histNormal, history.sample.rayDirection,
        params.maxTraceDistance, params.maxRayIntensity,
        params.rayBias, params.minSurfaceCacheDistance);
#else
    LumenReSTIRSample fresh = traceRestirSample(
        hwScene, params.sky, params.heightFog,
        params.cacheIndirection, params.cacheClipmaps, params.cacheRadiance,
        params.flags,
        histWorldPos, histDepth, histNormal, history.sample.rayDirection,
        params.maxTraceDistance, params.maxRayIntensity,
        params.rayBias, params.minSurfaceCacheDistance);
#endif

    const bool oldHit = restirSampleIsFiniteHit(history.sample);
    const bool newHit = restirSampleIsFiniteHit(fresh);
    const float oldDist = max(history.sample.hitDistance, 0.01f);
    const bool sameHitPoint = (oldHit == newHit) &&
        (!oldHit || (abs(fresh.hitDistance - history.sample.hitDistance) / oldDist < 0.5f));

    if (sameHitPoint) {
        float oldLuma = Metallic.WorkingColor::luminance(history.sample.outgoingRadiance);
        float newLuma = Metallic.WorkingColor::luminance(fresh.outgoingRadiance);
        history.sample.outgoingRadiance = fresh.outgoingRadiance;
        history.sample.hitNormal = fresh.hitNormal;
        history.sample.hitDistance = fresh.hitDistance;
        history.sample.flags = fresh.flags;

        // Damp M and W when hit radiance brightens sharply (UE6 LumenReSTIRGather.usf:378-384).
        if (newLuma > 1e-5f) {
            float lumaRatio = oldLuma / newLuma;
            history.M *= clamp(lumaRatio, 0.05f, 1.0f);
            history.W *= clamp(lumaRatio * 10.0f, 0.02f, 1.0f);
        } else if (oldLuma > 1e-5f) {
            history.W = 0.0f;
        }
        storeRestirReservoir(outGeom, outRad, coord, history);
    } else {
        // Geometry moved or occluded the historical sample: discard history reservoir.
        storeRestirReservoir(outGeom, outRad, coord, initEmptyRestirReservoir());
    }
}

// ============================================================================
// Stage 1: Fused Downsample + Initial Sampling via Inline RayQuery
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReSTIRInitialSampleMain(uint3 thread : SV_DispatchThreadID)
{
    LumenReSTIRInitialSampleParams params = getParameters<LumenReSTIRInitialSampleParams>();
    const uint2 reservoirCoord = thread.xy;
    if (any(reservoirCoord >= uint2(params.reservoirWidth, params.reservoirHeight))) {
        return;
    }

    const uint2 viewSize = uint2(params.width, params.height);
    const uint2 screenCoord = restirScreenCoordFromReservoir(
        reservoirCoord, params.temporalIndex, params.downsampleFactor, viewSize);

    float4 receiverPos = resolveUniform(params.position).Load(int3(screenCoord, 0));
    RWTexture2D<uint2> outDownGeom = resolveUniform(params.outDownsampledGeom);
    RWTexture2D<uint4> outGeom = resolveUniform(params.outReservoirGeom);
    RWTexture2D<float4> outRad = resolveUniform(params.outReservoirRadiance);

    if (receiverPos.w <= 0.0f) {
        outDownGeom[reservoirCoord] = uint2(asuint(-1.0f), 0u);
        storeRestirReservoir(outGeom, outRad, reservoirCoord, initEmptyRestirReservoir());
        return;
    }

    float3 normalRaw = resolveUniform(params.normal).Load(int3(screenCoord, 0)).xyz;
    float nLenSq = dot(normalRaw, normalRaw);
    if (nLenSq <= 1e-8f) {
        outDownGeom[reservoirCoord] = uint2(asuint(-1.0f), 0u);
        storeRestirReservoir(outGeom, outRad, reservoirCoord, initEmptyRestirReservoir());
        return;
    }
    float3 worldNormal = normalRaw * rsqrt(nLenSq);

    outDownGeom[reservoirCoord] = packRestirDownsampledGeom(receiverPos.w, worldNormal);

    float2 e = lumenProbeBlueNoiseVec2(resolveUniform(params.blueNoiseVec2), reservoirCoord, params.temporalIndex);
    float4 hemi = restirCosineSampleHemisphere(e, worldNormal);
    float3 rayDir = hemi.xyz;
    float samplePdf = max(hemi.w, 1e-5f);

    LumenHardwareTraceScene hwScene = resolveLumenHardwareTraceScene(params.hwTrace);
#if defined(METALLIC_LUMEN_RESTIR_HWRT_MATERIAL)
    LumenHardwareMaterialScene matScene = resolveLumenHardwareMaterialScene(params.hwMaterial);
    LumenReSTIRSample sample = traceRestirSample(
        hwScene, matScene, params.sky, params.heightFog,
        params.cacheIndirection, params.cacheClipmaps, params.cacheRadiance,
        params.flags,
        receiverPos.xyz, receiverPos.w, worldNormal, rayDir,
        params.maxTraceDistance, params.maxRayIntensity,
        params.rayBias, params.minSurfaceCacheDistance);
#else
    LumenReSTIRSample sample = traceRestirSample(
        hwScene, params.sky, params.heightFog,
        params.cacheIndirection, params.cacheClipmaps, params.cacheRadiance,
        params.flags,
        receiverPos.xyz, receiverPos.w, worldNormal, rayDir,
        params.maxTraceDistance, params.maxRayIntensity,
        params.rayBias, params.minSurfaceCacheDistance);
#endif

    float pHat = restirTargetPdf(worldNormal, sample.rayDirection, sample.outgoingRadiance);
    LumenReSTIRReservoir reservoir = {};
    reservoir.sample = sample;
    // Always record M = 1 for valid receiver pixels (even dark hits) so dark energy stays unbiased!
    reservoir.M = 1.0f;
    reservoir.W = pHat > 1e-7f ? (1.0f / samplePdf) : 0.0f;

    storeRestirReservoir(outGeom, outRad, reservoirCoord, reservoir);
}
#endif // METALLIC_LUMEN_RESTIR_HWRT

// ============================================================================
// Stage 2: Temporal Resampling (2-Domain Pairwise MIS + Fixed Jacobian)
// ============================================================================
static const int2 kRestirNeighborRing[8] = {
    int2(-1, -1), int2( 1,  1), int2(-1,  1), int2( 1, -1),
    int2( 0, -1), int2( 0,  1), int2(-1,  0), int2( 1,  0)
};

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReSTIRTemporalResampleMain(uint3 thread : SV_DispatchThreadID)
{
    LumenReSTIRTemporalResampleParams params = getParameters<LumenReSTIRTemporalResampleParams>();
    const uint2 reservoirCoord = thread.xy;
    if (any(reservoirCoord >= uint2(params.reservoirWidth, params.reservoirHeight))) {
        return;
    }

    RWTexture2D<uint4> outGeom = resolveUniform(params.outReservoirGeom);
    RWTexture2D<float4> outRad = resolveUniform(params.outReservoirRadiance);

    float currDepth = 0.0f;
    float3 currNormal = float3(0.0f);
    if (!unpackRestirDownsampledGeom(resolveUniform(params.downsampledGeom).Load(int3(reservoirCoord, 0)), currDepth, currNormal)) {
        storeRestirReservoir(outGeom, outRad, reservoirCoord, initEmptyRestirReservoir());
        return;
    }

    LumenReSTIRReservoir initR = loadRestirReservoir(
        resolveUniform(params.initReservoirGeom),
        resolveUniform(params.initReservoirRadiance),
        reservoirCoord);

    const bool historyValid = (params.flags & kRestirTemporalFlagHistoryValid) != 0u;
    const bool temporalEnabled = (params.flags & kRestirTemporalFlagEnabled) != 0u;
    if (!historyValid || !temporalEnabled) {
        storeRestirReservoir(outGeom, outRad, reservoirCoord, initR);
        return;
    }

    ViewConstants view = resolveUniform(params.view)[0];
    const uint2 viewSize = uint2(params.width, params.height);
    ScreenTraceProjection currProj = makeScreenTraceProjection(view.current, view.jitter.xy);
    float3 currWorldPos = restirWorldPosFromDepth(
        currProj, reservoirCoord, params.temporalIndex, params.downsampleFactor, viewSize, currDepth);
    const uint2 screenCoord = restirScreenCoordFromReservoir(
        reservoirCoord, params.temporalIndex, params.downsampleFactor, viewSize);

    float3 prevWorldPos = currWorldPos;
    bool prevPosValid = true;
    if ((params.flags & kRestirTemporalFlagHasPrevPos) != 0u) {
        float4 prevSurf = resolveUniform(params.previousPosition).Load(int3(screenCoord, 0));
        if (prevSurf.w > 0.0f) {
            prevWorldPos = prevSurf.xyz;
        } else {
            prevPosValid = false;
        }
    }

    if (!prevPosValid) {
        storeRestirReservoir(outGeom, outRad, reservoirCoord, initR);
        return;
    }

    ViewCameraConstants prevCam = view.previous;
    float3 prevForward = ScenePath.cameraForwardFrom(prevCam.eye, prevCam.center);
    float reprojectedDepth = dot(prevWorldPos - prevCam.eye.xyz, prevForward);

    float2 historyUV;
    bool projected = reprojectedDepth >= prevCam.clipOrtho.x && reprojectedDepth <= prevCam.clipOrtho.y &&
        ScenePath.projectWorldToUv(prevWorldPos, prevCam.eye, prevCam.center,
            prevCam.upProjection, prevCam.viewport, prevCam.clipOrtho, historyUV);
    if (projected) {
        historyUV -= view.jitter.zw / float2(viewSize);
    }

    if (!projected || any(historyUV < 0.0f) || any(historyUV > 1.0f)) {
        storeRestirReservoir(outGeom, outRad, reservoirCoord, initR);
        return;
    }

    int2 prevResSize = int2(params.prevReservoirWidth, params.prevReservoirHeight);
    float2 historyScreenPos = historyUV * float2(viewSize);
    int2 baseHistoryCoord = clamp(int2(floor(historyScreenPos / float(params.downsampleFactor))), int2(0), prevResSize - 1);

    float effectiveMaxM = params.maxTemporalM;
    if (params.globalLightingFastUpdate > 0.0f) {
        effectiveMaxM = lerp(effectiveMaxM, min(effectiveMaxM, 6.0f), saturate(params.globalLightingFastUpdate));
    }
    effectiveMaxM = max(effectiveMaxM, 1.0f);

    // Search center + 8-ring in history reservoir grid for the best geometry-compatible history pixel.
    Texture2D<uint2> prevDownGeomTex = resolveUniform(params.prevDownsampledGeom);
    Texture2D<uint4> prevGeomTex = resolveUniform(params.prevReservoirGeom);
    Texture2D<float4> prevRadTex = resolveUniform(params.prevReservoirRadiance);
    ScreenTraceProjection prevProj = makeScreenTraceProjection(prevCam, view.jitter.zw);

    float uNoise = lumenProbeBlueNoiseScalar(resolveUniform(params.blueNoiseScalar), reservoirCoord, params.temporalIndex);
    uint startRing = uint(floor(uNoise * 8.0f)) & 7u;

    bool foundHistory = false;
    LumenReSTIRReservoir histR = initEmptyRestirReservoir();
    float3 histPosWorld = float3(0.0f);
    float3 histNormalWorld = float3(0.0f);

    for (uint attempt = 0u; attempt < 9u; ++attempt) {
        int2 offset = attempt == 0u ? int2(0, 0) : kRestirNeighborRing[(startRing + attempt - 1u) & 7u];
        int2 candCoord = baseHistoryCoord + offset;
        if (any(candCoord < int2(0)) || any(candCoord >= prevResSize)) {
            continue;
        }
        float candDepth = 0.0f;
        float3 candNormal = float3(0.0f);
        if (!unpackRestirDownsampledGeom(prevDownGeomTex.Load(int3(candCoord, 0)), candDepth, candNormal)) {
            continue;
        }
        float3 candWorldPos = restirWorldPosFromDepth(
            prevProj, uint2(candCoord), params.prevTemporalIndex, params.downsampleFactor, viewSize, candDepth);
        if (!restirGeometryCompatible(
                prevWorldPos, reprojectedDepth, currNormal,
                candWorldPos, candDepth, candNormal,
                params.planeErrorThreshold, params.normalDotThreshold)) {
            continue;
        }
        LumenReSTIRReservoir candR = loadRestirReservoir(prevGeomTex, prevRadTex, uint2(candCoord));
        if (candR.M <= 0.0f) {
            continue;
        }
        candR.M = min(candR.M, max(effectiveMaxM - 1.0f, 1.0f));
        histR = candR;
        histPosWorld = candWorldPos;
        histNormalWorld = candNormal;
        foundHistory = true;
        break;
    }

    if (!foundHistory) {
        storeRestirReservoir(outGeom, outRad, reservoirCoord, initR);
        return;
    }

    // 2-domain Pairwise MIS (exact balance heuristic for K = 1) with full Jacobian using reconstructed world positions.
    float initPHat = restirTargetPdf(currNormal, initR.sample.rayDirection, initR.sample.outgoingRadiance);
    RestirPairwiseCombiner combiner = RestirPairwiseCombiner::create();

    float uSelect = lumenProbeBlueNoiseScalar(resolveUniform(params.blueNoiseScalar), reservoirCoord, params.temporalIndex + 17u);
    float uCanon = lumenProbeBlueNoiseScalar(resolveUniform(params.blueNoiseScalar), reservoirCoord, params.temporalIndex + 37u);

    LumenReSTIRSample shiftedHist;
    float pHatFromHist;
    combiner.streamNeighbor(
        currWorldPos, currNormal, initR, initPHat,
        histPosWorld, histNormalWorld, histR,
        1.0f, uSelect, shiftedHist, pHatFromHist);

    LumenReSTIRReservoir merged = combiner.finalize(initR, initPHat, 1u, effectiveMaxM, uCanon);
    storeRestirReservoir(outGeom, outRad, reservoirCoord, merged);
}

// ============================================================================
// Stage 3: Spatial Resampling (GRIS Pairwise MIS + Configurable Visibility)
// ============================================================================
bool screenSpaceOccluded(
    StructuredBuffer<float> closestHZB,
    LumenScreenTraceView traceView,
    uint2 viewSize,
    float3 rayOrigin,
    float3 rayDir,
    float rayLength,
    float relativeDepthThickness,
    float stepNoise)
{
    if (rayLength <= 0.02f) {
        return false;
    }
    ScreenTraceProjection proj = makeScreenTraceProjection(traceView.cameras.current, traceView.cameras.jitter.xy);
    float4 startClip = screenTraceWorldToClip(proj, rayOrigin);
    float4 endClip = screenTraceWorldToClip(proj, rayOrigin + rayDir * rayLength);
    if (startClip.w <= 0.0f || endClip.w <= 0.0f) {
        return false;
    }
    float3 startScreen = startClip.xyz / startClip.w;
    float3 endScreen = endClip.xyz / endClip.w;
    float3 startUVz = float3(screenTraceScreenUV(startScreen.xy), startScreen.z);
    float3 endUVz = float3(screenTraceScreenUV(endScreen.xy), endScreen.z);

    const uint numSteps = 8u;
    const float invSteps = 1.0f / float(numSteps);
    for (uint s = 0u; s < numSteps; ++s) {
        float t = (float(s) + 0.5f + stepNoise * 0.5f) * invSteps;
        float3 uvz = lerp(startUVz, endUVz, t);
        if (any(uvz.xy <= 0.0f) || any(uvz.xy >= 1.0f) || uvz.z <= 0.0f || uvz.z >= 1.0f) {
            break;
        }
        uint2 px = min(uint2(uvz.xy * float2(viewSize)), viewSize - 1u);
        float sceneDeviceZ = closestHZB[px.y * viewSize.x + px.x];
        if (sceneDeviceZ <= 0.0f) {
            continue;
        }
        float sceneDepth = screenTraceConvertFromDeviceZ(proj, sceneDeviceZ);
        float rayDepth = screenTraceConvertFromDeviceZ(proj, uvz.z);
        if (rayDepth > sceneDepth && (rayDepth - sceneDepth) < relativeDepthThickness * max(sceneDepth, 0.05f)) {
            return true;
        }
    }
    return false;
}

bool restirSampleVisibleFromCenter(
#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
    LumenReSTIRSpatialResampleHwrtParams hwParams,
#endif
    LumenReSTIRSpatialResampleBaseParams params,
    float3 centerPos,
    float centerDepth,
    float3 centerNormal,
    LumenReSTIRSample shiftedSample,
    float stepNoise)
{
    const float bias = max(params.rayBias, min(max(centerDepth, 0.0f) * 0.002f, 0.06f));
    if (!restirSampleIsFiniteHit(shiftedSample)) {
        // Sky or distant WRC ray: check full distance if HWRT lazy/final enabled.
#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
        if (params.visibilityMode == kRestirVisibilityHwrtFinal || params.visibilityMode == kRestirVisibilityHwrtLazy) {
            float tMax = max(shiftedSample.hitDistance - bias * 2.0f, 0.0f);
            if (tMax <= bias) { return true; }
            LumenHardwareTraceScene hwScene = resolveLumenHardwareTraceScene(hwParams.hwTrace);
#if defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK
            LumenHardwareMaterialScene matScene = resolveLumenHardwareMaterialScene(hwParams.hwMaterial);
            return !traceLumenHardwareVisibilityRay(
                hwScene, matScene, centerPos + centerNormal * bias, shiftedSample.rayDirection, bias, tMax);
#else
            return !traceLumenHardwareVisibilityRay(
                hwScene, centerPos + centerNormal * bias, shiftedSample.rayDirection, bias, tMax);
#endif
        }
#endif
        return true;
    }

    const float endMargin = max(bias * 3.0f, shiftedSample.hitDistance * 0.04f);
    const float tMax = shiftedSample.hitDistance - endMargin;
    if (tMax <= bias) {
        return true;
    }

#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
    if (params.visibilityMode == kRestirVisibilityHwrtFinal || params.visibilityMode == kRestirVisibilityHwrtLazy) {
        LumenHardwareTraceScene hwScene = resolveLumenHardwareTraceScene(hwParams.hwTrace);
#if defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK
        LumenHardwareMaterialScene matScene = resolveLumenHardwareMaterialScene(hwParams.hwMaterial);
        return !traceLumenHardwareVisibilityRay(
            hwScene, matScene, centerPos + centerNormal * bias, shiftedSample.rayDirection, bias, tMax);
#else
        return !traceLumenHardwareVisibilityRay(
            hwScene, centerPos + centerNormal * bias, shiftedSample.rayDirection, bias, tMax);
#endif
    }
#endif

    if (params.visibilityMode == kRestirVisibilityScreenHZB) {
        float clampedLen = min(tMax, params.screenOcclusionMaxDistance);
        LumenScreenTraceView tv = resolveUniform(params.traceView)[0];
        return !screenSpaceOccluded(
            resolveUniform(params.closestHZB), tv, uint2(params.width, params.height),
            centerPos + centerNormal * bias, shiftedSample.rayDirection,
            clampedLen, params.screenTraceRelativeDepthThickness, stepNoise);
    }

    return true;
}

int2 restirSpatialNeighborOffset(uint sampleIndex, uint numSamples, float baseNoise, uint passIndex, float kernelRadiusPx)
{
    const float goldenAngle = 2.39996323f;
    float angle = (float(sampleIndex) + baseNoise + 0.37f * float(passIndex)) * goldenAngle;
    float radius = pow((float(sampleIndex) + 0.5f) / float(numSamples), 0.666f) * kernelRadiusPx;
    return int2(round(float2(cos(angle), sin(angle)) * radius));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReSTIRSpatialResampleMain(uint3 thread : SV_DispatchThreadID)
{
#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
    LumenReSTIRSpatialResampleHwrtParams hwParams = getParameters<LumenReSTIRSpatialResampleHwrtParams>();
    LumenReSTIRSpatialResampleBaseParams params = hwParams.base;
#else
    LumenReSTIRSpatialResampleBaseParams params = getParameters<LumenReSTIRSpatialResampleBaseParams>();
#endif
    const uint2 reservoirCoord = thread.xy;
    const uint2 resSize = uint2(params.reservoirWidth, params.reservoirHeight);
    if (any(reservoirCoord >= resSize)) {
        return;
    }

    RWTexture2D<uint4> outGeom = resolveUniform(params.outReservoirGeom);
    RWTexture2D<float4> outRad = resolveUniform(params.outReservoirRadiance);

    Texture2D<uint2> downGeomTex = resolveUniform(params.downsampledGeom);
    float centerDepth = 0.0f;
    float3 centerNormal = float3(0.0f);
    if (!unpackRestirDownsampledGeom(downGeomTex.Load(int3(reservoirCoord, 0)), centerDepth, centerNormal)) {
        storeRestirReservoir(outGeom, outRad, reservoirCoord, initEmptyRestirReservoir());
        return;
    }

    ViewConstants view = resolveUniform(params.view)[0];
    const uint2 viewSize = uint2(params.width, params.height);
    ScreenTraceProjection currProj = makeScreenTraceProjection(view.current, view.jitter.xy);
    float3 centerPos = restirWorldPosFromDepth(
        currProj, reservoirCoord, params.temporalIndex, params.downsampleFactor, viewSize, centerDepth);

    Texture2D<uint4> inGeomTex = resolveUniform(params.inReservoirGeom);
    Texture2D<float4> inRadTex = resolveUniform(params.inReservoirRadiance);
    LumenReSTIRReservoir canonical = loadRestirReservoir(inGeomTex, inRadTex, reservoirCoord);

    const uint numSamples = clamp(params.numSamples, 1u, 8u);
    const float kernelRadiusPx = max(params.kernelRadiusFraction * float(resSize.x), 2.0f);
    Texture2D<float> blueNoise = resolveUniform(params.blueNoiseScalar);

    // Include passIndex in RNG frame stream so consecutive spatial passes use independent rotations & swaps.
    const uint passFrameSeed = params.temporalIndex * max(params.numPasses, 1u) + params.passIndex;
    const float baseNoise = lumenProbeBlueNoiseScalar(blueNoise, reservoirCoord, passFrameSeed);

    const bool isFinalPass = (params.passIndex + 1u) >= params.numPasses;
#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
    const bool useHwrtLazy = params.visibilityMode == kRestirVisibilityHwrtLazy;
    const bool useHwrtFinal = params.visibilityMode == kRestirVisibilityHwrtFinal && isFinalPass;
#else
    const bool useHwrtLazy = false;
    const bool useHwrtFinal = false;
#endif
    const bool useScreenLazy = params.visibilityMode == kRestirVisibilityScreenHZB;

    // Zero-spill Pass 1: record an 8-bit validMask + exact validCount K without buffering 672 B of local arrays!
    uint validMask = 0u;
    uint validCount = 0u;
    for (uint s = 0u; s < numSamples; ++s) {
        int2 offset = restirSpatialNeighborOffset(s, numSamples, baseNoise, params.passIndex, kernelRadiusPx);
        if (all(offset == int2(0))) {
            continue;
        }
        int2 nCoordInt = int2(reservoirCoord) + offset;
        if (any(nCoordInt < int2(0)) || any(nCoordInt >= int2(resSize))) {
            continue;
        }
        uint2 nCoord = uint2(nCoordInt);
        float nDepth = 0.0f;
        float3 nNorm = float3(0.0f);
        if (!unpackRestirDownsampledGeom(downGeomTex.Load(int3(nCoord, 0)), nDepth, nNorm)) {
            continue;
        }
        float3 nPos = restirWorldPosFromDepth(
            currProj, nCoord, params.temporalIndex, params.downsampleFactor, viewSize, nDepth);
        if (!restirGeometryCompatible(
                centerPos, centerDepth, centerNormal,
                nPos, nDepth, nNorm,
                params.planeErrorThreshold, params.normalDotThreshold)) {
            continue;
        }
        if (inRadTex.Load(int3(nCoord, 0)).a <= 0.0f) {
            continue;
        }
        validMask |= (1u << s);
        ++validCount;
    }

    if (validCount == 0u) {
        storeRestirReservoir(outGeom, outRad, reservoirCoord, canonical);
        return;
    }

    float canonicalPHat = restirTargetPdf(centerNormal, canonical.sample.rayDirection, canonical.sample.outgoingRadiance);
    RestirPairwiseCombiner combiner = RestirPairwiseCombiner::create();
    const float invValidCount = 1.0f / float(validCount);

    // Zero-spill Pass 2: stream each accepted neighbor directly (only 1 live reservoir in registers).
    uint validIdx = 0u;
    for (uint s = 0u; s < numSamples; ++s) {
        if ((validMask & (1u << s)) == 0u) {
            continue;
        }
        int2 offset = restirSpatialNeighborOffset(s, numSamples, baseNoise, params.passIndex, kernelRadiusPx);
        uint2 nCoord = uint2(int2(reservoirCoord) + offset);
        float nDepth = 0.0f;
        float3 nNorm = float3(0.0f);
        unpackRestirDownsampledGeom(downGeomTex.Load(int3(nCoord, 0)), nDepth, nNorm);
        float3 nPos = restirWorldPosFromDepth(
            currProj, nCoord, params.temporalIndex, params.downsampleFactor, viewSize, nDepth);
        LumenReSTIRReservoir nR = loadRestirReservoir(inGeomTex, inRadTex, nCoord);

        float uSwap = lumenProbeBlueNoiseScalar(blueNoise, reservoirCoord, passFrameSeed * 11u + validIdx + 1u);
        ++validIdx;

        // If lazy visibility (hwrtLazy or screenHZB) is enabled, check shifted neighbor sample visibility.
        if (useHwrtLazy || useScreenLazy) {
            LumenReSTIRSample testShift;
            float testJ = restirShiftSample(centerPos, centerNormal, nPos, nR.sample, testShift);
            if (testJ > 0.0f && nR.W > 0.0f) {
                bool vis = restirSampleVisibleFromCenter(
#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
                    hwParams,
#endif
                    params, centerPos, centerDepth, centerNormal, testShift, baseNoise);
                if (!vis) {
                    // Occluded neighbor sample: treat neighbor contribution as 0 while keeping its confidence M in MIS!
                    nR.W = 0.0f;
                    nR.sample.outgoingRadiance = float3(0.0f);
                }
            }
        }

        LumenReSTIRSample shiftedFromN;
        float pHatFromN;
        combiner.streamNeighbor(
            centerPos, centerNormal, canonical, canonicalPHat,
            nPos, nNorm, nR,
            invValidCount, uSwap, shiftedFromN, pHatFromN);
    }

    float uCanon = lumenProbeBlueNoiseScalar(blueNoise, reservoirCoord, passFrameSeed * 11u + 9u);
    LumenReSTIRReservoir outR = combiner.finalize(canonical, canonicalPHat, validCount, params.maxSpatialM, uCanon);

    // Default hwrtFinal mode: trace at most 1 short hardware visibility ray only when a neighbor sample won!
    if (useHwrtFinal && combiner.selectedFromNeighbor && outR.W > 0.0f) {
        bool vis = restirSampleVisibleFromCenter(
#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
            hwParams,
#endif
            params, centerPos, centerDepth, centerNormal, outR.sample, baseNoise);
        if (!vis) {
            outR.W = 0.0f;
            outR.sample.outgoingRadiance = float3(0.0f);
        }
    }

    storeRestirReservoir(outGeom, outRad, reservoirCoord, outR);
}

// ============================================================================
// Stage 4: Full-Resolution Upsample & Diffuse / RoughSpecular Integration
// ============================================================================
float ggxSpecLobePdf(float3 N, float3 V, float3 L, float roughness)
{
    float NoL = dot(N, L);
    if (NoL <= 1e-4f) {
        return 0.0f;
    }
    float3 hUnnorm = V + L;
    float hLenSq = dot(hUnnorm, hUnnorm);
    if (hLenSq <= 1e-8f) {
        return 0.0f;
    }
    float3 H = hUnnorm * rsqrt(hLenSq);
    float NoH = saturate(dot(N, H));
    float VoH = max(dot(V, H), 0.05f);
    float a = roughness * roughness;
    float a2 = a * a;
    float d = (NoH * a2 - NoH) * NoH + 1.0f;
    float D = a2 / max(kLumenProbePi * d * d, 1e-6f);
    // Exact normalized GGX half-vector PDF transformed to incident solid angle L: integrates to 1 over hemisphere.
    return min((D * NoH) / (4.0f * VoH), 16.0f);
}

float restirUpsampleBilateralWeight(
    float3 centerPos, float centerDepth, float3 centerNormal,
    float3 samplePos, float sampleDepth, float3 sampleNormal,
    float depthWeightScale, float normalWeightPower)
{
    if (sampleDepth <= 0.0f) {
        return 0.0f;
    }
    float planeDist = abs(dot(samplePos - centerPos, centerNormal));
    float relPlane = planeDist / max(centerDepth, 0.05f);
    float depthW = exp2(-depthWeightScale * relPlane * relPlane);

    // Normal weight prevents 90-degree wall/floor corner leaking where planeDist approaches zero.
    float normalCos = saturate(dot(centerNormal, sampleNormal));
    float normalW = pow(normalCos, normalWeightPower);
    return depthW * normalW;
}

void accumulateUpsampleTap(
    LumenReSTIRReservoir r,
    float weight,
    float3 worldNormal,
    float3 viewDir,
    float sampleRoughness,
    bool evalRoughSpec,
    float maxTraceDistance,
    inout float3 diffuseSum,
    inout float3 specSum,
    inout float hitDistSum,
    inout float movingSum,
    inout float totalWeight,
    inout float welfordMean,
    inout float welfordS)
{
    if (weight <= 0.0f) {
        return;
    }
    float3 sampleLighting = r.sample.outgoingRadiance * r.W;
    float NoL = max(dot(worldNormal, r.sample.rayDirection), 0.0f);

    // Diffuse irradiance over pi: (1 / pi) * Lo * NoL * W.
    float3 diffuseTerm = sampleLighting * (NoL * (1.0f / kLumenProbePi));
    diffuseSum += diffuseTerm * weight;

    if (evalRoughSpec) {
        float specPdf = ggxSpecLobePdf(worldNormal, viewDir, r.sample.rayDirection, sampleRoughness);
        float3 specTerm = sampleLighting * specPdf;
        specSum += restirTonemap(specTerm) * weight;
    }

    float tapHitDist = 0.0f;
    if (r.M > 0.0f && (r.sample.flags & kRestirFlagValid) != 0u) {
        tapHitDist = restirSampleIsFiniteHit(r.sample)
            ? max(r.sample.hitDistance, 0.0f)
            : maxTraceDistance;
    }
    hitDistSum += tapHitDist * weight;

    if ((r.sample.flags & kRestirFlagMoving) != 0u) {
        movingSum += weight;
    }

    totalWeight += weight;
    float luma = Metallic.WorkingColor::luminance(diffuseTerm);
    float oldMean = welfordMean;
    welfordMean += (weight / totalWeight) * (luma - oldMean);
    welfordS += weight * (luma - oldMean) * (luma - welfordMean);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReSTIRUpsampleIntegrateMain(uint3 thread : SV_DispatchThreadID)
{
    LumenReSTIRUpsampleParams params = getParameters<LumenReSTIRUpsampleParams>();
    const uint2 pixel = thread.xy;
    const uint2 viewSize = uint2(params.width, params.height);
    if (any(pixel >= viewSize)) {
        return;
    }

    const int3 texel = int3(pixel, 0);
    float4 receiverPos = resolveUniform(params.position).Load(texel);

    const bool writeIrradiance = (params.flags & kRestirUpsampleFlagWriteIrradiance) != 0u;
    const bool writeRoughSpec = (params.flags & kRestirUpsampleFlagWriteRoughSpec) != 0u;
    const bool writeVariance = (params.flags & kRestirUpsampleFlagWriteVariance) != 0u;
    const bool writeDebug = (params.flags & kRestirUpsampleFlagWriteDebug) != 0u;
    const bool fastUpdate = (params.flags & kRestirUpsampleFlagFastUpdate) != 0u;
    const bool writeColor = (params.flags & kRestirUpsampleFlagWriteColor) != 0u;

    if (receiverPos.w <= 0.0f) {
        resolveUniform(params.outIndirectDiffuse)[pixel] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (writeIrradiance) {
            resolveUniform(params.outIndirectIrradiance)[pixel] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (writeRoughSpec) {
            resolveUniform(params.outRoughSpecular)[pixel] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (writeColor) {
            resolveUniform(params.outColor)[pixel] = resolveUniform(params.directColor).Load(texel);
        }
        if (writeVariance) {
            resolveUniform(params.outResolveVariance)[pixel] = 0.0f;
        }
        if (writeDebug) {
            resolveUniform(params.outDebug)[pixel] = float4(0.0f);
        }
#if defined(METALLIC_LUMEN_RESTIR_EXPORT_NRD) && METALLIC_LUMEN_RESTIR_EXPORT_NRD
        resolveUniform(params.outNrdNoisyDiffuse)[pixel] = packNrdRadianceHitDistance(float3(0.0f), 0.0f, true);
        resolveUniform(params.outNrdNoisySpecular)[pixel] = packNrdRadianceHitDistance(float3(0.0f), 0.0f, true);
        resolveUniform(params.outNrdNormalRoughness)[pixel] = packNrdNormalRoughness(float3(0.0f, 1.0f, 0.0f), 1.0f, 0.0f);
        resolveUniform(params.outNrdMotionVectors)[pixel] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        resolveUniform(params.outNrdViewZ)[pixel] = kNRDFP16Max;
#endif
        return;
    }

    float3 normalRaw = resolveUniform(params.normal).Load(texel).xyz;
    float nLenSq = dot(normalRaw, normalRaw);
    float3 worldNormal = nLenSq > 1e-8f ? (normalRaw * rsqrt(nLenSq)) : float3(0.0f, 1.0f, 0.0f);

    ViewConstants view = resolveUniform(params.view)[0];
    ScreenTraceProjection currProj = makeScreenTraceProjection(view.current, view.jitter.xy);

    float3 viewDir = float3(0.0f, 0.0f, 1.0f);
    float roughness = 1.0f;
    float diffuseLerp = 1.0f;
    float sampleRoughness = 1.0f;
    bool evalRoughSpec = false;
    if (writeRoughSpec) {
        roughness = resolveUniform(params.specular).Load(texel).w;
        diffuseLerp = lumenProbeRoughSpecularDiffuseLerp(roughness);
        sampleRoughness = max(roughness, 0.2f);
        evalRoughSpec = diffuseLerp < 1.0f;
        if (evalRoughSpec) {
            viewDir = view.current.upProjection.w > 0.5f
                ? -ScenePath.cameraForwardFrom(view.current.eye, view.current.center)
                : normalize(view.current.eye.xyz - receiverPos.xyz);
        }
    }

    Texture2D<uint4> geomTex = resolveUniform(params.reservoirGeom);
    Texture2D<float4> radTex = resolveUniform(params.reservoirRadiance);
    Texture2D<uint2> downGeomTex = resolveUniform(params.downsampledGeom);

    const uint2 resSize = uint2(params.reservoirWidth, params.reservoirHeight);
    const uint2 tileJitter = restirTileJitter(params.temporalIndex, params.downsampleFactor);

    float3 diffuseSum = float3(0.0f);
    float3 specSum = float3(0.0f);
    float hitDistSum = 0.0f;
    float movingSum = 0.0f;
    float totalWeight = 0.0f;
    float welfordMean = 0.0f;
    float welfordS = 0.0f;
    float4 debugOut = float4(0.0f);
#if defined(METALLIC_LUMEN_RESTIR_EXPORT_NRD) && METALLIC_LUMEN_RESTIR_EXPORT_NRD
    const float nrdMaxTraceDistance = max(params.maxTraceDistance, 0.0f);
#else
    const float nrdMaxTraceDistance = 0.0f;
#endif

    if (params.upsampleMethod == kRestirUpsamplePassthrough ||
        (params.downsampleFactor == 1u && params.upsampleMethod != kRestirUpsampleSpiral)) {
        uint2 rCoord = min(pixel / params.downsampleFactor, resSize - 1u);
        LumenReSTIRReservoir r = loadRestirReservoir(geomTex, radTex, rCoord);
        if (r.M > 0.0f) {
            accumulateUpsampleTap(r, 1.0f, worldNormal, viewDir, sampleRoughness, evalRoughSpec, nrdMaxTraceDistance,
                diffuseSum, specSum, hitDistSum, movingSum, totalWeight, welfordMean, welfordS);
            debugOut = float4(r.M, r.W, r.sample.hitDistance, float(r.sample.flags));
        }
    } else if (params.upsampleMethod == kRestirUpsampleJitteredBilinear) {
        float2 aligned = (float2(pixel) - float2(tileJitter)) / float(params.downsampleFactor);
        int2 baseCoord = clamp(int2(floor(aligned)), int2(0), max(int2(resSize) - 2, int2(0)));
        float2 fracCoord = saturate(aligned - float2(baseCoord));
        float4 bilWeights = float4(
            (1.0f - fracCoord.x) * (1.0f - fracCoord.y),
            fracCoord.x * (1.0f - fracCoord.y),
            (1.0f - fracCoord.x) * fracCoord.y,
            fracCoord.x * fracCoord.y);
        const int2 corners[4] = {int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1)};
        [unroll]
        for (uint c = 0u; c < 4u; ++c) {
            uint2 rCoord = min(uint2(baseCoord + corners[c]), resSize - 1u);
            float sDepth = 0.0f;
            float3 sNorm = float3(0.0f);
            if (!unpackRestirDownsampledGeom(downGeomTex.Load(int3(rCoord, 0)), sDepth, sNorm)) {
                continue;
            }
            float3 sPos = restirWorldPosFromDepth(
                currProj, rCoord, params.temporalIndex, params.downsampleFactor, viewSize, sDepth);
            float w = bilWeights[c] * restirUpsampleBilateralWeight(
                receiverPos.xyz, receiverPos.w, worldNormal,
                sPos, sDepth, sNorm,
                params.depthWeightScale, params.normalWeightPower);
            if (w > 1e-5f) {
                LumenReSTIRReservoir r = loadRestirReservoir(geomTex, radTex, rCoord);
                if (r.M > 0.0f) {
                    accumulateUpsampleTap(r, w, worldNormal, viewDir, sampleRoughness, evalRoughSpec, nrdMaxTraceDistance,
                        diffuseSum, specSum, hitDistSum, movingSum, totalWeight, welfordMean, welfordS);
                }
            }
        }
    } else {
        // Default: Golden-angle spiral upsample aligned to the jittered reservoir grid (fixes UE6 B5).
        const uint numTaps = clamp(params.numSamples, 1u, 16u);
        const float noise = lumenProbeBlueNoiseScalar(resolveUniform(params.blueNoiseScalar), pixel, params.temporalIndex);
        const float2 centerResFloat = (float2(pixel) - float2(tileJitter)) / float(params.downsampleFactor);
        const int2 centerRes = clamp(int2(round(centerResFloat)), int2(0), int2(resSize) - 1);
        const float goldenAngle = 2.39996323f;

        for (uint s = 0u; s < numTaps; ++s) {
            int2 offset = int2(0, 0);
            if (s > 0u) {
                float angle = (float(s) + noise) * goldenAngle;
                float radius = sqrt(float(s) / float(numTaps)) * params.kernelSize;
                offset = int2(round(float2(cos(angle), sin(angle)) * radius));
            }
            int2 rCoordInt = centerRes + offset;
            if (any(rCoordInt < int2(0)) || any(rCoordInt >= int2(resSize))) {
                continue;
            }
            uint2 rCoord = uint2(rCoordInt);
            float sDepth = 0.0f;
            float3 sNorm = float3(0.0f);
            if (!unpackRestirDownsampledGeom(downGeomTex.Load(int3(rCoord, 0)), sDepth, sNorm)) {
                continue;
            }
            float3 sPos = restirWorldPosFromDepth(
                currProj, rCoord, params.temporalIndex, params.downsampleFactor, viewSize, sDepth);
            float w = restirUpsampleBilateralWeight(
                receiverPos.xyz, receiverPos.w, worldNormal,
                sPos, sDepth, sNorm,
                params.depthWeightScale, params.normalWeightPower);
            if (w > 1e-5f) {
                LumenReSTIRReservoir r = loadRestirReservoir(geomTex, radTex, rCoord);
                if (r.M > 0.0f) {
                    if (s == 0u) {
                        debugOut = float4(r.M, r.W, r.sample.hitDistance, float(r.sample.flags));
                    }
                    accumulateUpsampleTap(r, w, worldNormal, viewDir, sampleRoughness, evalRoughSpec, nrdMaxTraceDistance,
                        diffuseSum, specSum, hitDistSum, movingSum, totalWeight, welfordMean, welfordS);
                }
            }
        }
    }

    // Fallback to best geometry-aligned 2x2 reservoir if strict bilateral weights rejected all taps.
    bool lightingValid = totalWeight > 1e-4f;
    if (!lightingValid) {
        int2 baseNearest = clamp(int2(pixel / params.downsampleFactor), int2(0), max(int2(resSize) - 1, int2(0)));
        float bestScore = -1.0f;
        uint2 bestCoord = uint2(baseNearest);
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int2 c = clamp(baseNearest + int2(dx, dy), int2(0), int2(resSize) - 1);
                float sDepth = 0.0f;
                float3 sNorm = float3(0.0f);
                if (!unpackRestirDownsampledGeom(downGeomTex.Load(int3(c, 0)), sDepth, sNorm)) { continue; }
                float nDot = dot(worldNormal, sNorm);
                if (nDot <= 0.1f) { continue; }
                float relDepth = abs(sDepth - receiverPos.w) / max(receiverPos.w, 0.05f);
                float score = nDot / (1.0f + relDepth * 10.0f);
                if (score > bestScore) {
                    bestScore = score;
                    bestCoord = uint2(c);
                }
            }
        }
        if (bestScore > 0.0f) {
            LumenReSTIRReservoir r = loadRestirReservoir(geomTex, radTex, bestCoord);
            if (r.M > 0.0f) {
                accumulateUpsampleTap(r, 1.0f, worldNormal, viewDir, sampleRoughness, evalRoughSpec, nrdMaxTraceDistance,
                    diffuseSum, specSum, hitDistSum, movingSum, totalWeight, welfordMean, welfordS);
                lightingValid = true;
            }
        }
    }

    float3 irradianceOverPi = float3(0.0f);
    float3 roughSpecOut = float3(0.0f);
    float resolveVariance = 0.0f;
    float encodedAlpha = 0.0f;

    if (lightingValid && totalWeight > 1e-6f) {
        float invWeight = 1.0f / totalWeight;
        irradianceOverPi = clampRestirRadiance(diffuseSum * invWeight, params.maxRayIntensity);
        if (writeRoughSpec) {
            if (evalRoughSpec) {
                float3 specRaw = restirInverseTonemap(specSum * invWeight);
                specRaw = clampRestirRadiance(specRaw, params.maxRayIntensity);
                roughSpecOut = lerp(specRaw, irradianceOverPi, diffuseLerp);
            } else {
                roughSpecOut = irradianceOverPi;
            }
        }
        // Normalized relative variance (stdDev^2 / (mean^2 + eps)) clamped below DisocclusionVariance (1.0).
        float rawVar = max(welfordS * invWeight, 0.0f);
        float normVar = rawVar / max(welfordMean * welfordMean + 0.01f, 0.01f);
        resolveVariance = min(normVar, kRestirDisocclusionVarianceCap);

        float movingFraction = fastUpdate ? saturate(movingSum * invWeight) : 0.0f;
        encodedAlpha = max(movingFraction, 0.004f);
    }

    float3 diffuseAlbedo = resolveUniform(params.diffuse).Load(texel).rgb;
    float3 indirectDiffuse = irradianceOverPi * diffuseAlbedo;

    resolveUniform(params.outIndirectDiffuse)[pixel] = float4(indirectDiffuse, encodedAlpha);
    if (writeIrradiance) {
        resolveUniform(params.outIndirectIrradiance)[pixel] = float4(irradianceOverPi, encodedAlpha);
    }
    if (writeRoughSpec) {
        resolveUniform(params.outRoughSpecular)[pixel] = float4(roughSpecOut, 0.0f);
    }
    if (writeColor) {
        float4 direct = resolveUniform(params.directColor).Load(texel);
        resolveUniform(params.outColor)[pixel] = float4(direct.rgb + indirectDiffuse, direct.a);
    }
    if (writeVariance) {
        resolveUniform(params.outResolveVariance)[pixel] = resolveVariance;
    }
    if (writeDebug) {
        resolveUniform(params.outDebug)[pixel] = debugOut;
    }
#if defined(METALLIC_LUMEN_RESTIR_EXPORT_NRD) && METALLIC_LUMEN_RESTIR_EXPORT_NRD
    float avgHitDist = (lightingValid && totalWeight > 1e-6f)
        ? clamp(hitDistSum / totalWeight, 0.0f, nrdMaxTraceDistance)
        : 0.0f;
    if (!isfinite(avgHitDist)) {
        avgHitDist = 0.0f;
    }
    resolveUniform(params.outNrdNoisyDiffuse)[pixel] =
        packNrdRadianceHitDistance(irradianceOverPi, avgHitDist, true);
    if (writeRoughSpec) {
        resolveUniform(params.outNrdNoisySpecular)[pixel] =
            packNrdRadianceHitDistance(roughSpecOut, avgHitDist, true);
    } else {
        resolveUniform(params.outNrdNoisySpecular)[pixel] =
            packNrdRadianceHitDistance(float3(0.0f), 0.0f, true);
    }
    resolveUniform(params.outNrdNormalRoughness)[pixel] =
        packNrdNormalRoughness(worldNormal, writeRoughSpec ? saturate(roughness) : 1.0f, 0.0f);

    float2 nrdMv = float2(0.0f, 0.0f);
    if ((params.flags & kRestirUpsampleFlagHistoryValid) != 0u) {
        float3 motionWorldPos = receiverPos.xyz;
        if ((params.flags & kRestirUpsampleFlagHasPrevPos) != 0u) {
            float4 prevSurf = resolveUniform(params.previousPosition).Load(texel);
            if (prevSurf.w > 0.5f) {
                motionWorldPos = prevSurf.xyz;
            }
        }
        nrdMv = ScenePath.motionVectorToPrevious(motionWorldPos, float2(pixel) + 0.5f, view);
        if (!all(isfinite(nrdMv))) {
            nrdMv = float2(0.0f, 0.0f);
        }
    }
    resolveUniform(params.outNrdMotionVectors)[pixel] = float4(nrdMv, 0.0f, 0.0f);
    resolveUniform(params.outNrdViewZ)[pixel] = clamp(receiverPos.w, 0.0f, kNRDFP16Max);
#endif
}
