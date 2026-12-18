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

static const uint kRestirTraceFlagHasWRC        = 1u << 0u;
static const uint kRestirTraceFlagHeightFog     = 1u << 1u;
static const uint kRestirTraceFlagUseSceneDepth = 1u << 2u;

static const uint kRestirTemporalFlagHistoryValid     = 1u << 0u;
static const uint kRestirTemporalFlagHasPrevPos       = 1u << 1u;
static const uint kRestirTemporalFlagEnabled          = 1u << 2u;
static const uint kRestirTemporalFlagUseMotionVectors = 1u << 3u;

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
static const uint kRestirUpsampleFlagWriteDiffuse     = 1u << 8u;
static const uint kRestirUpsampleFlagUseSceneDepth    = 1u << 9u;
static const uint kRestirUpsampleFlagUseMotionVectors = 1u << 10u;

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

static const float kRestirGoldenAngle = 2.39996323f;
static const float kRestirGoldenCos   = -0.737368878f; // cos(2.39996323)
static const float kRestirGoldenSin   =  0.675490294f; // sin(2.39996323)

struct RestirScreenToWorldBasis
{
    float3 eye;
    float3 baseDir;     // perspective: forward + offset0; ortho: forward
    float3 stepX;       // right * (2 * halfExtent.x / viewSize.x)
    float3 stepY;       // up * (-2 * halfExtent.y / viewSize.y)
    float3 orthoOrigin; // eye + offset0 (ortho only)
    uint2  tileJitter;
    uint2  maxScreenCoord;
    uint   downsampleFactor;
    bool   orthographic;
};

RestirScreenToWorldBasis makeRestirScreenToWorldBasis(
    ScreenTraceProjection proj, float2 camJitter, float2 camExtent,
    uint temporalIndex, uint downsampleFactor, uint2 viewSize)
{
    RestirScreenToWorldBasis b;
    const float2 invViewSize = 1.0f / float2(viewSize);
    const float2 scale = (float2(2.0f, -2.0f) * proj.halfExtent) * invViewSize;
    const float2 originUV = (0.5f * invViewSize - 0.5f + camJitter / camExtent) * float2(2.0f, -2.0f) * proj.halfExtent;
    const float3 offset0 = proj.right * originUV.x + proj.up * originUV.y;
    b.eye = proj.eye;
    b.stepX = proj.right * scale.x;
    b.stepY = proj.up * scale.y;
    b.orthographic = proj.orthographic;
    b.baseDir = proj.orthographic ? proj.forward : (proj.forward + offset0);
    b.orthoOrigin = proj.eye + offset0;
    b.tileJitter = restirTileJitter(temporalIndex, downsampleFactor);
    b.maxScreenCoord = viewSize - 1u;
    b.downsampleFactor = downsampleFactor;
    return b;
}

float3 restirWorldPosFromBasis(RestirScreenToWorldBasis b, uint2 reservoirCoord, float linearDepth)
{
    const uint2 sc = min(reservoirCoord * b.downsampleFactor + b.tileJitter, b.maxScreenCoord);
    if (b.orthographic) {
        return b.orthoOrigin + b.stepX * float(sc.x) + b.stepY * float(sc.y) + b.baseDir * linearDepth;
    }
    return b.eye + (b.baseDir + b.stepX * float(sc.x) + b.stepY * float(sc.y)) * linearDepth;
}

float3 restirWorldPosFromDepthFast(
    ScreenTraceProjection proj, uint2 reservoirCoord, uint2 tileJitter,
    uint downsampleFactor, uint2 maxScreenCoord, float2 invViewSize, float linearDepth)
{
    const uint2 screenCoord = min(reservoirCoord * downsampleFactor + tileJitter, maxScreenCoord);
    const float2 screenUV = (float2(screenCoord) + 0.5f) * invViewSize;
    return screenTraceScreenToWorld(proj, screenTraceScreenPosition(screenUV), linearDepth);
}

float3 restirWorldPosFromDepth(
    ScreenTraceProjection proj, uint2 reservoirCoord, uint temporalIndex,
    uint downsampleFactor, uint2 viewSize, float linearDepth)
{
    uint2 screenCoord = restirScreenCoordFromReservoir(reservoirCoord, temporalIndex, downsampleFactor, viewSize);
    float2 screenUV = (float2(screenCoord) + 0.5f) / float2(viewSize);
    return screenTraceScreenToWorld(proj, screenTraceScreenPosition(screenUV), linearDepth);
}

// Compact 24-byte unbaked Hit-Lighting bookmark emitted by Initial ReSTIR Pass 1A.
struct LumenReSTIRHitLightingItem
{
    uint packedCoord;   // reservoirCoord.x | (reservoirCoord.y << 16)
    uint instanceId;
    uint clusterId;
    uint triangleIndex;
    uint packedBary;    // UNORM16x2 barycentrics
    float rayHitT;      // exact ray hitT from biased origin
};

// 16 bytes, 16-byte aligned.
struct LumenReSTIRHitLightingDispatchParams
{
    ResourceHandle<RWStructuredBuffer<uint>> hitLightingCount;
    ResourceHandle<RWStructuredBuffer<uint>> hitLightingArgs;
    uint maxItems;
    uint pad0;
};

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

// 256 bytes (272/336/352 bytes with hwMaterial and/or compact hit-lighting tail), 16-byte aligned.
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
    ResourceHandle<Texture2D<float>> sceneDepth;
    ResourceHandle<StructuredBuffer<ViewConstants>> view;
    uint initPad0;
    uint initPad1;
#if defined(METALLIC_LUMEN_RESTIR_HWRT_MATERIAL)
    LumenHardwareMaterialBindings hwMaterial;
#endif
#if defined(METALLIC_LUMEN_RESTIR_COMPACT_HIT_LIGHTING) && METALLIC_LUMEN_RESTIR_COMPACT_HIT_LIGHTING
    ResourceHandle<RWStructuredBuffer<uint>> hitLightingCount;
    ResourceHandle<RWStructuredBuffer<LumenReSTIRHitLightingItem>> hitLightingItems;
    uint maxHitLightingItems;
    uint compactPad0;
#endif
};

// 304 bytes, 16-byte aligned (Pass 1B indirect Tier 2 Hit-Lighting evaluation over compacted misses).
struct LumenReSTIRHitLightingParams
{
    LumenHardwareTraceBindings hwTrace;
    LumenHeightFogParams heightFog;
    LumenHardwareMaterialBindings hwMaterial;
    ResourceHandle<StructuredBuffer<uint>> hitLightingCount;
    ResourceHandle<StructuredBuffer<LumenReSTIRHitLightingItem>> hitLightingItems;
    ResourceHandle<Texture2D<uint2>> downsampledGeom;
    ResourceHandle<StructuredBuffer<ViewConstants>> view;
    ResourceHandle<RWTexture2D<uint4>> outReservoirGeom;
    ResourceHandle<RWTexture2D<float4>> outReservoirRadiance;
    uint width;
    uint height;
    uint downsampleFactor;
    uint temporalIndex;
    uint flags;
    uint maxItems;
    float maxRayIntensity;
    float rayBias;
    uint pad0;
    uint pad1;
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
    ResourceHandle<Texture2D<float2>> motionVectors;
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
    ResourceHandle<Texture2D<float>> closestHZB;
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
    float spatialRadiusDecay;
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
    ResourceHandle<Texture2D<float>> sceneDepth;
    ResourceHandle<Texture2D<float2>> motionVectors;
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
    float minSurfaceCacheDistance,
    out bool outNeedsHitLighting,
    out LumenReSTIRHitLightingItem outHitBookmark)
{
    outNeedsHitLighting = false;
    outHitBookmark = (LumenReSTIRHitLightingItem)0;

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
#if defined(METALLIC_LUMEN_RESTIR_COMPACT_HIT_LIGHTING) && METALLIC_LUMEN_RESTIR_COMPACT_HIT_LIGHTING && \
    defined(METALLIC_LUMEN_HWRT_HIT_BOOKMARK) && METALLIC_LUMEN_HWRT_HIT_BOOKMARK
        if (!hit.bIsGroomOrUnbacked && (hit.bFrontFace || hit.bTwoSided) &&
            !hit.bValidSurfaceCache && hit.hitDistance >= minSurfaceCacheDistance) {
            outNeedsHitLighting = true;
            outHitBookmark.instanceId = hit.instanceId;
            outHitBookmark.clusterId = hit.hitClusterId;
            outHitBookmark.triangleIndex = hit.hitTriangleIndex;
            const uint bx = uint(round(saturate(hit.hitBarycentrics.x) * 65535.0f)) & 0xffffu;
            const uint by = uint(round(saturate(hit.hitBarycentrics.y) * 65535.0f)) & 0xffffu;
            outHitBookmark.packedBary = bx | (by << 16u);
            outHitBookmark.rayHitT = hit.hitDistance;
        }
#endif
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

    bool unusedNeedsHit = false;
    LumenReSTIRHitLightingItem unusedBookmark = (LumenReSTIRHitLightingItem)0;
    LumenHardwareTraceScene hwScene = resolveLumenHardwareTraceScene(params.hwTrace);
#if defined(METALLIC_LUMEN_RESTIR_HWRT_MATERIAL)
    LumenHardwareMaterialScene matScene = resolveLumenHardwareMaterialScene(params.hwMaterial);
    LumenReSTIRSample fresh = traceRestirSample(
        hwScene, matScene, params.sky, params.heightFog,
        params.cacheIndirection, params.cacheClipmaps, params.cacheRadiance,
        params.flags,
        histWorldPos, histDepth, histNormal, history.sample.rayDirection,
        params.maxTraceDistance, params.maxRayIntensity,
        params.rayBias, params.minSurfaceCacheDistance,
        unusedNeedsHit, unusedBookmark);
#else
    LumenReSTIRSample fresh = traceRestirSample(
        hwScene, params.sky, params.heightFog,
        params.cacheIndirection, params.cacheClipmaps, params.cacheRadiance,
        params.flags,
        histWorldPos, histDepth, histNormal, history.sample.rayDirection,
        params.maxTraceDistance, params.maxRayIntensity,
        params.rayBias, params.minSurfaceCacheDistance,
        unusedNeedsHit, unusedBookmark);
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
//          (Optional Wave/Workgroup-Compacted Two-Pass Hit-Lighting Lite)
// ============================================================================
#if defined(METALLIC_LUMEN_RESTIR_COMPACT_HIT_LIGHTING) && METALLIC_LUMEN_RESTIR_COMPACT_HIT_LIGHTING
groupshared uint sharedHitLightingGroupCount;
groupshared uint sharedHitLightingGlobalBase;
#endif

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReSTIRInitialSampleMain(uint3 thread : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex)
{
    LumenReSTIRInitialSampleParams params = getParameters<LumenReSTIRInitialSampleParams>();
    const uint2 reservoirCoord = thread.xy;
    const bool inBounds = all(reservoirCoord < uint2(params.reservoirWidth, params.reservoirHeight));

    bool needsHitLighting = false;
    LumenReSTIRHitLightingItem hitBookmark = (LumenReSTIRHitLightingItem)0;

    if (inBounds) {
        const uint2 viewSize = uint2(params.width, params.height);
        const uint2 screenCoord = restirScreenCoordFromReservoir(
            reservoirCoord, params.temporalIndex, params.downsampleFactor, viewSize);

        float4 receiverPos;
        if ((params.flags & kRestirTraceFlagUseSceneDepth) != 0u) {
            float deviceZ = resolveUniform(params.sceneDepth).Load(int3(screenCoord, 0));
            if (deviceZ > 0.0f) {
                ViewConstants view = resolveUniform(params.view)[0];
                ScreenTraceProjection proj = makeScreenTraceProjection(view.current, view.jitter.xy);
                receiverPos = lumenReconstructWorldPosition(proj, screenCoord, deviceZ);
            } else {
                receiverPos = 0.0f;
            }
        } else {
            receiverPos = resolveUniform(params.position).Load(int3(screenCoord, 0));
        }
        RWTexture2D<uint2> outDownGeom = resolveUniform(params.outDownsampledGeom);
        RWTexture2D<uint4> outGeom = resolveUniform(params.outReservoirGeom);
        RWTexture2D<float4> outRad = resolveUniform(params.outReservoirRadiance);

        bool validReceiver = receiverPos.w > 0.0f;
        float3 worldNormal = float3(0.0f, 1.0f, 0.0f);
        if (validReceiver) {
            float3 normalRaw = resolveUniform(params.normal).Load(int3(screenCoord, 0)).xyz;
            float nLenSq = dot(normalRaw, normalRaw);
            if (nLenSq > 1e-8f) {
                worldNormal = normalRaw * rsqrt(nLenSq);
            } else {
                validReceiver = false;
            }
        }

        if (!validReceiver) {
            outDownGeom[reservoirCoord] = uint2(asuint(-1.0f), 0u);
            storeRestirReservoir(outGeom, outRad, reservoirCoord, initEmptyRestirReservoir());
        } else {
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
                params.rayBias, params.minSurfaceCacheDistance,
                needsHitLighting, hitBookmark);
#else
            LumenReSTIRSample sample = traceRestirSample(
                hwScene, params.sky, params.heightFog,
                params.cacheIndirection, params.cacheClipmaps, params.cacheRadiance,
                params.flags,
                receiverPos.xyz, receiverPos.w, worldNormal, rayDir,
                params.maxTraceDistance, params.maxRayIntensity,
                params.rayBias, params.minSurfaceCacheDistance,
                needsHitLighting, hitBookmark);
#endif

            LumenReSTIRReservoir reservoir = {};
            reservoir.sample = sample;
            // Always record M = 1 for valid receiver pixels (even dark hits) so dark energy stays unbiased!
            reservoir.M = 1.0f;
            if (needsHitLighting) {
                // Stash 1/samplePdf in W so Pass 1B can finalize W after evaluating Tier 2 Hit-Lighting.
                reservoir.W = 1.0f / samplePdf;
                hitBookmark.packedCoord = (reservoirCoord.x & 0xffffu) | ((reservoirCoord.y & 0xffffu) << 16u);
            } else {
                float pHat = restirTargetPdf(worldNormal, sample.rayDirection, sample.outgoingRadiance);
                reservoir.W = pHat > 1e-7f ? (1.0f / samplePdf) : 0.0f;
            }
            storeRestirReservoir(outGeom, outRad, reservoirCoord, reservoir);
        }
    }

#if defined(METALLIC_LUMEN_RESTIR_COMPACT_HIT_LIGHTING) && METALLIC_LUMEN_RESTIR_COMPACT_HIT_LIGHTING
    if (groupIndex == 0u) {
        sharedHitLightingGroupCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint localSlot = 0u;
    if (needsHitLighting) {
        InterlockedAdd(sharedHitLightingGroupCount, 1u, localSlot);
    }
    GroupMemoryBarrierWithGroupSync();
    if (groupIndex == 0u && sharedHitLightingGroupCount > 0u) {
        InterlockedAdd(resolveUniform(params.hitLightingCount)[0], sharedHitLightingGroupCount, sharedHitLightingGlobalBase);
    }
    GroupMemoryBarrierWithGroupSync();
    if (needsHitLighting) {
        const uint globalSlot = sharedHitLightingGlobalBase + localSlot;
        if (globalSlot < params.maxHitLightingItems) {
            resolveUniform(params.hitLightingItems)[globalSlot] = hitBookmark;
        }
    }
#endif
}

#if defined(METALLIC_LUMEN_HWRT_HIT_LIGHTING) && METALLIC_LUMEN_HWRT_HIT_LIGHTING
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenReSTIRHitLightingMain(uint3 thread : SV_DispatchThreadID)
{
    LumenReSTIRHitLightingParams params = getParameters<LumenReSTIRHitLightingParams>();
    const uint count = min(resolveUniform(params.hitLightingCount)[0], params.maxItems);
    const uint idx = thread.x;
    if (idx >= count) {
        return;
    }

    const LumenReSTIRHitLightingItem item = resolveUniform(params.hitLightingItems)[idx];
    const uint2 coord = uint2(item.packedCoord & 0xffffu, item.packedCoord >> 16u);

    float receiverDepth = 0.0f;
    float3 receiverNormal = float3(0.0f);
    if (!unpackRestirDownsampledGeom(resolveUniform(params.downsampledGeom).Load(int3(coord, 0)), receiverDepth, receiverNormal)) {
        return;
    }

    ViewConstants view = resolveUniform(params.view)[0];
    ScreenTraceProjection currProj = makeScreenTraceProjection(view.current, view.jitter.xy);
    const float3 receiverPos = restirWorldPosFromDepth(
        currProj, coord, params.temporalIndex, params.downsampleFactor, uint2(params.width, params.height), receiverDepth);

    RWTexture2D<uint4> outGeom = resolveUniform(params.outReservoirGeom);
    RWTexture2D<float4> outRad = resolveUniform(params.outReservoirRadiance);
    const uint4 g = outGeom[coord];
    const float3 rayDir = unpackRestirOct16(g.x);
    const float sampleHitDist = asfloat(g.y);
    uint sampleFlags = 0u;
    const float3 hitNormal = unpackRestirNormalAndFlags(g.z, sampleFlags);
    const float invSamplePdf = asfloat(g.w);

    const float normalBias = max(params.rayBias, min(max(receiverDepth, 0.0f) * 0.0015f, 0.05f));
    const float3 hitPosition = (receiverPos + receiverNormal * normalBias) + rayDir * item.rayHitT;
    const float2 bary = float2(
        float(item.packedBary & 0xffffu) * (1.0f / 65535.0f),
        float(item.packedBary >> 16u) * (1.0f / 65535.0f));

    LumenHardwareTraceScene hwScene = resolveLumenHardwareTraceScene(params.hwTrace);
    LumenHardwareMaterialScene matScene = resolveLumenHardwareMaterialScene(params.hwMaterial);
    float3 lighting = evaluateLumenHardwareHitLightingBookmark(
        hwScene, matScene, item.instanceId, item.clusterId, item.triangleIndex, bary,
        hitPosition, hitNormal, 0xffu);
    if ((params.flags & kRestirTraceFlagHeightFog) != 0u) {
        lighting = applyLumenHeightFog(lighting, params.heightFog, receiverPos, rayDir, sampleHitDist, true);
    }
    lighting = clampRestirRadiance(lighting, params.maxRayIntensity);

    const float pHat = restirTargetPdf(receiverNormal, rayDir, lighting);
    const float finalW = (pHat > 1e-7f && isfinite(invSamplePdf) && invSamplePdf > 0.0f) ? invSamplePdf : 0.0f;

    outGeom[coord] = uint4(g.x, g.y, g.z, asuint(finalW));
    outRad[coord] = float4(lighting, 1.0f);
}
#endif
#endif // METALLIC_LUMEN_RESTIR_HWRT

[shader("compute")]
[numthreads(1, 1, 1)]
void lumenReSTIRInitHitLightingCountMain()
{
    LumenReSTIRHitLightingDispatchParams params = getParameters<LumenReSTIRHitLightingDispatchParams>();
    resolveUniform(params.hitLightingCount)[0] = 0u;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void lumenReSTIRSetupHitLightingArgsMain()
{
    LumenReSTIRHitLightingDispatchParams params = getParameters<LumenReSTIRHitLightingDispatchParams>();
    const uint count = min(resolveUniform(params.hitLightingCount)[0], params.maxItems);
    RWStructuredBuffer<uint> args = resolveUniform(params.hitLightingArgs);
    args[0] = (count + 63u) / 64u;
    args[1] = 1u;
    args[2] = 1u;
}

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

    ViewCameraConstants prevCam = view.previous;
    float3 prevForward = ScenePath.cameraForwardFrom(prevCam.eye, prevCam.center);
    float3 prevWorldPos = currWorldPos;
    float reprojectedDepth = 0.0f;
    float2 historyUV = 0.0f;
    bool projected = false;

    if ((params.flags & kRestirTemporalFlagUseMotionVectors) != 0u) {
        if (view.frame.y != 0u) {
            float2 mv = resolveUniform(params.motionVectors).Load(int3(screenCoord, 0));
            float2 currJitteredUV = (float2(screenCoord) + 0.5f + view.jitter.xy) / float2(viewSize);
            historyUV = currJitteredUV + mv - view.jitter.zw / float2(viewSize);
            reprojectedDepth = dot(currWorldPos - prevCam.eye.xyz, prevForward);
            projected = reprojectedDepth >= prevCam.clipOrtho.x && reprojectedDepth <= prevCam.clipOrtho.y;
        }
    } else {
        bool prevPosValid = true;
        if ((params.flags & kRestirTemporalFlagHasPrevPos) != 0u) {
            float4 prevSurf = resolveUniform(params.previousPosition).Load(int3(screenCoord, 0));
            if (prevSurf.w > 0.0f) {
                prevWorldPos = prevSurf.xyz;
            } else {
                prevPosValid = false;
            }
        }
        if (prevPosValid) {
            reprojectedDepth = dot(prevWorldPos - prevCam.eye.xyz, prevForward);
            projected = reprojectedDepth >= prevCam.clipOrtho.x && reprojectedDepth <= prevCam.clipOrtho.y &&
                ScenePath.projectWorldToUv(prevWorldPos, prevCam.eye, prevCam.center,
                    prevCam.upProjection, prevCam.viewport, prevCam.clipOrtho, historyUV);
            if (projected) {
                historyUV -= view.jitter.zw / float2(viewSize);
            }
        }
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
    RestirScreenToWorldBasis prevBasis = makeRestirScreenToWorldBasis(
        prevProj, view.jitter.zw, prevCam.viewport.yz, params.prevTemporalIndex, params.downsampleFactor, viewSize);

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
        if (dot(currNormal, candNormal) < params.normalDotThreshold) {
            continue;
        }
        float3 candWorldPos = restirWorldPosFromBasis(prevBasis, uint2(candCoord), candDepth);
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
    Texture2D<float> closestHZB,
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

    uint2 hzbExtent = max(traceView.state.yz, 1u);
    uint2 activeMip0 = min(max((viewSize + 1u) >> 1u, 1u), hzbExtent);
    float2 hzbUvScale = float2(viewSize) * 0.5f;

    const uint numSteps = 8u;
    const float invSteps = 1.0f / float(numSteps);
    for (uint s = 0u; s < numSteps; ++s) {
        float t = (float(s) + 0.5f + stepNoise * 0.5f) * invSteps;
        float3 uvz = lerp(startUVz, endUVz, t);
        if (any(uvz.xy <= 0.0f) || any(uvz.xy >= 1.0f) || uvz.z <= 0.0f || uvz.z >= 1.0f) {
            break;
        }
        uint2 px = min(uint2(uvz.xy * hzbUvScale), activeMip0 - 1u);
        float sceneDeviceZ = closestHZB.Load(int3(px, 0));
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

static const float kRestirSpatialRadiusLut4[4] = {
    0.25034712f, 0.52039623f, 0.73139268f, 0.91494115f
};

int2 restirSpatialNeighborOffsetFromDir(float2 rotDir, uint sampleIndex, uint numSamples, float kernelRadiusPx)
{
    const float radiusNorm = (numSamples == 4u)
        ? kRestirSpatialRadiusLut4[sampleIndex & 3u]
        : pow((float(sampleIndex) + 0.5f) / float(numSamples), 0.666f);
    return int2(round(rotDir * (radiusNorm * kernelRadiusPx)));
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
    const uint2 maxScreenCoord = viewSize - 1u;
    const float2 invViewSize = 1.0f / float2(viewSize);
    const uint2 tileJitter = restirTileJitter(params.temporalIndex, params.downsampleFactor);
    ScreenTraceProjection currProj = makeScreenTraceProjection(view.current, view.jitter.xy);
    float3 centerPos = restirWorldPosFromDepthFast(
        currProj, reservoirCoord, tileJitter, params.downsampleFactor, maxScreenCoord, invViewSize, centerDepth);

    Texture2D<uint4> inGeomTex = resolveUniform(params.inReservoirGeom);
    Texture2D<float4> inRadTex = resolveUniform(params.inReservoirRadiance);
    LumenReSTIRReservoir canonical = loadRestirReservoir(inGeomTex, inRadTex, reservoirCoord);

    const uint numSamples = clamp(params.numSamples, 1u, 8u);
    // Multi-scale progressive spatial radius across passes (coarse global propagation -> fine local refinement).
    const float decay = clamp(params.spatialRadiusDecay, 0.1f, 1.0f);
    const float passRadiusScale = (params.numPasses > 1u && params.passIndex > 0u)
        ? pow(decay, float(params.passIndex))
        : 1.0f;
    const float kernelRadiusPx = max(params.kernelRadiusFraction * float(resSize.x) * passRadiusScale, 2.5f);
    Texture2D<float> blueNoise = resolveUniform(params.blueNoiseScalar);

    // Include passIndex in RNG frame stream so consecutive spatial passes use independent rotations & swaps.
    const uint passFrameSeed = params.temporalIndex * max(params.numPasses, 1u) + params.passIndex;
    const float baseNoise = lumenProbeBlueNoiseScalar(blueNoise, reservoirCoord, passFrameSeed);
    float2 initRotDir;
    sincos((baseNoise + 0.37f * float(params.passIndex)) * kRestirGoldenAngle, initRotDir.y, initRotDir.x);

    const bool isFinalPass = (params.passIndex + 1u) >= params.numPasses;
#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
    const bool useHwrtLazy = params.visibilityMode == kRestirVisibilityHwrtLazy;
    const bool useHwrtFinal = params.visibilityMode == kRestirVisibilityHwrtFinal && isFinalPass;
#else
    const bool useHwrtLazy = false;
    const bool useHwrtFinal = false;
#endif
    const bool useScreenLazy = params.visibilityMode == kRestirVisibilityScreenHZB;

    // Zero-spill Pass 1: record an 8-bit validMask + exact validCount K (single sincos + incremental rotation).
    const float maxDepthDiff = params.planeErrorThreshold * 4.0f * max(centerDepth, 0.05f);
    const float maxPlaneDist = params.planeErrorThreshold * max(centerDepth, 0.05f);
    uint validMask = 0u;
    uint validCount = 0u;
    float2 rotDir = initRotDir;
    for (uint s = 0u; s < numSamples; ++s) {
        const int2 offset = restirSpatialNeighborOffsetFromDir(rotDir, s, numSamples, kernelRadiusPx);
        rotDir = float2(
            rotDir.x * kRestirGoldenCos - rotDir.y * kRestirGoldenSin,
            rotDir.x * kRestirGoldenSin + rotDir.y * kRestirGoldenCos);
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
        if (dot(centerNormal, nNorm) < params.normalDotThreshold || abs(nDepth - centerDepth) > maxDepthDiff) {
            continue;
        }
        float3 nPos = restirWorldPosFromDepthFast(
            currProj, nCoord, tileJitter, params.downsampleFactor, maxScreenCoord, invViewSize, nDepth);
        if (abs(dot(nPos - centerPos, centerNormal)) > maxPlaneDist) {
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
    rotDir = initRotDir;
    for (uint s = 0u; s < numSamples; ++s) {
        const float2 curRotDir = rotDir;
        rotDir = float2(
            rotDir.x * kRestirGoldenCos - rotDir.y * kRestirGoldenSin,
            rotDir.x * kRestirGoldenSin + rotDir.y * kRestirGoldenCos);
        if ((validMask & (1u << s)) == 0u) {
            continue;
        }
        const int2 offset = restirSpatialNeighborOffsetFromDir(curRotDir, s, numSamples, kernelRadiusPx);
        uint2 nCoord = uint2(int2(reservoirCoord) + offset);
        float nDepth = 0.0f;
        float3 nNorm = float3(0.0f);
        unpackRestirDownsampledGeom(downGeomTex.Load(int3(nCoord, 0)), nDepth, nNorm);
        float3 nPos = restirWorldPosFromDepthFast(
            currProj, nCoord, tileJitter, params.downsampleFactor, maxScreenCoord, invViewSize, nDepth);
        LumenReSTIRReservoir nR = loadRestirReservoir(inGeomTex, inRadTex, nCoord);

        float uSwap = lumenProbeBlueNoiseScalar(blueNoise, reservoirCoord, passFrameSeed * 11u + validIdx + 1u);
        ++validIdx;

        // If lazy visibility (hwrtLazy or screenHZB) is enabled, check shifted neighbor sample visibility.
        if (useHwrtLazy || useScreenLazy) {
            LumenReSTIRSample testShift;
            float testJ = restirShiftSample(centerPos, centerNormal, nPos, nR.sample, testShift);
            if (testJ > 0.0f && nR.W > 0.0f && any(nR.sample.outgoingRadiance > 1e-6f)) {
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

    // Default hwrtFinal mode: trace at most 1 short hardware visibility ray only when a live neighbor sample won.
    if (useHwrtFinal && combiner.selectedFromNeighbor && outR.W > 0.0f &&
        any(outR.sample.outgoingRadiance > 1e-6f) &&
        dot(centerNormal, outR.sample.rayDirection) > 1e-4f) {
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
float ggxSpecLobePdfFast(float3 N, float3 V, float3 L, float a2, float a2Over4Pi)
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
    float d = (NoH * a2 - NoH) * NoH + 1.0f;
    // Exact normalized GGX half-vector PDF transformed to incident solid angle L: integrates to 1 over hemisphere.
    return min((a2Over4Pi * NoH) / max(d * d * VoH, 1e-6f), 16.0f);
}

// Fast upsample tap accumulator operating on preloaded reservoir texels:
// skips unused oct14 hitNormal decode, shares baseLuma between diffuse variance & GGX Karis tonemap,
// early-outs below-horizon rays, and folds scalar weights into single float3 FMAs.
void accumulateUpsampleLoadedTap(
    uint4 geom,
    float4 rad,
    float weight,
    float3 worldNormal,
    float3 viewDir,
    float specA2,
    float specA2Over4Pi,
    bool evalRoughSpec,
    float maxTraceDistance,
    inout float3 diffuseSum,
    inout float3 specSum,
    inout float hitDistSum,
    inout float movingSum,
    inout float totalWeight,
    inout float lumaSum,
    inout float lumaSqSum)
{
    if (!isfinite(rad.a) || rad.a <= 0.0f) {
        return;
    }
    const uint flags = geom.z & 0xfu;
    const float wRaw = asfloat(geom.w);
    const float W = (isfinite(wRaw) && wRaw > 0.0f) ? wRaw : 0.0f;

    const float3 radRgb = max(rad.rgb, float3(0.0f));
    if (W > 0.0f && any(radRgb > 0.0f)) {
        const float3 rayDir = unpackRestirOct16(geom.x);
        const float NoL = dot(worldNormal, rayDir);
        if (NoL > 0.0f) {
            const float3 sampleLighting = radRgb * W;
            // Scale by 1/pi once after the loop (linear for both diffuseSum and luminance moments).
            diffuseSum += sampleLighting * (NoL * weight);
            const float baseLuma = Metallic.WorkingColor::luminance(sampleLighting);

#if !defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_ROUGH_SPEC) || METALLIC_LUMEN_RESTIR_UPSAMPLE_ROUGH_SPEC
            if (evalRoughSpec) {
                const float specPdf = ggxSpecLobePdfFast(worldNormal, viewDir, rayDir, specA2, specA2Over4Pi);
                if (specPdf > 0.0f) {
                    specSum += sampleLighting * ((specPdf * weight) / (1.0f + baseLuma * specPdf));
                }
            }
#endif

#if !defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_VARIANCE) || METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_VARIANCE
            const float luma = baseLuma * NoL;
            lumaSum += weight * luma;
            lumaSqSum += weight * (luma * luma);
#endif
        }
    }

#if defined(METALLIC_LUMEN_RESTIR_EXPORT_NRD) && METALLIC_LUMEN_RESTIR_EXPORT_NRD
    float tapHitDist = 0.0f;
    if ((flags & kRestirFlagValid) != 0u) {
        const bool isFiniteHit = (flags & kRestirFlagHit) != 0u && (flags & kRestirFlagWRC) == 0u;
        tapHitDist = isFiniteHit ? max(asfloat(geom.y), 0.0f) : maxTraceDistance;
    }
    hitDistSum += tapHitDist * weight;
#endif

#if !defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_FAST_UPDATE) || METALLIC_LUMEN_RESTIR_UPSAMPLE_FAST_UPDATE
    if ((flags & kRestirFlagMoving) != 0u) {
        movingSum += weight;
    }
#endif
    totalWeight += weight;
}

void accumulateUpsampleTapFast(
    Texture2D<uint4> geomTex,
    Texture2D<float4> radTex,
    uint2 rCoord,
    float weight,
    float3 worldNormal,
    float3 viewDir,
    float specA2,
    float specA2Over4Pi,
    bool evalRoughSpec,
    float maxTraceDistance,
    inout float3 diffuseSum,
    inout float3 specSum,
    inout float hitDistSum,
    inout float movingSum,
    inout float totalWeight,
    inout float lumaSum,
    inout float lumaSqSum)
{
    const int3 tapCoord = int3(rCoord, 0);
    const uint4 geom = geomTex.Load(tapCoord);
    const float4 rad = radTex.Load(tapCoord);
    accumulateUpsampleLoadedTap(geom, rad, weight, worldNormal, viewDir, specA2, specA2Over4Pi,
        evalRoughSpec, maxTraceDistance, diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
}

static const float kRestirSqrtLut16[16] = {
    0.0f, 1.0f, 1.41421356f, 1.73205081f,
    2.0f, 2.23606798f, 2.44948974f, 2.64575131f,
    2.82842712f, 3.0f, 3.16227766f, 3.31662479f,
    3.46410162f, 3.60555128f, 3.74165739f, 3.87298335f
};

// Exact algebraic scalar plane-distance coefficients for bilinear/spiral bilateral upsample:
//   planeDist(rc, d) = abs(dot(worldPos(rc, d) - receiverPos, worldNormal))
// Collapses per-tap 3D world-position reconstruction + 3D dot product into 2 scalar FMAs with 0 B groupshared.
struct RestirUpsamplePlaneEval
{
    float nOriginDelta;
    float nBaseDir;
    float nStepX;
    float nStepY;
    float nBaseDirFolded;
    float nStepXFolded;
    float nStepYFolded;
    float negDepthScaleInvDepthSq;
    float normalWeightPower;
    uint2 tileJitter;
    uint2 maxScreenCoord;
    uint  downsampleFactor;
    bool  orthographic;
    bool  canUseFoldedResCoord;
};

RestirUpsamplePlaneEval makeRestirUpsamplePlaneEval(
    RestirScreenToWorldBasis b, uint2 resSize, float3 centerPos, float centerDepth, float3 centerNormal,
    float depthWeightScale, float normalWeightPower)
{
    RestirUpsamplePlaneEval ev;
    ev.nStepX = dot(b.stepX, centerNormal);
    ev.nStepY = dot(b.stepY, centerNormal);
    ev.nBaseDir = dot(b.baseDir, centerNormal);
    ev.nOriginDelta = dot((b.orthographic ? b.orthoOrigin : b.eye) - centerPos, centerNormal);
    const float dsF = float(b.downsampleFactor);
    ev.nStepXFolded = ev.nStepX * dsF;
    ev.nStepYFolded = ev.nStepY * dsF;
    ev.nBaseDirFolded = ev.nBaseDir + float(b.tileJitter.x) * ev.nStepX + float(b.tileJitter.y) * ev.nStepY;
    const float invDepth = 1.0f / max(centerDepth, 0.05f);
    ev.negDepthScaleInvDepthSq = -depthWeightScale * (invDepth * invDepth);
    ev.normalWeightPower = normalWeightPower;
    ev.tileJitter = b.tileJitter;
    ev.maxScreenCoord = b.maxScreenCoord;
    ev.downsampleFactor = b.downsampleFactor;
    ev.orthographic = b.orthographic;
    ev.canUseFoldedResCoord = !b.orthographic &&
        all((resSize - 1u) * b.downsampleFactor + b.tileJitter <= b.maxScreenCoord);
    return ev;
}

float evalRestirUpsampleBilateralWeight(
    RestirUpsamplePlaneEval ev, float3 centerNormal, uint2 rCoord, uint2 rawDown)
{
    const float sDepth = asfloat(rawDown.x);
    if (sDepth <= 0.0f) {
        return 0.0f;
    }
    float planeDist;
    if (ev.canUseFoldedResCoord) {
        planeDist = abs(ev.nOriginDelta + (ev.nBaseDirFolded + float(rCoord.x) * ev.nStepXFolded + float(rCoord.y) * ev.nStepYFolded) * sDepth);
    } else {
        const uint2 sc = min(rCoord * ev.downsampleFactor + ev.tileJitter, ev.maxScreenCoord);
        planeDist = ev.orthographic
            ? abs(ev.nOriginDelta + float(sc.x) * ev.nStepX + float(sc.y) * ev.nStepY + ev.nBaseDir * sDepth)
            : abs(ev.nOriginDelta + (ev.nBaseDir + float(sc.x) * ev.nStepX + float(sc.y) * ev.nStepY) * sDepth);
    }
    const float depthExp = (planeDist * planeDist) * ev.negDepthScaleInvDepthSq;
    // Early-out before octahedral normal unpack and exp2 when depth weight alone is < 1e-5 (exp2(-16.61) < 1e-5).
    if (depthExp < -16.61f) {
        return 0.0f;
    }
    // Decode octahedral normal without rsqrt when power == 8: cos^2 = (dot(N, u)^2) / dot(u, u).
    const int qx = int(rawDown.y << 16u) >> 16;
    const int qy = int(rawDown.y) >> 16;
    const float2 oct = float2(float(qx), float(qy)) * (1.0f / 32767.0f);
    float3 uNorm = float3(oct.x, oct.y, 1.0f - abs(oct.x) - abs(oct.y));
    const float octFold = max(-uNorm.z, 0.0f);
    uNorm.x += uNorm.x >= 0.0f ? -octFold : octFold;
    uNorm.y += uNorm.y >= 0.0f ? -octFold : octFold;
    const float uDot = dot(centerNormal, uNorm);
    if (uDot <= 0.0f) {
        return 0.0f;
    }
    const float uLenSq = dot(uNorm, uNorm);
    float normalW;
    if (ev.normalWeightPower == 8.0f) {
        const float c2 = min((uDot * uDot) / uLenSq, 1.0f);
        const float c4 = c2 * c2;
        normalW = c4 * c4;
    } else {
        const float normalCos = saturate(uDot * rsqrt(uLenSq));
        normalW = pow(normalCos, ev.normalWeightPower);
    }
    if (normalW <= 1e-5f) {
        return 0.0f;
    }
    return exp2(depthExp) * normalW;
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
    const uint2 resSize = uint2(params.reservoirWidth, params.reservoirHeight);

    const int3 texel = int3(pixel, 0);
    const bool useSceneDepth = (params.flags & kRestirUpsampleFlagUseSceneDepth) != 0u;
    float deviceZ = 0.0f;
    float4 receiverPos = 0.0f;
    bool isSky = false;
    if (useSceneDepth) {
        deviceZ = resolveUniform(params.sceneDepth).Load(texel);
        isSky = deviceZ <= 0.0f;
    } else {
        receiverPos = resolveUniform(params.position).Load(texel);
        isSky = receiverPos.w <= 0.0f;
    }

#if defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_IRRADIANCE)
    const bool writeIrradiance = METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_IRRADIANCE != 0;
#else
    const bool writeIrradiance = (params.flags & kRestirUpsampleFlagWriteIrradiance) != 0u;
#endif
#if defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_ROUGH_SPEC)
    const bool writeRoughSpec = METALLIC_LUMEN_RESTIR_UPSAMPLE_ROUGH_SPEC != 0;
#else
    const bool writeRoughSpec = (params.flags & kRestirUpsampleFlagWriteRoughSpec) != 0u;
#endif
#if defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_VARIANCE)
    const bool writeVariance = METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_VARIANCE != 0;
#else
    const bool writeVariance = (params.flags & kRestirUpsampleFlagWriteVariance) != 0u;
#endif
#if defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_DEBUG)
    const bool writeDebug = METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_DEBUG != 0;
#else
    const bool writeDebug = (params.flags & kRestirUpsampleFlagWriteDebug) != 0u;
#endif
#if defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_FAST_UPDATE)
    const bool fastUpdate = METALLIC_LUMEN_RESTIR_UPSAMPLE_FAST_UPDATE != 0;
#else
    const bool fastUpdate = (params.flags & kRestirUpsampleFlagFastUpdate) != 0u;
#endif
#if defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_COLOR)
    const bool writeColor = METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_COLOR != 0;
#else
    const bool writeColor = (params.flags & kRestirUpsampleFlagWriteColor) != 0u;
#endif
#if defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_DIFFUSE)
    const bool writeDiffuse = METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_DIFFUSE != 0;
#else
    const bool writeDiffuse = (params.flags & kRestirUpsampleFlagWriteDiffuse) != 0u;
#endif

    if (isSky) {
        if (writeDiffuse) {
            resolveUniform(params.outIndirectDiffuse)[pixel] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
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

    ViewConstants view = resolveUniform(params.view)[0];
    ScreenTraceProjection currProj = makeScreenTraceProjection(view.current, view.jitter.xy);
    RestirScreenToWorldBasis currBasis = makeRestirScreenToWorldBasis(
        currProj, view.jitter.xy, view.current.viewport.yz, params.temporalIndex, params.downsampleFactor, viewSize);
    if (useSceneDepth) {
        const float depth = screenTraceConvertFromDeviceZ(currProj, deviceZ);
        const float3 pos = currBasis.orthographic
            ? (currBasis.orthoOrigin + float(pixel.x) * currBasis.stepX + float(pixel.y) * currBasis.stepY + currBasis.baseDir * depth)
            : (currBasis.eye + (currBasis.baseDir + float(pixel.x) * currBasis.stepX + float(pixel.y) * currBasis.stepY) * depth);
        receiverPos = float4(pos, depth);
    }

    Texture2D<uint4> geomTex = resolveUniform(params.reservoirGeom);
    Texture2D<float4> radTex = resolveUniform(params.reservoirRadiance);
    Texture2D<uint2> downGeomTex = resolveUniform(params.downsampledGeom);

    float3 normalRaw = resolveUniform(params.normal).Load(texel).xyz;
    float nLenSq = dot(normalRaw, normalRaw);
    float3 worldNormal = nLenSq > 1e-8f ? (normalRaw * rsqrt(nLenSq)) : float3(0.0f, 1.0f, 0.0f);

    float3 viewDir = float3(0.0f, 0.0f, 1.0f);
    float roughness = 1.0f;
    float diffuseLerp = 1.0f;
    float specA2 = 1.0f;
    float specA2Over4Pi = 1.0f / (4.0f * kLumenProbePi);
    bool evalRoughSpec = false;
    if (writeRoughSpec) {
        roughness = resolveUniform(params.specular).Load(texel).w;
        diffuseLerp = lumenProbeRoughSpecularDiffuseLerp(roughness);
        const float sampleRoughness = max(roughness, 0.2f);
        const float specA = sampleRoughness * sampleRoughness;
        specA2 = specA * specA;
        specA2Over4Pi = specA2 * (1.0f / (4.0f * kLumenProbePi));
        evalRoughSpec = diffuseLerp < 1.0f;
        if (evalRoughSpec) {
            viewDir = view.current.upProjection.w > 0.5f
                ? -ScenePath.cameraForwardFrom(view.current.eye, view.current.center)
                : normalize(view.current.eye.xyz - receiverPos.xyz);
        }
    }

    const uint2 tileJitter = currBasis.tileJitter;
    const RestirUpsamplePlaneEval planeEval = makeRestirUpsamplePlaneEval(
        currBasis, resSize, receiverPos.xyz, receiverPos.w, worldNormal,
        params.depthWeightScale, params.normalWeightPower);

    float3 diffuseSum = float3(0.0f);
    float3 specSum = float3(0.0f);
    float hitDistSum = 0.0f;
    float movingSum = 0.0f;
    float totalWeight = 0.0f;
    float lumaSum = 0.0f;
    float lumaSqSum = 0.0f;
#if defined(METALLIC_LUMEN_RESTIR_EXPORT_NRD) && METALLIC_LUMEN_RESTIR_EXPORT_NRD
    const float nrdMaxTraceDistance = max(params.maxTraceDistance, 0.0f);
#else
    const float nrdMaxTraceDistance = 0.0f;
#endif

#if defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_METHOD)
    const uint upsampleMethod = uint(METALLIC_LUMEN_RESTIR_UPSAMPLE_METHOD);
#else
    const uint upsampleMethod = params.upsampleMethod;
#endif
    if (upsampleMethod == kRestirUpsamplePassthrough ||
        (params.downsampleFactor == 1u && upsampleMethod != kRestirUpsampleSpiral)) {
        uint2 rCoord = min(pixel / params.downsampleFactor, resSize - 1u);
        accumulateUpsampleTapFast(geomTex, radTex, rCoord, 1.0f,
            worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
            diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
    } else if (upsampleMethod == kRestirUpsampleJitteredBilinear) {
        float2 aligned = (float2(pixel) - float2(tileJitter)) / float(params.downsampleFactor);
        int2 baseCoord = clamp(int2(floor(aligned)), int2(0), max(int2(resSize) - 2, int2(0)));
        float2 fracCoord = saturate(aligned - float2(baseCoord));
        float4 bilWeights = float4(
            (1.0f - fracCoord.x) * (1.0f - fracCoord.y),
            fracCoord.x * (1.0f - fracCoord.y),
            (1.0f - fracCoord.x) * fracCoord.y,
            fracCoord.x * fracCoord.y);
        const uint2 rc0 = min(uint2(baseCoord), resSize - 1u);
        const uint2 rc1 = min(uint2(baseCoord + int2(1, 0)), resSize - 1u);
        const uint2 rc2 = min(uint2(baseCoord + int2(0, 1)), resSize - 1u);
        const uint2 rc3 = min(uint2(baseCoord + int2(1, 1)), resSize - 1u);
        const uint2 dg0 = downGeomTex.Load(int3(rc0, 0));
        const uint2 dg1 = downGeomTex.Load(int3(rc1, 0));
        const uint2 dg2 = downGeomTex.Load(int3(rc2, 0));
        const uint2 dg3 = downGeomTex.Load(int3(rc3, 0));
        const float w0 = bilWeights.x * evalRestirUpsampleBilateralWeight(planeEval, worldNormal, rc0, dg0);
        const float w1 = bilWeights.y * evalRestirUpsampleBilateralWeight(planeEval, worldNormal, rc1, dg1);
        const float w2 = bilWeights.z * evalRestirUpsampleBilateralWeight(planeEval, worldNormal, rc2, dg2);
        const float w3 = bilWeights.w * evalRestirUpsampleBilateralWeight(planeEval, worldNormal, rc3, dg3);
        const bool a0 = w0 > 1e-5f;
        const bool a1 = w1 > 1e-5f;
        const uint4 g0 = a0 ? geomTex.Load(int3(rc0, 0)) : uint4(0u);
        const float4 r0 = a0 ? radTex.Load(int3(rc0, 0)) : float4(0.0f);
        const uint4 g1 = a1 ? geomTex.Load(int3(rc1, 0)) : uint4(0u);
        const float4 r1 = a1 ? radTex.Load(int3(rc1, 0)) : float4(0.0f);
        if (a0) {
            accumulateUpsampleLoadedTap(g0, r0, w0,
                worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
        }
        if (a1) {
            accumulateUpsampleLoadedTap(g1, r1, w1,
                worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
        }
        const bool a2 = w2 > 1e-5f;
        const bool a3 = w3 > 1e-5f;
        const uint4 g2 = a2 ? geomTex.Load(int3(rc2, 0)) : uint4(0u);
        const float4 r2 = a2 ? radTex.Load(int3(rc2, 0)) : float4(0.0f);
        const uint4 g3 = a3 ? geomTex.Load(int3(rc3, 0)) : uint4(0u);
        const float4 r3 = a3 ? radTex.Load(int3(rc3, 0)) : float4(0.0f);
        if (a2) {
            accumulateUpsampleLoadedTap(g2, r2, w2,
                worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
        }
        if (a3) {
            accumulateUpsampleLoadedTap(g3, r3, w3,
                worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
        }
    } else {
        // Default: Golden-angle spiral upsample aligned to the jittered reservoir grid (fixes UE6 B5).
        // 4-tap batched downGeomTex loads + 2-wide reservoir loads overlap texture latency at 0 B groupshared.
#if defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_NUM_TAPS)
        const uint numTaps = uint(METALLIC_LUMEN_RESTIR_UPSAMPLE_NUM_TAPS);
#else
        const uint numTaps = clamp(params.numSamples, 1u, 16u);
#endif
        const float noise = lumenProbeBlueNoiseScalar(resolveUniform(params.blueNoiseScalar), pixel, params.temporalIndex);
        const float2 centerResFloat = (float2(pixel) - float2(tileJitter)) / float(params.downsampleFactor);
        const int2 centerRes = clamp(int2(round(centerResFloat)), int2(0), int2(resSize) - 1);
        float2 rotDir;
        sincos(noise * kRestirGoldenAngle, rotDir.y, rotDir.x);
        const float radiusStepScale = params.kernelSize * rsqrt(float(numTaps));

        const int2 resSizeInt = int2(resSize);
#if defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_NUM_TAPS)
        [unroll]
#endif
        for (uint sBase = 0u; sBase < numTaps; sBase += 4u) {
            uint2 rc0 = uint2(0u, 0u), rc1 = uint2(0u, 0u), rc2 = uint2(0u, 0u), rc3 = uint2(0u, 0u);
            bool v0 = false, v1 = false, v2 = false, v3 = false;

            // Tap 0 of batch
            {
                const uint s = sBase;
                int2 offset = int2(0, 0);
                if (s > 0u) {
                    rotDir = float2(
                        rotDir.x * kRestirGoldenCos - rotDir.y * kRestirGoldenSin,
                        rotDir.x * kRestirGoldenSin + rotDir.y * kRestirGoldenCos);
                    offset = int2(round(rotDir * (kRestirSqrtLut16[s] * radiusStepScale)));
                }
                const int2 c = centerRes + offset;
                v0 = all(c >= int2(0)) && all(c < resSizeInt);
                rc0 = uint2(c);
            }
            // Tap 1 of batch
            if (sBase + 1u < numTaps) {
                const uint s = sBase + 1u;
                rotDir = float2(
                    rotDir.x * kRestirGoldenCos - rotDir.y * kRestirGoldenSin,
                    rotDir.x * kRestirGoldenSin + rotDir.y * kRestirGoldenCos);
                const int2 c = centerRes + int2(round(rotDir * (kRestirSqrtLut16[s] * radiusStepScale)));
                v1 = all(c >= int2(0)) && all(c < resSizeInt);
                rc1 = uint2(c);
            }
            // Tap 2 of batch
            if (sBase + 2u < numTaps) {
                const uint s = sBase + 2u;
                rotDir = float2(
                    rotDir.x * kRestirGoldenCos - rotDir.y * kRestirGoldenSin,
                    rotDir.x * kRestirGoldenSin + rotDir.y * kRestirGoldenCos);
                const int2 c = centerRes + int2(round(rotDir * (kRestirSqrtLut16[s] * radiusStepScale)));
                v2 = all(c >= int2(0)) && all(c < resSizeInt);
                rc2 = uint2(c);
            }
            // Tap 3 of batch
            if (sBase + 3u < numTaps) {
                const uint s = sBase + 3u;
                rotDir = float2(
                    rotDir.x * kRestirGoldenCos - rotDir.y * kRestirGoldenSin,
                    rotDir.x * kRestirGoldenSin + rotDir.y * kRestirGoldenCos);
                const int2 c = centerRes + int2(round(rotDir * (kRestirSqrtLut16[s] * radiusStepScale)));
                v3 = all(c >= int2(0)) && all(c < resSizeInt);
                rc3 = uint2(c);
            }

            // Issue all 4 downsampled-geometry loads back-to-back to overlap L1/L2 latency.
            const uint2 dg0 = v0 ? downGeomTex.Load(int3(rc0, 0)) : uint2(0u, 0u);
            const uint2 dg1 = v1 ? downGeomTex.Load(int3(rc1, 0)) : uint2(0u, 0u);
            const uint2 dg2 = v2 ? downGeomTex.Load(int3(rc2, 0)) : uint2(0u, 0u);
            const uint2 dg3 = v3 ? downGeomTex.Load(int3(rc3, 0)) : uint2(0u, 0u);

            const float w0 = v0 ? evalRestirUpsampleBilateralWeight(planeEval, worldNormal, rc0, dg0) : 0.0f;
            const float w1 = v1 ? evalRestirUpsampleBilateralWeight(planeEval, worldNormal, rc1, dg1) : 0.0f;
            const float w2 = v2 ? evalRestirUpsampleBilateralWeight(planeEval, worldNormal, rc2, dg2) : 0.0f;
            const float w3 = v3 ? evalRestirUpsampleBilateralWeight(planeEval, worldNormal, rc3, dg3) : 0.0f;

            const bool a0 = w0 > 1e-5f;
            const bool a1 = w1 > 1e-5f;
            const uint4 g0 = a0 ? geomTex.Load(int3(rc0, 0)) : uint4(0u);
            const float4 r0 = a0 ? radTex.Load(int3(rc0, 0)) : float4(0.0f);
            const uint4 g1 = a1 ? geomTex.Load(int3(rc1, 0)) : uint4(0u);
            const float4 r1 = a1 ? radTex.Load(int3(rc1, 0)) : float4(0.0f);
            if (a0) {
                accumulateUpsampleLoadedTap(g0, r0, w0,
                    worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                    diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
            }
            if (a1) {
                accumulateUpsampleLoadedTap(g1, r1, w1,
                    worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                    diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
            }
            const bool a2 = w2 > 1e-5f;
            const bool a3 = w3 > 1e-5f;
            const uint4 g2 = a2 ? geomTex.Load(int3(rc2, 0)) : uint4(0u);
            const float4 r2 = a2 ? radTex.Load(int3(rc2, 0)) : float4(0.0f);
            const uint4 g3 = a3 ? geomTex.Load(int3(rc3, 0)) : uint4(0u);
            const float4 r3 = a3 ? radTex.Load(int3(rc3, 0)) : float4(0.0f);
            if (a2) {
                accumulateUpsampleLoadedTap(g2, r2, w2,
                    worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                    diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
            }
            if (a3) {
                accumulateUpsampleLoadedTap(g3, r3, w3,
                    worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                    diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
            }
        }
    }

    // Fallback to best geometry-aligned 3x3 reservoir if strict bilateral weights rejected all taps.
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
                if (!unpackRestirDownsampledGeom(downGeomTex.Load(int3(c, 0)), sDepth, sNorm)) {
                    continue;
                }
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
            accumulateUpsampleTapFast(geomTex, radTex, bestCoord, 1.0f,
                worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
            lightingValid = totalWeight > 1e-4f;
        }
    }

    float3 irradianceOverPi = float3(0.0f);
    float3 roughSpecOut = float3(0.0f);
    float resolveVariance = 0.0f;
    float encodedAlpha = 0.0f;

    if (lightingValid && totalWeight > 1e-6f) {
        const float invWeight = 1.0f / totalWeight;
        const float invPi = 1.0f / kLumenProbePi;
        const float invWeightPi = invWeight * invPi;
        irradianceOverPi = clampRestirRadiance(diffuseSum * invWeightPi, params.maxRayIntensity);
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
        const float meanLuma = lumaSum * invWeightPi;
        const float rawVar = max(lumaSqSum * (invWeightPi * invPi) - meanLuma * meanLuma, 0.0f);
        const float normVar = rawVar / max(meanLuma * meanLuma + 0.01f, 0.01f);
        resolveVariance = min(normVar, kRestirDisocclusionVarianceCap);

        float movingFraction = fastUpdate ? saturate(movingSum * invWeight) : 0.0f;
        encodedAlpha = max(movingFraction, 0.004f);
    }

    if (writeDiffuse || writeColor) {
        float3 diffuseAlbedo = resolveUniform(params.diffuse).Load(texel).rgb;
        float3 indirectDiffuse = irradianceOverPi * diffuseAlbedo;
        if (writeDiffuse) {
            resolveUniform(params.outIndirectDiffuse)[pixel] = float4(indirectDiffuse, encodedAlpha);
        }
        if (writeColor) {
            float4 direct = resolveUniform(params.directColor).Load(texel);
            resolveUniform(params.outColor)[pixel] = float4(direct.rgb + indirectDiffuse, direct.a);
        }
    }
    if (writeIrradiance) {
        resolveUniform(params.outIndirectIrradiance)[pixel] = float4(irradianceOverPi, encodedAlpha);
    }
    if (writeRoughSpec) {
        resolveUniform(params.outRoughSpecular)[pixel] = float4(roughSpecOut, 0.0f);
    }
    if (writeVariance) {
        resolveUniform(params.outResolveVariance)[pixel] = resolveVariance;
    }
    if (writeDebug) {
        const float2 dbgResFloat = (float2(pixel) - float2(tileJitter)) / float(params.downsampleFactor);
        const uint2 dbgCoord = params.upsampleMethod == kRestirUpsampleSpiral
            ? uint2(clamp(int2(round(dbgResFloat)), int2(0), int2(resSize) - 1))
            : min(pixel / params.downsampleFactor, resSize - 1u);
        const uint4 dbgGeom = geomTex.Load(int3(dbgCoord, 0));
        const float4 dbgRad = radTex.Load(int3(dbgCoord, 0));
        const float dbgW = (isfinite(asfloat(dbgGeom.w)) && asfloat(dbgGeom.w) > 0.0f) ? asfloat(dbgGeom.w) : 0.0f;
        resolveUniform(params.outDebug)[pixel] = (isfinite(dbgRad.a) && dbgRad.a > 0.0f)
            ? float4(dbgRad.a, dbgW, asfloat(dbgGeom.y), float(dbgGeom.z & 0xfu))
            : float4(0.0f);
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
        if ((params.flags & kRestirUpsampleFlagUseMotionVectors) != 0u) {
            nrdMv = resolveUniform(params.motionVectors).Load(texel);
        } else {
            float3 motionWorldPos = receiverPos.xyz;
            if ((params.flags & kRestirUpsampleFlagHasPrevPos) != 0u) {
                float4 prevSurf = resolveUniform(params.previousPosition).Load(texel);
                if (prevSurf.w > 0.5f) {
                    motionWorldPos = prevSurf.xyz;
                }
            }
            nrdMv = ScenePath.motionVectorToPrevious(motionWorldPos, float2(pixel) + 0.5f, view);
        }
        if (!all(isfinite(nrdMv))) {
            nrdMv = float2(0.0f, 0.0f);
        }
    }
    resolveUniform(params.outNrdMotionVectors)[pixel] = float4(nrdMv, 0.0f, 0.0f);
    resolveUniform(params.outNrdViewZ)[pixel] = clamp(receiverPos.w, 0.0f, kNRDFP16Max);
#endif
}
