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
static const uint kRestirUpsampleFlagPreExposedHdr    = 1u << 11u;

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

// 16 bytes, 16-byte aligned (shared by compacted Hit-Lighting and compacted Spatial HWRT Visibility).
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
    ResourceHandle<Texture2D<uint4>> prevReservoir;
    ResourceHandle<Texture2D<uint2>> prevDownsampledGeom;
    ResourceHandle<RWTexture2D<uint4>> outReservoir;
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
    uint valPad0;
    uint valPad1;
#if defined(METALLIC_LUMEN_RESTIR_HWRT_MATERIAL)
    LumenHardwareMaterialBindings hwMaterial;
#endif
};

// 272 bytes (288/352/368 bytes with hwMaterial and/or compact hit-lighting tail), 16-byte aligned.
struct LumenReSTIRInitialSampleParams
{
    LumenHardwareTraceBindings hwTrace;
    LumenHeightFogParams heightFog;
    LumenSkyParameters sky;
    ResourceHandle<Texture2D<float4>> position;
    ResourceHandle<Texture2D<float4>> normal;
    ResourceHandle<Texture2D<float2>> blueNoiseVec2;
    ResourceHandle<RWTexture2D<uint2>> outDownsampledGeom;
    ResourceHandle<RWTexture2D<uint4>> outReservoir;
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
    uint initPad2;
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
    ResourceHandle<RWTexture2D<uint4>> outReservoir;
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
    uint pad2;
};
#endif

// 96 bytes, 16-byte aligned.
struct LumenReSTIRTemporalResampleParams
{
    ResourceHandle<Texture2D<uint4>> initReservoir;
    ResourceHandle<Texture2D<uint2>> downsampledGeom;
    ResourceHandle<Texture2D<uint4>> prevReservoir;
    ResourceHandle<Texture2D<uint2>> prevDownsampledGeom;
    ResourceHandle<Texture2D<float4>> previousPosition;
    ResourceHandle<Texture2D<float>> blueNoiseScalar;
    ResourceHandle<StructuredBuffer<ViewConstants>> view;
    ResourceHandle<RWTexture2D<uint4>> outReservoir;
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
    uint padding0;
};

// 112 bytes, 16-byte aligned (pure compute base without HWRT bindings).
struct LumenReSTIRSpatialResampleBaseParams
{
    ResourceHandle<Texture2D<uint4>> inReservoir;
    ResourceHandle<Texture2D<uint2>> downsampledGeom;
    ResourceHandle<Texture2D<float>> blueNoiseScalar;
    ResourceHandle<StructuredBuffer<ViewConstants>> view;
    ResourceHandle<RWTexture2D<uint4>> outReservoir;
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
    uint spPad0;
    uint spPad1;
};

#if defined(METALLIC_LUMEN_RESTIR_SPATIAL_COMPACT_VIS) && METALLIC_LUMEN_RESTIR_SPATIAL_COMPACT_VIS
// 128 bytes, 16-byte aligned (pure compute Spatial pass emitting Wave-Ballot compacted hwrtFinal coords).
struct LumenReSTIRSpatialResampleCompactVisParams
{
    LumenReSTIRSpatialResampleBaseParams base;
    ResourceHandle<RWStructuredBuffer<uint>> visCount;
    ResourceHandle<RWStructuredBuffer<uint>> visItems;
    uint maxVisItems;
    uint visPad0;
};
#endif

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

// 112 bytes (192 bytes with hwMaterial), 16-byte aligned (lean indirect compacted hwrtFinal visibility trace).
struct LumenReSTIRSpatialVisibilityParams
{
    LumenHardwareTraceBindings hwTrace;
    ResourceHandle<StructuredBuffer<uint>> visCount;
    ResourceHandle<StructuredBuffer<uint>> visItems;
    ResourceHandle<Texture2D<uint2>> downsampledGeom;
    ResourceHandle<StructuredBuffer<ViewConstants>> view;
    ResourceHandle<RWTexture2D<uint4>> outReservoir;
    uint width;
    uint height;
    uint downsampleFactor;
    uint temporalIndex;
    uint maxItems;
    float rayBias;
    uint pad0;
#if defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK
    LumenHardwareMaterialBindings hwMaterial;
#endif
};
#endif

// 128 bytes (160 bytes with NRD export), 16-byte aligned.
struct LumenReSTIRUpsampleParams
{
    ResourceHandle<Texture2D<uint4>> reservoir;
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
    float hdrPreExposure;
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

    Texture2D<uint4> prevRes = resolveUniform(params.prevReservoir);
    RWTexture2D<uint4> outRes = resolveUniform(params.outReservoir);

    LumenReSTIRReservoir history = loadRestirReservoir(prevRes, coord);
    float histDepth = 0.0f;
    float3 histNormal = float3(0.0f);
    if (!unpackRestirDownsampledGeom(resolveUniform(params.prevDownsampledGeom).Load(int3(coord, 0)), histDepth, histNormal) ||
        history.M <= 0.0f || (history.sample.flags & kRestirFlagValid) == 0u) {
        storeRestirReservoir(outRes, coord, initEmptyRestirReservoir());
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
        storeRestirReservoir(outRes, coord, history);
    } else {
        // Geometry moved or occluded the historical sample: discard history reservoir.
        storeRestirReservoir(outRes, coord, initEmptyRestirReservoir());
    }
}

// ============================================================================
// Stage 1: Fused Downsample + Initial Sampling via Inline RayQuery
//          (Optional Barrier-Free Wave-Ballot Compacted Two-Pass Hit-Lighting)
// ============================================================================
#if !defined(METALLIC_LUMEN_RESTIR_WAVE_OP_SIZE)
#define METALLIC_LUMEN_RESTIR_WAVE_OP_SIZE 0
#endif

#if defined(METALLIC_LUMEN_RESTIR_COMPACT_HIT_LIGHTING) && METALLIC_LUMEN_RESTIR_COMPACT_HIT_LIGHTING && \
    (METALLIC_LUMEN_RESTIR_WAVE_OP_SIZE == 0)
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
    const bool useSceneDepth = (params.flags & kRestirTraceFlagUseSceneDepth) != 0u;

    ScreenTraceProjection currProj = {};
    if (useSceneDepth) {
        ViewConstants view = resolveUniform(params.view)[0];
        currProj = makeScreenTraceProjection(view.current, view.jitter.xy);
    }

    bool needsHitLighting = false;
    LumenReSTIRHitLightingItem hitBookmark = (LumenReSTIRHitLightingItem)0;

    if (inBounds) {
        const uint2 viewSize = uint2(params.width, params.height);
        const uint2 screenCoord = restirScreenCoordFromReservoir(
            reservoirCoord, params.temporalIndex, params.downsampleFactor, viewSize);

        float4 receiverPos;
        if (useSceneDepth) {
            float deviceZ = resolveUniform(params.sceneDepth).Load(int3(screenCoord, 0));
            receiverPos = deviceZ > 0.0f ? lumenReconstructWorldPosition(currProj, screenCoord, deviceZ) : 0.0f;
        } else {
            receiverPos = resolveUniform(params.position).Load(int3(screenCoord, 0));
        }
        RWTexture2D<uint2> outDownGeom = resolveUniform(params.outDownsampledGeom);
        RWTexture2D<uint4> outRes = resolveUniform(params.outReservoir);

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
            storeRestirReservoir(outRes, reservoirCoord, initEmptyRestirReservoir());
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
            storeRestirReservoir(outRes, reservoirCoord, reservoir);
        }
    }

#if defined(METALLIC_LUMEN_RESTIR_COMPACT_HIT_LIGHTING) && METALLIC_LUMEN_RESTIR_COMPACT_HIT_LIGHTING
#if METALLIC_LUMEN_RESTIR_WAVE_OP_SIZE > 0
    const uint hlInWave = WaveActiveCountBits(needsHitLighting);
    const uint hlOffset = WavePrefixCountBits(needsHitLighting);
    uint hlGlobalBase = 0u;
    if (WaveIsFirstLane() && hlInWave > 0u) {
        InterlockedAdd(resolveUniform(params.hitLightingCount)[0], hlInWave, hlGlobalBase);
    }
    hlGlobalBase = WaveReadLaneFirst(hlGlobalBase);
    if (needsHitLighting) {
        const uint globalSlot = hlGlobalBase + hlOffset;
        if (globalSlot < params.maxHitLightingItems) {
            resolveUniform(params.hitLightingItems)[globalSlot] = hitBookmark;
        }
    }
#else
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

    RWTexture2D<uint4> outRes = resolveUniform(params.outReservoir);
    const uint4 packed = outRes[coord];
    const float3 rayDir = unpackRestirOct16(packed.x);
    const float sampleHitDist = unpackRestirHitDist(packed.w);
    const float3 hitNormal = unpackRestirNormal9(packed.z);
    const float invSamplePdf = unpackRestirW(packed.w);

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

    outRes[coord] = uint4(packed.x, packRestirRGB9E5(lighting), packed.z, packRestirWAndHitDist(finalW, sampleHitDist));
}
#endif
#endif // METALLIC_LUMEN_RESTIR_HWRT

#if !defined(METALLIC_LUMEN_RESTIR_WAVE_OP_SIZE)
#define METALLIC_LUMEN_RESTIR_WAVE_OP_SIZE 0
#endif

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

    RWTexture2D<uint4> outRes = resolveUniform(params.outReservoir);

    float currDepth = 0.0f;
    float3 currNormal = float3(0.0f);
    if (!unpackRestirDownsampledGeom(resolveUniform(params.downsampledGeom).Load(int3(reservoirCoord, 0)), currDepth, currNormal)) {
        storeRestirReservoir(outRes, reservoirCoord, initEmptyRestirReservoir());
        return;
    }

    LumenReSTIRReservoir initR = loadRestirReservoir(resolveUniform(params.initReservoir), reservoirCoord);

    const bool historyValid = (params.flags & kRestirTemporalFlagHistoryValid) != 0u;
    const bool temporalEnabled = (params.flags & kRestirTemporalFlagEnabled) != 0u;
    if (!historyValid || !temporalEnabled) {
        storeRestirReservoir(outRes, reservoirCoord, initR);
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
        storeRestirReservoir(outRes, reservoirCoord, initR);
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
    Texture2D<uint4> prevResTex = resolveUniform(params.prevReservoir);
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
        LumenReSTIRReservoir candR = loadRestirReservoir(prevResTex, uint2(candCoord));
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
        storeRestirReservoir(outRes, reservoirCoord, initR);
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
    storeRestirReservoir(outRes, reservoirCoord, merged);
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

#if defined(METALLIC_LUMEN_RESTIR_SPATIAL_COMPACT_VIS) && METALLIC_LUMEN_RESTIR_SPATIAL_COMPACT_VIS && \
    (METALLIC_LUMEN_RESTIR_WAVE_OP_SIZE == 0)
groupshared uint sharedSpatialVisGroupCount;
groupshared uint sharedSpatialVisGlobalBase;
#endif

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReSTIRSpatialResampleMain(uint3 thread : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex)
{
#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
    LumenReSTIRSpatialResampleHwrtParams hwParams = getParameters<LumenReSTIRSpatialResampleHwrtParams>();
    LumenReSTIRSpatialResampleBaseParams params = hwParams.base;
#elif defined(METALLIC_LUMEN_RESTIR_SPATIAL_COMPACT_VIS) && METALLIC_LUMEN_RESTIR_SPATIAL_COMPACT_VIS
    LumenReSTIRSpatialResampleCompactVisParams visParams = getParameters<LumenReSTIRSpatialResampleCompactVisParams>();
    LumenReSTIRSpatialResampleBaseParams params = visParams.base;
#else
    LumenReSTIRSpatialResampleBaseParams params = getParameters<LumenReSTIRSpatialResampleBaseParams>();
#endif
    const uint2 reservoirCoord = thread.xy;
    const uint2 resSize = uint2(params.reservoirWidth, params.reservoirHeight);
    const uint2 viewSize = uint2(params.width, params.height);

    // Uniform screen-to-world basis outside per-pixel branches so the driver scalarizes into UREGs.
    ViewConstants view = resolveUniform(params.view)[0];
    ScreenTraceProjection currProj = makeScreenTraceProjection(view.current, view.jitter.xy);
    RestirScreenToWorldBasis currBasis = makeRestirScreenToWorldBasis(
        currProj, view.jitter.xy, view.current.viewport.yz, params.temporalIndex, params.downsampleFactor, viewSize);
    const bool canUseFoldedResCoord = !currBasis.orthographic &&
        all((resSize - 1u) * currBasis.downsampleFactor + currBasis.tileJitter <= currBasis.maxScreenCoord);

    bool needsCompactVis = false;
    uint packedVisCoord = 0u;

    if (all(reservoirCoord < resSize)) {
        RWTexture2D<uint4> outRes = resolveUniform(params.outReservoir);
        Texture2D<uint2> downGeomTex = resolveUniform(params.downsampledGeom);
        float centerDepth = 0.0f;
        float3 centerNormal = float3(0.0f);
        if (!unpackRestirDownsampledGeom(downGeomTex.Load(int3(reservoirCoord, 0)), centerDepth, centerNormal)) {
            storeRestirReservoir(outRes, reservoirCoord, initEmptyRestirReservoir());
        } else {
            const float3 centerPos = restirWorldPosFromBasis(currBasis, reservoirCoord, centerDepth);
            Texture2D<uint4> inResTex = resolveUniform(params.inReservoir);

            const uint numSamples = clamp(params.numSamples, 1u, 8u);
            const float decay = clamp(params.spatialRadiusDecay, 0.1f, 1.0f);
            const float passRadiusScale = (params.numPasses > 1u && params.passIndex > 0u)
                ? pow(decay, float(params.passIndex))
                : 1.0f;
            const float kernelRadiusPx = max(params.kernelRadiusFraction * float(resSize.x) * passRadiusScale, 2.5f);
            Texture2D<float> blueNoise = resolveUniform(params.blueNoiseScalar);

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

            // Precompute scalar plane-distance coefficients (2 FMAs/neighbor in Pass 1, zero 3D nPos, zero rsqrt).
            const float nStepX = dot(currBasis.stepX, centerNormal);
            const float nStepY = dot(currBasis.stepY, centerNormal);
            const float nBaseDir = dot(currBasis.baseDir, centerNormal);
            const float nOriginDelta = dot((currBasis.orthographic ? currBasis.orthoOrigin : currBasis.eye) - centerPos, centerNormal);
            const float dsF = float(currBasis.downsampleFactor);
            const float nStepXFolded = nStepX * dsF;
            const float nStepYFolded = nStepY * dsF;
            const float nBaseDirFolded = nBaseDir + float(currBasis.tileJitter.x) * nStepX + float(currBasis.tileJitter.y) * nStepY;
            const float normalDotThresh = max(params.normalDotThreshold, 0.0f);
            const float normalDotThreshSq = normalDotThresh * normalDotThresh;

            // Zero-spill Pass 1: downGeom.x > 0 guarantees M >= 1 across Stages 1-3, eliminating duplicate inResTex loads.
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
                const int2 nCoordInt = int2(reservoirCoord) + offset;
                if (any(nCoordInt < int2(0)) || any(nCoordInt >= int2(resSize))) {
                    continue;
                }
                const uint2 nCoord = uint2(nCoordInt);
                const uint2 rawDown = downGeomTex.Load(int3(nCoord, 0));
                const float nDepth = asfloat(rawDown.x);
                if (nDepth <= 0.0f || abs(nDepth - centerDepth) > maxDepthDiff) {
                    continue;
                }
                // rsqrt-free octahedral normal angle rejection: uDot^2 >= thresh^2 * dot(uNorm, uNorm).
                const int qx = int(rawDown.y << 16u) >> 16;
                const int qy = int(rawDown.y) >> 16;
                const float2 oct = float2(float(qx), float(qy)) * (1.0f / 32767.0f);
                float3 uNorm = float3(oct.x, oct.y, 1.0f - abs(oct.x) - abs(oct.y));
                const float octFold = max(-uNorm.z, 0.0f);
                uNorm.x += uNorm.x >= 0.0f ? -octFold : octFold;
                uNorm.y += uNorm.y >= 0.0f ? -octFold : octFold;
                const float uDot = dot(centerNormal, uNorm);
                if (uDot <= 0.0f || (uDot * uDot) < normalDotThreshSq * dot(uNorm, uNorm)) {
                    continue;
                }
                float planeDist;
                if (canUseFoldedResCoord) {
                    planeDist = abs(nOriginDelta + (nBaseDirFolded + float(nCoord.x) * nStepXFolded + float(nCoord.y) * nStepYFolded) * nDepth);
                } else {
                    const uint2 sc = min(nCoord * currBasis.downsampleFactor + currBasis.tileJitter, currBasis.maxScreenCoord);
                    planeDist = currBasis.orthographic
                        ? abs(nOriginDelta + float(sc.x) * nStepX + float(sc.y) * nStepY + nBaseDir * nDepth)
                        : abs(nOriginDelta + (nBaseDir + float(sc.x) * nStepX + float(sc.y) * nStepY) * nDepth);
                }
                if (planeDist > maxPlaneDist) {
                    continue;
                }
                validMask |= (1u << s);
                ++validCount;
            }

            if (validCount == 0u) {
                outRes[reservoirCoord] = inResTex.Load(int3(reservoirCoord, 0));
            } else {
                LumenReSTIRReservoir canonical = loadRestirReservoir(inResTex, reservoirCoord);
                const float canonicalPHat = restirTargetPdf(centerNormal, canonical.sample.rayDirection, canonical.sample.outgoingRadiance);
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
                    const uint2 nCoord = uint2(int2(reservoirCoord) + offset);
                    float nDepth = 0.0f;
                    float3 nNorm = float3(0.0f);
                    unpackRestirDownsampledGeom(downGeomTex.Load(int3(nCoord, 0)), nDepth, nNorm);
                    const float3 nPos = restirWorldPosFromBasis(currBasis, nCoord, nDepth);
                    LumenReSTIRReservoir nR = loadRestirReservoir(inResTex, nCoord);

                    const float uSwap = lumenProbeBlueNoiseScalar(blueNoise, reservoirCoord, passFrameSeed * 11u + validIdx + 1u);
                    ++validIdx;

                    if (useHwrtLazy || useScreenLazy) {
                        LumenReSTIRSample testShift;
                        const float testJ = restirShiftSample(centerPos, centerNormal, nPos, nR.sample, testShift);
                        if (testJ > 0.0f && nR.W > 0.0f && any(nR.sample.outgoingRadiance > 1e-6f)) {
                            const bool vis = restirSampleVisibleFromCenter(
#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
                                hwParams,
#endif
                                params, centerPos, centerDepth, centerNormal, testShift, baseNoise);
                            if (!vis) {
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

                const float uCanon = lumenProbeBlueNoiseScalar(blueNoise, reservoirCoord, passFrameSeed * 11u + 9u);
                LumenReSTIRReservoir outR = combiner.finalize(canonical, canonicalPHat, validCount, params.maxSpatialM, uCanon);

#if defined(METALLIC_LUMEN_RESTIR_SPATIAL_COMPACT_VIS) && METALLIC_LUMEN_RESTIR_SPATIAL_COMPACT_VIS
                if (combiner.selectedFromNeighbor && outR.W > 0.0f &&
                    any(outR.sample.outgoingRadiance > 1e-6f) &&
                    dot(centerNormal, outR.sample.rayDirection) > 1e-4f) {
                    const float visBias = max(params.rayBias, min(max(centerDepth, 0.0f) * 0.002f, 0.06f));
                    const float visTMax = restirSampleIsFiniteHit(outR.sample)
                        ? (outR.sample.hitDistance - max(visBias * 3.0f, outR.sample.hitDistance * 0.04f))
                        : max(outR.sample.hitDistance - visBias * 2.0f, 0.0f);
                    if (visTMax > visBias) {
                        needsCompactVis = true;
                        packedVisCoord = (reservoirCoord.x & 0xffffu) | ((reservoirCoord.y & 0xffffu) << 16u);
                    }
                }
#else
                if (useHwrtFinal && combiner.selectedFromNeighbor && outR.W > 0.0f &&
                    any(outR.sample.outgoingRadiance > 1e-6f) &&
                    dot(centerNormal, outR.sample.rayDirection) > 1e-4f) {
                    const bool vis = restirSampleVisibleFromCenter(
#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
                        hwParams,
#endif
                        params, centerPos, centerDepth, centerNormal, outR.sample, baseNoise);
                    if (!vis) {
                        outR.W = 0.0f;
                        outR.sample.outgoingRadiance = float3(0.0f);
                    }
                }
#endif
                storeRestirReservoir(outRes, reservoirCoord, outR);
            }
        }
    }

#if defined(METALLIC_LUMEN_RESTIR_SPATIAL_COMPACT_VIS) && METALLIC_LUMEN_RESTIR_SPATIAL_COMPACT_VIS
#if METALLIC_LUMEN_RESTIR_WAVE_OP_SIZE > 0
    const uint visInWave = WaveActiveCountBits(needsCompactVis);
    const uint visOffset = WavePrefixCountBits(needsCompactVis);
    uint visGlobalBase = 0u;
    if (WaveIsFirstLane() && visInWave > 0u) {
        InterlockedAdd(resolveUniform(visParams.visCount)[0], visInWave, visGlobalBase);
    }
    visGlobalBase = WaveReadLaneFirst(visGlobalBase);
    if (needsCompactVis) {
        const uint globalSlot = visGlobalBase + visOffset;
        if (globalSlot < visParams.maxVisItems) {
            resolveUniform(visParams.visItems)[globalSlot] = packedVisCoord;
        }
    }
#else
    if (groupIndex == 0u) {
        sharedSpatialVisGroupCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint localSlot = 0u;
    if (needsCompactVis) {
        InterlockedAdd(sharedSpatialVisGroupCount, 1u, localSlot);
    }
    GroupMemoryBarrierWithGroupSync();
    if (groupIndex == 0u && sharedSpatialVisGroupCount > 0u) {
        InterlockedAdd(resolveUniform(visParams.visCount)[0], sharedSpatialVisGroupCount, sharedSpatialVisGlobalBase);
    }
    GroupMemoryBarrierWithGroupSync();
    if (needsCompactVis) {
        const uint globalSlot = sharedSpatialVisGlobalBase + localSlot;
        if (globalSlot < visParams.maxVisItems) {
            resolveUniform(visParams.visItems)[globalSlot] = packedVisCoord;
        }
    }
#endif
#endif
}

#if defined(METALLIC_LUMEN_RESTIR_HWRT) && METALLIC_LUMEN_RESTIR_HWRT
// Lean indirect HWRT visibility pass for compacted hwrtFinal candidates (~50% active pixels, 100% SIMD lane util).
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenReSTIRSpatialVisibilityMain(uint3 thread : SV_DispatchThreadID)
{
    LumenReSTIRSpatialVisibilityParams params = getParameters<LumenReSTIRSpatialVisibilityParams>();
    const uint count = min(resolveUniform(params.visCount)[0], params.maxItems);
    const uint idx = thread.x;
    if (idx >= count) {
        return;
    }

    const uint packedCoord = resolveUniform(params.visItems)[idx];
    const uint2 coord = uint2(packedCoord & 0xffffu, packedCoord >> 16u);

    float centerDepth = 0.0f;
    float3 centerNormal = float3(0.0f);
    if (!unpackRestirDownsampledGeom(resolveUniform(params.downsampledGeom).Load(int3(coord, 0)), centerDepth, centerNormal)) {
        return;
    }

    ViewConstants view = resolveUniform(params.view)[0];
    ScreenTraceProjection currProj = makeScreenTraceProjection(view.current, view.jitter.xy);
    RestirScreenToWorldBasis currBasis = makeRestirScreenToWorldBasis(
        currProj, view.jitter.xy, view.current.viewport.yz,
        params.temporalIndex, params.downsampleFactor, uint2(params.width, params.height));
    const float3 centerPos = restirWorldPosFromBasis(currBasis, coord, centerDepth);

    RWTexture2D<uint4> outRes = resolveUniform(params.outReservoir);
    const uint4 packed = outRes[coord];
    const float3 rayDir = unpackRestirOct16(packed.x);
    const float hitDist = unpackRestirHitDist(packed.w);
    const uint flags = packed.z & 0xfu;
    const bool isFiniteHit = ((flags & kRestirFlagHit) != 0u) && ((flags & kRestirFlagWRC) == 0u);

    const float bias = max(params.rayBias, min(max(centerDepth, 0.0f) * 0.002f, 0.06f));
    const float tMax = isFiniteHit
        ? (hitDist - max(bias * 3.0f, hitDist * 0.04f))
        : max(hitDist - bias * 2.0f, 0.0f);
    if (tMax <= bias) {
        return;
    }

    LumenHardwareTraceScene hwScene = resolveLumenHardwareTraceScene(params.hwTrace);
#if defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK
    LumenHardwareMaterialScene matScene = resolveLumenHardwareMaterialScene(params.hwMaterial);
    const bool occluded = traceLumenHardwareVisibilityRay(
        hwScene, matScene, centerPos + centerNormal * bias, rayDir, bias, tMax);
#else
    const bool occluded = traceLumenHardwareVisibilityRay(
        hwScene, centerPos + centerNormal * bias, rayDir, bias, tMax);
#endif
    if (occluded) {
        // Clear radiance (y=0) and W (w[0..15]=0) while preserving rayDir, flags, M, hitNormal, and hitDist.
        outRes[coord] = uint4(packed.x, 0u, packed.z, packed.w & 0xffff0000u);
    }
}
#endif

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

// Fast upsample tap accumulator operating on a single preloaded 16-byte uint4 reservoir:
// skips unused oct9 hitNormal & M decode, shares baseLuma between diffuse variance & GGX Karis tonemap,
// early-outs below-horizon rays BEFORE RGB9E5 decode, and folds scalar weights into single float3 FMAs.
void accumulateUpsampleLoadedTap(
    uint4 packed,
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
    if (!restirPackedHasM(packed.z)) {
        return;
    }
    const uint flags = packed.z & 0xfu;
    const float W = unpackRestirW(packed.w);

    if (W > 0.0f && packed.y != 0u) {
        const float3 rayDir = unpackRestirOct16(packed.x);
        const float NoL = dot(worldNormal, rayDir);
        if (NoL > 0.0f) {
            const float radScale = asfloat(((packed.y >> 4u) & 0x0f800000u) + 0x33800000u) * W;
            const float3 radMantissa = float3(
                float(packed.y & 0x1ffu),
                float((packed.y >> 9u) & 0x1ffu),
                float((packed.y >> 18u) & 0x1ffu));
            // Scale by 1/pi once after the loop (linear for both diffuseSum and luminance moments).
            diffuseSum += radMantissa * (radScale * (NoL * weight));
            const float baseLuma = Metallic.WorkingColor::luminance(radMantissa) * radScale;

#if !defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_ROUGH_SPEC) || METALLIC_LUMEN_RESTIR_UPSAMPLE_ROUGH_SPEC
            if (evalRoughSpec) {
                const float specPdf = ggxSpecLobePdfFast(worldNormal, viewDir, rayDir, specA2, specA2Over4Pi);
                if (specPdf > 0.0f) {
                    specSum += radMantissa * ((radScale * specPdf * weight) / (1.0f + baseLuma * specPdf));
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
        tapHitDist = isFiniteHit ? unpackRestirHitDist(packed.w) : maxTraceDistance;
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
    Texture2D<uint4> resTex,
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
    const uint4 packed = resTex.Load(int3(rCoord, 0));
    accumulateUpsampleLoadedTap(packed, weight, worldNormal, viewDir, specA2, specA2Over4Pi,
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

#if defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_SHARED_TILE) && METALLIC_LUMEN_RESTIR_UPSAMPLE_SHARED_TILE
// Cooperative 14x14 pre-decoded reservoir tile for [16, 16, 1] downsampleFactor=2 Spiral upsample (kernelSize <= 2.55):
//   - Core reservoir region is 8x8; +/-1 jitter rounding + +/-2 spiral radius => 14x14 = 196 entries (< 256 threads).
//   - 196 loads & oct16/RGB9E5/W/luma decodes per 256 pixels (15.7x fewer than 256x12 direct loads), 9.19 KB groupshared.
static const uint kRestirUpsTileDim = 14u;
static const uint kRestirUpsTileCount = kRestirUpsTileDim * kRestirUpsTileDim;
groupshared float4 sharedUpsDownNormDepth[kRestirUpsTileCount]; // .xyz = unit normal, .w = linearDepth (<= 0 invalid)
groupshared float4 sharedUpsTapRadLuma[kRestirUpsTileCount];    // .rgb = rad * W, .w = baseLuma (0 if empty/dark)
groupshared float4 sharedUpsTapDirMeta[kRestirUpsTileCount];    // .xyz = unit rayDir, .w = -1 (!hasM) | 0 | 1 (moving)

void accumulateUpsampleSharedTap(
    uint tileIdx,
    float weight,
    float3 worldNormal,
    float3 viewDir,
    float NoV,
    float specA2Minus1,
    float specA2Over4Pi,
    bool evalRoughSpec,
    inout float3 diffuseSum,
    inout float3 specSum,
    inout float movingSum,
    inout float totalWeight,
    inout float lumaSum,
    inout float lumaSqSum)
{
    const float4 dirMeta = sharedUpsTapDirMeta[tileIdx];
    if (dirMeta.w < 0.0f) {
        return;
    }
    const float4 radLuma = sharedUpsTapRadLuma[tileIdx];
    if (radLuma.w > 0.0f) {
        const float NoL = dot(worldNormal, dirMeta.xyz);
        if (NoL > 0.0f) {
            diffuseSum += radLuma.rgb * (NoL * weight);
#if !defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_ROUGH_SPEC) || METALLIC_LUMEN_RESTIR_UPSAMPLE_ROUGH_SPEC
            if (evalRoughSpec) {
                // Exact 1-SFU algebraic GGX PDF + Karis tonemap (no rsqrt, no half-vector H):
                //   s = 1 + dot(V, L) = 2 * VoH^2, NoH^2 = (NoV + NoL)^2 / (2 * s), NoH / VoH = (NoV + NoL) / s.
                const float s = max(1.0f + dot(viewDir, dirMeta.xyz), 0.005f);
                const float noSum = max(NoV + NoL, 0.0f);
                const float noSumSq = min(noSum * noSum, 2.0f * s);
                const float dS = 0.5f * specA2Minus1 * noSumSq + s;
                const float numS = (specA2Over4Pi * noSum) * s;
                const float denS = max(dS * dS, max(numS * 0.0625f, 1e-6f * s));
                specSum += radLuma.rgb * ((numS * weight) / (denS + radLuma.w * numS));
            }
#endif
#if !defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_VARIANCE) || METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_VARIANCE
            const float luma = radLuma.w * NoL;
            lumaSum += weight * luma;
            lumaSqSum += weight * (luma * luma);
#endif
        }
    }
#if !defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_FAST_UPDATE) || METALLIC_LUMEN_RESTIR_UPSAMPLE_FAST_UPDATE
    movingSum += dirMeta.w * weight;
#endif
    totalWeight += weight;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void lumenReSTIRUpsampleIntegrateMain(uint3 groupId : SV_GroupID, uint3 thread : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex)
{
    LumenReSTIRUpsampleParams params = getParameters<LumenReSTIRUpsampleParams>();
    const uint2 pixel = thread.xy;
    const uint2 viewSize = uint2(params.width, params.height);
    const uint2 resSize = uint2(params.reservoirWidth, params.reservoirHeight);
    Texture2D<uint4> resTex = resolveUniform(params.reservoir);
    Texture2D<uint2> downGeomTex = resolveUniform(params.downsampledGeom);

    const int2 tileOrigin = int2(groupId.xy * uint2(8u, 8u)) - int2(3, 3);
    if (groupIndex < kRestirUpsTileCount) {
        const uint ty = groupIndex / kRestirUpsTileDim;
        const uint tx = groupIndex - ty * kRestirUpsTileDim;
        const int2 rc = tileOrigin + int2(int(tx), int(ty));
        float4 nd = float4(0.0f, 0.0f, 0.0f, -1.0f);
        float4 radLuma = float4(0.0f);
        float4 dirMeta = float4(0.0f, 0.0f, 0.0f, -1.0f);
        if (all(rc >= int2(0)) && all(rc < int2(resSize))) {
            float sDepth = 0.0f;
            float3 sNorm = float3(0.0f);
            if (unpackRestirDownsampledGeom(downGeomTex.Load(int3(rc, 0)), sDepth, sNorm)) {
                nd = float4(sNorm, sDepth);
                const uint4 packed = resTex.Load(int3(rc, 0));
                if (restirPackedHasM(packed.z)) {
                    const float moving = (packed.z & kRestirFlagMoving) != 0u ? 1.0f : 0.0f;
                    const float W = unpackRestirW(packed.w);
                    if (W > 0.0f && packed.y != 0u) {
                        const float3 rayDir = unpackRestirOct16(packed.x);
                        const float radScale = asfloat(((packed.y >> 4u) & 0x0f800000u) + 0x33800000u) * W;
                        const float3 radMantissa = float3(
                            float(packed.y & 0x1ffu),
                            float((packed.y >> 9u) & 0x1ffu),
                            float((packed.y >> 18u) & 0x1ffu));
                        const float3 radW = radMantissa * radScale;
                        const float baseLuma = Metallic.WorkingColor::luminance(radW);
                        radLuma = float4(radW, baseLuma);
                        dirMeta = float4(rayDir, moving);
                    } else {
                        dirMeta = float4(0.0f, 0.0f, 0.0f, moving);
                    }
                }
            }
        }
        sharedUpsDownNormDepth[groupIndex] = nd;
        sharedUpsTapRadLuma[groupIndex] = radLuma;
        sharedUpsTapDirMeta[groupIndex] = dirMeta;
    }
    GroupMemoryBarrierWithGroupSync();

    if (any(pixel >= viewSize)) {
        return;
    }
#else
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
#endif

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

#if !defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_SHARED_TILE) || !METALLIC_LUMEN_RESTIR_UPSAMPLE_SHARED_TILE
    Texture2D<uint4> resTex = resolveUniform(params.reservoir);
    Texture2D<uint2> downGeomTex = resolveUniform(params.downsampledGeom);
#endif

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
        accumulateUpsampleTapFast(resTex, rCoord, 1.0f,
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
        if (w0 > 1e-5f) {
            accumulateUpsampleTapFast(resTex, rc0, w0,
                worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
        }
        if (w1 > 1e-5f) {
            accumulateUpsampleTapFast(resTex, rc1, w1,
                worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
        }
        if (w2 > 1e-5f) {
            accumulateUpsampleTapFast(resTex, rc2, w2,
                worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
        }
        if (w3 > 1e-5f) {
            accumulateUpsampleTapFast(resTex, rc3, w3,
                worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
        }
    } else {
        // Default: Golden-angle spiral upsample aligned to the jittered reservoir grid (fixes UE6 B5).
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

#if defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_SHARED_TILE) && METALLIC_LUMEN_RESTIR_UPSAMPLE_SHARED_TILE
        const float nTileBase = planeEval.nBaseDirFolded
            + float(tileOrigin.x) * planeEval.nStepXFolded
            + float(tileOrigin.y) * planeEval.nStepYFolded;
        const int2 localCenter = centerRes - tileOrigin;
        const float NoV = dot(worldNormal, viewDir);
        const float specA2Minus1 = specA2 - 1.0f;
#if defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_NUM_TAPS)
        [unroll]
#endif
        for (uint s = 0u; s < numTaps; ++s) {
            int2 lc = localCenter;
            if (s > 0u) {
                rotDir = float2(
                    rotDir.x * kRestirGoldenCos - rotDir.y * kRestirGoldenSin,
                    rotDir.x * kRestirGoldenSin + rotDir.y * kRestirGoldenCos);
                lc = localCenter + int2(round(rotDir * (kRestirSqrtLut16[s] * radiusStepScale)));
            }
            if (all(uint2(lc) < kRestirUpsTileDim)) {
                const uint tileIdx = uint(lc.y) * kRestirUpsTileDim + uint(lc.x);
                const float4 nd = sharedUpsDownNormDepth[tileIdx];
                if (nd.w > 0.0f) {
                    float planeDist;
                    if (planeEval.canUseFoldedResCoord) {
                        planeDist = abs(planeEval.nOriginDelta + (nTileBase + float(lc.x) * planeEval.nStepXFolded + float(lc.y) * planeEval.nStepYFolded) * nd.w);
                    } else {
                        const uint2 rc = uint2(tileOrigin + lc);
                        const uint2 sc = min(rc * planeEval.downsampleFactor + planeEval.tileJitter, planeEval.maxScreenCoord);
                        planeDist = planeEval.orthographic
                            ? abs(planeEval.nOriginDelta + float(sc.x) * planeEval.nStepX + float(sc.y) * planeEval.nStepY + planeEval.nBaseDir * nd.w)
                            : abs(planeEval.nOriginDelta + (planeEval.nBaseDir + float(sc.x) * planeEval.nStepX + float(sc.y) * planeEval.nStepY) * nd.w);
                    }
                    const float depthExp = (planeDist * planeDist) * planeEval.negDepthScaleInvDepthSq;
                    if (depthExp >= -16.61f) {
                        const float uDot = dot(worldNormal, nd.xyz);
                        if (uDot > 0.0f) {
                            float normalW;
                            if (planeEval.normalWeightPower == 8.0f) {
                                const float c2 = min(uDot * uDot, 1.0f);
                                const float c4 = c2 * c2;
                                normalW = c4 * c4;
                            } else {
                                normalW = pow(saturate(uDot), planeEval.normalWeightPower);
                            }
                            if (normalW > 1e-5f) {
                                const float w = exp2(depthExp) * normalW;
                                if (w > 1e-5f) {
                                    accumulateUpsampleSharedTap(tileIdx, w, worldNormal, viewDir,
                                        NoV, specA2Minus1, specA2Over4Pi, evalRoughSpec,
                                        diffuseSum, specSum, movingSum, totalWeight, lumaSum, lumaSqSum);
                                }
                            }
                        }
                    }
                }
            }
        }
#else
        // 4-tap batched downGeomTex loads + 2-wide reservoir loads overlap texture latency at 0 B groupshared.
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

            if (w0 > 1e-5f) {
                accumulateUpsampleTapFast(resTex, rc0, w0,
                    worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                    diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
            }
            if (w1 > 1e-5f) {
                accumulateUpsampleTapFast(resTex, rc1, w1,
                    worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                    diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
            }
            if (w2 > 1e-5f) {
                accumulateUpsampleTapFast(resTex, rc2, w2,
                    worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                    diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
            }
            if (w3 > 1e-5f) {
                accumulateUpsampleTapFast(resTex, rc3, w3,
                    worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                    diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
            }
        }
#endif
    }

    // Fallback to best geometry-aligned 3x3 reservoir if strict bilateral weights rejected all taps.
    bool lightingValid = totalWeight > 1e-4f;
    if (!lightingValid) {
        int2 baseNearest = clamp(int2(pixel / params.downsampleFactor), int2(0), max(int2(resSize) - 1, int2(0)));
        float bestScore = -1.0f;
#if defined(METALLIC_LUMEN_RESTIR_UPSAMPLE_SHARED_TILE) && METALLIC_LUMEN_RESTIR_UPSAMPLE_SHARED_TILE
        uint bestTileIdx = 0u;
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                const int2 c = clamp(baseNearest + int2(dx, dy), int2(0), int2(resSize) - 1);
                const int2 lc = c - tileOrigin;
                if (all(uint2(lc) < kRestirUpsTileDim)) {
                    const uint tileIdx = uint(lc.y) * kRestirUpsTileDim + uint(lc.x);
                    const float4 nd = sharedUpsDownNormDepth[tileIdx];
                    if (nd.w <= 0.0f) {
                        continue;
                    }
                    const float nDot = dot(worldNormal, nd.xyz);
                    if (nDot <= 0.1f) { continue; }
                    const float relDepth = abs(nd.w - receiverPos.w) / max(receiverPos.w, 0.05f);
                    const float score = nDot / (1.0f + relDepth * 10.0f);
                    if (score > bestScore) {
                        bestScore = score;
                        bestTileIdx = tileIdx;
                    }
                }
            }
        }
        if (bestScore > 0.0f) {
            accumulateUpsampleSharedTap(bestTileIdx, 1.0f, worldNormal, viewDir,
                dot(worldNormal, viewDir), specA2 - 1.0f, specA2Over4Pi, evalRoughSpec,
                diffuseSum, specSum, movingSum, totalWeight, lumaSum, lumaSqSum);
            lightingValid = totalWeight > 1e-4f;
        }
#else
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
            accumulateUpsampleTapFast(resTex, bestCoord, 1.0f,
                worldNormal, viewDir, specA2, specA2Over4Pi, evalRoughSpec, nrdMaxTraceDistance,
                diffuseSum, specSum, hitDistSum, movingSum, totalWeight, lumaSum, lumaSqSum);
            lightingValid = totalWeight > 1e-4f;
        }
#endif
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
            if ((params.flags & kRestirUpsampleFlagPreExposedHdr) != 0u) {
                resolveUniform(params.outColor)[pixel] = float4(
                    min(direct.rgb + indirectDiffuse * params.hdrPreExposure, float3(65000.0f)), direct.a);
            } else {
                resolveUniform(params.outColor)[pixel] = float4(direct.rgb + indirectDiffuse, direct.a);
            }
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
        const uint4 dbgPacked = resTex.Load(int3(dbgCoord, 0));
        const float dbgM = unpackRestirM(dbgPacked.z);
        const float dbgW = unpackRestirW(dbgPacked.w);
        const float dbgDist = unpackRestirHitDist(dbgPacked.w);
        resolveUniform(params.outDebug)[pixel] = dbgM > 0.0f
            ? float4(dbgM, dbgW, dbgDist, float(dbgPacked.z & 0xfu))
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
