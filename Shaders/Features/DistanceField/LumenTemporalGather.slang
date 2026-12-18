module LumenTemporalGather;

import ShaderCore;
import ParameterRoot;
import ScenePathMath;
import LumenScreenTrace;
#if defined(METALLIC_LUMEN_DITHER_HISTORY) || defined(METALLIC_LUMEN_SHORT_RANGE_AO) || defined(METALLIC_LUMEN_HISTORY_FIX)
import LumenProbeMath;
#endif
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
import LumenShortRangeAOPacking;
import LumenShortRangeAOComposite;
#endif
#if defined(METALLIC_LUMEN_COMPOSE_REFLECTIONS)
import LumenReflectionSampling;
#endif

using Metallic;
using Metallic.ScenePath;
using Metallic.Lumen;

static const uint kLumenTemporalGeomUseSceneDepth = 1u << 0u;
static const uint kLumenTemporalGeomUseMotionVectors = 1u << 1u;

#if !defined(METALLIC_LUMEN_TEMPORAL_WAVE_OP_SIZE)
#define METALLIC_LUMEN_TEMPORAL_WAVE_OP_SIZE 0
#endif

typealias DiffuseTexture = _Texture<float4, __Shape2D, 0, 0, 0, 1, 0, 0, 2>;
typealias FullPrecisionTexture = _Texture<float4, __Shape2D, 0, 0, 0, 1, 0, 0, 1>;
#if defined(METALLIC_LUMEN_PRE_EXPOSED_HDR)
typealias OutputColorTexture = DiffuseTexture;
#else
typealias OutputColorTexture = FullPrecisionTexture;
#endif
typealias ScalarTexture = _Texture<float, __Shape2D, 0, 0, 0, 1, 0, 0, 6>;
typealias ScreenHistoryColorTexture = _Texture<float4, __Shape2D, 0, 0, 0, 1, 0, 0, 5>; // R11fG11fB10f
typealias PackedUint32Texture = _Texture<uint, __Shape2D, 0, 0, 0, 1, 0, 0, 37>; // R32Uint

struct LumenTemporalGatherParams
{
    ResourceHandle<Texture2D<float4>> indirectDiffuse;
    ResourceHandle<Texture2D<float4>> position;
    ResourceHandle<Texture2D<float4>> normal;
    ResourceHandle<Texture2D<float4>> directColor;
    ResourceHandle<Texture2D<float4>> previousDiffuse;
    ResourceHandle<Texture2D<uint>> previousGeometry;
    ResourceHandle<DiffuseTexture> indirectOutput;
    ResourceHandle<OutputColorTexture> color;
    ResourceHandle<ScalarTexture> historyWeight;
    ResourceHandle<DiffuseTexture> currentDiffuse;
    ResourceHandle<PackedUint32Texture> currentGeometry;
    uint historyValid;
    uint width;
    uint height;
    float2 previousJitter;
    ViewCameraConstants currentCamera;
    ViewCameraConstants previousCamera;
    ResourceHandle<Texture2D<float>> sceneDepth;
    ResourceHandle<ScalarTexture> screenHistoryDepth;
    ResourceHandle<ScreenHistoryColorTexture> screenHistoryColor;
    uint publishScreenTraceHistory;
    float maxFramesAccumulated;
    ResourceHandle<Texture2D<float>> blueNoiseScalar;
    uint frameIndex;
    ResourceHandle<Texture2D<float4>> previousPosition;
    ResourceHandle<Texture2D<uint>> shortRangeAORaw;
    ResourceHandle<Texture2D<uint>> previousShortRangeAO;
    ResourceHandle<PackedUint32Texture> shortRangeAO;
    ResourceHandle<PackedUint32Texture> currentShortRangeAO;
    ResourceHandle<Texture2D<float4>> diffuseAlbedo;
    float2 currentJitter;
#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
    ResourceHandle<ScalarTexture> fastUpdateAmount;
#else
    uint shortRangeAOPadding;
#endif
    ResourceHandle<ScalarTexture> temporalHistoryState;
    ResourceHandle<FullPrecisionTexture> temporalHistoryGeometry;
    uint publishTemporalHistory;
    float globalLightingFastUpdate;
    float neighborhoodClampGamma;
    ResourceHandle<Texture2D<float>> resolveVariance;
    ResourceHandle<Texture2D<float>> previousResolveVariance;
    ResourceHandle<RWTexture2D<float>> currentResolveVariance;
    ResourceHandle<DiffuseTexture> historyFinalDiffuse;
    ResourceHandle<PackedUint32Texture> historyFinalShortRangeAO;
    ResourceHandle<DiffuseTexture> historyFinalRoughSpecular;
    ResourceHandle<RWStructuredBuffer<uint>> historyFixWorkCount;
    ResourceHandle<RWStructuredBuffer<uint>> historyFixActiveTiles;
    float historyFixNumFrames;
    float bilateralVarianceThreshold;
    uint hasDiffuseAlbedo;
    ResourceHandle<Texture2D<float4>> bilateralReflections;
    ResourceHandle<Texture2D<float4>> specular;
    float reflectionMaxRoughness;
    ResourceHandle<Texture2D<float2>> motionVectors;
    uint geometryFlags;
    ResourceHandle<SamplerState> historyLinearSampler;
    ResourceHandle<SamplerState> historyPointSampler;
    float hdrPreExposure;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    ResourceHandle<Texture2D<float4>> roughSpecular;
    ResourceHandle<Texture2D<float4>> previousRoughSpecular;
    ResourceHandle<DiffuseTexture> roughSpecularOutput;
    ResourceHandle<DiffuseTexture> currentRoughSpecular;
#endif
};

#if defined(METALLIC_LUMEN_HISTORY_FIX)
struct LumenHistoryFixParams
{
    ResourceHandle<Texture2D<float4>> tempDiffuse;
    ResourceHandle<Texture2D<float4>> position;
    ResourceHandle<Texture2D<float4>> normal;
    ResourceHandle<Texture2D<float4>> directColor;
    ResourceHandle<Texture2D<float4>> indirectDiffuse;
    ResourceHandle<Texture2D<float4>> diffuseAlbedo;
    ResourceHandle<Texture2D<float>> sceneDepth;
    ResourceHandle<DiffuseTexture> indirectOutput;
    ResourceHandle<OutputColorTexture> color;
    ResourceHandle<DiffuseTexture> currentDiffuse;
    ResourceHandle<ScalarTexture> screenHistoryDepth;
    ResourceHandle<ScreenHistoryColorTexture> screenHistoryColor;
    uint width;
    uint height;
    uint frameIndex;
    uint publishScreenTraceHistory;
    uint hasDiffuseAlbedo;
    uint historyFixNumSamplePairs;
    float maxFramesAccumulated;
    float historyFixNumFrames;
    float historyFixKernelRadius;
    float historyFixDepthWeightScale;
    ResourceHandle<Texture2D<uint>> tempShortRangeAO;
    ResourceHandle<PackedUint32Texture> shortRangeAO;
    ResourceHandle<PackedUint32Texture> currentShortRangeAO;
    ResourceHandle<Texture2D<float>> resolveVariance;
    float bilateralVarianceThreshold;
    float bilateralStrongVarianceThreshold;
    ResourceHandle<RWStructuredBuffer<uint>> historyFixWorkCount;
    ResourceHandle<RWStructuredBuffer<uint>> historyFixActiveTiles;
    ResourceHandle<RWStructuredBuffer<uint>> historyFixDispatchArgs;
    uint maxDispatchX;
    ResourceHandle<Texture2D<float4>> bilateralReflections;
    ResourceHandle<Texture2D<float4>> specular;
    float reflectionMaxRoughness;
    uint useSceneDepth;
    ViewCameraConstants currentCamera;
    float2 currentJitter;
    uint directDispatch;
    float hdrPreExposure;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    ResourceHandle<Texture2D<float4>> tempRoughSpecular;
    ResourceHandle<DiffuseTexture> roughSpecularOutput;
    ResourceHandle<DiffuseTexture> currentRoughSpecular;
    uint padding1;
#endif
};

#if METALLIC_LUMEN_TEMPORAL_WAVE_OP_SIZE != 64
groupshared uint sharedTileNeedsFix;
#endif

uint packHistoryFixTile(uint2 tile)
{
    return (tile.x & 0xffffu) | ((tile.y & 0xffffu) << 16u);
}

uint2 unpackHistoryFixTile(uint packed)
{
    return uint2(packed & 0xffffu, packed >> 16u);
}
#endif

static const float kLumenHistoryDistanceThreshold = 0.01f;
static const float kLumenHistoryNormalCosThreshold = 0.7071067811865476f;

float4 composeSceneColorAndScreenHistory(
    float4 directColorSample,
    float3 physicalIndirect,
    float hdrPreExposure,
    out float3 physicalScreenHistoryRgb)
{
#if defined(METALLIC_LUMEN_PRE_EXPOSED_HDR)
    const float invPreExposure = rcp(hdrPreExposure);
    // directColorSample is pre-exposed; keep screenHistoryColor in unexposed physical radiance
    // so LumenReflectionPass screen traces never double-multiply pre-exposure.
    physicalScreenHistoryRgb = directColorSample.rgb * invPreExposure + physicalIndirect;
    return float4(min(directColorSample.rgb + physicalIndirect * hdrPreExposure, float3(65000.0f)), directColorSample.a);
#else
    physicalScreenHistoryRgb = directColorSample.rgb + physicalIndirect;
    return float4(physicalScreenHistoryRgb, directColorSample.a);
#endif
}

#if defined(METALLIC_LUMEN_COMPOSE_REFLECTIONS)
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
float4 composeLumenReflectionsPreloaded(float4 baseSceneColor, float surfaceDepth, int3 texel, float maxRoughness,
    float4 specular, ResourceHandle<Texture2D<float4>> bilateralReflectionsHandle, float3 roughSpecularLighting,
    float hdrPreExposure)
{
    float3 lighting = 0.0f;
    if (surfaceDepth > 0.0f && any(specular.xyz > 0.0f)) {
        const float fadeAlpha = reflectionRoughnessFade(maxRoughness, specular.w);
        if (fadeAlpha < 1.0f) {
            lighting = roughSpecularLighting * (1.0f - fadeAlpha);
        }
        if (fadeAlpha > 0.0f) {
            const float4 reflection = resolveUniform(bilateralReflectionsHandle).Load(texel);
            if (reflection.a > 0.0f) { lighting += reflection.rgb * fadeAlpha; }
        }
        lighting *= specular.xyz;
    }
#if defined(METALLIC_LUMEN_PRE_EXPOSED_HDR)
    return float4(min(baseSceneColor.rgb - min(-(lighting * hdrPreExposure), 0.0f), float3(65000.0f)), baseSceneColor.a);
#else
    return float4(baseSceneColor.rgb - min(-lighting, 0.0f), baseSceneColor.a);
#endif
}
#endif

float4 composeLumenReflections(float4 baseSceneColor, float surfaceDepth, uint2 pixel, float maxRoughness,
    ResourceHandle<Texture2D<float4>> specularHandle, ResourceHandle<Texture2D<float4>> bilateralReflectionsHandle,
    float hdrPreExposure
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    , float3 roughSpecularLighting
#endif
    )
{
    const int3 texel = int3(pixel, 0);
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    const float4 specular = surfaceDepth > 0.0f ? resolveUniform(specularHandle).Load(texel) : 0.0f;
    return composeLumenReflectionsPreloaded(baseSceneColor, surfaceDepth, texel, maxRoughness, specular,
        bilateralReflectionsHandle, roughSpecularLighting, hdrPreExposure);
#else
    float3 lighting = 0.0f;
    const float4 reflection = resolveUniform(bilateralReflectionsHandle).Load(texel);
    if (reflection.a > 0.0f) {
        const float3 specular = resolveUniform(specularHandle).Load(texel).xyz;
        lighting = reflection.rgb * reflection.a * specular;
    }
#if defined(METALLIC_LUMEN_PRE_EXPOSED_HDR)
    return float4(min(baseSceneColor.rgb - min(-(lighting * hdrPreExposure), 0.0f), float3(65000.0f)), baseSceneColor.a);
#else
    return float4(baseSceneColor.rgb - min(-lighting, 0.0f), baseSceneColor.a);
#endif
#endif
}
#endif

#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
static const uint kShortRangeAOSharedTileSize = 6u;
groupshared half4 sharedShortRangeAO[kShortRangeAOSharedTileSize][kShortRangeAOSharedTileSize];

// UE 5.7.4 LumenScreenProbeGatherTemporal.usf. Denoise cone direction and
// openness separately. The packed history and raw AO share the RGB111110 layout.
uint packSharedShortRangeAO(half4 bentNormalAndAO)
{
    half3 bentNormal = normalize(bentNormalAndAO.xyz) * bentNormalAndAO.w;
    bentNormal = saturate(bentNormal * 0.5 + 0.5);
    uint packed = 0u;
    packed |= uint(bentNormal.x * 2047.0 + 0.5) << 21u;
    packed |= uint(bentNormal.y * 2047.0 + 0.5) << 10u;
    packed |= uint(bentNormal.z * 1023.0 + 0.5);
    return packed;
}

half4 unpackSharedShortRangeAO(uint packed)
{
    half3 bentNormal;
    bentNormal.x = half(packed >> 21u) / 2047.0;
    bentNormal.y = half((packed >> 10u) & 2047u) / 2047.0;
    bentNormal.z = half(packed & 1023u) / 1023.0;
    bentNormal = bentNormal * 2.0 - 1.0;
    half len = sqrt(dot(bentNormal, bentNormal));
    return half4(bentNormal / max(len, half(0.0001)), len);
}

void loadSharedShortRangeAO(Texture2D<uint> shortRangeAO, uint2 group, uint2 lane, uint2 shortRangeAOSize)
{
    if (all(lane < kShortRangeAOSharedTileSize)) {
        int2 loadCoord = int2(group * 4u + lane) - 1;
        loadCoord = clamp(loadCoord, int2(0), int2(shortRangeAOSize) - 1);
        sharedShortRangeAO[lane.x][lane.y] = unpackSharedShortRangeAO(shortRangeAO.Load(int3(loadCoord, 0)));
    }
    GroupMemoryBarrierWithGroupSync();
}

float shortRangeAONormalWeight(float3 sceneWorldNormal, float3 sampleWorldNormal)
{
    // UE StochasticLightingTileClassification.usf GetNormalWeight and FastMathThirdParty.ush acosFast.
    float x = saturate(dot(sampleWorldNormal, sceneWorldNormal));
    float angleBetweenNormals = (-0.156583f * x + (0.5f * kLumenProbePi)) * sqrt(1.0f - x);
    float normalWeight = 1.0f - saturate(angleBetweenNormals);
    return normalWeight * normalWeight;
}

// UE 5.7.4 StochasticLightingTileClassification.usf ComputeUpsampleWeights,
// opaque 2x2 downsample branch. Read guides through the same 4-rooks sample
// locations rather than allocating a second copy of the full-resolution guides.
float4 computeShortRangeAOUpsampleWeights(LumenTemporalGatherParams params, ScreenTraceProjection currProj,
    uint2 pixel, uint2 shortRangeAOSize, float4 surface, float3 worldNormal,
    Texture2D<float4> position, Texture2D<float4> normal)
{
    const int2 sampleOffsets[4] = {int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1)};
    const uint2 viewSize = uint2(params.width, params.height);
    const float2 invViewSize = 1.0f / float2(viewSize);
    const float2 screenUV = (float2(pixel) + 0.5f) * invViewSize;
    const int2 downsampledCoord00 = int2(floor(screenUV * float2(viewSize) / 2.0f - 0.5f));
    const int2 screenCoordOffset = int2(pixel) - downsampledCoord00 * 2;

    ViewCameraConstants camera = params.currentCamera;
    float3 forward = cameraForwardFrom(camera.eye, camera.center);
    float3 right = cameraRightFrom(forward, camera.upProjection.xyz);
    float3 up = cameraUpFrom(forward, right);
    bool orthographic = camera.upProjection.w > 0.5f;
    float halfHeight = orthographic ? camera.clipOrtho.z * 0.5f : tan(camera.viewport.w * 0.5f);
    float2 halfExtent = float2(camera.viewport.x * halfHeight, halfHeight);
    float2 screenPosition = (screenUV - 0.5f) * float2(2.0f, -2.0f);
    float2 projectionJitter = params.currentJitter * invViewSize * float2(2.0f, -2.0f);
    float4 scenePlane = float4(worldNormal, dot(surface.xyz, worldNormal));

    float4 upsampleWeights;
    float cornerDepth00 = -1.0f;
    [unroll]
    for (uint corner = 0u; corner < 4u; ++corner) {
        int2 downsampledCoord = downsampledCoord00 + sampleOffsets[corner];
        int2 sampleScreenOffset = int2(lumenShortRangeAOJitter(uint2(downsampledCoord), params.frameIndex)) +
            sampleOffsets[corner] * 2 - screenCoordOffset;
        uint2 sampleScreenCoord = uint2(int2(pixel) + sampleScreenOffset);
        float cornerDepth = -1.0f;
        float3 cornerNormal = 0.0f;
        if (all(sampleScreenCoord < viewSize)) {
            if ((params.geometryFlags & kLumenTemporalGeomUseSceneDepth) != 0u) {
                float dz = resolveUniform(params.sceneDepth).Load(int3(sampleScreenCoord, 0));
                cornerDepth = dz > 0.0f
                    ? screenTraceConvertFromDeviceZ(currProj, dz)
                    : 0.0f;
            } else {
                cornerDepth = position.Load(int3(sampleScreenCoord, 0)).w;
            }
            cornerNormal = normal.Load(int3(sampleScreenCoord, 0)).xyz;
        }
        if (corner == 0u) { cornerDepth00 = cornerDepth; }

        float weight = (2.0f - abs(sampleScreenOffset.x)) * (2.0f - abs(sampleScreenOffset.y));
        float2 cornerScreenPosition = screenPosition + float2(sampleScreenOffset) * invViewSize * float2(2.0f, -2.0f);
        float2 offset = (cornerScreenPosition + projectionJitter) * halfExtent * (orthographic ? 1.0f : cornerDepth);
        // The reference's 01 corner uses the 00 depth for the view-space Z component.
        float viewDepth = corner == 2u ? cornerDepth00 : cornerDepth;
        float3 cornerPosition = camera.eye.xyz + forward * viewDepth + right * offset.x + up * offset.y;
        float planeDistance = abs(dot(float4(cornerPosition, -1.0f), scenePlane));
        float relativeDepthDifference = planeDistance / surface.w;
        float depthWeight = cornerDepth > 0.0f ? exp2(-5000.0f * (relativeDepthDifference * relativeDepthDifference)) : 0.0f;
        weight *= depthWeight;
        weight *= shortRangeAONormalWeight(worldNormal, lumenShortRangeAODecodeNormal(cornerNormal));
        upsampleWeights[corner] = all(uint2(downsampledCoord) < shortRangeAOSize) ? weight : 0.0f;
    }
    return upsampleWeights;
}

// UE 5.7.4 StochasticLightingUpsample.ush, 2x2 stochastic bilinear offsets.
int2 getShortRangeAOStochasticBilinearOffset(float randomScalar, float4 upsampleWeights)
{
    float4 preSum;
    preSum.x = upsampleWeights.x;
    preSum.y = preSum.x + upsampleWeights.y;
    preSum.z = preSum.y + upsampleWeights.z;
    preSum.w = preSum.z + upsampleWeights.w;
    preSum /= max(preSum.w, 0.00001f);
    if (randomScalar <= preSum.x) { return int2(0, 0); }
    if (randomScalar <= preSum.y) { return int2(1, 0); }
    if (randomScalar <= preSum.z) { return int2(0, 1); }
    return int2(1, 1);
}

struct ShortRangeAONeighborhood {
    half4 center, extent;
};

ShortRangeAONeighborhood getShortRangeAONeighborhood(uint2 sharedCoord, half4 centerShortRangeAO)
{
    half4 aoSum = centerShortRangeAO;
    half4 aoSqSum = centerShortRangeAO * centerShortRangeAO;
    half weightSum = 1.0;
    const int kernelSize = 1;
    for (int neighborOffsetY = -kernelSize; neighborOffsetY <= kernelSize; ++neighborOffsetY) {
        for (int neighborOffsetX = -kernelSize; neighborOffsetX <= kernelSize; ++neighborOffsetX) {
            bool center = neighborOffsetX == 0 && neighborOffsetY == 0;
            uint2 neighborSharedCoord = uint2(int2(sharedCoord) + int2(neighborOffsetX, neighborOffsetY));
            if (!center && all(neighborSharedCoord < kShortRangeAOSharedTileSize)) {
                half4 neighborAO = sharedShortRangeAO[neighborSharedCoord.x][neighborSharedCoord.y];
                aoSum += neighborAO;
                aoSqSum += neighborAO * neighborAO;
                weightSum += 1.0;
            }
        }
    }
    half4 m1 = aoSum / weightSum;
    half4 m2 = aoSqSum / weightSum;
    half4 variance = max(m2 - m1 * m1, half(0.0));
    half4 stdDev = sqrt(variance);
    return {m1, stdDev}; // Epic default neighborhood clamp scale is 1.
}

half4 weightedAverageShortRangeAO(half4 v00, half4 v10, half4 v01, half4 v11, half4 weights)
{
    half4 result = v00 * weights.x + v10 * weights.y + v01 * weights.z + v11 * weights.w;
    return result / max(dot(weights, half(1.0)), half(0.0001));
}
#endif

// UE 5.7.4 LumenScreenProbeGatherTemporal.usf, GetBilinearCustomWeights.
float4 getBilinearCustomWeights(float2 fraction, float4 customWeights)
{
    float4 weights;
    weights.x = (1.0f - fraction.x) * (1.0f - fraction.y);
    weights.y = fraction.x * (1.0f - fraction.y);
    weights.z = (1.0f - fraction.x) * fraction.y;
    weights.w = fraction.x * fraction.y;
    return weights * customWeights;
}

float3 weightedAverage(float3 v00, float3 v10, float3 v01, float3 v11, float4 weights)
{
    float3 result = v00 * weights.x + v10 * weights.y + v01 * weights.z + v11 * weights.w;
    return result / max(dot(weights, 1.0f), 0.00001f);
}

float weightedAverage(float4 values, float4 weights)
{
    return dot(values, weights) / max(dot(weights, 1.0f), 0.00001f);
}

// StochasticLighting.cpp GetHistoryScreenCoordCodec and
// StochasticLightingCommon.ush Encode/DecodeHistoryScreenCoord.
struct HistoryFootprintCodec
{
    uint2 shift;
    uint2 subPixelMask;
    float2 subPixelGridSize;
    float2 invSubPixelGridSize;
    float2 uvMin;
    float2 uvMax;
};

HistoryFootprintCodec makeHistoryFootprintCodec(uint2 viewSize, float2 invViewSize)
{
    HistoryFootprintCodec codec;
    codec.shift = uint2(firstbithigh(65535u / viewSize));
    const uint2 grid = 1u << codec.shift;
    codec.subPixelMask = grid - 1u;
    codec.subPixelGridSize = float2(grid);
    codec.invSubPixelGridSize = 1.0f / codec.subPixelGridSize;
    const float2 guardBandSize = 0.5f + max(codec.invSubPixelGridSize, 1.0f / 512.0f);
    codec.uvMin = min(guardBandSize * invViewSize, 0.5f);
    codec.uvMax = 1.0f - codec.uvMin;
    return codec;
}

float4 decodeHistoryFootprint(HistoryFootprintCodec codec, float2 historyScreenUV, float2 viewSizeF)
{
    historyScreenUV = clamp(historyScreenUV, codec.uvMin, codec.uvMax);
    const float2 historyScreenCoord = historyScreenUV * viewSizeF - 0.5f;
    const uint2 decodedCoord = uint2(clamp(historyScreenCoord * codec.subPixelGridSize + 0.5f, 0.0f, 65535.0f));
    const uint2 decodedScreenCoord = decodedCoord >> codec.shift;
    const uint2 subPixelCoord = decodedCoord & codec.subPixelMask;
    const float2 bilinearWeights = float2(subPixelCoord) * codec.invSubPixelGridSize;
    return float4(decodedScreenCoord, bilinearWeights);
}

// UE 5.7.4 Pack/UnpackFastUpdateModeAmountAndNumFramesAccumulated.
float packHistoryState(float fastUpdateAmount, float numFramesAccumulated, float maxFramesAccumulated)
{
#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
    // Only a zero amount is encoded as not moving.
    float encodedFastUpdateAmount = ceil(fastUpdateAmount * 15.0f);
#endif
    float localMaxFramesAccumulated = min(maxFramesAccumulated, 15.0f);
    float encodedNumFramesAccumulated = round(saturate(numFramesAccumulated / localMaxFramesAccumulated) * 15.0f);
#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
    return (encodedFastUpdateAmount * 16.0f + encodedNumFramesAccumulated) / 255.0f;
#else
    return encodedNumFramesAccumulated / 255.0f;
#endif
}

float4 unpackHistoryState(float4 packed, float maxFramesAccumulated, out float4 fastUpdateAmount)
{
    packed = round(packed * 255.0f);
#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
    float4 encodedFastUpdateAmount = floor(packed * (1.0f / 16.0f));
    float4 encodedNumFramesAccumulated = packed - encodedFastUpdateAmount * 16.0f;
    fastUpdateAmount = encodedFastUpdateAmount / 15.0f;
#else
    float4 encodedNumFramesAccumulated = packed;
    fastUpdateAmount = 0.0f;
#endif
    return select(encodedNumFramesAccumulated == 15.0f, maxFramesAccumulated,
        encodedNumFramesAccumulated / 15.0f * min(maxFramesAccumulated, 15.0f));
}

float unpackHistoryFramesScalar(float packed, float maxFramesAccumulated)
{
    const float p = round(packed * 255.0f);
#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
    const float encodedFastUpdateAmount = floor(p * (1.0f / 16.0f));
    const float encodedNumFramesAccumulated = p - encodedFastUpdateAmount * 16.0f;
#else
    const float encodedNumFramesAccumulated = p;
#endif
    return encodedNumFramesAccumulated == 15.0f
        ? maxFramesAccumulated
        : encodedNumFramesAccumulated / 15.0f * min(maxFramesAccumulated, 15.0f);
}

float3 quantizeHistoryLighting(float3 lighting, float randomScalar)
{
#if defined(METALLIC_LUMEN_DITHER_HISTORY)
    // UE QuantizeForFloatRenderTarget / QuantizeFloatColor, RGBA16F has ten mantissa bits.
    float3 error = lighting * (1.0f / 1024.0f);
    error = asfloat(asuint(error) & ~0x007fffffu);
    return lighting + error * randomScalar;
#else
    return lighting;
#endif
}

#if defined(METALLIC_LUMEN_NEIGHBORHOOD_CLAMP) || defined(METALLIC_LUMEN_VARIANCE_BILATERAL)
float temporalLuminance(float3 color)
{
    return Metallic.WorkingColor::luminance(max(color, 0.0f));
}

float3 temporalKarisTonemap(float3 color)
{
    float3 c = max(color, 0.0f);
    return c / (1.0f + temporalLuminance(c));
}

float3 temporalKarisInverseTonemap(float3 color)
{
    float3 c = max(color, 0.0f);
    return c / max(1.0f - temporalLuminance(c), 1e-4f);
}
#endif

// Pack linear depth (FP16, 0.098% precision vs 1% disocclusion threshold) and Oct8x2 unit normal
// (<0.5 deg error vs 45 deg rejection threshold) into a single R32Uint (halves history geom BW & VRAM).
uint packTemporalOct8(float3 n)
{
    float3 an = abs(n);
    float denom = max(an.x + an.y + an.z, 1e-6f);
    float2 p = n.xy / denom;
    if (n.z < 0.0f) {
        float2 s = float2(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f);
        p = (1.0f - abs(p.yx)) * s;
    }
    uint2 q = uint2(round(saturate(p * 0.5f + 0.5f) * 255.0f));
    return (q.x & 0xffu) | ((q.y & 0xffu) << 8u);
}

uint packTemporalGeometry32(float linearDepth, float3 unitNormal)
{
    const uint depth16 = f32tof16(min(linearDepth, 65504.0f));
    const uint oct16 = packTemporalOct8(unitNormal);
    return (depth16 & 0xffffu) | (oct16 << 16u);
}

float3 unpackTemporalOct8Unnormalized(uint packedOct16)
{
    float2 p = float2(float(packedOct16 & 0xffu), float((packedOct16 >> 8u) & 0xffu)) * (2.0f / 255.0f) - 1.0f;
    float3 n = float3(p.x, p.y, 1.0f - abs(p.x) - abs(p.y));
    float t = max(-n.z, 0.0f);
    n.x += n.x >= 0.0f ? -t : t;
    n.y += n.y >= 0.0f ? -t : t;
    return n;
}

bool temporalNormalAccepted8(uint packedGeom, float3 unitNormal, float cosThresholdSq)
{
    const float3 u = unpackTemporalOct8Unnormalized(packedGeom >> 16u);
    const float d = dot(u, unitNormal);
    return d > 0.0f && (d * d) >= cosThresholdSq * dot(u, u);
}

#if defined(METALLIC_LUMEN_NEIGHBORHOOD_CLAMP)
static const uint kClampTileSize = 8u;
static const int kClampBorder = 1;
static const uint kClampSharedSize = kClampTileSize + 2u * uint(kClampBorder);
// Indexed [sy][sx] so warp-contiguous lane.x hits consecutive 8-byte LDS banks.
groupshared half4 sharedClampDiffuse[kClampSharedSize][kClampSharedSize];
groupshared half4 sharedClampNormal[kClampSharedSize][kClampSharedSize];
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
groupshared half4 sharedClampRoughSpec[kClampSharedSize][kClampSharedSize];
#endif

void clampHistoryTo3x3NeighborhoodShared(uint2 lane, float3 surfaceNormal, float gamma,
    inout float3 historyDiffuse
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    , inout float3 historyRoughSpec
#endif
    )
{
    const int2 sharedCenter = int2(lane) + kClampBorder;
    const float3 centerDiffT = float3(sharedClampDiffuse[sharedCenter.y][sharedCenter.x].rgb);
    float3 m1Diff = centerDiffT;
    float3 m2Diff = centerDiffT * centerDiffT;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    const float3 centerSpecT = float3(sharedClampRoughSpec[sharedCenter.y][sharedCenter.x].rgb);
    float3 m1Spec = centerSpecT;
    float3 m2Spec = centerSpecT * centerSpecT;
#endif
    float count = 1.0f;
    const half3 surfaceNormalH = half3(surfaceNormal);
    [unroll]
    for (int oy = -1; oy <= 1; ++oy) {
        [unroll]
        for (int ox = -1; ox <= 1; ++ox) {
            if (ox == 0 && oy == 0) { continue; }
            const int2 sc = sharedCenter + int2(ox, oy);
            const half4 normAndValid = sharedClampNormal[sc.y][sc.x];
            if (normAndValid.w <= half(0.5)) { continue; }
            if (dot(normAndValid.xyz, surfaceNormalH) < half(0.5)) { continue; }
            const float3 diffT = float3(sharedClampDiffuse[sc.y][sc.x].rgb);
            m1Diff += diffT;
            m2Diff += diffT * diffT;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
            const float3 specT = float3(sharedClampRoughSpec[sc.y][sc.x].rgb);
            m1Spec += specT;
            m2Spec += specT * specT;
#endif
            count += 1.0f;
        }
    }
    if (count < 2.0f) {
        return;
    }
    const float invCount = 1.0f / count;
    const float g = max(gamma, 0.5f);
    {
        const float3 mean = m1Diff * invCount;
        const float3 stdDev = sqrt(max(m2Diff * invCount - mean * mean, 0.0f));
        const float3 boxMin = max(mean - g * stdDev, 0.0f);
        const float3 boxMax = min(mean + g * stdDev, 0.9999f);
        const float3 histT = temporalKarisTonemap(historyDiffuse);
        if (any(histT < boxMin) || any(histT > boxMax)) {
            historyDiffuse = temporalKarisInverseTonemap(clamp(histT, boxMin, boxMax));
        } else {
            historyDiffuse = max(historyDiffuse, 0.0f);
        }
    }
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    {
        const float3 mean = m1Spec * invCount;
        const float3 stdDev = sqrt(max(m2Spec * invCount - mean * mean, 0.0f));
        const float3 boxMin = max(mean - g * stdDev, 0.0f);
        const float3 boxMax = min(mean + g * stdDev, 0.9999f);
        const float3 histT = temporalKarisTonemap(historyRoughSpec);
        if (any(histT < boxMin) || any(histT > boxMax)) {
            historyRoughSpec = temporalKarisInverseTonemap(clamp(histT, boxMin, boxMax));
        } else {
            historyRoughSpec = max(historyRoughSpec, 0.0f);
        }
    }
#endif
}
#endif

void loadHistoryTap(bool valid, int2 coord, float w, Texture2D<float4> previousDiffuse,
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    Texture2D<float4> previousRoughSpecular,
#endif
    inout float3 diffAccum, out float packedStateOut
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    , inout float3 specAccum
#if defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
    , inout float varAccum
#endif
#endif
    )
{
    packedStateOut = 0.0f;
    if (valid) {
        const int3 tapTexel = int3(coord, 0);
        const float4 h = previousDiffuse.Load(tapTexel);
        diffAccum += h.rgb * w;
        packedStateOut = h.w;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        const float4 r = previousRoughSpecular.Load(tapTexel);
        specAccum += r.rgb * w;
#if defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
        varAccum += max(r.a, 0.0f) * w;
#endif
#endif
    }
}

// UE 5.7.4 StochasticLightingTileClassification.usf, the opaque linear-depth branch.
// With instance motion, the previous world point supplies the same two values
// as GetHistoryScreenPosition: previous screen UV and previous scene depth.
void accumulateLighting(LumenTemporalGatherParams params, uint2 viewSize, float2 viewSizeF, float2 invViewSize,
    float3 previousForward, HistoryFootprintCodec footprintCodec,
    uint2 pixel, uint2 lane, float3 worldPosition,
    float3 previousWorldPosition, float3 normal, float4 newDiffuseLighting, float randomScalar,
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
    inout half4 outShortRangeAO, uint2 shortRangeAOSharedCoord, bool validReconstruction,
#endif
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    inout float3 outRoughSpecular,
#endif
#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL)
    float currentVariance, inout float outResolveVariance,
#endif
    out float3 outDiffuseIndirect, out float newNumFramesAccumulated, out float outHistoryWeight,
    out float outFastUpdateAmount)
{
    outDiffuseIndirect = newDiffuseLighting.rgb;
    newNumFramesAccumulated = 0.0f;
    outHistoryWeight = 0.0f;
    outFastUpdateAmount = 0.0f;
    ViewCameraConstants previousCamera = params.previousCamera;
    float reprojectedSceneDepth = 0.0f;
    float2 historyScreenUV = 0.0f;
    if ((params.geometryFlags & kLumenTemporalGeomUseMotionVectors) != 0u) {
        reprojectedSceneDepth = dot(worldPosition - previousCamera.eye.xyz, previousForward);
        if (reprojectedSceneDepth < previousCamera.clipOrtho.x || reprojectedSceneDepth > previousCamera.clipOrtho.y) {
            return;
        }
        const float2 mv = resolveUniform(params.motionVectors).Load(int3(pixel, 0));
        historyScreenUV = (float2(pixel) + 0.5f + params.currentJitter - params.previousJitter) * invViewSize + mv;
    } else {
        reprojectedSceneDepth = dot(previousWorldPosition - previousCamera.eye.xyz, previousForward);
        if (reprojectedSceneDepth < previousCamera.clipOrtho.x || reprojectedSceneDepth > previousCamera.clipOrtho.y
            || !projectWorldToUv(previousWorldPosition, previousCamera.eye, previousCamera.center,
                previousCamera.upProjection, previousCamera.viewport, previousCamera.clipOrtho, historyScreenUV)) {
            return;
        }
        // The previous primary ray used pixel center + previousJitter.
        historyScreenUV -= params.previousJitter * invViewSize;
    }
    if (any(historyScreenUV < 0.0f) || any(historyScreenUV > 1.0f)) {
        return;
    }
    const float4 historyFootprint = decodeHistoryFootprint(footprintCodec, historyScreenUV, viewSizeF);
    const int2 p00 = int2(historyFootprint.xy);
    const float2 historyFraction = historyFootprint.zw;
    const float2 gatherUV = (float2(p00) + 1.0f) * invViewSize;
    const SamplerState pointSampler = resolveUniform(params.historyPointSampler);
    const SamplerState linearSampler = resolveUniform(params.historyLinearSampler);

    // Single 2x2 GatherRed on R32Uint packed (FP16 depth + Oct8x2 normal).
    Texture2D<uint> previousGeometry = resolveUniform(params.previousGeometry);
    const uint4 geomPacked = previousGeometry.GatherRed(pointSampler, gatherUV).wzxy;
    const float4 historySampleSceneDepth = float4(
        f16tof32(geomPacked.x & 0xffffu), f16tof32(geomPacked.y & 0xffffu),
        f16tof32(geomPacked.z & 0xffffu), f16tof32(geomPacked.w & 0xffffu));
    const float4 distanceToHistoryValue = abs(historySampleSceneDepth - reprojectedSceneDepth);
    float lumenDisocclusionDistanceThreshold = kLumenHistoryDistanceThreshold;
    lumenDisocclusionDistanceThreshold *= lerp(0.5f, 1.5f, randomScalar);
    const float3 toEye = params.currentCamera.eye.xyz - worldPosition;
    const float nDotV = dot(toEye, normal) * rsqrt(max(dot(toEye, toEye), 1e-12f));
    lumenDisocclusionDistanceThreshold /= clamp(saturate(nDotV), 0.1f, 1.0f);
    const float4 lumenDepthWeights = select(distanceToHistoryValue >= reprojectedSceneDepth * lumenDisocclusionDistanceThreshold,
        0.0f, 1.0f);
    // Exact squared-dot normal rejection for cos >= sqrt(0.5) (zero SFU rsqrt).
    const float4 historyNormalWeights = float4(
        temporalNormalAccepted8(geomPacked.x, normal, 0.5f) ? 1.0f : 0.0f,
        temporalNormalAccepted8(geomPacked.y, normal, 0.5f) ? 1.0f : 0.0f,
        temporalNormalAccepted8(geomPacked.z, normal, 0.5f) ? 1.0f : 0.0f,
        temporalNormalAccepted8(geomPacked.w, normal, 0.5f) ? 1.0f : 0.0f);
    const float4 geomValidWeights = lumenDepthWeights * historyNormalWeights;
    const float4 lumenHistoryWeights = getBilinearCustomWeights(historyFraction, geomValidWeights);
    const float4 visibilityWeights = select(lumenHistoryWeights > 0.01f, 1.0f, 0.0f);
    if (!any(visibilityWeights > 0.0f)) {
        return;
    }

    // Pre-normalize finalWeights once for age/fastUpdate and disocclusion-edge masked loads.
    const float4 rawFinalWeights = getBilinearCustomWeights(historyFraction, visibilityWeights);
    const float4 normWeights = rawFinalWeights * (1.0f / max(dot(rawFinalWeights, 1.0f), 0.00001f));
    const bool allGeomValid = all(geomValidWeights > 0.0f);
    const float2 historyLinearUV = (float2(p00) + 0.5f + historyFraction) * invViewSize;

    // Issue all history texture fetches back-to-back (3 TEX ops on fast path when variance rides in roughSpec.a).
    Texture2D<float4> previousDiffuse = resolveUniform(params.previousDiffuse);
    float3 historyDiffuseIndirect = 0.0f;
    float4 historyPackedState = 0.0f;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    Texture2D<float4> previousRoughSpecular = resolveUniform(params.previousRoughSpecular);
    float3 historyRoughSpecular = 0.0f;
#endif
#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL)
    float historyVariance = 0.0f;
#if !defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
    Texture2D<float> prevResolveVarTex = resolveUniform(params.previousResolveVariance);
#endif
#endif
    if (allGeomValid) {
        historyDiffuseIndirect = previousDiffuse.SampleLevel(linearSampler, historyLinearUV, 0.0f).rgb;
        historyPackedState = previousDiffuse.GatherAlpha(pointSampler, gatherUV).wzxy;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        const float4 histRough = previousRoughSpecular.SampleLevel(linearSampler, historyLinearUV, 0.0f);
        historyRoughSpecular = histRough.rgb;
#if defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
        historyVariance = max(histRough.a, 0.0f);
#endif
#endif
#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL) && !defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
        historyVariance = max(prevResolveVarTex.SampleLevel(linearSampler, historyLinearUV, 0.0f), 0.0f);
#endif
    } else {
        // Explicit scalarized masked loads for the ~8% disocclusion/crease edge pixels (zero local-memory spills).
        const int2 maxCoord = int2(viewSize) - 1;
        const int2 p10 = min(p00 + int2(1, 0), maxCoord);
        const int2 p01 = min(p00 + int2(0, 1), maxCoord);
        const int2 p11 = min(p00 + int2(1, 1), maxCoord);
        float ps0, ps1, ps2, ps3;
        loadHistoryTap(visibilityWeights.x > 0.0f, p00, normWeights.x, previousDiffuse,
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
            previousRoughSpecular,
#endif
            historyDiffuseIndirect, ps0
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
            , historyRoughSpecular
#if defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
            , historyVariance
#endif
#endif
            );
        loadHistoryTap(visibilityWeights.y > 0.0f, p10, normWeights.y, previousDiffuse,
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
            previousRoughSpecular,
#endif
            historyDiffuseIndirect, ps1
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
            , historyRoughSpecular
#if defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
            , historyVariance
#endif
#endif
            );
        loadHistoryTap(visibilityWeights.z > 0.0f, p01, normWeights.z, previousDiffuse,
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
            previousRoughSpecular,
#endif
            historyDiffuseIndirect, ps2
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
            , historyRoughSpecular
#if defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
            , historyVariance
#endif
#endif
            );
        loadHistoryTap(visibilityWeights.w > 0.0f, p11, normWeights.w, previousDiffuse,
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
            previousRoughSpecular,
#endif
            historyDiffuseIndirect, ps3
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
            , historyRoughSpecular
#if defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
            , historyVariance
#endif
#endif
            );
        historyPackedState = float4(ps0, ps1, ps2, ps3);
#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL) && !defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
        const float4 prevVar4 = prevResolveVarTex.GatherRed(pointSampler, gatherUV).wzxy;
        historyVariance = max(dot(select(visibilityWeights > 0.0f, prevVar4, 0.0f), normWeights), 0.0f);
#endif
    }

    // Consume historyPackedState + normWeights BEFORE the 3x3 clamp loop so 8+ live VGPRs die early.
    float4 historyFastUpdateAmount;
    const float4 historyNumFramesAccumulated = unpackHistoryState(historyPackedState,
        params.maxFramesAccumulated, historyFastUpdateAmount);
    const float numFramesAccumulated = min(dot(historyNumFramesAccumulated + 1.0f, normWeights),
        params.maxFramesAccumulated);
#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
    // UE 5.7.4 defaults for FractionOfLightingMovingForFastUpdateMode and MaxFastUpdateModeAmount.
    const float invFractionOfLightingMovingForFastUpdateMode = 1.0f / 0.1f;
    const float maxFastUpdateAmount = 0.9f;
    const float lightingIsMoving = abs(newDiffuseLighting.w);
    float fastUpdateAmount = saturate(lightingIsMoving * invFractionOfLightingMovingForFastUpdateMode);
    fastUpdateAmount = saturate(min((fastUpdateAmount - 0.2f) / 0.8f, maxFastUpdateAmount));
    outFastUpdateAmount = fastUpdateAmount;
    float fastUpdateHistory = dot(historyFastUpdateAmount, normWeights);
    fastUpdateHistory = min(fastUpdateHistory, maxFastUpdateAmount);
    fastUpdateAmount = max(fastUpdateAmount, fastUpdateHistory);
    newNumFramesAccumulated = min(numFramesAccumulated, (1.0f - fastUpdateAmount) * params.maxFramesAccumulated);
#else
    newNumFramesAccumulated = numFramesAccumulated;
#endif
    if (params.globalLightingFastUpdate > 0.0f) {
        const float targetMaxFrames = lerp(params.maxFramesAccumulated,
            min(params.maxFramesAccumulated, 6.0f), saturate(params.globalLightingFastUpdate));
        newNumFramesAccumulated = min(newNumFramesAccumulated, targetMaxFrames);
    }
    float alpha = 1.0f / (1.0f + newNumFramesAccumulated);
    bool lightingIsInvalid = newDiffuseLighting.w <= 0.0f;
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
    lightingIsInvalid = lightingIsInvalid || !validReconstruction;
#endif
    if (lightingIsInvalid && newNumFramesAccumulated >= 1.0f) {
        alpha = 1.0f / (1.0f + 4.0f * newNumFramesAccumulated);
    }
#if defined(METALLIC_LUMEN_NEIGHBORHOOD_CLAMP)
    clampHistoryTo3x3NeighborhoodShared(lane, normal, params.neighborhoodClampGamma,
        historyDiffuseIndirect
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        , historyRoughSpecular
#endif
        );
#endif
    outDiffuseIndirect = lerp(historyDiffuseIndirect, newDiffuseLighting.rgb, alpha);
    outHistoryWeight = 1.0f - alpha;
#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL)
    outResolveVariance = lerp(historyVariance, currentVariance, max(alpha, 0.15f));
#endif
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    outRoughSpecular = lerp(historyRoughSpecular, outRoughSpecular, alpha);
#endif
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
    Texture2D<uint> previousShortRangeAO = resolveUniform(params.previousShortRangeAO);
    const uint4 prevAO = previousShortRangeAO.GatherRed(pointSampler, gatherUV).wzxy;
    half4 historyShortRangeAO00 = unpackSharedShortRangeAO(prevAO.x);
    half4 historyShortRangeAO10 = unpackSharedShortRangeAO(prevAO.y);
    half4 historyShortRangeAO01 = unpackSharedShortRangeAO(prevAO.z);
    half4 historyShortRangeAO11 = unpackSharedShortRangeAO(prevAO.w);
    half4 historyShortRangeAO = weightedAverageShortRangeAO(historyShortRangeAO00, historyShortRangeAO10,
        historyShortRangeAO01, historyShortRangeAO11, half4(rawFinalWeights));
    ShortRangeAONeighborhood neighborhood = getShortRangeAONeighborhood(shortRangeAOSharedCoord, outShortRangeAO);
    historyShortRangeAO = clamp(historyShortRangeAO, neighborhood.center - neighborhood.extent,
        neighborhood.center + neighborhood.extent);
    outShortRangeAO = lerp(historyShortRangeAO, outShortRangeAO, half(alpha));
#endif
}

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenTemporalGatherMain(uint3 thread : SV_DispatchThreadID, uint3 group : SV_GroupID,
    uint3 lane : SV_GroupThreadID, uint laneIndex : SV_GroupIndex)
{
    LumenTemporalGatherParams params = getParameters<LumenTemporalGatherParams>();
    const uint2 viewSize = uint2(params.width, params.height);
    const int2 maxCoord = int2(viewSize) - 1;
    const float2 viewSizeF = float2(viewSize);
    const float2 invViewSize = 1.0f / viewSizeF;
    const bool useSceneDepth = (params.geometryFlags & kLumenTemporalGeomUseSceneDepth) != 0u;
    const bool historyValid = params.historyValid != 0u;

    // Uniform-hoisted projection, previous camera forward, and history footprint codec (UREG scalarized).
    ScreenTraceProjection currProj = {};
    if (useSceneDepth) {
        currProj = makeScreenTraceProjection(params.currentCamera, params.currentJitter);
    }
    const float3 previousForward = historyValid
        ? cameraForwardFrom(params.previousCamera.eye, params.previousCamera.center)
        : 0.0f;
    const HistoryFootprintCodec footprintCodec = makeHistoryFootprintCodec(viewSize, invViewSize);

#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
    const uint2 shortRangeAOSize = (viewSize + 1u) / 2u;
    loadSharedShortRangeAO(resolveUniform(params.shortRangeAORaw), group.xy, lane.xy, shortRangeAOSize);
#endif
#if defined(METALLIC_LUMEN_HISTORY_FIX) && (METALLIC_LUMEN_TEMPORAL_WAVE_OP_SIZE != 64)
    if (laneIndex == 0u) {
        sharedTileNeedsFix = 0u;
    }
#endif
    const bool inBounds = all(thread.xy < viewSize);
#if !defined(METALLIC_LUMEN_HISTORY_FIX) && !defined(METALLIC_LUMEN_NEIGHBORHOOD_CLAMP)
    if (!inBounds) {
        return;
    }
#endif

    // Single-pass load of center pixel inputs; defer worldPosition reconstruction until after barrier
    // and let Karis-tonemapped temporaries die into shared memory so live VGPRs stay minimal across barrier.
    Texture2D<float4> position = resolveUniform(params.position);
    Texture2D<float> sceneDepthTex = resolveUniform(params.sceneDepth);
    Texture2D<float4> normal = resolveUniform(params.normal);
    Texture2D<float4> indirectDiffuse = resolveUniform(params.indirectDiffuse);
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    Texture2D<float4> roughSpecTex = resolveUniform(params.roughSpecular);
#endif

#if defined(METALLIC_LUMEN_NEIGHBORHOOD_CLAMP)
    const bool needCenterLoad = inBounds || historyValid;
#else
    const bool needCenterLoad = inBounds;
#endif
    const int3 centerTexel = int3(min(int2(thread.xy), maxCoord), 0);
    float rawSceneDepth = 0.0f;
    float4 positionSample = 0.0f;
    float3 rawCenterNormal = 0.0f;
    float4 newDiffuseLighting = 0.0f;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    float3 rawRoughSpecular = 0.0f;
#endif
    // Issue all center texture fetches unconditionally back-to-back (eliminates serial depth->attrs DRAM stall).
    if (needCenterLoad) {
        if (useSceneDepth) {
            rawSceneDepth = sceneDepthTex.Load(centerTexel);
        } else {
            positionSample = position.Load(centerTexel);
        }
        rawCenterNormal = normal.Load(centerTexel).xyz;
        newDiffuseLighting = indirectDiffuse.Load(centerTexel);
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        rawRoughSpecular = roughSpecTex.Load(centerTexel).rgb;
#endif
    }
#if defined(METALLIC_LUMEN_NEIGHBORHOOD_CLAMP)
    // Issue the 36 border halo fetches in the EXACT same batch before consuming center loads,
    // collapsing 4 serial pre-barrier DRAM round-trips into 1 overlapped memory batch.
    uint bSx = 0u;
    uint bSy = 0u;
    float bDepthVal = 0.0f;
    float3 bRawNormal = 0.0f;
    float3 bRawDiff = 0.0f;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    float3 bRawSpec = 0.0f;
#endif
    const bool loadBorder = historyValid && (laneIndex < 36u);
    if (loadBorder) {
        if (laneIndex < 10u) {
            bSx = laneIndex;
            bSy = 0u;
        } else if (laneIndex < 20u) {
            bSx = laneIndex - 10u;
            bSy = 9u;
        } else if (laneIndex < 28u) {
            bSx = 0u;
            bSy = (laneIndex - 20u) + 1u;
        } else {
            bSx = 9u;
            bSy = (laneIndex - 28u) + 1u;
        }
        const int2 bCoord = clamp(int2(group.xy * kClampTileSize + uint2(bSx, bSy)) - kClampBorder, int2(0), maxCoord);
        const int3 bTexel = int3(bCoord, 0);
        bDepthVal = useSceneDepth ? sceneDepthTex.Load(bTexel) : position.Load(bTexel).w;
        bRawNormal = normal.Load(bTexel).xyz;
        bRawDiff = indirectDiffuse.Load(bTexel).rgb;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        bRawSpec = roughSpecTex.Load(bTexel).rgb;
#endif
    }
#endif

    const bool centerValid = needCenterLoad && (useSceneDepth ? (rawSceneDepth > 0.0f) : (positionSample.w > 0.0f));
    const float3 surfaceNormal = centerValid ? normalize(rawCenterNormal) : 0.0f;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    float3 outRoughSpecular = centerValid ? rawRoughSpecular : 0.0f;
#endif

#if defined(METALLIC_LUMEN_NEIGHBORHOOD_CLAMP)
    if (historyValid) {
        const uint ix = lane.x + 1u;
        const uint iy = lane.y + 1u;
        if (centerValid) {
            sharedClampNormal[iy][ix] = half4(half3(surfaceNormal), half(1.0));
            sharedClampDiffuse[iy][ix] = half4(half3(temporalKarisTonemap(newDiffuseLighting.rgb)), half(0.0));
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
            sharedClampRoughSpec[iy][ix] = half4(half3(temporalKarisTonemap(outRoughSpecular)), half(0.0));
#endif
        } else {
            sharedClampNormal[iy][ix] = half4(0.0, 0.0, 0.0, 0.0);
            sharedClampDiffuse[iy][ix] = half4(0.0, 0.0, 0.0, 0.0);
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
            sharedClampRoughSpec[iy][ix] = half4(0.0, 0.0, 0.0, 0.0);
#endif
        }
        if (loadBorder) {
            if (bDepthVal > 0.0f) {
                const float3 bNorm = normalize(bRawNormal);
                const float3 bDiffT = temporalKarisTonemap(bRawDiff);
                sharedClampNormal[bSy][bSx] = half4(half3(bNorm), half(1.0));
                sharedClampDiffuse[bSy][bSx] = half4(half3(bDiffT), half(0.0));
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
                const float3 bSpecT = temporalKarisTonemap(bRawSpec);
                sharedClampRoughSpec[bSy][bSx] = half4(half3(bSpecT), half(0.0));
#endif
            } else {
                sharedClampNormal[bSy][bSx] = half4(0.0, 0.0, 0.0, 0.0);
                sharedClampDiffuse[bSy][bSx] = half4(0.0, 0.0, 0.0, 0.0);
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
                sharedClampRoughSpec[bSy][bSx] = half4(0.0, 0.0, 0.0, 0.0);
#endif
            }
        }
#if !defined(METALLIC_LUMEN_HISTORY_FIX) || (METALLIC_LUMEN_TEMPORAL_WAVE_OP_SIZE == 64)
        GroupMemoryBarrierWithGroupSync();
#endif
    }
#endif
#if defined(METALLIC_LUMEN_HISTORY_FIX) && (METALLIC_LUMEN_TEMPORAL_WAVE_OP_SIZE != 64)
    // Single barrier covers both sharedTileNeedsFix = 0u and sharedClamp* writes.
    GroupMemoryBarrierWithGroupSync();
#endif

    const int3 texel = int3(thread.xy, 0);
    float surfaceDepth = 0.0f;
    float3 storedDiffuse = 0.0f;
    float packedState = 0.0f;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    float3 storedRoughSpecular = 0.0f;
#endif
#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL)
    float storedVariance = 0.0f;
#endif
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
    uint packedShortRangeAO = 0u;
#endif
#if defined(METALLIC_LUMEN_HISTORY_FIX)
    bool pixelNeedsFix = false;
    float4 prefetchedScene = 0.0f;
    float4 prefetchedAlbedo = float4(1.0f);
#if defined(METALLIC_LUMEN_COMPOSE_REFLECTIONS) && defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    float4 prefetchedSpecular = 0.0f;
#endif
#endif
    if (inBounds) {
        float4 surface = 0.0f;
        if (centerValid) {
            surface = useSceneDepth
                ? lumenReconstructWorldPosition(currProj, thread.xy, rawSceneDepth)
                : positionSample;
        }
        surfaceDepth = surface.w;
        float3 outDiffuseIndirect = newDiffuseLighting.rgb;
        float newNumFramesAccumulated = 0.0f;
        float outHistoryWeight = 0.0f;
        float outFastUpdateAmount = 0.0f;
#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL)
        float currentVariance = surfaceDepth > 0.0f ? max(resolveUniform(params.resolveVariance).Load(texel), 0.0f) : 0.0f;
        float outResolveVariance = currentVariance;
#endif
#if defined(METALLIC_LUMEN_DITHER_HISTORY) || defined(METALLIC_LUMEN_SHORT_RANGE_AO)
        // UE 5.7.4 BlueNoiseScalar(ScreenCoord, ScreenProbeGatherStateFrameIndex).
        float randomScalar = (surfaceDepth > 0.0f || any(newDiffuseLighting.rgb != 0.0f))
            ? lumenProbeBlueNoiseScalar(resolveUniform(params.blueNoiseScalar), thread.xy, params.frameIndex)
            : 0.0f;
#else
        const float randomScalar = 0.0f;
#endif
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
        // UE ShortRangeAO invalid material initialization and full-resolution reconstruction.
        half4 outShortRangeAO = half4(0.0, 0.0, 1.0, 1.0);
        uint2 shortRangeAOSharedCoord = 0u;
        bool validReconstruction = false;
        if (surfaceDepth > 0.0f) {
            float4 upsampleWeights = computeShortRangeAOUpsampleWeights(params, currProj, thread.xy, shortRangeAOSize,
                surface, surfaceNormal, position, normal);
            int2 stochasticBilinearOffset = getShortRangeAOStochasticBilinearOffset(randomScalar, upsampleWeights);
            validReconstruction = dot(upsampleWeights, 1.0f) >= 0.01f;
            int2 sampleCoord = (int2(thread.xy) - 1) / 2 + stochasticBilinearOffset;
            int2 shortRangeAOCoord = clamp(sampleCoord, int2(0), int2(shortRangeAOSize) - 1);
            shortRangeAOSharedCoord = uint2((2 + int2(lane.xy) - 1) / 2 + stochasticBilinearOffset +
                shortRangeAOCoord - sampleCoord);
            outShortRangeAO = sharedShortRangeAO[shortRangeAOSharedCoord.x][shortRangeAOSharedCoord.y];
        }
#endif
        if (historyValid && surfaceDepth > 0.0f) {
            float4 previousSurface = surface;
#if defined(METALLIC_LUMEN_DYNAMIC_REPROJECTION)
            if ((params.geometryFlags & kLumenTemporalGeomUseMotionVectors) == 0u) {
                previousSurface = resolveUniform(params.previousPosition).Load(texel);
            }
#endif
            if (previousSurface.w > 0.0f) {
                accumulateLighting(params, viewSize, viewSizeF, invViewSize, previousForward, footprintCodec,
                    thread.xy, lane.xy, surface.xyz, previousSurface.xyz, surfaceNormal, newDiffuseLighting, randomScalar,
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
                    outShortRangeAO, shortRangeAOSharedCoord, validReconstruction,
#endif
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
                    outRoughSpecular,
#endif
#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL)
                    currentVariance, outResolveVariance,
#endif
                    outDiffuseIndirect, newNumFramesAccumulated, outHistoryWeight, outFastUpdateAmount);
            }
        }

        DiffuseTexture currentDiffuse = resolveUniform(params.currentDiffuse);
        PackedUint32Texture currentGeometry = resolveUniform(params.currentGeometry);
        if (surfaceDepth > 0.0f) {
            storedDiffuse = quantizeHistoryLighting(outDiffuseIndirect, randomScalar);
            packedState = packHistoryState(outFastUpdateAmount, newNumFramesAccumulated, params.maxFramesAccumulated);
            currentGeometry[thread.xy] = packTemporalGeometry32(surfaceDepth, surfaceNormal);
        } else {
            storedDiffuse = any(outDiffuseIndirect != 0.0f)
                ? quantizeHistoryLighting(outDiffuseIndirect, randomScalar) : 0.0f;
            packedState = 0.0f;
            currentGeometry[thread.xy] = 0u;
        }
#if defined(METALLIC_LUMEN_EXPORT_DIAGNOSTICS)
        resolveUniform(params.historyWeight)[thread.xy] = outHistoryWeight;
#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
        resolveUniform(params.fastUpdateAmount)[thread.xy] = outFastUpdateAmount;
#endif
#endif
        currentDiffuse[thread.xy] = float4(storedDiffuse, packedState);
#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL)
        storedVariance = surfaceDepth > 0.0f ? outResolveVariance : 0.0f;
#if !defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
        resolveUniform(params.currentResolveVariance)[thread.xy] = storedVariance;
#endif
#endif
#if defined(METALLIC_LUMEN_PUBLISH_TEMPORAL_HISTORY)
        if (params.publishTemporalHistory != 0u) {
            const float storedAge = surfaceDepth > 0.0f
                ? unpackHistoryFramesScalar(packedState, params.maxFramesAccumulated) : 0.0f;
            resolveUniform(params.temporalHistoryState)[thread.xy] = storedAge;
            resolveUniform(params.temporalHistoryGeometry)[thread.xy] = float4(surfaceNormal, surfaceDepth);
        }
#endif
#if defined(METALLIC_LUMEN_HISTORY_FIX)
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        storedRoughSpecular = surfaceDepth > 0.0f
            ? quantizeHistoryLighting(-min(-outRoughSpecular, 0.0f), randomScalar) : 0.0f;
#if defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
        resolveUniform(params.currentRoughSpecular)[thread.xy] = float4(storedRoughSpecular, storedVariance);
#else
        resolveUniform(params.currentRoughSpecular)[thread.xy] = float4(storedRoughSpecular, 0.0f);
#endif
#endif
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
        packedShortRangeAO = packSharedShortRangeAO(outShortRangeAO);
        resolveUniform(params.currentShortRangeAO)[thread.xy] = packedShortRangeAO;
#endif
        if (surfaceDepth > 0.0f) {
            const float quantizedPackedState = float(half(packedState));
            const float quantizedFrames = unpackHistoryFramesScalar(quantizedPackedState, params.maxFramesAccumulated);
            if (quantizedFrames < params.historyFixNumFrames) {
                pixelNeedsFix = true;
            }
#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL)
            // Accumulated variance decreases as 1/(1+N) over N temporally integrated frames;
            // skip steady-state tiles whose effective variance is already below threshold.
            const float effectiveVariance = max(float(half(storedVariance)), 0.0f) / (1.0f + quantizedFrames);
            if (effectiveVariance > params.bilateralVarianceThreshold) {
                pixelNeedsFix = true;
            }
#endif
        }
        // Overlap steady-state composite reads (directColor, diffuseAlbedo, specular) across Barrier #2.
        if (!pixelNeedsFix) {
            prefetchedScene = resolveUniform(params.directColor).Load(texel);
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
            prefetchedAlbedo = resolveUniform(params.diffuseAlbedo).Load(texel);
#else
            if (params.hasDiffuseAlbedo != 0u && any(storedDiffuse != 0.0f)) {
                prefetchedAlbedo = resolveUniform(params.diffuseAlbedo).Load(texel);
            }
#endif
#if defined(METALLIC_LUMEN_COMPOSE_REFLECTIONS) && defined(METALLIC_LUMEN_ROUGH_SPECULAR)
            if (surfaceDepth > 0.0f) {
                prefetchedSpecular = resolveUniform(params.specular).Load(texel);
            }
#endif
        }
#else
        OutputColorTexture color = resolveUniform(params.color);
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        storedRoughSpecular = surfaceDepth > 0.0f
            ? quantizeHistoryLighting(-min(-outRoughSpecular, 0.0f), randomScalar) : 0.0f;
#if defined(METALLIC_LUMEN_EXPORT_ROUGH_SPECULAR)
        resolveUniform(params.roughSpecularOutput)[thread.xy] = float4(storedRoughSpecular, 0.0f);
#endif
#if defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
        resolveUniform(params.currentRoughSpecular)[thread.xy] = float4(storedRoughSpecular, storedVariance);
#else
        resolveUniform(params.currentRoughSpecular)[thread.xy] = float4(storedRoughSpecular, 0.0f);
#endif
#endif
        const float4 scene = resolveUniform(params.directColor).Load(texel);
#if defined(METALLIC_LUMEN_COMPOSE_REFLECTIONS) && defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        const float4 specularSample = surfaceDepth > 0.0f ? resolveUniform(params.specular).Load(texel) : 0.0f;
#endif
        float3 sceneIndirect = outDiffuseIndirect;
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
        packedShortRangeAO = packSharedShortRangeAO(outShortRangeAO);
        resolveUniform(params.shortRangeAO)[thread.xy] = packedShortRangeAO;
        resolveUniform(params.currentShortRangeAO)[thread.xy] = packedShortRangeAO;
        float4 diffuseAlbedo = resolveUniform(params.diffuseAlbedo).Load(texel);
        // UE composites from its quantized history output. Reproduce the Metallic
        // RGBA16F storage conversion in this fused composition.
        float3 historyTexel = float3(half3(storedDiffuse));
        sceneIndirect = applyLumenShortRangeAO(historyTexel, diffuseAlbedo.rgb, packedShortRangeAO) * diffuseAlbedo.a;
#if defined(METALLIC_LUMEN_EXPORT_DIAGNOSTICS)
        resolveUniform(params.indirectOutput)[thread.xy] = float4(sceneIndirect, newDiffuseLighting.w);
#endif
#else
#if defined(METALLIC_LUMEN_EXPORT_DIAGNOSTICS)
        resolveUniform(params.indirectOutput)[thread.xy] = float4(storedDiffuse, newDiffuseLighting.w);
#endif
#endif
        float3 physicalScreenHistoryRgb = 0.0f;
        float4 sceneColor = composeSceneColorAndScreenHistory(scene, sceneIndirect, params.hdrPreExposure, physicalScreenHistoryRgb);
        // UE 5.7.4 ScreenSpaceRayTracingInput extracts resolved color and depth before specular reflection composite.
#if defined(METALLIC_LUMEN_PUBLISH_SCREEN_TRACE_HISTORY)
        if (params.publishScreenTraceHistory != 0u) {
            float depthOut = useSceneDepth ? rawSceneDepth : sceneDepthTex.Load(texel);
            resolveUniform(params.screenHistoryDepth)[thread.xy] = depthOut;
            resolveUniform(params.screenHistoryColor)[thread.xy] = float4(clamp(physicalScreenHistoryRgb, 0.0f, 65000.0f), 0.0f);
        }
#endif
#if defined(METALLIC_LUMEN_COMPOSE_REFLECTIONS)
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        sceneColor = composeLumenReflectionsPreloaded(sceneColor, surfaceDepth, texel, params.reflectionMaxRoughness,
            specularSample, params.bilateralReflections, float3(half3(storedRoughSpecular)), params.hdrPreExposure);
#else
        sceneColor = composeLumenReflections(sceneColor, surfaceDepth, thread.xy, params.reflectionMaxRoughness,
            params.specular, params.bilateralReflections, params.hdrPreExposure);
#endif
#endif
        color[thread.xy] = sceneColor;
#endif
    }
#if defined(METALLIC_LUMEN_HISTORY_FIX)
#if METALLIC_LUMEN_TEMPORAL_WAVE_OP_SIZE == 64
    const bool tileNeedsFix = WaveActiveAnyTrue(pixelNeedsFix);
#elif METALLIC_LUMEN_TEMPORAL_WAVE_OP_SIZE > 0
    const bool waveNeedsFix = WaveActiveAnyTrue(pixelNeedsFix);
    if (waveNeedsFix && WaveIsFirstLane()) {
        InterlockedOr(sharedTileNeedsFix, 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    const bool tileNeedsFix = sharedTileNeedsFix != 0u;
#else
    if (pixelNeedsFix) {
        InterlockedOr(sharedTileNeedsFix, 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    const bool tileNeedsFix = sharedTileNeedsFix != 0u;
#endif
    if (tileNeedsFix) {
        if (laneIndex == 0u) {
            uint slot = 0u;
            InterlockedAdd(resolveUniform(params.historyFixWorkCount)[0], 1u, slot);
            resolveUniform(params.historyFixActiveTiles)[slot] = packHistoryFixTile(group.xy);
        }
    } else if (inBounds) {
        const float3 finalDiffuse = float3(half3(storedDiffuse));
#if !defined(METALLIC_LUMEN_DIRECT_TO_HISTORY)
        resolveUniform(params.historyFinalDiffuse)[thread.xy] = float4(finalDiffuse, packedState);
#endif
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
#if defined(METALLIC_LUMEN_EXPORT_ROUGH_SPECULAR)
        resolveUniform(params.roughSpecularOutput)[thread.xy] = float4(storedRoughSpecular, 0.0f);
#endif
#if !defined(METALLIC_LUMEN_DIRECT_TO_HISTORY)
#if defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
        resolveUniform(params.historyFinalRoughSpecular)[thread.xy] = float4(storedRoughSpecular, storedVariance);
#else
        resolveUniform(params.historyFinalRoughSpecular)[thread.xy] = float4(storedRoughSpecular, 0.0f);
#endif
#endif
#endif
        float3 sceneIndirect = finalDiffuse;
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
        resolveUniform(params.shortRangeAO)[thread.xy] = packedShortRangeAO;
#if !defined(METALLIC_LUMEN_DIRECT_TO_HISTORY)
        resolveUniform(params.historyFinalShortRangeAO)[thread.xy] = packedShortRangeAO;
#endif
        sceneIndirect = applyLumenShortRangeAO(finalDiffuse, prefetchedAlbedo.rgb, packedShortRangeAO) * prefetchedAlbedo.a;
#if defined(METALLIC_LUMEN_EXPORT_DIAGNOSTICS)
        resolveUniform(params.indirectOutput)[thread.xy] = float4(sceneIndirect, newDiffuseLighting.w);
#endif
#else
        if (params.hasDiffuseAlbedo != 0u) {
            sceneIndirect = any(finalDiffuse != 0.0f)
                ? (finalDiffuse * prefetchedAlbedo.rgb * prefetchedAlbedo.a) : 0.0f;
#if defined(METALLIC_LUMEN_EXPORT_DIAGNOSTICS)
            resolveUniform(params.indirectOutput)[thread.xy] = float4(sceneIndirect, newDiffuseLighting.w);
#endif
        } else {
#if defined(METALLIC_LUMEN_EXPORT_DIAGNOSTICS)
            resolveUniform(params.indirectOutput)[thread.xy] = float4(finalDiffuse, newDiffuseLighting.w);
#endif
        }
#endif
        float3 physicalScreenHistoryRgb = 0.0f;
        float4 sceneColor = composeSceneColorAndScreenHistory(prefetchedScene, sceneIndirect, params.hdrPreExposure, physicalScreenHistoryRgb);
#if defined(METALLIC_LUMEN_PUBLISH_SCREEN_TRACE_HISTORY)
        if (params.publishScreenTraceHistory != 0u) {
            float depthOut = useSceneDepth ? rawSceneDepth : sceneDepthTex.Load(texel);
            resolveUniform(params.screenHistoryDepth)[thread.xy] = depthOut;
            resolveUniform(params.screenHistoryColor)[thread.xy] = float4(clamp(physicalScreenHistoryRgb, 0.0f, 65000.0f), 0.0f);
        }
#endif
#if defined(METALLIC_LUMEN_COMPOSE_REFLECTIONS)
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        sceneColor = composeLumenReflectionsPreloaded(sceneColor, surfaceDepth, texel, params.reflectionMaxRoughness,
            prefetchedSpecular, params.bilateralReflections, float3(half3(storedRoughSpecular)), params.hdrPreExposure);
#else
        sceneColor = composeLumenReflections(sceneColor, surfaceDepth, thread.xy, params.reflectionMaxRoughness,
            params.specular, params.bilateralReflections, params.hdrPreExposure);
#endif
#endif
        resolveUniform(params.color)[thread.xy] = sceneColor;
    }
#endif
}

#if defined(METALLIC_LUMEN_HISTORY_FIX)
// UE6 FastMathThirdParty.ush acosFast for cosine in [0, 1].
float historyFixNormalWeight(float3 centerNormal, float3 neighborNormal)
{
    float cosAngle = saturate(dot(centerNormal, neighborNormal));
    float angleBetweenNormals = (-0.156583f * cosAngle + (0.5f * kLumenProbePi)) * sqrt(1.0f - cosAngle);
    return 1.0f - saturate(angleBetweenNormals);
}

void accumulateHistoryFixNeighbor(LumenHistoryFixParams params, uint2 viewSize, ScreenTraceProjection fixProj,
    float4 centerSurface, float3 centerNormal, float depthWeightScale, Texture2D<float4> tempDiffuse,
    Texture2D<float4> position, Texture2D<float> sceneDepthTex, Texture2D<float4> normal,
    int2 neighborCoordInt, inout float3 diffuseSum,
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    Texture2D<float4> tempRoughSpecular, inout float3 roughSpecularSum,
#endif
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
    Texture2D<uint> tempShortRangeAO, inout half4 shortRangeAOSum,
#endif
    inout float weightSum)
{
    if (any(neighborCoordInt < int2(0)) || any(neighborCoordInt >= int2(viewSize))) {
        return;
    }
    const int3 neighborTexel = int3(neighborCoordInt, 0);
    float4 neighborSurface;
    if (params.useSceneDepth != 0u) {
        float dz = sceneDepthTex.Load(neighborTexel);
        neighborSurface = dz > 0.0f ? lumenReconstructWorldPosition(fixProj, uint2(neighborCoordInt), dz) : 0.0f;
    } else {
        neighborSurface = position.Load(neighborTexel);
    }
    if (neighborSurface.w <= 0.0f) {
        return;
    }
    const float planeDistance = dot(neighborSurface.xyz - centerSurface.xyz, centerNormal);
    const float depthExp = -depthWeightScale * (planeDistance * planeDistance);
    // Early-out before normal load, exp2, and radiance loads when depth weight is < 1e-5.
    if (depthExp < -16.61f) {
        return;
    }
    const float3 neighborNormal = normalize(normal.Load(neighborTexel).xyz);
    const float normalWeight = historyFixNormalWeight(centerNormal, neighborNormal);
    if (normalWeight <= 1e-5f) {
        return;
    }
    const float weight = exp2(depthExp) * normalWeight;
    if (weight <= 1e-5f) {
        return;
    }

#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL)
    diffuseSum += temporalKarisTonemap(tempDiffuse.Load(neighborTexel).rgb) * weight;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    roughSpecularSum += temporalKarisTonemap(tempRoughSpecular.Load(neighborTexel).rgb) * weight;
#endif
#else
    diffuseSum += tempDiffuse.Load(neighborTexel).rgb * weight;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    roughSpecularSum += tempRoughSpecular.Load(neighborTexel).rgb * weight;
#endif
#endif
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
    shortRangeAOSum += unpackSharedShortRangeAO(tempShortRangeAO.Load(neighborTexel)) * half(weight);
#endif
    weightSum += weight;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void lumenHistoryFixInitWorkMain()
{
    LumenHistoryFixParams params = getParameters<LumenHistoryFixParams>();
    resolveUniform(params.historyFixWorkCount)[0] = 0u;
    let args = resolveUniform(params.historyFixDispatchArgs);
    args[0] = 0u;
    args[1] = 1u;
    args[2] = 1u;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void lumenHistoryFixSetupArgsMain()
{
    LumenHistoryFixParams params = getParameters<LumenHistoryFixParams>();
    const uint count = resolveUniform(params.historyFixWorkCount)[0];
    let args = resolveUniform(params.historyFixDispatchArgs);
    args[0] = min(count, params.maxDispatchX);
    args[1] = max(1u, (count + params.maxDispatchX - 1u) / params.maxDispatchX);
    args[2] = 1u;
}

// UE6 LumenScreenProbeHistoryFix.usf ScreenProbeHistoryFixCS, fused with final composite.
// Dispatched indirectly over active 8x8 tiles (preserves coalesced 2D texture writes & L1 spatial locality).
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenHistoryFixMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    LumenHistoryFixParams params = getParameters<LumenHistoryFixParams>();
    const uint tileIndex = params.directDispatch != 0u ? group.x : (group.y * params.maxDispatchX + group.x);
    if (params.directDispatch == 0u && tileIndex >= resolveUniform(params.historyFixWorkCount)[0]) {
        return;
    }
    ScreenTraceProjection fixProj = {};
    if (params.useSceneDepth != 0u) {
        fixProj = makeScreenTraceProjection(params.currentCamera, params.currentJitter);
    }
    const uint2 tileCoord = unpackHistoryFixTile(resolveUniform(params.historyFixActiveTiles)[tileIndex]);
    const uint2 pixel = tileCoord * 8u + lane.xy;
    const uint2 viewSize = uint2(params.width, params.height);
    if (any(pixel >= viewSize)) {
        return;
    }
    const int3 texel = int3(pixel, 0);
    Texture2D<float4> tempDiffuse = resolveUniform(params.tempDiffuse);
    Texture2D<float4> position = resolveUniform(params.position);
    Texture2D<float> sceneDepthTex = resolveUniform(params.sceneDepth);
    Texture2D<float4> normal = resolveUniform(params.normal);
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    Texture2D<float4> tempRoughSpecular = resolveUniform(params.tempRoughSpecular);
#endif
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
    Texture2D<uint> tempShortRangeAO = resolveUniform(params.tempShortRangeAO);
#endif

    const float4 centerDiffuseState = tempDiffuse.Load(texel);
    float3 finalDiffuse = centerDiffuseState.rgb;
    const float packedState = centerDiffuseState.a;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    const float4 centerRoughAndVar = tempRoughSpecular.Load(texel);
    float3 finalRoughSpecular = centerRoughAndVar.rgb;
#endif
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
    uint packedShortRangeAO = tempShortRangeAO.Load(texel);
#endif

    float rawSceneDepth = 0.0f;
    float4 centerSurface;
    if (params.useSceneDepth != 0u) {
        rawSceneDepth = sceneDepthTex.Load(texel);
        centerSurface = rawSceneDepth > 0.0f ? lumenReconstructWorldPosition(fixProj, pixel, rawSceneDepth) : 0.0f;
    } else {
        centerSurface = position.Load(texel);
    }
    float disocclusionFactor = 0.0f;
    float numFramesAccumulated = 0.0f;
    if (centerSurface.w > 0.0f) {
        numFramesAccumulated = unpackHistoryFramesScalar(packedState, params.maxFramesAccumulated);
        if (numFramesAccumulated < params.historyFixNumFrames) {
            disocclusionFactor = 1.0f - numFramesAccumulated / params.historyFixNumFrames;
        }
    }
#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL)
    float varianceFactor = 0.0f;
    if (centerSurface.w > 0.0f) {
#if defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
        const float rawVar = centerRoughAndVar.a;
#else
        const float rawVar = resolveUniform(params.resolveVariance).Load(texel);
#endif
        const float resolvedVar = max(rawVar, 0.0f) / (1.0f + numFramesAccumulated);
        const float denom = max(params.bilateralStrongVarianceThreshold - params.bilateralVarianceThreshold, 1e-3f);
        varianceFactor = saturate((resolvedVar - params.bilateralVarianceThreshold) / denom);
    }
    const float effectiveBlur = max(disocclusionFactor, varianceFactor);
#else
    const float effectiveBlur = disocclusionFactor;
#endif

    if (effectiveBlur > 0.0f) {
        const float3 centerNormal = normalize(normal.Load(texel).xyz);
        const float depthWeightScale = params.historyFixDepthWeightScale / (centerSurface.w * centerSurface.w);

#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL)
        float3 diffuseSum = temporalKarisTonemap(finalDiffuse);
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        float3 roughSpecularSum = temporalKarisTonemap(finalRoughSpecular);
#endif
#else
        float3 diffuseSum = finalDiffuse;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        float3 roughSpecularSum = finalRoughSpecular;
#endif
#endif
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
        half4 shortRangeAOSum = unpackSharedShortRangeAO(packedShortRangeAO);
#endif
        float weightSum = 1.0f;

#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL)
        const float radiusScale = lerp(0.5f, 1.0f, disocclusionFactor);
        const float kernelRadius = max(params.historyFixKernelRadius * radiusScale * effectiveBlur, 1.0f);
        const uint numPairs = max(1u, uint(ceil(float(params.historyFixNumSamplePairs) * effectiveBlur)));
#else
        const float kernelRadius = max(params.historyFixKernelRadius * disocclusionFactor, 1.0f);
        const uint numPairs = uint(ceil(float(params.historyFixNumSamplePairs) * disocclusionFactor));
#endif
        const uint2 randomSeed = lumenRand3DPCG16(int3(tileCoord, params.frameIndex)).xy;

        for (uint pairIndex = 0u; pairIndex < numPairs; ++pairIndex) {
            const float2 e = lumenHammersley16(pairIndex, numPairs, randomSeed);
            const float sampleRadius = sqrt(lerp(1.0f, kernelRadius * kernelRadius, e.x));
            float sinPhi, cosPhi;
            sincos(kLumenProbePi * e.y, sinPhi, cosPhi);
            const int2 offset = int2(round(float2(cosPhi, sinPhi) * sampleRadius));
            accumulateHistoryFixNeighbor(params, viewSize, fixProj, centerSurface, centerNormal, depthWeightScale,
                tempDiffuse, position, sceneDepthTex, normal, int2(pixel) + offset, diffuseSum,
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
                tempRoughSpecular, roughSpecularSum,
#endif
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
                tempShortRangeAO, shortRangeAOSum,
#endif
                weightSum);
            accumulateHistoryFixNeighbor(params, viewSize, fixProj, centerSurface, centerNormal, depthWeightScale,
                tempDiffuse, position, sceneDepthTex, normal, int2(pixel) - offset, diffuseSum,
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
                tempRoughSpecular, roughSpecularSum,
#endif
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
                tempShortRangeAO, shortRangeAOSum,
#endif
                weightSum);
        }

        const float invWeightSum = 1.0f / weightSum;
        const float3 rgba16fQuantizationError = float3(1.0f / 1024.0f);
        const int3 quantizationSeed = int3(pixel, params.frameIndex * 2u);
#if defined(METALLIC_LUMEN_VARIANCE_BILATERAL)
        finalDiffuse = lumenQuantizeForFloatRenderTarget(
            temporalKarisInverseTonemap(diffuseSum * invWeightSum), quantizationSeed, rgba16fQuantizationError);
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        finalRoughSpecular = lumenQuantizeForFloatRenderTarget(
            -min(-temporalKarisInverseTonemap(roughSpecularSum * invWeightSum), 0.0f),
            quantizationSeed + int3(0, 0, 1), rgba16fQuantizationError);
#endif
#else
        finalDiffuse = lumenQuantizeForFloatRenderTarget(diffuseSum * invWeightSum, quantizationSeed, rgba16fQuantizationError);
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        finalRoughSpecular = lumenQuantizeForFloatRenderTarget(
            -min(-(roughSpecularSum * invWeightSum), 0.0f), quantizationSeed + int3(0, 0, 1), rgba16fQuantizationError);
#endif
#endif
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
        packedShortRangeAO = packSharedShortRangeAO(shortRangeAOSum * half(invWeightSum));
#endif
    }

    resolveUniform(params.currentDiffuse)[pixel] = float4(finalDiffuse, packedState);
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
#if defined(METALLIC_LUMEN_EXPORT_ROUGH_SPECULAR)
    resolveUniform(params.roughSpecularOutput)[pixel] = float4(finalRoughSpecular, 0.0f);
#endif
#if defined(METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE)
    resolveUniform(params.currentRoughSpecular)[pixel] = float4(finalRoughSpecular, centerRoughAndVar.a);
#else
    resolveUniform(params.currentRoughSpecular)[pixel] = float4(finalRoughSpecular, 0.0f);
#endif
#endif
#if defined(METALLIC_LUMEN_EXPORT_DIAGNOSTICS)
    const float indirectAlpha = resolveUniform(params.indirectDiffuse).Load(texel).w;
#endif
    float3 sceneIndirect = finalDiffuse;
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
    resolveUniform(params.shortRangeAO)[pixel] = packedShortRangeAO;
    resolveUniform(params.currentShortRangeAO)[pixel] = packedShortRangeAO;
    float4 diffuseAlbedo = resolveUniform(params.diffuseAlbedo).Load(texel);
    float3 historyTexel = float3(half3(finalDiffuse));
    sceneIndirect = applyLumenShortRangeAO(historyTexel, diffuseAlbedo.rgb, packedShortRangeAO) * diffuseAlbedo.a;
#if defined(METALLIC_LUMEN_EXPORT_DIAGNOSTICS)
    resolveUniform(params.indirectOutput)[pixel] = float4(sceneIndirect, indirectAlpha);
#endif
#else
    if (params.hasDiffuseAlbedo != 0u) {
        float4 diffuseAlbedo = resolveUniform(params.diffuseAlbedo).Load(texel);
        sceneIndirect = float3(half3(finalDiffuse)) * diffuseAlbedo.rgb * diffuseAlbedo.a;
#if defined(METALLIC_LUMEN_EXPORT_DIAGNOSTICS)
        resolveUniform(params.indirectOutput)[pixel] = float4(sceneIndirect, indirectAlpha);
#endif
    } else {
#if defined(METALLIC_LUMEN_EXPORT_DIAGNOSTICS)
        resolveUniform(params.indirectOutput)[pixel] = float4(finalDiffuse, indirectAlpha);
#endif
    }
#endif
    float4 scene = resolveUniform(params.directColor).Load(texel);
    float3 physicalScreenHistoryRgb = 0.0f;
    float4 sceneColor = composeSceneColorAndScreenHistory(scene, sceneIndirect, params.hdrPreExposure, physicalScreenHistoryRgb);
#if defined(METALLIC_LUMEN_PUBLISH_SCREEN_TRACE_HISTORY)
    if (params.publishScreenTraceHistory != 0u) {
        resolveUniform(params.screenHistoryDepth)[pixel] = params.useSceneDepth != 0u ? rawSceneDepth : sceneDepthTex.Load(texel);
        resolveUniform(params.screenHistoryColor)[pixel] = float4(clamp(physicalScreenHistoryRgb, 0.0f, 65000.0f), 0.0f);
    }
#endif
#if defined(METALLIC_LUMEN_COMPOSE_REFLECTIONS)
    sceneColor = composeLumenReflections(sceneColor, centerSurface.w, pixel, params.reflectionMaxRoughness,
        params.specular, params.bilateralReflections, params.hdrPreExposure
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        , float3(half3(finalRoughSpecular))
#endif
    );
#endif
    resolveUniform(params.color)[pixel] = sceneColor;
}

// Direct-to-History commit: copies only fixed active tiles from historyFixTemp* back into history*.
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenHistoryFixCommitMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    LumenHistoryFixParams params = getParameters<LumenHistoryFixParams>();
    const uint tileIndex = params.directDispatch != 0u ? group.x : (group.y * params.maxDispatchX + group.x);
    if (params.directDispatch == 0u && tileIndex >= resolveUniform(params.historyFixWorkCount)[0]) {
        return;
    }
    const uint2 tileCoord = unpackHistoryFixTile(resolveUniform(params.historyFixActiveTiles)[tileIndex]);
    const uint2 pixel = tileCoord * 8u + lane.xy;
    if (any(pixel >= uint2(params.width, params.height))) {
        return;
    }
    const int3 texel = int3(pixel, 0);
    resolveUniform(params.currentDiffuse)[pixel] = resolveUniform(params.tempDiffuse).Load(texel);
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    resolveUniform(params.currentRoughSpecular)[pixel] = resolveUniform(params.tempRoughSpecular).Load(texel);
#endif
#if defined(METALLIC_LUMEN_SHORT_RANGE_AO)
    resolveUniform(params.currentShortRangeAO)[pixel] = resolveUniform(params.tempShortRangeAO).Load(texel);
#endif
}
#endif
