#pragma once
#ifdef __cplusplus
#include "Runtime/Render/Core/ResourceRegistry.h"
#include <algorithm>
#include <cmath>
namespace metallic::render {
#define STRAND_FLOAT4(name)                                                                                            \
    float name[4]                                                                                                      \
    {                                                                                                                  \
    }
#define STRAND_UINT4(name)                                                                                             \
    uint32_t name[4]                                                                                                   \
    {                                                                                                                  \
    }
using StrandUInt = uint32_t;
#else
import ShaderCore;
using Metallic;
namespace Metallic {
#define STRAND_FLOAT4(name) float4 name
#define STRAND_UINT4(name) uint4 name
typealias StrandUInt = uint;
#endif
static const StrandUInt kStrandTileSize = 8u;
static const StrandUInt kStrandDomResolution = 512u;
static const StrandUInt kStrandMaxDomViews = 4u;
static const StrandUInt kStrandMaxTileEntries = 4194304u;
static const StrandUInt kStrandTileSortCap = 2048u;
static const float kStrandOpaqueDomZSpanScale = 4.0f;
static const float kStrandOpaqueDomZSpanMin = 2.0f;

struct StrandSegmentHot
{
    STRAND_FLOAT4(a);       // xyz: position A, w: radius A
    STRAND_FLOAT4(b);       // xyz: position B, w: radius B
    STRAND_FLOAT4(params);  // x: uA, y: uB, z: opacity, w: lodRank
    STRAND_UINT4(identity); // x: strandId, y: segIdx, z: materialIdx, w: unused
};
struct StrandSegmentCold
{
    STRAND_FLOAT4(normal);    // xyz: stable normal, w: unused
    STRAND_FLOAT4(previousA); // xyz: previous position A, w: unused
    STRAND_FLOAT4(previousB); // xyz: previous position B, w: unused
};
struct StrandProjectedSegment
{
    STRAND_FLOAT4(screenAB);   // xy: clipped screen pa, zw: clipped screen pb
    STRAND_FLOAT4(screenMeta); // x: maxPixelRadius, y: opacity, z: screenVis, w: domVis
    STRAND_FLOAT4(domA);       // xy: dom grid ga, z: da.z, w: radiusA
    STRAND_FLOAT4(domB);       // xy: dom grid gb, z: db.z, w: radiusB
};
struct StrandVisibilityRecord
{
    StrandUInt segment;
    StrandUInt uCoverage; // low 16: unorm16 u [0,1], high 16: fp16 coverage [0,1]
    StrandUInt hRange;    // low 16: snorm16 hMin (+32767), high 16: snorm16 hMax (+32767)
    float depth;
};
struct StrandCamera
{
    STRAND_FLOAT4(eyeNear);
    STRAND_FLOAT4(rightTan); // right vector, tan(FOV/2); negative = -orthographic half-height
    STRAND_FLOAT4(upAspect); // up vector, aspect
    STRAND_FLOAT4(forwardFar);
};
struct StrandDomView
{
    STRAND_FLOAT4(originSlab); // xyz: groom AABB center, w: DOM stratum thickness dz
    STRAND_FLOAT4(rightHalfX); // xyz: light-space right, w: half-extent X
    STRAND_FLOAT4(upHalfY);    // xyz: light-space up, w: half-extent Y
    STRAND_FLOAT4(fwdHalfZ);   // xyz: light-space forward (-L), w: half-extent Z
};
struct StrandFrame
{
    StrandCamera camera, previousCamera;
    StrandUInt width, height, capacity, segmentCount;
    float phase, previousPhase, density, amplitude;
    float previousAmplitude;
    StrandUInt historyValid, tileGridX, tileGridY;
    StrandUInt maxTileEntries, domResolution, domViewCount, hasDom;
    StrandDomView domViews[kStrandMaxDomViews];
    STRAND_FLOAT4(domViewWeights);  // normalized per-view shadow weights for Hair->Opaque cast shadows (sum = 1)
    STRAND_FLOAT4(lodParams);       // x: radiusScale (>=1), y: opacityScale, z: domScale, w: screenCoverage
    STRAND_FLOAT4(jitter);          // xy: current Halton pixel jitter, zw: previous pixel jitter
    STRAND_FLOAT4(optBoundsMinCharD);      // xyz: 3D optical context LUT boundsMin, w: characteristic diameter D_groom
    STRAND_FLOAT4(optBoundsInvExtentFlag); // xyz: 1 / (optBoundsMax - optBoundsMin), w: >0 when optical context valid
};
struct StrandSceneLight
{
    STRAND_FLOAT4(positionRange);   // xyz: world position, w: range (0 = unbounded)
    STRAND_FLOAT4(directionType);   // xyz: emitted direction, w: 0=directional, 1=point, 2=spot, 3=rect
    STRAND_FLOAT4(colorShadow);     // rgb: working-color illuminance/intensity/radiance, w: DOM shadow weight [0..1]
    STRAND_FLOAT4(spotOrHalfWidth); // spot: (cosInner, cosOuter, 0, domSlot+1); rect: (halfWidth.xyz, domSlot+1)
    STRAND_FLOAT4(halfHeight);      // rect: (halfHeight.xyz, domCastWeight)
};
#ifdef __cplusplus
using StrandHotData = GPUBufferSpan;
using StrandColdData = GPUBufferSpan;
using StrandProjectedData = GPUBufferSpan;
using StrandRecords = GPUBufferSpan;
using StrandMaterials = GPUBufferSpan;
using StrandFrames = GPUBufferSpan;
using StrandUIntBuffer = GPUBufferSpan;
using StrandReadOnlyUIntBuffer = GPUBufferSpan;
using StrandUInt4Buffer = GPUBufferSpan;
using StrandFloatBuffer = GPUBufferSpan;
using StrandFloat4Buffer = GPUBufferSpan;
using StrandSceneLightBuffer = GPUBufferSpan;
using StrandRcIndirectionBuffer = GPUResourceHandle<ResourceViewKind::RawBuffer>;
using StrandRcClipmapBuffer = GPUResourceHandle<ResourceViewKind::RawBuffer>;
using StrandNeuralWeightBuffer = GPUResourceHandle<ResourceViewKind::RawBuffer>;
using StrandStorage = GPUResourceHandle<ResourceViewKind::StorageImage>;
using StrandCounts = StrandStorage;
using StrandDepthStorage = StrandStorage;
using StrandDepthArrayStorage = StrandStorage;
using StrandArrayStorage = StrandStorage;
using StrandMotionStorage = StrandStorage;
using StrandSampled = GPUResourceHandle<ResourceViewKind::SampledImage>;
using StrandSampledArray = StrandSampled;
using StrandSampledArrayFloat = StrandSampled;
using StrandSampled3D = StrandSampled;
using StrandSampledDepth = StrandSampled;
using StrandSampledMotion = StrandSampled;
using StrandSampledUInt = StrandSampled;
using StrandSampler = GPUSamplerHandle;
#else
import Material;
import LumenRadianceCache;
typealias StrandHotData = BufferSpan<StrandSegmentHot>;
typealias StrandColdData = BufferSpan<StrandSegmentCold>;
typealias StrandProjectedData = RWBufferSpan<StrandProjectedSegment>;
typealias StrandRecords = RWBufferSpan<StrandVisibilityRecord>;
typealias StrandMaterials = BufferSpan<SceneMaterialData>;
typealias StrandFrames = BufferSpan<StrandFrame>;
typealias StrandUIntBuffer = RWBufferSpan<uint>;
typealias StrandReadOnlyUIntBuffer = BufferSpan<uint>;
typealias StrandUInt4Buffer = RWBufferSpan<uint4>;
typealias StrandFloatBuffer = RWBufferSpan<float>;
typealias StrandFloat4Buffer = BufferSpan<float4>;
typealias StrandSceneLightBuffer = BufferSpan<StrandSceneLight>;
typealias StrandRcIndirectionBuffer = ResourceHandle<StructuredBuffer<uint>>;
typealias StrandRcClipmapBuffer = ResourceHandle<StructuredBuffer<Metallic.Lumen.LumenRadianceCacheClipmap>>;
typealias StrandNeuralWeightBuffer = ResourceHandle<ByteAddressBuffer>;
typealias StrandStorage = ResourceHandle<RWTexture2D<float4>>;
typealias StrandCounts = ResourceHandle<RWTexture2D<uint4>>;
typealias StrandDepthStorage = ResourceHandle<RWTexture2D<float>>;
typealias StrandDepthArrayStorage = ResourceHandle<RWTexture2DArray<float>>;
typealias StrandArrayStorage = ResourceHandle<RWTexture2DArray<float4>>;
typealias StrandMotionStorage = ResourceHandle<RWTexture2D<float2>>;
typealias StrandSampled = ResourceHandle<Texture2D<float4>>;
typealias StrandSampledArray = ResourceHandle<Texture2DArray<float4>>;
typealias StrandSampledArrayFloat = ResourceHandle<Texture2DArray<float>>;
typealias StrandSampled3D = ResourceHandle<Texture3D<float4>>;
typealias StrandSampledDepth = ResourceHandle<Texture2D<float>>;
typealias StrandSampledMotion = ResourceHandle<Texture2D<float2>>;
typealias StrandSampledUInt = ResourceHandle<Texture2D<uint4>>;
typealias StrandSampler = SamplerHandle;
#endif
#ifdef __cplusplus
struct alignas(16) StrandTemporalResolveParams
#else
struct StrandTemporalResolveParams
#endif
{
    StrandSampled baseColor;
    StrandSampled fringeColor;
    StrandSampledDepth depth;
    StrandSampledMotion motionVectors;
    StrandSampled historyColor;
    StrandSampled historyFringe;
    StrandSampled strandMotion;
    StrandSampled transparentLayer;
    StrandSampledDepth transparentDepth;
    StrandSampledDepth strandDepth;
    StrandSampler linearSampler;
    StrandStorage outColor;
    StrandStorage outHistory;
    StrandStorage outHistoryFringe;
    StrandUInt width, height, historyValid, temporalAA;
    StrandUInt hasFringe, hasDepth, hasMotion, hasStrandMotion;
    StrandUInt fringeUpscale, hasTransparent, hasTransparentDepth, hasStrandDepth;
    StrandSampledDepth opaqueDepth;
    StrandUInt hasOpaqueDepth;
    STRAND_FLOAT4(params); // x: blendAlpha, y: varianceGamma, z: motionWeight, w: fringeStrength
    STRAND_FLOAT4(transparentUvParams); // xy: jitter in transparent-layer pixels, zw: invTransparentSize
    StrandSampledUInt strandIdentity;
    StrandSampledUInt historyIdentity;
    StrandCounts outHistoryIdentity;
    StrandUInt hasStrandIdentity; // bit 0: current identity bound, bit 1: previous identity history valid
    float hdrPreExposure;
    float prevToCurrExposureScale;
    StrandUInt preExposedHdr;
    StrandUInt preExpPad0;
};
#ifdef __cplusplus
struct alignas(16) StrandOpaqueDepthParams
#else
struct StrandOpaqueDepthParams
#endif
{
    StrandFloat4Buffer vertices;       // Device-resident local-space positions (uploaded once per scene)
    StrandUInt firstVertex;
    StrandReadOnlyUIntBuffer indices;  // Device-resident uint32 indices (uploaded once per scene)
    StrandUInt firstIndex;
    StrandUInt indexCount;
    StrandUInt useIndices;
    StrandUInt pad0;
    StrandUInt pad1;
    STRAND_FLOAT4(clipRow0);     // Combined (DOM View Ortho * Instance WorldMatrix) row 0 -> NDC X [-1, 1]
    STRAND_FLOAT4(clipRow1);     // Combined (DOM View Ortho * Instance WorldMatrix) row 1 -> NDC Y [-1, 1]
    STRAND_FLOAT4(clipRow2);     // Combined (DOM View Ortho * Instance WorldMatrix) row 2 -> NDC Z [0, 1]
};
#ifdef __cplusplus
struct alignas(16) StrandDomResolveParams
#else
struct StrandDomResolveParams
#endif
{
    StrandUIntBuffer domDepth;
    StrandUInt4Buffer domOpacity;
    StrandFrames frame;
    StrandDepthArrayStorage outDomDepthTex;
    StrandArrayStorage outDomOpacityTex;
    StrandUInt domViewCount;
};
#ifdef __cplusplus
struct alignas(16) StrandParameters
#else
struct StrandParameters
#endif
{
    StrandHotData segmentsHot;
    StrandColdData segmentsCold;
    StrandProjectedData projectedSegments;
    StrandRecords records;
    StrandMaterials materials;
    StrandFrames frame;
    StrandUIntBuffer tileMeta;          // [0..T-1] counts, [T..2T-1] offsets, [2T..3T-1] cursors, [3T] total, [3T+1..] blockSums
    StrandUIntBuffer tileSegments;      // compacted per-tile segment indices
    StrandUIntBuffer domDepth;          // domViewCount * domRes * domRes ordered-float atomic min front depth
    StrandUInt4Buffer domOpacity;       // domViewCount * domRes * domRes 4-layer fixed-point (1/1024) optical depth
    StrandFloatBuffer opaqueHiZ;        // 6-level conservative max linear view-Z pyramid (4x4..128x128 blocks)
    StrandUIntBuffer indirectArgs;      // Visibility: [0..2] sort, [3..5] activeVis, [6..8] emptyVis; Lighting: [0..2] active, [3..5] bg
    StrandUIntBuffer tileList;          // Visibility: 3*T (sort, activeVis, emptyVis); Lighting: 3*tile8Total packed tiles
    StrandFloat4Buffer envIrradianceSH; // 9x float4 L2 cosine-convolved RGB irradiance SH
    StrandFloat4Buffer envPrefiltered;  // 8x 256x128 GGX-prefiltered lat-long specular layers
    StrandSceneLightBuffer sceneLights; // real-time scene lights (celestial/point/spot/rect)
    StrandCounts counts;
    StrandStorage color, motion;
    StrandCounts identity;
    StrandStorage baseColor, fringeColor;         // Core (opaque+dense hair) HDR & premultiplied flyaway fringe
    StrandDepthStorage primaryDepth;              // Standard [0,1] hardware depth (DLSS-SR / TAA contract)
    StrandMotionStorage motionVectors;            // Unjittered current-to-previous UV motion (DLSS-SR / TAA contract)
    StrandSampled opaqueColor, opaqueDepth, opaqueDomDepth; // opaqueDomDepth: 1024x1024 2x2 D32Sfloat hardware shadow atlas
    StrandSampledMotion opaqueMotion;             // Optional Deferred.motionVectors (RG16Sfloat UV motion)
    StrandSampled envRadiance;                    // full-res HDRI equirectangular radiance texture
    StrandSampler envSampler;                     // linear repeat-U / clamp-V sampler for HDRI
    StrandSampledArray envPrefilteredTex;         // Optional hardware-filterable 8-layer 256x128 GGX Texture2DArray
    StrandSampler envPrefilteredSampler;          // linear repeat-U / clamp-V sampler for envPrefilteredTex
    StrandSampler opaqueDomSampler;               // nearest clamp-to-edge sampler for opaqueDomDepth GatherRed PCF
    StrandUInt hasEnvPrefilteredTex;              // 1 when envPrefilteredTex is bound (replaces manual 4-tap buffer loads)
    StrandSampledArrayFloat domDepthTex;          // Optional hardware-filterable R32F DOM front-depth Texture2DArray
    StrandSampledArray domOpacityTex;             // Optional hardware-filterable RGBA16F DOM 4-stratum opacity Texture2DArray
    StrandSampler domLinearSampler;               // linear clamp-to-edge sampler for domDepthTex GatherRed & domOpacityTex SampleLevel
    StrandUInt hasDomTex;                         // 1 when domDepthTex/domOpacityTex are bound
    StrandSampled3D lumenGiAmbient, lumenGiDirectional; // Optional LumenTranslucencyVolume SH1 3D GI textures
    StrandSampler lumenGiSampler;                 // linear clamp-to-edge sampler for Lumen Volume & RadianceCache
    StrandUInt hasLumenGi;                        // 1 when LumenTranslucencyVolume inputs are bound (replaces global HDRI IBL)
    StrandRcIndirectionBuffer lumenRcIndirection; // Optional LumenRadianceCache clipmap cell-to-probe indirection buffer
    StrandRcClipmapBuffer lumenRcClipmaps;        // Optional LumenRadianceCache clipmap geometry & atlas descriptors
    StrandSampled lumenRcRadiance;                // Optional LumenRadianceCache bordered octahedral radiance atlas
    StrandUInt hasLumenRc;                        // 1 when LumenRadianceCache inputs are bound (Phase L2, falls back to Volume)
    StrandStorage frontPosition;                  // Optional front-most strand world position (w=1 valid) for Lumen probe marking
    StrandDepthStorage strandDepth;               // Optional reversed-Z dense strand depth for LumenScreenTrace HZB
    StrandDepthStorage screenHistoryDepth;        // Optional LumenScreenTrace composited reversed-Z history depth
    StrandStorage screenHistoryColor;             // Optional LumenScreenTrace composited scene-linear HDR history color
    StrandUInt exportFrontPosition, exportStrandDepth, publishScreenTraceHistory, preExposedHdr;
    StrandUInt hasOpaqueColor, hasOpaqueDepth, opaqueDepthMode, overflowPolicy;
    StrandUInt shadows, hasDomInputs, shadowMode, hasEnvIBL;
    StrandUInt hasEnvRadiance, envBackground, sceneLightCount, useSceneLights;
    StrandUInt hasOpaqueDom, bcsdfMode, hasOpaqueHiZ, hasOpaqueMotion; // bcsdfMode: 0=adaptive, 1=chiang, 2=farField
    StrandUInt exportTemporalLayers;
    float hdrPreExposure;
    StrandUInt materialCount, domPad0, domPad1, domPad2;
    STRAND_FLOAT4(light);               // xyz: direction toward key light, w: intensity
    STRAND_FLOAT4(rimLight);            // xyz: direction toward rim/back light, w: intensity
    STRAND_FLOAT4(background);          // rgb: fallback clear color, w: unused
    STRAND_FLOAT4(groomShading);        // x: multiScatter [0,1], y: rootAO [0,1], z: strandVariation [0,1], w: shadowDensity
    STRAND_FLOAT4(ambientTop);          // rgb: upper hemisphere fill (when IBL disabled), w: fill intensity
    STRAND_FLOAT4(ambientBottom);       // rgb: lower hemisphere bounce (when IBL disabled), w: unused
    STRAND_FLOAT4(envParams);           // x: intensity, y: rotationRadians, z: specularScale, w: transmissionScale
    STRAND_FLOAT4(envScatterParams);    // x: multiScatterScale, y: sceneLightScale, zw: reserved
    STRAND_FLOAT4(contactShadowParams); // x: opaqueHeadShadow, y: hairOnOpaqueShadow, z: scalpContactAO, w: opaqueShadowBias
    STRAND_FLOAT4(opaqueShadowTint);    // rgb: hair->opaque shadow tint multiplier, w: ambient floor [0..0.9]
    STRAND_FLOAT4(temporalLayerParams); // x: coreOpacityThreshold, y: coreTransitionBand, zw: reserved
    STRAND_FLOAT4(lumenGiGridZ);        // LumenTranslucencyVolume log-depth mapping (B, O, S, activeSlices)
    STRAND_FLOAT4(lumenGiParams);       // x: textureDepth, y: lumenGiIntensity, z: strandDepthOpacityThreshold, w: reserved
    StrandSampled3D opticalContextLut;  // Optional 48^3 RGBA16F Lebedev-14 (tauUp, tauDown, tauAvg, macroSkyVis)
    StrandSampler opticalContextSampler;// Linear clamp-to-edge sampler for opticalContextLut
    StrandNeuralWeightBuffer neuralWeightBuffer; // Optional FP16 MLP weights (Portable or CoopVec InferencingOptimal)
    StrandUInt hasOpticalContext;       // 1 when opticalContextLut is bound and valid
    StrandUInt neuralMode;              // 0: DualScattering, 1: NeuralMS, 2: SplitCompare (Dual | Neural)
    StrandUInt neuralLayerStrategy;     // 0: Cached (8mm/tangent), 1: AllLayers, 2: FrontLayerOnly
    StrandUInt neuralDebugView;         // 0: None, 1: TauLight, 2: TauNear, 3: TauAvg, 4: PhiMs, 5: PsiEnv, 6: DiffHeatmap, 7: SignedBack, 8: LssShadow
    StrandUInt neuralFlags;             // bit0:weights, bit1:coopVec, bit2:fullGamut, bit3:rimNeural, bits4..7:schema(2|3|4), bit8:volMask, bit9:lssShadow, bit10:lssAuxRim, bit11:lssAuxSun, bit12:hdriPeakSplit
    STRAND_UINT4(neuralWeightOffsets0); // layers 0..3 weight byte offsets
    STRAND_UINT4(neuralWeightOffsets1); // layers 4..7 weight byte offsets
    STRAND_UINT4(neuralBiasOffsets0);   // layers 0..3 bias byte offsets
    STRAND_UINT4(neuralBiasOffsets1);   // layers 4..7 bias byte offsets
    STRAND_FLOAT4(neuralDecodeParams);  // x: logitMin (-10), y: logitMax (6), z: expShift (3), w: whiteFurnaceCap (1.05)
    STRAND_FLOAT4(neuralParams);        // x: splitPos [0..1], y: domTauScale, z: contextDensityScale, w: diffGain
    StrandSampled3D opticalVolumeMask;  // Optional 48^3 RGBA16F (.r=smoothed localSigmaT [m^-1], .g=headSolidMask [0|1])
    StrandSampledArray lssKeyTex;       // Optional P1-4B filtered LSS Key RGBA8_UNORM array (L0=frontHair, L1=deepHair, L2=opaqueVis)
    StrandSampledArray lssAuxTex;       // Optional P1-4B filtered LSS Aux RGBA8_UNORM array (L0=hairRim, L1=hairExtraSun)
    StrandUInt lssShadowMeta;           // bits[0..7]=auxLayers, bits[8..15]=filterMode, bits[16..23]=lssActiveLayers
    STRAND_FLOAT4(hdriSunDirPeak);      // xyz: rotated dominant HDRI peak dir, w: hasSunPeak (0|1)
    STRAND_FLOAT4(hdriSunIrradianceCap);// xyz: extracted excess E_sun (W/m^2, scaled by envIntensity), w: hdriPeakCap
};
#ifdef __cplusplus
inline constexpr uint64_t kStrandABI = 0x535452414e440017ull;
inline constexpr uint64_t kStrandDomResolveABI = 0x535452414e445201ull;
inline constexpr uint64_t kStrandOpaqueDepthABI = 0x535452414e444401ull;
inline constexpr uint64_t kStrandTemporalResolveABI = 0x535452414e445407ull;
inline constexpr uint32_t kStrandOctNormalValidBit = 0x80000000u;
inline uint32_t packStrandOctNormal(float nx, float ny, float nz) noexcept
{
    const float invL1 = 1.0f / (std::abs(nx) + std::abs(ny) + std::abs(nz) + 1e-8f);
    float px = nx * invL1;
    float py = ny * invL1;
    if (nz < 0.0f) {
        const float ox = (1.0f - std::abs(py)) * (px >= 0.0f ? 1.0f : -1.0f);
        const float oy = (1.0f - std::abs(px)) * (py >= 0.0f ? 1.0f : -1.0f);
        px = ox;
        py = oy;
    }
    const float ux = std::clamp(px * 0.5f + 0.5f, 0.0f, 1.0f);
    const float uy = std::clamp(py * 0.5f + 0.5f, 0.0f, 1.0f);
    const uint32_t qx = static_cast<uint32_t>(ux * 32767.0f + 0.5f) & 0x7FFFu;
    const uint32_t qy = static_cast<uint32_t>(uy * 32767.0f + 0.5f) & 0x7FFFu;
    return kStrandOctNormalValidBit | qx | (qy << 15u);
}

inline constexpr uint64_t kStrandSegmentTotalStride = sizeof(StrandSegmentHot) + sizeof(StrandSegmentCold);
static_assert(sizeof(StrandSegmentHot) == 64 && sizeof(StrandSegmentCold) == 48 && kStrandSegmentTotalStride == 112);
static_assert(sizeof(StrandProjectedSegment) == 64 && sizeof(StrandVisibilityRecord) == 16);
static_assert(sizeof(StrandCamera) == 64 && sizeof(StrandDomView) == 64 && sizeof(StrandFrame) == 528);
static_assert(sizeof(StrandSceneLight) == 80);
static_assert(sizeof(StrandOpaqueDepthParams) == 96 && offsetof(StrandOpaqueDepthParams, clipRow0) == 48);
static_assert(sizeof(StrandTemporalResolveParams) == 176 && offsetof(StrandTemporalResolveParams, params) == 112 &&
              offsetof(StrandTemporalResolveParams, strandIdentity) == 144 &&
              offsetof(StrandTemporalResolveParams, hdrPreExposure) == 160);
static_assert(sizeof(StrandDomResolveParams) == 48);
static_assert(sizeof(StrandParameters) == 816 && offsetof(StrandParameters, light) == 432 &&
              offsetof(StrandParameters, opticalContextLut) == 640 &&
              offsetof(StrandParameters, neuralWeightOffsets0) == 672 &&
              offsetof(StrandParameters, opticalVolumeMask) == 768 &&
              offsetof(StrandParameters, hdriSunDirPeak) == 784);
#else
// A DOM view can shadow only the part of the receiver lit from that direction.
float strandOpaqueShadowWeight(float lightWeight, float NoL)
{
    return lightWeight * smoothstep(0.0, 0.35, NoL);
}

static const uint kStrandOctNormalValidBit = 0x80000000u;
uint packStrandOctNormal(float3 n)
{
    float invL1 = 1.0 / (abs(n.x) + abs(n.y) + abs(n.z) + 1e-8);
    float2 p = n.xy * invL1;
    if (n.z < 0.0) {
        p = (1.0 - abs(p.yx)) * float2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
    }
    uint qx = uint(round(saturate(p.x * 0.5 + 0.5) * 32767.0)) & 0x7FFFu;
    uint qy = uint(round(saturate(p.y * 0.5 + 0.5) * 32767.0)) & 0x7FFFu;
    return kStrandOctNormalValidBit | qx | (qy << 15u);
}

float3 unpackStrandOctNormal(uint packed)
{
    float2 f = float2(float(packed & 0x7FFFu), float((packed >> 15u) & 0x7FFFu)) * (2.0 / 32767.0) - 1.0;
    float3 n = float3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    float t = saturate(-n.z);
    n.x += (n.x >= 0.0) ? -t : t;
    n.y += (n.y >= 0.0) ? -t : t;
    float len2 = dot(n, n);
    return len2 > 1e-12 ? (n * rsqrt(len2)) : float3(0.0, 0.0, 1.0);
}
#endif
#undef STRAND_FLOAT4
#undef STRAND_UINT4
}
