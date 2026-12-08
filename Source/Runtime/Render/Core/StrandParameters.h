#pragma once
#ifdef __cplusplus
#include "Runtime/Render/Core/ResourceRegistry.h"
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
using StrandStorage = GPUResourceHandle<ResourceViewKind::StorageImage>;
using StrandCounts = StrandStorage;
using StrandSampled = GPUResourceHandle<ResourceViewKind::SampledImage>;
using StrandSampler = GPUSamplerHandle;
#else
import Material;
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
typealias StrandStorage = ResourceHandle<RWTexture2D<float4>>;
typealias StrandCounts = ResourceHandle<RWTexture2D<uint4>>;
typealias StrandSampled = ResourceHandle<Texture2D<float4>>;
typealias StrandSampler = SamplerHandle;
#endif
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
    StrandSampled opaqueColor, opaqueDepth, opaqueDomDepth; // opaqueDomDepth: 1024x1024 2x2 D32Sfloat hardware shadow atlas
    StrandSampled envRadiance;          // full-res HDRI equirectangular radiance texture
    StrandSampler envSampler;           // linear repeat-U / clamp-V sampler for HDRI
    StrandUInt hasOpaqueColor, hasOpaqueDepth, opaqueDepthMode, overflowPolicy;
    StrandUInt shadows, hasDomInputs, shadowMode, hasEnvIBL;
    StrandUInt hasEnvRadiance, envBackground, sceneLightCount, useSceneLights;
    StrandUInt hasOpaqueDom, bcsdfMode, hasOpaqueHiZ; // bcsdfMode: 0=adaptive, 1=chiang, 2=farField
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
};
#ifdef __cplusplus
inline constexpr uint64_t kStrandABI = 0x535452414e44000eull;
inline constexpr uint64_t kStrandOpaqueDepthABI = 0x535452414e444401ull;
inline constexpr uint64_t kStrandSegmentTotalStride = sizeof(StrandSegmentHot) + sizeof(StrandSegmentCold);
static_assert(sizeof(StrandSegmentHot) == 64 && sizeof(StrandSegmentCold) == 48 && kStrandSegmentTotalStride == 112);
static_assert(sizeof(StrandProjectedSegment) == 64 && sizeof(StrandVisibilityRecord) == 16);
static_assert(sizeof(StrandCamera) == 64 && sizeof(StrandDomView) == 64 && sizeof(StrandFrame) == 480);
static_assert(sizeof(StrandSceneLight) == 80);
static_assert(sizeof(StrandOpaqueDepthParams) == 96 && offsetof(StrandOpaqueDepthParams, clipRow0) == 48);
static_assert(sizeof(StrandParameters) == 448 && offsetof(StrandParameters, light) == 288);
#endif
#undef STRAND_FLOAT4
#undef STRAND_UINT4
}
