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
static const StrandUInt kStrandTileSize = 16u;
static const StrandUInt kStrandDomResolution = 512u;
static const StrandUInt kStrandMaxTileEntries = 4194304u;
static const StrandUInt kStrandTileSortCap = 2048u;

struct StrandSegment
{
    STRAND_FLOAT4(a);
    STRAND_FLOAT4(b); // xyz position, radius
    STRAND_FLOAT4(previousA);
    STRAND_FLOAT4(previousB);
    STRAND_FLOAT4(normalU); // stable normal, root-to-tip parameter at a
    STRAND_FLOAT4(shape);   // parameter at b, opacity, stable LOD rank, unused
    STRAND_UINT4(identity); // strand, original segment, material, unused
};
struct StrandVisibilityRecord
{
    StrandUInt segment;
    float u, coverage, depth;
};
struct StrandCamera
{
    STRAND_FLOAT4(eyeNear);
    STRAND_FLOAT4(rightTan); // right vector, tan(FOV/2); negative = -orthographic half-height
    STRAND_FLOAT4(upAspect); // up vector, aspect
    STRAND_FLOAT4(forwardFar);
};
struct StrandFrame
{
    StrandCamera camera, previousCamera;
    StrandUInt width, height, capacity, segmentCount;
    float phase, previousPhase, density, amplitude;
    float previousAmplitude;
    StrandUInt historyValid, tileGridX, tileGridY;
    StrandUInt maxTileEntries, domResolution, shadowMode, hasDom;
    STRAND_FLOAT4(lightOriginSlab); // xyz: groom AABB center, w: DOM stratum thickness dz
    STRAND_FLOAT4(lightRightHalfX); // xyz: light-space right, w: half-extent X
    STRAND_FLOAT4(lightUpHalfY);    // xyz: light-space up, w: half-extent Y
    STRAND_FLOAT4(lightFwdHalfZ);   // xyz: light-space forward (-L), w: half-extent Z
};
struct StrandSceneLight
{
    STRAND_FLOAT4(positionRange);   // xyz: world position, w: range (0 = unbounded)
    STRAND_FLOAT4(directionType);   // xyz: emitted direction, w: 0=directional, 1=point, 2=spot, 3=rect
    STRAND_FLOAT4(colorShadow);     // rgb: working-color illuminance/intensity/radiance, w: DOM shadow weight [0..1]
    STRAND_FLOAT4(spotOrHalfWidth); // spot: (cosInner, cosOuter, 0, 0); rect: (halfWidth.xyz, 0)
    STRAND_FLOAT4(halfHeight);      // rect: (halfHeight.xyz, 0)
};
#ifdef __cplusplus
using StrandData = GPUBufferSpan;
using StrandRecords = GPUBufferSpan;
using StrandMaterials = GPUBufferSpan;
using StrandFrames = GPUBufferSpan;
using StrandUIntBuffer = GPUBufferSpan;
using StrandUInt4Buffer = GPUBufferSpan;
using StrandFloat4Buffer = GPUBufferSpan;
using StrandSceneLightBuffer = GPUBufferSpan;
using StrandStorage = GPUResourceHandle<ResourceViewKind::StorageImage>;
using StrandCounts = StrandStorage;
using StrandSampled = GPUResourceHandle<ResourceViewKind::SampledImage>;
using StrandSampler = GPUSamplerHandle;
#else
import Material;
typealias StrandData = BufferSpan<StrandSegment>;
typealias StrandRecords = RWBufferSpan<StrandVisibilityRecord>;
typealias StrandMaterials = BufferSpan<SceneMaterialData>;
typealias StrandFrames = BufferSpan<StrandFrame>;
typealias StrandUIntBuffer = RWBufferSpan<uint>;
typealias StrandUInt4Buffer = RWBufferSpan<uint4>;
typealias StrandFloat4Buffer = BufferSpan<float4>;
typealias StrandSceneLightBuffer = BufferSpan<StrandSceneLight>;
typealias StrandStorage = ResourceHandle<RWTexture2D<float4>>;
typealias StrandCounts = ResourceHandle<RWTexture2D<uint4>>;
typealias StrandSampled = ResourceHandle<Texture2D<float4>>;
typealias StrandSampler = SamplerHandle;
#endif
#ifdef __cplusplus
struct alignas(16) StrandParameters
#else
struct StrandParameters
#endif
{
    StrandData segments;
    StrandRecords records;
    StrandMaterials materials;
    StrandFrames frame;
    StrandUIntBuffer tileMeta;          // [0..T-1] counts, [T..2T-1] offsets, [2T..3T-1] cursors, [3T] total
    StrandUIntBuffer tileSegments;      // compacted per-tile segment indices
    StrandUIntBuffer domDepth;          // domRes * domRes ordered-float atomic min front depth
    StrandUInt4Buffer domOpacity;       // domRes * domRes 4-layer fixed-point (1/1024) optical depth
    StrandUIntBuffer opaqueDomDepth;    // domRes * domRes ordered-float atomic min depth of opaque scene meshes
    StrandFloat4Buffer opaqueTris;      // 3x float4 per opaque scene triangle (world space) for shadow rasterization
    StrandFloat4Buffer envIrradianceSH; // 9x float4 L2 cosine-convolved RGB irradiance SH
    StrandFloat4Buffer envPrefiltered;  // 8x 256x128 GGX-prefiltered lat-long specular layers
    StrandSceneLightBuffer sceneLights; // real-time scene lights (celestial/point/spot/rect)
    StrandCounts counts;
    StrandStorage color, motion;
    StrandCounts identity;
    StrandSampled opaqueColor, opaqueDepth;
    StrandSampled envRadiance;          // full-res HDRI equirectangular radiance texture
    StrandSampler envSampler;           // linear repeat-U / clamp-V sampler for HDRI
    StrandUInt hasOpaqueColor, hasOpaqueDepth, opaqueDepthMode, overflowPolicy;
    StrandUInt shadows, hasDomInputs, shadowMode, hasEnvIBL;
    StrandUInt hasEnvRadiance, envBackground, sceneLightCount, useSceneLights;
    StrandUInt hasOpaqueDom, opaqueTriCount, padding0, padding1;
    StrandUInt padding2;
    STRAND_FLOAT4(light);               // xyz: direction toward key light, w: intensity
    STRAND_FLOAT4(rimLight);            // xyz: direction toward rim/back light, w: intensity
    STRAND_FLOAT4(background);          // rgb: fallback clear color, w: unused
    STRAND_FLOAT4(groomShading);        // x: multiScatter [0,1], y: rootAO [0,1], z: strandVariation [0,1], w: shadowDensity
    STRAND_FLOAT4(ambientTop);          // rgb: upper hemisphere fill (when IBL disabled), w: fill intensity
    STRAND_FLOAT4(ambientBottom);       // rgb: lower hemisphere bounce (when IBL disabled), w: unused
    STRAND_FLOAT4(envParams);           // x: intensity, y: rotationRadians, z: specularScale, w: transmissionScale
    STRAND_FLOAT4(envScatterParams);    // x: multiScatterScale, y: sceneLightScale, zw: reserved
    STRAND_FLOAT4(contactShadowParams); // x: opaqueHeadShadow, y: hairOnOpaqueShadow, z: scalpContactAO, w: opaqueShadowBias
};
#ifdef __cplusplus
inline constexpr uint64_t kStrandABI = 0x535452414e440005ull;
static_assert(sizeof(StrandSegment) == 112 && sizeof(StrandVisibilityRecord) == 16);
static_assert(sizeof(StrandCamera) == 64 && sizeof(StrandFrame) == 256);
static_assert(sizeof(StrandSceneLight) == 80);
static_assert(sizeof(StrandParameters) == 400 && offsetof(StrandParameters, light) == 256);
#endif
#undef STRAND_FLOAT4
#undef STRAND_UINT4
}
