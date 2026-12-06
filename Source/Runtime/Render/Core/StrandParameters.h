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
#ifdef __cplusplus
using StrandData = GPUBufferSpan;
using StrandRecords = GPUBufferSpan;
using StrandMaterials = GPUBufferSpan;
using StrandFrames = GPUBufferSpan;
using StrandUIntBuffer = GPUBufferSpan;
using StrandUInt4Buffer = GPUBufferSpan;
using StrandStorage = GPUResourceHandle<ResourceViewKind::StorageImage>;
using StrandCounts = StrandStorage;
using StrandSampled = GPUResourceHandle<ResourceViewKind::SampledImage>;
#else
import Material;
typealias StrandData = BufferSpan<StrandSegment>;
typealias StrandRecords = RWBufferSpan<StrandVisibilityRecord>;
typealias StrandMaterials = BufferSpan<SceneMaterialData>;
typealias StrandFrames = BufferSpan<StrandFrame>;
typealias StrandUIntBuffer = RWBufferSpan<uint>;
typealias StrandUInt4Buffer = RWBufferSpan<uint4>;
typealias StrandStorage = ResourceHandle<RWTexture2D<float4>>;
typealias StrandCounts = ResourceHandle<RWTexture2D<uint4>>;
typealias StrandSampled = ResourceHandle<Texture2D<float4>>;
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
    StrandUIntBuffer tileMeta;     // [0..T-1] counts, [T..2T-1] offsets, [2T..3T-1] cursors, [3T] total
    StrandUIntBuffer tileSegments; // compacted per-tile segment indices
    StrandUIntBuffer domDepth;     // domRes * domRes ordered-float atomic min front depth
    StrandUInt4Buffer domOpacity;  // domRes * domRes 4-layer fixed-point (1/1024) optical depth
    StrandCounts counts;
    StrandStorage color, motion;
    StrandCounts identity;
    StrandSampled opaqueColor, opaqueDepth;
    StrandUInt hasOpaqueColor, hasOpaqueDepth, overflowPolicy, shadows;
    StrandUInt hasDomInputs, shadowMode, padding0, padding1;
    StrandUInt padding2, padding3;
    STRAND_FLOAT4(light);        // xyz: direction toward key light, w: intensity
    STRAND_FLOAT4(rimLight);     // xyz: direction toward rim/back light, w: intensity
    STRAND_FLOAT4(background);   // rgb: clear color, w: unused
    STRAND_FLOAT4(groomShading); // x: multiScatter [0,1], y: rootAO [0,1], z: strandVariation [0,1], w: shadowDensity
    STRAND_FLOAT4(ambientTop);   // rgb: upper hemisphere fill, w: fill intensity
    STRAND_FLOAT4(ambientBottom);// rgb: lower hemisphere bounce, w: unused
};
#ifdef __cplusplus
inline constexpr uint64_t kStrandABI = 0x535452414e440002ull;
static_assert(sizeof(StrandSegment) == 112 && sizeof(StrandVisibilityRecord) == 16);
static_assert(sizeof(StrandCamera) == 64 && sizeof(StrandFrame) == 256);
static_assert(sizeof(StrandParameters) == 256 && offsetof(StrandParameters, light) == 160);
#endif
#undef STRAND_FLOAT4
#undef STRAND_UINT4
}
