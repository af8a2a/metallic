#ifndef METALLIC_STREAM_VOXEL_INTEROP
#define METALLIC_STREAM_VOXEL_INTEROP

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
namespace metallic::render {
#define METALLIC_STREAM_VOXEL_PUBLIC
#else
#define METALLIC_STREAM_VOXEL_PUBLIC public
#endif

// VisibilityBuffer 32-bit ID encoding for Nanite Voxel hits:
//   Normal triangle visibilityId: ((recordIndex + 1) << 7) | (triIdx & 0x7f)   (bit 31 == 0)
//   Nanite Voxel visibilityId:    0x80000000u | (((vbIdx + 1) & 0x00ffffffu) << 7) | (voxelLocalIdx & 0x3f)
// Unpacking with unpackVisibilityId() yields:
//   recordIndex   = 0x01000000u | (vbIdx & 0x00ffffffu)
//   triangleIndex = voxelLocalIdx (0..63 inside the 4x4x4 Brick)
#define METALLIC_STREAM_VOXEL_VISIBILITY_BIT 0x80000000u
#define METALLIC_STREAM_VOXEL_RECORD_FLAG    0x01000000u
#define METALLIC_STREAM_VOXEL_RECORD_MASK    0x00ffffffu
#define METALLIC_STREAM_VOXEL_INVALID_INDEX  0xffffffffu

// StreamVoxelInstance::flags
#define METALLIC_STREAM_VOXEL_INST_FLAG_VISIBLE       (1u << 0u)
#define METALLIC_STREAM_VOXEL_INST_FLAG_ASSEMBLY_PROXY (1u << 1u)

// StreamVoxelCluster::flags
#define METALLIC_STREAM_VOXEL_CLUSTER_FLAG_HAS_UV_DENSITY     (1u << 0u)
#define METALLIC_STREAM_VOXEL_CLUSTER_FLAG_BRICK_MAT_OVERRIDE (1u << 1u)

// StreamVoxelBrick::packedStartPos1 bit 31: set when first voxel overrides cluster.materialIndex
// (valid iff cluster.flags has METALLIC_STREAM_VOXEL_CLUSTER_FLAG_BRICK_MAT_OVERRIDE).
#define METALLIC_STREAM_VOXEL_BRICK_FLAG_MAT_OVERRIDE 0x80000000u

// StreamVoxelAttribute::packedMeta flags (bits [0..15]=coverage u16, [16..23]=flags, [24..31]=coherence u8)
#define METALLIC_STREAM_VOXEL_ATTR_FLAG_DOUBLE_SIDED (1u << 16u)

// StreamVoxelVisibleBrick::voxelInstanceIndex bit 31 selects dynamic Assembly proxy array
// instead of the static/explicit StreamVoxelRuntime instance buffer.
// Bit 30 (VSM only) selects StreamAssemblyInstance[] directly for full-scene Assembly Voxel shadows.
#define METALLIC_STREAM_VOXEL_DYNAMIC_INST_BIT  0x80000000u
#define METALLIC_STREAM_VOXEL_ASSEMBLY_INST_BIT 0x40000000u

// TLAS 24-bit instanceCustomIndex encoding for Nanite Voxel Procedural AABB BLAS instances:
//   Bit 23 (0x00800000u): reserved for Groom Curve BLAS (kGroomRayInstanceIdBit)
//   Bit 22 (0x00400000u): Nanite Voxel Procedural AABB BLAS instance
//   Bit 21 (0x00200000u): 0 = static StreamVoxelInstance[], 1 = dynamic Assembly proxy StreamVoxelInstance[]
//   Bits [0..20]:         voxelInstanceIndex (up to 2,097,151 instances per bank)
#define METALLIC_STREAM_VOXEL_RAY_INSTANCE_BIT 0x00400000u
#define METALLIC_STREAM_VOXEL_RAY_DYNAMIC_BIT  0x00200000u
#define METALLIC_STREAM_VOXEL_RAY_INDEX_MASK   0x001fffffu

// 20 B UE6-aligned 4x4x4 64-bit Occupancy Brick (mirrors NaniteDataDecode.ush::FBrick).
// Bit index within 4x4x4: bit = x + y * 4 + z * 16 (0..63).
// reverseBrickBits stores bit (63 - bit) so UE6 MSB single-shift test works identically.
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelBrick
{
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reverseBrickBitsLo;      // bits 0..31 of reversed 64-bit occupancy
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reverseBrickBitsHi;      // bits 32..63 of reversed 64-bit occupancy
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t packedBrickMaxStartPos0; // [0..1] maxX-1, [2..3] maxY-1, [4..5] maxZ-1, [6..24] startX (s19), [25..31] startY lo7
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t packedStartPos1;         // [0..11] startY hi12, [12..30] startZ (s19), [31] reserved
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t packedVertOffsetBone;    // [0..15] local attr offset, [16..31] boneIndex
};

// 48 B descriptor of one Nanite Voxel Cluster (collection of 4x4x4 Bricks).
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelCluster
{
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t brickOffset;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t brickCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t attrBaseOffset;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t materialIndex;
    METALLIC_STREAM_VOXEL_PUBLIC float boundsCenterX;
    METALLIC_STREAM_VOXEL_PUBLIC float boundsCenterY;
    METALLIC_STREAM_VOXEL_PUBLIC float boundsCenterZ;
    METALLIC_STREAM_VOXEL_PUBLIC float boundsRadius;
    METALLIC_STREAM_VOXEL_PUBLIC float voxelSize;
    METALLIC_STREAM_VOXEL_PUBLIC float occupancy; // [0..1] for UE6 coverage preservation
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t flags;  // bit 0 = METALLIC_STREAM_VOXEL_CLUSTER_FLAG_HAS_UV_DENSITY
    METALLIC_STREAM_VOXEL_PUBLIC float uvDensityLodConstant; // Local-space area-weighted 0.5 * log2(uvArea / localTriArea)
};

// 16 B compact per-occupied-voxel shading attribute (indexed via PrefixSum64).
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelAttribute
{
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t packedNormal;   // Octahedral snorm16x2
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t packedUV;       // f16x2
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t materialIndex;  // METALLIC_STREAM_VOXEL_INVALID_INDEX = inherit
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t packedMeta;     // [0..15] coverage u16, [16] doubleSided flag, [24..31] coherence u8
};

// 144 B placed Nanite Voxel instance (curr/prev column-basis world matrices for exact MV).
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelInstance
{
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t clusterIndex;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t materialOverrideIndex; // METALLIC_STREAM_VOXEL_INVALID_INDEX = cluster/voxel default
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t flags;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved0;
    METALLIC_STREAM_VOXEL_PUBLIC float currWorld0[4];
    METALLIC_STREAM_VOXEL_PUBLIC float currWorld1[4];
    METALLIC_STREAM_VOXEL_PUBLIC float currWorld2[4];
    METALLIC_STREAM_VOXEL_PUBLIC float currWorld3[4];
    METALLIC_STREAM_VOXEL_PUBLIC float prevWorld0[4];
    METALLIC_STREAM_VOXEL_PUBLIC float prevWorld1[4];
    METALLIC_STREAM_VOXEL_PUBLIC float prevWorld2[4];
    METALLIC_STREAM_VOXEL_PUBLIC float prevWorld3[4];
};

// 16 B visible brick record referenced by VisibilityBuffer voxel IDs.
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelVisibleBrick
{
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t voxelInstanceIndex; // Bit 31 set => dynamic Assembly voxel proxy array
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t brickIndex;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t clusterIndex;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t materialIndex;
};

// 64 B (1 cacheline) compact per-visible-instance ray basis shared by Pass 2a/2b.
// Perspective: baseVec0=(eyeLocal.xyz, bias), baseVec1=(rdOrigin.xyz, revZScale),
//              dRayDx=(dRdDx.xyz, revZBias), dRayDy=(dRdDy.xyz, zNear).
// Ortho:       baseVec0=(fwdLocal.xyz, bias), baseVec1=(roOrigin.xyz, revZScale),
//              dRayDx=(dRoDx.xyz, revZBias), dRayDy=(dRoDy.xyz, zNear).
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelVisibleInstance
{
    METALLIC_STREAM_VOXEL_PUBLIC float baseVec0[4];
    METALLIC_STREAM_VOXEL_PUBLIC float baseVec1[4];
    METALLIC_STREAM_VOXEL_PUBLIC float dRayDx[4];
    METALLIC_STREAM_VOXEL_PUBLIC float dRayDy[4];
};

// 16 B flat Pass 1 -> Pass 2a item for 1x1 single-pixel bricks.
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelBin1x1Item
{
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t vbIndexAndFlags; // [0..23] vbIdx, [31] useSoftEdge
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t visInstIndex;    // index into StreamVoxelVisibleInstance[]
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t packedPixel;     // [0..15] px, [16..31] py
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t maxCornerKey;    // reverse-Z Early-Z key
};

// 16 B flat Pass 1 -> Pass 2b item for multi-pixel bricks (1..32 x 1..32 rect).
// Sequential vbIdx layout keeps visibleBricks[] lookup L2-coalesced while halving binMulti bandwidth.
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelBinMultiItem
{
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t vbIndexRectWFlags; // [0..23] vbIdx, [24..28] rectW-1, [31] useSoftEdge
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t visInstRectH;      // [0..23] visInstIdx, [24..28] rectH-1
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t packedMinPixel;    // [0..15] minPx.x, [16..31] minPx.y
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t maxCornerKey;      // reverse-Z Early-Z key
};

// 32 B GPU rasterization telemetry & dynamic Assembly proxy counter.
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelRasterStats
{
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t visibleInstances;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t visibleBricks;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t rasterizedPixels;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t ddaHits;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t assemblyVoxelProxies;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t overflowBricks;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved0;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved1;
};

// 116 B push-constant packet for StreamVoxelRaster.slang (fits within 128 B limit).
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelRasterPush
{
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t clustersBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t bricksBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t attributesBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t instancesBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t dynamicInstancesBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t visibleBricksBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t statsBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t pixelBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t viewConstantsBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t clusterCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t brickCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t attributeCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t staticInstanceCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t dynamicInstanceCapacity;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t visibleBrickCapacity;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t width;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t height;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t phase; // 0 = reset & publish dyn args, 1 = cull static, 2 = cull dynamic, 3 = full zero reset, 4 = finalize Pass 2 indirect args
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t hzbBuffer;               // Optional reverse-Z Early HZB StructuredBuffer<float> (UINT32_MAX disables)
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t hzbMipCount;             // HZB mip count (0 disables HZB occlusion culling)
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t indirectArgsBuffer;      // RWStructuredBuffer<uint> [32]: indirect dispatch args + bin counters
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t visibleInstancesBuffer;  // RWStructuredBuffer<StreamVoxelVisibleInstance>
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t bin1x1Buffer;            // RWStructuredBuffer<StreamVoxelBin1x1Item>
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t binMultiBuffer;          // RWStructuredBuffer<StreamVoxelBinMultiItem>
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t visibleInstanceCapacity; // Capacity of visibleInstancesBuffer
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t bin1x1Capacity;          // Capacity of bin1x1Buffer
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t binMultiCapacity;        // Capacity of binMultiBuffer
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t coverageBuffer;          // Optional packed u8 coverage sidecar (4 voxels/uint32, UINT32_MAX falls back to attributesBuffer)
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t proxyStatsBuffer;        // Dedicated read-only Assembly proxy count buffer (disjoint from statsBuffer for Async TLAS overlap; UINT32_MAX falls back to statsBuffer)
};

// 32 B VSM shadow work quad for one (VoxelInstance, 4x4x4 Brick, VSM Physical Page).
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelVSMQuad
{
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t voxelInstanceIndex; // Bit 31 = dynamic proxy, Bit 30 = StreamAssemblyInstance
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t brickIndex;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t clusterIndex;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t packedProjPhys;     // [0..23] physicalPage, [24..31] projectionIndex
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t virtualPage;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t packedPageUVMin;    // [0..15] uMin unorm16, [16..31] vMin unorm16
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t packedPageUVMax;    // [0..15] uMax unorm16, [16..31] vMax unorm16
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved0;
};

// 128 B push-constant packet for StreamVoxelVSM.slang (fits within 128 B limit).
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelVSMShadowPush
{
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t clustersBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t bricksBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t instancesBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t dynamicInstancesBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t voxelStatsBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t projectionsBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t pagesBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t workQuadsBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t drawIndirectBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t clusterCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t brickCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t staticInstanceCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t dynamicInstanceCapacity;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t workQuadCapacity;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t clipmapCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t virtualPagesPerAxis;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t physicalPagesX;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t physicalPagesY;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t physicalPageCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t pageSize;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t totalPages;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t dirtyBitMask;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t phase; // 0 = reset, 1 = build static, 2 = build assembly/dynamic, 3 = finalize indirect
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t sharedPhysicalPool;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t assembliesBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t assemblyInstancesBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t assemblyCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t assemblyInstanceCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t statisticsBuffer;       // VSM statistics[] for statistics[16] dirty-fine early-out
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t ownersBuffer;           // VSM owners[] holding dirty page hierarchy bounds per fine clipmap
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t pageHierarchyOffset;    // Word offset of dirty page hierarchy inside ownersBuffer
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t pageHierarchyLevelWords;// Word stride per clipmap level inside ownersBuffer
};

// 80 B BDA sidecar published into blasHeader[METALLIC_STREAM_BLAS_VOXEL_ADDRESS_WORD..+1].
// Consumed by LumenHardwareRayTracing.slang and StreamSceneRayQuery.slang during
// CANDIDATE_PROCEDURAL_PRIMITIVE 4x4x4 DDA intersection & voxel attribute decoding.
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelRayGeometry
{
    METALLIC_STREAM_VOXEL_PUBLIC uint64_t clusters;
    METALLIC_STREAM_VOXEL_PUBLIC uint64_t bricks;
    METALLIC_STREAM_VOXEL_PUBLIC uint64_t attributes;
    METALLIC_STREAM_VOXEL_PUBLIC uint64_t staticInstances;
    METALLIC_STREAM_VOXEL_PUBLIC uint64_t dynamicInstances;
    METALLIC_STREAM_VOXEL_PUBLIC uint64_t voxelStats;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t clusterCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t brickCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t attributeCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t staticInstanceCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t dynamicInstanceCapacity;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t revisionLow;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t revisionHigh;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t flags; // bit 0 = enabled
};

// 112 B push-constant packet for StreamVoxelRayTracing.slang (AABB build, TLAS emit, sidecar publish).
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelRayBuildPush
{
    METALLIC_STREAM_VOXEL_PUBLIC uint64_t sidecarAddress;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t clustersBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t bricksBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t instancesBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t dynamicInstancesBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t voxelStatsBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t clusterBlasAddressesBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t aabbsOutBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t tlasInstancesBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t blasHeaderBuffer;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t clusterCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t brickCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t staticInstanceCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t dynamicInstanceCapacity;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t tlasStaticBaseOffset;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t tlasDynamicBaseOffset;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t tlasDynamicSlotCount;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t tlasInstanceMask;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t phase; // 0 = build AABBs, 1 = emit static TLAS, 2 = emit dynamic TLAS, 3 = publish sidecar
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t enabled;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t bumpSemanticChange;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved0;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved1;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved2;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved3;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved4;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved5;
};

#ifdef __cplusplus
static_assert(sizeof(StreamVoxelBrick) == 20);
static_assert(sizeof(StreamVoxelCluster) == 48);
static_assert(sizeof(StreamVoxelAttribute) == 16);
static_assert(sizeof(StreamVoxelInstance) == 144);
static_assert(sizeof(StreamVoxelVisibleBrick) == 16);
static_assert(sizeof(StreamVoxelVisibleInstance) == 64);
static_assert(sizeof(StreamVoxelBin1x1Item) == 16);
static_assert(sizeof(StreamVoxelBinMultiItem) == 16);
static_assert(sizeof(StreamVoxelRasterStats) == 32);
static_assert(sizeof(StreamVoxelRasterPush) == 116);
static_assert(sizeof(StreamVoxelVSMQuad) == 32);
static_assert(sizeof(StreamVoxelVSMShadowPush) == 128);
static_assert(sizeof(StreamVoxelRayGeometry) == 80);
static_assert(sizeof(StreamVoxelRayBuildPush) == 112);
} // namespace metallic::render
#endif
#undef METALLIC_STREAM_VOXEL_PUBLIC

#endif
