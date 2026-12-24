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

// StreamVoxelVisibleBrick::voxelInstanceIndex bit 31 selects dynamic Assembly proxy array
// instead of the static/explicit StreamVoxelRuntime instance buffer.
#define METALLIC_STREAM_VOXEL_DYNAMIC_INST_BIT 0x80000000u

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
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t flags;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved0;
};

// 16 B compact per-occupied-voxel shading attribute (indexed via PrefixSum64).
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelAttribute
{
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t packedNormal;   // Octahedral snorm16x2
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t packedUV;       // f16x2
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t materialIndex;  // METALLIC_STREAM_VOXEL_INVALID_INDEX = inherit
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t packedMeta;     // [0..15] coverage u16, [16..31] reserved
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

// 112 B push-constant packet for StreamVoxelRaster.slang (fits within 128 B limit).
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
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t phase; // 0 = reset stats (non-assembly), 1 = raster static instances, 2 = raster dynamic assembly proxies
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved0;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved1;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved2;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved3;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved4;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved5;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved6;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved7;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved8;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved9;
};

// 48 B VSM shadow work quad for one (VoxelInstance, 4x4x4 Brick, VSM Physical Page).
METALLIC_STREAM_VOXEL_PUBLIC struct StreamVoxelVSMQuad
{
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t voxelInstanceIndex; // Bit 31 set => dynamic Assembly voxel proxy
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t brickIndex;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t clusterIndex;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t projectionIndex;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t physicalPage;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t virtualPage;
    METALLIC_STREAM_VOXEL_PUBLIC float ndcMinX;
    METALLIC_STREAM_VOXEL_PUBLIC float ndcMinY;
    METALLIC_STREAM_VOXEL_PUBLIC float ndcMaxX;
    METALLIC_STREAM_VOXEL_PUBLIC float ndcMaxY;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved0;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved1;
};

// 112 B push-constant packet for StreamVoxelVSM.slang (fits within 128 B limit).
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
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t phase; // 0 = reset, 1 = build static, 2 = build dynamic, 3 = clamp indirect
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t sharedPhysicalPool;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved0;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved1;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved2;
    METALLIC_STREAM_VOXEL_PUBLIC uint32_t reserved3;
};

#ifdef __cplusplus
static_assert(sizeof(StreamVoxelBrick) == 20);
static_assert(sizeof(StreamVoxelCluster) == 48);
static_assert(sizeof(StreamVoxelAttribute) == 16);
static_assert(sizeof(StreamVoxelInstance) == 144);
static_assert(sizeof(StreamVoxelVisibleBrick) == 16);
static_assert(sizeof(StreamVoxelRasterStats) == 32);
static_assert(sizeof(StreamVoxelRasterPush) == 112);
static_assert(sizeof(StreamVoxelVSMQuad) == 48);
static_assert(sizeof(StreamVoxelVSMShadowPush) == 112);
} // namespace metallic::render
#endif
#undef METALLIC_STREAM_VOXEL_PUBLIC

#endif
