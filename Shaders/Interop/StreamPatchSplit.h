#ifndef METALLIC_STREAM_PATCH_SPLIT_INTEROP
#define METALLIC_STREAM_PATCH_SPLIT_INTEROP

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
namespace metallic::render {
#define METALLIC_STREAM_PATCH_PUBLIC
#else
#define METALLIC_STREAM_PATCH_PUBLIC public
#endif

// ============================================================================
// UE6 Nanite Adaptive Micropoly Tessellation & Displacement — Phase 1 ABI
// (mirrors UE6 NaniteSplit.usf + NaniteTessellation.ush)
// ============================================================================

// Exact UE6 NaniteTessellation.ush::BarycentricMax = (1 << 15).
// Supports up to 15 exact dyadic recursive split levels without rounding drift.
#define METALLIC_STREAM_PATCH_BARY_MAX 32768u

// StreamVisibleLeafPatch::packedRatesAndFlags bit layout:
//   [3..0]   edge0 tessellation rate (1..8)
//   [7..4]   edge1 tessellation rate (1..8)
//   [11..8]  edge2 tessellation rate (1..8)
//   [15..12] recursive split depth reached (0..15)
//   [16]     routeSoftwareDice (1 = SW Micropoly Dice, 0 = HW Mesh Shader)
//   [31..17] materialIndex (15 bits, up to 32767)
#define METALLIC_STREAM_PATCH_LEAF_FLAG_SW_DICE (1u << 16u)

// StreamPatchSplitPush::flags bit layout:
#define METALLIC_STREAM_PATCH_FLAG_ENABLE_FRUSTUM_CULL  (1u << 0u)
#define METALLIC_STREAM_PATCH_FLAG_ENABLE_HZB_CULL      (1u << 1u)
#define METALLIC_STREAM_PATCH_FLAG_RECORD_OCCLUDED      (1u << 2u)
#define METALLIC_STREAM_PATCH_FLAG_SEED_FROM_OCCLUDED   (1u << 3u)
#define METALLIC_STREAM_PATCH_FLAG_APPLY_CONE_BOUNDS    (1u << 4u)

// 16 B compact recursive split patch (mirrors UE6 FSplitPatch 4x uint32).
METALLIC_STREAM_PATCH_PUBLIC struct StreamSplitPatch
{
    METALLIC_STREAM_PATCH_PUBLIC uint32_t packedRecordTri; // [31..7] recordIndex, [6..0] triIndex
    METALLIC_STREAM_PATCH_PUBLIC uint32_t bary0;           // u | (v << 16), scale = 32768
    METALLIC_STREAM_PATCH_PUBLIC uint32_t bary1;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t bary2;
};

// 24 B surviving visible leaf patch emitted for Phase 2 SW Dice / HW Mesh rasterization.
METALLIC_STREAM_PATCH_PUBLIC struct StreamVisibleLeafPatch
{
    METALLIC_STREAM_PATCH_PUBLIC uint32_t packedRecordTri;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t bary0;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t bary1;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t bary2;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t packedRatesAndFlags;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t packedMeta; // [15..0] screenExtentPx*16 (u16), [31..16] dicedTriCount
};

// 64 B GPU telemetry & ping-pong state (16 uints).
METALLIC_STREAM_PATCH_PUBLIC struct StreamPatchSplitStats
{
    METALLIC_STREAM_PATCH_PUBLIC uint32_t seededRootPatches;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t candidatePatches;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t frustumCulledPatches;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t hzbOccludedPatches;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t splitInteriorPatches;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t visibleLeafPatches;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t softwareDiceLeaves;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t hardwareMeshLeaves;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t totalDicedTriangles;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t maxDepthReached;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t queueOverflowCount;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t occludedQueueCount;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t pingPongCount0;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t pingPongCount1;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t reserved0;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t reserved1;
};

// 112 B push-constant packet for StreamPatchSplit.slang (fits within 128 B limit).
METALLIC_STREAM_PATCH_PUBLIC struct StreamPatchSplitPush
{
    METALLIC_STREAM_PATCH_PUBLIC uint32_t visibleRecordsBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t activeHeaderBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t activeGroupsBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t pageBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t pageTableBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t streamParamsBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t gpuSceneInstancesBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t tessellationBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t viewConstantsBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t hzbBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t skinInstancesBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t skinBonesBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t skinWeightsBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t skinPageTableBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t queueInBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t queueOutBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t visibleLeavesBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t occludedPatchesBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t statsBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t indirectArgsBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t visibleRecordCapacity;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t queueCapacity;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t leafCapacity;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t occludedCapacity;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t widthAndHeight;   // [15..0] width, [31..16] height
    METALLIC_STREAM_PATCH_PUBLIC uint32_t hzbMipAndLevel;   // [7..0] hzbMipCount, [15..8] level, [23..16] maxSplitDepth, [31..24] maxFactor
    METALLIC_STREAM_PATCH_PUBLIC uint32_t packedParams;     // [15..0] targetEdgePx*256, [31..16] swMaxPatchPx*16
    METALLIC_STREAM_PATCH_PUBLIC uint32_t flagsAndSlots;    // [7..0] flags, [8] inSlot, [15..9] reserved, [31..16] phase
};

// High bit in GPUDrivenStreamAssetPush::tessellationMaxSplitDepth signals
// streamTessellationTask to publish visible cluster records while deferring
// displaced geometry draws to the Phase 2 Adaptive Patch Dice pipeline.
#define METALLIC_STREAM_PATCH_DEFER_LEGACY_FLAG (1u << 31u)

// 32 B Phase 2 GPU telemetry for SW Micropoly Dice + HW Mesh Hybrid rasterization.
METALLIC_STREAM_PATCH_PUBLIC struct StreamPatchDiceStats
{
    METALLIC_STREAM_PATCH_PUBLIC uint32_t swLeafCount;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t hwLeafCount;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t swDicedTriangles;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t hwDicedTriangles;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t swRasterizedTriangles;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t swResolvedPixels;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t reserved0;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t reserved1;
};

// 96 B push-constant packet for StreamPatchDice.slang (Compute + Mesh + Resolve).
METALLIC_STREAM_PATCH_PUBLIC struct StreamPatchDicePush
{
    METALLIC_STREAM_PATCH_PUBLIC uint32_t visibleRecordsBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t activeGroupsBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t pageBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t pageTableBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t streamParamsBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t gpuSceneInstancesBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t tessellationBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t viewConstantsBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t skinInstancesBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t skinBonesBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t skinWeightsBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t skinPageTableBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t visibleLeavesBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t splitStatsBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t swLeafIndicesBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t hwLeafIndicesBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t diceIndirectBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t diceStatsBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t swPixelBuffer;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t leafCapacity;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t width;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t height;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t flags;
    METALLIC_STREAM_PATCH_PUBLIC uint32_t reserved0;
};

#ifdef __cplusplus
static_assert(sizeof(StreamSplitPatch) == 16);
static_assert(sizeof(StreamVisibleLeafPatch) == 24);
static_assert(sizeof(StreamPatchSplitStats) == 64);
static_assert(sizeof(StreamPatchSplitPush) == 112);
static_assert(sizeof(StreamPatchDiceStats) == 32);
static_assert(sizeof(StreamPatchDicePush) == 96);
} // namespace metallic::render
#endif
#undef METALLIC_STREAM_PATCH_PUBLIC

#endif
