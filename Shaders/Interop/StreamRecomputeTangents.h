#ifndef METALLIC_STREAM_RECOMPUTE_TANGENTS_INTEROP
#define METALLIC_STREAM_RECOMPUTE_TANGENTS_INTEROP

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
namespace metallic::render {
#define METALLIC_STREAM_RECOMPUTE_PUBLIC
#else
#define METALLIC_STREAM_RECOMPUTE_PUBLIC public
#endif

// ============================================================================
// UE6 Nanite Recompute Tangents ABI (mirrors NaniteRecomputeTangents.usf)
// ============================================================================
// Executed right after VisibilityBuffer rasterization and before Deferred
// shading: allocates normal slots only for visible skinned/deforming clusters,
// accumulates angle-weighted rest & skinned face normals in LDS, welds open
// boundary fans across cluster seams via a 64-bit atomic Weld Hash, and
// resolves smooth Relative (Rodrigues A->B) or Absolute normals.

// State buffer indices (32 uints = 128 B).
#define METALLIC_STREAM_RECOMPUTE_STATE_CLUSTER_COUNTER    0u
#define METALLIC_STREAM_RECOMPUTE_STATE_VERTEX_END         1u
#define METALLIC_STREAM_RECOMPUTE_STATE_OVERFLOW_COUNTER   2u
#define METALLIC_STREAM_RECOMPUTE_STATE_WELD_HASH_MASK     3u
#define METALLIC_STREAM_RECOMPUTE_STATE_FINAL_LOCAL        4u
#define METALLIC_STREAM_RECOMPUTE_STATE_WELD_PENDING       5u
#define METALLIC_STREAM_RECOMPUTE_STATE_WELD_RESOLVED      6u
#define METALLIC_STREAM_RECOMPUTE_STATE_WELD_FALLBACK      7u
#define METALLIC_STREAM_RECOMPUTE_STATE_FAILED             8u
#define METALLIC_STREAM_RECOMPUTE_STATE_TRIS               9u
#define METALLIC_STREAM_RECOMPUTE_STATE_DEGENERATE_FACES   10u
#define METALLIC_STREAM_RECOMPUTE_STATE_OPEN_FANS          11u
#define METALLIC_STREAM_RECOMPUTE_STATE_WELD_INSERT_FAILED 12u
#define METALLIC_STREAM_RECOMPUTE_STATE_ARGS_CLUSTERS      13u
#define METALLIC_STREAM_RECOMPUTE_STATE_ARGS_RESOLVE       14u
#define METALLIC_STREAM_RECOMPUTE_STATE_WORDS              32u

// Recomputed normal entry (uint2 = 8 B/vertex):
//   entry.x: packed 16x2 octahedral normal (STATE_FINAL) or weldSlot (STATE_PENDING)
//   entry.y: [1..0] state (0=NONE, 1=PENDING, 2=FINAL),
//            [3..2] path  (0=CLOSED, 1=WELDED, 2=FALLBACK, 3=FAILED) when FINAL,
//            [31..2] packed 15x2 stashed imported normal when PENDING.
#define METALLIC_STREAM_RECOMPUTE_NORMAL_STATE_MASK     3u
#define METALLIC_STREAM_RECOMPUTE_NORMAL_STATE_NONE     0u
#define METALLIC_STREAM_RECOMPUTE_NORMAL_STATE_PENDING  1u
#define METALLIC_STREAM_RECOMPUTE_NORMAL_STATE_FINAL    2u

#define METALLIC_STREAM_RECOMPUTE_NORMAL_PATH_CLOSED    0u
#define METALLIC_STREAM_RECOMPUTE_NORMAL_PATH_WELDED    1u
#define METALLIC_STREAM_RECOMPUTE_NORMAL_PATH_FALLBACK  2u
#define METALLIC_STREAM_RECOMPUTE_NORMAL_PATH_FAILED    3u

#define METALLIC_STREAM_RECOMPUTE_INVALID_OFFSET        0xffffffffu
#define METALLIC_STREAM_RECOMPUTE_WELD_SLOT_U64S        4u   // 32 B/slot: tag(u64), sumX(u64), sumY(u64), sumZ(u64)
#define METALLIC_STREAM_RECOMPUTE_MIN_WELD_SLOTS        1024u
#define METALLIC_STREAM_RECOMPUTE_MAX_PROBES            64u

// 112 B push-constant packet for StreamRecomputeTangents.slang (fits within 128 B limit).
METALLIC_STREAM_RECOMPUTE_PUBLIC struct StreamRecomputeTangentsPush
{
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t visibleRecordsBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t activeHeaderBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t activeGroupsBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t pageBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t pageTableBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t streamParamsBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t skinInstancesBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t skinBonesBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t skinWeightsBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t skinPageTableBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t stateBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t indirectArgsBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t recomputeClustersBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t recordOffsetsBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t weldHashBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t recomputedNormalsBuffer;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t visibleRecordCapacity;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t maxClusters;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t maxVertices;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t maxWeldHashMask;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t phase; // 0=reset, 1=allocate, 2=finalizeArgs, 3=clearWeldHash, 4=recompute, 5=resolve
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t flags; // bit 0 = collectStats
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t reserved0;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t reserved1;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t reserved2;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t reserved3;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t reserved4;
    METALLIC_STREAM_RECOMPUTE_PUBLIC uint32_t reserved5;
};

#ifdef __cplusplus
static_assert(sizeof(StreamRecomputeTangentsPush) == 112);
} // namespace metallic::render
#endif
#undef METALLIC_STREAM_RECOMPUTE_PUBLIC

#endif
