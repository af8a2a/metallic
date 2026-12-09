#pragma once
#ifdef __cplusplus
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/StrandParameters.h"
namespace metallic::render {
using StrandMeshUInt = uint32_t;
#else
namespace Metallic {
typealias StrandMeshUInt = uint;
#endif

static const StrandMeshUInt kStrandMeshClusterSize = 32u;
static const StrandMeshUInt kStrandMeshTaskGroupSize = 64u;
static const StrandMeshUInt kStrandPpllNull = 0x01FFFFFFu;       // 25-bit null sentinel
static const StrandMeshUInt kStrandPpllShardCount = 128u;        // 128 L2-striped allocators (matches RTX 5060 120 warp schedulers)
static const StrandMeshUInt kStrandPpllShardStride = 16u;        // 64 bytes per shard counter (1 cache line, zero false sharing)
static const StrandMeshUInt kStrandDefaultPpllNodes = 16777216u; // 16M fragments (~256 MiB at 16 B/node)
static const StrandMeshUInt kStrandMaxPpllNodes = 33423360u;     // 31.875M fragments (< 25-bit sentinel, multiple of 64, ~510 MiB)

// Compact 16-byte (uint4) 128-bit aligned PPLL node (single LDG.128 / STG.128 transaction):
//   w0: segment[20:0] (21b, <=2,097,152) | cov11[31:21] (11b, [0..2047])
//   w1: next[24:0] (25b, kStrandPpllNull = 0x01FFFFFF) | u7[31:25] (7b, [0..127])
//   w2: depthFp24[23:0] (top 24b of positive IEEE-754 float32) | hMin8[31:24] (snorm8 + 127)
//   w3: strandId24[23:0] (low 24b of strandId) | hMax8[31:24] (snorm8 + 127)
struct StrandPpllNode
{
    StrandMeshUInt w0;
    StrandMeshUInt w1;
    StrandMeshUInt w2;
    StrandMeshUInt w3;
};

#ifdef __cplusplus
using StrandMeshHotBuf = GPUBufferSpan;
using StrandMeshFrameBuf = GPUBufferSpan;
using StrandMeshUIntRWBuf = GPUBufferSpan;
using StrandMeshUInt4RWBuf = GPUBufferSpan;
using StrandMeshFloatROBuf = GPUBufferSpan;
using StrandMeshPpllNodeRWBuf = GPUBufferSpan;
using StrandMeshRecordsRWBuf = GPUBufferSpan;
using StrandMeshSampledTex = GPUResourceHandle<ResourceViewKind::SampledImage>;
using StrandMeshCountsTex = GPUResourceHandle<ResourceViewKind::StorageImage>;
using StrandMeshFrontPosTex = GPUResourceHandle<ResourceViewKind::StorageImage>;
using StrandMeshDepthTex = GPUResourceHandle<ResourceViewKind::StorageImage>;
#else
typealias StrandMeshHotBuf = BufferSpan<StrandSegmentHot>;
typealias StrandMeshFrameBuf = BufferSpan<StrandFrame>;
typealias StrandMeshUIntRWBuf = RWBufferSpan<uint>;
typealias StrandMeshUInt4RWBuf = RWBufferSpan<uint4>;
typealias StrandMeshFloatROBuf = BufferSpan<float>;
typealias StrandMeshPpllNodeRWBuf = RWBufferSpan<StrandPpllNode>;
typealias StrandMeshRecordsRWBuf = RWBufferSpan<StrandVisibilityRecord>;
typealias StrandMeshSampledTex = ResourceHandle<Texture2D<float4>>;
typealias StrandMeshCountsTex = ResourceHandle<RWTexture2D<uint4>>;
typealias StrandMeshFrontPosTex = ResourceHandle<RWTexture2D<float4>>;
typealias StrandMeshDepthTex = ResourceHandle<RWTexture2D<float>>;
#endif

#ifdef __cplusplus
struct alignas(16) StrandMeshRasterParams
#else
struct StrandMeshRasterParams
#endif
{
    StrandMeshHotBuf segmentsHot;
    StrandMeshFrameBuf frame;
    StrandMeshFloatROBuf opaqueHiZ;
    StrandMeshUIntRWBuf ppllHeads; // [0..2*W*H-1]: interleaved {headWord(count7|node25), minDepth24}, [2*W*H + shard*16]: shard alloc counters, [2*W*H + 64*16]: overflow count
    StrandMeshPpllNodeRWBuf ppllNodes;
    StrandMeshRecordsRWBuf records;
    StrandMeshUIntRWBuf domDepth;
    StrandMeshUInt4RWBuf domOpacity;
    StrandMeshSampledTex opaqueDepth;
    StrandMeshCountsTex counts;
    StrandMeshFrontPosTex frontPosition;
    StrandMeshDepthTex strandDepth;
    StrandMeshUInt maxPpllNodes;
    StrandMeshUInt shardCapacity;
    StrandMeshUInt hasOpaqueDepth;
    StrandMeshUInt opaqueDepthMode;
    StrandMeshUInt hasOpaqueHiZ;
    StrandMeshUInt maxResolveNodes;
    StrandMeshUInt width;
    StrandMeshUInt height;
    StrandMeshUInt capacity;
    StrandMeshUInt historyValid;
    float jitterX;
    float jitterY;
    float cameraNear;
    float cameraFar;
    float cameraRightTan;
    float lodOpacityScale;
    float strandDepthOpacityThreshold;
    StrandMeshUInt exportFrontPosition;
    StrandMeshUInt exportStrandDepth;
    StrandMeshUInt pad0;
};

#ifdef __cplusplus
inline constexpr uint64_t kStrandMeshRasterABI = 0x535452414e444d55ull; // "STRANDMU" (v3 + Lumen frontPos/strandDepth)
static_assert(sizeof(StrandPpllNode) == 16);
// 8 GPUBufferSpan (8*12=96) + 4 handles (4*4=16) + 20 scalars (80) = 192 bytes.
static_assert(sizeof(StrandMeshRasterParams) == 192);
#endif
}
