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
static const StrandMeshUInt kStrandPpllNull = 0xFFFFFFFFu;
static const StrandMeshUInt kStrandDefaultPpllNodes = 16777216u; // 16M fragments (~384 MiB at 24 B/node)
static const StrandMeshUInt kStrandMaxPpllNodes = 33554432u;     // 32M fragments (~768 MiB at 24 B/node)

struct StrandPpllNode
{
    StrandMeshUInt segment;
    StrandMeshUInt strandId;  // cached from StrandSegmentHot.identity.x to avoid DRAM gather in PPLL resolve
    StrandMeshUInt uCoverage; // low 16: unorm16 u [0,1], high 16: fp16 coverage [0,1]
    StrandMeshUInt hRange;    // low 16: snorm16 hMin, high 16: snorm16 hMax
    float depth;              // linear view-space depth
    StrandMeshUInt next;      // next node index in PPLL or kStrandPpllNull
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
    StrandMeshUIntRWBuf ppllHeads;    // [0..W*H-1]: head indices, [W*H]: node allocator counter, [W*H+1]: overflow count
    StrandMeshPpllNodeRWBuf ppllNodes;
    StrandMeshRecordsRWBuf records;
    StrandMeshUIntRWBuf domDepth;
    StrandMeshUInt4RWBuf domOpacity;
    StrandMeshSampledTex opaqueDepth;
    StrandMeshCountsTex counts;
    StrandMeshUInt maxPpllNodes;
    StrandMeshUInt hasOpaqueDepth;
    StrandMeshUInt opaqueDepthMode;
    StrandMeshUInt hasOpaqueHiZ;
    StrandMeshUInt maxResolveNodes;
    StrandMeshUInt pad0;
    StrandMeshUInt pad1;
    StrandMeshUInt pad2;
    StrandMeshUInt pad3;
    StrandMeshUInt pad4;
};

#ifdef __cplusplus
inline constexpr uint64_t kStrandMeshRasterABI = 0x535452414e444d53ull; // "STRANDMS"
static_assert(sizeof(StrandPpllNode) == 24);
// 8 GPUBufferSpan (8*12=96) + 2 handles (2*4=8) + 10 uint32 (40) = 144 bytes.
static_assert(sizeof(StrandMeshRasterParams) == 144);
#endif
}
