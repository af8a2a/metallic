#pragma once

#include "Runtime/Render/GAPI/RHITypes.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace metallic::render::detail {

inline constexpr size_t kNoGraphResourceAliasSlot = std::numeric_limits<size_t>::max();

struct GraphResourceAliasSubresourceUse {
    size_t pass = 0;
    bool writes = false;
    bool reads = false;
    // True when this pass completely initializes/overwrites its subrange
    // without relying on prior physical memory contents.
    bool initializes = false;
    BufferRange bufferRange;
    RenderGraphTextureSubresourceRange textureRange;
};

// Resource is the caller's canonical logical resource index. The uses include
// its producer and every consumer, including inputs that alias the same output.
// Eligibility is decided by the caller's lifetime, initialization and export
// contracts, and excludes requirements that mandate a dedicated allocation.
struct GraphResourceAliasCandidate {
    size_t resource = 0;
    std::string name;
    std::vector<size_t> uses;
    uint64_t sizeBytes = 0;
    uint64_t alignment = 0;
    uint32_t memoryTypeBits = 0;
    bool eligible = false;
    // Optional subresource domain and per-pass subresource uses. When empty,
    // legacy whole-resource single-producer validation applies.
    RenderGraphResourceType resourceType = RenderGraphResourceType::Texture2D;
    uint64_t logicalBufferSize = 0;
    uint32_t mipCount = 1;
    uint32_t layerCount = 1;
    TextureAspectBits aspects = TextureAspectBits::Color;
    std::vector<GraphResourceAliasSubresourceUse> subresourceUses;
};

struct GraphResourceAliasDependency {
    size_t predecessor = 0;
    size_t successor = 0;
    bool operator==(const GraphResourceAliasDependency&) const = default;
};

// All members bind offset zero in one allocation. Resources are ordered by
// their proven GPU lifetimes, rather than by their names or allocation sizes.
struct GraphResourceAliasSlot {
    std::vector<size_t> resources;
    uint64_t sizeBytes = 0;
    uint64_t alignment = 0;
    uint32_t memoryTypeBits = 0;
};

struct GraphResourceAliasHandoff {
    size_t beforeResource = 0;
    size_t afterResource = 0;
    // The previous occupant's maximal uses. The executor must resolve each
    // pass to its completed join segment, including any GPU fork/branches.
    std::vector<size_t> predecessors;
    size_t activationPass = 0;
    // All minimal (earliest) uses of afterResource that must order after
    // predecessors and perform alias memory barriers before first touch.
    std::vector<size_t> activationPasses;
};

struct GraphResourceAliasPlan {
    std::vector<GraphResourceAliasSlot> slots;
    // Indexed by the input candidate's position; excluded candidates have
    // kNoGraphResourceAliasSlot. Slot members retain the caller's resource IDs.
    std::vector<size_t> resourceSlots;
    std::vector<GraphResourceAliasHandoff> handoffs;
    // Existing semantic edges used by the ordering proof. The executor must
    // encode them as GPU predecessors even when no logical access hazard
    // would generate a barrier. Empty when no slot has multiple occupants.
    std::vector<GraphResourceAliasDependency> safetyDependencies;
};

// Pure CPU planning, independent of queue selection or native allocation.
// Uses may be unordered or repeated; they are normalized. Each whole-resource
// eligible candidate must have one producer use that precedes all its consumer
// uses. Subresource candidates may initialize disjoint subranges across
// multiple passes, and are admitted only when every read/partial-write subrange
// is proven initialized without unordered overlapping writers.
// Only a strict happens-before relation permits reuse: CPU pass indices, queue
// hints and DAG depth never introduce ordering between independent branches.
Result<GraphResourceAliasPlan> buildGraphResourceAliasPlan(size_t passCount,
    std::span<const GraphResourceAliasCandidate> candidates,
    std::span<const GraphResourceAliasDependency> dependencies);

} // namespace metallic::render::detail
