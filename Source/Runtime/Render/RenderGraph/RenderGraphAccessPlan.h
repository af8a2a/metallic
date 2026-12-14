#pragma once

#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutionSnapshot.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace metallic::render::detail {

using GraphAccessTextureSubresourceRange = RenderGraphTextureSubresourceRange;

enum class GraphAccessQueueOwnershipOp : uint8_t {
    None,
    Release,
    Acquire,
};

struct GraphAccessDependency {
    size_t fromPass = 0;
    size_t toPass = 0;
};

struct GraphAccessPlanOptions {
    // Explicit pass ordering edges. When non-empty or when validatePassOrdering
    // is true, passes are scheduled in topological order and unordered
    // conflicting accesses (overlapping writers, W/R hazards, conflicting
    // texture layouts, or cross-family exclusive accesses) are rejected.
    std::span<const GraphAccessDependency> explicitDependencies;
    bool validatePassOrdering = false;
    // Reject reads of subranges whose contents are uninitialized/Undefined.
    bool rejectUninitializedReads = false;
};

// Resource indices refer to canonical graph allocations or logical views
// linked via allocationId. Queue indices identify actual queues, not wrappers.
struct GraphAccessResource {
    RenderGraphResourceType type;
    ResourceState state = ResourceState::Undefined;
    SyncScope scope;
    // The parent access boundary already made prior work visible to every
    // internal stage. Keep its layout without inventing a second producer.
    bool boundarySynchronized = false;
    // Non-zero allocationId links distinct logical views to one backing
    // allocation. Zero identifies a unique allocation for this resource index.
    uint64_t allocationId = 0;
    // Backing buffer size in bytes. Zero uses a whole-buffer token when no
    // explicit byte subrange is declared.
    uint64_t bufferSize = 0;
    // Logical view byte range inside the backing buffer allocation.
    BufferRange bufferRange;
    // Backing texture subresource domain.
    uint32_t mipCount = 1;
    uint32_t layerCount = 1;
    TextureAspectBits aspects = TextureAspectBits::Color;
    // Logical view subresource range inside the backing texture allocation.
    GraphAccessTextureSubresourceRange textureRange;
    // Exclusive Vulkan queue-family ownership mode (VK_SHARING_MODE_EXCLUSIVE).
    bool exclusiveQueueOwnership = false;
    // Initial owning queue family (UINT32_MAX when initially unowned/Undefined).
    uint32_t initialQueueFamily = UINT32_MAX;
    // Require prior defined state or an initializing write before any read.
    bool requireInitialization = false;
};

struct GraphAccessUse {
    size_t resource = 0;
    ResourceState state = ResourceState::Undefined;
    SyncScope scope;
    bool writes = false;
    // Relative to the resource view's byte/subresource range.
    BufferRange bufferRange;
    GraphAccessTextureSubresourceRange textureRange;
    // True when a write completely overwrites/discards prior contents (e.g.
    // Clear or FullOverwrite), even when the access scope includes read bits.
    bool overwrites = false;
};

struct GraphAccessPass {
    uint32_t queue = 0;
    std::vector<GraphAccessUse> uses;
    // Physical queue family identity (UINT32_MAX defaults to `queue`).
    uint32_t queueFamily = UINT32_MAX;
    // Queue capabilities used to validate layout compatibility during QFOT.
    QueueType queueType = QueueType::Graphics;
};

struct GraphAccessBarrier {
    size_t resource = 0;
    ResourceState before = ResourceState::Undefined;
    ResourceState after = ResourceState::Undefined;
    SyncScope beforeScope;
    SyncScope afterScope;
    bool executionOnly = false;
    bool memoryAliasing = false;
    // Backing-allocation byte range (buffers) or subresource range (textures).
    BufferRange bufferRange;
    GraphAccessTextureSubresourceRange textureRange;
    GraphAccessQueueOwnershipOp queueOwnership = GraphAccessQueueOwnershipOp::None;
    uint32_t sourceQueueFamily = UINT32_MAX;
    uint32_t destinationQueueFamily = UINT32_MAX;
};

struct GraphAccessPassPlan {
    std::vector<size_t> predecessors;
    std::vector<GraphAccessBarrier> barriers;
    // Post-pass barriers recorded after pass commands (e.g. exclusive QFOT
    // pre-release layout transitions and queue-family ownership releases).
    std::vector<GraphAccessBarrier> postBarriers;
    std::vector<GraphAccessUse> uses;
};

struct GraphAccessPlan {
    std::vector<GraphAccessPassPlan> passes;
};

enum class GraphAccessPlanMode { Graph, InternalStages };

struct GraphAccessBinding {
    // Owned allocation required; borrowed images need an external lifetime
    // contract and cannot be encoded through this planner yet.
    Texture* texture = nullptr;
    uint32_t mipCount = 1;
    uint32_t layerCount = 1;
    BufferSlice buffer;
    RayTracingAccelerationStructure* accelerationStructure = nullptr;
    // Reflected AS allocations are selected during pass recording, after the
    // immutable access plan is built. Their logical slot remains canonical.
    const RenderGraphResource* accelerationStructureResource = nullptr;
};

Result<GraphAccessBinding> bindGraphAccessResource(const RenderGraphResource& resource);
// Construct a buffer view resource descriptor directly from a validated BufferSlice.
Result<GraphAccessResource> makeGraphAccessBufferResource(
    const BufferSlice& slice,
    ResourceState state = ResourceState::Undefined,
    SyncScope scope = {},
    bool exclusiveQueueOwnership = false,
    uint32_t initialQueueFamily = UINT32_MAX,
    bool requireInitialization = false);

// Shared by whole graph passes and internal stages. Texture and buffer uses retain
// their allocation through submission even when their first access needs no barrier.
// When any barrier encodes an exclusive queue-family ownership transfer, `queues`
// must provide a queue for each participating queue family.
Result<> recordGraphAccessBarriers(CommandBuffer& commands, const GraphAccessPassPlan& pass,
    std::span<const GraphAccessBinding> bindings,
    std::span<Queue* const> queues = {});
Result<> recordGraphAccessPostBarriers(CommandBuffer& commands, const GraphAccessPassPlan& pass,
    std::span<const GraphAccessBinding> bindings,
    std::span<Queue* const> queues = {});

// Pure CPU planning. A defined initial state represents prior external/frame
// work; the caller must provide its queue waits before executing the plan.
// Passes must preserve input order on each actual queue: visibility established
// by an earlier boundary can cover later reads, including later submissions.
// Coverage is local to this invocation; failed/cancelled plans cannot seed it.
// Internal stages record in order on the same queue and need only the barriers.
Result<GraphAccessPlan> buildGraphAccessPlan(
    std::span<const GraphAccessResource> resources,
    std::span<const GraphAccessPass> passes,
    GraphAccessPlanMode mode,
    const GraphAccessPlanOptions& options);

Result<GraphAccessPlan> buildGraphAccessPlan(
    std::span<const GraphAccessResource> resources,
    std::span<const GraphAccessPass> passes,
    GraphAccessPlanMode mode = GraphAccessPlanMode::Graph);

SyncScope scopeForGraphAccess(RenderGraphResourceAccess access, RenderGraphPassKind kind);
// Helper algorithms declare each phase's use; the shared planner derives its
// before/after scopes, hazard ordering and image transitions.
GraphAccessUse declaredGraphAccess(size_t resource, RenderGraphResourceAccess access, RenderGraphPassKind kind);
GraphAccessUse declaredGraphBufferRangeAccess(
    size_t resource,
    RenderGraphResourceAccess access,
    RenderGraphPassKind kind,
    BufferRange range,
    bool overwrites = false);
Result<GraphAccessUse> declaredGraphBufferSliceAccess(
    size_t resource,
    const BufferSlice& baseSlice,
    const BufferSlice& accessedSlice,
    RenderGraphResourceAccess access,
    RenderGraphPassKind kind,
    bool overwrites = false);
GraphAccessUse declaredGraphTextureSubresourceAccess(
    size_t resource,
    RenderGraphResourceAccess access,
    RenderGraphPassKind kind,
    GraphAccessTextureSubresourceRange range,
    bool overwrites = false);

// Diagnostic values only; resource IDs are allocation generations.
void captureGraphAccessBoundary(const GraphAccessPassPlan& pass, std::span<const uint64_t> resourceIds,
    std::vector<RenderGraphExecutionUseSnapshot>& uses,
    std::vector<RenderGraphExecutionBarrierSnapshot>& barriers);
void captureGraphDeclaredAccess(RenderGraphExecutionUseSnapshot& use, RenderGraphResourceAccess access);
SynchronizationStats synchronizationDelta(SynchronizationStats before, SynchronizationStats after);

} // namespace metallic::render::detail
