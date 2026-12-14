#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/RenderGraph/RenderGraphAccessPlan.h"
#include "Runtime/Render/RenderGraph/RenderGraphInternal.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

namespace metallic::render::detail {
namespace {

constexpr size_t kInitialAccess = std::numeric_limits<size_t>::max();
constexpr TextureAspectBits kKnownTextureAspects =
    TextureAspectBits::Color | TextureAspectBits::Depth | TextureAspectBits::Stencil;

bool sameScope(SyncScope lhs, SyncScope rhs)
{
    return lhs.stages == rhs.stages && lhs.access == rhs.access;
}

struct AccessEvent {
    size_t pass = kInitialAccess;
    uint32_t queue = 0;
    uint32_t queueFamily = UINT32_MAX;
    SyncScope scope;

    bool operator==(const AccessEvent& other) const
    {
        return pass == other.pass && queue == other.queue &&
            queueFamily == other.queueFamily && sameScope(scope, other.scope);
    }
};

struct VisibleScope {
    uint32_t queue = 0;
    SyncScope scope;

    bool operator==(const VisibleScope& other) const
    {
        return queue == other.queue && sameScope(scope, other.scope);
    }
};

struct MemoryProducer {
    AccessEvent event;
    std::vector<VisibleScope> visible;

    bool operator==(const MemoryProducer&) const = default;
};

struct FrontierState {
    ResourceState state = ResourceState::Undefined;
    bool initialized = false;
    bool initialAssigned = false;
    ResourceState initialState = ResourceState::Undefined;
    SyncScope initialScope;
    bool initialBoundarySynchronized = false;
    uint32_t initialQueueFamily = UINT32_MAX;
    uint32_t ownerFamily = UINT32_MAX;
    size_t ownerPass = kInitialAccess;
    uint32_t ownerQueue = 0;
    QueueType ownerQueueType = QueueType::Graphics;
    size_t ownerResource = 0;
    std::optional<MemoryProducer> writer;
    std::optional<MemoryProducer> layout;
    std::vector<AccessEvent> readers;

    bool sameInitialMetadata(const FrontierState& other) const
    {
        return initialState == other.initialState &&
            sameScope(initialScope, other.initialScope) &&
            initialBoundarySynchronized == other.initialBoundarySynchronized &&
            initialQueueFamily == other.initialQueueFamily;
    }

    bool operator==(const FrontierState& other) const
    {
        return state == other.state &&
            initialized == other.initialized &&
            initialAssigned == other.initialAssigned &&
            sameInitialMetadata(other) &&
            ownerFamily == other.ownerFamily &&
            ownerPass == other.ownerPass &&
            ownerQueue == other.ownerQueue &&
            ownerQueueType == other.ownerQueueType &&
            ownerResource == other.ownerResource &&
            writer == other.writer &&
            layout == other.layout &&
            readers == other.readers;
    }
};

struct BufferInterval {
    uint64_t begin = 0;
    uint64_t end = UINT64_MAX;
    bool operator==(const BufferInterval&) const = default;
};

struct TextureBox {
    uint32_t mipBegin = 0;
    uint32_t mipEnd = 1;
    uint32_t layerBegin = 0;
    uint32_t layerEnd = 1;
    TextureAspectBits aspects = TextureAspectBits::Color;
    bool operator==(const TextureBox&) const = default;
};

bool overlaps(BufferInterval a, BufferInterval b)
{
    return a.begin < b.end && b.begin < a.end;
}

BufferInterval intersect(BufferInterval a, BufferInterval b)
{
    return {std::max(a.begin, b.begin), std::min(a.end, b.end)};
}

bool overlaps(const TextureBox& a, const TextureBox& b)
{
    return a.mipBegin < b.mipEnd && b.mipBegin < a.mipEnd &&
        a.layerBegin < b.layerEnd && b.layerBegin < a.layerEnd &&
        (a.aspects & b.aspects) != TextureAspectBits::None;
}

TextureBox intersect(const TextureBox& a, const TextureBox& b)
{
    return {
        std::max(a.mipBegin, b.mipBegin),
        std::min(a.mipEnd, b.mipEnd),
        std::max(a.layerBegin, b.layerBegin),
        std::min(a.layerEnd, b.layerEnd),
        a.aspects & b.aspects,
    };
}

void subtractTextureBox(const TextureBox& a, const TextureBox& b, std::vector<TextureBox>& out)
{
    const TextureAspectBits remAspects = a.aspects & ~b.aspects;
    if (remAspects != TextureAspectBits::None) {
        out.push_back({a.mipBegin, a.mipEnd, a.layerBegin, a.layerEnd, remAspects});
    }
    const TextureAspectBits ovAspects = a.aspects & b.aspects;
    if (ovAspects == TextureAspectBits::None) {
        return;
    }
    const uint32_t ovMip0 = std::max(a.mipBegin, b.mipBegin);
    const uint32_t ovMip1 = std::min(a.mipEnd, b.mipEnd);
    if (a.mipBegin < ovMip0) {
        out.push_back({a.mipBegin, ovMip0, a.layerBegin, a.layerEnd, ovAspects});
    }
    if (ovMip1 < a.mipEnd) {
        out.push_back({ovMip1, a.mipEnd, a.layerBegin, a.layerEnd, ovAspects});
    }
    const uint32_t ovLayer0 = std::max(a.layerBegin, b.layerBegin);
    const uint32_t ovLayer1 = std::min(a.layerEnd, b.layerEnd);
    if (a.layerBegin < ovLayer0) {
        out.push_back({ovMip0, ovMip1, a.layerBegin, ovLayer0, ovAspects});
    }
    if (ovLayer1 < a.layerEnd) {
        out.push_back({ovMip0, ovMip1, ovLayer1, a.layerEnd, ovAspects});
    }
}

bool tryMergeTextureBoxes(const TextureBox& a, const TextureBox& b, TextureBox& out)
{
    if (a.mipBegin == b.mipBegin && a.mipEnd == b.mipEnd &&
        a.layerBegin == b.layerBegin && a.layerEnd == b.layerEnd &&
        (a.aspects & b.aspects) == TextureAspectBits::None) {
        out = {a.mipBegin, a.mipEnd, a.layerBegin, a.layerEnd, a.aspects | b.aspects};
        return true;
    }
    if (a.mipBegin == b.mipBegin && a.mipEnd == b.mipEnd && a.aspects == b.aspects) {
        if (a.layerEnd == b.layerBegin) {
            out = {a.mipBegin, a.mipEnd, a.layerBegin, b.layerEnd, a.aspects};
            return true;
        }
        if (b.layerEnd == a.layerBegin) {
            out = {a.mipBegin, a.mipEnd, b.layerBegin, a.layerEnd, a.aspects};
            return true;
        }
    }
    if (a.layerBegin == b.layerBegin && a.layerEnd == b.layerEnd && a.aspects == b.aspects) {
        if (a.mipEnd == b.mipBegin) {
            out = {a.mipBegin, b.mipEnd, a.layerBegin, a.layerEnd, a.aspects};
            return true;
        }
        if (b.mipEnd == a.mipBegin) {
            out = {b.mipBegin, a.mipEnd, a.layerBegin, a.layerEnd, a.aspects};
            return true;
        }
    }
    return false;
}

GraphAccessTextureSubresourceRange toSubresourceRange(const TextureBox& box)
{
    return {
        .baseMip = box.mipBegin,
        .mipCount = box.mipEnd - box.mipBegin,
        .baseLayer = box.layerBegin,
        .layerCount = box.layerEnd - box.layerBegin,
        .aspects = box.aspects,
    };
}

Result<TextureBox> resolveTextureBox(const GraphAccessTextureSubresourceRange& range,
    const TextureBox& parent)
{
    const uint32_t parentMips = parent.mipEnd - parent.mipBegin;
    const uint32_t parentLayers = parent.layerEnd - parent.layerBegin;
    if (range.baseMip >= parentMips || range.baseLayer >= parentLayers) {
        return makeError(Error::InvalidArgument);
    }
    const uint32_t mipCount = range.mipCount == UINT32_MAX
        ? parentMips - range.baseMip
        : range.mipCount;
    const uint32_t layerCount = range.layerCount == UINT32_MAX
        ? parentLayers - range.baseLayer
        : range.layerCount;
    if (mipCount == 0 || mipCount > parentMips - range.baseMip ||
        layerCount == 0 || layerCount > parentLayers - range.baseLayer) {
        return makeError(Error::InvalidArgument);
    }
    const TextureAspectBits aspects = range.aspects == TextureAspectBits::None
        ? parent.aspects
        : range.aspects;
    if (aspects == TextureAspectBits::None ||
        (aspects & ~parent.aspects) != TextureAspectBits::None) {
        return makeError(Error::InvalidArgument);
    }
    return TextureBox{
        .mipBegin = parent.mipBegin + range.baseMip,
        .mipEnd = parent.mipBegin + range.baseMip + mipCount,
        .layerBegin = parent.layerBegin + range.baseLayer,
        .layerEnd = parent.layerBegin + range.baseLayer + layerCount,
        .aspects = aspects,
    };
}

bool scopeCovers(SyncScope available, SyncScope requested)
{
    // Match explicit bits conservatively; aggregate stage/access aliases need
    // not be expanded to eliminate repeated uses of the same declaration.
    const auto stages = static_cast<uint64_t>(requested.stages);
    const auto access = static_cast<uint64_t>(requested.access);
    return (static_cast<uint64_t>(available.stages) & stages) == stages &&
        (static_cast<uint64_t>(available.access) & access) == access;
}

bool visibleTo(const MemoryProducer& producer, uint32_t queue, SyncScope scope)
{
    return std::any_of(producer.visible.begin(), producer.visible.end(), [&](const VisibleScope& visible) {
        return visible.queue == queue && scopeCovers(visible.scope, scope);
    });
}

void rememberVisibility(MemoryProducer& producer, uint32_t queue, SyncScope scope)
{
    if (visibleTo(producer, queue, scope)) { return; }
    // Keep stage/access pairs together: independently OR-ing them would invent
    // visibility for combinations no barrier actually made visible.
    std::erase_if(producer.visible, [&](const VisibleScope& visible) {
        return visible.queue == queue && scopeCovers(scope, visible.scope);
    });
    producer.visible.push_back({queue, scope});
}

void mergeScope(SyncScope& destination, SyncScope source)
{
    destination.stages = destination.stages | source.stages;
    destination.access = destination.access | source.access;
}

bool mergeState(ResourceState& destination, ResourceState source, RenderGraphResourceType type)
{
    if (destination != source) {
        // Buffers have no image layout. Co-used shader/indirect buffer declarations
        // can share one boundary while retaining their merged stage/access scopes.
        const auto bufferCoUseState = [](ResourceState state) {
            return state == ResourceState::ShaderRead ||
                state == ResourceState::General ||
                state == ResourceState::IndirectArgument;
        };
        if (type != RenderGraphResourceType::Buffer ||
            !bufferCoUseState(destination) || !bufferCoUseState(source)) {
            return false;
        }
        destination = ResourceState::General;
    }
    return true;
}

bool accessReadsPriorData(const GraphAccessUse& use)
{
    if (!use.writes) { return true; }
    if (use.overwrites) { return false; }
    constexpr AccessBits kReadBits =
        AccessBits::ShaderRead | AccessBits::UniformRead | AccessBits::IndirectRead |
        AccessBits::TransferRead | AccessBits::ColorRead | AccessBits::DepthStencilRead |
        AccessBits::AccelerationStructureRead | AccessBits::DecompressionRead |
        AccessBits::DescriptorRead | AccessBits::HostRead | AccessBits::MemoryRead;
    return (static_cast<uint64_t>(use.scope.access) & static_cast<uint64_t>(kReadBits)) != 0;
}

bool stateLayoutCompatibleWithQueueType(ResourceState state, QueueType queueType)
{
    switch (state) {
    case ResourceState::ColorAttachment:
    case ResourceState::DepthStencilAttachment:
        return queueType == QueueType::Graphics;
    case ResourceState::ShaderRead:
        return queueType == QueueType::Graphics || queueType == QueueType::Compute;
    case ResourceState::Undefined:
    case ResourceState::General:
    case ResourceState::TransferSource:
    case ResourceState::TransferDestination:
    case ResourceState::Present:
    default:
        return true;
    }
}

uint32_t effectiveQueueFamily(const GraphAccessPass& pass)
{
    return pass.queueFamily != UINT32_MAX ? pass.queueFamily : pass.queue;
}

Queue* findQueueForFamily(std::span<Queue* const> queues, uint32_t family)
{
    for (Queue* queue : queues) {
        if (queue != nullptr && queue->queueFamilyIdentity() == family) {
            return queue;
        }
    }
    return nullptr;
}

struct SubrangeKey {
    BufferInterval buffer;
    TextureBox texture;
    bool operator==(const SubrangeKey&) const = default;
};

struct EffectiveAccess {
    size_t allocIndex = 0;
    size_t resource = 0;
    BufferInterval bufferRange;
    TextureBox textureBox;
    ResourceState state = ResourceState::Undefined;
    SyncScope scope;
    bool writes = false;
    bool readsPriorData = false;
    bool requireInitialization = false;
    bool hadWriter = false;
};

struct BufferPiece {
    BufferInterval range;
    FrontierState frontier;
};

struct TexturePiece {
    TextureBox box;
    FrontierState frontier;
};

struct BackingAllocation {
    RenderGraphResourceType type = RenderGraphResourceType::Buffer;
    bool exclusiveQueueOwnership = false;
    bool unsizedBuffer = false;
    uint64_t bufferSize = 0;
    uint32_t mipCount = 1;
    uint32_t layerCount = 1;
    TextureAspectBits aspects = TextureAspectBits::Color;
    std::vector<BufferPiece> bufferPieces;
    std::vector<TexturePiece> texturePieces;
    FrontierState wholeFrontier;
};

struct ResourceViewInfo {
    size_t allocIndex = 0;
    BufferInterval bufferView;
    TextureBox textureView;
};

void coalesceBufferPieces(std::vector<BufferPiece>& pieces)
{
    if (pieces.size() < 2) { return; }
    std::sort(pieces.begin(), pieces.end(), [](const BufferPiece& a, const BufferPiece& b) {
        return a.range.begin < b.range.begin;
    });
    size_t write = 0;
    for (size_t i = 0; i < pieces.size(); ++i) {
        if (write > 0 && pieces[write - 1].range.end == pieces[i].range.begin &&
            pieces[write - 1].frontier == pieces[i].frontier) {
            pieces[write - 1].range.end = pieces[i].range.end;
        } else {
            if (write != i) { pieces[write] = std::move(pieces[i]); }
            ++write;
        }
    }
    pieces.resize(write);
}

void coalesceTexturePieces(std::vector<TexturePiece>& pieces)
{
    bool merged = true;
    while (merged) {
        merged = false;
        for (size_t i = 0; i < pieces.size() && !merged; ++i) {
            for (size_t j = i + 1; j < pieces.size(); ++j) {
                TextureBox combined;
                if (pieces[i].frontier == pieces[j].frontier &&
                    tryMergeTextureBoxes(pieces[i].box, pieces[j].box, combined)) {
                    pieces[i].box = combined;
                    pieces.erase(pieces.begin() + static_cast<std::ptrdiff_t>(j));
                    merged = true;
                    break;
                }
            }
        }
    }
}

bool sameBarrierMetadata(const GraphAccessBarrier& a, const GraphAccessBarrier& b)
{
    return a.resource == b.resource &&
        a.before == b.before &&
        a.after == b.after &&
        sameScope(a.beforeScope, b.beforeScope) &&
        sameScope(a.afterScope, b.afterScope) &&
        a.executionOnly == b.executionOnly &&
        a.memoryAliasing == b.memoryAliasing &&
        a.queueOwnership == b.queueOwnership &&
        a.sourceQueueFamily == b.sourceQueueFamily &&
        a.destinationQueueFamily == b.destinationQueueFamily;
}

void coalesceBarriers(std::vector<GraphAccessBarrier>& barriers,
    std::span<const GraphAccessResource> resources)
{
    bool merged = true;
    while (merged) {
        merged = false;
        for (size_t i = 0; i < barriers.size() && !merged; ++i) {
            const auto type = resources[barriers[i].resource].type;
            if (type == RenderGraphResourceType::AccelerationStructure) { continue; }
            for (size_t j = i + 1; j < barriers.size(); ++j) {
                if (!sameBarrierMetadata(barriers[i], barriers[j])) { continue; }
                if (type == RenderGraphResourceType::Buffer) {
                    const auto& a = barriers[i].bufferRange;
                    const auto& b = barriers[j].bufferRange;
                    if (a.size == UINT64_MAX || b.size == UINT64_MAX) { continue; }
                    if (a.offset + a.size == b.offset) {
                        barriers[i].bufferRange.size += b.size;
                        barriers.erase(barriers.begin() + static_cast<std::ptrdiff_t>(j));
                        merged = true;
                        break;
                    }
                    if (b.offset + b.size == a.offset) {
                        barriers[i].bufferRange.offset = b.offset;
                        barriers[i].bufferRange.size += b.size;
                        barriers.erase(barriers.begin() + static_cast<std::ptrdiff_t>(j));
                        merged = true;
                        break;
                    }
                } else if (type == RenderGraphResourceType::Texture2D) {
                    const auto& ra = barriers[i].textureRange;
                    const auto& rb = barriers[j].textureRange;
                    if (ra.mipCount == UINT32_MAX || rb.mipCount == UINT32_MAX ||
                        ra.layerCount == UINT32_MAX || rb.layerCount == UINT32_MAX) {
                        continue;
                    }
                    const TextureBox ba{ra.baseMip, ra.baseMip + ra.mipCount,
                        ra.baseLayer, ra.baseLayer + ra.layerCount, ra.aspects};
                    const TextureBox bb{rb.baseMip, rb.baseMip + rb.mipCount,
                        rb.baseLayer, rb.baseLayer + rb.layerCount, rb.aspects};
                    TextureBox combined;
                    if (tryMergeTextureBoxes(ba, bb, combined)) {
                        barriers[i].textureRange = toSubresourceRange(combined);
                        barriers.erase(barriers.begin() + static_cast<std::ptrdiff_t>(j));
                        merged = true;
                        break;
                    }
                }
            }
        }
    }
}

bool validBindingForCommandBuffer(const CommandBuffer& commands,
    std::span<const GraphAccessBinding> bindings, size_t resource)
{
    if (resource >= bindings.size()) { return false; }
    const auto& binding = bindings[resource];
    if (binding.accelerationStructure || binding.accelerationStructureResource) {
        if (binding.texture || binding.buffer.valid() ||
            (binding.accelerationStructure && binding.accelerationStructureResource) ||
            (binding.accelerationStructureResource &&
                binding.accelerationStructureResource->type != RenderGraphResourceType::AccelerationStructure)) {
            return false;
        }
        const auto* accelerationStructure = binding.accelerationStructureResource
            ? binding.accelerationStructureResource->accelerationStructure
            : binding.accelerationStructure;
        // A graph producer may publish an empty scene after this boundary.
        return !accelerationStructure || (accelerationStructure->valid() &&
            accelerationStructure->deviceIdentity() == commands.deviceIdentity() &&
            accelerationStructure->retainAllocation());
    }
    if (binding.texture) {
        return !binding.buffer.valid() && binding.mipCount != 0 && binding.layerCount != 0 &&
            binding.texture->deviceIdentity() == commands.deviceIdentity() &&
            binding.texture->retainAllocation() &&
            binding.mipCount <= binding.texture->desc().mipCount &&
            binding.layerCount <= binding.texture->desc().layerCount;
    }
    return binding.buffer.valid() && binding.buffer.size() != 0 &&
        binding.buffer.deviceIdentity() == commands.deviceIdentity();
}

Result<TextureSubresourceRange> resolveRecordingTextureRange(
    const GraphAccessTextureSubresourceRange& range, const GraphAccessBinding& binding)
{
    if (range.baseMip >= binding.mipCount || range.baseLayer >= binding.layerCount) {
        return makeError(Error::InvalidArgument);
    }
    const uint32_t mipCount = range.mipCount == UINT32_MAX
        ? binding.mipCount - range.baseMip
        : range.mipCount;
    const uint32_t layerCount = range.layerCount == UINT32_MAX
        ? binding.layerCount - range.baseLayer
        : range.layerCount;
    const TextureSubresourceRange native{
        .baseMip = range.baseMip,
        .mipCount = mipCount,
        .baseLayer = range.baseLayer,
        .layerCount = layerCount,
    };
    if (!native.valid(binding.mipCount, binding.layerCount)) {
        return makeError(Error::InvalidArgument);
    }
    return native;
}

Result<BufferSlice> resolveRecordingBufferSlice(
    const BufferRange& barrierRange, const BufferSlice& bindingSlice)
{
    if (barrierRange == BufferRange{}) {
        return bindingSlice;
    }
    if (barrierRange.offset < bindingSlice.offset()) {
        return makeError(Error::InvalidArgument);
    }
    const uint64_t relativeOffset = barrierRange.offset - bindingSlice.offset();
    if (relativeOffset >= bindingSlice.size()) {
        return makeError(Error::InvalidArgument);
    }
    const uint64_t size = barrierRange.size == UINT64_MAX
        ? bindingSlice.size() - relativeOffset
        : barrierRange.size;
    if (size == 0 || size > bindingSlice.size() - relativeOffset) {
        return makeError(Error::InvalidArgument);
    }
    return bindingSlice.subslice({relativeOffset, size});
}

} // namespace

SyncScope scopeForGraphAccess(RenderGraphResourceAccess access, RenderGraphPassKind kind)
{
    const PipelineStageBits shaderStages = kind == RenderGraphPassKind::Compute
        ? PipelineStageBits::ComputeShader
        : kind == RenderGraphPassKind::RayTracing
            ? PipelineStageBits::RayTracingShader
        : kind == RenderGraphPassKind::Raster
            ? PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader
            : PipelineStageBits::AllCommands;
    switch (access) {
    case RenderGraphResourceAccess::AccelerationStructureBuildRead:
        return {PipelineStageBits::AccelerationStructureBuild, AccessBits::AccelerationStructureRead};
    case RenderGraphResourceAccess::BufferAccelerationStructureBuildRead:
        return {PipelineStageBits::AccelerationStructureBuild, AccessBits::ShaderRead};
    case RenderGraphResourceAccess::AccelerationStructureBuildWrite:
        return {PipelineStageBits::AccelerationStructureBuild, AccessBits::AccelerationStructureWrite};
    case RenderGraphResourceAccess::AccelerationStructureBuildReadWrite:
    case RenderGraphResourceAccess::BufferAccelerationStructureScratchReadWrite:
        return {PipelineStageBits::AccelerationStructureBuild,
            AccessBits::AccelerationStructureRead | AccessBits::AccelerationStructureWrite};
    case RenderGraphResourceAccess::AccelerationStructureShaderRead:
        return {shaderStages, AccessBits::AccelerationStructureRead};
    case RenderGraphResourceAccess::TextureSampleRead:
    case RenderGraphResourceAccess::TextureSampleReadGeneral:
    case RenderGraphResourceAccess::BufferShaderRead:
        return {shaderStages, AccessBits::ShaderRead};
    case RenderGraphResourceAccess::TextureStorageRead:
    case RenderGraphResourceAccess::BufferStorageRead:
        return {shaderStages, kind == RenderGraphPassKind::Unsafe
            ? AccessBits::ShaderRead | AccessBits::MemoryRead : AccessBits::ShaderRead};
    case RenderGraphResourceAccess::TextureStorageWrite:
    case RenderGraphResourceAccess::BufferStorageWrite:
        return {shaderStages, kind == RenderGraphPassKind::Unsafe
            ? AccessBits::ShaderWrite | AccessBits::MemoryWrite : AccessBits::ShaderWrite};
    case RenderGraphResourceAccess::TextureStorageReadWrite:
    case RenderGraphResourceAccess::BufferStorageReadWrite:
        // Opaque SDK operations may also copy, fill or consume indirect data.
        // Keep explicit shader bits for permission subsets and conservatively
        // cover those hidden operations at the declared General boundary.
        return {shaderStages, kind == RenderGraphPassKind::Unsafe
            ? AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::MemoryRead | AccessBits::MemoryWrite
            : AccessBits::ShaderRead | AccessBits::ShaderWrite};
    case RenderGraphResourceAccess::BufferConstantRead:
        return {shaderStages, AccessBits::UniformRead};
    case RenderGraphResourceAccess::BufferIndirectRead:
        return {PipelineStageBits::DrawIndirect, AccessBits::IndirectRead};
    case RenderGraphResourceAccess::TextureColorWrite:
        return {PipelineStageBits::ColorAttachment, AccessBits::ColorRead | AccessBits::ColorWrite};
    case RenderGraphResourceAccess::TextureDepthStencilWrite:
        return {PipelineStageBits::DepthStencil, AccessBits::DepthStencilRead | AccessBits::DepthStencilWrite};
    case RenderGraphResourceAccess::TextureTransferRead:
    case RenderGraphResourceAccess::BufferTransferRead:
        return {PipelineStageBits::Transfer, AccessBits::TransferRead};
    case RenderGraphResourceAccess::TextureTransferWrite:
    case RenderGraphResourceAccess::BufferTransferWrite:
        return {PipelineStageBits::Transfer, AccessBits::TransferWrite};
    case RenderGraphResourceAccess::None:
        return {PipelineStageBits::AllCommands, AccessBits::None};
    }
    return {};
}

GraphAccessUse declaredGraphAccess(size_t resource, RenderGraphResourceAccess access, RenderGraphPassKind kind)
{
    return {resource, stateForAccess(access), scopeForGraphAccess(access, kind), accessWrites(access)};
}

GraphAccessUse declaredGraphBufferRangeAccess(
    size_t resource,
    RenderGraphResourceAccess access,
    RenderGraphPassKind kind,
    BufferRange range,
    bool overwrites)
{
    GraphAccessUse use = declaredGraphAccess(resource, access, kind);
    use.bufferRange = range;
    use.overwrites = overwrites;
    return use;
}

Result<GraphAccessUse> declaredGraphBufferSliceAccess(
    size_t resource,
    const BufferSlice& baseSlice,
    const BufferSlice& accessedSlice,
    RenderGraphResourceAccess access,
    RenderGraphPassKind kind,
    bool overwrites)
{
    if (!baseSlice.valid() || !accessedSlice.valid() || accessedSlice.size() == 0 ||
        baseSlice.allocationIdentity() != accessedSlice.allocationIdentity() ||
        accessedSlice.offset() < baseSlice.offset()) {
        return makeError(Error::InvalidArgument);
    }
    const uint64_t relativeOffset = accessedSlice.offset() - baseSlice.offset();
    if (relativeOffset >= baseSlice.size() ||
        accessedSlice.size() > baseSlice.size() - relativeOffset) {
        return makeError(Error::InvalidArgument);
    }
    return declaredGraphBufferRangeAccess(
        resource, access, kind, {relativeOffset, accessedSlice.size()}, overwrites);
}

GraphAccessUse declaredGraphTextureSubresourceAccess(
    size_t resource,
    RenderGraphResourceAccess access,
    RenderGraphPassKind kind,
    GraphAccessTextureSubresourceRange range,
    bool overwrites)
{
    GraphAccessUse use = declaredGraphAccess(resource, access, kind);
    use.textureRange = range;
    use.overwrites = overwrites;
    return use;
}

void captureGraphAccessBoundary(const GraphAccessPassPlan& pass, std::span<const uint64_t> resourceIds,
    std::vector<RenderGraphExecutionUseSnapshot>& uses,
    std::vector<RenderGraphExecutionBarrierSnapshot>& barriers)
{
    for (const auto& use : pass.uses) {
        uses.push_back({.resourceId = resourceIds[use.resource], .state = use.state,
            .scope = use.scope, .exclusive = use.writes});
    }
    for (const auto& barrier : pass.barriers) {
        barriers.push_back({resourceIds[barrier.resource], barrier.before, barrier.after,
            barrier.beforeScope, barrier.afterScope, barrier.executionOnly, barrier.memoryAliasing});
    }
    for (const auto& barrier : pass.postBarriers) {
        barriers.push_back({resourceIds[barrier.resource], barrier.before, barrier.after,
            barrier.beforeScope, barrier.afterScope, barrier.executionOnly, barrier.memoryAliasing});
    }
}

void captureGraphDeclaredAccess(RenderGraphExecutionUseSnapshot& use, RenderGraphResourceAccess access)
{
    // Declarations carry data access. Planner scopes additionally include image
    // layout writes and conservative restore boundaries; those are not data RW.
    const auto scope = scopeForGraphAccess(access, RenderGraphPassKind::Compute);
    constexpr auto reads = AccessBits::ShaderRead | AccessBits::UniformRead | AccessBits::TransferRead |
        AccessBits::ColorRead | AccessBits::DepthStencilRead | AccessBits::IndirectRead | AccessBits::AccelerationStructureRead;
    constexpr auto writes = AccessBits::ShaderWrite | AccessBits::TransferWrite | AccessBits::ColorWrite |
        AccessBits::DepthStencilWrite | AccessBits::AccelerationStructureWrite;
    use.reads |= (uint64_t(scope.access) & uint64_t(reads)) != 0;
    use.writes |= (uint64_t(scope.access) & uint64_t(writes)) != 0;
}

SynchronizationStats synchronizationDelta(SynchronizationStats before, SynchronizationStats after)
{
    return {after.calls - before.calls, after.memoryBarriers - before.memoryBarriers,
        after.imageTransitions - before.imageTransitions, after.coalescedResources - before.coalescedResources};
}

Result<GraphAccessBinding> bindGraphAccessResource(const RenderGraphResource& resource)
{
    if (resource.type == RenderGraphResourceType::AccelerationStructure) {
        if (resource.texture || resource.buffer ||
            (resource.accelerationStructure && !resource.accelerationStructure->valid())) {
            return makeError(Error::InvalidArgument);
        }
        return GraphAccessBinding{.accelerationStructureResource = &resource};
    }
    if (resource.type == RenderGraphResourceType::Texture2D) {
        if (!resource.texture || resource.buffer || resource.accelerationStructure ||
            !resource.desc.mipCount || !resource.desc.layerCount) {
            return makeError(Error::InvalidArgument);
        }
        return GraphAccessBinding{.texture = resource.texture,
            .mipCount = resource.desc.mipCount, .layerCount = resource.desc.layerCount};
    }
    if (resource.type != RenderGraphResourceType::Buffer || !resource.buffer ||
        resource.texture || resource.accelerationStructure || !resource.bufferDesc.size) {
        return makeError(Error::InvalidArgument);
    }
    auto slice = resource.buffer->slice({0, resource.bufferDesc.size});
    if (!slice) { return makeError(slice.error()); }
    return GraphAccessBinding{.buffer = std::move(*slice)};
}

Result<GraphAccessResource> makeGraphAccessBufferResource(
    const BufferSlice& slice,
    ResourceState state,
    SyncScope scope,
    bool exclusiveQueueOwnership,
    uint32_t initialQueueFamily,
    bool requireInitialization)
{
    if (!slice.valid() || slice.size() == 0 || slice.allocationDesc().size == 0) {
        return makeError(Error::InvalidArgument);
    }
    uint64_t allocationId = slice.memoryInfo().allocationId;
    if (allocationId == 0) {
        allocationId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(slice.allocationIdentity()));
    }
    return GraphAccessResource{
        .type = RenderGraphResourceType::Buffer,
        .state = state,
        .scope = scope,
        .allocationId = allocationId,
        .bufferSize = slice.allocationDesc().size,
        .bufferRange = {slice.offset(), slice.size()},
        .exclusiveQueueOwnership = exclusiveQueueOwnership,
        .initialQueueFamily = initialQueueFamily,
        .requireInitialization = requireInitialization,
    };
}

Result<> recordGraphAccessBarriers(CommandBuffer& commands, const GraphAccessPassPlan& pass,
    std::span<const GraphAccessBinding> bindings, std::span<Queue* const> queues)
{
    // Validate the complete boundary before recording any barrier or retaining
    // allocations. Each binding represents exactly one native resource kind.
    for (const auto& use : pass.uses) {
        if (!validBindingForCommandBuffer(commands, bindings, use.resource)) {
            return makeError(Error::InvalidArgument);
        }
    }
    for (const auto& barrier : pass.barriers) {
        if (!validBindingForCommandBuffer(commands, bindings, barrier.resource) ||
            barrier.queueOwnership == GraphAccessQueueOwnershipOp::Release) {
            return makeError(Error::InvalidArgument);
        }
    }

    std::vector<TextureBarrierDesc> textures;
    std::vector<MemoryBarrierDesc> memory;
    std::vector<MemoryBarrierDesc> aliasMemory;
    std::vector<AccelerationStructureBarrierDesc> accelerationStructures;
    std::vector<TextureQueueOwnershipBarrierDesc> acquireTextures;
    std::vector<BufferQueueOwnershipBarrierDesc> acquireBuffers;

    for (const auto& barrier : pass.barriers) {
        const auto& binding = bindings[barrier.resource];
        const auto* accelerationStructure = binding.accelerationStructureResource
            ? binding.accelerationStructureResource->accelerationStructure
            : binding.accelerationStructure;
        if (barrier.memoryAliasing) {
            aliasMemory.push_back({barrier.beforeScope, barrier.afterScope});
        } else if (barrier.queueOwnership == GraphAccessQueueOwnershipOp::Acquire) {
            Queue* sourceQueue = findQueueForFamily(queues, barrier.sourceQueueFamily);
            Queue* destinationQueue = findQueueForFamily(queues, barrier.destinationQueueFamily);
            if (!sourceQueue || !destinationQueue) {
                return makeError(Error::InvalidArgument);
            }
            if (binding.texture) {
                auto range = resolveRecordingTextureRange(barrier.textureRange, binding);
                if (!range) { return makeError(range.error()); }
                acquireTextures.push_back({
                    .texture = binding.texture,
                    .oldLayout = textureLayoutForResourceState(barrier.before),
                    .newLayout = textureLayoutForResourceState(barrier.after),
                    .sourceQueue = sourceQueue,
                    .destinationQueue = destinationQueue,
                    .before = barrier.beforeScope,
                    .after = barrier.afterScope,
                    .range = *range,
                });
            } else if (binding.buffer.valid()) {
                auto slice = resolveRecordingBufferSlice(barrier.bufferRange, binding.buffer);
                if (!slice) { return makeError(slice.error()); }
                acquireBuffers.push_back({
                    .buffer = std::move(*slice),
                    .sourceQueue = sourceQueue,
                    .destinationQueue = destinationQueue,
                    .before = barrier.beforeScope,
                    .after = barrier.afterScope,
                });
            } else {
                return makeError(Error::InvalidArgument);
            }
        } else if (accelerationStructure && !barrier.executionOnly) {
            accelerationStructures.push_back({const_cast<RayTracingAccelerationStructure*>(accelerationStructure),
                barrier.beforeScope, barrier.afterScope});
        } else if (binding.texture && !barrier.executionOnly) {
            auto range = resolveRecordingTextureRange(barrier.textureRange, binding);
            if (!range) { return makeError(range.error()); }
            textures.push_back({
                .texture = binding.texture,
                .oldLayout = textureLayoutForResourceState(barrier.before),
                .newLayout = textureLayoutForResourceState(barrier.after),
                .before = barrier.beforeScope,
                .after = barrier.afterScope,
                .range = *range,
            });
        } else {
            // Buffers and execution-only dependencies need no image transition.
            memory.push_back({barrier.beforeScope, barrier.afterScope});
        }
    }

    for (const auto& use : pass.uses) {
        const auto& binding = bindings[use.resource];
        const auto* accelerationStructure = binding.accelerationStructureResource
            ? binding.accelerationStructureResource->accelerationStructure
            : binding.accelerationStructure;
        if (binding.accelerationStructure || binding.accelerationStructureResource) {
            if (!accelerationStructure) { continue; }
            auto retained = commands.retainResource(accelerationStructure->retainAllocation());
            if (!retained) { return retained; }
        } else if (binding.buffer.valid()) {
            auto retained = commands.retainResource(binding.buffer.retainAllocation());
            if (!retained) { return retained; }
        } else {
            auto retained = commands.retainResource(binding.texture->retainAllocation());
            if (!retained) { return retained; }
        }
    }

    // Complete the previous physical occupant before the next resource's first
    // access. Images additionally discard layouts; buffers need no transition.
    if (!aliasMemory.empty()) {
        auto result = commands.synchronize({.memory = aliasMemory});
        if (!result) { return result; }
    }
    // Acquire exclusive queue-family ownership before any same-family layout
    // transition or local barrier on the destination queue.
    if (!acquireTextures.empty() || !acquireBuffers.empty()) {
        auto result = commands.synchronizeQueueOwnership({
            .textures = acquireTextures,
            .buffers = acquireBuffers,
        });
        if (!result) { return result; }
    }
    return commands.synchronize({
        .textures = textures,
        .memory = memory,
        .accelerationStructures = accelerationStructures,
    });
}

Result<> recordGraphAccessPostBarriers(CommandBuffer& commands, const GraphAccessPassPlan& pass,
    std::span<const GraphAccessBinding> bindings, std::span<Queue* const> queues)
{
    if (pass.postBarriers.empty()) {
        return {};
    }
    for (const auto& barrier : pass.postBarriers) {
        if (!validBindingForCommandBuffer(commands, bindings, barrier.resource) ||
            barrier.queueOwnership == GraphAccessQueueOwnershipOp::Acquire) {
            return makeError(Error::InvalidArgument);
        }
    }

    std::vector<TextureBarrierDesc> preReleaseTextures;
    std::vector<MemoryBarrierDesc> preReleaseMemory;
    std::vector<TextureQueueOwnershipBarrierDesc> releaseTextures;
    std::vector<BufferQueueOwnershipBarrierDesc> releaseBuffers;

    for (const auto& barrier : pass.postBarriers) {
        const auto& binding = bindings[barrier.resource];
        if (barrier.queueOwnership == GraphAccessQueueOwnershipOp::Release) {
            Queue* sourceQueue = findQueueForFamily(queues, barrier.sourceQueueFamily);
            Queue* destinationQueue = findQueueForFamily(queues, barrier.destinationQueueFamily);
            if (!sourceQueue || !destinationQueue) {
                return makeError(Error::InvalidArgument);
            }
            if (binding.texture) {
                auto range = resolveRecordingTextureRange(barrier.textureRange, binding);
                if (!range) { return makeError(range.error()); }
                releaseTextures.push_back({
                    .texture = binding.texture,
                    .oldLayout = textureLayoutForResourceState(barrier.before),
                    .newLayout = textureLayoutForResourceState(barrier.after),
                    .sourceQueue = sourceQueue,
                    .destinationQueue = destinationQueue,
                    .before = barrier.beforeScope,
                    .after = barrier.afterScope,
                    .range = *range,
                });
            } else if (binding.buffer.valid()) {
                auto slice = resolveRecordingBufferSlice(barrier.bufferRange, binding.buffer);
                if (!slice) { return makeError(slice.error()); }
                releaseBuffers.push_back({
                    .buffer = std::move(*slice),
                    .sourceQueue = sourceQueue,
                    .destinationQueue = destinationQueue,
                    .before = barrier.beforeScope,
                    .after = barrier.afterScope,
                });
            } else {
                return makeError(Error::InvalidArgument);
            }
        } else if (binding.texture && !barrier.executionOnly) {
            auto range = resolveRecordingTextureRange(barrier.textureRange, binding);
            if (!range) { return makeError(range.error()); }
            preReleaseTextures.push_back({
                .texture = binding.texture,
                .oldLayout = textureLayoutForResourceState(barrier.before),
                .newLayout = textureLayoutForResourceState(barrier.after),
                .before = barrier.beforeScope,
                .after = barrier.afterScope,
                .range = *range,
            });
        } else {
            preReleaseMemory.push_back({barrier.beforeScope, barrier.afterScope});
        }
    }

    // Perform any queue-compatible pre-release layout transitions first, then
    // emit the exclusive queue-family ownership release barriers.
    if (!preReleaseTextures.empty() || !preReleaseMemory.empty()) {
        auto result = commands.synchronize({
            .textures = preReleaseTextures,
            .memory = preReleaseMemory,
        });
        if (!result) { return result; }
    }
    if (!releaseTextures.empty() || !releaseBuffers.empty()) {
        return commands.synchronizeQueueOwnership({
            .textures = releaseTextures,
            .buffers = releaseBuffers,
        });
    }
    return {};
}

Result<GraphAccessPlan> buildGraphAccessPlan(
    std::span<const GraphAccessResource> resources,
    std::span<const GraphAccessPass> passes,
    GraphAccessPlanMode mode)
{
    return buildGraphAccessPlan(resources, passes, mode, {});
}

Result<GraphAccessPlan> buildGraphAccessPlan(
    std::span<const GraphAccessResource> resources,
    std::span<const GraphAccessPass> passes,
    GraphAccessPlanMode mode,
    const GraphAccessPlanOptions& options)
{
    // Step 1: Validate resources and group logical views by backing allocationId.
    std::vector<BackingAllocation> allocations;
    std::vector<ResourceViewInfo> views(resources.size());
    std::unordered_map<uint64_t, size_t> allocationById;
    allocations.reserve(resources.size());

    for (size_t index = 0; index < resources.size(); ++index) {
        const auto& resource = resources[index];
        ResourceViewInfo& view = views[index];

        if (resource.type == RenderGraphResourceType::Buffer) {
            if (resource.bufferSize == 0) {
                if (resource.bufferRange != BufferRange{}) {
                    return makeError(Error::InvalidArgument);
                }
                view.bufferView = {0, UINT64_MAX};
            } else {
                auto resolved = resource.bufferRange.resolve(resource.bufferSize);
                if (!resolved || resolved->size == 0) {
                    return makeError(Error::InvalidArgument);
                }
                view.bufferView = {resolved->offset, resolved->offset + resolved->size};
            }
        } else if (resource.type == RenderGraphResourceType::Texture2D) {
            if (resource.mipCount == 0 || resource.layerCount == 0 ||
                resource.aspects == TextureAspectBits::None ||
                (resource.aspects & ~kKnownTextureAspects) != TextureAspectBits::None) {
                return makeError(Error::InvalidArgument);
            }
            const TextureBox backingBox{0, resource.mipCount, 0, resource.layerCount, resource.aspects};
            auto resolved = resolveTextureBox(resource.textureRange, backingBox);
            if (!resolved) { return makeError(resolved.error()); }
            view.textureView = *resolved;
        } else if (resource.type == RenderGraphResourceType::AccelerationStructure) {
            if (resource.bufferRange != BufferRange{} ||
                !resource.textureRange.isWholeResource() ||
                resource.exclusiveQueueOwnership) {
                return makeError(Error::InvalidArgument);
            }
        } else {
            return makeError(Error::InvalidArgument);
        }

        size_t allocIndex = allocations.size();
        if (resource.allocationId != 0) {
            const auto found = allocationById.find(resource.allocationId);
            if (found != allocationById.end()) {
                allocIndex = found->second;
                auto& existing = allocations[allocIndex];
                if (existing.type != resource.type ||
                    existing.exclusiveQueueOwnership != resource.exclusiveQueueOwnership) {
                    return makeError(Error::InvalidArgument);
                }
                if (resource.type == RenderGraphResourceType::Buffer) {
                    if (existing.unsizedBuffer != (resource.bufferSize == 0)) {
                        return makeError(Error::InvalidArgument);
                    }
                    existing.bufferSize = std::max(existing.bufferSize, resource.bufferSize);
                } else if (resource.type == RenderGraphResourceType::Texture2D) {
                    if (existing.mipCount != resource.mipCount ||
                        existing.layerCount != resource.layerCount ||
                        existing.aspects != resource.aspects) {
                        return makeError(Error::InvalidArgument);
                    }
                }
            } else {
                allocationById.emplace(resource.allocationId, allocIndex);
                allocations.push_back({
                    .type = resource.type,
                    .exclusiveQueueOwnership = resource.exclusiveQueueOwnership,
                    .unsizedBuffer = resource.type == RenderGraphResourceType::Buffer && resource.bufferSize == 0,
                    .bufferSize = resource.bufferSize,
                    .mipCount = resource.mipCount,
                    .layerCount = resource.layerCount,
                    .aspects = resource.aspects,
                });
            }
        } else {
            allocations.push_back({
                .type = resource.type,
                .exclusiveQueueOwnership = resource.exclusiveQueueOwnership,
                .unsizedBuffer = resource.type == RenderGraphResourceType::Buffer && resource.bufferSize == 0,
                .bufferSize = resource.bufferSize,
                .mipCount = resource.mipCount,
                .layerCount = resource.layerCount,
                .aspects = resource.aspects,
            });
        }
        view.allocIndex = allocIndex;
    }

    // Initialize backing allocation domains.
    for (auto& alloc : allocations) {
        if (alloc.type == RenderGraphResourceType::Buffer) {
            const uint64_t domainEnd = alloc.unsizedBuffer ? UINT64_MAX : alloc.bufferSize;
            alloc.bufferPieces.push_back({.range = {0, domainEnd}});
        } else if (alloc.type == RenderGraphResourceType::Texture2D) {
            alloc.texturePieces.push_back({.box = {0, alloc.mipCount, 0, alloc.layerCount, alloc.aspects}});
        }
    }

    // Apply each resource view's initial state and verify overlapping views agree.
    const auto makeInitialFrontier = [](const GraphAccessResource& resource) {
        FrontierState state;
        state.state = resource.state;
        state.initialized = resource.state != ResourceState::Undefined;
        state.initialAssigned = true;
        state.initialState = resource.state;
        state.initialScope = resource.scope;
        state.initialBoundarySynchronized = resource.boundarySynchronized;
        state.initialQueueFamily = resource.initialQueueFamily;
        state.ownerFamily = resource.exclusiveQueueOwnership ? resource.initialQueueFamily : UINT32_MAX;
        state.ownerPass = kInitialAccess;
        if (resource.state != ResourceState::Undefined && !resource.boundarySynchronized) {
            SyncScope scope = resource.scope;
            if (scope.stages == PipelineStageBits::None) {
                scope = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite};
            }
            state.writer = MemoryProducer{
                .event = {.pass = kInitialAccess, .queue = 0, .queueFamily = resource.initialQueueFamily, .scope = scope},
            };
        }
        return state;
    };

    for (size_t index = 0; index < resources.size(); ++index) {
        const auto& resource = resources[index];
        const auto& view = views[index];
        auto& alloc = allocations[view.allocIndex];
        const FrontierState initFrontier = makeInitialFrontier(resource);

        if (alloc.type == RenderGraphResourceType::Buffer) {
            std::vector<BufferPiece> next;
            next.reserve(alloc.bufferPieces.size() + 2);
            for (const auto& piece : alloc.bufferPieces) {
                if (!overlaps(piece.range, view.bufferView)) {
                    next.push_back(piece);
                    continue;
                }
                const BufferInterval ov = intersect(piece.range, view.bufferView);
                if (piece.range.begin < ov.begin) {
                    next.push_back({{piece.range.begin, ov.begin}, piece.frontier});
                }
                if (piece.frontier.initialAssigned) {
                    if (!piece.frontier.sameInitialMetadata(initFrontier)) {
                        return makeError(Error::InvalidArgument);
                    }
                    next.push_back({ov, piece.frontier});
                } else {
                    next.push_back({ov, initFrontier});
                }
                if (ov.end < piece.range.end) {
                    next.push_back({{ov.end, piece.range.end}, piece.frontier});
                }
            }
            alloc.bufferPieces = std::move(next);
            coalesceBufferPieces(alloc.bufferPieces);
        } else if (alloc.type == RenderGraphResourceType::Texture2D) {
            std::vector<TexturePiece> next;
            next.reserve(alloc.texturePieces.size() + 6);
            std::vector<TextureBox> remainders;
            for (const auto& piece : alloc.texturePieces) {
                if (!overlaps(piece.box, view.textureView)) {
                    next.push_back(piece);
                    continue;
                }
                remainders.clear();
                subtractTextureBox(piece.box, view.textureView, remainders);
                for (const auto& rem : remainders) {
                    next.push_back({rem, piece.frontier});
                }
                const TextureBox ov = intersect(piece.box, view.textureView);
                if (piece.frontier.initialAssigned) {
                    if (!piece.frontier.sameInitialMetadata(initFrontier)) {
                        return makeError(Error::InvalidArgument);
                    }
                    next.push_back({ov, piece.frontier});
                } else {
                    next.push_back({ov, initFrontier});
                }
            }
            alloc.texturePieces = std::move(next);
            coalesceTexturePieces(alloc.texturePieces);
        } else {
            if (alloc.wholeFrontier.initialAssigned) {
                if (!alloc.wholeFrontier.sameInitialMetadata(initFrontier)) {
                    return makeError(Error::InvalidArgument);
                }
            } else {
                alloc.wholeFrontier = initFrontier;
            }
        }
    }

    // Step 2: Validate every pass's uses and build pairwise-disjoint per-pass
    // effective piece accesses (and merged planned.uses).
    GraphAccessPlan result;
    result.passes.resize(passes.size());
    std::vector<std::vector<EffectiveAccess>> passAccesses(passes.size());

    for (size_t passIndex = 0; passIndex < passes.size(); ++passIndex) {
        const auto& pass = passes[passIndex];
        auto& planned = result.passes[passIndex];
        planned.uses.reserve(pass.uses.size());
        std::vector<SubrangeKey> plannedUseKeys;
        plannedUseKeys.reserve(pass.uses.size());

        // Per-allocation disjoint pieces within this single pass.
        std::unordered_map<size_t, std::vector<EffectiveAccess>> perAlloc;

        for (const auto& use : pass.uses) {
            if (use.resource >= resources.size() || use.scope.stages == PipelineStageBits::None) {
                return makeError(Error::InvalidArgument);
            }
            const auto& resource = resources[use.resource];
            const auto& view = views[use.resource];
            const auto& alloc = allocations[view.allocIndex];

            BufferInterval resolvedBuffer;
            TextureBox resolvedTexture;
            if (alloc.type == RenderGraphResourceType::Buffer) {
                if (alloc.unsizedBuffer) {
                    if (use.bufferRange != BufferRange{}) {
                        return makeError(Error::InvalidArgument);
                    }
                    resolvedBuffer = {0, UINT64_MAX};
                } else {
                    const uint64_t viewSize = view.bufferView.end - view.bufferView.begin;
                    auto resolved = use.bufferRange.resolve(viewSize);
                    if (!resolved || resolved->size == 0) {
                        return makeError(Error::InvalidArgument);
                    }
                    resolvedBuffer = {
                        view.bufferView.begin + resolved->offset,
                        view.bufferView.begin + resolved->offset + resolved->size,
                    };
                }
            } else if (alloc.type == RenderGraphResourceType::Texture2D) {
                auto resolved = resolveTextureBox(use.textureRange, view.textureView);
                if (!resolved) { return makeError(resolved.error()); }
                resolvedTexture = *resolved;
            } else {
                if (use.bufferRange != BufferRange{} || !use.textureRange.isWholeResource()) {
                    return makeError(Error::InvalidArgument);
                }
            }

            // Merge identical (resource, subrange) entries in planned.uses for
            // backward compatibility with same-resource alias declarations.
            const SubrangeKey key{resolvedBuffer, resolvedTexture};
            size_t existingUseIndex = SIZE_MAX;
            for (size_t u = 0; u < planned.uses.size(); ++u) {
                if (planned.uses[u].resource == use.resource && plannedUseKeys[u] == key) {
                    existingUseIndex = u;
                    break;
                }
            }
            if (existingUseIndex == SIZE_MAX) {
                planned.uses.push_back(use);
                plannedUseKeys.push_back(key);
            } else {
                auto& dstUse = planned.uses[existingUseIndex];
                if (options.validatePassOrdering && dstUse.writes && use.writes) {
                    return makeError(Error::InvalidArgument);
                }
                if (!mergeState(dstUse.state, use.state, alloc.type)) {
                    return makeError(Error::InvalidArgument);
                }
                mergeScope(dstUse.scope, use.scope);
                dstUse.overwrites = !accessReadsPriorData(dstUse) && !accessReadsPriorData(use) &&
                    (dstUse.overwrites || use.overwrites);
                dstUse.writes |= use.writes;
            }

            // Insert into pairwise-disjoint effective piece list for this allocation.
            auto& pieces = perAlloc[view.allocIndex];
            const bool useReadsPrior = accessReadsPriorData(use);

            if (alloc.type == RenderGraphResourceType::Buffer) {
                std::vector<EffectiveAccess> next;
                next.reserve(pieces.size() + 2);
                std::vector<BufferInterval> pending{resolvedBuffer};
                for (const auto& existing : pieces) {
                    std::vector<BufferInterval> nextPending;
                    std::vector<BufferInterval> activeExisting{existing.bufferRange};
                    for (const auto& seg : pending) {
                        std::vector<BufferInterval> nextActiveExisting;
                        bool segTouched = false;
                        std::vector<BufferInterval> segParts{seg};
                        for (const auto& eRange : activeExisting) {
                            std::vector<BufferInterval> nextSegParts;
                            bool eTouched = false;
                            for (const auto& sRange : segParts) {
                                if (!overlaps(eRange, sRange)) {
                                    nextSegParts.push_back(sRange);
                                    continue;
                                }
                                eTouched = true;
                                segTouched = true;
                                const bool exactSameResourceRange =
                                    existing.resource == use.resource && existing.bufferRange == resolvedBuffer;
                                if (existing.hadWriter && use.writes &&
                                    (!exactSameResourceRange || options.validatePassOrdering)) {
                                    return makeError(Error::InvalidArgument);
                                }
                                ResourceState mergedState = existing.state;
                                if (!mergeState(mergedState, use.state, alloc.type)) {
                                    return makeError(Error::InvalidArgument);
                                }
                                const BufferInterval ov = intersect(eRange, sRange);
                                EffectiveAccess combined = existing;
                                combined.bufferRange = ov;
                                combined.state = mergedState;
                                mergeScope(combined.scope, use.scope);
                                combined.writes = existing.writes || use.writes;
                                combined.readsPriorData = existing.readsPriorData || useReadsPrior;
                                combined.requireInitialization =
                                    existing.requireInitialization || resource.requireInitialization;
                                combined.hadWriter = existing.hadWriter || use.writes;
                                next.push_back(combined);

                                if (eRange.begin < ov.begin) {
                                    nextActiveExisting.push_back({eRange.begin, ov.begin});
                                }
                                if (ov.end < eRange.end) {
                                    nextActiveExisting.push_back({ov.end, eRange.end});
                                }
                                if (sRange.begin < ov.begin) {
                                    nextSegParts.push_back({sRange.begin, ov.begin});
                                }
                                if (ov.end < sRange.end) {
                                    nextSegParts.push_back({ov.end, sRange.end});
                                }
                            }
                            if (!eTouched) {
                                nextActiveExisting.push_back(eRange);
                            }
                            segParts = std::move(nextSegParts);
                        }
                        activeExisting = std::move(nextActiveExisting);
                        if (segTouched) {
                            for (const auto& rem : segParts) {
                                nextPending.push_back(rem);
                            }
                        } else {
                            nextPending.push_back(seg);
                        }
                    }
                    for (const auto& rem : activeExisting) {
                        auto copy = existing;
                        copy.bufferRange = rem;
                        next.push_back(copy);
                    }
                    pending = std::move(nextPending);
                }
                for (const auto& rem : pending) {
                    next.push_back({
                        .allocIndex = view.allocIndex,
                        .resource = use.resource,
                        .bufferRange = rem,
                        .state = use.state,
                        .scope = use.scope,
                        .writes = use.writes,
                        .readsPriorData = useReadsPrior,
                        .requireInitialization = resource.requireInitialization,
                        .hadWriter = use.writes,
                    });
                }
                pieces = std::move(next);
            } else if (alloc.type == RenderGraphResourceType::Texture2D) {
                std::vector<EffectiveAccess> next;
                next.reserve(pieces.size() + 6);
                std::vector<TextureBox> pending{resolvedTexture};
                std::vector<TextureBox> existingRem;
                std::vector<TextureBox> segRem;
                for (const auto& existing : pieces) {
                    std::vector<TextureBox> nextPending;
                    std::vector<TextureBox> activeExisting{existing.textureBox};
                    for (const auto& seg : pending) {
                        std::vector<TextureBox> nextActiveExisting;
                        bool segTouched = false;
                        std::vector<TextureBox> segParts{seg};
                        for (const auto& eBox : activeExisting) {
                            std::vector<TextureBox> nextSegParts;
                            bool eTouched = false;
                            for (const auto& sBox : segParts) {
                                if (!overlaps(eBox, sBox)) {
                                    nextSegParts.push_back(sBox);
                                    continue;
                                }
                                eTouched = true;
                                segTouched = true;
                                const bool exactSameResourceRange =
                                    existing.resource == use.resource && existing.textureBox == resolvedTexture;
                                if (existing.hadWriter && use.writes &&
                                    (!exactSameResourceRange || options.validatePassOrdering)) {
                                    return makeError(Error::InvalidArgument);
                                }
                                ResourceState mergedState = existing.state;
                                if (!mergeState(mergedState, use.state, alloc.type)) {
                                    return makeError(Error::InvalidArgument);
                                }
                                const TextureBox ov = intersect(eBox, sBox);
                                EffectiveAccess combined = existing;
                                combined.textureBox = ov;
                                combined.state = mergedState;
                                mergeScope(combined.scope, use.scope);
                                combined.writes = existing.writes || use.writes;
                                combined.readsPriorData = existing.readsPriorData || useReadsPrior;
                                combined.requireInitialization =
                                    existing.requireInitialization || resource.requireInitialization;
                                combined.hadWriter = existing.hadWriter || use.writes;
                                next.push_back(combined);

                                existingRem.clear();
                                subtractTextureBox(eBox, ov, existingRem);
                                for (const auto& rem : existingRem) {
                                    nextActiveExisting.push_back(rem);
                                }
                                segRem.clear();
                                subtractTextureBox(sBox, ov, segRem);
                                for (const auto& rem : segRem) {
                                    nextSegParts.push_back(rem);
                                }
                            }
                            if (!eTouched) {
                                nextActiveExisting.push_back(eBox);
                            }
                            segParts = std::move(nextSegParts);
                        }
                        activeExisting = std::move(nextActiveExisting);
                        if (segTouched) {
                            for (const auto& rem : segParts) {
                                nextPending.push_back(rem);
                            }
                        } else {
                            nextPending.push_back(seg);
                        }
                    }
                    for (const auto& rem : activeExisting) {
                        auto copy = existing;
                        copy.textureBox = rem;
                        next.push_back(copy);
                    }
                    pending = std::move(nextPending);
                }
                for (const auto& rem : pending) {
                    next.push_back({
                        .allocIndex = view.allocIndex,
                        .resource = use.resource,
                        .textureBox = rem,
                        .state = use.state,
                        .scope = use.scope,
                        .writes = use.writes,
                        .readsPriorData = useReadsPrior,
                        .requireInitialization = resource.requireInitialization,
                        .hadWriter = use.writes,
                    });
                }
                pieces = std::move(next);
            } else {
                if (pieces.empty()) {
                    pieces.push_back({
                        .allocIndex = view.allocIndex,
                        .resource = use.resource,
                        .state = use.state,
                        .scope = use.scope,
                        .writes = use.writes,
                        .readsPriorData = useReadsPrior,
                        .requireInitialization = resource.requireInitialization,
                        .hadWriter = use.writes,
                    });
                } else {
                    auto& existing = pieces[0];
                    if (existing.hadWriter && use.writes &&
                        (existing.resource != use.resource || options.validatePassOrdering)) {
                        return makeError(Error::InvalidArgument);
                    }
                    if (!mergeState(existing.state, use.state, alloc.type)) {
                        return makeError(Error::InvalidArgument);
                    }
                    mergeScope(existing.scope, use.scope);
                    existing.writes = existing.writes || use.writes;
                    existing.readsPriorData = existing.readsPriorData || useReadsPrior;
                    existing.requireInitialization =
                        existing.requireInitialization || resource.requireInitialization;
                    existing.hadWriter = existing.hadWriter || use.writes;
                }
            }
        }

        // Preserve deterministic allocation order inside passAccesses[passIndex].
        std::vector<size_t> allocOrder;
        allocOrder.reserve(perAlloc.size());
        for (const auto& use : planned.uses) {
            const size_t allocIdx = views[use.resource].allocIndex;
            if (std::find(allocOrder.begin(), allocOrder.end(), allocIdx) == allocOrder.end()) {
                allocOrder.push_back(allocIdx);
            }
        }
        for (size_t allocIdx : allocOrder) {
            auto& pieces = perAlloc[allocIdx];
            if (allocations[allocIdx].type == RenderGraphResourceType::Buffer) {
                std::sort(pieces.begin(), pieces.end(), [](const EffectiveAccess& a, const EffectiveAccess& b) {
                    return a.bufferRange.begin < b.bufferRange.begin;
                });
            }
            for (auto& piece : pieces) {
                passAccesses[passIndex].push_back(std::move(piece));
            }
        }
    }

    // Step 3: Build execution order and validate DAG ordering when enabled.
    const size_t passCount = passes.size();
    std::vector<size_t> topoOrder;
    topoOrder.reserve(passCount);
    const bool useDAGOrdering = options.validatePassOrdering || !options.explicitDependencies.empty();

    if (!useDAGOrdering) {
        for (size_t i = 0; i < passCount; ++i) {
            topoOrder.push_back(i);
        }
    } else {
        std::vector<std::vector<size_t>> outgoing(passCount);
        std::vector<size_t> indegree(passCount, 0);
        for (const auto& edge : options.explicitDependencies) {
            if (edge.fromPass >= passCount || edge.toPass >= passCount || edge.fromPass == edge.toPass) {
                return makeError(Error::InvalidArgument);
            }
            auto& adj = outgoing[edge.fromPass];
            if (std::find(adj.begin(), adj.end(), edge.toPass) == adj.end()) {
                adj.push_back(edge.toPass);
                ++indegree[edge.toPass];
            }
        }
        std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> ready;
        for (size_t i = 0; i < passCount; ++i) {
            if (indegree[i] == 0) { ready.push(i); }
        }
        while (!ready.empty()) {
            const size_t u = ready.top();
            ready.pop();
            topoOrder.push_back(u);
            for (size_t v : outgoing[u]) {
                if (--indegree[v] == 0) {
                    ready.push(v);
                }
            }
        }
        if (topoOrder.size() != passCount) {
            return makeError(Error::InvalidArgument);
        }

        // Transitive reachability bitset per pass.
        const size_t wordCount = (passCount + 63) / 64;
        std::vector<std::vector<uint64_t>> reach(passCount, std::vector<uint64_t>(wordCount, 0));
        for (size_t idx = passCount; idx-- > 0;) {
            const size_t u = topoOrder[idx];
            for (size_t v : outgoing[u]) {
                reach[u][v / 64] |= (uint64_t(1) << (v % 64));
                for (size_t w = 0; w < wordCount; ++w) {
                    reach[u][w] |= reach[v][w];
                }
            }
        }
        const auto reaches = [&](size_t u, size_t v) {
            return (reach[u][v / 64] & (uint64_t(1) << (v % 64))) != 0;
        };

        // Reject unordered conflicting accesses across distinct passes.
        for (size_t u = 0; u < passCount; ++u) {
            for (size_t v = u + 1; v < passCount; ++v) {
                if (reaches(u, v) || reaches(v, u)) { continue; }
                const uint32_t familyU = effectiveQueueFamily(passes[u]);
                const uint32_t familyV = effectiveQueueFamily(passes[v]);
                for (const auto& a : passAccesses[u]) {
                    for (const auto& b : passAccesses[v]) {
                        if (a.allocIndex != b.allocIndex) { continue; }
                        const auto& alloc = allocations[a.allocIndex];
                        bool rangesOverlap = true;
                        if (alloc.type == RenderGraphResourceType::Buffer) {
                            rangesOverlap = overlaps(a.bufferRange, b.bufferRange);
                        } else if (alloc.type == RenderGraphResourceType::Texture2D) {
                            rangesOverlap = overlaps(a.textureBox, b.textureBox);
                        }
                        if (!rangesOverlap) { continue; }
                        if (a.writes || b.writes) {
                            return makeError(Error::InvalidArgument);
                        }
                        if (alloc.type == RenderGraphResourceType::Texture2D && a.state != b.state) {
                            return makeError(Error::InvalidArgument);
                        }
                        if (alloc.exclusiveQueueOwnership && familyU != familyV) {
                            return makeError(Error::InvalidArgument);
                        }
                    }
                }
            }
        }
    }

    // Step 4: Simulate per-piece frontiers in topological order, emitting
    // exact subrange barriers and paired exclusive queue-family ownership transfers.
    const auto addPredecessor = [&](GraphAccessPassPlan& plan, size_t predPass) {
        if (mode == GraphAccessPlanMode::Graph && predPass != kInitialAccess &&
            std::find(plan.predecessors.begin(), plan.predecessors.end(), predPass) == plan.predecessors.end()) {
            plan.predecessors.push_back(predPass);
        }
    };

    const auto applyToPiece = [&](
        size_t passIndex,
        const GraphAccessPass& pass,
        GraphAccessPassPlan& planned,
        const BackingAllocation& alloc,
        const EffectiveAccess& access,
        const BufferRange& barrierBufferRange,
        const GraphAccessTextureSubresourceRange& barrierTextureRange,
        FrontierState& frontier) -> Result<> {
        if (access.readsPriorData &&
            (access.requireInitialization || options.rejectUninitializedReads) &&
            !frontier.initialized) {
            return makeError(Error::InvalidArgument);
        }

        const bool isTexture = alloc.type == RenderGraphResourceType::Texture2D;
        const uint32_t dstFamily = effectiveQueueFamily(pass);
        const QueueType dstQueueType = pass.queueType;
        const AccessEvent current{
            .pass = passIndex,
            .queue = pass.queue,
            .queueFamily = dstFamily,
            .scope = access.scope,
        };

        const bool crossFamilyExclusive = alloc.exclusiveQueueOwnership &&
            frontier.ownerFamily != UINT32_MAX &&
            frontier.ownerFamily != dstFamily;

        const bool needsPairedQFOT = crossFamilyExclusive &&
            access.readsPriorData &&
            (!isTexture || frontier.state != ResourceState::Undefined);

        if (needsPairedQFOT) {
            if (frontier.ownerPass == kInitialAccess) {
                return makeError(Error::InvalidArgument);
            }
            const size_t releasePassIndex = frontier.ownerPass;
            const uint32_t srcFamily = frontier.ownerFamily;
            const QueueType srcQueueType = frontier.ownerQueueType;
            const size_t releaseResource = frontier.ownerResource;
            auto& releasePlan = result.passes[releasePassIndex];

            addPredecessor(planned, releasePassIndex);
            if (frontier.writer) { addPredecessor(planned, frontier.writer->event.pass); }
            if (frontier.layout) { addPredecessor(planned, frontier.layout->event.pass); }
            for (const auto& reader : frontier.readers) {
                addPredecessor(planned, reader.pass);
            }

            SyncScope releaseBeforeScope;
            if (frontier.writer && frontier.writer->event.pass != kInitialAccess &&
                frontier.writer->event.queueFamily == srcFamily) {
                mergeScope(releaseBeforeScope, frontier.writer->event.scope);
            }
            if (frontier.layout && frontier.layout->event.pass != kInitialAccess &&
                frontier.layout->event.queueFamily == srcFamily) {
                mergeScope(releaseBeforeScope, frontier.layout->event.scope);
            }
            for (const auto& reader : frontier.readers) {
                if (reader.pass != kInitialAccess && reader.queueFamily == srcFamily) {
                    releaseBeforeScope.stages = releaseBeforeScope.stages | reader.scope.stages;
                }
            }
            if (releaseBeforeScope.stages == PipelineStageBits::None) {
                releaseBeforeScope = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite};
            }

            const SyncScope chainScope{
                PipelineStageBits::AllCommands,
                AccessBits::MemoryRead | AccessBits::MemoryWrite,
            };
            const SyncScope chainWriteScope{
                PipelineStageBits::AllCommands,
                AccessBits::MemoryWrite,
            };

            if (isTexture) {
                const ResourceState oldState = frontier.state;
                const ResourceState newState = access.state;
                const bool oldCompatDst = stateLayoutCompatibleWithQueueType(oldState, dstQueueType);
                const bool newCompatSrc = stateLayoutCompatibleWithQueueType(newState, srcQueueType);

                if (oldCompatDst && newCompatSrc) {
                    releasePlan.postBarriers.push_back({
                        .resource = releaseResource,
                        .before = oldState,
                        .after = newState,
                        .beforeScope = releaseBeforeScope,
                        .afterScope = {},
                        .textureRange = barrierTextureRange,
                        .queueOwnership = GraphAccessQueueOwnershipOp::Release,
                        .sourceQueueFamily = srcFamily,
                        .destinationQueueFamily = dstFamily,
                    });
                    planned.barriers.push_back({
                        .resource = access.resource,
                        .before = oldState,
                        .after = newState,
                        .beforeScope = {},
                        .afterScope = access.scope,
                        .textureRange = barrierTextureRange,
                        .queueOwnership = GraphAccessQueueOwnershipOp::Acquire,
                        .sourceQueueFamily = srcFamily,
                        .destinationQueueFamily = dstFamily,
                    });
                } else if (!oldCompatDst) {
                    const ResourceState transferState = newCompatSrc ? newState : ResourceState::General;
                    releasePlan.postBarriers.push_back({
                        .resource = releaseResource,
                        .before = oldState,
                        .after = transferState,
                        .beforeScope = releaseBeforeScope,
                        .afterScope = chainScope,
                        .textureRange = barrierTextureRange,
                    });
                    releasePlan.postBarriers.push_back({
                        .resource = releaseResource,
                        .before = transferState,
                        .after = transferState,
                        .beforeScope = chainWriteScope,
                        .afterScope = {},
                        .textureRange = barrierTextureRange,
                        .queueOwnership = GraphAccessQueueOwnershipOp::Release,
                        .sourceQueueFamily = srcFamily,
                        .destinationQueueFamily = dstFamily,
                    });
                    if (transferState == newState) {
                        planned.barriers.push_back({
                            .resource = access.resource,
                            .before = transferState,
                            .after = transferState,
                            .beforeScope = {},
                            .afterScope = access.scope,
                            .textureRange = barrierTextureRange,
                            .queueOwnership = GraphAccessQueueOwnershipOp::Acquire,
                            .sourceQueueFamily = srcFamily,
                            .destinationQueueFamily = dstFamily,
                        });
                    } else {
                        planned.barriers.push_back({
                            .resource = access.resource,
                            .before = transferState,
                            .after = transferState,
                            .beforeScope = {},
                            .afterScope = chainScope,
                            .textureRange = barrierTextureRange,
                            .queueOwnership = GraphAccessQueueOwnershipOp::Acquire,
                            .sourceQueueFamily = srcFamily,
                            .destinationQueueFamily = dstFamily,
                        });
                        planned.barriers.push_back({
                            .resource = access.resource,
                            .before = transferState,
                            .after = newState,
                            .beforeScope = chainWriteScope,
                            .afterScope = access.scope,
                            .textureRange = barrierTextureRange,
                        });
                    }
                } else {
                    const ResourceState transferState = oldState;
                    releasePlan.postBarriers.push_back({
                        .resource = releaseResource,
                        .before = transferState,
                        .after = transferState,
                        .beforeScope = releaseBeforeScope,
                        .afterScope = {},
                        .textureRange = barrierTextureRange,
                        .queueOwnership = GraphAccessQueueOwnershipOp::Release,
                        .sourceQueueFamily = srcFamily,
                        .destinationQueueFamily = dstFamily,
                    });
                    planned.barriers.push_back({
                        .resource = access.resource,
                        .before = transferState,
                        .after = transferState,
                        .beforeScope = {},
                        .afterScope = chainScope,
                        .textureRange = barrierTextureRange,
                        .queueOwnership = GraphAccessQueueOwnershipOp::Acquire,
                        .sourceQueueFamily = srcFamily,
                        .destinationQueueFamily = dstFamily,
                    });
                    planned.barriers.push_back({
                        .resource = access.resource,
                        .before = transferState,
                        .after = newState,
                        .beforeScope = chainWriteScope,
                        .afterScope = access.scope,
                        .textureRange = barrierTextureRange,
                    });
                }
            } else {
                releasePlan.postBarriers.push_back({
                    .resource = releaseResource,
                    .before = frontier.state,
                    .after = access.state,
                    .beforeScope = releaseBeforeScope,
                    .afterScope = {},
                    .bufferRange = barrierBufferRange,
                    .queueOwnership = GraphAccessQueueOwnershipOp::Release,
                    .sourceQueueFamily = srcFamily,
                    .destinationQueueFamily = dstFamily,
                });
                planned.barriers.push_back({
                    .resource = access.resource,
                    .before = frontier.state,
                    .after = access.state,
                    .beforeScope = {},
                    .afterScope = access.scope,
                    .bufferRange = barrierBufferRange,
                    .queueOwnership = GraphAccessQueueOwnershipOp::Acquire,
                    .sourceQueueFamily = srcFamily,
                    .destinationQueueFamily = dstFamily,
                });
            }

            const bool layoutChange = isTexture && frontier.state != access.state;
            if (layoutChange) {
                frontier.layout = MemoryProducer{.event = current};
                frontier.layout->event.scope.access = AccessBits::MemoryWrite;
                rememberVisibility(*frontier.layout, pass.queue, access.scope);
            } else {
                frontier.layout.reset();
            }
            if (access.writes) {
                frontier.writer = MemoryProducer{.event = current};
                frontier.readers.clear();
            } else {
                frontier.writer = MemoryProducer{
                    .event = {.pass = passIndex, .queue = pass.queue, .queueFamily = dstFamily, .scope = chainWriteScope},
                };
                rememberVisibility(*frontier.writer, pass.queue, access.scope);
                frontier.readers.clear();
                frontier.readers.push_back(current);
            }
            frontier.state = access.state;
            frontier.initialized = true;
            frontier.ownerFamily = dstFamily;
            frontier.ownerPass = passIndex;
            frontier.ownerQueue = pass.queue;
            frontier.ownerQueueType = dstQueueType;
            frontier.ownerResource = access.resource;
            return {};
        }

        if (crossFamilyExclusive) {
            // Pure overwrite (or Undefined texture) transfers exclusive queue
            // ownership without a release/acquire pair. Still wait on prior
            // family work via predecessors and discard prior texture layout.
            if (frontier.writer) { addPredecessor(planned, frontier.writer->event.pass); }
            if (frontier.layout) { addPredecessor(planned, frontier.layout->event.pass); }
            for (const auto& reader : frontier.readers) {
                addPredecessor(planned, reader.pass);
            }
            if (isTexture) {
                planned.barriers.push_back({
                    .resource = access.resource,
                    .before = ResourceState::Undefined,
                    .after = access.state,
                    .beforeScope = {},
                    .afterScope = access.scope,
                    .executionOnly = false,
                    .textureRange = barrierTextureRange,
                });
                frontier.layout = MemoryProducer{.event = current};
                frontier.layout->event.scope.access = AccessBits::MemoryWrite;
                rememberVisibility(*frontier.layout, pass.queue, access.scope);
            } else {
                frontier.layout.reset();
            }
            if (access.writes) {
                frontier.writer = MemoryProducer{.event = current};
                frontier.readers.clear();
                frontier.initialized = true;
            } else {
                frontier.writer.reset();
                frontier.readers.clear();
                frontier.readers.push_back(current);
            }
            frontier.state = access.state;
            frontier.ownerFamily = dstFamily;
            frontier.ownerPass = passIndex;
            frontier.ownerQueue = pass.queue;
            frontier.ownerQueueType = dstQueueType;
            frontier.ownerResource = access.resource;
            return {};
        }

        // Standard same-family or concurrent-sharing synchronization.
        const bool layoutChange = isTexture && frontier.state != access.state;
        if (layoutChange && frontier.writer) {
            // Do not carry data visibility across an image transition.
            // The new layout anchor will track its own transition writes.
            frontier.writer->visible.clear();
        }
        SyncScope before;
        bool localMemoryProducer = false;
        const auto consume = [&](const AccessEvent& event, bool memoryProducer, bool alreadyVisible = false) {
            addPredecessor(planned, event.pass);
            // Semaphores provide availability and visibility for remote
            // producers. Their stage masks may be illegal on this queue.
            if (!alreadyVisible && (event.pass == kInitialAccess || event.queue == pass.queue)) {
                mergeScope(before, event.scope);
                localMemoryProducer |= memoryProducer;
            }
        };

        const auto consumeProducer = [&](MemoryProducer& producer) {
            // The executor preserves actual-queue submission order. A
            // barrier's destination scope also covers later commands on
            // that queue, including commands in later submissions.
            const bool covered = !access.writes && !layoutChange && visibleTo(producer, pass.queue, access.scope);
            consume(producer.event, true, covered);
            if (producer.event.pass == kInitialAccess || producer.event.queue == pass.queue) {
                // An uncovered local producer necessarily emits a memory
                // dependency below. Dependencies remain even when covered.
                rememberVisibility(producer, pass.queue, access.scope);
            }
        };
        if (frontier.writer) { consumeProducer(*frontier.writer); }
        if (frontier.layout) { consumeProducer(*frontier.layout); }
        if (access.writes || layoutChange) {
            for (const auto& reader : frontier.readers) { consume(reader, false); }
        }

        if (layoutChange || before.stages != PipelineStageBits::None) {
            const bool executionOnly = !layoutChange && !localMemoryProducer;
            SyncScope after = access.scope;
            if (executionOnly) {
                before.access = AccessBits::None;
                after.access = AccessBits::None;
            }
            planned.barriers.push_back({
                .resource = access.resource,
                .before = frontier.state,
                .after = access.state,
                .beforeScope = before,
                .afterScope = after,
                .executionOnly = executionOnly,
                .bufferRange = barrierBufferRange,
                .textureRange = barrierTextureRange,
            });
        }

        if (layoutChange) {
            // Layout transitions also write memory. Keep their dependency
            // chain separate from the data writer: later readers on another
            // stage must see both, even after an earlier read consumed them.
            frontier.layout = MemoryProducer{.event = current};
            frontier.layout->event.scope.access = AccessBits::MemoryWrite;
            // The transition barrier already makes its own writes visible
            // to this destination scope and later matching queue accesses.
            rememberVisibility(*frontier.layout, pass.queue, access.scope);
        }
        if (access.writes) {
            frontier.writer = MemoryProducer{.event = current};
            frontier.readers.clear();
            frontier.initialized = true;
        } else {
            frontier.readers.push_back(current);
        }
        frontier.state = access.state;
        if (alloc.exclusiveQueueOwnership) {
            frontier.ownerFamily = dstFamily;
            frontier.ownerPass = passIndex;
            frontier.ownerQueue = pass.queue;
            frontier.ownerQueueType = dstQueueType;
            frontier.ownerResource = access.resource;
        }
        return {};
    };

    for (size_t passIndex : topoOrder) {
        const auto& pass = passes[passIndex];
        auto& planned = result.passes[passIndex];

        for (const auto& access : passAccesses[passIndex]) {
            auto& alloc = allocations[access.allocIndex];
            if (alloc.type == RenderGraphResourceType::Buffer) {
                std::vector<BufferPiece> next;
                next.reserve(alloc.bufferPieces.size() + 2);
                for (auto& piece : alloc.bufferPieces) {
                    if (!overlaps(piece.range, access.bufferRange)) {
                        next.push_back(std::move(piece));
                        continue;
                    }
                    const BufferInterval ov = intersect(piece.range, access.bufferRange);
                    if (piece.range.begin < ov.begin) {
                        next.push_back({{piece.range.begin, ov.begin}, piece.frontier});
                    }
                    FrontierState updated = piece.frontier;
                    const BufferRange barrierRange = alloc.unsizedBuffer
                        ? BufferRange{}
                        : BufferRange{ov.begin, ov.end - ov.begin};
                    if (auto ok = applyToPiece(passIndex, pass, planned, alloc, access,
                            barrierRange, {}, updated); !ok) {
                        return makeError(ok.error());
                    }
                    next.push_back({ov, std::move(updated)});
                    if (ov.end < piece.range.end) {
                        next.push_back({{ov.end, piece.range.end}, std::move(piece.frontier)});
                    }
                }
                alloc.bufferPieces = std::move(next);
                coalesceBufferPieces(alloc.bufferPieces);
            } else if (alloc.type == RenderGraphResourceType::Texture2D) {
                std::vector<TexturePiece> next;
                next.reserve(alloc.texturePieces.size() + 6);
                std::vector<TextureBox> remainders;
                for (auto& piece : alloc.texturePieces) {
                    if (!overlaps(piece.box, access.textureBox)) {
                        next.push_back(std::move(piece));
                        continue;
                    }
                    remainders.clear();
                    subtractTextureBox(piece.box, access.textureBox, remainders);
                    for (const auto& rem : remainders) {
                        next.push_back({rem, piece.frontier});
                    }
                    const TextureBox ov = intersect(piece.box, access.textureBox);
                    FrontierState updated = std::move(piece.frontier);
                    if (auto ok = applyToPiece(passIndex, pass, planned, alloc, access,
                            {}, toSubresourceRange(ov), updated); !ok) {
                        return makeError(ok.error());
                    }
                    next.push_back({ov, std::move(updated)});
                }
                alloc.texturePieces = std::move(next);
                coalesceTexturePieces(alloc.texturePieces);
            } else {
                if (auto ok = applyToPiece(passIndex, pass, planned, alloc, access,
                        {}, {}, alloc.wholeFrontier); !ok) {
                    return makeError(ok.error());
                }
            }
        }
    }

    for (auto& planned : result.passes) {
        coalesceBarriers(planned.barriers, resources);
        coalesceBarriers(planned.postBarriers, resources);
        if (mode == GraphAccessPlanMode::Graph) {
            std::sort(planned.predecessors.begin(), planned.predecessors.end());
            planned.predecessors.erase(
                std::unique(planned.predecessors.begin(), planned.predecessors.end()),
                planned.predecessors.end());
        }
    }

    return result;
}

} // namespace metallic::render::detail
