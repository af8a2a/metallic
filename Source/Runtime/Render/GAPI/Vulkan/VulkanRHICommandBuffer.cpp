#include "VulkanRHIInternal.h"
#include "VulkanDiagnosticCheckpoints.h"

namespace metallic::render {

using namespace detail;
using vulkan::VulkanSyncScope;
using vulkan::resultFromVk;
using vulkan::imageLayout;
using vulkan::toVkPipelineStages;
using vulkan::scopeInfo;

namespace detail {

void CommandBufferImpl::checkpoint(const char* name) const
{
    if (device->cmdSetCheckpoint) {
        device->cmdSetCheckpoint(commandBuffer, vulkan::diagnosticCheckpoints.record(queueFamilyIndex, name));
    }
}

CommandPoolImpl::~CommandPoolImpl()
{
    if (pool != VK_NULL_HANDLE) {

        if (recycleForCapture) {
            (void)device->functions.vkResetCommandPool(device->device, pool, 0);
            std::lock_guard lock(device->captureCommandPoolMutex);
            device->captureCommandPools.push_back({
                pool, queueFamilyIndex, std::move(availableBuffers)});
        } else {
            device->functions.vkDestroyCommandPool(device->device, pool, nullptr);
        }
        pool = VK_NULL_HANDLE;
        submissions->cancel();
    }
}


bool validCommandRecording(const detail::CommandBufferImpl* commandBuffer, bool recording,
    VkQueueFlags supportedQueues)
{
    return commandBuffer && recording &&
        (!supportedQueues || (commandBuffer->queueFlags & supportedQueues));
}


bool queueCanAccessBuffer(const detail::CommandBufferImpl& commands, const BufferDesc& buffer)
{
    const auto families = detail::queueFamiliesForAccess(*commands.device, buffer.queueAccess);
    return std::find(families.begin(), families.end(), commands.queueFamilyIndex) != families.end();
}

bool validCommandSlice(const detail::CommandBufferImpl& commands, const BufferSlice& slice,
    BufferUsageBits usage, uint64_t minimumBytes, uint64_t alignment)
{
    return slice.validate(commands.device, usage, alignment, minimumBytes) &&
        queueCanAccessBuffer(commands, slice.allocationDesc());
}

uint64_t rayTracingScratchAlignment(const detail::DeviceImpl& device)
{
    return std::max<uint64_t>({device.physicalProperties.accelerationStructure.minAccelerationStructureScratchOffsetAlignment,
        device.capabilities.partitionedAccelerationStructure ? 256ull : 1ull});
}

Result<BufferSlice> alignedBuildScratch(const detail::CommandBufferImpl& commands,
    const BufferSlice& scratch, uint64_t alignment, uint64_t minimumBytes)
{
    if (!validCommandSlice(commands, scratch, BufferUsageBits::Storage) ||
        !alignment || (alignment & (alignment - 1))) { return makeError(Error::InvalidArgument); }
    const uint64_t padding = (0 - scratch.deviceAddress()) & (alignment - 1);
    auto aligned = scratch.subslice({padding});
    if (!aligned || !aligned->validate(commands.device, BufferUsageBits::Storage, alignment, minimumBytes)) {
        return makeError(Error::InvalidArgument);
    }
    return aligned;
}

Result<> retainBufferSlices(CommandBuffer& commands, std::initializer_list<BufferSlice> slices)
{
    for (const auto& slice : slices) {
        if (slice.valid()) {
            auto result = commands.retainResource(slice.retainAllocation());
            if (!result) { return result; }
        }
    }
    return {};
}

// CLAS indirect tables may occupy a subrange of an already mapped upload buffer.
Result<> uploadBufferSlice(const BufferSlice& slice, const void* data, uint64_t byteSize)
{
    auto* allocation = detail::BufferAddressCommandAccess::allocation(slice);
    if (!allocation || !allocation->allocation || !data || byteSize > slice.size()) {
        return makeError(Error::InvalidArgument);
    }
    void* mapped = nullptr;
    auto result = resultFromVk(vmaMapMemory(allocation->device->allocator, allocation->allocation, &mapped));
    if (!result) { return result; }
    std::memcpy(static_cast<uint8_t*>(mapped) + slice.offset(), data, size_t(byteSize));
    result = resultFromVk(vmaFlushAllocation(allocation->device->allocator, allocation->allocation, slice.offset(), byteSize));
    vmaUnmapMemory(allocation->device->allocator, allocation->allocation);
    return result;
}

} // namespace detail

const void* CommandBuffer::deviceIdentity() const
{
    return impl_ ? impl_->device : nullptr;
}

bool Queue::sameQueueFamily(const Queue& other) const
{
    return impl_ && other.impl_ && impl_->device == other.impl_->device &&
        impl_->familyIndex == other.impl_->familyIndex;
}

uint32_t Queue::queueFamilyIdentity() const
{
    return impl_ ? impl_->familyIndex : UINT32_MAX;
}


METALLIC_RHI_HANDLE_CONSTRUCTORS(CommandBuffer)

CommandBuffer::~CommandBuffer()
{
    if (submission_) { submission_->owner = nullptr; submission_->cancel(); }
    if (impl_ != nullptr && impl_->commandBuffer != VK_NULL_HANDLE) {
        vulkan::forgetTraceObject(impl_->device->device, VK_OBJECT_TYPE_COMMAND_BUFFER, uint64_t(impl_->commandBuffer));
        if (impl_->capturePool != nullptr) {
            // Nsight 2026.3.1 retains freed wrappers in its event polling list.
            // Reset alone does not remove those references. Keep native handles
            // alive and reuse them until device teardown, including across pool
            // lifetimes. Callers must still complete work before destruction.
            // TODO: Remove after an updated Nsight passes the full-size capture
            // and resize regression without reuse; see the capture investigation.
            (void)impl_->device->functions.vkResetCommandBuffer(impl_->commandBuffer, 0);
            impl_->capturePool->availableBuffers.push_back(impl_->commandBuffer);
        } else {
            impl_->device->functions.vkFreeCommandBuffers(impl_->device->device, impl_->pool, 1, &impl_->commandBuffer);
        }
        impl_->commandBuffer = VK_NULL_HANDLE;
    }
}

CommandBuffer::CommandBuffer(CommandBuffer&& other) noexcept
    : impl_(std::move(other.impl_)), submissionContext_(std::move(other.submissionContext_)),
      submission_(std::move(other.submission_)),
      dependencyWaits_(std::move(other.dependencyWaits_)), dependencyLifetimes_(std::move(other.dependencyLifetimes_)),
      recording_(std::exchange(other.recording_, false))
{
    if (submission_) { submission_->owner = this; }
}

CommandBuffer& CommandBuffer::operator=(CommandBuffer&& other) noexcept
{
    if (this != &other) {
        this->~CommandBuffer();
        new (this) CommandBuffer(std::move(other));
    }
    return *this;
}

QueueAccessBits CommandBuffer::queueCapabilities() const
{
    if (!impl_) { return QueueAccessBits::None; }
    QueueAccessBits result = QueueAccessBits::None;
    if (impl_->queueFlags & VK_QUEUE_GRAPHICS_BIT) { result = result | QueueAccessBits::Graphics; }
    if (impl_->queueFlags & VK_QUEUE_COMPUTE_BIT) { result = result | QueueAccessBits::Compute; }
    if (impl_->queueFlags & VK_QUEUE_TRANSFER_BIT) { result = result | QueueAccessBits::Copy; }
    return result;
}


Result<> CommandBuffer::begin(std::shared_ptr<CommandSubmissionContext> context)
{
    if (impl_ == nullptr || (context && !context->recording()) ||
        (submission_ && submission_->sealed && !submission_->submitted && !submission_->cancelled)) {
        return makeError(Error::InvalidArgument);
    }

    impl_->currentGraphicsPipelineLayout = VK_NULL_HANDLE;
    impl_->currentComputePipelineLayout = VK_NULL_HANDLE;
    impl_->currentComputePipeline = VK_NULL_HANDLE;
    impl_->currentRayTracingPipeline = nullptr;
    impl_->currentComputeShaderObject = VK_NULL_HANDLE;
    impl_->currentBindlessHeap = nullptr;
    impl_->currentGraphicsPipelineUsesBindlessHeap = false;
    impl_->currentComputePipelineUsesBindlessHeap = false;
    impl_->currentGraphicsShaderObjectUsesBindlessHeap = false;
    impl_->currentGraphicsShaderObjectBound = false;
    impl_->hasCurrentViewport = false;
    impl_->hasCurrentScissor = false;
    impl_->currentBindlessUserData.clear();

    VkCommandBufferBeginInfo beginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    impl_->synchronizationStats = {};
    Result<> result = resultFromVk(impl_->device->functions.vkBeginCommandBuffer(impl_->commandBuffer, &beginInfo));
    recording_ = result.has_value();
    if (result) {
        vulkan::emitTrace({.kind = vulkan::TraceKind::CommandBegin, .device = impl_->device->device,
            .command = impl_->commandBuffer});
        if (submission_ != nullptr) { submission_->cancel(); }
        submission_ = std::make_shared<detail::CommandSubmissionState>();
        submission_->owner = this;
        impl_->submissions->add(submission_);
        if (context) { context->registerRecording(submission_); }
        dependencyWaits_.clear();
        dependencyLifetimes_.clear();
    }
    submissionContext_ = result ? std::move(context) : nullptr;
    return result;
}

Result<> CommandBuffer::end()
{
    if (!validCommandRecording(impl_.get(), recording_) || !submission_) {
        return makeError(Error::InvalidArgument);
    }
    Result<> result = resultFromVk(impl_->device->functions.vkEndCommandBuffer(impl_->commandBuffer));
    if (result) {
        recording_ = false;
        submission_->finished.store(true, std::memory_order_release);
    }
    return result;
}

void CommandBuffer::beginDebugLabel(const DebugLabelDesc& desc)
{
    if (!validCommandRecording(impl_.get(), recording_) ||
        impl_->device == nullptr ||
        desc.name == nullptr ||
        desc.name[0] == '\0') {
        return;
    }

    impl_->checkpoint(desc.name);
    if (!impl_->device->cmdBeginDebugUtilsLabel) { return; }
    VkDebugUtilsLabelEXT label{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
        .pLabelName = desc.name,
        .color = {
            desc.color.r,
            desc.color.g,
            desc.color.b,
            desc.color.a,
        },
    };
    impl_->device->cmdBeginDebugUtilsLabel(impl_->commandBuffer, &label);
}

void CommandBuffer::endDebugLabel()
{
    if (!validCommandRecording(impl_.get(), recording_) ||
        impl_->device == nullptr ||
        impl_->device->cmdEndDebugUtilsLabel == nullptr) {
        return;
    }

    impl_->device->cmdEndDebugUtilsLabel(impl_->commandBuffer);
}

Result<> CommandBuffer::resetTimestampQueries(
    TimestampQueryPool& queryPool,
    uint32_t firstQuery,
    uint32_t queryCount)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT) ||
        queryPool.impl_ == nullptr ||
        impl_->device != queryPool.impl_->device ||
        queryCount == 0 ||
        firstQuery >= queryPool.impl_->desc.queryCount ||
        queryCount > queryPool.impl_->desc.queryCount - firstQuery) {
        return makeError(Error::InvalidArgument);
    }

    impl_->device->functions.vkCmdResetQueryPool(
        impl_->commandBuffer,
        queryPool.impl_->queryPool,
        firstQuery,
        queryCount);
    return {};
}

Result<> CommandBuffer::writeTimestamp(
    TimestampQueryPool& queryPool,
    uint32_t queryIndex,
    PipelineStageBits stage)
{
    if (!validCommandRecording(impl_.get(), recording_) ||
        queryPool.impl_ == nullptr ||
        impl_->device != queryPool.impl_->device ||
        queryPool.impl_->queueFamilyIndex != impl_->queueFamilyIndex ||
        queryIndex >= queryPool.impl_->desc.queryCount) {
        return makeError(Error::InvalidArgument);
    }

    if (!vulkan::validDeviceStages(stage, syncSupport(*impl_->device, impl_->queueFlags))) {
        return makeError(Error::InvalidArgument);
    }
    const auto nativeStage = toVkPipelineStages(stage);
    if (!nativeStage || (nativeStage & (nativeStage - 1)) != 0) { return makeError(Error::InvalidArgument); }
    impl_->device->functions.vkCmdWriteTimestamp2(
        impl_->commandBuffer,
        nativeStage,
        queryPool.impl_->queryPool,
        queryIndex);
    return {};
}


SynchronizationStats CommandBuffer::synchronizationStats() const
{
    return impl_ ? impl_->synchronizationStats : SynchronizationStats{};
}

Result<> CommandBuffer::synchronize(const BarrierDesc& desc)
{
    if (!validCommandRecording(impl_.get(), recording_) || (desc.textures.size() > UINT32_MAX) ||
        (desc.buffers.size() > UINT32_MAX) || (desc.memory.size() > UINT32_MAX) ||
        (desc.accelerationStructures.size() > UINT32_MAX)) {
        return makeError(Error::InvalidArgument);
    }
    const auto support = syncSupport(*impl_->device, impl_->queueFlags);
    const auto validScope = [&](SyncScope scope) { return vulkan::validScope(scope, support); };
    std::vector<VkImageMemoryBarrier2> images;
    std::vector<VkMemoryBarrier2> memory;
    uint64_t coalesced = 0;
    const auto appendMemory = [&](VulkanSyncScope before, VulkanSyncScope after) {
        if (!before.stage && !after.stage) { return; }
        // Preserve stage pairs; unioning unrelated pairs would add false ordering.
        for (auto& existing : memory) {
            if (existing.srcStageMask == before.stage && existing.dstStageMask == after.stage) {
                existing.srcAccessMask |= before.access;
                existing.dstAccessMask |= after.access;
                return;
            }
        }
        memory.push_back({.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = before.stage, .srcAccessMask = before.access,
            .dstStageMask = after.stage, .dstAccessMask = after.access});
    };
    const auto resourceMemory = [&](VulkanSyncScope before, VulkanSyncScope after) {
        // Explicit scopes are authoritative, including read/read and execution-only
        // dependencies. Hazard elision belongs to the access planner.
        if (!before.stage && !after.stage) { return; }
        appendMemory(before, after);
        ++coalesced;
    };
    for (uint32_t i = 0; i < desc.memory.size(); ++i) {
        const auto& barrier = desc.memory[i];
        if (!validScope(barrier.before) || !validScope(barrier.after)) { return makeError(Error::InvalidArgument); }
        appendMemory(scopeInfo(barrier.before), scopeInfo(barrier.after));
    }
    for (uint32_t i = 0; i < desc.textures.size(); ++i) {
        const auto& barrier = desc.textures[i];
        if (!barrier.texture || !barrier.texture->impl_ || barrier.texture->impl_->device != impl_->device ||
            !validScope(barrier.before) || !validScope(barrier.after)) { return makeError(Error::InvalidArgument); }
        const auto& texture = *barrier.texture->impl_;
        if (!barrier.range.valid(texture.desc.mipCount, texture.desc.layerCount)) { return makeError(Error::InvalidArgument); }
        const auto before = scopeInfo(barrier.before);
        const auto after = scopeInfo(barrier.after);
        if (barrier.oldLayout > TextureLayout::General || barrier.newLayout > TextureLayout::General ||
            barrier.newLayout == TextureLayout::Undefined) { return makeError(Error::InvalidArgument); }
        const auto oldLayout = imageLayout(barrier.oldLayout, impl_->device->vulkanCapabilities.unifiedImageLayouts);
        const auto newLayout = imageLayout(barrier.newLayout, impl_->device->vulkanCapabilities.unifiedImageLayouts);
        if (newLayout == VK_IMAGE_LAYOUT_UNDEFINED) { return makeError(Error::InvalidArgument); }
        if (oldLayout == newLayout) { resourceMemory(before, after); continue; }
        images.push_back({.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = before.stage, .srcAccessMask = before.access, .dstStageMask = after.stage, .dstAccessMask = after.access,
            .oldLayout = oldLayout, .newLayout = newLayout,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = texture.image,
            .subresourceRange = {aspectForFormat(texture.desc.format), barrier.range.baseMip, barrier.range.mipCount, barrier.range.baseLayer, barrier.range.layerCount}});
    }
    for (uint32_t i = 0; i < desc.buffers.size(); ++i) {
        const auto& barrier = desc.buffers[i];
        if (!barrier.buffer || barrier.buffer->deviceIdentity() != deviceIdentity() ||
            !validScope(barrier.before) || !validScope(barrier.after)) { return makeError(Error::InvalidArgument); }
        const auto range = barrier.range.resolve(barrier.buffer->desc().size);
        if (!range || !range->size) { return makeError(Error::InvalidArgument); }
        const auto before = scopeInfo(barrier.before);
        const auto after = scopeInfo(barrier.after);
        resourceMemory(before, after);
    }
    for (const auto& barrier : desc.accelerationStructures) {
        auto* accelerationStructure = barrier.accelerationStructure;
        if (!accelerationStructure || !accelerationStructure->valid() ||
            accelerationStructure->deviceIdentity() != deviceIdentity() ||
            !validScope(barrier.before) || !validScope(barrier.after)) {
            return makeError(Error::InvalidArgument);
        }
        const auto families = detail::queueFamiliesForAccess(*impl_->device,
            accelerationStructure->impl_->storage->desc().queueAccess);
        if (std::find(families.begin(), families.end(), impl_->queueFamilyIndex) == families.end()) {
            return makeError(Error::InvalidArgument);
        }
        resourceMemory(scopeInfo(barrier.before), scopeInfo(barrier.after));
    }
    if (images.empty() && memory.empty()) { return {}; }
    // Everything was validated before retaining resources or recording Vulkan commands.
    for (uint32_t i = 0; i < desc.textures.size(); ++i) {
        auto result = retainResource(desc.textures[i].texture->impl_);
        if (!result) { return result; }
    }
    for (const auto& barrier : desc.accelerationStructures) {
        auto result = retainResource(barrier.accelerationStructure->retainAllocation());
        if (!result) { return result; }
    }
    const VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = uint32_t(memory.size()), .pMemoryBarriers = memory.data(),
        .imageMemoryBarrierCount = uint32_t(images.size()), .pImageMemoryBarriers = images.data()};
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, dependency, &desc);
    auto& stats = impl_->synchronizationStats;
    ++stats.calls; stats.memoryBarriers += memory.size(); stats.imageTransitions += images.size(); stats.coalescedResources += coalesced;
    return {};
}

Result<> CommandBuffer::synchronizeQueueOwnership(const QueueOwnershipBarrierDesc& desc)
{
    if (!validCommandRecording(impl_.get(), recording_) ||
        desc.textures.size() > UINT32_MAX || desc.buffers.size() > UINT32_MAX) {
        return makeError(Error::InvalidArgument);
    }
    if (desc.textures.empty() && desc.buffers.empty()) {
        return {};
    }

    const auto support = syncSupport(*impl_->device, impl_->queueFlags);
    const auto validScope = [&](SyncScope scope) { return vulkan::validScope(scope, support); };
    const auto emptyScope = [](SyncScope scope) {
        return scope.stages == PipelineStageBits::None && scope.access == AccessBits::None;
    };
    const auto layoutValidOnQueue = [](VkImageLayout layout, VkQueueFlags flags) {
        switch (layout) {
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
            return (flags & VK_QUEUE_GRAPHICS_BIT) != 0;
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
            return (flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0;
        default:
            return true;
        }
    };
    const auto validateOwnershipPair = [&](Queue* sourceQueue, Queue* destinationQueue,
        SyncScope before, SyncScope after, uint32_t& outSourceFamily, uint32_t& outDestinationFamily,
        VkQueueFlags& outSourceFlags, VkQueueFlags& outDestinationFlags) -> Result<> {
        if (!sourceQueue || !sourceQueue->impl_ || !destinationQueue || !destinationQueue->impl_ ||
            sourceQueue->impl_->device != impl_->device ||
            destinationQueue->impl_->device != impl_->device) {
            return makeError(Error::InvalidArgument);
        }
        const uint32_t sourceFamily = sourceQueue->impl_->familyIndex;
        const uint32_t destinationFamily = destinationQueue->impl_->familyIndex;
        if (sourceFamily == destinationFamily) {
            return makeError(Error::InvalidArgument);
        }
        const bool isRelease = impl_->queueFamilyIndex == sourceFamily;
        const bool isAcquire = impl_->queueFamilyIndex == destinationFamily;
        if (!isRelease && !isAcquire) {
            return makeError(Error::InvalidArgument);
        }
        if (isRelease) {
            if (!emptyScope(after) || !validScope(before)) {
                return makeError(Error::InvalidArgument);
            }
        } else {
            if (!emptyScope(before) || !validScope(after)) {
                return makeError(Error::InvalidArgument);
            }
        }
        outSourceFamily = sourceFamily;
        outDestinationFamily = destinationFamily;
        outSourceFlags = sourceQueue->impl_->queueFlags;
        outDestinationFlags = destinationQueue->impl_->queueFlags;
        return {};
    };

    std::vector<VkImageMemoryBarrier2> images;
    images.reserve(desc.textures.size());
    for (const auto& barrier : desc.textures) {
        uint32_t sourceFamily = 0;
        uint32_t destinationFamily = 0;
        VkQueueFlags sourceFlags = 0;
        VkQueueFlags destinationFlags = 0;
        if (auto valid = validateOwnershipPair(barrier.sourceQueue, barrier.destinationQueue,
                barrier.before, barrier.after, sourceFamily, destinationFamily,
                sourceFlags, destinationFlags); !valid) {
            return valid;
        }
        if (!barrier.texture || !barrier.texture->impl_ ||
            barrier.texture->impl_->device != impl_->device) {
            return makeError(Error::InvalidArgument);
        }
        const auto& texture = *barrier.texture->impl_;
        if (!barrier.range.valid(texture.desc.mipCount, texture.desc.layerCount)) {
            return makeError(Error::InvalidArgument);
        }
        if (detail::queueFamiliesForAccess(*impl_->device, texture.desc.queueAccess).size() > 1) {
            return makeError(Error::InvalidArgument);
        }
        if (barrier.oldLayout == TextureLayout::Undefined || barrier.oldLayout > TextureLayout::General ||
            barrier.newLayout == TextureLayout::Undefined || barrier.newLayout > TextureLayout::General) {
            return makeError(Error::InvalidArgument);
        }
        const VkImageLayout oldLayout =
            imageLayout(barrier.oldLayout, impl_->device->vulkanCapabilities.unifiedImageLayouts);
        const VkImageLayout newLayout =
            imageLayout(barrier.newLayout, impl_->device->vulkanCapabilities.unifiedImageLayouts);
        if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED || newLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
            !layoutValidOnQueue(oldLayout, sourceFlags) || !layoutValidOnQueue(newLayout, sourceFlags) ||
            !layoutValidOnQueue(oldLayout, destinationFlags) || !layoutValidOnQueue(newLayout, destinationFlags)) {
            return makeError(Error::InvalidArgument);
        }
        const auto before = scopeInfo(barrier.before);
        const auto after = scopeInfo(barrier.after);
        images.push_back({
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = before.stage,
            .srcAccessMask = before.access,
            .dstStageMask = after.stage,
            .dstAccessMask = after.access,
            .oldLayout = oldLayout,
            .newLayout = newLayout,
            .srcQueueFamilyIndex = sourceFamily,
            .dstQueueFamilyIndex = destinationFamily,
            .image = texture.image,
            .subresourceRange = {
                aspectForFormat(texture.desc.format),
                barrier.range.baseMip,
                barrier.range.mipCount,
                barrier.range.baseLayer,
                barrier.range.layerCount,
            },
        });
    }

    std::vector<VkBufferMemoryBarrier2> buffers;
    buffers.reserve(desc.buffers.size());
    for (const auto& barrier : desc.buffers) {
        uint32_t sourceFamily = 0;
        uint32_t destinationFamily = 0;
        VkQueueFlags sourceFlags = 0;
        VkQueueFlags destinationFlags = 0;
        if (auto valid = validateOwnershipPair(barrier.sourceQueue, barrier.destinationQueue,
                barrier.before, barrier.after, sourceFamily, destinationFamily,
                sourceFlags, destinationFlags); !valid) {
            return valid;
        }
        auto* allocation = detail::BufferAddressCommandAccess::allocation(barrier.buffer);
        if (!allocation || allocation->device != impl_->device ||
            allocation->buffer == VK_NULL_HANDLE || barrier.buffer.size() == 0 ||
            barrier.buffer.offset() > allocation->desc.size ||
            barrier.buffer.size() > allocation->desc.size - barrier.buffer.offset()) {
            return makeError(Error::InvalidArgument);
        }
        if (detail::queueFamiliesForAccess(*impl_->device, allocation->desc.queueAccess).size() > 1) {
            return makeError(Error::InvalidArgument);
        }
        const auto before = scopeInfo(barrier.before);
        const auto after = scopeInfo(barrier.after);
        buffers.push_back({
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = before.stage,
            .srcAccessMask = before.access,
            .dstStageMask = after.stage,
            .dstAccessMask = after.access,
            .srcQueueFamilyIndex = sourceFamily,
            .dstQueueFamilyIndex = destinationFamily,
            .buffer = allocation->buffer,
            .offset = barrier.buffer.offset(),
            .size = barrier.buffer.size(),
        });
    }

    // Validate all barriers before retaining resources or recording Vulkan commands.
    for (const auto& barrier : desc.textures) {
        if (auto result = retainResource(barrier.texture->impl_); !result) {
            return result;
        }
    }
    for (const auto& barrier : desc.buffers) {
        if (auto result = retainResource(barrier.buffer.retainAllocation()); !result) {
            return result;
        }
    }

    const VkDependencyInfo dependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .bufferMemoryBarrierCount = uint32_t(buffers.size()),
        .pBufferMemoryBarriers = buffers.data(),
        .imageMemoryBarrierCount = uint32_t(images.size()),
        .pImageMemoryBarriers = images.data(),
    };
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, dependency);
    auto& stats = impl_->synchronizationStats;
    ++stats.calls;
    stats.imageTransitions += images.size();
    return {};
}

Result<> CommandBuffer::copyBuffer(const BufferSlice& source, const BufferSlice& destination)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_TRANSFER_BIT | VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT) ||
        !source.validate(deviceIdentity(), BufferUsageBits::TransferSource) ||
        !destination.validate(deviceIdentity(), BufferUsageBits::TransferDestination) || source.size() != destination.size()) {
        return makeError(Error::InvalidArgument);
    }
    if (detail::BufferAddressCommandAccess::overlap(source, destination)) { return makeError(Error::InvalidArgument); }
    auto result = retainResource(source.retainAllocation());
    if (result) { result = retainResource(destination.retainAllocation()); }
    if (!result) { return result; }
    const VkDeviceMemoryCopyKHR copyRegion{
        .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
        .srcRange = {source.deviceAddress(), source.size()}, .srcFlags = detail::BufferAddressCommandAccess::flags(source),
        .dstRange = {destination.deviceAddress(), destination.size()}, .dstFlags = detail::BufferAddressCommandAccess::flags(destination),
    };
    const VkCopyDeviceMemoryInfoKHR copyInfo{.sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR,
        .regionCount = 1, .pRegions = &copyRegion};
    impl_->checkpoint("Copy buffer");
    impl_->device->functions.vkCmdCopyMemoryKHR(impl_->commandBuffer, &copyInfo);
    return {};
}


namespace {

Result<std::vector<VkDecompressMemoryRegionEXT>> prepareDecompressionRegions(
    const detail::CommandBufferImpl* commands, bool recording, std::span<const BufferDecompressionDesc> regions)
{
    if (!validCommandRecording(commands, recording, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
        return makeError(Error::InvalidArgument);
    }
    if (!commands->device->capabilities.memoryDecompression) {
        return makeError(Error::Unsupported);
    }
    if (regions.empty()) { return std::vector<VkDecompressMemoryRegionEXT>{}; }
    if (regions.size() > UINT32_MAX) { return makeError(Error::InvalidArgument); }
    std::vector<VkDecompressMemoryRegionEXT> native;
    struct Range { uint64_t begin, end; bool destination; };
    std::vector<Range> ranges;
    native.reserve(regions.size());
    ranges.reserve(regions.size() * 2);
    for (const auto& region : regions) {
        if (region.destination.size() > 65536 ||
            !validCommandSlice(*commands, region.source, BufferUsageBits::MemoryDecompression, 1, 4) ||
            !validCommandSlice(*commands, region.destination, BufferUsageBits::MemoryDecompression, 1, 4)) {
            return makeError(Error::InvalidArgument);
        }
        const uint64_t source = region.source.deviceAddress();
        const uint64_t destination = region.destination.deviceAddress();
        native.push_back({source, destination, region.source.size(), region.destination.size()});
        ranges.push_back({source, source + region.source.size(), false});
        ranges.push_back({destination, destination + region.destination.size(), true});
    }
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.begin < b.begin; });
    uint64_t sourceEnd = 0, destinationEnd = 0;
    for (const auto& range : ranges) {
        if (range.begin < destinationEnd || (range.destination && range.begin < sourceEnd)) {
            return makeError(Error::InvalidArgument);
        }
        if (range.destination) { destinationEnd = std::max(destinationEnd, range.end); }
        else { sourceEnd = std::max(sourceEnd, range.end); }
    }
    return native;
}

} // namespace

Result<> CommandBuffer::decompressBuffers(std::span<const BufferDecompressionDesc> regions)
{
    auto native = prepareDecompressionRegions(impl_.get(), recording_, regions);
    if (!native) { return makeError(native.error()); }
    if (native->empty()) { return {}; }
    for (const auto& region : regions) {
        auto retained = retainBufferSlices(*this, {region.source, region.destination});
        if (!retained) { return retained; }
    }
    const VkDecompressMemoryInfoEXT info{
        .sType = VK_STRUCTURE_TYPE_DECOMPRESS_MEMORY_INFO_EXT,
        .decompressionMethod = VK_MEMORY_DECOMPRESSION_METHOD_GDEFLATE_1_0_BIT_EXT,
        .regionCount = uint32_t(native->size()),
        .pRegions = native->data(),
    };
    impl_->device->functions.vkCmdDecompressMemoryEXT(impl_->commandBuffer, &info);
    return {};
}

Result<> CommandBuffer::validateDecompressionBuffers(std::span<const BufferDecompressionDesc> regions) const
{
    auto native = prepareDecompressionRegions(impl_.get(), recording_, regions);
    return native ? Result<>{} : makeError(native.error());
}

Result<> CommandBuffer::copyTexture(const TextureCopyDesc& desc)
{
    if (!validCommandRecording(impl_.get(), recording_) ||
        desc.source == nullptr ||
        desc.source->impl_ == nullptr ||
        desc.destination == nullptr ||
        desc.destination->impl_ == nullptr ||
        desc.width == 0 ||
        desc.height == 0 ||
        desc.depth == 0 || desc.layerCount == 0 || desc.source->impl_->device != impl_->device ||
        desc.destination->impl_->device != impl_->device) {
        return makeError(Error::InvalidArgument);
    }

    const auto validRegion = [&](const TextureDesc& texture, uint32_t mip, uint32_t baseLayer) {
        return mip < texture.mipCount && mip < 32 && baseLayer < texture.layerCount &&
            desc.layerCount <= texture.layerCount - baseLayer &&
            desc.width <= std::max(1u, texture.width >> mip) &&
            desc.height <= std::max(1u, texture.height >> mip) &&
            desc.depth <= std::max(1u, texture.depth >> mip);
    };
    if (!validRegion(desc.source->desc(), desc.sourceMipLevel, desc.sourceBaseLayer) ||
        !validRegion(desc.destination->desc(), desc.destinationMipLevel, desc.destinationBaseLayer)) {
        return makeError(Error::InvalidArgument);
    }

    const VkImageAspectFlags sourceAspect = aspectForFormat(desc.source->impl_->desc.format);
    const VkImageAspectFlags destinationAspect = aspectForFormat(desc.destination->impl_->desc.format);
    if (sourceAspect != destinationAspect) {
        return makeError(Error::InvalidArgument);
    }

    VkImageCopy copyRegion{
        .srcSubresource = {
            .aspectMask = sourceAspect,
            .mipLevel = desc.sourceMipLevel,
            .baseArrayLayer = desc.sourceBaseLayer,
            .layerCount = desc.layerCount,
        },
        .srcOffset = {0, 0, 0},
        .dstSubresource = {
            .aspectMask = destinationAspect,
            .mipLevel = desc.destinationMipLevel,
            .baseArrayLayer = desc.destinationBaseLayer,
            .layerCount = desc.layerCount,
        },
        .dstOffset = {0, 0, 0},
        .extent = {desc.width, desc.height, desc.depth},
    };

    impl_->device->functions.vkCmdCopyImage(
        impl_->commandBuffer,
        desc.source->impl_->image,
        imageLayout(TextureLayout::TransferSource, impl_->device->vulkanCapabilities.unifiedImageLayouts),
        desc.destination->impl_->image,
        imageLayout(TextureLayout::TransferDestination, impl_->device->vulkanCapabilities.unifiedImageLayouts),
        1,
        &copyRegion);
    return {};
}

Result<> CommandBuffer::copyTextureToBuffer(const BufferTextureRegion& region)
{
    return copyBufferTexture(region, BufferTextureCopyDirection::ToBuffer);
}

Result<> CommandBuffer::copyBufferToTexture(const BufferTextureRegion& region)
{
    return copyBufferTexture(region, BufferTextureCopyDirection::ToTexture);
}

Result<> CommandBuffer::copyBufferToTextureRegions(std::span<const BufferTextureRegion> regions)
{
    if (!validCommandRecording(impl_.get(), recording_) ||
        regions.empty() ||
        regions.size() > std::numeric_limits<uint32_t>::max()) {
        return makeError(Error::InvalidArgument);
    }

    Texture* const targetTexture = regions.front().texture;
    if (targetTexture == nullptr || targetTexture->impl_ == nullptr ||
        targetTexture->impl_->device != impl_->device) {
        return makeError(Error::InvalidArgument);
    }

    const VkImageAspectFlags aspectMask = aspectForFormat(targetTexture->impl_->desc.format);
    const VkImageLayout dstLayout = imageLayout(
        TextureLayout::TransferDestination,
        impl_->device->vulkanCapabilities.unifiedImageLayouts);

    std::array<VkDeviceMemoryImageCopyKHR, 16> inlineRegions{};
    std::vector<VkDeviceMemoryImageCopyKHR> heapRegions;
    VkDeviceMemoryImageCopyKHR* vkRegions = inlineRegions.data();
    if (regions.size() > inlineRegions.size()) {
        heapRegions.resize(regions.size());
        vkRegions = heapRegions.data();
    }

    for (size_t i = 0; i < regions.size(); ++i) {
        const BufferTextureRegion& desc = regions[i];
        if (desc.texture != targetTexture ||
            desc.width == 0 ||
            desc.height == 0 ||
            desc.depth == 0 ||
            desc.layerCount == 0 ||
            !desc.buffer.validate(deviceIdentity(), BufferUsageBits::TransferSource)) {
            return makeError(Error::InvalidArgument);
        }
        uint32_t bufferRowLength = 0;
        uint32_t bufferImageHeight = 0;
        if (!fillBufferImageLayout(desc, bufferRowLength, bufferImageHeight)) {
            return makeError(Error::InvalidArgument);
        }
        vkRegions[i] = VkDeviceMemoryImageCopyKHR{
            .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_IMAGE_COPY_KHR,
            .addressRange = {desc.buffer.deviceAddress(), desc.buffer.size()},
            .addressFlags = detail::BufferAddressCommandAccess::flags(desc.buffer),
            .addressRowLength = bufferRowLength,
            .addressImageHeight = bufferImageHeight,
            .imageSubresource = {
                .aspectMask = aspectMask,
                .mipLevel = desc.mipLevel,
                .baseArrayLayer = desc.baseLayer,
                .layerCount = desc.layerCount,
            },
            .imageLayout = dstLayout,
            .imageOffset = {desc.textureOffsetX, desc.textureOffsetY, desc.textureOffsetZ},
            .imageExtent = {desc.width, desc.height, desc.depth},
        };
    }

    const void* lastRetained = nullptr;
    for (const BufferTextureRegion& desc : regions) {
        auto allocation = desc.buffer.retainAllocation();
        if (allocation.get() == lastRetained) {
            continue;
        }
        lastRetained = allocation.get();
        auto retained = retainResource(std::move(allocation));
        if (!retained) {
            return retained;
        }
    }

    const VkCopyDeviceMemoryImageInfoKHR copyInfo{
        .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_IMAGE_INFO_KHR,
        .image = targetTexture->impl_->image,
        .regionCount = static_cast<uint32_t>(regions.size()),
        .pRegions = vkRegions,
    };
    impl_->device->functions.vkCmdCopyMemoryToImageKHR(impl_->commandBuffer, &copyInfo);
    return {};
}

Result<> CommandBuffer::copyBufferTexture(const BufferTextureRegion& desc, BufferTextureCopyDirection direction)
{
    if (!validCommandRecording(impl_.get(), recording_) ||
        desc.texture == nullptr ||
        desc.texture->impl_ == nullptr ||
        desc.width == 0 ||
        desc.height == 0 ||
        desc.depth == 0 ||
        desc.layerCount == 0 || desc.texture->impl_->device != impl_->device ||
        !desc.buffer.validate(deviceIdentity(), direction == BufferTextureCopyDirection::ToTexture
            ? BufferUsageBits::TransferSource : BufferUsageBits::TransferDestination)) {
        return makeError(Error::InvalidArgument);
    }

    uint32_t bufferRowLength = 0;
    uint32_t bufferImageHeight = 0;
    if (!fillBufferImageLayout(desc, bufferRowLength, bufferImageHeight)) {
        return makeError(Error::InvalidArgument);
    }

    auto retained = retainResource(desc.buffer.retainAllocation());
    if (!retained) { return retained; }
    const VkDeviceMemoryImageCopyKHR copyRegion{
        .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_IMAGE_COPY_KHR,
        .addressRange = {desc.buffer.deviceAddress(), desc.buffer.size()},
        .addressFlags = detail::BufferAddressCommandAccess::flags(desc.buffer),
        .addressRowLength = bufferRowLength,
        .addressImageHeight = bufferImageHeight,
        .imageSubresource = {
            .aspectMask = aspectForFormat(desc.texture->impl_->desc.format),
            .mipLevel = desc.mipLevel,
            .baseArrayLayer = desc.baseLayer,
            .layerCount = desc.layerCount,
        },
        .imageLayout = imageLayout(direction == BufferTextureCopyDirection::ToTexture
            ? TextureLayout::TransferDestination : TextureLayout::TransferSource,
            impl_->device->vulkanCapabilities.unifiedImageLayouts),
        .imageOffset = {desc.textureOffsetX, desc.textureOffsetY, desc.textureOffsetZ},
        .imageExtent = {desc.width, desc.height, desc.depth},
    };

    const VkCopyDeviceMemoryImageInfoKHR copyInfo{
        .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_IMAGE_INFO_KHR,
        .image = desc.texture->impl_->image,
        .regionCount = 1,
        .pRegions = &copyRegion,
    };
    if (direction == BufferTextureCopyDirection::ToTexture) {
        impl_->device->functions.vkCmdCopyMemoryToImageKHR(impl_->commandBuffer, &copyInfo);
    } else {
        impl_->device->functions.vkCmdCopyImageToMemoryKHR(impl_->commandBuffer, &copyInfo);
    }
    return {};
}

void CommandBuffer::hostWriteBarrier()
{
    if (!validCommandRecording(impl_.get(), recording_)) {
        return;
    }
    const VkMemoryBarrier2 barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
        .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT |
            VK_ACCESS_2_MEMORY_WRITE_BIT,
    };
    const VkDependencyInfo dependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &barrier,
    };
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, dependency);
}

Result<> CommandBuffer::clearColorTexture(Texture& texture, TextureLayout layout, const ColorValue& color)
{
    if (texture.impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    const TextureDesc& desc = texture.impl_->desc;
    return clearColorTexture(texture, layout, color, {0, desc.mipCount, 0, desc.layerCount});
}

Result<> CommandBuffer::clearColorTexture(Texture& texture, TextureLayout layout, const ColorValue& color,
    const TextureSubresourceRange& range)
{
    if (!validCommandRecording(impl_.get(), recording_) || texture.impl_ == nullptr || texture.impl_->image == VK_NULL_HANDLE ||
        texture.impl_->device != impl_->device ||
        (layout != TextureLayout::TransferDestination && layout != TextureLayout::General)) {
        return makeError(Error::InvalidArgument);
    }
    const TextureDesc& desc = texture.impl_->desc;
    if (aspectForFormat(desc.format) != VK_IMAGE_ASPECT_COLOR_BIT || !range.valid(desc.mipCount, desc.layerCount)) {
        return makeError(Error::InvalidArgument);
    }

    const VkClearColorValue clearValue{{color.r, color.g, color.b, color.a}};
    const VkImageSubresourceRange vkRange{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = range.baseMip,
        .levelCount = range.mipCount,
        .baseArrayLayer = range.baseLayer,
        .layerCount = range.layerCount,
    };
    impl_->device->functions.vkCmdClearColorImage(
        impl_->commandBuffer,
        texture.impl_->image,
        imageLayout(layout, impl_->device->vulkanCapabilities.unifiedImageLayouts),
        &clearValue,
        1,
        &vkRange);
    return {};
}

Result<> CommandBuffer::useNativeTextureView(TextureView& view)
{
    if (!validCommandRecording(impl_.get(), recording_) || view.deviceIdentity() != deviceIdentity()) { return makeError(Error::InvalidArgument); }
    auto result = view.impl_->materialize();
    return result ? retainResource(view.impl_) : result;
}

Result<> CommandBuffer::beginRendering(const RenderingDesc& desc)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_GRAPHICS_BIT)) {
        return makeError(Error::InvalidArgument);
    }
    if (desc.layerCount == 0 || desc.layerCount > impl_->device->physicalProperties.core.limits.maxFramebufferLayers ||
        (desc.colorAttachments.size() > UINT32_MAX) ||
        (desc.depthStencilAttachment && !desc.depthStencilAttachment->view)) {
        return makeError(Error::InvalidArgument);
    }

    std::vector<VkRenderingAttachmentInfo> colorAttachments;
    colorAttachments.reserve(desc.colorAttachments.size());
    VkRenderingAttachmentInfo depthAttachment{};
    const VkRenderingAttachmentInfo* depthAttachmentPtr = nullptr;

    for (uint32_t index = 0; index < desc.colorAttachments.size(); ++index) {
        const RenderingAttachmentDesc& attachment = desc.colorAttachments[index];
        if (attachment.view == nullptr || attachment.view->impl_ == nullptr ||
            attachment.view->desc().range.layerCount < desc.layerCount) {
            return makeError(Error::InvalidArgument);
        }

        auto result = useNativeTextureView(*attachment.view);
        if (!result) { return result; }
        const ColorValue& clear = attachment.clearColor;
        colorAttachments.push_back({
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = attachment.view->impl_->view,
            .imageLayout = imageLayout(attachment.layout, impl_->device->vulkanCapabilities.unifiedImageLayouts),
            .loadOp = toVkLoadOp(attachment.loadOp),
            .storeOp = toVkStoreOp(attachment.storeOp),
            .clearValue = {
                .color = {{clear.r, clear.g, clear.b, clear.a}},
            },
        });
    }

    if (desc.depthStencilAttachment != nullptr) {
        const RenderingAttachmentDesc& attachment = *desc.depthStencilAttachment;
        if (attachment.view->impl_ == nullptr || attachment.view->desc().range.layerCount < desc.layerCount) {
            return makeError(Error::InvalidArgument);
        }
        auto result = useNativeTextureView(*attachment.view);
        if (!result) { return result; }
        depthAttachment = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = attachment.view->impl_->view,
            .imageLayout = imageLayout(attachment.layout, impl_->device->vulkanCapabilities.unifiedImageLayouts),
            .loadOp = toVkLoadOp(attachment.loadOp),
            .storeOp = toVkStoreOp(attachment.storeOp),
            .clearValue = {
                .depthStencil = {attachment.clearDepth, attachment.clearStencil},
            },
        };
        depthAttachmentPtr = &depthAttachment;
    }

    VkRenderingInfo renderingInfo{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {
            .offset = {desc.renderArea.x, desc.renderArea.y},
            .extent = {desc.renderArea.width, desc.renderArea.height},
        },
        .layerCount = desc.layerCount,
        .colorAttachmentCount = static_cast<uint32_t>(colorAttachments.size()),
        .pColorAttachments = colorAttachments.data(),
        .pDepthAttachment = depthAttachmentPtr,
    };
    impl_->device->functions.vkCmdBeginRendering(impl_->commandBuffer, &renderingInfo);
    observeRHICommand(RHICommandEvent::BeginRendering, this);
    return {};
}

static void clearAttachment(detail::CommandBufferImpl& commands, const VkClearAttachment& attachment, const Rect& rect)
{
    const VkClearRect clearRect{
        .rect = {
            .offset = {rect.x, rect.y},
            .extent = {rect.width, rect.height},
        },
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
    commands.device->functions.vkCmdClearAttachments(commands.commandBuffer, 1, &attachment, 1, &clearRect);
}

void CommandBuffer::clearColorAttachment(uint32_t attachmentIndex, const ColorValue& color, const Rect& rect)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_GRAPHICS_BIT)) {
        return;
    }

    const VkClearAttachment attachment{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .colorAttachment = attachmentIndex,
        .clearValue = {
            .color = {{color.r, color.g, color.b, color.a}},
        },
    };

    clearAttachment(*impl_, attachment, rect);
}

void CommandBuffer::clearDepthAttachment(float depth, const Rect& rect)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_GRAPHICS_BIT)) {
        return;
    }
    const VkClearAttachment attachment{
        .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
        .clearValue = {.depthStencil = {depth, 0}},
    };
    clearAttachment(*impl_, attachment, rect);
}

void CommandBuffer::endRendering()
{
    if (validCommandRecording(impl_.get(), recording_, VK_QUEUE_GRAPHICS_BIT)) {
        impl_->device->functions.vkCmdEndRendering(impl_->commandBuffer);
        observeRHICommand(RHICommandEvent::EndRendering, this);
    }
}

Result<> CommandBuffer::setViewport(const Viewport& viewport)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_GRAPHICS_BIT)) {
        return makeError(Error::InvalidArgument);
    }

    if (!std::isfinite(viewport.x) || !std::isfinite(viewport.y) ||
        !std::isfinite(viewport.width) || !std::isfinite(viewport.height) ||
        !std::isfinite(viewport.minDepth) || !std::isfinite(viewport.maxDepth) ||
        viewport.width <= 0 || viewport.height == 0 || viewport.minDepth < 0 || viewport.minDepth > 1 ||
        viewport.maxDepth < 0 || viewport.maxDepth > 1) {
        return makeError(Error::InvalidArgument);
    }
    VkViewport vkViewport{
        .x = viewport.x,
        .y = viewport.y,
        .width = viewport.width,
        .height = viewport.height,
        .minDepth = viewport.minDepth,
        .maxDepth = viewport.maxDepth,
    };
    impl_->currentViewport = viewport;
    impl_->hasCurrentViewport = true;
    impl_->device->functions.vkCmdSetViewport(impl_->commandBuffer, 0, 1, &vkViewport);
    if (impl_->currentGraphicsShaderObjectBound && impl_->device->functions.vkCmdSetViewportWithCountEXT != nullptr) {
        impl_->device->functions.vkCmdSetViewportWithCountEXT(impl_->commandBuffer, 1, &vkViewport);
    }
    return {};
}

void CommandBuffer::setScissor(const Rect& scissor)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_GRAPHICS_BIT)) {
        return;
    }

    VkRect2D vkScissor{
        .offset = {scissor.x, scissor.y},
        .extent = {scissor.width, scissor.height},
    };
    impl_->currentScissor = scissor;
    impl_->hasCurrentScissor = true;
    impl_->device->functions.vkCmdSetScissor(impl_->commandBuffer, 0, 1, &vkScissor);
    if (impl_->currentGraphicsShaderObjectBound && impl_->device->functions.vkCmdSetScissorWithCountEXT != nullptr) {
        impl_->device->functions.vkCmdSetScissorWithCountEXT(impl_->commandBuffer, 1, &vkScissor);
    }
}

void CommandBuffer::setDepthStencilState(const DepthStencilState& state)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_GRAPHICS_BIT)) {
        return;
    }

    if (impl_->device->functions.vkCmdSetDepthTestEnableEXT != nullptr) {
        impl_->device->functions.vkCmdSetDepthTestEnableEXT(
            impl_->commandBuffer,
            state.depthTestEnable ? VK_TRUE : VK_FALSE);
    }
    if (impl_->device->functions.vkCmdSetDepthWriteEnableEXT != nullptr) {
        impl_->device->functions.vkCmdSetDepthWriteEnableEXT(
            impl_->commandBuffer,
            state.depthWriteEnable ? VK_TRUE : VK_FALSE);
    }
    if (impl_->device->functions.vkCmdSetDepthCompareOpEXT != nullptr) {
        impl_->device->functions.vkCmdSetDepthCompareOpEXT(
            impl_->commandBuffer,
            toVkCompareOp(state.depthCompareOp));
    }
}

namespace {

struct GraphicsShaderObjectStages {
    std::array<VkShaderStageFlagBits, 7> stages{VK_SHADER_STAGE_VERTEX_BIT,
        VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
        VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_FRAGMENT_BIT};
    uint32_t count = 5;
};

GraphicsShaderObjectStages graphicsShaderObjectStages(const DeviceCapabilities& capabilities)
{
    GraphicsShaderObjectStages result;
    // Enabled task/mesh stages must have an explicit binding, including null
    // bindings when executing a conventional vertex/fragment program.
    if (capabilities.taskShader) { result.stages[result.count++] = VK_SHADER_STAGE_TASK_BIT_EXT; }
    if (capabilities.meshShader) { result.stages[result.count++] = VK_SHADER_STAGE_MESH_BIT_EXT; }
    return result;
}

void clearGraphicsShaderObjects(detail::CommandBufferImpl& commandBuffer)
{
    if (!commandBuffer.currentGraphicsShaderObjectBound ||
        commandBuffer.device == nullptr ||
        !commandBuffer.device->capabilities.shaderObject ||
        commandBuffer.device->functions.vkCmdBindShadersEXT == nullptr) {
        commandBuffer.currentGraphicsShaderObjectBound = false;
        commandBuffer.currentGraphicsShaderObjectUsesBindlessHeap = false;
        return;
    }

    const auto stages = graphicsShaderObjectStages(commandBuffer.device->capabilities);
    commandBuffer.device->functions.vkCmdBindShadersEXT(
        commandBuffer.commandBuffer,
        stages.count,
        stages.stages.data(),
        nullptr);
    commandBuffer.currentGraphicsShaderObjectBound = false;
    commandBuffer.currentGraphicsShaderObjectUsesBindlessHeap = false;
}

// Descriptor indices in the payload are already relative to the bound heap.
// Push the exact caller ABI from byte zero; no backend header is prepended.
bool validPushData(const detail::CommandBufferImpl& commandBuffer, const void* data, uint32_t byteSize)
{
    return (!byteSize || data) && !(byteSize & 3u) &&
        byteSize <= commandBuffer.device->descriptorHeapWriter.maxPushDataSize();
}

void pushCurrentBindlessData(detail::CommandBufferImpl& commandBuffer)
{
    const auto& payload = commandBuffer.currentBindlessUserData;
    const bool needsDescriptorHeapPush =
        commandBuffer.currentGraphicsPipelineUsesBindlessHeap ||
        commandBuffer.currentComputePipelineUsesBindlessHeap ||
        (commandBuffer.currentRayTracingPipeline && commandBuffer.currentRayTracingPipeline->usesBindlessHeap) ||
        commandBuffer.currentGraphicsShaderObjectUsesBindlessHeap;
    if (needsDescriptorHeapPush &&
        !payload.empty() &&
        commandBuffer.device != nullptr &&
        commandBuffer.device->bindlessDescriptorHeapEnabled &&
        commandBuffer.device->descriptorHeapWriter.maxPushDataSize() >= payload.size() &&
        commandBuffer.device->functions.vkCmdPushDataEXT != nullptr) {
        const VkPushDataInfoEXT pushInfo{
            .sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
            .offset = 0,
            .data = {
                .address = payload.data(),
                .size = payload.size(),
            },
        };
        commandBuffer.device->functions.vkCmdPushDataEXT(commandBuffer.commandBuffer, &pushInfo);
    }
}

} // namespace

Result<> CommandBuffer::bindExecution(const PreparedExecution& execution)
{
    return bindExecutionImpl(execution, nullptr, 0, false);
}

Result<> CommandBuffer::bindExecutionImpl(
    const PreparedExecution& execution,
    const void* data,
    uint32_t byteSize,
    bool replaceData)
{
    if (!validCommandRecording(impl_.get(), recording_, execution.kind() != ExecutionKind::Raster
            ? VK_QUEUE_COMPUTE_BIT : VK_QUEUE_GRAPHICS_BIT) ||
        !execution.valid() || execution.deviceIdentity() != deviceIdentity() ||
        (execution.shaders_ && execution.raster_.colorAttachmentCount > 8) ||
        (replaceData && !validPushData(*impl_, data, byteSize))) { return makeError(Error::InvalidArgument); }
    if (execution.rayTracing_) {
        auto result = retainResource(execution.rayTracing_);
        if (!result) { return result; }
        const auto& pipeline = *execution.rayTracing_;
        impl_->device->functions.vkCmdBindPipeline(impl_->commandBuffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipeline.pipeline);
        impl_->currentRayTracingPipeline = execution.rayTracing_.get();
    } else if (execution.compute_) {
        auto result = retainResource(execution.compute_);
        if (!result) { return result; }
        const auto& pipeline = *execution.compute_;
        if (pipeline.shaderObject != VK_NULL_HANDLE) {
            const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
            impl_->device->functions.vkCmdBindShadersEXT(impl_->commandBuffer, 1, &stage, &pipeline.shaderObject);
        } else {
            impl_->device->functions.vkCmdBindPipeline(impl_->commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
        }
        impl_->currentComputePipeline = pipeline.pipeline;
        impl_->currentComputeShaderObject = pipeline.shaderObject;
        impl_->currentComputePipelineLayout = pipeline.layout;
        impl_->currentComputePipelineUsesBindlessHeap = pipeline.usesBindlessHeap;
    } else if (execution.graphics_) {
        auto result = retainResource(execution.graphics_);
        if (!result) { return result; }
        const auto& pipeline = *execution.graphics_;
        clearGraphicsShaderObjects(*impl_);
        impl_->device->functions.vkCmdBindPipeline(impl_->commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.pipeline);
        impl_->currentGraphicsPipelineLayout = pipeline.layout;
        impl_->currentGraphicsPipelineUsesBindlessHeap = pipeline.usesBindlessHeap;
    } else {
        if (!impl_->device->capabilities.shaderObject || !impl_->device->functions.vkCmdBindShadersEXT) { return makeError(Error::Unsupported); }
        auto result = retainResource(execution.shaders_);
        if (!result) { return result; }
        const auto& program = *execution.shaders_;
        const auto stages = graphicsShaderObjectStages(impl_->device->capabilities);
        const std::array<VkShaderEXT, 7> shaders{program.vertexShader, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, program.fragmentShader};
        impl_->device->functions.vkCmdBindShadersEXT(impl_->commandBuffer, stages.count, stages.stages.data(), shaders.data());
        impl_->currentGraphicsPipelineLayout = VK_NULL_HANDLE;
        impl_->currentGraphicsPipelineUsesBindlessHeap = false;
        impl_->currentGraphicsShaderObjectBound = true;
        impl_->currentGraphicsShaderObjectUsesBindlessHeap = program.usesBindlessHeap;
        setGraphicsShaderObjectState();
        setDepthStencilState(execution.raster_.depthStencil);
        impl_->device->functions.vkCmdSetCullModeEXT(impl_->commandBuffer, toVkCullMode(execution.raster_.rasterization.cullMode));
        impl_->device->functions.vkCmdSetFrontFaceEXT(impl_->commandBuffer, toVkFrontFace(execution.raster_.rasterization.frontFace));
        if (execution.raster_.colorAttachmentCount > ColorBlendState::kMaxAttachments) {
            return makeError(Error::InvalidArgument);
        }
        for (uint32_t i = 0; i < execution.raster_.colorAttachmentCount; ++i) {
            const auto& att = execution.raster_.colorBlend.attachments[i];
            const VkBool32 blend = att.blendEnable ? VK_TRUE : VK_FALSE;
            const VkColorBlendEquationEXT equation{
                toVkBlendFactor(att.srcColorBlendFactor),
                toVkBlendFactor(att.dstColorBlendFactor),
                toVkBlendOp(att.colorBlendOp),
                toVkBlendFactor(att.srcAlphaBlendFactor),
                toVkBlendFactor(att.dstAlphaBlendFactor),
                toVkBlendOp(att.alphaBlendOp),
            };
            const VkColorComponentFlags mask = toVkColorWriteMask(att.colorWriteMask);
            impl_->device->functions.vkCmdSetColorBlendEnableEXT(impl_->commandBuffer, i, 1, &blend);
            impl_->device->functions.vkCmdSetColorBlendEquationEXT(impl_->commandBuffer, i, 1, &equation);
            impl_->device->functions.vkCmdSetColorWriteMaskEXT(impl_->commandBuffer, i, 1, &mask);
        }
        if (impl_->device->functions.vkCmdSetBlendConstants != nullptr) {
            impl_->device->functions.vkCmdSetBlendConstants(
                impl_->commandBuffer, execution.raster_.colorBlend.blendConstants.data());
        }

    }
    if (replaceData) {
        impl_->currentBindlessUserData.resize(byteSize);
        if (byteSize) { std::memcpy(impl_->currentBindlessUserData.data(), data, byteSize); }
    }
    if (impl_->currentBindlessHeap) { pushCurrentBindlessData(*impl_); }
    return {};
}

Result<> CommandBuffer::bindExecution(const PreparedExecution& execution, const void* data, uint32_t byteSize)
{
    return bindExecutionImpl(execution, data, byteSize, true);
}

void CommandBuffer::setGraphicsShaderObjectState()
{
    if (impl_ == nullptr ||
        impl_->device == nullptr ||
        !impl_->device->capabilities.shaderObject) {
        return;
    }

    if (impl_->device->functions.vkCmdSetVertexInputEXT != nullptr) {
        impl_->device->functions.vkCmdSetVertexInputEXT(impl_->commandBuffer, 0, nullptr, 0, nullptr);
    }
    if (impl_->device->functions.vkCmdSetPrimitiveTopologyEXT != nullptr) {
        impl_->device->functions.vkCmdSetPrimitiveTopologyEXT(impl_->commandBuffer, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    }
    if (impl_->device->functions.vkCmdSetPrimitiveRestartEnableEXT != nullptr) {
        impl_->device->functions.vkCmdSetPrimitiveRestartEnableEXT(impl_->commandBuffer, VK_FALSE);
    }
    if (impl_->device->functions.vkCmdSetRasterizerDiscardEnableEXT != nullptr) {
        impl_->device->functions.vkCmdSetRasterizerDiscardEnableEXT(impl_->commandBuffer, VK_FALSE);
    }
    if (impl_->device->functions.vkCmdSetPolygonModeEXT != nullptr) {
        impl_->device->functions.vkCmdSetPolygonModeEXT(impl_->commandBuffer, VK_POLYGON_MODE_FILL);
    }
    if (impl_->device->functions.vkCmdSetCullModeEXT != nullptr) {
        impl_->device->functions.vkCmdSetCullModeEXT(impl_->commandBuffer, VK_CULL_MODE_NONE);
    }
    if (impl_->device->functions.vkCmdSetFrontFaceEXT != nullptr) {
        impl_->device->functions.vkCmdSetFrontFaceEXT(impl_->commandBuffer, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    }
    if (impl_->device->functions.vkCmdSetDepthClampEnableEXT != nullptr) {
        impl_->device->functions.vkCmdSetDepthClampEnableEXT(impl_->commandBuffer, VK_FALSE);
    }
    if (impl_->device->functions.vkCmdSetDepthBiasEnableEXT != nullptr) {
        impl_->device->functions.vkCmdSetDepthBiasEnableEXT(impl_->commandBuffer, VK_FALSE);
    }
    impl_->device->functions.vkCmdSetLineWidth(impl_->commandBuffer, 1.0f);
    if (impl_->device->functions.vkCmdSetRasterizationSamplesEXT != nullptr) {
        impl_->device->functions.vkCmdSetRasterizationSamplesEXT(impl_->commandBuffer, VK_SAMPLE_COUNT_1_BIT);
    }
    if (impl_->device->functions.vkCmdSetSampleMaskEXT != nullptr) {
        const VkSampleMask sampleMask = 0xffffffffu;
        impl_->device->functions.vkCmdSetSampleMaskEXT(impl_->commandBuffer, VK_SAMPLE_COUNT_1_BIT, &sampleMask);
    }
    if (impl_->device->functions.vkCmdSetAlphaToCoverageEnableEXT != nullptr) {
        impl_->device->functions.vkCmdSetAlphaToCoverageEnableEXT(impl_->commandBuffer, VK_FALSE);
    }
    if (impl_->device->functions.vkCmdSetAlphaToOneEnableEXT != nullptr) {
        impl_->device->functions.vkCmdSetAlphaToOneEnableEXT(impl_->commandBuffer, VK_FALSE);
    }
    if (impl_->device->functions.vkCmdSetDepthTestEnableEXT != nullptr) {
        impl_->device->functions.vkCmdSetDepthTestEnableEXT(impl_->commandBuffer, VK_FALSE);
    }
    if (impl_->device->functions.vkCmdSetDepthWriteEnableEXT != nullptr) {
        impl_->device->functions.vkCmdSetDepthWriteEnableEXT(impl_->commandBuffer, VK_FALSE);
    }
    if (impl_->device->functions.vkCmdSetDepthCompareOpEXT != nullptr) {
        impl_->device->functions.vkCmdSetDepthCompareOpEXT(impl_->commandBuffer, VK_COMPARE_OP_ALWAYS);
    }
    if (impl_->device->functions.vkCmdSetDepthBoundsTestEnableEXT != nullptr) {
        impl_->device->functions.vkCmdSetDepthBoundsTestEnableEXT(impl_->commandBuffer, VK_FALSE);
    }
    if (impl_->device->functions.vkCmdSetStencilTestEnableEXT != nullptr) {
        impl_->device->functions.vkCmdSetStencilTestEnableEXT(impl_->commandBuffer, VK_FALSE);
    }
    if (impl_->device->functions.vkCmdSetColorBlendEnableEXT != nullptr) {
        const VkBool32 blendEnable = VK_FALSE;
        impl_->device->functions.vkCmdSetColorBlendEnableEXT(impl_->commandBuffer, 0, 1, &blendEnable);
    }
    if (impl_->device->functions.vkCmdSetColorBlendEquationEXT != nullptr) {
        const VkColorBlendEquationEXT blendEquation{
            .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
            .colorBlendOp = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
            .alphaBlendOp = VK_BLEND_OP_ADD,
        };
        impl_->device->functions.vkCmdSetColorBlendEquationEXT(impl_->commandBuffer, 0, 1, &blendEquation);
    }
    if (impl_->device->functions.vkCmdSetColorWriteMaskEXT != nullptr) {
        const VkColorComponentFlags colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT |
            VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT |
            VK_COLOR_COMPONENT_A_BIT;
        impl_->device->functions.vkCmdSetColorWriteMaskEXT(impl_->commandBuffer, 0, 1, &colorWriteMask);
    }
    if (impl_->device->functions.vkCmdSetLogicOpEnableEXT != nullptr) {
        impl_->device->functions.vkCmdSetLogicOpEnableEXT(impl_->commandBuffer, VK_FALSE);
    }
    if (impl_->device->functions.vkCmdSetLogicOpEXT != nullptr) {
        impl_->device->functions.vkCmdSetLogicOpEXT(impl_->commandBuffer, VK_LOGIC_OP_COPY);
    }

    if (impl_->hasCurrentViewport && impl_->device->functions.vkCmdSetViewportWithCountEXT != nullptr) {
        const VkViewport viewport{
            .x = impl_->currentViewport.x,
            .y = impl_->currentViewport.y,
            .width = impl_->currentViewport.width,
            .height = impl_->currentViewport.height,
            .minDepth = impl_->currentViewport.minDepth,
            .maxDepth = impl_->currentViewport.maxDepth,
        };
        impl_->device->functions.vkCmdSetViewportWithCountEXT(impl_->commandBuffer, 1, &viewport);
    }
    if (impl_->hasCurrentScissor && impl_->device->functions.vkCmdSetScissorWithCountEXT != nullptr) {
        const VkRect2D scissor{
            .offset = {impl_->currentScissor.x, impl_->currentScissor.y},
            .extent = {impl_->currentScissor.width, impl_->currentScissor.height},
        };
        impl_->device->functions.vkCmdSetScissorWithCountEXT(impl_->commandBuffer, 1, &scissor);
    }
}

Result<> CommandBuffer::bindBindlessHeap(BindlessHeap& heap)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT) ||
        !heap.impl_ || heap.impl_->device != impl_->device) { return makeError(Error::InvalidArgument); }
    if (impl_->currentBindlessHeap == heap.impl_.get()) { return {}; }
    impl_->currentBindlessHeap = heap.impl_.get();
    heap.impl_->heap.bind(impl_->commandBuffer, heap.impl_->samplerHeap.address, heap.impl_->resourceHeap.address);
    pushCurrentBindlessData(*impl_);
    return {};
}

Result<> CommandBuffer::pushBindlessData(const void* data, uint32_t byteSize)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT) ||
        !validPushData(*impl_, data, byteSize)) { return makeError(Error::InvalidArgument); }
    impl_->currentBindlessUserData.resize(byteSize);
    if (byteSize) { std::memcpy(impl_->currentBindlessUserData.data(), data, byteSize); }
    if (impl_->currentBindlessHeap) { pushCurrentBindlessData(*impl_); }
    return {};
}

Result<> CommandBuffer::recordIsolatedCompute(const std::function<Result<>()>& record)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_COMPUTE_BIT) || !record) {
        return makeError(Error::InvalidArgument);
    }
    const auto pipeline = impl_->currentComputePipeline;
    const auto shaderObject = impl_->currentComputeShaderObject;
    const auto layout = impl_->currentComputePipelineLayout;
    const auto usesHeap = impl_->currentComputePipelineUsesBindlessHeap;
    auto* heap = impl_->currentBindlessHeap;
    auto data = impl_->currentBindlessUserData;
    const auto restore = [&] {
        impl_->currentComputePipeline = pipeline;
        impl_->currentComputeShaderObject = shaderObject;
        impl_->currentComputePipelineLayout = layout;
        impl_->currentComputePipelineUsesBindlessHeap = usesHeap;
        impl_->currentBindlessHeap = heap;
        impl_->currentBindlessUserData = std::move(data);
        if (shaderObject) {
            const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
            impl_->device->functions.vkCmdBindShadersEXT(impl_->commandBuffer, 1, &stage, &shaderObject);
        } else if (pipeline) { impl_->device->functions.vkCmdBindPipeline(impl_->commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline); }
        if (heap) {
            heap->heap.bind(impl_->commandBuffer, heap->samplerHeap.address, heap->resourceHeap.address);
            pushCurrentBindlessData(*impl_);
        }
    };
    try {
        const auto result = record();
        restore();
        return result;
    } catch (...) { restore(); throw; }
}

Result<> CommandBuffer::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_GRAPHICS_BIT)) {
        return makeError(Error::InvalidArgument);
    }
    if (!vertexCount || !instanceCount) { return {}; }
    impl_->device->functions.vkCmdDraw(impl_->commandBuffer, vertexCount, instanceCount, firstVertex, firstInstance);
    observeRHICommand(RHICommandEvent::Draw, this);
    return {};
}

Result<> CommandBuffer::drawIndirect(const BufferSlice& arguments)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_GRAPHICS_BIT) ||
        !arguments.validate(deviceIdentity(), BufferUsageBits::Indirect, 4, sizeof(VkDrawIndirectCommand))) {
        return makeError(Error::InvalidArgument);
    }
    if (auto result = retainResource(arguments.retainAllocation()); !result) { return result; }
    const VkDrawIndirect2InfoKHR info{
        .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR,
        .addressRange = {arguments.deviceAddress(), sizeof(VkDrawIndirectCommand), sizeof(VkDrawIndirectCommand)},
        .addressFlags = detail::BufferAddressCommandAccess::flags(arguments),
        .drawCount = 1,
    };
    impl_->device->functions.vkCmdDrawIndirect2KHR(impl_->commandBuffer, &info);
    observeRHICommand(RHICommandEvent::Draw, this);
    return {};
}

Result<> CommandBuffer::drawMeshTasks(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_GRAPHICS_BIT)) {
        return makeError(Error::InvalidArgument);
    }
    if (!groupCountX || !groupCountY || !groupCountZ) { return {}; }
#ifdef VK_EXT_mesh_shader
    if (!impl_->device->capabilities.meshShader || impl_->device->functions.vkCmdDrawMeshTasksEXT == nullptr) {
        return makeError(Error::Unsupported);
    }
    impl_->device->functions.vkCmdDrawMeshTasksEXT(impl_->commandBuffer, groupCountX, groupCountY, groupCountZ);
    observeRHICommand(RHICommandEvent::Draw, this);
#else
    return makeError(Error::Unsupported);
#endif
    return {};
}

Result<> CommandBuffer::drawMeshTasksIndirect(const BufferSlice& arguments, uint32_t drawCount)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_GRAPHICS_BIT)) {
        return makeError(Error::InvalidArgument);
    }
    if (!drawCount) { return {}; }
    const uint64_t argumentBytes = uint64_t(drawCount) * sizeof(VkDrawMeshTasksIndirectCommandEXT);
    if (drawCount > impl_->device->capabilities.maxDrawIndirectCount ||
        !arguments.validate(deviceIdentity(), BufferUsageBits::Indirect, 4, argumentBytes)) {
        return makeError(Error::InvalidArgument);
    }
#ifdef VK_EXT_mesh_shader
    if (!impl_->device->capabilities.meshShader || impl_->device->functions.vkCmdDrawMeshTasksIndirect2EXT == nullptr) {
        return makeError(Error::Unsupported);
    }
    auto retained = retainResource(arguments.retainAllocation());
    if (!retained) { return retained; }
    const VkDrawIndirect2InfoKHR info{
        .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR,
        .addressRange = {arguments.deviceAddress(), argumentBytes, sizeof(VkDrawMeshTasksIndirectCommandEXT)},
        .addressFlags = detail::BufferAddressCommandAccess::flags(arguments),
        .drawCount = drawCount,
    };
    impl_->device->functions.vkCmdDrawMeshTasksIndirect2EXT(impl_->commandBuffer, &info);
    observeRHICommand(RHICommandEvent::Draw, this);
#else
    return makeError(Error::Unsupported);
#endif
    return {};
}

Result<> CommandBuffer::dispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_COMPUTE_BIT)) { return makeError(Error::InvalidArgument); }
    if (!groupCountX || !groupCountY || !groupCountZ) { return {}; }
    const auto& limits = impl_->device->physicalProperties.core.limits.maxComputeWorkGroupCount;
    if (groupCountX > limits[0] || groupCountY > limits[1] || groupCountZ > limits[2]) { return makeError(Error::InvalidArgument); }
    impl_->device->functions.vkCmdDispatch(impl_->commandBuffer, groupCountX, groupCountY, groupCountZ);
    observeRHICommand(RHICommandEvent::Dispatch, this);
    return {};
}


Result<> CommandBuffer::dispatchIndirect(const BufferSlice& arguments)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_COMPUTE_BIT) ||
        !arguments.validate(deviceIdentity(), BufferUsageBits::Indirect, 4, sizeof(VkDispatchIndirectCommand))) {
        return makeError(Error::InvalidArgument);
    }
    auto result = retainResource(arguments.retainAllocation());
    if (!result) { return result; }
    const VkDispatchIndirect2InfoKHR info{
        .sType = VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR,
        .addressRange = {arguments.deviceAddress(), sizeof(VkDispatchIndirectCommand)},
        .addressFlags = detail::BufferAddressCommandAccess::flags(arguments),
    };
    impl_->device->functions.vkCmdDispatchIndirect2KHR(impl_->commandBuffer, &info);
    observeRHICommand(RHICommandEvent::Dispatch, this);
    return {};
}


Result<> CommandBuffer::commitSparseBuffer(Buffer& buffer, uint64_t targetBytes)
{
    if (!validCommandRecording(impl_.get(), recording_) || !buffer.impl_ ||
        buffer.impl_->device != impl_->device || !buffer.impl_->sparseTimeline || targetBytes > buffer.desc().size) {
        return makeError(Error::InvalidArgument);
    }
    impl_->device->collectSparseBinds();
    auto& allocation = *buffer.impl_;
    std::lock_guard lock(allocation.sparseMutex);
    const uint64_t alignment = allocation.sparseRequirements.alignment;
    const uint64_t bytes = targetBytes + (alignment - targetBytes % alignment) % alignment;
    auto result = retainResource(buffer.impl_);
    if (!result) { return result; }
    // Reserve the dependency before submitting a bind. On failure the existing
    // completed/accepted value remains valid and cannot stall a later submit.
    SemaphoreSubmitDesc wait{.semaphore = allocation.sparseTimeline.get(), .value = allocation.sparseBindValue};
    result = addDependency({&wait, 1}, buffer.impl_);
    if (!result) { return result; }
    result = impl_->device->bindSparse(buffer.impl_, bytes);
    if (!result) { return result; }
    wait.value = allocation.sparseBindValue;
    return addDependency({&wait, 1}, buffer.impl_);
}


METALLIC_RHI_HANDLE_DEFINITIONS(CommandPool)

Result<> CommandPool::reset()
{
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    const Result<> result = resultFromVk(impl_->device->functions.vkResetCommandPool(impl_->device->device, impl_->pool, 0));
    if (result) { impl_->submissions->cancel(); }
    return result;
}

Result<std::unique_ptr<CommandBuffer>> CommandPool::createCommandBuffer()
{
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }

    VkCommandBufferAllocateInfo allocateInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = impl_->pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };

    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    if (impl_->recycleForCapture && !impl_->availableBuffers.empty()) {
        commandBuffer = impl_->availableBuffers.back();
        impl_->availableBuffers.pop_back();
    } else {
        const VkResult result = impl_->device->functions.vkAllocateCommandBuffers(impl_->device->device, &allocateInfo, &commandBuffer);
        if (result != VK_SUCCESS) {
            return std::unexpected(resultFromVk(result).error());
        }
    }

    auto commandBufferImpl = std::make_unique<detail::CommandBufferImpl>();
    commandBufferImpl->submissions = impl_->submissions;
    commandBufferImpl->device = impl_->device;
    commandBufferImpl->pool = impl_->pool;
    commandBufferImpl->commandBuffer = commandBuffer;
    commandBufferImpl->capturePool = impl_->recycleForCapture ? impl_.get() : nullptr;
    commandBufferImpl->queueFamilyIndex = impl_->queueFamilyIndex;
    commandBufferImpl->queueFlags = impl_->queueFlags;
    return std::unique_ptr<CommandBuffer>(new CommandBuffer(std::move(commandBufferImpl)));
}


} // namespace metallic::render
