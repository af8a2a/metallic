#include "VulkanRHIInternal.h"

namespace metallic::render {

using namespace detail;
using vulkan::VulkanSyncScope;
using vulkan::resultFromVk;
using vulkan::imageLayout;
using vulkan::toVkPipelineStages;
using vulkan::scopeInfo;

namespace detail {

bool DeviceImpl::admitMemoryLocked(uint32_t memoryType, uint64_t bytes, MemoryBudgetDomain domain)
{
    auto& state = *memoryBudgetState;
    if (!state.policy.enabled) { return true; }
    const uint32_t heapIndex = memoryProperties.memoryTypes[memoryType].heapIndex;
    if (!(memoryProperties.memoryHeaps[heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) { return true; }
    const auto budget = memoryBudgetLocked();
    const auto& heap = budget.heaps[heapIndex];
    uint64_t available = heap.budgetBytes - std::min(heap.budgetBytes, heap.usageBytes);
    available -= std::min(available, state.policy.safetyBytes);
    available -= std::min(available, state.reservedBytes);
    if (bytes <= available) { return true; }
    ++state.deniedAllocations;
    spdlog::error("[GPUBudget] Allocation denied domain={} requested={} available={} heap={} usage={} budget={} reserved={} safety={}",
        uint32_t(domain), bytes, available, heapIndex, heap.usageBytes, heap.budgetBytes,
        state.reservedBytes, state.policy.safetyBytes);
    spdlog::error("[GPUBudget] Denied allocation context blockBytes={} allocationBytes={} textures={} uploadLocal={}",
        heap.blockBytes, heap.allocationBytes,
        state.domains[size_t(MemoryBudgetDomain::MaterialTextures)].deviceLocalBytes,
        state.domains[size_t(MemoryBudgetDomain::Upload)].deviceLocalBytes);
    return false;
}

void DeviceImpl::trackMemoryLocked(MemoryBudgetDomain domain, uint64_t bytes, bool local, bool add)
{
    auto& state = *memoryBudgetState;
    auto& stats = state.domains[size_t(domain)];
    if (add) {
        stats.allocationBytes += bytes;
        if (local) { stats.deviceLocalBytes += bytes; }
        ++stats.allocationCount;
        stats.peakAllocationBytes = std::max(stats.peakAllocationBytes, stats.allocationBytes);
        state.trackedAllocationBytes += bytes;
        if (local) { state.trackedDeviceLocalBytes += bytes; }
        state.peakTrackedAllocationBytes = std::max(state.peakTrackedAllocationBytes, state.trackedAllocationBytes);
        state.peakTrackedDeviceLocalBytes = std::max(state.peakTrackedDeviceLocalBytes, state.trackedDeviceLocalBytes);
    } else {
        stats.allocationBytes -= bytes;
        if (local) { stats.deviceLocalBytes -= bytes; }
        --stats.allocationCount;
        state.trackedAllocationBytes -= bytes;
        if (local) { state.trackedDeviceLocalBytes -= bytes; }
    }
}

Result<> DeviceImpl::prepareBufferAllocationLocked(
    const VkBufferCreateInfo& info,
    VmaAllocationCreateInfo& allocationInfo,
    MemoryBudgetDomain domain)
{
    uint32_t memoryType = 0;
    const VkResult result = vmaFindMemoryTypeIndexForBufferInfo(allocator, &info, &allocationInfo, &memoryType);
    if (result != VK_SUCCESS) { return resultFromVk(result); }
    VkMemoryRequirements2 requirements{.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    const VkDeviceBufferMemoryRequirements request{.sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS, .pCreateInfo = &info};
    functions.vkGetDeviceBufferMemoryRequirements(device, &request, &requirements);
    if (!admitMemoryLocked(memoryType, requirements.memoryRequirements.size, domain)) { return makeError(Error::OutOfMemory); }
    allocationInfo.memoryTypeBits = 1u << memoryType;
    if (memoryBudgetState->policy.enabled) { allocationInfo.flags |= VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT; }
    return {};
}

void DeviceImpl::collectSparseBinds()
{
    std::lock_guard lock(sparseBindsMutex);
    std::erase_if(pendingSparseBinds, [&](const PendingSparseBind& pending) {
        uint64_t completed = 0;
        return functions.vkGetSemaphoreCounterValue(device, pending.buffer->sparseTimeline->impl_->semaphore,
                   &completed) == VK_SUCCESS && completed >= pending.value;
    });
}

Result<> DeviceImpl::bindSparse(const std::shared_ptr<BufferImpl>& buffer, uint64_t bytes)
{
    // Caller holds sparseMutex. Allocate all ownership records before queue acceptance.
    if (bytes <= buffer->sparseCommitted) { return {}; }
    buffer->sparseBlocks.reserve(buffer->sparseBlocks.size() + 1);
    std::lock_guard pendingLock(sparseBindsMutex);
    pendingSparseBinds.reserve(pendingSparseBinds.size() + 1);
    auto* queue = queues.front()->impl_.get();
    auto requirements = buffer->sparseRequirements;
    requirements.size = bytes - buffer->sparseCommitted;
    VmaAllocationCreateInfo allocationInfo{.usage = VMA_MEMORY_USAGE_GPU_ONLY,
        .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT};
    VmaAllocation allocation = VK_NULL_HANDLE;
    VmaAllocationInfo allocated{};
    {
        std::lock_guard lock(memoryBudgetState->mutex);
        uint32_t memoryType = 0;
        auto result = resultFromVk(vmaFindMemoryTypeIndex(allocator, requirements.memoryTypeBits, &allocationInfo, &memoryType));
        if (!result) { return result; }
        if (!admitMemoryLocked(memoryType, requirements.size, buffer->desc.memoryDomain)) { return makeError(Error::OutOfMemory); }
        allocationInfo.memoryTypeBits = 1u << memoryType;
        if (memoryBudgetState->policy.enabled) { allocationInfo.flags |= VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT; }
        result = resultFromVk(vmaAllocateMemory(allocator, &requirements, &allocationInfo, &allocation, &allocated));
        if (!result) { return result; }
        trackMemoryLocked(buffer->desc.memoryDomain, allocated.size, true, true);
    }
    const uint64_t previousValue = buffer->sparseBindValue;
    const uint64_t value = previousValue + 1;
    const VkSemaphore semaphore = buffer->sparseTimeline->impl_->semaphore;
    const VkSparseMemoryBind bind{.resourceOffset = buffer->sparseCommitted, .size = requirements.size,
        .memory = allocated.deviceMemory, .memoryOffset = allocated.offset};
    const VkSparseBufferMemoryBindInfo bufferBind{.buffer = buffer->buffer, .bindCount = 1, .pBinds = &bind};
    const VkTimelineSemaphoreSubmitInfo timeline{.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .waitSemaphoreValueCount = previousValue ? 1u : 0u, .pWaitSemaphoreValues = &previousValue,
        .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &value};
    const VkBindSparseInfo info{.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, .pNext = &timeline,
        .waitSemaphoreCount = previousValue ? 1u : 0u, .pWaitSemaphores = &semaphore,
        .bufferBindCount = 1, .pBufferBinds = &bufferBind,
        .signalSemaphoreCount = 1, .pSignalSemaphores = &semaphore};
    VkResult result;
    {
        std::lock_guard lock(*queue->nativeMutex);
        result = functions.vkQueueBindSparse(queue->queue, 1, &info, VK_NULL_HANDLE);
    }
    if (result != VK_SUCCESS) {
        std::lock_guard lock(memoryBudgetState->mutex);
        vmaFreeMemory(allocator, allocation);
        trackMemoryLocked(buffer->desc.memoryDomain, allocated.size, true, false);
        return resultFromVk(result);
    }
    buffer->sparseBlocks.push_back({allocation, allocated.size, true});
    buffer->sparseCommitted = bytes;
    buffer->sparseBindValue = value;
    buffer->allocationBytes += allocated.size;
    buffer->memoryInfo.sizeBytes = buffer->allocationBytes;
    buffer->memoryInfo.backingSizeBytes = buffer->allocationBytes;
    pendingSparseBinds.push_back({buffer, value});
    return {};
}

// Keep native ownership in Impl so unique_ptr replacement and wrapper
// destruction perform the same cleanup.

BufferImpl::~BufferImpl()
{
    if (!device || buffer == VK_NULL_HANDLE) { return; }
    vulkan::forgetTraceObject(device->device, VK_OBJECT_TYPE_BUFFER, uint64_t(buffer));
    if (sparseVirtualReservation) {
        std::lock_guard lock(device->memoryBudgetState->mutex);
        device->sparseVirtualBytes -= desc.size;
    }
    if (sparseTimeline) {
        device->functions.vkDestroyBuffer(device->device, buffer, nullptr);
        std::lock_guard lock(device->memoryBudgetState->mutex);
        for (const auto& block : sparseBlocks) {
            vmaFreeMemory(device->allocator, block.allocation);
            device->trackMemoryLocked(desc.memoryDomain, block.bytes, block.deviceLocal, false);
        }
        return;
    }
    // Alias members and temporary unbound buffers own only their native handle.
    // The last retained member releases and accounts for the backing allocation.
    if (aliasAllocation || allocation == VK_NULL_HANDLE) {
        device->functions.vkDestroyBuffer(device->device, buffer, nullptr);
        return;
    }
    std::lock_guard lock(device->memoryBudgetState->mutex);
    if (mapped) { vmaUnmapMemory(device->allocator, allocation); }
    vmaDestroyBuffer(device->allocator, buffer, allocation);
    device->trackMemoryLocked(desc.memoryDomain, allocationBytes, deviceLocal, false);
}

AliasBufferAllocation::~AliasBufferAllocation()
{
    if (!device || allocation == VK_NULL_HANDLE) { return; }
    std::lock_guard lock(device->memoryBudgetState->mutex);
    vmaFreeMemory(device->allocator, allocation);
    device->trackMemoryLocked(memoryDomain, sizeBytes, deviceLocal, false);
}

AliasTextureAllocation::~AliasTextureAllocation()
{
    if (!device || allocation == VK_NULL_HANDLE) { return; }
    std::lock_guard lock(device->memoryBudgetState->mutex);
    vmaFreeMemory(device->allocator, allocation);
    device->trackMemoryLocked(MemoryBudgetDomain::FrameResources, sizeBytes, deviceLocal, false);
}

TextureImpl::~TextureImpl()
{
    if (!device || image == VK_NULL_HANDLE) { return; }
    vulkan::forgetTraceObject(device->device, VK_OBJECT_TYPE_IMAGE, uint64_t(image));
    if (!ownsImage) { return; }
    // Aliased images retain the allocation owner; unbound images are temporary
    // members of a group being created. Neither frees memory or tracks it here.
    if (aliasAllocation || allocation == VK_NULL_HANDLE) {
        device->functions.vkDestroyImage(device->device, image, nullptr);
        return;
    }
    std::lock_guard lock(device->memoryBudgetState->mutex);
    vmaDestroyImage(device->allocator, image, allocation);
    device->trackMemoryLocked(desc.memoryDomain, allocationSize, deviceLocal, false);
}

VkImageViewCreateInfo TextureViewImpl::createInfo() const
{
    auto type = toVkImageViewType(texture->desc.type);
    if (desc.forceArray || desc.range.layerCount > 1) {
        if (type == VK_IMAGE_VIEW_TYPE_1D) { type = VK_IMAGE_VIEW_TYPE_1D_ARRAY; }
        if (type == VK_IMAGE_VIEW_TYPE_2D) { type = VK_IMAGE_VIEW_TYPE_2D_ARRAY; }
    }
    return {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = texture->image,
        .viewType = type, .format = format,
        .components = {static_cast<VkComponentSwizzle>(desc.swizzle[0]),
            static_cast<VkComponentSwizzle>(desc.swizzle[1]), static_cast<VkComponentSwizzle>(desc.swizzle[2]),
            static_cast<VkComponentSwizzle>(desc.swizzle[3])},
        .subresourceRange = {aspectForFormat(desc.format), desc.range.baseMip, desc.range.mipCount, desc.range.baseLayer, desc.range.layerCount}};
}

Result<> TextureViewImpl::materialize()
{
    std::lock_guard lock(mutex);
    if (view != VK_NULL_HANDLE) { return {}; }
    const auto info = createInfo();

    return resultFromVk(device->functions.vkCreateImageView(device->device, &info, nullptr, &view));
}

TextureViewImpl::~TextureViewImpl()
{
    if (device && view != VK_NULL_HANDLE) {
        device->functions.vkDestroyImageView(device->device, view, nullptr);
    }
}


BindlessHeapImpl::~BindlessHeapImpl()
{
    destroyHeapBuffer(samplerHeap);
    destroyHeapBuffer(resourceHeap);
}

Result<> BindlessHeapImpl::initialize(DeviceImpl& owningDevice, const BindlessHeapDesc& heapDesc)
{
    if (!owningDevice.capabilities.bindlessDescriptorHeap) {
        return makeError(Error::Unsupported);
    }
    if (heapDesc.maxSamplers == 0 &&
        heapDesc.maxSampledImages == 0 &&
        heapDesc.maxStorageImages == 0 &&
        heapDesc.maxBuffers == 0) {
        return makeError(Error::InvalidArgument);
    }
    if (heapDesc.maxSampledImages > std::numeric_limits<uint32_t>::max() - heapDesc.maxStorageImages) {
        return makeError(Error::InvalidArgument);
    }

    device = &owningDevice;
    desc = heapDesc;

    VkResult vkResult = heap.initialize(device->physicalProperties.descriptorHeap, device->device, device->functions);
    if (vkResult != VK_SUCCESS) {
        return resultFromVk(vkResult);
    }

    if (desc.maxSamplers > 0) {
        if (heap.setupSamplerHeap(desc.maxSamplers) == 0) {
            return makeError(Error::Unsupported);
        }
        Result<> result = createHeapBuffer(heap.samplerHeapSize(), heap.samplerHeapAlignment(), samplerHeap);
        if (!result) {
            return result;
        }
    }

    const uint32_t maxImages = desc.maxSampledImages + desc.maxStorageImages;
    if (maxImages > 0 || desc.maxBuffers > 0) {
        if (heap.setupResourceHeap(maxImages, desc.maxBuffers) == 0) {
            return makeError(Error::Unsupported);
        }
        return createHeapBuffer(heap.resourceHeapSize(), heap.resourceHeapAlignment(), resourceHeap);
    }
    return {};
}

Result<> BindlessHeapImpl::createHeapBuffer(VkDeviceSize size, VkDeviceSize alignment, BindlessHeapBuffer& outBuffer)
{
    if (device == nullptr || size == 0) {
        return makeError(Error::InvalidArgument);
    }

    const VkDeviceSize paddedSize = size + std::max<VkDeviceSize>(alignment, 1) - 1;
    VkBufferUsageFlags2CreateInfo usage2{
        .sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO,
        .usage = VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_2_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_2_DESCRIPTOR_HEAP_BIT_EXT,
    };
    VkBufferCreateInfo bufferInfo{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &usage2,
        .size = paddedSize,
        .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VmaAllocationCreateInfo allocationInfo{
        .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO,
    };

    VmaAllocationInfo allocatedInfo{};
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    std::unique_lock budgetLock(device->memoryBudgetState->mutex);
    const Result<> admitted = device->prepareBufferAllocationLocked(bufferInfo, allocationInfo, MemoryBudgetDomain::FrameResources);
    if (!admitted) { return admitted; }
    const VkResult vkResult = vmaCreateBuffer(
        device->allocator,
        &bufferInfo,
        &allocationInfo,
        &buffer,
        &allocation,
        &allocatedInfo);
    if (vkResult != VK_SUCCESS) {
        return resultFromVk(vkResult);
    }

    VkBufferDeviceAddressInfo addressInfo{
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = buffer,
    };
    const VkDeviceAddress rawAddress = device->functions.vkGetBufferDeviceAddress(device->device, &addressInfo);
    const VkDeviceAddress address = alignUp(rawAddress, alignment);
    const VkDeviceSize mappedOffset = static_cast<VkDeviceSize>(address - rawAddress);
    if (rawAddress == 0 || address == 0 || mappedOffset + size > paddedSize || allocatedInfo.pMappedData == nullptr) {
        vmaDestroyBuffer(device->allocator, buffer, allocation);
        return makeError(Error::Failure);
    }

    outBuffer = {
        .buffer = buffer,
        .allocation = allocation,
        .mapped = static_cast<uint8_t*>(allocatedInfo.pMappedData) + mappedOffset,
        .address = address,
        .size = size,
        .mappedOffset = mappedOffset,
        .allocationBytes = allocatedInfo.size,
        .deviceLocal = (device->memoryProperties.memoryHeaps[device->memoryProperties.memoryTypes[allocatedInfo.memoryType].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0,
    };
    device->trackMemoryLocked(MemoryBudgetDomain::FrameResources, outBuffer.allocationBytes, outBuffer.deviceLocal, true);
    return {};
}

void BindlessHeapImpl::destroyHeapBuffer(BindlessHeapBuffer& buffer)
{
    if (device != nullptr && buffer.buffer != VK_NULL_HANDLE) {
        std::lock_guard lock(device->memoryBudgetState->mutex);
        vmaDestroyBuffer(device->allocator, buffer.buffer, buffer.allocation);
        device->trackMemoryLocked(MemoryBudgetDomain::FrameResources, buffer.allocationBytes, buffer.deviceLocal, false);
    }
    buffer = {};
}

void BindlessHeapImpl::flushSamplerDirty()
{
    if (device == nullptr || samplerHeap.allocation == VK_NULL_HANDLE) {
        return;
    }
    const DescriptorHeap::DirtyRange dirty = heap.samplerDirtyRange();
    if (dirty.size > 0) {
        vmaFlushAllocation(device->allocator, samplerHeap.allocation, samplerHeap.mappedOffset + dirty.offset, dirty.size);
        heap.clearSamplerDirty();
    }
}

void BindlessHeapImpl::flushResourceDirty()
{
    if (device == nullptr || resourceHeap.allocation == VK_NULL_HANDLE) {
        return;
    }

    const DescriptorHeap::DirtyRange dirtyImages = heap.resourceImageDirtyRange();
    if (dirtyImages.size > 0) {
        vmaFlushAllocation(
            device->allocator,
            resourceHeap.allocation,
            resourceHeap.mappedOffset + dirtyImages.offset,
            dirtyImages.size);
    }
    const DescriptorHeap::DirtyRange dirtyBuffers = heap.resourceBufferDirtyRange();
    if (dirtyBuffers.size > 0) {
        vmaFlushAllocation(
            device->allocator,
            resourceHeap.allocation,
            resourceHeap.mappedOffset + dirtyBuffers.offset,
            dirtyBuffers.size);
    }
    heap.clearResourceDirty();
}


} // namespace detail

METALLIC_RHI_HANDLE_DEFINITIONS(Buffer)

std::shared_ptr<void> Buffer::retainAllocation() const
{
    return impl_;
}

const void* Buffer::deviceIdentity() const
{
    return impl_ ? impl_->device : nullptr;
}


const BufferDesc& Buffer::desc() const
{
    static const BufferDesc emptyDesc;
    return impl_ != nullptr ? impl_->desc : emptyDesc;
}

ResourceMemoryInfo Buffer::memoryInfo() const
{
    if (!impl_) { return {}; }
    std::lock_guard lock(impl_->sparseMutex);
    return impl_->memoryInfo;
}

uint64_t Buffer::deviceAddress() const
{
    return impl_ ? impl_->address : 0;
}

uint64_t Buffer::sparseCommittedBytes() const
{
    if (!impl_) { return 0; }
    std::lock_guard lock(impl_->sparseMutex);
    return impl_->sparseCommitted;
}

uint64_t Buffer::sparseBlockAlignment() const
{
    return impl_ ? impl_->sparseRequirements.alignment : 0;
}

Result<BufferSlice> Buffer::slice(BufferRange range) const
{
    BufferSlice whole;
    whole.allocation_ = impl_;
    whole.size_ = desc().size;
    return whole.subslice(range);
}

const BufferDesc& BufferSlice::allocationDesc() const
{
    static const BufferDesc empty;
    return allocation_ ? allocation_->desc : empty;
}

ResourceMemoryInfo BufferSlice::memoryInfo() const
{
    return allocation_ ? allocation_->memoryInfo : ResourceMemoryInfo{};
}

const void* BufferSlice::deviceIdentity() const
{
    return allocation_ ? allocation_->device : nullptr;
}

uint64_t BufferSlice::deviceAddress() const
{
    return allocation_ && allocation_->address && offset_ <= UINT64_MAX - allocation_->address
        ? allocation_->address + offset_ : 0;
}

std::shared_ptr<void> BufferSlice::retainAllocation() const
{
    return allocation_;
}

Result<BufferSlice> BufferSlice::subslice(BufferRange range) const
{
    BufferSlice next;
    const auto resolved = range.resolve(size_);
    if (!allocation_ || !resolved) {
        return makeError(Error::InvalidArgument);
    }
    next.allocation_ = allocation_;
    next.offset_ = offset_ + resolved->offset;
    next.size_ = resolved->size;
    return next;
}

Result<> BufferSlice::validate(
    const void* device,
    BufferUsageBits usage,
    uint64_t alignment,
    uint64_t minimumSize) const
{
    const auto address = deviceAddress();
    if (!allocation_ || !device || deviceIdentity() != device || size_ == 0 || size_ < minimumSize ||
        alignment == 0 || (alignment & (alignment - 1)) || !address || (address & (alignment - 1)) ||
        size_ - 1 > UINT64_MAX - address ||
        (uint32_t(allocationDesc().usage) & uint32_t(usage)) != uint32_t(usage)) {
        return makeError(Error::InvalidArgument);
    }
    return {};
}


void* Buffer::map()
{
    if (impl_ == nullptr || impl_->allocation == VK_NULL_HANDLE) {
        return nullptr;
    }

    if (impl_->mapped != nullptr) {
        return impl_->mapped;
    }

    if (vmaMapMemory(impl_->device->allocator, impl_->allocation, &impl_->mapped) != VK_SUCCESS) {
        impl_->mapped = nullptr;
    }
    return impl_->mapped;
}

void Buffer::unmap()
{
    if (impl_ != nullptr && impl_->mapped != nullptr) {
        vmaUnmapMemory(impl_->device->allocator, impl_->allocation);
        impl_->mapped = nullptr;
    }
}

uint64_t Buffer::hostWriteAlignment() const
{
    if (!impl_ || !impl_->allocation) { return 1; }
    VkMemoryPropertyFlags flags = 0;
    vmaGetAllocationMemoryProperties(impl_->device->allocator, impl_->allocation, &flags);
    if (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) { return 1; }
    const VkPhysicalDeviceProperties* properties = nullptr;
    vmaGetPhysicalDeviceProperties(impl_->device->allocator, &properties);
    return properties->limits.nonCoherentAtomSize;
}

void Buffer::flush(BufferRange range)
{
    if (impl_ == nullptr || impl_->allocation == VK_NULL_HANDLE) {
        return;
    }

    const VkDeviceSize vkSize = range.size == UINT64_MAX ? VK_WHOLE_SIZE : range.size;
    vmaFlushAllocation(impl_->device->allocator, impl_->allocation, range.offset, vkSize);
}

void Buffer::invalidate(BufferRange range)
{
    if (impl_ == nullptr || impl_->allocation == VK_NULL_HANDLE) {
        return;
    }

    const VkDeviceSize vkSize = range.size == UINT64_MAX ? VK_WHOLE_SIZE : range.size;
    vmaInvalidateAllocation(impl_->device->allocator, impl_->allocation, range.offset, vkSize);
}

METALLIC_RHI_HANDLE_DEFINITIONS(BufferView)

const BufferViewDesc& BufferView::desc() const
{
    static const BufferViewDesc emptyDesc;
    return impl_ != nullptr ? impl_->desc : emptyDesc;
}

BufferSlice BufferView::slice() const
{
    BufferSlice slice;
    if (impl_) {
        slice.allocation_ = impl_->buffer;
        slice.offset_ = impl_->desc.range.offset;
        slice.size_ = impl_->size;
    }
    return slice;
}

METALLIC_RHI_HANDLE_DEFINITIONS(Texture)

const TextureDesc& Texture::desc() const
{
    static const TextureDesc emptyDesc;
    return impl_ != nullptr ? impl_->desc : emptyDesc;
}

uint64_t Texture::allocationSize() const
{
    return impl_ ? impl_->allocationSize : 0;
}

ResourceMemoryInfo Texture::memoryInfo() const
{
    return impl_ ? impl_->memoryInfo : ResourceMemoryInfo{};
}

std::shared_ptr<void> Texture::retainAllocation() const
{
    return impl_ && impl_->ownsImage ? impl_ : nullptr;
}

const void* Texture::deviceIdentity() const
{
    return impl_ ? impl_->device : nullptr;
}

METALLIC_RHI_HANDLE_DEFINITIONS(TextureView)

const TextureViewDesc& TextureView::desc() const
{
    static const TextureViewDesc empty;
    return impl_ ? impl_->desc : empty;
}

std::shared_ptr<void> TextureView::retainTexture() const
{
    return impl_ && impl_->texture && impl_->texture->ownsImage ? impl_->texture : nullptr;
}

const void* TextureView::deviceIdentity() const
{
    return impl_ ? impl_->device : nullptr;
}


METALLIC_RHI_HANDLE_DEFINITIONS(BindlessHeap)

const BindlessHeapDesc& BindlessHeap::desc() const
{
    static const BindlessHeapDesc emptyDesc;
    return impl_ != nullptr ? impl_->desc : emptyDesc;
}


Result<BindlessHandle> BindlessHeap::allocate(BindlessHandleKind kind)
{
    if (impl_ == nullptr || kind < BindlessHandleKind::Sampler || kind > BindlessHandleKind::AccelerationStructure) {
        return makeError(Error::InvalidArgument);
    }
    std::lock_guard lock(impl_->slotMutex(kind));
    BindlessHandle handle{};
    if (!impl_->heap.allocate(kind, handle)) { return makeError(Error::OutOfMemory); }
    return handle;
}

void BindlessHeap::release(BindlessHandle handle)
{
    if (impl_ != nullptr) {
        std::lock_guard lock(impl_->slotMutex(handle.kind));
        impl_->heap.release(handle);
    }
}

Result<> BindlessHeap::writeSampler(BindlessHandle handle, const SamplerDesc& sampler)
{
    const BindlessSamplerWrite write{
        .handle = handle,
        .sampler = sampler,
    };
    return writeSamplers({&write, 1});
}

Result<> BindlessHeap::writeSamplers(std::span<const BindlessSamplerWrite> writes)
{
    if (impl_ == nullptr ||
        impl_->samplerHeap.mapped == nullptr ||
        writes.size() > UINT32_MAX ||
        writes.size() == 0) {
        return makeError(Error::InvalidArgument);
    }

    BindlessHandle singleHandle;
    VkSamplerCreateInfo singleInfo{};
    std::vector<BindlessHandle> handleStorage;
    std::vector<VkSamplerCreateInfo> infoStorage;
    if (writes.size() > 1) {
        handleStorage.resize(writes.size());
        infoStorage.resize(writes.size());
    }
    std::span<BindlessHandle> handles = writes.size() == 1
        ? std::span<BindlessHandle>(&singleHandle, 1) : std::span<BindlessHandle>(handleStorage);
    std::span<VkSamplerCreateInfo> samplerInfos = writes.size() == 1
        ? std::span<VkSamplerCreateInfo>(&singleInfo, 1) : std::span<VkSamplerCreateInfo>(infoStorage);
    for (uint32_t index = 0; index < writes.size(); ++index) {
        const BindlessSamplerWrite& write = writes[index];
        if (write.handle.kind != BindlessHandleKind::Sampler ||
            !std::isfinite(write.sampler.minLod) ||
            !std::isfinite(write.sampler.maxLod) ||
            write.sampler.maxLod < write.sampler.minLod) {
            return makeError(Error::InvalidArgument);
        }
        handles[index] = write.handle;
        samplerInfos[index] = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = toVkSamplerFilter(write.sampler.magFilter),
            .minFilter = toVkSamplerFilter(write.sampler.minFilter),
            .mipmapMode = toVkSamplerMipmapMode(write.sampler.mipFilter),
            .addressModeU = toVkSamplerAddressMode(write.sampler.addressU),
            .addressModeV = toVkSamplerAddressMode(write.sampler.addressV),
            .addressModeW = toVkSamplerAddressMode(write.sampler.addressW),
            .minLod = write.sampler.minLod,
            .maxLod = write.sampler.maxLod,
        };
    }

    std::lock_guard lock(impl_->samplerMutex);
    const VkResult result = impl_->heap.writeSamplerDescriptors(
        handles.data(),
        samplerInfos.data(),
        writes.size(),
        impl_->samplerHeap.mapped);
    if (result != VK_SUCCESS) {
        return resultFromVk(result);
    }
    impl_->flushSamplerDirty();
    return {};
}

Result<> BindlessHeap::writeSampledImage(BindlessHandle handle, TextureView& view, TextureLayout layout)
{
    const BindlessImageWrite write{
        .handle = handle,
        .view = &view,
        .layout = layout,
    };
    return writeImages({&write, 1});
}

Result<> BindlessHeap::writeStorageImage(BindlessHandle handle, TextureView& view)
{
    const BindlessImageWrite write{
        .handle = handle,
        .view = &view,
        .layout = TextureLayout::General,
    };
    return writeImages({&write, 1});
}

Result<> BindlessHeap::writeImages(std::span<const BindlessImageWrite> writes)
{
    if (impl_ == nullptr ||
        impl_->resourceHeap.mapped == nullptr ||
        writes.size() > UINT32_MAX ||
        writes.size() == 0) {
        return makeError(Error::InvalidArgument);
    }

    std::vector<BindlessHandle> handles(writes.size());
    std::vector<VkImageViewCreateInfo> viewInfos(writes.size());
    std::vector<VkImageDescriptorInfoEXT> imageInfos(writes.size());
    std::vector<VkResourceDescriptorInfoEXT> resourceInfos(writes.size());
    for (uint32_t index = 0; index < writes.size(); ++index) {
        const BindlessImageWrite& write = writes[index];
        TextureView* view = write.view;
        const bool sampled = write.handle.kind == BindlessHandleKind::SampledImage;
        const bool storage = write.handle.kind == BindlessHandleKind::StorageImage;
        if ((!sampled && !storage) ||
            view == nullptr ||
            view->impl_ == nullptr ||
            view->impl_->texture == nullptr || view->impl_->device != impl_->device) {
            return makeError(Error::InvalidArgument);
        }

        const TextureDesc& textureDesc = view->impl_->texture->desc;
        if ((sampled && !hasFlag(textureDesc.usage, TextureUsageBits::Sampled)) ||
            (storage && !hasFlag(textureDesc.usage, TextureUsageBits::Storage))) {
            return makeError(Error::InvalidArgument);
        }
        handles[index] = write.handle;
        viewInfos[index] = view->impl_->createInfo();
        imageInfos[index] = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT,
            .pView = &viewInfos[index],
            .layout = imageLayout(write.layout, impl_->device->vulkanCapabilities.unifiedImageLayouts),
        };
        resourceInfos[index] = {
            .sType = VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT,
            .type = sampled ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .data = {.pImage = &imageInfos[index]},
        };
    }

    std::lock_guard lock(impl_->resourceMutex);
    const VkResult result = impl_->heap.writeImageDescriptors(
        handles.data(),
        resourceInfos.data(),
        writes.size(),
        impl_->resourceHeap.mapped);
    if (result != VK_SUCCESS) {
        return resultFromVk(result);
    }
    impl_->flushResourceDirty();
    return {};
}

Result<> BindlessHeap::writeBufferView(BindlessHandle handle, BufferView& view)
{
    if (impl_ == nullptr || impl_->resourceHeap.mapped == nullptr || view.impl_ == nullptr ||
        view.impl_->device != impl_->device || !view.impl_->buffer ||
        view.impl_->buffer->device != impl_->device ||
        !hasFlag(view.impl_->buffer->desc.usage, view.impl_->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
            ? BufferUsageBits::Constant : BufferUsageBits::Storage)) {
        return makeError(Error::InvalidArgument);
    }

    std::lock_guard lock(impl_->resourceMutex);
    const VkResult result = impl_->heap.writeBufferDescriptor(
        handle,
        view.impl_->address,
        view.impl_->size,
        view.impl_->descriptorType,
        impl_->resourceHeap.mapped);
    if (result != VK_SUCCESS) {
        return resultFromVk(result);
    }
    impl_->flushResourceDirty();
    return {};
}

Result<> BindlessHeap::writeConstantBuffer(BindlessHandle handle, Buffer& buffer)
{
    if (impl_ == nullptr || impl_->resourceHeap.mapped == nullptr || buffer.impl_ == nullptr ||
        buffer.impl_->device != impl_->device || !hasFlag(buffer.impl_->desc.usage, BufferUsageBits::Constant)) {
        return makeError(Error::InvalidArgument);
    }

    std::lock_guard lock(impl_->resourceMutex);
    const VkDeviceAddress address = buffer.impl_->address;
    const VkResult result = impl_->heap.writeBufferDescriptor(
        handle,
        address,
        buffer.impl_->desc.size,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        impl_->resourceHeap.mapped);
    if (result != VK_SUCCESS) {
        return resultFromVk(result);
    }
    impl_->flushResourceDirty();
    return {};
}

Result<> BindlessHeap::writeStorageBuffer(BindlessHandle handle, const BufferSlice& buffer)
{
    if (impl_ == nullptr || impl_->resourceHeap.mapped == nullptr || !buffer.allocation_ ||
        buffer.allocation_->device != impl_->device ||
        (uint32_t(buffer.allocationDesc().usage) & uint32_t(BufferUsageBits::Storage)) == 0) {
        return makeError(Error::InvalidArgument);
    }

    std::lock_guard lock(impl_->resourceMutex);
    const VkDeviceAddress address = buffer.allocation_->address;
    const VkResult result = impl_->heap.writeBufferDescriptor(
        handle,
        address,
        buffer.allocationDesc().size,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        impl_->resourceHeap.mapped);
    if (result != VK_SUCCESS) {
        return resultFromVk(result);
    }
    impl_->flushResourceDirty();
    return {};
}

Result<> BindlessHeap::writeAccelerationStructure(
    BindlessHandle handle,
    RayTracingAccelerationStructure& accelerationStructure)
{
    if (impl_ == nullptr || impl_->resourceHeap.mapped == nullptr ||
        accelerationStructure.impl_ == nullptr || !accelerationStructure.valid() ||
        accelerationStructure.impl_->device != impl_->device ||
        accelerationStructure.desc().type != RayTracingAccelerationStructureType::TopLevel) {
        return makeError(Error::InvalidArgument);
    }

    std::lock_guard lock(impl_->resourceMutex);
    const VkDeviceAddress address = accelerationStructure.deviceAddress();
    const VkResult result = accelerationStructure.desc().topLevelBackend == RayTracingTopLevelBackend::Partitioned
        ? impl_->heap.writePartitionedAccelerationStructureDescriptor(handle, address, 0, impl_->resourceHeap.mapped)
        : impl_->heap.writeAccelerationStructureDescriptor(handle, address, 0, impl_->resourceHeap.mapped);
    if (result != VK_SUCCESS) {
        return resultFromVk(result);
    }
    impl_->flushResourceDirty();
    return {};
}


namespace {

BufferDesc effectiveBufferDesc(const BufferDesc& requestedDesc)
{
    auto desc = requestedDesc;
    // Diagnostic snapshots copy the bound storage allocations in both paths.
    const char* replay = std::getenv("METALLIC_WORK_CONTROL_REPLAY");
    if (replay && std::strcmp(replay, "1") == 0 && hasFlag(desc.usage, BufferUsageBits::Storage)) {
        desc.usage = desc.usage | BufferUsageBits::TransferSource;
    }
    return desc;
}

Result<VkBufferUsageFlags2> nativeBufferUsage(const detail::DeviceImpl& device, BufferUsageBits bufferUsage)
{
    const bool usesAccelerationStructure =
        hasFlag(bufferUsage, BufferUsageBits::AccelerationStructureBuildInput) ||
        hasFlag(bufferUsage, BufferUsageBits::AccelerationStructureStorage);
    if (usesAccelerationStructure && !device.capabilities.rayTracingAccelerationStructure) {
        return makeError(Error::Unsupported);
    }
    const bool requestsDeviceAddress = hasFlag(bufferUsage, BufferUsageBits::ShaderDeviceAddress) ||
        usesAccelerationStructure;
    if (requestsDeviceAddress && !device.bufferDeviceAddressEnabled) {
        return makeError(Error::Unsupported);
    }
    if (hasFlag(bufferUsage, BufferUsageBits::MemoryDecompression) && !device.capabilities.memoryDecompression) {
        return makeError(Error::Unsupported);
    }
    if (hasFlag(bufferUsage, BufferUsageBits::ShaderBindingTable) && !device.capabilities.rayTracingPipeline) {
        return makeError(Error::Unsupported);
    }
    VkBufferUsageFlags2 usage = toVkBufferUsage(bufferUsage);
    if (device.bufferDeviceAddressEnabled &&
        (usage & (VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT)) != 0) {
        usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    return usage;
}

VkBufferCreateInfo nativeBufferInfo(const BufferDesc& desc,
    const VkBufferUsageFlags2CreateInfo& usage, const std::vector<uint32_t>& queueFamilies)
{
    return {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &usage,
        .size = desc.size,
        .sharingMode = queueFamilies.size() > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = queueFamilies.size() > 1 ? uint32_t(queueFamilies.size()) : 0,
        .pQueueFamilyIndices = queueFamilies.size() > 1 ? queueFamilies.data() : nullptr,
    };
}

Result<> validateAliasBufferDesc(const detail::DeviceImpl& device, const BufferDesc& desc)
{
    constexpr auto allowedUsage = BufferUsageBits::Vertex | BufferUsageBits::Index | BufferUsageBits::Constant |
        BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination |
        BufferUsageBits::ShaderDeviceAddress | BufferUsageBits::Indirect;
    constexpr auto allowedQueues = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy;
    if (!desc.size || desc.usage == BufferUsageBits::None || size_t(desc.memoryDomain) >= size_t(MemoryBudgetDomain::Count) ||
        (uint32_t(desc.queueAccess) & ~uint32_t(allowedQueues)) != 0) {
        return makeError(Error::InvalidArgument);
    }
    constexpr auto allUsage = allowedUsage | BufferUsageBits::AccelerationStructureBuildInput |
        BufferUsageBits::AccelerationStructureStorage | BufferUsageBits::MemoryDecompression | BufferUsageBits::ShaderBindingTable;
    if ((uint32_t(desc.usage) & ~uint32_t(allUsage)) != 0) { return makeError(Error::InvalidArgument); }
    // Acceleration-structure address graphs and decompression have additional
    // retention contracts. Scratch domains are excluded even for Storage usage.
    if (desc.memoryLocation != MemoryLocation::Device || (uint32_t(desc.usage) & ~uint32_t(allowedUsage)) != 0 ||
        (desc.memoryDomain != MemoryBudgetDomain::Other && desc.memoryDomain != MemoryBudgetDomain::FrameResources)) {
        return makeError(Error::Unsupported);
    }
    const auto& maintenance = device.physicalProperties.maintenance4;
    if (desc.size > maintenance.maxBufferSize) { return makeError(Error::InvalidArgument); }
    return {};
}

BufferAllocationRequirements aliasBufferRequirements(const VkMemoryRequirements& memory,
    const VkMemoryDedicatedRequirements& dedicated)
{
    return {.sizeBytes = memory.size, .alignmentBytes = memory.alignment, .memoryTypeBits = memory.memoryTypeBits,
        .requiresDedicatedAllocation = dedicated.requiresDedicatedAllocation != VK_FALSE};
}

} // namespace

Result<std::unique_ptr<Buffer>> Device::createBuffer(const BufferDesc& requestedDesc)
{
    return createBuffer(impl_.get(), requestedDesc);
}

Result<std::unique_ptr<Buffer>> Device::createSparseBuffer(const BufferDesc& requestedDesc)
{
    auto desc = effectiveBufferDesc(requestedDesc);
    if (!impl_ || !desc.size || desc.memoryLocation != MemoryLocation::Device ||
        size_t(desc.memoryDomain) >= size_t(MemoryBudgetDomain::Count)) { return makeError(Error::InvalidArgument); }
    if (!impl_->capabilities.sparseBuffers) { return makeError(Error::Unsupported); }
    if (desc.size > impl_->physicalProperties.core.limits.sparseAddressSpaceSize ||
        desc.size > impl_->physicalProperties.maintenance4.maxBufferSize) { return makeError(Error::InvalidArgument); }
    const auto usage = nativeBufferUsage(*impl_, desc.usage);
    if (!usage) { return makeError(usage.error()); }
    if (desc.memoryDomain == MemoryBudgetDomain::Other && hasFlag(desc.usage, BufferUsageBits::AccelerationStructureStorage)) {
        desc.memoryDomain = MemoryBudgetDomain::RayTracing;
    }
    const auto families = detail::queueFamiliesForAccess(*impl_, desc.queueAccess);
    const VkBufferUsageFlags2CreateInfo usage2{.sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO, .usage = *usage};
    auto info = nativeBufferInfo(desc, usage2, families);
    info.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
    auto buffer = std::make_unique<detail::BufferImpl>();
    buffer->device = impl_.get();
    buffer->desc = desc;
    Result<> result;
    {
        std::lock_guard lock(impl_->memoryBudgetState->mutex);
        if (desc.size > impl_->physicalProperties.core.limits.sparseAddressSpaceSize - impl_->sparseVirtualBytes) {
            return makeError(Error::OutOfMemory);
        }
        result = resultFromVk(impl_->functions.vkCreateBuffer(impl_->device, &info, nullptr, &buffer->buffer));
        if (result) {
            impl_->sparseVirtualBytes += desc.size;
            buffer->sparseVirtualReservation = true;
        }
    }
    if (!result) { return makeError(result.error()); }
    impl_->functions.vkGetBufferMemoryRequirements(impl_->device, buffer->buffer, &buffer->sparseRequirements);
    if (desc.size % buffer->sparseRequirements.alignment) { return makeError(Error::InvalidArgument); }
    result = createSemaphore().transform([&](auto value) { buffer->sparseTimeline = std::move(value); });
    if (!result) { return makeError(result.error()); }
    if ((*usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0) {
        const VkBufferDeviceAddressInfo address{.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buffer->buffer};
        buffer->address = impl_->functions.vkGetBufferDeviceAddress(impl_->device, &address);
    }
    // Multiple physical allocations back this virtual resource; no single memoryBlockId.
    buffer->memoryInfo.backingAllocationId = buffer->memoryInfo.allocationId;
    return std::unique_ptr<Buffer>(new Buffer(std::move(buffer)));
}

Result<std::unique_ptr<Buffer>> Device::createBuffer(detail::DeviceImpl* impl_, const BufferDesc& requestedDesc)
{
    auto desc = effectiveBufferDesc(requestedDesc);
    if (impl_ == nullptr || desc.size == 0) {
        return makeError(Error::InvalidArgument);
    }


    const auto usageResult = nativeBufferUsage(*impl_, desc.usage);
    if (!usageResult) { return std::unexpected(usageResult.error()); }
    const auto usage = *usageResult;

    const std::vector<uint32_t> queueFamilies = detail::queueFamiliesForAccess(*impl_, desc.queueAccess);
    const VkBufferUsageFlags2CreateInfo usage2{
        .sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO,
        .usage = usage,
    };
    const auto bufferInfo = nativeBufferInfo(desc, usage2, queueFamilies);

    VmaAllocationCreateInfo allocationInfo = allocationInfoForMemory(desc.memoryLocation);
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    if (size_t(desc.memoryDomain) >= size_t(MemoryBudgetDomain::Count)) { return makeError(Error::InvalidArgument); }
    const auto domain = desc.memoryDomain != MemoryBudgetDomain::Other ? desc.memoryDomain :
        desc.memoryLocation != MemoryLocation::Device ? MemoryBudgetDomain::Upload :
        hasFlag(desc.usage, BufferUsageBits::AccelerationStructureStorage) ? MemoryBudgetDomain::RayTracing : MemoryBudgetDomain::Other;
    std::unique_lock budgetLock(impl_->memoryBudgetState->mutex);
    // Pure staging does not benefit from occupying the device-local heap on a
    // discrete GPU with a large host-visible BAR. Keep directly GPU-read host
    // buffers on the normal AUTO policy, and let UMA fall back to its local heap.
    if (impl_->memoryBudgetState->policy.enabled && desc.memoryLocation == MemoryLocation::HostUpload &&
            desc.usage == BufferUsageBits::TransferSource) {
        allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    }
    const Result<> admitted = impl_->prepareBufferAllocationLocked(bufferInfo, allocationInfo, domain);
    if (!admitted) { return std::unexpected(admitted.error()); }
    VmaAllocationInfo allocatedInfo{};
    const VkResult result = vmaCreateBuffer(
        impl_->allocator,
        &bufferInfo,
        &allocationInfo,
        &buffer,
        &allocation,
        &allocatedInfo);
    if (result != VK_SUCCESS) {
        spdlog::error(
            "[Vulkan] vmaCreateBuffer failed VkResult={} size={} usage=0x{:x} memoryLocation={} queueFamilyCount={}",
            static_cast<int32_t>(result),
            desc.size,
            static_cast<uint64_t>(usage),
            static_cast<uint32_t>(desc.memoryLocation),
            queueFamilies.size());
        return std::unexpected(resultFromVk(result).error());
    }

    auto bufferImpl = std::make_unique<detail::BufferImpl>();
    bufferImpl->device = impl_;
    bufferImpl->desc = desc;
    bufferImpl->desc.memoryDomain = domain;
    bufferImpl->buffer = buffer;
    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0) {
        const VkBufferDeviceAddressInfo addressInfo{.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buffer};
        bufferImpl->address = impl_->functions.vkGetBufferDeviceAddress(impl_->device, &addressInfo);
    }
    bufferImpl->allocation = allocation;
    bufferImpl->memoryInfo = allocationMemoryInfo(allocatedInfo, impl_->memoryProperties,
        bufferImpl->memoryInfo.allocationId);
    bufferImpl->allocationBytes = allocatedInfo.size;
    bufferImpl->deviceLocal = (impl_->memoryProperties.memoryHeaps[impl_->memoryProperties.memoryTypes[allocatedInfo.memoryType].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
    impl_->trackMemoryLocked(domain, allocatedInfo.size, bufferImpl->deviceLocal, true);
    return std::unique_ptr<Buffer>(new Buffer(std::move(bufferImpl)));
}

Result<uint64_t> Device::bufferAllocationSize(const BufferDesc& requestedDesc)
{
    const auto desc = effectiveBufferDesc(requestedDesc);
    constexpr auto allowedUsage = BufferUsageBits::Vertex | BufferUsageBits::Index | BufferUsageBits::Constant |
        BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination |
        BufferUsageBits::ShaderDeviceAddress | BufferUsageBits::Indirect | BufferUsageBits::AccelerationStructureBuildInput |
        BufferUsageBits::AccelerationStructureStorage | BufferUsageBits::MemoryDecompression | BufferUsageBits::ShaderBindingTable;
    constexpr auto allowedQueues = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy;
    if (!impl_ || !desc.size || desc.usage == BufferUsageBits::None ||
        (uint32_t(desc.usage) & ~uint32_t(allowedUsage)) != 0 ||
        (uint32_t(desc.queueAccess) & ~uint32_t(allowedQueues)) != 0 ||
        size_t(desc.memoryDomain) >= size_t(MemoryBudgetDomain::Count)) {
        return makeError(Error::InvalidArgument);
    }

    const auto& maintenance = impl_->physicalProperties.maintenance4;
    if (desc.size > maintenance.maxBufferSize) { return makeError(Error::InvalidArgument); }
    const auto usage = nativeBufferUsage(*impl_, desc.usage);
    if (!usage) { return std::unexpected(usage.error()); }
    const auto families = detail::queueFamiliesForAccess(*impl_, desc.queueAccess);
    const VkBufferUsageFlags2CreateInfo usage2{
        .sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO, .usage = *usage};
    const auto info = nativeBufferInfo(desc, usage2, families);
    VkMemoryRequirements2 requirements{.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    const VkDeviceBufferMemoryRequirements request{
        .sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS, .pCreateInfo = &info};
    impl_->functions.vkGetDeviceBufferMemoryRequirements(impl_->device, &request, &requirements);
    if (!requirements.memoryRequirements.size) { return makeError(Error::Unsupported); }
    return requirements.memoryRequirements.size;
}

Result<BufferAllocationRequirements> Device::bufferAliasAllocationRequirements(const BufferDesc& requestedDesc)
{
    if (!impl_) { return makeError(Error::InvalidArgument); }
    const auto desc = effectiveBufferDesc(requestedDesc);
    const auto valid = validateAliasBufferDesc(*impl_, desc);
    if (!valid) { return std::unexpected(valid.error()); }

    const auto usage = nativeBufferUsage(*impl_, desc.usage);
    if (!usage) { return std::unexpected(usage.error()); }
    const auto families = detail::queueFamiliesForAccess(*impl_, desc.queueAccess);
    const VkBufferUsageFlags2CreateInfo usage2{
        .sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO, .usage = *usage};
    const auto info = nativeBufferInfo(desc, usage2, families);
    VkMemoryDedicatedRequirements dedicated{.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
    VkMemoryRequirements2 requirements{.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &dedicated};
    const VkDeviceBufferMemoryRequirements request{
        .sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS, .pCreateInfo = &info};
    impl_->functions.vkGetDeviceBufferMemoryRequirements(impl_->device, &request, &requirements);
    if (!requirements.memoryRequirements.size || !requirements.memoryRequirements.alignment ||
        !requirements.memoryRequirements.memoryTypeBits) { return makeError(Error::Unsupported); }
    return aliasBufferRequirements(requirements.memoryRequirements, dedicated);
}

Result<std::vector<std::unique_ptr<Buffer>>> Device::createAliasedBuffers(std::span<const BufferDesc> descriptions)
{
    if (!impl_ || descriptions.empty()) { return makeError(Error::InvalidArgument); }

    const auto domain = descriptions.front().memoryDomain;
    std::vector<std::unique_ptr<detail::BufferImpl>> buffers;
    std::vector<BufferAllocationRequirements> bufferRequirements;
    buffers.reserve(descriptions.size());
    bufferRequirements.reserve(descriptions.size());
    VkMemoryRequirements combined{.size = 0, .alignment = 1, .memoryTypeBits = UINT32_MAX};
    std::vector<VkBufferUsageFlags2> bufferUsages;
    bufferUsages.reserve(descriptions.size());
    for (const auto& requestedDesc : descriptions) {
        const auto desc = effectiveBufferDesc(requestedDesc);
        const auto valid = validateAliasBufferDesc(*impl_, desc);
        if (!valid) { return std::unexpected(valid.error()); }
        if (desc.memoryDomain != domain) { return makeError(Error::InvalidArgument); }
        const auto usage = nativeBufferUsage(*impl_, desc.usage);
        if (!usage) { return std::unexpected(usage.error()); }
        const auto families = detail::queueFamiliesForAccess(*impl_, desc.queueAccess);
        const VkBufferUsageFlags2CreateInfo usage2{
            .sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO, .usage = *usage};
        const auto info = nativeBufferInfo(desc, usage2, families);
        auto buffer = std::make_unique<detail::BufferImpl>();
        buffer->device = impl_.get();
        buffer->desc = desc;
        const VkResult created = impl_->functions.vkCreateBuffer(impl_->device, &info, nullptr, &buffer->buffer);
        if (created != VK_SUCCESS) { return std::unexpected(resultFromVk(created).error()); }
        VkMemoryDedicatedRequirements dedicated{.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
        VkMemoryRequirements2 requirements{.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &dedicated};
        const VkBufferMemoryRequirementsInfo2 request{
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2, .buffer = buffer->buffer};
        impl_->functions.vkGetBufferMemoryRequirements2(impl_->device, &request, &requirements);
        const auto& memory = requirements.memoryRequirements;
        if (dedicated.requiresDedicatedAllocation || !memory.size || !memory.alignment || !memory.memoryTypeBits) {
            return makeError(Error::Unsupported);
        }
        combined.size = std::max(combined.size, memory.size);
        combined.alignment = std::max(combined.alignment, memory.alignment);
        combined.memoryTypeBits &= memory.memoryTypeBits;
        bufferRequirements.push_back(aliasBufferRequirements(memory, dedicated));
        bufferUsages.push_back(*usage);
        buffers.push_back(std::move(buffer));
    }
    if (!combined.memoryTypeBits) { return makeError(Error::Unsupported); }
    auto backing = std::make_shared<detail::AliasBufferAllocation>();
    backing->device = impl_.get();
    backing->memoryDomain = domain;
    VmaAllocationInfo allocated{};
    {
        std::unique_lock budgetLock(impl_->memoryBudgetState->mutex);
        VmaAllocationCreateInfo allocationInfo{
            .flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT | VMA_ALLOCATION_CREATE_CAN_ALIAS_BIT,
            .usage = VMA_MEMORY_USAGE_UNKNOWN,
            .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            .preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            .memoryTypeBits = combined.memoryTypeBits,
        };
        uint32_t memoryType = 0;
        VkResult result = vmaFindMemoryTypeIndex(impl_->allocator, combined.memoryTypeBits, &allocationInfo, &memoryType);
        if (result != VK_SUCCESS) { return std::unexpected(resultFromVk(result).error()); }
        if (!impl_->admitMemoryLocked(memoryType, combined.size, domain)) { return makeError(Error::OutOfMemory); }
        allocationInfo.memoryTypeBits = 1u << memoryType;
        if (impl_->memoryBudgetState->policy.enabled) { allocationInfo.flags |= VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT; }
        VmaAllocation allocation = VK_NULL_HANDLE;
        // The allocator's BUFFER_DEVICE_ADDRESS flag also applies to raw memory
        // allocations. CAN_ALIAS avoids dedicating the backing to one VkBuffer.
        result = vmaAllocateMemory(impl_->allocator, &combined, &allocationInfo, &allocation, &allocated);
        if (result != VK_SUCCESS) { return std::unexpected(resultFromVk(result).error()); }
        backing->allocation = allocation;
        backing->sizeBytes = allocated.size;
        backing->deviceLocal = (impl_->memoryProperties.memoryHeaps[
            impl_->memoryProperties.memoryTypes[allocated.memoryType].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
        impl_->trackMemoryLocked(domain, backing->sizeBytes, backing->deviceLocal, true);
    }
    // Retain on every member before binding so rollback destroys all VkBuffers
    // before the final owner frees the shared VkDeviceMemory.
    for (auto& buffer : buffers) { buffer->aliasAllocation = backing; }
    for (size_t index = 0; index < buffers.size(); ++index) {
        auto& buffer = *buffers[index];
        const auto& requirements = bufferRequirements[index];
        if (allocated.size < requirements.sizeBytes || allocated.offset % requirements.alignmentBytes ||
            !(requirements.memoryTypeBits & (1u << allocated.memoryType))) { return makeError(Error::Unsupported); }
        const VkResult bound = vmaBindBufferMemory(impl_->allocator, backing->allocation, buffer.buffer);
        if (bound != VK_SUCCESS) { return std::unexpected(resultFromVk(bound).error()); }
        if ((bufferUsages[index] & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0) {
            const VkBufferDeviceAddressInfo addressInfo{
                .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buffer.buffer};
            buffer.address = impl_->functions.vkGetBufferDeviceAddress(impl_->device, &addressInfo);
            if (!buffer.address) { return makeError(Error::Failure); }
        }
        buffer.memoryInfo = allocationMemoryInfo(allocated, impl_->memoryProperties, buffer.memoryInfo.allocationId);
        buffer.memoryInfo.backingAllocationId = backing->allocationId;
        buffer.memoryInfo.sizeBytes = requirements.sizeBytes;
        buffer.allocationBytes = requirements.sizeBytes;
        buffer.deviceLocal = backing->deviceLocal;
    }
    std::vector<std::unique_ptr<Buffer>> result;
    result.reserve(buffers.size());
    for (auto& buffer : buffers) { result.push_back(std::unique_ptr<Buffer>(new Buffer(std::move(buffer)))); }
    return result;
}

Result<std::unique_ptr<BufferView>> Device::createBufferView(Buffer& buffer,
    const BufferViewDesc& desc)
{
    if (impl_ == nullptr || buffer.impl_ == nullptr || buffer.impl_->device != impl_.get()) {
        return makeError(Error::InvalidArgument);
    }

    if (!impl_->capabilities.bindlessDescriptorHeap) {
        return makeError(Error::Unsupported);
    }

    const auto range = desc.range.resolve(buffer.impl_->desc.size);
    if (!range || range->size == 0) {
        return makeError(Error::InvalidArgument);
    }

    const uint64_t viewSize = range->size;
    VkDescriptorType descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    switch (desc.type) {
    case BufferViewType::Constant:
        if (!hasFlag(buffer.impl_->desc.usage, BufferUsageBits::Constant)) {
            return makeError(Error::InvalidArgument);
        }
        descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        break;
    case BufferViewType::Structured:
    case BufferViewType::Raw:
    case BufferViewType::ReadWriteStructured:
    case BufferViewType::ReadWriteRaw:
        if (!hasFlag(buffer.impl_->desc.usage, BufferUsageBits::Storage)) {
            return makeError(Error::InvalidArgument);
        }
        descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        break;
    }

    const uint32_t structureStride = desc.structureStride != 0
        ? desc.structureStride
        : buffer.impl_->desc.structureStride;
    if ((desc.type == BufferViewType::Structured || desc.type == BufferViewType::ReadWriteStructured) &&
        structureStride == 0) {
        return makeError(Error::InvalidArgument);
    }

    const VkDeviceAddress bufferAddress = buffer.impl_->address;
    if (bufferAddress == 0) {
        return makeError(Error::Failure);
    }

    auto viewImpl = std::make_unique<detail::BufferViewImpl>();
    viewImpl->device = impl_.get();
    viewImpl->buffer = buffer.impl_;
    viewImpl->desc = desc;
    viewImpl->desc.range.size = viewSize;
    viewImpl->desc.structureStride = structureStride;
    viewImpl->descriptorType = descriptorType;
    viewImpl->address = bufferAddress + desc.range.offset;
    viewImpl->size = viewSize;
    return std::unique_ptr<BufferView>(new BufferView(std::move(viewImpl)));
}

namespace {
Result<VkImageCreateInfo> aliasTextureImageInfo(detail::DeviceImpl& device, const TextureDesc& desc,
    const std::vector<uint32_t>& queueFamilies)
{
    if (!desc.width || !desc.height || desc.depth != 1 || !desc.mipCount || !desc.layerCount ||
        toVkFormat(desc.format) == VK_FORMAT_UNDEFINED || size_t(desc.memoryDomain) >= size_t(MemoryBudgetDomain::Count)) {
        return makeError(Error::InvalidArgument);
    }
    constexpr auto allowedUsage = TextureUsageBits::Sampled | TextureUsageBits::Storage |
        TextureUsageBits::ColorAttachment | TextureUsageBits::TransferSource | TextureUsageBits::TransferDestination;
    constexpr auto allowedQueues = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy;
    if (desc.usage == TextureUsageBits::None || (uint32_t(desc.usage) & ~uint32_t(allowedUsage)) != 0 ||
        (uint32_t(desc.queueAccess) & ~uint32_t(allowedQueues)) != 0) {
        return makeError(Error::InvalidArgument);
    }
    if (desc.type != TextureType::Texture2D || desc.memoryLocation != MemoryLocation::Device ||
        desc.format == Format::D32Sfloat ||
        (desc.memoryDomain != MemoryBudgetDomain::Other && desc.memoryDomain != MemoryBudgetDomain::FrameResources)) {
        return makeError(Error::Unsupported);
    }
    uint32_t maxMipCount = 0;
    for (uint32_t extent = std::max(desc.width, desc.height); extent; extent >>= 1) { ++maxMipCount; }
    if (desc.mipCount > maxMipCount) { return makeError(Error::InvalidArgument); }
    VkImageCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = VK_IMAGE_CREATE_ALIAS_BIT,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = toVkFormat(desc.format),
        .extent = {desc.width, desc.height, 1},
        .mipLevels = desc.mipCount,
        .arrayLayers = desc.layerCount,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = toVkImageUsage(desc.usage),
        .sharingMode = queueFamilies.size() > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = queueFamilies.size() > 1 ? uint32_t(queueFamilies.size()) : 0,
        .pQueueFamilyIndices = queueFamilies.size() > 1 ? queueFamilies.data() : nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkImageFormatProperties properties{};
    const VkResult supported = device.instanceFunctions.vkGetPhysicalDeviceImageFormatProperties(device.physicalDevice, info.format,
        info.imageType, info.tiling, info.usage, info.flags, &properties);
    if (supported == VK_ERROR_FORMAT_NOT_SUPPORTED) { return makeError(Error::Unsupported); }
    if (supported != VK_SUCCESS) { return std::unexpected(resultFromVk(supported).error()); }
    if (desc.width > properties.maxExtent.width || desc.height > properties.maxExtent.height ||
        desc.mipCount > properties.maxMipLevels || desc.layerCount > properties.maxArrayLayers ||
        !(properties.sampleCounts & VK_SAMPLE_COUNT_1_BIT)) {
        return makeError(Error::InvalidArgument);
    }
    return info;
}

TextureAllocationRequirements aliasTextureRequirements(const VkMemoryRequirements& memory,
    const VkMemoryDedicatedRequirements& dedicated)
{
    return {.sizeBytes = memory.size, .alignmentBytes = memory.alignment,
        .memoryTypeBits = memory.memoryTypeBits,
        .requiresDedicatedAllocation = dedicated.requiresDedicatedAllocation != VK_FALSE,
        .prefersDedicatedAllocation = dedicated.prefersDedicatedAllocation != VK_FALSE};
}
} // namespace

Result<TextureAllocationRequirements> Device::textureAliasAllocationRequirements(const TextureDesc& desc)
{
    if (!impl_) { return makeError(Error::InvalidArgument); }

    const auto families = detail::queueFamiliesForAccess(*impl_, desc.queueAccess);
    const auto info = aliasTextureImageInfo(*impl_, desc, families);
    if (!info) { return std::unexpected(info.error()); }
    VkMemoryDedicatedRequirements dedicated{.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
    VkMemoryRequirements2 requirements{.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &dedicated};
    const VkDeviceImageMemoryRequirements request{
        .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS, .pCreateInfo = &*info};
    impl_->functions.vkGetDeviceImageMemoryRequirements(impl_->device, &request, &requirements);
    if (!requirements.memoryRequirements.size || !requirements.memoryRequirements.alignment ||
        !requirements.memoryRequirements.memoryTypeBits) { return makeError(Error::Unsupported); }
    return aliasTextureRequirements(requirements.memoryRequirements, dedicated);
}

Result<std::vector<std::unique_ptr<Texture>>> Device::createAliasedTextures(std::span<const TextureDesc> descriptions)
{
    if (!impl_ || descriptions.empty()) { return makeError(Error::InvalidArgument); }

    std::vector<std::unique_ptr<detail::TextureImpl>> images;
    std::vector<TextureAllocationRequirements> imageRequirements;
    images.reserve(descriptions.size());
    imageRequirements.reserve(descriptions.size());
    VkMemoryRequirements combined{.size = 0, .alignment = 1, .memoryTypeBits = UINT32_MAX};
    for (const auto& desc : descriptions) {
        const auto families = detail::queueFamiliesForAccess(*impl_, desc.queueAccess);
        const auto info = aliasTextureImageInfo(*impl_, desc, families);
        if (!info) { return std::unexpected(info.error()); }
        auto image = std::make_unique<detail::TextureImpl>();
        image->device = impl_.get();
        image->desc = desc;
        image->desc.memoryDomain = MemoryBudgetDomain::FrameResources;
        image->ownsImage = true;
        const VkResult created = impl_->functions.vkCreateImage(impl_->device, &*info, nullptr, &image->image);
        if (created != VK_SUCCESS) { return std::unexpected(resultFromVk(created).error()); }
        image->flags = info->flags;
        image->usage = info->usage;
        VkMemoryDedicatedRequirements dedicated{.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
        VkMemoryRequirements2 requirements{.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &dedicated};
        const VkImageMemoryRequirementsInfo2 request{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, .image = image->image};
        impl_->functions.vkGetImageMemoryRequirements2(impl_->device, &request, &requirements);
        const auto& memory = requirements.memoryRequirements;
        if (dedicated.requiresDedicatedAllocation || !memory.size || !memory.alignment || !memory.memoryTypeBits) {
            return makeError(Error::Unsupported);
        }
        combined.size = std::max(combined.size, memory.size);
        combined.alignment = std::max(combined.alignment, memory.alignment);
        combined.memoryTypeBits &= memory.memoryTypeBits;
        imageRequirements.push_back(aliasTextureRequirements(memory, dedicated));
        images.push_back(std::move(image));
    }
    if (!combined.memoryTypeBits) { return makeError(Error::Unsupported); }
    auto backing = std::make_shared<detail::AliasTextureAllocation>();
    backing->device = impl_.get();
    VmaAllocationInfo allocated{};
    {
        std::unique_lock budgetLock(impl_->memoryBudgetState->mutex);
        VmaAllocationCreateInfo allocationInfo{
            .flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT | VMA_ALLOCATION_CREATE_CAN_ALIAS_BIT,
            .usage = VMA_MEMORY_USAGE_UNKNOWN,
            .preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            .memoryTypeBits = combined.memoryTypeBits,
        };
        uint32_t memoryType = 0;
        VkResult result = vmaFindMemoryTypeIndex(impl_->allocator, combined.memoryTypeBits, &allocationInfo, &memoryType);
        if (result != VK_SUCCESS) { return std::unexpected(resultFromVk(result).error()); }
        if (!impl_->admitMemoryLocked(memoryType, combined.size, MemoryBudgetDomain::FrameResources)) {
            return makeError(Error::OutOfMemory);
        }
        allocationInfo.memoryTypeBits = 1u << memoryType;
        if (impl_->memoryBudgetState->policy.enabled) { allocationInfo.flags |= VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT; }
        VmaAllocation allocation = VK_NULL_HANDLE;
        result = vmaAllocateMemory(impl_->allocator, &combined, &allocationInfo, &allocation, &allocated);
        if (result != VK_SUCCESS) { return std::unexpected(resultFromVk(result).error()); }
        backing->allocation = allocation;
        backing->sizeBytes = allocated.size;
        backing->deviceLocal = (impl_->memoryProperties.memoryHeaps[
            impl_->memoryProperties.memoryTypes[allocated.memoryType].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
        impl_->trackMemoryLocked(MemoryBudgetDomain::FrameResources, backing->sizeBytes, backing->deviceLocal, true);
    }
    // Retain the backing even for unbound members so rollback destroys every
    // native image before releasing the shared allocation.
    for (auto& image : images) { image->aliasAllocation = backing; }
    for (size_t index = 0; index < images.size(); ++index) {
        auto& image = *images[index];
        const auto& requirements = imageRequirements[index];
        if (allocated.size < requirements.sizeBytes || allocated.offset % requirements.alignmentBytes ||
            !(requirements.memoryTypeBits & (1u << allocated.memoryType))) { return makeError(Error::Unsupported); }
        const VkResult bound = vmaBindImageMemory(impl_->allocator, backing->allocation, image.image);
        if (bound != VK_SUCCESS) { return std::unexpected(resultFromVk(bound).error()); }
        image.memory = allocated.deviceMemory;
        image.memoryInfo = allocationMemoryInfo(allocated, impl_->memoryProperties, image.memoryInfo.allocationId);
        image.memoryInfo.backingAllocationId = backing->allocationId;
        image.memoryInfo.sizeBytes = requirements.sizeBytes;
        image.allocationSize = requirements.sizeBytes;
        image.deviceLocal = backing->deviceLocal;
    }
    std::vector<std::unique_ptr<Texture>> textures;
    textures.reserve(images.size());
    for (auto& image : images) { textures.push_back(std::unique_ptr<Texture>(new Texture(std::move(image)))); }
    return textures;
}

Result<uint64_t> Device::textureAllocationSize(const TextureDesc& desc)
{
    uint64_t allocationSize{};
    if (!impl_ || desc.format == Format::Unknown || !desc.width || !desc.height || !desc.mipCount) {
        return makeError(Error::InvalidArgument);
    }

    const auto families = detail::queueFamiliesForAccess(*impl_, desc.queueAccess);
    const VkImageCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = toVkImageType(desc.type), .format = toVkFormat(desc.format),
        .extent = {desc.width, desc.height, desc.depth}, .mipLevels = desc.mipCount,
        .arrayLayers = desc.layerCount, .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = toVkImageUsage(desc.usage),
        .sharingMode = families.size() > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = families.size() > 1 ? uint32_t(families.size()) : 0,
        .pQueueFamilyIndices = families.size() > 1 ? families.data() : nullptr,
    };
    VkImage image = VK_NULL_HANDLE;
    const auto result = impl_->functions.vkCreateImage(impl_->device, &info, nullptr, &image);
    if (result != VK_SUCCESS) { return std::unexpected(resultFromVk(result).error()); }
    VkMemoryRequirements requirements{};
    impl_->functions.vkGetImageMemoryRequirements(impl_->device, image, &requirements);
    impl_->functions.vkDestroyImage(impl_->device, image, nullptr);
    allocationSize = requirements.size;
    return allocationSize;
}

Result<std::unique_ptr<Texture>> Device::createTexture(const TextureDesc& desc)
{
    if (impl_ == nullptr || desc.format == Format::Unknown) {
        return makeError(Error::InvalidArgument);
    }


    const std::vector<uint32_t> queueFamilies = detail::queueFamiliesForAccess(*impl_, desc.queueAccess);
    VkImageCreateInfo imageInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = toVkImageType(desc.type),
        .format = toVkFormat(desc.format),
        .extent = {desc.width, desc.height, desc.depth},
        .mipLevels = desc.mipCount,
        .arrayLayers = desc.layerCount,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = toVkImageUsage(desc.usage),
        .sharingMode = queueFamilies.size() > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = queueFamilies.size() > 1
            ? static_cast<uint32_t>(queueFamilies.size())
            : 0,
        .pQueueFamilyIndices = queueFamilies.size() > 1 ? queueFamilies.data() : nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };

    VmaAllocationCreateInfo allocationInfo = allocationInfoForMemory(desc.memoryLocation);
    VmaAllocationInfo allocatedInfo{};
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    if (size_t(desc.memoryDomain) >= size_t(MemoryBudgetDomain::Count)) { return makeError(Error::InvalidArgument); }
    const auto domain = desc.memoryDomain != MemoryBudgetDomain::Other ? desc.memoryDomain :
        MemoryBudgetDomain::FrameResources;
    std::unique_lock budgetLock(impl_->memoryBudgetState->mutex);
    uint32_t memoryType = 0;
    VkResult typeResult = vmaFindMemoryTypeIndexForImageInfo(impl_->allocator, &imageInfo, &allocationInfo, &memoryType);
    if (typeResult != VK_SUCCESS) { return std::unexpected(resultFromVk(typeResult).error()); }
    VkMemoryDedicatedRequirements dedicated{.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
    VkMemoryRequirements2 requirements{.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &dedicated};
    const VkDeviceImageMemoryRequirements request{.sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS, .pCreateInfo = &imageInfo};
    impl_->functions.vkGetDeviceImageMemoryRequirements(impl_->device, &request, &requirements);
    uint64_t heapGrowth = requirements.memoryRequirements.size;
    constexpr uint64_t kMaterialBlockBytes = 16ull * 1024 * 1024;
    if (domain == MemoryBudgetDomain::MaterialTextures && desc.memoryLocation == MemoryLocation::Device &&
            !dedicated.requiresDedicatedAllocation && heapGrowth <= kMaterialBlockBytes) {
        auto& pool = impl_->materialImagePools[memoryType];
        if (!pool) {
            const VmaPoolCreateInfo poolInfo{.memoryTypeIndex = memoryType, .blockSize = kMaterialBlockBytes};
            const VkResult created = vmaCreatePool(impl_->allocator, &poolInfo, &pool);
            if (created != VK_SUCCESS) { return std::unexpected(resultFromVk(created).error()); }
        }
        VmaDetailedStatistics stats{};
        vmaCalculatePoolStatistics(impl_->allocator, pool, &stats);
        // Existing free ranges already contribute to heapUsage. Otherwise admit
        // an entire new block, not just the small image's memory requirement.
        heapGrowth = stats.unusedRangeSizeMax >= requirements.memoryRequirements.size + requirements.memoryRequirements.alignment
            ? 0 : kMaterialBlockBytes;
        allocationInfo.pool = pool;
        allocationInfo.flags &= ~VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    }
    if (!impl_->admitMemoryLocked(memoryType, heapGrowth, domain)) { return makeError(Error::OutOfMemory); }
    allocationInfo.memoryTypeBits = 1u << memoryType;
    if (impl_->memoryBudgetState->policy.enabled) { allocationInfo.flags |= VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT; }
    const VkResult result = vmaCreateImage(
        impl_->allocator,
        &imageInfo,
        &allocationInfo,
        &image,
        &allocation,
        &allocatedInfo);
    if (result != VK_SUCCESS) {
        return std::unexpected(resultFromVk(result).error());
    }

    auto textureImpl = std::make_unique<detail::TextureImpl>();
    textureImpl->device = impl_.get();
    textureImpl->desc = desc;
    textureImpl->desc.memoryDomain = domain;
    textureImpl->image = image;
    textureImpl->memory = allocatedInfo.deviceMemory;
    textureImpl->allocation = allocation;
    textureImpl->memoryInfo = allocationMemoryInfo(allocatedInfo, impl_->memoryProperties,
        textureImpl->memoryInfo.allocationId);
    textureImpl->flags = imageInfo.flags;
    textureImpl->usage = imageInfo.usage;
    textureImpl->ownsImage = true;
    textureImpl->allocationSize = allocatedInfo.size;
    textureImpl->deviceLocal = (impl_->memoryProperties.memoryHeaps[impl_->memoryProperties.memoryTypes[allocatedInfo.memoryType].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
    impl_->trackMemoryLocked(domain, allocatedInfo.size, textureImpl->deviceLocal, true);
    return std::unique_ptr<Texture>(new Texture(std::move(textureImpl)));
}

Result<std::unique_ptr<TextureView>> Device::createTextureView(Texture& texture,
    const TextureViewDesc& desc)
{
    if (impl_ == nullptr || texture.impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    if (texture.impl_->device != impl_.get()) { return makeError(Error::InvalidArgument); }
    const TextureDesc& textureDesc = texture.impl_->desc;
    const Format format = desc.format != Format::Unknown ? desc.format : textureDesc.format;
    // Images currently have no mutable-format flag. Validate semantic views now,
    // even if a native object is never needed.
    if (format != textureDesc.format || !desc.range.valid(textureDesc.mipCount, textureDesc.layerCount) ||
        (textureDesc.type == TextureType::Texture3D && (desc.range.baseLayer != 0 || desc.range.layerCount != 1 || desc.forceArray))) {
        return makeError(Error::InvalidArgument);
    }
    for (auto component : desc.swizzle) {
        if (component > TextureViewDesc::Component::A) { return makeError(Error::InvalidArgument); }
    }

    auto viewImpl = std::make_unique<detail::TextureViewImpl>();
    viewImpl->device = impl_.get();
    viewImpl->texture = texture.impl_;
    viewImpl->desc = desc;
    viewImpl->desc.format = format;
    viewImpl->format = toVkFormat(format);
    return std::unique_ptr<TextureView>(new TextureView(std::move(viewImpl)));
}


Result<std::unique_ptr<BindlessHeap>> Device::createBindlessHeap(const BindlessHeapDesc& desc)
{
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }

    if (!impl_->capabilities.bindlessDescriptorHeap) {
        return makeError(Error::Unsupported);
    }

    auto bindlessImpl = std::make_unique<detail::BindlessHeapImpl>();
    Result<> result = bindlessImpl->initialize(*impl_, desc);
    if (!result) {
        return std::unexpected(result.error());
    }

    return std::unique_ptr<BindlessHeap>(new BindlessHeap(std::move(bindlessImpl)));
}


} // namespace metallic::render
