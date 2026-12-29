#pragma once

#include "VulkanTooling.h"
#include "Runtime/Render/GAPI/RHIEvents.h"
#include "VulkanSynchronization.h"
#include "VulkanTrace.h"
#include "VulkanResult.h"
#include "VulkanValidation.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/GAPI/QueueSubmissionIsolation.h"
#include "VulkanInterop.h"
#include "Runtime/Render/GAPI/TextureFormat.h"
#include "Runtime/Render/GAPI/PipelineCacheFile.h"
#include "Runtime/Render/GAPI/ShaderObjectCacheFile.h"
#include "Runtime/Render/GAPI/NativeBinaryCacheFile.h"
#include "Runtime/Render/GAPI/PipelineStateHash.h"
#include "Runtime/Render/GAPI/Hash.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanNative.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanShaderPrintf.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "VulkanDeviceFeatures.h"
#include "VulkanRayTracing.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanSurfaceFormat.h"
#include "Runtime/Render/GAPI/Vulkan/DescriptorHeapShaderABI.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanStreamline.h"
#include "Runtime/Render/GAPI/CommandSubmission.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
// winspool defines an ANSI/WIDE alias that collides with the RHI type.
#undef DeviceCapabilities
#endif

#include <SDL3/SDL.h>
#include <SDL3/SDL_loadso.h>
#include <SDL3/SDL_vulkan.h>
#include <spdlog/spdlog.h>

#ifndef VMA_STATIC_VULKAN_FUNCTIONS
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#endif
#ifndef VMA_DYNAMIC_VULKAN_FUNCTIONS
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#endif
#ifndef VMA_VULKAN_VERSION
#define VMA_VULKAN_VERSION 1004000
#endif
#include <vk_mem_alloc.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

namespace metallic::render::detail {

constexpr uint32_t kVulkanAPIVersion = VK_API_VERSION_1_4;
constexpr uint64_t kAcquireTimeoutNanoseconds = std::numeric_limits<uint64_t>::max();
inline std::atomic_uint64_t nextResourceAllocationId{1};
constexpr uint32_t kVulkanPipelineCacheBackendTag = 0x3356544du;

struct DeviceImpl;
struct CommandBufferImpl;

ResourceMemoryInfo allocationMemoryInfo(const VmaAllocationInfo& allocation,
    const VkPhysicalDeviceMemoryProperties& properties, uint64_t allocationId);
bool spirvHasDescriptorBindings(const uint32_t* words, uint64_t byteSize);
VkFormat toVkFormat(Format format);
Format fromVkFormat(VkFormat format);
VkImageAspectFlags aspectForFormat(Format format);
VkBufferUsageFlags2 toVkBufferUsage(BufferUsageBits usage);
VkAddressCommandFlagsKHR addressCommandFlags(BufferUsageBits usage, bool aliased);
VkImageUsageFlags toVkImageUsage(TextureUsageBits usage);
VkFilter toVkSamplerFilter(SamplerFilter filter);
VkSamplerMipmapMode toVkSamplerMipmapMode(SamplerFilter filter);
VkSamplerAddressMode toVkSamplerAddressMode(SamplerAddressMode mode);
VkAccelerationStructureTypeKHR toVkAccelerationStructureType(RayTracingAccelerationStructureType type);
VkBuildAccelerationStructureFlagsKHR toVkAccelerationStructureBuildFlags(RayTracingAccelerationStructureBuildFlags flags);
VkGeometryInstanceFlagsKHR toVkInstanceFlags(RayTracingInstanceFlags flags);
#ifdef VK_NV_cluster_acceleration_structure
Result<VkClusterAccelerationStructureOpTypeNV> toVkClusterTriangleOperation(ClusterAccelerationStructureTriangleOperation operation);
bool validClusterTriangleBuildFlags(RayTracingAccelerationStructureBuildFlags flags);
VkClusterAccelerationStructureTypeNV toVkClusterObjectType(ClusterAccelerationStructureObjectType type);
VkClusterAccelerationStructureIndexFormatFlagBitsNV toVkClusterIndexFormat(ClusterAccelerationStructureIndexFormat format);
uint64_t clusterIndexByteSize(ClusterAccelerationStructureIndexFormat format);
#endif
bool fillBufferImageLayout(
    const BufferTextureRegion& desc,
    uint32_t& outBufferRowLength,
    uint32_t& outBufferImageHeight);
VkImageType toVkImageType(TextureType type);
VkImageViewType toVkImageViewType(TextureType type);
VkAttachmentLoadOp toVkLoadOp(LoadOp loadOp);
VkAttachmentStoreOp toVkStoreOp(StoreOp storeOp);
VkPrimitiveTopology toVkPrimitiveTopology(PrimitiveTopology topology);
VkCullModeFlags toVkCullMode(CullMode cullMode);
VkFrontFace toVkFrontFace(FrontFace frontFace);
VkCompareOp toVkCompareOp(CompareOp compareOp);
bool isValidBlendFactor(BlendFactor factor);
bool isValidBlendOp(BlendOp op);
bool isIntegerColorFormat(Format format);
VkBlendFactor toVkBlendFactor(BlendFactor factor);
VkBlendOp toVkBlendOp(BlendOp op);
VkColorComponentFlags toVkColorWriteMask(ColorWriteMaskBits mask);
VkPipelineColorBlendAttachmentState toVkColorBlendAttachment(const ColorBlendAttachmentState& state);
VmaAllocationCreateInfo allocationInfoForMemory(MemoryLocation location);
VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment);
uint32_t capacityFromBytes(VkDeviceSize byteSize, VkDeviceSize descriptorSize);

struct DebugCallbackContext {
    ValidationSink validation;
    vulkan::ShaderPrintf* printf = nullptr;
};

class DescriptorHeapWriter {
public:
    const VolkDeviceTable& functions() const { return *functions_; }
    static bool isSupported(VkPhysicalDevice physicalDevice)
    {
        VkPhysicalDeviceDescriptorHeapFeaturesEXT heapFeatures{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT,
        };
        VkPhysicalDeviceFeatures2 features{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &heapFeatures,
        };
        vkGetPhysicalDeviceFeatures2(physicalDevice, &features);
        if (heapFeatures.descriptorHeap != VK_TRUE) {
            return false;
        }

        return hasUsableProperties(physicalDevice);
    }

    static bool hasUsableProperties(VkPhysicalDevice physicalDevice)
    {
        VkPhysicalDeviceDescriptorHeapPropertiesEXT heapProperties{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT,
        };
        VkPhysicalDeviceProperties2 properties{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &heapProperties,
        };
        vkGetPhysicalDeviceProperties2(physicalDevice, &properties);
        return heapProperties.samplerDescriptorSize > 0 &&
            heapProperties.imageDescriptorSize > 0 &&
            heapProperties.bufferDescriptorSize > 0 &&
            heapProperties.maxPushDataSize > 0;
    }

    VkResult initialize(const VkPhysicalDeviceDescriptorHeapPropertiesEXT& heapProperties, VkDevice device, const VolkDeviceTable& functions)
    {
        *this = {};
        if (device == VK_NULL_HANDLE) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }

        if (heapProperties.samplerDescriptorSize == 0 ||
            heapProperties.imageDescriptorSize == 0 ||
            heapProperties.bufferDescriptorSize == 0 ||
            heapProperties.maxPushDataSize == 0) {
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!heapProperties.imageDescriptorAlignment || !heapProperties.bufferDescriptorAlignment ||
            !heapProperties.samplerDescriptorAlignment ||
            heapProperties.samplerDescriptorSize % heapProperties.samplerDescriptorAlignment) {
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const VkDeviceSize resourceStride = std::max(
            alignUp(heapProperties.imageDescriptorSize, heapProperties.imageDescriptorAlignment),
            alignUp(heapProperties.bufferDescriptorSize, heapProperties.bufferDescriptorAlignment));
        if (resourceStride % heapProperties.imageDescriptorAlignment != 0 ||
            resourceStride % heapProperties.bufferDescriptorAlignment != 0) {
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }

        device_ = device;
        functions_ = &functions;
        samplerDescriptorSize_ = heapProperties.samplerDescriptorSize;
        imageDescriptorSize_ = heapProperties.imageDescriptorSize;
        bufferDescriptorSize_ = heapProperties.bufferDescriptorSize;
        samplerDescriptorAlignment_ = heapProperties.samplerDescriptorAlignment;
        imageDescriptorAlignment_ = heapProperties.imageDescriptorAlignment;
        bufferDescriptorAlignment_ = heapProperties.bufferDescriptorAlignment;
        samplerHeapAlignment_ = heapProperties.samplerHeapAlignment;
        resourceHeapAlignment_ = heapProperties.resourceHeapAlignment;
        maxSamplerHeapSize_ = heapProperties.maxSamplerHeapSize;
        maxResourceHeapSize_ = heapProperties.maxResourceHeapSize;
        minSamplerHeapReservedRange_ = heapProperties.minSamplerHeapReservedRange;
        minResourceHeapReservedRange_ = heapProperties.minResourceHeapReservedRange;
        maxPushDataSize_ = heapProperties.maxPushDataSize;
        return VK_SUCCESS;
    }

    bool initialized() const { return device_ != VK_NULL_HANDLE; }

    VkDeviceSize samplerDescriptorSize() const { return samplerDescriptorSize_; }
    VkDeviceSize imageDescriptorSize() const { return imageDescriptorSize_; }
    VkDeviceSize bufferDescriptorSize() const { return bufferDescriptorSize_; }
    VkDeviceSize imageShaderDescriptorSize() const { return alignUp(imageDescriptorSize_, imageDescriptorAlignment_); }
    VkDeviceSize bufferShaderDescriptorSize() const { return alignUp(bufferDescriptorSize_, bufferDescriptorAlignment_); }
    VkDeviceSize resourceDescriptorStride() const { return std::max(imageShaderDescriptorSize(), bufferShaderDescriptorSize()); }
    VkDeviceSize samplerHeapAlignment() const { return samplerHeapAlignment_; }
    VkDeviceSize resourceHeapAlignment() const { return resourceHeapAlignment_; }
    VkDeviceSize maxSamplerHeapSize() const { return maxSamplerHeapSize_; }
    VkDeviceSize maxResourceHeapSize() const { return maxResourceHeapSize_; }
    VkDeviceSize minSamplerHeapReservedRange() const { return minSamplerHeapReservedRange_; }
    VkDeviceSize minResourceHeapReservedRange() const { return minResourceHeapReservedRange_; }
    VkDeviceSize maxPushDataSize() const { return maxPushDataSize_; }

    VkDeviceSize samplerOffset(uint32_t index) const { return samplerDescriptorSize_ * index; }
    VkDeviceSize imageOffset(uint32_t index) const { return resourceDescriptorStride() * index; }
    VkDeviceSize bufferOffset(uint32_t index) const { return resourceDescriptorStride() * index; }

    VkDeviceSize appendSamplerDescriptors(VkDeviceSize& offset, uint32_t count) const
    {
        const VkDeviceSize start = alignUp(offset, samplerDescriptorAlignment_);
        offset = start + samplerDescriptorSize_ * count;
        return start;
    }

    VkDeviceSize appendImageDescriptors(VkDeviceSize& offset, uint32_t count) const
    {
        const VkDeviceSize start = offset; // Resource regions contain complete unified slots.
        offset = start + resourceDescriptorStride() * count;
        return start;
    }

    VkDeviceSize appendBufferDescriptors(VkDeviceSize& offset, uint32_t count) const
    {
        const VkDeviceSize start = offset;
        offset = start + resourceDescriptorStride() * count;
        return start;
    }

    VkDeviceSize appendSamplerReservedRange(VkDeviceSize& offset) const
    {
        const VkDeviceSize start = offset;
        offset = start + minSamplerHeapReservedRange_;
        return start;
    }

    VkDeviceSize appendResourceReservedRange(VkDeviceSize& offset) const
    {
        const VkDeviceSize start = alignUp(offset, imageDescriptorAlignment_);
        offset = start + minResourceHeapReservedRange_;
        return start;
    }

    VkDeviceSize alignToSamplerHeap(VkDeviceSize offset) const { return alignUp(offset, samplerHeapAlignment_); }
    VkDeviceSize alignToResourceHeap(VkDeviceSize offset) const { return alignUp(offset, resourceHeapAlignment_); }

    VkResult writeSamplerDescriptor(const VkSamplerCreateInfo& samplerCreateInfo, void* dst) const
    {
        if (!initialized() || dst == nullptr) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }

        const VkHostAddressRangeEXT dstRange{
            .address = dst,
            .size = static_cast<size_t>(samplerDescriptorSize_),
        };
        return functions_->vkWriteSamplerDescriptorsEXT(device_, 1, &samplerCreateInfo, &dstRange);
    }

    VkResult writeSamplerDescriptors(
        uint32_t descriptorCount,
        const VkSamplerCreateInfo* samplerCreateInfos,
        const VkHostAddressRangeEXT* dstRanges) const
    {
        if (!initialized() || descriptorCount == 0 || samplerCreateInfos == nullptr || dstRanges == nullptr) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        return functions_->vkWriteSamplerDescriptorsEXT(
            device_,
            descriptorCount,
            samplerCreateInfos,
            dstRanges);
    }

    VkResult writeImageDescriptor(
        VkImage image,
        VkFormat format,
        VkImageLayout layout,
        const VkImageSubresourceRange& subresourceRange,
        VkImageViewType viewType,
        void* dst) const
    {
        if (!initialized() || dst == nullptr) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }

        VkImageViewCreateInfo viewInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = image,
            .viewType = viewType,
            .format = format,
            .subresourceRange = subresourceRange,
        };
        VkImageDescriptorInfoEXT imageInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT,
            .pView = &viewInfo,
            .layout = layout,
        };
        VkResourceDescriptorInfoEXT resourceInfo{
            .sType = VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT,
            .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .data = {.pImage = &imageInfo},
        };
        const VkHostAddressRangeEXT dstRange{
            .address = dst,
            .size = static_cast<size_t>(imageDescriptorSize_),
        };
        return functions_->vkWriteResourceDescriptorsEXT(device_, 1, &resourceInfo, &dstRange);
    }

    VkResult writeResourceDescriptors(
        uint32_t descriptorCount,
        const VkResourceDescriptorInfoEXT* resourceInfos,
        const VkHostAddressRangeEXT* dstRanges) const
    {
        if (!initialized() || descriptorCount == 0 || resourceInfos == nullptr || dstRanges == nullptr) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        return functions_->vkWriteResourceDescriptorsEXT(device_, descriptorCount, resourceInfos, dstRanges);
    }

    VkResult writeBufferDescriptor(
        VkDeviceAddress bufferAddress,
        VkDeviceSize bufferSize,
        VkDescriptorType type,
        void* dst) const
    {
        if (!initialized() || dst == nullptr || bufferAddress == 0 || bufferSize == 0) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            return VK_ERROR_VALIDATION_FAILED_EXT;
        }

        VkDeviceAddressRangeEXT addressRange{
            .address = bufferAddress,
            .size = bufferSize,
        };
        VkResourceDescriptorInfoEXT resourceInfo{
            .sType = VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT,
            .type = type,
            .data = {.pAddressRange = &addressRange},
        };
        const VkHostAddressRangeEXT dstRange{
            .address = dst,
            .size = static_cast<size_t>(bufferDescriptorSize_),
        };
        return functions_->vkWriteResourceDescriptorsEXT(device_, 1, &resourceInfo, &dstRange);
    }

    VkResult writeAccelerationStructureDescriptor(
        VkDeviceAddress accelerationStructureAddress,
        VkDeviceSize accelerationStructureSize,
        void* dst) const
    {
        if (!initialized() || dst == nullptr || accelerationStructureAddress == 0) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }

        // Size is unused for acceleration-structure descriptors. A non-zero range
        // is extra-validated as a buffer span and trips VUID-11483 when it is not
        // an address from vkGetAccelerationStructureDeviceAddressKHR.
        (void)accelerationStructureSize;
        VkDeviceAddressRangeEXT addressRange{
            .address = accelerationStructureAddress,
            .size = 0,
        };
        VkResourceDescriptorInfoEXT resourceInfo{
            .sType = VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT,
            .type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
            .data = {.pAddressRange = &addressRange},
        };
        const VkHostAddressRangeEXT dstRange{
            .address = dst,
            .size = static_cast<size_t>(bufferDescriptorSize_),
        };
        return functions_->vkWriteResourceDescriptorsEXT(device_, 1, &resourceInfo, &dstRange);
    }

    VkResult writePartitionedAccelerationStructureDescriptor(
        VkDeviceAddress accelerationStructureAddress,
        VkDeviceSize accelerationStructureSize,
        void* dst) const
    {
        if (!initialized() || dst == nullptr || accelerationStructureAddress == 0) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        (void)accelerationStructureSize;
        VkDeviceAddressRangeEXT addressRange{
            .address = accelerationStructureAddress,
            .size = 0,
        };
        VkResourceDescriptorInfoEXT resourceInfo{
            .sType = VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT,
            .type = VK_DESCRIPTOR_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_NV,
            .data = {.pAddressRange = &addressRange},
        };
        const VkHostAddressRangeEXT dstRange{
            .address = dst,
            .size = static_cast<size_t>(bufferDescriptorSize_),
        };
        return functions_->vkWriteResourceDescriptorsEXT(device_, 1, &resourceInfo, &dstRange);
    }

private:
    const VolkDeviceTable* functions_ = nullptr;
    VkDevice device_ = VK_NULL_HANDLE;
    VkDeviceSize samplerDescriptorSize_ = 0;
    VkDeviceSize imageDescriptorSize_ = 0;
    VkDeviceSize bufferDescriptorSize_ = 0;
    VkDeviceSize samplerDescriptorAlignment_ = 0;
    VkDeviceSize imageDescriptorAlignment_ = 0;
    VkDeviceSize bufferDescriptorAlignment_ = 0;
    VkDeviceSize samplerHeapAlignment_ = 0;
    VkDeviceSize resourceHeapAlignment_ = 0;
    VkDeviceSize maxSamplerHeapSize_ = 0;
    VkDeviceSize maxResourceHeapSize_ = 0;
    VkDeviceSize minSamplerHeapReservedRange_ = 0;
    VkDeviceSize minResourceHeapReservedRange_ = 0;
    VkDeviceSize maxPushDataSize_ = 0;
};

class DescriptorHeap {
public:
    VkResult initialize(const VkPhysicalDeviceDescriptorHeapPropertiesEXT& heapProperties, VkDevice device, const VolkDeviceTable& functions)
    {
        *this = {};
        const VkResult result = writer_.initialize(heapProperties, device, functions);
        if (result != VK_SUCCESS) {
            return result;
        }

        const VkDeviceSize samplerAvailable =
            writer_.maxSamplerHeapSize() > writer_.minSamplerHeapReservedRange()
            ? writer_.maxSamplerHeapSize() - writer_.minSamplerHeapReservedRange()
            : 0;
        const VkDeviceSize resourceAvailable =
            writer_.maxResourceHeapSize() > writer_.minResourceHeapReservedRange()
            ? writer_.maxResourceHeapSize() - writer_.minResourceHeapReservedRange()
            : 0;
        maxSamplerCapacity_ = capacityFromBytes(samplerAvailable, writer_.samplerDescriptorSize());
        maxImageCapacity_ = capacityFromBytes(resourceAvailable, writer_.resourceDescriptorStride());
        maxBufferCapacity_ = capacityFromBytes(resourceAvailable, writer_.resourceDescriptorStride());
        return VK_SUCCESS;
    }

    bool initialized() const { return writer_.initialized(); }
    const DescriptorHeapWriter& writer() const { return writer_; }
    uint32_t maxSamplerCapacity() const { return maxSamplerCapacity_; }
    uint32_t maxImageCapacity() const { return maxImageCapacity_; }
    uint32_t maxBufferCapacity() const { return maxBufferCapacity_; }
    uint32_t maxImages() const { return maxImages_; }
    uint32_t maxBuffers() const { return maxBuffers_; }
    VkDeviceSize samplerHeapSize() const { return samplerHeapSize_; }
    VkDeviceSize resourceHeapSize() const { return resourceHeapSize_; }
    VkDeviceSize samplerHeapAlignment() const { return writer_.samplerHeapAlignment(); }
    VkDeviceSize resourceHeapAlignment() const { return writer_.resourceHeapAlignment(); }

    VkDeviceSize setupSamplerHeap(uint32_t maxSamplers)
    {
        if (!initialized() || maxSamplers == 0 || maxSamplers > maxSamplerCapacity_) {
            return 0;
        }

        VkDeviceSize offset = 0;
        writer_.appendSamplerDescriptors(offset, maxSamplers);
        writer_.appendSamplerReservedRange(offset);
        samplerHeapSize_ = writer_.alignToSamplerHeap(offset);
        maxSamplers_ = maxSamplers;
        nextSamplerSlot_ = 0;
        freeSamplerSlots_.clear();
        clearSamplerDirty();
        return samplerHeapSize_;
    }

    VkDeviceSize setupResourceHeap(uint32_t maxImages, uint32_t maxBuffers)
    {
        if (!initialized() || (maxImages == 0 && maxBuffers == 0)) {
            return 0;
        }

        VkDeviceSize offset = 0;
        imageRegionStartBytes_ = writer_.appendImageDescriptors(offset, maxImages);
        bufferRegionStartBytes_ = writer_.appendBufferDescriptors(offset, maxBuffers);
        resourceReservedRangeOffsetBytes_ = writer_.appendResourceReservedRange(offset);
        const VkDeviceSize packedSize = writer_.alignToResourceHeap(offset);
        if (packedSize > writer_.maxResourceHeapSize()) {
            return 0;
        }

        resourceHeapSize_ = packedSize;
        maxImages_ = maxImages;
        maxBuffers_ = maxBuffers;
        nextImageSlot_ = 0;
        nextBufferSlot_ = 0;
        freeImageSlots_.clear();
        freeBufferSlots_.clear();
        clearResourceDirty();
        return resourceHeapSize_;
    }

    uint32_t imageShaderIndexBase() const
    {
        const VkDeviceSize size = writer_.resourceDescriptorStride();
        return size > 0 ? static_cast<uint32_t>(imageRegionStartBytes_ / size) : 0;
    }

    uint32_t bufferShaderIndexBase() const
    {
        const VkDeviceSize size = writer_.resourceDescriptorStride();
        return size > 0 ? static_cast<uint32_t>(bufferRegionStartBytes_ / size) : 0;
    }

    bool allocate(BindlessHandleKind kind, BindlessHandle& outHandle)
    {
        uint32_t slot = 0;
        uint32_t shaderIndexBase = 0;
        switch (kind) {
        case BindlessHandleKind::Sampler:
            if (!allocateSlot(maxSamplers_, nextSamplerSlot_, freeSamplerSlots_, slot)) { return false; }
            break;
        case BindlessHandleKind::SampledImage:
        case BindlessHandleKind::StorageImage:
            if (!allocateSlot(maxImages_, nextImageSlot_, freeImageSlots_, slot)) { return false; }
            shaderIndexBase = imageShaderIndexBase();
            break;
        case BindlessHandleKind::Buffer:
        case BindlessHandleKind::AccelerationStructure:
            if (!allocateSlot(maxBuffers_, nextBufferSlot_, freeBufferSlots_, slot)) { return false; }
            shaderIndexBase = bufferShaderIndexBase();
            break;
        default:
            return false;
        }
        outHandle = {.kind = kind, .index = slot, .shaderIndex = shaderIndexBase + slot};
        return true;
    }

    void release(BindlessHandle handle)
    {
        if (!handle.valid()) {
            return;
        }
        switch (handle.kind) {
        case BindlessHandleKind::SampledImage:
        case BindlessHandleKind::StorageImage:
            if (handle.index < maxImages_) {
                freeImageSlots_.push_back(handle.index);
            }
            break;
        case BindlessHandleKind::Buffer:
        case BindlessHandleKind::AccelerationStructure:
            if (handle.index < maxBuffers_) {
                freeBufferSlots_.push_back(handle.index);
            }
            break;
        case BindlessHandleKind::Sampler:
            if (handle.index < maxSamplers_) {
                freeSamplerSlots_.push_back(handle.index);
            }
            break;
        case BindlessHandleKind::Invalid:
            break;
        }
    }

    VkResult writeSamplerDescriptors(
        const BindlessHandle* handles,
        const VkSamplerCreateInfo* samplerInfos,
        uint32_t descriptorCount,
        void* samplerHeapBase)
    {
        if (handles == nullptr || samplerInfos == nullptr || descriptorCount == 0 || samplerHeapBase == nullptr) {
            return VK_ERROR_VALIDATION_FAILED_EXT;
        }

        // Public single-sampler writes are common during streaming. Keep their
        // scratch storage on the stack instead of contending on the CPU allocator.
        VkHostAddressRangeEXT singleRange{};
        std::vector<VkHostAddressRangeEXT> rangeStorage;
        if (descriptorCount > 1) { rangeStorage.resize(descriptorCount); }
        std::span<VkHostAddressRangeEXT> dstRanges = descriptorCount == 1
            ? std::span<VkHostAddressRangeEXT>(&singleRange, 1) : std::span<VkHostAddressRangeEXT>(rangeStorage);
        for (uint32_t index = 0; index < descriptorCount; ++index) {
            const BindlessHandle handle = handles[index];
            if (handle.kind != BindlessHandleKind::Sampler || handle.index >= maxSamplers_) {
                return VK_ERROR_VALIDATION_FAILED_EXT;
            }
            dstRanges[index] = {
                .address = static_cast<uint8_t*>(samplerHeapBase) + writer_.samplerOffset(handle.index),
                .size = static_cast<size_t>(writer_.samplerDescriptorSize()),
            };
        }

        const VkResult result = writer_.writeSamplerDescriptors(
            descriptorCount,
            samplerInfos,
            dstRanges.data());
        if (result == VK_SUCCESS) {
            for (uint32_t index = 0; index < descriptorCount; ++index) {
                samplerDirtyMin_ = std::min(samplerDirtyMin_, handles[index].index);
                samplerDirtyMax_ = std::max(samplerDirtyMax_, handles[index].index);
            }
        }
        return result;
    }

    VkResult writeImageDescriptors(
        const BindlessHandle* handles,
        const VkResourceDescriptorInfoEXT* resourceInfos,
        uint32_t descriptorCount,
        void* resourceHeapBase)
    {
        if (handles == nullptr || resourceInfos == nullptr || descriptorCount == 0 || resourceHeapBase == nullptr) {
            return VK_ERROR_VALIDATION_FAILED_EXT;
        }

        std::vector<VkHostAddressRangeEXT> dstRanges(descriptorCount);
        for (uint32_t index = 0; index < descriptorCount; ++index) {
            const BindlessHandle handle = handles[index];
            const bool validKind = handle.kind == BindlessHandleKind::SampledImage ||
                handle.kind == BindlessHandleKind::StorageImage;
            if (!validKind || handle.index >= maxImages_) {
                return VK_ERROR_VALIDATION_FAILED_EXT;
            }
            const VkDeviceSize offset = imageRegionStartBytes_ + writer_.imageOffset(handle.index);
            dstRanges[index] = {
                .address = static_cast<uint8_t*>(resourceHeapBase) + offset,
                .size = static_cast<size_t>(writer_.imageDescriptorSize()),
            };
        }

        const VkResult result = writer_.writeResourceDescriptors(
            descriptorCount,
            resourceInfos,
            dstRanges.data());
        if (result == VK_SUCCESS) {
            for (uint32_t index = 0; index < descriptorCount; ++index) {
                const VkDeviceSize offset = imageRegionStartBytes_ + writer_.imageOffset(handles[index].index);
                markResourceImageDirty(offset, writer_.imageDescriptorSize());
            }
        }
        return result;
    }

    VkResult writeImageDescriptor(
        BindlessHandle handle,
        VkImage image,
        VkFormat format,
        VkImageLayout layout,
        const VkImageSubresourceRange& subresourceRange,
        VkImageViewType viewType,
        void* resourceHeapBase)
    {
        if ((handle.kind != BindlessHandleKind::SampledImage &&
             handle.kind != BindlessHandleKind::StorageImage) ||
            handle.index >= maxImages_ ||
            resourceHeapBase == nullptr) {
            return VK_ERROR_VALIDATION_FAILED_EXT;
        }

        const VkDeviceSize descriptorSize = writer_.imageDescriptorSize();
        const VkDeviceSize offset = imageRegionStartBytes_ + writer_.imageOffset(handle.index);
        void* dst = static_cast<uint8_t*>(resourceHeapBase) + offset;
        const VkResult result = writer_.writeImageDescriptor(
            image,
            format,
            layout,
            subresourceRange,
            viewType,
            dst);
        if (result == VK_SUCCESS) {
            markResourceImageDirty(offset, descriptorSize);
        }
        return result;
    }

    VkResult writeBufferDescriptor(
        BindlessHandle handle,
        VkDeviceAddress address,
        VkDeviceSize size,
        VkDescriptorType type,
        void* resourceHeapBase)
    {
        if (handle.kind != BindlessHandleKind::Buffer ||
            handle.index >= maxBuffers_ ||
            resourceHeapBase == nullptr) {
            return VK_ERROR_VALIDATION_FAILED_EXT;
        }

        const VkDeviceSize descriptorSize = writer_.bufferDescriptorSize();
        const VkDeviceSize offset = bufferRegionStartBytes_ + writer_.bufferOffset(handle.index);
        void* dst = static_cast<uint8_t*>(resourceHeapBase) + offset;
        const VkResult result = writer_.writeBufferDescriptor(address, size, type, dst);
        if (result == VK_SUCCESS) {
            markResourceBufferDirty(offset, descriptorSize);
        }
        return result;
    }

    VkResult writeAccelerationStructureDescriptor(
        BindlessHandle handle,
        VkDeviceAddress address,
        VkDeviceSize size,
        void* resourceHeapBase)
    {
        if (handle.kind != BindlessHandleKind::AccelerationStructure ||
            handle.index >= maxBuffers_ || resourceHeapBase == nullptr) {
            return VK_ERROR_VALIDATION_FAILED_EXT;
        }

        const VkDeviceSize descriptorSize = writer_.bufferDescriptorSize();
        const VkDeviceSize offset = bufferRegionStartBytes_ + writer_.bufferOffset(handle.index);
        void* dst = static_cast<uint8_t*>(resourceHeapBase) + offset;
        const VkResult result = writer_.writeAccelerationStructureDescriptor(address, size, dst);
        if (result == VK_SUCCESS) {
            markResourceBufferDirty(offset, descriptorSize);
        }
        return result;
    }

    VkResult writePartitionedAccelerationStructureDescriptor(
        BindlessHandle handle,
        VkDeviceAddress address,
        VkDeviceSize size,
        void* resourceHeapBase)
    {
        if (handle.kind != BindlessHandleKind::AccelerationStructure ||
            handle.index >= maxBuffers_ || resourceHeapBase == nullptr) {
            return VK_ERROR_VALIDATION_FAILED_EXT;
        }
        const VkDeviceSize descriptorSize = writer_.bufferDescriptorSize();
        const VkDeviceSize offset = bufferRegionStartBytes_ + writer_.bufferOffset(handle.index);
        void* dst = static_cast<uint8_t*>(resourceHeapBase) + offset;
        const VkResult result = writer_.writePartitionedAccelerationStructureDescriptor(
            address,
            size,
            dst);
        if (result == VK_SUCCESS) {
            markResourceBufferDirty(offset, descriptorSize);
        }
        return result;
    }

    struct DirtyRange {
        VkDeviceSize offset = 0;
        VkDeviceSize size = 0;
    };

    DirtyRange samplerDirtyRange() const
    {
        if (samplerDirtyMin_ > samplerDirtyMax_) {
            return {};
        }
        const VkDeviceSize descriptorSize = writer_.samplerDescriptorSize();
        return {
            .offset = static_cast<VkDeviceSize>(samplerDirtyMin_) * descriptorSize,
            .size = static_cast<VkDeviceSize>(samplerDirtyMax_ - samplerDirtyMin_ + 1) * descriptorSize,
        };
    }

    DirtyRange resourceImageDirtyRange() const
    {
        if (resourceImageDirtyMin_ > resourceImageDirtyMax_) {
            return {};
        }
        return {
            .offset = resourceImageDirtyMin_,
            .size = resourceImageDirtyMax_ - resourceImageDirtyMin_ + 1,
        };
    }

    DirtyRange resourceBufferDirtyRange() const
    {
        if (resourceBufferDirtyMin_ > resourceBufferDirtyMax_) {
            return {};
        }
        return {
            .offset = resourceBufferDirtyMin_,
            .size = resourceBufferDirtyMax_ - resourceBufferDirtyMin_ + 1,
        };
    }

    void clearSamplerDirty()
    {
        samplerDirtyMin_ = std::numeric_limits<uint32_t>::max();
        samplerDirtyMax_ = 0;
    }

    void clearResourceDirty()
    {
        resourceImageDirtyMin_ = std::numeric_limits<VkDeviceSize>::max();
        resourceImageDirtyMax_ = 0;
        resourceBufferDirtyMin_ = std::numeric_limits<VkDeviceSize>::max();
        resourceBufferDirtyMax_ = 0;
    }

    void bind(VkCommandBuffer commandBuffer, VkDeviceAddress samplerHeapAddress, VkDeviceAddress resourceHeapAddress) const
    {
        if (samplerHeapAddress != 0 && maxSamplers_ > 0) {
            const VkBindHeapInfoEXT samplerBind{
                .sType = VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT,
                .heapRange = {
                    .address = samplerHeapAddress,
                    .size = samplerHeapSize_,
                },
                .reservedRangeOffset = writer_.samplerDescriptorSize() * maxSamplers_,
                .reservedRangeSize = writer_.minSamplerHeapReservedRange(),
            };
            writer_.functions().vkCmdBindSamplerHeapEXT(commandBuffer, &samplerBind);
        }

        if (resourceHeapAddress != 0 && (maxImages_ > 0 || maxBuffers_ > 0)) {
            const VkBindHeapInfoEXT resourceBind{
                .sType = VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT,
                .heapRange = {
                    .address = resourceHeapAddress,
                    .size = resourceHeapSize_,
                },
                .reservedRangeOffset = resourceReservedRangeOffsetBytes_,
                .reservedRangeSize = writer_.minResourceHeapReservedRange(),
            };
            writer_.functions().vkCmdBindResourceHeapEXT(commandBuffer, &resourceBind);
        }
    }

private:
    static bool allocateSlot(uint32_t maxSlots, uint32_t& nextSlot, std::vector<uint32_t>& freeSlots, uint32_t& outSlot)
    {
        if (!freeSlots.empty()) {
            outSlot = freeSlots.back();
            freeSlots.pop_back();
            return true;
        }
        if (nextSlot >= maxSlots) {
            return false;
        }
        outSlot = nextSlot++;
        return true;
    }

    void markResourceImageDirty(VkDeviceSize offset, VkDeviceSize size)
    {
        resourceImageDirtyMin_ = std::min(resourceImageDirtyMin_, offset);
        resourceImageDirtyMax_ = std::max(resourceImageDirtyMax_, offset + size - 1);
    }

    void markResourceBufferDirty(VkDeviceSize offset, VkDeviceSize size)
    {
        resourceBufferDirtyMin_ = std::min(resourceBufferDirtyMin_, offset);
        resourceBufferDirtyMax_ = std::max(resourceBufferDirtyMax_, offset + size - 1);
    }

    DescriptorHeapWriter writer_;
    uint32_t maxSamplerCapacity_ = 0;
    uint32_t maxImageCapacity_ = 0;
    uint32_t maxBufferCapacity_ = 0;
    uint32_t maxSamplers_ = 0;
    uint32_t maxImages_ = 0;
    uint32_t maxBuffers_ = 0;
    VkDeviceSize samplerHeapSize_ = 0;
    VkDeviceSize resourceHeapSize_ = 0;
    VkDeviceSize imageRegionStartBytes_ = 0;
    VkDeviceSize bufferRegionStartBytes_ = 0;
    VkDeviceSize resourceReservedRangeOffsetBytes_ = 0;
    // Independent free lists are mutated under independent locks. Separate
    // their cache lines so parallel allocation does not bounce vector metadata.
    alignas(64) uint32_t nextSamplerSlot_ = 0;
    std::vector<uint32_t> freeSamplerSlots_;
    alignas(64) uint32_t nextImageSlot_ = 0;
    std::vector<uint32_t> freeImageSlots_;
    alignas(64) uint32_t nextBufferSlot_ = 0;
    std::vector<uint32_t> freeBufferSlots_;
    uint32_t samplerDirtyMin_ = std::numeric_limits<uint32_t>::max();
    uint32_t samplerDirtyMax_ = 0;
    VkDeviceSize resourceImageDirtyMin_ = std::numeric_limits<VkDeviceSize>::max();
    VkDeviceSize resourceImageDirtyMax_ = 0;
    VkDeviceSize resourceBufferDirtyMin_ = std::numeric_limits<VkDeviceSize>::max();
    VkDeviceSize resourceBufferDirtyMax_ = 0;
};


struct DeviceImpl;

struct QueueImpl {
    std::shared_ptr<std::mutex> nativeMutex;
    DeviceImpl* device = nullptr;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t familyIndex = 0;
    VkQueueFlags queueFlags = 0;
    uint32_t timestampValidBits = 0;
    QueueType type = QueueType::Graphics;
};

struct FenceImpl {
    DeviceImpl* device = nullptr;
    VkFence fence = VK_NULL_HANDLE;
    ~FenceImpl();
};

struct TimestampQueryPoolImpl {
    DeviceImpl* device = nullptr;
    TimestampQueryPoolDesc desc;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    uint32_t queueFamilyIndex = 0;
    uint32_t timestampValidBits = 0;
    double timestampPeriodNanoseconds = 0.0;
    ~TimestampQueryPoolImpl();
};

struct RayTracingAccelerationStructureCompactionQueryPoolImpl {
    DeviceImpl* device = nullptr;
    RayTracingAccelerationStructureCompactionQueryPoolDesc desc;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    ~RayTracingAccelerationStructureCompactionQueryPoolImpl();
};

struct SemaphoreImpl {
    DeviceImpl* device = nullptr;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    ~SemaphoreImpl();
};

struct SwapchainSemaphoreImpl {
    DeviceImpl* device = nullptr;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    ~SwapchainSemaphoreImpl();
};

struct MemoryBudgetState {
    std::mutex mutex;
    MemoryBudgetPolicy policy;
    std::array<MemoryDomainBudget, size_t(MemoryBudgetDomain::Count)> domains{};
    uint64_t trackedAllocationBytes = 0, trackedDeviceLocalBytes = 0;
    uint64_t peakTrackedAllocationBytes = 0, peakTrackedDeviceLocalBytes = 0;
    uint64_t reservedBytes = 0, deniedAllocations = 0;
};

struct AliasBufferAllocation {
    DeviceImpl* device = nullptr;
    VmaAllocation allocation = VK_NULL_HANDLE;
    uint64_t allocationId = nextResourceAllocationId.fetch_add(1, std::memory_order_relaxed);
    uint64_t sizeBytes = 0;
    MemoryBudgetDomain memoryDomain = MemoryBudgetDomain::Other;
    bool deviceLocal = false;
    ~AliasBufferAllocation();
};

struct BufferImpl {
    DeviceImpl* device = nullptr;
    ResourceMemoryInfo memoryInfo{.allocationId = nextResourceAllocationId.fetch_add(1, std::memory_order_relaxed)};
    BufferDesc desc;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    VmaAllocation allocation = VK_NULL_HANDLE;
    std::shared_ptr<AliasBufferAllocation> aliasAllocation;
    void* mapped = nullptr;
    uint64_t allocationBytes = 0;
    bool deviceLocal = false;
    struct SparseBlock { VmaAllocation allocation; uint64_t bytes; bool deviceLocal; };
    std::mutex sparseMutex;
    VkMemoryRequirements sparseRequirements{};
    std::vector<SparseBlock> sparseBlocks;
    std::unique_ptr<Semaphore> sparseTimeline;
    uint64_t sparseCommitted = 0;
    uint64_t sparseBindValue = 0;
    bool sparseVirtualReservation = false;
    ~BufferImpl();
};

struct BufferAddressCommandAccess {
    static BufferImpl* allocation(const BufferSlice& slice) { return slice.allocation_.get(); }
    static VkAddressCommandFlagsKHR flags(const Buffer& buffer)
    {
        return flags(buffer.impl_.get());
    }

    static VkAddressCommandFlagsKHR flags(const BufferSlice& slice)
    {
        return flags(slice.allocation_.get());
    }

    static bool overlap(const BufferSlice& source, const BufferSlice& destination)
    {
        const auto& before = source.allocation_;
        const auto& after = destination.allocation_;
        const bool sameBacking = before == after ||
            (before && after && before->aliasAllocation && before->aliasAllocation == after->aliasAllocation);
        // Alias members bind at the same backing offset; slice offsets are
        // therefore also their physical offsets relative to that allocation.
        return sameBacking && source.offset_ < destination.offset_ + destination.size_ &&
            destination.offset_ < source.offset_ + source.size_;
    }

private:
    static VkAddressCommandFlagsKHR flags(const BufferImpl* allocation)
    {
        auto result = addressCommandFlags(allocation ? allocation->desc.usage : BufferUsageBits::None,
            allocation && allocation->aliasAllocation);
        if (allocation && allocation->sparseTimeline) { result &= ~VK_ADDRESS_COMMAND_FULLY_BOUND_BIT_KHR; }
        return result;
    }
};

struct PartitionedTopLevelState {
    PartitionedAccelerationStructureDesc desc;
};

struct RayTracingAccelerationStructureImpl {
    DeviceImpl* device = nullptr;
    RayTracingAccelerationStructureDesc desc;
    std::unique_ptr<Buffer> storage;
    VkAccelerationStructureKHR accelerationStructure = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;

    std::unique_ptr<PartitionedTopLevelState> partitioned;

    ~RayTracingAccelerationStructureImpl();
};

struct BufferViewImpl {
    DeviceImpl* device = nullptr;
    std::shared_ptr<BufferImpl> buffer;
    BufferViewDesc desc;
    VkDescriptorType descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    VkDeviceAddress address = 0;
    VkDeviceSize size = 0;
};

struct AliasTextureAllocation {
    DeviceImpl* device = nullptr;
    VmaAllocation allocation = VK_NULL_HANDLE;
    uint64_t allocationId = nextResourceAllocationId.fetch_add(1, std::memory_order_relaxed);
    uint64_t sizeBytes = 0;
    bool deviceLocal = false;
    ~AliasTextureAllocation();
};

struct TextureImpl {
    DeviceImpl* device = nullptr;
    ResourceMemoryInfo memoryInfo{.allocationId = nextResourceAllocationId.fetch_add(1, std::memory_order_relaxed)};
    TextureDesc desc;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    std::shared_ptr<AliasTextureAllocation> aliasAllocation;
    VkImageCreateFlags flags = 0;
    VkImageUsageFlags usage = 0;
    bool ownsImage = false;
    uint64_t allocationSize = 0;
    bool deviceLocal = false;
    ~TextureImpl();
};

struct TextureViewImpl {
    DeviceImpl* device = nullptr;
    std::shared_ptr<TextureImpl> texture;
    TextureViewDesc desc;
    mutable std::mutex mutex;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageViewCreateInfo createInfo() const;
    Result<> materialize();
    ~TextureViewImpl();
};

struct ShaderModuleImpl {
    std::vector<uint32_t> deviceSpirv;
    bool hasDescriptorBindings = false;
    DeviceImpl* device = nullptr;
    VkShaderModule module = VK_NULL_HANDLE;
    uint64_t contentHash = 0;
    uint64_t inputSpirvFnv1a64 = 0;
    uint64_t deviceSpirvFnv1a64 = 0;
    std::vector<uint8_t> replayInputSpirv, replayDeviceSpirv;
    std::string diagnosticName;
    ~ShaderModuleImpl();
};

struct PipelineCacheImpl {
    DeviceImpl* device = nullptr;
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    std::filesystem::path filePath;
    PipelineCacheFileIdentity fileIdentity;
    PipelineCacheStats stats;
    std::unordered_set<uint64_t> storedPsoHashes;
    std::unordered_set<uint64_t> sessionPsoHashes;
    // Normally protects application metadata only; serializeCreation retains
    // it across native calls for the benchmark's broad-lock baseline. Native
    // cache access uses Vulkan's internal synchronization in either mode.
    mutable std::mutex metadataMutex;
    std::mutex saveMutex;
    bool saveOnDestroy = true;
    bool serializeCreation = false;
    bool externallySynchronized = false;

    ~PipelineCacheImpl();
    Result<> initialize(DeviceImpl& owningDevice, const PipelineCacheDesc& desc);
    Result<> save();
    bool recordPsoLocked(uint64_t psoHash, const VkPipelineCreationFeedback& feedback,
        uint64_t nativeCreateNs, uint64_t cacheLockWaitNs);
};

struct GraphicsPipelineImpl {
    DeviceImpl* device = nullptr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool usesBindlessHeap = false;
    uint64_t psoHash = 0;
    bool pipelineCacheHit = false;
    PipelineCreationStats creationStats;
    ~GraphicsPipelineImpl();
};

struct ComputePipelineImpl {
    DeviceImpl* device = nullptr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderEXT shaderObject = VK_NULL_HANDLE;
    bool usesBindlessHeap = false;
    uint64_t psoHash = 0;
    bool pipelineCacheHit = false;
    PipelineCreationStats creationStats;
    std::vector<uint8_t> replayInputSpirv, replayDeviceSpirv;
    ~ComputePipelineImpl();
};

struct RayTracingPipelineImpl {
    DeviceImpl* device = nullptr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool usesBindlessHeap = false;
    uint64_t psoHash = 0;
    bool pipelineCacheHit = false;
    PipelineCreationStats creationStats;
    std::unique_ptr<Buffer> shaderBindingTable;
    VkStridedDeviceAddressRegionKHR rayGenerationRegion{}, missRegion{}, hitRegion{}, callableRegion{};
    ~RayTracingPipelineImpl();
};

struct GraphicsShaderObjectProgramImpl {
    DeviceImpl* device = nullptr;
    VkShaderEXT vertexShader = VK_NULL_HANDLE;
    VkShaderEXT fragmentShader = VK_NULL_HANDLE;
    bool usesBindlessHeap = false;
    ShaderObjectCacheStats cacheStats;
    std::string binaryCacheFilePath;
    ~GraphicsShaderObjectProgramImpl();
};

struct CaptureCommandPool {
    VkCommandPool pool = VK_NULL_HANDLE;
    uint32_t queueFamilyIndex = 0;
    std::vector<VkCommandBuffer> availableBuffers;
};

struct CommandPoolImpl {
    std::shared_ptr<CommandSubmissionRegistry> submissions = std::make_shared<CommandSubmissionRegistry>();
    DeviceImpl* device = nullptr;
    VkCommandPool pool = VK_NULL_HANDLE;
    uint32_t queueFamilyIndex = 0;
    VkQueueFlags queueFlags = 0;
    bool recycleForCapture = false;
    std::vector<VkCommandBuffer> availableBuffers;
    ~CommandPoolImpl();
};

struct CommandBufferImpl {
    void checkpoint(const char* name) const;

    SynchronizationStats synchronizationStats;
    std::shared_ptr<CommandSubmissionRegistry> submissions;
    DeviceImpl* device = nullptr;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    CommandPoolImpl* capturePool = nullptr;
    uint32_t queueFamilyIndex = 0;
    VkQueueFlags queueFlags = 0;
    VkPipelineLayout currentGraphicsPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout currentComputePipelineLayout = VK_NULL_HANDLE;
    VkPipeline currentComputePipeline = VK_NULL_HANDLE;
    VkShaderEXT currentComputeShaderObject = VK_NULL_HANDLE;
    RayTracingPipelineImpl* currentRayTracingPipeline = nullptr;
    BindlessHeapImpl* currentBindlessHeap = nullptr;
    bool currentGraphicsPipelineUsesBindlessHeap = false;
    bool currentComputePipelineUsesBindlessHeap = false;
    bool currentGraphicsShaderObjectUsesBindlessHeap = false;
    bool currentGraphicsShaderObjectBound = false;
    Viewport currentViewport;
    Rect currentScissor;
    bool hasCurrentViewport = false;
    bool hasCurrentScissor = false;
    std::vector<uint8_t> currentBindlessUserData;
};

struct SwapchainImpl {
    DeviceImpl* device = nullptr;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat vkFormat = VK_FORMAT_UNDEFINED;
    VkColorSpaceKHR vkColorSpace = VK_COLOR_SPACE_MAX_ENUM_KHR;
    Format format = Format::Unknown;
    DisplayOutputMode outputMode = DisplayOutputMode::SDR;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<std::unique_ptr<Texture>> textures;

    ~SwapchainImpl();
    Result<> initialize(const SwapchainDesc& desc);
    void wrapImages(const std::vector<VkImage>& images, TextureUsageBits usage);
};

struct BindlessHeapBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceAddress address = 0;
    VkDeviceSize size = 0;
    VkDeviceSize mappedOffset = 0;
    uint64_t allocationBytes = 0;
    bool deviceLocal = false;
};

struct BindlessHeapImpl {
    // Slot allocation does not touch descriptor bytes/dirty ranges. Keep the
    // three free lists independent of driver writes and of each other.
    struct alignas(64) SlotMutex { std::mutex mutex; };
    std::array<SlotMutex, 3> slotMutexes;
    std::mutex& slotMutex(BindlessHandleKind kind)
    {
        return slotMutexes[kind == BindlessHandleKind::Sampler ? 0 :
            (kind == BindlessHandleKind::SampledImage || kind == BindlessHandleKind::StorageImage) ? 1 : 2].mutex;
    }
    // Each write lock covers the complete descriptor write/dirty-range/flush
    // transaction. Binding reads immutable layout/addresses and needs no lock.
    std::mutex samplerMutex;
    std::mutex resourceMutex;
    DeviceImpl* device = nullptr;
    BindlessHeapDesc desc;
    DescriptorHeap heap;
    BindlessHeapBuffer samplerHeap;
    BindlessHeapBuffer resourceHeap;

    ~BindlessHeapImpl();
    Result<> initialize(DeviceImpl& owningDevice, const BindlessHeapDesc& heapDesc);
    Result<> createHeapBuffer(VkDeviceSize size, VkDeviceSize alignment, BindlessHeapBuffer& outBuffer);
    void destroyHeapBuffer(BindlessHeapBuffer& buffer);
    void flushSamplerDirty();
    void flushResourceDirty();
};

struct DeviceImpl {
    std::mutex sharedStateMutex;
    // Requests for the same binary serialize creation/export; unrelated keys
    // may compile concurrently. Files are also replaced atomically on disk.
    std::array<std::mutex, 16> shaderObjectCacheMutexes;
    std::unordered_map<const void*, std::shared_ptr<void>> sharedStates;
    DebugCallbackContext debugContext;
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VolkDeviceTable functions{};
    PFN_vkCmdSetCheckpointNV cmdSetCheckpoint = nullptr;
    VolkInstanceTable instanceFunctions{};
    vulkan::VulkanDeviceProperties physicalProperties;
    PFN_vkGetInstanceProcAddr getInstanceProcAddr = nullptr;
    VmaAllocator allocator = VK_NULL_HANDLE;
    std::array<VmaPool, VK_MAX_MEMORY_TYPES> materialImagePools{};
    std::shared_ptr<MemoryBudgetState> memoryBudgetState = std::make_shared<MemoryBudgetState>();
    bool memoryBudgetExtension = false;
    bool hdrMetadataExtension = false;
    VkPhysicalDeviceMemoryProperties memoryProperties{};
    mutable std::chrono::steady_clock::time_point lastBudgetRefresh{};
    mutable uint32_t budgetRefreshIndex = 0;
    DeviceMemoryBudget memoryBudgetLocked() const;
    bool admitMemoryLocked(uint32_t memoryType, uint64_t bytes, MemoryBudgetDomain domain);
    Result<> prepareBufferAllocationLocked(
        const VkBufferCreateInfo& info,
        VmaAllocationCreateInfo& allocationInfo,
        MemoryBudgetDomain domain);
    void trackMemoryLocked(MemoryBudgetDomain domain, uint64_t bytes, bool local, bool add);
    struct PendingSparseBind { std::shared_ptr<BufferImpl> buffer; uint64_t value; };
    std::mutex sparseBindsMutex;
    std::vector<PendingSparseBind> pendingSparseBinds;
    uint64_t sparseVirtualBytes = 0; // Protected by memoryBudgetState->mutex; not physical commitment.
    void collectSparseBinds();
    Result<> bindSparse(const std::shared_ptr<BufferImpl>& buffer, uint64_t bytes);
    DeviceCapabilities capabilities;
    vulkan::VulkanDeviceCapabilities vulkanCapabilities;
    PipelineCacheFileIdentity pipelineCacheFileIdentity;
    DescriptorHeapWriter descriptorHeapWriter;
    uint32_t graphicsFamily = 0;
    uint32_t computeFamily = 0;
    uint32_t copyFamily = UINT32_MAX;
    uint32_t copyQueueIndex = UINT32_MAX;
    uint32_t computeQueueIndex = 0;
    SDL_SharedObject* vulkanLoaderHandle = nullptr;
    bool sdlVulkanLoaded = false;
    bool validationEnabled = false;
    bool synchronizationValidationEnabled = false;
    bool debugUtilsEnabled = false;
    bool bindlessDescriptorHeapEnabled = false;
    bool shaderUntypedPointersEnabled = false;
    bool shaderFloat16Enabled = false;
    bool shaderInt16Enabled = false;
    bool shaderInt64Enabled = false;
    bool vulkanMemoryModelEnabled = false;
    bool vulkanMemoryModelDeviceScopeEnabled = false;
    bool pipelineExecutableStatistics = false;
    std::string pipelineExecutableDirectory;
    bool logPipelineKeys = false;
    bool pipelineBinaryEnabled = false;
    bool bufferDeviceAddressEnabled = false;
    bool rayTracingPipelineEnabled = false;
    bool streamlineInitialized = false;
    PFN_vkSetDebugUtilsObjectNameEXT setDebugUtilsObjectName = nullptr;
    PFN_vkCmdBeginDebugUtilsLabelEXT cmdBeginDebugUtilsLabel = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT cmdEndDebugUtilsLabel = nullptr;
    PFN_vkGetCalibratedTimestampsEXT getCalibratedTimestamps = nullptr;
    VkTimeDomainEXT calibrationHostDomain = VK_TIME_DOMAIN_DEVICE_EXT;
    std::vector<std::unique_ptr<Queue>> queues;
    std::mutex captureCommandPoolMutex;
    std::vector<CaptureCommandPool> captureCommandPools;

    ~DeviceImpl();
    void addQueue(
        VkQueue queue,
        uint32_t familyIndex,
        VkQueueFlags queueFlags,
        uint32_t timestampValidBits,
        QueueType type);
};

std::vector<uint32_t> queueFamiliesForAccess(const DeviceImpl& device, QueueAccessBits access);
vulkan::SyncSupport syncSupport(const DeviceImpl& device, VkQueueFlags queues);
bool validCommandRecording(const CommandBufferImpl* commandBuffer, bool recording, VkQueueFlags supportedQueues = 0);
bool queueCanAccessBuffer(const CommandBufferImpl& commands, const BufferDesc& buffer);
bool validCommandSlice(const CommandBufferImpl& commands, const BufferSlice& slice,
    BufferUsageBits usage, uint64_t minimumBytes = 1, uint64_t alignment = 1);
uint64_t rayTracingScratchAlignment(const DeviceImpl& device);
Result<BufferSlice> alignedBuildScratch(const CommandBufferImpl& commands,
    const BufferSlice& scratch, uint64_t alignment, uint64_t minimumBytes);
Result<> retainBufferSlices(CommandBuffer& commands, std::initializer_list<BufferSlice> slices);
Result<> uploadBufferSlice(const BufferSlice& slice, const void* data, uint64_t byteSize);
Result<> createCachedGraphicsPipelineImpl(PipelineCacheImpl& impl, const VkGraphicsPipelineCreateInfo& info,
    uint64_t stateHash, VkPipeline& pipeline);

} // namespace metallic::render::detail
