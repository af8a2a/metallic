#include "VulkanRHIInternal.h"

namespace metallic::render {

using namespace detail;
using vulkan::VulkanSyncScope;
using vulkan::resultFromVk;
using vulkan::imageLayout;
using vulkan::toVkPipelineStages;
using vulkan::scopeInfo;

namespace detail {

VkAccelerationStructureTypeKHR toVkAccelerationStructureType(RayTracingAccelerationStructureType type)
{
    return type == RayTracingAccelerationStructureType::BottomLevel
        ? VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR
        : VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
}

VkBuildAccelerationStructureFlagsKHR toVkAccelerationStructureBuildFlags(
    RayTracingAccelerationStructureBuildFlags flags)
{
    VkBuildAccelerationStructureFlagsKHR result = 0;
    if (hasFlag(flags, RayTracingAccelerationStructureBuildFlags::PreferFastTrace)) {
        result |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    }
    if (hasFlag(flags, RayTracingAccelerationStructureBuildFlags::PreferFastBuild)) {
        result |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    }
    if (hasFlag(flags, RayTracingAccelerationStructureBuildFlags::AllowUpdate)) {
        result |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    }
    if (hasFlag(flags, RayTracingAccelerationStructureBuildFlags::AllowCompaction)) {
        result |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    }
#ifdef VK_KHR_ray_tracing_position_fetch
    if (hasFlag(flags, RayTracingAccelerationStructureBuildFlags::AllowDataAccess)) {
        result |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR;
    }
#endif
    return result;
}

VkIndexType toVkTriangleIndexType(RayTracingTriangleIndexType type)
{
    switch (type) {
    case RayTracingTriangleIndexType::None:
        return VK_INDEX_TYPE_NONE_KHR;
    case RayTracingTriangleIndexType::UInt16:
        return VK_INDEX_TYPE_UINT16;
    case RayTracingTriangleIndexType::UInt32:
        return VK_INDEX_TYPE_UINT32;
    }
    return VK_INDEX_TYPE_MAX_ENUM;
}

uint64_t triangleIndexByteSize(RayTracingTriangleIndexType type)
{
    switch (type) {
    case RayTracingTriangleIndexType::None:
        return 0;
    case RayTracingTriangleIndexType::UInt16:
        return 2;
    case RayTracingTriangleIndexType::UInt32:
        return 4;
    }
    return UINT64_MAX;
}

uint32_t triangleVertexComponentBytes(Format format)
{
    switch (format) {
    case Format::RG8Unorm:
    case Format::RG8Snorm:
    case Format::RGBA8Unorm:
    case Format::RGBA8Snorm:
        return 1;
    case Format::RG16Unorm:
    case Format::RG16Snorm:
    case Format::RG16Sfloat:
    case Format::RGBA16Unorm:
    case Format::RGBA16Snorm:
    case Format::RGBA16Sfloat:
        return 2;
    default:
        return 4;
    }
}

VkBuildAccelerationStructureFlagsKHR triangleBlasBuildFlags(
    const DeviceCapabilities& caps,
    RayTracingAccelerationStructureBuildFlags flags)
{
    VkBuildAccelerationStructureFlagsKHR result = toVkAccelerationStructureBuildFlags(flags);
#ifdef VK_KHR_ray_tracing_position_fetch
    if (caps.rayTracingPositionFetch) {
        result |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR;
    }
#else
    (void)caps;
#endif
    return result;
}

VkGeometryInstanceFlagsKHR toVkInstanceFlags(RayTracingInstanceFlags flags)
{
    VkGeometryInstanceFlagsKHR result = 0;
    if (hasFlag(flags, RayTracingInstanceFlags::TriangleFacingCullDisable)) {
        result |= VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    }
    if (hasFlag(flags, RayTracingInstanceFlags::TriangleFrontCounterClockwise)) {
        result |= VK_GEOMETRY_INSTANCE_TRIANGLE_FRONT_COUNTERCLOCKWISE_BIT_KHR;
    }
    if (hasFlag(flags, RayTracingInstanceFlags::ForceOpaque)) {
        result |= VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR;
    }
    if (hasFlag(flags, RayTracingInstanceFlags::ForceNonOpaque)) {
        result |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
    }
    return result;
}

#ifdef VK_NV_cluster_acceleration_structure
Result<VkClusterAccelerationStructureOpTypeNV> toVkClusterTriangleOperation(
    ClusterAccelerationStructureTriangleOperation operation)
{
    switch (operation) {
    case ClusterAccelerationStructureTriangleOperation::Build:
        return VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV;
    case ClusterAccelerationStructureTriangleOperation::BuildTemplate:
        return VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_TEMPLATE_NV;
    case ClusterAccelerationStructureTriangleOperation::InstantiateTemplate:
        return VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_INSTANTIATE_TRIANGLE_CLUSTER_NV;
    }
    return makeError(Error::InvalidArgument);
}

bool validClusterTriangleBuildFlags(RayTracingAccelerationStructureBuildFlags flags)
{
    const auto baseFlags = static_cast<RayTracingAccelerationStructureBuildFlags>(
        static_cast<uint8_t>(flags) &
        ~static_cast<uint8_t>(RayTracingAccelerationStructureBuildFlags::AllowDataAccess));
    return baseFlags == RayTracingAccelerationStructureBuildFlags::None ||
        baseFlags == RayTracingAccelerationStructureBuildFlags::PreferFastTrace ||
        baseFlags == RayTracingAccelerationStructureBuildFlags::PreferFastBuild;
}

VkBuildAccelerationStructureFlagsKHR clusterBuildFlags(
    const DeviceCapabilities& caps,
    RayTracingAccelerationStructureBuildFlags flags)
{
    VkBuildAccelerationStructureFlagsKHR result = toVkAccelerationStructureBuildFlags(flags);
#ifdef VK_KHR_ray_tracing_position_fetch
    if (caps.rayTracingPositionFetch) {
        result |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR;
    }
#else
    (void)caps;
#endif
    return result;
}

VkClusterAccelerationStructureTypeNV toVkClusterObjectType(ClusterAccelerationStructureObjectType type)
{
    return type == ClusterAccelerationStructureObjectType::BottomLevel
        ? VK_CLUSTER_ACCELERATION_STRUCTURE_TYPE_CLUSTERS_BOTTOM_LEVEL_NV
        : VK_CLUSTER_ACCELERATION_STRUCTURE_TYPE_TRIANGLE_CLUSTER_NV;
}

VkClusterAccelerationStructureIndexFormatFlagBitsNV toVkClusterIndexFormat(
    ClusterAccelerationStructureIndexFormat format)
{
    switch (format) {
    case ClusterAccelerationStructureIndexFormat::Uint8:
        return VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_8BIT_NV;
    case ClusterAccelerationStructureIndexFormat::Uint16:
        return VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_16BIT_NV;
    case ClusterAccelerationStructureIndexFormat::Uint32:
        return VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_32BIT_NV;
    }
    return VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_8BIT_NV;
}

uint64_t clusterIndexByteSize(ClusterAccelerationStructureIndexFormat format)
{
    switch (format) {
    case ClusterAccelerationStructureIndexFormat::Uint8:
        return 1;
    case ClusterAccelerationStructureIndexFormat::Uint16:
        return 2;
    case ClusterAccelerationStructureIndexFormat::Uint32:
        return 4;
    }
    return 0;
}
#endif

RayTracingAccelerationStructureCompactionQueryPoolImpl::~RayTracingAccelerationStructureCompactionQueryPoolImpl()
{
    if (queryPool != VK_NULL_HANDLE) {

        device->functions.vkDestroyQueryPool(device->device, queryPool, nullptr);
        queryPool = VK_NULL_HANDLE;
    }
}


RayTracingAccelerationStructureImpl::~RayTracingAccelerationStructureImpl()
{
    if (device != nullptr && accelerationStructure != VK_NULL_HANDLE) {

        device->functions.vkDestroyAccelerationStructureKHR(device->device, accelerationStructure, nullptr);
        accelerationStructure = VK_NULL_HANDLE;
    }
}


} // namespace detail

METALLIC_RHI_HANDLE_DEFINITIONS(RayTracingAccelerationStructureCompactionQueryPool)

const RayTracingAccelerationStructureCompactionQueryPoolDesc&
RayTracingAccelerationStructureCompactionQueryPool::desc() const
{
    static const RayTracingAccelerationStructureCompactionQueryPoolDesc kEmptyDesc;
    return impl_ != nullptr ? impl_->desc : kEmptyDesc;
}

Result<> RayTracingAccelerationStructureCompactionQueryPool::readResults(
    uint32_t firstQuery,
    std::span<uint64_t> outCompactedSizes) const
{
    if (impl_ == nullptr ||
        outCompactedSizes.size() > UINT32_MAX ||
        outCompactedSizes.size() == 0 ||
        firstQuery >= impl_->desc.queryCount ||
        outCompactedSizes.size() > impl_->desc.queryCount - firstQuery) {
        return makeError(Error::InvalidArgument);
    }

    return resultFromVk(impl_->device->functions.vkGetQueryPoolResults(
        impl_->device->device,
        impl_->queryPool,
        firstQuery,
        static_cast<uint32_t>(outCompactedSizes.size()),
        static_cast<size_t>(outCompactedSizes.size()) * sizeof(uint64_t),
        outCompactedSizes.data(),
        sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT));
}


std::shared_ptr<void> RayTracingAccelerationStructure::retainAllocation() const
{
    return impl_;
}

const void* RayTracingAccelerationStructure::deviceIdentity() const
{
    return impl_ ? impl_->device : nullptr;
}


METALLIC_RHI_HANDLE_DEFINITIONS(RayTracingAccelerationStructure)


const RayTracingAccelerationStructureDesc& RayTracingAccelerationStructure::desc() const
{
    static const RayTracingAccelerationStructureDesc emptyDesc;
    return impl_ != nullptr ? impl_->desc : emptyDesc;
}

ResourceMemoryInfo RayTracingAccelerationStructure::memoryInfo() const
{
    return impl_ && impl_->storage ? impl_->storage->memoryInfo() : ResourceMemoryInfo{};
}

bool RayTracingAccelerationStructure::valid() const
{
    if (impl_ && impl_->desc.topLevelBackend == RayTracingTopLevelBackend::Partitioned) {
        return impl_->desc.type == RayTracingAccelerationStructureType::TopLevel &&
            impl_->partitioned && impl_->storage && impl_->address != 0;
    }
    return impl_ != nullptr &&
        (impl_->accelerationStructure != VK_NULL_HANDLE && impl_->address != 0);
}

uint64_t RayTracingAccelerationStructure::deviceAddress() const
{
    return valid() ? impl_->address : 0;
}


Result<> CommandBuffer::resetRayTracingAccelerationStructureCompactionQueries(
    RayTracingAccelerationStructureCompactionQueryPool& queryPool,
    uint32_t firstQuery,
    uint32_t queryCount)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_COMPUTE_BIT) ||
        queryPool.impl_ == nullptr ||
        impl_->device != queryPool.impl_->device ||
        queryCount == 0 ||
        firstQuery >= queryPool.impl_->desc.queryCount ||
        queryCount > queryPool.impl_->desc.queryCount - firstQuery) {
        return makeError(Error::InvalidArgument);
    }
    if (!impl_->device->capabilities.rayTracingAccelerationStructure ||
        !impl_->device->capabilities.rayTracingAccelerationStructure) {
        return makeError(Error::Unsupported);
    }

    impl_->device->functions.vkCmdResetQueryPool(
        impl_->commandBuffer,
        queryPool.impl_->queryPool,
        firstQuery,
        queryCount);
    return {};
}

Result<> CommandBuffer::writeRayTracingAccelerationStructureCompactedSize(
    RayTracingAccelerationStructureCompactionQueryPool& queryPool,
    uint32_t queryIndex,
    RayTracingAccelerationStructure& accelerationStructure)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_COMPUTE_BIT) ||
        queryPool.impl_ == nullptr ||
        impl_->device != queryPool.impl_->device ||
        queryIndex >= queryPool.impl_->desc.queryCount ||
        accelerationStructure.impl_ == nullptr ||
        accelerationStructure.impl_->device != impl_->device ||
        !accelerationStructure.valid() ||
        accelerationStructure.impl_->accelerationStructure == VK_NULL_HANDLE ||
        !hasFlag(
            accelerationStructure.impl_->desc.buildFlags,
            RayTracingAccelerationStructureBuildFlags::AllowCompaction)) {
        return makeError(Error::InvalidArgument);
    }
    if (!impl_->device->capabilities.rayTracingAccelerationStructure ||
        !impl_->device->capabilities.rayTracingAccelerationStructure) {
        return makeError(Error::Unsupported);
    }

    const auto retained = retainResource(accelerationStructure.retainAllocation());
    if (!retained) { return retained; }

    const VkMemoryBarrier2 barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
    };
    const VkDependencyInfo dependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &barrier,
    };
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, dependency);

    const VkAccelerationStructureKHR nativeAccelerationStructure =
        accelerationStructure.impl_->accelerationStructure;
    impl_->checkpoint("Query compacted AS size");
    impl_->device->functions.vkCmdWriteAccelerationStructuresPropertiesKHR(
        impl_->commandBuffer,
        1,
        &nativeAccelerationStructure,
        VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
        queryPool.impl_->queryPool,
        queryIndex);
    return {};
}


Result<> CommandBuffer::traceRays(uint32_t width, uint32_t height, uint32_t depth)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_COMPUTE_BIT) ||
        !impl_->device->capabilities.rayTracingPipeline || !impl_->currentRayTracingPipeline ||
        !impl_->device->functions.vkCmdTraceRaysKHR) {
        return makeError(Error::InvalidArgument);
    }
    if (!width || !height || !depth) { return {}; }
    const auto& limits = impl_->device->physicalProperties.core.limits;
    const auto& properties = impl_->device->physicalProperties.rayTracingPipeline;
    const uint64_t plane = uint64_t(width) * height;
    if (plane > properties.maxRayDispatchInvocationCount ||
        depth > properties.maxRayDispatchInvocationCount / plane ||
        uint64_t(width) > uint64_t(limits.maxComputeWorkGroupCount[0]) * limits.maxComputeWorkGroupSize[0] ||
        uint64_t(height) > uint64_t(limits.maxComputeWorkGroupCount[1]) * limits.maxComputeWorkGroupSize[1] ||
        uint64_t(depth) > uint64_t(limits.maxComputeWorkGroupCount[2]) * limits.maxComputeWorkGroupSize[2]) {
        return makeError(Error::InvalidArgument);
    }
    const auto& pipeline = *impl_->currentRayTracingPipeline;
    if (pipeline.usesBindlessHeap && !impl_->currentBindlessHeap) { return makeError(Error::InvalidArgument); }
    impl_->checkpoint("Trace rays");
    impl_->device->functions.vkCmdTraceRaysKHR(impl_->commandBuffer,
        &pipeline.rayGenerationRegion, &pipeline.missRegion, &pipeline.hitRegion, &pipeline.callableRegion,
        width, height, depth);
    observeRHICommand(RHICommandEvent::TraceRays, this);
    return {};
}


Result<> CommandBuffer::buildRayTracingAccelerationStructure(
    const RayTracingAccelerationStructureBuildDesc& desc)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_COMPUTE_BIT) ||
        desc.destination == nullptr ||
        desc.destination->impl_ == nullptr || !desc.destination->valid() ||
        desc.destination->impl_->device != impl_->device ||
        desc.destination->desc().topLevelBackend != RayTracingTopLevelBackend::Standard ||
        !validCommandSlice(*impl_, desc.scratchBuffer, BufferUsageBits::Storage)) {
        return makeError(Error::InvalidArgument);
    }
    if (!impl_->device->capabilities.rayTracingAccelerationStructure) {
        return makeError(Error::Unsupported);
    }
    const auto queueCanAccess = [&](const Buffer& buffer) {
        const auto families = detail::queueFamiliesForAccess(*impl_->device, buffer.desc().queueAccess);
        return std::find(families.begin(), families.end(), impl_->queueFamilyIndex) != families.end();
    };
    if (!queueCanAccess(*desc.destination->impl_->storage)) {
        return makeError(Error::InvalidArgument);
    }

    const RayTracingAccelerationStructureDesc& destinationDesc =
        desc.destination->impl_->desc;
    if (hasFlag(destinationDesc.buildFlags, RayTracingAccelerationStructureBuildFlags::AllowDataAccess)) {
        if (destinationDesc.type == RayTracingAccelerationStructureType::TopLevel) {
            return makeError(Error::InvalidArgument);
        }
        if (!impl_->device->capabilities.rayTracingPositionFetch) {
            return makeError(Error::Unsupported);
        }
    }
    if (desc.mode == RayTracingAccelerationStructureBuildMode::Update) {
        if (!hasFlag(
                destinationDesc.buildFlags,
                RayTracingAccelerationStructureBuildFlags::AllowUpdate) ||
            desc.source == nullptr || desc.source->impl_ == nullptr ||
            !desc.source->valid() || desc.source->impl_->device != impl_->device ||
            desc.source->desc().topLevelBackend != RayTracingTopLevelBackend::Standard ||
            desc.source->impl_->desc.type != destinationDesc.type ||
            !queueCanAccess(*desc.source->impl_->storage)) {
            return makeError(Error::InvalidArgument);
        }
    } else if (desc.source != nullptr) {
        return makeError(Error::InvalidArgument);
    }

    std::vector<VkAccelerationStructureGeometryKHR> geometries;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
#ifdef VK_NV_ray_tracing_linear_swept_spheres
    VkAccelerationStructureGeometryLinearSweptSpheresDataNV lssGeometry{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_LINEAR_SWEPT_SPHERES_DATA_NV,
    };
#endif
    if (destinationDesc.type == RayTracingAccelerationStructureType::TopLevel) {
        if (!desc.instanceCount || !validCommandSlice(*impl_, desc.instanceBuffer,
                BufferUsageBits::AccelerationStructureBuildInput, uint64_t(desc.instanceCount) * sizeof(VkAccelerationStructureInstanceKHR), 16)) {
            return makeError(Error::InvalidArgument);
        }
        const VkDeviceAddress instanceAddress = desc.instanceBuffer.deviceAddress();
        VkAccelerationStructureGeometryInstancesDataKHR instances{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
            .arrayOfPointers = VK_FALSE,
            .data = {.deviceAddress = instanceAddress},
        };
        VkAccelerationStructureGeometryKHR geometry{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        };
        geometry.geometry.instances = instances;
        geometries.push_back(geometry);
        ranges.push_back(VkAccelerationStructureBuildRangeInfoKHR{
            .primitiveCount = desc.instanceCount,
        });
    } else if (destinationDesc.type == RayTracingAccelerationStructureType::BottomLevel) {
        if (!desc.primitiveCount) { return makeError(Error::InvalidArgument); }
        VkAccelerationStructureGeometryKHR geometry{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .flags = desc.geometryOpaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0u,
        };
        if (desc.bottomLevelGeometryKind == RayTracingBottomLevelGeometryKind::Aabbs) {
            if (desc.aabbStride < sizeof(VkAabbPositionsKHR) || (desc.aabbStride % 8u) != 0u ||
                !validCommandSlice(*impl_, desc.aabbBuffer, BufferUsageBits::AccelerationStructureBuildInput,
                    uint64_t(desc.primitiveCount) * desc.aabbStride, 8)) {
                return makeError(Error::InvalidArgument);
            }
            geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
            geometry.geometry.aabbs = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
                .data = {.deviceAddress = desc.aabbBuffer.deviceAddress()},
                .stride = desc.aabbStride,
            };
        } else if (desc.bottomLevelGeometryKind == RayTracingBottomLevelGeometryKind::LinearSweptSpheres) {
            if (!impl_->device->capabilities.rayTracingLinearSweptSpheres) {
                return makeError(Error::Unsupported);
            }
#ifdef VK_NV_ray_tracing_linear_swept_spheres
            if (desc.lssVertexStride < 16u || desc.lssRadiusOffset + sizeof(float) > desc.lssVertexStride ||
                !validCommandSlice(*impl_, desc.lssVertexBuffer, BufferUsageBits::AccelerationStructureBuildInput,
                    uint64_t(desc.primitiveCount) * 2ull * desc.lssVertexStride, 16)) {
                return makeError(Error::InvalidArgument);
            }
            const VkDeviceAddress baseAddress = desc.lssVertexBuffer.deviceAddress();
            lssGeometry.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            lssGeometry.vertexData = {.deviceAddress = baseAddress};
            lssGeometry.vertexStride = desc.lssVertexStride;
            lssGeometry.radiusFormat = VK_FORMAT_R32_SFLOAT;
            lssGeometry.radiusData = {.deviceAddress = baseAddress + desc.lssRadiusOffset};
            lssGeometry.radiusStride = desc.lssVertexStride;
            lssGeometry.indexType = VK_INDEX_TYPE_NONE_KHR;
            lssGeometry.indexData = {.deviceAddress = 0};
            lssGeometry.indexStride = 0;
            lssGeometry.indexingMode = VK_RAY_TRACING_LSS_INDEXING_MODE_LIST_NV;
            lssGeometry.endCapsMode = desc.lssChainedEndCaps
                ? VK_RAY_TRACING_LSS_PRIMITIVE_END_CAPS_MODE_CHAINED_NV
                : VK_RAY_TRACING_LSS_PRIMITIVE_END_CAPS_MODE_NONE_NV;
            geometry.pNext = &lssGeometry;
            geometry.geometryType = VK_GEOMETRY_TYPE_LINEAR_SWEPT_SPHERES_NV;
#else
            return makeError(Error::Unsupported);
#endif
        } else if (desc.bottomLevelGeometryKind == RayTracingBottomLevelGeometryKind::Triangles) {
            const VkFormat vkVertexFormat = toVkFormat(desc.triangleVertexFormat);
            const auto vertexInfo = formatInfo(desc.triangleVertexFormat);
            if (vkVertexFormat == VK_FORMAT_UNDEFINED || !vertexInfo.bytesPerBlock || vertexInfo.blockExtent != 1) {
                return makeError(Error::InvalidArgument);
            }
            VkFormatProperties vertexFormatProperties{};
            impl_->device->instanceFunctions.vkGetPhysicalDeviceFormatProperties(
                impl_->device->physicalDevice, vkVertexFormat, &vertexFormatProperties);
            if (!(vertexFormatProperties.bufferFeatures & VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR)) {
                return makeError(Error::InvalidArgument);
            }
            const uint32_t componentBytes = triangleVertexComponentBytes(desc.triangleVertexFormat);
            if (desc.triangleVertexStride < vertexInfo.bytesPerBlock ||
                (desc.triangleVertexStride % componentBytes) != 0u) {
                return makeError(Error::InvalidArgument);
            }
            const VkIndexType vkIndexType = toVkTriangleIndexType(desc.triangleIndexType);
            const uint64_t indexElementBytes = triangleIndexByteSize(desc.triangleIndexType);
            if (vkIndexType == VK_INDEX_TYPE_MAX_ENUM || indexElementBytes == UINT64_MAX) {
                return makeError(Error::InvalidArgument);
            }
            uint32_t maxVertex = desc.triangleMaxVertex;
            if (desc.triangleIndexType == RayTracingTriangleIndexType::None) {
                if (desc.triangleIndexBuffer.valid()) {
                    return makeError(Error::InvalidArgument);
                }
                if (maxVertex == 0u) {
                    const uint64_t impliedVerts = uint64_t(desc.primitiveCount) * 3ull;
                    if (impliedVerts == 0ull || impliedVerts - 1ull > UINT32_MAX) {
                        return makeError(Error::InvalidArgument);
                    }
                    maxVertex = static_cast<uint32_t>(impliedVerts - 1ull);
                }
            } else {
                const uint64_t requiredIndexBytes = uint64_t(desc.primitiveCount) * 3ull * indexElementBytes;
                if (!validCommandSlice(*impl_, desc.triangleIndexBuffer,
                        BufferUsageBits::AccelerationStructureBuildInput, requiredIndexBytes, indexElementBytes)) {
                    return makeError(Error::InvalidArgument);
                }
            }
            const uint64_t highestVertex = uint64_t(desc.triangleFirstVertex) + uint64_t(maxVertex);
            if (highestVertex > (UINT64_MAX - vertexInfo.bytesPerBlock) / uint64_t(desc.triangleVertexStride)) {
                return makeError(Error::InvalidArgument);
            }
            const uint64_t requiredVertexBytes =
                highestVertex * uint64_t(desc.triangleVertexStride) + vertexInfo.bytesPerBlock;
            if (!validCommandSlice(*impl_, desc.triangleVertexBuffer,
                    BufferUsageBits::AccelerationStructureBuildInput, requiredVertexBytes, componentBytes)) {
                return makeError(Error::InvalidArgument);
            }
            VkDeviceAddress transformAddress = 0;
            if (desc.triangleTransformBuffer.valid()) {
                if (!validCommandSlice(*impl_, desc.triangleTransformBuffer,
                        BufferUsageBits::AccelerationStructureBuildInput, sizeof(VkTransformMatrixKHR), 16)) {
                    return makeError(Error::InvalidArgument);
                }
                transformAddress = desc.triangleTransformBuffer.deviceAddress();
            }
            geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            geometry.geometry.triangles = VkAccelerationStructureGeometryTrianglesDataKHR{
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                .vertexFormat = vkVertexFormat,
                .vertexData = {.deviceAddress = desc.triangleVertexBuffer.deviceAddress()},
                .vertexStride = desc.triangleVertexStride,
                .maxVertex = maxVertex,
                .indexType = vkIndexType,
                .indexData = {.deviceAddress = desc.triangleIndexType != RayTracingTriangleIndexType::None
                    ? desc.triangleIndexBuffer.deviceAddress() : 0ull},
                .transformData = {.deviceAddress = transformAddress},
            };
        } else {
            return makeError(Error::InvalidArgument);
        }
        geometries.push_back(geometry);
        ranges.push_back(VkAccelerationStructureBuildRangeInfoKHR{
            .primitiveCount = desc.primitiveCount,
            .firstVertex = desc.bottomLevelGeometryKind == RayTracingBottomLevelGeometryKind::Triangles
                ? desc.triangleFirstVertex : 0u,
        });
    } else {
        return makeError(Error::InvalidArgument);
    }
    const uint64_t scratchAlignment = rayTracingScratchAlignment(*impl_->device);
    auto scratch = alignedBuildScratch(*impl_, desc.scratchBuffer, scratchAlignment, 1);
    if (!scratch) { return makeError(scratch.error()); }
    const VkDeviceAddress scratchAddress = scratch->deviceAddress();

    const auto retainBuildResources = [&]() -> Result<> {
        auto result = retainResource(desc.destination->retainAllocation());
        if (result) { result = retainResource(desc.scratchBuffer.retainAllocation()); }
        if (result && desc.source) { result = retainResource(desc.source->retainAllocation()); }
        if (result && desc.instanceBuffer.valid()) { result = retainResource(desc.instanceBuffer.retainAllocation()); }
        if (result && desc.aabbBuffer.valid()) { result = retainResource(desc.aabbBuffer.retainAllocation()); }
        if (result && desc.lssVertexBuffer.valid()) { result = retainResource(desc.lssVertexBuffer.retainAllocation()); }
        if (result && desc.triangleVertexBuffer.valid()) { result = retainResource(desc.triangleVertexBuffer.retainAllocation()); }
        if (result && desc.triangleIndexBuffer.valid()) { result = retainResource(desc.triangleIndexBuffer.retainAllocation()); }
        if (result && desc.triangleTransformBuffer.valid()) { result = retainResource(desc.triangleTransformBuffer.retainAllocation()); }
        return result;
    };

    const VkBuildAccelerationStructureFlagsKHR vkBuildFlags =
        (destinationDesc.type == RayTracingAccelerationStructureType::BottomLevel &&
         desc.bottomLevelGeometryKind == RayTracingBottomLevelGeometryKind::Triangles)
            ? triangleBlasBuildFlags(impl_->device->capabilities, destinationDesc.buildFlags)
            : toVkAccelerationStructureBuildFlags(destinationDesc.buildFlags);

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = toVkAccelerationStructureType(destinationDesc.type),
        .flags = vkBuildFlags,
        .mode = desc.mode == RayTracingAccelerationStructureBuildMode::Update
            ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
            : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .srcAccelerationStructure = desc.source != nullptr
            ? desc.source->impl_->accelerationStructure
            : VK_NULL_HANDLE,
        .dstAccelerationStructure = desc.destination->impl_->accelerationStructure,
        .geometryCount = static_cast<uint32_t>(geometries.size()),
        .pGeometries = geometries.data(),
        .scratchData = {.deviceAddress = scratchAddress},
    };
    std::vector<uint32_t> primitiveCounts;
    primitiveCounts.reserve(ranges.size());
    for (const VkAccelerationStructureBuildRangeInfoKHR& range : ranges) {
        primitiveCounts.push_back(range.primitiveCount);
    }
    VkAccelerationStructureBuildSizesInfoKHR sizes{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
    };
    impl_->device->functions.vkGetAccelerationStructureBuildSizesKHR(
        impl_->device->device,
        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &buildInfo,
        primitiveCounts.data(),
        &sizes);
    const uint64_t requiredScratchSize =
        desc.mode == RayTracingAccelerationStructureBuildMode::Update
        ? sizes.updateScratchSize
        : sizes.buildScratchSize;
    if (requiredScratchSize == 0 ||
        requiredScratchSize > scratch->size() ||
        sizes.accelerationStructureSize > destinationDesc.size) {
        return makeError(Error::InvalidArgument);
    }

    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> rangePointers;
    rangePointers.reserve(ranges.size());
    for (const VkAccelerationStructureBuildRangeInfoKHR& range : ranges) {
        rangePointers.push_back(&range);
    }
    const auto retained = retainBuildResources();
    if (!retained) { return retained; }
    const bool update = buildInfo.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
    impl_->checkpoint(buildInfo.type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
        ? (update ? "Update TLAS" : "Build TLAS") : (update ? "Update BLAS" : "Build BLAS"));
    impl_->device->functions.vkCmdBuildAccelerationStructuresKHR(
        impl_->commandBuffer,
        1,
        &buildInfo,
        rangePointers.data());

    if (desc.graphManagedSynchronization) { return {}; }

    const VkMemoryBarrier2 barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
            (impl_->device->capabilities.rayQuery ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : 0) |
            (impl_->device->capabilities.rayTracingPipeline ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0),
        .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
            ((impl_->device->capabilities.rayQuery || impl_->device->capabilities.rayTracingPipeline) ? VK_ACCESS_2_SHADER_READ_BIT : 0),
    };
    const VkDependencyInfo dependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &barrier,
    };
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, dependency);
    return {};
}

Result<> CommandBuffer::compactRayTracingAccelerationStructure(
    RayTracingAccelerationStructure& source,
    RayTracingAccelerationStructure& destination)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_COMPUTE_BIT) ||
        source.impl_ == nullptr || destination.impl_ == nullptr ||
        source.impl_.get() == destination.impl_.get() ||
        source.impl_->device != impl_->device || destination.impl_->device != impl_->device ||
        !source.valid() || !destination.valid() ||
        source.impl_->accelerationStructure == VK_NULL_HANDLE ||
        destination.impl_->accelerationStructure == VK_NULL_HANDLE ||
        source.impl_->desc.type != destination.impl_->desc.type ||
        source.impl_->desc.buildFlags != destination.impl_->desc.buildFlags ||
        !hasFlag(
            source.impl_->desc.buildFlags,
            RayTracingAccelerationStructureBuildFlags::AllowCompaction)) {
        return makeError(Error::InvalidArgument);
    }
    if (!impl_->device->capabilities.rayTracingAccelerationStructure) {
        return makeError(Error::Unsupported);
    }

    auto retained = retainResource(source.retainAllocation());
    if (retained) { retained = retainResource(destination.retainAllocation()); }
    if (!retained) { return retained; }

    const VkMemoryBarrier2 beforeCopyBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
    };
    const VkDependencyInfo beforeCopyDependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &beforeCopyBarrier,
    };
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, beforeCopyDependency);

    const VkCopyAccelerationStructureInfoKHR copyInfo{
        .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
        .src = source.impl_->accelerationStructure,
        .dst = destination.impl_->accelerationStructure,
        .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR,
    };
    impl_->checkpoint("Compact acceleration structure");
    impl_->device->functions.vkCmdCopyAccelerationStructureKHR(impl_->commandBuffer, &copyInfo);

    const VkMemoryBarrier2 afterCopyBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
            (impl_->device->capabilities.rayQuery ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : 0) |
            (impl_->device->capabilities.rayTracingPipeline ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0),
        .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
            ((impl_->device->capabilities.rayQuery || impl_->device->capabilities.rayTracingPipeline) ? VK_ACCESS_2_SHADER_READ_BIT : 0),
    };
    const VkDependencyInfo afterCopyDependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &afterCopyBarrier,
    };
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, afterCopyDependency);
    return {};
}

Result<> CommandBuffer::buildClusterAccelerationStructureTriangles(
    const ClusterAccelerationStructureTriangleBuildDesc& desc)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_COMPUTE_BIT)) {
        return makeError(Error::InvalidArgument);
    }
#ifndef VK_NV_cluster_acceleration_structure
    (void)desc;
    return makeError(Error::Unsupported);
#else
    if (!impl_->device->capabilities.clusterAccelerationStructure ||
        impl_->device->functions.vkCmdBuildClusterAccelerationStructureIndirectNV == nullptr) {
        return makeError(Error::Unsupported);
    }
    if (desc.clusters.empty() || desc.clusters.size() > UINT32_MAX ||
        !desc.maxClusterTriangleCount || !desc.maxClusterVertexCount ||
        !desc.maxClusterUniqueGeometryCount || desc.vertexFormat == Format::Unknown) {
        return makeError(Error::InvalidArgument);
    }
    const uint64_t buildInfoBytes = uint64_t(desc.clusters.size()) *
        sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV);
    const uint64_t destinationAddressBytes = uint64_t(desc.clusters.size()) * sizeof(uint64_t);
    if (!validCommandSlice(*impl_, desc.buildInfoBuffer, BufferUsageBits::AccelerationStructureBuildInput, buildInfoBytes, 8) ||
        !validCommandSlice(*impl_, desc.destinationAddressBuffer, BufferUsageBits::AccelerationStructureStorage, destinationAddressBytes, 8) ||
        (desc.destinationSizeBuffer.valid() && !validCommandSlice(*impl_, desc.destinationSizeBuffer,
            BufferUsageBits::AccelerationStructureStorage, uint64_t(desc.clusters.size()) * sizeof(uint32_t), 4))) {
        return makeError(Error::InvalidArgument);
    }
    const auto& limits = impl_->device->physicalProperties.cluster;
    const auto vertexInfo = formatInfo(desc.vertexFormat);
    if (!vertexInfo.bytesPerBlock || vertexInfo.blockExtent != 1) { return makeError(Error::InvalidArgument); }

    std::vector<VkClusterAccelerationStructureBuildTriangleClusterInfoNV> buildInfos(
        desc.clusters.size());
    std::vector<uint64_t> destinationAddresses(desc.clusters.size());
    uint64_t totalTriangleCount = 0;
    uint64_t totalVertexCount = 0;
    for (uint32_t index = 0; index < desc.clusters.size(); ++index) {
        const ClusterAccelerationStructureTriangleBuildInfo& source = desc.clusters[index];
        if (source.triangleCount == 0 ||
            source.vertexCount == 0 ||
            source.triangleCount > desc.maxClusterTriangleCount ||
            source.vertexCount > desc.maxClusterVertexCount ||
            source.triangleCount > 0x1ffu ||
            source.vertexCount > 0x1ffu ||
            source.positionTruncateBitCount > 0x3fu ||
            source.geometryIndex > desc.maxGeometryIndexValue ||
            source.geometryIndex > 0xffffffu ||
            source.indexBufferStride == 0 ||
            source.vertexBufferStride < vertexInfo.bytesPerBlock) {
            return makeError(Error::InvalidArgument);
        }
        const uint64_t indexElementSize = clusterIndexByteSize(source.indexFormat);
        const uint64_t indexCount = uint64_t(source.triangleCount) * 3u;
        const uint64_t requiredIndexBytes = (indexCount - 1u) * source.indexBufferStride + indexElementSize;
        const uint64_t requiredVertexBytes = uint64_t(source.vertexCount - 1u) * source.vertexBufferStride + vertexInfo.bytesPerBlock;
        if (!indexElementSize || source.indexBufferStride < indexElementSize ||
            !validCommandSlice(*impl_, source.indexBuffer, BufferUsageBits::AccelerationStructureBuildInput, requiredIndexBytes, indexElementSize) ||
            !validCommandSlice(*impl_, source.vertexBuffer, BufferUsageBits::AccelerationStructureBuildInput, requiredVertexBytes) ||
            !validCommandSlice(*impl_, source.destinationBuffer, BufferUsageBits::AccelerationStructureStorage, 1, limits.clusterByteAlignment)) {
            return makeError(Error::InvalidArgument);
        }

        VkClusterAccelerationStructureBuildTriangleClusterInfoNV& buildInfo = buildInfos[index];
        buildInfo.clusterID = source.clusterId;
        buildInfo.triangleCount = source.triangleCount;
        buildInfo.vertexCount = source.vertexCount;
        buildInfo.positionTruncateBitCount = source.positionTruncateBitCount;
        buildInfo.indexType = toVkClusterIndexFormat(source.indexFormat);
        buildInfo.baseGeometryIndexAndGeometryFlags.geometryIndex = source.geometryIndex;
        buildInfo.baseGeometryIndexAndGeometryFlags.geometryFlags = source.opaque
            ? VK_CLUSTER_ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT_NV
            : 0;
        buildInfo.indexBufferStride = source.indexBufferStride;
        buildInfo.vertexBufferStride = source.vertexBufferStride;
        buildInfo.indexBuffer = source.indexBuffer.deviceAddress();
        buildInfo.vertexBuffer = source.vertexBuffer.deviceAddress();
        destinationAddresses[index] = source.destinationBuffer.deviceAddress();

        totalTriangleCount += source.triangleCount;
        totalVertexCount += source.vertexCount;
        if (totalTriangleCount > std::numeric_limits<uint32_t>::max() ||
            totalVertexCount > std::numeric_limits<uint32_t>::max()) {
            return makeError(Error::InvalidArgument);
        }
    }

    VkClusterAccelerationStructureTriangleClusterInputNV triangleInput{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV,
        .vertexFormat = toVkFormat(desc.vertexFormat),
        .maxGeometryIndexValue = desc.maxGeometryIndexValue,
        .maxClusterUniqueGeometryCount = desc.maxClusterUniqueGeometryCount,
        .maxClusterTriangleCount = desc.maxClusterTriangleCount,
        .maxClusterVertexCount = desc.maxClusterVertexCount,
        .maxTotalTriangleCount = static_cast<uint32_t>(totalTriangleCount),
        .maxTotalVertexCount = static_cast<uint32_t>(totalVertexCount),
        .minPositionTruncateBitCount = desc.minPositionTruncateBitCount,
    };
    VkClusterAccelerationStructureInputInfoNV input{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV,
        .maxAccelerationStructureCount = static_cast<uint32_t>(desc.clusters.size()),
        .flags = clusterBuildFlags(impl_->device->capabilities,
            RayTracingAccelerationStructureBuildFlags::PreferFastTrace),
        .opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV,
        .opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV,
        .opInput = {.pTriangleClusters = &triangleInput},
    };
    VkAccelerationStructureBuildSizesInfoKHR sizes{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    impl_->device->functions.vkGetClusterAccelerationStructureBuildSizesNV(impl_->device->device, &input, &sizes);
    auto scratch = alignedBuildScratch(*impl_, desc.scratchBuffer, limits.clusterScratchByteAlignment, sizes.buildScratchSize);
    if (!scratch) { return makeError(scratch.error()); }
    auto singleInput = input;
    auto singleTriangleInput = triangleInput;
    singleTriangleInput.maxTotalTriangleCount = desc.maxClusterTriangleCount;
    singleTriangleInput.maxTotalVertexCount = desc.maxClusterVertexCount;
    singleInput.maxAccelerationStructureCount = 1;
    singleInput.opInput.pTriangleClusters = &singleTriangleInput;
    impl_->device->functions.vkGetClusterAccelerationStructureBuildSizesNV(impl_->device->device, &singleInput, &sizes);
    for (const auto& cluster : desc.clusters) {
        if (cluster.destinationBuffer.size() < sizes.accelerationStructureSize) { return makeError(Error::InvalidArgument); }
    }
    auto result = uploadBufferSlice(desc.buildInfoBuffer, buildInfos.data(), buildInfoBytes);
    if (!result) { return result; }
    result = uploadBufferSlice(desc.destinationAddressBuffer, destinationAddresses.data(), destinationAddressBytes);
    if (!result) { return result; }
    result = retainBufferSlices(*this, {desc.scratchBuffer, desc.buildInfoBuffer, desc.destinationAddressBuffer, desc.destinationSizeBuffer});
    if (!result) { return result; }
    for (const auto& cluster : desc.clusters) {
        result = retainBufferSlices(*this, {cluster.indexBuffer, cluster.vertexBuffer, cluster.destinationBuffer});
        if (!result) { return result; }
    }
    const uint64_t buildInfoAddress = desc.buildInfoBuffer.deviceAddress();
    const uint64_t destinationAddress = desc.destinationAddressBuffer.deviceAddress();
    VkClusterAccelerationStructureCommandsInfoNV commands{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV,
        .input = input,
        .scratchData = scratch->deviceAddress(),
        .dstAddressesArray = VkStridedDeviceAddressRegionKHR{
            .deviceAddress = destinationAddress,
            .stride = sizeof(uint64_t),
            .size = destinationAddressBytes,
        },
        .srcInfosArray = VkStridedDeviceAddressRegionKHR{
            .deviceAddress = buildInfoAddress,
            .stride = sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV),
            .size = buildInfoBytes,
        },
    };

    if (desc.destinationSizeBuffer.valid()) {
        commands.dstSizesArray = {desc.destinationSizeBuffer.deviceAddress(), sizeof(uint32_t), uint64_t(desc.clusters.size()) * sizeof(uint32_t)};
    }
    if (std::getenv("METALLIC_TRACE_CLAS")) {
        spdlog::info("[CLAS Trace] build count={} infos={:x} destinations={:x} scratch={:x} sizes={:x} firstDst={:x}",
            desc.clusters.size(), buildInfoAddress, destinationAddress, commands.scratchData,
            commands.dstSizesArray.deviceAddress, destinationAddresses.front());
    }

    const VkMemoryBarrier2 inputBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
    };
    const VkDependencyInfo inputDependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &inputBarrier,
    };
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, inputDependency);
    impl_->checkpoint("Build triangle CLAS");
    impl_->device->functions.vkCmdBuildClusterAccelerationStructureIndirectNV(impl_->commandBuffer, &commands);

    const VkMemoryBarrier2 outputBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
            (impl_->device->capabilities.rayQuery ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : 0) |
            (impl_->device->capabilities.rayTracingPipeline ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0),
        .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
            ((impl_->device->capabilities.rayQuery || impl_->device->capabilities.rayTracingPipeline) ? VK_ACCESS_2_SHADER_READ_BIT : 0),
    };
    const VkDependencyInfo outputDependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &outputBarrier,
    };
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, outputDependency);
    return {};
#endif
}

Result<ClusterAccelerationStructureBuildSizes> Device::queryClusterAccelerationStructureMoveSizes(
    uint32_t maxCount,
    uint64_t maxBytes,
    ClusterAccelerationStructureObjectType objectType) const
{
    ClusterAccelerationStructureBuildSizes buildSizes{};
#ifndef VK_NV_cluster_acceleration_structure
    return makeError(Error::Unsupported);
#else
    if (!impl_ || !impl_->capabilities.clusterAccelerationStructure) { return makeError(Error::Unsupported); }
    if (!maxCount || !maxBytes) { return makeError(Error::InvalidArgument); }

    VkClusterAccelerationStructureMoveObjectsInputNV move{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_MOVE_OBJECTS_INPUT_NV,
        .type = toVkClusterObjectType(objectType),
        .noMoveOverlap = VK_TRUE, .maxMovedBytes = maxBytes};
    VkClusterAccelerationStructureInputInfoNV input{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV,
        .maxAccelerationStructureCount = maxCount,
        .opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_MOVE_OBJECTS_NV,
        .opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV,
        .opInput = {.pMoveObjects = &move}};
    VkAccelerationStructureBuildSizesInfoKHR sizes{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    impl_->functions.vkGetClusterAccelerationStructureBuildSizesNV(impl_->device, &input, &sizes);
    buildSizes = {sizes.accelerationStructureSize, sizes.updateScratchSize, sizes.buildScratchSize};
    return buildSizes;
#endif
}

Result<> CommandBuffer::buildClusterAccelerationStructureTrianglesIndirect(
    const ClusterAccelerationStructureTriangleIndirectBuildDesc& desc)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_COMPUTE_BIT)) {
        return makeError(Error::InvalidArgument);
    }
#ifndef VK_NV_cluster_acceleration_structure
    (void)desc;
    return makeError(Error::Unsupported);
#else
    if (!impl_->device->capabilities.clusterAccelerationStructure ||
        impl_->device->functions.vkCmdBuildClusterAccelerationStructureIndirectNV == nullptr ||
        impl_->device->functions.vkGetClusterAccelerationStructureBuildSizesNV == nullptr) {
        return makeError(Error::Unsupported);
    }
    static_assert(sizeof(ClusterAccelerationStructureTriangleIndirectBuildInfo) ==
        sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV));
    static_assert(offsetof(ClusterAccelerationStructureTriangleIndirectBuildInfo, indexBufferAddress) ==
        offsetof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV, indexBuffer));
    static_assert(offsetof(ClusterAccelerationStructureTriangleIndirectBuildInfo, vertexBufferAddress) ==
        offsetof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV, vertexBuffer));
    static_assert(sizeof(ClusterAccelerationStructureTriangleTemplateIndirectBuildInfo) ==
        sizeof(VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV));
    static_assert(offsetof(ClusterAccelerationStructureTriangleTemplateIndirectBuildInfo, instantiationBoundingBoxLimitAddress) ==
        offsetof(VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV, instantiationBoundingBoxLimit));
    static_assert(sizeof(ClusterAccelerationStructureTriangleTemplateInstantiationInfo) ==
        sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV));
    static_assert(offsetof(ClusterAccelerationStructureTriangleTemplateInstantiationInfo, clusterTemplateAddress) ==
        offsetof(VkClusterAccelerationStructureInstantiateClusterInfoNV, clusterTemplateAddress));
    static_assert(offsetof(ClusterAccelerationStructureTriangleTemplateInstantiationInfo, vertexBufferAddress) ==
        offsetof(VkClusterAccelerationStructureInstantiateClusterInfoNV, vertexBuffer));
    const auto& bounds = desc.limits;
    const auto& properties = impl_->device->physicalProperties.cluster;
    const auto operation = toVkClusterTriangleOperation(bounds.operation);
    if (!operation || !validClusterTriangleBuildFlags(bounds.flags)) { return makeError(Error::InvalidArgument); }
    if (hasFlag(bounds.flags, RayTracingAccelerationStructureBuildFlags::AllowDataAccess) &&
        !impl_->device->capabilities.rayTracingPositionFetch) {
        return makeError(Error::Unsupported);
    }
    const bool buildTemplate = bounds.operation == ClusterAccelerationStructureTriangleOperation::BuildTemplate;
    const bool instantiate = bounds.operation == ClusterAccelerationStructureTriangleOperation::InstantiateTemplate;
    const uint64_t recordSize = instantiate ? sizeof(ClusterAccelerationStructureTriangleTemplateInstantiationInfo) :
        buildTemplate ? sizeof(ClusterAccelerationStructureTriangleTemplateIndirectBuildInfo) :
        sizeof(ClusterAccelerationStructureTriangleIndirectBuildInfo);
    const auto vertexInfo = formatInfo(bounds.vertexFormat);
    if (!bounds.maxAccelerationStructureCount || !bounds.maxClusterTriangleCount || !bounds.maxClusterVertexCount ||
        bounds.maxClusterTriangleCount > std::min(properties.maxTrianglesPerCluster, 0x1ffu) ||
        bounds.maxClusterVertexCount > std::min(properties.maxVerticesPerCluster, 0x1ffu) ||
        bounds.maxClusterUniqueGeometryCount != 1 || bounds.maxGeometryIndexValue > properties.maxClusterGeometryIndex ||
        bounds.maxGeometryIndexValue > 0xffffffu || bounds.minPositionTruncateBitCount > 32u ||
        !bounds.maxTotalTriangleCount || !bounds.maxTotalVertexCount ||
        !vertexInfo.bytesPerBlock || vertexInfo.blockExtent != 1 || toVkFormat(bounds.vertexFormat) == VK_FORMAT_UNDEFINED ||
        (!instantiate && desc.geometryBuffers.empty()) ||
        (instantiate && !validCommandSlice(*impl_, desc.templateStorageBuffer,
            BufferUsageBits::AccelerationStructureStorage, 1, properties.clusterTemplateByteAlignment)) ||
        (!instantiate && desc.templateStorageBuffer.valid()) ||
        desc.buildInfoStride < recordSize || desc.buildInfoStride % 8 ||
        desc.buildInfoStride > UINT64_MAX / bounds.maxAccelerationStructureCount ||
        desc.destinationAddressStride < sizeof(uint64_t) || desc.destinationAddressStride % 8 ||
        desc.destinationAddressStride > UINT64_MAX / bounds.maxAccelerationStructureCount ||
        !validCommandSlice(*impl_, desc.buildInfoBuffer, BufferUsageBits::AccelerationStructureBuildInput,
            uint64_t(bounds.maxAccelerationStructureCount) * desc.buildInfoStride, 8) ||
        !validCommandSlice(*impl_, desc.destinationAddressBuffer, BufferUsageBits::AccelerationStructureStorage,
            uint64_t(bounds.maxAccelerationStructureCount) * desc.destinationAddressStride, 8) ||
        (desc.buildInfoCountBuffer.valid() && !validCommandSlice(*impl_, desc.buildInfoCountBuffer,
            BufferUsageBits::AccelerationStructureBuildInput, sizeof(uint32_t), 4)) ||
        (desc.destinationSizeBuffer.valid() &&
            (desc.destinationSizeStride < sizeof(uint32_t) || desc.destinationSizeStride % 4 ||
             desc.destinationSizeStride > UINT64_MAX / bounds.maxAccelerationStructureCount ||
             !validCommandSlice(*impl_, desc.destinationSizeBuffer, BufferUsageBits::AccelerationStructureStorage,
                uint64_t(bounds.maxAccelerationStructureCount) * desc.destinationSizeStride, 4)))) {
        return makeError(Error::InvalidArgument);
    }
    for (const auto& geometry : desc.geometryBuffers) {
        if (!validCommandSlice(*impl_, geometry, BufferUsageBits::AccelerationStructureBuildInput)) {
            return makeError(Error::InvalidArgument);
        }
    }
    VkFormatProperties vertexFormatProperties{};
    impl_->device->instanceFunctions.vkGetPhysicalDeviceFormatProperties(impl_->device->physicalDevice,
        toVkFormat(bounds.vertexFormat), &vertexFormatProperties);
    if (!(vertexFormatProperties.bufferFeatures & VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR)) {
        return makeError(Error::InvalidArgument);
    }
    VkClusterAccelerationStructureTriangleClusterInputNV triangleInput{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV,
        .vertexFormat = toVkFormat(bounds.vertexFormat),
        .maxGeometryIndexValue = bounds.maxGeometryIndexValue,
        .maxClusterUniqueGeometryCount = bounds.maxClusterUniqueGeometryCount,
        .maxClusterTriangleCount = bounds.maxClusterTriangleCount,
        .maxClusterVertexCount = bounds.maxClusterVertexCount,
        .maxTotalTriangleCount = bounds.maxTotalTriangleCount,
        .maxTotalVertexCount = bounds.maxTotalVertexCount,
        .minPositionTruncateBitCount = bounds.minPositionTruncateBitCount,
    };
    VkClusterAccelerationStructureInputInfoNV input{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV,
        .maxAccelerationStructureCount = bounds.maxAccelerationStructureCount,
        .flags = clusterBuildFlags(impl_->device->capabilities, bounds.flags),
        .opType = *operation,
        .opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV,
        .opInput = {.pTriangleClusters = &triangleInput},
    };
    VkAccelerationStructureBuildSizesInfoKHR sizes{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    impl_->device->functions.vkGetClusterAccelerationStructureBuildSizesNV(impl_->device->device, &input, &sizes);
    auto scratch = alignedBuildScratch(*impl_, desc.scratchBuffer, properties.clusterScratchByteAlignment, sizes.buildScratchSize);
    if (!scratch) { return makeError(scratch.error()); }
    if (!validCommandSlice(*impl_, desc.destinationStorageBuffer, BufferUsageBits::AccelerationStructureStorage,
            sizes.accelerationStructureSize, buildTemplate ? properties.clusterTemplateByteAlignment : properties.clusterByteAlignment)) {
        return makeError(Error::InvalidArgument);
    }
    auto retained = retainBufferSlices(*this, {desc.buildInfoBuffer, desc.buildInfoCountBuffer,
        desc.destinationStorageBuffer, desc.destinationAddressBuffer, desc.destinationSizeBuffer, desc.scratchBuffer,
        desc.templateStorageBuffer});
    if (!retained) { return retained; }
    for (const auto& geometry : desc.geometryBuffers) {
        retained = retainResource(geometry.retainAllocation());
        if (!retained) { return retained; }
    }
    VkClusterAccelerationStructureCommandsInfoNV commands{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV,
        .input = input,
        .dstImplicitData = desc.destinationStorageBuffer.deviceAddress(),
        .scratchData = scratch->deviceAddress(),
        .dstAddressesArray = {desc.destinationAddressBuffer.deviceAddress(), desc.destinationAddressStride,
            uint64_t(bounds.maxAccelerationStructureCount) * desc.destinationAddressStride},
        .dstSizesArray = {0, sizeof(uint32_t), 0},
        .srcInfosArray = {desc.buildInfoBuffer.deviceAddress(), desc.buildInfoStride,
            uint64_t(bounds.maxAccelerationStructureCount) * desc.buildInfoStride},
        .srcInfosCount = desc.buildInfoCountBuffer.deviceAddress(),
    };
    if (desc.destinationSizeBuffer.valid()) {
        commands.dstSizesArray = {desc.destinationSizeBuffer.deviceAddress(), desc.destinationSizeStride,
            uint64_t(bounds.maxAccelerationStructureCount) * desc.destinationSizeStride};
    }
    VkMemoryBarrier2 barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
    };
    const VkDependencyInfo dependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier,
    };
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, dependency);
    impl_->checkpoint(buildTemplate ? "Build CLAS template" :
        instantiate ? "Instantiate CLAS template" : "Build triangle CLAS indirect");
    impl_->device->functions.vkCmdBuildClusterAccelerationStructureIndirectNV(impl_->commandBuffer, &commands);
    // CLAS contents feed BLAS builds; addresses/sizes may first be read by a
    // compute compaction pass. Both consumers observe this command's outputs.
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, dependency);
    return {};
#endif
}

Result<> CommandBuffer::moveClusterAccelerationStructures(const ClusterAccelerationStructureMoveDesc& desc)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_COMPUTE_BIT)) {
        return makeError(Error::InvalidArgument);
    }
#ifndef VK_NV_cluster_acceleration_structure
    return makeError(Error::Unsupported);
#else
    if (!impl_->device->capabilities.clusterAccelerationStructure) {
        return makeError(Error::Unsupported);
    }
    const uint64_t arrayBytes = uint64_t(desc.objects.size()) * sizeof(uint64_t);
    if (desc.objects.empty() || desc.objects.size() > UINT32_MAX ||
        !validCommandSlice(*impl_, desc.sourceAddressBuffer, BufferUsageBits::AccelerationStructureBuildInput, arrayBytes, 8) ||
        !validCommandSlice(*impl_, desc.destinationAddressBuffer, BufferUsageBits::AccelerationStructureStorage, arrayBytes, 8) ||
        detail::BufferAddressCommandAccess::overlap(desc.sourceAddressBuffer, desc.destinationAddressBuffer)) {
        return makeError(Error::InvalidArgument);
    }
    std::vector<uint64_t> sources(desc.objects.size()), destinations(desc.objects.size());
    uint64_t totalBytes = 0;
    const auto& limits = impl_->device->physicalProperties.cluster;
    const uint64_t storageAlignment = desc.objectType == ClusterAccelerationStructureObjectType::BottomLevel
        ? limits.clusterBottomLevelByteAlignment : limits.clusterByteAlignment;
    for (uint32_t i = 0; i < desc.objects.size(); ++i) {
        const auto& item = desc.objects[i];
        if (!validCommandSlice(*impl_, item.sourceBuffer, BufferUsageBits::AccelerationStructureStorage, 1, storageAlignment) ||
            !validCommandSlice(*impl_, item.destinationBuffer, BufferUsageBits::AccelerationStructureStorage, item.sourceBuffer.size(), storageAlignment) ||
            totalBytes > UINT64_MAX - item.sourceBuffer.size()) {
            return makeError(Error::InvalidArgument);
        }
        sources[i] = item.sourceBuffer.deviceAddress();
        destinations[i] = item.destinationBuffer.deviceAddress();
        totalBytes += item.sourceBuffer.size();
    }
    struct MoveRange { uint64_t start, end; bool destination; };
    std::vector<MoveRange> ranges;
    ranges.reserve(size_t(desc.objects.size()) * 2);
    for (uint32_t i = 0; i < desc.objects.size(); ++i) {
        ranges.push_back({sources[i], sources[i] + desc.objects[i].sourceBuffer.size(), false});
        ranges.push_back({destinations[i], destinations[i] + desc.objects[i].sourceBuffer.size(), true});
    }
    std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) { return a.start < b.start; });
    uint64_t sourceEnd = 0, destinationEnd = 0;
    for (const auto& range : ranges) {
        if (range.start < destinationEnd || (range.destination && range.start < sourceEnd)) {
            return makeError(Error::InvalidArgument);
        }
        if (range.destination) { destinationEnd = std::max(destinationEnd, range.end); }
        else { sourceEnd = std::max(sourceEnd, range.end); }
    }
    VkClusterAccelerationStructureMoveObjectsInputNV move{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_MOVE_OBJECTS_INPUT_NV,
        .type = toVkClusterObjectType(desc.objectType),
        .noMoveOverlap = VK_TRUE, .maxMovedBytes = totalBytes};
    VkClusterAccelerationStructureInputInfoNV input{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV,
        .maxAccelerationStructureCount = static_cast<uint32_t>(desc.objects.size()),
        .opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_MOVE_OBJECTS_NV,
        .opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV,
        .opInput = {.pMoveObjects = &move}};
    VkAccelerationStructureBuildSizesInfoKHR sizes{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    impl_->device->functions.vkGetClusterAccelerationStructureBuildSizesNV(impl_->device->device, &input, &sizes);
    // MOVE_OBJECTS reports its scratch requirement in updateScratchSize.
    auto scratch = alignedBuildScratch(*impl_, desc.scratchBuffer, limits.clusterScratchByteAlignment, sizes.updateScratchSize);
    if (!scratch) { return makeError(scratch.error()); }
    for (const auto& pair : {std::pair{desc.sourceAddressBuffer, sources.data()},
                             std::pair{desc.destinationAddressBuffer, destinations.data()}}) {
        auto result = uploadBufferSlice(pair.first, pair.second, arrayBytes);
        if (!result) { return result; }
    }
    auto retained = retainBufferSlices(*this, {desc.sourceAddressBuffer, desc.destinationAddressBuffer, desc.scratchBuffer});
    if (!retained) { return retained; }
    for (const auto& item : desc.objects) {
        retained = retainBufferSlices(*this, {item.sourceBuffer, item.destinationBuffer});
        if (!retained) { return retained; }
    }
    VkMemoryBarrier2 barrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR};
    VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, dependency);
    VkClusterAccelerationStructureCommandsInfoNV commands{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV,
        .input = input, .scratchData = scratch->deviceAddress(),
        .dstAddressesArray = {desc.destinationAddressBuffer.deviceAddress(), sizeof(uint64_t), arrayBytes},
        .srcInfosArray = {desc.sourceAddressBuffer.deviceAddress(), sizeof(uint64_t), arrayBytes}};
    if (std::getenv("METALLIC_TRACE_CLAS")) {
        spdlog::info("[CLAS Trace] move count={} sources={:x} destinations={:x} scratch={:x} firstSrc={:x} firstDst={:x} bytes={} scratchCapacity={} scratchRequired={}",
            desc.objects.size(), commands.srcInfosArray.deviceAddress, commands.dstAddressesArray.deviceAddress,
            commands.scratchData, sources.front(), destinations.front(), totalBytes,
            scratch->size(), sizes.updateScratchSize);
    }
    impl_->checkpoint(desc.objectType == ClusterAccelerationStructureObjectType::BottomLevel
        ? "Move cluster BLAS" : "Move triangle CLAS");
    impl_->device->functions.vkCmdBuildClusterAccelerationStructureIndirectNV(impl_->commandBuffer, &commands);
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, dependency);
    return {};
#endif
}


Result<> CommandBuffer::moveClusterAccelerationStructuresIndirect(const ClusterAccelerationStructureIndirectMoveDesc& desc)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_COMPUTE_BIT)) { return makeError(Error::InvalidArgument); }
#ifndef VK_NV_cluster_acceleration_structure
    return makeError(Error::Unsupported);
#else
    if (!impl_->device->capabilities.clusterAccelerationStructure) { return makeError(Error::Unsupported); }
    const uint64_t arrayBytes = uint64_t(desc.maxObjectCount) * sizeof(uint64_t);
    const auto& limits = impl_->device->physicalProperties.cluster;
    const uint64_t storageAlignment = desc.objectType == ClusterAccelerationStructureObjectType::BottomLevel
        ? limits.clusterBottomLevelByteAlignment : limits.clusterByteAlignment;
    if (!desc.maxObjectCount || !desc.maxMovedBytes ||
        !validCommandSlice(*impl_, desc.sourceAddressBuffer, BufferUsageBits::AccelerationStructureBuildInput, arrayBytes, 8) ||
        !validCommandSlice(*impl_, desc.destinationAddressBuffer, BufferUsageBits::AccelerationStructureStorage, arrayBytes, 8) ||
        !validCommandSlice(*impl_, desc.objectCountBuffer, BufferUsageBits::AccelerationStructureBuildInput, 4, 4) ||
        !validCommandSlice(*impl_, desc.sourceStorageBuffer, BufferUsageBits::AccelerationStructureStorage, 1, storageAlignment) ||
        !validCommandSlice(*impl_, desc.destinationStorageBuffer, BufferUsageBits::AccelerationStructureStorage, 1, storageAlignment) ||
        (!desc.allowAliasedStorage &&
            detail::BufferAddressCommandAccess::overlap(desc.sourceStorageBuffer, desc.destinationStorageBuffer)) ||
        detail::BufferAddressCommandAccess::overlap(desc.sourceAddressBuffer, desc.destinationAddressBuffer)) {
        return makeError(Error::InvalidArgument);
    }
    VkClusterAccelerationStructureMoveObjectsInputNV move{.sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_MOVE_OBJECTS_INPUT_NV,
        .type = toVkClusterObjectType(desc.objectType), .noMoveOverlap = VK_TRUE, .maxMovedBytes = desc.maxMovedBytes};
    VkClusterAccelerationStructureInputInfoNV input{.sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV,
        .maxAccelerationStructureCount = desc.maxObjectCount, .opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_MOVE_OBJECTS_NV,
        .opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV, .opInput = {.pMoveObjects = &move}};
    VkAccelerationStructureBuildSizesInfoKHR sizes{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    impl_->device->functions.vkGetClusterAccelerationStructureBuildSizesNV(impl_->device->device, &input, &sizes);
    auto scratch = alignedBuildScratch(*impl_, desc.scratchBuffer, limits.clusterScratchByteAlignment, sizes.updateScratchSize);
    if (!scratch) { return makeError(scratch.error()); }
    auto result = retainBufferSlices(*this, {desc.sourceAddressBuffer, desc.destinationAddressBuffer, desc.objectCountBuffer,
        desc.scratchBuffer, desc.sourceStorageBuffer, desc.destinationStorageBuffer});
    if (!result) { return result; }
    VkMemoryBarrier2 barrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
        .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR};
    const VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, dependency);
    const VkClusterAccelerationStructureCommandsInfoNV commands{.sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV,
        .input = input, .scratchData = scratch->deviceAddress(),
        .dstAddressesArray = {desc.destinationAddressBuffer.deviceAddress(), sizeof(uint64_t), arrayBytes},
        .srcInfosArray = {desc.sourceAddressBuffer.deviceAddress(), sizeof(uint64_t), arrayBytes},
        .srcInfosCount = desc.objectCountBuffer.deviceAddress()};
    impl_->checkpoint(desc.objectType == ClusterAccelerationStructureObjectType::BottomLevel
        ? "Move cluster BLAS indirect" : "Move triangle CLAS indirect");
    impl_->device->functions.vkCmdBuildClusterAccelerationStructureIndirectNV(impl_->commandBuffer, &commands);
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, dependency);
    return {};
#endif
}

Result<> CommandBuffer::buildClusterAccelerationStructureBottomLevels(
    const ClusterAccelerationStructureBottomLevelBuildDesc& desc)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_COMPUTE_BIT)) {
        return makeError(Error::InvalidArgument);
    }
#ifndef VK_NV_cluster_acceleration_structure
    (void)desc;
    return makeError(Error::Unsupported);
#else
    if (!impl_->device->capabilities.clusterAccelerationStructure ||
        impl_->device->functions.vkCmdBuildClusterAccelerationStructureIndirectNV == nullptr) {
        return makeError(Error::Unsupported);
    }
    if (!desc.maxClusterCountPerAccelerationStructure || !desc.maxTotalClusterCount || !desc.maxAccelerationStructureCount ||
        desc.buildInfoStride > UINT64_MAX / desc.maxAccelerationStructureCount ||
        desc.destinationAddressStride > UINT64_MAX / desc.maxAccelerationStructureCount ||
        desc.destinationSizeStride > UINT64_MAX / desc.maxAccelerationStructureCount ||
        desc.buildInfoStride < sizeof(ClusterAccelerationStructureBottomLevelBuildInfo) || desc.buildInfoStride % 8 ||
        desc.destinationAddressStride < sizeof(uint64_t) || desc.destinationAddressStride % 8 ||
        !validCommandSlice(*impl_, desc.buildInfoBuffer, BufferUsageBits::AccelerationStructureBuildInput,
            uint64_t(desc.maxAccelerationStructureCount) * desc.buildInfoStride, 8) ||
        !validCommandSlice(*impl_, desc.destinationAddressBuffer, BufferUsageBits::AccelerationStructureStorage,
            uint64_t(desc.maxAccelerationStructureCount) * desc.destinationAddressStride, 8) ||
        (desc.buildInfoCountBuffer.valid() && !validCommandSlice(*impl_, desc.buildInfoCountBuffer, BufferUsageBits::Storage, sizeof(uint32_t), 4)) ||
        (desc.destinationSizeBuffer.valid() && (desc.destinationSizeStride < sizeof(uint32_t) || desc.destinationSizeStride % 4 ||
            !validCommandSlice(*impl_, desc.destinationSizeBuffer, BufferUsageBits::Storage,
                uint64_t(desc.maxAccelerationStructureCount) * desc.destinationSizeStride, 4)))) {
        return makeError(Error::InvalidArgument);
    }
    if (hasFlag(desc.flags, RayTracingAccelerationStructureBuildFlags::AllowDataAccess) &&
        !impl_->device->capabilities.rayTracingPositionFetch) {
        return makeError(Error::Unsupported);
    }
    VkClusterAccelerationStructureClustersBottomLevelInputNV bottomLevelInput{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV,
        .maxTotalClusterCount = desc.maxTotalClusterCount,
        .maxClusterCountPerAccelerationStructure =
            desc.maxClusterCountPerAccelerationStructure,
    };
    VkClusterAccelerationStructureInputInfoNV input{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV,
        .maxAccelerationStructureCount = desc.maxAccelerationStructureCount,
        .flags = clusterBuildFlags(impl_->device->capabilities, desc.flags),
        .opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV,
        .opMode = desc.destinationMode ==
                ClusterAccelerationStructureDestinationMode::Implicit
            ? VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV
            : VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV,
        .opInput = {.pClustersBottomLevel = &bottomLevelInput},
    };
    VkAccelerationStructureBuildSizesInfoKHR sizes{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    impl_->device->functions.vkGetClusterAccelerationStructureBuildSizesNV(impl_->device->device, &input, &sizes);
    const auto& limits = impl_->device->physicalProperties.cluster;
    auto scratch = alignedBuildScratch(*impl_, desc.scratchBuffer, limits.clusterScratchByteAlignment, sizes.buildScratchSize);
    if (!scratch) { return makeError(scratch.error()); }
    if (desc.destinationMode == ClusterAccelerationStructureDestinationMode::Implicit &&
        !validCommandSlice(*impl_, desc.destinationStorageBuffer, BufferUsageBits::AccelerationStructureStorage,
            sizes.accelerationStructureSize, limits.clusterBottomLevelByteAlignment)) {
        return makeError(Error::InvalidArgument);
    }
    auto retained = retainBufferSlices(*this, {desc.buildInfoBuffer, desc.buildInfoCountBuffer, desc.destinationStorageBuffer,
        desc.destinationAddressBuffer, desc.destinationSizeBuffer, desc.scratchBuffer});
    if (!retained) { return retained; }
    VkClusterAccelerationStructureCommandsInfoNV commands{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV,
        .input = input,
        .dstImplicitData = desc.destinationMode == ClusterAccelerationStructureDestinationMode::Implicit
            ? desc.destinationStorageBuffer.deviceAddress() : 0,
        .scratchData = scratch->deviceAddress(),
        .dstAddressesArray = {desc.destinationAddressBuffer.deviceAddress(), desc.destinationAddressStride, desc.destinationAddressBuffer.size()},
        .dstSizesArray = {desc.destinationSizeBuffer.deviceAddress(), desc.destinationSizeStride, desc.destinationSizeBuffer.size()},
        .srcInfosArray = {desc.buildInfoBuffer.deviceAddress(), desc.buildInfoStride, desc.buildInfoBuffer.size()},
        .srcInfosCount = desc.buildInfoCountBuffer.deviceAddress(),
    };

    const VkMemoryBarrier2 inputBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT |
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT |
            VK_ACCESS_2_MEMORY_READ_BIT |
            VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
    };
    const VkDependencyInfo inputDependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &inputBarrier,
    };
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, inputDependency);
    impl_->checkpoint("Build cluster BLAS");
    impl_->device->functions.vkCmdBuildClusterAccelerationStructureIndirectNV(impl_->commandBuffer, &commands);

    const VkMemoryBarrier2 outputBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
            (impl_->device->capabilities.rayQuery ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : 0) |
            (impl_->device->capabilities.rayTracingPipeline ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0),
        .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
            ((impl_->device->capabilities.rayQuery || impl_->device->capabilities.rayTracingPipeline) ? VK_ACCESS_2_SHADER_READ_BIT : 0),
    };
    const VkDependencyInfo outputDependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &outputBarrier,
    };
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, outputDependency);
    return {};
#endif
}

Result<> CommandBuffer::buildPartitionedAccelerationStructure(
    const PartitionedAccelerationStructureBuildDesc& desc)
{
    if (!validCommandRecording(impl_.get(), recording_, VK_QUEUE_COMPUTE_BIT)) {
        return makeError(Error::InvalidArgument);
    }
#ifndef VK_NV_partitioned_acceleration_structure
    (void)desc;
    return makeError(Error::Unsupported);
#else
    if (!impl_->device->capabilities.partitionedAccelerationStructure ||
        impl_->device->functions.vkCmdBuildPartitionedAccelerationStructuresNV == nullptr) {
        return makeError(Error::Unsupported);
    }
    if (desc.destination == nullptr || desc.destination->impl_ == nullptr ||
        !desc.destination->valid() ||
        desc.destination->desc().topLevelBackend != RayTracingTopLevelBackend::Partitioned ||
        !desc.destination->impl_->partitioned ||
        desc.destination->impl_->device != impl_->device ||
        desc.instanceCount == 0 ||
        desc.instanceCount != desc.destination->impl_->partitioned->desc.inputs.instanceCount ||
        !validCommandSlice(*impl_, desc.instanceBuffer, BufferUsageBits::AccelerationStructureBuildInput,
            uint64_t(desc.instanceCount) * sizeof(VkPartitionedAccelerationStructureWriteInstanceDataNV), 16) ||
        !validCommandSlice(*impl_, desc.scratchBuffer, BufferUsageBits::Storage)) {
        return makeError(Error::InvalidArgument);
    }
    const auto queueCanAccess = [&](const Buffer& buffer) {
        const auto families = detail::queueFamiliesForAccess(*impl_->device, buffer.desc().queueAccess);
        return std::find(families.begin(), families.end(), impl_->queueFamilyIndex) != families.end();
    };
    if (!queueCanAccess(*desc.destination->impl_->storage)) { return makeError(Error::InvalidArgument); }
    const uint64_t instanceAddress = desc.instanceBuffer.deviceAddress();
    auto scratch = alignedBuildScratch(*impl_, desc.scratchBuffer, 256,
        desc.destination->impl_->partitioned->desc.sizes.buildScratchSize);
    if (!scratch) { return makeError(scratch.error()); }
    const uint64_t scratchAddress = scratch->deviceAddress();

    VkBuildPartitionedAccelerationStructureIndirectCommandNV operation{
        .opType = VK_PARTITIONED_ACCELERATION_STRUCTURE_OP_TYPE_WRITE_INSTANCE_NV,
        .argCount = desc.instanceCount,
        .argData = VkStridedDeviceAddressNV{
            .startAddress = instanceAddress,
            .strideInBytes = sizeof(VkPartitionedAccelerationStructureWriteInstanceDataNV),
        },
    };
    // The instance upload can rotate while an earlier build is still in flight.
    // Keep its indirect operation immutable through this recording's completion.
    auto operationUploadResult = Device::createBuffer(impl_->device, BufferDesc{
        .size = sizeof(operation) + sizeof(uint32_t),
        .usage = BufferUsageBits::Storage | BufferUsageBits::AccelerationStructureBuildInput |
            BufferUsageBits::ShaderDeviceAddress,
        .memoryLocation = MemoryLocation::HostUpload,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    if (!operationUploadResult) { return makeError(operationUploadResult.error()); }
    auto operationUpload = std::move(*operationUploadResult);
    const uint64_t operationAddress = operationUpload->deviceAddress();
    const uint64_t operationCountAddress = operationAddress + sizeof(operation);
    if (!operationAddress) { return makeError(Error::Failure); }
    auto* mappedOperation = static_cast<uint8_t*>(operationUpload->map());
    if (!mappedOperation) { return makeError(Error::Failure); }
    std::memcpy(mappedOperation, &operation, sizeof(operation));
    const uint32_t operationCount = 1;
    std::memcpy(mappedOperation + sizeof(operation), &operationCount, sizeof(operationCount));
    operationUpload->flush();
    operationUpload->unmap();

    const PartitionedAccelerationStructureBuildInputs& inputs =
        desc.destination->impl_->partitioned->desc.inputs;
    VkPartitionedAccelerationStructureFlagsNV partitionedFlags{
        .sType = VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_FLAGS_NV,
        .enablePartitionTranslation = inputs.allowPartitionTranslation ? VK_TRUE : VK_FALSE,
    };
    VkPartitionedAccelerationStructureInstancesInputNV inputInfo{
        .sType = VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCES_INPUT_NV,
        .pNext = &partitionedFlags,
        .flags = toVkAccelerationStructureBuildFlags(inputs.flags),
        .instanceCount = inputs.instanceCount,
        .maxInstancePerPartitionCount = inputs.maxInstancePerPartitionCount,
        .partitionCount = inputs.partitionCount,
        .maxInstanceInGlobalPartitionCount = inputs.maxInstanceInGlobalPartitionCount,
    };
    VkBuildPartitionedAccelerationStructureInfoNV buildInfo{
        .sType = VK_STRUCTURE_TYPE_BUILD_PARTITIONED_ACCELERATION_STRUCTURE_INFO_NV,
        .input = inputInfo,
        .srcAccelerationStructureData = 0,
        .dstAccelerationStructureData = desc.destination->impl_->address,
        .scratchData = scratchAddress,
        .srcInfos = operationAddress,
        .srcInfosCount = operationCountAddress,
    };
    auto retained = retainResource(desc.destination->retainAllocation());
    if (retained) { retained = retainResource(desc.instanceBuffer.retainAllocation()); }
    if (retained) { retained = retainResource(desc.scratchBuffer.retainAllocation()); }
    if (retained) { retained = retainResource(operationUpload->retainAllocation()); }
    if (!retained) { return retained; }
    const VkMemoryBarrier2 inputBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT |
            (desc.graphManagedSynchronization ? 0 : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT),
        .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT |
            (desc.graphManagedSynchronization ? 0 : VK_ACCESS_2_MEMORY_WRITE_BIT),
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
    };
    const VkDependencyInfo inputDependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &inputBarrier,
    };
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, inputDependency);
    impl_->checkpoint("Build partitioned TLAS");
    impl_->device->functions.vkCmdBuildPartitionedAccelerationStructuresNV(impl_->commandBuffer, &buildInfo);

    if (desc.graphManagedSynchronization) { return {}; }

    const VkMemoryBarrier2 outputBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
            (impl_->device->capabilities.rayQuery ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : 0) |
            (impl_->device->capabilities.rayTracingPipeline ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0),
        .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
            ((impl_->device->capabilities.rayQuery || impl_->device->capabilities.rayTracingPipeline) ? VK_ACCESS_2_SHADER_READ_BIT : 0),
    };
    const VkDependencyInfo outputDependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &outputBarrier,
    };
    vulkan::recordBarrier(impl_->device->functions, impl_->device->device, impl_->commandBuffer, outputDependency);
    return {};
#endif
}


Result<RayTracingAccelerationStructureProperties> Device::queryRayTracingAccelerationStructureProperties() const
{
    RayTracingAccelerationStructureProperties queriedProperties{};
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    if (!impl_->capabilities.rayTracingAccelerationStructure) {
        return makeError(Error::Unsupported);
    }

    queriedProperties = RayTracingAccelerationStructureProperties{
        .scratchAlignment = rayTracingScratchAlignment(*impl_),
        .instanceBufferAlignment = 16,
        .instanceRecordSize = sizeof(RayTracingGPUInstance),
    };
    return queriedProperties;
}

Result<RayTracingAccelerationStructureBuildSizes> Device::queryRayTracingAccelerationStructureBuildSizes(
    const RayTracingAccelerationStructureBuildInputs& inputs) const
{
    if (!impl_) { return makeError(Error::InvalidArgument); }
    if (!impl_->capabilities.rayTracingAccelerationStructure) { return makeError(Error::Unsupported); }
    if (hasFlag(inputs.flags, RayTracingAccelerationStructureBuildFlags::AllowDataAccess)) {
        if (inputs.type == RayTracingAccelerationStructureType::TopLevel) {
            return makeError(Error::InvalidArgument);
        }
        if (!impl_->capabilities.rayTracingPositionFetch) {
            return makeError(Error::Unsupported);
        }
    }
    VkAccelerationStructureGeometryKHR geometry{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
#ifdef VK_NV_ray_tracing_linear_swept_spheres
    VkAccelerationStructureGeometryLinearSweptSpheresDataNV lssGeometry{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_LINEAR_SWEPT_SPHERES_DATA_NV,
    };
#endif
    uint32_t primitiveCount = 0;
    if (inputs.type == RayTracingAccelerationStructureType::TopLevel) {
        if (!inputs.instanceCount) { return makeError(Error::InvalidArgument); }
        geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        geometry.geometry.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
        primitiveCount = inputs.instanceCount;
    } else if (inputs.type == RayTracingAccelerationStructureType::BottomLevel) {
        if (!inputs.primitiveCount) { return makeError(Error::InvalidArgument); }
        primitiveCount = inputs.primitiveCount;
        if (inputs.bottomLevelGeometryKind == RayTracingBottomLevelGeometryKind::Aabbs) {
            geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
            geometry.geometry.aabbs = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
                .stride = sizeof(VkAabbPositionsKHR),
            };
        } else if (inputs.bottomLevelGeometryKind == RayTracingBottomLevelGeometryKind::LinearSweptSpheres) {
            if (!impl_->capabilities.rayTracingLinearSweptSpheres) { return makeError(Error::Unsupported); }
#ifdef VK_NV_ray_tracing_linear_swept_spheres
            lssGeometry.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            lssGeometry.vertexStride = 16;
            lssGeometry.radiusFormat = VK_FORMAT_R32_SFLOAT;
            lssGeometry.radiusStride = 16;
            lssGeometry.indexType = VK_INDEX_TYPE_NONE_KHR;
            lssGeometry.indexingMode = VK_RAY_TRACING_LSS_INDEXING_MODE_LIST_NV;
            lssGeometry.endCapsMode = inputs.lssChainedEndCaps
                ? VK_RAY_TRACING_LSS_PRIMITIVE_END_CAPS_MODE_CHAINED_NV
                : VK_RAY_TRACING_LSS_PRIMITIVE_END_CAPS_MODE_NONE_NV;
            geometry.pNext = &lssGeometry;
            geometry.geometryType = VK_GEOMETRY_TYPE_LINEAR_SWEPT_SPHERES_NV;
            geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
#else
            return makeError(Error::Unsupported);
#endif
        } else if (inputs.bottomLevelGeometryKind == RayTracingBottomLevelGeometryKind::Triangles) {
            const VkFormat vkVertexFormat = toVkFormat(inputs.triangleVertexFormat);
            const auto vertexInfo = formatInfo(inputs.triangleVertexFormat);
            if (vkVertexFormat == VK_FORMAT_UNDEFINED || !vertexInfo.bytesPerBlock || vertexInfo.blockExtent != 1) {
                return makeError(Error::InvalidArgument);
            }
            VkFormatProperties vertexFormatProperties{};
            impl_->instanceFunctions.vkGetPhysicalDeviceFormatProperties(
                impl_->physicalDevice, vkVertexFormat, &vertexFormatProperties);
            if (!(vertexFormatProperties.bufferFeatures & VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR)) {
                return makeError(Error::InvalidArgument);
            }
            const VkIndexType vkIndexType = toVkTriangleIndexType(inputs.triangleIndexType);
            if (vkIndexType == VK_INDEX_TYPE_MAX_ENUM) {
                return makeError(Error::InvalidArgument);
            }
            uint32_t maxVertex = inputs.triangleMaxVertex;
            if (inputs.triangleIndexType == RayTracingTriangleIndexType::None && maxVertex == 0u) {
                const uint64_t impliedVerts = uint64_t(inputs.primitiveCount) * 3ull;
                if (impliedVerts == 0ull || impliedVerts - 1ull > UINT32_MAX) {
                    return makeError(Error::InvalidArgument);
                }
                maxVertex = static_cast<uint32_t>(impliedVerts - 1ull);
            }
            geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            geometry.geometry.triangles = VkAccelerationStructureGeometryTrianglesDataKHR{
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                .vertexFormat = vkVertexFormat,
                .vertexStride = vertexInfo.bytesPerBlock,
                .maxVertex = maxVertex,
                .indexType = vkIndexType,
                .transformData = {.deviceAddress = inputs.triangleHasTransform ? 16ull : 0ull},
            };
        } else {
            return makeError(Error::InvalidArgument);
        }
    } else {
        return makeError(Error::InvalidArgument);
    }
    const VkBuildAccelerationStructureFlagsKHR vkQueryFlags =
        (inputs.type == RayTracingAccelerationStructureType::BottomLevel &&
         inputs.bottomLevelGeometryKind == RayTracingBottomLevelGeometryKind::Triangles)
            ? triangleBlasBuildFlags(impl_->capabilities, inputs.flags)
            : toVkAccelerationStructureBuildFlags(inputs.flags);
    const VkAccelerationStructureBuildGeometryInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = toVkAccelerationStructureType(inputs.type),
        .flags = vkQueryFlags,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .geometryCount = 1, .pGeometries = &geometry,
    };
    VkAccelerationStructureBuildSizesInfoKHR sizes{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    impl_->functions.vkGetAccelerationStructureBuildSizesKHR(impl_->device,
        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &primitiveCount, &sizes);
    if (!sizes.accelerationStructureSize || !sizes.buildScratchSize) { return makeError(Error::Failure); }
    return RayTracingAccelerationStructureBuildSizes{sizes.accelerationStructureSize, sizes.buildScratchSize, sizes.updateScratchSize};
}

Result<std::unique_ptr<RayTracingAccelerationStructure>> Device::createRayTracingAccelerationStructure(
    const RayTracingAccelerationStructureDesc& desc)
{
    if (!impl_ || !desc.size || desc.topLevelBackend != RayTracingTopLevelBackend::Standard ||
        (desc.type != RayTracingAccelerationStructureType::TopLevel &&
         desc.type != RayTracingAccelerationStructureType::BottomLevel)) {
        return makeError(Error::InvalidArgument);
    }
    if (!impl_->capabilities.rayTracingAccelerationStructure) { return makeError(Error::Unsupported); }
    if (hasFlag(desc.buildFlags, RayTracingAccelerationStructureBuildFlags::AllowDataAccess)) {
        if (desc.type == RayTracingAccelerationStructureType::TopLevel) {
            return makeError(Error::InvalidArgument);
        }
        if (!impl_->capabilities.rayTracingPositionFetch) {
            return makeError(Error::Unsupported);
        }
    }
    auto storage = createBuffer({.size = desc.size,
        .usage = BufferUsageBits::AccelerationStructureStorage | BufferUsageBits::ShaderDeviceAddress,
        .memoryLocation = MemoryLocation::Device, .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute});
    if (!storage) { return makeError(storage.error()); }
    const VkAccelerationStructureCreateInfoKHR info{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = (*storage)->impl_->buffer, .size = desc.size, .type = toVkAccelerationStructureType(desc.type)};
    auto resource = std::make_unique<detail::RayTracingAccelerationStructureImpl>();
    resource->device = impl_.get();
    resource->desc = desc;
    resource->storage = std::move(*storage);
    const VkResult result = impl_->functions.vkCreateAccelerationStructureKHR(impl_->device, &info, nullptr, &resource->accelerationStructure);
    if (result != VK_SUCCESS) { return makeError(resultFromVk(result).error()); }
    const VkAccelerationStructureDeviceAddressInfoKHR addressInfo{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
        .accelerationStructure = resource->accelerationStructure};
    resource->address = impl_->functions.vkGetAccelerationStructureDeviceAddressKHR(impl_->device, &addressInfo);
    if (!resource->address) { return makeError(Error::Failure); }
    return std::unique_ptr<RayTracingAccelerationStructure>(new RayTracingAccelerationStructure(std::move(resource)));
}

Result<std::unique_ptr<Buffer>> Device::createRayTracingInstanceBuffer(std::span<const RayTracingInstanceDesc> instances)
{
    std::unique_ptr<Buffer> buffer{};
    if (impl_ == nullptr || instances.size() > UINT32_MAX || instances.size() == 0) {
        return makeError(Error::InvalidArgument);
    }
    Result<> result = createBuffer(BufferDesc{
            .size = static_cast<uint64_t>(instances.size()) * sizeof(RayTracingGPUInstance),
            .structureStride = sizeof(RayTracingGPUInstance),
            .usage = BufferUsageBits::AccelerationStructureBuildInput |
                BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::HostUpload,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        }).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
    if (!result) {
        return std::unexpected(result.error());
    }
    result = writeRayTracingInstances(*buffer, instances);
    if (!result) {
        return makeError(result.error());
    }
    return buffer;
}

Result<> Device::writeRayTracingInstances(
    Buffer& buffer,
    std::span<const RayTracingInstanceDesc> instances)
{
    if (impl_ == nullptr || buffer.impl_ == nullptr || buffer.impl_->device != impl_.get() ||
        instances.size() > UINT32_MAX || instances.size() == 0 ||
        !hasFlag(buffer.desc().usage, BufferUsageBits::AccelerationStructureBuildInput) ||
        static_cast<uint64_t>(instances.size()) * sizeof(RayTracingGPUInstance) >
            buffer.desc().size) {
        return makeError(Error::InvalidArgument);
    }

    static_assert(sizeof(RayTracingGPUInstance) == sizeof(VkAccelerationStructureInstanceKHR));
    static_assert(
        offsetof(RayTracingGPUInstance, accelerationStructureReference) ==
        offsetof(VkAccelerationStructureInstanceKHR, accelerationStructureReference));
    std::vector<RayTracingGPUInstance> encoded(instances.size());
    for (uint32_t index = 0; index < instances.size(); ++index) {
        const RayTracingInstanceDesc& source = instances[index];
        if (!source.clusterBottomLevel.validate(impl_.get(), BufferUsageBits::AccelerationStructureStorage,
                impl_->physicalProperties.cluster.clusterBottomLevelByteAlignment) || source.customIndex > 0x00ffffffu ||
            source.shaderBindingTableRecordOffset > 0x00ffffffu) {
            return makeError(Error::InvalidArgument);
        }
        RayTracingGPUInstance& destination = encoded[index];
        std::memcpy(
            destination.transform,
            source.transform,
            sizeof(destination.transform));
        destination.customIndexAndMask =
            (source.customIndex & 0x00ffffffu) |
            (static_cast<uint32_t>(source.mask) << 24u);
        destination.shaderBindingTableRecordOffsetAndFlags =
            (source.shaderBindingTableRecordOffset & 0x00ffffffu) |
            (static_cast<uint32_t>(toVkInstanceFlags(source.flags)) << 24u);
        destination.accelerationStructureReference = source.clusterBottomLevel.deviceAddress();
    }

    void* mapped = buffer.map();
    if (mapped == nullptr) {
        return makeError(Error::Failure);
    }
    const uint64_t byteSize = static_cast<uint64_t>(encoded.size()) * sizeof(encoded[0]);
    std::memcpy(mapped, encoded.data(), static_cast<size_t>(byteSize));
    buffer.flush({0, byteSize});
    buffer.unmap();
    return {};
}

Result<ClusterAccelerationStructureProperties> Device::queryClusterAccelerationStructureProperties() const
{
    ClusterAccelerationStructureProperties queriedProperties{};
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    if (!impl_->capabilities.clusterAccelerationStructure) {
        return makeError(Error::Unsupported);
    }
#ifndef VK_NV_cluster_acceleration_structure
    return makeError(Error::Unsupported);
#else
    const auto& properties = impl_->physicalProperties.cluster;
    if (properties.clusterByteAlignment == 0 ||
        properties.clusterScratchByteAlignment == 0) {
        return makeError(Error::Failure);
    }
    queriedProperties = ClusterAccelerationStructureProperties{
        .clusterStorageAlignment = properties.clusterByteAlignment,
        .bottomLevelStorageAlignment = properties.clusterBottomLevelByteAlignment,
        .scratchAlignment = properties.clusterScratchByteAlignment,
        .triangleBuildInfoSize =
            sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV),
        .bottomLevelBuildInfoSize =
            sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV),
        .templateStorageAlignment = properties.clusterTemplateByteAlignment,
        .templateBoundsAlignment = properties.clusterTemplateBoundsByteAlignment,
    };
    return queriedProperties;
#endif
}

Result<ClusterAccelerationStructureBuildSizes> Device::queryClusterAccelerationStructureTriangleBuildSizes(
    const ClusterAccelerationStructureTriangleBuildSizesDesc& desc,
    ClusterAccelerationStructureDestinationMode destinationMode) const
{
    ClusterAccelerationStructureBuildSizes buildSizes{};
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    if (!impl_->capabilities.clusterAccelerationStructure) {
        return makeError(Error::Unsupported);
    }
    if (desc.maxClusterTriangleCount == 0 ||
        desc.maxClusterVertexCount == 0 ||
        desc.maxClusterUniqueGeometryCount == 0 ||
        desc.maxTotalTriangleCount == 0 ||
        desc.maxTotalVertexCount == 0 ||
        desc.maxAccelerationStructureCount == 0 ||
        desc.vertexFormat == Format::Unknown) {
        return makeError(Error::InvalidArgument);
    }
#ifndef VK_NV_cluster_acceleration_structure
    return makeError(Error::Unsupported);
#else

    if (impl_->functions.vkGetClusterAccelerationStructureBuildSizesNV == nullptr) {
        return makeError(Error::Unsupported);
    }
    const auto operation = toVkClusterTriangleOperation(desc.operation);
    if (!operation || !validClusterTriangleBuildFlags(desc.flags)) { return makeError(Error::InvalidArgument); }
    if (hasFlag(desc.flags, RayTracingAccelerationStructureBuildFlags::AllowDataAccess) &&
        !impl_->capabilities.rayTracingPositionFetch) {
        return makeError(Error::Unsupported);
    }
    const auto& properties = impl_->physicalProperties.cluster;
    if (desc.maxClusterTriangleCount > std::min(properties.maxTrianglesPerCluster, 0x1ffu) ||
        desc.maxClusterVertexCount > std::min(properties.maxVerticesPerCluster, 0x1ffu) ||
        desc.maxGeometryIndexValue > properties.maxClusterGeometryIndex || desc.maxGeometryIndexValue > 0xffffffu ||
        desc.minPositionTruncateBitCount > 32u) {
        return makeError(Error::InvalidArgument);
    }
    const VkFormat vertexFormat = toVkFormat(desc.vertexFormat);
    if (vertexFormat == VK_FORMAT_UNDEFINED) {
        return makeError(Error::InvalidArgument);
    }
    VkFormatProperties vertexFormatProperties{};
    impl_->instanceFunctions.vkGetPhysicalDeviceFormatProperties(impl_->physicalDevice, vertexFormat, &vertexFormatProperties);
    if (!(vertexFormatProperties.bufferFeatures & VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR)) {
        return makeError(Error::InvalidArgument);
    }
    VkClusterAccelerationStructureTriangleClusterInputNV triangleInput{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV,
        .vertexFormat = vertexFormat,
        .maxGeometryIndexValue = desc.maxGeometryIndexValue,
        .maxClusterUniqueGeometryCount = desc.maxClusterUniqueGeometryCount,
        .maxClusterTriangleCount = desc.maxClusterTriangleCount,
        .maxClusterVertexCount = desc.maxClusterVertexCount,
        .maxTotalTriangleCount = desc.maxTotalTriangleCount,
        .maxTotalVertexCount = desc.maxTotalVertexCount,
        .minPositionTruncateBitCount = desc.minPositionTruncateBitCount,
    };
    VkClusterAccelerationStructureInputInfoNV inputInfo{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV,
        .maxAccelerationStructureCount = desc.maxAccelerationStructureCount,
        .flags = clusterBuildFlags(impl_->capabilities, desc.flags),
        .opType = *operation,
        .opMode = destinationMode == ClusterAccelerationStructureDestinationMode::Implicit
            ? VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV
            : VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV,
        .opInput = {.pTriangleClusters = &triangleInput},
    };
    VkAccelerationStructureBuildSizesInfoKHR sizes{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
    };
    impl_->functions.vkGetClusterAccelerationStructureBuildSizesNV(impl_->device, &inputInfo, &sizes);
    buildSizes = ClusterAccelerationStructureBuildSizes{
        .accelerationStructureSize = sizes.accelerationStructureSize,
        .updateScratchSize = sizes.updateScratchSize,
        .buildScratchSize = sizes.buildScratchSize,
    };
    return buildSizes;
#endif
}

Result<ClusterAccelerationStructureBuildSizes> Device::queryClusterAccelerationStructureBottomLevelBuildSizes(
    const ClusterAccelerationStructureBottomLevelBuildSizesDesc& desc) const
{
    ClusterAccelerationStructureBuildSizes buildSizes{};
    if (impl_ == nullptr ||
        desc.maxClusterCountPerAccelerationStructure == 0 ||
        desc.maxTotalClusterCount == 0 ||
        desc.maxAccelerationStructureCount == 0) {
        return makeError(Error::InvalidArgument);
    }
    if (!impl_->capabilities.clusterAccelerationStructure) {
        return makeError(Error::Unsupported);
    }
#ifndef VK_NV_cluster_acceleration_structure
    return makeError(Error::Unsupported);
#else

    if (impl_->functions.vkGetClusterAccelerationStructureBuildSizesNV == nullptr) {
        return makeError(Error::Unsupported);
    }
    if (hasFlag(desc.flags, RayTracingAccelerationStructureBuildFlags::AllowDataAccess) &&
        !impl_->capabilities.rayTracingPositionFetch) {
        return makeError(Error::Unsupported);
    }
    VkClusterAccelerationStructureClustersBottomLevelInputNV bottomLevelInput{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV,
        .maxTotalClusterCount = desc.maxTotalClusterCount,
        .maxClusterCountPerAccelerationStructure =
            desc.maxClusterCountPerAccelerationStructure,
    };
    VkClusterAccelerationStructureInputInfoNV inputInfo{
        .sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV,
        .maxAccelerationStructureCount = desc.maxAccelerationStructureCount,
        .flags = clusterBuildFlags(impl_->capabilities, desc.flags),
        .opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV,
        .opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV,
        .opInput = {.pClustersBottomLevel = &bottomLevelInput},
    };
    VkAccelerationStructureBuildSizesInfoKHR sizes{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
    };
    impl_->functions.vkGetClusterAccelerationStructureBuildSizesNV(impl_->device, &inputInfo, &sizes);
    if (sizes.accelerationStructureSize == 0 || sizes.buildScratchSize == 0) {
        return makeError(Error::Failure);
    }
    buildSizes = ClusterAccelerationStructureBuildSizes{
        .accelerationStructureSize = sizes.accelerationStructureSize,
        .updateScratchSize = sizes.updateScratchSize,
        .buildScratchSize = sizes.buildScratchSize,
    };
    return buildSizes;
#endif
}

Result<PartitionedAccelerationStructureBuildSizes> Device::queryPartitionedAccelerationStructureBuildSizes(
    const PartitionedAccelerationStructureBuildInputs& inputs) const
{
    PartitionedAccelerationStructureBuildSizes buildSizes{};
    if (impl_ == nullptr || inputs.instanceCount == 0 ||
        inputs.partitionCount == 0 || inputs.maxInstancePerPartitionCount == 0 ||
        inputs.maxOperationCount == 0) {
        return makeError(Error::InvalidArgument);
    }
    if (!impl_->capabilities.partitionedAccelerationStructure) {
        return makeError(Error::Unsupported);
    }
#ifndef VK_NV_partitioned_acceleration_structure
    return makeError(Error::Unsupported);
#else

    if (impl_->functions.vkGetPartitionedAccelerationStructuresBuildSizesNV == nullptr) {
        return makeError(Error::Unsupported);
    }
    VkPartitionedAccelerationStructureFlagsNV partitionedFlags{
        .sType = VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_FLAGS_NV,
        .enablePartitionTranslation = inputs.allowPartitionTranslation ? VK_TRUE : VK_FALSE,
    };
    VkPartitionedAccelerationStructureInstancesInputNV inputInfo{
        .sType = VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCES_INPUT_NV,
        .pNext = &partitionedFlags,
        .flags = toVkAccelerationStructureBuildFlags(inputs.flags),
        .instanceCount = inputs.instanceCount,
        .maxInstancePerPartitionCount = inputs.maxInstancePerPartitionCount,
        .partitionCount = inputs.partitionCount,
        .maxInstanceInGlobalPartitionCount = inputs.maxInstanceInGlobalPartitionCount,
    };
    VkAccelerationStructureBuildSizesInfoKHR sizes{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
    };
    impl_->functions.vkGetPartitionedAccelerationStructuresBuildSizesNV(impl_->device, &inputInfo, &sizes);
    if (sizes.accelerationStructureSize == 0 || sizes.buildScratchSize == 0) {
        return makeError(Error::Failure);
    }
    buildSizes = PartitionedAccelerationStructureBuildSizes{
        .accelerationStructureSize = sizes.accelerationStructureSize,
        .updateScratchSize = sizes.updateScratchSize,
        .buildScratchSize = sizes.buildScratchSize,
        .operationInfoSize = static_cast<uint64_t>(inputs.maxOperationCount) *
            sizeof(VkBuildPartitionedAccelerationStructureIndirectCommandNV),
        .operationCountSize = sizeof(uint32_t),
        .instanceWriteInfoSize = static_cast<uint64_t>(inputs.instanceCount) *
            sizeof(VkPartitionedAccelerationStructureWriteInstanceDataNV),
        .instanceUpdateInfoSize = inputs.allowInstanceUpdate
            ? static_cast<uint64_t>(inputs.instanceCount) *
                sizeof(VkPartitionedAccelerationStructureUpdateInstanceDataNV)
            : 0,
        .partitionWriteInfoSize = inputs.allowPartitionTranslation
            ? static_cast<uint64_t>(inputs.partitionCount + 1u) *
                sizeof(VkPartitionedAccelerationStructureWritePartitionTranslationDataNV)
            : 0,
    };
    return buildSizes;
#endif
}

Result<std::unique_ptr<RayTracingAccelerationStructure>> Device::createRayTracingAccelerationStructure(
    const PartitionedAccelerationStructureDesc& desc)
{
    if (impl_ == nullptr || desc.sizes.accelerationStructureSize == 0 ||
        desc.sizes.operationInfoSize == 0 || desc.sizes.operationCountSize == 0) {
        return makeError(Error::InvalidArgument);
    }
    PartitionedAccelerationStructureBuildSizes expectedSizes;
    Result<> result = queryPartitionedAccelerationStructureBuildSizes(desc.inputs).transform([&](auto rhiValue) { expectedSizes = std::move(rhiValue); });
    if (!result) {
        return std::unexpected(result.error());
    }
    if (desc.sizes.accelerationStructureSize < expectedSizes.accelerationStructureSize ||
        desc.sizes.operationInfoSize < expectedSizes.operationInfoSize ||
        desc.sizes.operationCountSize < expectedSizes.operationCountSize) {
        return makeError(Error::InvalidArgument);
    }

    auto implementation = std::make_unique<detail::RayTracingAccelerationStructureImpl>();
    implementation->device = impl_.get();
    implementation->desc = RayTracingAccelerationStructureDesc{
        .type = RayTracingAccelerationStructureType::TopLevel,
        .buildFlags = desc.inputs.flags,
        .size = desc.sizes.accelerationStructureSize,
        .topLevelBackend = RayTracingTopLevelBackend::Partitioned,
    };
    implementation->partitioned = std::make_unique<detail::PartitionedTopLevelState>();
    implementation->partitioned->desc = desc;
    result = createBuffer(BufferDesc{
            .size = desc.sizes.accelerationStructureSize,
            .usage = BufferUsageBits::AccelerationStructureStorage |
                BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        }).transform([&](auto rhiValue) { implementation->storage = std::move(rhiValue); });
    if (!result) {
        return std::unexpected(result.error());
    }
    implementation->address = implementation->storage->deviceAddress();
    if (implementation->address == 0) {
        return makeError(Error::Failure);
    }
    return std::unique_ptr<RayTracingAccelerationStructure>(new RayTracingAccelerationStructure(std::move(implementation)));
}

Result<std::unique_ptr<Buffer>> Device::createPartitionedAccelerationStructureInstanceBuffer(std::span<const PartitionedAccelerationStructureInstanceDesc> instances)
{
    std::unique_ptr<Buffer> buffer{};
    if (impl_ == nullptr || instances.size() > UINT32_MAX || instances.size() == 0) {
        return makeError(Error::InvalidArgument);
    }
#ifndef VK_NV_partitioned_acceleration_structure
    return makeError(Error::Unsupported);
#else
    std::vector<VkPartitionedAccelerationStructureWriteInstanceDataNV> encoded(instances.size());
    for (uint32_t index = 0; index < instances.size(); ++index) {
        const PartitionedAccelerationStructureInstanceDesc& source = instances[index];
        if (!source.clusterBottomLevel.validate(impl_.get(), BufferUsageBits::AccelerationStructureStorage,
                impl_->physicalProperties.cluster.clusterBottomLevelByteAlignment) || source.customIndex > 0x00ffffffu ||
            source.shaderBindingTableRecordOffset > 0x00ffffffu) {
            return makeError(Error::InvalidArgument);
        }
        VkPartitionedAccelerationStructureWriteInstanceDataNV& destination = encoded[index];
        std::memcpy(destination.transform.matrix, source.transform, sizeof(source.transform));
        destination.instanceID = source.customIndex;
        destination.instanceMask = source.mask;
        destination.instanceContributionToHitGroupIndex =
            source.shaderBindingTableRecordOffset;
        destination.instanceFlags = static_cast<VkPartitionedAccelerationStructureInstanceFlagsNV>(
            toVkInstanceFlags(source.flags));
        destination.instanceIndex = source.instanceIndex;
        destination.partitionIndex = source.partitionIndex;
        destination.accelerationStructure = source.clusterBottomLevel.deviceAddress();
    }
    Result<> result = createBuffer(BufferDesc{
            .size = static_cast<uint64_t>(encoded.size()) * sizeof(encoded[0]),
            .structureStride = sizeof(encoded[0]),
            .usage = BufferUsageBits::Storage |
                BufferUsageBits::AccelerationStructureBuildInput |
                BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::HostUpload,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        }).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
    if (!result) {
        return std::unexpected(result.error());
    }
    void* mapped = buffer->map();
    if (mapped == nullptr) {
        buffer.reset();
        return makeError(Error::Failure);
    }
    const uint64_t byteSize = static_cast<uint64_t>(encoded.size()) * sizeof(encoded[0]);
    std::memcpy(mapped, encoded.data(), static_cast<size_t>(byteSize));
    buffer->flush({0, byteSize});
    buffer->unmap();
    return buffer;
#endif
}


Result<std::unique_ptr<RayTracingAccelerationStructureCompactionQueryPool>> Device::createRayTracingAccelerationStructureCompactionQueryPool(
    const RayTracingAccelerationStructureCompactionQueryPoolDesc& desc)
{
    if (impl_ == nullptr || desc.queryCount == 0) {
        return makeError(Error::InvalidArgument);
    }
    if (!impl_->capabilities.rayTracingAccelerationStructure) {
        return makeError(Error::Unsupported);
    }

    VkQueryPoolCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
        .queryCount = desc.queryCount,
    };
    VkQueryPool queryPool = VK_NULL_HANDLE;
    const VkResult result = impl_->functions.vkCreateQueryPool(impl_->device, &createInfo, nullptr, &queryPool);
    if (result != VK_SUCCESS) {
        return std::unexpected(resultFromVk(result).error());
    }

    auto queryPoolImpl =
        std::make_unique<detail::RayTracingAccelerationStructureCompactionQueryPoolImpl>();
    queryPoolImpl->device = impl_.get();
    queryPoolImpl->desc = desc;
    queryPoolImpl->queryPool = queryPool;
    return std::unique_ptr<RayTracingAccelerationStructureCompactionQueryPool>(new RayTracingAccelerationStructureCompactionQueryPool(std::move(queryPoolImpl)));
}


} // namespace metallic::render
