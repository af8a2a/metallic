#pragma once

#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/Core/ShaderHotReloadCapture.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/GAPI/Hash.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/MeshletLOD.h"
#include "Runtime/Render/Profiling/CPUPhaseTrace.h"
#include "Runtime/Render/Profiling/NvPerf.h"
#include "Runtime/Render/Profiling/WorkControlReplay.h"
#include "Runtime/Render/RenderGraph/RenderGraphAccessPlan.h"
#include "Runtime/Render/Streamer/MeshletStreamBLASAllocator.h"
#include "Runtime/Render/Streamer/MeshletStreamCLAS.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace metallic::render {

namespace meshlet_stream_detail {

inline constexpr uint64_t kImmutableMetadataUploadBatchBytes = 64ull * 1024ull * 1024ull;
inline std::atomic<uint64_t> nextShadowGeometryRevision{1};

uint64_t alignUp(uint64_t value, uint64_t alignment);
std::string resultMessage(std::string_view label, const Result<>& result);
float finiteOr(float value, float fallback);
float3 transformPoint(const float matrix[16], const float3& point);
void includeTransformedBounds(scene::Bounds& outBounds, const scene::MeshletStreamBounds& bounds, const float matrix[16]);
scene::Bounds computeDrawBounds(const scene::MeshletStreamAsset& asset);
Result<> createNamedBuffer(Device& device, const BufferDesc& desc, std::unique_ptr<Buffer>& outBuffer,
    std::string& log, std::string_view label);
Result<> createHostStorageBuffer(Device& device, uint64_t byteSize, std::unique_ptr<Buffer>& outBuffer,
    std::string& log, std::string_view label, BufferUsageBits additionalUsage = BufferUsageBits::None);
Result<> updateHostBuffer(Buffer& buffer, const void* data, uint64_t byteSize);

template<typename ValueType, typename Populate>
Result<> createAndPopulateHostStorageBuffer(
    Device& device,
    size_t valueCount,
    std::unique_ptr<Buffer>& outBuffer,
    std::string& log,
    std::string_view label,
    Populate&& populate,
    BufferUsageBits additionalUsage = BufferUsageBits::None)
{
    const uint64_t allocationCount = std::max<uint64_t>(valueCount, 1u);
    if (allocationCount > std::numeric_limits<uint64_t>::max() / sizeof(ValueType)) {
        log += std::string(label) + " byte size overflowed\n";
        return makeError(Error::OutOfMemory);
    }
    const uint64_t byteSize = allocationCount * sizeof(ValueType);
    Result<> result = createHostStorageBuffer(device, byteSize, outBuffer, log, label, additionalUsage);
    if (!result) {
        return result;
    }

    auto* values = static_cast<ValueType*>(outBuffer->map());
    if (values == nullptr) {
        log += std::string("map(") + std::string(label) + ") returned null\n";
        return makeError(Error::Failure);
    }
    if (valueCount == 0) {
        values[0] = ValueType{};
    } else {
        for (size_t index = 0; index < valueCount; ++index) {
            populate(values[index], index);
        }
    }
    outBuffer->flush({0, byteSize});
    outBuffer->unmap();
    return {};
}

template<typename ValueType, typename Populate>
Result<> createAndPopulateImmutableStorageBuffer(
    Device& device, bool deviceStorage, size_t valueCount,
    std::unique_ptr<Buffer>& outBuffer, std::vector<std::byte>* uploadData,
    std::string& log, std::string_view label, Populate&& populate,
    BufferUsageBits additionalUsage = BufferUsageBits::None)
{
    if (!deviceStorage) {
        return createAndPopulateHostStorageBuffer<ValueType>(
            device, valueCount, outBuffer, log, label, std::forward<Populate>(populate), additionalUsage);
    }
    const uint64_t allocationCount = std::max<uint64_t>(valueCount, 1u);
    if (!uploadData || allocationCount > std::numeric_limits<size_t>::max() / sizeof(ValueType)) {
        log += std::string(label) + " byte size overflowed\n";
        return makeError(Error::OutOfMemory);
    }
    const uint64_t byteSize = allocationCount * sizeof(ValueType);
    auto result = createNamedBuffer(device, BufferDesc{
        .size = byteSize,
        .structureStride = 0,
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination | additionalUsage,
        .memoryLocation = MemoryLocation::Device,
        .memoryDomain = MemoryBudgetDomain::Geometry,
    }, outBuffer, log, label);
    if (!result) { return result; }
    uploadData->resize(static_cast<size_t>(byteSize));
    for (size_t index = 0; index < valueCount; ++index) {
        ValueType value{};
        populate(value, index);
        std::memcpy(uploadData->data() + index * sizeof(ValueType), &value, sizeof(ValueType));
    }
    return {};
}

Result<> allocateAndWriteBuffer(ResourceRegistry& registry, Buffer& buffer,
    ResourceLease& outHandle, std::string& log, std::string_view label);

struct BufferTransitionRef {
    Buffer* buffer = nullptr;
    ResourceState* state = nullptr;
    bool force = false;
};

Result<> transitionBuffer(CommandBuffer& commandBuffer, Buffer& buffer, ResourceState& state,
    ResourceState nextState, bool forceBarrier = false);
SyncScope narrowStateScope(ResourceState state, PipelineStageBits shaderStages);
Result<> transitionBuffers(CommandBuffer& commandBuffer, std::span<const BufferTransitionRef> entries,
    ResourceState nextState, bool forceBarrier = false,
    PipelineStageBits generalComputeStages = PipelineStageBits::AllCommands,
    PipelineStageBits beforeShaderStages = PipelineStageBits::AllCommands);
Result<> recordMemoryBarrier(CommandBuffer& commandBuffer, SyncScope before, SyncScope after);
Result<> createSlangShaderModule(Device& device, const char* moduleName, const char* entryPoint,
    std::unique_ptr<ShaderModule>& outShader, std::string& log);

} // namespace meshlet_stream_detail

class MeshletStreamRuntime::UpdatePass {
public:
    Result<> initialize(Device& device, ResourceRegistry& registry, uint64_t updateByteSize, uint32_t frameSlots, std::string& log,
        PipelineCache* pipelineCache);
    bool ready() const
    {
        return !updateBuffers_.empty() && updateBuffers_.front() != nullptr &&
            updateHandles_.front().valid() &&
            pageTableInitKernel_.valid() && updateKernel_.valid();
    }
    ResourceLease updateHandle() const { return updateHandles_.empty() ? ResourceLease{} : updateHandles_.front(); }
    Result<> initializePageTable(
        CommandBuffer& commandBuffer,
        MeshletStreamUserPush push,
        uint32_t pageCount,
        Buffer& pageTableBuffer,
        ResourceState& pageTableState);
    Result<> apply(
        CommandBuffer& commandBuffer,
        MeshletStreamUserPush push,
        std::span<const StreamPageTablePatch> patches,
        uint32_t maxUpdatePatches,
        uint32_t frameIndex,
        Buffer& pageTableBuffer,
        ResourceState& pageTableState);
private:
    std::vector<std::unique_ptr<Buffer>> updateBuffers_;
    static constexpr uint64_t kPageTableABI = 0x4d53504754420001ull;
    Device* device_ = nullptr;
    ResourceRegistry* registry_ = nullptr;
    ComputeKernel pageTableInitKernel_;
    ComputeKernel updateKernel_;
    std::vector<ResourceLease> updateHandles_;
};

class MeshletStreamRuntime::TraversalPass {
public:
    Result<> initialize(Device& device, std::string& log, PipelineCache* pipelineCache);
    bool ready() const
    {
        return traversalShader_ != nullptr && traversalPipeline_ != nullptr;
    }
    Result<> dispatch(
        CommandBuffer& commandBuffer,
        BindlessHeap& bindlessHeap,
        const MeshletStreamUserPush& push,
        uint32_t threadCount,
        Buffer& pageTableBuffer,
        ResourceState& pageTableState,
        Buffer& requestBuffer,
        ResourceState& requestBufferState,
        PipelineStageBits beforeShaderStages,
        SyncScope trailingConsumer);
private:
    std::unique_ptr<ShaderModule> traversalShader_;
    std::unique_ptr<ComputePipeline> traversalPipeline_;
};

class MeshletStreamRuntime::ActiveBuildPass {
public:
    Result<> initialize(Device& device, std::string& log, PipelineCache* pipelineCache);
    bool ready() const
    {
        return activeBuildShader_ != nullptr && activeBuildPipeline_ != nullptr && cooperativePipeline_ != nullptr && demandPipeline_ != nullptr;
    }
    bool supportsFrontier32() const { return frontier32Pipeline_ != nullptr; }
    uint32_t subgroupSize() const { return subgroupSize_; }
    uint64_t demandShaderHash() const { return demandShader_->contentHash(); }
    uint64_t frontierShaderHash(bool wave32) const
    {
        return (wave32 ? frontier32Shader_ : cooperativeShader_)->contentHash();
    }
    Result<> dispatch(
        CommandBuffer& commandBuffer,
        BindlessHeap& bindlessHeap,
        const MeshletStreamUserPush& push,
        uint32_t threadCount,
        Buffer& activeGroupBuffer,
        ResourceState& activeGroupBufferState,
        Buffer& activeHeaderBuffer,
        ResourceState& activeHeaderBufferState,
        Buffer& pageTableBuffer,
        ResourceState& pageTableState,
        Buffer& requestBuffer,
        ResourceState& requestBufferState,
        Buffer& drawIndirectBuffer,
        ResourceState& drawIndirectBufferState,
        Buffer& traversalHeaderBuffer,
        ResourceState& traversalHeaderBufferState,
        Buffer& traversalWorkBuffer,
        ResourceState& traversalWorkBufferState,
        bool frontierWave32,
        bool synchronizeBuffers = true);
private:
    std::unique_ptr<ShaderModule> activeBuildShader_;
    std::unique_ptr<ComputePipeline> activeBuildPipeline_;
    std::unique_ptr<ShaderModule> cooperativeShader_;
    std::unique_ptr<ComputePipeline> cooperativePipeline_;
    std::unique_ptr<ShaderModule> frontier32Shader_;
    std::unique_ptr<ComputePipeline> frontier32Pipeline_;
    uint32_t subgroupSize_ = 0;
    std::unique_ptr<ShaderModule> demandShader_;
    std::unique_ptr<ComputePipeline> demandPipeline_;
};

class MeshletStreamRuntime::GPUBLASAllocator {
    static constexpr BufferUsageBits kDefaultBufferUsage = BufferUsageBits::Storage |
        BufferUsageBits::ShaderDeviceAddress | BufferUsageBits::AccelerationStructureBuildInput | BufferUsageBits::TransferSource;
public:
    uint32_t ownerCount = 0;
    uint32_t relocateBudget = 0;
    std::unique_ptr<Buffer> state, gaps, allocations, buildOwners, moveSources, moveDestinations, moveCounts;
    static constexpr size_t kPhasePipelineCount = 7u;
    std::unique_ptr<Buffer> parameters, staging, relocationStaging, scratch;
    std::array<std::unique_ptr<ShaderModule>, kPhasePipelineCount> shaders;
    std::array<std::unique_ptr<ComputePipeline>, kPhasePipelineCount> pipelines;
    std::array<Buffer*, 6> referenced{};
    static int phaseSlot(uint32_t phase);
    std::shared_ptr<bool> initialized = std::make_shared<bool>(false);
    MeshletStreamBLASAllocatorParameters parameterValues{};
    Result<> initialize(Device& device, Buffer& owners, Buffer& header, Buffer& infos,
        Buffer& sizes, Buffer& addresses, Buffer& arena, uint64_t referenceAddress, uint32_t count,
        uint64_t stagingBytes, const ClusterAccelerationStructureProperties& properties,
        uint32_t moveBudget, Buffer& priorityState,
        uint64_t importanceAddress, uint64_t priorityOrderAddress, uint64_t priorityCacheControlAddress, uint32_t referenceCapacity,
        uint32_t buildCapacity, QueueAccessBits feedbackQueueAccess, std::string& log, PipelineCache* pipelineCache);
    Result<> barrier(CommandBuffer& commandBuffer, Buffer& buffer);
    Result<> dispatch(CommandBuffer& commandBuffer, BindlessHeap& heap, uint32_t phase);
    Result<> initializeOnGPU(CommandBuffer& commands, BindlessHeap& heap);
    Result<> resetDiagnostic(uint32_t storageBytes, uint64_t priorityOrder, uint64_t priorityCacheControl);
    Result<> move(CommandBuffer& commands, Buffer& arena, uint32_t list, bool stageClean = false);
};

class MeshletStreamRuntime::BLASInputPass {
public:
    Result<> initialize(Device& device, std::string& log, PipelineCache* pipelineCache);
    bool ready() const
    {
        return blasInputShader_ != nullptr && blasInputPipeline_ != nullptr;
    }
    Result<> dispatch(
        CommandBuffer& commandBuffer,
        BindlessHeap& bindlessHeap,
        const MeshletStreamUserPush& push,
        uint32_t threadCount,
        Buffer& activeGroupBuffer,
        ResourceState& activeGroupBufferState,
        Buffer& activeHeaderBuffer,
        ResourceState& activeHeaderBufferState,
        Buffer& blasHeaderBuffer,
        ResourceState& blasHeaderBufferState,
        Buffer& instanceBlasBuffer,
        ResourceState& instanceBlasBufferState,
        Buffer& blasBuildInfoBuffer,
        ResourceState& blasBuildInfoBufferState,
        Buffer& blasClusterReferenceBuffer,
        ResourceState& blasClusterReferenceBufferState,
        bool oneWorkgroupPerItem = false);
private:
    std::unique_ptr<ShaderModule> blasInputShader_;
    std::unique_ptr<ComputePipeline> blasInputPipeline_;
};

// One generation of terminal roots. Static runtimes release the workspace when
// all roots are accepted; dynamic geometry retains it for in-place rebuilds.
// A recorded build holds the workspace independently until its submission retires.
struct MeshletStreamRuntime::FallbackBLASBuild {
    struct Workspace {
        std::unique_ptr<Buffer> references, scratch, infos, destinations;
        std::unique_ptr<Buffer> metadata, pages, count, selected; // GPU allocation only
    };
    struct Allocation {
        std::weak_ptr<void> lifetime;
        uint64_t bytes;
    };
    std::shared_ptr<Workspace> workspace;
    std::vector<Allocation> allocations;
    size_t remainingPrimitives = 0;
    uint64_t totalReferences = 0;
    uint64_t scratchBytes = 0;
    uint64_t scratchAlignment = 1;
    bool retainForDynamicGeometry = false;
};

class MeshletStreamRuntime::GPUFallbackPass {
public:
    struct Push {
        uint32_t metadata, pages, clasPages, clasAddresses, references, infos;
        uint32_t destinations, count, selected, published, primitiveCount, phase;
        uint64_t referenceAddress, storageAddress;
    };
    static_assert(sizeof(Push) == 64);
    Result<> initialize(Device& device, std::string& log);
    Result<> populateWorkspace(MeshletStreamRuntime& runtime, Device& device,
        FallbackBLASBuild::Workspace& workspace, std::string& log);
    Result<> record(MeshletStreamRuntime& runtime, CommandBuffer& commands);
private:
    static constexpr uint64_t kABI = 0x434c415346414c01ull;
    Device* device_ = nullptr;
    ComputeKernel kernel_;
    uint32_t primitiveCount_ = 0, totalReferences_ = 0, maxReferences_ = 0;
};

class MeshletStreamRuntime::TLASInputPass {
public:
    Result<> initialize(Device& device, std::string& log, PipelineCache* pipelineCache);
    bool ready() const
    {
        return tlasInputShader_ != nullptr && tlasInputPipeline_ != nullptr;
    }
    Result<> dispatch(
        CommandBuffer& commandBuffer,
        BindlessHeap& bindlessHeap,
        const MeshletStreamUserPush& push,
        uint32_t threadCount,
        Buffer& instanceBlasBuffer,
        ResourceState& instanceBlasBufferState,
        Buffer& tlasInstanceBuffer,
        ResourceState& tlasInstanceBufferState);
private:
    std::unique_ptr<ShaderModule> tlasInputShader_;
    std::unique_ptr<ComputePipeline> tlasInputPipeline_;
};

} // namespace metallic::render
