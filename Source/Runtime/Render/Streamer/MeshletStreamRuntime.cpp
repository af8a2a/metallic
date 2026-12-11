#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/GAPI/Hash.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Profiling/WorkControlReplay.h"
#include "Runtime/Render/Profiling/NvPerf.h"
#include "Runtime/Render/MeshletLOD.h"
#include "Runtime/Render/Profiling/CPUPhaseTrace.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/RenderGraph/RenderGraphAccessPlan.h"

#include "Runtime/Render/Streamer/MeshletStreamCLAS.h"
#include "Runtime/Render/Streamer/MeshletStreamBLASAllocator.h"
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Core/ShaderHotReloadCapture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <spdlog/spdlog.h>

namespace metallic::render {
namespace {

inline constexpr uint64_t kImmutableMetadataUploadBatchBytes = 64ull * 1024ull * 1024ull;
std::atomic<uint64_t> nextShadowGeometryRevision{1};

uint64_t alignUp(uint64_t value, uint64_t alignment)
{
    if (alignment <= 1) {
        return value;
    }
    return ((value + alignment - 1) / alignment) * alignment;
}

std::string resultMessage(std::string_view label, const Result<>& result)
{
    std::string message(label);
    message += " returned ";
    message += resultToString(result);
    return message;
}

float finiteOr(float value, float fallback)
{
    return std::isfinite(value) ? value : fallback;
}

float3 transformPoint(const float matrix[16], const float3& point)
{
    return float3(
        matrix[0] * point.x + matrix[4] * point.y + matrix[8] * point.z + matrix[12],
        matrix[1] * point.x + matrix[5] * point.y + matrix[9] * point.z + matrix[13],
        matrix[2] * point.x + matrix[6] * point.y + matrix[10] * point.z + matrix[14]);
}

void includeTransformedBounds(scene::Bounds& outBounds, const scene::MeshletStreamBounds& bounds, const float matrix[16])
{
    if (bounds.valid == 0) {
        return;
    }
    const float3 minBounds(bounds.min[0], bounds.min[1], bounds.min[2]);
    const float3 maxBounds(bounds.max[0], bounds.max[1], bounds.max[2]);
    for (uint32_t z = 0; z < 2; ++z) {
        for (uint32_t y = 0; y < 2; ++y) {
            for (uint32_t x = 0; x < 2; ++x) {
                const float3 corner(
                    x == 0 ? minBounds.x : maxBounds.x,
                    y == 0 ? minBounds.y : maxBounds.y,
                    z == 0 ? minBounds.z : maxBounds.z);
                outBounds.include(transformPoint(matrix, corner));
            }
        }
    }
}

scene::Bounds computeDrawBounds(const scene::MeshletStreamAsset& asset)
{
    scene::Bounds bounds;
    const std::span<const scene::MeshletStreamPrimitiveInfo> primitives = asset.primitives();
    for (const scene::MeshletStreamInstanceInfo& instance : asset.instances()) {
        if (instance.primitiveIndex >= primitives.size()) {
            continue;
        }
        includeTransformedBounds(bounds, primitives[instance.primitiveIndex].bounds, instance.worldMatrix);
    }
    return bounds;
}

Result<> createNamedBuffer(
    Device& device,
    const BufferDesc& desc,
    std::unique_ptr<Buffer>& outBuffer,
    std::string& log,
    std::string_view label)
{
    BufferDesc shared = desc;
    if (hasFlag(shared.usage, BufferUsageBits::Storage) ||
        hasFlag(shared.usage, BufferUsageBits::AccelerationStructureStorage)) {
        shared.queueAccess = shared.queueAccess | QueueAccessBits::Graphics | QueueAccessBits::Compute;
    }
    Result<> result = device.createBuffer(shared).transform([&](auto rhiValue) { outBuffer = std::move(rhiValue); });
    if (!result || outBuffer == nullptr) {
        log += resultMessage(std::string("createBuffer(") + std::string(label) + ")", result);
        log += '\n';
        return result ? makeError(Error::Failure) : result;
    }
    return {};
}

Result<> createHostStorageBuffer(
    Device& device,
    uint64_t byteSize,
    std::unique_ptr<Buffer>& outBuffer,
    std::string& log,
    std::string_view label,
    BufferUsageBits additionalUsage = BufferUsageBits::None)
{
    return createNamedBuffer(
        device,
        BufferDesc{
            .size = byteSize,
            .structureStride = 0,
            .usage = BufferUsageBits::Storage | additionalUsage,
            .memoryLocation = MemoryLocation::HostUpload,
        },
        outBuffer,
        log,
        label);
}

Result<> updateHostBuffer(Buffer& buffer, const void* data, uint64_t byteSize)
{
    if (byteSize > buffer.desc().size || (byteSize > 0 && data == nullptr)) {
        return makeError(Error::InvalidArgument);
    }
    void* mapped = buffer.map();
    if (mapped == nullptr) {
        return makeError(Error::Failure);
    }
    if (byteSize > 0) {
        std::memcpy(mapped, data, static_cast<size_t>(byteSize));
        buffer.flush({0, byteSize});
    }
    buffer.unmap();
    return {};
}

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
    ResourceLease& outHandle, std::string& log, std::string_view label)
{
    auto result = registry.storageBuffer(buffer).transform([&](auto value) { outHandle = std::move(value); });
    if (!result) { log += resultMessage(std::string("register buffer ") + std::string(label), result); }
    return result;
}

struct BufferTransitionRef {
    Buffer* buffer = nullptr;
    ResourceState* state = nullptr;
    bool force = false;
};

Result<> transitionBuffer(
    CommandBuffer& commandBuffer,
    Buffer& buffer,
    ResourceState& state,
    ResourceState nextState,
    bool forceBarrier = false)
{
    if (!forceBarrier && state == nextState) {
        return {};
    }
    BufferBarrierDesc barrier{
        .buffer = &buffer,
        .before = resourceSyncScope(state, PipelineStageBits::AllCommands),
        .after = resourceSyncScope(nextState, PipelineStageBits::AllCommands),
        .range = {.offset = 0, .size = buffer.desc().size},
    };
    if (auto commandResult = commandBuffer.synchronize(BarrierDesc{
        .buffers = {&barrier, 1},
    }); !commandResult) { return commandResult; }
    state = nextState;
    return {};
}

constexpr SyncScope narrowStateScope(ResourceState state, PipelineStageBits shaderStages)
{
    switch (state) {
    case ResourceState::Undefined:
    case ResourceState::Present: return {};
    case ResourceState::General: return {shaderStages, AccessBits::ShaderRead | AccessBits::ShaderWrite};
    case ResourceState::ShaderRead: return {shaderStages, AccessBits::ShaderRead};
    case ResourceState::IndirectArgument: return {PipelineStageBits::DrawIndirect, AccessBits::IndirectRead};
    case ResourceState::TransferSource: return {PipelineStageBits::Transfer, AccessBits::TransferRead};
    case ResourceState::TransferDestination: return {PipelineStageBits::Transfer, AccessBits::TransferWrite};
    default: return resourceSyncScope(state, shaderStages);
    }
}

Result<> transitionBuffers(
    CommandBuffer& commandBuffer,
    std::span<const BufferTransitionRef> entries,
    ResourceState nextState,
    bool forceBarrier = false,
    PipelineStageBits generalComputeStages = PipelineStageBits::AllCommands,
    PipelineStageBits beforeShaderStages = PipelineStageBits::AllCommands)
{
    std::array<BufferBarrierDesc, 16> barriers{};
    uint32_t count = 0;
    const bool narrow = generalComputeStages != PipelineStageBits::AllCommands;
    const SyncScope after = (nextState == ResourceState::General && narrow)
        ? SyncScope{generalComputeStages, AccessBits::ShaderRead | AccessBits::ShaderWrite}
        : narrow
            ? narrowStateScope(nextState, generalComputeStages)
            : resourceSyncScope(nextState, PipelineStageBits::AllCommands);
    for (const auto& entry : entries) {
        if (!entry.buffer || !entry.state || (!forceBarrier && !entry.force && *entry.state == nextState)) {
            continue;
        }
        assert(count < barriers.size());
        barriers[count++] = BufferBarrierDesc{
            .buffer = entry.buffer,
            .before = beforeShaderStages != PipelineStageBits::AllCommands
                ? narrowStateScope(*entry.state, beforeShaderStages)
                : resourceSyncScope(*entry.state, PipelineStageBits::AllCommands),
            .after = after,
            .range = {.offset = 0, .size = entry.buffer->desc().size},
        };
    }
    if (count == 0) {
        return {};
    }
    if (auto commandResult = commandBuffer.synchronize(BarrierDesc{
        .buffers = {barriers.data(), count},
    }); !commandResult) { return commandResult; }
    for (const auto& entry : entries) {
        if (entry.buffer && entry.state && (forceBarrier || entry.force || *entry.state != nextState)) {
            *entry.state = nextState;
        }
    }
    return {};
}

Result<> recordMemoryBarrier(
    CommandBuffer& commandBuffer,
    SyncScope before,
    SyncScope after)
{
    const MemoryBarrierDesc barrier{.before = before, .after = after};
    return commandBuffer.synchronize(BarrierDesc{.memory = {&barrier, 1}});
}

Result<> createSlangShaderModule(
    Device& device,
    const char* moduleName,
    const char* entryPoint,
    std::unique_ptr<ShaderModule>& outShader,
    std::string& log)
{
    ShaderCompileResult compileResult;
    Result<> result = ShaderRegistry::instance().getShader(SlangShaderDesc{
            .moduleName = moduleName,
            .entryPointName = entryPoint,
            .searchPath = kMeshletStreamShaderSearchPath,
        }, compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
    if (!result) {
        log += "compileSlangShaderToSpirv(";
        log += moduleName;
        log += ".";
        log += entryPoint;
        log += ") returned ";
        log += resultToString(result);
        if (!compileResult.diagnostics.empty()) {
            log += ": ";
            log += compileResult.diagnostics;
        }
        log += '\n';
        return result;
    }

    const std::string shaderDebugName = std::string(moduleName) + "." + entryPoint;
    result = ShaderRegistry::instance().getShaderModule(device, ShaderModuleDesc{
        .spirv = compileResult.spirv,
        .debugName = shaderDebugName.c_str(),
    }).transform([&](auto rhiValue) { outShader = std::move(rhiValue); });
    if (!result || outShader == nullptr) {
        log += resultMessage("createShaderModule", result);
        log += '\n';
        return result ? makeError(Error::Failure) : result;
    }
    return {};
}

} // namespace

class MeshletStreamRuntime::UpdatePass {
public:
    Result<> initialize(Device& device, ResourceRegistry& registry, uint64_t updateByteSize, uint32_t frameSlots, std::string& log,
        PipelineCache* pipelineCache)
    {
        if (updateByteSize == 0 || frameSlots == 0) {
            return makeError(Error::InvalidArgument);
        }
        Result<> result;
        updateBuffers_.resize(frameSlots);
        updateHandles_.resize(frameSlots);
        for (uint32_t slot = 0; slot < frameSlots; ++slot) {
            result = createHostStorageBuffer(device, updateByteSize, updateBuffers_[slot], log, "MeshletStreamRuntime update");
            if (!result) { return result; }
            result = allocateAndWriteBuffer(registry, *updateBuffers_[slot], updateHandles_[slot], log, "meshlet stream update");
            if (!result) { return result; }
        }

        device_ = &device;
        registry_ = &registry;
        auto initializeKernel = [&](const char* entry, ComputeKernel& kernel) -> Result<> {
            auto shader = ShaderRegistry::instance().getShader({
                .moduleName = kMeshletStreamShaderModuleName,
                .entryPointName = entry,
                .searchPath = kMeshletStreamShaderSearchPath,
            }, log);
            if (!shader) { return makeError(shader.error()); }
            return kernel.initialize(device, {
                .spirv = shader->spirv,
                .parameters = parameterAbi<MeshletStreamUserPush>(kPageTableABI, ParameterTransport::InlinePush),
                .debugName = entry,
                .pipelineCache = pipelineCache,
            }, log);
        };
        result = initializeKernel(kMeshletStreamPageTableInitEntryPoint, pageTableInitKernel_);
        if (!result) { return result; }
        result = initializeKernel(kMeshletStreamUpdateEntryPoint, updateKernel_);
        if (!result) { return result; }
        return {};
    }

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
        ResourceState& pageTableState)
    {
        if (!ready() || pageCount == 0) {
            return makeError(Error::Failure);
        }
        constexpr uint32_t kMaxDispatchGroupsPerDimension = 65535u;
        const uint32_t totalGroups = (pageCount - 1u) / 64u + 1u;
        const uint32_t groupCountX = std::min(totalGroups, kMaxDispatchGroupsPerDimension);
        const uint32_t groupCountY =
            (totalGroups + kMaxDispatchGroupsPerDimension - 1u) / kMaxDispatchGroupsPerDimension;

        push.activeBuildPhase = pageCount;
        if (auto commandResult = transitionBuffer(commandBuffer, pageTableBuffer, pageTableState, ResourceState::General); !commandResult) { return commandResult; }
        ParameterWriter writer(*device_, *registry_, RenderFrameContext::from(commandBuffer));
        auto parameters = writer.encode(push, kPageTableABI, ParameterTransport::InlinePush);
        if (!parameters) { return makeError(parameters.error()); }
        if (auto dispatched = pageTableInitKernel_.dispatch(commandBuffer, *parameters, groupCountX, groupCountY); !dispatched) { return dispatched; }
        if (auto commandResult = transitionBuffer(commandBuffer, pageTableBuffer, pageTableState, ResourceState::General, true); !commandResult) { return commandResult; }
        return {};
    }

    Result<> apply(
        CommandBuffer& commandBuffer,
        MeshletStreamUserPush push,
        std::span<const StreamPageTablePatch> patches,
        uint32_t maxUpdatePatches,
        uint32_t frameIndex,
        Buffer& pageTableBuffer,
        ResourceState& pageTableState)
    {
        if (patches.empty()) {
            return {};
        }
        if (!ready() || patches.size() > maxUpdatePatches) {
            return makeError(Error::Failure);
        }

        const uint32_t patchCount = static_cast<uint32_t>(patches.size());
        uint32_t unloadPatchCount = 0;
        for (const StreamPageTablePatch& patch : patches) {
            if (streamPageTablePatchState(patch) == MeshletStreamPageResidencyState::Unloaded) {
                ++unloadPatchCount;
            }
        }

        const uint32_t slot = metallic::render::RenderFrameContext::from(commandBuffer) ? metallic::render::RenderFrameContext::from(commandBuffer)->slotIndex() :
            frameIndex % static_cast<uint32_t>(updateBuffers_.size());
        if (slot >= updateBuffers_.size()) { return makeError(Error::InvalidArgument); }
        auto& updateBuffer = *updateBuffers_[slot];
        auto retained = commandBuffer.retainResource(updateBuffers_[slot]->retainAllocation());
        if (!retained) { return retained; }
        push.updateBuffer = updateHandles_[slot].shaderIndex();
        void* mapped = updateBuffer.map();
        if (mapped == nullptr) {
            return makeError(Error::Failure);
        }
        auto* header = static_cast<StreamUpdateBufferHeader*>(mapped);
        *header = StreamUpdateBufferHeader{
            .patchUnloadPageCount = unloadPatchCount,
            .patchPageCount = patchCount,
            .frameIndex = frameIndex,
        };
        auto* patchData = reinterpret_cast<StreamPageTablePatch*>(
            static_cast<uint8_t*>(mapped) + sizeof(StreamUpdateBufferHeader));
        uint32_t writeIndex = 0;
        for (const StreamPageTablePatch& patch : patches) {
            if (streamPageTablePatchState(patch) == MeshletStreamPageResidencyState::Unloaded) {
                patchData[writeIndex++] = patch;
            }
        }
        for (const StreamPageTablePatch& patch : patches) {
            if (streamPageTablePatchState(patch) != MeshletStreamPageResidencyState::Unloaded) {
                patchData[writeIndex++] = patch;
            }
        }
        updateBuffer.flush({0, sizeof(StreamUpdateBufferHeader) + static_cast<uint64_t>(patchCount) * sizeof(StreamPageTablePatch)});
        updateBuffer.unmap();

        if (auto commandResult = transitionBuffer(commandBuffer, pageTableBuffer, pageTableState, ResourceState::General); !commandResult) { return commandResult; }
        ParameterWriter writer(*device_, *registry_, RenderFrameContext::from(commandBuffer));
        if (auto used = writer.use(updateHandles_[slot]); !used) { return used; }
        auto parameters = writer.encode(push, kPageTableABI, ParameterTransport::InlinePush);
        if (!parameters) { return makeError(parameters.error()); }
        if (auto dispatched = updateKernel_.dispatch(commandBuffer, *parameters, (patchCount + 63u) / 64u, 1); !dispatched) { return dispatched; }
        if (auto commandResult = transitionBuffer(commandBuffer, pageTableBuffer, pageTableState, ResourceState::General, true); !commandResult) { return commandResult; }
        return {};
    }

private:
    std::vector<std::unique_ptr<Buffer>> updateBuffers_;
    // Same inline wire layout as the stream shaders; kernel packets retain executable state.
    static constexpr uint64_t kPageTableABI = 0x4d53504754420001ull;
    Device* device_ = nullptr;
    ResourceRegistry* registry_ = nullptr;
    ComputeKernel pageTableInitKernel_;
    ComputeKernel updateKernel_;
    std::vector<ResourceLease> updateHandles_;
};

class MeshletStreamRuntime::TraversalPass {
public:
    Result<> initialize(Device& device, std::string& log, PipelineCache* pipelineCache)
    {
        Result<> result = createSlangShaderModule(
            device,
            kMeshletStreamShaderModuleName,
            kMeshletStreamTraversalEntryPoint,
            traversalShader_,
            log);
        if (!result) {
            return result;
        }

        result = ShaderRegistry::instance().getComputePipeline(device, ComputePipelineDesc{
            .computeShader = {traversalShader_.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
            .pipelineCache = pipelineCache,
        }).transform([&](auto rhiValue) { traversalPipeline_ = std::move(rhiValue); });
        if (!result || traversalPipeline_ == nullptr) {
            log += resultMessage("createComputePipeline(MeshletStreamRuntime traversal)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }
        return {};
    }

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
        SyncScope trailingConsumer)
    {
        if (threadCount == 0) {
            return {};
        }
        if (!ready()) {
            return makeError(Error::Failure);
        }

        if (auto commandResult = transitionBuffers(commandBuffer, {{
            {&pageTableBuffer, &pageTableState},
            {&requestBuffer, &requestBufferState},
        }}, ResourceState::General, false, PipelineStageBits::ComputeShader, beforeShaderStages); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.bindBindlessHeap(bindlessHeap); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.bindExecution((traversalPipeline_)->execution(), &push, sizeof(push)); !commandResult) { return commandResult; }
        const uint64_t groups = (uint64_t(threadCount) + 63u) / 64u;
        if (auto commandResult = commandBuffer.dispatch(static_cast<uint32_t>(std::min<uint64_t>(groups, 65535u)),
            static_cast<uint32_t>((groups + 65534u) / 65535u), 1); !commandResult) { return commandResult; }
        if (trailingConsumer.stages == PipelineStageBits::None) {
            return {};
        }
        return recordMemoryBarrier(commandBuffer,
            {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            trailingConsumer);
    }

private:
    std::unique_ptr<ShaderModule> traversalShader_;
    std::unique_ptr<ComputePipeline> traversalPipeline_;
};

class MeshletStreamRuntime::ActiveBuildPass {
public:
    Result<> initialize(Device& device, std::string& log, PipelineCache* pipelineCache)
    {
        profiling::CPUPhase phase("streamInit.activeShader");
        Result<> result = createSlangShaderModule(
            device,
            kMeshletStreamShaderModuleName,
            kMeshletStreamActiveBuildEntryPoint,
            activeBuildShader_,
            log);
        if (!result) {
            return result;
        }

        phase.next("streamInit.activePipeline");
        result = ShaderRegistry::instance().getComputePipeline(device, ComputePipelineDesc{
            .computeShader = {activeBuildShader_.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
            .pipelineCache = pipelineCache,
        }).transform([&](auto rhiValue) { activeBuildPipeline_ = std::move(rhiValue); });
        if (!result || activeBuildPipeline_ == nullptr) {
            log += resultMessage("createComputePipeline(MeshletStreamRuntime active build)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }
        phase.next("streamInit.cooperativeShader");
        result = createSlangShaderModule(device, kMeshletStreamShaderModuleName,
            kMeshletStreamCooperativeBuildEntryPoint, cooperativeShader_, log);
        if (!result) { return result; }
        phase.next("streamInit.cooperativePipeline");
        result = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {cooperativeShader_.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
            .pipelineCache = pipelineCache,
        }).transform([&](auto rhiValue) { cooperativePipeline_ = std::move(rhiValue); });
        if (!result) {
            log += resultMessage("createComputePipeline(MeshletStreamRuntime cooperative LOD)", result);
            return result;
        }
        result = createSlangShaderModule(device, kMeshletStreamShaderModuleName,
            kMeshletStreamDemandEntryPoint, demandShader_, log);
        if (!result) { return result; }
        result = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {demandShader_.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
            .pipelineCache = pipelineCache,
        }).transform([&](auto rhiValue) { demandPipeline_ = std::move(rhiValue); });
        if (!result) { return result; }
        const auto& caps = device.capabilities();
        subgroupSize_ = caps.subgroupSize;
        if (caps.computeSubgroupBallotArithmetic && caps.subgroupSize == 32u &&
            caps.minSubgroupSize == 32u && caps.maxSubgroupSize == 32u) {
            phase.next("streamInit.frontier32Shader");
            result = createSlangShaderModule(device, kMeshletStreamShaderModuleName,
                kMeshletStreamCooperativeBuild32EntryPoint, frontier32Shader_, log);
            if (!result) { return result; }
            phase.next("streamInit.frontier32Pipeline");
            result = ShaderRegistry::instance().getComputePipeline(device, {
                .computeShader = {frontier32Shader_.get(), "main"},
                .usesBindlessHeap = true,
                .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
                .pipelineCache = pipelineCache,
            }).transform([&](auto value) { frontier32Pipeline_ = std::move(value); });
            if (!result) { return result; }
        }
        phase.next("streamInit.lodCacheStatus");
        spdlog::info("[MeshletStreamRuntime] LOD PSO cache enabled={} activeHit={} cooperativeHit={}",
            pipelineCache != nullptr, activeBuildPipeline_->pipelineCacheHit(), cooperativePipeline_->pipelineCacheHit());
        return {};
    }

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
        bool synchronizeBuffers = true)
    {
        if (threadCount == 0) {
            return {};
        }
        if (!ready()) {
            return makeError(Error::Failure);
        }

        if (synchronizeBuffers) {
            if (auto commandResult = transitionBuffers(commandBuffer, {{
                {&activeGroupBuffer, &activeGroupBufferState},
                {&activeHeaderBuffer, &activeHeaderBufferState},
                {&pageTableBuffer, &pageTableState},
                {&requestBuffer, &requestBufferState},
                {&drawIndirectBuffer, &drawIndirectBufferState},
                {&traversalHeaderBuffer, &traversalHeaderBufferState},
                {&traversalWorkBuffer, &traversalWorkBufferState},
            }}, ResourceState::General, false, PipelineStageBits::ComputeShader); !commandResult) { return commandResult; }
        }
        if (auto commandResult = commandBuffer.bindBindlessHeap(bindlessHeap); !commandResult) { return commandResult; }
        const bool cooperative = push.activeBuildPhase == kMeshletStreamActiveBuildFrontierPhase ||
            push.activeBuildPhase == kMeshletStreamActiveBuildEmitPhase ||
            push.activeBuildPhase == kMeshletStreamActiveBuildPrefetchPhase ||
            push.activeBuildPhase == kMeshletStreamActiveBuildClearPhase ||
            push.activeBuildPhase == kMeshletStreamActiveBuildMaskPhase;
        const bool demand = push.activeBuildPhase == kMeshletStreamActiveBuildDemandPhase ||
            push.activeBuildPhase == kMeshletStreamActiveBuildDemandResetPhase;
        const bool useWave32 = frontierWave32 &&
            (push.activeBuildPhase == kMeshletStreamActiveBuildFrontierPhase ||
             push.activeBuildPhase == kMeshletStreamActiveBuildEmitPhase);
        const auto& pipeline = useWave32
            ? frontier32Pipeline_ : demand ? demandPipeline_ : cooperative ? cooperativePipeline_ : activeBuildPipeline_;
        if (auto commandResult = commandBuffer.bindExecution(pipeline->execution(), &push, sizeof(push)); !commandResult) { return commandResult; }
        const uint32_t groups = cooperative ? threadCount : threadCount / 64u + (threadCount % 64u != 0u ? 1u : 0u);
        {
            std::optional<profiling::NvPerfRange> counterRange;
            if (profiling::nvPerfPassActive()) {
                const char* rangeName = push.activeBuildPhase == kMeshletStreamActiveBuildClearPhase ? "Streaming/Seed"
                    : push.activeBuildPhase == kMeshletStreamActiveBuildDemandPhase ? "Streaming/Demand"
                    : push.activeBuildPhase == kMeshletStreamActiveBuildFrontierPhase ? "Streaming/Frontier" : nullptr;
                if (rangeName) {
                    const bool wave32 = frontierWave32 && push.activeBuildPhase == kMeshletStreamActiveBuildFrontierPhase;
                    const auto* shader = demand ? demandShader_.get() : wave32 ? frontier32Shader_.get() : cooperativeShader_.get();
                    const nlohmann::json identity{
                        {"phase", push.activeBuildPhase}, {"threadCount", threadCount},
                        {"dispatchXYZ", {std::min(groups, 65535u), (groups + 65534u) / 65535u, 1u}},
                        {"module", kMeshletStreamShaderModuleName},
                        {"entryPoint", demand ? kMeshletStreamDemandEntryPoint : wave32 ? kMeshletStreamCooperativeBuild32EntryPoint : kMeshletStreamCooperativeBuildEntryPoint},
                        {"spirvHash", std::to_string(shader->contentHash())}, {"workgroupSize", wave32 ? 32u : 64u},
                        {"subgroupSize", subgroupSize_},
                        {"queue", "graphics"}, {"scope", "production-dispatch-only-excludes-barriers"}};
                    counterRange.emplace(commandBuffer, rangeName, identity);
                }
            }
            if (auto commandResult = commandBuffer.dispatch(std::min(groups, 65535u), (groups + 65534u) / 65535u, 1); !commandResult) { return commandResult; }
        }
        if (synchronizeBuffers) {
            if (auto commandResult = recordMemoryBarrier(commandBuffer,
                {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite});
                !commandResult) { return commandResult; }
        }
        return {};
    }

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

    static int phaseSlot(uint32_t phase)
    {
        switch (phase) {
        case 0u: return 0;
        case 1u: return 1;
        case 2u: return 2;
        case 3u: return 3;
        case 5u: return 4;
        case 6u: return 5;
        case 8u: return 6;
        default: return -1;
        }
    }
    std::shared_ptr<bool> initialized = std::make_shared<bool>(false);
    MeshletStreamBLASAllocatorParameters parameterValues{};

    Result<> initialize(Device& device, Buffer& owners, Buffer& header, Buffer& infos,
        Buffer& sizes, Buffer& addresses, Buffer& arena, uint64_t referenceAddress, uint32_t count,
        uint64_t stagingBytes, const ClusterAccelerationStructureProperties& properties,
        uint32_t moveBudget, Buffer& priorityState,
        uint64_t importanceAddress, uint64_t priorityOrderAddress, uint64_t priorityCacheControlAddress, uint32_t referenceCapacity,
        uint32_t buildCapacity, QueueAccessBits feedbackQueueAccess, std::string& log, PipelineCache* pipelineCache)
    {
        ownerCount = count;
        relocateBudget = moveBudget;
        referenced = {&owners, &header, &infos, &sizes, &addresses, &priorityState};
        const auto buffer = [&](uint64_t bytes, std::unique_ptr<Buffer>& output, std::string_view label,
                                MemoryLocation location = MemoryLocation::Device,
                                BufferUsageBits usage = kDefaultBufferUsage,
                                QueueAccessBits queueAccess = QueueAccessBits::Graphics) {
            return createNamedBuffer(device, {.size = bytes, .usage = usage, .memoryLocation = location, .queueAccess = queueAccess},
                output, log, label);
        };
        Result<> result;
        const uint64_t nodeCount = uint64_t(count) * 4u + 1u;
        if (nodeCount > UINT32_MAX) { return makeError(Error::OutOfMemory); }
        if (!(result = buffer(kBLASAllocatorStateWords * 4u, state, "BLAS allocator state",
                MemoryLocation::Device, kDefaultBufferUsage, feedbackQueueAccess)) ||
            !(result = buffer(nodeCount * sizeof(MeshletStreamBLASAllocatorGap), gaps, "BLAS allocator gaps")) ||
            !(result = buffer(uint64_t(count) * sizeof(MeshletStreamBLASAllocatorAllocation), allocations, "BLAS allocations")) ||
            !(result = buffer(uint64_t(count) * 4u, buildOwners, "BLAS build owners")) ||
            !(result = buffer(uint64_t(count) * 16u, moveSources, "BLAS move sources")) ||
            !(result = buffer(uint64_t(count) * 16u, moveDestinations, "BLAS move destinations", MemoryLocation::Device,
                BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress | BufferUsageBits::AccelerationStructureStorage)) ||
            !(result = buffer(8u, moveCounts, "BLAS move counts")) ||
            !(result = buffer(sizeof(MeshletStreamBLASAllocatorParameters), parameters,
                "BLAS allocator parameters", MemoryLocation::HostUpload))) { return result; }
        if (!(result = buffer(stagingBytes, staging, "BLAS implicit build staging", MemoryLocation::Device,
                BufferUsageBits::AccelerationStructureStorage | BufferUsageBits::ShaderDeviceAddress))) { return result; }
        if (moveBudget != 0u && !(result = buffer(moveBudget, relocationStaging, "BLAS relocation staging",
                MemoryLocation::Device, BufferUsageBits::AccelerationStructureStorage |
                    BufferUsageBits::ShaderDeviceAddress))) { return result; }
        auto moveSizes = device.queryClusterAccelerationStructureMoveSizes(count,
            std::max<uint64_t>(arena.desc().size, moveBudget), ClusterAccelerationStructureObjectType::BottomLevel);
        if (!moveSizes) { return makeError(moveSizes.error()); }
        if (!(result = buffer(moveSizes->updateScratchSize + properties.scratchAlignment,
                scratch, "BLAS move scratch"))) { return result; }
        const MeshletStreamBLASAllocatorParameters params{
            state->deviceAddress(), gaps->deviceAddress(), allocations->deviceAddress(), owners.deviceAddress(),
            header.deviceAddress(), infos.deviceAddress(), buildOwners->deviceAddress(), sizes.deviceAddress(),
            addresses.deviceAddress(), moveSources->deviceAddress(), moveDestinations->deviceAddress(), moveCounts->deviceAddress(),
            referenceAddress, arena.deviceAddress(), count, uint32_t(properties.bottomLevelStorageAlignment),
            uint32_t(arena.desc().size), moveBudget, uint32_t(nodeCount), std::min(count, 256u), 0u, 0u,
            relocationStaging ? relocationStaging->deviceAddress() : 0u,
            priorityOrderAddress, importanceAddress, referenceCapacity, buildCapacity, priorityCacheControlAddress};
        if (!(result = updateHostBuffer(*parameters, &params, sizeof(params)))) { return result; }
        parameterValues = params;
        static constexpr std::array<const char*, kPhasePipelineCount> kPhaseEntries{
            "allocatorInitMain",
            "allocatorReleaseMain",
            "allocatorAllocateMain",
            "allocatorCommitMain",
            "allocatorDiffMain",
            "allocatorPrepareMain",
            "allocatorFinishMain",
        };
        for (size_t slot = 0; slot < kPhasePipelineCount; ++slot) {
            ShaderCompileResult compiled;
            result = ShaderRegistry::instance().getShader({.moduleName = "Features/GPUDriven/StreamBLASAllocator",
                .entryPointName = kPhaseEntries[slot], .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, log)
                .transform([&](auto value) { compiled = std::move(value); });
            if (!result) { return result; }
            std::string debugName = std::string("StreamBLASAllocator.") + kPhaseEntries[slot];
            result = ShaderRegistry::instance().getShaderModule(device, {.spirv = compiled.spirv,
                .debugName = debugName.c_str()}).transform([&](auto value) { shaders[slot] = std::move(value); });
            if (!result) { return result; }
            result = ShaderRegistry::instance().getComputePipeline(device, {.computeShader = {shaders[slot].get(), "main"},
                .usesBindlessHeap = true, .bindlessUserPushDataSize = sizeof(MeshletStreamBLASAllocatorPush),
                .pipelineCache = pipelineCache}).transform([&](auto value) { pipelines[slot] = std::move(value); });
            if (!result) { return result; }
        }
        return {};
    }

    Result<> barrier(CommandBuffer& commandBuffer, Buffer& buffer)
    {
        const BufferBarrierDesc barrier{.buffer = &buffer,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}};
        return commandBuffer.synchronize({.buffers = {&barrier, 1}});
    }

    Result<> dispatch(CommandBuffer& commandBuffer, BindlessHeap& heap, uint32_t phase)
    {
        for (Buffer* buffer : referenced) {
            if (auto result = commandBuffer.retainResource(buffer->retainAllocation()); !result) { return result; }
        }
        for (Buffer* buffer : {state.get(), gaps.get(), allocations.get(), buildOwners.get(), moveSources.get(),
                 moveDestinations.get(), moveCounts.get(), parameters.get()}) {
            if (auto result = commandBuffer.retainResource(buffer->retainAllocation()); !result) { return result; }
        }
        const MemoryBarrierDesc dependency{
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}};
        if (auto result = commandBuffer.synchronize({.memory = {&dependency, 1}}); !result) { return result; }
        if (auto result = commandBuffer.bindBindlessHeap(heap); !result) { return result; }
        const int slot = phaseSlot(phase);
        if (slot < 0 || !pipelines[size_t(slot)]) { return makeError(Error::InvalidArgument); }
        const MeshletStreamBLASAllocatorPush push{parameters->deviceAddress(), phase, 0u};
        if (auto result = commandBuffer.bindExecution(pipelines[size_t(slot)]->execution(), &push, sizeof(push)); !result) { return result; }
        const bool parallel = phase == 0u || phase == 3u || phase == 4u || phase == 5u || phase == 6u;
        const uint32_t groups = parallel ? (ownerCount + 63u) / 64u : 1u;
        return commandBuffer.dispatch(std::min(groups, 65535u), (groups + 65534u) / 65535u, 1u);
    }

    Result<> initializeOnGPU(CommandBuffer& commands, BindlessHeap& heap)
    {
        if (*initialized) { return {}; }
        if (auto result = dispatch(commands, heap, 0u); !result) { return result; }
        return commands.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
            [value = initialized] { *value = true; }, nullptr));
    }

    Result<> resetDiagnostic(uint32_t storageBytes, uint64_t priorityOrder, uint64_t priorityCacheControl)
    {
        auto values = parameterValues;
        values.storageBytes = storageBytes;
        values.priorityOrder = priorityOrder;
        values.priorityCacheControl = priorityCacheControl;
        if (auto result = updateHostBuffer(*parameters, &values, sizeof(values)); !result) { return result; }
        parameterValues = values;
        *initialized = false;
        return {};
    }

    Result<> move(CommandBuffer& commands, Buffer& arena, uint32_t list, bool stageClean = false)
    {
        const uint64_t offset = uint64_t(list) * ownerCount * sizeof(uint64_t);
        auto sources = moveSources->slice({offset, uint64_t(ownerCount) * 8u});
        auto destinations = moveDestinations->slice({offset, uint64_t(ownerCount) * 8u});
        auto count = moveCounts->slice({uint64_t(list) * 4u, 4u});
        auto work = scratch->slice();
        auto sourceStorage = (list == 0 ? staging.get() : stageClean ? &arena : relocationStaging.get())->slice();
        auto targetStorage = (stageClean ? relocationStaging.get() : &arena)->slice();
        if (!sources || !destinations || !count || !work || !sourceStorage || !targetStorage) {
            return makeError(Error::InvalidArgument);
        }
        return commands.moveClusterAccelerationStructuresIndirect({
            .maxObjectCount = ownerCount,
            .maxMovedBytes = list == 0 ? arena.desc().size : relocateBudget,
            .sourceAddressBuffer = *sources, .destinationAddressBuffer = *destinations,
            .objectCountBuffer = *count, .scratchBuffer = *work,
            .sourceStorageBuffer = *sourceStorage, .destinationStorageBuffer = *targetStorage,
            .objectType = ClusterAccelerationStructureObjectType::BottomLevel});
    }
};

class MeshletStreamRuntime::BLASInputPass {
public:
    Result<> initialize(Device& device, std::string& log, PipelineCache* pipelineCache)
    {
        Result<> result = createSlangShaderModule(
            device,
            kMeshletStreamShaderModuleName,
            kMeshletStreamBLASInputEntryPoint,
            blasInputShader_,
            log);
        if (!result) {
            return result;
        }

        result = ShaderRegistry::instance().getComputePipeline(device, ComputePipelineDesc{
            .computeShader = {blasInputShader_.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
            .pipelineCache = pipelineCache,
        }).transform([&](auto rhiValue) { blasInputPipeline_ = std::move(rhiValue); });
        if (!result || blasInputPipeline_ == nullptr) {
            log += resultMessage("createComputePipeline(MeshletStreamRuntime BLAS input)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }
        return {};
    }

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
        bool oneWorkgroupPerItem = false)
    {
        if (threadCount == 0) {
            return {};
        }
        if (!ready()) {
            return makeError(Error::Failure);
        }

        if (auto commandResult = transitionBuffer(commandBuffer, activeGroupBuffer, activeGroupBufferState, ResourceState::General); !commandResult) { return commandResult; }
        if (auto commandResult = transitionBuffer(commandBuffer, activeHeaderBuffer, activeHeaderBufferState, ResourceState::General); !commandResult) { return commandResult; }
        if (auto commandResult = transitionBuffer(commandBuffer, blasHeaderBuffer, blasHeaderBufferState, ResourceState::General); !commandResult) { return commandResult; }
        if (auto commandResult = transitionBuffer(commandBuffer, instanceBlasBuffer, instanceBlasBufferState, ResourceState::General); !commandResult) { return commandResult; }
        if (auto commandResult = transitionBuffer(commandBuffer, blasBuildInfoBuffer, blasBuildInfoBufferState, ResourceState::General); !commandResult) { return commandResult; }
        if (auto commandResult = transitionBuffer(
            commandBuffer,
            blasClusterReferenceBuffer,
            blasClusterReferenceBufferState,
            ResourceState::General); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.bindBindlessHeap(bindlessHeap); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.bindExecution((blasInputPipeline_)->execution(), &push, sizeof(push)); !commandResult) { return commandResult; }
        const uint32_t workgroupCount = oneWorkgroupPerItem ? threadCount : (threadCount + 63u) / 64u;
        // Cooperative RT phases flatten this guaranteed Vulkan-sized X grid;
        // large unique-primitive scenes therefore do not exceed dispatch limits.
        const uint32_t workgroupCountX = oneWorkgroupPerItem ? std::min(workgroupCount, 65535u) : workgroupCount;
        const uint32_t workgroupCountY = oneWorkgroupPerItem ? (workgroupCount - 1u) / 65535u + 1u : 1u;
        if (auto commandResult = commandBuffer.dispatch(workgroupCountX, workgroupCountY, 1); !commandResult) { return commandResult; }
        if (auto commandResult = transitionBuffer(commandBuffer, activeGroupBuffer, activeGroupBufferState, ResourceState::General, true); !commandResult) { return commandResult; }
        if (auto commandResult = transitionBuffer(commandBuffer, activeHeaderBuffer, activeHeaderBufferState, ResourceState::General, true); !commandResult) { return commandResult; }
        if (auto commandResult = transitionBuffer(commandBuffer, blasHeaderBuffer, blasHeaderBufferState, ResourceState::General, true); !commandResult) { return commandResult; }
        if (auto commandResult = transitionBuffer(commandBuffer, instanceBlasBuffer, instanceBlasBufferState, ResourceState::General, true); !commandResult) { return commandResult; }
        if (auto commandResult = transitionBuffer(commandBuffer, blasBuildInfoBuffer, blasBuildInfoBufferState, ResourceState::General, true); !commandResult) { return commandResult; }
        if (auto commandResult = transitionBuffer(
            commandBuffer,
            blasClusterReferenceBuffer,
            blasClusterReferenceBufferState,
            ResourceState::General,
            true); !commandResult) { return commandResult; }
        return {};
    }

private:
    std::unique_ptr<ShaderModule> blasInputShader_;
    std::unique_ptr<ComputePipeline> blasInputPipeline_;
};

// GPU publication of CLAS addresses must not wait for the host readiness mirror.
// Terminal BLAS inputs are assembled from the same ordered GPU page table.
class MeshletStreamRuntime::GPUFallbackPass {
public:
    struct Push {
        uint32_t metadata, pages, clasPages, clasAddresses, references, infos;
        uint32_t destinations, count, selected, published, primitiveCount, phase;
        uint64_t referenceAddress, storageAddress;
    };
    static_assert(sizeof(Push) == 64);

    Result<> initialize(MeshletStreamRuntime& runtime, Device& device, std::string& log)
    {
        device_ = &device;
        primitiveCount_ = uint32_t(runtime.fallbackBlasPrimitives_.size());
        std::vector<uint32_t> metadata;
        std::vector<uint32_t> pages;
        uint64_t references = 0;
        for (const auto& primitive : runtime.fallbackBlasPrimitives_) {
            const auto groups = runtime.asset_.primitiveTerminalGroups(primitive.primitiveIndex);
            metadata.insert(metadata.end(), {primitive.primitiveIndex, primitive.referenceCount,
                uint32_t(primitive.referenceOffset), uint32_t(primitive.referenceOffset >> 32u),
                uint32_t(primitive.storageOffset), uint32_t(primitive.storageOffset >> 32u),
                uint32_t(pages.size() / 2u), uint32_t(groups.size())});
            for (auto group : groups) {
                const auto page = runtime.asset_.groups()[group].pageIndex;
                pages.insert(pages.end(), {page, runtime.asset_.pages()[page].clusterCount});
            }
            references += primitive.referenceCount;
            maxReferences_ = std::max(maxReferences_, primitive.referenceCount);
        }
        if (references > UINT32_MAX) {
            log = "GPU fallback reference table exceeds shader indexing capacity";
            return makeError(Error::InvalidArgument);
        }
        totalReferences_ = uint32_t(references);
        auto upload = [&](const std::vector<uint32_t>& data, std::unique_ptr<Buffer>& target) -> Result<> {
            auto result = createHostStorageBuffer(device, data.size() * sizeof(uint32_t), target, log, "GPU fallback metadata");
            if (!result) { return result; }
            auto* mapped = target->map();
            if (!mapped) { return makeError(Error::Failure); }
            std::memcpy(mapped, data.data(), data.size() * sizeof(uint32_t));
            target->flush();
            target->unmap();
            return {};
        };
        if (auto r = upload(metadata, metadata_); !r) { return r; }
        if (auto r = upload(pages, pages_); !r) { return r; }
        auto allocate = [&](uint64_t bytes, std::unique_ptr<Buffer>& target, BufferUsageBits extra = BufferUsageBits::None) {
            return createNamedBuffer(device, {.size = bytes,
                .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress |
                    BufferUsageBits::AccelerationStructureBuildInput | extra,
                .memoryLocation = MemoryLocation::Device}, target, log, "GPU fallback inputs");
        };
        if (auto r = allocate(uint64_t(primitiveCount_) * 16u, infos_); !r) { return r; }
        if (auto r = allocate(uint64_t(primitiveCount_) * 8u, destinations_, BufferUsageBits::AccelerationStructureStorage); !r) { return r; }
        if (auto r = allocate(uint64_t(primitiveCount_) * 4u, selected_); !r) { return r; }
        if (auto r = allocate(4u, count_); !r) { return r; }
        auto sizes = device.queryClusterAccelerationStructureBottomLevelBuildSizes({
            .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
            .maxClusterCountPerAccelerationStructure = maxReferences_,
            .maxTotalClusterCount = totalReferences_, .maxAccelerationStructureCount = primitiveCount_});
        if (!sizes) { return makeError(sizes.error()); }
        const auto properties = device.queryClusterAccelerationStructureProperties();
        if (!properties) { return makeError(properties.error()); }
        if (auto r = allocate(sizes->buildScratchSize + properties->scratchAlignment,
                scratch_); !r) { return r; }
        auto shader = ShaderRegistry::instance().getShader({
            .moduleName = "Features/GPUDriven/StreamFallbackBLAS", .entryPointName = "streamFallbackBLASMain",
            .searchPath = kMeshletStreamShaderSearchPath}, log);
        if (!shader) { return makeError(shader.error()); }
        return kernel_.initialize(device, {.spirv = shader->spirv,
            .parameters = parameterAbi<Push>(kABI, ParameterTransport::InlinePush),
            .debugName = "StreamFallbackBLAS"}, log);
    }

    Result<> record(MeshletStreamRuntime& runtime, CommandBuffer& commands)
    {
        if (std::all_of(runtime.fallbackBlasPrimitives_.begin(), runtime.fallbackBlasPrimitives_.end(),
                [](const auto& fallback) { return fallback.recorded(); })) {
            if (metadata_ && std::all_of(runtime.fallbackBlasPrimitives_.begin(), runtime.fallbackBlasPrimitives_.end(),
                    [](const auto& fallback) { return fallback.submitted(); })) {
                // Terminal roots are immutable for this runtime. Submitted commands
                // retain these allocations until the last GPU consumer completes.
                metadata_.reset(); pages_.reset(); infos_.reset(); destinations_.reset();
                count_.reset(); selected_.reset(); scratch_.reset();
            }
            return {};
        }
        ParameterWriter writer(*device_, *runtime.registry_, RenderFrameContext::from(commands));
        Push push{writer.buffer(metadata_.get()).index, writer.buffer(pages_.get()).index,
            writer.buffer(runtime.clasPool_->pageTableBuffer()).index,
            writer.buffer(runtime.clasPool_->clusterAddressBuffer()).index,
            writer.buffer(runtime.fallbackBlasReferenceBuffer_.get()).index,
            writer.buffer(infos_.get()).index, writer.buffer(destinations_.get()).index,
            writer.buffer(count_.get()).index, writer.buffer(selected_.get()).index,
            writer.buffer(runtime.fallbackBlasAddressBuffer_.get()).index, primitiveCount_, 0u,
            runtime.fallbackBlasReferenceBuffer_->deviceAddress(), runtime.fallbackBlasStorageBuffer_->deviceAddress()};
        writer.retain(runtime.fallbackBlasStorageBuffer_->retainAllocation());
        if (auto r = writer.status(); !r) { return r; }
        const MemoryBarrierDesc barrier{.before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}};
        auto dispatch = [&](uint32_t phase, uint32_t groups) -> Result<> {
            push.phase = phase;
            auto parameters = writer.encode(push, kABI, ParameterTransport::InlinePush);
            if (!parameters) { return makeError(parameters.error()); }
            auto r = kernel_.dispatch(commands, *parameters, std::min(groups, 65535u), (groups - 1u) / 65535u + 1u);
            if (!r) { return r; }
            return commands.synchronize({.memory = {&barrier, 1}});
        };
        commands.hostWriteBarrier();
        if (auto r = commands.synchronize({.memory = {&barrier, 1}}); !r) { return r; }
        if (auto r = dispatch(0u, 1u); !r) { return r; }
        if (auto r = dispatch(1u, primitiveCount_); !r) { return r; }
        const auto infos = infos_->slice();
        const auto destinations = destinations_->slice();
        const auto count = count_->slice();
        const auto scratch = scratch_->slice();
        const auto storage = runtime.fallbackBlasStorageBuffer_->slice();
        if (!infos || !destinations || !count || !scratch || !storage) { return makeError(Error::InvalidArgument); }
        auto result = commands.buildClusterAccelerationStructureBottomLevels({
            .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
            .destinationMode = ClusterAccelerationStructureDestinationMode::Explicit,
            .maxClusterCountPerAccelerationStructure = maxReferences_,
            .maxTotalClusterCount = totalReferences_, .maxAccelerationStructureCount = primitiveCount_,
            .buildInfoBuffer = *infos, .buildInfoStride = 16u, .buildInfoCountBuffer = *count,
            .destinationStorageBuffer = *storage, .destinationAddressBuffer = *destinations, .scratchBuffer = *scratch});
        if (!result) { return result; }
        if (auto r = commands.synchronize({.memory = {&barrier, 1}}); !r) { return r; }
        if (auto r = dispatch(2u, primitiveCount_); !r) { return r; }

        // This delayed mirror only completes the editor's startup readiness gate.
        // GPU BLAS publication above has already happened without host feedback.
        const bool rootsReady = std::all_of(runtime.lockedFallbackPages_.begin(), runtime.lockedFallbackPages_.end(),
            [&](uint32_t page) { return runtime.clasPool_->pageHasClas(page); });
        if (rootsReady) {
            auto publication = std::make_shared<SubmissionTransaction>(
                [cache = runtime.sceneReadinessCache_] { cache->valid = false; },
                [cache = runtime.sceneReadinessCache_] { cache->valid = false; cache->value.ready = false; });
            if (auto r = commands.addSubmissionTransaction(publication); !r) { return r; }
            for (auto& fallback : runtime.fallbackBlasPrimitives_) {
                fallback.built = true;
                fallback.buildTransaction = publication;
            }
        }
        runtime.sceneReadinessCache_->valid = false;
        return {};
    }

private:
    static constexpr uint64_t kABI = 0x434c415346414c01ull;
    Device* device_ = nullptr;
    ComputeKernel kernel_;
    uint32_t primitiveCount_ = 0, totalReferences_ = 0, maxReferences_ = 0;
    std::unique_ptr<Buffer> metadata_, pages_, infos_, destinations_, count_, selected_, scratch_;
};

class MeshletStreamRuntime::TLASInputPass {
public:
    Result<> initialize(Device& device, std::string& log, PipelineCache* pipelineCache)
    {
        Result<> result = createSlangShaderModule(
            device,
            kMeshletStreamShaderModuleName,
            kMeshletStreamTLASInputEntryPoint,
            tlasInputShader_,
            log);
        if (!result) {
            return result;
        }
        result = ShaderRegistry::instance().getComputePipeline(device, ComputePipelineDesc{
            .computeShader = {tlasInputShader_.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
            .pipelineCache = pipelineCache,
        }).transform([&](auto rhiValue) { tlasInputPipeline_ = std::move(rhiValue); });
        if (!result || tlasInputPipeline_ == nullptr) {
            log += resultMessage("createComputePipeline(MeshletStreamRuntime TLAS input)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }
        return {};
    }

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
        ResourceState& tlasInstanceBufferState)
    {
        if (threadCount == 0) {
            return {};
        }
        if (!ready()) {
            return makeError(Error::Failure);
        }
        if (auto commandResult = commandBuffer.bindBindlessHeap(bindlessHeap); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.bindExecution((tlasInputPipeline_)->execution(), &push, sizeof(push)); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.dispatch((threadCount + 63u) / 64u, 1, 1); !commandResult) { return commandResult; }
        return {};
    }

private:
    std::unique_ptr<ShaderModule> tlasInputShader_;
    std::unique_ptr<ComputePipeline> tlasInputPipeline_;
};

MeshletStreamRuntime::MeshletStreamRuntime() = default;
MeshletStreamRuntime::~MeshletStreamRuntime()
{
    reset();
}

Result<> MeshletStreamRuntime::initialize(Device& device, const MeshletStreamRuntimeDesc& desc, std::string& log,
    PipelineCache* pipelineCache)
{
    SlangShaderValidationScope shaderValidationScope;
    profiling::CPUPhase phase("streamInit.reset");
    reset();
    device_ = &device;
    requestCopyQueue_ = desc.asyncFeedbackReadback ? device.getQueue(QueueType::Copy) : nullptr;
    const QueueAccessBits feedbackQueueAccess = requestCopyQueue_ ?
        QueueAccessBits::Graphics | QueueAccessBits::Copy : QueueAccessBits::Graphics;
    log.clear();

    phase.next("streamInit.openAsset");
    std::string reason;
    scene::MeshletStreamAsset openedAsset;
    if (!openedAsset.open(desc.streamAssetPath, reason) ||
        !openedAsset.isRuntimeCompatibleForSource(desc.sourcePath, reason)) {
        log = "MeshletStreamRuntime cannot use streamasset '" + desc.streamAssetPath.string() +
            "' for source '" + desc.sourcePath.string() + "': " + reason +
            "; run MetallicMeshletCook --source <source> --output <streamasset> to rebuild";
        if (desc.autoBuildStreamAsset) {
            log += "; runtime auto-build is no longer supported";
        }
        return makeError(Error::Failure);
    }

    phase.next("streamInit.boundsAndBudget");
    asset_ = std::move(openedAsset);
    shadowGeometryRevision_ = nextShadowGeometryRevision.fetch_add(1, std::memory_order_relaxed);
    if (desc.compactShadingAttributes && !asset_.compactShadingForDevice(reason)) {
        log = "MeshletStreamRuntime compact shading: " + reason;
        return makeError(Error::InvalidArgument);
    }
    drawBounds_ = computeDrawBounds(asset_);
    if (!drawBounds_.valid) {
        log = "MeshletStreamRuntime streamasset bounds are unavailable";
        return makeError(Error::Failure);
    }

    coldPageRetentionFrames_ = desc.coldPageRetentionFrames;
    deviceImmutableMetadata_ = desc.deviceImmutableMetadata;
    if (deviceImmutableMetadata_) {
        immutableMetadataUpload_ = std::make_shared<ImmutableMetadataUpload>();
    }
    if (desc.enableClusterRtx && (!desc.enableClas || !device.capabilities().clusterAccelerationStructure)) {
        log = "MeshletStreamRuntime ray tracing requires CLAS support and enableClas";
        return makeError(Error::Unsupported);
    }
    const bool enableClas = desc.enableClas && device.capabilities().clusterAccelerationStructure;
    if (!desc.regions.empty() && (desc.enableClusterRtx || desc.enableClas)) {
        log = "Meshlet stream regions require raster geometry without CLAS or ray tracing";
        return makeError(Error::Unsupported);
    }
    clusterRtxEnabled_ = desc.enableClusterRtx;
    maxResidentPages_ = desc.maxResidentPages;
    maxPageUploadsPerFrame_ = desc.maxPageUploadsPerFrame;
    maxUploadBytesPerFrame_ = desc.maxUploadBytesPerFrame;
    maxGpuPageRequests_ = std::max(desc.maxGpuPageRequests, 1u);
    screenSpacePagePriority_ = desc.screenSpacePagePriority;
    viewDrivenPageDemand_ = desc.viewDrivenPageDemand || clusterRtxEnabled_;
    distributedPageDemand_ = desc.distributedPageDemand;
    distributedDemandMinGroups_ = desc.distributedDemandMinGroups;
    prefetchPages_ = desc.prefetchPages && desc.viewDrivenPageDemand && desc.screenSpacePagePriority &&
        asset_.pageCount() < kStreamPrefetchPageTag;
    predictivePrefetch_ = desc.predictivePrefetch;
    lodTransitionTelemetry_ = desc.enableLodTransitionTelemetry;
    maxGpuPageUnloadRequests_ = std::max(desc.maxGpuPageUnloadRequests, 1u);
    const uint64_t pageStride = alignUp(asset_.maxPagePayloadBytes(), 256);
    maxResidentBytes_ = desc.maxResidentBytes;
    if (maxResidentBytes_ == 0) {
        if (maxResidentPages_ == 0) {
            log = "MeshletStreamRuntime requires maxResidentBytes or maxResidentPages to be greater than zero";
            return makeError(Error::Failure);
        }
        if (pageStride == 0 ||
            pageStride > std::numeric_limits<uint64_t>::max() / maxResidentPages_) {
            log = "MeshletStreamRuntime resident byte budget overflowed";
            return makeError(Error::Failure);
        }
        maxResidentBytes_ = pageStride * maxResidentPages_;
    }
    if (maxResidentBytes_ == 0 || maxResidentBytes_ > std::numeric_limits<uint32_t>::max()) {
        log = "MeshletStreamRuntime resident page buffer size overflowed";
        return makeError(Error::Failure);
    }
    if (asset_.maxPagePayloadBytes() > maxResidentBytes_) {
        log = "MeshletStreamRuntime resident budget cannot hold the largest page payload";
        return makeError(Error::Failure);
    }
    maxResidentBytes_ = alignUp(maxResidentBytes_, kMeshletStreamStorageAlignment);
    if (maxResidentBytes_ > std::numeric_limits<uint32_t>::max()) {
        log = "MeshletStreamRuntime resident page buffer aligned size overflowed";
        return makeError(Error::Failure);
    }

    const bool gpuDecompression = desc.enableGpuDecompression && desc.completionDrivenUploads &&
        device.capabilities().memoryDecompression;
    auto saveDeferral = ShaderRegistry::instance().deferPipelineCacheSaves(device);
    if (ScopedPreparedHotReloadShaders::current() == nullptr) {
        std::vector<SlangShaderDesc> prewarmDescs;
        prewarmDescs.reserve(16);
        auto addStreamEntry = [&](const char* entry) {
            prewarmDescs.push_back({
                .moduleName = kMeshletStreamShaderModuleName,
                .entryPointName = entry,
                .searchPath = kMeshletStreamShaderSearchPath,
            });
        };
        addStreamEntry(kMeshletStreamPageTableInitEntryPoint);
        addStreamEntry(kMeshletStreamUpdateEntryPoint);
        addStreamEntry(kMeshletStreamTraversalEntryPoint);
        addStreamEntry(kMeshletStreamActiveBuildEntryPoint);
        addStreamEntry(kMeshletStreamCooperativeBuildEntryPoint);
        addStreamEntry(kMeshletStreamDemandEntryPoint);
        const auto& caps = device.capabilities();
        if (caps.computeSubgroupBallotArithmetic && caps.subgroupSize == 32u &&
            caps.minSubgroupSize == 32u && caps.maxSubgroupSize == 32u) {
            addStreamEntry(kMeshletStreamCooperativeBuild32EntryPoint);
        }
        if (desc.enableClusterRtx) {
            addStreamEntry(kMeshletStreamBLASInputEntryPoint);
            addStreamEntry(kMeshletStreamTLASInputEntryPoint);
            for (const char* entry : {
                    "allocatorInitMain", "allocatorReleaseMain", "allocatorAllocateMain",
                    "allocatorCommitMain", "allocatorDiffMain", "allocatorPrepareMain", "allocatorFinishMain"}) {
                prewarmDescs.push_back({
                    .moduleName = "Features/GPUDriven/StreamBLASAllocator",
                    .entryPointName = entry,
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                });
            }
        }
        std::string prewarmLog;
        auto prewarmed = ShaderRegistry::instance().getWarmupShaders(
            prewarmDescs, {.jobs = desc.enableClusterRtx ? 2u : 1u, .shareSessions = true}, prewarmLog);
        if (!prewarmed) {
            log += prewarmLog;
            return makeError(prewarmed.error());
        }
    }
    BufferUsageBits pageBufferUsage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination;
    if (gpuDecompression) { pageBufferUsage = pageBufferUsage | BufferUsageBits::MemoryDecompression; }
    if (desc.enableClusterRtx || enableClas) {
        if (!device.capabilities().clusterAccelerationStructure) {
            log = "MeshletStreamRuntime cluster RTX requires cluster acceleration structure support";
            return makeError(Error::Unsupported);
        }
        pageBufferUsage = pageBufferUsage |
            BufferUsageBits::ShaderDeviceAddress |
            BufferUsageBits::AccelerationStructureBuildInput;
    }

    phase.next("streamInit.pagePool", maxResidentBytes_);
    Result<> result = device.createBuffer(BufferDesc{
            .size = maxResidentBytes_,
            .structureStride = 0,
            .usage = pageBufferUsage,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
            .memoryDomain = MemoryBudgetDomain::Geometry,
        }).transform([&](auto rhiValue) { pageBuffer_ = std::move(rhiValue); });
    if (!result || pageBuffer_ == nullptr) {
        log += resultMessage("createBuffer(MeshletStreamRuntime pages)", result);
        log += '\n';
        return result ? makeError(Error::Failure) : result;
    }
    pageBufferState_ = ResourceState::Undefined;

    phase.next("streamInit.residency");
    for (const auto& page : asset_.pages()) {
        maxDevicePageBytes_ = std::max(maxDevicePageBytes_, uint64_t(scene::meshletStreamDevicePayloadSize(page)));
    }
    adaptivePageRetention_ = desc.adaptivePageRetention && coldPageRetentionFrames_ != 0;
    if (adaptivePageRetention_) {
        // Eight upload batches provide bounded turnover space, instead of
        // discarding 30% of a useful cache. Half remains reserved for demand;
        // speculative pages may use only the surplus after that reserve.
        const uint64_t uploadBudget = std::min(maxResidentBytes_,
            maxUploadBytesPerFrame_ != 0 ? maxUploadBytesPerFrame_ : 8ull * 1024ull * 1024ull);
        geometryReclaimReserveBytes_ = std::min(maxResidentBytes_ / 8u,
            std::max(uploadBudget * 8u, maxDevicePageBytes_ * 2u));
        geometryReclaimReserveBytes_ -= geometryReclaimReserveBytes_ % kMeshletStreamStorageAlignment;
        geometryDemandReserveBytes_ = geometryReclaimReserveBytes_ / 2u;
    }
    if (!residency_.initialize(
            MeshletStreamResidencyDesc{
                .asset = &asset_,
                .maxResidentBytes = maxResidentBytes_,
                .maxResidentPages = maxResidentPages_,
                .queuedFrameCount = std::max(desc.queuedFrameCount, 1u),
                .pageStride = pageStride,
                .pageLoadConcurrency = desc.pageLoadConcurrency,
                .maxPageLoadsInFlight = desc.maxPageLoadsInFlight,
                .measurePageLatency = desc.measurePageLatency,
                .immediateGpuRequests = desc.lowLatencyRequests,
                .completionDrivenUploads = desc.completionDrivenUploads,
                .gpuDecompression = gpuDecompression,
                .gpuDecompressionMinBatchBytes = desc.gpuDecompressionMinBatchBytes,
                .prefetchReserveBytes = geometryDemandReserveBytes_,
                .maxPageEvictionsPerFrame = adaptivePageRetention_ ? 1024u : 256u,
                .maxEvictionBytesPerFrame = adaptivePageRetention_
                    ? std::max(geometryReclaimReserveBytes_, alignUp(maxDevicePageBytes_, kMeshletStreamStorageAlignment)) : 0u,
            },
            reason)) {
        log = "MeshletStreamRuntime residency initialization failed: " + reason;
        return makeError(Error::Failure);
    }

    phase.next("streamInit.terminalCutAndCapacity");
    if (auto result = initializeRegions(desc, log); !result) { return result; }
    const MeshletStreamStorage& residencyStorage = residency_.storage();
    // Every terminal branch belongs to the base cut, including branches
    // that stopped simplifying before the primitive's coarsest level.
    // Reserve hidden instances too, so later visibility changes remain safe.
    std::vector<uint32_t> fallbackPages;
    std::vector<uint32_t> lockedFallbackPrimitives;
    std::unordered_set<uint32_t> consideredFallbackPrimitives;
    uint64_t terminalInstanceCount = 0;
    for (size_t instanceIndex = 0; instanceIndex < asset_.instances().size(); ++instanceIndex) {
        if (regionCount_ != 0 && publishedRegionInstances_[instanceIndex] == 0) { continue; }
        const auto& instance = asset_.instances()[instanceIndex];
        if (instance.primitiveIndex >= asset_.primitiveCount()) {
            continue;
        }
        terminalInstanceCount += asset_.primitiveTerminalGroups(instance.primitiveIndex).size();
        if (!consideredFallbackPrimitives.insert(instance.primitiveIndex).second) {
            continue;
        }
        lockedFallbackPrimitives.push_back(instance.primitiveIndex);
        for (uint32_t groupIndex : asset_.primitiveTerminalGroups(instance.primitiveIndex)) {
            fallbackPages.push_back(asset_.groups()[groupIndex].pageIndex);
        }
    }
    std::sort(fallbackPages.begin(), fallbackPages.end());
    fallbackPages.erase(std::unique(fallbackPages.begin(), fallbackPages.end()), fallbackPages.end());
    uint64_t lockedFallbackBytes = 0;
    for (uint32_t pageIndex : fallbackPages) {
        lockedFallbackBytes += residencyStorage.allocationSize(scene::meshletStreamDevicePayloadSize(asset_.pages()[pageIndex]));
    }
    const bool needsStreamingReserve = fallbackPages.size() < asset_.pageCount();
    const uint64_t streamedPageReserveBytes = needsStreamingReserve
        ? residencyStorage.allocationSize(asset_.maxPagePayloadBytes()) : 0;
    if (fallbackPages.size() > desc.maxLockedFallbackPages ||
        (maxResidentPages_ != 0 && fallbackPages.size() + (needsStreamingReserve ? 1u : 0u) > maxResidentPages_) ||
        lockedFallbackBytes + streamedPageReserveBytes > residencyStorage.capacityBytes() ||
        terminalInstanceCount > desc.maxActiveGroups) {
        log = "MeshletStreamRuntime budget cannot hold the complete terminal LOD cut (" +
            std::to_string(fallbackPages.size()) + " pages, " +
            std::to_string(lockedFallbackBytes) + " bytes, " +
            std::to_string(terminalInstanceCount) + " instance groups) plus a streaming page";
        return makeError(Error::InvalidArgument);
    }
    if (!residency_.lockFallbackPages(fallbackPages, reason)) {
        log = "MeshletStreamRuntime fallback residency initialization failed: " + reason;
        return makeError(Error::Failure);
    }
    lockedFallbackPages_ = std::move(fallbackPages);
    if (regionCount_ != 0) {
        wantedTerminalPages_ = lockedFallbackPages_;
        pinnedRegionPages_ = lockedFallbackPages_;
    }

    maxActiveGroups_ = computeMaxActiveGroups(desc.maxActiveGroups);
    maxActiveGroupClusters_ = asset_.maxPageClusters();
    maxPrimitiveGroupCount_ = computeMaxPrimitiveGroups();
    const uint32_t requestedTraversalWorkers = std::min(
        std::max(desc.maxTraversalWorkers, 1u),
        kMeshletStreamMaxTraversalWorkers);
    const uint32_t activeTraversalWorkers = std::min(asset_.instanceCount(), requestedTraversalWorkers);
    traversalWorkerCount_ = ((activeTraversalWorkers + 63u) / 64u) * 64u;
    traversalWorkCapacity_ = std::min(
        std::max(desc.maxTraversalWorkItems, 1u),
        kMeshletStreamMaxTraversalWorkItems);
    if (maxActiveGroupClusters_ > kMeshletStreamMaxActiveGroupClusters) {
        log = "MeshletStreamRuntime group exceeds the 32-cluster selection mask capacity";
        return makeError(Error::Failure);
    }

    if (desc.enableClusterRtx || enableClas) {
        const uint64_t defaultBuildClusters =
            static_cast<uint64_t>(std::max(maxPageUploadsPerFrame_, 1u)) * asset_.maxPageClusters();
        const uint64_t buildClusters = desc.maxClasBuildClusters != 0
            ? desc.maxClasBuildClusters
            : defaultBuildClusters;
        if (desc.maxClasBytes == 0 ||
            buildClusters < asset_.maxPageClusters() ||
            buildClusters > std::numeric_limits<uint32_t>::max()) {
            log = "MeshletStreamRuntime cluster RTX capacities are invalid";
            return makeError(Error::InvalidArgument);
        }
        maxClasBuildClusters_ = static_cast<uint32_t>(buildClusters);
        // Sparse-capable devices use same-submission compaction. Preserve the
        // existing compact backend where sparse binding is unavailable.
        const bool gpuClasAllocation = desc.compactClas && device.capabilities().sparseBuffers;
        const bool sparseClasStorage = gpuClasAllocation;
        clasPool_ = std::make_unique<MeshletStreamCLASPool>();
        result = clasPool_->initialize(
            device,
            MeshletStreamCLASPoolDesc{
                .asset = &asset_,
                .maxStorageBytes = desc.maxClasBytes,
                .maxBuildClusters = static_cast<uint32_t>(buildClusters),
                .queuedFrameCount = std::max(desc.queuedFrameCount, 1u),
                .compactStorage = desc.compactClas,
                .gpuAllocation = gpuClasAllocation,
                .sparseStorage = sparseClasStorage,
                .startStorageBytes = desc.startClasBytes,
                .growStorageBytes = desc.growClasBytes,
                .emptyChunkRetentionFrames = desc.clasEmptyChunkRetentionFrames,
                .persistentGrowStorageBytes = desc.persistentClasGrowBytes,
                .persistentPages = lockedFallbackPages_,
            },
            log);
        if (!result) {
            log = "MeshletStreamRuntime CLAS pool initialization failed: " + log;
            return result;
        }
        if (clusterRtxEnabled_) {
            clasPool_->setInvalidationObserver([cache = sceneReadinessCache_, roots = lockedFallbackPages_](
                std::span<const uint32_t> pages) {
                if (pages.empty() || std::any_of(pages.begin(), pages.end(), [&](uint32_t page) {
                        return std::binary_search(roots.begin(), roots.end(), page);
                    })) {
                    // Root references in fallback BLAS cannot survive a destructive
                    // pool edit. Require a runtime rebuild, even if CLAS reappears.
                    cache->rootsInvalidated = true;
                    cache->value.ready = false;
                    cache->value.completedPages = 0;
                    cache->valid = true;
                }
            });
        }
    }
    if (maxActiveGroups_ == 0 ||
        maxActiveGroupClusters_ == 0 ||
        maxPrimitiveGroupCount_ == 0 ||
        traversalWorkerCount_ == 0) {
        log = "MeshletStreamRuntime streamasset has no drawable active groups";
        return makeError(Error::Failure);
    }
    const uint64_t visibleRecordCapacity =
        static_cast<uint64_t>(maxActiveGroups_) * maxActiveGroupClusters_;
    if (!visibilityRecordCapacityFitsId(visibleRecordCapacity)) {
        log = "MeshletStreamRuntime visible cluster capacity exceeds the common visibility ID record limit";
        return makeError(Error::Failure);
    }
    if (visibleRecordCapacity * kMeshletStreamTriangleChunkCount >
        std::numeric_limits<uint32_t>::max()) {
        log = "MeshletStreamRuntime active group draw task count overflowed";
        return makeError(Error::Failure);
    }
    rasterCandidateCapacity_ = desc.maxRasterCandidates == 0 ? visibleClusterCapacity() :
        std::min(visibleClusterCapacity(), std::max(maxActiveGroups_, desc.maxRasterCandidates));
    if (desc.enableClusterRtx) {
        const uint32_t activeClusterCapacity = visibleClusterCapacity();
        blasClusterReferenceCapacity_ = desc.maxBlasClusterReferences == 0
            ? activeClusterCapacity
            : std::min(desc.maxBlasClusterReferences, activeClusterCapacity);
        if (blasClusterReferenceCapacity_ == 0) {
            log = "MeshletStreamRuntime cluster RTX requires a non-zero BLAS cluster reference capacity";
            return makeError(Error::InvalidArgument);
        }
    }

    uint64_t residentPageCapacity = std::min<uint64_t>(
        asset_.pageCount(),
        maxResidentBytes_ / kMeshletStreamStorageAlignment);
    if (maxResidentPages_ != 0) {
        residentPageCapacity = std::min<uint64_t>(residentPageCapacity, maxResidentPages_);
    }
    residentPageCapacity_ = static_cast<uint32_t>(residentPageCapacity);
    const uint64_t maxUpdatePatches64 = std::max(residentPageCapacity * 2ull, 1ull);
    if (maxUpdatePatches64 > std::numeric_limits<uint32_t>::max()) {
        log = "MeshletStreamRuntime update patch capacity overflowed";
        return makeError(Error::Failure);
    }
    maxUpdatePatches_ = static_cast<uint32_t>(maxUpdatePatches64);

    const uint64_t pageTableByteSize =
        static_cast<uint64_t>(asset_.pageCount()) * sizeof(StreamPageTableEntry);
    const uint64_t requestReadbackByteSize =
        sizeof(StreamRequestBufferHeader) +
        (static_cast<uint64_t>(maxGpuPageRequests_) * (screenSpacePagePriority_ ? 2u : 1u) +
            maxGpuPageUnloadRequests_) * sizeof(uint32_t);
    const uint64_t requestByteSize = requestReadbackByteSize +
        (screenSpacePagePriority_ ? uint64_t(asset_.pageCount()) * sizeof(uint32_t) : 0u);
    if (requestByteSize / sizeof(uint32_t) > UINT32_MAX) {
        log += "Stream page priority buffer exceeds 32-bit word addressing\n";
        return makeError(Error::InvalidArgument);
    }
    const uint64_t updateByteSize =
        sizeof(StreamUpdateBufferHeader) + static_cast<uint64_t>(maxUpdatePatches_) * sizeof(StreamPageTablePatch);

    phase.next("streamInit.sceneMetadata");
    result = initializeSceneMetadataBuffers(device, log);
    if (!result) {
        return result;
    }

    phase.next("streamInit.buffersAndDescriptors");
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = static_cast<uint64_t>(maxActiveGroups_) * sizeof(MeshletStreamGPUActiveGroup),
            .structureStride = sizeof(MeshletStreamGPUActiveGroup),
            .usage = debugReadbackEnabled_ ? BufferUsageBits::Storage | BufferUsageBits::TransferSource : BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
        },
        activeGroupBuffer_,
        log,
        "MeshletStreamRuntime active groups");
    if (!result) {
        return result;
    }
    activeGroupBufferState_ = ResourceState::Undefined;
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = sizeof(MeshletStreamGPUActiveHeader),
            .structureStride = sizeof(MeshletStreamGPUActiveHeader),
            .usage = debugReadbackEnabled_ ? BufferUsageBits::Storage | BufferUsageBits::TransferSource : BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
        },
        activeHeaderBuffer_,
        log,
        "MeshletStreamRuntime active header");
    if (!result) {
        return result;
    }
    activeHeaderBufferState_ = ResourceState::Undefined;
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = kMeshletStreamDrawIndirectCommandCount * sizeof(MeshletStreamGPUDrawIndirect),
            .structureStride = sizeof(MeshletStreamGPUDrawIndirect),
            .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect,
            .memoryLocation = MemoryLocation::Device,
        },
        drawIndirectBuffer_,
        log,
        "MeshletStreamRuntime draw indirect");
    if (!result) {
        return result;
    }
    drawIndirectBufferState_ = ResourceState::Undefined;
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = sizeof(MeshletStreamGPUTraversalHeader),
            .structureStride = sizeof(MeshletStreamGPUTraversalHeader),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
        },
        traversalHeaderBuffer_,
        log,
        "MeshletStreamRuntime traversal header");
    if (!result) {
        return result;
    }
    traversalHeaderBufferState_ = ResourceState::Undefined;
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = static_cast<uint64_t>(traversalWorkCapacity_) * sizeof(MeshletStreamGPUTraversalWorkItem),
            .structureStride = sizeof(MeshletStreamGPUTraversalWorkItem),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
        },
        traversalWorkBuffer_,
        log,
        "MeshletStreamRuntime traversal work");
    if (!result) {
        return result;
    }
    traversalWorkBufferState_ = ResourceState::Undefined;
    if (desc.enableClusterRtx) {
        blasRepresentationsEnabled_ = true;
        const uint64_t representationCount = uint64_t(asset_.primitiveCount()) *
            kMeshletStreamRTRepresentationsPerPrimitive;
        const uint64_t representationStateWords = uint64_t(asset_.groupCount()) * 3u +
            uint64_t(asset_.lodLevelCount()) * 4u + uint64_t(asset_.primitiveCount()) * 12u +
            uint64_t(asset_.instanceCount()) * 4u + representationCount * (kMeshletStreamRTImportanceWords + 6u) +
            kMeshletStreamRTPriorityControlWords;
        if (representationCount > UINT32_MAX || representationStateWords > UINT32_MAX) {
            log = "MeshletStreamRuntime RT representation metadata exceeds GPU addressing limits";
            return makeError(Error::OutOfMemory);
        }
        rtRepresentationCount_ = static_cast<uint32_t>(representationCount);
        rtRepresentationStateWordCount_ = static_cast<uint32_t>(representationStateWords);
        ClusterAccelerationStructureProperties clusterProperties;
        result = device.queryClusterAccelerationStructureProperties().transform([&](auto rhiValue) { clusterProperties = std::move(rhiValue); });
        if (!result) {
            log = std::string("queryClusterAccelerationStructureProperties(stream BLAS) returned ") +
                resultToString(result);
            return result;
        }
        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = sizeof(MeshletStreamGPUBLASHeader) +
                    (std::min(uint64_t(asset_.groupCount()) * 3u, uint64_t(blasClusterReferenceCapacity_)) +
                        (uint64_t(rtRepresentationCount_) + 63u) / 64u) * 16u,
                .structureStride = sizeof(MeshletStreamGPUBLASHeader),
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource |
                    BufferUsageBits::Indirect |
                    BufferUsageBits::AccelerationStructureBuildInput |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
                .queueAccess = feedbackQueueAccess,
            },
            blasHeaderBuffer_,
            log,
            "MeshletStreamRuntime BLAS header");
        if (!result) {
            return result;
        }
        blasHeaderBufferState_ = ResourceState::Undefined;

        // The per-build upper bound is conservative; references themselves are
        // packed from the selected cut on the GPU, never reserved per instance.
        uint32_t maximumPrimitiveClusters = 0;
        for (const auto& primitive : asset_.primitives()) {
            uint64_t count = 0;
            for (uint32_t local = 0; local < primitive.groupCount; ++local) {
                count += asset_.groups()[primitive.groupOffset + local].clusterCount;
            }
            maximumPrimitiveClusters = std::max(maximumPrimitiveClusters,
                static_cast<uint32_t>(std::min<uint64_t>(count, blasClusterReferenceCapacity_)));
        }
        // Hidden instances may become visible without recreating this session.
        const uint32_t instanceCapacity = rtRepresentationCount_;
        if (desc.maxBlasBytes == 0 || desc.maxBlasBuilds == 0 ||
            instanceCapacity == 0 || maximumPrimitiveClusters == 0) {
            log = "MeshletStreamRuntime cluster RTX requires non-zero BLAS budgets and geometry";
            return makeError(Error::InvalidArgument);
        }
        uint32_t referenceLimit = blasClusterReferenceCapacity_;
        const uint32_t buildLimit = std::min(desc.maxBlasBuilds, instanceCapacity);
        ClusterAccelerationStructureBuildSizes blasSizes;
        for (;;) {
            // Every admitted build has at least one reference. Preserve instance
            // coverage while reducing reference storage to fit the byte budget.
            const uint32_t buildCount = std::min(buildLimit, referenceLimit);
            const uint32_t perBuild = std::min(maximumPrimitiveClusters, referenceLimit);
            result = device.queryClusterAccelerationStructureBottomLevelBuildSizes(
                ClusterAccelerationStructureBottomLevelBuildSizesDesc{
                    .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                    .maxClusterCountPerAccelerationStructure = perBuild,
                    .maxTotalClusterCount = referenceLimit,
                    .maxAccelerationStructureCount = buildCount,
                }).transform([&](auto rhiValue) { blasSizes = std::move(rhiValue); });
            if (!result || blasSizes.accelerationStructureSize == 0 || blasSizes.buildScratchSize == 0) {
                log = std::string("queryClusterAccelerationStructureBottomLevelBuildSizes(stream BLAS) returned ") +
                    resultToString(result);
                return result ? makeError(Error::Failure) : result;
            }
            if (blasSizes.accelerationStructureSize <= desc.maxBlasBytes) {
                blasClusterReferenceCapacity_ = referenceLimit;
                blasBuildCapacity_ = buildCount;
                maxBlasClustersPerBuild_ = perBuild;
                break;
            }
            if (referenceLimit == 1) {
                log = "MeshletStreamRuntime maxBlasBytes cannot hold one dynamic cluster BLAS";
                return makeError(Error::OutOfMemory);
            }
            referenceLimit = std::max(referenceLimit / 2u, 1u);
        }
        if (blasSizes.accelerationStructureSize > UINT32_MAX) { return makeError(Error::OutOfMemory); }
        uint64_t persistentBytes = blasSizes.accelerationStructureSize;
        if (blasSizes.accelerationStructureSize > desc.maxBlasStagingBytes) {
            log = "Dirty BLAS implicit build arena exceeds maxBlasStagingBytes";
            return makeError(Error::OutOfMemory);
        }
        uint32_t relocationBytes = 4u * 1024u * 1024u;
        if (const char* value = std::getenv("METALLIC_BLAS_STORAGE_BYTES")) {
            char* end = nullptr;
            const auto bytes = std::strtoull(value, &end, 10);
            if (end == value || *end != '\0' || bytes == 0 || bytes > std::min<uint64_t>(desc.maxBlasBytes, UINT32_MAX) ||
                bytes % clusterProperties.bottomLevelStorageAlignment != 0) {
                log = "METALLIC_BLAS_STORAGE_BYTES must be aligned, nonzero and within maxBlasBytes";
                return makeError(Error::InvalidArgument);
            }
            persistentBytes = bytes;
        }
        if (const char* value = std::getenv("METALLIC_BLAS_RELOCATE_BYTES")) {
            char* end = nullptr;
            const auto bytes = std::strtoull(value, &end, 10);
            if (end == value || *end != '\0' || bytes > UINT32_MAX) {
                log = "METALLIC_BLAS_RELOCATE_BYTES must be a 32-bit byte budget";
                return makeError(Error::InvalidArgument);
            }
            relocationBytes = uint32_t(bytes);
        }
        spdlog::info("[MeshletStreamRuntime] BLAS storageBytes={} referenceCapacity={} buildCapacity={}",
            persistentBytes,
            blasClusterReferenceCapacity_, blasBuildCapacity_);
        result = createAndPopulateHostStorageBuffer<MeshletStreamGPUInstanceBLAS>(
            device, asset_.instanceCount(), instanceBlasBuffer_, log,
            "MeshletStreamRuntime instance BLAS inputs",
            [](MeshletStreamGPUInstanceBLAS& instanceBlas, size_t) {
                instanceBlas = MeshletStreamGPUInstanceBLAS{};
            }, BufferUsageBits::TransferSource | BufferUsageBits::ShaderDeviceAddress);
        if (!result) { return result; }
        instanceBlasBufferState_ = ResourceState::Undefined;

        {
            rtRepresentationGroupCapacity_ = static_cast<uint32_t>(std::min(
                uint64_t(asset_.groupCount()) * 3u, uint64_t(blasClusterReferenceCapacity_)));
            result = createAndPopulateHostStorageBuffer<MeshletStreamGPUInstanceBLAS>(
                device, rtRepresentationCount_, rtRepresentationBuffer_, log,
                "MeshletStreamRuntime RT representations",
                [](MeshletStreamGPUInstanceBLAS& representation, size_t) { representation = {}; },
                BufferUsageBits::TransferSource | BufferUsageBits::ShaderDeviceAddress);
            if (!result) { return result; }
            const auto createRTBuffer = [&](uint64_t bytes, uint32_t stride,
                                            std::unique_ptr<Buffer>& buffer, std::string_view label) {
                return createNamedBuffer(device, BufferDesc{
                    .size = bytes, .structureStride = stride,
                    .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::ShaderDeviceAddress,
                    .memoryLocation = MemoryLocation::Device,
                }, buffer, log, label);
            };
            result = createRTBuffer(uint64_t(rtRepresentationGroupCapacity_) * sizeof(MeshletStreamGPURTRepresentationGroup),
                sizeof(MeshletStreamGPURTRepresentationGroup), rtRepresentationGroupBuffer_,
                "MeshletStreamRuntime RT representation groups");
            if (!result) { return result; }
            result = createRTBuffer(sizeof(MeshletStreamGPUActiveHeader), sizeof(MeshletStreamGPUActiveHeader),
                rtRepresentationHeaderBuffer_, "MeshletStreamRuntime RT representation header");
            if (!result) { return result; }
            result = createRTBuffer(uint64_t(rtRepresentationStateWordCount_) * sizeof(uint32_t), sizeof(uint32_t),
                rtRepresentationStateBuffer_, "MeshletStreamRuntime RT representation state");
            if (!result) { return result; }
            result = createRTBuffer(uint64_t(asset_.primitiveCount()) * 16u * sizeof(uint32_t), sizeof(uint32_t),
                rtRepresentationCacheBuffer_, "MeshletStreamRuntime RT representation cache");
            if (!result) { return result; }

            // LOD classification records followed by one actual terminal-cut
            // approximation record per primitive for owner demand importance.
            std::vector<MeshletStreamGPURTRepresentationLODMetadata> metadata(
                size_t(asset_.lodLevelCount()) + asset_.primitiveCount());
            std::vector<std::array<double, 6>> bounds(metadata.size(), {
                std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()});
            const auto includeBounds = [&](size_t level, const auto& group) {
                for (uint32_t axis = 0; axis < 3; ++axis) {
                    bounds[level][axis] = std::min(bounds[level][axis],
                        double(group.boundsCenterRadius[axis]) - group.boundsCenterRadius[3]);
                    bounds[level][axis + 3] = std::max(bounds[level][axis + 3],
                        double(group.boundsCenterRadius[axis]) + group.boundsCenterRadius[3]);
                }
            };
            for (const auto& group : asset_.groups()) {
                const uint32_t level = asset_.primitives()[group.primitiveIndex].lodLevelOffset + group.lodLevel;
                includeBounds(level, group);
                metadata[level].errorAndPadding[0] = std::max(metadata[level].errorAndPadding[0], group.maxQuadricError);
            }
            for (uint32_t primitive = 0; primitive < asset_.primitiveCount(); ++primitive) {
                const size_t output = size_t(asset_.lodLevelCount()) + primitive;
                // A terminal group's own error is the FLT_MAX stop sentinel.
                // Its clusters carry the approximation error of the groups
                // which generated them; original clusters have no such error.
                for (uint32_t terminal : asset_.primitiveTerminalGroups(primitive)) {
                    const auto& group = asset_.groups()[terminal];
                    includeBounds(output, group);
                    for (uint32_t cluster = 0; cluster < group.clusterCount; ++cluster) {
                        const uint32_t refined = asset_.refinedGroups()[group.clusterRefinedOffset + cluster];
                        if (refined == UINT32_MAX) { continue; }
                        const auto& source = asset_.groups()[refined];
                        includeBounds(output, source);
                        metadata[output].errorAndPadding[0] = std::max(
                            metadata[output].errorAndPadding[0], source.maxQuadricError);
                    }
                }
            }
            for (size_t level = 0; level < metadata.size(); ++level) {
                if (bounds[level][0] == std::numeric_limits<double>::infinity()) { continue; }
                double radiusSquared = 0.0;
                for (uint32_t axis = 0; axis < 3; ++axis) {
                    const double center = (bounds[level][axis] + bounds[level][axis + 3]) * 0.5;
                    metadata[level].boundsCenterRadius[axis] = static_cast<float>(center);
                    // Account for rounding the center, then round the enclosing
                    // radius outward so classification remains conservative.
                    const double extent = std::max(
                        std::abs(bounds[level][axis] - metadata[level].boundsCenterRadius[axis]),
                        std::abs(bounds[level][axis + 3] - metadata[level].boundsCenterRadius[axis]));
                    radiusSquared += extent * extent;
                }
                metadata[level].boundsCenterRadius[3] = std::nextafter(
                    static_cast<float>(std::sqrt(radiusSquared)), std::numeric_limits<float>::infinity());
            }
            result = createAndPopulateHostStorageBuffer<MeshletStreamGPURTRepresentationLODMetadata>(
                device, metadata.size(), rtRepresentationMetadataBuffer_, log,
                "MeshletStreamRuntime RT LOD and fallback metadata",
                [&metadata](MeshletStreamGPURTRepresentationLODMetadata& output, size_t index) { output = metadata[index]; },
                BufferUsageBits::TransferSource);
            if (!result) { return result; }
        }

        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = std::max<uint64_t>(
                    static_cast<uint64_t>(blasBuildCapacity_) * sizeof(MeshletStreamGPUBLASBuildInfo),
                    sizeof(MeshletStreamGPUBLASBuildInfo)),
                .structureStride = sizeof(MeshletStreamGPUBLASBuildInfo),
                .usage = BufferUsageBits::Storage |
                    BufferUsageBits::AccelerationStructureBuildInput |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            blasBuildInfoBuffer_,
            log,
            "MeshletStreamRuntime BLAS build infos");
        if (!result) {
            return result;
        }
        blasBuildInfoBufferState_ = ResourceState::Undefined;

        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = static_cast<uint64_t>(blasClusterReferenceCapacity_) * sizeof(uint64_t),
                .structureStride = sizeof(uint64_t),
                .usage = BufferUsageBits::Storage |
                    BufferUsageBits::AccelerationStructureBuildInput |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            blasClusterReferenceBuffer_,
            log,
            "MeshletStreamRuntime BLAS cluster references");
        if (!result) {
            return result;
        }
        blasClusterReferenceBufferState_ = ResourceState::Undefined;
        blasClusterReferenceAddress_ = blasClusterReferenceBuffer_->deviceAddress();
        if (blasClusterReferenceAddress_ == 0) {
            log = "MeshletStreamRuntime BLAS cluster reference buffer has no device address";
            return makeError(Error::Failure);
        }

        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = persistentBytes,
                .usage = BufferUsageBits::AccelerationStructureStorage |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            blasStorageBuffer_,
            log,
            "MeshletStreamRuntime dynamic BLAS storage");
        if (!result) {
            return result;
        }
        const uint64_t scratchAlignment = clusterProperties.scratchAlignment;
        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = blasSizes.buildScratchSize + scratchAlignment - 1u,
                .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            blasScratchBuffer_,
            log,
            "MeshletStreamRuntime dynamic BLAS scratch");
        if (!result) {
            return result;
        }
        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = static_cast<uint64_t>(blasBuildCapacity_) * sizeof(uint64_t),
                .structureStride = sizeof(uint64_t),
                .usage = BufferUsageBits::Storage |
                    BufferUsageBits::AccelerationStructureStorage |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            blasAddressBuffer_,
            log,
            "MeshletStreamRuntime dynamic BLAS addresses");
        if (!result) {
            return result;
        }
        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = static_cast<uint64_t>(blasBuildCapacity_) * sizeof(uint32_t),
                .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            blasSizeBuffer_,
            log,
            "MeshletStreamRuntime dynamic BLAS sizes");
        if (!result) {
            return result;
        }

        if (blasStorageBuffer_->deviceAddress() == 0 ||
            blasScratchBuffer_->deviceAddress() == 0 ||
            blasAddressBuffer_->deviceAddress() == 0 ||
            blasSizeBuffer_->deviceAddress() == 0) {
            log = "MeshletStreamRuntime dynamic BLAS buffers have no device addresses";
            return makeError(Error::Failure);
        }

        gpuBlasAllocator_ = std::make_unique<GPUBLASAllocator>();
        const uint64_t importanceOffset = (uint64_t(asset_.groupCount()) * 3u +
            uint64_t(asset_.lodLevelCount()) * 4u + uint64_t(asset_.primitiveCount()) * 12u +
            uint64_t(asset_.instanceCount()) * 4u) * sizeof(uint32_t);
        const uint64_t importanceAddress = rtRepresentationStateBuffer_->deviceAddress() + importanceOffset;
        const uint64_t priorityOrderAddress = importanceAddress +
            uint64_t(rtRepresentationCount_) * sizeof(MeshletStreamGPURTRepresentationImportance);
        const uint64_t priorityCacheControlAddress = priorityOrderAddress +
            uint64_t(rtRepresentationCount_) * 6u * sizeof(uint32_t);
        result = gpuBlasAllocator_->initialize(device,
            *rtRepresentationBuffer_,
            *blasHeaderBuffer_, *blasBuildInfoBuffer_, *blasSizeBuffer_, *blasAddressBuffer_, *blasStorageBuffer_,
            blasClusterReferenceAddress_, instanceCapacity, blasSizes.accelerationStructureSize,
            clusterProperties, relocationBytes, *rtRepresentationStateBuffer_,
            importanceAddress, priorityOrderAddress, priorityCacheControlAddress,
            blasClusterReferenceCapacity_, blasBuildCapacity_, feedbackQueueAccess, log, pipelineCache);
        if (!result) { return result; }
        spdlog::info("[MeshletStreamRuntime] GPU BLAS allocator persistentBytes={} stagingBytes={} relocationBudget={}",
            persistentBytes, blasSizes.accelerationStructureSize, relocationBytes);

        if (desc.maxFallbackBlasBytes == 0) {
            log = "MeshletStreamRuntime fallback BLAS budget must be non-zero";
            return makeError(Error::InvalidArgument);
        }
        if (lockedFallbackPrimitives.empty()) {
            log = "MeshletStreamRuntime cluster RTX requires at least one locked fallback primitive";
            return makeError(Error::OutOfMemory);
        }

        const uint64_t bottomLevelAlignment = clusterProperties.bottomLevelStorageAlignment;
        if (bottomLevelAlignment == 0) {
            log = "MeshletStreamRuntime fallback BLAS alignment is unavailable";
            return makeError(Error::Failure);
        }
        std::unordered_map<uint32_t, ClusterAccelerationStructureBuildSizes> sizeCache;
        uint64_t totalFallbackReferences = 0;
        uint64_t fallbackStorageBytes = 0;
        uint64_t fallbackScratchBytes = 0;
        fallbackBlasPrimitives_.reserve(lockedFallbackPrimitives.size());
        for (uint32_t primitiveIndex : lockedFallbackPrimitives) {
            uint64_t primitiveReferences = 0;
            for (uint32_t groupIndex : asset_.primitiveTerminalGroups(primitiveIndex)) {
                const uint32_t pageIndex = asset_.groups()[groupIndex].pageIndex;
                const uint32_t clusterCount = asset_.pages()[pageIndex].clusterCount;
                if (clusterCount > std::numeric_limits<uint64_t>::max() - primitiveReferences) {
                    log = "MeshletStreamRuntime primitive fallback CLAS reference count overflowed";
                    return makeError(Error::InvalidArgument);
                }
                primitiveReferences += clusterCount;
            }
            if (primitiveReferences == 0 || primitiveReferences > std::numeric_limits<uint32_t>::max()) {
                log = "MeshletStreamRuntime primitive fallback CLAS reference count overflowed";
                return makeError(Error::InvalidArgument);
            }
            const uint32_t clusterCount = static_cast<uint32_t>(primitiveReferences);
            auto [iter, inserted] = sizeCache.try_emplace(clusterCount);
            if (inserted) {
                result = device.queryClusterAccelerationStructureBottomLevelBuildSizes(ClusterAccelerationStructureBottomLevelBuildSizesDesc{
                        .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                        .maxClusterCountPerAccelerationStructure = clusterCount,
                        .maxTotalClusterCount = clusterCount,
                        .maxAccelerationStructureCount = 1,
                    }).transform([&](auto rhiValue) { iter->second = std::move(rhiValue); });
                if (!result ||
                    iter->second.accelerationStructureSize == 0 ||
                    iter->second.buildScratchSize == 0) {
                    log = std::string("queryClusterAccelerationStructureBottomLevelBuildSizes(fallback BLAS) returned ") +
                        resultToString(result);
                    return result ? makeError(Error::Failure) : result;
                }
            }
            if (fallbackStorageBytes >
                std::numeric_limits<uint64_t>::max() - (bottomLevelAlignment - 1u)) {
                log = "MeshletStreamRuntime fallback BLAS storage alignment overflowed";
                return makeError(Error::InvalidArgument);
            }
            const uint64_t storageOffset = alignUp(fallbackStorageBytes, bottomLevelAlignment);
            if (storageOffset > desc.maxFallbackBlasBytes ||
                iter->second.accelerationStructureSize > desc.maxFallbackBlasBytes - storageOffset) {
                log = "MeshletStreamRuntime maxFallbackBlasBytes cannot hold all terminal fallback BLASes";
                return makeError(Error::OutOfMemory);
            }
            if (primitiveReferences > std::numeric_limits<uint64_t>::max() - totalFallbackReferences) {
                log = "MeshletStreamRuntime total fallback CLAS reference count overflowed";
                return makeError(Error::InvalidArgument);
            }
            fallbackBlasPrimitives_.push_back(FallbackBLASPrimitive{
                .primitiveIndex = primitiveIndex,
                .referenceCount = clusterCount,
                .referenceOffset = totalFallbackReferences,
                .storageOffset = storageOffset,
            });
            totalFallbackReferences += primitiveReferences;
            if (iter->second.accelerationStructureSize >
                std::numeric_limits<uint64_t>::max() - storageOffset) {
                log = "MeshletStreamRuntime fallback BLAS storage size overflowed";
                return makeError(Error::InvalidArgument);
            }
            fallbackStorageBytes = storageOffset + iter->second.accelerationStructureSize;
            fallbackScratchBytes = std::max(fallbackScratchBytes, iter->second.buildScratchSize);
        }
        if (fallbackBlasPrimitives_.empty()) {
            log = "MeshletStreamRuntime maxFallbackBlasBytes cannot hold one locked fallback primitive";
            return makeError(Error::OutOfMemory);
        }
        if (totalFallbackReferences > std::numeric_limits<uint64_t>::max() / sizeof(uint64_t)) {
            log = "MeshletStreamRuntime total fallback CLAS reference bytes overflowed";
            return makeError(Error::InvalidArgument);
        }

        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = fallbackStorageBytes,
                .usage = BufferUsageBits::AccelerationStructureStorage |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            fallbackBlasStorageBuffer_,
            log,
            "MeshletStreamRuntime fallback BLAS storage");
        if (!result) {
            return result;
        }
        const uint64_t fallbackStorageAddress =
            fallbackBlasStorageBuffer_->deviceAddress();

        if (!clasPool_->usesGPUAllocation()) {
            result = createNamedBuffer(
                device,
                BufferDesc{
                    .size = fallbackScratchBytes + scratchAlignment - 1u,
                    .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
                    .memoryLocation = MemoryLocation::Device,
                },
                fallbackBlasScratchBuffer_,
                log,
                "MeshletStreamRuntime fallback BLAS scratch");
            if (!result) {
                return result;
            }
        }
        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = totalFallbackReferences * sizeof(uint64_t),
                .structureStride = sizeof(uint64_t),
                .usage = BufferUsageBits::Storage |
                    BufferUsageBits::AccelerationStructureBuildInput |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::HostUpload,
            },
            fallbackBlasReferenceBuffer_,
            log,
            "MeshletStreamRuntime fallback BLAS references");
        if (!result) {
            return result;
        }
        const uint64_t fallbackReferenceAddress =
            fallbackBlasReferenceBuffer_->deviceAddress();

        auto createFallbackHostBuffer = [&device, &log](
                                            uint64_t size,
                                            BufferUsageBits usage,
                                            std::unique_ptr<Buffer>& buffer,
                                            std::string_view label) {
            return createNamedBuffer(
                device,
                BufferDesc{
                    .size = size,
                    .usage = usage,
                    .memoryLocation = MemoryLocation::HostUpload,
                },
                buffer,
                log,
                label);
        };
        const uint64_t fallbackPrimitiveCount = fallbackBlasPrimitives_.size();
        const uint64_t fallbackBuildInfoBytes =
            fallbackPrimitiveCount * sizeof(MeshletStreamGPUBLASBuildInfo);
        const uint64_t fallbackDestinationBytes = fallbackPrimitiveCount * sizeof(uint64_t);
        const uint64_t primitiveAddressBytes =
            static_cast<uint64_t>(asset_.primitiveCount()) * sizeof(uint64_t);
        if (!clasPool_->usesGPUAllocation()) {
            result = createFallbackHostBuffer(
                fallbackBuildInfoBytes,
                BufferUsageBits::AccelerationStructureBuildInput | BufferUsageBits::ShaderDeviceAddress,
                fallbackBlasBuildInfoBuffer_,
                "MeshletStreamRuntime fallback BLAS build infos");
            if (!result) {
                return result;
            }
            auto* fallbackBuildInfos = static_cast<MeshletStreamGPUBLASBuildInfo*>(
                fallbackBlasBuildInfoBuffer_->map());
            if (fallbackBuildInfos == nullptr) {
                log = "MeshletStreamRuntime fallback BLAS build info buffer map failed";
                return makeError(Error::Failure);
            }
            for (size_t fallbackIndex = 0;
                 fallbackIndex < fallbackBlasPrimitives_.size();
                 ++fallbackIndex) {
                const FallbackBLASPrimitive& fallback = fallbackBlasPrimitives_[fallbackIndex];
                const uint64_t referenceAddress = fallbackReferenceAddress +
                    fallback.referenceOffset * sizeof(uint64_t);
                fallbackBuildInfos[fallbackIndex] = MeshletStreamGPUBLASBuildInfo{
                    .clusterReferencesCount = fallback.referenceCount,
                    .clusterReferencesStride = sizeof(uint64_t),
                    .clusterReferencesAddressLow = static_cast<uint32_t>(referenceAddress),
                    .clusterReferencesAddressHigh = static_cast<uint32_t>(referenceAddress >> 32u),
                };
            }
            fallbackBlasBuildInfoBuffer_->flush({0, fallbackBuildInfoBytes});
            fallbackBlasBuildInfoBuffer_->unmap();

            result = createFallbackHostBuffer(
                fallbackDestinationBytes,
                BufferUsageBits::Storage |
                    BufferUsageBits::AccelerationStructureStorage |
                    BufferUsageBits::AccelerationStructureBuildInput |
                    BufferUsageBits::ShaderDeviceAddress,
                fallbackBlasDestinationBuffer_,
                "MeshletStreamRuntime fallback BLAS destinations");
            if (!result) {
                return result;
            }
            auto* fallbackDestinations = static_cast<uint64_t*>(fallbackBlasDestinationBuffer_->map());
            if (fallbackDestinations == nullptr) {
                log = "MeshletStreamRuntime fallback BLAS destination buffer map failed";
                return makeError(Error::Failure);
            }
            for (size_t fallbackIndex = 0;
                 fallbackIndex < fallbackBlasPrimitives_.size();
                 ++fallbackIndex) {
                fallbackDestinations[fallbackIndex] =
                    fallbackStorageAddress + fallbackBlasPrimitives_[fallbackIndex].storageOffset;
            }
            fallbackBlasDestinationBuffer_->flush({0, fallbackDestinationBytes});
            fallbackBlasDestinationBuffer_->unmap();

        }
        result = createFallbackHostBuffer(
            primitiveAddressBytes,
            BufferUsageBits::Storage | BufferUsageBits::TransferSource,
            fallbackBlasAddressBuffer_,
            "MeshletStreamRuntime fallback BLAS address table");
        if (!result) {
            return result;
        }
        auto* fallbackAddresses = static_cast<uint64_t*>(fallbackBlasAddressBuffer_->map());
        if (fallbackAddresses == nullptr) {
            log = "MeshletStreamRuntime fallback BLAS address table map failed";
            return makeError(Error::Failure);
        }
        std::fill_n(fallbackAddresses, asset_.primitiveCount(), uint64_t{0});
        fallbackBlasAddressBuffer_->flush({0, primitiveAddressBytes});
        fallbackBlasAddressBuffer_->unmap();

        if (fallbackStorageAddress == 0 || fallbackReferenceAddress == 0 ||
            (!clasPool_->usesGPUAllocation() &&
                (fallbackBlasScratchBuffer_->deviceAddress() == 0 ||
                    fallbackBlasBuildInfoBuffer_->deviceAddress() == 0 ||
                    fallbackBlasDestinationBuffer_->deviceAddress() == 0))) {
            log = "MeshletStreamRuntime fallback BLAS buffers have no device addresses";
            return makeError(Error::Failure);
        }

        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = static_cast<uint64_t>(asset_.instanceCount()) *
                    sizeof(RayTracingGPUInstance),
                .structureStride = sizeof(RayTracingGPUInstance),
                .usage = BufferUsageBits::Storage |
                    BufferUsageBits::TransferSource |
                    BufferUsageBits::AccelerationStructureBuildInput |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            tlasInstanceBuffer_,
            log,
            "MeshletStreamRuntime TLAS instances");
        if (!result) {
            return result;
        }
        tlasInstanceBufferState_ = ResourceState::Undefined;
        const RayTracingAccelerationStructureBuildInputs tlasInputs{
            .type = RayTracingAccelerationStructureType::TopLevel,
            .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
            .instanceCount = asset_.instanceCount(),
        };
        RayTracingAccelerationStructureBuildSizes tlasSizes;
        result = device.queryRayTracingAccelerationStructureBuildSizes(tlasInputs).transform([&](auto rhiValue) { tlasSizes = std::move(rhiValue); });
        if (!result) {
            log = resultMessage(
                "queryRayTracingAccelerationStructureBuildSizes(MeshletStreamRuntime TLAS)",
                result);
            return result;
        }

        RayTracingAccelerationStructureProperties rtasProperties;
        result = device.queryRayTracingAccelerationStructureProperties().transform([&](auto rhiValue) { rtasProperties = std::move(rhiValue); });
        if (!result) {
            log = resultMessage(
                "queryRayTracingAccelerationStructureProperties(MeshletStreamRuntime)",
                result);
            return result;
        }
        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = tlasSizes.buildScratchSize + rtasProperties.scratchAlignment - 1u,
                .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            tlasScratchBuffer_,
            log,
            "MeshletStreamRuntime TLAS scratch");
        if (!result) {
            return result;
        }
        result = device.createRayTracingAccelerationStructure(RayTracingAccelerationStructureDesc{
                .type = RayTracingAccelerationStructureType::TopLevel,
                .buildFlags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                .size = tlasSizes.accelerationStructureSize,
            }).transform([&](auto rhiValue) { tlas_ = std::move(rhiValue); });
        if (!result) {
            log = resultMessage(
                "createRayTracingAccelerationStructure(MeshletStreamRuntime TLAS)",
                result);
            return result;
        }
    }
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = pageTableByteSize,
            .structureStride = sizeof(StreamPageTableEntry),
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination |
                (clusterRtxEnabled_ ? BufferUsageBits::ShaderDeviceAddress : BufferUsageBits::None) |
                (debugReadbackEnabled_ ? BufferUsageBits::TransferSource : BufferUsageBits::None),
            .memoryLocation = MemoryLocation::Device,
        },
        pageTableBuffer_,
        log,
        "MeshletStreamRuntime page table");
    if (!result) {
        return result;
    }
    pageTableState_ = ResourceState::Undefined;
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = requestByteSize,
            .structureStride = sizeof(uint32_t),
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = feedbackQueueAccess,
        },
        requestBuffer_,
        log,
        "MeshletStreamRuntime request");
    if (!result) {
        return result;
    }
    requestBufferState_ = ResourceState::Undefined;
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = requestReadbackByteSize + kMeshletStreamDemandStatsWords * sizeof(uint32_t) +
                sizeof(MeshletStreamGPUBLASHeader) + sizeof(recentBlasAllocatorState_),
            .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback,
        },
        requestReadbackBuffer_,
        log,
        "MeshletStreamRuntime request readback");
    if (!result) {
        return result;
    }
    requestReadbacks_.resize(std::max(desc.queuedFrameCount, 1u) + 1u);
    BufferDesc readbackDesc = requestReadbackBuffer_->desc();
    readbackDesc.queueAccess = feedbackQueueAccess;
    for (auto& readback : requestReadbacks_) {
        result = createNamedBuffer(device, readbackDesc, readback.buffer,
            log, "MeshletStreamRuntime completed feedback");
        if (!result) { return result; }
    }
    if (requestCopyQueue_) {
        result = requestCopyTracker_.initialize(device, *requestCopyQueue_);
        if (!result) {
            log += resultMessage("initialize meshlet feedback copy queue", result);
            return result;
        }
    }
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = sizeof(StreamRequestBufferHeader),
            .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload,
        },
        requestClearBuffer_,
        log,
        "MeshletStreamRuntime request clear");
    if (!result) {
        return result;
    }
    StreamRequestBufferHeader clearHeader{
        .maxLoadRequests = maxGpuPageRequests_,
        .maxUnloadRequests = maxGpuPageUnloadRequests_,
    };
    result = updateHostBuffer(*requestClearBuffer_, &clearHeader, sizeof(clearHeader));
    if (!result) {
        return result;
    }
    result = createHostStorageBuffer(
        device,
        sizeof(MeshletStreamGPUParams),
        paramsBuffer_,
        log,
        "MeshletStreamRuntime params", clusterRtxEnabled_ ? BufferUsageBits::ShaderDeviceAddress : BufferUsageBits::None);
    if (!result) {
        return result;
    }
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = static_cast<uint64_t>(visibleClusterCapacity()) *
                sizeof(CompactStreamVisibleRecord),
            .structureStride = sizeof(CompactStreamVisibleRecord),
            .usage = debugReadbackEnabled_ ? BufferUsageBits::Storage | BufferUsageBits::TransferSource : BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
        },
        visibleClusterBuffer_,
        log,
        "MeshletStreamRuntime visible clusters");
    if (!result) {
        return result;
    }
    spdlog::info("[MeshletStreamRuntime] Visible records capacity={} stride={} bytes={}",
        visibleClusterCapacity(), sizeof(CompactStreamVisibleRecord), visibleClusterBuffer_->desc().size);
    visibleClusterBufferState_ = ResourceState::Undefined;
    result = createHostStorageBuffer(
        device,
        sizeof(MeshletStreamGPURasterBindings),
        rasterBindingsBuffer_,
        log,
        "MeshletStreamRuntime raster bindings");
    if (!result) {
        return result;
    }
    result = createHostStorageBuffer(
        device,
        sizeof(ViewConstants),
        fallbackViewConstantsBuffer_,
        log,
        "MeshletStreamRuntime fallback view constants");
    if (!result) {
        return result;
    }

    residentPageFrames_.resize(std::max(desc.queuedFrameCount, 1u));
    for (ResidentPageFrame& frame : residentPageFrames_) {
        result = createHostStorageBuffer(
            device,
            std::max<uint64_t>(
                static_cast<uint64_t>(residentPageCapacity_) * sizeof(uint32_t),
                sizeof(uint32_t)),
            frame.buffer,
            log,
            "MeshletStreamRuntime resident pages");
        if (!result) {
            return result;
        }
    }

    if (uint64_t(desc.rasterMaterialTextureCapacity) + 4u > device.capabilities().maxBindlessSampledImages) {
        log = "Stream raster material textures exceed the device descriptor capacity";
        return makeError(Error::Unsupported);
    }
    result = metallic::render::ResourceRegistry::forDevice(device).transform([&](auto rhiValue) { registry_ = std::move(rhiValue); });
    if (!result) { return result; }
    result = allocateAndWriteBuffer(*registry_, *pageBuffer_, pageHandle_, log, "meshlet stream pages");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *activeGroupBuffer_, activeGroupHandle_, log, "meshlet stream active groups");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *activeHeaderBuffer_, activeHeaderHandle_, log, "meshlet stream active header");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *pageTableBuffer_, pageTableHandle_, log, "meshlet stream page table");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *paramsBuffer_, paramsHandle_, log, "meshlet stream params");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(
        *registry_,
        *visibleClusterBuffer_,
        visibleClusterHandle_,
        log,
        "meshlet stream visible clusters");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(
        *registry_,
        *rasterBindingsBuffer_,
        rasterBindingsHandle_,
        log,
        "meshlet stream raster bindings");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(
        *registry_,
        *fallbackViewConstantsBuffer_,
        fallbackViewConstantsHandle_,
        log,
        "meshlet stream fallback view constants");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *rasterInstanceCandidatesBuffer_,
        rasterInstanceCandidatesHandle_, log, "meshlet stream instance candidates");
    if (!result) { return result; }
    result = updateRasterBindings(MeshletStreamGPURasterBindings{});
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *requestBuffer_, requestHandle_, log, "meshlet stream request");
    if (!result) {
        return result;
    }
    for (ResidentPageFrame& frame : residentPageFrames_) {
        result = allocateAndWriteBuffer(
            *registry_,
            *frame.buffer,
            frame.handle,
            log,
            "meshlet stream resident pages");
        if (!result) {
            return result;
        }
    }
    result = allocateAndWriteBuffer(*registry_, *instanceBuffer_, instanceHandle_, log, "meshlet stream instances");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *primitiveBuffer_, primitiveHandle_, log, "meshlet stream primitives");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *lodLevelBuffer_, lodLevelHandle_, log, "meshlet stream LOD levels");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *groupBuffer_, groupHandle_, log, "meshlet stream groups");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *lodTopologyBuffer_, lodTopologyHandle_, log, "meshlet stream LOD topology");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *lodStateBuffer_, lodStateHandle_, log, "meshlet stream LOD frontier");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *demandBuffer_, demandHandle_, log, "meshlet stream demand");
    if (!result) { return result; }
    result = allocateAndWriteBuffer(*registry_, *nodeBuffer_, nodeHandle_, log, "meshlet stream hierarchy nodes");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(
        *registry_,
        *drawIndirectBuffer_,
        drawIndirectHandle_,
        log,
        "meshlet stream draw indirect");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(
        *registry_,
        *traversalHeaderBuffer_,
        traversalHeaderHandle_,
        log,
        "meshlet stream traversal header");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(
        *registry_,
        *traversalWorkBuffer_,
        traversalWorkHandle_,
        log,
        "meshlet stream traversal work");
    if (!result) {
        return result;
    }
    if (clasPool_ != nullptr) {
        result = allocateAndWriteBuffer(
            *registry_,
            *clasPool_->clusterAddressBuffer(),
            clasAddressHandle_,
            log,
            "meshlet stream CLAS addresses");
        if (!result) {
            return result;
        }
        result = allocateAndWriteBuffer(
            *registry_,
            *clasPool_->pageTableBuffer(),
            clasPageTableHandle_,
            log,
            "meshlet stream CLAS page table");
        if (!result) {
            return result;
        }
    }
    if (desc.enableClusterRtx) {
        result = allocateAndWriteBuffer(
            *registry_,
            *blasHeaderBuffer_,
            blasHeaderHandle_,
            log,
            "meshlet stream BLAS header");
        if (!result) {
            return result;
        }
        result = allocateAndWriteBuffer(
            *registry_,
            *instanceBlasBuffer_,
            instanceBlasHandle_,
            log,
            "meshlet stream instance BLAS inputs");
        if (!result) {
            return result;
        }
        if (blasRepresentationsEnabled_) {
            for (auto [buffer, handle, label] : {
                     std::tuple{rtRepresentationBuffer_.get(), &rtRepresentationHandle_, "meshlet RT representations"},
                     std::tuple{rtRepresentationGroupBuffer_.get(), &rtRepresentationGroupHandle_, "meshlet RT representation groups"},
                     std::tuple{rtRepresentationHeaderBuffer_.get(), &rtRepresentationHeaderHandle_, "meshlet RT representation header"},
                     std::tuple{rtRepresentationStateBuffer_.get(), &rtRepresentationStateHandle_, "meshlet RT representation state"},
                     std::tuple{rtRepresentationCacheBuffer_.get(), &rtRepresentationCacheHandle_, "meshlet RT representation cache"},
                     std::tuple{rtRepresentationMetadataBuffer_.get(), &rtRepresentationMetadataHandle_, "meshlet RT representation metadata"}}) {
                result = allocateAndWriteBuffer(*registry_, *buffer, *handle, log, label);
                if (!result) { return result; }
            }
        }
        result = allocateAndWriteBuffer(
            *registry_,
            *blasBuildInfoBuffer_,
            blasBuildInfoHandle_,
            log,
            "meshlet stream BLAS build infos");
        if (!result) {
            return result;
        }
        result = allocateAndWriteBuffer(
            *registry_,
            *blasClusterReferenceBuffer_,
            blasClusterReferenceHandle_,
            log,
            "meshlet stream BLAS cluster references");
        if (!result) {
            return result;
        }
        result = allocateAndWriteBuffer(
            *registry_,
            *fallbackBlasAddressBuffer_,
            fallbackBlasAddressHandle_,
            log,
            "meshlet stream fallback BLAS addresses");
        if (!result) {
            return result;
        }
        result = allocateAndWriteBuffer(
            *registry_,
            *blasAddressBuffer_,
            dynamicBlasAddressHandle_,
            log,
            "meshlet stream dynamic BLAS addresses");
        if (!result) {
            return result;
        }
        result = allocateAndWriteBuffer(
            *registry_,
            *tlasInstanceBuffer_,
            tlasInstanceHandle_,
            log,
            "meshlet stream TLAS instances");
        if (!result) {
            return result;
        }
    }

    phase.next("streamInit.updatePass");
    updatePass_ = std::make_unique<UpdatePass>();
    result = updatePass_->initialize(device, *registry_, updateByteSize, desc.queuedFrameCount, log, pipelineCache);
    if (!result) {
        return result;
    }
    phase.next("streamInit.traversalPass");
    traversalPass_ = std::make_unique<TraversalPass>();
    result = traversalPass_->initialize(device, log, pipelineCache);
    if (!result) {
        return result;
    }
    phase.next("streamInit.activePass");
    activeBuildPass_ = std::make_unique<ActiveBuildPass>();
    result = activeBuildPass_->initialize(device, log, pipelineCache);
    if (!result) {
        return result;
    }
    if (desc.enableClusterRtx) {
        blasInputPass_ = std::make_unique<BLASInputPass>();
        result = blasInputPass_->initialize(device, log, pipelineCache);
        if (!result) {
            return result;
        }
        tlasInputPass_ = std::make_unique<TLASInputPass>();
        result = tlasInputPass_->initialize(device, log, pipelineCache);
        if (!result) {
            return result;
        }
        if (clasPool_->usesGPUAllocation()) {
            gpuFallbackPass_ = std::make_unique<GPUFallbackPass>();
            result = gpuFallbackPass_->initialize(*this, device, log);
            if (!result) { return result; }
        }
    }

    frameUploads_.resize(std::max(desc.queuedFrameCount, 1u));
    for (size_t i = 1; i < frameUploads_.size(); ++i) {
        auto& slot = frameUploads_[i];
        if (!(result = device.createBuffer(paramsBuffer_->desc()).transform([&](auto rhiValue) { slot.params = std::move(rhiValue); })) ||
            !(result = device.createBuffer(rasterBindingsBuffer_->desc()).transform([&](auto rhiValue) { slot.raster = std::move(rhiValue); })) ||
            !(result = device.createBuffer(requestClearBuffer_->desc()).transform([&](auto rhiValue) { slot.clear = std::move(rhiValue); })) ||
            !(result = device.createBuffer(rasterInstanceCandidatesBuffer_->desc()).transform([&](auto rhiValue) { slot.instanceCandidates = std::move(rhiValue); })) ||
            !(result = device.createBuffer(fallbackViewConstantsBuffer_->desc()).transform([&](auto rhiValue) { slot.fallbackView = std::move(rhiValue); })) ||
            !(result = allocateAndWriteBuffer(*registry_, *slot.params, slot.paramsHandle, log, "stream frame params")) ||
            !(result = allocateAndWriteBuffer(*registry_, *slot.instanceCandidates, slot.instanceCandidatesHandle, log, "stream frame instance candidates")) ||
            !(result = allocateAndWriteBuffer(*registry_, *slot.fallbackView, slot.fallbackViewHandle, log, "stream frame fallback view")) ||
            !(result = allocateAndWriteBuffer(*registry_, *slot.raster, slot.rasterHandle, log, "stream frame raster"))) {
            return result;
        }
    }
    return {};
}

void MeshletStreamRuntime::reset()
{
    // These submissions are detached from the frame that retains the stream.
    // Drain them before releasing the source or destination buffers.
    (void)requestCopyTracker_.reset();
    requestCopyCompletion_ = {};
    requestCopyQueue_ = nullptr;
    tessellation_.reset();
    ++shadingStateRevision_;
    sceneReadinessCache_ = std::make_shared<SceneReadinessCache>();
    rasterSnapshotFrozen_ = false;
    sourceResidencyFrozen_ = false;
    diagnosticBlasResetEpoch_ = 0;
    ++debugGeneration_;
    debugRequestSourceKnown_ = false;
    tlasBuilt_ = false;
    topLevelBuildPending_ = false;
    residency_.reset();
    asset_.close();
    drawBounds_.reset();
    shadowGeometryRevision_ = 0;
    sceneTransformRevision_ = 0;
    sceneVisibilityRevision_ = 0;
    sceneResourceIdentity_ = 0;
    runtimeRenderNodeIndices_.clear();
    gpuSceneInstanceMapping_.clear();
    rasterInstanceCandidates_.clear();
    pageBuffer_.reset();
    activeGroupBuffer_.reset();
    activeHeaderBuffer_.reset();
    pageTableBuffer_.reset();
    requestBuffer_.reset();
    requestReadbackBuffer_.reset();
    requestReadbacks_.clear();
    shadowRequestReadbacks_.clear();
    device_ = nullptr;
    consumedRequestFrame_ = 0;
    maintenancePrepared_ = false;
    requestClearBuffer_.reset();
    frameUploads_.clear();
    currentUploadSlot_ = 0;
    paramsBuffer_.reset();
    visibleClusterBuffer_.reset();
    rasterBindingsBuffer_.reset();
    fallbackViewConstantsBuffer_.reset();
    residentPageFrames_.clear();
    instanceBuffer_.reset();
    rasterInstanceCandidatesBuffer_.reset();
    primitiveBuffer_.reset();
    lodLevelBuffer_.reset();
    groupBuffer_.reset();
    lodTopologyBuffer_.reset();
    immutableMetadataUpload_.reset();
    deviceImmutableMetadata_ = false;
    lodStateBuffer_.reset();
    demandBuffer_.reset();
    demandHandle_ = {};
    demandBufferState_ = ResourceState::Undefined;
    demandTaskOffset_ = 0;
    demandTaskCount_ = 0;
    originalTopologyHash_ = 0;
    primitiveMetadataHash_ = 0;
    demandInstanceOffsetsOffset_ = 0;
    distributedPageDemand_ = false;
    currentFrameDistributedDemand_ = true;
    currentFrameQuiescentCutReused_ = false;
    if (quiescentCutState_) { quiescentCutState_->valid = false; }
    lastConsumedFeedbackFrame_ = 0;
    lastConsumedLoadCounter_ = UINT32_MAX;
    lastConsumedLoadOverflowCounter_ = UINT32_MAX;
    lastConsumedUnloadComplete_ = false;
    currentFrameFrontierWave32_ = false;
    distributedDemandMinGroups_ = 65536;
    recentDemandGroupTests_ = UINT32_MAX;
    recentDemandStats_ = {};
    lodTransitionHistoryBytes_ = 0;
    recentPrefetchGpuRequests_ = 0;
    recentPrefetchGpuDropped_ = 0;
    lodInstanceOffsetsOffset_ = 0;
    lodStateBufferState_ = ResourceState::Undefined;
    lodHistoryState_ = std::make_shared<MeshletStreamLODHistoryState>();
    rtLodHistoryBytes_ = 0;
    rtLodPolicyRevision_ = 1;
    rtLodDisplayPixelError_ = 1.5f;
    nodeBuffer_.reset();
    drawIndirectBuffer_.reset();
    traversalHeaderBuffer_.reset();
    traversalWorkBuffer_.reset();
    blasHeaderBuffer_.reset();
    blasCacheInitialized_ = std::make_shared<bool>(false);
    gpuBlasAllocator_.reset();
    recentBlasAllocatorState_ = {};
    instanceBlasBuffer_.reset();
    rtRepresentationBuffer_.reset();
    rtRepresentationGroupBuffer_.reset();
    rtRepresentationHeaderBuffer_.reset();
    rtRepresentationStateBuffer_.reset();
    rtRepresentationCacheBuffer_.reset();
    rtRepresentationMetadataBuffer_.reset();
    blasBuildInfoBuffer_.reset();
    blasClusterReferenceBuffer_.reset();
    blasStorageBuffer_.reset();
    blasScratchBuffer_.reset();
    blasAddressBuffer_.reset();
    blasSizeBuffer_.reset();
    gpuFallbackPass_.reset();
    fallbackBlasStorageBuffer_.reset();
    fallbackBlasScratchBuffer_.reset();
    fallbackBlasReferenceBuffer_.reset();
    fallbackBlasBuildInfoBuffer_.reset();
    fallbackBlasDestinationBuffer_.reset();
    fallbackBlasAddressBuffer_.reset();
    tlasInstanceBuffer_.reset();
    tlasScratchBuffer_.reset();
    tlas_.reset();
    registry_.reset();
    updatePass_.reset();
    traversalPass_.reset();
    activeBuildPass_.reset();
    blasInputPass_.reset();
    tlasInputPass_.reset();
    clasPool_.reset();
    pendingClasPlans_.clear();
    pendingClasPages_.clear();
    queuedClasPages_.clear();
    maxClasBuildClusters_ = 0;
    coldPageRetentionFrames_ = 0;
    adaptivePageRetention_ = false;
    geometryReclaimReserveBytes_ = 0;
    geometryDemandReserveBytes_ = 0;
    maxDevicePageBytes_ = 0;
    clusterRtxEnabled_ = false;
    pageHandle_ = {};
    activeGroupHandle_ = {};
    activeHeaderHandle_ = {};
    pageTableHandle_ = {};
    paramsHandle_ = {};
    visibleClusterHandle_ = {};
    rasterBindingsHandle_ = {};
    fallbackViewConstantsHandle_ = {};
    requestHandle_ = {};
    instanceHandle_ = {};
    rasterInstanceCandidatesHandle_ = {};
    gpuSceneInstanceHandle_ = {};
    primitiveHandle_ = {};
    lodLevelHandle_ = {};
    groupHandle_ = {};
    lodTopologyHandle_ = {};
    lodStateHandle_ = {};
    nodeHandle_ = {};
    drawIndirectHandle_ = {};
    traversalHeaderHandle_ = {};
    traversalWorkHandle_ = {};
    clasAddressHandle_ = {};
    clasPageTableHandle_ = {};
    blasHeaderHandle_ = {};
    instanceBlasHandle_ = {};
    rtRepresentationHandle_ = {};
    rtRepresentationGroupHandle_ = {};
    rtRepresentationHeaderHandle_ = {};
    rtRepresentationStateHandle_ = {};
    rtRepresentationCacheHandle_ = {};
    rtRepresentationMetadataHandle_ = {};
    blasBuildInfoHandle_ = {};
    blasClusterReferenceHandle_ = {};
    fallbackBlasAddressHandle_ = {};
    dynamicBlasAddressHandle_ = {};
    tlasInstanceHandle_ = {};
    pageBufferState_ = ResourceState::Undefined;
    activeGroupBufferState_ = ResourceState::Undefined;
    activeHeaderBufferState_ = ResourceState::Undefined;
    pageTableState_ = ResourceState::Undefined;
    requestBufferState_ = ResourceState::Undefined;
    visibleClusterBufferState_ = ResourceState::Undefined;
    drawIndirectBufferState_ = ResourceState::Undefined;
    traversalHeaderBufferState_ = ResourceState::Undefined;
    traversalWorkBufferState_ = ResourceState::Undefined;
    blasHeaderBufferState_ = ResourceState::Undefined;
    instanceBlasBufferState_ = ResourceState::Undefined;
    rtRepresentationBufferState_ = ResourceState::Undefined;
    rtRepresentationGroupBufferState_ = ResourceState::Undefined;
    rtRepresentationHeaderBufferState_ = ResourceState::Undefined;
    rtRepresentationStateBufferState_ = ResourceState::Undefined;
    rtRepresentationCacheBufferState_ = ResourceState::Undefined;
    blasBuildInfoBufferState_ = ResourceState::Undefined;
    blasClusterReferenceBufferState_ = ResourceState::Undefined;
    tlasInstanceBufferState_ = ResourceState::Undefined;
    pageTableInitialized_ = std::make_shared<bool>(false);
    currentFrameOrderedUploadCount_ = 0;
    recentBlasHeader_ = {};
    requestReadbackValid_ = false;
    frameIndex_ = 0;
    maxResidentPages_ = 0;
    maxPageUploadsPerFrame_ = 0;
    maxUploadBytesPerFrame_ = 0;
    maxGpuPageRequests_ = 0;
    screenSpacePagePriority_ = false;
    viewDrivenPageDemand_ = false;
    prefetchPages_ = false;
    predictivePrefetch_ = true;
    lodTransitionTelemetry_ = false;
    prefetchPredictor_.reset();
    prefetchForecast_ = {};
    previousPrefetchTime_ = 0;
    currentFramePrefetch_ = false;
    recentGpuRequestCount_ = 0;
    maxGpuPageUnloadRequests_ = 0;
    maxUpdatePatches_ = 0;
    residentPageCapacity_ = 0;
    currentResidentPageCount_ = 0;
    maxResidentBytes_ = 0;
    lockedFallbackPages_.clear();
    regionForInstance_.clear();
    publishedRegionInstances_.clear();
    regionPageAdmission_.clear();
    wantedRegions_.clear();
    publishedRegions_.clear();
    wantedTerminalPages_.clear();
    pinnedRegionPages_.clear();
    retiringRegionPages_.clear();
    allRegionTerminalPages_.clear();
    regionCount_ = 0;
    maxLockedRegionPages_ = 0;
    regionPublicationRevision_ = 0;
    regionVisibilityDirty_ = false;
    maxActiveGroups_ = 0;
    rasterCandidateCapacity_ = 0;
    maxActiveGroupClusters_ = 0;
    maxPrimitiveGroupCount_ = 0;
    traversalWorkerCount_ = 0;
    traversalWorkCapacity_ = 0;
    blasClusterReferenceCapacity_ = 0;
    blasBuildCapacity_ = 0;
    blasRepresentationsEnabled_ = false;
    diagnosticBlasStorageBytes_ = 0;
    rtRepresentationCount_ = 0;
    rtRepresentationGroupCapacity_ = 0;
    rtRepresentationStateWordCount_ = 0;
    pageTableMutationSerial_ = 1;
    maxBlasClustersPerBuild_ = 0;
    blasPublicationEpoch_ = std::make_shared<uint32_t>(0);
    blasAddressBufferState_ = ResourceState::Undefined;
    blasClusterReferenceAddress_ = 0;
    fallbackBlasPrimitives_.clear();
    currentFrameUploadCount_ = 0;
    previousFrameParams_ = {};
    previousFrameParamsValid_ = false;
}

bool MeshletStreamRuntime::immutableMetadataReady() const
{
    if (!deviceImmutableMetadata_) { return true; }
    const auto& upload = immutableMetadataUpload_;
    if (upload && upload->completed) { return true; }
    const bool completed = upload && upload->submittedBytes == upload->totalBytes && upload->submission &&
        upload->submission->resolved() && !upload->submission->cancelled() &&
        upload->completion.isSubmitted() && upload->completion.isComplete();
    if (completed) { upload->completed = true; }
    return completed;
}

uint64_t MeshletStreamRuntime::immutableMetadataUploadedBytes() const
{
    return immutableMetadataUpload_ ? immutableMetadataUpload_->submittedBytes : 0;
}

Result<> MeshletStreamRuntime::prepareImmutableMetadataRead(CommandBuffer& commandBuffer) const
{
    if (!immutableMetadataReady()) { return makeError(Error::InvalidArgument); }
    if (!immutableMetadataUpload_) { return {}; }
    // Retain and wait the timeline even after the loader's CPU wait/reset: a
    // consumer may use a different queue from the initial upload queue.
    return addCommandDependency(commandBuffer, immutableMetadataUpload_->completion);
}

Result<> MeshletStreamRuntime::uploadImmutableMetadata(CommandBuffer& commandBuffer)
{
    const auto upload = immutableMetadataUpload_;
    auto* frame = metallic::render::RenderFrameContext::from(commandBuffer);
    if (!upload || !upload->staging || !frame || !frame->recording() || !commandBuffer.recording()) {
        return makeError(Error::InvalidArgument);
    }
    // Do not reuse mapped staging while a previous accepted copy still reads it.
    // A cancelled copy never advances the offset, including a cancelled tail
    // whose frame aggregate covers some other accepted commands.
    if (upload->submission && (!upload->submission->resolved() ||
        (!upload->submission->cancelled() && !upload->completion.isComplete()))) {
        return makeError(Error::InvalidArgument);
    }
    const uint64_t offset = upload->submittedBytes;
    if (offset >= upload->totalBytes) { return makeError(Error::InvalidArgument); }
    const uint64_t bytes = std::min(upload->totalBytes - offset, upload->staging->desc().size);
    const uint64_t groupBytes = groupBuffer_->desc().size;
    const uint64_t groupCopyBytes = offset < groupBytes ? std::min(bytes, groupBytes - offset) : 0;
    const uint64_t topologyOffset = offset > groupBytes ? offset - groupBytes : 0;
    const uint64_t topologyCopyBytes = bytes - groupCopyBytes;
    auto* mapped = static_cast<std::byte*>(upload->staging->map());
    if (!mapped) { return makeError(Error::Failure); }
    if (groupCopyBytes) {
        std::memcpy(mapped, upload->groups.data() + offset, static_cast<size_t>(groupCopyBytes));
    }
    if (topologyCopyBytes) {
        std::memcpy(mapped + groupCopyBytes, upload->topology.data() + topologyOffset,
            static_cast<size_t>(topologyCopyBytes));
    }
    upload->staging->flush({0, bytes});
    upload->staging->unmap();

    auto result = commandBuffer.retainResource(upload);
    if (result) { result = commandBuffer.retainResource(upload->staging->retainAllocation()); }
    for (const auto& lease : {groupHandle_, lodTopologyHandle_}) {
        if (result) { result = registry_->retain(commandBuffer, lease); }
    }
    if (!result) { return result; }
    const BufferBarrierDesc stagingReady{
        .buffer = upload->staging.get(),
        .before = {PipelineStageBits::Host, AccessBits::HostWrite},
        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
        .range = {0, bytes},
    };
    result = commandBuffer.synchronize({.buffers = {&stagingReady, 1}});
    if (!result) { return result; }
    const auto copy = [&](Buffer& destination, uint64_t destinationOffset,
                          uint64_t sourceOffset, uint64_t copyBytes) -> Result<> {
        if (copyBytes == 0) { return {}; }
        const BufferBarrierDesc transferReady{
            .buffer = &destination, .before = {},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .range = {destinationOffset, copyBytes},
        };
        auto copied = commandBuffer.synchronize({.buffers = {&transferReady, 1}});
        if (!copied) { return copied; }
        auto source = upload->staging->slice({sourceOffset, copyBytes});
        if (!source) { return std::unexpected(source.error()); }
        auto target = destination.slice({destinationOffset, copyBytes});
        if (!target) { return std::unexpected(target.error()); }
        copied = commandBuffer.copyBuffer(*source, *target);
        if (!copied) { return copied; }
        const BufferBarrierDesc shaderReady{
            .buffer = &destination,
            .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
            .range = {destinationOffset, copyBytes},
        };
        return commandBuffer.synchronize({.buffers = {&shaderReady, 1}});
    };
    result = copy(*groupBuffer_, offset, 0, groupCopyBytes);
    if (result) { result = copy(*lodTopologyBuffer_, topologyOffset, groupCopyBytes, topologyCopyBytes); }
    if (!result) { return result; }
    const auto weak = std::weak_ptr<ImmutableMetadataUpload>(upload);
    auto transaction = std::make_shared<SubmissionTransaction>(
        [weak, bytes, cache = sceneReadinessCache_] {
            if (auto accepted = weak.lock()) {
                accepted->submittedBytes += bytes;
                ++accepted->uploadBatches;
                if (accepted->submittedBytes == accepted->totalBytes) {
                    std::vector<std::byte>().swap(accepted->groups);
                    std::vector<std::byte>().swap(accepted->topology);
                }
            }
            cache->valid = false;
        },
        [cache = sceneReadinessCache_] { cache->valid = false; });
    result = commandBuffer.addSubmissionTransaction(transaction);
    if (!result) { return result; }
    upload->submission = std::move(transaction);
    upload->completion = frame->completion();
    sceneReadinessCache_->valid = false;
    return {};
}

bool MeshletStreamRuntime::ready() const
{
    return asset_.valid() &&
        registry_ != nullptr &&
        updatePass_ != nullptr &&
        updatePass_->ready() &&
        traversalPass_ != nullptr &&
        traversalPass_->ready() &&
        activeBuildPass_ != nullptr &&
        activeBuildPass_->ready() &&
        pageBuffer_ != nullptr &&
        activeGroupBuffer_ != nullptr &&
        activeHeaderBuffer_ != nullptr &&
        pageTableBuffer_ != nullptr &&
        requestBuffer_ != nullptr &&
        requestReadbackBuffer_ != nullptr &&
        requestClearBuffer_ != nullptr &&
        paramsBuffer_ != nullptr &&
        visibleClusterBuffer_ != nullptr &&
        rasterBindingsBuffer_ != nullptr &&
        instanceBuffer_ != nullptr &&
        primitiveBuffer_ != nullptr &&
        lodLevelBuffer_ != nullptr &&
        groupBuffer_ != nullptr &&
        lodTopologyBuffer_ != nullptr &&
        lodStateBuffer_ != nullptr &&
        nodeBuffer_ != nullptr &&
        drawIndirectBuffer_ != nullptr &&
        traversalHeaderBuffer_ != nullptr &&
        traversalWorkBuffer_ != nullptr &&
        (clasPool_ == nullptr || clasPool_->ready()) &&
        (!clusterRtxEnabled_ ||
            (blasInputPass_ != nullptr &&
                blasInputPass_->ready() &&
                tlasInputPass_ != nullptr &&
                tlasInputPass_->ready() &&
                blasHeaderBuffer_ != nullptr &&
                instanceBlasBuffer_ != nullptr &&
                blasBuildInfoBuffer_ != nullptr &&
                blasClusterReferenceBuffer_ != nullptr &&
                blasStorageBuffer_ != nullptr &&
                blasScratchBuffer_ != nullptr &&
                blasAddressBuffer_ != nullptr &&
                blasSizeBuffer_ != nullptr &&
                fallbackBlasStorageBuffer_ != nullptr &&
                (gpuFallbackPass_ != nullptr ||
                    (fallbackBlasScratchBuffer_ != nullptr && fallbackBlasBuildInfoBuffer_ != nullptr &&
                        fallbackBlasDestinationBuffer_ != nullptr)) &&
                fallbackBlasReferenceBuffer_ != nullptr &&
                fallbackBlasAddressBuffer_ != nullptr &&
                tlasInstanceBuffer_ != nullptr &&
                tlasScratchBuffer_ != nullptr &&
                tlas_ != nullptr &&
                tlas_->valid()));
}

StreamSceneReadiness MeshletStreamRuntime::sceneReadiness() const
{
    auto& cache = *sceneReadinessCache_;
    const bool metadataReady = immutableMetadataReady();
    if (!metadataReady) { cache.valid = false; }
    if (cache.valid || cache.rootsInvalidated) {
        auto value = cache.value;
        value.ready = value.ready && metadataReady;
        return value;
    }
    ++cache.scans;
    StreamSceneReadiness result;
    const bool needsClas = clusterRtxEnabled_ && clasPool_;
    result.requiredPages = static_cast<uint32_t>(lockedFallbackPages_.size()) * (needsClas ? 2u : 1u);
    for (uint32_t page : lockedFallbackPages_) {
        result.completedPages += residency_.pageResident(page) ? 1u : 0u;
        if (needsClas) { result.completedPages += clasPool_->pageHasClas(page) ? 1u : 0u; }
    }
    result.ready = ready() && metadataReady && *pageTableInitialized_ && (result.requiredPages != 0 || regionCount_ != 0) &&
        result.completedPages == result.requiredPages &&
        (!clusterRtxEnabled_ || std::all_of(fallbackBlasPrimitives_.begin(), fallbackBlasPrimitives_.end(),
            [](const auto& fallback) { return fallback.submitted(); }));
    cache.value = result;
    cache.valid = true;
    return result;
}

Result<> MeshletStreamRuntime::initializeRegions(const MeshletStreamRuntimeDesc& desc, std::string& log)
{
    if (desc.regions.empty()) {
        if (!desc.initialRegions.empty()) {
            log = "Initial meshlet stream regions require an instance range directory";
            return makeError(Error::InvalidArgument);
        }
        return {};
    }

    regionCount_ = static_cast<uint32_t>(desc.regions.size());
    maxLockedRegionPages_ = desc.maxLockedFallbackPages;
    regionForInstance_.assign(asset_.instanceCount(), UINT32_MAX);
    std::vector<uint32_t> allRegions;
    for (uint32_t region = 0; region < regionCount_; ++region) {
        const auto& range = desc.regions[region];
        if (range.instanceCount == 0 || uint64_t(range.firstInstance) + range.instanceCount > regionForInstance_.size()) {
            log = "Meshlet stream region instance range is empty or out of bounds";
            return makeError(Error::InvalidArgument);
        }
        for (uint32_t index = range.firstInstance; index < range.firstInstance + range.instanceCount; ++index) {
            if (regionForInstance_[index] != UINT32_MAX) {
                log = "Meshlet stream region instance ranges overlap";
                return makeError(Error::InvalidArgument);
            }
            regionForInstance_[index] = region;
        }
        allRegions.push_back(region);
    }
    publishedRegions_ = desc.initialRegions;
    std::ranges::sort(publishedRegions_);
    publishedRegions_.erase(std::unique(publishedRegions_.begin(), publishedRegions_.end()), publishedRegions_.end());
    if (!publishedRegions_.empty() && publishedRegions_.back() >= regionCount_) {
        log = "Initial meshlet stream region index is out of bounds";
        return makeError(Error::InvalidArgument);
    }
    wantedRegions_ = publishedRegions_;
    publishedRegionInstances_.resize(regionForInstance_.size());
    regionPageAdmission_.resize(asset_.pageCount());
    collectRegionTerminalPages(allRegions, allRegionTerminalPages_);
    updatePublishedRegionInstances();
    updateRegionPageAdmission();
    return {};
}

uint64_t MeshletStreamRuntime::collectRegionTerminalPages(
    std::span<const uint32_t> regions, std::vector<uint32_t>& pages) const
{
    uint64_t terminalInstanceGroups = 0;
    pages.clear();
    for (size_t index = 0; index < regionForInstance_.size(); ++index) {
        const uint32_t region = regionForInstance_[index];
        if (region != UINT32_MAX && !std::ranges::binary_search(regions, region)) { continue; }
        const auto groups = asset_.primitiveTerminalGroups(asset_.instances()[index].primitiveIndex);
        terminalInstanceGroups += groups.size();
        for (const auto group : groups) { pages.push_back(asset_.groups()[group].pageIndex); }
    }
    std::ranges::sort(pages);
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    return terminalInstanceGroups;
}

void MeshletStreamRuntime::updatePublishedRegionInstances()
{
    std::ranges::transform(regionForInstance_, publishedRegionInstances_.begin(), [&](uint32_t region) -> uint8_t {
        return region == UINT32_MAX || std::ranges::binary_search(publishedRegions_, region);
    });
    regionVisibilityDirty_ = true;
}

void MeshletStreamRuntime::updateRegionPageAdmission()
{
    std::vector<uint8_t> enabledPrimitives(asset_.primitiveCount(), 0);
    for (size_t index = 0; index < publishedRegionInstances_.size(); ++index) {
        if (publishedRegionInstances_[index] != 0) { enabledPrimitives[asset_.instances()[index].primitiveIndex] = 1; }
    }
    std::ranges::transform(asset_.pages(), regionPageAdmission_.begin(), [&](const auto& page) {
        return enabledPrimitives[page.primitiveIndex];
    });
    residency_.setPageAdmissionMask(regionPageAdmission_);
}

void MeshletStreamRuntime::retireExcludedRegionPages()
{
    std::erase_if(retiringRegionPages_, [&](uint32_t page) {
        if (regionPageAdmission_[page] != 0 || std::ranges::binary_search(wantedTerminalPages_, page) ||
            !residency_.pageAllocated(page)) { return true; }
        // Queued I/O and already recorded uploads retain their allocation
        // until completion. This also keeps a discarded decode out of the
        // actual I/O failure counts.
        if (residency_.pageResident(page)) { residency_.unloadPage(page); }
        return false;
    });
}

Result<> MeshletStreamRuntime::updateRegionSelection(std::span<const uint32_t> wantedRegions, std::string& log)
{
    log.clear();
    if (!ready() || regionCount_ == 0) {
        log = "Meshlet stream regions are not initialized";
        return makeError(Error::InvalidArgument);
    }
    if (!std::ranges::equal(wantedRegions, wantedRegions_)) {
        std::vector<uint32_t> target(wantedRegions.begin(), wantedRegions.end());
        std::ranges::sort(target);
        target.erase(std::unique(target.begin(), target.end()), target.end());
        if (!target.empty() && target.back() >= regionCount_) {
            log = "Wanted meshlet stream region index is out of bounds";
            return makeError(Error::InvalidArgument);
        }
        std::vector<uint32_t> targetRoots;
        const uint64_t targetGroups = collectRegionTerminalPages(target, targetRoots);
        std::vector<uint32_t> overlap;
        std::ranges::set_union(lockedFallbackPages_, targetRoots, std::back_inserter(overlap));
        uint64_t overlapBytes = 0;
        for (const uint32_t page : overlap) {
            overlapBytes += residency_.storage().allocationSize(scene::meshletStreamDevicePayloadSize(asset_.pages()[page]));
        }
        if (overlap.size() > maxLockedRegionPages_ ||
            (maxResidentPages_ != 0 && overlap.size() > maxResidentPages_) ||
            overlapBytes > residency_.maxResidentBytes() || targetGroups > maxActiveGroups_) {
            log = "Meshlet stream region handoff cannot fit the published and incoming terminal cuts";
            return makeError(Error::InvalidArgument);
        }
        wantedRegions_ = std::move(target);
        wantedTerminalPages_ = std::move(targetRoots);
        std::erase_if(pinnedRegionPages_, [&](uint32_t page) {
            if (std::ranges::binary_search(overlap, page)) { return false; }
            residency_.unpinFallbackPage(page);
            retiringRegionPages_.push_back(page);
            return true;
        });
        residency_.prioritizeFallbackPins(wantedRegions_ != publishedRegions_);
    }

    prepareMaintenance(nullptr, true);
    retireExcludedRegionPages();
    if (wantedRegions_ == publishedRegions_) { return {}; }

    const auto pin = [&](uint32_t page) {
        const auto position = std::ranges::lower_bound(pinnedRegionPages_, page);
        if (position != pinnedRegionPages_.end() && *position == page) { return; }
        if (residency_.tryPinFallbackPage(page)) { pinnedRegionPages_.insert(position, page); }
    };
    // Protect already allocated incoming roots before considering detail victims.
    for (const uint32_t page : wantedTerminalPages_) {
        if (residency_.pageAllocated(page)) { pin(page); }
    }
    for (const uint32_t page : wantedTerminalPages_) {
        if (!residency_.pageAllocated(page)) { pin(page); }
    }
    for (const uint32_t page : pinnedRegionPages_) {
        if (!residency_.pageAllocated(page)) {
            log = "A pinned meshlet stream region terminal page failed to load: " + std::to_string(page);
            return makeError(Error::Failure);
        }
    }
    if (!std::ranges::all_of(wantedTerminalPages_, [&](uint32_t page) {
            return residency_.pageState(page) == MeshletStreamPageResidencyState::LockedFallback;
        })) { return {}; }

    // syncRuntimeScene writes a shared host-upload instance buffer. Older
    // raster, deferred and VSM readers must finish before changing its flags.
    const auto quiesced = residency_.quiesceGeometryUses();
    if (!quiesced) {
        log = "Meshlet stream region handoff could not drain previous geometry readers";
        return std::unexpected(quiesced.error());
    }
    if (!*quiesced) { return {}; }

    publishedRegions_ = wantedRegions_;
    lockedFallbackPages_ = wantedTerminalPages_;
    updatePublishedRegionInstances();
    updateRegionPageAdmission();
    sceneReadinessCache_->valid = false;
    shadowGeometryRevision_ = nextShadowGeometryRevision.fetch_add(1, std::memory_order_relaxed);
    ++regionPublicationRevision_;
    std::erase_if(pinnedRegionPages_, [&](uint32_t page) {
        if (std::ranges::binary_search(lockedFallbackPages_, page)) { return false; }
        residency_.unpinFallbackPage(page);
        return true;
    });
    for (uint32_t page = 0; page < asset_.pageCount(); ++page) {
        if (regionPageAdmission_[page] == 0 && residency_.pageAllocated(page)) { retiringRegionPages_.push_back(page); }
    }
    std::ranges::sort(retiringRegionPages_);
    retiringRegionPages_.erase(std::unique(retiringRegionPages_.begin(), retiringRegionPages_.end()), retiringRegionPages_.end());
    retireExcludedRegionPages();
    residency_.prioritizeFallbackPins(false);
    return {};
}

RayTracingAccelerationStructure* MeshletStreamRuntime::accelerationStructure() const
{
    return tlasBuilt_ ? tlas_.get() : nullptr;
}

void MeshletStreamRuntime::prepareMaintenance(CPUProfileRecorder* profiler, bool allowLegacyReadback)
{
    if (immutableMetadataReady() && immutableMetadataUpload_) { immutableMetadataUpload_->staging.reset(); }
    if (maintenancePrepared_ || rasterSnapshotFrozen_ || sourceResidencyFrozen_ || !ready()) { return; }
    maintenancePrepared_ = true;
    if (!sceneReadinessCache_->value.ready) { sceneReadinessCache_->valid = false; }
    CPUProfileScope profile(profiler, "Residency completion");
    residency_.beginFrame(profiler);
    profile.next("GPU request feedback");
    consumeGpuRequestReadback(profiler, allowLegacyReadback);
    consumeShadowPageRequests(profiler);
    profile.next("Joint cold page reclaim");
    if (coldPageRetentionFrames_ != 0) {
        const auto clas = clasPool_ ? clasPool_->stats() : MeshletStreamCLASPoolStats{};
        residency_.reclaimColdPages({.clasUsedBytes = clas.usedStorageBytes, .clasCapacityBytes = clas.storageBudgetBytes,
            .clasRetiringBytes = clas.retiringStorageBytes, .retentionFrames = coldPageRetentionFrames_,
            .maxPages = adaptivePageRetention_ ? 1024u : 256u,
            .geometryReserveBytes = geometryReclaimReserveBytes_,
            .geometryPressureReserveBytes = geometryDemandReserveBytes_,
            .retainDemandCache = adaptivePageRetention_,
            .clasPageBytes = [this](uint32_t page) { return clasPool_ ? clasPool_->pageStorageBytes(page) : 0; }}, profiler);
    }
    profile.next("Discard obsolete CLAS plans");
    if (clasPool_) {
        std::erase_if(pendingClasPlans_, [this](const auto& entry) { return !residency_.pageAllocated(entry.first); });
    }
}

Result<> MeshletStreamRuntime::cmdBeginFrame(
    CommandBuffer& commandBuffer,
    Streamer& streamer,
    const MeshletStreamFrameDesc& frame,
    const std::function<Result<>()>& flushUploads)
{
    return beginUploadBatch(commandBuffer, streamer, frame, flushUploads, false);
}

Result<> MeshletStreamRuntime::resetDiagnosticBLAS(uint32_t storageBytes)
{
    if (!gpuBlasAllocator_ || !blasRepresentationsEnabled_ || storageBytes == 0u ||
        storageBytes > blasStorageBuffer_->desc().size || storageBytes % gpuBlasAllocator_->parameterValues.alignment != 0u) {
        return makeError(Error::InvalidArgument);
    }
    const uint64_t importanceOffset = (uint64_t(asset_.groupCount()) * 3u + uint64_t(asset_.lodLevelCount()) * 4u +
        uint64_t(asset_.primitiveCount()) * 12u + uint64_t(asset_.instanceCount()) * 4u) * sizeof(uint32_t);
    const uint64_t orderAddress = rtRepresentationStateBuffer_->deviceAddress() + importanceOffset +
        uint64_t(rtRepresentationCount_) * sizeof(MeshletStreamGPURTRepresentationImportance);
    const uint64_t controlAddress = orderAddress + uint64_t(rtRepresentationCount_) * 6u * sizeof(uint32_t);
    if (auto result = gpuBlasAllocator_->resetDiagnostic(storageBytes, orderAddress, controlAddress); !result) { return result; }
    diagnosticBlasStorageBytes_ = storageBytes;
    *blasCacheInitialized_ = false;
    recentBlasHeader_ = {};
    recentBlasAllocatorState_ = {};
    requestReadbackValid_ = false;
    for (const auto& request : requestReadbacks_) { consumedRequestFrame_ = std::max(consumedRequestFrame_, request.frame); }
    debugRequestSourceKnown_ = false;
    return {};
}

Result<> MeshletStreamRuntime::cmdLoadInitialResources(
    CommandBuffer& commandBuffer, Streamer& streamer, const std::function<Result<>()>& flushUploads)
{
    if (!ready() || !metallic::render::RenderFrameContext::from(commandBuffer) || !metallic::render::RenderFrameContext::from(commandBuffer)->recording()) {
        return makeError(Error::InvalidArgument);
    }
    if (!immutableMetadataReady()) { return uploadImmutableMetadata(commandBuffer); }
    if (immutableMetadataUpload_) { immutableMetadataUpload_->staging.reset(); }
    auto result = beginUploadBatch(commandBuffer, streamer, {}, flushUploads, true);
    if (!result) { return result; }
    if (residency_.stats().framePageLoadFailureCount != 0) { return makeError(Error::Failure); }
    if (!(result = initializePageTableIfNeeded(commandBuffer))) { return result; }
    if (!(result = applyPageTablePatches(commandBuffer))) { return result; }
    if (!(result = transitionPageBufferForTraversal(commandBuffer))) { return result; }
    return cmdBuildPendingClas(commandBuffer);
}

Result<> MeshletStreamRuntime::beginUploadBatch(
    CommandBuffer& commandBuffer,
    Streamer& streamer,
    const MeshletStreamFrameDesc& frame,
    const std::function<Result<>()>& flushUploads,
    bool initialLoad)
{
    if (!registry_) { return makeError(Error::InvalidArgument); }
    if (requestCopyCompletion_.isSubmitted()) {
        // The persistent GPU feedback buffers can be written again this frame.
        // Only their next producer has to wait for the detached readback.
        if (auto result = addCommandDependency(commandBuffer, requestCopyCompletion_); !result) { return result; }
    }
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    for (const auto& lease : {
        pageHandle_, activeGroupHandle_, activeHeaderHandle_, pageTableHandle_,
        paramsHandle_, visibleClusterHandle_, rasterBindingsHandle_, requestHandle_,
        instanceHandle_, rasterInstanceCandidatesHandle_, gpuSceneInstanceHandle_, primitiveHandle_, lodLevelHandle_, groupHandle_,
        lodTopologyHandle_, lodStateHandle_, demandHandle_, nodeHandle_,
        drawIndirectHandle_, traversalHeaderHandle_, traversalWorkHandle_, clasAddressHandle_,
        clasPageTableHandle_, blasHeaderHandle_, instanceBlasHandle_, blasBuildInfoHandle_,
        rtRepresentationHandle_, rtRepresentationGroupHandle_, rtRepresentationHeaderHandle_,
        rtRepresentationStateHandle_, rtRepresentationMetadataHandle_, rtRepresentationCacheHandle_,
        blasClusterReferenceHandle_, fallbackBlasAddressHandle_, dynamicBlasAddressHandle_, tlasInstanceHandle_}) {
        if (lease.valid()) {
            auto retained = registry_->retain(commandBuffer, lease);
            if (!retained) { return retained; }
        }
    }
    for (const auto& slot : frameUploads_) {
        for (const auto& lease : {slot.paramsHandle, slot.rasterHandle, slot.instanceCandidatesHandle}) {
            if (!lease.valid()) { continue; }
            auto retained = registry_->retain(commandBuffer, lease);
            if (!retained) { return retained; }
        }
    }
    for (const auto& slot : residentPageFrames_) {
        if (!slot.handle.valid()) { continue; }
        auto retained = registry_->retain(commandBuffer, slot.handle);
        if (!retained) { return retained; }
    }

    // Geometry roots are locked; completed root CLAS / accepted fallback BLAS
    // remain valid until reset or an explicit root invalidation. While loading,
    // completion polling below can advance progress, so refresh once per frame.
    if (!sceneReadinessCache_->value.ready) { sceneReadinessCache_->valid = false; }
    rasterSnapshotFrozen_ = frame.freezeRasterSnapshot;
    sourceResidencyFrozen_ = frame.freezeSourceResidency;
    if (frame.diagnosticBlasResetEpoch != 0u && frame.diagnosticBlasResetEpoch != diagnosticBlasResetEpoch_) {
        // The diagnostic harness drains every prior submission before changing epoch.
        if (!sourceResidencyFrozen_) { return makeError(Error::InvalidArgument); }
        if (auto result = resetDiagnosticBLAS(frame.diagnosticBlasStorageBytes); !result) { return result; }
        // Reconstruct live demand and owners from a canonical cold history.
        // The older diagnostic keeps its retained raster cut and history.
        if (frame.benchmarkDemandTraversal) { lodHistoryState_->invalidate(); }
        diagnosticBlasResetEpoch_ = frame.diagnosticBlasResetEpoch;
    }
    if (frame.diagnosticBlasResetEpoch == 0u) { diagnosticBlasResetEpoch_ = 0u; }
    if (!ready()) {
        return makeError(Error::InvalidArgument);
    }

    beginFrameCpuProfile_.reset();
    auto* profiler = &beginFrameCpuProfile_;
    CPUProfileScope profile(profiler, "Residency completion");
    ++frameIndex_;
    if (clusterRtxEnabled_) { lodHistoryState_->advanceFrameToken(); }
    const uint32_t uploadSlot = frameIndex_ % uint32_t(frameUploads_.size());
    auto& nextUpload = frameUploads_[uploadSlot];
    if (nextUpload.completion.isSubmitted() && !nextUpload.completion.isComplete()) {
        const auto result = nextUpload.completion.wait(UINT64_MAX);
        if (!result) { return result; }
    }
    const auto swapUpload = [&](FrameUploads& slot) {
        slot.params.swap(paramsBuffer_);
        slot.raster.swap(rasterBindingsBuffer_);
        slot.clear.swap(requestClearBuffer_);
        slot.instanceCandidates.swap(rasterInstanceCandidatesBuffer_);
        slot.fallbackView.swap(fallbackViewConstantsBuffer_);
        std::swap(slot.paramsHandle, paramsHandle_);
        std::swap(slot.rasterHandle, rasterBindingsHandle_);
        std::swap(slot.instanceCandidatesHandle, rasterInstanceCandidatesHandle_);
        std::swap(slot.fallbackViewHandle, fallbackViewConstantsHandle_);
    };
    if (uploadSlot != currentUploadSlot_) {
        swapUpload(frameUploads_[currentUploadSlot_]);
        swapUpload(nextUpload);
        currentUploadSlot_ = uploadSlot;
    }
    nextUpload.completion = metallic::render::RenderFrameContext::from(commandBuffer) ? metallic::render::RenderFrameContext::from(commandBuffer)->completion() : GPUCompletionPoint{};
    residency_.trackGeometryUse(nextUpload.completion);
    if (rasterSnapshotFrozen_ || sourceResidencyFrozen_) {
        // Rotate host-write frame slots, but do not publish completions, consume
        // requests, reclaim pages or enqueue new geometry/CLAS work.
        currentFrameUploadCount_ = 0;
        if (sourceResidencyFrozen_) { consumeGpuRequestReadback(profiler, false, false); }
        return {};
    }
    prepareMaintenance(profiler, true);
    maintenancePrepared_ = false;
    // CLAS publication writes GPU-visible metadata and stays after graph dependencies.
    if (clasPool_ != nullptr) {
        profile.next("CLAS completion / expiry");
        clasPool_->beginFrame(profiler);
        profile.next("Retire unloaded CLAS");
        clasPool_->retirePages(residency_.newlyUnloadedPages());
    }
    MeshletStreamResidencyManager::UploadObserver prepareClas;
    MeshletStreamResidencyManager::GPUUploadObserver prepareGpuClas;
    std::string planError;
    if (clasPool_) {
        prepareClas = [&](uint32_t page, std::span<const uint8_t> payload) {
            MeshletStreamCLASPagePlan plan;
            std::string reason;
            if (!buildMeshletStreamClasPagePlan(asset_.pages()[page], payload, page,
                    page * asset_.maxPageClusters(), plan, reason)) {
                planError = std::move(reason);
                return;
            }
            pendingClasPlans_.insert_or_assign(page, std::move(plan));
        };
    }
    if (clasPool_) {
        prepareGpuClas = [&](uint32_t page, const scene::MeshletStreamGPUPage& payload) {
            MeshletStreamCLASPagePlan plan;
            std::string reason;
            if (!buildMeshletStreamClasGpuPagePlan(payload, page,
                    page * asset_.maxPageClusters(), plan, reason)) {
                planError = std::move(reason);
                return;
            }
            pendingClasPlans_.insert_or_assign(page, std::move(plan));
        };
    }
    profile.next("Prepare page uploads");
    // Initialization advances by submission completion rather than Present. Keep
    // staging bounded independently of the steady-state per-frame controls.
    const uint32_t uploadPages = initialLoad ? std::min(1024u, maxUpdatePatches_) : maxPageUploadsPerFrame_;
    const uint64_t uploadBytes = initialLoad ? 64ull * 1024ull * 1024ull : maxUploadBytesPerFrame_;
    currentFrameUploadCount_ = residency_.processUploads(streamer, *pageBuffer_, uploadPages,
        prepareClas, profiler, uploadBytes, prepareGpuClas);
    if (!planError.empty()) {
        spdlog::error("[MeshletStreamRuntime] CLAS upload plan failed: {}", planError);
        return makeError(Error::Failure);
    }
    if (currentFrameUploadCount_ != 0) {
        profile.next("Record page copies");
        if (auto commandResult = transitionBuffer(commandBuffer, *pageBuffer_, pageBufferState_, ResourceState::TransferDestination); !commandResult) { return commandResult; }
        if (flushUploads) { if (auto commandResult = flushUploads(); !commandResult) { return commandResult; } }
        else { if (auto commandResult = streamer.copyStreamedData(commandBuffer); !commandResult) { return commandResult; } }
        if (auto commandResult = transitionBuffer(commandBuffer, *pageBuffer_, pageBufferState_, ResourceState::ShaderRead); !commandResult) { return commandResult; }
    }
    profile.next("Queue resident CLAS");
    if (clasPool_) {
        for (uint32_t page : residency_.newlyResidentPages()) {
            if (queuedClasPages_.insert(page).second) { pendingClasPages_.push_back(page); }
        }
    }
    profile.next("Publish resident pages");
    const std::span<const uint32_t> residentPages = residency_.residentPages();
    if (residentPages.size() > residentPageCapacity_ || residentPageFrames_.empty()) {
        return makeError(Error::Failure);
    }
    currentResidentPageCount_ = static_cast<uint32_t>(residentPages.size());
    if (!residentPages.empty()) {
        ResidentPageFrame& residentFrame = residentPageFrames_[frameIndex_ % residentPageFrames_.size()];
        const Result<> residentUpdate = updateHostBuffer(
            *residentFrame.buffer,
            residentPages.data(),
            static_cast<uint64_t>(residentPages.size()) * sizeof(uint32_t));
        if (!residentUpdate) {
            return residentUpdate;
        }
    }
    return {};
}

Result<> MeshletStreamRuntime::cmdPreTraversal(CommandBuffer& commandBuffer, const MeshletStreamFrameDesc& frame,
    const TraversalCheckpoint& checkpoint, bool deferTopLevelBuild)
{
    topLevelBuildPending_ = false;
    if (!ready()) {
        return makeError(Error::InvalidArgument);
    }
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }

    if (rasterSnapshotFrozen_ || sourceResidencyFrozen_) {
        currentFrameQuiescentCutReused_ = false;
        Result<> result = clearRequestBuffer(commandBuffer);
        if (result) { result = updateParamsBuffer(frame); }
        if (result) { result = transitionPageBufferForTraversal(commandBuffer); }
        if (result && sourceResidencyFrozen_) {
            if (frame.benchmarkDemandTraversal) {
                if (checkpoint) { checkpoint("AfterStreamUpdates"); }
                if (result) { result = buildActiveTable(commandBuffer, checkpoint); }
                if (result) { result = transitionPageBufferForTraversal(commandBuffer); }
            }
            if (result) { result = buildBlasInputs(commandBuffer, checkpoint); }
            if (result && checkpoint) { checkpoint("BeforeBlasBuild"); }
            if (result) { result = cmdBuildBlas(commandBuffer, checkpoint); }
            if (result) { result = cmdBuildTessellation(commandBuffer, frame, checkpoint); }
            if (result) {
                topLevelBuildPending_ = true;
                return deferTopLevelBuild ? Result<>{} : cmdBuildTopLevelAccelerationStructure(commandBuffer, checkpoint);
            }
        }
        return result;
    }
    if (checkpoint) { checkpoint("BeforeStreamUpdates"); }
    currentFrameQuiescentCutReused_ = false;
    Result<> result = initializePageTableIfNeeded(commandBuffer);
    if (!result) {
        return result;
    }
    const uint64_t mutationBeforePatches = pageTableMutationSerial_;
    result = applyPageTablePatches(commandBuffer);
    if (!result) {
        return result;
    }
    const bool pageTablePatched = pageTableMutationSerial_ != mutationBeforePatches;
    if (pageTablePatched && quiescentCutState_) {
        quiescentCutState_->valid = false;
    }

    result = updateParamsBuffer(frame);
    if (!result) {
        return result;
    }
    QuiescentCutState::Signature currentSignature{};
    std::copy_n(previousFrameParams_.culling.eye, 4u, currentSignature.eye.data());
    std::copy_n(previousFrameParams_.culling.center, 4u, currentSignature.center.data());
    std::copy_n(previousFrameParams_.culling.upProjection, 4u, currentSignature.upProjection.data());
    std::copy_n(previousFrameParams_.culling.viewport, 4u, currentSignature.viewport.data());
    std::copy_n(previousFrameParams_.culling.clipOrtho, 4u, currentSignature.clipOrtho.data());
    currentSignature.lodPixelError = previousFrameParams_.lodPixelError;
    currentSignature.displacementBound = lastRasterDisplacementBound_;
    currentSignature.enableGpuLodSelection =
        (previousFrameParams_.flags & kMeshletStreamParamEnableGpuLodSelection) != 0u ? 1u : 0u;
    currentSignature.selectedLodLevel = previousFrameParams_.selectedLodLevel;
    currentSignature.cullingFlags = lastRasterCullingFlags_;
    currentSignature.sceneTransformRevision = sceneTransformRevision_;
    currentSignature.sceneVisibilityRevision = sceneVisibilityRevision_;
    currentSignature.pageTableMutationSerial = pageTableMutationSerial_;

    const auto residencySnapshot = residency_.stats(false);
    const bool residencyQuiescent =
        residencySnapshot.pendingPageCount == 0 &&
        residencySnapshot.queuedUploadCount == 0 &&
        residencySnapshot.pendingPageLoadCount == 0 &&
        residencySnapshot.activePageLoadCount == 0 &&
        residencySnapshot.preparedPageLoadCount == 0 &&
        residencySnapshot.queuedUnloadTaskCount == 0 &&
        residencySnapshot.pendingPatchCount == 0 &&
        residencySnapshot.frameScheduledUnloadCount == 0 &&
        residencySnapshot.frameCompletedUnloadCount == 0;
    const bool canReuseQuiescentCut =
        !clusterRtxEnabled_ &&
        !lodTransitionTelemetry_ &&
        !frame.benchmarkDemandTraversal &&
        !currentFramePrefetch_ &&
        !pageTablePatched &&
        *pageTableInitialized_ &&
        lodHistoryState_->initialized &&
        currentFrameUploadCount_ == 0 &&
        currentFrameOrderedUploadCount_ == 0 &&
        pendingClasPages_.empty() &&
        residencyQuiescent &&
        quiescentCutState_ &&
        quiescentCutState_->valid &&
        quiescentCutState_->signature == currentSignature &&
        lastConsumedFeedbackFrame_ >= quiescentCutState_->builtFrame &&
        lastConsumedLoadCounter_ == 0 &&
        lastConsumedLoadOverflowCounter_ == 0 &&
        lastConsumedUnloadComplete_;

    if (canReuseQuiescentCut) {
        currentFrameQuiescentCutReused_ = true;
        residency_.refreshQuiescentDemand(frameIndex_);
        return transitionPageBufferForTraversal(commandBuffer);
    }

    result = clearRequestBuffer(commandBuffer);
    if (!result) {
        return result;
    }
    // Publish completed CLAS work before selecting the ray-tracing cut. Both
    // activation and parent replacement use this same published page table.
    // Pending pages remain demanded, with their usable ancestors kept hot and
    // charged to the existing geometry/CLAS budgets until refinement is ready.
    result = transitionPageBufferForTraversal(commandBuffer);
    if (result) { result = cmdBuildPendingClas(commandBuffer, checkpoint); }
    if (!result) { return result; }
    if (checkpoint) { checkpoint("AfterStreamUpdates"); }
    result = buildActiveTable(commandBuffer, checkpoint);
    if (!result) {
        return result;
    }
    if (quiescentCutState_) {
        const bool signatureChanged = !quiescentCutState_->valid || quiescentCutState_->signature != currentSignature;
        if (signatureChanged) {
            const uint64_t builtFrame = frameIndex_;
            auto state = quiescentCutState_;
            auto commit = std::make_shared<SubmissionTransaction>(
                [state, currentSignature, builtFrame]() {
                    state->signature = currentSignature;
                    state->builtFrame = builtFrame;
                    state->valid = true;
                },
                [state]() { state->valid = false; });
            if (auto added = commandBuffer.addSubmissionTransaction(std::move(commit)); !added) { return added; }
        }
    }
    result = dispatchTraversal(
        commandBuffer,
        currentResidentPageCount_,
        kMeshletStreamTraversalUnloadPhase,
        {streamShaderStages(), AccessBits::ShaderRead | AccessBits::ShaderWrite});
    if (!result) {
        return result;
    }
    result = transitionPageBufferForTraversal(commandBuffer);
    if (!result || clasPool_ == nullptr) {
        return result;
    }

    if (!clusterRtxEnabled_) { return result; }
    result = buildBlasInputs(commandBuffer, checkpoint);
    if (!result) {
        return result;
    }
    if (checkpoint) { checkpoint("BeforeBlasBuild"); }
    result = cmdBuildBlas(commandBuffer, checkpoint);
    if (!result) {
        return result;
    }
    result = cmdBuildTessellation(commandBuffer, frame, checkpoint);
    if (!result) { return result; }
    topLevelBuildPending_ = true;
    return deferTopLevelBuild ? Result<>{} : cmdBuildTopLevelAccelerationStructure(commandBuffer, checkpoint);
}

Result<> MeshletStreamRuntime::configureTessellation(Device& device, const scene::Scene& scene,
    const ScenePathTraceResources& resources, const StreamCLASTessellationSettings& settings, std::string& log)
{
    if (!settings.enabled) { return {}; }
    if (settings.buildMode == StreamCLASTessellationBuildMode::Invalid ||
        settings.templateShape == StreamCLASTessellationTemplateShape::Invalid ||
        settings.instantiationFlags == StreamCLASTessellationInstantiationFlags::Invalid ||
        settings.templateBoundsMode == StreamCLASTessellationTemplateBoundsMode::Invalid) {
        log = "Invalid CLAS tessellation build mode, template shape, instantiation flags, or bounds policy.";
        return makeError(Error::InvalidArgument);
    }
    if (!clusterRtxEnabled_) {
        log = "CLAS tessellation requires the streamed ray-tracing runtime.";
        return makeError(Error::Unsupported);
    }
    const auto templateShape = settings.buildMode == StreamCLASTessellationBuildMode::Templates
        ? settings.templateShape : StreamCLASTessellationTemplateShape::Right;
    const auto instantiationFlags = settings.buildMode == StreamCLASTessellationBuildMode::Templates
        ? settings.instantiationFlags : StreamCLASTessellationInstantiationFlags::FastTrace;
    const auto boundsMode = settings.buildMode == StreamCLASTessellationBuildMode::Templates
        ? settings.templateBoundsMode : StreamCLASTessellationTemplateBoundsMode::None;
    if (!tessellation_ || tessellation_->patchCapacity() != settings.maxPatches ||
        tessellation_->buildMode() != settings.buildMode || tessellation_->templateShape() != templateShape ||
        tessellation_->instantiationFlags() != instantiationFlags || tessellation_->templateBoundsMode() != boundsMode) {
        auto replacement = std::make_shared<StreamCLASTessellation>();
        auto result = replacement->initialize(device, registry_, asset_, settings, log);
        if (!result) { return result; }
        if (tessellation_) { replacement->reusePersistentState(*tessellation_); }
        result = replacement->updateMaterials(scene, resources, log);
        if (!result) { return result; }
        tessellation_ = std::move(replacement);
    } else {
        auto result = tessellation_->updateMaterials(scene, resources, log);
        if (!result) { return result; }
    }
    // syncRuntimeScene has validated and published this exact node mapping and
    // current transforms before scene-begin configures tessellation.
    tessellation_->updateTemplateBounds(asset_, scene, runtimeRenderNodeIndices_);
    return {};
}

Result<> MeshletStreamRuntime::cmdBuildTessellation(CommandBuffer& commands, const MeshletStreamFrameDesc& frame,
    const TraversalCheckpoint& checkpoint)
{
    if (!tessellation_) {
        return frame.rtTessellation.enabled ? makeError(Error::InvalidArgument) : Result<>{};
    }
    // The ray consumers can execute after the producer command buffer retires.
    // Keep this allocation generation alive through the entire joined frame,
    // including when a subsequent graph changes the tessellation capacity.
    if (auto* recording = RenderFrameContext::from(commands)) { recording->retain(tessellation_); }
    std::string log;
    if (checkpoint) { checkpoint("BeforeTessellation"); }
    auto result = tessellation_->record(commands, {
        .pages = pageBuffer_.get(), .pageTable = pageTableBuffer_.get(),
        .instances = instanceBuffer_.get(), .primitives = primitiveBuffer_.get(),
        .groups = groupBuffer_.get(), .params = paramsBuffer_.get(),
        .representations = rtRepresentationBuffer_.get(), .representationGroups = rtRepresentationGroupBuffer_.get(),
        .representationState = rtRepresentationStateBuffer_.get(), .blasHeader = blasHeaderBuffer_.get(),
        .tlasInstances = tlasInstanceBuffer_.get(), .pageDescriptor = pageHandle_.shaderIndex(),
        .pageTableDescriptor = pageTableHandle_.shaderIndex()}, frame, log, checkpoint);
    if (checkpoint) { checkpoint("AfterTessellation"); }
    if (!result) { spdlog::error("[MeshletStreamRuntime] CLAS tessellation: {}", log); }
    return result;
}

Result<> MeshletStreamRuntime::cmdBuildTopLevelAccelerationStructure(CommandBuffer& commands,
    const TraversalCheckpoint& checkpoint)
{
    if (!topLevelBuildPending_) { return {}; }
    if (!instanceBlasBuffer_ || !tlasInstanceBuffer_ || !tlasScratchBuffer_ || !tlas_) {
        return makeError(Error::InvalidArgument);
    }
    using namespace detail;
    using Access = RenderGraphResourceAccess;
    constexpr auto compute = RenderGraphPassKind::Compute;
    // Buffer allocations have no layouts. Declaring the producer frontier makes
    // input generation -> AS build and scratch/AS reuse ordinary graph hazards.
    const std::array resources{
        GraphAccessResource{RenderGraphResourceType::Buffer, ResourceState::General,
            resourceSyncScope(instanceBlasBufferState_, PipelineStageBits::AllCommands)},
        GraphAccessResource{RenderGraphResourceType::Buffer, ResourceState::General,
            resourceSyncScope(tlasInstanceBufferState_, PipelineStageBits::AllCommands)},
        GraphAccessResource{RenderGraphResourceType::Buffer, ResourceState::General,
            scopeForGraphAccess(Access::BufferAccelerationStructureScratchReadWrite, compute)},
        GraphAccessResource{RenderGraphResourceType::AccelerationStructure,
            tlasBuilt_ ? ResourceState::ShaderRead : ResourceState::Undefined,
            scopeForGraphAccess(Access::AccelerationStructureShaderRead, RenderGraphPassKind::Unsafe)},
    };
    const std::array passes{
        GraphAccessPass{0, {declaredGraphAccess(0, Access::BufferShaderRead, compute),
            declaredGraphAccess(1, Access::BufferStorageWrite, compute)}},
        GraphAccessPass{0, {declaredGraphAccess(1, Access::BufferAccelerationStructureBuildRead, compute),
            declaredGraphAccess(2, Access::BufferAccelerationStructureScratchReadWrite, compute),
            declaredGraphAccess(3, Access::AccelerationStructureBuildWrite, compute)}},
        GraphAccessPass{0, {declaredGraphAccess(3, Access::AccelerationStructureShaderRead,
            RenderGraphPassKind::Unsafe)}},
    };
    auto plan = buildGraphAccessPlan(resources, passes);
    if (!plan) { return makeError(plan.error()); }
    std::array<RenderGraphResource, 4> allocations;
    allocations[0].type = allocations[1].type = allocations[2].type = RenderGraphResourceType::Buffer;
    allocations[0].buffer = instanceBlasBuffer_.get();
    allocations[1].buffer = tlasInstanceBuffer_.get();
    allocations[2].buffer = tlasScratchBuffer_.get();
    for (size_t i = 0; i < 3; ++i) { allocations[i].bufferDesc = allocations[i].buffer->desc(); }
    allocations[3].type = RenderGraphResourceType::AccelerationStructure;
    allocations[3].accelerationStructure = tlas_.get();
    std::array<GraphAccessBinding, 4> bindings;
    for (size_t i = 0; i < bindings.size(); ++i) {
        auto binding = bindGraphAccessResource(allocations[i]);
        if (!binding) { return makeError(binding.error()); }
        bindings[i] = std::move(*binding);
    }
    if (checkpoint) { checkpoint("BeforeTlasInput"); }
    auto result = recordGraphAccessBarriers(commands, plan->passes[0], bindings);
    if (result) { result = buildTlasInstances(commands); }
    if (result && tessellation_) {
        if (checkpoint) { checkpoint("BeforeTessellationPublish"); }
        result = tessellation_->publish(commands);
        if (checkpoint) { checkpoint("AfterTessellationPublish"); }
    }
    if (!result) { return result; }
    if (checkpoint) { checkpoint("BeforeTlasBuild"); }
    result = recordGraphAccessBarriers(commands, plan->passes[1], bindings);
    if (result) { result = cmdBuildTlas(commands); }
    if (result) { result = recordGraphAccessBarriers(commands, plan->passes[2], bindings); }
    if (!result) { return result; }
    instanceBlasBufferState_ = tlasInstanceBufferState_ = ResourceState::General;
    topLevelBuildPending_ = false;
    if (checkpoint) { checkpoint("AfterTlasBuild"); }
    return {};
}

Result<> MeshletStreamRuntime::cmdBuildPendingClas(CommandBuffer& commandBuffer,
    const TraversalCheckpoint& checkpoint)
{
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    if (!clasPool_) { return {}; }
    Result<> result;
    if (checkpoint) { checkpoint("BeforeStreamClasBuild"); }
    std::vector<MeshletStreamCLASPageBuild> clasBuilds;
    uint32_t clusterCount = 0;
    const size_t pendingCount = pendingClasPages_.size();
    // Visit only queued pages, with a bounded batch. No resident-set scan or I/O.
    for (size_t i = 0; i < pendingCount; ++i) {
        const uint32_t page = pendingClasPages_.front();
        if (residency_.pageResident(page)) {
            const uint32_t count = clasPool_->pageHasClas(page) || clasPool_->pageBuildPending(page)
                ? 0 : asset_.pages()[page].clusterCount;
            if (count > maxClasBuildClusters_ - clusterCount) { break; }
            const auto plan = pendingClasPlans_.find(page);
            // A retired CLAS may have expired between upload admission and completion.
            // Always retain an upload plan until the resident page is built.
            if (count && plan == pendingClasPlans_.end()) {
                spdlog::error("[MeshletStreamRuntime] Missing CLAS upload plan: page={} state={} frame={} pending={} geometryOffset={}",
                    page, static_cast<uint32_t>(residency_.pageState(page)), frameIndex_, pendingClasPages_.size(),
                    residency_.deviceOffsetForPage(page));
                return makeError(Error::Failure);
            }
            clasBuilds.push_back({.pageIndex = page, .deviceOffsetBytes = residency_.deviceOffsetForPage(page),
                .plan = plan != pendingClasPlans_.end() ? &plan->second : nullptr});
            clusterCount += count;
        } else {
            // This queue entry belongs to an old residency. A new upload may
            // already own a plan while waiting for completion. Drop only the
            // queue entry; beginFrame releases plans with their allocations.
            queuedClasPages_.erase(page);
        }
        pendingClasPages_.pop_front();
    }
    { // Pending size/move batches also need progress on frames without new pages.
        std::string clasLog;
        result = clasPool_->cmdBuildPages(commandBuffer, *pageBuffer_, clasBuilds, clasLog, nullptr, checkpoint);
        if (!result) {
            spdlog::error("[MeshletStreamRuntime] CLAS build failed: {}", clasLog);
            return result;
        }
        for (const auto& build : clasBuilds) {
            // Keep the source plan while a direct build is only recorded. A
            // cancelled frame must be able to rebuild rather than reuse an
            // address whose construction never reached the GPU.
            if (clasPool_->pageHasClas(build.pageIndex) && !clasPool_->pageBuildPending(build.pageIndex)) {
                pendingClasPlans_.erase(build.pageIndex);
                queuedClasPages_.erase(build.pageIndex);
            } else {
                pendingClasPages_.push_back(build.pageIndex);
            }
        }
    }
    if (checkpoint) { checkpoint("AfterStreamClasBuild"); }
    if (!clusterRtxEnabled_) { return {}; }
    if (checkpoint) { checkpoint("BeforeFallbackBlas"); }
    result = cmdBuildFallbackBlas(commandBuffer);
    if (!result) {
        return result;
    }
    return result;
}

Result<> MeshletStreamRuntime::cmdPostTraversal(CommandBuffer& commandBuffer)
{
    return ready() ? prepareImmutableMetadataRead(commandBuffer) : makeError(Error::InvalidArgument);
}

Result<> MeshletStreamRuntime::cmdEndFrame(CommandBuffer& commandBuffer, RequestReadbackSubmission* submitReadback)
{
    if (submitReadback) { *submitReadback = {}; }
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    if (rasterSnapshotFrozen_) { return ready() ? Result<>{} : makeError(Error::InvalidArgument); }
    if (sourceResidencyFrozen_) { return copyRequestBufferForReadback(commandBuffer, submitReadback); }
    if (!ready()) {
        return makeError(Error::InvalidArgument);
    }
    if (currentFrameQuiescentCutReused_) {
        return {};
    }

    Result<> result;
    if (screenSpacePagePriority_) {
        // copyRequestBufferForReadback immediately transitions requestBuffer_ from Compute -> Transfer.
        result = dispatchTraversal(commandBuffer, maxGpuPageRequests_, 3u, SyncScope{});
        if (!result) { return result; }
    }
    result = copyRequestBufferForReadback(commandBuffer, submitReadback);
    if (!result) {
        return result;
    }

    if (currentFrameUploadCount_ > 0 && pageBufferState_ != ResourceState::TransferDestination) {
        const PipelineStageBits pageStages = streamShaderStages() |
            (clasPool_ != nullptr ? PipelineStageBits::AccelerationStructureBuild : PipelineStageBits::None);
        const BufferBarrierDesc barrier{
            .buffer = pageBuffer_.get(),
            .before = narrowStateScope(pageBufferState_, pageStages),
            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .range = {.offset = 0, .size = pageBuffer_->desc().size},
        };
        if (auto commandResult = commandBuffer.synchronize({.buffers = {&barrier, 1}}); !commandResult) { return commandResult; }
        pageBufferState_ = ResourceState::TransferDestination;
    }
    return {};
}

MeshletStreamUserPush MeshletStreamRuntime::userPush() const
{
    return MeshletStreamUserPush{
        .pageBuffer = pageHandle_.shaderIndex(),
        .activeGroupBuffer = activeGroupHandle_.shaderIndex(),
        .pageTableBuffer = pageTableHandle_.shaderIndex(),
        .paramsBuffer = paramsHandle_.shaderIndex(),
        .requestBuffer = requestHandle_.shaderIndex(),
        .residentPageBuffer = !residentPageFrames_.empty()
            ? residentPageFrames_[frameIndex_ % residentPageFrames_.size()].handle.shaderIndex()
            : 0u,
        .updateBuffer = updatePass_ != nullptr ? updatePass_->updateHandle().shaderIndex() : 0u,
        .activeHeaderBuffer = activeHeaderHandle_.shaderIndex(),
        .instanceBuffer = instanceHandle_.shaderIndex(),
        .primitiveBuffer = primitiveHandle_.shaderIndex(),
        .lodLevelBuffer = lodLevelHandle_.shaderIndex(),
        .groupBuffer = groupHandle_.shaderIndex(),
        .nodeBuffer = nodeHandle_.shaderIndex(),
        .drawIndirectBuffer = drawIndirectHandle_.shaderIndex(),
        .traversalHeaderBuffer = traversalHeaderHandle_.shaderIndex(),
        .traversalWorkBuffer = traversalWorkHandle_.shaderIndex(),
        .clasAddressBuffer = clasAddressHandle_.valid() ? clasAddressHandle_.shaderIndex() : 0u,
        .clasPageTableBuffer = clasPageTableHandle_.valid() ? clasPageTableHandle_.shaderIndex() : 0u,
        .blasHeaderBuffer = blasHeaderHandle_.valid() ? blasHeaderHandle_.shaderIndex() : 0u,
        .instanceBlasBuffer = instanceBlasHandle_.valid() ? instanceBlasHandle_.shaderIndex() : 0u,
        .blasBuildInfoBuffer = blasBuildInfoHandle_.valid() ? blasBuildInfoHandle_.shaderIndex() : 0u,
        .blasClusterReferenceBuffer = blasClusterReferenceHandle_.valid()
            ? blasClusterReferenceHandle_.shaderIndex()
            : 0u,
        .fallbackBlasAddressBuffer = fallbackBlasAddressHandle_.valid()
            ? fallbackBlasAddressHandle_.shaderIndex()
            : 0u,
        .dynamicBlasAddressBuffer = dynamicBlasAddressHandle_.valid()
            ? dynamicBlasAddressHandle_.shaderIndex()
            : 0u,
        .tlasInstanceBuffer = tlasInstanceHandle_.valid() ? tlasInstanceHandle_.shaderIndex() : 0u,
        .rasterBindingsBuffer = rasterBindingsHandle_.shaderIndex(),
        .clasPublicationRevision = clasPool_ ? uint32_t(clasPool_->publicationRevision()) : 0u,
        .pageTableMutationSerial = pageTableMutationSerial_,
    };
}

Result<> MeshletStreamRuntime::updateRasterBindings(
    const MeshletStreamGPURasterBindings& bindings)
{
    if (rasterBindingsBuffer_ == nullptr || !visibleClusterHandle_.valid()) {
        return makeError(Error::InvalidArgument);
    }
    MeshletStreamGPURasterBindings resolved = bindings;
    lastRasterCullingFlags_ = resolved.cullingFlags;
    lastRasterDisplacementBound_ = resolved.displacementBound;
    resolved.visibleClusterBuffer = visibleClusterHandle_.shaderIndex();
    // Candidate IDs share the completion-tracked upload slot with these bindings.
    // Global and Stream instance indices stay stable when scene visibility changes.
    resolved.candidateInstanceIdsBuffer = rasterInstanceCandidatesHandle_.shaderIndex();
    resolved.candidateInstanceCount = rasterInstanceCandidateCount();
    if (resolved.viewConstantsBuffer == UINT32_MAX && fallbackViewConstantsHandle_.valid()) {
        resolved.viewConstantsBuffer = fallbackViewConstantsHandle_.shaderIndex();
    }
    if (!rasterInstanceCandidates_.empty()) {
        auto result = updateHostBuffer(*rasterInstanceCandidatesBuffer_,
            rasterInstanceCandidates_.data(), rasterInstanceCandidates_.size() * sizeof(uint32_t));
        if (!result) { return result; }
    }
    return updateHostBuffer(*rasterBindingsBuffer_, &resolved, sizeof(resolved));
}

Result<> MeshletStreamRuntime::cmdPrepareVisibility(CommandBuffer& commandBuffer)
{
    if (!ready()) {
        return makeError(Error::InvalidArgument);
    }
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    std::array<BufferBarrierDesc, 2> barriers{};
    uint32_t count = 0;
    if (drawIndirectBufferState_ != ResourceState::IndirectArgument) {
        barriers[count++] = BufferBarrierDesc{
            .buffer = drawIndirectBuffer_.get(),
            .before = narrowStateScope(drawIndirectBufferState_, PipelineStageBits::ComputeShader),
            .after = {PipelineStageBits::DrawIndirect, AccessBits::IndirectRead},
            .range = {.offset = 0, .size = drawIndirectBuffer_->desc().size},
        };
        drawIndirectBufferState_ = ResourceState::IndirectArgument;
    }
    const PipelineStageBits rasterStages = PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization;
    barriers[count++] = BufferBarrierDesc{
        .buffer = visibleClusterBuffer_.get(),
        .before = narrowStateScope(visibleClusterBufferState_, streamShaderStages()),
        .after = {rasterStages, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        .range = {.offset = 0, .size = visibleClusterBuffer_->desc().size},
    };
    visibleClusterBufferState_ = ResourceState::General;
    if (auto commandResult = commandBuffer.synchronize({.buffers = {barriers.data(), count}}); !commandResult) { return commandResult; }
    return {};
}

Result<> MeshletStreamRuntime::cmdPrepareDeferred(CommandBuffer& commandBuffer)
{
    if (!ready()) {
        return makeError(Error::InvalidArgument);
    }
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    const BufferBarrierDesc barrier{
        .buffer = visibleClusterBuffer_.get(),
        .before = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization, AccessBits::ShaderWrite},
        .after = {streamShaderStages(), AccessBits::ShaderRead},
        .range = {.offset = 0, .size = visibleClusterBuffer_->desc().size},
    };
    if (auto commandResult = commandBuffer.synchronize({.buffers = {&barrier, 1}}); !commandResult) { return commandResult; }
    visibleClusterBufferState_ = ResourceState::ShaderRead;
    return {};
}

MeshletStreamShadowGeometryView MeshletStreamRuntime::shadowGeometryResources() const
{
    return {.instanceBuffer = instanceBuffer_.get(), .pageBuffer = pageBuffer_.get(),
        .pageTableBuffer = pageTableBuffer_.get(), .asset = &asset_,
        .pageBufferBytes = static_cast<uint32_t>(residency_.pageBufferSize()),
        .runtimeRenderNodeIndices = runtimeRenderNodeIndices_, .publishedRegionInstances = publishedRegionInstances_,
        .geometryRevision = shadowGeometryRevision_, .pageTableMutationSerial = pageTableMutationSerial_,
        .instanceStateRevision = shadingStateRevision_};
}

MeshletStreamRuntime::ShadowPageRequests MeshletStreamRuntime::requestShadowPages(
    std::span<const uint32_t> pageIndices)
{
    ShadowPageRequests result;
    // Refresh all resident readers before admitting requests that may trigger
    // budget eviction. The recording already owns their geometry-use fence.
    if (shadowPageRequestsEnabled()) {
        for (const uint32_t page : pageIndices) {
            if (residency_.pageResident(page)) { residency_.requestPage(page); }
        }
    }
    for (const uint32_t page : pageIndices) {
        if (residency_.pageResident(page)) { continue; }
        if (!shadowPageRequestsEnabled()) {
            ++result.blockedPages;
            continue;
        }
        // requestPage returns false for a newly queued upload as well as a
        // rejection. Allocation/state, rather than that bool, owns admission.
        residency_.requestPage(page);
        const bool admitted = residency_.pageAllocated(page) &&
            residency_.pageState(page) != MeshletStreamPageResidencyState::PendingUnload;
        result.requestedPages += admitted ? 1u : 0u;
        result.blockedPages += admitted ? 0u : 1u;
    }
    return result;
}

Result<> MeshletStreamRuntime::cmdCollectShadowPageRequests(CommandBuffer& commandBuffer, Buffer& flags,
    uint32_t pageCount)
{
    auto* frame = RenderFrameContext::from(commandBuffer);
    if (!ready() || !frame || !frame->recording() || pageCount != asset_.pageCount()) {
        return makeError(Error::InvalidArgument);
    }
    if (!shadowPageRequestsEnabled() || pageCount == 0) { return {}; }
    const uint64_t bytes = uint64_t(pageCount) * sizeof(uint32_t);
    auto source = flags.slice({0, bytes});
    if (!source) { return std::unexpected(source.error()); }
    auto slot = std::find_if(shadowRequestReadbacks_.begin(), shadowRequestReadbacks_.end(), [](const auto& candidate) {
        // A cancelled recording can still own an accepted GPU prefix. Its
        // allocation becomes reusable only after that prefix has completed.
        return !candidate.submission || (candidate.submission->cancelled() && candidate.completion.isComplete());
    });
    if (slot == shadowRequestReadbacks_.end()) {
        auto buffer = device_->createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback, .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute});
        if (!buffer) { return std::unexpected(buffer.error()); }
        shadowRequestReadbacks_.push_back({.buffer = std::move(*buffer)});
        slot = std::prev(shadowRequestReadbacks_.end());
    }
    auto destination = slot->buffer->slice({0, bytes});
    if (!destination) { return std::unexpected(destination.error()); }
    const BufferBarrierDesc copyReady{.buffer = &flags,
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}, .range = {0, bytes}};
    if (auto result = commandBuffer.synchronize({.buffers = {&copyReady, 1}}); !result) { return result; }
    if (auto result = commandBuffer.copyBuffer(*source, *destination); !result) { return result; }
    const BufferBarrierDesc shaderReady{.buffer = &flags,
        .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}, .range = {0, bytes}};
    if (auto result = commandBuffer.synchronize({.buffers = {&shaderReady, 1}}); !result) { return result; }
    auto transaction = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
    if (auto result = commandBuffer.addSubmissionTransaction(transaction); !result) { return result; }
    slot->completion = frame->completion();
    slot->submission = std::move(transaction);
    return {};
}

Result<> MeshletStreamRuntime::cmdPrepareShadowGeometry(CommandBuffer& commandBuffer)
{
    if (!ready()) { return makeError(Error::InvalidArgument); }
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    auto* frame = RenderFrameContext::from(commandBuffer);
    if (!frame || !frame->recording()) { return makeError(Error::InvalidArgument); }
    residency_.trackGeometryUse(frame->completion());
    for (const auto& lease : {pageHandle_, pageTableHandle_, instanceHandle_}) {
        if (auto result = registry_->retain(commandBuffer, lease); !result) { return result; }
    }
    if (auto result = transitionBuffer(commandBuffer, *pageBuffer_, pageBufferState_, ResourceState::ShaderRead);
        !result) { return result; }
    return transitionBuffer(commandBuffer, *pageTableBuffer_, pageTableState_, ResourceState::ShaderRead);
}

MeshletStreamDeferredGPUResourcesView MeshletStreamRuntime::deferredGpuResources() const
{
    return MeshletStreamDeferredGPUResourcesView{
        .instanceBuffer = instanceBuffer_.get(),
        .pageBuffer = pageBuffer_.get(),
        .activeGroupBuffer = activeGroupBuffer_.get(),
        .pageTableBuffer = pageTableBuffer_.get(),
        .activeHeaderBuffer = activeHeaderBuffer_.get(),
        .paramsBuffer = paramsBuffer_.get(),
        .visibleClusterBuffer = visibleClusterBuffer_.get(),
        .visibleRecordCapacity = visibleClusterCapacity(),
        .accelerationStructure = accelerationStructure(),
        .shadingChangeBuffer = shadingChangeBuffer(),
    };
}

uint32_t MeshletStreamRuntime::visibleClusterCapacity() const
{
    if (maxActiveGroups_ == 0 || maxActiveGroupClusters_ == 0) {
        return 0;
    }
    const uint64_t count = static_cast<uint64_t>(maxActiveGroups_) * maxActiveGroupClusters_;
    return visibilityRecordCapacityFitsId(count) ? static_cast<uint32_t>(count) : 0u;
}

uint32_t MeshletStreamRuntime::drawTaskCount() const
{
    const uint32_t clusterCapacity = visibleClusterCapacity();
    if (clusterCapacity == 0) {
        return 0;
    }
    const uint64_t count = static_cast<uint64_t>(clusterCapacity) *
        kMeshletStreamTriangleChunkCount;
    return count > std::numeric_limits<uint32_t>::max() ? 0u : static_cast<uint32_t>(count);
}

uint64_t MeshletStreamRuntime::shadingRevision() const
{
    // Physical CLAS publication/relocation only invalidates acceleration-structure
    // references. GPU cut changes invalidate shading in the frame they execute.
    return shadingStateRevision_;
}

Result<> MeshletStreamRuntime::syncRuntimeScene(const scene::Scene& scene, std::string& log)
{
    const std::span<const scene::MeshletStreamInstanceInfo> instances = asset_.instances();
    std::vector<uint32_t> runtimeRenderNodeIndices(instances.size());
    for (size_t index = 0; index < instances.size(); ++index) {
        runtimeRenderNodeIndices[index] = instances[index].renderNodeIndex;
    }
    return syncRuntimeScene(scene, runtimeRenderNodeIndices, log);
}

Result<> MeshletStreamRuntime::syncRuntimeScene(
    const scene::Scene& scene,
    std::span<const uint32_t> runtimeRenderNodeIndices,
    std::string& log, CPUProfileScope* profile)
{
    log.clear();
    if (!ready() || !scene.valid() || instanceBuffer_ == nullptr) {
        log = "MeshletStreamRuntime is not ready for a scene transform update.";
        return makeError(Error::InvalidArgument);
    }
    const std::span<const scene::MeshletStreamInstanceInfo> instances = asset_.instances();
    if (runtimeRenderNodeIndices.size() != instances.size()) {
        log = "MeshletStreamRuntime runtime render-node mapping does not match the stream instances.";
        return makeError(Error::InvalidArgument);
    }
    if (!regionVisibilityDirty_ && sceneResourceIdentity_ == scene.resourceIdentity() &&
        sceneTransformRevision_ == scene.transformRevision() &&
        sceneVisibilityRevision_ == scene.visibilityRevision() &&
        runtimeRenderNodeIndices_.size() == runtimeRenderNodeIndices.size() &&
        std::equal(
            runtimeRenderNodeIndices.begin(),
            runtimeRenderNodeIndices.end(),
            runtimeRenderNodeIndices_.begin())) {
        if (profile) {
            profile->work("cacheHit", 1);
            profile->work("mappingElements", runtimeRenderNodeIndices.size());
            profile->work("transformRecordsWritten", 0);
            profile->work("uploadBytes", 0);
        }
        return {};
    }
    if (profile) {
        profile->work("cacheHit", 0);
        profile->work("mappingElements", runtimeRenderNodeIndices.size());
        profile->work("transformRecordsWritten", instances.size());
        profile->work("uploadBytes", instanceBuffer_->desc().size);
    }

    const std::span<const scene::MeshletStreamPrimitiveInfo> primitives = asset_.primitives();
    if (instances.size() * sizeof(MeshletStreamGPUInstance) != instanceBuffer_->desc().size) {
        log = "MeshletStreamRuntime instance layout changed.";
        return makeError(Error::InvalidArgument);
    }

    std::vector<MeshletStreamGPUInstance> gpuInstances(instances.size());
    scene::Bounds updatedBounds;
    for (size_t index = 0; index < instances.size(); ++index) {
        const scene::MeshletStreamInstanceInfo& instance = instances[index];
        const uint32_t runtimeRenderNodeIndex = runtimeRenderNodeIndices[index];
        if (runtimeRenderNodeIndex >= scene.renderNodes().size() ||
            instance.primitiveIndex >= primitives.size()) {
            log = "MeshletStreamRuntime instance mapping does not match the runtime scene.";
            return makeError(Error::InvalidArgument);
        }
        const scene::RenderNode& renderNode = scene.renderNodes()[runtimeRenderNodeIndex];
        MeshletStreamGPUInstance& gpuInstance = gpuInstances[index];
        gpuInstance = MeshletStreamGPUInstance{};
        gpuInstance.primitiveIndex = instance.primitiveIndex;
        // The cook owns shared geometry; the runtime node owns the binding.
        // Composed scenes rebase material indices independently of the cache.
        gpuInstance.materialIndex = static_cast<uint32_t>(std::max(renderNode.materialIndex, 0));
        gpuInstance.visible = renderNode.visible && (regionCount_ == 0 || publishedRegionInstances_[index] != 0) ? 1u : 0u;
        gpuInstance.gpuSceneInstanceIndex = index < gpuSceneInstanceMapping_.size()
            ? gpuSceneInstanceMapping_[index]
            : kMeshletStreamInvalidClusterIndex;
        for (uint32_t row = 0; row < 4; ++row) {
            gpuInstance.world0[row] = renderNode.worldMatrix.a[0 + row];
            gpuInstance.world1[row] = renderNode.worldMatrix.a[4 + row];
            gpuInstance.world2[row] = renderNode.worldMatrix.a[8 + row];
            gpuInstance.world3[row] = renderNode.worldMatrix.a[12 + row];
        }
        scene::Bounds worldBounds;
        includeTransformedBounds(
            worldBounds,
            primitives[instance.primitiveIndex].bounds,
            renderNode.worldMatrix.a);
        if (worldBounds.valid) {
            updatedBounds.include(worldBounds.min);
            updatedBounds.include(worldBounds.max);
        }
        const float3 center = worldBounds.valid ? worldBounds.center() : drawBounds_.center();
        gpuInstance.boundsCenterRadius[0] = center.x;
        gpuInstance.boundsCenterRadius[1] = center.y;
        gpuInstance.boundsCenterRadius[2] = center.z;
        gpuInstance.boundsCenterRadius[3] = std::max(
            worldBounds.valid ? worldBounds.radius() : drawBounds_.radius(),
            0.001f);
    }

    void* mapped = instanceBuffer_->map();
    if (mapped == nullptr) {
        return makeError(Error::Failure);
    }
    std::memcpy(mapped, gpuInstances.data(), static_cast<size_t>(instanceBuffer_->desc().size));
    instanceBuffer_->flush({0, instanceBuffer_->desc().size});
    instanceBuffer_->unmap();
    rasterInstanceCandidates_.clear();
    for (uint32_t index = 0; index < gpuInstances.size(); ++index) {
        if (gpuInstances[index].visible != 0u) {
            rasterInstanceCandidates_.push_back(index);
        }
    }
    if (updatedBounds.valid) {
        drawBounds_ = updatedBounds;
    }
    ++shadingStateRevision_;
    sceneTransformRevision_ = scene.transformRevision();
    sceneVisibilityRevision_ = scene.visibilityRevision();
    regionVisibilityDirty_ = false;
    sceneResourceIdentity_ = scene.resourceIdentity();
    runtimeRenderNodeIndices_.assign(
        runtimeRenderNodeIndices.begin(),
        runtimeRenderNodeIndices.end());
    return {};
}

Result<> MeshletStreamRuntime::bindGPUSceneInstances(Buffer* instances)
{
    if (instances == nullptr) {
        gpuSceneInstanceHandle_ = {};
        return {};
    }
    return registry_->storageBuffer(*instances).transform([&](auto handle) {
        gpuSceneInstanceHandle_ = std::move(handle);
    });
}

Result<> MeshletStreamRuntime::syncGPUSceneInstanceMapping(std::span<const uint32_t> mapping, CPUProfileScope* profile)
{
    if (!ready() || instanceBuffer_ == nullptr || mapping.size() != asset_.instances().size()) {
        return makeError(Error::InvalidArgument);
    }
    if (gpuSceneInstanceMapping_.size() == mapping.size() &&
        std::equal(mapping.begin(), mapping.end(), gpuSceneInstanceMapping_.begin())) {
        if (profile) {
            profile->work("cacheHit", 1);
            profile->work("mappingElements", mapping.size());
            profile->work("mappingRecordsWritten", 0);
            profile->work("uploadBytes", 0);
        }
        return {};
    }
    if (profile) {
        profile->work("cacheHit", 0);
        profile->work("mappingElements", mapping.size());
        profile->work("mappingRecordsWritten", mapping.size());
        profile->work("uploadBytes", instanceBuffer_->desc().size);
    }

    void* mapped = instanceBuffer_->map();
    if (mapped == nullptr) {
        return makeError(Error::Failure);
    }
    auto* gpuInstances = static_cast<MeshletStreamGPUInstance*>(mapped);
    for (size_t index = 0; index < mapping.size(); ++index) {
        gpuInstances[index].gpuSceneInstanceIndex = mapping[index];
    }
    instanceBuffer_->flush({0, instanceBuffer_->desc().size});
    instanceBuffer_->unmap();
    gpuSceneInstanceMapping_.assign(mapping.begin(), mapping.end());
    return {};
}

Result<> MeshletStreamRuntime::cmdDrawMeshTasks(CommandBuffer& commandBuffer, bool tessellation) const
{
    if (!ready() || drawTaskCount() == 0) { return {}; }
    auto result = prepareImmutableMetadataRead(commandBuffer);
    return result ? (*drawIndirectBuffer_).slice({tessellation ? sizeof(MeshletStreamGPUDrawIndirect) : 0u, 12}).and_then([&](const auto& bufferSlice) { return commandBuffer.drawMeshTasksIndirect(bufferSlice); })
                  : result;
}

uint32_t MeshletStreamRuntime::computeMaxActiveGroups(uint32_t capacity) const
{
    if (capacity == 0) {
        return 0;
    }
    uint64_t total = 0;
    const std::span<const scene::MeshletStreamPrimitiveInfo> primitives = asset_.primitives();
    for (const scene::MeshletStreamInstanceInfo& instance : asset_.instances()) {
        if (instance.primitiveIndex >= primitives.size()) {
            continue;
        }
        const scene::MeshletStreamPrimitiveInfo& primitive = primitives[instance.primitiveIndex];
        total += primitive.groupCount;
        if (total >= capacity) {
            return capacity;
        }
    }
    return static_cast<uint32_t>(total);
}

uint32_t MeshletStreamRuntime::computeMaxPrimitiveGroups() const
{
    uint32_t maxGroups = 0;
    for (const scene::MeshletStreamPrimitiveInfo& primitive : asset_.primitives()) {
        maxGroups = std::max(maxGroups, primitive.groupCount);
    }
    return maxGroups;
}

Result<> MeshletStreamRuntime::initializeSceneMetadataBuffers(Device& device, std::string& log)
{
    const std::span<const scene::MeshletStreamPrimitiveInfo> primitives = asset_.primitives();
    const std::span<const scene::MeshletStreamInstanceInfo> instances = asset_.instances();
    gpuSceneInstanceMapping_.assign(instances.size(), kMeshletStreamInvalidClusterIndex);
    rasterInstanceCandidates_.clear();
    rasterInstanceCandidates_.reserve(instances.size());
    for (uint32_t index = 0; index < instances.size(); ++index) {
        if (instances[index].visible != 0u && (regionCount_ == 0 || publishedRegionInstances_[index] != 0)) {
            rasterInstanceCandidates_.push_back(index);
        }
    }
    auto candidateResult = createHostStorageBuffer(device,
        std::max<uint64_t>(instances.size(), 1u) * sizeof(uint32_t),
        rasterInstanceCandidatesBuffer_, log, "MeshletStreamRuntime instance candidates");
    if (!candidateResult) { return candidateResult; }
    Result<> result = createAndPopulateHostStorageBuffer<MeshletStreamGPUInstance>(
        device,
        instances.size(),
        instanceBuffer_,
        log,
        "MeshletStreamRuntime instances",
        [this, primitives, instances](MeshletStreamGPUInstance& gpuInstance, size_t index) {
            const scene::MeshletStreamInstanceInfo& instance = instances[index];
            gpuInstance = MeshletStreamGPUInstance{};
            gpuInstance.primitiveIndex = instance.primitiveIndex;
            gpuInstance.materialIndex = instance.materialIndex;
            gpuInstance.visible = regionCount_ == 0 || publishedRegionInstances_[index] != 0 ? instance.visible : 0u;
            gpuInstance.gpuSceneInstanceIndex = gpuSceneInstanceMapping_[index];
            for (uint32_t row = 0; row < 4; ++row) {
                gpuInstance.world0[row] = instance.worldMatrix[0 + row];
                gpuInstance.world1[row] = instance.worldMatrix[4 + row];
                gpuInstance.world2[row] = instance.worldMatrix[8 + row];
                gpuInstance.world3[row] = instance.worldMatrix[12 + row];
            }
            scene::Bounds worldBounds;
            if (instance.primitiveIndex < primitives.size()) {
                includeTransformedBounds(
                    worldBounds,
                    primitives[instance.primitiveIndex].bounds,
                    instance.worldMatrix);
            }
            const float3 center = worldBounds.valid ? worldBounds.center() : drawBounds_.center();
            const float radius = std::max(
                worldBounds.valid ? worldBounds.radius() : drawBounds_.radius(),
                0.001f);
            gpuInstance.boundsCenterRadius[0] = center.x;
            gpuInstance.boundsCenterRadius[1] = center.y;
            gpuInstance.boundsCenterRadius[2] = center.z;
            gpuInstance.boundsCenterRadius[3] = radius;
        }, BufferUsageBits::TransferSource |
            (clusterRtxEnabled_ ? BufferUsageBits::ShaderDeviceAddress : BufferUsageBits::None));
    if (!result) {
        return result;
    }

    const std::span<const scene::MeshletStreamLODLevelInfo> lodLevels = asset_.lodLevels();
    result = createAndPopulateHostStorageBuffer<MeshletStreamGPULODLevel>(
        device,
        lodLevels.size(),
        lodLevelBuffer_,
        log,
        "MeshletStreamRuntime LOD levels",
        [lodLevels](MeshletStreamGPULODLevel& gpuLod, size_t index) {
            const scene::MeshletStreamLODLevelInfo& lod = lodLevels[index];
            gpuLod = MeshletStreamGPULODLevel{
                .pageOffset = lod.pageOffset,
                .pageCount = lod.pageCount,
                .lodLevel = lod.lodLevel,
                .clusterCount = lod.clusterCount,
                .minBoundingSphereRadius = lod.minBoundingSphereRadius,
                .minMaxQuadricError = lod.minMaxQuadricError,
            };
        });
    if (!result) {
        return result;
    }

    const auto refinedGroups = asset_.refinedGroups();
    const std::span<const scene::MeshletStreamGroupInfo> groups = asset_.groups();
    std::vector<MeshletLODRefinementBounds> refinementBounds;
    if (viewDrivenPageDemand_) {
        std::vector<MeshletLODGroupRecord> metrics(groups.size());
        std::vector<MeshletLODGroupRange> ranges(groups.size());
        for (size_t i = 0; i < groups.size(); ++i) {
            std::copy_n(groups[i].boundsCenterRadius, 4, metrics[i].sphere.begin());
            metrics[i].error = groups[i].maxQuadricError;
            metrics[i].flags = groups[i].flags;
            ranges[i] = {groups[i].clusterRefinedOffset, groups[i].clusterCount};
        }
        if (!buildMeshletLodRefinementBounds(metrics, ranges, refinedGroups, refinementBounds, log)) {
            return makeError(Error::InvalidArgument);
        }
    }
    std::vector<uint32_t> topology(refinedGroups.begin(), refinedGroups.end());
    std::vector<std::vector<uint32_t>> parents(asset_.groupCount());
    for (uint32_t owner = 0; owner < asset_.groupCount(); ++owner) {
        const auto& group = asset_.groups()[owner];
        for (uint32_t cluster = 0; cluster < group.clusterCount; ++cluster) {
            const uint32_t refined = refinedGroups[group.clusterRefinedOffset + cluster];
            if (refined != UINT32_MAX) {
                parents[refined].push_back(owner);
            }
        }
    }
    std::vector<uint32_t> parentOffsets(parents.size());
    for (size_t index = 0; index < parents.size(); ++index) {
        auto& list = parents[index];
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
        if (topology.size() + list.size() > UINT32_MAX) {
            log = "MeshletStreamRuntime LOD topology exceeds 32-bit addressing";
            return makeError(Error::InvalidArgument);
        }
        parentOffsets[index] = static_cast<uint32_t>(topology.size());
        topology.insert(topology.end(), list.begin(), list.end());
    }
    // The BVH is derived from resident v8/v9 metadata once; geometry payloads
    // and the on-disk asset format stay independent of selection acceleration.
    std::vector<uint32_t> bvhOffsets(primitives.size()), bvhCounts(primitives.size()), tileOffsets(primitives.size());
    std::vector<MeshletLODGroupRecord> lodGroups;
    std::vector<MeshletLODBVHNode> bvh;
    std::vector<std::vector<uint32_t>> demandRoots(primitives.size());
    for (size_t index = 0; index < primitives.size(); ++index) {
        const auto& primitive = primitives[index];
        lodGroups.resize(primitive.groupCount);
        for (uint32_t local = 0; local < primitive.groupCount; ++local) {
            const auto& group = asset_.groups()[primitive.groupOffset + local];
            auto& metric = lodGroups[local];
            std::copy_n(group.boundsCenterRadius, 4, metric.sphere.begin());
            metric.error = group.maxQuadricError;
            metric.level = group.lodLevel;
            metric.flags = group.flags;
        }
        const auto demandBounds = refinementBounds.empty() ? std::span<const MeshletLODRefinementBounds>{} :
            std::span<const MeshletLODRefinementBounds>(refinementBounds).subspan(primitive.groupOffset, primitive.groupCount);
        if (!buildMeshletLodBvh(lodGroups, bvh, log, demandBounds)) {
            log = "MeshletStreamRuntime LOD BVH: " + log;
            return makeError(Error::InvalidArgument);
        }
        constexpr size_t kNodeWords = sizeof(MeshletLODBVHNode) / sizeof(uint32_t);
        const uint64_t wordCount = bvh.size() * uint64_t(kNodeWords);
        if (topology.size() + wordCount > UINT32_MAX) {
            log = "MeshletStreamRuntime LOD BVH exceeds 32-bit addressing";
            return makeError(Error::InvalidArgument);
        }
        bvhOffsets[index] = static_cast<uint32_t>(topology.size());
        bvhCounts[index] = static_cast<uint32_t>(bvh.size());
        topology.resize(topology.size() + static_cast<size_t>(wordCount));
        if (!bvh.empty()) {
            std::memcpy(topology.data() + bvhOffsets[index], bvh.data(), bvh.size() * sizeof(MeshletLODBVHNode));
        }
        if (!buildMeshletLodTiles(lodGroups, bvh, log, demandBounds)) { return makeError(Error::InvalidArgument); }
        demandRoots[index] = buildMeshletLodDemandRoots(bvh);
        const uint64_t tileWords = bvh.size() * uint64_t(kNodeWords);
        if (topology.size() + 1u + tileWords + bvh.size() > UINT32_MAX) {
            log = "MeshletStreamRuntime cooperative tiles exceed 32-bit addressing";
            return makeError(Error::InvalidArgument);
        }
        tileOffsets[index] = static_cast<uint32_t>(topology.size());
        topology.push_back(static_cast<uint32_t>(bvh.size()));
        topology.resize(topology.size() + static_cast<size_t>(tileWords));
        if (!bvh.empty()) { std::memcpy(topology.data() + tileOffsets[index] + 1, bvh.data(), tileWords * sizeof(uint32_t)); }
        const auto tileParents = buildMeshletLodTileParents(bvh);
        topology.insert(topology.end(), tileParents.begin(), tileParents.end());
    }
    primitiveMetadataHash_ = detail::kFnvOffset;
    result = createAndPopulateHostStorageBuffer<MeshletStreamGPUPrimitive>(
        device, primitives.size(), primitiveBuffer_, log, "MeshletStreamRuntime primitives",
        [this, primitives, &bvhOffsets, &bvhCounts, &tileOffsets](MeshletStreamGPUPrimitive& gpuPrimitive, size_t index) {
            const auto& primitive = primitives[index];
            gpuPrimitive = MeshletStreamGPUPrimitive{
                .lodLevelOffset = primitive.lodLevelOffset,
                .lodLevelCount = primitive.lodLevelCount,
                .pageOffset = primitive.pageOffset,
                .pageCount = primitive.pageCount,
                .fallbackPageOffset = primitive.fallbackPageOffset,
                .fallbackPageCount = primitive.fallbackPageCount,
                .groupOffset = primitive.groupOffset,
                .groupCount = primitive.groupCount,
                .fallbackGroupOffset = primitive.fallbackGroupOffset,
                .fallbackGroupCount = primitive.fallbackGroupCount,
                .materialIndex = primitive.materialIndex,
                .nodeOffset = primitive.nodeOffset,
                .nodeCount = primitive.nodeCount,
                .lodBvhOffset = bvhOffsets[index],
                .lodBvhNodeCount = bvhCounts[index],
                .lodTileOffset = tileOffsets[index],
            };
            primitiveMetadataHash_ = detail::hashBytes(primitiveMetadataHash_, &gpuPrimitive, sizeof(gpuPrimitive));
        }, clusterRtxEnabled_ ? BufferUsageBits::ShaderDeviceAddress : BufferUsageBits::None);
    if (!result) { return result; }

    lodInstanceOffsetsOffset_ = static_cast<uint32_t>(topology.size());
    uint64_t stateWords = instances.size() * 4ull;
    lodTransitionHistoryBytes_ = 0;
    rtLodHistoryBytes_ = 0;
    for (const auto& instance : instances) {
        topology.push_back(static_cast<uint32_t>(stateWords));
        if (instance.primitiveIndex < primitives.size()) {
            // Active/mask pairs, sparse header and the previous/current active
            // IDs. Only previous active entries need clearing each frame.
            const uint64_t groupCount = primitives[instance.primitiveIndex].groupCount;
            stateWords += 4ull + groupCount * 3ull;
            if (clusterRtxEnabled_) {
                // GPU-submitted frame tokens and desired refinement history.
                // Independent of optional diagnostic telemetry and page availability.
                const uint64_t historyWords = 3ull + groupCount * 2ull;
                stateWords += historyWords;
                rtLodHistoryBytes_ += historyWords * sizeof(uint32_t);
            }
            if (lodTransitionTelemetry_) {
                const uint64_t historyWords = 1ull + groupCount * 2ull;
                stateWords += historyWords;
                lodTransitionHistoryBytes_ += historyWords * sizeof(uint32_t);
            }
        }
        if (stateWords > UINT32_MAX || topology.size() > UINT32_MAX) {
            log = "MeshletStreamRuntime LOD frontier exceeds 32-bit addressing";
            return makeError(Error::InvalidArgument);
        }
    }
    demandInstanceOffsetsOffset_ = static_cast<uint32_t>(topology.size());
    uint64_t demandBits = 0, demandTasks = 0;
    for (const auto& instance : instances) {
        topology.push_back(static_cast<uint32_t>(demandBits));
        if (instance.primitiveIndex < primitives.size()) { demandBits += primitives[instance.primitiveIndex].groupCount; }
        topology.push_back(static_cast<uint32_t>(demandBits));
        if (instance.primitiveIndex < primitives.size()) { demandBits += topology[tileOffsets[instance.primitiveIndex]]; }
        topology.push_back(static_cast<uint32_t>(demandTasks));
        const uint32_t count = instance.primitiveIndex < demandRoots.size()
            ? static_cast<uint32_t>(demandRoots[instance.primitiveIndex].size()) : 0u;
        topology.push_back(count);
        demandTasks += count;
        if (demandBits > UINT32_MAX || topology.size() > UINT32_MAX) {
            log = "MeshletStreamRuntime demand topology exceeds 32-bit addressing";
            return makeError(Error::InvalidArgument);
        }
    }
    // Store immutable task templates; a separate GPU dispatch culls and
    // publishes them each frame before workers start claiming queue ranges.
    if (distributedPageDemand_ && (demandTasks > traversalWorkCapacity_ || topology.size() + demandTasks > UINT32_MAX)) {
        spdlog::warn("[MeshletStreamRuntime] Demand task budget exceeded ({} > {}); using ordered demand", demandTasks, traversalWorkCapacity_);
        distributedPageDemand_ = false;
    }
    demandTaskOffset_ = static_cast<uint32_t>(topology.size());
    if (distributedPageDemand_) {
        for (uint32_t instance = 0; instance < instances.size(); ++instance) {
            if (instances[instance].primitiveIndex >= demandRoots.size()) { continue; }
            for (uint32_t root : demandRoots[instances[instance].primitiveIndex]) {
                topology.push_back(root);
            }
        }
        demandTaskCount_ = static_cast<uint32_t>(demandTasks);
    }
    originalTopologyHash_ = detail::hashBytes(detail::kFnvOffset, topology.data(), topology.size() * sizeof(uint32_t));
    result = createNamedBuffer(device, BufferDesc{
        .size = (kMeshletStreamDemandStatsWords + (distributedPageDemand_ ? (demandBits + 31u) / 32u : 0u)) * sizeof(uint32_t),
        .structureStride = sizeof(uint32_t),
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = requestCopyQueue_ ? QueueAccessBits::Graphics | QueueAccessBits::Copy : QueueAccessBits::Graphics,
    }, demandBuffer_, log, "MeshletStreamRuntime demand bits and statistics");
    if (!result) { return result; }
    result = createAndPopulateImmutableStorageBuffer<uint32_t>(device, deviceImmutableMetadata_, topology.size(),
        lodTopologyBuffer_, immutableMetadataUpload_ ? &immutableMetadataUpload_->topology : nullptr,
        log, "MeshletStreamRuntime LOD topology",
        [&topology](uint32_t& word, size_t index) { word = topology[index]; });
    if (!result) {
        return result;
    }
    result = createNamedBuffer(device, BufferDesc{
        .size = std::max<uint64_t>(stateWords, 1u) * sizeof(uint32_t),
        .structureStride = sizeof(uint32_t),
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::Device,
    }, lodStateBuffer_, log, "MeshletStreamRuntime LOD frontier");
    if (!result) {
        return result;
    }

    result = createAndPopulateImmutableStorageBuffer<MeshletStreamGPUGroup>(
        device,
        deviceImmutableMetadata_,
        groups.size(),
        groupBuffer_,
        immutableMetadataUpload_ ? &immutableMetadataUpload_->groups : nullptr,
        log,
        "MeshletStreamRuntime groups",
        [groups, &parents, &parentOffsets, &refinementBounds](MeshletStreamGPUGroup& gpuGroup, size_t index) {
            const scene::MeshletStreamGroupInfo& group = groups[index];
            gpuGroup = MeshletStreamGPUGroup{
                .primitiveIndex = group.primitiveIndex,
                .pageIndex = group.pageIndex,
                .lodLevel = group.lodLevel,
                .clusterCount = group.clusterCount,
                .maxQuadricError = group.maxQuadricError,
                .clusterRefinedOffset = group.clusterRefinedOffset,
                .flags = group.flags,
                .parentOffset = parentOffsets[index],
                .parentCount = static_cast<uint32_t>(parents[index].size()),
                .refinementBounds = refinementBounds.empty() ? MeshletLODRefinementBounds{} : refinementBounds[index],
            };
            std::copy(
                std::begin(group.boundsCenterRadius),
                std::end(group.boundsCenterRadius),
                std::begin(gpuGroup.boundsCenterRadius));
        }, clusterRtxEnabled_ ? BufferUsageBits::ShaderDeviceAddress : BufferUsageBits::None);
    if (!result) {
        return result;
    }

    const std::span<const scene::MeshletStreamNodeInfo> nodes = asset_.nodes();
    result = createAndPopulateHostStorageBuffer<MeshletStreamGPUNode>(
        device,
        nodes.size(),
        nodeBuffer_,
        log,
        "MeshletStreamRuntime hierarchy nodes",
        [nodes](MeshletStreamGPUNode& gpuNode, size_t index) {
            const scene::MeshletStreamNodeInfo& node = nodes[index];
            gpuNode = MeshletStreamGPUNode{
                .primitiveIndex = node.primitiveIndex,
                .childOffset = node.childOffset,
                .childCount = node.childCount,
                .groupIndex = node.groupIndex,
                .maxQuadricError = node.maxQuadricError,
                .lodLevel = node.lodLevel,
            };
            std::copy(
                std::begin(node.boundsCenterRadius),
                std::end(node.boundsCenterRadius),
                std::begin(gpuNode.boundsCenterRadius));
        });
    if (!result || !immutableMetadataUpload_) { return result; }
    auto& upload = *immutableMetadataUpload_;
    upload.totalBytes = groupBuffer_->desc().size + lodTopologyBuffer_->desc().size;
    std::unique_ptr<Buffer> staging;
    result = createNamedBuffer(device, BufferDesc{
        .size = std::min(upload.totalBytes, kImmutableMetadataUploadBatchBytes),
        .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload,
        .memoryDomain = MemoryBudgetDomain::Upload,
    }, staging, log, "MeshletStreamRuntime immutable metadata staging");
    if (!result) { return result; }
    upload.stagingPeakBytes = staging->desc().size;
    upload.stagingAllocatedBytes = staging->memoryInfo().sizeBytes;
    upload.staging = std::move(staging);
    return {};
}

void MeshletStreamRuntime::advancePageTableMutationSerial()
{
    // A recorded mutation may be cancelled or partially submitted. Never roll
    // back its serial: the next GPU cut must distinguish that recording too.
    if (++pageTableMutationSerial_ == 0u) {
        pageTableMutationSerial_ = 1;
        *blasCacheInitialized_ = false;
    }
}

Result<> MeshletStreamRuntime::initializePageTableIfNeeded(CommandBuffer& commandBuffer)
{
    if (*pageTableInitialized_) {
        return {};
    }

    advancePageTableMutationSerial();
    Result<> result = updatePass_->initializePageTable(
        commandBuffer,
        userPush(),
        asset_.pageCount(),
        *pageTableBuffer_,
        pageTableState_);
    if (!result) {
        return result;
    }
    // Reconstruct CPU-confirmed state after an abandoned recording as well as
    // on first use. Capture only the shared validity flag, never a runtime pointer.
    result = commandBuffer.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(nullptr,
        [valid = pageTableInitialized_, cache = sceneReadinessCache_] {
            *valid = false;
            cache->valid = false;
            cache->value.ready = false;
        }));
    if (!result) { return result; }
    residency_.rebuildPendingPatches();
    *pageTableInitialized_ = true;
    sceneReadinessCache_->valid = false;
    return {};
}

Result<> MeshletStreamRuntime::applyPageTablePatches(CommandBuffer& commandBuffer)
{
    std::vector<StreamPageTablePatch> patches;
    currentFrameOrderedUploadCount_ = residency_.buildOrderedUploadPatches(commandBuffer, patches);
    if (!patches.empty()) {
        const auto tracked = commandBuffer.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(nullptr,
            [valid = pageTableInitialized_, cache = sceneReadinessCache_] {
                *valid = false;
                cache->valid = false;
                cache->value.ready = false;
            }));
        if (!tracked) { return tracked; }
        advancePageTableMutationSerial();
    }
    Result<> result = updatePass_->apply(
        commandBuffer,
        userPush(),
        patches,
        maxUpdatePatches_,
        frameIndex_,
        *pageTableBuffer_,
        pageTableState_);
    if (!result) {
        return result;
    }
    residency_.clearPendingPatches();
    return {};
}

Result<> MeshletStreamRuntime::clearRequestBuffer(CommandBuffer& commandBuffer)
{
    const StreamRequestBufferHeader clearHeader{
        .maxLoadRequests = maxGpuPageRequests_,
        .maxUnloadRequests = maxGpuPageUnloadRequests_,
        .frameIndex = frameIndex_,
        .loadPriorityOffset = screenSpacePagePriority_
            ? kStreamRequestHeaderWordCount + maxGpuPageRequests_ + maxGpuPageUnloadRequests_ : 0u,
        .priorityTableOffset = screenSpacePagePriority_
            ? kStreamRequestHeaderWordCount + 2u * maxGpuPageRequests_ + maxGpuPageUnloadRequests_ : 0u,
        .prefetchRequestLimit = prefetchPages_ ? std::min(maxGpuPageRequests_ / 4u, residency_.availablePrefetchRequests()) : 0u,
    };
    Result<> result = updateHostBuffer(*requestClearBuffer_, &clearHeader, sizeof(clearHeader));
    if (!result) {
        return result;
    }

    if (requestBufferState_ != ResourceState::TransferDestination) {
        const BufferBarrierDesc preClear{
            .buffer = requestBuffer_.get(),
            .before = narrowStateScope(requestBufferState_, PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization),
            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .range = {.offset = 0, .size = requestBuffer_->desc().size},
        };
        if (auto commandResult = commandBuffer.synchronize({.buffers = {&preClear, 1}}); !commandResult) { return commandResult; }
        requestBufferState_ = ResourceState::TransferDestination;
    }
    {
        auto sourceSlice = requestClearBuffer_.get()->slice({0, sizeof(StreamRequestBufferHeader)});
        if (!sourceSlice) { return std::unexpected(sourceSlice.error()); }
        auto destinationSlice = requestBuffer_.get()->slice({0, sizeof(StreamRequestBufferHeader)});
        if (!destinationSlice) { return std::unexpected(destinationSlice.error()); }
        if (auto commandResult = commandBuffer.copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return commandResult; }
    }
    {
        const BufferBarrierDesc postClear{
            .buffer = requestBuffer_.get(),
            .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
            .range = {.offset = 0, .size = requestBuffer_->desc().size},
        };
        if (auto commandResult = commandBuffer.synchronize({.buffers = {&postClear, 1}}); !commandResult) { return commandResult; }
        requestBufferState_ = ResourceState::General;
    }
    return {};
}

Result<> MeshletStreamRuntime::copyRequestBufferForReadback(
    CommandBuffer& commandBuffer, RequestReadbackSubmission* submitReadback)
{
    Buffer* readback = requestReadbackBuffer_.get();
    auto* frame = RenderFrameContext::from(commandBuffer);
    RequestReadback* slot = nullptr;
    const bool async = frame && requestCopyQueue_ && submitReadback;
    if (frame) {
        for (auto& candidate : requestReadbacks_) {
            if (!candidate.submission || candidate.submission->cancelled() ||
                (candidate.submission->resolved() && candidate.completion.isSubmitted() && candidate.completion.isComplete())) {
                if (!slot || candidate.frame < slot->frame) { slot = &candidate; }
            }
        }
        // Bounded backpressure: retain prior feedback rather than wait or race.
        if (!slot) { return {}; }
        auto transaction = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
        const auto result = commandBuffer.addSubmissionTransaction(transaction);
        if (!result) { return result; }
        slot->submission = std::move(transaction);
        slot->completion = async ? GPUCompletionPoint{} : frame->completion();
        slot->frame = frameIndex_;
        readback = slot->buffer.get();
    }
    // Coalesce all feedback readback transitions into one narrow Compute/PreRaster -> Transfer barrier.
    std::array<BufferBarrierDesc, 3> readbackBarriers{};
    uint32_t readbackBarrierCount = 0;
    const auto addReadbackBarrier = [&](Buffer* buffer, ResourceState& state, PipelineStageBits producerStages) {
        if (!buffer || state == ResourceState::TransferSource) { return; }
        readbackBarriers[readbackBarrierCount++] = BufferBarrierDesc{
            .buffer = buffer,
            .before = narrowStateScope(state, producerStages),
            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
            .range = {.offset = 0, .size = buffer->desc().size},
        };
        state = ResourceState::TransferSource;
    };
    addReadbackBarrier(requestBuffer_.get(), requestBufferState_,
        PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization);
    if (distributedPageDemand_ || lodTransitionTelemetry_) {
        addReadbackBarrier(demandBuffer_.get(), demandBufferState_, PipelineStageBits::ComputeShader);
    }
    if (clusterRtxEnabled_ && blasHeaderBuffer_) {
        addReadbackBarrier(blasHeaderBuffer_.get(), blasHeaderBufferState_, PipelineStageBits::ComputeShader);
    }
    if (readbackBarrierCount != 0) {
        if (auto commandResult = commandBuffer.synchronize({.buffers = {readbackBarriers.data(), readbackBarrierCount}}); !commandResult) { return commandResult; }
    }
    if (gpuBlasAllocator_) {
        if (auto result = gpuBlasAllocator_->barrier(commandBuffer, *gpuBlasAllocator_->state); !result) { return result; }
    }
    if (async) {
        requestReadbackValid_ = false;
        *submitReadback = [this, slot](const GPUCompletionPoint& producer) {
            return submitRequestReadback(*slot, producer);
        };
        return {};
    }
    auto result = recordRequestReadbackCopies(commandBuffer, *readback);
    if (result) { requestReadbackValid_ = frame == nullptr; }
    return result;
}

Result<> MeshletStreamRuntime::recordRequestReadbackCopies(CommandBuffer& commandBuffer, Buffer& readback)
{
    const auto copy = [&](Buffer& source, uint64_t destinationOffset, uint64_t size) -> Result<> {
        auto sourceSlice = source.slice({0, size});
        if (!sourceSlice) { return std::unexpected(sourceSlice.error()); }
        auto destinationSlice = readback.slice({destinationOffset, size});
        if (!destinationSlice) { return std::unexpected(destinationSlice.error()); }
        return commandBuffer.copyBuffer(*sourceSlice, *destinationSlice);
    };
    const uint64_t blasHeaderOffset = readback.desc().size - sizeof(MeshletStreamGPUBLASHeader);
    const uint64_t demandBytes = kMeshletStreamDemandStatsWords * sizeof(uint32_t);
    const uint64_t demandOffset = blasHeaderOffset - demandBytes;
    const uint64_t allocatorOffset = demandOffset - sizeof(recentBlasAllocatorState_);
    auto result = copy(*requestBuffer_, 0, allocatorOffset);
    if (!result) { return result; }
    if (distributedPageDemand_ || lodTransitionTelemetry_) {
        result = copy(*demandBuffer_, demandOffset, demandBytes);
        if (!result) { return result; }
    }
    if (clusterRtxEnabled_ && blasHeaderBuffer_) {
        result = copy(*blasHeaderBuffer_, blasHeaderOffset, sizeof(MeshletStreamGPUBLASHeader));
        if (!result) { return result; }
    }
    if (gpuBlasAllocator_) {
        result = copy(*gpuBlasAllocator_->state, allocatorOffset, sizeof(recentBlasAllocatorState_));
    }
    return result;
}

Result<> MeshletStreamRuntime::submitRequestReadback(RequestReadback& slot, const GPUCompletionPoint& producer)
{
    if (!producer.isSubmitted()) { return makeError(Error::InvalidArgument); }
    if (!slot.copyRecording) {
        auto recording = std::make_unique<RequestReadbackRecording>();
        auto result = recording->commands.initialize(*device_, *requestCopyQueue_);
        if (!result) {
            slot.submission.reset();
            return result;
        }
        slot.copyRecording = std::move(recording);
    }
    auto& recording = *slot.copyRecording;
    auto result = recording.commands.reset();
    if (result) { result = recording.frame.begin(slot.frame, 0); }
    if (result) { result = recording.frame.addDependency(producer); }
    if (result) {
        auto prepared = recording.commands.prepare(recording.frame);
        if (!prepared) {
            result = std::unexpected(prepared.error());
        } else {
            CommandBuffer* commands = *prepared;
            commands->beginDebugLabel({.name = "Meshlet feedback readback"});
            result = recordRequestReadbackCopies(*commands, *slot.buffer);
            const BufferBarrierDesc hostRead{
                .buffer = slot.buffer.get(),
                .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead},
            };
            if (result) { result = commands->synchronize({.buffers = {&hostRead, 1}}); }
            commands->endDebugLabel();
            if (result) { result = commands->end(); }
            if (result) {
                result = requestCopyTracker_.submit({.commandBuffers = {&commands, 1}}, recording.frame);
            }
        }
    }
    if (!result) { recording.frame.cancel(); }
    slot.completion = recording.frame.completion();
    if (slot.completion.isSubmitted()) {
        requestCopyCompletion_ = slot.completion;
    } else {
        slot.submission.reset();
    }
    return result;
}

Result<> MeshletStreamRuntime::updateParamsBuffer(const MeshletStreamFrameDesc& frame)
{
    MeshletStreamGPUParams params;
    const uint32_t width = std::max(frame.width, 1u);
    const uint32_t height = std::max(frame.height, 1u);
    const float aspect = static_cast<float>(width) / static_cast<float>(height);

    params.culling.eye[0] = finiteOr(frame.camera.eye.x, 0.0f);
    params.culling.eye[1] = finiteOr(frame.camera.eye.y, 0.0f);
    params.culling.eye[2] = finiteOr(frame.camera.eye.z, 0.0f);
    params.culling.eye[3] = 1.0f;
    params.culling.center[0] = finiteOr(frame.camera.center.x, 0.0f);
    params.culling.center[1] = finiteOr(frame.camera.center.y, 0.0f);
    params.culling.center[2] = finiteOr(frame.camera.center.z, 0.0f);
    params.culling.center[3] = 1.0f;
    params.culling.upProjection[0] = finiteOr(frame.camera.up.x, 0.0f);
    params.culling.upProjection[1] = finiteOr(frame.camera.up.y, 0.0f);
    params.culling.upProjection[2] = finiteOr(frame.camera.up.z, 0.0f);
    params.culling.upProjection[3] = frame.camera.orthographic ? 1.0f : 0.0f;
    params.culling.viewport[0] = aspect;
    params.culling.viewport[1] = static_cast<float>(width);
    params.culling.viewport[2] = static_cast<float>(height);
    params.culling.viewport[3] = finiteOr(frame.camera.fovDegrees, 60.0f) * 0.017453292519943295f;
    params.culling.clipOrtho[0] = finiteOr(frame.camera.znear, 0.1f);
    params.culling.clipOrtho[1] = finiteOr(frame.camera.zfar, 1000.0f);
    params.culling.clipOrtho[2] = std::max(finiteOr(frame.camera.orthoHeight, 10.0f), 0.0001f);
    params.culling.clipOrtho[3] = 1.0f;
    params.clearColor[0] = 0.015f;
    params.clearColor[1] = 0.018f;
    params.clearColor[2] = 0.024f;
    params.clearColor[3] = 1.0f;
    params.debugColorMode = frame.debugColorMode;
    params.pageBufferBytes = static_cast<uint32_t>(residency_.maxResidentBytes());
    params.flags = kMeshletStreamParamEnableGpuUnloadRequests |
        (frame.enableGpuLodSelection ? kMeshletStreamParamEnableGpuLodSelection : 0u);
    params.drawTaskCount = drawTaskCount();
    params.frameIndex = frameIndex_ == 0 ? 1u : frameIndex_;
    params.activeGroupCount = maxActiveGroups_;
    params.maxActiveGroupClusters = maxActiveGroupClusters_;
    params.sceneInstanceCount = asset_.instanceCount();
    params.scenePrimitiveCount = asset_.primitiveCount();
    params.sceneLodLevelCount = asset_.lodLevelCount();
    params.scenePageCount = asset_.pageCount();
    params.selectedLodLevel = frame.enableGpuLodSelection
        ? kMeshletStreamNoDebugLODOverride
        : frame.selectedLodLevel;
    params.rayClasPageTableBuffer = clusterRtxEnabled_ && clasPageTableHandle_.valid()
        ? clasPageTableHandle_.shaderIndex() : UINT32_MAX;
    const float displayPixelError = std::clamp(finiteOr(frame.lodPixelError, 1.5f), 0.05f, 16.0f) *
        std::exp2(std::clamp(finiteOr(frame.lodBias, 0.0f), -4.0f, 4.0f));
    params.lodPixelError = meshletLodRenderPixelThreshold(displayPixelError, height, frame.displayHeight);
    params.rtOffscreenErrorScale = std::clamp(finiteOr(frame.rtOffscreenErrorScale, 2.0f), 1.0f, 16.0f);
    params.rtLodHysteresis = std::clamp(finiteOr(frame.rtLodHysteresis, 0.2f), 0.0f, 0.9f);
    params.rtLodFlags = clusterRtxEnabled_ ? 1u | (frame.preserveRasterLod ? 2u : 0u) : 0u;
    if (clusterRtxEnabled_ && previousFrameParamsValid_ &&
        (rtLodDisplayPixelError_ != displayPixelError ||
         previousFrameParams_.rtOffscreenErrorScale != params.rtOffscreenErrorScale ||
         previousFrameParams_.rtLodHysteresis != params.rtLodHysteresis ||
         previousFrameParams_.rtLodFlags != params.rtLodFlags ||
         ((previousFrameParams_.flags ^ params.flags) & kMeshletStreamParamEnableGpuLodSelection) != 0u ||
         previousFrameParams_.selectedLodLevel != params.selectedLodLevel)) {
        ++rtLodPolicyRevision_;
        if (rtLodPolicyRevision_ == 0) { rtLodPolicyRevision_ = 1; lodHistoryState_->invalidate(); }
    }
    rtLodDisplayPixelError_ = displayPixelError;
    params.rtLodPolicyRevision = rtLodPolicyRevision_;
    params.rtLodFrameToken = lodHistoryState_->frameToken;
    params.lodTopologyBuffer = lodTopologyHandle_.shaderIndex();
    params.lodStateBuffer = lodStateHandle_.shaderIndex();
    const uint64_t threshold = uint64_t(distributedDemandMinGroups_) +
        (currentFrameDistributedDemand_ ? 0u : distributedDemandMinGroups_ / 8u);
    currentFrameDistributedDemand_ = distributedPageDemand_ &&
        (distributedDemandMinGroups_ == 0 || recentDemandGroupTests_ == UINT32_MAX || recentDemandGroupTests_ >= threshold);
    params.demandBuffer = currentFrameDistributedDemand_ ? demandHandle_.shaderIndex() : UINT32_MAX;
    params.demandStatsBuffer = distributedPageDemand_ || lodTransitionTelemetry_ ? demandHandle_.shaderIndex() : UINT32_MAX;
    params.demandTaskOffset = demandTaskOffset_;
    params.demandInstanceOffsetsOffset = demandInstanceOffsetsOffset_;
    if (currentFrameDistributedDemand_) { params.flags |= kMeshletStreamParamSplitFrontier; }
    if (currentFrameDistributedDemand_ && frame.terminalMaskDiagnostics) {
        params.flags |= kMeshletStreamParamEnableTerminalMaskDiagnostics;
    }
    currentFrameFrontierWave32_ = activeBuildPass_->supportsFrontier32();
    params.lodInstanceOffsetsOffset = lodInstanceOffsetsOffset_;
    params.sceneGroupCount = asset_.groupCount();
    params.maxPrimitiveGroupCount = maxPrimitiveGroupCount_;
    params.sceneNodeCount = asset_.nodeCount();
    params.traversalWorkerCount = traversalWorkerCount_;
    params.traversalWorkCapacity = traversalWorkCapacity_;
    params.blasClusterReferenceCapacity = blasClusterReferenceCapacity_;
    params.maxBlasClustersPerBuild = maxBlasClustersPerBuild_;
    const uint64_t blasStorageAddress = blasStorageBuffer_ ? blasStorageBuffer_->deviceAddress() : 0u;
    params.blasStorageAddressLow = static_cast<uint32_t>(blasStorageAddress);
    params.blasStorageAddressHigh = static_cast<uint32_t>(blasStorageAddress >> 32u);
    params.rtRepresentationBuffer = rtRepresentationHandle_.shaderIndex();
    params.rtRepresentationGroupBuffer = rtRepresentationGroupHandle_.shaderIndex();
    params.rtRepresentationHeaderBuffer = rtRepresentationHeaderHandle_.shaderIndex();
    params.rtRepresentationStateBuffer = rtRepresentationStateHandle_.shaderIndex();
    params.rtRepresentationMetadataBuffer = rtRepresentationMetadataHandle_.shaderIndex();
    params.rtRepresentationCacheBuffer = rtRepresentationCacheHandle_.shaderIndex();
    params.rtRepresentationCount = rtRepresentationCount_;
    params.rtRepresentationGroupCapacity = rtRepresentationGroupCapacity_;
    params.gpuSceneInstanceBufferIndexPlusOne = gpuSceneInstanceHandle_.valid() ? gpuSceneInstanceHandle_.shaderIndex() + 1u : 0u;
    const auto& renderCamera = frame.useSeparateRenderCamera ? frame.renderCamera : frame.camera;
    params.render.eye[0] = finiteOr(renderCamera.eye.x, 0.0f);
    params.render.eye[1] = finiteOr(renderCamera.eye.y, 0.0f);
    params.render.eye[2] = finiteOr(renderCamera.eye.z, 0.0f);
    params.render.eye[3] = finiteOr(frame.jitterX, 0.0f);
    params.render.center[0] = finiteOr(renderCamera.center.x, 0.0f);
    params.render.center[1] = finiteOr(renderCamera.center.y, 0.0f);
    params.render.center[2] = finiteOr(renderCamera.center.z, 0.0f);
    params.render.center[3] = finiteOr(frame.jitterY, 0.0f);
    params.render.upProjection[0] = finiteOr(renderCamera.up.x, 0.0f);
    params.render.upProjection[1] = finiteOr(renderCamera.up.y, 1.0f);
    params.render.upProjection[2] = finiteOr(renderCamera.up.z, 0.0f);
    params.render.upProjection[3] = renderCamera.orthographic ? 1.0f : 0.0f;
    std::copy_n(params.culling.viewport, 4, params.render.viewport);
    params.render.viewport[3] = finiteOr(renderCamera.fovDegrees, 60.0f) * 0.017453292519943295f;
    params.render.clipOrtho[0] = finiteOr(renderCamera.znear, 0.1f);
    params.render.clipOrtho[1] = finiteOr(renderCamera.zfar, 1000.0f);
    params.render.clipOrtho[2] = std::max(finiteOr(renderCamera.orthoHeight, 10.0f), 0.0001f);
    params.render.clipOrtho[3] = 1.0f;
    const MeshletStreamGPUParams& previous = previousFrameParamsValid_
        ? previousFrameParams_
        : params;
    params.previous = previous.culling;
    params.previousLodPixelError = previous.lodPixelError;
    const bool moved = !previousFrameParamsValid_ ||
        std::memcmp(&params.culling, &previous.culling, sizeof(params.culling)) != 0;
    const uint64_t now = meshletStreamTimeMicroseconds();
    const double deltaSeconds = previousPrefetchTime_ != 0 && now >= previousPrefetchTime_
        ? double(now - previousPrefetchTime_) * 1e-6 : 0;
    previousPrefetchTime_ = now;
    MeshletStreamPrefetchConfig forecastConfig;
    const double sceneRadius = std::max(double(finiteOr(drawBounds_.radius(), 1.f)), 0.001);
    forecastConfig.maxTranslationDistance = sceneRadius * 0.02;
    forecastConfig.teleportDistance = sceneRadius * 0.1;
    const MeshletStreamPrefetchCamera forecastCamera{
        .eye = {params.culling.eye[0], params.culling.eye[1], params.culling.eye[2]},
        .center = {params.culling.center[0], params.culling.center[1], params.culling.center[2]},
        .up = {params.culling.upProjection[0], params.culling.upProjection[1], params.culling.upProjection[2]},
        .fovDegrees = finiteOr(frame.camera.fovDegrees, 60.f),
        .orthoHeight = params.culling.clipOrtho[2], .orthographic = frame.camera.orthographic};
    prefetchForecast_ = prefetchPredictor_.update(forecastCamera, deltaSeconds,
        residency_.recentDemandLatency(now), !frame.enableGpuLodSelection, forecastConfig);
    currentFramePrefetch_ = prefetchPages_ && frame.enableGpuLodSelection && residency_.availablePrefetchRequests() != 0 &&
        (moved || recentGpuRequestCount_ != 0) &&
        residency_.canPrefetchPage(maxDevicePageBytes_);
    params.prefetchParams[0] = 1.0625f;
    params.prefetchParams[1] = .95f;
    params.prefetchParams[2] = currentFramePrefetch_ ? 1.f : 0.f;
    params.prefetchParams[3] = predictivePrefetch_ && prefetchForecast_.active ? 1.f : 0.f;
    std::copy_n(prefetchForecast_.camera.eye.data(), 3u, params.prefetchEye);
    std::copy_n(prefetchForecast_.camera.center.data(), 3u, params.prefetchCenter);
    std::copy_n(prefetchForecast_.camera.up.data(), 3u, params.prefetchUp);
    if (lodTransitionTelemetry_ && !frame.freezeRasterSnapshot) {
        params.flags |= kMeshletStreamParamEnableLodTransitionTelemetry;
    }
    Result<> result = updateHostBuffer(*paramsBuffer_, &params, sizeof(params));
    if (result && fallbackViewConstantsBuffer_ != nullptr) {
        ViewConstants fallbackView;
        fallbackView.current = params.render;
        fallbackView.current.eye[3] = 0.0f;
        fallbackView.current.center[3] = 0.0f;
        fallbackView.jitter[0] = params.render.eye[3];
        fallbackView.jitter[1] = params.render.center[3];
        fallbackView.frame[0] = params.frameIndex;
        fallbackView.frame[2] = (params.render.eye[3] != 0.0f || params.render.center[3] != 0.0f) ? 1u : 0u;
        fallbackView.previous = fallbackView.current;
        populateViewConstantsBases(fallbackView);
        result = updateHostBuffer(*fallbackViewConstantsBuffer_, &fallbackView, sizeof(fallbackView));
    }
    if (result) {
        previousFrameParams_ = params;
        previousFrameParamsValid_ = true;
    }
    return result;
}

PipelineStageBits MeshletStreamRuntime::streamShaderStages() const
{
    PipelineStageBits stages = PipelineStageBits::ComputeShader |
        PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader;
    if (clusterRtxEnabled_ && device_ != nullptr && device_->capabilities().rayTracingPipeline) {
        stages = stages | PipelineStageBits::RayTracingShader;
    }
    return stages;
}

Result<> MeshletStreamRuntime::dispatchTraversal(
    CommandBuffer& commandBuffer,
    uint32_t threadCount,
    uint32_t traversalPhase,
    SyncScope trailingConsumer)
{
    if (traversalPass_ == nullptr || registry_ == nullptr || !traversalPass_->ready()) {
        return makeError(Error::InvalidArgument);
    }
    MeshletStreamUserPush push = userPush();
    push.traversalPhase = traversalPhase;
    push.activeBuildPhase = threadCount;
    return traversalPass_->dispatch(
        commandBuffer,
        *registry_->heap(),
        push,
        threadCount,
        *pageTableBuffer_,
        pageTableState_,
        *requestBuffer_,
        requestBufferState_,
        streamShaderStages(),
        trailingConsumer);
}

Result<> MeshletStreamRuntime::buildActiveTable(CommandBuffer& commandBuffer, const TraversalCheckpoint& checkpoint)
{
    if (activeBuildPass_ == nullptr || registry_ == nullptr || !activeBuildPass_->ready()) {
        return makeError(Error::InvalidArgument);
    }

    MeshletStreamUserPush push = userPush();
    // The diagnostic observation packs a 26-bit frame tag. Reset at its wrap,
    // once per 67 million frames, so an old unvisited group cannot alias history.
    const bool initializeState = !lodHistoryState_->initialized ||
        (lodTransitionTelemetry_ && (frameIndex_ & 0x03ffffffu) == 0u);
    const PipelineStageBits priorShaderStages = streamShaderStages();
    const auto transitionMutableBuffers = [&](PipelineStageBits nextComputeStages) {
        std::array<BufferTransitionRef, 9> entries{{
            {activeGroupBuffer_.get(), &activeGroupBufferState_},
            {activeHeaderBuffer_.get(), &activeHeaderBufferState_},
            {pageTableBuffer_.get(), &pageTableState_},
            {requestBuffer_.get(), &requestBufferState_},
            {drawIndirectBuffer_.get(), &drawIndirectBufferState_},
            {traversalHeaderBuffer_.get(), &traversalHeaderBufferState_},
            {traversalWorkBuffer_.get(), &traversalWorkBufferState_},
            {lodStateBuffer_.get(), &lodStateBufferState_, true},
            {(distributedPageDemand_ || lodTransitionTelemetry_) ? demandBuffer_.get() : nullptr, &demandBufferState_, true},
        }};
        return transitionBuffers(commandBuffer, entries, ResourceState::General, false, nextComputeStages, priorShaderStages);
    };
    if (auto commandResult = transitionMutableBuffers(PipelineStageBits::ComputeShader); !commandResult) { return commandResult; }
    bool dispatchedPhase = false;
    const auto dispatchPhase = [&](uint32_t phase, uint32_t threadCount) {
        if (dispatchedPhase) {
            if (auto commandResult = recordMemoryBarrier(commandBuffer,
                {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite});
                !commandResult) { return commandResult; }
        }
        push.activeBuildPhase = phase;
        Result<> result = activeBuildPass_->dispatch(
            commandBuffer, *registry_->heap(), push, threadCount,
            *activeGroupBuffer_, activeGroupBufferState_,
            *activeHeaderBuffer_, activeHeaderBufferState_,
            *pageTableBuffer_, pageTableState_, *requestBuffer_, requestBufferState_,
            *drawIndirectBuffer_, drawIndirectBufferState_,
            *traversalHeaderBuffer_, traversalHeaderBufferState_,
            *traversalWorkBuffer_, traversalWorkBufferState_, currentFrameFrontierWave32_, false);
        if (result) { dispatchedPhase = true; }
        return result;
    };
    if (initializeState) {
        // Recording changes resource state immediately, but only GPU submission
        // makes its contents initialized. Retry the clear after cancellation.
        const uint64_t generation = lodHistoryState_->beginInitialization();
        auto transaction = std::make_shared<SubmissionTransaction>(
            [state = lodHistoryState_, generation] { state->finishInitialization(generation, true); },
            [state = lodHistoryState_, generation] { state->finishInitialization(generation, false); });
        if (auto added = commandBuffer.addSubmissionTransaction(transaction); !added) { return added; }
        // Device allocations have undefined contents. Initialize once before
        // sparse clearing; subsequent frames touch only formerly active IDs.
        const Result<> result = dispatchPhase(kMeshletStreamActiveBuildInitializeLODStatePhase,
            static_cast<uint32_t>(lodStateBuffer_->desc().size / sizeof(uint32_t)));
        if (!result) { return result; }
    }
    const uint32_t resetThreads = screenSpacePagePriority_ ? std::max(asset_.pageCount(), 1u) : 1u;
    auto result = dispatchPhase(kMeshletStreamActiveBuildResetPhase, resetThreads);
    if (!result) { return result; }
    if (checkpoint) { checkpoint("AfterStreamPriorityClear"); }
    if (currentFrameDistributedDemand_) {
        result = dispatchPhase(kMeshletStreamActiveBuildDemandResetPhase,
            static_cast<uint32_t>(demandBuffer_->desc().size / sizeof(uint32_t)));
        if (!result) { return result; }
        result = dispatchPhase(kMeshletStreamActiveBuildClearPhase, asset_.instanceCount());
        if (!result) { return result; }
    }
    if (checkpoint) { checkpoint("AfterStreamStateClear"); }
    if (currentFrameDistributedDemand_) {
        result = dispatchPhase(kMeshletStreamActiveBuildDemandPhase, traversalWorkerCount_);
        if (!result) { return result; }
    }
    if (checkpoint) { checkpoint("AfterStreamDemand"); }
    // Prefix budgets complete per-instance cuts and publishes drawIndirect before
    // Emit writes activeGroups; no separate Finalize dispatch is needed.
    for (uint32_t phase : {kMeshletStreamActiveBuildFrontierPhase, kMeshletStreamActiveBuildMaskPhase,
             kMeshletStreamActiveBuildPrefixPhase, kMeshletStreamActiveBuildEmitPhase}) {
        const bool perInstance = phase == kMeshletStreamActiveBuildFrontierPhase ||
            phase == kMeshletStreamActiveBuildMaskPhase || phase == kMeshletStreamActiveBuildEmitPhase;
        // Keep the original combined frontier for ordered demand and capacity
        // fallback; splitting its clear/mask without distributed work adds cost.
        if (phase != kMeshletStreamActiveBuildMaskPhase || currentFrameDistributedDemand_) {
            result = dispatchPhase(phase, perInstance ? asset_.instanceCount() : 1u);
            if (!result) { return result; }
        }
        if (checkpoint) {
            if (phase == kMeshletStreamActiveBuildFrontierPhase) { checkpoint("AfterStreamFrontier"); }
            if (phase == kMeshletStreamActiveBuildMaskPhase) { checkpoint("AfterStreamMask"); }
            if (phase == kMeshletStreamActiveBuildPrefixPhase) { checkpoint("AfterStreamPrefix"); }
            if (phase == kMeshletStreamActiveBuildEmitPhase) { checkpoint("AfterStreamEmit"); }
        }
    }
    if (currentFramePrefetch_) {
        const auto result = dispatchPhase(kMeshletStreamActiveBuildPrefetchPhase, asset_.instanceCount());
        if (!result) { return result; }
    }
    if (dispatchedPhase) {
        if (auto commandResult = recordMemoryBarrier(commandBuffer,
            {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            {priorShaderStages | PipelineStageBits::DrawIndirect,
             AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::IndirectRead});
            !commandResult) { return commandResult; }
    }
    if (checkpoint) { checkpoint("AfterStreamPrefetch"); }
    return {};
}

Result<> MeshletStreamRuntime::dispatchBlasPhase(CommandBuffer& commandBuffer, uint32_t phase,
    uint32_t threadCount, bool publicationWrapped, uint32_t sortParameters)
{
    MeshletStreamUserPush push = userPush();
    push.activeBuildPhase = phase;
    push.traversalPhase = (*blasCacheInitialized_ ? 0u : 1u) | (publicationWrapped ? 2u : 0u);
    if (phase == 36u || phase == 37u) { push.traversalPhase = sortParameters; }
    const auto transitionRT = [&](bool force) -> Result<> {
        for (auto [buffer, state] : {
                 std::pair{rtRepresentationBuffer_.get(), &rtRepresentationBufferState_},
                 std::pair{rtRepresentationGroupBuffer_.get(), &rtRepresentationGroupBufferState_},
                 std::pair{rtRepresentationHeaderBuffer_.get(), &rtRepresentationHeaderBufferState_},
                 std::pair{rtRepresentationStateBuffer_.get(), &rtRepresentationStateBufferState_},
                 std::pair{rtRepresentationCacheBuffer_.get(), &rtRepresentationCacheBufferState_}}) {
            if (auto result = transitionBuffer(commandBuffer, *buffer, *state, ResourceState::General, force); !result) {
                return result;
            }
        }
        return {};
    };
    if (auto result = transitionRT(false); !result) { return result; }
    auto result = blasInputPass_->dispatch(
        commandBuffer,
        *registry_->heap(),
        push,
        threadCount,
        *activeGroupBuffer_,
        activeGroupBufferState_,
        *activeHeaderBuffer_,
        activeHeaderBufferState_,
        *blasHeaderBuffer_,
        blasHeaderBufferState_,
        *instanceBlasBuffer_,
        instanceBlasBufferState_,
        *blasBuildInfoBuffer_,
        blasBuildInfoBufferState_,
        *blasClusterReferenceBuffer_,
        blasClusterReferenceBufferState_,
        phase == 22u || phase == 25u || phase == 27u);
    if (result) { result = transitionRT(true); }
    return result;
}

Result<> MeshletStreamRuntime::buildBlasInputs(CommandBuffer& commandBuffer, const TraversalCheckpoint& checkpoint)
{
    if (blasInputPass_ == nullptr ||
        !blasInputPass_->ready() ||
        registry_ == nullptr ||
        clasPool_ == nullptr ||
        blasHeaderBuffer_ == nullptr ||
        instanceBlasBuffer_ == nullptr ||
        blasBuildInfoBuffer_ == nullptr ||
        blasClusterReferenceBuffer_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }

    // A 32-bit page-generation wrap rebuilds physical references, while keeping
    // the prior semantic cut. Commit the epoch only when the recording is accepted.
    const auto publicationEpoch = static_cast<uint32_t>(clasPool_->publicationRevision() >> 32u);
    const bool publicationWrapped = publicationEpoch != *blasPublicationEpoch_;
    commandBuffer.hostWriteBarrier();
    if (auto r = transitionBuffer(commandBuffer, *blasAddressBuffer_, blasAddressBufferState_, ResourceState::General, true); !r) { return r; }

    const auto dispatchPhase = [this, &commandBuffer, publicationWrapped](uint32_t phase, uint32_t threadCount) {
        return dispatchBlasPhase(commandBuffer, phase, threadCount, publicationWrapped);
    };

    // These cuts own BLAS allocation and history independently of raster groups.
    // All writes stay on the existing ordered traversal/build submission. The
    // downstream TLAS fork is joined before ray consumers, and the next frame's
    // AS build waits for prior AS reads before reusing this arena. Page/CLAS
    // generations are checked before publication; retired allocations retain
    // the existing queued-frame grace period for in-flight ray consumers.
    {
        if (checkpoint) { checkpoint("BeforeRTRepresentationClassify"); }
        auto result = dispatchPhase(20u, std::max({asset_.instanceCount(), asset_.primitiveCount(), asset_.lodLevelCount(), 1u}));
        if (result) { result = dispatchPhase(21u, asset_.instanceCount()); }
        if (result) { result = dispatchPhase(28u, maxActiveGroups_); }
        if (result) { result = dispatchPhase(29u, asset_.instanceCount()); }
        if (result) { result = dispatchPhase(22u, asset_.primitiveCount()); }
        if (result) { result = dispatchPhase(23u, asset_.instanceCount()); }
        if (result) {
            result = dispatchPhase(41u, rtRepresentationCount_);
            if (result) { result = dispatchPhase(35u, rtRepresentationCount_); }
            uint32_t parity = 0u;
            for (uint32_t width = 6u; result && (uint64_t(1) << width) < rtRepresentationCount_; ++width) {
                result = dispatchBlasPhase(commandBuffer, 36u, rtRepresentationCount_, publicationWrapped,
                    width | (parity << 8u));
                parity ^= 1u;
            }
            if (result) { result = dispatchBlasPhase(commandBuffer, 37u, rtRepresentationCount_, publicationWrapped, parity << 8u); }
        }
        if (!result) { return result; }
        if (checkpoint) { checkpoint("BeforeRTRepresentationCut"); }
        result = dispatchPhase(25u, asset_.primitiveCount());
        if (result) { result = dispatchPhase(31u, asset_.primitiveCount()); }
        if (result) { result = dispatchPhase(26u, 1u); }
        if (checkpoint) { checkpoint("BeforeRTCutAdmission"); }
        if (result) {
            result = dispatchPhase(38u, rtRepresentationCount_);
            if (result) { result = dispatchPhase(39u, 1u); }
            if (result) { result = dispatchPhase(40u, rtRepresentationCount_); }
        }
        if (checkpoint) { checkpoint("BeforeRTCutCacheSelection"); }
        if (result) { result = dispatchPhase(32u, asset_.primitiveCount()); }
        if (result) { result = dispatchPhase(33u, 1u); }
        if (result) { result = dispatchPhase(34u, asset_.primitiveCount()); }
        if (checkpoint) { checkpoint("BeforeRTCutPublish"); }
        if (result) { result = dispatchPhase(27u, asset_.primitiveCount()); }
        if (!result) { return result; }
    }
    const uint32_t allocationCount = rtRepresentationCount_;
    const uint32_t groupCapacity = rtRepresentationGroupCapacity_;
    if (checkpoint) { checkpoint("BeforeBlasReset"); }
    Result<> result = dispatchPhase(
        kMeshletStreamBLASInputResetPhase,
        std::max(allocationCount, 1u));
    if (!result) {
        return result;
    }
    result = dispatchPhase(5u, std::max(allocationCount, 1u));
    if (!result) { return result; }
    // Only an accepted recording initializes the GPU cache. Cancelling a later
    // frame leaves its previous cut and semantic history intact on the GPU.
    result = commandBuffer.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
        [valid = blasCacheInitialized_, epoch = blasPublicationEpoch_, publicationEpoch] {
            *valid = true;
            *epoch = publicationEpoch;
        }, nullptr));
    if (!result) { return result; }
    if (checkpoint) { checkpoint("BeforeBlasCount"); }
    result = dispatchPhase(kMeshletStreamBLASInputCountPhase, groupCapacity);
    if (!result) {
        return result;
    }
    // Count current per-instance ranges before comparing against the previous
    // compact cut. Changes in other instances' offsets do not invalidate reuse.
    if (checkpoint) { checkpoint("BeforeBlasCompare"); }
    result = dispatchPhase(4u, groupCapacity);
    if (!result) { return result; }
    if (checkpoint) { checkpoint("BeforeBlasPrefix"); }
    result = dispatchPhase(kMeshletStreamBLASInputPrefixPhase, std::max(allocationCount, 1u));
    if (!result) { return result; }
    result = dispatchPhase(kMeshletStreamBLASInputBlockPrefixPhase, 1u);
    if (!result) { return result; }
    if (checkpoint) { checkpoint("BeforeBlasSetup"); }
    result = dispatchPhase(
        kMeshletStreamBLASInputSetupPhase,
        std::max(allocationCount, 1u));
    if (!result) {
        return result;
    }
    if (checkpoint) { checkpoint("BeforeBlasAllocate"); }
    result = gpuBlasAllocator_->initializeOnGPU(commandBuffer, *registry_->heap());
    if (!result) { return result; }
    result = gpuBlasAllocator_->dispatch(commandBuffer, *registry_->heap(), 5u);
    if (result) { result = gpuBlasAllocator_->dispatch(commandBuffer, *registry_->heap(), 1u); }
    if (result) { result = gpuBlasAllocator_->dispatch(commandBuffer, *registry_->heap(), 6u); }
    if (!result) { return result; }
    for (Buffer* buffer : {blasHeaderBuffer_.get(), blasBuildInfoBuffer_.get(), rtRepresentationBuffer_.get()}) {
        if (auto barrier = gpuBlasAllocator_->barrier(commandBuffer, *buffer); !barrier) { return barrier; }
    }
    if (checkpoint) { checkpoint("BeforeBlasInsert"); }
    result = dispatchPhase(kMeshletStreamBLASInputInsertPhase, groupCapacity);
    if (!result) { return result; }
    return {};
}

Result<> MeshletStreamRuntime::cmdBuildBlas(CommandBuffer& commandBuffer, const TraversalCheckpoint& checkpoint)
{
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    if (clasPool_ == nullptr ||
        blasBuildCapacity_ == 0 ||
        maxBlasClustersPerBuild_ == 0 ||
        blasClusterReferenceCapacity_ == 0 ||
        blasHeaderBuffer_ == nullptr ||
        blasBuildInfoBuffer_ == nullptr ||
        blasStorageBuffer_ == nullptr ||
        blasScratchBuffer_ == nullptr ||
        blasAddressBuffer_ == nullptr ||
        blasSizeBuffer_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    auto infos = blasBuildInfoBuffer_->slice();
    if (!infos) { return makeError(infos.error()); }
    auto count = blasHeaderBuffer_->slice({offsetof(MeshletStreamGPUBLASHeader, blasBuildCount), sizeof(uint32_t)});
    if (!count) { return makeError(count.error()); }
    auto storage = gpuBlasAllocator_->staging->slice();
    if (!storage) { return makeError(storage.error()); }
    auto addresses = blasAddressBuffer_->slice();
    if (!addresses) { return makeError(addresses.error()); }
    auto sizes = blasSizeBuffer_->slice();
    if (!sizes) { return makeError(sizes.error()); }
    auto scratch = blasScratchBuffer_->slice();
    if (!scratch) { return makeError(scratch.error()); }
    auto result = commandBuffer.buildClusterAccelerationStructureBottomLevels(
        ClusterAccelerationStructureBottomLevelBuildDesc{
            .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
            .destinationMode = ClusterAccelerationStructureDestinationMode::Implicit,
            .maxClusterCountPerAccelerationStructure = maxBlasClustersPerBuild_,
            .maxTotalClusterCount = blasClusterReferenceCapacity_,
            .maxAccelerationStructureCount = blasBuildCapacity_,
            .buildInfoBuffer = *infos,
            .buildInfoStride = sizeof(MeshletStreamGPUBLASBuildInfo),
            .buildInfoCountBuffer = *count,
            .destinationStorageBuffer = *storage,
            .destinationAddressBuffer = *addresses,
            .destinationSizeBuffer = *sizes,
            .scratchBuffer = *scratch,
        });
    if (!result) { return result; }
    for (Buffer* buffer : {blasSizeBuffer_.get(), blasAddressBuffer_.get()}) {
        if (auto barrier = gpuBlasAllocator_->barrier(commandBuffer, *buffer); !barrier) { return barrier; }
    }
    if (checkpoint) { checkpoint("BeforeBlasGPUAllocate"); }
    result = gpuBlasAllocator_->dispatch(commandBuffer, *registry_->heap(), 2u);
    if (checkpoint) { checkpoint("BeforeBlasMove"); }
    if (result) { result = gpuBlasAllocator_->move(commandBuffer, *blasStorageBuffer_, 0u); }
    if (result && gpuBlasAllocator_->relocateBudget != 0u) {
        result = gpuBlasAllocator_->move(commandBuffer, *blasStorageBuffer_, 1u, true);
    }
    if (result) { result = gpuBlasAllocator_->dispatch(commandBuffer, *registry_->heap(), 8u); }
    if (result && gpuBlasAllocator_->relocateBudget != 0u) {
        result = gpuBlasAllocator_->move(commandBuffer, *blasStorageBuffer_, 1u);
    }
    if (checkpoint) { checkpoint("BeforeBlasPublish"); }
    if (result) { result = gpuBlasAllocator_->dispatch(commandBuffer, *registry_->heap(), 3u); }
    if (!result) { return result; }
    for (Buffer* buffer : {blasHeaderBuffer_.get(), rtRepresentationBuffer_.get()}) {
        if (auto barrier = gpuBlasAllocator_->barrier(commandBuffer, *buffer); !barrier) { return barrier; }
    }
    const uint32_t owners = rtRepresentationCount_;
    const uint32_t groups = rtRepresentationGroupCapacity_;
    result = dispatchBlasPhase(commandBuffer, 11u, std::max(groups, owners));
    if (result) {
        result = dispatchBlasPhase(commandBuffer, 24u, asset_.instanceCount());
    }
    return result;
}

Result<> MeshletStreamRuntime::cmdBuildFallbackBlas(CommandBuffer& commandBuffer)
{
    if (gpuFallbackPass_) { return gpuFallbackPass_->record(*this, commandBuffer); }
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    if (clasPool_ == nullptr ||
        fallbackBlasStorageBuffer_ == nullptr ||
        fallbackBlasScratchBuffer_ == nullptr ||
        fallbackBlasReferenceBuffer_ == nullptr ||
        fallbackBlasBuildInfoBuffer_ == nullptr ||
        fallbackBlasDestinationBuffer_ == nullptr ||
        fallbackBlasAddressBuffer_ == nullptr ||
        fallbackBlasPrimitives_.empty()) {
        return makeError(Error::InvalidArgument);
    }

    std::vector<uint32_t> readyFallbackIndices;
    for (uint32_t fallbackIndex = 0;
         fallbackIndex < fallbackBlasPrimitives_.size();
         ++fallbackIndex) {
        const FallbackBLASPrimitive& fallback = fallbackBlasPrimitives_[fallbackIndex];
        if (fallback.recorded()) {
            continue;
        }
        const uint32_t primitiveIndex = fallback.primitiveIndex;
        bool ready = true;
        for (uint32_t groupIndex : asset_.primitiveTerminalGroups(primitiveIndex)) {
            if (!clasPool_->pageHasClas(asset_.groups()[groupIndex].pageIndex)) {
                ready = false;
                break;
            }
        }
        if (ready) {
            readyFallbackIndices.push_back(fallbackIndex);
        }
    }
    if (readyFallbackIndices.empty()) {
        return {};
    }

    auto* referenceData = static_cast<uint64_t*>(fallbackBlasReferenceBuffer_->map());
    auto* addressData = static_cast<uint64_t*>(fallbackBlasAddressBuffer_->map());
    if (referenceData == nullptr || addressData == nullptr) {
        if (referenceData != nullptr) {
            fallbackBlasReferenceBuffer_->unmap();
        }
        if (addressData != nullptr) {
            fallbackBlasAddressBuffer_->unmap();
        }
        return makeError(Error::Failure);
    }

    const uint64_t fallbackStorageAddress =
        fallbackBlasStorageBuffer_->deviceAddress();
    for (uint32_t fallbackIndex : readyFallbackIndices) {
        const FallbackBLASPrimitive& fallback = fallbackBlasPrimitives_[fallbackIndex];
        const uint32_t primitiveIndex = fallback.primitiveIndex;
        const uint64_t referenceOffset = fallback.referenceOffset;
        uint64_t writeOffset = referenceOffset;
        for (uint32_t groupIndex : asset_.primitiveTerminalGroups(primitiveIndex)) {
            const uint32_t pageIndex = asset_.groups()[groupIndex].pageIndex;
            const uint32_t clusterCount = asset_.pages()[pageIndex].clusterCount;
            for (uint32_t clusterIndex = 0; clusterIndex < clusterCount; ++clusterIndex) {
                referenceData[writeOffset++] = clasPool_->clusterAddress(pageIndex, clusterIndex);
            }
        }
        if (writeOffset - referenceOffset != fallback.referenceCount) {
            fallbackBlasReferenceBuffer_->unmap();
            fallbackBlasAddressBuffer_->unmap();
            return makeError(Error::Failure);
        }
        addressData[primitiveIndex] =
            fallbackStorageAddress + fallback.storageOffset;
        fallbackBlasReferenceBuffer_->flush({referenceOffset * sizeof(uint64_t), static_cast<uint64_t>(fallback.referenceCount) * sizeof(uint64_t)});
        fallbackBlasAddressBuffer_->flush({static_cast<uint64_t>(primitiveIndex) * sizeof(uint64_t), sizeof(uint64_t)});
    }
    fallbackBlasReferenceBuffer_->unmap();
    fallbackBlasAddressBuffer_->unmap();

    if (fallbackBlasBuildInfoBuffer_->deviceAddress() == 0 ||
        fallbackBlasDestinationBuffer_->deviceAddress() == 0 ||
        fallbackStorageAddress == 0 ||
        fallbackBlasScratchBuffer_->deviceAddress() == 0) {
        return makeError(Error::InvalidArgument);
    }

    auto publication = std::make_shared<SubmissionTransaction>(
        [cache = sceneReadinessCache_] { cache->valid = false; },
        [cache = sceneReadinessCache_] { cache->valid = false; cache->value.ready = false; });
    const auto tracked = commandBuffer.addSubmissionTransaction(publication);
    if (!tracked) { return tracked; }
    sceneReadinessCache_->valid = false;
    for (uint32_t fallbackIndex : readyFallbackIndices) {
        FallbackBLASPrimitive& fallback = fallbackBlasPrimitives_[fallbackIndex];
        const uint32_t clusterCount = fallback.referenceCount;
        auto infos = fallbackBlasBuildInfoBuffer_->slice({uint64_t(fallbackIndex) * sizeof(MeshletStreamGPUBLASBuildInfo), sizeof(MeshletStreamGPUBLASBuildInfo)});
        auto destinations = fallbackBlasDestinationBuffer_->slice({uint64_t(fallbackIndex) * sizeof(uint64_t), sizeof(uint64_t)});
        auto scratch = fallbackBlasScratchBuffer_->slice();
        if (!infos || !destinations || !scratch) { return makeError(Error::InvalidArgument); }
        const Result<> result = commandBuffer.buildClusterAccelerationStructureBottomLevels(
            ClusterAccelerationStructureBottomLevelBuildDesc{
                .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                .destinationMode = ClusterAccelerationStructureDestinationMode::Explicit,
                .maxClusterCountPerAccelerationStructure = clusterCount,
                .maxTotalClusterCount = clusterCount,
                .maxAccelerationStructureCount = 1,
                .buildInfoBuffer = *infos,
                .buildInfoStride = sizeof(MeshletStreamGPUBLASBuildInfo),
                .destinationAddressBuffer = *destinations,
                .scratchBuffer = *scratch,
            });
        if (!result) {
            return result;
        }
        fallback.built = true;
        fallback.buildTransaction = publication;
    }
    return {};
}

Result<> MeshletStreamRuntime::buildTlasInstances(CommandBuffer& commandBuffer)
{
    if (tlasInputPass_ == nullptr ||
        !tlasInputPass_->ready() ||
        registry_ == nullptr ||
        instanceBlasBuffer_ == nullptr ||
        tlasInstanceBuffer_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    commandBuffer.hostWriteBarrier();
    return tlasInputPass_->dispatch(
        commandBuffer,
        *registry_->heap(),
        userPush(),
        asset_.instanceCount(),
        *instanceBlasBuffer_,
        instanceBlasBufferState_,
        *tlasInstanceBuffer_,
        tlasInstanceBufferState_);
}

Result<> MeshletStreamRuntime::cmdBuildTlas(CommandBuffer& commandBuffer)
{
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    if (tlas_ == nullptr ||
        !tlas_->valid() ||
        tlasScratchBuffer_ == nullptr ||
        tlasInstanceBuffer_ == nullptr ||
        asset_.instanceCount() == 0) {
        return makeError(Error::InvalidArgument);
    }
    auto instances = tlasInstanceBuffer_->slice();
    auto scratch = tlasScratchBuffer_->slice();
    if (!instances || !scratch) { return makeError(Error::InvalidArgument); }
    const Result<> result = commandBuffer.buildRayTracingAccelerationStructure(
        RayTracingAccelerationStructureBuildDesc{
            .destination = tlas_.get(),
            .mode = RayTracingAccelerationStructureBuildMode::Build,
            .instanceBuffer = *instances,
            .instanceCount = asset_.instanceCount(),
            .scratchBuffer = *scratch,
            .graphManagedSynchronization = true,
        });
    if (!result) {
        return result;
    }
    tlasBuilt_ = true;
    return {};
}

Result<> MeshletStreamRuntime::transitionPageBufferForTraversal(CommandBuffer& commandBuffer)
{
    if (drawTaskCount() == 0 || pageBufferState_ == ResourceState::ShaderRead) {
        return {};
    }
    const PipelineStageBits pageStages = streamShaderStages() |
        (clasPool_ != nullptr ? PipelineStageBits::AccelerationStructureBuild : PipelineStageBits::None);
    const BufferBarrierDesc barrier{
        .buffer = pageBuffer_.get(),
        .before = narrowStateScope(pageBufferState_, pageStages),
        .after = {pageStages, AccessBits::ShaderRead},
        .range = {.offset = 0, .size = pageBuffer_->desc().size},
    };
    if (auto commandResult = commandBuffer.synchronize({.buffers = {&barrier, 1}}); !commandResult) { return commandResult; }
    pageBufferState_ = ResourceState::ShaderRead;
    return {};
}

void MeshletStreamRuntime::consumeShadowPageRequests(CPUProfileRecorder* profiler)
{
    if (shadowRequestReadbacks_.empty()) { return; }
    CPUProfileScope profile(profiler, "Shadow page feedback");
    std::vector<uint32_t> pages;
    for (auto& readback : shadowRequestReadbacks_) {
        if (!readback.submission || readback.submission->cancelled() || !readback.submission->resolved() ||
            !readback.completion.isSubmitted() || !readback.completion.isComplete()) { continue; }
        readback.buffer->invalidate();
        const auto* flags = static_cast<const uint32_t*>(readback.buffer->map());
        if (!flags) {
            spdlog::error("MeshletStreamRuntime could not map completed shadow page feedback");
            continue;
        }
        for (uint32_t page = 0; page < asset_.pageCount(); ++page) {
            if (flags[page] != 0) { pages.push_back(page); }
        }
        readback.buffer->unmap();
        readback.submission.reset();
        readback.completion = {};
    }
    // Consume every completed pass, including equal frame indices. Touch the
    // union of selected pages before any missing-page admission can evict them.
    std::ranges::sort(pages);
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    if (!pages.empty()) { (void)requestShadowPages(pages); }
}

void MeshletStreamRuntime::consumeGpuRequestReadback(CPUProfileRecorder* profiler, bool allowLegacyReadback, bool consumeResidency)
{
    RequestReadback* latest = nullptr;
    for (auto& candidate : requestReadbacks_) {
        if (candidate.submission && candidate.submission->resolved() && !candidate.submission->cancelled() &&
            candidate.completion.isSubmitted() && candidate.completion.isComplete() && candidate.frame > consumedRequestFrame_ &&
            (!latest || candidate.frame > latest->frame)) { latest = &candidate; }
    }
    Buffer* readback = latest ? latest->buffer.get() :
        (allowLegacyReadback && requestReadbackValid_ ? requestReadbackBuffer_.get() : nullptr);
    if (!readback) { return; }
    CPUProfileScope profile(profiler, "Map feedback");
    readback->invalidate();
    const void* mapped = readback->map();
    if (mapped == nullptr) {
        requestReadbackValid_ = false;
        return;
    }

    if (latest) { consumedRequestFrame_ = latest->frame; }

    const auto* header = static_cast<const StreamRequestBufferHeader*>(mapped);
    if (distributedPageDemand_ || lodTransitionTelemetry_) {
        std::memcpy(recentDemandStats_.data(), static_cast<const uint8_t*>(mapped) +
            readback->desc().size - sizeof(recentDemandStats_) - sizeof(MeshletStreamGPUBLASHeader), sizeof(recentDemandStats_));
        recentDemandGroupTests_ = recentDemandStats_[18];
    }
    if (clusterRtxEnabled_) {
        std::memcpy(&recentBlasHeader_, static_cast<const uint8_t*>(mapped) +
            readback->desc().size - sizeof(MeshletStreamGPUBLASHeader), sizeof(recentBlasHeader_));
        if (gpuBlasAllocator_) {
            std::memcpy(recentBlasAllocatorState_.data(), static_cast<const uint8_t*>(mapped) +
                readback->desc().size - sizeof(recentDemandStats_) - sizeof(MeshletStreamGPUBLASHeader) -
                sizeof(recentBlasAllocatorState_), sizeof(recentBlasAllocatorState_));
        }
        // Telemetry only: replaying this delayed feedback into shadingRevision()
        // would clear PT/SHaRC a second time after the same-frame GPU invalidation.
    }
    recentGpuRequestCount_ = header->loadCounter;
    recentPrefetchGpuRequests_ = header->prefetchRequestCounter;
    recentPrefetchGpuDropped_ = header->prefetchDroppedCounter;
    const uint32_t loadCapacity = std::min(header->maxLoadRequests, maxGpuPageRequests_);
    const uint32_t unloadCapacity = std::min(header->maxUnloadRequests, maxGpuPageUnloadRequests_);
    const uint32_t loadCount = std::min(header->loadCounter, loadCapacity);
    const uint32_t unloadCount = std::min(header->unloadCounter, unloadCapacity);
    lastConsumedFeedbackFrame_ = header->frameIndex;
    lastConsumedLoadCounter_ = header->loadCounter;
    lastConsumedLoadOverflowCounter_ = header->loadOverflowCounter;
    lastConsumedUnloadComplete_ = header->unloadOverflowCounter == 0 &&
        header->invalidPageCounter == 0 &&
        header->unloadCounter <= unloadCount;
    // This header is already consumed for residency even when debug capture is off.
    debugRequestSourceFrame_ = header->frameIndex;
    debugRequestSourceKnown_ = true;
    const auto* pageIds = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(mapped) + sizeof(StreamRequestBufferHeader));
    const uint32_t* loadPageIds = pageIds;
    const uint32_t* unloadPageIds = pageIds + maxGpuPageRequests_;
    std::span<const float> loadPriorities;
    const uint32_t expectedOffset = kStreamRequestHeaderWordCount + maxGpuPageRequests_ + maxGpuPageUnloadRequests_;
    if (screenSpacePagePriority_ && header->loadPriorityOffset == expectedOffset) {
        loadPriorities = {reinterpret_cast<const float*>(mapped) + expectedOffset, loadCount};
    }
    profile.next("Consume requests");
    // Empty feedback is meaningful: every enumerated resident page was used.
    if (consumeResidency) {
        (void)residency_.consumeGpuRequests(StreamGPURequestBatch{
            .loadPageIds = std::span<const uint32_t>(loadPageIds, loadCount),
            .unloadPageIds = std::span<const uint32_t>(unloadPageIds, unloadCount),
            .loadRequestCounter = header->loadCounter,
            .unloadRequestCounter = header->unloadCounter,
            .loadOverflowCounter = header->loadOverflowCounter,
            .unloadOverflowCounter = header->unloadOverflowCounter,
            .invalidPageCounter = header->invalidPageCounter,
            .frameIndex = header->frameIndex,
            .residentDemandFeedback = true,
            .loadPriorities = loadPriorities,
            .taggedPrefetchRequests = prefetchPages_ && header->prefetchRequestLimit != 0,
        }, profiler);
    }

    profile.next("Unmap feedback");
    readback->unmap();
    requestReadbackValid_ = false;
}

void MeshletStreamRuntime::appendReplayBindings(std::vector<profiling::WorkControlReplayBinding>& bindings) const
{
    bindings.insert(bindings.end(), {
        {"pages", pageBuffer_.get(), pageHandle_.shaderIndex()},
        {"groups", activeGroupBuffer_.get(), activeGroupHandle_.shaderIndex()},
        {"header", activeHeaderBuffer_.get(), activeHeaderHandle_.shaderIndex()},
        {"pageTable", pageTableBuffer_.get(), pageTableHandle_.shaderIndex()},
        {"params", paramsBuffer_.get(), paramsHandle_.shaderIndex()},
        {"rasterBindings", rasterBindingsBuffer_.get(), rasterBindingsHandle_.shaderIndex()},
        {"fallbackViewConstants", fallbackViewConstantsBuffer_.get(), fallbackViewConstantsHandle_.shaderIndex()},
        {"instanceCandidates", rasterInstanceCandidatesBuffer_.get(), rasterInstanceCandidatesHandle_.shaderIndex()},
        {"requests", requestBuffer_.get(), UINT32_MAX},
        {"visibleRecords", visibleClusterBuffer_.get(), UINT32_MAX},
        {"lodState", lodStateBuffer_.get(), UINT32_MAX},
    });
}

void MeshletStreamRuntime::appendDebugBindings(std::vector<DebugResourceBinding>& bindings, const std::string& prefix) const
{
    if (!ready()) { return; }
    const auto add = [&](std::string name, Buffer* buffer, ResourceState state, std::string layout,
                         uint64_t offset = 0, uint64_t size = 0) {
        if (!buffer) { return; }
        bindings.push_back({.id = prefix + name, .buffer = buffer, .state = state, .offset = offset, .size = size,
            .layout = std::move(layout), .allocation = debugGeneration_,
            .metadata = {{"streamFrame", frameIndex_}, {"streamGeneration", debugGeneration_},
                {"scenePrimitiveCount", asset_.primitiveCount()}, {"sceneInstanceCount", asset_.instanceCount()},
                {"rtInstanceStateWordOffset", uint64_t(asset_.groupCount()) * 3u +
                    uint64_t(asset_.lodLevelCount()) * 4u + uint64_t(asset_.primitiveCount()) * 12u},
                {"blasStorageAddress", blasStorageBuffer_ ? blasStorageBuffer_->deviceAddress() : uint64_t{0}},
                {"validity", "Only header-defined live ranges contain records"}}});
    };
    // Counts and optional diagnostic sizes support transfer readback without
    // rebuilding the current producer for general debug capture.
    if (tessellation_) {
        add("tessellationCounts", tessellation_->statisticsBuffer(), ResourceState::General, "u32");
        bindings.back().metadata["templatePoolGeneration"] = tessellation_->templatePoolGeneration();
        bindings.back().metadata["generatedBaseClusterId"] = uint64_t(asset_.pageCount()) * METALLIC_STREAM_CLAS_CLUSTER_STRIDE;
        add("tessellationSizes", tessellation_->buildSizesBuffer(), ResourceState::General, "u32");
        add("tessellationBounds", tessellation_->templateBoundsBuffer(), ResourceState::General, "f32",
            tessellation_->templateBoundsOffset(), 24);
        if (tessellation_->buildSizesBuffer()) {
            add("tessellationLeaves", tessellation_->metadataBuffer(), ResourceState::General, "StreamCLASTessellationLeaf");
            add("tessellationVertices", tessellation_->vertexBuffer(), ResourceState::General, "StreamCLASTessellationVertex");
            add("tessellationInstanceData", instanceBuffer_.get(), ResourceState::ShaderRead, "MeshletStreamGPUInstance");
            add("tessellationTLASInstances", tlasInstanceBuffer_.get(), tlasInstanceBufferState_, "RayTracingGPUInstance");
        }
    }
    if (!debugReadbackEnabled_) { return; }
    add("requestHeader", requestBuffer_.get(), requestBufferState_, "StreamRequestBufferHeader", 0, sizeof(StreamRequestBufferHeader));
    add("loadRequests", requestBuffer_.get(), requestBufferState_, "u32", sizeof(StreamRequestBufferHeader), uint64_t(maxGpuPageRequests_) * 4);
    add("unloadRequests", requestBuffer_.get(), requestBufferState_, "u32", sizeof(StreamRequestBufferHeader) + uint64_t(maxGpuPageRequests_) * 4, uint64_t(maxGpuPageUnloadRequests_) * 4);
    if (screenSpacePagePriority_) {
        add("loadPriorities", requestBuffer_.get(), requestBufferState_, "f32",
            sizeof(StreamRequestBufferHeader) + (uint64_t(maxGpuPageRequests_) + maxGpuPageUnloadRequests_) * 4,
            uint64_t(maxGpuPageRequests_) * 4);
    }
    add("pageTable", pageTableBuffer_.get(), pageTableState_, "StreamPageTableEntry");
    add("instances", instanceBuffer_.get(), ResourceState::ShaderRead, "MeshletStreamGPUInstance");
    if (clasPool_) { add("clasPageTable", clasPool_->pageTableBuffer(), ResourceState::General, "MeshletStreamCLASPageEntry"); }
    add("fallbackBlasAddresses", fallbackBlasAddressBuffer_.get(), ResourceState::ShaderRead, "u64");
    add("activeHeader", activeHeaderBuffer_.get(), activeHeaderBufferState_, "MeshletStreamGPUActiveHeader");
    add("blasHeader", blasHeaderBuffer_.get(), blasHeaderBufferState_, "MeshletStreamGPUBLASHeader", 0,
        sizeof(MeshletStreamGPUBLASHeader));
    if (tessellation_ && !tessellation_->buildSizesBuffer()) {
        add("tessellationLeaves", tessellation_->metadataBuffer(), ResourceState::General, "StreamCLASTessellationLeaf");
        add("tessellationVertices", tessellation_->vertexBuffer(), ResourceState::General, "StreamCLASTessellationVertex");
    }
    add("activeGroups", activeGroupBuffer_.get(), activeGroupBufferState_, "MeshletStreamGPUActiveGroup");
    add("instanceBlas", instanceBlasBuffer_.get(), instanceBlasBufferState_, "MeshletStreamGPUInstanceBLAS");
    add("tlasInstances", tlasInstanceBuffer_.get(), tlasInstanceBufferState_, "RayTracingGPUInstance");
    add("rtRepresentations", rtRepresentationBuffer_.get(), rtRepresentationBufferState_, "MeshletStreamGPUInstanceBLAS");
    add("rtRepresentationGroups", rtRepresentationGroupBuffer_.get(), rtRepresentationGroupBufferState_, "MeshletStreamGPURTRepresentationGroup");
    add("rtRepresentationHeader", rtRepresentationHeaderBuffer_.get(), rtRepresentationHeaderBufferState_, "MeshletStreamGPUActiveHeader");
    add("rtRepresentationState", rtRepresentationStateBuffer_.get(), rtRepresentationStateBufferState_, "u32");
    add("rtRepresentationCache", rtRepresentationCacheBuffer_.get(), rtRepresentationCacheBufferState_, "u32");
    add("rtRepresentationMetadata", rtRepresentationMetadataBuffer_.get(), ResourceState::ShaderRead, "MeshletStreamGPURTRepresentationLODMetadata");
    add("lodState", lodStateBuffer_.get(), lodStateBufferState_, "u32");
    if (distributedPageDemand_ || lodTransitionTelemetry_) {
        add("demandStats", demandBuffer_.get(), demandBufferState_, "u32", 0, kMeshletStreamDemandStatsWords * sizeof(uint32_t));
        bindings.back().metadata["distributedDemandActive"] = currentFrameDistributedDemand_;
        bindings.back().metadata["demandShaderIdentity"] = {
            {"module", kMeshletStreamShaderModuleName}, {"entryPoint", kMeshletStreamDemandEntryPoint},
            {"spirvHash", activeBuildPass_->demandShaderHash()}, {"workgroupSize", 64u},
            {"subgroupSize", activeBuildPass_->subgroupSize()}};
    }
    add("visibleClusters", visibleClusterBuffer_.get(), visibleClusterBufferState_, "CompactStreamVisibleRecord");
}

SceneStreamingProfile MeshletStreamRuntime::profilingStats() const
{
    const auto stats = residency_.stats(false);
    SceneStreamingProfile result;
    result.assetPath = asset_.path().generic_string();
    if (tessellation_) { result.tessellationIdentity = tessellation_->diagnosticIdentity(); }
    result.generation = debugGeneration_;
    result.frameIndex = frameIndex_;
    result.blasDiagnosticResetEpoch = diagnosticBlasResetEpoch_;
    result.feedbackFrame = debugRequestSourceKnown_ ? debugRequestSourceFrame_ : UINT64_MAX;
    result.nodeDemandC1 = clusterRtxEnabled_;
    result.nodeDemandC2 = (previousFrameParams_.rtLodFlags & 3u) == 3u;
    result.rtDemandMode = clusterRtxEnabled_ ? 1u : 0u;
    result.frontierWave32 = currentFrameFrontierWave32_;
    result.originalTopologyHash = originalTopologyHash_;
    result.primitiveMetadataHash = primitiveMetadataHash_;
    result.demandTaskCount = demandTaskCount_;
    result.terminalOnlyMask = (previousFrameParams_.flags & kMeshletStreamParamSplitFrontier) != 0u;
    result.terminalMaskDiagnostics =
        (previousFrameParams_.flags & kMeshletStreamParamEnableTerminalMaskDiagnostics) != 0u;
    if (activeBuildPass_ && activeBuildPass_->ready()) {
        result.maskShaderHash = activeBuildPass_->frontierShaderHash(false);
        result.frontierShaderHash = activeBuildPass_->frontierShaderHash(currentFrameFrontierWave32_);
        result.frontierSubgroupSize = activeBuildPass_->subgroupSize();
    }
    result.rtLodHistoryBytes = rtLodHistoryBytes_;
    result.deviceImmutableMetadata = deviceImmutableMetadata_;
    result.immutableMetadataReady = immutableMetadataReady();
    result.immutableGroupBytes = groupBuffer_ ? groupBuffer_->desc().size : 0;
    result.immutableTopologyBytes = lodTopologyBuffer_ ? lodTopologyBuffer_->desc().size : 0;
    result.immutableMetadataBytes = result.immutableGroupBytes + result.immutableTopologyBytes;
    result.immutableMetadataAllocatedBytes = (groupBuffer_ ? groupBuffer_->memoryInfo().sizeBytes : 0) +
        (lodTopologyBuffer_ ? lodTopologyBuffer_->memoryInfo().sizeBytes : 0);
    if (immutableMetadataUpload_) {
        result.immutableMetadataSubmittedBytes = immutableMetadataUpload_->submittedBytes;
        result.immutableMetadataStagingBytes = immutableMetadataUpload_->staging ?
            immutableMetadataUpload_->staging->desc().size : 0;
        result.immutableMetadataUploadBatches = immutableMetadataUpload_->uploadBatches;
    }
    result.lodTransitionTelemetryEnabled = lodTransitionTelemetry_;
    result.lodTransitionHistoryBytes = lodTransitionHistoryBytes_;
    result.lodDemandedGroups = recentDemandStats_[19];
    result.lodOwnPageBlockedGroups = recentDemandStats_[20];
    result.lodDependencyBlockedGroups = recentDemandStats_[21];
    result.lodCatchupActivatedGroups = recentDemandStats_[22];
    result.lodCatchupSelectedGroups = recentDemandStats_[23];
    result.lodCatchupSelectedClusters = recentDemandStats_[24];
    result.lodThresholdSelectedGroups = recentDemandStats_[25];
    result.lodThresholdSelectedClusters = recentDemandStats_[26];
    result.lodUnclassifiedSelectedGroups = recentDemandStats_[27];
    result.lodUnclassifiedSelectedClusters = recentDemandStats_[28];
    result.predictivePrefetchEnabled = predictivePrefetch_;
    result.prefetchEnabled = prefetchPages_;
    result.prefetchMemoryWatermarkBlocked = !residency_.canPrefetchPage(maxDevicePageBytes_);
    result.prefetchQueueBlocked = residency_.availablePrefetchRequests() == 0;
    result.prefetchForecastActive = currentFramePrefetch_ && predictivePrefetch_ && prefetchForecast_.active;
    result.prefetchMeasuredLatency = prefetchForecast_.measuredLatency;
    result.prefetchHorizonMilliseconds = prefetchForecast_.horizonSeconds * 1000.0;
    result.prefetchTranslationDistance = prefetchForecast_.translationDistance;
    result.prefetchRotationDegrees = prefetchForecast_.rotationDegrees;
    const auto demandLatency = residency_.recentDemandLatency();
    result.prefetchLatencySamples = demandLatency.count;
    result.prefetchDemandLatencyP95Milliseconds = demandLatency.p95;
    result.totalPrefetchAdmitted = stats.totalPrefetchAdmitted;
    result.totalPrefetchUsed = stats.totalPrefetchUsed;
    result.totalPrefetchDeferred = stats.totalPrefetchDeferred;
    result.prefetchGpuRequests = recentPrefetchGpuRequests_;
    result.prefetchGpuDropped = recentPrefetchGpuDropped_;
    result.adaptivePageRetentionEnabled = adaptivePageRetention_;
    result.geometryReclaimReserveBytes = geometryReclaimReserveBytes_;
    result.geometryDemandReserveBytes = geometryDemandReserveBytes_;
    result.coldResidentBytes = stats.frameColdResidentBytes;
    result.pendingFreeBytes = stats.framePendingFreeBytes;
    result.evictedGeometryBytes = stats.frameEvictedGeometryBytes;
    result.evictedPrefetchPages = stats.frameEvictedPrefetchPages;
    result.blasFeedbackAvailable = clusterRtxEnabled_ && debugRequestSourceKnown_;
    result.blasFeedbackFrame = recentBlasHeader_.frameIndex;
    result.blasBuildCount = recentBlasHeader_.blasBuildCount;
    result.blasClusterReferences = recentBlasHeader_.clusterReferenceCount;
    result.blasOverflowCount = recentBlasHeader_.overflowCount;
    result.blasRequestedClusterReferences = recentBlasHeader_.requestedClusterReferences;
    result.blasRequestedInstances = recentBlasHeader_.requestedInstances;
    result.blasReferenceBudgetRejected = recentBlasHeader_.referenceBudgetRejected;
    result.blasBuildBudgetRejected = recentBlasHeader_.buildBudgetRejected;
    result.blasOversizedInstances = recentBlasHeader_.oversizedInstances;
    result.blasMissingClasInstances = recentBlasHeader_.missingClasInstances;
    result.blasInvalidGroups = recentBlasHeader_.invalidGroups;
    result.blasLiveClusterReferences = recentBlasHeader_.liveClusterReferences;
    result.blasAdmittedInstances = recentBlasHeader_.admittedInstances;
    result.blasInstanceReuseEnabled = blasRepresentationsEnabled_;
    result.blasDirtyInstances = recentBlasHeader_.dirtyInstances;
    result.blasReusedInstances = recentBlasHeader_.reusedInstances;
    result.blasStorageRejected = recentBlasHeader_.storageRejected;
    result.blasArenaUsedBytes = recentBlasHeader_.arenaUsedBytes;
    result.blasArenaRepack = recentBlasHeader_.arenaRepack;
    if (gpuBlasAllocator_) {
        result.blasGPUAllocatorEnabled = true;
        result.blasPriorityEnabled = true;
        result.blasPriorityCacheEnabled = true;
        result.blasMergedSharingEnabled = true;
        result.blasFallbackPolicy = 0u;
        result.blasMixedTileFastPathEnabled = true;
        result.blasPrioritySortReused = recentBlasAllocatorState_[kBLASAllocatorSortReusedWord];
        result.blasPriorityAdmissionReused = recentBlasAllocatorState_[kBLASAllocatorAdmissionReusedWord];
        result.blasRequestedVisibleConsumers = recentBlasAllocatorState_[kBLASAllocatorRequestedVisibleWord];
        result.blasRequestedOffscreenConsumers = recentBlasAllocatorState_[kBLASAllocatorRequestedOffscreenWord];
        result.blasRejectedVisibleConsumers = recentBlasAllocatorState_[kBLASAllocatorRejectedVisibleWord];
        result.blasRejectedOffscreenConsumers = recentBlasAllocatorState_[kBLASAllocatorRejectedOffscreenWord];
        const auto errorPixels = [](uint32_t key) { return key == 0u ? 0.0f : std::bit_cast<float>(key - 1u); };
        result.blasRejectedMaxErrorPixels = errorPixels(recentBlasAllocatorState_[kBLASAllocatorRejectedMaxErrorWord]);
        result.blasRejectedVisibleMaxErrorPixels = errorPixels(recentBlasAllocatorState_[kBLASAllocatorRejectedVisibleMaxErrorWord]);
        result.blasAdmittedOffscreenConsumers = recentBlasAllocatorState_[kBLASAllocatorAdmittedOffscreenWord];
        result.blasPriorityEvictedOwners = recentBlasAllocatorState_[kBLASAllocatorPriorityEvictedWord];
        result.blasCompactionTargetBytes = recentBlasAllocatorState_[kBLASAllocatorCompactionTargetWord];
        result.blasWaitingBuildCount = recentBlasAllocatorState_[kBLASAllocatorWaitingCountWord];
        result.blasPostBuildBudgetRejected = recentBlasAllocatorState_[kBLASAllocatorPostBuildBudgetRejectedWord];
        result.blasPhysicalAllocationFailed = recentBlasAllocatorState_[kBLASAllocatorPhysicalAllocationFailedWord];
        result.blasWaitingClaimBytes = recentBlasAllocatorState_[kBLASAllocatorWaitingClaimBytesWord];
        result.blasMaxWaitingBytes = recentBlasAllocatorState_[kBLASAllocatorMaxWaitingBytesWord];
        result.blasUnknownBuildCount = recentBlasAllocatorState_[kBLASAllocatorUnknownBuildCountWord];
        result.blasProjectedRetryDeferredCount = recentBlasAllocatorState_[kBLASAllocatorProjectedRetryDeferredCountWord];
        result.blasProjectedDirtyClaimBytes = recentBlasAllocatorState_[kBLASAllocatorProjectedDirtyClaimBytesWord];
        result.blasEncodedBytes = recentBlasAllocatorState_[kBLASAllocatorEncodedBytesWord];
        result.blasAllocatedBytes = recentBlasAllocatorState_[kBLASAllocatorAllocatedBytesWord];
        result.blasFreeBytes = recentBlasAllocatorState_[kBLASAllocatorFreeBytesWord];
        result.blasLargestFreeBytes = recentBlasAllocatorState_[kBLASAllocatorLargestFreeWord];
        result.blasRelocatedCount = recentBlasAllocatorState_[kBLASAllocatorRelocatedCountWord];
        result.blasRelocatedBytes = recentBlasAllocatorState_[kBLASAllocatorRelocatedBytesWord];
        result.blasSuppressedBuilds = recentBlasAllocatorState_[kBLASAllocatorSuppressedBuildsWord];
        result.blasFailedAllocations = recentBlasAllocatorState_[kBLASAllocatorFailedAllocationsWord];
        result.blasPersistentBytes = blasStorageBuffer_->desc().size;
        result.blasStagingBytes = gpuBlasAllocator_->staging ? gpuBlasAllocator_->staging->desc().size : 0;
        result.blasMoveScratchBytes = gpuBlasAllocator_->scratch ? gpuBlasAllocator_->scratch->desc().size : 0;
        result.blasRelocationStagingBytes = gpuBlasAllocator_->relocationStaging ? gpuBlasAllocator_->relocationStaging->desc().size : 0;
    }
    result.blasPublicationInvalidated = recentBlasHeader_.publicationInvalidated;
    result.blasRepresentationsEnabled = blasRepresentationsEnabled_;
    result.blasRepresentationCount = recentBlasHeader_.representationCount;
    result.blasSharingInstances = recentBlasHeader_.sharingInstanceCount;
    result.blasMergedInstances = recentBlasHeader_.mergedInstanceCount;
    result.blasCachedInstances = recentBlasHeader_.cachedInstanceCount;
    result.blasRepresentationGroupCount = recentBlasHeader_.representationGroupCount;
    result.blasRepresentationGroupOverflow = recentBlasHeader_.representationGroupOverflow;
    result.blasCacheDependencyInvalidations = recentBlasHeader_.cacheDependencyInvalidations;
    result.blasSemanticChangeCount = recentBlasHeader_.semanticChangeCount;


    result.geometryUsedBytes = stats.usedResidentBytes;
    result.geometryBudgetBytes = stats.maxResidentBytes;
    result.totalPages = stats.pageCount;
    if (regionCount_ != 0) {
        result.wantedRegions = wantedRegions_;
        result.publishedRegions = publishedRegions_;
        result.pinnedTerminalPages = pinnedRegionPages_;
        result.regionPublicationRevision = regionPublicationRevision_;
        for (const uint32_t page : pinnedRegionPages_) {
            result.pinnedTerminalBytes += residency_.allocationBytesForPage(page);
        }
        for (const uint32_t page : allRegionTerminalPages_) {
            const auto bytes = residency_.allocationBytesForPage(page);
            if (bytes == 0) { continue; }
            result.committedTerminalPages.push_back(page);
            result.committedTerminalBytes += bytes;
        }
    }
    result.maxResidentPages = stats.maxResidentPages;
    result.activePages = stats.activePageCount;
    result.residentPages = stats.residentPageCount;
    result.pendingPages = stats.pendingPageCount;
    result.gpuLoadRequests = recentGpuRequestCount_;
    result.geometryPendingTasks = uint64_t(stats.queuedRequestTaskCount) + stats.queuedStorageTaskCount +
        stats.queuedUnloadTaskCount + stats.queuedUpdateTaskCount;
    result.geometryPendingPatches = stats.pendingPatchCount;
    result.geometryPublicationRevision = pageTableMutationSerial_;
    result.clasPublicationRevision = clasPool_ ? clasPool_->publicationRevision() : 0;
    result.ioQueued = stats.pendingPageLoadCount;
    result.ioActive = stats.activePageLoadCount;
    result.uploadQueued = stats.queuedUploadCount;
    result.requests = stats.frameGpuRequestCount;
    result.uploads = stats.frameCompletedUploadCount;
    result.evictions = stats.frameEvictedPageCount;
    result.requestOverflows = stats.frameGpuRequestOverflowCount;
    result.allocationFailures = stats.frameAllocationFailureCount;
    result.allocationBudgetDeferrals = stats.frameAllocationBudgetDeferralCount;
    result.uploadBytes = stats.frameUploadBytes;
    result.totalUploadBytes = stats.totalUploadBytes;
    result.storedUploadBytes = stats.frameStoredUploadBytes;
    result.totalStoredUploadBytes = stats.totalStoredUploadBytes;
    result.gpuDecompressedPages = stats.frameGpuDecompressedPages;
    result.totalGpuDecompressedPages = stats.totalGpuDecompressedPages;
    result.loadFailures = stats.totalPageLoadFailureCount;
    result.throughput = residency_.throughputSnapshot();
    result.cpuWork = stats.cpuWork;
    result.clasEnabled = clasPool_ && clasPool_->ready();
    if (result.clasEnabled) {
        const auto clas = clasPool_->stats();
        result.clasUsedBytes = clas.usedStorageBytes;
        result.clasCapacityBytes = clas.storageBudgetBytes;
        result.clasAllocatedBytes = clas.storageBytes;
        result.clasStorageChunks = clas.storageChunkCount;
        result.clasStartBytes = clas.startStorageBytes;
        result.clasGrowBytes = clas.growStorageBytes;
        result.clasEmptyBytes = clas.emptyStorageBytes;
        result.clasGrowthCount = clas.totalStorageGrowthCount;
        result.clasReleasedBytes = clas.totalStorageReleasedBytes;
        result.clasPersistentAllocatedBytes = clas.persistentStorageBytes;
        result.clasPersistentGrowBytes = clas.persistentGrowStorageBytes;
        result.clasPersistentUsedBytes = clas.persistentUsedBytes;
        result.clasTransientAllocatedBytes = clas.transientStorageBytes;
        result.clasTransientUsedBytes = clas.transientUsedBytes;
        result.clasFragmentedFreeBytes = clas.fragmentedFreeBytes;
        result.clasEncodedBytes = clas.encodedStorageBytes;
        result.clasWorstCaseBytes = clas.worstCaseStorageBytes;
        result.clasScratchBytes = clas.scratchBytes;
        result.clasVirtualBytes = clas.virtualStorageBytes;
        result.clasSizeReadbackBytes = clas.frameSizeReadbackBytes;
        result.clasAllocatorPages = clas.frameAllocatorPageCount;
        result.clasReadyLatencySamples = clas.readyLatencySamples;
        result.clasReadyLatencyFrameTotal = clas.readyLatencyFrameTotal;
        result.clasReadyLatencyFrameMax = clas.readyLatencyFrameMax;
        result.clasReadyLatencyFramesP50 = clas.readyLatencyFramesP50;
        result.clasReadyLatencyFramesP95 = clas.readyLatencyFramesP95;
        result.clasReadyLatencyHistogram = clas.readyLatencyHistogram;
        result.clasMovedClusters = clas.frameMovedClusterCount;
        result.clasResidentPages = clas.builtPageCount;
        result.clasResidentClusters = clas.builtClusterCount;
        result.clasRetiringPages = clas.retiringPageCount;
        result.clasPendingPages = static_cast<uint32_t>(queuedClasPages_.size());
        result.clasBuiltPages = clas.frameBuiltPageCount;
        result.clasBuiltClusters = clas.frameBuiltClusterCount;
        result.clasRejectedPages = clas.frameRejectedPageCount;
        result.clasTotalBuiltPages = clas.totalBuiltPageCount;
        result.clasTotalBuiltClusters = clas.totalBuiltClusterCount;
    }
    return result;
}

nlohmann::json MeshletStreamRuntime::debugCaptureProvenance() const
{
    return {{"generation", debugGeneration_}, {"frame", frameIndex_},
        {"requestSourceFrame", debugRequestSourceKnown_ ? debug::DebugValue(debugRequestSourceFrame_) : debug::DebugValue(nullptr)}};
}

nlohmann::json MeshletStreamRuntime::debugSnapshot(bool includePages) const
{
    const auto recentDemandLatency = residency_.recentDemandLatency();
    using debug::DebugValue;
    const auto stats = residency_.stats();
    const auto latency = residency_.latencySnapshot();
    const auto speed = residency_.throughputSnapshot();
    const DebugValue throughputJson{
        {"windowSeconds", speed.windowSeconds}, {"loadedPagesPerSecond", speed.loadedPagesPerSecond},
        {"loadedStoredMiBPerSecond", speed.loadedStoredMiBPerSecond}, {"preparedMiBPerSecond", speed.preparedMiBPerSecond},
        {"transferMiBPerSecond", speed.transferMiBPerSecond}, {"geometryReadyPagesPerSecond", speed.geometryReadyPagesPerSecond},
        {"geometryReadyMiBPerSecond", speed.geometryReadyMiBPerSecond},
        {"loadedPages", speed.totals.loadedPages}, {"loadedStoredBytes", speed.totals.loadedStoredBytes},
        {"preparedDeviceBytes", speed.totals.preparedDeviceBytes}, {"transferPayloadBytes", speed.totals.transferPayloadBytes},
        {"geometryReadyPages", speed.totals.geometryReadyPages}, {"geometryReadyBytes", speed.totals.geometryReadyBytes},
        {"smallBatchCpuPages", speed.totals.smallBatchCpuPages}};
    const auto distribution = [](const MeshletStreamLatencySummary& sample) -> DebugValue {
        return {{"count", sample.count}, {"p50", sample.p50}, {"p95", sample.p95},
            {"p99", sample.p99}, {"max", sample.maximum}, {"mean", sample.mean}};
    };
    DebugValue latencyJson{{"enabled", latency.enabled}, {"pendingDemand", latency.pendingDemand},
        {"pendingPrefetch", latency.pendingPrefetch}, {"abandonedDemand", latency.abandonedDemand},
        {"abandonedPrefetch", latency.abandonedPrefetch}, {"oldestPendingDemandMilliseconds", latency.oldestPendingDemandMilliseconds},
        {"demandFrames", distribution(latency.demandFrames)}};
    constexpr std::array names{"feedback", "admission", "ioQueue", "decode", "readyToUpload", "uploadToDrawable", "demandToDrawable", "prefetchToDrawable"};
    for (size_t i = 0; i < names.size(); ++i) { latencyJson["milliseconds"][names[i]] = distribution(latency.milliseconds[i]); }
    const auto terminalResidentPages = std::count_if(lockedFallbackPages_.begin(), lockedFallbackPages_.end(),
        [this](uint32_t page) { return residency_.pageResident(page); });
    DebugValue pages = DebugValue::array();
    const uint32_t count = includePages ? std::min(residency_.trackedPageCount(), 4096u) : 0u;
    for (uint32_t i = 0; i < count; ++i) {
        pages.push_back({{"index", i}, {"state", static_cast<uint32_t>(residency_.pageState(i))},
            {"deviceOffset", residency_.deviceOffsetForPage(i)}, {"deviceSize", residency_.deviceSizeForPage(i)}, {"age", residency_.pageAge(i)}});
    }
    const auto readiness = sceneReadiness();
    return {{"generation", debugGeneration_}, {"frame", frameIndex_},
        {"orderedUploadPages", currentFrameOrderedUploadCount_},
        {"activeGroupCapacity", maxActiveGroups_},
        {"visibleRecordCapacity", visibleClusterCapacity()},
        {"blasBuildCapacity", blasBuildCapacity_},
        {"blasClusterReferenceCapacity", blasClusterReferenceCapacity_},
        {"maxBlasClustersPerBuild", maxBlasClustersPerBuild_},
        {"visibleRecordStride", sizeof(CompactStreamVisibleRecord)},
        {"visibleRecordBytes", visibleClusterBuffer_ ? visibleClusterBuffer_->desc().size : 0ull},
        {"rasterCandidateCapacity", rasterCandidateCapacity_},
        {"sceneReady", readiness.ready}, {"scenePreparationFraction", readiness.fraction()},
        {"sceneReadinessScans", sceneReadinessCache_->scans},
        {"sceneRootsInvalidated", sceneReadinessCache_->rootsInvalidated},
        {"fallbackBlasRecorded", std::count_if(fallbackBlasPrimitives_.begin(), fallbackBlasPrimitives_.end(),
            [](const auto& fallback) { return fallback.recorded(); })},
        {"fallbackBlasSubmitted", std::count_if(fallbackBlasPrimitives_.begin(), fallbackBlasPrimitives_.end(),
            [](const auto& fallback) { return fallback.submitted(); })},
        {"primitiveCount", asset_.primitiveCount()}, {"instanceCount", asset_.instanceCount()},
        {"terminalPageCount", lockedFallbackPages_.size()}, {"terminalResidentPageCount", terminalResidentPages},
        {"terminalReady", !lockedFallbackPages_.empty() && terminalResidentPages == lockedFallbackPages_.size()},
        {"pageBufferBytes", maxResidentBytes_}, {"clusterRtxEnabled", clusterRtxEnabled_}, {"clasEnabled", clasPool_ != nullptr},
        {"maxUploadBytesPerFrame", maxUploadBytesPerFrame_},
        {"gpuDecompressionEnabled", pageBuffer_ && hasFlag(pageBuffer_->desc().usage, BufferUsageBits::MemoryDecompression)},
        {"gpuDecompressionMinBatchBytes", residency_.gpuDecompressionMinBatchBytes()},
        {"throughput", throughputJson},
        {"screenSpacePagePriority", screenSpacePagePriority_},
        {"viewDrivenPageDemand", viewDrivenPageDemand_},
        {"rtLod", {{"enabled", clusterRtxEnabled_}, {"historyBytes", rtLodHistoryBytes_},
            {"preserveRasterLod", (previousFrameParams_.rtLodFlags & 2u) != 0u},
            {"nodeDemandC1", clusterRtxEnabled_},
            {"nodeDemandC2", (previousFrameParams_.rtLodFlags & 3u) == 3u},
            {"demandMode", clusterRtxEnabled_ ? 1u : 0u},
            {"historyPacked", false}, {"historySparseWrites", false},
            {"frameToken", previousFrameParams_.rtLodFrameToken},
            {"offscreenErrorScale", previousFrameParams_.rtOffscreenErrorScale},
            {"hysteresis", previousFrameParams_.rtLodHysteresis},
            {"refineDisplayPixels", rtLodDisplayPixelError_},
            {"coarsenDisplayPixels", rtLodDisplayPixelError_ * (1.f - previousFrameParams_.rtLodHysteresis)},
            {"policyRevision", rtLodPolicyRevision_}}},
        {"distributedPageDemand", distributedPageDemand_}, {"demandTaskCount", demandTaskCount_},
        {"originalTopologyHash", std::to_string(originalTopologyHash_)},
        {"primitiveMetadataHash", std::to_string(primitiveMetadataHash_)},
        {"distributedDemandActive", currentFrameDistributedDemand_},
        {"distributedDemandMinGroups", distributedDemandMinGroups_}, {"recentDemandGroupTests", recentDemandGroupTests_},
        {"demandTaskCapacity", traversalWorkCapacity_}, {"demandWorkers", traversalWorkerCount_},
        {"demandBufferBytes", demandBuffer_ ? demandBuffer_->desc().size : 0},
        {"prefetchPages", prefetchPages_}, {"prefetchActive", currentFramePrefetch_},
        {"retention", {{"adaptive", adaptivePageRetention_},
            {"reclaimReserveBytes", geometryReclaimReserveBytes_}, {"demandReserveBytes", geometryDemandReserveBytes_},
            {"coldResidentBytes", stats.frameColdResidentBytes}, {"pendingFreeBytes", stats.framePendingFreeBytes},
            {"evictedGeometryBytes", stats.frameEvictedGeometryBytes}, {"evictedPrefetchPages", stats.frameEvictedPrefetchPages},
            {"pressureEvictions", stats.cpuWork.coldPressureScheduled}, {"retentionEvictions", stats.cpuWork.coldRetentionScheduled}}},
        {"prefetchMemoryWatermarkBlocked", !residency_.canPrefetchPage(maxDevicePageBytes_)},
        {"prefetchQueueBlocked", residency_.availablePrefetchRequests() == 0},
        {"predictivePrefetch", predictivePrefetch_},
        {"prefetchForecast", {{"active", currentFramePrefetch_ && predictivePrefetch_ && prefetchForecast_.active},
            {"horizonMilliseconds", prefetchForecast_.horizonSeconds * 1000.0},
            {"translationDistance", prefetchForecast_.translationDistance}, {"rotationDegrees", prefetchForecast_.rotationDegrees},
            {"measuredLatency", prefetchForecast_.measuredLatency},
            {"latencySamples", recentDemandLatency.count}, {"demandLatencyP95Milliseconds", recentDemandLatency.p95},
            {"gpuRequests", recentPrefetchGpuRequests_}, {"gpuDropped", recentPrefetchGpuDropped_}}},
        {"lodTransitions", {{"enabled", lodTransitionTelemetry_}, {"historyBytes", lodTransitionHistoryBytes_},
            {"feedbackFrame", debugRequestSourceKnown_ ? DebugValue(debugRequestSourceFrame_) : DebugValue(nullptr)},
            {"demandedGroups", recentDemandStats_[19]}, {"ownPageBlockedGroups", recentDemandStats_[20]},
            {"dependencyBlockedGroups", recentDemandStats_[21]}, {"catchupActivatedGroups", recentDemandStats_[22]},
            {"catchupSelectedGroups", recentDemandStats_[23]}, {"catchupSelectedClusters", recentDemandStats_[24]},
            {"thresholdSelectedGroups", recentDemandStats_[25]}, {"thresholdSelectedClusters", recentDemandStats_[26]},
            {"unclassifiedSelectedGroups", recentDemandStats_[27]}, {"unclassifiedSelectedClusters", recentDemandStats_[28]}}},
        {"latency", std::move(latencyJson)},
        {"requestBufferBytes", requestBuffer_ ? requestBuffer_->desc().size : 0},
        {"requestReadbackBytes", requestReadbackBuffer_ ? requestReadbackBuffer_->desc().size * (requestReadbacks_.size() + 1u) : 0},
        {"shadowRequestReadbackBytes", uint64_t(shadowRequestReadbacks_.size()) * asset_.pageCount() * sizeof(uint32_t)},
        {"consumedRequestFrame", consumedRequestFrame_}, {"maintenancePrepared", maintenancePrepared_},
        {"lodTopologyBytes", lodTopologyBuffer_ ? lodTopologyBuffer_->desc().size : 0},
        {"groupsBytes", groupBuffer_ ? groupBuffer_->desc().size : 0},
        {"rtRepresentations", {{"enabled", blasRepresentationsEnabled_},
            {"capacity", rtRepresentationCount_}, {"groupCapacity", rtRepresentationGroupCapacity_},
            {"recordBytes", rtRepresentationBuffer_ ? rtRepresentationBuffer_->desc().size : 0},
            {"groupBytes", rtRepresentationGroupBuffer_ ? rtRepresentationGroupBuffer_->desc().size : 0},
            {"stateBytes", rtRepresentationStateBuffer_ ? rtRepresentationStateBuffer_->desc().size : 0},
            {"cacheBytes", rtRepresentationCacheBuffer_ ? rtRepresentationCacheBuffer_->desc().size : 0},
            {"pageTableMutationSerial", pageTableMutationSerial_},
            {"metadataBytes", rtRepresentationMetadataBuffer_ ? rtRepresentationMetadataBuffer_->desc().size : 0},
            {"active", recentBlasHeader_.representationCount},
            {"sharingInstances", recentBlasHeader_.sharingInstanceCount},
            {"mergedInstances", recentBlasHeader_.mergedInstanceCount},
            {"cachedInstances", recentBlasHeader_.cachedInstanceCount},
            {"groups", recentBlasHeader_.representationGroupCount},
            {"groupOverflow", recentBlasHeader_.representationGroupOverflow},
            {"cacheDependencyInvalidations", recentBlasHeader_.cacheDependencyInvalidations}}},
        {"tessellation", {{"allocated", tessellation_ != nullptr},
            {"patchCapacity", tessellation_ ? tessellation_->patchCapacity() : 0u},
            {"generatedPatches", recentBlasHeader_.tessPatchCount},
            {"rejectedInstances", recentBlasHeader_.tessRejectedInstances}}},
        {"immutableMetadataDeviceRequested", deviceImmutableMetadata_},
        {"immutableMetadataReady", immutableMetadataReady()},
        {"immutableMetadataBytes", (groupBuffer_ ? groupBuffer_->desc().size : 0) +
            (lodTopologyBuffer_ ? lodTopologyBuffer_->desc().size : 0)},
        {"immutableMetadataAllocatedBytes", (groupBuffer_ ? groupBuffer_->memoryInfo().sizeBytes : 0) +
            (lodTopologyBuffer_ ? lodTopologyBuffer_->memoryInfo().sizeBytes : 0)},
        {"immutableMetadataSubmittedBytes", immutableMetadataUploadedBytes()},
        {"immutableMetadataCopyPending", immutableMetadataUpload_ && immutableMetadataUpload_->submission &&
            (!immutableMetadataUpload_->submission->resolved() ||
                (!immutableMetadataUpload_->submission->cancelled() && !immutableMetadataUpload_->completion.isComplete()))},
        {"immutableMetadataStagingBytes", immutableMetadataUpload_ && immutableMetadataUpload_->staging ?
            immutableMetadataUpload_->staging->desc().size : 0},
        {"immutableMetadataStagingPeakBytes", immutableMetadataUpload_ ? immutableMetadataUpload_->stagingPeakBytes : 0},
        {"immutableMetadataStagingAllocatedBytes", immutableMetadataUpload_ ? immutableMetadataUpload_->stagingAllocatedBytes : 0},
        {"immutableMetadataUploadBatches", immutableMetadataUpload_ ? immutableMetadataUpload_->uploadBatches : 0},
        {"lodStateBytes", lodStateBuffer_ ? lodStateBuffer_->desc().size : 0},
        {"requestSourceFrame", debugRequestSourceKnown_ ? DebugValue(debugRequestSourceFrame_) : DebugValue(nullptr)},
        {"pageCount", residency_.trackedPageCount()}, {"pages", std::move(pages)}, {"pagesTruncated", count < residency_.trackedPageCount()},
        {"stats", {{"residentPageCount", stats.residentPageCount}, {"pendingPageCount", stats.pendingPageCount},
            {"queuedUploadCount", stats.queuedUploadCount}, {"usedResidentBytes", stats.usedResidentBytes}, {"freeResidentBytes", stats.freeResidentBytes},
            {"pendingPageLoadCount", stats.pendingPageLoadCount}, {"activePageLoadCount", stats.activePageLoadCount},
            {"pendingPatchCount", stats.pendingPatchCount}, {"frameGpuRequestCount", stats.frameGpuRequestCount},
            {"frameGpuRequestOverflowCount", stats.frameGpuRequestOverflowCount}, {"frameGpuInvalidRequestCount", stats.frameGpuInvalidRequestCount},
            {"frameEvictedPageCount", stats.frameEvictedPageCount}, {"frameAllocationFailureCount", stats.frameAllocationFailureCount},
            {"frameEvictionScanCount", stats.frameEvictionScanCount}, {"frameEvictionCandidateTests", stats.frameEvictionCandidateTests},
            {"frameAllocationDeferredCount", stats.frameAllocationDeferredCount}, {"frameAdmissionDeferredCount", stats.frameAdmissionDeferredCount},
            {"frameCachedUnusedPageCount", stats.frameCachedUnusedPageCount}, {"frameResidentDemandTransitionCount", stats.frameResidentDemandTransitionCount},
            {"frameUploadBytes", stats.frameUploadBytes}, {"totalUploadBytes", stats.totalUploadBytes},
            {"frameStoredUploadBytes", stats.frameStoredUploadBytes}, {"totalStoredUploadBytes", stats.totalStoredUploadBytes},
            {"frameGpuDecompressedPages", stats.frameGpuDecompressedPages}, {"totalGpuDecompressedPages", stats.totalGpuDecompressedPages},
            {"totalEvictedPageCount", stats.totalEvictedPageCount}, {"totalCompletedUnloadCount", stats.totalCompletedUnloadCount},
            {"totalCancelledQueuedLoadCount", stats.totalCancelledQueuedLoadCount},
            {"totalPrefetchAdmitted", stats.totalPrefetchAdmitted}, {"totalPrefetchUsed", stats.totalPrefetchUsed},
            {"totalPrefetchDeferred", stats.totalPrefetchDeferred},
            {"totalCancelledUploads", stats.totalCancelledUploads},
            {"totalCompletionDrivenUploads", stats.totalCompletionDrivenUploads},
            {"totalCompletedPageLoadCount", stats.totalCompletedPageLoadCount},
            {"totalCompletedUploadCount", stats.totalCompletedUploadCount},
            {"totalPageLoadFailureCount", stats.totalPageLoadFailureCount},
            {"totalGpuInvalidRequestCount", stats.totalGpuInvalidRequestCount}}}};
}

} // namespace metallic::render
