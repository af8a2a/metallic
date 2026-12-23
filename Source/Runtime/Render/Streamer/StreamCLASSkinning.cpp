#include "Runtime/Render/Streamer/StreamCLASSkinning.h"
#include "Runtime/Render/GAPI/CommandSubmission.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "../../../../Shaders/Interop/ClusterAccelerationStructure.h"
#include "../../../../Shaders/Interop/MeshletStreamBLAS.h"
#include "../../../../Shaders/Interop/StreamCLASSkinning.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace metallic::render {
namespace {

constexpr auto kSkinClasDataUsage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress |
    BufferUsageBits::TransferSource | BufferUsageBits::AccelerationStructureBuildInput;
constexpr auto kSkinClasASUsage = kSkinClasDataUsage | BufferUsageBits::AccelerationStructureStorage;

Result<> synchronizeSkinClas(CommandBuffer& commands)
{
    const MemoryBarrierDesc barrier{
        .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}};
    return commands.synchronize({.memory = {&barrier, 1}});
}

Result<> uploadHost(Buffer& buffer, const void* data, size_t bytes)
{
    void* mapped = buffer.map();
    if (!mapped) { return makeError(Error::Failure); }
    std::memcpy(mapped, data, bytes);
    buffer.flush({0, bytes});
    buffer.unmap();
    return {};
}

} // namespace

struct StreamCLASSkinning::Impl {
    Device* device = nullptr;
    std::shared_ptr<ResourceRegistry> registry;
    std::unique_ptr<ShaderModule> shader;
    std::unique_ptr<ComputePipeline> pipeline;
    std::unique_ptr<Buffer> parameters;
    std::unique_ptr<Buffer> instanceStates;
    std::unique_ptr<Buffer> clusterJobs;
    std::unique_ptr<Buffer> deformedVertices;
    std::unique_ptr<Buffer> counts;
    std::shared_ptr<Buffer> history;
    std::unique_ptr<Buffer> clasInfos;
    std::unique_ptr<Buffer> clasAddresses;
    std::unique_ptr<Buffer> clasStorage;
    std::unique_ptr<Buffer> clasScratch;
    std::unique_ptr<Buffer> blasInfos;
    std::unique_ptr<Buffer> blasAddresses;
    std::unique_ptr<Buffer> blasStorage;
    std::unique_ptr<Buffer> blasScratch;
    std::shared_ptr<bool> historyInitialized = std::make_shared<bool>(false);
    ClusterAccelerationStructureTriangleBuildSizesDesc clasLimits{};
    uint32_t instanceCount = 0;
    uint32_t maxClusters = 0;
    uint32_t maxVertices = 0;
    bool lastEnabled = false;

    Result<> createBuffer(uint64_t bytes, MemoryLocation memory, std::unique_ptr<Buffer>& output,
        BufferUsageBits usage = kSkinClasDataUsage)
    {
        return device->createBuffer({
            .size = std::max(bytes, uint64_t(16)),
            .usage = usage,
            .memoryLocation = memory,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
            .memoryDomain = MemoryBudgetDomain::CLASScratch})
            .transform([&](auto value) { output = std::move(value); });
    }

    Result<> dispatch(CommandBuffer& commands, uint32_t phase, uint32_t groupCount)
    {
        if (groupCount == 0u) { return {}; }
        const StreamCLASSkinningPush push{parameters->deviceAddress(), phase, 0u};
        auto result = commands.bindExecution(pipeline->execution(), &push, sizeof(push));
        const uint32_t x = std::min(groupCount, 65535u);
        const uint32_t y = (groupCount + x - 1u) / x;
        if (result) { result = commands.dispatch(x, y, 1u); }
        return result ? synchronizeSkinClas(commands) : result;
    }
};

StreamCLASSkinning::StreamCLASSkinning() : impl_(std::make_unique<Impl>()) {}
StreamCLASSkinning::~StreamCLASSkinning() = default;

Result<> StreamCLASSkinning::initialize(Device& device, std::shared_ptr<ResourceRegistry> registry,
    const scene::MeshletStreamAsset& asset, std::string& log)
{
    if (asset.instanceCount() == 0u) {
        log = "StreamCLASSkinning requires at least one stream instance.";
        return makeError(Error::InvalidArgument);
    }

    auto& p = *impl_;
    p.device = &device;
    p.registry = std::move(registry);
    p.instanceCount = asset.instanceCount();

    const uint32_t maxClusterTris = std::clamp(asset.maxClusterTriangles(), 1u, 128u);
    const uint32_t maxClusterVerts = std::clamp(asset.maxClusterVertices(), 3u, 256u);

    // Estimate worst-case resident cut across all instances (sum of terminal clusters per instance),
    // clamped cleanly to keep transient CLAS/vertex storage bounded on huge worlds.
    uint64_t estimatedClusters = 0u;
    std::vector<uint32_t> primitiveTerminalClusters(asset.primitiveCount(), 0u);
    for (uint32_t prim = 0u; prim < asset.primitiveCount(); ++prim) {
        uint32_t clusters = 0u;
        for (uint32_t groupIndex : asset.primitiveTerminalGroups(prim)) {
            clusters += asset.groups()[groupIndex].clusterCount;
        }
        primitiveTerminalClusters[prim] = std::max(clusters, 1u);
    }
    for (const auto& inst : asset.instances()) {
        if (inst.primitiveIndex < primitiveTerminalClusters.size()) {
            estimatedClusters += primitiveTerminalClusters[inst.primitiveIndex];
        }
    }
    p.maxClusters = static_cast<uint32_t>(std::clamp<uint64_t>(estimatedClusters, 64u, 65536u));
    p.maxVertices = static_cast<uint32_t>(std::clamp<uint64_t>(
        uint64_t(p.maxClusters) * maxClusterVerts, 256u, 8388608u));

    p.clasLimits = {
        .maxClusterTriangleCount = maxClusterTris,
        .maxClusterVertexCount = maxClusterVerts,
        .maxTotalTriangleCount = p.maxClusters * maxClusterTris,
        .maxTotalVertexCount = p.maxVertices,
        .maxAccelerationStructureCount = p.maxClusters,
        .operation = ClusterAccelerationStructureTriangleOperation::Build,
        .flags = RayTracingAccelerationStructureBuildFlags::PreferFastBuild,
    };

    auto properties = device.queryClusterAccelerationStructureProperties();
    auto clasSize = device.queryClusterAccelerationStructureTriangleBuildSizes(
        p.clasLimits, ClusterAccelerationStructureDestinationMode::Implicit);
    auto blasSize = device.queryClusterAccelerationStructureBottomLevelBuildSizes({
        .maxClusterCountPerAccelerationStructure = p.maxClusters,
        .maxTotalClusterCount = p.maxClusters,
        .maxAccelerationStructureCount = p.instanceCount,
    });
    if (!properties || !clasSize || !blasSize) {
        log = "Cannot query dynamic CLAS/BLAS skinning allocation sizes.";
        return makeError(!properties ? properties.error() : !clasSize ? clasSize.error() : blasSize.error());
    }

    Result<> result;
    std::unique_ptr<Buffer> history;
    if (!(result = p.createBuffer(sizeof(StreamCLASSkinningParameters), MemoryLocation::Device, p.parameters,
            kSkinClasDataUsage | BufferUsageBits::TransferDestination)) ||
        !(result = p.createBuffer(uint64_t(p.instanceCount) * sizeof(StreamCLASSkinningInstanceState), MemoryLocation::Device, p.instanceStates)) ||
        !(result = p.createBuffer(uint64_t(p.maxClusters) * sizeof(StreamCLASSkinningClusterJob), MemoryLocation::Device, p.clusterJobs)) ||
        !(result = p.createBuffer(uint64_t(p.maxVertices) * 12u, MemoryLocation::Device, p.deformedVertices)) ||
        !(result = p.createBuffer(16u, MemoryLocation::Device, p.counts)) ||
        !(result = p.createBuffer(uint64_t(p.instanceCount) * 16u, MemoryLocation::Device, history)) ||
        !(result = p.createBuffer(uint64_t(p.maxClusters) * sizeof(ClusterAccelerationStructureTriangleIndirectBuildInfo), MemoryLocation::Device, p.clasInfos)) ||
        !(result = p.createBuffer(uint64_t(p.maxClusters) * sizeof(uint64_t), MemoryLocation::Device, p.clasAddresses, kSkinClasASUsage)) ||
        !(result = p.createBuffer(clasSize->accelerationStructureSize, MemoryLocation::Device, p.clasStorage, kSkinClasASUsage)) ||
        !(result = p.createBuffer(clasSize->buildScratchSize + properties->scratchAlignment, MemoryLocation::Device, p.clasScratch, kSkinClasASUsage)) ||
        !(result = p.createBuffer(uint64_t(p.instanceCount) * sizeof(ClusterAccelerationStructureBottomLevelBuildInfo), MemoryLocation::Device, p.blasInfos)) ||
        !(result = p.createBuffer(uint64_t(p.instanceCount) * sizeof(uint64_t), MemoryLocation::Device, p.blasAddresses, kSkinClasASUsage)) ||
        !(result = p.createBuffer(blasSize->accelerationStructureSize, MemoryLocation::Device, p.blasStorage, kSkinClasASUsage)) ||
        !(result = p.createBuffer(blasSize->buildScratchSize + properties->scratchAlignment, MemoryLocation::Device, p.blasScratch, kSkinClasASUsage))) {
        log = "Cannot allocate bounded CLAS skinning resources.";
        return result;
    }
    p.history = std::move(history);

    ShaderCompileResult compiled;
    result = ShaderRegistry::instance().getShader({
        .moduleName = "Features/GPUDriven/StreamCLASSkinning",
        .entryPointName = "streamClasSkinningMain",
        .searchPath = PROJECT_SOURCE_DIR "/Shaders",
    }, compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); });
    if (!result) {
        log = compiled.diagnostics;
        return result;
    }
    result = ShaderRegistry::instance().getShaderModule(device, {
        .spirv = compiled.spirv,
        .debugName = "StreamCLASSkinning.streamClasSkinningMain",
    }).transform([&](auto value) { p.shader = std::move(value); });
    if (result) {
        result = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {p.shader.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(StreamCLASSkinningPush),
        }).transform([&](auto value) { p.pipeline = std::move(value); });
    }
    return result;
}

Result<> StreamCLASSkinning::record(CommandBuffer& commands, const StreamCLASSkinningInputs& inputs, std::string& log)
{
    auto& p = *impl_;
    if (!p.pipeline || !inputs.pages || !inputs.pageTable || !inputs.instances || !inputs.primitives ||
        !inputs.groups || !inputs.params || !inputs.representations || !inputs.representationGroups ||
        !inputs.representationState || !inputs.blasHeader || !inputs.tlasInstances) {
        log = "StreamCLASSkinning inputs are incomplete.";
        return makeError(Error::InvalidArgument);
    }

    const bool active = inputs.skinning.valid();
    p.lastEnabled = active;

    StreamCLASSkinningParameters gpu{};
    gpu.geometry.skinInstances = active && inputs.skinning.instances ? inputs.skinning.instances->deviceAddress() : 0u;
    gpu.geometry.skinBones = active && inputs.skinning.bones ? inputs.skinning.bones->deviceAddress() : 0u;
    gpu.geometry.skinWeights = active && inputs.skinning.weights ? inputs.skinning.weights->deviceAddress() : 0u;
    gpu.geometry.skinPageTable = active && inputs.skinning.pageTable ? inputs.skinning.pageTable->deviceAddress() : 0u;
    gpu.geometry.streamInstances = inputs.instances->deviceAddress();
    gpu.geometry.instanceCount = active ? inputs.skinning.instanceCount : 0u;
    gpu.geometry.boneCount = active ? inputs.skinning.boneCount : 0u;
    gpu.geometry.weightCount = active ? inputs.skinning.weightCount : 0u;
    gpu.geometry.pageCount = active ? inputs.skinning.pageCount : 0u;
    gpu.geometry.streamInstanceCount = p.instanceCount;
    gpu.geometry.maxClusters = p.maxClusters;
    gpu.geometry.maxVertices = p.maxVertices;
    gpu.geometry.revisionLow = static_cast<uint32_t>(inputs.skinningRevision & 0xffffffffull);
    gpu.geometry.revisionHigh = static_cast<uint32_t>(inputs.skinningRevision >> 32u);

    gpu.pagesAddress = inputs.pages->deviceAddress();
    gpu.primitives = inputs.primitives->deviceAddress();
    gpu.groups = inputs.groups->deviceAddress();
    gpu.streamParams = inputs.params->deviceAddress();
    gpu.representations = inputs.representations->deviceAddress();
    gpu.representationGroups = inputs.representationGroups->deviceAddress();
    gpu.representationState = inputs.representationState->deviceAddress();
    gpu.instanceStates = p.instanceStates->deviceAddress();
    gpu.clusterJobs = p.clusterJobs->deviceAddress();
    gpu.deformedVertices = p.deformedVertices->deviceAddress();
    gpu.counts = p.counts->deviceAddress();
    gpu.clasBuildInfos = p.clasInfos->deviceAddress();
    gpu.clasAddresses = p.clasAddresses->deviceAddress();
    gpu.blasBuildInfos = p.blasInfos->deviceAddress();
    gpu.blasAddresses = p.blasAddresses->deviceAddress();
    gpu.blasHeader = inputs.blasHeader->deviceAddress();
    gpu.tlasInstances = inputs.tlasInstances->deviceAddress();
    gpu.history = p.history->deviceAddress();
    gpu.pageDescriptor = inputs.pageDescriptor;
    gpu.pageTableDescriptor = inputs.pageTableDescriptor;
    gpu.enabled = active ? 1u : 0u;
    gpu.initializeHistory = *p.historyInitialized ? 0u : 1u;

    std::unique_ptr<Buffer> uploadBuffer;
    auto result = p.createBuffer(sizeof(gpu), MemoryLocation::HostUpload, uploadBuffer, BufferUsageBits::TransferSource);
    if (result) { result = uploadHost(*uploadBuffer, &gpu, sizeof(gpu)); }
    if (result) { result = commands.retainResource(uploadBuffer->retainAllocation()); }
    if (!result) { return result; }

    // Retain all GPU allocations referenced via BDA through this command buffer AND the enclosing
    // RenderFrameContext (so downstream Path Tracing / Lumen passes reading the published TLAS
    // and blasHeader sidecar BDA keep these buffers alive until GPU completion).
    auto* frameCtx = RenderFrameContext::from(commands);
    auto retainBuffer = [&](Buffer* buf) -> Result<> {
        if (buf == nullptr) { return {}; }
        auto alloc = buf->retainAllocation();
        if (frameCtx != nullptr) { frameCtx->retain(alloc); }
        return commands.retainResource(std::move(alloc));
    };

    for (Buffer* resource : {
            p.parameters.get(), p.instanceStates.get(), p.clusterJobs.get(), p.deformedVertices.get(),
            p.counts.get(), p.history.get(), p.clasInfos.get(), p.clasAddresses.get(),
            p.clasStorage.get(), p.clasScratch.get(), p.blasInfos.get(), p.blasAddresses.get(),
            p.blasStorage.get(), p.blasScratch.get(),
            inputs.pages, inputs.pageTable, inputs.instances, inputs.primitives, inputs.groups,
            inputs.params, inputs.representations, inputs.representationGroups, inputs.representationState,
            inputs.blasHeader, inputs.tlasInstances,
            inputs.skinning.instances, inputs.skinning.bones, inputs.skinning.weights, inputs.skinning.pageTable}) {
        result = retainBuffer(resource);
        if (!result) { return result; }
    }

    commands.hostWriteBarrier();
    result = synchronizeSkinClas(commands);
    if (result) { result = commands.copyBuffer(*uploadBuffer->slice(), *p.parameters->slice()); }
    if (result) { result = synchronizeSkinClas(commands); }
    if (!result) { return result; }

    if (!active) {
        // Skinning cleared: no CLAS/BLAS rebuild needed; publish() will zero blasHeader sidecar
        // and advance semanticChangeCount so temporal RT accumulators cleanly reset.
        log.clear();
        return {};
    }

    if (result) { log = "Count skinned CLAS clusters"; result = p.dispatch(commands, 0u, p.instanceCount); }
    if (result) { log = "Prefix-sum skinned CLAS instances"; result = p.dispatch(commands, 1u, 1u); }
    if (result) { log = "Emit skinned CLAS cluster jobs"; result = p.dispatch(commands, 2u, p.instanceCount); }
    if (result) { log = "Deform vertices and emit CLAS build infos"; result = p.dispatch(commands, 3u, p.maxClusters); }
    if (!result) { return result; }

    log = "Build dynamic skinned triangle CLAS";
    const std::array geometry{*p.deformedVertices->slice(), *inputs.pages->slice()};
    result = commands.buildClusterAccelerationStructureTrianglesIndirect({
        .limits = p.clasLimits,
        .buildInfoBuffer = *p.clasInfos->slice(),
        .buildInfoStride = sizeof(ClusterAccelerationStructureTriangleIndirectBuildInfo),
        .buildInfoCountBuffer = *p.counts->slice({0, 4}),
        .destinationStorageBuffer = *p.clasStorage->slice(),
        .destinationAddressBuffer = *p.clasAddresses->slice(),
        .scratchBuffer = *p.clasScratch->slice(),
        .geometryBuffers = geometry,
    });
    if (result) { result = synchronizeSkinClas(commands); }
    if (result) { log = "Emit skinned BLAS build infos"; result = p.dispatch(commands, 4u, (p.instanceCount + 63u) / 64u); }
    if (result) {
        log = "Build dynamic skinned instance BLAS";
        result = commands.buildClusterAccelerationStructureBottomLevels({
            .maxClusterCountPerAccelerationStructure = p.maxClusters,
            .maxTotalClusterCount = p.maxClusters,
            .maxAccelerationStructureCount = p.instanceCount,
            .buildInfoBuffer = *p.blasInfos->slice(),
            .buildInfoCountBuffer = *p.counts->slice({4, 4}),
            .destinationStorageBuffer = *p.blasStorage->slice(),
            .destinationAddressBuffer = *p.blasAddresses->slice(),
            .scratchBuffer = *p.blasScratch->slice(),
        });
    }
    if (result) { result = synchronizeSkinClas(commands); }
    if (result) { log.clear(); }
    return result;
}

Result<> StreamCLASSkinning::publish(CommandBuffer& commands)
{
    auto& p = *impl_;
    if (!p.parameters) { return {}; }
    auto result = commands.retainResource(p.parameters->retainAllocation());
    if (result) { result = synchronizeSkinClas(commands); }
    if (result) { result = p.dispatch(commands, 5u, (p.instanceCount + 63u) / 64u); }
    if (result) {
        result = commands.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
            [initialized = p.historyInitialized] { *initialized = true; }, nullptr));
    }
    return result;
}

uint32_t StreamCLASSkinning::instanceCapacity() const { return impl_->instanceCount; }
uint32_t StreamCLASSkinning::clusterCapacity() const { return impl_->maxClusters; }
uint32_t StreamCLASSkinning::vertexCapacity() const { return impl_->maxVertices; }

} // namespace metallic::render
