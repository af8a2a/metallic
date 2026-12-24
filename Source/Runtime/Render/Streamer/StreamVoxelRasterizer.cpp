#include "Runtime/Render/Streamer/StreamVoxelRasterizer.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <algorithm>
#include <vector>

namespace metallic::render {
namespace {

Result<> synchronizeVoxelCompute(CommandBuffer& commands)
{
    const MemoryBarrierDesc barrier{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader | PipelineStageBits::PreRasterization,
            AccessBits::ShaderRead | AccessBits::ShaderWrite},
    };
    return commands.synchronize({.memory = {&barrier, 1}});
}

} // namespace

struct StreamVoxelRasterizer::Impl {
    Device* device = nullptr;
    std::shared_ptr<ResourceRegistry> registry;
    std::unique_ptr<ShaderModule> shader;
    std::unique_ptr<ComputePipeline> pipeline;
    std::unique_ptr<Buffer> visibleBricks;
    std::unique_ptr<Buffer> dynamicInstances;
    std::unique_ptr<Buffer> stats;
    ResourceLease visibleBricksLease;
    ResourceLease dynamicInstancesLease;
    ResourceLease statsLease;
    uint32_t visibleBrickCapacity = 0u;
    uint32_t dynamicInstanceCapacity = 0u;
};

StreamVoxelRasterizer::StreamVoxelRasterizer() : impl_(std::make_unique<Impl>()) {}
StreamVoxelRasterizer::~StreamVoxelRasterizer() = default;

Result<> StreamVoxelRasterizer::initialize(
    Device& device,
    std::shared_ptr<ResourceRegistry> registry,
    uint32_t maxVisibleBricks,
    uint32_t maxDynamicAssemblyProxies,
    std::string& log)
{
    auto& p = *impl_;
    p.device = &device;
    p.registry = std::move(registry);
    p.visibleBrickCapacity = std::clamp(maxVisibleBricks, 1024u, 1048576u);
    p.dynamicInstanceCapacity = std::clamp(maxDynamicAssemblyProxies, 256u, 65536u);

    auto vbBuf = device.createBuffer({
        .size = static_cast<uint64_t>(p.visibleBrickCapacity) * sizeof(StreamVoxelVisibleBrick),
        .structureStride = sizeof(StreamVoxelVisibleBrick),
        .usage = BufferUsageBits::Storage,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    auto dynBuf = device.createBuffer({
        .size = static_cast<uint64_t>(p.dynamicInstanceCapacity) * sizeof(StreamVoxelInstance),
        .structureStride = sizeof(StreamVoxelInstance),
        .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    auto statsBuf = device.createBuffer({
        .size = sizeof(StreamVoxelRasterStats),
        .structureStride = sizeof(StreamVoxelRasterStats),
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::ShaderDeviceAddress,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    if (!vbBuf || !dynBuf || !statsBuf) {
        log = "StreamVoxelRasterizer: failed to allocate device buffers";
        return makeError(!vbBuf ? vbBuf.error() : (!dynBuf ? dynBuf.error() : statsBuf.error()));
    }
    p.visibleBricks = std::move(*vbBuf);
    p.dynamicInstances = std::move(*dynBuf);
    p.stats = std::move(*statsBuf);

    auto vbLease = p.registry->storageBuffer(*p.visibleBricks);
    auto dynLease = p.registry->storageBuffer(*p.dynamicInstances);
    auto statsLease = p.registry->storageBuffer(*p.stats);
    if (!vbLease || !dynLease || !statsLease) {
        log = "StreamVoxelRasterizer: failed to register storage buffer leases";
        return makeError(!vbLease ? vbLease.error() : (!dynLease ? dynLease.error() : statsLease.error()));
    }
    p.visibleBricksLease = std::move(*vbLease);
    p.dynamicInstancesLease = std::move(*dynLease);
    p.statsLease = std::move(*statsLease);

    ShaderCompileResult compiled;
    auto result = ShaderRegistry::instance().getShader({
        .moduleName = "Features/GPUDriven/StreamVoxelRaster",
        .entryPointName = "streamVoxelRasterMain",
        .searchPath = PROJECT_SOURCE_DIR "/Shaders",
    }, compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); });
    if (!result) {
        log = compiled.diagnostics;
        return result;
    }
    result = ShaderRegistry::instance().getShaderModule(device, {
        .spirv = compiled.spirv,
        .debugName = "StreamVoxelRaster.streamVoxelRasterMain",
    }).transform([&](auto value) { p.shader = std::move(value); });
    if (result) {
        result = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {p.shader.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(StreamVoxelRasterPush),
        }).transform([&](auto value) { p.pipeline = std::move(value); });
    }
    if (!result) {
        log = "StreamVoxelRasterizer: failed to create compute pipeline";
    }
    return result;
}

Result<> StreamVoxelRasterizer::recordResetAssemblyProxies(CommandBuffer& commands, std::string& log)
{
    auto& p = *impl_;
    if (p.pipeline == nullptr || p.registry == nullptr) { return {}; }
    std::vector<ResourceLease> leases{p.statsLease};
    if (auto r = p.registry->bind(commands, leases); !r) {
        log = "StreamVoxelRasterizer: failed to bind stats lease for reset";
        return r;
    }
    StreamVoxelRasterPush push{};
    push.statsBuffer = p.statsLease.shaderIndex();
    push.phase = 3u;
    if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    return synchronizeVoxelCompute(commands);
}

Result<> StreamVoxelRasterizer::recordRasterize(
    CommandBuffer& commands,
    const StreamVoxelRasterInputs& inputs,
    std::string& log)
{
    auto& p = *impl_;
    if (p.pipeline == nullptr || p.registry == nullptr ||
        inputs.pixelBuffer == nullptr || inputs.viewConstantsBuffer == nullptr ||
        inputs.width == 0u || inputs.height == 0u || !inputs.voxel.hasDefinitions()) {
        return {};
    }
    const bool hasStatic = inputs.voxel.valid();
    if (!hasStatic && !inputs.hasAssemblyVoxelProxies) {
        return {};
    }

    std::vector<ResourceLease> leases{p.visibleBricksLease, p.dynamicInstancesLease, p.statsLease};
    auto bindBuf = [&](Buffer* buf, uint32_t& outHandle) -> Result<> {
        if (buf == nullptr) { outHandle = UINT32_MAX; return {}; }
        auto lease = p.registry->storageBuffer(*buf);
        if (!lease) { return makeError(lease.error()); }
        outHandle = lease->shaderIndex();
        leases.push_back(std::move(*lease));
        return {};
    };

    StreamVoxelRasterPush push{};
    if (auto r = bindBuf(inputs.voxel.clusters, push.clustersBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.voxel.bricks, push.bricksBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.voxel.attributes, push.attributesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.voxel.instances, push.instancesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.pixelBuffer, push.pixelBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.viewConstantsBuffer, push.viewConstantsBuffer); !r) { return r; }
    push.dynamicInstancesBuffer = p.dynamicInstancesLease.shaderIndex();
    push.visibleBricksBuffer = p.visibleBricksLease.shaderIndex();
    push.statsBuffer = p.statsLease.shaderIndex();
    push.clusterCount = inputs.voxel.clusterCount;
    push.brickCount = inputs.voxel.brickCount;
    push.attributeCount = inputs.voxel.attributeCount;
    push.staticInstanceCount = hasStatic ? inputs.voxel.instanceCount : 0u;
    push.dynamicInstanceCapacity = p.dynamicInstanceCapacity;
    push.visibleBrickCapacity = p.visibleBrickCapacity;
    push.width = inputs.width;
    push.height = inputs.height;

    auto* frameCtx = RenderFrameContext::from(commands);
    for (Buffer* buf : {inputs.voxel.clusters, inputs.voxel.bricks, inputs.voxel.attributes,
            inputs.voxel.instances, p.visibleBricks.get(), p.dynamicInstances.get(), p.stats.get()}) {
        if (buf == nullptr) { continue; }
        auto alloc = buf->retainAllocation();
        if (frameCtx != nullptr) { frameCtx->retain(alloc); }
        if (auto r = commands.retainResource(std::move(alloc)); !r) { return r; }
    }
    if (auto r = p.registry->bind(commands, leases); !r) {
        log = "StreamVoxelRasterizer: failed to bind descriptor leases";
        return r;
    }

    commands.hostWriteBarrier();

    // Phase 0: Reset raster counters (preserving assemblyVoxelProxies if emitted by StreamAssemblyExpand).
    push.phase = inputs.hasAssemblyVoxelProxies ? 0u : 3u;
    if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    if (auto r = synchronizeVoxelCompute(commands); !r) { return r; }

    // Phase 1: Rasterize explicit StreamVoxelInstance[].
    if (push.staticInstanceCount > 0u) {
        push.phase = 1u;
        const uint32_t x = std::min(push.staticInstanceCount, 65535u);
        const uint32_t y = (push.staticInstanceCount + x - 1u) / x;
        if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatch(x, y, 1u); !r) { return r; }
        if (auto r = synchronizeVoxelCompute(commands); !r) { return r; }
    }

    // Phase 2: Rasterize dynamic far-LOD Assembly Voxel Proxy instances.
    if (inputs.hasAssemblyVoxelProxies) {
        push.phase = 2u;
        // Upper bound dispatch; shader early-exits when instIdx >= stats[0].assemblyVoxelProxies.
        const uint32_t dispatchCount = std::min(p.dynamicInstanceCapacity, 65535u);
        if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatch(dispatchCount, 1u, 1u); !r) { return r; }
        if (auto r = synchronizeVoxelCompute(commands); !r) { return r; }
    }
    return {};
}

Buffer* StreamVoxelRasterizer::visibleBricksBuffer() const { return impl_->visibleBricks.get(); }
Buffer* StreamVoxelRasterizer::dynamicInstancesBuffer() const { return impl_->dynamicInstances.get(); }
Buffer* StreamVoxelRasterizer::statsBuffer() const { return impl_->stats.get(); }
uint32_t StreamVoxelRasterizer::dynamicInstanceCapacity() const { return impl_->dynamicInstanceCapacity; }
uint32_t StreamVoxelRasterizer::visibleBrickCapacity() const { return impl_->visibleBrickCapacity; }
uint32_t StreamVoxelRasterizer::dynamicInstancesHandle() const { return impl_->dynamicInstancesLease.shaderIndex(); }
uint32_t StreamVoxelRasterizer::statsHandle() const { return impl_->statsLease.shaderIndex(); }

} // namespace metallic::render
