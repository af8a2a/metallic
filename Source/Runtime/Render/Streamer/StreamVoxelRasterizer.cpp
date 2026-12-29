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

constexpr uint32_t kVoxelIndirectBufferWords = 64u;
constexpr uint64_t kVoxelIndirectDynCullByteOffset      = 0u;
constexpr uint64_t kVoxelIndirect1x1PerspByteOffset     = 16u;
constexpr uint64_t kVoxelIndirectMulti0PerspByteOffset  = 32u;
constexpr uint64_t kVoxelIndirectMulti1PerspByteOffset  = 48u;
constexpr uint64_t kVoxelIndirectMulti2PerspByteOffset  = 64u;
constexpr uint64_t kVoxelIndirect1x1OrthoByteOffset     = 80u;
constexpr uint64_t kVoxelIndirectMulti0OrthoByteOffset  = 96u;
constexpr uint64_t kVoxelIndirectMulti1OrthoByteOffset  = 112u;
constexpr uint64_t kVoxelIndirectMulti2OrthoByteOffset  = 128u;

Result<> synchronizeComputeRW(CommandBuffer& commands)
{
    const MemoryBarrierDesc barrier{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
    };
    return commands.synchronize({.memory = {&barrier, 1}});
}

Result<> synchronizeVoxelOutput(CommandBuffer& commands)
{
    const MemoryBarrierDesc barrier{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader, AccessBits::ShaderRead},
    };
    return commands.synchronize({.memory = {&barrier, 1}});
}

Result<> createVoxelComputePipeline(
    Device& device,
    const char* entryPoint,
    const char* debugName,
    std::unique_ptr<ShaderModule>& outShader,
    std::unique_ptr<ComputePipeline>& outPipeline,
    std::string& log)
{
    ShaderCompileResult compiled;
    auto result = ShaderRegistry::instance().getShader({
        .moduleName = "Features/GPUDriven/StreamVoxelRaster",
        .entryPointName = entryPoint,
        .searchPath = PROJECT_SOURCE_DIR "/Shaders",
    }, compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); });
    if (!result) {
        log = compiled.diagnostics;
        return result;
    }
    result = ShaderRegistry::instance().getShaderModule(device, {
        .spirv = compiled.spirv,
        .debugName = debugName,
    }).transform([&](auto value) { outShader = std::move(value); });
    if (result) {
        result = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {outShader.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(StreamVoxelRasterPush),
        }).transform([&](auto value) { outPipeline = std::move(value); });
    }
    if (!result) {
        log = std::string("StreamVoxelRasterizer: failed to create compute pipeline ") + debugName;
    }
    return result;
}

} // namespace

struct StreamVoxelRasterizer::Impl {
    Device* device = nullptr;
    std::shared_ptr<ResourceRegistry> registry;
    std::unique_ptr<ShaderModule> resetFinalizeShader;
    std::unique_ptr<ComputePipeline> resetFinalizePipeline;
    std::unique_ptr<ShaderModule> cullCompactShader;
    std::unique_ptr<ComputePipeline> cullCompactPipeline;
    std::unique_ptr<ShaderModule> raster1x1PerspShader;
    std::unique_ptr<ComputePipeline> raster1x1PerspPipeline;
    std::unique_ptr<ShaderModule> rasterMultiPerspShader;
    std::unique_ptr<ComputePipeline> rasterMultiPerspPipeline;
    std::unique_ptr<ShaderModule> raster1x1OrthoShader;
    std::unique_ptr<ComputePipeline> raster1x1OrthoPipeline;
    std::unique_ptr<ShaderModule> rasterMultiOrthoShader;
    std::unique_ptr<ComputePipeline> rasterMultiOrthoPipeline;

    std::unique_ptr<Buffer> visibleBricks;
    std::unique_ptr<Buffer> dynamicInstances;
    std::unique_ptr<Buffer> stats;
    std::unique_ptr<Buffer> indirectArgs;
    std::unique_ptr<Buffer> visibleInstances;
    std::unique_ptr<Buffer> bin1x1;
    std::unique_ptr<Buffer> binMulti;

    ResourceLease visibleBricksLease;
    ResourceLease dynamicInstancesLease;
    ResourceLease statsLease;
    ResourceLease indirectArgsLease;
    ResourceLease visibleInstancesLease;
    ResourceLease bin1x1Lease;
    ResourceLease binMultiLease;

    uint32_t visibleBrickCapacity = 0u;
    uint32_t dynamicInstanceCapacity = 0u;
    uint32_t visibleInstanceCapacity = 0u;
    uint32_t bin1x1Capacity = 0u;
    uint32_t binMultiCapacity = 0u;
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
    p.visibleBrickCapacity = std::clamp(maxVisibleBricks, 1024u, 4194304u);
    p.dynamicInstanceCapacity = std::clamp(maxDynamicAssemblyProxies, 256u, 65536u);
    p.visibleInstanceCapacity = std::max(p.dynamicInstanceCapacity + 8192u, 65536u);
    p.bin1x1Capacity = p.visibleBrickCapacity;
    p.binMultiCapacity = p.visibleBrickCapacity;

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
    auto indirectBuf = device.createBuffer({
        .size = static_cast<uint64_t>(kVoxelIndirectBufferWords) * sizeof(uint32_t),
        .structureStride = sizeof(uint32_t),
        .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    auto visInstBuf = device.createBuffer({
        .size = static_cast<uint64_t>(p.visibleInstanceCapacity) * sizeof(StreamVoxelVisibleInstance),
        .structureStride = sizeof(StreamVoxelVisibleInstance),
        .usage = BufferUsageBits::Storage,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    auto bin1x1Buf = device.createBuffer({
        .size = static_cast<uint64_t>(p.bin1x1Capacity) * sizeof(StreamVoxelBin1x1Item),
        .structureStride = sizeof(StreamVoxelBin1x1Item),
        .usage = BufferUsageBits::Storage,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    auto binMultiBuf = device.createBuffer({
        .size = static_cast<uint64_t>(p.binMultiCapacity) * sizeof(StreamVoxelBinMultiItem),
        .structureStride = sizeof(StreamVoxelBinMultiItem),
        .usage = BufferUsageBits::Storage,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    if (!vbBuf || !dynBuf || !statsBuf || !indirectBuf || !visInstBuf || !bin1x1Buf || !binMultiBuf) {
        log = "StreamVoxelRasterizer: failed to allocate device buffers";
        if (!vbBuf) { return makeError(vbBuf.error()); }
        if (!dynBuf) { return makeError(dynBuf.error()); }
        if (!statsBuf) { return makeError(statsBuf.error()); }
        if (!indirectBuf) { return makeError(indirectBuf.error()); }
        if (!visInstBuf) { return makeError(visInstBuf.error()); }
        if (!bin1x1Buf) { return makeError(bin1x1Buf.error()); }
        return makeError(binMultiBuf.error());
    }
    p.visibleBricks = std::move(*vbBuf);
    p.dynamicInstances = std::move(*dynBuf);
    p.stats = std::move(*statsBuf);
    p.indirectArgs = std::move(*indirectBuf);
    p.visibleInstances = std::move(*visInstBuf);
    p.bin1x1 = std::move(*bin1x1Buf);
    p.binMulti = std::move(*binMultiBuf);

    auto vbLease = p.registry->storageBuffer(*p.visibleBricks);
    auto dynLease = p.registry->storageBuffer(*p.dynamicInstances);
    auto statsLease = p.registry->storageBuffer(*p.stats);
    auto indirectLease = p.registry->storageBuffer(*p.indirectArgs);
    auto visInstLease = p.registry->storageBuffer(*p.visibleInstances);
    auto bin1x1Lease = p.registry->storageBuffer(*p.bin1x1);
    auto binMultiLease = p.registry->storageBuffer(*p.binMulti);
    if (!vbLease || !dynLease || !statsLease || !indirectLease ||
        !visInstLease || !bin1x1Lease || !binMultiLease) {
        log = "StreamVoxelRasterizer: failed to register storage buffer leases";
        if (!vbLease) { return makeError(vbLease.error()); }
        if (!dynLease) { return makeError(dynLease.error()); }
        if (!statsLease) { return makeError(statsLease.error()); }
        if (!indirectLease) { return makeError(indirectLease.error()); }
        if (!visInstLease) { return makeError(visInstLease.error()); }
        if (!bin1x1Lease) { return makeError(bin1x1Lease.error()); }
        return makeError(binMultiLease.error());
    }
    p.visibleBricksLease = std::move(*vbLease);
    p.dynamicInstancesLease = std::move(*dynLease);
    p.statsLease = std::move(*statsLease);
    p.indirectArgsLease = std::move(*indirectLease);
    p.visibleInstancesLease = std::move(*visInstLease);
    p.bin1x1Lease = std::move(*bin1x1Lease);
    p.binMultiLease = std::move(*binMultiLease);

    if (auto r = createVoxelComputePipeline(device, "streamVoxelResetFinalizeMain",
            "StreamVoxelRaster.resetFinalize", p.resetFinalizeShader, p.resetFinalizePipeline, log); !r) {
        return r;
    }
    if (auto r = createVoxelComputePipeline(device, "streamVoxelCullCompactMain",
            "StreamVoxelRaster.cullCompact", p.cullCompactShader, p.cullCompactPipeline, log); !r) {
        return r;
    }
    if (auto r = createVoxelComputePipeline(device, "streamVoxelRaster1x1PerspMain",
            "StreamVoxelRaster.raster1x1Persp", p.raster1x1PerspShader, p.raster1x1PerspPipeline, log); !r) {
        return r;
    }
    if (auto r = createVoxelComputePipeline(device, "streamVoxelRasterMultiPerspMain",
            "StreamVoxelRaster.rasterMultiPersp", p.rasterMultiPerspShader, p.rasterMultiPerspPipeline, log); !r) {
        return r;
    }
    if (auto r = createVoxelComputePipeline(device, "streamVoxelRaster1x1OrthoMain",
            "StreamVoxelRaster.raster1x1Ortho", p.raster1x1OrthoShader, p.raster1x1OrthoPipeline, log); !r) {
        return r;
    }
    if (auto r = createVoxelComputePipeline(device, "streamVoxelRasterMultiOrthoMain",
            "StreamVoxelRaster.rasterMultiOrtho", p.rasterMultiOrthoShader, p.rasterMultiOrthoPipeline, log); !r) {
        return r;
    }
    return {};
}

Result<> StreamVoxelRasterizer::recordResetAssemblyProxies(CommandBuffer& commands, std::string& log)
{
    auto& p = *impl_;
    if (p.resetFinalizePipeline == nullptr || p.registry == nullptr) { return {}; }
    std::vector<ResourceLease> leases{p.statsLease, p.indirectArgsLease};
    if (auto r = p.registry->bind(commands, leases); !r) {
        log = "StreamVoxelRasterizer: failed to bind leases for reset";
        return r;
    }
    StreamVoxelRasterPush push{};
    push.statsBuffer = p.statsLease.shaderIndex();
    push.indirectArgsBuffer = p.indirectArgsLease.shaderIndex();
    push.phase = 3u;
    if (auto r = commands.bindExecution(p.resetFinalizePipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    return synchronizeComputeRW(commands);
}

Result<> StreamVoxelRasterizer::recordRasterize(
    CommandBuffer& commands,
    const StreamVoxelRasterInputs& inputs,
    std::string& log)
{
    auto& p = *impl_;
    if (p.resetFinalizePipeline == nullptr || p.cullCompactPipeline == nullptr || p.registry == nullptr ||
        inputs.pixelBuffer == nullptr || inputs.viewConstantsBuffer == nullptr ||
        inputs.width == 0u || inputs.height == 0u || !inputs.voxel.hasDefinitions()) {
        return {};
    }
    const bool hasStatic = inputs.voxel.valid();
    if (!hasStatic && !inputs.hasAssemblyVoxelProxies) {
        return {};
    }

    std::vector<ResourceLease> leases{
        p.visibleBricksLease, p.dynamicInstancesLease, p.statsLease,
        p.indirectArgsLease, p.visibleInstancesLease, p.bin1x1Lease, p.binMultiLease};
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
    if (auto r = bindBuf(inputs.hzbBuffer, push.hzbBuffer); !r) { return r; }
    push.dynamicInstancesBuffer = p.dynamicInstancesLease.shaderIndex();
    push.visibleBricksBuffer = p.visibleBricksLease.shaderIndex();
    push.statsBuffer = p.statsLease.shaderIndex();
    push.indirectArgsBuffer = p.indirectArgsLease.shaderIndex();
    push.visibleInstancesBuffer = p.visibleInstancesLease.shaderIndex();
    push.bin1x1Buffer = p.bin1x1Lease.shaderIndex();
    push.binMultiBuffer = p.binMultiLease.shaderIndex();
    push.hzbMipCount = inputs.hzbBuffer != nullptr ? inputs.hzbMipCount : 0u;
    push.clusterCount = inputs.voxel.clusterCount;
    push.brickCount = inputs.voxel.brickCount;
    push.attributeCount = inputs.voxel.attributeCount;
    push.staticInstanceCount = hasStatic ? inputs.voxel.instanceCount : 0u;
    push.dynamicInstanceCapacity = p.dynamicInstanceCapacity;
    push.visibleBrickCapacity = p.visibleBrickCapacity;
    push.visibleInstanceCapacity = p.visibleInstanceCapacity;
    push.bin1x1Capacity = p.bin1x1Capacity;
    push.binMultiCapacity = p.binMultiCapacity;
    push.width = inputs.width;
    push.height = inputs.height;

    auto* frameCtx = RenderFrameContext::from(commands);
    for (Buffer* buf : {inputs.voxel.clusters, inputs.voxel.bricks, inputs.voxel.attributes,
            inputs.voxel.instances, inputs.hzbBuffer, p.visibleBricks.get(),
            p.dynamicInstances.get(), p.stats.get(), p.indirectArgs.get(),
            p.visibleInstances.get(), p.bin1x1.get(), p.binMulti.get()}) {
        if (buf == nullptr) { continue; }
        auto alloc = buf->retainAllocation();
        if (frameCtx != nullptr) { frameCtx->retain(alloc); }
        if (auto r = commands.retainResource(std::move(alloc)); !r) { return r; }
    }
    if (auto r = p.registry->bind(commands, leases); !r) {
        log = "StreamVoxelRasterizer: failed to bind descriptor leases";
        return r;
    }

    // Step 1: Reset raster counters & bin counters (preserving assemblyVoxelProxies when active)
    // and publish Pass 1 dynamic CullCompact DispatchIndirect args.
    push.phase = inputs.hasAssemblyVoxelProxies ? 0u : 3u;
    if (auto r = commands.bindExecution(p.resetFinalizePipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    if (inputs.hasAssemblyVoxelProxies) {
        const BufferBarrierDesc indirectBarrier{
            .buffer = p.indirectArgs.get(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::DrawIndirect, AccessBits::IndirectRead},
        };
        const MemoryBarrierDesc memBarrier{
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        };
        if (auto r = commands.synchronize({.buffers = {&indirectBarrier, 1}, .memory = {&memBarrier, 1}}); !r) { return r; }
    } else {
        if (auto r = synchronizeComputeRW(commands); !r) { return r; }
    }

    // Step 2 (Pass 1): Pure Instance + Brick Cull, UE6 CONSTANT_DIR_RECT projection & flat bin compaction.
    // Static (Phase 1) and Dynamic (Phase 2) append atomically to the same queues and overlap barrier-free.
    if (push.staticInstanceCount > 0u) {
        push.phase = 1u;
        const uint32_t x = std::min(push.staticInstanceCount, 65535u);
        const uint32_t y = (push.staticInstanceCount + x - 1u) / x;
        if (auto r = commands.bindExecution(p.cullCompactPipeline->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatch(x, y, 1u); !r) { return r; }
    }
    if (inputs.hasAssemblyVoxelProxies) {
        push.phase = 2u;
        if (auto r = commands.bindExecution(p.cullCompactPipeline->execution(), &push, sizeof(push)); !r) { return r; }
        auto slice = p.indirectArgs->slice({kVoxelIndirectDynCullByteOffset, 12u});
        if (!slice) { return makeError(slice.error()); }
        if (auto r = commands.dispatchIndirect(*slice); !r) { return r; }
    }
    if (auto r = synchronizeComputeRW(commands); !r) { return r; }

    // Step 3: Finalize Pass 2a (1x1) & Pass 2b (Multi) indirect args, routing to Persp or Ortho kernels.
    push.phase = 4u;
    if (auto r = commands.bindExecution(p.resetFinalizePipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    {
        const BufferBarrierDesc pass2ArgsBarrier{
            .buffer = p.indirectArgs.get(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::DrawIndirect | PipelineStageBits::ComputeShader,
                AccessBits::IndirectRead | AccessBits::ShaderRead},
        };
        if (auto r = commands.synchronize({.buffers = {&pass2ArgsBarrier, 1}}); !r) { return r; }
    }

    // Step 4 (Pass 2, P1-2): Front-to-back 2-bucket barrier-free coarse depth rasterization (Near -> Far + 1x1).
    // Inactive camera projection pair has groupCountX == 0 (hardware no-op). Near bucket launches first into
    // the warp scheduler to warm pixelBuffer L2 depth for back-layer Far + 1x1 Early-Z without draining SMs
    // (pixelBuffer depth updates are monotonic reverse-Z InterlockedMax, so barrier-free overlap is exact).
    auto dispatchPass2 = [&](ComputePipeline& pipe, uint64_t argsOffset, uint32_t bucketPhase) -> Result<> {
        push.phase = bucketPhase;
        if (auto r = commands.bindExecution(pipe.execution(), &push, sizeof(push)); !r) { return r; }
        auto slice = p.indirectArgs->slice({argsOffset, 12u});
        if (!slice) { return makeError(slice.error()); }
        return commands.dispatchIndirect(*slice);
    };
    // Bucket 0 (Near) launches first into GPU SMs; Bucket 1 (Far) + Pass 2a (1x1) overlap its tail barrier-free.
    if (auto r = dispatchPass2(*p.rasterMultiPerspPipeline, kVoxelIndirectMulti0PerspByteOffset, 0u); !r) { return r; }
    if (auto r = dispatchPass2(*p.rasterMultiOrthoPipeline, kVoxelIndirectMulti0OrthoByteOffset, 0u); !r) { return r; }
    if (auto r = dispatchPass2(*p.rasterMultiPerspPipeline, kVoxelIndirectMulti1PerspByteOffset, 1u); !r) { return r; }
    if (auto r = dispatchPass2(*p.rasterMultiOrthoPipeline, kVoxelIndirectMulti1OrthoByteOffset, 1u); !r) { return r; }
    if (auto r = dispatchPass2(*p.raster1x1PerspPipeline, kVoxelIndirect1x1PerspByteOffset, 0u); !r) { return r; }
    if (auto r = dispatchPass2(*p.raster1x1OrthoPipeline, kVoxelIndirect1x1OrthoByteOffset, 0u); !r) { return r; }

    return synchronizeVoxelOutput(commands);
}

Buffer* StreamVoxelRasterizer::visibleBricksBuffer() const { return impl_->visibleBricks.get(); }
Buffer* StreamVoxelRasterizer::dynamicInstancesBuffer() const { return impl_->dynamicInstances.get(); }
Buffer* StreamVoxelRasterizer::statsBuffer() const { return impl_->stats.get(); }
uint32_t StreamVoxelRasterizer::dynamicInstanceCapacity() const { return impl_->dynamicInstanceCapacity; }
uint32_t StreamVoxelRasterizer::visibleBrickCapacity() const { return impl_->visibleBrickCapacity; }
uint32_t StreamVoxelRasterizer::dynamicInstancesHandle() const { return impl_->dynamicInstancesLease.shaderIndex(); }
uint32_t StreamVoxelRasterizer::statsHandle() const { return impl_->statsLease.shaderIndex(); }

} // namespace metallic::render
