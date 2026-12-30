#include "Runtime/Render/Shadow/StreamVoxelVSMRasterizer.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "../../../../Shaders/Interop/StreamVoxel.h"

#include <algorithm>
#include <vector>

namespace metallic::render {
namespace {

Result<> synchronizeVSMVoxelCompute(CommandBuffer& commands)
{
    const MemoryBarrierDesc barrier{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader | PipelineStageBits::DrawIndirect |
                  PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader,
            AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::IndirectRead},
    };
    return commands.synchronize({.memory = {&barrier, 1}});
}

} // namespace

struct StreamVoxelVSMRasterizer::Impl {
    Device* device = nullptr;
    std::shared_ptr<ResourceRegistry> registry;
    std::unique_ptr<ShaderModule> computeShader;
    std::unique_ptr<ComputePipeline> computePipeline;
    std::unique_ptr<ShaderModule> meshShader;
    std::unique_ptr<ShaderModule> fragShader;
    std::unique_ptr<GraphicsPipeline> graphicsPipeline;
    std::unique_ptr<Buffer> workQuads;
    std::unique_ptr<Buffer> drawIndirect;
    ResourceLease workQuadsLease;
    ResourceLease drawIndirectLease;
    uint32_t workQuadCapacity = 0u;
    bool sharedPhysicalPool = false;
    StreamVoxelVSMShadowPush lastPush{};
    std::vector<ResourceLease> activeLeases;
};

StreamVoxelVSMRasterizer::StreamVoxelVSMRasterizer() : impl_(std::make_unique<Impl>()) {}
StreamVoxelVSMRasterizer::~StreamVoxelVSMRasterizer() = default;

Result<> StreamVoxelVSMRasterizer::initialize(
    Device& device,
    std::shared_ptr<ResourceRegistry> registry,
    bool sharedPhysicalPool,
    uint32_t maxWorkQuads,
    std::string& log)
{
    auto& p = *impl_;
    p.device = &device;
    p.registry = std::move(registry);
    p.sharedPhysicalPool = sharedPhysicalPool;
    p.workQuadCapacity = std::clamp(maxWorkQuads, 1024u, 65535u * 16u);

    auto quadsBuf = device.createBuffer({
        .size = static_cast<uint64_t>(p.workQuadCapacity) * sizeof(StreamVoxelVSMQuad),
        .structureStride = sizeof(StreamVoxelVSMQuad),
        .usage = BufferUsageBits::Storage,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    auto indirectBuf = device.createBuffer({
        .size = sizeof(uint32_t) * 8u, // [0]: VkDrawMeshTasksIndirectCommandEXT + rawCount, [1]: overflow
        .structureStride = sizeof(uint32_t) * 4u,
        .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect | BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    if (!quadsBuf || !indirectBuf) {
        log = "StreamVoxelVSMRasterizer: failed to allocate work/indirect buffers";
        return makeError(!quadsBuf ? quadsBuf.error() : indirectBuf.error());
    }
    p.workQuads = std::move(*quadsBuf);
    p.drawIndirect = std::move(*indirectBuf);

    auto quadsLease = p.registry->storageBuffer(*p.workQuads);
    auto indirectLease = p.registry->storageBuffer(*p.drawIndirect);
    if (!quadsLease || !indirectLease) {
        log = "StreamVoxelVSMRasterizer: failed to register storage buffer leases";
        return makeError(!quadsLease ? quadsLease.error() : indirectLease.error());
    }
    p.workQuadsLease = std::move(*quadsLease);
    p.drawIndirectLease = std::move(*indirectLease);

    const std::vector<SlangMacroDefine> macros{
        {"VSM_SHARED_PHYSICAL_POOL", sharedPhysicalPool ? "1" : "0"}};
    auto compileEntry = [&](const char* entry, ShaderCompileResult& out) -> Result<> {
        return ShaderRegistry::instance().getShader({
            .moduleName = "Features/VirtualShadowMaps/StreamVoxelVSM",
            .entryPointName = entry,
            .searchPath = PROJECT_SOURCE_DIR "/Shaders",
            .macroDefines = macros,
        }, out.diagnostics).transform([&](auto value) { out = std::move(value); });
    };

    ShaderCompileResult csCompiled, msCompiled, fsCompiled;
    if (auto r = compileEntry("vsmVoxelBuildWorkMain", csCompiled); !r) { log = csCompiled.diagnostics; return r; }
    if (auto r = compileEntry("vsmVoxelShadowMeshMain", msCompiled); !r) { log = msCompiled.diagnostics; return r; }
    if (auto r = compileEntry("vsmVoxelShadowFragMain", fsCompiled); !r) { log = fsCompiled.diagnostics; return r; }

    auto r = ShaderRegistry::instance().getShaderModule(device, {
        .spirv = csCompiled.spirv, .debugName = "StreamVoxelVSM.vsmVoxelBuildWorkMain",
    }).transform([&](auto v) { p.computeShader = std::move(v); });
    if (r) {
        r = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {p.computeShader.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(StreamVoxelVSMShadowPush),
        }).transform([&](auto v) { p.computePipeline = std::move(v); });
    }
    if (r) {
        r = ShaderRegistry::instance().getShaderModule(device, {
            .spirv = msCompiled.spirv, .debugName = "StreamVoxelVSM.vsmVoxelShadowMeshMain",
        }).transform([&](auto v) { p.meshShader = std::move(v); });
    }
    if (r) {
        r = ShaderRegistry::instance().getShaderModule(device, {
            .spirv = fsCompiled.spirv, .debugName = "StreamVoxelVSM.vsmVoxelShadowFragMain",
        }).transform([&](auto v) { p.fragShader = std::move(v); });
    }
    if (r) {
        r = ShaderRegistry::instance().getGraphicsPipeline(device, {
            .meshShader = {p.meshShader.get(), "main"},
            .fragmentShader = {p.fragShader.get(), "main"},
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {
                .depthTestEnable = true,
                .depthWriteEnable = true,
                .depthCompareOp = CompareOp::GreaterEqual,
            },
            .usesBindlessHeap = true,
        }).transform([&](auto v) { p.graphicsPipeline = std::move(v); });
    }
    if (!r) {
        log = "StreamVoxelVSMRasterizer: failed to create compute/graphics pipelines";
    }
    return r;
}

Result<> StreamVoxelVSMRasterizer::recordBuildWork(
    CommandBuffer& commands,
    const StreamVoxelVSMInputs& inputs,
    std::string& log)
{
    auto& p = *impl_;
    if (p.computePipeline == nullptr || p.registry == nullptr ||
        !inputs.voxels.valid() || inputs.projections == nullptr || inputs.pages == nullptr) {
        return {};
    }

    p.activeLeases.clear();
    p.activeLeases.push_back(p.workQuadsLease);
    p.activeLeases.push_back(p.drawIndirectLease);
    auto bindBuf = [&](Buffer* buf, uint32_t& outHandle) -> Result<> {
        if (buf == nullptr) { outHandle = UINT32_MAX; return {}; }
        auto lease = p.registry->storageBuffer(*buf);
        if (!lease) { return makeError(lease.error()); }
        outHandle = lease->shaderIndex();
        p.activeLeases.push_back(std::move(*lease));
        return {};
    };

    StreamVoxelVSMShadowPush push{};
    if (auto r = bindBuf(inputs.voxels.clusters, push.clustersBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.voxels.bricks, push.bricksBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.voxels.instances, push.instancesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.voxels.dynamicInstances, push.dynamicInstancesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.voxels.stats, push.voxelStatsBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.voxels.assemblies, push.assembliesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.voxels.assemblyInstances, push.assemblyInstancesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.projections, push.projectionsBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.pages, push.pagesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.statistics, push.statisticsBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.owners, push.ownersBuffer); !r) { return r; }
    push.pageHierarchyOffset = inputs.owners != nullptr ? inputs.pageHierarchyOffset : 0u;
    push.pageHierarchyLevelWords = inputs.owners != nullptr ? inputs.pageHierarchyLevelWords : 0u;
    push.workQuadsBuffer = p.workQuadsLease.shaderIndex();
    push.drawIndirectBuffer = p.drawIndirectLease.shaderIndex();
    push.clusterCount = inputs.voxels.clusterCount;
    push.brickCount = inputs.voxels.brickCount;
    push.staticInstanceCount = inputs.voxels.staticInstanceCount;
    push.dynamicInstanceCapacity = inputs.voxels.dynamicInstanceCapacity;
    push.assemblyCount = inputs.voxels.assemblyCount;
    push.assemblyInstanceCount = inputs.voxels.assemblyInstanceCount;
    push.workQuadCapacity = p.workQuadCapacity;
    push.clipmapCount = inputs.clipmapCount;
    push.virtualPagesPerAxis = inputs.virtualPagesPerAxis;
    push.physicalPagesX = inputs.physicalPagesX;
    push.physicalPagesY = inputs.physicalPagesY;
    push.physicalPageCount = inputs.physicalPageCount;
    push.pageSize = inputs.pageSize;
    push.totalPages = inputs.totalPages;
    push.dirtyBitMask = inputs.dirtyBitMask;
    push.sharedPhysicalPool = p.sharedPhysicalPool ? 1u : 0u;
    p.lastPush = push;

    auto* frameCtx = RenderFrameContext::from(commands);
    for (Buffer* buf : {inputs.voxels.clusters, inputs.voxels.bricks, inputs.voxels.instances,
             inputs.voxels.dynamicInstances, inputs.voxels.stats, inputs.voxels.assemblies,
             inputs.voxels.assemblyInstances, inputs.projections, inputs.pages,
             inputs.statistics, inputs.owners,
             p.workQuads.get(), p.drawIndirect.get()}) {
        if (buf == nullptr) { continue; }
        auto alloc = buf->retainAllocation();
        if (frameCtx != nullptr) { frameCtx->retain(alloc); }
        if (auto r = commands.retainResource(std::move(alloc)); !r) { return r; }
    }
    if (auto r = p.registry->bind(commands, p.activeLeases); !r) {
        log = "StreamVoxelVSMRasterizer: failed to bind descriptor leases";
        return r;
    }

    commands.hostWriteBarrier();
    const BufferBarrierDesc reuseBarriers[]{
        {.buffer = p.workQuads.get(),
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}},
        {.buffer = p.drawIndirect.get(),
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}}};
    if (auto r = commands.synchronize({.buffers = reuseBarriers}); !r) { return r; }

    // Phase 0: Reset drawIndirect command & overflow counter.
    push.phase = 0u;
    if (auto r = commands.bindExecution(p.computePipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    if (auto r = synchronizeVSMVoxelCompute(commands); !r) { return r; }

    // Phase 1: Build VSM dirty-page quads for explicit StreamVoxelInstance[].
    if (push.staticInstanceCount > 0u && push.instancesBuffer != UINT32_MAX) {
        push.phase = 1u;
        const uint32_t x = std::min(push.staticInstanceCount, 65535u);
        const uint32_t y = (push.staticInstanceCount + x - 1u) / x;
        if (auto r = commands.bindExecution(p.computePipeline->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatch(x, y, 1u); !r) { return r; }
        if (auto r = synchronizeVSMVoxelCompute(commands); !r) { return r; }
    }

    // Phase 2: Build VSM dirty-page quads for voxel-backed Nanite Assemblies (or legacy dynamic proxies).
    if (push.assemblyInstanceCount > 0u && push.assembliesBuffer != UINT32_MAX &&
        push.assemblyInstancesBuffer != UINT32_MAX) {
        push.phase = 2u;
        const uint32_t x = std::min(push.assemblyInstanceCount, 65535u);
        const uint32_t y = (push.assemblyInstanceCount + x - 1u) / x;
        if (auto r = commands.bindExecution(p.computePipeline->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatch(x, y, 1u); !r) { return r; }
        if (auto r = synchronizeVSMVoxelCompute(commands); !r) { return r; }
    } else if (inputs.voxels.hasAssemblyProxies && push.dynamicInstancesBuffer != UINT32_MAX &&
        push.voxelStatsBuffer != UINT32_MAX && push.dynamicInstanceCapacity > 0u) {
        push.phase = 2u;
        const uint32_t dispatchCount = std::min(push.dynamicInstanceCapacity, 4096u);
        if (auto r = commands.bindExecution(p.computePipeline->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatch(dispatchCount, 1u, 1u); !r) { return r; }
        if (auto r = synchronizeVSMVoxelCompute(commands); !r) { return r; }
    }

    // Phase 3: Finalize indirect mesh workgroup count (16 quads/WG) and publish to DrawIndirect + Mesh/Frag.
    push.phase = 3u;
    if (auto r = commands.bindExecution(p.computePipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    return synchronizeVSMVoxelCompute(commands);
}

Result<> StreamVoxelVSMRasterizer::recordDraw(
    CommandBuffer& commands,
    const StreamVoxelVSMInputs& inputs,
    std::string& log)
{
    auto& p = *impl_;
    if (p.graphicsPipeline == nullptr || p.registry == nullptr || !inputs.voxels.valid()) {
        return {};
    }
    if (auto r = p.registry->bind(commands, p.activeLeases); !r) {
        log = "StreamVoxelVSMRasterizer: failed to bind draw leases";
        return r;
    }
    if (auto r = commands.bindExecution(p.graphicsPipeline->execution(), &p.lastPush, sizeof(p.lastPush)); !r) {
        return r;
    }
    auto args = p.drawIndirect->slice({0u, 12u});
    if (!args) { return makeError(args.error()); }
    return commands.drawMeshTasksIndirect(*args);
}

Buffer* StreamVoxelVSMRasterizer::drawIndirectBuffer() const { return impl_->drawIndirect.get(); }

} // namespace metallic::render
