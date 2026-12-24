#include "Runtime/Render/Shadow/StreamPatchVSMRasterizer.h"

#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace metallic::render {
namespace {

Result<> synchronizeVSMPatchCompute(CommandBuffer& commands)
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

struct StreamPatchVSMRasterizer::Impl {
    Device* device = nullptr;
    std::shared_ptr<ResourceRegistry> registry;
    std::unique_ptr<ShaderModule> computeShader;
    std::unique_ptr<ComputePipeline> computePipeline;
    std::unique_ptr<ShaderModule> meshShader;
    std::unique_ptr<ShaderModule> fragShader;
    std::unique_ptr<GraphicsPipeline> graphicsPipeline;
    std::unique_ptr<Buffer> workItems;
    std::unique_ptr<Buffer> drawIndirect;
    std::unique_ptr<Buffer> stats;
    ResourceLease workItemsLease;
    ResourceLease drawIndirectLease;
    ResourceLease statsLease;
    uint32_t workItemCapacity = 0u;
    bool sharedPhysicalPool = false;
    StreamPatchVSMPush lastPush{};
    std::vector<ResourceLease> activeLeases;
};

StreamPatchVSMRasterizer::StreamPatchVSMRasterizer() : impl_(std::make_unique<Impl>()) {}
StreamPatchVSMRasterizer::~StreamPatchVSMRasterizer() = default;

Result<> StreamPatchVSMRasterizer::initialize(
    Device& device,
    std::shared_ptr<ResourceRegistry> registry,
    bool sharedPhysicalPool,
    uint32_t maxWorkItems,
    std::string& log)
{
    auto& p = *impl_;
    p.device = &device;
    p.registry = std::move(registry);
    p.sharedPhysicalPool = sharedPhysicalPool;
    p.workItemCapacity = std::clamp(maxWorkItems, 1024u, 65535u);

    auto itemsBuf = device.createBuffer({
        .size = static_cast<uint64_t>(p.workItemCapacity) * sizeof(StreamPatchVSMWorkItem),
        .structureStride = sizeof(StreamPatchVSMWorkItem),
        .usage = BufferUsageBits::Storage,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    auto indirectBuf = device.createBuffer({
        .size = sizeof(uint32_t) * 8u,
        .structureStride = sizeof(uint32_t) * 4u,
        .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect | BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    auto statsBuf = device.createBuffer({
        .size = sizeof(StreamPatchVSMStats),
        .structureStride = sizeof(StreamPatchVSMStats),
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    if (!itemsBuf || !indirectBuf || !statsBuf) {
        log = "StreamPatchVSMRasterizer: failed to allocate buffers";
        return makeError(!itemsBuf ? itemsBuf.error() : !indirectBuf ? indirectBuf.error() : statsBuf.error());
    }
    p.workItems = std::move(*itemsBuf);
    p.drawIndirect = std::move(*indirectBuf);
    p.stats = std::move(*statsBuf);

    auto itemsLease = p.registry->storageBuffer(*p.workItems);
    auto indirectLease = p.registry->storageBuffer(*p.drawIndirect);
    auto statsLease = p.registry->storageBuffer(*p.stats);
    if (!itemsLease || !indirectLease || !statsLease) {
        log = "StreamPatchVSMRasterizer: failed to register storage buffer leases";
        return makeError(!itemsLease ? itemsLease.error() : !indirectLease ? indirectLease.error() : statsLease.error());
    }
    p.workItemsLease = std::move(*itemsLease);
    p.drawIndirectLease = std::move(*indirectLease);
    p.statsLease = std::move(*statsLease);

    const std::vector<SlangMacroDefine> macros{
        {"VSM_SHARED_PHYSICAL_POOL", sharedPhysicalPool ? "1" : "0"}};
    auto compileEntry = [&](const char* entry, ShaderCompileResult& out) -> Result<> {
        return ShaderRegistry::instance().getShader({
            .moduleName = "Features/VirtualShadowMaps/StreamPatchVSM",
            .entryPointName = entry,
            .searchPath = PROJECT_SOURCE_DIR "/Shaders",
            .macroDefines = macros,
        }, out.diagnostics).transform([&](auto value) { out = std::move(value); });
    };

    ShaderCompileResult csCompiled, msCompiled, fsCompiled;
    if (auto r = compileEntry("vsmPatchBuildWorkMain", csCompiled); !r) { log = csCompiled.diagnostics; return r; }
    if (auto r = compileEntry("vsmPatchShadowMeshMain", msCompiled); !r) { log = msCompiled.diagnostics; return r; }
    if (auto r = compileEntry("vsmPatchShadowFragMain", fsCompiled); !r) { log = fsCompiled.diagnostics; return r; }

    auto r = ShaderRegistry::instance().getShaderModule(device, {
        .spirv = csCompiled.spirv, .debugName = "StreamPatchVSM.BuildWork",
    }).transform([&](auto v) { p.computeShader = std::move(v); });
    if (r) {
        r = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {p.computeShader.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(StreamPatchVSMPush),
        }).transform([&](auto v) { p.computePipeline = std::move(v); });
    }
    if (r) {
        r = ShaderRegistry::instance().getShaderModule(device, {
            .spirv = msCompiled.spirv, .debugName = "StreamPatchVSM.ShadowMesh",
        }).transform([&](auto v) { p.meshShader = std::move(v); });
    }
    if (r) {
        r = ShaderRegistry::instance().getShaderModule(device, {
            .spirv = fsCompiled.spirv, .debugName = "StreamPatchVSM.ShadowFrag",
        }).transform([&](auto v) { p.fragShader = std::move(v); });
    }
    if (r) {
        r = ShaderRegistry::instance().getGraphicsPipeline(device, {
            .meshShader = {p.meshShader.get(), "main"},
            .fragmentShader = {p.fragShader.get(), "main"},
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None, .frontFace = FrontFace::CounterClockwise},
            .depthStencil = {
                .depthTestEnable = true,
                .depthWriteEnable = true,
                .depthCompareOp = CompareOp::GreaterEqual,
            },
            .usesBindlessHeap = true,
        }).transform([&](auto v) { p.graphicsPipeline = std::move(v); });
    }
    if (!r) {
        log = "StreamPatchVSMRasterizer: pipeline initialization failed";
    }
    return r;
}

Result<> StreamPatchVSMRasterizer::recordBuildWork(
    CommandBuffer& commands,
    const StreamPatchVSMInputs& inputs,
    std::string& log)
{
    auto& p = *impl_;
    if (p.device == nullptr || p.registry == nullptr || p.computePipeline == nullptr ||
        !inputs.patches.valid() || inputs.projections == nullptr || inputs.pages == nullptr ||
        inputs.physicalPagesX == 0u || inputs.physicalPagesY == 0u || inputs.pageSize == 0u) {
        log = "StreamPatchVSMRasterizer::recordBuildWork invalid inputs";
        return makeError(Error::InvalidArgument);
    }

    p.activeLeases.clear();
    p.activeLeases.reserve(16);
    p.activeLeases.push_back(p.workItemsLease);
    p.activeLeases.push_back(p.drawIndirectLease);
    p.activeLeases.push_back(p.statsLease);

    auto bindBuf = [&](Buffer* buf, uint32_t& outHandle) -> Result<> {
        if (buf == nullptr) { outHandle = UINT32_MAX; return {}; }
        auto lease = p.registry->storageBuffer(*buf);
        if (!lease) { return makeError(lease.error()); }
        outHandle = lease->shaderIndex();
        p.activeLeases.push_back(std::move(*lease));
        return {};
    };

    StreamPatchVSMPush push{};
    if (auto r = bindBuf(inputs.patches.candidates, push.candidatesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.patches.instances, push.instancesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.patches.pages, push.pageBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.patches.pageTable, push.pageTableBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.patches.tessellation, push.tessellationBuffer); !r) { return r; }
    if (inputs.patches.skinning.valid()) {
        if (auto r = bindBuf(inputs.patches.skinning.instances, push.skinInstancesBuffer); !r) { return r; }
        if (auto r = bindBuf(inputs.patches.skinning.bones, push.skinBonesBuffer); !r) { return r; }
        if (auto r = bindBuf(inputs.patches.skinning.weights, push.skinWeightsBuffer); !r) { return r; }
        if (auto r = bindBuf(inputs.patches.skinning.pageTable, push.skinPageTableBuffer); !r) { return r; }
    } else {
        push.skinInstancesBuffer = UINT32_MAX;
        push.skinBonesBuffer = UINT32_MAX;
        push.skinWeightsBuffer = UINT32_MAX;
        push.skinPageTableBuffer = UINT32_MAX;
    }
    if (auto r = bindBuf(inputs.projections, push.projectionsBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.pages, push.pagesBuffer); !r) { return r; }

    push.workItemsBuffer = p.workItemsLease.shaderIndex();
    push.drawIndirectBuffer = p.drawIndirectLease.shaderIndex();
    push.statsBuffer = p.statsLease.shaderIndex();
    push.candidateCount = inputs.patches.candidateCount;
    push.pageWordCount = inputs.patches.pageWordCount;
    push.workItemCapacity = p.workItemCapacity;
    push.clipmapCount = inputs.clipmapCount;
    push.physicalPagesX = inputs.physicalPagesX;
    push.physicalPagesY = inputs.physicalPagesY;
    push.physicalPageCount = inputs.physicalPageCount;
    push.pageSize = inputs.pageSize;
    push.totalPages = inputs.totalPages;
    push.dirtyBitMask = inputs.dirtyBitMask;

    const uint32_t texelQ = std::clamp(
        static_cast<uint32_t>(std::round(inputs.patches.targetShadowTexels * 256.0f)), 128u, 65535u);
    const uint32_t maxDepth = std::clamp(inputs.patches.maxSplitDepth, 0u, 5u);
    const uint32_t maxFactor = std::clamp(inputs.patches.maxFactor, 1u, 8u);
    push.packedParams = texelQ | (maxDepth << 16u) | (maxFactor << 24u);
    p.lastPush = push;

    auto* frameCtx = RenderFrameContext::from(commands);
    for (Buffer* buf : {inputs.patches.candidates, inputs.patches.instances, inputs.patches.pages,
            inputs.patches.pageTable, inputs.patches.tessellation,
            inputs.patches.skinning.instances, inputs.patches.skinning.bones,
            inputs.patches.skinning.weights, inputs.patches.skinning.pageTable,
            inputs.projections, inputs.pages,
            p.workItems.get(), p.drawIndirect.get(), p.stats.get()}) {
        if (buf == nullptr) { continue; }
        auto alloc = buf->retainAllocation();
        if (frameCtx != nullptr) { frameCtx->retain(alloc); }
        if (auto r = commands.retainResource(std::move(alloc)); !r) { return r; }
    }
    if (frameCtx != nullptr) {
        frameCtx->retain(std::make_shared<std::vector<ResourceLease>>(p.activeLeases));
    }

    if (auto r = p.registry->bind(commands, p.activeLeases); !r) {
        log = "StreamPatchVSMRasterizer: failed to bind descriptor leases";
        return r;
    }

    // Phase 0: Reset drawIndirect & stats.
    push.phase = 0u;
    if (auto r = commands.bindExecution(p.computePipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    if (auto r = synchronizeVSMPatchCompute(commands); !r) { return r; }

    // Phase 1: Build adaptive per-dirty-page displaced shadow work items.
    push.phase = 1u;
    if (auto r = commands.bindExecution(p.computePipeline->execution(), &push, sizeof(push)); !r) { return r; }
    const uint32_t gx = std::min(inputs.patches.candidateCount, 65535u);
    const uint32_t gy = (inputs.patches.candidateCount + gx - 1u) / gx;
    if (auto r = commands.dispatch(gx, gy, 1u); !r) { return r; }
    if (auto r = synchronizeVSMPatchCompute(commands); !r) { return r; }

    // Phase 2: Clamp indirect workgroup count.
    push.phase = 2u;
    if (auto r = commands.bindExecution(p.computePipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    return synchronizeVSMPatchCompute(commands);
}

Result<> StreamPatchVSMRasterizer::recordDraw(
    CommandBuffer& commands,
    const StreamPatchVSMInputs&,
    std::string& log)
{
    auto& p = *impl_;
    if (p.graphicsPipeline == nullptr || p.drawIndirect == nullptr) {
        log = "StreamPatchVSMRasterizer::recordDraw not initialized";
        return makeError(Error::InvalidArgument);
    }
    if (auto r = p.registry->bind(commands, p.activeLeases); !r) { return r; }
    if (auto r = commands.bindExecution(p.graphicsPipeline->execution(), &p.lastPush, sizeof(p.lastPush)); !r) {
        return r;
    }
    auto args = p.drawIndirect->slice({0u, 12u});
    if (!args) { return makeError(args.error()); }
    return commands.drawMeshTasksIndirect(*args);
}

Buffer* StreamPatchVSMRasterizer::statsBuffer() const
{
    return impl_->stats.get();
}

Buffer* StreamPatchVSMRasterizer::drawIndirectBuffer() const
{
    return impl_->drawIndirect.get();
}

} // namespace metallic::render
