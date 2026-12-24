#include "Runtime/Render/Streamer/StreamPatchDiceRasterizer.h"

#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <algorithm>
#include <vector>

namespace metallic::render {

struct StreamPatchDiceRasterizer::Impl {
    Device* device = nullptr;
    std::shared_ptr<ResourceRegistry> registry;

    std::unique_ptr<ShaderModule> clearShader;
    std::unique_ptr<ShaderModule> prepareShader;
    std::unique_ptr<ShaderModule> swDiceShader;
    std::unique_ptr<ShaderModule> hwMeshShader;
    std::unique_ptr<ShaderModule> hwFragShader;
    std::unique_ptr<ShaderModule> resolveVertShader;
    std::unique_ptr<ShaderModule> resolveFragShader;

    std::unique_ptr<ComputePipeline> clearPipeline;
    std::unique_ptr<ComputePipeline> preparePipeline;
    std::unique_ptr<ComputePipeline> swDicePipeline;
    std::unique_ptr<GraphicsPipeline> hwMeshPipeline;
    std::unique_ptr<GraphicsPipeline> resolvePipeline;

    std::unique_ptr<Buffer> swLeafIndices;
    std::unique_ptr<Buffer> hwLeafIndices;
    std::unique_ptr<Buffer> diceIndirect;
    std::unique_ptr<Buffer> diceStats;
    std::unique_ptr<Buffer> swPixelBuffer;

    ResourceLease swLeafIndicesLease;
    ResourceLease hwLeafIndicesLease;
    ResourceLease diceIndirectLease;
    ResourceLease diceStatsLease;
    ResourceLease swPixelBufferLease;

    uint32_t leafCapacity = 0u;
    uint64_t swPixelCapacity = 0ull;

    Result<> ensurePixelBuffer(CommandBuffer& commands, uint32_t width, uint32_t height, std::string& log)
    {
        const uint64_t needed = uint64_t(width) * uint64_t(height);
        if (needed == 0ull) { return makeError(Error::InvalidArgument); }
        if (swPixelBuffer && swPixelCapacity >= needed) { return {}; }

        const uint64_t allocPixels = std::max(needed, swPixelCapacity * 2ull);
        auto buf = device->createBuffer({
            .size = allocPixels * sizeof(uint64_t),
            .structureStride = sizeof(uint64_t),
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!buf) {
            log = "StreamPatchDiceRasterizer: failed to allocate swPixelBuffer";
            return makeError(buf.error());
        }
        auto lease = registry->storageBuffer(**buf);
        if (!lease) {
            log = "StreamPatchDiceRasterizer: failed to lease swPixelBuffer";
            return makeError(lease.error());
        }
        if (swPixelBuffer) {
            if (auto* frameCtx = RenderFrameContext::from(commands)) {
                frameCtx->retain(std::shared_ptr<Buffer>(std::move(swPixelBuffer)));
            }
        }
        swPixelBuffer = std::move(*buf);
        swPixelBufferLease = std::move(*lease);
        swPixelCapacity = allocPixels;
        return {};
    }
};

StreamPatchDiceRasterizer::StreamPatchDiceRasterizer()
    : impl_(std::make_unique<Impl>())
{
}

StreamPatchDiceRasterizer::~StreamPatchDiceRasterizer() = default;

Result<> StreamPatchDiceRasterizer::initialize(
    Device& device,
    std::shared_ptr<ResourceRegistry> registry,
    uint32_t leafCapacity,
    std::string& log)
{
    if (!device.capabilities().shaderBufferInt64Atomics) {
        log = "StreamPatchDiceRasterizer: requires shaderBufferInt64Atomics";
        return makeError(Error::Unsupported);
    }

    auto& p = *impl_;
    p.device = &device;
    p.registry = std::move(registry);
    p.leafCapacity = std::clamp(leafCapacity, 4096u, 4194304u);

    auto createDevBuf = [&](uint64_t bytes, uint32_t stride, BufferUsageBits extra,
                            std::unique_ptr<Buffer>& outBuf, ResourceLease& outLease, const char* label) -> Result<> {
        auto buf = device.createBuffer({
            .size = bytes,
            .structureStride = stride,
            .usage = BufferUsageBits::Storage | extra,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!buf) {
            log = std::string("StreamPatchDiceRasterizer: failed to allocate ") + label;
            return makeError(buf.error());
        }
        auto lease = p.registry->storageBuffer(**buf);
        if (!lease) {
            log = std::string("StreamPatchDiceRasterizer: failed to lease ") + label;
            return makeError(lease.error());
        }
        outBuf = std::move(*buf);
        outLease = std::move(*lease);
        return {};
    };

    if (auto r = createDevBuf(uint64_t(p.leafCapacity) * sizeof(uint32_t), sizeof(uint32_t),
            BufferUsageBits::None, p.swLeafIndices, p.swLeafIndicesLease, "swLeafIndices"); !r) { return r; }
    if (auto r = createDevBuf(uint64_t(p.leafCapacity) * sizeof(uint32_t), sizeof(uint32_t),
            BufferUsageBits::None, p.hwLeafIndices, p.hwLeafIndicesLease, "hwLeafIndices"); !r) { return r; }
    if (auto r = createDevBuf(6u * sizeof(uint32_t), sizeof(uint32_t),
            BufferUsageBits::Indirect | BufferUsageBits::TransferSource,
            p.diceIndirect, p.diceIndirectLease, "diceIndirect"); !r) { return r; }
    if (auto r = createDevBuf(sizeof(StreamPatchDiceStats), sizeof(StreamPatchDiceStats),
            BufferUsageBits::TransferSource, p.diceStats, p.diceStatsLease, "diceStats"); !r) { return r; }

    auto compileModule = [&](const char* entry, const char* debugName,
                             std::unique_ptr<ShaderModule>& outMod) -> Result<> {
        ShaderCompileResult compiled;
        auto r = ShaderRegistry::instance().getShader({
            .moduleName = "Features/GPUDriven/StreamPatchDice",
            .entryPointName = entry,
            .searchPath = PROJECT_SOURCE_DIR "/Shaders",
        }, compiled.diagnostics).transform([&](auto v) { compiled = std::move(v); });
        if (!r) { log = compiled.diagnostics; return r; }
        r = ShaderRegistry::instance().getShaderModule(device, {
            .spirv = compiled.spirv,
            .debugName = debugName,
        }).transform([&](auto v) { outMod = std::move(v); });
        if (!r) { log = std::string("StreamPatchDiceRasterizer: shader module failed for ") + entry; }
        return r;
    };

    auto compileCompute = [&](const char* entry, const char* debugName,
                              std::unique_ptr<ShaderModule>& outMod,
                              std::unique_ptr<ComputePipeline>& outPipe) -> Result<> {
        if (auto r = compileModule(entry, debugName, outMod); !r) { return r; }
        auto r = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {outMod.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(StreamPatchDicePush),
        }).transform([&](auto v) { outPipe = std::move(v); });
        if (!r) { log = std::string("StreamPatchDiceRasterizer: compute pipeline failed for ") + entry; }
        return r;
    };

    if (auto r = compileCompute("streamPatchDiceClearMain", "StreamPatchDice.Clear",
            p.clearShader, p.clearPipeline); !r) { return r; }
    if (auto r = compileCompute("streamPatchDicePrepareMain", "StreamPatchDice.Prepare",
            p.prepareShader, p.preparePipeline); !r) { return r; }
    if (auto r = compileCompute("streamPatchDiceSwMain", "StreamPatchDice.SwDice",
            p.swDiceShader, p.swDicePipeline); !r) { return r; }

    if (auto r = compileModule("streamPatchDiceHwMeshMain", "StreamPatchDice.HwMesh", p.hwMeshShader); !r) { return r; }
    if (auto r = compileModule("streamPatchDiceHwFragMain", "StreamPatchDice.HwFrag", p.hwFragShader); !r) { return r; }
    if (auto r = compileModule("streamPatchDiceResolveVertMain", "StreamPatchDice.ResolveVert", p.resolveVertShader); !r) { return r; }
    if (auto r = compileModule("streamPatchDiceResolveFragMain", "StreamPatchDice.ResolveFrag", p.resolveFragShader); !r) { return r; }

    auto hwPipeRes = ShaderRegistry::instance().getGraphicsPipeline(device, GraphicsPipelineDesc{
        .meshShader = {p.hwMeshShader.get()},
        .fragmentShader = {p.hwFragShader.get()},
        .colorFormats = {Format::R32Uint, Format::RGBA32Sfloat, Format::RGBA8Unorm},
        .colorAttachmentCount = 3u,
        .depthStencilFormat = Format::D32Sfloat,
        .rasterization = RasterizationState{
            .cullMode = CullMode::None,
            .frontFace = FrontFace::CounterClockwise,
        },
        .depthStencil = DepthStencilState{
            .depthTestEnable = true,
            .depthWriteEnable = true,
            .depthCompareOp = CompareOp::GreaterEqual,
        },
        .usesBindlessHeap = true,
    });
    if (!hwPipeRes) {
        log = "StreamPatchDiceRasterizer: HW Mesh graphics pipeline failed";
        return makeError(hwPipeRes.error());
    }
    p.hwMeshPipeline = std::move(*hwPipeRes);

    auto resolvePipeRes = ShaderRegistry::instance().getGraphicsPipeline(device, GraphicsPipelineDesc{
        .vertexShader = {p.resolveVertShader.get()},
        .fragmentShader = {p.resolveFragShader.get()},
        .colorFormats = {Format::R32Uint, Format::RGBA32Sfloat, Format::RGBA8Unorm},
        .colorAttachmentCount = 3u,
        .depthStencilFormat = Format::D32Sfloat,
        .rasterization = RasterizationState{
            .cullMode = CullMode::None,
            .frontFace = FrontFace::CounterClockwise,
        },
        .depthStencil = DepthStencilState{
            .depthTestEnable = true,
            .depthWriteEnable = true,
            .depthCompareOp = CompareOp::GreaterEqual,
        },
        .usesBindlessHeap = true,
    });
    if (!resolvePipeRes) {
        log = "StreamPatchDiceRasterizer: SW Resolve graphics pipeline failed";
        return makeError(resolvePipeRes.error());
    }
    p.resolvePipeline = std::move(*resolvePipeRes);

    return {};
}

Result<> StreamPatchDiceRasterizer::recordRasterize(
    CommandBuffer& commands,
    const StreamPatchDiceInputs& inputs,
    std::string& log)
{
    auto& p = *impl_;
    if (p.device == nullptr || p.registry == nullptr ||
        inputs.visibleRecords == nullptr || inputs.activeGroups == nullptr ||
        inputs.pageBuffer == nullptr || inputs.pageTable == nullptr ||
        inputs.streamParams == nullptr || inputs.tessellationBuffer == nullptr ||
        inputs.viewConstants == nullptr || inputs.visibleLeaves == nullptr ||
        inputs.splitStats == nullptr || inputs.visibilityTexture == nullptr ||
        inputs.visibilityView == nullptr || inputs.domainTexture == nullptr ||
        inputs.domainView == nullptr || inputs.colorTexture == nullptr ||
        inputs.colorView == nullptr || inputs.depthTexture == nullptr ||
        inputs.depthView == nullptr || inputs.width == 0u || inputs.height == 0u) {
        log = "StreamPatchDiceRasterizer: missing required input buffers or targets";
        return makeError(Error::InvalidArgument);
    }

    if (auto r = p.ensurePixelBuffer(commands, inputs.width, inputs.height, log); !r) { return r; }

    std::vector<ResourceLease> tempLeases;
    tempLeases.reserve(16);
    auto leaseBuf = [&](Buffer* buf, uint32_t& outIdx) -> Result<> {
        if (buf == nullptr) { outIdx = UINT32_MAX; return {}; }
        auto l = p.registry->storageBuffer(*buf);
        if (!l) { return makeError(l.error()); }
        outIdx = l->shaderIndex();
        tempLeases.push_back(std::move(*l));
        return {};
    };

    StreamPatchDicePush push{};
    if (auto r = leaseBuf(inputs.visibleRecords, push.visibleRecordsBuffer); !r) { return r; }
    if (auto r = leaseBuf(inputs.activeGroups, push.activeGroupsBuffer); !r) { return r; }
    if (auto r = leaseBuf(inputs.pageBuffer, push.pageBuffer); !r) { return r; }
    if (auto r = leaseBuf(inputs.pageTable, push.pageTableBuffer); !r) { return r; }
    if (auto r = leaseBuf(inputs.streamParams, push.streamParamsBuffer); !r) { return r; }
    if (auto r = leaseBuf(inputs.gpuSceneInstances, push.gpuSceneInstancesBuffer); !r) { return r; }
    if (auto r = leaseBuf(inputs.tessellationBuffer, push.tessellationBuffer); !r) { return r; }
    if (auto r = leaseBuf(inputs.viewConstants, push.viewConstantsBuffer); !r) { return r; }
    if (auto r = leaseBuf(inputs.visibleLeaves, push.visibleLeavesBuffer); !r) { return r; }
    if (auto r = leaseBuf(inputs.splitStats, push.splitStatsBuffer); !r) { return r; }

    if (inputs.skinning.valid()) {
        if (auto r = leaseBuf(inputs.skinning.instances, push.skinInstancesBuffer); !r) { return r; }
        if (auto r = leaseBuf(inputs.skinning.bones, push.skinBonesBuffer); !r) { return r; }
        if (auto r = leaseBuf(inputs.skinning.weights, push.skinWeightsBuffer); !r) { return r; }
        if (auto r = leaseBuf(inputs.skinning.pageTable, push.skinPageTableBuffer); !r) { return r; }
    } else {
        push.skinInstancesBuffer = UINT32_MAX;
        push.skinBonesBuffer = UINT32_MAX;
        push.skinWeightsBuffer = UINT32_MAX;
        push.skinPageTableBuffer = UINT32_MAX;
    }

    push.swLeafIndicesBuffer = p.swLeafIndicesLease.shaderIndex();
    push.hwLeafIndicesBuffer = p.hwLeafIndicesLease.shaderIndex();
    push.diceIndirectBuffer = p.diceIndirectLease.shaderIndex();
    push.diceStatsBuffer = p.diceStatsLease.shaderIndex();
    push.swPixelBuffer = p.swPixelBufferLease.shaderIndex();
    push.leafCapacity = inputs.leafCapacity > 0u ? std::min(inputs.leafCapacity, p.leafCapacity) : p.leafCapacity;
    push.width = inputs.width;
    push.height = inputs.height;
    push.flags = inputs.latePass ? METALLIC_STREAM_PATCH_DICE_FLAG_LATE_PASS : 0u;
    push.reserved0 = 0u;

    if (auto* frameCtx = RenderFrameContext::from(commands)) {
        auto bag = std::make_shared<std::vector<ResourceLease>>(std::move(tempLeases));
        frameCtx->retain(bag);
    }

    if (auto r = p.registry->bind(commands); !r) { return r; }

    // Stage 0: Clear 64-bit SW pixel buffer, diceStats, and indirect commands.
    {
        if (auto r = commands.bindExecution(p.clearPipeline->execution(), &push, sizeof(push)); !r) { return r; }
        const uint32_t totalPixels = inputs.width * inputs.height;
        const uint32_t clearGroups = std::max((totalPixels + 63u) / 64u, 1u);
        if (auto r = commands.dispatch(clearGroups, 1u, 1u); !r) { return r; }
        const MemoryBarrierDesc barrier{
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        };
        if (auto r = commands.synchronize({.memory = {&barrier, 1}}); !r) { return r; }
    }

    // Stage 1: Compact visibleLeaves into SW Dice and HW Mesh indirect lists.
    {
        if (auto r = commands.bindExecution(p.preparePipeline->execution(), &push, sizeof(push)); !r) { return r; }
        const uint32_t prepGroups = std::max((push.leafCapacity + 63u) / 64u, 1u);
        if (auto r = commands.dispatch(prepGroups, 1u, 1u); !r) { return r; }
        const MemoryBarrierDesc barrier{
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::DrawIndirect | PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization,
                      AccessBits::IndirectRead | AccessBits::ShaderRead | AccessBits::ShaderWrite},
        };
        if (auto r = commands.synchronize({.memory = {&barrier, 1}}); !r) { return r; }
    }

    // Stage 2: SW Micropoly Compute Dice (1 workgroup = 1 SW leaf patch).
    {
        auto swArgs = p.diceIndirect->slice({0u, 3u * sizeof(uint32_t)});
        if (!swArgs) { return makeError(swArgs.error()); }
        if (auto r = commands.bindExecution(p.swDicePipeline->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatchIndirect(*swArgs); !r) { return r; }
        const MemoryBarrierDesc barrier{
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::FragmentShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        };
        if (auto r = commands.synchronize({.memory = {&barrier, 1}}); !r) { return r; }
    }

    // Stage 3 & Stage 4: HW Mesh Hybrid + SW Analytical Resolve merged via hardware reverse-Z.
    {
        const RenderingAttachmentDesc colors[3] = {
            {.view = inputs.visibilityView, .layout = TextureLayout::ColorAttachment, .loadOp = LoadOp::Load, .storeOp = StoreOp::Store},
            {.view = inputs.domainView, .layout = TextureLayout::ColorAttachment, .loadOp = LoadOp::Load, .storeOp = StoreOp::Store},
            {.view = inputs.colorView, .layout = TextureLayout::ColorAttachment, .loadOp = LoadOp::Load, .storeOp = StoreOp::Store},
        };
        const RenderingAttachmentDesc depthAttachment{
            .view = inputs.depthView,
            .layout = TextureLayout::DepthStencilAttachment,
            .loadOp = LoadOp::Load,
            .storeOp = StoreOp::Store,
        };
        const Rect renderArea{.x = 0, .y = 0, .width = inputs.width, .height = inputs.height};
        if (auto r = commands.beginRendering({
                .renderArea = renderArea,
                .colorAttachments = {colors, 3u},
                .depthStencilAttachment = &depthAttachment,
            }); !r) { return r; }
        if (auto r = commands.setViewport({
                .x = 0.0f,
                .y = 0.0f,
                .width = static_cast<float>(inputs.width),
                .height = static_cast<float>(inputs.height),
                .minDepth = 0.0f,
                .maxDepth = 1.0f,
            }); !r) {
            commands.endRendering();
            return r;
        }
        commands.setScissor(renderArea);
        if (auto r = p.registry->bind(commands); !r) {
            commands.endRendering();
            return r;
        }

        // Stage 3: HW Mesh Hybrid (direct drawMeshTasksIndirect, zero Task Shader).
        auto hwArgs = p.diceIndirect->slice({3u * sizeof(uint32_t), 3u * sizeof(uint32_t)});
        if (!hwArgs) {
            commands.endRendering();
            return makeError(hwArgs.error());
        }
        if (auto r = commands.bindExecution(p.hwMeshPipeline->execution(), &push, sizeof(push)); !r) {
            commands.endRendering();
            return r;
        }
        if (auto r = commands.drawMeshTasksIndirect(*hwArgs); !r) {
            commands.endRendering();
            return r;
        }

        // Stage 4: SW Analytical Resolve (fullscreen triangle merging SW Dice into VBuffer + Depth).
        if (auto r = commands.bindExecution(p.resolvePipeline->execution(), &push, sizeof(push)); !r) {
            commands.endRendering();
            return r;
        }
        if (auto r = commands.draw(3u); !r) {
            commands.endRendering();
            return r;
        }
        commands.endRendering();
    }

    return {};
}

Buffer* StreamPatchDiceRasterizer::statsBuffer() const
{
    return impl_->diceStats.get();
}

} // namespace metallic::render
