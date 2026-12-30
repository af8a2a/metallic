#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/VisibilityHybridRasterizer.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Core/ShaderHotReloadCapture.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include <algorithm>
#include <cmath>

namespace metallic::render {
namespace {

// Five mesh/compute dispatches, followed by the Late software clear, its fullscreen merge, and Late HZB.
constexpr uint32_t kSoftwareClearOffset = 5 * 3 * sizeof(uint32_t);
constexpr uint32_t kSoftwareMergeOffset = kSoftwareClearOffset + 3 * sizeof(uint32_t);
constexpr uint32_t kLateHzbOffset = kSoftwareMergeOffset + 4 * sizeof(uint32_t);
constexpr uint32_t kOverflowHardwareOffset = kLateHzbOffset + 3 * sizeof(uint32_t);
constexpr uint32_t kClusterArgumentsBytes = kOverflowHardwareOffset + 3 * sizeof(uint32_t);
static_assert(kLateHzbOffset == VisibilityHybridRasterizer::kLateHzbArgumentsOffset);
static_assert(kOverflowHardwareOffset == VisibilityHybridRasterizer::kOverflowHardwareArgsOffset);

constexpr SyncScope kComputeRW{PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite};
constexpr SyncScope kComputeWrite{PipelineStageBits::ComputeShader, AccessBits::ShaderWrite};
constexpr SyncScope kIndirectRead{PipelineStageBits::DrawIndirect, AccessBits::IndirectRead};
constexpr SyncScope kRasterClusterRW{
    PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization,
    AccessBits::ShaderRead | AccessBits::ShaderWrite};
constexpr SyncScope kSoftwarePixelConsumer{
    PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader,
    AccessBits::ShaderRead | AccessBits::ShaderWrite};

float normalizedSoftwareMaxPixels(float maxPixels)
{
    return std::clamp(std::isfinite(maxPixels) ? maxPixels : 8.0f, 1.0f, 32.0f);
}

} // namespace

Result<> VisibilityHybridRasterizer::initialize(Device& device, uint32_t width, uint32_t height,
    std::string& log, uint32_t capacity, uint32_t clusterCapacity)
{
    if (!device.capabilities().shaderBufferInt64Atomics) { return makeError(Error::Unsupported); }
    if (width == 0 || height == 0 || width > 32768 || height > 32768 || capacity == 0 || clusterCapacity == 0 || clusterCapacity > 0x01ffffffu) {
        return makeError(Error::InvalidArgument);
    }
    initialized_ = false;
    clusterInitialized_ = false;
    deferredSoftwareClearBarrier_ = false;
    push_.clusterCapacity = clusterCapacity;
    push_.width = width;
    push_.height = height;
    push_.capacity = std::min(capacity, 262144u);
    // Bound integer edge products even at the largest supported 32px triangle.
    if (device.capabilities().subPixelPrecisionBits < 1 || device.capabilities().subPixelPrecisionBits > 8) {
        return makeError(Error::Unsupported);
    }
    push_.subpixelBits = device.capabilities().subPixelPrecisionBits;
    auto result = ResourceRegistry::forDevice(device).transform([&](auto value) { registry_ = std::move(value); });
    if (!result) { return result; }
    const uint64_t sizes[] = {32ull + push_.capacity * 64ull, uint64_t(width) * height * 8, 12};
    const uint32_t strides[] = {16, 8, 4};
    const char* bufferNames[] = {"queue", "pixel", "arguments"};
    for (size_t i = 0; i < buffers_.size(); ++i) {
        result = device.createBuffer({.size = sizes[i], .structureStride = strides[i],
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource |
                (i == 2 ? BufferUsageBits::Indirect : BufferUsageBits::None),
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute}).transform([&](auto rhiValue) { buffers_[i] = std::move(rhiValue); });
        if (!result) {
            log += std::string("createBuffer(VisibilityHybridRasterizer ") + bufferNames[i] + " " +
                std::to_string(sizes[i]) + " bytes) failed: " + resultToString(result) + "\n";
            return result;
        }
        result = registry_->storageBuffer(*buffers_[i]).transform([&](auto lease) { resources_[i] = std::move(lease); });
        if (!result) {
            log += std::string("register(VisibilityHybridRasterizer ") + bufferNames[i] + ") failed: " +
                resultToString(result) + "\n";
            return result;
        }
        const auto& handle = resources_[i];
        if (i == 0) { push_.queueBuffer = handle.shaderIndex(); }
        if (i == 1) { push_.pixelBuffer = handle.shaderIndex(); }
        if (i == 2) { push_.argumentsBuffer = handle.shaderIndex(); }
    }
    const uint64_t clusterSizes[] = {64ull + uint64_t(clusterCapacity) * 9u * 4u + ((clusterCapacity + 127u) / 128u) * 5ull * 4u, kClusterArgumentsBytes};
    const char* clusterNames[] = {"cluster", "clusterArguments"};
    for (size_t i = 0; i < 2; ++i) {
        auto& buffer = i == 0 ? clusterBuffer_ : clusterArguments_;
        result = device.createBuffer({.size = clusterSizes[i], .structureStride = 4,
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource |
                (i == 1 ? BufferUsageBits::Indirect : BufferUsageBits::None),
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute}).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
        if (!result) {
            log += std::string("createBuffer(VisibilityHybridRasterizer ") + clusterNames[i] + " " +
                std::to_string(clusterSizes[i]) + " bytes) failed: " + resultToString(result) + "\n";
            return result;
        }
        result = registry_->storageBuffer(*buffer).transform([&](auto lease) { resources_[i + 3] = std::move(lease); });
        if (!result) {
            log += std::string("register(VisibilityHybridRasterizer ") + clusterNames[i] + ") failed: " +
                resultToString(result) + "\n";
            return result;
        }
        const auto& handle = resources_[i + 3];
        if (i == 0) { push_.clusterBuffer = handle.shaderIndex(); } else { push_.clusterArgumentsBuffer = handle.shaderIndex(); }
    }
    const char* clusterEntries[] = {"hybridClusterResetMain", "hybridClusterHistogramMain",
        "hybridClusterArgumentsMain", "hybridClusterScatterMain"};
    const char* entries[] = {"hybridResetMain", "hybridArgumentsMain", "hybridRasterMain",
        "hybridResolveVertexMain", "hybridResolveFragmentMain"};
    // Classification, stable bins, and active-group count/scatter dispatches.
    result = device.createBuffer({.size = kWorkloadBufferBytes, .structureStride = 8,
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource}).transform([&](auto rhiValue) { workloadBuffer_ = std::move(rhiValue); });
    if (!result) {
        log += std::string("createBuffer(VisibilityHybridRasterizer workload) failed: ") + resultToString(result) + "\n";
        return result;
    }
    result = device.createBuffer({.size = 60, .structureStride = 4,
        .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect | BufferUsageBits::TransferSource}).transform([&](auto rhiValue) { candidateArguments_ = std::move(rhiValue); });
    if (!result) {
        log += std::string("createBuffer(VisibilityHybridRasterizer candidateArguments) failed: ") + resultToString(result) + "\n";
        return result;
    }
    std::array<ShaderCompileResult, 9> compiledShaders;
    if (ScopedPreparedHotReloadShaders::current() == nullptr) {
        std::array<SlangShaderDesc, 9> descs{};
        for (size_t i = 0; i < clusterShaders_.size(); ++i) {
            descs[i] = {.moduleName = "Features/VisibilityBuffer/VisibilityHybridRaster",
                .entryPointName = clusterEntries[i], .searchPath = PROJECT_SOURCE_DIR "/Shaders"};
        }
        for (size_t i = 0; i < shaders_.size(); ++i) {
            descs[clusterShaders_.size() + i] = {.moduleName = "Features/VisibilityBuffer/VisibilityHybridRaster",
                .entryPointName = entries[i], .searchPath = PROJECT_SOURCE_DIR "/Shaders"};
        }
        std::string batchLog;
        auto batch = ShaderRegistry::instance().getWarmupShaders(descs, {.jobs = 1, .shareSessions = true}, batchLog);
        if (!batch) { log += batchLog; return makeError(batch.error()); }
        for (size_t i = 0; i < compiledShaders.size(); ++i) { compiledShaders[i] = std::move(batch->shaders[i]); }
    } else {
        for (size_t i = 0; i < clusterShaders_.size(); ++i) {
            result = ShaderRegistry::instance().getShader({.moduleName = "Features/VisibilityBuffer/VisibilityHybridRaster",
                .entryPointName = clusterEntries[i], .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, compiledShaders[i].diagnostics)
                .transform([&](auto value) { compiledShaders[i] = std::move(value); });
            if (!result) { log += compiledShaders[i].diagnostics; return result; }
        }
        for (size_t i = 0; i < shaders_.size(); ++i) {
            const size_t slot = clusterShaders_.size() + i;
            result = ShaderRegistry::instance().getShader({.moduleName = "Features/VisibilityBuffer/VisibilityHybridRaster",
                .entryPointName = entries[i], .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, compiledShaders[slot].diagnostics)
                .transform([&](auto value) { compiledShaders[slot] = std::move(value); });
            if (!result) { log += compiledShaders[slot].diagnostics; return result; }
        }
    }
    for (size_t i = 0; i < clusterShaders_.size(); ++i) {
        result = ShaderRegistry::instance().getShaderModule(device, {
            .spirv = compiledShaders[i].spirv,
            .debugName = clusterEntries[i],
        }).transform([&](auto rhiValue) { clusterShaders_[i] = std::move(rhiValue); });
        if (result) { result = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {clusterShaders_[i].get()},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(Push),
        }).transform([&](auto rhiValue) { clusterPipelines_[i] = std::move(rhiValue); }); }
        if (!result) { return result; }
    }
    for (size_t i = 0; i < shaders_.size(); ++i) {
        const size_t slot = clusterShaders_.size() + i;
        result = ShaderRegistry::instance().getShaderModule(device, {
            .spirv = compiledShaders[slot].spirv,
            .debugName = entries[i],
        }).transform([&](auto rhiValue) { shaders_[i] = std::move(rhiValue); });
        if (!result) { return result; }
        if (i < compute_.size()) {
            result = ShaderRegistry::instance().getComputePipeline(device, {
                .computeShader = {shaders_[i].get()},
                .usesBindlessHeap = true,
                .bindlessUserPushDataSize = sizeof(Push),
            }).transform([&](auto rhiValue) { compute_[i] = std::move(rhiValue); });
            if (!result) { return result; }
        }
    }
    result = ShaderRegistry::instance().getGraphicsPipeline(device, {
        .vertexShader = {shaders_[3].get()},
        .fragmentShader = {shaders_[4].get()},
        .colorFormats = {Format::R32Uint}, .colorAttachmentCount = 1,
        .depthStencilFormat = Format::D32Sfloat,
        .rasterization = {.cullMode = CullMode::None},
        .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true,
            .depthCompareOp = CompareOp::GreaterEqual},
        .usesBindlessHeap = true,
    }).transform([&](auto rhiValue) { resolve_ = std::move(rhiValue); });
    if (!result) { return result; }
    result = ShaderRegistry::instance().getGraphicsPipeline(device, {
        .vertexShader = {shaders_[3].get()},
        .fragmentShader = {shaders_[4].get()},
        .colorFormats = {Format::R32Uint}, .colorAttachmentCount = 1,
        .depthStencilFormat = Format::D32Sfloat,
        .rasterization = {.cullMode = CullMode::None},
        .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true,
            .depthCompareOp = CompareOp::Always},
        .usesBindlessHeap = true,
    }).transform([&](auto rhiValue) { resolveUnconditional_ = std::move(rhiValue); });
    if (!result) { return result; }
    return {};
}

bool VisibilityHybridRasterizer::supportsRenderExtent(uint32_t width, uint32_t height) const
{
    return width != 0 && height != 0 && width <= 32768 && height <= 32768 && buffers_[1] &&
        uint64_t(width) * height * sizeof(uint64_t) <= buffers_[1]->desc().size;
}

Result<> VisibilityHybridRasterizer::setRenderExtent(uint32_t width, uint32_t height)
{
    if (!supportsRenderExtent(width, height)) { return makeError(Error::InvalidArgument); }
    push_.width = width;
    push_.height = height;
    return {};
}

Result<> VisibilityHybridRasterizer::begin(CommandBuffer& commands, float maxPixels)
{
    push_.skipEmptyLateRaster = 0;
    push_.maxPixels = normalizedSoftwareMaxPixels(maxPixels);
    deferredSoftwareClearBarrier_ = false;
    return clearSoftwareBuffers(commands);
}

Result<> VisibilityHybridRasterizer::clearSoftwareBuffers(CommandBuffer& commands, bool emitPreBarrier, bool emitPostBarrier)
{
    commands.beginDebugLabel({.name = "Hybrid raster: clear queue and depth"});
    if (emitPreBarrier) {
        const BufferBarrierDesc preBarriers[] = {
            {
                .buffer = buffers_[0].get(),
                .before = initialized_ ? kRasterClusterRW : SyncScope{},
                .after = kComputeWrite,
            },
            {
                .buffer = buffers_[1].get(),
                .before = initialized_ ? SyncScope{PipelineStageBits::FragmentShader | PipelineStageBits::ComputeShader,
                    AccessBits::ShaderRead | AccessBits::ShaderWrite} : SyncScope{},
                .after = kComputeWrite,
            },
        };
        if (auto commandResult = commands.synchronize({.buffers = {preBarriers, 2}}); !commandResult) { return commandResult; }
    }
    if (auto commandResult = registry_->bind(commands, resources_); !commandResult) { return commandResult; }
    if (auto commandResult = commands.bindExecution((compute_[0])->execution(), &push_, sizeof(push_)); !commandResult) { return commandResult; }
    const auto clear = push_.skipEmptyLateRaster
        ? clusterArguments_->slice({kSoftwareClearOffset, 12}).and_then(
            [&](const auto& args) { return commands.dispatchIndirect(args); })
        : commands.dispatch((push_.width + 63u) / 64u, push_.height);
    if (!clear) { return clear; }
    if (emitPostBarrier) {
        const BufferBarrierDesc postBarriers[] = {
            {.buffer = buffers_[0].get(), .before = kComputeWrite, .after = kRasterClusterRW},
            {.buffer = buffers_[1].get(), .before = kComputeWrite, .after = kSoftwarePixelConsumer},
        };
        if (auto commandResult = commands.synchronize({.buffers = {postBarriers, 2}}); !commandResult) { return commandResult; }
    }
    commands.endDebugLabel();
    return {};
}

Result<> VisibilityHybridRasterizer::resolve(CommandBuffer& commands, Texture& visibilityTexture,
    TextureView& visibility, Texture& depthTexture, TextureView& depth, bool softwareRasterized)
{
    if (auto commandResult = registry_->bind(commands, resources_); !commandResult) { return commandResult; }
    if (!softwareRasterized) {
        commands.beginDebugLabel({.name = "Hybrid raster: software triangles"});
        BufferBarrierDesc barrier{
            .buffer = buffers_[0].get(),
            .before = kRasterClusterRW,
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
        };
        if (auto commandResult = commands.synchronize({.buffers = {&barrier, 1}}); !commandResult) { return commandResult; }
        if (auto commandResult = commands.bindExecution((compute_[1])->execution(), &push_, sizeof(push_)); !commandResult) { return commandResult; }
        if (auto commandResult = commands.dispatch(1); !commandResult) { return commandResult; }
        barrier = {
            .buffer = buffers_[2].get(),
            .before = kComputeWrite,
            .after = kIndirectRead,
        };
        if (auto commandResult = commands.synchronize({.buffers = {&barrier, 1}}); !commandResult) { return commandResult; }
        if (auto commandResult = commands.bindExecution((compute_[2])->execution(), &push_, sizeof(push_)); !commandResult) { return commandResult; }
        auto result = (*buffers_[2]).slice({0, 12}).and_then([&](const auto& bufferSlice) { return commands.dispatchIndirect(bufferSlice); });
        if (!result) { commands.endDebugLabel(); return result; }
        commands.endDebugLabel();
    }
    commands.beginDebugLabel({.name = "Hybrid raster: merge visibility and depth"});
    const BufferBarrierDesc pixelBarrier{
        .buffer = buffers_[1].get(),
        .before = kComputeWrite,
        .after = {PipelineStageBits::FragmentShader, AccessBits::ShaderRead},
    };
    const TextureBarrierDesc attachments[] = {
        {
            .texture = &visibilityTexture,
            .oldLayout = TextureLayout::ColorAttachment,
            .newLayout = TextureLayout::ColorAttachment,
            .before = {PipelineStageBits::ColorAttachment, AccessBits::ColorRead | AccessBits::ColorWrite},
            .after = {PipelineStageBits::ColorAttachment, AccessBits::ColorRead | AccessBits::ColorWrite},
        },
        {
            .texture = &depthTexture,
            .oldLayout = TextureLayout::DepthStencilAttachment,
            .newLayout = TextureLayout::DepthStencilAttachment,
            .before = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilRead | AccessBits::DepthStencilWrite},
            .after = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilRead | AccessBits::DepthStencilWrite},
        }};
    if (auto commandResult = commands.synchronize({.textures = {attachments, 2}, .buffers = {&pixelBarrier, 1}}); !commandResult) { return commandResult; }
    const RenderingAttachmentDesc color{.view = &visibility, .layout = TextureLayout::ColorAttachment,
        .loadOp = LoadOp::Load, .storeOp = StoreOp::Store};
    const RenderingAttachmentDesc z{.view = &depth, .layout = TextureLayout::DepthStencilAttachment,
        .loadOp = LoadOp::Load, .storeOp = StoreOp::Store};
    const Rect area{.width = push_.width, .height = push_.height};
    if (auto rendering = commands.beginRendering({
        .renderArea = area,
        .colorAttachments = {&color, 1},
        .depthStencilAttachment = &z,
    }); !rendering) { return rendering; }
    if (auto commandResult = commands.setViewport({.width = float(push_.width), .height = float(push_.height), .maxDepth = 1.0f}); !commandResult) { return commandResult; }
    commands.setScissor(area);
    if (auto commandResult = commands.bindExecution(resolve_->execution(), &push_, sizeof(push_)); !commandResult) { return commandResult; }
    const auto draw = push_.skipEmptyLateRaster
        ? clusterArguments_->slice({kSoftwareMergeOffset, 16}).and_then(
            [&](const auto& args) { return commands.drawIndirect(args); })
        : commands.draw(3);
    if (!draw) { return draw; }
    commands.endRendering();
    commands.endDebugLabel();
    initialized_ = true;
    return {};
}

Result<> VisibilityHybridRasterizer::prepareUnconditionalResolve(CommandBuffer& commands)
{
    const BufferBarrierDesc pixelBarrier{
        .buffer = buffers_[1].get(),
        .before = kComputeWrite,
        .after = {PipelineStageBits::FragmentShader, AccessBits::ShaderRead},
    };
    return commands.synchronize({.buffers = {&pixelBarrier, 1}});
}

Result<> VisibilityHybridRasterizer::drawUnconditionalResolve(CommandBuffer& commands)
{
    commands.beginDebugLabel({.name = "Hybrid raster: merge visibility and depth"});
    if (auto commandResult = registry_->bind(commands, resources_); !commandResult) {
        commands.endDebugLabel();
        return commandResult;
    }
    Push resolvePush = push_;
    resolvePush.streamMode |= (1u << 2u); // kHybridStreamModeUnconditionalResolve
    if (auto commandResult = commands.bindExecution(resolveUnconditional_->execution(), &resolvePush, sizeof(resolvePush)); !commandResult) {
        commands.endDebugLabel();
        return commandResult;
    }
    auto draw = commands.draw(3);
    commands.endDebugLabel();
    if (!draw) { return draw; }
    initialized_ = true;
    return {};
}

Result<> VisibilityHybridRasterizer::beginClusters(CommandBuffer& commands, float maxPixels,
    uint32_t producerPixelBuffer, uint32_t inputCount, bool stream, bool compact, bool tessellation,
    bool skipEmptyLateRaster, bool splitHardware, bool dualWave32)
{
    // Compact stream preparation checks its actual candidate count on GPU and
    // falls back to HW when scratch is exhausted. Record IDs remain unbounded by scratch.
    if (inputCount > push_.clusterCapacity && !(stream && compact)) { return makeError(Error::InvalidArgument); }
    // Full HW never touches the software queue/pixel buffers; retain their
    // last resolved state so switching back to hybrid remains valid.
    const bool fullHardware = stream && maxPixels == 0.0f;
    push_.skipEmptyLateRaster = skipEmptyLateRaster && !fullHardware;
    push_.maxPixels = fullHardware ? 0.0f : normalizedSoftwareMaxPixels(maxPixels);
    push_.producerPixelBuffer = producerPixelBuffer;
    push_.inputClusterCount = inputCount;
    push_.streamMode = (stream ? 1u : 0u) | (tessellation ? 2u : 0u) |
        (splitHardware ? (1u << 3u) : 0u) | (dualWave32 ? (1u << 4u) : 0u);
    compactCandidates_ = compact;
    deferredSoftwareClearBarrier_ = false;
    const bool overlapSoftwareClear = !fullHardware && !skipEmptyLateRaster;
    std::array<BufferBarrierDesc, 5> barriers{};
    uint32_t barrierCount = 0;
    barriers[barrierCount++] = {
        .buffer = clusterBuffer_.get(),
        .before = clusterInitialized_ ? kRasterClusterRW : SyncScope{},
        .after = kComputeRW,
    };
    barriers[barrierCount++] = {
        .buffer = clusterArguments_.get(),
        .before = clusterInitialized_ ? kIndirectRead : SyncScope{},
        .after = kComputeWrite,
    };
    barriers[barrierCount++] = {
        .buffer = candidateArguments_.get(),
        .before = clusterInitialized_ ? kIndirectRead : SyncScope{},
        .after = kComputeWrite,
    };
    if (overlapSoftwareClear) {
        barriers[barrierCount++] = {
            .buffer = buffers_[0].get(),
            .before = initialized_ ? kRasterClusterRW : SyncScope{},
            .after = kComputeWrite,
        };
        barriers[barrierCount++] = {
            .buffer = buffers_[1].get(),
            .before = initialized_ ? SyncScope{PipelineStageBits::FragmentShader | PipelineStageBits::ComputeShader,
                AccessBits::ShaderRead | AccessBits::ShaderWrite} : SyncScope{},
            .after = kComputeWrite,
        };
    }
    if (auto commandResult = commands.synchronize({.buffers = {barriers.data(), barrierCount}}); !commandResult) { return commandResult; }
    if (overlapSoftwareClear) {
        // Defer the software pixel clear's post-barrier to finishClusterBins so
        // clearing the 64-bit pixel buffer overlaps with candidate/cull/classify/bin.
        if (auto result = clearSoftwareBuffers(commands, false, false); !result) { return result; }
        deferredSoftwareClearBarrier_ = true;
    } else {
        if (auto commandResult = registry_->bind(commands, resources_); !commandResult) { return commandResult; }
    }
    if (auto commandResult = commands.bindExecution((clusterPipelines_[0])->execution(), &push_, sizeof(push_)); !commandResult) { return commandResult; }
    if (auto commandResult = commands.dispatch(1); !commandResult) { return commandResult; }
    const BufferBarrierDesc ready{
        .buffer = clusterBuffer_.get(),
        .before = kComputeWrite,
        .after = kComputeRW,
    };
    if (auto commandResult = commands.synchronize({.buffers = {&ready, 1}}); !commandResult) { return commandResult; }
    return {};
}

Result<> VisibilityHybridRasterizer::prepareClusterCandidates(CommandBuffer& commands)
{
    const BufferBarrierDesc barriers[] = {
        {.buffer = clusterBuffer_.get(), .before = kComputeWrite, .after = kComputeRW},
        {.buffer = candidateArguments_.get(), .before = kComputeWrite, .after = kIndirectRead},
    };
    if (auto commandResult = commands.synchronize({.buffers = {barriers, 2}}); !commandResult) { return commandResult; }
    return {};
}

Result<> VisibilityHybridRasterizer::prepareStreamClusterCandidates(CommandBuffer& commands,
    ComputePipeline& pipeline, MeshletStreamUserPush push, uint32_t maxActiveGroups)
{
    if (auto commandResult = commands.bindExecution((pipeline).execution()); !commandResult) { return commandResult; }
    // For small capacities (<= 8192 groups, <= 64 blocks), dispatch phase 1 directly
    // to skip the phase 0 setup dispatch + barrier. For large capacities (e.g. 524K),
    // phase 0 + indirect phase 1 avoids launching thousands of empty workgroups.
    const bool directCount = maxActiveGroups != 0 && maxActiveGroups <= 8192u;
    const uint32_t startPhase = directCount ? 1u : 0u;
    for (uint32_t phase = startPhase; phase < 4; ++phase) {
        push.activeBuildPhase = phase;
        if (auto commandResult = commands.pushBindlessData(&push, sizeof(push)); !commandResult) { return commandResult; }
        if (phase == 0 || phase == 2) {
            if (auto commandResult = commands.dispatch(1); !commandResult) { return commandResult; }
            if (auto commandResult = prepareClusterCandidates(commands); !commandResult) { return commandResult; }
        } else if (phase == 1 && directCount) {
            const uint32_t blocks = std::max(1u, (maxActiveGroups + 127u) / 128u);
            if (auto commandResult = commands.dispatch(std::min(blocks, kDispatchWidth),
                    std::max(1u, (blocks + kDispatchWidth - 1u) / kDispatchWidth)); !commandResult) { return commandResult; }
            const BufferBarrierDesc barrier{.buffer = clusterBuffer_.get(), .before = kComputeWrite, .after = kComputeRW};
            if (auto commandResult = commands.synchronize({.buffers = {&barrier, 1}}); !commandResult) { return commandResult; }
        } else {
            const uint32_t argsOffset = phase == 1 ? kCandidateBuildArgumentsOffset : kCandidateScatterArgumentsOffset;
            const Result<> result = (*candidateArguments_).slice({argsOffset, 12}).and_then(
                [&](const auto& bufferSlice) { return commands.dispatchIndirect(bufferSlice); });
            if (!result) { return result; }
            const BufferBarrierDesc barriers[] = {
                {.buffer = clusterBuffer_.get(), .before = kComputeWrite, .after = kComputeRW},
                {.buffer = candidateArguments_.get(), .before = kIndirectRead, .after = kComputeWrite},
            };
            // Prefix rewrites arguments after count. Scatter only publishes
            // candidate slots, leaving arguments ready for culling/classification.
            if (auto commandResult = commands.synchronize({.buffers = {barriers, phase == 1 ? 2u : 1u}}); !commandResult) { return commandResult; }
        }
    }
    return {};
}

Result<> VisibilityHybridRasterizer::cullStreamClusters(CommandBuffer& commands,
    ComputePipeline& pipeline, MeshletStreamUserPush push, bool skipFinalize)
{
    if (auto commandResult = commands.bindExecution((pipeline).execution()); !commandResult) { return commandResult; }
    push.activeBuildPhase = 0;
    if (auto commandResult = commands.pushBindlessData(&push, sizeof(push)); !commandResult) { return commandResult; }
    const Result<> result = (*candidateArguments_).slice({12, 12}).and_then([&](const auto& bufferSlice) { return commands.dispatchIndirect(bufferSlice); });
    if (!result) { return result; }
    if (skipFinalize && push_.skipEmptyLateRaster == 0u) {
        return {};
    }
    const BufferBarrierDesc barriers[] = {
        {.buffer = clusterBuffer_.get(), .before = kComputeWrite, .after = kComputeRW},
        {.buffer = candidateArguments_.get(), .before = kIndirectRead, .after = kComputeWrite},
    };
    if (auto commandResult = commands.synchronize({.buffers = {barriers, 2}}); !commandResult) { return commandResult; }
    push.activeBuildPhase = 1;
    if (auto commandResult = commands.pushBindlessData(&push, sizeof(push)); !commandResult) { return commandResult; }
    const Result<> finalizeResult = (*candidateArguments_).slice({kCullFinalizeArgumentsOffset, 12}).and_then(
        [&](const auto& bufferSlice) { return commands.dispatchIndirect(bufferSlice); });
    if (!finalizeResult) { return finalizeResult; }
    if (auto commandResult = prepareClusterCandidates(commands); !commandResult) { return commandResult; }
    return {};
}

Result<> VisibilityHybridRasterizer::finishClusterBins(CommandBuffer& commands)
{
    commands.beginDebugLabel({.name = "Hybrid raster: stable cluster bins"});
    const BufferBarrierDesc computeBarrier{
        .buffer = clusterBuffer_.get(),
        .before = kComputeWrite,
        .after = kComputeRW,
    };
    if (auto commandResult = commands.synchronize({.buffers = {&computeBarrier, 1}}); !commandResult) { return commandResult; }
    if (auto commandResult = registry_->bind(commands, resources_); !commandResult) { return commandResult; }
    const uint32_t blocks = (push_.inputClusterCount + 127u) / 128u;
    for (size_t i = 1; i < clusterPipelines_.size(); ++i) {
        if (auto commandResult = commands.bindExecution((clusterPipelines_[i])->execution(), &push_, sizeof(push_)); !commandResult) { return commandResult; }
        if (i == 2) { if (auto commandResult = commands.dispatch(5); !commandResult) { return commandResult; } }
        else if (compactCandidates_) {
            const Result<> result = (*candidateArguments_).slice({12, 12}).and_then([&](const auto& bufferSlice) { return commands.dispatchIndirect(bufferSlice); });
            if (!result) { commands.endDebugLabel(); return result; }
        }
        else if (blocks != 0) { if (auto commandResult = commands.dispatch(std::min(blocks, kDispatchWidth), (blocks + kDispatchWidth - 1u) / kDispatchWidth); !commandResult) { return commandResult; } }
        if (i + 1 < clusterPipelines_.size()) {
            if (auto commandResult = commands.synchronize({.buffers = {&computeBarrier, 1}}); !commandResult) { return commandResult; }
        }
    }
    // Coalesce final cluster/argument transitions (and deferred Early clear
    // post-barriers or Late pre-clear barriers) into one narrow barrier.
    std::array<BufferBarrierDesc, 5> finalBarriers{};
    uint32_t finalCount = 0;
    // Overflow HW raster publishes early-phase retry masks in this buffer.
    finalBarriers[finalCount++] = {.buffer = clusterBuffer_.get(), .before = kComputeWrite, .after = kRasterClusterRW};
    finalBarriers[finalCount++] = {.buffer = clusterArguments_.get(), .before = kComputeWrite, .after = kIndirectRead};
    if (!compactCandidates_) {
        finalBarriers[finalCount++] = {.buffer = candidateArguments_.get(), .before = kComputeWrite, .after = kIndirectRead};
    }
    if (deferredSoftwareClearBarrier_) {
        finalBarriers[finalCount++] = {.buffer = buffers_[0].get(), .before = kComputeWrite, .after = kRasterClusterRW};
        finalBarriers[finalCount++] = {.buffer = buffers_[1].get(), .before = kComputeWrite, .after = kSoftwarePixelConsumer};
        deferredSoftwareClearBarrier_ = false;
    } else if (push_.skipEmptyLateRaster != 0u) {
        finalBarriers[finalCount++] = {
            .buffer = buffers_[0].get(),
            .before = initialized_ ? kRasterClusterRW : SyncScope{},
            .after = kComputeWrite,
        };
        finalBarriers[finalCount++] = {
            .buffer = buffers_[1].get(),
            .before = initialized_ ? SyncScope{PipelineStageBits::FragmentShader | PipelineStageBits::ComputeShader,
                AccessBits::ShaderRead | AccessBits::ShaderWrite} : SyncScope{},
            .after = kComputeWrite,
        };
    }
    if (auto commandResult = commands.synchronize({.buffers = {finalBarriers.data(), finalCount}}); !commandResult) { return commandResult; }
    clusterInitialized_ = true;
    commands.endDebugLabel();
    // The current phase's final SW bin controls both clear and merge, including overflow fallback.
    return push_.skipEmptyLateRaster ? clearSoftwareBuffers(commands, false) : Result<>{};
}

} // namespace metallic::render
