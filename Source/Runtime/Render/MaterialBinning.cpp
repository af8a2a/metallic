#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/RenderGraph/RenderGraphAccessPlan.h"
#include "Runtime/Render/MaterialBinning.h"
#include "Runtime/Render/Material/SceneMaterialData.h"
#include "Runtime/Render/MaterialBinningParams.h"
#include "Runtime/Render/Subsystem/GPUScene.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Core/ShaderHotReloadCapture.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanGeneratedCommands.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <thread>

namespace metallic::render {

struct MaterialBinning::Allocation {
    std::array<std::unique_ptr<Buffer>, 5> buffers; // bins, tile tasks, arguments, tile summaries, mixed tile pixel bins
    GPUCompletionPoint completion;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t tileCount = 0;
    uint32_t binCapacity = 0;
    bool sparse = false;
    bool twoPass = false;
    bool pixelMode = false;
    std::unique_ptr<Buffer> programBins;
    bool initialized = false;
};

struct MaterialBinning::DGCFrameSlot {
    std::unique_ptr<Buffer> templates;
    std::unique_ptr<Buffer> commands;
    std::unique_ptr<Buffer> count;
    uint32_t bufferSequenceCapacity = 0;
    uint32_t bufferStrideBytes = 0;
    vulkan::GeneratedCommands generated;
    std::vector<VkPipeline> cachedPipelines;
    std::vector<ComputeKernel> retainedKernels;
    uint32_t cachedPushBytes = 0;
    uint32_t cachedMaxSequences = 0;
    GPUCompletionPoint completion;
};

bool MaterialBinning::supportsDeviceGeneratedCommands(Device& device)
{
    if (!device.capabilities().deviceGeneratedCommands) { return false; }
    const auto props = vulkan::queryGeneratedCommandsProperties(device);
    if (!props) { return false; }
    return (props->supportedIndirectCommandsShaderStagesPipelineBinding & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
        props->maxIndirectPipelineCount >= 2u &&
        props->maxIndirectSequenceCount >= 2u &&
        props->maxIndirectCommandsTokenCount >= 3u &&
        props->maxIndirectCommandsIndirectStride >= 40u;
}

void MaterialBinning::clear()
{
    resetProgram_.clear();
    for (auto& program : countPrograms_) { program.clear(); }
    allocateProgram_.clear();
    for (auto& program : classifyPrograms_) { program.clear(); }
    for (auto& program : argumentsPrograms_) { program.clear(); }
    dgcBuildProgram_.clear();
    allocations_.clear();
    dgcSlots_.clear();
}

Result<MaterialBinningResult> MaterialBinning::record(
    Device& device,
    CommandBuffer& commands,
    const MaterialBinningDesc& desc,
    std::string& log)
{
    MaterialBinningResult output{};
    output = {};
    // RHI compute stages do not enable ALLOW_VARYING_SUBGROUP_SIZE. Their native
    // subgroupSize is fixed; one 32-thread workgroup is exactly one NVIDIA warp.
    if (!device.capabilities().computeSubgroupBallotArithmetic || device.capabilities().subgroupSize != 32) {
        log = "Material classification requires native wave32 with subgroup ballot/arithmetic; disable materialBinning on this device";
        return makeError(Error::Unsupported);
    }
    auto* frame = metallic::render::RenderFrameContext::from(commands);
    const uint64_t columns = (uint64_t(desc.width) + kMaterialTileWidth - 1) / kMaterialTileWidth;
    const uint64_t rows = (uint64_t(desc.height) + kMaterialTileHeight - 1) / kMaterialTileHeight;
    const uint64_t tileCount = columns * rows;
    const bool sparse = desc.programBinCount != 0;
    const uint32_t binCount = sparse ? desc.programBinCount : kMaterialClassCount;
    const uint32_t binCapacity = sparse && desc.programBinCapacity != 0 ? desc.programBinCapacity : binCount;
    const uint64_t shadingMaterialBytes = uint64_t(desc.shadingMaterialCount) * sizeof(SceneMaterialData);
    const bool splitVoxelPixelMode = desc.splitVoxelBins &&
        desc.mode == MaterialBinningMode::ScalarizedPixel &&
        desc.width <= 65535u && desc.height <= 65535u;
    const bool splitVoxelTile3Way = desc.splitVoxelBins &&
        desc.mode != MaterialBinningMode::ScalarizedPixel;
    if (desc.splitVoxelBins) {
        const bool validPixel = splitVoxelPixelMode && binCount >= 3u && ((binCount - 1u) % 2u) == 0u;
        const bool validTile = splitVoxelTile3Way && binCount >= 4u && ((binCount - 1u) % 3u) == 0u &&
            binCapacity <= kMaterialBinSinglePassMaxBins;
        if (!sparse || (!validPixel && !validTile)) {
            log = "Voxel-split material binning requires sparse bins: 1+2*fg in ScalarizedPixel mode (<=65535px) or 1+3*fg <= 8 in Tile mode";
            return makeError(Error::InvalidArgument);
        }
    }
    const uint32_t maxProgramBin = !desc.splitVoxelBins ? (binCount - 1u)
        : (splitVoxelPixelMode ? ((binCount - 1u) / 2u) : ((binCount - 1u) / 3u));
    if (sparse && (binCount > binCapacity || binCapacity > kMaxMaterialProgramBins || desc.materialProgramBins.empty() ||
        desc.materialProgramBins.size() != desc.shadingMaterialCount ||
        std::any_of(desc.materialProgramBins.begin(), desc.materialProgramBins.end(),
            [maxProgramBin](uint32_t bin) { return bin == 0 || bin > maxProgramBin; }))) {
        log = "Program binning requires a complete instance-to-active-program table; slot zero is reserved for background";
        return makeError(Error::InvalidArgument);
    }
    if (frame == nullptr || !frame->recording() || !commands.recording() || desc.visibility == nullptr ||
        (desc.streamRecords == nullptr || desc.streamGroups == nullptr) ||
        desc.instances == nullptr || desc.materials == nullptr ||
        desc.shadingMaterials == nullptr || shadingMaterialBytes == 0 ||
        shadingMaterialBytes > desc.shadingMaterials->desc().size ||
        tileCount == 0 || tileCount > UINT32_MAX / (sparse ? 32u : kMaterialClassCount) ||
        uint64_t(desc.width) * desc.height > UINT32_MAX || columns > 65535 || rows > 65535) {
        log = "Material classification requires a recording frame, valid scene materials and bounded non-empty tile dimensions";
        return makeError(Error::InvalidArgument);
    }
    const bool needProgramBins = sparse && binCapacity > 2u;
    const bool singlePassSparse = needProgramBins && binCapacity <= kMaterialBinSinglePassMaxBins &&
        desc.mode != MaterialBinningMode::ScalarizedPixel;
    const bool twoPass = needProgramBins && !singlePassSparse;
    const bool pixelMode = twoPass && desc.width <= 65535u && desc.height <= 65535u &&
        (desc.mode == MaterialBinningMode::ScalarizedPixel ||
            (desc.mode == MaterialBinningMode::Auto && binCapacity > kMaterialBinPixelModeAutoThreshold));
    const size_t classifyMode = !sparse ? 0u
        : (pixelMode ? 4u
            : (singlePassSparse ? (desc.splitVoxelBins ? 6u : 5u)
                : (twoPass ? 1u : (desc.trustVisibilityHits ? 3u : 2u))));
    const size_t pixelVariant = pixelMode ? 1u : 0u;
    const size_t countVariant = !pixelMode ? 0u
        : (!desc.splitVoxelBins ? 1u
            : ((desc.trustVisibilityHits && binCount == 3u) ? 3u : 2u));
    const char* capabilities[] = {"spvGroupNonUniformBallot", "spvGroupNonUniformArithmetic"};
    const SlangMacroDefine countModeDefines[][1] = {
        {{"METALLIC_MATERIAL_BINNING_MODE", "1"}},
        {{"METALLIC_MATERIAL_BINNING_MODE", "4"}},
        {{"METALLIC_MATERIAL_BINNING_MODE", "7"}},
        {{"METALLIC_MATERIAL_BINNING_MODE", "8"}},
    };
    const char* countDebugNames[] = {
        "materialBinningCountMain",
        "materialBinningCountPixelMain",
        "materialBinningCountPixelVoxelSplitMain",
        "materialBinningCountPixelVoxelSplitTrustedMain",
    };
    const SlangMacroDefine modeFourDefines[] = {{"METALLIC_MATERIAL_BINNING_MODE", "4"}};
    const SlangMacroDefine classifyModeDefines[][1] = {
        {{"METALLIC_MATERIAL_BINNING_MODE", "0"}},
        {{"METALLIC_MATERIAL_BINNING_MODE", "1"}},
        {{"METALLIC_MATERIAL_BINNING_MODE", "2"}},
        {{"METALLIC_MATERIAL_BINNING_MODE", "3"}},
        {{"METALLIC_MATERIAL_BINNING_MODE", "4"}},
        {{"METALLIC_MATERIAL_BINNING_MODE", "5"}},
        {{"METALLIC_MATERIAL_BINNING_MODE", "6"}},
    };
    const char* classifyDebugNames[] = {
        "materialBinningClassifyFixedMain",
        "materialBinningClassifyTwoPassMain",
        "materialBinningClassifySingleForegroundMain",
        "materialBinningClassifySingleForegroundTrustedMain",
        "materialBinningClassifyPixelMain",
        "materialBinningClassifySinglePassSparseMain",
        "materialBinningClassifySinglePassVoxelSplitMain",
    };
    struct PendingKernel {
        ComputeKernel* kernel = nullptr;
        const char* entryPoint = nullptr;
        const char* debugName = nullptr;
        std::span<const SlangMacroDefine> macroDefines{};
    };
    std::vector<PendingKernel> pending;
    pending.reserve(5);
    auto queueKernel = [&](ComputeKernel& kernel, const char* entryPoint, const char* debugName,
                           std::span<const SlangMacroDefine> macroDefines) {
        if (!kernel.valid()) { pending.push_back({&kernel, entryPoint, debugName, macroDefines}); }
    };
    queueKernel(resetProgram_, "materialBinningResetMain", "materialBinningResetMain", {});
    if (twoPass) {
        queueKernel(countPrograms_[countVariant], "materialBinningCountMain",
            countDebugNames[countVariant], countModeDefines[countVariant]);
        queueKernel(allocateProgram_, "materialBinningAllocateMain", "materialBinningAllocateMain", {});
    }
    queueKernel(classifyPrograms_[classifyMode], "materialBinningClassifyMain",
        classifyDebugNames[classifyMode], classifyModeDefines[classifyMode]);
    queueKernel(argumentsPrograms_[pixelVariant], "materialBinningArgumentsMain",
        pixelMode ? "materialBinningArgumentsPixelMain" : "materialBinningArgumentsMain",
        pixelMode ? std::span<const SlangMacroDefine>(modeFourDefines) : std::span<const SlangMacroDefine>{});
    if (!pending.empty()) {
        std::vector<ShaderCompileResult> compiled(pending.size());
        if (pending.size() > 1 && ScopedPreparedHotReloadShaders::current() == nullptr) {
            std::vector<SlangShaderDesc> descs;
            descs.reserve(pending.size());
            for (const auto& item : pending) {
                descs.push_back({
                    .moduleName = "Features/VisibilityBuffer/VisibilityMaterialBinning",
                    .entryPointName = item.entryPoint,
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                    .capabilities = {capabilities, 2},
                    .macroDefines = item.macroDefines,
                });
            }
            const size_t jobs = std::min<size_t>(pending.size(), std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 4));
            auto batch = ShaderRegistry::instance().getWarmupShaders(descs, {.jobs = jobs, .shareSessions = true}, log);
            if (!batch) { return makeError(batch.error()); }
            for (size_t i = 0; i < pending.size(); ++i) { compiled[i] = std::move(batch->shaders[i]); }
        } else {
            for (size_t i = 0; i < pending.size(); ++i) {
                auto result = ShaderRegistry::instance().getShader({
                    .moduleName = "Features/VisibilityBuffer/VisibilityMaterialBinning",
                    .entryPointName = pending[i].entryPoint,
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                    .capabilities = {capabilities, 2},
                    .macroDefines = pending[i].macroDefines,
                }, compiled[i].diagnostics).transform([&](auto value) { compiled[i] = std::move(value); });
                if (!result) { log = compiled[i].diagnostics; return makeError(result.error()); }
            }
        }
        auto saveDeferral = ShaderRegistry::instance().deferPipelineCacheSaves(device);
        for (size_t i = 0; i < pending.size(); ++i) {
            if (auto result = pending[i].kernel->initialize(device, {.spirv = compiled[i].spirv,
                    .parameters = parameterAbi<MaterialBinningParams>(kMaterialBinningABI),
                    .debugName = pending[i].debugName}, log); !result) {
                return makeError(result.error());
            }
        }
    }

    std::shared_ptr<Allocation> allocation;
    for (const auto& candidate : allocations_) {
        if (candidate->completion.isComplete()) { allocation = candidate; break; }
    }
    if (allocation == nullptr) {
        allocation = std::make_shared<Allocation>();
        allocations_.push_back(allocation);
    }
    if (allocation->tileCount != tileCount || allocation->binCapacity != binCapacity ||
        allocation->sparse != sparse || allocation->twoPass != twoPass ||
        allocation->pixelMode != pixelMode ||
        (pixelMode && (allocation->width != desc.width || allocation->height != desc.height))) {
        allocation->tileCount = 0;
        allocation->initialized = false;
        // Tile mode: each nonempty tile task owns at least one pixel (8B/task).
        // Pixel mode: tightly compacted packed (x | (y << 16)) list (4B/pixel, rounded to 8B for DataBuffer stride alignment).
        const uint64_t taskCapacity = sparse ? tileCount * std::min(binCapacity, 32u)
            : tileCount * kMaterialClassCount;
        const uint64_t pixelListBytes = ((uint64_t(desc.width) * desc.height + 1ull) / 2ull) * 8ull;
        const uint64_t pixelBinStrideBytes = binCapacity <= 16u ? 16ull : (binCapacity <= 256u ? 32ull : 64ull);
        const uint64_t sizes[] = {
            uint64_t(binCapacity) * 8,
            pixelMode ? pixelListBytes : taskCapacity * 8,
            uint64_t(binCapacity) * 12,
            twoPass ? uint64_t(tileCount) * 4 : 0,
            twoPass ? uint64_t(tileCount) * pixelBinStrideBytes : 0,
        };
        const uint32_t strides[] = {8, 8, 4, 4, 4};
        for (size_t i = 0; i < allocation->buffers.size(); ++i) {
            if (sizes[i] == 0) {
                allocation->buffers[i].reset();
                continue;
            }
            auto result = device.createBuffer({.size = sizes[i], .structureStride = strides[i],
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource |
                    (i == 2 ? BufferUsageBits::Indirect : BufferUsageBits::None),
                .memoryLocation = MemoryLocation::Device}).transform([&](auto rhiValue) { allocation->buffers[i] = std::move(rhiValue); });
            if (!result) { return makeError(result.error()); }
        }
        allocation->width = desc.width;
        allocation->height = desc.height;
        allocation->tileCount = static_cast<uint32_t>(tileCount);
        allocation->binCapacity = binCapacity;
        allocation->sparse = sparse;
        allocation->twoPass = twoPass;
        allocation->pixelMode = pixelMode;
    }
    if (needProgramBins) {
        const auto bytes = desc.materialProgramBins.size_bytes();
        if (!allocation->programBins || allocation->programBins->desc().size != bytes) {
            auto created = device.createBuffer({.size = bytes, .structureStride = 4,
                .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload});
            if (!created) { return makeError(created.error()); }
            allocation->programBins = std::move(*created);
        }
        auto* mapped = allocation->programBins->map();
        if (!mapped) { return makeError(Error::Failure); }
        std::memcpy(mapped, desc.materialProgramBins.data(), bytes);
        allocation->programBins->flush();
        allocation->programBins->unmap();
    }
    allocation->completion = frame->completion();
    frame->retain(allocation);
    const auto& buffers = allocation->buffers;
    using namespace detail;
    using Access = RenderGraphResourceAccess;
    constexpr auto compute = RenderGraphPassKind::Compute;
    constexpr auto consumer = RenderGraphPassKind::Unsafe;
    const size_t resourceCount = twoPass ? 5u : 3u;
    std::array<GraphAccessResource, 5> resources;
    std::array<GraphAccessBinding, 5> bindings;
    for (size_t i = 0; i < resourceCount; ++i) {
        // Reused private allocations may have prior consumers outside this helper.
        resources[i] = {.type = RenderGraphResourceType::Buffer,
            .state = allocation->initialized ? ResourceState::General : ResourceState::Undefined,
            .scope = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}};
        auto slice = buffers[i]->slice();
        if (!slice) { return makeError(slice.error()); }
        bindings[i].buffer = std::move(*slice);
    }
    std::vector<GraphAccessPass> phases{
        {.uses = {declaredGraphAccess(0, Access::BufferStorageWrite, compute)}},
    };
    if (twoPass) {
        phases.push_back({.uses = {
            declaredGraphAccess(0, Access::BufferStorageReadWrite, compute),
            declaredGraphAccess(3, Access::BufferStorageWrite, compute),
            declaredGraphAccess(4, Access::BufferStorageWrite, compute),
        }});
        phases.push_back({.uses = {
            declaredGraphAccess(0, Access::BufferStorageReadWrite, compute),
            declaredGraphAccess(2, Access::BufferStorageWrite, compute),
        }});
    }
    GraphAccessPass classifyPass{.uses = {
        declaredGraphAccess(0, Access::BufferStorageReadWrite, compute),
        declaredGraphAccess(1, Access::BufferStorageWrite, compute),
    }};
    if (twoPass) {
        classifyPass.uses.push_back(declaredGraphAccess(2, Access::BufferStorageRead, compute));
        classifyPass.uses.push_back(declaredGraphAccess(3, Access::BufferStorageRead, compute));
        classifyPass.uses.push_back(declaredGraphAccess(4, Access::BufferStorageRead, compute));
    }
    const GraphAccessPass consumers[] = {
        std::move(classifyPass),
        {.uses = {declaredGraphAccess(0, Access::BufferStorageRead, compute),
            declaredGraphAccess(2, Access::BufferStorageWrite, compute)}},
        {.uses = {declaredGraphAccess(0, Access::BufferShaderRead, consumer),
            declaredGraphAccess(1, Access::BufferShaderRead, consumer),
            declaredGraphAccess(2, Access::BufferIndirectRead, consumer)}},
    };
    phases.insert(phases.end(), std::begin(consumers), std::end(consumers));
    auto plan = buildGraphAccessPlan(std::span{resources.data(), resourceCount}, phases);
    if (!plan) { return makeError(plan.error()); }
    std::shared_ptr<ResourceRegistry> registry;
    auto result = metallic::render::ResourceRegistry::forDevice(device).transform([&](auto rhiValue) { registry = std::move(rhiValue); });
    if (!result) { return makeError(result.error()); }
    ParameterWriter writer(device, *frame, *registry);
    const MaterialBinningParams params{
        .visibility = writer.sampledImage(desc.visibility),
        .instances = writer.bufferSpan(desc.instances, 160, 16),
        .materials = writer.bufferSpan(desc.materials, sizeof(GPUSceneGPUMaterialRecord), 16),
        .shadingMaterials = writer.bufferSpan(desc.shadingMaterials, {0, shadingMaterialBytes}, sizeof(SceneMaterialData), 16),
        .bins = writer.bufferSpan(buffers[0].get(), {0, uint64_t(binCount) * 8}, 8, 8),
        .tiles = writer.bufferSpan(buffers[1].get(), 8, 8),
        .arguments = writer.bufferSpan(buffers[2].get(), {0, uint64_t(binCount) * 12}, 4, 4),
        .streamRecords = desc.streamRecords ? writer.bufferSpan(desc.streamRecords, 4, 4) : GPUBufferSpan{},
        .streamGroups = desc.streamGroups ? writer.bufferSpan(desc.streamGroups, 112, 16) : GPUBufferSpan{},
        .width = desc.width, .height = desc.height, .tileCount = static_cast<uint32_t>(tileCount),
        .materialProgramBins = needProgramBins ? writer.bufferSpan(allocation->programBins.get(), 4, 4) : GPUBufferSpan{},
        .programBinCount = desc.programBinCount,
        .tileSummaries = twoPass ? writer.bufferSpan(buffers[3].get(), 4, 4) : GPUBufferSpan{},
        .tilePixelBins = twoPass ? writer.bufferSpan(buffers[4].get(), 4, 4) : GPUBufferSpan{},
        .voxelVisibleBricks = desc.voxelVisibleBricks ? writer.bufferSpan(desc.voxelVisibleBricks, 16, 4) : GPUBufferSpan{},
    };
    EncodedParameters encoded;
    result = writer.encode(params, kMaterialBinningABI).transform([&](auto value) { encoded = std::move(value); });
    if (!result) { return makeError(result.error()); }
    size_t phase = 0;
    auto dispatchStage = [&](ComputeKernel& kernel, uint32_t x, uint32_t y) -> Result<void> {
        if (auto barrierResult = recordGraphAccessBarriers(commands, plan->passes[phase++],
            std::span{bindings.data(), resourceCount}); !barrierResult) {
            return makeError(barrierResult.error());
        }
        return kernel.dispatch(commands, encoded, x, y);
    };
    const uint32_t binGroupsX = (binCount + 31u) / 32u;
    const uint32_t ctaCols = (static_cast<uint32_t>(columns) + 3u) / 4u;
    const uint32_t ctaRows = (static_cast<uint32_t>(rows) + 1u) / 2u;
    if (auto step = dispatchStage(resetProgram_, binGroupsX, 1u); !step) { return makeError(step.error()); }
    if (twoPass) {
        if (auto step = dispatchStage(countPrograms_[countVariant], ctaCols, ctaRows); !step) { return makeError(step.error()); }
        if (auto step = dispatchStage(allocateProgram_, 1u, 1u); !step) { return makeError(step.error()); }
    }
    if (auto step = dispatchStage(classifyPrograms_[classifyMode], ctaCols, ctaRows); !step) { return makeError(step.error()); }
    if (auto step = dispatchStage(argumentsPrograms_[pixelVariant], binGroupsX, 1u); !step) { return makeError(step.error()); }
    result = recordGraphAccessBarriers(commands, plan->passes.back(), std::span{bindings.data(), resourceCount});
    if (!result) { return makeError(result.error()); }
    allocation->initialized = true;
    output = {.bins = buffers[0].get(), .tiles = buffers[1].get(),
        .arguments = buffers[2].get(), .binCount = binCount, .binCapacity = binCapacity, .pixelMode = pixelMode};
    return output;
}

Result<> MaterialBinning::dispatchGenerated(
    Device& device,
    CommandBuffer& commands,
    const ComputeKernel& primaryKernel,
    const ComputeResourceEncoder& primaryEncoder,
    const ComputeDispatchDesc& desc,
    std::span<const ComputeIndirectDispatch> dispatches,
    std::string& log)
{
    if (!commands.recording() || !desc.indirectArguments || dispatches.empty() ||
        !primaryKernel.valid() || primaryKernel.parameterABI() != primaryEncoder.parameterABI()) {
        return makeError(Error::InvalidArgument);
    }
    auto* frame = RenderFrameContext::from(commands);
    if (!frame || !frame->recording()) {
        return makeError(Error::Unsupported);
    }
    if (!supportsDeviceGeneratedCommands(device)) {
        return makeError(Error::Unsupported);
    }
    const auto queriedProps = vulkan::queryGeneratedCommandsProperties(device);
    if (!queriedProps) { return makeError(Error::Unsupported); }
    const auto& props = *queriedProps;
    const uint32_t sequenceCount = static_cast<uint32_t>(dispatches.size());
    if (sequenceCount > props.maxIndirectSequenceCount) {
        return makeError(Error::Unsupported);
    }

    const ParameterABI primaryABI = primaryKernel.parameterABI();
    std::vector<const ComputeKernel*> uniqueKernels;
    std::vector<VkPipeline> uniquePipelines;
    std::vector<uint32_t> slotExecIndices(sequenceCount);
    uniqueKernels.reserve(std::min<size_t>(sequenceCount, 64u));
    uniquePipelines.reserve(std::min<size_t>(sequenceCount, 64u));
    for (uint32_t slot = 0; slot < sequenceCount; ++slot) {
        const auto& item = dispatches[slot];
        if ((item.argumentOffset % 12u) != 0u ||
            item.argumentOffset + 12u > desc.indirectArguments->desc().size) {
            return makeError(Error::Unsupported);
        }
        const ComputeKernel* kernel = item.kernel ? item.kernel : &primaryKernel;
        if (!kernel || !kernel->valid() || !kernel->indirectBindable() ||
            kernel->pipeline() == nullptr || kernel->parameterABI() != primaryABI) {
            return makeError(Error::Unsupported);
        }
        const VkPipeline vkPipe = vulkan::nativePipeline(*kernel->pipeline()).pipeline;
        if (vkPipe == VK_NULL_HANDLE) {
            return makeError(Error::Unsupported);
        }
        auto found = std::find(uniquePipelines.begin(), uniquePipelines.end(), vkPipe);
        if (found == uniquePipelines.end()) {
            slotExecIndices[slot] = static_cast<uint32_t>(uniquePipelines.size());
            uniquePipelines.push_back(vkPipe);
            uniqueKernels.push_back(kernel);
        } else {
            slotExecIndices[slot] = static_cast<uint32_t>(found - uniquePipelines.begin());
        }
    }
    if (uniquePipelines.size() > props.maxIndirectPipelineCount) {
        return makeError(Error::Unsupported);
    }

    ComputeDispatchDesc encodeDesc = desc;
    encodeDesc.commandBuffer = nullptr;
    encodeDesc.pushData = dispatches.front().pushData;
    encodeDesc.indirectOffset = dispatches.front().argumentOffset;
    auto encodedResult = primaryEncoder.encode(frame, encodeDesc, dispatches);
    if (!encodedResult) { return makeError(encodedResult.error()); }
    auto encodedPackets = std::make_shared<std::vector<EncodedParameters>>(std::move(*encodedResult));
    if (encodedPackets->size() != sequenceCount) { return makeError(Error::Failure); }
    for (const auto& packet : *encodedPackets) {
        if (!packet.compatible(commands, primaryABI)) {
            return makeError(Error::InvalidArgument);
        }
    }

    const bool isInlinePush = !encodedPackets->front().inlineData().empty();
    const uint32_t pushBytes = isInlinePush
        ? static_cast<uint32_t>(encodedPackets->front().inlineData().size())
        : static_cast<uint32_t>(sizeof(GPUBufferSpan));
    if (pushBytes == 0u || pushBytes > 24u || (pushBytes & 3u) != 0u) {
        return makeError(Error::Unsupported);
    }
    const uint32_t pushWordCount = pushBytes / 4u;
    const uint32_t strideBytes = 4u + pushBytes + 12u;
    if (strideBytes > props.maxIndirectCommandsIndirectStride) {
        return makeError(Error::Unsupported);
    }

    if (!dgcBuildProgram_.valid()) {
        const char* capabilities[] = {"spvGroupNonUniformBallot", "spvGroupNonUniformArithmetic"};
        ShaderCompileResult compiled;
        auto shaderResult = ShaderRegistry::instance().getShader({
            .moduleName = "Features/VisibilityBuffer/VisibilityMaterialBinning",
            .entryPointName = "materialBinningBuildDGCMain",
            .searchPath = PROJECT_SOURCE_DIR "/Shaders",
            .capabilities = {capabilities, 2},
        }, compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); });
        if (!shaderResult) {
            log = compiled.diagnostics;
            return makeError(shaderResult.error());
        }
        auto initResult = dgcBuildProgram_.initialize(device, {
            .spirv = compiled.spirv,
            .parameters = parameterAbi<MaterialDGCBuildParams>(kMaterialDGCBuildABI),
            .debugName = "materialBinningBuildDGCMain",
        }, log);
        if (!initResult) { return initResult; }
    }

    std::shared_ptr<DGCFrameSlot> slot;
    for (const auto& candidate : dgcSlots_) {
        if (candidate->completion.isComplete()) { slot = candidate; break; }
    }
    if (!slot) {
        slot = std::make_shared<DGCFrameSlot>();
        dgcSlots_.push_back(slot);
    }

    const uint32_t targetCapacity = std::min<uint32_t>(
        props.maxIndirectSequenceCount,
        std::max<uint32_t>(16u, std::bit_ceil(sequenceCount)));
    if (slot->bufferSequenceCapacity < sequenceCount || slot->bufferStrideBytes != strideBytes ||
        !slot->templates || !slot->commands || !slot->count) {
        auto tplBuf = device.createBuffer({
            .size = uint64_t(targetCapacity) * sizeof(MaterialDGCTemplate),
            .structureStride = sizeof(MaterialDGCTemplate),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::HostUpload,
        });
        if (!tplBuf) { return makeError(tplBuf.error()); }
        auto cmdBuf = device.createBuffer({
            .size = uint64_t(targetCapacity) * strideBytes,
            .structureStride = 4,
            .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect | BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
        });
        if (!cmdBuf) { return makeError(cmdBuf.error()); }
        auto cntBuf = device.createBuffer({
            .size = 4,
            .structureStride = 4,
            .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect | BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
        });
        if (!cntBuf) { return makeError(cntBuf.error()); }
        slot->templates = std::move(*tplBuf);
        slot->commands = std::move(*cmdBuf);
        slot->count = std::move(*cntBuf);
        slot->bufferSequenceCapacity = targetCapacity;
        slot->bufferStrideBytes = strideBytes;
    }

    {
        auto* mapped = static_cast<MaterialDGCTemplate*>(slot->templates->map());
        if (!mapped) { return makeError(Error::Failure); }
        for (uint32_t i = 0; i < sequenceCount; ++i) {
            MaterialDGCTemplate tpl{};
            tpl.execSetIndex = slotExecIndices[i];
            tpl.binIndex = static_cast<uint32_t>(dispatches[i].argumentOffset / 12u);
            if (isInlinePush) {
                std::memcpy(tpl.pushWords, (*encodedPackets)[i].inlineData().data(), pushBytes);
            } else {
                const GPUBufferSpan root = (*encodedPackets)[i].root();
                std::memcpy(tpl.pushWords, &root, sizeof(root));
            }
            mapped[i] = tpl;
        }
        slot->templates->flush({0, uint64_t(sequenceCount) * sizeof(MaterialDGCTemplate)});
        slot->templates->unmap();
    }

    const bool rebuildDgc = slot->cachedPipelines != uniquePipelines ||
        slot->cachedPushBytes != pushBytes ||
        slot->cachedMaxSequences < sequenceCount;
    if (rebuildDgc) {
        const VkIndirectCommandsExecutionSetTokenEXT executionToken{
            VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT,
            VK_SHADER_STAGE_COMPUTE_BIT,
        };
        const VkIndirectCommandsPushConstantTokenEXT pushToken{
            .updateRange = {VK_SHADER_STAGE_ALL, 0, pushBytes},
        };
        const VkIndirectCommandsLayoutTokenEXT tokens[] = {
            {
                .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
                .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_EXECUTION_SET_EXT,
                .data = {.pExecutionSet = &executionToken},
                .offset = 0,
            },
            {
                .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
                .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_DATA_EXT,
                .data = {.pPushConstant = &pushToken},
                .offset = 4,
            },
            {
                .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,
                .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT,
                .offset = 4u + pushBytes,
            },
        };
        const VkIndirectExecutionSetPipelineInfoEXT pipelineSet{
            .sType = VK_STRUCTURE_TYPE_INDIRECT_EXECUTION_SET_PIPELINE_INFO_EXT,
            .initialPipeline = uniquePipelines[0],
            .maxPipelineCount = static_cast<uint32_t>(uniquePipelines.size()),
        };
        const VkIndirectExecutionSetCreateInfoEXT executionSet{
            .sType = VK_STRUCTURE_TYPE_INDIRECT_EXECUTION_SET_CREATE_INFO_EXT,
            .type = VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT,
            .info = {.pPipelineInfo = &pipelineSet},
        };
        auto initDgc = slot->generated.initialize(device, {
            .layout = {
                .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
                .flags = VK_INDIRECT_COMMANDS_LAYOUT_USAGE_EXPLICIT_PREPROCESS_BIT_EXT |
                    VK_INDIRECT_COMMANDS_LAYOUT_USAGE_UNORDERED_SEQUENCES_BIT_EXT,
                .shaderStages = VK_SHADER_STAGE_COMPUTE_BIT,
                .indirectStride = strideBytes,
                .pipelineLayout = VK_NULL_HANDLE,
                .tokenCount = 3,
                .pTokens = tokens,
            },
            .executionSet = &executionSet,
            .maxSequenceCount = targetCapacity,
        });
        if (!initDgc) {
            slot->cachedPipelines.clear();
            slot->cachedMaxSequences = 0;
            return initDgc;
        }
        if (uniquePipelines.size() > 1) {
            std::vector<VkWriteIndirectExecutionSetPipelineEXT> writes;
            writes.reserve(uniquePipelines.size() - 1);
            for (uint32_t i = 1; i < uniquePipelines.size(); ++i) {
                writes.push_back({
                    .sType = VK_STRUCTURE_TYPE_WRITE_INDIRECT_EXECUTION_SET_PIPELINE_EXT,
                    .index = i,
                    .pipeline = uniquePipelines[i],
                });
            }
            if (auto upd = slot->generated.updatePipelines(writes); !upd) {
                slot->cachedPipelines.clear();
                slot->cachedMaxSequences = 0;
                return upd;
            }
            if (auto prep = slot->generated.prepare(); !prep) {
                slot->cachedPipelines.clear();
                slot->cachedMaxSequences = 0;
                return prep;
            }
        }
        slot->cachedPipelines = uniquePipelines;
        slot->cachedPushBytes = pushBytes;
        slot->cachedMaxSequences = targetCapacity;
        slot->retainedKernels.clear();
        slot->retainedKernels.reserve(uniqueKernels.size());
        for (const ComputeKernel* kernel : uniqueKernels) {
            slot->retainedKernels.push_back(*kernel);
        }
    }

    slot->completion = frame->completion();
    frame->retain(slot);
    frame->retain(encodedPackets);

    // Ensure GPU-written binning indirect arguments are visible to the DGC compaction shader.
    const BufferBarrierDesc argBarrier{
        .buffer = desc.indirectArguments,
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
    };
    if (auto sync = commands.synchronize({.buffers = {&argBarrier, 1}}); !sync) { return sync; }

    std::shared_ptr<ResourceRegistry> registry;
    auto regResult = ResourceRegistry::forDevice(device).transform([&](auto value) { registry = std::move(value); });
    if (!regResult) { return makeError(regResult.error()); }
    ParameterWriter writer(device, *frame, *registry);
    const MaterialDGCBuildParams buildParams{
        .arguments = writer.bufferSpan(desc.indirectArguments, 4, 4),
        .templates = writer.bufferSpan(slot->templates.get(), sizeof(MaterialDGCTemplate), 4),
        .outCommands = writer.bufferSpan(slot->commands.get(), 4, 4),
        .outCount = writer.bufferSpan(slot->count.get(), 4, 4),
        .sequenceCount = sequenceCount,
        .pushWordCount = pushWordCount,
    };
    EncodedParameters buildEncoded;
    auto encBuild = writer.encode(buildParams, kMaterialDGCBuildABI).transform([&](auto value) { buildEncoded = std::move(value); });
    if (!encBuild) { return makeError(encBuild.error()); }
    if (auto step = dgcBuildProgram_.dispatch(commands, buildEncoded, 1u, 1u, 1u); !step) { return step; }

    // Synchronize compacted DGC command stream + count buffer for Preprocess & Execute.
    {
        vulkan::ExternalCommandScope scope(commands);
        if (!scope) { return makeError(Error::InvalidArgument); }
        const VkBufferMemoryBarrier2 barriers[] = {
            {
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                .dstAccessMask = VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = vulkan::nativeBuffer(*slot->commands).buffer,
                .offset = 0,
                .size = uint64_t(sequenceCount) * strideBytes,
            },
            {
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                .dstAccessMask = VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = vulkan::nativeBuffer(*slot->count).buffer,
                .offset = 0,
                .size = 4,
            },
        };
        const VkDependencyInfo dep{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .bufferMemoryBarrierCount = 2,
            .pBufferMemoryBarriers = barriers,
        };
        scope.functions().vkCmdPipelineBarrier2(scope.commandBuffer(), &dep);
    }

    // Bind descriptor heap and initial execution-set pipeline once before Preprocess + Execute.
    if (auto bound = encodedPackets->front().bindResources(commands); !bound) { return bound; }
    if (isInlinePush) {
        const auto bytes = encodedPackets->front().inlineData();
        if (auto exec = commands.bindExecution(uniqueKernels[0]->pipeline()->execution(),
                bytes.data(), static_cast<uint32_t>(bytes.size())); !exec) { return exec; }
    } else {
        const GPUBufferSpan root = encodedPackets->front().root();
        if (auto exec = commands.bindExecution(uniqueKernels[0]->pipeline()->execution(),
                &root, static_cast<uint32_t>(sizeof(root))); !exec) { return exec; }
    }

    const vulkan::GeneratedCommandsArguments args{
        .commands = slot->commands.get(),
        .offset = 0,
        .size = uint64_t(sequenceCount) * strideBytes,
        .sequenceCount = sequenceCount,
        .countBuffer = slot->count.get(),
        .countOffset = 0,
    };
    if (auto prep = slot->generated.preprocess(commands, args, commands); !prep) { return prep; }
    if (auto bar = slot->generated.preprocessBarrier(commands); !bar) { return bar; }
    return slot->generated.execute(commands, args, true);
}

} // namespace metallic::render
