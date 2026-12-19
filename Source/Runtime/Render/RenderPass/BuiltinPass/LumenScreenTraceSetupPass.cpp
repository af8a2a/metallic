#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/HZBSPD.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenLightingHistory.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenScreenTraceHistory.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/Scene.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <memory>
#include <vector>

namespace metallic::render::builtin_pass {
namespace {

constexpr uint64_t kSnapshotABI = 0x4c554d454e020005ull;
constexpr uint64_t kSpdABI = 0x4c554d454e020008ull;
constexpr uint64_t kTailReduceABI = 0x4c554d454e020007ull;
constexpr uint32_t kMaxClosestHZBMips = 12u;
constexpr uint32_t kSpdTileMips0Extent = 32u;
constexpr uint32_t kMaxInlineSpdTilesPerAxis = 64u;
constexpr uint32_t kScreenTraceExtraDepthBit = 0x10000u;
constexpr SamplerDesc kPointClampSampler{
    .minFilter = SamplerFilter::Nearest,
    .magFilter = SamplerFilter::Nearest,
    .mipFilter = SamplerFilter::Nearest,
    .addressU = SamplerAddressMode::ClampToEdge,
    .addressV = SamplerAddressMode::ClampToEdge,
    .addressW = SamplerAddressMode::ClampToEdge,
};
using Extent = std::array<uint32_t, 2>;

struct LumenScreenTraceView {
    ViewConstants cameras;
    std::array<uint32_t, 4> state;
};
static_assert(sizeof(LumenScreenTraceView) == sizeof(ViewConstants) + 16);

struct LumenScreenTraceSnapshotParams {
    LumenScreenTraceView traceView;
    ShaderSampledImage depth, extraDepth, color, historyDepth, historyColor;
    ShaderStorageImage previousDepth, previousColor, currentDepth, currentColor;
    uint32_t writeCurrentHistory, hasExtraDepth, padding0;
};
static_assert(sizeof(LumenScreenTraceSnapshotParams) == sizeof(LumenScreenTraceView) + 48);

struct LumenClosestHZBSpdParams {
    LumenScreenTraceView traceView;
    ShaderSampledImage depth;
    ShaderSampledImage extraDepth;
    ShaderSampler pointSampler;
    uint32_t mipCount;
    ShaderBuffer spdScratch;
    ShaderBuffer view;
    uint32_t flags;
    uint32_t pad0;
    std::array<ShaderStorageImage, kMaxClosestHZBMips> hzbMips;
    Extent depthExtent;
    Extent activeMip0;
    Extent tileCount;
    std::array<float, 2> invDepthExtent;
};
static_assert(sizeof(LumenClosestHZBSpdParams) == sizeof(LumenScreenTraceView) + 112);

struct LumenClosestHZBBufferReduceParams {
    ShaderBuffer scratch;
    ShaderStorageImage destination;
    Extent sourceExtent;
    Extent destinationExtent;
    uint32_t sourceOffset;
    uint32_t destinationOffset;
    uint32_t writeScratch;
    uint32_t pad0;
};
static_assert(sizeof(LumenClosestHZBBufferReduceParams) == 40);

struct HZBLayout {
    Extent baseExtent;
    uint32_t mipCount;
};

HZBLayout hzbLayout(Extent fullExtent)
{
    // UE 5.7.4 SceneTextureReductions.cpp BuildHZB.
    const Extent baseExtent{std::max(1u, std::bit_ceil(std::max(fullExtent[0], 1u)) >> 1),
        std::max(1u, std::bit_ceil(std::max(fullExtent[1], 1u)) >> 1)};
    const uint32_t mipCount = std::clamp(
        static_cast<uint32_t>(std::bit_width(std::max(baseExtent[0], baseExtent[1]))) - 1u,
        1u, kMaxClosestHZBMips);
    return {baseExtent, mipCount};
}

using ScreenTraceHistoryContent = std::array<uint64_t, 11>;

struct CachedHZBMipViews {
    std::weak_ptr<void> allocation;
    Format format{};
    uint32_t mipCount = 0;
    std::vector<std::shared_ptr<TextureView>> views;
};

class LumenScreenTraceSetupPass final : public ComputePass {
public:
    RenderPassReflection reflect(const RenderGraphCompileContext& context) const override;
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override;
    Result<> execute(RenderGraphExecutionContext& context) override;
    bool supportsFrameOverlap() const override { return true; }
    bool supportsExternalFrameOverlap() const override { return false; }
    bool supportsAsyncQueue() const override { return asyncCompute(); }
    QueueType queueType() const override { return asyncCompute() ? QueueType::Compute : QueueType::Graphics; }

private:
    bool asyncCompute() const
    {
        const auto prop = properties().find("asyncCompute");
        return prop != properties().end() && prop->is_boolean() && prop->get<bool>();
    }

    bool usesCompositedHistory() const
    {
        const auto source = properties().find("historySource");
        return source != properties().end() && *source == "composited";
    }

    bool zeroCopyHistory() const
    {
        const auto prop = properties().find("zeroCopyHistory");
        return prop != properties().end() && prop->is_boolean() && prop->get<bool>();
    }

    Result<const std::vector<std::shared_ptr<TextureView>>*> resolveMipViews(Texture& texture, uint32_t requiredMips)
    {
        const auto allocation = texture.retainAllocation();
        const Format fmt = texture.desc().format;
        std::erase_if(cachedMipViews_, [](const CachedHZBMipViews& entry) { return entry.allocation.expired(); });
        for (const auto& entry : cachedMipViews_) {
            if (entry.allocation.lock() == allocation && entry.format == fmt && entry.mipCount >= requiredMips) {
                return &entry.views;
            }
        }
        CachedHZBMipViews created;
        created.allocation = allocation;
        created.format = fmt;
        created.mipCount = texture.desc().mipCount;
        created.views.reserve(created.mipCount);
        for (uint32_t mip = 0; mip < created.mipCount; ++mip) {
            auto view = device_->createTextureView(texture, TextureViewDesc{
                .format = fmt,
                .range = {.baseMip = mip, .mipCount = 1u, .baseLayer = 0u, .layerCount = 1u},
            });
            if (!view || !*view) {
                return makeError(view ? Error::Failure : view.error());
            }
            created.views.emplace_back(std::move(*view));
        }
        cachedMipViews_.push_back(std::move(created));
        return &cachedMipViews_.back().views;
    }

    Result<> ensureSpdScratchBuffer(uint64_t requiredBytes)
    {
        if (spdScratch_ && spdScratch_->desc().size >= requiredBytes) {
            return {};
        }
        const uint64_t allocBytes = std::max<uint64_t>(requiredBytes,
            uint64_t(1u + kMaxInlineSpdTilesPerAxis * kMaxInlineSpdTilesPerAxis) * sizeof(uint32_t));
        auto buf = device_->createBuffer({
            .size = allocBytes,
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!buf || !*buf) {
            return makeError(buf ? Error::Failure : buf.error());
        }
        spdScratch_ = std::shared_ptr<Buffer>(std::move(*buf));
        spdScratchControl_->zeroed = false;
        return {};
    }

    struct SpdScratchControl {
        GPUCompletionPoint lastAcceptedCompletion;
        bool zeroed = false;
    };

    Device* device_ = nullptr;
    HistoryResourceManager history_;
    std::array<std::string, 2> historyNames_;
    ScreenTraceHistoryContent previousContent_{};
    uint64_t previousFrame_ = 0;
    uint64_t previousGeometryTransformRevision_ = 0;
    float previousSunIrradianceMax_ = 0.0f;
    ComputeKernel snapshot_, spd_, tailReduce_;
    std::shared_ptr<Buffer> spdScratch_;
    std::shared_ptr<SpdScratchControl> spdScratchControl_ = std::make_shared<SpdScratchControl>();
    std::shared_ptr<Buffer> spdZeroReset_;
    std::vector<CachedHZBMipViews> cachedMipViews_;
};

RenderPassReflection LumenScreenTraceSetupPass::reflect(const RenderGraphCompileContext& context) const
{
    RenderPassReflection reflection;
    const bool zeroCopy = zeroCopyHistory();
    {
        auto& depth = reflection.addTextureInput("depth", "Current reversed-Z scene depth").sampledRead();
        depth.format = Format::D32Sfloat;
        if (zeroCopy) { depth.matchOutputExtent = false; }
    }
    {
        auto& extraDepth = reflection.addTextureInput(
            "extraDepth", "Optional reversed-Z non-opaque depth (e.g. dense hair strands) merged into closest HZB")
            .sampledRead().setOptional();
        extraDepth.format = Format::R32Sfloat;
        if (zeroCopy) { extraDepth.matchOutputExtent = false; }
    }
    if (!usesCompositedHistory()) {
        reflection.addTextureInput("color", "Scene-linear color before indirect diffuse").sampledRead().format = Format::RGBA32Sfloat;
    }
    const auto layout = hzbLayout({context.width, context.height});
    auto& closestHZB = reflection.addTextureOutput(
        "closestHZB", "Closest reversed-Z depth hierarchy (2D R16F mip chain)")
        .texture2D(layout.baseExtent[0], layout.baseExtent[1])
        .mips(layout.mipCount)
        .storageWrite()
        .transient(RenderGraphInitialization::FullOverwrite);
    closestHZB.format = Format::R16Sfloat;
    closestHZB.matchOutputExtent = false;

    reflection.addBufferOutput("traceView", "Camera and screen trace history validity")
        .buffer(sizeof(LumenScreenTraceView), sizeof(LumenScreenTraceView)).storageWrite()
        .transient(RenderGraphInitialization::FullOverwrite);

    if (!zeroCopyHistory()) {
        reflection.addTextureOutput("previousDepth", "Previous reversed-Z scene depth")
            .storageWrite().transient(RenderGraphInitialization::FullOverwrite).format = Format::R32Sfloat;
        auto& previousColor = reflection.addTextureOutput("previousColor", "Previous scene-linear color for screen trace hits")
            .storageWrite().transient(RenderGraphInitialization::FullOverwrite);
        previousColor.format = Format::RGBA32Sfloat;
        previousColor.colorEncoding = DisplayColorEncoding::SceneLinear;
    }
    return reflection;
}

Result<> LumenScreenTraceSetupPass::compile(const RenderGraphCompileContext& context, std::string& log)
{
    const auto dynamic = properties().find("dynamicReprojection");
    if (dynamic != properties().end() && !dynamic->is_boolean()) {
        log = "Lumen screen trace dynamicReprojection must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto asyncProp = properties().find("asyncCompute");
    if (asyncProp != properties().end() && !asyncProp->is_boolean()) {
        log = "Lumen screen trace asyncCompute must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto zeroCopyProp = properties().find("zeroCopyHistory");
    if (zeroCopyProp != properties().end() && !zeroCopyProp->is_boolean()) {
        log = "Lumen screen trace zeroCopyHistory must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto source = properties().find("historySource");
    if (source != properties().end() && *source != "deferred" && *source != "composited") {
        log = "Lumen screen trace historySource must be deferred or composited";
        return makeError(Error::InvalidArgument);
    }
    if (zeroCopyHistory() && !usesCompositedHistory()) {
        log = "Lumen screen trace zeroCopyHistory=true requires historySource=composited";
        return makeError(Error::InvalidArgument);
    }
    if (usesCompositedHistory()) {
        const auto producer = properties().find("historyProducer");
        if (producer == properties().end() || !producer->is_string() || producer->get_ref<const std::string&>().empty()) {
            log = "Lumen composited screen history requires the name of a historyProducer pass";
            return makeError(Error::InvalidArgument);
        }
        historyNames_ = lumenScreenTraceHistoryNames(producer->get_ref<const std::string&>());
    } else {
        historyNames_ = {"sceneDepth", "directColor"};
    }

    device_ = context.device;
    if (!usesCompositedHistory()) {
        if (auto result = history_.initialize(*device_); !result) { return result; }
    }
    previousFrame_ = 0;
    previousContent_ = {};
    cachedMipViews_.clear();
    spdScratch_.reset();
    spdScratchControl_ = std::make_shared<SpdScratchControl>();

    auto zeroBuf = device_->createBuffer({
        .size = sizeof(uint32_t),
        .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    if (!zeroBuf || !*zeroBuf) {
        log = "Failed to create LumenScreenTraceSetupPass SPD counter reset buffer";
        return makeError(zeroBuf ? Error::Failure : zeroBuf.error());
    }
    if (auto* mapped = (*zeroBuf)->map()) {
        const uint32_t zero = 0u;
        std::memcpy(mapped, &zero, sizeof(zero));
        (*zeroBuf)->flush({0, sizeof(zero)});
        (*zeroBuf)->unmap();
    } else {
        return makeError(Error::Failure);
    }
    spdZeroReset_ = std::shared_ptr<Buffer>(std::move(*zeroBuf));

    constexpr char module[] = "Features/DistanceField/LumenScreenTraceSetup";
    constexpr char shaderPath[] = PROJECT_SOURCE_DIR "/Shaders";
    const std::array waveDefines{SlangMacroDefine{kHZBSPDWaveOpsDefine,
        supportsHzbSpdWaveOps(device_->capabilities()) ? "1" : "0"}};
    if (auto result = ShaderRegistry::instance().getComputeKernel(*device_,
        {.moduleName = module, .entryPointName = "lumenClosestHZBSpdMain", .searchPath = shaderPath,
            .macroDefines = waveDefines},
        {.parameters = parameterAbi<LumenClosestHZBSpdParams>(kSpdABI), .debugName = "LumenClosestHZBSpd"},
        spd_, log); !result) {
        return result;
    }
    if (!zeroCopyHistory()) {
        if (auto result = ShaderRegistry::instance().getComputeKernel(*device_,
            {.moduleName = module, .entryPointName = "lumenScreenTraceSnapshotMain", .searchPath = shaderPath},
            {.parameters = parameterAbi<LumenScreenTraceSnapshotParams>(kSnapshotABI), .debugName = "LumenScreenTraceSnapshot"},
            snapshot_, log); !result) {
            return result;
        }
    }
    return ShaderRegistry::instance().getComputeKernel(*device_,
        {.moduleName = module, .entryPointName = "lumenClosestHZBBufferReduceMain", .searchPath = shaderPath},
        {.parameters = parameterAbi<LumenClosestHZBBufferReduceParams>(kTailReduceABI), .debugName = "LumenClosestHZBBufferReduce"},
        tailReduce_, log);
}

Result<> LumenScreenTraceSetupPass::execute(RenderGraphExecutionContext& context)
{
    const auto* view = context.viewConstants();
    if (!view) { return makeError(Error::InvalidArgument); }
    const auto depthInput = context.inputTexture("depth");
    const auto hzbOutput = context.outputTexture("closestHZB");
    const Extent extent{depthInput.desc().width, depthInput.desc().height};
    const auto layout = hzbLayout(extent);
    if (layout.baseExtent[0] > hzbOutput.desc().width ||
        layout.baseExtent[1] > hzbOutput.desc().height ||
        layout.mipCount > hzbOutput.desc().mipCount) {
        spdlog::error("LumenScreenTraceSetupPass closestHZB texture ({}x{}, {} mips) is smaller than depth {}x{} layout ({}x{}, {} mips)",
            hzbOutput.desc().width, hzbOutput.desc().height, hzbOutput.desc().mipCount,
            extent[0], extent[1], layout.baseExtent[0], layout.baseExtent[1], layout.mipCount);
        return makeError(Error::InvalidArgument);
    }

    const auto* world = context.world();
    const auto* scene = world ? world->scene() : context.runtimeScene();
    const auto* globalHistory = context.historyResources();
    const bool dynamic = properties().value("dynamicReprojection", false);
    const uint64_t geometryTransformRevision = scene ? scene->geometryTransformRevision() : 0;
    const float sunIrradianceMax = world ? world->sunIrradianceMax() : 0.0f;
    const ScreenTraceHistoryContent content{
        globalHistory ? (dynamic ? globalHistory->motionReprojectionInvalidationRevision() :
            globalHistory->sunLightingReprojectionInvalidationRevision()) : 0,
        scene ? scene->resourceIdentity() : 0,
        dynamic && scene ? scene->sceneGraph().lifetimeRevision() : 0,
        dynamic && scene ? scene->sceneGraph().structuralRevision() : 0,
        scene ? scene->contentRevision() : 0,
        !dynamic ? geometryTransformRevision : 0,
        scene ? scene->visibilityRevision() : 0,
        world ? world->nonSunLightingRevision() : 0,
        world ? world->environmentRevision() : 0,
        extent[0], extent[1],
    };
    const bool compositedHistory = usesCompositedHistory();
    const bool zeroCopy = zeroCopyHistory();
    auto& history = compositedHistory ? context.graphHistoryResources() : history_;
    // Reject stale scene color on the frame that resets diffuse accumulation.
    const bool previousContentValid = previousContent_ == content && previousFrame_ + 1 == context.frameIndex() &&
        view->frame[1] != 0u && !lumenGlobalSunLightingChanged(previousSunIrradianceMax_, sunIrradianceMax);
    if (!compositedHistory) {
        // Keep the Deferred comparison path reprojectable during ordinary camera motion.
        history.beginFrame(context.frameIndex());
        if (!previousContentValid) { history.invalidateAll(); }
        if (auto result = ensureLumenScreenTraceHistory(history, historyNames_, extent[0], extent[1]); !result) {
            return result;
        }
    }
    const auto previousDepth = history.texture(historyNames_[0], HistorySlot::Previous);
    const auto previousColor = history.texture(historyNames_[1], HistorySlot::Previous);
    const auto matchesFrame = [&](const HistoryTextureRef& texture) {
        return texture.valid && texture.desc->width == extent[0] && texture.desc->height == extent[1];
    };
    const bool historyValid = previousContentValid && matchesFrame(previousDepth) && matchesFrame(previousColor);

    const auto extraDepth = context.inputTexture("extraDepth");
    const bool hasExtraDepth = extraDepth.valid();
    const bool requiresHitReprojection = dynamic && previousGeometryTransformRevision_ != geometryTransformRevision;
    const uint32_t historyMode = historyValid ? (requiresHitReprojection ? 2u : 1u) : 0u;
    const LumenScreenTraceView traceView{
        .cameras = *view,
        .state = {
            historyMode,
            layout.baseExtent[0],
            layout.baseExtent[1],
            layout.mipCount | (hasExtraDepth ? kScreenTraceExtraDepthBit : 0u),
        },
    };

    auto mipViewsResult = resolveMipViews(*hzbOutput.texture(), layout.mipCount);
    if (!mipViewsResult) { return makeError(mipViewsResult.error()); }
    const auto& mipViews = **mipViewsResult;

    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }
    auto& commands = context.commandBuffer();
    for (uint32_t mip = 0; mip < layout.mipCount; ++mip) {
        if (auto r = commands.retainResource(mipViews[mip]); !r) { return r; }
    }
    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));

    // Dispatch only the tiles covering active viewport mip-0 texels (saves >50% WGs on non-Po2 viewports).
    const Extent activeMip0{
        std::min(std::max(1u, (extent[0] + 1u) / 2u), layout.baseExtent[0]),
        std::min(std::max(1u, (extent[1] + 1u) / 2u), layout.baseExtent[1]),
    };
    const Extent tileCount{
        std::max(1u, (activeMip0[0] + kSpdTileMips0Extent - 1u) / kSpdTileMips0Extent),
        std::max(1u, (activeMip0[1] + kSpdTileMips0Extent - 1u) / kSpdTileMips0Extent),
    };
    const bool needsTail = layout.mipCount > 6u;
    const bool runInlineTail = needsTail &&
        tileCount[0] <= kMaxInlineSpdTilesPerAxis && tileCount[1] <= kMaxInlineSpdTilesPerAxis;
    const uint64_t tileElements = uint64_t(tileCount[0]) * tileCount[1];
    const uint64_t requiredScratchBytes = runInlineTail
        ? (1ull + tileElements) * sizeof(uint32_t)
        : (1ull + tileElements * 2ull) * sizeof(uint32_t);
    if (auto r = ensureSpdScratchBuffer(requiredScratchBytes); !r) { return r; }
    const auto& scratchBuf = spdScratch_;
    if (auto r = commands.retainResource(scratchBuf); !r) { return r; }
    if (auto r = commands.retainResource(spdZeroReset_); !r) { return r; }
    auto scratchCtrl = spdScratchControl_;
    const bool previousScratchZeroed = scratchCtrl->zeroed;
    if (needsTail) {
        RenderFrameContext* scratchFrame = RenderFrameContext::from(commands);
        const GPUCompletionPoint scratchCompletion = scratchFrame != nullptr ? scratchFrame->completion() : GPUCompletionPoint{};
        if (scratchCompletion.valid() &&
            scratchCtrl->lastAcceptedCompletion.valid() &&
            scratchCtrl->lastAcceptedCompletion.isSubmitted() &&
            !scratchCtrl->lastAcceptedCompletion.isCancelled() &&
            !scratchCtrl->lastAcceptedCompletion.isComplete() &&
            !scratchCtrl->lastAcceptedCompletion.sameSubmission(scratchCompletion)) {
            if (auto r = addCommandDependency(commands, scratchCtrl->lastAcceptedCompletion); !r) { return r; }
        }
        auto scratchTx = std::make_shared<SubmissionTransaction>(
            [scratchCtrl, scratchCompletion]() {
                if (scratchCompletion.valid()) { scratchCtrl->lastAcceptedCompletion = scratchCompletion; }
            },
            [scratchCtrl, previousScratchZeroed]() {
                scratchCtrl->zeroed = previousScratchZeroed;
            });
        if (auto r = commands.addSubmissionTransaction(scratchTx); !r) { return r; }
    }

    using Access = RenderGraphResourceAccess;
    std::vector<RenderGraphStage> stages;
    std::vector<RenderGraphBufferImport> bufferImports;
    std::vector<RenderGraphTextureImport> textures;

    const ShaderSampledImage depthHandle = writer.sampledImageHandle(depthInput.view());
    const ShaderSampledImage extraDepthHandle = hasExtraDepth
        ? writer.sampledImageHandle(extraDepth.view()) : depthHandle;

    // Stage 0 (optional, first frame only): zero-initialize the SPD atomic counter slot.
    const bool initCounter = needsTail && !previousScratchZeroed;
    if (needsTail) {
        auto scratchSlice = scratchBuf->slice();
        if (!scratchSlice) { return makeError(scratchSlice.error()); }
        bufferImports.push_back({"spdScratch", *scratchSlice, Access::BufferStorageReadWrite});
    }
    std::vector<RenderGraphStageUse> initCounterUses;
    if (initCounter) {
        initCounterUses.push_back({"spdScratch", Access::BufferTransferWrite});
        stages.push_back({"Initialize closest HZB SPD counter", initCounterUses,
            [src = spdZeroReset_.get(), dst = scratchBuf.get()](CommandBuffer& cmd) -> Result<> {
                auto srcSlice = src->slice({0, sizeof(uint32_t)});
                auto dstSlice = dst->slice({0, sizeof(uint32_t)});
                if (!srcSlice) { return makeError(srcSlice.error()); }
                if (!dstSlice) { return makeError(dstSlice.error()); }
                return cmd.copyBuffer(*srcSlice, *dstSlice);
            }});
    }

    // Stage 1 (legacy copy mode only): snapshot previous/current history textures.
    std::vector<RenderGraphStageUse> snapshotUses;
    EncodedParameters encodedSnapshot{};
    if (!zeroCopy) {
        LumenScreenTraceSnapshotParams snap{};
        snap.traceView = traceView;
        snap.depth = depthHandle;
        snap.extraDepth = extraDepthHandle;
        if (historyValid) {
            snap.historyDepth = writer.sampledImageHandle(previousDepth.view);
            snap.historyColor = writer.sampledImageHandle(previousColor.view);
        }
        snap.previousDepth = writer.storageImageHandle(context.outputTexture("previousDepth").view());
        snap.previousColor = writer.storageImageHandle(context.outputTexture("previousColor").view());
        snap.hasExtraDepth = hasExtraDepth ? 1u : 0u;
        snapshotUses = {
            {"previousDepth", Access::TextureStorageWrite},
            {"previousColor", Access::TextureStorageWrite},
        };
        if (!compositedHistory) {
            const auto currentDepth = history.texture(historyNames_[0], HistorySlot::Current);
            const auto currentColor = history.texture(historyNames_[1], HistorySlot::Current);
            snap.color = writer.sampledImageHandle(context.inputTexture("color").view());
            snap.currentDepth = writer.storageImageHandle(currentDepth.view);
            snap.currentColor = writer.storageImageHandle(currentColor.view);
            snap.writeCurrentHistory = 1u;
            snapshotUses.insert(snapshotUses.end(), {
                {"depth", Access::TextureSampleRead},
                {"color", Access::TextureSampleRead},
                {"historyCurrentDepth", Access::TextureStorageWrite},
                {"historyCurrentColor", Access::TextureStorageWrite},
            });
            if (hasExtraDepth) {
                snapshotUses.push_back({"extraDepth", Access::TextureSampleRead});
            }
            textures.push_back({"historyCurrentDepth", currentDepth.texture, currentDepth.view, currentDepth.state, ResourceState::ShaderRead});
            textures.push_back({"historyCurrentColor", currentColor.texture, currentColor.view, currentColor.state, ResourceState::ShaderRead});
        }
        if (historyValid) {
            snapshotUses.push_back({"historyPreviousDepth", Access::TextureSampleRead});
            snapshotUses.push_back({"historyPreviousColor", Access::TextureSampleRead});
            textures.push_back({"historyPreviousDepth", previousDepth.texture, previousDepth.view, previousDepth.state, ResourceState::ShaderRead});
            textures.push_back({"historyPreviousColor", previousColor.texture, previousColor.view, previousColor.state, ResourceState::ShaderRead});
        }
        const auto encSnap = writer.encode(snap, kSnapshotABI);
        if (!encSnap) { return makeError(encSnap.error()); }
        encodedSnapshot = *encSnap;
        stages.push_back({"Snapshot scene history", snapshotUses, [this, encodedSnapshot, extent](CommandBuffer& cmd) {
            return snapshot_.dispatch(cmd, encodedSnapshot, (extent[0] + 7u) / 8u, (extent[1] + 7u) / 8u);
        }});
    }

    // Stage 2: Single-Pass SPD 2D Mip-Chain Closest HZB + traceView publication.
    LumenClosestHZBSpdParams spdParams{};
    spdParams.traceView = traceView;
    spdParams.depth = depthHandle;
    spdParams.extraDepth = extraDepthHandle;
    spdParams.pointSampler = writer.samplerHandle(kPointClampSampler);
    spdParams.mipCount = layout.mipCount;
    spdParams.spdScratch = writer.buffer(scratchBuf.get());
    spdParams.view = writer.buffer(context.outputBuffer("traceView").buffer());
    spdParams.flags = (hasExtraDepth ? 1u : 0u) | (runInlineTail ? 2u : 0u);
    const ShaderStorageImage mip0Handle = writer.storageImageHandle(mipViews[0].get());
    for (uint32_t mip = 0; mip < kMaxClosestHZBMips; ++mip) {
        spdParams.hzbMips[mip] = mip < layout.mipCount
            ? writer.storageImageHandle(mipViews[mip].get())
            : mip0Handle;
    }
    spdParams.depthExtent = extent;
    spdParams.activeMip0 = activeMip0;
    spdParams.tileCount = tileCount;
    spdParams.invDepthExtent = {
        1.0f / static_cast<float>(std::max(extent[0], 1u)),
        1.0f / static_cast<float>(std::max(extent[1], 1u)),
    };
    const auto encSpd = writer.encode(spdParams, kSpdABI);
    if (!encSpd) { return makeError(encSpd.error()); }

    std::vector<RenderGraphStageUse> spdUses{
        {"depth", Access::TextureSampleRead},
        {"closestHZB", Access::TextureStorageWrite},
        {"traceView", Access::BufferStorageWrite},
    };
    if (hasExtraDepth) {
        spdUses.push_back({"extraDepth", Access::TextureSampleRead});
    }
    if (needsTail) {
        spdUses.push_back({"spdScratch", Access::BufferStorageReadWrite});
    }
    stages.push_back({"Build closest HZB (SPD)", spdUses, [this, encoded = *encSpd, tileCount](CommandBuffer& cmd) {
        return spd_.dispatch(cmd, encoded, tileCount[0], tileCount[1], 1u);
    }});

    // Fallback (> 4K resolutions with > 64x64 mip-5 tiles): reduce mips 6..mipCount-1 via scratch buffer.
    const RenderGraphStageUse tailUses[] = {
        {"spdScratch", Access::BufferStorageReadWrite},
        {"closestHZB", Access::TextureStorageWrite},
    };
    if (needsTail && !runInlineTail) {
        Extent srcExt = tileCount;
        uint32_t srcOffset = 1u;
        uint32_t dstOffset = 1u + static_cast<uint32_t>(tileElements);
        for (uint32_t mip = 6u; mip < layout.mipCount; ++mip) {
            const Extent dstExt{std::max(1u, (srcExt[0] + 1u) / 2u), std::max(1u, (srcExt[1] + 1u) / 2u)};
            const bool moreMips = (mip + 1u) < layout.mipCount;
            const auto encTail = writer.encode(LumenClosestHZBBufferReduceParams{
                .scratch = spdParams.spdScratch,
                .destination = spdParams.hzbMips[mip],
                .sourceExtent = srcExt,
                .destinationExtent = dstExt,
                .sourceOffset = srcOffset,
                .destinationOffset = dstOffset,
                .writeScratch = moreMips ? 1u : 0u,
                .pad0 = 0u,
            }, kTailReduceABI);
            if (!encTail) { return makeError(encTail.error()); }
            stages.push_back({"Reduce closest HZB tail", tailUses, [this, encoded = *encTail, dstExt](CommandBuffer& cmd) {
                return tailReduce_.dispatch(cmd, encoded, (dstExt[0] + 7u) / 8u, (dstExt[1] + 7u) / 8u);
            }});
            srcExt = dstExt;
            std::swap(srcOffset, dstOffset);
        }
    }

    if (auto result = context.executeStages(stages, bufferImports, textures); !result) { return result; }
    if (initCounter) {
        scratchCtrl->zeroed = true;
    }
    if (!zeroCopy) {
        for (const auto& name : historyNames_) {
            if (!compositedHistory) {
                if (auto result = history.publishTextureState(commands, name,
                    HistorySlot::Current, ResourceState::ShaderRead, true); !result) { return result; }
            }
            if (historyValid) {
                if (auto result = history.publishTextureState(commands, name,
                    HistorySlot::Previous, ResourceState::ShaderRead); !result) { return result; }
            }
        }
    }
    previousContent_ = content;
    previousFrame_ = context.frameIndex();
    previousGeometryTransformRevision_ = geometryTransformRevision;
    previousSunIrradianceMax_ = sunIrradianceMax;
    return {};
}

} // namespace

std::unique_ptr<RenderGraphPass> createLumenScreenTraceSetupPass()
{
    return std::make_unique<LumenScreenTraceSetupPass>();
}

} // namespace metallic::render::builtin_pass
