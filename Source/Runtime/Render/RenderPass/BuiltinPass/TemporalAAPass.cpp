#include "Runtime/Render/RenderPass/BuiltinPass/TemporalAAPass.h"

#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/Core/TemporalAAParameters.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenLightingHistory.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace metallic::render::builtin_pass {

Result<> TemporalAAResolver::compile(Device& device, std::string& log)
{
    if (!device.capabilities().bindlessDescriptorHeap) {
        log = "TemporalAA requires DeviceCapabilities::bindlessDescriptorHeap";
        return makeError(Error::Unsupported);
    }
    device_ = &device;
    kernel_.clear();
    invalidateHistory();
    if (auto result = history_.initialize(device); !result) {
        log = "TemporalAA failed to initialize HistoryResourceManager";
        return result;
    }

    const auto request = makeTemporalAAShaderRequest();
    const ShaderRequestView requestView(request);
    ShaderCompileResult shader;
    auto result = ShaderRegistry::instance().getShader(requestView.desc(), log)
        .transform([&](auto value) { shader = std::move(value); });
    if (!result) {
        return result;
    }
    return kernel_.initialize(device, ComputeKernelDesc{
        .spirv = shader.spirv,
        .parameters = parameterAbi<TemporalAAParams>(kTemporalAAABI, ParameterTransport::InlinePush),
        .debugName = "TemporalAA",
    }, log);
}

void TemporalAAResolver::clear()
{
    kernel_.clear();
    history_.reset();
    device_ = nullptr;
    invalidateHistory();
}

void TemporalAAResolver::invalidateHistory()
{
    hasHistoryState_ = false;
    lastPreExposedHdr_ = false;
    lastHdrPreExposure_ = 1.0f;
    previousSunIrradianceMax_ = 0.0f;
    lastFormat_ = Format::Unknown;
    lastWidth_ = 0u;
    lastHeight_ = 0u;
    lastResetSerial_ = 0u;
    lastCameraCutSerial_ = 0u;
    lastFrame_ = 0u;
    lastHistoryRevision_ = 0u;
}

Result<> TemporalAAResolver::execute(
    RenderGraphExecutionContext& context,
    const TemporalAAResolveDesc& desc,
    std::span<const RenderGraphStage> trailingStages)
{
    if (!valid() || !desc.inputColor.valid() || !desc.outputColor.valid() ||
        desc.inputColor.view() == nullptr || desc.outputColor.view() == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    const uint32_t width = desc.outputColor.desc().width;
    const uint32_t height = desc.outputColor.desc().height;
    if (width == 0u || height == 0u ||
        desc.inputColor.desc().width != width || desc.inputColor.desc().height != height) {
        return makeError(Error::InvalidArgument);
    }

    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) {
        return makeError(registry.error());
    }
    auto& commands = context.commandBuffer();
    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));

    const Format colorFormat = desc.outputColor.desc().format;
    const auto* view = context.viewConstants();
    const auto* world = context.world();
    const float sunIrradianceMax = world != nullptr ? world->sunIrradianceMax() : 0.0f;
    const uint64_t historyRevision = context.historyResources() != nullptr
        ? (view != nullptr
            ? context.historyResources()->motionReprojectionInvalidationRevision()
            : context.historyResources()->invalidationRevision())
        : 0u;
    const uint32_t cameraCutSerial = view != nullptr ? view->frame[3] : 0u;
    const bool globalSunLightingJump = world != nullptr && hasHistoryState_ &&
        lumenGlobalSunLightingChanged(previousSunIrradianceMax_, sunIrradianceMax);

    const bool reset =
        desc.forceReset ||
        !hasHistoryState_ ||
        (view != nullptr && view->frame[1] == 0u) ||
        lastFrame_ + 1u != context.frameIndex() ||
        lastHistoryRevision_ != historyRevision ||
        lastCameraCutSerial_ != cameraCutSerial ||
        globalSunLightingJump ||
        lastResetSerial_ != desc.resetSerial ||
        lastWidth_ != width ||
        lastHeight_ != height ||
        lastFormat_ != colorFormat ||
        lastPreExposedHdr_ != desc.preExposedHdr;

    history_.beginFrame(context.frameIndex());
    if (reset) {
        history_.invalidateAll();
    }

    const TextureDesc historyDesc{
        .type = TextureType::Texture2D,
        .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
        .format = colorFormat,
        .width = width,
        .height = height,
        .depth = 1u,
        .mipCount = 1u,
        .layerCount = 1u,
        .memoryLocation = MemoryLocation::Device,
    };
    if (auto r = history_.ensureTexture(desc.historyKey, historyDesc, TextureViewDesc{.format = colorFormat}); !r) {
        return r;
    }

    // Compact 4-byte/px ping-pong metadata history (<16 MiB at 1080p for 2 slots):
    //   R = log-disparity depth, G = signed luma gradient, B = flicker energy, A = sample age.
    const std::string metaHistoryKey = std::string(desc.historyKey) + ".meta";
    const TextureDesc metaHistoryDesc{
        .type = TextureType::Texture2D,
        .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
        .format = Format::RGBA8Unorm,
        .width = width,
        .height = height,
        .depth = 1u,
        .mipCount = 1u,
        .layerCount = 1u,
        .memoryLocation = MemoryLocation::Device,
    };
    if (auto r = history_.ensureTexture(metaHistoryKey, metaHistoryDesc,
            TextureViewDesc{.format = Format::RGBA8Unorm}); !r) {
        return r;
    }

    const auto currentHistory = history_.texture(desc.historyKey, HistorySlot::Current);
    const auto previousHistory = history_.texture(desc.historyKey, HistorySlot::Previous);
    const auto currentMeta = history_.texture(metaHistoryKey, HistorySlot::Current);
    const auto previousMeta = history_.texture(metaHistoryKey, HistorySlot::Previous);
    if (currentHistory.texture == nullptr || currentHistory.view == nullptr ||
        currentMeta.texture == nullptr || currentMeta.view == nullptr) {
        return makeError(Error::Failure);
    }

    const bool historyValid = !reset &&
        previousHistory.valid &&
        previousHistory.texture != nullptr &&
        previousHistory.view != nullptr &&
        previousHistory.writtenFrameIndex + 1u == context.frameIndex() &&
        previousMeta.valid &&
        previousMeta.texture != nullptr &&
        previousMeta.view != nullptr &&
        previousMeta.writtenFrameIndex + 1u == context.frameIndex();

    const bool hasMotion = desc.motionVectors.valid() && desc.motionVectors.view() != nullptr &&
        desc.motionVectors.desc().width == width && desc.motionVectors.desc().height == height;
    const bool hasDepth = desc.depth.valid() && desc.depth.view() != nullptr &&
        desc.depth.desc().width == width && desc.depth.desc().height == height;
    const bool hasAlphaMask = desc.alphaBlendMask.valid() && desc.alphaBlendMask.view() != nullptr &&
        desc.alphaBlendMask.desc().width == width && desc.alphaBlendMask.desc().height == height;

    const float safePreExposure = (desc.preExposedHdr && std::isfinite(desc.hdrPreExposure) && desc.hdrPreExposure > 0.0f)
        ? desc.hdrPreExposure : 1.0f;
    const float prevToCurrExposureScale = (desc.preExposedHdr && lastPreExposedHdr_ && lastHdrPreExposure_ > 0.0f)
        ? (safePreExposure / lastHdrPreExposure_) : 1.0f;

    TemporalAAParams params{};
    params.inputColor = writer.sampledImageHandle(desc.inputColor.view());
    params.historyColor = historyValid
        ? writer.sampledImageHandle(previousHistory.view)
        : params.inputColor;
    params.historyMeta = historyValid
        ? writer.sampledImageHandle(previousMeta.view)
        : params.inputColor;
    params.motionVectors = hasMotion
        ? writer.sampledImageHandle(desc.motionVectors.view())
        : params.inputColor;
    params.depth = hasDepth
        ? writer.sampledImageHandle(desc.depth.view())
        : params.inputColor;
    params.alphaBlendMask = hasAlphaMask
        ? writer.sampledImageHandle(desc.alphaBlendMask.view())
        : params.inputColor;
    params.outputColor = writer.storageImageHandle(desc.outputColor.view());
    params.outHistory = writer.storageImageHandle(currentHistory.view);
    params.outHistoryMeta = writer.storageImageHandle(currentMeta.view);
    params.linearSampler = writer.samplerHandle(SamplerDesc{});
    params.width = width;
    params.height = height;
    params.flags =
        (historyValid ? kTemporalAAFlagHistoryValid : 0u) |
        (desc.preExposedHdr ? kTemporalAAFlagPreExposedHdr : 0u) |
        (hasDepth ? kTemporalAAFlagHasDepth : 0u) |
        (hasMotion ? kTemporalAAFlagHasMotion : 0u) |
        (hasAlphaMask ? kTemporalAAFlagHasAlphaMask : 0u);
    params.blendAlpha = std::clamp(std::isfinite(desc.blendAlpha) ? desc.blendAlpha : 0.09f, 0.02f, 1.0f);
    params.varianceGamma = std::clamp(std::isfinite(desc.varianceGamma) ? desc.varianceGamma : 1.25f, 0.5f, 3.0f);
    params.motionRejection = std::clamp(std::isfinite(desc.motionRejection) ? desc.motionRejection : 0.65f, 0.0f, 1.0f);
    params.prevToCurrExposureScale = std::isfinite(prevToCurrExposureScale) && prevToCurrExposureScale > 0.0f
        ? prevToCurrExposureScale : 1.0f;
    params.jitterX = std::isfinite(desc.jitter[0]) ? desc.jitter[0] : 0.0f;
    params.jitterY = std::isfinite(desc.jitter[1]) ? desc.jitter[1] : 0.0f;

    auto encoded = writer.encode(params, kTemporalAAABI, ParameterTransport::InlinePush);
    if (!encoded) {
        return makeError(encoded.error());
    }

    using Access = RenderGraphResourceAccess;
    std::vector<RenderGraphStageUse> uses{
        {desc.inputColorStageName, Access::TextureSampleRead},
        {desc.outputColorStageName, Access::TextureStorageWrite},
        {"taaCurrentHistory", Access::TextureStorageWrite},
        {"taaCurrentMeta", Access::TextureStorageWrite},
    };
    if (hasMotion) {
        uses.push_back({desc.motionStageName, Access::TextureSampleRead});
    }
    if (hasDepth) {
        uses.push_back({desc.depthStageName, Access::TextureSampleRead});
    }
    if (hasAlphaMask) {
        uses.push_back({desc.alphaBlendMaskStageName, Access::TextureSampleRead});
    }

    std::vector<RenderGraphTextureImport> imports{
        {"taaCurrentHistory", currentHistory.texture, currentHistory.view, currentHistory.state,
         ResourceState::ShaderRead},
        {"taaCurrentMeta", currentMeta.texture, currentMeta.view, currentMeta.state,
         ResourceState::ShaderRead},
    };
    if (historyValid) {
        uses.push_back({"taaPreviousHistory", Access::TextureSampleRead});
        uses.push_back({"taaPreviousMeta", Access::TextureSampleRead});
        imports.push_back({"taaPreviousHistory", previousHistory.texture, previousHistory.view,
            previousHistory.state, ResourceState::ShaderRead});
        imports.push_back({"taaPreviousMeta", previousMeta.texture, previousMeta.view,
            previousMeta.state, ResourceState::ShaderRead});
    }

    std::vector<RenderGraphStage> stages;
    stages.reserve(1u + trailingStages.size());
    stages.push_back({desc.stageLabel, uses, [&](CommandBuffer& cmd) {
        auto scope = context.profileScope(cmd, desc.stageLabel);
        return kernel_.dispatch(cmd, *encoded, (width + 7u) / 8u, (height + 7u) / 8u, 1u);
    }});
    for (const auto& extra : trailingStages) {
        stages.push_back(extra);
    }

    if (auto result = context.executeStages(stages, {}, imports); !result) {
        return result;
    }

    if (auto result = history_.publishTextureState(commands, desc.historyKey, HistorySlot::Current,
            ResourceState::ShaderRead, true); !result) {
        return result;
    }
    if (auto result = history_.publishTextureState(commands, metaHistoryKey, HistorySlot::Current,
            ResourceState::ShaderRead, true); !result) {
        return result;
    }

    hasHistoryState_ = true;
    lastPreExposedHdr_ = desc.preExposedHdr;
    lastHdrPreExposure_ = safePreExposure;
    previousSunIrradianceMax_ = sunIrradianceMax;
    lastFormat_ = colorFormat;
    lastWidth_ = width;
    lastHeight_ = height;
    lastResetSerial_ = desc.resetSerial;
    lastCameraCutSerial_ = cameraCutSerial;
    lastFrame_ = context.frameIndex();
    lastHistoryRevision_ = historyRevision;
    return {};
}

namespace {

class TemporalAAPass final : public ComputePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsExternalFrameOverlap() const override { return false; }

    RenderPassReflection reflect(const RenderGraphCompileContext& context) const override
    {
        RenderPassReflection reflection;
        const Format hdrFormat = preExposedHdrEnabled() ? Format::RGBA16Sfloat : Format::RGBA32Sfloat;

        auto& inputColor = reflection.addTextureInput("inputColor", "Jittered HDR input color")
            .texture2D(context.width, context.height)
            .sampledRead();
        inputColor.format = hdrFormat;
        inputColor.usage = inputColor.usage | TextureUsageBits::TransferSource;
        inputColor.stageAccess(RenderGraphResourceAccess::TextureTransferRead);

        auto& motion = reflection.addTextureInput("motionVectors", "UV-space motion vectors to previous frame")
            .texture2D(context.width, context.height)
            .sampledRead();
        motion.format = Format::RG16Sfloat;

        auto& depth = reflection.addTextureInput("depth", "Normalized standard depth (0 near, 1 far)")
            .texture2D(context.width, context.height)
            .sampledRead();
        depth.format = Format::R32Sfloat;

        auto& alphaBlendMask = reflection.addTextureInput(
            "alphaBlendMask", "Optional stochastic ALPHA_BLEND coverage mask")
            .texture2D(context.width, context.height)
            .sampledRead()
            .setOptional();
        alphaBlendMask.format = Format::R8Unorm;

        auto& outputColor = reflection.addTextureOutput("color", "Temporally anti-aliased HDR output color")
            .texture2D(context.width, context.height)
            .storageWrite()
            .transient(RenderGraphInitialization::FullOverwrite);
        outputColor.format = hdrFormat;
        outputColor.colorEncoding = DisplayColorEncoding::SceneLinear;
        outputColor.usage = outputColor.usage | TextureUsageBits::TransferDestination;
        outputColor.stageAccess(RenderGraphResourceAccess::TextureTransferWrite);
        return reflection;
    }

    std::vector<RenderGraphPassThrough> passThroughOutputs(
        const RenderGraphCompileContext&) const override
    {
        if (boolProperty(&properties(), "enabled", true)) {
            return {};
        }
        return {{"inputColor", "color"}};
    }

    std::vector<std::string> unusedInputs(
        const RenderGraphCompileContext&) const override
    {
        if (boolProperty(&properties(), "enabled", true)) {
            return {};
        }
        return {"motionVectors", "depth", "alphaBlendMask"};
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        const auto* source = context.input("inputColor");
        auto* color = context.output("color");
        if (source && color && source != color) {
            color->colorEncoding = source->colorEncoding;
            color->hdrPreExposure = preExposedHdrEnabled() ? source->hdrPreExposure : 1.0f;
        }
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            runtimeBoolSetting("enabled", "Enable Temporal AA", true, true),
            runtimeFloatSetting("blendAlpha", "Static Blend Weight", 0.09f, 0.02f, 0.50f),
            runtimeFloatSetting("varianceGamma", "YCoCg Variance Clamp Gamma", 1.25f, 0.50f, 2.50f),
            runtimeFloatSetting("motionRejection", "Motion Ghosting Rejection", 0.65f, 0.0f, 1.0f),
            runtimeActionCounterSetting("resetSerial", "Reset History", true),
        };
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (context.device == nullptr) {
            log = "TemporalAAPass requires a device";
            return makeError(Error::InvalidArgument);
        }
        const auto preExposed = properties().find("preExposedHdr");
        if (preExposed != properties().end() && !preExposed->is_boolean()) {
            log = "TemporalAAPass preExposedHdr must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        if (!boolProperty(&properties(), "enabled", true)) {
            resolver_.clear();
            return {};
        }
        return resolver_.compile(*context.device, log);
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        const TextureHandle inputColor = context.inputTexture("inputColor");
        const TextureHandle outputColor = context.outputTexture("color");
        if (!inputColor.valid() || !outputColor.valid()) {
            return makeError(Error::InvalidArgument);
        }

        const bool enabled = boolProperty(&context.properties(), "enabled", true);
        const auto encoding = context.input("inputColor")->colorEncoding;
        const bool sceneColor = encoding == DisplayColorEncoding::SceneLinear ||
            encoding == DisplayColorEncoding::ExposedLinear;
        if (!enabled || !sceneColor) {
            resolver_.invalidateHistory();
            if (context.isOutputPassThrough("color")) {
                return {};
            }
            const std::array copyUses{
                RenderGraphStageUse{"inputColor", RenderGraphResourceAccess::TextureTransferRead},
                RenderGraphStageUse{"color", RenderGraphResourceAccess::TextureTransferWrite},
            };
            const RenderGraphStage stages[] = {
                {"TemporalAA bypass copy", copyUses, [&](CommandBuffer& cmd) {
                    return cmd.copyTexture(TextureCopyDesc{
                        .source = inputColor.texture(),
                        .destination = outputColor.texture(),
                        .width = outputColor.desc().width,
                        .height = outputColor.desc().height,
                        .depth = 1u,
                    });
                }},
            };
            return context.executeStages(stages);
        }

        const auto* view = context.viewConstants();
        const std::array<float, 2> jitter = view != nullptr
            ? std::array<float, 2>{view->jitter[0], view->jitter[1]}
            : dlssTemporalJitter(context.frameIndex());

        const auto* inputResource = context.input("inputColor");
        const float hdrPreExposure = (preExposedHdrEnabled() && inputResource != nullptr &&
            std::isfinite(inputResource->hdrPreExposure) && inputResource->hdrPreExposure > 0.0f)
            ? inputResource->hdrPreExposure : 1.0f;

        uint32_t resetSerial = 0u;
        if (context.properties().is_object()) {
            if (auto it = context.properties().find("resetSerial"); it != context.properties().end() && it->is_number()) {
                const int64_t val = it->is_number_integer() ? it->get<int64_t>() : static_cast<int64_t>(it->get<float>());
                resetSerial = val > 0 ? static_cast<uint32_t>(val) : 0u;
            }
        }

        const auto floatProp = [&](const char* key, float fallback, float lo, float hi) {
            if (!context.properties().is_object()) { return fallback; }
            auto it = context.properties().find(key);
            if (it == context.properties().end() || !it->is_number()) { return fallback; }
            const float v = it->get<float>();
            return std::clamp(std::isfinite(v) ? v : fallback, lo, hi);
        };

        const std::string historyKey = "TemporalAAPass." + context.passName() + ".color";
        return resolver_.execute(context, TemporalAAResolveDesc{
            .inputColor = inputColor,
            .outputColor = outputColor,
            .motionVectors = context.inputTexture("motionVectors"),
            .depth = context.inputTexture("depth"),
            .alphaBlendMask = context.inputTexture("alphaBlendMask"),
            .historyKey = historyKey,
            .stageLabel = "Temporal AA",
            .preExposedHdr = preExposedHdrEnabled(),
            .hdrPreExposure = hdrPreExposure,
            .blendAlpha = floatProp("blendAlpha", 0.09f, 0.02f, 1.0f),
            .varianceGamma = floatProp("varianceGamma", 1.25f, 0.50f, 3.0f),
            .motionRejection = floatProp("motionRejection", 0.65f, 0.0f, 1.0f),
            .jitter = jitter,
            .resetSerial = resetSerial,
        });
    }

private:
    bool preExposedHdrEnabled() const
    {
        return boolProperty(&properties(), "preExposedHdr", false);
    }

    TemporalAAResolver resolver_;
};

} // namespace

std::unique_ptr<RenderGraphPass> createTemporalAAPass()
{
    return std::make_unique<TemporalAAPass>();
}

} // namespace metallic::render::builtin_pass
