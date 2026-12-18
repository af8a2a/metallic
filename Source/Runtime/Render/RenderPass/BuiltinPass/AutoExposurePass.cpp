#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/PostProcessParameters.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"

#include <chrono>

namespace metallic::render::builtin_pass {
namespace {

class AutoExposurePass final : public ComputePass {
public:
    // Adaptation stays on graphics. The private history import lets the stage
    // planner order consecutive frames without a CPU readback or wait.
    bool supportsFrameOverlap() const override { return true; }
    std::vector<std::string> debugCheckpoints() const override { return {"PostprocessParameters", "AfterPass"}; }
    bool supportsAsyncQueue() const override { return false; }

    RenderPassReflection reflect(const RenderGraphCompileContext& context) const override
    {
        RenderPassReflection reflection;
        auto& source = reflection.addTextureInput("source", "Linear physical HDR radiance; no tone mapping");
        source.sampledRead();
        source.format = Format::Unknown;
        auto& color = reflection.addTextureOutput("color", "Exposed color; HDR display mapping occurs in FinalBlit");
        // Apply dispatches cover every output texel, including every tone-curve
        // branch; adaptation history remains in the separate persistent buffer.
        color.storageWrite().transient(RenderGraphInitialization::FullOverwrite);
        color.format = Format::RGBA16Sfloat;
        color.colorEncoding = DisplayColorEncoding::ExposedLinear;
        reflection.addBufferOutput("histogram", "64-bin luminance histogram per 16x16 tile")
            .buffer(uint64_t((context.width + 15) / 16) * ((context.height + 15) / 16) * 64 * 4, 4)
            .bufferLayout("u32")
            .storageReadWrite();
        reflection.addBufferOutput("exposure", "float4: multiplier, adapted EV100, target EV100, luminance")
            .buffer(16, 16).bufferLayout("AutoExposureState").storageReadWrite();
        if (boolProperty(&properties(), "publishProbeExposure", false)) {
            reflection.addBufferOutput("savedProbeExposure", "Metered exposure for next frame's Lumen screen probes")
                .buffer(16, 16).bufferLayout("AutoExposureState").storageWrite()
                .temporalWrite(kLumenProbeExposureHistory, /*graphOwned=*/true, /*perPassScope=*/false);
        }
        return reflection;
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        if (const auto* source = context.input("source")) {
            if (auto* color = context.output("color")) {
                const bool decodedSrgb = source->colorEncoding == DisplayColorEncoding::sRGB &&
                    (source->desc.format == Format::RGBA8sRGB || source->desc.format == Format::BGRA8sRGB);
                color->colorEncoding = decodedSrgb ? DisplayColorEncoding::DisplayLinearRec709 :
                    (isDisplayEncoding(source->colorEncoding) ? source->colorEncoding : DisplayColorEncoding::ExposedLinear);
            }
        }
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            runtimeFloatSetting("artisticExposure", "Output Multiplier", 1.0f, 0.001f, 16.0f),
            runtimeFloatSetting("sourceExposure", "Input Pre-exposure", 1.0f, 0.000001f, 65536.0f),
            RenderGraphRuntimeSetting{.key = "resetSerial", .label = "Reset Adaptation",
                .type = RenderGraphRuntimeSettingType::ActionCounter, .defaultValue = 0},
        };
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        device_ = context.device;
        if (context.device == nullptr) { return makeError(Error::InvalidArgument); }
        const auto preExposedHdr = properties().find("preExposedHdr");
        if (preExposedHdr != properties().end() && !preExposedHdr->is_boolean()) {
            log = "AutoExposurePass preExposedHdr must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        const char* entries[] = {
            "autoExposureHistogramMain", "autoExposureReducePartialMain",
            "autoExposureReduceMain", "autoExposureApplyMain",
        };
        for (size_t i = 0; i < programs_.size(); ++i) {
            if (programs_[i].valid()) { continue; }
            auto result = ShaderRegistry::instance().getComputeKernel(*context.device,
                {.moduleName = "Features/PostProcess/AutoExposure",
                    .entryPointName = entries[i], .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, {
                .parameters = parameterAbi<AutoExposureParams>(kAutoExposureABI, ParameterTransport::InlinePush),
                .debugName = entries[i],
            }, programs_[i], log);
            if (!result) { return result; }
        }
        state_ = std::make_shared<State>();
        // Element 0 holds persistent adaptation history; elements [1..] hold transient partial bin sums
        // written cleanly per frame without changing the public AutoExposureParams 128-byte push ABI.
        constexpr uint64_t kHistoryBufferBytes = (1ull + uint64_t(kReduceMaxPartialGroups) * 16ull) * 16ull;
        return context.device->createBuffer({.size = kHistoryBufferBytes, .structureStride = 16,
            .usage = BufferUsageBits::Storage}).transform([&](auto rhiValue) { state_->history = std::move(rhiValue); });
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        const TextureHandle source = context.inputTexture("source");
        const TextureHandle color = context.outputTexture("color");
        const BufferHandle histogram = context.outputBuffer("histogram");
        const BufferHandle exposure = context.outputBuffer("exposure");
        if (!source.valid() || source.view() == nullptr || !color.valid() || color.view() == nullptr ||
            !histogram.valid() || !exposure.valid() || state_ == nullptr || state_->history == nullptr ||
            source.desc().width != context.width() || source.desc().height != context.height()) {
            return makeError(Error::InvalidArgument);
        }
        const auto* sourceResource = context.input("source");
        const bool bypass = sourceResource && isDisplayEncoding(sourceResource->colorEncoding);
        switch (source.desc().format) {
        case Format::RGBA8Unorm:
        case Format::BGRA8Unorm:
        case Format::RGBA8sRGB:
        case Format::BGRA8sRGB:
            if (!bypass) { return makeError(Error::InvalidArgument); }
            break;
        case Format::RGBA16Sfloat:
        case Format::RGBA32Sfloat:
        case Format::RG32Sfloat:
        case Format::R32Sfloat:
        case Format::B10G11R11UfloatPack32:
            break;
        default:
            return makeError(Error::InvalidArgument);
        }
        const scene::LightingSettings fallback;
        const auto& lighting = context.world() != nullptr ? context.world()->lighting() : fallback;
        const auto& settings = lighting.autoExposure;
        if (!scene::validAutoExposureSettings(settings)) { return makeError(Error::InvalidArgument); }
        const auto now = std::chrono::steady_clock::now();
        const float elapsed = std::chrono::duration<float>(now - lastTime_).count();
        const uint64_t identity = context.runtimeScene() != nullptr ? context.runtimeScene()->resourceIdentity() : 0;
        const int resetSerial = context.properties().value("resetSerial", 0);
        const bool reset = !state_->valid || width_ != context.width() || height_ != context.height() ||
            sceneIdentity_ != identity || resetSerial_ != resetSerial || automatic_ != settings.enabled;
        // A fixed timestep is useful for offline rendering and deterministic GPU tests.
        const float fixedDelta = context.properties().value("adaptationDeltaSeconds", 0.0f);
        const float delta = std::isfinite(fixedDelta) && fixedDelta > 0.0f ? fixedDelta : elapsed;
        const float baseSourceExposure = finiteProperty(context.properties(), "sourceExposure", 1.0f, 0.000001f, 65536.0f);
        const float upstreamPreExposure = (sourceResource != nullptr &&
            std::isfinite(sourceResource->hdrPreExposure) && sourceResource->hdrPreExposure > 0.0f)
            ? sourceResource->hdrPreExposure : 1.0f;
        const float effectivePreExposure = (upstreamPreExposure == 1.0f &&
            boolProperty(&context.properties(), "preExposedHdr", false))
            ? computeSceneHdrPreExposure(context.world(), context.runtimeScene())
            : upstreamPreExposure;
        const float effectiveSourceExposure = std::clamp(baseSourceExposure * effectivePreExposure, 0.000001f, 65536.0f);
        AutoExposurePush push{
            context.width(), context.height(), ((context.width() + 15) / 16) * ((context.height() + 15) / 16),
            reset ? 1u : 0u, settings.minEV100, settings.maxEV100, settings.compensation, lighting.exposureEV100,
            settings.lowPercent * 0.01f, settings.highPercent * 0.01f,
            settings.histogramMinEV100, settings.histogramMaxEV100,
            settings.speedUp, settings.speedDown, settings.transitionDistance, std::clamp(delta, 0.0f, 1.0f),
            settings.enabled ? 1u : 0u,
            effectiveSourceExposure,
            finiteProperty(context.properties(), "artisticExposure", 1.0f, 0.001f, 16.0f),
            bypass ? 1u : 0u,
        };
        auto& commands = context.commandBuffer();
        if (auto* frame = metallic::render::RenderFrameContext::from(commands)) { frame->retain(state_); }
        Result<> result = commands.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
            [] {}, [state = state_] { state->valid = false; }));
        if (!result) { return result; }
        auto registry = metallic::render::ResourceRegistry::forDevice(*device_);
        if (!registry) { return makeError(registry.error()); }
        ParameterWriter writer(*device_, **registry, metallic::render::RenderFrameContext::from(commands));
        AutoExposureParams params{};
        params.source = writer.sampledImageHandle(source.view());
        params.output = writer.storageImageHandle(color.view());
        params.histogram = writer.bufferSpan(histogram.buffer(), {}, 4, 4);
        params.history = writer.bufferSpan(state_->history.get(), {}, 16, 16);
        params.exposure = writer.bufferSpan(exposure.buffer(), {}, 16, 16);
        params.display = push;
        const bool publishProbeExposure = boolProperty(&context.properties(), "publishProbeExposure", false);
        const bool saveProbeExposure = publishProbeExposure && settings.enabled && !bypass;
        if (saveProbeExposure) {
            params.savedProbeExposure = writer.buffer(context.temporalBuffer("savedProbeExposure").buffer.buffer());
        }
        auto encoded = writer.encode(params, kAutoExposureABI, ParameterTransport::InlinePush);
        if (!encoded) { return makeError(encoded.error()); }
        const auto record = [&](size_t program, CommandBuffer& stageCommands, uint32_t x, uint32_t y) {
            return programs_[program].dispatch(stageCommands, *encoded, x, y);
        };
        const uint32_t partialGroupCount = push.bypass != 0u || push.tileCount == 0u ? 1u
            : std::min(kReduceMaxPartialGroups,
                std::max(1u, (push.tileCount + kReducePartialThreadsY - 1u) / kReducePartialThreadsY));
        using Access = RenderGraphResourceAccess;
        const RenderGraphStageUse histogramUses[] = {
            {"source", Access::TextureSampleRead}, {"histogram", Access::BufferStorageWrite},
        };
        const RenderGraphStageUse reducePartialUses[] = {
            {"histogram", Access::BufferStorageRead}, {"history", Access::BufferStorageWrite},
        };
        const RenderGraphStageUse reduceUses[] = {
            {"history", Access::BufferStorageReadWrite}, {"exposure", Access::BufferStorageWrite},
            {"savedProbeExposure", Access::BufferStorageWrite},
        };
        const RenderGraphStageUse applyUses[] = {
            {"source", Access::TextureSampleRead}, {"exposure", Access::BufferStorageRead},
            {"color", Access::TextureStorageWrite},
        };
        const RenderGraphComputeStage stages[] = {
            {"Histogram", histogramUses, [&](CommandBuffer& stageCommands) {
                return record(0, stageCommands, (push.width + 15) / 16, (push.height + 15) / 16);
            }},
            {"ReducePartial", reducePartialUses, [&](CommandBuffer& stageCommands) {
                return record(1, stageCommands, partialGroupCount, 1);
            }},
            {"Reduce", std::span(reduceUses).first(saveProbeExposure ? 3 : 2),
                [&](CommandBuffer& stageCommands) { return record(2, stageCommands, 1, 1); }},
            {"Apply", applyUses, [&](CommandBuffer& stageCommands) {
                return record(3, stageCommands, (push.width + 7) / 8, (push.height + 7) / 8);
            }},
        };
        auto history = state_->history->slice();
        if (!history) { return makeError(history.error()); }
        // Content reset does not erase prior accepted GPU accesses. Keep the
        // conservative history contract even on reset/cancellation/first use.
        const RenderGraphBufferImport imports[] = {{"history", *history, Access::BufferStorageReadWrite}};
        result = context.executeComputeStages(stages, imports);
        if (!result) { return result; }
        if (publishProbeExposure) { context.setTemporalWritten("savedProbeExposure", saveProbeExposure); }
        state_->valid = !bypass;
        width_ = context.width();
        height_ = context.height();
        sceneIdentity_ = identity;
        resetSerial_ = resetSerial;
        automatic_ = settings.enabled;
        lastTime_ = now;
        if (context.detailedDebugSnapshots()) {
            context.debugTextureCheckpoint("PostprocessParameters", "color", {
                {"width", push.width}, {"height", push.height}, {"tileCount", push.tileCount},
                {"resetHistory", push.resetHistory}, {"minEV100", push.minEV100}, {"maxEV100", push.maxEV100},
                {"compensation", push.compensation}, {"manualEV100", push.manualEV100},
                {"lowPercent", push.lowPercent}, {"highPercent", push.highPercent},
                {"histogramMin", push.histogramMin}, {"histogramMax", push.histogramMax},
                {"speedUp", push.speedUp}, {"speedDown", push.speedDown},
                {"transitionDistance", push.transitionDistance}, {"deltaSeconds", push.deltaSeconds},
                {"automatic", push.automatic}, {"sourceExposure", push.sourceExposure},
                {"artisticExposure", push.artisticExposure}, {"bypass", push.bypass}});
        } else if (context.debugEnabled()) {
            context.debugTextureCheckpoint("PostprocessParameters", "color");
        }
        return {};
    }

private:
    static bool isDisplayEncoding(DisplayColorEncoding encoding)
    {
        return encoding == DisplayColorEncoding::sRGB || encoding == DisplayColorEncoding::scRGB ||
            encoding == DisplayColorEncoding::DisplayLinearRec709;
    }

    Device* device_ = nullptr;
    static float finiteProperty(const RenderGraphProperties& properties, const char* key,
        float fallback, float minimum, float maximum)
    {
        const auto value = properties.find(key);
        if (value == properties.end() || !value->is_number()) { return fallback; }
        const float number = value->get<float>();
        return std::isfinite(number) ? std::clamp(number, minimum, maximum) : fallback;
    }

    static constexpr uint32_t kReducePartialThreadsY = 4u;
    static constexpr uint32_t kReduceMaxPartialGroups = 64u;

    struct State {
        std::unique_ptr<Buffer> history;
        bool valid = false;
    };
    std::array<ComputeKernel, 4> programs_;
    std::shared_ptr<State> state_;
    std::chrono::steady_clock::time_point lastTime_{};
    uint64_t sceneIdentity_ = 0;
    uint32_t width_ = 0, height_ = 0;
    int resetSerial_ = 0;
    bool automatic_ = false;
};

} // namespace

std::unique_ptr<RenderGraphPass> createAutoExposurePass()
{
    return std::make_unique<AutoExposurePass>();
}

} // namespace metallic::render::builtin_pass
