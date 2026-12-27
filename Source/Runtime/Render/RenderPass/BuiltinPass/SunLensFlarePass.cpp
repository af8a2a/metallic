#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/SunLensFlareParameters.h"
#include "Runtime/Render/Environment/CelestialLighting.h"
#include "Runtime/Render/GPUDrivenRaster.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"

#include <spdlog/spdlog.h>
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"

namespace metallic::render::builtin_pass {
namespace {

constexpr uint32_t kFlareDownsample = 4;
constexpr float kDefaultIntensity = 0.006f;
constexpr float kDefaultBokehSize = 6.0f;
constexpr float kDefaultThreshold = 8.0f;
constexpr std::array<FlareFloat4, 8> kDefaultElements{{
    {1.0f, 0.8f, 0.4f, 0.60f}, {1.0f, 1.0f, 0.6f, 0.53f},
    {0.8f, 0.8f, 1.0f, 0.46f}, {0.5f, 1.0f, 0.4f, 0.39f},
    {0.5f, 0.8f, 1.0f, 0.31f}, {0.9f, 1.0f, 0.8f, 0.27f},
    {1.0f, 0.8f, 0.4f, 0.22f}, {0.9f, 0.7f, 0.7f, 0.15f},
}};

bool sunDiskBehindCamera(const ViewCameraConstants& camera, const std::array<float, 4>& sun)
{
    const float3 forward(camera.center[0] - camera.eye[0], camera.center[1] - camera.eye[1], camera.center[2] - camera.eye[2]);
    const float forwardLengthSquared = dot(forward, forward);
    // Leave short view vectors to the shader's safeNormalize fallback and keep a margin at the disk boundary.
    if (!(forwardLengthSquared > 2e-8f)) { return false; }
    const float3 direction = normalize(float3(sun[0], sun[1], sun[2]));
    return dot(direction, forward) / std::sqrt(forwardLengthSquared) + std::sin(sun[3]) < -1e-5f;
}

class SunLensFlarePass final : public ComputePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return false; }

    RenderGraphSceneDependency sceneDependency() const override
    {
        return {.source = RenderGraphSceneSource::Input, .inputs = {"depth", "rasterInfo"}, .recompileOnTransform = false, .materialParameters = MaterialParameterUpdate::Refresh};
    }

    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{EnvironmentLightingSubsystem::kSubsystemId};
        return required;
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        using Access = RenderGraphResourceAccess;
        RenderPassReflection reflection;
        reflection.addTextureInput("source", "Exposed HDR scene color before display mapping")
            .sampledRead().format = Format::RGBA16Sfloat;
        reflection.addBufferInput("exposure", "Metered or manual exposure multiplier")
            .buffer(16, 16).bufferLayout("AutoExposureState").storageRead();
        // Occlusion is sampled in the raster view, which can be smaller than the exposed HDR image after DLSS.
        auto& depth = reflection.addTextureInput("depth", "Opaque reversed-Z raster depth");
        depth.sampledRead().format = Format::D32Sfloat;
        depth.matchOutputExtent = false;
        reflection.addBufferInput("rasterInfo", "Camera and jitter that produced depth")
            .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo))
            .shaderRead().memoryLocation = MemoryLocation::HostUpload;
        auto& clouds = reflection.addTextureInput("cloudTransmittance", "View-cloud transmittance for this raster camera");
        clouds.sampledRead().setOptional().format = Format::R32Sfloat;
        clouds.matchOutputExtent = false;
        auto& bokeh = reflection.addTextureInput("bokeh", "Linear RGB scatter aperture");
        bokeh.sampledRead().setOptional().matchOutputExtent = false;
        bokeh.format = Format::Unknown;

        for (const char* name : {"sun", "blur"}) {
            auto& field = reflection.addTextureOutput(name, name == std::string_view("sun") ?
                "Exposed solar disk after occlusion" : "Solar disk scattered through the bokeh aperture");
            field.storageWrite().transient(RenderGraphInitialization::FullOverwrite).stageAccess(Access::TextureSampleRead);
            field.format = Format::RGBA32Sfloat;
            field.colorEncoding = DisplayColorEncoding::ExposedLinear;
            field.matchOutputExtent = false;
            field.extentSourceInput = "depth";
            field.extentDivisor = kFlareDownsample;
        }
        auto& color = reflection.addTextureOutput("color", "Exposed HDR scene color with solar lens flare");
        color.storageWrite().transient(RenderGraphInitialization::FullOverwrite).format = Format::RGBA16Sfloat;
        color.colorEncoding = DisplayColorEncoding::ExposedLinear;
        return reflection;
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        context.output("color")->colorEncoding = context.input("source")->colorEncoding;
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            runtimeBoolSetting("enabled", "Sun Lens Flare", true),
            runtimeFloatSetting("intensity", "Intensity", kDefaultIntensity, 0.0f, 0.05f),
            runtimeFloatSetting("bokehSizePercent", "Bokeh Size (% of View Width)", kDefaultBokehSize, 0.0f, 20.0f),
            runtimeFloatSetting("threshold", "Exposed RGB Threshold", kDefaultThreshold, 0.0f, 64.0f),
        };
    }

    Result<> prepare(const RenderGraphCompileContext&, std::string& log) override
    {
        const auto& values = properties();
        const auto elements = values.find("elements");
        if (elements == values.end()) {
            std::ranges::transform(kDefaultElements, elements_.begin(), toWorkingTint);
            elementCount_ = static_cast<uint32_t>(kDefaultElements.size());
            return {};
        }
        if (!elements->is_array() || elements->size() < 2 || elements->size() > elements_.size()) {
            log = "SunLensFlarePass elements must contain two to eight [red, green, blue, scale] entries";
            return makeError(Error::InvalidArgument);
        }
        for (size_t index = 0; index < elements->size(); ++index) {
            const auto& value = (*elements)[index];
            if (!value.is_array() || value.size() != 4 || !std::ranges::all_of(value, [](const auto& component) {
                return component.is_number() && component.template get<double>() >= 0.0 && component.template get<double>() <= 1.0;
            })) {
                log = "SunLensFlarePass element " + std::to_string(index) + " must contain four numbers in [0, 1]";
                return makeError(Error::InvalidArgument);
            }
            elements_[index] = toWorkingTint(value.get<FlareFloat4>());
        }
        elementCount_ = static_cast<uint32_t>(elements->size());
        return {};
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        device_ = context.device;
        constexpr std::array entries{"sunLensFlareSourceMain", "sunLensFlareBlurMain", "sunLensFlareCompositeMain",
            "sunLensFlareEmptyCompositeMain"};
        for (size_t i = 0; i < entries.size(); ++i) {
            if (kernels_[i].valid()) { continue; }
            auto result = ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = "Features/PostProcess/SunLensFlare", .entryPointName = entries[i],
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = parameterAbi<SunLensFlareParams>(kSunLensFlareABI), .debugName = entries[i]}, kernels_[i], log);
            if (!result) { return result; }
        }
        return {};
    }

    Result<> declareResourceRequests(const RenderGraphResourceRequestContext& context,
        RenderGraphResourceRequestBuilder& builder, std::string& log) override
    {
        if (!boolProperty(&properties(), "enabled", true) || scalar("intensity", kDefaultIntensity, 0.05f) == 0.0f ||
            scalar("bokehSizePercent", kDefaultBokehSize, 20.0f) == 0.0f) { return {}; }
        const auto world = resolveWorldEnvironment(context.runtimeScene(), context.world());
        const auto& sun = world.celestial[0];
        if (world.source != environment::EnvironmentSource::PhysicalAtmosphere || !sun.enabled || sun.angularRadius <= 0.0f) {
            return {};
        }
        auto observer = context.inputObserver("rasterInfo");
        if (!observer) {
            const auto* view = context.viewConstants();
            if (!view) {
                log = "SunLensFlarePass requires a raster observer or RenderView";
                return makeError(Error::InvalidArgument);
            }
            observer = std::array<double, 3>{view->current.eye[0], view->current.eye[1], view->current.eye[2]};
        }
        auto result = context.subsystem<EnvironmentLightingSubsystem>()->declareEnvironmentRequest(context, builder,
            {.environment = world, .observerWorldMetres = *observer, .viewId = context.viewKey(), .needCelestial = false}, log);
        return result ? Result<>{} : makeError(result.error());
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) { return makeError(registry.error()); }
        auto& commands = context.commandBuffer();
        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
        const auto source = context.inputTexture("source");
        const auto sun = context.outputTexture("sun");
        const auto blur = context.outputTexture("blur");
        SunLensFlareParams p{};
        p.flareExtent = {sun.desc().width, sun.desc().height};
        p.source = writer.sampledImageHandle(source.view());
        p.color = writer.storageImageHandle(context.outputTexture("color").view());
        p.sunOutput = writer.storageImageHandle(sun.view());
        p.blurOutput = writer.storageImageHandle(blur.view());
        const auto clouds = context.inputTexture("cloudTransmittance");
        const auto bokeh = context.inputTexture("bokeh");
        const auto* resources = context.resources<EnvironmentResourceSet>();
        if (resources && resources->lighting.settings.visible && resources->lighting.settings.enabled &&
            resources->lighting.settings.intensity > 0.0f && context.input("source")->colorEncoding == DisplayColorEncoding::ExposedLinear) {
            const auto depth = context.inputTexture("depth");
            const auto metadata = context.inputBuffer("rasterInfo");
            const auto* mapped = metadata.buffer()->map();
            if (!mapped) { return makeError(Error::Failure); }
            VisibilityBufferFrameInfo raster;
            std::memcpy(&raster, mapped, sizeof(raster));
            metadata.buffer()->unmap();
            if (raster.width != depth.desc().width || raster.height != depth.desc().height || raster.frameIndex != context.frameIndex() ||
                raster.sceneIdentity != context.runtimeScene()->resourceIdentity() ||
                (clouds.valid() && (clouds.desc().width != raster.width || clouds.desc().height != raster.height))) {
                spdlog::error("SunLensFlarePass requires depth, cloud transmittance and raster metadata from the same view and frame");
                return makeError(Error::InvalidArgument);
            }
            if (raster.upProjection[3] == 0.0f) {
                static_assert(offsetof(VisibilityBufferFrameInfo, width) == sizeof(ViewCameraConstants));
                std::memcpy(&p.camera, &raster, sizeof(p.camera));
                p.jitter = {raster.jitter[0], raster.jitter[1]};
                p.depth = writer.sampledImageHandle(depth.view());
                p.exposure = writer.buffer(context.inputBuffer("exposure").buffer());
                p.sunInput = writer.sampledImageHandle(sun.view());
                p.blurInput = writer.sampledImageHandle(blur.view());
                p.linearClamp = writer.samplerHandle(SamplerDesc{});
                p.atmosphereParameters = writer.buffer(resources->lighting.atmosphereParametersBuffer);
                p.transmittanceLut = writer.sampledImageHandle(resources->lighting.transmittanceView);
                if (clouds.valid()) { p.cloudTransmittance = writer.sampledImageHandle(clouds.view()); }
                if (bokeh.valid()) { p.bokeh = writer.sampledImageHandle(bokeh.view()); }
                p.tintIntensity = {1.0f, 1.0f, 1.0f, scalar("intensity", kDefaultIntensity, 0.05f)};
                p.environmentIntensity = resources->lighting.settings.intensity;
                p.threshold = scalar("threshold", kDefaultThreshold, 64.0f);
                p.kernelSize = (scalar("bokehSizePercent", kDefaultBokehSize, 20.0f) * p.flareExtent[0]) * 0.01f;
                p.elementCount = elementCount_;
                std::ranges::copy(elements_, std::begin(p.elements));
            }
        }
        auto encoded = writer.encode(p, kSunLensFlareABI);
        if (!encoded) { return makeError(encoded.error()); }
        const auto dispatch = [&](size_t program, CommandBuffer& stage, uint32_t width, uint32_t height) {
            return kernels_[program].dispatch(stage, *encoded, (width + 7) / 8, (height + 7) / 8);
        };
        using Access = RenderGraphResourceAccess;
        const RenderGraphStageUse sourceUses[] = {{"sun", Access::TextureStorageWrite}, {"depth", Access::TextureSampleRead},
            {"exposure", Access::BufferStorageRead}, {"cloudTransmittance", Access::TextureSampleRead}};
        const RenderGraphStageUse blurUses[] = {{"blur", Access::TextureStorageWrite}, {"sun", Access::TextureSampleRead},
            {"bokeh", Access::TextureSampleRead}};
        const RenderGraphStageUse compositeUses[] = {{"color", Access::TextureStorageWrite}, {"source", Access::TextureSampleRead},
            {"blur", Access::TextureSampleRead}};
        const bool active = p.elementCount != 0;
        const bool emptySolarDisk = active && sunDiskBehindCamera(p.camera, resources->sunDirectionRadius);
        const RenderGraphStage stages[] = {
            {"SolarSource", std::span(sourceUses).first(active ? (clouds.valid() ? 4 : 3) : 1), [&](CommandBuffer& stage) {
                return dispatch(0, stage, p.flareExtent[0], p.flareExtent[1]);
            }},
            {"BokehBlur", std::span(blurUses).first(active ? (bokeh.valid() ? 3 : 2) : 1), [&](CommandBuffer& stage) {
                return dispatch(1, stage, p.flareExtent[0], p.flareExtent[1]);
            }},
            {"Composite", std::span(compositeUses).first(active ? 3 : 2), [&](CommandBuffer& stage) {
                return dispatch(emptySolarDisk ? 3 : 2, stage, source.desc().width, source.desc().height);
            }},
        };
        return context.executeStages(stages);
    }

private:
    static FlareFloat4 toWorkingTint(const FlareFloat4& value)
    {
        const auto tint = color::fromLinearRec709({value[0], value[1], value[2]});
        return {tint[0], tint[1], tint[2], value[3]};
    }

    float scalar(const char* key, float fallback, float maximum) const
    {
        const auto value = properties().find(key);
        if (value == properties().end() || !value->is_number()) { return fallback; }
        const float number = value->get<float>();
        return std::isfinite(number) ? std::clamp(number, 0.0f, maximum) : fallback;
    }

    Device* device_ = nullptr;
    std::array<ComputeKernel, 4> kernels_;
    std::array<FlareFloat4, kDefaultElements.size()> elements_{};
    uint32_t elementCount_ = 0;
};

} // namespace

std::unique_ptr<RenderGraphPass> createSunLensFlarePass()
{
    return std::make_unique<SunLensFlarePass>();
}
} // namespace metallic::render::builtin_pass
