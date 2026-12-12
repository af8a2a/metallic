#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/GPUDrivenRaster.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/DepthOfFieldParameters.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace metallic::render::builtin_pass {
namespace {

constexpr float kDefaultFStop = 2.8f;
constexpr float kDefaultFocusDistanceM = 1.8f;
constexpr float kDefaultFocalLengthMm = 0.0f; // 0 = auto-derive from camera vertical FOV
constexpr float kDefaultMaxBlurRadiusPx = 32.0f;
constexpr float kDefaultBokehHighlightBoost = 0.35f;
constexpr float kDefaultSensorHeightMm = 24.0f; // 35mm full-frame vertical height

class DepthOfFieldPass final : public ComputePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return false; }
    bool supportsPipelinedSubmission() const override { return true; }
    bool supportsCrossFrameResourceScheduling() const override { return true; }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        using Access = RenderGraphResourceAccess;
        RenderPassReflection reflection;

        auto& source = reflection.addTextureInput("source", "Exposed linear HDR scene color before display mapping");
        source.sampledRead();
        source.format = Format::Unknown;

        auto& depth = reflection.addTextureInput("depth", "Opaque reversed-Z hardware depth");
        depth.sampledRead();
        depth.format = Format::D32Sfloat;
        depth.matchOutputExtent = false;

        auto& strandDepth = reflection.addTextureInput("strandDepth", "Optional reversed-Z dense 3D hair strand depth");
        strandDepth.sampledRead().setOptional();
        strandDepth.format = Format::R32Sfloat;
        strandDepth.matchOutputExtent = false;

        auto& transparentDepth = reflection.addTextureInput(
            "transparentDepth", "Optional reversed-Z analytical OIT front surface depth");
        transparentDepth.sampledRead().setOptional();
        transparentDepth.format = Format::R32Sfloat;
        transparentDepth.matchOutputExtent = false;

        auto& rasterInfo = reflection.addBufferInput(
            "rasterInfo", "Optional VBuffer camera and Halton jitter metadata");
        rasterInfo.buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo))
            .shaderRead()
            .setOptional();
        rasterInfo.memoryLocation = MemoryLocation::HostUpload;

        auto& color = reflection.addTextureOutput("color", "Exposed linear HDR color with thin-lens cinematic DoF");
        color.storageWrite().transient(RenderGraphInitialization::FullOverwrite);
        color.format = Format::RGBA16Sfloat;
        color.colorEncoding = DisplayColorEncoding::ExposedLinear;

        auto& fullCoc = reflection.addTextureOutput("fullCoc", "Full-resolution signed physical Circle of Confusion (px)");
        fullCoc.storageWrite().transient(RenderGraphInitialization::FullOverwrite).stageAccess(Access::TextureSampleRead);
        fullCoc.format = Format::R16Sfloat;

        const auto addHalfOutput = [&](const char* name, const char* description) {
            auto& field = reflection.addTextureOutput(name, description);
            field.storageWrite().transient(RenderGraphInitialization::FullOverwrite).stageAccess(Access::TextureSampleRead);
            field.format = Format::RGBA16Sfloat;
            field.colorEncoding = DisplayColorEncoding::ExposedLinear;
            field.matchOutputExtent = false;
            field.extentSourceInput = "source";
            field.extentDivisor = 2;
        };
        addHalfOutput("halfFar", "Half-res CoC-masked far-field color + positive CoC");
        addHalfOutput("halfNear", "Half-res CoC-masked near-field color + negative CoC");
        addHalfOutput("bokehFar", "Half-res gathered far-field bokeh + validity");
        addHalfOutput("bokehNear", "Half-res gathered premultiplied near-field bokeh");
        addHalfOutput("bokehNearBg", "Half-res reconstructed background behind near-field silhouettes");
        addHalfOutput("bokehFarFiltered", "Half-res tent-filtered far-field bokeh");
        addHalfOutput("bokehNearFiltered", "Half-res tent-filtered premultiplied near-field bokeh");
        addHalfOutput("bokehNearBgFiltered", "Half-res tent-filtered background behind near-field silhouettes");

        const auto addTileOutput = [&](const char* name, const char* description) {
            auto& field = reflection.addTextureOutput(name, description);
            field.storageWrite().transient(RenderGraphInitialization::FullOverwrite).stageAccess(Access::TextureSampleRead);
            field.format = Format::RG16Sfloat;
            field.matchOutputExtent = false;
            field.extentSourceInput = "source";
            field.extentDivisor = 16;
        };
        addTileOutput("tileCoc", "16x16 full-res tile min-near / max-far CoC");
        addTileOutput("tileCocDilated", "Distance-aware dilated tile min-near / max-far CoC");

        return reflection;
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        if (const auto* source = context.input("source")) {
            if (auto* color = context.output("color")) {
                color->colorEncoding = source->colorEncoding;
            }
        }
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            runtimeBoolSetting("enabled", "Enable Cinematic DoF", false),
            runtimeFloatSetting("fStop", "Aperture (f-stop)", kDefaultFStop, 1.0f, 22.0f),
            runtimeFloatSetting("focusDistanceM", "Focus Distance (m)", kDefaultFocusDistanceM, 0.05f, 50.0f),
            runtimeFloatSetting("focalLengthMm", "Focal Length (mm, 0=Auto)", kDefaultFocalLengthMm, 0.0f, 200.0f),
            runtimeFloatSetting("maxBlurRadiusPx", "Max Blur Radius (px @ 1080p)", kDefaultMaxBlurRadiusPx, 4.0f, 48.0f),
            runtimeFloatSetting("bokehHighlightBoost", "Bokeh Highlight Boost", kDefaultBokehHighlightBoost, 0.0f, 2.0f),
            runtimeFloatSetting("sensorHeightMm", "Sensor Height (mm)", kDefaultSensorHeightMm, 8.0f, 70.0f),
        };
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (context.device == nullptr) {
            log = "DepthOfFieldPass requires an RHI device";
            return makeError(Error::InvalidArgument);
        }
        device_ = context.device;
        constexpr std::array<const char*, 8> entries = {
            "dofPassthroughMain",
            "dofCocMain",
            "dofDownsampleMain",
            "dofTileReduceMain",
            "dofTileDilateMain",
            "dofBokehGatherMain",
            "dofPostFilterMain",
            "dofCompositeMain",
        };
        for (size_t i = 0; i < entries.size(); ++i) {
            if (kernels_[i].valid()) { continue; }
            auto result = ShaderRegistry::instance().getComputeKernel(
                *device_,
                {.moduleName = "Features/PostProcess/DepthOfField",
                 .entryPointName = entries[i],
                 .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = parameterAbi<DepthOfFieldParams>(kDepthOfFieldABI),
                 .debugName = entries[i]},
                kernels_[i],
                log);
            if (!result) { return result; }
        }
        return {};
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        const TextureHandle source = context.inputTexture("source");
        const TextureHandle color = context.outputTexture("color");
        const TextureHandle depth = context.inputTexture("depth");
        if (!source.valid() || source.view() == nullptr ||
            !color.valid() || color.view() == nullptr ||
            !depth.valid() || depth.view() == nullptr ||
            source.desc().width == 0 || source.desc().height == 0 ||
            source.desc().width != color.desc().width || source.desc().height != color.desc().height) {
            return makeError(Error::InvalidArgument);
        }

        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) { return makeError(registry.error()); }
        auto& commands = context.commandBuffer();
        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));

        const uint32_t outW = source.desc().width;
        const uint32_t outH = source.desc().height;
        const auto& props = context.properties();
        const bool enabled = boolProperty(&props, "enabled", false);

        using Access = RenderGraphResourceAccess;
        if (!enabled) {
            DepthOfFieldParams p{};
            p.outputExtent = {outW, outH};
            p.source = writer.sampledImageHandle(source.view());
            p.outputColor = writer.storageImageHandle(color.view());
            auto encoded = writer.encode(p, kDepthOfFieldABI);
            if (!encoded) { return makeError(encoded.error()); }

            const RenderGraphStageUse uses[] = {
                {"source", Access::TextureSampleRead},
                {"color", Access::TextureStorageWrite},
            };
            const RenderGraphStage stages[] = {
                {"DoFPassthrough", uses, [&](CommandBuffer& cmd) {
                    return kernels_[0].dispatch(cmd, *encoded, (outW + 7u) / 8u, (outH + 7u) / 8u);
                }},
            };
            return context.executeStages(stages);
        }

        // Resolve raster camera & Halton jitter from VBuffer.rasterInfo, falling back to RenderView.
        ViewCameraConstants camera{};
        float jitterX = 0.0f;
        float jitterY = 0.0f;
        bool useJitter = false;
        bool hasCamera = false;

        const BufferHandle rasterInfo = context.inputBuffer("rasterInfo");
        if (rasterInfo.valid() && rasterInfo.desc().size >= sizeof(VisibilityBufferFrameInfo) &&
            rasterInfo.desc().memoryLocation == MemoryLocation::HostUpload) {
            const void* mapped = rasterInfo.buffer()->map();
            if (mapped == nullptr) { return makeError(Error::Failure); }
            VisibilityBufferFrameInfo info{};
            std::memcpy(&info, mapped, sizeof(info));
            rasterInfo.buffer()->unmap();

            if (info.width != 0u && info.height != 0u &&
                (info.width != depth.desc().width || info.height != depth.desc().height)) {
                spdlog::error("DepthOfFieldPass depth extent ({}x{}) mismatches rasterInfo ({}x{})",
                    depth.desc().width, depth.desc().height, info.width, info.height);
                return makeError(Error::InvalidArgument);
            }
            static_assert(offsetof(VisibilityBufferFrameInfo, width) == sizeof(ViewCameraConstants));
            std::memcpy(&camera, &info, sizeof(camera));
            if (info.temporalJitter != 0u) {
                jitterX = info.jitter[0];
                jitterY = info.jitter[1];
                useJitter = true;
            }
            hasCamera = true;
        } else if (const ViewConstants* view = context.viewConstants(); view != nullptr) {
            camera = view->current;
            if (view->frame[2] != 0u) {
                jitterX = view->jitter[0];
                jitterY = view->jitter[1];
                useJitter = true;
            }
            hasCamera = true;
        }

        if (!hasCamera) {
            spdlog::error("DepthOfFieldPass requires rasterInfo or RenderView camera constants");
            return makeError(Error::InvalidArgument);
        }

        const float nearZ = camera.clipOrtho[0];
        const float farZ = camera.clipOrtho[1];
        if (!std::isfinite(nearZ) || !std::isfinite(farZ) || !(nearZ > 0.0f) || !(farZ > nearZ)) {
            spdlog::error("DepthOfFieldPass received invalid camera clip planes near={}, far={}", nearZ, farZ);
            return makeError(Error::InvalidArgument);
        }

        const float sensorHeightMm = finiteProperty(props, "sensorHeightMm", kDefaultSensorHeightMm, 8.0f, 70.0f);
        const float requestedFocalMm = finiteProperty(props, "focalLengthMm", kDefaultFocalLengthMm, 0.0f, 200.0f);
        float focalLengthMm = requestedFocalMm;
        if (focalLengthMm <= 0.0f) {
            const float fovRad = std::isfinite(camera.viewport[3]) ? std::clamp(camera.viewport[3], 0.05f, 2.8f) : 0.6632f;
            focalLengthMm = (0.5f * sensorHeightMm) / std::max(std::tan(0.5f * fovRad), 1e-4f);
        }
        focalLengthMm = std::clamp(focalLengthMm, 16.0f, 200.0f);

        const float fStop = finiteProperty(props, "fStop", kDefaultFStop, 1.0f, 22.0f);
        const float focusDistanceM = finiteProperty(props, "focusDistanceM", kDefaultFocusDistanceM, 0.05f, 50.0f);
        const float maxBlurRadius1080 = finiteProperty(props, "maxBlurRadiusPx", kDefaultMaxBlurRadiusPx, 4.0f, 48.0f);
        const float bokehHighlightBoost = finiteProperty(props, "bokehHighlightBoost", kDefaultBokehHighlightBoost, 0.0f, 2.0f);

        // Scale pixel blur cap proportionally to output height so 1080p/1440p/4K preserve identical angular bokeh size.
        const float maxBlurRadiusPx = std::clamp(maxBlurRadius1080 * (static_cast<float>(outH) / 1080.0f), 1.0f, 128.0f);
        const float focalM = focalLengthMm * 1e-3f;
        const float sensorM = sensorHeightMm * 1e-3f;
        const float cocScalePx =
            (0.5f * focalM * focalM * static_cast<float>(outH)) / (fStop * sensorM * std::max(focusDistanceM - focalM, 0.01f));

        // Pure circular diaphragm wide-open (f/1.4), transitioning smoothly to gentle 7-blade iris when stopped down.
        const float bladeT = std::clamp((fStop - 1.4f) / (3.2f - 1.4f), 0.0f, 1.0f);
        const float bladeFactor = bladeT * bladeT * (3.0f - 2.0f * bladeT) * 0.20f;
        const uint32_t tileDilateRadius = std::clamp(
            static_cast<uint32_t>(std::ceil((maxBlurRadiusPx * 0.5f) / 8.0f)), 1u, 8u);

        const TextureHandle fullCoc = context.outputTexture("fullCoc");
        const TextureHandle halfFar = context.outputTexture("halfFar");
        const TextureHandle halfNear = context.outputTexture("halfNear");
        const TextureHandle tileCoc = context.outputTexture("tileCoc");
        const TextureHandle tileCocDilated = context.outputTexture("tileCocDilated");
        const TextureHandle bokehFar = context.outputTexture("bokehFar");
        const TextureHandle bokehNear = context.outputTexture("bokehNear");
        const TextureHandle bokehNearBg = context.outputTexture("bokehNearBg");
        const TextureHandle bokehFarFiltered = context.outputTexture("bokehFarFiltered");
        const TextureHandle bokehNearFiltered = context.outputTexture("bokehNearFiltered");
        const TextureHandle bokehNearBgFiltered = context.outputTexture("bokehNearBgFiltered");
        if (!fullCoc.valid() || !halfFar.valid() || !halfNear.valid() ||
            !tileCoc.valid() || !tileCocDilated.valid() ||
            !bokehFar.valid() || !bokehNear.valid() || !bokehNearBg.valid() ||
            !bokehFarFiltered.valid() || !bokehNearFiltered.valid() || !bokehNearBgFiltered.valid()) {
            return makeError(Error::InvalidArgument);
        }

        const TextureHandle strandDepth = context.inputTexture("strandDepth");
        const TextureHandle transparentDepth = context.inputTexture("transparentDepth");
        const bool hasStrandDepth = strandDepth.valid() && strandDepth.view() != nullptr &&
            strandDepth.desc().width == depth.desc().width && strandDepth.desc().height == depth.desc().height;
        const bool hasTransparentDepth = transparentDepth.valid() && transparentDepth.view() != nullptr &&
            transparentDepth.desc().width == depth.desc().width && transparentDepth.desc().height == depth.desc().height;

        const uint32_t halfW = halfFar.desc().width;
        const uint32_t halfH = halfFar.desc().height;
        const uint32_t tileW = tileCoc.desc().width;
        const uint32_t tileH = tileCoc.desc().height;

        DepthOfFieldParams p{};
        p.outputExtent = {outW, outH};
        p.rasterExtent = {depth.desc().width, depth.desc().height};
        p.halfExtent = {halfW, halfH};
        p.tileExtent = {tileW, tileH};
        p.depthClipJitter = {nearZ, farZ, jitterX, jitterY};
        p.opticalParams = {cocScalePx, focusDistanceM, maxBlurRadiusPx, bokehHighlightBoost};
        p.flags = (camera.upProjection[3] > 0.5f ? kDofFlagOrthographic : 0u) |
            (hasStrandDepth ? kDofFlagHasStrandDepth : 0u) |
            (hasTransparentDepth ? kDofFlagHasTransparentDepth : 0u) |
            (useJitter ? kDofFlagUseJitter : 0u);
        p.bladeFactor = bladeFactor;
        p.tileDilateRadius = tileDilateRadius;

        p.source = writer.sampledImageHandle(source.view());
        p.opaqueDepth = writer.sampledImageHandle(depth.view());
        p.strandDepth = hasStrandDepth ? writer.sampledImageHandle(strandDepth.view()) : p.opaqueDepth;
        p.transparentDepth = hasTransparentDepth ? writer.sampledImageHandle(transparentDepth.view()) : p.opaqueDepth;

        p.fullCocIn = writer.sampledImageHandle(fullCoc.view());
        p.halfFarIn = writer.sampledImageHandle(halfFar.view());
        p.halfNearIn = writer.sampledImageHandle(halfNear.view());
        p.tileCocIn = writer.sampledImageHandle(tileCoc.view());
        p.tileCocDilatedIn = writer.sampledImageHandle(tileCocDilated.view());
        p.bokehFarIn = writer.sampledImageHandle(bokehFar.view());
        p.bokehNearIn = writer.sampledImageHandle(bokehNear.view());
        p.bokehFarFilteredIn = writer.sampledImageHandle(bokehFarFiltered.view());
        p.bokehNearFilteredIn = writer.sampledImageHandle(bokehNearFiltered.view());
        p.bokehNearBgIn = writer.sampledImageHandle(bokehNearBg.view());
        p.bokehNearBgFilteredIn = writer.sampledImageHandle(bokehNearBgFiltered.view());
        p.linearClamp = writer.samplerHandle(SamplerDesc{
            .minFilter = SamplerFilter::Linear,
            .magFilter = SamplerFilter::Linear,
            .addressU = SamplerAddressMode::ClampToEdge,
            .addressV = SamplerAddressMode::ClampToEdge,
        });

        p.outputColor = writer.storageImageHandle(color.view());
        p.fullCocOut = writer.storageImageHandle(fullCoc.view());
        p.halfFarOut = writer.storageImageHandle(halfFar.view());
        p.halfNearOut = writer.storageImageHandle(halfNear.view());
        p.tileCocOut = writer.storageImageHandle(tileCoc.view());
        p.tileCocDilatedOut = writer.storageImageHandle(tileCocDilated.view());
        p.bokehFarOut = writer.storageImageHandle(bokehFar.view());
        p.bokehNearOut = writer.storageImageHandle(bokehNear.view());
        p.bokehFarFilteredOut = writer.storageImageHandle(bokehFarFiltered.view());
        p.bokehNearFilteredOut = writer.storageImageHandle(bokehNearFiltered.view());
        p.bokehNearBgOut = writer.storageImageHandle(bokehNearBg.view());
        p.bokehNearBgFilteredOut = writer.storageImageHandle(bokehNearBgFiltered.view());

        auto encoded = writer.encode(p, kDepthOfFieldABI);
        if (!encoded) { return makeError(encoded.error()); }

        std::vector<RenderGraphStageUse> cocUses{
            {"depth", Access::TextureSampleRead},
            {"fullCoc", Access::TextureStorageWrite},
        };
        if (hasStrandDepth) { cocUses.push_back({"strandDepth", Access::TextureSampleRead}); }
        if (hasTransparentDepth) { cocUses.push_back({"transparentDepth", Access::TextureSampleRead}); }

        const RenderGraphStageUse downsampleUses[] = {
            {"source", Access::TextureSampleRead},
            {"fullCoc", Access::TextureSampleRead},
            {"halfFar", Access::TextureStorageWrite},
            {"halfNear", Access::TextureStorageWrite},
        };
        const RenderGraphStageUse tileReduceUses[] = {
            {"halfFar", Access::TextureSampleRead},
            {"halfNear", Access::TextureSampleRead},
            {"tileCoc", Access::TextureStorageWrite},
        };
        const RenderGraphStageUse tileDilateUses[] = {
            {"tileCoc", Access::TextureSampleRead},
            {"tileCocDilated", Access::TextureStorageWrite},
        };
        const RenderGraphStageUse bokehGatherUses[] = {
            {"halfFar", Access::TextureSampleRead},
            {"halfNear", Access::TextureSampleRead},
            {"tileCocDilated", Access::TextureSampleRead},
            {"bokehFar", Access::TextureStorageWrite},
            {"bokehNear", Access::TextureStorageWrite},
            {"bokehNearBg", Access::TextureStorageWrite},
        };
        const RenderGraphStageUse postFilterUses[] = {
            {"bokehFar", Access::TextureSampleRead},
            {"bokehNear", Access::TextureSampleRead},
            {"bokehNearBg", Access::TextureSampleRead},
            {"tileCocDilated", Access::TextureSampleRead},
            {"bokehFarFiltered", Access::TextureStorageWrite},
            {"bokehNearFiltered", Access::TextureStorageWrite},
            {"bokehNearBgFiltered", Access::TextureStorageWrite},
        };
        const RenderGraphStageUse compositeUses[] = {
            {"source", Access::TextureSampleRead},
            {"fullCoc", Access::TextureSampleRead},
            {"bokehFarFiltered", Access::TextureSampleRead},
            {"bokehNearFiltered", Access::TextureSampleRead},
            {"bokehNearBgFiltered", Access::TextureSampleRead},
            {"color", Access::TextureStorageWrite},
        };

        const auto dispatch = [&](size_t kernelIndex, CommandBuffer& cmd, uint32_t width, uint32_t height) {
            return kernels_[kernelIndex].dispatch(cmd, *encoded, (width + 7u) / 8u, (height + 7u) / 8u);
        };

        const RenderGraphStage stages[] = {
            {"DoFCoc", cocUses, [&](CommandBuffer& cmd) { return dispatch(1, cmd, outW, outH); }},
            {"DoFDownsample", downsampleUses, [&](CommandBuffer& cmd) { return dispatch(2, cmd, halfW, halfH); }},
            {"DoFTileReduce", tileReduceUses, [&](CommandBuffer& cmd) { return dispatch(3, cmd, halfW, halfH); }},
            {"DoFTileDilate", tileDilateUses, [&](CommandBuffer& cmd) { return dispatch(4, cmd, tileW, tileH); }},
            {"DoFBokehGather", bokehGatherUses, [&](CommandBuffer& cmd) { return dispatch(5, cmd, halfW, halfH); }},
            {"DoFPostFilter", postFilterUses, [&](CommandBuffer& cmd) { return dispatch(6, cmd, halfW, halfH); }},
            {"DoFComposite", compositeUses, [&](CommandBuffer& cmd) { return dispatch(7, cmd, outW, outH); }},
        };
        return context.executeStages(stages);
    }

private:
    static float finiteProperty(
        const RenderGraphProperties& properties,
        const char* key,
        float fallback,
        float minimum,
        float maximum)
    {
        const auto value = properties.find(key);
        if (value == properties.end() || !value->is_number()) { return fallback; }
        const float number = value->get<float>();
        return std::isfinite(number) ? std::clamp(number, minimum, maximum) : fallback;
    }

    Device* device_ = nullptr;
    std::array<ComputeKernel, 8> kernels_;
};

} // namespace

std::unique_ptr<RenderGraphPass> createDepthOfFieldPass()
{
    return std::make_unique<DepthOfFieldPass>();
}

} // namespace metallic::render::builtin_pass
