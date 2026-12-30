#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Core/ColorResizeParameters.h"
#include "Runtime/Render/Core/StreamlineDLSSParameters.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/Core/NamedComputeParameters.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenLightingHistory.h"
#include "Runtime/Render/RenderPass/BuiltinPass/TemporalAAPass.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanStreamline.h"
#include "Runtime/Render/GPUDrivenRaster.h"
#include "Runtime/Render/Core/RenderFrameContext.h"

#include <array>
#include <vector>
#include <spdlog/spdlog.h>

namespace metallic::render::builtin_pass {
namespace {

constexpr uint64_t kStreamlineDLSSRRNamedComputeABI = 0x4e43500000000005ull;

struct DLSSRRCameraSnapshot {
    float eye[3] = {};
    float center[3] = {};
    float up[3] = {};
    float fovRadians = 0.87266463f;
    float aspectRatio = 1.0f;
    float zNear = 0.001f;
    float zFar = 10000.0f;
    float orthoHeight = 1.0f;
    bool orthographic = false;
};

enum class DLSSVariant : uint8_t {
    SuperResolution,
    RayReconstruction,
};

inline constexpr const char* kStreamlineDLSSSupportShaderModuleName =
    "Features/PostProcess/StreamlineDLSSSupport";
inline constexpr const char* kStreamlineDLSSDepthVertexEntryPoint =
    "streamlineDlssDepthVertexMain";
inline constexpr const char* kStreamlineDLSSDepthFragmentEntryPoint =
    "streamlineDlssDepthFragmentMain";
inline constexpr const char* kStreamlineDLSSAlphaEntryPoint =
    "streamlineDlssAlphaMain";
inline constexpr const char* kStreamlineDLSSBiasMaskEntryPoint =
    "streamlineDlssBiasMaskMain";

class StreamlineDLSSPass final : public UnsafePass {
public:
    // SDK work and graph history are ordered by the graph's GPU completion chain.
    bool supportsFrameOverlap() const override { return variant_ == DLSSVariant::SuperResolution; }
    bool supportsExternalFrameOverlap() const override
    {
        return variant_ == DLSSVariant::SuperResolution && !usesTemporalAAFallback(properties(), device_);
    }
    bool requiresExternalFeatureMemoryReserve(const Device& device) const override
    {
        if (!boolProperty(&properties(), "enabled", true)) { return false; }
        const bool supported = variant_ == DLSSVariant::RayReconstruction
            ? vulkan::deviceCapabilities(device).streamlineDlssRr
            : vulkan::deviceCapabilities(device).streamlineDlssSr;
        return supported && modeForDevice(properties(), &device) != vulkan::StreamlineDLSSRRMode::Off;
    }

    std::optional<RenderGraphExternalDomainContract> externalDomainContract() const override
    {
        if (device_ != nullptr && usesTemporalAAFallback(properties(), device_)) {
            return std::nullopt;
        }
        return RenderGraphExternalDomainContract{
            .domainName = variant_ == DLSSVariant::RayReconstruction ? "render.sdk.dlss-rr" : "render.sdk.dlss-sr",
            .ownership = RenderGraphResourceOwnership::OpaqueSDK,
            .hasUndeclaredImplicitAccesses = true,
            .conservativeReason = "NVIDIA Streamline / DLSS third-party SDK opaque temporal state",
        };
    }
    explicit StreamlineDLSSPass(DLSSVariant variant)
        : variant_(variant)
    {
    }

    ~StreamlineDLSSPass() override = default;

    RenderPassReflection reflect(const RenderGraphCompileContext& context) const override
    {
        const vulkan::StreamlineDLSSRRMode mode = modeForDevice(properties(), context.device);
        const bool hasPreparedExtent = preparedFor(mode, context.width, context.height);
        const uint32_t renderWidth = hasPreparedExtent ? preparedSettings_.renderWidth : 0;
        const uint32_t renderHeight = hasPreparedExtent ? preparedSettings_.renderHeight : 0;
        RenderPassReflection reflection;
        const bool rayReconstruction = variant_ == DLSSVariant::RayReconstruction;
        // NGX samples every guide and temporarily transitions inputs to a
        // shader-read layout, even though they enter and leave in General.
        RenderGraphField& inputColor = reflection.addTextureInput(
            "inputColor",
            rayReconstruction ? "DLSS-RR noisy HDR input color" : "DLSS-SR HDR input color")
            .texture2D(renderWidth, renderHeight)
            .storageReadWrite();
        // Solar disks can exceed FP16's finite range before exposure. Keep
        // FP32 by default, or use pre-exposed FP16 when opt-in preExposedHdr is
        // enabled on the HDR chain (with options.preExposure forwarded to NGX).
        const Format hdrColorFormat = preExposedHdrEnabled() ? Format::RGBA16Sfloat : Format::RGBA32Sfloat;
        inputColor.format = hdrColorFormat;
        inputColor.usage = inputColor.usage | TextureUsageBits::TransferSource | TextureUsageBits::Sampled;
        inputColor.stageAccess(RenderGraphResourceAccess::TextureTransferRead)
            .stageAccess(RenderGraphResourceAccess::TextureSampleRead);

        if (rayReconstruction) {
            const auto addGuide = [&](const char* name, const char* description, Format format) {
                auto& field = reflection.addTextureInput(name, description)
                    .texture2D(renderWidth, renderHeight).storageReadWrite();
                field.format = format;
                field.usage = field.usage | TextureUsageBits::Sampled;
            };
            addGuide("albedo", "DLSS-RR diffuse albedo guide", Format::RGBA16Sfloat);
            addGuide("specularAlbedo", "DLSS-RR specular albedo guide", Format::RGBA16Sfloat);
            addGuide("normalRoughness", "DLSS-RR packed normal and roughness guide", Format::RGBA16Sfloat);
            addGuide("specularHitDistance", "DLSS-RR specular hit distance guide", Format::R32Sfloat);
        }
        const bool taaFallback = usesTemporalAAFallback(properties(), context.device);
        auto& motion = reflection.addTextureInput(
            "motionVectors",
            rayReconstruction ? "DLSS-RR motion vector guide" : "DLSS-SR motion vectors")
            .texture2D(renderWidth, renderHeight);
        if (taaFallback) {
            motion.sampledRead();
        } else {
            motion.storageReadWrite();
            motion.usage = motion.usage | TextureUsageBits::Sampled;
            motion.stageAccess(RenderGraphResourceAccess::TextureSampleRead);
        }
        motion.format = Format::RG16Sfloat;
        const char* depthFieldName = rayReconstruction ? "linearDepth" : "depth";
        RenderGraphField& depth = reflection.addTextureInput(
            depthFieldName,
            rayReconstruction ? "DLSS-RR linear depth guide" : "DLSS-SR normalized hardware depth")
            .texture2D(renderWidth, renderHeight);
        if (taaFallback) {
            depth.sampledRead();
        } else {
            depth.storageReadWrite();
            depth.usage = depth.usage | TextureUsageBits::Sampled;
            depth.stageAccess(RenderGraphResourceAccess::TextureSampleRead)
                .stageAccess(RenderGraphResourceAccess::TextureSampleRead, RenderGraphPassKind::Raster);
        }
        depth.format = Format::R32Sfloat;
        if (!rayReconstruction) {
            auto& alphaBlendMask = reflection.addTextureInput(
                "alphaBlendMask",
                "Optional per-pixel stochastic ALPHA_BLEND coverage mask for anti-ghosting bias")
                .texture2D(renderWidth, renderHeight)
                .sampledRead()
                .setOptional();
            alphaBlendMask.format = Format::R8Unorm;
        }

        RenderGraphField& outputColor = reflection.addTextureOutput(
            "color",
            rayReconstruction ? "DLSS-RR denoised HDR output color" : "DLSS-SR upscaled HDR output color")
            .texture2D(context.width, context.height)
            .storageReadWrite();
        outputColor.format = hdrColorFormat;
        outputColor.colorEncoding = DisplayColorEncoding::SceneLinear;
        outputColor.usage = outputColor.usage | TextureUsageBits::TransferDestination;
        outputColor.stageAccess(RenderGraphResourceAccess::TextureTransferWrite);
        if (boolProperty(&properties(), "useRasterCamera", false)) {
            reflection.addBufferInput("rasterInfo", "Authoritative raster camera and jitter")
                .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo)).shaderRead();
        }
        if (boolProperty(&properties(), "exportOutputGuides", false)) {
            // Our resolve shader writes both complete display-resolution guides,
            // including the successful mode-Off copy path. SDK history is separate.
            reflection.addTextureOutput("motionVectors", "Display-resolution UV motion for NR")
                .texture2D(context.width, context.height).storageReadWrite()
                .transient(RenderGraphInitialization::FullOverwrite).format = Format::RG16Sfloat;
            reflection.addTextureOutput("depth", "Display-resolution standard depth for NR")
                .texture2D(context.width, context.height).storageReadWrite()
                .transient(RenderGraphInitialization::FullOverwrite).format = Format::R32Sfloat;
        }
        return reflection;
    }

    std::vector<RenderGraphPassThrough> passThroughOutputs(
        const RenderGraphCompileContext& context) const override
    {
        if (modeForDevice(properties(), context.device) != vulkan::StreamlineDLSSRRMode::Off) {
            return {};
        }
        const bool taaFallback = usesTemporalAAFallback(properties(), context.device);
        std::vector<RenderGraphPassThrough> aliases;
        if (!taaFallback) {
            aliases.push_back({"inputColor", "color", false});
        }
        if (boolProperty(&properties(), "exportOutputGuides", false)) {
            const bool rayReconstruction = variant_ == DLSSVariant::RayReconstruction;
            aliases.push_back({"motionVectors", "motionVectors", taaFallback});
            aliases.push_back({rayReconstruction ? "linearDepth" : "depth", "depth", taaFallback});
        }
        return aliases;
    }

    std::vector<std::string> unusedInputs(
        const RenderGraphCompileContext& context) const override
    {
        if (modeForDevice(properties(), context.device) != vulkan::StreamlineDLSSRRMode::Off ||
            usesTemporalAAFallback(properties(), context.device)) {
            return {};
        }
        const bool rayReconstruction = variant_ == DLSSVariant::RayReconstruction;
        std::vector<std::string> unused;
        if (rayReconstruction) {
            unused.push_back("albedo");
            unused.push_back("specularAlbedo");
            unused.push_back("normalRoughness");
            unused.push_back("specularHitDistance");
        } else {
            unused.push_back("alphaBlendMask");
        }
        if (boolProperty(&properties(), "useRasterCamera", false)) {
            unused.push_back("rasterInfo");
        }
        if (!boolProperty(&properties(), "exportOutputGuides", false)) {
            unused.push_back("motionVectors");
            unused.push_back(rayReconstruction ? "linearDepth" : "depth");
        }
        return unused;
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
        std::vector<RenderGraphRuntimeSetting> settings{
            runtimeEnumSetting(
                "mode",
                "Mode",
                "Quality",
                {
                    {"Balanced", "Balanced"},
                    {"Quality", "Quality"},
                    {"Performance", "Performance"},
                    {"Ultra Performance", "UltraPerformance"},
                    {"Ultra Quality", "UltraQuality"},
                    {"DLAA", "DLAA"},
                    {"Off", "Off"},
                },
                true,
                true),
            runtimeActionCounterSetting("resetSerial", "Reset", true),
        };
        if (variant_ == DLSSVariant::RayReconstruction) {
            // makeDlssRrBaseOptions selects Preset F for every enabled RR mode.
            for (auto& option : settings.front().options) {
                if (option.value != "Off") {
                    option.label += " (Preset F)";
                }
            }
        } else {
            settings.push_back(runtimeEnumSetting(
                "preset",
                "Render Preset",
                "Default",
                {
                    {"Auto (Default)", "Default"},
                    {"Preset K (Transformer)", "PresetK"},
                    {"Preset J (Low Ghosting)", "PresetJ"},
                    {"Preset L (Sharp / Low Ghost)", "PresetL"},
                    {"Preset M (Fast Transformer)", "PresetM"},
                },
                true,
                false));
            settings.push_back(runtimeFloatSetting(
                "antiGhostingStrength",
                "Stochastic Alpha Anti-Ghosting",
                1.0f,
                0.0f,
                1.0f));
            settings.push_back(runtimeFloatSetting(
                "movingBlendBias",
                "Moving Sheer Fabric History Rejection",
                0.62f,
                0.0f,
                1.0f));
            settings.push_back(runtimeBoolSetting(
                "temporalAAFallback",
                "Built-in Temporal AA Fallback (When DLSS Unavailable)",
                true,
                true));
            settings.push_back(runtimeFloatSetting(
                "taaBlendAlpha",
                "Fallback TAA Static Blend Weight",
                0.09f,
                0.02f,
                0.50f));
            settings.push_back(runtimeFloatSetting(
                "taaVarianceGamma",
                "Fallback TAA YCoCg Variance Gamma",
                1.25f,
                0.50f,
                2.50f));
            settings.push_back(runtimeFloatSetting(
                "taaMotionRejection",
                "Fallback TAA Motion Rejection",
                0.65f,
                0.0f,
                1.0f));
        }
        appendCameraRuntimeSettings(
            settings,
            std::array<float, 3>{0.0f, 0.2f, 2.5f},
            std::array<float, 3>{0.0f, 0.0f, 0.0f},
            50.0f,
            true);
        return settings;
    }

    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override
    {
        forceReset_ = true;
        preparedValid_ = false;
        preparedSettings_ = {};
        preparedMode_ = modeForDevice(properties(), context.device);
        preparedOutputWidth_ = context.width;
        preparedOutputHeight_ = context.height;
        if (context.device == nullptr) {
            return {};
        }
        if (context.width == 0 || context.height == 0) {
            log = std::string(passTypeName()) + " requires non-zero output dimensions";
            return makeError(Error::InvalidArgument);
        }
        if (preparedMode_ == vulkan::StreamlineDLSSRRMode::Off) {
            if (modeFromProperties(properties()) != vulkan::StreamlineDLSSRRMode::Off) {
                if (usesTemporalAAFallback(properties(), context.device)) {
                    spdlog::info("[Streamline] DLSS-SR unavailable, using built-in Temporal AA fallback at {}x{}",
                        context.width, context.height);
                } else {
                    spdlog::info("[Streamline] DLSS-SR unavailable, using native rendering at {}x{}",
                        context.width, context.height);
                }
            }
            preparedSettings_.renderWidth = context.width;
            preparedSettings_.renderHeight = context.height;
            preparedSettings_.renderWidthMin = context.width;
            preparedSettings_.renderHeightMin = context.height;
            preparedSettings_.renderWidthMax = context.width;
            preparedSettings_.renderHeightMax = context.height;
            preparedValid_ = true;
            return {};
        }

        Result<> result = variant_ == DLSSVariant::RayReconstruction
            ? vulkan::getStreamlineDlssRrOptimalSettings(
                  preparedMode_,
                  context.width,
                  context.height,
                  preparedSettings_,
                  log)
            : vulkan::getStreamlineDlssSrOptimalSettings(
                  preparedMode_,
                  context.width,
                  context.height,
                  preparedSettings_,
                  log);
        preparedValid_ = result.has_value();
        if (result && variant_ == DLSSVariant::SuperResolution && auxiliaryRegistry_ != nullptr) {
            // Resource-only graph rebuilds reuse this pass. Resize its private
            // D32 export together with the newly negotiated input dimensions.
            return prepareSuperResolutionResources(*context.device, preparedSettings_.renderWidth,
                preparedSettings_.renderHeight, log);
        }
        return result;
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (context.device == nullptr || context.graphicsQueue == nullptr) {
            log = std::string(passTypeName()) + " requires a device and graphics queue";
            return makeError(Error::InvalidArgument);
        }
        const auto preExposedHdr = properties().find("preExposedHdr");
        if (preExposedHdr != properties().end() && !preExposedHdr->is_boolean()) {
            log = std::string(passTypeName()) + " preExposedHdr must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        device_ = context.device;
        colorResize_.clear();
        if (context.device->capabilities().bindlessDescriptorHeap) {
            ShaderCompileResult resizeShader;
            const auto resizeRequest = makeColorResizeShaderRequest();
            const ShaderRequestView resizeSource(resizeRequest);
            auto resizeResult = ShaderRegistry::instance().getShader(resizeSource.desc(), log)
                .transform([&](auto value) { resizeShader = std::move(value); });
            if (!resizeResult) { return resizeResult; }
            resizeResult = colorResize_.initialize(*context.device, {.spirv = resizeShader.spirv,
                .parameters = parameterAbi<ColorResizeParams>(kColorResizeABI, ParameterTransport::InlinePush),
                .debugName = "DLSSDebugColorResize"}, log);
            if (!resizeResult) { return resizeResult; }
        }
        if (boolProperty(&properties(), "exportOutputGuides", false)) {
            ShaderCompileResult shader;
            auto result = ShaderRegistry::instance().getShader({.moduleName = "Features/PostProcess/UpscalerGuideResolve",
                .entryPointName = "upscalerGuideResolveMain", .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); });
            if (!result) { log = shader.diagnostics; return result; }
            result = guideResolve_.initialize(*context.device, {
                .spirv = shader.spirv,
                .parameters = parameterAbi<NamedComputeParameters>(kStreamlineDLSSRRNamedComputeABI),
                .debugName = "UpscalerGuideResolve",
            }, log);
            if (!result) { return result; }
        }
        const auto& capabilities = vulkan::deviceCapabilities(*context.device);
        const bool featureSupported = variant_ == DLSSVariant::RayReconstruction
            ? capabilities.streamlineDlssRr : capabilities.streamlineDlssSr;
        if (!(allowsNativeFallback(properties()) && preparedMode_ == vulkan::StreamlineDLSSRRMode::Off) &&
            (!capabilities.streamline || !featureSupported)) {
            log = std::string(passTypeName()) + " requires DeviceCapabilities::" +
                (variant_ == DLSSVariant::RayReconstruction ? "streamlineDlssRr" : "streamlineDlssSr");
            return makeError(Error::Unsupported);
        }
        if (!preparedFor(modeForDevice(properties(), context.device), context.width, context.height)) {
            log = std::string(passTypeName()) + " was not prepared with optimal input dimensions";
            return makeError(Error::InvalidArgument);
        }
        taaFallback_.clear();
        if (usesTemporalAAFallback(properties(), context.device)) {
            if (auto taaResult = taaFallback_.compile(*context.device, log); !taaResult) {
                return taaResult;
            }
            return {};
        }
        if (variant_ == DLSSVariant::SuperResolution &&
            preparedMode_ != vulkan::StreamlineDLSSRRMode::Off) {
            if (!context.device->capabilities().bindlessDescriptorHeap) {
                log = "StreamlineDLSSSRPass requires DeviceCapabilities::bindlessDescriptorHeap "
                    "for depth export and alpha resolve";
                return makeError(Error::Unsupported);
            }
            return prepareSuperResolutionResources(
                *context.device,
                preparedSettings_.renderWidth,
                preparedSettings_.renderHeight,
                log);
        }
        return {};
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        TextureHandle inputColor = context.inputTexture("inputColor");
        TextureHandle outputColor = context.outputTexture("color");
        TextureHandle motionVectors = context.inputTexture("motionVectors");
        const bool rayReconstruction = variant_ == DLSSVariant::RayReconstruction;
        TextureHandle depth = context.inputTexture(rayReconstruction ? "linearDepth" : "depth");
        TextureHandle albedo = rayReconstruction ? context.inputTexture("albedo") : TextureHandle{};
        TextureHandle specularAlbedo = rayReconstruction
            ? context.inputTexture("specularAlbedo")
            : TextureHandle{};
        TextureHandle normalRoughness = rayReconstruction
            ? context.inputTexture("normalRoughness")
            : TextureHandle{};
        TextureHandle specularHitDistance = rayReconstruction
            ? context.inputTexture("specularHitDistance")
            : TextureHandle{};
        if (!validTexture(inputColor) ||
            !validTexture(outputColor) ||
            !validTexture(motionVectors) ||
            !validTexture(depth) ||
            (rayReconstruction &&
                (!validTexture(albedo) ||
                    !validTexture(specularAlbedo) ||
                    !validTexture(normalRoughness) ||
                    !validTexture(specularHitDistance)))) {
            return makeError(Error::InvalidArgument);
        }

        const vulkan::StreamlineDLSSRRMode mode = modeForDevice(context.properties(), device_);
        const uint32_t renderWidth = inputColor.desc().width;
        const uint32_t renderHeight = inputColor.desc().height;
        const uint32_t outputWidth = outputColor.desc().width;
        const uint32_t outputHeight = outputColor.desc().height;
        if (!preparedFor(mode, outputWidth, outputHeight) ||
            preparedSettings_.renderWidth != renderWidth ||
            preparedSettings_.renderHeight != renderHeight) {
            spdlog::error(
                "[Streamline] {} pass extent mismatch: mode={} input={}x{} output={}x{} "
                "preparedInput={}x{} preparedOutput={}x{}",
                featureName(),
                static_cast<uint32_t>(mode),
                renderWidth,
                renderHeight,
                outputWidth,
                outputHeight,
                preparedSettings_.renderWidth,
                preparedSettings_.renderHeight,
                preparedOutputWidth_,
                preparedOutputHeight_);
            return makeError(Error::InvalidArgument);
        }
        const bool exportGuides = boolProperty(&properties(), "exportOutputGuides", false);
        const bool colorPassThrough = context.isOutputPassThrough("color");
        const bool guidesPassThrough = exportGuides &&
            context.isOutputPassThrough("motionVectors") &&
            context.isOutputPassThrough("depth");
        const bool needOutputGuides = exportGuides && !guidesPassThrough &&
            (context.isOutputConsumed("motionVectors") || context.isOutputConsumed("depth"));
        const auto encoding = context.input("inputColor")->colorEncoding;
        const bool sceneColor = encoding == DisplayColorEncoding::SceneLinear ||
            encoding == DisplayColorEncoding::ExposedLinear;
        if (!sceneColor) {
            const bool sameExtent = renderWidth == outputWidth && renderHeight == outputHeight;
            if (!colorPassThrough && !sameExtent && !colorResize_.valid()) {
                spdlog::error("[Streamline] {} display/debug resize requires DeviceCapabilities::bindlessDescriptorHeap", featureName());
                return makeError(Error::Unsupported);
            }
            const std::array colorUses{
                RenderGraphStageUse{"inputColor", sameExtent ? RenderGraphResourceAccess::TextureTransferRead : RenderGraphResourceAccess::TextureSampleRead},
                RenderGraphStageUse{"color", sameExtent ? RenderGraphResourceAccess::TextureTransferWrite : RenderGraphResourceAccess::TextureStorageWrite}};
            const std::array guideUses{
                RenderGraphStageUse{"input.motionVectors", RenderGraphResourceAccess::TextureSampleRead},
                RenderGraphStageUse{rayReconstruction ? "linearDepth" : "input.depth", RenderGraphResourceAccess::TextureSampleRead},
                RenderGraphStageUse{"output.motionVectors", RenderGraphResourceAccess::TextureStorageWrite},
                RenderGraphStageUse{"output.depth", RenderGraphResourceAccess::TextureStorageWrite}};
            std::vector<RenderGraphStage> stages;
            if (!colorPassThrough) {
                stages.push_back({"DLSS display/data bypass", colorUses,
                    [&](CommandBuffer& command) {
                        return sameExtent ? copyInputToOutput(command, inputColor, outputColor) :
                            resizeInputToOutput(command, inputColor, outputColor);
                    }});
            }
            if (needOutputGuides) {
                stages.push_back({"DLSS output guides", guideUses,
                    [&](CommandBuffer&) { return resolveOutputGuides(context, motionVectors, depth, {}); }});
            }
            Result<> result;
            if (!stages.empty()) {
                result = context.executeStages(stages);
            }
            // Display/debug pixels must not enter or preserve scene HDR history.
            // Returning to scene shading starts a fresh SDK history sequence.
            forceReset_ = true;
            hasPreviousCamera_ = false;
            dlssBiasHistoryValid_ = false;
            taaFallback_.invalidateHistory();
            return result;
        }
        if (mode == vulkan::StreamlineDLSSRRMode::Off) {
            if (renderWidth != outputWidth || renderHeight != outputHeight) {
                return makeError(Error::InvalidArgument);
            }
            const std::array guideUses{
                RenderGraphStageUse{"input.motionVectors", RenderGraphResourceAccess::TextureSampleRead},
                RenderGraphStageUse{rayReconstruction ? "linearDepth" : "input.depth", RenderGraphResourceAccess::TextureSampleRead},
                RenderGraphStageUse{"output.motionVectors", RenderGraphResourceAccess::TextureStorageWrite},
                RenderGraphStageUse{"output.depth", RenderGraphResourceAccess::TextureStorageWrite}};
            if (usesTemporalAAFallback(context.properties(), device_) && taaFallback_.valid()) {
                const auto* view = context.viewConstants();
                std::array<float, 2> jitter = view != nullptr
                    ? std::array<float, 2>{view->jitter[0], view->jitter[1]}
                    : dlssTemporalJitter(context.frameIndex());
                if (view == nullptr && boolProperty(&properties(), "useRasterCamera", false)) {
                    const auto metadata = context.inputBuffer("rasterInfo");
                    if (metadata.valid() && metadata.desc().size == sizeof(VisibilityBufferFrameInfo) &&
                        metadata.desc().memoryLocation == MemoryLocation::HostUpload) {
                        if (const void* mapped = metadata.buffer()->map()) {
                            VisibilityBufferFrameInfo info;
                            std::memcpy(&info, mapped, sizeof(info));
                            metadata.buffer()->unmap();
                            jitter = {info.jitter[0], info.jitter[1]};
                        }
                    }
                }
                const auto* inputColorResource = context.input("inputColor");
                const float hdrPreExposure = (preExposedHdrEnabled() && inputColorResource != nullptr &&
                    std::isfinite(inputColorResource->hdrPreExposure) && inputColorResource->hdrPreExposure > 0.0f)
                    ? inputColorResource->hdrPreExposure : 1.0f;
                const uint32_t resetSerial = uintProperty(
                    context.properties(), "resetSerial", 0, 0, std::numeric_limits<uint32_t>::max());
                std::vector<RenderGraphStage> trailingStages;
                if (needOutputGuides) {
                    trailingStages.push_back({"DLSS output guides", guideUses,
                        [&](CommandBuffer&) { return resolveOutputGuides(context, motionVectors, depth, jitter); }});
                }
                const std::string historyKey = "StreamlineDLSSSRFallbackTAA." + context.passName() + ".color";
                auto taaResult = taaFallback_.execute(context, TemporalAAResolveDesc{
                    .inputColor = inputColor,
                    .outputColor = outputColor,
                    .motionVectors = motionVectors,
                    .depth = depth,
                    .alphaBlendMask = context.inputTexture("alphaBlendMask"),
                    .inputColorStageName = "inputColor",
                    .outputColorStageName = "color",
                    .motionStageName = "input.motionVectors",
                    .depthStageName = "input.depth",
                    .alphaBlendMaskStageName = "alphaBlendMask",
                    .historyKey = historyKey,
                    .stageLabel = "Temporal AA fallback",
                    .preExposedHdr = preExposedHdrEnabled(),
                    .hdrPreExposure = hdrPreExposure,
                    .blendAlpha = floatProperty(context.properties(), "taaBlendAlpha", 0.09f, 0.02f, 0.50f),
                    .varianceGamma = floatProperty(context.properties(), "taaVarianceGamma", 1.25f, 0.50f, 2.50f),
                    .motionRejection = floatProperty(context.properties(), "taaMotionRejection", 0.65f, 0.0f, 1.0f),
                    .jitter = jitter,
                    .forceReset = forceReset_,
                    .resetSerial = resetSerial,
                }, trailingStages);
                if (!taaResult) { return taaResult; }
                lastMode_ = vulkan::StreamlineDLSSRRMode::Off;
                lastResetSerial_ = resetSerial;
                lastRenderWidth_ = renderWidth;
                lastRenderHeight_ = renderHeight;
                lastOutputWidth_ = outputWidth;
                lastOutputHeight_ = outputHeight;
                hasPreviousCamera_ = false;
                dlssBiasHistoryValid_ = false;
                forceReset_ = false;
                lastFrame_ = context.frameIndex();
                return {};
            }
            const std::array copyUses{
                RenderGraphStageUse{"inputColor", RenderGraphResourceAccess::TextureTransferRead},
                RenderGraphStageUse{"color", RenderGraphResourceAccess::TextureTransferWrite}};
            std::vector<RenderGraphStage> stages;
            if (!colorPassThrough) {
                stages.push_back({"DLSS pass through", copyUses,
                    [&](CommandBuffer& command) -> Result<> { return copyInputToOutput(command, inputColor, outputColor); }});
            }
            if (needOutputGuides) {
                stages.push_back({"DLSS output guides", guideUses,
                    [&](CommandBuffer&) { return resolveOutputGuides(context, motionVectors, depth, {}); }});
            }
            if (!stages.empty()) {
                auto result = context.executeStages(stages);
                if (!result) { return result; }
            }
            taaFallback_.invalidateHistory();
            lastMode_ = vulkan::StreamlineDLSSRRMode::Off;
            lastRenderWidth_ = renderWidth;
            lastRenderHeight_ = renderHeight;
            lastOutputWidth_ = outputWidth;
            lastOutputHeight_ = outputHeight;
            hasPreviousCamera_ = false;
            dlssBiasHistoryValid_ = false;
            forceReset_ = false;
            return {};
        }

        const vulkan::StreamlineDLSSSRPreset preset = presetFromProperties(context.properties());
        const float antiGhostingStrength = floatProperty(context.properties(), "antiGhostingStrength", 1.0f, 0.0f, 1.0f);
        const float movingBlendBias = floatProperty(context.properties(), "movingBlendBias", 0.62f, 0.0f, 1.0f);
        const TextureHandle alphaBlendMask = !rayReconstruction ? context.inputTexture("alphaBlendMask") : TextureHandle{};
        const uint32_t resetSerial = uintProperty(
            context.properties(),
            "resetSerial",
            0,
            0,
            std::numeric_limits<uint32_t>::max());
        const auto* view = context.viewConstants();
        const auto* world = context.world();
        const float sunIrradianceMax = world != nullptr ? world->sunIrradianceMax() : 0.0f;
        const uint64_t historyRevision = context.historyResources() != nullptr
            ? (view != nullptr
                ? (!rayReconstruction
                    ? context.historyResources()->motionReprojectionInvalidationRevision()
                    : context.historyResources()->sunLightingReprojectionInvalidationRevision())
                : context.historyResources()->invalidationRevision()) : 0;
        const bool globalSunLightingJump = world != nullptr && hasPreviousCamera_ &&
            lumenGlobalSunLightingChanged(previousSunIrradianceMax_, sunIrradianceMax);
        const bool reset =
            forceReset_ || (view != nullptr && view->frame[1] == 0) ||
            lastFrame_ + 1 != context.frameIndex() || lastHistoryRevision_ != historyRevision ||
            globalSunLightingJump ||
            lastMode_ != mode ||
            (!rayReconstruction && lastPreset_ != preset) ||
            lastResetSerial_ != resetSerial ||
            lastRenderWidth_ != renderWidth ||
            lastRenderHeight_ != renderHeight ||
            lastOutputWidth_ != outputWidth ||
            lastOutputHeight_ != outputHeight;
        vulkan::StreamlineDLSSRRCamera camera = cameraFromProperties(
            renderWidth,
            renderHeight,
            context.properties());
        std::array<float, 2> jitter = dlssTemporalJitter(context.frameIndex());
        if (view != nullptr) {
            applyViewCameraToDlss(view->current, camera);
            jitter = {view->jitter[0], view->jitter[1]};
        } else if (boolProperty(&properties(), "useRasterCamera", false)) {
            const auto metadata = context.inputBuffer("rasterInfo");
            if (!metadata.valid() || metadata.desc().size != sizeof(VisibilityBufferFrameInfo) ||
                metadata.desc().memoryLocation != MemoryLocation::HostUpload) { return makeError(Error::InvalidArgument); }
            VisibilityBufferFrameInfo info;
            const void* mapped = metadata.buffer()->map();
            if (mapped == nullptr) { return makeError(Error::Failure); }
            std::memcpy(&info, mapped, sizeof(info));
            metadata.buffer()->unmap();
            if (info.width != renderWidth || info.height != renderHeight || info.frameIndex != context.frameIndex()) {
                return makeError(Error::InvalidArgument);
            }
            copyFloat3(info.eye, camera.eye);
            copyFloat3(info.center, camera.center);
            copyFloat3(info.upProjection, camera.up);
            camera.fovRadians = info.viewport[3];
            camera.aspectRatio = info.viewport[0];
            camera.zNear = info.clipOrtho[0];
            camera.zFar = info.clipOrtho[1];
            camera.orthoHeight = info.clipOrtho[2];
            camera.orthographic = info.upProjection[3] > 0.5f;
            jitter = {info.jitter[0], info.jitter[1]};
        }
        // The primary rays are shifted by +jitter; NGX expects the inverse
        // correction in pixel space.
        camera.jitterOffset[0] = -jitter[0];
        camera.jitterOffset[1] = -jitter[1];
        const DLSSRRCameraSnapshot currentCamera = cameraSnapshotFrom(camera);
        const bool previousCameraValid =
            !reset &&
            hasPreviousCamera_ &&
            previousCameraWidth_ == outputWidth &&
            previousCameraHeight_ == outputHeight;
        applyPreviousCamera(previousCameraValid ? previousCamera_ : currentCamera, camera);
        if (view != nullptr && previousCameraValid) {
            auto previous = camera;
            applyViewCameraToDlss(view->previous, previous);
            applyPreviousCamera(cameraSnapshotFrom(previous), camera);
        }
        camera.previousValid = previousCameraValid;

        const auto* inputColorResource = context.input("inputColor");
        const float hdrPreExposure = (preExposedHdrEnabled() && inputColorResource != nullptr &&
            std::isfinite(inputColorResource->hdrPreExposure) && inputColorResource->hdrPreExposure > 0.0f)
            ? inputColorResource->hdrPreExposure : 1.0f;
        std::string log;
        using Access = RenderGraphResourceAccess;
        std::vector<RenderGraphStageUse> sdkUses{
            {"inputColor", Access::TextureStorageReadWrite},
            {"color", Access::TextureStorageReadWrite},
            {"input.motionVectors", Access::TextureStorageReadWrite}};
        std::vector<RenderGraphStageUse> biasUses;
        const std::array depthUses{RenderGraphStageUse{"input.depth", Access::TextureSampleRead},
            RenderGraphStageUse{"dlssDepth", Access::TextureDepthStencilWrite}};
        const std::array alphaUses{RenderGraphStageUse{"color", Access::TextureStorageReadWrite}};
        const std::array guideUses{RenderGraphStageUse{"input.motionVectors", Access::TextureSampleRead},
            RenderGraphStageUse{rayReconstruction ? "linearDepth" : "input.depth", Access::TextureSampleRead},
            RenderGraphStageUse{"output.motionVectors", Access::TextureStorageWrite},
            RenderGraphStageUse{"output.depth", Access::TextureStorageWrite}};
        std::vector<RenderGraphStage> stages;
        std::vector<RenderGraphTextureImport> imports;
        if (rayReconstruction) {
            for (const char* name : {"albedo", "specularAlbedo", "normalRoughness", "linearDepth", "specularHitDistance"}) {
                sdkUses.push_back({name, Access::TextureStorageReadWrite});
            }
            stages.push_back({"DLSS ray reconstruction", sdkUses, [&](CommandBuffer& command) {
                return vulkan::evaluateStreamlineDlssRr(command,
                    vulkan::StreamlineDLSSRRDesc{
                        .inputColor = textureRef(inputColor),
                        .outputColor = textureRef(outputColor),
                        .albedo = textureRef(albedo),
                        .specularAlbedo = textureRef(specularAlbedo),
                        .normalRoughness = textureRef(normalRoughness),
                        .motionVectors = textureRef(motionVectors),
                        .linearDepth = textureRef(depth),
                        .specularHitDistance = textureRef(specularHitDistance),
                        .renderWidth = renderWidth,
                        .renderHeight = renderHeight,
                        .outputWidth = outputWidth,
                        .outputHeight = outputHeight,
                        .camera = camera,
                        .mode = mode,
                        .preExposure = hdrPreExposure,
                        .reset = reset || !previousCameraValid,
                    }, log);
            }, RenderGraphPassKind::Unsafe});
        } else {
            if (!dlssDepth_ || !dlssDepthView_ || !dlssDepthState_) { return makeError(Error::InvalidArgument); }
            imports.push_back({"dlssDepth", dlssDepth_.get(), dlssDepthView_.get(), *dlssDepthState_, ResourceState::General});
            auto state = dlssDepthState_;
            auto transaction = context.commandBuffer().addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
                [] {}, [state] { *state = ResourceState::Undefined; }));
            if (!transaction) { return transaction; }
            stages.push_back({"DLSS depth export", depthUses, [&](CommandBuffer& command) {
                return exportSuperResolutionDepth(command, depth, renderWidth, renderHeight);
            }, RenderGraphPassKind::Raster});
            sdkUses.push_back({"dlssDepth", Access::TextureSampleReadGeneral});

            const bool useBiasMask = validTexture(alphaBlendMask) && antiGhostingStrength > 0.001f;
            const uint32_t currHistorySlot = dlssBiasHistorySlot_;
            const uint32_t prevHistorySlot = 1u - dlssBiasHistorySlot_;
            const bool biasHistoryValid = useBiasMask && dlssBiasHistoryValid_ && !reset && previousCameraValid;
            if (useBiasMask) {
                if (!dlssBiasMask_ || !dlssBiasMaskView_ || !dlssBiasMaskState_ ||
                    !dlssTemporalContam_[0] || !dlssTemporalContam_[1] ||
                    !dlssTemporalDepth_[0] || !dlssTemporalDepth_[1]) {
                    return makeError(Error::InvalidArgument);
                }
                imports.push_back({"dlssBiasMask", dlssBiasMask_.get(), dlssBiasMaskView_.get(),
                    *dlssBiasMaskState_, ResourceState::General});
                imports.push_back({"dlssCurrContam", dlssTemporalContam_[currHistorySlot].get(),
                    dlssTemporalContamView_[currHistorySlot].get(),
                    *dlssTemporalContamState_[currHistorySlot], ResourceState::ShaderRead});
                imports.push_back({"dlssCurrDepth", dlssTemporalDepth_[currHistorySlot].get(),
                    dlssTemporalDepthView_[currHistorySlot].get(),
                    *dlssTemporalDepthState_[currHistorySlot], ResourceState::ShaderRead});
                auto biasState = dlssBiasMaskState_;
                auto currContamState = dlssTemporalContamState_[currHistorySlot];
                auto currDepthState = dlssTemporalDepthState_[currHistorySlot];
                auto biasTxn = context.commandBuffer().addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
                    [] {}, [biasState, currContamState, currDepthState] {
                        *biasState = ResourceState::Undefined;
                        *currContamState = ResourceState::Undefined;
                        *currDepthState = ResourceState::Undefined;
                    }));
                if (!biasTxn) { return biasTxn; }

                biasUses = {
                    {"alphaBlendMask", Access::TextureSampleRead},
                    {"input.motionVectors", Access::TextureSampleRead},
                    {"input.depth", Access::TextureSampleRead},
                    {"dlssBiasMask", Access::TextureStorageWrite},
                    {"dlssCurrContam", Access::TextureStorageWrite},
                    {"dlssCurrDepth", Access::TextureStorageWrite},
                };
                if (biasHistoryValid) {
                    imports.push_back({"dlssPrevContam", dlssTemporalContam_[prevHistorySlot].get(),
                        dlssTemporalContamView_[prevHistorySlot].get(),
                        *dlssTemporalContamState_[prevHistorySlot], ResourceState::ShaderRead});
                    imports.push_back({"dlssPrevDepth", dlssTemporalDepth_[prevHistorySlot].get(),
                        dlssTemporalDepthView_[prevHistorySlot].get(),
                        *dlssTemporalDepthState_[prevHistorySlot], ResourceState::ShaderRead});
                    biasUses.push_back({"dlssPrevContam", Access::TextureSampleRead});
                    biasUses.push_back({"dlssPrevDepth", Access::TextureSampleRead});
                }
                stages.push_back({"DLSS anti-ghosting bias mask", biasUses, [&, currHistorySlot, prevHistorySlot, biasHistoryValid](CommandBuffer& command) {
                    auto biasResult = generateSuperResolutionBiasMask(
                        command,
                        alphaBlendMask,
                        motionVectors,
                        depth,
                        currHistorySlot,
                        prevHistorySlot,
                        biasHistoryValid,
                        antiGhostingStrength,
                        movingBlendBias,
                        renderWidth,
                        renderHeight);
                    if (!biasResult) { log = "DLSS-SR anti-ghosting bias mask failed"; }
                    return biasResult;
                }});
                sdkUses.push_back({"dlssBiasMask", Access::TextureSampleReadGeneral});
            }

            stages.push_back({"DLSS super resolution", sdkUses, [&, useBiasMask](CommandBuffer& command) {
                return vulkan::evaluateStreamlineDlssSr(command,
                    vulkan::StreamlineDLSSSRDesc{
                        .inputColor = textureRef(inputColor),
                        .outputColor = textureRef(outputColor),
                        .motionVectors = textureRef(motionVectors),
                        .depth = vulkan::StreamlineDLSSSRTextureRef{
                            .texture = dlssDepth_.get(),
                            .view = dlssDepthView_.get(),
                        },
                        .biasCurrentColorMask = useBiasMask
                            ? vulkan::StreamlineDLSSSRTextureRef{
                                .texture = dlssBiasMask_.get(),
                                .view = dlssBiasMaskView_.get(),
                            }
                            : vulkan::StreamlineDLSSSRTextureRef{},
                        .renderWidth = renderWidth,
                        .renderHeight = renderHeight,
                        .outputWidth = outputWidth,
                        .outputHeight = outputHeight,
                        .camera = camera,
                        .mode = mode,
                        .preset = preset,
                        .preExposure = hdrPreExposure,
                        .reset = reset || !previousCameraValid,
                    }, log);
            }, RenderGraphPassKind::Unsafe});
            stages.push_back({"DLSS alpha resolve", alphaUses, [&](CommandBuffer& command) {
                auto result = resolveSuperResolutionAlpha(command, outputColor);
                if (!result) { log = "DLSS-SR alpha resolve failed"; }
                return result;
            }});
        }
        if (needOutputGuides) {
            stages.push_back({"DLSS output guides", guideUses,
                [&](CommandBuffer&) { return resolveOutputGuides(context, motionVectors, depth, jitter); }});
        }
        auto result = context.executeStages(stages, {}, imports);
        if (!result && !log.empty()) {
            spdlog::error("[Streamline] {} evaluate failed: {}", featureName(), log);
        }
        if (result) {
            if (!rayReconstruction) {
                *dlssDepthState_ = ResourceState::General;
                if (validTexture(alphaBlendMask) && antiGhostingStrength > 0.001f) {
                    const uint32_t currHistorySlot = dlssBiasHistorySlot_;
                    *dlssBiasMaskState_ = ResourceState::General;
                    *dlssTemporalContamState_[currHistorySlot] = ResourceState::ShaderRead;
                    *dlssTemporalDepthState_[currHistorySlot] = ResourceState::ShaderRead;
                    dlssBiasHistorySlot_ = 1u - currHistorySlot;
                    dlssBiasHistoryValid_ = true;
                } else {
                    dlssBiasHistoryValid_ = false;
                }
                lastPreset_ = preset;
            }
            lastMode_ = mode;
            lastResetSerial_ = resetSerial;
            lastRenderWidth_ = renderWidth;
            lastRenderHeight_ = renderHeight;
            lastOutputWidth_ = outputWidth;
            lastOutputHeight_ = outputHeight;
            previousCamera_ = currentCamera;
            previousCameraWidth_ = outputWidth;
            previousCameraHeight_ = outputHeight;
            hasPreviousCamera_ = true;
            forceReset_ = false;
            lastFrame_ = context.frameIndex();
            lastHistoryRevision_ = historyRevision;
            previousSunIrradianceMax_ = sunIrradianceMax;
        }
        return result;
    }

private:
    bool preExposedHdrEnabled() const
    {
        return boolProperty(&properties(), "preExposedHdr", false);
    }

    Result<> resizeInputToOutput(CommandBuffer& commands, TextureHandle input, TextureHandle output)
    {
        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) { return makeError(registry.error()); }
        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
        ColorResizeParams params;
        params.source = writer.sampledImageHandle(input.view());
        params.output = writer.storageImageHandle(output.view());
        auto encoded = writer.encode(params, kColorResizeABI, ParameterTransport::InlinePush);
        if (!encoded) { return makeError(encoded.error()); }
        return colorResize_.dispatch(commands, *encoded,
            (output.desc().width + 7) / 8, (output.desc().height + 7) / 8);
    }

    Result<> resolveOutputGuides(RenderGraphExecutionContext& context, TextureHandle motion,
        TextureHandle depth, std::array<float, 2> jitter)
    {
        if (!boolProperty(&properties(), "exportOutputGuides", false)) { return {}; }
        auto& command = context.commandBuffer();
        auto* mv = motion.view();
        auto* z = depth.view();
        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) { return makeError(registry.error()); }
        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(command));
        UpscalerGuideResourceParameters resources{};
        resources.inputMotion = writer.sampledImageHandle(mv);
        resources.inputDepth = writer.sampledImageHandle(z);
        resources.outputMotion = writer.storageImageHandle(context.outputTexture("motionVectors").view());
        resources.outputDepth = writer.storageImageHandle(context.outputTexture("depth").view());
        auto encoded = encodeNamedParameters(writer, resources, jitter, kStreamlineDLSSRRNamedComputeABI);
        if (!encoded) { return makeError(encoded.error()); }
        return guideResolve_.dispatch(command, *encoded,
            (context.width() + 7) / 8, (context.height() + 7) / 8);
    }

    const char* passTypeName() const
    {
        return variant_ == DLSSVariant::RayReconstruction
            ? "StreamlineDLSSRRPass"
            : "StreamlineDLSSSRPass";
    }

    const char* featureName() const
    {
        return variant_ == DLSSVariant::RayReconstruction ? "DLSS-RR" : "DLSS-SR";
    }

    bool allowsNativeFallback(const RenderGraphProperties& properties) const
    {
        return variant_ == DLSSVariant::SuperResolution && boolProperty(&properties, "fallbackToInput", false);
    }

    bool usesTemporalAAFallback(const RenderGraphProperties& properties, const Device* device) const
    {
        return variant_ == DLSSVariant::SuperResolution &&
            device != nullptr &&
            allowsNativeFallback(properties) &&
            !vulkan::deviceCapabilities(*device).streamlineDlssSr &&
            device->capabilities().bindlessDescriptorHeap &&
            modeFromProperties(properties) != vulkan::StreamlineDLSSRRMode::Off &&
            boolProperty(&properties, "temporalAAFallback", true);
    }

    vulkan::StreamlineDLSSRRMode modeForDevice(const RenderGraphProperties& properties, const Device* device) const
    {
        if (device && allowsNativeFallback(properties) && !vulkan::deviceCapabilities(*device).streamlineDlssSr) {
            return vulkan::StreamlineDLSSRRMode::Off;
        }
        return modeFromProperties(properties);
    }

    bool preparedFor(
        vulkan::StreamlineDLSSRRMode mode,
        uint32_t outputWidth,
        uint32_t outputHeight) const
    {
        return preparedValid_ &&
            preparedMode_ == mode &&
            preparedOutputWidth_ == outputWidth &&
            preparedOutputHeight_ == outputHeight;
    }

    static bool validTexture(TextureHandle texture)
    {
        return texture.valid() && texture.texture() != nullptr && texture.view() != nullptr;
    }

    static vulkan::StreamlineDLSSRRTextureRef textureRef(TextureHandle texture)
    {
        return vulkan::StreamlineDLSSRRTextureRef{
            .texture = texture.texture(),
            .view = texture.view(),
        };
    }

    static uint32_t uintProperty(
        const RenderGraphProperties& properties,
        const char* key,
        uint32_t fallback,
        uint32_t minimum,
        uint32_t maximum)
    {
        if (!properties.is_object()) {
            return fallback;
        }
        auto iter = properties.find(key);
        if (iter == properties.end() || !iter->is_number()) {
            return fallback;
        }
        uint32_t value = fallback;
        if (iter->is_number_unsigned()) {
            value = iter->get<uint32_t>();
        } else if (iter->is_number_integer()) {
            const int64_t signedValue = iter->get<int64_t>();
            value = signedValue > 0 ? static_cast<uint32_t>(signedValue) : minimum;
        } else {
            value = static_cast<uint32_t>(std::max(iter->get<float>(), static_cast<float>(minimum)));
        }
        return std::clamp(value, minimum, maximum);
    }

    static std::string stringProperty(
        const RenderGraphProperties& properties,
        const char* key,
        std::string_view fallback)
    {
        if (!properties.is_object()) {
            return std::string(fallback);
        }
        auto iter = properties.find(key);
        if (iter == properties.end() || !iter->is_string()) {
            return std::string(fallback);
        }
        return iter->get<std::string>();
    }

    static float finiteOr(float value, float fallback)
    {
        return std::isfinite(value) ? value : fallback;
    }

    static const RenderGraphProperties* cameraPropertiesFrom(const RenderGraphProperties& properties)
    {
        if (!properties.is_object()) {
            return nullptr;
        }
        auto iter = properties.find("camera");
        if (iter == properties.end() || !iter->is_object()) {
            return nullptr;
        }
        return &(*iter);
    }

    static float cameraFloat(const RenderGraphProperties* camera, const char* key, float fallback)
    {
        if (camera == nullptr) {
            return fallback;
        }
        auto iter = camera->find(key);
        if (iter == camera->end() || !iter->is_number()) {
            return fallback;
        }
        return finiteOr(iter->get<float>(), fallback);
    }

    static float3 cameraVec3(
        const RenderGraphProperties* camera,
        const char* key,
        const float3& fallback)
    {
        if (camera == nullptr) {
            return fallback;
        }
        auto iter = camera->find(key);
        if (iter == camera->end() || !iter->is_array() || iter->size() < 3) {
            return fallback;
        }

        float values[3] = {fallback.x, fallback.y, fallback.z};
        for (size_t index = 0; index < 3; ++index) {
            const RenderGraphProperties& component = (*iter)[index];
            if (component.is_number()) {
                values[index] = finiteOr(component.get<float>(), values[index]);
            }
        }
        return float3(values[0], values[1], values[2]);
    }

    static bool cameraIsOrthographic(const RenderGraphProperties* camera)
    {
        if (camera == nullptr) {
            return false;
        }
        auto iter = camera->find("projection");
        if (iter == camera->end() || !iter->is_string()) {
            return false;
        }
        const std::string projection = iter->get<std::string>();
        return projection == "orthographic" || projection == "ortho";
    }

    static void writeFloat3(const float3& value, float out[3])
    {
        out[0] = value.x;
        out[1] = value.y;
        out[2] = value.z;
    }

    static void copyFloat3(const float source[3], float target[3])
    {
        std::copy(source, source + 3, target);
    }

    static vulkan::StreamlineDLSSRRCamera cameraFromProperties(
        uint32_t width,
        uint32_t height,
        const RenderGraphProperties& properties)
    {
        vulkan::StreamlineDLSSRRCamera camera;
        const RenderGraphProperties* cameraProperties = cameraPropertiesFrom(properties);
        constexpr float kPi = 3.14159265358979323846f;
        const float aspect = height == 0 ? 1.0f : static_cast<float>(width) / static_cast<float>(height);
        const float fovDegrees = std::clamp(
            cameraFloat(cameraProperties, "fovDegrees", 50.0f),
            1.0f,
            179.0f);
        const float fovRadians = fovDegrees * (kPi / 180.0f);
        const float3 eye = cameraVec3(cameraProperties, "eye", float3(0.0f, 0.2f, 2.5f));
        const float3 center = cameraVec3(cameraProperties, "center", float3(0.0f, 0.0f, 0.0f));
        const float3 up = cameraVec3(cameraProperties, "up", float3(0.0f, 1.0f, 0.0f));
        const float zNear = std::max(cameraFloat(cameraProperties, "znear", 0.001f), 0.0001f);
        const float zFar = std::max(cameraFloat(cameraProperties, "zfar", 10000.0f), zNear + 0.001f);
        const float cameraDistance = std::max(length(eye - center), 0.001f);
        const float defaultOrthoHeight = std::max(2.0f * cameraDistance * std::tan(fovRadians * 0.5f), 0.0001f);
        const float orthoHeight = std::max(
            cameraFloat(cameraProperties, "orthoHeight", defaultOrthoHeight),
            0.0001f);

        writeFloat3(eye, camera.eye);
        writeFloat3(center, camera.center);
        writeFloat3(up, camera.up);
        camera.fovRadians = fovRadians;
        camera.aspectRatio = aspect;
        camera.zNear = zNear;
        camera.zFar = zFar;
        camera.orthoHeight = orthoHeight;
        camera.orthographic = cameraIsOrthographic(cameraProperties);
        return camera;
    }

    static void applyViewCameraToDlss(const ViewCameraConstants& view, vulkan::StreamlineDLSSRRCamera& camera)
    {
        copyFloat3(view.eye, camera.eye);
        copyFloat3(view.center, camera.center);
        copyFloat3(view.upProjection, camera.up);
        camera.fovRadians = view.viewport[3];
        camera.aspectRatio = view.viewport[0];
        camera.zNear = view.clipOrtho[0];
        camera.zFar = view.clipOrtho[1];
        camera.orthoHeight = view.clipOrtho[2];
        camera.orthographic = view.upProjection[3] > 0.5f;
    }

    static DLSSRRCameraSnapshot cameraSnapshotFrom(const vulkan::StreamlineDLSSRRCamera& camera)
    {
        DLSSRRCameraSnapshot snapshot;
        copyFloat3(camera.eye, snapshot.eye);
        copyFloat3(camera.center, snapshot.center);
        copyFloat3(camera.up, snapshot.up);
        snapshot.fovRadians = camera.fovRadians;
        snapshot.aspectRatio = camera.aspectRatio;
        snapshot.zNear = camera.zNear;
        snapshot.zFar = camera.zFar;
        snapshot.orthoHeight = camera.orthoHeight;
        snapshot.orthographic = camera.orthographic;
        return snapshot;
    }

    static void applyPreviousCamera(
        const DLSSRRCameraSnapshot& previous,
        vulkan::StreamlineDLSSRRCamera& camera)
    {
        copyFloat3(previous.eye, camera.previousEye);
        copyFloat3(previous.center, camera.previousCenter);
        copyFloat3(previous.up, camera.previousUp);
        camera.previousFovRadians = previous.fovRadians;
        camera.previousAspectRatio = previous.aspectRatio;
        camera.previousZNear = previous.zNear;
        camera.previousZFar = previous.zFar;
        camera.previousOrthoHeight = previous.orthoHeight;
        camera.previousOrthographic = previous.orthographic;
    }

    static vulkan::StreamlineDLSSRRMode modeFromProperties(const RenderGraphProperties& properties)
    {
        const std::string mode = stringProperty(properties, "mode", "Quality");
        if (mode == "Off" || mode == "off") {
            return vulkan::StreamlineDLSSRRMode::Off;
        }
        if (mode == "DLAA" || mode == "DLAA" || mode == "dlaa") {
            return vulkan::StreamlineDLSSRRMode::DLAA;
        }
        if (mode == "Quality" || mode == "quality") {
            return vulkan::StreamlineDLSSRRMode::Quality;
        }
        if (mode == "Performance" || mode == "performance") {
            return vulkan::StreamlineDLSSRRMode::Performance;
        }
        if (mode == "UltraPerformance" || mode == "Ultra Performance" || mode == "ultraPerformance") {
            return vulkan::StreamlineDLSSRRMode::UltraPerformance;
        }
        if (mode == "UltraQuality" || mode == "Ultra Quality" || mode == "ultraQuality") {
            return vulkan::StreamlineDLSSRRMode::UltraQuality;
        }
        return vulkan::StreamlineDLSSRRMode::Balanced;
    }

    static vulkan::StreamlineDLSSSRPreset presetFromProperties(const RenderGraphProperties& properties)
    {
        const std::string preset = stringProperty(properties, "preset", "Default");
        if (preset == "PresetJ" || preset == "J" || preset == "j") {
            return vulkan::StreamlineDLSSSRPreset::PresetJ;
        }
        if (preset == "PresetK" || preset == "K" || preset == "k") {
            return vulkan::StreamlineDLSSSRPreset::PresetK;
        }
        if (preset == "PresetL" || preset == "L" || preset == "l") {
            return vulkan::StreamlineDLSSSRPreset::PresetL;
        }
        if (preset == "PresetM" || preset == "M" || preset == "m") {
            return vulkan::StreamlineDLSSSRPreset::PresetM;
        }
        return vulkan::StreamlineDLSSSRPreset::Default;
    }

    static float floatProperty(
        const RenderGraphProperties& properties,
        const char* key,
        float fallback,
        float minimum,
        float maximum)
    {
        if (!properties.is_object()) {
            return fallback;
        }
        auto iter = properties.find(key);
        if (iter == properties.end() || !iter->is_number()) {
            return fallback;
        }
        return std::clamp(finiteOr(iter->get<float>(), fallback), minimum, maximum);
    }

    static Result<> copyInputToOutput(CommandBuffer& commandBuffer, TextureHandle inputColor, TextureHandle outputColor)
    {
        return commandBuffer.copyTexture(TextureCopyDesc{
            .source = inputColor.texture(),
            .destination = outputColor.texture(),
            .width = outputColor.desc().width,
            .height = outputColor.desc().height,
            .depth = 1,
            .sourceMipLevel = 0,
            .sourceBaseLayer = 0,
            .destinationMipLevel = 0,
            .destinationBaseLayer = 0,
        });
    }

    Result<> prepareSuperResolutionResources(
        Device& device,
        uint32_t renderWidth,
        uint32_t renderHeight,
        std::string& log)
    {
        if (renderWidth == 0 || renderHeight == 0) {
            log = "StreamlineDLSSSRPass depth export requires non-zero dimensions";
            return makeError(Error::InvalidArgument);
        }

        Result<> result;
        if (auxiliaryRegistry_ == nullptr) {
            result = ResourceRegistry::forDevice(device).transform([&](auto value) { auxiliaryRegistry_ = std::move(value); });
            if (!result) { return result; }
        }

        if (depthExportPipeline_ == nullptr) {
            result = createSlangShaderModule(
                device,
                kStreamlineDLSSSupportShaderModuleName,
                kStreamlineDLSSDepthVertexEntryPoint,
                depthVertexShader_,
                log);
            if (!result) {
                return result;
            }
            result = createSlangShaderModule(
                device,
                kStreamlineDLSSSupportShaderModuleName,
                kStreamlineDLSSDepthFragmentEntryPoint,
                depthFragmentShader_,
                log);
            if (!result) {
                return result;
            }
            result = ShaderRegistry::instance().getGraphicsPipeline(device, GraphicsPipelineDesc{
                .vertexShader = {depthVertexShader_.get()},
                .fragmentShader = {depthFragmentShader_.get()},
                .depthStencilFormat = Format::D32Sfloat,
                .topology = PrimitiveTopology::TriangleList,
                .depthStencil = DepthStencilState{
                        .depthTestEnable = true,
                        .depthWriteEnable = true,
                        .depthCompareOp = CompareOp::Always,
                    },
                .usesBindlessHeap = true,
            }).transform([&](auto rhiValue) { depthExportPipeline_ = std::move(rhiValue); });
            if (!result || depthExportPipeline_ == nullptr) {
                log += resultMessage("createGraphicsPipeline(StreamlineDLSSSRPass depth export)", result);
                log += '\n';
                return result ? makeError(Error::Failure) : result;
            }
        }

        if (alphaResolvePipeline_ == nullptr) {
            result = createSlangShaderModule(
                device,
                kStreamlineDLSSSupportShaderModuleName,
                kStreamlineDLSSAlphaEntryPoint,
                alphaShader_,
                log);
            if (!result) {
                return result;
            }
            result = ShaderRegistry::instance().getComputePipeline(device, ComputePipelineDesc{
                .computeShader = {alphaShader_.get()},
                .usesBindlessHeap = true,
                .bindlessUserPushDataSize = sizeof(StreamlineDLSSAlphaUserPush),
            }).transform([&](auto rhiValue) { alphaResolvePipeline_ = std::move(rhiValue); });
            if (!result || alphaResolvePipeline_ == nullptr) {
                log += resultMessage("createComputePipeline(StreamlineDLSSSRPass alpha resolve)", result);
                log += '\n';
                return result ? makeError(Error::Failure) : result;
            }
        }

        if (biasMaskPipeline_ == nullptr) {
            result = createSlangShaderModule(
                device,
                kStreamlineDLSSSupportShaderModuleName,
                kStreamlineDLSSBiasMaskEntryPoint,
                biasMaskShader_,
                log);
            if (!result) {
                return result;
            }
            result = ShaderRegistry::instance().getComputePipeline(device, ComputePipelineDesc{
                .computeShader = {biasMaskShader_.get()},
                .usesBindlessHeap = true,
                .bindlessUserPushDataSize = sizeof(StreamlineDLSSBiasMaskUserPush),
            }).transform([&](auto rhiValue) { biasMaskPipeline_ = std::move(rhiValue); });
            if (!result || biasMaskPipeline_ == nullptr) {
                log += resultMessage("createComputePipeline(StreamlineDLSSSRPass anti-ghosting bias mask)", result);
                log += '\n';
                return result ? makeError(Error::Failure) : result;
            }
        }

        if (dlssDepth_ != nullptr &&
            dlssBiasMask_ != nullptr &&
            dlssDepthWidth_ == renderWidth &&
            dlssDepthHeight_ == renderHeight) {
            return {};
        }

        dlssDepthView_.reset();
        dlssDepth_.reset();
        dlssDepthState_ = std::make_shared<ResourceState>(ResourceState::Undefined);
        dlssBiasMaskView_.reset();
        dlssBiasMask_.reset();
        dlssBiasMaskState_ = std::make_shared<ResourceState>(ResourceState::Undefined);
        for (size_t i = 0; i < 2; ++i) {
            dlssTemporalContamView_[i].reset();
            dlssTemporalContam_[i].reset();
            dlssTemporalContamState_[i] = std::make_shared<ResourceState>(ResourceState::Undefined);
            dlssTemporalDepthView_[i].reset();
            dlssTemporalDepth_[i].reset();
            dlssTemporalDepthState_[i] = std::make_shared<ResourceState>(ResourceState::Undefined);
        }
        dlssBiasHistoryValid_ = false;
        dlssBiasHistorySlot_ = 0;

        result = device.createTexture(TextureDesc{
                .type = TextureType::Texture2D,
                .usage = TextureUsageBits::DepthStencilAttachment | TextureUsageBits::Sampled,
                .format = Format::D32Sfloat,
                .width = renderWidth,
                .height = renderHeight,
                .depth = 1,
                .mipCount = 1,
                .layerCount = 1,
                .memoryLocation = MemoryLocation::Device,
            }).transform([&](auto rhiValue) { dlssDepth_ = std::move(rhiValue); });
        if (!result || dlssDepth_ == nullptr) {
            log += resultMessage("createTexture(StreamlineDLSSSRPass D32 depth)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }
        result = device.createTextureView(*dlssDepth_,
            TextureViewDesc{
                .format = Format::D32Sfloat,
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
            }).transform([&](auto rhiValue) { dlssDepthView_ = std::move(rhiValue); });
        if (!result || dlssDepthView_ == nullptr) {
            log += resultMessage("createTextureView(StreamlineDLSSSRPass D32 depth)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }

        const auto createStorageSampled2D = [&](Format format, const char* label,
                                                std::unique_ptr<Texture>& outTex,
                                                std::unique_ptr<TextureView>& outView) -> Result<> {
            Result<> r = device.createTexture(TextureDesc{
                .type = TextureType::Texture2D,
                .usage = TextureUsageBits::Storage | TextureUsageBits::Sampled,
                .format = format,
                .width = renderWidth,
                .height = renderHeight,
                .depth = 1,
                .mipCount = 1,
                .layerCount = 1,
                .memoryLocation = MemoryLocation::Device,
            }).transform([&](auto rhiValue) { outTex = std::move(rhiValue); });
            if (!r || outTex == nullptr) {
                log += resultMessage(std::string("createTexture(") + label + ")", r);
                log += '\n';
                return r ? makeError(Error::Failure) : r;
            }
            r = device.createTextureView(*outTex, TextureViewDesc{
                .format = format,
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
            }).transform([&](auto rhiValue) { outView = std::move(rhiValue); });
            if (!r || outView == nullptr) {
                log += resultMessage(std::string("createTextureView(") + label + ")", r);
                log += '\n';
                return r ? makeError(Error::Failure) : r;
            }
            return {};
        };
        if (auto r = createStorageSampled2D(Format::R16Sfloat, "StreamlineDLSSSRPass bias mask", dlssBiasMask_, dlssBiasMaskView_); !r) {
            return r;
        }
        for (size_t i = 0; i < 2; ++i) {
            if (auto r = createStorageSampled2D(Format::RG8Unorm, "StreamlineDLSSSRPass temporal contam",
                    dlssTemporalContam_[i], dlssTemporalContamView_[i]); !r) {
                return r;
            }
            if (auto r = createStorageSampled2D(Format::R32Sfloat, "StreamlineDLSSSRPass temporal depth",
                    dlssTemporalDepth_[i], dlssTemporalDepthView_[i]); !r) {
                return r;
            }
        }
        dlssDepthWidth_ = renderWidth;
        dlssDepthHeight_ = renderHeight;
        return {};
    }

    Result<> exportSuperResolutionDepth(
        CommandBuffer& commandBuffer,
        TextureHandle depthGuide,
        uint32_t renderWidth,
        uint32_t renderHeight)
    {
        if (!validTexture(depthGuide) ||
            dlssDepth_ == nullptr ||
            dlssDepthView_ == nullptr ||
            auxiliaryRegistry_ == nullptr ||
            depthExportPipeline_ == nullptr ||
            renderWidth != dlssDepthWidth_ ||
            renderHeight != dlssDepthHeight_) {
            return makeError(Error::InvalidArgument);
        }

        Result<> result = auxiliaryRegistry_->sampledImage(*depthGuide.view())
            .transform([&](auto lease) { depthGuideHandle_ = std::move(lease); });
        if (!result) {
            return result;
        }

        const Rect renderArea{
            .x = 0,
            .y = 0,
            .width = renderWidth,
            .height = renderHeight,
        };
        RenderingAttachmentDesc depthAttachment{
            .view = dlssDepthView_.get(),
            .layout = TextureLayout::DepthStencilAttachment,
            .loadOp = LoadOp::Clear,
            .storeOp = StoreOp::Store,
            .clearDepth = 1.0f,
        };
        if (auto rendering = commandBuffer.beginRendering(RenderingDesc{
            .renderArea = renderArea,
            .depthStencilAttachment = &depthAttachment,
        }); !rendering) { return rendering; }
        if (auto commandResult = commandBuffer.setViewport(Viewport{
            .x = 0.0f,
            .y = 0.0f,
            .width = static_cast<float>(renderWidth),
            .height = static_cast<float>(renderHeight),
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        }); !commandResult) { return commandResult; }
        commandBuffer.setScissor(renderArea);
        if (auto commandResult = auxiliaryRegistry_->bind(commandBuffer, std::array{depthGuideHandle_}); !commandResult) { return commandResult; }
        const uint32_t depthIndex = depthGuideHandle_.shaderIndex();
        if (auto commandResult = commandBuffer.bindExecution((depthExportPipeline_)->execution(), &depthIndex, sizeof(depthIndex)); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.draw(3); !commandResult) { return commandResult; }
        commandBuffer.endRendering();

        return {};
    }

    Result<> generateSuperResolutionBiasMask(
        CommandBuffer& commandBuffer,
        TextureHandle alphaBlendMask,
        TextureHandle motionVectors,
        TextureHandle depth,
        uint32_t currHistorySlot,
        uint32_t prevHistorySlot,
        bool historyValid,
        float antiGhostingStrength,
        float movingBlendBias,
        uint32_t renderWidth,
        uint32_t renderHeight)
    {
        if (!validTexture(alphaBlendMask) ||
            !validTexture(motionVectors) ||
            !validTexture(depth) ||
            dlssBiasMaskView_ == nullptr ||
            dlssTemporalContamView_[currHistorySlot] == nullptr ||
            dlssTemporalDepthView_[currHistorySlot] == nullptr ||
            auxiliaryRegistry_ == nullptr ||
            biasMaskPipeline_ == nullptr ||
            renderWidth != dlssDepthWidth_ ||
            renderHeight != dlssDepthHeight_) {
            return makeError(Error::InvalidArgument);
        }

        Result<> result = auxiliaryRegistry_->sampledImage(*alphaBlendMask.view())
            .transform([&](auto lease) { biasAlphaBlendHandle_ = std::move(lease); });
        if (!result) { return result; }
        result = auxiliaryRegistry_->sampledImage(*motionVectors.view())
            .transform([&](auto lease) { biasMotionHandle_ = std::move(lease); });
        if (!result) { return result; }
        result = auxiliaryRegistry_->sampledImage(*depth.view())
            .transform([&](auto lease) { biasDepthHandle_ = std::move(lease); });
        if (!result) { return result; }
        TextureView* prevContamView = historyValid
            ? dlssTemporalContamView_[prevHistorySlot].get()
            : alphaBlendMask.view();
        TextureView* prevDepthView = historyValid
            ? dlssTemporalDepthView_[prevHistorySlot].get()
            : depth.view();
        result = auxiliaryRegistry_->sampledImage(*prevContamView)
            .transform([&](auto lease) { biasPrevContamHandle_ = std::move(lease); });
        if (!result) { return result; }
        result = auxiliaryRegistry_->sampledImage(*prevDepthView)
            .transform([&](auto lease) { biasPrevDepthHandle_ = std::move(lease); });
        if (!result) { return result; }
        result = auxiliaryRegistry_->storageImage(*dlssBiasMaskView_)
            .transform([&](auto lease) { biasOutputHandle_ = std::move(lease); });
        if (!result) { return result; }
        result = auxiliaryRegistry_->storageImage(*dlssTemporalContamView_[currHistorySlot])
            .transform([&](auto lease) { biasCurrContamHandle_ = std::move(lease); });
        if (!result) { return result; }
        result = auxiliaryRegistry_->storageImage(*dlssTemporalDepthView_[currHistorySlot])
            .transform([&](auto lease) { biasCurrDepthHandle_ = std::move(lease); });
        if (!result) { return result; }

        const std::array leases{
            biasAlphaBlendHandle_,
            biasMotionHandle_,
            biasDepthHandle_,
            biasPrevContamHandle_,
            biasPrevDepthHandle_,
            biasOutputHandle_,
            biasCurrContamHandle_,
            biasCurrDepthHandle_,
        };
        if (auto commandResult = auxiliaryRegistry_->bind(commandBuffer, leases); !commandResult) {
            return commandResult;
        }
        const StreamlineDLSSBiasMaskUserPush push{
            .alphaBlendMask = biasAlphaBlendHandle_.shaderIndex(),
            .motionVectors = biasMotionHandle_.shaderIndex(),
            .depth = biasDepthHandle_.shaderIndex(),
            .prevContam = biasPrevContamHandle_.shaderIndex(),
            .prevDepth = biasPrevDepthHandle_.shaderIndex(),
            .outBiasMask = biasOutputHandle_.shaderIndex(),
            .outCurrContam = biasCurrContamHandle_.shaderIndex(),
            .outCurrDepth = biasCurrDepthHandle_.shaderIndex(),
            .antiGhostingStrength = antiGhostingStrength,
            .movingBlendBias = movingBlendBias,
            .historyValid = historyValid ? 1u : 0u,
            .reserved = 0u,
        };
        if (auto commandResult = commandBuffer.bindExecution(biasMaskPipeline_->execution(), &push, sizeof(push)); !commandResult) {
            return commandResult;
        }
        return commandBuffer.dispatch((renderWidth + 7u) / 8u, (renderHeight + 7u) / 8u, 1);
    }

    Result<> resolveSuperResolutionAlpha(
        CommandBuffer& commandBuffer,
        TextureHandle outputColor)
    {
        if (!validTexture(outputColor) ||
            auxiliaryRegistry_ == nullptr ||
            alphaResolvePipeline_ == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        Result<> result = auxiliaryRegistry_->storageImage(*outputColor.view())
            .transform([&](auto lease) { outputColorHandle_ = std::move(lease); });
        if (!result) {
            return result;
        }

        if (auto commandResult = auxiliaryRegistry_->bind(commandBuffer, std::array{outputColorHandle_}); !commandResult) { return commandResult; }
        const StreamlineDLSSAlphaUserPush push{
            .outputImage = outputColorHandle_.shaderIndex(),
        };
        if (auto commandResult = commandBuffer.bindExecution((alphaResolvePipeline_)->execution(), &push, sizeof(push)); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.dispatch(
            (outputColor.desc().width + 7u) / 8u,
            (outputColor.desc().height + 7u) / 8u,
            1); !commandResult) { return commandResult; }
        return {};
    }

    Device* device_ = nullptr;
    ComputeKernel colorResize_;
    ComputeKernel guideResolve_;
    TemporalAAResolver taaFallback_;
    uint64_t lastFrame_ = 0;
    uint64_t lastHistoryRevision_ = 0;
    float previousSunIrradianceMax_ = 0.0f;
    DLSSVariant variant_ = DLSSVariant::SuperResolution;
    vulkan::StreamlineDLSSRRMode lastMode_ = vulkan::StreamlineDLSSRRMode::Off;
    vulkan::StreamlineDLSSSRPreset lastPreset_ = vulkan::StreamlineDLSSSRPreset::Default;
    uint32_t lastResetSerial_ = 0;
    uint32_t lastRenderWidth_ = 0;
    uint32_t lastRenderHeight_ = 0;
    uint32_t lastOutputWidth_ = 0;
    uint32_t lastOutputHeight_ = 0;
    DLSSRRCameraSnapshot previousCamera_;
    uint32_t previousCameraWidth_ = 0;
    uint32_t previousCameraHeight_ = 0;
    bool hasPreviousCamera_ = false;
    vulkan::StreamlineDLSSRROptimalSettings preparedSettings_;
    vulkan::StreamlineDLSSRRMode preparedMode_ = vulkan::StreamlineDLSSRRMode::Off;
    uint32_t preparedOutputWidth_ = 0;
    uint32_t preparedOutputHeight_ = 0;
    bool preparedValid_ = false;
    bool forceReset_ = true;
    std::shared_ptr<ResourceRegistry> auxiliaryRegistry_;
    ResourceLease depthGuideHandle_;
    ResourceLease outputColorHandle_;
    ResourceLease biasAlphaBlendHandle_;
    ResourceLease biasMotionHandle_;
    ResourceLease biasDepthHandle_;
    ResourceLease biasPrevContamHandle_;
    ResourceLease biasPrevDepthHandle_;
    ResourceLease biasOutputHandle_;
    ResourceLease biasCurrContamHandle_;
    ResourceLease biasCurrDepthHandle_;
    std::unique_ptr<ShaderModule> depthVertexShader_;
    std::unique_ptr<ShaderModule> depthFragmentShader_;
    std::unique_ptr<ShaderModule> alphaShader_;
    std::unique_ptr<ShaderModule> biasMaskShader_;
    std::unique_ptr<GraphicsPipeline> depthExportPipeline_;
    std::unique_ptr<ComputePipeline> alphaResolvePipeline_;
    std::unique_ptr<ComputePipeline> biasMaskPipeline_;
    std::unique_ptr<Texture> dlssDepth_;
    std::unique_ptr<TextureView> dlssDepthView_;
    uint32_t dlssDepthWidth_ = 0;
    uint32_t dlssDepthHeight_ = 0;
    std::shared_ptr<ResourceState> dlssDepthState_;
    std::unique_ptr<Texture> dlssBiasMask_;
    std::unique_ptr<TextureView> dlssBiasMaskView_;
    std::shared_ptr<ResourceState> dlssBiasMaskState_;
    std::array<std::unique_ptr<Texture>, 2> dlssTemporalContam_;
    std::array<std::unique_ptr<TextureView>, 2> dlssTemporalContamView_;
    std::array<std::shared_ptr<ResourceState>, 2> dlssTemporalContamState_;
    std::array<std::unique_ptr<Texture>, 2> dlssTemporalDepth_;
    std::array<std::unique_ptr<TextureView>, 2> dlssTemporalDepthView_;
    std::array<std::shared_ptr<ResourceState>, 2> dlssTemporalDepthState_;
    uint32_t dlssBiasHistorySlot_ = 0;
    bool dlssBiasHistoryValid_ = false;
};

} // namespace

std::unique_ptr<RenderGraphPass> createStreamlineDlssRrPass()
{
    return std::make_unique<StreamlineDLSSPass>(DLSSVariant::RayReconstruction);
}

std::unique_ptr<RenderGraphPass> createStreamlineDlssSrPass()
{
    return std::make_unique<StreamlineDLSSPass>(DLSSVariant::SuperResolution);
}

} // namespace metallic::render::builtin_pass
