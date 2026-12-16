#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenGlobalTraceBindings.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ShaderRegistry.h"

#include <cstddef>
#include <vector>

namespace metallic::render::builtin_pass {
namespace {

constexpr uint64_t kLumenSceneVisualizeABI = 0x4c554d454e070002ull;
constexpr uint64_t kLumenSceneOverviewABI = 0x4c554d454e070003ull;

struct LumenSceneVisualizeParams {
    ShaderLumenGlobalTraceBindings scene;
    ShaderSampledImage cardIndirect;
    ShaderSampledImage cardAlbedo;
    ShaderSampledImage cardDirectIrradiance;
    ShaderSampledImage cardEmissive;
    ShaderStorageImage sceneRadiance, geometryNormals, surfaceCache;
    ShaderStorageImage radiosityNumFrames, cardAlbedoView, cardDirectView, cardEmissiveView;
    uint32_t clipmapCount, padding;
    ViewCameraConstants camera;
};
static_assert(sizeof(LumenSceneVisualizeParams) == 176 && offsetof(LumenSceneVisualizeParams, camera) == 96);

struct LumenSceneOverviewParams {
    ShaderSampledImage sceneRadiance, geometryNormals, surfaceCache;
    ShaderStorageImage overview;
    ShaderSampler sampler;
    uint32_t width, height, padding;
};
static_assert(sizeof(LumenSceneOverviewParams) == 32);

class LumenSceneVisualizePass final : public ComputePass {
public:
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override;
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override;
    Result<> execute(RenderGraphExecutionContext& context) override;

private:
    Device* device_ = nullptr;
    ComputeKernel program_;
    ComputeKernel overviewProgram_;
};

RenderPassReflection LumenSceneVisualizePass::reflect(const RenderGraphCompileContext&) const
{
    using Access = RenderGraphResourceAccess;
    RenderPassReflection reflection;
    reflectLumenGlobalTraceInputs(reflection);

    auto& cardIndirect = reflection.addTextureInput("cardIndirect",
        "Optional Radiosity indirect irradiance atlas with accumulated frame count in alpha")
        .sampledRead().setOptional();
    cardIndirect.format = Format::RGBA16Sfloat;
    cardIndirect.matchOutputExtent = false;

    auto& cardAlbedo = reflection.addTextureInput("cardAlbedo",
        "Optional Surface Cache encoded diffuse albedo atlas")
        .sampledRead().setOptional();
    cardAlbedo.format = Format::RGBA8Unorm;
    cardAlbedo.matchOutputExtent = false;

    auto& cardDirectIrradiance = reflection.addTextureInput("cardDirectIrradiance",
        "Optional Surface Cache direct irradiance atlas")
        .sampledRead().setOptional();
    cardDirectIrradiance.format = Format::RGBA32Sfloat;
    cardDirectIrradiance.matchOutputExtent = false;

    auto& cardEmissive = reflection.addTextureInput("cardEmissive",
        "Optional Surface Cache emissive radiance atlas")
        .sampledRead().setOptional();
    cardEmissive.format = Format::RGBA16Sfloat;
    cardEmissive.matchOutputExtent = false;

    auto& scene = reflection.addTextureOutput("scene", "Scene-linear Surface Cache radiance at the software trace hit")
        .storageWrite().stageAccess(Access::TextureSampleRead).transient(RenderGraphInitialization::FullOverwrite);
    scene.format = Format::RGBA16Sfloat;
    scene.colorEncoding = DisplayColorEncoding::SceneLinear;

    auto& geometryNormals = reflection.addTextureOutput("geometryNormals", "World-space GDF hit normals remapped to RGB")
        .storageWrite().stageAccess(Access::TextureSampleRead).transient(RenderGraphInitialization::FullOverwrite);
    geometryNormals.format = Format::RGBA16Sfloat;
    geometryNormals.colorEncoding = DisplayColorEncoding::sRGB;

    auto& surfaceCache = reflection.addTextureOutput("surfaceCache", "Surface Cache radiance with uncovered hits in magenta")
        .storageWrite().stageAccess(Access::TextureSampleRead).transient(RenderGraphInitialization::FullOverwrite);
    surfaceCache.format = Format::RGBA16Sfloat;
    surfaceCache.colorEncoding = DisplayColorEncoding::SceneLinear;

    auto& radiosityNumFrames = reflection.addTextureOutput("radiosityNumFrames",
        "Mode 24 Radiosity accumulated frame count (0..4) with 1/8-texel UV grid overlay")
        .storageWrite().transient(RenderGraphInitialization::FullOverwrite);
    radiosityNumFrames.format = Format::RGBA8Unorm;
    radiosityNumFrames.colorEncoding = DisplayColorEncoding::DisplayLinearRec709;

    auto& cardAlbedoView = reflection.addTextureOutput("cardAlbedoView",
        "Surface Cache diffuse albedo at software trace hits (sky separated)")
        .storageWrite().transient(RenderGraphInitialization::FullOverwrite);
    cardAlbedoView.format = Format::RGBA8Unorm;
    cardAlbedoView.colorEncoding = DisplayColorEncoding::sRGB;

    auto& cardDirectView = reflection.addTextureOutput("cardDirectView",
        "Surface Cache direct irradiance at software trace hits (sky separated)")
        .storageWrite().transient(RenderGraphInitialization::FullOverwrite);
    cardDirectView.format = Format::RGBA16Sfloat;
    cardDirectView.colorEncoding = DisplayColorEncoding::SceneLinear;

    auto& cardEmissiveView = reflection.addTextureOutput("cardEmissiveView",
        "Surface Cache emissive radiance at software trace hits (sky separated)")
        .storageWrite().transient(RenderGraphInitialization::FullOverwrite);
    cardEmissiveView.format = Format::RGBA16Sfloat;
    cardEmissiveView.colorEncoding = DisplayColorEncoding::SceneLinear;

    auto& overview = reflection.addTextureOutput("overview",
        "3-Tile Lumen Overview (Geometry Normals, Lumen Scene, Surface Cache) with rounded framing")
        .storageWrite().transient(RenderGraphInitialization::FullOverwrite);
    overview.format = Format::RGBA8Unorm;
    overview.colorEncoding = DisplayColorEncoding::sRGB;

    return reflection;
}

Result<> LumenSceneVisualizePass::compile(const RenderGraphCompileContext& context, std::string& log)
{
    device_ = context.device;
    if (auto result = ShaderRegistry::instance().getComputeKernel(*device_,
            {.moduleName = "Features/DistanceField/LumenSceneVisualize", .entryPointName = "lumenSceneVisualizeMain",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<LumenSceneVisualizeParams>(kLumenSceneVisualizeABI), .debugName = "LumenSceneVisualize"},
            program_, log); !result) {
        return result;
    }
    return ShaderRegistry::instance().getComputeKernel(*device_,
        {.moduleName = "Features/DistanceField/LumenSceneVisualize", .entryPointName = "lumenSceneOverviewMain",
            .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
        {.parameters = parameterAbi<LumenSceneOverviewParams>(kLumenSceneOverviewABI), .debugName = "LumenSceneOverview"},
        overviewProgram_, log);
}

Result<> LumenSceneVisualizePass::execute(RenderGraphExecutionContext& context)
{
    const auto* view = context.viewConstants();
    if (!view) {
        spdlog::error("Lumen Scene visualization requires a graph camera");
        return makeError(Error::InvalidArgument);
    }
    const auto clipmapCount = lumenGlobalTraceClipmapCount(context);
    if (!clipmapCount) { return makeError(Error::InvalidArgument); }
    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }

    auto& commands = context.commandBuffer();
    auto* frame = RenderFrameContext::from(commands);

    using Access = RenderGraphResourceAccess;
    std::vector<RenderGraphStageUse> traceUses{
        {"pageTable", Access::TextureSampleRead},
        {"pageAtlas", Access::TextureSampleRead},
        {"coarseMip", Access::TextureSampleRead},
        {"domain", Access::BufferStorageRead},
        {"objectGrid", Access::BufferStorageRead},
        {"objectGridScene", Access::BufferStorageRead},
        {"cards", Access::BufferStorageRead},
        {"cardScene", Access::BufferStorageRead},
        {"cardDepth", Access::TextureSampleRead},
        {"cardLighting", Access::TextureSampleRead},
        {"scene", Access::TextureStorageWrite},
        {"geometryNormals", Access::TextureStorageWrite},
        {"surfaceCache", Access::TextureStorageWrite},
        {"radiosityNumFrames", Access::TextureStorageWrite},
        {"cardAlbedoView", Access::TextureStorageWrite},
        {"cardDirectView", Access::TextureStorageWrite},
        {"cardEmissiveView", Access::TextureStorageWrite},
    };

    ParameterWriter traceWriter(*device_, **registry, frame);
    LumenSceneVisualizeParams params{};
    params.scene = bindLumenGlobalTrace(context, traceWriter);
    const auto bindOptionalCard = [&](const char* name) -> ShaderSampledImage {
        const auto tex = context.inputTexture(name);
        if (!tex.valid()) { return {}; }
        traceUses.push_back({name, Access::TextureSampleRead});
        return traceWriter.sampledImageHandle(tex.view());
    };
    params.cardIndirect = bindOptionalCard("cardIndirect");
    params.cardAlbedo = bindOptionalCard("cardAlbedo");
    params.cardDirectIrradiance = bindOptionalCard("cardDirectIrradiance");
    params.cardEmissive = bindOptionalCard("cardEmissive");
    params.sceneRadiance = traceWriter.storageImageHandle(context.outputTexture("scene").view());
    params.geometryNormals = traceWriter.storageImageHandle(context.outputTexture("geometryNormals").view());
    params.surfaceCache = traceWriter.storageImageHandle(context.outputTexture("surfaceCache").view());
    params.radiosityNumFrames = traceWriter.storageImageHandle(context.outputTexture("radiosityNumFrames").view());
    params.cardAlbedoView = traceWriter.storageImageHandle(context.outputTexture("cardAlbedoView").view());
    params.cardDirectView = traceWriter.storageImageHandle(context.outputTexture("cardDirectView").view());
    params.cardEmissiveView = traceWriter.storageImageHandle(context.outputTexture("cardEmissiveView").view());
    params.clipmapCount = *clipmapCount;
    params.camera = view->current;
    const auto traceEncoded = traceWriter.encode(params, kLumenSceneVisualizeABI);
    if (!traceEncoded) { return makeError(traceEncoded.error()); }

    ParameterWriter overviewWriter(*device_, **registry, frame);
    const LumenSceneOverviewParams overviewParams{
        .sceneRadiance = overviewWriter.sampledImageHandle(context.outputTexture("scene").view()),
        .geometryNormals = overviewWriter.sampledImageHandle(context.outputTexture("geometryNormals").view()),
        .surfaceCache = overviewWriter.sampledImageHandle(context.outputTexture("surfaceCache").view()),
        .overview = overviewWriter.storageImageHandle(context.outputTexture("overview").view()),
        .sampler = overviewWriter.samplerHandle({}),
        .width = context.width(),
        .height = context.height(),
        .padding = 0u,
    };
    const auto overviewEncoded = overviewWriter.encode(overviewParams, kLumenSceneOverviewABI);
    if (!overviewEncoded) { return makeError(overviewEncoded.error()); }

    const RenderGraphStageUse overviewUses[]{
        {"scene", Access::TextureSampleRead},
        {"geometryNormals", Access::TextureSampleRead},
        {"surfaceCache", Access::TextureSampleRead},
        {"overview", Access::TextureStorageWrite},
    };
    const uint32_t groupsX = (context.width() + 7u) / 8u;
    const uint32_t groupsY = (context.height() + 7u) / 8u;
    const RenderGraphStage stages[]{
        {"Visualize Lumen scene", traceUses, [&](CommandBuffer& cmd) {
            return program_.dispatch(cmd, *traceEncoded, groupsX, groupsY);
        }},
        {"Compose 3-tile Lumen overview", overviewUses, [&](CommandBuffer& cmd) {
            return overviewProgram_.dispatch(cmd, *overviewEncoded, groupsX, groupsY);
        }},
    };
    return context.executeStages(stages);
}

} // namespace

std::unique_ptr<RenderGraphPass> createLumenSceneVisualizePass()
{
    return std::make_unique<LumenSceneVisualizePass>();
}

} // namespace metallic::render::builtin_pass
