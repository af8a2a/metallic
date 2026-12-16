#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"

#include <spdlog/spdlog.h>
#include "Runtime/Render/RenderPass/BuiltinPass/LumenScreenProbePlacement.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Debug/LumenProbeTraceReadback.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

namespace metallic::render::builtin_pass {
namespace {

constexpr uint64_t kProbeVisualizeABI = 0x4c554d454e090001ull;
constexpr uint64_t kCompactProbeVisualizeABI = 0x4c554d454e090002ull;
constexpr uint64_t kProbeTraceBuildABI = 0x4c554d454e090003ull;
constexpr uint64_t kProbeTraceDrawABI = 0x4c554d454e090004ull;
constexpr char kProbeTraceLinesModule[] = "Features/DistanceField/LumenProbeTraceLines";
constexpr uint32_t kProbeVisualizePositionStride = 2 * sizeof(uint32_t);
constexpr uint32_t kProbeGatherResolution = 8;
constexpr uint32_t kRadianceStride = 4 * sizeof(float);
constexpr float kDefaultDistanceRange = 4.0f;
constexpr float kDefaultTraceLineWidth = 1.75f;
constexpr uint32_t kMaxProbeTraceRays = 256u;
constexpr uint32_t kProbeOriginMarkerLines = 3u;
constexpr uint32_t kMaxProbeTraceLines = kMaxProbeTraceRays + kProbeOriginMarkerLines;

struct LumenProbeVisualizeParams {
    ShaderBuffer probePositions, probeRadiance, filteredProbeRadiance, probeDistance;
    ShaderSampledImage sceneColor, historyWeight;
    ShaderStorageImage placement, traceSource, rawRadiance, filteredRadiance, hitDistance, historyWeightView;
    uint32_t width, height, probeWidth, probeHeight;
    uint32_t probeSlot, traceResolution;
    float distanceRange;
};
static_assert(sizeof(LumenProbeVisualizeParams) == 76 && offsetof(LumenProbeVisualizeParams, width) == 48);

struct CompactProbeVisualizeParams {
    LumenProbeVisualizeParams base;
    ShaderBuffer probeOrigins, probeTileAdaptiveCounts, probeTileAdaptiveIndices;
};
static_assert(sizeof(CompactProbeVisualizeParams) == 88 && offsetof(CompactProbeVisualizeParams, probeOrigins) == 76);

struct alignas(16) LumenProbeTraceLineRecord {
    float originAndLength[4];
    float directionAndSource[4];
    float colorAndAlpha[4];
};
static_assert(sizeof(LumenProbeTraceLineRecord) == 48);

struct alignas(16) LumenProbeTraceBuildParams {
    ShaderBuffer probePositions, probeRadiance, probeDistance;
    ShaderBuffer probeOrigins, probeTileAdaptiveCounts, probeTileAdaptiveIndices;
    ShaderBuffer probeTraceReadback, outLines;
    ShaderSampledImage position, normal, sceneDepth;
    uint32_t width, height, probeWidth, probeHeight;
    uint32_t cursorTileX, cursorTileY, probeSlot, traceResolution;
    uint32_t compactAtlas;
    std::array<uint32_t, 4> readbackTiles;
    float distanceRange;
    uint32_t hasCamera, padding0, padding1;
    ViewCameraConstants camera;
    float jitter[4];
};
static_assert(sizeof(LumenProbeTraceBuildParams) == 208 &&
    offsetof(LumenProbeTraceBuildParams, readbackTiles) == 80 &&
    offsetof(LumenProbeTraceBuildParams, camera) == 112);

struct alignas(16) LumenProbeTraceDrawParams {
    ShaderSampledImage sceneColor, sceneDepth;
    ShaderBuffer lines;
    uint32_t width, height, lineCount;
    float lineWidthPx;
    uint32_t hasCamera;
    ViewCameraConstants camera;
    float jitter[4];
};
static_assert(sizeof(LumenProbeTraceDrawParams) == 128 &&
    offsetof(LumenProbeTraceDrawParams, camera) == 32);

Result<std::unique_ptr<ShaderModule>> compileTraceLinesShader(Device& device, const char* entry, std::string& log)
{
    auto shader = ShaderRegistry::instance().getShader({.moduleName = kProbeTraceLinesModule,
        .entryPointName = entry, .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, log);
    if (!shader) { return makeError(shader.error()); }
    return ShaderRegistry::instance().getShaderModule(device, {.spirv = shader->spirv, .debugName = entry});
}

std::array<uint32_t, 4> resolveReadbackTiles(const RenderGraphProperties& properties, uint64_t readbackBytes,
    uint32_t probeWidth, uint32_t probeHeight, uint32_t traceResolution, uint32_t cursorTileX, uint32_t cursorTileY)
{
    const auto explicitTiles = properties.find("probeTraceReadbackTiles");
    if (explicitTiles != properties.end() && explicitTiles->is_array() && explicitTiles->size() == 4) {
        std::array<uint32_t, 4> rect{};
        bool valid = true;
        for (size_t i = 0; i < 4; ++i) {
            if (!(*explicitTiles)[i].is_number_integer() || (*explicitTiles)[i].get<int64_t>() < 0) {
                valid = false;
                break;
            }
            rect[i] = (*explicitTiles)[i].get<uint32_t>();
        }
        if (valid && rect[2] > 0u && rect[3] > 0u) {
            return rect;
        }
    }
    const uint64_t bytesPerTile = uint64_t(kLumenScreenProbeSlotsPerTile) * traceResolution * traceResolution *
        sizeof(LumenProbeTraceReadbackRecord);
    if (bytesPerTile == 0u || readbackBytes < bytesPerTile) {
        return {0u, 0u, 0u, 0u};
    }
    if (readbackBytes == bytesPerTile) {
        return {cursorTileX, cursorTileY, 1u, 1u};
    }
    if (readbackBytes == uint64_t(probeWidth) * probeHeight * bytesPerTile) {
        return {0u, 0u, probeWidth, probeHeight};
    }
    return {0u, 0u, 0u, 0u};
}

class LumenProbeVisualizePass final : public RasterPass {
public:
    RenderPassReflection reflect(const RenderGraphCompileContext& context) const override;
    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override;
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override;
    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override;
    Result<> execute(RenderGraphExecutionContext& context) override;

private:
    Device* device_ = nullptr;
    ComputeKernel kernel_;
    ComputeKernel buildLinesKernel_;
    std::unique_ptr<GraphicsPipeline> backdropPipeline_;
    std::unique_ptr<GraphicsPipeline> traceLinesPipeline_;
    std::shared_ptr<Buffer> traceLinesBuffer_;
    std::shared_ptr<bool> frozenTraceLinesValid_ = std::make_shared<bool>(false);
    bool compactAtlas_ = false;
    bool compactFilteredRadiance_ = false;
};

RenderPassReflection LumenProbeVisualizePass::reflect(const RenderGraphCompileContext& context) const
{
    using Access = RenderGraphResourceAccess;
    RenderPassReflection reflection;
    const uint64_t tileCount = uint64_t(lumenScreenProbeTiles(context.width)) * lumenScreenProbeTiles(context.height);
    const bool compactAtlas = properties().value("compactProbeAtlas", RenderGraphProperties(false)) == true;
    const auto filteredRadianceStride = properties().value("compactFilteredRadiance", RenderGraphProperties(false)) == true ?
        kLumenFilteredProbeRGBStride : kRadianceStride;
    const uint64_t probeCount = compactAtlas ? tileCount : tileCount * kLumenScreenProbeSlotsPerTile;
    reflection.addBufferInput("probePositions", "Final Gather probe pixel positions in atlas order")
        .buffer(probeCount * kProbeVisualizePositionStride, kProbeVisualizePositionStride)
        .storageRead().stageAccess(Access::BufferStorageRead);
    if (compactAtlas) {
        reflection.addBufferInput("probeOrigins", "Logical tile and candidate slot for each packed probe")
            .buffer(tileCount * sizeof(uint32_t), sizeof(uint32_t))
            .storageRead().stageAccess(Access::BufferStorageRead);
        reflection.addBufferInput("probeTileAdaptiveCounts", "Number of assigned adaptive probes per tile")
            .buffer(tileCount * sizeof(uint32_t), sizeof(uint32_t))
            .storageRead().stageAccess(Access::BufferStorageRead);
        reflection.addBufferInput("probeTileAdaptiveIndices", "Indices into the adaptive atlas suffix assigned to each tile")
            .buffer(tileCount * (kLumenScreenProbeSlotsPerTile - 1u) * sizeof(uint32_t), sizeof(uint32_t))
            .storageRead().stageAccess(Access::BufferStorageRead);
    }
    reflection.addBufferInput("probeRadiance", "Unfiltered probe trace radiance and source classification")
        .buffer(0, kRadianceStride).storageRead().stageAccess(Access::BufferStorageRead);
    reflection.addBufferInput("filteredProbeRadiance", "Filtered screen probe radiance in 8×8 octahedral order")
        .buffer(probeCount * kProbeGatherResolution * kProbeGatherResolution * filteredRadianceStride, filteredRadianceStride)
        .storageRead().stageAccess(Access::BufferStorageRead);
    reflection.addBufferInput("probeDistance", "Unfiltered probe trace distances in meters")
        .buffer(0, sizeof(float)).storageRead().stageAccess(Access::BufferStorageRead);
    reflection.addTextureInput("sceneColor", "Scene-linear color behind the probe placement markers")
        .sampledRead().stageAccess(Access::TextureSampleRead).format = Format::RGBA32Sfloat;
    reflection.addTextureInput("historyWeight", "Temporal history contribution")
        .sampledRead().stageAccess(Access::TextureSampleRead).format = Format::R32Sfloat;

    // Optional VZ-4 inputs for depth-tested 3D cursor probe trace line overlay.
    reflection.addTextureInput("position", "Optional receiver world position and positive linear depth for 3D probe traces")
        .sampledRead().stageAccess(Access::TextureSampleRead).setOptional().format = Format::RGBA32Sfloat;
    reflection.addTextureInput("normal", "Optional receiver world normal for 3D probe trace origin bias")
        .sampledRead().stageAccess(Access::TextureSampleRead).setOptional().format = Format::RGBA16Sfloat;
    reflection.addTextureInput("sceneDepth", "Optional reversed-Z hardware depth buffer for depth-tested 3D probe rays")
        .sampledRead().stageAccess(Access::TextureSampleRead).setOptional().format = Format::D32Sfloat;
    reflection.addBufferInput("probeTraceReadback", "Optional 48-byte LumenProbeTraceReadback records for cursor tile 3D rays")
        .buffer(0, sizeof(LumenProbeTraceReadbackRecord))
        .storageRead().stageAccess(Access::BufferStorageRead).setOptional();

    const auto addOutput = [&](const char* name, const char* description, Format format, DisplayColorEncoding encoding) {
        auto& field = reflection.addTextureOutput(name, description)
            .storageWrite().stageAccess(Access::TextureStorageWrite)
            .transient(RenderGraphInitialization::FullOverwrite);
        field.format = format;
        field.colorEncoding = encoding;
    };
    constexpr auto diagnostic = DisplayColorEncoding::DisplayLinearRec709;
    constexpr auto radiance = DisplayColorEncoding::SceneLinear;
    addOutput("placement", "Yellow uniform and magenta adaptive screen probes", Format::RGBA8Unorm, diagnostic);
    addOutput("traceSource", "Probe trace source and miss state in octahedral lane order", Format::RGBA8Unorm, diagnostic);
    addOutput("rawRadiance", "Scene-linear unfiltered probe radiance", Format::RGBA32Sfloat, radiance);
    addOutput("filteredRadiance", "Scene-linear spatially filtered probe radiance", Format::RGBA32Sfloat, radiance);
    addOutput("hitDistance", "Stored probe distance mapped from black to white over the distance range", Format::RGBA8Unorm, diagnostic);
    addOutput("historyWeightView", "Temporal history weight as grayscale", Format::RGBA8Unorm, diagnostic);

    auto& traceOverlay = reflection.addTextureOutput("probeTraceOverlay",
        "Depth-tested 3D probe trace ray overlay for the selected cursor tile")
        .colorWrite().transient(RenderGraphInitialization::FullOverwrite);
    traceOverlay.format = Format::RGBA16Sfloat;
    traceOverlay.colorEncoding = radiance;

    auto& traceOverlayDepth = reflection.addTextureOutput("probeTraceOverlayDepth",
        "Transient reversed-Z depth buffer seeded from sceneDepth for 3D probe trace testing")
        .depthStencilWrite().transient(RenderGraphInitialization::Clear);
    traceOverlayDepth.format = Format::D32Sfloat;
    return reflection;
}

std::vector<RenderGraphRuntimeSetting> LumenProbeVisualizePass::runtimeSettings() const
{
    return {
        runtimeIntSetting("probeSlot", "Probe Slot (0 Uniform)", 0, 0, kLumenScreenProbeSlotsPerTile - 1),
        runtimeFloatSetting("distanceRange", "Distance Range (m)", kDefaultDistanceRange, 0.01f, 1000.0f),
        runtimeIntSetting("cursorTileX", "3D Trace Cursor Tile X (-1 Center)", -1, -1, 4096),
        runtimeIntSetting("cursorTileY", "3D Trace Cursor Tile Y (-1 Center)", -1, -1, 4096),
        runtimeBoolSetting("lockTraces", "Lock 3D Probe Traces", false),
        runtimeFloatSetting("traceLineWidth", "3D Trace Line Width (px)", kDefaultTraceLineWidth, 0.5f, 6.0f),
    };
}

Result<> LumenProbeVisualizePass::compile(const RenderGraphCompileContext& context, std::string& log)
{
    const auto compactAtlas = properties().value("compactProbeAtlas", RenderGraphProperties(false));
    const auto compactFilteredRadiance = properties().value("compactFilteredRadiance", RenderGraphProperties(false));
    if (!compactAtlas.is_boolean() || !compactFilteredRadiance.is_boolean()) {
        log = "Lumen probe visualization compactProbeAtlas and compactFilteredRadiance must be booleans";
        return makeError(Error::InvalidArgument);
    }
    if (compactFilteredRadiance == true && compactAtlas != true) {
        log = "Lumen probe visualization compactFilteredRadiance requires compactProbeAtlas";
        return makeError(Error::InvalidArgument);
    }
    device_ = context.device;
    compactAtlas_ = compactAtlas.get<bool>();
    compactFilteredRadiance_ = compactFilteredRadiance.get<bool>();
    std::vector<SlangMacroDefine> defines;
    if (compactAtlas_) { defines.push_back({"METALLIC_LUMEN_COMPACT_PROBE_ATLAS", "1"}); }
    if (compactFilteredRadiance_) { defines.push_back({"METALLIC_LUMEN_COMPACT_FILTERED_RADIANCE", "1"}); }
    const auto abi = compactAtlas_ ? parameterAbi<CompactProbeVisualizeParams>(kCompactProbeVisualizeABI)
        : parameterAbi<LumenProbeVisualizeParams>(kProbeVisualizeABI);
    if (auto result = ShaderRegistry::instance().getComputeKernel(*device_,
            {.moduleName = "Features/DistanceField/LumenProbeVisualize", .entryPointName = "lumenProbeVisualizeMain",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = defines},
            {.parameters = abi, .debugName = "LumenProbeVisualize"}, kernel_, log); !result) {
        return result;
    }

    if (auto result = ShaderRegistry::instance().getComputeKernel(*device_,
            {.moduleName = kProbeTraceLinesModule, .entryPointName = "lumenBuildProbeTraceLinesMain",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<LumenProbeTraceBuildParams>(kProbeTraceBuildABI),
                .debugName = "LumenBuildProbeTraceLines"}, buildLinesKernel_, log); !result) {
        return result;
    }

    auto backdropVS = compileTraceLinesShader(*device_, "lumenProbeTraceBackdropVS", log);
    if (!backdropVS) { return makeError(backdropVS.error()); }
    auto backdropFS = compileTraceLinesShader(*device_, "lumenProbeTraceBackdropFS", log);
    if (!backdropFS) { return makeError(backdropFS.error()); }
    auto backdropPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
        .vertexShader = {backdropVS->get()},
        .fragmentShader = {backdropFS->get()},
        .colorFormats = {Format::RGBA16Sfloat},
        .colorAttachmentCount = 1,
        .depthStencilFormat = Format::D32Sfloat,
        .topology = PrimitiveTopology::TriangleList,
        .rasterization = {.cullMode = CullMode::None},
        .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::Always},
        .usesBindlessHeap = true,
    });
    if (!backdropPipe) { return makeError(backdropPipe.error()); }
    backdropPipeline_ = std::move(*backdropPipe);

    auto linesVS = compileTraceLinesShader(*device_, "lumenProbeTraceLinesVS", log);
    if (!linesVS) { return makeError(linesVS.error()); }
    auto linesFS = compileTraceLinesShader(*device_, "lumenProbeTraceLinesFS", log);
    if (!linesFS) { return makeError(linesFS.error()); }
    ColorBlendState lineBlend{};
    lineBlend.attachments[0] = ColorBlendAttachmentState::alphaBlend();
    auto linesPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
        .vertexShader = {linesVS->get()},
        .fragmentShader = {linesFS->get()},
        .colorFormats = {Format::RGBA16Sfloat},
        .colorAttachmentCount = 1,
        .depthStencilFormat = Format::D32Sfloat,
        .topology = PrimitiveTopology::TriangleList,
        .rasterization = {.cullMode = CullMode::None},
        .depthStencil = {.depthTestEnable = true, .depthWriteEnable = false, .depthCompareOp = CompareOp::GreaterEqual},
        .colorBlend = lineBlend,
        .usesBindlessHeap = true,
    });
    if (!linesPipe) { return makeError(linesPipe.error()); }
    traceLinesPipeline_ = std::move(*linesPipe);

    auto lineBuffer = device_->createBuffer({
        .size = uint64_t(kMaxProbeTraceLines) * sizeof(LumenProbeTraceLineRecord),
        .structureStride = sizeof(LumenProbeTraceLineRecord),
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
        .memoryLocation = MemoryLocation::Device,
    });
    if (!lineBuffer) { return makeError(lineBuffer.error()); }
    traceLinesBuffer_ = std::move(*lineBuffer);
    *frozenTraceLinesValid_ = false;
    return {};
}

Result<> LumenProbeVisualizePass::prepare(const RenderGraphCompileContext& context, std::string& log)
{
    const auto compactAtlas = properties().value("compactProbeAtlas", RenderGraphProperties(false));
    const auto compactFilteredRadiance = properties().value("compactFilteredRadiance", RenderGraphProperties(false));
    if (device_ && (!compactAtlas.is_boolean() || compactAtlas != compactAtlas_ || !compactFilteredRadiance.is_boolean() ||
            compactFilteredRadiance != compactFilteredRadiance_)) {
        return compile(context, log);
    }
    return {};
}

Result<> LumenProbeVisualizePass::execute(RenderGraphExecutionContext& context)
{
    const auto& props = context.properties();
    const auto slot = props.find("probeSlot");
    const auto range = props.find("distanceRange");
    if ((slot != props.end() && (!slot->is_number_integer() || *slot < 0 || *slot >= kLumenScreenProbeSlotsPerTile)) ||
        (range != props.end() && !range->is_number())) {
        spdlog::error("Lumen probe visualization requires a probeSlot in [0, 8] and a numeric distanceRange");
        return makeError(Error::InvalidArgument);
    }
    const float distanceRange = props.value("distanceRange", kDefaultDistanceRange);
    if (!std::isfinite(distanceRange) || distanceRange <= 0.0f) {
        spdlog::error("Lumen probe visualization distanceRange must be positive and finite");
        return makeError(Error::InvalidArgument);
    }
    float traceLineWidth = kDefaultTraceLineWidth;
    if (const auto lw = props.find("traceLineWidth"); lw != props.end() && lw->is_number()) {
        const float v = lw->get<float>();
        if (std::isfinite(v) && v > 0.0f) { traceLineWidth = std::clamp(v, 0.5f, 8.0f); }
    }
    const bool lockTraces = props.value("lockTraces", false);

    const uint32_t probeWidth = lumenScreenProbeTiles(context.width());
    const uint32_t probeHeight = lumenScreenProbeTiles(context.height());
    const uint64_t tileCount = uint64_t(probeWidth) * probeHeight;
    const auto probePositions = context.inputBuffer("probePositions");
    const auto probeDistance = context.inputBuffer("probeDistance");
    const auto probeRadiance = context.inputBuffer("probeRadiance");
    const auto filteredProbeRadiance = context.inputBuffer("filteredProbeRadiance");
    const uint64_t probeCount = compactAtlas_ ? probePositions.desc().size / kProbeVisualizePositionStride :
        tileCount * kLumenScreenProbeSlotsPerTile;
    const uint64_t distanceBytes = probeDistance.desc().size;
    const uint64_t rayCount = distanceBytes / sizeof(float);
    uint32_t traceResolution;
    if (rayCount == probeCount * 8 * 8) {
        traceResolution = 8;
    } else if (rayCount == probeCount * 16 * 16) {
        traceResolution = 16;
    } else {
        spdlog::error("Lumen probe visualization requires an 8×8 or 16×16 trace buffer for every probe slot");
        return makeError(Error::InvalidArgument);
    }
    if (distanceBytes != rayCount * sizeof(float) || probeRadiance.desc().size != rayCount * kRadianceStride ||
        (compactAtlas_ && (probeDistance.desc().structureStride != sizeof(float) ||
            probeRadiance.desc().structureStride != kRadianceStride))) {
        spdlog::error("Lumen probe visualization requires corresponding trace distance and radiance buffers");
        return makeError(Error::InvalidArgument);
    }

    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }
    auto& commands = context.commandBuffer();
    auto* frame = RenderFrameContext::from(commands);

    using Access = RenderGraphResourceAccess;
    std::vector<RenderGraphStageUse> diagUses{
        {"probePositions", Access::BufferStorageRead},
        {"probeRadiance", Access::BufferStorageRead},
        {"filteredProbeRadiance", Access::BufferStorageRead},
        {"probeDistance", Access::BufferStorageRead},
        {"sceneColor", Access::TextureSampleRead},
        {"historyWeight", Access::TextureSampleRead},
        {"placement", Access::TextureStorageWrite},
        {"traceSource", Access::TextureStorageWrite},
        {"rawRadiance", Access::TextureStorageWrite},
        {"filteredRadiance", Access::TextureStorageWrite},
        {"hitDistance", Access::TextureStorageWrite},
        {"historyWeightView", Access::TextureStorageWrite},
    };

    ParameterWriter diagWriter(*device_, **registry, frame);
    const auto storage = [&](const char* name) { return diagWriter.storageImageHandle(context.outputTexture(name).view()); };
    const uint32_t probeSlot = props.value("probeSlot", 0u);
    const LumenProbeVisualizeParams params{
        .probePositions = diagWriter.buffer(probePositions.buffer()),
        .probeRadiance = diagWriter.buffer(probeRadiance.buffer()),
        .filteredProbeRadiance = diagWriter.buffer(filteredProbeRadiance.buffer()),
        .probeDistance = diagWriter.buffer(probeDistance.buffer()),
        .sceneColor = diagWriter.sampledImageHandle(context.inputTexture("sceneColor").view()),
        .historyWeight = diagWriter.sampledImageHandle(context.inputTexture("historyWeight").view()),
        .placement = storage("placement"), .traceSource = storage("traceSource"),
        .rawRadiance = storage("rawRadiance"), .filteredRadiance = storage("filteredRadiance"),
        .hitDistance = storage("hitDistance"), .historyWeightView = storage("historyWeightView"),
        .width = context.width(), .height = context.height(), .probeWidth = probeWidth, .probeHeight = probeHeight,
        .probeSlot = probeSlot, .traceResolution = traceResolution, .distanceRange = distanceRange,
    };

    BufferHandle origins{}, counts{}, indices{};
    const auto encodeDiag = [&]() -> Result<EncodedParameters> {
        if (!compactAtlas_) { return diagWriter.encode(params, kProbeVisualizeABI); }
        origins = context.inputBuffer("probeOrigins");
        counts = context.inputBuffer("probeTileAdaptiveCounts");
        indices = context.inputBuffer("probeTileAdaptiveIndices");
        const auto matches = [](const BufferDesc& desc, uint64_t elements, uint32_t stride) {
            return desc.size == elements * stride && desc.structureStride == stride;
        };
        const uint32_t filteredRadianceStride = compactFilteredRadiance_ ? kLumenFilteredProbeRGBStride : kRadianceStride;
        if (probeCount < tileCount || probeCount > tileCount * kLumenScreenProbeSlotsPerTile ||
            !matches(probePositions.desc(), probeCount, kProbeVisualizePositionStride) ||
            !matches(filteredProbeRadiance.desc(), probeCount * kProbeGatherResolution * kProbeGatherResolution,
                filteredRadianceStride) ||
            !matches(origins.desc(), probeCount, sizeof(uint32_t)) ||
            !matches(counts.desc(), tileCount, sizeof(uint32_t)) ||
            !matches(indices.desc(), tileCount * (kLumenScreenProbeSlotsPerTile - 1u), sizeof(uint32_t))) {
            spdlog::error("Lumen probe visualization requires matching packed atlas positions, tile lists and radiance buffers");
            return makeError(Error::InvalidArgument);
        }
        diagUses.push_back({"probeOrigins", Access::BufferStorageRead});
        diagUses.push_back({"probeTileAdaptiveCounts", Access::BufferStorageRead});
        diagUses.push_back({"probeTileAdaptiveIndices", Access::BufferStorageRead});
        return diagWriter.encode(CompactProbeVisualizeParams{params,
            diagWriter.buffer(origins.buffer()), diagWriter.buffer(counts.buffer()), diagWriter.buffer(indices.buffer())},
            kCompactProbeVisualizeABI);
    };
    const auto diagEncoded = encodeDiag();
    if (!diagEncoded) { return makeError(diagEncoded.error()); }

    const auto readTileCoord = [&](const char* key, uint32_t limit) -> uint32_t {
        if (limit == 0u) { return 0u; }
        const auto it = props.find(key);
        if (it != props.end() && it->is_number_integer()) {
            const int64_t value = it->get<int64_t>();
            if (value >= 0) { return static_cast<uint32_t>(std::min<int64_t>(value, int64_t(limit) - 1)); }
        }
        return limit / 2u;
    };
    const uint32_t cursorTileX = readTileCoord("cursorTileX", probeWidth);
    const uint32_t cursorTileY = readTileCoord("cursorTileY", probeHeight);

    const auto* view = context.viewConstants();
    const auto positionTex = context.inputTexture("position");
    const auto normalTex = context.inputTexture("normal");
    const auto sceneDepthTex = context.inputTexture("sceneDepth");
    const auto readbackBuf = context.inputBuffer("probeTraceReadback");
    const bool rebuildTraceLines = !lockTraces || !*frozenTraceLinesValid_;

    std::vector<RenderGraphStageUse> buildUses;
    std::optional<EncodedParameters> buildEncoded;
    if (rebuildTraceLines) {
        buildUses = {
            {"probePositions", Access::BufferStorageRead},
            {"probeRadiance", Access::BufferStorageRead},
            {"probeDistance", Access::BufferStorageRead},
            {"traceLines", Access::BufferStorageWrite},
        };
        ParameterWriter buildWriter(*device_, **registry, frame);
        LumenProbeTraceBuildParams buildParams{};
        buildParams.probePositions = buildWriter.buffer(probePositions.buffer());
        buildParams.probeRadiance = buildWriter.buffer(probeRadiance.buffer());
        buildParams.probeDistance = buildWriter.buffer(probeDistance.buffer());
        if (compactAtlas_) {
            buildParams.probeOrigins = buildWriter.buffer(origins.buffer());
            buildParams.probeTileAdaptiveCounts = buildWriter.buffer(counts.buffer());
            buildParams.probeTileAdaptiveIndices = buildWriter.buffer(indices.buffer());
            buildUses.push_back({"probeOrigins", Access::BufferStorageRead});
            buildUses.push_back({"probeTileAdaptiveCounts", Access::BufferStorageRead});
            buildUses.push_back({"probeTileAdaptiveIndices", Access::BufferStorageRead});
        }
        if (readbackBuf.valid()) {
            buildParams.probeTraceReadback = buildWriter.buffer(readbackBuf.buffer());
            buildParams.readbackTiles = resolveReadbackTiles(props, readbackBuf.desc().size,
                probeWidth, probeHeight, traceResolution, cursorTileX, cursorTileY);
            buildUses.push_back({"probeTraceReadback", Access::BufferStorageRead});
        }
        buildParams.outLines = buildWriter.buffer(traceLinesBuffer_.get());
        if (positionTex.valid()) {
            buildParams.position = buildWriter.sampledImageHandle(positionTex.view());
            buildUses.push_back({"position", Access::TextureSampleRead});
        }
        if (normalTex.valid()) {
            buildParams.normal = buildWriter.sampledImageHandle(normalTex.view());
            buildUses.push_back({"normal", Access::TextureSampleRead});
        }
        if (sceneDepthTex.valid()) {
            buildParams.sceneDepth = buildWriter.sampledImageHandle(sceneDepthTex.view());
            buildUses.push_back({"sceneDepth", Access::TextureSampleRead});
        }
        buildParams.width = context.width();
        buildParams.height = context.height();
        buildParams.probeWidth = probeWidth;
        buildParams.probeHeight = probeHeight;
        buildParams.cursorTileX = cursorTileX;
        buildParams.cursorTileY = cursorTileY;
        buildParams.probeSlot = probeSlot;
        buildParams.traceResolution = traceResolution;
        buildParams.compactAtlas = compactAtlas_ ? 1u : 0u;
        buildParams.distanceRange = distanceRange;
        buildParams.hasCamera = view != nullptr ? 1u : 0u;
        if (view != nullptr) {
            buildParams.camera = view->current;
            if (view->frame[2] != 0u) {
                buildParams.jitter[0] = view->jitter[0];
                buildParams.jitter[1] = view->jitter[1];
            }
        }
        auto encoded = buildWriter.encode(buildParams, kProbeTraceBuildABI);
        if (!encoded) { return makeError(encoded.error()); }
        buildEncoded = std::move(*encoded);
    }

    std::vector<RenderGraphStageUse> drawUses{
        {"sceneColor", Access::TextureSampleRead},
        {"traceLines", Access::BufferStorageRead},
        {"probeTraceOverlay", Access::TextureColorWrite},
        {"probeTraceOverlayDepth", Access::TextureDepthStencilWrite},
    };
    ParameterWriter drawWriter(*device_, **registry, frame);
    LumenProbeTraceDrawParams drawParams{};
    drawParams.sceneColor = drawWriter.sampledImageHandle(context.inputTexture("sceneColor").view());
    if (sceneDepthTex.valid()) {
        drawParams.sceneDepth = drawWriter.sampledImageHandle(sceneDepthTex.view());
        drawUses.push_back({"sceneDepth", Access::TextureSampleRead});
    }
    drawParams.lines = drawWriter.buffer(traceLinesBuffer_.get());
    drawParams.width = context.width();
    drawParams.height = context.height();
    drawParams.lineCount = kMaxProbeTraceLines;
    drawParams.lineWidthPx = traceLineWidth;
    drawParams.hasCamera = view != nullptr ? 1u : 0u;
    if (view != nullptr) {
        drawParams.camera = view->current;
        if (view->frame[2] != 0u) {
            drawParams.jitter[0] = view->jitter[0];
            drawParams.jitter[1] = view->jitter[1];
        }
    }
    const auto drawEncoded = drawWriter.encode(drawParams, kProbeTraceDrawABI);
    if (!drawEncoded) { return makeError(drawEncoded.error()); }

    const auto lineSlice = traceLinesBuffer_->slice({});
    if (!lineSlice) { return makeError(lineSlice.error()); }
    const RenderGraphBufferImport imports[]{{
        .name = "traceLines",
        .buffer = *lineSlice,
        .access = Access::BufferStorageReadWrite,
    }};

    const auto overlayTex = context.outputTexture("probeTraceOverlay");
    const auto overlayDepthTex = context.outputTexture("probeTraceOverlayDepth");

    std::vector<RenderGraphStage> stages;
    stages.reserve(3);
    stages.push_back({"Visualize screen probes", diagUses, [&](CommandBuffer& cmd) {
        return kernel_.dispatch(cmd, *diagEncoded, (params.width + 7u) / 8u, (params.height + 7u) / 8u);
    }, RenderGraphPassKind::Compute});
    if (rebuildTraceLines) {
        stages.push_back({"Build 3D probe trace lines", buildUses, [&](CommandBuffer& cmd) {
            return buildLinesKernel_.dispatch(cmd, *buildEncoded, (kMaxProbeTraceLines + 63u) / 64u, 1u);
        }, RenderGraphPassKind::Compute});
    }
    stages.push_back({"Render 3D probe trace overlay", drawUses, [&](CommandBuffer& cmd) -> Result<> {
        const Rect renderArea{0, 0, context.width(), context.height()};
        const RenderingAttachmentDesc colorAttachment{
            .view = overlayTex.view(),
            .layout = TextureLayout::ColorAttachment,
            .loadOp = LoadOp::Clear,
            .storeOp = StoreOp::Store,
            .clearColor = ColorValue{0.0f, 0.0f, 0.0f, 1.0f},
        };
        const RenderingAttachmentDesc depthAttachment{
            .view = overlayDepthTex.view(),
            .layout = TextureLayout::DepthStencilAttachment,
            .loadOp = LoadOp::Clear,
            .storeOp = StoreOp::DontCare,
            .clearDepth = 0.0f,
        };
        if (auto r = cmd.beginRendering(RenderingDesc{
                .renderArea = renderArea,
                .colorAttachments = {&colorAttachment, 1},
                .depthStencilAttachment = &depthAttachment,
            }); !r) {
            return r;
        }
        Result<> result = cmd.setViewport({0.0f, 0.0f, float(context.width()), float(context.height()), 0.0f, 1.0f});
        if (result) { cmd.setScissor(renderArea); }
        if (result) { result = drawEncoded->bindResources(cmd); }
        const auto root = drawEncoded->root();
        if (result) { result = cmd.bindExecution(backdropPipeline_->execution(), &root, sizeof(root)); }
        if (result) { result = cmd.draw(3u); }
        if (result && drawParams.hasCamera != 0u) {
            result = cmd.bindExecution(traceLinesPipeline_->execution(), &root, sizeof(root));
            if (result) { result = cmd.draw(kMaxProbeTraceLines * 6u); }
        }
        cmd.endRendering();
        return result;
    }, RenderGraphPassKind::Raster});

    if (auto result = context.executeStages(stages, imports); !result) {
        return result;
    }
    if (auto result = commands.retainResource(traceLinesBuffer_); !result) {
        return result;
    }
    if (rebuildTraceLines) {
        const bool wasValid = *frozenTraceLinesValid_;
        if (auto result = commands.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
                [valid = frozenTraceLinesValid_] { *valid = true; },
                [valid = frozenTraceLinesValid_, wasValid] { *valid = wasValid; })); !result) {
            return result;
        }
    }
    return {};
}

} // namespace

std::unique_ptr<RenderGraphPass> createLumenProbeVisualizePass()
{
    return std::make_unique<LumenProbeVisualizePass>();
}

} // namespace metallic::render::builtin_pass
