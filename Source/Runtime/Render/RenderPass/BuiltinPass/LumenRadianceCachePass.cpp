#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenGlobalTraceBindings.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenLightingHistory.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenScreenProbePlacement.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenSky.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Environment/CelestialLighting.h"
#include "Runtime/Render/GAPI/CommandSubmission.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/Scene.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <deque>
#include <initializer_list>

namespace metallic::render::builtin_pass {
namespace {

constexpr uint64_t kUpdateABI = 0x4c554d454e05000bull;
constexpr uint64_t kRadianceCacheTraceABI = 0x4c554d454e05000eull;
constexpr uint64_t kCompactMarkABI = 0x4c554d454e05000cull;
constexpr uint64_t kPriorityABI = 0x4c554d454e05000dull;
constexpr uint64_t kExtraMarkABI = 0x4c554d454e050009ull;
constexpr uint32_t kGlobalLightingTraceBudgetScale = 4;
constexpr uint32_t kRadianceCacheMaxClipmaps = 6;
constexpr uint32_t kTraceGroupEdge = 8;
constexpr uint32_t kUpdateThreads = 64;
constexpr uint32_t kUpdateStateWords = 34;
constexpr uint32_t kDefaultTempAtlasDownsampleFactor = 6;
constexpr uint32_t kMaxTempAtlasDownsampleFactor = 64;
constexpr uint32_t kGenerateTilesDispatchSlot = 0;
constexpr uint32_t kAllocatedProbesDispatchSlot = 1;
constexpr uint32_t kTraceDispatchSlot = 2;
constexpr uint32_t kFilterDispatchSlotBase = 3;
constexpr uint32_t kProbePositionStride = 2 * sizeof(uint32_t);
constexpr uint64_t kMaxAtlasBufferBytes = 128ull * 1024 * 1024;

struct RadianceCacheClipmap {
    std::array<float, 4> cornerAndCellSize;
    std::array<float, 4> traceSettings;
    std::array<uint32_t, 4> layout;
};
static_assert(sizeof(RadianceCacheClipmap) == 48);

struct RadianceCacheUpdateParams {
    ShaderSampledImage position;
    ShaderBuffer screenProbePositions, clipmaps, previousClipmaps, indirection;
    ShaderBuffer previousAllocatedProbeData, allocatedProbeData;
    ShaderBuffer freeList, probeFrames, updateState, traceData, indirectArgs;
    uint32_t gridResolution, clipmapCount, maxProbes, screenProbeCount;
    uint32_t frameNumber, historyValid, probeTraceBudget, probeResolution;
    std::array<float, 3> cameraPosition;
    uint32_t historyFirstFrame;
    uint32_t maxProbesToTrace, tempProbeCapacity, filterBatchCount;
};
static_assert(sizeof(RadianceCacheUpdateParams) == 108 &&
    offsetof(RadianceCacheUpdateParams, allocatedProbeData) == 24 &&
    offsetof(RadianceCacheUpdateParams, maxProbesToTrace) == 96 &&
    offsetof(RadianceCacheUpdateParams, tempProbeCapacity) == 100 &&
    offsetof(RadianceCacheUpdateParams, filterBatchCount) == 104);

struct CompactRadianceCacheMarkParams {
    RadianceCacheUpdateParams update;
    ShaderBuffer adaptiveCount;
    uint32_t uniformCount;
};
static_assert(sizeof(CompactRadianceCacheMarkParams) == 116 &&
    offsetof(CompactRadianceCacheMarkParams, adaptiveCount) == 108);

struct RadianceCachePriorityParams {
    ShaderBuffer updateState, indirectArgs;
    uint32_t probeTraceBudget, globalLightingChanged, maxProbes;
};
static_assert(sizeof(RadianceCachePriorityParams) == 20 &&
    offsetof(RadianceCachePriorityParams, indirectArgs) == 4 &&
    offsetof(RadianceCachePriorityParams, maxProbes) == 16);

struct ExtraRadianceCacheMarkParams {
    ShaderSampledImage extraPosition;
    ShaderBuffer clipmaps, indirection, updateState;
    uint32_t width, height, gridResolution, clipmapCount;
};
static_assert(sizeof(ExtraRadianceCacheMarkParams) == 32);

struct RadianceCacheTraceParams {
    ShaderLumenGlobalTraceBindings scene;
    LumenSkyParameters sky;
    ShaderBuffer clipmaps, indirection, traceData, updateState;
    ShaderBuffer traceTiles, indirectArgs, rawAtlas, filteredAtlas;
    ShaderStorageImage radianceAtlas;
    uint32_t gdfClipmapCount;
    std::array<float, 3> cameraPosition;
    float maxTraceDistance;
    ShaderBuffer directionHistory;
    uint32_t frameNumber;
    ShaderSampledImage cardAlbedo;
    ShaderBuffer continuationHistory;
    float continuationProbability;
    uint32_t maxProbesToTrace;
    uint32_t probeTraceOffset;
};
static_assert(sizeof(RadianceCacheTraceParams) == 144 &&
    offsetof(RadianceCacheTraceParams, maxProbesToTrace) == 136 &&
    offsetof(RadianceCacheTraceParams, probeTraceOffset) == 140);

struct RadianceCacheLayout {
    uint32_t gridResolution = 48;
    uint32_t clipmapCount = 4;
    uint32_t probeResolution = 32;
    uint32_t atlasProbesPerAxis = 128;
    uint32_t traceBudget = 100;
    uint32_t tempAtlasDownsampleFactor = kDefaultTempAtlasDownsampleFactor;
    float worldExtent = 25.0f;
    float maxTraceDistance = 200.0f;

    uint32_t gridCells() const { return gridResolution * gridResolution * gridResolution * clipmapCount; }
    uint32_t probeCapacity() const { return atlasProbesPerAxis * atlasProbesPerAxis; }
    uint32_t tempProbeCapacity() const
    {
        const uint32_t downsampled = (probeCapacity() + tempAtlasDownsampleFactor - 1u) / tempAtlasDownsampleFactor;
        const uint64_t budgetCapacity = uint64_t(traceBudget) * 4u;
        const uint64_t desired = std::max<uint64_t>({downsampled, budgetCapacity, 1u});
        return uint32_t(std::min<uint64_t>(probeCapacity(), desired));
    }
    uint32_t maxFilterBatches() const { return (probeCapacity() + tempProbeCapacity() - 1u) / tempProbeCapacity(); }
    uint32_t indirectDispatchCount() const { return kFilterDispatchSlotBase + 2u * maxFilterBatches(); }
    uint32_t borderedAtlasEdge() const { return (probeResolution + 2) * atlasProbesPerAxis; }
    uint64_t atlasTexels() const { return uint64_t(probeCapacity()) * probeResolution * probeResolution; }
    uint64_t tempAtlasTexels() const { return uint64_t(tempProbeCapacity()) * probeResolution * probeResolution; }
    uint64_t maxTraceTiles() const
    {
        // UE6 dropped Level-2 supersampling; probes trace at most full probeResolution.
        const uint32_t tilesPerAxis = (probeResolution + kTraceGroupEdge - 1u) / kTraceGroupEdge;
        return uint64_t(probeCapacity()) * tilesPerAxis * tilesPerAxis;
    }
};

std::optional<RadianceCacheLayout> readRadianceCacheLayout(const RenderGraphProperties& properties)
{
    try {
        for (const auto* name : {"gridResolution", "clipmapCount", "probeResolution", "atlasProbesPerAxis",
                 "traceBudget", "tempAtlasDownsampleFactor"}) {
            const auto value = properties.find(name);
            if (value != properties.end() && (!value->is_number_integer() || value->get<int64_t>() < 0 ||
                    uint64_t(value->get<int64_t>()) > UINT32_MAX)) {
                return std::nullopt;
            }
        }
        RadianceCacheLayout layout{
            .gridResolution = properties.value("gridResolution", 48u),
            .clipmapCount = properties.value("clipmapCount", 4u),
            .probeResolution = properties.value("probeResolution", 32u),
            .atlasProbesPerAxis = properties.value("atlasProbesPerAxis", 128u),
            .traceBudget = properties.value("traceBudget", 100u),
            .tempAtlasDownsampleFactor = properties.value("tempAtlasDownsampleFactor", kDefaultTempAtlasDownsampleFactor),
            .worldExtent = properties.value("worldExtent", 25.0f),
            .maxTraceDistance = properties.value("maxTraceDistance", 200.0f),
        };
        if (layout.gridResolution < 2 || layout.gridResolution > 128 || layout.clipmapCount == 0 ||
            layout.clipmapCount > kRadianceCacheMaxClipmaps || !std::has_single_bit(layout.probeResolution) ||
            layout.probeResolution < kTraceGroupEdge || layout.probeResolution > 64 ||
            !std::has_single_bit(layout.atlasProbesPerAxis) || layout.atlasProbesPerAxis > 128 ||
            layout.tempAtlasDownsampleFactor < 1 || layout.tempAtlasDownsampleFactor > kMaxTempAtlasDownsampleFactor ||
            layout.atlasTexels() * 2u * sizeof(uint32_t) > kMaxAtlasBufferBytes ||
            layout.gridCells() > UINT16_MAX * kUpdateThreads ||
            layout.traceBudget > UINT32_MAX / kGlobalLightingTraceBudgetScale ||
            !std::isfinite(layout.worldExtent) || layout.worldExtent <= 0.0f ||
            !std::isfinite(layout.maxTraceDistance) || layout.maxTraceDistance <= 0.05f || layout.maxTraceDistance > 65504.0f) {
            return std::nullopt;
        }
        return layout;
    } catch (const RenderGraphProperties::exception&) {
        return std::nullopt;
    }
}

std::array<RadianceCacheClipmap, kRadianceCacheMaxClipmaps> makeClipmaps(const RadianceCacheLayout& layout,
    const std::array<float, 3>& eye)
{
    std::array<RadianceCacheClipmap, kRadianceCacheMaxClipmaps> clipmaps{};
    // UE 5.7.4 FClipmapGeometry and UpdateRadianceCacheState.
    const double levelZeroCellSize = double(layout.worldExtent * 2.0f) / layout.gridResolution;
    for (uint32_t level = 0; level < layout.clipmapCount; ++level) {
        const double cellSize = std::ldexp(levelZeroCellSize, int(level));
        const double gridSize = cellSize * layout.gridResolution;
        auto& clipmap = clipmaps[level];
        for (size_t axis = 0; axis < 3; ++axis) {
            const double snapped = std::floor(double(eye[axis]) / cellSize) * cellSize;
            clipmap.cornerAndCellSize[axis] = float((snapped - 0.5 * cellSize) - gridSize / 2.0);
        }
        clipmap.cornerAndCellSize[3] = float(cellSize);
        clipmap.traceSettings = {float(std::sqrt(cellSize * cellSize + cellSize * cellSize + cellSize * cellSize)),
            1.0f, 1.5f, 0.0f};
        clipmap.layout = {layout.gridResolution, layout.clipmapCount, layout.probeResolution, layout.atlasProbesPerAxis};
    }
    return clipmaps;
}

struct CacheContent {
    uint64_t sceneIdentity, sceneContent, transform, visibility, nonSunLighting, environment;
    bool operator==(const CacheContent&) const = default;
};

struct SunLightingSample {
    const RenderWorld* world = nullptr;
    const scene::Scene* scene = nullptr;
    uint64_t sceneLifetime = 0;
    float maximum = 0.0f;
    std::array<float, 7> effectiveLight{};
    uint32_t flags = 0;
};

class LumenRadianceCachePass final : public ComputePass {
public:
    std::optional<RenderGraphExternalDomainContract> externalDomainContract() const override
    {
        return RenderGraphExternalDomainContract{
            .domainName = "render.pass.lumen-radiance-cache",
            .ownership = RenderGraphResourceOwnership::ExternallyOwned,
            .hasUndeclaredImplicitAccesses = true,
            .conservativeReason = "Persistent cacheIndirection, probe atlas, probeFrames, freeList, and indirectArgs remain conservative; allocatedProbeData history is declaratively TemporalOwned",
        };
    }
    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{EnvironmentLightingSubsystem::kSubsystemId};
        return required;
    }
    Result<> declareResourceRequests(const RenderGraphResourceRequestContext& context,
        RenderGraphResourceRequestBuilder& builder, std::string& log) override
    {
        return declareLumenSky(context, builder, log);
    }
    RenderPassReflection reflect(const RenderGraphCompileContext& context) const override;
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override;
    Result<> execute(RenderGraphExecutionContext& context) override;

private:
    Device* device_ = nullptr;
    RadianceCacheLayout layout_;
    bool compactProbeAtlas_ = false;
    bool progressiveAccumulation_ = false;
    bool sparseContinuation_ = false;
    float continuationProbability_ = 0.30f;
    std::optional<CacheContent> previousContent_;
    std::shared_ptr<SubmissionTransaction> previousSubmission_;
    SunLightingSample recordedSunLighting_;
    std::optional<SunLightingSample> submittedSunLighting_;
    std::array<RadianceCacheClipmap, kRadianceCacheMaxClipmaps> previousClipmaps_{};
    uint64_t previousFrame_ = 0;
    uint32_t historyFirstFrame_ = 0;
    ComputeKernel place_, clear_, clearValid_, clearState_, mark_, markExtra_, remap_, allocate_, priority_, select_, setupArgs_, maskStale_;
    ComputeKernel generateTiles_, traceArgs_, trace_, filter_, borders_;
};

RenderPassReflection LumenRadianceCachePass::reflect(const RenderGraphCompileContext& context) const
{
    const auto layout = readRadianceCacheLayout(properties()).value_or(RadianceCacheLayout{});
    RenderPassReflection reflection;
    reflectLumenGlobalTraceInputs(reflection);
    const auto sparse = properties().find("sparseContinuation");
    const bool sparseContinuation = sparse != properties().end() && *sparse == true;
    auto& cardDirect = reflection.addTextureInput("cardDirectRadiance", "Surface Cache direct outgoing radiance and emission")
        .sampledRead().setOptional(!sparseContinuation);
    cardDirect.format = Format::RGBA16Sfloat;
    cardDirect.matchOutputExtent = false;
    auto& cardAlbedo = reflection.addTextureInput("cardAlbedo", "Surface Cache encoded diffuse albedo")
        .sampledRead().setOptional(!sparseContinuation);
    cardAlbedo.format = Format::RGBA8Unorm;
    cardAlbedo.matchOutputExtent = false;
    auto& position = reflection.addTextureInput("position", "Receiver world position and depth").sampledRead();
    position.format = Format::RGBA32Sfloat;
    position.matchOutputExtent = false;
    auto& extraPosition = reflection.addTextureInput("extraPosition",
        "Optional non-opaque receiver world positions (e.g. hair strands, translucency) to mark world probes")
        .sampledRead().setOptional();
    extraPosition.format = Format::RGBA32Sfloat;
    extraPosition.matchOutputExtent = false;
    if (properties().value("prepareReflectionInputs", RenderGraphProperties(false)) == true) {
        // Establish the shared sampled layouts at the graphics boundary before
        // Gather and Reflections branch. The cache shaders do not sample these inputs.
        const auto sampledInput = [&](const char* name, const char* description, Format format) {
            auto& field = reflection.addTextureInput(name, description).sampledRead();
            field.format = format;
            field.matchOutputExtent = false;
        };
        sampledInput("reflectionSpecular", "Shared specular receivers", Format::RGBA16Sfloat);
        sampledInput("reflectionPreviousPosition", "Shared previous receiver positions", Format::RGBA32Sfloat);
        sampledInput("reflectionPreviousDepth", "Shared previous screen depth", Format::R32Sfloat);
        sampledInput("reflectionPreviousColor", "Shared previous screen color", Format::RGBA32Sfloat);
    }
    const auto compact = properties().find("compactProbeAtlas");
    if (compact != properties().end() && *compact == true) {
        reflection.addBufferInput("probePositions", "Shared compact screen probe positions")
            .buffer(0, kProbePositionStride).storageRead();
        reflection.addBufferInput("probeAdaptiveCount", "Attempted adaptive allocations for shared placement")
            .buffer(sizeof(uint32_t), sizeof(uint32_t)).storageRead();
    } else {
        auto& normal = reflection.addTextureInput("normal", "Receiver shading normal").sampledRead();
        normal.format = Format::RGBA16Sfloat;
        normal.matchOutputExtent = false;
        const uint64_t placements = uint64_t(lumenScreenProbeTiles(context.width)) *
            lumenScreenProbeTiles(context.height) * kLumenScreenProbeSlotsPerTile;
        reflection.addBufferOutput("placedProbes", "Uniform and adaptive screen probe positions")
            .buffer(placements * kProbePositionStride, kProbePositionStride).storageReadWrite()
            .transient(RenderGraphInitialization::FullOverwrite);
    }
    for (const auto* name : {"cacheClipmaps", "previousClipmaps"}) {
        reflection.addBufferOutput(name, "Camera-centered radiance cache clipmap descriptors")
            .buffer(layout.clipmapCount * sizeof(RadianceCacheClipmap), sizeof(RadianceCacheClipmap)).transferWrite()
            .stageAccess(RenderGraphResourceAccess::BufferStorageRead);
    }
    const auto addBuffer = [&](const char* name, const char* description, uint64_t count, uint32_t stride) -> RenderGraphField& {
        return reflection.addBufferOutput(name, description).buffer(count * stride, stride).storageReadWrite();
    };
    addBuffer("cacheIndirection", "World probe cell to physical atlas slot", layout.gridCells(), 4).bufferLayout("u32");
    reflection.addBufferInput("previousAllocatedProbeData", "Last frame's resident world probe descriptors")
        .buffer(uint64_t(layout.probeCapacity()) * 8u, 8).storageRead()
        .temporalRead("allocatedProbeData", -1, /*graphOwned=*/true);
    reflection.addBufferOutput("allocatedProbeData", "Resident world probe descriptors for sparse 1D maintenance")
        .buffer(uint64_t(layout.probeCapacity()) * 8u, 8).storageReadWrite()
        .temporalWrite("allocatedProbeData", /*graphOwned=*/true);
    addBuffer("freeList", "Freed atlas slots", layout.probeCapacity(), 4);
    addBuffer("probeFrames", "Last traced and last used frame per slot", layout.probeCapacity(), 8);
    addBuffer("updateState", "Allocators, update budget, priority histogram and residency counters", kUpdateStateWords, 4)
        .bufferLayout("u32");
    addBuffer("traceData", "Selected world-space probes and packed tracing state", layout.probeCapacity(), 16);
    addBuffer("traceTiles", "Compacted directional trace tiles", layout.maxTraceTiles(), 8);
    addBuffer("indirectArgs", "Per-stage dispatch arguments", uint64_t(layout.indirectDispatchCount()) * 3u, 4)
        .stageAccess(RenderGraphResourceAccess::BufferIndirectRead);
    addBuffer("rawAtlas", "Unfiltered directional radiance and latest hit distance in FP16", layout.atlasTexels(), 8);
    if (properties().value("progressiveAccumulation", RenderGraphProperties(false)) == true) {
        addBuffer("directionHistory", "Effective sample count and hit class per world probe direction", layout.atlasTexels(), 4)
            .bufferLayout("u32");
    }
    if (sparseContinuation) {
        addBuffer("continuationHistory", "Indirect radiance and effective sample count per direction", layout.atlasTexels(), 8);
    }
    addBuffer("filteredAtlas", "Compact spatially filtered probe radiance", layout.tempAtlasTexels(), 8);
    auto& radiance = reflection.addTextureOutput("cacheRadiance", "Persistent bordered directional radiance atlas")
        .texture2D(layout.borderedAtlasEdge(), layout.borderedAtlasEdge()).storageWrite();
    radiance.format = Format::RGBA16Sfloat;
    radiance.colorEncoding = DisplayColorEncoding::SceneLinear;
    return reflection;
}

Result<> LumenRadianceCachePass::compile(const RenderGraphCompileContext& context, std::string& log)
{
    const auto layout = readRadianceCacheLayout(properties());
    if (!layout) {
        log = "Invalid Lumen Radiance Cache clipmap layout, atlas size, distance or update budget";
        return makeError(Error::InvalidArgument);
    }
    const auto compact = properties().find("compactProbeAtlas");
    if (compact != properties().end() && !compact->is_boolean()) {
        log = "Lumen Radiance Cache compactProbeAtlas must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto progressive = properties().find("progressiveAccumulation");
    if (progressive != properties().end() && !progressive->is_boolean()) {
        log = "Lumen Radiance Cache progressiveAccumulation must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto sparse = properties().find("sparseContinuation");
    if (sparse != properties().end() && !sparse->is_boolean()) {
        log = "Lumen Radiance Cache sparseContinuation must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto probability = properties().find("continuationProbability");
    if (probability != properties().end() && (!probability->is_number() ||
        !std::isfinite(probability->get<double>()) || *probability < 0 || *probability > 1)) {
        log = "Lumen Radiance Cache continuationProbability must be a finite number in [0, 1]";
        return makeError(Error::InvalidArgument);
    }
    device_ = context.device;
    layout_ = *layout;
    compactProbeAtlas_ = compact != properties().end() && *compact == true;
    progressiveAccumulation_ = progressive != properties().end() && *progressive == true;
    sparseContinuation_ = sparse != properties().end() && *sparse == true;
    continuationProbability_ = properties().value("continuationProbability", 0.30f);
    if (progressiveAccumulation_ && sparseContinuation_) {
        log = "Lumen Radiance Cache progressiveAccumulation and sparseContinuation require separate direct history";
        return makeError(Error::InvalidArgument);
    }
    // A cache rebuild ends residency without creating a new Sun lighting change.
    previousContent_.reset();
    const std::array historyDefines{SlangMacroDefine{"METALLIC_LUMEN_WRC_HISTORY", "1"},
        SlangMacroDefine{sparseContinuation_ ? "METALLIC_LUMEN_WRC_SPARSE_CONTINUATION" : "METALLIC_LUMEN_WRC_PROGRESSIVE", "1"}};
    const auto compileKernel = [&](const char* module, const char* entry, ParameterABI abi, ComputeKernel& kernel) {
        const std::span<const SlangMacroDefine> defines =
            (progressiveAccumulation_ || sparseContinuation_) &&
                std::string_view(module).starts_with("Features/DistanceField/LumenRadianceCache") ?
            std::span<const SlangMacroDefine>(historyDefines) : std::span<const SlangMacroDefine>{};
        return ShaderRegistry::instance().getComputeKernel(*device_,
            {.moduleName = module, .entryPointName = entry, .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = defines},
            {.parameters = abi, .debugName = entry}, kernel, log);
    };
    if (!compactProbeAtlas_) {
        if (auto result = compileKernel("Features/DistanceField/LumenScreenProbeFilter", "lumenPlaceAdaptiveProbesMain",
            parameterAbi<LumenScreenProbeFilterParams>(kScreenProbeFilterABI), place_); !result) { return result; }
    }

    constexpr char update[] = "Features/DistanceField/LumenRadianceCacheUpdate";
    constexpr char trace[] = "Features/DistanceField/LumenRadianceCacheTrace";
    const auto markResult = compactProbeAtlas_ ?
        compileKernel(update, "lumenMarkCompactRadianceCacheProbesMain",
            parameterAbi<CompactRadianceCacheMarkParams>(kCompactMarkABI), mark_) :
        compileKernel(update, "lumenMarkRadianceCacheProbesMain", parameterAbi<RadianceCacheUpdateParams>(kUpdateABI), mark_);
    if (!markResult) { return markResult; }
    if (auto result = compileKernel(update, "lumenMarkExtraRadianceCacheProbesMain",
            parameterAbi<ExtraRadianceCacheMarkParams>(kExtraMarkABI), markExtra_); !result) {
        return result;
    }
    if (auto result = compileKernel(update, "lumenSelectRadianceCachePriorityMain",
            parameterAbi<RadianceCachePriorityParams>(kPriorityABI), priority_); !result) {
        return result;
    }
    using KernelEntry = std::pair<const char*, ComputeKernel*>;
    const KernelEntry updates[]{
        {"lumenClearRadianceCacheUpdateMain", &clear_},
        {"lumenClearValidIndirectionMain", &clearValid_},
        {"lumenClearRadianceCacheStateMain", &clearState_},
        {"lumenRemapRadianceCacheProbesMain", &remap_}, {"lumenAllocateRadianceCacheProbesMain", &allocate_},
        {"lumenSelectRadianceCacheTraceProbesMain", &select_},
        {"lumenSetupRadianceCacheDispatchMain", &setupArgs_},
        {"lumenMaskStaleRadianceCacheIndirectionMain", &maskStale_},
    };
    for (const auto& [entry, kernel] : updates) {
        if (auto result = compileKernel(update, entry, parameterAbi<RadianceCacheUpdateParams>(kUpdateABI), *kernel); !result) {
            return result;
        }
    }
    const KernelEntry traces[]{
        {"lumenRadianceCacheGenerateTilesMain", &generateTiles_},
        {"lumenRadianceCacheTraceArgsMain", &traceArgs_}, {"lumenRadianceCacheTraceMain", &trace_},
        {"lumenRadianceCacheFilterMain", &filter_}, {"lumenRadianceCacheBordersMain", &borders_},
    };
    for (const auto& [entry, kernel] : traces) {
        if (auto result = compileKernel(trace, entry, parameterAbi<RadianceCacheTraceParams>(kRadianceCacheTraceABI), *kernel); !result) {
            return result;
        }
    }
    return {};
}

Result<> LumenRadianceCachePass::execute(RenderGraphExecutionContext& context)
{
    const auto* view = context.viewConstants();
    if (!view || view->current.upProjection[3] > 0.5f) {
        spdlog::error("Software Lumen Radiance Cache requires a perspective graph camera");
        return makeError(Error::InvalidArgument);
    }
    const auto* world = context.world();
    if (world && world->worldEnvironment().source == environment::EnvironmentSource::PhysicalAtmosphere) {
        spdlog::error("This Lumen Radiance Cache permutation requires physical atmosphere to be disabled");
        return makeError(Error::InvalidArgument);
    }
    const auto gdfClipmaps = lumenGlobalTraceClipmapCount(context);
    if (!gdfClipmaps) { return makeError(Error::InvalidArgument); }
    const auto* scene = world ? world->scene() : context.runtimeScene();
    const CacheContent content{scene ? scene->resourceIdentity() : 0, scene ? scene->contentRevision() : 0,
        scene ? scene->geometryTransformRevision() : 0, scene ? scene->visibilityRevision() : 0,
        world ? world->nonSunLightingRevision() : 0, world ? world->environmentRevision() : 0};
    const bool previousSubmitted = previousSubmission_ && previousSubmission_->resolved() && !previousSubmission_->cancelled();
    if (previousSubmitted) { submittedSunLighting_ = recordedSunLighting_; }
    SunLightingSample currentSunLighting{world, scene, scene ? scene->sceneGraph().lifetimeRevision() : 0,
        world ? world->sunIrradianceMax() : 0.0f};
    const bool sameLightingScene = submittedSunLighting_ && submittedSunLighting_->world == world &&
        submittedSunLighting_->scene == scene && submittedSunLighting_->sceneLifetime == currentSunLighting.sceneLifetime;
    const float previousSunMax = sameLightingScene ? submittedSunLighting_->maximum : 0.0f;
    // UE UpdateGlobalLightingState also compares Sky Light. This software permutation has no skylight.
    const bool globalLightingChanged = world && world->worldEnvironment().astronomy.mode == environment::AstronomyMode::Manual &&
        !world->worldEnvironment().moon.enabled && lumenGlobalSunLightingChanged(previousSunMax, currentSunLighting.maximum);
    const bool historyValid = previousContent_ == content && previousFrame_ + 1u == context.frameIndex() &&
        context.temporalValid("previousAllocatedProbeData") && previousSubmitted && !globalLightingChanged;
    const uint32_t frameNumber = uint32_t(context.frameIndex() + 1u);
    uint32_t historyFirstFrame = 0u;
    const bool trackHistory = progressiveAccumulation_ || sparseContinuation_;
    if (trackHistory) {
        const auto sun = buildCelestialLightRecords(resolveWorldEnvironment(scene, world))[0];
        currentSunLighting.effectiveLight = {sun.direction[0], sun.direction[1], sun.direction[2],
            sun.irradiance[0], sun.irradiance[1], sun.irradiance[2], sun.angularRadius};
        currentSunLighting.flags = sun.flags;
        // Compare the same normalized light used by Surface Cache shading.
        const bool keepRadiance = historyValid && sameLightingScene &&
            currentSunLighting.effectiveLight == submittedSunLighting_->effectiveLight &&
            currentSunLighting.flags == submittedSunLighting_->flags;
        historyFirstFrame = keepRadiance ? historyFirstFrame_ : frameNumber;
    }
    const std::array eye{view->current.eye[0], view->current.eye[1], view->current.eye[2]};
    const auto clipmaps = makeClipmaps(layout_, eye);
    const uint64_t clipmapBytes = layout_.clipmapCount * sizeof(RadianceCacheClipmap);
    auto uploadResult = device_->createBuffer({.size = 2 * clipmapBytes, .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload});
    if (!uploadResult) { return makeError(uploadResult.error()); }
    std::shared_ptr<Buffer> upload(std::move(*uploadResult));
    auto* mapped = static_cast<std::byte*>(upload->map());
    if (!mapped) { return makeError(Error::Failure); }
    std::memcpy(mapped, clipmaps.data(), clipmapBytes);
    std::memcpy(mapped + clipmapBytes, previousClipmaps_.data(), clipmapBytes);
    upload->flush();
    upload->unmap();

    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }
    auto& commands = context.commandBuffer();
    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
    const auto buffer = [&](const char* name) -> Buffer* {
        if (std::string_view(name) == "previousAllocatedProbeData" || std::string_view(name) == "allocatedProbeData") {
            return context.temporalBuffer(name).buffer.buffer();
        }
        return context.outputBuffer(name).buffer();
    };
    const auto bind = [&](const char* name) { return writer.buffer(buffer(name)); };
    if (buffer("previousAllocatedProbeData") == nullptr || buffer("allocatedProbeData") == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    const auto position = context.inputTexture("position");
    const uint32_t width = position.desc().width;
    const uint32_t height = position.desc().height;
    const uint32_t probeWidth = lumenScreenProbeTiles(width);
    const uint32_t probeHeight = lumenScreenProbeTiles(height);
    if (width != uint32_t(view->current.viewport[1]) || height != uint32_t(view->current.viewport[2])) {
        spdlog::error("Lumen Radiance Cache guides must match the graph render extent");
        return makeError(Error::InvalidArgument);
    }
    const uint32_t uniformCount = probeWidth * probeHeight;
    const uint32_t denseCount = uniformCount * kLumenScreenProbeSlotsPerTile;
    const auto probePositions = compactProbeAtlas_ ? context.inputBuffer("probePositions") : context.outputBuffer("placedProbes");
    const uint64_t probeCount = probePositions.desc().size / kProbePositionStride;
    if (probePositions.desc().structureStride != kProbePositionStride ||
        probePositions.desc().size % kProbePositionStride != 0 ||
        probeCount < (compactProbeAtlas_ ? uniformCount : denseCount) || probeCount > denseCount) {
        spdlog::error("Lumen Radiance Cache {} probe positions are incompatible with receiver extent {}x{} "
            "(graph extent {}x{}, {} bytes with stride {}, expected {} to {} probes)",
            compactProbeAtlas_ ? "shared" : "dense", width, height, context.width(), context.height(),
            probePositions.desc().size, probePositions.desc().structureStride, compactProbeAtlas_ ? uniformCount : denseCount, denseCount);
        return makeError(Error::InvalidArgument);
    }
    const auto positionHandle = writer.sampledImageHandle(position.view());
    const auto screenProbeHandle = writer.buffer(probePositions.buffer());
    EncodedParameters placement;
    if (!compactProbeAtlas_) {
        const auto encodedPlacement = writer.encode(LumenScreenProbeFilterParams{
            positionHandle, writer.sampledImageHandle(context.inputTexture("normal").view()),
            screenProbeHandle, {}, {}, {}, {}, width, height, probeWidth, probeHeight,
            uint32_t(context.frameIndex())}, kScreenProbeFilterABI);
        if (!encodedPlacement) { return makeError(encodedPlacement.error()); }
        placement = *encodedPlacement;
    }
    const bool fullUpdate = !historyValid;
    const uint32_t tempProbeCapacity = layout_.tempProbeCapacity();
    const uint32_t maxProbesToTrace = fullUpdate ? layout_.probeCapacity() : tempProbeCapacity;
    const uint32_t filterBatchCount = fullUpdate ? layout_.maxFilterBatches() : 1u;
    const RadianceCacheUpdateParams updateParams{
        positionHandle, screenProbeHandle, bind("cacheClipmaps"), bind("previousClipmaps"),
        bind("cacheIndirection"), bind("previousAllocatedProbeData"), bind("allocatedProbeData"),
        bind("freeList"), bind("probeFrames"), bind("updateState"), bind("traceData"), bind("indirectArgs"),
        layout_.gridResolution, layout_.clipmapCount, layout_.probeCapacity(), uint32_t(probeCount),
        frameNumber, historyValid, layout_.traceBudget, layout_.probeResolution, eye, historyFirstFrame,
        maxProbesToTrace, tempProbeCapacity, filterBatchCount};
    const auto update = writer.encode(updateParams, kUpdateABI);
    if (!update) { return makeError(update.error()); }
    // UE boosts the priority histogram only. New-probe downsampling still uses the input budget.
    const uint32_t priorityBudget = layout_.traceBudget * (globalLightingChanged ? kGlobalLightingTraceBudgetScale : 1u);
    const auto priority = writer.encode(RadianceCachePriorityParams{
        updateParams.updateState, updateParams.indirectArgs, priorityBudget,
        static_cast<uint32_t>(globalLightingChanged), layout_.probeCapacity()}, kPriorityABI);
    if (!priority) { return makeError(priority.error()); }
    const auto mark = compactProbeAtlas_ ? writer.encode(CompactRadianceCacheMarkParams{updateParams,
        writer.buffer(context.inputBuffer("probeAdaptiveCount").buffer()), uniformCount}, kCompactMarkABI) : update;
    if (!mark) { return makeError(mark.error()); }
    const auto extraPosition = context.inputTexture("extraPosition");
    EncodedParameters markExtraEncoded;
    uint32_t extraWidth = 0u, extraHeight = 0u;
    if (extraPosition.valid()) {
        extraWidth = extraPosition.desc().width;
        extraHeight = extraPosition.desc().height;
        const auto encodedExtra = writer.encode(ExtraRadianceCacheMarkParams{
            writer.sampledImageHandle(extraPosition.view()), bind("cacheClipmaps"), bind("cacheIndirection"),
            bind("updateState"), extraWidth, extraHeight, layout_.gridResolution, layout_.clipmapCount}, kExtraMarkABI);
        if (!encodedExtra) { return makeError(encodedExtra.error()); }
        markExtraEncoded = *encodedExtra;
    }
    auto traceScene = bindLumenGlobalTrace(context, writer);
    ShaderSampledImage cardAlbedo{};
    if (sparseContinuation_) {
        const auto direct = context.inputTexture("cardDirectRadiance");
        const auto albedo = context.inputTexture("cardAlbedo");
        const auto depth = context.inputTexture("cardDepth");
        const auto matchesDepth = [&](const auto& texture) {
            return texture.desc().width == depth.desc().width && texture.desc().height == depth.desc().height;
        };
        if (!matchesDepth(direct) || !matchesDepth(albedo)) {
            spdlog::error("Lumen sparse continuation requires direct radiance and albedo to match the card depth atlas");
            return makeError(Error::InvalidArgument);
        }
        traceScene.cardLighting = writer.sampledImageHandle(direct.view());
        cardAlbedo = writer.sampledImageHandle(albedo.view());
    }
    const LumenSkyParameters sky = context.resources<EnvironmentResourceSet>() != nullptr
        ? bindLumenSky(context, writer) : LumenSkyParameters{};
    const RadianceCacheTraceParams traceParams{
        traceScene, sky, bind("cacheClipmaps"), bind("cacheIndirection"), bind("traceData"),
        bind("updateState"), bind("traceTiles"), bind("indirectArgs"),
        bind("rawAtlas"), bind("filteredAtlas"), writer.storageImageHandle(context.outputTexture("cacheRadiance").view()),
        *gdfClipmaps, eye, layout_.maxTraceDistance, progressiveAccumulation_ ? bind("directionHistory") : ShaderBuffer{},
        frameNumber, cardAlbedo, sparseContinuation_ ? bind("continuationHistory") : ShaderBuffer{},
        continuationProbability_, maxProbesToTrace, 0u};
    const auto trace = writer.encode(traceParams, kRadianceCacheTraceABI);
    if (!trace) { return makeError(trace.error()); }
    std::vector<EncodedParameters> filterBatchParams;
    filterBatchParams.reserve(filterBatchCount);
    filterBatchParams.push_back(*trace);
    for (uint32_t batch = 1u; batch < filterBatchCount; ++batch) {
        auto batchParams = traceParams;
        batchParams.probeTraceOffset = batch * tempProbeCapacity;
        const auto encodedBatch = writer.encode(batchParams, kRadianceCacheTraceABI);
        if (!encodedBatch) { return makeError(encodedBatch.error()); }
        filterBatchParams.push_back(*encodedBatch);
    }

    using Access = RenderGraphResourceAccess;
    const RenderGraphStageUse uploadUses[]{{"cacheClipmaps", Access::BufferTransferWrite},
        {"previousClipmaps", Access::BufferTransferWrite}};
    const RenderGraphStageUse placeUses[]{{"position", Access::TextureSampleRead}, {"normal", Access::TextureSampleRead},
        {"placedProbes", Access::BufferStorageWrite}};
    std::vector<RenderGraphStage> stages;
    stages.reserve(14 + 2u * filterBatchCount);
    stages.push_back({"Upload world probe clipmaps", uploadUses, [&](CommandBuffer& cmd) -> Result<> {
        if (auto result = cmd.retainResource(upload); !result) { return result; }
        cmd.hostWriteBarrier();
        for (size_t index = 0; index < std::size(uploadUses); ++index) {
            const auto source = upload->slice({index * clipmapBytes, clipmapBytes});
            const auto destination = buffer(index == 0 ? "cacheClipmaps" : "previousClipmaps")->slice({});
            if (!source || !destination) { return makeError(Error::InvalidArgument); }
            if (auto result = cmd.copyBuffer(*source, *destination); !result) { return result; }
        }
        return {};
    }});
    if (!compactProbeAtlas_) {
        stages.push_back({"Place screen probes", placeUses, [&](CommandBuffer& cmd) {
            return place_.dispatch(cmd, placement, probeWidth, probeHeight, 1);
        }});
    }
    const uint32_t gridGroups = (layout_.gridCells() + kUpdateThreads - 1u) / kUpdateThreads;
    const uint32_t clearGroups =
        (std::max({layout_.gridCells(), layout_.probeCapacity(), kUpdateStateWords}) + kUpdateThreads - 1u) / kUpdateThreads;
    const uint32_t clearStateGroups =
        (std::max(layout_.probeCapacity(), kUpdateStateWords) + kUpdateThreads - 1u) / kUpdateThreads;
    const uint32_t markGroups = (uint32_t(probeCount) + kUpdateThreads - 1u) / kUpdateThreads;
    using Use = RenderGraphStageUse;
    constexpr Access read = Access::BufferStorageRead;
    constexpr Access write = Access::BufferStorageWrite;
    constexpr Access rw = Access::BufferStorageReadWrite;
    constexpr Access indirect = Access::BufferIndirectRead;
    constexpr Access sample = Access::TextureSampleRead;

    // Store the owners of the stage-use spans until all stages have been recorded.
    std::deque<std::vector<Use>> stageUses;
    const auto dispatch = [&](const char* name, ComputeKernel& kernel, const EncodedParameters& encoded,
        uint32_t groupCount, std::initializer_list<Use> uses) {
        auto& ownedUses = stageUses.emplace_back(uses);
        stages.push_back({name, ownedUses, [&kernel, encoded, groupCount](CommandBuffer& cmd) {
            return kernel.dispatch(cmd, encoded, groupCount, 1, 1);
        }});
    };
    const auto dispatch2D = [&](const char* name, ComputeKernel& kernel, const EncodedParameters& encoded,
        uint32_t groupsX, uint32_t groupsY, std::initializer_list<Use> uses) {
        auto& ownedUses = stageUses.emplace_back(uses);
        stages.push_back({name, ownedUses, [&kernel, encoded, groupsX, groupsY](CommandBuffer& cmd) {
            return kernel.dispatch(cmd, encoded, groupsX, groupsY, 1);
        }});
    };
    const auto dispatchIndirect = [&](const char* name, ComputeKernel& kernel, const EncodedParameters& encoded,
        uint32_t argumentIndex, std::initializer_list<Use> uses, bool traceWork = false) {
        auto& ownedUses = stageUses.emplace_back(uses);
        ownedUses.push_back({"indirectArgs", indirect});
        if (traceWork && progressiveAccumulation_) { ownedUses.push_back({"directionHistory", rw}); }
        if (traceWork && sparseContinuation_) {
            ownedUses.push_back({"cardAlbedo", sample});
            ownedUses.push_back({"continuationHistory", rw});
        }
        stages.push_back({name, ownedUses, [&, argumentIndex, kernelPtr = &kernel, encoded](CommandBuffer& cmd) -> Result<> {
            constexpr uint32_t stride = 3 * sizeof(uint32_t);
            const auto args = buffer("indirectArgs")->slice({argumentIndex * stride, stride});
            if (!args) { return makeError(args.error()); }
            return kernelPtr->dispatchIndirect(cmd, encoded, *args);
        }});
    };
    if (historyValid) {
        // ClearState only resets allocatedProbeData and updateState[2..33], leaving kProbeAllocator[0] intact.
        // Running it before ClearValid turns the updateState WAR into a RAW memory barrier rather than an execution-only barrier.
        dispatch("Clear world probe update state", clearState_, *update, clearStateGroups,
            {{"allocatedProbeData", write}, {"updateState", rw}});
        dispatchIndirect("Clear valid world probe indirection", clearValid_, *update, kAllocatedProbesDispatchSlot,
            {{"previousAllocatedProbeData", read}, {"updateState", read}, {"cacheIndirection", write}});
    } else {
        dispatch("Clear world probe requests", clear_, *update, clearGroups,
            {{"cacheIndirection", write}, {"allocatedProbeData", write}, {"updateState", rw}});
    }
    if (compactProbeAtlas_) {
        dispatch("Mark world probes from screen probes", mark_, *mark, markGroups,
            {{"cacheClipmaps", read}, {"probePositions", read}, {"probeAdaptiveCount", read}, {"position", sample},
                {"cacheIndirection", rw}, {"updateState", rw}});
    } else {
        dispatch("Mark world probes from screen probes", mark_, *mark, markGroups,
            {{"cacheClipmaps", read}, {"placedProbes", read}, {"position", sample}, {"cacheIndirection", rw}, {"updateState", rw}});
    }
    if (extraPosition.valid() && extraWidth > 0u && extraHeight > 0u) {
        dispatch2D("Mark world probes from extra receivers", markExtra_, markExtraEncoded,
            (extraWidth + 7u) / 8u, (extraHeight + 7u) / 8u,
            {{"cacheClipmaps", read}, {"extraPosition", sample}, {"cacheIndirection", rw}, {"updateState", rw}});
    }
    if (historyValid) {
        dispatchIndirect("Remap persistent world probes", remap_, *update, kAllocatedProbesDispatchSlot,
            {{"cacheClipmaps", read}, {"previousClipmaps", read}, {"previousAllocatedProbeData", read},
                {"cacheIndirection", rw}, {"updateState", rw}, {"probeFrames", rw}, {"freeList", write}});
    }
    dispatch("Allocate requested world probes", allocate_, *update, gridGroups,
        {{"cacheClipmaps", read}, {"cacheIndirection", rw}, {"allocatedProbeData", write},
            {"updateState", rw}, {"probeFrames", rw}, {"freeList", read}});
    dispatch("Select probe priority budget", priority_, *priority, 1, {{"updateState", rw}, {"indirectArgs", rw}});
    dispatchIndirect("Select probes to trace", select_, *update, kAllocatedProbesDispatchSlot,
        {{"cacheClipmaps", read}, {"allocatedProbeData", read}, {"updateState", rw}, {"probeFrames", rw}, {"traceData", write}});
    dispatch("Set up probe dispatches", setupArgs_, *update, 1, {{"updateState", rw}, {"indirectArgs", rw}});
    dispatchIndirect("Generate directional trace tiles", generateTiles_, *trace, kGenerateTilesDispatchSlot,
        {{"cacheClipmaps", read}, {"traceData", read}, {"traceTiles", write}, {"updateState", rw}});
    dispatch("Set up directional trace dispatch", traceArgs_, *trace, 1, {{"updateState", read}, {"indirectArgs", rw}});
    dispatchIndirect("Trace world probe radiance", trace_, *trace, kTraceDispatchSlot,
        {{"cacheClipmaps", read}, {"traceData", read}, {"traceTiles", read}, {"updateState", sparseContinuation_ ? rw : read},
            {"rawAtlas", trackHistory ? rw : write},
            {"pageTable", sample}, {"pageAtlas", sample}, {"coarseMip", sample}, {"domain", read},
            {"objectGrid", read}, {"objectGridScene", read}, {"cards", read}, {"cardScene", read},
            {"cardDepth", sample}, {sparseContinuation_ ? "cardDirectRadiance" : "cardLighting", sample}}, true);
    if (trackHistory) {
        // Keep full residency in allocatedProbeData and mask stale probes from
        // cacheIndirection before filtering or downstream Gather can read them.
        dispatchIndirect("Mask stale world probe indirection", maskStale_, *update, kAllocatedProbesDispatchSlot,
            {{"allocatedProbeData", read}, {"probeFrames", read}, {"updateState", read}, {"cacheIndirection", rw}});
    }
    for (uint32_t batch = 0u; batch < filterBatchCount; ++batch) {
        const uint32_t filterSlot = kFilterDispatchSlotBase + batch * 2u;
        dispatchIndirect("Filter directional probe radiance", filter_, filterBatchParams[batch], filterSlot,
            {{"cacheClipmaps", read}, {"cacheIndirection", read}, {"traceData", read},
                {"rawAtlas", read}, {"filteredAtlas", write}});
        dispatchIndirect("Fix up octahedral atlas borders", borders_, filterBatchParams[batch], filterSlot + 1u,
            {{"cacheClipmaps", read}, {"traceData", read}, {"filteredAtlas", read}, {"cacheRadiance", Access::TextureStorageWrite}});
    }

    if (auto result = context.executeStages(stages); !result) { return result; }
    context.setTemporalWritten("allocatedProbeData", true);
    auto submission = std::make_shared<SubmissionTransaction>([] {}, [] {});
    if (auto result = commands.addSubmissionTransaction(submission); !result) { return result; }
    previousSubmission_ = std::move(submission);
    recordedSunLighting_ = currentSunLighting;
    previousContent_ = content;
    previousClipmaps_ = clipmaps;
    previousFrame_ = context.frameIndex();
    historyFirstFrame_ = historyFirstFrame;
    return {};
}

} // namespace

std::unique_ptr<RenderGraphPass> createLumenRadianceCachePass()
{
    return std::make_unique<LumenRadianceCachePass>();
}

} // namespace metallic::render::builtin_pass
