#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/SceneColorConversion.h"
#include "Runtime/Render/Environment/CelestialLighting.h"
#include "Runtime/Render/GAPI/CommandSubmission.h"
#include "Runtime/Render/ImportanceSampling.h"
#include "Runtime/Render/SceneLightResources.h"
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneLightFrustum.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/MeshCards.h"
#include "Runtime/Scene/MeshDistanceField.h"
#include "../../../../../Shaders/Interop/LumenCardUpdate.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <spdlog/spdlog.h>

namespace metallic::render::builtin_pass {
namespace {

constexpr char kLumenSurfaceCacheShaderModule[] = "Features/DistanceField/SurfaceCacheCapture";
constexpr uint64_t kCaptureABI = 0x4c554d454e010001ull;
constexpr uint64_t kResolveABI = 0x4c554d454e010113ull;
constexpr uint64_t kEncodeDepthABI = 0x4c554d454e010104ull;
constexpr uint64_t kBuildLightTilesABI = 0x4c554d454e010120ull;
constexpr uint64_t kShadowedLightingABI = 0x4c554d454e010121ull;
constexpr uint64_t kHardwareLightingABI = 0x4c554d454e010122ull;
constexpr uint64_t kComposeLightingABI = 0x4c554d454e010123ull;
constexpr uint64_t kHardwareRectComposeABI = 0x4c554d454e010124ull;
constexpr uint32_t kGDFDomainStride = 32;
constexpr uint32_t kCardsPerDispatchRow = 128u;
constexpr uint32_t kCardTileSize = 8u;
constexpr uint32_t kCardTileMaxLights = 8u;
constexpr uint32_t kBuildLightTilesMaxDispatchX = 32768u;
constexpr uint32_t kDefaultLightTileCullThreshold = 8u;
constexpr float kDefaultHardwareSunShadowMaxDistance = 50.0f;
constexpr float kDefaultFarFieldBias = 5.0f;
constexpr uint32_t kShadowedFlagHasPreviousIndirect = 1u << 0u;
constexpr uint32_t kShadowedFlagHasCardUpdates = 1u << 1u;
constexpr uint32_t kShadowedFlagUseLightTileCulling = 1u << 2u;
constexpr uint32_t kDefaultRectLightSamples = 8u;
constexpr uint32_t kRectReGIRGridSize = 8u;
constexpr uint32_t kRectReGIRLightsPerCell = 64u;
constexpr float kRectReGIRJitter = 1.0f;
constexpr uint32_t kMinStochasticGridRefreshFrames = 4u;
constexpr std::array kCaptureFormats{Format::RGBA8Unorm, Format::RGBA8Unorm, Format::RGBA16Sfloat};
constexpr std::array kCaptureOutputs{"albedo", "normal", "emissive"};
constexpr SamplerDesc kMaterialSampler{
    .mipFilter = SamplerFilter::Linear,
    .addressU = SamplerAddressMode::Repeat,
    .addressV = SamplerAddressMode::Repeat,
    .addressW = SamplerAddressMode::Repeat,
};
constexpr SamplerDesc kPointClampSampler{
    .minFilter = SamplerFilter::Nearest,
    .magFilter = SamplerFilter::Nearest,
    .mipFilter = SamplerFilter::Nearest,
    .addressU = SamplerAddressMode::ClampToEdge,
    .addressV = SamplerAddressMode::ClampToEdge,
    .addressW = SamplerAddressMode::ClampToEdge,
};
using Float4 = std::array<float, 4>;

struct alignas(16) CaptureVertex {
    Float4 position, normal, tangent, uv;
};

struct alignas(16) SurfaceCard {
    Float4 origin, axisX, axisY, axisZ;
    std::array<uint32_t, 4> metadata;
};

struct CaptureMaterial {
    Float4 baseColor, emissive, material;
    std::array<int32_t, 4> textures;
    std::array<Float4, 8> textureTransforms;

    bool operator==(const CaptureMaterial&) const = default;
};

struct alignas(16) CaptureParams {
    std::array<uint32_t, 4> geometry;
    Float4 clipRow0, clipRow1, clipRow2, normalAxisX, normalAxisY;
    Float4 baseColor, emissive, material;
    std::array<uint32_t, 4> textures;
    std::array<Float4, 8> textureTransforms;
};

struct RectLightingParams {
    ShaderBuffer lights;
    uint32_t count;
    ShaderBuffer grid;
    ShaderSampledImage pdf;
    uint32_t sampleCount;
};

struct SunAtmosphereParams {
    ShaderBuffer parameters;
    ShaderSampledImage transmittance, cloudShadow;
};

struct alignas(16) ResolveParams {
    ShaderSampledImage albedo, normal, emissive, hardwareDepth;
    ShaderStorageImage depth, lighting;
    ShaderBuffer cards;
    uint32_t tileResolution;
    Float4 lightDirection, illuminance;
    ShaderBuffer updateTiles;
    uint32_t updateCount;
    RectLightingParams rectLighting;
    ShaderStorageImage deterministicIrradiance;
    uint32_t separateLighting;
    SunAtmosphereParams atmosphere;
};

struct EncodeDepthParams {
    ShaderSampledImage normal, hardwareDepth;
    ShaderStorageImage depth;
    uint32_t atlasSize, tileResolution;
    ShaderBuffer updateTiles;
    uint32_t updateCount;
};

struct BuildLightTilesParams {
    ShaderSampledImage depth;
    ShaderSampler pointSampler;
    ShaderBuffer cards, localLights, updateTiles, tileLightLists;
    uint32_t atlasSize, tileResolution, updateCount, tileCount, subTilesPerCardAxis, maxDispatchX;
};

struct alignas(16) ShadowedLightingParams {
    ShaderSampledImage albedo, normal, emissive, depth;
    ShaderStorageImage lighting;
    ShaderBuffer cards;
    uint32_t tileResolution, sunCastsShadow;
    Float4 lightDirection, illuminance;
    ShaderSampledImage pageTable, pageAtlas, coarseMip;
    ShaderBuffer domains, localLights;
    ShaderSampler distanceSampler;
    uint32_t clipmapCount, atlasSize;
    ShaderStorageImage directIrradiance;
    uint32_t exportDirectIrradiance;
    ShaderBuffer updateTiles;
    uint32_t updateCount;
    RectLightingParams rectLighting;
    ShaderStorageImage deterministicIrradiance;
    uint32_t separateLighting;
    SunAtmosphereParams atmosphere;
    ShaderSampledImage previousIndirect;
    ShaderBuffer cardUpdates;
    ShaderBuffer tileLightLists;
    uint32_t flags;
    float hardwareSunShadowMaxDistance;
    float farFieldBias;
};

struct HardwareLightingParams {
    ShadowedLightingParams base;
    uint64_t scene;
    uint32_t samplePhase;
    uint32_t padding;
};

struct ComposeLightingParams {
    ShaderSampledImage albedo, normal, emissive, depth, deterministicIrradiance;
    ShaderStorageImage stochasticDirectHistory, lighting, directIrradiance;
    ShaderBuffer cards, cardUpdates, updateTiles;
    uint32_t atlasSize, tileResolution, updateCount, samplePhase, exportDirectIrradiance;
    RectLightingParams rectLighting;
    ShaderSampledImage previousIndirect;
    uint32_t hasPreviousIndirect;
    uint32_t padding;
};

struct HardwareRectComposeParams {
    ComposeLightingParams base;
    uint64_t scene;
};

static_assert(sizeof(CaptureVertex) == 64 && sizeof(SurfaceCard) == 80);
static_assert(sizeof(CaptureParams) == 288 && offsetof(CaptureParams, textureTransforms) == 160);
static_assert(sizeof(RectLightingParams) == 20 && offsetof(RectLightingParams, sampleCount) == 16);
static_assert(sizeof(ResolveParams) == 112 && offsetof(ResolveParams, updateTiles) == 64 &&
    offsetof(ResolveParams, rectLighting) == 72 && offsetof(ResolveParams, deterministicIrradiance) == 92 &&
    offsetof(ResolveParams, atmosphere) == 100);
static_assert(sizeof(EncodeDepthParams) == 28 && offsetof(EncodeDepthParams, updateTiles) == 20);
static_assert(sizeof(BuildLightTilesParams) == 48 && offsetof(BuildLightTilesParams, tileLightLists) == 20 &&
    offsetof(BuildLightTilesParams, tileCount) == 36);
static_assert(sizeof(ShadowedLightingParams) == 176 && offsetof(ShadowedLightingParams, pageTable) == 64 &&
    offsetof(ShadowedLightingParams, directIrradiance) == 96 && offsetof(ShadowedLightingParams, updateTiles) == 104 &&
    offsetof(ShadowedLightingParams, rectLighting) == 112 && offsetof(ShadowedLightingParams, deterministicIrradiance) == 132 &&
    offsetof(ShadowedLightingParams, atmosphere) == 140 && offsetof(ShadowedLightingParams, previousIndirect) == 152 &&
    offsetof(ShadowedLightingParams, tileLightLists) == 160 &&
    offsetof(ShadowedLightingParams, hardwareSunShadowMaxDistance) == 168);
static_assert(sizeof(HardwareLightingParams) == 192 && offsetof(HardwareLightingParams, scene) == 176 &&
    offsetof(HardwareLightingParams, samplePhase) == 184);
static_assert(sizeof(ComposeLightingParams) == 96 && offsetof(ComposeLightingParams, cardUpdates) == 36 &&
    offsetof(ComposeLightingParams, rectLighting) == 64 && offsetof(ComposeLightingParams, previousIndirect) == 84);
static_assert(sizeof(HardwareRectComposeParams) == 104 && offsetof(HardwareRectComposeParams, scene) == 96);

struct AtlasLayout {
    uint32_t edge = 128;
    uint32_t tile = 16;
    uint32_t tilesPerAxis() const { return edge / tile; }
    uint32_t capacity() const { return tilesPerAxis() * tilesPerAxis(); }
    Rect rect(uint32_t card) const
    {
        return {int32_t((card % tilesPerAxis()) * tile), int32_t((card / tilesPerAxis()) * tile), tile, tile};
    }
};

std::optional<AtlasLayout> readLayout(const RenderGraphProperties& props)
{
    try {
        AtlasLayout layout;
        layout.edge = props.value("atlasSize", layout.edge);
        layout.tile = props.value("tileResolution", layout.tile);
        if (layout.tile < 4 || layout.edge < layout.tile || layout.edge > 2048 || layout.edge % layout.tile != 0) {
            return {};
        }
        return layout;
    } catch (const nlohmann::json::exception&) {
        return {};
    }
}

Float4 pack(float3 v, float w = 0.0f) { return {v.x, v.y, v.z, w}; }
float3 xyz(const auto& v) { return float3(v[0], v[1], v[2]); }

struct InstanceTransform {
    float3 x, y, z, origin;
    float3 vector(float3 v) const { return x * v.x + y * v.y + z * v.z; }
    float3 position(float3 v) const { return vector(v) + origin; }
    float3 normal(float3 v) const
    {
        return normalize(x * (v.x / dot(x, x)) + y * (v.y / dot(y, y)) + z * (v.z / dot(z, z)));
    }
};

SurfaceCard makeCard(const scene::MeshCardBuildRecord& card, const InstanceTransform& transform,
    uint32_t object, uint32_t mesh)
{
    const float3 scaledX = transform.vector(xyz(card.axisX));
    const float3 scaledY = transform.vector(xyz(card.axisY));
    const float3 scaledZ = transform.vector(xyz(card.axisZ));
    const float yLength = length(scaledY);
    const float zLength = length(scaledZ);
    const float3 y = scaledY / yLength;
    const float3 z = scaledZ / zLength;
    // UE TLumenCardOBB::Transform uses Z cross Y to retain card-space handedness across mirrors.
    const float3 x = normalize(cross(z, y));
    return {pack(transform.position(xyz(card.origin))), pack(x, card.extent[0] * length(scaledX)),
        pack(y, card.extent[1] * yLength), pack(z, std::max(card.extent[2] * zLength, 0.01f)),
        {object, mesh, card.axisAlignedDirectionIndex, 0}};
}

void projectCard(CaptureParams& params, const SurfaceCard& card)
{
    const float3 origin = xyz(card.origin);
    const float3 x = xyz(card.axisX) / card.axisX[3];
    const float3 y = -xyz(card.axisY) / card.axisY[3];
    const float3 z = xyz(card.axisZ) / (2.0f * card.axisZ[3]);
    params.clipRow0 = pack(x, -dot(x, origin));
    params.clipRow1 = pack(y, -dot(y, origin));
    params.clipRow2 = pack(z, 0.5f - dot(z, origin));
    params.normalAxisX = card.axisX;
    params.normalAxisY = card.axisY;
}

struct CaptureSection {
    uint32_t firstVertex, vertexCount;
    int32_t materialIndex;
};

struct CaptureCard {
    uint32_t firstSection, sectionCount;
    uint32_t sourceCard;
    uint64_t transformRevision;
};

struct CaptureGeometryRevision {
    uint64_t sceneIdentity, transforms, visibility, structure;

    bool operator==(const CaptureGeometryRevision&) const = default;
};

struct CaptureGeometry {
    CaptureGeometryRevision revision;
    std::vector<SurfaceCard> cards;
    std::vector<CaptureSection> sections;
    std::vector<CaptureCard> cardsToDraw;
    std::unique_ptr<Buffer> vertexBuffer;
    Float4 rectGridCenterRadius{};
};

struct CaptureDraw {
    Rect rect;
    uint32_t vertexCount;
    EncodedParameters params;
};

struct CaptureMaterials {
    uint64_t revision;
    std::vector<CaptureMaterial> records;
};

bool sameRectLights(std::span<const GPURectLight> a, std::span<const GPURectLight> b)
{
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size_bytes()) == 0);
}

struct RectLightSampling {
    Float4 centerRadius;
    std::vector<GPURectLight> lights;
    std::unique_ptr<Buffer> lightBuffer;
    ImportancePdfTexture pdf;
    ReGIRLightSelector grid;
    uint32_t gridPhase = 0;
};

struct CaptureLighting {
    Float4 direction, illuminance;
    bool sunCastsShadow;
    bool hardwareSunShadows;
    bool hardwarePunctualShadows;
    bool hardwareRectShadows;
    float hardwareSunShadowMaxDistance = kDefaultHardwareSunShadowMaxDistance;
    float farFieldBias = kDefaultFarFieldBias;
    std::vector<GPUPunctualLight> punctual;
    std::shared_ptr<IESProfilePublication> iesProfiles;
    std::vector<GPURectLight> rectLights;
    std::array<float, 3> clipmapEye{};
    uint32_t rectLightSamples = 0;
    Float4 rectGridCenterRadius{};
    std::optional<std::array<uint64_t, 2>> atmosphereRevisions;

    bool sameRectLighting(const CaptureLighting& other) const
    {
        return hardwareRectShadows == other.hardwareRectShadows && rectLightSamples == other.rectLightSamples &&
            rectGridCenterRadius == other.rectGridCenterRadius && sameRectLights(rectLights, other.rectLights);
    }

    bool sameLocalLights(const CaptureLighting& other) const
    {
        // The first punctual row only contains the count and exposure.
        return hardwarePunctualShadows == other.hardwarePunctualShadows && punctual.size() == other.punctual.size() &&
            (punctual.size() <= 1 || std::memcmp(punctual.data() + 1, other.punctual.data() + 1,
                (punctual.size() - 1) * sizeof(GPUPunctualLight)) == 0) &&
            sameRectLighting(other);
    }

    bool sameLights(const CaptureLighting& other) const
    {
        return direction == other.direction && illuminance == other.illuminance &&
            sunCastsShadow == other.sunCastsShadow && hardwareSunShadows == other.hardwareSunShadows &&
            hardwareSunShadowMaxDistance == other.hardwareSunShadowMaxDistance &&
            farFieldBias == other.farFieldBias && atmosphereRevisions == other.atmosphereRevisions &&
            sameLocalLights(other);
    }

    bool tracesShadows() const
    {
        return (sunCastsShadow && illuminance != Float4{}) || punctual.size() > 1;
    }
};

struct RadiosityHistoryContent {
    uint64_t sceneIdentity, sceneContent, transform, visibility, nonSunLighting, environment;
    bool operator==(const RadiosityHistoryContent&) const = default;
};

uint32_t selectLightTileWaveOpSize(const DeviceCapabilities& caps)
{
    if (!caps.computeSubgroupBallotArithmetic || !caps.computeSubgroupShuffle) { return 0u; }
    uint32_t waveSize = 0u;
    if (caps.subgroupSize == 32u) {
        waveSize = 32u;
    } else if (caps.subgroupSize == 64u) {
        waveSize = 64u;
    } else {
        return 0u;
    }
    const bool boundsValid = (caps.minSubgroupSize == 0u && caps.maxSubgroupSize == 0u) ||
        (caps.minSubgroupSize <= waveSize && caps.maxSubgroupSize >= waveSize);
    if (!boundsValid || caps.maxComputeWorkgroupSubgroups < 1u) { return 0u; }
    return waveSize;
}

struct PublishedSurfaceCache {
    std::array<uint64_t, 3> atlasAllocations{};
    std::shared_ptr<const CaptureGeometry> geometry;
    std::shared_ptr<const CaptureMaterials> materials;
    CaptureLighting lighting;
    std::optional<uint64_t> nonSunLightingRevision;
    std::vector<uint32_t> pendingLighting;
    std::vector<uint32_t> pendingLightingAge;
    uint32_t nextLightingSlot = 0;
    uint32_t nextStochasticSlot = 0;
};

struct SurfaceCacheUpdate {
    bool fullCapture = true;
    bool uploadCards = true;
    bool publish = false;
    bool sampledStochastic = false;
    std::vector<uint32_t> captureTiles;
    std::vector<uint32_t> lightingTiles;
    std::vector<uint32_t> compositionTiles;
    std::vector<uint32_t> flags;
};

class LumenSurfaceCachePass final : public RasterPass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsExternalFrameOverlap() const override { return false; }
    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{EnvironmentLightingSubsystem::kSubsystemId};
        return required;
    }
    SceneStreamingRequirements sceneResourcesRequired(const RenderGraphCompileContext& context) const override
    {
        if (context.runtimeScene && context.runtimeScene->textures().empty()) { return {}; }
        return {.features = SceneResourceFeatureBits::Materials | SceneResourceFeatureBits::MaterialTextures};
    }
    RenderGraphSceneDependency sceneDependency() const override
    {
        if (usesHardwareRayQuery()) {
            return {.source = RenderGraphSceneSource::Input, .inputs = {"accelerationStructure"},
                .recompileOnTransform = false, .requireCpuGeometry = autoGenerateCards(),
                .materialParameters = MaterialParameterUpdate::Refresh};
        }
        return {.source = RenderGraphSceneSource::World, .recompileOnTransform = false,
            .requireCpuGeometry = autoGenerateCards(),
            .materialParameters = MaterialParameterUpdate::Refresh};
    }
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override;
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override;
    Result<> declareResourceRequests(const RenderGraphResourceRequestContext& context,
        RenderGraphResourceRequestBuilder& builder, std::string& log) override;
    Result<> execute(RenderGraphExecutionContext& context) override;

private:
    bool autoGenerateCards() const;
    bool shadowedLighting() const;
    bool hardwareSunShadows() const;
    bool hardwarePunctualShadows() const;
    bool hardwareRectShadows() const;
    bool usesHardwareRayQuery() const { return hardwarePunctualShadows() || hardwareSunShadows(); }
    bool usesHardwareOnlyShadows() const
    {
        return shadowedLighting() && hardwareSunShadows() && hardwarePunctualShadows() && hardwareRectShadows();
    }
    bool asyncCompute() const;
    bool exportDirectIrradiance() const;
    bool persistentCards() const;
    bool objectCardRanges() const;
    bool separateLighting() const;
    Result<> prepareCaptureGeometry(const scene::Scene& scene);
    Result<> gather(const scene::Scene& scene, std::vector<SurfaceCard>& cards, std::vector<CaptureCard>& draws,
        std::vector<CaptureSection>& sections, std::vector<CaptureVertex>& vertices) const;
    void bindMaterial(ParameterWriter& writer, const CaptureMaterial& material, CaptureParams& params) const;
    Result<> rasterize(RenderGraphExecutionContext& context, CommandBuffer& cmd, std::span<const CaptureDraw> draws,
        std::span<const uint32_t> captureTiles, bool fullCapture);

    Device* device_ = nullptr;
    AtlasLayout layout_;
    uint32_t maxDirectLightingCardsPerFrame_ = 0;
    uint32_t maxStochasticDirectLightingCardsPerFrame_ = 0;
    bool prioritizeDirectLightingByView_ = false;
    uint32_t rectLightSamples_ = kDefaultRectLightSamples;
    uint32_t lightTileCullThreshold_ = kDefaultLightTileCullThreshold;
    float hardwareSunShadowMaxDistance_ = kDefaultHardwareSunShadowMaxDistance;
    float farFieldBias_ = kDefaultFarFieldBias;
    std::string radiosityHistoryProducer_;
    std::optional<RadiosityHistoryContent> lastRadiosityHistoryContent_;
    std::unordered_map<int32_t, std::vector<scene::MeshCardBuildRecord>> fields_;
    std::shared_ptr<const CaptureGeometry> captureGeometry_;
    std::shared_ptr<std::optional<PublishedSurfaceCache>> published_;
    std::shared_ptr<std::shared_ptr<RectLightSampling>> rectSampling_ =
        std::make_shared<std::shared_ptr<RectLightSampling>>();
    ImportancePdfCompute rectPdfCompute_;
    ScenePathTraceResources materialResources_;
    std::unique_ptr<GraphicsPipeline> pipeline_;
    std::array<ComputeKernel, 2> cardLighting_; // Authored and physical Sun, respectively.
    ComputeKernel encodeDepth_;
    ComputeKernel buildLightTiles_;
    ComputeKernel composeLighting_;
};

bool LumenSurfaceCachePass::autoGenerateCards() const
{
    const auto property = properties().find("autoGenerateCards");
    return property != properties().end() && property->is_boolean() && property->get<bool>();
}

bool LumenSurfaceCachePass::shadowedLighting() const
{
    const auto property = properties().find("shadowedLighting");
    return property != properties().end() && property->is_boolean() && property->get<bool>();
}

bool LumenSurfaceCachePass::hardwareSunShadows() const
{
    const auto property = properties().find("hardwareSunShadows");
    return property != properties().end() && property->is_boolean() && property->get<bool>();
}

bool LumenSurfaceCachePass::hardwarePunctualShadows() const
{
    const auto property = properties().find("hardwarePunctualShadows");
    return property != properties().end() && property->is_boolean() && property->get<bool>();
}

bool LumenSurfaceCachePass::hardwareRectShadows() const
{
    const auto property = properties().find("hardwareRectShadows");
    return property != properties().end() && property->is_boolean() && property->get<bool>();
}

bool LumenSurfaceCachePass::asyncCompute() const
{
    const auto property = properties().find("asyncCompute");
    return property != properties().end() && property->is_boolean() && property->get<bool>();
}

bool LumenSurfaceCachePass::exportDirectIrradiance() const
{
    const auto property = properties().find("exportDirectIrradiance");
    return property != properties().end() && property->is_boolean() && property->get<bool>();
}

bool LumenSurfaceCachePass::persistentCards() const
{
    const auto property = properties().find("persistentCards");
    return property != properties().end() && property->is_boolean() && property->get<bool>();
}

bool LumenSurfaceCachePass::objectCardRanges() const
{
    const auto property = properties().find("objectCardRanges");
    return property != properties().end() && property->is_boolean() && property->get<bool>();
}

bool LumenSurfaceCachePass::separateLighting() const
{
    const auto property = properties().find("maxStochasticDirectLightingCardsPerFrame");
    return property != properties().end() && property->is_number_integer() && property->get<double>() > 0.0;
}

RenderPassReflection LumenSurfaceCachePass::reflect(const RenderGraphCompileContext& context) const
{
    RenderPassReflection reflection;
    const auto layout = readLayout(properties()).value_or(AtlasLayout{});
    const bool allowAsync = asyncCompute();
    const auto addAsyncAccess = [&](RenderGraphField& field, RenderGraphResourceAccess access) {
        if (allowAsync) { field.stageAccess(access, RenderGraphPassKind::Unsafe); }
    };
    for (size_t i = 0; i < kCaptureFormats.size(); ++i) {
        auto& field = reflection.addTextureOutput(kCaptureOutputs[i], "Surface Cache material atlas")
            .texture2D(layout.edge, layout.edge).colorWrite().stageAccess(RenderGraphResourceAccess::TextureSampleRead);
        field.format = kCaptureFormats[i];
        addAsyncAccess(field, RenderGraphResourceAccess::TextureSampleRead);
    }
    auto& hardwareDepth = reflection.addTextureOutput("hardwareDepth", "Reversed-Z card capture depth")
        .texture2D(layout.edge, layout.edge).depthStencilWrite().stageAccess(RenderGraphResourceAccess::TextureSampleRead);
    hardwareDepth.format = Format::D32Sfloat;
    auto& depth = reflection.addTextureOutput("depth", "Card depth, with 1 reserved for uncovered texels")
        .texture2D(layout.edge, layout.edge).storageWrite().stageAccess(RenderGraphResourceAccess::TextureStorageWrite);
    depth.format = Format::R16Unorm;
    const bool separateDirectLighting = separateLighting();
    const bool useShadowed = shadowedLighting();
    const bool useGdfShadows = useShadowed && !usesHardwareOnlyShadows();
    if (separateDirectLighting || useShadowed) {
        depth.stageAccess(RenderGraphResourceAccess::TextureSampleRead);
        addAsyncAccess(depth, RenderGraphResourceAccess::TextureSampleRead);
    }
    if (!useShadowed) {
        addAsyncAccess(hardwareDepth, RenderGraphResourceAccess::TextureSampleRead);
        addAsyncAccess(depth, RenderGraphResourceAccess::TextureStorageWrite);
    }
    if (separateDirectLighting) {
        auto& det = reflection.addTextureOutput("deterministicIrradiance", "Direct irradiance before stochastic Rect lighting")
            .texture2D(layout.edge, layout.edge).storageWrite().stageAccess(RenderGraphResourceAccess::TextureSampleRead);
        det.format = Format::RGBA32Sfloat;
        addAsyncAccess(det, RenderGraphResourceAccess::TextureStorageWrite);
        reflection.addTextureOutput("stochasticDirectHistory", "Accumulated Rect irradiance and batch count")
            .texture2D(layout.edge, layout.edge).storageReadWrite()
            .stageAccess(RenderGraphResourceAccess::TextureStorageReadWrite).format = Format::RGBA32Sfloat;
    }
    if (useGdfShadows) {
        auto& pt = reflection.addTextureInput("pageTable", "GDF page table").texture3D(0, 0, 0).sampledRead()
            .stageAccess(RenderGraphResourceAccess::TextureSampleRead);
        pt.format = Format::R32Uint;
        addAsyncAccess(pt, RenderGraphResourceAccess::TextureSampleRead);
        auto& pa = reflection.addTextureInput("pageAtlas", "GDF fine page distances").texture3D(0, 0, 0).sampledRead()
            .stageAccess(RenderGraphResourceAccess::TextureSampleRead);
        pa.format = Format::R8Unorm;
        addAsyncAccess(pa, RenderGraphResourceAccess::TextureSampleRead);
        auto& cm = reflection.addTextureInput("coarseMip", "GDF coarse distances").texture3D(0, 0, 0).sampledRead()
            .stageAccess(RenderGraphResourceAccess::TextureSampleRead);
        cm.format = Format::R8Unorm;
        addAsyncAccess(cm, RenderGraphResourceAccess::TextureSampleRead);
        auto& dom = reflection.addBufferInput("domain", "GDF clipmap domains").buffer(0, kGDFDomainStride).storageRead()
            .stageAccess(RenderGraphResourceAccess::BufferStorageRead);
        addAsyncAccess(dom, RenderGraphResourceAccess::BufferStorageRead);
    }
    if (useShadowed) {
        const uint32_t subTilesPerCardAxis = (layout.tile + kCardTileSize - 1u) / kCardTileSize;
        const uint64_t tileListWords = uint64_t(layout.capacity()) * subTilesPerCardAxis * subTilesPerCardAxis *
            (kCardTileMaxLights + 1u);
        auto& tileLightLists = reflection.addBufferOutput("cardTileLightLists",
            "Per-8x8 card sub-tile culled punctual light counts and indices")
            .buffer(tileListWords * sizeof(uint32_t), sizeof(uint32_t)).bufferLayout("u32").storageReadWrite()
            .stageAccess(RenderGraphResourceAccess::BufferStorageReadWrite);
        addAsyncAccess(tileLightLists, RenderGraphResourceAccess::BufferStorageReadWrite);
    }
    if (usesHardwareRayQuery()) {
        auto& as = reflection.addAccelerationStructureInput("accelerationStructure",
            "Current scene TLAS for card hardware shadows")
            .accelerationStructureRead().stageAccess(RenderGraphResourceAccess::AccelerationStructureShaderRead);
        addAsyncAccess(as, RenderGraphResourceAccess::AccelerationStructureShaderRead);
    }
    auto& lightingOut = reflection.addTextureOutput("lighting", "Scene-linear outgoing radiance")
        .texture2D(layout.edge, layout.edge).storageWrite().stageAccess(RenderGraphResourceAccess::TextureStorageWrite);
    lightingOut.format = Format::RGBA16Sfloat;
    addAsyncAccess(lightingOut, RenderGraphResourceAccess::TextureStorageWrite);
    if (exportDirectIrradiance()) {
        auto& directOut = reflection.addTextureOutput("directIrradiance",
            "Direct light irradiance before the card material response")
            .texture2D(layout.edge, layout.edge).storageWrite().stageAccess(RenderGraphResourceAccess::TextureStorageWrite);
        directOut.format = Format::RGBA32Sfloat;
        addAsyncAccess(directOut, RenderGraphResourceAccess::TextureStorageWrite);

        auto& prevIndirect = reflection.addTextureInput("previousIndirect",
            "Optional previous-frame Radiosity indirect irradiance for fused lighting combine")
            .texture2D(layout.edge, layout.edge).sampledRead().setOptional();
        prevIndirect.matchOutputExtent = false;
        prevIndirect.format = Format::RGBA16Sfloat;
        prevIndirect.stageAccess(RenderGraphResourceAccess::TextureSampleRead);
        addAsyncAccess(prevIndirect, RenderGraphResourceAccess::TextureSampleRead);
    }
    auto& cardsOut = reflection.addBufferOutput("cards", "World card boxes and scene object identity in atlas tile order")
        .buffer(layout.capacity() * sizeof(SurfaceCard), sizeof(SurfaceCard)).transferWrite()
        .stageAccess(RenderGraphResourceAccess::BufferStorageRead);
    addAsyncAccess(cardsOut, RenderGraphResourceAccess::BufferStorageRead);
    size_t directTableWords = 0;
    if (objectCardRanges()) {
        uint32_t directObjectCapacity = kLumenCardSceneDirectDefaultCapacity;
        if (context.runtimeScene != nullptr) {
            for (const auto& node : context.runtimeScene->renderNodes()) {
                const auto objectId = uint32_t(node.object);
                if (objectId < kLumenCardSceneDirectMaxCapacity) {
                    directObjectCapacity = std::max(directObjectCapacity, objectId + 1u);
                }
            }
        }
        directTableWords = kLumenCardSceneDirectHeaderWords + size_t(directObjectCapacity);
    }
    const auto metadataWords = objectCardRanges()
        ? kLumenCardSceneRangeBase + layout.capacity() * kLumenCardSceneRangeStride + directTableWords
        : kLumenCardSceneHeaderWords;
    reflection.addBufferOutput("scene", "Card count, tile resolution, scene identity and optional object ranges")
        .buffer(metadataWords * sizeof(uint32_t), sizeof(uint32_t)).bufferLayout("u32").transferWrite();
    if (persistentCards()) {
        auto& cardUpdates = reflection.addBufferOutput("cardUpdates", "Capture, direct lighting, and indirect history invalidation flags per tile")
            .buffer(layout.capacity() * sizeof(uint32_t), sizeof(uint32_t)).bufferLayout("u32").transferWrite();
        if (separateLighting() || exportDirectIrradiance()) {
            cardUpdates.stageAccess(RenderGraphResourceAccess::BufferStorageRead);
            addAsyncAccess(cardUpdates, RenderGraphResourceAccess::BufferStorageRead);
        }
        reflection.addBufferOutput("updateStatistics", "Full capture flag, captured cards, and relit cards")
            .buffer(3 * sizeof(uint32_t), sizeof(uint32_t)).bufferLayout("u32").transferWrite();
    }
    return reflection;
}

struct AutoCardBasis {
    float3 x, y, z;
};

const std::array<AutoCardBasis, 6> kAutoCardBases{{
    // Matches UE 5.7.4 MeshCardRepresentationUtilities 6-axis basis with x = cross(z, y).
    {{ 0.0f,  1.0f,  0.0f}, {0.0f, 0.0f, 1.0f}, {-1.0f,  0.0f,  0.0f}}, // 0: -X
    {{ 0.0f, -1.0f,  0.0f}, {0.0f, 0.0f, 1.0f}, { 1.0f,  0.0f,  0.0f}}, // 1: +X
    {{-1.0f,  0.0f,  0.0f}, {0.0f, 0.0f, 1.0f}, { 0.0f, -1.0f,  0.0f}}, // 2: -Y
    {{ 1.0f,  0.0f,  0.0f}, {0.0f, 0.0f, 1.0f}, { 0.0f,  1.0f,  0.0f}}, // 3: +Y
    {{ 1.0f,  0.0f,  0.0f}, {0.0f, 1.0f, 0.0f}, { 0.0f,  0.0f, -1.0f}}, // 4: -Z
    {{-1.0f,  0.0f,  0.0f}, {0.0f, 1.0f, 0.0f}, { 0.0f,  0.0f,  1.0f}}, // 5: +Z
}};

struct AutoCardSlab {
    uint32_t dir = 0u;
    float uMin = std::numeric_limits<float>::infinity();
    float uMax = -std::numeric_limits<float>::infinity();
    float vMin = std::numeric_limits<float>::infinity();
    float vMax = -std::numeric_limits<float>::infinity();
    float wMin = std::numeric_limits<float>::infinity();
    float wMax = -std::numeric_limits<float>::infinity();
    float areaWeight = 0.0f;

    void merge(const AutoCardSlab& other)
    {
        uMin = std::min(uMin, other.uMin);
        uMax = std::max(uMax, other.uMax);
        vMin = std::min(vMin, other.vMin);
        vMax = std::max(vMax, other.vMax);
        wMin = std::min(wMin, other.wMin);
        wMax = std::max(wMax, other.wMax);
        areaWeight += other.areaWeight;
    }
};

std::vector<scene::MeshCardBuildRecord> generateAutoMeshCards(
    const scene::Scene& scene, int32_t meshIndex, uint32_t maxCards)
{
    std::vector<scene::MeshCardBuildRecord> result;
    if (meshIndex < 0 || maxCards == 0u) { return result; }

    std::map<int32_t, const scene::RenderPrimitive*> sections;
    for (const auto& primitive : scene.renderPrimitives()) {
        if (primitive.meshIndex == meshIndex) {
            sections.try_emplace(primitive.primitiveIndex, &primitive);
        }
    }
    if (sections.empty()) { return result; }

    struct BucketTri {
        float uMin, uMax, vMin, vMax, wMin, wMax, wCenter, areaWeight;
    };
    std::array<std::vector<BucketTri>, 6> buckets;

    const auto& materials = scene.materials();
    for (const auto& [sectionIndex, primitive] : sections) {
        (void)sectionIndex;
        if (primitive->mode != 4 || primitive->positions.empty()) { continue; }
        bool doubleSided = false;
        if (primitive->materialIndex >= 0 && size_t(primitive->materialIndex) < materials.size()) {
            const auto& mat = materials[size_t(primitive->materialIndex)];
            if (mat.alphaMode == "BLEND" || mat.transmissionFactor > 0.25f) { continue; }
            doubleSided = mat.doubleSided;
        }
        const size_t posCount = primitive->positions.size();
        const size_t idxCount = primitive->indices.empty() ? posCount : primitive->indices.size();
        if (idxCount < 3u) { continue; }

        const auto addTriToDir = [&](uint32_t dir, float3 a, float3 b, float3 c, float weight) {
            const auto& basis = kAutoCardBases[dir];
            const float ua = dot(a, basis.x), ub = dot(b, basis.x), uc = dot(c, basis.x);
            const float va = dot(a, basis.y), vb = dot(b, basis.y), vc = dot(c, basis.y);
            const float wa = dot(a, basis.z), wb = dot(b, basis.z), wc = dot(c, basis.z);
            buckets[dir].push_back({
                std::min({ua, ub, uc}), std::max({ua, ub, uc}),
                std::min({va, vb, vc}), std::max({va, vb, vc}),
                std::min({wa, wb, wc}), std::max({wa, wb, wc}),
                (wa + wb + wc) * (1.0f / 3.0f),
                weight,
            });
        };

        for (size_t tri = 0; tri + 2u < idxCount; tri += 3u) {
            const uint32_t i0 = primitive->indices.empty() ? uint32_t(tri) : primitive->indices[tri];
            const uint32_t i1 = primitive->indices.empty() ? uint32_t(tri + 1u) : primitive->indices[tri + 1u];
            const uint32_t i2 = primitive->indices.empty() ? uint32_t(tri + 2u) : primitive->indices[tri + 2u];
            if (i0 >= posCount || i1 >= posCount || i2 >= posCount) { continue; }
            const float3 a = primitive->positions[i0];
            const float3 b = primitive->positions[i1];
            const float3 c = primitive->positions[i2];
            const float3 cp = cross(b - a, c - a);
            const float dblArea = length(cp);
            if (!std::isfinite(dblArea) || dblArea <= 1.0e-10f) { continue; }
            const float3 n = cp / dblArea;
            const float ax = std::abs(n.x), ay = std::abs(n.y), az = std::abs(n.z);
            uint32_t dir = 0u;
            if (ax >= ay && ax >= az) { dir = n.x < 0.0f ? 0u : 1u; }
            else if (ay >= az) { dir = n.y < 0.0f ? 2u : 3u; }
            else { dir = n.z < 0.0f ? 4u : 5u; }
            const float area = 0.5f * dblArea;
            const float weight = area * std::max(std::abs(dot(n, kAutoCardBases[dir].z)), 0.25f);
            addTriToDir(dir, a, b, c, weight);
            if (doubleSided) {
                addTriToDir(dir ^ 1u, a, b, c, weight);
            }
        }
    }

    // Split each cardinal direction into depth slabs along its normal so concave structures
    // (such as multi-tier shelves and recessed walls) capture unoccluded inner surfaces.
    std::array<std::vector<AutoCardSlab>, 6> dirSlabs;
    size_t totalSlabs = 0u;
    for (uint32_t dir = 0u; dir < 6u; ++dir) {
        auto& tris = buckets[dir];
        if (tris.empty()) { continue; }
        std::sort(tris.begin(), tris.end(), [](const BucketTri& lhs, const BucketTri& rhs) {
            return lhs.wCenter < rhs.wCenter;
        });
        float globalWMin = std::numeric_limits<float>::infinity();
        float globalWMax = -std::numeric_limits<float>::infinity();
        for (const auto& t : tris) {
            globalWMin = std::min(globalWMin, t.wMin);
            globalWMax = std::max(globalWMax, t.wMax);
        }
        const float wSpan = std::max(globalWMax - globalWMin, 1.0e-4f);
        const float splitGap = std::max(0.025f, 0.05f * wSpan);
        const float maxSlabThick = std::max(0.18f, 0.35f * wSpan);

        auto& slabs = dirSlabs[dir];
        for (const auto& t : tris) {
            if (slabs.empty()) {
                slabs.push_back({dir, t.uMin, t.uMax, t.vMin, t.vMax, t.wMin, t.wMax, t.areaWeight});
                continue;
            }
            auto& cur = slabs.back();
            const float gap = t.wMin - cur.wMax;
            const float nextThick = std::max(cur.wMax, t.wMax) - cur.wMin;
            const bool shouldSplit = (gap > splitGap) || (gap > 0.006f && nextThick > maxSlabThick);
            if (shouldSplit) {
                slabs.push_back({dir, t.uMin, t.uMax, t.vMin, t.vMax, t.wMin, t.wMax, t.areaWeight});
            } else {
                cur.uMin = std::min(cur.uMin, t.uMin);
                cur.uMax = std::max(cur.uMax, t.uMax);
                cur.vMin = std::min(cur.vMin, t.vMin);
                cur.vMax = std::max(cur.vMax, t.vMax);
                cur.wMin = std::min(cur.wMin, t.wMin);
                cur.wMax = std::max(cur.wMax, t.wMax);
                cur.areaWeight += t.areaWeight;
            }
        }
        totalSlabs += slabs.size();
    }

    // Merge closest adjacent slabs within the same direction until within the per-mesh card budget.
    while (totalSlabs > maxCards) {
        uint32_t bestDir = 6u;
        size_t bestIndex = 0u;
        float bestCost = std::numeric_limits<float>::infinity();
        for (uint32_t dir = 0u; dir < 6u; ++dir) {
            const auto& slabs = dirSlabs[dir];
            for (size_t i = 0u; i + 1u < slabs.size(); ++i) {
                const float gap = std::max(0.0f, slabs[i + 1u].wMin - slabs[i].wMax);
                const float mergedThick = std::max(slabs[i].wMax, slabs[i + 1u].wMax) -
                    std::min(slabs[i].wMin, slabs[i + 1u].wMin);
                const float cost = gap + 0.15f * mergedThick;
                if (cost < bestCost) {
                    bestCost = cost;
                    bestDir = dir;
                    bestIndex = i;
                }
            }
        }
        if (bestDir < 6u) {
            dirSlabs[bestDir][bestIndex].merge(dirSlabs[bestDir][bestIndex + 1u]);
            dirSlabs[bestDir].erase(dirSlabs[bestDir].begin() + ptrdiff_t(bestIndex + 1u));
            --totalSlabs;
        } else {
            // Every direction has at most 1 slab left, yet totalSlabs > maxCards (maxCards < 6):
            // drop the smallest projected-area cardinal direction.
            uint32_t dropDir = 6u;
            float minArea = std::numeric_limits<float>::infinity();
            for (uint32_t dir = 0u; dir < 6u; ++dir) {
                if (!dirSlabs[dir].empty() && dirSlabs[dir].front().areaWeight < minArea) {
                    minArea = dirSlabs[dir].front().areaWeight;
                    dropDir = dir;
                }
            }
            if (dropDir >= 6u) { break; }
            dirSlabs[dropDir].clear();
            --totalSlabs;
        }
    }

    for (uint32_t dir = 0u; dir < 6u; ++dir) {
        const auto& slabs = dirSlabs[dir];
        const auto& basis = kAutoCardBases[dir];
        for (size_t i = 0u; i < slabs.size(); ++i) {
            const auto& slab = slabs[i];
            const float uSpan = std::max(slab.uMax - slab.uMin, 0.0f);
            const float vSpan = std::max(slab.vMax - slab.vMin, 0.0f);
            const float wSpan = std::max(slab.wMax - slab.wMin, 0.0f);
            const float padXY = std::clamp(0.02f * std::max(uSpan, vSpan), 0.008f, 0.03f);
            float maxSafePadZ = 0.025f;
            if (i > 0u) {
                const float prevGap = slab.wMin - slabs[i - 1u].wMax;
                if (prevGap > 0.024f) { maxSafePadZ = std::min(maxSafePadZ, 0.4f * prevGap); }
            }
            if (i + 1u < slabs.size()) {
                const float nextGap = slabs[i + 1u].wMin - slab.wMax;
                if (nextGap > 0.024f) { maxSafePadZ = std::min(maxSafePadZ, 0.4f * nextGap); }
            }
            const float padZ = std::clamp(0.04f * std::max(wSpan, 0.05f), 0.012f, std::max(maxSafePadZ, 0.012f));
            const float uMid = 0.5f * (slab.uMin + slab.uMax);
            const float vMid = 0.5f * (slab.vMin + slab.vMax);
            const float wMid = 0.5f * (slab.wMin + slab.wMax);
            const float3 origin = basis.x * uMid + basis.y * vMid + basis.z * wMid;
            result.push_back({
                .origin = {origin.x, origin.y, origin.z},
                .axisX = {basis.x.x, basis.x.y, basis.x.z},
                .axisY = {basis.y.x, basis.y.y, basis.y.z},
                .axisZ = {basis.z.x, basis.z.y, basis.z.z},
                .extent = {
                    std::max(0.5f * uSpan + padXY, 0.012f),
                    std::max(0.5f * vSpan + padXY, 0.012f),
                    std::max(0.5f * wSpan + padZ, 0.012f),
                },
                .axisAlignedDirectionIndex = dir,
            });
        }
    }
    return result;
}

Result<std::unique_ptr<ShaderModule>> captureShader(Device& device, const char* entry, std::string& log)
{
    auto shader = ShaderRegistry::instance().getShader({.moduleName = kLumenSurfaceCacheShaderModule,
        .entryPointName = entry, .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, log);
    if (!shader) { return makeError(shader.error()); }
    return ShaderRegistry::instance().getShaderModule(device, {.spirv = shader->spirv, .debugName = entry});
}

Result<> LumenSurfaceCachePass::compile(const RenderGraphCompileContext& context, std::string& log)
{
    const auto exportIrradiance = properties().find("exportDirectIrradiance");
    if (exportIrradiance != properties().end() &&
        (!exportIrradiance->is_boolean() || (exportDirectIrradiance() && !shadowedLighting()))) {
        log = "Surface Cache exportDirectIrradiance must be a boolean and requires shadowedLighting when enabled";
        return makeError(Error::InvalidArgument);
    }
    const auto layout = readLayout(properties());
    if (!layout || !context.device || !context.graphicsQueue || !context.runtimeScene) {
        log = "Surface Cache requires a world scene, graphics queue and an atlas divisible by its tile resolution";
        return makeError(Error::InvalidArgument);
    }
    if (!context.device->capabilities().shaderStorageImageExtendedFormats) {
        log = "Surface Cache requires R16 storage image support";
        return makeError(Error::Unsupported);
    }
    const auto autoGenProp = properties().find("autoGenerateCards");
    if (autoGenProp != properties().end() && !autoGenProp->is_boolean()) {
        log = "Surface Cache autoGenerateCards must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto maxAutoCardsProp = properties().find("maxAutoCardsPerMesh");
    if (maxAutoCardsProp != properties().end() && (!maxAutoCardsProp->is_number_integer() ||
        maxAutoCardsProp->get<int64_t>() < 1 || maxAutoCardsProp->get<int64_t>() > 32)) {
        log = "Surface Cache maxAutoCardsPerMesh must be an integer from 1 to 32";
        return makeError(Error::InvalidArgument);
    }
    const uint32_t maxAutoCardsPerMesh = properties().value("maxAutoCardsPerMesh", 16u);
    const auto shadowed = properties().find("shadowedLighting");
    if (shadowed != properties().end() && !shadowed->is_boolean()) {
        log = "Surface Cache shadowedLighting must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto hardwareSunProp = properties().find("hardwareSunShadows");
    const bool hardwareSun = hardwareSunShadows();
    if (hardwareSunProp != properties().end() && (!hardwareSunProp->is_boolean() || (hardwareSun && !shadowedLighting()))) {
        log = "Surface Cache hardwareSunShadows must be a boolean and requires shadowedLighting when enabled";
        return makeError(Error::InvalidArgument);
    }
    const auto hardware = properties().find("hardwarePunctualShadows");
    const bool hardwarePunctual = hardwarePunctualShadows();
    if (hardware != properties().end() && (!hardware->is_boolean() || (hardwarePunctual && !shadowedLighting()))) {
        log = "Surface Cache hardwarePunctualShadows must be a boolean and requires shadowedLighting when enabled";
        return makeError(Error::InvalidArgument);
    }
    const auto rectHardware = properties().find("hardwareRectShadows");
    const bool hardwareRect = hardwareRectShadows();
    if (rectHardware != properties().end() && (!rectHardware->is_boolean() || (hardwareRect && !hardwarePunctual))) {
        log = "Surface Cache hardwareRectShadows must be a boolean and requires hardwarePunctualShadows when enabled";
        return makeError(Error::InvalidArgument);
    }
    const auto asyncProp = properties().find("asyncCompute");
    if (asyncProp != properties().end() && !asyncProp->is_boolean()) {
        log = "Surface Cache asyncCompute must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto sunMaxDistProp = properties().find("hardwareSunShadowMaxDistance");
    if (sunMaxDistProp != properties().end() && (!sunMaxDistProp->is_number() ||
        !std::isfinite(sunMaxDistProp->get<double>()) || sunMaxDistProp->get<double>() <= 0.0)) {
        log = "Surface Cache hardwareSunShadowMaxDistance must be a finite positive number";
        return makeError(Error::InvalidArgument);
    }
    hardwareSunShadowMaxDistance_ = properties().value("hardwareSunShadowMaxDistance", kDefaultHardwareSunShadowMaxDistance);
    const auto farFieldBiasProp = properties().find("farFieldBias");
    if (farFieldBiasProp != properties().end() && (!farFieldBiasProp->is_number() ||
        !std::isfinite(farFieldBiasProp->get<double>()) || farFieldBiasProp->get<double>() < 0.0)) {
        log = "Surface Cache farFieldBias must be a finite non-negative number";
        return makeError(Error::InvalidArgument);
    }
    farFieldBias_ = properties().value("farFieldBias", kDefaultFarFieldBias);
    const auto cullThresholdProp = properties().find("lightTileCullThreshold");
    if (cullThresholdProp != properties().end() && (!cullThresholdProp->is_number_integer() ||
        cullThresholdProp->get<double>() < 0.0 || cullThresholdProp->get<double>() > UINT32_MAX)) {
        log = "Surface Cache lightTileCullThreshold must be an unsigned integer";
        return makeError(Error::InvalidArgument);
    }
    lightTileCullThreshold_ = properties().value("lightTileCullThreshold", kDefaultLightTileCullThreshold);
    radiosityHistoryProducer_.clear();
    if (const auto producerProp = properties().find("radiosityHistoryProducer"); producerProp != properties().end()) {
        if (!producerProp->is_string() ||
            (!producerProp->get_ref<const std::string&>().empty() && !exportDirectIrradiance())) {
            log = "Surface Cache radiosityHistoryProducer must be a string and requires exportDirectIrradiance when non-empty";
            return makeError(Error::InvalidArgument);
        }
        radiosityHistoryProducer_ = producerProp->get_ref<const std::string&>();
    }
    lastRadiosityHistoryContent_.reset();
    const auto caps = context.device->capabilities();
    if ((hardwarePunctual || hardwareSun) && (!caps.rayQuery || !caps.rayTracingAccelerationStructure)) {
        log = "Surface Cache hardware shadows require ray queries and scene acceleration structures";
        return makeError(Error::Unsupported);
    }
    const auto persistent = properties().find("persistentCards");
    if (persistent != properties().end() && !persistent->is_boolean()) {
        log = "Surface Cache persistentCards must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto cardRanges = properties().find("objectCardRanges");
    if (cardRanges != properties().end() && !cardRanges->is_boolean()) {
        log = "Surface Cache objectCardRanges must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto directLightingBudget = properties().find("maxDirectLightingCardsPerFrame");
    if (directLightingBudget != properties().end() && (!directLightingBudget->is_number_integer() ||
            directLightingBudget->get<double>() < 0.0 || directLightingBudget->get<double>() > UINT32_MAX ||
            (*directLightingBudget != 0 && !persistentCards()))) {
        log = "Surface Cache maxDirectLightingCardsPerFrame must be an unsigned integer and requires persistentCards when positive";
        return makeError(Error::InvalidArgument);
    }
    maxDirectLightingCardsPerFrame_ = properties().value("maxDirectLightingCardsPerFrame", 0u);
    const auto prioritizeByView = properties().find("prioritizeDirectLightingByView");
    if (prioritizeByView != properties().end() && !prioritizeByView->is_boolean()) {
        log = "Surface Cache prioritizeDirectLightingByView must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    prioritizeDirectLightingByView_ = properties().value("prioritizeDirectLightingByView", false);
    const auto stochasticBudget = properties().find("maxStochasticDirectLightingCardsPerFrame");
    if (stochasticBudget != properties().end() && (!stochasticBudget->is_number_integer() ||
        stochasticBudget->get<double>() < 0.0 || stochasticBudget->get<double>() > UINT32_MAX ||
        (separateLighting() && !persistentCards()))) {
        log = "Surface Cache maxStochasticDirectLightingCardsPerFrame must be an unsigned integer and requires persistentCards when positive";
        return makeError(Error::InvalidArgument);
    }
    maxStochasticDirectLightingCardsPerFrame_ = properties().value("maxStochasticDirectLightingCardsPerFrame", 0u);
    const auto rectLightSamples = properties().find("rectLightSamples");
    if (rectLightSamples != properties().end() && (!rectLightSamples->is_number_integer() ||
        rectLightSamples->get<double>() < 0.0 || rectLightSamples->get<double>() > kRectReGIRLightsPerCell)) {
        log = "Surface Cache rectLightSamples must be an integer from 0 to 64";
        return makeError(Error::InvalidArgument);
    }
    rectLightSamples_ = properties().value("rectLightSamples", kDefaultRectLightSamples);
    captureGeometry_.reset();
    if (!persistentCards()) { published_.reset(); }
    else if (!published_) { published_ = std::make_shared<std::optional<PublishedSurfaceCache>>(); }
    layout_ = *layout;
    device_ = context.device;
    fields_.clear();
    const auto& scene = *context.runtimeScene;
    try {
        for (const auto& value : properties().value("meshCardPaths", std::vector<std::string>{})) {
            const auto path = std::filesystem::path(PROJECT_SOURCE_DIR) / value;
            scene::MeshCards field;
            scene::MeshDistanceFieldGeometry geometry;
            if (!scene::loadMeshCards(path, field, log) ||
                !scene::getMeshDistanceFieldGeometry(scene, field.sourceMeshIndex, geometry, log)) {
                return makeError(Error::InvalidArgument);
            }
            if (field.sourceFingerprint != geometry.fingerprint ||
                !fields_.try_emplace(field.sourceMeshIndex, std::move(field.cards)).second) {
                log = "Mesh card source changed or is bound more than once: " + path.string();
                return makeError(Error::InvalidArgument);
            }
        }
    } catch (const nlohmann::json::exception& e) {
        log = e.what();
        return makeError(Error::InvalidArgument);
    }

    if (autoGenerateCards()) {
        // Count visible object instances per unbaked mesh so auto-generated cards stay within atlas capacity.
        std::unordered_map<int32_t, uint32_t> autoMeshInstanceCounts;
        uint32_t bakedCardsTotal = 0u;
        const auto& nodes = scene.renderNodes();
        for (size_t first = 0u; first < nodes.size();) {
            const auto& node = nodes[first];
            size_t last = first + 1u;
            while (last < nodes.size() && nodes[last].object == node.object) { ++last; }
            first = last;
            if (!node.visible || node.renderPrimitiveIndex >= scene.renderPrimitives().size()) { continue; }
            const int32_t meshIndex = scene.renderPrimitives()[node.renderPrimitiveIndex].meshIndex;
            if (const auto baked = fields_.find(meshIndex); baked != fields_.end()) {
                bakedCardsTotal += uint32_t(baked->second.size());
            } else if (meshIndex >= 0) {
                ++autoMeshInstanceCounts[meshIndex];
            }
        }
        const uint32_t availableSlots = layout_.capacity() > bakedCardsTotal ? (layout_.capacity() - bakedCardsTotal) : 0u;
        uint32_t totalAutoInstances = 0u;
        for (const auto& [meshIdx, count] : autoMeshInstanceCounts) {
            (void)meshIdx;
            totalAutoInstances += count;
        }
        uint32_t effectivePerMeshCap = maxAutoCardsPerMesh;
        if (totalAutoInstances > 0u && availableSlots > 0u) {
            const uint32_t conservativeCap = std::max(1u, availableSlots / totalAutoInstances);
            if (effectivePerMeshCap * totalAutoInstances > availableSlots) {
                effectivePerMeshCap = std::min(effectivePerMeshCap, conservativeCap);
            }
        }
        size_t autoCardCount = 0u;
        size_t autoMeshCount = 0u;
        for (const auto& [meshIdx, instCount] : autoMeshInstanceCounts) {
            (void)instCount;
            auto cards = generateAutoMeshCards(scene, meshIdx, effectivePerMeshCap);
            if (!cards.empty()) {
                autoCardCount += cards.size();
                ++autoMeshCount;
                fields_.try_emplace(meshIdx, std::move(cards));
            }
        }
        spdlog::info("[LumenSurfaceCache] autoGenerateCards created {} cards across {} meshes (cap {}/mesh, atlas capacity {})",
            autoCardCount, autoMeshCount, effectivePerMeshCap, layout_.capacity());
    }

    if (!fields_.empty() && !scene.textures().empty()) {
        if (context.preparedScene && context.preparedScene->snapshot &&
            context.preparedScene->snapshot->pathTraceResources &&
            context.preparedScene->snapshot->pathTraceResources->valid()) {
            materialResources_ = *context.preparedScene->snapshot->pathTraceResources;
        } else if (auto r = materialResources_.prepare(*device_, *context.graphicsQueue, properties(), &scene, log); !r) {
            return r;
        }
    } else {
        materialResources_ = {};
    }
    auto vertex = captureShader(*device_, "surfaceCacheCaptureVertexMain", log);
    if (!vertex) { return makeError(vertex.error()); }
    auto fragment = captureShader(*device_, "surfaceCacheCaptureFragmentMain", log);
    if (!fragment) { return makeError(fragment.error()); }
    auto pipeline = ShaderRegistry::instance().getGraphicsPipeline(*device_, {
        .vertexShader = {vertex->get()}, .fragmentShader = {fragment->get()},
        .colorFormats = {kCaptureFormats[0], kCaptureFormats[1], kCaptureFormats[2]},
        .colorAttachmentCount = 3, .depthStencilFormat = Format::D32Sfloat,
        .rasterization = {.cullMode = CullMode::Back, .frontFace = FrontFace::Clockwise},
        .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::GreaterEqual},
        .usesBindlessHeap = true});
    if (!pipeline) { return makeError(pipeline.error()); }
    pipeline_ = std::move(*pipeline);
    const SlangMacroDefine rectComposeDefines[]{{"METALLIC_SURFACE_CACHE_HARDWARE_RAY_QUERY", "1"},
        {"METALLIC_SURFACE_CACHE_HARDWARE_RECT_SHADOWS", "1"}};
    const std::span<const SlangMacroDefine> rectDefines = hardwareRect
        ? std::span<const SlangMacroDefine>{rectComposeDefines}
        : std::span<const SlangMacroDefine>{};
    if (separateLighting()) {
        if (auto r = ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = kLumenSurfaceCacheShaderModule, .entryPointName = "surfaceCacheComposeLightingMain",
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = rectDefines},
                {.parameters = hardwareRect ? parameterAbi<HardwareRectComposeParams>(kHardwareRectComposeABI) :
                        parameterAbi<ComposeLightingParams>(kComposeLightingABI),
                    .debugName = "LumenSurfaceCacheComposeLighting"}, composeLighting_, log); !r) {
            return r;
        }
    }
    if (shadowedLighting()) {
        if (auto r = ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = kLumenSurfaceCacheShaderModule, .entryPointName = "surfaceCacheEncodeDepthMain",
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = parameterAbi<EncodeDepthParams>(kEncodeDepthABI),
                    .debugName = "LumenSurfaceCacheEncodeDepth"}, encodeDepth_, log); !r) {
            return r;
        }
        const uint32_t waveOpSize = selectLightTileWaveOpSize(caps);
        const SlangMacroDefine lightTileDefines[]{
            {"METALLIC_SURFACE_CACHE_BUILD_LIGHT_TILES", "1"},
            {"METALLIC_SURFACE_CACHE_LIGHT_TILE_WAVE_SIZE",
                waveOpSize == 64u ? "64" : (waveOpSize == 32u ? "32" : "0")},
            {"METALLIC_SURFACE_CACHE_LIGHT_TILE_GROUP_SIZE", waveOpSize == 64u ? "64" : "32"},
        };
        if (auto r = ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = kLumenSurfaceCacheShaderModule, .entryPointName = "lumenCardBuildLightTilesMain",
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = lightTileDefines},
                {.parameters = parameterAbi<BuildLightTilesParams>(kBuildLightTilesABI),
                    .debugName = "LumenSurfaceCacheBuildLightTiles"}, buildLightTiles_, log); !r) {
            return r;
        }
    }
    const bool useShadows = shadowedLighting();
    const bool anyHardware = useShadows && (hardwareSun || hardwarePunctual || hardwareRect);
    std::vector<SlangMacroDefine> hardwareLighting;
    if (anyHardware) {
        hardwareLighting.push_back({"METALLIC_SURFACE_CACHE_HARDWARE_RAY_QUERY", "1"});
        if (hardwareSun) { hardwareLighting.push_back({"METALLIC_SURFACE_CACHE_HARDWARE_SUN_SHADOWS", "1"}); }
        if (hardwarePunctual) { hardwareLighting.push_back({"METALLIC_SURFACE_CACHE_HARDWARE_LOCAL_SHADOWS", "1"}); }
        if (hardwareRect) { hardwareLighting.push_back({"METALLIC_SURFACE_CACHE_HARDWARE_RECT_SHADOWS", "1"}); }
        if (hardwareSun && hardwarePunctual && hardwareRect) {
            hardwareLighting.push_back({"METALLIC_SURFACE_CACHE_HARDWARE_ONLY_SHADOWS", "1"});
        }
    }
    const auto lightingAbi = !useShadows ? parameterAbi<ResolveParams>(kResolveABI) :
        anyHardware ? parameterAbi<HardwareLightingParams>(kHardwareLightingABI) :
        parameterAbi<ShadowedLightingParams>(kShadowedLightingABI);
    for (bool physical : {true, false}) {
        std::vector<SlangMacroDefine> lightingDefines(hardwareLighting.begin(), hardwareLighting.end());
        if (!physical) { lightingDefines.push_back({"METALLIC_SURFACE_CACHE_AUTHORED_SUN", "1"}); }
        if (auto r = ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = kLumenSurfaceCacheShaderModule, .entryPointName = useShadows ? "surfaceCacheShadowedLightingMain" : "surfaceCacheResolveMain",
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = lightingDefines},
                {.parameters = lightingAbi, .debugName = useShadows ? "LumenSurfaceCacheShadowedLighting" : "LumenSurfaceCacheResolve"},
                cardLighting_[physical], log); !r) { return r; }
    }
    return {};
}

Result<std::unique_ptr<Buffer>> upload(Device& device, std::span<const std::byte> bytes, BufferUsageBits usage)
{
    const QueueAccessBits queueAccess = hasFlag(usage, BufferUsageBits::Storage)
        ? (QueueAccessBits::Graphics | QueueAccessBits::Compute) : QueueAccessBits::Graphics;
    auto buffer = device.createBuffer({.size = bytes.size(), .usage = usage, .memoryLocation = MemoryLocation::HostUpload,
        .queueAccess = queueAccess});
    if (!buffer) { return makeError(buffer.error()); }
    void* data = (*buffer)->map();
    if (!data) { return makeError(Error::Failure); }
    std::memcpy(data, bytes.data(), bytes.size());
    (*buffer)->flush();
    (*buffer)->unmap();
    return buffer;
}

void appendGeometry(const scene::RenderPrimitive& primitive, const InstanceTransform& transform,
    bool mirrored, std::vector<CaptureVertex>& vertices)
{
    const size_t indexCount = primitive.indices.empty() ? primitive.positions.size() : primitive.indices.size();
    for (size_t triangle = 0; triangle < indexCount; triangle += 3) {
        const auto index = [&](size_t corner) {
            return primitive.indices.empty() ? uint32_t(triangle + corner) : primitive.indices[triangle + corner];
        };
        const std::array indices{index(0), index(mirrored ? 2 : 1), index(mirrored ? 1 : 2)};
        const auto a = transform.position(primitive.positions[indices[0]]);
        const auto b = transform.position(primitive.positions[indices[1]]);
        const auto c = transform.position(primitive.positions[indices[2]]);
        const auto crossProduct = cross(b - a, c - a);
        if (dot(crossProduct, crossProduct) == 0.0f) { continue; }
        const auto faceNormal = normalize(crossProduct);
        Float4 triangleTangent{};
        if (!primitive.hasAuthoredTangents && !primitive.texcoords0.empty()) {
            const auto uv1 = primitive.texcoords0[indices[1]] - primitive.texcoords0[indices[0]];
            const auto uv2 = primitive.texcoords0[indices[2]] - primitive.texcoords0[indices[0]];
            const float determinant = uv1.x * uv2.y - uv1.y * uv2.x;
            if (determinant != 0.0f) {
                const auto tangent = ((b - a) * uv2.y - (c - a) * uv1.y) / determinant;
                const auto bitangent = ((c - a) * uv1.x - (b - a) * uv2.x) / determinant;
                triangleTangent = pack(normalize(tangent), dot(cross(faceNormal, tangent), bitangent) < 0.0f ? -1.0f : 1.0f);
            }
        }
        for (const uint32_t vertex : indices) {
            const auto normal = primitive.hasAuthoredNormals ? transform.normal(primitive.normals[vertex]) : faceNormal;
            auto tangent = triangleTangent;
            if (primitive.hasAuthoredTangents) {
                const auto t = primitive.tangents[vertex];
                tangent = pack(normalize(transform.vector(float3(t.x, t.y, t.z))), mirrored ? -t.w : t.w);
            }
            const auto uv = primitive.texcoords0.empty() ? float2(0.0f) : primitive.texcoords0[vertex];
            vertices.push_back({pack(transform.position(primitive.positions[vertex]), 1.0f),
                pack(normal), tangent, {uv.x, uv.y, 0.0f, 0.0f}});
        }
    }
}

Result<> LumenSurfaceCachePass::gather(const scene::Scene& scene, std::vector<SurfaceCard>& cards,
    std::vector<CaptureCard>& draws, std::vector<CaptureSection>& sections, std::vector<CaptureVertex>& vertices) const
{
    const auto& nodes = scene.renderNodes();
    for (size_t first = 0; first < nodes.size();) {
        const auto& node = nodes[first];
        size_t last = first + 1;
        while (last < nodes.size() && nodes[last].object == node.object) { ++last; }
        const auto& primitive = scene.renderPrimitives()[node.renderPrimitiveIndex];
        const auto field = fields_.find(primitive.meshIndex);
        const size_t firstNode = first;
        first = last;
        if (!node.visible || field == fields_.end() || field->second.empty()) { continue; }

        const auto objectSections = std::span(nodes).subspan(firstNode, last - firstNode);
        // The card layout was baked with every section sharing the same placement.
        if (std::ranges::any_of(objectSections.subspan(1), [&](const auto& section) {
                return !std::ranges::equal(node.worldMatrix.a, section.worldMatrix.a);
            })) { continue; }

        const auto& m = node.worldMatrix.a;
        const InstanceTransform transform{{m[0], m[1], m[2]}, {m[4], m[5], m[6]}, {m[8], m[9], m[10]}, {m[12], m[13], m[14]}};
        const float determinant = dot(transform.x, cross(transform.y, transform.z));
        if (!std::isfinite(determinant) || determinant == 0.0f) { continue; }
        const float3 x = normalize(transform.x), y = normalize(transform.y), z = normalize(transform.z);
        if (std::abs(dot(x, y)) >= 1.0e-4f || std::abs(dot(x, z)) >= 1.0e-4f || std::abs(dot(y, z)) >= 1.0e-4f) {
            continue;
        }
        if (draws.size() + field->second.size() > cards.size()) {
            spdlog::error("Surface Cache card count exceeds its atlas capacity of {} tiles", cards.size());
            return makeError(Error::InvalidArgument);
        }

        const uint32_t beginSection = uint32_t(sections.size());
        for (const auto& sectionNode : objectSections) {
            const auto& part = scene.renderPrimitives()[sectionNode.renderPrimitiveIndex];
            const size_t vertexCount = part.indices.empty() ? part.positions.size() : part.indices.size();
            if (vertexCount > UINT32_MAX - vertices.size()) { return makeError(Error::Unsupported); }
            const auto offset = uint32_t(vertices.size());
            appendGeometry(part, transform, determinant < 0.0f, vertices);
            if (vertices.size() != offset) {
                const auto material = sectionNode.materialIndex >= 0 ? sectionNode.materialIndex : part.materialIndex;
                sections.push_back({offset, uint32_t(vertices.size()) - offset, material});
            }
        }
        const uint32_t sectionCount = uint32_t(sections.size()) - beginSection;
        if (sectionCount == 0) { continue; }
        uint32_t sourceCard = 0;
        for (const auto& card : field->second) {
            cards[draws.size()] = makeCard(card, transform, uint32_t(node.object), uint32_t(primitive.meshIndex));
            draws.push_back({beginSection, sectionCount, sourceCard++, node.transformRevision});
        }
    }
    return {};
}

Float4 rectGridCenterRadius(std::span<const SurfaceCard> cards)
{
    Float4 centerRadius{};
    for (size_t axis = 0; axis < 3; ++axis) {
        float lower = std::numeric_limits<float>::infinity();
        float upper = -lower;
        for (const auto& card : cards) {
            const float extent = std::abs(card.axisX[axis] * card.axisX[3]) +
                std::abs(card.axisY[axis] * card.axisY[3]) + std::abs(card.axisZ[axis] * card.axisZ[3]);
            lower = std::min(lower, card.origin[axis] - extent);
            upper = std::max(upper, card.origin[axis] + extent);
        }
        centerRadius[axis] = std::midpoint(lower, upper);
        centerRadius[3] = std::max(centerRadius[3], upper - centerRadius[axis]);
    }
    // Reserve room for the sampling jitter on either side of the card bounds.
    centerRadius[3] = std::max(centerRadius[3], 0.01f) *
        (float(kRectReGIRGridSize) / (float(kRectReGIRGridSize) - 2.0f * kRectReGIRJitter));
    return centerRadius;
}

Result<> LumenSurfaceCachePass::prepareCaptureGeometry(const scene::Scene& scene)
{
    // The scene identity covers imported geometry and section material indices.
    const CaptureGeometryRevision revision{scene.resourceIdentity(), scene.geometryTransformRevision(),
        scene.visibilityRevision(), scene.sceneGraph().structuralRevision()};
    if (captureGeometry_ && captureGeometry_->revision == revision) { return {}; }

    CaptureGeometry geometry{.revision = revision};
    geometry.cards.resize(layout_.capacity());
    std::vector<CaptureVertex> vertices;
    if (auto result = gather(scene, geometry.cards, geometry.cardsToDraw, geometry.sections, vertices); !result) {
        return result;
    }
    if (!geometry.cardsToDraw.empty()) {
        geometry.rectGridCenterRadius = rectGridCenterRadius(std::span(geometry.cards).first(geometry.cardsToDraw.size()));
    }
    if (!vertices.empty()) {
        auto buffer = upload(*device_, std::as_bytes(std::span(vertices)), BufferUsageBits::Storage);
        if (!buffer) { return makeError(buffer.error()); }
        geometry.vertexBuffer = std::move(*buffer);
    }
    captureGeometry_ = std::make_shared<CaptureGeometry>(std::move(geometry));
    return {};
}

CaptureMaterial captureMaterial(const scene::RenderMaterial& source)
{
    const auto material = resolveWorkingMaterial(source);
    CaptureMaterial params{};
    params.baseColor = {material.baseColorFactor.x, material.baseColorFactor.y, material.baseColorFactor.z, 1.0f};
    params.emissive = pack(material.emissiveFactor, material.unlit ? 1.0f : 0.0f);
    params.material = {material.metallicFactor, material.specularFactor, 1.0f, material.normalTextureScale};
    const std::array textures{material.baseColorTexture, material.metallicRoughnessTexture, material.emissiveTexture,
        material.normalTexture};
    for (size_t i = 0; i < textures.size(); ++i) {
        const auto& info = textures[i];
        params.textures[i] = info.textureIndex;
        const auto& uv = info.uvTransform;
        params.textureTransforms[i * 2] = {uv[0], uv[1], uv[2], float(textureColorFlags(info.colorMetadata))};
        params.textureTransforms[i * 2 + 1] = {uv[3], uv[4], uv[5], 0.0f};
    }
    return params;
}

const CaptureMaterial& defaultCaptureMaterial()
{
    static const CaptureMaterial material = captureMaterial(scene::RenderMaterial{});
    return material;
}

const CaptureMaterial& captureMaterialAt(const CaptureMaterials& materials, int32_t index)
{
    return index >= 0 ? materials.records[size_t(index)] : defaultCaptureMaterial();
}

std::shared_ptr<const CaptureMaterials> captureMaterials(const scene::Scene& scene)
{
    auto materials = std::make_shared<CaptureMaterials>();
    materials->revision = scene.materialRevision();
    materials->records.reserve(scene.materials().size());
    for (const auto& material : scene.materials()) { materials->records.push_back(captureMaterial(material)); }
    return materials;
}

bool sameCardRoster(const CaptureGeometry& previous, const CaptureGeometry& next)
{
    if (&previous == &next) { return true; }
    if (previous.revision.sceneIdentity != next.revision.sceneIdentity ||
        previous.cardsToDraw.size() != next.cardsToDraw.size()) {
        return false;
    }
    for (size_t i = 0; i < next.cardsToDraw.size(); ++i) {
        if (previous.cards[i].metadata != next.cards[i].metadata ||
            previous.cardsToDraw[i].sourceCard != next.cardsToDraw[i].sourceCard) {
            return false;
        }
    }
    return true;
}

bool sameCardMaterials(size_t slot, const PublishedSurfaceCache& previous, const PublishedSurfaceCache& next)
{
    if (previous.geometry == next.geometry && previous.materials == next.materials) { return true; }
    const auto& oldCard = previous.geometry->cardsToDraw[slot];
    const auto& newCard = next.geometry->cardsToDraw[slot];
    if (oldCard.sectionCount != newCard.sectionCount) { return false; }
    for (size_t i = 0; i < newCard.sectionCount; ++i) {
        const auto& oldSection = previous.geometry->sections[oldCard.firstSection + i];
        const auto& newSection = next.geometry->sections[newCard.firstSection + i];
        if (captureMaterialAt(*previous.materials, oldSection.materialIndex) !=
            captureMaterialAt(*next.materials, newSection.materialIndex)) { return false; }
    }
    return true;
}

SurfaceCacheUpdate planSurfaceCacheUpdate(const PublishedSurfaceCache* previous, PublishedSurfaceCache& next,
    uint32_t capacity, uint32_t maxDirectLightingCardsPerFrame, uint32_t maxStochasticCardsPerFrame,
    const ViewConstants* view, bool prioritizeDirectLightingByView)
{
    SurfaceCacheUpdate update;
    update.fullCapture = !previous || !sameCardRoster(*previous->geometry, *next.geometry);
    update.uploadCards = update.fullCapture;
    update.flags.resize(capacity);
    const bool changedLights = previous && !previous->lighting.sameLights(next.lighting);
    const bool changedNonSunLighting = previous && previous->nonSunLightingRevision != next.nonSunLightingRevision;
    const bool resetIndirect = changedLights && (!next.nonSunLightingRevision || changedNonSunLighting ||
        !previous->lighting.sameLocalLights(next.lighting));
    const bool hardwareRectLighting = next.lighting.hardwareRectShadows && !next.lighting.rectLights.empty();
    const bool stochastic = maxStochasticCardsPerFrame != 0u && (hardwareRectLighting || next.lighting.rectLightSamples != 0u);
    const bool changedRectVisibility = previous && hardwareRectLighting &&
        (previous->geometry->revision != next.geometry->revision || previous->materials != next.materials);
    const bool resetStochastic = stochastic &&
        (update.fullCapture || changedRectVisibility || !previous->lighting.sameRectLighting(next.lighting));
    const bool continueLighting = !update.fullCapture && !previous->pendingLighting.empty();
    // An opacity-mode edit can change hardware occlusion on other cards.
    const bool changedShadowMaterials = previous && previous->materials != next.materials &&
        ((next.lighting.hardwarePunctualShadows && next.lighting.punctual.size() > 1u) ||
            (next.lighting.hardwareSunShadows && next.lighting.sunCastsShadow && next.lighting.illuminance != Float4{}));
    update.publish = !previous || previous->geometry != next.geometry || previous->materials != next.materials ||
        changedLights || changedNonSunLighting || previous->lighting.clipmapEye != next.lighting.clipmapEye || continueLighting;
    if (!update.publish && !stochastic) { return update; }
    const bool allLighting = update.fullCapture || changedLights || changedShadowMaterials || changedRectVisibility || (next.lighting.tracesShadows() &&
        (previous->geometry->revision != next.geometry->revision || previous->lighting.clipmapEye != next.lighting.clipmapEye));
    const bool budgetLighting = !update.fullCapture && maxDirectLightingCardsPerFrame != 0;
    const uint32_t cardCount = uint32_t(next.geometry->cardsToDraw.size());
    if (!update.fullCapture) {
        next.nextLightingSlot = previous->nextLightingSlot;
        next.nextStochasticSlot = previous->nextStochasticSlot;
    }
    if (continueLighting) {
        next.pendingLighting = previous->pendingLighting;
        next.pendingLightingAge = previous->pendingLightingAge;
    }
    if (budgetLighting && allLighting && next.pendingLighting.empty()) { next.pendingLighting.resize(cardCount); }
    if (budgetLighting && next.pendingLightingAge.size() != next.pendingLighting.size()) {
        next.pendingLightingAge.assign(next.pendingLighting.size(), 0u);
    }
    const uint32_t relightFlags = kLumenCardRelit | (resetIndirect ? kLumenCardResetLighting : 0u);

    for (uint32_t slot = 0; slot < cardCount; ++slot) {
        bool capture = update.fullCapture;
        if (!capture) {
            const bool transformed = previous->geometry->cardsToDraw[slot].transformRevision !=
                next.geometry->cardsToDraw[slot].transformRevision;
            update.uploadCards = update.uploadCards || transformed;
            capture = transformed || !sameCardMaterials(slot, *previous, next);
        }
        if (capture) {
            update.captureTiles.push_back(slot);
            update.flags[slot] |= kLumenCardCaptured;
        }
        const uint32_t pending = next.pendingLighting.empty() ? 0u : next.pendingLighting[slot];
        uint32_t wanted = pending | (allLighting || capture ? relightFlags : 0u);
        if (wanted == 0) { continue; }
        if (!stochastic) { wanted &= ~kLumenCardResetStochasticLighting; }
        else if (resetStochastic || capture) { wanted |= kLumenCardResetStochasticLighting; }
        if (budgetLighting && !capture) {
            if (next.pendingLighting.empty()) {
                next.pendingLighting.resize(cardCount, 0u);
                next.pendingLightingAge.resize(cardCount, 0u);
            }
            next.pendingLighting[slot] = wanted;
        } else {
            update.lightingTiles.push_back(slot);
            update.flags[slot] |= wanted;
            if (pending != 0) {
                next.pendingLighting[slot] = 0;
                if (slot < next.pendingLightingAge.size()) { next.pendingLightingAge[slot] = 0; }
            }
        }
    }
    if (budgetLighting && !next.pendingLighting.empty()) {
        const auto first = next.nextLightingSlot;
        if (prioritizeDirectLightingByView && view && next.geometry && next.geometry->cards.size() >= cardCount) {
            const auto asVector = [](const float (&xyz)[4]) { return float3(xyz[0], xyz[1], xyz[2]); };
            const auto& camera = view->current;
            const float3 eye = asVector(camera.eye);
            const auto rawPlanes = gpuSceneLightFrustumPlanes(eye, asVector(camera.center),
                asVector(camera.upProjection), camera.viewport[0], camera.viewport[3],
                camera.clipOrtho[0], camera.clipOrtho[1], camera.upProjection[3] > 0.5f ? camera.clipOrtho[2] : 0.0f);
            std::array<std::array<float, 4>, 6> planes{};
            for (size_t i = 0; i < rawPlanes.size(); ++i) {
                const auto& plane = rawPlanes[i];
                const float length = std::sqrt(plane.x * plane.x + plane.y * plane.y + plane.z * plane.z);
                const float scale = length > 0.0f ? -1.0f / length : 0.0f;
                planes[i] = {plane.x * scale, plane.y * scale, plane.z * scale, plane.w * scale};
            }
            struct Candidate {
                uint32_t slot = 0;
                uint32_t order = 0;
                float priority = 0.0f;
            };
            std::vector<Candidate> candidates;
            candidates.reserve(cardCount);
            constexpr float kMaxDistanceFromFrustum = 5.0f;
            for (uint32_t offset = 0; offset < cardCount; ++offset) {
                const uint32_t slot = (first + offset) % cardCount;
                if (next.pendingLighting[slot] == 0u) { continue; }
                const SurfaceCard& card = next.geometry->cards[slot];
                const float relX = eye.x - card.origin[0];
                const float relY = eye.y - card.origin[1];
                const float relZ = eye.z - card.origin[2];
                const float localX = relX * card.axisX[0] + relY * card.axisX[1] + relZ * card.axisX[2];
                const float localY = relX * card.axisY[0] + relY * card.axisY[1] + relZ * card.axisY[2];
                const float localZ = relX * card.axisZ[0] + relY * card.axisZ[1] + relZ * card.axisZ[2];
                const float dx = std::max(std::abs(localX) - card.axisX[3], 0.0f);
                const float dy = std::max(std::abs(localY) - card.axisY[3], 0.0f);
                const float dz = std::max(std::abs(localZ) - card.axisZ[3], 0.0f);
                const float distance = std::sqrt(dx * dx + dy * dy + dz * dz);
                const float worldExtentX = std::abs(card.axisX[0]) * card.axisX[3] +
                    std::abs(card.axisY[0]) * card.axisY[3] + std::abs(card.axisZ[0]) * card.axisZ[3];
                const float worldExtentY = std::abs(card.axisX[1]) * card.axisX[3] +
                    std::abs(card.axisY[1]) * card.axisY[3] + std::abs(card.axisZ[1]) * card.axisZ[3];
                const float worldExtentZ = std::abs(card.axisX[2]) * card.axisX[3] +
                    std::abs(card.axisY[2]) * card.axisY[3] + std::abs(card.axisZ[2]) * card.axisZ[3];
                bool nearFrustum = true;
                for (const auto& plane : planes) {
                    const float centerDist = plane[0] * card.origin[0] + plane[1] * card.origin[1] +
                        plane[2] * card.origin[2] + plane[3];
                    const float radius = worldExtentX * std::abs(plane[0]) +
                        worldExtentY * std::abs(plane[1]) + worldExtentZ * std::abs(plane[2]);
                    nearFrustum = nearFrustum && (centerDist <= radius + kMaxDistanceFromFrustum);
                }
                const uint32_t age = slot < next.pendingLightingAge.size() ? next.pendingLightingAge[slot] : 0u;
                const float priority = (nearFrustum ? 2.0f : 1.0f) * (1.0f + 0.5f * float(age)) /
                    (1.0f + 0.1f * distance);
                candidates.push_back({slot, offset, priority});
            }
            std::ranges::stable_sort(candidates, [](const Candidate& a, const Candidate& b) {
                if (a.priority != b.priority) { return a.priority > b.priority; }
                return a.order < b.order;
            });
            for (const auto& candidate : candidates) {
                if (update.lightingTiles.size() >= maxDirectLightingCardsPerFrame) { break; }
                const uint32_t slot = candidate.slot;
                const uint32_t wanted = next.pendingLighting[slot];
                update.lightingTiles.push_back(slot);
                update.flags[slot] |= wanted;
                next.pendingLighting[slot] = 0;
                if (slot < next.pendingLightingAge.size()) { next.pendingLightingAge[slot] = 0; }
                next.nextLightingSlot = (slot + 1) % cardCount;
            }
            for (uint32_t slot = 0; slot < cardCount && slot < next.pendingLightingAge.size(); ++slot) {
                if (next.pendingLighting[slot] != 0u) { ++next.pendingLightingAge[slot]; }
            }
        } else {
            // Keep the cursor across light edits so an animated light cannot starve later atlas slots.
            for (uint32_t offset = 0; offset < cardCount && update.lightingTiles.size() < maxDirectLightingCardsPerFrame; ++offset) {
                const auto slot = (first + offset) % cardCount;
                const uint32_t wanted = next.pendingLighting[slot];
                if (wanted == 0) { continue; }
                update.lightingTiles.push_back(slot);
                update.flags[slot] |= wanted;
                next.pendingLighting[slot] = 0;
                if (slot < next.pendingLightingAge.size()) { next.pendingLightingAge[slot] = 0; }
                next.nextLightingSlot = (slot + 1) % cardCount;
            }
        }
    }
    if (std::ranges::none_of(next.pendingLighting, [](uint32_t flags) { return flags != 0; })) {
        next.pendingLighting.clear();
        next.pendingLightingAge.clear();
    }

    if (maxStochasticCardsPerFrame == 0u) { return update; }
    update.compositionTiles = update.lightingTiles;
    if (!stochastic) { return update; }

    for (const auto slot : update.lightingTiles) {
        if (update.flags[slot] & kLumenCardResetStochasticLighting) {
            update.flags[slot] |= kLumenCardStochasticRelit;
            update.sampledStochastic = true;
        }
    }
    // Opportunistic refresh has its own round robin. Cards waiting for a
    // mandatory relight still hold the previous deterministic base.
    const auto first = next.nextStochasticSlot;
    uint32_t refreshed = 0u;
    for (uint32_t offset = 0; offset < cardCount && refreshed < maxStochasticCardsPerFrame; ++offset) {
        const auto slot = (first + offset) % cardCount;
        if ((update.flags[slot] & kLumenCardStochasticRelit) ||
            (!next.pendingLighting.empty() && next.pendingLighting[slot] != 0u)) { continue; }
        if (!(update.flags[slot] & kLumenCardRelit)) { update.compositionTiles.push_back(slot); }
        update.flags[slot] |= kLumenCardRelit | kLumenCardStochasticRelit;
        next.nextStochasticSlot = (slot + 1u) % cardCount;
        ++refreshed;
    }
    update.sampledStochastic = update.sampledStochastic || refreshed != 0u;
    update.publish = update.publish || refreshed != 0u;
    return update;
}

void LumenSurfaceCachePass::bindMaterial(ParameterWriter& writer, const CaptureMaterial& material, CaptureParams& params) const
{
    params.baseColor = material.baseColor;
    params.emissive = material.emissive;
    params.material = material.material;
    params.textureTransforms = material.textureTransforms;
    const auto indices = materialResources_.logicalTextureIndices();
    const auto& views = materialResources_.materialTextureViews();
    params.textures.fill(UINT32_MAX);
    for (size_t i = 0; i < material.textures.size(); ++i) {
        const int32_t index = material.textures[i];
        if (index >= 0 && size_t(index) < indices.size()) {
            const auto physical = indices[index];
            if (physical < views.size() && views[physical]) {
                params.textures[i] = writer.sampledImageHandle(views[physical]).index;
            }
        }
    }
}

Result<> LumenSurfaceCachePass::rasterize(RenderGraphExecutionContext& context, CommandBuffer& cmd,
    std::span<const CaptureDraw> draws, std::span<const uint32_t> captureTiles, bool fullCapture)
{
    const LoadOp load = fullCapture ? LoadOp::Clear : LoadOp::Load;
    std::array<RenderingAttachmentDesc, 3> colors;
    for (size_t i = 0; i < colors.size(); ++i) {
        colors[i] = {.view = context.outputTexture(kCaptureOutputs[i]).view(),
            .layout = TextureLayout::ColorAttachment, .loadOp = load, .storeOp = StoreOp::Store};
    }
    colors[1].clearColor = ColorValue{0.5f, 0.5f, 0.0f, 0.0f};
    const RenderingAttachmentDesc hardwareDepth{.view = context.outputTexture("hardwareDepth").view(),
        .layout = TextureLayout::DepthStencilAttachment, .loadOp = load, .storeOp = StoreOp::Store,
        .clearDepth = 0.0f};
    if (auto r = cmd.beginRendering({.renderArea = {0, 0, layout_.edge, layout_.edge},
            .colorAttachments = colors, .depthStencilAttachment = &hardwareDepth}); !r) { return r; }
    if (!fullCapture) {
        for (uint32_t slot : captureTiles) {
            const Rect rect = layout_.rect(slot);
            for (uint32_t attachment = 0; attachment < colors.size(); ++attachment) {
                cmd.clearColorAttachment(attachment, colors[attachment].clearColor, rect);
            }
            cmd.clearDepthAttachment(hardwareDepth.clearDepth, rect);
        }
    }
    const auto execution = pipeline_->execution();
    Result<> result;
    for (const auto& draw : draws) {
        const auto& rect = draw.rect;
        if (result = cmd.setViewport({float(rect.x), float(rect.y), float(rect.width), float(rect.height), 0.0f, 1.0f}); !result) { break; }
        cmd.setScissor(rect);
        if (result = draw.params.bindResources(cmd); !result) { break; }
        const auto root = draw.params.root();
        if (result = cmd.bindExecution(execution, &root, sizeof(root)); !result) { break; }
        if (result = cmd.draw(draw.vertexCount); !result) { break; }
    }
    cmd.endRendering();
    return result;
}

Result<> copyUpload(CommandBuffer& cmd, Buffer& source, Buffer& destination)
{
    const auto src = source.slice({});
    const auto dst = destination.slice({});
    if (!src || !dst) { return makeError(Error::InvalidArgument); }
    return cmd.copyBuffer(*src, *dst);
}

struct CardDispatch {
    std::unique_ptr<Buffer> tiles;
    uint32_t count = 0;
    std::array<uint32_t, 3> groups;

    Result<> record(ComputeKernel& kernel, CommandBuffer& cmd, const EncodedParameters& params,
        bool hostLightBuffer = false) const
    {
        if (tiles || hostLightBuffer) { cmd.hostWriteBarrier(); }
        return kernel.dispatch(cmd, params, groups[0], groups[1], groups[2]);
    }
};

Result<CardDispatch> makeCardDispatch(Device& device, const AtlasLayout& layout, std::span<const uint32_t> tiles,
    bool full)
{
    if (full) {
        const uint32_t groups = (layout.edge + 7u) / 8u;
        return CardDispatch{nullptr, 0u, {groups, groups, 1u}};
    }

    auto buffer = upload(device, std::as_bytes(tiles), BufferUsageBits::Storage);
    if (!buffer) { return makeError(buffer.error()); }
    const uint32_t count = uint32_t(tiles.size());
    const uint32_t groupsPerTile = (layout.tile + 7u) / 8u;
    return CardDispatch{std::move(*buffer), count, {groupsPerTile * std::min(kCardsPerDispatchRow, count),
        groupsPerTile, (count + kCardsPerDispatchRow - 1u) / kCardsPerDispatchRow}};
}

Result<> LumenSurfaceCachePass::declareResourceRequests(const RenderGraphResourceRequestContext& context,
    RenderGraphResourceRequestBuilder& builder, std::string& log)
{
    const auto worldEnvironment = resolveWorldEnvironment(context.runtimeScene(), context.world());
    if (worldEnvironment.source != environment::EnvironmentSource::PhysicalAtmosphere || !worldEnvironment.celestial[0].enabled) {
        return {};
    }
    std::array<double, 3> observer{};
    if (const auto* view = context.viewConstants()) {
        const auto& eye = view->current.eye;
        observer = {eye[0], eye[1], eye[2]};
    }
    const auto declared = context.subsystem<EnvironmentLightingSubsystem>()->declareEnvironmentRequest(context, builder,
        {.environment = worldEnvironment, .observerWorldMetres = observer, .viewId = context.viewKey(), .needCelestial = false}, log);
    if (!declared) { return makeError(declared.error()); }
    return {};
}

Result<> LumenSurfaceCachePass::execute(RenderGraphExecutionContext& context)
{
    const auto& scene = *context.runtimeScene();
    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }
    auto* frame = RenderFrameContext::from(context.commandBuffer());
    if (published_ && !frame) {
        spdlog::error("Persistent Surface Cache requires a tracked render frame");
        return makeError(Error::Unsupported);
    }
    if (auto result = prepareCaptureGeometry(scene); !result) { return result; }

    const auto& geometry = *captureGeometry_;
    const bool shadowed = shadowedLighting();
    const bool hardwareSun = hardwareSunShadows();
    const bool hardwarePunctual = hardwarePunctualShadows();
    const bool hardwareRect = hardwareRectShadows();
    const bool anyHardware = hardwareSun || hardwarePunctual;
    const bool separate = maxStochasticDirectLightingCardsPerFrame_ != 0u;
    const bool exportIrradiance = exportDirectIrradiance();
    const auto worldEnvironment = resolveWorldEnvironment(&scene, context.world());
    const auto sun = buildCelestialLightRecords(worldEnvironment)[0];
    const auto* atmosphere = context.resources<EnvironmentResourceSet>();
    const bool physicalSun = atmosphere && atmosphere->lighting.atmosphereParametersBuffer;
    PublishedSurfaceCache next{.geometry = captureGeometry_, .lighting = {
        .direction = {-sun.direction[0], -sun.direction[1], -sun.direction[2], 0.0f},
        .illuminance = {sun.irradiance[0], sun.irradiance[1], sun.irradiance[2], 0.0f},
        .sunCastsShadow = shadowed && (sun.flags & kGPUCelestialLightCastsShadow) != 0u,
        .hardwareSunShadows = hardwareSun,
        .hardwarePunctualShadows = hardwarePunctual,
        .hardwareRectShadows = hardwareRect,
        .hardwareSunShadowMaxDistance = hardwareSunShadowMaxDistance_,
        .farFieldBias = farFieldBias_,
    }};
    const auto* world = context.world();
    if (world && world->scene() == &scene) {
        next.nonSunLightingRevision = world->nonSunLightingRevision();
    }
    const RadiosityHistoryContent currentRadiosityContent{
        scene.resourceIdentity(), scene.contentRevision(), scene.geometryTransformRevision(),
        scene.visibilityRevision(), world ? world->nonSunLightingRevision() : 0,
        world ? world->environmentRevision() : 0,
    };
    auto& lighting = next.lighting;
    if (physicalSun) {
        lighting.atmosphereRevisions = std::array{worldEnvironment.atmosphereRevision, worldEnvironment.weatherRevision};
    }
    const auto resolvedLighting = resolveSceneLighting(&scene, context.world());
    auto rectLights = buildRectLightRecords(resolvedLighting.rectLights);
    if (!rectLights) {
        spdlog::error("Surface Cache could not pack rectangular lights");
        return makeError(rectLights.error());
    }
    lighting.rectLights = std::move(*rectLights);
    if (!geometry.cardsToDraw.empty() && rectLightSamples_ != 0u && lighting.rectLights.size() > rectLightSamples_) {
        lighting.rectLightSamples = rectLightSamples_;
        lighting.rectGridCenterRadius = geometry.rectGridCenterRadius;
    }
    const bool hardwareOnly = shadowed && hardwareSun && hardwarePunctual && hardwareRect;
    TextureHandle pageTable, coarseMip;
    BufferHandle domains;
    uint32_t clipmapCount = 0;
    bool hasIESProfiles = false;
    if (shadowed) {
        if (!hardwareOnly) {
            pageTable = context.inputTexture("pageTable");
            coarseMip = context.inputTexture("coarseMip");
            domains = context.inputBuffer("domain");
            const auto& table = pageTable.desc();
            const auto& coarse = coarseMip.desc();
            clipmapCount = coarse.depth / coarse.width;
            if (clipmapCount < 1 || clipmapCount > 6 || coarse.width != coarse.height ||
                coarse.depth != coarse.width * clipmapCount || table.width != table.height ||
                table.depth != table.width * clipmapCount || domains.desc().size != clipmapCount * kGDFDomainStride) {
                spdlog::error("Surface Cache shadowed lighting requires matching quantized GDF clipmap resources");
                return makeError(Error::InvalidArgument);
            }
        }
        std::vector<IESProfileAssignment> assignments;
        lighting.punctual = buildPunctualLightRecords(&scene, resolvedLighting, &assignments);
        hasIESProfiles = !assignments.empty();
        auto profiles = publishIESProfiles(*device_, context.commandBuffer(), lighting.punctual, assignments);
        if (!profiles) { return makeError(profiles.error()); }
        lighting.iesProfiles = std::move(*profiles);
        if (!hardwareOnly && clipmapCount > 1 && context.viewConstants()) {
            const auto& eye = context.viewConstants()->current.eye;
            lighting.clipmapEye = {eye[0], eye[1], eye[2]};
        }
    }

    TextureView* previousIndirectView = nullptr;
    std::string_view previousIndirectResourceName;
    HistoryTextureRef historyPreviousIndirect{};
    bool historyPreviousIndirectSelected = false;
    if (exportIrradiance) {
        const auto explicitPrevious = context.inputTexture("previousIndirect");
        if (explicitPrevious.valid()) {
            const auto& desc = explicitPrevious.desc();
            if (desc.width != layout_.edge || desc.height != layout_.edge) {
                spdlog::error("Surface Cache previousIndirect must match atlasSize {}", layout_.edge);
                return makeError(Error::InvalidArgument);
            }
            previousIndirectView = explicitPrevious.view();
            previousIndirectResourceName = "previousIndirect";
        } else if (!radiosityHistoryProducer_.empty()) {
            const auto prev = context.graphHistoryResources().texture(
                radiosityHistoryProducer_ + ".indirectIrradiance", HistorySlot::Previous);
            if (prev.valid && prev.desc && prev.desc->width == layout_.edge && prev.desc->height == layout_.edge &&
                prev.desc->format == Format::RGBA16Sfloat && prev.writtenFrameIndex + 1 == context.frameIndex() &&
                (published_ || lastRadiosityHistoryContent_ == currentRadiosityContent)) {
                previousIndirectView = prev.view;
                previousIndirectResourceName = "historyPreviousIndirect";
                historyPreviousIndirect = prev;
                historyPreviousIndirectSelected = true;
            }
        }
    }

    SurfaceCacheUpdate update;
    if (published_) {
        // Scene dependency refreshes compile this pass again in place. A graph
        // resource rebuild replaces the atlas and requires another full capture.
        next.atlasAllocations[0] = context.outputTexture("albedo").texture()->memoryInfo().allocationId;
        if (separate) {
            next.atlasAllocations[1] = context.outputTexture("deterministicIrradiance").texture()->memoryInfo().allocationId;
            next.atlasAllocations[2] = context.outputTexture("stochasticDirectHistory").texture()->memoryInfo().allocationId;
        }
        const auto* previous = *published_ && (*published_)->atlasAllocations == next.atlasAllocations
            ? &**published_ : nullptr;
        next.materials = previous && previous->geometry->revision.sceneIdentity == geometry.revision.sceneIdentity &&
                previous->materials->revision == scene.materialRevision()
            ? previous->materials : captureMaterials(scene);
        update = planSurfaceCacheUpdate(previous, next, layout_.capacity(), maxDirectLightingCardsPerFrame_,
            maxStochasticDirectLightingCardsPerFrame_, context.viewConstants(), prioritizeDirectLightingByView_);
    }

    using Access = RenderGraphResourceAccess;
    const RenderGraphStageUse uploadUses[]{{"cards", Access::BufferTransferWrite}, {"scene", Access::BufferTransferWrite}};
    const RenderGraphStageUse updateUses[]{{"cardUpdates", Access::BufferTransferWrite},
        {"updateStatistics", Access::BufferTransferWrite}};
    const RenderGraphStageUse captureUses[]{{"albedo", Access::TextureColorWrite}, {"normal", Access::TextureColorWrite},
        {"emissive", Access::TextureColorWrite}, {"hardwareDepth", Access::TextureDepthStencilWrite}};
    std::vector<RenderGraphStage> stages;
    stages.reserve(8);
    std::vector<RenderGraphTextureImport> importedTextures;

    std::unique_ptr<Buffer> cardUpload, sceneUpload, flagsUpload, statisticsUpload;
    if (update.uploadCards) {
        const auto identity = geometry.revision.sceneIdentity;
        const auto cardCount = uint32_t(geometry.cardsToDraw.size());
        const auto sceneOutput = context.outputBuffer("scene");
        std::vector<uint32_t> metadata(sceneOutput.desc().size / sizeof(uint32_t));
        metadata[0] = cardCount;
        metadata[1] = layout_.tile;
        metadata[2] = uint32_t(identity);
        metadata[3] = uint32_t(identity >> 32);
        if (objectCardRanges()) {
            std::vector<std::array<uint32_t, kLumenCardSceneRangeStride>> ranges;
            for (uint32_t first = 0; first < cardCount;) {
                const auto object = geometry.cards[first].metadata[0];
                uint32_t end = first + 1;
                while (end < cardCount && geometry.cards[end].metadata[0] == object) { ++end; }
                ranges.push_back({object, first, end});
                first = end;
            }
            // Preserve ascending atlas-slot order within an object, including ties.
            std::ranges::sort(ranges);
            metadata[kLumenCardSceneHeaderWords] = kLumenCardSceneRangeTag;
            metadata[kLumenCardSceneRangeCount] = uint32_t(ranges.size());
            for (size_t index = 0; index < ranges.size(); ++index) {
                std::ranges::copy(ranges[index], metadata.begin() + kLumenCardSceneRangeBase + index * kLumenCardSceneRangeStride);
            }
            const size_t directBase = kLumenCardSceneRangeBase + ranges.size() * kLumenCardSceneRangeStride;
            uint32_t directObjectCount = 0;
            bool directObjectIdOverflow = false;
            for (const auto& range : ranges) {
                if (range[0] >= kLumenCardSceneDirectMaxCapacity) {
                    directObjectIdOverflow = true;
                    break;
                }
                directObjectCount = std::max(directObjectCount, range[0] + 1u);
            }
            if (!directObjectIdOverflow &&
                directBase + kLumenCardSceneDirectHeaderWords + size_t(directObjectCount) <= metadata.size()) {
                metadata[directBase] = kLumenCardSceneDirectTag;
                metadata[directBase + kLumenCardSceneDirectObjectCountOffset] = directObjectCount;
                metadata[directBase + kLumenCardSceneDirectAtlasWidthOffset] = layout_.edge;
                metadata[directBase + kLumenCardSceneDirectAtlasHeightOffset] = layout_.edge;
                for (const auto& range : ranges) {
                    const uint32_t object = range[0];
                    const uint32_t first = range[1];
                    const uint32_t count = range[2] - range[1];
                    uint32_t& slot = metadata[directBase + kLumenCardSceneDirectHeaderWords + object];
                    if (slot != 0u || first > 0xffffu || count == 0u || count > 0x7fffu) {
                        slot = kLumenCardSceneDirectMultiRangeBit;
                    } else {
                        slot = first | (count << 16u);
                    }
                }
            }
        }
        auto cardsBuffer = upload(*device_, std::as_bytes(std::span(geometry.cards)), BufferUsageBits::TransferSource);
        if (!cardsBuffer) { return makeError(cardsBuffer.error()); }
        cardUpload = std::move(*cardsBuffer);
        auto sceneBuffer = upload(*device_, std::as_bytes(std::span(metadata)), BufferUsageBits::TransferSource);
        if (!sceneBuffer) { return makeError(sceneBuffer.error()); }
        sceneUpload = std::move(*sceneBuffer);
        stages.push_back({"Upload card transforms", uploadUses, [&](CommandBuffer& cmd) -> Result<> {
            if (auto r = copyUpload(cmd, *cardUpload, *context.outputBuffer("cards").buffer()); !r) { return r; }
            return copyUpload(cmd, *sceneUpload, *context.outputBuffer("scene").buffer());
        }});
    }
    if (published_) {
        auto flags = upload(*device_, std::as_bytes(std::span(update.flags)), BufferUsageBits::TransferSource);
        if (!flags) { return makeError(flags.error()); }
        flagsUpload = std::move(*flags);
        const std::array statistics{uint32_t(update.fullCapture), uint32_t(update.captureTiles.size()),
            uint32_t(separate ? update.compositionTiles.size() : update.lightingTiles.size())};
        auto stats = upload(*device_, std::as_bytes(std::span(statistics)), BufferUsageBits::TransferSource);
        if (!stats) { return makeError(stats.error()); }
        statisticsUpload = std::move(*stats);
        stages.push_back({"Publish card updates", updateUses, [&](CommandBuffer& cmd) -> Result<> {
            if (auto r = copyUpload(cmd, *flagsUpload, *context.outputBuffer("cardUpdates").buffer()); !r) { return r; }
            return copyUpload(cmd, *statisticsUpload, *context.outputBuffer("updateStatistics").buffer());
        }});
    }

    const bool captures = update.fullCapture || !update.captureTiles.empty();
    const bool relights = update.fullCapture || !update.lightingTiles.empty();
    const bool composes = separate && (update.fullCapture || !update.compositionTiles.empty());
    auto* sceneTLAS = anyHardware && (relights || (hardwareRect && composes)) ?
        context.inputAccelerationStructure("accelerationStructure") : nullptr;
    if (anyHardware && (relights || (hardwareRect && composes)) && !sceneTLAS) {
        spdlog::error("Surface Cache hardware shadows require a published scene TLAS");
        return makeError(Error::InvalidArgument);
    }
    std::vector<CaptureDraw> draws;
    if (captures) {
        for (uint32_t card = 0; card < geometry.cardsToDraw.size(); ++card) {
            if (!update.fullCapture && !(update.flags[card] & kLumenCardCaptured)) { continue; }
            const auto& range = geometry.cardsToDraw[card];
            for (const auto& section : std::span(geometry.sections).subspan(range.firstSection, range.sectionCount)) {
                ParameterWriter writer(*device_, **registry, frame);
                CaptureParams params{};
                params.geometry = {writer.buffer(geometry.vertexBuffer.get()).index, section.firstVertex,
                    writer.samplerHandle(kMaterialSampler).index, 0};
                projectCard(params, geometry.cards[card]);
                if (next.materials) {
                    bindMaterial(writer, captureMaterialAt(*next.materials, section.materialIndex), params);
                } else {
                    const auto material = section.materialIndex >= 0 ?
                        captureMaterial(scene.materials()[section.materialIndex]) : defaultCaptureMaterial();
                    bindMaterial(writer, material, params);
                }
                auto encoded = writer.encode(params, kCaptureABI);
                if (!encoded) { return makeError(encoded.error()); }
                draws.push_back({layout_.rect(card), section.vertexCount, std::move(*encoded)});
            }
        }
        stages.push_back({"Capture card materials", captureUses, [&](CommandBuffer& cmd) {
            return rasterize(context, cmd, draws, update.captureTiles, update.fullCapture);
        }, RenderGraphPassKind::Raster});
    }

    auto rectSampling = *rectSampling_;
    bool publishRectSampling = false;
    uint32_t rectGridPhase = 0u;
    const auto executeAndPublish = [&]() -> Result<> {
        if (auto result = context.executeStages(stages, {}, importedTextures); !result) { return result; }
        lastRadiosityHistoryContent_ = currentRadiosityContent;
        if (publishRectSampling) {
            auto transaction = std::make_shared<SubmissionTransaction>(
                [state = rectSampling_, sampling = rectSampling, rectGridPhase] {
                    if (sampling) { sampling->gridPhase = rectGridPhase; }
                    *state = sampling;
                }, [] {});
            if (auto result = context.commandBuffer().addSubmissionTransaction(std::move(transaction)); !result) {
                return result;
            }
        }
        if (!update.publish) { return {}; }
        return context.commandBuffer().addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
            [state = published_, next = std::move(next)]() mutable { *state = std::move(next); }, [] {}));
    };
    if (!relights && !composes) { return executeAndPublish(); }

    std::unique_ptr<Buffer> exactRectLightBuffer;
    if (lighting.rectLightSamples != 0u) {
        if (separate) {
            rectGridPhase = rectSampling ? rectSampling->gridPhase : 0u;
            if (update.sampledStochastic) {
                const uint64_t sweepFrames = (geometry.cardsToDraw.size() - 1u) /
                    maxStochasticDirectLightingCardsPerFrame_ + 1u;
                rectGridPhase = uint32_t(context.frameIndex() / std::max<uint64_t>(sweepFrames, kMinStochasticGridRefreshFrames));
            }
        }
        const bool recreateSampling = !rectSampling || rectSampling->centerRadius != lighting.rectGridCenterRadius ||
            !sameRectLights(rectSampling->lights, lighting.rectLights);
        if (recreateSampling) {
            rectSampling = std::make_shared<RectLightSampling>();
            rectSampling->centerRadius = lighting.rectGridCenterRadius;
            rectSampling->lights = lighting.rectLights;
            auto records = upload(*device_, std::as_bytes(std::span(rectSampling->lights)), BufferUsageBits::Storage);
            if (!records) { return makeError(records.error()); }
            rectSampling->lightBuffer = std::move(*records);

            const uint32_t lightCount = uint32_t(lighting.rectLights.size());
            const auto pdfSize = computeImportancePdfTextureSize(lightCount);
            std::string log;
            const auto initializeSampling = [&]() -> Result<> {
                if (auto r = rectPdfCompute_.initialize(*device_, log); !r) { return r; }
                if (auto r = rectSampling->pdf.initialize(*device_, pdfSize.width, pdfSize.height,
                        "Surface Cache Rect Light PDF", log); !r) { return r; }
                if (auto r = rectSampling->grid.initialize(*device_, log); !r) { return r; }
                return rectSampling->grid.ensureGrid(*device_, kRectReGIRGridSize, kRectReGIRLightsPerCell, log);
            };
            if (auto result = initializeSampling(); !result) {
                spdlog::error("Surface Cache Rect ReGIR initialization failed: {}", log);
                return result;
            }
        }
        if (recreateSampling || rectSampling->gridPhase != rectGridPhase) {
            stages.push_back({"Build Rect ReGIR", {}, [&, recreateSampling](CommandBuffer& cmd) -> Result<> {
                auto& sampling = *rectSampling;
                const auto lightCount = uint32_t(sampling.lights.size());
                if (recreateSampling) {
                    if (auto r = rectPdfCompute_.buildRectLights(cmd, sampling.pdf, *sampling.lightBuffer, lightCount); !r) {
                        return r;
                    }
                }
                const auto& center = sampling.centerRadius;
                return sampling.grid.buildRectLights(cmd, *sampling.pdf.view(), *sampling.lightBuffer, {
                    .lightCount = lightCount, .frameIndex = rectGridPhase, .sceneCenter = {center[0], center[1], center[2]},
                    .sceneRadius = center[3], .samplingJitter = kRectReGIRJitter,
                });
            }});
            publishRectSampling = true;
        }
        if (auto result = context.commandBuffer().retainResource(rectSampling); !result) { return result; }
    } else {
        publishRectSampling = rectSampling != nullptr;
        rectSampling.reset();
    }
    if ((relights || (hardwareRect && composes)) && !rectSampling && !lighting.rectLights.empty()) {
        auto records = upload(*device_, std::as_bytes(std::span(lighting.rectLights)), BufferUsageBits::Storage);
        if (!records) { return makeError(records.error()); }
        exactRectLightBuffer = std::move(*records);
    }
    const auto bindRectLighting = [&](ParameterWriter& writer) -> RectLightingParams {
        if (rectSampling) {
            return {
                .lights = writer.buffer(rectSampling->lightBuffer.get()),
                .count = uint32_t(rectSampling->lights.size()),
                .grid = writer.buffer(rectSampling->grid.buffer()),
                .pdf = writer.sampledImageHandle(rectSampling->pdf.view()),
                .sampleCount = lighting.rectLightSamples,
            };
        }
        if (exactRectLightBuffer) {
            return {.lights = writer.buffer(exactRectLightBuffer.get()), .count = uint32_t(lighting.rectLights.size())};
        }
        return {};
    };
    const bool canRunLightingAsync = asyncCompute() && context.supportsParallelCompute() &&
        !hasIESProfiles && !rectSampling;
    std::optional<CardDispatch> lightingDispatch, depthDispatch, compositionDispatch;
    std::optional<EncodedParameters> resolveEncoded, depthEncoded, buildTilesEncoded, shadowedEncoded, compositionEncoded;
    if (relights) {
        auto dispatch = makeCardDispatch(*device_, layout_, update.lightingTiles, update.fullCapture);
        if (!dispatch) { return makeError(dispatch.error()); }
        lightingDispatch = std::move(*dispatch);
    }
    const auto bindLighting = [&](ParameterWriter& writer, auto& params) {
        params.albedo = writer.sampledImageHandle(context.outputTexture("albedo").view());
        params.normal = writer.sampledImageHandle(context.outputTexture("normal").view());
        params.emissive = writer.sampledImageHandle(context.outputTexture("emissive").view());
        params.lighting = writer.storageImageHandle(context.outputTexture("lighting").view());
        params.cards = writer.buffer(context.outputBuffer("cards").buffer());
        params.tileResolution = layout_.tile;
        params.lightDirection = lighting.direction;
        params.illuminance = lighting.illuminance;
        if (physicalSun) {
            const auto& resources = atmosphere->lighting;
            params.atmosphere = {writer.buffer(resources.atmosphereParametersBuffer),
                writer.sampledImageHandle(resources.transmittanceView), writer.sampledImageHandle(resources.cloudShadowView)};
        }
        params.updateCount = lightingDispatch->count;
        if (lightingDispatch->tiles) { params.updateTiles = writer.buffer(lightingDispatch->tiles.get()); }
        if (!separate || (!hardwareRect && !rectSampling)) { params.rectLighting = bindRectLighting(writer); }
        if (separate) {
            params.deterministicIrradiance = writer.storageImageHandle(context.outputTexture("deterministicIrradiance").view());
            params.separateLighting = 1u;
        }
    };

    const char* lightingOutput = separate ? "deterministicIrradiance" : "lighting";
    const RenderGraphStageUse resolveUses[]{{"albedo", Access::TextureSampleRead}, {"normal", Access::TextureSampleRead},
        {"emissive", Access::TextureSampleRead}, {"hardwareDepth", Access::TextureSampleRead},
        {"cards", Access::BufferStorageRead}, {"depth", Access::TextureStorageWrite}, {lightingOutput, Access::TextureStorageWrite}};
    if (relights && !shadowed) {
        ParameterWriter writer(*device_, **registry, frame);
        ResolveParams params{};
        bindLighting(writer, params);
        params.hardwareDepth = writer.sampledImageHandle(context.outputTexture("hardwareDepth").view());
        params.depth = writer.storageImageHandle(context.outputTexture("depth").view());
        auto encoded = writer.encode(params, kResolveABI);
        if (!encoded) { return makeError(encoded.error()); }
        resolveEncoded = std::move(*encoded);
        if (canRunLightingAsync) {
            stages.push_back({"Encode depth and shade cards (async compute)", resolveUses,
                [&](CommandBuffer&) {
                    return context.parallelCompute(
                        [&](CommandBuffer& computeCmd) {
                            return lightingDispatch->record(cardLighting_[physicalSun], computeCmd, *resolveEncoded,
                                exactRectLightBuffer != nullptr);
                        },
                        [](CommandBuffer&) -> Result<> { return {}; });
                }, RenderGraphPassKind::Unsafe, true});
        } else {
            stages.push_back({"Encode depth and shade cards", resolveUses, [&](CommandBuffer& cmd) {
                return lightingDispatch->record(cardLighting_[physicalSun], cmd, *resolveEncoded, exactRectLightBuffer != nullptr);
            }});
        }
    }

    const RenderGraphStageUse encodeDepthUses[]{{"normal", Access::TextureSampleRead},
        {"hardwareDepth", Access::TextureSampleRead}, {"depth", Access::TextureStorageWrite}};
    if (captures && shadowed) {
        auto dispatch = makeCardDispatch(*device_, layout_, update.captureTiles, update.fullCapture);
        if (!dispatch) { return makeError(dispatch.error()); }
        depthDispatch = std::move(*dispatch);
        ParameterWriter writer(*device_, **registry, frame);
        EncodeDepthParams params{writer.sampledImageHandle(context.outputTexture("normal").view()),
            writer.sampledImageHandle(context.outputTexture("hardwareDepth").view()),
            writer.storageImageHandle(context.outputTexture("depth").view()), layout_.edge, layout_.tile,
            {}, depthDispatch->count};
        if (depthDispatch->tiles) { params.updateTiles = writer.buffer(depthDispatch->tiles.get()); }
        auto encoded = writer.encode(params, kEncodeDepthABI);
        if (!encoded) { return makeError(encoded.error()); }
        depthEncoded = std::move(*encoded);
        stages.push_back({"Encode card depth", encodeDepthUses, [&](CommandBuffer& cmd) {
            return depthDispatch->record(encodeDepth_, cmd, *depthEncoded);
        }});
    }

    const RenderGraphStageUse buildTilesUses[]{{"depth", Access::TextureSampleRead},
        {"cards", Access::BufferStorageRead}, {"cardTileLightLists", Access::BufferStorageWrite}};
    std::vector<RenderGraphStageUse> lightingUses{{"albedo", Access::TextureSampleRead}, {"normal", Access::TextureSampleRead},
        {"emissive", Access::TextureSampleRead}, {"depth", Access::TextureSampleRead}, {"cards", Access::BufferStorageRead},
        {lightingOutput, Access::TextureStorageWrite}};
    if (!hardwareOnly) {
        lightingUses.push_back({"pageTable", Access::TextureSampleRead});
        lightingUses.push_back({"pageAtlas", Access::TextureSampleRead});
        lightingUses.push_back({"coarseMip", Access::TextureSampleRead});
        lightingUses.push_back({"domain", Access::BufferStorageRead});
    }
    std::unique_ptr<Buffer> localLights;
    bool importedHistoryPreviousIndirect = false;
    const auto ensureHistoryIndirectImported = [&]() {
        if (historyPreviousIndirectSelected && !importedHistoryPreviousIndirect) {
            importedTextures.push_back({"historyPreviousIndirect", historyPreviousIndirect.texture,
                historyPreviousIndirect.view, historyPreviousIndirect.state, ResourceState::ShaderRead});
            importedHistoryPreviousIndirect = true;
        }
    };
    uint32_t tileGroupsX = 0u, tileGroupsY = 0u;
    bool useLightTileCulling = false;
    if (relights && shadowed) {
        auto records = upload(*device_, std::as_bytes(std::span(lighting.punctual)), BufferUsageBits::Storage);
        if (!records) { return makeError(records.error()); }
        localLights = std::move(*records);

        const uint32_t punctualCount = lighting.punctual.size() > 1u ? uint32_t(lighting.punctual.size() - 1u) : 0u;
        const uint32_t subTilesPerCardAxis = (layout_.tile + kCardTileSize - 1u) / kCardTileSize;
        const uint32_t subTilesPerCard = subTilesPerCardAxis * subTilesPerCardAxis;
        const uint32_t buildCardCount = lightingDispatch->count != 0u ? lightingDispatch->count
            : uint32_t(geometry.cardsToDraw.size());
        const uint32_t lightTileCount = buildCardCount * subTilesPerCard;
        useLightTileCulling = punctualCount > lightTileCullThreshold_ && lightTileCount > 0u;
        if (useLightTileCulling) {
            tileGroupsX = std::min(lightTileCount, kBuildLightTilesMaxDispatchX);
            tileGroupsY = (lightTileCount + kBuildLightTilesMaxDispatchX - 1u) / kBuildLightTilesMaxDispatchX;
            ParameterWriter tileWriter(*device_, **registry, frame);
            BuildLightTilesParams tileParams{
                .depth = tileWriter.sampledImageHandle(context.outputTexture("depth").view()),
                .pointSampler = tileWriter.samplerHandle(kPointClampSampler),
                .cards = tileWriter.buffer(context.outputBuffer("cards").buffer()),
                .localLights = tileWriter.buffer(localLights.get()),
                .updateTiles = lightingDispatch->tiles ? tileWriter.buffer(lightingDispatch->tiles.get()) : ShaderBuffer{},
                .tileLightLists = tileWriter.buffer(context.outputBuffer("cardTileLightLists").buffer()),
                .atlasSize = layout_.edge,
                .tileResolution = layout_.tile,
                .updateCount = lightingDispatch->count,
                .tileCount = lightTileCount,
                .subTilesPerCardAxis = subTilesPerCardAxis,
                .maxDispatchX = kBuildLightTilesMaxDispatchX,
            };
            auto encodedTiles = tileWriter.encode(tileParams, kBuildLightTilesABI);
            if (!encodedTiles) { return makeError(encodedTiles.error()); }
            buildTilesEncoded = std::move(*encodedTiles);
        }

        ParameterWriter writer(*device_, **registry, frame);
        ShadowedLightingParams params{};
        writer.retain(lighting.iesProfiles);
        bindLighting(writer, params);
        params.depth = writer.sampledImageHandle(context.outputTexture("depth").view());
        params.sunCastsShadow = lighting.sunCastsShadow;
        if (!hardwareOnly) {
            params.pageTable = writer.sampledImageHandle(pageTable.view());
            params.pageAtlas = writer.sampledImageHandle(context.inputTexture("pageAtlas").view());
            params.coarseMip = writer.sampledImageHandle(coarseMip.view());
            params.domains = writer.buffer(domains.buffer());
        }
        params.localLights = writer.buffer(localLights.get());
        params.distanceSampler = writer.samplerHandle({});
        params.clipmapCount = clipmapCount;
        params.atlasSize = layout_.edge;
        params.hardwareSunShadowMaxDistance = hardwareSunShadowMaxDistance_;
        params.farFieldBias = farFieldBias_;
        if (useLightTileCulling) {
            params.tileLightLists = writer.buffer(context.outputBuffer("cardTileLightLists").buffer());
            params.flags |= kShadowedFlagUseLightTileCulling;
        }
        if (!separate && exportIrradiance) {
            params.directIrradiance = writer.storageImageHandle(context.outputTexture("directIrradiance").view());
            params.exportDirectIrradiance = true;
            lightingUses.push_back({"directIrradiance", Access::TextureStorageWrite});
            if (previousIndirectView) {
                params.previousIndirect = writer.sampledImageHandle(previousIndirectView);
                params.flags |= kShadowedFlagHasPreviousIndirect;
                ensureHistoryIndirectImported();
                lightingUses.push_back({previousIndirectResourceName, Access::TextureSampleRead});
                if (published_) {
                    params.cardUpdates = writer.buffer(context.outputBuffer("cardUpdates").buffer());
                    params.flags |= kShadowedFlagHasCardUpdates;
                    lightingUses.push_back({"cardUpdates", Access::BufferStorageRead});
                }
            }
        }
        auto encodeLighting = [&]() -> Result<EncodedParameters> {
            if (!anyHardware) { return writer.encode(params, kShadowedLightingABI); }
            lightingUses.push_back({"accelerationStructure", Access::AccelerationStructureShaderRead});
            const uint64_t accelerationStructure = writer.accelerationStructure(sceneTLAS).value;
            return writer.encode(HardwareLightingParams{params, accelerationStructure,
                uint32_t(context.frameIndex()), 0u}, kHardwareLightingABI);
        };
        auto encoded = encodeLighting();
        if (!encoded) { return makeError(encoded.error()); }
        shadowedEncoded = std::move(*encoded);

        if (canRunLightingAsync) {
            if (useLightTileCulling) {
                lightingUses.push_back({"cardTileLightLists", Access::BufferStorageReadWrite});
            }
            stages.push_back({anyHardware ? "Shade cards with hardware shadows (async compute)"
                : "Shade cards with GDF shadows (async compute)", lightingUses,
                [&, useLightTileCulling, tileGroupsX, tileGroupsY](CommandBuffer&) {
                    return context.parallelCompute(
                        [&, useLightTileCulling, tileGroupsX, tileGroupsY](CommandBuffer& computeCmd) -> Result<> {
                            if (useLightTileCulling) {
                                computeCmd.hostWriteBarrier();
                                if (auto r = buildLightTiles_.dispatch(computeCmd, *buildTilesEncoded,
                                        tileGroupsX, tileGroupsY, 1u); !r) {
                                    return r;
                                }
                                const BufferBarrierDesc tileBarrier{
                                    .buffer = context.outputBuffer("cardTileLightLists").buffer(),
                                    .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
                                };
                                if (auto r = computeCmd.synchronize({.buffers = {&tileBarrier, 1}}); !r) {
                                    return r;
                                }
                            }
                            return lightingDispatch->record(cardLighting_[physicalSun], computeCmd, *shadowedEncoded, true);
                        },
                        [](CommandBuffer&) -> Result<> { return {}; });
                }, RenderGraphPassKind::Unsafe, true});
        } else {
            if (useLightTileCulling) {
                stages.push_back({"Build card light tiles", buildTilesUses,
                    [&, tileGroupsX, tileGroupsY](CommandBuffer& cmd) -> Result<> {
                        cmd.hostWriteBarrier();
                        return buildLightTiles_.dispatch(cmd, *buildTilesEncoded, tileGroupsX, tileGroupsY, 1u);
                    }});
                lightingUses.push_back({"cardTileLightLists", Access::BufferStorageRead});
            }
            stages.push_back({anyHardware ? "Shade cards with hardware shadows" : "Shade cards with GDF shadows",
                lightingUses, [&](CommandBuffer& cmd) {
                return lightingDispatch->record(cardLighting_[physicalSun], cmd, *shadowedEncoded, true);
            }});
        }
    }

    std::vector<RenderGraphStageUse> composeUses{{"albedo", Access::TextureSampleRead}, {"normal", Access::TextureSampleRead},
        {"emissive", Access::TextureSampleRead}, {"depth", Access::TextureSampleRead},
        {"deterministicIrradiance", Access::TextureSampleRead}, {"stochasticDirectHistory", Access::TextureStorageReadWrite},
        {"cards", Access::BufferStorageRead}, {"cardUpdates", Access::BufferStorageRead},
        {"lighting", Access::TextureStorageWrite}};
    if (composes) {
        auto dispatch = makeCardDispatch(*device_, layout_, update.compositionTiles, update.fullCapture);
        if (!dispatch) { return makeError(dispatch.error()); }
        compositionDispatch = std::move(*dispatch);
        ParameterWriter writer(*device_, **registry, frame);
        ComposeLightingParams params{
            .albedo = writer.sampledImageHandle(context.outputTexture("albedo").view()),
            .normal = writer.sampledImageHandle(context.outputTexture("normal").view()),
            .emissive = writer.sampledImageHandle(context.outputTexture("emissive").view()),
            .depth = writer.sampledImageHandle(context.outputTexture("depth").view()),
            .deterministicIrradiance = writer.sampledImageHandle(context.outputTexture("deterministicIrradiance").view()),
            .stochasticDirectHistory = writer.storageImageHandle(context.outputTexture("stochasticDirectHistory").view()),
            .lighting = writer.storageImageHandle(context.outputTexture("lighting").view()),
            .cards = writer.buffer(context.outputBuffer("cards").buffer()),
            .cardUpdates = writer.buffer(context.outputBuffer("cardUpdates").buffer()),
            .atlasSize = layout_.edge,
            .tileResolution = layout_.tile,
            .updateCount = compositionDispatch->count,
            .samplePhase = uint32_t(context.frameIndex()),
            .exportDirectIrradiance = exportIrradiance,
        };
        if (rectSampling || hardwareRect) { params.rectLighting = bindRectLighting(writer); }
        if (compositionDispatch->tiles) { params.updateTiles = writer.buffer(compositionDispatch->tiles.get()); }
        if (exportIrradiance) {
            params.directIrradiance = writer.storageImageHandle(context.outputTexture("directIrradiance").view());
            composeUses.push_back({"directIrradiance", Access::TextureStorageWrite});
            if (previousIndirectView) {
                params.previousIndirect = writer.sampledImageHandle(previousIndirectView);
                params.hasPreviousIndirect = 1u;
                ensureHistoryIndirectImported();
                composeUses.push_back({previousIndirectResourceName, Access::TextureSampleRead});
            }
        }
        if (hardwareRect) { composeUses.push_back({"accelerationStructure", Access::AccelerationStructureShaderRead}); }
        auto encoded = hardwareRect ?
            writer.encode(HardwareRectComposeParams{params, writer.accelerationStructure(sceneTLAS).value}, kHardwareRectComposeABI) :
            writer.encode(params, kComposeLightingABI);
        if (!encoded) { return makeError(encoded.error()); }
        compositionEncoded = std::move(*encoded);
        stages.push_back({"Accumulate stochastic direct light and compose cards", composeUses, [&](CommandBuffer& cmd) {
            return compositionDispatch->record(composeLighting_, cmd, *compositionEncoded);
        }});
    }
    return executeAndPublish();
}

} // namespace

std::unique_ptr<RenderGraphPass> createLumenSurfaceCachePass()
{
    return std::make_unique<LumenSurfaceCachePass>();
}

} // namespace metallic::render::builtin_pass
