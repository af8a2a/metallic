#include "MeshDistanceFieldFixture.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Debug/LumenProbeTraceReadback.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/RenderGraph/NRDRuntime.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenHardwareRayTracing.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenScreenProbePlacement.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/MeshCards.h"
#include "Runtime/Scene/MeshDistanceField.h"
#include "Runtime/Scene/SceneDocument.h"
#include "harness/Fixtures.h"
#include "harness/ValidationRecorder.h"
#include "stb/stb_image_write.h"
#include "../../Shaders/Interop/LumenCardUpdate.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <spdlog/spdlog.h>

namespace metallic::tests {
namespace {

constexpr uint32_t kAtlasEdge = 128;
constexpr uint32_t kTileEdge = 16;
constexpr uint32_t kCardsPerBox = 6;
constexpr uint32_t kCardCount = 2 * kCardsPerBox;
constexpr size_t kAtlasPixels = size_t(kAtlasEdge) * kAtlasEdge;

struct CapturedCard {
    std::array<float, 4> origin, axisX, axisY, axisZ;
    std::array<uint32_t, 4> metadata;
};
static_assert(sizeof(CapturedCard) == 80);

template<class Value, class Bytes>
Value readSurfaceValue(const Bytes& bytes, size_t index)
{
    Value value;
    std::memcpy(&value, bytes.data() + index * sizeof(Value), sizeof(Value));
    return value;
}

float halfToFloat(uint16_t value)
{
    const uint32_t exponent = (value >> 10) & 31u;
    const uint32_t mantissa = value & 1023u;
    if (exponent == 31) { return std::numeric_limits<float>::quiet_NaN(); }
    const float magnitude = exponent == 0 ? std::ldexp(float(mantissa), -24) :
        std::ldexp(1.0f + float(mantissa) / 1024.0f, int(exponent) - 15);
    return (value & 0x8000u) != 0 ? -magnitude : magnitude;
}

size_t tileCenter(uint32_t cardIndex)
{
    constexpr uint32_t tileCount = kAtlasEdge / kTileEdge;
    const uint32_t x = (cardIndex % tileCount) * kTileEdge + kTileEdge / 2;
    const uint32_t y = (cardIndex / tileCount) * kTileEdge + kTileEdge / 2;
    return size_t(y) * kAtlasEdge + x;
}

std::array<float, 3> cardCenterWorldPosition(const CapturedCard& card, uint16_t encodedDepth)
{
    const float depth = float(encodedDepth) / float(UINT16_MAX);
    // An even tile's center texel is one half-pixel from the midpoint.
    std::array<float, 3> position{};
    for (size_t axis = 0; axis < position.size(); ++axis) {
        position[axis] = card.origin[axis] + card.axisX[axis] * (card.axisX[3] / kTileEdge) -
            card.axisY[axis] * (card.axisY[3] / kTileEdge) + card.axisZ[axis] * ((1.0f - 2.0f * depth) * card.axisZ[3]);
    }
    return position;
}

float centeredRectCosineIntegral(float halfWidth, float halfHeight, float distance)
{
    const float edgeX = std::hypot(halfWidth, distance);
    const float edgeY = std::hypot(halfHeight, distance);
    return 2.0f * (halfWidth / edgeX * std::atan(halfHeight / edgeX) +
        halfHeight / edgeY * std::atan(halfWidth / edgeY));
}

bool writeAnalyticBoxCards(const std::filesystem::path& path, const scene::Scene& document, int32_t meshIndex,
    std::string& log)
{
    scene::MeshDistanceFieldGeometry geometry;
    if (!scene::getMeshDistanceFieldGeometry(document, meshIndex, geometry, log)) { return false; }
    std::array<float, 3> minimum = geometry.positions.front();
    std::array<float, 3> maximum = minimum;
    for (const auto& position : geometry.positions) {
        for (size_t axis = 0; axis < minimum.size(); ++axis) {
            minimum[axis] = std::min(minimum[axis], position[axis]);
            maximum[axis] = std::max(maximum[axis], position[axis]);
        }
    }
    std::array<float, 3> center{}, halfExtent{};
    for (size_t axis = 0; axis < center.size(); ++axis) {
        center[axis] = (minimum[axis] + maximum[axis]) * 0.5f;
        halfExtent[axis] = (maximum[axis] - minimum[axis]) * 0.5f;
    }

    scene::MeshCards field;
    field.sourceFingerprint = geometry.fingerprint;
    field.sourceMeshIndex = meshIndex;
    // The six UE 5.7.4 cube OBBs captured from GenerateCardRepresentationData,
    // scaled along the axes of each analytic test box.
    for (uint32_t direction = 0; direction < kCardsPerBox; ++direction) {
        const uint32_t axis = direction / 2;
        const uint32_t x = axis == 0 ? 1 : 0;
        const uint32_t y = axis == 2 ? 1 : 2;
        const float sign = direction % 2 == 0 ? -1.0f : 1.0f;
        scene::MeshCardBuildRecord card{};
        card.origin = center;
        card.origin[axis] += sign * 0.9f * halfExtent[axis];
        card.axisX[x] = 1.0f;
        card.axisY[y] = 1.0f;
        card.axisZ[axis] = sign;
        card.extent = {halfExtent[x], halfExtent[y], 0.2f * halfExtent[axis]};
        card.axisAlignedDirectionIndex = direction;
        field.cards.push_back(card);
    }
    return scene::saveMeshCards(path, field, log);
}

bool prepareSurfaceFixture(const std::filesystem::path& fixture, const std::filesystem::path& cardPath,
    scene::SceneDocument& document, std::string& log, float backFaceEmission = 0.125f)
{
    const std::filesystem::path root(PROJECT_SOURCE_DIR);
    std::ifstream input(root / "Asset/MeshDistanceField/BoxInstances.gltf");
    if (!input) { log = "Cannot open the Surface Cache box fixture"; return false; }
    auto gltf = nlohmann::json::parse(input);
    gltf["extensionsUsed"] = {"KHR_materials_specular"};
    auto& materials = gltf["materials"] = nlohmann::json::array();
    const std::array materialValues{
        std::array{0.25f, 0.125f}, std::array{0.5625f, 0.5f}, std::array{0.25f, backFaceEmission}};
    for (const auto& [albedo, emissive] : materialValues) {
        materials.push_back({
            {"pbrMetallicRoughness", {{"baseColorFactor", {albedo, albedo, albedo, 1.0f}}, {"metallicFactor", 0.0f}}},
            {"extensions", {{"KHR_materials_specular", {{"specularFactor", 0.0f}}}}},
            {"emissiveFactor", {emissive, emissive, emissive}},
        });
    }
    // Source index order is -Z, +Z, -X, +X, -Y, +Y. Give each Z face its own material.
    constexpr std::array faceMaterials{2, 1, 0, 0, 0, 0};
    auto& accessors = gltf.at("accessors");
    const auto allIndices = accessors.at(1);
    auto& primitives = gltf.at("meshes").at(0).at("primitives");
    primitives.clear();
    for (uint32_t face = 0; face < kCardsPerBox; ++face) {
        auto indices = allIndices;
        indices["byteOffset"] = face * 6 * sizeof(uint16_t);
        indices["count"] = 6;
        indices.erase("min");
        indices.erase("max");
        primitives.push_back({{"attributes", {{"POSITION", 0}}}, {"indices", accessors.size()},
            {"material", faceMaterials[face]}});
        accessors.push_back(std::move(indices));
    }
    std::ofstream output(fixture, std::ios::binary);
    output << gltf;
    output.close();
    if (!output) { log = "Cannot write the Surface Cache material fixture"; return false; }
    if (!document.load(fixture)) { log = document.lastLoadResult().error; return false; }

    return writeAnalyticBoxCards(cardPath, document, 0, log);
}

std::string checkSurfaceCapture(const debug::DebugCapture& capture, uint64_t sceneIdentity)
{
    if (capture.artifacts.size() != 6) { return "Expected four Surface Cache atlases and two buffers"; }
    constexpr std::array layouts{"RGBA8", "RGBA8", "RGBA16F", "RGBA16F"};
    constexpr std::array strides{4u, 4u, 8u, 8u};
    for (size_t i = 0; i < layouts.size(); ++i) {
        const auto& atlas = capture.artifacts[i];
        if (atlas.layout.name != layouts[i] || atlas.metadata.value("width", 0u) != kAtlasEdge ||
            atlas.metadata.value("height", 0u) != kAtlasEdge || atlas.bytes.size() != kAtlasPixels * strides[i]) {
            return "Unexpected Surface Cache atlas layout " + atlas.metadata.dump();
        }
    }
    const auto& cards = capture.artifacts[4].bytes;
    const auto& scene = capture.artifacts[5].bytes;
    if (cards.size() != kCardCount * sizeof(CapturedCard) || scene.size() != 4 * sizeof(uint32_t)) {
        return "Unexpected Surface Cache card or scene buffer size";
    }
    const auto header = readSurfaceValue<std::array<uint32_t, 4>>(scene, 0);
    if (header != std::array{kCardCount, kTileEdge, uint32_t(sceneIdentity), uint32_t(sceneIdentity >> 32u)}) {
        return "Surface Cache scene record did not identify the fixture and twelve cards";
    }

    std::map<uint32_t, uint32_t> instanceDirections;
    uint32_t checkedFrontOrigins = 0;
    for (uint32_t index = 0; index < kCardCount; ++index) {
        const auto card = readSurfaceValue<CapturedCard>(cards, index);
        const uint32_t direction = card.metadata[2];
        const bool front = direction == 5;
        if (card.metadata[1] != 0 || direction >= kCardsPerBox) { return "Invalid Surface Cache card identity"; }
        const uint32_t bit = 1u << direction;
        if (instanceDirections[card.metadata[0]] & bit) { return "Duplicate card direction for one box instance"; }
        instanceDirections[card.metadata[0]] |= bit;
        if (front) {
            const std::array expectedOrigin = card.origin[0] < 0.0f ?
                std::array{-1.05f, 0.0f, 0.45f} : std::array{1.08f, 0.0f, -0.15f + 0.18f * std::sqrt(3.0f)};
            for (size_t axis = 0; axis < expectedOrigin.size(); ++axis) {
                if (std::abs(card.origin[axis] - expectedOrigin[axis]) > 1.0e-5f) {
                    return "Surface Cache did not transform the card with its instance";
                }
            }
            ++checkedFrontOrigins;
        }

        const auto albedo = readSurfaceValue<std::array<uint8_t, 4>>(capture.artifacts[0].bytes, tileCenter(index));
        const auto normal = readSurfaceValue<std::array<uint8_t, 4>>(capture.artifacts[1].bytes, tileCenter(index));
        const auto emission = readSurfaceValue<std::array<uint16_t, 4>>(capture.artifacts[2].bytes, tileCenter(index));
        const auto lighting = readSurfaceValue<std::array<uint16_t, 4>>(capture.artifacts[3].bytes, tileCenter(index));
        const int expectedAlbedo = front ? 191 : 128;
        const float expectedEmission = front ? 0.5f : 0.125f;
        const float normalX = float(normal[0]) * (2.0f / 255.0f) - 1.0f;
        const float normalY = float(normal[1]) * (2.0f / 255.0f) - 1.0f;
        const float normalZ = std::sqrt(std::max(1.0f - normalX * normalX - normalY * normalY, 0.0001f));
        const float noL = std::max(0.0f, card.axisX[2] * normalX + card.axisY[2] * normalY + card.axisZ[2] * normalZ);
        for (size_t channel = 0; channel < 3; ++channel) {
            const float emissionValue = halfToFloat(emission[channel]);
            const float lightingValue = halfToFloat(lighting[channel]);
            const float encoded = float(albedo[channel]) / 255.0f;
            const float expectedLighting = expectedEmission + 2.0f * noL * encoded * encoded / 3.1415926535897932f;
            if (std::abs(int(albedo[channel]) - expectedAlbedo) > 2 ||
                !std::isfinite(emissionValue) || std::abs(emissionValue - expectedEmission) > 0.002f ||
                !std::isfinite(lightingValue) || std::abs(lightingValue - expectedLighting) > 0.003f) {
                return "Unexpected Surface Cache material or light on card " + std::to_string(index) +
                    " (encoded albedo " + std::to_string(albedo[channel]) + ", coverage " + std::to_string(normal[3]) +
                    ", emission " + std::to_string(emissionValue) + ", lighting " + std::to_string(lightingValue) +
                    ", expected lighting " + std::to_string(expectedLighting) + ")";
            }
        }
        if (albedo[3] != 255u || normal[3] != 255u ||
            std::abs(int(normal[0]) - 128) > 2 || std::abs(int(normal[1]) - 128) > 2) {
            return "Opaque off-screen card center did not report coverage or a face-aligned normal";
        }
    }
    if (instanceDirections.size() != 2 || checkedFrontOrigins != 2) {
        return "The translated and mirrored instances were merged";
    }
    for (const auto& [instance, mask] : instanceDirections) {
        if (mask != (1u << kCardsPerBox) - 1) { return "Missing a card direction on an instance"; }
    }
    const auto unusedNormal = readSurfaceValue<std::array<uint8_t, 4>>(capture.artifacts[1].bytes, tileCenter(kCardCount));
    const auto unusedLighting = readSurfaceValue<std::array<uint16_t, 4>>(capture.artifacts[3].bytes, tileCenter(kCardCount));
    if (unusedNormal[3] != 0 || unusedLighting != std::array<uint16_t, 4>{}) {
        return "Empty Surface Cache tile retained coverage or outgoing light";
    }
    return {};
}

struct SurfaceCachePreview {
    SurfaceCachePreview()
    {
        preview.setDebugObserver(&inspector);
    }

    ~SurfaceCachePreview()
    {
        preview.setDebugObserver(nullptr);
    }

    std::shared_ptr<const debug::DebugCapture> captureAfterPass(render::RenderGraph& graph, std::string_view pass,
        debug::DebugValue resources, std::string_view output, std::string& log)
    {
        const auto request = inspector.core().dispatch({{"method", "capture.batch"}, {"params", {
            {"pass", pass}, {"checkpoint", "AfterPass"}, {"resources", std::move(resources)}}}});
        if (request.value("status", "") != "ok") {
            log = request.dump();
            return {};
        }
        if (!preview.render(graph, kAtlasEdge, kAtlasEdge, output)) {
            log = std::string(output) + " readback: " + preview.lastLog();
            return {};
        }
        inspector.poll();
        const auto job = request.at("result").at("job").get<std::string>();
        auto capture = inspector.core().completedCapture(job);
        if (!capture) {
            log = "Capture did not complete: " +
                inspector.core().dispatch({{"method", "jobs.get"}, {"params", {{"job", job}}}}).dump();
        }
        return capture;
    }

    // The inspector drains pending Vulkan captures before the preview destroys its device.
    render::RenderGraphPreviewRenderer preview;
    render::RenderDebugRuntime inspector{{}, render::RenderDebugDetail::Resources};
};

class SurfaceCacheTest final : public RHITest {
public:
    SurfaceCacheTest()
    {
        name = "lumen_surface_cache_capture";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        const std::filesystem::path root(PROJECT_SOURCE_DIR);
        auto cardPath = context.outputDirectory / "SurfaceCacheBoxes.meshcards";
        scene::SceneDocument document;
        std::string log;
        if (!prepareSurfaceFixture(context.outputDirectory / "SurfaceCacheBoxes.gltf", cardPath, document, log)) {
            return RHITestResult::fail(log);
        }

        RenderGraph graph;
        if (!loadRenderGraphFromFile(root / "Pipelines/Samples/lumen_surface_cache.metallic_graph.json", graph, log)) {
            return RHITestResult::fail(log);
        }
        const auto* node = graph.findNode("SurfaceCache");
        if (!node || !graph.setNodeProperties(node->id, {{"meshCardPaths", {cardPath.generic_string()}},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}})) {
            return RHITestResult::fail("Cannot configure the Surface Cache sample pass");
        }
        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 10.0f};
        camera.center = {0.0f, 0.0f, 11.0f};
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Invalid Surface Cache test camera");
        }

        bench::ValidationRecorder validation;
        SurfaceCachePreview capturePreview;
        auto& preview = capturePreview.preview;
        preview.bindRuntimeScene(&document);
        preview.bindRenderView(&view);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false, context.enableValidation, validation.sink())) {
            return RHITestResult::fail("Surface Cache preview setup: " + preview.lastLog());
        }
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = {0.0f, 0.0f, -1.0f};
        world.sun.illuminance = 2.0f;
        if (!preview.setWorldEnvironment(world)) { return RHITestResult::fail("Could not set the card lighting test Sun"); }
        preview.setRawReadbackEnabled(true);
        if (const auto result = preview.render(graph, kAtlasEdge, kAtlasEdge, "SurfaceCache.albedo"); !result) {
            const auto error = "Surface Cache capture: " + preview.lastLog();
            return result.error() == Error::Unsupported ? RHITestResult::skip(error) : RHITestResult::fail(error);
        }
        if (!saveRgba8Png(context.outputDirectory / "LumenSurfaceCacheAlbedo.png",
                reinterpret_cast<const uint8_t*>(preview.pixels().data()), kAtlasEdge, kAtlasEdge, log)) {
            return RHITestResult::fail(log);
        }

        debug::DebugValue resources = debug::DebugValue::array();
        for (const auto* atlas : {"albedo", "normal", "emissive", "lighting"}) {
            resources.push_back({{"id", "SurfaceCache." + std::string(atlas)},
                {"roi", {{"x", 0}, {"y", 0}, {"width", kAtlasEdge}, {"height", kAtlasEdge}}}});
        }
        resources.push_back({{"id", "SurfaceCache.cards"}, {"layout", "u32"},
            {"count", kCardCount * sizeof(CapturedCard) / sizeof(uint32_t)}});
        resources.push_back({{"id", "SurfaceCache.scene"}, {"layout", "u32"}, {"count", 4}});
        const auto capture = capturePreview.captureAfterPass(graph, "SurfaceCache", std::move(resources),
            "SurfaceCache.depth", log);
        if (!capture) { return RHITestResult::fail(log); }
        if (const auto error = checkSurfaceCapture(*capture, document.resourceIdentity()); !error.empty()) {
            return RHITestResult::fail(error);
        }
        const auto& depth = preview.readbackBytes();
        if (preview.readbackFormat() != Format::R16Unorm || depth.size() != kAtlasPixels * sizeof(uint16_t)) {
            return RHITestResult::fail("Expected R16 UNORM card depth");
        }
        for (uint32_t index = 0; index < kCardCount; ++index) {
            const int raw = readSurfaceValue<uint16_t>(depth, tileCenter(index));
            if (std::abs(raw - 16384) > 2) {
                return RHITestResult::fail("Card center depth did not encode a unit-box face: " + std::to_string(raw));
            }
        }
        if (readSurfaceValue<uint16_t>(depth, tileCenter(kCardCount)) != 0xffffu) {
            return RHITestResult::fail("Uncovered Surface Cache depth did not retain the UE sentinel");
        }

        const auto& cards = capture->artifacts[4].bytes;
        uint32_t front = 0;
        while (front < kCardCount && readSurfaceValue<CapturedCard>(cards, front).axisZ[2] < 0.9999f) {
            ++front;
        }
        if (front == kCardCount) { return RHITestResult::fail("Missing unrotated receiver card for Rect lighting"); }
        const size_t pixel = tileCenter(front);
        const auto position = cardCenterWorldPosition(readSurfaceValue<CapturedCard>(cards, front),
            readSurfaceValue<uint16_t>(depth, pixel));
        scene::LightingSettings lighting = document.lighting();
        scene::RectLight rect;
        rect.position = {position[0], position[1], position[2] + 1.0f};
        rect.direction = {0.0f, 0.0f, -1.0f};
        rect.width = rect.height = 2.0f;
        rect.luminance = 1.0f;
        lighting.rectLights = {rect};
        if (!preview.setLighting(lighting) || !preview.render(graph, kAtlasEdge, kAtlasEdge, "SurfaceCache.lighting")) {
            return RHITestResult::fail("Basic Resolve Rect lighting: " + preview.lastLog());
        }
        using HalfPixel = std::array<uint16_t, 4>;
        if (preview.readbackFormat() != Format::RGBA16Sfloat ||
            preview.readbackBytes().size() != kAtlasPixels * sizeof(HalfPixel)) {
            return RHITestResult::fail("Unexpected basic Resolve lighting atlas format");
        }
        const auto before = readSurfaceValue<HalfPixel>(capture->artifacts[3].bytes, pixel);
        const auto after = readSurfaceValue<HalfPixel>(preview.readbackBytes(), pixel);
        const auto albedo = readSurfaceValue<std::array<uint8_t, 4>>(capture->artifacts[0].bytes, pixel);
        const float normalizedIntegral = centeredRectCosineIntegral(1.0f, 1.0f, 1.0f) / 3.14159265358979323846f;
        for (size_t channel = 0; channel < 3; ++channel) {
            const float encoded = float(albedo[channel]) / 255.0f;
            const float actual = halfToFloat(after[channel]) - halfToFloat(before[channel]);
            const float expected = normalizedIntegral * encoded * encoded;
            if (!(std::abs(actual - expected) < 0.003f)) {
                return RHITestResult::fail(std::format("Basic Resolve Rect contribution is {}, expected {}", actual, expected));
            }
        }
        if (!graph.setNodeProperties(node->id, {{"meshCardPaths", {cardPath.generic_string()}},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"persistentCards", true},
                {"rectLightSamples", 1u}, {"maxStochasticDirectLightingCardsPerFrame", kCardCount}})) {
            return RHITestResult::fail("Could not enable stochastic lighting on the basic Surface Cache");
        }
        rect.luminance *= 0.5f;
        lighting.rectLights = {rect, rect};
        if (!preview.setLighting(lighting) || !preview.render(graph, kAtlasEdge, kAtlasEdge, "SurfaceCache.lighting")) {
            return RHITestResult::fail("Basic Resolve stochastic composition: " + preview.lastLog());
        }
        const auto composed = readSurfaceValue<HalfPixel>(preview.readbackBytes(), pixel);
        for (size_t channel = 0; channel < 3; ++channel) {
            if (std::abs(halfToFloat(composed[channel]) - halfToFloat(after[channel])) > 0.003f) {
                return RHITestResult::fail("Basic Resolve stochastic composition changed irradiance for identical Rects");
            }
        }
        if (!preview.render(graph, kAtlasEdge, kAtlasEdge, "SurfaceCache.stochasticDirectHistory")) {
            return RHITestResult::fail("Basic Resolve stochastic refresh: " + preview.lastLog());
        }
        if (preview.readbackFormat() != Format::RGBA32Sfloat ||
            readSurfaceValue<std::array<float, 4>>(preview.readbackBytes(), pixel)[3] != 2.0f) {
            return RHITestResult::fail("Basic Resolve did not accumulate a second Rect batch");
        }
        lighting.rectLights.clear();
        if (!preview.setLighting(lighting)) { return RHITestResult::fail("Could not isolate sunlight on the card"); }
        world.source = environment::EnvironmentSource::PhysicalAtmosphere;
        world.sun.direction = {0.0f, -0.8660254f, -0.5f};
        world.weather.cloudCoverage = 1.0f;
        world.weather.cloudDensity = 0.75f;
        world.weather.noiseSeed = 27;
        float cardSunlight[2]{};
        for (uint32_t cloudy = 0; cloudy < 2; ++cloudy) {
            world.weather.cloudEnabled = cloudy != 0;
            if (!preview.setWorldEnvironment(world) || !preview.render(graph, kAtlasEdge, kAtlasEdge, "SurfaceCache.lighting")) {
                return RHITestResult::fail("Physical sunlight on a Surface Cache card: " + preview.lastLog());
            }
            const auto sample = readSurfaceValue<HalfPixel>(preview.readbackBytes(), pixel);
            cardSunlight[cloudy] = halfToFloat(sample[0]) + halfToFloat(sample[1]) + halfToFloat(sample[2]);
        }
        if (!(cardSunlight[1] > 0.0f && cardSunlight[1] < cardSunlight[0])) {
            return RHITestResult::fail(std::format("Expected less sunlight on the cloud-shadowed card, clear={} cloudy={}",
                cardSunlight[0], cardSunlight[1]));
        }
        if (validation.failed()) {
            return RHITestResult::fail("Surface Cache Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass("Captured separate primitive materials, opaque depth, and outgoing light for twelve off-screen cards.");
    }
};

METALLIC_REGISTER_RHI_TEST(SurfaceCacheTest);

struct LumenRayResult {
    float hitDistance, surfaceExpansion, weightSum, radianceFactor;
    std::array<float, 4> normal;
    std::array<float, 4> radiance;
    uint32_t geometryClass, clipmap, steps, cacheStatus;
    std::array<uint32_t, 4> candidates;
    uint32_t cardIndex, cardObject;
    float atlasU, atlasV;
};
static_assert(sizeof(LumenRayResult) == 96);

constexpr uint32_t kInvalidRayIndex = ~0u;
constexpr uint32_t kRayOutside = 0;
constexpr uint32_t kRayMiss = 1;
constexpr uint32_t kRayHit = 2;
constexpr uint32_t kRayUnavailable = 3;
constexpr uint32_t kRayPartial = 4;
constexpr uint32_t kRayNoGeometryHit = 0;
constexpr uint32_t kRaySuppressed = 1;
constexpr uint32_t kRayNoCard = 2;
constexpr uint32_t kRaySampled = 3;
constexpr size_t kLumenRayCount = 8;

debug::DebugValue lumenRay(std::array<float, 3> origin, std::array<float, 3> direction, float maxDistance)
{
    return {{"origin", origin}, {"direction", direction}, {"minDistance", 0.0f}, {"maxDistance", maxDistance}};
}

debug::DebugValue describeLumenRay(const LumenRayResult& ray)
{
    return {{"class", ray.geometryClass}, {"clipmap", ray.clipmap}, {"steps", ray.steps},
        {"status", ray.cacheStatus}, {"distance", ray.hitDistance}, {"expansion", ray.surfaceExpansion},
        {"normal", {ray.normal[0], ray.normal[1], ray.normal[2]}}, {"weight", ray.weightSum},
        {"cardWeight", ray.normal[3]}, {"atlasUV", {ray.atlasU, ray.atlasV}}, {"radianceFactor", ray.radianceFactor},
        {"radiance", ray.radiance}, {"candidates", ray.candidates},
        {"card", ray.cardIndex}, {"object", ray.cardObject}};
}

std::string checkLumenHit(const LumenRayResult& ray, uint32_t clipmap, uint32_t object, uint32_t cardDirection,
    const std::vector<uint8_t>& cards, std::array<float, 3> expectedNormal, float expectedDistance,
    float expectedRadiance)
{
    constexpr float voxelSize = 3.0f / 56.0f;
    const float distanceTolerance = 1.5f * std::ldexp(voxelSize, int(clipmap));
    const float expectedExpansion = std::ldexp(voxelSize * 0.5f, int(clipmap));
    const float normalDot = ray.normal[0] * expectedNormal[0] + ray.normal[1] * expectedNormal[1] +
        ray.normal[2] * expectedNormal[2];
    // Face-center rays have four covered, depth-visible taps and one dominant cardinal card.
    // Its weight is cos² of the angle to the quantized GDF normal.
    if (ray.geometryClass != kRayHit || ray.clipmap != clipmap || ray.cacheStatus != kRaySampled ||
        ray.steps == 0 || !(std::abs(ray.hitDistance - expectedDistance) < distanceTolerance) ||
        !(std::abs(ray.surfaceExpansion - expectedExpansion) < 1.0e-6f) || !(normalDot > 0.98f) ||
        !(std::abs(ray.weightSum - 1.0f) < 0.04f) || !(std::abs(ray.normal[3] - 1.0f) < 0.04f) ||
        ray.radianceFactor != 1.0f || ray.candidates[0] != object || ray.cardObject != object ||
        ray.cardIndex >= kCardCount) {
        return "Unexpected Lumen hit: " + describeLumenRay(ray).dump();
    }
    const auto card = readSurfaceValue<CapturedCard>(cards, ray.cardIndex);
    const size_t center = tileCenter(ray.cardIndex);
    const float centerU = float(center % kAtlasEdge) / float(kAtlasEdge);
    const float centerV = float(center / kAtlasEdge) / float(kAtlasEdge);
    constexpr float uvTolerance = 0.125f / kAtlasEdge;
    if (card.metadata[0] != object || card.metadata[2] != cardDirection ||
        !(std::abs(ray.atlasU - centerU) < uvTolerance) || !(std::abs(ray.atlasV - centerV) < uvTolerance) ||
        !std::all_of(ray.radiance.begin(), ray.radiance.begin() + 3, [&](float value) {
            return std::abs(value - expectedRadiance) < 0.002f;
        })) {
        return "Unexpected card direction or scene-linear outgoing radiance: " + describeLumenRay(ray).dump();
    }
    return {};
}

bool emptyLumenSample(const LumenRayResult& ray)
{
    return ray.weightSum == 0.0f && ray.cardIndex == kInvalidRayIndex && ray.cardObject == kInvalidRayIndex &&
        ray.radiance[0] == 0.0f && ray.radiance[1] == 0.0f && ray.radiance[2] == 0.0f;
}

class LumenGlobalTraceTest final : public RHITest {
public:
    LumenGlobalTraceTest()
    {
        name = "lumen_global_tracing_surface_cache";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        const std::filesystem::path root(PROJECT_SOURCE_DIR);
        const auto fixturePath = context.outputDirectory / "LumenTraceBoxes.gltf";
        const auto cardPath = context.outputDirectory / "LumenTraceBoxes.meshcards";
        const auto fieldPath = context.outputDirectory / "LumenTraceBoxes.meshdf";
        scene::SceneDocument document;
        std::string log;
        if (!prepareSurfaceFixture(fixturePath, cardPath, document, log, 0.0f) ||
            !writeAnalyticBoxField(fieldPath, document, log)) {
            return RHITestResult::fail(log);
        }

        uint32_t leftObject = kInvalidRayIndex;
        uint32_t rightObject = kInvalidRayIndex;
        for (const auto& node : document.renderNodes()) {
            auto& object = node.worldMatrix.a[12] < 0.0f ? leftObject : rightObject;
            object = uint32_t(node.object);
        }
        if (leftObject == rightObject || leftObject == kInvalidRayIndex || rightObject == kInvalidRayIndex) {
            return RHITestResult::fail("The Lumen ray fixture needs two distinct instances of the same source mesh");
        }

        const float cosAngle = std::sqrt(3.0f) * 0.5f;
        const std::array mirrorNormal{-cosAngle, 0.0f, 0.5f};
        const std::array front{0.0f, 0.0f, 1.0f};
        const std::array back{0.0f, 0.0f, -1.0f};
        // y=0 is a logical page boundary for both camera-centered clipmaps.
        const std::array rays{
            lumenRay({-1.05f, 0.0f, 1.25f}, back, 2.0f),
            lumenRay({0.9f - cosAngle, 0.0f, 0.35f}, {cosAngle, 0.0f, -0.5f}, 1.0f),
            lumenRay({-1.05f, 0.0f, -1.25f}, front, 2.0f),
            lumenRay({-1.05f, 0.0f, 2.5f}, back, 2.5f),
            lumenRay({0.0f, 1.0f, 1.25f}, back, 2.0f),
            lumenRay({3.5f, 0.0f, 1.25f}, back, 2.0f),
            lumenRay({0.0f, 1.0f, 1.25f}, back, 5.0f),
            lumenRay({-1.05f, 0.0f, 0.51f}, back, 1.0f)};
        static_assert(rays.size() == kLumenRayCount);

        RenderGraph graph;
        if (!loadRenderGraphFromFile(root / "Pipelines/Samples/lumen_global_tracing.metallic_graph.json", graph, log)) {
            return RHITestResult::fail(log);
        }
        const auto* fieldNode = graph.findNode("GlobalDistanceFieldPages");
        const auto* surfaceNode = graph.findNode("SurfaceCache");
        const auto* traceNode = graph.findNode("Trace");
        if (!fieldNode || !surfaceNode || !traceNode) {
            return RHITestResult::fail("Missing one of the Lumen global tracing sample passes");
        }
        const auto fieldId = fieldNode->id;
        const auto surfaceId = surfaceNode->id;
        nlohmann::json fieldProperties{{"distanceFieldPaths", {fieldPath.generic_string()}}, {"extent", 1.5f},
            {"resolution", 56}, {"maxPhysicalPages", 1024}, {"quantized", true}, {"clipmapCount", 2},
            {"buildObjectGrid", true}};
        nlohmann::json surfaceProperties{{"meshCardPaths", {cardPath.generic_string()}}, {"atlasSize", kAtlasEdge},
            {"tileResolution", kTileEdge}};
        if (!graph.setNodeProperties(fieldId, fieldProperties) ||
            !graph.setNodeProperties(surfaceId, surfaceProperties) ||
            !graph.setNodeProperties(traceNode->id, {{"rays", rays}})) {
            return RHITestResult::fail("Could not configure Lumen ray fixtures");
        }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 0.0f};
        camera.center = {0.0f, 0.0f, 1.0f};
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Invalid Lumen ray test camera");
        }

        bench::ValidationRecorder validation;
        SurfaceCachePreview capturePreview;
        auto& preview = capturePreview.preview;
        preview.bindRuntimeScene(&document);
        preview.bindRenderView(&view);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false, context.enableValidation, validation.sink())) {
            return RHITestResult::fail("Lumen global tracing preview setup: " + preview.lastLog());
        }
        environment::WorldEnvironment world;
        world.sun.enabled = false;
        if (!preview.setWorldEnvironment(world)) { return RHITestResult::fail("Could not set the emissive-only world"); }
        preview.setRawReadbackEnabled(true);
        constexpr std::string_view output = "Trace.radiance";
        if (const auto rendered = preview.render(graph, kAtlasEdge, kAtlasEdge, output); !rendered) {
            const auto error = "Lumen global tracing preview: " + preview.lastLog();
            if (rendered.error() == Error::Unsupported &&
                (preview.lastLog().find("requires R8 storage image support") != std::string::npos ||
                    preview.lastLog().find("requires R16 storage image support") != std::string::npos)) {
                return RHITestResult::skip(error);
            }
            return RHITestResult::fail(error);
        }

        const auto surface = capturePreview.captureAfterPass(graph, "SurfaceCache", debug::DebugValue::array({
            {{"id", "SurfaceCache.cards"}, {"layout", "u32"}, {"count", kCardCount * sizeof(CapturedCard) / sizeof(uint32_t)}},
        }), output, log);
        if (!surface) { return RHITestResult::fail(log); }
        if (surface->artifacts.size() != 1 || surface->artifacts[0].bytes.size() != kCardCount * sizeof(CapturedCard)) {
            return RHITestResult::fail("Unexpected Lumen ray fixture card layout");
        }
        const auto& cards = surface->artifacts[0].bytes;
        const auto captureRays = [&](std::array<LumenRayResult, kLumenRayCount>& hits) {
            // Capture requests belong to the currently compiled graph generation.
            if (graph.dirty() && !preview.render(graph, kAtlasEdge, kAtlasEdge, output, false)) {
                log = preview.lastLog();
                return false;
            }
            const auto capture = capturePreview.captureAfterPass(graph, "Trace", debug::DebugValue::array({
                {{"id", "Trace.results"}, {"layout", "u32"}, {"count", sizeof(hits) / sizeof(uint32_t)}},
            }), output, log);
            if (!capture) { return false; }
            if (capture->artifacts.size() != 1 || capture->artifacts[0].bytes.size() != sizeof(hits)) {
                log = "Unexpected fixed-ray result buffer layout";
                return false;
            }
            std::memcpy(hits.data(), capture->artifacts[0].bytes.data(), sizeof(hits));
            return true;
        };

        std::array<LumenRayResult, kLumenRayCount> hits;
        if (!captureRays(hits)) { return RHITestResult::fail(log); }
        for (const auto& error : {
            checkLumenHit(hits[0], 0, leftObject, 5, cards, front, 0.75f, 0.5f),
            checkLumenHit(hits[1], 0, rightObject, 1, cards, mirrorNormal, 0.6f, 0.125f),
            checkLumenHit(hits[2], 0, leftObject, 4, cards, back, 0.75f, 0.0f),
            checkLumenHit(hits[3], 1, leftObject, 5, cards, front, 2.0f, 0.5f),
        }) {
            if (!error.empty()) { return RHITestResult::fail(error); }
        }
        constexpr std::array missClasses{kRayMiss, kRayOutside, kRayPartial};
        for (size_t i = 0; i < missClasses.size(); ++i) {
            const auto& hit = hits[4 + i];
            if (hit.geometryClass != missClasses[i] || hit.hitDistance != -1.0f || hit.clipmap != kInvalidRayIndex ||
                hit.cacheStatus != kRayNoGeometryHit || !emptyLumenSample(hit) ||
                hit.candidates[0] != kInvalidRayIndex) {
                return RHITestResult::fail("Incorrect Lumen miss classification: " + describeLumenRay(hit).dump());
            }
        }
        const auto& nearHit = hits.back();
        if (nearHit.geometryClass != kRayHit || nearHit.cacheStatus != kRaySuppressed ||
            nearHit.radianceFactor != 0.0f || !emptyLumenSample(nearHit)) {
            return RHITestResult::fail("Expected the UE near-origin radiance suppression: " + describeLumenRay(nearHit).dump());
        }
        const auto& pixels = preview.readbackBytes();
        if (preview.readbackFormat() != Format::RGBA16Sfloat || pixels.size() != kLumenRayCount * 4 * sizeof(uint16_t)) {
            return RHITestResult::fail("Expected one RGBA16F radiance texel per fixed ray");
        }
        for (size_t i = 0; i < hits.size(); ++i) {
            const auto rgba = readSurfaceValue<std::array<uint16_t, 4>>(pixels, i);
            for (size_t channel = 0; channel < 3; ++channel) {
                if (!(std::abs(halfToFloat(rgba[channel]) - hits[i].radiance[channel]) < 0.001f)) {
                    return RHITestResult::fail("The trace radiance texture disagrees with the GPU ray result");
                }
            }
        }
        if (!preview.render(graph, kAtlasEdge, kAtlasEdge, "FinalBlit.color")) {
            return RHITestResult::fail("Lumen fixed-ray preview: " + preview.lastLog());
        }
        if (!saveRgba8Png(context.outputDirectory / "LumenGlobalTraceRadiance.png",
                reinterpret_cast<const uint8_t*>(preview.pixels().data()), preview.width(), preview.height(), log)) {
            return RHITestResult::fail(log);
        }

        debug::DebugValue evidence{{"rays", rays}, {"fullBudget", debug::DebugValue::array()}};
        for (const auto& hit : hits) {
            evidence["fullBudget"].push_back(describeLumenRay(hit));
        }
        const auto linearHits = hits;
        surfaceProperties["objectCardRanges"] = true;
        if (!graph.setNodeProperties(surfaceId, surfaceProperties) || !captureRays(hits)) {
            return RHITestResult::fail("Object-scoped Surface Cache tracing: " + log);
        }
        if (std::memcmp(linearHits.data(), hits.data(), sizeof(hits)) != 0) {
            return RHITestResult::fail("Object-scoped Surface Cache tracing changed a fixed-ray result");
        }
        constexpr uint32_t rangeWords = kLumenCardSceneRangeBase + 2 * kLumenCardSceneRangeStride;
        const auto rangeCapture = capturePreview.captureAfterPass(graph, "SurfaceCache", debug::DebugValue::array({
            {{"id", "SurfaceCache.scene"}, {"layout", "u32"}, {"count", rangeWords}},
        }), output, log);
        if (!rangeCapture || rangeCapture->artifacts.size() != 1 ||
            rangeCapture->artifacts[0].bytes.size() != rangeWords * sizeof(uint32_t)) {
            return RHITestResult::fail("Object-scoped Surface Cache metadata: " + log);
        }
        const auto table = readSurfaceValue<std::array<uint32_t, rangeWords>>(rangeCapture->artifacts[0].bytes, 0);
        if (table[kLumenCardSceneHeaderWords] != kLumenCardSceneRangeTag || table[kLumenCardSceneRangeCount] != 2) {
            return RHITestResult::fail("Surface Cache range table must contain both fixture objects");
        }
        std::array<bool, kCardCount> visited{};
        for (uint32_t word = kLumenCardSceneRangeBase; word < rangeWords; word += kLumenCardSceneRangeStride) {
            const uint32_t object = table[word], first = table[word + 1], end = table[word + 2];
            if (first >= end || end > kCardCount ||
                (word > kLumenCardSceneRangeBase && table[word - kLumenCardSceneRangeStride] >= object)) {
                return RHITestResult::fail("Surface Cache range table has unsorted objects or invalid bounds");
            }
            for (uint32_t slot = first; slot < end; ++slot) {
                if (visited[slot] || readSurfaceValue<CapturedCard>(cards, slot).metadata[0] != object) {
                    return RHITestResult::fail("Surface Cache range table includes an unrelated or repeated atlas slot");
                }
                visited[slot] = true;
            }
        }
        if (!std::ranges::all_of(visited, [](bool value) { return value; })) {
            return RHITestResult::fail("Surface Cache range table omitted an atlas slot");
        }
        surfaceProperties["meshCardPaths"] = nlohmann::json::array();
        if (!graph.setNodeProperties(surfaceId, surfaceProperties) || !captureRays(hits)) {
            return RHITestResult::fail("Lumen geometry without cards: " + log);
        }
        if (hits[0].geometryClass != kRayHit || hits[0].cacheStatus != kRayNoCard ||
            hits[0].candidates[0] != leftObject || !emptyLumenSample(hits[0])) {
            return RHITestResult::fail("Missing card was confused with a miss or valid black: " + describeLumenRay(hits[0]).dump());
        }
        evidence["firstRayWithoutCards"] = describeLumenRay(hits[0]);

        fieldProperties["maxPhysicalPages"] = 0;
        surfaceProperties["meshCardPaths"] = {cardPath.generic_string()};
        if (!graph.setNodeProperties(fieldId, fieldProperties) || !graph.setNodeProperties(surfaceId, surfaceProperties) ||
            !captureRays(hits)) {
            return RHITestResult::fail("Lumen zero-budget object grid: " + log);
        }
        if ((hits[0].geometryClass != kRayUnavailable &&
                (hits[0].geometryClass != kRayHit || hits[0].cacheStatus != kRayNoCard)) ||
            hits[0].candidates[0] != kInvalidRayIndex || !emptyLumenSample(hits[0])) {
            return RHITestResult::fail("An overflow page supplied a false usable candidate: " + describeLumenRay(hits[0]).dump());
        }
        evidence["firstRayWithoutResidentPages"] = describeLumenRay(hits[0]);
        if (validation.failed()) {
            return RHITestResult::fail("Lumen global tracing Vulkan validation: " + validation.snapshot().dump());
        }
        const auto evidencePath = context.outputDirectory / "LumenGlobalTraceReadback.json";
        std::ofstream outputFile(evidencePath);
        outputFile << evidence.dump(2) << '\n';
        outputFile.close();
        if (!outputFile) { return RHITestResult::fail("Cannot write " + evidencePath.string()); }
        return RHITestResult::pass(
            "Validated clipmap hits, mirrored instance selection, card radiance, ray coverage and zero-budget pages.");
    }
};

METALLIC_REGISTER_RHI_TEST(LumenGlobalTraceTest);

constexpr uint32_t kSingleBounceEdge = 128;

struct BounceImageStats {
    std::array<double, 3> receiverAverage{};
    float maxRgb = 0.0f;
};

std::optional<BounceImageStats> readSingleBounceStats(const render::RenderGraphPreviewRenderer& preview,
    render::Format format, std::string& log)
{
    using HalfPixel = std::array<uint16_t, 4>;
    using FloatPixel = std::array<float, 4>;
    const bool fullPrecision = format == render::Format::RGBA32Sfloat;
    const size_t pixelStride = fullPrecision ? sizeof(FloatPixel) : sizeof(HalfPixel);
    const auto& bytes = preview.readbackBytes();
    if (preview.readbackFormat() != format ||
        bytes.size() != size_t(kSingleBounceEdge) * kSingleBounceEdge * pixelStride) {
        log = "Unexpected single-bounce evidence format or resolution";
        return std::nullopt;
    }
    BounceImageStats stats;
    // Interior of the receiver on the side under the blocker.
    constexpr uint32_t kStartX = 76, kEndX = 99, kStartY = 34, kEndY = 58;
    constexpr double kPixelCount = (kEndX - kStartX) * (kEndY - kStartY);
    for (uint32_t y = 0; y < kSingleBounceEdge; ++y) {
        for (uint32_t x = 0; x < kSingleBounceEdge; ++x) {
            const size_t index = size_t(y) * kSingleBounceEdge + x;
            FloatPixel pixel;
            if (fullPrecision) {
                pixel = readSurfaceValue<FloatPixel>(bytes, index);
            } else {
                const auto half = readSurfaceValue<HalfPixel>(bytes, index);
                std::transform(half.begin(), half.end(), pixel.begin(), halfToFloat);
            }
            for (size_t channel = 0; channel < 3; ++channel) {
                const float radiance = pixel[channel];
                if (!std::isfinite(radiance) || radiance < 0.0f) {
                    log = "Single-bounce evidence contains invalid radiance";
                    return std::nullopt;
                }
                stats.maxRgb = std::max(stats.maxRgb, radiance);
                if (x >= kStartX && x < kEndX && y >= kStartY && y < kEndY) {
                    stats.receiverAverage[channel] += radiance / kPixelCount;
                }
            }
        }
    }
    return stats;
}

bool loadSingleBounceFixture(RHITestContext& context, scene::SceneDocument& document,
    render::RenderGraph& graph, std::string& log)
{
    const std::filesystem::path root(PROJECT_SOURCE_DIR);
    const auto fixture = context.outputDirectory / "LumenSingleBounce.gltf";
    std::error_code fileError;
    std::filesystem::copy_file(root / "Asset/Lumen/SingleBounce.gltf", fixture,
        std::filesystem::copy_options::overwrite_existing, fileError);
    if (fileError) {
        log = "Could not copy the single-bounce fixture: " + fileError.message();
        return false;
    }
    if (!document.load(fixture)) {
        log = document.lastLoadResult().error;
        return false;
    }
    std::vector<std::string> fieldPaths, cardPaths;
    for (int32_t mesh = 0; mesh < 3; ++mesh) {
        const auto base = "LumenSingleBounce" + std::to_string(mesh);
        const auto field = context.outputDirectory / (base + ".meshdf");
        const auto cards = context.outputDirectory / (base + ".meshcards");
        if (!writeAnalyticBoxField(field, document, log, mesh) || !writeAnalyticBoxCards(cards, document, mesh, log)) {
            return false;
        }
        fieldPaths.push_back(field.generic_string());
        cardPaths.push_back(cards.generic_string());
    }
    if (!loadRenderGraphFromFile(root / "Pipelines/Samples/lumen_single_bounce.metallic_graph.json", graph, log)) {
        return false;
    }
    const auto* fieldNode = graph.findNode("GlobalDistanceFieldPages");
    const auto* surfaceNode = graph.findNode("SurfaceCache");
    if (!fieldNode || !surfaceNode) {
        log = "Missing one of the single-bounce sample producers";
        return false;
    }
    auto fieldProperties = fieldNode->properties;
    fieldProperties["distanceFieldPaths"] = std::move(fieldPaths);
    auto cardProperties = surfaceNode->properties;
    cardProperties["meshCardPaths"] = std::move(cardPaths);
    if (!graph.setNodeProperties(fieldNode->id, std::move(fieldProperties)) ||
        !graph.setNodeProperties(surfaceNode->id, std::move(cardProperties))) {
        log = "Could not bind fixture fields and cards to the single-bounce sample";
        return false;
    }
    return true;
}

class LumenSingleBounceTest final : public RHITest {
public:
    LumenSingleBounceTest()
    {
        name = "lumen_single_bounce_realtime";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        scene::SceneDocument document;
        RenderGraph graph;
        std::string log;
        if (!loadSingleBounceFixture(context, document, graph, log)) { return RHITestResult::fail(log); }

        scene::SceneEntity blocker = scene::kNullSceneEntity;
        scene::SceneEntity emitter = scene::kNullSceneEntity;
        int32_t emitterMaterial = -1;
        for (const auto& node : document.renderNodes()) {
            const auto& primitive = document.renderPrimitives()[node.renderPrimitiveIndex];
            if (primitive.meshIndex == 1) {
                emitter = node.object;
                emitterMaterial = node.materialIndex;
            }
            if (primitive.meshIndex == 2) { blocker = node.object; }
        }
        if (blocker == scene::kNullSceneEntity || emitter == scene::kNullSceneEntity || emitterMaterial < 0 ||
            !document.setObjectVisible(blocker, false)) {
            return RHITestResult::fail("Expected separately editable emitter and blocker objects");
        }

        const auto* surfaceNode = graph.findNode("SurfaceCache");
        const uint32_t tileResolution = surfaceNode->properties.value("tileResolution", kTileEdge);

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 3.0f};
        camera.orthographic = true;
        camera.orthoHeight = 1.25f;
        camera.farPlane = 8.0f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kSingleBounceEdge, kSingleBounceEdge)) {
            return RHITestResult::fail("Invalid single-bounce test camera");
        }

        bench::ValidationRecorder validation;
        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        preview.bindRenderView(&view);
        const auto initialized = metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false,
            context.enableValidation, validation.sink());
        if (!initialized) { return RHITestResult::fail("Single-bounce preview setup: " + preview.lastLog()); }
        preview.setEnvironment({.enabled = false, .visible = false});
        if (!preview.setWorldEnvironment(environment::WorldEnvironment{})) {
            return RHITestResult::fail("Could not select an emissive-only world");
        }
        preview.setLighting(document.lighting());
        preview.setRawReadbackEnabled(true);

        const auto sample = [&](std::string_view output,
            Format format = Format::RGBA16Sfloat) -> std::optional<BounceImageStats> {
            if (!preview.render(graph, kSingleBounceEdge, kSingleBounceEdge, output)) {
                log = std::string(output) + ": " + preview.lastLog();
                return std::nullopt;
            }
            return readSingleBounceStats(preview, format, log);
        };
        constexpr std::string_view kIndirect = "Gather.indirectDiffuse";
        const auto baseline = sample(kIndirect);
        if (!baseline) { return RHITestResult::fail(log); }
        const auto directColor = sample("Deferred.color", Format::RGBA32Sfloat);
        if (!directColor) { return RHITestResult::fail(log); }
        const auto composite = sample("Gather.color", Format::RGBA32Sfloat);
        if (!composite) { return RHITestResult::fail(log); }
        if (!savePreview(preview, graph, context.outputDirectory / "LumenSingleBounceOpen.png", log)) {
            return RHITestResult::fail(log);
        }

        const auto emissive = document.materials().at(emitterMaterial);
        auto darkEmitter = emissive;
        darkEmitter.emissiveFactor = float3(0.0f);
        if (!document.setMaterialProperties(emitterMaterial, darkEmitter)) {
            return RHITestResult::fail("Could not extinguish the offscreen emitter");
        }
        const auto dark = sample(kIndirect);
        if (!dark) { return RHITestResult::fail(log); }
        if (!document.setMaterialProperties(emitterMaterial, emissive) ||
            !document.setObjectVisible(blocker, true)) {
            return RHITestResult::fail("Could not restore the emitter and enable the blocker");
        }
        const auto blocked = sample(kIndirect);
        if (!blocked) { return RHITestResult::fail(log); }
        if (!savePreview(preview, graph, context.outputDirectory / "LumenSingleBounceBlocked.png", log)) {
            return RHITestResult::fail(log);
        }

        if (!document.setObjectVisible(emitter, false) || !document.setObjectVisible(blocker, false)) {
            return RHITestResult::fail("Could not isolate the receiver for Sun shadow validation");
        }
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = float3(0.0f, -0.8f, -0.6f);
        world.sun.illuminance = 4.0f;
        if (!preview.setWorldEnvironment(world)) { return RHITestResult::fail("Could not set the Sun"); }
        const auto readReceiverCard = [&]() -> std::optional<float> {
            if (!preview.render(graph, kSingleBounceEdge, kSingleBounceEdge, "SurfaceCache.lighting")) {
                log = "Surface Cache receiver lighting: " + preview.lastLog();
                return std::nullopt;
            }
            using Pixel = std::array<uint16_t, 4>;
            constexpr uint32_t kReceiverFrontCard = 5;
            const auto& pixels = preview.readbackBytes();
            const uint32_t tilesPerRow = preview.width() / tileResolution;
            const uint32_t x = (kReceiverFrontCard % tilesPerRow) * tileResolution + tileResolution / 2;
            const uint32_t y = (kReceiverFrontCard / tilesPerRow) * tileResolution + tileResolution / 2;
            if (preview.readbackFormat() != Format::RGBA16Sfloat ||
                pixels.size() != size_t(preview.width()) * preview.height() * sizeof(Pixel)) {
                log = "Expected an RGBA16F Surface Cache lighting atlas";
                return std::nullopt;
            }
            const auto pixel = readSurfaceValue<Pixel>(pixels, size_t(y) * preview.width() + x);
            return halfToFloat(pixel[0]);
        };
        const auto sunOpen = readReceiverCard();
        if (!sunOpen) { return RHITestResult::fail(log); }
        if (!document.setObjectVisible(blocker, true)) {
            return RHITestResult::fail("Could not enable the Sun blocker");
        }
        const auto sunBlocked = readReceiverCard();
        if (!sunBlocked) { return RHITestResult::fail(log); }

        world.sun.enabled = false;
        if (!preview.setWorldEnvironment(world) || !document.setObjectVisible(blocker, false)) {
            return RHITestResult::fail("Could not isolate punctual card lighting");
        }
        scene::LightingSettings punctual = document.lighting();
        scene::PunctualLight light;
        light.properties.intensityUnit = scene::LightUnit::Candela;
        light.properties.intensity = 4.0;
        light.properties.range = 4.0;
        light.position = float3(0.0f, 1.2f, 0.95f);
        light.direction = float3(0.0f, -0.8f, -0.6f);
        punctual.lights = {light};
        preview.setLighting(punctual);
        const auto pointOpen = readReceiverCard();
        if (!pointOpen) { return RHITestResult::fail(log); }
        if (!document.setObjectVisible(blocker, true)) {
            return RHITestResult::fail("Could not enable the point light blocker");
        }
        const auto pointBlocked = readReceiverCard();
        if (!pointBlocked) { return RHITestResult::fail(log); }

        if (!document.setObjectVisible(blocker, false)) {
            return RHITestResult::fail("Could not expose the receiver to the spotlight");
        }
        punctual.lights[0].properties.type = "spot";
        punctual.lights[0].properties.innerConeAngle = 0.15;
        punctual.lights[0].properties.outerConeAngle = 0.35;
        preview.setLighting(punctual);
        const auto spotOnAxis = readReceiverCard();
        if (!spotOnAxis) { return RHITestResult::fail(log); }
        punctual.lights[0].direction = -light.direction;
        preview.setLighting(punctual);
        const auto spotAway = readReceiverCard();
        if (!spotAway) { return RHITestResult::fail(log); }

        const nlohmann::json evidence{
            {"receiverOpen", baseline->receiverAverage}, {"directMaximum", directColor->maxRgb},
            {"receiverComposite", composite->receiverAverage}, {"darkMaximum", dark->maxRgb},
            {"receiverBlocked", blocked->receiverAverage},
            {"sunCardOpen", *sunOpen}, {"sunCardBlocked", *sunBlocked},
            {"pointCardOpen", *pointOpen}, {"pointCardBlocked", *pointBlocked},
            {"spotCardOnAxis", *spotOnAxis}, {"spotCardAway", *spotAway},
        };
        std::ofstream evidenceFile(context.outputDirectory / "LumenSingleBounceReadback.json");
        evidenceFile << evidence.dump(2) << '\n';
        evidenceFile.close();
        if (!evidenceFile) { return RHITestResult::fail("Could not save single-bounce readback"); }

        const auto& rgb = baseline->receiverAverage;
        if (!(rgb[0] > 0.015 && rgb[0] > 1.25 * rgb[1] && rgb[1] > 1.25 * rgb[2] &&
            directColor->maxRgb <= 0.001f && dark->maxRgb <= 0.001f &&
            blocked->receiverAverage[0] < 0.8 * rgb[0])) {
            return RHITestResult::fail("Expected warm offscreen transport, source isolation and blocker occlusion: " +
                evidence.dump());
        }
        for (size_t channel = 0; channel < rgb.size(); ++channel) {
            if (std::abs(rgb[channel] - composite->receiverAverage[channel]) > 0.001) {
                return RHITestResult::fail("Deferred composite did not match the isolated indirect contribution: " +
                    evidence.dump());
            }
        }
        if (!(*sunOpen > 0.1f && *sunBlocked < 0.1f * *sunOpen)) {
            return RHITestResult::fail("The offscreen blocker failed to shadow direct Sun lighting on the receiver card: " +
                evidence.dump());
        }
        if (!(*pointOpen > 0.1f && *pointBlocked < 0.1f * *pointOpen &&
            *spotOnAxis > 0.1f && *spotAway == 0.0f)) {
            return RHITestResult::fail("Expected point shadows and spot cone attenuation on the receiver card: " +
                evidence.dump());
        }
        if (validation.failed()) {
            return RHITestResult::fail("Single-bounce Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass("Offscreen emissive lighting reached the opaque receiver and decreased behind its blocker.");
    }

private:
    static bool savePreview(render::RenderGraphPreviewRenderer& preview, render::RenderGraph& graph,
        const std::filesystem::path& path, std::string& log)
    {
        if (!preview.render(graph, kSingleBounceEdge, kSingleBounceEdge, "FinalBlit.color")) {
            log = preview.lastLog();
            return false;
        }
        return saveRgba8Png(path, reinterpret_cast<const uint8_t*>(preview.pixels().data()),
            preview.width(), preview.height(), log);
    }
};

METALLIC_REGISTER_RHI_TEST(LumenSingleBounceTest);

constexpr uint32_t kPersistentCardCapacity = (kAtlasEdge / kTileEdge) * (kAtlasEdge / kTileEdge);
constexpr uint32_t kPersistentResidentCards = 3 * kCardsPerBox;
constexpr uint32_t kRadiosityCardBudget = 3;
constexpr std::string_view kPersistentSurface = "PersistentSurface";
constexpr std::string_view kFullSurface = "FullSurface";
constexpr std::string_view kPersistentRadiosity = "PersistentRadiosity";
constexpr std::string_view kDenseRadiosity = "DenseRadiosity";
constexpr uint32_t kCardCaptured = 1u;
constexpr uint32_t kCardRelit = 2u;
constexpr uint32_t kCardLightingChanged = 4u;

constexpr std::array kSurfaceAtlases{
    std::pair{"albedo", 4u}, std::pair{"normal", 4u}, std::pair{"emissive", 8u},
    std::pair{"depth", 2u}, std::pair{"lighting", 8u}, std::pair{"directIrradiance", 16u}};
constexpr size_t kCardRecords = kSurfaceAtlases.size();
constexpr size_t kCardScene = kCardRecords + 1;
constexpr size_t kSurfaceUpdateStats = kCardScene + 1;
constexpr size_t kSurfaceUpdateFlags = kSurfaceUpdateStats + 1;
constexpr size_t kSurfaceStochasticHistory = kSurfaceUpdateFlags + 1;
constexpr size_t kSurfaceLighting = 4;
constexpr size_t kSurfaceDirectIrradiance = 5;
constexpr size_t kRadiosityUpdateStats = 2;
constexpr size_t kRadiosityCardState = 3;

using CardCapture = std::shared_ptr<const debug::DebugCapture>;

struct CardUpdateFrame {
    CardCapture surface, fullSurface, radiosity, denseRadiosity, gdf;
};

class CardUpdateInspector final : public render::IRenderDebugObserver {
public:
    bool detailedSnapshots() const override { return false; }
    void compiled(debug::DebugValue graph) override { runtime.compiled(std::move(graph)); }
    void beginExecution(render::Device& device, debug::DebugEvidenceStamp evidence,
        render::RenderSubsystemHost* subsystems) override
    {
        // Material edits can advance the debug generation just before this
        // boundary. Request the readback for that execution's generation.
        response = runtime.core().dispatch(request);
        runtime.beginExecution(device, std::move(evidence), subsystems);
    }
    void boundary(render::CommandBuffer& commands, std::string_view checkpoint, uint32_t passId,
        std::string_view pass, std::span<const render::DebugResourceBinding> resources,
        const debug::DebugValue& values) override
    {
        runtime.boundary(commands, checkpoint, passId, pass, resources, values);
    }
    void endExecution(bool success) override { runtime.endExecution(success); }

    render::RenderDebugRuntime runtime{{}, render::RenderDebugDetail::Resources};
    debug::DebugValue request, response;
};

debug::DebugValue cardAtlasCapture(std::string id)
{
    return {{"id", std::move(id)}, {"roi", {{"x", 0}, {"y", 0}, {"width", kAtlasEdge}, {"height", kAtlasEdge}}}};
}

debug::DebugValue cardBufferCapture(std::string id, uint32_t count)
{
    return {{"id", std::move(id)}, {"layout", "u32"}, {"count", count}};
}

class LumenProbeDispatchComparison : public RHITest {
protected:
    enum class Variant { ActiveProbes, SplitTracing, SplitDetail, CompactAtlas, CompactAtlasSaturated,
        SharedCacheAtlas, SharedCacheAtlasSaturated };

    LumenProbeDispatchComparison(const char* testName, Variant variant)
        : variant_(variant), candidatePass_(compactAtlas() ? "CompactGather" : splitTracing() ? "SplitGather" : "ActiveGather")
    {
        name = testName;
        type = RHITestType::Rendering;
    }

public:
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        scene::SceneDocument document;
        RenderGraph graph;
        std::string log;
        if (!loadSingleBounceFixture(context, document, graph, log)) { return RHITestResult::fail(log); }
        if (!prepareGraph(graph)) { return RHITestResult::fail("Could not wire both Gather dispatch paths"); }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 3.0f};
        camera.orthographic = true;
        camera.orthoHeight = 1.25f;
        camera.farPlane = 8.0f;
        if (splitTracing()) {
            // Frame the receiver, emitter and blocker together so valid history supplies screen hits.
            camera.eye = {1.1f, 0.72f, 3.0f};
            camera.center = {0.1f, 0.66f, 0.48f};
            camera.fovDegrees = 58.0f;
            camera.orthographic = false;
        }
        if (!view.setCamera(camera) || !view.setRenderResolution(kSingleBounceEdge, kSingleBounceEdge)) {
            return RHITestResult::fail("Invalid active-probe test camera");
        }
        bench::ValidationRecorder validation;
        CardUpdateInspector inspector;
        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        preview.bindRenderView(&view);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false, context.enableValidation, validation.sink())) {
            return RHITestResult::fail("Active-probe preview setup: " + preview.lastLog());
        }
        preview.setEnvironment({.enabled = false, .visible = false});
        if (!preview.setWorldEnvironment(environment::WorldEnvironment{})) {
            return RHITestResult::fail("Could not select an emissive-only world");
        }
        preview.setLighting(document.lighting());
        preview.setDebugObserver(&inspector);
        preview.setRecordingWorkerLimit(1);
        auto batches = debug::DebugValue::array({
            {{"pass", "Gather"}, {"resources", captureResources("Gather")}},
            {{"pass", candidatePass_}, {"resources", captureResources(candidatePass_)}},
        });
        if (sharedPlacement()) {
            batches.push_back({{"pass", "DenseCache"}, {"resources", captureCache("DenseCache")}});
            batches.push_back({{"pass", "CompactCache"}, {"resources", captureCache("CompactCache")}});
        }
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", std::move(batches)}}}};

        auto emptyCamera = camera;
        emptyCamera.eye[0] += 20.0f;
        emptyCamera.center[0] += 20.0f;
        auto shiftedCamera = camera;
        shiftedCamera.eye[0] += kCacheCellSize;
        shiftedCamera.center[0] += kCacheCellSize;
        constexpr size_t kInitial = 0;
        const size_t emptyFrame = splitTracing() ? 4 : 2;
        const size_t restoredFrame = emptyFrame + 1;
        RayHandoffCoverage coverage;
        for (size_t frame = kInitial; frame <= restoredFrame; ++frame) {
            const bool empty = frame == emptyFrame;
            const bool scroll = sharedPlacement() && frame == 3;
            if (scroll && !view.setCamera(shiftedCamera)) { return RHITestResult::fail("Could not scroll the cache clipmap"); }
            if (frame >= emptyFrame) {
                if (!view.setCamera(empty ? emptyCamera : camera)) { return RHITestResult::fail("Could not change camera"); }
                view.cameraCut();
            }
            if (!preview.render(graph, kSingleBounceEdge, kSingleBounceEdge, "Gather.indirectDiffuse", false)) {
                return RHITestResult::fail(preview.lastLog());
            }
            log = compareFrame(inspector, empty, frame > kInitial && frame < emptyFrame, scroll, coverage);
            if (!log.empty()) { return RHITestResult::fail("Frame " + std::to_string(frame) + ": " + log); }
        }
        if (splitTracing() && !coverage.mixedScreenAndGDF) {
            return RHITestResult::fail("Expected both accepted screen rays and compacted GDF rays with valid history");
        }
        if (splitDetail() && (!coverage.detailHit || !coverage.detailMiss)) {
            return RHITestResult::fail("Expected both accepted and rejected Mesh SDF rays");
        }
        if (compactAtlas() && (!coverage.adaptiveProbes || (saturatedAtlas() && !coverage.adaptiveOverflow))) {
            return RHITestResult::fail("Fixture did not exercise the requested adaptive admission and budget");
        }
        if (sharedPlacement() && (!coverage.cacheSampled || !coverage.cacheScrolled)) {
            return RHITestResult::fail("Fixture did not sample the shared cache and reuse cells as its clipmap scrolled");
        }
        if (comparesSharedInterpolation() && !coverage.signedEdgeTap) {
            return RHITestResult::fail("Fixture did not exercise a signed edge interpolation tap");
        }
        if (validation.failed()) {
            return RHITestResult::fail("Probe dispatch Vulkan validation: " + validation.snapshot().dump());
        }
        if (splitDetail()) {
            return RHITestResult::pass("Fused and split Detail matched across Screen, Mesh SDF and compacted GDF");
        }
        if (sharedPlacement()) {
            return RHITestResult::pass("Verified world cells from shared probes, cache sampling and scrolling reuse" +
                (comparesSharedInterpolation() ? "; equal-weight alternate taps: " + std::to_string(coverage.alternateAdaptiveTaps) : ""));
        }
        if (compactAtlas()) {
            return RHITestResult::pass("Verified packed probe membership, atlas addresses, ray dispatch and empty-frame recovery");
        }
        if (splitTracing()) {
            return RHITestResult::pass("Fused and split Gather matched with invalid history, mixed tracing and zero rays");
        }
        return RHITestResult::pass("Dense and active Gather matched through repeated frames and zero valid probes");
    }

private:
    struct RayHandoffCoverage {
        bool mixedScreenAndGDF = false;
        bool detailHit = false;
        bool detailMiss = false;
        bool adaptiveProbes = false;
        bool adaptiveOverflow = false;
        bool cacheSampled = false;
        bool cacheScrolled = false;
        bool signedEdgeTap = false;
        uint32_t alternateAdaptiveTaps = 0;
    };

    static constexpr uint32_t kTileAxis = render::builtin_pass::lumenScreenProbeTiles(kSingleBounceEdge);
    static constexpr uint32_t kSlotsPerTile = render::builtin_pass::kLumenScreenProbeSlotsPerTile;
    static constexpr uint32_t kTileCount = kTileAxis * kTileAxis;
    static constexpr uint32_t kAdaptivePerTile = kSlotsPerTile - 1;
    static constexpr uint32_t kProbeSlots = kTileCount * kSlotsPerTile;
    static constexpr uint32_t kRaysPerSlot = 8 * 8;
    static constexpr uint32_t kProbeRays = kProbeSlots * kRaysPerSlot;
    static constexpr uint32_t kSHAtlasEdge = kTileAxis * 3;
    static constexpr uint32_t kCacheGridResolution = 16;
    static constexpr uint32_t kCacheAtlasProbeAxis = 16;
    static constexpr uint32_t kCacheGridCells = kCacheGridResolution * kCacheGridResolution * kCacheGridResolution;
    static constexpr uint32_t kCacheSlots = kCacheAtlasProbeAxis * kCacheAtlasProbeAxis;
    static constexpr float kCacheWorldExtent = 4.0f;
    static constexpr float kCacheCellSize = 2.0f * kCacheWorldExtent / kCacheGridResolution;
    static constexpr std::array<uint32_t, 4> kReadbackROI{1, 1, 6, 6};
    static constexpr std::array<uint32_t, 4> kFullReadbackROI{0, 0, kTileAxis, kTileAxis};
    static constexpr size_t kReadbackStride = sizeof(render::LumenProbeTraceReadbackRecord);
    static constexpr std::array kBufferedResources{
        std::pair{"probePositions", 2 * kProbeSlots}, std::pair{"probeRadiance", 4 * kProbeRays},
        std::pair{"probeDistance", kProbeRays}, std::pair{"compositedProbeDistance", kProbeRays},
        std::pair{"filteredProbeRadiance", 4 * kProbeRays}};
    static constexpr std::array kTextures{
        std::pair{"probeSHAmbient", std::array{kSHAtlasEdge, kSHAtlasEdge, 4u}},
        std::pair{"probeSHDirectional", std::array{kSHAtlasEdge * 6, kSHAtlasEdge, 8u}},
        std::pair{"indirectDiffuse", std::array{kSingleBounceEdge, kSingleBounceEdge, 8u}},
        std::pair{"color", std::array{kSingleBounceEdge, kSingleBounceEdge, 16u}}};
    static constexpr size_t kTraceRecords = kBufferedResources.size() + kTextures.size();
    static constexpr size_t kWorkState = kTraceRecords + 1;
    static constexpr size_t kOrigins = kWorkState + 4;
    static constexpr size_t kAdaptiveCount = kOrigins + 1;

    bool splitTracing() const { return variant_ != Variant::ActiveProbes; }
    bool splitDetail() const { return variant_ == Variant::SplitDetail; }
    bool compactAtlas() const { return variant_ == Variant::CompactAtlas || saturatedAtlas() || sharedPlacement(); }
    bool saturatedAtlas() const { return variant_ == Variant::CompactAtlasSaturated || variant_ == Variant::SharedCacheAtlasSaturated; }
    bool sharedPlacement() const { return variant_ == Variant::SharedCacheAtlas || variant_ == Variant::SharedCacheAtlasSaturated; }
    bool comparesSharedInterpolation() const { return sharedPlacement() && !saturatedAtlas(); }
    uint32_t adaptiveBudget() const { return saturatedAtlas() ? 1u : kTileCount * kAdaptivePerTile; }
    uint32_t packedCapacity() const { return kTileCount + adaptiveBudget(); }
    uint32_t packedAtlasHeight() const { return (packedCapacity() + kTileAxis - 1u) / kTileAxis; }

    uint32_t readbackRayCount() const
    {
        const auto& roi = splitDetail() ? kFullReadbackROI : kReadbackROI;
        return roi[2] * roi[3] * kSlotsPerTile * kRaysPerSlot;
    }

    bool prepareGraph(render::RenderGraph& graph) const
    {
        using render::makeRenderGraphFieldName;
        const auto* gather = graph.findNode("Gather");
        if (!gather) { return false; }
        auto properties = gather->properties;
        properties["finalGather"] = true;
        properties["screenTraces"] = true;
        properties["irradianceFormat"] = "SH3";
        properties["tracingOctahedronResolution"] = 8;
        properties["probeTraceReadback"] = splitDetail() ? kFullReadbackROI : kReadbackROI;
        properties["activeProbeDispatch"] = splitTracing();
        if (splitTracing()) { properties["screenGDFContinuation"] = true; }
        if (compactAtlas()) { properties["splitProbeTracing"] = true; }
        if (sharedPlacement()) { properties["radianceCache"] = true; }
        if (comparesSharedInterpolation()) {
            properties["probeInterpolationReadback"] = {0, 0, kSingleBounceEdge, kSingleBounceEdge};
        }
        if (splitDetail()) {
            const auto* fields = graph.findNode("GlobalDistanceFieldPages");
            if (!fields || !graph.addEdge("VBuffer.depth", "Gather.detailDepth")) { return false; }
            properties["detailTracing"] = true;
            properties["detailDistanceFieldPaths"] = fields->properties.at("distanceFieldPaths");
        }
        if (!graph.setNodeProperties(gather->id, properties)) { return false; }
        properties["activeProbeDispatch"] = true;
        if (splitTracing()) { properties["splitProbeTracing"] = true; }
        if (compactAtlas()) {
            properties["compactProbeAtlas"] = true;
            properties["adaptiveProbeAllocationFraction"] = double(adaptiveBudget()) / kTileCount;
        }
        if (!graph.addNode("LumenScreenProbeGatherPass", candidatePass_, properties) ||
            !graph.markOutput(makeRenderGraphFieldName(candidatePass_, "indirectDiffuse")) ||
            !graph.addNode("LumenScreenTraceSetupPass", "ScreenTrace", {{"historySource", "deferred"}}) ||
            !graph.addEdge("VBuffer.depth", "ScreenTrace.depth") || !graph.addEdge("Deferred.color", "ScreenTrace.color")) {
            return false;
        }
        for (const std::string_view field : {"closestHZB", "previousDepth", "previousColor", "traceView"}) {
            if (!graph.addEdge(makeRenderGraphFieldName("ScreenTrace", field), makeRenderGraphFieldName("Gather", field))) {
                return false;
            }
        }
        const auto edges = graph.edges();
        for (const auto& edge : edges) {
            if (edge.dstPass == "Gather" &&
                !graph.addEdge(makeRenderGraphFieldName(edge.srcPass, edge.srcField),
                    makeRenderGraphFieldName(candidatePass_, edge.dstField))) {
                return false;
            }
        }
        return !sharedPlacement() || wireSharedCache(graph);
    }

    bool wireSharedCache(render::RenderGraph& graph) const
    {
        using render::makeRenderGraphFieldName;
        if (!graph.addNode("LumenScreenProbePlacementPass", "Placement",
                {{"adaptiveProbeAllocationFraction", double(adaptiveBudget()) / kTileCount}}) ||
            !graph.addEdge("Deferred.lumenPosition", "Placement.position") ||
            !graph.addEdge("Deferred.lumenNormal", "Placement.normal")) {
            return false;
        }
        for (const std::string_view field : {"probePositions", "probeOrigins", "probeAdaptiveCount",
                 "probeTileAdaptiveCounts", "probeTileAdaptiveIndices"}) {
            if (!graph.addEdge(makeRenderGraphFieldName("Placement", field), makeRenderGraphFieldName(candidatePass_, field))) {
                return false;
            }
        }
        const render::RenderGraphProperties cacheProperties{
            {"gridResolution", kCacheGridResolution}, {"clipmapCount", 1u}, {"probeResolution", 8u},
            {"atlasProbesPerAxis", kCacheAtlasProbeAxis}, {"traceBudget", kCacheSlots}, {"worldExtent", kCacheWorldExtent},
            {"maxTraceDistance", 5.0f}};
        auto compactProperties = cacheProperties;
        compactProperties["compactProbeAtlas"] = true;
        if (!graph.addNode("LumenRadianceCachePass", "DenseCache", cacheProperties) ||
            !graph.addNode("LumenRadianceCachePass", "CompactCache", compactProperties) ||
            !graph.addEdge("Deferred.lumenNormal", "DenseCache.normal") ||
            !graph.addEdge("DenseCache.placedProbes", "Gather.placedProbes") ||
            !graph.addEdge("Placement.probePositions", "CompactCache.probePositions") ||
            !graph.addEdge("Placement.probeAdaptiveCount", "CompactCache.probeAdaptiveCount")) {
            return false;
        }
        constexpr std::array<std::string_view, 11> inputs{"position", "pageTable", "pageAtlas", "coarseMip", "domain",
            "objectGrid", "objectGridScene", "cards", "cardScene", "cardDepth", "cardLighting"};
        const auto edges = graph.edges();
        for (const auto& edge : edges) {
            if (edge.dstPass == "Gather" && std::ranges::find(inputs, edge.dstField) != inputs.end()) {
                const auto source = makeRenderGraphFieldName(edge.srcPass, edge.srcField);
                if (!graph.addEdge(source, makeRenderGraphFieldName("DenseCache", edge.dstField)) ||
                    !graph.addEdge(source, makeRenderGraphFieldName("CompactCache", edge.dstField))) {
                    return false;
                }
            }
        }
        // In the parity case both Gather layouts sample the same physical WRC atlas.
        // DenseCache still executes and captures residency because it supplies legacy placement.
        const std::string_view baselineCache = comparesSharedInterpolation() ? "CompactCache" : "DenseCache";
        for (const std::string_view output : {"cacheIndirection", "cacheClipmaps", "cacheRadiance"}) {
            if (!graph.addEdge(makeRenderGraphFieldName(baselineCache, output), makeRenderGraphFieldName("Gather", output)) ||
                !graph.addEdge(makeRenderGraphFieldName("CompactCache", output), makeRenderGraphFieldName(candidatePass_, output))) {
                return false;
            }
        }
        return true;
    }

    static debug::DebugValue captureCache(std::string_view pass)
    {
        using render::makeRenderGraphFieldName;
        return debug::DebugValue::array({cardBufferCapture(makeRenderGraphFieldName(pass, "cacheIndirection"), kCacheGridCells),
            cardBufferCapture(makeRenderGraphFieldName(pass, "probeFrames"), 2u * kCacheSlots),
            cardBufferCapture(makeRenderGraphFieldName(pass, "cacheClipmaps"), 12u),
            cardBufferCapture(makeRenderGraphFieldName(pass, "previousClipmaps"), 12u),
            cardBufferCapture(makeRenderGraphFieldName(pass, "updateState"), 32u),
            {{"id", makeRenderGraphFieldName(pass, "position")}, {"roi", {{"x", 0}, {"y", 0},
                {"width", kSingleBounceEdge}, {"height", kSingleBounceEdge}}}}});
    }

    debug::DebugValue captureResources(std::string_view pass) const
    {
        using render::makeRenderGraphFieldName;
        auto resources = debug::DebugValue::array();
        const bool packed = compactAtlas() && pass == candidatePass_;
        for (const auto& [field, words] : kBufferedResources) {
            const uint32_t count = packed ? words / kProbeSlots * packedCapacity() : words;
            const auto name = sharedPlacement() && !packed && std::string_view(field) == "probePositions" ? "placedProbes" : field;
            resources.push_back(cardBufferCapture(makeRenderGraphFieldName(pass, name), count));
        }
        for (const auto& [field, layout] : kTextures) {
            const bool packedSH = packed && std::string_view(field).starts_with("probeSH");
            resources.push_back({{"id", makeRenderGraphFieldName(pass, field)},
                {"roi", {{"x", 0}, {"y", 0}, {"width", packedSH ? layout[0] / 3u : layout[0]},
                    {"height", packedSH ? packedAtlasHeight() : layout[1]}}}});
        }
        resources.push_back({{"id", makeRenderGraphFieldName(pass, "probeTraceReadback")},
            {"layout", render::kLumenProbeTraceReadbackLayout}, {"count", readbackRayCount()}});
        if (pass == candidatePass_) {
            resources.push_back(cardBufferCapture(makeRenderGraphFieldName(pass, "probeWorkState"), 2));
            resources.push_back(cardBufferCapture(makeRenderGraphFieldName(pass, "probeIndirectArgs"), 6));
            if (splitTracing()) {
                resources.push_back(cardBufferCapture(makeRenderGraphFieldName(pass, "probeRayWorkCount"), splitDetail() ? 2 : 1));
                resources.push_back(cardBufferCapture(makeRenderGraphFieldName(pass, "probeRayIndirectArgs"), splitDetail() ? 9 : 6));
            }
            if (packed) {
                resources.push_back(cardBufferCapture(makeRenderGraphFieldName(pass, "probeOrigins"), packedCapacity()));
                resources.push_back(cardBufferCapture(makeRenderGraphFieldName(pass, "probeAdaptiveCount"), 1));
                resources.push_back(cardBufferCapture(makeRenderGraphFieldName(pass, "probeTileAdaptiveCounts"), kTileCount));
                resources.push_back(cardBufferCapture(makeRenderGraphFieldName(pass, "probeTileAdaptiveIndices"),
                    kTileCount * kAdaptivePerTile));
            }
        }
        if (comparesSharedInterpolation()) {
            resources.push_back(cardBufferCapture(makeRenderGraphFieldName(pass, "probeInterpolationReadback"),
                8u * kSingleBounceEdge * kSingleBounceEdge));
        }
        return resources;
    }

    using DispatchArgs = std::array<uint32_t, 3>;

    struct Interpolation {
        std::array<uint32_t, 4> indices;
        std::array<float, 4> weights;
    };

    std::string compareRayDispatch(const std::vector<uint8_t>& rayCountBytes,
        const std::vector<uint8_t>& rayArgsBytes, uint32_t validRays, uint32_t gdfRays, uint32_t detailRays) const
    {
        constexpr uint32_t kCompactThreads = 256;
        constexpr uint32_t kTraceThreads = 64;
        const auto args = [](uint32_t rays, uint32_t groupSize) -> DispatchArgs {
            constexpr uint32_t kDispatchWidth = 1024;
            const uint32_t groupCount = (rays + groupSize - 1u) / groupSize;
            return {std::min(groupCount, kDispatchWidth), (groupCount + kDispatchWidth - 1u) / kDispatchWidth, 1u};
        };
        const size_t rayQueues = splitDetail() ? 2 : 1;
        if (rayCountBytes.size() != rayQueues * sizeof(uint32_t) || readSurfaceValue<uint32_t>(rayCountBytes, 0) != gdfRays ||
            (splitDetail() && readSurfaceValue<uint32_t>(rayCountBytes, 1) != detailRays)) {
            return "Compacted ray counts differ from the measured GDF or Mesh SDF work";
        }
        if (rayArgsBytes.size() != (1 + rayQueues) * sizeof(DispatchArgs) ||
            readSurfaceValue<DispatchArgs>(rayArgsBytes, 0) != args(validRays, kCompactThreads) ||
            readSurfaceValue<DispatchArgs>(rayArgsBytes, 1) != args(gdfRays, kTraceThreads) ||
            (splitDetail() && readSurfaceValue<DispatchArgs>(rayArgsBytes, 2) != args(detailRays, kTraceThreads))) {
            return "Indirect ray dispatches do not match the compacted ray counts";
        }
        return {};
    }

    std::string compareCacheCells(const debug::DebugCapture& dense, const debug::DebugCapture& compact,
        const std::vector<uint8_t>& positions, uint32_t admitted, bool scroll, RayHandoffCoverage& coverage) const
    {
        struct Clipmap {
            std::array<float, 4> cornerAndCellSize, traceSettings;
            std::array<uint32_t, 4> layout;
        };
        constexpr std::array<size_t, 6> sizes{kCacheGridCells * sizeof(uint32_t),
            kCacheSlots * 2 * sizeof(uint32_t), sizeof(Clipmap), sizeof(Clipmap), 32 * sizeof(uint32_t),
            size_t(kSingleBounceEdge) * kSingleBounceEdge * 4 * sizeof(float)};
        if (dense.artifacts.size() != sizes.size() || compact.artifacts.size() != sizes.size() ||
            dense.snapshot.evidence.execution != compact.snapshot.evidence.execution) {
            return "Missing same-frame WRC evidence";
        }
        for (size_t index = 0; index < sizes.size(); ++index) {
            if (dense.artifacts[index].bytes.size() != sizes[index] || compact.artifacts[index].bytes.size() != sizes[index]) {
                return "Unexpected WRC capture size";
            }
        }
        constexpr uint32_t invalid = std::numeric_limits<uint32_t>::max();
        const auto clipmap = readSurfaceValue<Clipmap>(compact.artifacts[2].bytes, 0);
        if (clipmap.cornerAndCellSize[3] != kCacheCellSize || clipmap.layout[0] != kCacheGridResolution || clipmap.layout[1] != 1u) {
            return "Unexpected WRC clipmap layout";
        }
        std::array<bool, kCacheGridCells> expected{};
        for (uint32_t index = 0; index < kTileCount + admitted; ++index) {
            const auto pixel = readSurfaceValue<std::array<uint32_t, 2>>(positions, index);
            if (pixel[0] == invalid) { continue; }
            if (pixel[0] >= kSingleBounceEdge || pixel[1] >= kSingleBounceEdge) { return "Invalid shared probe pixel"; }
            const auto receiver = readSurfaceValue<std::array<float, 4>>(compact.artifacts[5].bytes,
                pixel[1] * kSingleBounceEdge + pixel[0]);
            if (!(receiver[3] > 0.0f)) { return "Shared probe does not address a receiver"; }
            std::array<int32_t, 3> corner{};
            bool inside = true;
            for (size_t axis = 0; axis < corner.size(); ++axis) {
                const float coord = (receiver[axis] - clipmap.cornerAndCellSize[axis]) / kCacheCellSize - 0.5f;
                inside &= 0.0f < coord && coord < float(kCacheGridResolution - 1u);
                corner[axis] = int32_t(std::floor(coord));
            }
            if (!inside) { continue; }
            for (uint32_t offset = 0; offset < 8u; ++offset) {
                const uint32_t x = uint32_t(corner[0]) + (offset >> 2u);
                const uint32_t y = uint32_t(corner[1]) + ((offset >> 1u) & 1u);
                const uint32_t z = uint32_t(corner[2]) + (offset & 1u);
                expected[x + (y + z * kCacheGridResolution) * kCacheGridResolution] = true;
            }
        }
        const uint32_t marked = uint32_t(std::ranges::count(expected, true));
        const auto& counters = compact.artifacts[4].bytes;
        constexpr size_t kMarked = 24, kReused = 25, kOverflow = 28;
        if (readSurfaceValue<uint32_t>(counters, kMarked) != marked || readSurfaceValue<uint32_t>(counters, kOverflow) != 0u) {
            return "WRC requests do not match the marked cells from the shared positions";
        }
        std::array<bool, kCacheSlots> usedSlots{};
        std::array<uint32_t, kCacheGridCells> lastUsed{};
        uint32_t latestUse = 0;
        for (uint32_t cell = 0; cell < kCacheGridCells; ++cell) {
            const uint32_t slot = readSurfaceValue<uint32_t>(compact.artifacts[0].bytes, cell);
            const uint32_t denseSlot = readSurfaceValue<uint32_t>(dense.artifacts[0].bytes, cell);
            if (!saturatedAtlas() && (slot == invalid) != (denseSlot == invalid)) {
                return "Unsaturated shared WRC changed the resident world-cell set";
            }
            if (slot == invalid) { continue; }
            if (slot >= kCacheSlots || usedSlots[slot]) { return "Invalid or aliased resident WRC slot"; }
            usedSlots[slot] = true;
            lastUsed[cell] = readSurfaceValue<uint32_t>(compact.artifacts[1].bytes, slot * 2u + 1u);
            latestUse = std::max(latestUse, lastUsed[cell]);
        }
        // A retained cell may still be resident without having been requested this frame.
        // Last-use stamps identify exactly the current request set whenever it is nonempty.
        if (marked != 0u) {
            for (size_t cell = 0; cell < expected.size(); ++cell) {
                if ((latestUse != 0u && lastUsed[cell] == latestUse) != expected[cell]) {
                    return "WRC marked the wrong world cell " + std::to_string(cell);
                }
            }
        }
        if (scroll) {
            const auto previous = readSurfaceValue<Clipmap>(compact.artifacts[3].bytes, 0);
            coverage.cacheScrolled |= clipmap.cornerAndCellSize[0] - previous.cornerAndCellSize[0] == kCacheCellSize &&
                readSurfaceValue<uint32_t>(counters, kReused) != 0u;
        }
        return {};
    }

    std::string compareCompactAtlas(const debug::DebugCapture& baselineCapture, const debug::DebugCapture& candidateCapture,
        bool empty, bool historyExpected, RayHandoffCoverage& coverage) const
    {
        const auto& baseline = baselineCapture.artifacts;
        const auto& candidate = candidateCapture.artifacts;
        const auto& positions = candidate[0].bytes;
        const auto& origins = candidate[kOrigins].bytes;
        const auto& adaptiveCounter = candidate[kAdaptiveCount].bytes;
        const auto& counts = candidate[kOrigins + 2].bytes;
        const auto& indices = candidate[kOrigins + 3].bytes;
        if (origins.size() != packedCapacity() * sizeof(uint32_t) || adaptiveCounter.size() != sizeof(uint32_t) ||
            counts.size() != kTileCount * sizeof(uint32_t) || indices.size() != kTileCount * kAdaptivePerTile * sizeof(uint32_t)) {
            return "Unexpected packed placement buffer size";
        }
        for (size_t i = 0; i < kBufferedResources.size(); ++i) {
            const auto words = kBufferedResources[i].second;
            if (baseline[i].bytes.size() != words * sizeof(uint32_t) ||
                candidate[i].bytes.size() != words / kProbeSlots * packedCapacity() * sizeof(uint32_t)) {
                return "Unexpected probe buffer size for " + std::string(kBufferedResources[i].first);
            }
        }
        for (size_t i = 0; i < 2; ++i) {
            const auto& [field, layout] = kTextures[i];
            if (baseline[kBufferedResources.size() + i].bytes.size() != size_t(layout[0]) * layout[1] * layout[2] ||
                candidate[kBufferedResources.size() + i].bytes.size() != size_t(layout[0] / 3u) * packedAtlasHeight() * layout[2]) {
                return "Unexpected packed irradiance atlas size for " + std::string(field);
            }
        }

        using Pixel = std::array<uint32_t, 2>;
        constexpr uint32_t invalid = std::numeric_limits<uint32_t>::max();
        uint32_t expectedAdaptive = 0;
        for (uint32_t tile = 0; tile < kTileCount; ++tile) {
            for (uint32_t slot = 1; slot < kSlotsPerTile; ++slot) {
                expectedAdaptive += readSurfaceValue<Pixel>(baseline[0].bytes, tile * kSlotsPerTile + slot)[0] != invalid;
            }
        }
        const uint32_t requested = readSurfaceValue<uint32_t>(adaptiveCounter, 0);
        const uint32_t admitted = std::min(requested, adaptiveBudget());
        if (requested != expectedAdaptive) {
            return "Packed placement requested " + std::to_string(requested) + " adaptive probes against " +
                std::to_string(expectedAdaptive) + " in fixed slots";
        }
        coverage.adaptiveProbes |= admitted != 0u;
        coverage.adaptiveOverflow |= requested > admitted;

        std::array<bool, kProbeSlots> mapped{};
        std::array<bool, kProbeSlots> validOrigin{};
        uint32_t active = 0;
        uint32_t screenHits = 0;
        // Dropping probes may remove world-cache coverage at retained receivers.
        const bool compareLighting = !sharedPlacement() || !saturatedAtlas();
        for (uint32_t packed = 0; packed < kTileCount + admitted; ++packed) {
            const uint32_t origin = readSurfaceValue<uint32_t>(origins, packed);
            if (origin >= kProbeSlots || mapped[origin] ||
                (packed < kTileCount ? origin != packed * kSlotsPerTile : origin % kSlotsPerTile == 0u)) {
                return "Packed probe origin is duplicated or outside its uniform/adaptive range";
            }
            mapped[origin] = true;
            const auto pixel = readSurfaceValue<Pixel>(positions, packed);
            if (pixel != readSurfaceValue<Pixel>(baseline[0].bytes, origin) ||
                (packed >= kTileCount && pixel[0] == invalid)) {
                return "Probe receiver differs after remapping packed probe " + std::to_string(packed);
            }
            if (pixel[0] == invalid) { continue; }
            validOrigin[origin] = true;
            ++active;
            for (uint32_t lane = 0; lane < kRaysPerSlot; ++lane) {
                const auto radiance = readSurfaceValue<std::array<float, 4>>(candidate[1].bytes, packed * kRaysPerSlot + lane);
                screenHits += radiance[3] == 5.0f;
                coverage.cacheSampled |= radiance[3] == 6.0f;
            }
            if (!compareLighting) { continue; }
            for (size_t i = 1; i < kBufferedResources.size(); ++i) {
                const size_t stride = kBufferedResources[i].second / kProbeSlots * sizeof(uint32_t);
                if (std::memcmp(baseline[i].bytes.data() + origin * stride, candidate[i].bytes.data() + packed * stride, stride) != 0) {
                    return "Remapped probe differs in " + std::string(kBufferedResources[i].first) +
                        " at origin " + std::to_string(origin);
                }
            }
            const uint32_t tile = origin / kSlotsPerTile;
            const uint32_t slot = origin % kSlotsPerTile;
            const uint32_t oldX = (tile % kTileAxis) * 3u + slot % 3u;
            const uint32_t oldY = (tile / kTileAxis) * 3u + slot / 3u;
            for (size_t i = 0; i < 2; ++i) {
                const auto& [field, layout] = kTextures[i];
                const auto& oldData = baseline[kBufferedResources.size() + i].bytes;
                const auto& newData = candidate[kBufferedResources.size() + i].bytes;
                const uint32_t planes = layout[0] / kSHAtlasEdge;
                for (uint32_t plane = 0; plane < planes; ++plane) {
                    const uint32_t oldOffset = oldY * layout[0] + plane * kSHAtlasEdge + oldX;
                    const uint32_t newOffset = (packed / kTileAxis) * (layout[0] / 3u) + plane * kTileAxis + packed % kTileAxis;
                    if (std::memcmp(oldData.data() + oldOffset * layout[2], newData.data() + newOffset * layout[2], layout[2]) != 0) {
                        return "Remapped probe differs in " + std::string(field) + " at origin " + std::to_string(origin);
                    }
                }
            }
        }

        std::array<bool, kProbeSlots> listed{};
        uint32_t listedCount = 0;
        for (uint32_t tile = 0; tile < kTileCount; ++tile) {
            const uint32_t count = readSurfaceValue<uint32_t>(counts, tile);
            if (count > kAdaptivePerTile) { return "Tile has too many adaptive probe indices"; }
            for (uint32_t index = 0; index < count; ++index) {
                const uint32_t ordinal = readSurfaceValue<uint32_t>(indices, tile * kAdaptivePerTile + index);
                if (ordinal >= admitted || listed[ordinal]) { return "Tile references an invalid or duplicate adaptive probe"; }
                if (readSurfaceValue<uint32_t>(origins, kTileCount + ordinal) / kSlotsPerTile != tile) {
                    return "Adaptive probe is listed under the wrong tile";
                }
                listed[ordinal] = true;
                ++listedCount;
            }
        }
        if (listedCount != admitted || (empty ? active != 0u : active == 0u)) {
            return "Packed probe count does not match the active tile lists";
        }

        std::vector<bool> alternateTaps;
        if (comparesSharedInterpolation()) {
            if (auto log = compareInterpolation(baseline.back(), candidate.back(), validOrigin, alternateTaps, coverage); !log.empty()) {
                return log;
            }
        }
        for (size_t i = 2; i < kTextures.size(); ++i) {
            const auto& [field, layout] = kTextures[i];
            const auto& oldData = baseline[kBufferedResources.size() + i].bytes;
            const auto& newData = candidate[kBufferedResources.size() + i].bytes;
            const size_t bytes = size_t(layout[0]) * layout[1] * layout[2];
            if (oldData.size() != bytes || newData.size() != bytes) { return "Invalid integration capture size"; }
            if (saturatedAtlas() && !empty) { continue; }
            if (alternateTaps.empty() || empty) {
                if (oldData != newData) { return "Packed integration differs in " + std::string(field); }
                continue;
            }
            for (size_t pixel = 0; pixel < alternateTaps.size(); ++pixel) {
                const auto* first = oldData.data() + pixel * layout[2];
                const auto* second = newData.data() + pixel * layout[2];
                const size_t alphaBytes = layout[2] / 4u;
                if ((!alternateTaps[pixel] && std::memcmp(first, second, layout[2]) != 0) ||
                    std::memcmp(first + 3u * alphaBytes, second + 3u * alphaBytes, alphaBytes) != 0) {
                    const auto describe = [&](const auto& data, const auto& readback) {
                        std::array<float, 4> rgba;
                        if (alphaBytes == sizeof(float)) {
                            rgba = readSurfaceValue<std::array<float, 4>>(data, pixel);
                        } else {
                            const auto packed = readSurfaceValue<std::array<uint16_t, 4>>(data, pixel);
                            std::ranges::transform(packed, rgba.begin(), halfToFloat);
                        }
                        const auto taps = readSurfaceValue<Interpolation>(readback.bytes, pixel);
                        return std::format("RGBA [{:.9g}, {:.9g}, {:.9g}, {:.9g}] taps [{}, {}, {}, {}] weights [{:.9g}, {:.9g}, {:.9g}, {:.9g}]",
                            rgba[0], rgba[1], rgba[2], rgba[3], taps.indices[0], taps.indices[1], taps.indices[2], taps.indices[3],
                            taps.weights[0], taps.weights[1], taps.weights[2], taps.weights[3]);
                    };
                    return std::format("Packed integration differs in {} at pixel {} with alternate taps {}. Dense {}. Compact {}.",
                        field, pixel, bool(alternateTaps[pixel]), describe(oldData, baseline.back()), describe(newData, candidate.back()));
                }
            }
        }

        using Record = render::LumenProbeTraceReadbackRecord;
        constexpr Record invalidRecord{-1.0f, -1.0f, -1.0f, -1.0f, {}, -1.0f, invalid, invalid, 0u, 0u};
        const auto& beforeTrace = baseline[kTraceRecords].bytes;
        const auto& afterTrace = candidate[kTraceRecords].bytes;
        if (beforeTrace.size() != readbackRayCount() * sizeof(Record) || beforeTrace.size() != afterTrace.size()) {
            return "Unexpected packed trace ROI size";
        }
        for (uint32_t y = 0; y < kReadbackROI[3]; ++y) {
            for (uint32_t x = 0; x < kReadbackROI[2]; ++x) {
                const uint32_t originTile = (kReadbackROI[1] + y) * kTileAxis + kReadbackROI[0] + x;
                const uint32_t localTile = y * kReadbackROI[2] + x;
                for (uint32_t slot = 0; slot < kSlotsPerTile; ++slot) {
                    const bool valid = validOrigin[originTile * kSlotsPerTile + slot];
                    for (uint32_t lane = 0; lane < kRaysPerSlot; ++lane) {
                        const size_t address = (localTile * kSlotsPerTile + slot) * kRaysPerSlot + lane;
                        const auto actual = readSurfaceValue<Record>(afterTrace, address);
                        const auto expected = valid ? readSurfaceValue<Record>(beforeTrace, address) : invalidRecord;
                        if (!compareLighting && valid) {
                            constexpr uint32_t kReceiver = 1u << 0u, kScreen = 1u << 2u, kGDF = 1u << 5u;
                            constexpr uint32_t kCovered = 1u << 6u, kSampled = 1u << 7u;
                            if ((actual.flags & kReceiver) == 0u || ((actual.flags & kScreen) == 0u) == ((actual.flags & kGDF) == 0u) ||
                                ((actual.flags & kSampled) != 0u && (actual.flags & (kCovered | kGDF)) != (kCovered | kGDF))) {
                                return "Invalid packed cache trace handoff";
                            }
                        } else if (std::memcmp(&actual, &expected, sizeof(Record)) != 0) {
                            return "Packed trace ROI differs at logical ray " + std::to_string(address);
                        }
                    }
                }
            }
        }

        using ProbeCounts = std::array<uint32_t, 2>;
        const ProbeCounts workCount{active, 0u};
        const auto& state = candidate[kWorkState].bytes;
        const auto& args = candidate[kWorkState + 1].bytes;
        if (state.size() != sizeof(ProbeCounts) || readSurfaceValue<ProbeCounts>(state, 0) != workCount ||
            args.size() != 2u * sizeof(DispatchArgs) ||
            readSurfaceValue<DispatchArgs>(args, 0) != DispatchArgs{active, active != 0u ? 1u : 0u, 1u} ||
            readSurfaceValue<DispatchArgs>(args, 1) != DispatchArgs{0u, 0u, 1u}) {
            return "Packed probe dispatch did not match its active count and empty inactive list";
        }
        if (!historyExpected && screenHits != 0u) { return "Packed screen rays hit without valid history"; }
        const uint32_t validRays = active * kRaysPerSlot;
        const uint32_t gdfRays = validRays - screenHits;
        coverage.mixedScreenAndGDF |= historyExpected && screenHits != 0u && gdfRays != 0u;
        return compareRayDispatch(candidate[kWorkState + 2].bytes, candidate[kWorkState + 3].bytes, validRays, gdfRays, 0u);
    }

    static std::string compareInterpolation(const debug::DebugArtifact& dense, const debug::DebugArtifact& compact,
        const std::array<bool, kProbeSlots>& valid, std::vector<bool>& alternateTaps, RayHandoffCoverage& coverage)
    {
        constexpr size_t pixelCount = size_t(kSingleBounceEdge) * kSingleBounceEdge;
        if (dense.bytes.size() != pixelCount * sizeof(Interpolation) || compact.bytes.size() != dense.bytes.size()) {
            return "Invalid probe interpolation capture size";
        }
        alternateTaps.resize(pixelCount);
        for (size_t pixel = 0; pixel < pixelCount; ++pixel) {
            const auto first = readSurfaceValue<Interpolation>(dense.bytes, pixel);
            const auto second = readSurfaceValue<Interpolation>(compact.bytes, pixel);
            if (first.weights != second.weights) {
                return "Probe interpolation weights differ at pixel " + std::to_string(pixel);
            }
            for (size_t tap = 0; tap < first.indices.size(); ++tap) {
                const uint32_t a = first.indices[tap];
                const uint32_t b = second.indices[tap];
                const float weight = first.weights[tap];
                coverage.signedEdgeTap |= weight < 0.0f;
                if (weight == 0.0f || a == b) { continue; }
                // Both layouts keep the first maximum score. The atomic tile list can
                // choose a different admitted adaptive probe when two scores tie.
                if (weight < 0.0f || a >= kProbeSlots || b >= kProbeSlots || !valid[a] || !valid[b] ||
                    a / kSlotsPerTile != b / kSlotsPerTile || a % kSlotsPerTile == 0u || b % kSlotsPerTile == 0u) {
                    return "Equal-weight interpolation selected unrelated probes at pixel " + std::to_string(pixel);
                }
                alternateTaps[pixel] = true;
                ++coverage.alternateAdaptiveTaps;
            }
        }
        return {};
    }

    std::string compareFrame(CardUpdateInspector& inspector, bool empty, bool historyExpected, bool scroll,
        RayHandoffCoverage& coverage) const
    {
        inspector.runtime.poll();
        if (inspector.response.value("status", "") != "ok") { return inspector.response.dump(); }
        auto& core = inspector.runtime.core();
        const auto& jobs = inspector.response.at("result").at("jobs");
        std::array<CardCapture, 4> captures;
        const size_t captureCount = sharedPlacement() ? 4u : 2u;
        for (size_t index = 0; index < captureCount; ++index) {
            const auto id = jobs.at(index).at("job").get<std::string>();
            captures[index] = core.completedCapture(id);
            if (!captures[index]) { return core.dispatch({{"method", "jobs.get"}, {"params", {{"job", id}}}}).dump(); }
            const size_t modeResources = index == 1 ? (compactAtlas() ? 8 : splitTracing() ? 4 : 2) : 0;
            if (index < 2 && captures[index]->artifacts.size() != kTraceRecords + 1u + modeResources + comparesSharedInterpolation()) {
                return "Unexpected Gather artifact count";
            }
        }
        const auto& baseline = captures[0]->artifacts;
        const auto& candidate = captures[1]->artifacts;
        if (compactAtlas()) {
            auto log = compareCompactAtlas(*captures[0], *captures[1], empty, historyExpected, coverage);
            if (!log.empty() || !sharedPlacement()) { return log; }
            const uint32_t admitted = std::min(readSurfaceValue<uint32_t>(candidate[kAdaptiveCount].bytes, 0), adaptiveBudget());
            return compareCacheCells(*captures[2], *captures[3], candidate[0].bytes, admitted, scroll, coverage);
        }
        const auto compare = [&](size_t index, std::string_view field, size_t expectedBytes) -> std::string {
            if (baseline[index].bytes.size() != expectedBytes || candidate[index].bytes.size() != expectedBytes) {
                return "Unexpected readback size for " + std::string(field);
            }
            const auto mismatch = std::mismatch(baseline[index].bytes.begin(), baseline[index].bytes.end(),
                candidate[index].bytes.begin());
            if (mismatch.first != baseline[index].bytes.end()) {
                if (splitDetail() && field == "probeTraceReadback") {
                    using Record = render::LumenProbeTraceReadbackRecord;
                    // A UAV handoff rounds before the next kernel starts. The Cornell oracle
                    // uses the same tolerance for the two arithmetic endpoints.
                    constexpr float endpointTolerance = 1.0e-6f;
                    for (size_t ray = 0; ray < expectedBytes / sizeof(Record); ++ray) {
                        auto first = readSurfaceValue<Record>(baseline[index].bytes, ray);
                        const auto second = readSurfaceValue<Record>(candidate[index].bytes, ray);
                        if (!(std::abs(first.detailEnd - second.detailEnd) <= endpointTolerance &&
                                std::abs(first.gdfMin - second.gdfMin) <= endpointTolerance)) {
                            return "Detail handoff distance differs at ray " + std::to_string(ray);
                        }
                        first.detailEnd = second.detailEnd;
                        first.gdfMin = second.gdfMin;
                        if (std::memcmp(&first, &second, sizeof(Record)) != 0) {
                            return "Detail trace readback differs at ray " + std::to_string(ray);
                        }
                    }
                    return {};
                }
                return "Gather outputs differ in " + std::string(field) + " at byte " +
                    std::to_string(mismatch.first - baseline[index].bytes.begin());
            }
            return {};
        };
        size_t index = 0;
        for (const auto& [field, words] : kBufferedResources) {
            if (auto error = compare(index++, field, words * sizeof(uint32_t)); !error.empty()) { return error; }
        }
        for (const auto& [field, layout] : kTextures) {
            if (auto error = compare(index++, field, layout[0] * layout[1] * layout[2]); !error.empty()) { return error; }
        }
        const auto& traceReadback = candidate[index].bytes;
        if (auto error = compare(index++, "probeTraceReadback", readbackRayCount() * kReadbackStride); !error.empty()) { return error; }

        uint32_t valid = 0;
        uint32_t acceptedScreenRays = 0;
        constexpr float kScreenHit = 5.0f; // LumenScreenProbeGather.slang probeRadiance.w.
        for (uint32_t probe = 0; probe < kProbeSlots; ++probe) {
            const auto pixel = readSurfaceValue<std::array<uint32_t, 2>>(candidate[0].bytes, probe);
            const bool validProbe = pixel[0] != std::numeric_limits<uint32_t>::max();
            valid += validProbe;
            if (validProbe && !splitTracing()) { continue; }
            for (uint32_t ray = probe * kRaysPerSlot; ray < (probe + 1) * kRaysPerSlot; ++ray) {
                const auto radiance = readSurfaceValue<std::array<float, 4>>(candidate[1].bytes, ray);
                if (validProbe) {
                    acceptedScreenRays += radiance[3] == kScreenHit;
                } else if (radiance != std::array<float, 4>{} ||
                    readSurfaceValue<float>(candidate[2].bytes, ray) != -1.0f ||
                    readSurfaceValue<float>(candidate[3].bytes, ray) != -1.0f ||
                    readSurfaceValue<std::array<float, 4>>(candidate[4].bytes, ray) != std::array<float, 4>{}) {
                    return "Invalid probe did not retain its radiance and distance sentinels";
                }
            }
        }
        if ((empty && valid != 0) || (!empty && (valid == 0 || valid == kProbeSlots))) {
            return "Unexpected number of valid probe slots: " + std::to_string(valid);
        }
        using ProbeCounts = std::array<uint32_t, 2>;
        const ProbeCounts expectedCounts{valid, kProbeSlots - valid};
        const auto& counts = candidate[index++].bytes;
        const auto& args = candidate[index++].bytes;
        if (counts.size() != sizeof(ProbeCounts) || args.size() != 2 * sizeof(DispatchArgs) ||
            readSurfaceValue<ProbeCounts>(counts, 0) != expectedCounts) {
            return "Compaction counts do not match the placed probes";
        }
        for (size_t mode = 0; mode < expectedCounts.size(); ++mode) {
            const auto dispatch = readSurfaceValue<DispatchArgs>(args, mode);
            if (dispatch[0] * dispatch[1] != expectedCounts[mode] || dispatch[2] != 1u) {
                return "Indirect dispatch does not match the compacted probe count";
            }
        }
        if (splitTracing()) {
            if (!historyExpected && acceptedScreenRays != 0u) { return "Screen rays hit without valid history"; }
            constexpr uint32_t kReceiverValid = 1u << 0u;
            constexpr uint32_t kScreenInvoked = 1u << 1u;
            constexpr uint32_t kScreenAccepted = 1u << 2u;
            constexpr uint32_t kDetailInvoked = 1u << 3u;
            constexpr uint32_t kDetailAccepted = 1u << 4u;
            constexpr uint32_t kGDFInvoked = 1u << 5u;
            uint32_t detailRays = 0;
            uint32_t acceptedDetailRays = 0;
            for (size_t ray = 0; ray < readbackRayCount(); ++ray) {
                const auto record = readSurfaceValue<render::LumenProbeTraceReadbackRecord>(traceReadback, ray);
                if ((record.flags & kReceiverValid) == 0u) { continue; }
                const bool screenAccepted = (record.flags & kScreenAccepted) != 0u;
                const bool detailInvoked = (record.flags & kDetailInvoked) != 0u;
                const bool detailAccepted = (record.flags & kDetailAccepted) != 0u;
                const bool gdfInvoked = (record.flags & kGDFInvoked) != 0u;
                if ((record.flags & kScreenInvoked) == 0u || int(screenAccepted) + int(detailAccepted) + int(gdfInvoked) != 1 ||
                    (detailAccepted && !detailInvoked) || (detailInvoked && screenAccepted)) {
                    return "A valid ROI ray must be completed by exactly one of Screen, Mesh SDF or GDF";
                }
                if (gdfInvoked) {
                    float end = record.screenEnd;
                    if (detailInvoked) {
                        const uint32_t encoded = std::bit_cast<uint32_t>(record.detailEnd * 100.0f) & 0x7ffffffcu;
                        end = std::bit_cast<float>(encoded) * 0.01f;
                    }
                    const float expected = std::max(0.0001f, end - 0.1f); // Minimum trace distance and twice the surface bias, in meters.
                    if (std::abs(record.gdfMin - expected) > 0.000001f) {
                        return "GDF start did not continue from the preceding trace endpoint";
                    }
                }
                detailRays += detailInvoked;
                acceptedDetailRays += detailAccepted;
            }
            const uint32_t validRays = valid * kRaysPerSlot;
            const uint32_t gdfRays = validRays - acceptedScreenRays - acceptedDetailRays;
            coverage.mixedScreenAndGDF |= historyExpected && acceptedScreenRays != 0u && gdfRays != 0u;
            coverage.detailHit |= acceptedDetailRays != 0u;
            coverage.detailMiss |= detailRays > acceptedDetailRays;
            return compareRayDispatch(candidate[index].bytes, candidate[index + 1].bytes, validRays, gdfRays, detailRays);
        }
        return {};
    }

    Variant variant_;
    const char* candidatePass_;
};

class LumenActiveProbeDispatchTest final : public LumenProbeDispatchComparison {
public:
    LumenActiveProbeDispatchTest() : LumenProbeDispatchComparison("lumen_active_probe_dispatch", Variant::ActiveProbes) {}
};

class LumenSplitProbeTracingTest final : public LumenProbeDispatchComparison {
public:
    LumenSplitProbeTracingTest() : LumenProbeDispatchComparison("lumen_split_probe_tracing", Variant::SplitTracing) {}
};

class LumenSplitDetailTracingTest final : public LumenProbeDispatchComparison {
public:
    LumenSplitDetailTracingTest() : LumenProbeDispatchComparison("lumen_split_detail_tracing", Variant::SplitDetail) {}
};

class LumenCompactProbeAtlasTest final : public LumenProbeDispatchComparison {
public:
    LumenCompactProbeAtlasTest() : LumenProbeDispatchComparison("lumen_compact_probe_atlas", Variant::CompactAtlas) {}
};

class LumenCompactProbeAtlasSaturationTest final : public LumenProbeDispatchComparison {
public:
    LumenCompactProbeAtlasSaturationTest()
        : LumenProbeDispatchComparison("lumen_compact_probe_atlas_saturation", Variant::CompactAtlasSaturated) {}
};

class LumenSharedCachePlacementTest final : public LumenProbeDispatchComparison {
public:
    LumenSharedCachePlacementTest()
        : LumenProbeDispatchComparison("lumen_shared_cache_placement", Variant::SharedCacheAtlas) {}
};

class LumenSharedCachePlacementSaturationTest final : public LumenProbeDispatchComparison {
public:
    LumenSharedCachePlacementSaturationTest()
        : LumenProbeDispatchComparison("lumen_shared_cache_placement_saturation", Variant::SharedCacheAtlasSaturated) {}
};

METALLIC_REGISTER_RHI_TEST(LumenActiveProbeDispatchTest);
METALLIC_REGISTER_RHI_TEST(LumenSplitProbeTracingTest);
METALLIC_REGISTER_RHI_TEST(LumenSplitDetailTracingTest);
METALLIC_REGISTER_RHI_TEST(LumenCompactProbeAtlasTest);
METALLIC_REGISTER_RHI_TEST(LumenCompactProbeAtlasSaturationTest);
METALLIC_REGISTER_RHI_TEST(LumenSharedCachePlacementTest);
METALLIC_REGISTER_RHI_TEST(LumenSharedCachePlacementSaturationTest);

class LumenWRCSunRefreshTest : public RHITest {
public:
    LumenWRCSunRefreshTest() : LumenWRCSunRefreshTest("lumen_wrc_sun_refresh", false) {}

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        scene::SceneDocument document;
        RenderGraph graph;
        std::string log;
        if (!loadSingleBounceFixture(context, document, graph, log)) { return RHITestResult::fail(log); }
        if (!prepareGraph(graph, progressive_)) { return RHITestResult::fail("Could not wire the compact WRC refresh fixture"); }

        RenderView view;
        ViewCamera camera;
        camera.eye = {1.1f, 0.72f, 3.0f};
        camera.center = {0.1f, 0.66f, 0.48f};
        camera.fovDegrees = 58.0f;
        camera.farPlane = 8.0f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kSingleBounceEdge, kSingleBounceEdge)) {
            return RHITestResult::fail("Invalid WRC refresh camera");
        }

        bench::ValidationRecorder validation;
        CardUpdateInspector inspector;
        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        preview.bindRenderView(&view);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false, context.enableValidation, validation.sink())) {
            return RHITestResult::fail("WRC refresh preview setup: " + preview.lastLog());
        }
        preview.setEnvironment({.enabled = false, .visible = false});
        preview.setDebugObserver(&inspector);
        preview.setRecordingWorkerLimit(1);
        auto cacheResources = debug::DebugValue::array({
            cardBufferCapture("RadianceCache.updateState", 32),
            cardBufferCapture("RadianceCache.cacheIndirection", kGridCells)});
        if (progressive_) {
            cacheResources.push_back(cardBufferCapture("RadianceCache.allocatedProbeData", 2u * kAtlasSlots));
            cacheResources.push_back(cardBufferCapture("RadianceCache.probeFrames", 2u * kAtlasSlots));
            cacheResources.push_back(cardBufferCapture("RadianceCache.directionHistory", kAtlasSlots * kDirectionsPerProbe));
        }
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "RadianceCache"}, {"resources", std::move(cacheResources)}},
            {{"pass", "GlobalDistanceFieldPages"}, {"resources", debug::DebugValue::array({
                cardBufferCapture("GlobalDistanceFieldPages.updateStatistics", 4)})}},
        })}}}};

        environment::WorldEnvironment world;
        world.source = environment::EnvironmentSource::HDRI;
        world.astronomy.mode = environment::AstronomyMode::Manual;
        world.moon.enabled = false;
        world.sun.enabled = true;
        world.sun.illuminance = 4.0f;
        world.sun.direction = {0.0f, -0.8f, -0.6f};
        if (!preview.setLighting(document.lighting()) || !preview.setWorldEnvironment(world)) {
            return RHITestResult::fail("Could not initialize WRC fixture lighting");
        }

        std::vector<uint32_t> previousIndirection;
        uint32_t firstFrameOfLighting = 0;
        bool accumulated = false;
        bool pruned = false;
        const auto check = [&](std::string_view stage, bool retain, bool globalChange, bool first = false,
                               bool lightEdited = false) -> std::string {
            if (!preview.render(graph, kSingleBounceEdge, kSingleBounceEdge, "RadianceCache.cacheRadiance", false)) {
                return "WRC refresh rendering failed: " + preview.lastLog();
            }
            inspector.runtime.poll();
            const auto& response = inspector.response;
            if (response.value("status", "") != "ok") { return response.dump(); }
            auto& core = inspector.runtime.core();
            const auto& jobs = response.at("result").at("jobs");
            const auto cache = core.completedCapture(jobs.at(0).at("job").get<std::string>());
            const auto gdf = core.completedCapture(jobs.at(1).at("job").get<std::string>());
            if (!cache || !gdf || cache->artifacts.size() != (progressive_ ? 5u : 2u) || gdf->artifacts.size() != 1u ||
                    cache->snapshot.evidence.execution != gdf->snapshot.evidence.execution ||
                    cache->snapshot.evidence.generation != gdf->snapshot.evidence.generation) {
                return std::string(stage) + ": Missing same-frame cache or GDF evidence";
            }
            using CacheStatistics = std::array<uint32_t, 32>;
            using GdfStatistics = std::array<uint32_t, 4>;
            const auto& counters = cache->artifacts[0].bytes;
            const auto& publishedIndirection = cache->artifacts[1].bytes;
            if (counters.size() != sizeof(CacheStatistics) ||
                    publishedIndirection.size() != kGridCells * sizeof(uint32_t) ||
                    gdf->artifacts[0].bytes.size() != sizeof(GdfStatistics)) {
                return std::string(stage) + ": Unexpected cache or GDF readback size";
            }
            constexpr uint32_t kInvalidSlot = std::numeric_limits<uint32_t>::max();
            std::vector<uint32_t> indirection(kGridCells, kInvalidSlot);
            if (progressive_) {
                const auto& allocatedData = cache->artifacts[2].bytes;
                if (allocatedData.size() != 2u * kAtlasSlots * sizeof(uint32_t)) {
                    return std::string(stage) + ": Unexpected AllocatedProbeData readback size";
                }
                for (uint32_t slot = 0; slot < kAtlasSlots; ++slot) {
                    const uint32_t word0 = readSurfaceValue<uint32_t>(allocatedData, slot * 2u);
                    if ((word0 & (1u << 31u)) == 0u) { continue; }
                    const uint32_t x = word0 & 0xffu;
                    const uint32_t y = (word0 >> 8u) & 0xffu;
                    const uint32_t z = (word0 >> 16u) & 0xffu;
                    const uint32_t clipmap = (word0 >> 24u) & 0x7u;
                    if (clipmap != 0u || x >= kGridResolution || y >= kGridResolution || z >= kGridResolution) {
                        return std::string(stage) + ": AllocatedProbeData has out-of-range cell or clipmap";
                    }
                    const uint32_t cell = x + (y + z * kGridResolution) * kGridResolution;
                    if (indirection[cell] != kInvalidSlot) {
                        return std::string(stage) + ": Duplicate resident world cell in AllocatedProbeData";
                    }
                    indirection[cell] = slot;
                }
            } else {
                for (uint32_t cell = 0; cell < kGridCells; ++cell) {
                    indirection[cell] = readSurfaceValue<uint32_t>(publishedIndirection, cell);
                }
            }
            const auto stats = readSurfaceValue<CacheStatistics>(counters, 0);
            const auto gdfStats = readSurfaceValue<GdfStatistics>(gdf->artifacts[0].bytes, 0);
            constexpr uint32_t kPagesPerAxis = 84 / 7;
            constexpr uint32_t kPages = kPagesPerAxis * kPagesPerAxis * kPagesPerAxis;
            const GdfStatistics expectedGdf = first ? GdfStatistics{1u, kPages, 0u, 1u} : GdfStatistics{0u, 0u, kPages, 0u};
            if (gdfStats != expectedGdf) {
                return std::string(stage) + ": Light edit changed geometry page updates " + nlohmann::json(gdfStats).dump();
            }
            const uint32_t marked = stats[24], reused = stats[25], allocated = stats[26];
            if (marked == 0u || marked != reused + allocated || stats[28] != 0u || stats[29] == 0u ||
                    retain != (reused != 0u) || stats[30] != kTraceBudget * (globalChange ? 4u : 1u) ||
                    stats[31] != uint32_t(globalChange)) {
                return std::string(stage) + ": Unexpected WRC scheduling or residency " +
                    nlohmann::json(stats).dump();
            }
            if (progressive_) {
                const auto& frames = cache->artifacts[3].bytes;
                const auto& directions = cache->artifacts[4].bytes;
                if (frames.size() != 2u * kAtlasSlots * sizeof(uint32_t) ||
                    directions.size() != kAtlasSlots * kDirectionsPerProbe * sizeof(uint32_t)) {
                    return std::string(stage) + ": Missing per-probe and directional history";
                }
                // At this fixture's 8x8 resolution each probe uses exactly one tile,
                // including new probes whose requested half resolution cannot form a tile.
                if (stats[29] != stats[2] || (retain && allocated == 0u && stats[29] > kTraceBudget)) {
                    return std::string(stage) + ": Progressive resolve changed the trace cost";
                }
                uint32_t traceFrame = 0;
                for (uint32_t cell = 0; cell < kGridCells; ++cell) {
                    const uint32_t slot = indirection[cell];
                    if (slot < kAtlasSlots) {
                        traceFrame = std::max(traceFrame, readSurfaceValue<uint32_t>(frames, slot * 2u));
                    }
                }
                const bool reset = !retain || lightEdited;
                if (reset) { firstFrameOfLighting = traceFrame; }

                for (uint32_t cell = 0; cell < kGridCells; ++cell) {
                    const uint32_t slot = indirection[cell];
                    const uint32_t published = readSurfaceValue<uint32_t>(publishedIndirection, cell);
                    if (slot >= kAtlasSlots) {
                        if (published != kInvalidSlot) {
                            return std::string(stage) + ": Published indirection contains a slot missing from AllocatedProbeData";
                        }
                        continue;
                    }
                    const uint32_t lastTraced = readSurfaceValue<uint32_t>(frames, slot * 2u);
                    const bool fresh = lastTraced >= firstFrameOfLighting;
                    if (published != (fresh ? slot : kInvalidSlot)) {
                        return std::string(stage) + ": Published indirection disagrees with slot lighting freshness";
                    }
                    if (!fresh) {
                        pruned |= retain && lightEdited;
                        continue;
                    }
                    for (uint32_t direction = 0; direction < kDirectionsPerProbe; ++direction) {
                        const uint32_t count = readSurfaceValue<uint32_t>(directions,
                            slot * kDirectionsPerProbe + direction) & 0xffu;
                        if (count == 0u || count > 8u || (reset && count != 1u)) {
                            return std::string(stage) + ": Invalid directional sample count " + std::to_string(count);
                        }
                        accumulated |= count > 1u;
                    }
                }
            }
            if (retain) {
                uint32_t overlap = 0;
                for (size_t cell = 0; cell < kGridCells; ++cell) {
                    const uint32_t before = previousIndirection[cell];
                    const uint32_t after = indirection[cell];
                    if (before < kAtlasSlots && after < kAtlasSlots) {
                        if (before != after) { return std::string(stage) + ": Resident world cell changed physical slots"; }
                        ++overlap;
                    }
                }
                if (overlap < reused) { return std::string(stage) + ": WRC reuse counters exceed retained world cells"; }
            }
            previousIndirection = std::move(indirection);
            return {};
        };
        if (auto message = check("Cold start with active Sun", false, true, true); !message.empty()) {
            return RHITestResult::fail(message);
        }
        if (progressive_) {
            for (uint32_t frame = 0; frame <= kAtlasSlots / kTraceBudget && !accumulated; ++frame) {
                if (auto message = check("Stable direction refresh", true, false); !message.empty()) {
                    return RHITestResult::fail(message);
                }
            }
            if (!accumulated) {
                return RHITestResult::fail("No resident direction accumulated a second sample under stable lighting");
            }
            world.sun.direction = {0.0f, -1.6f, -1.2f};
            if (!preview.setWorldEnvironment(world)) {
                return RHITestResult::fail("Could not edit the authored Sun direction magnitude");
            }
            accumulated = false;
            if (auto message = check("Equivalent Sun direction", true, false); !message.empty()) {
                return RHITestResult::fail(message);
            }
            if (!accumulated) {
                return RHITestResult::fail("An equivalent Sun direction discarded directional history");
            }
        }
        struct SunEdit {
            const char* label;
            float3 direction;
            float illuminance;
            bool globalChange;
        };
        const SunEdit edits[]{
            {"Drag Sun first direction", {-0.4f, -0.6f, -0.6f}, 4.0f, false},
            {"Drag Sun second direction", {0.4f, -0.5f, -0.6f}, 4.0f, false},
            {"Increase Sun intensity at the 4x boundary", {0.4f, -0.5f, -0.6f}, 16.0f, false},
            {"Jump Sun intensity beyond the 4x boundary", {0.4f, -0.5f, -0.6f}, 96.0f, true},
        };
        for (const auto& edit : edits) {
            world.sun.direction = edit.direction;
            world.sun.illuminance = edit.illuminance;
            if (!preview.setWorldEnvironment(world)) {
                return RHITestResult::fail(std::string("Could not edit the WRC fixture Sun: ") + edit.label);
            }
            if (auto message = check(edit.label, !edit.globalChange, edit.globalChange, false, true); !message.empty()) {
                return RHITestResult::fail(message);
            }
        }
        if (auto message = check("Frame after global change", true, false); !message.empty()) {
            return RHITestResult::fail(message);
        }
        auto lighting = document.lighting();
        scene::PunctualLight point;
        point.properties.intensityUnit = scene::LightUnit::Candela;
        point.properties.intensity = 4.0f;
        point.properties.range = 4.0f;
        point.position = {0.0f, 1.2f, 0.95f};
        lighting.lights.push_back(std::move(point));
        if (!preview.setLighting(std::move(lighting))) { return RHITestResult::fail("Could not add the WRC fixture point light"); }
        if (auto message = check("Point-light edit", false, false); !message.empty()) { return RHITestResult::fail(message); }
        if (validation.failed()) { return RHITestResult::fail("WRC refresh Vulkan validation: " + validation.snapshot().dump()); }
        if (progressive_) {
            if (!pruned) { return RHITestResult::fail("A budgeted light edit did not exercise stale published probes"); }
            return RHITestResult::pass("Verified directional accumulation, lighting invalidation, and budgeted probe publication");
        }
        return RHITestResult::pass("Verified Sun-only reuse, the 4x threshold and boosted budget, normal recovery, and point-light reset");
    }

protected:
    LumenWRCSunRefreshTest(const char* testName, bool progressive) : progressive_(progressive)
    {
        name = testName;
        type = RHITestType::Rendering;
    }

private:
    static constexpr uint32_t kGridResolution = 16;
    static constexpr uint32_t kGridCells = kGridResolution * kGridResolution * kGridResolution;
    static constexpr uint32_t kAtlasProbeAxis = 16;
    static constexpr uint32_t kAtlasSlots = kAtlasProbeAxis * kAtlasProbeAxis;
    static constexpr uint32_t kTraceBudget = 16;
    static constexpr uint32_t kProbeResolution = 8;
    static constexpr uint32_t kDirectionsPerProbe = kProbeResolution * kProbeResolution;
    bool progressive_;

    static bool prepareGraph(render::RenderGraph& graph, bool progressive)
    {
        using render::makeRenderGraphFieldName;
        const auto* fields = graph.findNode("GlobalDistanceFieldPages");
        auto fieldProperties = fields->properties;
        fieldProperties["persistentPages"] = true;
        if (!graph.setNodeProperties(fields->id, std::move(fieldProperties)) ||
            !graph.addNode("LumenScreenProbePlacementPass", "Placement", {}) ||
            !graph.addNode("LumenRadianceCachePass", "RadianceCache", {{"gridResolution", kGridResolution},
                {"clipmapCount", 1u}, {"probeResolution", kProbeResolution}, {"atlasProbesPerAxis", kAtlasProbeAxis},
                {"traceBudget", kTraceBudget}, {"worldExtent", 4.0f}, {"maxTraceDistance", 5.0f},
                {"compactProbeAtlas", true}, {"progressiveAccumulation", progressive}}) ||
            !graph.addEdge("Deferred.lumenPosition", "Placement.position") ||
            !graph.addEdge("Deferred.lumenNormal", "Placement.normal") ||
            !graph.addEdge("Placement.probePositions", "RadianceCache.probePositions") ||
            !graph.addEdge("Placement.probeAdaptiveCount", "RadianceCache.probeAdaptiveCount")) {
            return false;
        }
        constexpr std::array<std::string_view, 11> inputs{"position", "pageTable", "pageAtlas", "coarseMip", "domain",
            "objectGrid", "objectGridScene", "cards", "cardScene", "cardDepth", "cardLighting"};
        const auto edges = graph.edges();
        for (const auto& edge : edges) {
            if (edge.dstPass == "Gather" && std::ranges::find(inputs, edge.dstField) != inputs.end() &&
                !graph.addEdge(makeRenderGraphFieldName(edge.srcPass, edge.srcField), makeRenderGraphFieldName("RadianceCache", edge.dstField))) {
                return false;
            }
        }
        return graph.unmarkOutput("FinalBlit.color") && graph.unmarkOutput("Gather.indirectDiffuse") &&
            graph.markOutput("RadianceCache.cacheRadiance");
    }
};

METALLIC_REGISTER_RHI_TEST(LumenWRCSunRefreshTest);

class LumenWRCProgressiveRefreshTest final : public LumenWRCSunRefreshTest {
public:
    LumenWRCProgressiveRefreshTest() : LumenWRCSunRefreshTest("lumen_wrc_progressive_refresh", true) {}
};

METALLIC_REGISTER_RHI_TEST(LumenWRCProgressiveRefreshTest);

class LumenWRCSparseContinuationTest final : public RHITest {
public:
    LumenWRCSparseContinuationTest()
    {
        name = "lumen_wrc_sparse_continuation";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        scene::SceneDocument document;
        RenderGraph graph;
        std::string log;
        if (!loadSingleBounceFixture(context, document, graph, log)) { return RHITestResult::fail(log); }
        if (!prepareGraph(graph)) { return RHITestResult::fail("Could not wire the WRC continuation fixture"); }

        RenderView view;
        ViewCamera camera;
        camera.eye = {1.1f, 0.72f, 3.0f};
        camera.center = {0.1f, 0.66f, 0.48f};
        camera.fovDegrees = 58.0f;
        camera.farPlane = 8.0f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kSingleBounceEdge, kSingleBounceEdge)) {
            return RHITestResult::fail("Invalid WRC continuation camera");
        }

        bench::ValidationRecorder validation;
        CardUpdateInspector inspector;
        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        preview.bindRenderView(&view);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false, context.enableValidation, validation.sink())) {
            return RHITestResult::fail("WRC continuation preview setup: " + preview.lastLog());
        }
        preview.setEnvironment({.enabled = false, .visible = false});
        preview.setDebugObserver(&inspector);
        preview.setRecordingWorkerLimit(1);

        environment::WorldEnvironment world;
        world.source = environment::EnvironmentSource::HDRI;
        world.astronomy.mode = environment::AstronomyMode::Manual;
        world.moon.enabled = false;
        world.sun.enabled = true;
        world.sun.illuminance = 4.0f;
        world.sun.direction = {0.0f, -0.8f, -0.6f};
        if (!preview.setLighting(document.lighting()) || !preview.setWorldEnvironment(world)) {
            return RHITestResult::fail("Could not initialize WRC continuation fixture lighting");
        }

        auto batches = debug::DebugValue::array();
        for (const auto& variant : kVariants) {
            batches.push_back({{"pass", variant.name}, {"resources", debug::DebugValue::array({
                cardBufferCapture(makeRenderGraphFieldName(variant.name, "updateState"), 34),
                cardBufferCapture(makeRenderGraphFieldName(variant.name, "cacheIndirection"), kGridCells),
                cardBufferCapture(makeRenderGraphFieldName(variant.name, "rawAtlas"), 2u * kAtlasSlots * kDirections),
            })}});
        }
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", std::move(batches)}}}};
        if (!preview.render(graph, kSingleBounceEdge, kSingleBounceEdge, "DirectOnly.cacheRadiance", false)) {
            return RHITestResult::fail("WRC continuation rendering failed: " + preview.lastLog());
        }
        inspector.runtime.poll();
        const auto& response = inspector.response;
        if (response.value("status", "") != "ok") { return RHITestResult::fail(response.dump()); }
        const auto& jobs = response.at("result").at("jobs");
        std::array<CardCapture, kVariants.size()> captures;
        std::array<Statistics, kVariants.size()> statistics;
        for (size_t i = 0; i < captures.size(); ++i) {
            captures[i] = inspector.runtime.core().completedCapture(jobs.at(i).at("job").get<std::string>());
            if (!captures[i] || captures[i]->artifacts.size() != 3 ||
                captures[i]->snapshot.evidence.execution != captures[0]->snapshot.evidence.execution ||
                captures[i]->artifacts[0].bytes.size() != sizeof(Statistics) ||
                captures[i]->artifacts[1].bytes.size() != kGridCells * sizeof(uint32_t) ||
                captures[i]->artifacts[2].bytes.size() != kAtlasSlots * kDirections * sizeof(Sample)) {
                return RHITestResult::fail("Missing same-frame WRC continuation readbacks");
            }
            statistics[i] = readSurfaceValue<Statistics>(captures[i]->artifacts[0].bytes, 0);
        }

        const auto& direct = statistics[0];
        const auto& continued = statistics[1];
        const auto& alternate = statistics[2];
        if (direct[29] == 0 || direct[29] != continued[29] || direct[29] != alternate[29] ||
            direct[32] != 0 || direct[33] != 0 || continued[32] == 0 || continued[33] == 0 ||
            continued[33] > continued[32] || continued[32] > continued[29] * kDirections ||
            continued[32] != alternate[32] || continued[33] != alternate[33]) {
            return RHITestResult::fail("Unexpected primary tile or continuation counts: " + nlohmann::json(statistics).dump());
        }

        uint32_t brightened = 0;
        for (uint32_t cell = 0; cell < kGridCells; ++cell) {
            std::array<uint32_t, kVariants.size()> slots;
            for (size_t i = 0; i < slots.size(); ++i) {
                slots[i] = readSurfaceValue<uint32_t>(captures[i]->artifacts[1].bytes, cell);
            }
            if (slots[0] >= kAtlasSlots && slots[1] >= kAtlasSlots && slots[2] >= kAtlasSlots) { continue; }
            if (std::ranges::any_of(slots, [](uint32_t slot) { return slot >= kAtlasSlots; })) {
                return RHITestResult::fail("Continuation changed world probe residency");
            }
            for (uint32_t direction = 0; direction < kDirections; ++direction) {
                std::array<Sample, kVariants.size()> samples;
                for (size_t i = 0; i < samples.size(); ++i) {
                    samples[i] = readSurfaceValue<Sample>(captures[i]->artifacts[2].bytes, slots[i] * kDirections + direction);
                }
                if (samples[1] != samples[2] || samples[0][3] != samples[1][3]) {
                    return RHITestResult::fail("Continuation used the legacy lighting input or changed primary hit distance");
                }
                for (size_t channel = 0; channel < 3; ++channel) {
                    const float first = halfToFloat(samples[0][channel]);
                    const float combined = halfToFloat(samples[1][channel]);
                    if (!std::isfinite(first) || !std::isfinite(combined) || first < 0.0f || combined < first) {
                        return RHITestResult::fail("Continuation produced invalid radiance or lost direct lighting");
                    }
                    brightened += combined > first;
                }
            }
        }
        if (brightened == 0) { return RHITestResult::fail("The covered second hit added no outgoing radiance"); }
        if (validation.failed()) {
            return RHITestResult::fail("WRC continuation Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass("Verified sparse second hits, direct lighting isolation, and unchanged primary tracing");
    }

private:
    static constexpr uint32_t kGridResolution = 16;
    static constexpr uint32_t kGridCells = kGridResolution * kGridResolution * kGridResolution;
    static constexpr uint32_t kAtlasAxis = 16;
    static constexpr uint32_t kAtlasSlots = kAtlasAxis * kAtlasAxis;
    static constexpr uint32_t kProbeResolution = 8;
    static constexpr uint32_t kDirections = kProbeResolution * kProbeResolution;
    using Statistics = std::array<uint32_t, 34>;
    using Sample = std::array<uint16_t, 4>;
    struct Variant {
        const char* name;
        float probability;
        const char* legacyLighting;
    };
    // Use emission alone as an alternate legacy source. The shared direct input
    // also includes sunlight, so reading the legacy edge would change the result.
    static constexpr std::array kVariants{Variant{"DirectOnly", 0.0f, "SurfaceCache.lighting"},
        Variant{"Continued", 1.0f, "SurfaceCache.lighting"}, Variant{"Alternate", 1.0f, "SurfaceCache.emissive"}};

    static bool prepareGraph(render::RenderGraph& graph)
    {
        using render::makeRenderGraphFieldName;
        if (!graph.addNode("LumenScreenProbePlacementPass", "Placement") ||
            !graph.addEdge("Deferred.lumenPosition", "Placement.position") ||
            !graph.addEdge("Deferred.lumenNormal", "Placement.normal")) {
            return false;
        }
        graph.clearOutputs();
        constexpr std::array<std::string_view, 10> traceInputs{"position", "pageTable", "pageAtlas", "coarseMip", "domain",
            "objectGrid", "objectGridScene", "cards", "cardScene", "cardDepth"};
        const auto edges = graph.edges();
        for (const auto& variant : kVariants) {
            const auto field = [&](std::string_view name) { return makeRenderGraphFieldName(variant.name, name); };
            if (!graph.addNode("LumenRadianceCachePass", variant.name, {{"gridResolution", kGridResolution},
                    {"clipmapCount", 1u}, {"probeResolution", kProbeResolution}, {"atlasProbesPerAxis", kAtlasAxis},
                    {"traceBudget", kAtlasSlots}, {"worldExtent", 4.0f}, {"maxTraceDistance", 5.0f},
                    {"compactProbeAtlas", true}, {"sparseContinuation", true}, {"continuationProbability", variant.probability}}) ||
                !graph.addEdge("Placement.probePositions", field("probePositions")) ||
                !graph.addEdge("Placement.probeAdaptiveCount", field("probeAdaptiveCount")) ||
                !graph.addEdge(variant.legacyLighting, field("cardLighting")) ||
                !graph.addEdge("SurfaceCache.lighting", field("cardDirectRadiance")) ||
                !graph.addEdge("SurfaceCache.albedo", field("cardAlbedo")) ||
                !graph.markOutput(field("cacheRadiance"))) {
                return false;
            }
            for (const auto& edge : edges) {
                if (edge.dstPass == "Gather" && std::ranges::find(traceInputs, edge.dstField) != traceInputs.end() &&
                    !graph.addEdge(makeRenderGraphFieldName(edge.srcPass, edge.srcField), field(edge.dstField))) {
                    return false;
                }
            }
        }
        return true;
    }
};

METALLIC_REGISTER_RHI_TEST(LumenWRCSparseContinuationTest);

debug::DebugValue surfaceUpdateCaptures(std::string_view pass, bool captureStochasticHistory = false)
{
    using render::makeRenderGraphFieldName;
    auto captures = debug::DebugValue::array();
    for (const auto& atlas : kSurfaceAtlases) {
        captures.push_back(cardAtlasCapture(makeRenderGraphFieldName(pass, atlas.first)));
    }
    captures.push_back(cardBufferCapture(makeRenderGraphFieldName(pass, "cards"),
        kPersistentCardCapacity * sizeof(CapturedCard) / sizeof(uint32_t)));
    captures.push_back(cardBufferCapture(makeRenderGraphFieldName(pass, "scene"), 4));
    if (pass == kPersistentSurface) {
        captures.push_back(cardBufferCapture(makeRenderGraphFieldName(pass, "updateStatistics"), 3));
        captures.push_back(cardBufferCapture(makeRenderGraphFieldName(pass, "cardUpdates"), kPersistentCardCapacity));
        if (captureStochasticHistory) {
            captures.push_back(cardAtlasCapture(makeRenderGraphFieldName(pass, "stochasticDirectHistory")));
        }
    }
    return captures;
}

std::string compareSurfaceUpdate(const CardUpdateFrame& frame, const std::array<uint32_t, 3>& expectedStats,
    uint32_t expectedResident, bool compareLighting = true, bool captureStochasticHistory = false)
{
    const auto& surface = frame.surface->artifacts;
    const auto& full = frame.fullSurface->artifacts;
    const auto& radiosity = frame.radiosity->artifacts;
    const size_t surfaceResourceCount = captureStochasticHistory ? kSurfaceStochasticHistory + 1 : kSurfaceUpdateFlags + 1;
    if (surface.size() != surfaceResourceCount || full.size() != kCardScene + 1 ||
        radiosity.size() != kRadiosityCardState + 1 || frame.denseRadiosity->artifacts.size() != 2 ||
        surface[kSurfaceUpdateStats].bytes.size() != sizeof(expectedStats) ||
        surface[kSurfaceUpdateFlags].bytes.size() != kPersistentCardCapacity * sizeof(uint32_t) ||
        surface[kCardRecords].bytes.size() != kPersistentCardCapacity * sizeof(CapturedCard) ||
        surface[kCardScene].bytes.size() != 4 * sizeof(uint32_t) ||
        radiosity[0].bytes.size() != kAtlasPixels * 8 || radiosity[1].bytes.size() != kAtlasPixels * 8 ||
        frame.denseRadiosity->artifacts[0].bytes.size() != kAtlasPixels * 8 ||
        frame.denseRadiosity->artifacts[1].bytes.size() != kAtlasPixels * 8 ||
        radiosity[kRadiosityUpdateStats].bytes.size() != 4 * sizeof(uint32_t) ||
        radiosity[kRadiosityCardState].bytes.size() != kPersistentCardCapacity * 2 * sizeof(uint32_t) ||
        (captureStochasticHistory &&
            surface[kSurfaceStochasticHistory].bytes.size() != kAtlasPixels * sizeof(std::array<float, 4>))) {
        return "Unexpected Surface Cache or Radiosity readback layout";
    }
    if (readSurfaceValue<uint32_t>(surface[kCardScene].bytes, 0) != expectedResident) {
        return "Unexpected resident card count";
    }
    const auto stats = readSurfaceValue<std::array<uint32_t, 3>>(surface[kSurfaceUpdateStats].bytes, 0);
    if (stats != expectedStats) {
        return "Unexpected Surface Cache update statistics " + nlohmann::json(stats).dump() +
            ", expected " + nlohmann::json(expectedStats).dump();
    }
    for (size_t atlas = 0; atlas < kSurfaceAtlases.size(); ++atlas) {
        const auto& [name, stride] = kSurfaceAtlases[atlas];
        const bool lighting = atlas == kSurfaceLighting || atlas == kSurfaceDirectIrradiance;
        if (surface[atlas].bytes.size() != kAtlasPixels * stride || full[atlas].bytes.size() != kAtlasPixels * stride ||
            ((compareLighting || !lighting) && surface[atlas].bytes != full[atlas].bytes)) {
            return std::string("Persistent atlas differs from a same-frame full rebuild: ") + name;
        }
    }
    if (surface[kCardRecords].bytes != full[kCardRecords].bytes || surface[kCardScene].bytes != full[kCardScene].bytes) {
        return "Persistent card transforms or scene metadata differ from a same-frame full rebuild";
    }
    return {};
}

uint32_t cardPixelOffset(uint32_t slot, uint32_t row)
{
    constexpr uint32_t tilesPerAxis = kAtlasEdge / kTileEdge;
    return ((slot / tilesPerAxis) * kTileEdge + row) * kAtlasEdge + (slot % tilesPerAxis) * kTileEdge;
}

std::string checkCardFlags(const CardUpdateFrame& frame, uint32_t resident, scene::SceneEntity object,
    uint32_t flagsForObject, uint32_t flagsForOthers)
{
    const auto& resources = frame.surface->artifacts;
    for (uint32_t slot = 0; slot < kPersistentCardCapacity; ++slot) {
        const auto card = readSurfaceValue<CapturedCard>(resources[kCardRecords].bytes, slot);
        const uint32_t expected = slot >= resident ? 0u :
            (card.metadata[0] == uint32_t(object) ? flagsForObject : flagsForOthers);
        const uint32_t actual = readSurfaceValue<uint32_t>(resources[kSurfaceUpdateFlags].bytes, slot);
        if (actual != expected) {
            return "Incorrect Surface Cache update flags for slot " + std::to_string(slot) + ": " +
                std::to_string(actual) + " versus " + std::to_string(expected);
        }
    }
    return {};
}

std::string checkRadiositySchedule(const CardUpdateFrame& previous, const CardUpdateFrame& current,
    std::array<bool, kPersistentCardCapacity>& refreshed, uint32_t* relitUnscheduledTexels = nullptr)
{
    using Pixel = std::array<uint16_t, 4>;
    const auto& previousRadiosity = previous.radiosity->artifacts;
    const auto& currentRadiosity = current.radiosity->artifacts;
    constexpr std::array expectedStats{kRadiosityCardBudget, 0u, kPersistentResidentCards, kRadiosityCardBudget};
    const auto stats = readSurfaceValue<std::array<uint32_t, 4>>(currentRadiosity[kRadiosityUpdateStats].bytes, 0);
    if (stats != expectedStats) {
        return "Radiosity did not respect its card budget without resets: " + nlohmann::json(stats).dump();
    }
    uint32_t updated = 0;
    for (uint32_t slot = 0; slot < kPersistentCardCapacity; ++slot) {
        using CardState = std::array<uint32_t, 2>;
        const auto before = readSurfaceValue<CardState>(previousRadiosity[kRadiosityCardState].bytes, slot);
        const auto after = readSurfaceValue<CardState>(currentRadiosity[kRadiosityCardState].bytes, slot);
        if (before != after) {
            if (slot >= kPersistentResidentCards) { return "Radiosity scheduled an unused atlas tile"; }
            if (after[1] != before[1] + 1u) { return "A scheduled Radiosity slot did not advance its phase"; }
            if (relitUnscheduledTexels != nullptr) {
                for (uint32_t row = 0; row < kTileEdge; ++row) {
                    const auto offset = cardPixelOffset(slot, row);
                    for (uint32_t column = 0; column < kTileEdge; ++column) {
                        const auto index = offset + column;
                        const float previousCount = halfToFloat(readSurfaceValue<Pixel>(previousRadiosity[0].bytes, index)[3]);
                        const float currentCount = halfToFloat(readSurfaceValue<Pixel>(currentRadiosity[0].bytes, index)[3]);
                        if (previousCount > 0.0f && currentCount != std::min(previousCount + 1.0f, 4.0f)) {
                            return "Sun relighting discarded accumulated samples on a scheduled slot";
                        }
                    }
                }
            }
            refreshed[slot] = true;
            ++updated;
            continue;
        }
        for (uint32_t row = 0; row < kTileEdge; ++row) {
            const uint32_t firstPixel = cardPixelOffset(slot, row);
            const size_t offset = size_t(firstPixel) * sizeof(Pixel);
            const size_t atlases = relitUnscheduledTexels != nullptr ? 1u : 2u;
            for (size_t atlas = 0; atlas < atlases; ++atlas) {
                if (std::memcmp(previousRadiosity[atlas].bytes.data() + offset,
                        currentRadiosity[atlas].bytes.data() + offset, kTileEdge * sizeof(Pixel)) != 0) {
                    return "An unscheduled Radiosity tile changed: " + std::to_string(slot);
                }
            }
            if (relitUnscheduledTexels != nullptr && slot < kPersistentResidentCards) {
                for (uint32_t column = 0; column < kTileEdge; ++column) {
                    const auto index = firstPixel + column;
                    const auto red = [index](const auto& artifact) {
                        return halfToFloat(readSurfaceValue<Pixel>(artifact.bytes, index)[0]);
                    };
                    const float directDelta = red(current.surface->artifacts[kSurfaceLighting]) -
                        red(previous.surface->artifacts[kSurfaceLighting]);
                    if (std::abs(directDelta) <= 0.02f) { continue; }
                    const float outgoingDelta = red(currentRadiosity[1]) - red(previousRadiosity[1]);
                    if (std::abs(outgoingDelta - directDelta) > 0.025f) {
                        return "An unscheduled indirect tile failed to publish its changed direct lighting";
                    }
                    ++*relitUnscheduledTexels;
                }
            }
        }
    }
    return updated == kRadiosityCardBudget ? std::string() :
        "Radiosity card state did not identify the expected number of updates";
}

float maxCardIndirect(const CardUpdateFrame& frame, scene::SceneEntity object, uint32_t resident)
{
    using Pixel = std::array<uint16_t, 4>;
    float maximum = 0.0f;
    for (uint32_t slot = 0; slot < resident; ++slot) {
        const auto card = readSurfaceValue<CapturedCard>(frame.surface->artifacts[kCardRecords].bytes, slot);
        if (card.metadata[0] != uint32_t(object)) { continue; }
        for (uint32_t row = 0; row < kTileEdge; ++row) {
            const uint32_t offset = cardPixelOffset(slot, row);
            for (uint32_t column = 0; column < kTileEdge; ++column) {
                const auto sample = readSurfaceValue<Pixel>(frame.radiosity->artifacts[0].bytes, offset + column);
                maximum = std::max(maximum, halfToFloat(sample[0]));
            }
        }
    }
    return maximum;
}

std::string checkDenseRadiosity(const CardUpdateFrame& frame, float highestExpectedCount, bool expectRadiantTrace)
{
    using Pixel = std::array<uint16_t, 4>;
    const auto& artifacts = frame.denseRadiosity->artifacts;
    float highestCount = 0.0f;
    bool tracedLight = false;
    for (uint32_t pixel = 0; pixel < kAtlasPixels; ++pixel) {
        const auto indirect = readSurfaceValue<Pixel>(artifacts[0].bytes, pixel);
        highestCount = std::max(highestCount, halfToFloat(indirect[3]));
        const auto trace = readSurfaceValue<Pixel>(artifacts[1].bytes, pixel);
        tracedLight |= halfToFloat(trace[0]) > 0.005f;
    }
    if (highestCount != highestExpectedCount) {
        return "Dense Radiosity expected " + std::to_string(highestExpectedCount) +
            " accumulated samples but observed " + std::to_string(highestCount);
    }
    return expectRadiantTrace && !tracedLight ? "Dense Radiosity did not trace lit cards" : std::string();
}

class LumenPersistentCardUpdateTest : public RHITest {
public:
    enum class Mode { CardUpdates, RectDiffuse, RectReGIR, Sky };
    static constexpr uint32_t kRectReGIRTestSamples = 2u;
    static constexpr uint32_t kRectReGIRTestRefreshCards = 3u;

    explicit LumenPersistentCardUpdateTest(Mode mode = Mode::CardUpdates)
        : mode_(mode)
    {
        name = mode_ == Mode::Sky ? "lumen_radiosity_hdri_sky_miss" :
            mode_ == Mode::RectReGIR ? "lumen_surface_cache_rect_regir" :
            mode_ == Mode::RectDiffuse ? "lumen_surface_cache_rect_diffuse" : "lumen_persistent_card_updates";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        const bool testRectLighting = mode_ == Mode::RectDiffuse || mode_ == Mode::RectReGIR;
        const bool testReGIR = mode_ == Mode::RectReGIR;
        const std::string fixtureName = mode_ == Mode::Sky ? "LumenRadiositySky" : testReGIR ? "LumenRectReGIR" :
            testRectLighting ? "LumenRectDiffuse" : "LumenCardUpdate";
        const auto fixture = context.outputDirectory / (fixtureName + "Boxes.gltf");
        std::error_code error;
        std::filesystem::copy_file(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/SingleBounce.gltf", fixture,
            std::filesystem::copy_options::overwrite_existing, error);
        if (error) { return RHITestResult::fail("Could not copy the card update fixture: " + error.message()); }
        scene::SceneDocument document;
        if (!document.load(fixture)) { return RHITestResult::fail(document.lastLoadResult().error); }
        const auto receiver = document.objectForNode(0).entity();
        const auto emitter = document.objectForNode(1).entity();
        const auto blocker = document.objectForNode(2).entity();
        if (receiver == scene::kNullSceneEntity || emitter == scene::kNullSceneEntity || blocker == scene::kNullSceneEntity) {
            return RHITestResult::fail("Expected independently editable card fixture objects");
        }
        auto offsideBlocker = document.nodes()[2].worldMatrix;
        offsideBlocker.a[12] += 1.3f;
        if (!document.setObjectWorldMatrix(blocker, offsideBlocker)) {
            return RHITestResult::fail("Could not expose the receiver to the emitter in the card fixture");
        }
        if (testRectLighting || mode_ == Mode::Sky) {
            auto material = document.materials()[1];
            material.emissiveFactor = float3(0.0f);
            if (!document.setMaterialProperties(1, material)) {
                return RHITestResult::fail("Could not disable the fixture's emissive material");
            }
        }

        std::string log;
        std::vector<std::string> fieldPaths, cardPaths;
        for (int32_t mesh = 0; mesh < 3; ++mesh) {
            const auto base = fixtureName + std::to_string(mesh);
            const auto field = context.outputDirectory / (base + ".meshdf");
            const auto cards = context.outputDirectory / (base + ".meshcards");
            if (!writeAnalyticBoxField(field, document, log, mesh) || !writeAnalyticBoxCards(cards, document, mesh, log)) {
                return RHITestResult::fail(log);
            }
            fieldPaths.push_back(field.generic_string());
            cardPaths.push_back(cards.generic_string());
        }

        RenderGraph graph;
        if (!makeGraph(graph, fieldPaths, cardPaths, testReGIR)) {
            return RHITestResult::fail("Could not configure paired Surface Caches and persistent Radiosity");
        }
        bench::ValidationRecorder validation;
        auto device = bench::createTestDevice(context, {.applicationName = "Lumen card update regression",
            .enableValidation = context.enableValidation, .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true, .validationSink = validation.sink()});
        if (!device) { return RHITestResult::fail("Could not initialize the card update test device"); }
        auto& gpu = **device;
        if (!gpu.capabilities().shaderStorageImageExtendedFormats) {
            return RHITestResult::skip("Lumen card updates require the R8 GDF and R16 depth storage formats");
        }
        RenderWorld renderWorld;
        renderWorld.setScene(&document);
        renderWorld.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment world;
        world.sun.enabled = false;
        if (!renderWorld.setWorldEnvironment(world)) { return RHITestResult::fail("Could not disable the fixture sun"); }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 3.0f};
        if (testRectLighting) { camera.center = {0.0f, 0.0f, 4.0f}; }
        camera.orthographic = true;
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Invalid card update test camera");
        }
        HistoryResourceManager history;
        if (!history.initialize(gpu)) { return RHITestResult::fail("Could not initialize graph history"); }
        CardUpdateInspector inspector;
        RenderGraphExecutor executor;
        executor.bindRenderWorld(&renderWorld);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        if (!executor.compile(gpu, graph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("Card update graph compile: " + log);
        }
        const RenderGraphSubmitDesc submission{.graphicsQueue = gpu.getQueue(QueueType::Graphics),
            .historyResources = &history, .recordingWorkerLimit = 1};

        enum class GDFUpdate { Reuse, Partial, Full };
        const auto runFrame = [&](std::string_view stage, const std::array<uint32_t, 3>& stats,
            uint32_t resident = kPersistentResidentCards, std::optional<GDFUpdate> gdfUpdate = GDFUpdate::Reuse,
            bool compareLighting = true) -> std::optional<CardUpdateFrame> {
            auto frame = captureFrame(inspector, executor, submission, log, testReGIR);
            if (frame) { log = compareSurfaceUpdate(*frame, stats, resident, compareLighting, testReGIR); }
            if (frame && log.empty() && gdfUpdate.has_value()) {
                constexpr uint32_t pageEdge = kGdfResolution / 7;
                constexpr uint32_t pageCount = pageEdge * pageEdge * pageEdge;
                constexpr std::array rebuilt{1u, pageCount, 0u, 1u};
                constexpr std::array reused{0u, 0u, pageCount, 0u};
                const auto counters = readSurfaceValue<std::array<uint32_t, 4>>(frame->gdf->artifacts[0].bytes, 0);
                const bool partial = counters[0] == 0u && counters[1] > 0u && counters[1] < pageCount &&
                    counters[2] == pageCount - counters[1] && counters[3] == 1u;
                const bool matches = *gdfUpdate == GDFUpdate::Partial ? partial :
                    counters == (*gdfUpdate == GDFUpdate::Full ? rebuilt : reused);
                if (!matches) {
                    log = "Unexpected persistent GDF update statistics " + nlohmann::json(counters).dump();
                }
            }
            if (!frame || !log.empty()) {
                log = std::string(stage) + ": " + log;
                return std::nullopt;
            }
            return frame;
        };

        auto previous = runFrame("Initial frame", {1u, kPersistentResidentCards, kPersistentResidentCards},
            kPersistentResidentCards, GDFUpdate::Full);
        if (!previous) { return RHITestResult::fail(log); }
        if (const auto message = checkDenseRadiosity(*previous, 0.0f, false); !message.empty()) {
            return RHITestResult::fail(message);
        }
        const auto initialStats = readSurfaceValue<std::array<uint32_t, 4>>(
            previous->radiosity->artifacts[kRadiosityUpdateStats].bytes, 0);
        if (initialStats[0] != kPersistentResidentCards || initialStats[1] != kPersistentResidentCards ||
            initialStats[2] != kPersistentResidentCards || initialStats[3] != kRadiosityCardBudget) {
            return RHITestResult::fail("First Radiosity frame failed to initialize all resident tiles");
        }
        if (const auto message = checkCardFlags(*previous, kPersistentResidentCards, emitter,
                kCardCaptured | kCardRelit, kCardCaptured | kCardRelit);
            !message.empty()) { return RHITestResult::fail(message); }

        if (mode_ == Mode::Sky) {
            // Measure incoming diffuse irradiance at covered card centers in both
            // scheduling modes. The fixture has no emissive, celestial or punctual light.
            const auto indirectEnergy = [](const CardUpdateFrame& frame) {
                std::array<double, 2> energy{};
                for (uint32_t slot = 0; slot < kPersistentResidentCards; ++slot) {
                    const size_t center = tileCenter(slot);
                    if (readSurfaceValue<uint16_t>(frame.surface->artifacts[3].bytes, center) == UINT16_MAX) { continue; }
                    const CardCapture captures[]{frame.radiosity, frame.denseRadiosity};
                    for (size_t i = 0; i < energy.size(); ++i) {
                        const auto rgb = readSurfaceValue<std::array<uint16_t, 4>>(captures[i]->artifacts[0].bytes, center);
                        energy[i] += (halfToFloat(rgb[0]) + halfToFloat(rgb[1]) + halfToFloat(rgb[2])) / 3.0;
                    }
                }
                return energy;
            };
            if (indirectEnergy(*previous) != std::array<double, 2>{}) {
                return RHITestResult::fail("Unlit receiver cards have nonzero indirect irradiance");
            }
            auto sky = renderWorld.environment();
            sky.path = std::filesystem::absolute(context.outputDirectory / "RadiosityWhiteSky.hdr");
            sky.enabled = true;
            const std::vector<float> white(16 * 8 * 3, 1.0f);
            if (!stbi_write_hdr(sky.path.string().c_str(), 16, 8, 3, white.data())) {
                return RHITestResult::fail("Could not write white Radiosity HDRI");
            }
            renderWorld.setEnvironment(sky);
            const auto* provider = executor.subsystemHost()->get<EnvironmentLightingSubsystem>();
            for (uint32_t frame = 0; frame < 32 && !provider->snapshot().mapAvailable; ++frame) {
                if (!captureFrame(inspector, executor, submission, log)) { return RHITestResult::fail(log); }
            }
            if (!provider->snapshot().mapAvailable) { return RHITestResult::fail("Radiosity HDRI did not become resident"); }
            // Let every persistent card trace at least once with the published sky.
            constexpr uint32_t sweep = kPersistentResidentCards / kRadiosityCardBudget;
            std::optional<CardUpdateFrame> lit;
            for (uint32_t frame = 0; frame < sweep; ++frame) {
                lit = captureFrame(inspector, executor, submission, log);
                if (!lit) { return RHITestResult::fail(log); }
            }
            const auto energy = indirectEnergy(*lit);
            if (!(energy[0] > 1.0 && energy[1] > 1.0)) {
                return RHITestResult::fail(std::format("White sky failed to light persistent/dense cards: {}, {}", energy[0], energy[1]));
            }
            sky.enabled = false;
            renderWorld.setEnvironment(sky);
            const auto off = captureFrame(inspector, executor, submission, log);
            if (!off) { return RHITestResult::fail(log); }
            if (indirectEnergy(*off) != std::array<double, 2>{}) {
                return RHITestResult::fail("Disabling the sky left indirect light on the cards");
            }
            if (validation.failed()) { return RHITestResult::fail(validation.snapshot().dump()); }
            return RHITestResult::pass(std::format("Card irradiance sums at black / white HDRI / black: "
                "persistent 0 / {:.4f} / 0, dense 0 / {:.4f} / 0", energy[0], energy[1]));
        }

        if (testRectLighting) {
            const auto result = testReGIR ?
                checkRectReGIR(renderWorld, receiver, *previous, runFrame,
                    context.outputDirectory / "LumenRectReGIRAtlas.png", log) :
                checkRectDiffuse(renderWorld, receiver, *previous, runFrame,
                    context.outputDirectory / "LumenRectDiffuseAtlas.png", log);
            if (validation.failed()) {
                return RHITestResult::fail("Rect lighting Vulkan validation " + validation.snapshot().dump());
            }
            return result;
        }

        std::array<bool, kPersistentCardCapacity> refreshed{};
        constexpr uint32_t framesPerSweep = kPersistentResidentCards / kRadiosityCardBudget;
        for (uint32_t i = 0; i < 2 * framesPerSweep; ++i) {
            auto current = runFrame("Stationary frame", {0u, 0u, 0u});
            if (!current) { return RHITestResult::fail(log); }
            if (const auto message = checkRadiositySchedule(*previous, *current, refreshed); !message.empty()) {
                return RHITestResult::fail(message);
            }
            previous = std::move(current);
        }
        if (!std::ranges::all_of(std::span{refreshed}.first(kPersistentResidentCards), [](bool updated) { return updated; })) {
            return RHITestResult::fail("The Radiosity priority failed to revisit every resident card across two sweeps");
        }
        if (!(maxCardIndirect(*previous, receiver, kPersistentResidentCards) > 0.005f)) {
            return RHITestResult::fail("Budgeted Radiosity never transported the off-screen emitter to the receiver");
        }

        struct SunEdit {
            const char* name;
            float3 direction;
            float illuminance;
            bool enabled;
        };
        const SunEdit sunEdits[]{
            {"Enable Sun", {0.0f, -0.8f, -0.6f}, 4.0f, true},
            {"Drag Sun first direction", {-0.4f, -0.6f, -0.6f}, 4.0f, true},
            {"Drag Sun second direction", {0.4f, -0.5f, -0.6f}, 4.0f, true},
            {"Raise Sun intensity", {0.4f, -0.5f, -0.6f}, 8.0f, true},
            {"Jump Sun intensity", {0.4f, -0.5f, -0.6f}, 48.0f, true},
            {"Disable Sun", {0.4f, -0.5f, -0.6f}, 48.0f, false},
        };
        uint32_t relitUnscheduledTexels = 0;
        for (const auto& edit : sunEdits) {
            world.sun.direction = edit.direction;
            world.sun.illuminance = edit.illuminance;
            world.sun.enabled = edit.enabled;
            if (!renderWorld.setWorldEnvironment(world)) {
                return RHITestResult::fail(std::string("Could not edit the fixture Sun: ") + edit.name);
            }
            auto current = runFrame(edit.name, {0u, 0u, kPersistentResidentCards});
            if (!current) { return RHITestResult::fail(log); }
            if (current->gdf->artifacts[1].bytes != previous->gdf->artifacts[1].bytes) {
                return RHITestResult::fail(std::string(edit.name) + ": Sun edit changed the coarse distance field");
            }
            const auto check = [&]() {
                if (auto message = checkCardFlags(*current, kPersistentResidentCards, emitter, kCardRelit, kCardRelit);
                    !message.empty()) { return message; }
                if (auto message = checkRadiositySchedule(*previous, *current, refreshed, &relitUnscheduledTexels);
                    !message.empty()) { return message; }
                return checkDenseRadiosity(*current, 4.0f, true);
            };
            if (const auto message = check(); !message.empty()) {
                return RHITestResult::fail(std::string(edit.name) + ": " + message);
            }
            if (!(maxCardIndirect(*current, receiver, kPersistentResidentCards) > 0.005f)) {
                return RHITestResult::fail(std::string(edit.name) + ": Receiver lost indirect lighting during Sun edits");
            }
            previous = std::move(current);
        }
        if (relitUnscheduledTexels == 0u) {
            return RHITestResult::fail("Sun edits failed to exercise visible relighting on unscheduled indirect tiles");
        }

        scene::LightingSettings localLighting = renderWorld.lighting();
        scene::PunctualLight point;
        point.properties.intensityUnit = scene::LightUnit::Candela;
        point.properties.intensity = 4.0f;
        point.properties.range = 4.0f;
        point.position = {0.0f, 1.2f, 0.95f};
        localLighting.lights.push_back(std::move(point));
        if (!renderWorld.setLighting(std::move(localLighting))) {
            return RHITestResult::fail("Could not add the fixture point light");
        }
        const auto local = runFrame("Point light edit", {0u, 0u, kPersistentResidentCards});
        if (!local) { return RHITestResult::fail(log); }
        if (const auto message = checkCardFlags(*local, kPersistentResidentCards, emitter,
                kCardRelit | kCardLightingChanged, kCardRelit | kCardLightingChanged); !message.empty()) {
            return RHITestResult::fail(message);
        }
        const auto localStats = readSurfaceValue<std::array<uint32_t, 4>>(
            local->radiosity->artifacts[kRadiosityUpdateStats].bytes, 0);
        if (localStats[1] != kPersistentResidentCards) {
            return RHITestResult::fail("Point light edit failed to reset the persistent indirect history");
        }
        if (const auto message = checkDenseRadiosity(*local, 1.0f, true); !message.empty()) {
            return RHITestResult::fail("Point light reset: " + message);
        }

        auto dark = document.materials()[1];
        dark.emissiveFactor = float3(0.0f);
        if (!document.setMaterialProperties(1, dark)) { return RHITestResult::fail("Could not edit the emitter material"); }
        const auto material = runFrame("Emitter material edit", {0u, kCardsPerBox, kCardsPerBox},
            kPersistentResidentCards, GDFUpdate::Partial);
        if (!material) { return RHITestResult::fail(log); }
        if (const auto message = checkCardFlags(*material, kPersistentResidentCards, emitter, kCardCaptured | kCardRelit, 0);
            !message.empty()) { return RHITestResult::fail(message); }
        const auto materialStats = readSurfaceValue<std::array<uint32_t, 4>>(
            material->radiosity->artifacts[kRadiosityUpdateStats].bytes, 0);
        if (materialStats[1] != kCardsPerBox) {
            return RHITestResult::fail("Emitter edit did not reset precisely its six Radiosity cards");
        }
        if (!(materialStats[0] > materialStats[1])) {
            return RHITestResult::fail("Partial Radiosity card resets starved normal Radiosity tracing");
        }

        // A uniform shrink triggers the minimum card depth extent. This moves
        // new fragments farther from the reversed-Z near plane in the same tile.
        auto movedBlocker = document.nodes()[2].worldMatrix;
        for (size_t axis = 0; axis < 3; ++axis) { movedBlocker.a[axis * 5] *= 0.03f; }
        movedBlocker.a[12] += 0.1f;
        if (!document.setObjectWorldMatrix(blocker, movedBlocker)) {
            return RHITestResult::fail("Could not move and shrink the GDF blocker");
        }
        const auto geometry = runFrame("Blocker geometry change", {0u, kCardsPerBox, kPersistentResidentCards},
            kPersistentResidentCards, GDFUpdate::Partial);
        if (!geometry) { return RHITestResult::fail(log); }
        if (geometry->gdf->artifacts[1].bytes == material->gdf->artifacts[1].bytes) {
            return RHITestResult::fail("Moving the blocker did not change the coarse distance field");
        }
        bool deeperFragment = false;
        for (uint32_t slot = 0; slot < kPersistentResidentCards; ++slot) {
            const auto card = readSurfaceValue<CapturedCard>(geometry->surface->artifacts[kCardRecords].bytes, slot);
            if (card.metadata[0] != uint32_t(blocker)) { continue; }
            constexpr size_t kDepth = 3;
            const uint16_t before = readSurfaceValue<uint16_t>(material->surface->artifacts[kDepth].bytes, tileCenter(slot));
            const uint16_t after = readSurfaceValue<uint16_t>(geometry->surface->artifacts[kDepth].bytes, tileCenter(slot));
            deeperFragment |= after != UINT16_MAX && after > before + 1024;
        }
        if (!deeperFragment) { return RHITestResult::fail("The recapture fixture did not exercise a farther reversed-Z fragment"); }

        if (!document.setObjectVisible(blocker, false)) { return RHITestResult::fail("Could not hide the GDF blocker"); }
        constexpr uint32_t remaining = kPersistentResidentCards - kCardsPerBox;
        const auto hidden = runFrame("Blocker visibility change", {1u, remaining, remaining}, remaining, GDFUpdate::Partial);
        if (!hidden) { return RHITestResult::fail(log); }
        const auto hiddenStats = readSurfaceValue<std::array<uint32_t, 4>>(
            hidden->radiosity->artifacts[kRadiosityUpdateStats].bytes, 0);
        if (hiddenStats[1] != kPersistentResidentCards || hiddenStats[2] != remaining) {
            return RHITestResult::fail("The Radiosity roster change did not reset captured and retired tiles");
        }
        for (uint32_t slot = remaining; slot < kPersistentResidentCards; ++slot) {
            const auto state = readSurfaceValue<std::array<uint32_t, 2>>(hidden->radiosity->artifacts[kRadiosityCardState].bytes, slot);
            if (state != std::array<uint32_t, 2>{}) { return RHITestResult::fail("Retired Radiosity state survived"); }
            for (size_t atlas = 0; atlas < 2; ++atlas) {
                for (uint32_t row = 0; row < kTileEdge; ++row) {
                    constexpr uint32_t stride = 8;
                    const size_t offset = size_t(cardPixelOffset(slot, row)) * stride;
                    const auto bytes = std::span{hidden->radiosity->artifacts[atlas].bytes}.subspan(offset, kTileEdge * stride);
                    if (!std::ranges::all_of(bytes, [](uint8_t value) { return value == 0; })) {
                        return RHITestResult::fail("Retired Radiosity atlas tile retained stale lighting");
                    }
                }
            }
        }
        if (!executor.compile(gpu, graph, kAtlasEdge * 2, kAtlasEdge * 2, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("Card update graph resize: " + log);
        }
        const auto resized = runFrame("Graph resize", {1u, remaining, remaining}, remaining, std::nullopt);
        if (!resized) { return RHITestResult::fail(log); }
        const auto resizedStats = readSurfaceValue<std::array<uint32_t, 4>>(
            resized->radiosity->artifacts[kRadiosityUpdateStats].bytes, 0);
        if (resizedStats != std::array{remaining, remaining, remaining, kRadiosityCardBudget}) {
            return RHITestResult::fail("Graph resize did not reinitialize the Radiosity atlas");
        }

        constexpr uint32_t directBudget = 3;
        const auto* surfaceNode = graph.findNode(kPersistentSurface);
        auto surfaceProperties = surfaceNode->properties;
        surfaceProperties["maxDirectLightingCardsPerFrame"] = directBudget;
        surfaceProperties["objectCardRanges"] = true;
        if (!graph.setNodeProperties(surfaceNode->id, std::move(surfaceProperties)) ||
            !executor.compile(gpu, graph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("Could not compile the budgeted Surface Cache: " + log);
        }
        if (!runFrame("Initialize budgeted Surface Cache", {1u, remaining, remaining}, remaining, GDFUpdate::Full)) {
            return RHITestResult::fail(log);
        }
        auto editedLighting = renderWorld.lighting();
        editedLighting.lights.back().properties.intensity *= 2.0f;
        if (!renderWorld.setLighting(std::move(editedLighting))) {
            return RHITestResult::fail("Could not edit the point light for budgeted card updates");
        }
        for (uint32_t first = 0; first < remaining; first += directBudget) {
            const uint32_t end = std::min(first + directBudget, remaining);
            auto frame = captureFrame(inspector, executor, submission, log);
            if (!frame) { return RHITestResult::fail(log); }
            const auto& surface = frame->surface->artifacts;
            const auto stats = readSurfaceValue<std::array<uint32_t, 3>>(surface[kSurfaceUpdateStats].bytes, 0);
            if (stats != std::array{0u, 0u, end - first}) {
                return RHITestResult::fail("The direct lighting pass exceeded its budget or abandoned pending cards");
            }
            for (uint32_t slot = 0; slot < kPersistentCardCapacity; ++slot) {
                const auto flags = readSurfaceValue<uint32_t>(surface[kSurfaceUpdateFlags].bytes, slot);
                const uint32_t expected = slot >= first && slot < end ? kCardRelit | kCardLightingChanged : 0u;
                if (flags != expected) { return RHITestResult::fail("Direct relight and indirect reset advanced on different tiles"); }
            }
            if (end == remaining) {
                if (auto message = compareSurfaceUpdate(*frame, stats, remaining); !message.empty()) {
                    return RHITestResult::fail("The budgeted atlas did not converge to a full update: " + message);
                }
            }
        }
        if (!runFrame("Idle after draining the direct relight budget", {0u, 0u, 0u}, remaining)) {
            return RHITestResult::fail(log);
        }

        // Verify view-prioritized budgeted Surface Cache direct lighting and Radiosity burst budget on sun rotation.
        constexpr uint32_t kRadiosityBurstBudget = 12u;
        const auto* prioritizedSurfaceNode = graph.findNode(kPersistentSurface);
        auto prioritizedSurfaceProps = prioritizedSurfaceNode->properties;
        prioritizedSurfaceProps["prioritizeDirectLightingByView"] = true;
        const auto* persistentRadiosityNode = graph.findNode(kPersistentRadiosity);
        auto burstRadiosityProps = persistentRadiosityNode->properties;
        burstRadiosityProps["lightingBurstMaxCardsPerFrame"] = kRadiosityBurstBudget;
        if (!graph.setNodeProperties(prioritizedSurfaceNode->id, std::move(prioritizedSurfaceProps)) ||
            !graph.setNodeProperties(persistentRadiosityNode->id, std::move(burstRadiosityProps)) ||
            !executor.compile(gpu, graph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("Could not compile prioritized Surface Cache and burst Radiosity: " + log);
        }
        camera.eye = {0.18f, 1.27f, 2.2f};
        camera.center = {0.18f, 1.27f, 1.2f};
        if (!view.setCamera(camera)) {
            return RHITestResult::fail("Could not aim camera at emitter for view-prioritized direct lighting test");
        }
        if (!runFrame("Initialize view-prioritized budgeted Surface Cache", {1u, remaining, remaining}, remaining, GDFUpdate::Full)) {
            return RHITestResult::fail(log);
        }
        editedLighting = renderWorld.lighting();
        editedLighting.lights.back().properties.intensity *= 0.5f;
        if (!renderWorld.setLighting(std::move(editedLighting))) {
            return RHITestResult::fail("Could not edit the point light for view-prioritized direct lighting");
        }
        for (uint32_t step = 0; step * directBudget < remaining; ++step) {
            auto frame = captureFrame(inspector, executor, submission, log);
            if (!frame) { return RHITestResult::fail(log); }
            const auto& surface = frame->surface->artifacts;
            const auto stats = readSurfaceValue<std::array<uint32_t, 3>>(surface[kSurfaceUpdateStats].bytes, 0);
            const uint32_t expectedCount = std::min(directBudget, remaining - step * directBudget);
            if (stats != std::array{0u, 0u, expectedCount}) {
                return RHITestResult::fail("View-prioritized direct lighting did not respect its card budget");
            }
            if (step == 0u) {
                uint32_t emitterRelit = 0u;
                for (uint32_t slot = 0; slot < remaining; ++slot) {
                    const auto flags = readSurfaceValue<uint32_t>(surface[kSurfaceUpdateFlags].bytes, slot);
                    if ((flags & kCardRelit) == 0u) { continue; }
                    const auto card = readSurfaceValue<CapturedCard>(surface[kCardRecords].bytes, slot);
                    if (card.metadata[0] == uint32_t(emitter)) { ++emitterRelit; }
                }
                if (emitterRelit != directBudget) {
                    return RHITestResult::fail("View-prioritized direct lighting did not prioritize closer emitter cards first");
                }
            }
            if ((step + 1u) * directBudget >= remaining) {
                if (auto message = compareSurfaceUpdate(*frame, stats, remaining); !message.empty()) {
                    return RHITestResult::fail("View-prioritized budgeted atlas did not converge to a full update: " + message);
                }
            }
        }
        world.sun.enabled = true;
        world.sun.illuminance = 4.0f;
        world.sun.direction = {0.0f, -0.8f, -0.6f};
        if (!renderWorld.setWorldEnvironment(world)) {
            return RHITestResult::fail("Could not enable sun for Radiosity burst test");
        }
        executor.setDebugObserver(nullptr);
        for (uint32_t i = 0; i < 6; ++i) {
            if (const auto result = executor.execute(submission); !result) {
                return RHITestResult::fail("Warmup frame for Radiosity burst failed: " + std::string(render::resultToString(result)));
            }
            if (!executor.waitForSubmittedWork()) { return RHITestResult::fail("Could not wait for Radiosity warmup frame"); }
        }
        executor.setDebugObserver(&inspector);
        world.sun.direction = {0.4f, -0.6f, -0.6928203f};
        if (!renderWorld.setWorldEnvironment(world)) {
            return RHITestResult::fail("Could not rotate sun for Radiosity burst test");
        }
        const auto burstFrame = captureFrame(inspector, executor, submission, log);
        if (!burstFrame) { return RHITestResult::fail(log); }
        const auto burstStats = readSurfaceValue<std::array<uint32_t, 4>>(
            burstFrame->radiosity->artifacts[kRadiosityUpdateStats].bytes, 0);
        if (burstStats[0] != kRadiosityBurstBudget || burstStats[1] != 0u || burstStats[3] != kRadiosityBurstBudget) {
            return RHITestResult::fail("Radiosity failed to burst card update budget during smooth sun rotation: " +
                nlohmann::json(burstStats).dump());
        }
        executor.setDebugObserver(nullptr);
        for (uint32_t i = 0; i < 28; ++i) {
            if (const auto result = executor.execute(submission); !result) {
                return RHITestResult::fail("Decay frame for Radiosity burst failed: " + std::string(render::resultToString(result)));
            }
            if (!executor.waitForSubmittedWork()) { return RHITestResult::fail("Could not wait for Radiosity decay frame"); }
        }
        executor.setDebugObserver(&inspector);
        const auto steady = captureFrame(inspector, executor, submission, log);
        if (!steady) { return RHITestResult::fail(log); }
        const auto steadyStats = readSurfaceValue<std::array<uint32_t, 4>>(
            steady->radiosity->artifacts[kRadiosityUpdateStats].bytes, 0);
        if (steadyStats[3] != kRadiosityCardBudget) {
            return RHITestResult::fail("Radiosity burst budget failed to decay back to base maxCardsPerFrame when sun stopped: " +
                nlohmann::json(steadyStats).dump());
        }
        if (validation.failed()) {
            return RHITestResult::fail("Persistent card Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass("Sun edits reuse GDF pages and relight current cards while indirect history advances within its budget. "
            "Dense Radiosity traces on reset, and retired persistent tiles clear.");
    }

private:
    template<class RunFrame>
    static RHITestResult checkRectDiffuse(render::RenderWorld& world, scene::SceneEntity receiver,
        const CardUpdateFrame& initial, const RunFrame& runFrame, const std::filesystem::path& imagePath,
        std::string& log)
    {
        using FloatPixel = std::array<float, 4>;
        using HalfPixel = std::array<uint16_t, 4>;
        using BytePixel = std::array<uint8_t, 4>;
        constexpr float kPi = 3.14159265358979323846f;
        const auto& atlas = initial.surface->artifacts;
        uint32_t slot = 0;
        CapturedCard card;
        for (; slot < kPersistentResidentCards; ++slot) {
            card = readSurfaceValue<CapturedCard>(atlas[kCardRecords].bytes, slot);
            if (card.metadata[0] == uint32_t(receiver) && card.axisZ[2] > 0.9999f) { break; }
        }
        if (slot == kPersistentResidentCards) { return RHITestResult::fail("Missing receiver card facing +Z"); }
        const size_t pixelIndex = tileCenter(slot);
        const auto encodedDepth = readSurfaceValue<uint16_t>(atlas[3].bytes, pixelIndex);
        if (encodedDepth == UINT16_MAX) { return RHITestResult::fail("Offscreen receiver card center has no coverage"); }
        const auto position = cardCenterWorldPosition(card, encodedDepth);
        const auto normal = readSurfaceValue<BytePixel>(atlas[1].bytes, pixelIndex);
        const float normalX = float(normal[0]) * (2.0f / 255.0f) - 1.0f;
        const float normalY = float(normal[1]) * (2.0f / 255.0f) - 1.0f;
        const float receiverCosine = std::sqrt(1.0f - normalX * normalX - normalY * normalY);
        const auto checkEnergy = [&](const CardUpdateFrame& frame, float expected) -> std::string {
            const auto& surface = frame.surface->artifacts;
            const auto& radiosity = frame.radiosity->artifacts;
            const auto irradiance = readSurfaceValue<FloatPixel>(surface[kSurfaceDirectIrradiance].bytes, pixelIndex);
            const auto albedo = readSurfaceValue<BytePixel>(surface[0].bytes, pixelIndex);
            const auto emission = readSurfaceValue<HalfPixel>(surface[2].bytes, pixelIndex);
            const auto outgoing = readSurfaceValue<HalfPixel>(surface[kSurfaceLighting].bytes, pixelIndex);
            const auto indirect = readSurfaceValue<HalfPixel>(radiosity[0].bytes, pixelIndex);
            const auto combined = readSurfaceValue<HalfPixel>(radiosity[1].bytes, pixelIndex);
            for (size_t channel = 0; channel < 3; ++channel) {
                if (!(std::abs(irradiance[channel] - expected) <= 0.002f * std::max(1.0f, expected))) {
                    return std::format("Receiver irradiance channel {} is {}, expected {}",
                        channel, irradiance[channel], expected);
                }
                const float encoded = float(albedo[channel]) / 255.0f;
                const float response = encoded * encoded / kPi;
                const float emitted = halfToFloat(emission[channel]);
                const float direct = irradiance[channel] * response + emitted;
                const float total = direct + halfToFloat(indirect[channel]) * response;
                if (!(std::abs(halfToFloat(outgoing[channel]) - direct) < 0.002f &&
                    std::abs(halfToFloat(combined[channel]) - total) < 0.002f)) {
                    return "Rect irradiance and the card material response disagree in Surface Cache or Radiosity";
                }
            }
            return {};
        };
        if (const auto message = checkEnergy(initial, 0.0f); !message.empty()) {
            return RHITestResult::fail("Before adding a rectangle. " + message);
        }

        scene::RectLight light;
        light.position = {position[0], position[1], position[2] + 1.0f};
        light.direction = {0.0f, 0.0f, -1.0f};
        light.width = light.height = 2.0f;
        light.luminance = 1.0f;
        scene::LightingSettings lighting = world.lighting();
        struct LightEdit {
            const char* name;
            float width, range, direction, distance;
            uint32_t count;
        };
        const LightEdit edits[]{
            {"Enable Rect", 2.0f, 0.0f, -1.0f, 1.0f, 1u},
            {"Add overlapping Rect", 2.0f, 0.0f, -1.0f, 1.0f, 2u},
            {"Resize and move Rect", 1.0f, 2.0f, -1.0f, 1.5f, 1u},
            {"Exclude receiver by range", 1.0f, 1.0f, -1.0f, 1.5f, 1u},
            {"Rotate Rect away", 1.0f, 2.0f, 1.0f, 1.5f, 1u},
            {"Restore Rect face", 1.0f, 2.0f, -1.0f, 1.5f, 1u},
            {"Disable Rect", 1.0f, 2.0f, -1.0f, 1.5f, 0u},
        };
        for (const auto& edit : edits) {
            light.width = edit.width;
            light.range = edit.range;
            light.direction.z = edit.direction;
            light.position.z = position[2] + edit.distance;
            light.enabled = edit.count != 0;
            lighting.rectLights.assign(std::max(1u, edit.count), light);
            if (!world.setLighting(lighting)) {
                return RHITestResult::fail(std::string("Could not apply Rect light edit ") + edit.name);
            }
            auto frame = runFrame(edit.name, {0u, 0u, kPersistentResidentCards});
            if (!frame) { return RHITestResult::fail(log); }
            if (const auto message = checkCardFlags(*frame, kPersistentResidentCards, receiver,
                    kCardRelit | kCardLightingChanged, kCardRelit | kCardLightingChanged); !message.empty()) {
                return RHITestResult::fail(std::string(edit.name) + ". " + message);
            }
            const auto resets = readSurfaceValue<std::array<uint32_t, 4>>(
                frame->radiosity->artifacts[kRadiosityUpdateStats].bytes, 0)[1];
            if (resets != kPersistentResidentCards) {
                return RHITestResult::fail(std::string(edit.name) + " failed to reset the resident indirect history");
            }
            const float cosineIntegral = centeredRectCosineIntegral(edit.width / 2.0f,
                light.height / 2.0f, edit.distance);
            const float fade = edit.range == 0.0f ? 1.0f :
                std::max(0.0f, 1.0f - std::pow(edit.distance / edit.range, 4.0f));
            const float expected = edit.direction < 0.0f
                ? float(edit.count) * light.luminance * cosineIntegral * receiverCosine * fade : 0.0f;
            if (const auto message = checkEnergy(*frame, expected); !message.empty()) {
                return RHITestResult::fail(std::string(edit.name) + ". " + message);
            }
            if (edit.count == 2) {
                // Display irradiance on the left and outgoing Surface Cache radiance on the right.
                const auto& surface = frame->surface->artifacts;
                std::vector<uint8_t> pixels(kAtlasPixels * 2 * 4, 255);
                const auto display = [](float value) {
                    return static_cast<uint8_t>(std::lround(255.0f * std::sqrt(std::clamp(value, 0.0f, 1.0f))));
                };
                for (size_t index = 0; index < kAtlasPixels; ++index) {
                    const size_t offset = (index + index / kAtlasEdge * kAtlasEdge) * 4;
                    const auto direct = readSurfaceValue<FloatPixel>(surface[kSurfaceDirectIrradiance].bytes, index);
                    const auto outgoing = readSurfaceValue<HalfPixel>(surface[kSurfaceLighting].bytes, index);
                    for (size_t channel = 0; channel < 3; ++channel) {
                        pixels[offset + channel] = display(direct[channel] / edit.count);
                        pixels[offset + kAtlasEdge * 4 + channel] = display(halfToFloat(outgoing[channel]));
                    }
                }
                if (!saveRgba8Png(imagePath, pixels.data(), kAtlasEdge * 2, kAtlasEdge, log)) {
                    return RHITestResult::fail(log);
                }
            }
        }
        const auto settled = runFrame("Idle after disabling Rect", {0u, 0u, 0u});
        if (!settled) { return RHITestResult::fail(log); }
        if (const auto message = checkEnergy(*settled, 0.0f); !message.empty()) {
            return RHITestResult::fail(message);
        }
        return RHITestResult::pass("Offscreen rectangular emitters match analytical irradiance, material response, and persistent history edits.");
    }

    template<class RunFrame>
    static RHITestResult checkRectReGIR(render::RenderWorld& world, scene::SceneEntity receiver,
        const CardUpdateFrame& initial, const RunFrame& runFrame, const std::filesystem::path& imagePath,
        std::string& log)
    {
        using render::color::RGB;
        using Pixel = std::array<float, 4>;
        constexpr uint32_t kLightsPerColor = 48u;
        constexpr uint32_t kRefreshSweeps = 4u;
        static_assert(kPersistentResidentCards % kRectReGIRTestRefreshCards == 0u);
        constexpr uint32_t kRefreshFrames = kRefreshSweeps * kPersistentResidentCards / kRectReGIRTestRefreshCards;
        constexpr uint32_t kRefreshFlags = kCardRelit | render::kLumenCardStochasticRelit;
        constexpr uint32_t kResetFlags = kRefreshFlags | kCardLightingChanged | render::kLumenCardResetStochasticLighting;
        std::array<uint32_t, kPersistentCardCapacity> batchCounts{};
        const auto checkHistory = [&](const CardUpdateFrame& state) -> std::string {
            const auto& resources = state.surface->artifacts;
            const auto& history = resources[kSurfaceStochasticHistory].bytes;
            for (uint32_t tile = 0; tile < kPersistentCardCapacity; ++tile) {
                for (uint32_t y = 0; y < kTileEdge; ++y) {
                    const uint32_t offset = cardPixelOffset(tile, y);
                    for (uint32_t x = 0; x < kTileEdge; ++x) {
                        const auto index = offset + x;
                        const bool covered = readSurfaceValue<uint16_t>(resources[3].bytes, index) != UINT16_MAX;
                        const float expectedCount = covered ? float(batchCounts[tile]) : 0.0f;
                        const auto pixel = readSurfaceValue<Pixel>(history, index);
                        if (pixel[3] != expectedCount || (expectedCount == 0.0f && pixel != Pixel{})) {
                            return std::format("Stochastic Rect history count at tile {} is {}, expected {}",
                                tile, pixel[3], expectedCount);
                        }
                    }
                }
            }
            return {};
        };
        if (const auto message = checkHistory(initial); !message.empty()) { return RHITestResult::fail(message); }
        const auto& atlas = initial.surface->artifacts;
        uint32_t slot = 0u;
        CapturedCard card;
        for (; slot < kPersistentResidentCards; ++slot) {
            card = readSurfaceValue<CapturedCard>(atlas[kCardRecords].bytes, slot);
            if (card.metadata[0] == uint32_t(receiver) && card.axisZ[2] > 0.9999f) { break; }
        }
        if (slot == kPersistentResidentCards) { return RHITestResult::fail("Missing the ReGIR receiver card facing +Z"); }
        const size_t center = tileCenter(slot);
        const auto encodedDepth = readSurfaceValue<uint16_t>(atlas[3].bytes, center);
        if (encodedDepth == UINT16_MAX) { return RHITestResult::fail("The ReGIR receiver center has no coverage"); }
        const auto position = cardCenterWorldPosition(card, encodedDepth);
        auto lighting = world.lighting();
        for (size_t channel = 0; channel < 3; ++channel) {
            RGB primary{};
            primary[channel] = 1.0f;
            const float workingLuminance = render::color::luminance(render::color::fromLinearRec709(primary));
            scene::RectLight light;
            light.position = {position[0], position[1], position[2] + 1.0f};
            light.direction = {0.0f, 0.0f, -1.0f};
            light.width = light.height = 2.0f;
            light.color = {primary[0], primary[1], primary[2]};
            light.luminance = 0.025f / (float(kLightsPerColor) * workingLuminance);
            lighting.rectLights.insert(lighting.rectLights.end(), kLightsPerColor, light);
            // The global proposal sees the same power here, but these lights cannot reach the card.
            light.position.x += 100.0f;
            light.range = 1.0f;
            lighting.rectLights.insert(lighting.rectLights.end(), kLightsPerColor, light);
        }
        if (!world.setLighting(lighting)) { return RHITestResult::fail("Could not apply the many-Rect fixture"); }
        const auto frame = runFrame("Sample many Rects", {0u, 0u, kPersistentResidentCards},
            kPersistentResidentCards, std::nullopt, false);
        if (!frame) { return RHITestResult::fail(log); }
        if (const auto message = checkCardFlags(*frame, kPersistentResidentCards, receiver, kResetFlags, kResetFlags);
            !message.empty()) { return RHITestResult::fail(message); }
        std::fill_n(batchCounts.begin(), kPersistentResidentCards, 1u);
        if (const auto message = checkHistory(*frame); !message.empty()) { return RHITestResult::fail(message); }
        const auto& sampled = frame->surface->artifacts[kSurfaceDirectIrradiance].bytes;
        const auto& exact = frame->fullSurface->artifacts[kSurfaceDirectIrradiance].bytes;
        const auto decode = [](Pixel value) { return render::color::toLinearRec709({value[0], value[1], value[2]}); };
        std::array<double, 3> sampledEnergy{}, exactEnergy{};
        double firstSquaredError = 0.0;
        uint32_t covered = 0u;
        uint32_t lit = 0u;
        constexpr uint32_t kPreviewWidth = 3u * kTileEdge;
        std::vector<uint8_t> pixels(kPreviewWidth * kTileEdge * 4, 255u);
        const auto display = [](float value) {
            return static_cast<uint8_t>(std::lround(255.0f * std::sqrt(std::clamp(value, 0.0f, 1.0f))));
        };
        for (uint32_t y = 0; y < kTileEdge; ++y) {
            for (uint32_t x = 0; x < kTileEdge; ++x) {
                const size_t index = cardPixelOffset(slot, y) + x;
                if (readSurfaceValue<uint16_t>(atlas[3].bytes, index) == UINT16_MAX) { continue; }
                ++covered;
                const auto estimate = decode(readSurfaceValue<Pixel>(sampled, index));
                const auto reference = decode(readSurfaceValue<Pixel>(exact, index));
                const float tolerance = *std::ranges::max_element(estimate) * 0.0001f;
                if (std::ranges::count_if(estimate, [=](float value) { return value > tolerance; }) > kRectReGIRTestSamples) {
                    return RHITestResult::fail("A ReGIR texel accumulated more light colors than its draw budget");
                }
                lit += tolerance > 0.0f ? 1u : 0u;
                const size_t offset = (size_t(y) * kPreviewWidth + x) * 4;
                for (size_t channel = 0; channel < 3; ++channel) {
                    if (!(std::isfinite(estimate[channel]) && reference[channel] > 0.0f)) {
                        return RHITestResult::fail("Invalid ReGIR estimate or unlit exact receiver");
                    }
                    sampledEnergy[channel] += estimate[channel];
                    exactEnergy[channel] += reference[channel];
                    const double relativeError = double(estimate[channel]) / reference[channel] - 1.0;
                    firstSquaredError += relativeError * relativeError;
                    pixels[offset + channel] = display(estimate[channel]);
                    pixels[offset + 2u * kTileEdge * 4 + channel] = display(reference[channel]);
                }
            }
        }
        if (covered < kTileEdge * kTileEdge / 2 || lit * 10u < covered * 9u) {
            return RHITestResult::fail(std::format("ReGIR lit {} of {} covered receiver texels", lit, covered));
        }
        double maxRelativeError = 0.0;
        for (size_t channel = 0; channel < sampledEnergy.size(); ++channel) {
            maxRelativeError = std::max(maxRelativeError, std::abs(sampledEnergy[channel] / exactEnergy[channel] - 1.0));
        }
        if (maxRelativeError > 0.30) {
            return RHITestResult::fail(std::format("Sampled Rect irradiance differs from the exact sum by {:.1f}%",
                maxRelativeError * 100.0));
        }
        const auto sameTile = [](const auto& before, const auto& after, uint32_t tile, size_t stride) {
            for (uint32_t y = 0; y < kTileEdge; ++y) {
                const size_t offset = cardPixelOffset(tile, y) * stride;
                if (std::memcmp(before.bytes.data() + offset, after.bytes.data() + offset, kTileEdge * stride) != 0) {
                    return false;
                }
            }
            return true;
        };
        auto accumulated = frame;
        std::array<bool, kPersistentCardCapacity> indirectRefreshed{};
        uint32_t indirectUnscheduledRelights = 0u;
        for (uint32_t i = 0; i < kRefreshFrames; ++i) {
            auto next = runFrame("Refresh stochastic direct lighting", {0u, 0u, kRectReGIRTestRefreshCards},
                kPersistentResidentCards, std::nullopt, false);
            if (!next) { return RHITestResult::fail(log); }
            const auto& before = accumulated->surface->artifacts;
            const auto& after = next->surface->artifacts;
            uint32_t refreshed = 0u;
            for (uint32_t tile = 0; tile < kPersistentCardCapacity; ++tile) {
                const auto flags = readSurfaceValue<uint32_t>(after[kSurfaceUpdateFlags].bytes, tile);
                if (tile < kPersistentResidentCards && flags == kRefreshFlags) {
                    ++batchCounts[tile];
                    ++refreshed;
                    continue;
                }
                if (flags != 0u) { return RHITestResult::fail("Stochastic refresh requested a capture or history reset"); }
                for (size_t resource : {kSurfaceLighting, kSurfaceDirectIrradiance, kSurfaceStochasticHistory}) {
                    const size_t stride = resource == kSurfaceLighting ? sizeof(std::array<uint16_t, 4>) : sizeof(Pixel);
                    if (!sameTile(before[resource], after[resource], tile, stride)) {
                        return RHITestResult::fail("A tile outside the stochastic refresh budget changed");
                    }
                }
            }
            if (refreshed != kRectReGIRTestRefreshCards) {
                return RHITestResult::fail("Stochastic direct refresh did not respect its own card budget");
            }
            if (const auto message = checkHistory(*next); !message.empty()) { return RHITestResult::fail(message); }
            if (const auto message = checkRadiositySchedule(*accumulated, *next, indirectRefreshed,
                    &indirectUnscheduledRelights); !message.empty()) {
                return RHITestResult::fail(message);
            }
            accumulated = std::move(next);
        }
        if (!std::ranges::all_of(std::span(batchCounts).first(kPersistentResidentCards),
                [](uint32_t count) { return count == 1u + kRefreshSweeps; })) {
            return RHITestResult::fail("Stochastic direct refresh did not revisit every resident tile each sweep");
        }
        const auto& converged = accumulated->surface->artifacts[kSurfaceDirectIrradiance].bytes;
        double accumulatedSquaredError = 0.0;
        for (uint32_t y = 0; y < kTileEdge; ++y) {
            for (uint32_t x = 0; x < kTileEdge; ++x) {
                const auto index = cardPixelOffset(slot, y) + x;
                if (readSurfaceValue<uint16_t>(atlas[3].bytes, index) == UINT16_MAX) { continue; }
                const auto estimate = decode(readSurfaceValue<Pixel>(converged, index));
                const auto reference = decode(readSurfaceValue<Pixel>(exact, index));
                const size_t offset = (size_t(y) * kPreviewWidth + x + kTileEdge) * 4u;
                for (size_t channel = 0; channel < estimate.size(); ++channel) {
                    const double relativeError = double(estimate[channel]) / reference[channel] - 1.0;
                    accumulatedSquaredError += relativeError * relativeError;
                    pixels[offset + channel] = display(estimate[channel]);
                }
            }
        }
        if (!(accumulatedSquaredError < firstSquaredError * 0.65)) {
            return RHITestResult::fail("Stochastic direct history did not reduce error against the exact Rect sum");
        }
        if (!saveRgba8Png(imagePath, pixels.data(), kPreviewWidth, kTileEdge, log)) { return RHITestResult::fail(log); }

        const auto environmentBeforeSun = world.worldEnvironment();
        auto sunLighting = environmentBeforeSun;
        sunLighting.sun.direction = {0.0f, 0.0f, -1.0f};
        sunLighting.sun.illuminance = 1.0f;
        sunLighting.sun.enabled = true;
        if (!world.setWorldEnvironment(sunLighting)) { return RHITestResult::fail("Could not enable the fixture Sun"); }
        const auto sunRelit = runFrame("Relight deterministic Sun lighting", {0u, 0u, kPersistentResidentCards},
            kPersistentResidentCards, std::nullopt, false);
        if (!sunRelit) { return RHITestResult::fail(log); }
        const auto& beforeSunHistory = accumulated->surface->artifacts[kSurfaceStochasticHistory];
        const auto& afterSunHistory = sunRelit->surface->artifacts[kSurfaceStochasticHistory];
        uint32_t sunRefreshes = 0u;
        for (uint32_t tile = 0; tile < kPersistentResidentCards; ++tile) {
            const auto flags = readSurfaceValue<uint32_t>(sunRelit->surface->artifacts[kSurfaceUpdateFlags].bytes, tile);
            if (flags == kRefreshFlags) {
                ++sunRefreshes;
                ++batchCounts[tile];
            } else if (flags != kCardRelit || !sameTile(beforeSunHistory, afterSunHistory, tile, sizeof(Pixel))) {
                return RHITestResult::fail("Deterministic Sun relighting discarded accumulated Rect history");
            }
        }
        if (sunRefreshes != kRectReGIRTestRefreshCards) {
            return RHITestResult::fail("Deterministic Sun relighting suppressed the independent stochastic budget");
        }
        if (const auto message = checkHistory(*sunRelit); !message.empty()) { return RHITestResult::fail(message); }
        const auto directAfterSun = readSurfaceValue<Pixel>(sunRelit->surface->artifacts[kSurfaceDirectIrradiance].bytes, center);
        const auto exactAfterSun = readSurfaceValue<Pixel>(sunRelit->fullSurface->artifacts[kSurfaceDirectIrradiance].bytes, center);
        const auto directBeforeSun = readSurfaceValue<Pixel>(converged, center);
        const auto exactBeforeSun = readSurfaceValue<Pixel>(exact, center);
        const auto rectBeforeSun = readSurfaceValue<Pixel>(beforeSunHistory.bytes, center);
        const auto rectAfterSun = readSurfaceValue<Pixel>(afterSunHistory.bytes, center);
        for (size_t channel = 0; channel < 3; ++channel) {
            const float delta = (directAfterSun[channel] - rectAfterSun[channel]) -
                (directBeforeSun[channel] - rectBeforeSun[channel]);
            const float expected = exactAfterSun[channel] - exactBeforeSun[channel];
            if (!(expected > 0.01f && std::abs(delta - expected) < 0.0001f)) {
                return RHITestResult::fail("The deterministic Sun edit did not immediately reach the lit receiver");
            }
        }
        if (const auto message = checkRadiositySchedule(*accumulated, *sunRelit, indirectRefreshed,
                &indirectUnscheduledRelights); !message.empty()) {
            return RHITestResult::fail(message);
        }
        if (!world.setWorldEnvironment(environmentBeforeSun)) {
            return RHITestResult::fail("Could not restore the disabled fixture Sun");
        }

        for (auto& light : lighting.rectLights) { light.luminance *= 0.5f; }
        if (!world.setLighting(lighting)) { return RHITestResult::fail("Could not dim the many-Rect fixture"); }
        const auto dimmed = runFrame("Relight with a new Rect grid", {0u, 0u, kPersistentResidentCards},
            kPersistentResidentCards, std::nullopt, false);
        if (!dimmed) { return RHITestResult::fail(log); }
        if (const auto message = checkCardFlags(*dimmed, kPersistentResidentCards, receiver, kResetFlags, kResetFlags);
            !message.empty()) { return RHITestResult::fail(message); }
        std::fill_n(batchCounts.begin(), kPersistentResidentCards, 1u);
        if (const auto message = checkHistory(*dimmed); !message.empty()) { return RHITestResult::fail(message); }
        lighting.rectLights.resize(1);
        if (!world.setLighting(lighting)) { return RHITestResult::fail("Could not reduce the fixture to one Rect"); }
        const auto small = runFrame("Use the exact small-light path", {0u, 0u, kPersistentResidentCards});
        if (!small) { return RHITestResult::fail(log); }
        batchCounts.fill(0u);
        if (const auto message = checkHistory(*small); !message.empty()) { return RHITestResult::fail(message); }
        if (readSurfaceValue<Pixel>(small->surface->artifacts[kSurfaceDirectIrradiance].bytes, center)[0] <= 0.0f) {
            return RHITestResult::fail("The remaining Rect failed to light the receiver");
        }
        lighting.rectLights.front().enabled = false;
        if (!world.setLighting(lighting)) { return RHITestResult::fail("Could not disable the remaining Rect"); }
        const auto off = runFrame("Clear Rect lighting", {0u, 0u, kPersistentResidentCards});
        if (!off) { return RHITestResult::fail(log); }
        if (const auto message = checkHistory(*off); !message.empty()) { return RHITestResult::fail(message); }
        if (off->surface->artifacts[kSurfaceDirectIrradiance].bytes != atlas[kSurfaceDirectIrradiance].bytes) {
            return RHITestResult::fail("Disabled Rect left stale irradiance on the cards");
        }
        if (!runFrame("Idle after clearing Rect lighting", {0u, 0u, 0u})) { return RHITestResult::fail(log); }
        const auto summary = std::format("{} ReGIR draws light {} of {} covered texels with {} Rects. "
            "{} batches reduce relative RMS error from {:.3f} to {:.3f}.", kRectReGIRTestSamples, lit, covered,
            kLightsPerColor * 6, 1u + kRefreshSweeps, std::sqrt(firstSquaredError / (3.0 * covered)),
            std::sqrt(accumulatedSquaredError / (3.0 * covered)));
        spdlog::info("[LumenRectReGIR] {}", summary);
        return RHITestResult::pass(summary);
    }

    Mode mode_;
    static constexpr std::string_view kGdfPass = "GDF";
    static constexpr uint32_t kGdfResolution = 84;

    static bool makeGraph(render::RenderGraph& graph, const std::vector<std::string>& fields,
        const std::vector<std::string>& cards, bool testReGIR)
    {
        using render::makeRenderGraphFieldName;
        const auto edge = [&](std::string_view from, std::string_view source, std::string_view to, std::string_view target) {
            return graph.addEdge(makeRenderGraphFieldName(from, source), makeRenderGraphFieldName(to, target));
        };
        if (!graph.addNode("GlobalDistanceFieldPagesPass", std::string(kGdfPass), {{"distanceFieldPaths", fields},
                {"center", {0.0, 0.5, 0.65}}, {"extent", 2.2}, {"resolution", kGdfResolution}, {"maxPhysicalPages", 1728},
                {"quantized", true}, {"buildObjectGrid", true}, {"persistentPages", true}})) { return false; }
        for (const auto name : {kFullSurface, kPersistentSurface}) {
            render::RenderGraphProperties properties{{"meshCardPaths", cards},
                    {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                    {"exportDirectIrradiance", true}, {"persistentCards", name == kPersistentSurface}};
            if (testReGIR) {
                const bool persistent = name == kPersistentSurface;
                properties["rectLightSamples"] = persistent ? kRectReGIRTestSamples : 0u;
                if (persistent) {
                    properties["maxStochasticDirectLightingCardsPerFrame"] = kRectReGIRTestRefreshCards;
                }
            }
            if (!graph.addNode("LumenSurfaceCachePass", std::string(name), std::move(properties))) { return false; }
            for (const auto* input : {"pageTable", "pageAtlas", "coarseMip", "domain"}) {
                if (!edge(kGdfPass, input, name, input)) { return false; }
            }
        }
        constexpr std::array surfaceBindings{std::pair{"cards", "cards"}, std::pair{"scene", "cardScene"},
            std::pair{"depth", "cardDepth"}, std::pair{"lighting", "cardLighting"}, std::pair{"normal", "cardNormal"},
            std::pair{"albedo", "cardAlbedo"}, std::pair{"emissive", "cardEmissive"},
            std::pair{"directIrradiance", "cardDirectLighting"}};
        for (const auto name : {kPersistentRadiosity, kDenseRadiosity}) {
            const bool persistent = name == kPersistentRadiosity;
            if (!graph.addNode("LumenRadiosityPass", std::string(name), {{"atlasSize", kAtlasEdge},
                    {"tileResolution", kTileEdge}, {"maxTraceDistance", 4.0}, {"persistentCards", persistent},
                    {"maxCardsPerFrame", kRadiosityCardBudget}})) { return false; }
            for (const auto* input : {"pageTable", "pageAtlas", "coarseMip", "domain", "objectGrid", "objectGridScene"}) {
                if (!edge(kGdfPass, input, name, input)) { return false; }
            }
            const auto surface = persistent ? kPersistentSurface : kFullSurface;
            for (const auto& [source, target] : surfaceBindings) {
                if (!edge(surface, source, name, target)) { return false; }
            }
            if (!graph.markOutput(makeRenderGraphFieldName(name, "lighting"))) { return false; }
        }
        return graph.markOutput(makeRenderGraphFieldName(kFullSurface, "lighting")) &&
            edge(kPersistentSurface, "cardUpdates", kPersistentRadiosity, "cardUpdates");
    }

    static std::optional<CardUpdateFrame> captureFrame(CardUpdateInspector& inspector,
        render::RenderGraphExecutor& executor, const render::RenderGraphSubmitDesc& submission, std::string& log,
        bool captureStochasticHistory = false)
    {
        using render::makeRenderGraphFieldName;
        log.clear();
        constexpr uint32_t mipEdge = kGdfResolution / 4;
        const auto radiosityField = [](std::string_view name) { return makeRenderGraphFieldName(kPersistentRadiosity, name); };
        inspector.request = {{"method", "capture.batch"}, {"params", {
            {"batches", debug::DebugValue::array({
                {{"pass", kPersistentSurface}, {"resources", surfaceUpdateCaptures(kPersistentSurface, captureStochasticHistory)}},
                {{"pass", kFullSurface}, {"resources", surfaceUpdateCaptures(kFullSurface)}},
                {{"pass", kPersistentRadiosity}, {"resources", debug::DebugValue::array({
                    cardAtlasCapture(radiosityField("indirectIrradiance")), cardAtlasCapture(radiosityField("lighting")),
                    cardBufferCapture(radiosityField("updateStatistics"), 4),
                    cardBufferCapture(radiosityField("cardState"), 2 * kPersistentCardCapacity)})}},
                {{"pass", kDenseRadiosity}, {"resources", debug::DebugValue::array({
                    cardAtlasCapture(makeRenderGraphFieldName(kDenseRadiosity, "indirectIrradiance")),
                    cardAtlasCapture(makeRenderGraphFieldName(kDenseRadiosity, "traceRadiance"))})}},
                {{"pass", kGdfPass}, {"resources", debug::DebugValue::array({
                    cardBufferCapture(makeRenderGraphFieldName(kGdfPass, "updateStatistics"), 4),
                    {{"id", makeRenderGraphFieldName(kGdfPass, "coarseMip")},
                        {"roi", {{"x", 0}, {"y", 0}, {"width", mipEdge}, {"height", mipEdge}}},
                        {"slice", 0}, {"sliceCount", mipEdge}}})}},
            })},
        }}};
        if (const auto result = executor.execute(submission); !result) {
            log = std::string(render::resultToString(result));
            return std::nullopt;
        }
        if (!executor.waitForSubmittedWork()) { log = "Could not wait for the card update frame"; return std::nullopt; }
        inspector.runtime.poll();
        const auto& response = inspector.response;
        if (response.value("status", "") != "ok") { log = response.dump(); return std::nullopt; }
        auto& core = inspector.runtime.core();
        const auto& jobs = response.at("result").at("jobs");
        const auto read = [&](size_t index) {
            const auto id = jobs.at(index).at("job").get<std::string>();
            auto capture = core.completedCapture(id);
            if (!capture) { log = core.dispatch({{"method", "jobs.get"}, {"params", {{"job", id}}}}).dump(); }
            return capture;
        };
        auto surface = read(0);
        auto full = read(1);
        auto radiosity = read(2);
        auto denseRadiosity = read(3);
        auto gdf = read(4);
        if (!surface || !full || !radiosity || !denseRadiosity || !gdf) { return std::nullopt; }
        if (gdf->artifacts.size() != 2 || gdf->artifacts[0].bytes.size() != 4 * sizeof(uint32_t) ||
            gdf->artifacts[1].bytes.size() != size_t(mipEdge) * mipEdge * mipEdge) {
            log = "Unexpected persistent GDF readback layout";
            return std::nullopt;
        }
        return CardUpdateFrame{std::move(surface), std::move(full), std::move(radiosity), std::move(denseRadiosity),
            std::move(gdf)};
    }
};

METALLIC_REGISTER_RHI_TEST(LumenPersistentCardUpdateTest);

class LumenRadiositySkyTest final : public LumenPersistentCardUpdateTest {
public:
    LumenRadiositySkyTest() : LumenPersistentCardUpdateTest(Mode::Sky) {}
};

METALLIC_REGISTER_RHI_TEST(LumenRadiositySkyTest);

class LumenRectDiffuseTest final : public LumenPersistentCardUpdateTest {
public:
    LumenRectDiffuseTest() : LumenPersistentCardUpdateTest(Mode::RectDiffuse) {}
};

METALLIC_REGISTER_RHI_TEST(LumenRectDiffuseTest);

class LumenRectReGIRTest final : public LumenPersistentCardUpdateTest {
public:
    LumenRectReGIRTest() : LumenPersistentCardUpdateTest(Mode::RectReGIR) {}
};

METALLIC_REGISTER_RHI_TEST(LumenRectReGIRTest);

class LumenHardwareSurfaceCacheTest : public RHITest {
public:
    enum class Mode { Punctual, Rect, RectReGIR };

    explicit LumenHardwareSurfaceCacheTest(Mode mode, const char* testName) : mode_(mode)
    {
        name = testName;
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        bench::ValidationRecorder validation;
        const bool hardwareRect = mode_ != Mode::Punctual;
        auto device = bench::createTestDevice(context, {.applicationName = "Lumen hardware card reference",
            .enableValidation = context.enableValidation, .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true, .enableRayTracingAccelerationStructure = true, .enableRayQuery = true,
            .enableClusterAccelerationStructure = true, .validationSink = validation.sink()});
        if (hasError(device, Error::Unsupported)) {
            return RHITestResult::skip("Hardware card lighting requires scene acceleration structures and ray queries");
        }
        if (!device) { return RHITestResult::fail("Could not initialize the hardware card reference device"); }
        auto& gpu = **device;
        if (!gpu.capabilities().shaderStorageImageExtendedFormats) {
            return RHITestResult::skip("Hardware card lighting requires the R8 GDF and R16 depth storage formats");
        }

        const auto fixture = context.outputDirectory / "LumenHardwareLights.gltf";
        std::error_code copyError;
        std::filesystem::copy_file(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/SingleBounce.gltf", fixture,
            std::filesystem::copy_options::overwrite_existing, copyError);
        if (copyError) { return RHITestResult::fail("Could not copy the hardware shadow fixture: " + copyError.message()); }
        scene::SceneDocument document;
        if (!document.load(fixture)) { return RHITestResult::fail(document.lastLoadResult().error); }
        const auto receiver = document.objectForNode(0).entity();
        const auto blocker = document.objectForNode(2).entity();
        const auto blockerBetween = document.nodes()[2].worldMatrix;
        auto blockerAside = blockerBetween;
        blockerAside.a[12] += 1.3f;
        if (!document.setObjectVisible(document.objectForNode(1).entity(), false) ||
            !document.setObjectWorldMatrix(blocker, blockerAside)) {
            return RHITestResult::fail("Could not isolate the hardware shadow receiver");
        }

        std::string log;
        const auto field = context.outputDirectory / "LumenHardwareReceiver.meshdf";
        const auto receiverCards = context.outputDirectory / "LumenHardwareReceiver.meshcards";
        const auto blockerCards = context.outputDirectory / "LumenHardwareBlocker.meshcards";
        // Only the scene TLAS contains blocker triangles. A GDF shadow cannot pass this test.
        if (!writeAnalyticBoxField(field, document, log, 0) || !writeAnalyticBoxCards(receiverCards, document, 0, log) ||
            !writeAnalyticBoxCards(blockerCards, document, 2, log)) {
            return RHITestResult::fail(log);
        }
        RenderGraph graph;
        if (!graph.addNode("SceneAccelerationStructurePass", "SceneAS", {{"path", fixture.generic_string()},
                {"AsyncComputePreferred", false}, {"meshletNormalConeCull", false}}) ||
            !graph.addNode("GlobalDistanceFieldPagesPass", "GDF", {{"distanceFieldPaths", {field.generic_string()}},
                {"center", {0.0f, 0.5f, 0.65f}}, {"extent", 2.2f}, {"resolution", 84}, {"maxPhysicalPages", 1728},
                {"quantized", true}, {"persistentPages", true}}) ||
            !graph.addNode("LumenSurfaceCachePass", "SurfaceCache", {
                {"meshCardPaths", {receiverCards.generic_string(), blockerCards.generic_string()}},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"hardwarePunctualShadows", true}, {"exportDirectIrradiance", true}, {"persistentCards", true},
                {"maxDirectLightingCardsPerFrame", kCardsPerBox},
                {"hardwareRectShadows", hardwareRect}, {"rectLightSamples", mode_ == Mode::RectReGIR ? 1u : 0u},
                {"maxStochasticDirectLightingCardsPerFrame", hardwareRect ? kCardCount : 0u}}) ||
            !graph.addEdge("SceneAS.accelerationStructure", "SurfaceCache.accelerationStructure") ||
            !graph.markOutput("SurfaceCache.directIrradiance")) {
            return RHITestResult::fail("Could not configure the hardware Surface Cache graph");
        }
        for (const char* name : {"pageTable", "pageAtlas", "coarseMip", "domain"}) {
            if (!graph.addEdge(makeRenderGraphFieldName("GDF", name), makeRenderGraphFieldName("SurfaceCache", name))) {
                return RHITestResult::fail("Could not connect the Surface Cache GDF inputs");
            }
        }
        scene::PunctualLight point, spot;
        point.properties.intensityUnit = spot.properties.intensityUnit = scene::LightUnit::Candela;
        point.properties.intensity = 4.0;
        spot.properties.intensity = 8.0;
        point.properties.range = spot.properties.range = 4.0;
        point.position = float3(0.0f, 1.2f, 0.95f);
        spot.position = point.position;
        spot.properties.type = "spot";
        spot.properties.innerConeAngle = 0.35;
        spot.properties.outerConeAngle = 0.5;
        spot.direction = float3(0.0f, -0.8f, -0.6f);
        scene::LightingSettings lights;
        scene::RectLight rect;
        if (hardwareRect) {
            rect.position = point.position;
            rect.direction = spot.direction;
            rect.width = rect.height = 0.30f;
            const uint32_t rectCount = mode_ == Mode::RectReGIR ? 2u : 1u;
            rect.luminance = 30.0f / float(rectCount);
            lights.rectLights.assign(rectCount, rect);
        } else {
            lights.lights = {point, spot};
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment environment;
        environment.sun.enabled = environment.moon.enabled = false;
        if (!world.setWorldEnvironment(environment) || !world.setLighting(lights)) {
            return RHITestResult::fail("Could not configure the fixture lights");
        }
        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 3.0f};
        camera.orthographic = true;
        camera.orthoHeight = 1.25f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Invalid hardware shadow fixture camera");
        }

        CardUpdateInspector inspector;
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "SurfaceCache"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("SurfaceCache.directIrradiance"), cardAtlasCapture("SurfaceCache.depth"),
                cardBufferCapture("SurfaceCache.cards", kPersistentCardCapacity * sizeof(CapturedCard) / sizeof(uint32_t)),
                cardBufferCapture("SurfaceCache.cardUpdates", kPersistentCardCapacity)})}}})}}}};
        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        if (!executor.compile(gpu, graph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("Hardware card graph compile: " + log);
        }
        const RenderGraphSubmitDesc submission{.graphicsQueue = gpu.getQueue(QueueType::Graphics), .recordingWorkerLimit = 1};
        const auto capture = [&](std::string_view stage) -> CardCapture {
            log = std::string(stage);
            if (const auto result = executor.execute(submission); !result) {
                log += ": " + std::string(resultToString(result));
                return {};
            }
            if (!executor.waitForSubmittedWork()) { log += ": Could not wait for the GPU frame"; return {}; }
            inspector.runtime.poll();
            const auto& response = inspector.response;
            if (response.value("status", "") != "ok") { log += ": " + response.dump(); return {}; }
            const auto id = response.at("result").at("jobs").at(0).at("job").get<std::string>();
            auto result = inspector.runtime.core().completedCapture(id);
            if (!result || result->artifacts.size() != 4u ||
                result->artifacts[0].bytes.size() != kAtlasPixels * sizeof(Pixel) ||
                result->artifacts[1].bytes.size() != kAtlasPixels * sizeof(uint16_t) ||
                result->artifacts[2].bytes.size() != kPersistentCardCapacity * sizeof(CapturedCard) ||
                result->artifacts[3].bytes.size() != kPersistentCardCapacity * sizeof(uint32_t)) {
                log += ": Missing or invalid Surface Cache readback";
                return {};
            }
            return result;
        };

        const auto open = capture("Visible local lights");
        if (!open) { return RHITestResult::fail(log); }
        uint32_t receiverSlot = 0;
        for (; receiverSlot < kPersistentCardCapacity; ++receiverSlot) {
            const auto card = readSurfaceValue<CapturedCard>(open->artifacts[2].bytes, receiverSlot);
            if (card.metadata[0] == uint32_t(receiver) && card.axisZ[2] > 0.99f) { break; }
        }
        if (receiverSlot == kPersistentCardCapacity) { return RHITestResult::fail("Missing the receiver front card"); }
        const size_t texel = tileCenter(receiverSlot);
        const auto receiverDepth = readSurfaceValue<uint16_t>(open->artifacts[1].bytes, texel);
        if (receiverDepth == UINT16_MAX) { return RHITestResult::fail("The receiver center texel is uncovered"); }
        const auto center = cardCenterWorldPosition(
            readSurfaceValue<CapturedCard>(open->artifacts[2].bytes, receiverSlot), receiverDepth);
        const float3 toLight = point.position - float3(center[0], center[1], center[2]);
        const auto centerIrradiance = [&](const CardCapture& frame) {
            return readSurfaceValue<Pixel>(frame->artifacts[0].bytes, texel);
        };
        const auto matches = [&](const CardCapture& frame, float expected, float relativeTolerance = 0.025f) {
            const auto actual = centerIrradiance(frame);
            return std::ranges::all_of(std::span(actual).first<3>(), [=](float sample) {
                return std::abs(sample - expected) <= std::max(1e-5f, expected * relativeTolerance);
            });
        };
        if (hardwareRect) {
            const auto rectCapture = [&](std::string_view stage) -> CardCapture {
                // Include the two direct-light budgets, then allow the per-card estimate to settle.
                CardCapture result;
                for (uint32_t frame = 0; frame < 20u; ++frame) {
                    result = capture(stage);
                    if (!result) { return {}; }
                }
                return result;
            };
            // Area quadrature gives an independent irradiance reference for the unblocked Rect.
            constexpr uint32_t strata = 16u;
            const float3 right{1.0f, 0.0f, 0.0f};
            const float3 up = cross(right, rect.direction);
            float expected = 0.0f;
            for (uint32_t y = 0; y < strata; ++y) {
                for (uint32_t x = 0; x < strata; ++x) {
                    const float offsetX = ((float(x) + 0.5f) / strata - 0.5f) * rect.width;
                    const float offsetY = ((float(y) + 0.5f) / strata - 0.5f) * rect.height;
                    const float3 sample = toLight + right * offsetX + up * offsetY;
                    const float distanceSquared = dot(sample, sample);
                    expected += -dot(rect.direction, sample) * sample.z / (distanceSquared * distanceSquared);
                }
            }
            expected *= rect.luminance * float(lights.rectLights.size()) * rect.width * rect.height / float(strata * strata);
            const auto unblocked = rectCapture("Open Rect");
            if (!unblocked) { return RHITestResult::fail(log); }
            if (!matches(unblocked, expected, 0.12f)) {
                return RHITestResult::fail(std::format("Open Rect expected {} lx, observed {} lx",
                    expected, centerIrradiance(unblocked)[0]));
            }

            // The x edge intersects the Rect solid angle while the center ray is inside the blocker.
            auto blockerPartial = blockerBetween;
            constexpr float blockerHalfWidth = 0.55f;
            const float centerRayX = center[0] + toLight.x * ((blockerBetween.a[13] - center[1]) / toLight.y);
            blockerPartial.a[12] = centerRayX + blockerHalfWidth - 0.015f;
            if (!document.setObjectWorldMatrix(blocker, blockerPartial)) {
                return RHITestResult::fail("Could not move the TLAS-only blocker onto the Rect edge");
            }
            const auto partial = rectCapture("Partially blocked Rect");
            if (!partial) { return RHITestResult::fail(log); }
            const float partialIrradiance = centerIrradiance(partial)[0];
            if (!(partialIrradiance > 0.1f * expected && partialIrradiance < 0.9f * expected)) {
                return RHITestResult::fail(std::format("Partial Rect occlusion must retain a fraction of {} lx, observed {} lx",
                    expected, partialIrradiance));
            }

            if (!document.setObjectWorldMatrix(blocker, blockerBetween)) {
                return RHITestResult::fail("Could not move the TLAS-only blocker over the Rect");
            }
            const auto blocked = rectCapture("Fully blocked Rect");
            if (!blocked) { return RHITestResult::fail(log); }
            if (!matches(blocked, 0.0f)) {
                return RHITestResult::fail(std::format("Fully blocked Rect contributed {} lx", centerIrradiance(blocked)[0]));
            }

            auto blockerBeyond = blockerBetween;
            const float3 beyond = rect.position + 0.5f * toLight;
            blockerBeyond.a[12] = beyond.x;
            blockerBeyond.a[13] = beyond.y;
            blockerBeyond.a[14] = beyond.z;
            if (!document.setObjectWorldMatrix(blocker, blockerBeyond)) {
                return RHITestResult::fail("Could not move the blocker beyond the Rect");
            }
            const auto restored = rectCapture("Rect with the blocker beyond the light");
            if (!restored) { return RHITestResult::fail(log); }
            if (!matches(restored, expected, 0.12f)) {
                return RHITestResult::fail(std::format("A blocker beyond the Rect changed receiver irradiance to {} lx",
                    centerIrradiance(restored)[0]));
            }

            for (auto& light : lights.rectLights) { light.direction = -rect.direction; }
            if (!world.setLighting(lights)) { return RHITestResult::fail("Could not turn the Rect away"); }
            const auto dark = rectCapture("Back of Rect");
            if (!dark) { return RHITestResult::fail(log); }
            if (!matches(dark, 0.0f)) {
                return RHITestResult::fail(std::format("A backfacing Rect contributed {} lx", centerIrradiance(dark)[0]));
            }
            if (validation.failed()) {
                return RHITestResult::fail("Hardware Rect Vulkan validation: " + validation.snapshot().dump());
            }
            const auto summary = std::format("Rect center irradiance: {:.4f} lx visible ({:.4f} lx reference), "
                "{:.4f} lx partially blocked, {:.4f} lx fully blocked, {:.4f} lx beyond light, {:.4f} lx backfacing.",
                centerIrradiance(unblocked)[0], expected, partialIrradiance, centerIrradiance(blocked)[0],
                centerIrradiance(restored)[0], centerIrradiance(dark)[0]);
            spdlog::info("[LumenHardwareRect] {}", summary);
            return RHITestResult::pass(summary);
        }

        const float distance = std::hypot(toLight.x, toLight.y, toLight.z);
        const float ratio = distance / float(point.properties.range);
        const float expectedPoint = float(point.properties.intensity) * toLight.z *
            (1.0f - ratio * ratio * ratio * ratio) / (distance * distance * distance);
        const float expectedOpen = 3.0f * expectedPoint;
        if (!matches(open, expectedOpen)) {
            return RHITestResult::fail(std::format("Point and spot expected {} lx, observed {} lx",
                expectedOpen, centerIrradiance(open)[0]));
        }

        if (!document.setObjectWorldMatrix(blocker, blockerBetween)) {
            return RHITestResult::fail("Could not move the TLAS-only blocker into the ray segment");
        }
        const auto deferred = capture("Blocker recapture uses the card budget");
        if (!deferred) { return RHITestResult::fail(log); }
        const auto& before = open->artifacts[0].bytes;
        const auto& after = deferred->artifacts[0].bytes;
        if (readSurfaceValue<uint32_t>(deferred->artifacts[3].bytes, receiverSlot) != 0u) {
            return RHITestResult::fail("An unselected receiver card was unexpectedly relit");
        }
        for (uint32_t row = 0; row < kTileEdge; ++row) {
            const size_t offset = size_t(cardPixelOffset(receiverSlot, row)) * sizeof(Pixel);
            if (std::memcmp(before.data() + offset, after.data() + offset, kTileEdge * sizeof(Pixel)) != 0) {
                return RHITestResult::fail("An unselected receiver card failed to preserve its previous irradiance");
            }
        }
        const auto occluded = capture("Relight after moving blocker");
        if (!occluded) { return RHITestResult::fail(log); }
        if (!matches(occluded, 0.0f) ||
            !(readSurfaceValue<uint32_t>(occluded->artifacts[3].bytes, receiverSlot) & kCardRelit)) {
            return RHITestResult::fail("The updated receiver did not observe the moved hardware blocker");
        }
        auto blockerBeyond = blockerBetween;
        const float3 beyond = point.position + 0.5f * toLight;
        blockerBeyond.a[12] = beyond.x;
        blockerBeyond.a[13] = beyond.y;
        blockerBeyond.a[14] = beyond.z;
        if (!document.setObjectWorldMatrix(blocker, blockerBeyond)) {
            return RHITestResult::fail("Could not move the blocker beyond the light");
        }
        if (!capture("Blocker recapture behind the light")) { return RHITestResult::fail(log); }
        const auto beyondLight = capture("Relight with the blocker beyond the light");
        if (!beyondLight) { return RHITestResult::fail(log); }
        if (centerIrradiance(beyondLight) != centerIrradiance(open)) {
            return RHITestResult::fail("A blocker beyond the finite point or spot ray changed receiver irradiance");
        }

        lights.lights[1].direction = -spot.direction;
        if (!world.setLighting(lights)) { return RHITestResult::fail("Could not turn the spot away"); }
        if (!capture("Spot edit first budget")) { return RHITestResult::fail(log); }
        const auto pointOnly = capture("Spot edit second budget");
        if (!pointOnly) { return RHITestResult::fail(log); }
        if (!matches(pointOnly, expectedPoint)) { return RHITestResult::fail("The spot outside the cone contributed irradiance"); }
        lights.lights.clear();
        if (!world.setLighting(lights)) { return RHITestResult::fail("Could not remove the fixture lights"); }
        if (!capture("Light removal first budget")) { return RHITestResult::fail(log); }
        const auto dark = capture("Light removal second budget");
        if (!dark) { return RHITestResult::fail(log); }
        if (!std::ranges::all_of(dark->artifacts[0].bytes, [](uint8_t byte) { return byte == 0u; })) {
            return RHITestResult::fail("Removing all lights left stale direct irradiance");
        }
        if (validation.failed()) {
            return RHITestResult::fail("Hardware punctual Vulkan validation: " + validation.snapshot().dump());
        }
        const auto summary = std::format("Center irradiance: {:.4f} lx visible, {:.4f} lx blocked, {:.4f} lx beyond light, "
            "{:.4f} lx point only, {:.4f} lx with zero lights.", centerIrradiance(open)[0], centerIrradiance(occluded)[0],
            centerIrradiance(beyondLight)[0], centerIrradiance(pointOnly)[0], centerIrradiance(dark)[0]);
        spdlog::info("[LumenHardwarePunctual] {}", summary);
        return RHITestResult::pass(summary);
    }

private:
    using Pixel = std::array<float, 4>;
    Mode mode_;
};

class LumenHardwarePunctualSurfaceCacheTest final : public LumenHardwareSurfaceCacheTest {
public:
    LumenHardwarePunctualSurfaceCacheTest()
        : LumenHardwareSurfaceCacheTest(Mode::Punctual, "lumen_surface_cache_hardware_punctual") {}
};

class LumenHardwareRectSurfaceCacheTest final : public LumenHardwareSurfaceCacheTest {
public:
    LumenHardwareRectSurfaceCacheTest()
        : LumenHardwareSurfaceCacheTest(Mode::Rect, "lumen_surface_cache_hardware_rect") {}
};

class LumenHardwareRectReGIRSurfaceCacheTest final : public LumenHardwareSurfaceCacheTest {
public:
    LumenHardwareRectReGIRSurfaceCacheTest()
        : LumenHardwareSurfaceCacheTest(Mode::RectReGIR, "lumen_surface_cache_hardware_rect_regir") {}
};

METALLIC_REGISTER_RHI_TEST(LumenHardwarePunctualSurfaceCacheTest);
METALLIC_REGISTER_RHI_TEST(LumenHardwareRectSurfaceCacheTest);
METALLIC_REGISTER_RHI_TEST(LumenHardwareRectReGIRSurfaceCacheTest);

constexpr uint64_t kFastLightingPulseFrame = 6;
constexpr uint64_t kFastLightingDisocclusionFrame = kFastLightingPulseFrame + 3;
constexpr float kFastLightingPulseAmount = 0.7265625f;

class LumenTemporalInputPass final : public render::UnsafePass {
public:
    static constexpr std::array<float, 4> kConstantLighting{0.5f, 0.25f, 0.125f, 1.0f};

    static bool ensureRegistered()
    {
        static const bool registered = render::registerRenderGraphPassType("LumenTemporalInputPass", "Lumen test lighting input",
            [] { return std::make_unique<LumenTemporalInputPass>(); });
        return registered;
    }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureOutput("indirectDiffuse").transferWrite().format = render::Format::RGBA16Sfloat;
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const bool fastLighting = properties().value("fastLightingSequence", false);
        const auto frame = context.frameIndex();
        const bool pulse = frame == kFastLightingPulseFrame || frame == kFastLightingDisocclusionFrame;
        const float red = fastLighting && frame >= kFastLightingPulseFrame ? 0.875f : kConstantLighting[0];
        const float alpha = fastLighting ? (pulse ? 0.078125f : 0.004f) : kConstantLighting[3];
        return context.commandBuffer().clearColorTexture(*context.outputTexture("indirectDiffuse").texture(),
            render::TextureLayout::TransferDestination, {red, kConstantLighting[1], kConstantLighting[2], alpha});
    }
};

struct LumenTemporalFrame {
    CardCapture deferred, temporal, staticTemporal, screenTrace;

    std::array<float, 4> position(size_t pixel) const
    {
        return readSurfaceValue<std::array<float, 4>>(deferred->artifacts[0].bytes, pixel);
    }

    std::array<float, 4> previousPosition(size_t pixel) const
    {
        return readSurfaceValue<std::array<float, 4>>(deferred->artifacts[1].bytes, pixel);
    }

    float historyWeight(size_t pixel, bool dynamic = true) const
    {
        return readSurfaceValue<float>((dynamic ? temporal : staticTemporal)->artifacts[0].bytes, pixel);
    }

    float fastUpdateAmount(size_t pixel) const
    {
        return readSurfaceValue<float>(temporal->artifacts[1].bytes, pixel);
    }

    float indirectDiffuseRed(size_t pixel) const
    {
        return halfToFloat(readSurfaceValue<std::array<uint16_t, 4>>(temporal->artifacts[2].bytes, pixel)[0]);
    }

    float screenHistoryDepth(size_t pixel) const
    {
        return readSurfaceValue<float>(screenTrace->artifacts[0].bytes, pixel);
    }
};

class LumenDynamicTemporalTest : public RHITest {
public:
    explicit LumenDynamicTemporalTest(bool fastLighting = false) : fastLighting_(fastLighting)
    {
        name = fastLighting ? "lumen_fast_temporal_history" : "lumen_dynamic_temporal";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr float startX = -0.28f;
        constexpr float destinationX = 0.28f;
        const auto source = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/SingleBounce.gltf";
        const auto fixturePath = context.outputDirectory / "LumenDynamicTemporal.gltf";
        std::ifstream input(source);
        if (!input) { return RHITestResult::fail("Could not read the temporal test geometry"); }
        auto asset = nlohmann::json::parse(input, nullptr, false);
        if (asset.is_discarded()) { return RHITestResult::fail("Could not parse the temporal test geometry"); }
        auto& movingNode = asset.at("nodes").at(2);
        movingNode["scale"] = {0.25f, 2.0f, 0.4f};
        movingNode["translation"] = {startX, 0.0f, 0.8f};
        {
            std::ofstream output(fixturePath);
            output << asset.dump();
            if (!output) { return RHITestResult::fail("Could not write the moving-object fixture"); }
        }
        scene::SceneDocument document;
        if (!document.load(fixturePath)) { return RHITestResult::fail(document.lastLoadResult().error); }
        const auto movingObject = std::ranges::find_if(document.renderNodes(), [&](const auto& node) {
            return document.renderPrimitives()[node.renderPrimitiveIndex].meshIndex == 2;
        });
        if (movingObject == document.renderNodes().end()) { return RHITestResult::fail("Missing moving receiver"); }
        const auto blocker = movingObject->object;

        RenderGraph graph;
        if (!makeGraph(graph, fastLighting_)) { return RHITestResult::fail("Could not build the dynamic Lumen temporal graph"); }
        bench::ValidationRecorder validation;
        auto device = render::createDevice({.applicationName = "Lumen dynamic temporal regression",
            .enableValidation = context.enableValidation, .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true, .enableMeshShader = true, .enableTaskShader = true,
            .enableTaskShaderSubgroupBallot = true, .enableGeometryShader = true, .validationSink = validation.sink()});
        if (!device) { return RHITestResult::fail("Could not initialize the Lumen temporal test device"); }
        auto& gpu = **device;
        const auto& caps = gpu.capabilities();
        if (!caps.meshShader || !caps.taskShader || !caps.geometryShader) {
            return RHITestResult::skip("Lumen temporal fixture requires mesh, task and geometry shader support");
        }
        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment environment;
        environment.sun.enabled = true;
        environment.sun.direction = {0.0f, -0.8f, -0.6f};
        environment.sun.illuminance = 24.0f;
        if (!world.setWorldEnvironment(environment)) { return RHITestResult::fail("Could not initialize the fixture sun"); }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 3.0f};
        camera.orthographic = true;
        camera.orthoHeight = 1.25f;
        camera.farPlane = 8.0f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Could not initialize the temporal test camera");
        }
        HistoryResourceManager history;
        if (!history.initialize(gpu)) { return RHITestResult::fail("Could not initialize graph history"); }
        CardUpdateInspector inspector;
        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        std::string log;
        if (!executor.compile(gpu, graph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("Dynamic temporal graph compile: " + log);
        }
        const RenderGraphSubmitDesc submission{.graphicsQueue = gpu.getQueue(QueueType::Graphics),
            .historyResources = &history, .recordingWorkerLimit = 1};
        const auto renderFrame = [&]() { return captureFrame(inspector, executor, submission, fastLighting_, log); };

        const auto initial = renderFrame();
        if (!initial || !historyEmpty(*initial) || !historyEmpty(*initial, false) || screenHistoryPixels(*initial) != 0u) {
            return RHITestResult::fail(initial ? "First frame unexpectedly used temporal history" : log);
        }
        auto stationary = renderFrame();
        if (!stationary) { return RHITestResult::fail(log); }
        stationary = renderFrame();
        if (!stationary) { return RHITestResult::fail(log); }

        if (fastLighting_) {
            for (uint64_t frame = 3; frame < kFastLightingPulseFrame; ++frame) {
                stationary = renderFrame();
                if (!stationary) { return RHITestResult::fail(log); }
            }
            const auto pulse = renderFrame();
            const auto retained = renderFrame();
            const auto quiet = renderFrame();
            if (!pulse || !retained || !quiet) { return RHITestResult::fail(log); }
            if (const auto error = compareFastLightingSequence(*stationary, *pulse, *retained, *quiet); !error.empty()) {
                return RHITestResult::fail(error);
            }
        }

        auto transform = document.nodes()[2].worldMatrix;
        transform.a[12] += destinationX - startX;
        if (!document.setObjectWorldMatrix(blocker, transform)) { return RHITestResult::fail("Could not move the receiver"); }
        const auto moved = renderFrame();
        if (!moved) { return RHITestResult::fail(log); }
        if (!historyEmpty(*moved, false) || screenHistoryPixels(*moved) != 0u) {
            return RHITestResult::fail("A rigid motion retained the static temporal or screen trace history");
        }
        uint32_t shiftedPixels = 0, revealedPixels = 0, staticPixels = 0;
        for (size_t pixel = 0; pixel < kAtlasPixels; ++pixel) {
            const auto current = moved->position(pixel);
            if (current[3] <= 0.0f || std::abs(current[1]) > 0.09f) { continue; }
            const auto before = stationary->position(pixel);
            const auto previous = moved->previousPosition(pixel);
            const float weight = moved->historyWeight(pixel);
            const bool movingLightAccepted = !fastLighting_ ||
                std::abs(moved->fastUpdateAmount(pixel) - kFastLightingPulseAmount) < 0.0001f;
            if (current[2] > 0.75f && std::abs(current[0] - destinationX) < 0.06f && before[2] < 0.5f) {
                ++shiftedPixels;
                if (previous[3] <= 0.0f || std::abs(previous[0] - current[0] + destinationX - startX) > 0.002f ||
                    std::abs(previous[1] - current[1]) > 0.002f || std::abs(previous[2] - current[2]) > 0.002f ||
                    !(weight > 0.6f) || !movingLightAccepted) {
                    return RHITestResult::fail("Translated receiver did not reproject to its previous world-space surface");
                }
            } else if (before[2] > 0.75f && current[2] < 0.5f && std::abs(current[0] - startX) < 0.06f) {
                ++revealedPixels;
                if (weight != 0.0f || (fastLighting_ && moved->fastUpdateAmount(pixel) != 0.0f)) {
                    return RHITestResult::fail("Newly revealed receiver retained foreground GI history");
                }
            } else if (std::abs(current[0]) < 0.08f && before[2] < 0.5f && current[2] < 0.5f) {
                ++staticPixels;
                if (previous[3] <= 0.0f || !(weight > 0.6f) || !movingLightAccepted) {
                    return RHITestResult::fail("Moving one object discarded unrelated static receiver history");
                }
            }
        }
        if (std::min({shiftedPixels, revealedPixels, staticPixels}) < 80u) {
            return RHITestResult::fail("Insufficient dynamic temporal coverage for moved, revealed and static pixels: " +
                std::to_string(shiftedPixels) + ", " + std::to_string(revealedPixels) + ", " + std::to_string(staticPixels));
        }

        auto recovered = renderFrame();
        if (!recovered || !hasRetainedHistory(*recovered)) {
            return RHITestResult::fail(recovered ? "History did not recover after rigid motion" : log);
        }
        if (fastLighting_) {
            if (validation.failed()) {
                return RHITestResult::fail("Fast temporal Vulkan validation: " + validation.snapshot().dump());
            }
            return RHITestResult::pass("Diffuse motion accelerated integration, carried the packed amount for one frame, "
                "and rejected reprojected history on newly revealed receivers.");
        }
        environment.sun.illuminance = 120.0f;
        if (!world.setWorldEnvironment(environment)) { return RHITestResult::fail("Could not stage a global sun change"); }
        environment.sun.illuminance = 24.0f;
        if (!world.setWorldEnvironment(environment)) { return RHITestResult::fail("Could not revert the staged sun change"); }
        const auto coalesced = renderFrame();
        if (!coalesced || !hasRetainedHistory(*coalesced)) {
            return RHITestResult::fail(coalesced ? "An unrendered sun change discarded history" : log);
        }
        struct LightEdit {
            const char* name;
            float illuminance;
            bool enabled;
            bool retainsHistory;
        };
        constexpr LightEdit edits[]{
            {"Sun direction change", 24.0f, true, true},
            {"Sun intensity doubled", 48.0f, true, true},
            {"Sun intensity exactly quadrupled", 192.0f, true, true},
            {"Sun intensity changed by more than four times", 960.0f, true, false},
            {"Sun disabled", 960.0f, false, false},
            {"Sun re-enabled", 960.0f, true, false},
        };
        environment.sun.direction = {0.0f, -0.6f, -0.8f};
        for (const auto& edit : edits) {
            environment.sun.illuminance = edit.illuminance;
            environment.sun.enabled = edit.enabled;
            if (!world.setWorldEnvironment(environment)) {
                return RHITestResult::fail(std::string("Could not apply light edit: ") + edit.name);
            }
            const auto relit = renderFrame();
            if (!relit) { return RHITestResult::fail(log); }
            if (edit.retainsHistory) {
                if (!hasRetainedHistory(*relit)) {
                    return RHITestResult::fail(std::string("History did not survive: ") + edit.name);
                }
            } else {
                if (!historyEmpty(*relit) || !historyEmpty(*relit, false) || screenHistoryPixels(*relit) != 0u) {
                    return RHITestResult::fail(std::string("Stale history survived: ") + edit.name);
                }
                recovered = renderFrame();
                if (!recovered || !hasRetainedHistory(*recovered)) {
                    return RHITestResult::fail(recovered ? "History did not recover after a global light change" : log);
                }
            }
        }
        // PhysicalAtmosphere sun rotation preserves diffuse & screen-trace history, while dropping below the
        // horizon triggers the sea-level >4x reset and recovers cleanly on the following frame.
        environment.source = environment::EnvironmentSource::PhysicalAtmosphere;
        environment.sun.enabled = true;
        environment.sun.irradianceMode = environment::CelestialIrradianceMode::Spectral;
        environment.sun.topOfAtmosphereIrradiance = environment::kDefaultSunTOAIrradiance;
        environment.sun.direction = environment::celestialDirectionFromElevationAzimuth(33.0f, 285.0f);
        if (!world.setWorldEnvironment(environment)) {
            return RHITestResult::fail("Could not switch dynamic temporal test to PhysicalAtmosphere");
        }
        const auto physicalSwitch = renderFrame();
        if (!physicalSwitch || !historyEmpty(*physicalSwitch) || !historyEmpty(*physicalSwitch, false) ||
            screenHistoryPixels(*physicalSwitch) != 0u) {
            return RHITestResult::fail(physicalSwitch ? "Switching to PhysicalAtmosphere retained stale HDRI history" : log);
        }
        const auto physicalBaseline = renderFrame();
        if (!physicalBaseline || !hasRetainedHistory(*physicalBaseline)) {
            return RHITestResult::fail(physicalBaseline ? "PhysicalAtmosphere history did not accumulate after source switch" : log);
        }
        const auto averageHistoryWeight = [](const LumenTemporalFrame& frame) {
            double sum = 0.0;
            size_t count = 0;
            for (size_t pixel = 0; pixel < kAtlasPixels; ++pixel) {
                if (frame.position(pixel)[3] > 0.0f) {
                    sum += frame.historyWeight(pixel);
                    ++count;
                }
            }
            return count > 0 ? float(sum / double(count)) : 0.0f;
        };
        std::optional<LumenTemporalFrame> physicalConverged;
        for (int i = 0; i < 14; ++i) {
            physicalConverged = renderFrame();
            if (!physicalConverged) { return RHITestResult::fail(log); }
        }
        const float convergedWeight = averageHistoryWeight(*physicalConverged);
        if (!(convergedWeight > 0.90f)) {
            return RHITestResult::fail("PhysicalAtmosphere temporal history did not reach high convergence before sun rotation: " +
                std::to_string(convergedWeight));
        }
        environment.sun.direction = environment::celestialDirectionFromElevationAzimuth(38.0f, 290.0f);
        if (!world.setWorldEnvironment(environment)) {
            return RHITestResult::fail("Could not rotate PhysicalAtmosphere sun in dynamic temporal test");
        }
        const auto physicalRotated = renderFrame();
        if (!physicalRotated || !hasRetainedHistory(*physicalRotated)) {
            return RHITestResult::fail(physicalRotated ? "PhysicalAtmosphere sun rotation discarded diffuse or screen-trace history" : log);
        }
        const float rotatedWeight = averageHistoryWeight(*physicalRotated);
        if (!(rotatedWeight < 0.89f && rotatedWeight > 0.70f)) {
            return RHITestResult::fail("PhysicalAtmosphere sun rotation did not smoothly accelerate temporal gather convergence: " +
                std::to_string(rotatedWeight));
        }
        std::optional<LumenTemporalFrame> physicalSettled;
        for (int i = 0; i < 14; ++i) {
            physicalSettled = renderFrame();
            if (!physicalSettled) { return RHITestResult::fail(log); }
        }
        const float settledWeight = averageHistoryWeight(*physicalSettled);
        if (!(settledWeight > 0.90f)) {
            return RHITestResult::fail("PhysicalAtmosphere temporal gather did not recover full accumulation after sun stopped: " +
                std::to_string(settledWeight));
        }

        // Continuous cloud wind drift (windSpeed > 0) must preserve diffuse & screen-trace history across frames,
        // while a large single-step cloud teleport still triggers a full discontinuity reset.
        environment.time.paused = true;
        environment.weather.cloudEnabled = true;
        environment.weather.cloudCoverage = 0.75f;
        environment.weather.cloudDensity = 1.0f;
        environment.weather.cloudExtinctionPerKm = 448.75f;
        environment.weather.cloudPatternWorldSizeKm = 1.28f;
        environment.weather.windSpeed = 15.0f;
        if (!world.setWorldEnvironment(environment)) {
            return RHITestResult::fail("Could not enable drifting clouds in dynamic temporal test");
        }
        const auto windInit = renderFrame();
        if (!windInit || !historyEmpty(*windInit)) {
            return RHITestResult::fail(windInit ? "Authored cloud enable unexpectedly retained pre-cloud history" : log);
        }
        for (int i = 0; i < 4; ++i) {
            const auto warmup = renderFrame();
            if (!warmup || !hasRetainedHistory(*warmup)) {
                return RHITestResult::fail(warmup ? "Drifting-cloud warmup failed to build temporal history" : log);
            }
        }
        for (int i = 0; i < 3; ++i) {
            world.advanceWorldEnvironment(1.0 / 60.0);
            const auto drifted = renderFrame();
            if (!drifted || !hasRetainedHistory(*drifted)) {
                return RHITestResult::fail(drifted ? "Smooth cloud wind drift discarded Lumen temporal or screen-trace history" : log);
            }
        }
        world.advanceWorldEnvironment(60.0); // 900 m cloud teleport exceeds smooth drift bound.
        const auto windTeleported = renderFrame();
        if (!windTeleported || !historyEmpty(*windTeleported) || !historyEmpty(*windTeleported, false) ||
            screenHistoryPixels(*windTeleported) != 0u) {
            return RHITestResult::fail(windTeleported ? "Discontinuous cloud wind jump retained stale GI history" : log);
        }
        const auto windRecovered = renderFrame();
        if (!windRecovered || !hasRetainedHistory(*windRecovered)) {
            return RHITestResult::fail(windRecovered ? "Temporal history did not recover after discontinuous cloud wind jump" : log);
        }
        environment.weather.windSpeed = 0.0f;
        environment.weather.cloudEnabled = false;
        if (!world.setWorldEnvironment(environment)) {
            return RHITestResult::fail("Could not restore cloudless environment after wind drift check");
        }
        if (!renderFrame() || !renderFrame()) { return RHITestResult::fail(log); }
        environment.sun.direction = environment::celestialDirectionFromElevationAzimuth(-10.0f, 290.0f);
        if (!world.setWorldEnvironment(environment)) {
            return RHITestResult::fail("Could not lower PhysicalAtmosphere sun below horizon in dynamic temporal test");
        }
        const auto physicalNight = renderFrame();
        if (!physicalNight || !historyEmpty(*physicalNight) || !historyEmpty(*physicalNight, false) ||
            screenHistoryPixels(*physicalNight) != 0u) {
            return RHITestResult::fail(physicalNight ? "PhysicalAtmosphere horizon crossing retained stale daylight history" : log);
        }
        const auto physicalNightRecovered = renderFrame();
        if (!physicalNightRecovered || !hasRetainedHistory(*physicalNightRecovered)) {
            return RHITestResult::fail(physicalNightRecovered ? "PhysicalAtmosphere night history did not recover after horizon drop" : log);
        }
        environment.sun.direction = environment::celestialDirectionFromElevationAzimuth(-20.0f, 295.0f);
        if (!world.setWorldEnvironment(environment)) {
            return RHITestResult::fail("Could not rotate PhysicalAtmosphere sun while below horizon");
        }
        const auto physicalNightRotated = renderFrame();
        if (!physicalNightRotated || !hasRetainedHistory(*physicalNightRotated)) {
            return RHITestResult::fail(physicalNightRotated ? "PhysicalAtmosphere below-horizon sun rotation discarded history" : log);
        }
        camera.eye[0] += 0.12f;
        camera.center[0] += 0.12f;
        if (!view.setCamera(camera)) { return RHITestResult::fail("Could not move the camera for its cut"); }
        view.cameraCut();
        const auto cut = renderFrame();
        if (!cut || !historyEmpty(*cut) || !historyEmpty(*cut, false) || screenHistoryPixels(*cut) != 0u) {
            return RHITestResult::fail(cut ? "Camera cut retained stale history" : log);
        }
        if (validation.failed()) {
            return RHITestResult::fail("Dynamic temporal Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass("Rigid motion kept valid history, revealed surfaces rejected it, and light edits followed the UE history threshold.");
    }

private:
    static std::string compareFastLightingSequence(const LumenTemporalFrame& stationary, const LumenTemporalFrame& pulse,
        const LumenTemporalFrame& retained, const LumenTemporalFrame& quiet)
    {
        // The pulse's alpha 0.078125 yields an amount of 0.7265625. Packing rounds the age
        // to 4/15 of the ten-frame cap and rounds the fast amount up to 11/15.
        constexpr std::array<float, 3> ages{2.734375f, 8.0f / 3.0f, 11.0f / 3.0f};
        constexpr std::array<float, 3> amounts{kFastLightingPulseAmount, 0.0f, 0.0f};
        const std::array frames{&pulse, &retained, &quiet};
        size_t checked = 0;
        for (size_t pixel = 0; pixel < kAtlasPixels; ++pixel) {
            const auto position = stationary.position(pixel);
            if (position[3] <= 0.0f || position[2] >= 0.5f ||
                std::abs(position[0]) >= 0.08f || std::abs(position[1]) >= 0.09f) {
                continue;
            }
            if (stationary.fastUpdateAmount(pixel) != 0.0f || stationary.indirectDiffuseRed(pixel) != 0.5f ||
                std::abs(stationary.historyWeight(pixel) - stationary.historyWeight(pixel, false)) > 0.0001f) {
                return std::format("Static-alpha baseline differs before motion at pixel {}", pixel);
            }
            float previousRed = stationary.indirectDiffuseRed(pixel);
            for (size_t phase = 0; phase < frames.size(); ++phase) {
                const auto& frame = *frames[phase];
                const float alpha = 1.0f / (1.0f + ages[phase]);
                const float expectedWeight = 1.0f - alpha;
                const float expectedRed = std::lerp(previousRed, 0.875f, alpha);
                const float weight = frame.historyWeight(pixel);
                const float amount = frame.fastUpdateAmount(pixel);
                const float red = frame.indirectDiffuseRed(pixel);
                // The indirect output and the carried red channel both use FP16.
                if (!(std::abs(amount - amounts[phase]) <= 0.0001f && std::abs(weight - expectedWeight) <= 0.0001f &&
                    std::abs(red - expectedRed) <= 0.0005f && weight < frame.historyWeight(pixel, false))) {
                    return std::format("Fast temporal phase {} at pixel {} expected amount {:.6f}, weight {:.6f}, red {:.6f}; "
                        "got {:.6f}, {:.6f}, {:.6f}", phase, pixel, amounts[phase], expectedWeight, expectedRed, amount, weight, red);
                }
                previousRed = red;
            }
            ++checked;
        }
        return checked >= 80u ? std::string{} : "Insufficient stationary pixels for the fast temporal lighting sequence";
    }

    static bool makeGraph(render::RenderGraph& graph, bool fastLighting)
    {
        using namespace render;
        if (!LumenTemporalInputPass::ensureRegistered() ||
            !graph.addNode("VisibilityBufferPass", "VBuffer", {{"visualization", "none"}, {"enableClusterRtx", false}}) ||
            !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {{"materialBinning", false}, {"outputLinear", true},
                {"exportLumenReceivers", true}, {"exportLumenPreviousPosition", true}}) ||
            !graph.addNode("LumenTemporalInputPass", "Fixture", {{"fastLightingSequence", fastLighting}}) ||
            !graph.addNode("LumenTemporalGatherPass", "Temporal", {{"dynamicReprojection", true},
                {"publishScreenTraceHistory", true}, {"fastLightingUpdate", fastLighting}, {"maxFramesAccumulated", 10u}}) ||
            !graph.addNode("LumenTemporalGatherPass", "StaticTemporal") ||
            !graph.addNode("LumenScreenTraceSetupPass", "ScreenTrace", {{"historySource", "composited"},
                {"historyProducer", "Temporal"}})) {
            return false;
        }
        for (const std::string_view pass : {"Temporal", "StaticTemporal"}) {
            if (!graph.addEdge("Deferred.lumenPosition", makeRenderGraphFieldName(pass, "position")) ||
                !graph.addEdge("Deferred.lumenNormal", makeRenderGraphFieldName(pass, "normal")) ||
                !graph.addEdge("Deferred.color", makeRenderGraphFieldName(pass, "directColor")) ||
                !graph.addEdge("Fixture.indirectDiffuse", makeRenderGraphFieldName(pass, "currentIndirectDiffuse")) ||
                !graph.markOutput(makeRenderGraphFieldName(pass, "historyWeight"))) {
                return false;
            }
        }
        return graph.addEdge("VBuffer.visibility", "Deferred.visibility") && graph.addEdge("VBuffer.depth", "Deferred.depth") &&
            graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") && graph.addEdge("VBuffer.depth", "Temporal.sceneDepth") &&
            graph.addEdge("Deferred.lumenPreviousPosition", "Temporal.previousPosition") &&
            graph.addEdge("VBuffer.depth", "ScreenTrace.depth") && graph.markOutput("ScreenTrace.previousDepth");
    }

    static std::optional<LumenTemporalFrame> captureFrame(CardUpdateInspector& inspector, render::RenderGraphExecutor& executor,
        const render::RenderGraphSubmitDesc& submission, bool fastLighting, std::string& log)
    {
        using namespace render;
        auto temporalResources = debug::DebugValue::array({cardAtlasCapture("Temporal.historyWeight")});
        if (fastLighting) {
            temporalResources.push_back(cardAtlasCapture("Temporal.fastUpdateAmount"));
            temporalResources.push_back(cardAtlasCapture("Temporal.indirectDiffuse"));
        }
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "Deferred"}, {"resources", debug::DebugValue::array({cardAtlasCapture("Deferred.lumenPosition"),
                cardAtlasCapture("Deferred.lumenPreviousPosition")})}},
            {{"pass", "Temporal"}, {"resources", std::move(temporalResources)}},
            {{"pass", "StaticTemporal"}, {"resources", debug::DebugValue::array({cardAtlasCapture("StaticTemporal.historyWeight")})}},
            {{"pass", "ScreenTrace"}, {"resources", debug::DebugValue::array({cardAtlasCapture("ScreenTrace.previousDepth")})}},
        })}}}};
        if (const auto result = executor.execute(submission); !result) {
            log = std::string(resultToString(result));
            return std::nullopt;
        }
        if (!executor.waitForSubmittedWork()) { log = "Could not wait for the Lumen temporal frame"; return std::nullopt; }
        inspector.runtime.poll();
        if (inspector.response.value("status", "") != "ok") { log = inspector.response.dump(); return std::nullopt; }
        auto& core = inspector.runtime.core();
        const auto& jobs = inspector.response.at("result").at("jobs");
        const auto read = [&](size_t index) {
            const auto id = jobs.at(index).at("job").get<std::string>();
            auto capture = core.completedCapture(id);
            if (!capture) { log = core.dispatch({{"method", "jobs.get"}, {"params", {{"job", id}}}}).dump(); }
            return capture;
        };
        auto deferred = read(0);
        auto temporal = read(1);
        auto staticTemporal = read(2);
        auto screenTrace = read(3);
        if (!deferred || !temporal || !staticTemporal || !screenTrace) { return std::nullopt; }
        const auto singleFloatOutput = [](const CardCapture& capture) {
            return capture->artifacts.size() == 1 && capture->artifacts[0].bytes.size() == kAtlasPixels * sizeof(float);
        };
        const bool temporalLayout = fastLighting ? temporal->artifacts.size() == 3 &&
            temporal->artifacts[0].bytes.size() == kAtlasPixels * sizeof(float) &&
            temporal->artifacts[1].bytes.size() == kAtlasPixels * sizeof(float) &&
            temporal->artifacts[2].bytes.size() == kAtlasPixels * sizeof(std::array<uint16_t, 4>) : singleFloatOutput(temporal);
        if (deferred->artifacts.size() != 2 ||
            deferred->artifacts[0].bytes.size() != kAtlasPixels * sizeof(std::array<float, 4>) ||
            deferred->artifacts[1].bytes.size() != kAtlasPixels * sizeof(std::array<float, 4>) ||
            !temporalLayout || !singleFloatOutput(staticTemporal) || !singleFloatOutput(screenTrace)) {
            log = "Unexpected Lumen dynamic temporal readback layout";
            return std::nullopt;
        }
        return LumenTemporalFrame{std::move(deferred), std::move(temporal), std::move(staticTemporal), std::move(screenTrace)};
    }

    static bool historyEmpty(const LumenTemporalFrame& frame, bool dynamic = true)
    {
        size_t visiblePixels = 0;
        for (size_t pixel = 0; pixel < kAtlasPixels; ++pixel) {
            if (frame.position(pixel)[3] <= 0.0f) { continue; }
            ++visiblePixels;
            if (frame.historyWeight(pixel, dynamic) != 0.0f) { return false; }
        }
        return visiblePixels >= 100u;
    }

    static bool hasRetainedHistory(const LumenTemporalFrame& frame)
    {
        size_t visiblePixels = 0;
        for (size_t pixel = 0; pixel < kAtlasPixels; ++pixel) {
            if (frame.position(pixel)[3] > 0.0f && frame.historyWeight(pixel) > 0.45f &&
                frame.historyWeight(pixel, false) > 0.45f && frame.screenHistoryDepth(pixel) > 0.0f) {
                ++visiblePixels;
            }
        }
        return visiblePixels >= 100u;
    }

    static size_t screenHistoryPixels(const LumenTemporalFrame& frame)
    {
        size_t validPixels = 0;
        for (size_t pixel = 0; pixel < kAtlasPixels; ++pixel) {
            if (frame.screenHistoryDepth(pixel) > 0.0f) { ++validPixels; }
        }
        return validPixels;
    }

    bool fastLighting_;
};

METALLIC_REGISTER_RHI_TEST(LumenDynamicTemporalTest);

class LumenFastTemporalHistoryTest final : public LumenDynamicTemporalTest {
public:
    LumenFastTemporalHistoryTest() : LumenDynamicTemporalTest(true) {}
};

METALLIC_REGISTER_RHI_TEST(LumenFastTemporalHistoryTest);

class LumenMovingGatherHistoryTest final : public RHITest {
public:
    LumenMovingGatherHistoryTest()
    {
        name = "lumen_moving_gather_history";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        scene::SceneDocument document;
        RenderGraph graph;
        std::string log;
        if (!loadSingleBounceFixture(context, document, graph, log)) { return RHITestResult::fail(log); }
        const auto blocker = std::ranges::find_if(document.renderNodes(), [&](const auto& node) {
            return document.renderPrimitives()[node.renderPrimitiveIndex].meshIndex == 2;
        });
        if (blocker == document.renderNodes().end() || !prepareGraph(graph)) {
            return RHITestResult::fail("Could not wire or locate the moving blocker fixture");
        }
        const auto blockerObject = blocker->object;
        auto blockerTransform = document.nodes().at(2).worldMatrix;

        RenderView view;
        ViewCamera camera;
        camera.eye = {1.1f, 0.72f, 3.0f};
        camera.center = {0.1f, 0.66f, 0.48f};
        camera.fovDegrees = 58.0f;
        camera.farPlane = 8.0f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kSingleBounceEdge, kSingleBounceEdge)) {
            return RHITestResult::fail("Could not initialize the moving blocker camera");
        }
        bench::ValidationRecorder validation;
        CardUpdateInspector inspector;
        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        preview.bindRenderView(&view);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false, context.enableValidation, validation.sink())) {
            return RHITestResult::fail("Moving Gather preview setup: " + preview.lastLog());
        }
        preview.setEnvironment({.enabled = false, .visible = false});
        if (!preview.setWorldEnvironment(environment::WorldEnvironment{}) || !preview.setLighting(document.lighting())) {
            return RHITestResult::fail("Could not initialize the emissive moving blocker scene");
        }
        preview.setRecordingWorkerLimit(1);
        preview.setDebugObserver(&inspector);
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "Gather"}, {"resources", debug::DebugValue::array({
                cardBufferCapture("Gather.probeWorkState", 2u), cardBufferCapture("Gather.probeWorkList", kProbeSlots),
                cardBufferCapture("Gather.probeTraceMoving", kTraceRays), cardBufferCapture("Gather.probeRadiance", kTraceRays * 4u)})}},
            {{"pass", "Deferred"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("Deferred.lumenPosition"), cardAtlasCapture("Deferred.lumenPreviousPosition")})}},
            {{"pass", "Temporal"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("Temporal.historyWeight"), cardAtlasCapture("Temporal.fastUpdateAmount")})}},
            {{"pass", "ScreenTrace"}, {"resources", debug::DebugValue::array({
                cardBufferCapture("ScreenTrace.traceView", kTraceViewWords)})}},
        })}}}};

        std::array<CardCapture, 4> stationary;
        uint32_t staticScreenRays = 0, staticScreenMotion = 0, staticDetailMotion = 0;
        for (uint32_t warmup = 0; warmup < 10u; ++warmup) {
            if (auto error = captureFrame(graph, preview, inspector, stationary); !error.empty()) { return RHITestResult::fail(error); }
            if (auto error = addRayCounts(*stationary[0], staticScreenRays, staticScreenMotion, staticDetailMotion); !error.empty()) {
                return RHITestResult::fail(error);
            }
        }
        const uint32_t staticMode = traceMode(stationary);
        if (staticMode != 1u || staticScreenRays == 0 || staticScreenMotion != 0 || staticDetailMotion != 0) {
            return RHITestResult::fail(std::format("Stationary fixture produced {} accepted screen rays in mode {}; "
                "{} moving screen and {} moving detail rays", staticScreenRays, staticMode, staticScreenMotion, staticDetailMotion));
        }

        uint32_t screenRays = 0, screenMotion = 0, detailMotion = 0, reactingReceivers = 0, quietReceivers = 0;
        std::array<uint32_t, 3> movingModes{};
        for (size_t step = 0; step < movingModes.size(); ++step) {
            blockerTransform.a[12] += 0.10f;
            if (!document.setObjectWorldMatrix(blockerObject, blockerTransform)) {
                return RHITestResult::fail("Could not translate the opaque blocker");
            }
            std::array<CardCapture, 4> moved;
            if (auto error = captureFrame(graph, preview, inspector, moved); !error.empty()) { return RHITestResult::fail(error); }
            movingModes[step] = traceMode(moved);
            if (auto error = addRayCounts(*moved[0], screenRays, screenMotion, detailMotion); !error.empty()) {
                return RHITestResult::fail(error);
            }
            using Position = std::array<float, 4>;
            for (size_t pixel = 0; pixel < kAtlasPixels; ++pixel) {
                const auto before = readSurfaceValue<Position>(stationary[1]->artifacts[0].bytes, pixel);
                const auto now = readSurfaceValue<Position>(moved[1]->artifacts[0].bytes, pixel);
                const auto previous = readSurfaceValue<Position>(moved[1]->artifacts[1].bytes, pixel);
                if (before[3] <= 0.0f || now[3] <= 0.0f || previous[3] <= 0.0f ||
                    !std::equal(now.begin(), now.begin() + 3, before.begin(),
                        [](float a, float b) { return std::abs(a - b) < 0.001f; }) ||
                    !std::equal(now.begin(), now.begin() + 3, previous.begin(),
                        [](float a, float b) { return std::abs(a - b) < 0.001f; })) {
                    continue;
                }
                const float previousWeight = readSurfaceValue<float>(stationary[2]->artifacts[0].bytes, pixel);
                const float weight = readSurfaceValue<float>(moved[2]->artifacts[0].bytes, pixel);
                const float amount = readSurfaceValue<float>(moved[2]->artifacts[1].bytes, pixel);
                if (previousWeight <= 0.8f) { continue; }
                reactingReceivers += amount > 0.0f && weight > 0.0f && weight < previousWeight - 0.001f;
                quietReceivers += amount == 0.0f && std::abs(weight - previousWeight) < 0.001f;
            }
        }
        if (!std::ranges::all_of(movingModes, [](uint32_t mode) { return mode == 2u; }) ||
            screenMotion == 0 || detailMotion == 0 || reactingReceivers == 0 || quietReceivers == 0) {
            return RHITestResult::fail(std::format("Screen history warmup mode {}, movement modes [{}, {}, {}]; {} stationary and "
                "{} moving-frame accepted Screen rays; {} moving Screen and {} moving Detail rays; "
                "{} static receivers accelerated and {} retained their steady weight", staticMode, movingModes[0], movingModes[1],
                movingModes[2], staticScreenRays, screenRays, screenMotion, detailMotion, reactingReceivers, quietReceivers));
        }
        if (validation.failed()) {
            return RHITestResult::fail("Moving Gather Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass(std::format("Moving blocker supplied {} accepted moving screen and {} moving detail rays; "
            "{} static receiver samples accelerated and {} retained steady weight", screenMotion, detailMotion, reactingReceivers, quietReceivers));
    }

private:
    static constexpr uint32_t kTilesPerAxis = render::builtin_pass::lumenScreenProbeTiles(kSingleBounceEdge);
    static constexpr uint32_t kProbeSlots = kTilesPerAxis * kTilesPerAxis * 3u / 2u;
    static constexpr uint32_t kRaysPerSlot = 64u;
    static constexpr uint32_t kTraceRays = kProbeSlots * kRaysPerSlot;
    static constexpr uint32_t kTraceViewState = sizeof(render::ViewConstants) / sizeof(uint32_t);
    static constexpr uint32_t kTraceViewWords = kTraceViewState + 4u;

    static uint32_t traceMode(const std::array<CardCapture, 4>& frame)
    {
        return readSurfaceValue<uint32_t>(frame[3]->artifacts[0].bytes, kTraceViewState);
    }

    static bool prepareGraph(render::RenderGraph& graph)
    {
        using namespace render;
        const auto* deferred = graph.findNode("Deferred");
        const auto* gather = graph.findNode("Gather");
        const auto* fields = graph.findNode("GlobalDistanceFieldPages");
        if (!deferred || !gather || !fields) { return false; }
        auto deferredProperties = deferred->properties;
        deferredProperties["exportLumenPreviousPosition"] = true;
        auto gatherProperties = gather->properties;
        gatherProperties.update({{"finalGather", true}, {"irradianceFormat", "SH3"}, {"fastLightingUpdate", true},
            {"screenTraces", true}, {"activeProbeDispatch", true}, {"splitProbeTracing", true}, {"compactProbeAtlas", true},
            {"detailTracing", true}, {"detailDistanceFieldPaths", fields->properties.at("distanceFieldPaths")}});
        if (!graph.setNodeProperties(deferred->id, std::move(deferredProperties)) ||
            !graph.setNodeProperties(gather->id, std::move(gatherProperties)) ||
            !graph.addNode("LumenTemporalGatherPass", "Temporal", {{"dynamicReprojection", true}, {"fastLightingUpdate", true},
                {"maxFramesAccumulated", 6u}, {"publishScreenTraceHistory", true}}) ||
            !graph.addNode("LumenScreenTraceSetupPass", "ScreenTrace", {{"historySource", "composited"},
                {"historyProducer", "Temporal"}, {"dynamicReprojection", true}})) {
            return false;
        }
        for (const std::string_view field : {"closestHZB", "previousDepth", "previousColor", "traceView"}) {
            if (!graph.addEdge(makeRenderGraphFieldName("ScreenTrace", field), makeRenderGraphFieldName("Gather", field))) {
                return false;
            }
        }
        return graph.addEdge("VBuffer.depth", "ScreenTrace.depth") && graph.addEdge("VBuffer.depth", "Gather.detailDepth") &&
            graph.addEdge("Deferred.lumenPreviousPosition", "Gather.previousPosition") &&
            graph.addEdge("Deferred.lumenPreviousPosition", "Temporal.previousPosition") &&
            graph.addEdge("Deferred.lumenPosition", "Temporal.position") && graph.addEdge("Deferred.lumenNormal", "Temporal.normal") &&
            graph.addEdge("Deferred.color", "Temporal.directColor") && graph.addEdge("VBuffer.depth", "Temporal.sceneDepth") &&
            graph.addEdge("Gather.indirectDiffuse", "Temporal.currentIndirectDiffuse") && graph.markOutput("Temporal.color");
    }

    static std::string captureFrame(render::RenderGraph& graph, render::RenderGraphPreviewRenderer& preview,
        CardUpdateInspector& inspector, std::array<CardCapture, 4>& frame)
    {
        if (!preview.render(graph, kSingleBounceEdge, kSingleBounceEdge, "Temporal.color", false)) {
            return "Moving Gather render failed: " + preview.lastLog();
        }
        inspector.runtime.poll();
        auto& core = inspector.runtime.core();
        const auto& response = inspector.response;
        if (response.value("status", "") != "ok") { return response.dump(); }
        const auto& jobs = response.at("result").at("jobs");
        constexpr std::array counts{4u, 2u, 2u, 1u};
        for (size_t pass = 0; pass < frame.size(); ++pass) {
            const auto id = jobs.at(pass).at("job").get<std::string>();
            frame[pass] = core.completedCapture(id);
            if (!frame[pass]) { return core.dispatch({{"method", "jobs.get"}, {"params", {{"job", id}}}}).dump(); }
            if (frame[pass]->artifacts.size() != counts[pass] ||
                frame[pass]->snapshot.evidence.execution != frame[0]->snapshot.evidence.execution ||
                frame[pass]->snapshot.evidence.generation != frame[0]->snapshot.evidence.generation) {
                return "Missing same-frame Gather motion evidence";
            }
        }
        for (size_t field = 0; field < 2; ++field) {
            if (frame[1]->artifacts[field].bytes.size() != kAtlasPixels * sizeof(std::array<float, 4>) ||
                frame[2]->artifacts[field].bytes.size() != kAtlasPixels * sizeof(float)) {
                return "Unexpected screen receiver or Temporal motion readback layout";
            }
        }
        if (frame[3]->artifacts[0].bytes.size() != kTraceViewWords * sizeof(uint32_t)) {
            return "Unexpected Screen trace view readback layout";
        }
        return {};
    }

    static std::string addRayCounts(const debug::DebugCapture& frame, uint32_t& screenRays, uint32_t& screenMotion, uint32_t& detailMotion)
    {
        const auto& artifacts = frame.artifacts;
        if (artifacts[0].bytes.size() != 2u * sizeof(uint32_t) || artifacts[1].bytes.size() != kProbeSlots * sizeof(uint32_t) ||
            artifacts[2].bytes.size() != kTraceRays * sizeof(uint32_t) ||
            artifacts[3].bytes.size() != kTraceRays * sizeof(std::array<float, 4>)) {
            return "Unexpected probe motion readback layout";
        }
        const uint32_t active = readSurfaceValue<uint32_t>(artifacts[0].bytes, 0);
        if (active == 0 || active > kProbeSlots) { return "Invalid active probe count in moving blocker fixture"; }
        for (uint32_t work = 0; work < active; ++work) {
            const uint32_t slot = readSurfaceValue<uint32_t>(artifacts[1].bytes, work);
            if (slot >= kProbeSlots) { return "Invalid probe index in moving blocker fixture"; }
            for (uint32_t lane = 0; lane < kRaysPerSlot; ++lane) {
                const uint32_t ray = slot * kRaysPerSlot + lane;
                const uint32_t moving = readSurfaceValue<uint32_t>(artifacts[2].bytes, ray);
                const float source = readSurfaceValue<std::array<float, 4>>(artifacts[3].bytes, ray)[3];
                if (moving > 1u || (moving != 0u && source != 5.0f && source != 9.0f)) {
                    return "A probe ray reported motion without an accepted Screen or Detail hit";
                }
                screenRays += source == 5.0f;
                screenMotion += moving != 0u && source == 5.0f;
                detailMotion += moving != 0u && source == 9.0f;
            }
        }
        return {};
    }
};

METALLIC_REGISTER_RHI_TEST(LumenMovingGatherHistoryTest);

class LumenReflectionTest : public RHITest {
public:
    enum class Variant { Software, Classified, RoughSpecularTransition };

    explicit LumenReflectionTest(Variant variant = Variant::Software)
        : classified_(variant == Variant::Classified), roughSpecular_(variant == Variant::RoughSpecularTransition)
    {
        name = classified_ ? "lumen_classified_reflections" :
            roughSpecular_ ? "lumen_rough_specular_transition" : "lumen_software_reflections";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        const auto source = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/SingleBounce.gltf";
        const auto fixture = context.outputDirectory / "LumenReflection.gltf";
        const auto field = context.outputDirectory / "LumenReflectionEmitter.meshdf";
        const auto cards = context.outputDirectory / "LumenReflectionEmitter.meshcards";
        std::ifstream input(source);
        if (!input) { return RHITestResult::fail("Could not read the reflection fixture"); }
        auto asset = nlohmann::json::parse(input, nullptr, false);
        if (asset.is_discarded()) { return RHITestResult::fail("Could not parse the reflection fixture"); }

        // Tilt the receiver 22.5 degrees around X. Its mirror ray travels
        // toward the emitter above the visible orthographic rectangle.
        constexpr float halfAngle = -0.19634954084936207f;
        asset["nodes"][0]["rotation"] = {std::sin(halfAngle), 0.0f, 0.0f, std::cos(halfAngle)};
        asset["nodes"][1]["translation"][2] = 1.35f;
        asset["scenes"][0]["nodes"] = {0, 1, 3};
        auto& material = asset["materials"][0];
        material["pbrMetallicRoughness"]["metallicFactor"] = 1.0f;
        material["pbrMetallicRoughness"]["roughnessFactor"] = 0.0f;
        material["extensions"]["KHR_materials_specular"]["specularFactor"] = 1.0f;
        {
            std::ofstream output(fixture);
            output << asset.dump();
            if (!output) { return RHITestResult::fail("Could not write the reflection fixture"); }
        }
        scene::SceneDocument document;
        if (!document.load(fixture)) { return RHITestResult::fail(document.lastLoadResult().error); }
        std::string log;
        // Keep only the off-screen emitter in the tracing representation so
        // this fixture tests incoming radiance independently of receiver self-hits.
        if (!writeAnalyticBoxField(field, document, log, 1) || !writeAnalyticBoxCards(cards, document, 1, log)) {
            return RHITestResult::fail(log);
        }

        RenderGraph graph;
        if (!makeGraph(graph, field, cards, classified_, false, roughSpecular_)) {
            return RHITestResult::fail("Could not build the software reflection graph");
        }
        bench::ValidationRecorder validation;
        auto device = render::createDevice({.applicationName = "Lumen software reflection regression",
            .enableValidation = context.enableValidation, .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true, .enableMeshShader = true, .enableTaskShader = true,
            .enableTaskShaderSubgroupBallot = true, .enableGeometryShader = true, .validationSink = validation.sink()});
        if (!device) { return RHITestResult::fail("Could not initialize the Lumen reflection test device"); }
        auto& gpu = **device;
        const auto& caps = gpu.capabilities();
        if (!caps.meshShader || !caps.taskShader || !caps.geometryShader || !caps.shaderStorageImageExtendedFormats) {
            return RHITestResult::skip("Lumen reflection fixture requires mesh, task and geometry shaders and extended storage image formats");
        }
        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment environment;
        environment.moon.enabled = false;
        environment.sun.enabled = false;
        if (!world.setWorldEnvironment(environment)) { return RHITestResult::fail("Could not disable the fixture sun"); }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 3.0f};
        camera.orthographic = true;
        camera.orthoHeight = kOrthoHeight;
        camera.farPlane = 8.0f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Could not initialize the reflection test camera");
        }
        HistoryResourceManager history;
        if (!history.initialize(gpu)) { return RHITestResult::fail("Could not initialize reflection graph history"); }
        CardUpdateInspector inspector;
        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        if (!executor.compile(gpu, graph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("Software reflection graph compile: " + log);
        }
        const RenderGraphSubmitDesc submission{.graphicsQueue = gpu.getQueue(QueueType::Graphics),
            .historyResources = &history, .recordingWorkerLimit = 1};
        if (roughSpecular_) {
            auto receiver = document.materials()[0];
            uint32_t mixedPixels = 0;
            constexpr std::array ramp{0.0f, 0.29f, 0.32f, 0.35f, 0.38f, 0.399f, 0.401f, 0.6f, 0.85f};
            for (float roughness : ramp) {
                if (receiver.roughnessFactor != roughness) {
                    receiver.roughnessFactor = roughness;
                    if (!document.setMaterialProperties(0, receiver)) {
                        return RHITestResult::fail(std::format("Could not set ramp roughness to {}", roughness));
                    }
                }
                view.cameraCut();
                const auto frame = captureFrame(inspector, executor, submission, false, log);
                if (!frame) { return RHITestResult::fail(log); }
                log = verifyRoughSpecularFrame(*frame, roughness, false, mixedPixels);
                if (!log.empty()) { return RHITestResult::fail(log); }
            }
            receiver.unlit = true;
            if (!document.setMaterialProperties(0, receiver)) { return RHITestResult::fail("Could not set unlit ramp material"); }
            const auto unlit = captureFrame(inspector, executor, submission, false, log);
            if (!unlit) { return RHITestResult::fail(log); }
            log = verifyRoughSpecularFrame(*unlit, receiver.roughnessFactor, true, mixedPixels);
            if (!log.empty()) { return RHITestResult::fail(log); }
            if (mixedPixels == 0u) { return RHITestResult::fail("Roughness ramp never exercised two positive specular sources"); }
            if (validation.failed()) { return RHITestResult::fail("Roughness ramp Vulkan validation: " + validation.snapshot().dump()); }
            return RHITestResult::pass("Rough and dedicated specular match the shared material-weighted blend across the roughness ramp.");
        }
        const auto runFrame = [&](float roughness, bool unlit, uint32_t minHits,
                                  ReflectionHistory expectedHistory = ReflectionHistory::Absent) {
            auto frame = captureFrame(inspector, executor, submission, classified_, log);
            if (frame) {
                log = verifyFrame(*frame, roughness, unlit, minHits, expectedHistory);
                if (log.empty() && classified_) {
                    ReflectionCoverage coverage;
                    log = verifyClassifiedFrame(*frame, false, coverage);
                }
            }
            return frame && log.empty();
        };

        if (!runFrame(0.0f, false, 144u)) { return RHITestResult::fail("Mirror: " + log); }
        auto receiver = document.materials()[0];
        receiver.roughnessFactor = kGlossyRoughness;
        if (!document.setMaterialProperties(0, receiver)) { return RHITestResult::fail("Could not set the rough receiver material"); }
        view.cameraCut();
        if (!runFrame(kGlossyRoughness, false, 64u)) { return RHITestResult::fail("Rough reflection: " + log); }
        if (!runFrame(kGlossyRoughness, false, 0u, ReflectionHistory::FirstVirtual)) {
            return RHITestResult::fail("First accepted reflection history: " + log);
        }
        if (!runFrame(kGlossyRoughness, false, 0u, ReflectionHistory::Accumulated)) {
            return RHITestResult::fail("Accumulated reflection history: " + log);
        }

        // Pan far enough to crop the receiver at the left edge, then reveal it again.
        auto panned = camera;
        panned.eye[0] += kPanDistance;
        panned.center[0] += kPanDistance;
        if (!view.setCamera(panned)) { return RHITestResult::fail("Could not pan the reflection camera"); }
        if (!runFrame(kGlossyRoughness, false, 0u, ReflectionHistory::Accumulated)) {
            return RHITestResult::fail("Reflection history after camera pan: " + log);
        }
        if (!view.setCamera(camera)) { return RHITestResult::fail("Could not restore the reflection camera"); }
        if (!runFrame(kGlossyRoughness, false, 0u, ReflectionHistory::Disoccluded)) {
            return RHITestResult::fail("Reflection history after revealing the receiver: " + log);
        }
        view.cameraCut();
        if (!runFrame(kGlossyRoughness, false, 0u)) {
            return RHITestResult::fail("Reflection history after camera cut: " + log);
        }

        // The dominant-direction factor drops below 0.5 at this roughness.
        receiver.roughnessFactor = kSurfaceHistoryRoughness;
        if (!document.setMaterialProperties(0, receiver)) {
            return RHITestResult::fail("Could not set the surface history fixture");
        }
        view.cameraCut();
        if (!runFrame(kSurfaceHistoryRoughness, false, 0u)) {
            return RHITestResult::fail("Surface reflection history seed: " + log);
        }
        if (!runFrame(kSurfaceHistoryRoughness, false, 0u, ReflectionHistory::FirstSurface)) {
            return RHITestResult::fail("Surface-depth reflection history: " + log);
        }

        receiver.roughnessFactor = 0.8f;
        if (!document.setMaterialProperties(0, receiver)) { return RHITestResult::fail("Could not set the roughness cutoff fixture"); }
        if (!runFrame(0.8f, false, 0u)) { return RHITestResult::fail("Roughness cutoff: " + log); }

        receiver.roughnessFactor = 0.0f;
        receiver.unlit = true;
        if (!document.setMaterialProperties(0, receiver)) { return RHITestResult::fail("Could not set the unlit receiver material"); }
        if (!runFrame(0.0f, true, 0u)) { return RHITestResult::fail("Unlit receiver: " + log); }
        if (classified_) {
            receiver.unlit = false;
            if (!document.setMaterialProperties(0, receiver)) { return RHITestResult::fail("Could not restore the mirror receiver"); }
            camera.eye = {0.0f, 0.3f, 3.0f};
            camera.center = {0.0f, 0.3f, 0.0f};
            camera.orthographic = false;
            camera.fovDegrees = 63.0f;
            if (!view.setCamera(camera)) { return RHITestResult::fail("Could not initialize the reflection handoff camera"); }
            view.cameraCut();
            RenderGraph handoffGraph;
            if (!makeGraph(handoffGraph, field, cards, true, true) ||
                !executor.compile(gpu, handoffGraph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
                return RHITestResult::fail("Reflection handoff graph compile: " + log);
            }
            ReflectionCoverage coverage;
            for (uint32_t frameIndex = 0; frameIndex < 4u; ++frameIndex) {
                auto frame = captureFrame(inspector, executor, submission, true, log);
                if (!frame) { return RHITestResult::fail(log); }
                log = verifyClassifiedFrame(*frame, true, coverage);
                if (!log.empty()) { return RHITestResult::fail("Screen and Mesh SDF handoff: " + log); }
            }
            if (coverage.detailRays == 0 || coverage.gdfRays == 0) {
                return RHITestResult::fail("Reflection handoff did not exercise both world-space ray queues");
            }
            spdlog::info("Reflection handoff: {} Screen hits, {} Mesh SDF hits, {} Mesh SDF rays, {} GDF rays",
                coverage.screenHits, coverage.detailHits, coverage.detailRays, coverage.gdfRays);
        }
        if (validation.failed()) { return RHITestResult::fail("Lumen reflection Vulkan validation: " + validation.snapshot().dump()); }
        return RHITestResult::pass("Resolve reused neighboring hits. Reflection history reprojected, and Bilateral filtered rough reflections before composite.");
    }

private:
    static constexpr float kMaxRoughness = 0.75f;
    static constexpr float kTransitionMaxRoughness = 0.4f;
    static constexpr float kGlossyRoughness = 0.2f;
    static constexpr float kSurfaceHistoryRoughness = 0.68f;
    static constexpr float kMaxTraceDistance = 4.0f;
    static constexpr float kOrthoHeight = 1.25f;
    static constexpr float kPanDistance = 0.12f;
    static constexpr uint32_t kReflectionTileEdge = 8u;
    static constexpr uint32_t kTilesPerAxis = kAtlasEdge / kReflectionTileEdge;
    static constexpr uint32_t kTileCount = kTilesPerAxis * kTilesPerAxis;
    static constexpr size_t kReflectionArtifactCount = 10;
    using ReflectionFrame = std::array<CardCapture, 3>;
    using Pixel = std::array<float, 4>;
    enum class ReflectionHistory { Absent, FirstVirtual, Accumulated, Disoccluded, FirstSurface };
    struct ReflectionCoverage {
        uint32_t screenHits = 0;
        uint32_t detailHits = 0;
        uint32_t detailRays = 0;
        uint32_t gdfRays = 0;
    };

    static bool makeGraph(render::RenderGraph& graph, const std::filesystem::path& field, const std::filesystem::path& cards,
        bool classified, bool traceHandoff, bool roughSpecular = false)
    {
        using render::makeRenderGraphFieldName;
        const auto edge = [&](std::string_view from, std::string_view source, std::string_view to, std::string_view target) {
            return graph.addEdge(makeRenderGraphFieldName(from, source), makeRenderGraphFieldName(to, target));
        };
        if (!graph.addNode("VisibilityBufferPass", "VBuffer", {{"visualization", "none"}, {"enableClusterRtx", false}}) ||
            !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {{"materialBinning", false}, {"outputLinear", true},
                {"exportLumenReceivers", true}, {"exportLumenSpecular", true}, {"exportLumenPreviousPosition", true}}) ||
            !graph.addNode("GlobalDistanceFieldPagesPass", "GDF", {{"distanceFieldPaths", {field.generic_string()}},
                {"center", {0.0f, 0.5f, 0.75f}}, {"extent", 2.5f}, {"resolution", 112}, {"maxPhysicalPages", 1728},
                {"quantized", true}, {"buildObjectGrid", true}, {"persistentPages", true}}) ||
            !graph.addNode("LumenSurfaceCachePass", "SurfaceCache", {{"meshCardPaths", {cards.generic_string()}},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"persistentCards", true}})) {
            return false;
        }
        for (const auto* name : {"visibility", "depth", "rasterInfo"}) {
            if (!edge("VBuffer", name, "Deferred", name)) { return false; }
        }
        if (traceHandoff && (!graph.addNode("LumenScreenTraceSetupPass", "ScreenTrace") ||
            !edge("VBuffer", "depth", "ScreenTrace", "depth") || !edge("Deferred", "color", "ScreenTrace", "color"))) {
            return false;
        }
        if (roughSpecular && (!LumenTemporalInputPass::ensureRegistered() ||
            !graph.addNode("LumenTemporalInputPass", "RoughSpecular"))) {
            return false;
        }
        const auto addReflection = [&](std::string_view name, bool classify) {
            render::RenderGraphProperties properties{{"maxTraceDistance", kMaxTraceDistance}, {"maxRoughness", kMaxRoughness},
                {"dynamicReprojection", true}, {"classifiedTracing", classify}};
            if (roughSpecular) {
                properties.update({{"maxRoughness", kTransitionMaxRoughness}, {"roughSpecular", true}});
            }
            if (traceHandoff) {
                properties.update({{"screenTraces", true}, {"detailTracing", true}, {"meshSDFTraceDistance", 3.0f},
                    {"detailDistanceFieldPaths", {field.generic_string()}}});
            }
            if (!graph.addNode("LumenReflectionPass", std::string(name), std::move(properties))) { return false; }
            if (roughSpecular && !edge("RoughSpecular", "indirectDiffuse", name, "roughSpecular")) { return false; }
            for (const auto* fieldName : {"pageTable", "pageAtlas", "coarseMip", "domain", "objectGrid", "objectGridScene"}) {
                if (!edge("GDF", fieldName, name, fieldName)) { return false; }
            }
            constexpr std::array surfaceBindings{std::pair{"cards", "cards"}, std::pair{"scene", "cardScene"},
                std::pair{"depth", "cardDepth"}, std::pair{"lighting", "cardLighting"}};
            for (const auto& [from, to] : surfaceBindings) {
                if (!edge("SurfaceCache", from, name, to)) { return false; }
            }
            if (traceHandoff) {
                for (const auto* fieldName : {"closestHZB", "previousDepth", "previousColor", "traceView"}) {
                    if (!edge("ScreenTrace", fieldName, name, fieldName)) { return false; }
                }
                if (!edge("VBuffer", "depth", name, "detailDepth")) { return false; }
            }
            return edge("Deferred", "lumenPosition", name, "position") &&
                edge("Deferred", "lumenNormal", name, "normal") &&
                edge("Deferred", "lumenSpecular", name, "specular") &&
                edge("Deferred", "lumenPreviousPosition", name, "previousPosition") &&
                edge("Deferred", "color", name, "sceneColor") && graph.markOutput(makeRenderGraphFieldName(name, "color"));
        };
        return addReflection("Reflections", classified) && (!classified || addReflection("FusedReflections", false));
    }

    static std::optional<ReflectionFrame> captureFrame(CardUpdateInspector& inspector, render::RenderGraphExecutor& executor,
        const render::RenderGraphSubmitDesc& submission, bool classified, std::string& log)
    {
        auto batches = debug::DebugValue::array({
            {{"pass", "Deferred"}, {"resources", debug::DebugValue::array({cardAtlasCapture("Deferred.lumenPosition"),
                cardAtlasCapture("Deferred.lumenSpecular"), cardAtlasCapture("Deferred.color")})}},
            {{"pass", "Reflections"}, {"resources", debug::DebugValue::array({cardAtlasCapture("Reflections.reflections"),
                cardAtlasCapture("Reflections.trace"), cardAtlasCapture("Reflections.rayData"),
                cardAtlasCapture("Reflections.rayHitDistance"), cardAtlasCapture("Reflections.resolvedReflections"),
                cardAtlasCapture("Reflections.resolvedHitDistance"), cardAtlasCapture("Reflections.temporalReflections"),
                cardAtlasCapture("Reflections.temporalState"), cardAtlasCapture("Reflections.bilateralReflections"),
                cardAtlasCapture("Reflections.color")})}},
        });
        if (classified) {
            auto& schedule = batches[1]["resources"];
            schedule.push_back(cardBufferCapture("Reflections.reflectionWorkCounts", 4u));
            schedule.push_back(cardBufferCapture("Reflections.reflectionActiveTiles", kTileCount));
            schedule.push_back(cardBufferCapture("Reflections.reflectionClearTiles", kTileCount));
            schedule.push_back(cardBufferCapture("Reflections.reflectionDispatchArgs", 15u));
            schedule.push_back(cardBufferCapture("Reflections.reflectionRayList", kAtlasPixels));
            batches.push_back({{"pass", "FusedReflections"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("FusedReflections.reflections"), cardAtlasCapture("FusedReflections.trace"),
                cardAtlasCapture("FusedReflections.rayData"), cardAtlasCapture("FusedReflections.rayHitDistance")})}});
        }
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", std::move(batches)}}}};
        if (const auto result = executor.execute(submission); !result) {
            log = std::string(render::resultToString(result));
            return std::nullopt;
        }
        if (!executor.waitForSubmittedWork()) { log = "Could not wait for the reflection frame"; return std::nullopt; }
        inspector.runtime.poll();
        if (inspector.response.value("status", "") != "ok") { log = inspector.response.dump(); return std::nullopt; }
        auto& core = inspector.runtime.core();
        const auto& jobs = inspector.response.at("result").at("jobs");
        ReflectionFrame captures;
        for (size_t index = 0; index < (classified ? captures.size() : captures.size() - 1u); ++index) {
            const auto id = jobs.at(index).at("job").get<std::string>();
            captures[index] = core.completedCapture(id);
            if (!captures[index]) {
                log = core.dispatch({{"method", "jobs.get"}, {"params", {{"job", id}}}}).dump();
                return std::nullopt;
            }
        }
        return captures;
    }

    bool classified_;
    bool roughSpecular_;

    static Pixel readHalfPixel(const debug::DebugArtifact& artifact, size_t pixel)
    {
        const auto halfValues = readSurfaceValue<std::array<uint16_t, 4>>(artifact.bytes, pixel);
        return {halfToFloat(halfValues[0]), halfToFloat(halfValues[1]), halfToFloat(halfValues[2]), halfToFloat(halfValues[3])};
    }

    static std::string verifyRoughSpecularFrame(const ReflectionFrame& frame, float roughness, bool unlit, uint32_t& mixedPixels)
    {
        const auto& deferred = frame[0]->artifacts;
        const auto& reflections = frame[1]->artifacts;
        if (deferred.size() != 3 || reflections.size() < kReflectionArtifactCount ||
            deferred[0].bytes.size() != kAtlasPixels * sizeof(Pixel) ||
            deferred[1].bytes.size() != kAtlasPixels * sizeof(std::array<uint16_t, 4>) ||
            deferred[2].bytes.size() != kAtlasPixels * sizeof(Pixel) ||
            reflections[8].bytes.size() != kAtlasPixels * sizeof(std::array<uint16_t, 4>) ||
            reflections[9].bytes.size() != kAtlasPixels * sizeof(Pixel)) {
            return "Unexpected rough specular ramp readback layout";
        }
        uint32_t receivers = 0;
        for (size_t pixel = 0; pixel < kAtlasPixels; ++pixel) {
            const auto position = readSurfaceValue<Pixel>(deferred[0].bytes, pixel);
            const auto specular = readHalfPixel(deferred[1], pixel);
            const auto base = readSurfaceValue<Pixel>(deferred[2].bytes, pixel);
            const auto dedicated = readHalfPixel(reflections[8], pixel);
            const auto combined = readSurfaceValue<Pixel>(reflections[9].bytes, pixel);
            const bool receiver = position[3] > 0.0f && (specular[0] > 0.0f || specular[1] > 0.0f || specular[2] > 0.0f);
            const size_t x = pixel % kAtlasEdge;
            const size_t y = pixel / kAtlasEdge;
            if (unlit && receiver && x >= 52 && x < 76 && y >= 52 && y < 76) {
                return "Unlit ramp receiver received indirect specular";
            }
            const float alpha = std::clamp((kTransitionMaxRoughness - specular[3]) * 10.0f, 0.0f, 1.0f);
            const bool rampReceiver = receiver && std::abs(roughness - specular[3]) < 0.001f;
            receivers += rampReceiver;
            mixedPixels += rampReceiver && alpha > 0.0f && alpha < 1.0f && dedicated[3] > 0.0f && dedicated[0] > 0.0f;
            if (base[3] != combined[3]) { return "Roughness transition changed scene alpha"; }
            for (size_t channel = 0; channel < 3; ++channel) {
                float expected = base[channel];
                if (receiver) {
                    const float rough = (1.0f - alpha) * LumenTemporalInputPass::kConstantLighting[channel];
                    const float glossy = alpha > 0.0f && dedicated[3] > 0.0f ? alpha * dedicated[channel] : 0.0f;
                    expected += (rough + glossy) * specular[channel];
                }
                if (!(std::abs(combined[channel] - expected) <= std::max(0.000025f, std::abs(expected) * 0.0002f))) {
                    return std::format("Roughness {} pixel {} channel {} did not match the complementary fade, got {}, expected {}",
                        roughness, pixel, channel, combined[channel], expected);
                }
            }
        }
        return !unlit && receivers < 144u ? "Roughness ramp did not render enough receiver pixels" : std::string{};
    }

    static std::string verifyClassifiedFrame(const ReflectionFrame& frame, bool traceHandoff, ReflectionCoverage& coverage)
    {
        const auto& staged = frame[1]->artifacts;
        const auto& fused = frame[2]->artifacts;
        constexpr std::array imageStrides{8u, 16u, 8u, 2u};
        constexpr std::array bufferSizes{4u, kTileCount, kTileCount, 15u, uint32_t(kAtlasPixels)};
        if (staged.size() != kReflectionArtifactCount + bufferSizes.size() || fused.size() != imageStrides.size()) {
            return "Missing classified reflection comparison artifacts";
        }
        for (size_t image = 0; image < imageStrides.size(); ++image) {
            if (staged[image].bytes.size() != kAtlasPixels * imageStrides[image] ||
                fused[image].bytes.size() != staged[image].bytes.size()) {
                return "Unexpected classified reflection image readback layout";
            }
        }
        for (size_t buffer = 0; buffer < bufferSizes.size(); ++buffer) {
            if (staged[kReflectionArtifactCount + buffer].bytes.size() != bufferSizes[buffer] * sizeof(uint32_t)) {
                return "Unexpected classified reflection work buffer layout";
            }
        }
        const auto& counterBytes = staged[kReflectionArtifactCount].bytes;
        const auto [activeTiles, clearTiles, detailRays, gdfRays] = readSurfaceValue<std::array<uint32_t, 4>>(counterBytes, 0);
        if (activeTiles > kTileCount || clearTiles != kTileCount - activeTiles || gdfRays > kAtlasPixels ||
            detailRays > kAtlasPixels || (!traceHandoff && detailRays != 0)) {
            return "Classified reflection counters exceed capacity or lost a tile";
        }
        constexpr float kScreenHit = 5.0f;
        constexpr float kMeshSDFHit = 9.0f;
        std::array<bool, kTileCount> tileHasRay{};
        std::array<bool, kAtlasPixels> needsGDF{};
        uint32_t screenHits = 0, detailHits = 0, expectedGDFRays = 0;
        for (size_t pixel = 0; pixel < kAtlasPixels; ++pixel) {
            const auto stagedTrace = readSurfaceValue<Pixel>(staged[1].bytes, pixel);
            const auto fusedTrace = readSurfaceValue<Pixel>(fused[1].bytes, pixel);
            const auto stagedRay = readSurfaceValue<std::array<uint16_t, 4>>(staged[2].bytes, pixel);
            const auto fusedRay = readSurfaceValue<std::array<uint16_t, 4>>(fused[2].bytes, pixel);
            const auto stagedDistance = readSurfaceValue<uint16_t>(staged[3].bytes, pixel);
            const auto fusedDistance = readSurfaceValue<uint16_t>(fused[3].bytes, pixel);
            // Separate trace kernels can round a world-space hit to an adjacent R16F
            // centimeter code. Keep the hit sign and the untraced sentinel exact.
            const bool distancesMatch = stagedDistance == fusedDistance ||
                (traceHandoff && stagedRay[3] != 0 && ((stagedDistance ^ fusedDistance) & 0x8000u) == 0u &&
                    std::abs(int(stagedDistance) - int(fusedDistance)) == 1);
            if (stagedRay != fusedRay || !distancesMatch ||
                !std::equal(stagedTrace.begin() + 1, stagedTrace.end(), fusedTrace.begin() + 1) ||
                !(std::abs(stagedTrace[0] - fusedTrace[0]) <= 0.001f)) {
                return std::format("Classified reflection trace differs from fused at pixel {} (class {} vs {}, "
                    "distance {} vs {} m, packed 0x{:04x} vs 0x{:04x}, ray equal {})", pixel, stagedTrace[1], fusedTrace[1],
                    stagedTrace[0], fusedTrace[0], stagedDistance, fusedDistance, stagedRay == fusedRay);
            }
            const auto stagedLighting = readHalfPixel(staged[0], pixel);
            const auto fusedLighting = readHalfPixel(fused[0], pixel);
            if (!std::ranges::equal(stagedLighting, fusedLighting, [](float a, float b) {
                return std::abs(a - b) <= std::max(0.0001f, std::abs(b) * 0.001f);
            })) {
                return std::format("Classified reflection radiance differs from fused at pixel {} (class {}, "
                    "RGB [{}, {}, {}] vs [{}, {}, {}])", pixel, stagedTrace[1], stagedLighting[0], stagedLighting[1],
                    stagedLighting[2], fusedLighting[0], fusedLighting[1], fusedLighting[2]);
            }
            if (stagedRay[3] == 0) { continue; }
            const auto tile = (pixel / kAtlasEdge / kReflectionTileEdge) * kTilesPerAxis +
                pixel % kAtlasEdge / kReflectionTileEdge;
            tileHasRay[tile] = true;
            screenHits += stagedTrace[1] == kScreenHit;
            detailHits += stagedTrace[1] == kMeshSDFHit;
            needsGDF[pixel] = stagedTrace[1] != kScreenHit && stagedTrace[1] != kMeshSDFHit;
            expectedGDFRays += needsGDF[pixel];
        }
        if (detailHits > detailRays || detailRays > expectedGDFRays + detailHits || gdfRays != expectedGDFRays) {
            return std::format("Invalid reflection handoff counts ({} Screen hits, {} Detail hits, {} Detail rays, {} GDF rays, "
                "{} expected GDF rays)", screenHits, detailHits, detailRays, gdfRays, expectedGDFRays);
        }
        std::array<bool, kTileCount> visitedTiles{};
        const auto checkTiles = [&](size_t buffer, uint32_t count, bool active) {
            for (uint32_t index = 0; index < count; ++index) {
                const uint32_t packed = readSurfaceValue<uint32_t>(staged[buffer].bytes, index);
                const uint32_t x = packed & 0xfffu, y = packed >> 12u;
                if (x >= kTilesPerAxis || y >= kTilesPerAxis) { return false; }
                const uint32_t tile = y * kTilesPerAxis + x;
                if (visitedTiles[tile] || tileHasRay[tile] != active) { return false; }
                visitedTiles[tile] = true;
            }
            return true;
        };
        if (!checkTiles(kReflectionArtifactCount + 1u, activeTiles, true) ||
            !checkTiles(kReflectionArtifactCount + 2u, clearTiles, false)) {
            return "Active and clear reflection tile lists did not partition the view";
        }
        const auto& args = staged[kReflectionArtifactCount + 3u].bytes;
        const auto checkArgs = [&](size_t index, uint32_t expectedX) {
            const auto [x, y, z] = readSurfaceValue<std::array<uint32_t, 3>>(args, index);
            return x == expectedX && z == 1u && (y == 1u || (x == 0 && y == 0));
        };
        if (!checkArgs(0, activeTiles) || !checkArgs(1, clearTiles) ||
            !(checkArgs(2, activeTiles) || checkArgs(2, (activeTiles + 15u) / 16u)) ||
            (traceHandoff && !checkArgs(3, (detailRays + 63u) / 64u)) || !checkArgs(4, (gdfRays + 63u) / 64u)) {
            return "Indirect reflection arguments did not match their compacted work counts";
        }
        const auto& compacted = staged[kReflectionArtifactCount + 4u].bytes;
        for (uint32_t index = 0; index < gdfRays; ++index) {
            const uint32_t packed = readSurfaceValue<uint32_t>(compacted, index);
            const uint32_t x = packed & 0x3fffu, y = packed >> 14u;
            if (x >= kAtlasEdge || y >= kAtlasEdge || !needsGDF[y * kAtlasEdge + x]) {
                return "GDF reflection queue contained a duplicate ray or a ray completed by an earlier stage";
            }
            needsGDF[y * kAtlasEdge + x] = false;
        }
        coverage.screenHits += screenHits;
        coverage.detailHits += detailHits;
        coverage.detailRays += detailRays;
        coverage.gdfRays += gdfRays;
        return {};
    }

    static bool withinBilateralNeighborhood(const debug::DebugArtifact& input, uint32_t x, uint32_t y,
        const Pixel& temporal, const Pixel& bilateral)
    {
        constexpr uint32_t kRadius = 8;
        Pixel minimum = temporal;
        Pixel maximum = temporal;
        for (uint32_t tapY = y - kRadius; tapY <= y + kRadius; ++tapY) {
            for (uint32_t tapX = x - kRadius; tapX <= x + kRadius; ++tapX) {
                const Pixel tap = readHalfPixel(input, size_t(tapY) * kAtlasEdge + tapX);
                if (tap[3] <= 0.0f) { continue; }
                for (size_t channel = 0; channel < 3; ++channel) {
                    minimum[channel] = std::min(minimum[channel], tap[channel]);
                    maximum[channel] = std::max(maximum[channel], tap[channel]);
                }
            }
        }
        // The reversible luminance tonemap rescales positive sample weights and preserves their convex hull.
        for (size_t channel = 0; channel < 3; ++channel) {
            const float tolerance = std::max(0.0001f, maximum[channel] * 0.001f);
            if (bilateral[channel] < minimum[channel] - tolerance || bilateral[channel] > maximum[channel] + tolerance) {
                return false;
            }
        }
        return true;
    }

    static std::string verifyFrame(const ReflectionFrame& frame, float roughness, bool unlit, uint32_t minHits,
        ReflectionHistory expectedHistory)
    {
        const auto& deferred = frame[0]->artifacts;
        const auto& reflections = frame[1]->artifacts;
        const auto matchesLayout = [](const auto& artifacts, const auto& strides) {
            return artifacts.size() >= strides.size() && std::equal(strides.begin(), strides.end(), artifacts.begin(),
                [](size_t stride, const auto& artifact) {
                    return artifact.bytes.size() == kAtlasPixels * stride;
                });
        };
        if (!matchesLayout(deferred, std::array{16u, 8u, 16u}) ||
            !matchesLayout(reflections, std::array{8u, 16u, 8u, 2u, 8u, 2u, 8u, 4u, 8u, 16u})) {
            return "Unexpected reflection readback layout";
        }
        constexpr Pixel untraced{-1.0f, 8.0f, -1.0f, 0.0f};
        constexpr Pixel invalidResolve{65024.0f, 65024.0f, 64512.0f, 0.0f};
        constexpr uint16_t halfMaxFinite = 0x7bffu;
        constexpr uint16_t halfPositiveInfinity = 0x7c00u;
        constexpr float maxHitDistance = kMaxTraceDistance * 100.0f;
        const bool firstHistory = expectedHistory == ReflectionHistory::FirstVirtual ||
            expectedHistory == ReflectionHistory::FirstSurface;
        const float expectedMethod = expectedHistory == ReflectionHistory::FirstSurface ? 2.0f : 1.0f;
        const bool checkFreshBilateral = expectedHistory == ReflectionHistory::Absent && roughness == kGlossyRoughness;
        uint32_t hits = 0, background = 0, reconstructedMisses = 0;
        uint32_t acceptedHistoryPixels = 0, blendedPixels = 0, revealedPixels = 0, filteredPixels = 0;
        for (uint32_t y = 0; y < kAtlasEdge; ++y) {
            for (uint32_t x = 0; x < kAtlasEdge; ++x) {
                const size_t pixel = size_t(y) * kAtlasEdge + x;
                const auto position = readSurfaceValue<Pixel>(deferred[0].bytes, pixel);
                const auto specular = readHalfPixel(deferred[1], pixel);
                const auto baseColor = readSurfaceValue<Pixel>(deferred[2].bytes, pixel);
                const auto raw = readHalfPixel(reflections[0], pixel);
                const auto trace = readSurfaceValue<Pixel>(reflections[1].bytes, pixel);
                const auto ray = readHalfPixel(reflections[2], pixel);
                const auto rawDistanceBits = readSurfaceValue<uint16_t>(reflections[3].bytes, pixel);
                const auto resolved = readHalfPixel(reflections[4], pixel);
                const auto resolvedDistanceBits = readSurfaceValue<uint16_t>(reflections[5].bytes, pixel);
                const auto temporal = readHalfPixel(reflections[6], pixel);
                const auto state = readSurfaceValue<std::array<uint16_t, 2>>(reflections[7].bytes, pixel);
                const float age = halfToFloat(state[0]);
                const float method = halfToFloat(state[1]);
                const auto bilateral = readHalfPixel(reflections[8], pixel);
                const auto color = readSurfaceValue<Pixel>(reflections[9].bytes, pixel);
                const bool center = x >= 52 && x < 76 && y >= 52 && y < 76;
                if (!center && position[3] <= 0.0f) { ++background; }
                if (center && !unlit && (!(position[3] > 0.0f) || !(specular[0] > 0.0f) ||
                    std::abs(specular[3] - roughness) >= 0.001f)) {
                    return "Deferred did not export the expected reflective material at the receiver";
                }
                if (center && unlit && (specular[0] != 0.0f || specular[1] != 0.0f || specular[2] != 0.0f)) {
                    return "Deferred exported a specular lobe for the unlit receiver";
                }
                const bool traced = !unlit && position[3] > 0.0f && specular[3] < kMaxRoughness &&
                    (specular[0] > 0.0f || specular[1] > 0.0f || specular[2] > 0.0f);
                if (!traced) {
                    if (raw != Pixel{} || trace != untraced || ray != Pixel{} || rawDistanceBits != 0) {
                        return "Invalid, unlit or roughness-filtered pixel produced a reflection ray";
                    }
                    // Resolve writes FLT_MAX, which overflows the R16F image conversion.
                    if (resolved != invalidResolve ||
                        (resolvedDistanceBits != halfMaxFinite && resolvedDistanceBits != halfPositiveInfinity)) {
                        return "Untraced pixel did not write the invalid Resolve values at " + std::to_string(pixel) +
                            " (RGB " + std::to_string(resolved[0]) + ", " + std::to_string(resolved[1]) + ", " +
                            std::to_string(resolved[2]) + ", fade " + std::to_string(resolved[3]) +
                            ", half distance bits " + std::to_string(resolvedDistanceBits) + ")";
                    }
                    if (temporal != invalidResolve || age != 0.0f || method != 0.0f) {
                        return "Untraced pixel did not write the invalid reflection history values";
                    }
                    if (bilateral != invalidResolve) { return "Bilateral changed the invalid reflection sentinel"; }
                } else {
                    const float fade = std::clamp((kMaxRoughness - specular[3]) * 10.0f, 0.0f, 1.0f);
                    if (!(std::abs(raw[3] - fade) < 0.001f) || raw[3] != resolved[3]) {
                        return "Incorrect roughness fade";
                    }
                    const float directionLengthSq = ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2];
                    if (!(std::abs(directionLengthSq - 1.0f) < 0.002f && ray[3] > 0.0f && std::isfinite(ray[3]))) {
                        return "Trace did not preserve a unit ray direction and positive reciprocal PDF";
                    }
                    const float rawDistance = halfToFloat(rawDistanceBits);
                    const float resolvedDistance = halfToFloat(resolvedDistanceBits);
                    const bool hit = trace[1] == 2.0f;
                    if (hit) {
                        if (!std::signbit(rawDistance) ||
                            !(std::abs(-rawDistance - trace[0] * 100.0f) <= 0.1251f)) {
                            return "Packed ray distance did not match the signed centimeter hit";
                        }
                    } else if (rawDistance != maxHitDistance || raw[0] != 0.0f || raw[1] != 0.0f || raw[2] != 0.0f) {
                        return "A valid miss did not retain its maximum ray distance and black radiance";
                    }
                    if (!(resolvedDistance >= 0.0f && resolvedDistance <= std::abs(rawDistance))) {
                        return "Resolve distance exceeded the center ray distance";
                    }
                    if (center && trace[0] > 0.5f && trace[0] < 3.0f && hit && trace[2] == 0.0f &&
                        trace[3] == 3.0f && raw[0] > 1.0f && raw[1] > 0.0f && raw[2] > 0.0f) {
                        ++hits;
                    }
                    if (roughness == 0.0f && resolvedDistance != std::abs(rawDistance)) {
                        return "Mirror Resolve changed the center hit distance";
                    }
                    if (!hit && resolvedDistance < maxHitDistance && resolved[0] > 0.01f) { ++reconstructedMisses; }
                    const bool validState = (age == 0.0f && method == 0.0f) ||
                        (age >= 1.0f && age <= 12.0f && (method == 1.0f || method == 2.0f));
                    if (!validState || temporal[3] != resolved[3]) { return "Invalid reflection history state or fade"; }
                    if (bilateral[3] != temporal[3]) { return "Bilateral changed the roughness fade"; }
                    if (expectedHistory == ReflectionHistory::Absent && age != 0.0f) {
                        return "Reflection history survived a first frame or camera cut";
                    }
                    // The reference's half-code R8 bias can round zero to one UNORM step.
                    constexpr float kFirstHistoryAgeLimit = 1.0f + 32.0f / 255.0f + 0.0005f;
                    if (firstHistory && age > kFirstHistoryAgeLimit) {
                        return "New reflection history advanced beyond the seed and R8 quantization";
                    }
                    if (center && method == expectedMethod) { ++acceptedHistoryPixels; }
                    constexpr float kPreviousLeftEdge = kPanDistance - kOrthoHeight * 0.5f;
                    constexpr float kEdgeMargin = kOrthoHeight / kAtlasEdge;
                    if (expectedHistory == ReflectionHistory::Disoccluded && position[0] < kPreviousLeftEdge - kEdgeMargin) {
                        ++revealedPixels;
                        if (age != 0.0f) { return "Newly revealed receiver reused off-screen reflection history"; }
                    }
                }
                bool blended = false, filtered = false;
                for (size_t channel = 0; channel < 3; ++channel) {
                    if (traced && roughness == 0.0f &&
                        !(std::abs(resolved[channel] - raw[channel]) <= std::max(0.0001f, raw[channel] * 0.001f))) {
                        return "Mirror Resolve changed the center radiance";
                    }
                    if (!(temporal[channel] >= 0.0f && std::isfinite(temporal[channel]))) {
                        return "Temporal produced invalid radiance";
                    }
                    const float temporalDifference = std::abs(temporal[channel] - resolved[channel]);
                    const float colorTolerance = std::max(0.0001f, resolved[channel] * 0.001f);
                    if (traced && age <= 1.0f && !(temporalDifference <= colorTolerance)) {
                        return "Temporal modified radiance before reflection history acquired weight";
                    }
                    blended |= age > 1.0f && temporalDifference > colorTolerance;
                    if (!(bilateral[channel] >= 0.0f && std::isfinite(bilateral[channel]))) {
                        return "Bilateral produced invalid radiance";
                    }
                    const float filterDifference = std::abs(bilateral[channel] - temporal[channel]);
                    const float filterTolerance = std::max(0.0001f, temporal[channel] * 0.001f);
                    if (traced && roughness == 0.0f && filterDifference > filterTolerance) {
                        return "Bilateral changed a mirror reflection";
                    }
                    filtered |= filterDifference > filterTolerance;
                    const float expected = baseColor[channel] +
                        std::max(bilateral[channel] * bilateral[3] * specular[channel], 0.0f);
                    if (!(std::abs(color[channel] - expected) <= 0.0001f)) {
                        return "Reflection composite differs from scene color plus weighted bilateral radiance";
                    }
                }
                if (color[3] != baseColor[3]) { return "Reflection composite changed scene alpha"; }
                if (center && blended) { ++blendedPixels; }
                if (center && traced && checkFreshBilateral) {
                    if (!withinBilateralNeighborhood(reflections[6], x, y, temporal, bilateral)) {
                        return "Bilateral radiance fell outside its eight-pixel neighborhood";
                    }
                    if (filtered) { ++filteredPixels; }
                }
            }
        }
        if (background < 64) { return "The reflection fixture did not contain uncovered pixels"; }
        if (hits < minHits) { return "Too few reflected off-screen emitter pixels: " + std::to_string(hits); }
        if (roughness == kGlossyRoughness && reconstructedMisses == 0) {
            return "Rough Resolve did not reconstruct radiance and distance for any valid miss from neighboring hits";
        }
        if (expectedHistory != ReflectionHistory::Absent && acceptedHistoryPixels < 64u) {
            return "Too few receiver pixels retained the expected reflection history method: " +
                std::to_string(acceptedHistoryPixels);
        }
        if ((expectedHistory == ReflectionHistory::Accumulated || expectedHistory == ReflectionHistory::Disoccluded) &&
            blendedPixels < 16u) {
            return "Too few receiver pixels blended with accumulated reflection history: " + std::to_string(blendedPixels);
        }
        if (expectedHistory == ReflectionHistory::Disoccluded && revealedPixels < 16u) {
            return "Fixture did not reveal enough reflective pixels after panning";
        }
        if (checkFreshBilateral && filteredPixels < 16u) {
            return "Too few freshly traced receiver pixels were filtered by Bilateral: " + std::to_string(filteredPixels);
        }
        return {};
    }
};

METALLIC_REGISTER_RHI_TEST(LumenReflectionTest);

class LumenClassifiedReflectionTest final : public LumenReflectionTest {
public:
    LumenClassifiedReflectionTest() : LumenReflectionTest(Variant::Classified) {}
};

METALLIC_REGISTER_RHI_TEST(LumenClassifiedReflectionTest);

class LumenRoughSpecularTransitionTest final : public LumenReflectionTest {
public:
    LumenRoughSpecularTransitionTest() : LumenReflectionTest(Variant::RoughSpecularTransition) {}
};

METALLIC_REGISTER_RHI_TEST(LumenRoughSpecularTransitionTest);

debug::DebugValue cardFloatBufferCapture(std::string id, uint32_t count)
{
    return {{"id", std::move(id)}, {"layout", "f32"}, {"count", count}};
}

class LumenHistoryFixTest final : public RHITest {
public:
    LumenHistoryFixTest()
    {
        name = "lumen_history_fix";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        scene::SceneDocument document;
        RenderGraph graph;
        std::string log;
        if (!loadSingleBounceFixture(context, document, graph, log)) { return RHITestResult::fail(log); }
        if (!prepareGraph(graph)) { return RHITestResult::fail("Could not wire the Lumen HistoryFix test graph"); }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 2.2f};
        camera.center = {0.0f, 0.0f, 0.0f};
        camera.fovDegrees = 42.0f;
        camera.farPlane = 8.0f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kSingleBounceEdge, kSingleBounceEdge)) {
            return RHITestResult::fail("Could not initialize the HistoryFix camera");
        }
        bench::ValidationRecorder validation;
        CardUpdateInspector inspector;
        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        preview.bindRenderView(&view);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false, context.enableValidation, validation.sink())) {
            return RHITestResult::fail("HistoryFix preview setup: " + preview.lastLog());
        }
        preview.setEnvironment({.enabled = false, .visible = false});
        if (!preview.setWorldEnvironment(environment::WorldEnvironment{}) || !preview.setLighting(document.lighting())) {
            return RHITestResult::fail("Could not initialize the HistoryFix scene");
        }
        preview.setRecordingWorkerLimit(1);
        preview.setDebugObserver(&inspector);
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "Deferred"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("Deferred.lumenPosition"), cardAtlasCapture("Deferred.lumenNormal"),
                cardAtlasCapture("Deferred.lumenDiffuseAlbedo"), cardAtlasCapture("Deferred.color")})}},
            {{"pass", "Temporal"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("Temporal.historyFixTempDiffuse"), cardAtlasCapture("Temporal.indirectDiffuse"),
                cardAtlasCapture("Temporal.historyWeight"), cardAtlasCapture("Temporal.color")})}},
        })}}}};

        std::array<CardCapture, 2> frame;
        auto renderAndVerifyDisoccluded = [&](std::string_view label, float& outTvBefore, float& outTvAfter) -> std::string {
            if (auto err = captureFrame(graph, preview, inspector, frame); !err.empty()) { return err; }
            double sumBefore = 0.0, sumAfter = 0.0;
            uint32_t pairs = 0, litPixels = 0;
            for (uint32_t y = 0; y < kSingleBounceEdge; ++y) {
                for (uint32_t x = 0; x < kSingleBounceEdge; ++x) {
                    const size_t pixel = size_t(y) * kSingleBounceEdge + x;
                    const auto pos = readSurfaceValue<std::array<float, 4>>(frame[0]->artifacts[0].bytes, pixel);
                    const auto albedo = readHalf4(frame[0]->artifacts[2], pixel);
                    const auto direct = readSurfaceValue<std::array<float, 4>>(frame[0]->artifacts[3].bytes, pixel);
                    const auto indirect = readHalf4(frame[1]->artifacts[1], pixel);
                    const float weight = readSurfaceValue<float>(frame[1]->artifacts[2].bytes, pixel);
                    const auto color = readSurfaceValue<std::array<float, 4>>(frame[1]->artifacts[3].bytes, pixel);
                    if (weight != 0.0f) {
                        return std::format("{}: disoccluded frame retained non-zero history weight {} at pixel {}", label, weight, pixel);
                    }
                    for (size_t c = 0; c < 3; ++c) {
                        if (!std::isfinite(indirect[c]) || indirect[c] < 0.0f) {
                            return std::format("{}: non-finite or negative indirect diffuse at pixel {}", label, pixel);
                        }
                        if (std::abs(color[c] - (direct[c] + indirect[c])) > std::max(0.0005f, std::abs(indirect[c]) * 0.002f)) {
                            return std::format("{}: composite color mismatch at pixel {}", label, pixel);
                        }
                    }
                    if (pos[3] <= 0.0f) {
                        if (indirect[0] != 0.0f || indirect[1] != 0.0f || indirect[2] != 0.0f) {
                            return std::format("{}: background pixel received indirect lighting", label);
                        }
                        continue;
                    }
                    if (indirect[0] > 0.005f || indirect[1] > 0.005f || indirect[2] > 0.005f) { ++litPixels; }
                    if (x + 1u < kSingleBounceEdge) {
                        const size_t rightPixel = pixel + 1u;
                        const auto posR = readSurfaceValue<std::array<float, 4>>(frame[0]->artifacts[0].bytes, rightPixel);
                        if (posR[3] > 0.0f && std::abs(posR[3] - pos[3]) < 0.02f * pos[3]) {
                            const auto n0 = readHalf4(frame[0]->artifacts[1], pixel);
                            const auto n1 = readHalf4(frame[0]->artifacts[1], rightPixel);
                            const float ndot = n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2];
                            if (ndot > 0.99f) {
                                const auto temp0 = readHalf4(frame[1]->artifacts[0], pixel);
                                const auto temp1 = readHalf4(frame[1]->artifacts[0], rightPixel);
                                const auto albedoR = readHalf4(frame[0]->artifacts[2], rightPixel);
                                const auto indR = readHalf4(frame[1]->artifacts[1], rightPixel);
                                for (size_t c = 0; c < 3; ++c) {
                                    const float unfixed0 = temp0[c] * albedo[c] * albedo[3];
                                    const float unfixed1 = temp1[c] * albedoR[c] * albedoR[3];
                                    sumBefore += std::abs(unfixed0 - unfixed1);
                                    sumAfter += std::abs(indirect[c] - indR[c]);
                                }
                                ++pairs;
                            }
                        }
                    }
                }
            }
            if (litPixels < 200u || pairs < 200u) {
                return std::format("{}: insufficient lit receiver coverage ({} lit, {} coplanar pairs)", label, litPixels, pairs);
            }
            outTvBefore = float(sumBefore / double(pairs));
            outTvAfter = float(sumAfter / double(pairs));
            if (!(outTvBefore > 0.0001f && outTvAfter < outTvBefore * 0.85f)) {
                return std::format("{}: HistoryFix did not smooth disoccluded noise (before {:.6f}, after {:.6f})",
                    label, outTvBefore, outTvAfter);
            }
            return {};
        };

        float f0Before = 0.0f, f0After = 0.0f;
        if (auto err = renderAndVerifyDisoccluded("Frame 0", f0Before, f0After); !err.empty()) { return RHITestResult::fail(err); }

        // Accumulate past historyFixNumFrames (4) and verify converged pixels pass through identically.
        for (uint32_t step = 0; step < 5u; ++step) {
            if (auto err = captureFrame(graph, preview, inspector, frame); !err.empty()) { return RHITestResult::fail(err); }
        }
        uint32_t convergedChecked = 0, litConverged = 0;
        for (size_t pixel = 0; pixel < kAtlasPixels; ++pixel) {
            const auto pos = readSurfaceValue<std::array<float, 4>>(frame[0]->artifacts[0].bytes, pixel);
            if (pos[3] <= 0.0f) { continue; }
            const float weight = readSurfaceValue<float>(frame[1]->artifacts[2].bytes, pixel);
            if (weight < 0.79f) { continue; }
            const auto albedo = readHalf4(frame[0]->artifacts[2], pixel);
            const auto temp = readHalf4(frame[1]->artifacts[0], pixel);
            const auto indirect = readHalf4(frame[1]->artifacts[1], pixel);
            for (size_t c = 0; c < 3; ++c) {
                const float expected = temp[c] * albedo[c] * albedo[3];
                if (std::abs(indirect[c] - expected) > std::max(0.0005f, expected * 0.002f)) {
                    return RHITestResult::fail(std::format(
                        "Converged pixel {} channel {} diverged from HistoryFix pass-through ({} vs {})",
                        pixel, c, indirect[c], expected));
                }
            }
            if (indirect[0] > 0.005f || indirect[1] > 0.005f || indirect[2] > 0.005f) { ++litConverged; }
            ++convergedChecked;
        }
        if (convergedChecked < 200u || litConverged < 200u) {
            return RHITestResult::fail(std::format("Too few converged lit receiver pixels checked ({} converged, {} lit)",
                convergedChecked, litConverged));
        }

        // Camera cut resets history and re-engages HistoryFix smoothing.
        view.cameraCut();
        float cutBefore = 0.0f, cutAfter = 0.0f;
        if (auto err = renderAndVerifyDisoccluded("Camera cut", cutBefore, cutAfter); !err.empty()) { return RHITestResult::fail(err); }
        if (validation.failed()) {
            return RHITestResult::fail("HistoryFix Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass(std::format("HistoryFix smoothed disoccluded TV {:.5f}->{:.5f} (cut {:.5f}->{:.5f}) "
            "and passed {} converged pixels through verbatim", f0Before, f0After, cutBefore, cutAfter, convergedChecked));
    }

private:
    static std::array<float, 4> readHalf4(const debug::DebugArtifact& artifact, size_t pixel)
    {
        const auto h = readSurfaceValue<std::array<uint16_t, 4>>(artifact.bytes, pixel);
        return {halfToFloat(h[0]), halfToFloat(h[1]), halfToFloat(h[2]), halfToFloat(h[3])};
    }

    static bool prepareGraph(render::RenderGraph& graph)
    {
        using namespace render;
        const auto* deferred = graph.findNode("Deferred");
        const auto* gather = graph.findNode("Gather");
        if (!deferred || !gather) { return false; }
        auto deferredProps = deferred->properties;
        deferredProps.update({{"exportLumenPreviousPosition", true}, {"exportLumenDiffuseAlbedo", true}});
        auto gatherProps = gather->properties;
        gatherProps.update({{"finalGather", true}, {"irradianceFormat", "SH3"}, {"exportIndirectIrradiance", true},
            {"stochasticInterpolation", true}, {"activeProbeDispatch", true}, {"compactProbeAtlas", true}});
        if (!graph.setNodeProperties(deferred->id, std::move(deferredProps)) ||
            !graph.setNodeProperties(gather->id, std::move(gatherProps)) ||
            !graph.addNode("LumenTemporalGatherPass", "Temporal", {{"dynamicReprojection", true},
                {"maxFramesAccumulated", 8u}, {"historyFix", true}, {"historyFixNumFrames", 4.0f},
                {"historyFixNumSamples", 8u}, {"historyFixKernelRadius", 16.0f}, {"historyFixDepthWeightScale", 10000.0f}})) {
            return false;
        }
        return graph.addEdge("Deferred.lumenPosition", "Temporal.position") &&
            graph.addEdge("Deferred.lumenNormal", "Temporal.normal") &&
            graph.addEdge("Deferred.lumenPreviousPosition", "Temporal.previousPosition") &&
            graph.addEdge("Deferred.lumenDiffuseAlbedo", "Temporal.diffuseAlbedo") &&
            graph.addEdge("Deferred.color", "Temporal.directColor") &&
            graph.addEdge("Gather.indirectIrradiance", "Temporal.currentIndirectDiffuse") &&
            graph.markOutput("Temporal.color");
    }

    static std::string captureFrame(render::RenderGraph& graph, render::RenderGraphPreviewRenderer& preview,
        CardUpdateInspector& inspector, std::array<CardCapture, 2>& frame)
    {
        if (!preview.render(graph, kSingleBounceEdge, kSingleBounceEdge, "Temporal.color", false)) {
            return "HistoryFix render failed: " + preview.lastLog();
        }
        inspector.runtime.poll();
        const auto& response = inspector.response;
        if (response.value("status", "") != "ok") { return response.dump(); }
        auto& core = inspector.runtime.core();
        const auto& jobs = response.at("result").at("jobs");
        for (size_t index = 0; index < frame.size(); ++index) {
            const auto id = jobs.at(index).at("job").get<std::string>();
            frame[index] = core.completedCapture(id);
            if (!frame[index]) { return core.dispatch({{"method", "jobs.get"}, {"params", {{"job", id}}}}).dump(); }
            if (frame[index]->artifacts.size() != 4u) { return "Unexpected HistoryFix capture artifact count"; }
        }
        return {};
    }
};

METALLIC_REGISTER_RHI_TEST(LumenHistoryFixTest);

class LumenScreenProbeDisocclusionTest final : public RHITest {
public:
    LumenScreenProbeDisocclusionTest()
    {
        name = "lumen_screen_probe_disocclusion";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        scene::SceneDocument document;
        RenderGraph graph;
        std::string log;
        if (!loadSingleBounceFixture(context, document, graph, log)) { return RHITestResult::fail(log); }
        const auto blocker = std::ranges::find_if(document.renderNodes(), [&](const auto& node) {
            return document.renderPrimitives()[node.renderPrimitiveIndex].meshIndex == 2;
        });
        if (blocker == document.renderNodes().end() || !prepareGraph(graph)) {
            return RHITestResult::fail("Could not configure ScreenProbeDisocclusion fixture");
        }
        const auto blockerObject = blocker->object;
        auto blockerTransform = document.nodes().at(2).worldMatrix;
        // Place the blocker in front of the center band of the receiver so moving it disoccludes receiver geometry.
        blockerTransform.a[12] = 0.0f;
        blockerTransform.a[13] = 0.0f;
        if (!document.setObjectWorldMatrix(blockerObject, blockerTransform)) {
            return RHITestResult::fail("Could not position blocker in front of receiver");
        }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 2.2f};
        camera.center = {0.0f, 0.0f, 0.0f};
        camera.fovDegrees = 42.0f;
        camera.farPlane = 8.0f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kSingleBounceEdge, kSingleBounceEdge)) {
            return RHITestResult::fail("Could not initialize ScreenProbeDisocclusion camera");
        }
        bench::ValidationRecorder validation;
        CardUpdateInspector inspector;
        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        preview.bindRenderView(&view);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false, context.enableValidation, validation.sink())) {
            return RHITestResult::fail("Disocclusion preview setup: " + preview.lastLog());
        }
        preview.setEnvironment({.enabled = false, .visible = false});
        if (!preview.setWorldEnvironment(environment::WorldEnvironment{}) || !preview.setLighting(document.lighting())) {
            return RHITestResult::fail("Could not initialize ScreenProbeDisocclusion scene");
        }
        preview.setRecordingWorkerLimit(1);
        preview.setDebugObserver(&inspector);
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "Gather"}, {"resources", debug::DebugValue::array({
                cardBufferCapture("Gather.probeWorkState", 2u), cardBufferCapture("Gather.probeWorkList", kProbeSlots),
                cardFloatBufferCapture("Gather.probeDisocclusion", kProbeSlots)})}},
            {{"pass", "Temporal"}, {"resources", debug::DebugValue::array({cardAtlasCapture("Temporal.historyWeight")})}},
        })}}}};

        std::array<CardCapture, 2> frame;
        auto countDisocclusion = [&](uint32_t& active, uint32_t& disoccluded, uint32_t& converged) -> std::string {
            active = readSurfaceValue<uint32_t>(frame[0]->artifacts[0].bytes, 0);
            if (active == 0 || active > kProbeSlots) { return "Invalid active probe count"; }
            disoccluded = 0;
            converged = 0;
            for (uint32_t i = 0; i < active; ++i) {
                const uint32_t slot = readSurfaceValue<uint32_t>(frame[0]->artifacts[1].bytes, i);
                if (slot >= kProbeSlots) { return "Invalid active probe index"; }
                const float flag = readSurfaceValue<float>(frame[0]->artifacts[2].bytes, slot);
                if (flag != 0.0f && flag != 1.0f) {
                    return std::format("Non-binary probeDisocclusion value {} at slot {}", flag, slot);
                }
                if (flag > 0.5f) { ++disoccluded; } else { ++converged; }
            }
            return {};
        };

        // Frame 0: no temporal history -> all active probes disoccluded.
        if (auto err = captureFrame(graph, preview, inspector, frame); !err.empty()) { return RHITestResult::fail(err); }
        uint32_t f0Active = 0, f0Disoccluded = 0, f0Converged = 0;
        if (auto err = countDisocclusion(f0Active, f0Disoccluded, f0Converged); !err.empty()) { return RHITestResult::fail(err); }
        if (f0Disoccluded != f0Active) {
            return RHITestResult::fail(std::format("Frame 0 expected all {} probes disoccluded, got {}", f0Active, f0Disoccluded));
        }

        // Accumulate 5 stationary frames so temporal history exceeds DisocclusionMaxFrames (4).
        for (uint32_t step = 0; step < 5u; ++step) {
            if (auto err = captureFrame(graph, preview, inspector, frame); !err.empty()) { return RHITestResult::fail(err); }
        }
        uint32_t steadyActive = 0, steadyDisoccluded = 0, steadyConverged = 0;
        if (auto err = countDisocclusion(steadyActive, steadyDisoccluded, steadyConverged); !err.empty()) { return RHITestResult::fail(err); }
        if (steadyConverged < steadyActive / 2u) {
            return RHITestResult::fail(std::format("Stationary frames failed to clear probe disocclusion ({} converged / {} active)",
                steadyConverged, steadyActive));
        }

        // Move blocker upward to expose the center receiver band: newly revealed probes flip to 1 while static probes remain 0.
        blockerTransform.a[13] += 0.35f;
        if (!document.setObjectWorldMatrix(blockerObject, blockerTransform)) {
            return RHITestResult::fail("Could not translate blocker for disocclusion test");
        }
        if (auto err = captureFrame(graph, preview, inspector, frame); !err.empty()) { return RHITestResult::fail(err); }
        uint32_t movedActive = 0, movedDisoccluded = 0, movedConverged = 0;
        if (auto err = countDisocclusion(movedActive, movedDisoccluded, movedConverged); !err.empty()) { return RHITestResult::fail(err); }
        if (!(movedDisoccluded > steadyDisoccluded && movedConverged > 0u)) {
            return RHITestResult::fail(std::format("Blocker motion did not produce partial disocclusion (steady {}/{}, moved {}/{})",
                steadyDisoccluded, steadyActive, movedDisoccluded, movedActive));
        }

        // Camera cut invalidates temporal history -> all active probes disoccluded again.
        view.cameraCut();
        if (auto err = captureFrame(graph, preview, inspector, frame); !err.empty()) { return RHITestResult::fail(err); }
        uint32_t cutActive = 0, cutDisoccluded = 0, cutConverged = 0;
        if (auto err = countDisocclusion(cutActive, cutDisoccluded, cutConverged); !err.empty()) { return RHITestResult::fail(err); }
        if (cutDisoccluded != cutActive) {
            return RHITestResult::fail(std::format("Camera cut expected all {} probes disoccluded, got {}", cutActive, cutDisoccluded));
        }
        if (validation.failed()) {
            return RHITestResult::fail("ScreenProbeDisocclusion Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass(std::format("Disocclusion flags: F0 {}/{}, steady {}/{}, blocker-move {}/{}, cut {}/{}",
            f0Disoccluded, f0Active, steadyDisoccluded, steadyActive, movedDisoccluded, movedActive, cutDisoccluded, cutActive));
    }

private:
    static constexpr uint32_t kTilesPerAxis = render::builtin_pass::lumenScreenProbeTiles(kSingleBounceEdge);
    static constexpr uint32_t kProbeSlots = kTilesPerAxis * kTilesPerAxis * 3u / 2u;

    static bool prepareGraph(render::RenderGraph& graph)
    {
        using namespace render;
        const auto* deferred = graph.findNode("Deferred");
        const auto* gather = graph.findNode("Gather");
        if (!deferred || !gather) { return false; }
        auto deferredProps = deferred->properties;
        deferredProps["exportLumenPreviousPosition"] = true;
        auto gatherProps = gather->properties;
        gatherProps.update({{"finalGather", true}, {"irradianceFormat", "SH3"}, {"activeProbeDispatch", true},
            {"compactProbeAtlas", true}, {"disocclusionSpatialFilter", true}, {"temporalHistoryProducer", "Temporal"}});
        if (!graph.setNodeProperties(deferred->id, std::move(deferredProps)) ||
            !graph.setNodeProperties(gather->id, std::move(gatherProps)) ||
            !graph.addNode("LumenTemporalGatherPass", "Temporal", {{"dynamicReprojection", true},
                {"maxFramesAccumulated", 8u}, {"publishTemporalHistory", true}})) {
            return false;
        }
        return graph.addEdge("Deferred.lumenPreviousPosition", "Gather.previousPosition") &&
            graph.addEdge("Deferred.lumenPreviousPosition", "Temporal.previousPosition") &&
            graph.addEdge("Deferred.lumenPosition", "Temporal.position") &&
            graph.addEdge("Deferred.lumenNormal", "Temporal.normal") &&
            graph.addEdge("Deferred.color", "Temporal.directColor") &&
            graph.addEdge("Gather.indirectDiffuse", "Temporal.currentIndirectDiffuse") &&
            graph.markOutput("Temporal.color");
    }

    static std::string captureFrame(render::RenderGraph& graph, render::RenderGraphPreviewRenderer& preview,
        CardUpdateInspector& inspector, std::array<CardCapture, 2>& frame)
    {
        if (!preview.render(graph, kSingleBounceEdge, kSingleBounceEdge, "Temporal.color", false)) {
            return "ScreenProbeDisocclusion render failed: " + preview.lastLog();
        }
        inspector.runtime.poll();
        const auto& response = inspector.response;
        if (response.value("status", "") != "ok") { return response.dump(); }
        auto& core = inspector.runtime.core();
        const auto& jobs = response.at("result").at("jobs");
        for (size_t index = 0; index < frame.size(); ++index) {
            const auto id = jobs.at(index).at("job").get<std::string>();
            frame[index] = core.completedCapture(id);
            if (!frame[index]) { return core.dispatch({{"method", "jobs.get"}, {"params", {{"job", id}}}}).dump(); }
        }
        return {};
    }
};

METALLIC_REGISTER_RHI_TEST(LumenScreenProbeDisocclusionTest);

class LumenSIS16x16Test final : public RHITest {
public:
    LumenSIS16x16Test()
    {
        name = "lumen_sis_16x16";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        scene::SceneDocument document;
        RenderGraph graph;
        std::string log;
        if (!loadSingleBounceFixture(context, document, graph, log)) { return RHITestResult::fail(log); }
        const auto* gather = graph.findNode("Gather");
        if (!gather) { return RHITestResult::fail("Missing Gather node in SingleBounce fixture"); }
        auto gatherProps = gather->properties;
        gatherProps.update({{"finalGather", true}, {"irradianceFormat", "SH3"}, {"tracingOctahedronResolution", 16},
            {"structuredImportanceSampling", true}, {"activeProbeDispatch", true}, {"compactProbeAtlas", true}});
        if (!graph.setNodeProperties(gather->id, std::move(gatherProps)) || !graph.markOutput("Gather.color")) {
            return RHITestResult::fail("Could not configure 16x16 SIS graph");
        }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 2.2f};
        camera.center = {0.0f, 0.0f, 0.0f};
        camera.fovDegrees = 42.0f;
        camera.farPlane = 8.0f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kSingleBounceEdge, kSingleBounceEdge)) {
            return RHITestResult::fail("Could not initialize 16x16 SIS camera");
        }
        bench::ValidationRecorder validation;
        CardUpdateInspector inspector;
        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        preview.bindRenderView(&view);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false, context.enableValidation, validation.sink())) {
            return RHITestResult::fail("16x16 SIS preview setup: " + preview.lastLog());
        }
        preview.setEnvironment({.enabled = false, .visible = false});
        if (!preview.setWorldEnvironment(environment::WorldEnvironment{}) || !preview.setLighting(document.lighting())) {
            return RHITestResult::fail("Could not initialize 16x16 SIS scene");
        }
        preview.setRecordingWorkerLimit(1);
        preview.setDebugObserver(&inspector);
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "Gather"}, {"resources", debug::DebugValue::array({
                cardBufferCapture("Gather.probeWorkState", 2u), cardBufferCapture("Gather.probeWorkList", kProbeSlots),
                cardFloatBufferCapture("Gather.probeBrdfPdfSH", kProbeSlots * 9u),
                cardFloatBufferCapture("Gather.probeLightingPdf", kProbeSlots * kRaysPerProbe),
                cardBufferCapture("Gather.structuredRayInfo", kProbeSlots * kRaysPerProbe),
                cardAtlasCapture("Gather.indirectDiffuse")})}},
        })}}}};

        uint32_t subdividedRays = 0;
        uint32_t nonUniformLightingProbes = 0;
        uint32_t litPixels = 0;
        for (uint32_t frameIndex = 0; frameIndex < 3u; ++frameIndex) {
            if (!preview.render(graph, kSingleBounceEdge, kSingleBounceEdge, "Gather.color", false)) {
                return RHITestResult::fail("16x16 SIS render failed: " + preview.lastLog());
            }
            inspector.runtime.poll();
            const auto& response = inspector.response;
            if (response.value("status", "") != "ok") { return RHITestResult::fail(response.dump()); }
            auto& core = inspector.runtime.core();
            const auto id = response.at("result").at("jobs").at(0).at("job").get<std::string>();
            const auto capture = core.completedCapture(id);
            if (!capture) {
                return RHITestResult::fail(core.dispatch({{"method", "jobs.get"}, {"params", {{"job", id}}}}).dump());
            }
            if (capture->artifacts.size() != 6u) { return RHITestResult::fail("Unexpected 16x16 SIS capture artifact count"); }

            const uint32_t active = readSurfaceValue<uint32_t>(capture->artifacts[0].bytes, 0);
            if (active == 0 || active > kProbeSlots) {
                return RHITestResult::fail(std::format("Frame {} invalid active probe count {}", frameIndex, active));
            }
            for (uint32_t i = 0; i < active; ++i) {
                const uint32_t slot = readSurfaceValue<uint32_t>(capture->artifacts[1].bytes, i);
                if (slot >= kProbeSlots) { return RHITestResult::fail("Invalid probe slot"); }
                const float sh0 = readSurfaceValue<float>(capture->artifacts[2].bytes, slot * 9u);
                if (!std::isfinite(sh0) || sh0 <= 0.0f) {
                    return RHITestResult::fail(std::format("Frame {} slot {} invalid 1x LDS BRDF SH0 {}", frameIndex, slot, sh0));
                }
                for (uint32_t c = 1u; c < 9u; ++c) {
                    const float sh = readSurfaceValue<float>(capture->artifacts[2].bytes, slot * 9u + c);
                    if (!std::isfinite(sh)) { return RHITestResult::fail("Non-finite BRDF SH coefficient"); }
                }
                float pdfSum = 0.0f, minPdf = 1e9f, maxPdf = 0.0f;
                for (uint32_t r = 0; r < kRaysPerProbe; ++r) {
                    const float pdf = readSurfaceValue<float>(capture->artifacts[3].bytes, slot * kRaysPerProbe + r);
                    if (!std::isfinite(pdf) || pdf < 0.0f) {
                        return RHITestResult::fail(std::format("Frame {} slot {} invalid lighting PDF {}", frameIndex, slot, pdf));
                    }
                    pdfSum += pdf;
                    minPdf = std::min(minPdf, pdf);
                    maxPdf = std::max(maxPdf, pdf);
                    const uint32_t info = readSurfaceValue<uint32_t>(capture->artifacts[4].bytes, slot * kRaysPerProbe + r);
                    const uint32_t tx = info & 0x3fu;
                    const uint32_t ty = (info >> 6u) & 0x3fu;
                    const uint32_t level = (info >> 12u) & 0xfu;
                    if (level > 1u) {
                        return RHITestResult::fail(std::format("Frame {} slot {} ray {} invalid SIS level {}", frameIndex, slot, r, level));
                    }
                    const uint32_t mipSize = 32u >> level;
                    if (tx >= mipSize || ty >= mipSize) {
                        return RHITestResult::fail(std::format("Frame {} slot {} ray {} OOB coord ({},{}) for mip {}",
                            frameIndex, slot, r, tx, ty, mipSize));
                    }
                    if (level == 0u) { ++subdividedRays; }
                }
                if (pdfSum > 0.0f && std::abs(pdfSum - 1.0f) > 0.05f) {
                    return RHITestResult::fail(std::format("Frame {} slot {} 16x16 lighting PDF sum {} != 1", frameIndex, slot, pdfSum));
                }
                if (frameIndex == 2u && maxPdf > minPdf + 0.0005f) { ++nonUniformLightingProbes; }
            }
            if (frameIndex == 2u) {
                for (size_t pixel = 0; pixel < kAtlasPixels; ++pixel) {
                    const auto h = readSurfaceValue<std::array<uint16_t, 4>>(capture->artifacts[5].bytes, pixel);
                    const float r = halfToFloat(h[0]), g = halfToFloat(h[1]), b = halfToFloat(h[2]);
                    if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
                        return RHITestResult::fail("16x16 SIS produced non-finite indirect diffuse");
                    }
                    if (r > 0.005f || g > 0.005f || b > 0.005f) { ++litPixels; }
                }
            }
        }
        if (subdividedRays == 0u || nonUniformLightingProbes == 0u || litPixels < 200u) {
            return RHITestResult::fail(std::format("16x16 SIS did not exercise subdivision/history ({} subdivided, {} non-uniform PDF probes, {} lit pixels)",
                subdividedRays, nonUniformLightingProbes, litPixels));
        }
        if (validation.failed()) {
            return RHITestResult::fail("16x16 SIS Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass(std::format("16x16 SIS verified across 3 frames ({} subdivided level-0 rays, {} history-guided PDF probes, {} lit pixels)",
            subdividedRays, nonUniformLightingProbes, litPixels));
    }

private:
    static constexpr uint32_t kTilesPerAxis = render::builtin_pass::lumenScreenProbeTiles(kSingleBounceEdge);
    static constexpr uint32_t kProbeSlots = kTilesPerAxis * kTilesPerAxis * 3u / 2u;
    static constexpr uint32_t kRaysPerProbe = 16u * 16u;
};

METALLIC_REGISTER_RHI_TEST(LumenSIS16x16Test);

class LumenSurfaceCacheDL01PreCombinedTest final : public RHITest {
public:
    LumenSurfaceCacheDL01PreCombinedTest()
    {
        name = "lumen_surface_cache_dl01_precombined_indirect";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        using HalfPixel = std::array<uint16_t, 4>;
        using FloatPixel = std::array<float, 4>;
        using BytePixel = std::array<uint8_t, 4>;
        constexpr float kPi = 3.14159265358979323846f;

        if (!LumenTemporalInputPass::ensureRegistered()) {
            return RHITestResult::fail("Could not register LumenTemporalInputPass");
        }
        const auto fixture = context.outputDirectory / "LumenDL01PreCombined.gltf";
        std::error_code copyError;
        std::filesystem::copy_file(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/SingleBounce.gltf",
            fixture, std::filesystem::copy_options::overwrite_existing, copyError);
        if (copyError) { return RHITestResult::fail("Could not copy DL-01 fixture: " + copyError.message()); }
        scene::SceneDocument document;
        if (!document.load(fixture)) { return RHITestResult::fail(document.lastLoadResult().error); }
        const auto receiver = document.objectForNode(0).entity();
        const auto blocker = document.objectForNode(2).entity();
        auto blockerAside = document.nodes()[2].worldMatrix;
        blockerAside.a[12] += 1.3f;
        if (!document.setObjectWorldMatrix(blocker, blockerAside)) {
            return RHITestResult::fail("Could not position DL-01 blocker aside");
        }

        std::string log;
        std::vector<std::string> fieldPaths, cardPaths;
        for (int32_t mesh = 0; mesh < 3; ++mesh) {
            const auto base = "LumenDL01Mesh" + std::to_string(mesh);
            const auto field = context.outputDirectory / (base + ".meshdf");
            const auto cards = context.outputDirectory / (base + ".meshcards");
            if (!writeAnalyticBoxField(field, document, log, mesh) || !writeAnalyticBoxCards(cards, document, mesh, log)) {
                return RHITestResult::fail(log);
            }
            fieldPaths.push_back(field.generic_string());
            cardPaths.push_back(cards.generic_string());
        }

        bench::ValidationRecorder validation;
        auto device = bench::createTestDevice(context, {.applicationName = "Lumen DL-01 pre-combined indirect",
            .enableValidation = context.enableValidation, .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true, .validationSink = validation.sink()});
        if (!device) { return RHITestResult::fail("Could not initialize DL-01 device"); }
        auto& gpu = **device;
        if (!gpu.capabilities().shaderStorageImageExtendedFormats) {
            return RHITestResult::skip("DL-01 requires R8 GDF and R16 depth storage formats");
        }

        RenderWorld renderWorld;
        renderWorld.setScene(&document);
        renderWorld.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment worldEnv;
        worldEnv.source = environment::EnvironmentSource::HDRI;
        worldEnv.astronomy.mode = environment::AstronomyMode::Manual;
        worldEnv.moon.enabled = false;
        worldEnv.sun.enabled = true;
        worldEnv.sun.direction = {0.0f, -0.8f, -0.6f};
        worldEnv.sun.illuminance = 4.0f;
        if (!renderWorld.setWorldEnvironment(worldEnv) || !renderWorld.setLighting(document.lighting())) {
            return RHITestResult::fail("Could not initialize DL-01 lighting");
        }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 3.0f};
        camera.orthographic = true;
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Invalid DL-01 camera");
        }

        const auto wireGdfToSurface = [](RenderGraph& graph, std::string_view surfacePass) {
            for (const char* field : {"pageTable", "pageAtlas", "coarseMip", "domain"}) {
                if (!graph.addEdge(makeRenderGraphFieldName("GDF", field), makeRenderGraphFieldName(surfacePass, field))) {
                    return false;
                }
            }
            return true;
        };
        const auto wireRadiosity = [](RenderGraph& graph, std::string_view surfacePass, std::string_view radPass,
                                      bool persistent) {
            for (const char* field : {"pageTable", "pageAtlas", "coarseMip", "domain", "objectGrid", "objectGridScene"}) {
                if (!graph.addEdge(makeRenderGraphFieldName("GDF", field), makeRenderGraphFieldName(radPass, field))) {
                    return false;
                }
            }
            constexpr std::array bindings{std::pair{"cards", "cards"}, std::pair{"scene", "cardScene"},
                std::pair{"depth", "cardDepth"}, std::pair{"lighting", "cardLighting"}, std::pair{"normal", "cardNormal"},
                std::pair{"albedo", "cardAlbedo"}, std::pair{"emissive", "cardEmissive"},
                std::pair{"directIrradiance", "cardDirectLighting"}};
            for (const auto& [src, dst] : bindings) {
                if (!graph.addEdge(makeRenderGraphFieldName(surfacePass, src), makeRenderGraphFieldName(radPass, dst))) {
                    return false;
                }
            }
            return !persistent || graph.addEdge(makeRenderGraphFieldName(surfacePass, "cardUpdates"),
                makeRenderGraphFieldName(radPass, "cardUpdates"));
        };

        // Part A: Explicit optional previousIndirect texture input + reset-card zeroing.
        {
            RenderGraph graphA;
            if (!graphA.addNode("GlobalDistanceFieldPagesPass", "GDF", {{"distanceFieldPaths", fieldPaths},
                    {"center", {0.0, 0.5, 0.65}}, {"extent", 2.2}, {"resolution", 84}, {"maxPhysicalPages", 1728},
                    {"quantized", true}, {"buildObjectGrid", true}, {"persistentPages", true}}) ||
                !graphA.addNode("LumenTemporalInputPass", "PrevIndirect", {{"fastLightingSequence", false}}) ||
                !graphA.addNode("LumenSurfaceCachePass", "SurfaceDirect", {{"meshCardPaths", cardPaths},
                    {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                    {"exportDirectIrradiance", true}, {"persistentCards", true}}) ||
                !graphA.addNode("LumenSurfaceCachePass", "SurfaceCombined", {{"meshCardPaths", cardPaths},
                    {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                    {"exportDirectIrradiance", true}, {"persistentCards", true}}) ||
                !wireGdfToSurface(graphA, "SurfaceDirect") || !wireGdfToSurface(graphA, "SurfaceCombined") ||
                !graphA.addEdge("PrevIndirect.indirectDiffuse", "SurfaceCombined.previousIndirect") ||
                !graphA.markOutput("SurfaceDirect.lighting") || !graphA.markOutput("SurfaceCombined.lighting")) {
                return RHITestResult::fail("Could not build DL-01 Part A graph");
            }
            HistoryResourceManager historyA;
            if (!historyA.initialize(gpu)) { return RHITestResult::fail("Could not initialize DL-01 Part A history"); }
            CardUpdateInspector inspector;
            inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
                {{"pass", "SurfaceDirect"}, {"resources", debug::DebugValue::array({
                    cardAtlasCapture("SurfaceDirect.lighting")})}},
                {{"pass", "SurfaceCombined"}, {"resources", debug::DebugValue::array({
                    cardAtlasCapture("SurfaceCombined.albedo"), cardAtlasCapture("SurfaceCombined.emissive"),
                    cardAtlasCapture("SurfaceCombined.depth"), cardAtlasCapture("SurfaceCombined.directIrradiance"),
                    cardAtlasCapture("SurfaceCombined.lighting"),
                    cardBufferCapture("SurfaceCombined.cardUpdates", kPersistentCardCapacity)})}},
            })}}}};
            RenderGraphExecutor executor;
            executor.bindRenderWorld(&renderWorld);
            executor.bindRenderView(&view);
            executor.setDebugObserver(&inspector);
            if (!executor.compile(gpu, graphA, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
                return RHITestResult::fail("DL-01 Part A compile: " + log);
            }
            const RenderGraphSubmitDesc submit{.graphicsQueue = gpu.getQueue(QueueType::Graphics),
                .historyResources = &historyA, .recordingWorkerLimit = 1};
            const auto stepA = [&](std::array<CardCapture, 2>& out) -> std::string {
                if (const auto r = executor.execute(submit); !r) { return std::string(resultToString(r)); }
                if (!executor.waitForSubmittedWork()) { return "Wait failed"; }
                inspector.runtime.poll();
                if (inspector.response.value("status", "") != "ok") { return inspector.response.dump(); }
                const auto& jobs = inspector.response.at("result").at("jobs");
                for (size_t i = 0; i < 2; ++i) {
                    out[i] = inspector.runtime.core().completedCapture(jobs.at(i).at("job").get<std::string>());
                    if (!out[i]) { return "Missing DL-01 Part A capture"; }
                }
                return {};
            };

            // Frame 0: initial full capture (kCardCaptured set) -> previousIndirect MUST be zeroed.
            std::array<CardCapture, 2> f0;
            if (auto err = stepA(f0); !err.empty()) { return RHITestResult::fail("DL-01 Part A F0: " + err); }
            if (f0[0]->artifacts[0].bytes != f0[1]->artifacts[4].bytes) {
                return RHITestResult::fail("DL-01 Part A F0: freshly captured card did not zero previousIndirect");
            }

            // Frame 1: Sun-only edit (no reset) -> previousIndirect MUST be folded into SurfaceCombined.lighting.
            worldEnv.sun.illuminance = 8.0f;
            if (!renderWorld.setWorldEnvironment(worldEnv)) { return RHITestResult::fail("DL-01 Part A sun edit failed"); }
            std::array<CardCapture, 2> f1;
            if (auto err = stepA(f1); !err.empty()) { return RHITestResult::fail("DL-01 Part A F1: " + err); }
            for (uint32_t slot = 0; slot < kPersistentResidentCards; ++slot) {
                const uint32_t flags = readSurfaceValue<uint32_t>(f1[1]->artifacts[5].bytes, slot);
                if (flags != kCardRelit) {
                    return RHITestResult::fail(std::format("DL-01 Part A F1 slot {} expected relit-only flag, got {}", slot, flags));
                }
            }
            uint32_t combinedChecked = 0u, brightened = 0u;
            const auto& kPrev = LumenTemporalInputPass::kConstantLighting;
            for (size_t px = 0; px < kAtlasPixels; ++px) {
                if (readSurfaceValue<uint16_t>(f1[1]->artifacts[2].bytes, px) == UINT16_MAX) { continue; }
                const auto albedo = readSurfaceValue<BytePixel>(f1[1]->artifacts[0].bytes, px);
                const auto emissive = readSurfaceValue<HalfPixel>(f1[1]->artifacts[1].bytes, px);
                const auto direct = readSurfaceValue<FloatPixel>(f1[1]->artifacts[3].bytes, px);
                const auto combined = readSurfaceValue<HalfPixel>(f1[1]->artifacts[4].bytes, px);
                const auto directOnly = readSurfaceValue<HalfPixel>(f1[0]->artifacts[0].bytes, px);
                for (size_t c = 0; c < 3; ++c) {
                    const float enc = float(albedo[c]) / 255.0f;
                    const float expected = (direct[c] + kPrev[c]) * (enc * enc / kPi) + halfToFloat(emissive[c]);
                    const float actual = halfToFloat(combined[c]);
                    if (std::abs(actual - expected) > std::max(0.002f, expected * 0.004f)) {
                        return RHITestResult::fail(std::format("DL-01 Part A F1 pixel {} ch {}: got {}, expected {}",
                            px, c, actual, expected));
                    }
                    if (enc > 0.1f && actual > halfToFloat(directOnly[c]) + 0.005f) { ++brightened; }
                }
                ++combinedChecked;
            }
            if (combinedChecked < 200u || brightened < 200u) {
                return RHITestResult::fail(std::format("DL-01 Part A F1 insufficient coverage ({} checked, {} brightened)",
                    combinedChecked, brightened));
            }

            // Frame 2: local point-light edit sets kCardLightingChanged (kLumenCardResetLighting) -> previousIndirect zeroed.
            auto localLights = document.lighting();
            scene::PunctualLight point;
            point.properties.intensityUnit = scene::LightUnit::Candela;
            point.properties.intensity = 4.0;
            point.properties.range = 4.0;
            point.position = {0.0f, 0.2f, 1.2f};
            localLights.lights.push_back(point);
            if (!renderWorld.setLighting(localLights)) { return RHITestResult::fail("DL-01 Part A point light edit failed"); }
            std::array<CardCapture, 2> f2;
            if (auto err = stepA(f2); !err.empty()) { return RHITestResult::fail("DL-01 Part A F2: " + err); }
            for (uint32_t slot = 0; slot < kPersistentResidentCards; ++slot) {
                const uint32_t flags = readSurfaceValue<uint32_t>(f2[1]->artifacts[5].bytes, slot);
                if ((flags & kCardLightingChanged) == 0u) {
                    return RHITestResult::fail(std::format("DL-01 Part A F2 slot {} missing reset flag", slot));
                }
            }
            if (f2[0]->artifacts[0].bytes != f2[1]->artifacts[4].bytes) {
                return RHITestResult::fail("DL-01 Part A F2: reset card did not zero previousIndirect");
            }
        }

        // Part B: End-to-end radiosityHistoryProducer + surfaceCachePreCombinedIndirect parity (persistent & dense).
        worldEnv.sun.illuminance = 4.0f;
        worldEnv.sun.direction = {0.0f, -0.8f, -0.6f};
        if (!renderWorld.setLighting(document.lighting()) || !renderWorld.setWorldEnvironment(worldEnv)) {
            return RHITestResult::fail("Could not reset lighting for DL-01 Part B");
        }
        RenderGraph graphB;
        if (!graphB.addNode("GlobalDistanceFieldPagesPass", "GDF", {{"distanceFieldPaths", fieldPaths},
                {"center", {0.0, 0.5, 0.65}}, {"extent", 2.2}, {"resolution", 84}, {"maxPhysicalPages", 1728},
                {"quantized", true}, {"buildObjectGrid", true}, {"persistentPages", true}}) ||
            !graphB.addNode("LumenSurfaceCachePass", "BaseSurface", {{"meshCardPaths", cardPaths},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"exportDirectIrradiance", true}, {"persistentCards", true}}) ||
            !graphB.addNode("LumenSurfaceCachePass", "PreSurface", {{"meshCardPaths", cardPaths},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"exportDirectIrradiance", true}, {"persistentCards", true},
                {"radiosityHistoryProducer", "PreRadiosity"}}) ||
            !graphB.addNode("LumenSurfaceCachePass", "BaseDenseSurface", {{"meshCardPaths", cardPaths},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"exportDirectIrradiance", true}, {"persistentCards", false}}) ||
            !graphB.addNode("LumenSurfaceCachePass", "PreDenseSurface", {{"meshCardPaths", cardPaths},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"exportDirectIrradiance", true}, {"persistentCards", false},
                {"radiosityHistoryProducer", "PreDenseRadiosity"}}) ||
            !graphB.addNode("LumenRadiosityPass", "BaseRadiosity", {{"atlasSize", kAtlasEdge},
                {"tileResolution", kTileEdge}, {"maxTraceDistance", 4.0}, {"persistentCards", true},
                {"maxCardsPerFrame", 6u}, {"surfaceCachePreCombinedIndirect", false}}) ||
            !graphB.addNode("LumenRadiosityPass", "PreRadiosity", {{"atlasSize", kAtlasEdge},
                {"tileResolution", kTileEdge}, {"maxTraceDistance", 4.0}, {"persistentCards", true},
                {"maxCardsPerFrame", 6u}, {"surfaceCachePreCombinedIndirect", true}}) ||
            !graphB.addNode("LumenRadiosityPass", "BaseDenseRadiosity", {{"atlasSize", kAtlasEdge},
                {"tileResolution", kTileEdge}, {"maxTraceDistance", 4.0}, {"persistentCards", false},
                {"surfaceCachePreCombinedIndirect", false}}) ||
            !graphB.addNode("LumenRadiosityPass", "PreDenseRadiosity", {{"atlasSize", kAtlasEdge},
                {"tileResolution", kTileEdge}, {"maxTraceDistance", 4.0}, {"persistentCards", false},
                {"surfaceCachePreCombinedIndirect", true}}) ||
            !wireGdfToSurface(graphB, "BaseSurface") || !wireGdfToSurface(graphB, "PreSurface") ||
            !wireGdfToSurface(graphB, "BaseDenseSurface") || !wireGdfToSurface(graphB, "PreDenseSurface") ||
            !wireRadiosity(graphB, "BaseSurface", "BaseRadiosity", true) ||
            !wireRadiosity(graphB, "PreSurface", "PreRadiosity", true) ||
            !wireRadiosity(graphB, "BaseDenseSurface", "BaseDenseRadiosity", false) ||
            !wireRadiosity(graphB, "PreDenseSurface", "PreDenseRadiosity", false) ||
            !graphB.markOutput("BaseRadiosity.lighting") || !graphB.markOutput("PreRadiosity.lighting") ||
            !graphB.markOutput("BaseDenseRadiosity.lighting") || !graphB.markOutput("PreDenseRadiosity.lighting")) {
            return RHITestResult::fail("Could not build DL-01 Part B graph");
        }

        HistoryResourceManager historyB;
        if (!historyB.initialize(gpu)) { return RHITestResult::fail("Could not initialize DL-01 Part B history"); }
        CardUpdateInspector inspectorB;
        inspectorB.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "BaseSurface"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("BaseSurface.lighting"), cardAtlasCapture("BaseSurface.depth"),
                cardBufferCapture("BaseSurface.cards", kPersistentCardCapacity * sizeof(CapturedCard) / sizeof(uint32_t))})}},
            {{"pass", "PreSurface"}, {"resources", debug::DebugValue::array({cardAtlasCapture("PreSurface.lighting")})}},
            {{"pass", "BaseRadiosity"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("BaseRadiosity.lighting"), cardAtlasCapture("BaseRadiosity.indirectIrradiance")})}},
            {{"pass", "PreRadiosity"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("PreRadiosity.lighting"), cardAtlasCapture("PreRadiosity.indirectIrradiance")})}},
            {{"pass", "BaseDenseSurface"}, {"resources", debug::DebugValue::array({cardAtlasCapture("BaseDenseSurface.lighting")})}},
            {{"pass", "PreDenseSurface"}, {"resources", debug::DebugValue::array({cardAtlasCapture("PreDenseSurface.lighting")})}},
            {{"pass", "BaseDenseRadiosity"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("BaseDenseRadiosity.lighting"), cardAtlasCapture("BaseDenseRadiosity.indirectIrradiance")})}},
            {{"pass", "PreDenseRadiosity"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("PreDenseRadiosity.lighting"), cardAtlasCapture("PreDenseRadiosity.indirectIrradiance")})}},
        })}}}};
        RenderGraphExecutor executorB;
        executorB.bindRenderWorld(&renderWorld);
        executorB.bindRenderView(&view);
        executorB.setDebugObserver(&inspectorB);
        if (!executorB.compile(gpu, graphB, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("DL-01 Part B compile: " + log);
        }
        const RenderGraphSubmitDesc submitB{.graphicsQueue = gpu.getQueue(QueueType::Graphics),
            .historyResources = &historyB, .recordingWorkerLimit = 1};
        std::array<CardCapture, 8> captures;
        const auto runB = [&]() -> std::string {
            if (const auto r = executorB.execute(submitB); !r) { return std::string(resultToString(r)); }
            if (!executorB.waitForSubmittedWork()) { return "Wait failed"; }
            inspectorB.runtime.poll();
            if (inspectorB.response.value("status", "") != "ok") { return inspectorB.response.dump(); }
            const auto& jobs = inspectorB.response.at("result").at("jobs");
            for (size_t i = 0; i < captures.size(); ++i) {
                captures[i] = inspectorB.runtime.core().completedCapture(jobs.at(i).at("job").get<std::string>());
                if (!captures[i]) { return "Missing DL-01 Part B capture"; }
            }
            return {};
        };

        // Warm up 4 frames so every persistent card (18 cards / 6 per frame = 3 frames) has valid indirect history.
        for (uint32_t f = 0; f < 4u; ++f) {
            if (auto err = runB(); !err.empty()) { return RHITestResult::fail("DL-01 Part B warmup: " + err); }
        }
        // Apply Sun-only edit to exercise pre-combined SurfaceCache -> Radiosity handoff in both modes.
        worldEnv.sun.illuminance = 10.0f;
        worldEnv.sun.direction = {-0.3f, -0.7f, -0.65f};
        if (!renderWorld.setWorldEnvironment(worldEnv)) { return RHITestResult::fail("DL-01 Part B sun edit failed"); }
        if (auto err = runB(); !err.empty()) { return RHITestResult::fail("DL-01 Part B sun edit run: " + err); }

        const auto compareAtlas = [&](std::string_view label, const std::vector<uint8_t>& refBytes,
                                      const std::vector<uint8_t>& candBytes) -> std::string {
            for (size_t px = 0; px < kAtlasPixels; ++px) {
                const auto r = readSurfaceValue<HalfPixel>(refBytes, px);
                const auto c = readSurfaceValue<HalfPixel>(candBytes, px);
                for (size_t ch = 0; ch < 3; ++ch) {
                    const float rv = halfToFloat(r[ch]);
                    const float cv = halfToFloat(c[ch]);
                    if (!std::isfinite(cv) || std::abs(cv - rv) > std::max(0.005f, std::abs(rv) * 0.01f)) {
                        return std::format("{} mismatch at pixel {} ch {}: preCombined={} vs baseline={}",
                            label, px, ch, cv, rv);
                    }
                }
            }
            return {};
        };
        struct CompareTarget {
            const char* label;
            size_t refCap, candCap, art;
        };
        constexpr std::array targets{
            CompareTarget{"Persistent Radiosity.lighting", 2u, 3u, 0u},
            CompareTarget{"Persistent Radiosity.indirect", 2u, 3u, 1u},
            CompareTarget{"Dense Radiosity.lighting", 6u, 7u, 0u},
            CompareTarget{"Dense Radiosity.indirect", 6u, 7u, 1u},
        };
        for (const auto& target : targets) {
            if (auto err = compareAtlas(target.label, captures[target.refCap]->artifacts[target.art].bytes,
                    captures[target.candCap]->artifacts[target.art].bytes); !err.empty()) {
                return RHITestResult::fail(err);
            }
        }
        uint32_t persistentFolded = 0u, denseFolded = 0u;
        for (uint32_t slot = 0; slot < kPersistentResidentCards; ++slot) {
            const auto card = readSurfaceValue<CapturedCard>(captures[0]->artifacts[2].bytes, slot);
            if (card.metadata[0] != uint32_t(receiver)) { continue; }
            for (uint32_t row = 0; row < kTileEdge; ++row) {
                const uint32_t rowBase = cardPixelOffset(slot, row);
                for (uint32_t col = 0; col < kTileEdge; ++col) {
                    const size_t px = rowBase + col;
                    if (readSurfaceValue<uint16_t>(captures[0]->artifacts[1].bytes, px) == UINT16_MAX) { continue; }
                    const float pBase = halfToFloat(readSurfaceValue<HalfPixel>(captures[0]->artifacts[0].bytes, px)[0]);
                    const float pPre = halfToFloat(readSurfaceValue<HalfPixel>(captures[1]->artifacts[0].bytes, px)[0]);
                    const float dBase = halfToFloat(readSurfaceValue<HalfPixel>(captures[4]->artifacts[0].bytes, px)[0]);
                    const float dPre = halfToFloat(readSurfaceValue<HalfPixel>(captures[5]->artifacts[0].bytes, px)[0]);
                    if (pPre > pBase + 0.002f) { ++persistentFolded; }
                    if (dPre > dBase + 0.002f) { ++denseFolded; }
                }
            }
        }
        if (persistentFolded == 0u || denseFolded == 0u) {
            return RHITestResult::fail(std::format("DL-01 Part B SurfaceCache did not fold previous indirect (persistent={}, dense={})",
                persistentFolded, denseFolded));
        }
        if (validation.failed()) {
            return RHITestResult::fail("DL-01 Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass(std::format("DL-01 verified explicit previousIndirect reset/combine and end-to-end Radiosity parity "
            "(persistent {} / dense {} receiver texels folded).", persistentFolded, denseFolded));
    }
};

METALLIC_REGISTER_RHI_TEST(LumenSurfaceCacheDL01PreCombinedTest);

class LumenSurfaceCacheDL02LightTileCullingTest final : public RHITest {
public:
    LumenSurfaceCacheDL02LightTileCullingTest()
    {
        name = "lumen_surface_cache_dl02_light_tile_culling";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        using FloatPixel = std::array<float, 4>;
        using HalfPixel = std::array<uint16_t, 4>;
        constexpr uint32_t kSubTilesPerCardAxis = kTileEdge / 8u;
        constexpr uint32_t kSubTilesPerCard = kSubTilesPerCardAxis * kSubTilesPerCardAxis;
        constexpr uint32_t kTileStride = 8u + 1u;
        constexpr uint32_t kTileBufferWords = kPersistentCardCapacity * kSubTilesPerCard * kTileStride;

        const auto fixture = context.outputDirectory / "LumenDL02LightTiles.gltf";
        std::error_code copyError;
        std::filesystem::copy_file(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/SingleBounce.gltf",
            fixture, std::filesystem::copy_options::overwrite_existing, copyError);
        if (copyError) { return RHITestResult::fail("Could not copy DL-02 fixture: " + copyError.message()); }
        scene::SceneDocument document;
        if (!document.load(fixture)) { return RHITestResult::fail(document.lastLoadResult().error); }
        const auto receiver = document.objectForNode(0).entity();
        const auto blocker = document.objectForNode(2).entity();
        auto blockerAside = document.nodes()[2].worldMatrix;
        blockerAside.a[12] += 1.3f;
        if (!document.setObjectWorldMatrix(blocker, blockerAside)) {
            return RHITestResult::fail("Could not move DL-02 blocker aside");
        }
        auto emitterMat = document.materials()[1];
        emitterMat.emissiveFactor = float3(0.0f);
        if (!document.setMaterialProperties(1, emitterMat)) {
            return RHITestResult::fail("Could not disable DL-02 emissive material");
        }

        std::string log;
        std::vector<std::string> fieldPaths, cardPaths;
        for (int32_t mesh = 0; mesh < 3; ++mesh) {
            const auto base = "LumenDL02Mesh" + std::to_string(mesh);
            const auto field = context.outputDirectory / (base + ".meshdf");
            const auto cards = context.outputDirectory / (base + ".meshcards");
            if (!writeAnalyticBoxField(field, document, log, mesh) || !writeAnalyticBoxCards(cards, document, mesh, log)) {
                return RHITestResult::fail(log);
            }
            fieldPaths.push_back(field.generic_string());
            cardPaths.push_back(cards.generic_string());
        }

        bench::ValidationRecorder validation;
        auto device = bench::createTestDevice(context, {.applicationName = "Lumen DL-02 light tile culling",
            .enableValidation = context.enableValidation, .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true, .validationSink = validation.sink()});
        if (!device) { return RHITestResult::fail("Could not initialize DL-02 device"); }
        auto& gpu = **device;
        if (!gpu.capabilities().shaderStorageImageExtendedFormats) {
            return RHITestResult::skip("DL-02 requires R8 GDF and R16 depth storage formats");
        }

        RenderGraph graph;
        if (!graph.addNode("GlobalDistanceFieldPagesPass", "GDF", {{"distanceFieldPaths", fieldPaths},
                {"center", {0.0, 0.5, 0.65}}, {"extent", 2.2}, {"resolution", 84}, {"maxPhysicalPages", 1728},
                {"quantized", true}, {"persistentPages", true}}) ||
            !graph.addNode("LumenSurfaceCachePass", "BruteForce", {{"meshCardPaths", cardPaths},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"exportDirectIrradiance", true}, {"persistentCards", false}, {"lightTileCullThreshold", 1000u}}) ||
            !graph.addNode("LumenSurfaceCachePass", "Tiled", {{"meshCardPaths", cardPaths},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"exportDirectIrradiance", true}, {"persistentCards", false}, {"lightTileCullThreshold", 8u}}) ||
            !graph.markOutput("BruteForce.lighting") || !graph.markOutput("Tiled.lighting")) {
            return RHITestResult::fail("Could not build DL-02 graph");
        }
        for (const char* pass : {"BruteForce", "Tiled"}) {
            for (const char* field : {"pageTable", "pageAtlas", "coarseMip", "domain"}) {
                if (!graph.addEdge(makeRenderGraphFieldName("GDF", field), makeRenderGraphFieldName(pass, field))) {
                    return RHITestResult::fail("Could not connect GDF to DL-02 pass");
                }
            }
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment env;
        env.sun.enabled = env.moon.enabled = false;
        if (!world.setWorldEnvironment(env)) { return RHITestResult::fail("Could not disable DL-02 sun"); }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 3.0f};
        camera.orthographic = true;
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Invalid DL-02 camera");
        }

        CardUpdateInspector inspector;
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "BruteForce"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("BruteForce.directIrradiance"), cardAtlasCapture("BruteForce.lighting")})}},
            {{"pass", "Tiled"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("Tiled.directIrradiance"), cardAtlasCapture("Tiled.lighting"),
                cardAtlasCapture("Tiled.depth"),
                cardBufferCapture("Tiled.cards", kPersistentCardCapacity * sizeof(CapturedCard) / sizeof(uint32_t)),
                cardBufferCapture("Tiled.cardTileLightLists", kTileBufferWords)})}},
        })}}}};
        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        if (!executor.compile(gpu, graph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("DL-02 compile: " + log);
        }
        const RenderGraphSubmitDesc submit{.graphicsQueue = gpu.getQueue(QueueType::Graphics), .recordingWorkerLimit = 1};
        const auto runFrame = [&](std::array<CardCapture, 2>& out) -> std::string {
            if (const auto r = executor.execute(submit); !r) { return std::string(resultToString(r)); }
            if (!executor.waitForSubmittedWork()) { return "Wait failed"; }
            inspector.runtime.poll();
            if (inspector.response.value("status", "") != "ok") { return inspector.response.dump(); }
            const auto& jobs = inspector.response.at("result").at("jobs");
            for (size_t i = 0; i < 2; ++i) {
                out[i] = inspector.runtime.core().completedCapture(jobs.at(i).at("job").get<std::string>());
                if (!out[i]) { return "Missing DL-02 capture"; }
            }
            return {};
        };

        // Case 1: 12 punctual lights (4 active in front of receiver + 4 out-of-range + 4 off-cone spotlights).
        // Receiver front +Z face is centered at (0, 0, 0.32).
        scene::LightingSettings case1Lights;
        const auto makePoint = [](float3 pos, float intensity, float range, float3 color = {1.0f, 1.0f, 1.0f}) {
            scene::PunctualLight l;
            l.properties.type = "point";
            l.properties.intensityUnit = scene::LightUnit::Candela;
            l.properties.intensity = intensity;
            l.properties.range = range;
            l.properties.color = {color.x, color.y, color.z};
            l.position = pos;
            return l;
        };
        const auto makeSpot = [](float3 pos, float3 dir, float intensity, float range, float inner, float outer) {
            scene::PunctualLight l;
            l.properties.type = "spot";
            l.properties.intensityUnit = scene::LightUnit::Candela;
            l.properties.intensity = intensity;
            l.properties.range = range;
            l.properties.innerConeAngle = inner;
            l.properties.outerConeAngle = outer;
            l.position = pos;
            l.direction = dir;
            return l;
        };
        case1Lights.lights = {
            makePoint({-0.15f,  0.10f, 1.15f}, 4.0f, 3.0f, {1.0f, 0.9f, 0.8f}),
            makePoint({ 0.15f,  0.10f, 1.15f}, 6.0f, 3.0f, {0.8f, 1.0f, 0.9f}),
            makeSpot({-0.15f, -0.10f, 1.25f}, {0.0f, 0.0f, -1.0f}, 5.0f, 3.5f, 0.45f, 0.70f),
            makeSpot({ 0.15f, -0.10f, 1.25f}, {0.0f, 0.0f, -1.0f}, 7.0f, 3.5f, 0.45f, 0.70f),
            // 4 out-of-range high-intensity points.
            makePoint({ 20.0f,  0.0f, 1.0f}, 100.0f, 2.0f),
            makePoint({-20.0f,  0.0f, 1.0f}, 100.0f, 2.0f),
            makePoint({  0.0f, 20.0f, 1.0f}, 100.0f, 2.0f),
            makePoint({  0.0f,-20.0f, 1.0f}, 100.0f, 2.0f),
            // 4 off-cone high-intensity spotlights in front of the entire scene pointing away / sideways.
            makeSpot({ 0.0f,  0.0f, 2.2f}, {0.0f, 0.0f,  1.0f}, 100.0f, 5.0f, 0.15f, 0.25f),
            makeSpot({ 0.2f,  0.0f, 2.2f}, {0.0f, 0.0f,  1.0f}, 100.0f, 5.0f, 0.15f, 0.25f),
            makeSpot({ 0.0f,  0.0f, 2.4f}, {0.0f, 1.0f,  0.0f}, 100.0f, 5.0f, 0.10f, 0.20f),
            makeSpot({ 0.0f,  0.0f, 2.4f}, {0.0f,-1.0f,  0.0f}, 100.0f, 5.0f, 0.10f, 0.20f),
        };
        if (!world.setLighting(case1Lights)) { return RHITestResult::fail("Could not set DL-02 Case 1 lights"); }
        std::array<CardCapture, 2> case1;
        if (auto err = runFrame(case1); !err.empty()) { return RHITestResult::fail("DL-02 Case 1: " + err); }

        uint32_t receiverSlot = kPersistentCardCapacity;
        for (uint32_t slot = 0; slot < kPersistentResidentCards; ++slot) {
            const auto card = readSurfaceValue<CapturedCard>(case1[1]->artifacts[3].bytes, slot);
            if (card.metadata[0] == uint32_t(receiver) && card.axisZ[2] > 0.99f) {
                receiverSlot = slot;
                break;
            }
        }
        if (receiverSlot == kPersistentCardCapacity) { return RHITestResult::fail("DL-02 missing receiver +Z card"); }

        // Verify exact numerical parity across all covered receiver front card texels and check culled light lists.
        uint32_t receiverCovered = 0u;
        float maxDirectDiff = 0.0f;
        for (uint32_t row = 0; row < kTileEdge; ++row) {
            const uint32_t rowBase = cardPixelOffset(receiverSlot, row);
            for (uint32_t col = 0; col < kTileEdge; ++col) {
                const size_t px = rowBase + col;
                if (readSurfaceValue<uint16_t>(case1[1]->artifacts[2].bytes, px) == UINT16_MAX) { continue; }
                const auto bruteDir = readSurfaceValue<FloatPixel>(case1[0]->artifacts[0].bytes, px);
                const auto tiledDir = readSurfaceValue<FloatPixel>(case1[1]->artifacts[0].bytes, px);
                const auto bruteLit = readSurfaceValue<HalfPixel>(case1[0]->artifacts[1].bytes, px);
                const auto tiledLit = readSurfaceValue<HalfPixel>(case1[1]->artifacts[1].bytes, px);
                for (size_t c = 0; c < 3; ++c) {
                    const float diff = std::abs(tiledDir[c] - bruteDir[c]);
                    maxDirectDiff = std::max(maxDirectDiff, diff);
                    if (!std::isfinite(tiledDir[c]) || diff > std::max(1e-4f, bruteDir[c] * 2e-3f)) {
                        return RHITestResult::fail(std::format("DL-02 Case 1 direct mismatch at px {} ch {}: tiled={} brute={}",
                            px, c, tiledDir[c], bruteDir[c]));
                    }
                    if (std::abs(halfToFloat(tiledLit[c]) - halfToFloat(bruteLit[c])) >
                        std::max(2e-3f, std::abs(halfToFloat(bruteLit[c])) * 5e-3f)) {
                        return RHITestResult::fail("DL-02 Case 1 lighting mismatch between tiled and brute-force");
                    }
                }
                ++receiverCovered;
            }
        }
        const float centerIrr = readSurfaceValue<FloatPixel>(case1[1]->artifacts[0].bytes, tileCenter(receiverSlot))[0];
        if (receiverCovered < 128u || !(centerIrr > 0.5f)) {
            return RHITestResult::fail(std::format("DL-02 Case 1 insufficient illumination (covered={}, centerIrr={})",
                receiverCovered, centerIrr));
        }
        for (uint32_t sub = 0; sub < kSubTilesPerCard; ++sub) {
            const uint32_t base = (receiverSlot * kSubTilesPerCard + sub) * kTileStride;
            const uint32_t count = readSurfaceValue<uint32_t>(case1[1]->artifacts[4].bytes, base);
            if (count != 4u) {
                return RHITestResult::fail(std::format("DL-02 Case 1 receiver sub-tile {} kept {} lights, expected 4",
                    sub, count));
            }
            uint32_t seenMask = 0u;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t idx = readSurfaceValue<uint32_t>(case1[1]->artifacts[4].bytes, base + 1u + i);
                if (idx >= 4u || (seenMask & (1u << idx)) != 0u) {
                    return RHITestResult::fail(std::format("DL-02 Case 1 sub-tile {} selected unexpected/duplicate light {}",
                        sub, idx));
                }
                seenMask |= 1u << idx;
            }
        }

        // Case 2: 12 overlapping in-range lights with strictly distinct intensities 1..12 -> Top-8 must pick {4..11}.
        scene::LightingSettings case2Lights;
        for (uint32_t i = 0; i < 12u; ++i) {
            case2Lights.lights.push_back(makePoint({0.0f, 0.0f, 1.25f}, float(i + 1u), 4.0f));
        }
        if (!world.setLighting(case2Lights)) { return RHITestResult::fail("Could not set DL-02 Case 2 lights"); }
        std::array<CardCapture, 2> case2;
        if (auto err = runFrame(case2); !err.empty()) { return RHITestResult::fail("DL-02 Case 2: " + err); }

        for (uint32_t sub = 0; sub < kSubTilesPerCard; ++sub) {
            const uint32_t base = (receiverSlot * kSubTilesPerCard + sub) * kTileStride;
            const uint32_t count = readSurfaceValue<uint32_t>(case2[1]->artifacts[4].bytes, base);
            if (count != 8u) {
                return RHITestResult::fail(std::format("DL-02 Case 2 receiver sub-tile {} kept {} lights, expected Top-8",
                    sub, count));
            }
            uint32_t mask = 0u;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t idx = readSurfaceValue<uint32_t>(case2[1]->artifacts[4].bytes, base + 1u + i);
                if (idx < 4u || idx >= 12u || (mask & (1u << idx)) != 0u) {
                    return RHITestResult::fail(std::format("DL-02 Case 2 sub-tile {} Top-8 selected unexpected light {}",
                        sub, idx));
                }
                mask |= 1u << idx;
            }
            if (mask != 0xff0u) {
                return RHITestResult::fail(std::format("DL-02 Case 2 sub-tile {} Top-8 mask 0x{:x} != 0xff0", sub, mask));
            }
        }
        const float bruteTopK = readSurfaceValue<FloatPixel>(case2[0]->artifacts[0].bytes, tileCenter(receiverSlot))[0];
        const float tiledTopK = readSurfaceValue<FloatPixel>(case2[1]->artifacts[0].bytes, tileCenter(receiverSlot))[0];
        const float expectedRatio = 68.0f / 78.0f; // sum(5..12) / sum(1..12)
        if (!(bruteTopK > 1.0f) || std::abs(tiledTopK / bruteTopK - expectedRatio) > 0.005f) {
            return RHITestResult::fail(std::format("DL-02 Case 2 Top-8 irradiance ratio {:.5f} != {:.5f} (tiled={}, brute={})",
                tiledTopK / std::max(bruteTopK, 1e-6f), expectedRatio, tiledTopK, bruteTopK));
        }
        if (validation.failed()) {
            return RHITestResult::fail("DL-02 Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass(std::format("DL-02 light tile culling matched brute-force (max diff {:.6f}, culled 8/12) "
            "and enforced Top-8 strongest selection (ratio {:.4f}).", maxDirectDiff, tiledTopK / bruteTopK));
    }
};

METALLIC_REGISTER_RHI_TEST(LumenSurfaceCacheDL02LightTileCullingTest);

class LumenSurfaceCacheDL04HardwareSunTest final : public RHITest {
public:
    LumenSurfaceCacheDL04HardwareSunTest()
    {
        name = "lumen_surface_cache_dl04_hardware_sun_shadows";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        using FloatPixel = std::array<float, 4>;
        constexpr float kSunIlluminance = 6.0f;

        bench::ValidationRecorder validation;
        auto device = bench::createTestDevice(context, {.applicationName = "Lumen DL-04 hardware sun shadows",
            .enableValidation = context.enableValidation, .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true, .enableRayTracingAccelerationStructure = true, .enableRayQuery = true,
            .enableClusterAccelerationStructure = true, .validationSink = validation.sink()});
        if (hasError(device, Error::Unsupported)) {
            return RHITestResult::skip("DL-04 hardware sun shadows require scene acceleration structures and ray queries");
        }
        if (!device) { return RHITestResult::fail("Could not initialize DL-04 device"); }
        auto& gpu = **device;
        if (!gpu.capabilities().shaderStorageImageExtendedFormats) {
            return RHITestResult::skip("DL-04 requires R8 GDF and R16 depth storage formats");
        }

        const auto fixture = context.outputDirectory / "LumenDL04HardwareSun.gltf";
        std::error_code copyError;
        std::filesystem::copy_file(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/SingleBounce.gltf",
            fixture, std::filesystem::copy_options::overwrite_existing, copyError);
        if (copyError) { return RHITestResult::fail("Could not copy DL-04 fixture: " + copyError.message()); }
        scene::SceneDocument document;
        if (!document.load(fixture)) { return RHITestResult::fail(document.lastLoadResult().error); }
        const auto receiver = document.objectForNode(0).entity();
        const auto farOccluder = document.objectForNode(1).entity();
        const auto thinBlocker = document.objectForNode(2).entity();
        auto emitterMat = document.materials()[1];
        emitterMat.emissiveFactor = float3(0.0f);
        if (!document.setMaterialProperties(1, emitterMat)) {
            return RHITestResult::fail("Could not disable DL-04 emitter glow");
        }

        const auto makeThinBlockerMatrix = [](float x) {
            float4x4 m = float4x4::Identity();
            m.a[0] = 1.0f;
            m.a[5] = 4.0f;
            m.a[10] = 0.02f; // ~2.1 cm thick sheet in Z
            m.a[12] = x;
            m.a[13] = 0.0f;
            m.a[14] = 1.2f;
            return m;
        };
        const auto makeFarOccluderMatrix = [](float x) {
            float4x4 m = float4x4::Identity();
            m.a[12] = x;
            m.a[13] = 0.0f;
            m.a[14] = 1.6f; // spans z in [1.285, 1.915] -> 0.965..1.595 m from receiver +Z face (z=0.32)
            return m;
        };
        if (!document.setObjectWorldMatrix(thinBlocker, makeThinBlockerMatrix(3.0f)) ||
            !document.setObjectWorldMatrix(farOccluder, makeFarOccluderMatrix(3.0f))) {
            return RHITestResult::fail("Could not place DL-04 occluders aside");
        }

        std::string log;
        const auto receiverField = context.outputDirectory / "LumenDL04Receiver.meshdf";
        const auto farField = context.outputDirectory / "LumenDL04FarOccluder.meshdf";
        const auto receiverCards = context.outputDirectory / "LumenDL04Receiver.meshcards";
        const auto blockerCards = context.outputDirectory / "LumenDL04Blocker.meshcards";
        // Bake receiver (mesh 0) + far occluder (mesh 1) into GDF; thinBlocker (mesh 2) is TLAS-only!
        if (!writeAnalyticBoxField(receiverField, document, log, 0) ||
            !writeAnalyticBoxField(farField, document, log, 1) ||
            !writeAnalyticBoxCards(receiverCards, document, 0, log) ||
            !writeAnalyticBoxCards(blockerCards, document, 2, log)) {
            return RHITestResult::fail(log);
        }

        RenderGraph graph;
        const std::vector<std::string> cardList{receiverCards.generic_string(), blockerCards.generic_string()};
        if (!graph.addNode("SceneAccelerationStructurePass", "SceneAS", {{"path", fixture.generic_string()},
                {"AsyncComputePreferred", false}, {"meshletNormalConeCull", false}}) ||
            !graph.addNode("GlobalDistanceFieldPagesPass", "GDF", {
                {"distanceFieldPaths", {receiverField.generic_string(), farField.generic_string()}},
                {"center", {0.0f, 0.0f, 0.65f}}, {"extent", 2.2f}, {"resolution", 84}, {"maxPhysicalPages", 1728},
                {"quantized", true}, {"persistentPages", true}}) ||
            !graph.addNode("LumenSurfaceCachePass", "SurfaceGDF", {{"meshCardPaths", cardList},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"hardwareSunShadows", false}, {"exportDirectIrradiance", true}, {"persistentCards", true}}) ||
            !graph.addNode("LumenSurfaceCachePass", "SurfaceHWSun", {{"meshCardPaths", cardList},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"hardwareSunShadows", true}, {"hardwareSunShadowMaxDistance", 50.0f}, {"farFieldBias", 5.0f},
                {"asyncCompute", true}, {"exportDirectIrradiance", true}, {"persistentCards", true}}) ||
            !graph.addNode("LumenSurfaceCachePass", "SurfaceFallbackNear", {{"meshCardPaths", cardList},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"hardwareSunShadows", true}, {"hardwareSunShadowMaxDistance", 0.5f}, {"farFieldBias", 0.0f},
                {"exportDirectIrradiance", true}, {"persistentCards", true}}) ||
            !graph.addNode("LumenSurfaceCachePass", "SurfaceFallbackBiased", {{"meshCardPaths", cardList},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"hardwareSunShadows", true}, {"hardwareSunShadowMaxDistance", 0.5f}, {"farFieldBias", 2.0f},
                {"exportDirectIrradiance", true}, {"persistentCards", true}})) {
            return RHITestResult::fail("Could not build DL-04 graph");
        }
        for (const char* pass : {"SurfaceGDF", "SurfaceHWSun", "SurfaceFallbackNear", "SurfaceFallbackBiased"}) {
            for (const char* field : {"pageTable", "pageAtlas", "coarseMip", "domain"}) {
                if (!graph.addEdge(makeRenderGraphFieldName("GDF", field), makeRenderGraphFieldName(pass, field))) {
                    return RHITestResult::fail("Could not wire GDF to DL-04 pass");
                }
            }
            if (std::string_view(pass) != "SurfaceGDF" &&
                !graph.addEdge("SceneAS.accelerationStructure", makeRenderGraphFieldName(pass, "accelerationStructure"))) {
                return RHITestResult::fail("Could not wire TLAS to DL-04 pass");
            }
            if (!graph.markOutput(makeRenderGraphFieldName(pass, "directIrradiance"))) {
                return RHITestResult::fail("Could not mark DL-04 output");
            }
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment env;
        env.source = environment::EnvironmentSource::HDRI;
        env.astronomy.mode = environment::AstronomyMode::Manual;
        env.moon.enabled = false;
        env.sun.enabled = true;
        env.sun.direction = {0.0f, 0.0f, -1.0f}; // shines straight onto receiver +Z face
        env.sun.illuminance = kSunIlluminance;
        if (!world.setWorldEnvironment(env) || !world.setLighting(scene::LightingSettings{})) {
            return RHITestResult::fail("Could not set DL-04 sun");
        }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 3.0f};
        camera.orthographic = true;
        camera.orthoHeight = 1.25f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Invalid DL-04 camera");
        }

        CardUpdateInspector inspector;
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "SurfaceGDF"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("SurfaceGDF.directIrradiance"),
                cardBufferCapture("SurfaceGDF.cards", kPersistentCardCapacity * sizeof(CapturedCard) / sizeof(uint32_t))})}},
            {{"pass", "SurfaceHWSun"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("SurfaceHWSun.directIrradiance")})}},
            {{"pass", "SurfaceFallbackNear"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("SurfaceFallbackNear.directIrradiance")})}},
            {{"pass", "SurfaceFallbackBiased"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("SurfaceFallbackBiased.directIrradiance")})}},
        })}}}};
        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        if (!executor.compile(gpu, graph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("DL-04 compile: " + log);
        }
        auto* graphicsQueue = gpu.getQueue(QueueType::Graphics);
        auto* computeQueue = gpu.getQueue(QueueType::Compute);
        const bool hasAsyncQueue = computeQueue && graphicsQueue && !computeQueue->sameQueue(*graphicsQueue);
        const RenderGraphSubmitDesc submit{
            .graphicsQueue = graphicsQueue,
            .computeQueue = hasAsyncQueue ? computeQueue : nullptr,
            .recordingWorkerLimit = 1};
        std::array<CardCapture, 4> cap;
        const auto runFrame = [&](std::string_view label) -> std::string {
            if (const auto r = executor.execute(submit); !r) { return std::string(label) + ": " + std::string(resultToString(r)); }
            if (!executor.waitForSubmittedWork()) { return std::string(label) + ": wait failed"; }
            inspector.runtime.poll();
            if (inspector.response.value("status", "") != "ok") { return std::string(label) + ": " + inspector.response.dump(); }
            const auto& jobs = inspector.response.at("result").at("jobs");
            for (size_t i = 0; i < cap.size(); ++i) {
                cap[i] = inspector.runtime.core().completedCapture(jobs.at(i).at("job").get<std::string>());
                if (!cap[i]) { return std::string(label) + ": missing capture"; }
            }
            return {};
        };

        // Phase 1: Both occluders aside -> all 4 passes light receiver +Z face at kSunIlluminance.
        if (auto err = runFrame("Phase 1 open sun"); !err.empty()) { return RHITestResult::fail(err); }
        const uint32_t asyncBranches = executor.executionStats().asyncComputeBranches;
        if (hasAsyncQueue && asyncBranches == 0u) {
            return RHITestResult::fail("DL-04 asyncCompute: true did not record an async compute branch on an independent compute queue");
        }
        uint32_t receiverSlot = kPersistentCardCapacity;
        for (uint32_t slot = 0; slot < kCardCount; ++slot) {
            const auto card = readSurfaceValue<CapturedCard>(cap[0]->artifacts[1].bytes, slot);
            if (card.metadata[0] == uint32_t(receiver) && card.axisZ[2] > 0.99f) {
                receiverSlot = slot;
                break;
            }
        }
        if (receiverSlot == kPersistentCardCapacity) { return RHITestResult::fail("DL-04 missing receiver +Z card"); }
        const size_t centerPx = tileCenter(receiverSlot);
        const auto irr = [&](size_t passIdx) {
            return readSurfaceValue<FloatPixel>(cap[passIdx]->artifacts[0].bytes, centerPx)[0];
        };
        const auto approx = [](float value, float expected) {
            return std::abs(value - expected) <= std::max(0.02f, expected * 0.02f);
        };
        if (!approx(irr(0), kSunIlluminance) || !approx(irr(1), kSunIlluminance)) {
            return RHITestResult::fail(std::format("DL-04 Phase 1 open sun expected {} lx, got GDF={} HWSun={}",
                kSunIlluminance, irr(0), irr(1)));
        }

        // Phase 2: Move 2cm TLAS-only thinBlocker between Sun and receiver.
        if (!document.setObjectWorldMatrix(thinBlocker, makeThinBlockerMatrix(0.0f))) {
            return RHITestResult::fail("Could not position DL-04 thin blocker");
        }
        if (auto err = runFrame("Phase 2 thin TLAS blocker"); !err.empty()) { return RHITestResult::fail(err); }
        const float gdfBlocked = irr(0), hwBlocked = irr(1);
        if (!approx(gdfBlocked, kSunIlluminance) || !approx(hwBlocked, 0.0f)) {
            return RHITestResult::fail(std::format("DL-04 Phase 2 thin blocker expected GDF={} HWSun=0, got GDF={} HWSun={}",
                kSunIlluminance, gdfBlocked, hwBlocked));
        }

        // Phase 3: Move thinBlocker aside, move GDF-baked farOccluder into beam (0.965..1.595 m beyond receiver).
        if (!document.setObjectWorldMatrix(thinBlocker, makeThinBlockerMatrix(3.0f)) ||
            !document.setObjectWorldMatrix(farOccluder, makeFarOccluderMatrix(0.0f))) {
            return RHITestResult::fail("Could not position DL-04 far occluder");
        }
        if (auto err = runFrame("Phase 3 GDF fallback + farFieldBias"); !err.empty()) { return RHITestResult::fail(err); }
        const float fallbackNear = irr(2), fallbackBiased = irr(3);
        if (!approx(fallbackNear, 0.0f) || !approx(fallbackBiased, kSunIlluminance)) {
            return RHITestResult::fail(std::format("DL-04 Phase 3 far fallback expected near=0 biased={}, got near={} biased={}",
                kSunIlluminance, fallbackNear, fallbackBiased));
        }
        if (validation.failed()) {
            return RHITestResult::fail("DL-04 Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass(std::format("DL-04 hardware sun shadows verified (thin TLAS blocker: GDF {:.2f} vs HW {:.2f} lx; "
            "GDF fallback: near {:.2f} vs farFieldBias {:.2f} lx; asyncBranches={}).",
            gdfBlocked, hwBlocked, fallbackNear, fallbackBiased, asyncBranches));
    }
};

METALLIC_REGISTER_RHI_TEST(LumenSurfaceCacheDL04HardwareSunTest);

struct HWRTProbeRay {
    std::array<float, 4> originAndTMin{};
    std::array<float, 4> dirAndTMax{};
    std::array<uint32_t, 4> options{}; // x: avoidSelf, y: sampleSurfaceCache, z: mask, w: pad
};
static_assert(sizeof(HWRTProbeRay) == 48);

struct HWRTProbeOutput {
    std::array<float, 4> normalAndHitT{};
    std::array<float, 4> radianceAndPad{};
    std::array<float, 4> hitPosAndPad{};
    std::array<uint32_t, 4> flagsAndIds{}; // x: bits(hit,front,twoSided,validSC,moving,visOccluded), y: objectId, z: instanceId, w: cardIdx
};
static_assert(sizeof(HWRTProbeOutput) == 64);

struct HWRTProbeParams {
    render::builtin_pass::ShaderLumenHardwareTraceBindings hwScene;
    render::ShaderBuffer rays;
    render::ShaderBuffer outputs;
    uint32_t rayCount = 0;
    uint32_t pad0 = 0;
};
static_assert(sizeof(HWRTProbeParams) == 80 && alignof(HWRTProbeParams) == 8 &&
    offsetof(HWRTProbeParams, rays) == 64);

struct HWRTProbeMaterialParams {
    render::builtin_pass::ShaderLumenHardwareTraceBindings hwScene;
    render::builtin_pass::ShaderLumenHardwareMaterialBindings hwMaterial;
    render::ShaderBuffer rays;
    render::ShaderBuffer outputs;
    uint32_t rayCount = 0;
    uint32_t pad0 = 0;
};
static_assert(sizeof(HWRTProbeMaterialParams) == 160 && alignof(HWRTProbeMaterialParams) == 16 &&
    offsetof(HWRTProbeMaterialParams, hwMaterial) == 64 &&
    offsetof(HWRTProbeMaterialParams, rays) == 144);

constexpr uint64_t kHWRTProbeTestABI = 0x4c554d454e990001ull;
constexpr uint64_t kHWRTProbeMaterialTestABI = 0x4c554d454e990002ull;
constexpr uint32_t kHWRTProbeRayCount = 8u;

struct WorldAABB {
    float3 min{std::numeric_limits<float>::infinity()};
    float3 max{-std::numeric_limits<float>::infinity()};
    float3 center() const { return (min + max) * 0.5f; }
    float3 extent() const { return max - min; }
};

WorldAABB computeRenderNodeWorldBounds(const scene::Scene& scene, uint32_t nodeIndex)
{
    WorldAABB bounds;
    const auto& rn = scene.renderNodes()[nodeIndex];
    const auto& prim = scene.renderPrimitives()[rn.renderPrimitiveIndex];
    const auto& m = rn.worldMatrix.a;
    for (const float3& p : prim.positions) {
        const float3 w{
            m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
        bounds.min = {std::min(bounds.min.x, w.x), std::min(bounds.min.y, w.y), std::min(bounds.min.z, w.z)};
        bounds.max = {std::max(bounds.max.x, w.x), std::max(bounds.max.y, w.y), std::max(bounds.max.z, w.z)};
    }
    return bounds;
}

class LumenHWRTProbeTestPass final : public render::ComputePass {
public:
    static bool ensureRegistered()
    {
        static const bool registered = render::registerRenderGraphPassType(
            "LumenHWRTProbeTestPass", "Inline RayQuery HWRT Lumen shared-base probe pass",
            [] { return std::make_unique<LumenHWRTProbeTestPass>(); });
        return registered;
    }

    std::span<const render::RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{render::GPUSceneSubsystem::kSubsystemId};
        return required;
    }

    render::RenderGraphSceneDependency sceneDependency() const override
    {
        return render::builtin_pass::lumenHardwareTraceSceneDependency(true);
    }

    render::SceneStreamingRequirements sceneResourcesRequired(const render::RenderGraphCompileContext&) const override
    {
        const bool needsMaterials =
            properties().value("hardwareAlphaTest", false) || properties().value("hitLighting", false);
        return render::builtin_pass::lumenHardwareTraceSceneResourcesRequired(needsMaterials);
    }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        render::builtin_pass::reflectLumenHardwareTraceInputs(reflection);
        reflection.addBufferOutput("probeResults", "HWRT probe ray outputs")
            .buffer(uint64_t(kHWRTProbeRayCount) * sizeof(HWRTProbeOutput), sizeof(uint32_t))
            .storageWrite().bufferLayout("u32");
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        using namespace render;
        const auto hwBackend = builtin_pass::parseLumenHardwareTraceBackendProperty(properties(), log);
        if (!hwBackend) { return makeError(hwBackend.error()); }
        if (auto r = builtin_pass::validateLumenHardwareTraceCapabilities(context.device, log, *hwBackend); !r) {
            return r;
        }
        hardwareBackend_ = *hwBackend;
        device_ = context.device;
        const std::string shaderDir = properties().value("shaderDir", std::string{});
        if (shaderDir.empty()) {
            log = "LumenHWRTProbeTestPass requires shaderDir property";
            return makeError(Error::InvalidArgument);
        }

        const auto& jsonRays = properties().at("rays");
        if (!jsonRays.is_array() || jsonRays.size() != kHWRTProbeRayCount) {
            log = "LumenHWRTProbeTestPass requires exactly 8 rays";
            return makeError(Error::InvalidArgument);
        }
        std::array<HWRTProbeRay, kHWRTProbeRayCount> rays{};
        for (size_t i = 0; i < kHWRTProbeRayCount; ++i) {
            const auto& r = jsonRays.at(i);
            for (size_t c = 0; c < 4; ++c) {
                rays[i].originAndTMin[c] = r.at("o").at(c).get<float>();
                rays[i].dirAndTMax[c] = r.at("d").at(c).get<float>();
                rays[i].options[c] = r.at("opt").at(c).get<uint32_t>();
            }
        }
        auto rayBuf = device_->createBuffer({
            .size = sizeof(rays),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::HostUpload,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!rayBuf) { return makeError(rayBuf.error()); }
        void* mapped = (*rayBuf)->map();
        if (!mapped) { return makeError(Error::Failure); }
        std::memcpy(mapped, rays.data(), sizeof(rays));
        (*rayBuf)->flush({0, sizeof(rays)});
        (*rayBuf)->unmap();
        rayBuffer_ = std::move(*rayBuf);

        const std::filesystem::path shaderPath = std::filesystem::path(shaderDir) / "LumenHWRTProbeTest.slang";
        constexpr std::string_view kProbeShaderSource = R"SLANG(#language slang 2026
module LumenHWRTProbeTest;

import ShaderCore;
import ParameterRoot;
import LumenHardwareRayTracing;

using Metallic;
using Metallic.Lumen;

struct ProbeRay
{
    float4 originAndTMin;
    float4 dirAndTMax;
    uint4 options;
};

struct ProbeOutput
{
    float4 normalAndHitT;
    float4 radianceAndPad;
    float4 hitPosAndPad;
    uint4 flagsAndIds;
};

struct ProbeParams
{
    LumenHardwareTraceBindings hwScene;
#if (defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK) || \
    (defined(METALLIC_LUMEN_HWRT_HIT_LIGHTING) && METALLIC_LUMEN_HWRT_HIT_LIGHTING)
    LumenHardwareMaterialBindings hwMaterial;
#endif
    ResourceHandle<StructuredBuffer<ProbeRay>> rays;
    ResourceHandle<RWStructuredBuffer<ProbeOutput>> outputs;
    uint rayCount;
    uint pad0;
};

[shader("compute")]
[numthreads(8, 1, 1)]
void lumenHWRTProbeMain(uint3 tid : SV_DispatchThreadID)
{
    ProbeParams params = getParameters<ProbeParams>();
    if (tid.x >= params.rayCount) { return; }

    ProbeRay r = resolveUniform(params.rays)[tid.x];
    LumenHardwareTraceScene scene = resolveLumenHardwareTraceScene(params.hwScene);

    LumenHardwareRayInput input;
    input.origin = r.originAndTMin.xyz;
    input.tMin = r.originAndTMin.w;
    input.direction = r.dirAndTMax.xyz;
    input.tMax = r.dirAndTMax.w;
    input.surfaceCacheBias = 0.0f;
    input.minSurfaceCacheDistance = 0.005f;
    input.instanceMask = r.options.z;
    input.avoidSelfIntersections = r.options.x != 0u;
    input.sampleSurfaceCache = r.options.y != 0u;
    input.forceHitLighting = r.options.w != 0u;

#if (defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK) || \
    (defined(METALLIC_LUMEN_HWRT_HIT_LIGHTING) && METALLIC_LUMEN_HWRT_HIT_LIGHTING)
    LumenHardwareMaterialScene matScene = resolveLumenHardwareMaterialScene(params.hwMaterial);
    LumenHardwareRayResult hit = traceLumenHardwareRaySurfaceCache(scene, matScene, input);
    bool visOccluded = traceLumenHardwareVisibilityRay(
        scene, matScene, input.origin, input.direction, input.tMin, input.tMax, input.instanceMask);
#else
    LumenHardwareRayResult hit = traceLumenHardwareRaySurfaceCache(scene, input);
    bool visOccluded = traceLumenHardwareVisibilityRay(
        scene, input.origin, input.direction, input.tMin, input.tMax, input.instanceMask);
#endif

    uint flags = (hit.bHit ? 1u : 0u) |
        (hit.bFrontFace ? 2u : 0u) |
        (hit.bTwoSided ? 4u : 0u) |
        (hit.bValidSurfaceCache ? 8u : 0u) |
        (hit.bIsMoving ? 16u : 0u) |
        (visOccluded ? 32u : 0u) |
        (hit.bHitLightingEvaluated ? 64u : 0u);

    ProbeOutput outRec;
    outRec.normalAndHitT = float4(hit.geometryWorldNormal, hit.hitDistance);
    outRec.radianceAndPad = float4(hit.radiance, 0.0f);
    outRec.hitPosAndPad = float4(hit.hitPosition, 0.0f);
    outRec.flagsAndIds = uint4(flags, hit.objectId, hit.instanceId, hit.dominantCardIndex);
    resolveUniform(params.outputs)[tid.x] = outRec;
}
)SLANG";
        bool needsWrite = true;
        if (std::ifstream existing(shaderPath, std::ios::binary | std::ios::ate); existing) {
            const auto existingSize = existing.tellg();
            if (existingSize == static_cast<std::streamoff>(kProbeShaderSource.size())) {
                std::string current(kProbeShaderSource.size(), '\0');
                existing.seekg(0);
                if (existing.read(current.data(), existingSize) && current == kProbeShaderSource) {
                    needsWrite = false;
                }
            }
        }
        if (needsWrite) {
            std::ofstream out(shaderPath, std::ios::binary | std::ios::trunc);
            out.write(kProbeShaderSource.data(), static_cast<std::streamsize>(kProbeShaderSource.size()));
            if (!out) {
                log = "Failed to write LumenHWRTProbeTest.slang";
                return makeError(Error::Failure);
            }
        }

        const bool allowPositionFetch = properties().value("usePositionFetch", true);
        hardwareAlphaTest_ = properties().value("hardwareAlphaTest", false);
        hitLighting_ = properties().value("hitLighting", false);
        const bool usesMaterials = hardwareAlphaTest_ || hitLighting_;
        bindingMode_ = builtin_pass::resolveLumenHardwareTraceBindingMode(
            *device_, hardwareBackend_, allowPositionFetch, hardwareAlphaTest_, hitLighting_);
        std::vector<SlangMacroDefine> defines;
        std::vector<const char*> capabilities;
        builtin_pass::appendLumenHardwareTraceShaderOptions(
            *device_, defines, capabilities, allowPositionFetch, hardwareAlphaTest_, hitLighting_, hardwareBackend_);
        const char* debugName = usesMaterials
            ? "LumenHWRTProbeTest_Material"
            : ((allowPositionFetch && builtin_pass::lumenHardwareTraceSupportsPositionFetch(*device_))
                ? "LumenHWRTProbeTest_PosFetch"
                : "LumenHWRTProbeTest_Decode");
        const auto abi = usesMaterials
            ? parameterAbi<HWRTProbeMaterialParams>(kHWRTProbeMaterialTestABI)
            : parameterAbi<HWRTProbeParams>(kHWRTProbeTestABI);
        const char* extraPaths[] = {PROJECT_SOURCE_DIR "/Shaders"};
        return ShaderRegistry::instance().getComputeKernel(
            *device_,
            {.moduleName = "LumenHWRTProbeTest",
             .entryPointName = "lumenHWRTProbeMain",
             .searchPath = shaderDir.c_str(),
             .additionalSearchPaths = extraPaths,
             .capabilities = capabilities,
             .macroDefines = defines},
            {.parameters = abi,
             .debugName = debugName},
            kernel_,
            log);
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        using namespace render;
        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) { return makeError(registry.error()); }
        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(context.commandBuffer()));
        auto hwScene = builtin_pass::bindLumenHardwareTrace(context, writer, 0.05f, 0.01f, 0.10f, bindingMode_);
        if (!hwScene) { return makeError(hwScene.error()); }
        EncodedParameters encoded;
        if (hardwareAlphaTest_ || hitLighting_) {
            auto hwMaterial = builtin_pass::bindLumenHardwareMaterial(context, writer, nullptr, bindingMode_);
            if (!hwMaterial) { return makeError(hwMaterial.error()); }
            HWRTProbeMaterialParams params{
                .hwScene = *hwScene,
                .hwMaterial = *hwMaterial,
                .rays = writer.buffer(rayBuffer_.get()),
                .outputs = writer.buffer(context.outputBuffer("probeResults").buffer()),
                .rayCount = kHWRTProbeRayCount,
            };
            auto enc = writer.encode(params, kHWRTProbeMaterialTestABI);
            if (!enc) { return makeError(enc.error()); }
            encoded = std::move(*enc);
        } else {
            HWRTProbeParams params{
                .hwScene = *hwScene,
                .rays = writer.buffer(rayBuffer_.get()),
                .outputs = writer.buffer(context.outputBuffer("probeResults").buffer()),
                .rayCount = kHWRTProbeRayCount,
            };
            auto enc = writer.encode(params, kHWRTProbeTestABI);
            if (!enc) { return makeError(enc.error()); }
            encoded = std::move(*enc);
        }
        const RenderGraphStageUse uses[]{
            {"accelerationStructure", RenderGraphResourceAccess::AccelerationStructureShaderRead},
            {"cards", RenderGraphResourceAccess::BufferStorageRead},
            {"cardScene", RenderGraphResourceAccess::BufferStorageRead},
            {"cardDepth", RenderGraphResourceAccess::TextureSampleRead},
            {"cardLighting", RenderGraphResourceAccess::TextureSampleRead},
            {"probeResults", RenderGraphResourceAccess::BufferStorageWrite},
        };
        const RenderGraphStage stage{
            "Probe HWRT Lumen shared base", uses,
            [&](CommandBuffer& cmd) { return kernel_.dispatch(cmd, encoded, 1u, 1u, 1u); }};
        return context.executeStages({&stage, 1u});
    }

private:
    render::Device* device_ = nullptr;
    render::builtin_pass::LumenHardwareTraceGeometryBackend hardwareBackend_ =
        render::builtin_pass::LumenHardwareTraceGeometryBackend::Auto;
    render::builtin_pass::LumenHardwareTraceBindingMode bindingMode_ =
        render::builtin_pass::LumenHardwareTraceBindingMode::Any;
    bool hardwareAlphaTest_ = false;
    bool hitLighting_ = false;
    std::unique_ptr<render::Buffer> rayBuffer_;
    render::ComputeKernel kernel_;
};

class LumenHWRTBaseTest final : public RHITest {
public:
    LumenHWRTBaseTest()
    {
        name = "lumen_hwrt_base_normal_backface_visibility";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        LumenHWRTProbeTestPass::ensureRegistered();

        bench::ValidationRecorder validation;
        auto device = bench::createTestDevice(context, {.applicationName = "Lumen HWRT shared base test",
            .enableValidation = context.enableValidation, .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true, .enableRayTracingAccelerationStructure = true, .enableRayQuery = true,
            .enableClusterAccelerationStructure = true, .validationSink = validation.sink()});
        if (hasError(device, Error::Unsupported)) {
            return RHITestResult::skip("Lumen HWRT base test requires ray query and CLAS support");
        }
        if (!device) { return RHITestResult::fail("Could not initialize Lumen HWRT base device"); }
        auto& gpu = **device;
        if (!gpu.capabilities().shaderStorageImageExtendedFormats) {
            return RHITestResult::skip("Lumen HWRT base test requires R16 depth storage formats");
        }

        const auto fixture = context.outputDirectory / "LumenHWRTBase.gltf";
        std::error_code copyError;
        std::filesystem::copy_file(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/SingleBounce.gltf",
            fixture, std::filesystem::copy_options::overwrite_existing, copyError);
        if (copyError) { return RHITestResult::fail("Could not copy HWRT base fixture: " + copyError.message()); }
        scene::SceneDocument document;
        if (!document.load(fixture)) { return RHITestResult::fail(document.lastLoadResult().error); }
        const auto receiver = document.objectForNode(0).entity();
        const auto emitter = document.objectForNode(1).entity();
        const auto blocker = document.objectForNode(2).entity();

        auto emitterMat = document.materials()[1];
        emitterMat.emissiveFactor = float3(6.0f, 2.0f, 1.0f);
        if (!document.setMaterialProperties(1, emitterMat)) {
            return RHITestResult::fail("Could not configure HWRT base emitter material");
        }

        const WorldAABB rBounds = computeRenderNodeWorldBounds(document, 0);
        const float3 rCenter = rBounds.center();

        // Position emitter directly in front of receiver (+Z).
        auto emitterMatrix = document.nodes()[1].worldMatrix;
        const WorldAABB eInitial = computeRenderNodeWorldBounds(document, 1);
        emitterMatrix.a[12] += rCenter.x - eInitial.center().x;
        emitterMatrix.a[13] += rCenter.y - eInitial.center().y;
        emitterMatrix.a[14] += (rBounds.max.z + 1.2f) - eInitial.min.z;
        if (!document.setObjectWorldMatrix(emitter, emitterMatrix)) {
            return RHITestResult::fail("Could not place HWRT base emitter");
        }
        const WorldAABB eBounds = computeRenderNodeWorldBounds(document, 1);
        const float3 eCenter = eBounds.center();

        // Position blocker aside with negative-scale mirror + non-uniform scale (det = -0.75 < 0).
        const auto makeMirroredBlockerMatrix = [&](float xOffset) {
            float4x4 m = float4x4::Identity();
            m.a[0] = -1.0f;
            m.a[5] = 1.5f;
            m.a[10] = 0.5f;
            m.a[12] = rCenter.x - 2.0f + xOffset;
            m.a[13] = rCenter.y;
            m.a[14] = rCenter.z;
            return m;
        };
        if (!document.setObjectWorldMatrix(blocker, makeMirroredBlockerMatrix(0.0f))) {
            return RHITestResult::fail("Could not place mirrored HWRT base blocker");
        }
        const WorldAABB bBounds = computeRenderNodeWorldBounds(document, 2);
        const float3 bCenter = bBounds.center();

        std::string log;
        std::vector<std::string> cardPaths;
        for (int32_t mesh = 0; mesh < 3; ++mesh) {
            const auto cards = context.outputDirectory / ("LumenHWRTBase" + std::to_string(mesh) + ".meshcards");
            if (!writeAnalyticBoxCards(cards, document, mesh, log)) {
                return RHITestResult::fail(log);
            }
            cardPaths.push_back(cards.generic_string());
        }

        const auto makeRayJson = [](float3 o, float tMin, float3 d, float tMax, uint32_t avoidSelf, uint32_t sampleSC) {
            return RenderGraphProperties{
                {"o", {o.x, o.y, o.z, tMin}},
                {"d", {d.x, d.y, d.z, tMax}},
                {"opt", {avoidSelf, sampleSC, 0xffu, 0u}},
            };
        };
        RenderGraphProperties raysJson = RenderGraphProperties::array({
            // 0: Unmirrored front hit on receiver +Z face (sunlit)
            makeRayJson({rCenter.x, rCenter.y, rBounds.max.z + 0.5f}, 0.0f, {0.0f, 0.0f, -1.0f}, 5.0f, 1u, 1u),
            // 1: Front hit on bright emissive emitter -Z face
            makeRayJson({eCenter.x, eCenter.y, eBounds.min.z - 0.3f}, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 1u, 1u),
            // 2: Front hit on negative-scale mirrored blocker +Z face (det < 0)
            makeRayJson({bCenter.x, bCenter.y, bBounds.max.z + 0.5f}, 0.0f, {0.0f, 0.0f, -1.0f}, 5.0f, 1u, 1u),
            // 3: Single-sided backface hit from inside receiver (dist > skipBackFaceHitDistance)
            makeRayJson(rCenter, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 1u, 1u),
            // 4: AvoidSelfIntersections ON (0.015 m inside receiver +Z wall -> skips backface, hits emitter)
            makeRayJson({rCenter.x, rCenter.y, rBounds.max.z - 0.015f}, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 1u, 1u),
            // 5: AvoidSelfIntersections OFF (same ray -> stops at receiver backface, dark)
            makeRayJson({rCenter.x, rCenter.y, rBounds.max.z - 0.015f}, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 0u, 1u),
            // 6: Open sky miss + clear visibility
            makeRayJson({rCenter.x, rBounds.max.y + 1.0f, rCenter.z}, 0.0f, {0.0f, 1.0f, 0.0f}, 10.0f, 1u, 1u),
            // 7: Short visibility ray terminating before receiver
            makeRayJson({rCenter.x, rCenter.y, rBounds.max.z + 0.5f}, 0.0f, {0.0f, 0.0f, -1.0f}, 0.25f, 1u, 0u),
        });

        RenderGraph graph;
        if (!graph.addNode("SceneAccelerationStructurePass", "SceneAS", {{"AsyncComputePreferred", false},
                {"meshletNormalConeCull", false}}) ||
            !graph.addNode("LumenSurfaceCachePass", "SurfaceHWRT", {{"meshCardPaths", cardPaths},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"hardwareSunShadows", true}, {"hardwarePunctualShadows", true}, {"hardwareRectShadows", true},
                {"exportDirectIrradiance", true}, {"persistentCards", true}}) ||
            !graph.addNode("LumenHWRTProbeTestPass", "Probe", {{"shaderDir", context.outputDirectory.generic_string()},
                {"rays", std::move(raysJson)}}) ||
            !graph.addEdge("SceneAS.accelerationStructure", "SurfaceHWRT.accelerationStructure") ||
            !graph.addEdge("SceneAS.accelerationStructure", "Probe.accelerationStructure") ||
            !graph.addEdge("SurfaceHWRT.cards", "Probe.cards") ||
            !graph.addEdge("SurfaceHWRT.scene", "Probe.cardScene") ||
            !graph.addEdge("SurfaceHWRT.depth", "Probe.cardDepth") ||
            !graph.addEdge("SurfaceHWRT.lighting", "Probe.cardLighting") ||
            !graph.markOutput("Probe.probeResults")) {
            return RHITestResult::fail("Could not build zero-GDF HWRT base probe graph");
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment env;
        env.source = environment::EnvironmentSource::HDRI;
        env.astronomy.mode = environment::AstronomyMode::Manual;
        env.moon.enabled = false;
        env.sun.enabled = true;
        // Shine from +Y,+Z so sun rays clear the emitter in front of receiver +Z face.
        env.sun.direction = {0.0f, -0.8f, -0.6f};
        env.sun.illuminance = 4.0f;
        if (!world.setWorldEnvironment(env) || !world.setLighting(scene::LightingSettings{})) {
            return RHITestResult::fail("Could not configure HWRT base lighting");
        }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 4.0f};
        camera.orthographic = true;
        camera.orthoHeight = 4.0f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Invalid HWRT base camera");
        }

        CardUpdateInspector inspector;
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "Probe"}, {"resources", debug::DebugValue::array({
                cardBufferCapture("Probe.probeResults", kHWRTProbeRayCount * sizeof(HWRTProbeOutput) / sizeof(uint32_t))})}}
        })}}}};

        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        if (!executor.compile(gpu, graph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("HWRT base compile: " + log);
        }
        const RenderGraphSubmitDesc submit{.graphicsQueue = gpu.getQueue(QueueType::Graphics), .recordingWorkerLimit = 1};
        const auto runFrame = [&](std::array<HWRTProbeOutput, kHWRTProbeRayCount>& out, std::string_view label) -> std::string {
            if (const auto r = executor.execute(submit); !r) { return std::string(label) + ": " + std::string(resultToString(r)); }
            if (!executor.waitForSubmittedWork()) { return std::string(label) + ": wait failed"; }
            inspector.runtime.poll();
            if (inspector.response.value("status", "") != "ok") { return std::string(label) + ": " + inspector.response.dump(); }
            const auto job = inspector.response.at("result").at("jobs").at(0).at("job").get<std::string>();
            const auto cap = inspector.runtime.core().completedCapture(job);
            if (!cap || cap->artifacts.empty() || cap->artifacts[0].bytes.size() != sizeof(out)) {
                return std::string(label) + ": invalid probe readback size";
            }
            std::memcpy(out.data(), cap->artifacts[0].bytes.data(), sizeof(out));
            return {};
        };

        auto nearNormal = [](const std::array<float, 4>& n, float3 expected) {
            return std::abs(n[0] - expected.x) < 1e-3f &&
                std::abs(n[1] - expected.y) < 1e-3f &&
                std::abs(n[2] - expected.z) < 1e-3f;
        };

        // Frame 1: Static geometry validation across all 8 probe rays.
        std::array<HWRTProbeOutput, kHWRTProbeRayCount> f1{};
        if (auto err = runFrame(f1, "Frame 1"); !err.empty()) { return RHITestResult::fail(err); }

        const auto checkBit = [](const HWRTProbeOutput& o, uint32_t bit) { return (o.flagsAndIds[0] & bit) != 0u; };
        constexpr uint32_t kHit = 1u, kFront = 2u, kTwoSided = 4u, kValidSC = 8u, kMoving = 16u, kVisBlocked = 32u;

        // Ray 0: Unmirrored receiver +Z front hit.
        if (!checkBit(f1[0], kHit) || !checkBit(f1[0], kFront) || !checkBit(f1[0], kValidSC) || !checkBit(f1[0], kVisBlocked) ||
            checkBit(f1[0], kMoving) || f1[0].flagsAndIds[1] != uint32_t(receiver) ||
            !nearNormal(f1[0].normalAndHitT, {0.0f, 0.0f, 1.0f}) || !(f1[0].radianceAndPad[0] > 0.1f)) {
            return RHITestResult::fail(std::format("Ray 0 receiver front hit failed: flags=0x{:x} obj={} n=({:.4f},{:.4f},{:.4f}) rad={:.4f}",
                f1[0].flagsAndIds[0], f1[0].flagsAndIds[1], f1[0].normalAndHitT[0], f1[0].normalAndHitT[1],
                f1[0].normalAndHitT[2], f1[0].radianceAndPad[0]));
        }
        // Ray 1: Emissive emitter -Z front hit.
        if (!checkBit(f1[1], kHit) || !checkBit(f1[1], kFront) || !checkBit(f1[1], kValidSC) ||
            f1[1].flagsAndIds[1] != uint32_t(emitter) ||
            !nearNormal(f1[1].normalAndHitT, {0.0f, 0.0f, -1.0f}) || !(f1[1].radianceAndPad[0] > 1.0f)) {
            return RHITestResult::fail(std::format("Ray 1 emitter hit failed: flags=0x{:x} obj={} n=({:.4f},{:.4f},{:.4f}) rad={:.4f}",
                f1[1].flagsAndIds[0], f1[1].flagsAndIds[1], f1[1].normalAndHitT[0], f1[1].normalAndHitT[1],
                f1[1].normalAndHitT[2], f1[1].radianceAndPad[0]));
        }
        // Ray 2: Negative-scale mirrored blocker +Z front hit (verifies sign(det) mirror normal correction!).
        if (!checkBit(f1[2], kHit) || !checkBit(f1[2], kFront) || checkBit(f1[2], kMoving) ||
            f1[2].flagsAndIds[1] != uint32_t(blocker) || !nearNormal(f1[2].normalAndHitT, {0.0f, 0.0f, 1.0f})) {
            return RHITestResult::fail(std::format("Ray 2 mirrored blocker normal failed: flags=0x{:x} obj={} n=({:.4f},{:.4f},{:.4f})",
                f1[2].flagsAndIds[0], f1[2].flagsAndIds[1], f1[2].normalAndHitT[0], f1[2].normalAndHitT[1], f1[2].normalAndHitT[2]));
        }
        // Ray 3: Single-sided backface hit (dist > 0.05m) -> dark hit, no exterior SurfaceCache leak.
        if (!checkBit(f1[3], kHit) || checkBit(f1[3], kFront) || checkBit(f1[3], kTwoSided) || checkBit(f1[3], kValidSC) ||
            f1[3].flagsAndIds[1] != uint32_t(receiver) ||
            f1[3].radianceAndPad[0] != 0.0f || f1[3].radianceAndPad[1] != 0.0f || f1[3].radianceAndPad[2] != 0.0f) {
            return RHITestResult::fail(std::format("Ray 3 backface dark hit failed: flags=0x{:x} obj={} rad=({:.4f},{:.4f},{:.4f})",
                f1[3].flagsAndIds[0], f1[3].flagsAndIds[1], f1[3].radianceAndPad[0], f1[3].radianceAndPad[1], f1[3].radianceAndPad[2]));
        }
        // Ray 4 vs Ray 5: AvoidSelfIntersections Retrace skips short 1.5cm self-backface and reaches emitter.
        if (!checkBit(f1[4], kHit) || !checkBit(f1[4], kFront) || !checkBit(f1[4], kValidSC) ||
            f1[4].flagsAndIds[1] != uint32_t(emitter) || !(f1[4].radianceAndPad[0] > 1.0f)) {
            return RHITestResult::fail(std::format("Ray 4 AvoidSelfIntersections retrace failed: flags=0x{:x} obj={} t={:.4f} rad={:.4f}",
                f1[4].flagsAndIds[0], f1[4].flagsAndIds[1], f1[4].normalAndHitT[3], f1[4].radianceAndPad[0]));
        }
        if (!checkBit(f1[5], kHit) || checkBit(f1[5], kFront) || checkBit(f1[5], kValidSC) ||
            f1[5].flagsAndIds[1] != uint32_t(receiver) || !(f1[5].normalAndHitT[3] < 0.03f) ||
            f1[5].radianceAndPad[0] != 0.0f) {
            return RHITestResult::fail(std::format("Ray 5 un-retraced self-backface control failed: flags=0x{:x} obj={} t={:.4f} rad={:.4f}",
                f1[5].flagsAndIds[0], f1[5].flagsAndIds[1], f1[5].normalAndHitT[3], f1[5].radianceAndPad[0]));
        }
        // Ray 6 & Ray 7: Sky miss and finite visibility clear parity.
        if (checkBit(f1[6], kHit) || checkBit(f1[6], kVisBlocked) || std::abs(f1[6].normalAndHitT[3] - 10.0f) > 1e-3f) {
            return RHITestResult::fail(std::format("Ray 6 sky miss failed: flags=0x{:x} t={:.4f}", f1[6].flagsAndIds[0], f1[6].normalAndHitT[3]));
        }
        if (checkBit(f1[7], kHit) || checkBit(f1[7], kVisBlocked)) {
            return RHITestResult::fail(std::format("Ray 7 finite clear visibility failed: flags=0x{:x}", f1[7].flagsAndIds[0]));
        }

        // Frame 2: Move mirrored blocker slightly -> bIsMoving becomes true on blocker only.
        const float shiftX = std::min(0.03f, 0.15f * bBounds.extent().x);
        if (!document.setObjectWorldMatrix(blocker, makeMirroredBlockerMatrix(shiftX))) {
            return RHITestResult::fail("Could not translate mirrored blocker on Frame 2");
        }
        std::array<HWRTProbeOutput, kHWRTProbeRayCount> f2{};
        if (auto err = runFrame(f2, "Frame 2 moving"); !err.empty()) { return RHITestResult::fail(err); }
        if (!checkBit(f2[2], kHit) || !checkBit(f2[2], kMoving) || checkBit(f2[0], kMoving)) {
            return RHITestResult::fail(std::format("Frame 2 bIsMoving check failed: blockerFlags=0x{:x} receiverFlags=0x{:x}",
                f2[2].flagsAndIds[0], f2[0].flagsAndIds[0]));
        }

        // Frame 3: Keep blocker stationary -> bIsMoving resets cleanly to false.
        std::array<HWRTProbeOutput, kHWRTProbeRayCount> f3{};
        if (auto err = runFrame(f3, "Frame 3 stationary"); !err.empty()) { return RHITestResult::fail(err); }
        if (!checkBit(f3[2], kHit) || checkBit(f3[2], kMoving)) {
            return RHITestResult::fail(std::format("Frame 3 bIsMoving reset failed: blockerFlags=0x{:x}", f3[2].flagsAndIds[0]));
        }

        if (validation.failed()) {
            return RHITestResult::fail("HWRT base Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass(std::format(
            "HWRT shared base verified (zero-GDF SurfaceCache, mirrored normal=({:.3f},{:.3f},{:.3f}), "
            "backface dark, AvoidSelfIntersections retrace rad={:.2f}, visibility parity, bIsMoving 0->1->0).",
            f1[2].normalAndHitT[0], f1[2].normalAndHitT[1], f1[2].normalAndHitT[2], f1[4].radianceAndPad[0]));
    }
};

METALLIC_REGISTER_RHI_TEST(LumenHWRTBaseTest);

class LumenRadiosityHWRTTest final : public RHITest {
public:
    LumenRadiosityHWRTTest()
    {
        name = "lumen_radiosity_hwrt";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        using HalfPixel = std::array<uint16_t, 4>;

        bench::ValidationRecorder validation;
        auto device = bench::createTestDevice(context, {.applicationName = "Lumen Radiosity HWRT test",
            .enableValidation = context.enableValidation, .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true, .enableRayTracingAccelerationStructure = true, .enableRayQuery = true,
            .enableClusterAccelerationStructure = true, .validationSink = validation.sink()});
        if (hasError(device, Error::Unsupported)) {
            return RHITestResult::skip("Lumen Radiosity HWRT requires ray query and CLAS support");
        }
        if (!device) { return RHITestResult::fail("Could not initialize Lumen Radiosity HWRT device"); }
        auto& gpu = **device;
        if (!gpu.capabilities().shaderStorageImageExtendedFormats) {
            return RHITestResult::skip("Lumen Radiosity HWRT requires R16 depth storage formats");
        }

        const auto fixture = context.outputDirectory / "LumenRadiosityHWRT.gltf";
        std::error_code copyError;
        std::filesystem::copy_file(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/SingleBounce.gltf",
            fixture, std::filesystem::copy_options::overwrite_existing, copyError);
        if (copyError) { return RHITestResult::fail("Could not copy Radiosity HWRT fixture: " + copyError.message()); }
        scene::SceneDocument document;
        if (!document.load(fixture)) { return RHITestResult::fail(document.lastLoadResult().error); }
        const auto receiver = document.objectForNode(0).entity();
        const auto emitter = document.objectForNode(1).entity();
        const auto blocker = document.objectForNode(2).entity();

        auto emitterMat = document.materials()[1];
        emitterMat.emissiveFactor = float3(8.0f, 3.0f, 1.0f);
        if (!document.setMaterialProperties(1, emitterMat)) {
            return RHITestResult::fail("Could not configure Radiosity HWRT emitter material");
        }

        const WorldAABB rBounds = computeRenderNodeWorldBounds(document, 0);
        const float3 rCenter = rBounds.center();
        auto emitterMatrix = document.nodes()[1].worldMatrix;
        const WorldAABB eInitial = computeRenderNodeWorldBounds(document, 1);
        emitterMatrix.a[12] += rCenter.x - eInitial.center().x;
        emitterMatrix.a[13] += rCenter.y - eInitial.center().y;
        emitterMatrix.a[14] += (rBounds.max.z + 1.2f) - eInitial.min.z;
        if (!document.setObjectWorldMatrix(emitter, emitterMatrix)) {
            return RHITestResult::fail("Could not align Radiosity HWRT emitter along +Z");
        }
        const WorldAABB eBounds = computeRenderNodeWorldBounds(document, 1);
        const float3 rToE = normalize(eBounds.center() - rCenter);
        const float3 midPos = {rCenter.x, rCenter.y, 0.5f * (rBounds.max.z + eBounds.min.z)};

        const auto makeThinBlockerMatrix = [&](float offAxisShift) {
            float4x4 m = float4x4::Identity();
            // Thin 2cm wall orthogonal to +Z between receiver and emitter.
            m.a[0] = 3.0f; m.a[5] = 3.0f; m.a[10] = 0.02f;
            m.a[12] = midPos.x + offAxisShift; m.a[13] = midPos.y; m.a[14] = midPos.z;
            return m;
        };
        if (!document.setObjectWorldMatrix(blocker, makeThinBlockerMatrix(4.0f))) {
            return RHITestResult::fail("Could not move Radiosity HWRT blocker aside");
        }

        std::string log;
        std::vector<std::string> cardPaths;
        for (int32_t mesh = 0; mesh < 3; ++mesh) {
            const auto cards = context.outputDirectory / ("LumenRadiosityHWRT" + std::to_string(mesh) + ".meshcards");
            if (!writeAnalyticBoxCards(cards, document, mesh, log)) {
                return RHITestResult::fail(log);
            }
            cardPaths.push_back(cards.generic_string());
        }

        // Pure HWRT graph: ZERO GlobalDistanceFieldPagesPass!
        RenderGraph graph;
        if (!graph.addNode("SceneAccelerationStructurePass", "SceneAS", {{"AsyncComputePreferred", false},
                {"meshletNormalConeCull", false}}) ||
            !graph.addNode("LumenSurfaceCachePass", "SurfaceHWRT", {{"meshCardPaths", cardPaths},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"hardwareSunShadows", true}, {"hardwarePunctualShadows", true}, {"hardwareRectShadows", true},
                {"exportDirectIrradiance", true}, {"persistentCards", true}}) ||
            !graph.addNode("LumenRadiosityPass", "RadiosityDense", {{"atlasSize", kAtlasEdge},
                {"tileResolution", kTileEdge}, {"persistentCards", false}, {"hardwareRayTracing", true}}) ||
            !graph.addNode("LumenRadiosityPass", "RadiosityPersistent", {{"atlasSize", kAtlasEdge},
                {"tileResolution", kTileEdge}, {"persistentCards", true}, {"maxCardsPerFrame", kPersistentResidentCards},
                {"hardwareRayTracing", true}}) ||
            !graph.addEdge("SceneAS.accelerationStructure", "SurfaceHWRT.accelerationStructure") ||
            !graph.addEdge("SurfaceHWRT.cardUpdates", "RadiosityPersistent.cardUpdates")) {
            return RHITestResult::fail("Could not build zero-GDF Radiosity HWRT graph");
        }
        for (const char* pass : {"RadiosityDense", "RadiosityPersistent"}) {
            if (!graph.addEdge("SceneAS.accelerationStructure", makeRenderGraphFieldName(pass, "accelerationStructure")) ||
                !graph.addEdge("SurfaceHWRT.cards", makeRenderGraphFieldName(pass, "cards")) ||
                !graph.addEdge("SurfaceHWRT.scene", makeRenderGraphFieldName(pass, "cardScene")) ||
                !graph.addEdge("SurfaceHWRT.depth", makeRenderGraphFieldName(pass, "cardDepth")) ||
                !graph.addEdge("SurfaceHWRT.lighting", makeRenderGraphFieldName(pass, "cardLighting")) ||
                !graph.addEdge("SurfaceHWRT.normal", makeRenderGraphFieldName(pass, "cardNormal")) ||
                !graph.addEdge("SurfaceHWRT.albedo", makeRenderGraphFieldName(pass, "cardAlbedo")) ||
                !graph.addEdge("SurfaceHWRT.emissive", makeRenderGraphFieldName(pass, "cardEmissive")) ||
                !graph.addEdge("SurfaceHWRT.directIrradiance", makeRenderGraphFieldName(pass, "cardDirectLighting")) ||
                !graph.markOutput(makeRenderGraphFieldName(pass, "lighting"))) {
                return RHITestResult::fail("Could not wire zero-GDF Radiosity HWRT inputs");
            }
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment env;
        env.source = environment::EnvironmentSource::HDRI;
        env.astronomy.mode = environment::AstronomyMode::Manual;
        env.sun.enabled = false;
        env.moon.enabled = false;
        if (!world.setWorldEnvironment(env) || !world.setLighting(scene::LightingSettings{})) {
            return RHITestResult::fail("Could not configure Radiosity HWRT dark sun environment");
        }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 4.0f};
        camera.orthographic = true;
        camera.orthoHeight = 4.0f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Invalid Radiosity HWRT camera");
        }

        HistoryResourceManager history;
        if (!history.initialize(gpu)) { return RHITestResult::fail("Could not initialize Radiosity HWRT history"); }
        CardUpdateInspector inspector;
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "SurfaceHWRT"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("SurfaceHWRT.depth"),
                cardBufferCapture("SurfaceHWRT.cards", kPersistentCardCapacity * sizeof(CapturedCard) / sizeof(uint32_t))})}},
            {{"pass", "RadiosityDense"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("RadiosityDense.indirectIrradiance")})}},
            {{"pass", "RadiosityPersistent"}, {"resources", debug::DebugValue::array({
                cardAtlasCapture("RadiosityPersistent.indirectIrradiance")})}},
        })}}}};

        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        if (!executor.compile(gpu, graph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("Radiosity HWRT compile: " + log);
        }
        const RenderGraphSubmitDesc submit{.graphicsQueue = gpu.getQueue(QueueType::Graphics),
            .historyResources = &history, .recordingWorkerLimit = 1};

        std::array<CardCapture, 3> cap{};
        const auto runFrame = [&](std::string_view label) -> std::string {
            if (const auto r = executor.execute(submit); !r) { return std::string(label) + ": " + std::string(resultToString(r)); }
            if (!executor.waitForSubmittedWork()) { return std::string(label) + ": wait failed"; }
            inspector.runtime.poll();
            if (inspector.response.value("status", "") != "ok") { return std::string(label) + ": " + inspector.response.dump(); }
            const auto& jobs = inspector.response.at("result").at("jobs");
            for (size_t i = 0; i < cap.size(); ++i) {
                cap[i] = inspector.runtime.core().completedCapture(jobs.at(i).at("job").get<std::string>());
                if (!cap[i]) { return std::string(label) + ": missing capture"; }
            }
            return {};
        };

        // Run 5 frames with clear line of sight so both dense and persistent Radiosity converge.
        for (uint32_t f = 0; f < 5u; ++f) {
            if (auto err = runFrame("Open frame"); !err.empty()) { return RHITestResult::fail(err); }
        }

        uint32_t facingSlot = kPersistentCardCapacity;
        for (uint32_t slot = 0; slot < kPersistentResidentCards; ++slot) {
            const auto card = readSurfaceValue<CapturedCard>(cap[0]->artifacts[1].bytes, slot);
            const float facing = card.axisZ[0] * rToE.x + card.axisZ[1] * rToE.y + card.axisZ[2] * rToE.z;
            if (card.metadata[0] == uint32_t(receiver) && facing > 0.95f) {
                facingSlot = slot;
                break;
            }
        }
        if (facingSlot == kPersistentCardCapacity) {
            return RHITestResult::fail("Could not find receiver card facing emitter");
        }

        const auto avgCardRed = [&](const CardCapture& radiosityCap) -> std::pair<float, bool> {
            double sum = 0.0;
            uint32_t count = 0u;
            for (uint32_t row = 0; row < kTileEdge; ++row) {
                const uint32_t base = cardPixelOffset(facingSlot, row);
                for (uint32_t col = 0; col < kTileEdge; ++col) {
                    const size_t px = base + col;
                    if (readSurfaceValue<uint16_t>(cap[0]->artifacts[0].bytes, px) == UINT16_MAX) { continue; }
                    const auto rgba = readSurfaceValue<HalfPixel>(radiosityCap->artifacts[0].bytes, px);
                    for (size_t c = 0; c < 4; ++c) {
                        if (!std::isfinite(halfToFloat(rgba[c]))) { return {0.0f, false}; }
                    }
                    sum += halfToFloat(rgba[0]);
                    ++count;
                }
            }
            return {count > 0u ? float(sum / double(count)) : 0.0f, count > 0u};
        };

        const auto [openDense, okDenseOpen] = avgCardRed(cap[1]);
        const auto [openPersist, okPersistOpen] = avgCardRed(cap[2]);
        if (!okDenseOpen || !okPersistOpen || !(openDense > 0.08f) || !(openPersist > 0.08f)) {
            return RHITestResult::fail(std::format("HWRT Radiosity open-view indirect too weak or non-finite: dense={:.4f} persistent={:.4f}",
                openDense, openPersist));
        }

        // Slide 2cm thin blocker right between emitter and receiver and converge 10 frames
        // (persistent cards decay at 0.8^N per frame when alpha=0.2 -> 0.8^10 ~ 0.107 << 0.25).
        if (!document.setObjectWorldMatrix(blocker, makeThinBlockerMatrix(0.0f))) {
            return RHITestResult::fail("Could not place thin blocker between emitter and receiver");
        }
        for (uint32_t f = 0; f < 10u; ++f) {
            if (auto err = runFrame("Blocked frame"); !err.empty()) { return RHITestResult::fail(err); }
        }
        const auto [blockedDense, okDenseBlocked] = avgCardRed(cap[1]);
        const auto [blockedPersist, okPersistBlocked] = avgCardRed(cap[2]);
        if (!okDenseBlocked || !okPersistBlocked ||
            !(blockedDense < openDense * 0.25f) || !(blockedPersist < openPersist * 0.25f)) {
            return RHITestResult::fail(std::format(
                "HWRT Radiosity thin blocker failed to occlude emitter: dense {:.4f}->{:.4f}, persistent {:.4f}->{:.4f}",
                openDense, blockedDense, openPersist, blockedPersist));
        }
        if (validation.failed()) {
            return RHITestResult::fail("Radiosity HWRT Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass(std::format(
            "Zero-GDF HWRT Radiosity verified: dense {:.4f} -> {:.4f}, persistent {:.4f} -> {:.4f} (2cm thin blocker).",
            openDense, blockedDense, openPersist, blockedPersist));
    }
};

METALLIC_REGISTER_RHI_TEST(LumenRadiosityHWRTTest);

class LumenHWRTPositionFetchParityTest final : public RHITest {
public:
    LumenHWRTPositionFetchParityTest()
    {
        name = "lumen_hwrt_position_fetch_parity";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        LumenHWRTProbeTestPass::ensureRegistered();

        bench::ValidationRecorder validation;
        auto device = bench::createTestDevice(context, {.applicationName = "Lumen HWRT position fetch parity test",
            .enableValidation = context.enableValidation, .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true, .enableRayTracingAccelerationStructure = true, .enableRayQuery = true,
            .enableClusterAccelerationStructure = true, .validationSink = validation.sink()});
        if (hasError(device, Error::Unsupported)) {
            return RHITestResult::skip("Lumen HWRT position fetch parity test requires ray query and CLAS support");
        }
        if (!device) { return RHITestResult::fail("Could not initialize Lumen HWRT position fetch parity device"); }
        auto& gpu = **device;
        if (!gpu.capabilities().shaderStorageImageExtendedFormats) {
            return RHITestResult::skip("Lumen HWRT position fetch parity test requires R16 depth storage formats");
        }
        if (!builtin_pass::lumenHardwareTraceSupportsPositionFetch(gpu)) {
            return RHITestResult::skip("GPU/driver does not support VK_KHR_ray_tracing_position_fetch");
        }

        const auto fixture = context.outputDirectory / "LumenHWRTPosFetchParity.gltf";
        std::error_code copyError;
        std::filesystem::copy_file(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/SingleBounce.gltf",
            fixture, std::filesystem::copy_options::overwrite_existing, copyError);
        if (copyError) { return RHITestResult::fail("Could not copy HWRT parity fixture: " + copyError.message()); }
        scene::SceneDocument document;
        if (!document.load(fixture)) { return RHITestResult::fail(document.lastLoadResult().error); }
        const auto receiver = document.objectForNode(0).entity();
        const auto emitter = document.objectForNode(1).entity();
        const auto blocker = document.objectForNode(2).entity();

        auto emitterMat = document.materials()[1];
        emitterMat.emissiveFactor = float3(6.0f, 2.0f, 1.0f);
        if (!document.setMaterialProperties(1, emitterMat)) {
            return RHITestResult::fail("Could not configure HWRT parity emitter material");
        }

        const WorldAABB rBounds = computeRenderNodeWorldBounds(document, 0);
        const float3 rCenter = rBounds.center();

        // Emitter: rotated 30 deg around Y + non-uniform scale (1.2, 0.8, 1.5), det = +1.44 > 0.
        constexpr float kThetaY = 0.52359878f;
        const float cy = std::cos(kThetaY);
        const float sy = std::sin(kThetaY);
        float4x4 emitterMatrix = float4x4::Identity();
        emitterMatrix.a[0] = 1.2f * cy;
        emitterMatrix.a[2] = -1.2f * sy;
        emitterMatrix.a[5] = 0.8f;
        emitterMatrix.a[8] = 1.5f * sy;
        emitterMatrix.a[10] = 1.5f * cy;
        emitterMatrix.a[12] = rCenter.x;
        emitterMatrix.a[13] = rCenter.y;
        emitterMatrix.a[14] = rBounds.max.z + 1.88f;
        if (!document.setObjectWorldMatrix(emitter, emitterMatrix)) {
            return RHITestResult::fail("Could not place rotated/scaled HWRT parity emitter");
        }
        const float3 emitterExpectedN{-sy, 0.0f, -cy};
        const float3 emitterFaceCenter{
            emitterMatrix.a[12] - 0.315f * emitterMatrix.a[8],
            emitterMatrix.a[13] - 0.315f * emitterMatrix.a[9],
            emitterMatrix.a[14] - 0.315f * emitterMatrix.a[10]};

        // Blocker: rotated 25 deg around X + negative-scale mirror + non-uniform scale (-1.0, 1.5, 0.5), det = -0.75 < 0.
        constexpr float kThetaX = 0.43633231f;
        const float cx = std::cos(kThetaX);
        const float sx = std::sin(kThetaX);
        float4x4 blockerMatrix = float4x4::Identity();
        blockerMatrix.a[0] = -1.0f;
        blockerMatrix.a[5] = 1.5f * cx;
        blockerMatrix.a[6] = 1.5f * sx;
        blockerMatrix.a[9] = -0.5f * sx;
        blockerMatrix.a[10] = 0.5f * cx;
        blockerMatrix.a[12] = rCenter.x - 2.5f;
        blockerMatrix.a[13] = rCenter.y;
        blockerMatrix.a[14] = rCenter.z;
        if (!document.setObjectWorldMatrix(blocker, blockerMatrix)) {
            return RHITestResult::fail("Could not place rotated+mirrored HWRT parity blocker");
        }
        const float3 blockerExpectedNZ{0.0f, -sx, cx};
        const float3 blockerFaceCenterZ{
            blockerMatrix.a[12] + 0.52f * blockerMatrix.a[8],
            blockerMatrix.a[13] + 0.52f * blockerMatrix.a[9],
            blockerMatrix.a[14] + 0.52f * blockerMatrix.a[10]};
        const float3 blockerExpectedNX{1.0f, 0.0f, 0.0f};
        const float3 blockerFaceCenterX{
            blockerMatrix.a[12] - 0.55f * blockerMatrix.a[0],
            blockerMatrix.a[13],
            blockerMatrix.a[14]};

        std::string log;
        std::vector<std::string> cardPaths;
        for (int32_t mesh = 0; mesh < 3; ++mesh) {
            const auto cards = context.outputDirectory / ("LumenHWRTPosFetchParity" + std::to_string(mesh) + ".meshcards");
            if (!writeAnalyticBoxCards(cards, document, mesh, log)) {
                return RHITestResult::fail(log);
            }
            cardPaths.push_back(cards.generic_string());
        }

        const auto makeRayJson = [](float3 o, float tMin, float3 d, float tMax, uint32_t avoidSelf, uint32_t sampleSC) {
            return RenderGraphProperties{
                {"o", {o.x, o.y, o.z, tMin}},
                {"d", {d.x, d.y, d.z, tMax}},
                {"opt", {avoidSelf, sampleSC, 0xffu, 0u}},
            };
        };
        const RenderGraphProperties raysJson = RenderGraphProperties::array({
            // 0: Unmirrored receiver +Z front hit (sunlit)
            makeRayJson({rCenter.x, rCenter.y, rBounds.max.z + 0.5f}, 0.0f, {0.0f, 0.0f, -1.0f}, 5.0f, 1u, 1u),
            // 1: Rotated (30 deg Y) + non-uniform scaled emitter -Z front hit (emissive)
            makeRayJson(
                {emitterFaceCenter.x + 0.45f * emitterExpectedN.x,
                 emitterFaceCenter.y + 0.45f * emitterExpectedN.y,
                 emitterFaceCenter.z + 0.45f * emitterExpectedN.z},
                0.0f, {-emitterExpectedN.x, -emitterExpectedN.y, -emitterExpectedN.z}, 5.0f, 1u, 1u),
            // 2: Rotated (25 deg X) + negative-scale mirrored blocker +Z front hit (det = -0.75 < 0)
            makeRayJson(
                {blockerFaceCenterZ.x + 0.45f * blockerExpectedNZ.x,
                 blockerFaceCenterZ.y + 0.45f * blockerExpectedNZ.y,
                 blockerFaceCenterZ.z + 0.45f * blockerExpectedNZ.z},
                0.0f, {-blockerExpectedNZ.x, -blockerExpectedNZ.y, -blockerExpectedNZ.z}, 5.0f, 1u, 1u),
            // 3: Negative-scale mirrored blocker X-flipped front hit (local -X -> world +X)
            makeRayJson(
                {blockerFaceCenterX.x + 0.45f, blockerFaceCenterX.y, blockerFaceCenterX.z},
                0.0f, {-1.0f, 0.0f, 0.0f}, 5.0f, 1u, 1u),
            // 4: Single-sided backface hit from inside receiver (dist > skipBackFaceHitDistance)
            makeRayJson(rCenter, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 1u, 1u),
            // 5: AvoidSelfIntersections ON (1.5 cm inside receiver +Z wall -> retraces to rotated emitter)
            makeRayJson({rCenter.x, rCenter.y, rBounds.max.z - 0.015f}, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 1u, 1u),
            // 6: AvoidSelfIntersections OFF (same ray -> stops at receiver backface, dark)
            makeRayJson({rCenter.x, rCenter.y, rBounds.max.z - 0.015f}, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 0u, 1u),
            // 7: Open sky miss
            makeRayJson({rCenter.x, rBounds.max.y + 1.0f, rCenter.z}, 0.0f, {0.0f, 1.0f, 0.0f}, 10.0f, 1u, 1u),
        });

        RenderGraph graph;
        if (!graph.addNode("SceneAccelerationStructurePass", "SceneAS", {{"AsyncComputePreferred", false},
                {"meshletNormalConeCull", false}}) ||
            !graph.addNode("LumenSurfaceCachePass", "SurfaceHWRT", {{"meshCardPaths", cardPaths},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"hardwareSunShadows", true}, {"hardwarePunctualShadows", true}, {"hardwareRectShadows", true},
                {"exportDirectIrradiance", true}, {"persistentCards", true}}) ||
            !graph.addNode("LumenHWRTProbeTestPass", "ProbeDecode", {{"shaderDir", context.outputDirectory.generic_string()},
                {"rays", raysJson}, {"usePositionFetch", false}}) ||
            !graph.addNode("LumenHWRTProbeTestPass", "ProbePosFetch", {{"shaderDir", context.outputDirectory.generic_string()},
                {"rays", raysJson}, {"usePositionFetch", true}}) ||
            !graph.addEdge("SceneAS.accelerationStructure", "SurfaceHWRT.accelerationStructure")) {
            return RHITestResult::fail("Could not build HWRT position fetch parity graph");
        }
        for (const char* pass : {"ProbeDecode", "ProbePosFetch"}) {
            if (!graph.addEdge("SceneAS.accelerationStructure", makeRenderGraphFieldName(pass, "accelerationStructure")) ||
                !graph.addEdge("SurfaceHWRT.cards", makeRenderGraphFieldName(pass, "cards")) ||
                !graph.addEdge("SurfaceHWRT.scene", makeRenderGraphFieldName(pass, "cardScene")) ||
                !graph.addEdge("SurfaceHWRT.depth", makeRenderGraphFieldName(pass, "cardDepth")) ||
                !graph.addEdge("SurfaceHWRT.lighting", makeRenderGraphFieldName(pass, "cardLighting")) ||
                !graph.markOutput(makeRenderGraphFieldName(pass, "probeResults"))) {
                return RHITestResult::fail("Could not wire HWRT position fetch parity probe inputs");
            }
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment env;
        env.source = environment::EnvironmentSource::HDRI;
        env.astronomy.mode = environment::AstronomyMode::Manual;
        env.moon.enabled = false;
        env.sun.enabled = true;
        env.sun.direction = {0.0f, -0.8f, -0.6f};
        env.sun.illuminance = 4.0f;
        if (!world.setWorldEnvironment(env) || !world.setLighting(scene::LightingSettings{})) {
            return RHITestResult::fail("Could not configure HWRT parity lighting");
        }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, 4.0f};
        camera.orthographic = true;
        camera.orthoHeight = 4.0f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Invalid HWRT parity camera");
        }

        CardUpdateInspector inspector;
        constexpr uint32_t kProbeWords = kHWRTProbeRayCount * sizeof(HWRTProbeOutput) / sizeof(uint32_t);
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "ProbeDecode"}, {"resources", debug::DebugValue::array({
                cardBufferCapture("ProbeDecode.probeResults", kProbeWords)})}},
            {{"pass", "ProbePosFetch"}, {"resources", debug::DebugValue::array({
                cardBufferCapture("ProbePosFetch.probeResults", kProbeWords)})}},
        })}}}};

        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        if (!executor.compile(gpu, graph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("HWRT position fetch parity compile: " + log);
        }
        const RenderGraphSubmitDesc submit{.graphicsQueue = gpu.getQueue(QueueType::Graphics), .recordingWorkerLimit = 1};
        if (const auto r = executor.execute(submit); !r) {
            return RHITestResult::fail("HWRT position fetch parity execute: " + std::string(resultToString(r)));
        }
        if (!executor.waitForSubmittedWork()) {
            return RHITestResult::fail("HWRT position fetch parity wait failed");
        }
        inspector.runtime.poll();
        if (inspector.response.value("status", "") != "ok") {
            return RHITestResult::fail("HWRT position fetch parity readback: " + inspector.response.dump());
        }
        const auto& jobs = inspector.response.at("result").at("jobs");
        if (jobs.size() != 2u) {
            return RHITestResult::fail("HWRT position fetch parity expected 2 readback jobs");
        }

        std::array<HWRTProbeOutput, kHWRTProbeRayCount> decodeOut{};
        std::array<HWRTProbeOutput, kHWRTProbeRayCount> posFetchOut{};
        const auto readOutput = [&](size_t jobIndex, std::array<HWRTProbeOutput, kHWRTProbeRayCount>& dst) -> bool {
            const auto cap = inspector.runtime.core().completedCapture(jobs.at(jobIndex).at("job").get<std::string>());
            if (!cap || cap->artifacts.empty() || cap->artifacts[0].bytes.size() != sizeof(dst)) { return false; }
            std::memcpy(dst.data(), cap->artifacts[0].bytes.data(), sizeof(dst));
            return true;
        };
        if (!readOutput(0u, decodeOut) || !readOutput(1u, posFetchOut)) {
            return RHITestResult::fail("HWRT position fetch parity readback size mismatch");
        }

        float maxNormalDelta = 0.0f;
        float maxHitTDelta = 0.0f;
        float maxRadianceDelta = 0.0f;
        for (size_t i = 0; i < kHWRTProbeRayCount; ++i) {
            const auto& dec = decodeOut[i];
            const auto& pf = posFetchOut[i];
            if (dec.flagsAndIds != pf.flagsAndIds) {
                return RHITestResult::fail(std::format(
                    "Ray {} flags/ids mismatch: decode=(0x{:x},{},{},{}) posFetch=(0x{:x},{},{},{})",
                    i, dec.flagsAndIds[0], dec.flagsAndIds[1], dec.flagsAndIds[2], dec.flagsAndIds[3],
                    pf.flagsAndIds[0], pf.flagsAndIds[1], pf.flagsAndIds[2], pf.flagsAndIds[3]));
            }
            for (size_t c = 0; c < 3; ++c) {
                if (!std::isfinite(dec.normalAndHitT[c]) || !std::isfinite(pf.normalAndHitT[c]) ||
                    !std::isfinite(dec.radianceAndPad[c]) || !std::isfinite(pf.radianceAndPad[c]) ||
                    !std::isfinite(dec.hitPosAndPad[c]) || !std::isfinite(pf.hitPosAndPad[c])) {
                    return RHITestResult::fail(std::format("Ray {} produced non-finite output", i));
                }
                const float nDelta = std::abs(pf.normalAndHitT[c] - dec.normalAndHitT[c]);
                const float pDelta = std::abs(pf.hitPosAndPad[c] - dec.hitPosAndPad[c]);
                const float rDelta = std::abs(pf.radianceAndPad[c] - dec.radianceAndPad[c]);
                maxNormalDelta = std::max(maxNormalDelta, nDelta);
                maxRadianceDelta = std::max(maxRadianceDelta, rDelta);
                if (nDelta >= 1e-4f || pDelta >= 1e-4f || rDelta >= 1e-3f) {
                    return RHITestResult::fail(std::format(
                        "Ray {} parity exceeded tolerance: nDelta={:.6f} pDelta={:.6f} rDelta={:.6f} "
                        "decN=({:.5f},{:.5f},{:.5f}) pfN=({:.5f},{:.5f},{:.5f})",
                        i, nDelta, pDelta, rDelta,
                        dec.normalAndHitT[0], dec.normalAndHitT[1], dec.normalAndHitT[2],
                        pf.normalAndHitT[0], pf.normalAndHitT[1], pf.normalAndHitT[2]));
                }
            }
            const float tDelta = std::abs(pf.normalAndHitT[3] - dec.normalAndHitT[3]);
            maxHitTDelta = std::max(maxHitTDelta, tDelta);
            if (!std::isfinite(dec.normalAndHitT[3]) || !std::isfinite(pf.normalAndHitT[3]) || tDelta >= 1e-4f) {
                return RHITestResult::fail(std::format(
                    "Ray {} hitT parity mismatch: decode={:.6f} posFetch={:.6f}",
                    i, dec.normalAndHitT[3], pf.normalAndHitT[3]));
            }
        }

        const auto nearNormal = [](const std::array<float, 4>& n, float3 expected) {
            return std::abs(n[0] - expected.x) < 1e-3f &&
                std::abs(n[1] - expected.y) < 1e-3f &&
                std::abs(n[2] - expected.z) < 1e-3f;
        };
        const auto checkBit = [](const HWRTProbeOutput& o, uint32_t bit) { return (o.flagsAndIds[0] & bit) != 0u; };
        constexpr uint32_t kHit = 1u, kFront = 2u, kValidSC = 8u, kVisBlocked = 32u;

        // Ground-truth checks on posFetch results so neither path can degenerately match a fallback.
        if (!checkBit(posFetchOut[0], kHit) || !checkBit(posFetchOut[0], kFront) || !checkBit(posFetchOut[0], kValidSC) ||
            posFetchOut[0].flagsAndIds[1] != uint32_t(receiver) ||
            !nearNormal(posFetchOut[0].normalAndHitT, {0.0f, 0.0f, 1.0f}) || !(posFetchOut[0].radianceAndPad[0] > 0.1f)) {
            return RHITestResult::fail("Ray 0 unmirrored receiver ground-truth failed");
        }
        if (!checkBit(posFetchOut[1], kHit) || !checkBit(posFetchOut[1], kFront) || !checkBit(posFetchOut[1], kValidSC) ||
            posFetchOut[1].flagsAndIds[1] != uint32_t(emitter) ||
            !nearNormal(posFetchOut[1].normalAndHitT, emitterExpectedN) || !(posFetchOut[1].radianceAndPad[0] > 1.0f)) {
            return RHITestResult::fail(std::format(
                "Ray 1 rotated+scaled emitter ground-truth failed: obj={} n=({:.4f},{:.4f},{:.4f}) expected=({:.4f},{:.4f},{:.4f}) rad={:.4f}",
                posFetchOut[1].flagsAndIds[1],
                posFetchOut[1].normalAndHitT[0], posFetchOut[1].normalAndHitT[1], posFetchOut[1].normalAndHitT[2],
                emitterExpectedN.x, emitterExpectedN.y, emitterExpectedN.z, posFetchOut[1].radianceAndPad[0]));
        }
        if (!checkBit(posFetchOut[2], kHit) || !checkBit(posFetchOut[2], kFront) ||
            posFetchOut[2].flagsAndIds[1] != uint32_t(blocker) ||
            !nearNormal(posFetchOut[2].normalAndHitT, blockerExpectedNZ)) {
            return RHITestResult::fail(std::format(
                "Ray 2 rotated+mirrored blocker (+Z) ground-truth failed: obj={} n=({:.4f},{:.4f},{:.4f}) expected=({:.4f},{:.4f},{:.4f})",
                posFetchOut[2].flagsAndIds[1],
                posFetchOut[2].normalAndHitT[0], posFetchOut[2].normalAndHitT[1], posFetchOut[2].normalAndHitT[2],
                blockerExpectedNZ.x, blockerExpectedNZ.y, blockerExpectedNZ.z));
        }
        if (!checkBit(posFetchOut[3], kHit) || !checkBit(posFetchOut[3], kFront) ||
            posFetchOut[3].flagsAndIds[1] != uint32_t(blocker) ||
            !nearNormal(posFetchOut[3].normalAndHitT, blockerExpectedNX)) {
            return RHITestResult::fail(std::format(
                "Ray 3 mirrored blocker (+X) ground-truth failed: obj={} n=({:.4f},{:.4f},{:.4f})",
                posFetchOut[3].flagsAndIds[1],
                posFetchOut[3].normalAndHitT[0], posFetchOut[3].normalAndHitT[1], posFetchOut[3].normalAndHitT[2]));
        }
        if (!checkBit(posFetchOut[4], kHit) || checkBit(posFetchOut[4], kFront) || checkBit(posFetchOut[4], kValidSC) ||
            posFetchOut[4].flagsAndIds[1] != uint32_t(receiver) ||
            posFetchOut[4].radianceAndPad[0] != 0.0f || !nearNormal(posFetchOut[4].normalAndHitT, {0.0f, 0.0f, 1.0f})) {
            return RHITestResult::fail("Ray 4 receiver backface dark hit ground-truth failed");
        }
        if (!checkBit(posFetchOut[5], kHit) || !checkBit(posFetchOut[5], kFront) || !checkBit(posFetchOut[5], kValidSC) ||
            posFetchOut[5].flagsAndIds[1] != uint32_t(emitter) ||
            !nearNormal(posFetchOut[5].normalAndHitT, emitterExpectedN) || !(posFetchOut[5].radianceAndPad[0] > 1.0f)) {
            return RHITestResult::fail("Ray 5 AvoidSelfIntersections retrace ground-truth failed");
        }
        if (!checkBit(posFetchOut[6], kHit) || checkBit(posFetchOut[6], kFront) || checkBit(posFetchOut[6], kValidSC) ||
            posFetchOut[6].flagsAndIds[1] != uint32_t(receiver) || !(posFetchOut[6].normalAndHitT[3] < 0.03f) ||
            posFetchOut[6].radianceAndPad[0] != 0.0f) {
            return RHITestResult::fail("Ray 6 un-retraced backface control ground-truth failed");
        }
        if (checkBit(posFetchOut[7], kHit) || checkBit(posFetchOut[7], kVisBlocked) ||
            std::abs(posFetchOut[7].normalAndHitT[3] - 10.0f) > 1e-3f) {
            return RHITestResult::fail("Ray 7 sky miss ground-truth failed");
        }

        if (validation.failed()) {
            return RHITestResult::fail("HWRT position fetch parity Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass(std::format(
            "HWRT position fetch parity verified across unmirrored, rotated+scaled, and det<0 mirrored geometry "
            "(maxNormalDelta={:.6f}, maxHitTDelta={:.6f}, maxRadianceDelta={:.6f}, 0 VUIDs).",
            maxNormalDelta, maxHitTDelta, maxRadianceDelta));
    }
};

METALLIC_REGISTER_RHI_TEST(LumenHWRTPositionFetchParityTest);

class LumenHWRTAlphaMaskAndHitLightingTest final : public RHITest {
public:
    LumenHWRTAlphaMaskAndHitLightingTest()
    {
        name = "lumen_hwrt_alpha_mask_and_hit_lighting_lite";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        LumenHWRTProbeTestPass::ensureRegistered();

        bench::ValidationRecorder validation;
        auto device = bench::createTestDevice(context, {.applicationName = "Lumen HWRT Phase 3 alpha-mask and hit-lighting test",
            .enableValidation = context.enableValidation, .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true, .enableRayTracingAccelerationStructure = true, .enableRayQuery = true,
            .enableClusterAccelerationStructure = true, .validationSink = validation.sink()});
        if (hasError(device, Error::Unsupported)) {
            return RHITestResult::skip("Lumen HWRT Phase 3 test requires ray query and CLAS support");
        }
        if (!device) { return RHITestResult::fail("Could not initialize Lumen HWRT Phase 3 device"); }
        auto& gpu = **device;
        if (!gpu.capabilities().shaderStorageImageExtendedFormats) {
            return RHITestResult::skip("Lumen HWRT Phase 3 test requires R16 depth storage formats");
        }

        const auto fixtureDir = context.outputDirectory / "LumenHWRTPhase3";
        std::error_code fsError;
        std::filesystem::create_directories(fixtureDir, fsError);
        if (fsError) { return RHITestResult::fail("Failed to create Phase 3 fixture directory: " + fsError.message()); }

        // Texture 0: cutout.png (left half u<0.5 transparent alpha=0, right half u>=0.5 solid green alpha=255).
        // Texture 1: stripe.png (left half u<0.5 bright red, right half u>=0.5 bright blue).
        constexpr int kTexEdge = 32;
        std::vector<uint8_t> cutoutRgba(size_t(kTexEdge) * kTexEdge * 4u);
        std::vector<uint8_t> stripeRgba(size_t(kTexEdge) * kTexEdge * 4u);
        for (int y = 0; y < kTexEdge; ++y) {
            for (int x = 0; x < kTexEdge; ++x) {
                const size_t base = size_t((y * kTexEdge + x) * 4);
                const bool rightHalf = x >= (kTexEdge / 2);
                cutoutRgba[base + 0] = rightHalf ? 30u : 20u;
                cutoutRgba[base + 1] = rightHalf ? 180u : 20u;
                cutoutRgba[base + 2] = rightHalf ? 40u : 20u;
                cutoutRgba[base + 3] = rightHalf ? 255u : 0u;

                stripeRgba[base + 0] = rightHalf ? 25u : 255u;
                stripeRgba[base + 1] = 25u;
                stripeRgba[base + 2] = rightHalf ? 255u : 25u;
                stripeRgba[base + 3] = 255u;
            }
        }
        const auto cutoutPath = fixtureDir / "cutout.png";
        const auto stripePath = fixtureDir / "stripe.png";
        if (stbi_write_png(cutoutPath.string().c_str(), kTexEdge, kTexEdge, 4, cutoutRgba.data(), kTexEdge * 4) == 0 ||
            stbi_write_png(stripePath.string().c_str(), kTexEdge, kTexEdge, 4, stripeRgba.data(), kTexEdge * 4) == 0) {
            return RHITestResult::fail("Failed to write Phase 3 PNG textures");
        }

        struct MeshBlob {
            std::vector<float> pos;
            std::vector<float> nrm;
            std::vector<float> uv;
            std::vector<uint16_t> idx;
            std::array<float, 3> minB{};
            std::array<float, 3> maxB{};
        };
        const auto appendFace = [](MeshBlob& m,
            std::array<float, 3> p0, std::array<float, 3> p1, std::array<float, 3> p2, std::array<float, 3> p3,
            std::array<float, 3> n) {
            const uint16_t base = static_cast<uint16_t>(m.pos.size() / 3u);
            const std::array<std::array<float, 3>, 4> pts{p0, p1, p2, p3};
            constexpr std::array<std::array<float, 2>, 4> uvs{{{0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}}};
            for (size_t i = 0; i < 4; ++i) {
                m.pos.insert(m.pos.end(), pts[i].begin(), pts[i].end());
                m.nrm.insert(m.nrm.end(), n.begin(), n.end());
                m.uv.insert(m.uv.end(), uvs[i].begin(), uvs[i].end());
            }
            const std::array<uint16_t, 6> tri{
                base, uint16_t(base + 1u), uint16_t(base + 2u),
                base, uint16_t(base + 2u), uint16_t(base + 3u)};
            m.idx.insert(m.idx.end(), tri.begin(), tri.end());
        };
        const auto makeVerticalQuadNegZ = [&](float xMin, float xMax, float yMin, float yMax, float z) {
            MeshBlob m;
            // Outward normal (0, 0, -1); u increases along +X from xMin (0) to xMax (1).
            appendFace(m, {xMin, yMin, z}, {xMin, yMax, z}, {xMax, yMax, z}, {xMax, yMin, z}, {0.0f, 0.0f, -1.0f});
            m.minB = {xMin, yMin, z};
            m.maxB = {xMax, yMax, z};
            return m;
        };
        const auto makeBox = [&](float xMin, float xMax, float yMin, float yMax, float zMin, float zMax) {
            MeshBlob m;
            // -Z front face (u increases with +X)
            appendFace(m, {xMin, yMin, zMin}, {xMin, yMax, zMin}, {xMax, yMax, zMin}, {xMax, yMin, zMin}, {0.0f, 0.0f, -1.0f});
            // +Z back face
            appendFace(m, {xMin, yMin, zMax}, {xMax, yMin, zMax}, {xMax, yMax, zMax}, {xMin, yMax, zMax}, {0.0f, 0.0f, 1.0f});
            // -X face
            appendFace(m, {xMin, yMin, zMin}, {xMin, yMin, zMax}, {xMin, yMax, zMax}, {xMin, yMax, zMin}, {-1.0f, 0.0f, 0.0f});
            // +X face
            appendFace(m, {xMax, yMin, zMin}, {xMax, yMax, zMin}, {xMax, yMax, zMax}, {xMax, yMin, zMax}, {1.0f, 0.0f, 0.0f});
            // -Y face
            appendFace(m, {xMin, yMin, zMin}, {xMax, yMin, zMin}, {xMax, yMin, zMax}, {xMin, yMin, zMax}, {0.0f, -1.0f, 0.0f});
            // +Y face
            appendFace(m, {xMin, yMax, zMin}, {xMin, yMax, zMax}, {xMax, yMax, zMax}, {xMax, yMax, zMin}, {0.0f, 1.0f, 0.0f});
            m.minB = {xMin, yMin, zMin};
            m.maxB = {xMax, yMax, zMax};
            return m;
        };

        // 7 meshes:
        // 0: CutoutScreen (MASK quad, z=0, x in [-1, 1], left transparent hole, right solid green) - unbaked
        // 1: BackdropEmitter (emissive box behind cutout, z in [1.4, 1.8], x in [-1, 1]) - BAKED (.meshcards)
        // 2: UnbakedEmissive (green emissive quad, z=0, x in [2, 4]) - UNBAKED
        // 3: UnbakedUnlit (KHR_materials_unlit blue quad, z=0, x in [5, 7]) - UNBAKED
        // 4: SunlitTextured (red/blue striped box, z in [0, 0.2], x in [-4, -2]) - BAKED (.meshcards)
        // 5: UnbakedSunlit (matte white quad, z=0, x in [-7, -5]) - UNBAKED
        // 6: SunBlocker (opaque quad casting sun shadow onto left half of UnbakedSunlit, z=-0.6, x in [-7, -6]) - UNBAKED
        const std::array<MeshBlob, 7> meshes{
            makeVerticalQuadNegZ(-1.0f, 1.0f, -1.0f, 1.0f, 0.0f),
            makeBox(-1.0f, 1.0f, -1.0f, 1.0f, 1.4f, 1.8f),
            makeVerticalQuadNegZ(2.0f, 4.0f, -1.0f, 1.0f, 0.0f),
            makeVerticalQuadNegZ(5.0f, 7.0f, -1.0f, 1.0f, 0.0f),
            makeBox(-4.0f, -2.0f, -1.0f, 1.0f, 0.0f, 0.2f),
            makeVerticalQuadNegZ(-7.0f, -5.0f, -1.0f, 1.0f, 0.0f),
            makeVerticalQuadNegZ(-7.0f, -6.0f, -1.0f, 1.0f, -0.6f),
        };

        std::vector<uint8_t> binBytes;
        const auto appendBytes = [&](const void* data, size_t bytes) -> size_t {
            while ((binBytes.size() & 3u) != 0u) { binBytes.push_back(0u); }
            const size_t offset = binBytes.size();
            const auto* ptr = static_cast<const uint8_t*>(data);
            binBytes.insert(binBytes.end(), ptr, ptr + bytes);
            return offset;
        };

        RenderGraphProperties gltf = RenderGraphProperties::object();
        gltf["asset"] = {{"version", "2.0"}};
        gltf["extensionsUsed"] = RenderGraphProperties::array({"KHR_materials_emissive_strength", "KHR_materials_unlit"});
        gltf["scene"] = 0;
        gltf["scenes"] = RenderGraphProperties::array({RenderGraphProperties{{"nodes", {0, 1, 2, 3, 4, 5, 6}}}});
        gltf["nodes"] = RenderGraphProperties::array({
            RenderGraphProperties{{"name", "CutoutScreen"}, {"mesh", 0}},
            RenderGraphProperties{{"name", "BackdropEmitter"}, {"mesh", 1}},
            RenderGraphProperties{{"name", "UnbakedEmissive"}, {"mesh", 2}},
            RenderGraphProperties{{"name", "UnbakedUnlit"}, {"mesh", 3}},
            RenderGraphProperties{{"name", "SunlitTextured"}, {"mesh", 4}},
            RenderGraphProperties{{"name", "UnbakedSunlit"}, {"mesh", 5}},
            RenderGraphProperties{{"name", "SunBlocker"}, {"mesh", 6}},
        });
        gltf["bufferViews"] = RenderGraphProperties::array();
        gltf["accessors"] = RenderGraphProperties::array();
        gltf["meshes"] = RenderGraphProperties::array();

        for (size_t i = 0; i < meshes.size(); ++i) {
            const auto& m = meshes[i];
            const uint32_t bvBase = static_cast<uint32_t>(i * 4u);
            const size_t posBytes = m.pos.size() * sizeof(float);
            const size_t nrmBytes = m.nrm.size() * sizeof(float);
            const size_t uvBytes = m.uv.size() * sizeof(float);
            const size_t idxBytes = m.idx.size() * sizeof(uint16_t);
            const size_t posOff = appendBytes(m.pos.data(), posBytes);
            const size_t nrmOff = appendBytes(m.nrm.data(), nrmBytes);
            const size_t uvOff = appendBytes(m.uv.data(), uvBytes);
            const size_t idxOff = appendBytes(m.idx.data(), idxBytes);
            const uint32_t vertCount = static_cast<uint32_t>(m.pos.size() / 3u);

            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", posOff}, {"byteLength", posBytes}});
            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", nrmOff}, {"byteLength", nrmBytes}});
            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", uvOff}, {"byteLength", uvBytes}});
            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", idxOff}, {"byteLength", idxBytes}});

            gltf["accessors"].push_back({{"bufferView", bvBase + 0u}, {"componentType", 5126}, {"count", vertCount},
                {"type", "VEC3"}, {"min", {m.minB[0], m.minB[1], m.minB[2]}}, {"max", {m.maxB[0], m.maxB[1], m.maxB[2]}}});
            gltf["accessors"].push_back({{"bufferView", bvBase + 1u}, {"componentType", 5126}, {"count", vertCount}, {"type", "VEC3"}});
            gltf["accessors"].push_back({{"bufferView", bvBase + 2u}, {"componentType", 5126}, {"count", vertCount}, {"type", "VEC2"}});
            gltf["accessors"].push_back({{"bufferView", bvBase + 3u}, {"componentType", 5123}, {"count", m.idx.size()}, {"type", "SCALAR"}});

            gltf["meshes"].push_back({{"primitives", RenderGraphProperties::array({RenderGraphProperties{
                {"attributes", {{"POSITION", bvBase + 0u}, {"NORMAL", bvBase + 1u}, {"TEXCOORD_0", bvBase + 2u}}},
                {"indices", bvBase + 3u},
                {"material", i},
            }})}});
        }

        const auto binPath = fixtureDir / "Scene.bin";
        {
            std::ofstream binOut(binPath, std::ios::binary | std::ios::trunc);
            binOut.write(reinterpret_cast<const char*>(binBytes.data()), static_cast<std::streamsize>(binBytes.size()));
            if (!binOut) { return RHITestResult::fail("Failed to write Phase 3 Scene.bin"); }
        }
        gltf["buffers"] = RenderGraphProperties::array({
            RenderGraphProperties{{"uri", "Scene.bin"}, {"byteLength", binBytes.size()}},
        });
        gltf["images"] = RenderGraphProperties::array({
            RenderGraphProperties{{"uri", "cutout.png"}},
            RenderGraphProperties{{"uri", "stripe.png"}},
        });
        gltf["samplers"] = RenderGraphProperties::array({
            RenderGraphProperties{{"magFilter", 9729}, {"minFilter", 9729}, {"wrapS", 10497}, {"wrapT", 10497}},
        });
        gltf["textures"] = RenderGraphProperties::array({
            RenderGraphProperties{{"sampler", 0}, {"source", 0}},
            RenderGraphProperties{{"sampler", 0}, {"source", 1}},
        });
        gltf["materials"] = RenderGraphProperties::array({
            // 0: CutoutScreen (MASK)
            RenderGraphProperties{
                {"name", "CutoutMask"},
                {"alphaMode", "MASK"},
                {"alphaCutoff", 0.5},
                {"doubleSided", true},
                {"pbrMetallicRoughness", {{"baseColorFactor", {1.0, 1.0, 1.0, 1.0}}, {"baseColorTexture", {{"index", 0}}},
                    {"metallicFactor", 0.0}, {"roughnessFactor", 0.9}}},
            },
            // 1: BackdropEmitter (warm emissive, baked)
            RenderGraphProperties{
                {"name", "BackdropEmitter"},
                {"emissiveFactor", {1.0, 0.4, 0.1}},
                {"extensions", {{"KHR_materials_emissive_strength", {{"emissiveStrength", 8.0}}}}},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.0, 0.0, 0.0, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}},
            },
            // 2: UnbakedEmissive (green emissive, no .meshcards; pure Rec.709 green -> ACEScg G/R ~ 2.67)
            RenderGraphProperties{
                {"name", "UnbakedEmissive"},
                {"doubleSided", true},
                {"emissiveFactor", {0.0, 1.0, 0.0}},
                {"extensions", {{"KHR_materials_emissive_strength", {{"emissiveStrength", 6.0}}}}},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.0, 0.0, 0.0, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}},
            },
            // 3: UnbakedUnlit (KHR_materials_unlit blue, no .meshcards; ACEScg B ~ 0.84, B/R ~ 6.7)
            RenderGraphProperties{
                {"name", "UnbakedUnlit"},
                {"doubleSided", true},
                {"extensions", {{"KHR_materials_unlit", RenderGraphProperties::object()}}},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.05, 0.15, 0.95, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}},
            },
            // 4: SunlitTextured (red/blue stripe, baked)
            RenderGraphProperties{
                {"name", "SunlitTextured"},
                {"pbrMetallicRoughness", {{"baseColorFactor", {1.0, 1.0, 1.0, 1.0}}, {"baseColorTexture", {{"index", 1}}},
                    {"metallicFactor", 0.0}, {"roughnessFactor", 0.9}}},
            },
            // 5: UnbakedSunlit (matte white, no .meshcards)
            RenderGraphProperties{
                {"name", "UnbakedSunlit"},
                {"doubleSided", true},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.9, 0.85, 0.8, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.9}}},
            },
            // 6: SunBlocker (dark opaque shadow caster)
            RenderGraphProperties{
                {"name", "SunBlocker"},
                {"doubleSided", true},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.05, 0.05, 0.05, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.9}}},
            },
        });

        const auto gltfPath = fixtureDir / "Scene.gltf";
        {
            std::ofstream gltfOut(gltfPath, std::ios::trunc);
            gltfOut << gltf.dump(2) << '\n';
            if (!gltfOut) { return RHITestResult::fail("Failed to write Phase 3 Scene.gltf"); }
        }

        scene::SceneDocument document;
        if (!document.load(gltfPath)) {
            return RHITestResult::fail("Failed to load Phase 3 fixture: " + document.lastLoadResult().error);
        }
        const auto cutoutObj = document.objectForNode(0).entity();
        const auto backdropObj = document.objectForNode(1).entity();
        const auto unbakedEmissiveObj = document.objectForNode(2).entity();
        const auto unbakedUnlitObj = document.objectForNode(3).entity();
        const auto sunlitTexturedObj = document.objectForNode(4).entity();
        const auto unbakedSunlitObj = document.objectForNode(5).entity();

        // Bake .meshcards ONLY for BackdropEmitter (1) and SunlitTextured (4); leave 0, 2, 3, 5, 6 unbaked!
        std::string log;
        std::vector<std::string> cardPaths;
        for (int32_t mesh : {1, 4}) {
            const auto cards = fixtureDir / ("Phase3Mesh" + std::to_string(mesh) + ".meshcards");
            if (!writeAnalyticBoxCards(cards, document, mesh, log)) {
                return RHITestResult::fail("Phase 3 writeAnalyticBoxCards: " + log);
            }
            cardPaths.push_back(cards.generic_string());
        }

        // Verify contract check: LumenRadiosityPass must reject hardwareAlphaTest=true when hardwareRayTracing=false.
        {
            RenderGraph invalidGraph;
            RenderWorld tmpWorld;
            tmpWorld.setScene(&document);
            RenderView tmpView;
            ViewCamera tmpCam;
            tmpCam.eye = {0.0f, 0.0f, -4.0f};
            (void)tmpView.setCamera(tmpCam);
            (void)tmpView.setRenderResolution(kAtlasEdge, kAtlasEdge);
            if (!invalidGraph.addNode("LumenRadiosityPass", "InvalidRad", {{"atlasSize", kAtlasEdge},
                    {"tileResolution", kTileEdge}, {"hardwareRayTracing", false}, {"hardwareAlphaTest", true}}) ||
                !invalidGraph.markOutput("InvalidRad.lighting")) {
                return RHITestResult::fail("Could not construct invalid Radiosity contract test graph");
            }
            RenderGraphExecutor invalidExec;
            invalidExec.bindRenderWorld(&tmpWorld);
            invalidExec.bindRenderView(&tmpView);
            std::string rejectLog;
            if (invalidExec.compile(gpu, invalidGraph, kAtlasEdge, kAtlasEdge, {}, rejectLog)) {
                return RHITestResult::fail("LumenRadiosityPass accepted hardwareAlphaTest=true without hardwareRayTracing=true");
            }
        }

        const auto makeRayJson = [](float3 o, float tMin, float3 d, float tMax,
            uint32_t avoidSelf, uint32_t sampleSC, uint32_t forceHitLighting = 0u) {
            return RenderGraphProperties{
                {"o", {o.x, o.y, o.z, tMin}},
                {"d", {d.x, d.y, d.z, tMax}},
                {"opt", {avoidSelf, sampleSC, 0xffu, forceHitLighting}},
            };
        };
        const RenderGraphProperties raysJson = RenderGraphProperties::array({
            // 0: Cutout transparent hole (x=-0.5, u=0.25, alpha=0) -> passes through to BackdropEmitter (z=1.4)
            makeRayJson({-0.5f, 0.0f, -0.5f}, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 1u, 1u, 0u),
            // 1: Short visibility ray through transparent hole (tMax=0.8 stops before BackdropEmitter)
            makeRayJson({-0.5f, 0.0f, -0.5f}, 0.0f, {0.0f, 0.0f, 1.0f}, 0.8f, 1u, 1u, 0u),
            // 2: Cutout solid green half (x=+0.5, u=0.75, alpha=1) -> blocks both trace and visibility rays
            makeRayJson({0.5f, 0.0f, -0.5f}, 0.0f, {0.0f, 0.0f, 1.0f}, 0.8f, 1u, 1u, 0u),
            // 3: Unbaked green emissive (x=3.0, no .meshcards) -> Hit-Lighting Lite fallback
            makeRayJson({3.0f, 0.0f, -0.5f}, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 1u, 1u, 0u),
            // 4: Unbaked KHR_materials_unlit blue (x=6.0, no .meshcards) -> exact unlit color (no sun multiply)
            makeRayJson({6.0f, 0.0f, -0.5f}, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 1u, 1u, 0u),
            // 5: Baked SunlitTextured red stripe (x=-3.5, u=0.25) with forceHitLighting=1 -> direct textured Hit-Lighting Lite
            makeRayJson({-3.5f, 0.0f, -0.5f}, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 1u, 1u, 1u),
            // 6: Unbaked sunlit diffuse right half (x=-5.5, clear to sun) -> bright sunlit Hit-Lighting Lite
            makeRayJson({-5.5f, 0.0f, -0.3f}, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 1u, 1u, 0u),
            // 7: Unbaked sunlit diffuse left half (x=-6.5, shadowed by SunBlocker at z=-0.6) -> dark Hit-Lighting Lite
            makeRayJson({-6.5f, 0.0f, -0.3f}, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 1u, 1u, 0u),
        });

        RenderGraph graph;
        if (!graph.addNode("SceneAccelerationStructurePass", "SceneAS", {{"AsyncComputePreferred", false},
                {"meshletNormalConeCull", false}}) ||
            !graph.addNode("LumenSurfaceCachePass", "SurfaceHWRT", {{"meshCardPaths", cardPaths},
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"shadowedLighting", true},
                {"hardwareSunShadows", true}, {"hardwarePunctualShadows", true}, {"hardwareRectShadows", true},
                {"exportDirectIrradiance", true}, {"persistentCards", true}}) ||
            !graph.addNode("LumenRadiosityPass", "RadiosityAlpha", {{"atlasSize", kAtlasEdge},
                {"tileResolution", kTileEdge}, {"persistentCards", true}, {"maxCardsPerFrame", 12u},
                {"hardwareRayTracing", true}, {"hardwareAlphaTest", true}}) ||
            !graph.addNode("LumenHWRTProbeTestPass", "ProbeBaseline", {{"shaderDir", fixtureDir.generic_string()},
                {"rays", raysJson}, {"hardwareAlphaTest", false}, {"hitLighting", false}}) ||
            !graph.addNode("LumenHWRTProbeTestPass", "ProbePhase3", {{"shaderDir", fixtureDir.generic_string()},
                {"rays", raysJson}, {"hardwareAlphaTest", true}, {"hitLighting", true}}) ||
            !graph.addEdge("SceneAS.accelerationStructure", "SurfaceHWRT.accelerationStructure") ||
            !graph.addEdge("SceneAS.accelerationStructure", "RadiosityAlpha.accelerationStructure") ||
            !graph.addEdge("SurfaceHWRT.cards", "RadiosityAlpha.cards") ||
            !graph.addEdge("SurfaceHWRT.scene", "RadiosityAlpha.cardScene") ||
            !graph.addEdge("SurfaceHWRT.depth", "RadiosityAlpha.cardDepth") ||
            !graph.addEdge("SurfaceHWRT.lighting", "RadiosityAlpha.cardLighting") ||
            !graph.addEdge("SurfaceHWRT.normal", "RadiosityAlpha.cardNormal") ||
            !graph.addEdge("SurfaceHWRT.albedo", "RadiosityAlpha.cardAlbedo") ||
            !graph.addEdge("SurfaceHWRT.emissive", "RadiosityAlpha.cardEmissive") ||
            !graph.addEdge("SurfaceHWRT.directIrradiance", "RadiosityAlpha.cardDirectLighting") ||
            !graph.addEdge("SurfaceHWRT.cardUpdates", "RadiosityAlpha.cardUpdates") ||
            !graph.markOutput("RadiosityAlpha.lighting")) {
            return RHITestResult::fail("Could not build HWRT Phase 3 test graph");
        }
        for (const char* pass : {"ProbeBaseline", "ProbePhase3"}) {
            if (!graph.addEdge("SceneAS.accelerationStructure", makeRenderGraphFieldName(pass, "accelerationStructure")) ||
                !graph.addEdge("SurfaceHWRT.cards", makeRenderGraphFieldName(pass, "cards")) ||
                !graph.addEdge("SurfaceHWRT.scene", makeRenderGraphFieldName(pass, "cardScene")) ||
                !graph.addEdge("SurfaceHWRT.depth", makeRenderGraphFieldName(pass, "cardDepth")) ||
                !graph.addEdge("SurfaceHWRT.lighting", makeRenderGraphFieldName(pass, "cardLighting")) ||
                !graph.markOutput(makeRenderGraphFieldName(pass, "probeResults"))) {
                return RHITestResult::fail("Could not wire HWRT Phase 3 probe inputs");
            }
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment env;
        env.source = environment::EnvironmentSource::HDRI;
        env.astronomy.mode = environment::AstronomyMode::Manual;
        env.moon.enabled = false;
        env.sun.enabled = true;
        // Sunlight travels along +Z (toSun = (0, 0, -1)) illuminating all -Z-facing quads perpendicularly.
        env.sun.direction = {0.0f, 0.0f, 1.0f};
        env.sun.illuminance = 6.0f;
        if (!world.setWorldEnvironment(env) || !world.setLighting(scene::LightingSettings{})) {
            return RHITestResult::fail("Could not configure HWRT Phase 3 lighting");
        }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.0f, -6.0f};
        camera.center = {0.0f, 0.0f, 0.0f};
        camera.orthographic = true;
        camera.orthoHeight = 6.0f;
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Invalid HWRT Phase 3 camera");
        }

        HistoryResourceManager history;
        if (!history.initialize(gpu)) { return RHITestResult::fail("Could not initialize Phase 3 history"); }
        CardUpdateInspector inspector;
        constexpr uint32_t kProbeWords = kHWRTProbeRayCount * sizeof(HWRTProbeOutput) / sizeof(uint32_t);
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "ProbeBaseline"}, {"resources", debug::DebugValue::array({
                cardBufferCapture("ProbeBaseline.probeResults", kProbeWords)})}},
            {{"pass", "ProbePhase3"}, {"resources", debug::DebugValue::array({
                cardBufferCapture("ProbePhase3.probeResults", kProbeWords)})}},
        })}}}};

        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        if (!executor.compile(gpu, graph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("HWRT Phase 3 compile: " + log);
        }
        const RenderGraphSubmitDesc submit{.graphicsQueue = gpu.getQueue(QueueType::Graphics),
            .historyResources = &history, .recordingWorkerLimit = 1};
        if (const auto r = executor.execute(submit); !r) {
            return RHITestResult::fail("HWRT Phase 3 execute: " + std::string(resultToString(r)));
        }
        if (!executor.waitForSubmittedWork()) {
            return RHITestResult::fail("HWRT Phase 3 wait failed");
        }
        inspector.runtime.poll();
        if (inspector.response.value("status", "") != "ok") {
            return RHITestResult::fail("HWRT Phase 3 readback: " + inspector.response.dump());
        }
        const auto& jobs = inspector.response.at("result").at("jobs");
        if (jobs.size() != 2u) {
            return RHITestResult::fail("HWRT Phase 3 expected 2 readback jobs");
        }

        std::array<HWRTProbeOutput, kHWRTProbeRayCount> baseOut{};
        std::array<HWRTProbeOutput, kHWRTProbeRayCount> p3Out{};
        const auto readOut = [&](size_t idx, std::array<HWRTProbeOutput, kHWRTProbeRayCount>& dst) -> bool {
            const auto cap = inspector.runtime.core().completedCapture(jobs.at(idx).at("job").get<std::string>());
            if (!cap || cap->artifacts.empty() || cap->artifacts[0].bytes.size() != sizeof(dst)) { return false; }
            std::memcpy(dst.data(), cap->artifacts[0].bytes.data(), sizeof(dst));
            return true;
        };
        if (!readOut(0u, baseOut) || !readOut(1u, p3Out)) {
            return RHITestResult::fail("HWRT Phase 3 probe readback size mismatch");
        }

        for (size_t i = 0; i < kHWRTProbeRayCount; ++i) {
            for (size_t c = 0; c < 4; ++c) {
                if (!std::isfinite(baseOut[i].normalAndHitT[c]) || !std::isfinite(p3Out[i].normalAndHitT[c]) ||
                    !std::isfinite(baseOut[i].radianceAndPad[c]) || !std::isfinite(p3Out[i].radianceAndPad[c])) {
                    return RHITestResult::fail(std::format("Ray {} produced non-finite output", i));
                }
            }
        }

        const auto checkBit = [](const HWRTProbeOutput& o, uint32_t bit) { return (o.flagsAndIds[0] & bit) != 0u; };
        constexpr uint32_t kHit = 1u, kValidSC = 8u, kVisBlocked = 32u, kHitLight = 64u;

        // Ray 0: Alpha-mask cutout hole passes through CutoutScreen to baked BackdropEmitter (vs baseline stopped on cutout).
        if (!checkBit(baseOut[0], kHit) || baseOut[0].flagsAndIds[1] != uint32_t(cutoutObj) ||
            !checkBit(p3Out[0], kHit) || !checkBit(p3Out[0], kValidSC) || checkBit(p3Out[0], kHitLight) ||
            p3Out[0].flagsAndIds[1] != uint32_t(backdropObj) || !(p3Out[0].radianceAndPad[0] > 2.0f)) {
            return RHITestResult::fail(std::format(
                "Ray 0 alpha-mask cutout pass-through failed: base(flags=0x{:x} obj={} t={:.3f}) p3(flags=0x{:x} obj={} t={:.3f} rad={:.3f})",
                baseOut[0].flagsAndIds[0], baseOut[0].flagsAndIds[1], baseOut[0].normalAndHitT[3],
                p3Out[0].flagsAndIds[0], p3Out[0].flagsAndIds[1], p3Out[0].normalAndHitT[3], p3Out[0].radianceAndPad[0]));
        }
        // Ray 1: Visibility ray through cutout hole is CLEAR under Tier B alpha-mask (vs blocked on baseline).
        if (!checkBit(baseOut[1], kVisBlocked) || checkBit(p3Out[1], kHit) || checkBit(p3Out[1], kVisBlocked)) {
            return RHITestResult::fail(std::format(
                "Ray 1 alpha-mask visibility pass-through failed: baseFlags=0x{:x} p3Flags=0x{:x}",
                baseOut[1].flagsAndIds[0], p3Out[1].flagsAndIds[0]));
        }
        // Ray 2: Solid cutout texel (u=0.75, alpha=1) still blocks both trace & visibility rays.
        if (!checkBit(p3Out[2], kHit) || !checkBit(p3Out[2], kVisBlocked) ||
            p3Out[2].flagsAndIds[1] != uint32_t(cutoutObj) || std::abs(p3Out[2].normalAndHitT[3] - 0.5f) > 0.05f) {
            return RHITestResult::fail(std::format(
                "Ray 2 solid cutout hit failed: flags=0x{:x} obj={} t={:.3f}",
                p3Out[2].flagsAndIds[0], p3Out[2].flagsAndIds[1], p3Out[2].normalAndHitT[3]));
        }
        // Ray 3: Unbaked green emissive (no .meshcards) is black on baseline, bright green via Hit-Lighting Lite.
        if (checkBit(baseOut[3], kValidSC) || checkBit(baseOut[3], kHitLight) || baseOut[3].radianceAndPad[1] > 1e-4f ||
            !checkBit(p3Out[3], kHit) || checkBit(p3Out[3], kValidSC) || !checkBit(p3Out[3], kHitLight) ||
            p3Out[3].flagsAndIds[1] != uint32_t(unbakedEmissiveObj) ||
            !(p3Out[3].radianceAndPad[1] > 3.0f) || !(p3Out[3].radianceAndPad[1] > p3Out[3].radianceAndPad[0] * 2.0f)) {
            return RHITestResult::fail(std::format(
                "Ray 3 unbaked emissive Hit-Lighting Lite failed: baseRad=({:.3f},{:.3f},{:.3f}) p3(flags=0x{:x} rad=({:.3f},{:.3f},{:.3f}))",
                baseOut[3].radianceAndPad[0], baseOut[3].radianceAndPad[1], baseOut[3].radianceAndPad[2],
                p3Out[3].flagsAndIds[0], p3Out[3].radianceAndPad[0], p3Out[3].radianceAndPad[1], p3Out[3].radianceAndPad[2]));
        }
        // Ray 4: Unbaked KHR_materials_unlit blue -> exact unlit radiance (not amplified by 6.0 sun).
        if (baseOut[4].radianceAndPad[2] > 1e-4f ||
            !checkBit(p3Out[4], kHit) || !checkBit(p3Out[4], kHitLight) ||
            p3Out[4].flagsAndIds[1] != uint32_t(unbakedUnlitObj) ||
            !(p3Out[4].radianceAndPad[2] > 0.65f) || !(p3Out[4].radianceAndPad[2] < 1.15f) ||
            !(p3Out[4].radianceAndPad[2] > p3Out[4].radianceAndPad[0] * 2.5f)) {
            return RHITestResult::fail(std::format(
                "Ray 4 unbaked KHR_materials_unlit failed: p3(flags=0x{:x} rad=({:.3f},{:.3f},{:.3f}))",
                p3Out[4].flagsAndIds[0], p3Out[4].radianceAndPad[0], p3Out[4].radianceAndPad[1], p3Out[4].radianceAndPad[2]));
        }
        // Ray 5: forceHitLighting=1 on baked SunlitTextured red stripe -> Hit-Lighting Lite evaluates crisp textured red.
        if (!checkBit(baseOut[5], kValidSC) || checkBit(baseOut[5], kHitLight) ||
            !checkBit(p3Out[5], kHit) || checkBit(p3Out[5], kValidSC) || !checkBit(p3Out[5], kHitLight) ||
            p3Out[5].flagsAndIds[1] != uint32_t(sunlitTexturedObj) ||
            !(p3Out[5].radianceAndPad[0] > 0.8f) || !(p3Out[5].radianceAndPad[0] > p3Out[5].radianceAndPad[2] * 4.0f)) {
            return RHITestResult::fail(std::format(
                "Ray 5 forceHitLighting textured red stripe failed: baseFlags=0x{:x} p3(flags=0x{:x} rad=({:.3f},{:.3f},{:.3f}))",
                baseOut[5].flagsAndIds[0], p3Out[5].flagsAndIds[0],
                p3Out[5].radianceAndPad[0], p3Out[5].radianceAndPad[1], p3Out[5].radianceAndPad[2]));
        }
        // Ray 6 vs Ray 7: Unbaked sunlit diffuse bright on clear half, shadowed behind SunBlocker on occluded half.
        if (baseOut[6].radianceAndPad[0] > 1e-4f ||
            !checkBit(p3Out[6], kHit) || !checkBit(p3Out[6], kHitLight) ||
            p3Out[6].flagsAndIds[1] != uint32_t(unbakedSunlitObj) || !(p3Out[6].radianceAndPad[0] > 0.8f)) {
            return RHITestResult::fail(std::format(
                "Ray 6 unbaked sunlit Hit-Lighting Lite failed: p3(flags=0x{:x} rad=({:.3f},{:.3f},{:.3f}))",
                p3Out[6].flagsAndIds[0], p3Out[6].radianceAndPad[0], p3Out[6].radianceAndPad[1], p3Out[6].radianceAndPad[2]));
        }
        if (!checkBit(p3Out[7], kHit) || !checkBit(p3Out[7], kHitLight) ||
            p3Out[7].flagsAndIds[1] != uint32_t(unbakedSunlitObj) || !(p3Out[7].radianceAndPad[0] < 0.05f)) {
            return RHITestResult::fail(std::format(
                "Ray 7 unbaked sun-shadowed Hit-Lighting Lite failed: p3(flags=0x{:x} rad=({:.3f},{:.3f},{:.3f}))",
                p3Out[7].flagsAndIds[0], p3Out[7].radianceAndPad[0], p3Out[7].radianceAndPad[1], p3Out[7].radianceAndPad[2]));
        }

        if (validation.failed()) {
            return RHITestResult::fail("HWRT Phase 3 Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass(std::format(
            "HWRT Phase 3 verified (Tier B alpha-mask pass-through/block in trace & visibility + Radiosity alpha-test; "
            "Tier 2 Hit-Lighting Lite unbaked emissive={:.2f}, unlit={:.2f}, forceHitLighting red={:.2f}, sunlit={:.2f} vs shadow={:.3f}, 0 VUIDs).",
            p3Out[3].radianceAndPad[1], p3Out[4].radianceAndPad[2], p3Out[5].radianceAndPad[0],
            p3Out[6].radianceAndPad[0], p3Out[7].radianceAndPad[0]));
    }
};

METALLIC_REGISTER_RHI_TEST(LumenHWRTAlphaMaskAndHitLightingTest);

// G-6 Cross-Vendor Pure-Khronos Standard Triangle BLAS HWRT Lumen test:
// Runs on a VkDevice with enableClusterAccelerationStructure = FALSE (emulating AMD/Intel/non-CLAS GPUs),
// proving ZERO SPV_NV_cluster_acceleration_structure usage across SceneAccelerationStructurePass(triangles),
// LumenSurfaceCachePass, LumenRadiosityPass, LumenRadianceCachePass, LumenReSTIRGatherPass, LumenReflectionPass,
// and LumenHWRTProbeTestPass (both position_fetch=1 and position_fetch=0 vertex-buffer fallback parity,
// det<0 mirrored normals, Tier B cutout alpha-mask, Tier 2 unbaked emissive Hit-Lighting Lite, bIsMoving 0->1->0).
class LumenHWRTStandardTriangleBLASCrossVendorTest final : public RHITest {
public:
    LumenHWRTStandardTriangleBLASCrossVendorTest()
    {
        name = "lumen_hwrt_standard_triangle_blas_cross_vendor";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        LumenHWRTProbeTestPass::ensureRegistered();

        bench::ValidationRecorder validation;
        auto device = bench::createTestDevice(context, {
            .applicationName = "Lumen HWRT G-6 Standard Triangles cross-vendor test",
            .enableValidation = context.enableValidation,
            .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true,
            .enableShaderObject = true,
            .enableMeshShader = true,
            .enableTaskShader = true,
            .enableTaskShaderSubgroupBallot = true,
            .enableGeometryShader = true,
            .enableSubgroupSizeControl = true,
            .enableComputeFullSubgroups = true,
            .preferredTaskSubgroupSize = 32,
            .enableRayTracingAccelerationStructure = true,
            .enableRayQuery = true,
            .enableClusterAccelerationStructure = false,
            .validationSink = validation.sink(),
        });
        if (hasError(device, Error::Unsupported)) {
            return RHITestResult::skip("Cross-vendor HWRT Lumen test requires VK_KHR_ray_query and VK_KHR_acceleration_structure");
        }
        if (!device) { return RHITestResult::fail("Could not initialize non-CLAS cross-vendor ray-query device"); }
        auto& gpu = **device;
        if (!gpu.capabilities().shaderStorageImageExtendedFormats) {
            return RHITestResult::skip("Cross-vendor HWRT Lumen test requires R16 depth storage formats");
        }
        if (gpu.capabilities().clusterAccelerationStructure) {
            return RHITestResult::fail("Cross-vendor test device unexpectedly enabled clusterAccelerationStructure");
        }

        // Verify capability & backend resolution contract on a non-CLAS VkDevice.
        {
            std::string capLog;
            if (!builtin_pass::validateLumenHardwareTraceCapabilities(
                    &gpu, capLog, builtin_pass::LumenHardwareTraceGeometryBackend::Auto)) {
                return RHITestResult::fail("Auto HWRT backend unexpectedly rejected on non-CLAS device: " + capLog);
            }
            if (builtin_pass::resolveLumenHardwareTraceBackend(
                    gpu, builtin_pass::LumenHardwareTraceGeometryBackend::Auto) !=
                builtin_pass::LumenHardwareTraceGeometryBackend::StandardTriangles) {
                return RHITestResult::fail("Auto HWRT backend did not resolve to StandardTriangles on non-CLAS device");
            }
            if (builtin_pass::validateLumenHardwareTraceCapabilities(
                    &gpu, capLog, builtin_pass::LumenHardwareTraceGeometryBackend::ClusterAS)) {
                return RHITestResult::fail("Explicit 'clas' backend unexpectedly accepted on non-CLAS device");
            }
            if (builtin_pass::lumenHardwareTraceShaderUsesClusterAS(
                    gpu, builtin_pass::LumenHardwareTraceGeometryBackend::Auto, true, true, true)) {
                return RHITestResult::fail("Shader requested ClusterAS capability on non-CLAS device");
            }
        }

        const auto fixtureDir = context.outputDirectory / "LumenHWRTStandardTrianglesG6";
        std::error_code fsError;
        std::filesystem::create_directories(fixtureDir, fsError);
        if (fsError) { return RHITestResult::fail("Failed to create G-6 fixture directory: " + fsError.message()); }

        // 32x32 split cutout PNG: u < 0.5 transparent (alpha=0), u >= 0.5 solid green (alpha=255).
        constexpr int kTexEdge = 32;
        std::vector<uint8_t> cutoutRgba(size_t(kTexEdge) * kTexEdge * 4u);
        for (int y = 0; y < kTexEdge; ++y) {
            for (int x = 0; x < kTexEdge; ++x) {
                const size_t base = size_t((y * kTexEdge + x) * 4);
                const bool rightHalf = x >= (kTexEdge / 2);
                cutoutRgba[base + 0] = rightHalf ? 30u : 20u;
                cutoutRgba[base + 1] = rightHalf ? 180u : 20u;
                cutoutRgba[base + 2] = rightHalf ? 40u : 20u;
                cutoutRgba[base + 3] = rightHalf ? 255u : 0u;
            }
        }
        const auto cutoutPath = fixtureDir / "cutout.png";
        if (stbi_write_png(cutoutPath.string().c_str(), kTexEdge, kTexEdge, 4, cutoutRgba.data(), kTexEdge * 4) == 0) {
            return RHITestResult::fail("Failed to write G-6 cutout.png");
        }

        struct MeshBlob {
            std::vector<float> pos;
            std::vector<float> nrm;
            std::vector<float> uv;
            std::vector<uint16_t> idx;
            std::array<float, 3> minB{};
            std::array<float, 3> maxB{};
        };
        const auto appendFace = [](MeshBlob& m,
            std::array<float, 3> p0, std::array<float, 3> p1, std::array<float, 3> p2, std::array<float, 3> p3,
            std::array<float, 3> n) {
            const uint16_t base = static_cast<uint16_t>(m.pos.size() / 3u);
            const std::array<std::array<float, 3>, 4> pts{p0, p1, p2, p3};
            constexpr std::array<std::array<float, 2>, 4> uvs{{{0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}}};
            for (size_t i = 0; i < 4; ++i) {
                m.pos.insert(m.pos.end(), pts[i].begin(), pts[i].end());
                m.nrm.insert(m.nrm.end(), n.begin(), n.end());
                m.uv.insert(m.uv.end(), uvs[i].begin(), uvs[i].end());
            }
            const std::array<uint16_t, 6> tri{
                base, uint16_t(base + 1u), uint16_t(base + 2u),
                base, uint16_t(base + 2u), uint16_t(base + 3u)};
            m.idx.insert(m.idx.end(), tri.begin(), tri.end());
        };
        const auto makeVerticalQuadNegZ = [&](float xMin, float xMax, float yMin, float yMax, float z) {
            MeshBlob m;
            // Outward normal (0, 0, -1); u increases along +X from xMin (0) to xMax (1).
            appendFace(m, {xMin, yMin, z}, {xMin, yMax, z}, {xMax, yMax, z}, {xMax, yMin, z}, {0.0f, 0.0f, -1.0f});
            m.minB = {xMin, yMin, z};
            m.maxB = {xMax, yMax, z};
            return m;
        };
        const auto makeHorizontalQuadUp = [&](float xMin, float xMax, float zMin, float zMax, float y) {
            MeshBlob m;
            // Outward normal (0, 1, 0).
            appendFace(m, {xMin, y, zMin}, {xMin, y, zMax}, {xMax, y, zMax}, {xMax, y, zMin}, {0.0f, 1.0f, 0.0f});
            m.minB = {xMin, y, zMin};
            m.maxB = {xMax, y, zMax};
            return m;
        };
        const auto makeBox = [&](float xMin, float xMax, float yMin, float yMax, float zMin, float zMax) {
            MeshBlob m;
            appendFace(m, {xMin, yMin, zMin}, {xMin, yMax, zMin}, {xMax, yMax, zMin}, {xMax, yMin, zMin}, {0.0f, 0.0f, -1.0f});
            appendFace(m, {xMin, yMin, zMax}, {xMax, yMin, zMax}, {xMax, yMax, zMax}, {xMin, yMax, zMax}, {0.0f, 0.0f, 1.0f});
            appendFace(m, {xMin, yMin, zMin}, {xMin, yMin, zMax}, {xMin, yMax, zMax}, {xMin, yMax, zMin}, {-1.0f, 0.0f, 0.0f});
            appendFace(m, {xMax, yMin, zMin}, {xMax, yMax, zMin}, {xMax, yMax, zMax}, {xMax, yMin, zMax}, {1.0f, 0.0f, 0.0f});
            appendFace(m, {xMin, yMin, zMin}, {xMax, yMin, zMin}, {xMax, yMin, zMax}, {xMin, yMin, zMax}, {0.0f, -1.0f, 0.0f});
            appendFace(m, {xMin, yMax, zMin}, {xMin, yMax, zMax}, {xMax, yMax, zMax}, {xMax, yMax, zMin}, {0.0f, 1.0f, 0.0f});
            m.minB = {xMin, yMin, zMin};
            m.maxB = {xMax, yMax, zMax};
            return m;
        };

        // 6 meshes:
        // 0: ReceiverFloor (baked neutral diffuse box, top at y=-1.0)
        // 1: MirrorStrip (unbaked smooth metallic mirror at y=-0.99, roughness=0.04 < 0.2)
        // 2: CutoutScreen (unbaked MASK quad at z=0.0, x in [-1, 1], left transparent hole, right solid green)
        // 3: BackdropEmitter (baked warm emissive box behind cutout, z in [1.4, 1.8])
        // 4: UnbakedEmissive (unbaked pure green emissive quad at z=0.0, x in [1.8, 3.8], zero .meshcards!)
        // 5: MirroredCube (baked unit box [-0.5, 0.5]^3 transformed with det<0 negative scale + Y rotation)
        const std::array<MeshBlob, 6> meshes{
            makeBox(-3.5f, 3.5f, -1.2f, -1.0f, -3.5f, 3.5f),
            makeHorizontalQuadUp(-1.0f, 3.2f, -2.0f, -0.1f, -0.99f),
            makeVerticalQuadNegZ(-1.0f, 1.0f, -0.8f, 1.2f, 0.0f),
            makeBox(-1.0f, 1.0f, -0.8f, 1.2f, 1.4f, 1.8f),
            makeVerticalQuadNegZ(1.8f, 3.8f, -0.8f, 1.2f, 0.0f),
            makeBox(-0.5f, 0.5f, -0.5f, 0.5f, -0.5f, 0.5f),
        };

        std::vector<uint8_t> binBytes;
        const auto appendBytes = [&](const void* data, size_t bytes) -> size_t {
            while ((binBytes.size() & 3u) != 0u) { binBytes.push_back(0u); }
            const size_t offset = binBytes.size();
            const auto* ptr = static_cast<const uint8_t*>(data);
            binBytes.insert(binBytes.end(), ptr, ptr + bytes);
            return offset;
        };

        RenderGraphProperties gltf = RenderGraphProperties::object();
        gltf["asset"] = {{"version", "2.0"}};
        gltf["extensionsUsed"] = RenderGraphProperties::array({"KHR_materials_emissive_strength"});
        gltf["scene"] = 0;
        gltf["scenes"] = RenderGraphProperties::array({RenderGraphProperties{{"nodes", {0, 1, 2, 3, 4, 5}}}});
        gltf["nodes"] = RenderGraphProperties::array({
            RenderGraphProperties{{"name", "ReceiverFloor"}, {"mesh", 0}},
            RenderGraphProperties{{"name", "MirrorStrip"}, {"mesh", 1}},
            RenderGraphProperties{{"name", "CutoutScreen"}, {"mesh", 2}},
            RenderGraphProperties{{"name", "BackdropEmitter"}, {"mesh", 3}},
            RenderGraphProperties{{"name", "UnbakedEmissive"}, {"mesh", 4}},
            RenderGraphProperties{{"name", "MirroredCube"}, {"mesh", 5}},
        });
        gltf["bufferViews"] = RenderGraphProperties::array();
        gltf["accessors"] = RenderGraphProperties::array();
        gltf["meshes"] = RenderGraphProperties::array();

        for (size_t i = 0; i < meshes.size(); ++i) {
            const auto& m = meshes[i];
            const uint32_t bvBase = static_cast<uint32_t>(i * 4u);
            const size_t posBytes = m.pos.size() * sizeof(float);
            const size_t nrmBytes = m.nrm.size() * sizeof(float);
            const size_t uvBytes = m.uv.size() * sizeof(float);
            const size_t idxBytes = m.idx.size() * sizeof(uint16_t);
            const size_t posOff = appendBytes(m.pos.data(), posBytes);
            const size_t nrmOff = appendBytes(m.nrm.data(), nrmBytes);
            const size_t uvOff = appendBytes(m.uv.data(), uvBytes);
            const size_t idxOff = appendBytes(m.idx.data(), idxBytes);
            const uint32_t vertCount = static_cast<uint32_t>(m.pos.size() / 3u);

            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", posOff}, {"byteLength", posBytes}});
            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", nrmOff}, {"byteLength", nrmBytes}});
            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", uvOff}, {"byteLength", uvBytes}});
            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", idxOff}, {"byteLength", idxBytes}});

            gltf["accessors"].push_back({{"bufferView", bvBase + 0u}, {"componentType", 5126}, {"count", vertCount},
                {"type", "VEC3"}, {"min", {m.minB[0], m.minB[1], m.minB[2]}}, {"max", {m.maxB[0], m.maxB[1], m.maxB[2]}}});
            gltf["accessors"].push_back({{"bufferView", bvBase + 1u}, {"componentType", 5126}, {"count", vertCount}, {"type", "VEC3"}});
            gltf["accessors"].push_back({{"bufferView", bvBase + 2u}, {"componentType", 5126}, {"count", vertCount}, {"type", "VEC2"}});
            gltf["accessors"].push_back({{"bufferView", bvBase + 3u}, {"componentType", 5123}, {"count", m.idx.size()}, {"type", "SCALAR"}});

            gltf["meshes"].push_back({{"primitives", RenderGraphProperties::array({RenderGraphProperties{
                {"attributes", {{"POSITION", bvBase + 0u}, {"NORMAL", bvBase + 1u}, {"TEXCOORD_0", bvBase + 2u}}},
                {"indices", bvBase + 3u},
                {"material", i},
            }})}});
        }

        const auto binPath = fixtureDir / "Scene.bin";
        {
            std::ofstream binOut(binPath, std::ios::binary | std::ios::trunc);
            binOut.write(reinterpret_cast<const char*>(binBytes.data()), static_cast<std::streamsize>(binBytes.size()));
            if (!binOut) { return RHITestResult::fail("Failed to write G-6 Scene.bin"); }
        }
        gltf["buffers"] = RenderGraphProperties::array({
            RenderGraphProperties{{"uri", "Scene.bin"}, {"byteLength", binBytes.size()}},
        });
        gltf["images"] = RenderGraphProperties::array({RenderGraphProperties{{"uri", "cutout.png"}}});
        gltf["samplers"] = RenderGraphProperties::array({
            RenderGraphProperties{{"magFilter", 9729}, {"minFilter", 9729}, {"wrapS", 10497}, {"wrapT", 10497}},
        });
        gltf["textures"] = RenderGraphProperties::array({RenderGraphProperties{{"sampler", 0}, {"source", 0}}});
        gltf["materials"] = RenderGraphProperties::array({
            // 0: ReceiverFloor
            RenderGraphProperties{
                {"name", "ReceiverFloor"},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.85, 0.85, 0.85, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.9}}},
            },
            // 1: MirrorStrip
            RenderGraphProperties{
                {"name", "MirrorStrip"},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.95, 0.95, 0.95, 1.0}}, {"metallicFactor", 1.0}, {"roughnessFactor", 0.04}}},
            },
            // 2: CutoutScreen (MASK)
            RenderGraphProperties{
                {"name", "CutoutMask"},
                {"alphaMode", "MASK"},
                {"alphaCutoff", 0.5},
                {"doubleSided", true},
                {"pbrMetallicRoughness", {{"baseColorFactor", {1.0, 1.0, 1.0, 1.0}}, {"baseColorTexture", {{"index", 0}}},
                    {"metallicFactor", 0.0}, {"roughnessFactor", 0.9}}},
            },
            // 3: BackdropEmitter (warm emissive, baked)
            RenderGraphProperties{
                {"name", "BackdropEmitter"},
                {"emissiveFactor", {1.0, 0.4, 0.1}},
                {"extensions", {{"KHR_materials_emissive_strength", {{"emissiveStrength", 8.0}}}}},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.0, 0.0, 0.0, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}},
            },
            // 4: UnbakedEmissive (pure green emissive, unbaked -> Hit-Lighting Lite fallback)
            RenderGraphProperties{
                {"name", "UnbakedEmissive"},
                {"doubleSided", true},
                {"emissiveFactor", {0.0, 1.0, 0.0}},
                {"extensions", {{"KHR_materials_emissive_strength", {{"emissiveStrength", 6.0}}}}},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.0, 0.0, 0.0, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}},
            },
            // 5: MirroredCube (matte gray, baked)
            RenderGraphProperties{
                {"name", "MirroredCube"},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.65, 0.65, 0.65, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.8}}},
            },
        });

        const auto gltfPath = fixtureDir / "Scene.gltf";
        {
            std::ofstream gltfOut(gltfPath, std::ios::trunc);
            gltfOut << gltf.dump(2) << '\n';
            if (!gltfOut) { return RHITestResult::fail("Failed to write G-6 Scene.gltf"); }
        }

        scene::SceneDocument document;
        if (!document.load(gltfPath)) {
            return RHITestResult::fail("Failed to load G-6 fixture: " + document.lastLoadResult().error);
        }
        const auto floorObj = document.objectForNode(0).entity();
        const auto cutoutObj = document.objectForNode(2).entity();
        const auto backdropObj = document.objectForNode(3).entity();
        const auto unbakedEmissiveObj = document.objectForNode(4).entity();
        const auto mirroredObj = document.objectForNode(5).entity();

        // Negative-scale mirror + Y-rotation (det = -1.2 * 0.9 * 0.8 = -0.864 < 0).
        constexpr float kMirroredYawRad = 25.0f * (3.14159265359f / 180.0f);
        const float cosA = std::cos(kMirroredYawRad);
        const float sinA = std::sin(kMirroredYawRad);
        const auto makeMirroredCubeMatrix = [&](float xOffset) {
            float4x4 m = float4x4::Identity();
            // Column 0 = R_y(yaw) * (-1.2, 0, 0)
            m.a[0] = -1.2f * cosA;
            m.a[1] = 0.0f;
            m.a[2] = 1.2f * sinA;
            // Column 1 = R_y(yaw) * (0, 0.9, 0)
            m.a[4] = 0.0f;
            m.a[5] = 0.9f;
            m.a[6] = 0.0f;
            // Column 2 = R_y(yaw) * (0, 0, 0.8)
            m.a[8] = 0.8f * sinA;
            m.a[9] = 0.0f;
            m.a[10] = 0.8f * cosA;
            // Translation
            m.a[12] = -2.5f + xOffset;
            m.a[13] = 0.2f;
            m.a[14] = 0.4f;
            return m;
        };
        if (!document.setObjectWorldMatrix(mirroredObj, makeMirroredCubeMatrix(0.0f))) {
            return RHITestResult::fail("Failed to set MirroredCube transform");
        }
        const float3 mirroredExpectedN{-sinA, 0.0f, -cosA};

        // Bake .meshcards for ReceiverFloor (0), BackdropEmitter (3), and MirroredCube (5); leave 1, 2, 4 unbaked.
        std::string log;
        std::vector<std::string> cardPaths;
        for (int32_t mesh : {0, 3, 5}) {
            const auto cards = fixtureDir / ("G6Mesh" + std::to_string(mesh) + ".meshcards");
            if (!writeAnalyticBoxCards(cards, document, mesh, log)) {
                return RHITestResult::fail("G-6 writeAnalyticBoxCards: " + log);
            }
            cardPaths.push_back(cards.generic_string());
        }

        // Verify explicit 'clas' backend is rejected at pass compile() on this non-CLAS device.
        {
            RenderGraph rejectGraph;
            RenderWorld tmpWorld;
            tmpWorld.setScene(&document);
            RenderView tmpView;
            ViewCamera tmpCam;
            tmpCam.eye = {0.0f, 0.5f, -3.5f};
            (void)tmpView.setCamera(tmpCam);
            (void)tmpView.setRenderResolution(kAtlasEdge, kAtlasEdge);
            if (!rejectGraph.addNode("LumenRadiosityPass", "RejectClasRad", {{"atlasSize", kAtlasEdge},
                    {"tileResolution", kTileEdge}, {"hardwareRayTracing", true}, {"hardwareRayTracingBackend", "clas"}}) ||
                !rejectGraph.markOutput("RejectClasRad.lighting")) {
                return RHITestResult::fail("Could not build reject-clas contract test graph");
            }
            RenderGraphExecutor rejectExec;
            rejectExec.bindRenderWorld(&tmpWorld);
            rejectExec.bindRenderView(&tmpView);
            std::string rejectLog;
            if (rejectExec.compile(gpu, rejectGraph, kAtlasEdge, kAtlasEdge, {}, rejectLog)) {
                return RHITestResult::fail("LumenRadiosityPass accepted hardwareRayTracingBackend='clas' on non-CLAS device");
            }
        }

        const auto makeRayJson = [](float3 o, float tMin, float3 d, float tMax,
            uint32_t avoidSelf, uint32_t sampleSC, uint32_t forceHitLighting = 0u) {
            return RenderGraphProperties{
                {"o", {o.x, o.y, o.z, tMin}},
                {"d", {d.x, d.y, d.z, tMax}},
                {"opt", {avoidSelf, sampleSC, 0xffu, forceHitLighting}},
            };
        };
        const RenderGraphProperties raysJson = RenderGraphProperties::array({
            // 0: Cutout transparent hole (x=-0.5, u=0.25) -> passes through to baked BackdropEmitter (z=1.4)
            makeRayJson({-0.5f, 0.2f, -0.5f}, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 1u, 1u, 0u),
            // 1: Short visibility ray through cutout hole (tMax=0.8 stops before BackdropEmitter)
            makeRayJson({-0.5f, 0.2f, -0.5f}, 0.0f, {0.0f, 0.0f, 1.0f}, 0.8f, 1u, 1u, 0u),
            // 2: Cutout solid green half (x=+0.5, u=0.75) -> blocks both trace and visibility
            makeRayJson({0.5f, 0.2f, -0.5f}, 0.0f, {0.0f, 0.0f, 1.0f}, 0.8f, 1u, 1u, 0u),
            // 3: Unbaked green emissive (x=2.8, zero .meshcards) -> Hit-Lighting Lite fallback
            makeRayJson({2.8f, 0.2f, -0.5f}, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 1u, 1u, 0u),
            // 4: Negative-scale mirrored+rotated MirroredCube (-Z local face -> world normal (-sin25, 0, -cos25))
            makeRayJson({-2.5f, 0.2f, -1.5f}, 0.0f, {0.0f, 0.0f, 1.0f}, 5.0f, 1u, 1u, 0u),
            // 5: Single-sided backface hit inside BackdropEmitter (dist 0.15 > 0.05 -> dark hit)
            makeRayJson({0.0f, 0.2f, 1.55f}, 0.0f, {0.0f, 0.0f, -1.0f}, 5.0f, 1u, 1u, 0u),
            // 6: Unmirrored ReceiverFloor +Y front hit (baked SurfaceCache)
            makeRayJson({-0.5f, -0.4f, -2.5f}, 0.0f, {0.0f, -1.0f, 0.0f}, 5.0f, 1u, 1u, 0u),
            // 7: Open sky miss + clear visibility
            makeRayJson({0.0f, 2.0f, -2.0f}, 0.0f, {0.0f, 1.0f, 0.0f}, 10.0f, 1u, 1u, 0u),
        });

        constexpr uint32_t kWrcProbeRes = 8u;
        constexpr uint32_t kWrcAtlasProbesPerAxis = 16u;
        constexpr uint32_t kWrcAtlasEdge = (kWrcProbeRes + 2u) * kWrcAtlasProbesPerAxis;
        const bool supportsPosFetch = builtin_pass::lumenHardwareTraceSupportsPositionFetch(gpu);

        RenderGraph graph;
        if (!graph.addNode("VisibilityBufferPass", "VBuffer", {{"visualization", "none"}, {"enableClusterRtx", false}}) ||
            !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {
                {"materialBinning", false}, {"outputLinear", true},
                {"exportLumenReceivers", true}, {"exportLumenSpecular", true}}) ||
            !graph.addNode("SceneAccelerationStructurePass", "SceneAS", {
                {"AsyncComputePreferred", false}, {"accelerationStructureBackend", "triangles"}}) ||
            !graph.addNode("LumenSurfaceCachePass", "SurfaceHWRT", {
                {"meshCardPaths", cardPaths}, {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge},
                {"shadowedLighting", true}, {"hardwareSunShadows", true},
                {"hardwarePunctualShadows", true}, {"hardwareRectShadows", true},
                {"exportDirectIrradiance", true}, {"persistentCards", true}}) ||
            !graph.addNode("LumenRadiosityPass", "Radiosity", {
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"persistentCards", true},
                {"maxCardsPerFrame", 18u}, {"hardwareRayTracing", true},
                {"hardwareRayTracingBackend", "triangles"}, {"hardwareAlphaTest", true}}) ||
            !graph.addNode("LumenRadianceCachePass", "RadianceCache", {
                {"gridResolution", 16u}, {"clipmapCount", 2u}, {"probeResolution", kWrcProbeRes},
                {"atlasProbesPerAxis", kWrcAtlasProbesPerAxis}, {"worldExtent", 8.0f}, {"maxTraceDistance", 16.0f},
                {"hardwareRayTracing", true}, {"hardwareRayTracingBackend", "triangles"}, {"hardwareAlphaTest", true}}) ||
            !graph.addNode("LumenReSTIRGatherPass", "Gather", {
                {"maxTraceDistance", 16.0f}, {"downsampleFactor", 2u},
                {"temporalResampling", true}, {"numSpatialPasses", 2u}, {"numSpatialSamples", 4u},
                {"spatialVisibility", "hwrtFinal"}, {"upsampleMethod", "spiral"}, {"upsampleNumSamples", 12u},
                {"radianceCache", true}, {"fixedJitterIndex", 2},
                {"hardwareRayTracingBackend", "triangles"}, {"hardwareAlphaTest", true}, {"hitLighting", true}}) ||
            !graph.addNode("LumenReflectionPass", "Reflections", {
                {"maxTraceDistance", 16.0f}, {"maxRoughness", 0.5f}, {"traceOnly", true},
                {"classifiedTracing", false}, {"screenTraces", false}, {"dynamicReprojection", false},
                {"hardwareRayTracing", true}, {"hardwareRayTracingBackend", "triangles"},
                {"hardwareAlphaTest", true}, {"hitLighting", true}, {"hitLightingRoughnessThreshold", 0.2f}}) ||
            !graph.addNode("LumenHWRTProbeTestPass", "ProbePosFetch", {
                {"shaderDir", fixtureDir.generic_string()}, {"rays", raysJson},
                {"hardwareRayTracingBackend", "triangles"}, {"usePositionFetch", true},
                {"hardwareAlphaTest", true}, {"hitLighting", true}}) ||
            !graph.addNode("LumenHWRTProbeTestPass", "ProbeFallback", {
                {"shaderDir", fixtureDir.generic_string()}, {"rays", raysJson},
                {"hardwareRayTracingBackend", "triangles"}, {"usePositionFetch", false},
                {"hardwareAlphaTest", true}, {"hitLighting", true}}) ||
            !graph.addNode("LumenHWRTProbeTestPass", "ProbeAutoTierA", {
                {"shaderDir", fixtureDir.generic_string()}, {"rays", raysJson},
                {"hardwareRayTracingBackend", "auto"}, {"usePositionFetch", true},
                {"hardwareAlphaTest", false}, {"hitLighting", false}})) {
            return RHITestResult::fail("Could not add G-6 cross-vendor graph nodes");
        }

        const auto edge = [&](std::string_view from, std::string_view src, std::string_view to, std::string_view dst) {
            return graph.addEdge(makeRenderGraphFieldName(from, src), makeRenderGraphFieldName(to, dst));
        };
        if (!edge("VBuffer", "visibility", "Deferred", "visibility") ||
            !edge("VBuffer", "depth", "Deferred", "depth") ||
            !edge("VBuffer", "rasterInfo", "Deferred", "rasterInfo") ||
            !edge("SceneAS", "accelerationStructure", "SurfaceHWRT", "accelerationStructure") ||
            !edge("SceneAS", "accelerationStructure", "Radiosity", "accelerationStructure") ||
            !edge("SurfaceHWRT", "cards", "Radiosity", "cards") ||
            !edge("SurfaceHWRT", "scene", "Radiosity", "cardScene") ||
            !edge("SurfaceHWRT", "depth", "Radiosity", "cardDepth") ||
            !edge("SurfaceHWRT", "lighting", "Radiosity", "cardLighting") ||
            !edge("SurfaceHWRT", "normal", "Radiosity", "cardNormal") ||
            !edge("SurfaceHWRT", "albedo", "Radiosity", "cardAlbedo") ||
            !edge("SurfaceHWRT", "emissive", "Radiosity", "cardEmissive") ||
            !edge("SurfaceHWRT", "directIrradiance", "Radiosity", "cardDirectLighting") ||
            !edge("SurfaceHWRT", "cardUpdates", "Radiosity", "cardUpdates") ||
            !edge("SceneAS", "accelerationStructure", "RadianceCache", "accelerationStructure") ||
            !edge("SurfaceHWRT", "cards", "RadianceCache", "cards") ||
            !edge("SurfaceHWRT", "scene", "RadianceCache", "cardScene") ||
            !edge("SurfaceHWRT", "depth", "RadianceCache", "cardDepth") ||
            !edge("Radiosity", "lighting", "RadianceCache", "cardLighting") ||
            !edge("Deferred", "lumenPosition", "RadianceCache", "position") ||
            !edge("Deferred", "lumenNormal", "RadianceCache", "normal") ||
            !edge("SceneAS", "accelerationStructure", "Gather", "accelerationStructure") ||
            !edge("SurfaceHWRT", "cards", "Gather", "cards") ||
            !edge("SurfaceHWRT", "scene", "Gather", "cardScene") ||
            !edge("SurfaceHWRT", "depth", "Gather", "cardDepth") ||
            !edge("Radiosity", "lighting", "Gather", "cardLighting") ||
            !edge("RadianceCache", "cacheIndirection", "Gather", "cacheIndirection") ||
            !edge("RadianceCache", "cacheClipmaps", "Gather", "cacheClipmaps") ||
            !edge("RadianceCache", "cacheRadiance", "Gather", "cacheRadiance") ||
            !edge("Deferred", "lumenPosition", "Gather", "position") ||
            !edge("Deferred", "lumenNormal", "Gather", "normal") ||
            !edge("Deferred", "lumenDiffuse", "Gather", "diffuse") ||
            !edge("Deferred", "color", "Gather", "directColor") ||
            !edge("SceneAS", "accelerationStructure", "Reflections", "accelerationStructure") ||
            !edge("SurfaceHWRT", "cards", "Reflections", "cards") ||
            !edge("SurfaceHWRT", "scene", "Reflections", "cardScene") ||
            !edge("SurfaceHWRT", "depth", "Reflections", "cardDepth") ||
            !edge("Radiosity", "lighting", "Reflections", "cardLighting") ||
            !edge("Deferred", "lumenPosition", "Reflections", "position") ||
            !edge("Deferred", "lumenNormal", "Reflections", "normal") ||
            !edge("Deferred", "lumenSpecular", "Reflections", "specular") ||
            !graph.markOutput("Radiosity.lighting") ||
            !graph.markOutput("RadianceCache.cacheRadiance") ||
            !graph.markOutput("Gather.indirectDiffuse") ||
            !graph.markOutput("Reflections.bilateralReflections")) {
            return RHITestResult::fail("Could not wire G-6 cross-vendor Lumen passes");
        }
        for (const char* pass : {"ProbePosFetch", "ProbeFallback", "ProbeAutoTierA"}) {
            if (!edge("SceneAS", "accelerationStructure", pass, "accelerationStructure") ||
                !edge("SurfaceHWRT", "cards", pass, "cards") ||
                !edge("SurfaceHWRT", "scene", pass, "cardScene") ||
                !edge("SurfaceHWRT", "depth", pass, "cardDepth") ||
                !edge("SurfaceHWRT", "lighting", pass, "cardLighting") ||
                !graph.markOutput(makeRenderGraphFieldName(pass, "probeResults"))) {
                return RHITestResult::fail("Could not wire G-6 cross-vendor probe passes");
            }
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment env;
        env.source = environment::EnvironmentSource::HDRI;
        env.astronomy.mode = environment::AstronomyMode::Manual;
        env.moon.enabled = false;
        env.sun.enabled = true;
        // Sunlight angled down onto ReceiverFloor (+Y) and toward -Z faces.
        env.sun.direction = {0.0f, -0.70710678f, 0.70710678f};
        env.sun.illuminance = 5.0f;
        if (!world.setWorldEnvironment(env) || !world.setLighting(scene::LightingSettings{})) {
            return RHITestResult::fail("Could not configure G-6 lighting");
        }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.6f, 0.35f, -3.2f};
        camera.center = {0.6f, -0.55f, 0.5f};
        camera.up = {0.0f, 1.0f, 0.0f};
        camera.fovDegrees = 60.0f;
        camera.nearPlane = 0.05f;
        camera.farPlane = 32.0f;
        camera.orthographic = false;
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Invalid G-6 perspective camera");
        }
        view.setTemporalJitter(false);

        HistoryResourceManager history;
        if (!history.initialize(gpu)) { return RHITestResult::fail("Could not initialize G-6 history"); }
        CardUpdateInspector inspector;
        constexpr uint32_t kProbeWords = kHWRTProbeRayCount * sizeof(HWRTProbeOutput) / sizeof(uint32_t);
        const auto makeProbeBatch = [&]() {
            return debug::DebugValue{{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
                {{"pass", "ProbePosFetch"}, {"resources", debug::DebugValue::array({
                    cardBufferCapture("ProbePosFetch.probeResults", kProbeWords)})}},
                {{"pass", "ProbeFallback"}, {"resources", debug::DebugValue::array({
                    cardBufferCapture("ProbeFallback.probeResults", kProbeWords)})}},
                {{"pass", "ProbeAutoTierA"}, {"resources", debug::DebugValue::array({
                    cardBufferCapture("ProbeAutoTierA.probeResults", kProbeWords)})}},
            })}}}};
        };
        const auto makeFullBatch = [&]() {
            return debug::DebugValue{{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
                {{"pass", "ProbePosFetch"}, {"resources", debug::DebugValue::array({
                    cardBufferCapture("ProbePosFetch.probeResults", kProbeWords)})}},
                {{"pass", "ProbeFallback"}, {"resources", debug::DebugValue::array({
                    cardBufferCapture("ProbeFallback.probeResults", kProbeWords)})}},
                {{"pass", "ProbeAutoTierA"}, {"resources", debug::DebugValue::array({
                    cardBufferCapture("ProbeAutoTierA.probeResults", kProbeWords)})}},
                {{"pass", "Radiosity"}, {"resources", debug::DebugValue::array({
                    cardAtlasCapture("Radiosity.lighting")})}},
                {{"pass", "RadianceCache"}, {"resources", debug::DebugValue::array({
                    debug::DebugValue{{"id", "RadianceCache.cacheRadiance"},
                        {"roi", {{"x", 0}, {"y", 0}, {"width", kWrcAtlasEdge}, {"height", kWrcAtlasEdge}}}}})}},
                {{"pass", "Gather"}, {"resources", debug::DebugValue::array({
                    cardAtlasCapture("Gather.indirectDiffuse")})}},
                {{"pass", "Reflections"}, {"resources", debug::DebugValue::array({
                    cardAtlasCapture("Reflections.bilateralReflections")})}},
            })}}}};
        };

        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        if (!executor.compile(gpu, graph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("G-6 cross-vendor graph compile failed: " + log);
        }

        const RenderGraphSubmitDesc submit{.graphicsQueue = gpu.getQueue(QueueType::Graphics),
            .historyResources = &history, .recordingWorkerLimit = 1};
        struct ProbeFrame {
            std::array<HWRTProbeOutput, kHWRTProbeRayCount> posFetch{};
            std::array<HWRTProbeOutput, kHWRTProbeRayCount> fallback{};
            std::array<HWRTProbeOutput, kHWRTProbeRayCount> autoTierA{};
        };
        const auto readProbeJob = [&](size_t idx, std::array<HWRTProbeOutput, kHWRTProbeRayCount>& dst) -> bool {
            const auto& jobs = inspector.response.at("result").at("jobs");
            const auto cap = inspector.runtime.core().completedCapture(jobs.at(idx).at("job").get<std::string>());
            if (!cap || cap->artifacts.empty() || cap->artifacts[0].bytes.size() != sizeof(dst)) { return false; }
            std::memcpy(dst.data(), cap->artifacts[0].bytes.data(), sizeof(dst));
            return true;
        };
        const auto runFrame = [&](bool captureLumenOutputs, ProbeFrame& probes, std::string_view label) -> std::string {
            inspector.request = captureLumenOutputs ? makeFullBatch() : makeProbeBatch();
            if (const auto r = executor.execute(submit); !r) { return std::string(label) + ": " + std::string(resultToString(r)); }
            if (!executor.waitForSubmittedWork()) { return std::string(label) + ": wait failed"; }
            inspector.runtime.poll();
            if (inspector.response.value("status", "") != "ok") { return std::string(label) + ": " + inspector.response.dump(); }
            if (!readProbeJob(0u, probes.posFetch) || !readProbeJob(1u, probes.fallback) || !readProbeJob(2u, probes.autoTierA)) {
                return std::string(label) + ": probe readback mismatch";
            }
            return {};
        };

        // Frame 0: Static baseline across all 5 HWRT Lumen passes + 3 probes.
        ProbeFrame f0{};
        if (auto err = runFrame(false, f0, "G-6 Frame 0"); !err.empty()) { return RHITestResult::fail(err); }

        // Frame 1: Translate MirroredCube slightly -> bIsMoving becomes 1 on MirroredCube only!
        if (!document.setObjectWorldMatrix(mirroredObj, makeMirroredCubeMatrix(0.04f))) {
            return RHITestResult::fail("G-6 failed to translate MirroredCube on Frame 1");
        }
        ProbeFrame f1{};
        if (auto err = runFrame(false, f1, "G-6 Frame 1 moving"); !err.empty()) { return RHITestResult::fail(err); }

        // Frame 2: Keep MirroredCube stationary -> bIsMoving resets to 0; capture all 4 Lumen consumer outputs.
        ProbeFrame f2{};
        if (auto err = runFrame(true, f2, "G-6 Frame 2 final"); !err.empty()) { return RHITestResult::fail(err); }

        const auto checkBit = [](const HWRTProbeOutput& o, uint32_t bit) { return (o.flagsAndIds[0] & bit) != 0u; };
        constexpr uint32_t kHit = 1u, kFront = 2u, kValidSC = 8u, kMoving = 16u, kVisBlocked = 32u, kHitLight = 64u;
        const auto nearNormal = [](const std::array<float, 4>& n, float3 expected) {
            return std::abs(n[0] - expected.x) < 1e-3f &&
                std::abs(n[1] - expected.y) < 1e-3f &&
                std::abs(n[2] - expected.z) < 1e-3f;
        };

        // Verify position_fetch=1 vs position_fetch=0 vertex-buffer fallback parity across all 8 rays on Frame 0.
        float maxNormalDelta = 0.0f, maxHitTDelta = 0.0f, maxRadDelta = 0.0f;
        for (size_t i = 0; i < kHWRTProbeRayCount; ++i) {
            const auto& pf = f0.posFetch[i];
            const auto& fb = f0.fallback[i];
            for (size_t c = 0; c < 4; ++c) {
                if (!std::isfinite(pf.normalAndHitT[c]) || !std::isfinite(fb.normalAndHitT[c]) ||
                    !std::isfinite(pf.radianceAndPad[c]) || !std::isfinite(fb.radianceAndPad[c])) {
                    return RHITestResult::fail(std::format("G-6 Ray {} non-finite probe output", i));
                }
            }
            if (pf.flagsAndIds[0] != fb.flagsAndIds[0] || pf.flagsAndIds[1] != fb.flagsAndIds[1]) {
                return RHITestResult::fail(std::format(
                    "G-6 Ray {} posFetch vs fallback flags/obj mismatch: pf=(0x{:x}, obj={}) fb=(0x{:x}, obj={})",
                    i, pf.flagsAndIds[0], pf.flagsAndIds[1], fb.flagsAndIds[0], fb.flagsAndIds[1]));
            }
            for (size_t c = 0; c < 3; ++c) {
                maxNormalDelta = std::max(maxNormalDelta, std::abs(pf.normalAndHitT[c] - fb.normalAndHitT[c]));
                maxRadDelta = std::max(maxRadDelta, std::abs(pf.radianceAndPad[c] - fb.radianceAndPad[c]));
            }
            maxHitTDelta = std::max(maxHitTDelta, std::abs(pf.normalAndHitT[3] - fb.normalAndHitT[3]));
        }
        if (maxNormalDelta > 1e-4f || maxHitTDelta > 1e-4f || maxRadDelta > 1e-3f) {
            return RHITestResult::fail(std::format(
                "G-6 posFetch vs fallback parity exceeded tolerance: normal={:.6f} hitT={:.6f} rad={:.6f}",
                maxNormalDelta, maxHitTDelta, maxRadDelta));
        }

        // Ground-truth checks on Standard Triangles probe results:
        // Ray 0 & Ray 1: Tier B cutout alpha-mask hole pass-through vs Tier A block.
        if (!checkBit(f0.autoTierA[0], kHit) || f0.autoTierA[0].flagsAndIds[1] != uint32_t(cutoutObj) ||
            !checkBit(f0.posFetch[0], kHit) || !checkBit(f0.posFetch[0], kValidSC) || checkBit(f0.posFetch[0], kHitLight) ||
            f0.posFetch[0].flagsAndIds[1] != uint32_t(backdropObj) || !(f0.posFetch[0].radianceAndPad[0] > 2.0f)) {
            return RHITestResult::fail(std::format(
                "G-6 Ray 0 Standard Triangles cutout pass-through failed: auto(flags=0x{:x} obj={}) pf(flags=0x{:x} obj={} rad={:.3f})",
                f0.autoTierA[0].flagsAndIds[0], f0.autoTierA[0].flagsAndIds[1],
                f0.posFetch[0].flagsAndIds[0], f0.posFetch[0].flagsAndIds[1], f0.posFetch[0].radianceAndPad[0]));
        }
        if (!checkBit(f0.autoTierA[1], kVisBlocked) || checkBit(f0.posFetch[1], kHit) || checkBit(f0.posFetch[1], kVisBlocked)) {
            return RHITestResult::fail(std::format(
                "G-6 Ray 1 Standard Triangles visibility alpha-mask failed: auto=0x{:x} pf=0x{:x}",
                f0.autoTierA[1].flagsAndIds[0], f0.posFetch[1].flagsAndIds[0]));
        }
        // Ray 2: Solid cutout half blocks trace & visibility.
        if (!checkBit(f0.posFetch[2], kHit) || !checkBit(f0.posFetch[2], kVisBlocked) ||
            f0.posFetch[2].flagsAndIds[1] != uint32_t(cutoutObj)) {
            return RHITestResult::fail("G-6 Ray 2 Standard Triangles solid cutout block failed");
        }
        // Ray 3: Unbaked green emissive -> Tier 2 Hit-Lighting Lite fallback on Standard Triangles.
        if (checkBit(f0.autoTierA[3], kHitLight) || f0.autoTierA[3].radianceAndPad[1] > 1e-4f ||
            !checkBit(f0.posFetch[3], kHit) || checkBit(f0.posFetch[3], kValidSC) || !checkBit(f0.posFetch[3], kHitLight) ||
            f0.posFetch[3].flagsAndIds[1] != uint32_t(unbakedEmissiveObj) ||
            !(f0.posFetch[3].radianceAndPad[1] > 3.0f) || !(f0.posFetch[3].radianceAndPad[1] > f0.posFetch[3].radianceAndPad[0] * 2.0f)) {
            return RHITestResult::fail(std::format(
                "G-6 Ray 3 Standard Triangles unbaked emissive Hit-Lighting Lite failed: pf(flags=0x{:x} rad=({:.3f},{:.3f},{:.3f}))",
                f0.posFetch[3].flagsAndIds[0],
                f0.posFetch[3].radianceAndPad[0], f0.posFetch[3].radianceAndPad[1], f0.posFetch[3].radianceAndPad[2]));
        }
        // Ray 4: Negative-scale mirrored+rotated cube normal + bIsMoving 0 -> 1 -> 0!
        if (!checkBit(f0.posFetch[4], kHit) || !checkBit(f0.posFetch[4], kFront) || checkBit(f0.posFetch[4], kMoving) ||
            f0.posFetch[4].flagsAndIds[1] != uint32_t(mirroredObj) ||
            !nearNormal(f0.posFetch[4].normalAndHitT, mirroredExpectedN)) {
            return RHITestResult::fail(std::format(
                "G-6 Ray 4 mirrored normal check failed: flags=0x{:x} obj={} n=({:.4f},{:.4f},{:.4f}) expected=({:.4f},{:.4f},{:.4f})",
                f0.posFetch[4].flagsAndIds[0], f0.posFetch[4].flagsAndIds[1],
                f0.posFetch[4].normalAndHitT[0], f0.posFetch[4].normalAndHitT[1], f0.posFetch[4].normalAndHitT[2],
                mirroredExpectedN.x, mirroredExpectedN.y, mirroredExpectedN.z));
        }
        if (!checkBit(f1.posFetch[4], kHit) || !checkBit(f1.posFetch[4], kMoving) || checkBit(f1.posFetch[6], kMoving)) {
            return RHITestResult::fail(std::format(
                "G-6 Frame 1 bIsMoving check failed: mirrored=0x{:x} floor=0x{:x}",
                f1.posFetch[4].flagsAndIds[0], f1.posFetch[6].flagsAndIds[0]));
        }
        if (!checkBit(f2.posFetch[4], kHit) || checkBit(f2.posFetch[4], kMoving)) {
            return RHITestResult::fail(std::format(
                "G-6 Frame 2 bIsMoving reset failed: mirrored=0x{:x}", f2.posFetch[4].flagsAndIds[0]));
        }
        // Ray 5 (backface dark), Ray 6 (floor +Y), Ray 7 (sky miss).
        if (!checkBit(f0.posFetch[5], kHit) || checkBit(f0.posFetch[5], kFront) ||
            f0.posFetch[5].radianceAndPad[0] != 0.0f || f0.posFetch[5].radianceAndPad[1] != 0.0f) {
            return RHITestResult::fail("G-6 Ray 5 backface dark check failed");
        }
        if (!checkBit(f0.posFetch[6], kHit) || !checkBit(f0.posFetch[6], kFront) || !checkBit(f0.posFetch[6], kValidSC) ||
            f0.posFetch[6].flagsAndIds[1] != uint32_t(floorObj) || !nearNormal(f0.posFetch[6].normalAndHitT, {0.0f, 1.0f, 0.0f})) {
            return RHITestResult::fail("G-6 Ray 6 ReceiverFloor ground-truth failed");
        }
        if (checkBit(f0.posFetch[7], kHit) || checkBit(f0.posFetch[7], kVisBlocked) ||
            std::abs(f0.posFetch[7].normalAndHitT[3] - 10.0f) > 1e-3f) {
            return RHITestResult::fail("G-6 Ray 7 sky miss check failed");
        }

        // Inspect all 4 downstream HWRT Lumen consumer textures from Frame 2 (Radiosity, RadianceCache, Gather, Reflections).
        const auto& jobs = inspector.response.at("result").at("jobs");
        if (jobs.size() != 7u) {
            return RHITestResult::fail("G-6 Frame 2 expected 7 readback jobs");
        }
        struct TexSummary {
            double maxLuma = 0.0;
            uint64_t litPixels = 0;
            uint64_t nonFinite = 0;
            uint64_t negative = 0;
        };
        const auto inspectRgba16f = [&](size_t jobIdx, uint32_t expectedW, uint32_t expectedH,
                                        TexSummary& out, std::string_view name) -> std::string {
            const auto cap = inspector.runtime.core().completedCapture(jobs.at(jobIdx).at("job").get<std::string>());
            const size_t expectedBytes = size_t(expectedW) * expectedH * 8u;
            if (!cap || cap->artifacts.empty() || cap->artifacts[0].bytes.size() != expectedBytes) {
                return std::string("G-6 readback size mismatch for ") + std::string(name);
            }
            const auto& bytes = cap->artifacts[0].bytes;
            const size_t pixels = size_t(expectedW) * expectedH;
            out = {};
            for (size_t p = 0; p < pixels; ++p) {
                const auto rgba = readSurfaceValue<std::array<uint16_t, 4>>(bytes, p);
                const float r = halfToFloat(rgba[0]);
                const float g = halfToFloat(rgba[1]);
                const float b = halfToFloat(rgba[2]);
                if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) { ++out.nonFinite; continue; }
                if (r < -1e-4f || g < -1e-4f || b < -1e-4f) { ++out.negative; }
                const double luma = 0.2126 * std::max(double(r), 0.0) +
                    0.7152 * std::max(double(g), 0.0) +
                    0.0722 * std::max(double(b), 0.0);
                out.maxLuma = std::max(out.maxLuma, luma);
                if (luma > 1e-3) { ++out.litPixels; }
            }
            if (out.nonFinite > 0 || out.negative > 0) {
                return std::format("G-6 {} had nonFinite={} negative={}", name, out.nonFinite, out.negative);
            }
            if (out.litPixels == 0 || !(out.maxLuma > 0.05)) {
                return std::format("G-6 {} produced dark output (litPixels={} maxLuma={:.4f})", name, out.litPixels, out.maxLuma);
            }
            return {};
        };

        TexSummary radSummary{}, wrcSummary{}, gatherSummary{}, reflSummary{};
        if (auto err = inspectRgba16f(3u, kAtlasEdge, kAtlasEdge, radSummary, "Radiosity.lighting"); !err.empty()) {
            return RHITestResult::fail(err);
        }
        if (auto err = inspectRgba16f(4u, kWrcAtlasEdge, kWrcAtlasEdge, wrcSummary, "RadianceCache.cacheRadiance"); !err.empty()) {
            return RHITestResult::fail(err);
        }
        if (auto err = inspectRgba16f(5u, kAtlasEdge, kAtlasEdge, gatherSummary, "Gather.indirectDiffuse"); !err.empty()) {
            return RHITestResult::fail(err);
        }
        if (auto err = inspectRgba16f(6u, kAtlasEdge, kAtlasEdge, reflSummary, "Reflections.bilateralReflections"); !err.empty()) {
            return RHITestResult::fail(err);
        }

        if (validation.failed()) {
            return RHITestResult::fail("G-6 cross-vendor Standard Triangles Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass(std::format(
            "G-6 cross-vendor pure-Khronos Standard Triangle BLAS verified on non-CLAS VkDevice "
            "(posFetch={} parity normal={:.6f} hitT={:.6f}; cutout+unbakedHitLight={:.2f}; mirrored det<0 + bIsMoving 0->1->0; "
            "Radiosity max={:.2f}, WRC max={:.2f}, ReSTIR max={:.2f}, Reflections max={:.2f}, 0 VUIDs).",
            supportsPosFetch ? 1 : 0, maxNormalDelta, maxHitTDelta, f0.posFetch[3].radianceAndPad[1],
            radSummary.maxLuma, wrcSummary.maxLuma, gatherSummary.maxLuma, reflSummary.maxLuma));
    }
};

METALLIC_REGISTER_RHI_TEST(LumenHWRTStandardTriangleBLASCrossVendorTest);

// HWRT Lumen Phase 4: validates sponza_gi_hwrt_restir_relax_compare.metallic_graph.json and runs an
// end-to-end multi-frame Vulkan-validated A/B comparison between Side A (LumenReSTIRGatherPass ds=2 spiral ->
// enhanced LumenTemporalGatherPass) and Side B (LumenReSTIRGatherPass ds=1 passthrough exportNRDInputs ->
// NRDDenoisePass RELAX consuming context.viewConstants() -> LumenNRDCompositePass) across static, camera motion,
// and camera cut frames.
class LumenHWRTReSTIRNRDRelaxABCompareTest final : public RHITest {
public:
    LumenHWRTReSTIRNRDRelaxABCompareTest()
    {
        name = "lumen_hwrt_restir_nrd_relax_ab_compare";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;

        // 1. Validate the shipped Phase 4 RELAX A/B sample graph regardless of NRD build flag.
        {
            const std::filesystem::path graphPath =
                std::filesystem::path(PROJECT_SOURCE_DIR) / "Pipelines/Samples/sponza_gi_hwrt_restir_relax_compare.metallic_graph.json";
            RenderGraph sampleGraph;
            std::string graphLog;
            if (!loadRenderGraphFromFile(graphPath, sampleGraph, graphLog) || !sampleGraph.validate(graphLog)) {
                return RHITestResult::fail("Phase 4 RELAX compare sample graph failed validation: " + graphLog);
            }
            for (const auto& node : sampleGraph.nodes()) {
                if (node.type == "GlobalDistanceFieldPagesPass") {
                    return RHITestResult::fail("Phase 4 RELAX compare sample graph must not contain GlobalDistanceFieldPagesPass");
                }
            }
            const auto* gatherNrd = sampleGraph.findNode("GatherNRD");
            if (!gatherNrd || gatherNrd->type != "LumenReSTIRGatherPass" ||
                gatherNrd->properties.value("downsampleFactor", 0) != 1 ||
                gatherNrd->properties.value("upsampleMethod", std::string{}) != "passthrough" ||
                !gatherNrd->properties.value("exportNRDInputs", false)) {
                return RHITestResult::fail("Phase 4 RELAX compare sample graph GatherNRD must use ds=1, passthrough, exportNRDInputs=true");
            }
            const auto* relax = sampleGraph.findNode("Relax");
            if (!relax || relax->type != "NRDDenoisePass" ||
                relax->properties.value("denoiser", std::string{}) != "RELAX" ||
                relax->properties.contains("camera")) {
                return RHITestResult::fail("Phase 4 RELAX compare sample graph Relax must use denoiser=RELAX without hardcoded camera");
            }
            const auto* composite = sampleGraph.findNode("RelaxComposite");
            if (!composite || composite->type != "LumenNRDCompositePass") {
                return RHITestResult::fail("Phase 4 RELAX compare sample graph missing LumenNRDCompositePass 'RelaxComposite'");
            }
        }

#if !METALLIC_HAS_NRD
        return RHITestResult::skip("lumen_hwrt_restir_nrd_relax_ab_compare requires METALLIC_ENABLE_NRD=ON");
#else
        bench::ValidationRecorder validation;
        auto device = bench::createTestDevice(context, {
            .applicationName = "Lumen HWRT Phase 4 ReSTIR vs NRD RELAX A/B test",
            .enableValidation = context.enableValidation,
            .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true,
            .enableShaderObject = true,
            .enableMeshShader = true,
            .enableTaskShader = true,
            .enableTaskShaderSubgroupBallot = true,
            .enableGeometryShader = true,
            .enableSubgroupSizeControl = true,
            .enableComputeFullSubgroups = true,
            .preferredTaskSubgroupSize = 32,
            .enableRayTracingAccelerationStructure = true,
            .enableRayQuery = true,
            .enableClusterAccelerationStructure = false,
            .validationSink = validation.sink(),
        });
        if (hasError(device, Error::Unsupported)) {
            return RHITestResult::skip("Phase 4 ReSTIR vs RELAX test requires RayQuery + Mesh/Task shader device");
        }
        if (!device) { return RHITestResult::fail("Could not initialize Phase 4 ReSTIR vs RELAX device"); }
        auto& gpu = **device;
        if (!gpu.capabilities().shaderStorageImageExtendedFormats) {
            return RHITestResult::skip("Phase 4 ReSTIR vs RELAX test requires R16 depth storage formats");
        }

        const auto fixtureDir = context.outputDirectory / "LumenHWRTPhase4RelaxAB";
        std::error_code fsError;
        std::filesystem::create_directories(fixtureDir, fsError);
        if (fsError) { return RHITestResult::fail("Failed to create Phase 4 fixture directory: " + fsError.message()); }

        struct MeshBlob {
            std::vector<float> pos;
            std::vector<float> nrm;
            std::vector<float> uv;
            std::vector<uint16_t> idx;
            std::array<float, 3> minB{};
            std::array<float, 3> maxB{};
        };
        const auto appendFace = [](MeshBlob& m,
            std::array<float, 3> p0, std::array<float, 3> p1, std::array<float, 3> p2, std::array<float, 3> p3,
            std::array<float, 3> n) {
            const uint16_t base = static_cast<uint16_t>(m.pos.size() / 3u);
            const std::array<std::array<float, 3>, 4> pts{p0, p1, p2, p3};
            constexpr std::array<std::array<float, 2>, 4> uvs{{{0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}}};
            for (size_t i = 0; i < 4; ++i) {
                m.pos.insert(m.pos.end(), pts[i].begin(), pts[i].end());
                m.nrm.insert(m.nrm.end(), n.begin(), n.end());
                m.uv.insert(m.uv.end(), uvs[i].begin(), uvs[i].end());
            }
            const std::array<uint16_t, 6> tri{
                base, uint16_t(base + 1u), uint16_t(base + 2u),
                base, uint16_t(base + 2u), uint16_t(base + 3u)};
            m.idx.insert(m.idx.end(), tri.begin(), tri.end());
        };
        const auto makeBox = [&](float xMin, float xMax, float yMin, float yMax, float zMin, float zMax) {
            MeshBlob m;
            appendFace(m, {xMin, yMin, zMin}, {xMin, yMax, zMin}, {xMax, yMax, zMin}, {xMax, yMin, zMin}, {0.0f, 0.0f, -1.0f});
            appendFace(m, {xMin, yMin, zMax}, {xMax, yMin, zMax}, {xMax, yMax, zMax}, {xMin, yMax, zMax}, {0.0f, 0.0f, 1.0f});
            appendFace(m, {xMin, yMin, zMin}, {xMin, yMin, zMax}, {xMin, yMax, zMax}, {xMin, yMax, zMin}, {-1.0f, 0.0f, 0.0f});
            appendFace(m, {xMax, yMin, zMin}, {xMax, yMax, zMin}, {xMax, yMax, zMax}, {xMax, yMin, zMax}, {1.0f, 0.0f, 0.0f});
            appendFace(m, {xMin, yMin, zMin}, {xMax, yMin, zMin}, {xMax, yMin, zMax}, {xMin, yMin, zMax}, {0.0f, -1.0f, 0.0f});
            appendFace(m, {xMin, yMax, zMin}, {xMin, yMax, zMax}, {xMax, yMax, zMax}, {xMax, yMax, zMin}, {0.0f, 1.0f, 0.0f});
            m.minB = {xMin, yMin, zMin};
            m.maxB = {xMax, yMax, zMax};
            return m;
        };

        // Open-sky courtyard scene: guarantees BOTH substantial open sky (y > 0.65) AND strong diffuse+roughSpecular GI.
        // 0: Floor (neutral white diffuse, baked)
        // 1: BackWall (neutral white diffuse, tops out at y=0.65 leaving open sky above, baked)
        // 2: LeftEmitter (large warm emissive panel driving GI bounce onto Floor and BackWall, baked)
        // 3: GlossyTile (mid-roughness floor insert exercising roughSpecular path, unbaked)
        const std::array<MeshBlob, 4> meshes{
            makeBox(-3.5f, 3.5f, -1.2f, -1.0f, -3.5f, 2.2f),
            makeBox(-3.5f, 3.5f, -1.0f, 0.65f, 1.6f, 2.0f),
            makeBox(-3.4f, -3.0f, -1.0f, 1.6f, -2.5f, 1.8f),
            makeBox(0.0f, 2.2f, -1.0f, -0.96f, -1.8f, 1.0f),
        };

        std::vector<uint8_t> binBytes;
        const auto appendBytes = [&](const void* data, size_t bytes) -> size_t {
            while ((binBytes.size() & 3u) != 0u) { binBytes.push_back(0u); }
            const size_t offset = binBytes.size();
            const auto* ptr = static_cast<const uint8_t*>(data);
            binBytes.insert(binBytes.end(), ptr, ptr + bytes);
            return offset;
        };

        RenderGraphProperties gltf = RenderGraphProperties::object();
        gltf["asset"] = {{"version", "2.0"}};
        gltf["extensionsUsed"] = RenderGraphProperties::array({"KHR_materials_emissive_strength"});
        gltf["scene"] = 0;
        gltf["scenes"] = RenderGraphProperties::array({RenderGraphProperties{{"nodes", {0, 1, 2, 3}}}});
        gltf["nodes"] = RenderGraphProperties::array({
            RenderGraphProperties{{"name", "Floor"}, {"mesh", 0}},
            RenderGraphProperties{{"name", "BackWall"}, {"mesh", 1}},
            RenderGraphProperties{{"name", "LeftEmitter"}, {"mesh", 2}},
            RenderGraphProperties{{"name", "GlossyTile"}, {"mesh", 3}},
        });
        gltf["bufferViews"] = RenderGraphProperties::array();
        gltf["accessors"] = RenderGraphProperties::array();
        gltf["meshes"] = RenderGraphProperties::array();

        for (size_t i = 0; i < meshes.size(); ++i) {
            const auto& m = meshes[i];
            const uint32_t bvBase = static_cast<uint32_t>(i * 4u);
            const size_t posBytes = m.pos.size() * sizeof(float);
            const size_t nrmBytes = m.nrm.size() * sizeof(float);
            const size_t uvBytes = m.uv.size() * sizeof(float);
            const size_t idxBytes = m.idx.size() * sizeof(uint16_t);
            const size_t posOff = appendBytes(m.pos.data(), posBytes);
            const size_t nrmOff = appendBytes(m.nrm.data(), nrmBytes);
            const size_t uvOff = appendBytes(m.uv.data(), uvBytes);
            const size_t idxOff = appendBytes(m.idx.data(), idxBytes);
            const uint32_t vertCount = static_cast<uint32_t>(m.pos.size() / 3u);

            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", posOff}, {"byteLength", posBytes}});
            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", nrmOff}, {"byteLength", nrmBytes}});
            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", uvOff}, {"byteLength", uvBytes}});
            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", idxOff}, {"byteLength", idxBytes}});

            gltf["accessors"].push_back({{"bufferView", bvBase + 0u}, {"componentType", 5126}, {"count", vertCount},
                {"type", "VEC3"}, {"min", {m.minB[0], m.minB[1], m.minB[2]}}, {"max", {m.maxB[0], m.maxB[1], m.maxB[2]}}});
            gltf["accessors"].push_back({{"bufferView", bvBase + 1u}, {"componentType", 5126}, {"count", vertCount}, {"type", "VEC3"}});
            gltf["accessors"].push_back({{"bufferView", bvBase + 2u}, {"componentType", 5126}, {"count", vertCount}, {"type", "VEC2"}});
            gltf["accessors"].push_back({{"bufferView", bvBase + 3u}, {"componentType", 5123}, {"count", m.idx.size()}, {"type", "SCALAR"}});

            gltf["meshes"].push_back({{"primitives", RenderGraphProperties::array({RenderGraphProperties{
                {"attributes", {{"POSITION", bvBase + 0u}, {"NORMAL", bvBase + 1u}, {"TEXCOORD_0", bvBase + 2u}}},
                {"indices", bvBase + 3u},
                {"material", i},
            }})}});
        }

        const auto binPath = fixtureDir / "Scene.bin";
        {
            std::ofstream binOut(binPath, std::ios::binary | std::ios::trunc);
            binOut.write(reinterpret_cast<const char*>(binBytes.data()), static_cast<std::streamsize>(binBytes.size()));
            if (!binOut) { return RHITestResult::fail("Failed to write Phase 4 Scene.bin"); }
        }
        gltf["buffers"] = RenderGraphProperties::array({
            RenderGraphProperties{{"uri", "Scene.bin"}, {"byteLength", binBytes.size()}},
        });
        gltf["materials"] = RenderGraphProperties::array({
            RenderGraphProperties{
                {"name", "FloorWhite"},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.85, 0.85, 0.85, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.88}}},
            },
            RenderGraphProperties{
                {"name", "BackWallWhite"},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.85, 0.85, 0.85, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.88}}},
            },
            RenderGraphProperties{
                {"name", "LeftWarmEmitter"},
                {"emissiveFactor", {1.0, 0.55, 0.18}},
                {"extensions", {{"KHR_materials_emissive_strength", {{"emissiveStrength", 10.0}}}}},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.1, 0.1, 0.1, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}},
            },
            RenderGraphProperties{
                {"name", "GlossyTile"},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.8, 0.85, 0.9, 1.0}}, {"metallicFactor", 0.2}, {"roughnessFactor", 0.35}}},
            },
        });

        const auto gltfPath = fixtureDir / "Scene.gltf";
        {
            std::ofstream gltfOut(gltfPath, std::ios::trunc);
            gltfOut << gltf.dump(2) << '\n';
            if (!gltfOut) { return RHITestResult::fail("Failed to write Phase 4 Scene.gltf"); }
        }

        scene::SceneDocument document;
        if (!document.load(gltfPath)) {
            return RHITestResult::fail("Failed to load Phase 4 fixture: " + document.lastLoadResult().error);
        }

        std::string log;
        std::vector<std::string> cardPaths;
        for (int32_t mesh : {0, 1, 2}) {
            const auto cards = fixtureDir / ("Phase4Mesh" + std::to_string(mesh) + ".meshcards");
            if (!writeAnalyticBoxCards(cards, document, mesh, log)) {
                return RHITestResult::fail("Phase 4 writeAnalyticBoxCards: " + log);
            }
            cardPaths.push_back(cards.generic_string());
        }

        RenderGraph graph;
        if (!graph.addNode("VisibilityBufferPass", "VBuffer", {{"visualization", "none"}, {"enableClusterRtx", false}}) ||
            !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {
                {"materialBinning", false}, {"outputLinear", true},
                {"exportLumenReceivers", true}, {"exportLumenPreviousPosition", true},
                {"exportLumenSpecular", true}, {"exportLumenDiffuseAlbedo", true}}) ||
            !graph.addNode("SceneAccelerationStructurePass", "SceneAS", {
                {"AsyncComputePreferred", false}, {"accelerationStructureBackend", "auto"}}) ||
            !graph.addNode("LumenSurfaceCachePass", "SurfaceCache", {
                {"meshCardPaths", cardPaths}, {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge},
                {"shadowedLighting", true}, {"hardwareSunShadows", true},
                {"hardwarePunctualShadows", true}, {"hardwareRectShadows", true},
                {"exportDirectIrradiance", true}, {"persistentCards", true}}) ||
            !graph.addNode("LumenRadiosityPass", "Radiosity", {
                {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge}, {"persistentCards", true},
                {"maxCardsPerFrame", 18u}, {"hardwareRayTracing", true}, {"hardwareAlphaTest", true}}) ||
            !graph.addNode("LumenReSTIRGatherPass", "Gather", {
                {"maxTraceDistance", 24.0f}, {"downsampleFactor", 2u},
                {"temporalResampling", true}, {"numSpatialPasses", 2u}, {"numSpatialSamples", 4u},
                {"spatialVisibility", "hwrtFinal"}, {"upsampleMethod", "spiral"}, {"upsampleNumSamples", 12u},
                {"dynamicReprojection", true}, {"fastLightingUpdate", true},
                {"roughSpecular", true}, {"exportIndirectIrradiance", true}, {"exportResolveVariance", true},
                {"hardwareAlphaTest", true}, {"hitLighting", true}}) ||
            !graph.addNode("LumenTemporalGatherPass", "Temporal", {
                {"maxFramesAccumulated", 16u}, {"stochasticHistoryQuantization", true},
                {"dynamicReprojection", true}, {"fastLightingUpdate", true},
                {"roughSpecular", true}, {"historyFix", true},
                {"neighborhoodClamp", true}, {"neighborhoodClampGamma", 1.5f},
                {"varianceGuidedBilateral", true}}) ||
            !graph.addNode("LumenReSTIRGatherPass", "GatherNRD", {
                {"maxTraceDistance", 24.0f}, {"downsampleFactor", 1u},
                {"temporalResampling", true}, {"numSpatialPasses", 1u}, {"numSpatialSamples", 4u},
                {"spatialVisibility", "hwrtFinal"}, {"upsampleMethod", "passthrough"},
                {"dynamicReprojection", true}, {"fastLightingUpdate", true},
                {"roughSpecular", true}, {"exportNRDInputs", true},
                {"hardwareAlphaTest", true}, {"hitLighting", true}}) ||
            !graph.addNode("NRDDenoisePass", "Relax", {
                {"denoiser", "RELAX"}, {"enableValidation", false}, {"relaxConfidenceInputs", false},
                {"denoisingRange", 95.0f}, {"relaxHistoryLength", 30u}, {"relaxFastHistoryLength", 6u},
                {"relaxAtrousIterations", 5u}, {"relaxAntiFirefly", true}}) ||
            !graph.addNode("LumenNRDCompositePass", "RelaxComposite", {{"roughSpecular", true}}) ||
            !graph.addNode("SliderDebugPass", "Slider", {{"splitPosition", 0.5f}, {"orientation", "vertical"}}) ||
            !graph.addNode("FinalBlitPass", "FinalBlit")) {
            return RHITestResult::fail("Could not add Phase 4 RELAX A/B graph nodes");
        }

        const auto edge = [&](std::string_view from, std::string_view src, std::string_view to, std::string_view dst) {
            return graph.addEdge(makeRenderGraphFieldName(from, src), makeRenderGraphFieldName(to, dst));
        };
        if (!edge("VBuffer", "visibility", "Deferred", "visibility") ||
            !edge("VBuffer", "depth", "Deferred", "depth") ||
            !edge("VBuffer", "rasterInfo", "Deferred", "rasterInfo") ||
            !edge("SceneAS", "accelerationStructure", "SurfaceCache", "accelerationStructure") ||
            !edge("SceneAS", "accelerationStructure", "Radiosity", "accelerationStructure") ||
            !edge("SurfaceCache", "cards", "Radiosity", "cards") ||
            !edge("SurfaceCache", "scene", "Radiosity", "cardScene") ||
            !edge("SurfaceCache", "depth", "Radiosity", "cardDepth") ||
            !edge("SurfaceCache", "lighting", "Radiosity", "cardLighting") ||
            !edge("SurfaceCache", "normal", "Radiosity", "cardNormal") ||
            !edge("SurfaceCache", "albedo", "Radiosity", "cardAlbedo") ||
            !edge("SurfaceCache", "emissive", "Radiosity", "cardEmissive") ||
            !edge("SurfaceCache", "directIrradiance", "Radiosity", "cardDirectLighting") ||
            !edge("SurfaceCache", "cardUpdates", "Radiosity", "cardUpdates") ||
            // Side A: Gather (ds=2 spiral) -> Temporal
            !edge("SceneAS", "accelerationStructure", "Gather", "accelerationStructure") ||
            !edge("SurfaceCache", "cards", "Gather", "cards") ||
            !edge("SurfaceCache", "scene", "Gather", "cardScene") ||
            !edge("SurfaceCache", "depth", "Gather", "cardDepth") ||
            !edge("Radiosity", "lighting", "Gather", "cardLighting") ||
            !edge("Deferred", "lumenPosition", "Gather", "position") ||
            !edge("Deferred", "lumenNormal", "Gather", "normal") ||
            !edge("Deferred", "lumenDiffuse", "Gather", "diffuse") ||
            !edge("Deferred", "color", "Gather", "directColor") ||
            !edge("Deferred", "lumenPreviousPosition", "Gather", "previousPosition") ||
            !edge("Deferred", "lumenSpecular", "Gather", "specular") ||
            !edge("Gather", "indirectIrradiance", "Temporal", "currentIndirectDiffuse") ||
            !edge("Gather", "roughSpecular", "Temporal", "currentRoughSpecular") ||
            !edge("Gather", "resolveVariance", "Temporal", "resolveVariance") ||
            !edge("Deferred", "lumenPosition", "Temporal", "position") ||
            !edge("Deferred", "lumenNormal", "Temporal", "normal") ||
            !edge("Deferred", "color", "Temporal", "directColor") ||
            !edge("Deferred", "lumenPreviousPosition", "Temporal", "previousPosition") ||
            !edge("Deferred", "lumenDiffuseAlbedo", "Temporal", "diffuseAlbedo") ||
            // Side B: GatherNRD (ds=1 passthrough) -> Relax -> RelaxComposite
            !edge("SceneAS", "accelerationStructure", "GatherNRD", "accelerationStructure") ||
            !edge("SurfaceCache", "cards", "GatherNRD", "cards") ||
            !edge("SurfaceCache", "scene", "GatherNRD", "cardScene") ||
            !edge("SurfaceCache", "depth", "GatherNRD", "cardDepth") ||
            !edge("Radiosity", "lighting", "GatherNRD", "cardLighting") ||
            !edge("Deferred", "lumenPosition", "GatherNRD", "position") ||
            !edge("Deferred", "lumenNormal", "GatherNRD", "normal") ||
            !edge("Deferred", "lumenDiffuse", "GatherNRD", "diffuse") ||
            !edge("Deferred", "color", "GatherNRD", "directColor") ||
            !edge("Deferred", "lumenPreviousPosition", "GatherNRD", "previousPosition") ||
            !edge("Deferred", "lumenSpecular", "GatherNRD", "specular") ||
            !edge("GatherNRD", "nrdNoisyDiffuse", "Relax", "noisyDiffuse") ||
            !edge("GatherNRD", "nrdNoisySpecular", "Relax", "noisySpecular") ||
            !edge("GatherNRD", "nrdNormalRoughness", "Relax", "normalRoughness") ||
            !edge("GatherNRD", "nrdMotionVectors", "Relax", "motionVectors") ||
            !edge("GatherNRD", "nrdViewZ", "Relax", "viewZ") ||
            !edge("Relax", "denoisedDiffuse", "RelaxComposite", "denoisedDiffuse") ||
            !edge("Relax", "denoisedSpecular", "RelaxComposite", "denoisedSpecular") ||
            !edge("Deferred", "lumenPosition", "RelaxComposite", "position") ||
            !edge("Deferred", "lumenDiffuse", "RelaxComposite", "diffuse") ||
            !edge("Deferred", "color", "RelaxComposite", "directColor") ||
            // Presentation
            !edge("Temporal", "color", "Slider", "sourceA") ||
            !edge("RelaxComposite", "color", "Slider", "sourceB") ||
            !edge("Slider", "color", "FinalBlit", "source") ||
            !graph.markOutput("FinalBlit.color") ||
            !graph.markOutput("Temporal.indirectDiffuse") ||
            !graph.markOutput("RelaxComposite.indirectDiffuse")) {
            return RHITestResult::fail("Could not wire Phase 4 RELAX A/B comparison graph");
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = false, .visible = true});
        environment::WorldEnvironment env;
        env.source = environment::EnvironmentSource::HDRI;
        env.astronomy.mode = environment::AstronomyMode::Manual;
        env.moon.enabled = false;
        env.sun.enabled = true;
        env.sun.direction = {0.25f, -0.8f, 0.545f};
        env.sun.illuminance = 3.0f;
        if (!world.setWorldEnvironment(env) || !world.setLighting(scene::LightingSettings{})) {
            return RHITestResult::fail("Could not configure Phase 4 lighting");
        }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.2f, 0.35f, -3.2f};
        camera.center = {0.0f, 0.30f, 1.6f};
        camera.up = {0.0f, 1.0f, 0.0f};
        camera.fovDegrees = 60.0f;
        camera.nearPlane = 0.05f;
        camera.farPlane = 48.0f;
        camera.orthographic = false;
        if (!view.setCamera(camera) || !view.setRenderResolution(kAtlasEdge, kAtlasEdge)) {
            return RHITestResult::fail("Invalid Phase 4 perspective camera");
        }
        view.setTemporalJitter(true);

        HistoryResourceManager history;
        if (!history.initialize(gpu)) { return RHITestResult::fail("Could not initialize Phase 4 history"); }

        CardUpdateInspector inspector;
        const auto makeCaptureBatch = [&]() {
            return debug::DebugValue{{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
                {{"pass", "Deferred"}, {"resources", debug::DebugValue::array({
                    cardAtlasCapture("Deferred.lumenPosition"),
                    cardAtlasCapture("Deferred.color")})}},
                {{"pass", "Temporal"}, {"resources", debug::DebugValue::array({
                    cardAtlasCapture("Temporal.indirectDiffuse"),
                    cardAtlasCapture("Temporal.color")})}},
                {{"pass", "RelaxComposite"}, {"resources", debug::DebugValue::array({
                    cardAtlasCapture("RelaxComposite.indirectDiffuse"),
                    cardAtlasCapture("RelaxComposite.color")})}},
                {{"pass", "Slider"}, {"resources", debug::DebugValue::array({
                    cardAtlasCapture("Slider.color")})}},
            })}}}};
        };

        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        if (!executor.compile(gpu, graph, kAtlasEdge, kAtlasEdge, RenderGraphCompileOptions{.enableDebugReadback = true}, log)) {
            return RHITestResult::fail("Phase 4 RELAX A/B compile failed: " + log);
        }

        const RenderGraphSubmitDesc submit{.graphicsQueue = gpu.getQueue(QueueType::Graphics),
            .historyResources = &history, .recordingWorkerLimit = 1};

        struct FrameMetrics {
            uint64_t skyPixels = 0;
            uint64_t geomPixels = 0;
            double meanLumaA = 0.0;
            double meanLumaB = 0.0;
            double maxSkyErrA = 0.0;
            double maxSkyErrB = 0.0;
        };

        const auto runFrame = [&](bool verifyMetrics, FrameMetrics& out, std::string_view label) -> std::string {
            inspector.request = makeCaptureBatch();
            inspector.response = debug::DebugValue{};
            if (const auto r = executor.execute(submit); !r) {
                return std::string(label) + ": execute failed (" + std::string(resultToString(r)) + ")";
            }
            if (!executor.waitForSubmittedWork()) {
                return std::string(label) + ": waitForSubmittedWork failed";
            }
            inspector.runtime.poll();
            if (inspector.response.value("status", "") != "ok") {
                return std::string(label) + ": readback failed (" + inspector.response.dump() + ")";
            }
            if (!verifyMetrics) { return {}; }
            const auto& jobs = inspector.response.at("result").at("jobs");
            if (jobs.size() != 4u) { return std::string(label) + ": expected 4 capture jobs"; }
            const auto getCap = [&](size_t jobIdx) {
                return inspector.runtime.core().completedCapture(jobs.at(jobIdx).at("job").get<std::string>());
            };
            const auto defCap = getCap(0u);
            const auto tmpCap = getCap(1u);
            const auto rlxCap = getCap(2u);
            const auto sldCap = getCap(3u);
            if (!defCap || !tmpCap || !rlxCap || !sldCap ||
                defCap->artifacts.size() != 2u || tmpCap->artifacts.size() != 2u ||
                rlxCap->artifacts.size() != 2u || sldCap->artifacts.size() != 1u) {
                return std::string(label) + ": incomplete capture artifacts";
            }
            const size_t bytesF32 = kAtlasPixels * 16u;
            const size_t bytesF16 = kAtlasPixels * 8u;
            if (defCap->artifacts[0].bytes.size() != bytesF32 || defCap->artifacts[1].bytes.size() != bytesF32 ||
                tmpCap->artifacts[0].bytes.size() != bytesF16 || tmpCap->artifacts[1].bytes.size() != bytesF32 ||
                rlxCap->artifacts[0].bytes.size() != bytesF16 || rlxCap->artifacts[1].bytes.size() != bytesF32 ||
                sldCap->artifacts[0].bytes.size() != bytesF32) {
                return std::string(label) + ": readback byte size mismatch";
            }

            const auto& posBytes = defCap->artifacts[0].bytes;
            const auto& dirBytes = defCap->artifacts[1].bytes;
            const auto& giABytes = tmpCap->artifacts[0].bytes;
            const auto& colABytes = tmpCap->artifacts[1].bytes;
            const auto& giBBytes = rlxCap->artifacts[0].bytes;
            const auto& colBBytes = rlxCap->artifacts[1].bytes;
            const auto& sldBytes = sldCap->artifacts[0].bytes;

            out = {};
            double sumA = 0.0, sumB = 0.0;
            uint64_t nonFinite = 0, negative = 0;
            for (size_t p = 0; p < kAtlasPixels; ++p) {
                const auto pos = readSurfaceValue<std::array<float, 4>>(posBytes, p);
                const auto dir = readSurfaceValue<std::array<float, 4>>(dirBytes, p);
                const auto giAHalf = readSurfaceValue<std::array<uint16_t, 4>>(giABytes, p);
                const auto giBHalf = readSurfaceValue<std::array<uint16_t, 4>>(giBBytes, p);
                const auto colA = readSurfaceValue<std::array<float, 4>>(colABytes, p);
                const auto colB = readSurfaceValue<std::array<float, 4>>(colBBytes, p);
                const auto sld = readSurfaceValue<std::array<float, 4>>(sldBytes, p);

                const std::array<float, 3> giA{halfToFloat(giAHalf[0]), halfToFloat(giAHalf[1]), halfToFloat(giAHalf[2])};
                const std::array<float, 3> giB{halfToFloat(giBHalf[0]), halfToFloat(giBHalf[1]), halfToFloat(giBHalf[2])};
                for (size_t c = 0; c < 3; ++c) {
                    if (!std::isfinite(giA[c]) || !std::isfinite(giB[c]) ||
                        !std::isfinite(colA[c]) || !std::isfinite(colB[c]) || !std::isfinite(sld[c])) {
                        ++nonFinite;
                    }
                    if (giA[c] < -1e-4f || giB[c] < -1e-4f || colA[c] < -1e-4f || colB[c] < -1e-4f) {
                        ++negative;
                    }
                }
                if (pos[3] <= 0.0f) {
                    ++out.skyPixels;
                    for (size_t c = 0; c < 3; ++c) {
                        out.maxSkyErrA = std::max(out.maxSkyErrA, std::max<double>(std::abs(giA[c]), std::abs(colA[c] - dir[c])));
                        out.maxSkyErrB = std::max(out.maxSkyErrB, std::max<double>(std::abs(giB[c]), std::abs(colB[c] - dir[c])));
                    }
                } else {
                    ++out.geomPixels;
                    const double lumaA = 0.2126 * std::max<double>(giA[0], 0.0) +
                        0.7152 * std::max<double>(giA[1], 0.0) + 0.0722 * std::max<double>(giA[2], 0.0);
                    const double lumaB = 0.2126 * std::max<double>(giB[0], 0.0) +
                        0.7152 * std::max<double>(giB[1], 0.0) + 0.0722 * std::max<double>(giB[2], 0.0);
                    sumA += lumaA;
                    sumB += lumaB;
                }
            }
            if (nonFinite > 0 || negative > 0) {
                return std::format("{}: nonFinite={} negative={}", label, nonFinite, negative);
            }
            if (out.skyPixels < 1000u || out.geomPixels < 2000u) {
                return std::format("{}: unexpected scene coverage sky={} geom={}", label, out.skyPixels, out.geomPixels);
            }
            out.meanLumaA = sumA / double(out.geomPixels);
            out.meanLumaB = sumB / double(out.geomPixels);
            if (out.maxSkyErrA > 1e-3 || out.maxSkyErrB > 1e-3) {
                return std::format("{}: sky preservation failed (maxSkyErrA={:.6f} maxSkyErrB={:.6f})",
                    label, out.maxSkyErrA, out.maxSkyErrB);
            }
            if (!(out.meanLumaA > 0.05) || !(out.meanLumaB > 0.05)) {
                return std::format("{}: dark GI output (meanLumaA={:.4f} meanLumaB={:.4f})",
                    label, out.meanLumaA, out.meanLumaB);
            }
            return {};
        };

        FrameMetrics unused{}, staticM{}, motionM{}, cutM{};
        // Frames 0..2: static convergence with temporal jitter enabled.
        if (auto err = runFrame(false, unused, "Phase 4 Frame 0"); !err.empty()) { return RHITestResult::fail(err); }
        if (auto err = runFrame(false, unused, "Phase 4 Frame 1"); !err.empty()) { return RHITestResult::fail(err); }
        if (auto err = runFrame(true, staticM, "Phase 4 Frame 2 static"); !err.empty()) { return RHITestResult::fail(err); }

        // Frames 3..4: smooth camera translation exercising live viewConstants previous camera + NRD motion vectors.
        camera.eye = {0.45f, 0.35f, -3.15f};
        camera.center = {0.20f, 0.30f, 1.6f};
        if (!view.setCamera(camera)) { return RHITestResult::fail("Phase 4 Frame 3 camera update failed"); }
        if (auto err = runFrame(false, unused, "Phase 4 Frame 3 motion"); !err.empty()) { return RHITestResult::fail(err); }

        camera.eye = {0.70f, 0.35f, -3.10f};
        camera.center = {0.40f, 0.30f, 1.6f};
        if (!view.setCamera(camera)) { return RHITestResult::fail("Phase 4 Frame 4 camera update failed"); }
        if (auto err = runFrame(true, motionM, "Phase 4 Frame 4 motion"); !err.empty()) { return RHITestResult::fail(err); }

        // Frame 5: camera cut resetting NRD RELAX + LumenTemporalGatherPass + ReSTIR histories cleanly.
        camera.eye = {-0.45f, 0.40f, -3.05f};
        camera.center = {-0.15f, 0.30f, 1.6f};
        if (!view.setCamera(camera)) { return RHITestResult::fail("Phase 4 Frame 5 camera update failed"); }
        view.cameraCut();
        if (auto err = runFrame(true, cutM, "Phase 4 Frame 5 cut"); !err.empty()) { return RHITestResult::fail(err); }

        const double staticRatio = staticM.meanLumaB / std::max(staticM.meanLumaA, 1e-6);
        const double motionRatio = motionM.meanLumaB / std::max(motionM.meanLumaA, 1e-6);
        const double cutRatio = cutM.meanLumaB / std::max(cutM.meanLumaA, 1e-6);
        if (staticRatio < 0.45 || staticRatio > 2.2 ||
            motionRatio < 0.45 || motionRatio > 2.2 ||
            cutRatio < 0.35 || cutRatio > 2.8) {
            return RHITestResult::fail(std::format(
                "Phase 4 Side A vs Side B mean GI energy diverged: static(A={:.4f}, B={:.4f}, ratio={:.3f}) "
                "motion(A={:.4f}, B={:.4f}, ratio={:.3f}) cut(A={:.4f}, B={:.4f}, ratio={:.3f})",
                staticM.meanLumaA, staticM.meanLumaB, staticRatio,
                motionM.meanLumaA, motionM.meanLumaB, motionRatio,
                cutM.meanLumaA, cutM.meanLumaB, cutRatio));
        }

        if (validation.failed()) {
            return RHITestResult::fail("Phase 4 RELAX A/B Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass(std::format(
            "HWRT Phase 4 ReSTIR vs NRD RELAX A/B verified (sample graph valid; 6 frames w/ jitter, motion & cut; "
            "static A={:.3f}/B={:.3f} [{:.2f}x], motion A={:.3f}/B={:.3f} [{:.2f}x], cut A={:.3f}/B={:.3f} [{:.2f}x]; "
            "sky={} geom={}; 0 VUIDs).",
            staticM.meanLumaA, staticM.meanLumaB, staticRatio,
            motionM.meanLumaA, motionM.meanLumaB, motionRatio,
            cutM.meanLumaA, cutM.meanLumaB, cutRatio,
            staticM.skyPixels, staticM.geomPixels));
#endif
    }
};

METALLIC_REGISTER_RHI_TEST(LumenHWRTReSTIRNRDRelaxABCompareTest);

// Validates LumenTranslucencyVolumePass inline RayQuery HWRT integration:
// 1. sponza_technology_showcase_hwrt.metallic_graph.json loads/validates with zero GlobalDistanceFieldPagesPass
//    nodes and wires VBuffer.accelerationStructure -> TranslucencyVolume.accelerationStructure (HWRT + AlphaTest).
// 2. Rejects invalid hardwareAlphaTest=true when hardwareRayTracing=false.
// 3. Executes zero-GDF HWRT LumenTranslucencyVolumePass on a non-CLAS pure-Khronos VkDevice (StandardTriangles
//    fallback), verifying Tier B alpha-mask cutout transmission, temporal reprojection blending, and cameraCut reset
//    with zero Vulkan validation errors.
class LumenTranslucencyVolumeHWRTTest final : public RHITest {
public:
    LumenTranslucencyVolumeHWRTTest()
    {
        name = "lumen_translucency_volume_hwrt";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;

        // 1. Validate shipped Sponza HWRT showcase graph is zero-GDF and wires HWRT TranslucencyVolume.
        {
            const std::filesystem::path graphPath =
                std::filesystem::path(PROJECT_SOURCE_DIR) / "Pipelines/Samples/sponza_technology_showcase_hwrt.metallic_graph.json";
            RenderGraph sampleGraph;
            std::string graphLog;
            if (!loadRenderGraphFromFile(graphPath, sampleGraph, graphLog) || !sampleGraph.validate(graphLog)) {
                return RHITestResult::fail("sponza_technology_showcase_hwrt failed validation: " + graphLog);
            }
            for (const auto& node : sampleGraph.nodes()) {
                if (node.type == "GlobalDistanceFieldPagesPass") {
                    return RHITestResult::fail("sponza_technology_showcase_hwrt must not contain GlobalDistanceFieldPagesPass");
                }
            }
            const auto* tvNode = sampleGraph.findNode("TranslucencyVolume");
            if (!tvNode || tvNode->type != "LumenTranslucencyVolumePass" ||
                !tvNode->properties.value("hardwareRayTracing", false) ||
                !tvNode->properties.value("hardwareAlphaTest", false) ||
                !tvNode->properties.value("temporalReprojection", false) ||
                tvNode->properties.value("directionAmortization", 1) != 3 ||
                tvNode->properties.value("maxTraceDistance", 200.0) != 40.0) {
                return RHITestResult::fail(
                    "sponza_technology_showcase_hwrt TranslucencyVolume must enable HWRT, alphaTest, temporalReprojection, directionAmortization=3, maxTraceDistance=40");
            }
            const auto* stNode = sampleGraph.findNode("ScreenTrace");
            const auto* reflNode = sampleGraph.findNode("Reflections");
            const auto* defNode = sampleGraph.findNode("Deferred");
            if (!stNode || !stNode->properties.value("zeroCopyHistory", false) ||
                !reflNode || reflNode->properties.value("screenTraceHistoryProducer", std::string{}) != "Temporal" ||
                !reflNode->properties.value("fastHardwarePath", false) ||
                !defNode || defNode->properties.value("exportLumenPosition", true) ||
                defNode->properties.value("exportLumenDiffuse", true) ||
                defNode->properties.value("exportLumenPreviousPosition", false)) {
                return RHITestResult::fail(
                    "sponza_technology_showcase_hwrt must enable Wave E4/F (zeroCopyHistory, fastHardwarePath, and slimmed Deferred Lumen G-Buffer)");
            }
            bool hasAsEdge = false;
            for (const auto& e : sampleGraph.edges()) {
                if (e.srcPass == "VBuffer" && e.srcField == "accelerationStructure" &&
                    e.dstPass == "TranslucencyVolume" && e.dstField == "accelerationStructure") {
                    hasAsEdge = true;
                    break;
                }
            }
            if (!hasAsEdge) {
                return RHITestResult::fail(
                    "sponza_technology_showcase_hwrt missing VBuffer.accelerationStructure -> TranslucencyVolume.accelerationStructure edge");
            }
        }

        bench::ValidationRecorder validation;
        auto device = bench::createTestDevice(context, {
            .applicationName = "Lumen Translucency Volume HWRT test",
            .enableValidation = context.enableValidation,
            .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true,
            .enableShaderObject = true,
            .enableMeshShader = true,
            .enableTaskShader = true,
            .enableTaskShaderSubgroupBallot = true,
            .enableGeometryShader = true,
            .enableSubgroupSizeControl = true,
            .enableComputeFullSubgroups = true,
            .preferredTaskSubgroupSize = 32,
            .enableRayTracingAccelerationStructure = true,
            .enableRayQuery = true,
            .enableClusterAccelerationStructure = false,
            .validationSink = validation.sink(),
        });
        if (hasError(device, Error::Unsupported)) {
            return RHITestResult::skip("lumen_translucency_volume_hwrt requires RayQuery + Mesh/Task shader device");
        }
        if (!device) { return RHITestResult::fail("Could not initialize Lumen Translucency Volume HWRT device"); }
        auto& gpu = **device;
        auto* graphicsQueue = gpu.getQueue(QueueType::Graphics);
        if (!graphicsQueue) { return RHITestResult::fail("Missing graphics queue"); }

        // 2. Reject invalid hardwareAlphaTest, directionAmortization without temporalReprojection, and zeroCopyHistory without composited.
        {
            RenderGraph badGraph;
            std::string badLog;
            if (!badGraph.addNode("LumenTranslucencyVolumePass", "BadVolume",
                    {{"hardwareRayTracing", false}, {"hardwareAlphaTest", true}}) ||
                !badGraph.markOutput("BadVolume.giAmbient")) {
                return RHITestResult::fail("Could not construct invalid-option TranslucencyVolume test graph");
            }
            RenderGraphExecutor badExecutor;
            if (badExecutor.compile(gpu, badGraph, 128, 128, badLog)) {
                return RHITestResult::fail(
                    "LumenTranslucencyVolumePass unexpectedly accepted hardwareAlphaTest=true with hardwareRayTracing=false");
            }
        }
        {
            RenderGraph badGraph;
            std::string badLog;
            if (!badGraph.addNode("LumenTranslucencyVolumePass", "BadAmortized",
                    {{"temporalReprojection", false}, {"directionAmortization", 3}}) ||
                !badGraph.markOutput("BadAmortized.giAmbient")) {
                return RHITestResult::fail("Could not construct invalid directionAmortization test graph");
            }
            RenderGraphExecutor badExecutor;
            if (badExecutor.compile(gpu, badGraph, 128, 128, badLog)) {
                return RHITestResult::fail(
                    "LumenTranslucencyVolumePass unexpectedly accepted directionAmortization=3 with temporalReprojection=false");
            }
        }
        {
            RenderGraph badGraph;
            std::string badLog;
            if (!badGraph.addNode("LumenScreenTraceSetupPass", "BadScreenTrace",
                    {{"historySource", "deferred"}, {"zeroCopyHistory", true}}) ||
                !badGraph.markOutput("BadScreenTrace.closestHZB")) {
                return RHITestResult::fail("Could not construct invalid zeroCopyHistory test graph");
            }
            RenderGraphExecutor badExecutor;
            if (badExecutor.compile(gpu, badGraph, 128, 128, badLog)) {
                return RHITestResult::fail(
                    "LumenScreenTraceSetupPass unexpectedly accepted zeroCopyHistory=true with historySource=deferred");
            }
        }
        {
            RenderGraph badGraph;
            std::string badLog;
            if (!badGraph.addNode("LumenReflectionPass", "BadFastRefl",
                    {{"hardwareRayTracing", false}, {"classifiedTracing", true}, {"traceOnly", true}, {"fastHardwarePath", true}}) ||
                !badGraph.markOutput("BadFastRefl.bilateralReflections")) {
                return RHITestResult::fail("Could not construct invalid fastHardwarePath test graph");
            }
            RenderGraphExecutor badExecutor;
            if (badExecutor.compile(gpu, badGraph, 128, 128, badLog)) {
                return RHITestResult::fail(
                    "LumenReflectionPass unexpectedly accepted fastHardwarePath=true with hardwareRayTracing=false");
            }
        }

        // 3. Build procedural zero-GDF room with warm emissive wall behind a fully transparent MASK cutout baffle.
        const auto fixtureDir = context.outputDirectory / "LumenTranslucencyVolumeHWRT";
        std::error_code fsError;
        std::filesystem::create_directories(fixtureDir, fsError);
        if (fsError) { return RHITestResult::fail("Failed to create fixture directory: " + fsError.message()); }

        struct MeshBlob {
            std::vector<float> pos;
            std::vector<float> nrm;
            std::vector<float> uv;
            std::vector<uint16_t> idx;
            std::array<float, 3> minB{};
            std::array<float, 3> maxB{};
        };
        const auto appendFace = [](MeshBlob& m,
            std::array<float, 3> p0, std::array<float, 3> p1, std::array<float, 3> p2, std::array<float, 3> p3,
            std::array<float, 3> n) {
            const uint16_t base = static_cast<uint16_t>(m.pos.size() / 3u);
            const std::array<std::array<float, 3>, 4> pts{p0, p1, p2, p3};
            constexpr std::array<std::array<float, 2>, 4> uvs{{{0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}}};
            for (size_t i = 0; i < 4; ++i) {
                m.pos.insert(m.pos.end(), pts[i].begin(), pts[i].end());
                m.nrm.insert(m.nrm.end(), n.begin(), n.end());
                m.uv.insert(m.uv.end(), uvs[i].begin(), uvs[i].end());
            }
            const std::array<uint16_t, 6> tri{
                base, uint16_t(base + 1u), uint16_t(base + 2u),
                base, uint16_t(base + 2u), uint16_t(base + 3u)};
            m.idx.insert(m.idx.end(), tri.begin(), tri.end());
        };
        const auto makeBox = [&](float xMin, float xMax, float yMin, float yMax, float zMin, float zMax) {
            MeshBlob m;
            appendFace(m, {xMin, yMin, zMin}, {xMin, yMax, zMin}, {xMax, yMax, zMin}, {xMax, yMin, zMin}, {0.0f, 0.0f, -1.0f});
            appendFace(m, {xMin, yMin, zMax}, {xMax, yMin, zMax}, {xMax, yMax, zMax}, {xMin, yMax, zMax}, {0.0f, 0.0f, 1.0f});
            appendFace(m, {xMin, yMin, zMin}, {xMin, yMin, zMax}, {xMin, yMax, zMax}, {xMin, yMax, zMin}, {-1.0f, 0.0f, 0.0f});
            appendFace(m, {xMax, yMin, zMin}, {xMax, yMax, zMin}, {xMax, yMax, zMax}, {xMax, yMin, zMax}, {1.0f, 0.0f, 0.0f});
            appendFace(m, {xMin, yMin, zMin}, {xMax, yMin, zMin}, {xMax, yMin, zMax}, {xMin, yMin, zMax}, {0.0f, -1.0f, 0.0f});
            appendFace(m, {xMin, yMax, zMin}, {xMin, yMax, zMax}, {xMax, yMax, zMax}, {xMax, yMax, zMin}, {0.0f, 1.0f, 0.0f});
            m.minB = {xMin, yMin, zMin};
            m.maxB = {xMax, yMax, zMax};
            return m;
        };

        // 0: Floor (neutral white diffuse, baked)
        // 1: BackWall (neutral white diffuse, baked)
        // 2: LeftEmitter (strong warm emissive panel, baked)
        // 3: RightWall (neutral white diffuse, baked)
        // 4: CutoutBaffle (alphaMode=MASK alpha=0.0 thin doubleSided baffle right in front of LeftEmitter, unbaked)
        const std::array<MeshBlob, 5> meshes{
            makeBox(-3.5f, 3.5f, -1.2f, -1.0f, -3.5f, 2.5f),
            makeBox(-3.5f, 3.5f, -1.0f, 2.5f, 2.1f, 2.5f),
            makeBox(-3.4f, -3.0f, -1.0f, 2.5f, -3.2f, 2.1f),
            makeBox(3.0f, 3.4f, -1.0f, 2.5f, -3.2f, 2.1f),
            makeBox(-2.65f, -2.55f, -1.0f, 2.5f, -3.2f, 2.1f),
        };

        std::vector<uint8_t> binBytes;
        const auto appendBytes = [&](const void* data, size_t bytes) -> size_t {
            while ((binBytes.size() & 3u) != 0u) { binBytes.push_back(0u); }
            const size_t offset = binBytes.size();
            const auto* ptr = static_cast<const uint8_t*>(data);
            binBytes.insert(binBytes.end(), ptr, ptr + bytes);
            return offset;
        };

        RenderGraphProperties gltf = RenderGraphProperties::object();
        gltf["asset"] = {{"version", "2.0"}};
        gltf["extensionsUsed"] = RenderGraphProperties::array({"KHR_materials_emissive_strength"});
        gltf["scene"] = 0;
        gltf["scenes"] = RenderGraphProperties::array({RenderGraphProperties{{"nodes", {0, 1, 2, 3, 4}}}});
        gltf["nodes"] = RenderGraphProperties::array({
            RenderGraphProperties{{"name", "Floor"}, {"mesh", 0}},
            RenderGraphProperties{{"name", "BackWall"}, {"mesh", 1}},
            RenderGraphProperties{{"name", "LeftEmitter"}, {"mesh", 2}},
            RenderGraphProperties{{"name", "RightWall"}, {"mesh", 3}},
            RenderGraphProperties{{"name", "CutoutBaffle"}, {"mesh", 4}},
        });
        gltf["bufferViews"] = RenderGraphProperties::array();
        gltf["accessors"] = RenderGraphProperties::array();
        gltf["meshes"] = RenderGraphProperties::array();

        for (size_t i = 0; i < meshes.size(); ++i) {
            const auto& m = meshes[i];
            const uint32_t bvBase = static_cast<uint32_t>(i * 4u);
            const size_t posBytes = m.pos.size() * sizeof(float);
            const size_t nrmBytes = m.nrm.size() * sizeof(float);
            const size_t uvBytes = m.uv.size() * sizeof(float);
            const size_t idxBytes = m.idx.size() * sizeof(uint16_t);
            const size_t posOff = appendBytes(m.pos.data(), posBytes);
            const size_t nrmOff = appendBytes(m.nrm.data(), nrmBytes);
            const size_t uvOff = appendBytes(m.uv.data(), uvBytes);
            const size_t idxOff = appendBytes(m.idx.data(), idxBytes);
            const uint32_t vertCount = static_cast<uint32_t>(m.pos.size() / 3u);

            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", posOff}, {"byteLength", posBytes}});
            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", nrmOff}, {"byteLength", nrmBytes}});
            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", uvOff}, {"byteLength", uvBytes}});
            gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", idxOff}, {"byteLength", idxBytes}});

            gltf["accessors"].push_back({{"bufferView", bvBase + 0u}, {"componentType", 5126}, {"count", vertCount},
                {"type", "VEC3"}, {"min", {m.minB[0], m.minB[1], m.minB[2]}}, {"max", {m.maxB[0], m.maxB[1], m.maxB[2]}}});
            gltf["accessors"].push_back({{"bufferView", bvBase + 1u}, {"componentType", 5126}, {"count", vertCount}, {"type", "VEC3"}});
            gltf["accessors"].push_back({{"bufferView", bvBase + 2u}, {"componentType", 5126}, {"count", vertCount}, {"type", "VEC2"}});
            gltf["accessors"].push_back({{"bufferView", bvBase + 3u}, {"componentType", 5123}, {"count", m.idx.size()}, {"type", "SCALAR"}});

            gltf["meshes"].push_back({{"primitives", RenderGraphProperties::array({RenderGraphProperties{
                {"attributes", {{"POSITION", bvBase + 0u}, {"NORMAL", bvBase + 1u}, {"TEXCOORD_0", bvBase + 2u}}},
                {"indices", bvBase + 3u},
                {"material", i},
            }})}});
        }

        const auto binPath = fixtureDir / "Scene.bin";
        {
            std::ofstream binOut(binPath, std::ios::binary | std::ios::trunc);
            binOut.write(reinterpret_cast<const char*>(binBytes.data()), static_cast<std::streamsize>(binBytes.size()));
            if (!binOut) { return RHITestResult::fail("Failed to write TranslucencyVolume HWRT Scene.bin"); }
        }
        gltf["buffers"] = RenderGraphProperties::array({
            RenderGraphProperties{{"uri", "Scene.bin"}, {"byteLength", binBytes.size()}},
        });
        gltf["materials"] = RenderGraphProperties::array({
            RenderGraphProperties{
                {"name", "FloorWhite"},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.75, 0.75, 0.75, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.9}}},
            },
            RenderGraphProperties{
                {"name", "BackWallWhite"},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.75, 0.75, 0.75, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.9}}},
            },
            RenderGraphProperties{
                {"name", "LeftWarmEmitter"},
                {"emissiveFactor", {1.0, 0.55, 0.18}},
                {"extensions", {{"KHR_materials_emissive_strength", {{"emissiveStrength", 14.0}}}}},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.1, 0.1, 0.1, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}},
            },
            RenderGraphProperties{
                {"name", "RightWallWhite"},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.75, 0.75, 0.75, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.9}}},
            },
            RenderGraphProperties{
                {"name", "CutoutScreen"},
                {"alphaMode", "MASK"},
                {"alphaCutoff", 0.5},
                {"doubleSided", true},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.05, 0.05, 0.05, 0.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}},
            },
        });

        const auto gltfPath = fixtureDir / "Scene.gltf";
        {
            std::ofstream gltfOut(gltfPath, std::ios::trunc);
            gltfOut << gltf.dump(2) << '\n';
            if (!gltfOut) { return RHITestResult::fail("Failed to write TranslucencyVolume HWRT Scene.gltf"); }
        }

        scene::SceneDocument document;
        if (!document.load(gltfPath)) {
            return RHITestResult::fail("Failed to load TranslucencyVolume HWRT fixture: " + document.lastLoadResult().error);
        }

        std::string log;
        std::vector<std::string> cardPaths;
        for (int32_t mesh : {0, 1, 2, 3}) {
            const auto cards = fixtureDir / ("TVMesh" + std::to_string(mesh) + ".meshcards");
            if (!writeAnalyticBoxCards(cards, document, mesh, log)) {
                return RHITestResult::fail("TranslucencyVolume HWRT writeAnalyticBoxCards: " + log);
            }
            cardPaths.push_back(cards.generic_string());
        }

        RenderGraph graph;
        if (!graph.addNode("VisibilityBufferPass", "VBuffer", {{"visualization", "none"}, {"enableClusterRtx", false}}) ||
            !graph.addNode("SceneAccelerationStructurePass", "SceneAS", {
                {"AsyncComputePreferred", false}, {"accelerationStructureBackend", "triangles"}}) ||
            !graph.addNode("LumenSurfaceCachePass", "SurfaceCache", {
                {"meshCardPaths", cardPaths}, {"atlasSize", kAtlasEdge}, {"tileResolution", kTileEdge},
                {"shadowedLighting", true}, {"hardwareSunShadows", true},
                {"hardwarePunctualShadows", true}, {"hardwareRectShadows", true}, {"persistentCards", true}}) ||
            !graph.addNode("LumenTranslucencyVolumePass", "VolumeNoAlpha", {
                {"gridPixelSize", 16u}, {"endDistanceMeters", 20.0f}, {"spatialFilter", true},
                {"jitter", false}, {"temporalReprojection", false},
                {"hardwareRayTracing", true}, {"hardwareAlphaTest", false}, {"hardwareRayTracingBackend", "triangles"}}) ||
            !graph.addNode("LumenTranslucencyVolumePass", "VolumeAlpha", {
                {"gridPixelSize", 16u}, {"endDistanceMeters", 20.0f}, {"maxTraceDistance", 20.0f}, {"spatialFilter", true},
                {"jitter", false}, {"temporalReprojection", true}, {"historyWeight", 0.8f},
                {"hardwareRayTracing", true}, {"hardwareAlphaTest", true}, {"hardwareRayTracingBackend", "auto"}}) ||
            !graph.addNode("LumenTranslucencyVolumePass", "VolumeAmortized", {
                {"gridPixelSize", 16u}, {"endDistanceMeters", 20.0f}, {"maxTraceDistance", 20.0f}, {"spatialFilter", true},
                {"jitter", true}, {"temporalReprojection", true}, {"historyWeight", 0.8f}, {"directionAmortization", 3},
                {"hardwareRayTracing", true}, {"hardwareAlphaTest", true}, {"hardwareRayTracingBackend", "auto"}})) {
            return RHITestResult::fail("Could not add TranslucencyVolume HWRT graph nodes");
        }

        const auto edge = [&](std::string_view from, std::string_view src, std::string_view to, std::string_view dst) {
            return graph.addEdge(makeRenderGraphFieldName(from, src), makeRenderGraphFieldName(to, dst));
        };
        const auto wireVolume = [&](std::string_view passName) {
            return edge("VBuffer", "depth", passName, "depth") &&
                edge("VBuffer", "rasterInfo", passName, "rasterInfo") &&
                edge("SceneAS", "accelerationStructure", passName, "accelerationStructure") &&
                edge("SurfaceCache", "cards", passName, "cards") &&
                edge("SurfaceCache", "scene", passName, "cardScene") &&
                edge("SurfaceCache", "depth", passName, "cardDepth") &&
                edge("SurfaceCache", "lighting", passName, "cardLighting");
        };
        if (!edge("SceneAS", "accelerationStructure", "SurfaceCache", "accelerationStructure") ||
            !wireVolume("VolumeNoAlpha") ||
            !wireVolume("VolumeAlpha") ||
            !wireVolume("VolumeAmortized") ||
            !graph.markOutput("VolumeNoAlpha.giAmbient") ||
            !graph.markOutput("VolumeAlpha.giAmbient") ||
            !graph.markOutput("VolumeAlpha.giDirectional") ||
            !graph.markOutput("VolumeAlpha.giAmbientUnfiltered") ||
            !graph.markOutput("VolumeAmortized.giAmbient") ||
            !graph.markOutput("VolumeAmortized.giAmbientUnfiltered")) {
            return RHITestResult::fail("Could not wire zero-GDF TranslucencyVolume HWRT graph");
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment env;
        env.source = environment::EnvironmentSource::HDRI;
        env.astronomy.mode = environment::AstronomyMode::Manual;
        env.sun.enabled = false;
        env.moon.enabled = false;
        if (!world.setWorldEnvironment(env) || !world.setLighting(scene::LightingSettings{})) {
            return RHITestResult::fail("Could not configure TranslucencyVolume HWRT lighting");
        }

        RenderView view;
        ViewCamera camera;
        camera.eye = {0.0f, 0.5f, -3.0f};
        camera.center = {0.0f, 0.4f, 2.0f};
        camera.up = {0.0f, 1.0f, 0.0f};
        camera.fovDegrees = 60.0f;
        camera.nearPlane = 0.05f;
        camera.farPlane = 24.0f;
        if (!view.setCamera(camera) || !view.setRenderResolution(128, 128)) {
            return RHITestResult::fail("Invalid TranslucencyVolume HWRT camera");
        }
        view.setTemporalJitter(false);

        HistoryResourceManager history;
        if (!history.initialize(gpu)) { return RHITestResult::fail("Could not initialize TranslucencyVolume HWRT history"); }

        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        if (!executor.compile(gpu, graph, 128, 128, log)) {
            return RHITestResult::fail("TranslucencyVolume HWRT compile failed: " + log);
        }

        const auto readVolumeStats = [&](const char* outputName, bool checkNonNegative, double& meanOut, std::string& errOut) -> bool {
            const auto* res = executor.outputResource(outputName);
            if (!res || !res->texture) { errOut = std::string("Missing output ") + outputName; return false; }
            const auto& td = res->desc;
            const uint64_t bytes = uint64_t(td.width) * td.height * td.depth * 8ull;
            auto rb = gpu.createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback});
            auto pool = gpu.createCommandPool(*graphicsQueue);
            auto fence = gpu.createFence(false);
            if (!rb || !pool || !fence) { errOut = "Failed to allocate 3D readback helpers"; return false; }
            auto cmd = (*pool)->createCommandBuffer();
            if (!cmd) { errOut = "Failed to create readback command buffer"; return false; }
            auto slice = (*rb)->slice({0, bytes});
            if (!slice || !(*cmd)->begin() ||
                !executor.transitionOutput(**cmd, outputName, ResourceState::TransferSource) ||
                !(*cmd)->copyTextureToBuffer({.texture = res->texture, .buffer = *slice,
                    .width = td.width, .height = td.height, .depth = td.depth})) {
                errOut = std::string("Failed to record 3D readback for ") + outputName;
                return false;
            }
            const BufferBarrierDesc hostBarrier{.buffer = rb->get(),
                .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead}};
            if (!(*cmd)->synchronize({.buffers = {&hostBarrier, 1}}) || !(*cmd)->end()) {
                errOut = "Failed to finalize readback command buffer";
                return false;
            }
            CommandBuffer* raw = cmd->get();
            if (!graphicsQueue->submit({.commandBuffers = {&raw, 1}, .signalFence = fence->get()}) ||
                !(*fence)->wait(UINT64_MAX)) {
                errOut = "Failed to wait for 3D readback";
                return false;
            }
            (*rb)->invalidate();
            const auto* words = static_cast<const uint16_t*>((*rb)->map());
            if (!words) { errOut = "Failed to map 3D readback"; return false; }
            double sum = 0.0;
            const uint64_t texels = uint64_t(td.width) * td.height * td.depth;
            for (uint64_t i = 0; i < texels; ++i) {
                const float r = halfToFloat(words[i * 4u + 0u]);
                const float g = halfToFloat(words[i * 4u + 1u]);
                const float b = halfToFloat(words[i * 4u + 2u]);
                if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) ||
                    (checkNonNegative && (r < -1e-4f || g < -1e-4f || b < -1e-4f))) {
                    (*rb)->unmap();
                    errOut = std::format("Invalid texel ({:.4f}, {:.4f}, {:.4f}) in {}", r, g, b, outputName);
                    return false;
                }
                sum += 0.2126 * std::max<double>(r, 0.0) +
                    0.7152 * std::max<double>(g, 0.0) +
                    0.0722 * std::max<double>(b, 0.0);
            }
            (*rb)->unmap();
            meanOut = texels > 0 ? sum / double(texels) : 0.0;
            return true;
        };

        const RenderGraphSubmitDesc submit{.graphicsQueue = graphicsQueue, .historyResources = &history, .recordingWorkerLimit = 1};

        // Frame 0: cold start with emitter ON behind the transparent MASK cutout baffle.
        view.cameraCut();
        if (!executor.execute(submit) || !executor.waitForSubmittedWork()) {
            return RHITestResult::fail("TranslucencyVolume HWRT Frame 0 execute failed");
        }
        double noAlpha0 = 0.0, alpha0 = 0.0, unf0 = 0.0, dir0 = 0.0;
        if (!readVolumeStats("VolumeNoAlpha.giAmbient", true, noAlpha0, log) ||
            !readVolumeStats("VolumeAlpha.giAmbient", true, alpha0, log) ||
            !readVolumeStats("VolumeAlpha.giAmbientUnfiltered", true, unf0, log) ||
            !readVolumeStats("VolumeAlpha.giDirectional", false, dir0, log)) {
            return RHITestResult::fail(log);
        }
        if (!(alpha0 > 0.15) || !(alpha0 > noAlpha0 * 3.0 + 0.05)) {
            return RHITestResult::fail(std::format(
                "HWRT TranslucencyVolume Tier B alpha-mask transmission failed (alpha0={:.4f}, noAlpha0={:.4f})",
                alpha0, noAlpha0));
        }
        if (std::abs(alpha0 - unf0) > 0.015 * std::max(unf0, 0.1)) {
            return RHITestResult::fail(std::format(
                "HWRT TranslucencyVolume Frame 0 cold-start mismatch (alpha0={:.4f}, unf0={:.4f})", alpha0, unf0));
        }

        // Frame 1: enable bright sun without cameraCut -> unfiltered jumps sharply while temporal retains ~80% history.
        env.sun.enabled = true;
        env.sun.direction = {0.25f, -0.75f, 0.612f};
        env.sun.illuminance = 40.0f;
        if (!world.setWorldEnvironment(env)) {
            return RHITestResult::fail("Could not update world sun for temporal test");
        }
        if (!executor.execute(submit) || !executor.waitForSubmittedWork()) {
            return RHITestResult::fail("TranslucencyVolume HWRT Frame 1 execute failed");
        }
        double alpha1 = 0.0, unf1 = 0.0;
        if (!readVolumeStats("VolumeAlpha.giAmbient", true, alpha1, log) ||
            !readVolumeStats("VolumeAlpha.giAmbientUnfiltered", true, unf1, log)) {
            return RHITestResult::fail(log);
        }
        const double unfDelta = unf1 - unf0;
        const double alphaDelta = alpha1 - alpha0;
        if (!(unf1 > unf0 * 1.3) || !(alphaDelta > 0.0) || !(alphaDelta < 0.55 * unfDelta)) {
            return RHITestResult::fail(std::format(
                "HWRT TranslucencyVolume Frame 1 temporal blending mismatch (alpha0={:.4f}, unf0={:.4f}, alpha1={:.4f}, unf1={:.4f})",
                alpha0, unf0, alpha1, unf1));
        }

        // Frame 2: cameraCut resets temporal history cleanly so giAmbient snaps to giAmbientUnfiltered.
        view.cameraCut();
        if (!executor.execute(submit) || !executor.waitForSubmittedWork()) {
            return RHITestResult::fail("TranslucencyVolume HWRT Frame 2 execute failed");
        }
        double alpha2 = 0.0, unf2 = 0.0, amort2 = 0.0, amortUnf2 = 0.0;
        if (!readVolumeStats("VolumeAlpha.giAmbient", true, alpha2, log) ||
            !readVolumeStats("VolumeAlpha.giAmbientUnfiltered", true, unf2, log) ||
            !readVolumeStats("VolumeAmortized.giAmbient", true, amort2, log) ||
            !readVolumeStats("VolumeAmortized.giAmbientUnfiltered", true, amortUnf2, log)) {
            return RHITestResult::fail(log);
        }
        if (std::abs(alpha2 - unf2) > 0.015 * std::max(unf2, 0.1) ||
            !(amort2 > 0.15) || std::abs(amort2 - amortUnf2) > 0.015 * std::max(amortUnf2, 0.1)) {
            return RHITestResult::fail(std::format(
                "HWRT TranslucencyVolume Frame 2 cameraCut did not reset history (alpha2={:.4f}, unf2={:.4f}, amort2={:.4f}, amortUnf2={:.4f})",
                alpha2, unf2, amort2, amortUnf2));
        }

        // Frames 3..5: run 3 full Latin-square amortization phases and confirm steady convergence near full 9-ray VolumeAlpha.
        for (int f = 0; f < 3; ++f) {
            if (!executor.execute(submit) || !executor.waitForSubmittedWork()) {
                return RHITestResult::fail("TranslucencyVolume HWRT amortized frame execute failed");
            }
        }
        double alpha5 = 0.0, amort5 = 0.0;
        if (!readVolumeStats("VolumeAlpha.giAmbient", true, alpha5, log) ||
            !readVolumeStats("VolumeAmortized.giAmbient", true, amort5, log)) {
            return RHITestResult::fail(log);
        }
        if (!(amort5 > alpha5 * 0.5 && amort5 < alpha5 * 1.8)) {
            return RHITestResult::fail(std::format(
                "HWRT TranslucencyVolume 3-frame amortized luminance diverged from 9-ray baseline (amort5={:.4f}, alpha5={:.4f})",
                amort5, alpha5));
        }

        if (validation.failed()) {
            return RHITestResult::fail("TranslucencyVolume HWRT Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass(std::format(
            "LumenTranslucencyVolumePass HWRT verified (sponza_technology_showcase_hwrt zero-GDF + E3/E4 valid; "
            "invalid options rejected; cutout alpha={:.3f} vs opaque={:.3f}; "
            "temporal {:.3f}->{:.3f} + 3-frame amortized {:.3f} vs full {:.3f}; 0 VUIDs).",
            alpha0, noAlpha0, alpha0, alpha1, amort5, alpha5));
    }
};

METALLIC_REGISTER_RHI_TEST(LumenTranslucencyVolumeHWRTTest);

} // namespace
} // namespace metallic::tests
