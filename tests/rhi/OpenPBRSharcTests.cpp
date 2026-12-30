#include "RHITest.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Material/MaterialRuntime.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutionSnapshot.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/PathTracePlan.h"
#include "Runtime/Scene/SceneDocument.h"
#include "stb/stb_image_write.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace metallic::tests {
namespace {

using Json = render::RenderGraphProperties;

void requireSharc(bool condition, const std::string& message)
{
    if (!condition) { throw std::runtime_error(message); }
}

// Open-front diffuse room: primary visibility is unchanged by caching, while
// most secondary rays hit other walls. The constant HDRI gives a cheap,
// reproducible indirect-light workload and an exact lights-off oracle.
std::filesystem::path writeSharcRoom(const std::filesystem::path& root, float metalness, float roughness)
{
    using V = std::array<float, 3>;
    std::vector<V> vertices;
    const auto quad = [&](V a, V b, V c, V d) {
        for (const V& vertex : {a, b, c, a, c, d}) { vertices.push_back(vertex); }
    };
    quad({-1,-1,-1}, {1,-1,-1}, {1,1,-1}, {-1,1,-1});
    quad({-1,-1,-1}, {-1,-1,1}, {1,-1,1}, {1,-1,-1});
    quad({-1,1,-1}, {1,1,-1}, {1,1,1}, {-1,1,1});
    quad({-1,-1,1}, {-1,-1,-1}, {-1,1,-1}, {-1,1,1});
    quad({1,-1,-1}, {1,-1,1}, {1,1,1}, {1,1,-1});
    const size_t bytes = vertices.size() * sizeof(V);
    std::ofstream binary(root / "Room.bin", std::ios::binary);
    binary.write(reinterpret_cast<const char*>(vertices.data()), std::streamsize(bytes));
    requireSharc(bool(binary), "Write SHaRC room geometry");
    Json gltf{{"asset", {{"version", "2.0"}}}, {"scene", 0},
        {"scenes", {{{"nodes", {0}}}}}, {"nodes", {{{"mesh", 0}}}},
        {"buffers", {{{"uri", "Room.bin"}, {"byteLength", bytes}}}},
        {"bufferViews", {{{"buffer", 0}, {"byteLength", bytes}}}},
        {"accessors", {{{"bufferView", 0}, {"componentType", 5126}, {"count", vertices.size()},
            {"type", "VEC3"}, {"min", {-1,-1,-1}}, {"max", {1,1,1}}}}},
        {"materials", {{{"pbrMetallicRoughness", {{"baseColorFactor", {0.6,0.5,0.4,1}},
            {"metallicFactor", metalness}, {"roughnessFactor", roughness}}}}}},
        {"meshes", {{{"primitives", {{{"attributes", {{"POSITION", 0}}}, {"material", 0}}}}}}}};
    const auto path = root / "Room.gltf";
    std::ofstream file(path);
    file << gltf.dump(2);
    requireSharc(bool(file), "Write SHaRC room scene");
    return path;
}

render::EnvironmentSettings configureRoom(render::RenderGraphPreviewRenderer& preview, render::RenderView& view,
    scene::SceneDocument& document, const std::filesystem::path& environmentPath)
{
    using namespace render;
    preview.bindRenderView(&view);
    preview.bindRuntimeScene(&document);
    auto environment = document.environment();
    environment.enabled = true; environment.visible = true; environment.path = environmentPath;
    environment.intensity = 1.0f; environment.sourceColorSpace = kACEScg;
    environment.sourceColorSpaceExplicit = true;
    preview.setEnvironment(environment);
    auto lighting = document.lighting();
    lighting.lights.clear(); lighting.autoExposure.enabled = false; lighting.exposureEV100 = 0;
    requireSharc(preview.setLighting(lighting), "Set lighting");
    environment::WorldEnvironment world;
    world.source = environment::EnvironmentSource::HDRI;
    world.sun.enabled = false; world.moon.enabled = false;
    requireSharc(preview.setWorldEnvironment(world), "Set world");
    preview.setRawReadbackEnabled(true);
    return environment;
}

using render::builtin_pass::PathTracePlan;

PathTracePlan::Options parsePathTraceOptions(const Json& properties,
    PathTracePlan::Mode mode = PathTracePlan::Mode::PathTrace)
{
    std::string log;
    const auto parsed = PathTracePlan::parse(properties, mode, 256, 128, log);
    requireSharc(bool(parsed), log);
    return *parsed;
}

TEST(PathTracePlan, ProgramIdentity)
{
    using render::SceneShaderProgram;
    const auto defaults = parsePathTraceOptions(Json::object());
    EXPECT_EQ(defaults.shaderProgram(false), SceneShaderProgram::PathTrace);
    EXPECT_TRUE(defaults.sharc && defaults.inlineComputeRoot && defaults.trustedSceneParameters);
    EXPECT_EQ(defaults.schedule, PathTracePlan::Schedule::Fused);
    EXPECT_FALSE(defaults.rayPipeline() || defaults.invocationReorder);
    EXPECT_TRUE(defaults.invocationReorderShadow);
    EXPECT_EQ(defaults, parsePathTraceOptions({{"samples", 4}, {"maxDepth", 2}, {"cacheMode", "SHaRC"}}));

    Json properties{{"bsdf", "OpenPBR"}, {"cacheMode", "off"}};
    const auto open = parsePathTraceOptions(properties);
    EXPECT_NE(open, parsePathTraceOptions({{"bsdf", "standard"}, {"cacheMode", "off"}}));
    EXPECT_EQ(open.shaderProgram(false), SceneShaderProgram::OpenPBRPathTrace);
    properties["bsdf"] = "openpbr";
    EXPECT_EQ(open, parsePathTraceOptions(properties));
    properties["exportDenoiserGuides"] = true;
    const auto single = parsePathTraceOptions(properties);
    EXPECT_TRUE(single.singleSampleGuides);
    EXPECT_EQ(single.shaderProgram(false), SceneShaderProgram::OpenPBRPathTraceGuides);
    properties["samples"] = 4;
    const auto multi = parsePathTraceOptions(properties);
    EXPECT_FALSE(multi.singleSampleGuides);
    EXPECT_NE(single, multi);
    properties["samples"] = 8;
    EXPECT_EQ(multi, parsePathTraceOptions(properties));

    const auto standardGuides = parsePathTraceOptions({{"exportDenoiserGuides", true}});
    EXPECT_EQ(standardGuides.shaderProgram(false), SceneShaderProgram::PathTraceGuides);
    EXPECT_FALSE(standardGuides.sharc || standardGuides.singleSampleGuides);
    const auto legacy = parsePathTraceOptions({{"experimentalInlineComputeRoot", false}});
    EXPECT_FALSE(legacy.inlineComputeRoot || legacy.trustedSceneParameters);
    const auto realtime = parsePathTraceOptions({}, PathTracePlan::Mode::RealtimeLighting);
    EXPECT_EQ(realtime.shaderProgram(false), SceneShaderProgram::RealtimeLighting);
    EXPECT_FALSE(realtime.sharc || realtime.inlineComputeRoot);
    const auto deferred = parsePathTraceOptions({}, PathTracePlan::Mode::VisibilityDeferred);
    EXPECT_EQ(deferred.shaderProgram(false), SceneShaderProgram::Deferred);
    EXPECT_EQ(deferred.shaderProgram(true), SceneShaderProgram::DeferredBinned);
    EXPECT_TRUE(deferred.inlineComputeRoot && deferred.trustedSceneParameters);
}

TEST(PathTracePlan, ShadowReorderChangesRayGeneration)
{
    using namespace render;
    for (const char* bsdf : {"vkGltf", "simple"}) {
        Json properties{{"bsdf", bsdf}, {"traversalBackend", "rayPipeline"}, {"cacheMode", "off"},
            {"shaderExecutionReorder", true}};
        const auto on = parsePathTraceOptions(properties);
        properties["shaderExecutionReorderShadow"] = false;
        const auto off = parsePathTraceOptions(properties);
        EXPECT_NE(on, off);
        EXPECT_TRUE(on.rayPipeline() && on.invocationReorder && on.invocationReorderShadow);
        EXPECT_FALSE(off.invocationReorderShadow || off.inlineComputeRoot);
        const auto generation = OpenPBRRayPipelineStage::RayGeneration;
        const auto withShadow = on.rayPipelineRequest(generation, {}, {});
        const auto withoutShadow = off.rayPipelineRequest(generation, {}, {});
        const std::pair<std::string, std::string> noShadow{"METALLIC_VKGLTF_SER_NO_SHADOW", "1"};
        EXPECT_EQ(std::ranges::count(withShadow.defines, noShadow), 0);
        EXPECT_EQ(std::ranges::count(withoutShadow.defines, noShadow), 1);
        for (const auto stage : {OpenPBRRayPipelineStage::Miss, OpenPBRRayPipelineStage::ClosestHit, OpenPBRRayPipelineStage::AnyHit}) {
            EXPECT_EQ(on.rayPipelineRequest(stage, {}, {}), off.rayPipelineRequest(stage, {}, {}));
        }
    }
}

TEST(PathTracePlan, MaterialTargetKeepsCacheWarningAndChecksFiber)
{
    using namespace render;
    std::string log;
    std::array<SceneMaterialData, 1> materials{};
    auto surface = MaterialGeneration::create(materials, 1, log);
    ASSERT_TRUE(surface) << log;
    MaterialBindingGeneration binding(surface, nullptr);
    const auto guides = PathTracePlan::parse({{"exportDenoiserGuides", true}}, PathTracePlan::Mode::PathTrace, 256, 128, log);
    ASSERT_TRUE(guides) << log;
    EXPECT_FALSE(guides->sharc);
    ASSERT_TRUE(guides->validateMaterialTarget(&binding, log));
    EXPECT_TRUE(log.contains("cache disabled")) << log;
    EXPECT_TRUE(hasError(guides->validateMaterialTarget(nullptr, log), Error::Unsupported));

    materials[0].rtxcrHairBaseColor[3] = 1.0f;
    auto fiber = MaterialGeneration::create(materials, 2, log);
    ASSERT_TRUE(fiber) << log;
    MaterialBindingGeneration hair(fiber, nullptr);
    EXPECT_TRUE(parsePathTraceOptions({{"bsdf", "openpbr"}}).validateMaterialTarget(&hair, log));
    for (const char* bsdf : {"vkGltf", "simple"}) {
        const auto options = parsePathTraceOptions({{"bsdf", bsdf}, {"traversalBackend", "rayPipeline"}, {"cacheMode", "off"}});
        EXPECT_TRUE(options.validateMaterialTarget(&binding, log));
        EXPECT_TRUE(hasError(options.validateMaterialTarget(&hair, log), Error::Unsupported));
        EXPECT_TRUE(log.contains("Fiber")) << log;
    }
}

TEST(PathTracePlan, GroomUsesTraversalAndSchedule)
{
    scene::SceneDocument document;
    std::string log;
    Json properties{{"bsdf", "openpbr"}, {"cacheMode", "off"}, {"rayTracingPipeline", true}};
    const auto query = parsePathTraceOptions(properties);
    EXPECT_FALSE(query.useGroom(&document, log).value());
    scene::GroomInstance groom;
    groom.id = 1;
    groom.assetPath = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Strands/NativeGroom.strands.json";
    ASSERT_TRUE(document.setGroomInstance(groom));
    EXPECT_TRUE(query.useGroom(&document, log).value());
    properties["rayTracingPipeline"] = false;
    properties["traversalBackend"] = "rayPipeline";
    const auto pipeline = parsePathTraceOptions(properties);
    EXPECT_FALSE(pipeline.useGroom(&document, log).value());
    properties["traversalBackend"] = "rayQuery";
    EXPECT_EQ(query, parsePathTraceOptions(properties));
    properties["rayMaterialQueue"] = true;
    const auto queue = parsePathTraceOptions(properties);
    EXPECT_TRUE(hasError(queue.useGroom(&document, log), render::Error::Unsupported));
    properties["rayMaterialQueue"] = false;
    properties["exportDenoiserGuides"] = true;
    properties["splitPrimaryGuides"] = true;
    EXPECT_FALSE(parsePathTraceOptions(properties).useGroom(&document, log).value());
    properties["splitPrimaryGuides"] = false;
    properties["wavefrontPathTrace"] = true;
    EXPECT_TRUE(parsePathTraceOptions(properties).useGroom(&document, log).value());
    ASSERT_TRUE(document.removeGroomInstance(groom.id));
    EXPECT_FALSE(query.useGroom(&document, log).value());
}

TEST(PathTracePlan, ResourceLayouts)
{
    using Layout = PathTracePlan::Layout;
    const auto layout = [](const Json& properties, bool groom = false) {
        return PathTracePlan{.options = parsePathTraceOptions(properties), .groomRayTracing = groom}.resourceLayout();
    };
    const auto scene = layout(Json::object());
    EXPECT_EQ(scene.type, Layout::Scene);
    EXPECT_EQ(scene.size, 416u);
    const auto groom = layout(Json::object(), true);
    EXPECT_EQ(groom.type, Layout::Groom);
    EXPECT_EQ(groom.size, 424u);
    EXPECT_EQ(groom.groomSegments.offset(), 416u);
    EXPECT_EQ(groom.groomMaterials.offset(), 420u);
    const auto split = layout({{"bsdf", "openpbr"}, {"splitPrimaryGuides", true}, {"exportDenoiserGuides", true}});
    EXPECT_EQ(split.type, Layout::PrimarySplit);
    EXPECT_EQ(split.size, groom.size);
    EXPECT_FALSE(split.groomSegments.valid());
    Json diagnosticProperties{{"bsdf", "openpbr"}, {"cacheMode", "off"}, {"maxDepth", 3},
        {"accumulate", false}, {"diagnosticPixels", {{1u, 2u}}}};
    const auto diagnostic = layout(diagnosticProperties);
    EXPECT_EQ(diagnostic.type, Layout::Diagnostic);
    EXPECT_EQ(diagnostic.size, groom.size);
    EXPECT_FALSE(diagnostic.groomSegments.valid());
    const auto selected = parsePathTraceOptions(diagnosticProperties);
    diagnosticProperties["diagnosticPixels"] = {{2u, 1u}};
    EXPECT_NE(selected, parsePathTraceOptions(diagnosticProperties));
    diagnosticProperties["diagnosticPixels"] = nullptr;
    std::string log;
    const auto invalid = PathTracePlan::parse(diagnosticProperties, PathTracePlan::Mode::PathTrace, 256, 128, log);
    EXPECT_TRUE(render::hasError(invalid, render::Error::InvalidArgument));
    const Json wavefront{{"bsdf", "openpbr"}, {"exportDenoiserGuides", true}, {"wavefrontPathTrace", true}};
    EXPECT_FALSE(layout(wavefront).groomSegments.valid());
    const auto waveGroom = layout(wavefront, true);
    EXPECT_EQ(waveGroom.type, Layout::Wavefront);
    EXPECT_EQ(waveGroom.size, 448u);
    EXPECT_EQ(waveGroom.groomSegments.offset(), 440u);
    EXPECT_EQ(waveGroom.groomMaterials.offset(), 444u);
    const auto queue = layout({{"bsdf", "openpbr"}, {"cacheMode", "off"}, {"rayMaterialQueue", true}});
    EXPECT_EQ(queue.type, Layout::RayMaterialQueue);
    EXPECT_EQ(queue.size, 464u);
}

TEST(PathTracePlan, PrepareRejectsInvalidSchedules)
{
    using namespace render;
    auto pass = builtin_pass::createScenePathTracePass();
    const auto reject = [&](const Json& properties, std::string_view reason) {
        pass->setProperties(properties);
        std::string log;
        EXPECT_TRUE(hasError(pass->prepare({}, log), Error::Unsupported)) << properties.dump();
        EXPECT_TRUE(log.contains(reason)) << log;
        log.clear();
        EXPECT_TRUE(hasError(pass->compile({}, log), Error::Unsupported)) << properties.dump();
        EXPECT_TRUE(log.contains(reason)) << log;
    };
    Json wavefront{{"bsdf", "openpbr"}, {"exportDenoiserGuides", true}, {"wavefrontPathTrace", true}, {"samples", 4}};
    reject(wavefront, "wavefrontPathTrace");
    wavefront["samples"] = 1;
    wavefront["splitPrimaryGuides"] = true;
    reject(wavefront, "wavefrontPathTrace");
    reject({{"traversalBackend", "unknown"}}, "traversalBackend");
    reject({{"shaderExecutionReorderShadow", false}}, "shaderExecutionReorderShadow");
    reject({{"bsdf", "openpbr"}, {"traversalBackend", "rayPipeline"}}, "cacheMode=off");
    reject({{"bsdf", "openpbr"}, {"rayMaterialQueue", true}, {"cacheMode", "off"},
        {"rayMaterialQueueCapacity", 4194241}}, "rayMaterialQueueCapacity");
}

TEST(PathTracePlan, ShippedGraphs)
{
    size_t count = 0;
    for (const auto* folder : {"Pipelines", "LookDev/MaterialSystem"}) {
        const auto root = std::filesystem::path(PROJECT_SOURCE_DIR) / folder;
        for (const auto& file : std::filesystem::recursive_directory_iterator(root)) {
            if (!file.path().filename().string().ends_with(".metallic_graph.json")) { continue; }
            SCOPED_TRACE(file.path().string());
            const auto graph = Json::parse(std::ifstream(file.path()));
            for (const auto& node : graph.at("nodes")) {
                if (node.at("type") != "ScenePathTracePass") { continue; }
                ++count;
                const auto& properties = node.at("properties");
                const auto options = parsePathTraceOptions(properties);
                EXPECT_FALSE(options.rayPipeline() || options.invocationReorder);
                EXPECT_EQ(options.schedule, PathTracePlan::Schedule::Fused);
                EXPECT_EQ(options.openPBR(), properties.value("bsdf", "standard") == "openpbr");
                EXPECT_EQ(options.sharc, properties.value("cacheMode", "sharc") == "sharc");
                EXPECT_EQ(options.exportGuides, properties.value("exportDenoiserGuides", false));
                EXPECT_EQ(options.singleSampleGuides, options.exportGuides && properties.value("samples", 1) == 1);

                auto pass = render::builtin_pass::createScenePathTracePass();
                pass->setProperties(properties);
                EXPECT_EQ(pass->kind(), render::RenderGraphPassKind::Compute);
                const auto reflection = pass->reflect({});
                EXPECT_EQ(reflection.findField("albedo", render::RenderGraphFieldVisibility::Output) != nullptr,
                    options.exportGuides);
                const auto settings = pass->runtimeSettings();
                const auto samples = std::ranges::find(settings, "samples", &render::RenderGraphRuntimeSetting::key);
                ASSERT_NE(samples, settings.end());
                EXPECT_EQ(samples->rebuildGraph, options.exportGuides && options.openPBR());
            }
        }
    }
    EXPECT_GT(count, 0u);
    ::testing::Test::RecordProperty("pathTraceNodeCount", static_cast<int>(count));
}

class PathTraceSwitchTest : public RHITest
{
public:
    enum class Switch { BSDF, ShadowSER, GroomTraversal };
    explicit PathTraceSwitchTest(Switch selection = Switch::BSDF) : selection_(selection)
    {
        name = selection == Switch::BSDF ? "path_trace_plan_bsdf_switch" :
            selection == Switch::ShadowSER ? "path_trace_plan_shadow_ser_switch" : "path_trace_plan_groom_traversal";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        try {
            const auto root = std::filesystem::absolute(context.outputDirectory / name);
            std::filesystem::create_directories(root);
            const auto scenePath = writeSharcRoom(root, 0.0f, 0.6f);
            scene::SceneDocument document;
            requireSharc(document.load(scenePath), document.lastLoadResult().error);
            const bool ser = selection_ == Switch::ShadowSER;
            const bool groom = selection_ == Switch::GroomTraversal;
            if (groom) {
                scene::GroomInstance instance;
                instance.id = 1;
                instance.assetPath = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Strands/NativeGroom.strands.json";
                requireSharc(document.setGroomInstance(instance), "Attach test groom");
            }
            constexpr uint32_t size = 32;
            const auto environmentPath = root / "Room.hdr";
            const std::vector<float> source(16 * 8 * 3, 1.0f);
            requireSharc(stbi_write_hdr(environmentPath.string().c_str(), 16, 8, 3, source.data()) != 0, "Write HDRI");
            const auto configure = [&](RenderGraphPreviewRenderer& renderer, RenderView& view) {
                view.setRenderResolution(size, size);
                view.setCameraProperties({{"eye", {0,0,3.8}}, {"center", {0,0,-1}}, {"up", {0,1,0}},
                    {"fovDegrees", 40}, {"znear", 0.001}, {"zfar", 100}});
                configureRoom(renderer, view, document, environmentPath);
                renderer.setExecutionCaptureEnabled(true);
            };
            RenderView view;
            RenderGraphPreviewRenderer preview;
            const auto initialized = initializeSharedPreview(preview, context.enableValidation, true, false);
            if (hasError(initialized, Error::Unsupported)) { return RHITestResult::skip("Requires ray query and bindless"); }
            requireSharc(bool(initialized), "Initialize preview");
            const auto& caps = preview.device()->capabilities();
            if ((ser || groom) && !caps.rayTracingPipeline) { return RHITestResult::skip("Requires ray tracing pipeline"); }
            if (ser && !caps.rayTracingInvocationReorder) {
                return RHITestResult::skip("Requires invocation reorder");
            }
            configure(preview, view);
            RenderGraph graph;
            auto* node = graph.addNode("ScenePathTracePass", "PathTrace");
            requireSharc(node != nullptr, "Create path tracer");
            node->properties = {{"path", scenePath.string()}, {"bsdf", ser ? "vkGltf" : groom ? "openpbr" : "standard"},
                {"traversalBackend", ser ? "rayPipeline" : "rayQuery"}, {"shaderExecutionReorder", ser},
                {"cacheMode", "off"}, {"exportDenoiserGuides", false}, {"accumulate", false},
                {"samples", 1}, {"maxDepth", 3}, {"outputLinear", true}, {"diagnosticSampleFrame", 7}};
            const uint32_t id = node->id;
            graph.markOutput("PathTrace.color");
            using Kind = RenderGraphPassKind;
            const auto initialKind = ser ? Kind::RayTracing : Kind::Compute;
            const auto renderFrame = [&](RenderGraphPreviewRenderer& renderer, RenderGraph& input, Kind kind, const char* capture) {
                const auto rendered = renderer.render(input, size, size, "PathTrace.color");
                requireSharc(bool(rendered), renderer.lastLog());
                const auto snapshot = renderer.executionSnapshot();
                requireSharc(snapshot && std::ranges::any_of(snapshot->passes, [&](const auto& pass) {
                    return pass.name == "PathTrace" && pass.kind == kind &&
                        std::ranges::any_of(pass.stages, [&](const auto& stage) {
                            return stage.name == "Path trace shading" && stage.kind == kind;
                        });
                }), "Unexpected traversal pass or shading stage");
                requireSharc(renderer.readbackFormat() == Format::RGBA32Sfloat &&
                    renderer.readbackBytes().size() == size * size * 4 * sizeof(float), "Missing HDR output");
                const auto& bytes = renderer.readbackBytes();
                std::array<float, size * size * 4> rgba;
                std::memcpy(rgba.data(), bytes.data(), bytes.size());
                requireSharc(std::ranges::all_of(rgba, [](float v) { return std::isfinite(v); }), "Non-finite HDR");
                std::ofstream raw(root / capture, std::ios::binary);
                raw.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
                requireSharc(bool(raw), "Write path switch capture");
                return bytes;
            };
            const auto freshFrame = [&](RenderGraph& input, Kind kind, const char* capture) {
                RenderView referenceView;
                RenderGraphPreviewRenderer reference;
                requireSharc(bool(reference.initializeWithDevice(*preview.device())), "Initialize reference");
                configure(reference, referenceView);
                return renderFrame(reference, input, kind, capture);
            };
            if (ser) {
                // Cold and warm RT pipelines showed different rounding on fresh executors.
                // Prime both variants before the byte-exact round trip.
                RenderGraph warmup = graph;
                freshFrame(warmup, Kind::RayTracing, "cold-on.rgba32f");
                requireSharc(warmup.setNodeRuntimeProperty(id, "shaderExecutionReorderShadow", false), "Prime shadow SER");
                freshFrame(warmup, Kind::RayTracing, "cold-off.rgba32f");
            }
            // Keep all static properties fixed to exercise compiled-pass reuse.
            const auto initial = renderFrame(preview, graph, initialKind, "initial.rgba32f");
            requireSharc(renderFrame(preview, graph, initialKind, "repeat.rgba32f") == initial,
                "Unchanged path failed repeatability");
            const auto change = [&](bool original) {
                bool changed;
                if (ser) {
                    changed = graph.setNodeRuntimeProperty(id, "shaderExecutionReorderShadow", original);
                } else if (groom) {
                    changed = graph.setNodeRuntimeProperty(id, "traversalBackend", original ? "rayQuery" : "rayPipeline");
                } else {
                    changed = graph.setNodeRuntimeProperty(id, "bsdf", original ? "standard" : "openpbr");
                }
                requireSharc(changed && graph.dirty(), "Path switch did not invalidate the graph");
                const auto kind = groom && !original ? Kind::RayTracing : initialKind;
                const auto switched = renderFrame(preview, graph, kind, original ? "restored.rgba32f" : "target.rgba32f");
                const auto fresh = freshFrame(graph, kind, original ? "fresh-restored.rgba32f" : "fresh-target.rgba32f");
                requireSharc(switched == fresh, "Switched path differs from a fresh executor");
                return switched;
            };
            const auto target = change(false);
            if (selection_ == Switch::BSDF) {
                requireSharc(target != initial, "Scene does not distinguish Standard from OpenPBR");
            }
            const auto restored = change(true);
            requireSharc(restored == initial, "Restored path differs from its initial frame");
            return RHITestResult::pass("Runtime switch and round trip match fresh linear HDR byte for byte");
        } catch (const std::exception& exception) {
            return RHITestResult::fail(exception.what());
        }
    }

private:
    Switch selection_;
};

class PathTraceShadowSerSwitchTest final : public PathTraceSwitchTest
{
public:
    PathTraceShadowSerSwitchTest() : PathTraceSwitchTest(Switch::ShadowSER) {}
};

class PathTraceGroomTraversalTest final : public PathTraceSwitchTest
{
public:
    PathTraceGroomTraversalTest() : PathTraceSwitchTest(Switch::GroomTraversal) {}
};

METALLIC_REGISTER_RHI_TEST(PathTraceGroomTraversalTest);
METALLIC_REGISTER_RHI_TEST(PathTraceSwitchTest);
METALLIC_REGISTER_RHI_TEST(PathTraceShadowSerSwitchTest);

constexpr std::array<std::string_view, 7> kGuideOutputs{
    "PathTrace.albedo", "PathTrace.specularAlbedo", "PathTrace.normalRoughness",
    "PathTrace.linearDepth", "PathTrace.motionVectors", "PathTrace.specularHitDistance", "PathTrace.depth"};

class PathTraceScheduleTest final : public RHITest
{
public:
    PathTraceScheduleTest()
    {
        name = "path_trace_plan_stage_order";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        try {
            const auto root = std::filesystem::absolute(context.outputDirectory / name);
            std::filesystem::create_directories(root);
            const auto scenePath = writeSharcRoom(root, 0.0f, 0.6f);
            const auto environmentPath = root / "Room.hdr";
            const std::vector<float> source(16 * 8 * 3, 1.0f);
            requireSharc(stbi_write_hdr(environmentPath.string().c_str(), 16, 8, 3, source.data()) != 0, "Write HDRI");
            scene::SceneDocument document;
            requireSharc(document.load(scenePath), document.lastLoadResult().error);
            constexpr uint32_t width = 63, height = 47;
            using Schedule = PathTracePlan::Schedule;
            for (auto schedule : {Schedule::Fused, Schedule::SplitPrimaryGuides, Schedule::Wavefront}) {
                RenderView view;
                view.setRenderResolution(width, height);
                view.setCameraProperties({{"eye", {0,0,3.8}}, {"center", {0,0,-1}}, {"up", {0,1,0}},
                    {"fovDegrees", 40}, {"znear", 0.001}, {"zfar", 100}});
                RenderGraphPreviewRenderer preview;
                const auto initialized = initializeSharedPreview(
                    preview, context.enableValidation, true, false, context.enableValidation);
                if (hasError(initialized, Error::Unsupported)) { return RHITestResult::skip("Requires ray query and bindless"); }
                requireSharc(bool(initialized), "Initialize preview");
                if (!preview.device()->capabilities().computeSubgroupBallotArithmetic) {
                    return RHITestResult::skip("Wavefront requires subgroup ballot and arithmetic");
                }
                configureRoom(preview, view, document, environmentPath);
                preview.setExecutionCaptureEnabled(true);
                RenderGraph graph;
                auto* node = graph.addNode("ScenePathTracePass", "PathTrace");
                requireSharc(node != nullptr, "Create path tracer");
                const uint32_t id = node->id;
                // Force every lookup to miss so the same sample serves as a cache-off oracle.
                node->properties = {{"path", scenePath.string()}, {"bsdf", "openpbr"}, {"samples", 1},
                    {"maxDepth", 3}, {"diagnosticSampleFrame", 7}, {"outputLinear", true}, {"accumulate", false},
                    {"exportDenoiserGuides", true}, {"splitPrimaryGuides", schedule == Schedule::SplitPrimaryGuides},
                    {"wavefrontPathTrace", schedule == Schedule::Wavefront}, {"cacheMode", "off"},
                    {"sharc.entriesLog2", 16}, {"sharc.updateStride", 3}, {"sharc.queryMinDepth", 32}};
                graph.markOutput("PathTrace.color");
                for (auto output : kGuideOutputs) { graph.markOutput(std::string(output)); }

                const auto renderFrame = [&](std::string_view maintenance = {}) {
                    const bool cached = !maintenance.empty();
                    requireSharc(bool(preview.render(graph, width, height, "PathTrace.color")), preview.lastLog());
                    const auto snapshot = preview.executionSnapshot();
                    requireSharc(bool(snapshot), "Missing execution snapshot");
                    const auto params = std::ranges::find(snapshot->resources, "PathTrace.cacheParams",
                        &RenderGraphExecutionResourceSnapshot::name);
                    requireSharc((params != snapshot->resources.end()) == cached, "Unexpected cache parameter import");
                    std::vector<std::string> stages;
                    for (const auto& pass : snapshot->passes) {
                        if (pass.name != "PathTrace") { continue; }
                        for (const auto& stage : pass.stages) {
                            if (stage.restoreBoundary) { continue; }
                            requireSharc(stage.recorded && stage.kind == RenderGraphPassKind::Compute, stage.name);
                            stages.push_back(stage.name);
                            if (cached) {
                                const bool readsCache = stage.name == "SHaRC update" || stage.name == "SHaRC query" ||
                                    stage.name == "Path continuation" || stage.name == "Wavefront shade";
                                const auto use = std::ranges::find(stage.uses, params->id, &RenderGraphExecutionUseSnapshot::resourceId);
                                requireSharc(readsCache ? use != stage.uses.end() && use->reads && !use->writes
                                    : use == stage.uses.end(), "Unexpected cache parameters in " + stage.name);
                            }
                        }
                    }
                    std::vector<std::string> expected;
                    if (cached) {
                        expected = {std::string(maintenance), "SHaRC update", "SHaRC resolve"};
                    }
                    if (schedule == Schedule::Wavefront) {
                        expected.insert(expected.end(), {"Wavefront reset init", "Wavefront primary guides", "Wavefront shade",
                            "Wavefront reset", "Wavefront intersect", "Wavefront shade",
                            "Wavefront reset", "Wavefront intersect", "Wavefront shade"});
                    } else if (schedule == Schedule::SplitPrimaryGuides) {
                        expected.insert(expected.end(), {"Reset primary hits", "Primary guides", "Path continuation"});
                    } else {
                        expected.push_back(cached ? "SHaRC query" : "Path trace shading");
                    }
                    requireSharc(stages == expected, "Unexpected path trace stages " + Json(stages).dump());
                    requireSharc(preview.readbackFormat() == Format::RGBA32Sfloat &&
                        preview.readbackBytes().size() == width * height * 4 * sizeof(float), "Missing HDR");
                    std::vector<std::vector<std::byte>> outputs;
                    requireSharc(bool(preview.readbackOutputs(kGuideOutputs, outputs)), preview.lastLog());
                    outputs.push_back(preview.readbackBytes());
                    return outputs;
                };
                // The first frame has no previous view and always writes zero motion.
                // Compare all eight outputs with the same camera history on both sides.
                renderFrame();
                const auto off = renderFrame();
                const auto check = [&](std::string_view maintenance) {
                    const auto outputs = renderFrame(maintenance);
                    for (size_t i = 0; i < off.size(); ++i) {
                        const auto output = i < kGuideOutputs.size() ? kGuideOutputs[i] : "PathTrace.color";
                        requireSharc(outputs[i] == off[i], std::string(output) + " changed on " +
                            (maintenance.empty() ? "cache restore" : std::string(maintenance)));
                    }
                };
                requireSharc(graph.setNodeRuntimeProperty(id, "cacheMode", "sharc"), "Enable SHaRC");
                check("SHaRC clear");
                check("SHaRC stream invalidation");
                requireSharc(graph.setNodeRuntimeProperty(id, "cacheMode", "off"), "Disable SHaRC");
                check({});
            }
            return RHITestResult::pass("Fused, Split and Wavefront preserve cache stage order, HDR and guides");
        } catch (const std::exception& exception) {
            return RHITestResult::fail(exception.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(PathTraceScheduleTest);

class OpenPBRSharcTest : public RHITest
{
public:
    explicit OpenPBRSharcTest(uint32_t material = 0, bool defaultBudget = false)
        : material_(material), defaultBudget_(defaultBudget)
    {
        name = defaultBudget ? "openpbr_sharc_default_budget"
            : std::array{"openpbr_sharc_guides_and_history", "openpbr_sharc_mixed_components", "openpbr_sharc_directional_metal"}[material];
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        try {
            const auto root = std::filesystem::absolute(context.outputDirectory / name);
            std::filesystem::create_directories(root);
            const auto scenePath = writeSharcRoom(root, material_ == 2 ? 1.0f : 0.0f, material_ == 0 ? 1.0f : 0.6f);
            std::vector<float> source(16 * 8 * 3, 1.0f);
            if (material_ != 0) {
                // Angular color/energy variation exposes inappropriate reuse of
                // specular radiance from a different outgoing direction.
                for (uint32_t y = 0; y < 8; ++y) {
                    for (uint32_t x = 0; x < 16; ++x) {
                        const size_t i = (y * 16 + x) * 3;
                        source[i] = x < 8 ? 3.0f : 0.25f;
                        source[i + 1] = y < 4 ? 0.5f : 1.5f;
                        source[i + 2] = x < 8 ? 0.25f : 3.0f;
                    }
                }
            }
            const auto environmentPath = root / "Constant.hdr";
            requireSharc(stbi_write_hdr(environmentPath.string().c_str(), 16, 8, 3, source.data()) != 0, "Write HDRI");
            scene::SceneDocument document;
            requireSharc(document.load(scenePath), document.lastLoadResult().error);
            constexpr uint32_t kSize = 96, kFrames = 96;
            const uint32_t modeCount = defaultBudget_ ? 7u : 5u;
            std::vector<std::vector<double>> averages(modeCount), movingAverages(modeCount);
            std::vector<std::vector<std::vector<std::byte>>> guides(modeCount);
            const std::array labels{"Off", "NoQuery", "Query", "DiffuseOnly", "SpecularOnly",
                "OneBounceNoCache", "OneBounceCached"};
            const std::array guideNames{"albedo", "specularAlbedo", "normalRoughness", "linearDepth",
                "motionVectors", "specularHitDistance", "depth"};
            Json report = Json::object();
            for (uint32_t mode = 0; mode < averages.size(); ++mode) {
                const std::string label = labels[mode];
                const bool cacheEnabled = mode != 0 && mode != 5;
                RenderGraph graph;
                auto* node = graph.addNode("ScenePathTracePass", "PathTrace");
                requireSharc(node != nullptr, "Create path tracer");
                node->properties = {{"path", scenePath.string()}, {"bsdf", "openpbr"},
                    {"accumulate", false}, {"samples", 4}, {"maxDepth", 8}, {"outputLinear", true},
                    {"exportDenoiserGuides", true}, {"cacheMode", mode == 0 ? "off" : "sharc"},
                    {"sharc.entriesLog2", 16}, {"sharc.updateStride", 2}, {"sharc.updateMaxDepth", 8},
                    {"sharc.sceneScale", 12}, {"sharc.queryMinDepth", mode == 1 ? 32 : 1},
                    {"sharc.lobeMask", mode == 3 ? 1 : mode == 4 ? 2 : 3},
                    {"camera", {{"eye", {0,0,3.8}}, {"center", {0,0,-1}}, {"up", {0,1,0}},
                        {"fovDegrees", 40}, {"znear", 0.001}, {"zfar", 100}}}};
                if (defaultBudget_) {
                    // Off is the explicit 1-rpp, deep-path oracle. NoQuery must
                    // match it exactly using implicit sample/fallback defaults.
                    // Query additionally exercises the default depth-one lookup
                    // and independent deep training without selecting them here.
                    if (mode == 0) {
                        node->properties["samples"] = 1;
                        node->properties["maxDepth"] = 12;
                    } else {
                        for (const char* key : {"samples", "maxDepth", "cacheMode", "sharc.updateMaxDepth"}) {
                            node->properties.erase(key);
                        }
                        if (mode != 1) { node->properties.erase("sharc.queryMinDepth"); }
                    }
                    if (mode >= 5) {
                        // Both controls have only one indirect surface. Any
                        // recovered tail in mode 6 must come from deep training,
                        // because the full-resolution path cannot trace it.
                        node->properties["maxDepth"] = 2;
                        if (mode == 5) { node->properties["cacheMode"] = "off"; }
                    }
                }
                const uint32_t nodeId = node->id;
                graph.markOutput("PathTrace.color");
                for (const char* name : guideNames) { graph.markOutput("PathTrace." + std::string(name)); }
                RenderView view;
                view.setRenderResolution(kSize, kSize);
                view.setCameraProperties(node->properties.at("camera"));
                node->properties.erase("camera");
                RenderGraphPreviewRenderer preview;
                auto environment = configureRoom(preview, view, document, environmentPath);
                preview.setExecutionCaptureEnabled(true);
                const auto initialized = initializeSharedPreview(preview, context.enableValidation, true, false);
                if (hasError(initialized, Error::Unsupported)) { return RHITestResult::skip("SHaRC requires ray query and bindless"); }
                requireSharc(bool(initialized), "Initialize preview");
                auto& mean = averages[mode];
                mean.resize(kSize * kSize * 4, 0.0);
                std::vector<double> timings;
                const auto renderColor = [&] {
                    requireSharc(bool(preview.render(graph, kSize, kSize, "PathTrace.color")), preview.lastLog());
                    const auto& bytes = preview.readbackBytes();
                    requireSharc(preview.readbackFormat() == Format::RGBA32Sfloat && bytes.size() == mean.size() * sizeof(float), "HDR layout");
                    std::vector<float> values(mean.size());
                    std::memcpy(values.data(), bytes.data(), bytes.size());
                    for (float value : values) { requireSharc(std::isfinite(value) && value >= 0, "Invalid cache HDR"); }
                    return values;
                };
                const auto hasStage = [&](std::string_view name) {
                    const auto snapshot = preview.executionSnapshot();
                    if (!snapshot) { return false; }
                    for (const auto& pass : snapshot->passes) {
                        for (const auto& stage : pass.stages) { if (stage.name == name) { return true; } }
                    }
                    return false;
                };
                for (uint32_t frame = 0; frame < kFrames; ++frame) {
                    const auto values = renderColor();
                    if (cacheEnabled) {
                        requireSharc(hasStage("SHaRC update") && hasStage("SHaRC resolve") && hasStage("SHaRC query"), "Missing cache stages: " + preview.lastLog());
                        // Initial page publication and its delayed CPU feedback
                        // may invalidate cache history during streaming warmup.
                        // Once stable, only the GPU-gated invalidation remains.
                        requireSharc(hasStage("SHaRC clear") || hasStage("SHaRC stream invalidation"), "Missing streaming cache invalidation");
                        if (frame >= 32) {
                            requireSharc(!hasStage("SHaRC clear"), "Stable cache unexpectedly cleared while RR accumulation is off");
                        }
                    }
                    const auto completed = preview.collectCompletedGpuExecutionStats();
                    requireSharc(bool(completed), "Read GPU timestamps");
                    if (frame >= 32) {
                        for (size_t i = 0; i < values.size(); ++i) { mean[i] += values[i] / double(kFrames - 32); }
                        for (const auto& stats : *completed) {
                            for (const auto& pass : stats.nodes) {
                                if (pass.name == "PathTrace" && pass.gpuTimingAvailable) { timings.push_back(pass.gpuMilliseconds); }
                            }
                        }
                    }
                }
                std::vector<float> meanFloat(mean.size());
                std::transform(mean.begin(), mean.end(), meanFloat.begin(), [](double value) { return static_cast<float>(value); });
                std::ofstream hdr(root / (label + ".rgba32f"), std::ios::binary);
                hdr.write(reinterpret_cast<const char*>(meanFloat.data()), std::streamsize(meanFloat.size() * sizeof(float)));
                std::string log;
                requireSharc(saveRgba8Png(root / (label + ".png"), reinterpret_cast<const uint8_t*>(preview.pixels().data()), kSize, kSize, log), log);
                requireSharc(bool(preview.readbackOutputs(kGuideOutputs, guides[mode])), preview.lastLog());
                requireSharc(guides[mode].size() == guideNames.size(), "Missing guide outputs");
                for (const auto& bytes : guides[mode]) {
                    requireSharc(!bytes.empty(), "Missing guide bytes");
                }
                auto& movingMean = movingAverages[mode];
                movingMean.resize(mean.size(), 0.0);
                for (uint32_t frame = 0; frame < 32; ++frame) {
                    auto camera = view.camera();
                    camera.eye[0] = 0.01f * float(frame + 1);
                    camera.eye[2] = 3.8f - 0.02f * float(frame + 1);
                    view.setCamera(camera);
                    const auto values = renderColor();
                    if (cacheEnabled) { requireSharc(!hasStage("SHaRC clear"), "Camera motion discarded cache history"); }
                    for (size_t i = 0; i < values.size(); ++i) { movingMean[i] += values[i] / 32.0; }
                }
                requireSharc(saveRgba8Png(root / (label + "Moving.png"), reinterpret_cast<const uint8_t*>(preview.pixels().data()), kSize, kSize, log), log);
                if (defaultBudget_ && (mode == 0 || mode == 2)) {
                    // Runtime 1 -> 4 -> 1 must select the matching Base/Query
                    // program, including resource-only compiled-pass reuse.
                    std::vector<std::byte> primaryDepth;
                    requireSharc(bool(preview.readbackOutput("PathTrace.linearDepth", primaryDepth)), preview.lastLog());
                    for (uint32_t samples : {4u, 1u}) {
                        requireSharc(graph.setNodeRuntimeProperty(nodeId, "samples", samples), "Change camera ray count");
                        requireSharc(graph.dirty(), "Sample specialization change did not invalidate the graph");
                        renderColor();
                        requireSharc(hasStage("SHaRC query") == cacheEnabled, "Sample switch changed the cache mode");
                        std::vector<std::byte> switchedDepth;
                        requireSharc(bool(preview.readbackOutput("PathTrace.linearDepth", switchedDepth)), preview.lastLog());
                        requireSharc(switchedDepth == primaryDepth, "Sample switch changed primary depth guides");
                    }
                }
                if (cacheEnabled) {
                    // Switching components invalidates both cache partitions.
                    requireSharc(graph.setNodeRuntimeProperty(nodeId, "sharc.lobeMask", 3), "Change cached components");
                    renderColor();
                    if (mode == 3 || mode == 4) { requireSharc(hasStage("SHaRC clear"), "Component change retained stale cache"); }
                    // Changing the voxel scale must invalidate even with accumulate=false.
                    requireSharc(graph.setNodeRuntimeProperty(nodeId, "sharc.sceneScale", 24.0f), "Change grid scale");
                    renderColor();
                    requireSharc(hasStage("SHaRC clear"), "Grid change retained stale cache");
                    environment.intensity = 0;
                    preview.setEnvironment(environment);
                    const auto dark = renderColor();
                    requireSharc(hasStage("SHaRC clear"), "Environment change retained stale cache");
                    for (size_t i = 0; i < dark.size(); ++i) {
                        if (i % 4 != 3) { requireSharc(dark[i] < 1e-6f, "Stale lighting after environment disabled"); }
                    }
                    requireSharc(graph.setNodeRuntimeProperty(nodeId, "cacheMode", "off"), "Disable cache at runtime");
                    renderColor();
                    requireSharc(!hasStage("SHaRC query"), "Runtime cache switch did not select reference integrator");
                    requireSharc(graph.setNodeRuntimeProperty(nodeId, "cacheMode", "sharc"), "Enable cache at runtime");
                    renderColor();
                    requireSharc(hasStage("SHaRC clear") && hasStage("SHaRC query"), "Runtime cache switch reused stale history");
                }
                std::sort(timings.begin(), timings.end());
                report[label] = {{"gpuSamples", timings.size()}, {"pathTraceIncludingCacheMedianMs", timings.empty() ? 0.0 : timings[timings.size()/2]}};
            }
            for (size_t i = 0; i < averages[0].size(); ++i) {
                requireSharc(averages[0][i] == averages[1][i], "Cache miss path changed reference RNG or transport");
            }
            for (uint32_t mode = 1; mode < averages.size(); ++mode) {
                for (size_t i = 0; i < guideNames.size(); ++i) {
                    requireSharc(guides[0][i] == guides[mode][i], "Cache changed primary RR guide: " + std::string(guideNames[i]));
                }
            }
            bool accurate = true, queried = true;
            for (uint32_t mode = 2; mode < 5; ++mode) {
                double error = 0, magnitude = 0, referenceEnergy = 0, cacheEnergy = 0;
                for (size_t i = 0; i < averages[0].size(); ++i) {
                    if (i % 4 == 3) { continue; }
                    const double difference = averages[mode][i] - averages[0][i];
                    error += difference * difference; magnitude += averages[0][i] * averages[0][i];
                    referenceEnergy += averages[0][i]; cacheEnergy += averages[mode][i];
                }
                const double relativeRMSE = std::sqrt(error / std::max(magnitude, 1e-12));
                const double energyRatio = cacheEnergy / std::max(referenceEnergy, 1e-12);
                const char* label = labels[mode];
                report[label]["relativeRMSE"] = relativeRMSE;
                report[label]["energyRatio"] = energyRatio;
                double movingError = 0, movingMagnitude = 0;
                for (size_t i = 0; i < movingAverages[0].size(); ++i) {
                    if (i % 4 == 3) { continue; }
                    const double difference = movingAverages[mode][i] - movingAverages[0][i];
                    movingError += difference * difference;
                    movingMagnitude += movingAverages[0][i] * movingAverages[0][i];
                }
                const double movingRMSE = std::sqrt(movingError / std::max(movingMagnitude, 1e-12));
                report[label]["movingRelativeRMSE"] = movingRMSE;
                accurate &= movingRMSE < 0.3;
                accurate &= relativeRMSE < 0.25 && energyRatio > 0.85 && energyRatio < 1.15;
                // Pure metal must never use the diffuse cache. Other cases must
                // actually replace the requested component, not silently miss.
                if (material_ == 2 && mode == 3) { accurate &= error == 0.0; }
                else { queried &= relativeRMSE > 1e-5; }
            }
            report["frames"] = kFrames; report["warmupFrames"] = 32;
            report["width"] = kSize; report["height"] = kSize;
            report["guidesByteIdentical"] = true; report["cacheMissByteIdentical"] = true;
            report["defaultBudget"] = defaultBudget_;
            bool recoveredTail = true;
            if (defaultBudget_) {
                double shortEnergy = 0, cachedEnergy = 0, referenceEnergy = 0;
                for (size_t i = 0; i < averages[0].size(); ++i) {
                    if (i % 4 == 3) { continue; }
                    referenceEnergy += averages[0][i];
                    shortEnergy += averages[5][i];
                    cachedEnergy += averages[6][i];
                }
                report["oneBounceNoCacheEnergyRatio"] = shortEnergy / std::max(referenceEnergy, 1e-12);
                report["oneBounceCachedEnergyRatio"] = cachedEnergy / std::max(referenceEnergy, 1e-12);
                recoveredTail = cachedEnergy > shortEnergy * 1.01;
            }
            std::ofstream(root / "Report.json") << report.dump(2);
            requireSharc(recoveredTail, "One-bounce render did not recover a multi-bounce cache tail");
            requireSharc(queried, "No observable cache queries; test did not exercise early termination");
            requireSharc(accurate, "Cache radiance deviates from reference; see Report.json");
            return RHITestResult::pass("OpenPBR SHaRC GPU transport, cache-miss equivalence, seven exact RR guides, scale/environment invalidation; " + (root / "Report.json").string());
        } catch (const std::exception& exception) {
            return RHITestResult::fail(exception.what());
        }
    }
private:
    uint32_t material_;
    bool defaultBudget_;
};

class OpenPBRMixedSharcTest final : public OpenPBRSharcTest
{
public:
    OpenPBRMixedSharcTest() : OpenPBRSharcTest(1) {}
};
class OpenPBRMetalSharcTest final : public OpenPBRSharcTest
{
public:
    OpenPBRMetalSharcTest() : OpenPBRSharcTest(2) {}
};
class OpenPBRSharcDefaultBudgetTest final : public OpenPBRSharcTest
{
public:
    OpenPBRSharcDefaultBudgetTest() : OpenPBRSharcTest(0, true) {}
};
METALLIC_REGISTER_RHI_TEST(OpenPBRSharcTest);
METALLIC_REGISTER_RHI_TEST(OpenPBRMixedSharcTest);
METALLIC_REGISTER_RHI_TEST(OpenPBRMetalSharcTest);
METALLIC_REGISTER_RHI_TEST(OpenPBRSharcDefaultBudgetTest);

} // namespace
} // namespace metallic::tests
