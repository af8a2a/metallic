#include "RHITest.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "harness/Fixtures.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/SceneDocument.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace metallic::tests {
namespace {
using namespace render;

constexpr uint32_t kWidth = 65, kHeight = 49;
constexpr std::array<std::string_view, 6> kOutputs{
    "Cloud.scattering", "Cloud.transmittance", "Cloud.cloudDepth", "Cloud.color", "Deferred.color", "VBuffer.depth"};

template<typename T>
T checked(Result<T> result, std::string_view operation)
{
    if (!result) { throw std::runtime_error(std::string(operation) + ": " + resultToString(result)); }
    if constexpr (!std::is_void_v<T>) { return std::move(*result); }
}

struct CloudPixel {
    std::array<float, 4> scattering, color, background;
    float transmittance, cloudDepthMeters, sceneDepth;
};

CloudPixel capture(RHITestContext& context, RenderGraphExecutor& executor, HistoryResourceManager& history, Buffer& readback,
    std::string_view name, bool bottomRight)
{
    checked(executor.execute({.graphicsQueue = &context.graphicsQueue, .historyResources = &history}), "render cloud view");
    const auto& blockers = executor.executionStats().overlapBlockingPasses;
    if (std::ranges::find(blockers, "Cloud") != blockers.end()) {
        throw std::runtime_error("CloudView blocked frame overlap on the self-submitting graph");
    }
    checked(executor.waitForSubmittedWork(), std::string("wait for cloud view ") + std::string(name));
    bench::GPUCommands copy(context.graphicsQueue);
    checked(copy.initialize(context.device), "begin cloud readback");
    std::array<std::array<float, 4>, kOutputs.size()> pixel{};
    constexpr std::array<Format, kOutputs.size()> formats{Format::RGBA32Sfloat, Format::R32Sfloat,
        Format::R32Sfloat, Format::RGBA32Sfloat, Format::RGBA32Sfloat, Format::D32Sfloat};
    for (size_t i = 0; i < kOutputs.size(); ++i) {
        auto* output = executor.outputResource(kOutputs[i]);
        if (!output || output->desc.width != executor.width() || output->desc.height != executor.height() || output->desc.format != formats[i]) {
            throw std::runtime_error("Unexpected cloud view resource: " + std::string(kOutputs[i]));
        }
        checked(executor.transitionOutput(*copy.commands, kOutputs[i], ResourceState::TransferSource), "transition cloud readback");
        checked(copy.commands->copyTextureToBuffer({.texture = output->texture,
            .buffer = checked(readback.slice({i * sizeof(pixel[0]), sizeof(pixel[0])}), "cloud pixel slice"),
            .textureOffsetX = int32_t(bottomRight ? output->desc.width - 1 : output->desc.width / 2),
            .textureOffsetY = int32_t(bottomRight ? output->desc.height - 1 : output->desc.height / 2),
            .width = 1, .height = 1}), "copy cloud pixel");
    }
    const BufferBarrierDesc host{.buffer = &readback, .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::Host, AccessBits::HostRead}};
    checked(copy.commands->synchronize({.buffers = {&host, 1}}), "make cloud readback visible");
    checked(copy.submitAndWait(), "submit cloud readback");
    readback.invalidate();
    const void* data = readback.map();
    if (!data) { throw std::runtime_error("Cannot map cloud readback"); }
    std::memcpy(pixel.data(), data, sizeof(pixel));
    readback.unmap();
    return {pixel[0], pixel[3], pixel[4], pixel[1][0], pixel[2][0], pixel[5][0]};
}

class VolumetricCloudViewTest final : public RHITest {
public:
    VolumetricCloudViewTest() { name = "volumetric_cloud_view_depth_and_composite"; type = RHITestType::Rendering; }

    RHITestResult run(RHITestContext& context) override
    {
        const auto& caps = context.device.capabilities();
        if (!caps.bindlessDescriptorHeap || !caps.meshShader || !caps.taskShader || !caps.geometryShader) {
            return RHITestResult::skip("Volumetric cloud foreground test requires --rhi-realtime");
        }
        try {
            scene::SceneDocument scene;
            if (!scene.load(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/CornellBox.metallic_scene.json")) {
                return RHITestResult::fail(scene.lastLoadResult().error);
            }
            // The center ray encounters only the ceiling. An orthographic view keeps the
            // same mesh resolvable after moving it 2 km away without changing the ray.
            for (int node : {5, 6, 7}) { scene.setObjectVisible(scene.objectForNode(node).entity(), false); }
            RenderWorld world;
            world.setScene(&scene);
            world.setEnvironment({.enabled = true, .visible = true});
            environment::WorldEnvironment env;
            env.source = environment::EnvironmentSource::PhysicalAtmosphere;
            env.sun.enabled = true;
            env.sun.direction = float3(-0.6f, -0.8f, 0.0f);
            env.weather.cloudCoverage = 1.0f;
            env.weather.cloudDensity = 0.2f;
            env.weather.cloudBaseAltitudeKm = 1.0f;
            env.weather.cloudTopAltitudeKm = 3.0f;
            env.weather.noiseSeed = 27;
            if (!world.setWorldEnvironment(env)) { return RHITestResult::fail("Invalid physical cloud fixture"); }
            RenderView view;
            view.setRenderResolution(kWidth, kHeight);
            ViewCamera camera{.eye = {0, 1, 0}, .center = {0, 2, 0}, .up = {0, 0, -1},
                .farPlane = 10000.0f, .orthoHeight = 0.8f, .orthographic = true};
            if (!view.setCamera(camera)) { return RHITestResult::fail("Invalid zenith camera"); }
            RenderGraph graph;
            graph.addNode("VisibilityBufferPass", "VBuffer", {{"initialLoad", true}, {"autoLod", false},
                {"enableClusterRtx", false}, {"meshletNormalConeCull", false}, {"visualization", "none"}});
            graph.addNode("VisibilityBufferDeferredPass", "Deferred", {{"outputLinear", true}, {"independentViewClouds", true}});
            graph.addNode("VolumetricCloudViewPass", "Cloud", {{"staticAccumulation", true}, {"skySpatialFilter", true}});
            for (const std::string pin : {"visibility", "depth", "domain", "rasterInfo"}) {
                graph.addEdge("VBuffer." + pin, "Deferred." + pin);
            }
            graph.addEdge("VBuffer.depth", "Cloud.depth");
            graph.addEdge("VBuffer.rasterInfo", "Cloud.rasterInfo");
            graph.addEdge("Deferred.color", "Cloud.sceneColor");
            graph.addEdge("Deferred.cameraAerial", "Cloud.cameraAerial");
            for (auto output : kOutputs) { graph.markOutput(std::string(output)); }
            HistoryResourceManager history;
            checked(history.initialize(context.device), "initialize cloud history");
            RenderGraphExecutor executor;
            executor.bindRenderWorld(&world);
            executor.bindRenderView(&view);
            std::string log;
            if (!executor.compile(context.device, graph, kWidth, kHeight, log)) { return RHITestResult::fail(log); }
            auto readback = checked(context.device.createBuffer({.size = kOutputs.size() * sizeof(float) * 4,
                .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback}), "cloud readback");
            nlohmann::json cases;
            std::vector<std::string> cloudStages;
            constexpr std::string_view buildFarShadow = "Build cloud far-shadow voxels";
            const auto measure = [&](const std::string& name, std::string_view expectedStage = {},
                                     std::string_view traceStage = {}, bool bottomRight = false) {
                const auto sample = capture(context, executor, history, *readback, name, bottomRight);
                auto frames = checked(executor.collectCompletedGpuExecutionStats(), "read cloud reconstruction stages");
                cloudStages.clear();
                for (const auto& frame : frames) {
                    for (const auto& node : frame.nodes) {
                        if (node.name != "Cloud") { continue; }
                        for (const auto& section : node.sections) { cloudStages.emplace_back(section.name); }
                    }
                }
                for (const auto stage : {expectedStage, traceStage}) {
                    if (!stage.empty() && std::ranges::find(cloudStages, stage) == cloudStages.end()) {
                        throw std::runtime_error(name + " missing " + std::string(stage));
                    }
                }
                cases[name] = {{"scattering", sample.scattering}, {"transmittance", sample.transmittance},
                    {"cloudDepthMeters", sample.cloudDepthMeters}, {"sceneDepth", sample.sceneDepth},
                    {"background", sample.background}, {"color", sample.color}, {"stages", cloudStages}};
                for (unsigned i = 0; i < 3; ++i) {
                    const float expected = sample.scattering[i] + sample.transmittance * sample.background[i];
                    if (!std::isfinite(expected) || !std::isfinite(sample.color[i]) ||
                        std::abs(sample.color[i] - expected) > 1e-5f * std::max(std::abs(expected), 1.0f)) {
                        throw std::runtime_error("Cloud scene-linear composite mismatch: " + cases.dump());
                    }
                }
                if (std::abs(sample.scattering[3] - (1.0f - sample.transmittance)) > 1e-6f) {
                    throw std::runtime_error("Cloud coverage mismatch: " + cases.dump());
                }
                return sample;
            };
            const auto clear = measure("disabled");
            env.weather.cloudEnabled = true;
            world.setWorldEnvironment(env);
            const auto blocked = measure("ceiling-before-layer");
            float4x4 inLayer;
            inLayer.SetupByTranslation(float3(0.0f, 2000.0f, -0.05f));
            if (!scene.setNodeLocalMatrix(1, inLayer)) { return RHITestResult::fail("Could not move ceiling into clouds"); }
            world.notifySceneChanged(RenderChangeBits::Geometry);
            const auto clipped = measure("ceiling-in-layer");
            if (!scene.setObjectVisible(scene.objectForNode(1).entity(), false)) { return RHITestResult::fail("Could not open roof"); }
            world.notifySceneChanged(RenderChangeBits::Geometry);
            const auto open = measure("open-orthographic");
            const uint32_t cloudId = graph.findNode("Cloud")->id;
            const auto setSampleCount = [&](const char* key, uint32_t count) {
                if (!graph.setNodeRuntimeProperty(cloudId, key, count) || !executor.syncRuntimeProperties(graph)) {
                    throw std::runtime_error(std::string("Could not update live cloud setting ") + key);
                }
            };
            const auto setVoxelCache = [&](bool enabled) {
                if (!graph.setNodeRuntimeProperty(cloudId, "farShadowVoxelCache", enabled)) {
                    throw std::runtime_error("Could not change far-shadow voxel setting");
                }
                checked(executor.compile(context.device, graph, kWidth, kHeight, log), "recompile cloud shadow setting");
            };
            // A horizontal ray from 350 m enters this spherical cloud layer beyond 90 km.
            // Every contributing sample is outside the local lighting volume.
            ViewCamera horizon = camera;
            horizon.eye = {0, 350, 0};
            horizon.center = {0, 350, -1};
            horizon.up = {0, 1, 0};
            view.setCamera(horizon);
            const auto outsideDirect = measure("far-shadow-outside-direct");
            view.setCamera(camera);
            setVoxelCache(true);
            const auto cached = measure("far-shadow-built", buildFarShadow);
            const auto reused = measure("far-shadow-reused");
            if (std::ranges::find(cloudStages, buildFarShadow) != cloudStages.end() ||
                cached.scattering != reused.scattering || cached.scattering == open.scattering ||
                cached.transmittance != open.transmittance || cached.cloudDepthMeters != open.cloudDepthMeters) {
                throw std::runtime_error("Far-shadow cache did not reuse lighting at fixed view extinction: " + cases.dump());
            }
            const auto sunDirection = env.sun.direction;
            env.sun.direction = float3(0.8f, -0.6f, 0.0f);
            world.setWorldEnvironment(env);
            measure("far-shadow-light-changed", buildFarShadow);
            env.sun.direction = sunDirection;
            world.setWorldEnvironment(env);
            view.setCamera(horizon);
            const auto outsideCached = measure("far-shadow-outside-cached", buildFarShadow);
            if (outsideDirect.cloudDepthMeters < 90000.0f || outsideDirect.transmittance >= 1.0f ||
                outsideDirect.scattering != outsideCached.scattering) {
                throw std::runtime_error("Out-of-grid clouds did not retain direct self-shadow tracing: " + cases.dump());
            }
            horizon.eye[0] += 2048.0f;
            horizon.center[0] += 2048.0f;
            view.setCamera(horizon);
            measure("far-shadow-grid-moved", buildFarShadow);
            view.setCamera(camera);
            setSampleCount("shadowViewRaySampleMaxCount", 2);
            const auto twoCached = measure("far-shadow-two-sample-bypass");
            if (std::ranges::find(cloudStages, buildFarShadow) != cloudStages.end()) {
                throw std::runtime_error("Two shadow samples caused a redundant far-shadow build");
            }
            setVoxelCache(false);
            // Zero wind and the fixed orthographic noise phase keep the integral repeatable.
            const auto lowShadow = measure("orthographic-two-shadow-samples");
            if (twoCached.scattering != lowShadow.scattering) {
                throw std::runtime_error("Two shadow samples changed with an empty cached tail: " + cases.dump());
            }
            setSampleCount("viewRaySampleMaxCount", 2);
            const auto lowView = measure("orthographic-two-view-samples");
            if (open.transmittance != lowShadow.transmittance ||
                std::abs(open.scattering[1] - lowShadow.scattering[1]) <= 1e-5f ||
                std::abs(lowView.transmittance - lowShadow.transmittance) <= 1e-5f) {
                throw std::runtime_error("Cloud view or self-shadow samples did not affect the expected integral: " + cases.dump());
            }
            if (!graph.setNodeRuntimeProperties(cloudId, RenderGraphProperties::object()) || !executor.syncRuntimeProperties(graph)) {
                return RHITestResult::fail("Could not restore default cloud sampling");
            }
            env.weather.windSpeed = 10.0f;
            world.setWorldEnvironment(env);
            camera.orthographic = false;
            camera.eye[1] = 1800.0f;
            camera.center[1] = 1801.0f;
            view.setCamera(camera);
            constexpr std::string_view spatial = "Cloud spatial reconstruction";
            constexpr std::string_view temporal = "Cloud temporal reconstruction";
            const auto inside = measure("inside-perspective", spatial);
            for (unsigned i = 0; i < 4; ++i) {
                const auto sample = measure("static-phase-" + std::to_string(i), temporal);
                if (!(sample.transmittance < 1.0f && sample.cloudDepthMeters > 0.0f)) {
                    throw std::runtime_error("Interleaved cloud sample disappeared: " + cases.dump());
                }
            }
            camera.eye[0] += 0.25f;
            camera.center[0] += 0.25f;
            view.setCamera(camera);
            measure("translated", temporal);
            world.setEnvironmentElapsedSeconds(1.0 / 60.0);
            measure("wind-advanced", temporal);

            env.weather.windSpeed = 0.0f;
            world.setWorldEnvironment(env);
            constexpr std::string_view accumulation = "Cloud static accumulation";
            const auto sameCloud = [](const CloudPixel& a, const CloudPixel& b) {
                return a.scattering == b.scattering && a.transmittance == b.transmittance &&
                    a.cloudDepthMeters == b.cloudDepthMeters;
            };
            const auto checkStaticHistory = [&](const std::string& label, unsigned frames) {
                auto accumulated = measure(label + "-reset", spatial);
                CloudPixel firstCycle{}, fourSamples{};
                for (unsigned frame = 1; frame <= frames; ++frame) {
                    accumulated = measure(label + "-" + std::to_string(frame), accumulation);
                    if (frame == 4) { firstCycle = accumulated; }
                    if (frame == 16) { fourSamples = accumulated; }
                }
                if (accumulated.sceneDepth != 0.0f || accumulated.transmittance >= 1.0f ||
                    sameCloud(firstCycle, fourSamples) || (frames > 16 && sameCloud(fourSamples, accumulated))) {
                    throw std::runtime_error("Static cloud samples did not accumulate over open sky: " + cases.dump());
                }
                // A full checker cycle checks every subpixel refresh after convergence.
                for (unsigned frame = 0; frame < 4; ++frame) {
                    const auto held = measure(label + "-hold-" + std::to_string(frame), accumulation);
                    if (!sameCloud(held, accumulated)) {
                        throw std::runtime_error("Converged cloud history did not hold: " + cases.dump());
                    }
                }
            };
            checkStaticHistory("static-accumulation", 32);
            env.weather.cloudDetailWorldSizeKm = 7.0f;
            world.setWorldEnvironment(env);
            checkStaticHistory("static-billow-accumulation", 16);
            camera.eye[0] -= 0.25f;
            camera.center[0] -= 0.25f;
            view.setCamera(camera);
            measure("static-accumulation-camera-moved", temporal);
            camera.eye[0] += 0.25f;
            camera.center[0] += 0.25f;
            view.setCamera(camera);
            env.weather.windSpeed = 10.0f;
            env.weather.cloudDetailWorldSizeKm = 0.0f;
            world.setWorldEnvironment(env);

            // Move a small foreground ceiling into the view. Then move only the
            // camera across its edge, revealing and covering the same cloud pixel.
            float4x4 nearby;
            nearby.SetupByTranslation(float3(0.0f, 1830.0f, 0.0f));
            if (!scene.setNodeLocalMatrix(1, nearby) || !scene.setObjectVisible(scene.objectForNode(1).entity(), true)) {
                return RHITestResult::fail("Could not place the perspective foreground occluder");
            }
            world.notifySceneChanged(RenderChangeBits::Geometry);
            const auto foreground = measure("perspective-foreground");
            camera.eye[0] += 3.0f;
            camera.center[0] += 3.0f;
            view.setCamera(camera);
            const auto revealed = measure("revealed-cloud", temporal);
            camera.eye[0] -= 3.0f;
            camera.center[0] -= 3.0f;
            view.setCamera(camera);
            const auto covered = measure("covered-cloud", temporal);

            const auto setSplitIntegration = [&](bool enabled) {
                if (!graph.setNodeRuntimeProperty(cloudId, "splitNearFarIntegration", enabled)) {
                    throw std::runtime_error("Could not change split cloud integration setting");
                }
                checked(executor.compile(context.device, graph, kWidth, kHeight, log), "recompile cloud integration setting");
            };
            constexpr std::string_view nearComposite = "Cloud near integration and composite";
            setSplitIntegration(true);
            camera.eye[0] += 3.0f;
            camera.center[0] += 3.0f;
            view.setCamera(camera);
            const auto splitRevealed = measure("split-revealed-cloud", spatial, nearComposite);
            camera.eye[0] -= 3.0f;
            camera.center[0] -= 3.0f;
            view.setCamera(camera);
            const auto splitCovered = measure("split-covered-cloud", temporal, nearComposite);
            if (splitRevealed.sceneDepth != 0.0f || splitRevealed.transmittance >= 1.0f ||
                splitRevealed.cloudDepthMeters <= 0.0f || splitCovered.sceneDepth != covered.sceneDepth ||
                splitCovered.cloudDepthMeters > 32.0f) {
                throw std::runtime_error("Split cloud history leaked past the 30 m occluder: " + cases.dump());
            }
            setSplitIntegration(false);

            ViewCamera below = camera;
            below.eye[1] = 400.0f;
            below.center[1] = 399.0f;
            view.setCamera(below);
            view.cameraCut();
            const auto cut = measure("cut-below-layer", spatial);
            view.setCamera(camera);
            view.cameraCut();
            measure("cut-back", spatial);
            env.weather.cloudEnabled = false;
            world.setWorldEnvironment(env);
            const auto clearSky = measure("disabled-open-sky");
            env.weather.cloudEnabled = true;
            world.setWorldEnvironment(env);
            measure("re-enabled", spatial);
            view.setRenderResolution(kWidth + 2, kHeight + 2);
            checked(executor.compile(context.device, graph, kWidth + 2, kHeight + 2, log), "resize cloud targets");
            measure("resized", spatial);
            measure("resized-history", temporal);
            setSampleCount("viewRaySampleMaxCount", 64);
            measure("view-samples-edited", spatial);
            measure("view-samples-steady", temporal);
            setSampleCount("shadowViewRaySampleMaxCount", 4);
            measure("shadow-samples-edited", spatial);
            measure("shadow-samples-steady", temporal);

            // Look up at the same patch of sky while crossing the two shell-distance thresholds.
            if (!scene.setObjectVisible(scene.objectForNode(1).entity(), false)) { return RHITestResult::fail("Could not open roof"); }
            world.notifySceneChanged(RenderChangeBits::Geometry);
            env.weather.windSpeed = 0.0f;
            world.setWorldEnvironment(env);
            camera.fovDegrees = 2.0f;
            const auto setAltitude = [&](float meters) {
                camera.eye[1] = meters;
                camera.center[1] = meters + 1.0f;
                if (!view.setCamera(camera)) { throw std::runtime_error("Invalid cloud altitude test camera"); }
            };
            const auto checkTraceExtent = [&](uint32_t divisor) {
                const auto* trace = executor.outputResource("Cloud.traceFar");
                if (!trace || trace->desc.width != (executor.width() + divisor - 1) / divisor ||
                    trace->desc.height != (executor.height() + divisor - 1) / divisor) {
                    throw std::runtime_error("Unexpected cloud trace extent");
                }
            };
            constexpr std::string_view quarterTrace = "Cloud quarter-resolution trace";
            constexpr std::string_view halfTrace = "Cloud half-resolution trace";
            setAltitude(740.0f);
            measure("far-cloud-default", spatial, quarterTrace);
            checkTraceExtent(4);
            if (!graph.setNodeRuntimeProperty(cloudId, "highResolutionFarClouds", true) ||
                !executor.compile(context.device, graph, kWidth + 2, kHeight + 2, log)) {
                throw std::runtime_error("Could not enable high-resolution far clouds: " + log);
            }
            measure("far-cloud-high-resolution", spatial, halfTrace);
            checkTraceExtent(2);
            setAltitude(780.0f); // 220 m below the shell, retain the high-resolution history.
            measure("far-cloud-retains-high-resolution", temporal, halfTrace);
            setAltitude(820.0f);
            measure("near-cloud-resets-history", spatial, quarterTrace);
            measure("near-cloud-rebuilds-history", accumulation, quarterTrace);
            setAltitude(780.0f); // The same 220 m gap reached from near the shell retains the lower resolution.
            measure("near-cloud-retains-resolution", temporal, quarterTrace);
            setAltitude(740.0f);
            measure("far-cloud-resets-history", spatial, halfTrace);
            CloudPixel corner{};
            for (unsigned frame = 1; frame <= 36; ++frame) {
                const auto sample = measure("far-cloud-bottom-right-" + std::to_string(frame), accumulation, halfTrace, true);
                if (frame == 32) { corner = sample; }
                if (frame > 32 && !sameCloud(sample, corner)) {
                    throw std::runtime_error("Converged far cloud history changed at the bottom-right pixel");
                }
            }
            if (!(corner.sceneDepth == 0.0f && corner.transmittance < 1.0f && corner.transmittance >= 0.0f &&
                    corner.cloudDepthMeters > 0.0f && corner.scattering[1] > 0.0f)) {
                throw std::runtime_error("Far cloud missing at the bottom-right pixel: " + cases["far-cloud-bottom-right-32"].dump());
            }
            // The first 2% of this 2 km shell has zero density. After crossing the
            // base, the downward center ray exits that empty band in a few hundred
            // metres. Its endpoint projects near the previous view's cloudy horizon.
            camera.fovDegrees = 48.0f;
            camera.up = {0, 1, 0};
            const auto lookAcrossCloudBase = [&](float altitude) {
                camera.eye = {0, altitude, 0};
                camera.center = {100, altitude - 10, 0};
                if (!view.setCamera(camera)) { throw std::runtime_error("Invalid cloud base crossing camera"); }
            };
            lookAcrossCloudBase(992.5f);
            view.cameraCut();
            measure("cloud-base-approach", spatial, quarterTrace);
            for (uint32_t phase = 0; phase < 4; ++phase) {
                measure("cloud-base-approach-phase-" + std::to_string(phase), accumulation, quarterTrace);
            }
            lookAcrossCloudBase(1030.0f);
            const auto crossing = measure("cloud-base-crossing", temporal, quarterTrace);
            view.cameraCut();
            const auto freshCrossing = measure("cloud-base-crossing-fresh", spatial, quarterTrace);
            if (freshCrossing.sceneDepth != 0.0f || freshCrossing.transmittance != 1.0f ||
                crossing.transmittance != freshCrossing.transmittance || crossing.cloudDepthMeters != 0.0f) {
                return RHITestResult::fail("A clear ray retained distant cloud history on crossing the base: " +
                    cases["cloud-base-crossing"].dump() + " vs " + cases["cloud-base-crossing-fresh"].dump());
            }
            std::ofstream(context.outputDirectory / "VolumetricCloudView.json") << cases.dump(2);
            const auto identity = [](const CloudPixel& p) {
                return p.transmittance == 1 && p.cloudDepthMeters == 0 && p.scattering == std::array<float, 4>{} && p.color == p.background;
            };
            if (!identity(clear) || !identity(clearSky) || !identity(blocked) || !identity(cut) ||
                !identity(foreground) || !identity(covered) || !(foreground.sceneDepth > 0 && covered.sceneDepth > 0 &&
                    revealed.sceneDepth == 0 && revealed.transmittance < 1.0f) || !(blocked.sceneDepth > clipped.sceneDepth &&
                    clipped.sceneDepth > 0 && open.sceneDepth == 0 && inside.sceneDepth == 0)) {
                return RHITestResult::fail("Cloud bypass or foreground depth clipping failed: " + cases.dump());
            }
            if (!(clipped.cloudDepthMeters >= 998 && clipped.cloudDepthMeters < 2000 &&
                    open.cloudDepthMeters >= 998 && open.cloudDepthMeters < 3000 &&
                    clipped.transmittance < 1 && clipped.transmittance > open.transmittance + 0.01f &&
                    open.transmittance >= 0 && open.scattering[1] > 0 &&
                    inside.cloudDepthMeters > 0 && inside.cloudDepthMeters <= 1201 && inside.transmittance < 1 &&
                    inside.transmittance >= 0 && inside.scattering[1] > 0)) {
                return RHITestResult::fail("Cloud transmission, in-scattering or representative depth outside layer: " + cases.dump());
            }
            return RHITestResult::pass("Verified cloud L/T/depth, static accumulation and foreground clipping");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(VolumetricCloudViewTest);

} // namespace
} // namespace metallic::tests
