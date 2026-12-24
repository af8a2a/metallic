#include "RHITest.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Environment/CloudNeuralResources.h"
#include "Runtime/Render/Environment/VolumetricCloudViewParameters.h"
#include "harness/Fixtures.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/SceneDocument.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <utility>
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
            // Freeze wall-clock environment stepping so explicit setEnvironmentElapsedSeconds() checks are 100% deterministic.
            executor.subsystemHost()->setFixedEnvironmentStepSeconds(0.0);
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

using CloudNeuralEnvLutTexels = std::array<std::array<float, 4>, kCloudNeuralEnvLutWidth>;

struct CloudFrame {
    std::vector<std::array<float, 4>> scattering;
    std::vector<std::array<float, 4>> color;
    std::vector<std::array<float, 4>> background;
    std::vector<float> transmittance;
};

CloudFrame captureCloudFrame(RHITestContext& context, RenderGraphExecutor& executor, HistoryResourceManager& history,
    Buffer& readback, std::string_view name)
{
    checked(executor.execute({.graphicsQueue = &context.graphicsQueue, .historyResources = &history}), "render cloud frame");
    const auto& blockers = executor.executionStats().overlapBlockingPasses;
    if (std::ranges::find(blockers, "Cloud") != blockers.end()) {
        throw std::runtime_error("CloudView blocked frame overlap on the self-submitting graph");
    }
    checked(executor.waitForSubmittedWork(), std::string("wait for cloud frame ") + std::string(name));

    const uint32_t width = executor.width();
    const uint32_t height = executor.height();
    const uint64_t pixelCount = uint64_t(width) * height;
    const uint64_t rgbaBytes = pixelCount * sizeof(float) * 4u;
    const uint64_t r32Bytes = pixelCount * sizeof(float);
    constexpr std::array<std::string_view, 4> kFrameOutputs{
        "Cloud.scattering", "Cloud.color", "Deferred.color", "Cloud.transmittance"};
    constexpr std::array<Format, 4> kFrameFormats{
        Format::RGBA32Sfloat, Format::RGBA32Sfloat, Format::RGBA32Sfloat, Format::R32Sfloat};
    const std::array<uint64_t, 4> offsets{0u, rgbaBytes, 2u * rgbaBytes, 3u * rgbaBytes};
    const std::array<uint64_t, 4> sizes{rgbaBytes, rgbaBytes, rgbaBytes, r32Bytes};

    bench::GPUCommands copy(context.graphicsQueue);
    checked(copy.initialize(context.device), "begin cloud frame readback");
    for (size_t i = 0; i < kFrameOutputs.size(); ++i) {
        auto* output = executor.outputResource(kFrameOutputs[i]);
        if (!output || output->desc.width != width || output->desc.height != height ||
            output->desc.format != kFrameFormats[i]) {
            throw std::runtime_error("Unexpected cloud frame resource: " + std::string(kFrameOutputs[i]));
        }
        checked(executor.transitionOutput(*copy.commands, kFrameOutputs[i], ResourceState::TransferSource),
            "transition cloud frame readback");
        checked(copy.commands->copyTextureToBuffer({
            .texture = output->texture,
            .buffer = checked(readback.slice({offsets[i], sizes[i]}), "cloud frame slice"),
            .width = width,
            .height = height}), "copy cloud frame");
    }
    const BufferBarrierDesc host{
        .buffer = &readback,
        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::Host, AccessBits::HostRead},
        .range = {.offset = 0, .size = 3u * rgbaBytes + r32Bytes}};
    checked(copy.commands->synchronize({.buffers = {&host, 1}}), "make cloud frame readback visible");
    checked(copy.submitAndWait(), "submit cloud frame readback");
    readback.invalidate();

    const auto* bytes = static_cast<const uint8_t*>(readback.map());
    if (!bytes) { throw std::runtime_error("Cannot map cloud frame readback"); }
    CloudFrame frame;
    frame.scattering.resize(static_cast<size_t>(pixelCount));
    frame.color.resize(static_cast<size_t>(pixelCount));
    frame.background.resize(static_cast<size_t>(pixelCount));
    frame.transmittance.resize(static_cast<size_t>(pixelCount));
    std::memcpy(frame.scattering.data(), bytes + offsets[0], static_cast<size_t>(rgbaBytes));
    std::memcpy(frame.color.data(), bytes + offsets[1], static_cast<size_t>(rgbaBytes));
    std::memcpy(frame.background.data(), bytes + offsets[2], static_cast<size_t>(rgbaBytes));
    std::memcpy(frame.transmittance.data(), bytes + offsets[3], static_cast<size_t>(r32Bytes));
    readback.unmap();
    return frame;
}

CloudNeuralEnvLutTexels readbackNeuralEnvLut(RHITestContext& context, RenderGraphExecutor& executor, Buffer& readback)
{
    auto* output = executor.outputResource("Cloud.neuralEnvLut");
    if (!output || output->desc.width != kCloudNeuralEnvLutWidth || output->desc.height != 1u ||
        output->desc.format != Format::RGBA32Sfloat) {
        throw std::runtime_error("Unexpected Cloud.neuralEnvLut resource descriptor");
    }
    bench::GPUCommands copy(context.graphicsQueue);
    checked(copy.initialize(context.device), "begin neural env LUT readback");
    checked(executor.transitionOutput(*copy.commands, "Cloud.neuralEnvLut", ResourceState::TransferSource),
        "transition neural env LUT readback");
    checked(copy.commands->copyTextureToBuffer({
        .texture = output->texture,
        .buffer = checked(readback.slice({0, sizeof(CloudNeuralEnvLutTexels)}), "neural env LUT readback slice"),
        .width = kCloudNeuralEnvLutWidth,
        .height = 1u}), "copy neural env LUT");
    const BufferBarrierDesc host{
        .buffer = &readback,
        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::Host, AccessBits::HostRead},
        .range = {.offset = 0, .size = sizeof(CloudNeuralEnvLutTexels)}};
    checked(copy.commands->synchronize({.buffers = {&host, 1}}), "sync neural env LUT readback");
    checked(copy.submitAndWait(), "submit neural env LUT readback");
    readback.invalidate();
    CloudNeuralEnvLutTexels texels{};
    const void* data = readback.map();
    if (!data) { throw std::runtime_error("Cannot map neural env LUT readback"); }
    std::memcpy(texels.data(), data, sizeof(texels));
    readback.unmap();
    for (uint32_t i = 0; i < kCloudNeuralEnvLutWidth; ++i) {
        for (uint32_t c = 0; c < 4u; ++c) {
            if (!std::isfinite(texels[i][c]) || (c < 3u && texels[i][c] < 0.0f)) {
                throw std::runtime_error("Non-finite or negative neural env LUT texel " + std::to_string(i));
            }
        }
    }
    return texels;
}

class VolumetricCloudNeuralShadingTest final : public RHITest {
public:
    VolumetricCloudNeuralShadingTest()
    {
        name = "volumetric_cloud_neural_shading_and_env_lut";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        const auto& caps = context.device.capabilities();
        if (!caps.bindlessDescriptorHeap || !caps.meshShader || !caps.taskShader || !caps.geometryShader) {
            return RHITestResult::skip("Volumetric cloud neural shading test requires --rhi-realtime");
        }
        try {
            std::string log;
            struct ExpectedProfileAsset {
                CloudNeuralProfile profile;
                const char* label;
                uint32_t hiddenDim;
                uint32_t hiddenLayerCount;
                uint32_t totalParams;
                uint64_t expectedBytes;
            };
            constexpr std::array<ExpectedProfileAsset, 3> kExpectedProfiles{{
                {CloudNeuralProfile::Performance, "Performance", 16u, 2u, 680u, 2896ull},
                {CloudNeuralProfile::Balanced, "Balanced", 32u, 2u, 1864u, 7632ull},
                {CloudNeuralProfile::Quality, "Quality", 64u, 4u, 14088u, 56560ull},
            }};
            if (defaultCloudNeuralMlpPath() != defaultCloudNeuralMlpPath(CloudNeuralProfile::Balanced)) {
                return RHITestResult::fail("Default EVNCS MLP path did not match Balanced profile");
            }

            CloudNeuralMlpData balancedMlp{};
            auto registry = checked(ResourceRegistry::forDevice(context.device), "acquire cloud neural resource registry");
            for (const auto& expected : kExpectedProfiles) {
                const auto assetPath = defaultCloudNeuralMlpPath(expected.profile);
                const uint64_t fileBytes = std::filesystem::file_size(assetPath);
                if (fileBytes != expected.expectedBytes) {
                    return RHITestResult::fail(std::string("Unexpected EVNCS ") + expected.label +
                        " v2 MLP byte size: " + std::to_string(fileBytes));
                }
                const auto loaded = loadCloudNeuralMlpFile(assetPath, log);
                if (!loaded) {
                    return RHITestResult::fail(std::string("EVNCS ") + expected.label + " v2 MLP failed validation: " + log);
                }
                if (loaded->spec.inputDim != kCloudNeuralMlpInputDim ||
                    loaded->spec.outputDim != kCloudNeuralMlpOutputDim ||
                    loaded->spec.hiddenDim != expected.hiddenDim ||
                    loaded->spec.hiddenLayerCount != expected.hiddenLayerCount ||
                    loaded->spec.layerCount != expected.hiddenLayerCount + 1u ||
                    loaded->layers.size() != loaded->spec.layerCount) {
                    return RHITestResult::fail(std::string("Unexpected EVNCS ") + expected.label + " MLP topology");
                }
                if (std::string_view(loaded->metadata.microphysicsTag.data()) != "water_cumulus_mie3" ||
                    std::abs(loaded->metadata.singleScatteringAlbedo - 0.999f) > 1e-5f ||
                    std::abs(loaded->metadata.expShift - 3.0f) > 1e-5f ||
                    std::abs(loaded->metadata.whiteFurnaceCap - 1.05f) > 1e-5f) {
                    return RHITestResult::fail(std::string("Unexpected EVNCS ") + expected.label + " v2 metadata");
                }
                uint32_t totalParams = 0u;
                for (size_t i = 0; i < loaded->layers.size(); ++i) {
                    const auto& layer = loaded->layers[i];
                    const uint32_t expIn = (i == 0u) ? kCloudNeuralMlpInputDim : expected.hiddenDim;
                    const uint32_t expOut = (i + 1u == loaded->layers.size()) ? kCloudNeuralMlpOutputDim : expected.hiddenDim;
                    if (layer.outDim != expOut || layer.inDim != expIn ||
                        layer.weights.size() != size_t(expOut) * expIn || layer.biases.size() != expOut) {
                        return RHITestResult::fail(std::string("Unexpected EVNCS ") + expected.label +
                            " MLP layer " + std::to_string(i) + " dimensions");
                    }
                    totalParams += static_cast<uint32_t>(layer.weights.size() + layer.biases.size());
                }
                if (totalParams != expected.totalParams) {
                    return RHITestResult::fail(std::string("Unexpected EVNCS ") + expected.label +
                        " MLP param count: " + std::to_string(totalParams));
                }
                auto uploaded0 = cloudNeuralResources(context.device, *registry, expected.profile, log);
                auto uploaded1 = cloudNeuralResources(context.device, *registry, expected.profile, log);
                if (!uploaded0 || !uploaded1 || uploaded0->get() != uploaded1->get() ||
                    !(*uploaded0)->portable.valid() || !(*uploaded0)->portableBindingsBuffer ||
                    !(*uploaded0)->portableBindingsLease.valid()) {
                    return RHITestResult::fail(std::string("EVNCS ") + expected.label +
                        " device cache or portable bindings upload failed: " + log);
                }
                if (caps.cooperativeVector &&
                    (!(*uploaded0)->coopVec.valid() || !(*uploaded0)->coopVecBindingsBuffer ||
                        !(*uploaded0)->coopVecBindingsLease.valid())) {
                    return RHITestResult::fail(std::string("EVNCS ") + expected.label +
                        " CoopVec weights or bindings upload failed");
                }
                if (expected.profile == CloudNeuralProfile::Balanced) {
                    balancedMlp = *loaded;
                }
            }

            // Backward compatibility: verify legacy v1 (.mcncloud.bin without v2 metadata) still loads cleanly,
            // and verify corrupted v2 metadata / missing assets are strictly rejected.
            const auto tempV1Path = context.outputDirectory / "TempCloudNeuralV1.mcncloud.bin";
            {
                std::ofstream out(tempV1Path, std::ios::binary | std::ios::trunc);
                CloudNeuralMlpFileHeader v1Header{
                    .magic = kCloudNeuralMlpMagic,
                    .version = kCloudNeuralMlpVersion1,
                    .inputDim = balancedMlp.spec.inputDim,
                    .hiddenDim = balancedMlp.spec.hiddenDim,
                    .hiddenLayerCount = balancedMlp.spec.hiddenLayerCount,
                    .outputDim = balancedMlp.spec.outputDim,
                    .layerCount = balancedMlp.spec.layerCount,
                    .headerExtensionBytes = 0u,
                };
                out.write(reinterpret_cast<const char*>(&v1Header), sizeof(v1Header));
                for (const auto& layer : balancedMlp.layers) {
                    CloudNeuralMlpLayerHeader lh{
                        .outDim = layer.outDim,
                        .inDim = layer.inDim,
                        .weightCount = static_cast<uint32_t>(layer.weights.size()),
                        .biasCount = static_cast<uint32_t>(layer.biases.size()),
                    };
                    out.write(reinterpret_cast<const char*>(&lh), sizeof(lh));
                    out.write(reinterpret_cast<const char*>(layer.weights.data()),
                        static_cast<std::streamsize>(layer.weights.size() * sizeof(float)));
                    out.write(reinterpret_cast<const char*>(layer.biases.data()),
                        static_cast<std::streamsize>(layer.biases.size() * sizeof(float)));
                }
            }
            const auto loadedV1 = loadCloudNeuralMlpFile(tempV1Path, log);
            std::error_code removeEc;
            std::filesystem::remove(tempV1Path, removeEc);
            if (!loadedV1 || loadedV1->spec != balancedMlp.spec ||
                std::string_view(loadedV1->metadata.microphysicsTag.data()) != "water_cumulus_v1" ||
                loadedV1->layers[0].weights != balancedMlp.layers[0].weights) {
                return RHITestResult::fail("Legacy v1 .mcncloud.bin backward-compatibility load failed: " + log);
            }

            const auto tempBadV2Path = context.outputDirectory / "TempCloudNeuralBadV2.mcncloud.bin";
            {
                std::ofstream out(tempBadV2Path, std::ios::binary | std::ios::trunc);
                CloudNeuralMlpFileHeader badHeader{
                    .magic = kCloudNeuralMlpMagic,
                    .version = kCloudNeuralMlpVersion2,
                    .inputDim = balancedMlp.spec.inputDim,
                    .hiddenDim = balancedMlp.spec.hiddenDim,
                    .hiddenLayerCount = balancedMlp.spec.hiddenLayerCount,
                    .outputDim = balancedMlp.spec.outputDim,
                    .layerCount = balancedMlp.spec.layerCount,
                    .headerExtensionBytes = sizeof(CloudNeuralMlpMetadataV2),
                };
                CloudNeuralMlpMetadataV2 badMeta = balancedMlp.metadata;
                badMeta.phaseWeights = {0.5f, 0.5f, 0.5f}; // Invalid: sums to 1.5 != 1.0.
                out.write(reinterpret_cast<const char*>(&badHeader), sizeof(badHeader));
                out.write(reinterpret_cast<const char*>(&badMeta), sizeof(badMeta));
                for (const auto& layer : balancedMlp.layers) {
                    CloudNeuralMlpLayerHeader lh{
                        .outDim = layer.outDim,
                        .inDim = layer.inDim,
                        .weightCount = static_cast<uint32_t>(layer.weights.size()),
                        .biasCount = static_cast<uint32_t>(layer.biases.size()),
                    };
                    out.write(reinterpret_cast<const char*>(&lh), sizeof(lh));
                    out.write(reinterpret_cast<const char*>(layer.weights.data()),
                        static_cast<std::streamsize>(layer.weights.size() * sizeof(float)));
                    out.write(reinterpret_cast<const char*>(layer.biases.data()),
                        static_cast<std::streamsize>(layer.biases.size() * sizeof(float)));
                }
            }
            std::string badV2Log;
            const bool badV2Loaded = static_cast<bool>(loadCloudNeuralMlpFile(tempBadV2Path, badV2Log));
            std::filesystem::remove(tempBadV2Path, removeEc);
            if (badV2Loaded) {
                return RHITestResult::fail("Corrupted v2 .mcncloud.bin optics metadata unexpectedly succeeded");
            }
            std::string missingLog;
            if (loadCloudNeuralMlpFile(defaultCloudNeuralMlpPath().parent_path() / "MissingWeights.mcncloud.bin", missingLog)) {
                return RHITestResult::fail("Missing EVNCS MLP asset unexpectedly succeeded");
            }

            scene::SceneDocument scene;
            if (!scene.load(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/CornellBox.metallic_scene.json")) {
                return RHITestResult::fail(scene.lastLoadResult().error);
            }
            // Open ceiling and occluders so rays view the cloud layer cleanly.
            for (int node : {1, 5, 6, 7}) {
                scene.setObjectVisible(scene.objectForNode(node).entity(), false);
            }
            RenderWorld world;
            world.setScene(&scene);
            world.setEnvironment({.enabled = true, .visible = true});
            environment::WorldEnvironment env;
            env.source = environment::EnvironmentSource::PhysicalAtmosphere;
            env.sun.enabled = true;
            env.sun.direction = float3(-0.6f, -0.8f, 0.0f);
            env.moon.enabled = false;
            env.weather.cloudEnabled = true;
            env.weather.cloudCoverage = 0.85f;
            env.weather.cloudDensity = 0.6f;
            env.weather.cloudBaseAltitudeKm = 1.5f;
            env.weather.cloudTopAltitudeKm = 6.0f;
            env.weather.noiseSeed = 27;
            if (!world.setWorldEnvironment(env)) { return RHITestResult::fail("Invalid physical cloud fixture"); }

            RenderView view;
            view.setRenderResolution(kWidth, kHeight);
            ViewCamera orthoCamera{.eye = {0, 1, 0}, .center = {0, 2, 0}, .up = {0, 0, -1},
                .farPlane = 10000.0f, .orthoHeight = 0.8f, .orthographic = true};
            if (!view.setCamera(orthoCamera)) { return RHITestResult::fail("Invalid zenith camera"); }

            RenderGraph graph;
            graph.addNode("VisibilityBufferPass", "VBuffer", {{"initialLoad", true}, {"autoLod", false},
                {"enableClusterRtx", false}, {"meshletNormalConeCull", false}, {"visualization", "none"}});
            graph.addNode("VisibilityBufferDeferredPass", "Deferred", {{"outputLinear", true}, {"independentViewClouds", true}});
            graph.addNode("VolumetricCloudViewPass", "Cloud", {
                {"shadingMode", "Analytical"}, {"neuralBackend", "Auto"},
                {"viewRaySampleMaxCount", 24},
                {"staticAccumulation", false}, {"skySpatialFilter", false}});
            for (const std::string pin : {"visibility", "depth", "domain", "rasterInfo"}) {
                graph.addEdge("VBuffer." + pin, "Deferred." + pin);
            }
            graph.addEdge("VBuffer.depth", "Cloud.depth");
            graph.addEdge("VBuffer.rasterInfo", "Cloud.rasterInfo");
            graph.addEdge("Deferred.color", "Cloud.sceneColor");
            graph.addEdge("Deferred.cameraAerial", "Cloud.cameraAerial");
            for (auto output : kOutputs) { graph.markOutput(std::string(output)); }

            HistoryResourceManager history;
            checked(history.initialize(context.device), "initialize cloud neural history");
            RenderGraphExecutor executor;
            executor.bindRenderWorld(&world);
            executor.bindRenderView(&view);
            // Freeze wall-clock environment stepping so explicit setEnvironmentElapsedSeconds() checks are 100% deterministic.
            executor.subsystemHost()->setFixedEnvironmentStepSeconds(0.0);
            const RenderGraphCompileOptions analyticalCompileOptions{.enableDebugReadback = true};
            const RenderGraphCompileOptions neuralCompileOptions{
                .extraOutputs = {"Cloud.neuralEnvLut"},
                .enableDebugReadback = true,
            };
            if (!executor.compile(context.device, graph, kWidth, kHeight, analyticalCompileOptions, log)) {
                return RHITestResult::fail("compile analytical baseline: " + log);
            }

            auto pixelReadback = checked(context.device.createBuffer({.size = kOutputs.size() * sizeof(float) * 4,
                .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback}), "cloud pixel readback");
            auto lutReadback = checked(context.device.createBuffer({.size = sizeof(CloudNeuralEnvLutTexels),
                .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback}), "neural env LUT readback");

            constexpr std::string_view kEnvLutStage = "Build cloud neural environment LUT";
            constexpr std::string_view kSpatialStage = "Cloud spatial reconstruction";
            constexpr std::string_view kTemporalStage = "Cloud temporal reconstruction";
            const uint32_t cloudId = graph.findNode("Cloud")->id;
            std::vector<std::string> cloudStages;
            const auto measure = [&](const std::string& label) {
                const auto sample = capture(context, executor, history, *pixelReadback, label, false);
                auto frames = checked(executor.collectCompletedGpuExecutionStats(), "read cloud neural stages");
                cloudStages.clear();
                for (const auto& frame : frames) {
                    for (const auto& node : frame.nodes) {
                        if (node.name != "Cloud") { continue; }
                        for (const auto& section : node.sections) { cloudStages.emplace_back(section.name); }
                    }
                }
                for (uint32_t c = 0; c < 3u; ++c) {
                    const float expected = sample.scattering[c] + sample.transmittance * sample.background[c];
                    if (!std::isfinite(sample.scattering[c]) || sample.scattering[c] < 0.0f ||
                        !std::isfinite(sample.color[c]) ||
                        std::abs(sample.color[c] - expected) > 1e-4f * std::max(std::abs(expected), 1.0f)) {
                        throw std::runtime_error(label + ": invalid scattering or composite mismatch");
                    }
                }
                if (!std::isfinite(sample.transmittance) || sample.transmittance < 0.0f || sample.transmittance > 1.0f ||
                    std::abs(sample.scattering[3] - (1.0f - sample.transmittance)) > 1e-5f) {
                    throw std::runtime_error(label + ": invalid transmittance or coverage");
                }
                return sample;
            };
            const auto hasStage = [&](std::string_view stage) {
                return std::ranges::find(cloudStages, stage) != cloudStages.end();
            };

            // 1. Analytical baseline: no neural env LUT stage.
            const auto analytical = measure("analytical-ortho");
            if (hasStage(kEnvLutStage)) {
                return RHITestResult::fail("Analytical mode unexpectedly dispatched CloudNeuralEnvironmentLut");
            }
            if (!(analytical.transmittance < 1.0f && analytical.scattering[1] > 0.0f)) {
                return RHITestResult::fail("Analytical baseline produced empty cloud");
            }

            // 2. Switch to Neural + Portable/CoopVec across all 3 Pareto profiles (Performance 2x16, Balanced 2x32, Quality 4x64).
            // Pin the runtime-reflected transient LUT via extraOutputs so static graph validation stays unchanged.
            if (!graph.setNodeRuntimeProperty(cloudId, "shadingMode", "Neural") ||
                !graph.setNodeRuntimeProperty(cloudId, "neuralProfile", "Balanced") ||
                !graph.setNodeRuntimeProperty(cloudId, "neuralBackend", "Portable") ||
                !graph.setNodeRuntimeProperty(cloudId, "farShadowCacheMode", "Off")) {
                return RHITestResult::fail("Could not enable neural cloud shading");
            }
            if (!executor.compile(context.device, graph, kWidth, kHeight, neuralCompileOptions, log)) {
                return RHITestResult::fail("compile neural shading: " + log);
            }

            CloudPixel neuralBalancedPortable{};
            for (const auto& expected : kExpectedProfiles) {
                if (!graph.setNodeRuntimeProperty(cloudId, "neuralProfile", expected.label) ||
                    !graph.setNodeRuntimeProperty(cloudId, "neuralBackend", "Portable") ||
                    !executor.syncRuntimeProperties(graph)) {
                    return RHITestResult::fail(std::string("Could not live-switch neuralProfile to ") +
                        expected.label + " Portable");
                }
                const auto portableSample = measure(std::string("neural-portable-") + expected.label);
                if (!hasStage(kEnvLutStage) || hasStage("Build cloud far-shadow voxels")) {
                    return RHITestResult::fail(std::string("Neural ") + expected.label +
                        " Portable stages mismatch (expected env LUT without far-shadow)");
                }
                if (!(portableSample.transmittance < 1.0f &&
                      portableSample.scattering[0] > 0.0f && portableSample.scattering[1] > 0.0f &&
                      portableSample.scattering[2] > 0.0f &&
                      portableSample.cloudDepthMeters >= 1495.0f && portableSample.cloudDepthMeters <= 6005.0f)) {
                    return RHITestResult::fail(std::string("Neural Portable ") + expected.label +
                        " produced empty or out-of-layer cloud");
                }
                const float transTol = expected.profile == CloudNeuralProfile::Performance ? 0.02f : 1e-4f;
                if (std::abs(portableSample.transmittance - analytical.transmittance) > transTol) {
                    return RHITestResult::fail(std::string("Neural ") + expected.label +
                        " altered cloud view transmittance beyond tolerance vs Analytical baseline");
                }
                if (expected.profile == CloudNeuralProfile::Balanced) {
                    neuralBalancedPortable = portableSample;
                }

                if (caps.cooperativeVector) {
                    if (!graph.setNodeRuntimeProperty(cloudId, "neuralBackend", "CoopVec") ||
                        !executor.syncRuntimeProperties(graph)) {
                        return RHITestResult::fail(std::string("Could not live-switch neuralProfile ") +
                            expected.label + " to CoopVec");
                    }
                    const auto coopSample = measure(std::string("neural-coopvec-") + expected.label);
                    if (!(coopSample.transmittance < 1.0f &&
                          coopSample.scattering[0] > 0.0f && coopSample.scattering[1] > 0.0f &&
                          coopSample.scattering[2] > 0.0f)) {
                        return RHITestResult::fail(std::string("Neural CoopVec ") + expected.label + " produced empty cloud");
                    }
                    if (std::abs(coopSample.transmittance - portableSample.transmittance) > 1e-5f) {
                        return RHITestResult::fail(std::string("CoopVec vs Portable transmittance diverged on ") + expected.label);
                    }
                    for (uint32_t c = 0; c < 3u; ++c) {
                        const float diff = std::abs(coopSample.scattering[c] - portableSample.scattering[c]);
                        const float tol = 1e-3f + 0.03f * std::max(std::abs(portableSample.scattering[c]), std::abs(coopSample.scattering[c]));
                        if (diff > tol) {
                            return RHITestResult::fail(std::string("CoopVec vs Portable FP16 parity exceeded tolerance on ") +
                                expected.label + " channel " + std::to_string(c) + ": coopVec=" +
                                std::to_string(coopSample.scattering[c]) + " portable=" + std::to_string(portableSample.scattering[c]));
                        }
                    }
                }
            }

            // 3. Artistic multiplier sanity checks (multiScatterScale = 0 vs 1 vs 2, ambientScale/groundBounceScale = 0).
            if (!graph.setNodeRuntimeProperty(cloudId, "neuralProfile", "Balanced") ||
                !graph.setNodeRuntimeProperty(cloudId, "neuralBackend", "Auto") ||
                !graph.setNodeRuntimeProperty(cloudId, "neuralMultiScatterScale", 1.0f) ||
                !graph.setNodeRuntimeProperty(cloudId, "neuralAmbientScale", 1.0f) ||
                !graph.setNodeRuntimeProperty(cloudId, "neuralGroundBounceScale", 1.0f) ||
                !executor.syncRuntimeProperties(graph)) {
                return RHITestResult::fail("Could not reset neural artistic scales to 1.0");
            }
            const auto msScale1 = measure("neural-scale-ms1");
            if (!graph.setNodeRuntimeProperty(cloudId, "neuralMultiScatterScale", 0.0f) ||
                !executor.syncRuntimeProperties(graph)) {
                return RHITestResult::fail("Could not set neuralMultiScatterScale=0");
            }
            const auto msScale0 = measure("neural-scale-ms0");
            if (!graph.setNodeRuntimeProperty(cloudId, "neuralMultiScatterScale", 2.0f) ||
                !executor.syncRuntimeProperties(graph)) {
                return RHITestResult::fail("Could not set neuralMultiScatterScale=2");
            }
            const auto msScale2 = measure("neural-scale-ms2");
            if (!graph.setNodeRuntimeProperty(cloudId, "neuralMultiScatterScale", 1.0f) ||
                !graph.setNodeRuntimeProperty(cloudId, "neuralAmbientScale", 0.0f) ||
                !graph.setNodeRuntimeProperty(cloudId, "neuralGroundBounceScale", 0.0f) ||
                !executor.syncRuntimeProperties(graph)) {
                return RHITestResult::fail("Could not set neuralAmbientScale/neuralGroundBounceScale=0");
            }
            const auto ambScale0 = measure("neural-scale-amb0");
            if (!graph.setNodeRuntimeProperty(cloudId, "neuralAmbientScale", 1.0f) ||
                !graph.setNodeRuntimeProperty(cloudId, "neuralGroundBounceScale", 1.0f) ||
                !executor.syncRuntimeProperties(graph)) {
                return RHITestResult::fail("Could not restore neuralAmbientScale/neuralGroundBounceScale=1");
            }
            if (std::abs(msScale0.transmittance - msScale1.transmittance) > 1e-5f ||
                std::abs(msScale2.transmittance - msScale1.transmittance) > 1e-5f ||
                !(msScale0.scattering[1] > 0.0f && msScale0.scattering[1] < msScale1.scattering[1] &&
                  msScale2.scattering[1] > msScale1.scattering[1]) ||
                !(ambScale0.scattering[1] < msScale1.scattering[1])) {
                return RHITestResult::fail("Neural artistic multipliers failed monotonic radiance or fixed-transmittance check");
            }
            (void)neuralBalancedPortable;

            // 3b. Daylight CloudNeuralEnvironmentLut sanity checks.
            const auto daylightLut = readbackNeuralEnvLut(context, executor, *lutReadback);
            for (uint32_t c = 0; c < 3u; ++c) {
                if (!(daylightLut[0][c] > 0.0f && daylightLut[1][c] >= daylightLut[0][c] * 0.999f &&
                      daylightLut[2][c] >= daylightLut[1][c] * 0.999f)) {
                    return RHITestResult::fail("Daylight Sun altitude illuminance failed base<=mid<=top sanity check");
                }
                if (daylightLut[3][c] != 0.0f || daylightLut[4][c] != 0.0f || daylightLut[5][c] != 0.0f) {
                    return RHITestResult::fail("Disabled Moon leaked non-zero illuminance into neural env LUT");
                }
                if (!(daylightLut[6][c] > 0.0f && daylightLut[7][c] > 0.0f && daylightLut[8][c] > 0.0f)) {
                    return RHITestResult::fail("Daylight zenith, horizon, or ground bounce radiance was zero");
                }
            }
            if (!(daylightLut[6][2] > daylightLut[6][0])) {
                return RHITestResult::fail("Daylight zenith sky was not bluer at 440 nm than 680 nm");
            }

            // 4. Low-sun sunset, twilight & moonlit night altitude-resolved illuminance checks (already on Auto backend).
            constexpr float kDegToRad = 0.017453292519943295f;
            auto sunsetEnv = env;
            sunsetEnv.sun.direction = float3(-std::cos(0.5f * kDegToRad), -std::sin(0.5f * kDegToRad), 0.0f);
            world.setWorldEnvironment(sunsetEnv);
            measure("neural-sunset-lut");
            const auto sunsetLut = readbackNeuralEnvLut(context, executor, *lutReadback);
            for (uint32_t c = 0; c < 3u; ++c) {
                if (!(sunsetLut[2][c] > sunsetLut[0][c] && sunsetLut[0][c] > 0.0f)) {
                    return RHITestResult::fail("Sunset cloud top Sun illuminance was not strictly greater than cloud base");
                }
            }

            auto twilightEnv = env;
            // At -1.8 deg solar elevation: 1.5 km base is below geometric horizon (-1.24 deg), 6.0 km top is sunlit (-2.48 deg).
            twilightEnv.sun.direction = float3(-std::cos(1.8f * kDegToRad), std::sin(1.8f * kDegToRad), 0.0f);
            world.setWorldEnvironment(twilightEnv);
            measure("neural-twilight-lut");
            const auto twilightLut = readbackNeuralEnvLut(context, executor, *lutReadback);
            if (!(twilightLut[0][0] == 0.0f && twilightLut[2][0] > 0.0f)) {
                return RHITestResult::fail("Twilight cloud top did not remain sunlit while cloud base entered Earth shadow");
            }

            auto nightEnv = env;
            nightEnv.sun.enabled = false;
            nightEnv.moon.enabled = true;
            nightEnv.moon.direction = float3(0.0f, -1.0f, 0.0f);
            world.setWorldEnvironment(nightEnv);
            measure("neural-night-lut");
            const auto nightLut = readbackNeuralEnvLut(context, executor, *lutReadback);
            for (uint32_t c = 0; c < 3u; ++c) {
                if (nightLut[0][c] != 0.0f || nightLut[1][c] != 0.0f || nightLut[2][c] != 0.0f ||
                    !(nightLut[3][c] > 0.0f && nightLut[5][c] >= nightLut[3][c] * 0.999f) ||
                    !(nightLut[6][c] > 0.0f)) {
                    return RHITestResult::fail("Moonlit night neural env LUT failed Sun-off / Moon-on sanity check");
                }
            }
            world.setWorldEnvironment(env);

            // 5. Perspective temporal A/B switching & history invalidation.
            ViewCamera perspCamera = orthoCamera;
            perspCamera.orthographic = false;
            perspCamera.eye = {0, 500, 0};
            perspCamera.center = {0, 501, 0};
            if (!view.setCamera(perspCamera)) { return RHITestResult::fail("Invalid perspective cloud camera"); }
            view.cameraCut();

            if (!graph.setNodeRuntimeProperty(cloudId, "neuralBackend", "Portable") ||
                !executor.syncRuntimeProperties(graph)) {
                return RHITestResult::fail("Could not switch neuralBackend to Portable");
            }
            measure("temporal-neural-portable-0");
            if (!hasStage(kSpatialStage)) {
                return RHITestResult::fail("Initial temporal neural frame did not run spatial reconstruction");
            }
            measure("temporal-neural-portable-1");
            if (!hasStage(kTemporalStage)) {
                return RHITestResult::fail("Steady temporal neural frame did not reuse cloud history");
            }
            if (caps.cooperativeVector) {
                if (!graph.setNodeRuntimeProperty(cloudId, "neuralBackend", "CoopVec") ||
                    !executor.syncRuntimeProperties(graph)) {
                    return RHITestResult::fail("Could not live-switch temporal neuralBackend to CoopVec");
                }
                measure("temporal-neural-coopvec-reset");
                if (!hasStage(kSpatialStage)) {
                    return RHITestResult::fail("Switching neuralBackend Portable->CoopVec did not invalidate cloud history");
                }
                measure("temporal-neural-coopvec-steady");
                if (!hasStage(kTemporalStage)) {
                    return RHITestResult::fail("Steady CoopVec temporal frame did not reuse cloud history");
                }
            }
            // Live neuralProfile switch without graph rebuild must invalidate history and settle cleanly.
            if (!graph.setNodeRuntimeProperty(cloudId, "neuralProfile", "Performance") ||
                !executor.syncRuntimeProperties(graph)) {
                return RHITestResult::fail("Could not live-switch temporal neuralProfile to Performance");
            }
            measure("temporal-neural-profile-perf-reset");
            if (!hasStage(kSpatialStage)) {
                return RHITestResult::fail("Switching neuralProfile Balanced->Performance did not invalidate cloud history");
            }
            measure("temporal-neural-profile-perf-steady");
            if (!hasStage(kTemporalStage)) {
                return RHITestResult::fail("Steady Performance temporal frame did not reuse cloud history");
            }
            if (!graph.setNodeRuntimeProperty(cloudId, "neuralProfile", "Balanced") ||
                !executor.syncRuntimeProperties(graph)) {
                return RHITestResult::fail("Could not restore temporal neuralProfile to Balanced");
            }

            // Switch Neural -> Analytical -> Neural (Auto) and verify farShadowCacheMode precedence & clean A/B toggling.
            if (!graph.setNodeRuntimeProperties(cloudId, RenderGraphProperties{
                    {"shadingMode", "Analytical"},
                    {"farShadowCacheMode", "Auto"}})) {
                return RHITestResult::fail("Could not switch shadingMode back to Analytical");
            }
            if (!executor.compile(context.device, graph, kWidth, kHeight, analyticalCompileOptions, log)) {
                return RHITestResult::fail("recompile Analytical: " + log);
            }
            if (executor.outputResource("Cloud.neuralEnvLut") != nullptr) {
                return RHITestResult::fail("Analytical mode unexpectedly allocated Cloud.neuralEnvLut");
            }
            measure("temporal-analytical-ab");
            if (hasStage(kEnvLutStage) || hasStage("Build cloud far-shadow voxels") || !hasStage(kSpatialStage)) {
                return RHITestResult::fail("Neural->Analytical switch failed to drop env LUT/Auto far-shadow or reset history");
            }

            // farShadowCacheMode="Auto" (default) automatically enables FarShadowCache in Neural mode.
            if (!graph.setNodeRuntimeProperties(cloudId, RenderGraphProperties{
                    {"shadingMode", "Neural"},
                    {"neuralBackend", "Auto"}})) {
                return RHITestResult::fail("Could not switch shadingMode to Neural with default Auto farShadowCacheMode");
            }
            if (!executor.compile(context.device, graph, kWidth, kHeight, neuralCompileOptions, log)) {
                return RHITestResult::fail("recompile Neural Auto cache: " + log);
            }
            const auto neuralAutoCached = measure("temporal-neural-auto-cached");
            if (!hasStage(kEnvLutStage) || !hasStage("Build cloud far-shadow voxels") ||
                !(neuralAutoCached.transmittance < 1.0f && neuralAutoCached.scattering[1] > 0.0f)) {
                return RHITestResult::fail("Neural Auto farShadowCacheMode did not automatically build far-shadow cache");
            }

            // Explicit farShadowCacheMode takes precedence over legacy boolean farShadowVoxelCache.
            if (!graph.setNodeRuntimeProperties(cloudId, RenderGraphProperties{
                    {"shadingMode", "Neural"},
                    {"neuralBackend", "Auto"},
                    {"farShadowVoxelCache", true},
                    {"farShadowCacheMode", "Off"}})) {
                return RHITestResult::fail("Could not configure farShadowCacheMode=Off over legacy true");
            }
            if (!executor.compile(context.device, graph, kWidth, kHeight, neuralCompileOptions, log)) {
                return RHITestResult::fail("recompile farShadowCacheMode=Off: " + log);
            }
            measure("temporal-neural-cache-mode-off-override");
            if (hasStage("Build cloud far-shadow voxels")) {
                return RHITestResult::fail("farShadowCacheMode=Off failed to override legacy farShadowVoxelCache=true");
            }
            if (!graph.setNodeRuntimeProperties(cloudId, RenderGraphProperties{
                    {"shadingMode", "Neural"},
                    {"neuralBackend", "Auto"},
                    {"farShadowVoxelCache", false},
                    {"farShadowCacheMode", "On"}})) {
                return RHITestResult::fail("Could not configure farShadowCacheMode=On over legacy false");
            }
            if (!executor.compile(context.device, graph, kWidth, kHeight, neuralCompileOptions, log)) {
                return RHITestResult::fail("recompile farShadowCacheMode=On: " + log);
            }
            measure("temporal-neural-cache-mode-on-override");
            if (!hasStage("Build cloud far-shadow voxels")) {
                return RHITestResult::fail("farShadowCacheMode=On failed to override legacy farShadowVoxelCache=false");
            }

            // 6. Full-frame Neural + RGBA16F FarShadowCache vs uncached Neural consistency & 4-phase amortized update.
            // A 60 deg FOV sky view tilted at 30 deg elevation spans both the interior 64 km cache
            // (sunFarTau + 32-layer vertical prefix-sum tauUp/tauDown) and the outer blend/fallback zone.
            constexpr uint64_t kFramePixels = uint64_t(kWidth) * kHeight;
            constexpr uint64_t kFrameReadbackBytes =
                3u * kFramePixels * sizeof(float) * 4u + kFramePixels * sizeof(float);
            auto frameReadback = checked(context.device.createBuffer({
                .size = kFrameReadbackBytes,
                .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback}), "cloud frame readback");
            const auto collectCloudStages = [&]() {
                auto frames = checked(executor.collectCompletedGpuExecutionStats(), "read cloud frame stages");
                cloudStages.clear();
                for (const auto& frame : frames) {
                    for (const auto& node : frame.nodes) {
                        if (node.name != "Cloud") { continue; }
                        for (const auto& section : node.sections) { cloudStages.emplace_back(section.name); }
                    }
                }
            };
            const auto validateCloudFrame = [](const CloudFrame& frame, std::string_view label) {
                for (size_t i = 0; i < frame.transmittance.size(); ++i) {
                    const float t = frame.transmittance[i];
                    if (!std::isfinite(t) || t < 0.0f || t > 1.0f) {
                        throw std::runtime_error(std::string(label) + ": invalid transmittance at pixel " +
                            std::to_string(i));
                    }
                    if (!std::isfinite(frame.scattering[i][3]) ||
                        std::abs(frame.scattering[i][3] - (1.0f - t)) > 1e-5f) {
                        throw std::runtime_error(std::string(label) + ": coverage mismatch at pixel " +
                            std::to_string(i));
                    }
                    for (uint32_t c = 0; c < 3u; ++c) {
                        const float s = frame.scattering[i][c];
                        const float col = frame.color[i][c];
                        const float bg = frame.background[i][c];
                        const float expected = s + t * bg;
                        if (!std::isfinite(s) || s < 0.0f || !std::isfinite(col) || col < 0.0f ||
                            !std::isfinite(expected) ||
                            std::abs(col - expected) > 1e-4f * std::max(std::abs(expected), 1.0f)) {
                            throw std::runtime_error(std::string(label) + ": non-finite or composite mismatch at pixel " +
                                std::to_string(i));
                        }
                    }
                }
            };
            const auto rec709Lum = [](const std::array<float, 4>& rgb) -> double {
                return 0.2126 * double(rgb[0]) + 0.7152 * double(rgb[1]) + 0.0722 * double(rgb[2]);
            };

            ViewCamera wideSkyCamera = orthoCamera;
            wideSkyCamera.orthographic = false;
            wideSkyCamera.fovDegrees = 60.0f;
            wideSkyCamera.eye = {0.0f, 1.0f, 0.0f};
            wideSkyCamera.center = {0.0f, 1.0f + std::sin(30.0f * kDegToRad), -std::cos(30.0f * kDegToRad)};
            wideSkyCamera.up = {0.0f, 1.0f, 0.0f};
            if (!view.setCamera(wideSkyCamera)) { return RHITestResult::fail("Invalid wide-sky neural cache camera"); }
            view.cameraCut();
            world.setWorldEnvironment(env);
            world.setEnvironmentElapsedSeconds(0.0);

            if (!graph.setNodeRuntimeProperties(cloudId, RenderGraphProperties{
                    {"temporalReconstruction", false},
                    {"shadingMode", "Neural"},
                    {"neuralProfile", "Balanced"},
                    {"neuralBackend", "Auto"},
                    {"farShadowVoxelCache", false},
                    {"farShadowAmortizedUpdates", false}})) {
                return RHITestResult::fail("Could not configure uncached full-frame Neural baseline");
            }
            if (!executor.compile(context.device, graph, kWidth, kHeight, neuralCompileOptions, log)) {
                return RHITestResult::fail("compile uncached full-frame Neural: " + log);
            }
            const auto uncachedNeuralFrame = captureCloudFrame(context, executor, history, *frameReadback,
                "neural-uncached-frame");
            collectCloudStages();
            if (!hasStage(kEnvLutStage) || hasStage("Build cloud far-shadow voxels")) {
                return RHITestResult::fail("Uncached Neural baseline stages mismatch");
            }
            validateCloudFrame(uncachedNeuralFrame, "neural-uncached-frame");

            if (!graph.setNodeRuntimeProperty(cloudId, "farShadowVoxelCache", true)) {
                return RHITestResult::fail("Could not enable farShadowVoxelCache for full-frame Neural comparison");
            }
            if (!executor.compile(context.device, graph, kWidth, kHeight, neuralCompileOptions, log)) {
                return RHITestResult::fail("compile cached full-frame Neural: " + log);
            }
            const auto cachedNeuralFrame = captureCloudFrame(context, executor, history, *frameReadback,
                "neural-cached-frame-build");
            collectCloudStages();
            if (!hasStage(kEnvLutStage) || !hasStage("Build cloud far-shadow voxels")) {
                return RHITestResult::fail("Cached Neural frame did not build RGBA16F far-shadow cache");
            }
            validateCloudFrame(cachedNeuralFrame, "neural-cached-frame-build");

            const auto cachedReuseFrame = captureCloudFrame(context, executor, history, *frameReadback,
                "neural-cached-frame-reuse");
            collectCloudStages();
            if (hasStage("Build cloud far-shadow voxels") ||
                cachedReuseFrame.scattering != cachedNeuralFrame.scattering ||
                cachedReuseFrame.transmittance != cachedNeuralFrame.transmittance ||
                cachedReuseFrame.color != cachedNeuralFrame.color) {
                return RHITestResult::fail("RGBA16F far-shadow cache rebuilt or diverged on steady Neural reuse frame");
            }

            double sumColorLumUncached = 0.0, sumColorLumCached = 0.0;
            double sumCloudLumUncached = 0.0, sumCloudLumCached = 0.0;
            double sumAbsColorLumDiff = 0.0, sumAbsCloudLumDiff = 0.0;
            double maxColorLumDiff = 0.0, maxColorLumDiffRef = 0.0;
            float maxTransmittanceDiff = 0.0f;
            uint64_t cloudyPixels = 0;
            for (size_t i = 0; i < static_cast<size_t>(kFramePixels); ++i) {
                maxTransmittanceDiff = std::max(maxTransmittanceDiff,
                    std::abs(cachedNeuralFrame.transmittance[i] - uncachedNeuralFrame.transmittance[i]));
                const double colU = rec709Lum(uncachedNeuralFrame.color[i]);
                const double colC = rec709Lum(cachedNeuralFrame.color[i]);
                const double colDiff = std::abs(colC - colU);
                sumColorLumUncached += colU;
                sumColorLumCached += colC;
                sumAbsColorLumDiff += colDiff;
                if (colDiff > maxColorLumDiff) {
                    maxColorLumDiff = colDiff;
                    maxColorLumDiffRef = std::max(colU, colC);
                }
                if (uncachedNeuralFrame.transmittance[i] < 0.99f) {
                    const double scU = rec709Lum(uncachedNeuralFrame.scattering[i]);
                    const double scC = rec709Lum(cachedNeuralFrame.scattering[i]);
                    sumCloudLumUncached += scU;
                    sumCloudLumCached += scC;
                    sumAbsCloudLumDiff += std::abs(scC - scU);
                    ++cloudyPixels;
                }
            }
            if (cloudyPixels < kFramePixels / 4u) {
                return RHITestResult::fail("Wide-sky Neural cache test had insufficient cloud coverage (" +
                    std::to_string(cloudyPixels) + " / " + std::to_string(kFramePixels) + " pixels)");
            }
            const double meanColorLumU = sumColorLumUncached / double(kFramePixels);
            const double meanColorLumC = sumColorLumCached / double(kFramePixels);
            const double meanCloudLumU = sumCloudLumUncached / double(cloudyPixels);
            const double meanCloudLumC = sumCloudLumCached / double(cloudyPixels);
            const double meanAbsColorLumDiff = sumAbsColorLumDiff / double(kFramePixels);
            const double meanAbsCloudLumDiff = sumAbsCloudLumDiff / double(cloudyPixels);
            const auto formatCacheStats = [&]() {
                return "meanColorU=" + std::to_string(meanColorLumU) +
                    " meanColorC=" + std::to_string(meanColorLumC) +
                    " meanCloudU=" + std::to_string(meanCloudLumU) +
                    " meanCloudC=" + std::to_string(meanCloudLumC) +
                    " meanAbsColorDiff=" + std::to_string(meanAbsColorLumDiff) +
                    " meanAbsCloudDiff=" + std::to_string(meanAbsCloudLumDiff) +
                    " maxColorDiff=" + std::to_string(maxColorLumDiff) +
                    " maxTDiff=" + std::to_string(maxTransmittanceDiff);
            };
            if (maxTransmittanceDiff > 1e-5f) {
                return RHITestResult::fail("RGBA16F FarShadowCache altered Neural transmittance: " + formatCacheStats());
            }
            if (!(meanColorLumU > 0.0 && meanCloudLumU > 0.0) ||
                std::abs(meanColorLumC - meanColorLumU) > 0.10 * meanColorLumU ||
                std::abs(meanCloudLumC - meanCloudLumU) > 0.15 * meanCloudLumU ||
                meanAbsColorLumDiff > 0.12 * meanColorLumU ||
                meanAbsCloudLumDiff > 0.18 * meanCloudLumU) {
                return RHITestResult::fail("Neural + RGBA16F FarShadowCache luminance diverged from uncached Neural: " +
                    formatCacheStats());
            }
            if (maxColorLumDiff > 0.45 * std::max(maxColorLumDiffRef, meanColorLumU)) {
                return RHITestResult::fail("Neural + RGBA16F FarShadowCache exhibited localized brightness seam outlier: " +
                    formatCacheStats());
            }

            // Exercise 128x32x128 FarShadow wind-drift hysteresis (>= 25 m) and 4-phase amortized updates
            // (farShadowAmortizedUpdates is already compiled as false from step 6).
            auto windyEnv = env;
            windyEnv.weather.windSpeed = 10.0f;
            world.setWorldEnvironment(windyEnv);
            world.setEnvironmentElapsedSeconds(0.0);
            const auto windyInit = captureCloudFrame(context, executor, history, *frameReadback, "neural-wind-hysteresis-init");
            collectCloudStages();
            if (!hasStage("Build cloud far-shadow voxels")) {
                return RHITestResult::fail("Initial windy Neural frame did not build 128x32x128 RGBA16F far-shadow cache");
            }
            validateCloudFrame(windyInit, "neural-wind-hysteresis-init");

            // 10 m and 24 m drift (< 25 m hysteresis threshold) must reuse the built cache with zero rebuild.
            for (double t : {1.0, 2.4}) {
                world.setEnvironmentElapsedSeconds(t);
                const auto holdFrame = captureCloudFrame(context, executor, history, *frameReadback,
                    "neural-wind-hysteresis-hold-" + std::to_string(t));
                collectCloudStages();
                if (hasStage("Build cloud far-shadow voxels") || hasStage("Update cloud far-shadow slice")) {
                    return RHITestResult::fail("FarShadow rebuilt prematurely below 25 m wind-drift hysteresis at t=" +
                        std::to_string(t));
                }
                validateCloudFrame(holdFrame, "neural-wind-hysteresis-hold");
            }

            // 26 m drift (>= 25 m) must initiate a rebuild; subsequent 9 m drift must reuse again.
            world.setEnvironmentElapsedSeconds(2.6);
            const auto driftRebuild = captureCloudFrame(context, executor, history, *frameReadback,
                "neural-wind-hysteresis-rebuild");
            collectCloudStages();
            if (!hasStage("Build cloud far-shadow voxels")) {
                return RHITestResult::fail("FarShadow failed to rebuild after exceeding 25 m wind-drift hysteresis");
            }
            validateCloudFrame(driftRebuild, "neural-wind-hysteresis-rebuild");
            world.setEnvironmentElapsedSeconds(3.5);
            const auto postRebuildHold = captureCloudFrame(context, executor, history, *frameReadback,
                "neural-wind-hysteresis-post-hold");
            collectCloudStages();
            if (hasStage("Build cloud far-shadow voxels")) {
                return RHITestResult::fail("FarShadow rebuilt prematurely at 9 m drift after hysteresis reset");
            }
            validateCloudFrame(postRebuildHold, "neural-wind-hysteresis-post-hold");

            // Amortized 4-phase updates: silent below 25 m drift, 4 partial slices at >= 25 m, silent after swap.
            world.setEnvironmentElapsedSeconds(0.0); // Rewind triggers fresh front build.
            if (!graph.setNodeRuntimeProperty(cloudId, "farShadowAmortizedUpdates", true) ||
                !executor.syncRuntimeProperties(graph)) {
                return RHITestResult::fail("Could not enable farShadowAmortizedUpdates");
            }
            const auto amortInit = captureCloudFrame(context, executor, history, *frameReadback, "neural-amortized-init");
            collectCloudStages();
            if (!hasStage("Build cloud far-shadow voxels")) {
                return RHITestResult::fail("Initial amortized windy Neural frame did not build front far-shadow cache");
            }
            validateCloudFrame(amortInit, "neural-amortized-init");

            world.setEnvironmentElapsedSeconds(1.0); // 10 m drift < 25 m -> no partial update yet.
            const auto amortIdle = captureCloudFrame(context, executor, history, *frameReadback, "neural-amortized-idle");
            collectCloudStages();
            if (hasStage("Build cloud far-shadow voxels") || hasStage("Update cloud far-shadow slice")) {
                return RHITestResult::fail("Amortized FarShadow ran partial slice below 25 m wind-drift threshold");
            }
            validateCloudFrame(amortIdle, "neural-amortized-idle");

            for (uint32_t phase = 0; phase < 4u; ++phase) {
                world.setEnvironmentElapsedSeconds(2.6 + 0.25 * double(phase));
                const auto phaseFrame = captureCloudFrame(context, executor, history, *frameReadback,
                    "neural-amortized-phase-" + std::to_string(phase));
                collectCloudStages();
                if (!hasStage("Update cloud far-shadow slice") || hasStage("Build cloud far-shadow voxels")) {
                    return RHITestResult::fail("Amortized wind update phase " + std::to_string(phase) +
                        " did not execute partial Z-slice update");
                }
                validateCloudFrame(phaseFrame, "neural-amortized-phase-" + std::to_string(phase));
            }
            world.setEnvironmentElapsedSeconds(3.6); // Back grid (frozen at t=2.6) swaps to front -> 10 m drift < 25 m.
            const auto swappedFrame = captureCloudFrame(context, executor, history, *frameReadback,
                "neural-amortized-swapped");
            collectCloudStages();
            if (hasStage("Build cloud far-shadow voxels") || hasStage("Update cloud far-shadow slice")) {
                return RHITestResult::fail("Amortized back-grid swap unexpectedly rebuilt or restarted partial update below 25 m");
            }
            validateCloudFrame(swappedFrame, "neural-amortized-swapped");

            // 7. FollowWorld mode + WeatherState::cloudShadingModel=Neural reuses shared CloudNeuralEnvironmentLut.
            auto followEnv = env;
            followEnv.weather.cloudShadingModel = environment::CloudShadingModel::Neural;
            followEnv.weather.cloudNeuralProfile = 1u;
            world.setWorldEnvironment(followEnv);
            world.setEnvironmentElapsedSeconds(0.0);
            if (!graph.setNodeRuntimeProperties(cloudId, RenderGraphProperties{
                    {"shadingMode", "FollowWorld"},
                    {"temporalReconstruction", false},
                    {"farShadowCacheMode", "Auto"}})) {
                return RHITestResult::fail("Could not configure FollowWorld neural shading");
            }
            if (!executor.compile(context.device, graph, kWidth, kHeight, analyticalCompileOptions, log)) {
                return RHITestResult::fail("compile FollowWorld neural shading: " + log);
            }
            if (executor.outputResource("Cloud.neuralEnvLut") != nullptr) {
                return RHITestResult::fail("FollowWorld mode unexpectedly allocated local Cloud.neuralEnvLut");
            }
            const auto followFrame = captureCloudFrame(context, executor, history, *frameReadback,
                "neural-follow-world-shared-lut");
            collectCloudStages();
            if (hasStage(kEnvLutStage) || !hasStage("Build cloud far-shadow voxels")) {
                return RHITestResult::fail("FollowWorld neural mode did not reuse shared env LUT or enable Auto far-shadow");
            }
            validateCloudFrame(followFrame, "neural-follow-world-shared-lut");

            return RHITestResult::pass(caps.cooperativeVector
                ? "Verified EVNCS v2/v1 assets, all 3 profiles (2x16/2x32/4x64) Portable/CoopVec parity, artistic scales, farShadowCacheMode precedence, 128x32x128 wind-drift hysteresis, and FollowWorld shared env LUT"
                : "Verified EVNCS v2/v1 assets, all 3 profiles (2x16/2x32/4x64) Portable shading, artistic scales, farShadowCacheMode precedence, 128x32x128 wind-drift hysteresis, and FollowWorld shared env LUT (CoopVec unsupported)");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(VolumetricCloudNeuralShadingTest);

std::vector<float> readbackCloudDepthFrame(RHITestContext& context, RenderGraphExecutor& executor, Buffer& readback)
{
    const uint32_t width = executor.width();
    const uint32_t height = executor.height();
    const uint64_t pixelCount = uint64_t(width) * height;
    const uint64_t bytes = pixelCount * sizeof(float);
    auto* output = executor.outputResource("Cloud.cloudDepth");
    if (!output || output->desc.width != width || output->desc.height != height ||
        output->desc.format != Format::R32Sfloat) {
        throw std::runtime_error("Unexpected Cloud.cloudDepth resource descriptor");
    }
    bench::GPUCommands copy(context.graphicsQueue);
    checked(copy.initialize(context.device), "begin cloud depth readback");
    checked(executor.transitionOutput(*copy.commands, "Cloud.cloudDepth", ResourceState::TransferSource),
        "transition cloud depth readback");
    checked(copy.commands->copyTextureToBuffer({
        .texture = output->texture,
        .buffer = checked(readback.slice({0, bytes}), "cloud depth readback slice"),
        .width = width,
        .height = height}), "copy cloud depth");
    const BufferBarrierDesc host{
        .buffer = &readback,
        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::Host, AccessBits::HostRead},
        .range = {.offset = 0, .size = bytes}};
    checked(copy.commands->synchronize({.buffers = {&host, 1}}), "sync cloud depth readback");
    checked(copy.submitAndWait(), "submit cloud depth readback");
    readback.invalidate();
    const void* data = readback.map();
    if (!data) { throw std::runtime_error("Cannot map cloud depth readback"); }
    std::vector<float> depth(static_cast<size_t>(pixelCount));
    std::memcpy(depth.data(), data, static_cast<size_t>(bytes));
    readback.unmap();
    return depth;
}

class VolumetricCloudFroxelNeuralShadingTest final : public RHITest {
public:
    VolumetricCloudFroxelNeuralShadingTest()
    {
        name = "volumetric_cloud_froxel_neural_shading";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        const auto& caps = context.device.capabilities();
        if (!caps.bindlessDescriptorHeap || !caps.meshShader || !caps.taskShader || !caps.geometryShader) {
            return RHITestResult::skip("Volumetric cloud froxel neural shading test requires --rhi-realtime");
        }
        try {
            scene::SceneDocument scene;
            if (!scene.load(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/CornellBox.metallic_scene.json")) {
                return RHITestResult::fail(scene.lastLoadResult().error);
            }
            for (int node : {1, 5, 6, 7}) {
                scene.setObjectVisible(scene.objectForNode(node).entity(), false);
            }
            RenderWorld world;
            world.setScene(&scene);
            world.setEnvironment({.enabled = true, .visible = true});
            environment::WorldEnvironment env;
            env.source = environment::EnvironmentSource::PhysicalAtmosphere;
            env.sun.enabled = true;
            env.sun.direction = float3(-0.6f, -0.8f, 0.0f);
            env.moon.enabled = false;
            env.weather.cloudEnabled = true;
            env.weather.cloudCoverage = 0.85f;
            env.weather.cloudDensity = 0.6f;
            env.weather.cloudBaseAltitudeKm = 1.5f;
            env.weather.cloudTopAltitudeKm = 6.0f;
            env.weather.noiseSeed = 27;
            if (!world.setWorldEnvironment(env)) { return RHITestResult::fail("Invalid physical cloud fixture"); }

            constexpr float kDegToRad = 0.017453292519943295f;
            RenderView view;
            view.setRenderResolution(kWidth, kHeight);
            ViewCamera wideSkyCamera{};
            wideSkyCamera.orthographic = false;
            wideSkyCamera.fovDegrees = 60.0f;
            wideSkyCamera.farPlane = 10000.0f;
            wideSkyCamera.eye = {0.0f, 1.0f, 0.0f};
            wideSkyCamera.center = {0.0f, 1.0f + std::sin(30.0f * kDegToRad), -std::cos(30.0f * kDegToRad)};
            wideSkyCamera.up = {0.0f, 1.0f, 0.0f};
            if (!view.setCamera(wideSkyCamera)) { return RHITestResult::fail("Invalid wide-sky froxel camera"); }

            RenderGraph graph;
            graph.addNode("VisibilityBufferPass", "VBuffer", {{"initialLoad", true}, {"autoLod", false},
                {"enableClusterRtx", false}, {"meshletNormalConeCull", false}, {"visualization", "none"}});
            graph.addNode("VisibilityBufferDeferredPass", "Deferred", {{"outputLinear", true}, {"independentViewClouds", true}});
            graph.addNode("VolumetricCloudViewPass", "Cloud", {
                {"temporalReconstruction", false},
                {"shadingMode", "Neural"},
                {"neuralProfile", "Quality"},
                {"neuralBackend", "Portable"},
                {"farShadowCacheMode", "Auto"},
                {"viewRaySampleMaxCount", 48},
                {"staticAccumulation", false},
                {"skySpatialFilter", false}});
            for (const std::string pin : {"visibility", "depth", "domain", "rasterInfo"}) {
                graph.addEdge("VBuffer." + pin, "Deferred." + pin);
            }
            graph.addEdge("VBuffer.depth", "Cloud.depth");
            graph.addEdge("VBuffer.rasterInfo", "Cloud.rasterInfo");
            graph.addEdge("Deferred.color", "Cloud.sceneColor");
            graph.addEdge("Deferred.cameraAerial", "Cloud.cameraAerial");
            for (auto output : kOutputs) { graph.markOutput(std::string(output)); }

            HistoryResourceManager history;
            checked(history.initialize(context.device), "initialize cloud froxel history");
            RenderGraphExecutor executor;
            executor.bindRenderWorld(&world);
            executor.bindRenderView(&view);
            executor.subsystemHost()->setFixedEnvironmentStepSeconds(0.0);

            const RenderGraphCompileOptions analyticalCompileOptions{.enableDebugReadback = true};
            const RenderGraphCompileOptions neuralCompileOptions{
                .extraOutputs = {"Cloud.neuralEnvLut"},
                .enableDebugReadback = true,
            };
            std::string log;
            if (!executor.compile(context.device, graph, kWidth, kHeight, neuralCompileOptions, log)) {
                return RHITestResult::fail("compile default PerSample baseline: " + log);
            }

            constexpr uint64_t kFramePixels = uint64_t(kWidth) * kHeight;
            constexpr uint64_t kFrameReadbackBytes =
                3u * kFramePixels * sizeof(float) * 4u + kFramePixels * sizeof(float);
            auto frameReadback = checked(context.device.createBuffer({
                .size = kFrameReadbackBytes,
                .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback}), "froxel cloud frame readback");
            auto depthReadback = checked(context.device.createBuffer({
                .size = kFramePixels * sizeof(float),
                .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback}), "froxel cloud depth readback");

            constexpr std::string_view kEnvLutStage = "Build cloud neural environment LUT";
            constexpr std::string_view kFroxelRangeOccStage = "Cloud froxel range and occupancy";
            constexpr std::string_view kFroxelCompactStage = "Cloud froxel dilate and compact";
            constexpr std::string_view kFroxelShadeStage = "Cloud froxel neural shading";
            constexpr std::string_view kFroxelTemporalStage = "Cloud froxel temporal filter";
            constexpr std::string_view kNearCompositeStage = "Cloud near integration and composite";
            constexpr std::string_view kSpatialStage = "Cloud spatial reconstruction";

            const uint32_t cloudId = graph.findNode("Cloud")->id;
            std::vector<std::string> cloudStages;
            const auto collectStages = [&]() {
                auto frames = checked(executor.collectCompletedGpuExecutionStats(), "read cloud froxel stages");
                cloudStages.clear();
                for (const auto& frame : frames) {
                    for (const auto& node : frame.nodes) {
                        if (node.name != "Cloud") { continue; }
                        for (const auto& section : node.sections) { cloudStages.emplace_back(section.name); }
                    }
                }
            };
            const auto hasStage = [&](std::string_view stage) {
                return std::ranges::find(cloudStages, stage) != cloudStages.end();
            };
            const auto hasAllFroxelStages = [&]() {
                return hasStage(kFroxelRangeOccStage) && hasStage(kFroxelCompactStage) &&
                    hasStage(kFroxelShadeStage) && hasStage(kFroxelTemporalStage);
            };
            const auto hasAnyFroxelStage = [&]() {
                return hasStage(kFroxelRangeOccStage) || hasStage(kFroxelCompactStage) ||
                    hasStage(kFroxelShadeStage) || hasStage(kFroxelTemporalStage);
            };
            const auto rec709Lum = [](const std::array<float, 4>& rgb) -> double {
                return 0.2126 * double(rgb[0]) + 0.7152 * double(rgb[1]) + 0.0722 * double(rgb[2]);
            };
            const auto validateFrameAndDepth = [&](const CloudFrame& frame, const std::vector<float>& depth,
                                                   std::string_view label, uint64_t& outCloudyPixels,
                                                   double& outMeanCloudLum, double& outMeanColorLum) {
                outCloudyPixels = 0;
                double sumCloudLum = 0.0;
                double sumColorLum = 0.0;
                for (size_t i = 0; i < frame.transmittance.size(); ++i) {
                    const float t = frame.transmittance[i];
                    const float d = depth[i];
                    if (!std::isfinite(t) || t < 0.0f || t > 1.0f) {
                        throw std::runtime_error(std::string(label) + ": invalid transmittance at pixel " +
                            std::to_string(i));
                    }
                    if (!std::isfinite(d) || d < 0.0f) {
                        throw std::runtime_error(std::string(label) + ": invalid cloudDepth at pixel " +
                            std::to_string(i));
                    }
                    if (!std::isfinite(frame.scattering[i][3]) ||
                        std::abs(frame.scattering[i][3] - (1.0f - t)) > 1e-4f) {
                        throw std::runtime_error(std::string(label) + ": coverage mismatch at pixel " +
                            std::to_string(i));
                    }
                    if (t < 0.99f && d <= 0.0f) {
                        throw std::runtime_error(std::string(label) + ": cloudy pixel missing positive cloudDepth at " +
                            std::to_string(i));
                    }
                    for (uint32_t c = 0; c < 3u; ++c) {
                        const float s = frame.scattering[i][c];
                        const float col = frame.color[i][c];
                        const float bg = frame.background[i][c];
                        const float expected = s + t * bg;
                        if (!std::isfinite(s) || s < 0.0f || !std::isfinite(col) || col < 0.0f ||
                            !std::isfinite(expected) ||
                            std::abs(col - expected) > 1e-4f * std::max(std::abs(expected), 1.0f)) {
                            throw std::runtime_error(std::string(label) + ": non-finite or composite mismatch at pixel " +
                                std::to_string(i));
                        }
                    }
                    sumColorLum += rec709Lum(frame.color[i]);
                    if (t < 0.99f) {
                        sumCloudLum += rec709Lum(frame.scattering[i]);
                        ++outCloudyPixels;
                    }
                }
                outMeanColorLum = sumColorLum / double(frame.transmittance.size());
                outMeanCloudLum = outCloudyPixels > 0 ? (sumCloudLum / double(outCloudyPixels)) : 0.0;
            };

            // 1. Default neuralEvaluationMode ("PerSample") must produce zero Froxel stages.
            const auto perSampleDay = captureCloudFrame(context, executor, history, *frameReadback, "persample-day-quality");
            const auto perSampleDayDepth = readbackCloudDepthFrame(context, executor, *depthReadback);
            collectStages();
            if (hasAnyFroxelStage() || !hasStage(kEnvLutStage)) {
                return RHITestResult::fail("Default PerSample neural mode unexpectedly dispatched Froxel stages");
            }
            uint64_t perSampleCloudy = 0;
            double perSampleCloudLum = 0.0, perSampleColorLum = 0.0;
            validateFrameAndDepth(perSampleDay, perSampleDayDepth, "persample-day-quality",
                perSampleCloudy, perSampleCloudLum, perSampleColorLum);
            if (perSampleCloudy < kFramePixels / 4u || !(perSampleCloudLum > 0.0)) {
                return RHITestResult::fail("PerSample daylight baseline had insufficient cloud coverage or zero luminance");
            }

            // 2. Neural + Froxel + Quality (4x64) on Portable and CoopVec (if supported) + parity vs PerSample.
            if (!graph.setNodeRuntimeProperty(cloudId, "neuralEvaluationMode", "Froxel")) {
                return RHITestResult::fail("Could not set neuralEvaluationMode=Froxel");
            }
            if (!executor.compile(context.device, graph, kWidth, kHeight, neuralCompileOptions, log)) {
                return RHITestResult::fail("compile Froxel Quality Portable: " + log);
            }
            view.cameraCut();
            const auto froxelPortableDay = captureCloudFrame(context, executor, history, *frameReadback, "froxel-day-portable");
            const auto froxelPortableDepth = readbackCloudDepthFrame(context, executor, *depthReadback);
            collectStages();
            if (!hasAllFroxelStages()) {
                return RHITestResult::fail("Froxel Quality Portable did not execute all 4 Froxel stages");
            }
            uint64_t froxelPortableCloudy = 0;
            double froxelPortableCloudLum = 0.0, froxelPortableColorLum = 0.0;
            validateFrameAndDepth(froxelPortableDay, froxelPortableDepth, "froxel-day-portable",
                froxelPortableCloudy, froxelPortableCloudLum, froxelPortableColorLum);
            if (froxelPortableCloudy < kFramePixels / 4u || !(froxelPortableCloudLum > 0.0)) {
                return RHITestResult::fail("Froxel Quality Portable produced insufficient clouds or zero luminance");
            }
            {
                float maxTDiff = 0.0f;
                double sumAbsColorDiff = 0.0, sumAbsCloudDiff = 0.0;
                for (size_t i = 0; i < static_cast<size_t>(kFramePixels); ++i) {
                    maxTDiff = std::max(maxTDiff, std::abs(froxelPortableDay.transmittance[i] - perSampleDay.transmittance[i]));
                    sumAbsColorDiff += std::abs(rec709Lum(froxelPortableDay.color[i]) - rec709Lum(perSampleDay.color[i]));
                    if (perSampleDay.transmittance[i] < 0.99f) {
                        sumAbsCloudDiff += std::abs(rec709Lum(froxelPortableDay.scattering[i]) - rec709Lum(perSampleDay.scattering[i]));
                    }
                }
                const double meanAbsColorDiff = sumAbsColorDiff / double(kFramePixels);
                const double meanAbsCloudDiff = sumAbsCloudDiff / double(perSampleCloudy);
                if (maxTDiff > 1e-4f ||
                    std::abs(froxelPortableColorLum - perSampleColorLum) > 0.15 * perSampleColorLum ||
                    std::abs(froxelPortableCloudLum - perSampleCloudLum) > 0.20 * perSampleCloudLum ||
                    meanAbsColorDiff > 0.18 * perSampleColorLum ||
                    meanAbsCloudDiff > 0.25 * perSampleCloudLum) {
                    return RHITestResult::fail("Froxel Quality Portable diverged from PerSample 4x64: maxTDiff=" +
                        std::to_string(maxTDiff) + " meanCloudP=" + std::to_string(perSampleCloudLum) +
                        " meanCloudF=" + std::to_string(froxelPortableCloudLum) +
                        " meanAbsCloudDiff=" + std::to_string(meanAbsCloudDiff));
                }
            }

            if (caps.cooperativeVector) {
                if (!graph.setNodeRuntimeProperty(cloudId, "neuralBackend", "CoopVec") ||
                    !executor.syncRuntimeProperties(graph)) {
                    return RHITestResult::fail("Could not live-switch Froxel Quality to CoopVec");
                }
                view.cameraCut();
                const auto froxelCoopDay = captureCloudFrame(context, executor, history, *frameReadback, "froxel-day-coopvec");
                const auto froxelCoopDepth = readbackCloudDepthFrame(context, executor, *depthReadback);
                collectStages();
                if (!hasAllFroxelStages()) {
                    return RHITestResult::fail("Froxel Quality CoopVec did not execute all 4 Froxel stages");
                }
                uint64_t froxelCoopCloudy = 0;
                double froxelCoopCloudLum = 0.0, froxelCoopColorLum = 0.0;
                validateFrameAndDepth(froxelCoopDay, froxelCoopDepth, "froxel-day-coopvec",
                    froxelCoopCloudy, froxelCoopCloudLum, froxelCoopColorLum);
                for (size_t i = 0; i < static_cast<size_t>(kFramePixels); ++i) {
                    if (std::abs(froxelCoopDay.transmittance[i] - froxelPortableDay.transmittance[i]) > 1e-5f) {
                        return RHITestResult::fail("Froxel CoopVec vs Portable transmittance mismatch at pixel " +
                            std::to_string(i));
                    }
                    for (uint32_t c = 0; c < 3u; ++c) {
                        const float a = froxelCoopDay.scattering[i][c];
                        const float b = froxelPortableDay.scattering[i][c];
                        const float tol = 1e-3f + 0.03f * std::max(std::abs(a), std::abs(b));
                        if (std::abs(a - b) > tol) {
                            return RHITestResult::fail("Froxel CoopVec vs Portable scattering parity exceeded tolerance at pixel " +
                                std::to_string(i) + " channel " + std::to_string(c) + ": coop=" +
                                std::to_string(a) + " portable=" + std::to_string(b));
                        }
                    }
                }
            }

            // 3. Moon-only night (0.26 lux, Sun -35 deg): froxelRadianceScale must prevent FP16 night underflow.
            if (!graph.setNodeRuntimeProperty(cloudId, "neuralBackend", "Auto") ||
                !executor.syncRuntimeProperties(graph)) {
                return RHITestResult::fail("Could not switch Froxel backend to Auto");
            }
            auto nightEnv = env;
            nightEnv.sun.enabled = true;
            nightEnv.sun.direction = float3(-std::cos(35.0f * kDegToRad), std::sin(35.0f * kDegToRad), 0.0f);
            nightEnv.moon.enabled = true;
            nightEnv.moon.direction = float3(0.0f, -1.0f, 0.0f);
            if (!world.setWorldEnvironment(nightEnv)) { return RHITestResult::fail("Invalid night cloud fixture"); }
            view.cameraCut();
            const auto froxelNight = captureCloudFrame(context, executor, history, *frameReadback, "froxel-night-moon");
            const auto froxelNightDepth = readbackCloudDepthFrame(context, executor, *depthReadback);
            collectStages();
            if (!hasAllFroxelStages()) {
                return RHITestResult::fail("Froxel moonlit night did not execute all 4 Froxel stages");
            }
            uint64_t froxelNightCloudy = 0;
            double froxelNightCloudLum = 0.0, froxelNightColorLum = 0.0;
            validateFrameAndDepth(froxelNight, froxelNightDepth, "froxel-night-moon",
                froxelNightCloudy, froxelNightCloudLum, froxelNightColorLum);
            if (froxelNightCloudy < kFramePixels / 4u || !(froxelNightCloudLum > 1e-10)) {
                return RHITestResult::fail("Froxel moonlit night underflowed to zero or lacked cloud luminance: lum=" +
                    std::to_string(froxelNightCloudLum));
            }
            if (!graph.setNodeRuntimeProperty(cloudId, "neuralEvaluationMode", "PerSample") ||
                !executor.compile(context.device, graph, kWidth, kHeight, neuralCompileOptions, log)) {
                return RHITestResult::fail("compile PerSample night comparison: " + log);
            }
            const auto perSampleNight = captureCloudFrame(context, executor, history, *frameReadback, "persample-night-moon");
            const auto perSampleNightDepth = readbackCloudDepthFrame(context, executor, *depthReadback);
            collectStages();
            if (hasAnyFroxelStage()) {
                return RHITestResult::fail("PerSample night comparison unexpectedly executed Froxel stages");
            }
            uint64_t perSampleNightCloudy = 0;
            double perSampleNightCloudLum = 0.0, perSampleNightColorLum = 0.0;
            validateFrameAndDepth(perSampleNight, perSampleNightDepth, "persample-night-moon",
                perSampleNightCloudy, perSampleNightCloudLum, perSampleNightColorLum);
            if (!(perSampleNightCloudLum > 1e-10) ||
                std::abs(froxelNightCloudLum - perSampleNightCloudLum) > 0.25 * perSampleNightCloudLum) {
                return RHITestResult::fail("Froxel moonlit night cloud radiance diverged from PerSample: froxel=" +
                    std::to_string(froxelNightCloudLum) + " perSample=" + std::to_string(perSampleNightCloudLum));
            }

            // 4. Extreme neuralMultiScatterScale = 4.0 in bright daylight: zero Inf/NaN, monotonic gain.
            world.setWorldEnvironment(env);
            if (!graph.setNodeRuntimeProperty(cloudId, "neuralEvaluationMode", "Froxel") ||
                !executor.compile(context.device, graph, kWidth, kHeight, neuralCompileOptions, log)) {
                return RHITestResult::fail("recompile Froxel for extreme scale test: " + log);
            }
            view.cameraCut();
            const auto froxelScale1 = captureCloudFrame(context, executor, history, *frameReadback, "froxel-scale-1");
            const auto froxelScale1Depth = readbackCloudDepthFrame(context, executor, *depthReadback);
            collectStages();
            uint64_t scale1Cloudy = 0;
            double scale1CloudLum = 0.0, scale1ColorLum = 0.0;
            validateFrameAndDepth(froxelScale1, froxelScale1Depth, "froxel-scale-1",
                scale1Cloudy, scale1CloudLum, scale1ColorLum);
            if (!graph.setNodeRuntimeProperty(cloudId, "neuralMultiScatterScale", 4.0f) ||
                !executor.syncRuntimeProperties(graph)) {
                return RHITestResult::fail("Could not set neuralMultiScatterScale=4.0");
            }
            const auto froxelScale4 = captureCloudFrame(context, executor, history, *frameReadback, "froxel-scale-4");
            const auto froxelScale4Depth = readbackCloudDepthFrame(context, executor, *depthReadback);
            collectStages();
            if (!hasAllFroxelStages()) {
                return RHITestResult::fail("Froxel scale=4.0 did not execute all 4 Froxel stages");
            }
            uint64_t scale4Cloudy = 0;
            double scale4CloudLum = 0.0, scale4ColorLum = 0.0;
            validateFrameAndDepth(froxelScale4, froxelScale4Depth, "froxel-scale-4",
                scale4Cloudy, scale4CloudLum, scale4ColorLum);
            if (!(scale4CloudLum > scale1CloudLum * 1.15)) {
                return RHITestResult::fail("Froxel neuralMultiScatterScale=4.0 did not increase cloud radiance cleanly");
            }
            if (!graph.setNodeRuntimeProperty(cloudId, "neuralMultiScatterScale", 1.0f) ||
                !executor.syncRuntimeProperties(graph)) {
                return RHITestResult::fail("Could not restore neuralMultiScatterScale=1.0");
            }

            // 5. VoxelCloud + neuralEvaluationMode="Froxel" seamlessly falls back to PerSample without Froxel stages.
            auto voxelEnv = env;
            voxelEnv.weather.voxelCloud = environment::VoxelCloudBounds{
                {-1200.0f, 1550.0f, -1200.0f}, {1200.0f, 2650.0f, 1200.0f}};
            if (!world.setWorldEnvironment(voxelEnv)) { return RHITestResult::fail("Invalid VoxelCloud fixture"); }
            const auto voxelFallback = captureCloudFrame(context, executor, history, *frameReadback, "froxel-voxel-fallback");
            const auto voxelFallbackDepth = readbackCloudDepthFrame(context, executor, *depthReadback);
            collectStages();
            if (hasAnyFroxelStage()) {
                return RHITestResult::fail("VoxelCloud with neuralEvaluationMode=Froxel unexpectedly ran Froxel stages");
            }
            uint64_t voxelCloudy = 0;
            double voxelCloudLum = 0.0, voxelColorLum = 0.0;
            validateFrameAndDepth(voxelFallback, voxelFallbackDepth, "froxel-voxel-fallback",
                voxelCloudy, voxelCloudLum, voxelColorLum);
            world.setWorldEnvironment(env);

            // 6. splitNearFarIntegration = true + Froxel runs cleanly (Froxel far >= 500 m + PerSample near < 500 m).
            if (!graph.setNodeRuntimeProperties(cloudId, RenderGraphProperties{
                    {"temporalReconstruction", true},
                    {"splitNearFarIntegration", true},
                    {"shadingMode", "Neural"},
                    {"neuralEvaluationMode", "Froxel"},
                    {"neuralProfile", "Quality"},
                    {"neuralBackend", "Auto"},
                    {"farShadowCacheMode", "Auto"},
                    {"viewRaySampleMaxCount", 48},
                    {"staticAccumulation", false},
                    {"skySpatialFilter", false}})) {
                return RHITestResult::fail("Could not configure splitNearFarIntegration + Froxel");
            }
            if (!executor.compile(context.device, graph, kWidth, kHeight, neuralCompileOptions, log)) {
                return RHITestResult::fail("compile splitNearFarIntegration + Froxel: " + log);
            }
            ViewCamera insideCloudCam = wideSkyCamera;
            insideCloudCam.eye = {0.0f, 1800.0f, 0.0f};
            insideCloudCam.center = {0.0f, 1801.0f, -1.0f};
            if (!view.setCamera(insideCloudCam)) { return RHITestResult::fail("Invalid inside-cloud split camera"); }
            view.cameraCut();
            for (uint32_t frame = 0; frame < 2u; ++frame) {
                const auto splitFrame = captureCloudFrame(context, executor, history, *frameReadback,
                    "froxel-split-" + std::to_string(frame));
                const auto splitDepth = readbackCloudDepthFrame(context, executor, *depthReadback);
                collectStages();
                if (!hasAllFroxelStages() || !hasStage(kNearCompositeStage)) {
                    return RHITestResult::fail("splitNearFarIntegration + Froxel missing Froxel or near-composite stages");
                }
                uint64_t splitCloudy = 0;
                double splitCloudLum = 0.0, splitColorLum = 0.0;
                validateFrameAndDepth(splitFrame, splitDepth, "froxel-split",
                    splitCloudy, splitCloudLum, splitColorLum);
                if (splitCloudy == 0 || !(splitCloudLum > 0.0)) {
                    return RHITestResult::fail("splitNearFarIntegration + Froxel produced empty or zero-luminance cloud");
                }
            }

            // 7. Multi-frame dynamic wind (10 m/s) + camera pan exercises Stage F2 temporal reprojection,
            // followed by live toggling Froxel -> PerSample -> Analytical -> Froxel.
            if (!graph.setNodeRuntimeProperty(cloudId, "splitNearFarIntegration", false) ||
                !executor.compile(context.device, graph, kWidth, kHeight, neuralCompileOptions, log)) {
                return RHITestResult::fail("recompile Froxel temporal wind+pan: " + log);
            }
            auto windyEnv = env;
            windyEnv.weather.windSpeed = 10.0f;
            world.setWorldEnvironment(windyEnv);
            world.setEnvironmentElapsedSeconds(0.0);
            if (!view.setCamera(wideSkyCamera)) { return RHITestResult::fail("Restore wide-sky camera"); }
            view.cameraCut();

            double firstPanLum = 0.0;
            for (uint32_t frame = 0; frame < 6u; ++frame) {
                world.setEnvironmentElapsedSeconds(0.1 * double(frame));
                const float yawRad = float(frame) * 1.5f * kDegToRad;
                ViewCamera panCam = wideSkyCamera;
                const float horiz = std::cos(30.0f * kDegToRad);
                panCam.center = {
                    std::sin(yawRad) * horiz,
                    1.0f + std::sin(30.0f * kDegToRad),
                    -std::cos(yawRad) * horiz,
                };
                if (!view.setCamera(panCam)) { return RHITestResult::fail("Invalid camera pan step"); }
                const auto panFrame = captureCloudFrame(context, executor, history, *frameReadback,
                    "froxel-wind-pan-" + std::to_string(frame));
                const auto panDepth = readbackCloudDepthFrame(context, executor, *depthReadback);
                collectStages();
                if (!hasAllFroxelStages()) {
                    return RHITestResult::fail("Froxel dynamic wind+pan frame " + std::to_string(frame) +
                        " missing Froxel stages");
                }
                uint64_t panCloudy = 0;
                double panCloudLum = 0.0, panColorLum = 0.0;
                validateFrameAndDepth(panFrame, panDepth, "froxel-wind-pan",
                    panCloudy, panCloudLum, panColorLum);
                if (panCloudy < kFramePixels / 4u || !(panCloudLum > 0.0)) {
                    return RHITestResult::fail("Froxel dynamic wind+pan frame " + std::to_string(frame) +
                        " lost cloud coverage or luminance");
                }
                if (frame == 0u) {
                    firstPanLum = panCloudLum;
                } else if (panCloudLum < 0.4 * firstPanLum || panCloudLum > 2.5 * firstPanLum) {
                    return RHITestResult::fail("Froxel dynamic wind+pan luminance instability at frame " +
                        std::to_string(frame) + ": lum=" + std::to_string(panCloudLum) +
                        " first=" + std::to_string(firstPanLum));
                }
            }

            // Live toggle Froxel -> PerSample -> Analytical -> Froxel.
            if (!graph.setNodeRuntimeProperty(cloudId, "neuralEvaluationMode", "PerSample") ||
                !executor.compile(context.device, graph, kWidth, kHeight, neuralCompileOptions, log)) {
                return RHITestResult::fail("toggle Froxel -> PerSample: " + log);
            }
            const auto backPerSample = captureCloudFrame(context, executor, history, *frameReadback, "toggle-persample");
            const auto backPerSampleDepth = readbackCloudDepthFrame(context, executor, *depthReadback);
            collectStages();
            if (hasAnyFroxelStage() || !hasStage(kSpatialStage)) {
                return RHITestResult::fail("Froxel -> PerSample toggle retained Froxel stages or skipped history reset");
            }
            uint64_t toggleCloudy = 0;
            double toggleCloudLum = 0.0, toggleColorLum = 0.0;
            validateFrameAndDepth(backPerSample, backPerSampleDepth, "toggle-persample",
                toggleCloudy, toggleCloudLum, toggleColorLum);

            if (!graph.setNodeRuntimeProperty(cloudId, "shadingMode", "Analytical") ||
                !executor.compile(context.device, graph, kWidth, kHeight, analyticalCompileOptions, log)) {
                return RHITestResult::fail("toggle PerSample -> Analytical: " + log);
            }
            const auto backAnalytical = captureCloudFrame(context, executor, history, *frameReadback, "toggle-analytical");
            const auto backAnalyticalDepth = readbackCloudDepthFrame(context, executor, *depthReadback);
            collectStages();
            if (hasAnyFroxelStage() || hasStage(kEnvLutStage)) {
                return RHITestResult::fail("PerSample -> Analytical toggle retained Froxel or neural env LUT stages");
            }
            validateFrameAndDepth(backAnalytical, backAnalyticalDepth, "toggle-analytical",
                toggleCloudy, toggleCloudLum, toggleColorLum);

            if (!graph.setNodeRuntimeProperty(cloudId, "shadingMode", "Neural") ||
                !graph.setNodeRuntimeProperty(cloudId, "neuralEvaluationMode", "Froxel") ||
                !executor.compile(context.device, graph, kWidth, kHeight, neuralCompileOptions, log)) {
                return RHITestResult::fail("toggle Analytical -> Froxel: " + log);
            }
            const auto backFroxel = captureCloudFrame(context, executor, history, *frameReadback, "toggle-back-froxel");
            const auto backFroxelDepth = readbackCloudDepthFrame(context, executor, *depthReadback);
            collectStages();
            if (!hasAllFroxelStages()) {
                return RHITestResult::fail("Analytical -> Froxel re-enable did not run all 4 Froxel stages");
            }
            validateFrameAndDepth(backFroxel, backFroxelDepth, "toggle-back-froxel",
                toggleCloudy, toggleCloudLum, toggleColorLum);

            return RHITestResult::pass(caps.cooperativeVector
                ? "Verified Froxel EVNCS 4-stage indirect pipeline (4x64 Portable & CoopVec parity vs PerSample), moonlit night scaling, scale=4.0 stability, VoxelCloud fallback, split near/far, dynamic wind+pan temporal reprojection, and Froxel/PerSample/Analytical resource lifecycle"
                : "Verified Froxel EVNCS 4-stage indirect pipeline (4x64 Portable parity vs PerSample), moonlit night scaling, scale=4.0 stability, VoxelCloud fallback, split near/far, dynamic wind+pan temporal reprojection, and Froxel/PerSample/Analytical resource lifecycle (CoopVec unsupported)");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(VolumetricCloudFroxelNeuralShadingTest);

} // namespace
} // namespace metallic::tests
