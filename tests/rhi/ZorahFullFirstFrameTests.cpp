#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Streamer/MeshletStreamResidency.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <numbers>
#include <set>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace metallic::tests {
namespace {
using namespace render;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

void requireFull(bool condition, const std::string& message)
{
    if (!condition) { throw std::runtime_error(message); }
}

constexpr uint32_t kFullRouteFrames = 360;

// Same seven keyframes and horizontal motion as EditorFullRoamBenchmark's
// default six-unit route, sampled at both endpoints and 358 interior poses.
Json fullRouteCamera(const Json& base, uint32_t frame)
{
    struct Point { double t, forward, yaw; };
    constexpr Point points[] = {
        {0, 0, 0}, {1.0/12, 0, 0}, {1.0/3, 1, 0}, {4.0/9, 1, 65},
        {2.0/3, 1, -65}, {8.0/9, 0, 0}, {1, 0, 0}};
    const double t = double(frame) / (kFullRouteFrames - 1);
    size_t segment = 0;
    while (segment + 2 < std::size(points) && t >= points[segment + 1].t) { ++segment; }
    const auto& a = points[segment];
    const auto& b = points[segment + 1];
    const double u = (t - a.t) / (b.t - a.t);
    const double distance = 6.0 * (a.forward * (1 - u) + b.forward * u);
    const double angle = (a.yaw * (1 - u) + b.yaw * u) * std::numbers::pi / 180.0;
    const double dx = base.at("center")[0].get<double>() - base.at("eye")[0].get<double>();
    const double dz = base.at("center")[2].get<double>() - base.at("eye")[2].get<double>();
    const double length = std::hypot(dx, dz);
    requireFull(length >= 1e-6, "Full route requires a horizontal view direction");
    auto camera = base;
    const double x = base.at("eye")[0].get<double>() + dx / length * distance;
    const double z = base.at("eye")[2].get<double>() + dz / length * distance;
    camera["eye"][0] = x;
    camera["eye"][2] = z;
    camera["center"][0] = x + std::cos(angle)*dx + std::sin(angle)*dz;
    camera["center"][2] = z - std::sin(angle)*dx + std::cos(angle)*dz;
    return camera;
}

Json fullRouteSample(const SceneStreamingProfile& stream, const DeviceMemoryBudget& memory)
{
    const auto& heap = memory.heaps[memory.primaryDeviceLocalHeap];
    return {{"frame", stream.frameIndex}, {"feedbackFrame", stream.feedbackFrame},
        {"generation", stream.generation}, {"loadFailures", stream.loadFailures},
        {"geometryBytes", stream.geometryUsedBytes}, {"geometryCapacity", stream.geometryBudgetBytes},
        {"uploadQueued", stream.uploadQueued}, {"ioQueued", stream.ioQueued}, {"ioActive", stream.ioActive},
        {"residentPages", stream.residentPages}, {"clasBytes", stream.clasUsedBytes},
        {"clasAllocatedBytes", stream.clasAllocatedBytes}, {"clasRejectedPages", stream.clasRejectedPages},
        {"uploads", stream.uploads}, {"evictions", stream.evictions},
        {"allocationFailures", stream.allocationFailures}, {"requestOverflows", stream.requestOverflows},
        {"allocationBudgetDeferrals", stream.allocationBudgetDeferrals},
        {"allocationPageLimit", stream.allocationPageLimit}, {"allocationByteLimit", stream.allocationByteLimit},
        {"allocationFragmentation", stream.allocationFragmentation}, {"demandQueueDeferrals", stream.demandQueueDeferrals},
        {"allocationEvictionSchedulingFailures", stream.allocationEvictionSchedulingFailures},
        {"allocationStorageFailures", stream.allocationStorageFailures},
        {"allocationAddressRangeOverflows", stream.allocationAddressRangeOverflows},
        {"allocationAttempts", stream.cpuWork.allocationAttempts},
        {"budgetRetrySuppressed", stream.cpuWork.budgetRetrySuppressed},
        {"gpuLoadRequests", stream.gpuLoadRequests}, {"heapUsageBytes", heap.usageBytes},
        {"heapBudgetBytes", heap.budgetBytes}, {"availableBytes", memory.availableBytes},
        {"trackedDeviceLocalBytes", memory.trackedDeviceLocalBytes},
        {"prefetch", {{"predictiveEnabled", stream.predictivePrefetchEnabled},
            {"forecastActive", stream.prefetchForecastActive}, {"enabled", stream.prefetchEnabled},
            {"memoryWatermarkBlocked", stream.prefetchMemoryWatermarkBlocked}, {"queueBlocked", stream.prefetchQueueBlocked},
            {"gpuRequests", stream.prefetchGpuRequests}, {"gpuDropped", stream.prefetchGpuDropped},
            {"gpuLimit", stream.prefetchGpuLimit}, {"memoryDeferrals", stream.prefetchMemoryDeferrals},
            {"queueDeferrals", stream.prefetchQueueDeferrals},
            {"horizonMilliseconds", stream.prefetchHorizonMilliseconds},
            {"demandReserveBytes", stream.geometryDemandReserveBytes},
            {"demandLatencyP95Milliseconds", stream.prefetchDemandLatencyP95Milliseconds},
            {"latencySamples", stream.prefetchLatencySamples},
            {"totalDeferred", stream.totalPrefetchDeferred},
            {"totalAdmitted", stream.totalPrefetchAdmitted}, {"totalUsed", stream.totalPrefetchUsed}}},
        {"lodTransitions", {{"enabled", stream.lodTransitionTelemetryEnabled},
            {"ownPageBlockedGroups", stream.lodOwnPageBlockedGroups},
            {"catchupSelectedClusters", stream.lodCatchupSelectedClusters}}}};
}

class ZorahFullFirstFrameTest final : public RHITest {
public:
    ZorahFullFirstFrameTest() { type = RHITestType::Rendering; name = "zorah_full_first_frame"; }

    RHITestResult run(RHITestContext& context) override
    {
        if (!std::getenv("METALLIC_TEST_ZORAH_FULL")) {
            return RHITestResult::skip("Set METALLIC_TEST_ZORAH_FULL=1 after the complete Z5 cook");
        }
        const auto directory = std::filesystem::absolute(context.outputDirectory);
        std::filesystem::create_directories(directory);
        const char* skipMiniValue = std::getenv("METALLIC_ZORAH_FULL_SKIP_MINI");
        const bool switchFromMiniZorah = !(skipMiniValue && std::string_view(skipMiniValue) == "1");
        Json report{{"status", "running"}, {"protocol", "zorah-full-first-frame-v1"},
            {"width", 960}, {"height", 540}, {"dlss", false}, {"switchFromMiniZorah", switchFromMiniZorah}, {"validation",context.enableValidation},
            {"skipMeshesApplied", false}, {"runs", Json::array()}};
        const auto save = [&]() {
            std::ofstream file(directory / "ZorahFullFirstFrame.json");
            file << report.dump(2) << '\n';
            file.close();
            requireFull(bool(file), "Cannot write ZorahFullFirstFrame.json");
        };
        try {
            save();
            std::string log;
            // Keep the graphs, shaders and environment from this checkout.
            // Large source assets and the corresponding cooks can live elsewhere.
            const auto loadSample = [&](const char* id, RenderSampleLoadResult& result) {
                requireFull(loadBuiltInRenderSample(id, result, log), log);
                if (const char* root = std::getenv("METALLIC_ZORAH_ASSET_ROOT"); root && *root) {
                    const auto resolve = [&](const std::filesystem::path& path) {
                        return (std::filesystem::absolute(root) / path.lexically_relative("Asset")).generic_string();
                    };
                    requireFull(setRenderSampleScenePath(result, resolve(result.desc.scenePath), log), log);
                    const auto* node = result.graph.findNode("VBuffer");
                    const auto path = node->properties.at("streamAssetPath").get<std::string>();
                    requireFull(result.graph.setNodeRuntimeProperty(node->id, "streamAssetPath", resolve(path)),
                        "Could not select the external geometry cache");
                }
            };
            RenderSampleLoadResult sample;
            loadSample(kGPUDrivenZorahFullSampleId, sample);
            requireFull(!sample.desc.loadSceneInEditor, "Full sample must bypass resident import");
            auto graph = sample.graph;
            if (const char* cache = std::getenv("METALLIC_ZORAH_FULL_CACHE"); cache && *cache) {
                requireFull(graph.setNodeRuntimeProperty(graph.findNode("VBuffer")->id, "streamAssetPath", cache),
                    "Could not select the Full geometry cache");
            }
            const char* route = std::getenv("METALLIC_ZORAH_FULL_ROUTE");
            const bool predictive = route && std::string_view(route) == "predictive";
            uint32_t routeWarmup = 0;
            if (route) {
                if (const char* value = std::getenv("METALLIC_ZORAH_FULL_ROUTE_WARMUP_FRAMES")) {
                    const std::string_view text(value);
                    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), routeWarmup);
                    requireFull(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size(),
                        "METALLIC_ZORAH_FULL_ROUTE_WARMUP_FRAMES must be an unsigned frame count");
                }
                requireFull(predictive || std::string_view(route) == "static",
                    "METALLIC_ZORAH_FULL_ROUTE must be static or predictive");
                const auto node = graph.findNode("VBuffer")->id;
                requireFull(graph.setNodeRuntimeProperty(node, "predictivePrefetch", predictive) &&
                    graph.setNodeRuntimeProperty(node, "enableLodTransitionTelemetry", true),
                    "Cannot configure Full route diagnostics");
                report["route"] = {{"poses", kFullRouteFrames}, {"warmupFrames", routeWarmup},
                    {"prefetch", route}, {"performanceComparable", false}};
            }
            const auto effectiveProperties = [&](const char* name) {
                const auto* node = graph.findNode(name);
                auto properties = node->properties;
                properties.merge_patch(node->runtimeProperties);
                return properties;
            };
            graph.markOutput("VBuffer.color");
            graph.markOutput("Deferred.color");
            // The headless path keeps the authored internal extent and presents
            // at 960x540 without DLSS. It is not an interactive timing baseline.
            graph.removeNode(graph.findNode("DLSSSR")->id);
            graph.removeNode(graph.findNode("DLSSNR")->id);
            graph.addEdge("Deferred.color", "AutoExposure.source");
            graph.addEdge("AutoExposure.color", "FinalBlit.source");
            auto view = graph.viewProperties(); view["temporalJitter"] = false; graph.setViewProperties(view);
            report["camera"] = view["camera"];
            const auto streamProperties = effectiveProperties("VBuffer");
            report["properties"] = streamProperties;
            const auto source = std::filesystem::path(PROJECT_SOURCE_DIR) / sample.desc.scenePath;
            auto cache = std::filesystem::path(streamProperties.at("streamAssetPath").get<std::string>());
            if (!cache.is_absolute()) { cache = std::filesystem::path(PROJECT_SOURCE_DIR) / cache; }
            report["source"] = source.lexically_normal().generic_string();
            report["cache"] = cache.lexically_normal().generic_string();
            save();
            scene::MeshletStreamAsset asset;
            requireFull(asset.open(cache, log), log);
            requireFull(asset.isRuntimeCompatibleForSource(source, log), log);
            requireFull(asset.primitiveCount() == 5408 && asset.instanceCount() == 43068,
                "Full cook lost geometries or primitive instances");
            report["cook"] = {{"primitives",asset.primitiveCount()}, {"instances",asset.instanceCount()},
                {"pages",asset.pageCount()}, {"revision",asset.cookRevision()}};
            const bool compact = streamProperties.at("compactShadingAttributes").get<bool>();
            requireFull(streamProperties.at("enableClusterRtx").get<bool>() && streamProperties.at("enableClas").get<bool>(),
                "Full coverage requires the production CLAS path");
            requireFull(streamProperties.at("maxResidentBytes") == 3758096384ull &&
                streamProperties.at("lodPixelError") == 1.5, "Full geometry budget or LOD threshold changed");
            if (compact) { requireFull(asset.compactShadingForDevice(log), log); }
            std::vector<bool> seen(asset.primitiveCount());
            std::set<uint32_t> rootPages;
            uint64_t rootClusters = 0, rootBytes = 0;
            for (const auto& instance : asset.instances()) {
                if (seen[instance.primitiveIndex]) { continue; }
                seen[instance.primitiveIndex] = true;
                for (const uint32_t group : asset.primitiveTerminalGroups(instance.primitiveIndex)) {
                    const auto& terminal = asset.groups()[group];
                    rootPages.insert(terminal.pageIndex);
                    rootClusters += terminal.clusterCount;
                }
            }
            for (const auto page : rootPages) {
                const uint64_t payload = scene::meshletStreamDevicePayloadSize(asset.pages()[page]);
                rootBytes += (payload + kMeshletStreamStorageAlignment - 1) & ~(kMeshletStreamStorageAlignment - 1);
            }
            report["rootCut"] = {{"pages", rootPages.size()}, {"clusters", rootClusters},
                {"alignedDeviceBytes", rootBytes}, {"compactShadingAttributes", compact}};
            save();
            requireFull(compact && rootBytes < 3173527552ull, "Full roots exceed the pre-reduction reference");
            uint32_t cycles = 2;
            if (const char* value = std::getenv("METALLIC_ZORAH_FULL_CYCLES")) {
                requireFull(std::string_view(value).size() == 1 && *value >= '1' && *value <= '4',
                    "METALLIC_ZORAH_FULL_CYCLES must be an integer from 1 to 4");
                cycles = uint32_t(*value - '0');
            }
            scene::SceneDocument scene;
            RenderView routeView;
            RenderGraphPreviewRenderer preview;
            const auto deviceStarted = Clock::now();
            const auto checkRender = [&](const Result<>& result, std::string_view stage) {
                if (!result) {
                    throw std::runtime_error(std::string(stage) + " failed: " + render::resultToString(result) +
                        " (" + preview.lastLog() + ")");
                }
            };
            checkRender(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false), "Initialize Full preview");
            const auto draw = [&](RenderGraph& target, uint32_t width, uint32_t height, std::string_view output, bool readback = true) {
                checkRender(preview.render(target, width, height, output, readback), output);
            };
            RenderGraph warmup;
            warmup.addNode("FinalBlitPass", "Warmup"); warmup.markOutput("Warmup.color");
            draw(warmup, 32, 32, "Warmup.color");
            auto* budgetDevice = preview.subsystemHost()->device();
            struct RestoreBudget {
                Device& device;
                MemoryBudgetPolicy policy;
                ~RestoreBudget() { device.setMemoryBudgetPolicy(policy); }
            } restore{*budgetDevice, budgetDevice->memoryBudget().policy};
            auto budgetPolicy = restore.policy;
            budgetPolicy.enabled = true;
            budgetDevice->setMemoryBudgetPolicy(budgetPolicy);
            report["deviceInitializeSeconds"] = std::chrono::duration<double>(Clock::now()-deviceStarted).count();
            for (uint32_t cycle = 0; cycle < cycles; ++cycle) {
                if (switchFromMiniZorah) {
                    // Populate queued frame slots before Full for the default scene-switch test.
                    // Explicit Full-only validation does not require an unrelated MiniZorah cook.
                    RenderSampleLoadResult mini;
                    loadSample(kDefaultGPUDrivenSampleId, mini);
                    mini.graph.removeNode(mini.graph.findNode("DLSSSR")->id);
                    mini.graph.removeNode(mini.graph.findNode("DLSSNR")->id);
                    mini.graph.addEdge("Deferred.color", "AutoExposure.source");
                    mini.graph.addEdge("AutoExposure.color", "FinalBlit.source");
                    preview.bindRuntimeScene(nullptr);
                    for (uint32_t frame = 0; frame < 8; ++frame) {
                        draw(mini.graph, 960, 540, mini.desc.previewOutput, false);
                    }
                    requireFull(preview.subsystemHost()->get<StreamerSubsystem>()->streamCount()==1,
                        "MiniZorah warmup did not retain exactly one stream");
                }
                if (route) {
                    requireFull(routeView.setCameraProperties(view.at("camera")) &&
                        routeView.setRenderResolutionProperties(view.value("renderResolution", Json::object())),
                        "Invalid Full route camera or render resolution");
                    routeView.setTemporalJitter(false);
                    preview.bindRenderView(&routeView);
                }
                graph.markDirty();
                const auto started = Clock::now();
                const auto elapsed = [&]() { return std::chrono::duration<double>(Clock::now()-started).count(); };
                requireFull(scene.loadStreamMetadata(source), scene.lastLoadResult().error);
                // Exercise the standalone asset entry, then the editor world entry.
                const bool worldBinding = (cycle % 2u) != 0u;
                preview.bindRuntimeScene(worldBinding ? &scene : nullptr);
                graph.setNodeRuntimeProperty(graph.findNode("VBuffer")->id,
                    "sceneBinding", worldBinding ? "world" : "asset");
                requireFull(scene.renderNodes().size() == asset.instanceCount(), "Runtime/cook instance mismatch");
                for (const auto& primitive : scene.renderPrimitives()) {
                    requireFull(primitive.positions.empty() && primitive.indices.empty(), "Full geometry imported resident");
                }
                Json run{{"metadataSeconds",elapsed()}, {"cycle",cycle},
                    {"sceneBinding",worldBinding ? "world" : "asset"}, {"frames",Json::array()}};
                preview.setEnvironment({.enabled=true,
                    .path=std::filesystem::path(PROJECT_SOURCE_DIR)/sample.desc.environment->path, .visible=false});
                scene::LightingSettings lighting;
                lighting.autoExposure.enabled = false; lighting.exposureEV100 = 2;
                environment::WorldEnvironment celestial;
                auto& sun = celestial.sun;
                sun.enabled = true; sun.illuminance = 10;
                sun.color = float3(1, .8f, .5f);
                sun.direction = float3(-.6f, -.7f, -.36f);

                preview.setWorldEnvironment(celestial);
                requireFull(preview.setLighting(lighting), "Invalid validation lighting");
                uint32_t readyFrame = 0;
                const auto capture = [&](const std::string& name) {
                    const auto width = preview.width(), height = preview.height();
                    requireFull(width && height && preview.pixels().size() == size_t(width) * height,
                        "Full readback size does not match its output extent");
                    run["captures"][name] = {{"width", width}, {"height", height}};
                    requireFull(saveRgba8Png(directory / (name+"-"+std::to_string(cycle)+".png"),
                        reinterpret_cast<const uint8_t*>(preview.pixels().data()), width, height, log), log);
                    const std::set<uint32_t> colors(preview.pixels().begin(),preview.pixels().end());
                    requireFull(colors.size()>256, "Full frame has no useful geometry image (environment background disabled)");
                };
                for (uint32_t frame=0; frame<1200; ++frame) {
                    const double begin=elapsed();
                    draw(graph, 960, 540, "FinalBlit.color");
                    auto* streamer=preview.subsystemHost()->get<StreamerSubsystem>();
                    requireFull(streamer && streamer->streamCount()==1, "Expected exactly one stream session");
                    const auto readiness=streamer->sceneReadiness();
                    const auto& stats=preview.executionStats();
                    requireFull(stats.streaming.size()==1, "Missing Full streaming telemetry");
                    const auto& stream=stats.streaming.front();
                    const double frameEnd = elapsed();
                    Json row{{"frame",frame+1}, {"elapsedSeconds",frameEnd}, {"wallMilliseconds",(frameEnd-begin)*1000},
                        {"ready",readiness.ready}, {"requiredPages",readiness.requiredPages}, {"completedPages",readiness.completedPages},
                        {"geometryUsedBytes",stream.geometryUsedBytes}, {"geometryBudgetBytes",stream.geometryBudgetBytes},
                        {"clasEnabled", stream.clasEnabled}, {"fallbackBuildWorkspaceBytes", stream.fallbackBuildWorkspaceBytes},
                        {"fallbackBuildReleasedBytes", stream.fallbackBuildReleasedBytes},
                        {"clasUsedBytes",stream.clasUsedBytes}, {"clasCapacityBytes",stream.clasCapacityBytes},
                        {"clasScratchBytes",stream.clasScratchBytes}, {"residentPages",stream.residentPages},
                        {"clasResidentPages",stream.clasResidentPages}, {"pendingPages",stream.pendingPages},
                        {"clasResidentClusters", stream.clasResidentClusters},
                        {"loadFailures",stream.loadFailures}, {"allocationFailures",stream.allocationFailures},
                        {"requestOverflows",stream.requestOverflows}};
                    run["frames"].push_back(row);
                    requireFull(stream.geometryUsedBytes<=stream.geometryBudgetBytes && stream.clasUsedBytes<=stream.clasCapacityBytes,
                        "Streaming pool exceeded budget");
                    requireFull(stream.loadFailures==0, "Full streaming page IO failed");
                    if (readyFrame) { requireFull(readiness.ready,"Full fallback readiness regressed"); }
                    if (!readyFrame && readiness.ready) {
                        run["runtimeAsset"] = stream.assetPath;
                        requireFull(std::filesystem::equivalent(cache, stream.assetPath),
                            "Full runtime stream did not use the inspected cache");
                        requireFull(stream.clasEnabled && readiness.completedPages == readiness.requiredPages &&
                            readiness.requiredPages == rootPages.size() * 2u,
                            "Full readiness does not cover the entire geometry and CLAS terminal cut");
                        requireFull(stream.residentPages >= rootPages.size() && stream.geometryUsedBytes >= rootBytes &&
                            stream.clasResidentPages >= rootPages.size() && stream.clasResidentClusters >= rootClusters &&
                            stream.clasUsedBytes > 0, "Full geometry or CLAS coverage is incomplete at first readiness");
                        run["firstReadyGeometryBytesAboveRoots"] = stream.geometryUsedBytes - rootBytes;
                        requireFull(stream.geometryUsedBytes < 3173527552ull,
                            "Full first-ready geometry use did not improve over the historical reference");
                        readyFrame=frame+1; run["firstReadyFrame"]=readyFrame; run["firstReadySeconds"]=frameEnd;
                        capture("ZorahFull-first-ready");
                        graph.setNodeRuntimeProperty(graph.findNode("VBuffer")->id,"visualization","meshlet");
                        draw(graph, 960, 540, "VBuffer.color");
                        capture("ZorahFull-meshlets");
                        graph.setNodeRuntimeProperty(graph.findNode("VBuffer")->id,"visualization","none");
                    }
                    if (frame%30==0 || (readyFrame && frame+1==readyFrame)) {
                        std::printf("[ZorahFull] cycle=%u frame=%u ready=%u/%u geometry=%.1fMiB CLAS=%.1fMiB time=%.2fs\n",
                            cycle,frame+1,readiness.completedPages,readiness.requiredPages,
                            row.at("geometryUsedBytes").get<uint64_t>()/1048576.,
                            row.at("clasUsedBytes").get<uint64_t>()/1048576., frameEnd);
                        std::fflush(stdout);
                        report["currentRun"]=run; save();
                    }
                    if (readyFrame && frame+1>=readyFrame+120) { break; }
                }
                requireFull(readyFrame!=0,"Full terminal cut did not become ready in 1200 frames");
                capture("ZorahFull-settled");
                auto* host=preview.subsystemHost();
                auto* gpuScene=host->get<GPUSceneSubsystem>();
                requireFull(gpuScene && gpuScene->globalBufferViews().geometries.valid() &&
                    gpuScene->globalBufferViews().instances.valid(), "Streamed scene metadata is missing");
                auto* streamer=host->get<StreamerSubsystem>();
                auto* device=host->device();
                std::shared_ptr<SceneResourceSnapshot> materials;
                const scene::Scene* renderedScene=&scene;
                if (!worldBinding) {
                    requireFull(bool(streamer->manager().resolveScene(effectiveProperties("VBuffer"), nullptr, log).transform([&](auto value) { renderedScene = std::move(value); })),log);
                    requireFull(renderedScene && renderedScene->hasStreamGeometry() &&
                        renderedScene->renderNodes().size()==asset.instanceCount(),"Asset entry did not resolve Full metadata");
                }
                requireFull(bool(streamer->manager().acquire(*device, *device->getQueue(QueueType::Graphics), effectiveProperties("Deferred"), renderedScene, SceneResourceFeatureBits::Materials, log).transform([&](auto value) { materials = std::move(value); })),log);
                const auto tex=materials->pathTraceResources->textureStats();
                const auto memory = device->memoryBudget();
                const auto& textureDomain = memory.domains[size_t(MemoryBudgetDomain::MaterialTextures)];
                requireFull(textureDomain.allocationBytes <= tex.residentAllocationBytes + tex.pendingAllocationBytes + tex.retiredAllocationBytes + 1024 * 1024 &&
                    textureDomain.allocationCount <= tex.residentImageCount + 32,
                    "Scene consumers retained duplicate material texture owners");
                run["materialDomainBytes"] = textureDomain.allocationBytes;
                run["materialDomainImages"] = textureDomain.allocationCount;
                const auto& localHeap = memory.heaps[memory.primaryDeviceLocalHeap];
                run["localHeap"] = {{"usageBytes", localHeap.usageBytes},
                    {"budgetBytes", localHeap.budgetBytes}, {"availableBytes", memory.availableBytes}, {"blockBytes", localHeap.blockBytes},
                    {"allocationBytes", localHeap.allocationBytes}, {"blockCount", localHeap.blockCount}};
                run["textures"]={{"logical",tex.logicalTextureCount},{"residentIncludingFallback",tex.residentImageCount},
                    {"maxDimension",tex.selectedMaxDimension},{"maskImages",tex.maskImageCount},{"maskMaxDimension",tex.maskMaxDimension},{"payloadBytes",tex.residentPayloadBytes},
                    {"allocationBytes",tex.residentAllocationBytes},{"budgetBytes",tex.budgetBytes},{"peakStagingBytes",tex.peakStagingBytes},
                    {"upgrades",tex.upgrades},{"downgrades",tex.downgrades},{"refinedImages",tex.refinedImages},
                    {"feedbackFrames",tex.feedbackFrames},{"peakLiveBytes",tex.peakLiveAllocationBytes}};
                report["currentRun"]=run; save();
                requireFull(tex.logicalTextureCount==4418 && tex.ktxImageCount==4418 &&
                    tex.residentImageCount==4419 && tex.selectedMaxDimension<=256 &&
                    tex.maskImageCount==110 && tex.maskMaxDimension==512,
                    "Full texture tails or protected MASK quality differ");
                for (uint32_t index : materials->pathTraceResources->logicalTextureIndices()) {
                    requireFull(index>0 && index<materials->pathTraceResources->materialTextureCount(),
                        "Full logical texture references the fallback descriptor");
                }
                requireFull(tex.residentAllocationBytes<=tex.budgetBytes,"Texture allocations exceeded budget");
                const auto deferredId = graph.findNode("Deferred")->id;
                graph.setNodeRuntimeProperty(deferredId,"debugView","baseColor");
                draw(graph, 960, 540, "Deferred.color");
                capture("ZorahFull-base-color");
                run["baseColorNonblackPixels"]=std::count_if(preview.pixels().begin(),preview.pixels().end(),
                    [](uint32_t pixel) { return (pixel & 0x00ffffffu)!=0; });
                requireFull(run["baseColorNonblackPixels"].get<size_t>()>10000,"Full visibility has negligible material coverage");
                graph.setNodeRuntimeProperty(deferredId,"materialBinning",false);
                draw(graph, 960, 540, "Deferred.color");
                capture("ZorahFull-base-color-unbinned");
                run["unbinnedBaseColorNonblackPixels"] = std::count_if(preview.pixels().begin(),preview.pixels().end(),
                    [](uint32_t pixel) { return (pixel & 0x00ffffffu)!=0; });
                requireFull(run["unbinnedBaseColorNonblackPixels"].get<size_t>()>10000,"Unbinned Full decode has negligible geometry coverage");
                graph.setNodeRuntimeProperty(deferredId,"materialBinning",true);
                graph.setNodeRuntimeProperty(deferredId,"debugView","final");
                if (route) {
                    const auto generation = preview.executionStats().graphGeneration;
                    requireFull(preview.executionStats().streaming.size() == 1, "Missing Full route stream");
                    const auto streamGeneration = preview.executionStats().streaming.front().generation;
                    // Keep the measured path identical when testing a settled starting view.
                    const auto drawRoutePose = [&](uint32_t frame) {
                        const auto camera = fullRouteCamera(view.at("camera"), frame);
                        requireFull(routeView.setCameraProperties(camera), "Invalid Full route pose");
                        const double begin = elapsed();
                        draw(graph, 960, 540, "FinalBlit.color", false);
                        const double milliseconds = (elapsed() - begin) * 1000;
                        const auto& stats = preview.executionStats();
                        requireFull(stats.graphGeneration == generation && stats.streaming.size() == 1 &&
                            stats.streaming.front().generation == streamGeneration, "Full route changed graph or stream");
                        const auto& stream = stats.streaming.front();
                        auto row = fullRouteSample(stream, device->memoryBudget());
                        row["pose"] = frame;
                        row["camera"] = camera;
                        row["wallMilliseconds"] = milliseconds;
                        requireFull(stream.prefetchEnabled, "Full route requires page prefetch");
                        requireFull(streamer->sceneReadiness().ready && stream.loadFailures == 0 &&
                            stream.geometryUsedBytes <= stream.geometryBudgetBytes && stream.clasUsedBytes <= stream.clasCapacityBytes,
                            "Full route lost readiness, failed page IO or exceeded its budget");
                        requireFull(stream.allocationFailures == stream.allocationBudgetDeferrals &&
                            !stream.allocationEvictionSchedulingFailures && !stream.allocationStorageFailures &&
                            !stream.allocationAddressRangeOverflows && !stream.requestOverflows,
                            "Full route encountered a non-budget allocation failure or request overflow");
                        requireFull(stream.allocationBudgetDeferrals == stream.allocationPageLimit +
                            stream.allocationByteLimit + stream.allocationFragmentation,
                            "Full route geometry deferrals do not reconcile");
                        requireFull(stream.prefetchGpuDropped <= stream.prefetchGpuRequests &&
                            stream.prefetchGpuRequests - stream.prefetchGpuDropped <= stream.prefetchGpuLimit,
                            "Full route issued more prefetch requests than the feedback quota");
                        requireFull(stream.lodTransitionTelemetryEnabled && stream.predictivePrefetchEnabled == predictive,
                            "Full route did not apply the requested prefetch or telemetry configuration");
                        return row;
                    };
                    for (uint32_t i = 0; i < routeWarmup; ++i) {
                        run["routeWarmupLast"] = drawRoutePose(0);
                    }
                    for (uint32_t frame = 0; frame < kFullRouteFrames; ++frame) {
                        run["route"].push_back(drawRoutePose(frame));
                        if ((frame + 1) % 60 == 0) { report["currentRun"] = run; save(); }
                    }
                    preview.bindRenderView(nullptr);
                }
                if (std::getenv("METALLIC_TEST_TEXTURE_ROAM")) {
                    const auto originalView = graph.viewProperties();
                    const auto row = [&](const char* phase, uint32_t frame) {
                        const auto t=materials->pathTraceResources->textureStats();
                        run["textureRoam"].push_back({{"phase",phase},{"frame",frame},{"residentBytes",t.residentAllocationBytes},
                            {"pendingBytes",t.pendingAllocationBytes},{"retiredBytes",t.retiredAllocationBytes},
                            {"upgrades",t.upgrades},{"downgrades",t.downgrades},{"refined",t.refinedImages},
                            {"requested",t.requestedImages},{"feedbackFrames",t.feedbackFrames},{"maxRequestFrames",t.maxRequestLatencyFrames}});
                        requireFull(t.peakLiveAllocationBytes<=t.budgetBytes,"Texture replacement exceeded total budget");
                    };
                    requireFull(tex.streamingEnabled && tex.upgrades>0 && tex.feedbackFrames>0,"Full shading produced no refinement demand");
                    auto moved=originalView;
                    for (size_t axis=0;axis<3;++axis) {
                        const double eye=originalView["camera"]["eye"][axis], center=originalView["camera"]["center"][axis];
                        moved["camera"]["eye"][axis]=eye+(center-eye)*.5;
                        moved["camera"]["center"][axis]=center+(center-eye)*.5;
                    }
                    graph.setViewProperties(moved);
                    for (uint32_t frame=0;frame<180;++frame) {
                        draw(graph, 960, 540, "FinalBlit.color");
                        if (frame%15==0) { row("forward",frame); }
                    }
                    capture("ZorahFull-refined");
                    const auto hot=materials->pathTraceResources->textureStats();
                    auto away=originalView;
                    away["camera"]["eye"]={0,1000000,0}; away["camera"]["center"]={0,1000001,0}; away["camera"]["up"]={0,0,1};
                    graph.setViewProperties(away);
                    for (uint32_t frame=0;frame<420;++frame) {
                        draw(graph, 960, 540, "FinalBlit.color");
                        if (frame%15==0) { row("away",frame); }
                    }
                    const auto cold=materials->pathTraceResources->textureStats();
                    requireFull(cold.downgrades>hot.downgrades && cold.residentAllocationBytes<hot.residentAllocationBytes,
                        "Full cold textures did not release physical image allocations");
                    graph.setViewProperties(originalView);
                    for (uint32_t frame=0;frame<120;++frame) {
                        draw(graph, 960, 540, "FinalBlit.color");
                        if (frame%15==0) { row("return",frame); }
                    }
                    capture("ZorahFull-return");
                    requireFull(materials->pathTraceResources->textureStats().upgrades>cold.upgrades,"Full textures did not refine after returning");
                    report["currentRun"]=run; save();
                }
                // Exercise graph removal and retirement before the next full load.
                RenderGraph empty; empty.addNode("FinalBlitPass","Empty"); empty.markOutput("Empty.color");
                for (uint32_t frame=0; frame<=host->frameSlotCount(); ++frame) {
                    draw(empty, 32, 32, "Empty.color");
                }
                streamer->collectReleasedStreams();
                requireFull(streamer->streamCount()==0,"Full stream survived graph removal");
                run["retired"]=true; run["totalSeconds"]=elapsed();
                report["runs"].push_back(run); report.erase("currentRun"); save();
            }
            report["status"]="passed"; save();
            return RHITestResult::pass("Full source instances, budgeted texture tails with MASK floor, bounded first frame and repeated release/load");
        } catch (const std::exception& error) {
            report["status"]="failed"; report["error"]=error.what();
            try { save(); }
            catch (const std::exception& writeError) {
                return RHITestResult::fail(std::string(error.what()) + ", " + writeError.what());
            }
            return RHITestResult::fail(error.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(ZorahFullFirstFrameTest);
} // namespace
} // namespace metallic::tests
