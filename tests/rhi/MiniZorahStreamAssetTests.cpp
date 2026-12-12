#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Streamer/SceneResourceManager.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <psapi.h>
#endif

namespace metallic::tests {
namespace {
using namespace render;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

void require(bool condition, const std::string& message)
{
    if (!condition) { throw std::runtime_error(message); }
}

Json validateSourceCoverage(const scene::MeshletStreamAsset& asset, const std::filesystem::path& source,
    uint32_t expectedInstances = 0)
{
    require(asset.isCurrentForSource(source), "Stream cache is stale");
    require(std::all_of(asset.pages().begin(), asset.pages().end(), [](const auto& page) {
        return page.compressionMode == uint32_t(scene::MeshletStreamPayloadCompression::Reference);
    }), "Migrated scene cache is not fully Reference encoded");
    std::ifstream input(source);
    const Json document = Json::parse(input);
    std::map<std::string, uint32_t> geometries;
    std::vector<uint32_t> canonicalSourcePrimitives;
    std::vector<std::vector<uint32_t>> sourceGeometries;
    uint32_t sourcePrimitiveIndex = 0;
    for (const auto& mesh : document.at("meshes")) {
        auto& primitives = sourceGeometries.emplace_back();
        for (const auto& primitive : mesh.at("primitives")) {
            const std::string key = Json{{"mode", primitive.value("mode", 4)},
                {"indices", primitive.value("indices", -1)}, {"attributes", primitive.at("attributes")},
                {"targets", primitive.value("targets", Json::array())}}.dump();
            const auto [found, inserted] = geometries.emplace(key, static_cast<uint32_t>(geometries.size()));
            if (inserted) { canonicalSourcePrimitives.push_back(sourcePrimitiveIndex); }
            primitives.push_back(found->second);
            ++sourcePrimitiveIndex;
        }
    }
    require(asset.primitiveCount() == geometries.size() && asset.geometryCount() == geometries.size(),
        "Stream cache does not cover the source's distinct geometries");
    for (uint32_t index = 0; index < asset.primitiveCount(); ++index) {
        require(asset.primitives()[index].renderPrimitiveIndex == canonicalSourcePrimitives[index] &&
            asset.geometries()[index].primitiveIndex == index &&
            asset.geometries()[index].renderPrimitiveIndex == canonicalSourcePrimitives[index],
            "Stream cache canonical geometry differs from the source");
    }

    scene::Scene metadata;
    require(metadata.loadStreamMetadata(source), metadata.lastLoadResult().error);
    require(asset.instanceCount() != 0 && metadata.renderNodes().size() == asset.instanceCount() &&
        (expectedInstances == 0 || asset.instanceCount() == expectedInstances), "Incomplete stream primitive instances");
    std::vector<bool> seen(metadata.renderNodes().size());
    for (const auto& instance : asset.instances()) {
        require(instance.renderNodeIndex < seen.size() && !seen[instance.renderNodeIndex],
            "Invalid or duplicate stream source instance");
        seen[instance.renderNodeIndex] = true;
        const auto& node = metadata.renderNodes()[instance.renderNodeIndex];
        require(node.renderPrimitiveIndex >= 0 && size_t(node.renderPrimitiveIndex) < metadata.renderPrimitives().size(),
            "Invalid stream source primitive");
        const auto& primitive = metadata.renderPrimitives()[node.renderPrimitiveIndex];
        require(primitive.meshIndex >= 0 && primitive.primitiveIndex >= 0 &&
            instance.primitiveIndex == sourceGeometries.at(primitive.meshIndex).at(primitive.primitiveIndex) &&
            instance.materialIndex == uint32_t(std::max(node.materialIndex, 0)) && instance.visible == uint32_t(node.visible),
            "Stream geometry or material binding differs from the source");
        for (uint32_t component = 0; component < 16; ++component) {
            require(std::abs(instance.worldMatrix[component] - node.worldMatrix.a[component]) < 1e-5f,
                "Stream source instance transform differs from the cache");
        }
    }
    require(std::all_of(seen.begin(), seen.end(), [](bool value) { return value; }), "Missing stream source instances");
    return {{"sourcePrimitives", sourcePrimitiveIndex}, {"canonicalGeometries", geometries.size()},
        {"verifiedInstances", seen.size()}};
}

class StreamStartupObserver final : public IRenderDebugObserver {
public:
    RenderDebugRuntime debug;
    Json latest;

    void compiled(Json graph) override { debug.compiled(std::move(graph)); }
    void beginExecution(Device& device, debug::DebugEvidenceStamp evidence, RenderSubsystemHost* subsystems) override
    {
        debug.beginExecution(device, std::move(evidence), subsystems);
    }
    void boundary(CommandBuffer& commands, std::string_view checkpoint, uint32_t passId,
        std::string_view pass, std::span<const DebugResourceBinding> resources, const Json& values) override
    {
        if (values.contains("streaming")) {
            latest = values.at("streaming").at("instances").at(0);
            latest.erase("pages");
        }
        debug.boundary(commands, checkpoint, passId, pass, resources, values);
    }
    void endExecution(bool success) override { debug.endExecution(success); }
};

RHITestResult runStreamStartup(RHITestContext& context, bool miniZorah, bool unified = false, bool superSponza = false)
{
    const char* optIn = superSponza ? "METALLIC_TEST_SUPER_SPONZA_STREAM" : "METALLIC_TEST_MINIZORAH";
    const char* enabled = std::getenv(optIn);
    if ((miniZorah || superSponza) && (enabled == nullptr || std::string_view(enabled) != "1")) {
        return RHITestResult::skip(std::string("Set ") + optIn + "=1 to run the full cooked scene milestone");
    }
    const std::string label = superSponza ? "SuperSponza" :
        std::string(miniZorah ? "MiniZorah" : "StreamOnlyBunny") + (unified ? "VBuffer" : "");
    Json report{{"status", "running"}, {"cases", Json::array()}, {"cacheState", "OS file cache not flushed"}};
    if (superSponza) {
        report["validationScope"] = "Current Reference cache; source geometry/material/instance coverage; terminal DAG and GPU roots; visibility/alpha rasterization; hardware/hybrid and P0/P1 equivalence. Images are visibility debug output.";
    }
    StreamStartupObserver observer;
    RenderView viewport;
    RenderGraphPreviewRenderer preview;
    const auto started = Clock::now();
    const auto seconds = [&]() { return std::chrono::duration<double>(Clock::now() - started).count(); };
    const auto saveReport = [&]() {
        report["elapsedSeconds"] = seconds();
        report["streaming"] = observer.latest;
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS_EX memory{};
        memory.cb = sizeof(memory);
        if (K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory), sizeof(memory))) {
            report["peakProcessCommitBytes"] = memory.PeakPagefileUsage;
            report["peakWorkingSetBytes"] = memory.PeakWorkingSetSize;
        }
        IO_COUNTERS io{};
        if (GetProcessIoCounters(GetCurrentProcess(), &io)) {
            report["processIoReadBytes"] = io.ReadTransferCount;
            report["processIoWriteBytes"] = io.WriteTransferCount;
        }
#endif
        std::ofstream output(context.outputDirectory / (label + "FirstFrameReport.json"));
        output << report.dump(2) << '\n';
    };
    try {
        RenderGraph graph;
        std::filesystem::path source, cache;
        std::string log;
        if (miniZorah) {
            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample(unified ? "gpu-driven-minizorah-vbuffer" : "gpu-driven-minizorah", sample, log), log);
            require(!sample.desc.loadSceneInEditor && !sample.desc.requiresStreamline, "MiniZorah startup must use streamed geometry and skip DLSS");
            graph = std::move(sample.graph);
            require(viewport.setCameraProperties(graph.viewProperties().at("camera")), "Invalid MiniZorah viewport camera");
            preview.bindRenderView(&viewport);
            const auto& props = graph.findNode("GPUDriven")->properties;
            source = std::filesystem::path(PROJECT_SOURCE_DIR) / props.at("path").get<std::string>();
            cache = std::filesystem::path(PROJECT_SOURCE_DIR) / props.at("streamAssetPath").get<std::string>();
        } else if (superSponza) {
            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("gpu-driven-streamasset", sample, log), log);
            require(!sample.desc.loadSceneInEditor && !sample.desc.requiresStreamline,
                "SuperSponza startup must use streamed geometry and skip DLSS");
            graph = std::move(sample.graph);
            auto& props = graph.findNode("GPUDriven")->properties;
            source = std::filesystem::path(PROJECT_SOURCE_DIR) / props.at("path").get<std::string>();
            cache = scene::meshletStreamAssetPathFor(source);
            props["streamAssetPath"] = cache.generic_string();
            // Keep all 72 authored 4K PNG mip chains (~6 GiB) in this full-source test.
            props["materialTextureBudgetMiB"] = 8192;
            props["camera"] = {{"eye", {5.433790f, 5.599402f, 1.739370f}},
                {"center", {5.630164f, 5.576646f, 1.765344f}}, {"up", {0.0f, 1.0f, 0.0f}},
                {"znear", .1f}, {"zfar", 10000.f}, {"fovDegrees", 60.f}, {"reversedZ", true}};
        } else {
            source = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/StandfordBunny/scene.gltf";
            cache = std::filesystem::absolute(context.outputDirectory / "StreamOnlyBunny.meshstream.bin");
            require(scene::buildMeshletStreamAssetOffline({.sourcePath = source, .outputPath = cache,
                .meshletOptions = {.maxWorkers = 1}}, log), log);
            graph.addNode("GPUDrivenStreamAssetPass", "GPUDriven", {
                {"path", source.generic_string()}, {"streamAssetPath", cache.generic_string()},
                {"maxResidentPages", 64}, {"maxLockedFallbackPages", 64},
                {"maxActiveGroups", 1024}, {"maxPageUploadsPerFrame", 64},
                {"maxGpuPageRequests", 1024}, {"maxGpuPageUnloadRequests", 1024},
                {"maxTraversalWorkers", 64}, {"maxTraversalWorkItems", 4096},
                {"clusterNormalConeCull", false}, {"debugColorMode", "shaded"},
                {"camera", {{"eye", {-.0168404f, .110154f, .22f}},
                    {"center", {-.0168404f, .110154f, -.00153695f}},
                    {"up", {0, 1, 0}}, {"znear", .001f}, {"zfar", 10.f}, {"fovDegrees", 60.f}}}});
        }
        const auto node = graph.findNode("GPUDriven")->id;
        if (unified) {
            graph.findNode(node)->type = "VisibilityBufferPass";
            auto& properties = graph.findNode(node)->properties;
            properties["sceneBinding"] = "asset";
            properties["meshletNormalConeCull"] = false;
            properties["visualization"] = "triangle";
            if (!miniZorah && !superSponza) {
                graph.addNode("VisibilityBufferMaterialPass", "MaterialResolve", {});
                graph.addEdge("GPUDriven.visibility", "MaterialResolve.visibility");
                graph.addEdge("GPUDriven.rasterInfo", "MaterialResolve.rasterInfo");
            }
            if (!superSponza) { graph.markOutput("MaterialResolve.color"); }
        }
        auto pass = createRenderGraphPass(unified ? "VisibilityBufferPass" : "GPUDrivenStreamAssetPass");
        pass->setProperties(graph.findNode(node)->properties);
        require(pass->sceneDependency().source == RenderGraphSceneSource::World,
            "Streaming producer must declare its scene metadata dependency");
        graph.markOutput("GPUDriven.color");
        graph.markOutput("GPUDriven.visibility");
        if (unified) { graph.markOutput("GPUDriven.depth"); }

        std::vector<scene::MeshletStreamInstanceInfo> instances;
        std::vector<uint32_t> rootPages;
        std::vector<std::vector<scene::MeshletStreamGroupInfo>> rootGroups;
        uint64_t rootGroupInstanceCount = 0;
        scene::Bounds worldBounds;
        {
            scene::MeshletStreamAsset asset;
            require(asset.open(cache, log), "Invalid cooked cache: " + log);
            const bool compatible = asset.isRuntimeCompatibleForSource(source, log);
            require(compatible, "Incompatible cooked cache: " + log);
            report["source"] = source.generic_string(); report["cache"] = cache.generic_string();
            report["cookRevision"] = asset.cookRevision();
            report["currentCookRevision"] = asset.isCurrentForSource(source);
            report["primitives"] = asset.primitiveCount(); report["instances"] = asset.instanceCount();
            report["pages"] = asset.pageCount(); report["terminalGroups"] = asset.terminalGroups().size();
            if (miniZorah || superSponza) { report["sourceCoverage"] = validateSourceCoverage(asset, source, miniZorah ? 19144 : 0); }
            instances.assign(asset.instances().begin(), asset.instances().end());
            std::vector<bool> hasParent(asset.groupCount());
            for (uint32_t groupIndex = 0; groupIndex < asset.groupCount(); ++groupIndex) {
                const auto& group = asset.groups()[groupIndex];
                require(group.primitiveIndex < asset.primitiveCount() && group.pageIndex < asset.pageCount() &&
                    group.clusterCount > 0 && group.clusterCount <= kMeshletStreamMaxActiveGroupClusters &&
                    asset.pages()[group.pageIndex].lodGroupIndex == groupIndex &&
                    asset.pages()[group.pageIndex].primitiveIndex == group.primitiveIndex &&
                    asset.pages()[group.pageIndex].clusterCount == group.clusterCount,
                    "Invalid stream group/page ownership");
                require(uint64_t(group.clusterRefinedOffset) + group.clusterCount <= asset.refinedGroups().size(),
                    "Incomplete stream cluster refinement directory");
                for (uint32_t cluster = 0; cluster < group.clusterCount; ++cluster) {
                    const uint32_t child = asset.refinedGroups()[group.clusterRefinedOffset + cluster];
                    if (child == scene::kMeshletStreamInvalidGroupIndex) { continue; }
                    require(child < asset.groupCount() && asset.groups()[child].primitiveIndex == group.primitiveIndex &&
                        asset.groups()[child].lodLevel < group.lodLevel, "Invalid stream refinement edge");
                    hasParent[child] = true;
                }
            }
            std::vector<uint32_t> expectedTerminals;
            for (uint32_t groupIndex = 0; groupIndex < asset.groupCount(); ++groupIndex) {
                require(((asset.groups()[groupIndex].flags & scene::kMeshletStreamGroupTerminal) != 0) == !hasParent[groupIndex],
                    "Stream terminal flag differs from refinement ownership");
                if (!hasParent[groupIndex]) { expectedTerminals.push_back(groupIndex); }
            }
            require(std::equal(expectedTerminals.begin(), expectedTerminals.end(),
                asset.terminalGroups().begin(), asset.terminalGroups().end()), "Incomplete stream terminal group set");
            rootGroups.resize(asset.primitiveCount());
            std::vector<uint32_t> ownedTerminals;
            for (uint32_t index = 0; index < asset.primitiveCount(); ++index) {
                const auto roots = asset.primitiveTerminalGroups(index);
                require(!roots.empty(), "Stream primitive has no terminal roots");
                for (uint32_t root : roots) {
                    require(root < asset.groupCount() && !hasParent[root] && asset.groups()[root].primitiveIndex == index,
                        "Stream terminal root belongs to the wrong primitive");
                    rootGroups[index].push_back(asset.groups()[root]);
                    rootPages.push_back(asset.groups()[root].pageIndex);
                    ownedTerminals.push_back(root);
                }
            }
            std::sort(ownedTerminals.begin(), ownedTerminals.end());
            require(ownedTerminals == expectedTerminals, "Primitive roots do not cover the complete terminal group set");
            std::sort(rootPages.begin(), rootPages.end());
            rootPages.erase(std::unique(rootPages.begin(), rootPages.end()), rootPages.end());
            report["terminalPages"] = rootPages.size();
            for (const auto& instance : instances) {
                require(instance.primitiveIndex < asset.primitiveCount(), "Invalid stream instance primitive");
                rootGroupInstanceCount += rootGroups[instance.primitiveIndex].size();
                const auto& bounds = asset.primitives()[instance.primitiveIndex].bounds;
                for (uint32_t corner = 0; corner < 8; ++corner) {
                    float p[3];
                    for (uint32_t axis = 0; axis < 3; ++axis) { p[axis] = (corner & (1u << axis)) ? bounds.max[axis] : bounds.min[axis]; }
                    const auto& m = instance.worldMatrix;
                    worldBounds.include(float3(m[0]*p[0]+m[4]*p[1]+m[8]*p[2]+m[12],
                        m[1]*p[0]+m[5]*p[1]+m[9]*p[2]+m[13], m[2]*p[0]+m[6]*p[1]+m[10]*p[2]+m[14]));
                }
            }
        }
        report["metadataCheckSeconds"] = seconds();
        const auto initialized = metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false);
        if (hasError(initialized, Error::Unsupported)) { return RHITestResult::skip("Requires mesh shaders and descriptor heaps"); }
        require(bool(initialized), preview.lastLog());
        preview.setDebugObserver(&observer);
        uint32_t width = miniZorah ? 1920 : 256, height = miniZorah ? 1080 : superSponza ? 256 : 192;
        report["width"] = width; report["height"] = height;
        report["profile"] = graph.findNode(node)->properties;
        uint32_t frames = 0;
        const auto renderFrame = [&](const char* output = "GPUDriven.visibility") {
            const auto result = preview.render(graph, width, height, output);
            observer.debug.poll();
            require(bool(result), std::string("Preview frame ") + std::to_string(frames) + ": " + toString(result) + ": " + preview.lastLog());
            ++frames;
            if (frames == 1) { report["firstRenderCompleteSeconds"] = seconds(); }
            if (superSponza) {
                const auto memory = preview.subsystemHost()->device()->memoryBudget();
                const auto& textures = memory.domains[size_t(MemoryBudgetDomain::MaterialTextures)];
                const auto& heap = memory.heaps[memory.primaryDeviceLocalHeap];
                report["fullTextureAllocation"] = {{"allocationBytes", textures.allocationBytes},
                    {"peakAllocationBytes", textures.peakAllocationBytes}, {"images", textures.allocationCount}};
                report["localHeap"] = {{"usageBytes", heap.usageBytes}, {"blockBytes", heap.blockBytes},
                    {"allocationBytes", heap.allocationBytes}};
            }
            auto* gpuScene = preview.subsystemHost()->get<GPUSceneSubsystem>();
            require(gpuScene && gpuScene->instances().size() == instances.size(), "Incomplete global GPUScene instances");
            require(gpuScene->geometries().size() == report.at("primitives").get<size_t>(), "Incomplete global geometry identities");
            const auto& views = gpuScene->globalBufferViews();
            require(views.instances.buffer != nullptr && views.geometries.buffer != nullptr &&
                views.materials.buffer != nullptr, "Streaming scene metadata tables were not uploaded");
        };
        const auto compareClassification = [&](bool fastMetadata, const std::string& pose) {
            graph.setNodeRuntimeProperty(node, "metadataFastClassification", fastMetadata);
            graph.setNodeRuntimeProperty(node, "cullHardwareClassification", false);
            for (uint32_t frame = 0; frame < 3; ++frame) { renderFrame(); }
            const std::vector<uint32_t> p0Visibility(preview.pixels().begin(), preview.pixels().end());
            renderFrame("GPUDriven.depth");
            const std::vector<uint32_t> p0Depth(preview.pixels().begin(), preview.pixels().end());
            renderFrame("GPUDriven.depth");
            const std::vector<uint32_t> p0RepeatDepth(preview.pixels().begin(), preview.pixels().end());
            graph.setNodeRuntimeProperty(node, "cullHardwareClassification", true);
            for (uint32_t frame = 0; frame < 3; ++frame) { renderFrame(); }
            require(std::equal(p0Visibility.begin(), p0Visibility.end(), preview.pixels().begin(), preview.pixels().end()),
                "P1/P0 visibility differs");
            renderFrame("GPUDriven.depth");
            const std::vector<uint32_t> p1Depth(preview.pixels().begin(), preview.pixels().end());
            renderFrame("GPUDriven.depth");
            const auto difference = [](const auto& a, const auto& b) {
                uint32_t count = 0, maxDelta = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    count += a[i] != b[i];
                    maxDelta = std::max(maxDelta, std::max(a[i], b[i]) - std::min(a[i], b[i]));
                }
                return Json{{"pixels", count}, {"maxUintDelta", maxDelta}};
            };
            const auto depthDifference = difference(p0Depth, p1Depth);
            const Json depthStability{{"pose", pose}, {"metadataFastClassification", fastMetadata},
                {"p0Repeat", difference(p0Depth, p0RepeatDepth)},
                {"p1Repeat", difference(p1Depth, preview.pixels())}, {"p0p1", depthDifference}};
            report["p1DepthStability"].push_back(depthStability);
            require(depthStability.at("p0Repeat").at("pixels") == 0 && depthStability.at("p1Repeat").at("pixels") == 0,
                "Classifier image comparison has unstable depth history: " + depthStability.dump());
            require(depthDifference.at("pixels") == 0, "P1/P0 depth differs: " + depthStability.dump());
            report["p1ClassificationEquivalence"].push_back({{"metadataFastClassification", fastMetadata},
                {"pose", pose}, {"pixels", p0Visibility.size()}, {"visibilityMismatch", 0}, {"depthMismatch", 0}});
        };
        const auto coveredPixels = [&]() {
            return std::count_if(preview.pixels().begin(), preview.pixels().end(), [](uint32_t value) { return value != 0u; });
        };
        for (uint32_t frame = 0; frame < 240; ++frame) {
            renderFrame();
            if (!report.contains("firstPixelSeconds") && coveredPixels() != 0) { report["firstPixelSeconds"] = seconds(); }
            if (frame % 8u == 0) {
                std::printf("[%s] frame=%u terminal=%u/%u time=%.2fs\n", label.c_str(), frames,
                    observer.latest.value("terminalResidentPageCount", 0u), uint32_t(rootPages.size()), seconds());
                std::fflush(stdout);
            }
            if (observer.latest.value("terminalReady", false)) { report["terminalReadySeconds"] = seconds(); break; }
        }
        require(report.contains("terminalReadySeconds") && report.contains("firstPixelSeconds"), "Terminal cut did not become drawable");
        const auto call = [&](const char* method, Json params) {
            auto response = observer.debug.core().dispatch({{"id", "stream-startup"}, {"method", method}, {"params", params}});
            require(response.value("status", "") == "ok", response.dump());
            return response.at("result");
        };
        const auto captureHeader = [&](bool allRoots) {
            Json resources = {{{"id", "streaming.GPUDriven.activeHeader"}, {"count", 1}}};
            if (allRoots) { resources.push_back({{"id", "streaming.GPUDriven.activeGroups"}, {"count", rootGroupInstanceCount}}); }
            const std::string job = call("capture.batch", {{"pass", "GPUDriven"}, {"checkpoint", "AfterTraversal"}, {"resources", resources}}).at("job");
            renderFrame();
            return job;
        };
        const auto read = [&](const std::string& job, const std::string& resource) {
            Json rows = Json::array();
            uint64_t total = 0;
            do {
                const auto page = call("eval", {{"job", job}, {"expression", "buffers[\"" + resource + "\"]"},
                    {"offset", rows.size()}, {"count", 4096}}).at("value");
                total = page.at("total");
                for (const auto& row : page.at("items")) { rows.push_back(row); }
            } while (rows.size() < total);
            return rows;
        };
        // Measure startup with the shipped automatic LOD profile first. Then
        // force the complete coarse cut to verify every cached instance on GPU.
        graph.setNodeRuntimeProperty(node, "autoLod", false);
        graph.setNodeRuntimeProperty(node, "lodLevel", 31);
        const auto rootJob = captureHeader(true);
        const auto header = read(rootJob, "streaming.GPUDriven.activeHeader").at(0);
        require(header.at("activeGroupCount") == rootGroupInstanceCount && header.at("overflowCount") == 0,
            "GPU terminal cut is incomplete: " + header.dump());
        const auto rows = read(rootJob, "streaming.GPUDriven.activeGroups");
        std::map<uint64_t, size_t> expectedRoots;
        for (uint32_t index = 0; index < instances.size(); ++index) {
            for (const auto& group : rootGroups[instances[index].primitiveIndex]) {
                require(expectedRoots.emplace((uint64_t(index) << 32u) | group.pageIndex, expectedRoots.size()).second,
                    "Duplicate terminal page for a stream instance");
            }
        }
        require(rows.size() == expectedRoots.size(), "GPU terminal group capture is incomplete");
        std::vector<bool> seen(expectedRoots.size());
        for (const auto& row : rows) {
            const uint32_t index = row.at("instanceIndex");
            const uint32_t page = row.at("pageIndex");
            const auto found = expectedRoots.find((uint64_t(index) << 32u) | page);
            require(index < instances.size() && found != expectedRoots.end() && !seen[found->second],
                "Invalid or duplicate GPU terminal group ownership");
            seen[found->second] = true;
            const auto& expected = instances[index];
            const auto& groups = rootGroups[expected.primitiveIndex];
            const auto group = std::find_if(groups.begin(), groups.end(), [&](const auto& value) { return value.pageIndex == page; });
            require(group != groups.end(), "GPU terminal page has no owning root group");
            const uint32_t mask = group->clusterCount == 32 ? ~0u : (1u << group->clusterCount) - 1u;
            require(row.at("gpuSceneInstanceIndex") == index && row.at("primitiveIndex") == expected.primitiveIndex &&
                row.at("materialIndex") == expected.materialIndex && row.at("clusterCount") == group->clusterCount &&
                row.at("lodLevel") == group->lodLevel && row.at("clusterSelectionMask") == mask,
                "GPU terminal group or instance mapping differs from the cache");
            for (uint32_t r = 0; r < 4; ++r) {
                for (uint32_t c = 0; c < 4; ++c) {
                    require(std::abs(row.at("world").at(r*4+c).get<float>() - expected.worldMatrix[r*4+c]) < 1e-5f,
                        "GPU instance transform differs from the cache");
                }
            }
        }
        require(std::all_of(seen.begin(), seen.end(), [](bool value) { return value; }), "Missing GPU terminal groups");
        report["gpuRootCoverage"] = {{"verifiedInstances", instances.size()}, {"verifiedGroups", seen.size()}, {"header", header}};
        if (unified && !superSponza) {
            auto* gpuScene = preview.subsystemHost()->get<GPUSceneSubsystem>();
            uint32_t blendInstances = 0;
            for (const auto& instance : gpuScene->instances()) {
                const auto& material = gpuScene->materials()[instance.material.index];
                require(instance.drawKey.bucket != GPUSceneDrawBucket::Blend, "Effective-opaque instance was dropped as BLEND");
                if (material.material.alphaMode == "BLEND") { ++blendInstances; }
            }
            if (miniZorah) { require(blendInstances == 606, "Lost MiniZorah constant-alpha BLEND instances"); }
            report["effectiveOpaqueBlendInstances"] = blendInstances;
        }
        // Freeze the cut and remove history dependence for producer comparison.
        if (unified) { graph.setNodeRuntimeProperty(node, "hybridRaster", false); }
        graph.setNodeRuntimeProperty(node, "instanceHzbCull", false);
        graph.setNodeRuntimeProperty(node, "meshletHzbCull", false);
        for (uint32_t frame = 0; frame < 3; ++frame) { renderFrame(); }
        std::vector<uint32_t> hardware(preview.pixels().begin(), preview.pixels().end());
        {
            std::ofstream output(context.outputDirectory / (label + "-root-visibility.bin"), std::ios::binary);
            output.write(reinterpret_cast<const char*>(hardware.data()), hardware.size() * sizeof(uint32_t));
        }
        // The scalar consumer rejects textured scenes. SuperSponza exercises
        // real visibility/alpha rasterization and the same producer comparison.
        if (unified && !superSponza) {
            const auto resolveNode = graph.findNode("MaterialResolve")->id;
            graph.setNodeRuntimeProperty(resolveNode, "visualization", "baseColor");
            renderFrame("MaterialResolve.color");
            auto* gpuScene = preview.subsystemHost()->get<GPUSceneSubsystem>();
            uint32_t maxColorError = 0;
            uint64_t checkedPixels = 0;
            for (size_t pixel = 0; pixel < hardware.size(); ++pixel) {
                if (hardware[pixel] == 0) { continue; }
                const uint32_t group = ((hardware[pixel] >> kVisibilityTriangleBits) - 1u) /
                    header.at("maxActiveGroupClusters").get<uint32_t>();
                require(group < rows.size(), "Visibility ID outside the terminal frontier");
                const uint32_t instanceId = rows[group].at("gpuSceneInstanceIndex");
                const auto& instance = gpuScene->instances()[instanceId];
                const auto base = gpuScene->materials()[instance.material.index].material.baseColorFactor;
                const float components[] = {base.x, base.y, base.z};
                for (uint32_t channel = 0; channel < 3; ++channel) {
                    const int expected = int(std::round(std::pow(std::clamp(components[channel], 0.f, 1.f), 1.f / 2.2f) * 255));
                    const int actual = (preview.pixels()[pixel] >> (channel * 8)) & 255;
                    maxColorError = std::max(maxColorError, uint32_t(std::abs(expected - actual)));
                }
                ++checkedPixels;
            }
            require(checkedPixels > 64 && maxColorError <= 1, "Scalar resolve does not preserve source base color");
            report["baseColorValidation"] = {{"checkedPixels", checkedPixels}, {"maxByteError", maxColorError}};
            graph.setNodeRuntimeProperty(resolveNode, "visualization", "shaded");
        }
        if (unified) {
            graph.setNodeRuntimeProperty(node, "hybridRaster", true);
            graph.setNodeRuntimeProperty(node, "asyncSoftwareRaster", true);
            graph.setNodeRuntimeProperty(node, "softwareRasterMaxPixels", 64.0f);
            for (uint32_t frame = 0; frame < 3; ++frame) { renderFrame(); }
            uint64_t mismatch = 0, coverageMismatch = 0, interiorMismatch = 0;
            for (size_t pixel = 0; pixel < hardware.size(); ++pixel) {
                mismatch += hardware[pixel] != preview.pixels()[pixel];
                coverageMismatch += (hardware[pixel] == 0) != (preview.pixels()[pixel] == 0);
                if (hardware[pixel] != preview.pixels()[pixel] && pixel >= width && pixel + width < hardware.size() &&
                    pixel % width != 0 && pixel % width != width - 1 &&
                    hardware[pixel - 1] == hardware[pixel] && hardware[pixel + 1] == hardware[pixel] &&
                    hardware[pixel - width] == hardware[pixel] && hardware[pixel + width] == hardware[pixel] &&
                    preview.pixels()[pixel - 1] == preview.pixels()[pixel] && preview.pixels()[pixel + 1] == preview.pixels()[pixel] &&
                    preview.pixels()[pixel - width] == preview.pixels()[pixel] && preview.pixels()[pixel + width] == preview.pixels()[pixel]) {
                    ++interiorMismatch;
                }
            }
            report["hardwareHybridComparison"] = {{"pixels", hardware.size()}, {"idMismatch", mismatch},
                {"coverageMismatch", coverageMismatch}, {"interiorIdMismatch", interiorMismatch},
                {"asyncComputeBranches", preview.executionStats().asyncComputeBranches}};
            {
                std::ofstream output(context.outputDirectory / (label + "-root-hybrid.bin"), std::ios::binary);
                output.write(reinterpret_cast<const char*>(preview.pixels().data()), hardware.size() * sizeof(uint32_t));
            }
            require(mismatch <= std::max<size_t>(8, hardware.size() / 1000), "HW/async hybrid visibility mismatch");
            report["p1ClassificationEquivalence"] = Json::array();
            for (bool fastMetadata : {false, true}) { compareClassification(fastMetadata, "terminal roots"); }
            graph.setNodeRuntimeProperty(node, "metadataFastClassification", true);
            graph.setNodeRuntimeProperty(node, "softwareRasterMaxPixels", 8.0f);
        }
        graph.setNodeRuntimeProperty(node, "instanceHzbCull", true);
        graph.setNodeRuntimeProperty(node, "meshletHzbCull", true);
        std::printf("[%s] verified all %zu GPU instances and %zu terminal groups at %.2fs\n",
            label.c_str(), instances.size(), seen.size(), seconds());
        std::fflush(stdout);
        graph.setNodeRuntimeProperty(node, "autoLod", true);
        graph.setNodeRuntimeProperty(node, "lodPixelError", 1.5f);
        const auto originalCamera = miniZorah ? graph.viewProperties().at("camera") : graph.findNode(node)->properties.at("camera");
        const float3 center = worldBounds.center();
        const float radius = std::max(worldBounds.radius(), 1.0f);
        report["worldBounds"] = {{"min", {worldBounds.min.x, worldBounds.min.y, worldBounds.min.z}},
            {"max", {worldBounds.max.x, worldBounds.max.y, worldBounds.max.z}}, {"radius", radius}};
        Json cameras = Json::array({{{"name", "original"}, {"camera", originalCamera}}});
        if (miniZorah || superSponza) {
            auto farCamera = originalCamera;
            farCamera["eye"] = {center.x + radius * 2, center.y + radius * 1.4f, center.z + radius * 2};
            farCamera["center"] = {center.x, center.y, center.z};
            farCamera["znear"] = std::max(originalCamera["znear"].get<float>(), radius * .001f);
            farCamera["zfar"] = radius * 5;
            cameras.push_back({{"name", "far"}, {"camera", farCamera}});
            auto nearCamera = originalCamera;
            for (uint32_t axis = 0; axis < 3; ++axis) {
                nearCamera["eye"][axis] = originalCamera["eye"][axis].get<float>() * .7f + originalCamera["center"][axis].get<float>() * .3f;
            }
            cameras.push_back({{"name", "near"}, {"camera", nearCamera}});
        }
        for (const auto& camera : cameras) {
            report["currentCamera"] = camera;
            if (miniZorah) {
                require(viewport.setCameraProperties(camera.at("camera")), "Viewport camera update rejected");
            } else {
                graph.setNodeRuntimeProperty(node, "camera", camera.at("camera"));
            }
            for (uint32_t frame = 0; frame < (miniZorah ? 48u : 16u); ++frame) { renderFrame(); }
            if (unified) {
                // Freeze this camera's settled live LOD cut while comparing both
                // producer/consumer pairs with HZB enabled. Restore live streaming
                // before advancing to the next pose.
                graph.setNodeRuntimeProperty(node, "benchmarkFreezeStreaming", true);
                for (bool fastMetadata : {false, true}) {
                    compareClassification(fastMetadata, camera.at("name").get<std::string>());
                }
                graph.setNodeRuntimeProperty(node, "metadataFastClassification", true);
                graph.setNodeRuntimeProperty(node, "benchmarkFreezeStreaming", false);
                renderFrame();
            }
            const auto job = captureHeader(false);
            const auto active = read(job, "streaming.GPUDriven.activeHeader").at(0);
            const uint64_t covered = coveredPixels();
            require(covered > 64, "Camera produced no useful geometry coverage: " + camera.dump() + " active=" + active.dump());
            require(observer.latest.value("terminalReady", false), "Terminal pages lost while changing camera");
            Json result{{"name", camera.at("name")}, {"camera", camera.at("camera")},
                {"coveredPixels", covered}, {"activeHeader", active}, {"streaming", observer.latest}};
            renderFrame(unified && !superSponza ? "MaterialResolve.color" : "GPUDriven.color");
            const auto imagePath = context.outputDirectory / (label + "-" + camera.at("name").get<std::string>() + ".png");
            require(saveRgba8Png(imagePath, reinterpret_cast<const uint8_t*>(preview.pixels().data()), width, height, log), log);
            result["image"] = imagePath.generic_string();
            report["cases"].push_back(std::move(result));
            std::printf("[%s] camera=%s pixels=%llu groups=%u time=%.2fs\n", label.c_str(),
                camera.at("name").get<std::string>().c_str(), static_cast<unsigned long long>(covered),
                active.at("activeGroupCount").get<uint32_t>(), seconds());
            std::fflush(stdout);
        }
        require(!observer.latest.value("clusterRtxEnabled", true), "Unexpected CLAS/BLAS path");
        require(observer.latest.at("stats").at("totalPageLoadFailureCount") == 0 &&
            observer.latest.at("stats").at("totalGpuInvalidRequestCount") == 0, "Stream page load/request failure");
        if (unified) {
            width = 321; height = 197;
            renderFrame(superSponza ? "GPUDriven.color" : "MaterialResolve.color");
            require(preview.pixels().size() == size_t(width) * height, "Resize failed");
            // Remove the producer and its borrowed stream resources, then reopen.
            RenderGraph empty;
            empty.addNode("FinalBlitPass", "Empty", {});
            require(bool(preview.render(empty, width, height, "Empty.color")), preview.lastLog());
            auto* gpuScene = preview.subsystemHost()->get<GPUSceneSubsystem>();
            require(gpuScene->instances().empty(), "Scene source lease survived producer removal");
            graph.setNodeRuntimeProperty(node, "autoLod", false);
            graph.setNodeRuntimeProperty(node, "lodLevel", 31);
            for (uint32_t frame = 0; frame < 64; ++frame) {
                renderFrame();
                if (observer.latest.value("terminalReady", false) && coveredPixels() > 0) { break; }
            }
            require(observer.latest.value("terminalReady", false) && coveredPixels() > 0, "Scene reopen failed");
            report["resizeReleaseReopen"] = "passed";
        }
        report["globalGPUSceneInstances"] = instances.size();
        report["frames"] = frames; report["status"] = "passed";
        saveReport();
        return RHITestResult::pass(label + " complete root coverage and first frames verified");
    } catch (const std::exception& error) {
        report["status"] = "failed"; report["error"] = error.what();
        saveReport();
        return RHITestResult::fail(error.what());
    }
}

class StreamAssetOnlyFirstFrameTest final : public RHITest {
public:
    StreamAssetOnlyFirstFrameTest() { type = RHITestType::Rendering; name = "streamasset_only_first_frame"; }
    RHITestResult run(RHITestContext& context) override { return runStreamStartup(context, false); }
};
class MiniZorahFirstFrameTest final : public RHITest {
public:
    MiniZorahFirstFrameTest() { type = RHITestType::Rendering; name = "minizorah_stream_first_frame"; }
    RHITestResult run(RHITestContext& context) override { return runStreamStartup(context, true); }
};
METALLIC_REGISTER_RHI_TEST(StreamAssetOnlyFirstFrameTest);
METALLIC_REGISTER_RHI_TEST(MiniZorahFirstFrameTest);
class StreamMetadataVBufferTest final : public RHITest {
public:
    StreamMetadataVBufferTest() { type = RHITestType::Rendering; name = "stream_metadata_vbuffer"; }
    RHITestResult run(RHITestContext& context) override { return runStreamStartup(context, false, true); }
};
class MiniZorahVBufferTest final : public RHITest {
public:
    MiniZorahVBufferTest() { type = RHITestType::Rendering; name = "minizorah_vbuffer"; }
    RHITestResult run(RHITestContext& context) override { return runStreamStartup(context, true, true); }
};
METALLIC_REGISTER_RHI_TEST(StreamMetadataVBufferTest);
METALLIC_REGISTER_RHI_TEST(MiniZorahVBufferTest);

class SuperSponzaStreamFirstFrameTest final : public RHITest {
public:
    SuperSponzaStreamFirstFrameTest() { type = RHITestType::Rendering; name = "super_sponza_stream_first_frame"; }
    RHITestResult run(RHITestContext& context) override { return runStreamStartup(context, false, true, true); }
};
METALLIC_REGISTER_RHI_TEST(SuperSponzaStreamFirstFrameTest);

class MiniZorahGroundCoverageTest final : public RHITest {
public:
    MiniZorahGroundCoverageTest() { type = RHITestType::Rendering; name = "minizorah_ground_coverage"; }
    RHITestResult run(RHITestContext& context) override
    {
        const char* enabled = std::getenv("METALLIC_TEST_MINIZORAH");
        if (!enabled || std::string_view(enabled) != "1") { return RHITestResult::skip("Requires MiniZorah cache"); }
        try {
            RenderSampleLoadResult sample;
            std::string log;
            require(loadBuiltInRenderSample("gpu-driven-minizorah-vbuffer", sample, log), log);
            auto& graph = sample.graph;
            const auto node = graph.findNode("GPUDriven")->id;
            auto camera = graph.viewProperties().at("camera");
            camera["eye"] = {64.801514f, 5.373773f, .592118f};
            camera["center"] = {69.286797f, -.135649f, -4.914468f};
            RenderView viewport;
            require(viewport.setCameraProperties(camera), "Invalid ground camera");
            StreamStartupObserver observer;
            RenderGraphPreviewRenderer preview;
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)), preview.lastLog());
            preview.bindRenderView(&viewport);
            preview.setDebugObserver(&observer);
            graph.setNodeRuntimeProperty(node, "visualization", "meshlet");
            graph.markOutput("GPUDriven.color");
            graph.markOutput("GPUDriven.visibility");
            constexpr uint32_t width = 1074, height = 510;
            const auto render = [&](const char* output = "GPUDriven.color") {
                require(bool(preview.render(graph, width, height, output)), preview.lastLog());
                observer.debug.poll();
            };
            Json report = Json::array();
            const auto capture = [&](const char* label) {
                render();
                const auto colors = preview.pixels();
                require(saveRgba8Png(context.outputDirectory / (std::string("Ground-") + label + ".png"),
                    reinterpret_cast<const uint8_t*>(preview.pixels().data()), width, height, log), log);
                render("GPUDriven.visibility");
                std::ofstream pixels(context.outputDirectory / (std::string("Ground-") + label + ".bin"), std::ios::binary);
                pixels.write(reinterpret_cast<const char*>(preview.pixels().data()), preview.pixels().size() * sizeof(uint32_t));
                report.push_back({{"case", label}, {"streaming", observer.latest}});
                std::ofstream out(context.outputDirectory / "GroundReport.json"); out << report.dump(2);
                std::printf("[Ground] %s\n", label); std::fflush(stdout);
                return colors;
            };
            for (uint32_t frame = 0; frame < 240; ++frame) { render(); }
            require(observer.latest.value("terminalReady", false), "Ground camera terminal cut is incomplete");
            const auto baseline = capture("default");
            graph.setNodeRuntimeProperty(node, "instanceHzbCull", false);
            graph.setNodeRuntimeProperty(node, "meshletHzbCull", false);
            for (uint32_t frame = 0; frame < 8; ++frame) { render(); }
            require(capture("no-hzb") == baseline, "HZB changed converged ground coverage");
            graph.setNodeRuntimeProperty(node, "instanceFrustumCull", false);
            graph.setNodeRuntimeProperty(node, "meshletFrustumCull", false);
            for (uint32_t frame = 0; frame < 8; ++frame) { render(); }
            require(capture("no-cull") == baseline, "Frustum culling changed converged ground coverage");
            graph.setNodeRuntimeProperty(node, "hybridRaster", false);
            for (uint32_t frame = 0; frame < 8; ++frame) { render(); }
            const auto hardware = capture("hardware");
            uint32_t mismatch = 0;
            for (size_t i = 0; i < baseline.size(); ++i) { mismatch += baseline[i] != hardware[i]; }
            // HW/SW subpixel edge ties may select adjacent triangle IDs.
            require(mismatch <= baseline.size() / 500, "HW/hybrid ground images diverged");
            return RHITestResult::pass("Ground camera culling and HW/hybrid coverage verified");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(MiniZorahGroundCoverageTest);

class StreamReflectedWindingTest final : public RHITest {
public:
    StreamReflectedWindingTest() { type = RHITestType::Rendering; name = "stream_reflected_winding"; }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto path = std::filesystem::absolute(context.outputDirectory / "ReflectedTriangle.gltf");
            const auto cache = path.parent_path() / "ReflectedTriangle.meshstream.bin";
            const float positions[] = {-.8f, -.8f, 0, .8f, -.8f, 0, 0, .8f, 0};
            { std::ofstream out(path.parent_path() / "ReflectedTriangle.bin", std::ios::binary);
                out.write(reinterpret_cast<const char*>(positions), sizeof(positions)); }
            Json asset = {{"asset", {{"version", "2.0"}}}, {"scene", 0},
                {"scenes", {{{"nodes", {0, 1}}}}},
                {"nodes", {{{"mesh", 0}, {"translation", {-1, 0, 0}}},
                    {{"mesh", 0}, {"translation", {1, 0, 0}}, {"scale", {-1, 1, 1}}}}},
                {"buffers", {{{"uri", "ReflectedTriangle.bin"}, {"byteLength", sizeof(positions)}}}},
                {"bufferViews", {{{"buffer", 0}, {"byteLength", sizeof(positions)}}}},
                {"accessors", {{{"bufferView", 0}, {"componentType", 5126}, {"count", 3},
                    {"type", "VEC3"}, {"min", {-.8, -.8, 0}}, {"max", {.8, .8, 0}}}}},
                {"meshes", {{{"primitives", {{{"attributes", {{"POSITION", 0}}}, {"material", 0}}}}}}},
                {"materials", {{{"doubleSided", false}}}}};
            { std::ofstream out(path); out << asset.dump(); }
            std::string log;
            require(scene::buildMeshletStreamAssetOffline({.sourcePath = path, .outputPath = cache}, log), log);
            scene::Scene source;
            require(source.loadStreamMetadata(path), source.lastLoadResult().error);
            RenderGraphPreviewRenderer preview;
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)), preview.lastLog());
            preview.bindRuntimeScene(&source);
            RenderGraph graph;
            Json camera = {{"eye", {0, 0, 5}}, {"center", {0, 0, 0}}, {"up", {0, 1, 0}},
                {"znear", .01}, {"zfar", 10}, {"fovDegrees", 60}, {"reversedZ", true}};
            graph.addNode("VisibilityBufferPass", "Raster", {{"path", path.generic_string()},
                {"streamAssetPath", cache.generic_string()},
                {"maxResidentPages", 4}, {"maxLockedFallbackPages", 4}, {"maxActiveGroups", 64},
                {"maxGpuPageRequests", 64}, {"maxTraversalWorkers", 32}, {"maxTraversalWorkItems", 128},
                {"autoLod", false}, {"instanceHzbCull", false}, {"meshletHzbCull", false},
                {"meshletNormalConeCull", false}, {"hybridRaster", false}, {"camera", camera}});
            graph.markOutput("Raster.visibility");
            const auto node = graph.findNode("Raster")->id;
            const auto render = [&]() {
                require(bool(preview.render(graph, 128, 64, "Raster.visibility")), preview.lastLog());
            };
            for (uint32_t frame = 0; frame < 16; ++frame) { render(); }
            const auto hardware = preview.pixels();
            uint32_t covered = 0;
            for (uint32_t y = 0; y < 64; ++y) {
                for (uint32_t x = 0; x < 64; ++x) {
                    const bool left = hardware[y * 128 + x] != 0;
                    const bool right = hardware[y * 128 + 127 - x] != 0;
                    require(left == right, "Reflected single-sided instance lost front-face coverage");
                    covered += left;
                }
            }
            require(covered > 64, "Winding fixture produced no useful front coverage");
            for (bool cone : {false, true}) {
                graph.setNodeRuntimeProperty(node, "meshletNormalConeCull", cone);
                for (bool hybrid : {false, true}) {
                    graph.setNodeRuntimeProperty(node, "hybridRaster", hybrid);
                    graph.setNodeRuntimeProperty(node, "asyncSoftwareRaster", true);
                    graph.setNodeRuntimeProperty(node, "softwareRasterMaxPixels", 1024.f);
                    render();
                    const auto actual = preview.pixels();
                    uint32_t mismatch = 0, actualCovered = 0;
                    for (size_t i = 0; i < hardware.size(); ++i) { mismatch += hardware[i] != actual[i]; actualCovered += actual[i] != 0; }
                    require(mismatch == 0, "Reflected HW/SW or normal cone coverage/IDs differ: cone=" + std::to_string(cone) +
                        " hybrid=" + std::to_string(hybrid) + " mismatch=" + std::to_string(mismatch) + " covered=" + std::to_string(actualCovered));
                    camera["eye"] = {0, 0, -5};
                    graph.setNodeRuntimeProperty(node, "camera", camera);
                    render();
                    require(std::all_of(preview.pixels().begin(), preview.pixels().end(), [](uint32_t id) { return id == 0; }),
                        "Reflected single-sided instance did not reject back faces");
                    camera["eye"] = {0, 0, 5};
                    graph.setNodeRuntimeProperty(node, "camera", camera);
                }
            }
            return RHITestResult::pass("Reflected and regular instances preserve front/back coverage in HW/SW rasterization");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(StreamReflectedWindingTest);

class GPUSceneCoverageClassificationTest final : public RHITest
{
public:
    GPUSceneCoverageClassificationTest() { type = RHITestType::Resource; name = "gpu_scene_coverage_classification"; }
    RHITestResult run(RHITestContext&) override
    {
        try {
            scene::RenderMaterial material;
            material.baseColorFactor.w = 1.0f;
            material.alphaMode = "MASK";
            material.alphaCutoff = 0.5f;
            for (bool doubleSided : {false, true}) {
                material.doubleSided = doubleSided;
                material.valueProgram.clear();
                const auto opaque = doubleSided ? GPUSceneDrawBucket::OpaqueDoubleSided : GPUSceneDrawBucket::OpaqueSingleSided;
                const auto masked = doubleSided ? GPUSceneDrawBucket::MaskedDoubleSided : GPUSceneDrawBucket::MaskedSingleSided;
                require(classifyGPUSceneMaterial(material, true) == opaque, "Default constant MASK lost opaque promotion");
                material.valueProgram = R"({"version":1,"coverage":{"op":"uv"}})";
                require(classifyGPUSceneMaterial(material, true) == masked, "Custom Coverage incorrectly promoted to opaque");
                material.alphaMode = "OPAQUE";
                require(classifyGPUSceneMaterial(material, true) == opaque, "Authored OPAQUE bucket changed");
                material.alphaMode = "BLEND";
                require(classifyGPUSceneMaterial(material, true) == GPUSceneDrawBucket::Blend, "Program-bearing BLEND incorrectly promoted");
                material.alphaMode = "MASK";
            }
            // Exercise the fingerprint path used when adding/removing Coverage
            // from a constant-alpha instance, not only direct classification.
            std::array<scene::RenderMaterial, 1> editedMaterials{material};
            editedMaterials[0].valueProgram.clear();
            GPUScene gpuScene;
            std::string log;
            GPUSceneSourceView view;
            view.constantAlphaOpaque = true;
            view.materials = editedMaterials;
            ++view.externalRevision;
            require(bool(gpuScene.rebuild(view, log)), log);
            editedMaterials[0].valueProgram = R"({"version":1,"coverage":{"op":"uv"}})";
            ++view.externalRevision;
            require(gpuScene.sync(view) == GPUSceneSyncResult::RebuildRequired, "Adding Coverage failed to invalidate opaque bucket");
            require(bool(gpuScene.rebuild(view, log)), log);
            require(gpuScene.materials()[0].bucket == GPUSceneDrawBucket::MaskedDoubleSided, "Coverage rebuild did not install MASK bucket");
            editedMaterials[0].valueParameters[0] = 0.25f;
            ++view.externalRevision;
            require(gpuScene.sync(view) != GPUSceneSyncResult::RebuildRequired, "Coverage parameter edit rebuilt geometry");
            editedMaterials[0].valueProgram = R"({"version":1,"coverage":{"op":"mul","args":[{"op":"uv"},2]}})";
            ++view.externalRevision;
            require(gpuScene.sync(view) != GPUSceneSyncResult::RebuildRequired, "Coverage code replacement rebuilt geometry");
            editedMaterials[0].valueProgram.clear();
            ++view.externalRevision;
            require(gpuScene.sync(view) == GPUSceneSyncResult::RebuildRequired, "Removing Coverage failed to invalidate MASK bucket");
            require(bool(gpuScene.rebuild(view, log)), log);
            require(gpuScene.materials()[0].bucket == GPUSceneDrawBucket::OpaqueDoubleSided, "Removing Coverage lost constant-alpha promotion");
            require(gpuScene.geometries().empty() && gpuScene.instances().empty(), "Classification fixture unexpectedly needs geometry");
            return RHITestResult::pass("Custom Coverage preserves MASK buckets; program presence invalidates classification without parameter/code rebuilds");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(GPUSceneCoverageClassificationTest);

class StreamSceneCacheRoutingTest final : public RHITest {
public:
    StreamSceneCacheRoutingTest() { type = RHITestType::Resource; name = "stream_scene_cache_routing"; }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto directory = std::filesystem::absolute(context.outputDirectory / "SceneCacheRouting");
            std::filesystem::create_directories(directory);
            const auto sourcePath = directory / "Metadata.gltf";
            const auto residentPath = directory / "Resident.gltf";
            const auto cachePath = directory / "Metadata.meshstream.bin";
            const auto residentCachePath = directory / "Resident.meshstream.bin";
            const float positions[] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
            { std::ofstream file(directory / "Triangle.bin", std::ios::binary);
                file.write(reinterpret_cast<const char*>(positions), sizeof(positions)); }
            Json source = {{"asset", {{"version", "2.0"}}}, {"scene", 0},
                {"scenes", {{{"nodes", {0, 1}}}}},
                {"nodes", {{{"mesh", 0}}, {{"mesh", 0}, {"translation", {2, 0, 0}}}}},
                {"buffers", {{{"uri", "Triangle.bin"}, {"byteLength", sizeof(positions)}}}},
                {"bufferViews", {{{"buffer", 0}, {"byteLength", sizeof(positions)}}}},
                {"accessors", {{{"bufferView", 0}, {"componentType", 5126}, {"count", 3},
                    {"type", "VEC3"}, {"min", {0, 0, 0}}, {"max", {1, 1, 0}}}}},
                {"meshes", {{{"primitives", {{{"attributes", {{"POSITION", 0}}}}}}}}}};
            auto residentSource = source;
            residentSource["scenes"][0]["nodes"] = {0};
            residentSource["nodes"].erase(1);
            { std::ofstream file(residentPath); file << residentSource.dump(); }
            // Keep the fixture small while making any resident-import fallback
            // fail at the same required-extension boundary as MiniZorah.
            source["extensionsRequired"] = {"EXT_meshopt_compression"};
            { std::ofstream file(sourcePath); file << source.dump(); }
            std::string log;
            require(scene::buildMeshletStreamAssetOffline({.sourcePath = sourcePath, .outputPath = cachePath}, log), log);
            require(scene::buildMeshletStreamAssetOffline({.sourcePath = residentPath, .outputPath = residentCachePath}, log), log);
            scene::Scene metadata;
            require(metadata.loadStreamMetadata(sourcePath), metadata.lastLoadResult().error);
            require(metadata.sources().size() == 1 && metadata.hasStreamGeometry(), "Ordinary metadata source identity missing");
            require(!metadata.isComposed() && metadata.renderNodes().size() == 2,
                "Ordinary repeated-mesh metadata fixture is invalid");
            require(metadata.renderPrimitives().front().positions.empty(), "Metadata fixture loaded resident geometry");
            const auto cacheSize = std::filesystem::file_size(cachePath);
            const auto cacheTime = std::filesystem::last_write_time(cachePath);

            RenderSubsystemHost host;
            require(host.registerSubsystem<StreamerSubsystem>(log), log);
            require(bool(host.initialize(context.device, 1, log)), log);
            require(bool(host.activate(StreamerSubsystem::kSubsystemId, log)), log);
            auto* streamer = host.get<StreamerSubsystem>();
            const SceneStreamingRequirements requirements{.geometry = true};
            const RenderGraphProperties properties{{"streamAssetPath", cachePath.generic_string()},
                {"maxResidentPages", 4}, {"maxLockedFallbackPages", 4}, {"maxActiveGroups", 64},
                {"maxGpuPageRequests", 64}, {"maxTraversalWorkers", 32}, {"maxTraversalWorkItems", 128}};
            std::shared_ptr<PreparedSceneResources> prepared;
            require(bool(streamer->prepareScene(requirements, properties, &metadata, prepared, log)), log);
            require(prepared->streamAssetPath == cachePath && prepared->streamSourcePath == sourcePath,
                "Ordinary metadata import did not reuse its cooked source cache");
            const auto originalStream = prepared->geometry;
            require(bool(streamer->prepareScene(requirements, properties, &metadata, prepared, log)), log);
            require(prepared->geometry == originalStream, "Unchanged metadata scene replaced its stream");

            scene::Scene composed;
            // The source, instance count and primitive ordinal all match this
            // cache. Only composition ownership should select a session cache.
            require(composed.compose({{.id = "single", .path = residentPath}}, log, residentPath), log);
            require(composed.sources().size() == 1, "Single-source composition fixture is invalid");
            require(composed.isComposed(), "Single-source composition lost its composed identity");
            scene::MeshletStreamAsset residentAsset;
            require(residentAsset.open(residentCachePath, log) &&
                residentAsset.isRuntimeCompatibleForSource(composed.filename(), log), log);
            require(residentAsset.instanceCount() == 1 && composed.renderNodes().size() == 1 &&
                residentAsset.instances()[0].renderNodeIndex == 0 &&
                residentAsset.primitives()[residentAsset.instances()[0].primitiveIndex].renderPrimitiveIndex ==
                    uint32_t(composed.renderNodes()[0].renderPrimitiveIndex), "Composition cache prerequisite does not match the source");
            residentAsset.close();
            const auto residentCacheSize = std::filesystem::file_size(residentCachePath);
            const auto residentCacheTime = std::filesystem::last_write_time(residentCachePath);
            auto composedProperties = properties;
            composedProperties["streamAssetPath"] = residentCachePath.generic_string();
            std::shared_ptr<PreparedSceneResources> composedPrepared;
            require(bool(streamer->prepareScene(requirements, composedProperties, &composed, composedPrepared, log)), log);
            require(composedPrepared->streamAssetPath != residentCachePath &&
                composedPrepared->streamSourcePath != residentPath, "Single-source composition reused the authored source cache");
            require(std::filesystem::file_size(residentCachePath) == residentCacheSize &&
                std::filesystem::last_write_time(residentCachePath) == residentCacheTime, "Composition rewrote the authored cache");
            require(std::filesystem::file_size(cachePath) == cacheSize &&
                std::filesystem::last_write_time(cachePath) == cacheTime, "Scene preparation rewrote the authored cache");
            composedPrepared.reset();
            composed.clear();
            require(!composed.isComposed(), "Clear retained composed identity");
            require(composed.compose({{.id = "single", .path = residentPath}}, log), log);
            require(composed.loadStreamMetadata(sourcePath), composed.lastLoadResult().error);
            require(!composed.isComposed(), "Ordinary reload retained composed identity");
            return RHITestResult::pass("Ordinary metadata imports reuse cooked caches; single-source compositions keep session caches");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(StreamSceneCacheRoutingTest);

class StreamMetadataContractTest final : public RHITest {
public:
    StreamMetadataContractTest() { type = RHITestType::Rendering; name = "stream_metadata_contract"; }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto path = std::filesystem::absolute(context.outputDirectory / "MetadataOnly.gltf");
            Json metadata = {{"asset", {{"version", "2.0"}}}, {"scene", 0},
                {"extensionsRequired", {"EXT_meshopt_compression"}},
                {"scenes", {{{"nodes", {0, 1}}}}},
                {"nodes", {{{"mesh", 0}}, {{"mesh", 0}, {"translation", {2, 0, 0}}}}},
                {"buffers", {{{"uri", "intentionally-absent-10gb.bin"}, {"byteLength", 10000000000ull}}}},
                {"bufferViews", {{{"buffer", 0}, {"byteOffset", 5000000000ull}, {"byteLength", 36}}}},
                {"accessors", {{{"bufferView", 0}, {"componentType", 5126}, {"count", 3},
                    {"type", "VEC3"}, {"min", {0, 0, 0}}, {"max", {1, 1, 0}}}}},
                {"meshes", {{{"primitives", {{{"attributes", {{"POSITION", 0}}}, {"material", 0}}}}}}},
                {"materials", {{{"alphaMode", "BLEND"}, {"doubleSided", true},
                    {"pbrMetallicRoughness", {{"baseColorFactor", {.2, .4, .6, 1.0}}}}}}}};
            { std::ofstream file(path); file << metadata.dump(); }
            scene::Scene source;
            require(source.loadStreamMetadata(path), source.lastLoadResult().error);
            require(source.valid() && source.hasStreamGeometry() && source.renderNodes().size() == 2, "Metadata scene topology");
            require(source.bounds().max.x == 3 && source.materials()[0].alphaMode == "BLEND", "Metadata transforms/material preservation");
            for (const auto& primitive : source.renderPrimitives()) {
                require(primitive.positions.empty() &&
                    primitive.indices.empty() && primitive.meshletLodClusters.empty() && primitive.triangleCount == 1, "Metadata imported geometry");
            }
            GPUScene gpuScene;
            std::string log;
            auto view = GPUSceneSourceView::fromScene(source);
            require(bool(gpuScene.rebuild(view, log)), log);
            require(gpuScene.geometries().size() == 1 && gpuScene.instances().size() == 2 &&
                gpuScene.materials()[0].bucket == GPUSceneDrawBucket::OpaqueDoubleSided, "Global identity or constant-alpha classification");
            const auto id = gpuScene.instanceForRenderNode(1);
            require(gpuScene.sync(view) != GPUSceneSyncResult::RebuildRequired && gpuScene.instanceForRenderNode(1) == id, "Unstable identity");
            view.constantAlphaOpaque = false;
            require(gpuScene.sync(view) == GPUSceneSyncResult::RebuildRequired, "Classification mode change was ignored");
            auto material = source.materials()[0]; material.baseColorFactor.w = .5f;
            require(classifyGPUSceneMaterial(material, true) == GPUSceneDrawBucket::Blend, "Real transparency incorrectly promoted");
            SceneResourceManager manager;
            const scene::Scene* resolved = nullptr;
            require(bool(manager.resolveScene({{"path", path.generic_string()}}, &source, log).transform([&](auto value) { resolved = std::move(value); })) && resolved == &source,
                "Metadata source was replaced instead of reused");
            metadata["images"] = {{{"uri", "unsupported.png"}}};
            { std::ofstream file(path); file << metadata.dump(); }
            require(source.loadStreamMetadata(path) && source.images().size() == 1 &&
                source.images()[0].encodedData.empty(), "External image metadata should not read image payloads");
            metadata["images"][0]["uri"] = "data:image/png;base64,AA==";
            { std::ofstream file(path); file << metadata.dump(); }
            require(!source.loadStreamMetadata(path) && !source.valid() && !source.hasStreamGeometry(), "Unsupported metadata load retained stale scene");
            metadata.erase("images");
            metadata.erase("extensionsRequired");
            metadata["scenes"][0]["nodes"] = {0};
            metadata["buffers"][0] = {{"uri", "ScalarTriangle.bin"}, {"byteLength", 36}};
            metadata["bufferViews"][0]["byteOffset"] = 0;
            const float positions[] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
            { std::ofstream file(path.parent_path() / "ScalarTriangle.bin", std::ios::binary); file.write(reinterpret_cast<const char*>(positions), sizeof(positions)); }
            { std::ofstream file(path); file << metadata.dump(); }
            const auto cache = path.parent_path() / "ScalarTriangle.meshstream.bin";
            require(scene::buildMeshletStreamAssetOffline({.sourcePath = path, .outputPath = cache}, log), log);
            require(source.loadStreamMetadata(path), source.lastLoadResult().error);
            RenderGraphPreviewRenderer preview;
            preview.bindRuntimeScene(&source);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)), preview.lastLog());
            RenderGraph graph;
            graph.addNode("VisibilityBufferPass", "Raster", {{"path", path.generic_string()}, {"streamAssetPath", cache.generic_string()},
                {"maxResidentPages", 4}, {"maxLockedFallbackPages", 4},
                {"maxActiveGroups", 64}, {"maxGpuPageRequests", 64}, {"maxTraversalWorkers", 32}, {"maxTraversalWorkItems", 128},
                {"autoLod", false}, {"instanceHzbCull", false}, {"meshletHzbCull", false}, {"meshletNormalConeCull", true},
                {"hybridRaster", false}, {"camera", {{"eye", {.25, .25, -2}}, {"center", {.25, .25, 0}}, {"up", {0, 1, 0}},
                    {"znear", .01}, {"zfar", 10}, {"fovDegrees", 60}}}});
            graph.markOutput("Raster.visibility");
            const auto render = [&]() { require(bool(preview.render(graph, 128, 128, "Raster.visibility")), preview.lastLog()); };
            for (uint32_t frame = 0; frame < 16; ++frame) { render(); }
            const auto hardware = preview.pixels();
            require(std::count_if(hardware.begin(), hardware.end(), [](uint32_t id) { return id != 0; }) > 128,
                "Double-sided back faces were culled by hardware or normal cone");
            const auto raster = graph.findNode("Raster")->id;
            graph.setNodeRuntimeProperty(raster, "hybridRaster", true);
            graph.setNodeRuntimeProperty(raster, "asyncSoftwareRaster", true);
            graph.setNodeRuntimeProperty(raster, "softwareRasterMaxPixels", 1024.f);
            render();
            require(hardware == preview.pixels(), "Double-sided HW/SW coverage or IDs differ");
            auto singleSided = source.materials()[0]; singleSided.doubleSided = false;
            require(source.setMaterialProperties(0, singleSided), "Material edit failed");
            for (uint32_t frame = 0; frame < 16; ++frame) { render(); }
            require(std::all_of(preview.pixels().begin(), preview.pixels().end(), [](uint32_t id) { return id == 0; }),
                "Single-sided back faces survived after material edit");
            // The independent material consumer must follow live material edits
            // while geometry stays in the same streamed metadata layout.
            auto opaque = source.materials()[0];
            opaque.alphaMode = "OPAQUE";
            opaque.doubleSided = true;
            require(source.setMaterialProperties(0, opaque), "Stream material edit failed");
            graph.addNode("VisibilityBufferMaterialPass", "Resolve", {{"visualization", "baseColor"}});
            graph.addEdge("Raster.visibility", "Resolve.visibility");
            graph.addEdge("Raster.rasterInfo", "Resolve.rasterInfo");
            graph.markOutput("Resolve.color");
            const auto resolve = [&]() {
                for (uint32_t frame = 0; frame < 4; ++frame) {
                    require(bool(preview.render(graph, 128, 128, "Resolve.color")), preview.lastLog());
                }
            };
            resolve();
            const auto baselineColors = preview.pixels();
            const auto expectedChannel = [](float value) { return uint32_t(std::round(std::pow(value, 1.f / 2.2f) * 255)); };
            const auto color = [&](float r, float g, float b) {
                return expectedChannel(r) | (expectedChannel(g) << 8u) | (expectedChannel(b) << 16u) | 0xff000000u;
            };
            require(std::count(baselineColors.begin(), baselineColors.end(), color(.2f, .4f, .6f)) > 128,
                "Stream material resolve did not preserve base color");
            auto* subsystem = preview.subsystemHost()->get<GPUSceneSubsystem>();
            require(subsystem && subsystem->instances().size() == source.renderNodes().size() &&
                subsystem->geometries().size() == source.renderPrimitives().size() &&
                subsystem->globalBufferViews().materials.buffer, "Stream fixture lost its scene metadata tables");
            const auto instance = subsystem->instanceForRenderNode(0);
            require(instance.valid(), "Stream render node has no GPUScene instance mapping");
            const auto uploads = subsystem->gpuUploadStats();
            const auto materialsBuffer = subsystem->globalBufferViews().materials.buffer;
            auto edited = opaque;
            edited.baseColorFactor.x = .8f;
            edited.baseColorFactor.y = .1f;
            edited.baseColorFactor.z = .3f;
            require(source.setMaterialProperties(0, edited), "Stream base-color edit failed");
            resolve();
            const auto& pixels = preview.pixels();
            require(pixels.size() == hardware.size() && baselineColors.size() == pixels.size(),
                "Stream material readbacks differ in size");
            const auto before = color(.2f, .4f, .6f);
            const auto after = color(.8f, .1f, .3f);
            for (size_t i = 0; i < pixels.size(); ++i) {
                const bool covered = hardware[i] != 0;
                if ((covered && baselineColors[i] != before) || pixels[i] != (covered ? after : baselineColors[i])) {
                    return RHITestResult::fail("Live stream color mismatch at pixel " + std::to_string(i) +
                        ", expected " + std::to_string(covered ? after : baselineColors[i]) +
                        ", got " + std::to_string(pixels[i]));
                }
            }
            require(subsystem->instanceForRenderNode(0) == instance, "Color edit replaced the stream instance");
            require(source.setMaterialProperties(0, opaque), "Stream material restoration failed");
            resolve();
            require(baselineColors == preview.pixels(), "Restoring the stream material changed resolved output");
            const auto& updated = subsystem->gpuUploadStats();
            require(updated.fullUploadCount == uploads.fullUploadCount &&
                updated.instanceUploadCount == uploads.instanceUploadCount &&
                updated.materialUploadCount == uploads.materialUploadCount + 2 &&
                subsystem->globalBufferViews().materials.buffer == materialsBuffer,
                "Color edit and restore should update only the existing GPU material table");
            require(subsystem->instanceForRenderNode(0) == instance && source.renderPrimitives()[0].positions.empty(),
                "Material edits changed instance identity or imported CPU geometry payloads");
            return RHITestResult::pass("Metadata import never reads external buffers, preserves identity, and classifies only constant opaque alpha");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(StreamMetadataContractTest);
} // namespace
} // namespace metallic::tests
