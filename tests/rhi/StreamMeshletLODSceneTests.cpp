#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/MeshletLOD.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Scene/MeshletStreamAsset.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace metallic::tests {
namespace {

using namespace render;

class StreamMeshletLODSceneTest final : public RHITest {
public:
    StreamMeshletLODSceneTest()
    {
        type = RHITestType::Rendering;
        name = "meshlet_lod_stream_scene_runtime_cut";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using debug::DebugValue;
        constexpr uint32_t kWidth = 193;
        constexpr uint32_t kHeight = 157;
        const auto assetPath = std::filesystem::absolute(context.outputDirectory / "StreamLODBunny.meshstream.bin");
        const std::filesystem::path sourcePath = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/StandfordBunny/scene.gltf";
        std::string log;
        if (!scene::buildMeshletStreamAssetOffline({.sourcePath = sourcePath, .outputPath = assetPath}, log)) {
            return RHITestResult::fail("Bunny streamasset build: " + log);
        }
        scene::MeshletStreamAsset asset;
        if (!asset.open(assetPath, log)) { return RHITestResult::fail(log); }
        uint32_t capacity = 0;
        uint32_t lodStateWordCount = asset.instanceCount() * 4u;
        for (const auto& instance : asset.instances()) {
            const uint32_t groupCount = asset.primitives()[instance.primitiveIndex].groupCount;
            capacity += groupCount;
            lodStateWordCount += 4u + 3u * groupCount;
        }
        if (asset.pageCount() > 64 || asset.terminalGroups().empty()) {
            return RHITestResult::fail("Bunny fixture exceeds the fully resident validation budget or has no roots");
        }

        RenderDebugRuntime debug;
        RenderGraphPreviewRenderer preview;
        const auto initialized = metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false);
        if (hasError(initialized, Error::Unsupported)) { return RHITestResult::skip("Requires mesh shaders"); }
        if (!initialized) { return RHITestResult::fail(preview.lastLog()); }
        preview.setDebugObserver(&debug);
        RenderGraph graph;
        graph.addNode("VisibilityBufferPass", "VBuffer", {
            {"path", sourcePath.generic_string()}, {"streamAssetPath", assetPath.generic_string()},
            // Exercise ordered in-frame publication below instead of the synchronous
            // startup loader, which now completes root uploads before the first frame.
            {"initialLoad", false},
            {"maxResidentPages", 64}, {"maxLockedFallbackPages", 64},
            {"maxPageUploadsPerFrame", 64}, {"maxActiveGroups", capacity},
            {"pageLoadConcurrency", 0},
            {"maxGpuPageRequests", 256}, {"maxGpuPageUnloadRequests", 256},
            {"maxTraversalWorkers", 64}, {"maxTraversalWorkItems", 4096},
            {"distributedDemandMinGroups", 32},
            {"visualization", "triangle"}, {"dlssJitter", false},
            {"camera", {{"eye", {-.0168404f, .110154f, .22f}},
                {"center", {-.0168404f, .110154f, -.00153695f}},
                {"znear", .001f}, {"zfar", 10.f}, {"orthoHeight", .24f}, {"fovDegrees", 60.f}}}});
        graph.markOutput("VBuffer.visibility");
        graph.markOutput("VBuffer.color");
        graph.markOutput("VBuffer.depth");
        const auto node = graph.findNode("VBuffer")->id;
        RenderView renderView;
        renderView.setRenderResolution(kWidth, kHeight);
        preview.bindRenderView(&renderView);
        const auto render = [&](const char* output = "VBuffer.visibility") {
            // Exercise the shared view used by the sample, including its Z
            // convention (legacy pass-local camera defaults to reversed Z).
            const auto* raster = graph.findNode(node);
            auto properties = raster->properties;
            properties.merge_patch(raster->runtimeProperties);
            if (!renderView.setCameraProperties(properties.at("camera"))) {
                throw std::runtime_error("Invalid stream test view");
            }
            const auto result = preview.render(graph, kWidth, kHeight, output);
            debug.poll();
            if (!result) { throw std::runtime_error(preview.lastLog()); }
            if (preview.width() != kWidth || preview.height() != kHeight ||
                preview.pixels().size() != kWidth * kHeight) {
                throw std::runtime_error("Stream LOD fixture rendered at an unexpected extent");
            }
        };
        const auto call = [&](const char* method, DebugValue params) {
            auto response = debug.core().dispatch({{"id", "stream-lod-scene-test"}, {"method", method}, {"params", params}});
            if (response.value("status", "") != "ok") { throw std::runtime_error(response.dump()); }
            return response.at("result");
        };
        const auto capture = [&]() -> std::string {
            return call("capture.batch", {{"pass", "VBuffer"}, {"checkpoint", "AfterTraversal"},
                {"resources", {{{"id", "streaming.VBuffer.pageTable"}, {"count", asset.pageCount()}},
                    {{"id", "streaming.VBuffer.activeHeader"}, {"count", 1}},
                    {{"id", "streaming.VBuffer.lodState"}, {"count", lodStateWordCount}},
                    {{"id", "streaming.VBuffer.activeGroups"}, {"count", capacity}}}}}).at("job");
        };
        const auto read = [&](const std::string& job, const std::string& id) {
            auto rows = DebugValue::array();
            uint64_t total = 0;
            do {
                auto page = call("eval", {{"job", job}, {"expression", "buffers[\"" + id + "\"]"},
                    {"offset", rows.size()}, {"count", 4096}}).at("value");
                total = page.at("total");
                for (auto& row : page.at("items")) { rows.push_back(std::move(row)); }
            } while (rows.size() < total);
            return rows;
        };
        struct TraversalStats {
            uint64_t allActiveGroups = 0;
            uint64_t visitedBvhNodes = 0;
            uint64_t testedGroups = 0;
        };
        const auto traversalStats = [&](const DebugValue& words) {
            if (words.size() != lodStateWordCount) {
                throw std::runtime_error("Incomplete stream BVH state capture");
            }
            TraversalStats result;
            uint32_t base = asset.instanceCount() * 4u;
            for (const auto& instance : asset.instances()) {
                const uint32_t groupCount = asset.primitives()[instance.primitiveIndex].groupCount;
                // The sparse header follows the unchanged active/mask pairs.
                const uint32_t header = base + groupCount * 2u;
                const uint32_t active = words.at(header).get<uint32_t>();
                const uint32_t visited = words.at(header + 1u).get<uint32_t>();
                const uint32_t tested = words.at(header + 2u).get<uint32_t>();
                if (active > tested || tested > groupCount || (active != 0 && visited == 0)) {
                    throw std::runtime_error("Invalid stream BVH traversal counters");
                }
                result.allActiveGroups += active;
                result.visitedBvhNodes += visited;
                result.testedGroups += tested;
                base += 4u + 3u * groupCount;
            }
            return result;
        };

        struct ExpectedGroup {
            uint32_t instance, primitive, page, mask;
            bool operator==(const ExpectedGroup&) const = default;
        };
        struct ReferenceCut {
            std::vector<ExpectedGroup> groups;
            size_t selectedCount = 0;
            DebugValue levels = DebugValue::object();
        };
        const auto referenceCut = [&](const MeshletLODView& view, uint32_t manual, const DebugValue* pageTable) {
            ReferenceCut result;
            for (uint32_t instanceIndex = 0; instanceIndex < asset.instanceCount(); ++instanceIndex) {
                const auto& sourceInstance = asset.instances()[instanceIndex];
                const auto& primitive = asset.primitives()[sourceInstance.primitiveIndex];
                std::vector<MeshletLODGroupRecord> groups;
                std::vector<MeshletLODGroupRange> ranges;
                std::vector<uint32_t> refined;
                std::vector<uint8_t> drawable;
                for (uint32_t local = 0; local < primitive.groupCount; ++local) {
                    const auto& source = asset.groups()[primitive.groupOffset + local];
                    MeshletLODGroupRecord group;
                    std::copy_n(source.boundsCenterRadius, 4, group.sphere.begin());
                    group.error = source.maxQuadricError;
                    group.level = source.lodLevel;
                    group.flags = source.flags;
                    groups.push_back(group);
                    ranges.push_back({static_cast<uint32_t>(refined.size()), source.clusterCount});
                    for (uint32_t cluster = 0; cluster < source.clusterCount; ++cluster) {
                        const uint32_t child = asset.refinedGroups()[source.clusterRefinedOffset + cluster];
                        refined.push_back(child == UINT32_MAX ? child : child - primitive.groupOffset);
                    }
                    const uint32_t state = pageTable == nullptr ? 2u :
                        pageTable->at(source.pageIndex).at("deviceOffsetAndState").get<uint32_t>() & 7u;
                    drawable.push_back(state == 2 || state == 3 ? 1 : 0);
                }
                GPUSceneGPUInstanceRecord instance;
                std::copy_n(sourceInstance.worldMatrix, 16, instance.worldMatrix.begin());
                instance.identity[3] = sourceInstance.visible != 0 ? GPUSceneGPUInstanceVisible : 0;
                std::vector<MeshletLODRefinementBounds> bounds;
                if (!buildMeshletLodRefinementBounds(groups, ranges, refined, bounds, log)) { throw std::runtime_error(log); }
                for (uint32_t group = 0; group < groups.size(); ++group) {
                    if (manual == UINT32_MAX && (groups[group].flags & kMeshletLODTerminalGroup) == 0 &&
                        !meshletLodBoundsVisible(bounds[group], instance, view, {0, 1, 0}, float(kWidth) / kHeight, 10.f)) {
                        groups[group].error = 0;
                    }
                }
                const auto cut = selectStreamMeshletLodReference(groups, ranges, refined, drawable, instance, view, manual);
                if (!cut.valid) { throw std::runtime_error("Scene CPU cut is invalid: " + cut.reason); }
                std::vector<uint8_t> selected(refined.size(), 0);
                for (uint32_t cluster : cut.selectedClusters) { selected.at(cluster) = 1; }
                result.selectedCount += cut.selectedClusters.size();
                for (uint32_t local = 0; local < primitive.groupCount; ++local) {
                    uint32_t mask = 0;
                    for (uint32_t cluster = 0; cluster < ranges[local].clusterCount; ++cluster) {
                        if (selected[ranges[local].clusterOffset + cluster]) { mask |= 1u << cluster; }
                    }
                    if (mask == 0) { continue; }
                    const auto& source = asset.groups()[primitive.groupOffset + local];
                    result.groups.push_back({instanceIndex, sourceInstance.primitiveIndex, source.pageIndex, mask});
                    const std::string level = std::to_string(source.lodLevel);
                    result.levels[level] = result.levels.value(level, 0u) + 1u;
                }
            }
            return result;
        };
        const auto matchesCut = [](const DebugValue& header, const DebugValue& rows, const std::vector<ExpectedGroup>& cut) {
            if (header.at("overflowCount") != 0 || header.at("activeGroupCount") != cut.size() || rows.size() < cut.size()) {
                return false;
            }
            for (size_t index = 0; index < cut.size(); ++index) {
                const auto& row = rows.at(index);
                const auto& group = cut[index];
                if (row.at("instanceIndex") != group.instance || row.at("primitiveIndex") != group.primitive ||
                    row.at("pageIndex") != group.page || row.at("clusterSelectionMask") != group.mask) {
                    return false;
                }
            }
            return true;
        };

        try {
            render();
            const auto ordered = call("eval", {{"expression", "streaming.instances[0].orderedUploadPages"}}).at("value").get<uint32_t>();
            const auto confirmed = call("eval", {{"expression", "streaming.instances[0].terminalResidentPageCount"}}).at("value").get<uint32_t>();
            if (ordered == 0 || confirmed != 0) {
                return RHITestResult::fail("Initial page publication did not precede CPU upload completion");
            }
            auto* gpuScene = preview.subsystemHost()->get<GPUSceneSubsystem>();
            if (!gpuScene) { return RHITestResult::fail("Missing GPUScene"); }
            const bool independent = preview.subsystemHost()->device()->capabilities().independentComputeQueue;
            DebugValue report{{"asset", sourcePath.generic_string()}, {"pages", asset.pageCount()},
                {"groups", asset.groupCount()}, {"terminalGroups", asset.terminalGroups().size()},
                {"independentComputeQueue", independent}, {"cases", DebugValue::array()}};
            std::array<size_t, 2> finestCount{}, coarsestCount{};
            bool sawDistributedDemand = false, sawOrderedDemand = false;
            std::array<std::array<uint64_t, 4>, 2> finestGroupTests{}, coarsestGroupTests{};
            for (uint32_t test = 0; test < 8; ++test) {
                const bool ortho = test >= 4;
                const uint32_t configuration = test % 4;
                const uint32_t manual = configuration < 2 ? UINT32_MAX : configuration == 2 ? 0u : 31u;
                const float error = configuration == 0 ? .05f : configuration == 1 ? 16.f : 1.5f;
                const bool legacyReversedZ = (test % 2) != 0;
                graph.setNodeRuntimeProperty(node, "autoLod", manual == UINT32_MAX);
                graph.setNodeRuntimeProperty(node, "lodLevel", manual == UINT32_MAX ? 0u : manual);
                graph.setNodeRuntimeProperty(node, "lodPixelError", error);
                graph.setNodeRuntimeProperty(node, "lodBias", 0.f);
                graph.setNodeRuntimeProperty(node, "camera.projection", ortho ? "orthographic" : "perspective");
                graph.setNodeRuntimeProperty(node, "camera.reversedZ", legacyReversedZ);
                MeshletLODView view;
                view.eye = {-.0168404f, .110154f, .22f, .001f};
                view.forward = {0, 0, -1, ortho ? 1.f : 0.f};
                view.projection = {float(kHeight), std::tan(3.14159265358979323846f / 6.f), .24f, error};
                const auto fullTarget = referenceCut(view, manual, nullptr);
                if (fullTarget.groups.empty()) { return RHITestResult::fail("Fully resident Bunny cut is empty"); }
                std::vector<uint32_t> hardwareVisibility;
                std::vector<uint32_t> hardwareDepth;
                for (uint32_t producer = 0; producer < 4; ++producer) {
                    const bool hybrid = producer != 0;
                    graph.setNodeRuntimeProperty(node, "hybridRaster", hybrid);
                    graph.setNodeRuntimeProperty(node, "clusterPrebin", hybrid);
                    graph.setNodeRuntimeProperty(node, "asyncSoftwareRaster", producer >= 2);
                    graph.setNodeRuntimeProperty(node, "asyncLateRaster", producer == 3);
                    graph.setNodeRuntimeProperty(node, "softwareRasterMaxPixels", 8.f);
                    DebugValue header, pageTable, actual;
                    TraversalStats traversal;
                    uint32_t warmupFrames = 0;
                    bool settled = false;
                    for (uint32_t batch = 0; batch < 28; ++batch) {
                        for (uint32_t frame = 0; frame < 8; ++frame) { render(); }
                        const auto job = capture();
                        render();
                        warmupFrames += 9;
                        header = read(job, "streaming.VBuffer.activeHeader").at(0);
                        pageTable = read(job, "streaming.VBuffer.pageTable");
                        actual = read(job, "streaming.VBuffer.activeGroups");
                        if (matchesCut(header, actual, fullTarget.groups)) {
                            traversal = traversalStats(read(job, "streaming.VBuffer.lodState"));
                            settled = true;
                            break;
                        }
                    }
                    if (!settled) {
                        uint32_t actualClusters = 0;
                        const uint32_t count = std::min(header.at("activeGroupCount").get<uint32_t>(),
                            static_cast<uint32_t>(actual.size()));
                        for (uint32_t index = 0; index < count; ++index) {
                            actualClusters += std::popcount(actual.at(index).at("clusterSelectionMask").get<uint32_t>());
                        }
                        return RHITestResult::fail("Streaming did not converge to the fully resident target after " +
                            std::to_string(warmupFrames) + " frames in case " + std::to_string(test) +
                            ": expected " + std::to_string(fullTarget.selectedCount) + " clusters, got " + std::to_string(actualClusters));
                    }
                    const uint32_t activeCount = header.at("activeGroupCount");
                    const bool distributed = call("eval", {{"expression", "streaming.instances[0].distributedDemandActive"}}).at("value");
                    sawDistributedDemand |= distributed;
                    sawOrderedDemand |= !distributed;
                    if (header.at("overflowCount") != 0 || activeCount == 0 || activeCount > actual.size()) {
                        return RHITestResult::fail("Invalid stream active header in case " + std::to_string(test));
                    }
                    if (traversal.allActiveGroups < activeCount) {
                        return RHITestResult::fail("Stream BVH active list omitted emitted groups");
                    }

                    const auto reference = referenceCut(view, manual, &pageTable);
                    const auto& expected = reference.groups;
                    const size_t selectedCount = reference.selectedCount;
                    const auto& levels = reference.levels;
                    if (expected != fullTarget.groups) {
                        return RHITestResult::fail("GPU matched the full cut but residency-constrained CPU selection did not");
                    }
                    if (expected.size() != activeCount) {
                        return RHITestResult::fail("Stream CPU/GPU group count mismatch in case " + std::to_string(test) +
                            ": CPU " + std::to_string(expected.size()) + ", GPU " + std::to_string(activeCount));
                    }
                    for (uint32_t index = 0; index < activeCount; ++index) {
                        const auto& row = actual.at(index);
                        const auto& group = expected[index];
                        if (row.at("instanceIndex") != group.instance || row.at("primitiveIndex") != group.primitive ||
                            row.at("pageIndex") != group.page || row.at("clusterSelectionMask") != group.mask) {
                            return RHITestResult::fail("Stream CPU/GPU cluster mask mismatch in case " + std::to_string(test) +
                                " group " + std::to_string(index));
                        }
                    }

                    // Stream IDs retain sparse active-group slots; every pixel must refer
                    // to a selected cluster in this exact frame's active list.
                    constexpr uint32_t recordBase = 0;
                    const uint32_t clusterStride = header.at("maxActiveGroupClusters");
                    if (clusterStride == 0) { return RHITestResult::fail("Zero stream cluster slot stride"); }
                    size_t covered = 0;
                    for (uint32_t id : preview.pixels()) {
                        if (id == 0) { continue; }
                        const uint32_t record = (id >> kVisibilityTriangleBits) - 1u;
                        if (record < recordBase) { return RHITestResult::fail("Resident Bunny geometry leaked into stream visibility"); }
                        const uint32_t local = record - recordBase;
                        const uint32_t group = local / clusterStride;
                        const uint32_t cluster = local % clusterStride;
                        if (group >= activeCount || cluster >= 32 || (expected[group].mask & (1u << cluster)) == 0) {
                            return RHITestResult::fail("Stream visibility referenced a cluster outside the captured cut");
                        }
                        ++covered;
                    }
                    if (covered < 100) { return RHITestResult::fail("Stream LOD lost Bunny visibility coverage"); }
                    const uint32_t branches = preview.executionStats().asyncComputeBranches;
                    const uint32_t expectedBranches = independent && producer >= 2 ? producer - 1u : 0u;
                    if (branches != expectedBranches) {
                        return RHITestResult::fail("Stream-only raster queue policy selected the wrong async phases");
                    }
                    const auto visibility = preview.pixels();
                    size_t roundingTies = 0;
                    if (!hybrid) {
                        hardwareVisibility = visibility;
                        render("VBuffer.depth");
                        hardwareDepth = preview.pixels();
                    } else if (visibility != hardwareVisibility) {
                        render("VBuffer.depth");
                        const auto& depth = preview.pixels();
                        for (size_t pixel = 0; pixel < visibility.size(); ++pixel) {
                            if (visibility[pixel] == hardwareVisibility[pixel]) { continue; }
                            const uint32_t delta = std::max(depth[pixel], hardwareDepth[pixel]) -
                                std::min(depth[pixel], hardwareDepth[pixel]);
                            // Same qualified depth-tie rule as the resident hybrid regression:
                            // coverage and cluster identity stay exact; only triangle ties may differ.
                            if (visibility[pixel] == 0 || hardwareVisibility[pixel] == 0 ||
                                (visibility[pixel] >> kVisibilityTriangleBits) !=
                                    (hardwareVisibility[pixel] >> kVisibilityTriangleBits) || delta > 8) {
                                return RHITestResult::fail("Settled stream HW/async visibility mismatch in case " +
                                    std::to_string(test) + " pixel " + std::to_string(pixel) +
                                    " depth ULP " + std::to_string(delta));
                            }
                            ++roundingTies;
                        }
                    }
                    report["cases"].push_back({{"case", test}, {"orthographic", ortho}, {"legacyReversedZ", legacyReversedZ},
                        {"manualLevel", manual}, {"targetPixels", error}, {"hybrid", hybrid}, {"producer", producer},
                        {"activeGroups", activeCount}, {"selectedClusters", selectedCount},
                        {"bvhVisitedNodes", traversal.visitedBvhNodes},
                        {"bvhTestedGroups", traversal.testedGroups},
                        {"bvhAllActiveGroups", traversal.allActiveGroups}, {"groupsWithoutBvh", capacity},
                        {"fullResidentTargetClusters", fullTarget.selectedCount}, {"warmupFrames", warmupFrames},
                        {"triangleDepthTies", roundingTies},
                        {"coveredPixels", covered}, {"asyncBranches", branches}, {"groupLevels", levels}});
                    if (manual == 0) {
                        finestCount[ortho] = selectedCount;
                        finestGroupTests[ortho][producer] = traversal.testedGroups;
                    }
                    if (manual == 31) {
                        coarsestCount[ortho] = selectedCount;
                        coarsestGroupTests[ortho][producer] = traversal.testedGroups;
                    }
                    if (hybrid) {
                        render("VBuffer.color");
                        if (!saveRgba8Png(context.outputDirectory / ("StreamLODBunny-" + std::to_string(test) + ".png"),
                                reinterpret_cast<const uint8_t*>(preview.pixels().data()), kWidth, kHeight, log)) {
                            return RHITestResult::fail(log);
                        }
                    }
                }
                if (test == 7) {
                    // A bounded queue must fall back to complete ordered demand,
                    // rather than silently truncating task payloads or the cut.
                    auto limited = graph.findNode(node)->properties;
                    limited["maxTraversalWorkItems"] = 1u;
                    graph.setNodeProperties(node, std::move(limited));
                    bool settled = false;
                    for (uint32_t batch = 0; batch < 28 && !settled; ++batch) {
                        for (uint32_t frame = 0; frame < 8; ++frame) { render(); }
                        const auto job = capture();
                        render();
                        settled = matchesCut(read(job, "streaming.VBuffer.activeHeader").at(0),
                            read(job, "streaming.VBuffer.activeGroups"), fullTarget.groups);
                    }
                    const bool distributed = call("eval", {{"expression", "streaming.instances[0].distributedPageDemand"}}).at("value");
                    if (!settled || distributed) { return RHITestResult::fail("Demand queue budget failed to preserve the complete cut"); }
                    report["demandBudgetFallback"] = {{"capacity", 1}, {"sameCut", true}};
                }
                if (configuration == 0) {
                    graph.setNodeRuntimeProperty(node, "freezeCullingCamera", true);
                    render();
                    const auto frozenJob = capture();
                    render();
                    if (!matchesCut(read(frozenJob, "streaming.VBuffer.activeHeader").at(0),
                            read(frozenJob, "streaming.VBuffer.activeGroups"), fullTarget.groups)) {
                        return RHITestResult::fail("Freezing the camera changed the settled stream cut");
                    }
                    const auto frozenVisibility = preview.pixels();
                    graph.setNodeRuntimeProperty(node, "camera.eye", {.0231596f, .110154f, 3.2f});
                    graph.setNodeRuntimeProperty(node, "camera.center", {.0231596f, .110154f, -.00153695f});
                    graph.setNodeRuntimeProperty(node, "camera.orthoHeight", 4.f);
                    for (uint32_t frame = 0; frame < 3; ++frame) { render(); }
                    const auto movedJob = capture();
                    render();
                    if (!matchesCut(read(movedJob, "streaming.VBuffer.activeHeader").at(0),
                            read(movedJob, "streaming.VBuffer.activeGroups"), fullTarget.groups)) {
                        return RHITestResult::fail("Moving the render camera changed a frozen stream LOD cut");
                    }
                    if (preview.pixels() == frozenVisibility ||
                        std::none_of(preview.pixels().begin(), preview.pixels().end(), [](uint32_t id) { return id != 0; })) {
                        return RHITestResult::fail("Frozen stream cut did not render the moved camera");
                    }
                    report["frozenCamera"].push_back({{"orthographic", ortho}, {"clusters", fullTarget.selectedCount},
                        {"sameCut", true}, {"changedPixels", true}});
                    graph.setNodeRuntimeProperty(node, "freezeCullingCamera", false);
                    graph.setNodeRuntimeProperty(node, "camera.eye", {-.0168404f, .110154f, .22f});
                    graph.setNodeRuntimeProperty(node, "camera.center", {-.0168404f, .110154f, -.00153695f});
                    graph.setNodeRuntimeProperty(node, "camera.orthoHeight", .24f);
                    render();
                }
            }
            // Moving away after drawing geometry must clear the previous IDs and
            // depth even though no resident producer supplies the first raster.
            graph.setNodeRuntimeProperty(node, "camera.projection", "perspective");
            graph.setNodeRuntimeProperty(node, "camera.center", {-.0168404f, .110154f, 1.22f});
            for (bool legacyReversedZ : {false, true}) {
                graph.setNodeRuntimeProperty(node, "camera.reversedZ", legacyReversedZ);
                render();
                if (std::any_of(preview.pixels().begin(), preview.pixels().end(), [](uint32_t id) { return id != 0; })) {
                    return RHITestResult::fail("Stream-only raster retained visibility after looking away");
                }
                render("VBuffer.depth");
                const uint32_t clearDepth = std::bit_cast<uint32_t>(0.f);
                if (std::any_of(preview.pixels().begin(), preview.pixels().end(),
                        [clearDepth](uint32_t depth) { return depth != clearDepth; })) {
                    const auto [minimum, maximum] = std::minmax_element(preview.pixels().begin(), preview.pixels().end());
                    return RHITestResult::fail("Stream-only raster did not clear reversed-Z depth: legacyReversedZ=" +
                        std::to_string(legacyReversedZ) + ", expected=" + std::to_string(clearDepth) +
                        ", min=" + std::to_string(*minimum) + ", max=" + std::to_string(*maximum));
                }
            }
            for (uint32_t projection = 0; projection < 2; ++projection) {
                if (coarsestCount[projection] == 0 || coarsestCount[projection] >= finestCount[projection]) {
                    return RHITestResult::fail("Stream manual coarse LOD did not reduce the Bunny cluster count");
                }
                for (uint32_t producer = 0; producer < 4; ++producer) {
                    if (coarsestGroupTests[projection][producer] >= capacity ||
                        coarsestGroupTests[projection][producer] >= finestGroupTests[projection][producer]) {
                        return RHITestResult::fail("Stream BVH did not prune group tests for the coarse Bunny cut: coarse " +
                            std::to_string(coarsestGroupTests[projection][producer]) + ", fine " +
                            std::to_string(finestGroupTests[projection][producer]) + ", total " + std::to_string(capacity));
                    }
                }
            }
            if (!sawDistributedDemand || !sawOrderedDemand) { return RHITestResult::fail("Demand policy did not exercise both schedules"); }
            report["adaptiveDemand"] = {{"distributed", sawDistributedDemand}, {"ordered", sawOrderedDemand}};
            std::ofstream reportFile(context.outputDirectory / "StreamMeshletLODSceneReport.json");
            reportFile << report.dump(2);
            if (!reportFile) { return RHITestResult::fail("Could not write stream LOD report"); }
            return RHITestResult::pass("16 converged Bunny stream cuts match fully resident CPU targets and HW/async visibility");
        } catch (const std::exception& error) {
            return RHITestResult::fail(error.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(StreamMeshletLODSceneTest);

class StreamFrontierTailSceneParityTest final : public RHITest {
public:
    StreamFrontierTailSceneParityTest()
    {
        type = RHITestType::Rendering;
        name = "meshlet_lod_stream_frontier_tail_scene_parity";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using debug::DebugValue;
        constexpr uint32_t kWidth = 256;
        constexpr uint32_t kHeight = 256;

        struct SceneSpec {
            const char* id;
            const char* sourceRel;
            std::array<float, 3> eye;
            std::array<float, 3> center;
            float fovDegrees;
            float znear;
            float zfar;
            bool requirePreCookedIfLarge;
        };
        const std::array<SceneSpec, 3> scenes{{
            {"Sponza", "Asset/Sponza/glTF/Sponza.gltf", {-3.325359f, 9.545668f, -0.429330f}, {31.658249f, -17.904564f, -5.697884f}, 45.0f, 0.018548f, 1854.789185f, false},
            {"ABeautifulGame", "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf", {0.0f, 0.42f, 1.15f}, {0.0f, 0.075f, 0.0f}, 45.0f, 0.001f, 10000.0f, true},
            {"StandfordBunny", "Asset/StandfordBunny/scene.gltf", {-0.0168404f, 0.110154f, 0.22f}, {-0.0168404f, 0.110154f, -0.00153695f}, 60.0f, 0.001f, 10.0f, false},
        }};

        DebugValue report = {{"width", kWidth}, {"height", kHeight}, {"scenes", DebugValue::object()}};
        uint32_t verifiedScenes = 0;

        try {
            for (const auto& spec : scenes) {
                const auto sourcePath = std::filesystem::path(PROJECT_SOURCE_DIR) / spec.sourceRel;
                if (!std::filesystem::exists(sourcePath)) { continue; }
                const auto preCooked = std::filesystem::path(sourcePath.string() + ".meshstream.bin");
                std::filesystem::path assetPath = preCooked;
                std::string log;
                if (!std::filesystem::exists(assetPath)) {
                    if (spec.requirePreCookedIfLarge) { continue; }
                    assetPath = std::filesystem::absolute(context.outputDirectory / (std::string(spec.id) + ".meshstream.bin"));
                    if (!scene::buildMeshletStreamAssetOffline({.sourcePath = sourcePath, .outputPath = assetPath}, log)) {
                        return RHITestResult::fail(std::string(spec.id) + " streamasset build: " + log);
                    }
                }
                scene::MeshletStreamAsset asset;
                if (!asset.open(assetPath, log)) { return RHITestResult::fail(std::string(spec.id) + ": " + log); }

                RenderDebugRuntime debug;
                RenderGraphPreviewRenderer preview;
                const auto initialized = metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false);
                if (hasError(initialized, Error::Unsupported)) { return RHITestResult::skip("Requires mesh shaders"); }
                if (!initialized) { return RHITestResult::fail(preview.lastLog()); }
                preview.setDebugObserver(&debug);

                const auto call = [&](const char* method, DebugValue params) {
                    auto response = debug.core().dispatch({{"id", "frontier-tail-scene"}, {"method", method}, {"params", params}});
                    if (response.value("status", "") != "ok") { throw std::runtime_error(response.dump()); }
                    return response.at("result");
                };
                const auto readRows = [&](const std::string& job, const std::string& id) {
                    auto rows = DebugValue::array();
                    uint64_t total = 0;
                    do {
                        auto page = call("eval", {{"job", job}, {"expression", "buffers[\"" + id + "\"]"},
                            {"offset", rows.size()}, {"count", 4096}}).at("value");
                        total = page.at("total");
                        for (auto& row : page.at("items")) { rows.push_back(std::move(row)); }
                    } while (rows.size() < total);
                    return rows;
                };

                uint32_t capacity = 0;
                uint32_t lodStateWordCount = asset.instanceCount() * 4u;
                for (const auto& inst : asset.instances()) {
                    const uint32_t g = asset.primitives()[inst.primitiveIndex].groupCount;
                    capacity += g;
                    lodStateWordCount += 4u + 3u * g;
                }
                const uint32_t pageBudget = std::max(asset.pageCount() + 16u, 64u);
                const uint64_t byteBudget = 512ull << 20;

                RenderGraph graph;
                graph.addNode("VisibilityBufferPass", "VBuffer", {
                    {"path", sourcePath.generic_string()},
                    {"streamAssetPath", assetPath.generic_string()},
                    {"initialLoad", true},
                    {"maxResidentBytes", byteBudget},
                    {"maxResidentPages", pageBudget},
                    {"maxLockedFallbackPages", pageBudget},
                    {"maxPageUploadsPerFrame", pageBudget},
                    {"maxUploadBytesPerFrame", uint64_t{0}},
                    {"maxActiveGroups", std::max(capacity, 64u)},
                    {"pageLoadConcurrency", 0},
                    {"maxGpuPageRequests", std::max(asset.pageCount() * 2u, 256u)},
                    {"maxGpuPageUnloadRequests", std::max(asset.pageCount() * 2u, 256u)},
                    {"maxTraversalWorkers", 1024},
                    {"maxTraversalWorkItems", std::max(capacity * 4u, 8192u)},
                    {"distributedDemandMinGroups", 1},
                    {"autoLod", true},
                    {"lodPixelError", 1.5f},
                    {"lodBias", 0.0f},
                    {"benchmarkFrontierTailStats", true},
                    {"benchmarkPersistentFrontierQueue", false},
                    {"visualization", "triangle"},
                    {"dlssJitter", false},
                    {"camera", {
                        {"eye", {spec.eye[0], spec.eye[1], spec.eye[2]}},
                        {"center", {spec.center[0], spec.center[1], spec.center[2]}},
                        {"up", {0.0f, 1.0f, 0.0f}},
                        {"fovDegrees", spec.fovDegrees},
                        {"znear", spec.znear},
                        {"zfar", spec.zfar},
                        {"projection", "perspective"},
                    }},
                });
                graph.markOutput("VBuffer.visibility");
                graph.markOutput("VBuffer.depth");
                graph.markOutput("VBuffer.color");
                const auto node = graph.findNode("VBuffer")->id;
                RenderView renderView;
                renderView.setRenderResolution(kWidth, kHeight);
                if (!renderView.setCameraProperties(graph.findNode(node)->properties.at("camera"))) {
                    return RHITestResult::fail(std::string(spec.id) + ": invalid camera");
                }
                preview.bindRenderView(&renderView);

                const auto renderOut = [&](const char* output) {
                    const auto res = preview.render(graph, kWidth, kHeight, output);
                    debug.poll();
                    if (!res) { throw std::runtime_error(std::string(spec.id) + " render(" + output + "): " + preview.lastLog()); }
                    return preview.pixels();
                };
                const auto captureAll = [&]() {
                    return call("capture.batch", {
                        {"pass", "VBuffer"},
                        {"checkpoint", "AfterTraversal"},
                        {"resources", {
                            {{"id", "streaming.VBuffer.activeHeader"}, {"count", 1}},
                            {{"id", "streaming.VBuffer.lodState"}, {"count", lodStateWordCount}},
                            {{"id", "streaming.VBuffer.activeGroups"}, {"count", std::max(capacity, 1u)}},
                        }},
                    }).at("job").get<std::string>();
                };

                // Settle streaming residency until the active cut is stable and non-empty.
                uint32_t prevActive = 0;
                bool settled = false;
                for (uint32_t step = 0; step < 24; ++step) {
                    for (uint32_t f = 0; f < 4; ++f) { (void)renderOut("VBuffer.visibility"); }
                    const auto job = captureAll();
                    (void)renderOut("VBuffer.visibility");
                    const uint32_t active = readRows(job, "streaming.VBuffer.activeHeader").at(0).at("activeGroupCount").get<uint32_t>();
                    const auto stats = call("eval", {{"expression", "streaming.instances[0].stats"}}).at("value");
                    const uint32_t pending = stats.at("pendingPageCount").get<uint32_t>() +
                        stats.at("queuedUploadCount").get<uint32_t>() +
                        stats.at("pendingPageLoadCount").get<uint32_t>() +
                        stats.at("activePageLoadCount").get<uint32_t>() +
                        stats.at("pendingPatchCount").get<uint32_t>() +
                        stats.at("frameGpuRequestCount").get<uint32_t>();
                    if (active > 0 && pending == 0 && active == prevActive) {
                        settled = true;
                        break;
                    }
                    prevActive = active;
                }
                if (!settled) {
                    return RHITestResult::fail(std::string(spec.id) + ": failed to settle residency");
                }

                struct SceneCapture {
                    std::vector<uint32_t> visibility;
                    std::vector<uint32_t> depth;
                    std::vector<uint32_t> color;
                    DebugValue activeHeader;
                    DebugValue activeGroups;
                    DebugValue lodState;
                    bool distributedActive = false;
                };
                const auto captureArm = [&](bool persistentQueue) -> SceneCapture {
                    graph.setNodeRuntimeProperty(node, "benchmarkPersistentFrontierQueue", persistentQueue);
                    // One warm frame on the selected schedule, then exact capture.
                    (void)renderOut("VBuffer.visibility");
                    SceneCapture cap;
                    const auto job = captureAll();
                    cap.visibility = renderOut("VBuffer.visibility");
                    cap.activeHeader = readRows(job, "streaming.VBuffer.activeHeader").at(0);
                    cap.activeGroups = readRows(job, "streaming.VBuffer.activeGroups");
                    cap.lodState = readRows(job, "streaming.VBuffer.lodState");
                    cap.distributedActive = call("eval", {{"expression", "streaming.instances[0].distributedDemandActive"}}).at("value").get<bool>();
                    cap.depth = renderOut("VBuffer.depth");
                    cap.color = renderOut("VBuffer.color");
                    return cap;
                };

                const SceneCapture armA = captureArm(false);
                const SceneCapture armB = captureArm(true);

                if (!armA.distributedActive || !armB.distributedActive) {
                    return RHITestResult::fail(std::string(spec.id) + ": distributed demand did not activate");
                }
                const uint32_t activeCountA = armA.activeHeader.at("activeGroupCount").get<uint32_t>();
                const uint32_t activeCountB = armB.activeHeader.at("activeGroupCount").get<uint32_t>();
                if (activeCountA == 0 || activeCountA != activeCountB ||
                    armA.activeHeader.at("overflowCount").get<uint32_t>() != 0 ||
                    armB.activeHeader.at("overflowCount").get<uint32_t>() != 0) {
                    return RHITestResult::fail(std::string(spec.id) + ": activeHeader mismatch (A=" +
                        std::to_string(activeCountA) + ", B=" + std::to_string(activeCountB) + ")");
                }
                for (uint32_t idx = 0; idx < activeCountA; ++idx) {
                    const auto& rowA = armA.activeGroups.at(idx);
                    const auto& rowB = armB.activeGroups.at(idx);
                    if (rowA.at("instanceIndex") != rowB.at("instanceIndex") ||
                        rowA.at("primitiveIndex") != rowB.at("primitiveIndex") ||
                        rowA.at("pageIndex") != rowB.at("pageIndex") ||
                        rowA.at("clusterSelectionMask") != rowB.at("clusterSelectionMask")) {
                        return RHITestResult::fail(std::string(spec.id) + ": ordered activeGroups diverged at slot " + std::to_string(idx));
                    }
                }
                if (armA.visibility != armB.visibility) {
                    return RHITestResult::fail(std::string(spec.id) + ": VBuffer.visibility byte parity mismatch");
                }
                if (armA.depth != armB.depth) {
                    return RHITestResult::fail(std::string(spec.id) + ": VBuffer.depth byte parity mismatch");
                }
                if (armA.color != armB.color) {
                    return RHITestResult::fail(std::string(spec.id) + ": VBuffer.color byte parity mismatch");
                }
                if (armA.lodState != armB.lodState) {
                    return RHITestResult::fail(std::string(spec.id) + ": lodState parity mismatch");
                }
                size_t coveredPixels = 0;
                for (uint32_t id : armA.visibility) { if (id != 0) { ++coveredPixels; } }
                if (coveredPixels < 100) {
                    return RHITestResult::fail(std::string(spec.id) + ": insufficient covered pixels (" + std::to_string(coveredPixels) + ")");
                }

                // Extract per-instance AC1 frontier distributions and active state memory utilization.
                std::vector<uint32_t> visitedVec, testedVec, activeVec, emittedVec;
                visitedVec.reserve(asset.instanceCount());
                testedVec.reserve(asset.instanceCount());
                activeVec.reserve(asset.instanceCount());
                emittedVec.reserve(asset.instanceCount());
                uint32_t base = asset.instanceCount() * 4u;
                uint64_t sumActive = 0, sumTested = 0, sumVisited = 0;
                uint32_t nonEmptyActiveInsts = 0;
                for (uint32_t i = 0; i < asset.instanceCount(); ++i) {
                    const uint32_t g = asset.primitives()[asset.instances()[i].primitiveIndex].groupCount;
                    const uint32_t sparseOff = base + g * 2u;
                    const uint32_t emitted = armA.lodState.at(i * 4u).get<uint32_t>();
                    const uint32_t active = armA.lodState.at(sparseOff).get<uint32_t>();
                    const uint32_t visited = armA.lodState.at(sparseOff + 1u).get<uint32_t>();
                    const uint32_t tested = armA.lodState.at(sparseOff + 2u).get<uint32_t>();
                    emittedVec.push_back(emitted);
                    activeVec.push_back(active);
                    visitedVec.push_back(visited);
                    testedVec.push_back(tested);
                    sumActive += active; sumTested += tested; sumVisited += visited;
                    if (active != 0u) { ++nonEmptyActiveInsts; }
                    base += 4u + 3u * g;
                }
                const auto distOf = [](std::vector<uint32_t> v) {
                    std::sort(v.begin(), v.end());
                    const size_t n = v.size();
                    const uint64_t total = std::accumulate(v.begin(), v.end(), uint64_t{0});
                    auto q = [&](double p) { return n == 0 ? 0u : v[std::min(n - 1, static_cast<size_t>(p * double(n - 1)))]; };
                    std::vector<uint32_t> nz;
                    for (uint32_t x : v) { if (x != 0u) { nz.push_back(x); } }
                    const uint32_t nzP50 = nz.empty() ? 0u : nz[nz.size() / 2];
                    const size_t top1 = std::max<size_t>(1, n / 100);
                    const size_t top5 = std::max<size_t>(1, n / 20);
                    uint64_t s1 = 0, s5 = 0;
                    for (size_t i = n - top1; i < n; ++i) { s1 += v[i]; }
                    for (size_t i = n - top5; i < n; ++i) { s5 += v[i]; }
                    const uint32_t mx = n == 0 ? 0u : v.back();
                    return DebugValue{
                        {"total", total}, {"p50", q(0.50)}, {"nonzero_p50", nzP50},
                        {"p90", q(0.90)}, {"p95", q(0.95)}, {"p99", q(0.99)}, {"max", mx},
                        {"max_to_nonzero_p50", nzP50 > 0 ? double(mx) / double(nzP50) : 0.0},
                        {"top1_pct_share", total > 0 ? double(s1) / double(total) : 0.0},
                        {"top5_pct_share", total > 0 ? double(s5) / double(total) : 0.0},
                    };
                };
                const uint64_t allocBytes = uint64_t(lodStateWordCount) * sizeof(uint32_t);
                const uint64_t actualActiveBytes = uint64_t(nonEmptyActiveInsts) * 32ull + sumActive * 12ull;
                const DebugValue testedDist = distOf(testedVec);
                report["scenes"][spec.id] = {
                    {"instances", asset.instanceCount()},
                    {"primitives", asset.primitiveCount()},
                    {"total_instance_groups", capacity},
                    {"emitted_groups", activeCountA},
                    {"covered_pixels", coveredPixels},
                    {"parity", {
                        {"visibility_byte_identical", true},
                        {"depth_byte_identical", true},
                        {"color_byte_identical", true},
                        {"ordered_active_groups_identical", true},
                        {"lod_state_identical", true},
                    }},
                    {"memory", {
                        {"allocated_lod_state_bytes", allocBytes},
                        {"actual_active_state_bytes", actualActiveBytes},
                        {"active_state_utilization", allocBytes > 0 ? double(actualActiveBytes) / double(allocBytes) : 0.0},
                    }},
                    {"distributions", {
                        {"visited_nodes", distOf(visitedVec)},
                        {"tested_groups", testedDist},
                        {"active_groups", distOf(activeVec)},
                        {"emitted_groups", distOf(emittedVec)},
                    }},
                };
                std::cout << std::fixed << std::setprecision(2)
                    << "[StreamFrontierTailScene] scene=" << spec.id
                    << " insts=" << asset.instanceCount()
                    << " totalGroups=" << capacity
                    << " activeGroups=" << sumActive
                    << " emitted=" << activeCountA
                    << " testedTotal=" << sumTested
                    << " visitedTotal=" << sumVisited
                    << " testedMax=" << testedDist["max"].get<uint32_t>()
                    << " testedNzP50=" << testedDist["nonzero_p50"].get<uint32_t>()
                    << " top1Pct=" << (testedDist["top1_pct_share"].get<double>() * 100.0) << "%"
                    << " lodStateAllocB=" << allocBytes
                    << " activeStateUtil=" << (allocBytes > 0 ? 100.0 * double(actualActiveBytes) / double(allocBytes) : 0.0) << "%"
                    << " byteExactParity=true"
                    << std::endl;
                ++verifiedScenes;
            }
            if (verifiedScenes == 0) {
                return RHITestResult::fail("No local streamed scenes were available for frontier tail parity");
            }
            std::filesystem::create_directories(context.outputDirectory);
            std::ofstream reportFile(context.outputDirectory / "StreamFrontierTailScenes.json");
            reportFile << report.dump(2);
            if (!reportFile) { return RHITestResult::fail("Failed to write StreamFrontierTailScenes.json"); }
            return RHITestResult::pass(std::to_string(verifiedScenes) +
                " real streamed scenes verified 0-byte visibility/depth/color/ordered-activeGroups parity and exported AC1 frontier tail stats");
        } catch (const std::exception& error) {
            return RHITestResult::fail(error.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(StreamFrontierTailSceneParityTest);

} // namespace
} // namespace metallic::tests
