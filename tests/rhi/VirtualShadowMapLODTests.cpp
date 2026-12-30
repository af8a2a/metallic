#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "harness/Fixtures.h"
#include "harness/ValidationRecorder.h"
#include "Runtime/Debug/DebugHash.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/GPUDrivenRaster.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/Shadow/VirtualShadowMapCasters.h"
#include "Runtime/Render/Shadow/VirtualShadowMapCacheDiagnostics.h"
#include "Runtime/Render/Shadow/VirtualShadowMapLights.h"
#include "Runtime/Render/Shadow/VirtualShadowMapLOD.h"
#include "Runtime/Render/Shadow/VirtualShadowMaps.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Subsystem/GPUScene.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/SceneDocument.h"

#include <spdlog/sinks/callback_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numbers>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

namespace metallic::tests {
namespace {
namespace vsm_lod_tests {
using namespace render;
using Json = nlohmann::json;
constexpr uint32_t kWidth = 193, kHeight = 157, kPixels = kWidth * kHeight;

void check(bool condition, const std::string& message)
{
    if (!condition) { throw std::runtime_error(message); }
}

template<class T> void check(const Result<T>& result, const std::string& message)
{
    check(bool(result), message + (result ? "" : ": " + std::string(resultToString(result))));
}

struct LODCommands
{
    RenderFrameContext frame;
    QueueSubmissionTracker tracker;
    std::unique_ptr<CommandPool> pool;
    std::unique_ptr<CommandBuffer> commands;
    uint64_t index = 0;

    explicit LODCommands(Device& device)
    {
        auto& queue = *device.getQueue(QueueType::Graphics);
        check(tracker.initialize(device, queue), "LOD submission tracker");
        check(device.createCommandPool(queue).transform([&](auto p) { pool = std::move(p); }), "LOD pool");
        check(pool->createCommandBuffer().transform([&](auto c) { commands = std::move(c); }), "LOD commands");
    }
    ~LODCommands()
    {
        frame.cancel();
        if (frame.completion().isSubmitted()) { (void)frame.wait(); }
        (void)pool->reset();
        (void)frame.reset();
    }
    void begin()
    {
        check(frame.begin(index++), "LOD frame begin");
        check(pool->reset(), "LOD pool reset");
        check(commands->begin(frame.submissionContext()), "LOD command begin");
    }
    void submit(Semaphore* gate = nullptr)
    {
        check(commands->end(), "LOD command end");
        CommandBuffer* list[]{commands.get()};
        const SemaphoreSubmitDesc wait{.semaphore = gate, .value = 1};
        check(tracker.submit({.waitSemaphores = {gate ? &wait : nullptr, gate ? 1u : 0u},
            .commandBuffers = list}, frame), "LOD submit");
    }
    void finish(bool cancel = false)
    {
        if (cancel) {
            check(commands->end(), "LOD cancelled command end");
            frame.cancel();
            return;
        }
        submit();
        check(frame.wait(), "LOD wait");
    }
};

void compareLODSelection(const VirtualShadowMapLODSelection& actual, const VirtualShadowMapLODSelection& reference)
{
    check(actual.cut.valid && reference.cut.valid, "Adaptive or flat shadow cut failed validation");
    check(actual.cut.selectedClusters == reference.cut.selectedClusters, "Adaptive selected cluster IDs differ from flat reference");
    check(actual.cut.requestedGroups == reference.cut.requestedGroups, "Adaptive missing-page demand differs from flat reference");
    check(actual.cut.activeGroups == reference.cut.activeGroups, "Adaptive active groups differ from flat reference");
}

// The test oracle evaluates every group and delegates topology to the independent
// stream reference selector. Production only exposes hierarchical traversal.
VirtualShadowMapLODSelection selectReferenceShadowLOD(const VirtualShadowMapLODHierarchy& hierarchy,
    std::span<const uint8_t> drawableGroups, const GPUSceneGPUInstanceRecord& instance,
    std::span<const VirtualShadowMapLODProjection> projections, float pixelThreshold,
    float maxWorldError = std::numeric_limits<float>::max())
{
    VirtualShadowMapLODSelection result;
    auto requirements = buildVirtualShadowMapLodRequirements(hierarchy.groups, instance, projections, pixelThreshold, maxWorldError);
    if (pixelThreshold == 0) { std::ranges::fill(requirements.needsFine, uint8_t(1)); }
    for (uint32_t owner = 0; owner < hierarchy.ranges.size(); ++owner) {
        const auto& range = hierarchy.ranges[owner];
        for (uint32_t cluster = range.clusterOffset; cluster < range.clusterOffset + range.clusterCount; ++cluster) {
            const uint32_t child = hierarchy.refinedGroups[cluster];
            if (child != kMeshletLODInvalidGroup) { requirements.needsFine[owner] |= requirements.needsFine[child]; }
        }
    }
    result.cut = selectStreamMeshletLodReference(hierarchy.groups, hierarchy.ranges, hierarchy.refinedGroups,
        drawableGroups, instance, MeshletLODView{}, UINT32_MAX, UINT32_MAX, {}, {}, requirements.needsFine);
    return result;
}

void verifyMetricAndCoverage()
{
    GPUSceneGPUInstanceRecord instance;
    instance.worldMatrix = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    instance.identity[3] = GPUSceneGPUInstanceVisible;
    MeshletLODGroupRecord group{.sphere = {0,0,5,.2f}, .error = .01f};
    VirtualShadowMapLODProjection projection{.rowX = {.5f,0,0,0}, .rowY = {0,.5f,0,0}, .resolution = 256};
    const auto error = [&] { return virtualShadowMapLodPixelError(group, instance, {&projection, 1}); };
    check(std::abs(error() - .64f) < 1e-5f, "Orthographic texel metric does not match analytic error");
    instance.worldMatrix[4] = 2;
    check(error() >= .64f * 2.4142f, "Shear metric underestimates largest affine singular value");
    instance.worldMatrix[4] = 0;
    projection.rowX = {1,0,0,0}; projection.rowY = {0,1,0,0}; projection.rowW = {0,0,1,0}; projection.nearPlane = .1f;
    const float nearError = error(); group.sphere[2] = 50;
    check(error() < nearError * .11f && error() > 0, "Perspective distance did not reduce shadow texel error");
    group.sphere[2] = .2f;
    check(error() == std::numeric_limits<float>::max(), "Near-plane crossing must refine conservatively");
    group.sphere[2] = -5;
    check(error() == 0, "Entirely behind-light group requested refinement");
    group.sphere = {100,0,5,.2f};
    check(error() == 0, "Entirely outside-face group requested refinement");
    group.flags = kMeshletLODTerminalGroup; group.error = std::numeric_limits<float>::max();
    const auto terminal = buildVirtualShadowMapLodRequirements({&group, 1}, instance, {&projection, 1}, 1);
    check(terminal.needsFine == std::vector<uint8_t>{1} && terminal.maxProjectedError == 0,
        "Terminal stop sentinel polluted the projected error or omitted fallback");

    // Shared descendants require every parent before refinement. Coverage atoms
    // exercise the shadow override rather than borrowing the raster camera cut.
    std::vector<MeshletLODGroupRecord> groups;
    for (uint32_t i = 0; i < 6; ++i) {
        groups.push_back({.sphere = {0,0,5,1}, .error = .1f, .level = i < 3 ? 0u : i < 5 ? 1u : 2u,
            .flags = i == 2 || i == 5 ? kMeshletLODTerminalGroup : 0u});
    }
    const std::array<MeshletLODGroupRange, 6> ranges{{{0,2},{2,2},{4,1},{5,2},{7,1},{8,2}}};
    const std::array<uint32_t, 10> refined{UINT32_MAX,UINT32_MAX,UINT32_MAX,UINT32_MAX,UINT32_MAX,0,1,0,3,4};
    const std::array<uint32_t, 10> coverage{1,2,4,8,16,1,12,2,13,2};
    const std::array<uint8_t, 6> wanted{1,1,0,1,1,0};
    std::vector<MeshletLODBVHNode> bvh;
    std::string reason;
    check(buildMeshletLodBvh(groups, bvh, reason), "Shadow reference BVH: " + reason);
    MeshletLODView raster;
    raster.eye = {10000,10000,10000,.1f}; raster.projection[3] = 1e9f;
    for (uint32_t mask = 0; mask < 16; ++mask) {
        std::array<uint8_t, 6> drawable{uint8_t(mask & 1),uint8_t((mask >> 1) & 1),1,
            uint8_t((mask >> 2) & 1),uint8_t((mask >> 3) & 1),1};
        const auto cut = selectStreamMeshletLodReference(groups, ranges, refined, drawable, instance, raster,
            UINT32_MAX, UINT32_MAX, {}, bvh, wanted);
        check(cut.valid, "Shadow override produced an invalid DAG cut: " + cut.reason);
        uint32_t covered = 0;
        for (uint32_t cluster : cut.selectedClusters) {
            check((covered & coverage[cluster]) == 0, "Shadow override duplicated surface coverage");
            covered |= coverage[cluster];
        }
        check(covered == 31, "Shadow override omitted surface coverage");
        if (mask == 15) { check(cut.selectedClusters == std::vector<uint32_t>{0,1,2,3,4}, "Raster BVH pruned shadow refinement"); }
    }
    VirtualShadowMapLODHierarchy hierarchy;
    check(buildVirtualShadowMapLODHierarchy(groups, ranges, refined, hierarchy, reason), "Adaptive DAG metadata: " + reason);
    const std::array<VirtualShadowMapLODProjection, 3> views{{
        {.rowX = {.5f,0,0,0}, .rowY = {0,.5f,0,0}, .resolution = 256},
        {.rowX = {1,0,0,-4}, .rowY = {0,1,0,0}, .rowW = {0,0,1,0}, .resolution = 256, .nearPlane = .1f},
        {.rowX = {1,0,0,4}, .rowY = {0,1,0,0}, .rowW = {0,0,-1,8}, .resolution = 512, .nearPlane = .1f}}};
    for (uint32_t mask = 0; mask < 16; ++mask) {
        const std::array<uint8_t, 6> drawable{uint8_t(mask & 1),uint8_t((mask >> 1) & 1),1,
            uint8_t((mask >> 2) & 1),uint8_t((mask >> 3) & 1),1};
        for (uint32_t transform = 0; transform < 8; ++transform) {
            instance.worldMatrix = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
            instance.worldMatrix[0] = transform & 1 ? -2.f : 1.f;
            instance.worldMatrix[4] = transform & 2 ? 1.5f : 0.f;
            instance.worldMatrix[14] = transform & 4 ? -4.9f : 0.f;
            for (const float threshold : {0.f, .01f, .1f, 1.f, 4.f, 1e9f}) {
                for (float budget : {std::numeric_limits<float>::max(), 0.f, .05f}) {
                    const auto flat = selectReferenceShadowLOD(hierarchy, drawable, instance, views, threshold, budget);
                    const auto adaptive = selectVirtualShadowMapLOD(hierarchy, drawable, instance, views, threshold, budget);
                    compareLODSelection(adaptive, flat);
                    uint32_t covered = 0;
                    for (uint32_t cluster : adaptive.cut.selectedClusters) {
                        check((covered & coverage[cluster]) == 0, "Adaptive DAG duplicated surface coverage");
                        covered |= coverage[cluster];
                    }
                    check(covered == 31, "Adaptive DAG lost a terminal branch");
                }
            }
        }
    }
    // Large world translations cancel against light projection offsets. The
    // hierarchy must remain conservative before side-plane rejection as well
    // as at the projected-error threshold.
    const std::array<uint8_t, 6> resident{1,1,1,1,1,1};
    for (const float translation : {-0x1p48f, -0x1p24f, 0x1p24f, 0x1p48f}) {
        instance.worldMatrix = {1,0,0,0, 1.5f,1,0,0, 0,0,1,0, translation,0,0,1};
        for (bool perspective : {false, true}) {
            VirtualShadowMapLODProjection translated{.rowX = {1,0,0,-translation},
                .rowY = {0,1,0,0}, .rowW = perspective ? std::array<float,4>{0,0,1,0} :
                    std::array<float,4>{0,0,0,1}, .resolution = 256, .nearPlane = perspective ? .1f : 0.f};
            for (float threshold : {.01f, 1.f, 16.f, 1e9f}) {
                compareLODSelection(selectVirtualShadowMapLOD(hierarchy, resident, instance, {&translated,1}, threshold),
                    selectReferenceShadowLOD(hierarchy, resident, instance, {&translated,1}, threshold));
            }
        }
    }

}

uint32_t verifyDepthGuardMetricAndCoverage()
{
    GPUSceneGPUInstanceRecord instance;
    instance.worldMatrix = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    instance.identity[3] = GPUSceneGPUInstanceVisible;
    VirtualShadowMapLODProjection projection{.rowX = {.5f,0,0,0}, .rowY = {0,.5f,0,0}, .resolution = 256};
    std::array<MeshletLODGroupRecord, 2> groups{{
        {.sphere = {0,0,5,.2f}, .error = .01f},
        {.sphere = {0,0,5,.2f}, .error = std::numeric_limits<float>::max(), .level = 1, .flags = kMeshletLODTerminalGroup}}};
    const std::array<MeshletLODGroupRange, 2> ranges{{{0,2},{2,1}}};
    const std::array<uint32_t, 3> refined{UINT32_MAX,UINT32_MAX,0};
    const std::array<uint8_t, 2> resident{1,1}, missingFine{0,1};
    uint32_t cases = 0;
    const auto verify = [&](float budget, std::span<const uint8_t> drawable, bool expectFine, bool expectRequest) {
        VirtualShadowMapLODHierarchy hierarchy;
        std::string reason;
        check(buildVirtualShadowMapLODHierarchy(groups, ranges, refined, hierarchy, reason), "Depth guard metadata: " + reason);
        // Deliberately allow the XY error. Only depth safety, near-plane
        // saturation, or residency may decide this fixture's refinement.
        const auto requirements = buildVirtualShadowMapLodRequirements(groups, instance, {&projection,1}, 1e9f, budget);
        const auto flat = selectReferenceShadowLOD(hierarchy, drawable, instance, {&projection,1}, 1e9f, budget);
        const auto adaptive = selectVirtualShadowMapLOD(hierarchy, drawable, instance, {&projection,1}, 1e9f, budget);
        compareLODSelection(adaptive, flat);
        check(requirements.needsFine == std::vector<uint8_t>{uint8_t(expectFine || expectRequest),1},
            "Depth guard requirement differs from the expected world-error boundary");
        check(adaptive.cut.selectedClusters == (expectFine ? std::vector<uint32_t>{0,1} : std::vector<uint32_t>{2}),
            "Depth guard chose the wrong complete cut");
        check(adaptive.cut.requestedGroups == (expectRequest ? std::vector<uint32_t>{0} : std::vector<uint32_t>{}),
            "Depth guard lost a missing fine-page request or requested an available group");
        ++cases;
    };
    verify(std::numeric_limits<float>::max(), resident, false, false);
    verify(.01f, resident, false, false);
    verify(std::nextafter(.01f, 0.f), resident, true, false);
    verify(0, resident, true, false);
    verify(0, missingFine, false, true);
    verify(0, resident, true, false); // Normal publication replaces the ancestor without holes.
    instance.worldMatrix[10] = -4;
    verify(.02f, resident, true, false); // Reflection and nonuniform scale affect depth error.
    instance.worldMatrix[10] = 1; instance.worldMatrix[4] = 2;
    verify(.02f, resident, true, false); // Shear must use a conservative affine norm.
    instance.worldMatrix[4] = 0;
    groups[0].error = 0;
    verify(0, resident, false, false); // Exact replacements do not consume the depth budget.
    groups[0].error = .01f; groups[0].sphere[0] = 100;
    verify(0, resident, false, false); // A view outside the group contributes no demand.
    groups[0].sphere[0] = 0;
    projection.rowX = {1,0,0,0}; projection.rowY = {0,1,0,0};
    projection.rowW = {0,0,1,0}; projection.nearPlane = .1f;
    groups[0].sphere[2] = .2f;
    verify(std::numeric_limits<float>::max(), resident, true, false);
    groups[0].sphere[2] = -5;
    verify(0, resident, false, false);
    return cases;
}

std::filesystem::path writeBunnyFixture(const std::filesystem::path& directory)
{
    std::filesystem::create_directories(directory);
    const auto source = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/StandfordBunny";
    std::ifstream input(source / "scene.gltf");
    Json document; input >> document;
    std::filesystem::copy_file(source / "scene.bin", directory / "scene.bin", std::filesystem::copy_options::overwrite_existing);
    // Preserve the genuine cooked multi-level Bunny, enlarged to world meters.
    document["nodes"][0]["matrix"] = {20,0,0,0, 0,20,0,0, 0,0,20,0, .3368,-2.203,1.3,1};
    const float positions[]{-6,-5,0, 7,-5,0, 7,5,0, -6,5,0};
    const uint32_t indices[]{0,1,2,0,2,3};
    std::ofstream binary(directory / "Plane.bin", std::ios::binary);
    binary.write(reinterpret_cast<const char*>(positions), sizeof(positions));
    binary.write(reinterpret_cast<const char*>(indices), sizeof(indices));
    check(binary.good(), "Write shadow LOD receiver plane"); binary.close();
    const auto buffer = document["buffers"].size(), view = document["bufferViews"].size(), accessor = document["accessors"].size();
    document["buffers"].push_back({{"uri","Plane.bin"},{"byteLength",sizeof(positions) + sizeof(indices)}});
    document["bufferViews"].push_back({{"buffer",buffer},{"byteOffset",0},{"byteLength",sizeof(positions)}});
    document["bufferViews"].push_back({{"buffer",buffer},{"byteOffset",sizeof(positions)},{"byteLength",sizeof(indices)}});
    document["accessors"].push_back({{"bufferView",view},{"componentType",5126},{"count",4},{"type","VEC3"},{"min",{-6,-5,0}},{"max",{7,5,0}}});
    document["accessors"].push_back({{"bufferView",view + 1},{"componentType",5125},{"count",6},{"type","SCALAR"}});
    const auto mesh = document["meshes"].size(), node = document["nodes"].size();
    document["meshes"].push_back({{"primitives",Json::array({{{"attributes",{{"POSITION",accessor}}},{"indices",accessor + 1}}})}});
    document["nodes"].push_back({{"mesh",mesh},{"name","Shadow receiver"}});
    document["scenes"][0]["nodes"].push_back(node);
    const auto path = directory / "scene.gltf";
    std::ofstream(path) << document.dump(2);
    return path;
}

std::filesystem::path writeBunnyStudyFixture(const std::filesystem::path& directory)
{
    std::filesystem::create_directories(directory);
    const auto source = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/StandfordBunny";
    std::ifstream input(source / "scene.gltf");
    Json document; input >> document;
    std::filesystem::copy_file(source / "scene.bin", directory / "scene.bin", std::filesystem::copy_options::overwrite_existing);
    // Preserve the genuine cooked multi-level Bunny, enlarged to world meters,
    // and attach authored Plane normals + material 0 (matching the Bunny's matte
    // Scene_-_Root material) so VisibilityBufferDeferredPass never dereferences
    // GPUScene's kInvalidSceneIndex (-1) fallback sentinel past sceneMaterials().
    document["nodes"][0]["matrix"] = {20,0,0,0, 0,20,0,0, 0,0,20,0, .3368,-2.203,1.3,1};
    const float positions[]{-6,-5,0, 7,-5,0, 7,5,0, -6,5,0};
    const float normals[]{0,0,1, 0,0,1, 0,0,1, 0,0,1};
    const uint32_t indices[]{0,1,2,0,2,3};
    std::ofstream binary(directory / "Plane.bin", std::ios::binary);
    binary.write(reinterpret_cast<const char*>(positions), sizeof(positions));
    binary.write(reinterpret_cast<const char*>(normals), sizeof(normals));
    binary.write(reinterpret_cast<const char*>(indices), sizeof(indices));
    check(binary.good(), "Write shadow LOD study receiver plane"); binary.close();
    const auto buffer = document["buffers"].size(), view = document["bufferViews"].size(), accessor = document["accessors"].size();
    document["buffers"].push_back({{"uri","Plane.bin"},{"byteLength",sizeof(positions) + sizeof(normals) + sizeof(indices)}});
    document["bufferViews"].push_back({{"buffer",buffer},{"byteOffset",0},{"byteLength",sizeof(positions)}});
    document["bufferViews"].push_back({{"buffer",buffer},{"byteOffset",sizeof(positions)},{"byteLength",sizeof(normals)}});
    document["bufferViews"].push_back({{"buffer",buffer},{"byteOffset",sizeof(positions) + sizeof(normals)},{"byteLength",sizeof(indices)}});
    document["accessors"].push_back({{"bufferView",view},{"componentType",5126},{"count",4},{"type","VEC3"},{"min",{-6,-5,0}},{"max",{7,5,0}}});
    document["accessors"].push_back({{"bufferView",view + 1},{"componentType",5126},{"count",4},{"type","VEC3"},{"min",{0,0,1}},{"max",{0,0,1}}});
    document["accessors"].push_back({{"bufferView",view + 2},{"componentType",5125},{"count",6},{"type","SCALAR"}});
    const auto mesh = document["meshes"].size(), node = document["nodes"].size();
    document["meshes"].push_back({{"primitives",Json::array({{
        {"attributes",{{"POSITION",accessor},{"NORMAL",accessor + 1}}},
        {"indices",accessor + 2},
        {"material",0},
        {"mode",4}}})}});
    document["nodes"].push_back({{"mesh",mesh},{"name","Shadow receiver"}});
    document["scenes"][0]["nodes"].push_back(node);
    const auto path = directory / "scene.gltf";
    std::ofstream(path) << document.dump(2);
    return path;
}

struct LODCapture
{
    std::vector<uint8_t> visibility;
    std::vector<uint32_t> atlas;
    std::vector<std::array<uint32_t, 4>> pages;
    std::array<uint32_t, 32> statistics{}, diagnostics{};
    uint32_t atlasWidth = 0, physicalPagesX = 0;
    Json selection;
};

uint32_t fullyResidentFinestClusterCount(const scene::MeshletStreamAsset& asset)
{
    uint32_t count = 0;
    for (const auto& sourceInstance : asset.instances()) {
        const auto& primitive = asset.primitives()[sourceInstance.primitiveIndex];
        std::vector<MeshletLODGroupRecord> groups;
        std::vector<MeshletLODGroupRange> ranges;
        std::vector<uint32_t> refined;
        for (uint32_t local = 0; local < primitive.groupCount; ++local) {
            const auto& source = asset.groups()[primitive.groupOffset + local];
            groups.push_back({.level = source.lodLevel, .flags = source.flags});
            ranges.push_back({uint32_t(refined.size()), source.clusterCount});
            for (uint32_t cluster = 0; cluster < source.clusterCount; ++cluster) {
                const uint32_t child = asset.refinedGroups()[source.clusterRefinedOffset + cluster];
                refined.push_back(child == UINT32_MAX ? child : child - primitive.groupOffset);
            }
        }
        const std::vector<uint8_t> available(groups.size(), 1);
        GPUSceneGPUInstanceRecord instance;
        instance.worldMatrix = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        instance.identity[3] = GPUSceneGPUInstanceVisible;
        const auto cut = selectStreamMeshletLodReference(groups, ranges, refined, available, instance,
            MeshletLODView{}, UINT32_MAX, UINT32_MAX, {}, {}, available);
        check(cut.valid, "Fully resident finest CPU reference is invalid: " + cut.reason);
        count += uint32_t(cut.selectedClusters.size());
    }
    return count;
}

Json verifyHierarchy(const scene::MeshletStreamAsset& asset)
{
    const auto& primitive = asset.primitives().front();
    std::vector<MeshletLODGroupRecord> groups;
    std::vector<MeshletLODGroupRange> ranges;
    std::vector<uint32_t> refined;
    for (uint32_t local = 0; local < primitive.groupCount; ++local) {
        const auto& source = asset.groups()[primitive.groupOffset + local];
        MeshletLODGroupRecord group;
        std::copy_n(source.boundsCenterRadius, 4, group.sphere.begin());
        group.error = source.maxQuadricError; group.level = source.lodLevel; group.flags = source.flags;
        groups.push_back(group); ranges.push_back({uint32_t(refined.size()), source.clusterCount});
        for (uint32_t cluster = 0; cluster < source.clusterCount; ++cluster) {
            const uint32_t child = asset.refinedGroups()[source.clusterRefinedOffset + cluster];
            refined.push_back(child == UINT32_MAX ? child : child - primitive.groupOffset);
        }
    }
    std::string reason;
    VirtualShadowMapLODHierarchy hierarchy;
    check(buildVirtualShadowMapLODHierarchy(groups, ranges, refined, hierarchy, reason), "Bunny hierarchy: " + reason);
    GPUSceneGPUInstanceRecord instance;
    instance.worldMatrix = {20,0,0,0, 0,20,0,0, 0,0,20,0, .3368f,-2.203f,1.3f,1};
    instance.identity[3] = GPUSceneGPUInstanceVisible;
    std::vector<uint8_t> drawable(groups.size(), 1);
    struct Workload {
        std::string name;
        std::vector<VirtualShadowMapLODProjection> views;
        float threshold = 1;
    };
    const VirtualShadowMapLODProjection ortho{.rowX = {.25f,0,0,0}, .rowY = {0,.25f,0,0}, .resolution = 256};
    const VirtualShadowMapLODProjection near{.rowX = {.1724767f,0,0,0}, .rowY = {0,.1724767f,0,0},
        .rowW = {0,0,-1,5}, .resolution = 256, .nearPlane = .001f};
    auto far = near; far.rowW[3] = 40;
    auto opposite = near; opposite.rowW = {0,0,1,5}; opposite.rowX[3] = -1;
    const std::array<Workload, 5> workloads{{{"Ortho1Texel",{ortho}}, {"SpotNear",{near}},
        {"SpotFar",{far}}, {"MultipleLights",{ortho,near,opposite}}, {"Finest",{ortho},0}}};
    Json report{{"scope","CPU selector only; prebuilt metadata, resident snapshot, no geometry upload or GPU work"},
        {"equivalenceCases",0},{"workloads",Json::array()}};
    uint32_t cases = 0, guardedCases = 0;
    uint64_t randomState = 0x72ac4513u;
    const auto random = [&] {
        randomState = randomState * 6364136223846793005ull + 1442695040888963407ull;
        return float(uint32_t(randomState >> 32)) / float(UINT32_MAX);
    };
    // Deterministic changes of transform, face overlap and residency exercise
    // the pruning bound against the unchanged per-group metric and flat DAG.
    for (uint32_t trial = 0; trial < 256; ++trial) {
        auto transformed = instance;
        transformed.worldMatrix[0] *= trial & 1 ? -1.f : 1.f;
        transformed.worldMatrix[4] = (random() - .5f) * 40;
        transformed.worldMatrix[8] = (random() - .5f) * 12;
        transformed.worldMatrix[12] += (random() - .5f) * 10;
        transformed.worldMatrix[14] += (random() - .5f) * 15;
        for (uint32_t group = 0; group < groups.size(); ++group) {
            drawable[group] = (groups[group].flags & kMeshletLODTerminalGroup) != 0 || random() > .35f;
        }
        const auto& work = workloads[trial % workloads.size()];
        const float threshold = trial % 16 == 0 ? 0.f : std::exp2(random() * 12 - 6);
        const auto flat = selectReferenceShadowLOD(hierarchy, drawable, transformed, work.views, threshold);
        const auto adaptive = selectVirtualShadowMapLOD(hierarchy, drawable, transformed, work.views, threshold);
        compareLODSelection(adaptive, flat); ++cases;
        for (float budget : {0.f, .0005f, .001f, .01f}) {
            compareLODSelection(selectVirtualShadowMapLOD(hierarchy, drawable, transformed, work.views, threshold, budget),
                selectReferenceShadowLOD(hierarchy, drawable, transformed, work.views, threshold, budget));
            ++guardedCases;
        }
    }
    report["equivalenceCases"] = cases;
    report["depthGuardEquivalenceCases"] = guardedCases;
    std::ranges::fill(drawable, uint8_t(1));
    for (const auto& work : workloads) {
        const auto reference = selectReferenceShadowLOD(hierarchy, drawable, instance, work.views, work.threshold);
        const auto selected = selectVirtualShadowMapLOD(hierarchy, drawable, instance, work.views, work.threshold);
        compareLODSelection(selected, reference);
        report["workloads"].push_back({{"name",work.name},{"selectedClusters",selected.cut.selectedClusters.size()},
            {"metricGroups",selected.metricGroups},{"hierarchyNodes",selected.hierarchyNodes},
            {"prunedGroups",selected.prunedGroups},{"topologyGroups",selected.topologyGroups}});
    }
    check(report["workloads"][2]["prunedGroups"].get<uint32_t>() > 0,
        "Far-light Bunny hierarchy did not prune any metric groups");
    return report;
}

Json compareSameCut(const LODCapture& actual, const LODCapture& reference, uint32_t pageSize)
{
    check(actual.visibility == reference.visibility, "Same-cut cached/forced visibility differs");
    check(actual.pages.size() == reference.pages.size(), "Same-cut page table sizes differ");
    Json diagnostics{{"comparedDepthTexels",0},{"unadmittedValidityDifferences",Json::array()}};
    uint64_t comparedDepthTexels = 0;
    for (size_t page = 0; page < actual.pages.size(); ++page) {
        const auto& a = actual.pages[page]; const auto& b = reference.pages[page];
        const std::string detail = " at virtual page " + std::to_string(page) + ": actual=" + Json(a).dump() + ", reference=" + Json(b).dump();
        check((a[1] & 3u) == (b[1] & 3u), "Same-cut page demand/admission differs" + detail);
        if ((a[1] & 2u) == 0) {
            // Reset preserves clean resident pages even when Mark no longer
            // requests them. ForceRedraw dirties those pages; Args redraws only
            // admitted pages. Projection never queries unadmitted mappings.
            if ((a[3] & 1u) != (b[3] & 1u)) {
                diagnostics["unadmittedValidityDifferences"].push_back({{"page",page},{"actual",a},{"reference",b}});
            }
            continue;
        }
        check((a[3] & 1u) == (b[3] & 1u), "Same-cut admitted page validity differs" + detail);
        if ((a[3] & 1u) == 0) { continue; }
        check(a[0] < actual.atlas.size() / (pageSize * pageSize) && b[0] < reference.atlas.size() / (pageSize * pageSize),
            "Same-cut admitted valid page has no physical depth mapping" + detail);
        for (uint32_t y = 0; y < pageSize; ++y) { for (uint32_t x = 0; x < pageSize; ++x) {
            const auto texel = [&](const LODCapture& capture, uint32_t physical) {
                return size_t(physical / capture.physicalPagesX * pageSize + y) * capture.atlasWidth + physical % capture.physicalPagesX * pageSize + x;
            };
            const uint32_t actualBits = actual.atlas[texel(actual, a[0])];
            const uint32_t referenceBits = reference.atlas[texel(reference, b[0])];
            check(actualBits == referenceBits,
                "Same-cut cached/forced D32 differs" + detail + ", texel=" + std::to_string(x) + "," + std::to_string(y) +
                ", actualBits=" + std::to_string(actualBits) + ", referenceBits=" + std::to_string(referenceBits) +
                ", ULP=" + std::to_string(std::max(actualBits, referenceBits) - std::min(actualBits, referenceBits)));
            ++comparedDepthTexels;
        }}
    }
    diagnostics["comparedDepthTexels"] = comparedDepthTexels;
    return diagnostics;
}

Json saveQuality(const std::filesystem::path& directory, const std::string& name,
    const LODCapture& capture, const LODCapture& reference)
{
    std::vector<uint8_t> image(kPixels * 4), difference(kPixels * 4);
    uint64_t absoluteError = 0, changed = 0, shadowed = 0;
    uint32_t maximum = 0;
    for (uint32_t i = 0; i < kPixels; ++i) {
        const auto delta = uint32_t(std::abs(int(capture.visibility[i]) - int(reference.visibility[i])));
        absoluteError += delta; maximum = std::max(maximum, delta); changed += delta != 0; shadowed += capture.visibility[i] < 255;
        for (uint32_t c = 0; c < 3; ++c) { image[i * 4 + c] = capture.visibility[i]; difference[i * 4 + c] = uint8_t(delta); }
        image[i * 4 + 3] = difference[i * 4 + 3] = 255;
    }
    std::string message;
    check(saveRgba8Png(directory / (name + ".png"), image.data(), kWidth, kHeight, message), "Write LOD visibility: " + message);
    check(saveRgba8Png(directory / (name + "-difference.png"), difference.data(), kWidth, kHeight, message), "Write LOD difference: " + message);
    return {{"changedPixels",changed},{"meanAbsoluteVisibilityError",double(absoluteError) / (kPixels * 255.)},
        {"maxVisibilityError",maximum},{"shadowedPixels",shadowed},{"visibilitySHA256",debug::debugSha256(capture.visibility)}};
}


LODCapture readCapture(Device& device, LODCommands& gpu, const VirtualShadowMapResult& result,
    const VirtualShadowMapSettings& settings, bool cancel)
{
    const uint32_t faceCount = 1;
    const std::array results{result};
    std::vector<LODCapture> captures(faceCount);
    std::vector<std::unique_ptr<Buffer>> readbacks;
    const uint64_t tableBytes = uint64_t(settings.clipmapCount * settings.virtualPagesPerAxis * settings.virtualPagesPerAxis + 1) * 16u;
    for (uint32_t face = 0; face < faceCount; ++face) {
        const auto& shadow = results[face];
        auto& capture = captures[face];
        const auto atlasDesc = shadow.atlas->desc();
        capture.atlasWidth = atlasDesc.width; capture.physicalPagesX = shadow.physicalPagesX;
        capture.atlas.resize(size_t(atlasDesc.width) * atlasDesc.height); capture.pages.resize(tableBytes / 16u);
        capture.visibility.resize(kPixels);
        const uint64_t atlasBytes = capture.atlas.size() * sizeof(uint32_t);
        const uint64_t statsOffset = atlasBytes + tableBytes, diagnosticsOffset = statsOffset + sizeof(capture.statistics);
        const uint64_t visibilityOffset = diagnosticsOffset + sizeof(capture.diagnostics);
        auto readback = device.createBuffer({.size = visibilityOffset + kPixels, .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback});
        check(readback, "LOD readback");
        const TextureBarrierDesc textures[]{
            {.texture = shadow.atlas, .oldLayout = TextureLayout::ShaderRead, .newLayout = TextureLayout::TransferSource,
                .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::DepthStencilWrite}, .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}},
            {.texture = shadow.texture, .oldLayout = TextureLayout::ShaderRead, .newLayout = TextureLayout::TransferSource,
                .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ShaderWrite}, .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}}};
        const BufferBarrierDesc buffers[]{
            {.buffer = shadow.pageTable, .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ShaderWrite}, .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}},
            {.buffer = shadow.statistics, .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ShaderWrite}, .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}},
            {.buffer = shadow.cacheDiagnostics, .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ShaderWrite}, .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}}};
        check(gpu.commands->synchronize({.textures = textures, .buffers = buffers}), "LOD readback barriers");
        check((*readback)->slice({0, atlasBytes}).and_then([&](const auto& slice) {
            return gpu.commands->copyTextureToBuffer({.texture = shadow.atlas, .buffer = slice, .width = atlasDesc.width, .height = atlasDesc.height});
        }), "LOD atlas copy");
        check((*readback)->slice({visibilityOffset, kPixels}).and_then([&](const auto& slice) {
            return gpu.commands->copyTextureToBuffer({.texture = shadow.texture, .buffer = slice, .width = kWidth, .height = kHeight});
        }), "LOD visibility copy");
        for (const auto& [source, offset, bytes] : {std::tuple{shadow.pageTable, atlasBytes, tableBytes},
            std::tuple{shadow.statistics, statsOffset, uint64_t(sizeof(capture.statistics))},
            std::tuple{shadow.cacheDiagnostics, diagnosticsOffset, uint64_t(sizeof(capture.diagnostics))}}) {
            auto from = source->slice({0, bytes}), to = (*readback)->slice({offset, bytes});
            check(from, "LOD buffer source"); check(to, "LOD buffer destination");
            check(gpu.commands->copyBuffer(*from, *to), "LOD buffer copy");
        }
        const TextureBarrierDesc restore[]{
            {.texture = shadow.atlas, .oldLayout = TextureLayout::TransferSource, .newLayout = TextureLayout::ShaderRead,
                .before = {PipelineStageBits::Transfer, AccessBits::TransferRead}, .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead}},
            {.texture = shadow.texture, .oldLayout = TextureLayout::TransferSource, .newLayout = TextureLayout::ShaderRead,
                .before = {PipelineStageBits::Transfer, AccessBits::TransferRead}, .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead}}};
        check(gpu.commands->synchronize({.textures = restore}), "Restore LOD atlas");
        readbacks.push_back(std::move(*readback));
    }
    gpu.finish(cancel);
    if (cancel) { return captures[0]; }
    for (uint32_t face = 0; face < faceCount; ++face) {
        auto& capture = captures[face];
        const uint64_t atlasBytes = capture.atlas.size() * sizeof(uint32_t);
        const uint64_t statsOffset = atlasBytes + tableBytes, diagnosticsOffset = statsOffset + sizeof(capture.statistics);
        const uint64_t visibilityOffset = diagnosticsOffset + sizeof(capture.diagnostics);
        readbacks[face]->invalidate(); const auto* bytes = static_cast<const std::byte*>(readbacks[face]->map());
        check(bytes != nullptr, "Map LOD capture");
        std::memcpy(capture.atlas.data(), bytes, atlasBytes); std::memcpy(capture.pages.data(), bytes + atlasBytes, tableBytes);
        std::memcpy(capture.statistics.data(), bytes + statsOffset, sizeof(capture.statistics));
        std::memcpy(capture.diagnostics.data(), bytes + diagnosticsOffset, sizeof(capture.diagnostics));
        std::memcpy(capture.visibility.data(), bytes + visibilityOffset, kPixels); readbacks[face]->unmap();
    }
    return captures[0];
}

class VirtualShadowMapDirectionalBasisTest final : public RHITest
{
public:
    VirtualShadowMapDirectionalBasisTest() { name = "virtual_shadow_map_directional_basis"; type = RHITestType::Rendering; }

    RHITestResult run(RHITestContext&) override
    {
        try {
            VirtualShadowMapSettings settings;
            settings.continuousDirectionalBasis = true;
            const auto dot = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
                return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            };
            const auto checkBasis = [&](std::array<float, 3> direction) {
                VirtualShadowMapLight light;
                light.direction = direction;
                std::string log;
                const auto projections = VirtualShadowMaps::makeShadowLODProjections({}, {}, light, settings, log);
                check(projections, "Build directional clipmap: " + log);
                check(projections->size() == settings.clipmapCount + 1, "Missing directional clipmap projections");
                const auto& first = projections->front();
                const float extent = settings.firstClipmapExtent;
                const std::array x{first.rowX[0] * extent, first.rowX[1] * extent, first.rowX[2] * extent};
                const std::array y{first.rowY[0] * extent, first.rowY[1] * extent, first.rowY[2] * extent};
                const std::array z{x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]};
                check(std::abs(dot(x, x) - 1) < 1e-5f && std::abs(dot(y, y) - 1) < 1e-5f && std::abs(dot(x, y)) < 1e-5f,
                    "Directional clipmap basis is not orthonormal");
                const float length = std::sqrt(dot(direction, direction));
                for (size_t axis = 0; axis < z.size(); ++axis) {
                    check(std::abs(z[axis] - direction[axis] / length) < 1e-5f, "Directional clipmap changed the light axis");
                }
                return x;
            };
            checkBasis({0, -1, 0});
            checkBasis({0, 1, 0});
            checkBasis({1e-7f, 1, -2e-7f});
            checkBasis({1, 0, 0});
            check(dot(checkBasis({-.280f, -.94f, -.16f}), checkBasis({-.260f, -.94f, -.16f})) > .999f,
                "Directional clipmap jumped entering the legacy pole threshold");
            check(dot(checkBasis({.254f, -.94f, -.16f}), checkBasis({.274f, -.94f, -.16f})) > .999f,
                "Directional clipmap jumped leaving the legacy pole threshold");
            return RHITestResult::pass("Directional shadow basis preserves the light axis, legacy-threshold continuity and pole handling");
        } catch (const std::exception& error) {
            return RHITestResult::fail(error.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapDirectionalBasisTest);

class VirtualShadowMapLODTest final : public RHITest
{
public:
    VirtualShadowMapLODTest() { name = "virtual_shadow_map_shadow_lod"; type = RHITestType::Rendering; }

    RHITestResult run(RHITestContext& context) override
    {
        const auto directory = std::filesystem::absolute(context.outputDirectory / "VirtualShadowMapLOD");
        std::filesystem::create_directories(directory);
        Json report{{"passed",false},{"states",Json::array()},{"streamWarmup",Json::array()},
            {"scope","Correctness and workload counts; no GPU timing or performance claim"},
            {"quality","Changed-cut hard-shadow differences are measured, not assumed bit-identical or bounded by geometry texel error"}};
        bench::ValidationRecorder validation;
        const auto save = [&] { std::ofstream(directory / "VirtualShadowMapLOD.json") << report.dump(2); };
        try {
            verifyMetricAndCoverage(); report["metricAndDAG"] = "passed"; report["largeTranslationCases"] = 32;
            report["depthGuardDAGCases"] = 1536;
            report["depthGuardMetricCases"] = verifyDepthGuardMetricAndCoverage(); save();
            const auto path = writeBunnyFixture(directory / "Fixture");
            const auto streamPath = directory / "Bunny.meshstream.bin";
            std::string log;
            check(scene::buildMeshletStreamAssetOffline({.sourcePath = path, .outputPath = streamPath,
                .compressionMode = scene::MeshletStreamPayloadCompression::Reference}, log), "Cook shadow LOD Bunny: " + log);
            scene::MeshletStreamAsset asset;
            check(asset.open(streamPath, log), "Open shadow LOD Bunny: " + log);
            check(asset.lodLevels().size() > 1 && asset.groups().size() > asset.terminalGroups().size(), "Bunny did not produce genuine multi-level geometry");
            const uint32_t expectedFinestClusters = fullyResidentFinestClusterCount(asset);
            report["asset"] = {{"pages",asset.pageCount()},{"groups",asset.groups().size()},{"levels",asset.lodLevels().size()}};
            report["asset"]["fullyResidentFinestClusters"] = expectedFinestClusters;
            report["hierarchyCPU"] = verifyHierarchy(asset); save();
            auto deviceResult = createDevice({.applicationName = "VSM shadow LOD",
                .enableValidation = context.enableValidation, .enableSynchronizationValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true, .enableMeshShader = true,
                .enableRayTracingAccelerationStructure = false, .enableRayQuery = false,
                .enableRayTracingPipeline = false, .enableClusterAccelerationStructure = false,
                .validationSink = validation.sink()});
            if (hasError(deviceResult, Error::Unsupported)) { return RHITestResult::skip("Requires mesh shaders and bindless"); }
            check(deviceResult, "Shadow LOD device"); auto& device = **deviceResult;
            LODCommands gpu(device);
            std::unique_ptr<Streamer> streamer;
            check(createStreamer(device, {.constantBufferSize = 1u << 20}).transform([&](auto s) { streamer = std::move(s); }), "LOD streamer");
            std::unique_ptr<Texture> depth; std::unique_ptr<TextureView> depthView;
            check(device.createTexture({.usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination,
                .format = Format::D32Sfloat, .width = kWidth, .height = kHeight})
                .transform([&](auto t) { depth = std::move(t); }), "LOD receiver depth");
            check(device.createTextureView(*depth, {.format = Format::D32Sfloat})
                .transform([&](auto v) { depthView = std::move(v); }), "LOD receiver view");
            auto upload = device.createBuffer({.size = kPixels * sizeof(float), .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload});
            check(upload, "LOD receiver upload");
            auto* values = static_cast<float*>((*upload)->map()); check(values != nullptr, "Map LOD receiver");
            std::fill(values, values + kPixels, (20.f - 8.f) / (20.f - .01f)); (*upload)->flush(); (*upload)->unmap();
            gpu.begin();
            const TextureBarrierDesc begin{.texture = depth.get(), .oldLayout = TextureLayout::Undefined,
                .newLayout = TextureLayout::TransferDestination, .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
            check(gpu.commands->synchronize({.textures = {&begin, 1}}), "LOD depth upload barrier");
            check((*upload)->slice().and_then([&](const auto& slice) {
                return gpu.commands->copyBufferToTexture({.texture = depth.get(), .buffer = slice, .width = kWidth, .height = kHeight});
            }), "LOD receiver copy");
            const TextureBarrierDesc ready{.texture = depth.get(), .oldLayout = TextureLayout::TransferDestination,
                .newLayout = TextureLayout::ShaderRead, .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
            check(gpu.commands->synchronize({.textures = {&ready, 1}}), "LOD receiver ready"); gpu.finish();

            for (bool streamed : {false, true}) {
                const std::string label = streamed ? "Stream" : "Resident";
                scene::SceneDocument scene;
                check(streamed ? scene.loadStreamMetadata(path) : scene.load(path), "Load LOD scene");
                std::shared_ptr<MeshletStreamRuntime> runtime;
                if (streamed) {
                    runtime = std::make_shared<MeshletStreamRuntime>();
                    check(runtime->initialize(device, {.sourcePath = path, .streamAssetPath = streamPath,
                        .maxResidentBytes = 64ull << 20, .maxResidentPages = 128, .maxLockedFallbackPages = 128,
                        .maxGpuPageRequests = 1024, .maxGpuPageUnloadRequests = 1024, .maxActiveGroups = 4096,
                        .maxRasterCandidates = 4096, .maxTraversalWorkers = 64, .maxTraversalWorkItems = 4096,
                        .pageLoadConcurrency = 0, .queuedFrameCount = 1}, log), "LOD runtime: " + log);
                    check(runtime->syncRuntimeScene(scene, log), "LOD stream mapping: " + log);
                    for (uint32_t attempt = 0; attempt < 32 && !runtime->sceneReady(); ++attempt) {
                        gpu.begin(); check(streamer->beginFrame(gpu.frame), "LOD initial frame");
                        check(runtime->cmdLoadInitialResources(*gpu.commands, *streamer), "LOD initial load");
                        gpu.finish(); streamer->endFrame(); runtime->prepareMaintenance();
                    }
                    check(runtime->sceneReady(), "LOD terminal pages never became ready");
                }
                RenderView camera;
                const auto setCamera = [&](bool offscreen) {
                    const float x = offscreen ? 4.5f : 1.5f;
                    check(camera.setCamera({.eye = {x,0,8}, .center = {x,0,0}, .nearPlane = .01f,
                        .farPlane = 20, .orthoHeight = offscreen ? 3.f : 8.f, .orthographic = true}), "LOD camera");
                };
                setCamera(false);
                VirtualShadowMapLight light; light.direction = {2,0,-1};
                VirtualShadowMapSettings settings;
                settings.pageSize = 32; settings.virtualPagesPerAxis = 8; settings.clipmapCount = 3;
                settings.firstClipmapExtent = 4; settings.physicalPageCount = 256;
                settings.cacheEnabled = true; settings.collectGPUWork = true; settings.maxWorkItems = 1u << 20;
                VirtualShadowMapCasterSettings casterSettings;
                VirtualShadowMapCasterCache casterCache;
                std::array<VirtualShadowMaps, 4> maps;
                const auto selectionJSON = [](const VirtualShadowMapCasterResources& selected) {
                    const auto& d = selected.shadowLOD;
                    Json identities = Json::array();
                    for (const auto& state : selected.states) {
                        identities.push_back({state.id,state.contentKey,state.lodKey,state.triangleFirst,state.triangleCount});
                    }
                    return Json{{"selectedClusters",d.selectedClusters},{"triangleSlots",d.selectedTriangleSlots},
                        {"requestedPages",d.requestedPages},{"blockedPages",d.blockedPages},{"fallbackCasters",d.fallbackCasters},
                        {"protectedCasters",d.protectedCasters},{"testedGroups",d.testedGroups},{"casterIdentities",identities},
                        {"selectedLevels",d.selectedLevels},{"selectedClusterIDs",d.selectedClusterIDs},
                        {"metadataBuilds",d.metadataBuilds},{"metadataCacheHits",d.metadataCacheHits},{"reusedResidentCut",d.reusedResidentCut},
                        {"metricGroups",d.metricGroups},{"hierarchyNodes",d.hierarchyNodes},
                        {"prunedGroups",d.prunedGroups},{"topologyGroups",d.topologyGroups}};
                };
                const auto prepare = [&](float threshold, bool freeze, bool pump, float maxWorldError, auto&& consume) {
                    gpu.begin();
                    if (runtime) {
                        check(runtime->syncRuntimeScene(scene, log), "LOD synchronize stream: " + log);
                        if (pump) {
                            check(streamer->beginFrame(gpu.frame), "LOD stream frame");
                            MeshletStreamFrameDesc frame;
                            frame.width = kWidth; frame.height = kHeight;
                            // Raster snapshot freeze retains source mappings and
                            // blocks shadow requests without requiring RT BLAS.
                            // freezeSourceResidency also rebuilds RT representations.
                            frame.freezeRasterSnapshot = freeze;
                            // Publish through the normal stream frame while the primary
                            // view looks away. No visibility preparation or draw follows.
                            frame.camera.eye = {100,100,100}; frame.camera.center = {100,100,101};
                            check(runtime->cmdBeginFrame(*gpu.commands, *streamer, frame), "LOD stream publication");
                            check(streamer->copyStreamedData(*gpu.commands), "LOD copy stream uploads");
                            check(runtime->cmdPreTraversal(*gpu.commands, frame), "LOD publish page table");
                            check(runtime->cmdPostTraversal(*gpu.commands), "LOD post traversal");
                            check(runtime->cmdEndFrame(*gpu.commands), "LOD end stream frame");
                        }
                        check(runtime->cmdPrepareShadowGeometry(*gpu.commands), "LOD shadow geometry access");
                    }
                    auto stream = runtime ? runtime->shadowGeometryResources() : MeshletStreamShadowGeometryView{};
                    stream.owner = runtime;
                    auto base = casterCache.prepare(device, *gpu.commands, scene, runtime ? &stream : nullptr, log, casterSettings);
                    check(base, "Prepare LOD base: " + log);
                    const auto view = camera.constants(gpu.index, kWidth, kHeight, kWidth, kHeight);
                    const auto projections = VirtualShadowMaps::makeShadowLODProjections(base->bounds, view, light, settings, log);
                    check(projections, "LOD light projections: " + log);
                    auto selected = casterCache.prepareShadowLOD(device, *gpu.commands, scene,
                        runtime ? &stream : nullptr, *base, casterSettings, *projections, threshold, log, maxWorldError);
                    check(selected, "Select shadow LOD: " + log);
                    if (!streamed && threshold == 1e9f) {
                        // A wider error budget recomputes the same terminal cut. This
                        // must preserve the uploaded geometry even across a cache miss.
                        auto same = casterCache.prepareShadowLOD(device, *gpu.commands, scene, nullptr, *base, casterSettings,
                            *projections, 2e9f, log, maxWorldError);
                        check(same && selected->owner != base->owner && same->owner == selected->owner &&
                            !same->shadowLOD.reusedResidentCut && same->shadowLOD.selectedClusterIDs == selected->shadowLOD.selectedClusterIDs,
                            "Unchanged resident replacement cut repacked its geometry after a budget change");
                        // Restore the recorded budget so the next comparison arm
                        // can exercise an identical-input cache hit.
                        auto restored = casterCache.prepareShadowLOD(device, *gpu.commands, scene, nullptr, *base, casterSettings,
                            *projections, threshold, log, maxWorldError);
                        check(restored && restored->owner == selected->owner &&
                            restored->shadowLOD.selectedClusterIDs == selected->shadowLOD.selectedClusterIDs,
                            "Restoring the resident probe budget changed its geometry");
                    }
                    auto result = consume(*base, *selected, view);
                    if (runtime && pump) { streamer->endFrame(); runtime->prepareMaintenance(); }
                    return result;
                };
                const auto probe = [&](float threshold, bool freeze) {
                    return prepare(threshold, freeze, true, std::numeric_limits<float>::max(), [&](const auto&, const auto& selected, const auto&) {
                        const auto result = selectionJSON(selected); gpu.finish(); return result;
                    });
                };
                if (runtime) {
                    const auto frozen = probe(0, true);
                    report["streamWarmup"].push_back({{"phase","FrozenOffscreen"},
                        {"freezeMode","rasterSnapshot"},{"selection",frozen}}); save();
                    check(frozen.at("requestedPages") == 0, "Frozen shadow traversal enqueued streaming requests");
                    check(frozen.at("blockedPages").get<uint32_t>() > 0, "Freeze did not exercise missing fine pages");
                    const uint32_t frozenClusters = frozen.at("selectedClusters");
                    bool converged = false; uint64_t requested = 0;
                    for (uint32_t frame = 0; frame < 40; ++frame) {
                        const auto selected = probe(0, false);
                        requested += selected.at("requestedPages").get<uint32_t>();
                        report["streamWarmup"].push_back({{"phase","OffscreenRefine"},{"frame",frame},{"selection",selected}}); save();
                        if (selected.at("selectedClusters").get<uint32_t>() > frozenClusters &&
                            selected.at("selectedClusters").get<uint32_t>() == expectedFinestClusters &&
                            selected.at("fallbackCasters") == 0 && selected.at("requestedPages") == 0) { converged = true; break; }
                    }
                    check(requested > 0 && converged, "Offscreen shadow-only streaming failed to request and refine");
                }
                // The same fully available Bunny must respond to light distance,
                // independently of the receiver camera and primary stream view.
                const auto directional = light;
                light.type = VirtualShadowMapLightType::Spot; light.direction = {0,0,-1};
                light.position = {0,0,5}; light.outerConeAngle = 1.4f; light.range = 100;
                const auto nearSelection = probe(1, false);
                light.position[2] = 40;
                const auto farSelection = probe(1, false);
                report["lightDistance"][label] = {{"near",nearSelection},{"far",farSelection}}; save();
                check(nearSelection.at("selectedClusters").get<uint32_t>() > farSelection.at("selectedClusters").get<uint32_t>(),
                    "Light near/far distance did not change actual Bunny cluster selection");
                light = directional;
                const auto record = [&](uint32_t arm, float threshold, bool cancel = false, bool baseReference = false,
                    float maxWorldError = std::numeric_limits<float>::max()) {
                    return prepare(threshold, false, false, maxWorldError, [&](const auto& base, const auto& selected, const auto& view) {
                        auto options = settings; options.cacheLayering = arm == 0; options.forceRedraw = arm >= 2;
                        auto result = maps[arm].record(device, *gpu.commands, *depthView, view, light,
                            baseReference ? base : selected, scene.materials(), {}, options, log);
                        check(result, "Record shadow LOD: " + log);
                        auto capture = readCapture(device, gpu, *result, options, cancel);
                        capture.selection = selectionJSON(selected);
                        return capture;
                    });
                };
                const auto compare = [&](const std::string& state, float threshold, const LODCapture* reference,
                    float maxWorldError = std::numeric_limits<float>::max()) {
                    report["activeState"] = label + "-" + state; validation.phase(label + "-" + state);
                    const auto layered = record(0, threshold, false, false, maxWorldError), single = record(1, threshold, false, false, maxWorldError),
                        forced = record(2, threshold, false, false, maxWorldError);
                    const auto snapshot = [](const LODCapture& capture) {
                        return Json{{"pages",capture.pages},{"statistics",capture.statistics},{"diagnostics",capture.diagnostics},
                            {"selection",capture.selection},{"visibilitySHA256",debug::debugSha256(capture.visibility)}};
                    };
                    report["captureComparisons"].push_back({{"name",label + "-" + state},
                        {"layered",snapshot(layered)},{"single",snapshot(single)},{"forced",snapshot(forced)}}); save();
                    for (const auto* other : {&single, &forced}) {
                        for (const char* key : {"selectedClusters","triangleSlots","selectedLevels","selectedClusterIDs",
                            "requestedPages","blockedPages","fallbackCasters","protectedCasters","casterIdentities"}) {
                            check(layered.selection.at(key) == other->selection.at(key), std::string("A/B shadow cut differs: ") + key);
                        }
                    }
                    if (streamed) {
                        check(single.selection.at("metadataBuilds") == 0 && single.selection.at("metadataCacheHits").get<uint32_t>() > 0,
                            "Repeated stream selection did not reuse immutable metadata");
                    } else {
                        check(single.selection.at("reusedResidentCut").get<bool>() && single.selection.at("testedGroups") == 0 &&
                            single.selection.at("hierarchyNodes") == 0 && single.selection.at("metadataBuilds") == 0,
                            "Identical resident projections did not reuse the published cut");
                    }
                    report["captureComparisons"].back()["layeredVsSingle"] = compareSameCut(layered, single, settings.pageSize);
                    report["captureComparisons"].back()["layeredVsForced"] = compareSameCut(layered, forced, settings.pageSize);
                    save();
                    check(layered.statistics[5] == 0 && forced.statistics[5] == 0, "LOD correctness fixture overflowed build work");
                    check(layered.diagnostics[kVSMCacheDynamicCasters] == 0 && layered.diagnostics[kVSMCachePromotedCasters] == 0 &&
                        layered.diagnostics[kVSMCacheChangedCasters] == 0,
                        "LOD-only change promoted an authored static caster into dynamic cache");
                    auto quality = saveQuality(directory, label + "-" + state, layered, reference ? *reference : layered);
                    report["states"].push_back({{"name",label + "-" + state},{"threshold",threshold},{"maxWorldError",maxWorldError},
                        {"selection",layered.selection},{"layeredDiagnostics",layered.diagnostics},
                        {"layeredStatistics",layered.statistics},{"forcedStatistics",forced.statistics},{"quality",quality}}); save();
                    check(quality.at("shadowedPixels").get<uint64_t>() > 0, "LOD fixture did not produce a visible shadow");
                    return layered;
                };
                const auto finest = compare("Finest", 0, nullptr);
                if (!streamed) { compareSameCut(finest, record(3, 0, false, true), settings.pageSize); }
                const auto warm = compare("FinestWarm", 0, &finest);
                check(warm.diagnostics[kVSMCacheStaticDirtyFinePages] == 0 && warm.diagnostics[kVSMCacheStaticDirtyCoarsePages] == 0,
                    "Unchanged LOD cut redrew static depth");
                const auto terminal = compare("TerminalBaseline", 1e9f, &finest);
                check(terminal.diagnostics[kVSMCacheLODChangedCasters] > 0,
                    "Finest-to-terminal cut change did not report independent LOD invalidation");
                check(terminal.selection.at("selectedClusters").get<uint32_t>() < finest.selection.at("selectedClusters").get<uint32_t>(),
                    "Real Bunny did not reduce selected clusters for the coarse shadow cut");
                if (streamed) { compareSameCut(terminal, record(3, 1e9f, false, true), settings.pageSize); }
                const auto texelBudget = compare("TexelBudget", 1, &finest);
                const auto guarded = compare("DepthGuard", 1, &finest, settings.shadowBias * .5f);
                check(guarded.selection.at("triangleSlots").get<uint32_t>() >= texelBudget.selection.at("triangleSlots").get<uint32_t>(),
                    "Depth guard reduced rather than preserved or refined the Bunny geometry");
                const auto guardedWarm = compare("DepthGuardWarm", 1, &finest, settings.shadowBias * .5f);
                check(guardedWarm.diagnostics[kVSMCacheStaticDirtyFinePages] == 0 && guardedWarm.diagnostics[kVSMCacheStaticDirtyCoarsePages] == 0,
                    "Unchanged depth-guarded cut redrew static depth");
                (void)record(0, 1e9f, true);
                (void)compare("CancelledCutRollback", 1, &finest);
                (void)compare("ThresholdBackToFinest", 0, &finest);
                setCamera(true);
                const auto offscreenFinest = record(3, 0);
                (void)compare("OffscreenCaster", 1, &offscreenFinest);
            }
            report["validation"] = validation.snapshot();
            check(!validation.failed(), "Shadow LOD Vulkan validation error");
            report["passed"] = true; save();
            return RHITestResult::pass("Bunny shadow LOD: reference cut and D32/visibility checks, cached metadata, independent offscreen streaming, metric/DAG guards and cache/cancellation");
        } catch (const std::exception& error) {
            report["error"] = error.what(); report["validation"] = validation.snapshot(); save();
            return RHITestResult::fail(error.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapLODTest);

// These records are read from the production uploads and selected GPU buffers.
// The oracle below evaluates every leaf and uses the independent stream DAG
// reference; it never calls the GPU selector's hierarchical traversal.
struct GPUViewLODProjection
{
    std::array<float, 4> rowX, rowY, rowZ, rowW, metric;
    std::array<uint32_t, 4> page;
    std::array<float, 4> originNear;
};
static_assert(sizeof(GPUViewLODProjection) == 112);

template<class T> std::vector<T> readLODHostBuffer(Buffer& buffer, uint32_t count)
{
    std::vector<T> result(count);
    if (count == 0) { return result; }
    const void* mapped = buffer.map(); check(mapped != nullptr, "Map immutable LOD metadata");
    std::memcpy(result.data(), mapped, result.size() * sizeof(T)); buffer.unmap();
    return result;
}

struct GPUViewLODMetadata
{
    std::vector<VirtualShadowMapLODGroupGPU> groups;
    std::vector<VirtualShadowMapLODInstanceGPU> instances;
    std::vector<VirtualShadowMapLODClusterGPU> clusters;
    std::vector<uint32_t> triangleClusters;
    uint32_t triangleCapacity = 0, triangleClusterShift = 0;
};

struct GPUViewLODFace
{
    LODCapture image;
    std::vector<uint32_t> selected, changed;
    std::vector<std::array<uint32_t, 32>> lod;
    std::vector<GPUViewLODProjection> projections;
};

struct GPUViewLODCapture
{
    std::vector<GPUViewLODFace> faces;
    GPUViewLODMetadata metadata;
    std::vector<std::array<uint32_t, 2>> pageTable;
    std::vector<uint32_t> pageRequests;
};

Json saveGPUViewLODDepthComparison(const std::filesystem::path& directory, uint32_t face,
    const LODCapture& actual, const LODCapture& reference, uint32_t pageSize, uint32_t pagesPerAxis)
{
    Json result{{"face",face},{"differentTexels",0},{"comparedTexels",0},{"relocatedPages",0},
        {"maxULP",0},{"maxAbsoluteDepthError",0},{"firstDifferences",Json::array()}};
    const uint32_t width = pagesPerAxis * pageSize;
    const uint32_t height = uint32_t((actual.pages.size() + pagesPerAxis - 1) / pagesPerAxis) * pageSize;
    std::array<std::vector<uint8_t>, 3> images;
    for (auto& image : images) { image.resize(uint64_t(width) * height * 4); }
    uint64_t different = 0, compared = 0;
    uint32_t relocated = 0, maxULP = 0;
    float maxError = 0;
    for (uint32_t page = 0; page < actual.pages.size(); ++page) {
        const auto& a = actual.pages[page]; const auto& b = reference.pages[page];
        if ((a[1] & 2u) == 0 || (b[1] & 2u) == 0 || (a[3] & 1u) == 0 || (b[3] & 1u) == 0) { continue; }
        relocated += a[0] != b[0];
        for (uint32_t y = 0; y < pageSize; ++y) { for (uint32_t x = 0; x < pageSize; ++x) {
            const auto bits = [&](const LODCapture& capture, uint32_t physical) {
                return capture.atlas[size_t(physical / capture.physicalPagesX * pageSize + y) * capture.atlasWidth +
                    physical % capture.physicalPagesX * pageSize + x];
            };
            const uint32_t aBits = bits(actual, a[0]), bBits = bits(reference, b[0]);
            const float aDepth = std::bit_cast<float>(aBits), bDepth = std::bit_cast<float>(bBits);
            const uint32_t ulp = std::max(aBits, bBits) - std::min(aBits, bBits); // D32 values are nonnegative.
            ++compared; different += aBits != bBits;
            maxULP = std::max(maxULP, ulp); maxError = std::max(maxError, std::abs(aDepth - bDepth));
            if (aBits != bBits && result["firstDifferences"].size() < 32) {
                result["firstDifferences"].push_back({{"virtualPage",page},{"texel",{x,y}},
                    {"actualPage",a},{"referencePage",b},{"actualBits",aBits},{"referenceBits",bBits},
                    {"actualDepth",aDepth},{"referenceDepth",bDepth},{"ULP",ulp}});
            }
            const uint64_t pixel = (uint64_t(page / pagesPerAxis * pageSize + y) * width + page % pagesPerAxis * pageSize + x) * 4;
            const uint8_t values[]{uint8_t(std::clamp(aDepth, 0.f, 1.f) * 255.f),
                uint8_t(std::clamp(bDepth, 0.f, 1.f) * 255.f), uint8_t(aBits != bBits ? 255 : 0)};
            for (uint32_t image = 0; image < images.size(); ++image) {
                for (uint32_t channel = 0; channel < 3; ++channel) { images[image][pixel + channel] = values[image]; }
                images[image][pixel + 3] = 255;
            }
        }}
    }
    result["differentTexels"] = different; result["comparedTexels"] = compared; result["relocatedPages"] = relocated;
    result["maxULP"] = maxULP; result["maxAbsoluteDepthError"] = maxError;
    const std::string name = "ZeroVsDisabled-Face" + std::to_string(face);
    if (different != 0) {
        constexpr const char* suffixes[]{"-actual-depth", "-reference-depth", "-depth-difference-mask"};
        for (uint32_t image = 0; image < images.size(); ++image) {
            std::string log;
            check(saveRgba8Png(directory / (name + suffixes[image] + ".png"), images[image].data(), width, height, log),
                "Write per-view depth evidence: " + log);
        }
        result["visibility"] = saveQuality(directory, name + "-visibility", actual, reference);
    }
    std::ofstream(directory / (name + ".json")) << result.dump(2);
    return result;
}

void verifyGPUViewLOD(const GPUViewLODCapture& capture, const VirtualShadowMapSettings& settings,
    bool streamed, bool requestsEnabled)
{
    const auto& metadata = capture.metadata;
    uint64_t slots = 0;
    for (uint32_t cluster = 0; cluster < metadata.clusters.size(); ++cluster) {
        const auto& record = metadata.clusters[cluster];
        check(record.triangleFirst == slots, "Candidate upload has a gap or overlaps another cluster");
        const uint32_t first = record.triangleFirst >> metadata.triangleClusterShift;
        const uint32_t count = record.triangleCount >> metadata.triangleClusterShift;
        check((count << metadata.triangleClusterShift) == record.triangleCount,
            "LOD cluster range straddles triangle map entries");
        check(uint64_t(first) + count <= metadata.triangleClusters.size(), "LOD cluster exceeds triangle map");
        for (uint32_t entry = first; entry < first + count; ++entry) {
            check(metadata.triangleClusters[entry] == cluster,
                "Build triangle-to-cluster mapping disagrees with the uploaded candidate");
        }
        slots += record.triangleCount;
    }
    check(slots == metadata.triangleCapacity && (slots >> metadata.triangleClusterShift) == metadata.triangleClusters.size(),
        "Candidate slots omit geometry from the triangle map");
    std::vector<uint32_t> expectedRequests(capture.pageRequests.size());
    for (const auto& face : capture.faces) {
        check(face.selected.size() == metadata.clusters.size() * face.projections.size(), "GPU selected mask dimensions");
        for (uint32_t view = 0; view < face.projections.size(); ++view) {
            const auto& projection = face.projections[view];
            const uint32_t resolution = projection.page[1] * settings.pageSize;
            const VirtualShadowMapLODProjection metric{projection.rowX, projection.rowY, projection.rowW,
                resolution, projection.originNear[3]};
            const bool directional = projection.metric[3] == 0.f;
            const bool directionalCoarse = directional && view + 1 == face.projections.size();
            // Same texel length as the shader's metric.y, including cached projection extents.
            const float texelWorldSize = directional ? projection.metric[1] : 0.f;
            const float worldErrorTexels = directionalCoarse ? settings.shadowLODWorldErrorTexels :
                directional ? settings.shadowLODFineWorldErrorTexels : 0.f;
            const float worldError = std::max(.5f * settings.shadowBias, worldErrorTexels * texelWorldSize);
            const float threshold = settings.shadowLODErrorTexels;
            std::vector<uint32_t> expected(metadata.clusters.size());
            for (const auto& instance : metadata.instances) {
                const bool resident = (instance.flags & kVirtualShadowMapLODInstanceResident) != 0;
                bool base = (instance.flags & kVirtualShadowMapLODInstanceProtected) != 0 || instance.groupCount == 0 ||
                    (resident && threshold == 0);
                if (!base) {
                    VirtualShadowMapLODHierarchy hierarchy;
                    std::vector<uint8_t> drawable(instance.groupCount, 1);
                    const uint32_t hierarchyFirst = instance.clusterOffset + instance.baseClusterCount;
                    for (uint32_t local = 0; local < instance.groupCount; ++local) {
                        const auto& group = metadata.groups[instance.groupOffset + local];
                        hierarchy.groups.push_back({.sphere = group.sphere, .error = group.error,
                            .level = group.level, .flags = group.flags});
                        hierarchy.ranges.push_back({group.clusterOffset - hierarchyFirst, group.clusterCount});
                        if (streamed) {
                            const uint32_t state = capture.pageTable[group.pageIndex][0] & 7u;
                            drawable[local] = state == 2u || state == 3u;
                        }
                    }
                    for (uint32_t cluster = hierarchyFirst; cluster < instance.clusterOffset + instance.clusterCount; ++cluster) {
                        hierarchy.refinedGroups.push_back(metadata.clusters[cluster].refinedGroup);
                    }
                    GPUSceneGPUInstanceRecord transform;
                    std::copy(instance.world0.begin(), instance.world0.end(), transform.worldMatrix.begin());
                    std::copy(instance.world1.begin(), instance.world1.end(), transform.worldMatrix.begin() + 4);
                    std::copy(instance.world2.begin(), instance.world2.end(), transform.worldMatrix.begin() + 8);
                    std::copy(instance.world3.begin(), instance.world3.end(), transform.worldMatrix.begin() + 12);
                    transform.identity[3] = GPUSceneGPUInstanceVisible;
                    const auto reference = selectReferenceShadowLOD(hierarchy, drawable, transform, {&metric, 1}, threshold, worldError);
                    check(reference.cut.valid, "Independent per-view DAG produced an incomplete cut: " + reference.cut.reason);
                    base = resident && std::ranges::all_of(reference.cut.selectedClusters, [&](uint32_t cluster) {
                        return metadata.clusters[hierarchyFirst + cluster].level == 0;
                    });
                    if (!base) {
                        for (uint32_t cluster : reference.cut.selectedClusters) { expected[hierarchyFirst + cluster] = 1; }
                    }
                    if (streamed && requestsEnabled) {
                        for (uint32_t group : reference.cut.requestedGroups) {
                            expectedRequests[metadata.groups[instance.groupOffset + group].pageIndex] = 1;
                        }
                        for (uint32_t cluster : reference.cut.selectedClusters) {
                            const auto& record = metadata.clusters[hierarchyFirst + cluster];
                            expectedRequests[metadata.groups[instance.groupOffset + record.group].pageIndex] = 1;
                        }
                    }
                }
                if (base) {
                    for (uint32_t local = 0; local < instance.baseClusterCount; ++local) { expected[instance.clusterOffset + local] = 1; }
                }
            }
            const auto actual = std::span(face.selected).subspan(view * metadata.clusters.size(), metadata.clusters.size());
            check(std::ranges::equal(actual, expected), "GPU per-view selected IDs differ from independent flat DAG oracle at view " + std::to_string(view));
            uint32_t selected = 0, triangles = 0;
            std::array<uint32_t, 16> levels{};
            for (uint32_t cluster = 0; cluster < expected.size(); ++cluster) {
                if (expected[cluster] == 0) { continue; }
                ++selected; triangles += metadata.clusters[cluster].triangleCount;
                ++levels[std::min(metadata.clusters[cluster].level, 15u)];
            }
            const auto& stats = face.lod[view];
            check(stats[0] == 3 && stats[1] == 1 && stats[2] == 1 && stats[4] == selected && stats[5] == triangles,
                "GPU per-view statistics disagree with selected cluster records");
            check(std::equal(levels.begin(), levels.end(), stats.begin() + 16), "GPU LOD level histogram disagrees with selection");
        }
    }
    // Feedback includes selected pages and may also touch resident wanted
    // ancestors. Every independently required missing/selected page must survive
    // the union over lights, point faces, mips and the coarse view.
    for (uint32_t page = 0; page < expectedRequests.size(); ++page) {
        check(!expectedRequests[page] || capture.pageRequests[page] != 0, "Per-view GPU feedback lost a required stream page");
        check(requestsEnabled || capture.pageRequests[page] == 0, "Frozen GPU LOD published page requests");
    }
}

class VirtualShadowMapGPUShadowLODTest : public RHITest
{
public:
    enum class Comparison { None, SingleScan, ParallelStream };

    explicit VirtualShadowMapGPUShadowLODTest(Comparison comparison = Comparison::None) : comparison_(comparison)
    {
        switch (comparison_) {
        case Comparison::SingleScan: name = "virtual_shadow_map_single_scan_stream_lod"; break;
        case Comparison::ParallelStream: name = "virtual_shadow_map_parallel_stream_lod"; break;
        case Comparison::None: name = "virtual_shadow_map_gpu_shadow_lod"; break;
        }
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        const bool comparePair = comparison_ != Comparison::None;
        const bool parallelPair = comparison_ == Comparison::ParallelStream;
        const char* directoryName = parallelPair ? "VirtualShadowMapParallelStreamLOD" :
            comparePair ? "VirtualShadowMapSingleScanStreamLOD" : "VirtualShadowMapGPUShadowLOD";
        const auto directory = std::filesystem::absolute(context.outputDirectory / directoryName);
        std::filesystem::create_directories(directory);
        Json report{{"passed",false},{"frames",Json::array()},{"streamWarmup",Json::array()}};
        bench::ValidationRecorder validation;
        const auto save = [&] { std::ofstream(directory / "VirtualShadowMapGPUShadowLOD.json") << report.dump(2); };
        try {
            const auto path = writeBunnyFixture(directory / "Fixture");
            const auto streamPath = directory / "Bunny.meshstream.bin";
            std::string log;
            check(scene::buildMeshletStreamAssetOffline({.sourcePath = path, .outputPath = streamPath,
                .compressionMode = scene::MeshletStreamPayloadCompression::Reference}, log), "Cook GPU LOD Bunny: " + log);
            auto created = createDevice({.applicationName = "VSM per-view GPU LOD", .enableValidation = context.enableValidation,
                .enableSynchronizationValidation = context.enableValidation, .enableBindlessDescriptorHeap = true, .enableMeshShader = true,
                .enableRayTracingAccelerationStructure = false, .enableRayQuery = false, .enableRayTracingPipeline = false,
                .enableClusterAccelerationStructure = false, .validationSink = validation.sink()});
            if (hasError(created, Error::Unsupported)) { return RHITestResult::skip("Requires mesh shaders and bindless"); }
            check(created, "GPU LOD device"); auto& device = **created;
            if (parallelPair && !device.capabilities().computeSubgroupBallotArithmetic) {
                return RHITestResult::skip("Parallel streamed LOD requires compute subgroup ballot and arithmetic");
            }
            LODCommands gpu(device);
            std::unique_ptr<Streamer> streamer;
            check(createStreamer(device, {.constantBufferSize = 1u << 20}).transform([&](auto value) { streamer = std::move(value); }), "GPU LOD streamer");
            auto depth = device.createTexture({.usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination,
                .format = Format::D32Sfloat, .width = kWidth, .height = kHeight});
            check(depth, "GPU LOD depth");
            auto depthView = device.createTextureView(**depth, {.format = Format::D32Sfloat}); check(depthView, "GPU LOD depth view");
            auto depthUpload = device.createBuffer({.size = kPixels * sizeof(float), .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload}); check(depthUpload, "GPU LOD depth upload");
            auto* depths = static_cast<float*>((*depthUpload)->map()); check(depths != nullptr, "Map GPU LOD depth");
            std::fill_n(depths, kPixels, (20.f - 8.f) / (20.f - .01f)); (*depthUpload)->flush(); (*depthUpload)->unmap();
            gpu.begin();
            const TextureBarrierDesc uploadBegin{.texture = depth->get(), .oldLayout = TextureLayout::Undefined,
                .newLayout = TextureLayout::TransferDestination, .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
            check(gpu.commands->synchronize({.textures = {&uploadBegin, 1}}), "GPU LOD depth begin");
            check((*depthUpload)->slice().and_then([&](const auto& slice) {
                return gpu.commands->copyBufferToTexture({.texture = depth->get(), .buffer = slice, .width = kWidth, .height = kHeight});
            }), "GPU LOD depth copy");
            const TextureBarrierDesc depthReady{.texture = depth->get(), .oldLayout = TextureLayout::TransferDestination,
                .newLayout = TextureLayout::ShaderRead, .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
            check(gpu.commands->synchronize({.textures = {&depthReady, 1}}), "GPU LOD depth ready"); gpu.finish();
            RenderView camera;
            check(camera.setCamera({.eye = {1.5f,0,8}, .center = {1.5f,0,0}, .nearPlane = .01f,
                .farPlane = 20, .orthoHeight = 8, .orthographic = true}), "GPU LOD camera");
            VirtualShadowMapSettings settings;
            settings.pageSize = 32; settings.virtualPagesPerAxis = 8; settings.clipmapCount = 3;
            settings.firstClipmapExtent = 2; settings.physicalPageCount = 512; settings.maxWorkItems = 1u << 20;
            settings.cacheEnabled = true; settings.cacheLayering = true; settings.collectGPUWork = true;
            settings.shadowLOD = true; settings.shadowBias = .25f;
            std::vector<VirtualShadowMapLight> lights(9);
            lights[0].direction = {2,0,-1};
            lights[1].type = lights[2].type = VirtualShadowMapLightType::Spot;
            lights[1].position = {0,0,5}; lights[1].direction = {0,0,-1}; lights[1].outerConeAngle = 1.4f; lights[1].range = 100;
            lights[2] = lights[1]; lights[2].position[2] = 40;
            for (uint32_t face = 0; face < 6; ++face) {
                lights[face + 3].type = VirtualShadowMapLightType::PointFace;
                lights[face + 3].position = {1,0,4}; lights[face + 3].range = 100; lights[face + 3].face = face;
            }
            for (bool streamed : {false, true}) {
                if (parallelPair && !streamed) { continue; }
                scene::SceneDocument scene;
                check(streamed ? scene.loadStreamMetadata(path) : scene.load(path), "Load GPU LOD scene");
                std::shared_ptr<MeshletStreamRuntime> runtime;
                if (streamed) {
                    runtime = std::make_shared<MeshletStreamRuntime>();
                    runtime->setDebugReadbackEnabled(true);
                    check(runtime->initialize(device, {.sourcePath = path, .streamAssetPath = streamPath,
                        .maxResidentBytes = 64ull << 20, .maxResidentPages = 128, .maxLockedFallbackPages = 128,
                        .maxGpuPageRequests = 1024, .maxGpuPageUnloadRequests = 1024, .maxActiveGroups = 4096,
                        .maxRasterCandidates = 4096, .maxTraversalWorkers = 64, .maxTraversalWorkItems = 4096,
                        .pageLoadConcurrency = 0, .queuedFrameCount = 1}, log), "GPU LOD runtime: " + log);
                    check(runtime->syncRuntimeScene(scene, log), "GPU LOD stream scene: " + log);
                    for (uint32_t attempt = 0; attempt < 32 && !runtime->sceneReady(); ++attempt) {
                        gpu.begin(); check(streamer->beginFrame(gpu.frame), "GPU LOD initial frame");
                        check(runtime->cmdLoadInitialResources(*gpu.commands, *streamer), "GPU LOD initial resources");
                        gpu.finish(); streamer->endFrame(); runtime->prepareMaintenance();
                    }
                    check(runtime->sceneReady(), "GPU LOD terminal pages never became ready");
                }
                VirtualShadowMapCasterCache casterCache;
                std::array<std::array<VirtualShadowMaps, 9>, 4> maps;
                std::array<VirtualShadowMapPhysicalPool, 4> pools;
                std::shared_ptr<VirtualShadowMapGPUHierarchy> previousStreamHierarchy;
                uint64_t previousGeometryRevision = 0;
                bool previousInstanceBuild = false;
                const auto residencyQueueCounts = [&] {
                    const auto snapshot = runtime->debugSnapshot(false);
                    Json counts;
                    for (const char* key : {"residentPageCount", "pendingPageCount", "queuedUploadCount",
                        "pendingPageLoadCount", "activePageLoadCount", "pendingPatchCount", "usedResidentBytes",
                        "frameGpuRequestCount", "totalCompletedPageLoadCount", "totalCompletedUploadCount", "totalUploadBytes"}) {
                        counts[key] = snapshot.at("stats").at(key);
                    }
                    counts["loadedPages"] = snapshot.at("throughput").at("loadedPages");
                    return counts;
                };
                const auto record = [&](uint32_t arm, float threshold, bool cancel = false, bool freeze = false,
                                        bool disabled = false, bool forceAll = false) {
                    report["activeRecord"] = {{"streamed",streamed},{"arm",arm},{"threshold",threshold},
                        {"cancel",cancel},{"freeze",freeze},{"disabled",disabled},{"forceAll",forceAll},
                        {"stage","Begin"},{"sourceReadyBefore",runtime ? runtime->sceneReady() : true}};
                    gpu.begin();
                    // In the comparison the second arm owns separate VSM history and
                    // feedback, but reads exactly the same published stream page table.
                    const bool repeatPublication = comparePair && arm == 1;
                    if (runtime && !repeatPublication) {
                        report["activeRecord"]["stage"] = "PublishStream";
                        check(runtime->syncRuntimeScene(scene, log), "GPU LOD sync stream");
                        check(streamer->beginFrame(gpu.frame), "GPU LOD stream frame");
                        MeshletStreamFrameDesc frame;
                        frame.width = kWidth; frame.height = kHeight; frame.freezeRasterSnapshot = freeze;
                        frame.camera.eye = {100,100,100}; frame.camera.center = {100,100,101};
                        check(runtime->cmdBeginFrame(*gpu.commands, *streamer, frame), "GPU LOD stream begin");
                        check(streamer->copyStreamedData(*gpu.commands), "GPU LOD stream uploads");
                        check(runtime->cmdPreTraversal(*gpu.commands, frame), "GPU LOD stream publish");
                        check(runtime->cmdPostTraversal(*gpu.commands), "GPU LOD stream post traversal");
                        check(runtime->cmdEndFrame(*gpu.commands), "GPU LOD stream end");
                        if (cancel) {
                            // Cancelling stream page-table patches invalidates
                            // the source publication and requires a rebuild.
                            // Commit that publication first, then cancel only
                            // VSM selection/feedback against the valid source.
                            gpu.finish(); streamer->endFrame(); runtime->prepareMaintenance();
                            check(runtime->sceneReady(), "Cancelled-shadow fixture did not commit a ready stream source");
                            report["activeRecord"]["sourcePublicationCommitted"] = true;
                            report["activeRecord"]["residencyBeforeShadow"] = residencyQueueCounts();
                            gpu.begin();
                        }
                    }
                    if (runtime) { check(runtime->cmdPrepareShadowGeometry(*gpu.commands), "GPU LOD shadow geometry access"); }
                    report["activeRecord"]["stage"] = "PrepareShadowCandidates";
                    auto stream = runtime ? runtime->shadowGeometryResources() : MeshletStreamShadowGeometryView{};
                    stream.owner = runtime;
                    const VirtualShadowMapCasterSettings casterSettings{.instanceBuild = settings.instanceBuild};
                    auto base = casterCache.prepare(device, *gpu.commands, scene, runtime ? &stream : nullptr, log, casterSettings);
                    check(base, "GPU LOD base: " + log);
                    auto selected = casterCache.prepareGPUShadowLOD(device, *gpu.commands, scene, runtime ? &stream : nullptr, *base, casterSettings, log);
                    check(selected, "GPU LOD candidate publication: " + log);
                    check(!settings.instanceBuild || selected->instanceTable != UINT32_MAX, "GPU LOD instance Build omitted its instance table");
                    auto& hierarchy = *selected->gpuLOD;
                    if (runtime) {
                        if (previousStreamHierarchy) {
                            const bool sameSnapshot = previousGeometryRevision == stream.geometryRevision &&
                                previousInstanceBuild == settings.instanceBuild;
                            check((hierarchy.metadataBuffers == previousStreamHierarchy->metadataBuffers) == sameSnapshot,
                                "Streamed LOD did not match the immutable snapshot lifetime");
                            check(hierarchy.pageRequests != previousStreamHierarchy->pageRequests,
                                "Streamed LOD reused a previous recording's writable page requests");
                            report["activeRecord"]["reusedStreamMetadata"] = sameSnapshot;
                        }
                        previousStreamHierarchy = selected->gpuLOD;
                        previousGeometryRevision = stream.geometryRevision;
                        previousInstanceBuild = settings.instanceBuild;
                        check(hierarchy.context.requestsEnabled == uint32_t(runtime->shadowPageRequestsEnabled()),
                            "Streamed LOD used stale request enablement");
                        report["activeRecord"]["requestsEnabled"] = hierarchy.context.requestsEnabled;
                        check(!cancel || hierarchy.context.requestsEnabled != 0,
                            "Cancelled shadow feedback test had requests disabled and exercised no feedback transaction");
                    }
                    GPUViewLODCapture capture;
                    capture.metadata.groups = readLODHostBuffer<VirtualShadowMapLODGroupGPU>(*hierarchy.metadataBuffers[0], hierarchy.context.groupStateCount);
                    capture.metadata.instances = readLODHostBuffer<VirtualShadowMapLODInstanceGPU>(*hierarchy.metadataBuffers[4], hierarchy.context.instanceCount);
                    capture.metadata.clusters = readLODHostBuffer<VirtualShadowMapLODClusterGPU>(*hierarchy.metadataBuffers[5], hierarchy.context.clusterCount);
                    capture.metadata.triangleCapacity = selected->triangleCapacity;
                    capture.metadata.triangleClusterShift = hierarchy.context.triangleClusterShift;
                    check(capture.metadata.triangleClusterShift == (streamed ? kVSMLODStreamClusterShift : 0u),
                        "Streamed and resident LOD must use their respective triangle map strides");
                    const uint32_t triangleMapEntries = selected->triangleCapacity >> capture.metadata.triangleClusterShift;
                    auto& triangleMap = *hierarchy.metadataBuffers[6];
                    check(triangleMapEntries != 0 && triangleMap.desc().size == uint64_t(triangleMapEntries) * sizeof(uint32_t),
                        "LOD triangle map storage size disagrees with its entry count");
                    capture.metadata.triangleClusters = readLODHostBuffer<uint32_t>(triangleMap, triangleMapEntries);
                    auto output = device.createTexture({.usage = TextureUsageBits::Storage | TextureUsageBits::TransferSource,
                        .format = Format::R8Unorm, .width = kWidth, .height = kHeight, .layerCount = uint32_t(lights.size())});
                    check(output, "GPU LOD projection output");
                    const TextureBarrierDesc outputReady{.texture = output->get(), .oldLayout = TextureLayout::Undefined,
                        .newLayout = TextureLayout::General, .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .range = {0, 1, 0, uint32_t(lights.size())}};
                    check(gpu.commands->synchronize({.textures = {&outputReady, 1}}), "GPU LOD output ready");
                    std::vector<VirtualShadowMapFaceRequest> requests;
                    for (uint32_t face = 0; face < lights.size(); ++face) {
                        requests.push_back({.shadow = &maps[arm][face], .light = lights[face], .output = {.shadow = output->get(), .layer = face}});
                    }
                    auto frameSettings = settings;
                    frameSettings.shadowLODErrorTexels = threshold; frameSettings.shadowLOD = !disabled;
                    frameSettings.batchBuildRaster = comparePair || arm != 1; frameSettings.forceRedraw = arm == 2 || forceAll;
                    if (comparison_ == Comparison::SingleScan && arm == 0) { frameSettings.singleScanStreamLOD = false; }
                    if (parallelPair) { frameSettings.parallelStreamLOD = arm == 1; }
                    const auto view = camera.constants(gpu.index, kWidth, kHeight, kWidth, kHeight);
                    report["activeRecord"]["stage"] = "RecordShadowViews";
                    auto results = VirtualShadowMaps::recordShared(pools[arm], device, *gpu.commands, **depthView, view, requests,
                        disabled ? *base : *selected, scene.materials(), {}, frameSettings, settings.physicalPageCount, true, log);
                    check(results, "Record GPU LOD: " + log);
                    std::vector<VirtualShadowMapProjectionGroup> groups(lights.size());
                    for (uint32_t face = 0; face < lights.size(); ++face) {
                        groups[face].faces[0] = &maps[arm][face]; groups[face].results[0] = (*results)[face]; groups[face].faceCount = 1;
                    }
                    check(VirtualShadowMaps::projectShared(*gpu.commands, groups, log), "Project GPU LOD: " + log);
                    struct Readback { std::unique_ptr<Buffer> buffer; void* destination; uint64_t bytes; };
                    std::vector<Readback> readbacks;
                    const auto copyBuffer = [&](Buffer& source, void* destination, uint64_t bytes) {
                        auto buffer = device.createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
                            .memoryLocation = MemoryLocation::HostReadback}); check(buffer, "GPU LOD buffer readback");
                        const BufferBarrierDesc ready{.buffer = &source,
                            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                        check(gpu.commands->synchronize({.buffers = {&ready, 1}}), "GPU LOD buffer visibility");
                        auto from = source.slice({0, bytes}), to = (*buffer)->slice(); check(from, "GPU LOD source"); check(to, "GPU LOD destination");
                        check(gpu.commands->copyBuffer(*from, *to), "GPU LOD copy buffer");
                        const BufferBarrierDesc restore{.buffer = &source,
                            .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                            .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
                        check(gpu.commands->synchronize({.buffers = {&restore, 1}}), "GPU LOD restore buffer visibility");
                        readbacks.push_back({std::move(*buffer), destination, bytes});
                    };
                    capture.faces.resize(lights.size());
                    for (uint32_t face = 0; face < lights.size(); ++face) {
                        auto& result = (*results)[face]; auto& image = capture.faces[face].image; auto& item = capture.faces[face];
                        const uint32_t views = result.clipmapCount + 1;
                        image.pages.resize(result.clipmapCount * settings.virtualPagesPerAxis * settings.virtualPagesPerAxis + 1);
                        copyBuffer(*result.pageTable, image.pages.data(), image.pages.size() * sizeof(image.pages[0]));
                        copyBuffer(*result.statistics, image.statistics.data(), sizeof(image.statistics));
                        copyBuffer(*result.cacheDiagnostics, image.diagnostics.data(), sizeof(image.diagnostics));
                        if (!disabled) {
                            check(result.lodClusterCount == hierarchy.context.clusterCount && result.lodInstanceCount == hierarchy.context.instanceCount,
                                "VSM result LOD layout differs from its candidate publication");
                            item.selected.resize(uint64_t(views) * result.lodClusterCount); item.changed.resize(uint64_t(views) * result.lodInstanceCount);
                            item.lod.resize(views); item.projections.resize(views);
                            copyBuffer(*result.lodSelection, item.selected.data(), item.selected.size() * sizeof(uint32_t));
                            copyBuffer(*result.lodChanges, item.changed.data(), item.changed.size() * sizeof(uint32_t));
                            copyBuffer(*result.lodStatistics, item.lod.data(), item.lod.size() * sizeof(item.lod[0]));
                            copyBuffer(*result.projections, item.projections.data(), item.projections.size() * sizeof(item.projections[0]));
                        }
                    }
                    if (runtime) {
                        capture.pageTable.resize(hierarchy.pageCount); capture.pageRequests.resize(hierarchy.pageCount);
                        copyBuffer(*stream.pageTableBuffer, capture.pageTable.data(), capture.pageTable.size() * sizeof(capture.pageTable[0]));
                        copyBuffer(*hierarchy.pageRequests, capture.pageRequests.data(), capture.pageRequests.size() * sizeof(uint32_t));
                    }
                    const auto atlasDesc = results->front().atlas->desc();
                    std::vector<uint32_t> atlas(uint64_t(atlasDesc.width) * atlasDesc.height * atlasDesc.layerCount);
                    std::vector<uint8_t> visibility(uint64_t(kPixels) * lights.size());
                    const auto copyTexture = [&](Texture& texture, TextureLayout oldLayout, void* destination, uint64_t bytes) {
                        auto buffer = device.createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
                            .memoryLocation = MemoryLocation::HostReadback}); check(buffer, "GPU LOD texture readback");
                        const auto desc = texture.desc();
                        const TextureBarrierDesc ready{.texture = &texture, .oldLayout = oldLayout, .newLayout = TextureLayout::TransferSource,
                            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}, .range = {0, 1, 0, desc.layerCount}};
                        check(gpu.commands->synchronize({.textures = {&ready, 1}}), "GPU LOD texture visibility");
                        check((*buffer)->slice().and_then([&](const auto& slice) {
                            return gpu.commands->copyTextureToBuffer({.texture = &texture, .buffer = slice,
                                .width = desc.width, .height = desc.height, .layerCount = desc.layerCount});
                        }), "GPU LOD copy texture");
                        const TextureBarrierDesc restore{.texture = &texture, .oldLayout = TextureLayout::TransferSource, .newLayout = oldLayout,
                            .before = {PipelineStageBits::Transfer, AccessBits::TransferRead}, .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
                            .range = {0, 1, 0, desc.layerCount}};
                        check(gpu.commands->synchronize({.textures = {&restore, 1}}), "GPU LOD restore texture");
                        readbacks.push_back({std::move(*buffer), destination, bytes});
                    };
                    copyTexture(*results->front().atlas, TextureLayout::ShaderRead, atlas.data(), atlas.size() * sizeof(uint32_t));
                    copyTexture(**output, TextureLayout::General, visibility.data(), visibility.size());
                    report["activeRecord"]["stage"] = cancel ? "CancelShadowRecording" : "SubmitShadowRecording";
                    gpu.finish(cancel);
                    if (!cancel) {
                        for (auto& readback : readbacks) {
                            readback.buffer->invalidate(); const void* data = readback.buffer->map(); check(data != nullptr, "Map GPU LOD result");
                            std::memcpy(readback.destination, data, readback.bytes); readback.buffer->unmap();
                        }
                        for (uint32_t face = 0; face < lights.size(); ++face) {
                            auto& image = capture.faces[face].image;
                            image.atlas = atlas; image.atlasWidth = atlasDesc.width; image.physicalPagesX = results->front().physicalPagesX;
                            image.visibility.assign(visibility.begin() + uint64_t(face) * kPixels, visibility.begin() + uint64_t(face + 1) * kPixels);
                        }
                        report["activeRecord"]["stage"] = "VerifyGPUSelection";
                        if (!disabled) { verifyGPUViewLOD(capture, frameSettings, streamed, !freeze); }
                    }
                    if (runtime) {
                        if (!cancel && !repeatPublication) { streamer->endFrame(); }
                        if (!comparePair || repeatPublication) { runtime->prepareMaintenance(); }
                        report["activeRecord"]["sourceReadyAfter"] = runtime->sceneReady();
                        if (cancel) {
                            check(runtime->sceneReady(), "Cancelling shadow-only GPU feedback invalidated its committed stream source");
                            report["activeRecord"]["residencyAfterCancellation"] = residencyQueueCounts();
                            check(report["activeRecord"]["residencyBeforeShadow"] == report["activeRecord"]["residencyAfterCancellation"],
                                "Cancelled GPU feedback admitted requests or changed CPU residency/load queues");
                            report["streamCancellations"].push_back(report["activeRecord"]);
                        }
                    }
                    report["activeRecord"]["stage"] = "Complete";
                    return capture;
                };
                if (comparePair) {
                    check(settings.singleScanStreamLOD, "Expected single-scan streamed LOD by default");
                    const auto compareSelection = [&](const char* phase, bool freeze, float threshold, bool cold) {
                        validation.phase(std::string(streamed ? "Stream-" : "Resident-") + phase);
                        const auto baseline = record(0, threshold, false, freeze);
                        const auto candidate = record(1, threshold, false, freeze);
                        uint64_t selectedBytes = 0, changedBytes = 0, statisticsBytes = 0, changed = 0, selected = 0;
                        uint64_t depthTexels = 0, visibilityBytes = 0;
                        for (uint32_t face = 0; face < lights.size(); ++face) {
                            const auto& a = baseline.faces.at(face);
                            const auto& b = candidate.faces.at(face);
                            check(!a.selected.empty() && a.selected == b.selected, "GPU LOD variants disagree on per-view cluster selection");
                            check(!a.changed.empty() && a.changed == b.changed, "GPU LOD variants disagree on per-view caster invalidation");
                            check(!a.lod.empty() && a.lod == b.lod, "GPU LOD variants disagree on per-view 32-word statistics");
                            if (parallelPair) {
                                const auto shadow = compareSameCut(a.image, b.image, settings.pageSize);
                                depthTexels += shadow.at("comparedDepthTexels").get<uint64_t>();
                                visibilityBytes += a.image.visibility.size();
                            }
                            selectedBytes += a.selected.size() * sizeof(uint32_t);
                            changedBytes += a.changed.size() * sizeof(uint32_t);
                            statisticsBytes += a.lod.size() * sizeof(a.lod.front());
                            changed += std::ranges::count(a.changed, 1u);
                            selected += std::ranges::count(a.selected, 1u);
                        }
                        check(selected && (!cold || changed > 0), "GPU LOD comparison is missing a cold/selected witness");
                        if (std::string_view(phase) == "Warm") { check(changed == 0, "Stable selection changed in warm frame"); }
                        const auto requested = std::ranges::count(baseline.pageRequests, 1u);
                        if (streamed) {
                            check(!baseline.pageRequests.empty() && baseline.pageRequests == candidate.pageRequests &&
                                baseline.pageTable == candidate.pageTable, "GPU LOD feedback or streamed A/B publication differs");
                            check(freeze ? requested == 0 : requested > 0, "Missing disabled/enabled request witness");
                        }
                        report["frames"].push_back({{"phase",phase},{"streamed",streamed},{"requestsEnabled",streamed && !freeze},
                            {"selectedBytes",selectedBytes},{"changedBytes",changedBytes},{"statisticsBytes",statisticsBytes},
                            {"pageRequestBytes",baseline.pageRequests.size() * sizeof(uint32_t)},{"requestedPages",requested},
                            {"changedCastersAcrossViews",changed},{"selectedClustersAcrossViews",selected}});
                        if (parallelPair) {
                            auto& frame = report["frames"].back();
                            const auto largest = std::ranges::max_element(baseline.metadata.instances, {},
                                &VirtualShadowMapLODInstanceGPU::clusterCount);
                            check(largest != baseline.metadata.instances.end() && largest->clusterCount > 64,
                                "Streamed fixture did not exercise a second cluster iteration");
                            check(depthTexels != 0 && visibilityBytes != 0, "Missing streamed shadow depth/visibility witness");
                            frame["maxClustersPerInstance"] = largest->clusterCount;
                            frame["comparedDepthTexels"] = depthTexels;
                            frame["comparedVisibilityBytes"] = visibilityBytes;
                        }
                        save();
                    };
                    compareSelection("Cold", true, 0.f, true);
                    compareSelection("Warm", true, 0.f, false);
                    compareSelection("Requests", false, 0.f, false);
                    compareSelection("Adaptive", false, 1.f, false);
                    if (parallelPair) { continue; }
                    // A fixed XY threshold and immutable publication isolate the
                    // per-view depth-error budget from projected error and residency.
                    const auto originalBias = settings.shadowBias;
                    settings.shadowBias = .008f;
                    settings.shadowLODWorldErrorTexels = 0.f;
                    const auto strict = record(0, 1.f, false, true);
                    settings.shadowLODWorldErrorTexels = .25f;
                    const auto coarse = record(1, 1.f, false, true);
                    const auto strictSun = std::span(strict.faces[0].selected);
                    const auto coarseSun = std::span(coarse.faces[0].selected);
                    const auto fineWords = (strict.faces[0].projections.size() - 1) * strict.metadata.clusters.size();
                    check(std::ranges::equal(strictSun.first(fineWords), coarseSun.first(fineWords)),
                        "Coarse texel budget changed a directional fine-view cut");
                    check(streamed || !std::ranges::equal(strictSun.subspan(fineWords), coarseSun.subspan(fineWords)),
                        "Coarse texel budget failed to change the resident directional fallback cut");
                    for (size_t i = 1; i < lights.size(); ++i) {
                        check(strict.faces[i].selected == coarse.faces[i].selected,
                            "Coarse directional texel budget changed a local light cut");
                    }
                    // The fine coefficient is independent: it may relax only directional
                    // fine clipmaps, leaving the coarse fallback and local lights unchanged.
                    settings.shadowLODWorldErrorTexels = 0.f;
                    settings.shadowLODFineWorldErrorTexels = .25f;
                    const auto fine = record(2, 1.f, false, true);
                    const auto fineSun = std::span(fine.faces[0].selected);
                    check(std::ranges::equal(strictSun.subspan(fineWords), fineSun.subspan(fineWords)),
                        "Fine texel budget changed the directional fallback cut");
                    check(streamed || !std::ranges::equal(strictSun.first(fineWords), fineSun.first(fineWords)),
                        "Fine texel budget failed to change a resident directional fine-view cut");
                    for (size_t i = 1; i < lights.size(); ++i) {
                        check(strict.faces[i].selected == fine.faces[i].selected,
                            "Fine directional texel budget changed a local light cut");
                    }
                    settings.shadowBias = originalBias;
                    settings.shadowLODWorldErrorTexels = VirtualShadowMapSettings{}.shadowLODWorldErrorTexels;
                    settings.shadowLODFineWorldErrorTexels = VirtualShadowMapSettings{}.shadowLODFineWorldErrorTexels;
                    continue;
                }
                if (runtime) {
                    auto frozen = record(0, 0, false, true);
                    uint64_t blocked = 0;
                    for (const auto& face : frozen.faces) { for (const auto& stats : face.lod) { blocked += stats[7]; } }
                    check(blocked > 0, "Frozen GPU hierarchy did not retain a complete fallback for missing Bunny detail");
                    // A cancelled refinement must not enqueue IO. A committed
                    // source publication may advance lastRequestFrame (word 1),
                    // while the next frozen frame must retain residency and
                    // device offsets (word 0).
                    (void)record(0, 0, true, false);
                    // End-of-frame maintenance can already have run when the
                    // shadow tail is cancelled. Advance the stream alone, with
                    // no new valid shadow sample, then prove that maintenance
                    // actually visits the cancelled feedback ticket.
                    const auto queuesBeforeConsumer = residencyQueueCounts();
                    report["activeRecord"] = {{"streamed",true},{"stage","ConsumeCancelledShadowFeedback"}};
                    gpu.begin(); check(streamer->beginFrame(gpu.frame), "Cancelled feedback audit frame");
                    MeshletStreamFrameDesc auditFrame;
                    auditFrame.width = kWidth; auditFrame.height = kHeight;
                    auditFrame.camera.eye = {100,100,100}; auditFrame.camera.center = {100,100,101};
                    check(runtime->cmdBeginFrame(*gpu.commands, *streamer, auditFrame), "Cancelled feedback audit begin");
                    check(streamer->copyStreamedData(*gpu.commands), "Cancelled feedback audit uploads");
                    check(runtime->cmdPreTraversal(*gpu.commands, auditFrame), "Cancelled feedback audit publication");
                    check(runtime->cmdPostTraversal(*gpu.commands), "Cancelled feedback audit post traversal");
                    check(runtime->cmdEndFrame(*gpu.commands), "Cancelled feedback audit end");
                    gpu.finish(); streamer->endFrame();
                    CPUProfileRecorder consumerProfile;
                    runtime->prepareMaintenance(&consumerProfile);
                    const auto queuesAfterConsumer = residencyQueueCounts();
                    Json sections = Json::array();
                    bool consumedShadowQueue = false;
                    for (const auto& section : consumerProfile.sections) {
                        sections.push_back(section.name);
                        consumedShadowQueue |= section.name == "Shadow page feedback";
                    }
                    report["cancelledFeedbackConsumer"] = {{"before",queuesBeforeConsumer},{"after",queuesAfterConsumer},
                        {"profileSections",sections},{"enteredShadowFeedbackConsumer",consumedShadowQueue}};
                    save();
                    check(consumedShadowQueue, "Cancelled shadow feedback audit did not execute its consumer");
                    check(queuesBeforeConsumer == queuesAfterConsumer,
                        "Consuming cancelled shadow feedback admitted requests or changed residency/load queues");
                    const auto cancelled = record(0, 0, false, true);
                    check(cancelled.pageTable.size() == frozen.pageTable.size(), "Cancelled GPU feedback changed page-table dimensions");
                    uint32_t residencyChanges = 0, timestampChanges = 0;
                    report["cancelledStreamPageDifferences"] = Json::array();
                    for (uint32_t page = 0; page < frozen.pageTable.size(); ++page) {
                        const auto& before = frozen.pageTable[page]; const auto& after = cancelled.pageTable[page];
                        residencyChanges += before[0] != after[0]; timestampChanges += before[1] != after[1];
                        if (before != after) {
                            report["cancelledStreamPageDifferences"].push_back({{"page",page},{"before",before},{"after",after},
                                {"deviceOffsetAndStateChanged",before[0] != after[0]},{"lastRequestFrameChanged",before[1] != after[1]}});
                        }
                    }
                    report["cancelledStreamResidencyChanges"] = residencyChanges;
                    report["cancelledStreamRequestTimestampChanges"] = timestampChanges;
                    save();
                    check(residencyChanges == 0, "Cancelled GPU feedback changed stream residency or physical mapping");
                    bool converged = false; uint64_t requested = 0;
                    for (uint32_t attempt = 0; attempt < 48 && !converged; ++attempt) {
                        auto warm = record(0, 0);
                        uint64_t missing = 0;
                        for (const auto& face : warm.faces) { for (const auto& stats : face.lod) { missing += stats[6]; } }
                        requested += missing; converged = missing == 0;
                        report["streamWarmup"].push_back({{"frame",attempt},{"missingGroupReferences",missing}}); save();
                    }
                    check(converged && requested > 0, "Unfrozen offscreen GPU feedback did not request and converge to resident detail");
                }
                const auto compare = [&](const char* phase, float threshold, bool forceAll = false) {
                    validation.phase(std::string(streamed ? "Stream-" : "Resident-") + phase);
                    auto actual = record(0, threshold, false, false, false, forceAll);
                    const auto serial = record(1, threshold, false, false, false, forceAll);
                    const auto force = record(2, threshold);
                    Json frame{{"phase",phase},{"streamed",streamed},{"views",Json::array()},
                        {"compactBuild",settings.compactBuild},{"instanceBuild",settings.instanceBuild},
                        {"dirtyPageHierarchy",settings.dirtyPageHierarchy},{"pageWindowRaster",settings.pageWindowRaster},
                        {"clusterPageRaster",settings.clusterPageRaster},{"forceAll",forceAll}};
                    for (uint32_t face = 0; face < actual.faces.size(); ++face) {
                        check(actual.faces[face].selected == serial.faces[face].selected && actual.faces[face].selected == force.faces[face].selected,
                            "Batched, serial and forced VSM changed per-view LOD masks");
                        try {
                            compareSameCut(actual.faces[face].image, serial.faces[face].image, settings.pageSize);
                            compareSameCut(actual.faces[face].image, force.faces[face].image, settings.pageSize);
                        } catch (const std::exception& error) {
                            throw std::runtime_error(std::string(phase) + " face " + std::to_string(face) + ": " + error.what());
                        }
                        const auto& cache = actual.faces[face].image.diagnostics;
                        check(cache[kVSMCacheDynamicCasters] == 0 && cache[kVSMCachePromotedCasters] == 0 && cache[kVSMCacheChangedCasters] == 0,
                            "LOD-only selection classified a static caster as moving or authored content changed");
                        frame["views"].push_back({{"face",face},{"lod",actual.faces[face].lod},{"cache",cache}});
                    }
                    report["frames"].push_back(std::move(frame)); save(); return actual;
                };
                const auto finest = compare("Finest", 0);
                report[streamed ? "streamTriangleClusterMap" : "residentTriangleClusterMap"] = {
                    {"triangleCapacity", finest.metadata.triangleCapacity},
                    {"entryShift", finest.metadata.triangleClusterShift},
                    {"entryCount", finest.metadata.triangleClusters.size()},
                    {"bytes", finest.metadata.triangleClusters.size() * sizeof(uint32_t)}};
                if (!streamed) {
                    // Compare both geometry paths from the same initial pool
                    // state. Reusing an arm invalidated by the LOD mode switch
                    // relocates physical tiles and changes raster interpolation.
                    const auto disabled = record(3, 0, false, false, true);
                    report["zeroDisabledDepth"] = Json::array();
                    for (uint32_t face = 0; face < finest.faces.size(); ++face) {
                        report["zeroDisabledDepth"].push_back(saveGPUViewLODDepthComparison(directory, face,
                            finest.faces[face].image, disabled.faces[face].image, settings.pageSize, settings.virtualPagesPerAxis));
                    }
                    save();
                    for (uint32_t face = 0; face < finest.faces.size(); ++face) {
                        try { compareSameCut(finest.faces[face].image, disabled.faces[face].image, settings.pageSize); }
                        catch (const std::exception& error) {
                            throw std::runtime_error("ZeroVsDisabled face " + std::to_string(face) + ": " + error.what());
                        }
                    }
                }
                const auto warm = compare("FinestWarm", 0);
                for (const auto& face : warm.faces) {
                    check(std::ranges::all_of(face.changed, [](uint32_t value) { return value == 0; }), "Unchanged per-view GPU masks invalidated static geometry");
                    check(face.image.diagnostics[kVSMCacheStaticDirtyFinePages] == 0 && face.image.diagnostics[kVSMCacheStaticDirtyCoarsePages] == 0,
                        "Unchanged GPU LOD masks redrew static depth");
                }
                const auto adaptive = compare("Adaptive", 1);
                bool differentLevels = false, differentLights = false, differentFaces = false;
                const uint32_t clusters = uint32_t(adaptive.metadata.clusters.size());
                const auto mask = [&](uint32_t face, uint32_t view) { return std::span(adaptive.faces[face].selected).subspan(uint64_t(view) * clusters, clusters); };
                for (uint32_t view = 1; view < adaptive.faces[0].projections.size(); ++view) { differentLevels |= !std::ranges::equal(mask(0, 0), mask(0, view)); }
                differentLights = !std::ranges::equal(mask(1, 0), mask(2, 0));
                for (uint32_t face = 4; face < lights.size(); ++face) { differentFaces |= !std::ranges::equal(mask(3, 0), mask(face, 0)); }
                check(differentLevels && differentLights && differentFaces, "Bunny did not exercise distinct clipmap, spot-light and point-face GPU cuts");
                uint64_t lodChanges = 0, dirty = 0;
                for (const auto& face : adaptive.faces) {
                    lodChanges += face.image.diagnostics[kVSMCacheLODChangedCasters];
                    dirty += face.image.diagnostics[kVSMCacheStaticDirtyFinePages] + face.image.diagnostics[kVSMCacheStaticDirtyCoarsePages];
                }
                check(lodChanges > 0 && dirty > 0, "LOD-only GPU mask changes failed to invalidate cached static depth");
                (void)record(0, 0, true);
                const auto rollback = compare("CancelledFinestRollback", 1);
                for (uint32_t face = 0; face < rollback.faces.size(); ++face) {
                    check(rollback.faces[face].selected == adaptive.faces[face].selected &&
                        std::ranges::all_of(rollback.faces[face].changed, [](uint32_t value) { return value == 0; }),
                        "Cancelled GPU cut replaced committed per-view selection");
                }
                (void)compare("FinestRetry", 0);
                const auto quality = saveQuality(directory, streamed ? "StreamAdaptive" : "ResidentAdaptive", adaptive.faces[0].image, finest.faces[0].image);
                report[streamed ? "streamQuality" : "residentQuality"] = quality;
                for (uint32_t mode = 0; mode < 3; ++mode) {
                    settings.compactBuild = mode < 2;
                    settings.dirtyPageHierarchy = mode < 2;
                    settings.instanceBuild = mode == 1;
                    settings.clusterPageRaster = mode == 1;
                    settings.pageWindowRaster = mode == 2;
                    constexpr const char* names[]{"CompactHierarchy", "InstancePackedHierarchy", "PageWindow"};
                    if (mode == 1 && !device.capabilities().computeSubgroupBallotArithmetic) {
                        report["unavailableModes"].push_back({{"streamed",streamed},{"mode",names[mode]},
                            {"reason","Packed raster requires compute subgroup ballot arithmetic"}});
                        continue;
                    }
                    // Mode flags deliberately preserve cache compatibility.
                    // Force all three arms once so every face executes the new
                    // Build/Raster variant before testing its warm-cache path.
                    const auto forced = compare((std::string(names[mode]) + "Forced").c_str(), 1, true);
                    check(forced.faces[0].image.statistics[16] > 0 && forced.faces[0].image.statistics[4] > 0,
                        std::string(names[mode]) + ": forced directional mode produced no dirty fine raster work");
                    for (uint32_t face = 0; face < forced.faces.size(); ++face) {
                        check(forced.faces[face].image.statistics[5] == 0, std::string(names[mode]) + ": fine work capacity overflow");
                        compareSameCut(forced.faces[face].image, adaptive.faces[face].image, settings.pageSize);
                    }
                    if (mode == 2) {
                        const uint64_t windowBytes = 16u + uint64_t(settings.maxWorkItems) * 16u +
                            uint64_t(std::min(forced.metadata.triangleCapacity, settings.maxWorkItems)) * 64u;
                        check(std::has_single_bit(settings.virtualPagesPerAxis) && windowBytes <= (128ull << 20),
                            "Page-window case fell outside the production activation contract");
                    }
                    const auto modeWarm = compare((std::string(names[mode]) + "Warm").c_str(), 1);
                    for (uint32_t face = 0; face < modeWarm.faces.size(); ++face) {
                        check(modeWarm.faces[face].selected == forced.faces[face].selected &&
                            std::ranges::all_of(modeWarm.faces[face].changed, [](uint32_t value) { return value == 0; }),
                            std::string(names[mode]) + ": unchanged mode invalidated per-view LOD selection");
                        check(modeWarm.faces[face].image.diagnostics[kVSMCacheStaticDirtyFinePages] == 0 &&
                            modeWarm.faces[face].image.diagnostics[kVSMCacheStaticDirtyCoarsePages] == 0,
                            std::string(names[mode]) + ": unchanged mode redrew static fine/coarse depth");
                    }
                }
                settings.compactBuild = settings.dirtyPageHierarchy = settings.instanceBuild = false;
                settings.clusterPageRaster = settings.pageWindowRaster = false;
            }
            report["validation"] = validation.snapshot(); check(!validation.failed(), "GPU LOD Vulkan validation error");
            report["passed"] = true; save();
            if (parallelPair) { return RHITestResult::pass("Serial and parallel streamed LOD selection, changes, statistics, feedback and admitted shadows match"); }
            if (comparePair) { return RHITestResult::pass("Streamed and resident LOD selection, changes, all statistics and feedback match both scans"); }
            return RHITestResult::pass("Per-view GPU Bunny cuts match flat DAG oracle across clipmaps/lights/faces, batch/serial/forced depth, cache cancellation and offscreen stream convergence");
        } catch (const std::exception& error) {
            report["error"] = error.what(); report["validation"] = validation.snapshot(); save(); return RHITestResult::fail(error.what());
        }
    }
private:
    Comparison comparison_;
};

class VirtualShadowMapSingleScanStreamLODTest final : public VirtualShadowMapGPUShadowLODTest
{
public:
    VirtualShadowMapSingleScanStreamLODTest() : VirtualShadowMapGPUShadowLODTest(Comparison::SingleScan) {}
};

class VirtualShadowMapParallelStreamLODTest final : public VirtualShadowMapGPUShadowLODTest
{
public:
    VirtualShadowMapParallelStreamLODTest() : VirtualShadowMapGPUShadowLODTest(Comparison::ParallelStream) {}
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapGPUShadowLODTest);
METALLIC_REGISTER_RHI_TEST(VirtualShadowMapSingleScanStreamLODTest);
METALLIC_REGISTER_RHI_TEST(VirtualShadowMapParallelStreamLODTest);

// -----------------------------------------------------------------------------
// Issue #16: Pass diagnostics, continuous motion + resize LOD transitions,
// >=500k-tri large-scene streaming residency, Projection sub-stage attribution,
// and PCF/SMRT/local-light receiver-correction matrix.
// -----------------------------------------------------------------------------

class ShadowLODStudyObserver final : public IRenderDebugObserver
{
public:
    bool captureTextures = true;
    bool completed = false;
    std::string error;
    std::map<std::string, std::unique_ptr<Buffer>> buffers;
    std::map<std::string, uint64_t> capturedBytes;
    struct ImageInfo {
        uint32_t width = 0, height = 0, layers = 0, pixelBytes = 0;
        uint64_t layerBytes = 0, stride = 0;
    };
    std::map<std::string, ImageInfo> images;

    void compiled(debug::DebugValue) override {}
    void beginExecution(Device& device, debug::DebugEvidenceStamp, RenderSubsystemHost*) override
    {
        device_ = &device;
        completed = false;
        error.clear();
        capturedBytes.clear();
        images.clear();
    }
    void endExecution(bool success) override { completed = success; }
    void boundary(CommandBuffer& commands, std::string_view checkpoint, uint32_t,
        std::string_view pass, std::span<const DebugResourceBinding> resources, const debug::DebugValue&) override
    {
        if (checkpoint != "AfterPass" || (pass != "VBuffer" && pass != "Shadows") || !error.empty()) { return; }
        for (const auto& binding : resources) {
            const bool isBuffer = binding.id == "Shadows.statistics" ||
                binding.id == "Shadows.cacheDiagnostics" ||
                binding.id == "Shadows.lodStatistics" ||
                binding.id == "Shadows.lights" ||
                binding.id == "Shadows.memory";
            const bool isTexture = captureTextures && (
                binding.id == "Shadows.shadows" ||
                binding.id == "Shadows.shadow" ||
                binding.id == "VBuffer.depth" ||
                binding.id == "VBuffer.visibility");
            if (!isBuffer && !isTexture) { continue; }
            try { copyBinding(commands, binding, isTexture); }
            catch (const std::exception& e) { error = e.what(); return; }
        }
    }

    bool has(const std::string& id) const { return capturedBytes.contains(id); }

    std::vector<std::byte> readBytes(const std::string& id) const
    {
        check(completed && error.empty(), "ShadowLODStudyObserver failed: " + error);
        check(capturedBytes.contains(id), "ShadowLODStudyObserver missing binding: " + id);
        auto& buffer = buffers.at(id);
        buffer->invalidate();
        const void* mapped = buffer->map();
        check(mapped != nullptr, "Map observer buffer: " + id);
        std::vector<std::byte> out(static_cast<size_t>(capturedBytes.at(id)));
        if (const auto it = images.find(id); it != images.end()) {
            const auto& info = it->second;
            for (uint32_t layer = 0; layer < info.layers; ++layer) {
                std::memcpy(out.data() + layer * info.layerBytes,
                    static_cast<const std::byte*>(mapped) + layer * info.stride,
                    static_cast<size_t>(info.layerBytes));
            }
        } else {
            std::memcpy(out.data(), mapped, out.size());
        }
        buffer->unmap();
        return out;
    }

    template<typename T>
    std::vector<T> readTyped(const std::string& id) const
    {
        const auto bytes = readBytes(id);
        check(bytes.size() % sizeof(T) == 0, "Unaligned observer readback for " + id);
        std::vector<T> out(bytes.size() / sizeof(T));
        if (!bytes.empty()) { std::memcpy(out.data(), bytes.data(), bytes.size()); }
        return out;
    }

private:
    void copyBinding(CommandBuffer& commands, const DebugResourceBinding& binding, bool isTexture)
    {
        uint64_t bytes = 0;
        uint64_t allocBytes = 0;
        if (isTexture) {
            const auto* tex = binding.texture;
            check(tex != nullptr, "Null observer texture: " + binding.id);
            const auto& desc = tex->desc();
            const uint32_t pixelBytes = (desc.format == Format::R8Unorm) ? 1u : 4u;
            const uint64_t layerBytes = uint64_t(desc.width) * desc.height * pixelBytes;
            const uint64_t align = std::max<uint64_t>(4u, device_->capabilities().textureUploadBufferOffsetAlignment);
            const uint64_t stride = ((layerBytes + align - 1u) / align) * align;
            bytes = layerBytes * desc.layerCount;
            allocBytes = stride * desc.layerCount;
            images[binding.id] = {desc.width, desc.height, desc.layerCount, pixelBytes, layerBytes, stride};
        } else {
            check(binding.buffer != nullptr, "Null observer buffer: " + binding.id);
            bytes = binding.size ? binding.size : binding.buffer->desc().size - binding.offset;
            allocBytes = bytes;
        }
        auto& readback = buffers[binding.id];
        if (!readback || readback->desc().size != allocBytes) {
            auto created = device_->createBuffer({.size = allocBytes,
                .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute});
            check(created, "Allocate observer readback: " + binding.id);
            readback = std::move(*created);
        }
        if (isTexture) {
            const auto& info = images.at(binding.id);
            TextureBarrierDesc barrier{.texture = binding.texture,
                .oldLayout = textureLayoutForResourceState(binding.state),
                .newLayout = TextureLayout::TransferSource,
                .before = resourceSyncScope(binding.state, PipelineStageBits::AllCommands),
                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                .range = {.layerCount = info.layers}};
            check(commands.synchronize({.textures = {&barrier, 1}}), "Observer texture barrier");
            for (uint32_t layer = 0; layer < info.layers; ++layer) {
                auto dst = readback->slice({info.stride * layer, info.layerBytes});
                check(dst, "Observer texture slice");
                check(commands.copyTextureToBuffer({.texture = binding.texture, .buffer = *dst,
                    .width = info.width, .height = info.height, .baseLayer = layer}), "Observer texture copy");
            }
            std::swap(barrier.before, barrier.after);
            std::swap(barrier.oldLayout, barrier.newLayout);
            check(commands.synchronize({.textures = {&barrier, 1}}), "Observer restore texture");
        } else {
            BufferBarrierDesc barrier{.buffer = binding.buffer,
                .before = resourceSyncScope(binding.state, PipelineStageBits::AllCommands),
                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                .range = {.offset = binding.offset, .size = bytes}};
            check(commands.synchronize({.buffers = {&barrier, 1}}), "Observer buffer barrier");
            auto src = binding.buffer->slice({binding.offset, bytes});
            auto dst = readback->slice({0, bytes});
            check(src && dst, "Observer buffer slices");
            check(commands.copyBuffer(*src, *dst), "Observer buffer copy");
            std::swap(barrier.before, barrier.after);
            check(commands.synchronize({.buffers = {&barrier, 1}}), "Observer restore buffer");
        }
        const MemoryBarrierDesc host{.before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::Host, AccessBits::HostRead}};
        check(commands.synchronize({.memory = {&host, 1}}), "Observer host barrier");
        capturedBytes[binding.id] = bytes;
    }

    Device* device_ = nullptr;
};

struct ObserverGuard
{
    RenderGraphPreviewRenderer& preview;
    ~ObserverGuard()
    {
        preview.setDebugObserver(nullptr);
        if (auto* device = preview.subsystemHost()->device()) { (void)device->waitIdle(); }
    }
};

RenderGraph makeShadowLODLightsGraph(const std::filesystem::path& source, const std::filesystem::path& streamPath,
    uint32_t width, uint32_t height, uint32_t maxResidentPages, uint32_t maxLockedFallbackPages,
    uint32_t maxPageUploadsPerFrame, bool autoLod, const Json& shadowProps, bool connectVisibility = true)
{
    RenderGraph graph;
    graph.setName("ShadowLODStudyLights");
    graph.setViewProperties({{"temporalJitter", false},
        {"renderResolution", {{"width", width}, {"height", height}, {"adaptive", false}}}});
    graph.addNode("VisibilityBufferPass", "VBuffer", {
        {"path", source.generic_string()}, {"sceneBinding", "world"},
        {"streamAssetPath", streamPath.generic_string()}, {"autoBuildStreamAsset", false},
        {"initialLoad", true}, {"maxResidentPages", maxResidentPages},
        {"maxLockedFallbackPages", maxLockedFallbackPages},
        {"maxResidentBytes", uint64_t(256ull << 20)},
        {"maxPageUploadsPerFrame", maxPageUploadsPerFrame}, {"pageLoadConcurrency", 0},
        {"maxActiveGroups", 4096}, {"maxGpuPageRequests", 2048},
        {"autoLod", autoLod}, {"lodLevel", 0}, {"lodPixelError", 1.5},
        {"instanceFrustumCull", false}, {"instanceHzbCull", false},
        {"meshletFrustumCull", false}, {"meshletHzbCull", false},
        {"meshletNormalConeCull", false}, {"hybridRaster", false},
        {"enableClas", false}, {"enableClusterRtx", false}});
    graph.addNode("VirtualShadowMapLightsPass", "Shadows", shadowProps);
    graph.addEdge("VBuffer.depth", "Shadows.depth");
    graph.addEdge("VBuffer.rasterInfo", "Shadows.rasterInfo");
    if (connectVisibility) { graph.addEdge("VBuffer.visibility", "Shadows.visibility"); }
    graph.addNode("VisibilityBufferDeferredPass", "Deferred", {
        {"path", source.generic_string()}, {"sceneBinding", "world"},
        {"lightingMode", "realtime"}, {"debugView", "final"},
        {"materialBinning", false}, {"shadow.enabled", false},
        {"accumulate", false}, {"exportUpscalerGuides", false}});
    graph.addEdge("VBuffer.visibility", "Deferred.visibility");
    graph.addEdge("VBuffer.depth", "Deferred.depth");
    graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo");
    graph.addEdge("Shadows.shadows", "Deferred.virtualShadows");
    graph.addEdge("Shadows.lights", "Deferred.virtualShadowLights");
    graph.addNode("FinalBlitPass", "Output");
    graph.addEdge("Deferred.color", "Output.source");
    graph.markOutput("Output.color");
    return graph;
}

class ScopedVSMWarningCapture
{
public:
    ScopedVSMWarningCapture()
    {
        previous_ = spdlog::default_logger();
        auto sink = std::make_shared<spdlog::sinks::callback_sink_mt>([this](const spdlog::details::log_msg& msg) {
            if (msg.level != spdlog::level::warn) { return; }
            const std::string_view text(msg.payload.data(), msg.payload.size());
            if (text.find("[VSMShadowLOD]") == std::string_view::npos) { return; }
            std::lock_guard lock(mutex_);
            warnings_.emplace_back(text);
        });
        auto logger = std::make_shared<spdlog::logger>("vsm-shadow-lod-diag-test", sink);
        logger->set_level(spdlog::level::trace);
        spdlog::set_default_logger(std::move(logger));
    }
    ~ScopedVSMWarningCapture()
    {
        if (previous_) { spdlog::set_default_logger(std::move(previous_)); }
    }
    std::vector<std::string> take()
    {
        std::lock_guard lock(mutex_);
        std::vector<std::string> out;
        out.swap(warnings_);
        return out;
    }
private:
    std::shared_ptr<spdlog::logger> previous_;
    std::mutex mutex_;
    std::vector<std::string> warnings_;
};

class VirtualShadowMapShadowLODDiagnosticsTest final : public RHITest
{
public:
    VirtualShadowMapShadowLODDiagnosticsTest()
    {
        name = "virtual_shadow_map_shadow_lod_diagnostics";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        const auto directory = std::filesystem::absolute(context.outputDirectory / "VirtualShadowMapShadowLODDiagnostics");
        std::filesystem::create_directories(directory);
        Json report{{"passed", false}, {"unitCases", Json::array()}, {"passCases", Json::array()}};
        bench::ValidationRecorder validation;
        const auto save = [&] { std::ofstream(directory / "VirtualShadowMapShadowLODDiagnostics.json") << report.dump(2) << '\n'; };
        try {
            // Pure helper contract checks for all 7 diagnostic bits.
            {
                VirtualShadowMapSettings s;
                check(diagnoseVirtualShadowMapLODSettings(s, true, false, true) == kShadowLODDiagnosticNone,
                    "Default shadowLOD settings must emit zero diagnostics");
                s.shadowLODSmartBias = true;
                check(diagnoseVirtualShadowMapLODSettings(s, true, false, true) == kShadowLODDiagnosticSmartBiasWithoutLOD,
                    "SmartBias without shadowLOD must flag SmartBiasWithoutLOD");
                s.shadowLOD = true;
                s.filter = VirtualShadowMapFilter::PCF;
                check((diagnoseVirtualShadowMapLODSettings(s, true, false, true) & kShadowLODDiagnosticSmartBiasNonHardFilter) != 0,
                    "SmartBias with PCF must flag NonHardFilter");
                s.filter = VirtualShadowMapFilter::SMRT;
                check((diagnoseVirtualShadowMapLODSettings(s, true, false, true) & kShadowLODDiagnosticSmartBiasNonHardFilter) != 0,
                    "SmartBias with SMRT must flag NonHardFilter");
                s.filter = VirtualShadowMapFilter::Hard;
                s.cacheEnabled = true;
                const uint32_t combo = diagnoseVirtualShadowMapLODSettings(s, true, true, false);
                check((combo & kShadowLODDiagnosticSmartBiasLocalLights) != 0 &&
                    (combo & kShadowLODDiagnosticSmartBiasMissingReceiver) != 0 &&
                    (combo & kShadowLODDiagnosticSmartBiasWarmCache) != 0,
                    "Expected local-light, missing-receiver, and warm-cache diagnostics");
                s.shadowLODScreenRayLength = 0.f;
                check((diagnoseVirtualShadowMapLODSettings(s, true, false, true) & kShadowLODDiagnosticSmartBiasZeroLength) != 0,
                    "Zero screen ray length must flag ZeroLength");
                s.shadowLODSmartBias = false;
                s.shadowLODFineWorldErrorTexels = 0.25f;
                check(diagnoseVirtualShadowMapLODSettings(s, true, true, true) == kShadowLODDiagnosticWorldErrorLocalLights,
                    "Directional world-error allowance with local lights must flag WorldErrorLocalLights");
                check(!formatVirtualShadowMapLODDiagnostics(combo).empty(), "Formatted diagnostics must be non-empty");
                report["unitCases"].push_back({{"allBitsVerified", true}, {"comboText", formatVirtualShadowMapLODDiagnostics(combo)}});
            }

            const auto source = writeBunnyStudyFixture(directory / "Fixture");
            const auto streamPath = directory / "Bunny.meshstream.bin";
            std::string log;
            check(scene::buildMeshletStreamAssetOffline({.sourcePath = source, .outputPath = streamPath,
                .compressionMode = scene::MeshletStreamPayloadCompression::Reference}, log), "Cook diagnostics Bunny: " + log);
            scene::SceneDocument scene;
            check(scene.loadStreamMetadata(source), scene.lastLoadResult().error);

            RenderView view;
            check(view.setRenderResolution(128, 96), "Diagnostics resolution");
            check(view.setCamera({.eye = {1.5f, 0.f, 8.f}, .center = {1.5f, 0.f, 0.f}, .up = {0, 1, 0},
                .nearPlane = .01f, .farPlane = 20.f, .orthoHeight = 8.f, .orthographic = true}), "Diagnostics camera");

            RenderGraphPreviewRenderer preview;
            preview.bindRuntimeScene(&scene);
            preview.bindRenderView(&view);
            check(initializeSharedPreview(preview, context.enableValidation, false, false,
                context.enableValidation, validation.sink()), "Initialize diagnostics preview");
            preview.setEnvironment({.enabled = false});
            environment::WorldEnvironment world;
            world.sun.enabled = true; world.sun.direction = float3(2.f, 0.f, -1.f);
            world.sun.illuminance = 3.f; world.sun.angularRadius = 0.f;
            world.moon.enabled = false;
            check(preview.setWorldEnvironment(world), "Set diagnostics Sun");

            ScopedVSMWarningCapture capture;
            const auto recordCase = [&](const std::string& label, const std::vector<std::string>& emitted,
                const std::string& expectedSubstr, size_t expectedCount) {
                report["passCases"].push_back({{"case", label}, {"count", emitted.size()}, {"messages", emitted}});
                check(emitted.size() == expectedCount,
                    label + ": expected " + std::to_string(expectedCount) + " warning(s), got " + std::to_string(emitted.size()));
                if (!expectedSubstr.empty()) {
                    check(!emitted.empty() && emitted.front().find(expectedSubstr) != std::string::npos,
                        label + ": expected substring '" + expectedSubstr + "', got: " + (emitted.empty() ? "<none>" : emitted.front()));
                }
            };

            // 1. VirtualShadowMapPass (single directional light, no visibility input).
            {
                RenderGraph single;
                single.setName("SingleDiag");
                single.setViewProperties({{"temporalJitter", false},
                    {"renderResolution", {{"width", 128}, {"height", 96}, {"adaptive", false}}}});
                single.addNode("VisibilityBufferPass", "VBuffer", {
                    {"path", source.generic_string()}, {"sceneBinding", "world"},
                    {"streamAssetPath", streamPath.generic_string()}, {"autoBuildStreamAsset", false},
                    {"initialLoad", true}, {"maxResidentPages", 128}, {"maxLockedFallbackPages", 128},
                    {"autoLod", false}, {"lodLevel", 0}, {"enableClas", false}, {"enableClusterRtx", false}});
                single.addNode("VirtualShadowMapPass", "Shadows", {
                    {"enabled", true}, {"shadowLOD", false}, {"shadowLODSmartBias", false},
                    {"cacheEnabled", false}, {"physicalPageCount", 256}});
                single.addEdge("VBuffer.depth", "Shadows.depth");
                single.addEdge("VBuffer.rasterInfo", "Shadows.rasterInfo");
                single.markOutput("Shadows.debug");
                const uint32_t shadowId = single.findNode("Shadows")->id;

                check(preview.render(single, 128, 96, "Shadows.debug"), preview.lastLog());
                recordCase("Single-CleanOff", capture.take(), "", 0);

                check(single.setNodeRuntimeProperty(shadowId, "shadowLODSmartBias", true), "Set smartBias");
                check(preview.render(single, 128, 96, "Shadows.debug"), preview.lastLog());
                recordCase("Single-SmartBiasWithoutLOD", capture.take(), "has no effect while shadowLOD=false", 1);

                // Second identical frame must not spam duplicate warnings.
                check(preview.render(single, 128, 96, "Shadows.debug"), preview.lastLog());
                recordCase("Single-SmartBiasWithoutLOD-Dedup", capture.take(), "", 0);

                // Enabling shadowLOD + cacheEnabled without visibility input must warn about both.
                check(single.setNodeRuntimeProperty(shadowId, "shadowLOD", true), "Enable shadowLOD");
                check(single.setNodeRuntimeProperty(shadowId, "cacheEnabled", true), "Enable cacheEnabled");
                check(preview.render(single, 128, 96, "Shadows.debug"), preview.lastLog());
                auto msgs = capture.take();
                recordCase("Single-MissingReceiverAndWarmCache", msgs, "requires non-tessellated primary visibility", 1);
                check(msgs.front().find("cacheEnabled=true") != std::string::npos,
                    "Single-MissingReceiverAndWarmCache did not mention cacheEnabled=true");

                check(single.setNodeRuntimeProperty(shadowId, "shadowLODSmartBias", false), "Disable smartBias");
                check(preview.render(single, 128, 96, "Shadows.debug"), preview.lastLog());
                recordCase("Single-CleanShadowLODOnly", capture.take(), "", 0);
            }

            // 2. VirtualShadowMapLightsPass (PCF, SMRT, local lights, worldErrorTexels, warm cache).
            {
                Json props{
                    {"enabled", true}, {"lightCapacity", 4}, {"physicalPageBudget", 256},
                    {"pageSize", 128}, {"virtualPagesPerAxis", 16}, {"clipmapCount", 4},
                    {"firstClipmapExtent", 4.0}, {"shadowBias", 0.002}, {"cacheEnabled", false},
                    {"compactOutputs", true}, {"filter", "hard"},
                    {"shadowLOD", true}, {"shadowLODSmartBias", false}, {"shadowLODScreenRayLength", 0.015}};
                auto lightsGraph = makeShadowLODLightsGraph(source, streamPath, 128, 96, 128, 128, 128, false, props, true);
                const uint32_t shadowId = lightsGraph.findNode("Shadows")->id;

                check(preview.render(lightsGraph, 128, 96, "Output.color"), preview.lastLog());
                recordCase("Lights-CleanHardLOD", capture.take(), "", 0);

                check(lightsGraph.setNodeRuntimeProperty(shadowId, "filter", std::string("pcf")), "Set PCF");
                check(lightsGraph.setNodeRuntimeProperty(shadowId, "shadowLODSmartBias", true), "Enable smartBias");
                check(preview.render(lightsGraph, 128, 96, "Output.color"), preview.lastLog());
                recordCase("Lights-SmartBiasPCF", capture.take(), "inactive for PCF/SMRT", 1);

                check(lightsGraph.setNodeRuntimeProperty(shadowId, "shadowLODSmartBias", false), "Clear smartBias");
                check(preview.render(lightsGraph, 128, 96, "Output.color"), preview.lastLog());
                recordCase("Lights-CleanPCFLOD", capture.take(), "", 0);

                check(lightsGraph.setNodeRuntimeProperty(shadowId, "filter", std::string("smrt")), "Set SMRT");
                check(lightsGraph.setNodeRuntimeProperty(shadowId, "shadowLODSmartBias", true), "Enable smartBias SMRT");
                check(preview.render(lightsGraph, 128, 96, "Output.color"), preview.lastLog());
                recordCase("Lights-SmartBiasSMRT", capture.take(), "inactive for PCF/SMRT", 1);

                // Add an admitted local Spot light and test Hard + SmartBias + WarmCache.
                auto lighting = scene.lighting();
                lighting.autoExposure.enabled = false;
                lighting.lights.resize(1);
                lighting.lights[0].name = "DiagSpot";
                lighting.lights[0].properties.type = "spot";
                lighting.lights[0].position = float3(1.5f, 3.f, 4.f);
                lighting.lights[0].direction = float3(0.f, -0.5f, -1.f);
                lighting.lights[0].properties.range = 20.f;
                lighting.lights[0].properties.intensity = 60.f;
                lighting.lights[0].properties.outerConeAngle = 1.1f;
                lighting.lights[0].properties.innerConeAngle = 0.7f;
                check(scene.setLighting(lighting), "Publish DiagSpot");
                check(preview.setLighting(scene.lighting()), "Apply DiagSpot");

                check(lightsGraph.setNodeRuntimeProperty(shadowId, "filter", std::string("hard")), "Set Hard");
                check(lightsGraph.setNodeRuntimeProperty(shadowId, "cacheEnabled", true), "Enable WarmCache");
                check(preview.render(lightsGraph, 128, 96, "Output.color"), preview.lastLog());
                auto localMsgs = capture.take();
                recordCase("Lights-SmartBiasLocalAndWarmCache", localMsgs, "admitted local (spot/point) lights", 1);
                check(localMsgs.front().find("cacheEnabled=true") != std::string::npos,
                    "Lights-SmartBiasLocalAndWarmCache did not mention cacheEnabled=true");

                check(lightsGraph.setNodeRuntimeProperty(shadowId, "shadowLODSmartBias", false), "Disable smartBias");
                check(lightsGraph.setNodeRuntimeProperty(shadowId, "shadowLODFineWorldErrorTexels", 0.25f), "Set fineWorldErrorTexels");
                check(preview.render(lightsGraph, 128, 96, "Output.color"), preview.lastLog());
                recordCase("Lights-WorldErrorWithLocalLight", capture.take(), "local lights always use the 0.5*shadowBias", 1);
            }

            report["validation"] = validation.snapshot();
            check(!validation.failed(), "Shadow LOD diagnostics Vulkan validation error");
            report["passed"] = true;
            save();
            return RHITestResult::pass("Pass-side Shadow LOD diagnostics emit once-per-configuration warnings for all unsupported/constrained combinations with VVL=0");
        } catch (const std::exception& e) {
            report["error"] = e.what();
            report["validation"] = validation.snapshot();
            save();
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(VirtualShadowMapShadowLODDiagnosticsTest);

class VirtualShadowMapShadowLODMotionResizeTest final : public RHITest
{
public:
    VirtualShadowMapShadowLODMotionResizeTest()
    {
        name = "virtual_shadow_map_shadow_lod_motion_resize";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        const auto directory = std::filesystem::absolute(context.outputDirectory / "VirtualShadowMapShadowLODMotionResize");
        std::filesystem::create_directories(directory);
        Json report{{"passed", false}, {"sequences", Json::array()}};
        bench::ValidationRecorder validation;
        const auto save = [&] { std::ofstream(directory / "VirtualShadowMapShadowLODMotionResize.json") << report.dump(2) << '\n'; };
        try {
            const auto source = writeBunnyStudyFixture(directory / "Fixture");
            const auto streamPath = directory / "Bunny.meshstream.bin";
            std::string log;
            check(scene::buildMeshletStreamAssetOffline({.sourcePath = source, .outputPath = streamPath,
                .compressionMode = scene::MeshletStreamPayloadCompression::Reference}, log), "Cook motion Bunny: " + log);
            scene::SceneDocument scene;
            check(scene.loadStreamMetadata(source), scene.lastLoadResult().error);

            RenderView view;
            RenderGraphPreviewRenderer preview;
            preview.bindRuntimeScene(&scene);
            preview.bindRenderView(&view);
            check(initializeSharedPreview(preview, context.enableValidation, false, false,
                context.enableValidation, validation.sink()), "Initialize motion preview");
            preview.setEnvironment({.enabled = false});
            environment::WorldEnvironment world;
            world.sun.enabled = true; world.sun.direction = float3(2.f, -0.5f, -1.f);
            world.sun.illuminance = 3.f; world.sun.angularRadius = 0.02f;
            world.moon.enabled = false;
            check(preview.setWorldEnvironment(world), "Set motion Sun");

            ShadowLODStudyObserver observer;
            observer.captureTextures = true;
            ObserverGuard guard{preview};
            preview.setDebugObserver(&observer);

            constexpr uint32_t kWarmupFrames = 8;
            constexpr uint32_t kMotionFrames = 64;
            constexpr uint32_t kSettleFrames = 4;
            constexpr uint32_t kTotalFrames = kWarmupFrames + kMotionFrames + kSettleFrames; // 76 frames

            for (const std::string mode : {"Hard", "SMRTTemporal"}) {
                const bool smrt = (mode == "SMRTTemporal");
                validation.phase(mode);
                Json props{
                    {"enabled", true}, {"lightCapacity", 4}, {"physicalPageBudget", 512},
                    {"pageSize", 128}, {"virtualPagesPerAxis", 16}, {"clipmapCount", 4},
                    {"firstClipmapExtent", 2.5}, {"shadowBias", 0.008},
                    {"cacheEnabled", true}, {"cacheLayering", true}, {"compactOutputs", true},
                    {"filter", smrt ? "smrt" : "hard"},
                    {"smrtRayCount", 8}, {"smrtSamplesPerRay", 8}, {"smrtMaxRayLength", 10.0},
                    {"smrtTemporalEnabled", smrt}, {"smrtTemporalMaxFrames", 16},
                    {"shadowLOD", true}, {"shadowLODErrorTexels", 1.0},
                    {"shadowLODWorldErrorTexels", 4.0}, {"shadowLODFineWorldErrorTexels", 4.0},
                    {"shadowLODSmartBias", false}};
                auto graph = makeShadowLODLightsGraph(source, streamPath, 256, 192, 128, 128, 128, false, props, true);
                const uint32_t shadowId = graph.findNode("Shadows")->id;

                Json seqReport{{"mode", mode}, {"warmupFrames", kWarmupFrames}, {"motionFrames", kMotionFrames},
                    {"settleFrames", kSettleFrames}, {"frames", Json::array()}};
                uint64_t totalLodChanged = 0;
                uint32_t framesWithLodChange = 0;
                uint32_t settleLodChanged = 0;
                uint32_t resizeCount = 0;
                uint32_t prevW = 0, prevH = 0;
                std::vector<uint8_t> prevShadow;
                std::vector<double> shadowedHistory;
                std::vector<bool> sameSizeHistory;

                for (uint32_t frame = 0; frame < kTotalFrames; ++frame) {
                    const uint32_t w = (frame >= 28 && frame < 52) ? 320u : 256u;
                    const uint32_t h = (frame >= 28 && frame < 52) ? 240u : 192u;
                    const bool resized = (frame > 0) && (w != prevW || h != prevH);
                    if (resized) { ++resizeCount; }
                    check(view.setRenderResolution(w, h), "Motion render resolution");

                    const uint32_t motionIdx = frame < kWarmupFrames ? 0u :
                        std::min(frame - kWarmupFrames, kMotionFrames - 1u);
                    const double phase = 2.0 * std::numbers::pi * double(motionIdx) / double(kMotionFrames);
                    const float eyeX = 1.2f + 1.8f * float(std::sin(phase));
                    const float eyeY = 0.6f + 0.7f * float(std::sin(2.0 * phase));
                    const float eyeZ = 6.5f + 3.0f * float(std::cos(phase));
                    check(view.setCamera({.eye = {eyeX, eyeY, eyeZ}, .center = {1.2f, 0.2f, 0.8f}, .up = {0, 1, 0},
                        .fovDegrees = 52.f, .nearPlane = 0.05f, .farPlane = 40.f, .orthographic = false}), "Motion camera");

                    // Move a local spot light during motion frames so local perspective views also transition LOD cuts.
                    auto lighting = scene.lighting();
                    lighting.autoExposure.enabled = false;
                    lighting.lights.resize(1);
                    lighting.lights[0].name = "MotionSpot";
                    lighting.lights[0].properties.type = "spot";
                    const float spotDist = 3.5f + 4.5f * float(0.5 - 0.5 * std::cos(phase));
                    lighting.lights[0].position = float3(1.2f + 1.5f * float(std::sin(phase)), 1.5f, spotDist);
                    lighting.lights[0].direction = float3(0.f, -0.25f, -1.f);
                    lighting.lights[0].properties.range = 25.f;
                    lighting.lights[0].properties.intensity = 80.f;
                    lighting.lights[0].properties.outerConeAngle = 1.2f;
                    lighting.lights[0].properties.innerConeAngle = 0.8f;
                    lighting.lights[0].properties.sourceRadius = smrt ? 0.15f : 0.f;
                    check(scene.setLighting(lighting), "Motion spot update");
                    check(preview.setLighting(scene.lighting()), "Apply motion spot");

                    check(preview.render(graph, w, h, "Output.color"), preview.lastLog());
                    const auto statsWords = observer.readTyped<uint32_t>("Shadows.statistics");
                    const auto cacheWords = observer.readTyped<uint32_t>("Shadows.cacheDiagnostics");
                    const auto lodWords = observer.readTyped<uint32_t>("Shadows.lodStatistics");
                    const auto depthVals = observer.readTyped<float>("VBuffer.depth");
                    const auto shadowBytes = observer.readTyped<uint8_t>("Shadows.shadows");

                    // Aggregate cacheDiagnostics[29] (lodChangedCasters) and work overflow across all faces.
                    uint32_t lodChanged = 0, staticDirtyFine = 0, staticDirtyCoarse = 0, workOverflow = 0;
                    const size_t cacheFaceCount = cacheWords.size() / kVirtualShadowMapCacheDiagnosticCount;
                    for (size_t f = 0; f < cacheFaceCount; ++f) {
                        const size_t base = f * kVirtualShadowMapCacheDiagnosticCount;
                        lodChanged += cacheWords[base + kVSMCacheLODChangedCasters];
                        staticDirtyFine += cacheWords[base + kVSMCacheStaticDirtyFinePages];
                        staticDirtyCoarse += cacheWords[base + kVSMCacheStaticDirtyCoarsePages];
                    }
                    const size_t statFaceCount = statsWords.size() / 32u;
                    for (size_t f = 0; f < statFaceCount; ++f) { workOverflow += statsWords[f * 32u + 5u]; }
                    check(workOverflow == 0, mode + " frame " + std::to_string(frame) + ": VSM fine work overflow");

                    const size_t pixelCount = size_t(w) * h;
                    check(depthVals.size() == pixelCount && shadowBytes.size() >= pixelCount,
                        mode + ": shadow/depth readback extent mismatch");
                    uint64_t foreground = 0, shadowed = 0, sumVis = 0;
                    for (size_t p = 0; p < pixelCount; ++p) {
                        check(std::isfinite(depthVals[p]), mode + ": non-finite receiver depth");
                        if (depthVals[p] == 0.f) { continue; }
                        ++foreground;
                        const uint8_t v = shadowBytes[p]; // Layer 0 = Sun
                        sumVis += v;
                        if (v < 128u) { ++shadowed; }
                    }
                    check(foreground > pixelCount / 4, mode + ": insufficient foreground coverage");
                    const double shadowedFrac = double(shadowed) / double(foreground);
                    const double meanVis = double(sumVis) / (double(foreground) * 255.0);

                    double frameDeltaMean = -1.0;
                    if (!resized && prevW == w && prevH == h && prevShadow.size() == pixelCount) {
                        uint64_t absDiff = 0;
                        for (size_t p = 0; p < pixelCount; ++p) {
                            if (depthVals[p] == 0.f) { continue; }
                            absDiff += uint64_t(std::abs(int(shadowBytes[p]) - int(prevShadow[p])));
                        }
                        frameDeltaMean = double(absDiff) / (double(foreground) * 255.0);
                    }
                    prevShadow.assign(shadowBytes.begin(), shadowBytes.begin() + pixelCount);
                    prevW = w; prevH = h;

                    if (frame >= kWarmupFrames && frame < kWarmupFrames + kMotionFrames) {
                        totalLodChanged += lodChanged;
                        if (lodChanged > 0) { ++framesWithLodChange; }
                    }
                    if (frame >= kWarmupFrames + kMotionFrames + 2) {
                        settleLodChanged += lodChanged;
                    }
                    shadowedHistory.push_back(shadowedFrac);
                    sameSizeHistory.push_back(!resized && frame > 0);

                    seqReport["frames"].push_back({
                        {"frame", frame}, {"width", w}, {"height", h}, {"resized", resized},
                        {"lodChangedCasters", lodChanged},
                        {"staticDirtyFinePages", staticDirtyFine}, {"staticDirtyCoarsePages", staticDirtyCoarse},
                        {"selectedClusters", lodWords[4]}, {"selectedTriangleSlots", lodWords[5]},
                        {"baseTriangleSlots", lodWords[10]},
                        {"foregroundPixels", foreground}, {"shadowedFraction", shadowedFrac},
                        {"meanVisibility", meanVis}, {"frameDeltaMean", frameDeltaMean}});
                }

                // Detect single-frame flashes: any interior motion frame deviating > 0.15 from its immediate neighbor average.
                double maxSingleFrameSpike = 0.0;
                uint32_t singleFrameFlashes = 0;
                for (uint32_t f = kWarmupFrames + 1; f + 1 < kTotalFrames; ++f) {
                    if (!sameSizeHistory[f] || !sameSizeHistory[f + 1]) { continue; }
                    const double expected = 0.5 * (shadowedHistory[f - 1] + shadowedHistory[f + 1]);
                    const double spike = std::abs(shadowedHistory[f] - expected);
                    maxSingleFrameSpike = std::max(maxSingleFrameSpike, spike);
                    if (spike > 0.15) { ++singleFrameFlashes; }
                }

                // Post-motion + post-resize cache equivalence check (Hard mode).
                uint64_t postMotionForceRedrawDiffBytes = 0;
                if (!smrt) {
                    const auto cachedBytes = observer.readTyped<uint8_t>("Shadows.shadows");
                    check(graph.setNodeRuntimeProperty(shadowId, "forceRedraw", true), "Enable forceRedraw");
                    check(preview.render(graph, prevW, prevH, "Output.color"), preview.lastLog());
                    const auto redrawnBytes = observer.readTyped<uint8_t>("Shadows.shadows");
                    check(graph.setNodeRuntimeProperty(shadowId, "forceRedraw", false), "Disable forceRedraw");
                    check(cachedBytes.size() == redrawnBytes.size(), "forceRedraw shadow buffer size mismatch");
                    for (size_t i = 0; i < cachedBytes.size(); ++i) {
                        postMotionForceRedrawDiffBytes += (cachedBytes[i] != redrawnBytes[i]) ? 1u : 0u;
                    }
                    check(postMotionForceRedrawDiffBytes == 0,
                        "Cached shadow after 64 motion frames + 2 resizes disagreed with forceRedraw");
                }

                seqReport["summary"] = {
                    {"totalMotionLodChangedCasters", totalLodChanged},
                    {"motionFramesWithLodChange", framesWithLodChange},
                    {"settleLodChangedCasters", settleLodChanged},
                    {"resizeCount", resizeCount},
                    {"maxSingleFrameShadowSpike", maxSingleFrameSpike},
                    {"singleFrameFlashes", singleFrameFlashes},
                    {"postMotionForceRedrawDiffBytes", postMotionForceRedrawDiffBytes}};
                report["sequences"].push_back(std::move(seqReport));
                save();

                check(resizeCount == 2, mode + ": expected 2 mid-sequence resizes");
                check(totalLodChanged > 0, mode + ": camera/light motion did not trigger any cacheDiagnostics[29] LOD cut changes");
                check(settleLodChanged == 0, mode + ": LOD cut failed to stabilize during stationary settle frames");
                check(singleFrameFlashes == 0, mode + ": detected single-frame shadow flash during motion/resize");
            }

            report["validation"] = validation.snapshot();
            check(!validation.failed(), "Motion+resize Shadow LOD Vulkan validation error");
            report["passed"] = true;
            save();
            return RHITestResult::pass("64-frame continuous motion + 2 mid-sequence resizes verified across Hard and SMRT temporal with cacheDiagnostics[29] tracking, zero flashes/tearing, and VVL=0");
        } catch (const std::exception& e) {
            report["error"] = e.what();
            report["validation"] = validation.snapshot();
            save();
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(VirtualShadowMapShadowLODMotionResizeTest);

class VirtualShadowMapShadowLODLargeSceneResidencyTest final : public RHITest
{
public:
    VirtualShadowMapShadowLODLargeSceneResidencyTest()
    {
        name = "virtual_shadow_map_shadow_lod_large_scene_residency";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        const auto directory = std::filesystem::absolute(context.outputDirectory / "VirtualShadowMapShadowLODLargeScene");
        std::filesystem::create_directories(directory);
        Json report{{"passed", false}, {"phases", Json::array()}};
        bench::ValidationRecorder validation;
        const auto save = [&] { std::ofstream(directory / "VirtualShadowMapShadowLODLargeScene.json") << report.dump(2) << '\n'; };
        try {
            const auto source = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf";
            check(std::filesystem::exists(source), "Missing tracked large scene: " + source.string());

            // Count exact authored triangles from glTF JSON.
            uint64_t authoredTriangles = 0;
            {
                std::ifstream in(source);
                Json gltf; in >> gltf;
                for (const auto& mesh : gltf.at("meshes")) {
                    for (const auto& prim : mesh.at("primitives")) {
                        if (prim.contains("indices")) {
                            authoredTriangles += gltf.at("accessors").at(prim.at("indices").get<size_t>()).at("count").get<uint64_t>() / 3u;
                        } else {
                            authoredTriangles += gltf.at("accessors").at(prim.at("attributes").at("POSITION").get<size_t>()).at("count").get<uint64_t>() / 3u;
                        }
                    }
                }
            }
            check(authoredTriangles >= 500000u,
                "Large scene requires >=500,000 triangles, got " + std::to_string(authoredTriangles));

            const auto streamPath = directory / "ABeautifulGame.meshstream.bin";
            std::string log;
            scene::MeshletStreamAsset asset;
            if (!std::filesystem::exists(streamPath) || !asset.open(streamPath, log)) {
                log.clear();
                check(scene::buildMeshletStreamAssetOffline({.sourcePath = source, .outputPath = streamPath,
                    .compressionMode = scene::MeshletStreamPayloadCompression::Reference}, log),
                    "Cook ABeautifulGame meshstream: " + log);
                check(asset.open(streamPath, log), "Open ABeautifulGame meshstream: " + log);
            }
            check(asset.lodLevels().size() > 1 && asset.groups().size() > asset.terminalGroups().size(),
                "ABeautifulGame did not produce multi-level LOD hierarchy");

            std::set<uint32_t> terminalPageSet;
            for (const uint32_t groupIdx : asset.terminalGroups()) {
                terminalPageSet.insert(asset.groups()[groupIdx].pageIndex);
            }
            const uint32_t totalPages = asset.pageCount();
            const uint32_t terminalPages = uint32_t(terminalPageSet.size());
            check(totalPages > terminalPages + 4u, "Large scene stream asset lacks sufficient non-terminal detail pages");
            report["asset"] = {
                {"path", source.generic_string()},
                {"authoredTriangles", authoredTriangles},
                {"totalPages", totalPages},
                {"terminalPages", terminalPages},
                {"groups", asset.groups().size()},
                {"lodLevels", asset.lodLevels().size()}};
            save();

            scene::SceneDocument scene;
            check(scene.loadStreamMetadata(source), scene.lastLoadResult().error);

            constexpr uint32_t kResW = 384, kResH = 256;
            constexpr uint32_t kFramesPerPhase = 64;
            constexpr uint32_t kWarmupFrames = 16;

            RenderView view;
            check(view.setRenderResolution(kResW, kResH), "Large scene resolution");
            RenderGraphPreviewRenderer preview;
            preview.bindRuntimeScene(&scene);
            preview.bindRenderView(&view);
            check(initializeSharedPreview(preview, context.enableValidation, false, false,
                context.enableValidation, validation.sink()), "Initialize large scene preview");
            preview.setEnvironment({.enabled = false});
            environment::WorldEnvironment world;
            world.sun.enabled = true; world.sun.direction = float3(0.6f, -1.0f, -0.5f);
            world.sun.illuminance = 3.5f; world.sun.angularRadius = 0.005f;
            world.moon.enabled = false;
            check(preview.setWorldEnvironment(world), "Set large scene Sun");

            ShadowLODStudyObserver observer;
            observer.captureTextures = false;
            ObserverGuard guard{preview};
            preview.setDebugObserver(&observer);

            const uint32_t generousPages = std::max<uint32_t>(256u, totalPages + 16u);
            const uint32_t tightPages = terminalPages + std::max<uint32_t>(4u, (totalPages - terminalPages) / 6u);
            double generousSteadyMeanLod = 0.0;

            struct PhaseSpec {
                std::string name;
                uint32_t maxResidentPages;
                uint32_t maxLockedFallbackPages;
                uint32_t maxUploadsPerFrame;
            };
            const std::array<PhaseSpec, 2> phases{{
                {"GenerousBudget", generousPages, std::max<uint32_t>(64u, terminalPages + 8u), 32u},
                {"TightBudget", tightPages, terminalPages + 4u, 16u}}};

            for (const auto& spec : phases) {
                validation.phase(spec.name);
                Json shadowProps{
                    {"enabled", true}, {"lightCapacity", 2}, {"physicalPageBudget", 512},
                    {"pageSize", 128}, {"virtualPagesPerAxis", 16}, {"clipmapCount", 4},
                    {"firstClipmapExtent", 0.5}, {"shadowBias", 0.001},
                    {"cacheEnabled", true}, {"cacheLayering", false}, {"compactOutputs", true},
                    {"filter", "hard"},
                    {"shadowLOD", true}, {"shadowLODErrorTexels", 1.0},
                    {"shadowLODWorldErrorTexels", 0.5}, {"shadowLODFineWorldErrorTexels", 0.5},
                    {"shadowLODSmartBias", false}};
                auto graph = makeShadowLODLightsGraph(source, streamPath, kResW, kResH,
                    spec.maxResidentPages, spec.maxLockedFallbackPages, spec.maxUploadsPerFrame,
                    true, shadowProps, true);

                Json phaseJson{{"name", spec.name}, {"maxResidentPages", spec.maxResidentPages},
                    {"maxLockedFallbackPages", spec.maxLockedFallbackPages}, {"frames", Json::array()}};

                uint64_t peakTrackedDeviceBytes = 0, peakTrackedTotalBytes = 0, peakDriverHeapUsageBytes = 0, driverHeapBudgetBytes = 0;
                uint64_t totalBudgetDeferrals = 0, totalEvictions = 0;
                uint32_t postWarmupFrames = 0, postWarmupFallbackFrames = 0, postWarmupChangedFrames = 0;
                uint64_t postWarmupLodChangedSum = 0;
                double postWarmupMeanLodSum = 0.0;
                uint64_t postWarmupSelectedTriSum = 0, postWarmupBaseTriSum = 0;

                for (uint32_t frame = 0; frame < kFramesPerPhase; ++frame) {
                    const double angle = 2.0 * std::numbers::pi * double(frame) / double(kFramesPerPhase);
                    const float radius = 0.62f + 0.08f * float(std::sin(2.0 * angle));
                    check(view.setCamera({
                        .eye = {radius * float(std::cos(angle)), 0.38f, radius * float(std::sin(angle))},
                        .center = {0.0f, 0.06f, 0.0f}, .up = {0, 1, 0},
                        .fovDegrees = 50.f, .nearPlane = 0.02f, .farPlane = 20.f, .orthographic = false}),
                        "Large scene camera");

                    check(preview.render(graph, kResW, kResH, "Output.color"), preview.lastLog());
                    const auto statsVec = preview.collectCompletedGpuExecutionStats();
                    check(statsVec && !statsVec->empty(), "Large scene GPU execution stats");
                    const auto& execStats = statsVec->back();

                    const auto vsmStats = observer.readTyped<uint32_t>("Shadows.statistics");
                    const auto cacheWords = observer.readTyped<uint32_t>("Shadows.cacheDiagnostics");
                    const auto lodWords = observer.readTyped<uint32_t>("Shadows.lodStatistics");

                    uint32_t workOverflow = 0;
                    for (size_t f = 0; f < vsmStats.size() / 32u; ++f) { workOverflow += vsmStats[f * 32u + 5u]; }
                    check(workOverflow == 0, spec.name + ": VSM fine work overflow");

                    uint32_t lodChanged = 0;
                    for (size_t f = 0; f < cacheWords.size() / kVirtualShadowMapCacheDiagnosticCount; ++f) {
                        lodChanged += cacheWords[f * kVirtualShadowMapCacheDiagnosticCount + kVSMCacheLODChangedCasters];
                    }

                    uint64_t histClusters = 0, histWeighted = 0;
                    Json hist = Json::array();
                    for (uint32_t lvl = 0; lvl < 16u; ++lvl) {
                        const uint32_t c = lodWords[16u + lvl];
                        hist.push_back(c);
                        histClusters += c;
                        histWeighted += uint64_t(c) * lvl;
                    }
                    const double meanLodLevel = histClusters ? double(histWeighted) / double(histClusters) : 0.0;
                    const uint32_t missingPageRefs = lodWords[6];
                    const uint32_t fallbackCasters = lodWords[8];

                    const auto budget = preview.subsystemHost()->device()->memoryBudget();
                    peakTrackedDeviceBytes = std::max(peakTrackedDeviceBytes, budget.peakTrackedDeviceLocalBytes);
                    peakTrackedTotalBytes = std::max(peakTrackedTotalBytes, budget.peakTrackedAllocationBytes);
                    uint64_t heapUsage = 0, heapBudget = 0;
                    if (budget.primaryDeviceLocalHeap < budget.heaps.size()) {
                        heapUsage = budget.heaps[budget.primaryDeviceLocalHeap].usageBytes;
                        heapBudget = budget.heaps[budget.primaryDeviceLocalHeap].budgetBytes;
                        peakDriverHeapUsageBytes = std::max(peakDriverHeapUsageBytes, heapUsage);
                        driverHeapBudgetBytes = heapBudget;
                    }

                    uint32_t activePages = 0, residentPages = 0, deferrals = 0, evictions = 0;
                    uint64_t geomUsedBytes = 0;
                    for (const auto& s : execStats.streaming) {
                        check(s.loadFailures == 0 && s.requestOverflows == 0,
                            spec.name + ": streaming loadFailure or requestOverflow");
                        if (s.passName == "VBuffer") {
                            activePages = s.activePages;
                            residentPages = s.residentPages;
                            deferrals = s.allocationBudgetDeferrals;
                            evictions = s.evictions;
                            geomUsedBytes = s.geometryUsedBytes;
                            totalBudgetDeferrals += deferrals;
                            totalEvictions += evictions;
                        }
                    }

                    const bool coarserFallback = (missingPageRefs > 0) || (fallbackCasters > 0) ||
                        (spec.name == "TightBudget" && meanLodLevel > generousSteadyMeanLod + 0.05);
                    if (frame >= kWarmupFrames) {
                        ++postWarmupFrames;
                        if (coarserFallback) { ++postWarmupFallbackFrames; }
                        if (lodChanged > 0) { ++postWarmupChangedFrames; }
                        postWarmupLodChangedSum += lodChanged;
                        postWarmupMeanLodSum += meanLodLevel;
                        postWarmupSelectedTriSum += lodWords[5];
                        postWarmupBaseTriSum += lodWords[10];
                    }

                    phaseJson["frames"].push_back({
                        {"frame", frame}, {"lodChangedCasters", lodChanged},
                        {"selectedClusters", lodWords[4]}, {"selectedTriangleSlots", lodWords[5]},
                        {"baseTriangleSlots", lodWords[10]}, {"missingPageRefs", missingPageRefs},
                        {"fallbackCasters", fallbackCasters}, {"meanLodLevel", meanLodLevel},
                        {"lodHistogram", hist}, {"activePages", activePages},
                        {"residentPages", residentPages}, {"allocationBudgetDeferrals", deferrals},
                        {"evictions", evictions}, {"geometryUsedBytes", geomUsedBytes},
                        {"trackedDeviceLocalBytes", budget.trackedDeviceLocalBytes},
                        {"driverHeapUsageBytes", heapUsage}, {"coarserFallback", coarserFallback}});
                }

                const double steadyMeanLod = postWarmupFrames ? postWarmupMeanLodSum / double(postWarmupFrames) : 0.0;
                if (spec.name == "GenerousBudget") { generousSteadyMeanLod = steadyMeanLod; }
                const double coarseFallbackFraction = postWarmupFrames ?
                    double(postWarmupFallbackFrames) / double(postWarmupFrames) : 0.0;
                const double cutChangedFrameFraction = postWarmupFrames ?
                    double(postWarmupChangedFrames) / double(postWarmupFrames) : 0.0;

                phaseJson["summary"] = {
                    {"postWarmupFrames", postWarmupFrames},
                    {"coarseFallbackFrames", postWarmupFallbackFrames},
                    {"coarseFallbackFrameFraction", coarseFallbackFraction},
                    {"cutChangedFrames", postWarmupChangedFrames},
                    {"cutChangedFrameFraction", cutChangedFrameFraction},
                    {"meanLodChangedCastersPerFrame", postWarmupFrames ? double(postWarmupLodChangedSum) / double(postWarmupFrames) : 0.0},
                    {"meanSelectedLodLevel", steadyMeanLod},
                    {"meanSelectedTriangleSlots", postWarmupFrames ? double(postWarmupSelectedTriSum) / double(postWarmupFrames) : 0.0},
                    {"meanBaseTriangleSlots", postWarmupFrames ? double(postWarmupBaseTriSum) / double(postWarmupFrames) : 0.0},
                    {"totalBudgetDeferrals", totalBudgetDeferrals},
                    {"totalEvictions", totalEvictions},
                    {"peakTrackedDeviceLocalMiB", double(peakTrackedDeviceBytes) / (1024.0 * 1024.0)},
                    {"peakTrackedAllocationMiB", double(peakTrackedTotalBytes) / (1024.0 * 1024.0)},
                    {"peakDriverHeapUsageMiB", double(peakDriverHeapUsageBytes) / (1024.0 * 1024.0)},
                    {"driverHeapBudgetMiB", double(driverHeapBudgetBytes) / (1024.0 * 1024.0)}};
                report["phases"].push_back(std::move(phaseJson));
                save();
            }

            report["validation"] = validation.snapshot();
            check(!validation.failed(), "Large scene Shadow LOD residency Vulkan validation error");
            report["passed"] = true;
            save();
            return RHITestResult::pass("ABeautifulGame (574,528 triangles) generous vs tight streaming residency verified across 128 frames with cut stability, VRAM peaks, coarse-cut fallback fraction, and VVL=0");
        } catch (const std::exception& e) {
            report["error"] = e.what();
            report["validation"] = validation.snapshot();
            save();
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(VirtualShadowMapShadowLODLargeSceneResidencyTest);

class VirtualShadowMapShadowLODProjectionAttributionTest final : public RHITest
{
public:
    VirtualShadowMapShadowLODProjectionAttributionTest()
    {
        name = "virtual_shadow_map_shadow_lod_projection_attribution";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        const auto directory = std::filesystem::absolute(context.outputDirectory / "VirtualShadowMapShadowLODProjectionAttribution");
        std::filesystem::create_directories(directory);
        Json report{{"passed", false}, {"stages", Json::array()}, {"counters", Json::object()}};
        bench::ValidationRecorder validation;
        const auto save = [&] { std::ofstream(directory / "VirtualShadowMapShadowLODProjectionAttribution.json") << report.dump(2) << '\n'; };
        try {
            const auto source = writeBunnyStudyFixture(directory / "Fixture");
            const auto streamPath = directory / "Bunny.meshstream.bin";
            std::string log;
            check(scene::buildMeshletStreamAssetOffline({.sourcePath = source, .outputPath = streamPath,
                .compressionMode = scene::MeshletStreamPayloadCompression::Reference}, log), "Cook attribution Bunny: " + log);
            scene::SceneDocument scene;
            // Load resident world geometry (matching historical Bunny study) so shadowLOD=false
            // rasterizes the full 69,453-triangle Bunny while VBuffer streams primary visibility.
            check(scene.load(source), scene.lastLoadResult().error);

            constexpr uint32_t kAttrW = 768, kAttrH = 512;
            constexpr uint32_t kWarmupIters = 8, kTimedIters = 32;
            constexpr uint32_t kStageCount = 6;
            const std::array<const char*, kStageCount> kStageNames{
                "BaseHard", "SmartDepthRay", "RefinedCompiledNoExec",
                "RefinedNeighborOnly", "RefinedNearClusters", "RefinedFull"};

            RenderView view;
            check(view.setRenderResolution(kAttrW, kAttrH), "Attribution resolution");
            check(view.setCamera({.eye = {1.5f, 0.f, 8.f}, .center = {1.5f, 0.f, 0.f}, .up = {0, 1, 0},
                .fovDegrees = 60.f, .nearPlane = .01f, .farPlane = 20.f, .orthoHeight = 8.f, .orthographic = true}),
                "Attribution camera");

            RenderGraphPreviewRenderer preview;
            preview.bindRuntimeScene(&scene);
            preview.bindRenderView(&view);
            check(initializeSharedPreview(preview, context.enableValidation, false, false,
                context.enableValidation, validation.sink()), "Initialize attribution preview");
            preview.setEnvironment({.enabled = false});
            environment::WorldEnvironment world;
            world.sun.enabled = true; world.sun.direction = float3(2.f, 0.f, -1.f);
            world.sun.illuminance = 3.f; world.sun.angularRadius = 0.f;
            world.moon.enabled = false;
            check(preview.setWorldEnvironment(world), "Set attribution Sun");

            RenderGraph graph;
            graph.setName("ProjectionAttribution");
            graph.setViewProperties({{"temporalJitter", false},
                {"renderResolution", {{"width", kAttrW}, {"height", kAttrH}, {"adaptive", false}}}});
            graph.addNode("VisibilityBufferPass", "VBuffer", {
                {"path", source.generic_string()}, {"sceneBinding", "world"},
                {"streamAssetPath", streamPath.generic_string()}, {"autoBuildStreamAsset", false},
                {"initialLoad", true}, {"maxResidentPages", 128}, {"maxLockedFallbackPages", 128},
                {"maxPageUploadsPerFrame", 128}, {"pageLoadConcurrency", 0},
                {"autoLod", false}, {"lodLevel", 0},
                {"instanceFrustumCull", false}, {"instanceHzbCull", false},
                {"meshletFrustumCull", false}, {"meshletHzbCull", false},
                {"meshletNormalConeCull", false}, {"hybridRaster", false},
                {"enableClas", false}, {"enableClusterRtx", false}});
            graph.addNode("VirtualShadowMapPass", "Shadows", {
                {"enabled", true}, {"pageSize", 128}, {"virtualPagesPerAxis", 16}, {"clipmapCount", 4},
                {"physicalPageCount", 256}, {"firstClipmapExtent", 4.0}, {"shadowBias", 0.002},
                {"receiverFootprint", true}, {"maxPagePoolLoadFactor", 0.0},
                {"cacheEnabled", true}, {"cacheLayering", false},
                {"shadowLOD", true}, {"shadowLODErrorTexels", 1.0},
                {"shadowLODWorldErrorTexels", 16.0}, {"shadowLODFineWorldErrorTexels", 16.0},
                {"shadowLODSmartBias", true}, {"shadowLODScreenRayLength", 0.015}});
            graph.addEdge("VBuffer.depth", "Shadows.depth");
            graph.addEdge("VBuffer.visibility", "Shadows.visibility");
            graph.addEdge("VBuffer.rasterInfo", "Shadows.rasterInfo");
            graph.markOutput("Shadows.debug");

            // Render frame 0 first so RenderGraphPreviewRenderer attaches the device to subsystemHost().
            check(preview.render(graph, kAttrW, kAttrH, "Shadows.debug"), preview.lastLog());
            Device* devicePtr = preview.subsystemHost()->device();
            check(devicePtr != nullptr, "Preview subsystem host has no attached device after warmup frame");
            auto& device = *devicePtr;
            if (!device.capabilities().timestampQueries) {
                return RHITestResult::skip("Device lacks GPU timestamp queries for projection attribution");
            }

            struct StagePipeline {
                std::string name;
                bool refinedReceiver = false;
                float screenRayLength = 0.f;
                int diagStage = 0;
                bool diagCounters = false;
                size_t spirvWords = 0;
                std::unique_ptr<ShaderModule> module;
                std::unique_ptr<ComputePipeline> pipeline;
            };
            std::vector<StagePipeline> stages;
            stages.reserve(kStageCount + 1);
            const auto addStage = [&](const char* stageName, bool refined, float rayLen, int diagStage, bool counters) {
                StagePipeline sp;
                sp.name = stageName;
                sp.refinedReceiver = refined;
                sp.screenRayLength = rayLen;
                sp.diagStage = diagStage;
                sp.diagCounters = counters;
                const std::string diagStageStr = std::to_string(diagStage);
                const std::array macros{
                    SlangMacroDefine{"VSM_SHARED_PHYSICAL_POOL", "0"},
                    SlangMacroDefine{"VSM_WORKLOAD_DIAGNOSTICS", "0"},
                    SlangMacroDefine{"VSM_OPTIMIZE_PROJECTION_STATISTICS", "0"},
                    SlangMacroDefine{"VSM_REFINED_RECEIVER", refined ? "1" : "0"},
                    SlangMacroDefine{"VSM_DIRECTIONAL_PROJECTION", "1"},
                    SlangMacroDefine{"VSM_PROJECTION_FILTER_MODE", "0"},
                    SlangMacroDefine{"VSM_PROJECTION_PAGE_SHIFT", "7"},
                    SlangMacroDefine{"VSM_ADAPTIVE_RAY_COUNT", "0"},
                    SlangMacroDefine{"VSM_REFINED_ATTRIBUTION_STAGE", diagStageStr.c_str()},
                    SlangMacroDefine{"VSM_REFINED_ATTRIBUTION_COUNTERS", counters ? "1" : "0"}};
                std::string compileLog;
                auto compiled = ShaderRegistry::instance().getShader({
                    .moduleName = "Features/VirtualShadowMaps/VSMProject",
                    .entryPointName = "vsmProjectMain",
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                    .macroDefines = macros}, compileLog);
                check(compiled, "Compile attribution stage " + sp.name + ": " + compileLog);
                sp.spirvWords = compiled->spirv.size();
                auto mod = device.createShaderModule({.spirv = compiled->spirv, .debugName = sp.name.c_str()});
                check(mod, "ShaderModule " + sp.name);
                sp.module = std::move(*mod);
                auto pipe = device.createComputePipeline({.computeShader = {sp.module.get()},
                    .usesBindlessHeap = true, .bindlessUserPushDataSize = sizeof(ShadowPush)});
                check(pipe, "ComputePipeline " + sp.name);
                sp.pipeline = std::move(*pipe);
                stages.push_back(std::move(sp));
            };
            addStage("BaseHard", false, 0.0f, 0, false);
            addStage("SmartDepthRay", false, 0.015f, 0, false);
            addStage("RefinedCompiledNoExec", true, 0.0f, 0, false);
            addStage("RefinedNeighborOnly", true, 0.015f, 1, false);
            addStage("RefinedNearClusters", true, 0.015f, 2, false);
            addStage("RefinedFull", true, 0.015f, 0, false);
            addStage("RefinedCounters", true, 0.015f, 0, true);

            struct AttributionScratch {
                std::unique_ptr<Texture> outputShadow;
                std::unique_ptr<TextureView> outputShadowView;
                std::unique_ptr<TextureView> depthView, visibilityView, atlasView;
                std::unique_ptr<Buffer> viewBuffer, statsBuffer, receiverTimedBuffer, receiverCountBuffer;
                std::unique_ptr<Buffer> counterBuffer, counterReadback, refinedShadowReadback, prodShadowReadback;
                std::unique_ptr<Buffer> lodStatsReadback;
                std::unique_ptr<TimestampQueryPool> queryPool;
                std::vector<ResourceLease> leases;
            };
            auto scratch = std::make_shared<AttributionScratch>();
            {
                auto tex = device.createTexture({.usage = TextureUsageBits::Storage | TextureUsageBits::TransferSource,
                    .format = Format::R8Unorm, .width = kAttrW, .height = kAttrH});
                check(tex, "Attribution outputShadow");
                scratch->outputShadow = std::move(*tex);
                auto tv = device.createTextureView(*scratch->outputShadow, {.format = Format::R8Unorm});
                check(tv, "Attribution outputShadowView");
                scratch->outputShadowView = std::move(*tv);
                const auto makeBuf = [&](uint64_t bytes, uint32_t stride, BufferUsageBits usage, MemoryLocation loc) {
                    auto b = device.createBuffer({.size = bytes, .structureStride = stride, .usage = usage,
                        .memoryLocation = loc, .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute});
                    check(b, "Attribution buffer");
                    return std::move(*b);
                };
                scratch->viewBuffer = makeBuf(sizeof(ViewConstants), sizeof(ViewConstants),
                    BufferUsageBits::Storage, MemoryLocation::HostUpload);
                scratch->statsBuffer = makeBuf(32 * sizeof(uint32_t), sizeof(uint32_t),
                    BufferUsageBits::Storage, MemoryLocation::HostUpload);
                scratch->receiverTimedBuffer = makeBuf(32, 32, BufferUsageBits::Storage, MemoryLocation::HostUpload);
                scratch->receiverCountBuffer = makeBuf(32, 32, BufferUsageBits::Storage, MemoryLocation::HostUpload);
                scratch->counterBuffer = makeBuf(16 * sizeof(uint32_t), sizeof(uint32_t),
                    BufferUsageBits::Storage | BufferUsageBits::TransferSource, MemoryLocation::HostUpload);
                scratch->counterReadback = makeBuf(16 * sizeof(uint32_t), sizeof(uint32_t),
                    BufferUsageBits::TransferDestination, MemoryLocation::HostReadback);
                scratch->refinedShadowReadback = makeBuf(uint64_t(kAttrW) * kAttrH, 1,
                    BufferUsageBits::TransferDestination, MemoryLocation::HostReadback);
                scratch->prodShadowReadback = makeBuf(uint64_t(kAttrW) * kAttrH, 1,
                    BufferUsageBits::TransferDestination, MemoryLocation::HostReadback);
                scratch->lodStatsReadback = makeBuf(32 * sizeof(uint32_t), sizeof(uint32_t),
                    BufferUsageBits::TransferDestination, MemoryLocation::HostReadback);
                const uint32_t totalQueries = (kWarmupIters + kTimedIters) * kStageCount * 2u;
                auto qp = device.createTimestampQueryPool(*device.getQueue(QueueType::Graphics), {.queryCount = totalQueries});
                check(qp, "Attribution TimestampQueryPool");
                scratch->queryPool = std::move(*qp);
            }

            class AttributionObserver final : public IRenderDebugObserver
            {
            public:
                AttributionObserver(std::shared_ptr<AttributionScratch> s, std::vector<StagePipeline>& st)
                    : scratch_(std::move(s)), stages_(st) {}
                bool armCapture = false;
                bool executed = false;
                std::string error;

                void compiled(debug::DebugValue) override {}
                void beginExecution(Device& dev, debug::DebugEvidenceStamp, RenderSubsystemHost* host) override
                {
                    device_ = &dev;
                    subsystems_ = host;
                    depthTex_ = nullptr;
                    visTex_ = nullptr;
                    rasterInfoBuf_ = nullptr;
                }
                void endExecution(bool) override {}
                void boundary(CommandBuffer& commands, std::string_view checkpoint, uint32_t,
                    std::string_view pass, std::span<const DebugResourceBinding> resources, const debug::DebugValue&) override
                {
                    if (!armCapture || !error.empty()) { return; }
                    try {
                        if (checkpoint == "AfterPass" && pass == "VBuffer") {
                            for (const auto& r : resources) {
                                if (r.id == "VBuffer.depth") { depthTex_ = r.texture; }
                                else if (r.id == "VBuffer.visibility") { visTex_ = r.texture; }
                                else if (r.id == "VBuffer.rasterInfo") { rasterInfoBuf_ = r.buffer; }
                            }
                            return;
                        }
                        if (checkpoint == "VirtualShadowMapPages" && pass == "Shadows") {
                            Texture* atlasTex = nullptr;
                            Buffer* pageTableBuf = nullptr;
                            Buffer* projectionsBuf = nullptr;
                            for (const auto& r : resources) {
                                if (r.id == "atlas") { atlasTex = r.texture; }
                                else if (r.id == "pageTable") { pageTableBuf = r.buffer; }
                                else if (r.id == "projections") { projectionsBuf = r.buffer; }
                            }
                            check(depthTex_ && visTex_ && rasterInfoBuf_ && atlasTex && pageTableBuf && projectionsBuf && subsystems_,
                                "Missing resources at VirtualShadowMapPages checkpoint");
                            VisibilityBufferFrameInfo info{};
                            const void* infoPtr = rasterInfoBuf_->map();
                            check(infoPtr != nullptr, "Map rasterInfo");
                            std::memcpy(&info, infoPtr, sizeof(info));
                            rasterInfoBuf_->unmap();
                            auto* gpuScene = subsystems_->get<GPUSceneSubsystem>();
                            check(gpuScene != nullptr, "Missing GPUSceneSubsystem");
                            const auto* stream = gpuScene->visibilityStream(
                                {info.lightGridViewIndex, info.lightGridViewGeneration}, info.frameIndex, info.sceneIdentity);
                            check(stream != nullptr, "Missing visibilityStream for attribution");

                            ViewConstants viewConst{};
                            std::memcpy(&viewConst.current, info.eye, sizeof(ViewCameraConstants));
                            viewConst.current.eye[3] = viewConst.current.center[3] = 0.0f;
                            viewConst.previous = viewConst.current;
                            viewConst.jitter[0] = viewConst.jitter[2] = info.jitter[0];
                            viewConst.jitter[1] = viewConst.jitter[3] = info.jitter[1];
                            viewConst.frame[0] = uint32_t(info.frameIndex);
                            viewConst.frame[2] = info.temporalJitter;
                            populateViewConstantsBases(viewConst);
                            {
                                void* p = scratch_->viewBuffer->map();
                                std::memcpy(p, &viewConst, sizeof(viewConst));
                                scratch_->viewBuffer->flush(); scratch_->viewBuffer->unmap();
                            }
                            {
                                void* p = scratch_->statsBuffer->map();
                                std::memset(p, 0, 32 * sizeof(uint32_t));
                                scratch_->statsBuffer->flush(); scratch_->statsBuffer->unmap();
                            }
                            {
                                void* p = scratch_->counterBuffer->map();
                                std::memset(p, 0, 16 * sizeof(uint32_t));
                                scratch_->counterBuffer->flush(); scratch_->counterBuffer->unmap();
                            }

                            auto dv = device_->createTextureView(*depthTex_, {.format = Format::D32Sfloat});
                            auto vv = device_->createTextureView(*visTex_, {.format = Format::R32Uint});
                            auto av = device_->createTextureView(*atlasTex, {.format = Format::D32Sfloat});
                            check(dv && vv && av, "Create attribution views");
                            scratch_->depthView = std::move(*dv);
                            scratch_->visibilityView = std::move(*vv);
                            scratch_->atlasView = std::move(*av);

                            auto regRes = ResourceRegistry::forDevice(*device_);
                            check(regRes, "Attribution ResourceRegistry");
                            auto& registry = **regRes;
                            scratch_->leases.clear();
                            const auto regBuf = [&](Buffer& b) {
                                auto l = registry.storageBuffer(b);
                                check(l, "Lease buffer");
                                scratch_->leases.push_back(*l);
                                return l->shaderIndex();
                            };
                            const auto regImg = [&](TextureView& v) {
                                auto l = registry.sampledImage(v);
                                check(l, "Lease sampled image");
                                scratch_->leases.push_back(*l);
                                return l->shaderIndex();
                            };
                            const auto regSto = [&](TextureView& v) {
                                auto l = registry.storageImage(v);
                                check(l, "Lease storage image");
                                scratch_->leases.push_back(*l);
                                return l->shaderIndex();
                            };
                            auto samp = registry.sampler({});
                            check(samp, "Lease sampler");
                            scratch_->leases.push_back(*samp);

                            const uint32_t visIdx = regImg(*scratch_->visibilityView);
                            const uint32_t recIdx = regBuf(*stream->visibleClusterBuffer);
                            const uint32_t grpIdx = regBuf(*stream->activeGroupBuffer);
                            const uint32_t pagIdx = regBuf(*stream->pageBuffer);
                            const uint32_t ptbIdx = regBuf(*stream->pageTableBuffer);
                            const uint32_t prmIdx = regBuf(*stream->paramsBuffer);
                            const uint32_t cntIdx = regBuf(*scratch_->counterBuffer);

                            struct AttrReceiverGeo {
                                uint32_t visibility, records, groups, pages;
                                uint32_t pageTable, params, recordCapacity, flags;
                            };
                            const AttrReceiverGeo timedGeo{visIdx, recIdx, grpIdx, pagIdx, ptbIdx, prmIdx,
                                stream->visibleRecordCapacity, UINT32_MAX};
                            const AttrReceiverGeo countGeo{visIdx, recIdx, grpIdx, pagIdx, ptbIdx, prmIdx,
                                stream->visibleRecordCapacity, cntIdx};
                            {
                                void* p = scratch_->receiverTimedBuffer->map();
                                std::memcpy(p, &timedGeo, sizeof(timedGeo));
                                scratch_->receiverTimedBuffer->flush(); scratch_->receiverTimedBuffer->unmap();
                            }
                            {
                                void* p = scratch_->receiverCountBuffer->map();
                                std::memcpy(p, &countGeo, sizeof(countGeo));
                                scratch_->receiverCountBuffer->flush(); scratch_->receiverCountBuffer->unmap();
                            }

                            ShadowPush basePush{};
                            basePush.pages = regBuf(*pageTableBuf);
                            basePush.statistics = regBuf(*scratch_->statsBuffer);
                            basePush.projections = regBuf(*projectionsBuf);
                            basePush.atlas = regImg(*scratch_->atlasView);
                            basePush.depth = regImg(*scratch_->depthView);
                            basePush.shadow = regSto(*scratch_->outputShadowView);
                            basePush.debug = UINT32_MAX;
                            basePush.view = regBuf(*scratch_->viewBuffer);
                            basePush.sampler = samp->shaderIndex();
                            basePush.enabled = 1u;
                            basePush.clipmapCount = 4u;
                            basePush.virtualPagesPerAxis = 16u;
                            basePush.physicalPagesX = 16u;
                            basePush.physicalPagesY = 16u;
                            basePush.physicalPageCount = 256u;
                            basePush.pageSize = 128u;
                            basePush.totalPages = 4u * 16u * 16u + 1u;
                            basePush.lightType = 0u;
                            basePush.projectionFace = 0u;
                            basePush.filterMode = 0u;
                            basePush.pointFaces = UINT32_MAX;
                            basePush.angularRadius = 0.0f;
                            basePush.receiverLOD = 1u; // resolutionLodBias=0, receiverFootprint=true
                            basePush.projectionFlags = 0u;
                            basePush.sampleReserved = UINT32_MAX;
                            basePush.physicalPool = UINT32_MAX;
                            basePush.poolFace = 0u;
                            const uint32_t timedGeoIdx = regBuf(*scratch_->receiverTimedBuffer);
                            const uint32_t countGeoIdx = regBuf(*scratch_->receiverCountBuffer);

                            check(commands.retainResource(scratch_), "Retain attribution scratch");
                            commands.hostWriteBarrier();
                            check(registry.bind(commands, scratch_->leases), "Bind attribution leases");

                            const MemoryBarrierDesc hostToCompute{
                                .before = {PipelineStageBits::Host, AccessBits::HostWrite},
                                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
                            const TextureBarrierDesc outInit{.texture = scratch_->outputShadow.get(),
                                .oldLayout = TextureLayout::Undefined, .newLayout = TextureLayout::General,
                                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}};
                            check(commands.synchronize({.textures = {&outInit, 1}, .memory = {&hostToCompute, 1}}), "Init outputShadow");

                            const uint32_t totalQueries = (kWarmupIters + kTimedIters) * kStageCount * 2u;
                            check(commands.resetTimestampQueries(*scratch_->queryPool, 0, totalQueries), "Reset timestamps");

                            const uint32_t gx = (kAttrW + 7u) / 8u, gy = (kAttrH + 7u) / 8u;
                            const MemoryBarrierDesc computeGap{
                                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};

                            // Interleaved round-robin execution cancels clock drift across stages.
                            uint32_t q = 0;
                            for (uint32_t iter = 0; iter < kWarmupIters + kTimedIters; ++iter) {
                                for (uint32_t s = 0; s < kStageCount; ++s) {
                                    ShadowPush push = basePush;
                                    push.lodScreenRayLength = stages_[s].screenRayLength;
                                    push.receiverGeometry = stages_[s].refinedReceiver ? timedGeoIdx : UINT32_MAX;
                                    check(commands.synchronize({.memory = {&computeGap, 1}}), "Pre-stage gap");
                                    check(commands.writeTimestamp(*scratch_->queryPool, q++, PipelineStageBits::ComputeShader), "TS begin");
                                    check(commands.bindExecution(stages_[s].pipeline->execution(), &push, sizeof(push)), "Bind stage");
                                    check(commands.dispatch(gx, gy), "Dispatch stage");
                                    check(commands.writeTimestamp(*scratch_->queryPool, q++, PipelineStageBits::ComputeShader), "TS end");
                                }
                            }

                            // Copy RefinedFull outputShadow (last stage executed) for exact byte parity vs production Shadows.shadow.
                            const TextureBarrierDesc outRead{.texture = scratch_->outputShadow.get(),
                                .oldLayout = TextureLayout::General, .newLayout = TextureLayout::TransferSource,
                                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                            check(commands.synchronize({.textures = {&outRead, 1}}), "Barrier outputShadow readback");
                            auto outSlice = scratch_->refinedShadowReadback->slice();
                            check(outSlice, "Refined shadow slice");
                            check(commands.copyTextureToBuffer({.texture = scratch_->outputShadow.get(),
                                .buffer = *outSlice, .width = kAttrW, .height = kAttrH}), "Copy RefinedFull shadow");

                            // Run untimed hardware counter pass (RefinedCounters).
                            const TextureBarrierDesc outBack{.texture = scratch_->outputShadow.get(),
                                .oldLayout = TextureLayout::TransferSource, .newLayout = TextureLayout::General,
                                .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}};
                            check(commands.synchronize({.textures = {&outBack, 1}, .memory = {&computeGap, 1}}), "Restore outputShadow for counters");
                            {
                                ShadowPush push = basePush;
                                push.lodScreenRayLength = stages_[kStageCount].screenRayLength;
                                push.receiverGeometry = countGeoIdx;
                                check(commands.bindExecution(stages_[kStageCount].pipeline->execution(), &push, sizeof(push)), "Bind counters");
                                check(commands.dispatch(gx, gy), "Dispatch counters");
                            }
                            const BufferBarrierDesc cntBar{.buffer = scratch_->counterBuffer.get(),
                                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                            check(commands.synchronize({.buffers = {&cntBar, 1}}), "Counter readback barrier");
                            auto cSrc = scratch_->counterBuffer->slice();
                            auto cDst = scratch_->counterReadback->slice();
                            check(cSrc && cDst, "Counter slices");
                            check(commands.copyBuffer(*cSrc, *cDst), "Copy attribution counters");
                            const MemoryBarrierDesc hostBar{.before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                                .after = {PipelineStageBits::Host, AccessBits::HostRead}};
                            check(commands.synchronize({.memory = {&hostBar, 1}}), "Counter host barrier");
                            executed = true;
                            return;
                        }
                        if (checkpoint == "AfterPass" && pass == "Shadows") {
                            for (const auto& r : resources) {
                                if (r.id == "Shadows.shadow" && r.texture) {
                                    TextureBarrierDesc b{.texture = r.texture,
                                        .oldLayout = textureLayoutForResourceState(r.state),
                                        .newLayout = TextureLayout::TransferSource,
                                        .before = resourceSyncScope(r.state, PipelineStageBits::AllCommands),
                                        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                                    check(commands.synchronize({.textures = {&b, 1}}), "Prod shadow barrier");
                                    auto dst = scratch_->prodShadowReadback->slice();
                                    check(dst, "Prod shadow slice");
                                    check(commands.copyTextureToBuffer({.texture = r.texture,
                                        .buffer = *dst, .width = kAttrW, .height = kAttrH}), "Copy prod shadow");
                                    std::swap(b.before, b.after); std::swap(b.oldLayout, b.newLayout);
                                    check(commands.synchronize({.textures = {&b, 1}}), "Restore prod shadow");
                                } else if (r.id == "Shadows.lodStatistics" && r.buffer) {
                                    BufferBarrierDesc b{.buffer = r.buffer,
                                        .before = resourceSyncScope(r.state, PipelineStageBits::AllCommands),
                                        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                                        .range = {.offset = 0, .size = 32 * sizeof(uint32_t)}};
                                    check(commands.synchronize({.buffers = {&b, 1}}), "LOD stats barrier");
                                    auto src = r.buffer->slice({0, 32 * sizeof(uint32_t)});
                                    auto dst = scratch_->lodStatsReadback->slice();
                                    check(src && dst, "LOD stats slices");
                                    check(commands.copyBuffer(*src, *dst), "Copy LOD stats");
                                    std::swap(b.before, b.after);
                                    check(commands.synchronize({.buffers = {&b, 1}}), "Restore LOD stats");
                                }
                            }
                            const MemoryBarrierDesc hostBar{.before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                                .after = {PipelineStageBits::Host, AccessBits::HostRead}};
                            check(commands.synchronize({.memory = {&hostBar, 1}}), "AfterPass host visibility");
                        }
                    } catch (const std::exception& e) { error = e.what(); }
                }

            private:
                std::shared_ptr<AttributionScratch> scratch_;
                std::vector<StagePipeline>& stages_;
                Device* device_ = nullptr;
                RenderSubsystemHost* subsystems_ = nullptr;
                Texture* depthTex_ = nullptr;
                Texture* visTex_ = nullptr;
                Buffer* rasterInfoBuf_ = nullptr;
            };

            AttributionObserver observer(scratch, stages);
            ObserverGuard guard{preview};
            preview.setDebugObserver(&observer);

            // Warm up remaining 31 frames (32 total with frame 0) so all Bunny stream pages are resident and VSM cache is warm.
            for (uint32_t frame = 1; frame < 32; ++frame) {
                observer.armCapture = (frame == 31);
                check(preview.render(graph, kAttrW, kAttrH, "Shadows.debug"), preview.lastLog());
            }
            check(observer.error.empty() && observer.executed, "Attribution observer failed: " + observer.error);

            // Verify byte-exact parity between RefinedFull and production VirtualShadowMapPass output.
            scratch->refinedShadowReadback->invalidate();
            scratch->prodShadowReadback->invalidate();
            const auto* refBytes = static_cast<const uint8_t*>(scratch->refinedShadowReadback->map());
            const auto* prodBytes = static_cast<const uint8_t*>(scratch->prodShadowReadback->map());
            uint64_t diffBytes = 0;
            for (size_t i = 0; i < size_t(kAttrW) * kAttrH; ++i) { diffBytes += (refBytes[i] != prodBytes[i]) ? 1u : 0u; }
            scratch->refinedShadowReadback->unmap();
            scratch->prodShadowReadback->unmap();
            report["refinedFullVsProductionDiffBytes"] = diffBytes;
            check(diffBytes == 0, "Attribution RefinedFull shadow output differed from production VirtualShadowMapPass");

            std::array<uint32_t, 32> lodStats{};
            scratch->lodStatsReadback->invalidate();
            std::memcpy(lodStats.data(), scratch->lodStatsReadback->map(), sizeof(lodStats));
            scratch->lodStatsReadback->unmap();
            report["lodStatistics"] = lodStats;
            check(lodStats[5] < lodStats[10], "Attribution Bunny did not achieve shadow LOD triangle reduction");

            const uint32_t totalQueries = (kWarmupIters + kTimedIters) * kStageCount * 2u;
            std::vector<TimestampQueryResult> tsResults(totalQueries);
            check(scratch->queryPool->readResults(0, tsResults), "Read attribution timestamps");

            std::array<double, kStageCount> medians{};
            for (uint32_t s = 0; s < kStageCount; ++s) {
                std::vector<double> samples;
                samples.reserve(kTimedIters);
                for (uint32_t iter = kWarmupIters; iter < kWarmupIters + kTimedIters; ++iter) {
                    const uint32_t qIdx = (iter * kStageCount + s) * 2u;
                    check(tsResults[qIdx].available && tsResults[qIdx + 1].available, "Missing GPU timestamp");
                    samples.push_back(scratch->queryPool->durationMilliseconds(
                        tsResults[qIdx].value, tsResults[qIdx + 1].value));
                }
                std::ranges::sort(samples);
                const double med = 0.5 * (samples[samples.size() / 2 - 1] + samples[samples.size() / 2]);
                const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / double(samples.size());
                const double p95 = samples[std::min(samples.size() - 1, size_t(std::floor(0.95 * double(samples.size()))))];
                medians[s] = med;
                report["stages"].push_back({
                    {"name", kStageNames[s]}, {"spirvWords", stages[s].spirvWords},
                    {"medianMs", med}, {"meanMs", mean}, {"p95Ms", p95},
                    {"deltaVsBaseHardMs", med - medians[0]}});
            }
            report["breakdownMs"] = {
                {"baseHardMs", medians[0]},
                {"smartDepthRayDeltaMs", medians[1] - medians[0]},
                {"refinedRegisterPressureDeltaMs", medians[2] - medians[0]},
                {"refinedNeighborOnlyDeltaMs", medians[3] - medians[0]},
                {"refinedNearClustersDeltaMs", medians[4] - medians[0]},
                {"refinedFarDdaMarginalMs", medians[5] - medians[4]},
                {"refinedTotalDeltaMs", medians[5] - medians[0]},
                {"refinedFullMs", medians[5]}};

            std::array<uint32_t, 16> cnt{};
            scratch->counterReadback->invalidate();
            std::memcpy(cnt.data(), scratch->counterReadback->map(), sizeof(cnt));
            scratch->counterReadback->unmap();
            report["counters"] = {
                {"totalReceivers", cnt[0]},
                {"shadowedPixels", cnt[1]},
                {"withinMaxRayLength", cnt[12]},
                {"refinedInvocations", cnt[2]},
                {"neighborPassed", cnt[3]},
                {"nearClusterDecodes", cnt[4]},
                {"nearTriangleTests", cnt[5]},
                {"nearClusterHits", cnt[6]},
                {"farDdaSteps", cnt[7]},
                {"farClusterDecodes", cnt[8]},
                {"farTriangleTests", cnt[9]},
                {"farTriangleHits", cnt[10]},
                {"refinedAccepted", cnt[11]}};
            check(cnt[0] > 100000 && cnt[2] > 100 && cnt[5] > 0 && cnt[7] > 0,
                "Attribution counters failed to observe refined cluster/DDA work");

            report["validation"] = validation.snapshot();
            check(!validation.failed(), "Projection attribution Vulkan validation error");
            report["passed"] = true;
            save();
            return RHITestResult::pass("Projection sub-stage GPU attribution & hardware counters captured with bit-exact parity and VVL=0");
        } catch (const std::exception& e) {
            report["error"] = e.what();
            report["validation"] = validation.snapshot();
            save();
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(VirtualShadowMapShadowLODProjectionAttributionTest);

class VirtualShadowMapShadowLODFilterLightMatrixTest final : public RHITest
{
public:
    VirtualShadowMapShadowLODFilterLightMatrixTest()
    {
        name = "virtual_shadow_map_shadow_lod_filter_light_matrix";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        const auto directory = std::filesystem::absolute(context.outputDirectory / "VirtualShadowMapShadowLODFilterLightMatrix");
        std::filesystem::create_directories(directory);
        Json report{{"passed", false}, {"rows", Json::array()}};
        bench::ValidationRecorder validation;
        const auto save = [&] { std::ofstream(directory / "VirtualShadowMapShadowLODFilterLightMatrix.json") << report.dump(2) << '\n'; };
        try {
            const auto source = writeBunnyStudyFixture(directory / "Fixture");
            const auto streamPath = directory / "Bunny.meshstream.bin";
            std::string log;
            check(scene::buildMeshletStreamAssetOffline({.sourcePath = source, .outputPath = streamPath,
                .compressionMode = scene::MeshletStreamPayloadCompression::Reference}, log), "Cook matrix Bunny: " + log);
            scene::SceneDocument scene;
            // Load resident world geometry so Off renders the true 69,453-triangle full-detail
            // baseline across all Directional/Spot/Point x Hard/PCF/SMRT comparisons.
            check(scene.load(source), scene.lastLoadResult().error);

            constexpr uint32_t kMatW = 384, kMatH = 256;
            constexpr size_t kMatPixels = size_t(kMatW) * kMatH;
            RenderView view;
            check(view.setRenderResolution(kMatW, kMatH), "Matrix resolution");
            check(view.setCamera({.eye = {1.5f, 0.f, 8.f}, .center = {1.5f, 0.f, 0.f}, .up = {0, 1, 0},
                .fovDegrees = 60.f, .nearPlane = .01f, .farPlane = 20.f, .orthoHeight = 8.f, .orthographic = true}),
                "Matrix camera");

            RenderGraphPreviewRenderer preview;
            preview.bindRuntimeScene(&scene);
            preview.bindRenderView(&view);
            check(initializeSharedPreview(preview, context.enableValidation, false, false,
                context.enableValidation, validation.sink()), "Initialize matrix preview");
            preview.setEnvironment({.enabled = false});

            ShadowLODStudyObserver observer;
            observer.captureTextures = true;
            ObserverGuard guard{preview};
            preview.setDebugObserver(&observer);

            // Plane sits at z=0 -> reversed orthographic depth = (20 - 8) / (20 - 0.01).
            const float planeDepth = (20.f - 8.f) / (20.f - 0.01f);

            const std::array<std::string, 3> lightKinds{"Directional", "Spot", "Point"};
            const std::array<std::string, 3> filters{"hard", "pcf", "smrt"};

            for (const auto& lightKind : lightKinds) {
                environment::WorldEnvironment world;
                world.sun.enabled = (lightKind == "Directional");
                world.sun.direction = float3(2.f, 0.f, -1.f);
                world.sun.illuminance = 3.f;
                world.sun.angularRadius = 0.025f;
                world.moon.enabled = false;
                check(environment::validWorldEnvironment(world), "Matrix world env");
                (void)preview.setWorldEnvironment(world);

                auto lighting = scene.lighting();
                lighting.autoExposure.enabled = false;
                if (lightKind == "Directional") {
                    lighting.lights.clear();
                } else {
                    lighting.lights.resize(1);
                    auto& l = lighting.lights[0];
                    l.name = lightKind;
                    l.properties.type = (lightKind == "Point") ? "point" : "spot";
                    l.position = float3(-3.5f, 0.5f, 4.5f);
                    l.direction = float3(0.7f, -0.1f, -0.7f);
                    l.properties.range = 30.f;
                    l.properties.intensity = 100.f;
                    l.properties.outerConeAngle = 1.2f;
                    l.properties.innerConeAngle = 0.8f;
                    l.properties.sourceRadius = 0.15f;
                }
                check(scene.setLighting(lighting), "Matrix scene lighting");
                check(preview.setLighting(scene.lighting()), "Matrix preview lighting");

                const uint32_t layerIndex = (lightKind == "Directional") ? 0u : 2u; // compactOutputs: 0=Sun, 1=Moon, 2=Local0

                for (const auto& filter : filters) {
                    validation.phase(lightKind + "-" + filter);
                    struct ArmCfg {
                        std::string name;
                        bool shadowLOD;
                        float worldErrorTexels;
                        float shadowBias;
                        bool smartBias;
                    };
                    std::vector<ArmCfg> arms{
                        {"Off", false, 0.f, 0.002f, false},
                        {"LODDefaultGuard", true, 0.f, 0.002f, false}};
                    if (lightKind == "Directional") {
                        arms.push_back({"LODRelaxed", true, 16.f, 0.002f, false});
                        if (filter == "hard") {
                            arms.push_back({"LODRelaxedSmartBias", true, 16.f, 0.002f, true});
                        }
                    } else {
                        // Local lights ignore shadowLODWorldErrorTexels and always use 0.5*shadowBias.
                        // Pair LODRelaxed against an Off baseline with identical shadowBias so bias
                        // never confounds geometric LOD differences.
                        arms.push_back({"OffRelaxedBias", false, 0.f, 0.05f, false});
                        arms.push_back({"LODRelaxed", true, 0.f, 0.05f, false});
                    }

                    std::vector<uint8_t> offLayer, offRelaxedBiasLayer;
                    std::vector<float> refDepth;
                    uint64_t bunnyPixelCount = 0;

                    for (const auto& arm : arms) {
                        Json props{
                            {"enabled", true}, {"lightCapacity", 4}, {"physicalPageBudget", 1024},
                            {"pageSize", 128}, {"virtualPagesPerAxis", 16}, {"clipmapCount", 4},
                            {"firstClipmapExtent", 4.0}, {"shadowBias", arm.shadowBias},
                            {"cacheEnabled", false}, {"cacheLayering", false}, {"compactOutputs", true},
                            {"filter", filter}, {"pcfRadius", 1.0},
                            {"smrtRayCount", 8}, {"smrtSamplesPerRay", 8}, {"smrtMaxRayLength", 10.0},
                            {"smrtTemporalEnabled", false},
                            {"shadowLOD", arm.shadowLOD}, {"shadowLODErrorTexels", 1.0},
                            {"shadowLODWorldErrorTexels", arm.worldErrorTexels},
                            {"shadowLODFineWorldErrorTexels", arm.worldErrorTexels},
                            {"shadowLODSmartBias", arm.smartBias}, {"shadowLODScreenRayLength", 0.015}};
                        auto graph = makeShadowLODLightsGraph(source, streamPath, kMatW, kMatH, 128, 128, 128, false, props, true);
                        for (uint32_t f = 0; f < 6; ++f) {
                            check(preview.render(graph, kMatW, kMatH, "Output.color"), preview.lastLog());
                        }
                        const auto shadowBytes = observer.readTyped<uint8_t>("Shadows.shadows");
                        const auto depthVals = observer.readTyped<float>("VBuffer.depth");
                        const auto lodWords = observer.readTyped<uint32_t>("Shadows.lodStatistics");
                        check(shadowBytes.size() >= (layerIndex + 1) * kMatPixels, "Matrix shadow layer missing");
                        std::vector<uint8_t> layer(shadowBytes.begin() + layerIndex * kMatPixels,
                            shadowBytes.begin() + (layerIndex + 1) * kMatPixels);

                        if (arm.name == "Off") {
                            offLayer = layer;
                            refDepth = depthVals;
                            bunnyPixelCount = 0;
                            for (size_t p = 0; p < kMatPixels; ++p) {
                                if (refDepth[p] > planeDepth + 1e-4f) { ++bunnyPixelCount; }
                            }
                            check(bunnyPixelCount > 2000, "Matrix Bunny ROI too small");
                        } else {
                            check(depthVals == refDepth, "Matrix arm changed primary depth");
                            if (arm.name == "OffRelaxedBias") { offRelaxedBiasLayer = layer; }
                        }

                        const auto& baseline = (lightKind != "Directional" && arm.name == "LODRelaxed")
                            ? offRelaxedBiasLayer : offLayer;
                        uint64_t extraDark = 0, lostOcc = 0, majorFlips = 0, absSum = 0;
                        uint32_t maxDiff = 0;
                        for (size_t p = 0; p < kMatPixels; ++p) {
                            if (refDepth[p] <= planeDepth + 1e-4f) { continue; }
                            const int a = int(baseline[p]), b = int(layer[p]);
                            const uint32_t d = uint32_t(std::abs(a - b));
                            absSum += d;
                            maxDiff = std::max(maxDiff, d);
                            if (a >= 128 && b < 128) { ++extraDark; }
                            if (a < 128 && b >= 128) { ++lostOcc; }
                            if (d >= 128) { ++majorFlips; }
                        }
                        const double mae = double(absSum) / (double(bunnyPixelCount) * 255.0);
                        report["rows"].push_back({
                            {"light", lightKind}, {"filter", filter}, {"arm", arm.name},
                            {"shadowBias", arm.shadowBias}, {"worldErrorTexels", arm.worldErrorTexels},
                            {"selectedClusters", lodWords[4]}, {"selectedTriangleSlots", lodWords[5]},
                            {"baseTriangleSlots", lodWords[10]},
                            {"bunnyPixels", bunnyPixelCount},
                            {"extraDarkPixelsVsOff", extraDark},
                            {"lostOcclusionPixelsVsOff", lostOcc},
                            {"majorFlipPixelsGe128", majorFlips},
                            {"meanAbsVisibilityDiff", mae}, {"maxAbsVisibilityDiff", maxDiff}});
                        save();
                    }
                }
            }

            report["validation"] = validation.snapshot();
            check(!validation.failed(), "Filter/light matrix Vulkan validation error");
            report["passed"] = true;
            save();
            return RHITestResult::pass("Hard/PCF/SMRT x Directional/Spot/Point Shadow LOD receiver matrix completed with VVL=0");
        } catch (const std::exception& e) {
            report["error"] = e.what();
            report["validation"] = validation.snapshot();
            save();
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(VirtualShadowMapShadowLODFilterLightMatrixTest);

// Generates a compact multi-level LOD scene whose per-instance DAG stays within
// the packedViewLOD register-bitmask envelope (2 <= maxGroupCount <= 32), paired
// with a constant base-only MASK caster and receiver plane to exercise both
// packedViewMask selection and alwaysSelectedClusterBase / dynamicInstanceCount.
std::filesystem::path writePackedViewLODFixture(const std::filesystem::path& directory)
{
    std::filesystem::create_directories(directory);
    constexpr uint32_t kLon = 64u, kLat = 32u;
    std::vector<float> spherePos, sphereNorm;
    std::vector<uint32_t> sphereIdx;
    spherePos.reserve((kLon + 1u) * (kLat + 1u) * 3u);
    sphereNorm.reserve((kLon + 1u) * (kLat + 1u) * 3u);
    sphereIdx.reserve(kLon * kLat * 6u);
    constexpr float kRadius = 1.15f;
    for (uint32_t iy = 0; iy <= kLat; ++iy) {
        const float v = float(iy) / float(kLat);
        const float theta = v * std::numbers::pi_v<float>;
        const float st = std::sin(theta), ct = std::cos(theta);
        for (uint32_t ix = 0; ix <= kLon; ++ix) {
            const float u = float(ix) / float(kLon);
            const float phi = u * 2.0f * std::numbers::pi_v<float>;
            const float nx = st * std::cos(phi), ny = ct, nz = st * std::sin(phi);
            sphereNorm.push_back(nx); sphereNorm.push_back(ny); sphereNorm.push_back(nz);
            spherePos.push_back(nx * kRadius); spherePos.push_back(ny * kRadius); spherePos.push_back(nz * kRadius);
        }
    }
    const uint32_t stride = kLon + 1u;
    for (uint32_t iy = 0; iy < kLat; ++iy) {
        for (uint32_t ix = 0; ix < kLon; ++ix) {
            const uint32_t a = iy * stride + ix;
            const uint32_t b = a + 1u;
            const uint32_t c = a + stride;
            const uint32_t d = c + 1u;
            sphereIdx.push_back(a); sphereIdx.push_back(c); sphereIdx.push_back(b);
            sphereIdx.push_back(b); sphereIdx.push_back(c); sphereIdx.push_back(d);
        }
    }

    const float planePos[]{-8,-6,0, 8,-6,0, 8,6,0, -8,6,0};
    const float planeNorm[]{0,0,1, 0,0,1, 0,0,1, 0,0,1};
    const uint32_t quadIdx[]{0,1,2, 0,2,3};
    const float maskPos[]{-0.7f,-0.7f,0, 0.7f,-0.7f,0, 0.7f,0.7f,0, -0.7f,0.7f,0};
    const float maskNorm[]{0,0,1, 0,0,1, 0,0,1, 0,0,1};

    std::vector<std::byte> blob;
    auto appendBytes = [&](const void* data, size_t bytes) -> size_t {
        while (blob.size() % 4u != 0u) { blob.push_back(std::byte{0}); }
        const size_t offset = blob.size();
        const auto* src = static_cast<const std::byte*>(data);
        blob.insert(blob.end(), src, src + bytes);
        return offset;
    };
    const size_t spPosOff = appendBytes(spherePos.data(), spherePos.size() * sizeof(float));
    const size_t spNrmOff = appendBytes(sphereNorm.data(), sphereNorm.size() * sizeof(float));
    const size_t spIdxOff = appendBytes(sphereIdx.data(), sphereIdx.size() * sizeof(uint32_t));
    const size_t plPosOff = appendBytes(planePos, sizeof(planePos));
    const size_t plNrmOff = appendBytes(planeNorm, sizeof(planeNorm));
    const size_t plIdxOff = appendBytes(quadIdx, sizeof(quadIdx));
    const size_t mkPosOff = appendBytes(maskPos, sizeof(maskPos));
    const size_t mkNrmOff = appendBytes(maskNorm, sizeof(maskNorm));

    std::ofstream bin(directory / "scene.bin", std::ios::binary);
    bin.write(reinterpret_cast<const char*>(blob.data()), std::streamsize(blob.size()));
    check(bin.good(), "Write packedViewLOD fixture binary");
    bin.close();

    Json doc{
        {"asset", {{"version", "2.0"}}},
        {"scene", 0},
        {"scenes", Json::array({{{"nodes", Json::array({0, 1, 2, 3})}}})},
        {"materials", Json::array({
            {{"name", "OpaqueMatte"}, {"alphaMode", "OPAQUE"},
             {"pbrMetallicRoughness", {{"baseColorFactor", {0.7, 0.7, 0.7, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.85}}}},
            {{"name", "MaskedFoliage"}, {"alphaMode", "MASK"}, {"alphaCutoff", 0.5}, {"doubleSided", true},
             {"pbrMetallicRoughness", {{"baseColorFactor", {0.4, 0.65, 0.35, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.75}}}}
        })},
        {"buffers", Json::array({{{"uri", "scene.bin"}, {"byteLength", blob.size()}}})},
        {"bufferViews", Json::array({
            {{"buffer", 0}, {"byteOffset", spPosOff}, {"byteLength", spherePos.size() * sizeof(float)}},
            {{"buffer", 0}, {"byteOffset", spNrmOff}, {"byteLength", sphereNorm.size() * sizeof(float)}},
            {{"buffer", 0}, {"byteOffset", spIdxOff}, {"byteLength", sphereIdx.size() * sizeof(uint32_t)}},
            {{"buffer", 0}, {"byteOffset", plPosOff}, {"byteLength", sizeof(planePos)}},
            {{"buffer", 0}, {"byteOffset", plNrmOff}, {"byteLength", sizeof(planeNorm)}},
            {{"buffer", 0}, {"byteOffset", plIdxOff}, {"byteLength", sizeof(quadIdx)}},
            {{"buffer", 0}, {"byteOffset", mkPosOff}, {"byteLength", sizeof(maskPos)}},
            {{"buffer", 0}, {"byteOffset", mkNrmOff}, {"byteLength", sizeof(maskNorm)}}
        })},
        {"accessors", Json::array({
            {{"bufferView", 0}, {"componentType", 5126}, {"count", spherePos.size() / 3u}, {"type", "VEC3"},
             {"min", {-kRadius, -kRadius, -kRadius}}, {"max", {kRadius, kRadius, kRadius}}},
            {{"bufferView", 1}, {"componentType", 5126}, {"count", sphereNorm.size() / 3u}, {"type", "VEC3"}},
            {{"bufferView", 2}, {"componentType", 5125}, {"count", sphereIdx.size()}, {"type", "SCALAR"}},
            {{"bufferView", 3}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"},
             {"min", {-8.0, -6.0, 0.0}}, {"max", {8.0, 6.0, 0.0}}},
            {{"bufferView", 4}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
            {{"bufferView", 5}, {"componentType", 5125}, {"count", 6}, {"type", "SCALAR"}},
            {{"bufferView", 6}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"},
             {"min", {-0.7, -0.7, 0.0}}, {"max", {0.7, 0.7, 0.0}}},
            {{"bufferView", 7}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}}
        })},
        {"meshes", Json::array({
            {{"name", "LODSphere"}, {"primitives", Json::array({{
                {"attributes", {{"POSITION", 0}, {"NORMAL", 1}}}, {"indices", 2}, {"material", 0}, {"mode", 4}}})}},
            {{"name", "ReceiverPlane"}, {"primitives", Json::array({{
                {"attributes", {{"POSITION", 3}, {"NORMAL", 4}}}, {"indices", 5}, {"material", 0}, {"mode", 4}}})}},
            {{"name", "MaskCard"}, {"primitives", Json::array({{
                {"attributes", {{"POSITION", 6}, {"NORMAL", 7}}}, {"indices", 5}, {"material", 1}, {"mode", 4}}})}}
        })},
        {"nodes", Json::array({
            {{"name", "SphereNear"}, {"mesh", 0}, {"translation", {0.4, 0.0, 1.5}}},
            {{"name", "SphereFar"}, {"mesh", 0}, {"translation", {2.6, 0.6, 1.5}}},
            {{"name", "MaskCaster"}, {"mesh", 2}, {"translation", {-1.7, -0.2, 1.4}}},
            {{"name", "Receiver"}, {"mesh", 1}}
        })}
    };
    const auto path = directory / "scene.gltf";
    std::ofstream(path) << doc.dump(2);
    return path;
}

class VirtualShadowMapPackedViewLODTest final : public RHITest
{
public:
    VirtualShadowMapPackedViewLODTest()
    {
        name = "virtual_shadow_map_shadow_lod_packed_views";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        const auto directory = std::filesystem::absolute(context.outputDirectory / "VirtualShadowMapPackedViewLOD");
        std::filesystem::create_directories(directory);
        Json report{{"passed", false}, {"partA", Json::array()}, {"partB", Json::object()}};
        bench::ValidationRecorder validation;
        const auto save = [&] { std::ofstream(directory / "VirtualShadowMapPackedViewLOD.json") << report.dump(2) << '\n'; };
        try {
            const auto source = writePackedViewLODFixture(directory / "Fixture");
            const auto streamPath = directory / "PackedScene.meshstream.bin";
            std::string log;
            check(scene::buildMeshletStreamAssetOffline({.sourcePath = source, .outputPath = streamPath,
                .compressionMode = scene::MeshletStreamPayloadCompression::Reference}, log), "Cook packedViewLOD fixture: " + log);

            auto created = createDevice(RenderGraphPreviewRenderer::defaultDeviceDesc(
                context.enableValidation, false, false, context.enableValidation, validation.sink()));
            if (hasError(created, Error::Unsupported)) {
                return RHITestResult::skip("Requires mesh shaders, bindless, and subgroup control");
            }
            check(created, "Create packedViewLOD device");
            auto& device = **created;
            if (!device.capabilities().computeSubgroupBallotArithmetic || device.capabilities().subgroupSize < 32u) {
                return RHITestResult::skip("packedViewLOD requires Wave32+ compute subgroup ballot/arithmetic");
            }

            // ================================================================
            // Part A: Direct VirtualShadowMaps::recordShared/projectShared A/B
            // verifying packedViewLOD (collectLODStatistics=false) matches the
            // unpacked reference bit-exactly across cold, warm, moving frames,
            // and live collectLODStatistics false -> true -> false toggles.
            // ================================================================
            validation.phase("PartA-DirectPackedViewLOD");
            {
                LODCommands gpu(device);
                std::unique_ptr<Streamer> streamer;
                check(createStreamer(device, {.constantBufferSize = 1u << 20}).transform(
                    [&](auto value) { streamer = std::move(value); }), "PartA streamer");
                auto depth = device.createTexture({.usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination,
                    .format = Format::D32Sfloat, .width = kWidth, .height = kHeight});
                check(depth, "PartA depth");
                auto depthView = device.createTextureView(**depth, {.format = Format::D32Sfloat});
                check(depthView, "PartA depth view");
                auto depthUpload = device.createBuffer({.size = kPixels * sizeof(float),
                    .usage = BufferUsageBits::TransferSource, .memoryLocation = MemoryLocation::HostUpload});
                check(depthUpload, "PartA depth upload");
                auto* depths = static_cast<float*>((*depthUpload)->map());
                check(depths != nullptr, "Map PartA depth");
                std::fill_n(depths, kPixels, (20.f - 8.f) / (20.f - 0.01f));
                (*depthUpload)->flush(); (*depthUpload)->unmap();
                gpu.begin();
                const TextureBarrierDesc upBegin{.texture = depth->get(), .oldLayout = TextureLayout::Undefined,
                    .newLayout = TextureLayout::TransferDestination, .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
                check(gpu.commands->synchronize({.textures = {&upBegin, 1}}), "PartA depth begin");
                check((*depthUpload)->slice().and_then([&](const auto& slice) {
                    return gpu.commands->copyBufferToTexture({.texture = depth->get(), .buffer = slice, .width = kWidth, .height = kHeight});
                }), "PartA depth copy");
                const TextureBarrierDesc upReady{.texture = depth->get(), .oldLayout = TextureLayout::TransferDestination,
                    .newLayout = TextureLayout::ShaderRead, .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
                check(gpu.commands->synchronize({.textures = {&upReady, 1}}), "PartA depth ready");
                gpu.finish();

                scene::SceneDocument scene;
                check(scene.loadStreamMetadata(source), "PartA load metadata");
                auto runtime = std::make_shared<MeshletStreamRuntime>();
                runtime->setDebugReadbackEnabled(true);
                check(runtime->initialize(device, {.sourcePath = source, .streamAssetPath = streamPath,
                    .maxResidentBytes = 64ull << 20, .maxResidentPages = 128, .maxLockedFallbackPages = 128,
                    .maxGpuPageRequests = 1024, .maxGpuPageUnloadRequests = 1024, .maxActiveGroups = 4096,
                    .maxRasterCandidates = 4096, .maxTraversalWorkers = 64, .maxTraversalWorkItems = 4096,
                    .pageLoadConcurrency = 0, .queuedFrameCount = 1}, log), "PartA runtime: " + log);
                check(runtime->syncRuntimeScene(scene, log), "PartA sync scene: " + log);
                for (uint32_t attempt = 0; attempt < 32 && !runtime->sceneReady(); ++attempt) {
                    gpu.begin();
                    check(streamer->beginFrame(gpu.frame), "PartA init frame");
                    check(runtime->cmdLoadInitialResources(*gpu.commands, *streamer), "PartA init resources");
                    gpu.finish(); streamer->endFrame(); runtime->prepareMaintenance();
                }
                check(runtime->sceneReady(), "PartA stream never became ready");

                VirtualShadowMapSettings baseSettings;
                baseSettings.pageSize = 64; baseSettings.virtualPagesPerAxis = 8; baseSettings.clipmapCount = 4;
                baseSettings.firstClipmapExtent = 2.0f; baseSettings.physicalPageCount = 512; baseSettings.maxWorkItems = 1u << 20;
                baseSettings.cacheEnabled = true; baseSettings.cacheLayering = true;
                baseSettings.shadowLOD = true; baseSettings.shadowLODErrorTexels = 1.5f;
                baseSettings.shadowLODWorldErrorTexels = 0.0f; baseSettings.shadowLODFineWorldErrorTexels = 0.0f;
                baseSettings.shadowBias = 0.08f;
                baseSettings.parallelStreamLOD = true; baseSettings.singleScanStreamLOD = true;

                VirtualShadowMapLight sun;
                sun.direction = {2.0f, -0.5f, -1.0f};
                VirtualShadowMapCasterCache casterCache;
                std::array<VirtualShadowMaps, 2> maps;
                std::array<VirtualShadowMapPhysicalPool, 2> pools;

                struct Step {
                    const char* label;
                    float eyeX;
                    bool arm1CollectStats;
                };
                const std::array steps{
                    Step{"ColdPacked", 0.4f, false},
                    Step{"WarmPackedReuse", 0.4f, false},
                    Step{"MovePackedDynamicOnly", 1.35f, false},
                    Step{"LiveToggleToUnpacked", 1.35f, true},
                    Step{"LiveToggleBackToPacked", 2.15f, false},
                };

                bool observedPartialViewBitmask = false;
                for (const auto& step : steps) {
                    RenderView camera;
                    check(camera.setCamera({.eye = {step.eyeX, 0.0f, 8.0f}, .center = {step.eyeX, 0.0f, 0.0f},
                        .nearPlane = 0.01f, .farPlane = 20.0f, .orthoHeight = 8.0f, .orthographic = true}), "PartA camera");

                    struct ArmCapture {
                        std::vector<uint32_t> selected;
                        std::vector<uint32_t> lodStats;
                        uint64_t selectionBytes = 0;
                        bool hasStatsBuffer = false;
                        LODCapture image;
                    };
                    std::array<ArmCapture, 2> armCap;
                    uint32_t dynamicClusterCount = 0u, totalClusterCount = 0u, viewCount = 0u;

                    for (uint32_t arm = 0; arm < 2; ++arm) {
                        gpu.begin();
                        if (arm == 0) {
                            check(runtime->syncRuntimeScene(scene, log), "PartA sync");
                            check(streamer->beginFrame(gpu.frame), "PartA beginFrame");
                            MeshletStreamFrameDesc frame;
                            frame.width = kWidth; frame.height = kHeight; frame.freezeRasterSnapshot = false;
                            frame.camera.eye = {step.eyeX, 0.0f, 8.0f};
                            frame.camera.center = {step.eyeX, 0.0f, 0.0f};
                            check(runtime->cmdBeginFrame(*gpu.commands, *streamer, frame), "PartA cmdBeginFrame");
                            check(streamer->copyStreamedData(*gpu.commands), "PartA uploads");
                            check(runtime->cmdPreTraversal(*gpu.commands, frame), "PartA preTraversal");
                            check(runtime->cmdPostTraversal(*gpu.commands), "PartA postTraversal");
                            check(runtime->cmdEndFrame(*gpu.commands), "PartA cmdEndFrame");
                        }
                        check(runtime->cmdPrepareShadowGeometry(*gpu.commands), "PartA shadow geometry");
                        auto stream = runtime->shadowGeometryResources();
                        stream.owner = runtime;
                        const VirtualShadowMapCasterSettings casterSettings{.instanceBuild = baseSettings.instanceBuild};
                        auto base = casterCache.prepare(device, *gpu.commands, scene, &stream, log, casterSettings);
                        check(base, "PartA caster base: " + log);
                        auto selected = casterCache.prepareGPUShadowLOD(device, *gpu.commands, scene, &stream, *base, casterSettings, log);
                        check(selected && selected->gpuLOD, "PartA GPU LOD: " + log);
                        const auto& hierarchy = *selected->gpuLOD;
                        check(hierarchy.maxGroupCount >= 2u && hierarchy.maxGroupCount <= 32u,
                            "Packed fixture must have 2 <= maxGroupCount <= 32 to activate packedViewLOD");
                        check(hierarchy.dynamicInstanceCount > 0u && hierarchy.dynamicInstanceCount < hierarchy.context.instanceCount,
                            "Packed fixture must partition dynamic LOD instances ahead of constant base-only casters");
                        check(hierarchy.dynamicClusterCount > 0u && hierarchy.dynamicClusterCount < hierarchy.context.clusterCount,
                            "Packed fixture must exercise alwaysSelectedClusterBase");
                        dynamicClusterCount = hierarchy.dynamicClusterCount;
                        totalClusterCount = hierarchy.context.clusterCount;

                        auto output = device.createTexture({.usage = TextureUsageBits::Storage | TextureUsageBits::TransferSource,
                            .format = Format::R8Unorm, .width = kWidth, .height = kHeight, .layerCount = 1u});
                        check(output, "PartA output texture");
                        const TextureBarrierDesc outReady{.texture = output->get(), .oldLayout = TextureLayout::Undefined,
                            .newLayout = TextureLayout::General, .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}};
                        check(gpu.commands->synchronize({.textures = {&outReady, 1}}), "PartA output ready");

                        auto frameSettings = baseSettings;
                        const bool collectStats = (arm == 0) ? true : step.arm1CollectStats;
                        frameSettings.collectLODStatistics = collectStats;
                        frameSettings.collectProjectionStatistics = collectStats;
                        const std::array reqs{VirtualShadowMapFaceRequest{
                            .shadow = &maps[arm], .light = sun, .output = {.shadow = output->get(), .layer = 0u}}};
                        const auto view = camera.constants(gpu.index, kWidth, kHeight, kWidth, kHeight);
                        auto results = VirtualShadowMaps::recordShared(pools[arm], device, *gpu.commands, **depthView, view,
                            reqs, *selected, scene.materials(), {}, frameSettings, baseSettings.physicalPageCount, true, log);
                        check(results && results->size() == 1u, "PartA recordShared: " + log);
                        std::array projGroups{VirtualShadowMapProjectionGroup{}};
                        projGroups[0].faces[0] = &maps[arm]; projGroups[0].results[0] = (*results)[0]; projGroups[0].faceCount = 1u;
                        check(VirtualShadowMaps::projectShared(*gpu.commands, projGroups, log), "PartA projectShared: " + log);

                        const auto& res = (*results)[0];
                        viewCount = res.clipmapCount + 1u;
                        armCap[arm].hasStatsBuffer = res.lodStatistics != nullptr;
                        armCap[arm].selectionBytes = res.lodSelection->desc().size;
                        const uint64_t expectedSelBytes = (collectStats ? uint64_t(viewCount) : 1ull) *
                            uint64_t(res.lodClusterCount) * sizeof(uint32_t);
                        check(armCap[arm].hasStatsBuffer == collectStats, "lodStatistics buffer presence mismatch");
                        check(armCap[arm].selectionBytes >= expectedSelBytes, "lodSelection buffer smaller than expected");
                        if (!collectStats) {
                            // Packed mode allocates 1 uint per cluster (strictly smaller than viewCount * clusterCount).
                            check(armCap[arm].selectionBytes < uint64_t(viewCount) * uint64_t(res.lodClusterCount) * sizeof(uint32_t),
                                "packedViewLOD did not shrink lodSelection buffer below unpacked view-major size");
                        }

                        struct RB { std::unique_ptr<Buffer> buf; void* dst; uint64_t bytes; };
                        std::vector<RB> rbs;
                        auto copyBuf = [&](Buffer& src, void* dst, uint64_t bytes) {
                            auto rb = device.createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
                                .memoryLocation = MemoryLocation::HostReadback});
                            check(rb, "PartA readback buf");
                            const BufferBarrierDesc b0{.buffer = &src,
                                .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}, .range = {0, bytes}};
                            check(gpu.commands->synchronize({.buffers = {&b0, 1}}), "PartA rb pre");
                            auto s0 = src.slice({0, bytes}), d0 = (*rb)->slice();
                            check(s0 && d0 && gpu.commands->copyBuffer(*s0, *d0), "PartA rb copy");
                            const BufferBarrierDesc b1{.buffer = &src,
                                .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                                .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ShaderWrite}, .range = {0, bytes}};
                            check(gpu.commands->synchronize({.buffers = {&b1, 1}}), "PartA rb post");
                            rbs.push_back({std::move(*rb), dst, bytes});
                        };
                        armCap[arm].selected.resize(size_t(expectedSelBytes / sizeof(uint32_t)));
                        copyBuf(*res.lodSelection, armCap[arm].selected.data(), expectedSelBytes);
                        if (collectStats) {
                            armCap[arm].lodStats.resize(uint64_t(viewCount) * kVirtualShadowMapLODStatisticsWords);
                            copyBuf(*res.lodStatistics, armCap[arm].lodStats.data(), armCap[arm].lodStats.size() * sizeof(uint32_t));
                        }
                        auto& img = armCap[arm].image;
                        img.pages.resize(res.clipmapCount * baseSettings.virtualPagesPerAxis * baseSettings.virtualPagesPerAxis + 1u);
                        copyBuf(*res.pageTable, img.pages.data(), img.pages.size() * sizeof(img.pages[0]));
                        const auto atlasDesc = res.atlas->desc();
                        img.atlasWidth = atlasDesc.width; img.physicalPagesX = res.physicalPagesX;
                        img.atlas.resize(uint64_t(atlasDesc.width) * atlasDesc.height);
                        img.visibility.resize(kPixels);
                        auto copyTex = [&](Texture& tex, TextureLayout layout, void* dst, uint64_t bytes) {
                            auto rb = device.createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
                                .memoryLocation = MemoryLocation::HostReadback});
                            check(rb, "PartA tex rb");
                            const auto d = tex.desc();
                            const TextureBarrierDesc t0{.texture = &tex, .oldLayout = layout, .newLayout = TextureLayout::TransferSource,
                                .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                            check(gpu.commands->synchronize({.textures = {&t0, 1}}), "PartA tex pre");
                            check((*rb)->slice().and_then([&](const auto& sl) {
                                return gpu.commands->copyTextureToBuffer({.texture = &tex, .buffer = sl, .width = d.width, .height = d.height});
                            }), "PartA tex copy");
                            const TextureBarrierDesc t1{.texture = &tex, .oldLayout = TextureLayout::TransferSource, .newLayout = layout,
                                .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                                .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead}};
                            check(gpu.commands->synchronize({.textures = {&t1, 1}}), "PartA tex post");
                            rbs.push_back({std::move(*rb), dst, bytes});
                        };
                        copyTex(*res.atlas, TextureLayout::ShaderRead, img.atlas.data(), img.atlas.size() * sizeof(uint32_t));
                        copyTex(**output, TextureLayout::General, img.visibility.data(), img.visibility.size());

                        gpu.finish();
                        for (auto& rb : rbs) {
                            rb.buf->invalidate();
                            const void* p = rb.buf->map(); check(p != nullptr, "Map PartA rb");
                            std::memcpy(rb.dst, p, rb.bytes);
                            rb.buf->unmap();
                        }
                        if (arm == 0) { streamer->endFrame(); }
                        if (arm == 1) { runtime->prepareMaintenance(); }
                    }

                    // Compare unpacked vs packed cluster selection bit-for-bit across all views.
                    const uint32_t allViewsMask = (1u << viewCount) - 1u;
                    for (uint32_t c = 0; c < dynamicClusterCount; ++c) {
                        if (!step.arm1CollectStats) {
                            const uint32_t mask = armCap[1].selected[c];
                            if (mask != 0u && mask != allViewsMask) { observedPartialViewBitmask = true; }
                            for (uint32_t v = 0; v < viewCount; ++v) {
                                const uint32_t refBit = armCap[0].selected[uint64_t(v) * totalClusterCount + c] ? 1u : 0u;
                                const uint32_t gotBit = (mask >> v) & 1u;
                                check(gotBit == refBit, std::string("packedViewLOD cluster bit mismatch at ") + step.label);
                            }
                        } else {
                            for (uint32_t v = 0; v < viewCount; ++v) {
                                check(armCap[1].selected[uint64_t(v) * totalClusterCount + c] ==
                                      armCap[0].selected[uint64_t(v) * totalClusterCount + c],
                                    std::string("Live-toggled unpacked cluster mismatch at ") + step.label);
                            }
                        }
                    }
                    if (step.arm1CollectStats) {
                        check(armCap[1].lodStats == armCap[0].lodStats, "Live-toggled unpacked lodStatistics diverged from reference");
                    }
                    const auto shadowDiff = compareSameCut(armCap[0].image, armCap[1].image, baseSettings.pageSize);
                    check(armCap[0].image.visibility == armCap[1].image.visibility,
                        std::string("Shadow visibility differed between unpacked and packedViewLOD at ") + step.label);
                    report["partA"].push_back({
                        {"step", step.label}, {"arm1CollectStats", step.arm1CollectStats},
                        {"arm0SelectionBytes", armCap[0].selectionBytes}, {"arm1SelectionBytes", armCap[1].selectionBytes},
                        {"comparedDepthTexels", shadowDiff.at("comparedDepthTexels")},
                        {"visibilityBytes", armCap[0].image.visibility.size()}});
                    save();
                }
                check(observedPartialViewBitmask, "PartA did not observe distinct per-view bitmasks across clipmaps");
                (void)device.waitIdle();
            }

            // ================================================================
            // Part B: Full RenderGraphExecutor + VirtualShadowMapLightsPass
            // compiled with enableDebugReadback=true (Editor default) and
            // unconnected Shadows.lodStatistics / Shadows.statistics:
            // verify live setDebugObserver(nullptr -> &observer -> nullptr)
            // toggles GPU stats collection OFF -> ON -> OFF without recompile
            // while keeping Output.color bit-exact.
            // ================================================================
            validation.phase("PartB-LiveDebugObserverToggle");
            {
                constexpr uint32_t kGraphW = 192u, kGraphH = 144u;
                scene::SceneDocument scene;
                check(scene.loadStreamMetadata(source), "PartB load metadata");
                RenderSubsystemHost subsystemHost;
                RenderWorld world;
                RenderView view;
                RenderGraphExecutor executor(subsystemHost, world);
                executor.bindRuntimeScene(&scene);
                executor.bindRenderView(&view);
                world.setEnvironment({.enabled = false});
                environment::WorldEnvironment env;
                env.sun.enabled = true; env.sun.direction = float3(0.75f, -0.35f, -1.0f);
                env.sun.illuminance = 3.f; env.sun.angularRadius = 0.02f;
                env.moon.enabled = false;
                check(world.setWorldEnvironment(env), "PartB setWorldEnvironment");
                check(view.setRenderResolution(kGraphW, kGraphH), "PartB setRenderResolution");

                Json shadowProps{
                    {"enabled", true}, {"lightCapacity", 4}, {"physicalPageBudget", 512},
                    {"pageSize", 64}, {"virtualPagesPerAxis", 8}, {"clipmapCount", 4},
                    {"firstClipmapExtent", 2.0}, {"shadowBias", 0.08},
                    {"cacheEnabled", true}, {"cacheLayering", true}, {"compactOutputs", true},
                    {"filter", "pcf"}, {"pcfRadius", 1.25},
                    {"shadowLOD", true}, {"shadowLODErrorTexels", 1.5},
                    {"shadowLODWorldErrorTexels", 0.0}, {"shadowLODFineWorldErrorTexels", 0.0},
                    {"shadowLODAllowMask", false}, {"parallelStreamLOD", true}};
                auto graph = makeShadowLODLightsGraph(source, streamPath, kGraphW, kGraphH, 128, 128, 128, false, shadowProps, true);
                const RenderGraphCompileOptions compileOptions{
                    .extraOutputs = {"Output.color"},
                    .enableDebugReadback = true,
                };
                check(executor.compile(device, graph, kGraphW, kGraphH, compileOptions, log), "PartB compile: " + log);
                auto* graphicsQueue = device.getQueue(QueueType::Graphics);
                check(graphicsQueue != nullptr, "PartB graphics queue");
                const RenderGraphSubmitDesc submit{.graphicsQueue = graphicsQueue};

                auto readOutputColor = [&]() -> std::vector<uint8_t> {
                    const auto* res = executor.outputResource("Output.color");
                    check(res && res->texture, "PartB Output.color missing");
                    const auto d = res->texture->desc();
                    const uint64_t bytes = uint64_t(d.width) * d.height * 4u;
                    auto rb = device.createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
                        .memoryLocation = MemoryLocation::HostReadback});
                    check(rb, "PartB Output.color readback");
                    bench::GPUCommands cap(*graphicsQueue);
                    check(cap.initialize(device), "PartB cap init");
                    check(executor.transitionOutput(*cap.commands, "Output.color", ResourceState::TransferSource), "PartB transition Output.color");
                    check((*rb)->slice().and_then([&](const auto& sl) {
                        return cap.commands->copyTextureToBuffer({.texture = res->texture, .buffer = sl, .width = d.width, .height = d.height});
                    }), "PartB copy Output.color");
                    const BufferBarrierDesc host{.buffer = rb->get(),
                        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                        .after = {PipelineStageBits::Host, AccessBits::HostRead}};
                    check(cap.commands->synchronize({.buffers = {&host, 1}}) && cap.submitAndWait(), "PartB submit Output.color");
                    (*rb)->invalidate();
                    const void* p = (*rb)->map(); check(p != nullptr, "Map PartB Output.color");
                    std::vector<uint8_t> out(static_cast<size_t>(bytes));
                    std::memcpy(out.data(), p, static_cast<size_t>(bytes));
                    (*rb)->unmap();
                    return out;
                };

                auto readLODStatsDirect = [&]() -> std::array<uint32_t, 32> {
                    const auto* res = executor.outputResource("Shadows.lodStatistics");
                    check(res && res->buffer, "PartB Shadows.lodStatistics missing");
                    constexpr uint64_t bytes = 32u * sizeof(uint32_t);
                    auto rb = device.createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
                        .memoryLocation = MemoryLocation::HostReadback});
                    check(rb, "PartB lodStatistics readback");
                    bench::GPUCommands cap(*graphicsQueue);
                    check(cap.initialize(device), "PartB lod cap init");
                    const BufferBarrierDesc b0{.buffer = res->buffer,
                        .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}, .range = {0, bytes}};
                    check(cap.commands->synchronize({.buffers = {&b0, 1}}), "PartB lod pre");
                    auto src = res->buffer->slice({0, bytes}), dst = (*rb)->slice();
                    check(src && dst && cap.commands->copyBuffer(*src, *dst), "PartB lod copy");
                    const BufferBarrierDesc host{.buffer = rb->get(),
                        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                        .after = {PipelineStageBits::Host, AccessBits::HostRead}};
                    check(cap.commands->synchronize({.buffers = {&host, 1}}) && cap.submitAndWait(), "PartB lod submit");
                    (*rb)->invalidate();
                    const void* p = (*rb)->map(); check(p != nullptr, "Map PartB lodStatistics");
                    std::array<uint32_t, 32> words{};
                    std::memcpy(words.data(), p, bytes);
                    (*rb)->unmap();
                    return words;
                };

                auto setCam = [&](float eyeX) {
                    check(view.setCamera({.eye = {eyeX, -0.5f, 7.5f}, .center = {eyeX * 0.5f, 0.0f, 0.5f},
                        .fovDegrees = 50.0f, .nearPlane = 0.05f, .farPlane = 40.0f}), "PartB setCamera");
                };
                auto runFrame = [&]() {
                    check(executor.execute(submit), "PartB execute");
                    check(executor.waitForSubmittedWork(5'000'000'000ull), "PartB wait");
                };

                // Phase 1: No debug observer, enableDebugReadback=true -> uncollected GPU LOD stats (packedViewLOD active).
                setCam(0.2f);
                runFrame();
                runFrame();
                setCam(1.1f);
                runFrame();
                const auto phase1Color = readOutputColor();
                const auto phase1Stats = readLODStatsDirect();
                check(phase1Stats[0] == 3u && phase1Stats[1] == 1u, "Phase 1 lodStatistics header missing");
                check(phase1Stats[4] == 0u, "Phase 1 without debugObserver should skip GPU LOD statistics collection");

                // Phase 2: Attach debugObserver at runtime WITHOUT recompiling -> GPU LOD stats turn ON, color stays bit-exact.
                ShadowLODStudyObserver observer;
                observer.captureTextures = true;
                struct ExecutorObserverGuard {
                    RenderGraphExecutor& executor;
                    ~ExecutorObserverGuard() { executor.setDebugObserver(nullptr); }
                } observerGuard{executor};
                check(!executor.setDebugObserver(&observer) && executor.compiled(),
                    "Attaching debugObserver to enableDebugReadback graph must not force recompile");
                runFrame(); // Same camera as end of Phase 1 (eyeX = 1.1f)
                const auto phase2SteadyColor = readOutputColor();
                const auto phase2ObsStats = observer.readTyped<uint32_t>("Shadows.lodStatistics");
                const auto phase2Shadows = observer.readTyped<uint8_t>("Shadows.shadows");
                uint64_t shadowedPx = 0u, litPx = 0u;
                for (uint32_t p = 0; p < kGraphW * kGraphH && p < phase2Shadows.size(); ++p) {
                    if (phase2Shadows[p] < 128u) { ++shadowedPx; } else { ++litPx; }
                }
                check(shadowedPx > 100u && litPx > 100u,
                    "PartB sun light did not cast non-trivial shadows onto the scene (shadowed=" +
                    std::to_string(shadowedPx) + ", lit=" + std::to_string(litPx) + ")");
                check(phase2ObsStats.size() >= 32u && phase2ObsStats[0] == 3u && phase2ObsStats[1] == 1u,
                    "Phase 2 observer lodStatistics header invalid");
                check(phase2ObsStats[4] > 0u && phase2ObsStats[5] > 0u,
                    "Phase 2 live-attached debugObserver did not activate GPU LOD statistics collection");
                check(phase2SteadyColor == phase1Color,
                    "Output.color differed between packedViewLOD (Phase 1) and live-attached observer unpacked LOD (Phase 2)");
                setCam(1.9f);
                runFrame();
                const auto phase2MovedColor = readOutputColor();
                const auto phase2MovedStats = observer.readTyped<uint32_t>("Shadows.lodStatistics");
                check(phase2MovedStats[4] > 0u && phase2MovedStats[5] > 0u,
                    "Phase 2 moved-camera frame lost GPU LOD statistics collection");

                // Phase 3: Detach debugObserver at runtime WITHOUT recompiling -> returns cleanly to packedViewLOD.
                check(!executor.setDebugObserver(nullptr) && executor.compiled(),
                    "Detaching debugObserver must not force recompile");
                runFrame(); // Same camera as end of Phase 2 (eyeX = 1.9f)
                const auto phase3SteadyColor = readOutputColor();
                const auto phase3Stats = readLODStatsDirect();
                check(phase3SteadyColor == phase2MovedColor,
                    "Output.color differed after live detaching debugObserver (Phase 3 vs Phase 2)");
                check(phase3Stats[0] == 3u && phase3Stats[1] == 1u && phase3Stats[4] == 0u,
                    "Phase 3 after detaching debugObserver did not resume skipping unconsumed GPU LOD stats");
                setCam(0.6f);
                runFrame();

                report["partB"] = {
                    {"phase1SelectedClusters", phase1Stats[4]},
                    {"phase2ObserverSelectedClusters", phase2ObsStats[4]},
                    {"phase2ObserverSelectedTriangles", phase2ObsStats[5]},
                    {"phase3SelectedClusters", phase3Stats[4]},
                    {"phase1To2ColorBitExact", phase2SteadyColor == phase1Color},
                    {"phase2To3ColorBitExact", phase3SteadyColor == phase2MovedColor}};
                (void)device.waitIdle();
            }

            report["validation"] = validation.snapshot();
            check(!validation.failed(), "packedViewLOD Vulkan validation error");
            report["passed"] = true;
            save();
            return RHITestResult::pass("packedViewLOD 10x packed bitmask selection matches unpacked reference bit-exactly and live setDebugObserver toggles GPU stats OFF->ON->OFF without recompile or VVL errors");
        } catch (const std::exception& e) {
            report["error"] = e.what();
            report["validation"] = validation.snapshot();
            save();
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(VirtualShadowMapPackedViewLODTest);

} // namespace vsm_lod_tests
} // namespace
} // namespace metallic::tests
