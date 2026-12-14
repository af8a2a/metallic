#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/Streamer/MeshletStreamResidency.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/Scene.h"
#include "RHITest.h"
#include <gtest/gtest.h>
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/RenderPass/BuiltinPass/StreamRayTracingBindings.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace metallic::tests {
namespace {

using namespace render;

struct LODFixture {
    scene::RenderPrimitive primitive;
    std::vector<MeshletLODGroupRecord> groups;
    std::vector<GPUSceneGPUMeshletRecord> clusters;
    std::vector<GPUSceneGPUInstanceRecord> instances;
    std::vector<VisibleClusterRecord> candidates;
};

LODFixture makeLodFixture()
{
    LODFixture f;
    f.primitive.positions = {float3(0, 0, 0), float3(1, 0, 0), float3(0, 1, 0)};
    f.primitive.meshletLodVertices = {0, 1, 2};
    f.primitive.meshletLodTriangles = {0, 1, 2};
    const uint32_t counts[] = {2, 2, 1, 3, 1};
    const uint32_t levels[] = {0, 0, 0, 1, 2};
    const float errors[] = {.1f, .5f, .02f, 2.f, 2.5f};
    for (uint32_t g = 0; g < 5; ++g) {
        scene::MeshletLODGroup group;
        group.clusterOffset = static_cast<uint32_t>(f.clusters.size());
        group.clusterCount = counts[g];
        group.lodLevel = levels[g];
        group.maxQuadricError = errors[g];
        group.boundingSphereCenter = float3(g == 0 ? -2.f : g == 1 ? 2.f : 0.f, 0, 0);
        group.boundingSphereRadius = g < 3 ? 1.f : 5.f;
        f.primitive.meshletLodGroups.push_back(group);
        for (uint32_t c = 0; c < counts[g]; ++c) {
            const uint32_t refined = g == 3 ? (c < 2 ? 0u : 1u) : g == 4 ? 3u : UINT32_MAX;
            scene::MeshletCluster cluster;
            cluster.vertexCount = 3;
            cluster.triangleCount = 1;
            cluster.lodLevel = levels[g];
            cluster.lodGroupIndex = g;
            cluster.refinedGroupIndex = static_cast<int32_t>(refined);
            f.primitive.meshletLodClusters.push_back(cluster);
            GPUSceneGPUMeshletRecord gpu;
            gpu.lod = {levels[g], g, refined, 0};
            f.clusters.push_back(gpu);
        }
    }
    GPUSceneGPUInstanceRecord instance;
    instance.worldMatrix = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    instance.identity[3] = GPUSceneGPUInstanceVisible;
    f.instances.push_back(instance);
    for (uint32_t c = 0; c < f.clusters.size(); ++c) { f.candidates.push_back({c, 0, 7, 0}); }
    return f;
}

RHITestResult runMeshletLodReferenceCutAndMetadata()
{
        auto f = makeLodFixture();
        std::string reason;
        if (!buildMeshletLodMetadata(f.primitive, f.groups, reason)) { return RHITestResult::fail(reason); }
        MeshletLODView view;
        view.forward[3] = 1;
        view.projection = {1000, .5f, 100, 1.5f};
        const auto check = [&](std::initializer_list<uint32_t> expected, uint32_t manual = UINT32_MAX) {
            auto result = selectMeshletLodReference(f.groups, f.clusters, f.instances, f.candidates, view, 17, manual);
            std::vector<uint32_t> ids;
            for (const auto& selected : result) {
                if (selected.instanceIndex != 0 || selected.geometryIndex != 7 || selected.recordIndex != selected.clusterIndex + 17) { return false; }
                ids.push_back(selected.clusterIndex);
            }
            return ids == std::vector<uint32_t>(expected);
        };
        if (!check({2, 3, 4, 5, 6}) || !check({0, 1, 2, 3, 4}, 0) ||
            !check({4, 5, 6, 7}, 1) || !check({4, 8}, 31)) {
            return RHITestResult::fail("mixed cut, shared generating group or early terminal coverage is incorrect");
        }
        view.projection[3] = .5f;
        if (!check({0, 1, 2, 3, 4})) { return RHITestResult::fail("smaller pixel error did not refine"); }
        view.projection[3] = 8;
        if (!check({4, 5, 6, 7})) { return RHITestResult::fail("larger pixel error did not coarsen"); }
        view.projection[3] = 30;
        if (!check({4, 8})) { return RHITestResult::fail("root cut omitted an early terminal"); }
        view.forward[3] = 0;
        view.eye = {0, 0, 100, .1f};
        auto& instance = f.instances.front();
        float base = meshletLodPixelError(f.groups[0], instance, view);
        instance.worldMatrix[4] = 3;
        float sheared = meshletLodPixelError(f.groups[0], instance, view);
        if (!(sheared > base)) { return RHITestResult::fail("shear is not included in projected error"); }
        view.eye[2] = .1f;
        if (meshletLodPixelError(f.groups[0], instance, view) != FLT_MAX) { return RHITestResult::fail("near-plane intersection did not request detail"); }
        f.primitive.meshletLodClusters.back().refinedGroupIndex = 4;
        if (buildMeshletLodMetadata(f.primitive, f.groups, reason) || !f.groups.empty()) {
            return RHITestResult::fail("cyclic metadata was accepted");
        }
        return RHITestResult::pass("mixed-depth roots, many-to-one refinement, pixel threshold, manual cuts, shear and invalid DAG");
}

TEST(RHICPU, meshlet_lod_reference_cut_and_metadata)
{
    const RHITestResult result = runMeshletLodReferenceCutAndMetadata();
    EXPECT_TRUE(result.passed) << result.message;
}

RHITestResult runMeshletLodDisplayPixelThreshold()
{
        auto fixture = makeLodFixture();
        std::string reason;
        if (!buildMeshletLodMetadata(fixture.primitive, fixture.groups, reason)) {
            return RHITestResult::fail(reason);
        }
        std::vector<MeshletLODGroupRange> ranges;
        std::vector<uint32_t> refined;
        for (const auto& group : fixture.primitive.meshletLodGroups) {
            ranges.push_back({group.clusterOffset, group.clusterCount});
        }
        for (const auto& cluster : fixture.clusters) { refined.push_back(cluster.lod[2]); }
        const std::vector<uint8_t> drawable(fixture.groups.size(), 1);
        constexpr uint32_t kDisplayHeight = 1080;
        constexpr float kDisplayPixelError = 1.5f;
        const auto referenceCut = [&](const MeshletLODView& view) {
            return selectMeshletLodReference(fixture.groups, fixture.clusters, fixture.instances,
                fixture.candidates, view);
        };
        const auto streamCut = [&](const MeshletLODView& view) {
            return selectStreamMeshletLodReference(fixture.groups, ranges, refined, drawable,
                fixture.instances.front(), view);
        };
        for (bool orthographic : {false, true}) {
            MeshletLODView native;
            native.eye = {0, 0, 50, .1f};
            native.forward[3] = orthographic ? 1.f : 0.f;
            native.projection = {float(kDisplayHeight), .577350269f, 60.f, kDisplayPixelError};
            const auto expectedReference = referenceCut(native);
            const auto expectedStream = streamCut(native);
            std::vector<uint32_t> expectedClusters;
            for (const auto& selected : expectedReference) { expectedClusters.push_back(selected.clusterIndex); }
            if (expectedReference.empty() || !expectedStream.valid || expectedStream.selectedClusters != expectedClusters) {
                return RHITestResult::fail("CPU reference and fully drawable streaming fixture disagree");
            }
            bool legacyCutChanged = false;
            for (uint32_t renderHeight : {1080u, 720u, 540u, 2160u}) {
                auto scaled = native;
                scaled.projection[0] = float(renderHeight);
                scaled.projection[3] = meshletLodRenderPixelThreshold(kDisplayPixelError, renderHeight, kDisplayHeight);
                const auto actualStream = streamCut(scaled);
                if (referenceCut(scaled) != expectedReference || !actualStream.valid ||
                    actualStream.selectedClusters != expectedStream.selectedClusters ||
                    actualStream.activeGroups != expectedStream.activeGroups ||
                    actualStream.requestedGroups != expectedStream.requestedGroups) {
                    return RHITestResult::fail("Display-pixel cut changed with render height " + std::to_string(renderHeight));
                }
                // Ensure this fixture detects the old internal-pixel policy.
                scaled.projection[3] = kDisplayPixelError;
                legacyCutChanged |= referenceCut(scaled) != expectedReference &&
                    streamCut(scaled).selectedClusters != expectedStream.selectedClusters;
            }
            if (!legacyCutChanged) { return RHITestResult::fail("Resolution regression fixture never crosses a LOD boundary"); }
        }
        struct ThresholdCase {
            uint32_t renderHeight, displayHeight;
            float expected;
        };
        const ThresholdCase thresholds[] = {{720, 1080, 1.f}, {540, 1080, .75f},
            {2160, 1080, 3.f}, {720, 0, 1.5f}, {0, 0, 1.5f}, {0, 1080, 1.5f / 1080.f}};
        for (const auto& test : thresholds) {
            const float actual = meshletLodRenderPixelThreshold(1.5f, test.renderHeight, test.displayHeight);
            // Multiplying a rounded ratio can differ by one ULP from dividing
            // the pixel error directly, notably for a zero render extent.
            const float tolerance = 4.f * std::numeric_limits<float>::epsilon() * test.expected;
            if (!std::isfinite(actual) || std::abs(actual - test.expected) > tolerance) {
                return RHITestResult::fail("Threshold conversion failed for render/display height " +
                    std::to_string(test.renderHeight) + "/" + std::to_string(test.displayHeight) +
                    ": expected " + std::to_string(test.expected) + ", actual " + std::to_string(actual));
            }
        }
        return RHITestResult::pass("Perspective/orthographic streaming cuts remain stable across native, Quality, Performance and supersampling; missing sizes are safe");
}

TEST(RHICPU, meshlet_lod_display_pixel_threshold)
{
    const RHITestResult result = runMeshletLodDisplayPixelThreshold();
    EXPECT_TRUE(result.passed) << result.message;
}

RHITestResult runStreamRayQualityViewParameters()
{
        using namespace builtin_pass;
        ViewCameraConstants camera{};
        camera.eye[0] = 2.f;
        camera.eye[1] = 3.f;
        camera.eye[2] = 4.f;
        camera.center[0] = -2.f;
        camera.center[1] = -3.f;
        camera.center[2] = -4.f;
        camera.upProjection[1] = 1.f;
        camera.viewport[3] = 1.0471975512f; // 60 degrees, as consumed by primary rays.
        camera.clipOrtho[0] = .01f;
        camera.clipOrtho[1] = 200.f;
        camera.clipOrtho[2] = 6.f;
        for (bool orthographic : {false, true}) {
            camera.upProjection[3] = orthographic ? 1.f : 0.f;
            for (uint32_t height : {1080u, 720u, 540u, 2160u}) {
                const uint32_t width = height * 16u / 9u;
                MeshletStreamFrameDesc view;
                describeStreamRayView(camera, width, height, 1080, {{"lodPixelError", 2.25f}, {"lodBias", -1.f},
                    {"rtOffscreenErrorScale", 4.f}, {"rtLodHysteresis", .3f}}, view);
                if (view.width != width || view.height != height || view.displayHeight != 1080 ||
                    view.lodPixelError != 2.25f || view.lodBias != -1.f || view.rtOffscreenErrorScale != 4.f ||
                    view.rtLodHysteresis != .3f || view.preserveRasterLod) {
                    return RHITestResult::fail("ViewCameraConstants dropped quality properties or confused render/display extent");
                }
                const float error = meshletLodRenderPixelThreshold(
                    view.lodPixelError * std::exp2(view.lodBias), view.height, view.displayHeight);
                if (std::abs(error / float(height) - 1.125f / 1080.f) > 1e-7f) {
                    return RHITestResult::fail("Ray view quality changes with internal rendering scale");
                }
                const float eye[] = {view.camera.eye.x, view.camera.eye.y, view.camera.eye.z};
                const float center[] = {view.camera.center.x, view.camera.center.y, view.camera.center.z};
                const float up[] = {view.camera.up.x, view.camera.up.y, view.camera.up.z};
                for (int axis = 0; axis != 3; ++axis) {
                    if (eye[axis] != camera.eye[axis] || center[axis] != camera.center[axis] ||
                        up[axis] != camera.upProjection[axis]) {
                        return RHITestResult::fail("Streaming camera diverged from primary rays");
                    }
                }
                if (std::abs(view.camera.fovDegrees - 60.f) > 1e-4f || view.camera.znear != .01f ||
                    view.camera.zfar != 200.f || view.camera.orthoHeight != 6.f ||
                    view.camera.orthographic != orthographic) {
                    return RHITestResult::fail("ViewCameraConstants projection parameters changed during quality binding");
                }
                // Missing properties must reset prior frame settings, and a missing
                // display extent deliberately falls back to the render extent.
                applyStreamRayLODSettings({{"rtOffscreenErrorScale", 3.f}, {"rtLodHysteresis", .4f}}, view, true);
                if (!view.preserveRasterLod || view.rtOffscreenErrorScale != 3.f || view.rtLodHysteresis != .4f) {
                    return RHITestResult::fail("Shared raster/RT producer lost its raster quality requirement");
                }
                describeStreamRayView(camera, width, height, 0, RenderGraphProperties::object(), view);
                if (view.displayHeight != 0 || view.lodPixelError != 1.5f || view.lodBias != 0.f ||
                    view.rtOffscreenErrorScale != 2.f || view.rtLodHysteresis != .2f || view.preserveRasterLod ||
                    meshletLodRenderPixelThreshold(view.lodPixelError, view.height, view.displayHeight) != 1.5f) {
                    return RHITestResult::fail("ViewCameraConstants quality defaults retained stale properties");
                }
            }
        }
        return RHITestResult::pass("ViewCameraConstants preserves camera, display-scale invariant quality, overrides and defaults");
}

TEST(RHICPU, stream_ray_quality_view_parameters)
{
    const RHITestResult result = runStreamRayQualityViewParameters();
    EXPECT_TRUE(result.passed) << result.message;
}

RHITestResult runMeshletLodRayDistanceAndHysteresis()
{
        GPUSceneGPUInstanceRecord instance;
        instance.worldMatrix = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        MeshletLODGroupRecord group{.sphere = {0, 0, 0, 1}, .error = .25f};
        MeshletLODView view;
        view.eye = {0, 0, 20, .1f};
        view.projection = {1000, .5f, 10, 1};
        const auto close = [](float actual, float expected) {
            return std::isfinite(actual) && std::abs(actual - expected) < std::max(1e-5f, std::abs(expected) * 1e-5f);
        };
        const float expected = 250.f / 18.75f;
        for (const std::array<float, 4>& forward : {std::array<float, 4>{0, 0, -1, 0},
                 {1, 0, 0, 0}, {0, 0, 1, 0}, {0, 1, 0, 0}, {.6f, 0, .8f, 0}}) {
            view.forward = forward;
            if (!close(meshletLodRayPixelError(group, instance, view), expected)) {
                return RHITestResult::fail("Rotating the camera changed RT distance quality");
            }
        }
        view.forward = {0, 0, 1, 0};
        if (meshletLodPixelError(group, instance, view) != FLT_MAX ||
            !close(meshletLodRayPixelError(group, instance, view), expected)) {
            return RHITestResult::fail("Behind-camera RT geometry must use finite distance while raster keeps its projection metric");
        }
        view.eye[2] = 0;
        if (meshletLodRayPixelError(group, instance, view) != FLT_MAX) {
            return RHITestResult::fail("Eye inside the error-expanded RT sphere must request detail");
        }
        view.eye[2] = 1.3f;
        if (meshletLodRayPixelError(group, instance, view) != FLT_MAX) {
            return RHITestResult::fail("RT sphere within the near limit must request detail");
        }
        view.forward[3] = 1;
        if (!close(meshletLodRayPixelError(group, instance, view), 25.f)) {
            return RHITestResult::fail("Orthographic RT quality must depend on ortho height, not distance");
        }
        view.eye[2] = 100;
        if (!close(meshletLodRayPixelError(group, instance, view), 25.f)) {
            return RHITestResult::fail("Orthographic RT quality changed with camera distance");
        }
        // The Gram-matrix row-sum bound is sqrt(13) for this shear. A nonzero
        // local center and translation additionally verify world-center mapping.
        instance.worldMatrix[4] = 3;
        instance.worldMatrix[12] = 5;
        group.sphere = {1, 2, 3, 1};
        view.eye = {12, 2, 23, .1f};
        view.forward = {0, 0, -1, 0};
        const float scale = std::sqrt(13.f);
        const float expectedShear = .25f * scale * 1000.f / (20.f - 1.25f * scale);
        if (!close(meshletLodRayPixelError(group, instance, view), expectedShear) || expectedShear <= expected) {
            return RHITestResult::fail("RT distance metric lost conservative shear scaling or world-center transformation");
        }
        group.error = 0;
        if (meshletLodRayPixelError(group, instance, view) != 0) {
            return RHITestResult::fail("Zero-error RT group requested refinement");
        }
        bool wanted = false;
        struct Step { float error; bool expected; };
        for (const auto step : {Step{.7f, false}, {.9f, false}, {1.f, false}, {1.1f, true}, {1.01f, true},
                 {.99f, true}, {.85f, true}, {.8f, false}, {.79f, false}, {.9f, false}, {1.01f, true}}) {
            wanted = meshletLodRayNeedsFine(step.error, 1.f, .2f, wanted);
            if (wanted != step.expected) { return RHITestResult::fail("RT hysteresis switched inside the dual-threshold band"); }
        }
        if (!meshletLodRayNeedsFine(1.5f, 1.f, .2f, false) ||
            meshletLodRayNeedsFine(1.5f, 2.f, .2f, false) ||
            meshletLodRayNeedsFine(.9f, 1.f, 0.f, true)) {
            return RHITestResult::fail("Offscreen error scaling or disabled hysteresis changed threshold semantics");
        }
        return RHITestResult::pass("RT distance is rotation-stable, conservative under shear and near spheres, with reversible dual thresholds");
}

TEST(RHICPU, meshlet_lod_ray_distance_and_hysteresis)
{
    const RHITestResult result = runMeshletLodRayDistanceAndHysteresis();
    EXPECT_TRUE(result.passed) << result.message;
}

RHITestResult runMeshletLodMetricConservatismAndBvhMonotonicity()
{
    const auto close = [](float actual, float expected, float rel = 1e-4f) {
        return std::isfinite(actual) && std::abs(actual - expected) <= std::max(1e-5f, std::abs(expected) * rel);
    };

    GPUSceneGPUInstanceRecord instance;
    instance.worldMatrix = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    instance.identity[3] = GPUSceneGPUInstanceVisible;
    MeshletLODView view;
    view.eye = {0, 0, 0, 0.05f};
    view.forward = {0, 0, -1, 0};
    view.projection = {1080.f, 0.577350269f, 10.f, 1.5f};
    const float focal = view.projection[0] / (2.f * view.projection[1]);

    // Axis 1: Off-axis flat-plane perspective stretch strictly increases raster
    // error with screen angle while RT error stays rotation-invariant.
    float previousRaster = 0.f;
    float baselineRay = 0.f;
    for (float degrees : {0.f, 20.f, 38.f, 45.f}) {
        const float radians = degrees * 3.14159265358979323846f / 180.f;
        const float distance = 20.f;
        const float rho = distance * std::sin(radians);
        const float z = distance * std::cos(radians);
        MeshletLODGroupRecord group{.sphere = {rho, 0.f, -z, 1.f}, .error = 0.05f};
        const float raster = meshletLodPixelError(group, instance, view);
        const float ray = meshletLodRayPixelError(group, instance, view);
        const float centerFlatPlane = group.error * focal * distance / (z * z);
        if (!std::isfinite(raster) || !(raster >= centerFlatPlane) || !(raster >= ray)) {
            return RHITestResult::fail("Raster error failed flat-plane perspective conservatism");
        }
        if (degrees == 0.f) {
            baselineRay = ray;
        } else {
            if (!(raster > previousRaster) || !close(ray, baselineRay)) {
                return RHITestResult::fail("Off-axis screen angle broke raster monotonicity or RT rotation invariance");
            }
        }
        previousRaster = raster;
    }

    // Axis 2: Near-plane boundary forces FLT_MAX when error-expanded sphere touches near.
    const MeshletLODGroupRecord nearTouching{.sphere = {0.f, 0.f, -1.09f, 1.f}, .error = 0.05f};
    const MeshletLODGroupRecord nearClear{.sphere = {0.f, 0.f, -1.15f, 1.f}, .error = 0.05f};
    if (meshletLodPixelError(nearTouching, instance, view) != FLT_MAX ||
        meshletLodRayPixelError(nearTouching, instance, view) != FLT_MAX ||
        !std::isfinite(meshletLodPixelError(nearClear, instance, view)) ||
        !std::isfinite(meshletLodRayPixelError(nearClear, instance, view))) {
        return RHITestResult::fail("Near-plane boundary did not enforce FLT_MAX exactly at minZ <= near");
    }

    // Axis 3: Rotated parent non-uniform scale diag(4, 1, 1) * Rz(45) introduces
    // off-diagonal Gram terms; Gershgorin stays exact (4.0) while max-col drops to sqrt(8.5).
    const float invSqrt2 = 0.7071067811865475244f;
    GPUSceneGPUInstanceRecord axisNonUniform = instance;
    axisNonUniform.worldMatrix = {4, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    GPUSceneGPUInstanceRecord rotatedNonUniform = instance;
    rotatedNonUniform.worldMatrix = {
        4.f * invSqrt2, invSqrt2, 0.f, 0.f,
        -4.f * invSqrt2, invSqrt2, 0.f, 0.f,
        0.f, 0.f, 1.f, 0.f,
        0.f, 0.f, 0.f, 1.f
    };
    MeshletLODView scaleView = view;
    scaleView.eye = {0.f, 0.f, 30.f, 0.05f};
    const MeshletLODGroupRecord originGroup{.sphere = {0.f, 0.f, 0.f, 1.f}, .error = 0.05f};
    const float axisRay = meshletLodRayPixelError(originGroup, axisNonUniform, scaleView);
    const float rotRay = meshletLodRayPixelError(originGroup, rotatedNonUniform, scaleView);
    const float nonConservativeMaxCol = std::sqrt(8.5f);
    const float nonConservativeRef = originGroup.error * nonConservativeMaxCol * focal / (30.f - nonConservativeMaxCol);
    if (!close(axisRay, rotRay) || !(rotRay > nonConservativeRef)) {
        return RHITestResult::fail("Rotated parent non-uniform scale lost exact singular-value conservatism");
    }

    // Axis 4: 3D shear (columns (1,0,0), (1,1,0), (1,1,1)) has sigma_max ~= 2.24698,
    // Gershgorin scale = sqrt(6) ~= 2.44949 <= 3^(1/4) * sigma_max.
    GPUSceneGPUInstanceRecord shear3d = instance;
    shear3d.worldMatrix = {1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1};
    const float gershgorinShear = std::sqrt(6.f);
    const float exactSigmaShear = 2.2469796f;
    const float expectedShearRay = originGroup.error * gershgorinShear * focal /
        (30.f - (originGroup.sphere[3] + originGroup.error) * gershgorinShear);
    const float actualShearRay = meshletLodRayPixelError(originGroup, shear3d, scaleView);
    if (!close(actualShearRay, expectedShearRay) ||
        !(gershgorinShear >= exactSigmaShear) ||
        !(gershgorinShear <= std::pow(3.f, 0.25f) * exactSigmaShear)) {
        return RHITestResult::fail("3D shear scale diverged from the [1, 3^(1/4)] Gershgorin bound");
    }

    // BVH sphere-containment monotonicity across off-axis, non-uniform scale, and shear.
    const MeshletLODGroupRecord inner{.sphere = {6.f, 2.f, -18.f, 0.7f}, .error = 0.04f};
    const float centerDelta = std::hypot(6.f - 5.f, 2.f - 1.5f, -18.f - (-18.5f));
    const MeshletLODGroupRecord outer{.sphere = {5.f, 1.5f, -18.5f, centerDelta + 0.7f + 0.25f}, .error = 0.05f};
    for (const auto& candidate : {instance, rotatedNonUniform, shear3d}) {
        const float innerRaster = meshletLodPixelError(inner, candidate, view);
        const float outerRaster = meshletLodPixelError(outer, candidate, view);
        const float innerRay = meshletLodRayPixelError(inner, candidate, view);
        const float outerRay = meshletLodRayPixelError(outer, candidate, view);
        if (!(outerRaster >= innerRaster) || !(outerRay >= innerRay)) {
            return RHITestResult::fail("Containing outer sphere did not conservatively bound inner sphere error");
        }
    }

    // Verify BVH pruning matches exhaustive stream selection under edge, scale, and shear transforms.
    auto fixture = makeLodFixture();
    std::string reason;
    if (!buildMeshletLodMetadata(fixture.primitive, fixture.groups, reason)) {
        return RHITestResult::fail(reason);
    }
    std::vector<MeshletLODGroupRange> ranges;
    std::vector<uint32_t> refined;
    for (const auto& group : fixture.primitive.meshletLodGroups) {
        ranges.push_back({group.clusterOffset, group.clusterCount});
    }
    for (const auto& cluster : fixture.clusters) { refined.push_back(cluster.lod[2]); }
    std::vector<MeshletLODBVHNode> bvh;
    if (!buildMeshletLodBvh(fixture.groups, bvh, reason)) { return RHITestResult::fail(reason); }
    const std::vector<uint8_t> drawable(fixture.groups.size(), 1);
    MeshletLODView bvhView = view;
    bvhView.eye = {-12.f, 4.f, 45.f, 0.05f};
    bvhView.forward = {0.35f, -0.1f, -0.9313968f, 0.f};
    for (const auto& candidate : {instance, rotatedNonUniform, shear3d}) {
        const auto exhaustive = selectStreamMeshletLodReference(
            fixture.groups, ranges, refined, drawable, candidate, bvhView);
        const auto accelerated = selectStreamMeshletLodReference(
            fixture.groups, ranges, refined, drawable, candidate, bvhView, UINT32_MAX, UINT32_MAX, {}, bvh);
        if (!exhaustive.valid || !accelerated.valid ||
            exhaustive.selectedClusters != accelerated.selectedClusters ||
            exhaustive.activeGroups != accelerated.activeGroups) {
            return RHITestResult::fail("BVH pruning diverged from exhaustive cut under off-axis/non-uniform/shear transform");
        }
    }

    return RHITestResult::pass("Screen-edge stretch, rotated non-uniform scale, 3D shear [1, 3^(1/4)] bound, and BVH monotonicity verified");
}

TEST(RHICPU, meshlet_lod_metric_conservatism_and_bvh_monotonicity)
{
    const RHITestResult result = runMeshletLodMetricConservatismAndBvhMonotonicity();
    EXPECT_TRUE(result.passed) << result.message;
}

RHITestResult runStreamerResidencyS1FlagInvariantsAndLatencyEquivalence()
{
    const std::filesystem::path sourcePath =
        std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/StandfordBunny/scene.gltf";
    const std::filesystem::path assetPath =
        std::filesystem::temp_directory_path() / "metallic_s1_residency_invariants.meshstream.bin";
    struct TempFileGuard {
        std::filesystem::path path;
        ~TempFileGuard()
        {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } tempGuard{assetPath};

    scene::Scene scene;
    if (!scene.load(sourcePath)) {
        return RHITestResult::fail("Scene::load failed: " + scene.lastLoadResult().error);
    }
    std::string reason;
    if (!scene::buildMeshletStreamAsset(
            scene::MeshletStreamAssetBuildDesc{
                .scene = &scene,
                .sourcePath = sourcePath,
                .outputPath = assetPath,
                .compressionMode = scene::MeshletStreamPayloadCompression::None,
            },
            reason)) {
        return RHITestResult::fail("buildMeshletStreamAsset failed: " + reason);
    }

    scene::MeshletStreamAsset asset;
    if (!asset.open(assetPath, reason)) {
        return RHITestResult::fail("MeshletStreamAsset::open failed: " + reason);
    }
    if (asset.pageCount() < 6u) {
        return RHITestResult::fail("Bunny stream asset needs at least 6 pages for residency invariant tests");
    }

    const auto align256 = [](uint64_t bytes) { return ((bytes + 255ull) / 256ull) * 256ull; };
    const uint64_t capacity = align256(asset.maxPagePayloadBytes()) * 4ull;

    for (const bool immediate : {false, true}) {
        MeshletStreamResidencyManager residency;
        const MeshletStreamResidencyDesc desc{
            .asset = &asset,
            .maxResidentBytes = capacity,
            .maxResidentPages = 4u,
            .queuedFrameCount = 1u,
            .unloadDelayFrames = 2u,
            .measurePageLatency = true,
            .immediateGpuRequests = immediate,
            .completionDrivenUploads = false,
        };
        if (!residency.initialize(desc, reason)) {
            return RHITestResult::fail("MeshletStreamResidencyManager::initialize failed: " + reason);
        }

        const auto checkInvariants = [&](const char* stage) -> std::string {
            if (!residency.verifyPageStatusBitsInvariant()) {
                return std::string("Page status bitset invariant violated at: ") + stage;
            }
            const auto summary = residency.demandLatencySummary();
            const auto snap = residency.latencySnapshot();
            if (summary.enabled != snap.enabled ||
                summary.pendingDemand != snap.pendingDemand ||
                summary.pendingPrefetch != snap.pendingPrefetch ||
                summary.abandonedDemand != snap.abandonedDemand ||
                summary.abandonedPrefetch != snap.abandonedPrefetch ||
                summary.demandToDrawable.count != snap.milliseconds[size_t(MeshletStreamLatencyStage::DemandToDrawable)].count) {
                return std::string("demandLatencySummary diverged from latencySnapshot at: ") + stage;
            }
            return {};
        };

        if (auto err = checkInvariants("post-initialize"); !err.empty()) { return RHITestResult::fail(err); }

        CPUProfileRecorder profiler;
        residency.beginFrame(&profiler);
        if (auto err = checkInvariants("beginFrame-1"); !err.empty()) { return RHITestResult::fail(err); }

        // 1. Lock fallback page 0 -> excluded from latency tracking, queued -> inFlight bit set.
        const uint32_t rootPage = 0u;
        if (!residency.lockFallbackPages(std::span(&rootPage, 1u), reason)) {
            return RHITestResult::fail("lockFallbackPages failed: " + reason);
        }
        if (auto err = checkInvariants("lockFallbackPages"); !err.empty()) { return RHITestResult::fail(err); }

        // 2. Request page 1 (admitted & queued) and send mixed GPU feedback:
        //    rootPage (excluded), page 1 (in-flight), page 2 (prefetch), page 2 (promoted to demand),
        //    page 3 (prefetch), pages 4 & 5 (budget-blocked after maxResidentPages=4), UINT32_MAX (invalid).
        (void)residency.requestPage(1u);
        if (auto err = checkInvariants("requestPage-1"); !err.empty()) { return RHITestResult::fail(err); }

        const uint32_t mixedLoads[] = {
            rootPage,
            1u,
            2u | kStreamPrefetchPageTag,
            2u,
            3u | kStreamPrefetchPageTag,
            4u,
            5u,
            4u,
            UINT32_MAX,
        };
        const float priorities[] = {10.f, 8.f, 1.f, 5.f, 2.f, 4.f, 3.f, 6.f, 1.f};
        const uint32_t unusedIds[] = {1u, 4u, 5u, UINT32_MAX};
        (void)residency.consumeGpuRequests(
            StreamGPURequestBatch{
                .loadPageIds = mixedLoads,
                .unloadPageIds = unusedIds,
                .frameIndex = 1u,
                .residentDemandFeedback = true,
                .loadPriorities = priorities,
                .taggedPrefetchRequests = true,
            },
            &profiler);
        if (auto err = checkInvariants("consumeGpuRequests-mixed"); !err.empty()) { return RHITestResult::fail(err); }

        // Verify the expected profiler scopes exist (Reset / latency tracking, Track merged demand, and Refresh request liveness when immediate).
        const auto hasScope = [&](std::string_view name) {
            return std::any_of(profiler.sections.begin(), profiler.sections.end(),
                [name](const RenderGraphProfileSection& s) { return s.name == name; });
        };
        if (!hasScope("Reset / latency tracking") || !hasScope("Track merged demand")) {
            return RHITestResult::fail("Missing expected S1 profiler scopes in beginFrame/consumeGpuRequests");
        }
        if (immediate && !hasScope("Refresh request liveness")) {
            return RHITestResult::fail("Missing Refresh request liveness scope in immediate admission mode");
        }

        // Root page is excluded; pages {1, 2, 4, 5} are pendingDemand, page {3} is pendingPrefetch.
        const auto afterMixed = residency.demandLatencySummary();
        if (!afterMixed.enabled || afterMixed.pendingDemand != 4u || afterMixed.pendingPrefetch != 1u) {
            return RHITestResult::fail("Unexpected pending counts after mixed demand/prefetch/promotion batch");
        }

        // 3. Pin & unpin a fallback page and verify status bit transitions.
        const bool pinnedPage2 = residency.tryPinFallbackPage(2u);
        if (auto err = checkInvariants("tryPinFallbackPage"); !err.empty()) { return RHITestResult::fail(err); }
        if (pinnedPage2) {
            residency.unpinFallbackPage(2u);
            if (auto err = checkInvariants("unpinFallbackPage"); !err.empty()) { return RHITestResult::fail(err); }
        }

        // 4. Unload queued page 1 -> PendingUnload -> complete unload -> erase -> re-request (page-ID reuse).
        if (!residency.unloadPage(1u)) {
            return RHITestResult::fail("unloadPage(1) failed");
        }
        if (auto err = checkInvariants("unloadPage-1"); !err.empty()) { return RHITestResult::fail(err); }

        // Advance frames so queued request tasks, pending unloads, and overdue queued loads all run.
        for (uint32_t step = 0; step < 8u; ++step) {
            profiler.reset();
            residency.beginFrame(&profiler);
            if (auto err = checkInvariants("advance-frame"); !err.empty()) { return RHITestResult::fail(err); }
            // Keep page 5 demanded so it stays live while stale queued loads cancel and expire.
            const uint32_t keepAlive[] = {5u};
            (void)residency.consumeGpuRequests(
                StreamGPURequestBatch{
                    .loadPageIds = keepAlive,
                    .frameIndex = step + 2u,
                },
                &profiler);
            if (auto err = checkInvariants("keepAlive-consume"); !err.empty()) { return RHITestResult::fail(err); }
        }

        // Re-request previously unloaded/erased page 1 to verify clean page-ID reuse without stale bits.
        const uint32_t reused[] = {1u};
        (void)residency.consumeGpuRequests(reused);
        if (auto err = checkInvariants("page-id-reuse"); !err.empty()) { return RHITestResult::fail(err); }

        // Reset and verify cleared bitsets, then re-initialize with measurePageLatency=false.
        residency.reset();
        if (auto err = checkInvariants("post-reset"); !err.empty()) { return RHITestResult::fail(err); }

        auto disabledDesc = desc;
        disabledDesc.measurePageLatency = false;
        if (!residency.initialize(disabledDesc, reason)) {
            return RHITestResult::fail("Disabled latency re-initialize failed: " + reason);
        }
        if (auto err = checkInvariants("disabled-latency-init"); !err.empty()) { return RHITestResult::fail(err); }
        residency.beginFrame();
        if (!residency.lockFallbackPages(std::span(&rootPage, 1u), reason)) {
            return RHITestResult::fail("Disabled latency lockFallbackPages failed: " + reason);
        }
        (void)residency.consumeGpuRequests(mixedLoads);
        if (auto err = checkInvariants("disabled-latency-consume"); !err.empty()) { return RHITestResult::fail(err); }
        if (residency.demandLatencySummary().enabled) {
            return RHITestResult::fail("Disabled latency mode reported demandLatencySummary().enabled == true");
        }
    }

    return RHITestResult::pass("S1 page status bitsets, latency batch tracking, demandLatencySummary, cancel/reuse and reset invariants verified");
}

TEST(RHICPU, streamer_residency_s1_flag_invariants_and_latency_equivalence)
{
    const RHITestResult result = runStreamerResidencyS1FlagInvariantsAndLatencyEquivalence();
    EXPECT_TRUE(result.passed) << result.message;
}

} // namespace
} // namespace metallic::tests
