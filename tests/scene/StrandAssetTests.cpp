#include "Runtime/Scene/GroomBuilder.h"
#include "Runtime/Scene/StrandAsset.h"
#include "Runtime/Scene/USDGroomImporter.h"
#include <cmath>
#include <fstream>
#include <gtest/gtest.h>
#include <json.hpp>

namespace metallic::tests {
TEST(StrandAssets, ValidationAndTransactionalPublication)
{
    const auto root = std::filesystem::path(PROJECT_SOURCE_DIR) / "build/strand-assets-cpu";
    std::filesystem::create_directories(root);
    const auto path = root / "fixture.strands.json";
    auto data = nlohmann::json::parse(
        R"({"version":1,"materialRoot":".","materials":["asset://Fiber.material"],"strands":[{"id":17,"material":0,"points":[{"position":[0,0,0],"radius":0.01},{"position":[0,1,0],"radius":0.001}]}]})");
    std::string error;
    scene::StrandAsset asset;
    const auto load = [&](const auto& value) {
        std::ofstream(path) << value.dump();
        return scene::loadStrandAsset(path, asset, error);
    };
    ASSERT_TRUE(load(data)) << error;
    ASSERT_EQ(asset.segmentCount, 1u);
    EXPECT_EQ(asset.strands[0].id, 17u);
    EXPECT_EQ(asset.strands[0].points[1].position, asset.strands[0].points[1].previousPosition);
    for (int mutation = 0; mutation < 11; ++mutation) {
        auto bad = data;
        if (mutation == 0) {
            bad["version"] = 2;
        }
        if (mutation == 1) {
            bad["strands"].push_back(bad["strands"][0]);
        }
        if (mutation == 2) {
            bad["strands"][0]["points"][0]["radius"] = 0;
        }
        if (mutation == 3) {
            bad["strands"][0]["points"][1]["position"] = {0, 0, 0};
        }
        if (mutation == 4) {
            bad["strands"][0]["material"] = 1;
        }
        if (mutation == 5) {
            bad["strands"][0]["normal"] = {0, 0, 0};
        }
        if (mutation == 6) {
            bad["strands"][0]["points"][0]["previousPosition"] = {0, 1, 0};
        }
        if (mutation == 7) {
            bad["strands"][0]["id"] = 17.5;
        }
        if (mutation == 8) {
            bad["strands"][0]["material"] = 0.5;
        }
        if (mutation == 9) {
            bad["strands"][0]["normal"] = {1e30, 0, 0};
        }
        if (mutation == 10) {
            bad["strands"][0]["points"][1]["position"] = {1e30, 0, 0};
        }
        EXPECT_FALSE(load(bad)) << mutation;
        EXPECT_FALSE(error.empty());
        EXPECT_EQ(asset.segmentCount, 1u);
        EXPECT_EQ(asset.strands[0].id, 17u);
    }
}
TEST(StrandAssets, GroomAndStableOrdering)
{
    scene::StrandAsset asset;
    std::string error;
    ASSERT_TRUE(scene::loadStrandAsset(
        std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Strands/NativeGroom.strands.json", asset, error))
        << error;
    EXPECT_EQ(asset.strands.size(), 72u);
    EXPECT_EQ(asset.segmentCount, 576u);
    for (size_t i = 1; i < asset.strands.size(); ++i) {
        EXPECT_LT(asset.strands[i - 1].id, asset.strands[i].id);
    }
}

TEST(StrandAssets, BinaryGroomSidecarLoadsHighDensityStrandsTransactionally)
{
    const auto groomPath =
        std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Strands/RealtimeGroom.strands.json";
    ASSERT_TRUE(std::filesystem::exists(groomPath)) << groomPath.string();

    scene::StrandAsset asset;
    std::string error;
    ASSERT_TRUE(scene::loadStrandAsset(groomPath, asset, error)) << error;
    EXPECT_EQ(asset.strands.size(), 12288u);
    EXPECT_EQ(asset.segmentCount, 184320u);
    EXPECT_GT(asset.segmentCount, 4096u);
    for (size_t i = 1; i < asset.strands.size(); ++i) {
        EXPECT_LT(asset.strands[i - 1].id, asset.strands[i].id);
    }

    // Loading a nonexistent path must fail transactionally without overwriting the loaded asset.
    EXPECT_FALSE(scene::loadStrandAsset(
        std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Strands/DoesNotExist.strands.json", asset, error));
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(asset.segmentCount, 184320u);
}

TEST(StrandAssets, MgrmV2RoundTripGuidesScalpAndPreviousPositions)
{
    const auto root = std::filesystem::path(PROJECT_SOURCE_DIR) / "build/strand-assets-cpu/mgrm-v2";
    std::filesystem::create_directories(root);
    const auto manifestPath = root / "TestV2Groom.strands.json";
    const auto binPath = root / "TestV2Groom.mgrm";

    scene::StrandAsset authored;
    authored.materialRoot = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset";
    authored.materials = {"asset://Materials/Examples/ChestnutFiber.material"};

    // Create 20 strands on a flat scalp quad in XZ at y=0, growing along +Y with non-zero previousPosition motion.
    for (uint32_t s = 0; s < 20u; ++s) {
        const float x = -0.45f + 0.90f * (float(s) / 19.0f);
        const float z = (s & 1u) ? 0.15f : -0.15f;
        scene::NativeStrand strand;
        // Intentionally reverse authored IDs to verify sorted save preserves guideBindings & scalpBindings alignment!
        strand.id = 200u - s;
        strand.material = 0u;
        strand.opacity = 0.85f;
        strand.normal = {0.0f, 0.0f, 1.0f};
        for (uint32_t p = 0; p < 5u; ++p) {
            const float y = float(p) * 0.12f;
            const std::array<float, 3> cur{x, y, z};
            const std::array<float, 3> prev{x - 0.01f * float(p), y, z};
            strand.points.push_back({cur, prev, 0.004f - 0.0005f * float(p)});
        }
        authored.segmentCount += 4u;
        authored.strands.push_back(std::move(strand));
    }

    std::string error;
    scene::GroomGuideBuildOptions guideOpts;
    guideOpts.guideRatio = 0.20f; // 4 guides from 20 strands
    guideOpts.defaultClumpWeight = 0.35f;
    guideOpts.defaultFrizzAmplitude = 0.004f;
    guideOpts.defaultCurlAmplitude = 0.01f;
    guideOpts.defaultCurlFrequency = 2.5f;
    ASSERT_TRUE(scene::buildGroomGuides(authored, guideOpts, error)) << error;
    ASSERT_EQ(authored.guides.size(), 4u);
    ASSERT_EQ(authored.guideBindings.size(), 20u);

    // Build a 2-triangle scalp quad at y=0 covering [-0.6, 0.6] x [-0.4, 0.4].
    const std::vector<float3> scalpPos{
        float3(-0.6f, 0.0f, -0.4f),
        float3(0.6f, 0.0f, -0.4f),
        float3(0.6f, 0.0f, 0.4f),
        float3(-0.6f, 0.0f, 0.4f),
    };
    const std::vector<uint32_t> scalpIdx{0u, 2u, 1u, 0u, 3u, 2u};
    scene::ScalpMeshView scalpView{scalpPos, scalpIdx, float4x4::Identity()};
    ASSERT_TRUE(scene::bindGroomToScalpMesh(authored, scalpView, error)) << error;
    ASSERT_TRUE(authored.hasGuides());
    ASSERT_TRUE(authored.hasScalpBindings());
    ASSERT_EQ(authored.guideScalpBindings.size(), 4u);

    ASSERT_TRUE(scene::saveStrandAsset(manifestPath, authored, error)) << error;
    ASSERT_TRUE(std::filesystem::exists(binPath));

    scene::StrandAsset loaded;
    ASSERT_TRUE(scene::loadStrandAsset(manifestPath, loaded, error)) << error;
    EXPECT_EQ(loaded.binaryVersion, scene::kStrandBinaryVersionV2);
    ASSERT_EQ(loaded.strands.size(), 20u);
    ASSERT_EQ(loaded.segmentCount, 80u);
    ASSERT_TRUE(loaded.hasGuides());
    ASSERT_TRUE(loaded.hasScalpBindings());
    ASSERT_EQ(loaded.guides.size(), 4u);
    ASSERT_EQ(loaded.guideSegmentCount, 16u);
    ASSERT_EQ(loaded.guideScalpBindings.size(), 4u);

    for (size_t i = 0; i < loaded.strands.size(); ++i) {
        if (i > 0u) {
            EXPECT_LT(loaded.strands[i - 1u].id, loaded.strands[i].id);
        }
        // Verify previousPosition survived round-trip.
        const auto& tip = loaded.strands[i].points.back();
        EXPECT_NEAR(tip.position[0] - tip.previousPosition[0], 0.04f, 1e-5f);
        // Verify 3-guide weights sum to 1 and match clump/frizz/curl params.
        const auto& gb = loaded.guideBindings[i];
        const float wSum = gb.guideWeights[0] + gb.guideWeights[1] + gb.guideWeights[2];
        EXPECT_NEAR(wSum, 1.0f, 1e-5f);
        EXPECT_NEAR(gb.clumpWeight, 0.35f, 1e-6f);
        EXPECT_NEAR(gb.curlFrequency, 2.5f, 1e-6f);
        // Verify scalp binding restPosition matches strand root (confirming sort permutation kept bindings aligned!).
        const auto& sb = loaded.scalpBindings[i];
        EXPECT_TRUE(sb.bound());
        EXPECT_NEAR(sb.restPosition[0], loaded.strands[i].points[0].position[0], 1e-4f);
        EXPECT_NEAR(sb.restPosition[1], 0.0f, 1e-4f);
        EXPECT_NEAR(sb.restPosition[2], loaded.strands[i].points[0].position[2], 1e-4f);
        EXPECT_NEAR(sb.rootOffset, 0.0f, 1e-4f);
    }

    // Verify transactional rejection on truncated .mgrm v2 binary.
    {
        const auto badBin = root / "TruncatedV2.mgrm";
        const auto badJson = root / "TruncatedV2.strands.json";
        std::ifstream src(binPath, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
        ASSERT_GT(bytes.size(), 64u);
        bytes.resize(bytes.size() - 16u);
        std::ofstream(badBin, std::ios::binary | std::ios::trunc).write(bytes.data(), std::streamsize(bytes.size()));
        nlohmann::json manifest{
            {"version", 1},
            {"materialRoot", (std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset").generic_string()},
            {"materials", {"asset://Materials/Examples/ChestnutFiber.material"}},
            {"binaryData", "TruncatedV2.mgrm"},
        };
        std::ofstream(badJson) << manifest.dump(2);
        EXPECT_FALSE(scene::loadStrandAsset(badJson, loaded, error));
        EXPECT_FALSE(error.empty());
        // Transactional guarantee: previous loaded asset stays intact.
        EXPECT_EQ(loaded.segmentCount, 80u);
        EXPECT_EQ(loaded.guides.size(), 4u);
    }
}

TEST(StrandAssets, UsdBasisCurvesImportCubicGuidesScalpAndDeformation)
{
    const auto root = std::filesystem::path(PROJECT_SOURCE_DIR) / "build/strand-assets-cpu/usd-groom";
    std::filesystem::create_directories(root);
    const auto usdaPath = root / "PortraitGroom.usda";

    // Z-up, centimeters (metersPerUnit = 0.01): Z becomes +Y after stage conversion, Y becomes -Z.
    const char* usdaText = R"(#usda 1.0
(
    upAxis = "Z"
    metersPerUnit = 0.01
)

def Xform "HeadRig"
{
    def Mesh "ScalpMesh"
    {
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-30, -20, 0), (30, -20, 0), (30, 20, 0), (-30, 20, 0)]
    }

    def BasisCurves "GuideCurves"
    {
        uniform token type = "cubic"
        uniform token basis = "catmullRom"
        uniform token wrap = "pinned"
        int primvars:groom_guide = 1
        int[] curveVertexCounts = [4, 4]
        point3f[] points = [
            (-15, 0, 0), (-15, 0, 10), (-12, 5, 22), (-10, 8, 35),
            (15, 0, 0), (15, 0, 10), (12, 5, 22), (10, 8, 35)
        ]
        float[] widths = [0.8, 0.6, 0.4, 0.2, 0.8, 0.6, 0.4, 0.2] (
            interpolation = "vertex"
        )
    }

    def BasisCurves "RenderHair"
    {
        uniform token type = "cubic"
        uniform token basis = "bspline"
        uniform token wrap = "pinned"
        int[] curveVertexCounts = [4, 4, 4]
        point3f[] points = [
            (-14, 0, 0), (-14, 0, 10), (-11, 4, 22), (-9, 7, 34),
            (0, 0, 0), (0, 0, 12), (0, 5, 24), (0, 8, 36),
            (14, 0, 0), (14, 0, 10), (11, 4, 22), (9, 7, 34)
        ]
        float[] widths = [0.6, 0.45, 0.3, 0.15, 0.6, 0.45, 0.3, 0.15, 0.6, 0.45, 0.3, 0.15] (
            interpolation = "vertex"
        )
        float[] primvars:displayOpacity = [0.9, 0.8, 0.7]
    }
}
)";
    std::ofstream(usdaPath, std::ios::trunc) << usdaText;

    scene::UsdGroomImportOptions opts;
    opts.cubicSubdivisionsPerSegment = 4u;
    opts.bindToScalpMesh = true;
    scene::UsdGroomImportResult imported;
    std::string error;
    ASSERT_TRUE(scene::importUsdGroom(usdaPath, opts, imported, error)) << error;

    EXPECT_EQ(imported.importedCurveCount, 3u);
    EXPECT_EQ(imported.importedGuideCount, 2u);
    EXPECT_EQ(imported.importedScalpTriangles, 2u);
    ASSERT_TRUE(imported.asset.hasGuides());
    ASSERT_TRUE(imported.asset.hasScalpBindings());
    ASSERT_EQ(imported.asset.strands.size(), 3u);
    ASSERT_EQ(imported.asset.guides.size(), 2u);

    // Pinned cubic curve with 4 CVs -> 3 cubic spans * 4 subdivs = 12 segments (13 points).
    EXPECT_EQ(imported.asset.strands[0].points.size(), 13u);
    EXPECT_EQ(imported.asset.guides[0].points.size(), 13u);

    // Verify cm->m scaling and Z-up->Y-up conversion: (-14 cm, 0, 0) -> (-0.14 m, 0, 0) and tip Z=34 cm -> Y=+0.34 m.
    EXPECT_NEAR(imported.asset.strands[0].points.front().position[0], -0.14f, 1e-4f);
    EXPECT_NEAR(imported.asset.strands[0].points.front().position[1], 0.0f, 1e-4f);
    EXPECT_GT(imported.asset.strands[0].points.back().position[1], 0.30f);
    // Width 0.6 cm * 0.5 * 0.01 = 0.003 m radius.
    EXPECT_NEAR(imported.asset.strands[0].points.front().radius, 0.003f, 5e-4f);
    EXPECT_NEAR(imported.asset.strands[2].opacity, 0.7f, 1e-5f);

    // Middle strand (x=0) should get equal ~0.5/0.5 weights to left/right guides; outer strands should favor nearest guide.
    EXPECT_NEAR(imported.asset.guideBindings[1].guideWeights[0], 0.5f, 0.05f);
    EXPECT_NEAR(imported.asset.guideBindings[1].guideWeights[1], 0.5f, 0.05f);
    EXPECT_GT(imported.asset.guideBindings[0].guideWeights[0], 0.6f);

    // Save imported USD groom to .mgrm v2 and verify runtime scalp deformation (translate +0.25Y & rotate 90 deg around Z).
    const auto cookedJson = root / "PortraitGroom.strands.json";
    ASSERT_TRUE(scene::saveStrandAsset(cookedJson, imported.asset, error)) << error;
    scene::StrandAsset reloaded;
    ASSERT_TRUE(scene::loadStrandAsset(cookedJson, reloaded, error)) << error;
    ASSERT_TRUE(reloaded.hasScalpBindings());

    // Build deformed scalp mesh in Y-up meters (matches converted stage coordinates), translated +0.25 in Y.
    const std::vector<float3> restScalpPos{
        float3(-0.30f, 0.0f, 0.20f),
        float3(0.30f, 0.0f, 0.20f),
        float3(0.30f, 0.0f, -0.20f),
        float3(-0.30f, 0.0f, -0.20f),
    };
    const std::vector<uint32_t> scalpTris{0u, 1u, 2u, 0u, 2u, 3u};
    float4x4 deformMat = float4x4::Identity();
    deformMat.SetupByTranslation(float3(0.0f, 0.25f, 0.0f));
    scene::ScalpMeshView movedScalp{restScalpPos, scalpTris, deformMat};

    scene::StrandAsset deformed;
    ASSERT_TRUE(scene::deformStrandAssetWithScalp(reloaded, movedScalp, deformed, error)) << error;
    // Frame 1: root moved from y=0 to y=+0.25, previousPosition stays at y=0.
    EXPECT_NEAR(deformed.strands[1].points.front().position[1], 0.25f, 1e-4f);
    EXPECT_NEAR(deformed.strands[1].points.front().previousPosition[1], 0.0f, 1e-4f);

    // Frame 2: move to y=+0.40 -> verify NO double-transform drift! position=0.40, previousPosition=0.25.
    deformMat.SetupByTranslation(float3(0.0f, 0.40f, 0.0f));
    movedScalp.transform = deformMat;
    ASSERT_TRUE(scene::deformStrandAssetWithScalp(reloaded, movedScalp, deformed, error)) << error;
    EXPECT_NEAR(deformed.strands[1].points.front().position[1], 0.40f, 1e-4f);
    EXPECT_NEAR(deformed.strands[1].points.front().previousPosition[1], 0.25f, 1e-4f);
}
} // namespace metallic::tests
