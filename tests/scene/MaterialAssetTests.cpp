#include "Runtime/Material/MaterialAsset.h"
#include "Runtime/Material/MaterialAssetFields.h"
#include "Runtime/Scene/SceneDocument.h"
#include <gtest/gtest.h>
#include <fstream>

namespace metallic::tests {
namespace {

using namespace material;
using Json = nlohmann::json;

class MaterialAssets : public ::testing::Test
{
protected:
    std::filesystem::path root;
    std::string error;
    MaterialDefinition definition = defaultOpenPBRDefinition();

    void SetUp() override
    {
        root = std::filesystem::path(PROJECT_SOURCE_DIR) / "build/material-phase1-cpu" /
            ::testing::UnitTest::GetInstance()->current_test_info()->name();
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root);
        write("OpenPBR.materialdef", serializeMaterialDefinition(definition));
    }

    void write(const char* name, const std::string& text)
    {
        std::ofstream(root / name, std::ios::binary) << text;
    }

    MaterialInstance instance()
    {
        MaterialInstance result;
        result.definition = "asset://OpenPBR.materialdef";
        return result;
    }

    void loadScene(scene::SceneDocument& document)
    {
        const auto source = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/LookDev/OpenPBRDefault";
        std::ifstream stream(source / "OpenPbrDefault.gltf");
        auto gltf = Json::parse(stream);
        for (auto& buffer : gltf["buffers"]) {
            const auto name = buffer["uri"].get<std::string>();
            std::filesystem::copy_file(source / name, root / name, std::filesystem::copy_options::overwrite_existing);
        }
        write("Scene.gltf", gltf.dump());
        std::filesystem::remove(root / "Scene.metallic_scene.json");
        ASSERT_TRUE(document.load(root / "Scene.gltf")) << document.lastLoadResult().error;
    }
};

TEST_F(MaterialAssets, FiberAssetRoundTripInheritanceAndDomainValidation)
{
    auto fiber = defaultRTXCRChiangDefinition();
    write("Fiber.materialdef", serializeMaterialDefinition(fiber));
    MaterialDefinition decoded;
    ASSERT_TRUE(deserializeMaterialDefinition(serializeMaterialDefinition(fiber), decoded, error)) << error;
    EXPECT_EQ(decoded.implementation, "RTXCRChiang.DOTS");
    EXPECT_TRUE(decoded.schema.resources.empty());
    MaterialAssetLibrary library(root);
    scene::RenderMaterial source;
    source.rtxcrHair = true;
    source.rtxcrHairMelanin = 0.3f;
    source.rtxcrHairLongitudinalRoughness = 0.17f;
    source.rtxcrHairCuticleAngleDegrees = -2;
    source.doubleSided = true;
    MaterialInstance parent;
    ASSERT_TRUE(createMaterialInstance(source, "asset://Fiber.materialdef", fiber, {}, parent, error)) << error;
    ASSERT_TRUE(library.save("asset://Parent.material", parent, error)) << error;
    MaterialInstance child;
    child.definition = parent.definition;
    child.parent = "asset://Parent.material";
    child.parameters["azimuthalRoughness"] = 0.4;
    ASSERT_TRUE(library.save("asset://Child.material", child, error)) << error;
    ResolvedMaterialInstance resolved;
    ASSERT_TRUE(library.resolve("asset://Child.material", resolved, error)) << error;
    scene::RenderMaterial result;
    ASSERT_TRUE(lowerMaterialInstance(resolved, {}, result, error)) << error;
    EXPECT_TRUE(result.rtxcrHair);
    EXPECT_TRUE(result.doubleSided);
    EXPECT_FLOAT_EQ(result.rtxcrHairMelanin, source.rtxcrHairMelanin);
    EXPECT_FLOAT_EQ(result.rtxcrHairLongitudinalRoughness, source.rtxcrHairLongitudinalRoughness);
    EXPECT_FLOAT_EQ(result.rtxcrHairAzimuthalRoughness, 0.4f);
    EXPECT_FLOAT_EQ(result.rtxcrHairCuticleAngleDegrees, -2);
    child.parameters["roughness"] = 0.2;
    EXPECT_FALSE(library.resolve(child, resolved, error));
    child.parameters.erase("roughness");
    child.parameters["longitudinalRoughness"] = 0;
    EXPECT_FALSE(library.save("asset://Child.material", child, error));
    child.parameters.erase("longitudinalRoughness");
    child.valueParameters["0"] = {1, 0, 0, 0};
    EXPECT_FALSE(library.resolve(child, resolved, error));
    child.valueParameters.clear();
    child.featurePolicies["metalness"] = "specialization";
    EXPECT_FALSE(library.resolve(child, resolved, error));
    auto document = Json::parse(serializeMaterialDefinition(fiber));
    document["surfaceProgram"] = Json::object();
    EXPECT_FALSE(deserializeMaterialDefinition(document.dump(), decoded, error));
    auto surface = instance();
    surface.parameters["melanin"] = 0.5;
    EXPECT_FALSE(library.resolve(surface, resolved, error));
}

TEST_F(MaterialAssets, PersistedOpenPBRImplementationMigratesWithoutLosingDefaults)
{
    EXPECT_EQ(definition.implementation, "OpenPBRComposite.Surface");
    auto persisted = Json::parse(serializeMaterialDefinition(definition));
    persisted["implementation"] = "OpenPBRComposite.Legacy";
    persisted["defaults"]["parameters"]["roughness"] = 0.37;
    persisted["defaults"]["parameters"]["baseColor"] = {0.2, 0.4, 0.6};
    write("PreviousOpenPBR.materialdef", persisted.dump());

    MaterialAssetLibrary library(root);
    auto asset = instance();
    asset.definition = "asset://PreviousOpenPBR.materialdef";
    ResolvedMaterialInstance resolved;
    ASSERT_TRUE(library.resolve(asset, resolved, error)) << error;
    EXPECT_EQ(resolved.definition.implementation, "OpenPBRComposite.Surface");
    scene::RenderMaterial material;
    ASSERT_TRUE(lowerMaterialInstance(resolved, {}, material, error)) << error;
    EXPECT_FALSE(material.rtxcrHair);
    EXPECT_FLOAT_EQ(material.roughnessFactor, 0.37f);
    EXPECT_FLOAT_EQ(material.baseColorFactor.x, 0.2f);
    EXPECT_FLOAT_EQ(material.baseColorFactor.y, 0.4f);
    EXPECT_FLOAT_EQ(material.baseColorFactor.z, 0.6f);
    const auto saved = Json::parse(serializeMaterialDefinition(resolved.definition));
    EXPECT_EQ(saved["implementation"], "OpenPBRComposite.Surface");
    EXPECT_EQ(saved["defaults"]["parameters"]["roughness"], 0.37);
    auto previousDefinition = resolved.definition;
    previousDefinition.implementation = "OpenPBRComposite.Legacy";
    EXPECT_EQ(Json::parse(serializeMaterialDefinition(previousDefinition))["implementation"],
        "OpenPBRComposite.Surface");
}

TEST_F(MaterialAssets, FiberSceneEditsPersistReloadAndValidateTransactionally)
{
    const auto fiber = defaultRTXCRChiangDefinition();
    write("Fiber.materialdef", serializeMaterialDefinition(fiber));
    MaterialInstance asset;
    asset.definition = "asset://Fiber.materialdef";
    asset.parameters["melanin"] = 0.2;
    MaterialAssetLibrary library(root);
    ASSERT_TRUE(library.save("asset://Fiber.material", asset, error)) << error;
    scene::SceneDocument document;
    loadScene(document);
    ASSERT_TRUE(document.setMaterialAsset(0, "asset://Fiber.material", root, error)) << error;
    EXPECT_TRUE(document.materials()[0].rtxcrHair);
    auto edited = document.materials()[0];
    edited.rtxcrHairCuticleAngleDegrees = 5;
    const auto revision = document.materialRevision();
    ASSERT_TRUE(document.setMaterialProperties(0, edited));
    EXPECT_GT(document.materialRevision(), revision);
    edited.rtxcrHairIor = 0;
    EXPECT_FALSE(document.setMaterialProperties(0, edited));
    asset.parameters["melanin"] = 0.7;
    ASSERT_TRUE(library.save("asset://Fiber.material", asset, error)) << error;
    ASSERT_TRUE(document.reloadMaterialAsset(0, error)) << error;
    EXPECT_FLOAT_EQ(document.materials()[0].rtxcrHairMelanin, 0.7f);
    EXPECT_FLOAT_EQ(document.materials()[0].rtxcrHairCuticleAngleDegrees, 5);
    ASSERT_TRUE(document.save(error)) << error;
    scene::SceneDocument reloaded;
    ASSERT_TRUE(reloaded.load(document.documentPath())) << reloaded.documentWarning();
    EXPECT_TRUE(reloaded.documentWarning().empty()) << reloaded.documentWarning();
    EXPECT_TRUE(reloaded.materials()[0].rtxcrHair);
    EXPECT_FLOAT_EQ(reloaded.materials()[0].rtxcrHairMelanin, 0.7f);
    EXPECT_FLOAT_EQ(reloaded.materials()[0].rtxcrHairCuticleAngleDegrees, 5);
}

TEST_F(MaterialAssets, FeatureSignaturesSeparateProgramVisibilityAndPipeline)
{
    scene::RenderMaterial value;
    value.metallicFactor = 0;
    const auto original = resolveMaterialFeatures(value);
    value.baseColorFactor.x = 0.2f;
    value.roughnessFactor = 0.3f;
    value.baseColorTexture.textureIndex = 42;
    EXPECT_EQ(resolveMaterialFeatures(value).programSignature, original.programSignature);
    for (const auto* mode : {"MASK", "BLEND"}) {
        value.alphaMode = mode;
        const auto changed = resolveMaterialFeatures(value);
        EXPECT_EQ(changed.programSignature, original.programSignature);
        EXPECT_NE(changed.visibilitySignature, original.visibilitySignature);
        EXPECT_EQ(changed.pipelineSignature, original.pipelineSignature);
    }
    value.alphaMode = "OPAQUE";
    value.doubleSided = true;
    const auto twoSided = resolveMaterialFeatures(value);
    EXPECT_EQ(twoSided.programSignature, original.programSignature);
    EXPECT_EQ(twoSided.visibilitySignature, original.visibilitySignature);
    EXPECT_NE(twoSided.pipelineSignature, original.pipelineSignature);
    uint32_t categories = 0;
    for (const auto& descriptor : materialFeatureDescriptors()) { categories |= descriptor.categories; }
    EXPECT_EQ(categories, 63u);
}

TEST_F(MaterialAssets, FeatureAutoConservativelyClassifiesClosures)
{
    scene::RenderMaterial value;
    EXPECT_EQ(resolveMaterialFeatures(value).surfaceProgram, SurfaceProgramClass::Conductor);
    value.metallicRoughnessTexture.textureIndex = 12;
    EXPECT_EQ(resolveMaterialFeatures(value).surfaceProgram, SurfaceProgramClass::Opaque);
    value.featurePolicies.metalness = FeaturePolicy::Specialization;
    EXPECT_EQ(resolveMaterialFeatures(value).surfaceProgram, SurfaceProgramClass::Opaque);
    value.metallicFactor = 0;
    EXPECT_EQ(resolveMaterialFeatures(value).surfaceProgram, SurfaceProgramClass::Dielectric);
    value.featurePolicies.metalness = FeaturePolicy::Dynamic;
    EXPECT_EQ(resolveMaterialFeatures(value).surfaceProgram, SurfaceProgramClass::Opaque);
    value.featurePolicies.transmission = FeaturePolicy::Dynamic;
    EXPECT_EQ(resolveMaterialFeatures(value).surfaceProgram, SurfaceProgramClass::General);
    value.featurePolicies = {};
    value.transmissionFactor = 0.5f;
    EXPECT_EQ(resolveMaterialFeatures(value).surfaceProgram, SurfaceProgramClass::General);
    value.transmissionFactor = 0;
    value.valueProgram = R"({"version":1,"metallic":{"op":"parameter","index":0}})";
    const auto graph = resolveMaterialFeatures(value);
    EXPECT_EQ(graph.surfaceProgram, SurfaceProgramClass::General);
    value.valueParameters[0] = 0.9f;
    value.valueProgram = R"({ "metallic": {"index":0,"op":"parameter"}, "version":1 })";
    EXPECT_EQ(resolveMaterialFeatures(value).programSignature, graph.programSignature);
    value.valueProgram = R"({"version":1,"metallic":{"op":"parameter","index":1}})";
    EXPECT_NE(resolveMaterialFeatures(value).programSignature, graph.programSignature);
    value.valueProgram.clear();
    EXPECT_EQ(resolveMaterialFeatures(value, FeatureCompileTarget::RayHit).surfaceProgram, SurfaceProgramClass::General);
}

TEST_F(MaterialAssets, CoverageAndTransmissionHaveSeparateSignatures)
{
    scene::RenderMaterial value;
    value.alphaMode = "MASK";
    const auto baseline = resolveMaterialFeatures(value);
    value.valueProgram = R"({"version":1,"coverage":{"op":"parameter","index":0}})";
    const auto coverage = resolveMaterialFeatures(value);
    EXPECT_EQ(coverage.programSignature, baseline.programSignature);
    EXPECT_NE(coverage.visibilitySignature, baseline.visibilitySignature);
    value.valueParameters[0] = 0.4f;
    EXPECT_EQ(resolveMaterialFeatures(value).visibilitySignature, coverage.visibilitySignature);
    value.transmissionFactor = 0.9f;
    EXPECT_EQ(resolveMaterialFeatures(value).visibilitySignature, coverage.visibilitySignature);
    EXPECT_NE(resolveMaterialFeatures(value).programSignature, coverage.programSignature);
}

TEST_F(MaterialAssets, ValueIRSignaturesIgnoreDeadNodesAndCoverageDefinitions)
{
    scene::RenderMaterial value;
    value.alphaMode = "MASK";
    value.valueProgram = R"({"version":1,"roughness":0.5,"coverage":{"op":"parameter","index":0}})";
    const auto nested = resolveMaterialFeatures(value);
    value.valueProgram = R"({"version":2,"nodes":{"dead":{"op":"textureSample"},"r":{"op":"add","args":[0.25,0.25]},"c":{"op":"parameter","index":0}},"outputs":{"roughness":{"ref":"r"},"coverage":{"ref":"c"}}})";
    const auto graph = resolveMaterialFeatures(value);
    EXPECT_EQ(nested.programSignature, graph.programSignature);
    EXPECT_EQ(nested.visibilitySignature, graph.visibilitySignature);
    value.valueProgram = R"({"version":2,"nodes":{"dead":{"op":"textureSample"}},"outputs":{"coverage":{"op":"parameter","index":0}}})";
    const auto coverageOnly = resolveMaterialFeatures(value);
    value.valueProgram.clear();
    EXPECT_EQ(coverageOnly.programSignature, resolveMaterialFeatures(value).programSignature);
}

TEST_F(MaterialAssets, FeaturePoliciesInheritWithoutPersistingCompilerDecisions)
{
    definition.featurePolicies.metalness = FeaturePolicy::Dynamic;
    write("OpenPBR.materialdef", serializeMaterialDefinition(definition));
    MaterialAssetLibrary library(root);
    auto parent = instance();
    parent.featurePolicies = {{"transmission", "Dynamic"}};
    ASSERT_TRUE(library.save("asset://Parent.material", parent, error)) << error;
    auto child = instance();
    child.parent = "asset://Parent.material";
    child.featurePolicies = {{"transmission", "Auto"}};
    ResolvedMaterialInstance resolved;
    ASSERT_TRUE(library.resolve(child, resolved, error)) << error;
    EXPECT_EQ(resolved.featurePolicies.metalness, FeaturePolicy::Dynamic);
    EXPECT_EQ(resolved.featurePolicies.transmission, FeaturePolicy::Auto);
    EXPECT_EQ(resolved.featureResolution.surfaceProgram, SurfaceProgramClass::Opaque);
    scene::RenderMaterial lowered;
    ASSERT_TRUE(lowerMaterialInstance(resolved, {}, lowered, error)) << error;
    EXPECT_EQ(lowered.featurePolicies, resolved.featurePolicies);
    EXPECT_EQ(resolveMaterialFeatures(lowered).programSignature, resolved.featureResolution.programSignature);
    const auto text = serializeMaterialInstance(child);
    EXPECT_EQ(text.find("Signature"), std::string::npos);
    EXPECT_EQ(text.find("variant"), std::string::npos);
    auto invalid = Json::parse(text);
    invalid["variantId"] = 3;
    MaterialInstance parsed = child;
    EXPECT_FALSE(deserializeMaterialInstance(invalid.dump(), parsed, error));
    EXPECT_EQ(parsed.featurePolicies, child.featurePolicies);
    invalid.erase("variantId");
    invalid["featurePolicies"]["roughness"] = "Specialization";
    EXPECT_FALSE(deserializeMaterialInstance(invalid.dump(), parsed, error));
    invalid["featurePolicies"] = {{"metalness", "Keyword123"}};
    EXPECT_FALSE(deserializeMaterialInstance(invalid.dump(), parsed, error));
    MaterialInstance exported;
    ASSERT_TRUE(createMaterialInstance(lowered, child.definition, definition, {}, exported, error)) << error;
    ASSERT_TRUE(library.resolve(exported, resolved, error)) << error;
    EXPECT_EQ(resolved.featurePolicies, lowered.featurePolicies);
}

TEST_F(MaterialAssets, FeaturePolicyEditsPersistAndAdvanceMaterialRevision)
{
    scene::SceneDocument document;
    loadScene(document);
    auto edited = document.materials()[0];
    const auto revision = document.materialRevision();
    edited.featurePolicies.transmission = FeaturePolicy::Dynamic;
    ASSERT_TRUE(document.setMaterialProperties(0, edited));
    EXPECT_GT(document.materialRevision(), revision);
    ASSERT_TRUE(document.save(error)) << error;
    scene::SceneDocument loaded;
    ASSERT_TRUE(loaded.load(document.documentPath())) << loaded.documentWarning();
    EXPECT_EQ(loaded.materials()[0].featurePolicies, edited.featurePolicies);
    edited.featurePolicies.transmission = static_cast<FeaturePolicy>(999);
    EXPECT_FALSE(loaded.setMaterialProperties(0, edited));
}

TEST_F(MaterialAssets, LocalFeaturePolicyDoesNotFreezeOtherInheritedPolicies)
{
    scene::SceneDocument document;
    loadScene(document);
    MaterialAssetLibrary library(root);
    ASSERT_TRUE(library.save("asset://Surface.material", instance(), error)) << error;
    ASSERT_TRUE(document.setMaterialAsset(0, "asset://Surface.material", root, error)) << error;
    auto edited = document.materials()[0];
    edited.featurePolicies.metalness = FeaturePolicy::Dynamic;
    ASSERT_TRUE(document.setMaterialProperties(0, edited));
    ASSERT_TRUE(document.save(error)) << error;
    definition.featurePolicies.transmission = FeaturePolicy::Dynamic;
    write("OpenPBR.materialdef", serializeMaterialDefinition(definition));
    ASSERT_TRUE(document.reloadMaterialAsset(0, error)) << error;
    EXPECT_EQ(document.materials()[0].featurePolicies.metalness, FeaturePolicy::Dynamic);
    EXPECT_EQ(document.materials()[0].featurePolicies.transmission, FeaturePolicy::Dynamic);
    scene::SceneDocument loaded;
    ASSERT_TRUE(loaded.load(document.documentPath())) << loaded.documentWarning();
    EXPECT_EQ(loaded.materials()[0].featurePolicies, document.materials()[0].featurePolicies);
}

TEST_F(MaterialAssets, SparseRoundTripAndInheritedDefaults)
{
    MaterialAssetLibrary library(root);
    auto parent = instance();
    parent.parameters = {{"roughness", 0.25}, {"baseColor", {0.8, 0.2, 0.1}}};
    parent.features = {{"doubleSided", true}};
    parent.resources = {{"baseColorTexture", "asset://Wood.png"}};
    ASSERT_TRUE(library.save("asset://Parent.material", parent, error)) << error;
    auto child = instance();
    child.parent = "asset://Parent.material";
    child.parameters = {{"roughness", 0.5}};
    child.resources = {{"baseColorTexture", nullptr}};
    ASSERT_TRUE(library.save("asset://Child.material", child, error)) << error;
    MaterialInstance reloaded;
    ASSERT_TRUE(deserializeMaterialInstance(serializeMaterialInstance(child), reloaded, error)) << error;
    EXPECT_EQ(reloaded.parameters.size(), 1);
    EXPECT_EQ(reloaded.resources, child.resources);
    EXPECT_EQ(serializeMaterialInstance(reloaded), serializeMaterialInstance(child));
    ResolvedMaterialInstance resolved;
    ASSERT_TRUE(library.resolve("asset://Child.material", resolved, error)) << error;
    EXPECT_EQ(resolved.parameters["roughness"], 0.5);
    EXPECT_EQ(resolved.parameters["baseColor"], parent.parameters["baseColor"]);
    EXPECT_EQ(resolved.features["doubleSided"], true);
    EXPECT_TRUE(resolved.resources["baseColorTexture"].is_null());
    for (auto& property : definition.schema.parameters) {
        if (property.name == "metalness") { property.defaultValue = 0.2; }
    }
    write("OpenPBR.materialdef", serializeMaterialDefinition(definition));
    ASSERT_TRUE(library.resolve("asset://Child.material", resolved, error)) << error;
    EXPECT_EQ(resolved.parameters["metalness"], 0.2);
    EXPECT_EQ(resolved.parameters["roughness"], 0.5);
    // Explicit equal-to-default overrides are retained, not silently discarded.
    child.parameters["metalness"] = 0.2;
    EXPECT_TRUE(Json::parse(serializeMaterialInstance(child))["parameters"].contains("metalness"));
}

TEST_F(MaterialAssets, AllOpenPBRFieldsAndTextureTransformsRoundTrip)
{
    scene::RenderMaterial source;
    source.name = "Imported identity";
    source.baseColorFactor = float4(0.13f, 0.27f, 0.82f, 0.4f);
    source.metallicFactor = 0.3f;
    source.roughnessFactor = 0.6f;
    source.emissiveFactor = float3(2, 5, 8);
    source.normalTextureScale = -0.7f;
    source.displacementMagnitude = -2.0f;
    source.displacementCenter = 0.35f;
    source.occlusionTextureStrength = 0.8f;
    source.specularFactor = 0.6f;
    source.specularColorFactor = float3(0.9f, 0.8f, 0.7f);
    source.transmissionFactor = 0.4f;
    source.ior = 1.7f;
    source.thicknessFactor = 2.1f;
    source.attenuationDistance = 3.2f;
    source.attenuationColor = float3(0.4f, 0.5f, 0.6f);
    source.diffuseTransmissionFactor = 0.2f;
    source.diffuseTransmissionColor = float3(0.1f, 0.2f, 0.3f);
    source.alphaMode = "BLEND";
    source.alphaCutoff = 0.7f;
    source.doubleSided = true;
    source.unlit = true;
    for (const auto& [name, member] : detail::kTextures) {
        source.*member = {.textureIndex = 7, .texCoord = 1, .uvTransform = {2, 0, 0.25f, 0, -3, 0.75f}};
    }
    MaterialInstance asset;
    ASSERT_TRUE(createMaterialInstance(source, "asset://OpenPBR.materialdef", definition,
        [](auto, auto) { return "asset://Textures/Imported.ktx2"; }, asset, error)) << error;
    const auto text = serializeMaterialInstance(asset);
    EXPECT_EQ(text.find("textureIndex"), std::string::npos);
    EXPECT_EQ(text.find("programId"), std::string::npos);
    MaterialAssetLibrary library(root);
    ResolvedMaterialInstance resolved;
    ASSERT_TRUE(library.resolve(asset, resolved, error)) << error;
    scene::RenderMaterial output;
    output.name = source.name;
    ASSERT_TRUE(lowerMaterialInstance(resolved, [](auto uri) { return uri == "asset://Textures/Imported.ktx2" ? 7 : -1; }, output, error)) << error;
    EXPECT_TRUE(scene::materialPropertiesEqual(source, output));
    for (const auto& [name, member] : detail::kTextures) {
        EXPECT_EQ((source.*member).textureIndex, (output.*member).textureIndex) << name;
        EXPECT_EQ((source.*member).texCoord, (output.*member).texCoord) << name;
        EXPECT_EQ((source.*member).uvTransform, (output.*member).uvTransform) << name;
    }
}

TEST_F(MaterialAssets, ColorTextureTagsSurviveExportAndRejectDataUsage)
{
    scene::RenderMaterial source;
    source.baseColorTexture.textureIndex = 7;
    source.baseColorTexture.colorMetadata.source = render::kACEScg;
    source.normalTexture.textureIndex = 8;
    MaterialInstance asset;
    ASSERT_TRUE(createMaterialInstance(source, "asset://OpenPBR.materialdef", definition,
        [](auto, auto) { return "asset://Textures/Tagged.hdr"; }, asset, error)) << error;
    EXPECT_EQ(asset.resources["baseColorTexture"]["colorSpace"], "acescg");
    EXPECT_FALSE(asset.resources["normalTexture"].contains("colorSpace"));
    MaterialInstance parsed;
    ASSERT_TRUE(deserializeMaterialInstance(serializeMaterialInstance(asset), parsed, error)) << error;
    MaterialAssetLibrary library(root);
    ResolvedMaterialInstance resolved;
    ASSERT_TRUE(library.resolve(parsed, resolved, error)) << error;
    scene::RenderMaterial output;
    ASSERT_TRUE(lowerMaterialInstance(resolved, [](auto) { return 7; }, output, error)) << error;
    EXPECT_EQ(output.baseColorTexture.colorMetadata.source, render::kACEScg);
    EXPECT_EQ(output.normalTexture.colorMetadata.semantic, render::TextureSemantic::Data);
    resolved.resources["normalTexture"]["colorSpace"] = "acescg";
    EXPECT_FALSE(lowerMaterialInstance(resolved, [](auto) { return 7; }, output, error));
    EXPECT_NE(error.find("Data textures"), std::string::npos);
}

TEST_F(MaterialAssets, TextureSemanticsComeFromTheSlotRatherThanExistingMetadata)
{
    auto asset = instance();
    asset.resources["baseColorTexture"] = {{"uri", "asset://Textures/Tagged.png"}, {"colorSpace", "acescg"}};
    asset.resources["emissiveTexture"] = {{"uri", "asset://Textures/Emission.png"}};
    asset.resources["normalTexture"] = {{"uri", "asset://Textures/Normal.png"}};
    MaterialAssetLibrary library(root);
    ResolvedMaterialInstance resolved;
    ASSERT_TRUE(library.resolve(asset, resolved, error)) << error;
    scene::RenderMaterial output;
    output.baseColorTexture = {};
    output.emissiveTexture = {};
    output.normalTexture.colorMetadata = render::ksRGBColorTexture;
    ASSERT_TRUE(lowerMaterialInstance(resolved, [](auto) { return 7; }, output, error)) << error;
    EXPECT_EQ(output.baseColorTexture.colorMetadata, (render::TextureColorMetadata{render::TextureSemantic::Color, render::kACEScg}));
    EXPECT_EQ(output.emissiveTexture.colorMetadata, render::ksRGBColorTexture);
    EXPECT_EQ(output.normalTexture.colorMetadata, render::TextureColorMetadata{});
    resolved.resources["normalTexture"]["colorSpace"] = "acescg";
    EXPECT_FALSE(lowerMaterialInstance(resolved, [](auto) { return 7; }, output, error));
    EXPECT_NE(error.find("Data textures"), std::string::npos);
}

TEST_F(MaterialAssets, TerrainLayerBindingsRoundTripAndKeepTextureSemantics)
{
    definition.implementation = "OpenPBR.TerrainLayers";
    write("Terrain.materialdef", serializeMaterialDefinition(definition));
    MaterialAssetLibrary library(root);
    auto parent = instance();
    parent.definition = "asset://Terrain.materialdef";
    parent.terrainLayers = {
        {"weights", {{"uri", "asset://0.png"}, {"transform", {0.48, 0, 0.01, 0, 0.48, 0.01}}}},
        {"defaultLayer", "grass"},
        {"layers", Json::array({
            {{"name", "snow"}, {"channel", "A"}, {"baseColor", "asset://1.png"},
                {"normal", "asset://2.png"}, {"roughness", "asset://3.png"}},
            {{"name", "grass"}, {"channel", "G"},
                {"baseColor", {{"uri", "asset://4.png"}, {"transform", {5, 0, -2.5, 0, 9, -4.5}},
                    {"colorSpace", "lin_rec709"}}},
                {"normal", "asset://5.png"}, {"roughness", "asset://6.png"}},
        })},
    };
    ASSERT_TRUE(library.save("asset://ParentTerrain.material", parent, error)) << error;
    MaterialInstance child;
    child.definition = parent.definition;
    child.parent = "asset://ParentTerrain.material";
    const auto resolver = [](std::string_view uri) { return static_cast<int32_t>(uri[8] - '0'); };
    ResolvedMaterialInstance resolved;
    ASSERT_TRUE(library.resolve(child, resolved, error)) << error;
    scene::RenderMaterial sceneMaterial;
    ASSERT_TRUE(lowerMaterialInstance(resolved, resolver, sceneMaterial, error)) << error;
    ASSERT_TRUE(sceneMaterial.terrainLayers);
    const auto& bindings = *sceneMaterial.terrainLayers;
    ASSERT_EQ(bindings.layers.size(), 2u);
    EXPECT_EQ(bindings.defaultLayerIndex, 1u);
    ASSERT_EQ(bindings.weightMaps.size(), 1u);
    EXPECT_EQ(bindings.weightMaps[0].textureIndex, 0);
    EXPECT_EQ(bindings.weightMaps[0].colorMetadata.semantic, render::TextureSemantic::Data);
    EXPECT_EQ(bindings.layers[0].weightMap, 0u);
    EXPECT_EQ(bindings.layers[0].channel, 3u);
    EXPECT_EQ(bindings.layers[0].baseColor.colorMetadata, render::ksRGBColorTexture);
    EXPECT_EQ(bindings.layers[1].channel, 1u);
    EXPECT_EQ(bindings.layers[1].baseColor.uvTransform, (std::array<float, 6>{5, 0, -2.5f, 0, 9, -4.5f}));
    EXPECT_EQ(bindings.layers[1].baseColor.colorMetadata.semantic, render::TextureSemantic::Color);
    EXPECT_EQ(bindings.layers[1].baseColor.colorMetadata.source, render::kLinearRec709);
    EXPECT_EQ(bindings.layers[1].normal.colorMetadata.semantic, render::TextureSemantic::Data);
    EXPECT_EQ(bindings.layers[1].roughness.textureIndex, 6);
    EXPECT_EQ(sceneMaterial.occlusionTexture.textureIndex, scene::kInvalidSceneIndex);
    auto incompatible = sceneMaterial;
    incompatible.alphaMode = "BLEND";
    EXPECT_FALSE(scene::validMaterialProperties(incompatible));

    MaterialInstance exported;
    ASSERT_TRUE(createMaterialInstance(sceneMaterial, parent.definition, resolved.definition,
        [](std::string_view, int32_t index) { return "asset://" + std::to_string(index) + ".png"; }, exported, error))
        << error;
    MaterialInstance decoded;
    ASSERT_TRUE(deserializeMaterialInstance(serializeMaterialInstance(exported), decoded, error)) << error;
    ASSERT_TRUE(library.resolve(decoded, resolved, error)) << error;
    scene::RenderMaterial reloaded;
    ASSERT_TRUE(lowerMaterialInstance(resolved, resolver, reloaded, error)) << error;
    ASSERT_TRUE(reloaded.terrainLayers);
    EXPECT_EQ(*reloaded.terrainLayers, bindings);

    parent.terrainLayers["layers"][1]["channel"] = "A";
    EXPECT_FALSE(library.resolve(parent, resolved, error));
    parent.terrainLayers["layers"][1]["channel"] = "G";
    parent.terrainLayers["defaultLayer"] = "missing";
    EXPECT_FALSE(library.resolve(parent, resolved, error));
    parent.terrainLayers["defaultLayer"] = "grass";
    parent.terrainLayers["weights"] = {{"uri", "asset://0.png"}, {"colorSpace", "srgb"}};
    EXPECT_FALSE(library.resolve(parent, resolved, error));
}

TEST_F(MaterialAssets, PairedTerrainLayerBindingsValidateAndRoundTrip)
{
    definition.implementation = "OpenPBR.TerrainLayers";
    write("Terrain.materialdef", serializeMaterialDefinition(definition));
    MaterialAssetLibrary library(root);
    auto asset = instance();
    asset.definition = "asset://Terrain.materialdef";
    asset.terrainLayers = {
        {"weightMaps", Json::array({"asset://0.png", "asset://1.png"})},
        {"defaultLayer", "layer6"}, {"layers", Json::array()},
    };
    for (uint32_t i = 0; i < 8; ++i) {
        asset.terrainLayers["layers"].push_back({
            {"name", "layer" + std::to_string(i)}, {"weightMap", i / 4}, {"channel", std::string(1, "RGBA"[i % 4])},
            {"baseColor", "asset://2.png"}, {"normal", "asset://3.png"}, {"roughness", "asset://4.png"},
        });
    }
    asset.terrainLayers["layers"][4]["triplanar"] = {
        {"worldTileSize", {12, 9}}, {"normalStrength", 0.4}, {"baseColorTextureMix", 0.42},
        {"baseColorMeanLinear", {0.3472, 0.1131, 0.0433}},
    };
    ResolvedMaterialInstance resolved;
    ASSERT_TRUE(library.resolve(asset, resolved, error)) << error;
    const auto resolver = [](std::string_view uri) { return static_cast<int32_t>(uri[8] - '0'); };
    scene::RenderMaterial material;
    ASSERT_TRUE(lowerMaterialInstance(resolved, resolver, material, error)) << error;
    ASSERT_TRUE(material.terrainLayers);
    const auto& bindings = *material.terrainLayers;
    ASSERT_EQ(bindings.weightMaps.size(), 2u);
    ASSERT_EQ(bindings.layers.size(), 8u);
    EXPECT_EQ(bindings.weightMaps[0].textureIndex, 0);
    EXPECT_EQ(bindings.weightMaps[1].textureIndex, 1);
    EXPECT_EQ(bindings.weightMaps[1].colorMetadata.semantic, render::TextureSemantic::Data);
    EXPECT_EQ(bindings.defaultLayerIndex, 6u);
    EXPECT_EQ(bindings.layers[0].channel, bindings.layers[4].channel);
    EXPECT_EQ(bindings.layers[0].weightMap, 0u);
    EXPECT_EQ(bindings.layers[4].weightMap, 1u);
    EXPECT_FALSE(bindings.layers[0].triplanar);
    ASSERT_TRUE(bindings.layers[4].triplanar);
    const auto& projection = *bindings.layers[4].triplanar;
    EXPECT_EQ(projection.worldTileSize, (std::array<float, 2>{12, 9}));
    EXPECT_FLOAT_EQ(projection.normalStrength, 0.4f);
    EXPECT_FLOAT_EQ(projection.baseColorTextureMix, 0.42f);
    EXPECT_EQ(projection.baseColorMeanLinear, (std::array<float, 3>{0.3472f, 0.1131f, 0.0433f}));

    MaterialInstance exported;
    ASSERT_TRUE(createMaterialInstance(material, asset.definition, resolved.definition,
        [](std::string_view, int32_t index) { return "asset://" + std::to_string(index) + ".png"; }, exported, error)) << error;
    MaterialInstance decoded;
    ASSERT_TRUE(deserializeMaterialInstance(serializeMaterialInstance(exported), decoded, error)) << error;
    ASSERT_TRUE(library.resolve(decoded, resolved, error)) << error;
    scene::RenderMaterial reloaded;
    ASSERT_TRUE(lowerMaterialInstance(resolved, resolver, reloaded, error)) << error;
    ASSERT_TRUE(reloaded.terrainLayers);
    EXPECT_EQ(*reloaded.terrainLayers, bindings);

    auto invalid = asset;
    invalid.terrainLayers["layers"][4]["weightMap"] = 0;
    EXPECT_FALSE(library.resolve(invalid, resolved, error));
    invalid = asset;
    invalid.terrainLayers["layers"][4]["weightMap"] = 2;
    EXPECT_FALSE(library.resolve(invalid, resolved, error));
    invalid = asset;
    invalid.terrainLayers["layers"][4].erase("weightMap");
    EXPECT_FALSE(library.resolve(invalid, resolved, error));
    invalid = asset;
    invalid.terrainLayers["weights"] = "asset://0.png";
    EXPECT_FALSE(library.resolve(invalid, resolved, error));
    invalid = asset;
    invalid.terrainLayers["weightMaps"][1] = {{"uri", "asset://1.png"}, {"transform", {2, 0, 0, 0, 1, 0}}};
    EXPECT_FALSE(library.resolve(invalid, resolved, error));
    invalid = asset;
    invalid.terrainLayers["layers"][4]["triplanar"]["worldTileSize"] = {12, 0};
    EXPECT_FALSE(library.resolve(invalid, resolved, error));
    invalid = asset;
    invalid.terrainLayers["layers"][4]["triplanar"]["baseColorMeanLinear"] = {0.4, 0.1};
    EXPECT_FALSE(library.resolve(invalid, resolved, error));
}

TEST_F(MaterialAssets, PackedTerrainNormalRoughnessValidatesAndRoundTripsWithLegacyLayers)
{
    definition.implementation = "OpenPBR.TerrainLayers";
    write("Terrain.materialdef", serializeMaterialDefinition(definition));
    MaterialAssetLibrary library(root);
    auto asset = instance();
    asset.definition = "asset://Terrain.materialdef";
    asset.terrainLayers = {
        {"weights", "asset://0.png"}, {"defaultLayer", "rock"},
        {"layers", Json::array({
            {{"name", "rock"}, {"channel", "R"}, {"baseColor", "asset://1.png"},
                {"normalRoughness", {{"uri", "asset://2.png"}, {"texCoord", 0},
                    {"transform", {2, 0, 0.5, 0, 4, 0.25}}}}},
            {{"name", "grass"}, {"channel", "G"}, {"baseColor", "asset://3.png"},
                {"normal", "asset://4.png"}, {"roughness", "asset://5.png"}},
        })},
    };

    ResolvedMaterialInstance resolved;
    ASSERT_TRUE(library.resolve(asset, resolved, error)) << error;
    const auto resolver = [](std::string_view uri) { return static_cast<int32_t>(uri[8] - '0'); };
    scene::RenderMaterial material;
    ASSERT_TRUE(lowerMaterialInstance(resolved, resolver, material, error)) << error;
    ASSERT_TRUE(material.terrainLayers);
    const auto& bindings = *material.terrainLayers;
    ASSERT_EQ(bindings.layers.size(), 2u);
    const auto& packed = bindings.layers[0];
    EXPECT_TRUE(packed.roughnessInNormalAlpha);
    EXPECT_EQ(packed.normal.textureIndex, 2);
    EXPECT_EQ(packed.normal.texCoord, 0);
    EXPECT_EQ(packed.normal.colorMetadata.semantic, render::TextureSemantic::Data);
    EXPECT_EQ(packed.normal.uvTransform, (std::array<float, 6>{2, 0, 0.5f, 0, 4, 0.25f}));
    EXPECT_EQ(packed.roughness.textureIndex, scene::kInvalidSceneIndex);
    EXPECT_FALSE(bindings.layers[1].roughnessInNormalAlpha);
    EXPECT_EQ(bindings.layers[1].normal.textureIndex, 4);
    EXPECT_EQ(bindings.layers[1].roughness.textureIndex, 5);

    MaterialInstance exported;
    ASSERT_TRUE(createMaterialInstance(material, asset.definition, resolved.definition,
        [](std::string_view, int32_t index) { return "asset://" + std::to_string(index) + ".png"; }, exported, error)) << error;
    MaterialInstance decoded;
    ASSERT_TRUE(deserializeMaterialInstance(serializeMaterialInstance(exported), decoded, error)) << error;
    const auto& exportedLayers = decoded.terrainLayers.at("layers");
    EXPECT_TRUE(exportedLayers[0].contains("normalRoughness"));
    EXPECT_FALSE(exportedLayers[0].contains("normal"));
    EXPECT_FALSE(exportedLayers[0].contains("roughness"));
    EXPECT_FALSE(exportedLayers[1].contains("normalRoughness"));
    ASSERT_TRUE(library.resolve(decoded, resolved, error)) << error;
    scene::RenderMaterial reloaded;
    ASSERT_TRUE(lowerMaterialInstance(resolved, resolver, reloaded, error)) << error;
    ASSERT_TRUE(reloaded.terrainLayers);
    EXPECT_EQ(*reloaded.terrainLayers, bindings);

    for (const char* key : {"normal", "roughness"}) {
        auto invalid = asset;
        invalid.terrainLayers["layers"][0][key] = nullptr;
        EXPECT_FALSE(library.resolve(invalid, resolved, error)) << key;
        invalid = asset;
        invalid.terrainLayers["layers"][1].erase(key);
        EXPECT_FALSE(library.resolve(invalid, resolved, error)) << key;
    }
    auto invalid = asset;
    invalid.terrainLayers["layers"][0]["normalRoughness"]["texCoord"] = 1;
    EXPECT_FALSE(library.resolve(invalid, resolved, error));
    invalid = asset;
    invalid.terrainLayers["layers"][0]["normalRoughness"]["colorSpace"] = "srgb";
    EXPECT_FALSE(library.resolve(invalid, resolved, error));
}

TEST_F(MaterialAssets, RejectsCyclesMissingParentsAndDefinitionMismatch)
{
    MaterialAssetLibrary library(root);
    auto child = instance();
    child.parent = "asset://Missing.material";
    ResolvedMaterialInstance output;
    output.definitionUri = "unchanged";
    EXPECT_FALSE(library.resolve(child, output, error));
    EXPECT_EQ(output.definitionUri, "unchanged");
    child.parent = "asset://Loop.material";
    write("Loop.material", serializeMaterialInstance(child));
    EXPECT_FALSE(library.resolve(child, output, error));
    EXPECT_NE(error.find("cycle"), std::string::npos);
    auto parent = instance();
    parent.definition = "asset://Other.materialdef";
    write("Parent.material", serializeMaterialInstance(parent));
    child.parent = "asset://Parent.material";
    EXPECT_FALSE(library.resolve(child, output, error));
    EXPECT_NE(error.find("different definition"), std::string::npos);
    child.parent.reset();
    child.definitionVersion = 2;
    EXPECT_FALSE(library.resolve(child, output, error));
    EXPECT_NE(error.find("version mismatch"), std::string::npos);
    EXPECT_THROW(library.pathFor("asset://../escape.material"), std::exception);
}

TEST_F(MaterialAssets, MigrationAndStrictSemanticSerialization)
{
    auto document = Json::parse(serializeMaterialInstance(instance()));
    document["version"] = 0;
    document["parameters"]["metallic"] = 0.2;
    ASSERT_TRUE(upgradeMaterial(document, 0, 1, error)) << error;
    EXPECT_FALSE(document["parameters"].contains("metallic"));
    EXPECT_EQ(document["parameters"]["metalness"], 0.2);
    const auto before = document;
    EXPECT_FALSE(upgradeMaterial(document, 1, 99, error));
    EXPECT_EQ(document, before);
    MaterialInstance output = instance();
    const auto original = serializeMaterialInstance(output);
    for (const auto* name : {"shaderVariant", "pipelineHandle", "descriptorIndex", "parameterOffset"}) {
        auto invalid = before;
        invalid[name] = 0;
        EXPECT_FALSE(deserializeMaterialInstance(invalid.dump(), output, error)) << name;
        EXPECT_EQ(serializeMaterialInstance(output), original);
    }
    document["parameters"]["unknown"] = 1;
    EXPECT_FALSE(deserializeMaterialInstance(document.dump(), output, error));
    document = before;
    document["parameters"]["roughness"] = -1;
    EXPECT_FALSE(deserializeMaterialInstance(document.dump(), output, error));
    document = before;
    document["resources"]["normalTexture"] = {{"textureIndex", 7}};
    EXPECT_FALSE(deserializeMaterialInstance(document.dump(), output, error));
    document = before;
    document["features"]["doubleSided"] = "false";
    EXPECT_FALSE(deserializeMaterialInstance(document.dump(), output, error));
}

TEST_F(MaterialAssets, SaveFailurePreservesOldAsset)
{
    MaterialAssetLibrary library(root);
    auto asset = instance();
    ASSERT_TRUE(library.save("asset://Existing.material", asset, error)) << error;
    const auto original = serializeMaterialInstance(asset);
    asset.parameters["roughness"] = -1;
    EXPECT_FALSE(library.save("asset://Existing.material", asset, error));
    std::ifstream stream(root / "Existing.material");
    EXPECT_EQ(std::string(std::istreambuf_iterator<char>(stream), {}), original);
    asset = instance();
    asset.parent = "asset://Existing.material";
    EXPECT_FALSE(library.save("asset://Existing.material", asset, error));
}

TEST_F(MaterialAssets, Utf8AssetUriSurvivesSceneCopy)
{
    scene::SceneDocument document;
    loadScene(document);
    const auto assets = root / u8"材质库_🌕";
    std::filesystem::create_directories(assets);
    std::filesystem::copy_file(root / "OpenPBR.materialdef", assets / u8"标准.materialdef");
    MaterialAssetLibrary library(assets);
    auto material = instance();
    material.definition = "asset://标准.materialdef";
    material.parameters["roughness"] = 0.45;
    const char* uri = "asset://金属_🌕.material";
    ASSERT_TRUE(library.save(uri, material, error)) << error;
    ASSERT_TRUE(std::filesystem::is_regular_file(assets / u8"金属_🌕.material"));
    ASSERT_TRUE(document.setMaterialAsset(0, uri, assets, error)) << error;
    const auto copy = root / u8"副本" / u8"场景.metallic_scene.json";
    ASSERT_TRUE(document.saveCopy(copy, error)) << error;
    scene::SceneDocument reloaded;
    ASSERT_TRUE(reloaded.load(copy)) << reloaded.documentWarning();
    ASSERT_TRUE(reloaded.reloadMaterialAsset(0, error)) << error;
    EXPECT_FLOAT_EQ(reloaded.materials()[0].roughnessFactor, 0.45f);
}

TEST_F(MaterialAssets, SceneBindingPersistsReferenceAndInheritsNewDefaults)
{
    MaterialAssetLibrary library(root);
    auto asset = instance();
    asset.parameters["roughness"] = 0.25;
    ASSERT_TRUE(library.save("asset://Surface.material", asset, error)) << error;
    scene::SceneDocument document;
    loadScene(document);
    ASSERT_TRUE(document.valid());
    const auto identity = document.resourceIdentity();
    ASSERT_TRUE(document.setMaterialAsset(0, "asset://Surface.material", root, error)) << error;
    EXPECT_EQ(document.resourceIdentity(), identity);
    auto edited = document.materials()[0];
    edited.metallicFactor = 0.4f;
    ASSERT_TRUE(document.setMaterialProperties(0, edited));
    ASSERT_TRUE(document.save(error)) << error;
    std::ifstream saved(document.documentPath());
    const auto sidecar = Json::parse(saved);
    EXPECT_EQ(sidecar["materials"][0]["materialAsset"]["uri"], "asset://Surface.material");
    EXPECT_EQ(sidecar["materials"][0]["properties"].size(), 1);
    EXPECT_EQ(sidecar["materials"][0]["properties"]["metallicFactor"], edited.metallicFactor);
    for (auto& field : definition.schema.parameters) {
        if (field.name == "baseColor") { field.defaultValue = {0.15, 0.25, 0.35}; }
    }
    write("OpenPBR.materialdef", serializeMaterialDefinition(definition));
    ASSERT_TRUE(document.reloadMaterialAsset(0, error)) << error;
    EXPECT_FLOAT_EQ(document.materials()[0].baseColorFactor.x, 0.15f);
    EXPECT_FLOAT_EQ(document.materials()[0].metallicFactor, 0.4f);
    scene::SceneDocument reloaded;
    ASSERT_TRUE(reloaded.load(document.documentPath())) << reloaded.documentWarning();
    EXPECT_TRUE(reloaded.documentWarning().empty()) << reloaded.documentWarning();
    EXPECT_FLOAT_EQ(reloaded.materials()[0].baseColorFactor.x, 0.15f);
    EXPECT_FLOAT_EQ(reloaded.materials()[0].metallicFactor, 0.4f);
    EXPECT_FLOAT_EQ(reloaded.materials()[0].roughnessFactor, 0.25f);
    const auto revision = document.materialRevision();
    write("OpenPBR.materialdef", "invalid");
    EXPECT_FALSE(document.reloadMaterialAsset(0, error));
    EXPECT_EQ(document.materialRevision(), revision);
    EXPECT_FLOAT_EQ(document.materials()[0].baseColorFactor.x, 0.15f);
}

TEST_F(MaterialAssets, SceneOwnedValueProgramSurvivesAssetBindingAndReload)
{
    scene::SceneDocument document;
    loadScene(document);
    ASSERT_TRUE(document.valid());
    auto edited = document.materials()[0];
    edited.valueProgram = R"({"version":1,"baseColor":{"op":"parameter","index":0}})";
    edited.valueParameters[0] = 0.3f;
    ASSERT_TRUE(document.setMaterialProperties(0, edited));
    MaterialAssetLibrary library(root);
    ASSERT_TRUE(library.save("asset://Surface.material", instance(), error)) << error;
    ASSERT_TRUE(document.setMaterialAsset(0, "asset://Surface.material", root, error)) << error;
    ASSERT_TRUE(document.reloadMaterialAsset(0, error)) << error;
    ASSERT_TRUE(document.save(error)) << error;
    scene::SceneDocument reloaded;
    ASSERT_TRUE(reloaded.load(document.documentPath())) << reloaded.documentWarning();
    EXPECT_EQ(reloaded.materials()[0].valueProgram, edited.valueProgram);
    EXPECT_EQ(reloaded.materials()[0].valueParameters, edited.valueParameters);
}

TEST_F(MaterialAssets, SlabDefinitionOwnsValueClosureProgramAndInheritedInputs)
{
    definition.implementation = "Slab.Surface";
    definition.surfaceProgram = R"({"version":3,"nodes":{},"outputs":{},"closure":{"op":"slab","reflectance":{"op":"parameter","index":0}}})";
    definition.valueParameters = {{"0", {0.2, 0.4, 0.6, 0}}, {"1", {1, 2, 3, 0}}};
    write("Slab.materialdef", serializeMaterialDefinition(definition));
    MaterialAssetLibrary library(root);
    auto parent = instance(); parent.definition = "asset://Slab.materialdef";
    parent.valueParameters = {{"1", {4, 5, 6, 0}}};
    ASSERT_TRUE(library.save("asset://Parent.material", parent, error)) << error;
    auto child = parent; child.parent = "asset://Parent.material"; child.valueParameters = Json::object();
    ASSERT_TRUE(library.save("asset://Slab.material", child, error)) << error;
    scene::SceneDocument document;
    loadScene(document);
    ASSERT_TRUE(document.setMaterialAsset(0, "asset://Slab.material", root, error)) << error;
    EXPECT_EQ(Json::parse(document.materials()[0].valueProgram), Json::parse(definition.surfaceProgram));
    EXPECT_FLOAT_EQ(document.materials()[0].valueParameters[4], 4);
    ASSERT_TRUE(document.save(error)) << error;
    definition.valueParameters["0"][0] = 0.7;
    write("Slab.materialdef", serializeMaterialDefinition(definition));
    scene::SceneDocument reloaded;
    ASSERT_TRUE(reloaded.load(document.documentPath())) << reloaded.documentWarning();
    EXPECT_TRUE(reloaded.documentWarning().empty()) << reloaded.documentWarning();
    EXPECT_FLOAT_EQ(reloaded.materials()[0].valueParameters[0], 0.7f);
    EXPECT_FLOAT_EQ(reloaded.materials()[0].valueParameters[4], 4);
    auto local = reloaded.materials()[0]; local.valueParameters[0] = 0.9f;
    ASSERT_TRUE(reloaded.setMaterialProperties(0, local));
    ASSERT_TRUE(reloaded.reloadMaterialAsset(0, error)) << error;
    EXPECT_FLOAT_EQ(reloaded.materials()[0].valueParameters[0], 0.9f);
    MaterialInstance exported;
    ASSERT_TRUE(createMaterialInstance(reloaded.materials()[0], "asset://Slab.materialdef", definition, {}, exported, error)) << error;
    ASSERT_TRUE(library.save("asset://Exported.material", exported, error)) << error;
    ResolvedMaterialInstance resolved;
    ASSERT_TRUE(library.resolve("asset://Exported.material", resolved, error)) << error;
    scene::RenderMaterial roundtrip;
    ASSERT_TRUE(lowerMaterialInstance(resolved, {}, roundtrip, error)) << error;
    EXPECT_EQ(roundtrip.valueParameters, reloaded.materials()[0].valueParameters);
    EXPECT_EQ(roundtrip.valueProgram, reloaded.materials()[0].valueProgram);
    EXPECT_FALSE(createMaterialInstance(scene::RenderMaterial{}, "asset://Slab.materialdef", definition, {}, exported, error));
    const auto revision = reloaded.materialRevision();
    write("Slab.materialdef", "invalid");
    EXPECT_FALSE(reloaded.reloadMaterialAsset(0, error));
    EXPECT_EQ(reloaded.materialRevision(), revision);
    EXPECT_EQ(reloaded.materials()[0].valueProgram, local.valueProgram);
    ASSERT_TRUE(library.save("asset://Legacy.material", instance(), error)) << error;
    ASSERT_TRUE(reloaded.setMaterialAsset(0, "asset://Legacy.material", root, error)) << error;
    EXPECT_TRUE(reloaded.materials()[0].valueProgram.empty());
    EXPECT_EQ(reloaded.materials()[0].valueParameters, (std::array<float, scene::kMaterialValueParameterFloats>{}));
}

TEST_F(MaterialAssets, ExtendedParameterSlotsAndCustomTexturesRoundTrip)
{
    auto definition = defaultOpenPBRDefinition();
    definition.implementation = "Slab.Surface";
    definition.surfaceProgram = R"({"version":3,"nodes":{"p":{"op":"parameter","index":12},"t":{"op":"textureSampleLinear","texture":"custom2","footprint":"RayCone","args":[{"op":"uv"},0]}},"outputs":{},"closure":{"op":"slab","diffuseAlbedo":{"op":"mul","args":[{"ref":"p"},{"ref":"t"}]}}})";
    definition.valueParameters = {{"12", {0.5, 0.25, 0.75, 1.0}}};
    definition.valueParameterMetadata = Json::array({
        {{"slot", 12}, {"name", "Tint"}, {"type", "color"}, {"min", 0.0}, {"max", 1.0}},
    });
    write("Custom.materialdef", serializeMaterialDefinition(definition));
    write("Mask.png", "CPU custom texture fixture");
    MaterialAssetLibrary library(root);
    MaterialInstance mat;
    mat.definition = "asset://Custom.materialdef";
    mat.valueParameters = {{"12", {0.8, 0.3, 0.1, 1.0}}, {"15", {0.4, 0.4, 0.4, 0.4}}};
    mat.resources["customTexture2"] = {{"uri", "asset://Mask.png"}, {"colorSpace", "srgb"}};
    ASSERT_TRUE(library.save("asset://Custom.material", mat, error)) << error;
    scene::SceneDocument document;
    loadScene(document);
    const auto baseTexCount = document.textures().size();
    ASSERT_TRUE(document.setMaterialAsset(0, "asset://Custom.material", root, error)) << error;
    EXPECT_EQ(document.textures().size(), baseTexCount + 1);
    EXPECT_GE(document.materials()[0].customTextures[2].textureIndex, 0);
    EXPECT_EQ(document.materials()[0].customTextures[2].colorMetadata.semantic, render::TextureSemantic::Color);
    EXPECT_FLOAT_EQ(document.materials()[0].valueParameters[12 * 4 + 0], 0.8f);
    EXPECT_FLOAT_EQ(document.materials()[0].valueParameters[15 * 4 + 0], 0.4f);
    ASSERT_EQ(document.materials()[0].valueParameterMetadata.size(), 1u);
    EXPECT_EQ(document.materials()[0].valueParameterMetadata[0].name, "Tint");
    ASSERT_TRUE(document.save(error)) << error;
    scene::SceneDocument reloaded;
    ASSERT_TRUE(reloaded.load(document.documentPath())) << reloaded.documentWarning();
    EXPECT_EQ(reloaded.materials()[0].valueParameters, document.materials()[0].valueParameters);
    EXPECT_EQ(reloaded.materials()[0].valueParameterMetadata, document.materials()[0].valueParameterMetadata);
    EXPECT_EQ(reloaded.materials()[0].customTextures[2].textureIndex, document.materials()[0].customTextures[2].textureIndex);
}

TEST_F(MaterialAssets, TexturePublicationAndMissingResourceAreTransactional)
{
    scene::SceneDocument document;
    loadScene(document);
    ASSERT_TRUE(document.valid());
    MaterialAssetLibrary library(root);
    auto asset = instance();
    asset.resources["baseColorTexture"] = "asset://Albedo.png";
    asset.resources["normalTexture"] = "asset://Missing.png";
    write("Albedo.png", "CPU resource identity fixture; no GPU decode in this test");
    ASSERT_TRUE(library.save("asset://Surface.material", asset, error)) << error;
    const auto identity = document.resourceIdentity();
    const auto count = document.textures().size();
    EXPECT_FALSE(document.setMaterialAsset(0, "asset://Surface.material", root, error));
    EXPECT_EQ(document.resourceIdentity(), identity);
    EXPECT_EQ(document.textures().size(), count);
    asset.resources.erase("normalTexture");
    ASSERT_TRUE(library.save("asset://Surface.material", asset, error)) << error;
    ASSERT_TRUE(document.setMaterialAsset(0, "asset://Surface.material", root, error)) << error;
    EXPECT_NE(document.resourceIdentity(), identity);
    EXPECT_EQ(document.textures().size(), count + 1);
    const auto published = document.resourceIdentity();
    ASSERT_TRUE(document.reloadMaterialAsset(0, error)) << error;
    EXPECT_EQ(document.resourceIdentity(), published);
    EXPECT_EQ(document.textures().size(), count + 1);
}

TEST_F(MaterialAssets, TerrainLayerTexturePublicationIsTransactional)
{
    scene::SceneDocument document;
    loadScene(document);
    ASSERT_TRUE(document.valid());
    definition.implementation = "OpenPBR.TerrainLayers";
    write("Terrain.materialdef", serializeMaterialDefinition(definition));
    auto asset = instance();
    asset.definition = "asset://Terrain.materialdef";
    asset.terrainLayers = {
        {"weights", "asset://Weights.png"}, {"defaultLayer", "rock"},
        {"layers", Json::array({
            {{"name", "rock"}, {"channel", "B"}, {"baseColor", "asset://Rock.png"},
                {"normal", "asset://Normal.png"}, {"roughness", "asset://Roughness.png"}},
        })},
    };
    write("Weights.png", "CPU resource identity fixture");
    write("Rock.png", "CPU resource identity fixture");
    write("Normal.png", "CPU resource identity fixture");
    std::filesystem::remove(root / "Roughness.png");
    MaterialAssetLibrary library(root);
    ASSERT_TRUE(library.save("asset://Terrain.material", asset, error)) << error;
    const auto identity = document.resourceIdentity();
    const auto count = document.textures().size();
    EXPECT_FALSE(document.setMaterialAsset(0, "asset://Terrain.material", root, error));
    EXPECT_EQ(document.resourceIdentity(), identity);
    EXPECT_EQ(document.textures().size(), count);
    EXPECT_FALSE(document.materials()[0].terrainLayers);

    write("Roughness.png", "CPU resource identity fixture");
    ASSERT_TRUE(document.setMaterialAsset(0, "asset://Terrain.material", root, error)) << error;
    EXPECT_NE(document.resourceIdentity(), identity);
    EXPECT_EQ(document.textures().size(), count + 4);
    const auto published = document.resourceIdentity();
    const auto revision = document.materialRevision();
    const auto bindings = document.materials()[0].terrainLayers;
    ASSERT_TRUE(bindings);
    ASSERT_TRUE(document.reloadMaterialAsset(0, error)) << error;
    EXPECT_EQ(document.resourceIdentity(), published);
    EXPECT_EQ(document.materialRevision(), revision);

    asset.terrainLayers["layers"][0]["channel"] = "A";
    ASSERT_TRUE(library.save("asset://Terrain.material", asset, error)) << error;
    ASSERT_TRUE(document.reloadMaterialAsset(0, error)) << error;
    ASSERT_TRUE(document.materials()[0].terrainLayers);
    EXPECT_EQ(document.materials()[0].terrainLayers->layers[0].channel, 3u);
    EXPECT_EQ(document.resourceIdentity(), published);
    EXPECT_GT(document.materialRevision(), revision);

    write("Weights-reimported.png", "Changed CPU resource identity fixture");
    asset.terrainLayers["weights"] = "asset://Weights-reimported.png";
    ASSERT_TRUE(library.save("asset://Terrain.material", asset, error)) << error;
    ASSERT_TRUE(document.reloadMaterialAsset(0, error)) << error;
    const auto reimported = document.materials()[0].terrainLayers;
    ASSERT_TRUE(reimported);
    EXPECT_NE(reimported->weightMaps[0].textureIndex, bindings->weightMaps[0].textureIndex);
    EXPECT_EQ(reimported->layers[0].baseColor.textureIndex, bindings->layers[0].baseColor.textureIndex);
    EXPECT_EQ(reimported->layers[0].normal.textureIndex, bindings->layers[0].normal.textureIndex);
    EXPECT_EQ(reimported->layers[0].roughness.textureIndex, bindings->layers[0].roughness.textureIndex);
    EXPECT_EQ(document.textures().size(), count + 5);
    EXPECT_NE(document.resourceIdentity(), published);

    const auto reimportedIdentity = document.resourceIdentity();
    const auto reimportedRevision = document.materialRevision();
    asset.terrainLayers.erase("weights");
    asset.terrainLayers["weightMaps"] = Json::array({"asset://Weights-reimported.png", "asset://Weights2.png"});
    asset.terrainLayers["layers"][0]["weightMap"] = 1;
    ASSERT_TRUE(library.save("asset://Terrain.material", asset, error)) << error;
    EXPECT_FALSE(document.reloadMaterialAsset(0, error));
    EXPECT_EQ(document.materials()[0].terrainLayers, reimported);
    EXPECT_EQ(document.resourceIdentity(), reimportedIdentity);
    EXPECT_EQ(document.materialRevision(), reimportedRevision);

    write("Weights2.png", "Second CPU resource identity fixture");
    ASSERT_TRUE(document.reloadMaterialAsset(0, error)) << error;
    const auto paired = document.materials()[0].terrainLayers;
    ASSERT_TRUE(paired);
    ASSERT_EQ(paired->weightMaps.size(), 2u);
    EXPECT_EQ(paired->weightMaps[0], reimported->weightMaps[0]);
    EXPECT_EQ(paired->layers[0].weightMap, 1u);
    EXPECT_NE(document.resourceIdentity(), reimportedIdentity);
    EXPECT_EQ(document.textures().size(), count + 6);

    const auto pairedIdentity = document.resourceIdentity();
    write("Weights2-reimported.png", "Changed second CPU resource identity fixture");
    asset.terrainLayers["weightMaps"][1] = "asset://Weights2-reimported.png";
    ASSERT_TRUE(library.save("asset://Terrain.material", asset, error)) << error;
    ASSERT_TRUE(document.reloadMaterialAsset(0, error)) << error;
    const auto pairedReimport = document.materials()[0].terrainLayers;
    ASSERT_TRUE(pairedReimport);
    ASSERT_EQ(pairedReimport->weightMaps.size(), 2u);
    EXPECT_EQ(pairedReimport->weightMaps[0], paired->weightMaps[0]);
    EXPECT_NE(pairedReimport->weightMaps[1].textureIndex, paired->weightMaps[1].textureIndex);
    EXPECT_EQ(pairedReimport->layers, paired->layers);
    EXPECT_NE(document.resourceIdentity(), pairedIdentity);
}

TEST_F(MaterialAssets, ThinFabricGrazingAndDenierRoundTripValidateAndFallbackToDefaults)
{
    // Legacy definition without thinFabricGrazing / thinFabricDenier falls back cleanly to physical defaults (1.0, 0.0).
    auto legacyDef = Json::parse(serializeMaterialDefinition(definition));
    legacyDef["defaults"]["parameters"].erase("thinFabricGrazing");
    legacyDef["defaults"]["parameters"].erase("thinFabricDenier");
    write("LegacyNoThinFabric.materialdef", legacyDef.dump());

    MaterialAssetLibrary library(root);
    auto legacyInst = instance();
    legacyInst.definition = "asset://LegacyNoThinFabric.materialdef";
    legacyInst.features["alphaMode"] = "blend";
    ResolvedMaterialInstance resolved;
    ASSERT_TRUE(library.resolve(legacyInst, resolved, error)) << error;
    scene::RenderMaterial lowered;
    ASSERT_TRUE(lowerMaterialInstance(resolved, {}, lowered, error)) << error;
    EXPECT_EQ(lowered.alphaMode, "BLEND");
    EXPECT_FLOAT_EQ(lowered.thinFabricGrazing, 1.0f);
    EXPECT_FLOAT_EQ(lowered.thinFabricDenier, 0.0f);

    // Explicit 80D tights round-trip through MaterialInstance and SceneDocument sidecar.
    scene::RenderMaterial tights;
    tights.alphaMode = "BLEND";
    tights.thinFabricGrazing = 1.5f;
    tights.thinFabricDenier = 80.0f;
    MaterialInstance exported;
    ASSERT_TRUE(createMaterialInstance(tights, "asset://OpenPBR.materialdef", definition, {}, exported, error)) << error;
    EXPECT_FLOAT_EQ(exported.parameters.at("thinFabricGrazing").get<float>(), 1.5f);
    EXPECT_FLOAT_EQ(exported.parameters.at("thinFabricDenier").get<float>(), 80.0f);
    ASSERT_TRUE(library.save("asset://Tights80D.material", exported, error)) << error;

    scene::SceneDocument document;
    loadScene(document);
    ASSERT_TRUE(document.setMaterialAsset(0, "asset://Tights80D.material", root, error)) << error;
    EXPECT_EQ(document.materials()[0].alphaMode, "BLEND");
    EXPECT_FLOAT_EQ(document.materials()[0].thinFabricGrazing, 1.5f);
    EXPECT_FLOAT_EQ(document.materials()[0].thinFabricDenier, 80.0f);

    auto edited = document.materials()[0];
    edited.thinFabricGrazing = 0.25f;
    edited.thinFabricDenier = 15.0f;
    ASSERT_TRUE(document.setMaterialProperties(0, edited));
    ASSERT_TRUE(document.save(error)) << error;

    scene::SceneDocument reloaded;
    ASSERT_TRUE(reloaded.load(document.documentPath())) << reloaded.documentWarning();
    EXPECT_TRUE(reloaded.documentWarning().empty()) << reloaded.documentWarning();
    EXPECT_FLOAT_EQ(reloaded.materials()[0].thinFabricGrazing, 0.25f);
    EXPECT_FLOAT_EQ(reloaded.materials()[0].thinFabricDenier, 15.0f);

    // Domain bounds reject out-of-range grazing strength and denier.
    auto invalid = edited;
    invalid.thinFabricGrazing = -0.1f;
    EXPECT_FALSE(scene::validMaterialProperties(invalid));
    invalid.thinFabricGrazing = 4.5f;
    EXPECT_FALSE(scene::validMaterialProperties(invalid));
    invalid.thinFabricGrazing = 1.0f;
    invalid.thinFabricDenier = -1.0f;
    EXPECT_FALSE(scene::validMaterialProperties(invalid));
    invalid.thinFabricDenier = 125.0f;
    EXPECT_FALSE(scene::validMaterialProperties(invalid));
}

TEST_F(MaterialAssets, FarFieldFiberRoundTripAbsorptionModelsAndDomainValidation)
{
    auto farField = defaultRTXCRFarFieldDefinition();
    write("FarField.materialdef", serializeMaterialDefinition(farField));
    MaterialDefinition decoded;
    ASSERT_TRUE(deserializeMaterialDefinition(serializeMaterialDefinition(farField), decoded, error)) << error;
    EXPECT_EQ(decoded.implementation, "RTXCRFarField.DOTS");
    EXPECT_TRUE(decoded.schema.resources.empty());

    // Validate the checked-in built-in Far Field definition asset as well.
    {
        std::ifstream builtinStream(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Materials/RTXCRFarField.materialdef");
        ASSERT_TRUE(bool(builtinStream));
        const std::string builtinText((std::istreambuf_iterator<char>(builtinStream)), {});
        MaterialDefinition builtinDef;
        ASSERT_TRUE(deserializeMaterialDefinition(builtinText, builtinDef, error)) << error;
        EXPECT_EQ(builtinDef.implementation, "RTXCRFarField.DOTS");
    }

    MaterialAssetLibrary library(root);
    scene::RenderMaterial source;
    source.rtxcrHair = true;
    source.rtxcrHairFarField = true;
    source.rtxcrHairAbsorptionModel = scene::RenderMaterial::HairAbsorptionModel::Color;
    source.rtxcrHairBaseColor = float3(0.75f, 0.22f, 0.12f);
    source.rtxcrHairMelanin = 0.25f;
    source.rtxcrHairMelaninRedness = 0.4f;
    source.rtxcrHairLongitudinalRoughness = 0.22f;
    source.rtxcrHairAzimuthalRoughness = 0.31f;
    source.rtxcrHairIor = 1.52f;
    source.rtxcrHairCuticleAngleDegrees = 2.5f;
    source.rtxcrHairDiffuseReflectionWeight = 0.35f;
    source.rtxcrHairDiffuseReflectionTint = float3(0.2f, 0.65f, 0.9f);
    source.doubleSided = true;

    MaterialInstance parent;
    ASSERT_TRUE(createMaterialInstance(source, "asset://FarField.materialdef", farField, {}, parent, error)) << error;
    ASSERT_TRUE(library.save("asset://FarFieldParent.material", parent, error)) << error;

    // Inheritance override to alternative physics melanin absorption model.
    MaterialInstance child;
    child.definition = parent.definition;
    child.parent = "asset://FarFieldParent.material";
    child.parameters["diffuseReflectionWeight"] = 0.2;
    child.features["absorptionModel"] = "physicsMelanin";
    ASSERT_TRUE(library.save("asset://FarFieldChild.material", child, error)) << error;

    ResolvedMaterialInstance resolvedParent, resolvedChild;
    ASSERT_TRUE(library.resolve("asset://FarFieldParent.material", resolvedParent, error)) << error;
    ASSERT_TRUE(library.resolve("asset://FarFieldChild.material", resolvedChild, error)) << error;

    scene::RenderMaterial loweredParent, loweredChild;
    ASSERT_TRUE(lowerMaterialInstance(resolvedParent, {}, loweredParent, error)) << error;
    ASSERT_TRUE(lowerMaterialInstance(resolvedChild, {}, loweredChild, error)) << error;
    EXPECT_TRUE(loweredParent.rtxcrHair);
    EXPECT_TRUE(loweredParent.rtxcrHairFarField);
    EXPECT_EQ(loweredParent.rtxcrHairAbsorptionModel, scene::RenderMaterial::HairAbsorptionModel::Color);
    EXPECT_FLOAT_EQ(loweredParent.rtxcrHairBaseColor.x, 0.75f);
    EXPECT_FLOAT_EQ(loweredParent.rtxcrHairDiffuseReflectionWeight, 0.35f);
    EXPECT_FLOAT_EQ(loweredParent.rtxcrHairDiffuseReflectionTint.z, 0.9f);
    EXPECT_TRUE(loweredParent.doubleSided);

    EXPECT_TRUE(loweredChild.rtxcrHair && loweredChild.rtxcrHairFarField);
    EXPECT_EQ(loweredChild.rtxcrHairAbsorptionModel, scene::RenderMaterial::HairAbsorptionModel::PhysicsMelanin);
    EXPECT_FLOAT_EQ(loweredChild.rtxcrHairDiffuseReflectionWeight, 0.2f);
    EXPECT_FLOAT_EQ(loweredChild.rtxcrHairDiffuseReflectionTint.y, 0.65f);

    // Feature signature separates Far Field from Direct Chiang Fiber program.
    scene::RenderMaterial chiang = loweredParent;
    chiang.rtxcrHairFarField = false;
    chiang.rtxcrHairAbsorptionModel = scene::RenderMaterial::HairAbsorptionModel::NormalizedMelanin;
    EXPECT_NE(resolveMaterialFeatures(loweredParent).programSignature, resolveMaterialFeatures(chiang).programSignature);

    // Strict domain separation: Far Field rejects Surface parameters/policies/value IR.
    child.parameters["roughness"] = 0.2;
    EXPECT_FALSE(library.resolve(child, resolvedChild, error));
    child.parameters.erase("roughness");
    child.parameters["baseColor"] = {0.5, 0.5, 0.5};
    EXPECT_FALSE(library.resolve(child, resolvedChild, error));
    child.parameters.erase("baseColor");
    child.features["alphaMode"] = "mask";
    EXPECT_FALSE(library.resolve(child, resolvedChild, error));
    child.features.erase("alphaMode");
    child.valueParameters["0"] = {1, 0, 0, 0};
    EXPECT_FALSE(library.resolve(child, resolvedChild, error));
    child.valueParameters.clear();
    child.featurePolicies["metalness"] = "Dynamic";
    EXPECT_FALSE(library.resolve(child, resolvedChild, error));
    child.featurePolicies.clear();

    // Range & enumeration validation.
    child.parameters["diffuseReflectionWeight"] = 1.5;
    EXPECT_FALSE(library.save("asset://FarFieldChild.material", child, error));
    child.parameters["diffuseReflectionWeight"] = 0.2;
    child.features["absorptionModel"] = "unknownModel";
    EXPECT_FALSE(library.save("asset://FarFieldChild.material", child, error));
    child.features["absorptionModel"] = "physicsMelanin";

    // Surface rejects Far Field parameters/features.
    auto surface = instance();
    surface.parameters["diffuseReflectionWeight"] = 0.3;
    EXPECT_FALSE(library.resolve(surface, resolvedChild, error));
    surface.parameters.erase("diffuseReflectionWeight");
    surface.parameters["hairBaseColor"] = {0.4, 0.2, 0.1};
    EXPECT_FALSE(library.resolve(surface, resolvedChild, error));
    surface.parameters.erase("hairBaseColor");
    surface.features["absorptionModel"] = "color";
    EXPECT_FALSE(library.resolve(surface, resolvedChild, error));

    // Direct Chiang rejects Far Field parameters/features and Far Field sources.
    auto chiangDef = defaultRTXCRChiangDefinition();
    write("Chiang.materialdef", serializeMaterialDefinition(chiangDef));
    MaterialInstance chiangInst;
    chiangInst.definition = "asset://Chiang.materialdef";
    chiangInst.parameters["diffuseReflectionWeight"] = 0.25;
    EXPECT_FALSE(library.resolve(chiangInst, resolvedChild, error));
    chiangInst.parameters.erase("diffuseReflectionWeight");
    chiangInst.features["absorptionModel"] = "color";
    EXPECT_FALSE(library.resolve(chiangInst, resolvedChild, error));
    MaterialInstance wrongExport;
    EXPECT_FALSE(createMaterialInstance(source, "asset://Chiang.materialdef", chiangDef, {}, wrongExport, error));

    // Far Field definition cannot own a Surface program.
    auto invalidDef = Json::parse(serializeMaterialDefinition(farField));
    invalidDef["surfaceProgram"] = Json::object();
    EXPECT_FALSE(deserializeMaterialDefinition(invalidDef.dump(), decoded, error));
}

TEST_F(MaterialAssets, FarFieldFiberSceneEditsPersistReloadAndValidateTransactionally)
{
    const auto farField = defaultRTXCRFarFieldDefinition();
    write("FarField.materialdef", serializeMaterialDefinition(farField));
    MaterialInstance asset;
    asset.definition = "asset://FarField.materialdef";
    asset.parameters["melanin"] = 0.3;
    asset.parameters["diffuseReflectionWeight"] = 0.25;
    asset.parameters["diffuseReflectionTint"] = {0.2, 0.7, 0.9};
    asset.parameters["hairBaseColor"] = {0.8, 0.2, 0.1};
    asset.features["absorptionModel"] = "color";
    MaterialAssetLibrary library(root);
    ASSERT_TRUE(library.save("asset://FarField.material", asset, error)) << error;

    scene::SceneDocument document;
    loadScene(document);
    ASSERT_TRUE(document.setMaterialAsset(0, "asset://FarField.material", root, error)) << error;
    EXPECT_TRUE(document.materials()[0].rtxcrHair);
    EXPECT_TRUE(document.materials()[0].rtxcrHairFarField);
    EXPECT_EQ(document.materials()[0].rtxcrHairAbsorptionModel, scene::RenderMaterial::HairAbsorptionModel::Color);
    EXPECT_FLOAT_EQ(document.materials()[0].rtxcrHairDiffuseReflectionWeight, 0.25f);

    auto edited = document.materials()[0];
    edited.rtxcrHairDiffuseReflectionWeight = 0.45f;
    edited.rtxcrHairAbsorptionModel = scene::RenderMaterial::HairAbsorptionModel::PhysicsMelanin;
    const auto revision = document.materialRevision();
    ASSERT_TRUE(document.setMaterialProperties(0, edited));
    EXPECT_GT(document.materialRevision(), revision);

    auto invalid = edited;
    invalid.rtxcrHairDiffuseReflectionWeight = 1.5f;
    EXPECT_FALSE(document.setMaterialProperties(0, invalid));
    invalid = edited;
    invalid.rtxcrHair = false;
    EXPECT_FALSE(document.setMaterialProperties(0, invalid));

    ASSERT_TRUE(document.save(error)) << error;
    scene::SceneDocument reloaded;
    ASSERT_TRUE(reloaded.load(document.documentPath())) << reloaded.documentWarning();
    EXPECT_TRUE(reloaded.documentWarning().empty()) << reloaded.documentWarning();
    EXPECT_TRUE(reloaded.materials()[0].rtxcrHair);
    EXPECT_TRUE(reloaded.materials()[0].rtxcrHairFarField);
    EXPECT_EQ(reloaded.materials()[0].rtxcrHairAbsorptionModel, scene::RenderMaterial::HairAbsorptionModel::PhysicsMelanin);
    EXPECT_FLOAT_EQ(reloaded.materials()[0].rtxcrHairDiffuseReflectionWeight, 0.45f);
    EXPECT_FLOAT_EQ(reloaded.materials()[0].rtxcrHairDiffuseReflectionTint.z, 0.9f);
}

} // namespace
} // namespace metallic::tests
