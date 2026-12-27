#include "Runtime/Environment/PhysicalEnvironmentPresets.h"
#include "Runtime/Scene/PhysicalLightPresets.h"
#include "SceneTestsInternal.h"

#include <barrier>

namespace {
namespace scene_editing_env_tests {
using namespace metallic::scene_tests_detail;

void testCompositeSceneDocumentValidation(const std::filesystem::path& baseDirectory)
{
    const std::filesystem::path directory =
        baseDirectory / "composite_scene_document_validation";
    const std::filesystem::path sourceADirectory = directory / "source_a";
    const std::filesystem::path sourceBDirectory = directory / "source_b";
    std::filesystem::create_directories(sourceADirectory);
    std::filesystem::create_directories(sourceBDirectory);
    writeFullScene(sourceADirectory);
    writeFullScene(sourceBDirectory);
    const std::filesystem::path documentPath =
        directory / "invalid.metallic_scene.json";

    const auto serializeMatrix = [](const float4x4& matrix) {
        nlohmann::json value = nlohmann::json::array();
        for (const float component : matrix.a) {
            value.push_back(component);
        }
        return value;
    };
    const auto source = [&](std::string id, std::string path) {
        return nlohmann::json{
            {"id", std::move(id)},
            {"path", std::move(path)},
            {"mountMatrix", serializeMatrix(float4x4::Identity())},
            {"enabled", true},
        };
    };
    const auto manifest = [&](nlohmann::json sources, nlohmann::json nodes) {
        return nlohmann::json{
            {"version", 4},
            {"sources", std::move(sources)},
            {"nodes", std::move(nodes)},
        };
    };
    const auto expectRejected =
        [&](nlohmann::json document,
            const std::string& warningFragment) {
            writeTextFile(documentPath, document.dump(2));
            metallic::scene::SceneDocument rejected;
            EXPECT_FALSE(rejected.load(documentPath));
            EXPECT_NE(
                rejected.documentWarning().find(warningFragment),
                std::string::npos) << rejected.documentWarning();
            EXPECT_FALSE(rejected.valid());
            EXPECT_TRUE(rejected.sources().empty());
        };

    expectRejected(
        manifest(
            nlohmann::json::array({
                source("duplicate", "source_a/scene.gltf"),
                source("duplicate", "source_b/scene.gltf"),
            }),
            nlohmann::json::array()),
        "duplicate source id");

    nlohmann::json invalidMount = source("source-a", "source_a/scene.gltf");
    invalidMount["mountMatrix"] = nlohmann::json::array({1.0f, 0.0f});
    expectRejected(
        manifest(
            nlohmann::json::array({std::move(invalidMount)}),
            nlohmann::json::array()),
        "mountMatrix is invalid");

    nlohmann::json invalidEnabled = source("source-a", "source_a/scene.gltf");
    invalidEnabled["enabled"] = "yes";
    expectRejected(
        manifest(
            nlohmann::json::array({std::move(invalidEnabled)}),
            nlohmann::json::array()),
        "enabled must be a boolean");

    nlohmann::json invalidEnvironment = manifest(
        nlohmann::json::array({source("source-a", "source_a/scene.gltf")}),
        nlohmann::json::array());
    invalidEnvironment["world"] = {
        {"environment", {
            {"enabled", "yes"},
            {"intensity", nlohmann::json::object()},
        }},
    };
    expectRejected(
        std::move(invalidEnvironment),
        "world.environment fields have invalid types");

    expectRejected(
        manifest(
            nlohmann::json::array({source("missing", "missing.gltf")}),
            nlohmann::json::array()),
        "Failed to load composed scene source 'missing'");

    float4x4 ignoredOverride = float4x4::Identity();
    ignoredOverride.a03 = 42.0f;
    writeTextFile(
        documentPath,
        manifest(
            nlohmann::json::array({
                source("source-a", "source_a/scene.gltf"),
                source("source-b", "source_b/scene.gltf"),
            }),
            nlohmann::json::array({
                {
                    {"sourceId", "unknown"},
                    {"nodeIndex", 1},
                    {"sourceName", "Mesh Node"},
                    {"localMatrix", serializeMatrix(ignoredOverride)},
                },
            })).dump(2));
    metallic::scene::SceneDocument partiallyApplied;
    ASSERT_TRUE(partiallyApplied.load(documentPath))
        << partiallyApplied.documentWarning();
    EXPECT_NE(
        partiallyApplied.documentWarning().find(
            "out-of-range source 'unknown' node 1 override"),
        std::string::npos) << partiallyApplied.documentWarning();
    ASSERT_EQ(partiallyApplied.sources().size(), 2u);
    const metallic::scene::ConstSceneObject sourceAMesh =
        partiallyApplied.objectForSourceNode("source-a", 1);
    const metallic::scene::ConstSceneObject sourceBMesh =
        partiallyApplied.objectForSourceNode("source-b", 1);
    ASSERT_TRUE(sourceAMesh);
    ASSERT_TRUE(sourceBMesh);
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        sourceAMesh.getComponent<metallic::scene::TransformComponent>().localMatrix,
        sourceAMesh.getComponent<metallic::scene::TransformComponent>().authoredLocalMatrix));
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        sourceBMesh.getComponent<metallic::scene::TransformComponent>().localMatrix,
        sourceBMesh.getComponent<metallic::scene::TransformComponent>().authoredLocalMatrix));
}


void testMutableSceneTransforms(const std::filesystem::path& directory)
{
    const std::filesystem::path gltfPath = writeFullScene(directory);
    metallic::scene::Scene scene;
    ASSERT_TRUE(scene.load(gltfPath)) << scene.lastLoadResult().error;
    ASSERT_EQ(scene.nodes().size(), 5u);
    ASSERT_EQ(scene.renderNodes().size(), 1u);
    ASSERT_EQ(scene.cameras().size(), 2u);
    ASSERT_EQ(scene.lights().size(), 1u);

    const float4x4 authoredRoot = scene.nodes()[0].authoredLocalMatrix;
    float4x4 editedRoot = float4x4::Identity();
    editedRoot.SetupByTranslation(float3(2.0f, 3.0f, 4.0f));
    EXPECT_TRUE(scene.setNodeLocalMatrix(0, editedRoot));
    EXPECT_EQ(scene.transformRevision(), 1u);
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(scene.nodes()[0].authoredLocalMatrix, authoredRoot));
    EXPECT_EQ(scene.nodes()[0].transformRevision, 1u);
    EXPECT_EQ(scene.nodes()[1].transformRevision, 1u);
    EXPECT_EQ(scene.renderNodes()[0].transformRevision, 1u);
    const metallic::scene::TransformComponent& rootTransform =
        scene.objectForNode(0).getComponent<metallic::scene::TransformComponent>();
    const metallic::scene::TransformComponent& meshTransform =
        scene.objectForNode(1).getComponent<metallic::scene::TransformComponent>();
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(rootTransform.localMatrix, editedRoot));
    EXPECT_EQ(rootTransform.transformRevision, 1u);
    EXPECT_EQ(meshTransform.transformRevision, 1u);
    expectVec3(
        float3(
            scene.nodes()[1].worldMatrix.a03,
            scene.nodes()[1].worldMatrix.a13,
            scene.nodes()[1].worldMatrix.a23),
        float3(6.0f, 3.0f, 4.0f),
        "child world transform propagated");
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        scene.renderNodes()[0].worldMatrix,
        scene.nodes()[1].worldMatrix));
    expectVec3(scene.cameras()[0].eye, float3(2.0f, 3.0f, 14.0f), "camera transform propagated");
    expectVec3(
        float3(
            scene.lights()[0].worldMatrix.a03,
            scene.lights()[0].worldMatrix.a13,
            scene.lights()[0].worldMatrix.a23),
        float3(2.0f, 3.0f, 4.0f),
        "light transform propagated");
    ASSERT_TRUE(scene.bounds().valid);
    expectVec3(scene.bounds().min, float3(6.0f, 3.0f, 4.0f), "scene bounds min updated");
    expectVec3(scene.bounds().max, float3(7.0f, 4.0f, 4.0f), "scene bounds max updated");

    float4x4 editedMeshWorld = scene.nodes()[1].worldMatrix;
    editedMeshWorld.a03 += 2.0f;
    editedMeshWorld.a13 += 1.0f;
    const metallic::scene::SceneEntity meshObject = scene.objectForNode(1).entity();
    ASSERT_TRUE(scene.setObjectWorldMatrix(meshObject, editedMeshWorld));
    EXPECT_EQ(scene.transformRevision(), 2u);
    expectVec3(
        float3(
            scene.objectForNode(1).getComponent<metallic::scene::TransformComponent>().localMatrix.a03,
            scene.objectForNode(1).getComponent<metallic::scene::TransformComponent>().localMatrix.a13,
            scene.objectForNode(1).getComponent<metallic::scene::TransformComponent>().localMatrix.a23),
        float3(6.0f, 1.0f, 0.0f),
        "object world edit converted to parent-relative local transform");
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        scene.renderNodes()[0].worldMatrix,
        editedMeshWorld));

    EXPECT_FALSE(scene.setNodeLocalMatrix(0, editedRoot));
    EXPECT_EQ(scene.transformRevision(), 2u);
    EXPECT_FALSE(scene.setNodeLocalMatrix(-1, editedRoot));
}

void testGeometryTransformRevision(const std::filesystem::path& directory)
{
    using namespace metallic::scene;
    const std::filesystem::path gltfPath = writeFullScene(directory);
    Scene scene;
    EXPECT_EQ(scene.geometryTransformRevision(), 0u);
    ASSERT_TRUE(scene.load(gltfPath)) << scene.lastLoadResult().error;
    ASSERT_EQ(scene.renderNodes().size(), 1u);
    EXPECT_EQ(scene.geometryTransformRevision(), 0u);
    const float4x4 meshWorld = scene.renderNodes()[0].worldMatrix;
    const Bounds originalBounds = scene.bounds();

    // A light or camera transform is still observable by its own consumers,
    // but neither may invalidate unchanged mesh instances or ray tracing data.
    for (const int32_t nodeIndex : {4, 2, 3}) {
        const float4x4 originalLocal = scene.nodes()[nodeIndex].localMatrix;
        float4x4 editedLocal = originalLocal;
        editedLocal.a03 += 2.0f;
        const uint64_t before = scene.transformRevision();
        ASSERT_TRUE(scene.setNodeLocalMatrix(nodeIndex, editedLocal));
        EXPECT_GT(scene.transformRevision(), before);
        EXPECT_EQ(scene.nodes()[nodeIndex].transformRevision, scene.transformRevision());
        EXPECT_EQ(scene.geometryTransformRevision(), 0u);
        EXPECT_EQ(scene.renderNodes()[0].transformRevision, 0u);
        EXPECT_TRUE(matrixNearlyEqual(scene.renderNodes()[0].worldMatrix, meshWorld));
        expectVec3(scene.bounds().min, originalBounds.min, "non-geometry edit preserves bounds min");
        expectVec3(scene.bounds().max, originalBounds.max, "non-geometry edit preserves bounds max");
        if (nodeIndex == 4) {
            EXPECT_TRUE(matrixNearlyEqual(scene.lights()[0].worldMatrix, scene.nodes()[4].worldMatrix));
        } else {
            EXPECT_FLOAT_EQ(scene.cameras()[nodeIndex - 2].eye.x, scene.nodes()[nodeIndex].worldMatrix.a03);
        }
        ASSERT_TRUE(scene.setNodeLocalMatrix(nodeIndex, originalLocal));
        EXPECT_EQ(scene.geometryTransformRevision(), 0u);
    }

    const float4x4 originalRoot = scene.nodes()[0].localMatrix;
    float4x4 editedRoot = originalRoot;
    editedRoot.a13 += 3.0f;
    ASSERT_TRUE(scene.setNodeLocalMatrix(0, editedRoot));
    const uint64_t movedRevision = scene.geometryTransformRevision();
    EXPECT_EQ(movedRevision, scene.transformRevision());
    EXPECT_GT(movedRevision, 0u);
    EXPECT_FALSE(matrixNearlyEqual(scene.renderNodes()[0].worldMatrix, meshWorld));

    // Undo changes the actual geometry again even though it restores an older pose.
    ASSERT_TRUE(scene.setNodeLocalMatrix(0, originalRoot));
    EXPECT_GT(scene.geometryTransformRevision(), movedRevision);
    EXPECT_EQ(scene.geometryTransformRevision(), scene.transformRevision());
    EXPECT_TRUE(matrixNearlyEqual(scene.renderNodes()[0].worldMatrix, meshWorld));
    const uint64_t restoredRevision = scene.geometryTransformRevision();
    EXPECT_FALSE(scene.setNodeLocalMatrix(0, originalRoot));
    EXPECT_EQ(scene.geometryTransformRevision(), restoredRevision);
    float4x4 editedLight = scene.nodes()[4].localMatrix;
    editedLight.a23 += 4.0f;
    ASSERT_TRUE(scene.setNodeLocalMatrix(4, editedLight));
    EXPECT_GT(scene.transformRevision(), restoredRevision);
    EXPECT_EQ(scene.geometryTransformRevision(), restoredRevision);

    ASSERT_TRUE(scene.setObjectVisible(scene.objectForNode(1).entity(), false));
    EXPECT_EQ(scene.geometryTransformRevision(), restoredRevision);
    EXPECT_GT(scene.visibilityRevision(), 0u);
    scene.clear();
    EXPECT_EQ(scene.geometryTransformRevision(), 0u);
    ASSERT_TRUE(scene.load(gltfPath)) << scene.lastLoadResult().error;
    EXPECT_EQ(scene.geometryTransformRevision(), 0u);
}

void testGeometryTransformRevisionWithLightAndCameraAncestors(const std::filesystem::path& directory)
{
    using namespace metallic::scene;
    const std::filesystem::path gltfPath = writeFullScene(directory);
    nlohmann::json original;
    {
        std::ifstream stream(gltfPath, std::ios::binary);
        ASSERT_TRUE(stream.good());
        stream >> original;
    }
    for (const int32_t parentIndex : {2, 4}) {
        SCOPED_TRACE(parentIndex);
        nlohmann::json nested = original;
        nested["nodes"][0]["children"] = nlohmann::json::array({2, 3, 4});
        nested["nodes"][parentIndex]["children"] = nlohmann::json::array({1});
        const auto nestedPath = directory / ("geometry_ancestor_" + std::to_string(parentIndex) + ".gltf");
        writeTextFile(nestedPath, nested.dump(2));

        Scene scene;
        ASSERT_TRUE(scene.load(nestedPath)) << scene.lastLoadResult().error;
        ASSERT_EQ(scene.renderNodes().size(), 1u);
        EXPECT_EQ(scene.geometryTransformRevision(), 0u);
        const float4x4 originalWorld = scene.renderNodes()[0].worldMatrix;
        const float4x4 originalParent = scene.nodes()[parentIndex].localMatrix;
        float4x4 movedParent = originalParent;
        movedParent.a03 += 5.0f;
        ASSERT_TRUE(scene.setNodeLocalMatrix(parentIndex, movedParent));
        EXPECT_EQ(scene.geometryTransformRevision(), scene.transformRevision());
        EXPECT_GT(scene.geometryTransformRevision(), 0u);
        EXPECT_FLOAT_EQ(scene.renderNodes()[0].worldMatrix.a03, originalWorld.a03 + 5.0f);
        const uint64_t movedRevision = scene.geometryTransformRevision();
        ASSERT_TRUE(scene.setNodeLocalMatrix(parentIndex, originalParent));
        EXPECT_GT(scene.geometryTransformRevision(), movedRevision);
        EXPECT_TRUE(matrixNearlyEqual(scene.renderNodes()[0].worldMatrix, originalWorld));
    }
}

void testMutableSceneVisibility(const std::filesystem::path& directory)
{
    const std::filesystem::path gltfPath = writeFullScene(directory);
    metallic::scene::Scene scene;
    ASSERT_TRUE(scene.load(gltfPath)) << scene.lastLoadResult().error;
    ASSERT_EQ(scene.nodes().size(), 5u);
    ASSERT_EQ(scene.renderNodes().size(), 1u);

    const metallic::scene::SceneEntity rootObject = scene.objectForNode(0).entity();
    const metallic::scene::SceneEntity meshObject = scene.objectForNode(1).entity();
    const uint64_t initialVisibilityRevision = scene.visibilityRevision();
    const uint64_t initialStructuralRevision = scene.sceneGraph().structuralRevision();
    const uint64_t initialTransformRevision = scene.transformRevision();

    ASSERT_TRUE(scene.setObjectVisible(rootObject, false));
    EXPECT_EQ(scene.visibilityRevision(), initialVisibilityRevision + 1u);
    EXPECT_EQ(scene.sceneGraph().structuralRevision(), initialStructuralRevision);
    EXPECT_EQ(scene.transformRevision(), initialTransformRevision);
    EXPECT_FALSE(scene.nodes()[0].visible);
    EXPECT_FALSE(scene.nodes()[1].visible);
    EXPECT_FALSE(scene.renderNodes()[0].visible);
    EXPECT_FALSE(
        scene.objectForNode(0).getComponent<metallic::scene::VisibilityComponent>().worldVisible);
    EXPECT_FALSE(
        scene.objectForNode(1).getComponent<metallic::scene::VisibilityComponent>().worldVisible);

    EXPECT_FALSE(scene.setObjectVisible(rootObject, false));
    EXPECT_EQ(scene.visibilityRevision(), initialVisibilityRevision + 1u);

    ASSERT_TRUE(scene.setObjectVisible(rootObject, true));
    EXPECT_EQ(scene.visibilityRevision(), initialVisibilityRevision + 2u);
    EXPECT_TRUE(scene.nodes()[0].visible);
    EXPECT_TRUE(scene.nodes()[1].visible);
    EXPECT_TRUE(scene.renderNodes()[0].visible);

    ASSERT_TRUE(scene.setObjectVisible(meshObject, false));
    EXPECT_EQ(scene.visibilityRevision(), initialVisibilityRevision + 3u);
    EXPECT_TRUE(scene.nodes()[0].visible);
    EXPECT_FALSE(scene.nodes()[1].visible);
    EXPECT_FALSE(scene.renderNodes()[0].visible);
    EXPECT_TRUE(
        scene.objectForNode(0).getComponent<metallic::scene::VisibilityComponent>().localVisible);
    EXPECT_FALSE(
        scene.objectForNode(1).getComponent<metallic::scene::VisibilityComponent>().localVisible);
    EXPECT_EQ(scene.sceneGraph().structuralRevision(), initialStructuralRevision);
    EXPECT_EQ(scene.transformRevision(), initialTransformRevision);

    EXPECT_FALSE(scene.setObjectVisible(metallic::scene::kNullSceneEntity, true));
    EXPECT_EQ(scene.visibilityRevision(), initialVisibilityRevision + 3u);
}

void testSceneDocumentRoundTrip(const std::filesystem::path& baseDirectory)
{
    const std::filesystem::path directory = baseDirectory / "scene_document";
    std::filesystem::create_directories(directory);
    const std::filesystem::path gltfPath = writeFullScene(directory);
    const std::filesystem::path sidecarPath =
        metallic::scene::SceneDocument::sidecarPathForSource(gltfPath);
    std::error_code cleanupError;
    std::filesystem::remove(sidecarPath, cleanupError);
    std::filesystem::remove(sidecarPath.string() + ".tmp", cleanupError);

    metallic::scene::SceneDocument unsavedDocument;
    ASSERT_TRUE(unsavedDocument.load(gltfPath)) << unsavedDocument.lastLoadResult().error;
    float4x4 discarded = unsavedDocument.nodes()[1].localMatrix;
    discarded.a03 += 25.0f;
    ASSERT_TRUE(unsavedDocument.setObjectLocalMatrix(
        unsavedDocument.objectForNode(1).entity(),
        discarded));
    ASSERT_TRUE(unsavedDocument.dirty());
    std::string revertMessage;
    ASSERT_TRUE(unsavedDocument.revert(revertMessage)) << revertMessage;
    EXPECT_FALSE(unsavedDocument.dirty());
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        unsavedDocument.nodes()[1].localMatrix,
        unsavedDocument.nodes()[1].authoredLocalMatrix));

    const std::filesystem::path failedRevertDirectory = baseDirectory / "failed_scene_revert";
    std::filesystem::create_directories(failedRevertDirectory);
    const std::filesystem::path failedRevertSource = writeFullScene(failedRevertDirectory);
    metallic::scene::SceneDocument preservedDocument;
    ASSERT_TRUE(preservedDocument.load(failedRevertSource))
        << preservedDocument.lastLoadResult().error;
    float4x4 preservedEdit = preservedDocument.nodes()[1].localMatrix;
    preservedEdit.a13 += 17.0f;
    ASSERT_TRUE(preservedDocument.setObjectLocalMatrix(
        preservedDocument.objectForNode(1).entity(),
        preservedEdit));
    ASSERT_TRUE(std::filesystem::remove(failedRevertSource));
    std::string failedRevertMessage;
    EXPECT_FALSE(preservedDocument.revert(failedRevertMessage));
    EXPECT_TRUE(preservedDocument.valid());
    EXPECT_TRUE(preservedDocument.dirty());
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        preservedDocument.nodes()[1].localMatrix,
        preservedEdit));

    metallic::scene::SceneDocument document;
    ASSERT_TRUE(document.load(gltfPath)) << document.lastLoadResult().error;
    EXPECT_FALSE(document.dirty());
    float4x4 edited = document.nodes()[1].localMatrix;
    edited.a03 = 9.0f;
    const metallic::scene::ConstSceneObject editedObject = document.objectForNode(1);
    const metallic::scene::RelationshipComponent& relationship =
        editedObject.getComponent<metallic::scene::RelationshipComponent>();
    ASSERT_NE(relationship.parent, metallic::scene::kNullSceneEntity);
    const float4x4 editedWorld =
        document.sceneGraph().object(relationship.parent)
            .getComponent<metallic::scene::TransformComponent>().worldMatrix * edited;
    EXPECT_TRUE(document.setObjectWorldMatrix(editedObject.entity(), editedWorld));
    EXPECT_TRUE(document.dirty());
    const std::filesystem::path environmentPath = directory / "lighting" / "studio.hdr";
    std::filesystem::create_directories(environmentPath.parent_path());
    writeTextFile(environmentPath, "test environment placeholder");
    EXPECT_TRUE(document.setEnvironment(metallic::scene::EnvironmentSettings{
        .enabled = true,
        .path = environmentPath,
        .intensity = 2.5f,
        .rotationDegrees = 37.0f,
        .visible = false,
        .sourceColorSpace = metallic::render::kACEScg,
    }));
    EXPECT_TRUE(document.dirty());
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    EXPECT_FALSE(document.dirty());
    EXPECT_TRUE(std::filesystem::exists(sidecarPath));

    nlohmann::json saved;
    {
        std::ifstream stream(sidecarPath, std::ios::binary);
        stream >> saved;
    }
    ASSERT_EQ(saved.value("version", 0), 3);
    ASSERT_TRUE(saved.contains("nodes"));
    ASSERT_EQ(saved["nodes"].size(), 1u);
    EXPECT_EQ(saved["nodes"][0].value("nodeIndex", -1), 1);
    EXPECT_EQ(saved["nodes"][0].value("sourceName", std::string{}), "Mesh Node");
    ASSERT_TRUE(saved.contains("world"));
    ASSERT_TRUE(saved["world"].contains("environment"));
    const nlohmann::json& savedEnvironment = saved["world"]["environment"];
    EXPECT_EQ(savedEnvironment.value("path", std::string{}), "lighting/studio.hdr");
    EXPECT_FLOAT_EQ(savedEnvironment.value("intensity", 0.0f), 2.5f);
    EXPECT_FLOAT_EQ(savedEnvironment.value("rotationDegrees", 0.0f), 37.0f);
    EXPECT_FALSE(savedEnvironment.value("visible", true));
    EXPECT_EQ(savedEnvironment.value("colorSpace", std::string{}), "acescg");

    metallic::scene::SceneDocument autoDiscovered;
    ASSERT_TRUE(autoDiscovered.load(gltfPath)) << autoDiscovered.lastLoadResult().error;
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(autoDiscovered.nodes()[1].localMatrix, edited));
    EXPECT_FALSE(autoDiscovered.dirty());
    EXPECT_TRUE(autoDiscovered.hasEnvironmentSettings());
    EXPECT_EQ(
        std::filesystem::weakly_canonical(autoDiscovered.environment().path),
        std::filesystem::weakly_canonical(environmentPath));
    EXPECT_FLOAT_EQ(autoDiscovered.environment().intensity, 2.5f);
    EXPECT_FLOAT_EQ(autoDiscovered.environment().rotationDegrees, 37.0f);
    EXPECT_FALSE(autoDiscovered.environment().visible);
    EXPECT_EQ(autoDiscovered.environment().sourceColorSpace, metallic::render::kACEScg);
    EXPECT_TRUE(autoDiscovered.environment().sourceColorSpaceExplicit);

    metallic::scene::SceneDocument directlyOpened;
    ASSERT_TRUE(directlyOpened.load(sidecarPath)) << directlyOpened.lastLoadResult().error;
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(directlyOpened.nodes()[1].localMatrix, edited));
    EXPECT_EQ(
        std::filesystem::weakly_canonical(directlyOpened.sourcePath()),
        std::filesystem::weakly_canonical(gltfPath));

    const nlohmann::json validSaved = saved;
    nlohmann::json versionTwo = validSaved;
    versionTwo["version"] = 2;
    writeTextFile(sidecarPath, versionTwo.dump(2));
    metallic::scene::SceneDocument versionTwoDocument;
    ASSERT_TRUE(versionTwoDocument.load(gltfPath)) << versionTwoDocument.lastLoadResult().error;
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        versionTwoDocument.nodes()[1].localMatrix,
        edited));
    EXPECT_TRUE(versionTwoDocument.hasEnvironmentSettings());

    nlohmann::json versionOne = validSaved;
    versionOne["version"] = 1;
    versionOne.erase("world");
    writeTextFile(sidecarPath, versionOne.dump(2));
    metallic::scene::SceneDocument versionOneDocument;
    ASSERT_TRUE(versionOneDocument.load(gltfPath)) << versionOneDocument.lastLoadResult().error;
    EXPECT_FALSE(versionOneDocument.hasEnvironmentSettings());
    EXPECT_TRUE(versionOneDocument.environment().path.empty());

    saved = validSaved;
    nlohmann::json outOfRangeOverride = saved["nodes"][0];
    outOfRangeOverride["nodeIndex"] = 9999;
    saved["nodes"].push_back(std::move(outOfRangeOverride));
    writeTextFile(sidecarPath, saved.dump(2));
    metallic::scene::SceneDocument partiallyApplied;
    ASSERT_TRUE(partiallyApplied.load(gltfPath)) << partiallyApplied.lastLoadResult().error;
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(partiallyApplied.nodes()[1].localMatrix, edited));
    EXPECT_NE(partiallyApplied.documentWarning().find("out-of-range"), std::string::npos);

    saved = validSaved;
    saved["source"] = "other.gltf";
    writeTextFile(sidecarPath, saved.dump(2));
    metallic::scene::SceneDocument wrongSource;
    EXPECT_FALSE(wrongSource.load(gltfPath));
    EXPECT_NE(wrongSource.documentWarning().find("does not match"), std::string::npos);

    saved = validSaved;
    saved["nodes"][0]["sourceName"] = "Renamed In Source";
    writeTextFile(sidecarPath, saved.dump(2));
    metallic::scene::SceneDocument mismatched;
    ASSERT_TRUE(mismatched.load(gltfPath)) << mismatched.lastLoadResult().error;
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        mismatched.nodes()[1].localMatrix,
        mismatched.nodes()[1].authoredLocalMatrix));
    EXPECT_NE(mismatched.documentWarning().find("sourceName"), std::string::npos);
}

void testSceneDocumentPropertyRoundTrip(const std::filesystem::path& baseDirectory)
{
    const std::filesystem::path directory = baseDirectory / "scene_property_document";
    std::filesystem::create_directories(directory);
    const std::filesystem::path gltfPath = writeEditablePropertiesScene(directory);
    const std::filesystem::path sidecarPath =
        metallic::scene::SceneDocument::sidecarPathForSource(gltfPath);
    std::error_code cleanupError;
    std::filesystem::remove(sidecarPath, cleanupError);
    std::filesystem::remove(sidecarPath.string() + ".tmp", cleanupError);

    metallic::scene::SceneDocument document;
    ASSERT_TRUE(document.load(gltfPath)) << document.lastLoadResult().error;
    ASSERT_EQ(document.cameras().size(), 2u);
    ASSERT_EQ(document.lights().size(), 1u);

    constexpr int32_t kPerspectiveNodeIndex = 0;
    constexpr int32_t kOrthographicNodeIndex = 1;
    constexpr int32_t kLightNodeIndex = 2;
    const metallic::scene::ConstSceneObject perspectiveObject =
        document.objectForNode(kPerspectiveNodeIndex);
    const metallic::scene::ConstSceneObject orthographicObject =
        document.objectForNode(kOrthographicNodeIndex);
    const metallic::scene::ConstSceneObject lightObject =
        document.objectForNode(kLightNodeIndex);
    ASSERT_TRUE(perspectiveObject);
    ASSERT_TRUE(orthographicObject);
    ASSERT_TRUE(lightObject);

    const metallic::scene::CameraComponent& perspectiveComponent =
        perspectiveObject.getComponent<metallic::scene::CameraComponent>();
    const metallic::scene::CameraComponent& orthographicComponent =
        orthographicObject.getComponent<metallic::scene::CameraComponent>();
    const metallic::scene::LightComponent& lightComponent =
        lightObject.getComponent<metallic::scene::LightComponent>();
    const metallic::scene::CameraProperties authoredPerspective =
        perspectiveComponent.authoredProperties;
    const metallic::scene::CameraProperties authoredOrthographic =
        orthographicComponent.authoredProperties;
    const metallic::scene::LightProperties authoredLight = lightComponent.authoredProperties;
    expectCameraProperties(
        perspectiveComponent.properties,
        authoredPerspective,
        "initial perspective component");
    expectCameraProperties(
        orthographicComponent.properties,
        authoredOrthographic,
        "initial orthographic component");
    expectLightProperties(lightComponent.properties, authoredLight, "initial light component");

    const uint64_t initialContentRevision = document.sceneGraph().contentRevision();
    const uint64_t initialTransformRevision = document.transformRevision();

    metallic::scene::CameraProperties invalidPerspective = authoredPerspective;
    invalidPerspective.znear = 0.0;
    EXPECT_FALSE(document.setObjectCameraProperties(
        perspectiveObject.entity(),
        invalidPerspective));
    metallic::scene::CameraProperties unsupportedPerspective = authoredPerspective;
    unsupportedPerspective.yfov += 0.1;
    unsupportedPerspective.xmag += 0.0000005;
    EXPECT_FALSE(document.setObjectCameraProperties(
        perspectiveObject.entity(),
        unsupportedPerspective));
    metallic::scene::LightProperties invalidLight = authoredLight;
    invalidLight.innerConeAngle = invalidLight.outerConeAngle;
    EXPECT_FALSE(document.setObjectLightProperties(lightObject.entity(), invalidLight));
    EXPECT_FALSE(document.setObjectCameraProperties(lightObject.entity(), authoredPerspective));
    EXPECT_FALSE(document.setObjectLightProperties(
        perspectiveObject.entity(),
        authoredLight));
    EXPECT_FALSE(document.dirty());
    EXPECT_EQ(document.sceneGraph().contentRevision(), initialContentRevision);
    EXPECT_EQ(document.transformRevision(), initialTransformRevision);
    expectCameraProperties(
        perspectiveComponent.properties,
        authoredPerspective,
        "rejected perspective component");
    expectLightProperties(lightComponent.properties, authoredLight, "rejected light component");
    expectCameraSnapshot(
        document.cameras()[static_cast<size_t>(perspectiveComponent.renderCameraIndex)],
        authoredPerspective,
        "rejected perspective snapshot");
    expectLightSnapshot(
        document.lights()[static_cast<size_t>(lightComponent.renderLightIndex)],
        authoredLight,
        "rejected light snapshot");

    metallic::scene::CameraProperties editedPerspective = authoredPerspective;
    editedPerspective.yfov = 1.1;
    editedPerspective.aspectRatio = 1.5;
    editedPerspective.znear = 0.25;
    editedPerspective.zfar = 500.0;
    metallic::scene::CameraProperties editedOrthographic = authoredOrthographic;
    editedOrthographic.xmag = 8.0;
    editedOrthographic.ymag = 6.0;
    editedOrthographic.znear = 0.05;
    editedOrthographic.zfar = 90.0;
    metallic::scene::LightProperties editedLight = authoredLight;
    editedLight.color = float3(0.2f, 0.4f, 0.8f);
    editedLight.intensity = 12.5;
    editedLight.range = 25.0;
    editedLight.innerConeAngle = 0.2;
    editedLight.outerConeAngle = 1.57079632679489661923;
    editedLight.sourceRadius = 0.125;
    EXPECT_DOUBLE_EQ(authoredLight.volumetricScatteringIntensity, 1.0);
    EXPECT_FALSE(authoredLight.castVolumetricShadow);
    editedLight.volumetricScatteringIntensity = 2.5;
    editedLight.castVolumetricShadow = true;

    ASSERT_TRUE(document.setObjectCameraProperties(
        perspectiveObject.entity(),
        editedPerspective));
    EXPECT_EQ(
        document.sceneGraph().contentRevision(),
        initialContentRevision + 1u);
    expectCameraProperties(
        perspectiveComponent.properties,
        editedPerspective,
        "immediate perspective component");
    expectCameraSnapshot(
        document.cameras()[static_cast<size_t>(perspectiveComponent.renderCameraIndex)],
        editedPerspective,
        "immediate perspective snapshot");
    ASSERT_TRUE(document.setObjectCameraProperties(
        orthographicObject.entity(),
        editedOrthographic));
    EXPECT_EQ(
        document.sceneGraph().contentRevision(),
        initialContentRevision + 2u);
    expectCameraProperties(
        orthographicComponent.properties,
        editedOrthographic,
        "immediate orthographic component");
    expectCameraSnapshot(
        document.cameras()[static_cast<size_t>(orthographicComponent.renderCameraIndex)],
        editedOrthographic,
        "immediate orthographic snapshot");
    ASSERT_TRUE(document.setObjectLightProperties(lightObject.entity(), editedLight));
    EXPECT_EQ(
        document.sceneGraph().contentRevision(),
        initialContentRevision + 3u);
    expectLightProperties(
        lightComponent.properties,
        editedLight,
        "immediate light component");
    expectLightSnapshot(
        document.lights()[static_cast<size_t>(lightComponent.renderLightIndex)],
        editedLight,
        "immediate light snapshot");
    EXPECT_TRUE(document.dirty());
    EXPECT_EQ(document.transformRevision(), initialTransformRevision);
    EXPECT_EQ(
        document.sceneGraph().contentRevision(),
        initialContentRevision + 3u);
    expectCameraProperties(
        perspectiveComponent.properties,
        editedPerspective,
        "edited perspective component");
    expectCameraProperties(
        orthographicComponent.properties,
        editedOrthographic,
        "edited orthographic component");
    expectLightProperties(lightComponent.properties, editedLight, "edited light component");
    expectCameraSnapshot(
        document.cameras()[static_cast<size_t>(perspectiveComponent.renderCameraIndex)],
        editedPerspective,
        "edited perspective snapshot");
    expectCameraSnapshot(
        document.cameras()[static_cast<size_t>(orthographicComponent.renderCameraIndex)],
        editedOrthographic,
        "edited orthographic snapshot");
    expectLightSnapshot(
        document.lights()[static_cast<size_t>(lightComponent.renderLightIndex)],
        editedLight,
        "edited light snapshot");
    expectCameraProperties(
        perspectiveComponent.authoredProperties,
        authoredPerspective,
        "preserved authored perspective");
    expectCameraProperties(
        orthographicComponent.authoredProperties,
        authoredOrthographic,
        "preserved authored orthographic");
    expectLightProperties(
        lightComponent.authoredProperties,
        authoredLight,
        "preserved authored light");

    std::string saveMessage;
    ASSERT_TRUE(document.save(saveMessage)) << saveMessage;
    EXPECT_FALSE(document.dirty());
    ASSERT_TRUE(std::filesystem::exists(sidecarPath));

    nlohmann::json saved;
    {
        std::ifstream stream(sidecarPath, std::ios::binary);
        stream >> saved;
    }
    ASSERT_EQ(saved.value("version", 0), 3);
    ASSERT_TRUE(saved.contains("nodes"));
    ASSERT_TRUE(saved["nodes"].is_array());
    ASSERT_EQ(saved["nodes"].size(), 3u);
    const auto findOverride = [&](int32_t nodeIndex) -> const nlohmann::json* {
        for (const nlohmann::json& value : saved["nodes"]) {
            if (value.is_object() && value.value("nodeIndex", -1) == nodeIndex) {
                return &value;
            }
        }
        return nullptr;
    };

    const nlohmann::json* savedPerspective = findOverride(kPerspectiveNodeIndex);
    const nlohmann::json* savedOrthographic = findOverride(kOrthographicNodeIndex);
    const nlohmann::json* savedLight = findOverride(kLightNodeIndex);
    ASSERT_NE(savedPerspective, nullptr);
    ASSERT_NE(savedOrthographic, nullptr);
    ASSERT_NE(savedLight, nullptr);
    EXPECT_FALSE(savedPerspective->contains("localMatrix"));
    EXPECT_FALSE(savedOrthographic->contains("localMatrix"));
    EXPECT_FALSE(savedLight->contains("localMatrix"));
    ASSERT_TRUE(savedPerspective->contains("camera"));
    ASSERT_TRUE(savedOrthographic->contains("camera"));
    ASSERT_TRUE(savedLight->contains("light"));
    const nlohmann::json& savedPerspectiveCamera = (*savedPerspective)["camera"];
    EXPECT_EQ(savedPerspectiveCamera.value("type", std::string{}), "perspective");
    EXPECT_DOUBLE_EQ(savedPerspectiveCamera.value("yfov", 0.0), editedPerspective.yfov);
    EXPECT_DOUBLE_EQ(
        savedPerspectiveCamera.value("aspectRatio", 0.0),
        editedPerspective.aspectRatio);
    EXPECT_DOUBLE_EQ(savedPerspectiveCamera.value("znear", 0.0), editedPerspective.znear);
    EXPECT_DOUBLE_EQ(savedPerspectiveCamera.value("zfar", 0.0), editedPerspective.zfar);
    EXPECT_FALSE(savedPerspectiveCamera.contains("xmag"));
    EXPECT_FALSE(savedPerspectiveCamera.contains("ymag"));
    const nlohmann::json& savedOrthographicCamera = (*savedOrthographic)["camera"];
    EXPECT_EQ(savedOrthographicCamera.value("type", std::string{}), "orthographic");
    EXPECT_DOUBLE_EQ(savedOrthographicCamera.value("xmag", 0.0), editedOrthographic.xmag);
    EXPECT_DOUBLE_EQ(savedOrthographicCamera.value("ymag", 0.0), editedOrthographic.ymag);
    EXPECT_DOUBLE_EQ(
        savedOrthographicCamera.value("znear", 0.0),
        editedOrthographic.znear);
    EXPECT_DOUBLE_EQ(savedOrthographicCamera.value("zfar", 0.0), editedOrthographic.zfar);
    EXPECT_FALSE(savedOrthographicCamera.contains("yfov"));
    EXPECT_FALSE(savedOrthographicCamera.contains("aspectRatio"));
    const nlohmann::json& savedLightProperties = (*savedLight)["light"];
    EXPECT_EQ(savedLightProperties.value("type", std::string{}), "spot");
    ASSERT_TRUE(savedLightProperties.contains("color"));
    ASSERT_EQ(savedLightProperties["color"].size(), 3u);
    EXPECT_FLOAT_EQ(savedLightProperties["color"][0].get<float>(), editedLight.color.x);
    EXPECT_FLOAT_EQ(savedLightProperties["color"][1].get<float>(), editedLight.color.y);
    EXPECT_FLOAT_EQ(savedLightProperties["color"][2].get<float>(), editedLight.color.z);
    EXPECT_DOUBLE_EQ(savedLightProperties.value("intensity", 0.0), editedLight.intensity);
    EXPECT_DOUBLE_EQ(savedLightProperties.value("range", 0.0), editedLight.range);
    EXPECT_DOUBLE_EQ(savedLightProperties.value("sourceRadius", 0.0), editedLight.sourceRadius);
    EXPECT_DOUBLE_EQ(savedLightProperties.at("volumetricScatteringIntensity").get<double>(),
        editedLight.volumetricScatteringIntensity);
    EXPECT_TRUE(savedLightProperties.at("castVolumetricShadow").get<bool>());
    EXPECT_DOUBLE_EQ(
        savedLightProperties.value("innerConeAngle", 0.0),
        editedLight.innerConeAngle);
    EXPECT_DOUBLE_EQ(
        savedLightProperties.value("outerConeAngle", 0.0),
        editedLight.outerConeAngle);

    const auto expectPersistedProperties = [&](const metallic::scene::SceneDocument& loaded) {
        const metallic::scene::ConstSceneObject loadedPerspective =
            loaded.objectForNode(kPerspectiveNodeIndex);
        const metallic::scene::ConstSceneObject loadedOrthographic =
            loaded.objectForNode(kOrthographicNodeIndex);
        const metallic::scene::ConstSceneObject loadedLight =
            loaded.objectForNode(kLightNodeIndex);
        ASSERT_TRUE(loadedPerspective);
        ASSERT_TRUE(loadedOrthographic);
        ASSERT_TRUE(loadedLight);
        const metallic::scene::CameraComponent& loadedPerspectiveComponent =
            loadedPerspective.getComponent<metallic::scene::CameraComponent>();
        const metallic::scene::CameraComponent& loadedOrthographicComponent =
            loadedOrthographic.getComponent<metallic::scene::CameraComponent>();
        const metallic::scene::LightComponent& loadedLightComponent =
            loadedLight.getComponent<metallic::scene::LightComponent>();
        expectCameraProperties(
            loadedPerspectiveComponent.properties,
            editedPerspective,
            "reloaded perspective component");
        expectCameraProperties(
            loadedOrthographicComponent.properties,
            editedOrthographic,
            "reloaded orthographic component");
        expectLightProperties(
            loadedLightComponent.properties,
            editedLight,
            "reloaded light component");
        expectCameraSnapshot(
            loaded.cameras()[static_cast<size_t>(
                loadedPerspectiveComponent.renderCameraIndex)],
            editedPerspective,
            "reloaded perspective snapshot");
        expectCameraSnapshot(
            loaded.cameras()[static_cast<size_t>(
                loadedOrthographicComponent.renderCameraIndex)],
            editedOrthographic,
            "reloaded orthographic snapshot");
        expectLightSnapshot(
            loaded.lights()[static_cast<size_t>(loadedLightComponent.renderLightIndex)],
            editedLight,
            "reloaded light snapshot");
        EXPECT_FALSE(loaded.dirty());
    };

    metallic::scene::SceneDocument autoDiscovered;
    ASSERT_TRUE(autoDiscovered.load(gltfPath)) << autoDiscovered.lastLoadResult().error;
    expectPersistedProperties(autoDiscovered);

    metallic::scene::SceneDocument directlyOpened;
    ASSERT_TRUE(directlyOpened.load(sidecarPath)) << directlyOpened.lastLoadResult().error;
    expectPersistedProperties(directlyOpened);
    auto shadowOnlyEdit = editedLight;
    shadowOnlyEdit.castVolumetricShadow = false;
    const auto loadedLight = directlyOpened.objectForNode(kLightNodeIndex);
    ASSERT_TRUE(directlyOpened.setObjectLightProperties(loadedLight.entity(), shadowOnlyEdit));
    EXPECT_FALSE(directlyOpened.lights()[loadedLight.getComponent<metallic::scene::LightComponent>().renderLightIndex]
        .castVolumetricShadow);

    metallic::scene::CameraProperties unsavedPerspective = editedPerspective;
    unsavedPerspective.yfov = 0.9;
    const metallic::scene::SceneEntity autoPerspectiveObject =
        autoDiscovered.objectForNode(kPerspectiveNodeIndex).entity();
    ASSERT_TRUE(autoDiscovered.setObjectCameraProperties(
        autoPerspectiveObject,
        unsavedPerspective));
    EXPECT_TRUE(autoDiscovered.dirty());
    std::string revertMessage;
    ASSERT_TRUE(autoDiscovered.revert(revertMessage)) << revertMessage;
    expectPersistedProperties(autoDiscovered);

    const std::filesystem::path fallbackDirectory = directory / "fallback";
    std::filesystem::create_directories(fallbackDirectory);
    const std::filesystem::path fallbackPath = writeFallbackScene(fallbackDirectory);
    const std::filesystem::path fallbackSidecar =
        metallic::scene::SceneDocument::sidecarPathForSource(fallbackPath);
    std::filesystem::remove(fallbackSidecar, cleanupError);
    std::filesystem::remove(fallbackSidecar.string() + ".tmp", cleanupError);
    metallic::scene::SceneDocument fallbackDocument;
    ASSERT_TRUE(fallbackDocument.load(fallbackPath))
        << fallbackDocument.lastLoadResult().error;
    ASSERT_EQ(fallbackDocument.cameras().size(), 1u);
    const metallic::scene::RenderCamera fallbackSnapshot = fallbackDocument.cameras().front();
    const metallic::scene::ConstSceneObject fallbackObject =
        fallbackDocument.sceneGraph().object(fallbackSnapshot.object);
    ASSERT_TRUE(fallbackObject);
    EXPECT_TRUE(fallbackObject.hasComponent<metallic::scene::GeneratedComponent>());
    EXPECT_FALSE(fallbackObject.hasComponent<metallic::scene::SourceNodeComponent>());
    const metallic::scene::CameraComponent& fallbackComponent =
        fallbackObject.getComponent<metallic::scene::CameraComponent>();
    const metallic::scene::CameraProperties fallbackOriginal = fallbackComponent.properties;
    metallic::scene::CameraProperties fallbackEdit = fallbackComponent.properties;
    fallbackEdit.yfov *= 0.8;
    const uint64_t fallbackContentRevision =
        fallbackDocument.sceneGraph().contentRevision();
    const uint64_t fallbackTransformRevision = fallbackDocument.transformRevision();
    EXPECT_FALSE(fallbackDocument.setObjectCameraProperties(
        fallbackObject.entity(),
        fallbackEdit));
    EXPECT_FALSE(fallbackDocument.dirty());
    EXPECT_EQ(
        fallbackDocument.sceneGraph().contentRevision(),
        fallbackContentRevision);
    EXPECT_EQ(fallbackDocument.transformRevision(), fallbackTransformRevision);
    expectCameraProperties(
        fallbackComponent.properties,
        fallbackOriginal,
        "generated fallback component");
    expectCameraSnapshot(
        fallbackDocument.cameras().front(),
        fallbackComponent.properties,
        "generated fallback snapshot");
}

void testCompositeSceneDocumentRoundTrip(const std::filesystem::path& baseDirectory)
{
    const std::filesystem::path directory = baseDirectory / "composite_scene_document";
    const std::filesystem::path sourceADirectory = directory / "source_a";
    const std::filesystem::path sourceBDirectory = directory / "source_b";
    std::filesystem::create_directories(sourceADirectory);
    std::filesystem::create_directories(sourceBDirectory);
    const std::filesystem::path sourceAPath = writeFullScene(sourceADirectory);
    const std::filesystem::path sourceBPath = writeFullScene(sourceBDirectory);
    const std::filesystem::path documentPath = directory / "world.metallic_scene.json";

    const auto serializeMatrix = [](const float4x4& matrix) {
        nlohmann::json value = nlohmann::json::array();
        for (const float component : matrix.a) {
            value.push_back(component);
        }
        return value;
    };
    float4x4 sourceBMount = float4x4::Identity();
    sourceBMount.SetupByTranslation(float3(20.0f, 0.0f, 0.0f));
    float4x4 sourceBMeshOverride = float4x4::Identity();
    sourceBMeshOverride.SetupByTranslation(float3(8.0f, 4.0f, 0.0f));
    nlohmann::json manifest{
        {"version", 4},
        {"sources", {
            {
                {"id", "source-a"},
                {"path", "source_a/scene.gltf"},
                {"mountMatrix", serializeMatrix(float4x4::Identity())},
                {"enabled", true},
            },
            {
                {"id", "source-b"},
                {"path", "source_b/scene.gltf"},
                {"mountMatrix", serializeMatrix(sourceBMount)},
                {"enabled", true},
            },
        }},
        {"nodes", {
            {
                {"sourceId", "source-b"},
                {"nodeIndex", 1},
                {"sourceName", "Mesh Node"},
                {"localMatrix", serializeMatrix(sourceBMeshOverride)},
            },
        }},
        {"world", {
            {"environment", {
                {"enabled", true},
                {"path", ""},
                {"intensity", 1.5f},
                {"rotationDegrees", 15.0f},
                {"visible", true},
            }},
        }},
    };
    writeTextFile(documentPath, manifest.dump(2));

    metallic::scene::SceneDocument document;
    ASSERT_TRUE(document.load(documentPath))
        << (document.documentWarning().empty()
                ? document.lastLoadResult().error
                : document.documentWarning());
    EXPECT_TRUE(document.sidecarLoaded());
    EXPECT_FALSE(document.dirty());
    ASSERT_EQ(document.sources().size(), 2u);
    EXPECT_EQ(document.sources()[0].id, "source-a");
    EXPECT_EQ(document.sources()[1].id, "source-b");
    EXPECT_EQ(
        std::filesystem::weakly_canonical(document.sourcePath()),
        std::filesystem::weakly_canonical(documentPath));
    EXPECT_EQ(
        std::filesystem::weakly_canonical(document.filename()),
        std::filesystem::weakly_canonical(documentPath));

    const metallic::scene::ConstSceneObject sourceAMesh =
        document.objectForSourceNode("source-a", 1);
    const metallic::scene::ConstSceneObject sourceBMesh =
        document.objectForSourceNode("source-b", 1);
    ASSERT_TRUE(sourceAMesh);
    ASSERT_TRUE(sourceBMesh);
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        sourceAMesh.getComponent<metallic::scene::TransformComponent>().localMatrix,
        sourceAMesh.getComponent<metallic::scene::TransformComponent>().authoredLocalMatrix));
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        sourceBMesh.getComponent<metallic::scene::TransformComponent>().localMatrix,
        sourceBMeshOverride));
    ASSERT_EQ(document.renderNodes().size(), 2u);
    EXPECT_NEAR(document.renderNodes()[0].worldMatrix.a03, 5.0f, 0.0001f);
    EXPECT_NEAR(document.renderNodes()[1].worldMatrix.a03, 29.0f, 0.0001f);
    EXPECT_NEAR(document.renderNodes()[1].worldMatrix.a13, 6.0f, 0.0001f);
    const uint64_t visibilityRevision = document.visibilityRevision();
    ASSERT_TRUE(document.setSourceEnabled("source-b", false));
    EXPECT_TRUE(document.dirty());
    EXPECT_GT(document.visibilityRevision(), visibilityRevision);
    EXPECT_FALSE(document.renderNodes()[1].visible);

    std::string saveMessage;
    ASSERT_TRUE(document.save(saveMessage)) << saveMessage;
    nlohmann::json saved;
    {
        std::ifstream stream(documentPath, std::ios::binary);
        ASSERT_TRUE(stream.good());
        stream >> saved;
    }
    EXPECT_EQ(saved.value("version", 0), 4);
    EXPECT_FALSE(saved.contains("source"));
    ASSERT_TRUE(saved.contains("sources"));
    ASSERT_EQ(saved["sources"].size(), 2u);
    EXPECT_EQ(saved["sources"][0].value("path", std::string{}), "source_a/scene.gltf");
    EXPECT_EQ(saved["sources"][1].value("path", std::string{}), "source_b/scene.gltf");
    EXPECT_FALSE(saved["sources"][1].value("enabled", true));
    ASSERT_TRUE(saved.contains("nodes"));
    ASSERT_EQ(saved["nodes"].size(), 1u);
    EXPECT_EQ(saved["nodes"][0].value("sourceId", std::string{}), "source-b");
    EXPECT_EQ(saved["nodes"][0].value("nodeIndex", -1), 1);
    EXPECT_EQ(saved["nodes"][0].value("sourceName", std::string{}), "Mesh Node");

    metallic::scene::SceneDocument reloaded;
    ASSERT_TRUE(reloaded.load(documentPath))
        << (reloaded.documentWarning().empty()
                ? reloaded.lastLoadResult().error
                : reloaded.documentWarning());
    const metallic::scene::ConstSceneObject reloadedSourceAMesh =
        reloaded.objectForSourceNode("source-a", 1);
    const metallic::scene::ConstSceneObject reloadedSourceBMesh =
        reloaded.objectForSourceNode("source-b", 1);
    ASSERT_TRUE(reloadedSourceAMesh);
    ASSERT_TRUE(reloadedSourceBMesh);
    ASSERT_EQ(reloaded.sources().size(), 2u);
    EXPECT_FALSE(reloaded.sources()[1].enabled);
    ASSERT_EQ(reloaded.renderNodes().size(), 2u);
    EXPECT_FALSE(reloaded.renderNodes()[1].visible);
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        reloadedSourceAMesh.getComponent<metallic::scene::TransformComponent>().localMatrix,
        reloadedSourceAMesh.getComponent<metallic::scene::TransformComponent>().authoredLocalMatrix));
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        reloadedSourceBMesh.getComponent<metallic::scene::TransformComponent>().localMatrix,
        sourceBMeshOverride));

    float4x4 unsavedSourceAMesh =
        reloadedSourceAMesh.getComponent<metallic::scene::TransformComponent>().localMatrix;
    unsavedSourceAMesh.a23 += 3.0f;
    ASSERT_TRUE(reloaded.setObjectLocalMatrix(
        reloadedSourceAMesh.entity(),
        unsavedSourceAMesh));
    ASSERT_TRUE(reloaded.dirty());
    const uint64_t preservedLifetime = reloaded.sceneGraph().lifetimeRevision();
    const metallic::scene::SceneEntity preservedSourceBEntity =
        reloadedSourceBMesh.entity();
    const std::filesystem::path invalidDocumentPath =
        directory / "invalid_world.metallic_scene.json";
    nlohmann::json invalidManifest = saved;
    invalidManifest["sources"][1]["path"] = "missing.gltf";
    writeTextFile(invalidDocumentPath, invalidManifest.dump(2));
    EXPECT_FALSE(reloaded.load(invalidDocumentPath));
    EXPECT_TRUE(reloaded.valid());
    EXPECT_TRUE(reloaded.dirty());
    EXPECT_FALSE(reloaded.documentWarning().empty());
    EXPECT_EQ(reloaded.sceneGraph().lifetimeRevision(), preservedLifetime);
    EXPECT_EQ(
        reloaded.objectForSourceNode("source-b", 1).entity(),
        preservedSourceBEntity);
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        reloaded.objectForSourceNode("source-a", 1)
            .getComponent<metallic::scene::TransformComponent>().localMatrix,
        unsavedSourceAMesh));
}

void testScenePickerBvh(const std::filesystem::path& directory)
{
    const std::filesystem::path scenePath = writeFullScene(directory);
    nlohmann::json gltf;
    {
        std::ifstream stream(scenePath, std::ios::binary);
        stream >> gltf;
    }
    gltf["nodes"].push_back({
        {"name", "Far Mesh Node"},
        {"translation", {4.0f, 0.0f, -5.0f}},
        {"mesh", 0},
    });
    gltf["nodes"][0]["children"].push_back(5);
    writeTextFile(scenePath, gltf.dump(2));

    metallic::scene::Scene scene;
    ASSERT_TRUE(scene.load(scenePath)) << scene.lastLoadResult().error;
    metallic::scene::ScenePicker picker;
    metallic::scene::ScenePickResult hit = picker.pick(
        scene,
        metallic::scene::ScenePickRay{
            .origin = float3(5.75f, 2.25f, 10.0f),
            .direction = float3(0.0f, 0.0f, -1.0f),
        });
    ASSERT_TRUE(hit.hit());
    EXPECT_EQ(hit.nodeIndex, 1);
    EXPECT_EQ(hit.object, scene.objectForNode(1).entity());
    EXPECT_EQ(hit.renderPrimitiveIndex, 0);
    EXPECT_EQ(hit.triangleIndex, 0u);
    EXPECT_TRUE(nearlyEqual(hit.distance, 7.0f));

    const metallic::scene::ScenePickResult farHit = picker.pick(
        scene,
        metallic::scene::ScenePickRay{
            .origin = float3(5.75f, 2.25f, 10.0f),
            .direction = float3(0.0f, 0.0f, -1.0f),
            .minimumDistance = 8.0f,
        });
    ASSERT_TRUE(farHit.hit());
    EXPECT_EQ(farHit.nodeIndex, 5);
    EXPECT_EQ(farHit.object, scene.objectForNode(5).entity());
    EXPECT_TRUE(nearlyEqual(farHit.distance, 12.0f));

    EXPECT_FALSE(picker.pick(
        scene,
        metallic::scene::ScenePickRay{
            .origin = float3(5.75f, 2.25f, 10.0f),
            .direction = float3(0.0f, 0.0f, -1.0f),
            .maximumDistance = 6.0f,
        }).hit());

    float4x4 movedRoot = scene.nodes()[0].localMatrix;
    movedRoot.a03 += 10.0f;
    ASSERT_TRUE(scene.setNodeLocalMatrix(0, movedRoot));
    EXPECT_FALSE(picker.pick(
        scene,
        metallic::scene::ScenePickRay{
            .origin = float3(5.75f, 2.25f, 10.0f),
            .direction = float3(0.0f, 0.0f, -1.0f),
        }).hit());
    hit = picker.pick(
        scene,
        metallic::scene::ScenePickRay{
            .origin = float3(15.75f, 2.25f, 10.0f),
            .direction = float3(0.0f, 0.0f, -1.0f),
        });
    ASSERT_TRUE(hit.hit());
    EXPECT_EQ(hit.nodeIndex, 1);

    metallic::scene::Scene otherScene;
    ASSERT_TRUE(otherScene.load(scene.filename())) << otherScene.lastLoadResult().error;
    float4x4 otherRoot = otherScene.nodes()[0].localMatrix;
    otherRoot.a03 -= 10.0f;
    ASSERT_TRUE(otherScene.setNodeLocalMatrix(0, otherRoot));
    EXPECT_EQ(otherScene.transformRevision(), scene.transformRevision());
    EXPECT_NE(
        otherScene.sceneGraph().lifetimeRevision(),
        scene.sceneGraph().lifetimeRevision());
    hit = picker.pick(
        otherScene,
        metallic::scene::ScenePickRay{
            .origin = float3(-4.25f, 2.25f, 10.0f),
            .direction = float3(0.0f, 0.0f, -1.0f),
        });
    ASSERT_TRUE(hit.hit());
    EXPECT_EQ(hit.nodeIndex, 1);
}


} // namespace scene_editing_env_tests
} // namespace

TEST(SceneEditing, MutableTransforms)
{
    using namespace metallic::scene_tests_detail;
    scene_editing_env_tests::testMutableSceneTransforms(prepareOutputDirectory());
}

TEST(SceneEditing, GeometryTransformRevision)
{
    using namespace metallic::scene_tests_detail;
    scene_editing_env_tests::testGeometryTransformRevision(prepareOutputDirectory());
}

TEST(SceneEditing, GeometryTransformRevisionWithLightAndCameraAncestors)
{
    using namespace metallic::scene_tests_detail;
    scene_editing_env_tests::testGeometryTransformRevisionWithLightAndCameraAncestors(prepareOutputDirectory());
}

TEST(SceneEditing, MutableVisibility)
{
    using namespace metallic::scene_tests_detail;
    scene_editing_env_tests::testMutableSceneVisibility(prepareOutputDirectory());
}

TEST(SceneEditing, DocumentRoundTrip)
{
    using namespace metallic::scene_tests_detail;
    scene_editing_env_tests::testSceneDocumentRoundTrip(prepareOutputDirectory());
}

TEST(SceneEditing, DocumentSaveConflictsAndCopies)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    namespace fs = std::filesystem;
    const auto directory = prepareOutputDirectory() / "scene_save_conflicts";
    fs::create_directories(directory);
    const auto source = writeMaterialFeatureScene(directory);
    const auto file = SceneDocument::sidecarPathForSource(source);
    const auto copy = directory / "copies" / "edited.metallic_scene.json";
    fs::remove(file);
    fs::remove(copy);
    std::string message;
    SceneDocument a, b;
    ASSERT_TRUE(a.load(source));
    ASSERT_TRUE(b.load(source));
    ASSERT_TRUE(a.save(message)) << message;
    EXPECT_FALSE(b.save(message)) << "A sidecar appeared after B opened the source";
    ASSERT_TRUE(b.hasSaveConflict());
    EXPECT_TRUE(b.saveConflictDescription().contains("created"));
    ASSERT_TRUE(b.load(file));
    EXPECT_FALSE(b.hasSaveConflict());

    // An unchanged save must not replace the file even on fast filesystems.
    fs::last_write_time(file, fs::last_write_time(file) - std::chrono::seconds(10));
    const auto before = fs::last_write_time(file);
    ASSERT_TRUE(a.save(message)) << message;
    EXPECT_EQ(fs::last_write_time(file), before);

    auto fromA = a.materials()[1];
    auto fromB = b.materials()[1];
    fromA.roughnessFactor = 0.811f;
    fromB.metallicFactor = 0.567f;
    ASSERT_TRUE(a.setMaterialProperties(1, fromA));
    const auto version = b.savedDocumentText();
    const auto revision = b.editRevision();
    ASSERT_TRUE(b.setMaterialProperties(1, fromB));
    EXPECT_GT(b.editRevision(), revision);
    const auto firstEdit = b.editRevision();
    fromB.metallicFactor = 0.568f;
    ASSERT_TRUE(b.setMaterialProperties(1, fromB));
    EXPECT_GT(b.editRevision(), firstEdit);
    fromB.metallicFactor = 0.567f;
    ASSERT_TRUE(b.setMaterialProperties(1, fromB));
    std::string draft;
    ASSERT_TRUE(b.serializeDocument(copy, draft, message)) << message;
    EXPECT_FALSE(draft.empty());
    EXPECT_FALSE(fs::exists(copy));
    EXPECT_TRUE(b.dirty());
    EXPECT_EQ(b.savedDocumentText(), version);
    EXPECT_EQ(fs::last_write_time(file), before);
    ASSERT_TRUE(a.save(message)) << message;
    ASSERT_FALSE(b.save(message));
    ASSERT_TRUE(b.hasSaveConflict());
    EXPECT_TRUE(b.dirty());
    EXPECT_FLOAT_EQ(b.materials()[1].metallicFactor, 0.567f);
    SceneDocument disk;
    ASSERT_TRUE(disk.load(source));
    EXPECT_FLOAT_EQ(disk.materials()[1].roughnessFactor, 0.811f);
    ASSERT_TRUE(b.saveCopy(copy, message)) << message;
    EXPECT_FALSE(b.saveCopy(copy, message)) << "Copies never replace another document";
    EXPECT_TRUE(b.dirty());
    EXPECT_EQ(b.documentPath(), file);
    SceneDocument other;
    ASSERT_TRUE(other.load(copy)) << other.documentWarning();
    EXPECT_FLOAT_EQ(other.materials()[1].metallicFactor, 0.567f);
    EXPECT_TRUE(fs::equivalent(other.sourcePath(), source));

    // The confirmation from B cannot apply to newer changes by A, even with
    // equal length and a restored timestamp.
    const auto stamp = fs::last_write_time(file);
    const auto length = fs::file_size(file);
    fromA.roughnessFactor = 0.812f;
    ASSERT_TRUE(a.setMaterialProperties(1, fromA));
    ASSERT_TRUE(a.save(message)) << message;
    ASSERT_EQ(fs::file_size(file), length);
    fs::last_write_time(file, stamp);
    ASSERT_FALSE(b.save(message, SceneDocument::SaveMode::ReplaceConflictingVersion));
    ASSERT_TRUE(b.hasSaveConflict());
    EXPECT_TRUE(b.saveConflictDescription().contains("roughnessFactor = 0.812")) << b.saveConflictDescription();
    EXPECT_TRUE(b.dirty());
    ASSERT_TRUE(disk.load(source));
    EXPECT_FLOAT_EQ(disk.materials()[1].roughnessFactor, 0.812f);
    ASSERT_TRUE(b.save(message, SceneDocument::SaveMode::ReplaceConflictingVersion)) << message;
    EXPECT_FALSE(b.dirty());
    EXPECT_FALSE(b.hasSaveConflict());
    ASSERT_TRUE(disk.load(source));
    EXPECT_FLOAT_EQ(disk.materials()[1].metallicFactor, 0.567f);

    fs::remove(file);
    EXPECT_FALSE(b.save(message));
    ASSERT_TRUE(b.hasSaveConflict());
    EXPECT_TRUE(b.saveConflictDescription().contains("deleted"));
    EXPECT_FALSE(b.saveCopy(file, message)) << "A copy must not recreate the deleted original";
    b.cancelSaveConflict();
    EXPECT_FALSE(b.save(message, SceneDocument::SaveMode::ReplaceConflictingVersion));
    EXPECT_FALSE(fs::exists(file));

    // An external writer may still be halfway through a document. A failed
    // reload must keep both the local edit and the conflict available.
    std::ofstream(file, std::ios::binary) << "{";
    fromB.metallicFactor = 0.456f;
    ASSERT_TRUE(b.setMaterialProperties(1, fromB));
    ASSERT_FALSE(b.save(message));
    ASSERT_TRUE(b.hasSaveConflict());
    EXPECT_TRUE(b.saveConflictDescription().contains("not valid JSON"));
    EXPECT_FALSE(b.revert(message));
    EXPECT_TRUE(b.hasSaveConflict());
    EXPECT_TRUE(b.dirty());
    EXPECT_FLOAT_EQ(b.materials()[1].metallicFactor, 0.456f);
    EXPECT_EQ(fs::file_size(file), 1u);
}

TEST(SceneEditing, ConcurrentSceneSavesKeepOneCompleteRevision)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    namespace fs = std::filesystem;
    const auto directory = prepareOutputDirectory() / "scene_concurrent_saves";
    fs::create_directories(directory);
    const auto source = writeMaterialFeatureScene(directory);
    const auto file = SceneDocument::sidecarPathForSource(source);
    fs::remove(file);
    SceneDocument a, b;
    std::string messageA, messageB;
    ASSERT_TRUE(a.load(source));
    ASSERT_TRUE(a.save(messageA)) << messageA;
    ASSERT_TRUE(b.load(source));
    auto material = a.materials()[1];
    material.roughnessFactor = 0.234f;
    ASSERT_TRUE(a.setMaterialProperties(1, material));
    material.roughnessFactor = 0.789f;
    ASSERT_TRUE(b.setMaterialProperties(1, material));

    std::barrier start(2);
    bool savedA = false;
    std::jthread writer([&] {
        start.arrive_and_wait();
        savedA = a.save(messageA);
    });
    start.arrive_and_wait();
    const bool savedB = b.save(messageB);
    writer.join();
    ASSERT_NE(savedA, savedB) << messageA << " / " << messageB;
    auto& loser = savedA ? b : a;
    EXPECT_TRUE(loser.dirty());
    // A simultaneous attempt may have found the short-lived write lock busy.
    // Retrying must now report a version conflict, never overwrite the winner.
    EXPECT_FALSE(loser.save(messageA));
    EXPECT_TRUE(loser.hasSaveConflict());
    SceneDocument reopened;
    ASSERT_TRUE(reopened.load(file)) << reopened.documentWarning();
    EXPECT_EQ(reopened.savedDocumentText(), (savedA ? a : b).savedDocumentText());
    EXPECT_FLOAT_EQ(reopened.materials()[1].roughnessFactor, savedA ? 0.234f : 0.789f);
    for (const auto& entry : fs::directory_iterator(directory)) {
        EXPECT_NE(entry.path().extension(), ".tmp");
    }
}

TEST(SceneEditing, Utf8DocumentAndAssetsRoundTrip)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    namespace fs = std::filesystem;
    const auto directory = prepareOutputDirectory() / u8"中文场景_🌳";
    fs::create_directories(directory);
    const auto source = directory / u8"着色球_🌕.gltf";
    fs::copy_file(writeFullScene(directory), source, fs::copy_options::overwrite_existing);
    const auto file = directory / u8"着色球_🌕.metallic_scene.json";
    fs::remove(file);
    const auto env = directory / u8"摄影棚_🌅.hdr";
    writeTextFile(env, "environment path fixture");
    SceneDocument original;
    ASSERT_TRUE(original.load(source)) << original.lastLoadResult().error;
    EXPECT_EQ(original.documentPath(), file);
    ASSERT_TRUE(original.setEnvironment(EnvironmentSettings{.enabled = true, .path = env}));
    std::string message;
    ASSERT_TRUE(original.save(message)) << message;
    const auto json = nlohmann::json::parse(*original.savedDocumentText());
    EXPECT_EQ(json["source"], "着色球_🌕.gltf");
    EXPECT_EQ(json["world"]["environment"]["path"], "摄影棚_🌅.hdr");
    SceneDocument reopened;
    ASSERT_TRUE(reopened.load(file)) << reopened.documentWarning();
    EXPECT_TRUE(fs::equivalent(reopened.sourcePath(), source));
    EXPECT_TRUE(fs::equivalent(reopened.environment().path, env));
    const auto copy = directory / u8"副本" / u8"场景.METALLIC_SCENE.JSON";
    fs::remove(copy);
    ASSERT_TRUE(original.saveCopy(copy, message)) << message;
    ASSERT_TRUE(reopened.load(copy)) << reopened.documentWarning();
    EXPECT_TRUE(fs::equivalent(reopened.sourcePath(), source));
    EXPECT_TRUE(fs::equivalent(reopened.environment().path, env));
}

TEST(SceneEditing, DecalDocumentRoundTrip)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "decal_document";
    std::filesystem::create_directories(directory);
    const auto source = writeFullScene(directory);
    const auto sidecar = SceneDocument::sidecarPathForSource(source);
    std::filesystem::remove(sidecar);
    SceneDocument document;
    ASSERT_TRUE(document.load(source));
    const auto color = directory / "Decal.png";
    writeRgbTestImage(color, {128, 32, 0});
    const auto initialTextures = document.textures().size();
    RenderDecal decal{.id = 14, .priority = -2, .baseColor = {0.5f, 0.2f, 0.1f, 0.75f},
        .roughness = 0.3f, .roughnessOpacity = 0.4f, .receiverMask = 3};
    decal.worldFromDecal.a03 = 2.0f;
    ASSERT_FALSE(document.setDecal(decal, color, directory / "missing.png"));
    EXPECT_TRUE(document.decals().empty());
    EXPECT_EQ(document.textures().size(), initialTextures);
    ASSERT_TRUE(document.setDecal(decal, color, color));
    ASSERT_TRUE(document.dirty());
    EXPECT_EQ(document.textures().size(), initialTextures + 1);
    EXPECT_TRUE(document.setLighting(document.lighting()));
    const auto identity = document.resourceIdentity();
    const auto revision = document.decalRevision();
    decal.worldFromDecal.a03 = 4.0f;
    ASSERT_TRUE(document.setDecal(decal, color, color));
    EXPECT_EQ(document.resourceIdentity(), identity);
    EXPECT_GT(document.decalRevision(), revision);
    auto receiver = document.materials().front();
    receiver.decalReceiverMask = 0x80000002u;
    ASSERT_TRUE(document.setMaterialProperties(0, receiver));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    std::ifstream stream(sidecar);
    const auto saved = nlohmann::json::parse(stream);
    stream.close();
    EXPECT_EQ(saved["world"]["decals"][0]["baseColorTexture"], "Decal.png");
    SceneDocument loaded;
    ASSERT_TRUE(loaded.load(sidecar)) << loaded.documentWarning();
    ASSERT_EQ(loaded.decals().size(), 1);
    EXPECT_EQ(loaded.materials().front().decalReceiverMask, 0x80000002u);
    const auto& restored = loaded.decals().front();
    EXPECT_EQ(restored.baseColorTexture, restored.roughnessTexture);
    EXPECT_EQ(restored.baseColorTexture, initialTextures);
    EXPECT_EQ(restored.id, 14u);
    EXPECT_EQ(restored.priority, -2);
    EXPECT_EQ(restored.receiverMask, 3u);
    EXPECT_FLOAT_EQ(restored.worldFromDecal.a03, 4.0f);
    EXPECT_FLOAT_EQ(restored.baseColor.w, 0.75f);
    EXPECT_FLOAT_EQ(restored.roughness, 0.3f);
    EXPECT_FLOAT_EQ(restored.roughnessOpacity, 0.4f);
    // Each editor picker replaces just its own slot, retaining the other logical texture.
    const auto roughnessFile = directory / "DecalRoughness.png";
    writeRgbTestImage(roughnessFile, {64, 0, 0});
    ASSERT_TRUE(loaded.setDecal(restored, {}, roughnessFile));
    EXPECT_EQ(loaded.decals().front().baseColorTexture, initialTextures);
    EXPECT_EQ(loaded.decals().front().roughnessTexture, initialTextures + 1);
    const auto boundRevision = loaded.decalRevision();
    EXPECT_FALSE(loaded.setDecal(loaded.decals().front(), directory / "missing.png"));
    EXPECT_EQ(loaded.decalRevision(), boundRevision);
    EXPECT_EQ(loaded.decals().front().baseColorTexture, initialTextures);
    auto rejected = saved;
    rejected["world"]["decals"].push_back(saved["world"]["decals"][0]);
    writeTextFile(sidecar, rejected.dump());
    EXPECT_FALSE(loaded.load(sidecar));
    EXPECT_EQ(loaded.decals().size(), 1);
    decal.worldFromDecal.a00 = 0.0f;
    EXPECT_FALSE(loaded.setDecal(decal));
    ASSERT_TRUE(loaded.removeDecal(14));
    // The failed load above did not adopt the invalid file as a save baseline.
    ASSERT_FALSE(loaded.save(message));
    ASSERT_TRUE(loaded.hasSaveConflict());
    EXPECT_TRUE(loaded.dirty());
    EXPECT_EQ(nlohmann::json::parse(std::ifstream(sidecar)), rejected);
    ASSERT_TRUE(loaded.save(message, SceneDocument::SaveMode::ReplaceConflictingVersion)) << message;
    ASSERT_TRUE(loaded.load(sidecar));
    EXPECT_TRUE(loaded.decals().empty());
}

TEST(SceneEditing, DecalSceneGraphParentRoundTrip)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "decal_scene_graph";
    std::filesystem::create_directories(directory);
    writeFullScene(directory);
    const auto manifest = directory / "world.metallic_scene.json";
    writeTextFile(manifest, R"json({
        "version": 4,
        "sources": [
            {"id": "other", "path": "scene.gltf"},
            {"id": "view", "path": "scene.gltf"}
        ],
        "world": {"decals": [
            {"id": 1, "name": "Floor Medallion", "sceneGraphParent": {"sourceId": "view", "nodeIndex": 2}},
            {"id": 2},
            {"id": 3, "name": "Wall Emblem", "sceneGraphParent": {"sourceId": "view", "nodeIndex": 99}}
        ]}
    })json");

    SceneDocument document;
    ASSERT_TRUE(document.load(manifest)) << document.documentWarning();
    ASSERT_EQ(document.decals().size(), 3u);
    const auto view = document.objectForSourceNode("view", 2);
    ASSERT_TRUE(view && view.hasComponent<CameraComponent>());
    EXPECT_EQ(document.decalSceneGraphParent(1), view.entity());
    EXPECT_EQ(document.decalName(1), "Floor Medallion");
    EXPECT_EQ(document.decalSceneGraphParent(2), kNullSceneEntity);
    EXPECT_TRUE(document.decalName(2).empty());
    EXPECT_EQ(document.decalSceneGraphParent(3), kNullSceneEntity);
    EXPECT_EQ(document.decalName(3), "Wall Emblem");
    EXPECT_NE(document.documentWarning().find("Scene Graph parent is unavailable for decal 3"), std::string::npos);

    auto cameraTransform = view.getComponent<TransformComponent>().localMatrix;
    cameraTransform.a03 += 10.0f;
    ASSERT_TRUE(document.setObjectLocalMatrix(view.entity(), cameraTransform));
    EXPECT_TRUE(matrixNearlyEqual(document.decals()[0].worldFromDecal, float4x4::Identity()));
    RenderDecal moved = document.decals()[0];
    moved.worldFromDecal.a03 = 2.0f;
    ASSERT_TRUE(document.setDecal(moved));
    EXPECT_EQ(document.decalSceneGraphParent(1), view.entity());

    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(manifest)) << document.documentWarning();
    ASSERT_EQ(document.decals().size(), 3u);
    EXPECT_EQ(document.decalSceneGraphParent(1), document.objectForSourceNode("view", 2).entity());
    EXPECT_EQ(document.decalName(1), "Floor Medallion");
    EXPECT_FLOAT_EQ(document.decals()[0].worldFromDecal.a03, 2.0f);
    EXPECT_NE(document.documentWarning().find("Scene Graph parent is unavailable for decal 3"), std::string::npos);

    ASSERT_TRUE(document.removeDecal(1));
    ASSERT_TRUE(document.setDecal(moved));
    EXPECT_EQ(document.decalSceneGraphParent(1), kNullSceneEntity);
    EXPECT_TRUE(document.decalName(1).empty());
}

TEST(SceneEditing, WorldItemSceneGraphParentRoundTrip)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "world_item_scene_graph";
    std::filesystem::create_directories(directory);
    writeFullScene(directory);
    const auto manifest = directory / "world.metallic_scene.json";
    writeTextFile(manifest, R"json({
        "version": 4,
        "sources": [
            {"id": "other", "path": "scene.gltf"},
            {"id": "view", "path": "scene.gltf"}
        ],
        "world": {
            "environment": {"volumetricFog": {"localVolumes": [
                {"name": "Fog bank", "sceneGraphParent": {"sourceId": "view", "nodeIndex": 2}},
                {}
            ]}},
            "lighting": {
                "lights": [{"type": "point", "name": "Amber lamp", "sceneGraphParent": {"sourceId": "view", "nodeIndex": 2}}],
                "rectLights": [
                    {"name": "Warm wash", "sceneGraphParent": {"sourceId": "view", "nodeIndex": 2}},
                    {"name": "Missing group", "sceneGraphParent": {"sourceId": "view", "nodeIndex": 99}}
                ]
            }
        }
    })json");

    SceneDocument document;
    ASSERT_TRUE(document.load(manifest)) << document.documentWarning();
    const auto view = document.objectForSourceNode("view", 2);
    ASSERT_TRUE(view && view.hasComponent<CameraComponent>());
    const auto& volumes = document.worldEnvironment().volumetricFog.localVolumes;
    const auto& lighting = document.lighting();
    ASSERT_EQ(volumes.size(), 2u);
    ASSERT_EQ(lighting.lights.size(), 3u);
    ASSERT_EQ(lighting.rectLights.size(), 2u);
    ASSERT_FALSE(lighting.lights[0].imported);
    ASSERT_TRUE(lighting.lights[1].imported);
    const WorldItemId fogItem{WorldItemType::LocalFogVolume, volumes[0].stableId};
    const WorldItemId ungroupedFog{WorldItemType::LocalFogVolume, volumes[1].stableId};
    const WorldItemId pointItem{WorldItemType::PunctualLight, lighting.lights[0].stableId};
    const WorldItemId rectItem{WorldItemType::RectLight, lighting.rectLights[0].stableId};
    const WorldItemId missingGroup{WorldItemType::RectLight, lighting.rectLights[1].stableId};
    EXPECT_NE(fogItem.id, 0u);
    EXPECT_NE(ungroupedFog.id, fogItem.id);
    EXPECT_NE(rectItem.id, 0u);
    EXPECT_NE(missingGroup.id, rectItem.id);
    EXPECT_EQ(document.worldItemName(fogItem), "Fog bank");
    EXPECT_EQ(document.worldItemName(pointItem), "Amber lamp");
    EXPECT_EQ(document.worldItemName(rectItem), "Warm wash");
    for (const auto item : {fogItem, pointItem, rectItem}) {
        EXPECT_EQ(document.worldItemSceneGraphParent(item), view.entity());
    }
    EXPECT_EQ(document.worldItemSceneGraphParent(ungroupedFog), kNullSceneEntity);
    EXPECT_EQ(document.worldItemSceneGraphParent(missingGroup), kNullSceneEntity);
    EXPECT_EQ(document.worldItemSceneGraphParent({WorldItemType::PunctualLight, lighting.lights[1].stableId}), kNullSceneEntity);
    EXPECT_NE(document.documentWarning().find("Scene Graph parent is unavailable for rect light"), std::string::npos);

    auto cameraTransform = view.getComponent<TransformComponent>().localMatrix;
    cameraTransform.a03 += 10.0f;
    ASSERT_TRUE(document.setObjectLocalMatrix(view.entity(), cameraTransform));
    EXPECT_FLOAT_EQ(volumes[0].centerMeters[0], 0.0f);
    EXPECT_FLOAT_EQ(lighting.lights[0].position.x, 0.0f);
    EXPECT_FLOAT_EQ(lighting.rectLights[0].position.x, 0.0f);

    auto world = document.worldEnvironment();
    auto& editedVolumes = world.volumetricFog.localVolumes;
    std::swap(editedVolumes[0], editedVolumes[1]);
    ASSERT_TRUE(document.setWorldEnvironment(world));
    EXPECT_EQ(volumes[0].stableId, ungroupedFog.id);
    EXPECT_EQ(volumes[1].stableId, fogItem.id);
    editedVolumes[1].centerMeters[0] = 3.0f;
    const auto duplicateFog = editedVolumes[1];
    editedVolumes.push_back(duplicateFog);
    ASSERT_TRUE(document.setWorldEnvironment(world));
    EXPECT_NE(volumes[2].stableId, fogItem.id);
    EXPECT_EQ(document.worldItemSceneGraphParent({WorldItemType::LocalFogVolume, volumes[2].stableId}), kNullSceneEntity);

    auto editedLighting = document.lighting();
    editedLighting.lights[0].position.x = 4.0f;
    std::swap(editedLighting.rectLights[0], editedLighting.rectLights[1]);
    editedLighting.rectLights[1].position.x = 5.0f;
    ASSERT_TRUE(document.setLighting(editedLighting));
    EXPECT_EQ(document.lighting().lights[0].stableId, pointItem.id);
    EXPECT_EQ(document.lighting().rectLights[1].stableId, rectItem.id);

    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(manifest)) << document.documentWarning();
    const auto parent = document.objectForSourceNode("view", 2).entity();
    const auto& reloadedVolumes = document.worldEnvironment().volumetricFog.localVolumes;
    const auto& reloadedLighting = document.lighting();
    ASSERT_EQ(reloadedVolumes.size(), 3u);
    ASSERT_EQ(reloadedLighting.lights.size(), 3u);
    ASSERT_EQ(reloadedLighting.rectLights.size(), 2u);
    const WorldItemId reloadedFog{WorldItemType::LocalFogVolume, reloadedVolumes[1].stableId};
    EXPECT_EQ(document.worldItemName(reloadedFog), "Fog bank");
    EXPECT_EQ(document.worldItemSceneGraphParent(reloadedFog), parent);
    EXPECT_EQ(document.worldItemSceneGraphParent({WorldItemType::PunctualLight, reloadedLighting.lights[0].stableId}), parent);
    EXPECT_EQ(document.worldItemSceneGraphParent({WorldItemType::RectLight, reloadedLighting.rectLights[1].stableId}), parent);
    EXPECT_FLOAT_EQ(reloadedVolumes[1].centerMeters[0], 3.0f);
    EXPECT_FLOAT_EQ(reloadedLighting.lights[0].position.x, 4.0f);
    EXPECT_FLOAT_EQ(reloadedLighting.rectLights[1].position.x, 5.0f);

    auto withoutGroupedFog = document.worldEnvironment();
    auto& remaining = withoutGroupedFog.volumetricFog.localVolumes;
    const auto deleted = remaining[1];
    remaining.erase(remaining.begin() + 1);
    ASSERT_TRUE(document.setWorldEnvironment(withoutGroupedFog));
    remaining.push_back(deleted);
    ASSERT_TRUE(document.setWorldEnvironment(withoutGroupedFog));
    EXPECT_TRUE(document.worldItemName(reloadedFog).empty());
    EXPECT_EQ(document.worldItemSceneGraphParent(reloadedFog), kNullSceneEntity);
}

TEST(SceneEditing, EnvironmentColorSpaceDeclarationRoundTrip)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "environment_color_declaration";
    std::filesystem::create_directories(directory);
    const auto source = writeFullScene(directory);
    const auto sidecar = SceneDocument::sidecarPathForSource(source);
    std::filesystem::remove(sidecar);
    SceneDocument document;
    ASSERT_TRUE(document.load(source)) << document.lastLoadResult().error;
    const EnvironmentSettings legacy{.enabled = true, .path = directory / "Legacy.png"};
    ASSERT_TRUE(document.setEnvironment(legacy));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    nlohmann::json saved;
    {
        std::ifstream stream(sidecar);
        stream >> saved;
    }
    EXPECT_FALSE(saved["world"]["environment"].contains("colorSpace"));
    SceneDocument reloaded;
    ASSERT_TRUE(reloaded.load(source)) << reloaded.lastLoadResult().error;
    EXPECT_FALSE(reloaded.environment().hasExplicitSourceColorSpace());
    auto explicitLinear = reloaded.environment();
    explicitLinear.sourceColorSpaceExplicit = true;
    ASSERT_TRUE(reloaded.setEnvironment(explicitLinear));
    ASSERT_TRUE(reloaded.save(message)) << message;
    {
        std::ifstream stream(sidecar);
        stream >> saved;
    }
    EXPECT_EQ(saved["world"]["environment"].value("colorSpace", std::string{}), "lin_rec709");
    SceneDocument tagged;
    ASSERT_TRUE(tagged.load(source)) << tagged.lastLoadResult().error;
    EXPECT_TRUE(tagged.environment().sourceColorSpaceExplicit);
    EXPECT_EQ(tagged.environment().sourceColorSpace, metallic::render::kLinearRec709);
}

TEST(SceneEditing, MaterialProperties)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "editable_material_properties";
    std::filesystem::create_directories(directory);
    Scene scene;
    ASSERT_TRUE(scene.load(writeMaterialFeatureScene(directory))) << scene.lastLoadResult().error;
    ASSERT_GE(scene.materials().size(), 2u);
    const RenderMaterial original = scene.materials()[1];
    ASSERT_TRUE(validMaterialProperties(original));
    const uint64_t revision = scene.contentRevision();
    const uint64_t materialRevision = scene.materialRevision();
    const uint64_t geometryRevision = scene.geometryTransformRevision();
    const uint64_t resourceIdentity = scene.resourceIdentity();
    EXPECT_FALSE(scene.setMaterialProperties(-1, original));
    EXPECT_FALSE(scene.setMaterialProperties(static_cast<int32_t>(scene.materials().size()), original));
    EXPECT_FALSE(scene.setMaterialProperties(1, original));

    RenderMaterial changed = original;
    changed.baseColorFactor = float4(0.4f, 0.6f, 0.8f, 0.3f);
    changed.metallicFactor = 0.8f;
    changed.roughnessFactor = 0.2f;
    changed.emissiveFactor = float3(2.0f, 4.0f, 6.0f);
    changed.normalTextureScale = -0.2f;
    changed.displacementMagnitude = -0.6f;
    changed.displacementCenter = 0.3f;
    changed.occlusionTextureStrength = 0.3f;
    changed.transmissionFactor = 0.4f;
    changed.ior = 1.7f;
    changed.thicknessFactor = 0.6f;
    changed.attenuationDistance = 12.0f;
    changed.attenuationColor = float3(0.2f, 0.4f, 0.6f);
    changed.diffuseTransmissionFactor = 0.7f;
    changed.diffuseTransmissionColor = float3(0.8f, 0.6f, 0.4f);
    changed.alphaMode = "BLEND";
    changed.alphaCutoff = 0.2f;
    changed.doubleSided = !original.doubleSided;
    changed.name = "Ignored rename";
    changed.baseColorTexture = {};
    changed.normalTexture = {};
    changed.rtxcrHair = !original.rtxcrHair;
    changed.rtxcrHairMelanin = 0.123f;
    ASSERT_TRUE(scene.setMaterialProperties(1, changed));
    EXPECT_TRUE(materialPropertiesEqual(scene.materials()[1], changed));
    EXPECT_EQ(scene.materials()[1].name, original.name);
    EXPECT_EQ(scene.materials()[1].baseColorTexture.textureIndex, original.baseColorTexture.textureIndex);
    EXPECT_EQ(scene.materials()[1].baseColorTexture.texCoord, original.baseColorTexture.texCoord);
    EXPECT_EQ(scene.materials()[1].baseColorTexture.uvTransform, original.baseColorTexture.uvTransform);
    EXPECT_EQ(scene.materials()[1].normalTexture.textureIndex, original.normalTexture.textureIndex);
    // M6 makes Fiber domain and parameters editable through the same scene
    // property transaction; texture identities and imported names remain fixed.
    EXPECT_EQ(scene.materials()[1].rtxcrHair, changed.rtxcrHair);
    EXPECT_EQ(scene.materials()[1].rtxcrHairMelanin, changed.rtxcrHairMelanin);
    EXPECT_EQ(scene.contentRevision(), revision + 1);
    EXPECT_EQ(scene.materialRevision(), materialRevision + 1);
    EXPECT_EQ(scene.geometryTransformRevision(), geometryRevision);
    EXPECT_EQ(scene.resourceIdentity(), resourceIdentity);
    EXPECT_FALSE(scene.setMaterialProperties(1, changed));
    EXPECT_EQ(scene.contentRevision(), revision + 1);
    const auto source = scene.materialSource(1);
    EXPECT_EQ(source.sourceId, "main");
    EXPECT_EQ(source.materialIndex, 1);
    EXPECT_EQ(scene.materialIndexForSource(source.sourceId, source.materialIndex), 1);
    EXPECT_EQ(scene.materialIndexForSource("unknown", 1), kInvalidSceneIndex);

    const auto reject = [&](const RenderMaterial& invalid) {
        EXPECT_FALSE(validMaterialProperties(invalid));
        EXPECT_FALSE(scene.setMaterialProperties(1, invalid));
        EXPECT_TRUE(materialPropertiesEqual(scene.materials()[1], changed));
        EXPECT_EQ(scene.materialRevision(), materialRevision + 1);
    };
    auto invalid = changed;
    invalid.roughnessFactor = std::numeric_limits<float>::quiet_NaN();
    reject(invalid);
    invalid = changed; invalid.metallicFactor = 1.01f; reject(invalid);
    invalid = changed; invalid.displacementMagnitude = std::numeric_limits<float>::infinity(); reject(invalid);
    invalid = changed; invalid.displacementCenter = -0.1f; reject(invalid);
    invalid = changed; invalid.emissiveFactor.x = -1.0f; reject(invalid);
    invalid = changed; invalid.ior = 0.9f; reject(invalid);
    invalid = changed; invalid.thicknessFactor = -1.0f; reject(invalid);
    invalid = changed; invalid.attenuationDistance = std::numeric_limits<float>::infinity(); reject(invalid);
    invalid = changed; invalid.alphaMode = "invalid"; reject(invalid);
    invalid = changed; invalid.baseColorFactor.w = -0.1f; reject(invalid);
    invalid = changed; invalid.diffuseTransmissionColor.y = 1.1f; reject(invalid);
}

TEST(SceneEditing, MaterialDocumentRoundTrip)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "material_document_round_trip";
    std::filesystem::create_directories(directory);
    const auto path = writeMaterialFeatureScene(directory);
    const auto sidecar = SceneDocument::sidecarPathForSource(path);
    std::filesystem::remove(sidecar);
    SceneDocument document;
    ASSERT_TRUE(document.load(path)) << document.lastLoadResult().error;
    const RenderMaterial imported = document.materials()[1];
    EXPECT_FALSE(document.setMaterialProperties(1, imported));
    EXPECT_FALSE(document.dirty());
    RenderMaterial changed = imported;
    changed.baseColorFactor = float4(0.15f, 0.25f, 0.35f, 0.45f);
    changed.metallicFactor = 0.35f;
    changed.roughnessFactor = 0.25f;
    changed.emissiveFactor = float3(2.0f, 4.0f, 8.0f);
    changed.normalTextureScale = 0.75f;
    changed.displacementMagnitude = 0.35f;
    changed.displacementCenter = 0.7f;
    changed.occlusionTextureStrength = 0.45f;
    changed.transmissionFactor = 0.35f;
    changed.ior = 1.8f;
    changed.thicknessFactor = 0.85f;
    changed.attenuationDistance = 15.0f;
    changed.attenuationColor = float3(0.6f, 0.5f, 0.4f);
    changed.diffuseTransmissionFactor = 0.55f;
    changed.diffuseTransmissionColor = float3(0.3f, 0.5f, 0.7f);
    changed.alphaMode = "MASK";
    changed.alphaCutoff = 0.65f;
    changed.doubleSided = !imported.doubleSided;
    ASSERT_TRUE(document.setMaterialProperties(1, changed));
    EXPECT_TRUE(document.dirty());
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    EXPECT_FALSE(document.dirty());
    nlohmann::json saved;
    { std::ifstream stream(sidecar); stream >> saved; }
    ASSERT_EQ(saved["materials"].size(), 1u);
    EXPECT_EQ(saved["materials"][0]["sourceId"], "main");
    EXPECT_EQ(saved["materials"][0]["materialIndex"], 1);
    EXPECT_EQ(saved["materials"][0]["sourceName"], imported.name);
    EXPECT_FALSE(saved["materials"][0]["properties"].contains("baseColorTexture"));

    SceneDocument loaded;
    ASSERT_TRUE(loaded.load(path)) << loaded.documentWarning();
    EXPECT_TRUE(materialPropertiesEqual(loaded.materials()[1], changed));
    EXPECT_EQ(loaded.materials()[1].baseColorTexture.uvTransform, imported.baseColorTexture.uvTransform);
    EXPECT_FALSE(loaded.dirty());
    EXPECT_FALSE(loaded.setMaterialProperties(1, changed));
    EXPECT_FALSE(loaded.dirty());
    RenderMaterial invalid = changed;
    invalid.transmissionFactor = -0.2f;
    EXPECT_FALSE(loaded.setMaterialProperties(1, invalid));
    EXPECT_FALSE(loaded.dirty());
    RenderMaterial unsaved = changed;
    unsaved.roughnessFactor = 0.99f;
    ASSERT_TRUE(loaded.setMaterialProperties(1, unsaved));
    ASSERT_TRUE(loaded.revert(message)) << message;
    EXPECT_FALSE(loaded.dirty());
    EXPECT_TRUE(materialPropertiesEqual(loaded.materials()[1], changed));
    ASSERT_TRUE(loaded.setMaterialProperties(1, imported));
    ASSERT_TRUE(loaded.save(message)) << message;
    { std::ifstream stream(sidecar); stream >> saved; }
    EXPECT_TRUE(saved["materials"].empty());
    ASSERT_TRUE(loaded.load(sidecar)) << loaded.documentWarning();
    EXPECT_TRUE(materialPropertiesEqual(loaded.materials()[1], imported));
}

TEST(SceneEditing, CompositeMaterialOverrides)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "composite_material_overrides";
    std::filesystem::create_directories(directory / "a");
    std::filesystem::create_directories(directory / "b");
    (void)writeFullScene(directory / "a");
    (void)writeFullScene(directory / "b");
    const auto path = directory / "world.metallic_scene.json";
    nlohmann::json manifest{{"version", 4}, {"sources", {
        {{"id", "a"}, {"path", "a/scene.gltf"}},
        {{"id", "b"}, {"path", "b/scene.gltf"}},
    }}};
    writeTextFile(path, manifest.dump(2));
    SceneDocument document;
    ASSERT_TRUE(document.load(path)) << document.documentWarning();
    const int32_t a = document.materialIndexForSource("a", 0);
    const int32_t b = document.materialIndexForSource("b", 0);
    ASSERT_GE(a, 0); ASSERT_GE(b, 0); ASSERT_NE(a, b);
    const RenderMaterial imported = document.materials()[static_cast<size_t>(b)];
    RenderMaterial changed = imported;
    changed.roughnessFactor = 0.123f;
    ASSERT_TRUE(document.setMaterialProperties(b, changed));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    { std::ifstream stream(path); stream >> manifest; }
    ASSERT_EQ(manifest["materials"].size(), 1u);
    EXPECT_EQ(manifest["materials"][0]["sourceId"], "b");
    EXPECT_EQ(manifest["materials"][0]["materialIndex"], 0);
    std::swap(manifest["sources"][0], manifest["sources"][1]);
    writeTextFile(path, manifest.dump(2));
    ASSERT_TRUE(document.load(path)) << document.documentWarning();
    EXPECT_EQ(document.materialIndexForSource("b", 0), 0);
    EXPECT_TRUE(materialPropertiesEqual(document.materials()[0], changed));
    EXPECT_TRUE(materialPropertiesEqual(document.materials()[static_cast<size_t>(document.materialIndexForSource("a", 0))], imported));
    EXPECT_FALSE(document.dirty());

    const auto originalOverride = manifest["materials"][0];
    for (const char* invalidCase : {"sourceId", "materialIndex", "sourceName", "properties"}) {
        manifest["materials"][0] = originalOverride;
        if (std::string_view(invalidCase) == "sourceId") { manifest["materials"][0][invalidCase] = "missing"; }
        else if (std::string_view(invalidCase) == "materialIndex") { manifest["materials"][0][invalidCase] = UINT64_MAX; }
        else if (std::string_view(invalidCase) == "sourceName") { manifest["materials"][0][invalidCase] = "renamed source"; }
        else { manifest["materials"][0][invalidCase]["roughnessFactor"] = -1.0f; }
        writeTextFile(path, manifest.dump(2));
        ASSERT_TRUE(document.load(path)) << document.documentWarning();
        EXPECT_FALSE(document.documentWarning().empty());
        EXPECT_TRUE(materialPropertiesEqual(document.materials()[0], imported));
        EXPECT_FALSE(document.dirty());
    }
}

TEST(Photometry, UnitsAndValidation)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    constexpr double pi = 3.14159265358979323846;
    EXPECT_DOUBLE_EQ(lightIntensitySI("directional", LightUnit::Lux, 120000.0), 120000.0);
    EXPECT_DOUBLE_EQ(lightIntensitySI("directional", LightUnit::EV100, 0.0), 2.5);
    EXPECT_DOUBLE_EQ(lightIntensitySI("point", LightUnit::EV100, -2.0), 0.25);
    EXPECT_NEAR(lightIntensitySI("point", LightUnit::Lumens, 4.0 * pi * 100.0), 100.0, 1e-10);
    for (const char* type : {"directional", "point", "spot"}) {
        for (LightUnit unit : {LightUnit::SI, LightUnit::Lux, LightUnit::Candela, LightUnit::Lumens, LightUnit::EV100}) {
            if (!validLightUnit(type, unit)) { continue; }
            double value = lightIntensityFromSI(type, unit, 100.0, 0.1, 0.5);
            EXPECT_NEAR(lightIntensitySI(type, unit, value, 0.1, 0.5), 100.0, 1e-10);
        }
    }
    EXPECT_LT(lightSolidAngle("spot", 0.1, 0.5), 2.0 * pi * (1.0 - std::cos(0.5)));
    LightProperties light{.type = "point", .intensity = -2.0, .intensityUnit = LightUnit::EV100};
    EXPECT_TRUE(validLightProperties(light));
    light.intensityUnit = LightUnit::Candela;
    EXPECT_FALSE(validLightProperties(light));
    light.intensity = 100.0;
    light.intensityUnit = LightUnit::Lux;
    EXPECT_FALSE(validLightProperties(light));
    light.intensityUnit = LightUnit::Candela;
    light.sourceRadius = -0.01;
    EXPECT_FALSE(validLightProperties(light));
    light.sourceRadius = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(validLightProperties(light));
    light.sourceRadius = 0.25;
    EXPECT_TRUE(validLightProperties(light));
    for (double invalid : {-1.0, 65505.0, std::numeric_limits<double>::quiet_NaN()}) {
        light.volumetricScatteringIntensity = invalid;
        EXPECT_FALSE(validLightProperties(light));
    }
    light.volumetricScatteringIntensity = 0.0;
    EXPECT_TRUE(validLightProperties(light));
    LightingSettings settings;
    settings.lights.emplace_back().properties.type = "directional";
    settings.lights[0].direction = float3(0.0f);
    EXPECT_FALSE(validLightingSettings(settings));
}

TEST(IESProfiles, ParsesTypeCAnglesAndPhotometricMultipliers)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "ies_type_c";
    std::filesystem::create_directories(directory);
    const auto path = directory / "directional.ies";
    writeTextFile(path, "\xef\xbb\xbf" "IES:LM-63-2019\r\n[TEST] Asymmetric fixture\r\nTILT=NONE\r\n"
        "1, -1, +2, 3, 3, 1, 2, 0, 0, 0\r\n0.5 1.1 10\r\n0 15.25 90\r\n0 140 360\r\n"
        "100 50 0\r\n100 80 30\r\n100 50 0\r\n");
    std::string reason;
    const auto profile = loadIESProfile(path, reason);
    ASSERT_NE(profile, nullptr) << reason;
    EXPECT_TRUE(reason.empty());
    EXPECT_EQ(profile->sourcePath, std::filesystem::absolute(path).lexically_normal());
    EXPECT_EQ(profile->verticalAngles, (std::vector{0.0f, 15.25f, 90.0f}));
    EXPECT_EQ(profile->horizontalAngles, (std::vector{0.0f, 140.0f, 360.0f}));
    EXPECT_EQ(profile->candela, (std::vector{1.0f, 0.5f, 0.0f, 1.0f, 0.8f, 0.3f, 1.0f, 0.5f, 0.0f}));
    EXPECT_FLOAT_EQ(profile->peakCandela, 100.0f);

    const auto legacyPath = directory / "bilateral.ies";
    writeTextFile(legacyPath, "IESNA91\nTILT=NONE\n1 1000 2 2 2 1 1 0 0 0\n0.5 0.8 10\n90 180\n90 270\n10 0\n20 0\n");
    const auto legacy = loadIESProfile(legacyPath, reason);
    ASSERT_NE(legacy, nullptr) << reason;
    EXPECT_EQ(legacy->verticalAngles, (std::vector{90.0f, 180.0f}));
    EXPECT_EQ(legacy->horizontalAngles, (std::vector{90.0f, 270.0f}));
    EXPECT_FLOAT_EQ(legacy->peakCandela, 16.0f);

    const auto nullPath = directory / "null.ies";
    writeTextFile(nullPath, "IESNA:LM-63-2002\nTILT=NONE\n1 -1 1 2 1 1 2 0 0 0\n1 1 0\n0 180\n0\n0 0\n");
    const auto nullProfile = loadIESProfile(nullPath, reason);
    ASSERT_NE(nullProfile, nullptr) << reason;
    EXPECT_FLOAT_EQ(nullProfile->peakCandela, 0.0f);
    EXPECT_EQ(nullProfile->candela, (std::vector{0.0f, 0.0f}));
}

TEST(IESProfiles, RejectsInvalidOrUnsupportedFiles)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "ies_invalid";
    std::filesystem::create_directories(directory);
    const auto path = directory / "invalid.ies";
    const std::string_view rejected[] = {
        "[TEST] Missing TILT\n",
        "TILT=INCLUDE\n",
        "TILT=NONE\n1 -1 1 2 1 2 2 0 0 0\n1 1 0\n0 180\n0\n100 0\n",
        "TILT=NONE\n1 -1 1 4294967295 4294967295 1 2 0 0 0\n1 1 0\n",
        "TILT=NONE\n1 -1 1 3 1 1 2 0 0 0\n1 1 0\n0 5 5\n0\n100 50 0\n",
        "TILT=NONE\n1 -1 1 2 2 1 2 0 0 0\n1 1 0\n0 90\n0 80\n100 0 100 0\n",
        "TILT=NONE\n1 -1 1 2 1 1 2 0 0 0\n1 1 0\n0 90\n0\n100\n",
        "TILT=NONE\n1 -1 1 2 1 1 2 0 0 0\n1 1 0\n0 90\n0\n100 -1\n",
        "TILT=NONE\n1 -1 1 2 1 1 2 0 0 0\n1 1 0\n0 90\n0\n100 nan\n",
        "TILT=NONE\n1 -1 1 2 1 1 2 0 0 0\n1 1 0\n0 90\n0\n100 0 30\n",
    };
    for (size_t index = 0; index < std::size(rejected); ++index) {
        SCOPED_TRACE(index);
        writeTextFile(path, std::string(rejected[index]));
        std::string reason;
        EXPECT_EQ(loadIESProfile(path, reason), nullptr);
        EXPECT_FALSE(reason.empty());
    }
}

TEST(SceneEditing, IESProfileRoundTrip)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "ies_lighting_roundtrip";
    const auto source = writeNativePunctualScene(directory);
    const auto sidecar = SceneDocument::sidecarPathForSource(source);
    std::filesystem::remove(sidecar);
    const auto profilePath = directory / "profiles" / std::filesystem::path(u8"\u706f\u5149.ies");
    std::filesystem::create_directories(profilePath.parent_path());
    writeTextFile(profilePath, "IESNA:LM-63-2002\nTILT=NONE\n1 -1 5 2 2 1 2 0 0 0\n1 1 0\n0 90\n0 90\n100 0\n100 10\n");

    std::string reason;
    const auto profile = loadIESProfile(profilePath, reason);
    ASSERT_NE(profile, nullptr) << reason;
    SceneDocument document;
    ASSERT_TRUE(document.load(source)) << document.documentWarning();
    auto lighting = document.lighting();
    auto importedSpot = std::ranges::find_if(lighting.lights, [](const auto& light) {
        return light.imported && light.properties.type == "spot";
    });
    ASSERT_NE(importedSpot, lighting.lights.end());
    importedSpot->iesProfile = profile;
    importedSpot->iesRollDegrees = 45.0f;
    importedSpot->useIESIntensity = true;
    auto& manualPoint = lighting.lights.emplace_back();
    manualPoint.name = "Profiled point light";
    manualPoint.iesProfile = profile;
    ASSERT_TRUE(document.setLighting(lighting));
    auto invalid = lighting;
    invalid.lights.back().direction = float3(0.0f);
    EXPECT_FALSE(document.setLighting(invalid));
    invalid = lighting;
    invalid.lights.back().iesRollDegrees = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(document.setLighting(invalid));
    invalid = lighting;
    invalid.lights.back().iesProfile.reset();
    invalid.lights.back().useIESIntensity = true;
    EXPECT_FALSE(document.setLighting(invalid));
    ASSERT_TRUE(document.save(reason)) << reason;
    ASSERT_TRUE(document.load(source)) << document.documentWarning();
    const auto& reloaded = document.lighting();
    const auto readSpot = std::ranges::find_if(reloaded.lights, [](const auto& light) {
        return light.imported && light.properties.type == "spot";
    });
    const auto readPoint = std::ranges::find(reloaded.lights, "Profiled point light", &PunctualLight::name);
    ASSERT_NE(readSpot, reloaded.lights.end());
    ASSERT_NE(readPoint, reloaded.lights.end());
    ASSERT_NE(readSpot->iesProfile, nullptr);
    EXPECT_EQ(readSpot->iesProfile, readPoint->iesProfile);
    EXPECT_EQ(readSpot->iesProfile->sourcePath.filename(), profilePath.filename());
    EXPECT_FLOAT_EQ(readSpot->iesProfile->peakCandela, 500.0f);
    EXPECT_FLOAT_EQ(readSpot->iesRollDegrees, 45.0f);
    EXPECT_TRUE(readSpot->useIESIntensity);
    EXPECT_FLOAT_EQ(readPoint->iesRollDegrees, 0.0f);
    EXPECT_FALSE(readPoint->useIESIntensity);

    auto saved = nlohmann::json::parse(std::ifstream(sidecar));
    auto& savedLights = saved["world"]["lighting"]["lights"];
    const auto savedPoint = std::ranges::find_if(savedLights, [](const auto& light) {
        return light.value("name", "") == "Profiled point light";
    });
    ASSERT_NE(savedPoint, savedLights.end());
    const auto uri = std::filesystem::path(u8"profiles/\u706f\u5149.ies").generic_u8string();
    EXPECT_EQ((*savedPoint)["iesProfile"], std::string(reinterpret_cast<const char*>(uri.data()), uri.size()));
    (*savedPoint)["iesProfile"] = "profiles/missing.ies";
    writeTextFile(sidecar, saved.dump(2));
    EXPECT_FALSE(document.load(source));
    EXPECT_NE(document.documentWarning().find("profiles/missing.ies"), std::string::npos);
    EXPECT_EQ(document.lighting().lights.back().name, "Profiled point light");
    EXPECT_NE(document.lighting().lights.back().iesProfile, nullptr);
}

TEST(SceneEditing, PhysicalLightingRoundTrip)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "photometric_lights";
    std::filesystem::create_directories(directory);
    const auto path = writeFullScene(directory);
    std::filesystem::remove(SceneDocument::sidecarPathForSource(path));
    SceneDocument document;
    ASSERT_TRUE(document.load(path));
    LightingSettings lighting = document.lighting();
    ASSERT_EQ(lighting.lights.size(), 1u);
    ASSERT_TRUE(lighting.lights[0].imported.has_value());
    lighting.exposureEV100 = 12.0f;
    lighting.autoExposure = {.enabled = true, .minEV100 = -6.0f, .maxEV100 = 18.0f,
        .compensation = 1.5f, .lowPercent = 60.0f, .highPercent = 95.0f,
        .histogramMinEV100 = -12.0f, .histogramMaxEV100 = 22.0f,
        .speedUp = 4.0f, .speedDown = 0.5f, .transitionDistance = 2.0f};
    ASSERT_TRUE(lighting.rectLights.empty());
    lighting.rectLights.push_back({.name = "Key", .position = {1, 3, -2},
        .direction = {0, -2, 1}, .color = {0.5f, 0.75f, 1.0f}, .width = 2.0f, .height = 0.5f,
        .rollDegrees = 35.0f, .luminance = 1200.0f, .range = 12.0f, .enabled = false});
    auto invalid = lighting;
    invalid.rectLights.front().height = 0.0f;
    EXPECT_FALSE(document.setLighting(invalid));
    invalid = lighting;
    invalid.rectLights.front().direction = float3(0.0f);
    EXPECT_FALSE(document.setLighting(invalid));
    for (const char* type : {"point", "spot"}) {
        PunctualLight light;
        light.name = type;
        light.properties.type = type;
        light.properties.intensityUnit = LightUnit::EV100;
        light.properties.intensity = -1.0;
        light.properties.sourceRadius = type == std::string_view("point") ? 0.25 : 0.5;
        light.properties.volumetricScatteringIntensity = type == std::string_view("point") ? 0.0 : 3.5;
        light.properties.castVolumetricShadow = type == std::string_view("spot");
        light.position = float3(-1.0f, 2.0f, 3.0f);
        light.direction = float3(0.0f, -2.0f, -1.0f);
        light.enabled = light.properties.type != "point";
        lighting.lights.push_back(light);
    }
    ASSERT_TRUE(document.setLighting(lighting));
    ASSERT_FALSE(document.lights().empty());
    const auto entity = document.lights()[0].object;
    auto properties = document.sceneGraph().object(entity).getComponent<LightComponent>().properties;
    properties.intensity = -3.0;
    properties.intensityUnit = LightUnit::EV100;
    ASSERT_TRUE(document.setObjectLightProperties(entity, properties));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    SceneDocument restored;
    ASSERT_TRUE(restored.load(document.documentPath())) << restored.lastLoadResult().error;
    ASSERT_EQ(restored.lighting().lights.size(), 3u);
    ASSERT_EQ(restored.lighting().rectLights.size(), 1u);
    const auto& area = restored.lighting().rectLights.front();
    EXPECT_EQ(area.name, "Key");
    EXPECT_FALSE(area.enabled);
    EXPECT_FLOAT_EQ(area.position.z, -2.0f);
    EXPECT_FLOAT_EQ(area.direction.y, -2.0f);
    EXPECT_FLOAT_EQ(area.color.y, 0.75f);
    EXPECT_FLOAT_EQ(area.width, 2.0f);
    EXPECT_FLOAT_EQ(area.height, 0.5f);
    EXPECT_FLOAT_EQ(area.rollDegrees, 35.0f);
    EXPECT_FLOAT_EQ(area.luminance, 1200.0f);
    EXPECT_FLOAT_EQ(area.range, 12.0f);
    EXPECT_FLOAT_EQ(restored.lighting().exposureEV100, 12.0f);
    const auto& exposure = restored.lighting().autoExposure;
    EXPECT_TRUE(exposure.enabled);
    EXPECT_FLOAT_EQ(exposure.minEV100, -6.0f);
    EXPECT_FLOAT_EQ(exposure.maxEV100, 18.0f);
    EXPECT_FLOAT_EQ(exposure.compensation, 1.5f);
    EXPECT_FLOAT_EQ(exposure.lowPercent, 60.0f);
    EXPECT_FLOAT_EQ(exposure.highPercent, 95.0f);
    EXPECT_FLOAT_EQ(exposure.histogramMinEV100, -12.0f);
    EXPECT_FLOAT_EQ(exposure.histogramMaxEV100, 22.0f);
    EXPECT_FLOAT_EQ(exposure.speedUp, 4.0f);
    EXPECT_FLOAT_EQ(exposure.speedDown, 0.5f);
    EXPECT_FLOAT_EQ(exposure.transitionDistance, 2.0f);
    for (size_t i = 0; i < 2; ++i) {
        const auto& light = restored.lighting().lights[i + 1];
        EXPECT_FALSE(light.imported.has_value());
        EXPECT_EQ(light.properties.type, lighting.lights[i + 1].properties.type);
        EXPECT_EQ(light.properties.intensityUnit, LightUnit::EV100);
        EXPECT_DOUBLE_EQ(light.properties.intensity, -1.0);
        EXPECT_DOUBLE_EQ(light.properties.sourceRadius, lighting.lights[i + 1].properties.sourceRadius);
        EXPECT_DOUBLE_EQ(light.properties.volumetricScatteringIntensity, lighting.lights[i + 1].properties.volumetricScatteringIntensity);
        EXPECT_EQ(light.properties.castVolumetricShadow, lighting.lights[i + 1].properties.castVolumetricShadow);
        EXPECT_FLOAT_EQ(light.position.x, -1.0f);
        EXPECT_FLOAT_EQ(light.direction.y, -2.0f);
        EXPECT_EQ(light.enabled, lighting.lights[i + 1].enabled);
    }
    EXPECT_EQ(restored.lighting().lights[0].properties.intensityUnit, LightUnit::EV100);
    EXPECT_DOUBLE_EQ(restored.lighting().lights[0].properties.intensity, -3.0);
    EXPECT_EQ(restored.lights()[0].intensityUnit, LightUnit::EV100);
    EXPECT_DOUBLE_EQ(restored.lights()[0].intensity, -3.0);
    auto invalidExposure = lighting;
    invalidExposure.exposureEV100 = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(restored.setLighting(invalidExposure));
    ASSERT_TRUE(restored.setLighting({}));
    ASSERT_TRUE(restored.revert(message)) << message;
    EXPECT_EQ(restored.lighting().lights.size(), 3u);
    restored.clear();
    EXPECT_TRUE(restored.lighting().lights.empty());
}

TEST(SceneEditing, AutoExposureValidationAndLegacyLoading)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    LightingSettings lighting;
    EXPECT_TRUE(validLightingSettings(lighting));
    lighting.autoExposure.lowPercent = lighting.autoExposure.highPercent;
    EXPECT_FALSE(validLightingSettings(lighting));
    lighting = {};
    lighting.autoExposure.minEV100 = lighting.autoExposure.maxEV100 + 1.0f;
    EXPECT_FALSE(validLightingSettings(lighting));
    lighting = {};
    lighting.autoExposure.histogramMaxEV100 = lighting.autoExposure.histogramMinEV100;
    EXPECT_FALSE(validLightingSettings(lighting));
    lighting = {};
    lighting.autoExposure.speedDown = -1.0f;
    EXPECT_FALSE(validLightingSettings(lighting));
    lighting = {};
    lighting.autoExposure.compensation = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(validLightingSettings(lighting));
    lighting = {};
    lighting.autoExposure.minEV100 = lighting.autoExposure.maxEV100;
    lighting.autoExposure.speedDown = 0.0f;
    EXPECT_TRUE(validLightingSettings(lighting));

    const auto directory = prepareOutputDirectory() / "auto_exposure";
    std::filesystem::create_directories(directory);
    const auto source = writeFullScene(directory);
    std::filesystem::remove(SceneDocument::sidecarPathForSource(source));
    SceneDocument document;
    ASSERT_TRUE(document.load(source));
    EXPECT_TRUE(document.lighting().autoExposure.enabled);
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    const auto path = document.documentPath();
    nlohmann::json saved;
    { std::ifstream stream(path); stream >> saved; }
    saved["world"]["lighting"].erase("autoExposure");
    saved["world"]["lighting"]["exposureEV100"] = 7.0;
    writeTextFile(path, saved.dump(2));
    SceneDocument legacy;
    ASSERT_TRUE(legacy.load(path));
    EXPECT_FALSE(legacy.lighting().autoExposure.enabled);
    EXPECT_FLOAT_EQ(legacy.lighting().exposureEV100, 7.0f);
    for (const auto& invalid : {nlohmann::json{{"speedUp", -1.0}},
             nlohmann::json{{"minEV100", 10.0}, {"maxEV100", 2.0}},
             nlohmann::json{{"enabled", "yes"}}, nlohmann::json{{"compensation", "invalid"}}}) {
        saved["world"]["lighting"]["autoExposure"] = invalid;
        writeTextFile(path, saved.dump(2));
        SceneDocument rejected;
        EXPECT_FALSE(rejected.load(path));
    }
}

TEST(WorldEnvironment, FixedSlotsSnapshotsAndValidation)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    using namespace metallic::environment;
    SceneDocument document;
    const auto initial = document.environmentSnapshot();
    ASSERT_EQ(initial.celestial.size(), 2u);
    EXPECT_FALSE(initial.celestial[static_cast<size_t>(CelestialLightIndex::Sun)].enabled);
    EXPECT_FALSE(initial.celestial[static_cast<size_t>(CelestialLightIndex::Moon)].enabled);
    WorldEnvironment world;
    world.sun = {.direction = float3(0.0f, -2.0f, -1.0f), .color = float3(1.0f, 0.8f, 0.6f),
        .illuminance = 80000.0f, .angularRadius = 0.00465f, .enabled = true};
    world.moon = {.direction = float3(0.0f, -1.0f, 1.0f), .color = float3(0.7f, 0.8f, 1.0f),
        .illuminance = 0.25f, .angularRadius = 0.0045f, .enabled = true};
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto captured = document.environmentSnapshot();
    EXPECT_EQ(captured.celestial[0], world.sun);
    EXPECT_EQ(captured.celestial[1], world.moon);
    EXPECT_GT(captured.celestialRevision, initial.celestialRevision);
    EXPECT_GT(captured.lightingRevision, initial.lightingRevision);
    EXPECT_FALSE(document.setWorldEnvironment(world));
    EXPECT_EQ(document.environmentSnapshot().celestialRevision, captured.celestialRevision);
    world.sun.direction = float3(1.0f, -1.0f, 0.0f);
    ASSERT_TRUE(document.setWorldEnvironment(world));
    EXPECT_FLOAT_EQ(captured.celestial[0].direction.x, 0.0f);
    const auto beforeInvalid = document.worldEnvironment();
    for (int invalidCase = 0; invalidCase < 4; ++invalidCase) {
        auto invalid = beforeInvalid;
        if (invalidCase == 0) { invalid.sun.direction = float3(0.0f); }
        if (invalidCase == 1) { invalid.moon.illuminance = -1.0f; }
        if (invalidCase == 2) { invalid.sun.angularRadius = std::numeric_limits<float>::infinity(); }
        if (invalidCase == 3) { invalid.moon.color.x = -0.1f; }
        EXPECT_FALSE(document.setWorldEnvironment(invalid));
        EXPECT_EQ(document.worldEnvironment(), beforeInvalid);
    }
    LightingSettings invalidProduction;
    invalidProduction.lights.emplace_back().properties.type = "directional";
    EXPECT_FALSE(validLightingSettings(invalidProduction));
    EXPECT_FALSE(document.setLighting(invalidProduction));
    const auto beforeHDRI = document.environmentSnapshot();
    auto hdri = document.environment();
    hdri.intensity = 2.0f;
    ASSERT_TRUE(document.setEnvironment(hdri));
    EXPECT_EQ(document.environmentSnapshot().celestialRevision, beforeHDRI.celestialRevision);
    EXPECT_GT(document.environmentSnapshot().lightingRevision, beforeHDRI.lightingRevision);
}

TEST(WorldEnvironment, glTFDirectionalImportIsIgnoredWithWarning)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto path = writeNativePunctualScene(prepareOutputDirectory() / "ignored_directional");
    std::filesystem::remove(SceneDocument::sidecarPathForSource(path));
    nlohmann::json asset;
    { std::ifstream stream(path); stream >> asset; }
    asset["extensions"]["KHR_lights_punctual"]["lights"][0]["type"] = "directional";
    writeTextFile(path, asset.dump(2));
    Scene scene;
    ASSERT_TRUE(scene.load(path)) << scene.lastLoadResult().error;
    EXPECT_EQ(scene.lights().size(), 3u);
    EXPECT_FALSE(scene.objectForNode(1).hasComponent<LightComponent>());
    EXPECT_NE(scene.lastLoadResult().warning.find("Ignored glTF directional light"), std::string::npos);
    EXPECT_FALSE(scene.worldEnvironment().sun.enabled);
    SceneDocument document;
    ASSERT_TRUE(document.load(path)) << document.documentWarning();
    EXPECT_EQ(document.lighting().lights.size(), 3u);
    EXPECT_NE(document.documentWarning().find("Ignored glTF directional light"), std::string::npos);
    EXPECT_FALSE(document.worldEnvironment().sun.enabled);
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(document.documentPath())) << document.documentWarning();
    EXPECT_EQ(document.lighting().lights.size(), 3u);
    EXPECT_FALSE(document.worldEnvironment().sun.enabled);
}

TEST(WorldEnvironment, PhysicalAtmosphereSnapshotRevisionDomainsAndValidation)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    using namespace metallic::environment;
    SceneDocument document;
    const auto initial = document.environmentSnapshot();
    EXPECT_EQ(initial.source, EnvironmentSource::HDRI);
    EXPECT_EQ(initial.atmosphereRevision, 0u);
    EXPECT_TRUE(validAtmosphereState(initial.atmosphere));
    auto world = document.worldEnvironment();
    world.source = EnvironmentSource::PhysicalAtmosphere;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto selected = document.environmentSnapshot();
    EXPECT_EQ(selected.source, EnvironmentSource::PhysicalAtmosphere);
    EXPECT_GT(selected.atmosphereRevision, initial.atmosphereRevision);
    EXPECT_EQ(selected.celestialRevision, initial.celestialRevision);
    EXPECT_GT(selected.lightingRevision, initial.lightingRevision);
    world.atmosphere.aerialPerspectiveStartDepthKm = 0.1f;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto startChanged = document.environmentSnapshot();
    EXPECT_GT(startChanged.atmosphereRevision, selected.atmosphereRevision);
    EXPECT_EQ(startChanged.celestialRevision, selected.celestialRevision);
    EXPECT_FLOAT_EQ(selected.atmosphere.aerialPerspectiveStartDepthKm, 0.0f);
    EXPECT_FLOAT_EQ(startChanged.atmosphere.aerialPerspectiveStartDepthKm, 0.1f);
    world.atmosphere.mieScaleHeightKm = 2.0f;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto atmosphereChanged = document.environmentSnapshot();
    EXPECT_GT(atmosphereChanged.atmosphereRevision, startChanged.atmosphereRevision);
    EXPECT_EQ(atmosphereChanged.celestialRevision, selected.celestialRevision);
    EXPECT_FLOAT_EQ(selected.atmosphere.mieScaleHeightKm, 1.2f);
    world.sun.enabled = true;
    world.sun.topOfAtmosphereIrradiance.x = 1.5f;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto celestialChanged = document.environmentSnapshot();
    EXPECT_GT(celestialChanged.celestialRevision, atmosphereChanged.celestialRevision);
    EXPECT_EQ(celestialChanged.atmosphereRevision, atmosphereChanged.atmosphereRevision);
    auto hdri = document.environment();
    hdri.intensity = 4.0f;
    ASSERT_TRUE(document.setEnvironment(hdri));
    const auto hdriChanged = document.environmentSnapshot();
    EXPECT_EQ(hdriChanged.celestialRevision, celestialChanged.celestialRevision);
    EXPECT_EQ(hdriChanged.atmosphereRevision, celestialChanged.atmosphereRevision);
    EXPECT_GT(hdriChanged.lightingRevision, celestialChanged.lightingRevision);
    EXPECT_FALSE(document.setWorldEnvironment(world));
    for (int invalidCase = 0; invalidCase < 16; ++invalidCase) {
        auto invalid = world;
        auto& atmosphere = invalid.atmosphere;
        if (invalidCase == 0) { invalid.source = static_cast<EnvironmentSource>(99); }
        if (invalidCase == 1) { atmosphere.planetCenter[0] = std::numeric_limits<double>::quiet_NaN(); }
        if (invalidCase == 2) { atmosphere.topRadiusKm = atmosphere.bottomRadiusKm; }
        if (invalidCase == 3) { atmosphere.rayleighScattering.x = -1.0f; }
        if (invalidCase == 4) { atmosphere.rayleighScaleHeightKm = 0.0f; }
        if (invalidCase == 5) { atmosphere.mieScattering.y = atmosphere.mieExtinction.y + 1.0f; }
        if (invalidCase == 6) { atmosphere.mieScaleHeightKm = -1.0f; }
        if (invalidCase == 7) { atmosphere.mieAnisotropy = 1.0f; }
        if (invalidCase == 8) { atmosphere.ozoneAbsorption.z = std::numeric_limits<float>::infinity(); }
        if (invalidCase == 9) { atmosphere.ozoneWidthKm = 0.0f; }
        if (invalidCase == 10) { atmosphere.groundAlbedo.y = 1.01f; }
        if (invalidCase == 11) { atmosphere.maxAerialDistanceKm = -1.0f; }
        if (invalidCase == 12) { invalid.sun.topOfAtmosphereIrradiance.z = 100.1f; }
        if (invalidCase == 13) { invalid.moon.topOfAtmosphereIrradiance.x = -0.001f; }
        if (invalidCase == 14) { atmosphere.aerialPerspectiveStartDepthKm = -0.1f; }
        if (invalidCase == 15) { atmosphere.aerialPerspectiveStartDepthKm = std::numeric_limits<float>::infinity(); }
        EXPECT_FALSE(document.setWorldEnvironment(invalid)) << invalidCase;
        EXPECT_EQ(document.worldEnvironment(), world) << invalidCase;
        EXPECT_EQ(document.environmentSnapshot().atmosphereRevision, hdriChanged.atmosphereRevision);
        EXPECT_EQ(document.environmentSnapshot().celestialRevision, hdriChanged.celestialRevision);
    }
}

TEST(WorldEnvironment, PhysicalAtmosphereDocumentRoundTripAndTransactionalRejection)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    using namespace metallic::environment;
    const auto directory = prepareOutputDirectory() / "physical_atmosphere_document";
    std::filesystem::create_directories(directory);
    const auto source = writeFullScene(directory);
    std::filesystem::remove(SceneDocument::sidecarPathForSource(source));
    SceneDocument document;
    ASSERT_TRUE(document.load(source)) << document.documentWarning();
    auto world = document.worldEnvironment();
    world.source = EnvironmentSource::PhysicalAtmosphere;
    world.atmosphere.planetCenter = {123456789012.125, -6360000.0625, -987654321.875};
    EXPECT_FALSE(world.sun.castShadowsOnAtmosphere);
    EXPECT_FALSE(world.moon.castShadowsOnAtmosphere);
    world.sun.castShadowsOnAtmosphere = true;
    world.atmosphere.bottomRadiusKm = 6400.0f;
    world.atmosphere.topRadiusKm = 6550.0f;
    world.atmosphere.rayleighScattering = float3(0.004f, 0.01f, 0.025f);
    world.atmosphere.rayleighScaleHeightKm = 9.5f;
    world.atmosphere.mieScattering = float3(0.002f, 0.003f, 0.004f);
    world.atmosphere.mieExtinction = float3(0.003f, 0.004f, 0.005f);
    world.atmosphere.mieScaleHeightKm = 2.5f;
    world.atmosphere.mieAnisotropy = 0.65f;
    world.atmosphere.ozoneAbsorption = float3(0.001f, 0.002f, 0.003f);
    world.atmosphere.ozoneCenterAltitudeKm = 27.0f;
    world.atmosphere.ozoneWidthKm = 12.0f;
    world.atmosphere.groundAlbedo = float3(0.1f, 0.2f, 0.4f);
    world.atmosphere.maxAerialDistanceKm = 2000.0f;
    world.atmosphere.aerialPerspectiveStartDepthKm = 0.25f;
    auto& fog = world.volumetricFog;
    fog.enabled = true;
    fog.density = 0.47f;
    fog.heightFalloff = 0.18f;
    fog.heightMeters = -3.0f;
    fog.secondDensity = 0.11f;
    fog.secondHeightFalloff = 0.07f;
    fog.secondHeightOffsetMeters = 4.0f;
    fog.albedo = float3(0.6f, 0.8f, 0.9f);
    fog.emissive = float3(0.1f, 0.0f, 0.3f);
    fog.startDistanceMeters = 1.0f;
    fog.distanceMeters = 49.0f;
    fog.nearFadeInDistanceMeters = 2.0f;
    fog.extinctionScale = 1.4f;
    fog.scatteringDistribution = -0.28f;
    fog.directionalScatteringIntensity = 1.6f;
    EXPECT_FLOAT_EQ(fog.skyLightVolumetricScatteringIntensity, 1.0f);
    EXPECT_FLOAT_EQ(fog.skyOcclusionMaxDistanceMeters, 10.0f);
    fog.skyLightVolumetricScatteringIntensity = 0.35f;
    fog.skyOcclusionMaxDistanceMeters = 5.0f;
    fog.localVolumes.push_back({.enabled = false, .centerMeters = {-10.0f, 5.0f, 1.0f},
        .rotationDegrees = {2.0f, 30.0f, 15.0f}, .radiusMeters = 3.0f, .radialExtinction = 0.3f,
        .heightExtinction = 1.5f, .heightFalloff = 58.0f, .heightOffset = -0.25f,
        .albedo = {1.0f, 0.4f, 0.3f}, .emissive = {0.2f, 0.3f, 0.6f}, .sortPriority = -5});
    fog.localVolumes.emplace_back();
    world.sun.enabled = true;
    world.sun.topOfAtmosphereIrradiance = float3(1.4f, 1.8f, 1.9f);
    world.moon.topOfAtmosphereIrradiance = float3(0.00001f, 0.000012f, 0.000009f);
    ASSERT_TRUE(document.setWorldEnvironment(world));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    const auto sidecar = document.documentPath();
    nlohmann::json saved;
    { std::ifstream stream(sidecar); stream >> saved; }
    EXPECT_EQ(saved["world"]["environment"]["source"], "physicalAtmosphere");
    EXPECT_FLOAT_EQ(saved["world"]["environment"]["atmosphere"]["aerialPerspectiveStartDepthKm"].get<float>(), 0.25f);
    EXPECT_DOUBLE_EQ(saved["world"]["environment"]["atmosphere"]["planetCenter"][0].get<double>(),
        world.atmosphere.planetCenter[0]);
    SceneDocument restored;
    ASSERT_TRUE(restored.load(sidecar)) << restored.documentWarning();
    EXPECT_EQ(restored.worldEnvironment(), world);
    const auto identity = restored.resourceIdentity();
    EXPECT_EQ(restored.environmentSnapshot().volumetricFog, fog);
    const std::array<nlohmann::json, 19> invalidSettings{
        nlohmann::json{{"volumetricFog", {{"skyLightVolumetricScatteringIntensity", -1.0}}}},
        nlohmann::json{{"volumetricFog", {{"skyOcclusionMaxDistanceMeters", -1.0}}}},
        nlohmann::json{{"moon", {{"castShadowsOnAtmosphere", "false"}}}},
        nlohmann::json{{"volumetricFog", {{"localVolumes", "sphere"}}}},
        nlohmann::json{{"volumetricFog", {{"localVolumes", {{{"sortPriority", 1.5}}}}}}},
        nlohmann::json{{"volumetricFog", {{"localVolumes", {{{"radiusMeters", 0.0}}}}}}},
        nlohmann::json{{"volumetricFog", {{"albedo", {0.5, 1.1, 0.8}}}}},
        nlohmann::json{{"volumetricFog", {{"scatteringDistribution", -1.0}}}},
        nlohmann::json{{"volumetricFog", {{"startDistanceMeters", 70.0}, {"distanceMeters", 60.0}}}},
        nlohmann::json{{"source", "weather"}}, nlohmann::json{{"source", 2}},
        nlohmann::json{{"atmosphere", {{"planetCenter", {0.0, 1.0}}}}},
        nlohmann::json{{"atmosphere", {{"topRadiusKm", 10.0}}}},
        nlohmann::json{{"atmosphere", {{"mieAnisotropy", 1.0}}}},
        nlohmann::json{{"atmosphere", {{"aerialPerspectiveStartDepthKm", -0.01}}}},
        nlohmann::json{{"atmosphere", {{"rayleighScattering", {-0.1, 0.1, 0.2}}}}},
        nlohmann::json{{"atmosphere", {{"groundAlbedo", {0.5, 1.1, 0.5}}}}},
        nlohmann::json{{"sun", {{"topOfAtmosphereIrradiance", {1.0, 101.0, 1.0}}}}},
        nlohmann::json{{"moon", {{"topOfAtmosphereIrradiance", "invalid"}}}},
    };
    for (const auto& invalid : invalidSettings) {
        auto rejected = saved;
        rejected["world"]["environment"].update(invalid);
        writeTextFile(sidecar, rejected.dump(2));
        EXPECT_FALSE(restored.load(sidecar)) << invalid.dump();
        EXPECT_EQ(restored.worldEnvironment(), world);
        EXPECT_EQ(restored.resourceIdentity(), identity);
    }
    auto legacy = saved;
    legacy["world"]["environment"]["atmosphere"].erase("aerialPerspectiveStartDepthKm");
    writeTextFile(sidecar, legacy.dump(2));
    ASSERT_TRUE(restored.load(sidecar)) << restored.documentWarning();
    EXPECT_EQ(restored.worldEnvironment().source, EnvironmentSource::PhysicalAtmosphere);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().atmosphere.aerialPerspectiveStartDepthKm, 0.0f);
    legacy["world"]["environment"].erase("source");
    legacy["world"]["environment"].erase("atmosphere");
    legacy["world"]["environment"].erase("volumetricFog");
    legacy["world"]["environment"]["sun"].erase("topOfAtmosphereIrradiance");
    legacy["world"]["environment"]["moon"].erase("topOfAtmosphereIrradiance");
    writeTextFile(sidecar, legacy.dump(2));
    ASSERT_TRUE(restored.load(sidecar)) << restored.documentWarning();
    EXPECT_EQ(restored.worldEnvironment().source, EnvironmentSource::HDRI);
    EXPECT_EQ(restored.worldEnvironment().atmosphere, AtmosphereState{});
    EXPECT_EQ(restored.worldEnvironment().volumetricFog, VolumetricFogState{});
    EXPECT_EQ(restored.worldEnvironment().sun.illuminance, world.sun.illuminance);
}

TEST(WorldEnvironment, PhotometricCelestialModeDocumentRoundTripAndValidation)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    using namespace metallic::environment;
    const auto directory = prepareOutputDirectory() / "photometric_celestial_document";
    std::filesystem::create_directories(directory);
    const auto source = writeFullScene(directory);
    std::filesystem::remove(SceneDocument::sidecarPathForSource(source));
    SceneDocument document;
    ASSERT_TRUE(document.load(source)) << document.documentWarning();

    auto world = document.worldEnvironment();
    world.source = EnvironmentSource::PhysicalAtmosphere;
    world.sun.enabled = true;
    world.sun.irradianceMode = CelestialIrradianceMode::Photometric;
    world.sun.color = float3(1.0f, 0.92f, 0.80f);
    world.sun.illuminance = 100000.0f;
    world.moon.enabled = true;
    world.moon.irradianceMode = CelestialIrradianceMode::Photometric;
    world.moon.color = float3(0.8f, 0.9f, 1.0f);
    world.moon.illuminance = 0.5f;
    ASSERT_TRUE(document.setWorldEnvironment(world));

    const auto snapshot = document.environmentSnapshot();
    EXPECT_NEAR(celestialSpectrumIlluminance(snapshot.celestial[0].topOfAtmosphereIrradiance),
        0.212639f * 100000.0f + 0.715169f * 92000.0f + 0.072192f * 80000.0f, 10.0f);

    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    const auto sidecar = document.documentPath();
    nlohmann::json saved;
    { std::ifstream stream(sidecar); stream >> saved; }
    EXPECT_EQ(saved["world"]["environment"]["sun"]["irradianceMode"], "photometric");
    EXPECT_EQ(saved["world"]["environment"]["moon"]["irradianceMode"], "photometric");

    SceneDocument restored;
    ASSERT_TRUE(restored.load(sidecar)) << restored.documentWarning();
    EXPECT_EQ(restored.worldEnvironment(), world);

    // Invalid irradianceMode and over-ceiling photometric lux in PhysicalAtmosphere must be rejected.
    const auto identity = restored.resourceIdentity();
    for (const auto& invalidPatch : {
             nlohmann::json{{"sun", {{"irradianceMode", "radiometric"}}}},
             nlohmann::json{{"sun", {{"irradianceMode", 1}}}},
             nlohmann::json{{"sun", {{"illuminance", 1.0e8}}}},
         }) {
        auto rejected = saved;
        rejected["world"]["environment"]["sun"].update(invalidPatch["sun"]);
        writeTextFile(sidecar, rejected.dump(2));
        EXPECT_FALSE(restored.load(sidecar)) << invalidPatch.dump();
        EXPECT_EQ(restored.worldEnvironment(), world);
        EXPECT_EQ(restored.resourceIdentity(), identity);
    }

    // Legacy JSON without irradianceMode defaults back to Spectral.
    auto legacy = saved;
    legacy["world"]["environment"]["sun"].erase("irradianceMode");
    legacy["world"]["environment"]["moon"].erase("irradianceMode");
    writeTextFile(sidecar, legacy.dump(2));
    ASSERT_TRUE(restored.load(sidecar)) << restored.documentWarning();
    EXPECT_EQ(restored.worldEnvironment().sun.irradianceMode, CelestialIrradianceMode::Spectral);
    EXPECT_EQ(restored.worldEnvironment().moon.irradianceMode, CelestialIrradianceMode::Spectral);

    // Holistic physical environment preset + exposure sync persists cleanly across save/load.
    const auto& goldenPreset = physicalEnvironmentPresets()[2];
    ASSERT_STREQ(goldenPreset.id, "golden-hour");
    auto presetWorld = restored.worldEnvironment();
    applyPhysicalEnvironmentPreset(presetWorld, goldenPreset);
    ASSERT_TRUE(restored.setWorldEnvironment(presetWorld));
    auto presetLighting = restored.lighting();
    presetLighting.exposureEV100 = goldenPreset.exposureEV100;
    presetLighting.autoExposure.compensation = goldenPreset.autoExposureCompensation;
    ASSERT_TRUE(restored.setLighting(presetLighting));
    ASSERT_TRUE(restored.save(message)) << message;
    SceneDocument reloadedPreset;
    ASSERT_TRUE(reloadedPreset.load(sidecar)) << reloadedPreset.documentWarning();
    EXPECT_EQ(findMatchingPhysicalEnvironmentPreset(
        reloadedPreset.worldEnvironment(), reloadedPreset.lighting().exposureEV100, true), &goldenPreset);
}

TEST(WorldEnvironment, LocalPhysicalLightPresetsProduceValidSettingsAndUnitInvariantMatching)
{
    using namespace metallic::scene;
    for (const auto& preset : pointLightPresets()) {
        LightingSettings settings;
        auto& light = settings.lights.emplace_back();
        light.name = "Desk Bulb";
        light.position = float3(1.0f, 2.5f, -3.0f);
        light.properties.type = "point";
        light.properties.range = 8.0;
        applyPunctualLightPreset(light, preset);
        EXPECT_TRUE(validLightingSettings(settings)) << preset.id;
        EXPECT_EQ(light.name, "Desk Bulb");
        EXPECT_FLOAT_EQ(light.position.y, 2.5f);
        EXPECT_DOUBLE_EQ(light.properties.range, 8.0);
        EXPECT_EQ(findMatchingPunctualLightPreset(light, pointLightPresets()), &preset) << preset.id;

        // Switching display unit while preserving SI candela still matches the preset.
        const double si = lightIntensitySI("point", light.properties.intensityUnit, light.properties.intensity);
        light.properties.intensityUnit = LightUnit::Candela;
        light.properties.intensity = si;
        EXPECT_EQ(findMatchingPunctualLightPreset(light, pointLightPresets()), &preset) << preset.id;

        light.properties.intensity *= 1.5;
        EXPECT_EQ(findMatchingPunctualLightPreset(light, pointLightPresets()), nullptr) << preset.id;
    }

    for (const auto& preset : spotLightPresets()) {
        LightingSettings settings;
        auto& light = settings.lights.emplace_back();
        light.properties.type = "spot";
        light.direction = float3(0.0f, -1.0f, -0.5f);
        applyPunctualLightPreset(light, preset);
        EXPECT_TRUE(validLightingSettings(settings)) << preset.id;
        EXPECT_EQ(findMatchingPunctualLightPreset(light, spotLightPresets()), &preset) << preset.id;

        light.properties.outerConeAngle += 0.1;
        EXPECT_EQ(findMatchingPunctualLightPreset(light, spotLightPresets()), nullptr) << preset.id;
    }

    for (const auto& preset : rectLightPresets()) {
        LightingSettings settings;
        auto& light = settings.rectLights.emplace_back();
        light.name = "Key Softbox";
        light.position = float3(-2.0f, 3.0f, 1.0f);
        light.range = 12.0f;
        applyRectLightPreset(light, preset);
        EXPECT_TRUE(validLightingSettings(settings)) << preset.id;
        EXPECT_EQ(light.name, "Key Softbox");
        EXPECT_FLOAT_EQ(light.range, 12.0f);
        EXPECT_EQ(findMatchingRectLightPreset(light, rectLightPresets()), &preset) << preset.id;
        EXPECT_NEAR(rectLightLuminousFluxLumens(light),
            std::numbers::pi_v<double> * double(preset.width) * double(preset.height) * double(preset.luminance), 1e-3)
            << preset.id;

        light.luminance *= 2.0f;
        EXPECT_EQ(findMatchingRectLightPreset(light, rectLightPresets()), nullptr) << preset.id;
    }
}

TEST(WorldEnvironment, DynamicAuthoringSnapshotsAndRevisionDomains)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    using namespace metallic::environment;
    SceneDocument document;
    auto world = document.worldEnvironment();
    world.source = EnvironmentSource::PhysicalAtmosphere;
    world.sun.enabled = true;
    world.moon.enabled = true;
    world.time.julianDateUTC = 2460483.0;
    world.astronomy.mode = AstronomyMode::Astronomical;
    world.astronomy.latitudeDegrees = 35.0;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto astronomical = document.environmentSnapshot();
    EXPECT_TRUE(astronomical.evaluatedAstronomy.automatic);
    EXPECT_EQ(astronomical.authoredCelestial[0], world.sun);
    EXPECT_EQ(astronomical.authoredCelestial[1], world.moon);
    EXPECT_EQ(astronomical.time, world.time);
    EXPECT_EQ(astronomical.astronomy, world.astronomy);
    EXPECT_EQ(document.worldEnvironment(), world);
    EXPECT_GE(astronomical.evaluatedAstronomy.moonIlluminatedFraction, 0.0f);
    EXPECT_LE(astronomical.evaluatedAstronomy.moonIlluminatedFraction, 1.0f);

    world.weather.cloudEnabled = true;
    world.weather.cloudCoverage = 0.6f;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto cloudy = document.environmentSnapshot();
    EXPECT_GT(cloudy.weatherRevision, astronomical.weatherRevision);
    EXPECT_EQ(cloudy.celestialRevision, astronomical.celestialRevision);
    EXPECT_EQ(cloudy.astronomyRevision, astronomical.astronomyRevision);
    EXPECT_EQ(cloudy.atmosphereRevision, astronomical.atmosphereRevision);
    EXPECT_EQ(cloudy.celestial, astronomical.celestial);
    EXPECT_FLOAT_EQ(astronomical.weather.cloudCoverage, 0.0f);

    world.weather.humidity = 0.5f;
    world.weather.aerosolDensity = 2.0f;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto humid = document.environmentSnapshot();
    EXPECT_GT(humid.weatherRevision, cloudy.weatherRevision);
    EXPECT_GT(humid.atmosphereRevision, cloudy.atmosphereRevision);
    EXPECT_EQ(humid.celestialRevision, cloudy.celestialRevision);
    EXPECT_EQ(humid.authoredAtmosphere, world.atmosphere);
    EXPECT_NEAR(humid.atmosphere.mieScattering.x, world.atmosphere.mieScattering.x * 3.5f, 1e-7f);
    EXPECT_EQ(humid.celestial, cloudy.celestial);
    world.time.julianDateUTC += 0.25;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto evening = document.environmentSnapshot();
    EXPECT_GT(evening.astronomyRevision, humid.astronomyRevision);
    EXPECT_GT(evening.celestialRevision, humid.celestialRevision);
    EXPECT_EQ(evening.weatherRevision, humid.weatherRevision);
    EXPECT_EQ(evening.atmosphereRevision, humid.atmosphereRevision);
    EXPECT_FALSE(document.setWorldEnvironment(world));

    const auto revisions = document.environmentSnapshot();
    for (int invalidCase = 0; invalidCase < 19; ++invalidCase) {
        auto invalid = world;
        if (invalidCase == 0) { invalid.time.julianDateUTC = std::numeric_limits<double>::quiet_NaN(); }
        if (invalidCase == 1) { invalid.time.timeScale = std::numeric_limits<double>::infinity(); }
        if (invalidCase == 2) { invalid.astronomy.mode = static_cast<AstronomyMode>(99); }
        if (invalidCase == 3) { invalid.astronomy.latitudeDegrees = 90.1; }
        if (invalidCase == 4) { invalid.astronomy.longitudeDegrees = -180.1; }
        if (invalidCase == 5) { invalid.astronomy.moonAlbedo = -0.1f; }
        if (invalidCase == 6) { invalid.weather.cloudCoverage = 1.01f; }
        if (invalidCase == 7) { invalid.weather.cloudDensity = -0.1f; }
        if (invalidCase == 8) { invalid.weather.cloudTopAltitudeKm = invalid.weather.cloudBaseAltitudeKm; }
        if (invalidCase == 9) { invalid.weather.cloudExtinctionPerKm = std::numeric_limits<float>::infinity(); }
        if (invalidCase == 10) { invalid.weather.aerosolDensity = -0.1f; }
        if (invalidCase == 11) { invalid.weather.humidity = 1.1f; }
        if (invalidCase == 12) { invalid.weather.precipitation = -0.1f; }
        if (invalidCase == 13) { invalid.weather.windSpeed = -1.0f; }
        if (invalidCase == 14) { invalid.weather.windDirection = float2(0.0f); }
        if (invalidCase == 15) { invalid.time.julianDateUTC = kMaximumJulianDateUTC + 1.0; }
        if (invalidCase == 16) { invalid.weather.cloudBaseAltitudeKm = -1.0f; }
        if (invalidCase == 17) { invalid.weather.cloudTopAltitudeKm = 101.0f; }
        if (invalidCase == 18) { invalid.atmosphere.topRadiusKm = invalid.atmosphere.bottomRadiusKm + 2.0f; }
        EXPECT_FALSE(document.setWorldEnvironment(invalid)) << invalidCase;
        EXPECT_EQ(document.worldEnvironment(), world);
        EXPECT_EQ(document.environmentSnapshot().weatherRevision, revisions.weatherRevision);
        EXPECT_EQ(document.environmentSnapshot().astronomyRevision, revisions.astronomyRevision);
    }
    auto boundary = world;
    boundary.weather.cloudTopAltitudeKm = boundary.atmosphere.topRadiusKm - boundary.atmosphere.bottomRadiusKm;
    ASSERT_TRUE(document.setWorldEnvironment(boundary));
    auto outside = boundary;
    outside.weather.cloudTopAltitudeKm = std::nextafter(boundary.weather.cloudTopAltitudeKm,
        std::numeric_limits<float>::infinity());
    EXPECT_FALSE(document.setWorldEnvironment(outside));
    EXPECT_EQ(document.worldEnvironment(), boundary);
    for (int inactiveCase = 0; inactiveCase < 5; ++inactiveCase) {
        auto inactive = outside;
        if (inactiveCase == 0) { inactive.source = EnvironmentSource::HDRI; }
        if (inactiveCase == 1) { inactive.weather.cloudEnabled = false; }
        if (inactiveCase == 2) { inactive.weather.cloudCoverage = 0.0f; }
        if (inactiveCase == 3) { inactive.weather.cloudDensity = 0.0f; }
        if (inactiveCase == 4) { inactive.weather.cloudExtinctionPerKm = 0.0f; }
        EXPECT_TRUE(document.setWorldEnvironment(inactive)) << inactiveCase;
        EXPECT_EQ(document.worldEnvironment(), inactive);
    }
}

TEST(WorldEnvironment, DynamicDocumentRoundTripRejectsInvalidStateAndPreservesLegacy)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    using namespace metallic::environment;
    const auto directory = prepareOutputDirectory() / "dynamic_world_document";
    std::filesystem::create_directories(directory);
    const auto source = writeFullScene(directory);
    std::filesystem::remove(SceneDocument::sidecarPathForSource(source));
    SceneDocument document;
    ASSERT_TRUE(document.load(source)) << document.documentWarning();
    auto world = document.worldEnvironment();
    world.source = EnvironmentSource::PhysicalAtmosphere;
    world.sun.enabled = world.moon.enabled = true;
    world.time = {.julianDateUTC = 2460483.123456789, .timeScale = -120.25, .paused = false};
    world.astronomy = {.mode = AstronomyMode::SimplifiedDayCycle, .latitudeDegrees = 35.678901234,
        .longitudeDegrees = -122.345678901, .moonAlbedo = 0.18f};
    world.weather = {.cloudEnabled = true, .cloudCoverage = 0.75f, .cloudDensity = 2.5f,
        .cloudBaseAltitudeKm = 2.0f, .cloudTopAltitudeKm = 6.0f, .cloudExtinctionPerKm = 12.0f,
        .cloudPatternWorldSizeKm = 2.0f, .cloudVerticalNoiseWorldSizeKm = 1.25f,
        .cloudDetailWorldSizeKm = 3.0f, .cloudDetailErosion = 0.4f,
        .cloudWarpStrength = 0.4f, .cloudWarpDetailScale = 1.25f,
        .cloudPatternOffsetKm = float2(-0.02f, 0.06f), .cloudShadowExtentKm = 0.5f,
        .aerosolDensity = 3.0f, .humidity = 0.8f, .precipitation = 0.6f, .windSpeed = 15.5f,
        .windDirection = float2(-2.0f, 1.0f), .noiseSeed = UINT32_MAX,
        .voxelCloud = VoxelCloudBounds{float3(-450, 2800, -510), float3(440, 4400, 510)}};
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto voxelRevision = document.environmentSnapshot().weatherRevision;
    auto movedCloud = world;
    movedCloud.weather.voxelCloud->minimumMetres.x += 1.0f;
    ASSERT_TRUE(document.setWorldEnvironment(movedCloud));
    EXPECT_GT(document.environmentSnapshot().weatherRevision, voxelRevision);
    ASSERT_TRUE(document.setWorldEnvironment(world));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    EXPECT_FALSE(document.dirty());
    nlohmann::json saved;
    { std::ifstream stream(document.documentPath()); stream >> saved; }
    EXPECT_EQ(saved["world"]["environment"]["astronomy"]["mode"], "simplifiedDayCycle");
    EXPECT_DOUBLE_EQ(saved["world"]["environment"]["time"]["julianDateUTC"].get<double>(), world.time.julianDateUTC);
    EXPECT_EQ(saved["world"]["environment"]["weather"]["noiseSeed"].get<uint32_t>(), UINT32_MAX);
    EXPECT_FALSE(saved["world"]["environment"].contains("evaluatedAstronomy"));
    EXPECT_FALSE(saved["world"]["environment"].contains("elapsedSeconds"));
    SceneDocument restored;
    ASSERT_TRUE(restored.load(document.documentPath())) << restored.documentWarning();
    EXPECT_EQ(restored.worldEnvironment(), world);
    EXPECT_EQ(restored.environmentSnapshot().authoredAtmosphere, world.atmosphere);
    const auto evaluation = world.snapshot(1, 1, 0, 0, 0, 7200.0);
    EXPECT_NE(evaluation.evaluatedAstronomy.julianDateUTC, world.time.julianDateUTC);
    EXPECT_EQ(document.worldEnvironment(), world);
    EXPECT_FALSE(document.dirty());
    const auto identity = restored.resourceIdentity();
    const std::array<nlohmann::json, 33> invalidSettings{
        nlohmann::json{{"time", false}}, nlohmann::json{{"time", {{"julianDateUTC", 0.0}}}},
        nlohmann::json{{"time", {{"paused", "false"}}}}, nlohmann::json{{"time", {{"timeScale", 1e10}}}},
        nlohmann::json{{"astronomy", {{"mode", "ephemeris"}}}}, nlohmann::json{{"astronomy", {{"mode", 2}}}},
        nlohmann::json{{"astronomy", {{"latitudeDegrees", 91.0}}}},
        nlohmann::json{{"astronomy", {{"moonAlbedo", 1.1}}}},
        nlohmann::json{{"weather", {{"cloudEnabled", 1}}}},
        nlohmann::json{{"weather", {{"cloudBaseAltitudeKm", 10.0}, {"cloudTopAltitudeKm", 2.0}}}},
        nlohmann::json{{"weather", {{"cloudPatternWorldSizeKm", 0.0}}}},
        nlohmann::json{{"weather", {{"cloudVerticalNoiseWorldSizeKm", 0.0}}}},
        nlohmann::json{{"weather", {{"cloudDetailWorldSizeKm", -1.0}}}},
        nlohmann::json{{"weather", {{"cloudDetailWorldSizeKm", 0.001}}}},
        nlohmann::json{{"weather", {{"cloudDetailErosion", -0.01}}}},
        nlohmann::json{{"weather", {{"cloudDetailErosion", 1.01}}}},
        nlohmann::json{{"weather", {{"cloudWarpStrength", -0.01}}}},
        nlohmann::json{{"weather", {{"cloudWarpStrength", 1.01}}}},
        nlohmann::json{{"weather", {{"cloudWarpDetailScale", 0.0}}}},
        nlohmann::json{{"weather", {{"cloudWarpDetailScale", 8.01}}}},
        nlohmann::json{{"weather", {{"cloudPatternOffsetKm", {0.0, 100001.0}}}}},
        nlohmann::json{{"weather", {{"cloudPatternOffsetKm", {1.0, 2.0, 3.0}}}}},
        nlohmann::json{{"weather", {{"cloudShadowExtentKm", -1.0}}}},
        nlohmann::json{{"weather", {{"windDirection", {0.0, 0.0}}}}},
        nlohmann::json{{"weather", {{"windDirection", {1.0, 2.0, 3.0}}}}},
        nlohmann::json{{"weather", {{"noiseSeed", -1}}}},
        nlohmann::json{{"weather", {{"noiseSeed", 4294967296.0}}}},
        nlohmann::json{{"weather", {{"cloudTopAltitudeKm", 101.0}}}},
        nlohmann::json{{"weather", {{"voxelCloud", {{"minimumMetres", {-450.0, 2800.0, -510.0}}}}}}},
        nlohmann::json{{"weather", {{"voxelCloud", {{"minimumMetres", {450.0, 2800.0, -510.0}},
            {"maximumMetres", {440.0, 4400.0, 510.0}}}}}}},
        nlohmann::json{{"weather", {{"voxelCloud", {{"minimumMetres", {-450.0, 1950.0, -510.0}},
            {"maximumMetres", {440.0, 4400.0, 510.0}}}}}}},
        nlohmann::json{{"weather", {{"voxelCloud", {{"minimumMetres", {-450.0, 2800.0, -510.0}},
            {"maximumMetres", {440.0, 6000.0, 510.0}}}}}}},
        nlohmann::json{{"atmosphere", {{"topRadiusKm", 6364.0}}}},
    };
    for (const auto& invalid : invalidSettings) {
        auto rejected = saved;
        auto& rejectedEnvironment = rejected["world"]["environment"];
        for (auto setting = invalid.begin(); setting != invalid.end(); ++setting) {
            if (setting.value().is_object() && rejectedEnvironment[setting.key()].is_object()) {
                rejectedEnvironment[setting.key()].update(setting.value());
            } else {
                rejectedEnvironment[setting.key()] = setting.value();
            }
        }
        writeTextFile(document.documentPath(), rejected.dump(2));
        EXPECT_FALSE(restored.load(document.documentPath())) << invalid.dump();
        EXPECT_EQ(restored.worldEnvironment(), world);
        EXPECT_EQ(restored.resourceIdentity(), identity);
    }
    auto boundaryDocument = saved;
    boundaryDocument["world"]["environment"]["weather"]["cloudTopAltitudeKm"] = 100.0;
    writeTextFile(document.documentPath(), boundaryDocument.dump(2));
    ASSERT_TRUE(restored.load(document.documentPath())) << restored.documentWarning();
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudTopAltitudeKm, 100.0f);
    EXPECT_EQ(restored.worldEnvironment().source, EnvironmentSource::PhysicalAtmosphere);
    const auto boundaryIdentity = restored.resourceIdentity();
    auto outsideDocument = boundaryDocument;
    outsideDocument["world"]["environment"]["weather"]["cloudTopAltitudeKm"] =
        std::nextafter(100.0f, std::numeric_limits<float>::infinity());
    writeTextFile(document.documentPath(), outsideDocument.dump(2));
    EXPECT_FALSE(restored.load(document.documentPath()));
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudTopAltitudeKm, 100.0f);
    EXPECT_EQ(restored.resourceIdentity(), boundaryIdentity);
    for (int inactiveCase = 0; inactiveCase < 5; ++inactiveCase) {
        auto inactive = saved;
        auto& settings = inactive["world"]["environment"];
        settings["weather"]["cloudTopAltitudeKm"] = 1000.0;
        if (inactiveCase == 0) { settings["source"] = "hdri"; }
        if (inactiveCase == 1) { settings["weather"]["cloudEnabled"] = false; }
        if (inactiveCase == 2) { settings["weather"]["cloudCoverage"] = 0.0; }
        if (inactiveCase == 3) { settings["weather"]["cloudDensity"] = 0.0; }
        if (inactiveCase == 4) { settings["weather"]["cloudExtinctionPerKm"] = 0.0; }
        writeTextFile(document.documentPath(), inactive.dump(2));
        ASSERT_TRUE(restored.load(document.documentPath())) << inactiveCase << ": " << restored.documentWarning();
        EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudTopAltitudeKm, 1000.0f);
    }
    auto legacy = saved;
    auto& legacyWeather = legacy["world"]["environment"]["weather"];
    legacyWeather.erase("cloudVerticalNoiseWorldSizeKm");
    legacyWeather.erase("cloudPatternOffsetKm");
    legacyWeather.erase("cloudDetailWorldSizeKm");
    legacyWeather.erase("cloudDetailErosion");
    legacyWeather.erase("cloudWarpStrength");
    legacyWeather.erase("cloudWarpDetailScale");
    legacyWeather.erase("voxelCloud");
    writeTextFile(document.documentPath(), legacy.dump(2));
    ASSERT_TRUE(restored.load(document.documentPath())) << restored.documentWarning();
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudPatternWorldSizeKm, 2.0f);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudVerticalNoiseWorldSizeKm, 256.0f);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudDetailWorldSizeKm, 0.0f);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudDetailErosion, WeatherState{}.cloudDetailErosion);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudWarpStrength, 1.0f);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudWarpDetailScale, 1.0f);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudPatternOffsetKm.x, 0.0f);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudPatternOffsetKm.y, 0.0f);
    EXPECT_FALSE(restored.worldEnvironment().weather.voxelCloud.has_value());
    for (const auto* name : {"time", "astronomy", "weather"}) { legacy["world"]["environment"].erase(name); }
    writeTextFile(document.documentPath(), legacy.dump(2));
    ASSERT_TRUE(restored.load(document.documentPath())) << restored.documentWarning();
    EXPECT_EQ(restored.worldEnvironment().time, EnvironmentTimeState{});
    EXPECT_EQ(restored.worldEnvironment().astronomy, AstronomyState{});
    EXPECT_EQ(restored.worldEnvironment().weather, WeatherState{});
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudPatternWorldSizeKm, 256.0f);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudShadowExtentKm, 32.0f);
    EXPECT_EQ(restored.environmentSnapshot().celestial[0], world.sun);
    EXPECT_EQ(restored.environmentSnapshot().celestial[1], world.moon);
    EXPECT_EQ(restored.environmentSnapshot().atmosphere, world.atmosphere);
}

TEST(WorldEnvironment, DynamicWorldSampleLoadsAuthoredState)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::environment;
    metallic::scene::SceneDocument document;
    ASSERT_TRUE(document.load(std::filesystem::path(PROJECT_SOURCE_DIR) /
        "Asset/LookDev/DynamicWorld/DynamicWorld.metallic_scene.json")) << document.documentWarning();
    const auto& authored = document.worldEnvironment();
    EXPECT_EQ(authored.source, EnvironmentSource::PhysicalAtmosphere);
    EXPECT_EQ(authored.astronomy.mode, AstronomyMode::Astronomical);
    EXPECT_FALSE(authored.time.paused);
    EXPECT_TRUE(authored.sun.enabled && authored.moon.enabled);
    EXPECT_TRUE(authored.weather.cloudEnabled);
    EXPECT_GT(authored.weather.windSpeed, 0.0f);
    EXPECT_TRUE(document.environmentSnapshot().evaluatedAstronomy.automatic);
    EXPECT_FALSE(document.dirty());
}

TEST(WorldEnvironment, SponzaShowcaseLoadsCourtyardClouds)
{
    using namespace metallic::scene_tests_detail;
    metallic::scene::SceneDocument document;
    const auto path = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Sponza/SponzaTechnologyShowcase.metallic_scene.json";
    ASSERT_TRUE(document.load(path)) << document.lastLoadResult().error << " " << document.documentWarning();
    const auto& world = document.worldEnvironment();
    EXPECT_EQ(world.source, metallic::environment::EnvironmentSource::PhysicalAtmosphere);
    EXPECT_TRUE(world.sun.enabled && world.weather.cloudEnabled);
    const auto firstCamera = std::ranges::find_if(document.cameras(), [](const auto& camera) {
        return camera.visible && !camera.fallback;
    });
    ASSERT_NE(firstCamera, document.cameras().end());
    EXPECT_EQ(firstCamera->name, "Courtyard Cloud Shadows");
}

TEST(WorldEnvironment, LegacyDirectionalMigratesToSunAndPersistsCelestialOnly)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "legacy_celestial_migration";
    std::filesystem::create_directories(directory);
    const auto source = writeFullScene(directory);
    const auto sidecar = SceneDocument::sidecarPathForSource(source);
    const nlohmann::json legacyLight{{"name", "Legacy Sun"}, {"type", "directional"},
        {"intensity", 5.0}, {"intensityUnit", "ev100"}, {"color", {1.0, 0.8, 0.6}},
        {"direction", {0.0, -2.0, -1.0}}, {"enabled", true}};
    nlohmann::json legacy{{"version", 3}, {"source", source.filename().generic_string()}, {"sceneIndex", 0},
        {"nodes", nlohmann::json::array()}, {"world", {{"lighting", {{"lights", {legacyLight}}}}}}};
    writeTextFile(sidecar, legacy.dump(2));
    SceneDocument document;
    ASSERT_TRUE(document.load(source)) << document.documentWarning();
    EXPECT_NE(document.documentWarning().find("Migrated legacy directional"), std::string::npos);
    const auto sun = document.worldEnvironment().sun;
    EXPECT_TRUE(sun.enabled);
    EXPECT_FLOAT_EQ(sun.illuminance, 80.0f);
    expectVec3(sun.direction, float3(0.0f, -2.0f, -1.0f), "legacy emitted direction unchanged");
    expectVec3(sun.color, float3(1.0f, 0.8f, 0.6f), "legacy linear color unchanged");
    EXPECT_FALSE(document.worldEnvironment().moon.enabled);
    EXPECT_TRUE(std::ranges::all_of(document.lighting().lights,
        [](const auto& light) { return light.properties.type == "point" || light.properties.type == "spot"; }));
    auto world = document.worldEnvironment();
    world.moon.enabled = true;
    world.moon.illuminance = 0.25f;
    world.moon.direction = float3(0.5f, -1.0f, 0.2f);
    ASSERT_TRUE(document.setWorldEnvironment(world));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    nlohmann::json saved;
    { std::ifstream stream(sidecar); stream >> saved; }
    ASSERT_TRUE(saved["world"]["environment"].contains("sun"));
    ASSERT_TRUE(saved["world"]["environment"].contains("moon"));
    EXPECT_FLOAT_EQ(saved["world"]["environment"]["sun"]["illuminance"].get<float>(), 80.0f);
    for (const auto& light : saved["world"]["lighting"]["lights"]) {
        EXPECT_NE(light["type"].get<std::string>(), "directional");
    }
    SceneDocument restored;
    ASSERT_TRUE(restored.load(sidecar)) << restored.documentWarning();
    EXPECT_EQ(restored.worldEnvironment(), world);
    EXPECT_EQ(restored.documentWarning().find("Migrated legacy directional"), std::string::npos);
    const auto identity = restored.resourceIdentity();
    legacy["world"]["lighting"]["lights"].push_back(legacyLight);
    writeTextFile(sidecar, legacy.dump(2));
    EXPECT_FALSE(restored.load(sidecar));
    EXPECT_EQ(restored.worldEnvironment(), world);
    EXPECT_EQ(restored.resourceIdentity(), identity);
    EXPECT_NE(restored.documentWarning().find("Multiple legacy directional"), std::string::npos);
    legacy["world"]["lighting"]["lights"].erase(1);
    legacy["world"]["environment"]["sun"] = saved["world"]["environment"]["sun"];
    writeTextFile(sidecar, legacy.dump(2));
    EXPECT_FALSE(restored.load(sidecar));
    EXPECT_EQ(restored.worldEnvironment(), world);
    EXPECT_NE(restored.documentWarning().find("conflicts"), std::string::npos);
}

TEST(SceneEditing, ImportedglTFLightsBecomeNativeVirtualLights)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto path = writeNativePunctualScene(prepareOutputDirectory() / "native_gltf_import");
    std::filesystem::remove(SceneDocument::sidecarPathForSource(path));
    SceneDocument document;
    ASSERT_TRUE(document.load(path)) << document.lastLoadResult().error;
    EXPECT_FALSE(document.dirty());
    ASSERT_EQ(document.lights().size(), 4u);
    const LightingSettings imported = document.lighting();
    ASSERT_EQ(imported.lights.size(), 4u);
    const std::array<float3, 4> positions{float3(10, 20, 28), float3(10, 23, 30),
        float3(14, 20, 30), float3(10, 20, 32)};
    const std::array<const char*, 4> types{"point", "point", "spot", "point"};
    const std::array<double, 4> intensities{12.0, 100.0, 40.0, 100.0};
    const std::array<double, 4> ranges{0.0, 7.0, 9.0, 7.0};
    for (int32_t node = 1; node <= 4; ++node) {
        const auto* light = findImportedLight(imported, "main", node);
        ASSERT_NE(light, nullptr) << node;
        EXPECT_EQ(light->properties.type, types[node - 1]);
        EXPECT_EQ(light->properties.intensityUnit, LightUnit::Candela);
        EXPECT_DOUBLE_EQ(light->properties.intensity, intensities[node - 1]);
        EXPECT_DOUBLE_EQ(light->properties.range, ranges[node - 1]);
        EXPECT_TRUE(light->enabled);
        EXPECT_FALSE(light->name.empty());
        expectVec3(light->position, positions[node - 1], "imported world position");
        expectVec3(light->direction, float3(-1, 0, 0), "imported normalized emission direction");
        EXPECT_EQ(light->imported->object, document.objectForNode(node).entity());
        EXPECT_EQ(light->imported->sceneIdentity, document.resourceIdentity());
        expectVec3(light->imported->localPosition, float3(0.0f), "initial node-relative position");
    }
    const auto* spot = findImportedLight(imported, "main", 3);
    ASSERT_NE(spot, nullptr);
    EXPECT_DOUBLE_EQ(spot->properties.innerConeAngle, 0.1);
    EXPECT_DOUBLE_EQ(spot->properties.outerConeAngle, 0.6);
    expectVec3(spot->properties.color, float3(0.7f, 0.5f, 0.3f), "imported spot color");

    float4x4 root = document.nodes()[0].localMatrix;
    root.a03 += 5.0f;
    root.a13 += 7.0f;
    root.a23 += 9.0f;
    ASSERT_TRUE(document.setNodeLocalMatrix(0, root));
    LightingSettings moved = document.lighting();
    for (int32_t node = 1; node <= 4; ++node) {
        const auto* light = findImportedLight(moved, "main", node);
        ASSERT_NE(light, nullptr);
        expectVec3(light->position, positions[node - 1] + float3(5, 7, 9), "parent translation follows node");
        EXPECT_DOUBLE_EQ(light->properties.intensity, intensities[node - 1]);
        EXPECT_DOUBLE_EQ(light->properties.range, ranges[node - 1]);
    }
    root.a02 *= 2.0f;
    root.a11 *= 2.0f;
    root.a20 *= 2.0f;
    ASSERT_TRUE(document.setNodeLocalMatrix(0, root));
    moved = document.lighting();
    const auto* scaled = findImportedLight(moved, "main", 2);
    ASSERT_NE(scaled, nullptr);
    expectVec3(scaled->position, float3(15, 33, 39), "non-uniform scale changes node pose");
    EXPECT_DOUBLE_EQ(scaled->properties.intensity, 100.0);
    EXPECT_DOUBLE_EQ(scaled->properties.range, 7.0);
    expectVec3(scaled->direction, float3(-1, 0, 0), "scale does not change normalized emission");

    auto edited = document.lighting();
    auto native = std::ranges::find_if(edited.lights, [](const auto& light) {
        return light.imported && light.imported->sourceNodeIndex == 3;
    });
    ASSERT_NE(native, edited.lights.end());
    native->position = float3(21, 28, 33);
    native->direction = float3(0, 0, -1);
    native->properties.intensity = 27.0;
    native->properties.range = 17.0;
    ASSERT_TRUE(document.setLighting(edited));
    const auto sourceObject = document.objectForNode(3);
    const auto& sourceProperties = sourceObject.getComponent<LightComponent>().properties;
    EXPECT_DOUBLE_EQ(sourceProperties.intensity, 27.0);
    EXPECT_DOUBLE_EQ(sourceProperties.range, 17.0);
    auto editedSnapshot = document.lighting();
    const auto* editedSpot = findImportedLight(editedSnapshot, "main", 3);
    ASSERT_NE(editedSpot, nullptr);
    expectVec3(editedSpot->position, float3(21, 28, 33), "native world pose edit");
    expectVec3(editedSpot->direction, float3(0, 0, -1), "native direction edit");
    root.a03 += 3.0f;
    ASSERT_TRUE(document.setNodeLocalMatrix(0, root));
    editedSnapshot = document.lighting();
    editedSpot = findImportedLight(editedSnapshot, "main", 3);
    ASSERT_NE(editedSpot, nullptr);
    expectVec3(editedSpot->position, float3(24, 28, 33), "edited local offset follows later parent transform");
    expectVec3(editedSpot->direction, float3(0, 0, -1), "translation preserves edited emission direction");
}

TEST(SceneEditing, ImportedglTFLightsPersistDeletionAndTransactionalLoads)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "native_gltf_roundtrip";
    const auto path = writeNativePunctualScene(directory);
    std::filesystem::remove(SceneDocument::sidecarPathForSource(path));
    SceneDocument document;
    ASSERT_TRUE(document.load(path)) << document.lastLoadResult().error;
    auto settings = document.lighting();
    ASSERT_EQ(settings.lights.size(), 4u);
    settings.exposureEV100 = 9.0f;
    for (auto& light : settings.lights) {
        if (light.imported->sourceNodeIndex == 2) {
            light.name = "Edited imported point";
            light.enabled = false;
            light.position = float3(15, 24, 31);
            light.properties.intensity = 225.0;
        }
    }
    PunctualLight manual;
    manual.name = "Hand-authored point";
    manual.properties.intensityUnit = LightUnit::Candela;
    manual.properties.intensity = 18.0;
    settings.lights.push_back(manual);
    ASSERT_TRUE(document.setLighting(settings));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    nlohmann::json saved;
    {
        std::ifstream stream(document.documentPath(), std::ios::binary);
        ASSERT_TRUE(stream.good());
        stream >> saved;
    }
    EXPECT_EQ(saved.value("version", 0), 3);
    ASSERT_TRUE(saved["world"]["lighting"].contains("importedSources"));
    EXPECT_EQ(saved["world"]["lighting"]["importedSources"].size(), 4u);
    ASSERT_EQ(saved["world"]["lighting"]["lights"].size(), 5u);
    size_t boundCount = 0;
    for (const auto& light : saved["world"]["lighting"]["lights"]) {
        if (!light.contains("source")) { continue; }
        ++boundCount;
        const auto& source = light["source"];
        EXPECT_EQ(source.value("sourceId", ""), "main");
        EXPECT_GE(source.value("nodeIndex", -1), 1);
        EXPECT_LE(source.value("nodeIndex", -1), 4);
        ASSERT_EQ(source["localPosition"].size(), 3u);
        ASSERT_EQ(source["localDirection"].size(), 3u);
        EXPECT_FALSE(source.contains("object"));
        EXPECT_FALSE(source.contains("sceneIdentity"));
    }
    EXPECT_EQ(boundCount, 4u);

    SceneDocument restored;
    ASSERT_TRUE(restored.load(document.documentPath())) << restored.documentWarning();
    for (uint32_t repeat = 0; repeat < 2; ++repeat) {
        auto snapshot = restored.lighting();
        ASSERT_EQ(snapshot.lights.size(), 5u);
        EXPECT_FLOAT_EQ(snapshot.exposureEV100, 9.0f);
        const auto* point = findImportedLight(snapshot, "main", 2);
        ASSERT_NE(point, nullptr);
        EXPECT_EQ(point->name, "Edited imported point");
        EXPECT_FALSE(point->enabled);
        EXPECT_DOUBLE_EQ(point->properties.intensity, 225.0);
        EXPECT_EQ(point->properties.intensityUnit, LightUnit::Candela);
        expectVec3(point->position, float3(15, 24, 31), "round-tripped imported world position");
        EXPECT_EQ(point->imported->sceneIdentity, restored.resourceIdentity());
        EXPECT_EQ(point->imported->object, restored.objectForNode(2).entity());
        ASSERT_TRUE(restored.load(document.documentPath())) << restored.documentWarning();
    }
    ASSERT_TRUE(restored.setLighting({}));
    ASSERT_TRUE(restored.revert(message)) << message;
    EXPECT_EQ(restored.lighting().lights.size(), 5u);

    auto unsaved = restored.lighting();
    unsaved.exposureEV100 = 11.0f;
    ASSERT_TRUE(restored.setLighting(unsaved));
    const uint64_t identity = restored.resourceIdentity();
    const auto entity = restored.objectForNode(2).entity();
    EXPECT_FALSE(restored.load(directory / "missing.gltf"));
    EXPECT_TRUE(restored.dirty());
    EXPECT_EQ(restored.resourceIdentity(), identity);
    EXPECT_EQ(restored.objectForNode(2).entity(), entity);
    EXPECT_EQ(restored.lighting().lights.size(), 5u);
    EXPECT_FLOAT_EQ(restored.lighting().exposureEV100, 11.0f);
    bool cancelled = false;
    EXPECT_FALSE(restored.load(path, [&](const SceneLoadProgress& progress) {
        if (progress.phase == SceneLoadPhase::Finalizing) { cancelled = true; return false; }
        return true;
    }));
    EXPECT_TRUE(cancelled);
    EXPECT_TRUE(restored.dirty());
    EXPECT_EQ(restored.resourceIdentity(), identity);
    EXPECT_EQ(restored.objectForNode(2).entity(), entity);
    EXPECT_EQ(restored.lighting().lights.size(), 5u);
    EXPECT_FLOAT_EQ(restored.lighting().exposureEV100, 11.0f);

    auto remaining = restored.lighting();
    std::erase_if(remaining.lights, [](const auto& light) {
        return light.imported && light.imported->sourceNodeIndex == 1;
    });
    ASSERT_EQ(remaining.lights.size(), 4u);
    ASSERT_TRUE(restored.setLighting(remaining));
    ASSERT_TRUE(restored.save(message)) << message;
    ASSERT_TRUE(restored.load(document.documentPath())) << restored.documentWarning();
    EXPECT_EQ(restored.lighting().lights.size(), 4u);
    EXPECT_EQ(findImportedLight(restored.lighting(), "main", 1), nullptr);
    // Imported RenderLight metadata is still present, but cannot resurrect a
    // deleted native light when the document is opened again.
    EXPECT_EQ(restored.lights().size(), 4u);
    ASSERT_TRUE(restored.setLighting({}));
    ASSERT_TRUE(restored.save(message)) << message;
    ASSERT_TRUE(restored.load(path)) << restored.documentWarning();
    EXPECT_TRUE(restored.lighting().lights.empty());
    EXPECT_EQ(restored.lights().size(), 4u);
    restored.clear();
    EXPECT_TRUE(restored.lighting().lights.empty());
}

TEST(SceneEditing, ImportedglTFLightsUpgradeLegacyManualLighting)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto path = writeNativePunctualScene(prepareOutputDirectory() / "native_gltf_legacy");
    const auto sidecar = SceneDocument::sidecarPathForSource(path);
    const nlohmann::json legacy{
        {"version", 3}, {"source", path.filename().generic_string()}, {"sceneIndex", 0},
        {"nodes", nlohmann::json::array()},
        {"world", {{"lighting", {{"exposureEV100", 4.0}, {"lights", {
            {{"name", "Legacy manual"}, {"type", "point"}, {"intensity", 13.0},
                {"intensityUnit", "candela"}, {"position", {1.0, 2.0, 3.0}}}
        }}}}}}};
    writeTextFile(sidecar, legacy.dump(2));
    SceneDocument document;
    ASSERT_TRUE(document.load(path)) << document.documentWarning();
    const auto imported = document.lighting();
    ASSERT_EQ(imported.lights.size(), 5u);
    EXPECT_EQ(std::ranges::count_if(imported.lights,
        [](const auto& light) { return light.imported.has_value(); }), 4);
    const auto manual = std::ranges::find_if(imported.lights,
        [](const auto& light) { return !light.imported.has_value(); });
    ASSERT_NE(manual, imported.lights.end());
    EXPECT_EQ(manual->name, "Legacy manual");
    EXPECT_DOUBLE_EQ(manual->properties.intensity, 13.0);
    EXPECT_FLOAT_EQ(document.lighting().exposureEV100, 4.0f);
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(sidecar)) << document.documentWarning();
    EXPECT_EQ(document.lighting().lights.size(), 5u);
}

TEST(SceneEditing, ImportedglTFLightsKeepCompositeSourceIdentities)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "native_gltf_composite";
    const auto path = writeNativePunctualScene(directory);
    std::filesystem::remove(SceneDocument::sidecarPathForSource(path));
    const auto documentPath = directory / "native_world.metallic_scene.json";
    float4x4 mount = float4x4::Identity();
    mount.a03 = 50.0f;
    nlohmann::json matrix = nlohmann::json::array();
    for (float component : mount.a) { matrix.push_back(component); }
    const nlohmann::json manifest{
        {"version", 4}, {"sources", {
            {{"id", "a"}, {"path", path.filename().generic_string()}, {"enabled", true}},
            {{"id", "b"}, {"path", path.filename().generic_string()}, {"mountMatrix", matrix}, {"enabled", true}}
        }}, {"nodes", nlohmann::json::array()}};
    writeTextFile(documentPath, manifest.dump(2));
    SceneDocument document;
    ASSERT_TRUE(document.load(documentPath)) << document.documentWarning();
    auto settings = document.lighting();
    ASSERT_EQ(settings.lights.size(), 8u);
    for (int32_t node = 1; node <= 4; ++node) {
        const auto* a = findImportedLight(settings, "a", node);
        const auto* b = findImportedLight(settings, "b", node);
        ASSERT_NE(a, nullptr);
        ASSERT_NE(b, nullptr);
        EXPECT_NE(a->imported->object, b->imported->object);
        expectVec3(b->position, a->position + float3(50, 0, 0), "mounted same-path source light instance");
    }
    mount.a13 = 8.0f;
    ASSERT_TRUE(document.setSourceMountMatrix("b", mount));
    settings = document.lighting();
    const auto* pointA = findImportedLight(settings, "a", 2);
    const auto* pointB = findImportedLight(settings, "b", 2);
    ASSERT_NE(pointA, nullptr);
    ASSERT_NE(pointB, nullptr);
    expectVec3(pointB->position, pointA->position + float3(50, 8, 0), "source mount edit updates native snapshot");
    ASSERT_TRUE(document.setSourceEnabled("b", false));
    settings = document.lighting();
    ASSERT_EQ(settings.lights.size(), 8u);
    for (int32_t node = 1; node <= 4; ++node) {
        const auto* light = findImportedLight(settings, "b", node);
        ASSERT_NE(light, nullptr);
        EXPECT_TRUE(light->enabled) << "source visibility must not overwrite user-enabled state";
        const auto object = document.objectForSourceNode("b", node);
        ASSERT_TRUE(object);
        const auto& component = object.getComponent<LightComponent>();
        EXPECT_FALSE(document.lights()[static_cast<size_t>(component.renderLightIndex)].visible);
    }
    std::erase_if(settings.lights, [](const auto& light) {
        return light.imported && light.imported->sourceId == "a" && light.imported->sourceNodeIndex == 2;
    });
    ASSERT_TRUE(document.setLighting(settings));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(documentPath)) << document.documentWarning();
    settings = document.lighting();
    ASSERT_EQ(settings.lights.size(), 7u);
    EXPECT_EQ(findImportedLight(settings, "a", 2), nullptr);
    ASSERT_NE(findImportedLight(settings, "b", 2), nullptr);
    EXPECT_TRUE(findImportedLight(settings, "b", 2)->enabled);
    ASSERT_TRUE(document.setSourceEnabled("b", true));
    EXPECT_EQ(document.lighting().lights.size(), 7u);
}

TEST(SceneEditing, ImportedglTFLightsRejectStaleSettingsAndAtomicEdits)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "native_gltf_stale_settings";
    const auto firstPath = writeNativePunctualScene(directory / "first");
    const auto secondPath = writeNativePunctualScene(directory / "second");
    std::filesystem::remove(SceneDocument::sidecarPathForSource(firstPath));
    std::filesystem::remove(SceneDocument::sidecarPathForSource(secondPath));
    SceneDocument document;
    ASSERT_TRUE(document.load(firstPath)) << document.documentWarning();
    auto stale = document.lighting();
    ASSERT_EQ(stale.lights.size(), 4u);
    const uint64_t firstIdentity = document.resourceIdentity();
    stale.exposureEV100 = 6.0f;
    stale.lights[0].properties.intensity = 300.0;
    ASSERT_TRUE(document.load(secondPath)) << document.documentWarning();
    ASSERT_NE(document.resourceIdentity(), firstIdentity);
    const auto original = document.lighting();
    const uint64_t contentRevision = document.contentRevision();
    EXPECT_FALSE(document.setLighting(stale));
    EXPECT_FALSE(document.dirty());
    EXPECT_EQ(document.contentRevision(), contentRevision);
    EXPECT_FLOAT_EQ(document.lighting().exposureEV100, original.exposureEV100);
    ASSERT_EQ(document.lighting().lights.size(), original.lights.size());
    for (int32_t node = 1; node <= 4; ++node) {
        const auto* light = findImportedLight(document.lighting(), "main", node);
        const auto* expected = findImportedLight(original, "main", node);
        ASSERT_NE(light, nullptr);
        ASSERT_NE(expected, nullptr);
        expectLightProperties(light->properties, expected->properties, "stale native edit rejected");
        EXPECT_EQ(light->imported->sceneIdentity, document.resourceIdentity());
        const auto object = document.objectForNode(node);
        expectLightProperties(object.getComponent<LightComponent>().properties,
            expected->properties, "stale source component edit rejected");
    }

    auto invalid = original;
    for (auto& light : invalid.lights) {
        if (light.imported->sourceNodeIndex == 1) { light.properties.intensity = 45.0; }
        if (light.imported->sourceNodeIndex == 2) { light.properties.outerConeAngle += 0.1; }
    }
    // A point cone is finite and passes generic photometry validation, but is
    // incompatible with the source component. No earlier valid edit may leak.
    ASSERT_TRUE(validLightingSettings(invalid));
    EXPECT_FALSE(document.setLighting(invalid));
    EXPECT_FALSE(document.dirty());
    EXPECT_EQ(document.contentRevision(), contentRevision);
    const auto after = document.lighting();
    for (int32_t node = 1; node <= 4; ++node) {
        const auto* light = findImportedLight(after, "main", node);
        const auto* expected = findImportedLight(original, "main", node);
        ASSERT_NE(light, nullptr);
        ASSERT_NE(expected, nullptr);
        expectLightProperties(light->properties, expected->properties, "atomic native properties unchanged");
        const auto object = document.objectForNode(node);
        expectLightProperties(object.getComponent<LightComponent>().properties,
            expected->properties, "atomic source component properties unchanged");
    }
}

TEST(SceneEditing, ImportedglTFLightsKeepOrphansEditable)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto path = writeNativePunctualScene(prepareOutputDirectory() / "native_gltf_orphan");
    std::filesystem::remove(SceneDocument::sidecarPathForSource(path));
    SceneDocument document;
    ASSERT_TRUE(document.load(path)) << document.documentWarning();
    ASSERT_EQ(document.lighting().lights.size(), 4u);
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    nlohmann::json source;
    {
        std::ifstream stream(path, std::ios::binary);
        ASSERT_TRUE(stream.good());
        stream >> source;
    }
    // Remove only the final light node. Earlier source-node identities remain
    // stable, and the shared point definition still belongs to node 2.
    source["nodes"].erase(source["nodes"].size() - 1u);
    source["nodes"][0]["children"] = {1, 2, 3};
    writeTextFile(path, source.dump(2));
    ASSERT_TRUE(document.load(path)) << document.documentWarning();
    ASSERT_EQ(document.lights().size(), 3u);
    auto settings = document.lighting();
    ASSERT_EQ(settings.lights.size(), 4u);
    const auto* orphan = findImportedLight(settings, "main", 4);
    ASSERT_NE(orphan, nullptr);
    EXPECT_EQ(orphan->imported->sceneIdentity, 0u);
    EXPECT_EQ(orphan->imported->object, kNullSceneEntity);
    const float3 lastPosition = orphan->position;
    EXPECT_FALSE(document.documentWarning().empty());
    settings.exposureEV100 = 7.0f;
    for (auto& light : settings.lights) {
        if (light.imported->sourceNodeIndex == 2) { light.properties.intensity = 80.0; }
    }
    ASSERT_TRUE(document.setLighting(settings));
    auto edited = document.lighting();
    ASSERT_NE(findImportedLight(edited, "main", 4), nullptr);
    EXPECT_EQ(findImportedLight(edited, "main", 4)->imported->sceneIdentity, 0u);
    expectVec3(findImportedLight(edited, "main", 4)->position, lastPosition, "orphan keeps its last world pose");
    ASSERT_NE(findImportedLight(edited, "main", 2), nullptr);
    EXPECT_DOUBLE_EQ(findImportedLight(edited, "main", 2)->properties.intensity, 80.0);
    EXPECT_FLOAT_EQ(edited.exposureEV100, 7.0f);
    const auto object = document.objectForNode(2);
    EXPECT_DOUBLE_EQ(object.getComponent<LightComponent>().properties.intensity, 80.0);
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(path)) << document.documentWarning();
    EXPECT_EQ(document.lighting().lights.size(), 4u);
    EXPECT_FLOAT_EQ(document.lighting().exposureEV100, 7.0f);
    ASSERT_NE(findImportedLight(document.lighting(), "main", 4), nullptr);
    EXPECT_EQ(findImportedLight(document.lighting(), "main", 4)->imported->sceneIdentity, 0u);
}

TEST(SceneEditing, ComponentPropertyRoundTrip)
{
    using namespace metallic::scene_tests_detail;
    scene_editing_env_tests::testSceneDocumentPropertyRoundTrip(prepareOutputDirectory());
}

TEST(SceneEditing, CompositeDocumentRoundTrip)
{
    using namespace metallic::scene_tests_detail;
    scene_editing_env_tests::testCompositeSceneDocumentRoundTrip(prepareOutputDirectory());
}

TEST(SceneEditing, PrimitiveInstanceTransformRoundTrip)
{
    using namespace metallic::scene_tests_detail;
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "primitive_instance_offset";
    std::filesystem::create_directories(directory);
    const auto sourcePath = writeFullScene(directory);
    nlohmann::json source;
    {
        std::ifstream stream(sourcePath);
        ASSERT_TRUE(stream.good());
        stream >> source;
    }
    auto& primitives = source["meshes"][0]["primitives"];
    const auto sibling = primitives[0];
    primitives.push_back(sibling);
    writeTextFile(sourcePath, source.dump(2));

    const auto manifestPath = directory / "world.metallic_scene.json";
    writeTextFile(manifestPath, nlohmann::json{
        {"version", 4},
        {"sources", {{{"id", "main"}, {"path", "scene.gltf"}}}},
    }.dump(2));

    SceneDocument document;
    ASSERT_TRUE(document.load(manifestPath)) << document.lastLoadResult().error;
    ASSERT_EQ(document.renderNodes().size(), 2u);
    const auto owner = document.objectForSourceNode("main", 1);
    ASSERT_TRUE(owner);
    float4x4 ownerLocal = owner.getComponent<TransformComponent>().localMatrix;
    ownerLocal.a00 = 0.0f;
    ownerLocal.a10 = 2.0f;
    ownerLocal.a01 = -3.0f;
    ownerLocal.a11 = 0.0f;
    ASSERT_TRUE(document.setObjectLocalMatrix(owner.entity(), ownerLocal));

    const auto translation = [](const float4x4& matrix) {
        return float3(matrix.a03, matrix.a13, matrix.a23);
    };
    const uint64_t sceneRevision = document.transformRevision();
    const uint64_t siblingRevision = document.renderNodes()[1].transformRevision;
    const float3 targetPosition(8.0f, 6.0f, 3.0f);
    ASSERT_TRUE(document.setRenderNodeWorldPosition(0, targetPosition));
    ASSERT_GT(document.transformRevision(), sceneRevision);
    EXPECT_EQ(document.geometryTransformRevision(), document.transformRevision());
    EXPECT_EQ(document.renderNodes()[1].transformRevision, siblingRevision);
    expectVec3(document.renderNodes()[0].localOffset, float3(2.0f, -1.0f, 0.0f), "local offset");
    expectVec3(translation(document.renderNodes()[0].worldMatrix), targetPosition, "moved primitive");
    expectVec3(translation(document.renderNodes()[1].worldMatrix), float3(5.0f, 2.0f, 3.0f), "sibling");
    expectVec3(translation(owner.getComponent<TransformComponent>().worldMatrix),
        float3(5.0f, 2.0f, 3.0f), "owning node");
    expectVec3(document.bounds().max, float3(8.0f, 8.0f, 3.0f), "scene bounds");

    ownerLocal.a03 += 10.0f;
    ASSERT_TRUE(document.setObjectLocalMatrix(owner.entity(), ownerLocal));
    expectVec3(translation(document.renderNodes()[0].worldMatrix),
        float3(18.0f, 6.0f, 3.0f), "primitive follows the owning node");

    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    nlohmann::json sidecar;
    {
        std::ifstream stream(manifestPath);
        ASSERT_TRUE(stream.good());
        stream >> sidecar;
    }
    ASSERT_EQ(sidecar["nodes"].size(), 1u);
    ASSERT_EQ(sidecar["nodes"][0]["primitiveOffsets"].size(), 1u);
    EXPECT_FALSE(sidecar["nodes"][0].contains("primitiveTransforms"));
    ASSERT_TRUE(document.load(manifestPath)) << document.lastLoadResult().error;
    EXPECT_TRUE(document.documentWarning().empty()) << document.documentWarning();
    EXPECT_FALSE(document.dirty());
    ASSERT_EQ(document.renderNodes().size(), 2u);
    expectVec3(document.renderNodes()[0].localOffset, float3(2.0f, -1.0f, 0.0f), "legacy local offset");
    expectVec3(translation(document.renderNodes()[0].worldMatrix),
        float3(18.0f, 6.0f, 3.0f), "legacy primitive position");
    expectVec3(translation(document.renderNodes()[1].worldMatrix),
        float3(15.0f, 2.0f, 3.0f), "saved sibling position");

    const float4x4 siblingWorld = document.renderNodes()[1].worldMatrix;
    const uint64_t reloadedSiblingRevision = document.renderNodes()[1].transformRevision;
    float4x4 rotation;
    constexpr float angle = 0.5f;
    rotation.SetupByRotationX(angle);
    float4x4 scale;
    scale.SetupByScale(float3(2.0f, 0.5f, 3.0f));
    float4x4 worldTransform = rotation * scale;
    worldTransform.a03 = 18.0f;
    worldTransform.a13 = 6.0f;
    worldTransform.a23 = 3.0f;
    ASSERT_TRUE(document.setRenderNodeWorldTransform(0, worldTransform));
    EXPECT_TRUE(document.dirty());
    EXPECT_TRUE(matrixNearlyEqual(document.renderNodes()[0].worldMatrix, worldTransform, 0.00001f));
    EXPECT_TRUE(document.renderNodes()[1].worldMatrix == siblingWorld);
    EXPECT_EQ(document.renderNodes()[1].transformRevision, reloadedSiblingRevision);
    EXPECT_EQ(document.geometryTransformRevision(), document.transformRevision());
    expectVec3(document.bounds().max, float3(20.0f, 6.0f + 0.5f * std::cos(angle),
        3.0f + 0.5f * std::sin(angle)), "rotated and scaled scene bounds");

    const float4x4 localTransform = document.renderNodes()[0].localTransform;
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(manifestPath)) << document.lastLoadResult().error;
    EXPECT_TRUE(document.documentWarning().empty()) << document.documentWarning();
    EXPECT_FALSE(document.dirty());
    EXPECT_TRUE(document.renderNodes()[0].localTransform == localTransform);
    EXPECT_TRUE(matrixNearlyEqual(document.renderNodes()[0].worldMatrix, worldTransform, 0.00001f));
    EXPECT_TRUE(document.renderNodes()[1].localTransform == float4x4::Identity());

    const uint64_t revertedRevision = document.transformRevision();
    float4x4 rejected = float4x4::Identity();
    rejected.a22 = 0.0f;
    EXPECT_FALSE(document.setRenderNodeLocalTransform(0, rejected));
    rejected = worldTransform;
    rejected.a30 = 0.125f;
    EXPECT_FALSE(document.setRenderNodeWorldTransform(0, rejected));
    EXPECT_FALSE(document.setRenderNodeWorldTransform(0, document.renderNodes()[0].worldMatrix));
    EXPECT_EQ(document.transformRevision(), revertedRevision);
    EXPECT_FALSE(document.dirty());

    ASSERT_TRUE(document.setRenderNodeLocalOffset(0, float3(0.0f, 0.0f, 0.0f)));
    float4x4 localWithoutTranslation = localTransform;
    localWithoutTranslation.a03 = 0.0f;
    localWithoutTranslation.a13 = 0.0f;
    localWithoutTranslation.a23 = 0.0f;
    EXPECT_TRUE(document.renderNodes()[0].localTransform == localWithoutTranslation);
    ASSERT_TRUE(document.setRenderNodeLocalTransform(0, float4x4::Identity()));
    EXPECT_TRUE(document.dirty());
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(manifestPath)) << document.lastLoadResult().error;
    ASSERT_EQ(document.renderNodes().size(), 2u);
    EXPECT_TRUE(matrixNearlyEqual(document.renderNodes()[0].worldMatrix, document.renderNodes()[1].worldMatrix));

    const auto reloadedOwner = document.objectForSourceNode("main", 1);
    ownerLocal.a10 = 0.0f;
    ASSERT_TRUE(document.setObjectLocalMatrix(reloadedOwner.entity(), ownerLocal));
    const uint64_t singularRevision = document.transformRevision();
    EXPECT_FALSE(document.setRenderNodeWorldPosition(0, targetPosition));
    EXPECT_FALSE(document.setRenderNodeWorldTransform(0, worldTransform));
    EXPECT_EQ(document.transformRevision(), singularRevision);
    expectVec3(document.renderNodes()[0].localOffset,
        float3(0.0f, 0.0f, 0.0f), "offset after rejected singular owner");
}

TEST(SceneEditing, CompositeDocumentValidation)
{
    using namespace metallic::scene_tests_detail;
    scene_editing_env_tests::testCompositeSceneDocumentValidation(prepareOutputDirectory());
}

TEST(SceneEditing, PickerBVH)
{
    using namespace metallic::scene_tests_detail;
    scene_editing_env_tests::testScenePickerBvh(prepareOutputDirectory());
}

