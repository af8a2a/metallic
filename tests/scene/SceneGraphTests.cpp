#include "Runtime/Scene/SceneGraph.h"
#include "Runtime/Scene/SceneLoader.h"
#include "Runtime/Scene/ScenePicker.h"
#include "Runtime/Scene/USDColorManagement.h"
#include "Runtime/Render/Core/OpenEXRColor.h"
#include "Runtime/Render/Environment/OpenEXRDecode.h"
#include "Runtime/Task/TaskSystem.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace metallic::scene {
namespace {

struct TestComponent {
    int value = 0;
    std::string label;
};

static_assert(std::same_as<
    decltype(std::declval<SceneObject>().getComponent<TransformComponent>()),
    const TransformComponent&>);
static_assert(std::same_as<
    decltype(std::declval<SceneObject>().tryGetComponent<RelationshipComponent>()),
    const RelationshipComponent*>);
static_assert(std::same_as<
    decltype(std::declval<SceneObject>().getComponent<TestComponent>()),
    TestComponent&>);

float4x4 translationMatrix(const float3& translation)
{
    float4x4 matrix;
    matrix.SetupByTranslation(translation);
    return matrix;
}

float4x4 rotationZMatrix(float angle)
{
    float4x4 matrix;
    matrix.SetupByRotationZ(angle);
    return matrix;
}

void expectMatrixNear(const float4x4& actual, const float4x4& expected)
{
    for (size_t index = 0; index < 16; ++index) {
        EXPECT_NEAR(actual.a[index], expected.a[index], 0.00001f)
            << "matrix element " << index;
    }
}

bool hasChild(const RelationshipComponent& relationship, SceneEntity child)
{
    return std::find(
               relationship.children.begin(),
               relationship.children.end(),
               child) != relationship.children.end();
}

TEST(SceneGraph, ComponentLifecycle)
{
    SceneGraph graph;
    SceneObject object = graph.createObject("Object", 0);

    ASSERT_TRUE(object);
    const uint64_t revisionBeforeRename = graph.structuralRevision();
    EXPECT_TRUE(graph.setName(object.entity(), "Renamed Object"));
    EXPECT_EQ(object.getComponent<TagComponent>().name, "Renamed Object");
    EXPECT_GT(graph.structuralRevision(), revisionBeforeRename);
    EXPECT_FALSE(graph.setName(object.entity(), "Renamed Object"));
    EXPECT_FALSE(object.hasComponent<TestComponent>());
    EXPECT_EQ(object.tryGetComponent<TestComponent>(), nullptr);
    const uint64_t revisionBeforeAdd = graph.structuralRevision();

    TestComponent& added = object.addComponent<TestComponent>(TestComponent{
        .value = 7,
        .label = "added",
    });
    EXPECT_EQ(added.value, 7);
    EXPECT_EQ(added.label, "added");
    EXPECT_GT(graph.structuralRevision(), revisionBeforeAdd);
    EXPECT_TRUE(object.hasComponent<TestComponent>());
    EXPECT_EQ(object.getComponent<TestComponent>().value, 7);
    ASSERT_NE(object.tryGetComponent<TestComponent>(), nullptr);
    EXPECT_EQ(object.tryGetComponent<TestComponent>()->label, "added");

    const uint64_t revisionBeforeReplace = graph.structuralRevision();
    TestComponent& replaced = object.addOrReplaceComponent<TestComponent>(TestComponent{
        .value = 19,
        .label = "replaced",
    });
    EXPECT_EQ(replaced.value, 19);
    EXPECT_EQ(object.getComponent<TestComponent>().label, "replaced");
    EXPECT_GT(graph.structuralRevision(), revisionBeforeReplace);

    const SceneGraph& constGraph = graph;
    const ConstSceneObject constObject = constGraph.object(object.entity());
    ASSERT_TRUE(constObject);
    ASSERT_NE(constObject.tryGetComponent<TestComponent>(), nullptr);
    EXPECT_EQ(constObject.getComponent<TestComponent>().value, 19);

    const uint64_t revisionBeforeRemove = graph.structuralRevision();
    EXPECT_TRUE(object.removeComponent<TestComponent>());
    EXPECT_GT(graph.structuralRevision(), revisionBeforeRemove);
    EXPECT_FALSE(object.hasComponent<TestComponent>());
    EXPECT_EQ(object.tryGetComponent<TestComponent>(), nullptr);
    EXPECT_FALSE(object.removeComponent<TestComponent>());
}

TEST(SceneGraph, HierarchyMutation)
{
    SceneGraph graph;
    const SceneObject firstParent = graph.createObject("First Parent", 0);
    const SceneObject secondParent = graph.createObject("Second Parent", 1);
    const SceneObject child = graph.createObject("Child", 2);

    ASSERT_TRUE(graph.setParent(child.entity(), firstParent.entity()));
    EXPECT_EQ(
        child.getComponent<RelationshipComponent>().parent,
        firstParent.entity());
    EXPECT_TRUE(hasChild(
        firstParent.getComponent<RelationshipComponent>(),
        child.entity()));

    ASSERT_TRUE(graph.setParent(child.entity(), secondParent.entity()));
    EXPECT_EQ(
        child.getComponent<RelationshipComponent>().parent,
        secondParent.entity());
    EXPECT_FALSE(hasChild(
        firstParent.getComponent<RelationshipComponent>(),
        child.entity()));
    EXPECT_TRUE(hasChild(
        secondParent.getComponent<RelationshipComponent>(),
        child.entity()));

    ASSERT_TRUE(graph.unsetParent(child.entity()));
    EXPECT_EQ(
        child.getComponent<RelationshipComponent>().parent,
        kNullSceneEntity);
    EXPECT_FALSE(hasChild(
        secondParent.getComponent<RelationshipComponent>(),
        child.entity()));

    EXPECT_FALSE(graph.setParent(firstParent.entity(), firstParent.entity()));

    ASSERT_TRUE(graph.setParent(child.entity(), firstParent.entity()));
    EXPECT_FALSE(graph.setParent(firstParent.entity(), child.entity()));
    EXPECT_EQ(
        firstParent.getComponent<RelationshipComponent>().parent,
        kNullSceneEntity);
    EXPECT_EQ(
        child.getComponent<RelationshipComponent>().parent,
        firstParent.entity());
}

TEST(SceneGraph, TransformAndVisibilityPropagation)
{
    SceneGraph graph;
    const SceneObject parent = graph.createObject("Parent", 0);
    const SceneObject child = graph.createObject("Child", 1);
    ASSERT_TRUE(graph.setParent(child.entity(), parent.entity()));

    ASSERT_TRUE(graph.setLocalMatrix(
        parent.entity(),
        translationMatrix(float3(2.0f, 3.0f, 4.0f))));
    ASSERT_TRUE(graph.setLocalMatrix(
        child.entity(),
        translationMatrix(float3(5.0f, 0.0f, 0.0f))));
    ASSERT_TRUE(graph.updateTransforms());

    const TransformComponent& parentTransform =
        parent.getComponent<TransformComponent>();
    const TransformComponent& childTransform =
        child.getComponent<TransformComponent>();
    EXPECT_FLOAT_EQ(parentTransform.worldMatrix.a03, 2.0f);
    EXPECT_FLOAT_EQ(parentTransform.worldMatrix.a13, 3.0f);
    EXPECT_FLOAT_EQ(parentTransform.worldMatrix.a23, 4.0f);
    EXPECT_FLOAT_EQ(childTransform.worldMatrix.a03, 7.0f);
    EXPECT_FLOAT_EQ(childTransform.worldMatrix.a13, 3.0f);
    EXPECT_FLOAT_EQ(childTransform.worldMatrix.a23, 4.0f);
    EXPECT_EQ(parentTransform.transformRevision, graph.transformRevision());
    EXPECT_EQ(childTransform.transformRevision, graph.transformRevision());

    float4x4 editedChildWorld = childTransform.worldMatrix;
    editedChildWorld.a03 = 12.0f;
    editedChildWorld.a13 = 8.0f;
    ASSERT_TRUE(graph.setWorldMatrix(child.entity(), editedChildWorld));
    ASSERT_TRUE(graph.updateTransforms());
    EXPECT_FLOAT_EQ(child.getComponent<TransformComponent>().localMatrix.a03, 10.0f);
    EXPECT_FLOAT_EQ(child.getComponent<TransformComponent>().localMatrix.a13, 5.0f);
    EXPECT_FLOAT_EQ(child.getComponent<TransformComponent>().worldMatrix.a03, 12.0f);
    EXPECT_FLOAT_EQ(child.getComponent<TransformComponent>().worldMatrix.a13, 8.0f);

    const uint64_t visibilityRevisionBeforeHide = graph.visibilityRevision();
    const uint64_t structuralRevisionBeforeHide = graph.structuralRevision();
    const uint64_t transformRevisionBeforeHide = graph.transformRevision();
    ASSERT_TRUE(graph.setVisible(parent.entity(), false));
    EXPECT_EQ(graph.visibilityRevision(), visibilityRevisionBeforeHide + 1u);
    EXPECT_EQ(graph.structuralRevision(), structuralRevisionBeforeHide);
    EXPECT_EQ(graph.transformRevision(), transformRevisionBeforeHide);
    EXPECT_FALSE(graph.setVisible(parent.entity(), false));
    EXPECT_EQ(graph.visibilityRevision(), visibilityRevisionBeforeHide + 1u);
    ASSERT_TRUE(graph.updateTransforms());
    EXPECT_EQ(graph.visibilityRevision(), visibilityRevisionBeforeHide + 1u);
    const VisibilityComponent& hiddenParent =
        parent.getComponent<VisibilityComponent>();
    const VisibilityComponent& hiddenChild =
        child.getComponent<VisibilityComponent>();
    EXPECT_FALSE(hiddenParent.localVisible);
    EXPECT_FALSE(hiddenParent.worldVisible);
    EXPECT_TRUE(hiddenChild.localVisible);
    EXPECT_FALSE(hiddenChild.worldVisible);

    const uint64_t visibilityRevisionBeforeChildHide = graph.visibilityRevision();
    ASSERT_TRUE(graph.setVisible(parent.entity(), true));
    ASSERT_TRUE(graph.setVisible(child.entity(), false));
    EXPECT_EQ(graph.visibilityRevision(), visibilityRevisionBeforeChildHide + 2u);
    EXPECT_EQ(graph.structuralRevision(), structuralRevisionBeforeHide);
    EXPECT_EQ(graph.transformRevision(), transformRevisionBeforeHide);
    ASSERT_TRUE(graph.updateTransforms());
    EXPECT_TRUE(parent.getComponent<VisibilityComponent>().worldVisible);
    EXPECT_FALSE(child.getComponent<VisibilityComponent>().localVisible);
    EXPECT_FALSE(child.getComponent<VisibilityComponent>().worldVisible);

    float4x4 singularParent = parent.getComponent<TransformComponent>().localMatrix;
    singularParent.a00 = 0.0f;
    ASSERT_TRUE(graph.setLocalMatrix(parent.entity(), singularParent));
    ASSERT_TRUE(graph.updateTransforms());
    EXPECT_FALSE(graph.setWorldMatrix(child.entity(), editedChildWorld));
}

TEST(SceneGraph, WorldMatrixUsesColumnVectorComposition)
{
    SceneGraph graph;
    const SceneObject parent = graph.createObject("Parent", 0);
    const SceneObject child = graph.createObject("Child", 1);
    ASSERT_TRUE(graph.setParent(child.entity(), parent.entity()));

    const float4x4 parentLocal =
        translationMatrix(float3(3.0f, 4.0f, 0.0f)) *
        rotationZMatrix(1.57079632679f);
    const float4x4 childLocal = translationMatrix(float3(2.0f, 0.0f, 0.0f));
    ASSERT_TRUE(graph.setLocalMatrix(parent.entity(), parentLocal));
    ASSERT_TRUE(graph.setLocalMatrix(child.entity(), childLocal));
    ASSERT_TRUE(graph.updateTransforms());

    const TransformComponent& childTransform =
        child.getComponent<TransformComponent>();
    expectMatrixNear(childTransform.worldMatrix, parentLocal * childLocal);
    EXPECT_NEAR(childTransform.worldMatrix.a03, 3.0f, 0.00001f);
    EXPECT_NEAR(childTransform.worldMatrix.a13, 6.0f, 0.00001f);

    const float4x4 desiredWorld =
        translationMatrix(float3(-4.0f, 8.0f, 2.0f)) *
        rotationZMatrix(-0.35f);
    float4x4 inverseParent = parentLocal;
    inverseParent.Invert();
    const float4x4 expectedLocal = inverseParent * desiredWorld;
    const uint64_t revisionBeforeEdit = graph.transformRevision();

    ASSERT_TRUE(graph.setWorldMatrix(child.entity(), desiredWorld));
    EXPECT_EQ(graph.transformRevision(), revisionBeforeEdit + 1u);
    EXPECT_TRUE(child.getComponent<TransformComponent>().dirty);
    expectMatrixNear(
        child.getComponent<TransformComponent>().localMatrix,
        expectedLocal);
    ASSERT_TRUE(graph.updateTransforms());
    EXPECT_FALSE(child.getComponent<TransformComponent>().dirty);
    expectMatrixNear(
        child.getComponent<TransformComponent>().worldMatrix,
        desiredWorld);
}

TEST(SceneGraph, WorldMatrixUsesCurrentHierarchyAndActiveRoot)
{
    SceneGraph graph;
    const SceneObject parent = graph.createObject("Parent", 0);
    const SceneObject child = graph.createObject("Child", 1);
    ASSERT_TRUE(graph.setParent(child.entity(), parent.entity()));
    ASSERT_TRUE(graph.setLocalMatrix(
        parent.entity(),
        translationMatrix(float3(10.0f, 0.0f, 0.0f))));
    ASSERT_TRUE(graph.setLocalMatrix(
        child.entity(),
        translationMatrix(float3(2.0f, 0.0f, 0.0f))));
    ASSERT_TRUE(graph.updateTransforms());
    EXPECT_NEAR(
        child.getComponent<TransformComponent>().worldMatrix.a03,
        12.0f,
        0.00001f);

    const std::array childRoot{child.entity()};
    ASSERT_TRUE(graph.setRoots(std::span<const SceneEntity>(childRoot)));
    ASSERT_TRUE(graph.updateTransforms());
    EXPECT_TRUE(child.hasComponent<RootComponent>());
    EXPECT_EQ(
        child.getComponent<RelationshipComponent>().parent,
        parent.entity());
    EXPECT_NEAR(
        child.getComponent<TransformComponent>().worldMatrix.a03,
        2.0f,
        0.00001f);

    const float4x4 desiredWorld = translationMatrix(float3(7.0f, 1.0f, 0.0f));
    ASSERT_TRUE(graph.setWorldMatrix(child.entity(), desiredWorld));
    expectMatrixNear(
        child.getComponent<TransformComponent>().localMatrix,
        desiredWorld);
    ASSERT_TRUE(graph.updateTransforms());
    expectMatrixNear(
        child.getComponent<TransformComponent>().worldMatrix,
        desiredWorld);
}

TEST(SceneGraph, WorldMatrixRejectsNonFiniteAndCurrentSingularParent)
{
    SceneGraph graph;
    const SceneObject parent = graph.createObject("Parent", 0);
    const SceneObject child = graph.createObject("Child", 1);
    ASSERT_TRUE(graph.setParent(child.entity(), parent.entity()));
    graph.updateTransforms();

    const TransformComponent beforeRejectedEdit =
        child.getComponent<TransformComponent>();
    const uint64_t revisionBeforeRejectedEdit = graph.transformRevision();
    float4x4 nonFiniteLocal = beforeRejectedEdit.localMatrix;
    nonFiniteLocal.a00 = std::numeric_limits<float>::quiet_NaN();
    float4x4 nonFiniteWorld = beforeRejectedEdit.worldMatrix;
    nonFiniteWorld.a03 = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(graph.setLocalMatrix(child.entity(), nonFiniteLocal));
    EXPECT_FALSE(graph.setWorldMatrix(child.entity(), nonFiniteWorld));
    EXPECT_EQ(graph.transformRevision(), revisionBeforeRejectedEdit);
    EXPECT_FALSE(child.getComponent<TransformComponent>().dirty);
    expectMatrixNear(
        child.getComponent<TransformComponent>().localMatrix,
        beforeRejectedEdit.localMatrix);

    float4x4 singularParent = float4x4::Identity();
    singularParent.a00 = 0.0f;
    ASSERT_TRUE(graph.setLocalMatrix(parent.entity(), singularParent));
    const uint64_t revisionAfterParentEdit = graph.transformRevision();
    ASSERT_TRUE(child.getComponent<TransformComponent>().dirty);
    EXPECT_FALSE(graph.setWorldMatrix(
        child.entity(),
        translationMatrix(float3(3.0f, 2.0f, 1.0f))));
    EXPECT_EQ(graph.transformRevision(), revisionAfterParentEdit);
    EXPECT_TRUE(child.getComponent<TransformComponent>().dirty);
    expectMatrixNear(
        child.getComponent<TransformComponent>().localMatrix,
        beforeRejectedEdit.localMatrix);
}

TEST(SceneGraph, ResetRevisionsPreservesDirtyState)
{
    SceneGraph graph;
    const SceneObject generated = graph.createObject("Generated");
    generated.addComponent<GeneratedComponent>();
    ASSERT_TRUE(graph.setLocalMatrix(
        generated.entity(),
        translationMatrix(float3(4.0f, 5.0f, 6.0f))));
    ASSERT_TRUE(graph.setVisible(generated.entity(), false));
    ASSERT_TRUE(generated.getComponent<TransformComponent>().dirty);
    ASSERT_GT(graph.transformRevision(), 0u);
    ASSERT_GT(graph.structuralRevision(), 0u);
    ASSERT_GT(graph.visibilityRevision(), 0u);

    graph.resetRevisions();

    EXPECT_EQ(graph.transformRevision(), 0u);
    EXPECT_EQ(graph.structuralRevision(), 0u);
    EXPECT_EQ(graph.visibilityRevision(), 0u);
    EXPECT_EQ(generated.getComponent<TransformComponent>().transformRevision, 0u);
    EXPECT_TRUE(generated.getComponent<TransformComponent>().dirty);
    EXPECT_TRUE(generated.hasComponent<GeneratedComponent>());
    ASSERT_TRUE(graph.updateTransforms());
    EXPECT_FALSE(generated.getComponent<TransformComponent>().dirty);
    EXPECT_EQ(generated.getComponent<TransformComponent>().transformRevision, 0u);
    EXPECT_NEAR(
        generated.getComponent<TransformComponent>().worldMatrix.a03,
        4.0f,
        0.00001f);
}

TEST(SceneGraph, ActiveRoots)
{
    SceneGraph graph;
    const SceneObject root = graph.createObject("Root", 0);
    const SceneObject child = graph.createObject("Child", 1);
    const SceneObject grandchild = graph.createObject("Grandchild", 2);
    const SceneObject inactive = graph.createObject("Inactive", 3);
    ASSERT_TRUE(graph.setParent(child.entity(), root.entity()));
    ASSERT_TRUE(graph.setParent(grandchild.entity(), child.entity()));

    const std::array overlappingRoots{grandchild.entity(), root.entity()};
    EXPECT_FALSE(graph.setRoots(std::span<const SceneEntity>(overlappingRoots)));

    const std::array firstRoots{root.entity()};
    ASSERT_TRUE(graph.setRoots(std::span<const SceneEntity>(firstRoots)));
    EXPECT_TRUE(root.hasComponent<RootComponent>());
    EXPECT_TRUE(root.hasComponent<ActiveSceneComponent>());
    EXPECT_TRUE(child.hasComponent<ActiveSceneComponent>());
    EXPECT_TRUE(grandchild.hasComponent<ActiveSceneComponent>());
    EXPECT_FALSE(inactive.hasComponent<ActiveSceneComponent>());

    const std::array secondRoots{inactive.entity()};
    ASSERT_TRUE(graph.setRoots(std::span<const SceneEntity>(secondRoots)));
    EXPECT_FALSE(root.hasComponent<RootComponent>());
    EXPECT_FALSE(root.hasComponent<ActiveSceneComponent>());
    EXPECT_FALSE(child.hasComponent<ActiveSceneComponent>());
    EXPECT_FALSE(grandchild.hasComponent<ActiveSceneComponent>());
    EXPECT_TRUE(inactive.hasComponent<RootComponent>());
    EXPECT_TRUE(inactive.hasComponent<ActiveSceneComponent>());
    ASSERT_EQ(graph.roots().size(), 1u);
    EXPECT_EQ(graph.roots().front(), inactive.entity());
}

TEST(SceneGraph, RecursiveDestroyAndStaleHandle)
{
    SceneGraph graph;
    const SceneObject root = graph.createObject("Root", 0);
    const SceneObject child = graph.createObject("Child", 1);
    const SceneObject grandchild = graph.createObject("Grandchild", 2);
    ASSERT_TRUE(graph.setParent(child.entity(), root.entity()));
    ASSERT_TRUE(graph.setParent(grandchild.entity(), child.entity()));

    const SceneEntity staleChildEntity = child.entity();
    const SceneEntity staleGrandchildEntity = grandchild.entity();
    ASSERT_TRUE(graph.destroyObject(child.entity()));
    EXPECT_TRUE(root);
    EXPECT_FALSE(child);
    EXPECT_FALSE(grandchild);
    EXPECT_FALSE(graph.object(staleChildEntity));
    EXPECT_FALSE(graph.object(staleGrandchildEntity));
    EXPECT_FALSE(graph.objectFromSourceNode(1));
    EXPECT_FALSE(graph.objectFromSourceNode(2));
    EXPECT_TRUE(root.getComponent<RelationshipComponent>().children.empty());

    const SceneObject replacement = graph.createObject("Replacement", 1);
    ASSERT_TRUE(replacement);
    EXPECT_NE(replacement.entity(), staleChildEntity);
    EXPECT_FALSE(child);

    ASSERT_TRUE(graph.destroyObject(root.entity()));
    EXPECT_FALSE(root);
    ASSERT_TRUE(graph.destroyObject(replacement.entity()));
    EXPECT_TRUE(graph.roots().empty());
}

TEST(SceneGraph, MovePreservesRegistryAndSourceMapping)
{
    SceneGraph source;
    const uint64_t sourceLifetime = source.lifetimeRevision();
    const SceneObject root = source.createObject("Root", 0);
    const SceneObject child = source.createObject("Child", 1);
    child.addComponent<TestComponent>(TestComponent{
        .value = 41,
        .label = "preserved",
    });
    ASSERT_TRUE(source.setParent(child.entity(), root.entity()));
    ASSERT_TRUE(source.setVisible(child.entity(), false));
    ASSERT_TRUE(source.updateTransforms());
    const uint64_t sourceVisibilityRevision = source.visibilityRevision();
    const SceneEntity rootEntity = root.entity();
    const SceneEntity childEntity = child.entity();

    SceneGraph moveConstructed(std::move(source));
    EXPECT_NE(moveConstructed.lifetimeRevision(), sourceLifetime);
    EXPECT_NE(source.lifetimeRevision(), sourceLifetime);
    EXPECT_EQ(moveConstructed.visibilityRevision(), sourceVisibilityRevision);
    EXPECT_EQ(source.visibilityRevision(), 0u);
    EXPECT_FALSE(root);
    EXPECT_FALSE(child);
    const SceneObject reusedSource = source.createObject("Reused Source", 0);
    ASSERT_TRUE(reusedSource);
    EXPECT_FALSE(root);
    EXPECT_FALSE(child);
    const SceneObject movedRoot = moveConstructed.objectFromSourceNode(0);
    const SceneObject movedChild = moveConstructed.objectFromSourceNode(1);
    ASSERT_TRUE(movedRoot);
    ASSERT_TRUE(movedChild);
    EXPECT_EQ(movedRoot.entity(), rootEntity);
    EXPECT_EQ(movedChild.entity(), childEntity);
    EXPECT_EQ(
        movedChild.getComponent<RelationshipComponent>().parent,
        rootEntity);
    EXPECT_EQ(movedChild.getComponent<TestComponent>().value, 41);
    EXPECT_TRUE(movedRoot.hasComponent<RootComponent>());
    EXPECT_TRUE(movedChild.hasComponent<ActiveSceneComponent>());
    EXPECT_FALSE(movedChild.getComponent<VisibilityComponent>().localVisible);
    EXPECT_FALSE(movedChild.getComponent<VisibilityComponent>().worldVisible);

    SceneGraph moveAssigned;
    const uint64_t assignmentTargetLifetime = moveAssigned.lifetimeRevision();
    const SceneObject replacedObject = moveAssigned.createObject("Replaced", 0);
    ASSERT_TRUE(replacedObject);
    moveAssigned = std::move(moveConstructed);
    EXPECT_NE(moveAssigned.lifetimeRevision(), assignmentTargetLifetime);
    EXPECT_EQ(moveAssigned.visibilityRevision(), sourceVisibilityRevision);
    EXPECT_EQ(moveConstructed.visibilityRevision(), 0u);
    EXPECT_FALSE(replacedObject);
    EXPECT_THROW(replacedObject.getComponent<TagComponent>(), std::logic_error);
    EXPECT_THROW(
        replacedObject.addOrReplaceComponent<TestComponent>(TestComponent{}),
        std::logic_error);
    EXPECT_FALSE(movedRoot);
    EXPECT_FALSE(movedChild);
    const SceneObject assignedRoot = moveAssigned.objectFromSourceNode(0);
    const SceneObject assignedChild = moveAssigned.objectFromSourceNode(1);
    ASSERT_TRUE(assignedRoot);
    ASSERT_TRUE(assignedChild);
    EXPECT_EQ(assignedRoot.entity(), rootEntity);
    EXPECT_EQ(assignedChild.entity(), childEntity);
    EXPECT_EQ(assignedChild.getComponent<TestComponent>().label, "preserved");
    ASSERT_EQ(moveAssigned.roots().size(), 1u);
    EXPECT_EQ(moveAssigned.roots().front(), rootEntity);

    const SceneObject reusedMoveSource = moveConstructed.createObject(
        "Reused Move Source",
        0);
    ASSERT_TRUE(reusedMoveSource);
    EXPECT_TRUE(assignedRoot);
    EXPECT_TRUE(assignedChild);

    const uint64_t lifetimeBeforeSelfMove = moveAssigned.lifetimeRevision();
    moveAssigned = std::move(moveAssigned);
    EXPECT_EQ(moveAssigned.lifetimeRevision(), lifetimeBeforeSelfMove);
    EXPECT_TRUE(assignedRoot);
    EXPECT_TRUE(assignedChild);
}

TEST(SceneGraph, Clear)
{
    SceneGraph graph;
    const SceneObject root = graph.createObject("Root", 0);
    const SceneObject child = graph.createObject("Child", 1);
    const SceneObject generated = graph.createObject("Generated");
    generated.addComponent<GeneratedComponent>();
    ASSERT_TRUE(graph.setParent(child.entity(), root.entity()));
    ASSERT_TRUE(graph.setVisible(child.entity(), false));
    ASSERT_GT(graph.visibilityRevision(), 0u);
    const uint64_t lifetimeBeforeClear = graph.lifetimeRevision();

    graph.clear();

    const SceneObject replacement = graph.createObject("Replacement", 0);
    ASSERT_TRUE(replacement);
    EXPECT_THROW(root.getComponent<TagComponent>(), std::logic_error);
    EXPECT_THROW(root.addComponent<TestComponent>(), std::logic_error);
    EXPECT_FALSE(replacement.hasComponent<TestComponent>());

    EXPECT_NE(graph.lifetimeRevision(), lifetimeBeforeClear);
    EXPECT_EQ(graph.visibilityRevision(), 0u);
    EXPECT_EQ(graph.size(), 1u);
    EXPECT_EQ(graph.sourceNodeCount(), 1u);
    ASSERT_EQ(graph.roots().size(), 1u);
    EXPECT_EQ(graph.roots().front(), replacement.entity());
    EXPECT_FALSE(root);
    EXPECT_FALSE(child);
    EXPECT_FALSE(generated);
    EXPECT_EQ(graph.objectFromSourceNode(0), replacement);
    EXPECT_FALSE(graph.objectFromSourceNode(1));
}

TEST(ScenePickResult, HitUsesObjectIdentityWithoutSourceNode)
{
    SceneGraph graph;
    const SceneObject object = graph.createObject("Runtime Object");
    ASSERT_TRUE(object);
    EXPECT_FALSE(object.hasComponent<SourceNodeComponent>());

    const ScenePickResult objectHit{
        .object = object.entity(),
        .renderNodeIndex = 0,
        .renderPrimitiveIndex = 0,
    };
    EXPECT_TRUE(objectHit.hit());

    const ScenePickResult legacyNodeOnly{
        .nodeIndex = 0,
        .renderNodeIndex = 0,
        .renderPrimitiveIndex = 0,
    };
    EXPECT_FALSE(legacyNodeOnly.hit());
    EXPECT_FALSE(ScenePickResult{}.hit());
}

struct ScopedTempDirectory {
    std::filesystem::path path;
    explicit ScopedTempDirectory(const char* name)
        : path(std::filesystem::temp_directory_path() /
               (std::string("metallic_") + name + "_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
    {
        std::filesystem::create_directories(path);
    }
    ~ScopedTempDirectory()
    {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

uint16_t floatToIEEEHalf(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) { return static_cast<uint16_t>(sign); }
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | ((mant + (1u << (shift - 1u))) >> shift));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | ((mant + 0x1000u) >> 13u));
}

struct SyntheticEXRChannel {
    std::string name;
    bool halfPrecision = false;
    std::vector<float> values; // width * height in row-major order
};

struct SyntheticEXROptions {
    std::optional<metallic::render::color::EXRChromaticities> chromaticities;
    std::optional<float> whiteLuminance;
    std::optional<int32_t> acesImageContainerFlag;
    std::optional<std::string> ocioColorSpace;
    bool corruptChromaticitiesType = false;
};

std::vector<uint8_t> buildUncompressedScanlineEXR(
    uint32_t width,
    uint32_t height,
    std::vector<SyntheticEXRChannel> channels,
    const SyntheticEXROptions& options = {})
{
    std::sort(channels.begin(), channels.end(),
        [](const SyntheticEXRChannel& a, const SyntheticEXRChannel& b) { return a.name < b.name; });

    std::vector<uint8_t> out;
    const auto appendBytes = [&](const void* ptr, size_t len) {
        const auto* b = static_cast<const uint8_t*>(ptr);
        out.insert(out.end(), b, b + len);
    };
    const auto appendU8 = [&](uint8_t v) { out.push_back(v); };
    const auto appendI32 = [&](int32_t v) { appendBytes(&v, sizeof(v)); };
    const auto appendU32 = [&](uint32_t v) { appendBytes(&v, sizeof(v)); };
    const auto appendU64 = [&](uint64_t v) { appendBytes(&v, sizeof(v)); };
    const auto appendF32 = [&](float v) { appendBytes(&v, sizeof(v)); };
    const auto appendCString = [&](const std::string& s) {
        appendBytes(s.data(), s.size());
        appendU8(0);
    };
    const auto appendAttr = [&](const std::string& name, const std::string& type, const std::vector<uint8_t>& payload) {
        appendCString(name);
        appendCString(type);
        appendI32(static_cast<int32_t>(payload.size()));
        appendBytes(payload.data(), payload.size());
    };

    // Magic + single-part scanline version 2
    const uint8_t magic[4] = {0x76u, 0x2fu, 0x31u, 0x01u};
    appendBytes(magic, sizeof(magic));
    appendU32(2u);

    // Optional attributes
    if (options.acesImageContainerFlag.has_value()) {
        std::vector<uint8_t> payload(4);
        const int32_t flag = *options.acesImageContainerFlag;
        std::memcpy(payload.data(), &flag, 4);
        appendAttr("acesImageContainerFlag", "int", payload);
    }

    // Required: channels (chlist)
    {
        std::vector<uint8_t> payload;
        for (const auto& ch : channels) {
            payload.insert(payload.end(), ch.name.begin(), ch.name.end());
            payload.push_back(0);
            const int32_t pixelType = ch.halfPrecision ? 1 : 2;
            const uint8_t pLinearAndPad[4] = {0, 0, 0, 0};
            const int32_t sampling[2] = {1, 1};
            const auto push = [&](const void* p, size_t n) {
                const auto* b = static_cast<const uint8_t*>(p);
                payload.insert(payload.end(), b, b + n);
            };
            push(&pixelType, 4);
            push(pLinearAndPad, 4);
            push(sampling, 8);
        }
        payload.push_back(0); // chlist terminator
        appendAttr("channels", "chlist", payload);
    }

    if (options.chromaticities.has_value()) {
        if (options.corruptChromaticitiesType) {
            std::vector<uint8_t> payload(4, 0);
            appendAttr("chromaticities", "int", payload);
        } else {
            const auto vals = metallic::render::color::toChromaticitiesArray(*options.chromaticities);
            std::vector<uint8_t> payload(32);
            std::memcpy(payload.data(), vals.data(), 32);
            appendAttr("chromaticities", "chromaticities", payload);
        }
    }

    appendAttr("compression", "compression", {0u}); // NO_COMPRESSION

    {
        const int32_t box[4] = {0, 0, static_cast<int32_t>(width) - 1, static_cast<int32_t>(height) - 1};
        std::vector<uint8_t> payload(16);
        std::memcpy(payload.data(), box, 16);
        appendAttr("dataWindow", "box2i", payload);
        appendAttr("displayWindow", "box2i", payload);
    }

    appendAttr("lineOrder", "lineOrder", {0u}); // INCREASING_Y

    if (options.ocioColorSpace.has_value()) {
        const auto& cs = *options.ocioColorSpace;
        std::vector<uint8_t> payload(cs.begin(), cs.end());
        appendAttr("ocio:colorSpace", "string", payload);
    }

    {
        const float aspect = 1.0f;
        std::vector<uint8_t> payload(4);
        std::memcpy(payload.data(), &aspect, 4);
        appendAttr("pixelAspectRatio", "float", payload);
    }
    {
        const float center[2] = {0.0f, 0.0f};
        std::vector<uint8_t> payload(8);
        std::memcpy(payload.data(), center, 8);
        appendAttr("screenWindowCenter", "v2f", payload);
    }
    {
        const float sw = 1.0f;
        std::vector<uint8_t> payload(4);
        std::memcpy(payload.data(), &sw, 4);
        appendAttr("screenWindowWidth", "float", payload);
    }

    if (options.whiteLuminance.has_value()) {
        const float wl = *options.whiteLuminance;
        std::vector<uint8_t> payload(4);
        std::memcpy(payload.data(), &wl, 4);
        appendAttr("whiteLuminance", "float", payload);
    }

    appendU8(0); // End of header

    const size_t offsetTablePos = out.size();
    for (uint32_t y = 0; y < height; ++y) { appendU64(0u); }

    uint32_t bytesPerPixel = 0;
    for (const auto& ch : channels) { bytesPerPixel += ch.halfPrecision ? 2u : 4u; }
    const int32_t linePayloadBytes = static_cast<int32_t>(width * bytesPerPixel);

    for (uint32_t y = 0; y < height; ++y) {
        const uint64_t chunkOffset = static_cast<uint64_t>(out.size());
        std::memcpy(out.data() + offsetTablePos + static_cast<size_t>(y) * 8u, &chunkOffset, 8u);
        appendI32(static_cast<int32_t>(y));
        appendI32(linePayloadBytes);
        for (const auto& ch : channels) {
            for (uint32_t x = 0; x < width; ++x) {
                const float v = ch.values[static_cast<size_t>(y) * width + x];
                if (ch.halfPrecision) {
                    const uint16_t h = floatToIEEEHalf(v);
                    appendBytes(&h, sizeof(h));
                } else {
                    appendF32(v);
                }
            }
        }
    }
    return out;
}

bool writeBinaryFile(const std::filesystem::path& path, std::span<const uint8_t> bytes)
{
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file.is_open()) { return false; }
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return file.good();
}

TEST(OpenEXRColor, ChromaticitiesAndBradfordConversion)
{
    using namespace metallic::render;
    using namespace metallic::render::color;

    // 1. Exact identity when source chromaticities match working space.
    Matrix identityAces{};
    ASSERT_TRUE(computeChromaticitiesToWorkingMatrix(kACEScgChromaticities, SceneWorkingColorSpace::ACEScg, identityAces));
    EXPECT_EQ(identityAces, kIdentityMatrix);

    Matrix identity709{};
    ASSERT_TRUE(computeChromaticitiesToWorkingMatrix(kRec709Chromaticities, SceneWorkingColorSpace::LinearRec709, identity709));
    EXPECT_EQ(identity709, kIdentityMatrix);

    // 2. Match ColorSpaceMatrices.h across Rec.709, Rec.2020, ACES AP0 (imaginary blueY=-0.0770), and ACEScg.
    const std::array<RGB, 5> testColors{
        RGB{1.0f, 0.0f, 0.0f}, RGB{0.0f, 1.0f, 0.0f}, RGB{0.0f, 0.0f, 1.0f},
        RGB{0.18f, 0.18f, 0.18f}, RGB{-0.2f, 2.5f, 12.0f},
    };
    const std::array<std::pair<EXRChromaticities, ColorSpaceDesc>, 4> knownSpaces{{
        {kRec709Chromaticities, kLinearRec709},
        {kACEScgChromaticities, kACEScg},
        {kACESAP0Chromaticities, {ColorPrimaries::ACESAP0, WhitePoint::ACESD60, TransferFunction::Linear}},
        {kRec2020Chromaticities, {ColorPrimaries::Rec2020, WhitePoint::D65, TransferFunction::Linear}},
    }};
    for (const auto target : {SceneWorkingColorSpace::ACEScg, SceneWorkingColorSpace::LinearRec709}) {
        for (const auto& [chroma, desc] : knownSpaces) {
            Matrix mat{};
            std::string err;
            ASSERT_TRUE(computeChromaticitiesToWorkingMatrix(chroma, target, mat, &err)) << err;
            for (const RGB& c : testColors) {
                const RGB actual = transform(mat, c);
                const RGB expected = fromSource(c, desc, target);
                for (int i = 0; i < 3; ++i) {
                    EXPECT_NEAR(actual[i], expected[i], 2e-5f);
                }
            }
            const auto matched = matchKnownLinearColorSpace(chroma);
            ASSERT_TRUE(matched.has_value());
            EXPECT_EQ(*matched, desc);
        }
    }

    // 3. Display-P3 (custom primaries not in 4-entry GPU enum): D65 -> D60 Bradford -> AP1 + neutral preservation.
    EXPECT_FALSE(matchKnownLinearColorSpace(kDisplayP3Chromaticities).has_value());
    Matrix p3ToAces{};
    ASSERT_TRUE(computeChromaticitiesToWorkingMatrix(kDisplayP3Chromaticities, SceneWorkingColorSpace::ACEScg, p3ToAces));
    const RGB p3RedAces = transform(p3ToAces, {1.0f, 0.0f, 0.0f});
    EXPECT_NEAR(p3RedAces[0], 0.73579791f, 1e-5f);
    EXPECT_NEAR(p3RedAces[1], 0.04717988f, 1e-5f);
    EXPECT_NEAR(p3RedAces[2], 0.00356366f, 1e-5f);
    const RGB p3Neutral = transform(p3ToAces, {0.18f, 0.18f, 0.18f});
    for (float v : p3Neutral) { EXPECT_NEAR(v, 0.18f, 1e-6f); }

    // 4. ACES AP0 imaginary primaries (greenY = 1.0, blueY = -0.0770) exact check.
    Matrix ap0ToAces{};
    ASSERT_TRUE(computeChromaticitiesToWorkingMatrix(kACESAP0Chromaticities, SceneWorkingColorSpace::ACEScg, ap0ToAces));
    const RGB ap0RedAces = transform(ap0ToAces, {1.0f, 0.0f, 0.0f});
    EXPECT_NEAR(ap0RedAces[0], 1.45143932f, 1e-5f);
    EXPECT_NEAR(ap0RedAces[1], -0.07655377f, 1e-5f);
    EXPECT_NEAR(ap0RedAces[2], 0.00831615f, 1e-5f);

    // 5. Header colorSpace aliases & resolution precedence.
    EXRChromaticities parsed{};
    EXPECT_TRUE(parseEXRHeaderColorSpace("ACEScg", parsed));
    EXPECT_EQ(parsed, kACEScgChromaticities);
    EXPECT_TRUE(parseEXRHeaderColorSpace("ACES2065-1", parsed));
    EXPECT_EQ(parsed, kACESAP0Chromaticities);
    EXPECT_TRUE(parseEXRHeaderColorSpace("Display P3", parsed));
    EXPECT_EQ(parsed, kDisplayP3Chromaticities);
    EXPECT_TRUE(parseEXRHeaderColorSpace("Utility - Linear - sRGB", parsed));
    EXPECT_EQ(parsed, kRec709Chromaticities);
    EXPECT_TRUE(parseEXRHeaderColorSpace("lin_rec2020", parsed));
    EXPECT_EQ(parsed, kRec2020Chromaticities);
    EXPECT_FALSE(parseEXRHeaderColorSpace("UnsupportedCustomSpace", parsed));

    MetallicEXRMetadata meta{};
    meta.hasChromaticities = true;
    meta.chromaticities = {
        kDisplayP3Chromaticities.redX, kDisplayP3Chromaticities.redY,
        kDisplayP3Chromaticities.greenX, kDisplayP3Chromaticities.greenY,
        kDisplayP3Chromaticities.blueX, kDisplayP3Chromaticities.blueY,
        kDisplayP3Chromaticities.whiteX, kDisplayP3Chromaticities.whiteY,
    };
    meta.hasColorSpaceName = true;
    std::snprintf(meta.colorSpaceName, sizeof(meta.colorSpaceName), "%s", "ACEScg");
    meta.hasAcesImageContainerFlag = true;
    meta.acesImageContainerFlag = 1;

    EXRChromaticities resolved{};
    std::string err;
    // Explicit override > chromaticities > colorSpaceName > acesImageContainerFlag > Rec.709 default
    ASSERT_TRUE(resolveEXRChromaticities(meta, ColorSpaceDesc{ColorPrimaries::Rec2020, WhitePoint::D65, TransferFunction::Linear}, resolved, &err));
    EXPECT_EQ(resolved, kRec2020Chromaticities);
    EXPECT_FALSE(resolveEXRChromaticities(meta, ksRGB, resolved, &err)); // Non-linear override rejected
    ASSERT_TRUE(resolveEXRChromaticities(meta, std::nullopt, resolved, &err));
    EXPECT_EQ(resolved, kDisplayP3Chromaticities);

    meta.hasChromaticities = false;
    ASSERT_TRUE(resolveEXRChromaticities(meta, std::nullopt, resolved, &err));
    EXPECT_EQ(resolved, kACEScgChromaticities);

    std::snprintf(meta.colorSpaceName, sizeof(meta.colorSpaceName), "%s", "UnknownVendorSpace");
    EXPECT_FALSE(resolveEXRChromaticities(meta, std::nullopt, resolved, &err));

    meta.hasColorSpaceName = false;
    ASSERT_TRUE(resolveEXRChromaticities(meta, std::nullopt, resolved, &err));
    EXPECT_EQ(resolved, kACESAP0Chromaticities);

    meta.hasAcesImageContainerFlag = false;
    ASSERT_TRUE(resolveEXRChromaticities(meta, std::nullopt, resolved, &err));
    EXPECT_EQ(resolved, kRec709Chromaticities);

    // 6. Malformed / degenerate chromaticities boundary rejections.
    EXRChromaticities bad = kRec709Chromaticities;
    bad.redX = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(validateChromaticities(bad, &err));

    bad = kRec709Chromaticities;
    bad.whiteX = 0.0f;
    EXPECT_FALSE(validateChromaticities(bad, &err));

    bad = kRec709Chromaticities;
    bad.whiteX = 0.6f;
    bad.whiteY = 0.5f; // wz < 0
    EXPECT_FALSE(validateChromaticities(bad, &err));

    // Collinear primaries (R, G, B on y = 0.3)
    const EXRChromaticities collinear{0.2f, 0.3f, 0.4f, 0.3f, 0.6f, 0.3f, 0.3127f, 0.3290f};
    EXPECT_FALSE(validateChromaticities(collinear, &err));

    // White point outside gamut producing negative primary weight
    const EXRChromaticities outsideWhite{0.64f, 0.33f, 0.30f, 0.60f, 0.15f, 0.06f, 0.05f, 0.05f};
    EXPECT_FALSE(validateChromaticities(outsideWhite, &err));
}

TEST(OpenEXRColor, DecodePixelExactChromaticitiesAndBoundaryErrors)
{
    using namespace metallic::render;
    using namespace metallic::render::color;

    const std::vector<uint8_t> p3Exr = buildUncompressedScanlineEXR(
        2, 2,
        {
            {.name = "R", .halfPrecision = false, .values = {1.0f, -0.25f, 12.5f, 0.18f}},
            {.name = "G", .halfPrecision = false, .values = {0.0f,  0.50f,  0.25f, 0.18f}},
            {.name = "B", .halfPrecision = false, .values = {0.0f,  2.00f,  0.00f, 0.18f}},
            {.name = "A", .halfPrecision = false, .values = {1.0f,  0.75f,  0.50f, 0.25f}},
        },
        SyntheticEXROptions{
            .chromaticities = kDisplayP3Chromaticities,
            .whiteLuminance = 120.0f,
        });
    EXPECT_TRUE(metallicIsOpenEXRMagic(p3Exr.data(), p3Exr.size()));
    const uint8_t pngMagic[4] = {0x89u, 0x50u, 0x4Eu, 0x47u};
    EXPECT_FALSE(metallicIsOpenEXRMagic(pngMagic, sizeof(pngMagic)));

#if defined(METALLIC_HAS_OPENEXR_CORE) && METALLIC_HAS_OPENEXR_CORE
    // 1. FLOAT RGBA Display-P3 + whiteLuminance + negative & HDR values.
    {
        float* pixels = nullptr;
        uint32_t width = 0;
        uint32_t height = 0;
        MetallicEXRMetadata meta{};
        char err[256]{};
        ASSERT_TRUE(metallicDecodeOpenEXRMemoryWithMetadata(
            p3Exr.data(), p3Exr.size(), &pixels, &width, &height, &meta, err, sizeof(err))) << err;
        ASSERT_NE(pixels, nullptr);
        EXPECT_EQ(width, 2u);
        EXPECT_EQ(height, 2u);
        EXPECT_TRUE(meta.hasChromaticities);
        EXPECT_EQ(fromCChromaticities(meta.chromaticities), kDisplayP3Chromaticities);
        EXPECT_TRUE(meta.hasWhiteLuminance);
        EXPECT_FLOAT_EQ(meta.whiteLuminance, 120.0f);
        EXPECT_TRUE(meta.sawRgb);
        EXPECT_TRUE(meta.sawAlpha);
        EXPECT_FALSE(meta.sawLuma);

        EXPECT_FLOAT_EQ(pixels[0], 1.0f);
        EXPECT_FLOAT_EQ(pixels[3], 1.0f);
        EXPECT_FLOAT_EQ(pixels[4], -0.25f);
        EXPECT_FLOAT_EQ(pixels[6], 2.0f);
        EXPECT_FLOAT_EQ(pixels[7], 0.75f);
        EXPECT_FLOAT_EQ(pixels[8], 12.5f);
        EXPECT_FLOAT_EQ(pixels[15], 0.25f);

        Matrix toAces{};
        std::string colorErr;
        ASSERT_TRUE(resolveEXRToWorkingMatrix(meta, std::nullopt, SceneWorkingColorSpace::ACEScg, toAces, &colorErr)) << colorErr;
        const RGB convertedRed = transform(toAces, {pixels[0], pixels[1], pixels[2]});
        EXPECT_NEAR(convertedRed[0], 0.73579791f, 1e-5f);
        EXPECT_NEAR(convertedRed[1], 0.04717988f, 1e-5f);
        EXPECT_NEAR(convertedRed[2], 0.00356366f, 1e-5f);
        metallicFreeOpenEXRPixels(pixels);
    }

    // 2. HALF RGB (no alpha -> 1.0) with ACES AP0 imaginary primaries + acesImageContainerFlag=1.
    {
        const std::vector<uint8_t> ap0Exr = buildUncompressedScanlineEXR(
            2, 1,
            {
                {.name = "R", .halfPrecision = true, .values = {1.0f, 4.0f}},
                {.name = "G", .halfPrecision = true, .values = {0.5f, -0.5f}},
                {.name = "B", .halfPrecision = true, .values = {0.25f, 2.5f}},
            },
            SyntheticEXROptions{
                .chromaticities = kACESAP0Chromaticities,
                .acesImageContainerFlag = 1,
            });
        float* pixels = nullptr;
        uint32_t width = 0;
        uint32_t height = 0;
        MetallicEXRMetadata meta{};
        char err[256]{};
        ASSERT_TRUE(metallicDecodeOpenEXRMemoryWithMetadata(
            ap0Exr.data(), ap0Exr.size(), &pixels, &width, &height, &meta, err, sizeof(err))) << err;
        ASSERT_NE(pixels, nullptr);
        EXPECT_EQ(width, 2u);
        EXPECT_EQ(height, 1u);
        EXPECT_TRUE(meta.hasChromaticities);
        EXPECT_EQ(fromCChromaticities(meta.chromaticities), kACESAP0Chromaticities);
        EXPECT_TRUE(meta.hasAcesImageContainerFlag);
        EXPECT_EQ(meta.acesImageContainerFlag, 1);
        EXPECT_TRUE(meta.sawRgb);
        EXPECT_FALSE(meta.sawAlpha);
        EXPECT_FLOAT_EQ(pixels[0], 1.0f);
        EXPECT_FLOAT_EQ(pixels[1], 0.5f);
        EXPECT_FLOAT_EQ(pixels[2], 0.25f);
        EXPECT_FLOAT_EQ(pixels[3], 1.0f);
        EXPECT_FLOAT_EQ(pixels[4], 4.0f);
        EXPECT_FLOAT_EQ(pixels[5], -0.5f);
        EXPECT_FLOAT_EQ(pixels[6], 2.5f);
        EXPECT_FLOAT_EQ(pixels[7], 1.0f);
        metallicFreeOpenEXRPixels(pixels);
    }

    // 3. Single-channel FLOAT Y + ocio:colorSpace="ACEScg".
    {
        const std::vector<uint8_t> yExr = buildUncompressedScanlineEXR(
            2, 1,
            {
                {.name = "Y", .halfPrecision = false, .values = {0.18f, 3.25f}},
            },
            SyntheticEXROptions{
                .ocioColorSpace = std::string("ACEScg"),
            });
        float* pixels = nullptr;
        uint32_t width = 0;
        uint32_t height = 0;
        MetallicEXRMetadata meta{};
        char err[256]{};
        ASSERT_TRUE(metallicDecodeOpenEXRMemoryWithMetadata(
            yExr.data(), yExr.size(), &pixels, &width, &height, &meta, err, sizeof(err))) << err;
        ASSERT_NE(pixels, nullptr);
        EXPECT_TRUE(meta.sawLuma);
        EXPECT_FALSE(meta.sawRgb);
        EXPECT_TRUE(meta.hasColorSpaceName);
        EXPECT_EQ(std::string_view(meta.colorSpaceName), "ACEScg");
        EXPECT_FLOAT_EQ(pixels[0], 0.18f);
        EXPECT_FLOAT_EQ(pixels[1], 0.18f);
        EXPECT_FLOAT_EQ(pixels[2], 0.18f);
        EXPECT_FLOAT_EQ(pixels[3], 1.0f);
        EXPECT_FLOAT_EQ(pixels[4], 3.25f);
        EXPECT_FLOAT_EQ(pixels[5], 3.25f);
        EXPECT_FLOAT_EQ(pixels[6], 3.25f);
        EXPECT_FLOAT_EQ(pixels[7], 1.0f);
        Matrix toAces{};
        ASSERT_TRUE(resolveEXRToWorkingMatrix(meta, std::nullopt, SceneWorkingColorSpace::ACEScg, toAces));
        EXPECT_EQ(toAces, kIdentityMatrix);
        metallicFreeOpenEXRPixels(pixels);
    }

    // 4. Boundary rejections: collinear chromaticities, non-positive whiteLuminance, malformed type, truncated bytes.
    {
        const std::vector<uint8_t> badCollinear = buildUncompressedScanlineEXR(
            1, 1, {{.name = "Y", .values = {1.0f}}},
            SyntheticEXROptions{.chromaticities = EXRChromaticities{0.2f, 0.3f, 0.4f, 0.3f, 0.6f, 0.3f, 0.3127f, 0.3290f}});
        const std::vector<uint8_t> badWhiteLum = buildUncompressedScanlineEXR(
            1, 1, {{.name = "Y", .values = {1.0f}}},
            SyntheticEXROptions{.whiteLuminance = -5.0f});
        const std::vector<uint8_t> badType = buildUncompressedScanlineEXR(
            1, 1, {{.name = "Y", .values = {1.0f}}},
            SyntheticEXROptions{.chromaticities = kRec709Chromaticities, .corruptChromaticitiesType = true});
        const std::vector<uint8_t> truncated(p3Exr.begin(), p3Exr.begin() + 24);

        for (const auto* badBytes : {&badCollinear, &badWhiteLum, &badType, &truncated}) {
            float* pixels = nullptr;
            uint32_t w = 0, h = 0;
            MetallicEXRMetadata meta{};
            char err[256]{};
            EXPECT_FALSE(metallicDecodeOpenEXRMemoryWithMetadata(
                badBytes->data(), badBytes->size(), &pixels, &w, &h, &meta, err, sizeof(err)));
            EXPECT_EQ(pixels, nullptr);
            EXPECT_NE(err[0], '\0');
        }
    }
#else
    // Hosted CI without OpenUSD submodule: explicit unavailable boundary without skipping or crashing.
    float* pixels = nullptr;
    uint32_t width = 99;
    uint32_t height = 99;
    MetallicEXRMetadata meta{};
    char err[256]{};
    EXPECT_FALSE(metallicDecodeOpenEXRMemoryWithMetadata(
        p3Exr.data(), p3Exr.size(), &pixels, &width, &height, &meta, err, sizeof(err)));
    EXPECT_EQ(pixels, nullptr);
    EXPECT_EQ(width, 0u);
    EXPECT_EQ(height, 0u);
    EXPECT_NE(std::string_view(err).find("unavailable"), std::string_view::npos) << err;
#endif
}

TEST(OpenEXRColor, SceneLoaderMaterialTexturesAndRepoAssets)
{
    using namespace metallic::render::color;

    const auto taskInit = metallic::task::initializeTaskSystem({.workerCount = 2});
    ASSERT_TRUE(taskInit.has_value()) << taskInit.error().message;
    struct TaskShutdownGuard {
        ~TaskShutdownGuard() { metallic::task::shutdownTaskSystem(); }
    } taskShutdownGuard;

    ScopedTempDirectory tmp("openexr_scene_loader");

    // 4x4 FLOAT Display-P3 EXR baseColorTexture with HDR (>1.0) values to confirm no uint8 quantization/clamping.
    std::vector<float> rVals(16), gVals(16), bVals(16), aVals(16);
    double sumR = 0.0, sumG = 0.0, sumB = 0.0, sumA = 0.0;
    for (uint32_t i = 0; i < 16u; ++i) {
        rVals[i] = 0.25f * static_cast<float>(i) + 0.5f;
        gVals[i] = 0.125f * static_cast<float>(i);
        bVals[i] = 2.0f - 0.0625f * static_cast<float>(i);
        aVals[i] = 0.5f + 0.025f * static_cast<float>(i);
        sumR += rVals[i];
        sumG += gVals[i];
        sumB += bVals[i];
        sumA += aVals[i];
    }
    const auto p3Exr = buildUncompressedScanlineEXR(
        4, 4,
        {
            {.name = "R", .halfPrecision = false, .values = rVals},
            {.name = "G", .halfPrecision = false, .values = gVals},
            {.name = "B", .halfPrecision = false, .values = bVals},
            {.name = "A", .halfPrecision = false, .values = aVals},
        },
        SyntheticEXROptions{
            .chromaticities = kDisplayP3Chromaticities,
            .whiteLuminance = 100.0f,
        });
    ASSERT_TRUE(writeBinaryFile(tmp.path / "albedo_p3.exr", p3Exr));

    const auto corruptExr = std::vector<uint8_t>{0x76u, 0x2fu, 0x31u, 0x01u, 0x02u, 0x00u, 0x00u, 0x00u, 0xFFu};
    ASSERT_TRUE(writeBinaryFile(tmp.path / "corrupt.exr", corruptExr));

    // Minimal 1-triangle glTF 2.0 referencing both EXR images.
    std::vector<uint8_t> binBytes(44, 0u);
    const float positions[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    const uint16_t indices[3] = {0u, 1u, 2u};
    std::memcpy(binBytes.data(), positions, sizeof(positions));
    std::memcpy(binBytes.data() + 36u, indices, sizeof(indices));
    ASSERT_TRUE(writeBinaryFile(tmp.path / "tri.bin", binBytes));

    const std::string gltfJson = R"({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "buffers": [{ "uri": "tri.bin", "byteLength": 44 }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962 },
            { "buffer": 0, "byteOffset": 36, "byteLength": 6, "target": 34963 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] },
            { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
        ],
        "images": [
            { "name": "AlbedoP3", "uri": "albedo_p3.exr" },
            { "name": "CorruptEXR", "uri": "corrupt.exr" }
        ],
        "textures": [
            { "source": 0 },
            { "source": 1 }
        ],
        "materials": [{
            "name": "EXRMat",
            "pbrMetallicRoughness": {
                "baseColorTexture": { "index": 0 }
            },
            "occlusionTexture": { "index": 1 }
        }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0 },
                "indices": 1,
                "material": 0
            }]
        }]
    })";
    const std::filesystem::path gltfPath = tmp.path / "exr_material.gltf";
    ASSERT_TRUE(writeBinaryFile(gltfPath,
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(gltfJson.data()), gltfJson.size())));

    auto handle = SceneLoader{}.request(gltfPath);
    ASSERT_TRUE(handle.valid());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!handle.complete() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ASSERT_TRUE(handle.complete());
    ASSERT_EQ(handle.progress().status, SceneLoadStatus::Succeeded) << handle.progress().error;
    auto loaded = handle.takeResult();
    ASSERT_NE(loaded, nullptr);
    ASSERT_EQ(loaded->images().size(), 2u);

    const RenderImage& p3Image = loaded->images()[0];
    const RenderImage& badImage = loaded->images()[1];
    EXPECT_TRUE(p3Image.decodeAttempted);
    EXPECT_TRUE(badImage.decodeAttempted);
    EXPECT_TRUE(badImage.decodedMips.empty());
    EXPECT_FALSE(badImage.decodeWarning.empty());

#if defined(METALLIC_HAS_OPENEXR_CORE) && METALLIC_HAS_OPENEXR_CORE
    EXPECT_TRUE(p3Image.decodeWarning.empty()) << p3Image.decodeWarning;
    EXPECT_EQ(p3Image.decodedFormat, RenderImage::PixelFormat::RGBA32Sfloat);
    ASSERT_EQ(p3Image.decodedMips.size(), 3u); // 4x4 -> 2x2 -> 1x1
    EXPECT_EQ(p3Image.decodedMips[0].width, 4u);
    EXPECT_EQ(p3Image.decodedMips[0].height, 4u);
    EXPECT_EQ(p3Image.decodedMips[0].pixels.size(), 4u * 4u * 16u);
    EXPECT_EQ(p3Image.decodedMips[1].width, 2u);
    EXPECT_EQ(p3Image.decodedMips[1].height, 2u);
    EXPECT_EQ(p3Image.decodedMips[2].width, 1u);
    EXPECT_EQ(p3Image.decodedMips[2].height, 1u);

    for (uint32_t i = 0; i < 16u; ++i) {
        float px[4]{};
        std::memcpy(px, p3Image.decodedMips[0].pixels.data() + static_cast<size_t>(i) * 16u, sizeof(px));
        EXPECT_FLOAT_EQ(px[0], rVals[i]);
        EXPECT_FLOAT_EQ(px[1], gVals[i]);
        EXPECT_FLOAT_EQ(px[2], bVals[i]);
        EXPECT_FLOAT_EQ(px[3], aVals[i]);
    }
    float mip1x1[4]{};
    std::memcpy(mip1x1, p3Image.decodedMips[2].pixels.data(), sizeof(mip1x1));
    EXPECT_NEAR(mip1x1[0], static_cast<float>(sumR / 16.0), 1e-5f);
    EXPECT_NEAR(mip1x1[1], static_cast<float>(sumG / 16.0), 1e-5f);
    EXPECT_NEAR(mip1x1[2], static_cast<float>(sumB / 16.0), 1e-5f);
    EXPECT_NEAR(mip1x1[3], static_cast<float>(sumA / 16.0), 1e-5f);

    EXPECT_TRUE(p3Image.exrMetadata.valid);
    EXPECT_TRUE(p3Image.exrMetadata.hasChromaticities);
    EXPECT_EQ(fromChromaticitiesArray(p3Image.exrMetadata.chromaticities), kDisplayP3Chromaticities);
    EXPECT_TRUE(p3Image.exrMetadata.hasWhiteLuminance);
    EXPECT_FLOAT_EQ(p3Image.exrMetadata.whiteLuminance, 100.0f);

    // Also decode two shipped repository EXR assets (ZIP FLOAT R + PIZ HALF RGB).
    const std::filesystem::path repoRoot(PROJECT_SOURCE_DIR);
    struct ShippedEXR {
        const char* relPath;
        uint32_t expectedWidth;
        uint32_t expectedHeight;
    };
    const std::array<ShippedEXR, 2> shippedAssets{{
        {"Asset/Terrain/TerrainRockWeight.exr", 300u, 300u},
        {"Asset/LookDev/WhiteStudio02/white_studio_02_colorchart_ref.exr", 1024u, 688u},
    }};
    for (const auto& asset : shippedAssets) {
        const std::filesystem::path fullPath = repoRoot / asset.relPath;
        std::ifstream file(fullPath, std::ios::binary | std::ios::ate);
        ASSERT_TRUE(file.is_open()) << fullPath.string();
        const auto byteCount = static_cast<size_t>(file.tellg());
        std::vector<uint8_t> bytes(byteCount);
        file.seekg(0, std::ios::beg);
        ASSERT_TRUE(file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(byteCount)));

        float* pixels = nullptr;
        uint32_t w = 0, h = 0;
        MetallicEXRMetadata meta{};
        char err[256]{};
        ASSERT_TRUE(metallicDecodeOpenEXRMemoryWithMetadata(
            bytes.data(), bytes.size(), &pixels, &w, &h, &meta, err, sizeof(err)))
            << asset.relPath << ": " << err;
        ASSERT_NE(pixels, nullptr);
        EXPECT_EQ(w, asset.expectedWidth) << asset.relPath;
        EXPECT_EQ(h, asset.expectedHeight) << asset.relPath;
        EXPECT_TRUE(meta.sawRgb || meta.sawLuma) << asset.relPath;
        const size_t totalFloats = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
        for (size_t idx = 0; idx < totalFloats; idx += 1021u) {
            EXPECT_TRUE(std::isfinite(pixels[idx])) << asset.relPath;
        }
        metallicFreeOpenEXRPixels(pixels);
    }
#else
    (void)sumR;
    (void)sumG;
    (void)sumB;
    (void)sumA;
    EXPECT_TRUE(p3Image.decodedMips.empty());
    EXPECT_NE(p3Image.decodeWarning.find("unavailable"), std::string::npos) << p3Image.decodeWarning;
#endif
}

TEST(USDColorManagement, SupportedAndUnsupportedMatrixDiagnostics)
{
    using namespace metallic::render;

    // 1. Standalone MaterialX (.mtlx) detection and Scene::load boundary diagnostic.
    EXPECT_TRUE(isMaterialXDocumentPath("material.mtlx"));
    EXPECT_TRUE(isMaterialXDocumentPath("LOOKDEV/OPEN_PBR.MTLX"));
    EXPECT_FALSE(isMaterialXDocumentPath("scene.usda"));
    EXPECT_FALSE(isMaterialXDocumentPath("scene.gltf"));

    {
        const std::filesystem::path mtlxPath =
            std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/LookDev/OpenPbrDefault/open_pbr_default.mtlx";
        ASSERT_TRUE(std::filesystem::exists(mtlxPath)) << mtlxPath.string();
        Scene scene;
        EXPECT_FALSE(scene.load(mtlxPath));
        const std::string& err = scene.lastLoadResult().error;
        EXPECT_NE(err.find("[USDColorManagement][UnsupportedMaterialXDocument]"), std::string::npos) << err;
        EXPECT_NE(err.find("open_pbr_default.mtlx"), std::string::npos) << err;
        EXPECT_NE(err.find("MaterialX"), std::string::npos) << err;
    }

    // 2. Surface shader classification matrix.
    std::optional<USDColorDiagnostic> diag;
    EXPECT_EQ(
        classifyUsdSurfaceShader("/World/Mat", "/World/Mat/Preview", "UsdPreviewSurface", "", diag),
        USDSurfaceShaderSupport::SupportedUsdPreviewSurface);
    EXPECT_FALSE(diag.has_value());
    EXPECT_EQ(
        classifyUsdSurfaceShader("/World/Mat", "/World/Mat/Preview", "UsdPreviewSurface", "universal", diag),
        USDSurfaceShaderSupport::SupportedUsdPreviewSurface);
    EXPECT_FALSE(diag.has_value());

    EXPECT_EQ(
        classifyUsdSurfaceShader(
            "/World/MtlxMat", "/World/MtlxMat/OpenPbr", "ND_open_pbr_surface_surfaceshader", "mtlx", diag),
        USDSurfaceShaderSupport::UnsupportedMaterialXSurface);
    ASSERT_TRUE(diag.has_value());
    EXPECT_EQ(diag->category, USDColorDiagnosticCategory::UnsupportedSurfaceShader);
    const std::string mtlxSurfaceText = diag->format();
    EXPECT_NE(mtlxSurfaceText.find("prim='/World/MtlxMat'"), std::string::npos) << mtlxSurfaceText;
    EXPECT_NE(mtlxSurfaceText.find("shader='/World/MtlxMat/OpenPbr'"), std::string::npos) << mtlxSurfaceText;
    EXPECT_NE(mtlxSurfaceText.find("input='outputs:mtlx:surface'"), std::string::npos) << mtlxSurfaceText;
    EXPECT_NE(mtlxSurfaceText.find("value='ND_open_pbr_surface_surfaceshader'"), std::string::npos) << mtlxSurfaceText;

    EXPECT_EQ(
        classifyUsdSurfaceShader(
            "/World/CustomMat", "/World/CustomMat/Omni", "OmniPBR", "mdl", diag),
        USDSurfaceShaderSupport::UnsupportedSurfaceShader);
    ASSERT_TRUE(diag.has_value());
    EXPECT_NE(diag->format().find("input='outputs:mdl:surface'"), std::string::npos);

    EXPECT_EQ(
        classifyUsdSurfaceShader("/World/EmptyMat", "", "", "", diag),
        USDSurfaceShaderSupport::MissingSurfaceShader);
    ASSERT_TRUE(diag.has_value());
    EXPECT_NE(diag->format().find("prim='/World/EmptyMat'"), std::string::npos);

    // 3. Connected input shader node classification matrix.
    EXPECT_EQ(
        classifyUsdInputShaderNode("/World/Mat", "diffuseColor", "/World/Mat/Tex", "UsdUVTexture", diag),
        USDShaderNodeSupport::SupportedUsdUVTexture);
    EXPECT_FALSE(diag.has_value());

    EXPECT_EQ(
        classifyUsdInputShaderNode("/World/Mat", "diffuseColor", "/World/Mat/Img", "ND_image_color3", diag),
        USDShaderNodeSupport::UnsupportedMaterialXNode);
    ASSERT_TRUE(diag.has_value());
    EXPECT_EQ(diag->category, USDColorDiagnosticCategory::UnsupportedShaderNode);
    EXPECT_NE(diag->format().find("value='ND_image_color3'"), std::string::npos);

    EXPECT_EQ(
        classifyUsdInputShaderNode(
            "/World/Mat", "emissiveColor", "/World/Mat/Conv", "ND_convert_color3_color3", diag),
        USDShaderNodeSupport::UnsupportedColorTransformNode);
    ASSERT_TRUE(diag.has_value());
    EXPECT_NE(diag->format().find("input='emissiveColor'"), std::string::npos);

    EXPECT_EQ(
        classifyUsdInputShaderNode(
            "/World/Mat", "diffuseColor", "/World/Mat/Ocio", "ocio_colorspace_transform", diag),
        USDShaderNodeSupport::UnsupportedColorTransformNode);
    ASSERT_TRUE(diag.has_value());

    EXPECT_EQ(
        classifyUsdInputShaderNode(
            "/World/Mat", "diffuseColor", "/World/Mat/Reader", "UsdPrimvarReader_float3", diag),
        USDShaderNodeSupport::UnsupportedShaderNode);
    ASSERT_TRUE(diag.has_value());

    // 4. UsdUVTexture sourceColorSpace + OpenUSD inputs:file(colorSpace) resolution matrix.
    struct ColorTokenExpectation {
        const char* sourceToken;
        const char* fileToken;
        ColorSpaceDesc expected;
    };
    const ColorSpaceDesc kAP0{ColorPrimaries::ACESAP0, WhitePoint::ACESD60, TransferFunction::Linear};
    const ColorSpaceDesc kRec2020{ColorPrimaries::Rec2020, WhitePoint::D65, TransferFunction::Linear};
    const std::array<ColorTokenExpectation, 14> supportedColorCases{{
        {"", "", ksRGB},
        {"auto", "", ksRGB},
        {"sRGB", "", ksRGB},
        {"srgb_texture", "", ksRGB},
        {"srgb_rec709_scene", "", ksRGB},
        {"raw", "", kLinearRec709},
        {"lin_rec709", "", kLinearRec709},
        {"lin_rec709_scene", "", kLinearRec709},
        {"lin_srgb", "", kLinearRec709},
        {"acescg", "", kACEScg},
        {"lin_ap1", "", kACEScg},
        {"auto", "lin_ap1_scene", kACEScg},
        {"", "aces2065_1", kAP0},
        {"auto", "lin_rec2020_scene", kRec2020},
    }};
    for (const auto& entry : supportedColorCases) {
        ColorSpaceDesc resolved{};
        EXPECT_TRUE(resolveUsdTextureSourceColorSpace(
            "/World/Mat", "/World/Mat/Tex", "diffuseColor",
            entry.sourceToken, entry.fileToken, TextureSemantic::Color, resolved, diag))
            << "source='" << entry.sourceToken << "' file='" << entry.fileToken << "'";
        EXPECT_EQ(resolved, entry.expected)
            << "source='" << entry.sourceToken << "' file='" << entry.fileToken << "'";
        EXPECT_FALSE(diag.has_value());
    }

    // Conflicting explicit sourceColorSpace vs inputs:file(colorSpace).
    {
        ColorSpaceDesc resolved{};
        EXPECT_FALSE(resolveUsdTextureSourceColorSpace(
            "/World/Mat", "/World/Mat/Tex", "diffuseColor",
            "sRGB", "lin_ap1_scene", TextureSemantic::Color, resolved, diag));
        EXPECT_EQ(resolved, ksRGB);
        ASSERT_TRUE(diag.has_value());
        EXPECT_EQ(diag->category, USDColorDiagnosticCategory::UnsupportedTextureColorSpace);
        EXPECT_NE(diag->format().find("lin_ap1_scene"), std::string::npos);
    }

    // Unsupported Color-slot color spaces (e.g. Display-P3, gamma-2.2, OCIO custom).
    for (const char* unsupportedToken : {"lin_p3d65_scene", "g22_rec709_scene", "acescct", "ocio_custom_space"}) {
        ColorSpaceDesc resolved{};
        EXPECT_FALSE(resolveUsdTextureSourceColorSpace(
            "/World/Mat", "/World/Mat/Tex", "diffuseColor",
            unsupportedToken, "", TextureSemantic::Color, resolved, diag))
            << unsupportedToken;
        EXPECT_EQ(resolved, ksRGB);
        ASSERT_TRUE(diag.has_value());
        EXPECT_EQ(diag->category, USDColorDiagnosticCategory::UnsupportedTextureColorSpace);
        EXPECT_NE(diag->format().find(unsupportedToken), std::string::npos);
    }

    // Data-semantic slots accept auto/raw/data/identity and diagnose non-raw / unknown spaces.
    for (const char* validDataToken : {"", "auto", "raw", "data", "identity"}) {
        ColorSpaceDesc resolved{};
        EXPECT_TRUE(resolveUsdTextureSourceColorSpace(
            "/World/Mat", "/World/Mat/Rough", "roughness",
            validDataToken, "", TextureSemantic::Data, resolved, diag))
            << validDataToken;
        EXPECT_EQ(resolved, kLinearRec709);
        EXPECT_FALSE(diag.has_value());
    }
    {
        ColorSpaceDesc resolved{};
        EXPECT_FALSE(resolveUsdTextureSourceColorSpace(
            "/World/Mat", "/World/Mat/Rough", "roughness",
            "sRGB", "", TextureSemantic::Data, resolved, diag));
        EXPECT_EQ(resolved, kLinearRec709);
        ASSERT_TRUE(diag.has_value());
        EXPECT_EQ(diag->category, USDColorDiagnosticCategory::TextureSemanticMismatch);
        EXPECT_NE(diag->format().find("input='roughness'"), std::string::npos);
    }
    {
        ColorSpaceDesc resolved{};
        EXPECT_FALSE(resolveUsdTextureSourceColorSpace(
            "/World/Mat", "/World/Mat/Rough", "roughness",
            "ocio_unknown", "", TextureSemantic::Data, resolved, diag));
        EXPECT_EQ(resolved, kLinearRec709);
        ASSERT_TRUE(diag.has_value());
        EXPECT_EQ(diag->category, USDColorDiagnosticCategory::UnsupportedTextureColorSpace);
    }

    // 5. Color factor attribute / ColorSpaceAPI metadata validation.
    for (const char* okFactor : {"", "auto", "raw", "lin_rec709", "lin_rec709_scene", "lin_srgb"}) {
        EXPECT_TRUE(validateUsdColorFactorColorSpace(
            "/World/Mat", "/World/Mat/Preview", "diffuseColor", okFactor, diag))
            << okFactor;
        EXPECT_FALSE(diag.has_value());
    }
    for (const char* badFactor : {"lin_ap1_scene", "acescg", "srgb_rec709_scene", "ocio_custom"}) {
        EXPECT_FALSE(validateUsdColorFactorColorSpace(
            "/World/Mat", "/World/Mat/Preview", "diffuseColor", badFactor, diag))
            << badFactor;
        ASSERT_TRUE(diag.has_value());
        EXPECT_EQ(diag->category, USDColorDiagnosticCategory::UnsupportedAttributeColorSpace);
        EXPECT_NE(diag->format().find(badFactor), std::string::npos);
    }

    // 6. UsdUVTexture inputs:scale / inputs:bias validation (including normal-map unpack).
    EXPECT_TRUE(validateUsdUVTextureScaleBias(
        "/World/Mat", "/World/Mat/Tex", "diffuseColor",
        {1.0f, 1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 0.0f}, false, diag));
    EXPECT_FALSE(diag.has_value());

    EXPECT_TRUE(validateUsdUVTextureScaleBias(
        "/World/Mat", "/World/Mat/Norm", "normal",
        {2.0f, 2.0f, 2.0f, 1.0f}, {-1.0f, -1.0f, -1.0f, 0.0f}, true, diag));
    EXPECT_FALSE(diag.has_value());

    EXPECT_FALSE(validateUsdUVTextureScaleBias(
        "/World/Mat", "/World/Mat/Color", "diffuseColor",
        {2.0f, 2.0f, 2.0f, 1.0f}, {-1.0f, -1.0f, -1.0f, 0.0f}, false, diag));
    ASSERT_TRUE(diag.has_value());
    EXPECT_EQ(diag->category, USDColorDiagnosticCategory::UnsupportedTextureScaleBias);

    EXPECT_FALSE(validateUsdUVTextureScaleBias(
        "/World/Mat", "/World/Mat/Color", "diffuseColor",
        {std::numeric_limits<float>::quiet_NaN(), 1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 0.0f}, false, diag));
    ASSERT_TRUE(diag.has_value());
}

TEST(USDColorManagement, OpenUSDAEndToEndSupportedAndUnsupportedDiagnostics)
{
    struct TempDirGuard {
        std::filesystem::path dir;
        ~TempDirGuard()
        {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    };
    const auto uniqueSuffix = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    TempDirGuard guard{
        std::filesystem::temp_directory_path() / ("metallic_usd_color_matrix_" + uniqueSuffix)};
    std::error_code mkdirErr;
    ASSERT_TRUE(std::filesystem::create_directories(guard.dir, mkdirErr)) << mkdirErr.message();

    const std::filesystem::path supportedUsda = guard.dir / "supported_color_matrix.usda";
    {
        std::ofstream out(supportedUsda, std::ios::binary);
        ASSERT_TRUE(out.is_open());
        out << R"usda(#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "World"
{
    def Mesh "Tri" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1)]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (0, 1)] (interpolation = "vertex")
        rel material:binding = </World/Looks/SupportedSpaces>
    }

    def Scope "Looks"
    {
        def Material "SupportedSpaces"
        {
            token outputs:surface.connect = </World/Looks/SupportedSpaces/Preview.outputs:surface>

            def Shader "Preview"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </World/Looks/SupportedSpaces/AlbedoAP1.outputs:rgb>
                color3f inputs:emissiveColor.connect = </World/Looks/SupportedSpaces/Emissive2020.outputs:rgb>
                float inputs:roughness.connect = </World/Looks/SupportedSpaces/RoughRaw.outputs:r>
                normal3f inputs:normal.connect = </World/Looks/SupportedSpaces/NormalUnpack.outputs:rgb>
                token outputs:surface
            }

            def Shader "AlbedoAP1"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @albedo_ap1.exr@
                token inputs:sourceColorSpace = "lin_ap1_scene"
                float3 outputs:rgb
            }

            def Shader "Emissive2020"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @emissive_2020.exr@ (
                    colorSpace = "lin_rec2020_scene"
                )
                token inputs:sourceColorSpace = "auto"
                float3 outputs:rgb
            }

            def Shader "RoughRaw"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @roughness.png@
                token inputs:sourceColorSpace = "raw"
                float outputs:r
            }

            def Shader "NormalUnpack"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @normal.png@
                token inputs:sourceColorSpace = "raw"
                float4 inputs:scale = (2, 2, 2, 1)
                float4 inputs:bias = (-1, -1, -1, 0)
                float3 outputs:rgb
            }
        }

        def Material "SharedRgbaAlpha"
        {
            token outputs:surface.connect = </World/Looks/SharedRgbaAlpha/Preview.outputs:surface>

            def Shader "Preview"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </World/Looks/SharedRgbaAlpha/BaseAlpha.outputs:rgb>
                float inputs:opacity.connect = </World/Looks/SharedRgbaAlpha/BaseAlpha.outputs:a>
                token outputs:surface
            }

            def Shader "BaseAlpha"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @foliage_rgba.png@
                token inputs:sourceColorSpace = "sRGB"
                float3 outputs:rgb
                float outputs:a
            }
        }

        def Scope "AP1Scope" (
            prepend apiSchemas = ["ColorSpaceAPI"]
        )
        {
            uniform token colorSpace:name = "lin_ap1_scene"

            def Material "InheritedScopeAP1"
            {
                token outputs:surface.connect = </World/Looks/AP1Scope/InheritedScopeAP1/Preview.outputs:surface>

                def Shader "Preview"
                {
                    uniform token info:id = "UsdPreviewSurface"
                    color3f inputs:diffuseColor.connect = </World/Looks/AP1Scope/InheritedScopeAP1/AlbedoAuto.outputs:rgb>
                    token outputs:surface
                }

                def Shader "AlbedoAuto"
                {
                    uniform token info:id = "UsdUVTexture"
                    asset inputs:file = @inherited_ap1.exr@
                    token inputs:sourceColorSpace = "auto"
                    float3 outputs:rgb
                }
            }
        }
    }
}
)usda";
    }

#if METALLIC_HAS_OPENUSD
    using namespace metallic::render;

    {
        Scene scene;
        ASSERT_TRUE(scene.load(supportedUsda))
            << scene.lastLoadResult().error << "\n" << scene.lastLoadResult().warning;
        EXPECT_TRUE(scene.valid());
        EXPECT_TRUE(scene.lastLoadResult().warning.empty()) << scene.lastLoadResult().warning;

        const auto findMat = [&](std::string_view name) -> const RenderMaterial* {
            for (const RenderMaterial& mat : scene.materials()) {
                if (mat.name == name) {
                    return &mat;
                }
            }
            return nullptr;
        };

        const RenderMaterial* supported = findMat("SupportedSpaces");
        ASSERT_NE(supported, nullptr);
        EXPECT_EQ(supported->baseColorTexture.colorMetadata, (TextureColorMetadata{TextureSemantic::Color, kACEScg}));
        EXPECT_EQ(
            supported->emissiveTexture.colorMetadata,
            (TextureColorMetadata{
                TextureSemantic::Color,
                ColorSpaceDesc{ColorPrimaries::Rec2020, WhitePoint::D65, TransferFunction::Linear}}));
        EXPECT_EQ(supported->metallicRoughnessTexture.colorMetadata.semantic, TextureSemantic::Data);
        EXPECT_EQ(supported->normalTexture.colorMetadata.semantic, TextureSemantic::Data);

        const RenderMaterial* sharedRgba = findMat("SharedRgbaAlpha");
        ASSERT_NE(sharedRgba, nullptr);
        EXPECT_EQ(sharedRgba->baseColorTexture.colorMetadata, ksRGBColorTexture);

        const RenderMaterial* inherited = findMat("InheritedScopeAP1");
        ASSERT_NE(inherited, nullptr);
        EXPECT_EQ(inherited->baseColorTexture.colorMetadata, (TextureColorMetadata{TextureSemantic::Color, kACEScg}));
    }

    const std::filesystem::path unsupportedUsda = guard.dir / "unsupported_color_matrix.usda";
    {
        std::ofstream out(unsupportedUsda, std::ios::binary);
        ASSERT_TRUE(out.is_open());
        out << R"usda(#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "World"
{
    def Mesh "Tri"
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1)]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (0, 1)] (interpolation = "vertex")
    }

    def Scope "Looks"
    {
        def Material "MtlxOpenPbr"
        {
            token outputs:mtlx:surface.connect = </World/Looks/MtlxOpenPbr/OpenPbr.outputs:out>

            def Shader "OpenPbr"
            {
                uniform token info:id = "ND_open_pbr_surface_surfaceshader"
                token outputs:out
            }
        }

        def Material "MtlxNodes"
        {
            token outputs:surface.connect = </World/Looks/MtlxNodes/Preview.outputs:surface>

            def Shader "Preview"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </World/Looks/MtlxNodes/MtlxImg.outputs:out>
                color3f inputs:emissiveColor.connect = </World/Looks/MtlxNodes/ColorConv.outputs:out>
                token outputs:surface
            }

            def Shader "MtlxImg"
            {
                uniform token info:id = "ND_image_color3"
                asset inputs:file = @albedo.png@
                color3f outputs:out
            }

            def Shader "ColorConv"
            {
                uniform token info:id = "ND_convert_color3_color3"
                color3f outputs:out
            }
        }

        def Material "BadTextureSpaces"
        {
            token outputs:surface.connect = </World/Looks/BadTextureSpaces/Preview.outputs:surface>

            def Shader "Preview"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </World/Looks/BadTextureSpaces/OcioTex.outputs:rgb>
                float inputs:roughness.connect = </World/Looks/BadTextureSpaces/BadRough.outputs:r>
                token outputs:surface
            }

            def Shader "OcioTex"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @albedo.png@
                token inputs:sourceColorSpace = "ocio_custom_space"
                float4 inputs:scale = (2, 1, 1, 1)
                float3 outputs:rgb
            }

            def Shader "BadRough"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @roughness.png@
                token inputs:sourceColorSpace = "sRGB"
                float outputs:r
            }
        }

        def Material "BadFactorSpace"
        {
            token outputs:surface.connect = </World/Looks/BadFactorSpace/Preview.outputs:surface>

            def Shader "Preview"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.2, 0.8, 0.1) (
                    colorSpace = "lin_ap1_scene"
                )
                color3f inputs:emissiveColor = (0.1, 0.1, 0.1) (
                    colorSpace = "custom_ocio_factor"
                )
                token outputs:surface
            }
        }
    }
}
)usda";
    }

    {
        Scene scene;
        ASSERT_TRUE(scene.load(unsupportedUsda))
            << scene.lastLoadResult().error << "\n" << scene.lastLoadResult().warning;
        const std::string& warning = scene.lastLoadResult().warning;

        // MaterialX surface shader diagnostic.
        EXPECT_NE(warning.find("[USDColorManagement][UnsupportedSurfaceShader]"), std::string::npos) << warning;
        EXPECT_NE(warning.find("prim='/World/Looks/MtlxOpenPbr'"), std::string::npos) << warning;
        EXPECT_NE(warning.find("shader='/World/Looks/MtlxOpenPbr/OpenPbr'"), std::string::npos) << warning;
        EXPECT_NE(warning.find("input='outputs:mtlx:surface'"), std::string::npos) << warning;
        EXPECT_NE(warning.find("value='ND_open_pbr_surface_surfaceshader'"), std::string::npos) << warning;

        // MaterialX texture & color-transform node diagnostics.
        EXPECT_NE(warning.find("[USDColorManagement][UnsupportedShaderNode]"), std::string::npos) << warning;
        EXPECT_NE(warning.find("shader='/World/Looks/MtlxNodes/MtlxImg'"), std::string::npos) << warning;
        EXPECT_NE(warning.find("value='ND_image_color3'"), std::string::npos) << warning;
        EXPECT_NE(warning.find("shader='/World/Looks/MtlxNodes/ColorConv'"), std::string::npos) << warning;
        EXPECT_NE(warning.find("value='ND_convert_color3_color3'"), std::string::npos) << warning;

        // Unsupported texture colorSpace, scale/bias, and Data-slot semantic mismatch diagnostics.
        EXPECT_NE(warning.find("[USDColorManagement][UnsupportedTextureColorSpace]"), std::string::npos) << warning;
        EXPECT_NE(warning.find("shader='/World/Looks/BadTextureSpaces/OcioTex'"), std::string::npos) << warning;
        EXPECT_NE(warning.find("value='ocio_custom_space'"), std::string::npos) << warning;
        EXPECT_NE(warning.find("[USDColorManagement][UnsupportedTextureScaleBias]"), std::string::npos) << warning;
        EXPECT_NE(warning.find("[USDColorManagement][TextureSemanticMismatch]"), std::string::npos) << warning;
        EXPECT_NE(warning.find("shader='/World/Looks/BadTextureSpaces/BadRough'"), std::string::npos) << warning;
        EXPECT_NE(warning.find("input='roughness'"), std::string::npos) << warning;

        // Non-Rec.709 / custom attribute colorSpace metadata on scalar color3f factors.
        EXPECT_NE(warning.find("[USDColorManagement][UnsupportedAttributeColorSpace]"), std::string::npos) << warning;
        EXPECT_NE(warning.find("prim='/World/Looks/BadFactorSpace'"), std::string::npos) << warning;
        EXPECT_NE(warning.find("value='lin_ap1_scene'"), std::string::npos) << warning;
        EXPECT_NE(warning.find("value='custom_ocio_factor'"), std::string::npos) << warning;

        // Verify BadRough still preserved Data semantics despite non-raw tag.
        const auto badTexIt = std::find_if(
            scene.materials().begin(),
            scene.materials().end(),
            [](const RenderMaterial& mat) { return mat.name == "BadTextureSpaces"; });
        ASSERT_NE(badTexIt, scene.materials().end());
        EXPECT_EQ(badTexIt->metallicRoughnessTexture.colorMetadata.semantic, TextureSemantic::Data);
    }
#else
    // Without OpenUSD enabled, .usda import must fail cleanly with the explicit build diagnostic.
    Scene scene;
    EXPECT_FALSE(scene.load(supportedUsda));
    EXPECT_NE(scene.lastLoadResult().error.find("METALLIC_ENABLE_OPENUSD=ON"), std::string::npos)
        << scene.lastLoadResult().error;
#endif
}

} // namespace
} // namespace metallic::scene
