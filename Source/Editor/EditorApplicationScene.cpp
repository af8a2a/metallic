#include "Editor/EditorApplicationInternal.h"
#include "Editor/EditorDraftStorage.h"
#include "Editor/StreamSceneOpen.h"
#include "Editor/WorldItemBounds.h"
#include "Runtime/IO/DocumentFile.h"
#include "Runtime/Material/MaterialAsset.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "Runtime/Render/RenderGraph/RenderGraphRealtimeGI.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Scene/IESProfile.h"
#include "Runtime/Task/TaskSystem.h"
#include "imgui_internal.h"
#include "ImGuizmo.h"
#include <SDL3/SDL.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <future>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace metallic {

using namespace editor_app_detail;

scene::ConstSceneObject EditorApplication::selectedSceneObject() const
{
    if (!scene_.valid() || sceneSelection_.object == scene::kNullSceneEntity ||
        sceneSelection_.sceneLifetimeRevision != scene_.sceneGraph().lifetimeRevision()) {
        return {};
    }
    const scene::ConstSceneObject object =
        scene_.sceneGraph().object(sceneSelection_.object);
    return object && object.hasComponent<scene::ActiveSceneComponent>()
        ? object
        : scene::ConstSceneObject{};
}

const scene::RenderNode* EditorApplication::selectedRenderNode() const
{
    const auto index = sceneSelection_.renderNodeIndex;
    if (index < 0 || static_cast<size_t>(index) >= scene_.renderNodes().size() ||
        sceneSelection_.sceneLifetimeRevision != scene_.sceneGraph().lifetimeRevision()) {
        return nullptr;
    }
    return &scene_.renderNodes()[index];
}

const scene::RenderDecal* EditorApplication::findDecal(uint32_t id) const
{
    const auto& decals = scene_.decals();
    const auto found = std::ranges::find(decals, id, &scene::RenderDecal::id);
    return found != decals.end() ? &*found : nullptr;
}

const scene::RenderDecal* EditorApplication::selectedDecal() const
{
    return sceneSelection_.decalId && sceneSelection_.sceneLifetimeRevision == scene_.sceneGraph().lifetimeRevision()
        ? findDecal(*sceneSelection_.decalId) : nullptr;
}

std::optional<size_t> EditorApplication::findWorldItemIndex(scene::WorldItemId item) const
{
    const auto find = [item](const auto& items) -> std::optional<size_t> {
        const auto it = std::ranges::find_if(items, [item](const auto& value) { return value.stableId == item.id; });
        if (it == items.end()) { return std::nullopt; }
        return static_cast<size_t>(it - items.begin());
    };
    switch (item.type) {
    case scene::WorldItemType::LocalFogVolume: return find(scene_.worldEnvironment().volumetricFog.localVolumes);
    case scene::WorldItemType::PunctualLight: return find(scene_.lighting().lights);
    case scene::WorldItemType::RectLight: return find(scene_.lighting().rectLights);
    }
    return std::nullopt;
}

std::optional<scene::WorldItemId> EditorApplication::selectedWorldItem() const
{
    const auto item = sceneSelection_.worldItem;
    if (item && sceneSelection_.sceneLifetimeRevision == scene_.sceneGraph().lifetimeRevision() && findWorldItemIndex(*item)) {
        return item;
    }
    return std::nullopt;
}

std::optional<float3> EditorApplication::worldItemPosition(scene::WorldItemId item) const
{
    const auto transform = worldItemTransform(item);
    if (!transform) { return std::nullopt; }
    return std::visit([](const auto& value) { return value.position; }, *transform);
}

std::optional<editor::WorldItemGizmoTransform> EditorApplication::worldItemTransform(scene::WorldItemId item) const
{
    const auto index = findWorldItemIndex(item);
    if (!index) { return std::nullopt; }
    switch (item.type) {
    case scene::WorldItemType::LocalFogVolume:
        return editor::captureWorldItemGizmoTransform(scene_.worldEnvironment().volumetricFog.localVolumes[*index]);
    case scene::WorldItemType::PunctualLight:
        return editor::captureWorldItemGizmoTransform(scene_.lighting().lights[*index]);
    case scene::WorldItemType::RectLight:
        return editor::captureWorldItemGizmoTransform(scene_.lighting().rectLights[*index]);
    }
    return std::nullopt;
}

bool EditorApplication::setWorldItemTransform(scene::WorldItemId item, const editor::WorldItemGizmoTransform& transform,
    GizmoOperation operation)
{
    const auto index = findWorldItemIndex(item);
    if (!index) { return false; }
    if (item.type == scene::WorldItemType::LocalFogVolume) {
        auto environment = scene_.worldEnvironment();
        editor::applyWorldItemGizmoTransform(environment.volumetricFog.localVolumes[*index], transform, operation);
        if (!scene_.setWorldEnvironment(std::move(environment))) { return false; }
    } else {
        auto lighting = scene_.lighting();
        if (item.type == scene::WorldItemType::PunctualLight) {
            editor::applyWorldItemGizmoTransform(lighting.lights[*index], transform, operation);
        } else {
            editor::applyWorldItemGizmoTransform(lighting.rectLights[*index], transform, operation);
        }
        if (!scene_.setLighting(std::move(lighting))) { return false; }
        renderWorld_.setLighting(scene_.lighting());
    }
    renderWorld_.setWorldEnvironment(scene_.worldEnvironment());
    viewportPreviewNeedsRender_ = true;
    return true;
}

void EditorApplication::discardRemovedWorldItemEdits()
{
    if (sceneSelection_.worldItem && !findWorldItemIndex(*sceneSelection_.worldItem)) { sceneSelection_ = {}; }
    for (size_t i = transformCommands_.size(); i > 0; --i) {
        const auto* edit = std::get_if<WorldItemTransformEditValue>(&transformCommands_[i - 1].before);
        if (edit == nullptr || findWorldItemIndex(edit->item)) { continue; }
        transformCommands_.erase(transformCommands_.begin() + static_cast<ptrdiff_t>(i - 1));
        if (i <= transformCommandCursor_) { --transformCommandCursor_; }
        if (static_cast<int64_t>(i) <= savedTransformCommandCursor_) { --savedTransformCommandCursor_; }
    }
}

int32_t EditorApplication::selectedNodeIndex() const
{
    if (sceneSelection_.object != scene::kNullSceneEntity) {
        const scene::ConstSceneObject object = selectedSceneObject();
        if (!object) {
            return scene::kInvalidSceneIndex;
        }
        if (const scene::SourceNodeComponent* source =
                object.tryGetComponent<scene::SourceNodeComponent>()) {
            return source->nodeIndex >= 0 &&
                    static_cast<size_t>(source->nodeIndex) < scene_.nodes().size()
                ? source->nodeIndex
                : scene::kInvalidSceneIndex;
        }
        return scene::kInvalidSceneIndex;
    }
    int32_t nodeIndex = sceneSelection_.nodeIndex;
    if (nodeIndex == scene::kInvalidSceneIndex && sceneSelection_.type == SceneSelectionType::Node) {
        nodeIndex = sceneSelection_.index;
    }
    return nodeIndex >= 0 && static_cast<size_t>(nodeIndex) < scene_.nodes().size()
        ? nodeIndex
        : scene::kInvalidSceneIndex;
}

void EditorApplication::notifySceneTransformChanged(bool geometryChanged)
{
    renderWorld_.notifySceneTransformChanged(geometryChanged);
    historyResources_.invalidateAll(geometryChanged ? render::HistoryInvalidationReason::GeometryMotion :
        render::HistoryInvalidationReason::Discontinuity);
    historyFrameIndex_ = 0;
    if (graphExecutor_ == nullptr || !graphExecutor_->compiled()) {
        viewportPreviewValid_ = false;
    }
    viewportPreviewNeedsRender_ = true;

}

void EditorApplication::notifyScenePropertiesChanged()
{
    renderWorld_.notifySceneChanged();
    historyResources_.invalidateAll();
    historyFrameIndex_ = 0;
    if (graphExecutor_ == nullptr || !graphExecutor_->compiled()) {
        viewportPreviewValid_ = false;
    }
    viewportPreviewNeedsRender_ = true;
}

void EditorApplication::notifyDecalsChanged()
{
    renderWorld_.notifySceneChanged(render::RenderChangeBits::InvalidateTemporalHistory);
    historyResources_.invalidateAll();
    historyFrameIndex_ = 0;
    viewportPreviewNeedsRender_ = true;
}

bool EditorApplication::setDecalWorldMatrix(const scene::RenderDecal& decal, const float4x4& worldMatrix)
{
    if (scene::matrixNearlyEqual(decal.worldFromDecal, worldMatrix)) { return true; }
    auto edited = decal;
    edited.worldFromDecal = worldMatrix;
    if (!scene_.setDecal(edited)) { return false; }
    notifyDecalsChanged();
    return true;
}

bool EditorApplication::canAlignSelectedObjectToView() const
{
    if (!scene_.valid() || pendingSceneLoad_.valid() || pendingSceneResourcePreparation_ || fullRoamActive_) {
        return false;
    }
    if (selectedDecal() || selectedWorldItem()) { return true; }
    const auto object = selectedSceneObject();
    return object.hasComponent<scene::TransformComponent>() && object.hasComponent<scene::SourceNodeComponent>() &&
        !object.hasComponent<scene::GeneratedComponent>() && !scene_.terrainPlacementForObject(object.entity());
}

void EditorApplication::alignSelectedObjectToView()
{
    const auto item = selectedWorldItem();
    const auto* decal = selectedDecal();
    const auto* instance = selectedRenderNode();
    const auto object = selectedSceneObject();
    const auto* transform = object.tryGetComponent<scene::TransformComponent>();
    const auto* currentWorld = decal ? &decal->worldFromDecal : instance ? &instance->worldMatrix :
        transform ? &transform->worldMatrix : nullptr;
    if (!item && !currentWorld) { return; }

    const auto camera = cameraFrameFrom(viewportView_.cameraProperties());
    // Cameras, decal projectors and directional local lights all look along local -Z.
    float4x4 world(float4(camera.right, 0.0f), float4(camera.viewUp, 0.0f),
        float4(-camera.forward, 0.0f), float4(camera.eye, 1.0f));
    if (currentWorld) {
        const float determinant = affineDeterminant(*currentWorld);
        if (!std::isfinite(determinant) || determinant == 0.0f) {
            sceneStatus_ = "The selected transform is singular.";
            return;
        }
        for (size_t axis = 0; axis < 3; ++axis) {
            const auto& column = (*currentWorld)[axis];
            const float scale = std::hypot(column.x, column.y, column.z);
            world[axis] = world[axis] * (axis == 0 && determinant < 0.0f ? -scale : scale);
        }
    }

    constexpr auto operation = GizmoOperation::AlignPose;
    const auto capture = [&]() -> SceneEditValue {
        if (item) { return WorldItemTransformEditValue{*item, *worldItemTransform(*item), operation}; }
        if (const auto* selected = selectedDecal()) {
            return DecalTransformEditValue{selected->id, selected->worldFromDecal};
        }
        if (instance) { return PrimitiveTransformEditValue{sceneSelection_.renderNodeIndex, instance->localTransform}; }
        return transform->localMatrix;
    };
    finishActiveTransformTransactions();
    auto before = capture();
    std::string reason;
    if (!setSelectedObjectWorldMatrix(world, operation, reason)) {
        sceneStatus_ = std::move(reason);
        return;
    }
    pushSceneEditCommand(object.entity(), scene_.sceneGraph().lifetimeRevision(), std::move(before), capture());
    sceneStatus_ = "Aligned selection to the viewport camera.";
}

bool EditorApplication::setSelectedObjectWorldMatrix(
    const float4x4& worldMatrix,
    GizmoOperation operation,
    std::string& reason)
{
    if (const auto item = selectedWorldItem()) {
        const auto current = *worldItemTransform(*item);
        const auto* start = std::get_if<WorldItemTransformEditValue>(&gizmoStartValue_);
        // ImGuizmo reports the scale relative to the beginning of the drag.
        const auto& base = operation == GizmoOperation::Scale && start && start->item == *item
            ? start->transform : current;
        const auto edited = editor::editWorldItemGizmoTransform(base, worldMatrix, operation);
        if (edited && (editor::worldItemGizmoTransformsEqual(current, *edited, operation) ||
                setWorldItemTransform(*item, *edited, operation))) { return true; }
        reason = "The fog or light transform edit was rejected.";
        return false;
    }
    if (const auto* decal = selectedDecal()) {
        if (setDecalWorldMatrix(*decal, worldMatrix)) { return true; }
        reason = "The decal requires a finite, invertible projector transform.";
        return false;
    }
    const scene::ConstSceneObject object = selectedSceneObject();
    if (!object || !matrixIsFinite(worldMatrix)) {
        reason = "Selected transform is invalid.";
        return false;
    }
    if (object.hasComponent<scene::GeneratedComponent>()) {
        reason = "Generated scene objects are read-only.";
        return false;
    }
    if (!object.hasComponent<scene::SourceNodeComponent>()) {
        reason = "Runtime-only scene objects are read-only until document serialization is available.";
        return false;
    }
    if (const auto* instance = selectedRenderNode()) {
        if (scene::matrixNearlyEqual(instance->worldMatrix, worldMatrix)) { return true; }
        const auto index = sceneSelection_.renderNodeIndex;
        const bool applied = operation == GizmoOperation::Translate
            ? scene_.setRenderNodeWorldPosition(index, float3(worldMatrix.a03, worldMatrix.a13, worldMatrix.a23))
            : scene_.setRenderNodeWorldTransform(index, worldMatrix);
        if (!applied) {
            reason = "The primitive transform could not be converted through its owning node.";
            return false;
        }
        notifySceneTransformChanged(true);
        return true;
    }
    const scene::TransformComponent* transform =
        object.tryGetComponent<scene::TransformComponent>();
    if (transform == nullptr) {
        reason = "The selected object has no transform component.";
        return false;
    }
    const float currentDeterminant = affineDeterminant(transform->worldMatrix);
    const float editedDeterminant = affineDeterminant(worldMatrix);
    if (!std::isfinite(editedDeterminant) || std::abs(editedDeterminant) <= 0.0000001f ||
        (std::isfinite(currentDeterminant) && currentDeterminant * editedDeterminant < 0.0f)) {
        reason = "The transform edit would become singular or change handedness.";
        return false;
    }
    if (scene::matrixNearlyEqual(transform->worldMatrix, worldMatrix)) {
        return true;
    }

    const uint64_t previousGeometryTransformRevision = scene_.geometryTransformRevision();
    if (!scene_.setObjectWorldMatrix(object.entity(), worldMatrix)) {
        reason = scene_.terrainPlacementForObject(object.entity()) ? "The terrain anchor is outside the heightfield." :
            "The world transform could not be converted through the current parent hierarchy.";
        return false;
    }
    notifySceneTransformChanged(
        previousGeometryTransformRevision != scene_.geometryTransformRevision());
    return true;
}

void EditorApplication::pushSceneEditCommand(
    scene::SceneEntity object,
    uint64_t sceneLifetimeRevision,
    SceneEditValue before,
    SceneEditValue after)
{
    bool valuesEqual = false;
    if (const float4x4* beforeMatrix = std::get_if<float4x4>(&before)) {
        const float4x4* afterMatrix = std::get_if<float4x4>(&after);
        valuesEqual = afterMatrix != nullptr && scene::matrixNearlyEqual(*beforeMatrix, *afterMatrix);
    } else if (const scene::CameraProperties* beforeCamera =
                   std::get_if<scene::CameraProperties>(&before)) {
        const scene::CameraProperties* afterCamera =
            std::get_if<scene::CameraProperties>(&after);
        valuesEqual = afterCamera != nullptr &&
            scene::cameraPropertiesNearlyEqual(*beforeCamera, *afterCamera);
    } else if (const scene::LightProperties* beforeLight =
                   std::get_if<scene::LightProperties>(&before)) {
        const scene::LightProperties* afterLight =
            std::get_if<scene::LightProperties>(&after);
        valuesEqual = afterLight != nullptr &&
            scene::lightPropertiesNearlyEqual(*beforeLight, *afterLight);
    } else if (const MaterialEditValue* beforeMaterial = std::get_if<MaterialEditValue>(&before)) {
        const auto* afterMaterial = std::get_if<MaterialEditValue>(&after);
        valuesEqual = afterMaterial != nullptr && beforeMaterial->materialIndex == afterMaterial->materialIndex &&
            scene::materialPropertiesEqual(beforeMaterial->properties, afterMaterial->properties);
    } else if (const MaterialBatchEditValue* beforeBatch = std::get_if<MaterialBatchEditValue>(&before)) {
        const auto* afterBatch = std::get_if<MaterialBatchEditValue>(&after);
        valuesEqual = afterBatch != nullptr && beforeBatch->entries.size() == afterBatch->entries.size();
        for (size_t i = 0; valuesEqual && i < beforeBatch->entries.size(); ++i) {
            valuesEqual = beforeBatch->entries[i].materialIndex == afterBatch->entries[i].materialIndex &&
                scene::materialPropertiesEqual(beforeBatch->entries[i].properties, afterBatch->entries[i].properties);
        }
    } else if (const auto* beforePrimitive = std::get_if<PrimitiveTransformEditValue>(&before)) {
        const auto* afterPrimitive = std::get_if<PrimitiveTransformEditValue>(&after);
        valuesEqual = afterPrimitive && beforePrimitive->renderNodeIndex == afterPrimitive->renderNodeIndex &&
            scene::matrixNearlyEqual(beforePrimitive->localTransform, afterPrimitive->localTransform);
    } else if (const auto* beforeDecal = std::get_if<DecalTransformEditValue>(&before)) {
        const auto* afterDecal = std::get_if<DecalTransformEditValue>(&after);
        valuesEqual = afterDecal != nullptr && beforeDecal->id == afterDecal->id &&
            scene::matrixNearlyEqual(beforeDecal->worldMatrix, afterDecal->worldMatrix);
    } else if (const auto* beforeItem = std::get_if<WorldItemTransformEditValue>(&before)) {
        const auto* afterItem = std::get_if<WorldItemTransformEditValue>(&after);
        valuesEqual = afterItem && beforeItem->item == afterItem->item &&
            editor::worldItemGizmoTransformsEqual(beforeItem->transform, afterItem->transform, beforeItem->operation);
    } else if (const auto* beforePlacement = std::get_if<TerrainPlacementEditValue>(&before)) {
        const auto* afterPlacement = std::get_if<TerrainPlacementEditValue>(&after);
        valuesEqual = afterPlacement && beforePlacement->id == afterPlacement->id &&
            beforePlacement->enabled == afterPlacement->enabled;
    }
    const auto* beforeMaterial = std::get_if<MaterialEditValue>(&before);
    const auto* afterMaterial = std::get_if<MaterialEditValue>(&after);
    const auto* beforeBatch = std::get_if<MaterialBatchEditValue>(&before);
    const auto* afterBatch = std::get_if<MaterialBatchEditValue>(&after);
    bool validTarget;
    if (beforeMaterial) {
        validTarget = afterMaterial != nullptr && beforeMaterial->materialIndex == afterMaterial->materialIndex &&
            beforeMaterial->materialIndex >= 0 &&
            static_cast<size_t>(beforeMaterial->materialIndex) < scene_.materials().size();
    } else if (beforeBatch) {
        validTarget = afterBatch != nullptr && !beforeBatch->entries.empty() &&
            beforeBatch->entries.size() == afterBatch->entries.size();
        for (size_t i = 0; validTarget && i < beforeBatch->entries.size(); ++i) {
            const int32_t idx = beforeBatch->entries[i].materialIndex;
            validTarget = idx == afterBatch->entries[i].materialIndex &&
                idx >= 0 && static_cast<size_t>(idx) < scene_.materials().size();
        }
    } else if (const auto* beforeDecal = std::get_if<DecalTransformEditValue>(&before)) {
        const auto* afterDecal = std::get_if<DecalTransformEditValue>(&after);
        validTarget = afterDecal && afterDecal->id == beforeDecal->id && findDecal(beforeDecal->id);
    } else if (const auto* beforeItem = std::get_if<WorldItemTransformEditValue>(&before)) {
        const auto* afterItem = std::get_if<WorldItemTransformEditValue>(&after);
        validTarget = afterItem && beforeItem->item == afterItem->item && findWorldItemIndex(beforeItem->item);
    } else if (const auto* beforePlacement = std::get_if<TerrainPlacementEditValue>(&before)) {
        const auto* afterPlacement = std::get_if<TerrainPlacementEditValue>(&after);
        validTarget = afterPlacement && afterPlacement->id == beforePlacement->id &&
            scene_.terrainPlacementObject(beforePlacement->id) != scene::kNullSceneEntity;
    } else {
        validTarget = object != scene::kNullSceneEntity && scene_.sceneGraph().object(object);
    }
    if (!validTarget ||
        sceneLifetimeRevision != scene_.sceneGraph().lifetimeRevision() ||
        valuesEqual) {
        updateSceneDirtyState();
        return;
    }
    if (transformCommandCursor_ < transformCommands_.size()) {
        transformCommands_.erase(
            transformCommands_.begin() + static_cast<ptrdiff_t>(transformCommandCursor_),
            transformCommands_.end());
        if (savedTransformCommandCursor_ > static_cast<int64_t>(transformCommandCursor_)) {
            savedTransformCommandCursor_ = -1;
        }
    }
    transformCommands_.push_back(SceneEditCommand{
        .object = object,
        .sceneLifetimeRevision = sceneLifetimeRevision,
        .before = std::move(before),
        .after = std::move(after),
    });
    ++transformCommandCursor_;
    constexpr size_t kTransformCommandCapacity = 256;
    if (transformCommands_.size() > kTransformCommandCapacity) {
        transformCommands_.erase(transformCommands_.begin());
        --transformCommandCursor_;
        if (savedTransformCommandCursor_ > 0) {
            --savedTransformCommandCursor_;
        } else if (savedTransformCommandCursor_ == 0) {
            savedTransformCommandCursor_ = -1;
        }
    }
    updateSceneDirtyState();
}

void EditorApplication::pushTransformCommand(
    scene::SceneEntity object,
    uint64_t sceneLifetimeRevision,
    const float4x4& before,
    const float4x4& after)
{
    pushSceneEditCommand(object, sceneLifetimeRevision, before, after);
}

void EditorApplication::beginInspectorPropertyEdit(
    scene::SceneEntity object,
    uint64_t sceneLifetimeRevision,
    SceneEditValue before)
{
    const auto* previousMaterial = std::get_if<MaterialEditValue>(&inspectorPropertyStartValue_);
    const auto* nextMaterial = std::get_if<MaterialEditValue>(&before);
    const bool materialTargetChanged = previousMaterial != nullptr && nextMaterial != nullptr &&
        previousMaterial->materialIndex != nextMaterial->materialIndex;
    if (inspectorPropertyEditing_ &&
        (inspectorPropertyEditingObject_ != object ||
            inspectorPropertyEditingSceneLifetime_ != sceneLifetimeRevision ||
            inspectorPropertyStartValue_.index() != before.index() || materialTargetChanged)) {
        finishActiveInspectorPropertyTransaction();
    }
    if (inspectorPropertyEditing_) {
        return;
    }
    inspectorPropertyEditing_ = true;
    inspectorPropertyEditingObject_ = object;
    inspectorPropertyEditingSceneLifetime_ = sceneLifetimeRevision;
    inspectorPropertyStartValue_ = std::move(before);
}

void EditorApplication::finishActiveInspectorPropertyTransaction()
{
    if (!inspectorPropertyEditing_) {
        return;
    }

    SceneEditValue after = inspectorPropertyStartValue_;
    const scene::ConstSceneObject object =
        inspectorPropertyEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision()
        ? scene_.sceneGraph().object(inspectorPropertyEditingObject_)
        : scene::ConstSceneObject{};
    bool hasAfter = false;
    if (const auto* material = std::get_if<MaterialEditValue>(&inspectorPropertyStartValue_)) {
        if (inspectorPropertyEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision() &&
            material->materialIndex >= 0 &&
            static_cast<size_t>(material->materialIndex) < scene_.materials().size()) {
            after = MaterialEditValue{material->materialIndex, scene_.materials()[material->materialIndex]};
            hasAfter = true;
        }
    } else if (std::holds_alternative<scene::CameraProperties>(inspectorPropertyStartValue_)) {
        if (const scene::CameraComponent* camera =
                object.tryGetComponent<scene::CameraComponent>()) {
            after = camera->properties;
            hasAfter = true;
        }
    } else if (std::holds_alternative<scene::LightProperties>(inspectorPropertyStartValue_)) {
        if (const scene::LightComponent* light =
                object.tryGetComponent<scene::LightComponent>()) {
            after = light->properties;
            hasAfter = true;
        }
    }

    if (hasAfter) {
        pushSceneEditCommand(
            inspectorPropertyEditingObject_,
            inspectorPropertyEditingSceneLifetime_,
            inspectorPropertyStartValue_,
            std::move(after));
    }
    inspectorPropertyEditing_ = false;
    inspectorPropertyEditingObject_ = scene::kNullSceneEntity;
    inspectorPropertyEditingSceneLifetime_ = 0;
    inspectorPropertyStartValue_ = float4x4::Identity();
}

bool EditorApplication::applySceneEditValue(
    scene::SceneEntity object,
    const SceneEditValue& value)
{
    if (const auto* placement = std::get_if<TerrainPlacementEditValue>(&value)) {
        const auto previousObject = scene_.terrainPlacementObject(placement->id);
        std::string error;
        if (!scene_.setTerrainPlacementEnabled(placement->id, placement->enabled, error)) {
            sceneStatus_ = std::move(error);
            return false;
        }
        if (!placement->enabled && sceneSelection_.object == previousObject) { sceneSelection_ = {}; }
        notifyScenePropertiesChanged();
        return true;
    }
    if (const auto* transform = std::get_if<WorldItemTransformEditValue>(&value)) {
        const auto current = worldItemTransform(transform->item);
        return current && (editor::worldItemGizmoTransformsEqual(*current, transform->transform, transform->operation) ||
            setWorldItemTransform(transform->item, transform->transform, transform->operation));
    }
    if (const auto* transform = std::get_if<DecalTransformEditValue>(&value)) {
        const auto* decal = findDecal(transform->id);
        return decal && setDecalWorldMatrix(*decal, transform->worldMatrix);
    }
    if (const auto* transform = std::get_if<PrimitiveTransformEditValue>(&value)) {
        if (!scene_.setRenderNodeLocalTransform(transform->renderNodeIndex, transform->localTransform)) { return false; }
        notifySceneTransformChanged(true);
        return true;
    }
    const auto validMaterialEdit = [this](const MaterialEditValue& entry) {
        return entry.materialIndex >= 0 && static_cast<size_t>(entry.materialIndex) < scene_.materials().size() &&
            materialProgramControls(entry.materialIndex, entry.properties.valueProgram).accepts(entry.properties);
    };
    if (const auto* batch = std::get_if<MaterialBatchEditValue>(&value)) {
        if (batch->entries.empty()) { return false; }
        for (const auto& entry : batch->entries) {
            if (!validMaterialEdit(entry)) { return false; }
        }
        std::vector<MaterialEditValue> rollback;
        rollback.reserve(batch->entries.size());
        bool anyChanged = false;
        bool anyAlphaModeChanged = false;
        for (const auto& entry : batch->entries) {
            const auto previous = scene_.materials()[entry.materialIndex];
            if (scene::materialPropertiesEqual(previous, entry.properties)) { continue; }
            if (!scene_.setMaterialProperties(entry.materialIndex, entry.properties)) {
                for (auto it = rollback.rbegin(); it != rollback.rend(); ++it) {
                    (void)scene_.setMaterialProperties(it->materialIndex, it->properties);
                }
                return false;
            }
            anyAlphaModeChanged |= previous.alphaMode != entry.properties.alphaMode;
            anyChanged = true;
            rollback.push_back(MaterialEditValue{entry.materialIndex, previous});
        }
        if (anyChanged) { notifySceneMaterialsChanged(anyAlphaModeChanged); }
        return true;
    }
    if (const auto* material = std::get_if<MaterialEditValue>(&value)) {
        if (!validMaterialEdit(*material)) { return false; }
        const auto& current = scene_.materials()[material->materialIndex];
        const bool alphaModeChanged = current.alphaMode != material->properties.alphaMode;
        if (scene::materialPropertiesEqual(current, material->properties)) {
            return true;
        }
        if (!scene_.setMaterialProperties(material->materialIndex, material->properties)) {
            return false;
        }
        notifySceneMaterialsChanged(alphaModeChanged);
        return true;
    }
    if (const float4x4* matrix = std::get_if<float4x4>(&value)) {
        const uint64_t previousGeometryTransformRevision = scene_.geometryTransformRevision();
        if (!scene_.setObjectLocalMatrix(object, *matrix)) {
            return false;
        }
        notifySceneTransformChanged(
            previousGeometryTransformRevision != scene_.geometryTransformRevision());
        return true;
    }
    if (const scene::CameraProperties* camera =
            std::get_if<scene::CameraProperties>(&value)) {
        if (!scene_.setObjectCameraProperties(object, *camera)) {
            return false;
        }
        notifyScenePropertiesChanged();
        return true;
    }
    const scene::LightProperties* light = std::get_if<scene::LightProperties>(&value);
    if (light == nullptr || !scene_.setObjectLightProperties(object, *light)) {
        return false;
    }
    renderWorld_.setLighting(scene_.lighting());
    renderWorld_.setWorldEnvironment(scene_.worldEnvironment());
    notifyScenePropertiesChanged();
    return true;
}

void EditorApplication::updateSceneDirtyState()
{
    const bool transformDirty = savedTransformCommandCursor_ < 0 ||
        static_cast<int64_t>(transformCommandCursor_) != savedTransformCommandCursor_;
    scene_.setDirty(sceneNonTransformDirty_ || transformDirty);
}

void EditorApplication::finishViewportGizmoTransaction()
{
    if (gizmoWasUsing_ && gizmoEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision()) {
        const auto editedObject = scene_.sceneGraph().object(gizmoEditingObject_);
        if (const auto* primitive = std::get_if<PrimitiveTransformEditValue>(&gizmoStartValue_)) {
            const auto& instance = scene_.renderNodes()[primitive->renderNodeIndex];
            pushSceneEditCommand(gizmoEditingObject_, gizmoEditingSceneLifetime_, gizmoStartValue_,
                PrimitiveTransformEditValue{primitive->renderNodeIndex, instance.localTransform});
        } else if (const auto* before = std::get_if<DecalTransformEditValue>(&gizmoStartValue_)) {
            if (const auto* decal = findDecal(before->id)) {
                pushSceneEditCommand(scene::kNullSceneEntity, gizmoEditingSceneLifetime_, gizmoStartValue_,
                    DecalTransformEditValue{decal->id, decal->worldFromDecal});
            }
        } else if (const auto* before = std::get_if<WorldItemTransformEditValue>(&gizmoStartValue_)) {
            if (const auto after = worldItemTransform(before->item)) {
                pushSceneEditCommand(scene::kNullSceneEntity, gizmoEditingSceneLifetime_, gizmoStartValue_,
                    WorldItemTransformEditValue{before->item, *after, before->operation});
            }
        } else if (const auto* transform = editedObject.tryGetComponent<scene::TransformComponent>()) {
            pushSceneEditCommand(gizmoEditingObject_, gizmoEditingSceneLifetime_, gizmoStartValue_, transform->localMatrix);
        }
    }
    if (ImGuizmo::IsUsingAny()) {
        ImGuizmo::Enable(false);
        ImGuizmo::Enable(true);
    }
    gizmoWasUsing_ = false;
    gizmoStartValue_ = float4x4::Identity();
    gizmoEditingObject_ = scene::kNullSceneEntity;
    gizmoEditingSceneLifetime_ = 0;
    viewportGizmoCapturingMouse_ = false;
}

void EditorApplication::finishActiveTransformTransactions()
{
    if (gizmoWasUsing_) { finishViewportGizmoTransaction(); }
    if (inspectorTransformEditing_) {
        const scene::ConstSceneObject editedObject =
            inspectorEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision()
            ? scene_.sceneGraph().object(inspectorEditingObject_)
            : scene::ConstSceneObject{};
        if (const scene::TransformComponent* transform =
                editedObject.tryGetComponent<scene::TransformComponent>()) {
            pushTransformCommand(
                inspectorEditingObject_,
                inspectorEditingSceneLifetime_,
                inspectorStartLocalMatrix_,
                transform->localMatrix);
        }
        inspectorTransformEditing_ = false;
        inspectorEditingObject_ = scene::kNullSceneEntity;
        inspectorEditingSceneLifetime_ = 0;
    }
    finishActiveInspectorPropertyTransaction();
}

void EditorApplication::undoTransform()
{
    finishActiveTransformTransactions();
    if (transformCommandCursor_ == 0) {
        return;
    }
    --transformCommandCursor_;
    const SceneEditCommand& command = transformCommands_[transformCommandCursor_];
    if (command.sceneLifetimeRevision != scene_.sceneGraph().lifetimeRevision() ||
        !applySceneEditValue(command.object, command.before)) {
        ++transformCommandCursor_;
        return;
    }
    updateSceneDirtyState();
}

void EditorApplication::redoTransform()
{
    finishActiveTransformTransactions();
    if (transformCommandCursor_ >= transformCommands_.size()) {
        return;
    }
    const SceneEditCommand& command = transformCommands_[transformCommandCursor_];
    if (command.sceneLifetimeRevision != scene_.sceneGraph().lifetimeRevision() ||
        !applySceneEditValue(command.object, command.after)) {
        return;
    }
    ++transformCommandCursor_;
    updateSceneDirtyState();
}

void EditorApplication::resetTransformHistory()
{
    inspectorPrograms_.clear();
    terrainPlacementKind_.reset();
    transformCommands_.clear();
    transformCommandCursor_ = 0;
    savedTransformCommandCursor_ = 0;
    gizmoWasUsing_ = false;
    gizmoEditingObject_ = scene::kNullSceneEntity;
    gizmoEditingSceneLifetime_ = 0;
    inspectorTransformEditing_ = false;
    inspectorEditingObject_ = scene::kNullSceneEntity;
    inspectorEditingSceneLifetime_ = 0;
    inspectorPropertyEditing_ = false;
    inspectorPropertyEditingObject_ = scene::kNullSceneEntity;
    inspectorPropertyEditingSceneLifetime_ = 0;
    inspectorPropertyStartValue_ = float4x4::Identity();
    sceneNonTransformDirty_ = false;
    environmentEditBaselineValid_ = false;
    environmentEditBaselineUserEdited_ = false;
    environmentEditBaselineFromSample_ = false;
    scenePicker_.clear();
    scene_.setDirty(false);
}

namespace {

std::filesystem::path suggestDocumentCopy(const std::filesystem::path& source,
    std::string_view suffix, std::string_view extension)
{
    const auto name = io::pathUtf8(source.filename());
    const auto stem = name.ends_with(extension) ? name.substr(0, name.size() - extension.size()) : name;
    for (size_t index = 1;; ++index) {
        const auto number = index == 1 ? std::string{} : "-" + std::to_string(index);
        const auto candidate = source.parent_path() /
            io::pathFromUtf8(stem + std::string(suffix) + number + std::string(extension));
        std::error_code error;
        if (!std::filesystem::exists(candidate, error)) { return candidate; }
    }
}

render::Result<> updateWatchedDocument(const scene::SceneDocument& scene,
    editor::CharacterAssetWatch& inputs, std::string& error) try
{
    const auto& doc = scene.documentPath();
    const auto& text = scene.savedDocumentText();
    if (!text) { inputs.sceneFile = scene.sourcePath(); }
    inputs.trackDocument(doc, text);

    // Only the document's own dependencies can change on a local save. Keep
    // all other asset stamps, including exports made while polling was paused.
    std::vector<std::filesystem::path> files;
    for (const auto& groom : scene.groomInstances()) {
        if (!groom.assetPath.empty()) { files.push_back(groom.assetPath); }
    }
    if (text) {
        const auto contents = nlohmann::json::parse(*text);
        if (const auto materials = contents.find("materials"); materials != contents.end()) {
            for (const auto& item : *materials) {
                if (!item.contains("materialAsset")) { continue; }
                const auto& binding = item.at("materialAsset");
                material::MaterialAssetLibrary library(doc.parent_path() /
                    io::pathFromUtf8(binding.at("root").get_ref<const std::string&>()));
                material::ResolvedMaterialInstance instance;
                if (!library.resolve(binding.at("uri").get<std::string>(), instance, error)) {
                    return render::makeError(render::Error::InvalidArgument);
                }
                for (const auto& uri : instance.dependencies) { files.push_back(library.pathFor(uri)); }
                for (const auto& resource : instance.resources) {
                    if (resource.is_null()) { continue; }
                    const auto& uri = resource.at("uri").get_ref<const std::string&>();
                    if (uri.starts_with("asset://")) { files.push_back(library.pathFor(uri)); }
                }
            }
        }
    }
    inputs.setDocumentAssets(files);
    return {};
} catch (const std::exception& e) {
    error = e.what();
    return render::makeError(render::Error::Failure);
}

} // namespace

bool EditorApplication::saveScene(scene::SceneDocument::SaveMode mode)
{
    finishActiveTransformTransactions();
    sceneSaveError_.clear();
    std::string message;
    bool wroteFile = false;
    if (!scene_.save(message, mode, &wroteFile)) {
        sceneStatus_ = std::move(message);
        if (scene_.hasSaveConflict() && mode == scene::SceneDocument::SaveMode::CheckDisk) {
            sceneCopyPath_ = displayPathForProperty(
                suggestDocumentCopy(scene_.documentPath(), "-local", ".metallic_scene.json"));
        } else {
            sceneSaveError_ = sceneStatus_;
        }
        return false;
    }
    const bool persistedEnvironmentEdit = sceneNonTransformDirty_ &&
        environmentEditBaselineValid_;
    savedTransformCommandCursor_ = static_cast<int64_t>(transformCommandCursor_);
    sceneNonTransformDirty_ = false;
    if (persistedEnvironmentEdit) {
        environmentUserEdited_ = false;
    }
    environmentEditBaselineValid_ = false;
    environmentEditBaselineUserEdited_ = false;
    environmentEditBaselineFromSample_ = false;
    scene_.setDirty(false);
    retireDraft(Document::Scene);
    sceneStatus_ = std::move(message);
    if (wroteFile || mode == scene::SceneDocument::SaveMode::ReplaceConflictingVersion) {
        // A same-document reload may already have read the old bytes. Installing
        // it after this save would roll the viewport back and clear undo.
        if (pendingSceneLoad_.valid() || readySceneLoad_) {
            const auto target = readySceneLoad_ ? readySceneLoad_->documentPath() :
                lowerPathExtension(pendingSceneLoadPath_) == ".json" ? pendingSceneLoadPath_ :
                scene::SceneDocument::sidecarPathForSource(pendingSceneLoadPath_);
            std::error_code ec;
            if (target == scene_.documentPath() || std::filesystem::equivalent(target, scene_.documentPath(), ec)) {
                if (reloadingPresetPath_ && characterWatch_) { characterWatch_->supersedeRefresh(); }
                pendingLookDevPreset_.reset();
                preserveCameraForNextSceneLoad_ = false;
                cancelSceneLoad();
                sceneStatus_ += " Cancelled the older reload.";
            }
        }
        syncSavedSceneWatch();
    }
    return true;
}

void EditorApplication::syncSavedSceneWatch()
{
    if (characterWatch_) {
        std::string error;
        if (!updateWatchedDocument(scene_, *characterWatch_, error)) {
            sceneStatus_ += " Could not update watched dependencies: " + error;
            spdlog::warn("[CharacterWatch] {}", sceneStatus_);
        }
    }
}

std::filesystem::path EditorApplication::localDocumentDirectory() const
{
    const auto root = smokeTest_ ? std::filesystem::current_path() : std::filesystem::path(PROJECT_SOURCE_DIR);
    return root / ".metallic-local";
}

void EditorApplication::refreshRecoveryList()
{
    recoveryListInitialized_ = true;
    auto entries = editor::findDrafts(localDocumentDirectory() / "drafts", drafts_);
    if (!entries) {
        draftError_ = entries.error();
        return;
    }
    recoveries_ = std::move(*entries);
}

bool EditorApplication::writeDraft(Document document, bool immediate) try
{
    auto& slot = drafts_[static_cast<size_t>(document)];
    if (slot.pending.valid()) { slot.file = slot.pending.get(); }
    if (slot.path.empty()) {
        slot.path = editor::newDraftPath(localDocumentDirectory() / "drafts", document, documentPath(document));
    }
    std::string bytes;
    switch (document) {
    case Document::Scene:
        if (!scene_.serializeDocument(slot.path, bytes, draftError_)) { return false; }
        break;
    case Document::MaterialGraph:
        if (!materialGraphEditor_.serializeGraph(bytes, draftError_)) { return false; }
        break;
    case Document::MaterialSource:
        bytes = materialGraphEditor_.sourceHistory_.current();
        break;
    case Document::RenderGraph: {
        auto graph = renderGraph_;
        graph.setViewProperties({{"camera", viewportView_.cameraProperties()},
            {"renderResolution", viewportView_.renderResolutionProperties()},
            {"temporalJitter", viewportView_.temporalJitter()}});
        bytes = render::serializeRenderGraphToString(graph);
        // A requested Keep must never dismiss the editor with an unreadable
        // draft. Check the actual round trip without requesting GPU work.
        if (immediate) {
            render::RenderGraph checked;
            std::string message;
            if (!render::deserializeRenderGraphFromString(bytes, checked, message, render::RenderGraphLoadMode::Draft)) {
                draftError_ = std::move(message);
                return false;
            }
        }
        break;
    }
    }

    if (!immediate) {
        // The worker owns immutable bytes only. Never use a live scene, graph,
        // ImGui context or GPU fence from the file writer.
        slot.pending = std::async(std::launch::async, editor::publishDraft,
            slot.path, std::move(bytes), slot.file.version);
        return true;
    }
    slot.file = editor::publishDraft(slot.path, std::move(bytes), std::move(slot.file.version));
    if (!slot.file.error.empty()) { draftError_ = slot.file.error; return false; }
    return true;
} catch (const std::exception& error) {
    draftError_ = error.what();
    return false;
}

void EditorApplication::retireDraft(Document document, bool keep)
{
    auto& slot = drafts_[static_cast<size_t>(document)];
    if (slot.pending.valid()) { slot.file = slot.pending.get(); }
    bool refresh = keep;
    if (!slot.file.error.empty() && slot.file.error == draftError_) { draftError_.clear(); }
    if (slot.file.version && !keep) {
        if (auto result = editor::removePublishedDraft(slot.path, *slot.file.version); !result) {
            draftError_ = result.error();
            refresh = true;
        }
    }
    slot = {};
    if (refresh) { refreshRecoveryList(); }
}

void EditorApplication::updateDrafts()
{
    if (!recoveryListInitialized_) { refreshRecoveryList(); }
    const auto now = std::chrono::steady_clock::now();
    const auto dirty = dirtyDocuments();
    const auto revision = [&](Document document) -> uint64_t {
        switch (document) {
        case Document::Scene: return scene_.editRevision();
        case Document::MaterialGraph: return materialGraphEditor_.graphHistory_.revision();
        case Document::MaterialSource: return materialGraphEditor_.sourceHistory_.revision();
        case Document::RenderGraph: return renderHistory_.revision();
        }
        return 0;
    };
    for (auto document : editor::kDocuments) {
        auto& slot = drafts_[static_cast<size_t>(document)];
        if (slot.pending.valid()) {
            if (slot.pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready) { continue; }
            if (!slot.file.error.empty() && slot.file.error == draftError_) { draftError_.clear(); }
            slot.file = slot.pending.get();
            if (!slot.file.error.empty()) {
                draftError_ = slot.file.error;
                slot.due = now + std::chrono::seconds(30);
            }
        }
        if (!(dirty & editor::bit(document))) {
            if (!slot.path.empty() || slot.revision) { retireDraft(document); }
            continue;
        }
        const auto current = revision(document);
        if (slot.revision != current) {
            slot.revision = current;
            slot.due = now + std::chrono::seconds(2);
        }
        if (slot.due == std::chrono::steady_clock::time_point{} || slot.due > now ||
            ImGui::IsMouseDown(ImGuiMouseButton_Left)) { continue; }
        slot.due = {};
        if (!writeDraft(document, false)) {
            slot.file.error = draftError_;
            slot.due = now + std::chrono::seconds(30);
        }
    }
}

void EditorApplication::drawRecoveryModal()
{
    const char* title = "Recover Drafts";
    ImGui::OpenPopup(title);
    if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) { return; }
    ImGui::TextUnformatted("Restore as an unsaved local copy. Originals and recovery files are preserved.");
    if (!draftError_.empty()) { ImGui::TextWrapped("%s", draftError_.c_str()); }
    if (recoveries_.empty()) { ImGui::TextDisabled("No previous drafts."); }
    bool refresh = false;
    std::optional<editor::RecoveryEntry> restore;
    if (!recoveries_.empty()) {
        ImGui::BeginChild("DraftList", {720 * mainScale_, 280 * mainScale_}, true);
        for (const auto& entry : recoveries_) {
            const auto path = io::pathUtf8(entry.path);
            ImGui::PushID(path.c_str());
            ImGui::Text("%s   %s UTC", editor::documentName(entry.document),
                std::format("{:%F %T}", std::chrono::floor<std::chrono::seconds>(
                    std::chrono::clock_cast<std::chrono::system_clock>(entry.modified))).c_str());
            ImGui::SameLine();
            if (ImGui::SmallButton("Restore")) { restore = entry; }
            ImGui::SameLine();
            if (deleteDraftPath_ == entry.path) {
                if (ImGui::SmallButton("Confirm Delete")) {
                    std::error_code ec;
                    if (std::filesystem::last_write_time(entry.path, ec) != entry.modified || ec) {
                        draftError_ = "Draft changed. Review the refreshed list before deleting.";
                    } else {
                        std::filesystem::remove(entry.path, ec);
                        if (ec) { draftError_ = "Cannot delete " + path; }
                    }
                    deleteDraftPath_.clear();
                    refresh = true;
                }
                ImGui::SameLine();
                if (ImGui::SmallButton("Keep")) { deleteDraftPath_.clear(); }
            } else if (ImGui::SmallButton("Delete...")) { deleteDraftPath_ = entry.path; }
            ImGui::TextWrapped("%s", editor::draftSourceName(entry.document, entry.path).c_str());
            ImGui::SetItemTooltip("%s", path.c_str());
            ImGui::Separator();
            ImGui::PopID();
        }
        ImGui::EndChild();
    }
    if (ImGui::Button("Refresh") || refresh) { refreshRecoveryList(); }
    ImGui::SameLine();
    if (ImGui::Button("Close") || ImGui::IsKeyPressed(ImGuiKey_Escape) || restore) {
        recoveryDialog_ = false;
        deleteDraftPath_.clear();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
    if (restore) {
        recoveryDocument_ = restore->document;
        draftError_.clear();
        if (recoveryDocument_ == Document::Scene) {
            // Parse and stage first. The ordinary async commit guard handles
            // edits made both before and during a recovery attempt.
            recoverDraft(restore->path);
        } else {
            requestPendingSceneAction(PendingSceneAction::RecoverDraft, restore->path);
        }
    }
}

void EditorApplication::recoverDraft(const std::filesystem::path& path)
{
    const auto document = recoveryDocument_;
    if (document == Document::Scene) {
        pendingLookDevPreset_.reset();
        beginSceneLoad(path, false);
        recoveringScene_ = pendingSceneLoad_.valid();
        if (!recoveringScene_) { draftError_ = sceneStatus_; }
        return;
    }
    const auto copy = suggestDocumentCopy(localDocumentDirectory() / "recovered" /
        io::pathFromUtf8(editor::draftSourceName(document, path)), "", editor::documentExtension(document));
    if (document == Document::RenderGraph) {
        io::DocumentText bytes;
        render::RenderGraph graph;
        if (!io::readDocument(path, bytes, draftError_)) { return; }
        if (!bytes) { draftError_ = "Draft is missing: " + io::pathUtf8(path); return; }
        if (!render::deserializeRenderGraphFromString(*bytes, graph, draftError_, render::RenderGraphLoadMode::Draft)) {
            return;
        }
        const auto& view = graph.viewProperties();
        render::RenderView checked;
        if ((view.contains("camera") && !checked.setCameraProperties(view.at("camera"))) ||
            (view.contains("renderResolution") && !checked.setRenderResolutionProperties(view.at("renderResolution"))) ||
            (view.contains("temporalJitter") && !view.at("temporalJitter").is_boolean())) {
            draftError_ = "Invalid render graph draft view.";
            return;
        }
        draftError_.clear();
        samplePipelineCache_.reset();
        renderGraph_ = std::move(graph);
        graphDocumentPath_ = copy;
        graphFilePath_ = displayPathForProperty(copy);
        graphDocumentText_.reset();
        graphNewDocument_ = true;
        lookDevRenderPath_ = render::LookDevRenderPath::Comparison;
        initializeLookDevRenderPath();
        initializeViewportView();
        if (scene_.valid()) { applyLoadedSceneToRenderGraph(scene_.sourcePath()); }
        resetGraphSelection();
        renderHistory_.recover(renderGraph_);
        viewportCompileFailed_ = false;
        viewportPreviewValid_ = false;
        historyResources_.invalidateAll();
        copyToBuffer(renderGraph_.firstOutputName(), graphOutputBuffer_, sizeof(graphOutputBuffer_));
        setActivePreviewOutput(renderGraph_.firstOutputName());
        renderGraphStatus_ = "Recovered render graph as " + graphFilePath_;
        renderGraphEditorOpen_ = true;
    } else {
        const bool source = document == Document::MaterialSource;
        EditorMaterialGraph candidate;
        if (!(source ? candidate.loadSource(path) : candidate.load(path))) {
            draftError_ = candidate.status();
            return;
        }
        auto& editor = materialGraphEditor_;
        if (source) {
            editor.sourceFile_ = {};
            editor.sourcePath_ = io::pathUtf8(copy);
            editor.sourceHistory_.recover(candidate.sourceHistory_.current());
        } else {
            editor.graphFile_ = {};
            editor.path_ = io::pathUtf8(copy);
            editor.graphHistory_.recover(candidate.graph());
        }
        editor.restore(source);
        editor.textMode_ = source;
        editor.open = true;
        editor.setStatus("Recovered as " + io::pathUtf8(copy));
    }
    retireDraft(document);
}

EditorApplication::DocumentMask EditorApplication::dirtyDocuments() const
{
    DocumentMask mask = 0;
    if (scene_.dirty() || scene_.hasSaveConflict()) { mask |= editor::bit(Document::Scene); }
    if (materialGraphEditor_.graphHistory_.dirty()) { mask |= editor::bit(Document::MaterialGraph); }
    if (materialGraphEditor_.sourceHistory_.dirty()) { mask |= editor::bit(Document::MaterialSource); }
    if (renderHistory_.dirty()) { mask |= editor::bit(Document::RenderGraph); }
    return mask;
}

EditorApplication::DocumentMask EditorApplication::affectedDocuments(PendingSceneAction action) const
{
    using enum PendingSceneAction;
    switch (action) {
    case Exit:
    case SaveAll: return editor::kAllDocuments;
    case LoadScene: return editor::bit(Document::Scene) | (gpuDrivenScenesOnly_ ? editor::bit(Document::RenderGraph) : 0);
    case Clear:
    case CommitLoadedScene: return editor::bit(Document::Scene);
    case LoadSample:
    case LoadRenderGraph: return editor::bit(Document::Scene) | editor::bit(Document::RenderGraph);
    case CloseMaterial: return editor::kMaterialDocuments;
    case CloseRender:
    case ChangeRenderPath: return editor::bit(Document::RenderGraph);
    case LoadFromMaterial:
    case LoadMaterialGraph: return editor::bit(Document::MaterialGraph);
    case LoadMaterialSource: return editor::bit(Document::MaterialSource);
    case RecoverDraft: return editor::bit(recoveryDocument_);
    case None: return 0;
    }
    return 0;
}

EditorApplication::DocumentMask EditorApplication::promptedDocuments() const
{
    // On a source switch offer to save the whole workspace. A discard only
    // ever touches the documents actually being replaced.
    switch (pendingSceneAction_) {
    case PendingSceneAction::Clear:
    case PendingSceneAction::LoadScene:
    case PendingSceneAction::LoadSample:
    case PendingSceneAction::LoadRenderGraph: return dirtyDocuments();
    default: return dirtyDocuments() & affectedDocuments(pendingSceneAction_);
    }
}

std::filesystem::path EditorApplication::documentPath(Document document) const
{
    switch (document) {
    case Document::Scene: return scene_.documentPath();
    case Document::RenderGraph: return graphDocumentPath_;
    case Document::MaterialGraph:
    case Document::MaterialSource: return materialGraphEditor_.targetPath(document == Document::MaterialSource);
    }
    return {};
}

bool EditorApplication::saveDocument(Document document, bool useInput)
{
    documentError_.clear();
    switch (document) {
    case Document::Scene:
        if (!scene_.valid()) { return false; }
        if (saveScene()) { return true; }
        documentError_ = sceneSaveError_;
        return false;
    case Document::RenderGraph:
        saveRenderGraph(false, useInput);
        return !graphSaveDialog_;
    case Document::MaterialGraph:
    case Document::MaterialSource: {
        const bool source = document == Document::MaterialSource;
        const auto path = materialGraphEditor_.targetPath(source, useInput);
        if (materialGraphEditor_.saveFile(path, source)) {
            retireDraft(document);
            return true;
        }
        documentError_ = materialGraphEditor_.status();
        materialSaveDialog_ = document;
        materialCopyPath_ = io::pathUtf8(suggestDocumentCopy(path, "-copy", editor::documentExtension(document)));
        return false;
    }
    }
    return false;
}

void EditorApplication::savePendingDocuments()
{
    resumePendingSave_ = false;
    for (auto document : editor::kDocuments) {
        if (!(promptedDocuments() & editor::bit(document))) { continue; }
        if (!saveDocument(document)) {
            // A successful Save As or confirmed conflict continues the same
            // request next frame. Cancellation aborts the original operation.
            resumePendingSave_ = graphSaveDialog_ || materialSaveDialog_ || scene_.hasSaveConflict();
            return;
        }
    }
    executePendingSceneAction();
}

void EditorApplication::drawMaterialSaveModal()
{
    const auto document = *materialSaveDialog_;
    const char* title = "Save Material Document As";
    ImGui::OpenPopup(title);
    if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) { return; }
    ImGui::TextWrapped("%s: %s", editor::documentName(document), documentError_.c_str());
    ImGui::TextDisabled("Choose a new file. Existing files are protected.");
    ImGui::SetNextItemWidth(540.0f * mainScale_);
    inputUtf8Text("##MaterialCopyPath", materialCopyPath_);
    ImGui::BeginDisabled(materialCopyPath_.empty());
    if (ImGui::Button("Save Copy")) {
        const auto path = io::pathFromUtf8(materialCopyPath_).lexically_normal();
        if (path == documentPath(document).lexically_normal()) {
            documentError_ = "Choose a different filename.";
        } else if (materialGraphEditor_.saveFile(path, document == Document::MaterialSource)) {
            retireDraft(document);
            materialSaveDialog_.reset();
            documentError_.clear();
            ImGui::CloseCurrentPopup();
        } else {
            documentError_ = materialGraphEditor_.status();
        }
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        materialSaveDialog_.reset();
        cancelPendingSceneAction();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void EditorApplication::requestPendingSceneAction(
    PendingSceneAction action,
    std::filesystem::path path,
    std::string value)
{
    finishActiveTransformTransactions();
    finishRenderGraphInput();
    sceneSaveError_.clear();
    documentError_.clear();
    pendingSceneAction_ = action;
    pendingScenePath_ = std::move(path);
    pendingSceneValue_ = std::move(value);
    if (action == PendingSceneAction::SaveAll) {
        savePendingDocuments();
    } else if (!promptedDocuments() && !scene_.hasSaveConflict()) {
        executePendingSceneAction();
    }
}

void EditorApplication::executePendingSceneAction()
{
    const PendingSceneAction action = pendingSceneAction_;
    const std::filesystem::path path = std::move(pendingScenePath_);
    const std::string value = std::move(pendingSceneValue_);
    pendingSceneAction_ = PendingSceneAction::None;
    pendingScenePath_.clear();
    pendingSceneValue_.clear();
    resumePendingSave_ = false;
    documentError_.clear();

    switch (action) {
    case PendingSceneAction::Clear:
        cancelSceneLoad();
        samplePipelineCache_.reset();
        scene_.clear();
        renderWorld_.setLighting({});
        renderWorld_.setWorldEnvironment({});
        renderWorld_.notifySceneChanged();
        resetTransformHistory();
        sceneSelection_ = SceneSelection{};
        historyResources_.invalidateAll();
        viewportPreviewValid_ = false;
        sceneStatus_ = "No scene loaded.";
        break;
    case PendingSceneAction::Exit:
        // Include the case where undo reached a clean baseline just before
        // the OS close event, ahead of the next background cleanup tick.
        for (auto document : editor::kDocuments) { retireDraft(document); }
        running_ = false;
        break;
    case PendingSceneAction::LoadScene:
        sceneFilePath_ = io::pathUtf8(path);
        loadScene();
        break;
    case PendingSceneAction::LoadRenderGraph:
        graphFilePath_ = io::pathUtf8(path);
        loadRenderGraph(true);
        break;
    case PendingSceneAction::LoadSample:
        loadBuiltInSample(value.c_str(), true);
        break;
    case PendingSceneAction::CommitLoadedScene:
        if (readySceneLoad_ != nullptr) {
            commitLoadedScene(std::move(readySceneLoad_));
        }
        break;
    case PendingSceneAction::CloseMaterial:
        materialGraphEditor_.open = false;
        if (editor::bit(focusedDocument_) & editor::kMaterialDocuments) { focusedDocument_ = Document::Scene; }
        break;
    case PendingSceneAction::CloseRender:
        renderGraphEditorOpen_ = false;
        if (focusedDocument_ == Document::RenderGraph) { focusedDocument_ = Document::Scene; }
        break;
    case PendingSceneAction::LoadMaterialGraph:
        if (materialGraphEditor_.load(path)) { retireDraft(Document::MaterialGraph); }
        break;
    case PendingSceneAction::LoadMaterialSource:
        if (materialGraphEditor_.loadSource(path)) { retireDraft(Document::MaterialSource); }
        break;
    case PendingSceneAction::LoadFromMaterial:
        try {
            if (materialGraphEditor_.loadFromJson(nlohmann::json::parse(value))) {
                retireDraft(Document::MaterialGraph);
            }
        } catch (const nlohmann::json::exception& error) { materialGraphEditor_.setStatus(error.what()); }
        break;
    case PendingSceneAction::ChangeRenderPath:
        setLookDevRenderPath(pendingRenderPath_);
        break;
    case PendingSceneAction::RecoverDraft:
        recoverDraft(path);
        break;
    case PendingSceneAction::SaveAll:
    case PendingSceneAction::None:
        break;
    }
}

bool EditorApplication::documentPromptOpen() const
{
    return pendingSceneAction_ != PendingSceneAction::None || scene_.hasSaveConflict() ||
        graphSaveDialog_ || materialSaveDialog_ || recoveryDialog_ || resumePendingSave_;
}

void EditorApplication::cancelPendingSceneAction()
{
    if ((pendingSceneAction_ == PendingSceneAction::LoadScene ||
            pendingSceneAction_ == PendingSceneAction::CommitLoadedScene) && pendingLookDevPreset_) {
        pendingLookDevPreset_.reset();
        lookDevPresetStatus_ = "Preset switch cancelled.";
    }
    if (pendingSceneAction_ == PendingSceneAction::CommitLoadedScene) { cancelSceneLoad(); }
    pendingSceneAction_ = PendingSceneAction::None;
    pendingScenePath_.clear();
    pendingSceneValue_.clear();
    resumePendingSave_ = false;
    documentError_.clear();
    sceneSaveError_.clear();
    scene_.cancelSaveConflict();
}

bool EditorApplication::discardSceneChanges()
{
    const bool reloadDisk = scene_.hasSaveConflict();
    std::string message;
    if (!scene_.revert(message)) {
        sceneSaveError_ = sceneStatus_ = "Failed to reload scene: " + message;
        return false;
    }
    renderWorld_.setLighting(scene_.lighting());
    renderWorld_.setWorldEnvironment(scene_.worldEnvironment());
    sceneSelection_ = SceneSelection{};
    renderWorld_.notifySceneChanged();
    if (reloadDisk) {
        renderWorld_.setEnvironment(scene_.environment());
        environmentUserEdited_ = false;
        environmentFromSample_ = false;
        preserveSampleEnvironmentForNextSceneLoad_ = false;
    } else if (environmentEditBaselineValid_) {
        renderWorld_.setEnvironment(environmentEditBaseline_);
        environmentUserEdited_ = environmentEditBaselineUserEdited_;
        environmentFromSample_ = environmentEditBaselineFromSample_;
        preserveSampleEnvironmentForNextSceneLoad_ = environmentFromSample_;
    }
    resetTransformHistory();
    historyResources_.invalidateAll();
    historyFrameIndex_ = 0;
    viewportPreviewValid_ = false;
    viewportPreviewNeedsRender_ = true;
    sceneStatus_ = std::move(message);
    retireDraft(Document::Scene);
    syncSavedSceneWatch();
    return true;
}

void EditorApplication::drawUnsavedSceneModal()
{
    const char* title = "Scene Changed on Disk";
    ImGui::OpenPopup(title);
    if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) { return; }
    if (!sceneSaveError_.empty()) { ImGui::TextWrapped("%s", sceneSaveError_.c_str()); }
    ImGui::TextWrapped("Changed on disk: %s", io::pathUtf8(scene_.documentPath()).c_str());
    ImGui::TextWrapped("%s", scene_.saveConflictDescription().c_str());
    ImGui::TextUnformatted("Save to a new file, replace the disk version, or discard local changes.");
    ImGui::SetNextItemWidth(540.0f * mainScale_);
    inputUtf8Text("##SceneCopyPath", sceneCopyPath_);
    ImGui::TextDisabled("Saving a copy keeps this document open with its unsaved edits.");
    ImGui::BeginDisabled(sceneCopyPath_.empty());
    if (ImGui::Button("Save Copy")) {
        if (scene_.saveCopy(resolveSceneAssetPath(sceneCopyPath_.c_str()), sceneStatus_)) {
            cancelPendingSceneAction();
            ImGui::CloseCurrentPopup();
        } else {
            sceneSaveError_ = sceneStatus_;
        }
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Replace Disk Version") &&
        saveScene(scene::SceneDocument::SaveMode::ReplaceConflictingVersion)) {
        ImGui::CloseCurrentPopup();
        if (!resumePendingSave_ && !promptedDocuments()) { executePendingSceneAction(); }
    }
    ImGui::SameLine();
    if (ImGui::Button("Discard Local and Reload") && discardSceneChanges()) {
        cancelPendingSceneAction();
        ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        cancelPendingSceneAction();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

bool EditorApplication::resolveUnsavedDocuments(bool keepDrafts)
{
    const auto action = pendingSceneAction_;
    const auto replacing = dirtyDocuments() & affectedDocuments(action);
    if (keepDrafts) {
        draftError_.clear();
        // Publish all requested drafts before changing any live document.
        for (auto document : editor::kDocuments) {
            if ((replacing & editor::bit(document)) && !writeDraft(document, true)) {
                documentError_ = draftError_;
                return false;
            }
        }
        for (auto document : editor::kDocuments) {
            if (replacing & editor::bit(document)) { retireDraft(document, true); }
        }
    }
    if (action != PendingSceneAction::Exit) {
        if ((replacing & editor::bit(Document::Scene)) && !discardSceneChanges()) {
            documentError_ = sceneSaveError_;
            return false;
        }
        if (action == PendingSceneAction::CloseMaterial) {
            for (auto document : {Document::MaterialGraph, Document::MaterialSource}) {
                if (replacing & editor::bit(document)) {
                    materialGraphEditor_.discard(document == Document::MaterialSource);
                    retireDraft(document);
                }
            }
        }
        if (action == PendingSceneAction::CloseRender || action == PendingSceneAction::ChangeRenderPath) {
            renderHistory_.reset(renderHistory_.saved());
            restoreRenderGraph();
            retireDraft(Document::RenderGraph);
        }
        // File loads replace their buffers only after parsing succeeds.
    }
    executePendingSceneAction();
    return true;
}

void EditorApplication::drawDocumentModal()
{
    const auto pending = promptedDocuments();
    if (!pending) { executePendingSceneAction(); return; }
    const auto replacing = pending & affectedDocuments(pendingSceneAction_);
    const bool sceneOnly = pending == editor::bit(Document::Scene);
    const bool multiple = (pending & (pending - 1)) != 0;
    const bool saveOnly = pendingSceneAction_ == PendingSceneAction::SaveAll;
    const char* title = sceneOnly ? "Unsaved Scene Changes" : "Unsaved Documents";
    ImGui::OpenPopup(title);
    if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) { return; }
    ImGui::TextUnformatted(saveOnly ? "Some changes could not be saved." : "Save changes before continuing?");
    if (!documentError_.empty()) { ImGui::TextWrapped("%s", documentError_.c_str()); }
    ImGui::Separator();
    for (auto document : editor::kDocuments) {
        if (!(pending & editor::bit(document))) { continue; }
        ImGui::PushID(static_cast<int>(document));
        if (multiple) {
            if (ImGui::SmallButton("Save")) {
                saveDocument(document);
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
        }
        ImGui::Text("%s%s", editor::documentName(document),
            replacing & editor::bit(document) ? "" : " (stays open)");
        ImGui::PushTextWrapPos(560.0f * mainScale_);
        ImGui::TextDisabled("%s", io::pathUtf8(documentPath(document)).c_str());
        ImGui::PopTextWrapPos();
        ImGui::PopID();
    }
    ImGui::Spacing();
    if (ImGui::Button(multiple ? "Save All" : "Save")) {
        savePendingDocuments();
        ImGui::CloseCurrentPopup();
    }
    if (!saveOnly) {
        ImGui::SameLine();
        if (replacing) {
            if (ImGui::Button((replacing & (replacing - 1)) ? "Keep Drafts" : "Keep Draft") &&
                resolveUnsavedDocuments(true)) { ImGui::CloseCurrentPopup(); }
            ImGui::SameLine();
        }
        const char* discard = !replacing ? "Continue" : replacing != pending ? "Discard Replaced Only" :
            multiple ? "Discard All" : "Discard";
        if (ImGui::Button(discard) && resolveUnsavedDocuments(false)) { ImGui::CloseCurrentPopup(); }
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        cancelPendingSceneAction();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void EditorApplication::drawSelectedNodeTransformInspector()
{
    const scene::ConstSceneObject object = selectedSceneObject();
    if (!object) {
        return;
    }
    if (object.hasComponent<scene::GeneratedComponent>()) {
        ImGui::TextDisabled("Generated scene objects are read-only.");
        return;
    }
    if (!object.hasComponent<scene::SourceNodeComponent>()) {
        ImGui::TextDisabled("Runtime-only object transforms are not serialized and are read-only.");
        return;
    }
    if (inspectorPropertyEditing_) {
        ImGui::TextDisabled("Finish the component property edit before using transform controls.");
        return;
    }
    if (gizmoWasUsing_ || ImGuizmo::IsUsingAny()) {
        ImGui::TextDisabled("Finish the viewport gizmo edit before using Inspector controls.");
        return;
    }
    if (inspectorTransformEditing_ &&
        (inspectorEditingObject_ != object.entity() ||
            inspectorEditingSceneLifetime_ != scene_.sceneGraph().lifetimeRevision())) {
        const scene::ConstSceneObject editedObject =
            inspectorEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision()
            ? scene_.sceneGraph().object(inspectorEditingObject_)
            : scene::ConstSceneObject{};
        if (const scene::TransformComponent* editedTransform =
                editedObject.tryGetComponent<scene::TransformComponent>()) {
            pushTransformCommand(
                inspectorEditingObject_,
                inspectorEditingSceneLifetime_,
                inspectorStartLocalMatrix_,
                editedTransform->localMatrix);
        }
        inspectorTransformEditing_ = false;
        inspectorEditingObject_ = scene::kNullSceneEntity;
        inspectorEditingSceneLifetime_ = 0;
    }
    const scene::TransformComponent* transform =
        object.tryGetComponent<scene::TransformComponent>();
    if (transform == nullptr) {
        return;
    }

    const float4x4 originalLocal = transform->localMatrix;
    const bool finite = matrixIsFinite(originalLocal);
    const float determinant = affineDeterminant(originalLocal);
    const bool singular = !finite ||
        !std::isfinite(determinant) || std::abs(determinant) <= 0.0000001f;
    const bool shear = !singular && matrixHasShear(originalLocal);
    const bool reflection = !singular && determinant < 0.0f;
    float translation[3] = {
        originalLocal.a03,
        originalLocal.a13,
        originalLocal.a23,
    };
    float rotation[3] = {};
    float scale[3] = {1.0f, 1.0f, 1.0f};
    if (!singular) {
        ImGuizmo::DecomposeMatrixToComponents(originalLocal.a, translation, rotation, scale);
        translation[0] = originalLocal.a03;
        translation[1] = originalLocal.a13;
        translation[2] = originalLocal.a23;
    }

    const bool terrainAnchor = scene_.terrainPlacementForObject(object.entity()) != nullptr;
    ImGui::TextUnformatted(terrainAnchor ? "Terrain Anchor" : "Local Transform");
    if (!finite) {
        ImGui::TextDisabled("Read-only: the local matrix contains non-finite values.");
    } else if (singular) {
        ImGui::TextDisabled("Singular transform: only translation can be edited safely.");
    } else if (shear) {
        ImGui::TextDisabled("Shear detected: only translation can be edited safely.");
    } else if (reflection) {
        ImGui::TextDisabled("Reflected transform: rotation and scale are read-only.");
    }

    const auto applyEdit = [&](bool changed, bool translationOnly) {
        if (ImGui::IsItemActivated()) {
            inspectorStartLocalMatrix_ = originalLocal;
            inspectorTransformEditing_ = true;
            inspectorEditingObject_ = object.entity();
            inspectorEditingSceneLifetime_ = scene_.sceneGraph().lifetimeRevision();
        }
        if (changed) {
            float4x4 edited = originalLocal;
            bool validEdit = true;
            if (translationOnly) {
                edited.a03 = translation[0];
                edited.a13 = translation[1];
                edited.a23 = translation[2];
            } else {
                constexpr float kMinimumEditableScale = 0.0001f;
                if (scale[0] <= kMinimumEditableScale ||
                    scale[1] <= kMinimumEditableScale ||
                    scale[2] <= kMinimumEditableScale) {
                    sceneStatus_ = "Scale edit rejected: scale components must remain positive and non-zero.";
                    validEdit = false;
                } else {
                    ImGuizmo::RecomposeMatrixFromComponents(translation, rotation, scale, edited.a);
                    const float editedDeterminant = affineDeterminant(edited);
                    if (!matrixIsFinite(edited) || !std::isfinite(editedDeterminant) ||
                        editedDeterminant <= 0.0000001f) {
                        sceneStatus_ = "Transform edit rejected: the result would be singular or reflected.";
                        validEdit = false;
                    }
                }
            }
            if (validEdit) {
                const uint64_t previousGeometryTransformRevision = scene_.geometryTransformRevision();
                if (scene_.setObjectLocalMatrix(object.entity(), edited)) {
                    notifySceneTransformChanged(
                        previousGeometryTransformRevision != scene_.geometryTransformRevision());
                }
            }
        }
        if (ImGui::IsItemDeactivatedAfterEdit() && inspectorTransformEditing_) {
            const scene::ConstSceneObject editedObject =
                inspectorEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision()
                ? scene_.sceneGraph().object(inspectorEditingObject_)
                : scene::ConstSceneObject{};
            if (const scene::TransformComponent* editedTransform =
                    editedObject.tryGetComponent<scene::TransformComponent>()) {
                pushTransformCommand(
                    inspectorEditingObject_,
                    inspectorEditingSceneLifetime_,
                    inspectorStartLocalMatrix_,
                    editedTransform->localMatrix);
            }
            inspectorTransformEditing_ = false;
            inspectorEditingObject_ = scene::kNullSceneEntity;
            inspectorEditingSceneLifetime_ = 0;
        }
    };

    if (terrainAnchor) {
        ImGui::BeginDisabled(!finite);
        float worldXZ[] = {translation[0], translation[2]};
        const bool changed = ImGui::DragFloat2("World X / Z", worldXZ, 0.01f);
        translation[0] = worldXZ[0];
        translation[2] = worldXZ[1];
        applyEdit(changed, true);
        ImGui::EndDisabled();
        const auto& world = transform->worldMatrix;
        ImGui::TextDisabled("Height %.3f", world.a13);
        ImGui::TextDisabled("Surface normal (%.3f, %.3f, %.3f)", world.a01, world.a11, world.a21);
        return;
    }

    ImGui::BeginDisabled(!finite);
    const bool translationChanged = ImGui::DragFloat3("Position", translation, 0.01f);
    applyEdit(translationChanged, true);
    ImGui::EndDisabled();

    ImGui::BeginDisabled(singular || shear || reflection);
    const bool rotationChanged = ImGui::DragFloat3("Rotation", rotation, 0.25f);
    applyEdit(rotationChanged, false);
    const bool scaleChanged = ImGui::DragFloat3("Scale", scale, 0.01f);
    applyEdit(scaleChanged, false);
    ImGui::EndDisabled();

    ImGui::Spacing();
    ImGui::TextUnformatted("World Transform (read-only)");
    for (uint32_t row = 0; row < 4; ++row) {
        const float4 values = transform->worldMatrix.Row(row);
        ImGui::TextDisabled("% .5f  % .5f  % .5f  % .5f", values.x, values.y, values.z, values.w);
    }
}

void EditorApplication::drawSelectedCameraComponentInspector()
{
    const scene::ConstSceneObject object = selectedSceneObject();
    const scene::CameraComponent* component =
        object.tryGetComponent<scene::CameraComponent>();
    if (component == nullptr) {
        ImGui::TextDisabled("CameraComponent is unavailable; properties are read-only.");
        return;
    }

    const scene::RenderCamera* snapshot = nullptr;
    if (component->renderCameraIndex >= 0 &&
        static_cast<size_t>(component->renderCameraIndex) < scene_.cameras().size()) {
        const scene::RenderCamera& candidate =
            scene_.cameras()[static_cast<size_t>(component->renderCameraIndex)];
        if (candidate.object == object.entity()) {
            snapshot = &candidate;
        }
    }

    const scene::CameraProperties& properties = component->properties;
    const bool supportedType = properties.type == scene::CameraType::Perspective ||
        properties.type == scene::CameraType::Orthographic;
    const char* readOnlyReason = nullptr;
    if (object.hasComponent<scene::GeneratedComponent>()) {
        readOnlyReason = "Generated cameras are runtime-owned and cannot be saved.";
    } else if (!object.hasComponent<scene::SourceNodeComponent>()) {
        readOnlyReason = "Runtime-only cameras are read-only until document serialization is available.";
    } else if (!scene::validCameraProperties(properties)) {
        readOnlyReason = "The source camera contains values unsupported by the editor and is read-only.";
    } else if (snapshot == nullptr) {
        readOnlyReason = "Camera render snapshot mapping is unavailable; properties are read-only.";
    } else if (!supportedType) {
        readOnlyReason = "This camera projection type is not supported by the Inspector.";
    } else if (gizmoWasUsing_ || inspectorTransformEditing_ || ImGuizmo::IsUsingAny()) {
        readOnlyReason = "Finish the active transform edit before changing camera properties.";
    } else if (inspectorPropertyEditing_ &&
        (inspectorPropertyEditingObject_ != object.entity() ||
            inspectorPropertyEditingSceneLifetime_ != scene_.sceneGraph().lifetimeRevision() ||
            !std::holds_alternative<scene::CameraProperties>(inspectorPropertyStartValue_))) {
        readOnlyReason = "Finish the active component edit before changing camera properties.";
    }

    ImGui::PushID("CameraComponentInspector");
    ImGui::TextUnformatted("CameraComponent");
    if (snapshot != nullptr) {
        ImGui::Text("Name: %s", snapshot->name.c_str());
    }
    ImGui::Text("Type: %s (read-only)", scene::cameraTypeName(properties.type));
    if (readOnlyReason != nullptr) {
        ImGui::TextDisabled("%s", readOnlyReason);
    }

    scene::CameraProperties edited = properties;
    bool changed = false;
    bool editDeactivated = false;
    const auto trackEditItem = [this, &object, &properties, &editDeactivated]() {
        if (ImGui::IsItemActivated()) {
            beginInspectorPropertyEdit(
                object.entity(),
                scene_.sceneGraph().lifetimeRevision(),
                properties);
        }
        editDeactivated = ImGui::IsItemDeactivated() || editDeactivated;
    };
    constexpr double kRadiansToDegrees = 57.2957795130823208768;
    constexpr double kDegreesToRadians = 0.01745329251994329577;
    constexpr float kSmallStep = 0.01f;
    constexpr float kAngleStep = 0.1f;
    constexpr double kPositiveMinimum = 0.000001;
    constexpr double kMaximumValue = 1000000000000.0;
    constexpr double kMinimumFovDegrees = 1.0;
    constexpr double kMaximumFovDegrees = 179.0;
    constexpr double kMaximumAspectRatio = 100.0;
    constexpr double kAutomaticValue = 0.0;

    ImGui::BeginDisabled(readOnlyReason != nullptr);
    if (properties.type == scene::CameraType::Perspective) {
        double fovDegrees = edited.yfov * kRadiansToDegrees;
        if (ImGui::DragScalar(
                "Vertical FOV (deg)",
                ImGuiDataType_Double,
                &fovDegrees,
                kAngleStep,
                &kMinimumFovDegrees,
                &kMaximumFovDegrees,
                "%.3f",
                ImGuiSliderFlags_AlwaysClamp)) {
            edited.yfov = fovDegrees * kDegreesToRadians;
            changed = true;
        }
        trackEditItem();
        const bool aspectChanged = ImGui::DragScalar(
            "Aspect Ratio",
            ImGuiDataType_Double,
            &edited.aspectRatio,
            kSmallStep,
            &kAutomaticValue,
            &kMaximumAspectRatio,
            "%.6f",
            ImGuiSliderFlags_AlwaysClamp);
        trackEditItem();
        changed = aspectChanged || changed;
        if (edited.aspectRatio == 0.0) {
            ImGui::TextDisabled("Aspect: auto (uses the render target aspect)");
        } else {
            ImGui::TextDisabled("Set Aspect Ratio to 0 for auto.");
        }
    } else if (properties.type == scene::CameraType::Orthographic) {
        const bool xmagChanged = ImGui::DragScalar(
            "X Magnification",
            ImGuiDataType_Double,
            &edited.xmag,
            kSmallStep,
            &kPositiveMinimum,
            &kMaximumValue,
            "%.6f",
            ImGuiSliderFlags_AlwaysClamp);
        trackEditItem();
        changed = xmagChanged || changed;
        const bool ymagChanged = ImGui::DragScalar(
            "Y Magnification",
            ImGuiDataType_Double,
            &edited.ymag,
            kSmallStep,
            &kPositiveMinimum,
            &kMaximumValue,
            "%.6f",
            ImGuiSliderFlags_AlwaysClamp);
        trackEditItem();
        changed = ymagChanged || changed;
    }

    const double nearMinimum = properties.type == scene::CameraType::Perspective
        ? kPositiveMinimum
        : kAutomaticValue;
    const bool nearChanged = ImGui::DragScalar(
        "Z Near",
        ImGuiDataType_Double,
        &edited.znear,
        kSmallStep,
        &nearMinimum,
        &kMaximumValue,
        "%.6f",
        ImGuiSliderFlags_AlwaysClamp);
    trackEditItem();
    changed = nearChanged || changed;
    const double farMinimum = properties.type == scene::CameraType::Perspective
        ? kAutomaticValue
        : std::min(edited.znear + kPositiveMinimum, kMaximumValue);
    const bool farChanged = ImGui::DragScalar(
        "Z Far",
        ImGuiDataType_Double,
        &edited.zfar,
        kSmallStep,
        &farMinimum,
        &kMaximumValue,
        "%.6f",
        ImGuiSliderFlags_AlwaysClamp);
    trackEditItem();
    changed = farChanged || changed;
    if (properties.type == scene::CameraType::Perspective) {
        if (edited.zfar == 0.0) {
            ImGui::TextDisabled("Z Far: infinite");
        } else {
            ImGui::TextDisabled("Set Z Far to 0 for an infinite far plane.");
        }
    }
    ImGui::EndDisabled();

    if (changed) {
        if (!inspectorPropertyEditing_) {
            beginInspectorPropertyEdit(
                object.entity(),
                scene_.sceneGraph().lifetimeRevision(),
                properties);
        }
        if (scene_.setObjectCameraProperties(object.entity(), edited)) {
            notifyScenePropertiesChanged();
            sceneStatus_ = "Updated CameraComponent properties.";
        } else {
            sceneStatus_ = "Camera property edit rejected; the previous values were preserved.";
        }
    }
    if (editDeactivated) {
        finishActiveInspectorPropertyTransaction();
    }
    ImGui::PopID();
}

void EditorApplication::drawSelectedLightComponentInspector()
{
    const scene::ConstSceneObject object = selectedSceneObject();
    const scene::LightComponent* component =
        object.tryGetComponent<scene::LightComponent>();
    if (component == nullptr) {
        ImGui::TextDisabled("LightComponent is unavailable; properties are read-only.");
        return;
    }

    const scene::RenderLight* snapshot = nullptr;
    if (component->renderLightIndex >= 0 &&
        static_cast<size_t>(component->renderLightIndex) < scene_.lights().size()) {
        const scene::RenderLight& candidate =
            scene_.lights()[static_cast<size_t>(component->renderLightIndex)];
        if (candidate.object == object.entity()) {
            snapshot = &candidate;
        }
    }

    const scene::LightProperties& properties = component->properties;
    const bool directional = properties.type == "directional";
    const bool point = properties.type == "point";
    const bool spot = properties.type == "spot";
    const bool supportedType = point || spot;
    const auto& nativeLights = scene_.lighting().lights;
    const auto nativeLight = std::find_if(nativeLights.begin(), nativeLights.end(),
        [&object](const scene::PunctualLight& candidate) {
            return candidate.imported.has_value() && candidate.imported->object == object.entity();
        });
    const bool hasNativeLight = nativeLight != nativeLights.end();
    const auto nativeLightIndex = static_cast<size_t>(nativeLight - nativeLights.begin());
    const char* readOnlyReason = nullptr;
    if (object.hasComponent<scene::GeneratedComponent>()) {
        readOnlyReason = "Generated lights are runtime-owned and cannot be saved.";
    } else if (!object.hasComponent<scene::SourceNodeComponent>()) {
        readOnlyReason = "Runtime-only lights are read-only until document serialization is available.";
    } else if (!scene::validLightProperties(properties)) {
        readOnlyReason = "The source light contains values unsupported by the editor and is read-only.";
    } else if (snapshot == nullptr) {
        readOnlyReason = "Light render snapshot mapping is unavailable; properties are read-only.";
    } else if (!supportedType) {
        readOnlyReason = "This light type is not supported by the Inspector.";
    } else if (snapshot->virtualLightSceneIdentity != 0 && !hasNativeLight) {
        readOnlyReason = "The imported virtual light was removed. Its source metadata is read-only.";
    } else if (gizmoWasUsing_ || inspectorTransformEditing_ || ImGuizmo::IsUsingAny()) {
        readOnlyReason = "Finish the active transform edit before changing light properties.";
    } else if (inspectorPropertyEditing_ &&
        (inspectorPropertyEditingObject_ != object.entity() ||
            inspectorPropertyEditingSceneLifetime_ != scene_.sceneGraph().lifetimeRevision() ||
            !std::holds_alternative<scene::LightProperties>(inspectorPropertyStartValue_))) {
        readOnlyReason = "Finish the active component edit before changing light properties.";
    }

    ImGui::PushID("LightComponentInspector");
    ImGui::TextUnformatted("LightComponent");
    if (snapshot != nullptr) {
        ImGui::Text("Name: %s", snapshot->name.c_str());
    }
    ImGui::Text("Type: %s (read-only)", properties.type.c_str());
    if (readOnlyReason != nullptr) {
        ImGui::TextDisabled("%s", readOnlyReason);
    }

    scene::LightProperties edited = properties;
    bool changed = false;
    bool editDeactivated = false;
    const auto trackEditItem = [this, &object, &properties, &editDeactivated]() {
        if (ImGui::IsItemActivated()) {
            beginInspectorPropertyEdit(
                object.entity(),
                scene_.sceneGraph().lifetimeRevision(),
                properties);
        }
        editDeactivated = ImGui::IsItemDeactivated() || editDeactivated;
    };
    float color[3] = {edited.color.x, edited.color.y, edited.color.z};
    constexpr double kRadiansToDegrees = 57.2957795130823208768;
    constexpr double kDegreesToRadians = 0.01745329251994329577;
    constexpr float kSmallStep = 0.01f;
    constexpr float kIntensityStep = 0.1f;
    constexpr float kAngleStep = 0.1f;
    constexpr double kMinimumValue = 0.0;
    constexpr double kMaximumValue = 1000000000000.0;
    constexpr double kMaximumConeDegrees = 90.0;

    ImGui::BeginDisabled(readOnlyReason != nullptr);
    if (ImGui::ColorEdit3("Color", color, ImGuiColorEditFlags_Float)) {
        edited.color = float3(color[0], color[1], color[2]);
        changed = true;
    }
    trackEditItem();
    ImGui::BeginDisabled(hasNativeLight && nativeLight->iesProfile && nativeLight->useIESIntensity);
    if (ImGui::BeginCombo("Intensity unit", scene::lightUnitName(edited.intensityUnit))) {
        for (scene::LightUnit unit : {scene::LightUnit::Lux, scene::LightUnit::Candela,
                 scene::LightUnit::Lumens, scene::LightUnit::EV100}) {
            if (!scene::validLightUnit(edited.type, unit)) { continue; }
            if (ImGui::Selectable(scene::lightUnitName(unit), edited.intensityUnit == unit)) {
                const double si = scene::lightIntensitySI(edited.type, edited.intensityUnit,
                    edited.intensity, edited.innerConeAngle, edited.outerConeAngle);
                if (unit != scene::LightUnit::EV100 || si > 0.0) {
                    beginInspectorPropertyEdit(object.entity(), scene_.sceneGraph().lifetimeRevision(), properties);
                    edited.intensity = scene::lightIntensityFromSI(edited.type, unit, si,
                        edited.innerConeAngle, edited.outerConeAngle);
                    edited.intensityUnit = unit;
                    changed = true;
                    editDeactivated = true;
                }
            }
        }
        ImGui::EndCombo();
    }
    const double minimumIntensity = edited.intensityUnit == scene::LightUnit::EV100 ? -32.0 : 0.0;
    const double maximumIntensity = edited.intensityUnit == scene::LightUnit::EV100 ? 38.0 : kMaximumValue;
    const bool intensityChanged = ImGui::DragScalar(
        "Intensity",
        ImGuiDataType_Double,
        &edited.intensity,
        kIntensityStep,
        &minimumIntensity,
        &maximumIntensity,
        "%.3f",
        ImGuiSliderFlags_AlwaysClamp);
    trackEditItem();
    changed = intensityChanged || changed;
    ImGui::EndDisabled();

    if (point || spot) {
        const double maxSourceRadius = 10000.0;
        const bool radiusChanged = ImGui::DragScalar("Shadow source radius (m)", ImGuiDataType_Double,
            &edited.sourceRadius, kSmallStep, &kMinimumValue, &maxSourceRadius, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        trackEditItem();
        changed = radiusChanged || changed;
        const double maxScattering = 65504.0;
        changed |= ImGui::DragScalar("Volumetric scattering intensity", ImGuiDataType_Double,
            &edited.volumetricScatteringIntensity, 0.02f, &kMinimumValue, &maxScattering, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        trackEditItem();
        changed |= ImGui::Checkbox("Cast volumetric shadow", &edited.castVolumetricShadow);
        trackEditItem();
        const bool rangeChanged = ImGui::DragScalar(
            "Range",
            ImGuiDataType_Double,
            &edited.range,
            kSmallStep,
            &kMinimumValue,
            &kMaximumValue,
            "%.3f",
            ImGuiSliderFlags_AlwaysClamp);
        trackEditItem();
        changed = rangeChanged || changed;
        if (edited.range == 0.0) {
            ImGui::TextDisabled("Range: unbounded");
        } else {
            ImGui::TextDisabled("Set Range to 0 for an unbounded light.");
        }
    } else if (directional) {
        ImGui::TextDisabled("Range is not supported by directional lights.");
    }

    if (spot) {
        double innerDegrees = edited.innerConeAngle * kRadiansToDegrees;
        double outerDegrees = edited.outerConeAngle * kRadiansToDegrees;
        if (ImGui::DragScalar(
                "Inner Cone (deg)",
                ImGuiDataType_Double,
                &innerDegrees,
                kAngleStep,
                &kMinimumValue,
                &kMaximumConeDegrees,
                "%.3f",
                ImGuiSliderFlags_AlwaysClamp)) {
            edited.innerConeAngle = innerDegrees * kDegreesToRadians;
            changed = true;
        }
        trackEditItem();
        if (ImGui::DragScalar(
                "Outer Cone (deg)",
                ImGuiDataType_Double,
                &outerDegrees,
                kAngleStep,
                &kMinimumValue,
                &kMaximumConeDegrees,
                "%.3f",
                ImGuiSliderFlags_AlwaysClamp)) {
            edited.outerConeAngle = outerDegrees * kDegreesToRadians;
            changed = true;
        }
        trackEditItem();
    } else if (point) {
        ImGui::TextDisabled("Cone angles are not supported by point lights.");
    } else if (directional) {
        ImGui::TextDisabled("Cone angles are not supported by directional lights.");
    }
    ImGui::EndDisabled();

    if (changed) {
        if (!inspectorPropertyEditing_) {
            beginInspectorPropertyEdit(
                object.entity(),
                scene_.sceneGraph().lifetimeRevision(),
                properties);
        }
        if (scene_.setObjectLightProperties(object.entity(), edited)) {
            renderWorld_.setLighting(scene_.lighting());
            renderWorld_.setWorldEnvironment(scene_.worldEnvironment());
            notifyScenePropertiesChanged();
            sceneStatus_ = "Updated LightComponent properties.";
        } else {
            sceneStatus_ = "Light property edit rejected; the previous values were preserved.";
        }
    }
    if (editDeactivated) {
        finishActiveInspectorPropertyTransaction();
    }
    if (hasNativeLight) {
        auto profileLight = scene_.lighting().lights[nativeLightIndex];
        ImGui::Separator();
        ImGui::BeginDisabled(readOnlyReason != nullptr || inspectorPropertyEditing_);
        const bool profileChanged = drawIESProfileControls(profileLight);
        ImGui::EndDisabled();
        if (profileChanged) {
            auto lighting = scene_.lighting();
            lighting.lights[nativeLightIndex] = std::move(profileLight);
            if (scene_.setLighting(std::move(lighting))) {
                renderWorld_.setLighting(scene_.lighting());
                sceneNonTransformDirty_ = true;
                updateSceneDirtyState();
                notifyScenePropertiesChanged();
            } else {
                sceneStatus_ = "IES Profile edit rejected.";
            }
        }
    }
    ImGui::PopID();
}


bool EditorApplication::prepareBuiltInSample(const char* sampleId, render::RenderSampleLoadResult& sample)
{
    std::string message;
    if (!render::loadBuiltInRenderSample(sampleId, sample, message)) {
        renderGraphStatus_ = message;
        spdlog::warn("[Startup] Built-in sample load failed: {}", message);
        return false;
    }
    if (!sample.desc.id.starts_with("painter-") && !sample.desc.id.starts_with("studio-white-") && !startupScenePath_.empty() &&
        !render::setRenderSampleScenePath(sample, startupScenePath_, message)) {
        renderGraphStatus_ = message;
        spdlog::warn("[Startup] Built-in sample scene override failed: {}", message);
        return false;
    }
    if (!startupStreamAssetPath_.empty() &&
        (!gpuDrivenScenesOnly_ || sample.desc.id == startupSampleId_)) {
        bool applied = false;
        for (const std::string& target : sample.desc.scenePathTargets) {
            render::RenderGraphNode* node = sample.graph.findNode(target);
            if (node == nullptr || (node->type != "GPUDrivenStreamAssetPass" && node->type != "VisibilityBufferPass")) {
                continue;
            }
            render::RenderGraphProperties properties = node->properties.is_object()
                ? node->properties
                : render::RenderGraphProperties::object();
            properties["streamAssetPath"] = startupStreamAssetPath_;
            if (!sample.graph.setNodeProperties(node->id, std::move(properties))) {
                renderGraphStatus_ = "Failed to apply StreamAsset path override to: " + target;
                spdlog::warn("[Startup] {}", renderGraphStatus_);
                return false;
            }
            applied = true;
        }
        if (!applied) {
            renderGraphStatus_ = "StreamAsset path override requires a streaming raster producer";
            spdlog::warn("[Startup] {}", renderGraphStatus_);
            return false;
        }
        sample.graph.clearDirty();
    }
    return true;
}

void EditorApplication::applyBuiltInSample(render::RenderSampleLoadResult&& sample,
    bool sceneAlreadyScheduled, bool sampleCacheAlreadyOpened)
{
    spdlog::info(
        "[Startup] Loaded sample '{}' graph='{}' scene='{}' previewOutput='{}'",
        sample.desc.name,
        sample.desc.graphPath,
        sample.desc.scenePath,
        sample.desc.previewOutput);

    if (sample.desc.category == "Studio LookDev") {
        environmentUserEdited_ = false;
        environmentFromSample_ = false;
    }
    if (!environmentUserEdited_) {
        if (sample.desc.environment.has_value()) {
            const render::RenderSampleEnvironmentDesc& sourceEnvironment =
                *sample.desc.environment;
            environmentFromSample_ = true;
            render::EnvironmentSettings environment{
                .enabled = sourceEnvironment.enabled,
                .path = sourceEnvironment.path,
                .intensity = sourceEnvironment.intensity,
                .rotationDegrees = sourceEnvironment.rotationDegrees,
                .visible = sourceEnvironment.visible,
            };
            if (!environment.path.empty() && environment.path.is_relative()) {
                environment.path = std::filesystem::path(PROJECT_SOURCE_DIR) / environment.path;
            }
            renderWorld_.setEnvironment(std::move(environment));
        } else {
            environmentFromSample_ = false;
        }
    }
    preserveSampleEnvironmentForNextSceneLoad_ = environmentFromSample_;

    if (!sampleCacheAlreadyOpened) {
        samplePipelineCache_.reset();
    }
    renderGraph_ = std::move(sample.graph);
    initializeLookDevRenderPath();
    viewportCompileFailed_ = false;
    initializeViewportView();
    resetGraphSelection();
    renderHistory_.reset(renderGraph_);
    retireDraft(Document::RenderGraph);
    viewportPreviewValid_ = false;
    historyResources_.invalidateAll();
    graphFilePath_ = sample.desc.graphPath;
    graphDocumentPath_ = sample.graphFilePath.lexically_normal();
    graphDocumentText_.reset();
    graphNewDocument_ = false;
    graphSaveDialog_ = false;
    sceneFilePath_ = sample.desc.scenePath;
    copyToBuffer(renderGraph_.firstOutputName(), graphOutputBuffer_, sizeof(graphOutputBuffer_));
    activePreviewOutput_ = sample.desc.previewOutput;
    copyToBuffer(activePreviewOutput_, previewOutputBuffer_, sizeof(previewOutputBuffer_));
    renderGraphStatus_ = "Loaded Sample: " + sample.desc.name;
    // Schedule async CPU scene loading before sample PSO warmup so disk/glTF
    // parsing overlaps with shader/PSO warmup instead of waiting behind it.
    if (sample.desc.loadSceneInEditor) {
        if (!sceneAlreadyScheduled) {
            loadScene(true);
        } else if (preserveSampleEnvironmentForNextSceneLoad_) {
            preserveSampleEnvironmentForNextSceneLoad_ = false;
        }
    }
    if (!sampleCacheAlreadyOpened && prewarmSamplePipelines_ && !sample.desc.id.empty()) {
        const auto& cacheGraph = lookDevComparisonGraph_ ? *lookDevComparisonGraph_ : renderGraph_;
        samplePipelineCache_ = render::SamplePipelineCache::open(*device_, sample.desc.id,
            cacheGraph, sample.desc.scenePath);
    }
    if (sample.desc.loadSceneInEditor) {
        return;
    }

    scene_.clear();
    renderWorld_.setLighting({});
    renderWorld_.setWorldEnvironment({});
    renderWorld_.notifySceneChanged();
    if (!startupEnvironmentPath_.empty()) {
        const std::filesystem::path startupHdri = std::move(startupEnvironmentPath_);
        startupEnvironmentPath_.clear();
        setEnvironmentPath(startupHdri);
    }
    resetTransformHistory();
    sceneSelection_ = SceneSelection{};
    sceneStatus_ = "Sample uses no editor scene: " + sample.desc.name;
    spdlog::info(
        "[Startup] Skipped editor scene and static RTAS loading for sample '{}'",
        sample.desc.name);
}

void EditorApplication::loadBuiltInSample(const char* sampleId, bool confirmed)
{
    pendingLookDevPreset_.reset();
    if (gpuDrivenScenesOnly_ && (!sampleId || !render::isGPUDrivenSceneSample(sampleId))) {
        renderGraphStatus_ = "GPUDrivenSample supports only MiniZorah, ZorahFull and Forest.";
        return;
    }
    finishRenderGraphInput();
    if (!confirmed && dirtyDocuments()) {
        requestPendingSceneAction(
            PendingSceneAction::LoadSample,
            {},
            sampleId != nullptr ? sampleId : render::kDefaultEditorSampleId);
        return;
    }
    StartupLogScope scope(std::string("Load built-in sample '") + (sampleId != nullptr ? sampleId : "") + "'");

    render::RenderSampleLoadResult sample;
    if (!prepareBuiltInSample(sampleId, sample)) {
        return;
    }
    applyBuiltInSample(std::move(sample), false, false);
}

void EditorApplication::initializeLookDevRenderPath()
{
    comparisonHistory_.reset();
    lookDevComparisonGraph_.reset();
    if (!render::supportsLookDevRenderPaths(renderGraph_)) { return; }
    lookDevComparisonGraph_ = renderGraph_;
    std::string message;
    if (!render::makeLookDevRenderGraph(*lookDevComparisonGraph_, lookDevRenderPath_, renderGraph_, message)) {
        lookDevRenderPath_ = render::LookDevRenderPath::Comparison;
        spdlog::warn("LookDev render path: {}", message);
    }
    if (isSinglePathPreview()) { comparisonHistory_.emplace(*lookDevComparisonGraph_); }
}

void EditorApplication::setLookDevRenderPath(render::LookDevRenderPath path)
{
    if (!lookDevComparisonGraph_ || path == lookDevRenderPath_) { return; }
    finishRenderGraphInput();
    if (renderHistory_.dirty()) {
        pendingRenderPath_ = path;
        requestPendingSceneAction(PendingSceneAction::ChangeRenderPath);
        return;
    }
    auto comparison = *lookDevComparisonGraph_;
    if (lookDevRenderPath_ == render::LookDevRenderPath::Comparison) {
        comparison = renderGraph_;
    } else {
        // Retain edits to active pass settings while keeping the inactive branch available.
        for (const auto& node : renderGraph_.nodes()) {
            if (auto* original = comparison.findNode(node.name); original && original->type == node.type) {
                original->properties = node.properties;
                original->runtimeProperties = node.runtimeProperties;
                original->uiX = node.uiX;
                original->uiY = node.uiY;
            }
        }
    }
    comparison.setViewProperties({{"camera", viewportView_.cameraProperties()},
        {"renderResolution", viewportView_.renderResolutionProperties()},
        {"temporalJitter", viewportView_.temporalJitter()}});
    std::string message;
    if (!render::makeLookDevRenderGraph(comparison, path, renderGraph_, message)) {
        renderGraphStatus_ = message;
        return;
    }
    // A single-branch export has its own saved state. Preserve the complete
    // document's save point and undo stack while that preview is active.
    if (!isSinglePathPreview()) { comparisonHistory_.emplace(std::move(renderHistory_)); }
    lookDevComparisonGraph_ = std::move(comparison);
    lookDevRenderPath_ = path;
    pendingVisibilityPreviewNodeId_ = 0;
    visibilityPreviewOutput_.clear();
    visibilityPreviewReturnOutput_.clear();
    viewportCompileFailed_ = false;
    viewportPreviewValid_ = false;
    resetGraphSelection();
    if (isSinglePathPreview()) {
        renderHistory_.reset(renderGraph_);
    } else {
        renderHistory_ = std::move(*comparisonHistory_);
        comparisonHistory_.reset();
        recordRenderGraphEdit();
    }
    retireDraft(Document::RenderGraph);
    historyResources_.invalidateAll();
    copyToBuffer(renderGraph_.firstOutputName(), graphOutputBuffer_, sizeof(graphOutputBuffer_));
    setActivePreviewOutput(renderGraph_.presentationOutputName());
    if (characterDoFControls_.enabled) {
        lastAppliedDoFEnabled_ = false;
        applyCharacterDoFControls(/*forceRender=*/false);
    }
    renderGraphStatus_ = "LookDev render path changed; inactive passes removed from the graph.";
}

void EditorApplication::resetDefaultRenderGraph()
{
    if (gpuDrivenScenesOnly_) {
        const char* id = render::gpuDrivenSceneSampleIdForPath(firstScenePathFromGraph(renderGraph_));
        loadBuiltInSample(id ? id : render::kDefaultGPUDrivenSampleId);
        return;
    }
    if (!startupScenePath_.empty()) {
        // Keep the general-purpose path tracing preset for explicit startup scene overrides.
        loadBuiltInSample(render::vulkan::deviceCapabilities(*device_).streamlineDlssRr
            ? render::kDefaultPathTracingSampleId : "pathtracing-sample");
        return;
    }
    loadBuiltInSample(render::kDefaultEditorSampleId);
}

bool EditorApplication::isSinglePathPreview() const
{
    return lookDevComparisonGraph_ && lookDevRenderPath_ != render::LookDevRenderPath::Comparison;
}

void EditorApplication::saveRenderGraph(bool saveAs, bool useInput)
{
    finishRenderGraphInput();
    recordRenderGraphEdit();
    auto path = graphDocumentPath_;
    if (useInput) {
        path = graphFilePath_.empty() ? std::filesystem::path{} :
            resolveGraphAssetPath(graphFilePath_.c_str()).lexically_normal();
    }
    const bool sameDocument = path == graphDocumentPath_;
    renderGraphStatus_.clear();
    if (!saveAs && !path.empty() && (!sameDocument || graphNewDocument_ || (graphDocumentText_ && !isSinglePathPreview()))) {
        if (writeRenderGraph(path, false)) { return; }
        // Even File > Save must surface failures when the graph panel is closed.
    }

    // Built-in templates can serve multiple samples. A single-path preview has
    // also discarded part of its source graph. Neither is an editable target.
    const char* suffix = !isSinglePathPreview() ? "-copy" :
        lookDevRenderPath_ == render::LookDevRenderPath::DeferredOnly ? "-deferred" : "-pathtrace";
    const auto local = localDocumentDirectory() / "graphs";
    graphCopyPath_ = displayPathForProperty(suggestDocumentCopy(
        local / graphDocumentPath_.filename(), suffix, ".metallic_graph.json"));
    graphSaveDialog_ = true;
}

bool EditorApplication::writeRenderGraph(const std::filesystem::path& path, bool saveAs)
{
    // Only the complete, explicitly opened version can update its own file.
    // A typed alternate path, an export and Save As are always create-only.
    const bool newFile = saveAs || isSinglePathPreview() || !graphDocumentText_ || path != graphDocumentPath_;
    if (newFile && !graphNewDocument_ && path == graphDocumentPath_) {
        renderGraphStatus_ = "Choose a different filename to keep the source graph.";
        return false;
    }
    if (newFile && !isRenderGraphFilePath(path)) {
        renderGraphStatus_ = "Choose a .metallic_graph.json filename.";
        return false;
    }
    if (!renderGraph_.validate(renderGraphStatus_)) {
        renderGraphStatus_ += " Finish wiring the graph or keep it as a draft.";
        return false;
    }
    auto graph = renderGraph_;
    graph.setViewProperties({{"camera", viewportView_.cameraProperties()},
        {"renderResolution", viewportView_.renderResolutionProperties()},
        {"temporalJitter", viewportView_.temporalJitter()}});
    std::optional<std::string> copy;
    auto& version = newFile ? copy : graphDocumentText_;
    if (!render::saveRenderGraphToFile(graph, path, renderGraphStatus_, &version)) {
        return false;
    }
    if (isSinglePathPreview()) {
        // Exporting this view must not redirect later Comparison saves.
        renderGraphStatus_ += " (single-path export, original graph retained)";
    } else if (newFile) {
        graphDocumentPath_ = path;
        graphDocumentText_ = std::move(copy);
        graphNewDocument_ = false;
    }
    graphFilePath_ = displayPathForProperty(graphDocumentPath_);
    recordRenderGraphEdit();
    renderHistory_.markSaved();
    retireDraft(Document::RenderGraph);
    return true;
}

void EditorApplication::drawSaveRenderGraphModal()
{
    if (!graphSaveDialog_) { return; }
    ImGui::OpenPopup("Save Render Graph As");
    if (!ImGui::BeginPopupModal("Save Render Graph As", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) { return; }
    ImGui::TextUnformatted(isSinglePathPreview()
        ? "Export the active branch only. The comparison graph stays open."
        : (graphDocumentText_ || graphNewDocument_) ? "Save to a new file and edit the copy."
                             : "The built-in template is shared. Save a local copy to edit it.");
    ImGui::TextWrapped("Source: %s", io::pathUtf8(graphDocumentPath_).c_str());
    ImGui::TextDisabled("Runtime overrides are not saved.");
    ImGui::SetNextItemWidth(540.0f * mainScale_);
    inputUtf8Text("##NewGraphPath", graphCopyPath_);
    ImGui::TextDisabled("Relative to the project. Existing files will not be replaced.");
    if (!renderGraphStatus_.empty()) { ImGui::TextWrapped("%s", renderGraphStatus_.c_str()); }
    ImGui::BeginDisabled(graphCopyPath_.empty());
    if (ImGui::Button(isSinglePathPreview() ? "Export" : "Save Copy") &&
        writeRenderGraph(resolveGraphAssetPath(graphCopyPath_.c_str()).lexically_normal(), true)) {
        graphSaveDialog_ = false;
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        graphSaveDialog_ = false;
        cancelPendingSceneAction();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void EditorApplication::loadRenderGraph(bool confirmed)
{
    if (gpuDrivenScenesOnly_) {
        renderGraphStatus_ = "Select MiniZorah, ZorahFull or Forest to load its render graph.";
        return;
    }
    finishRenderGraphInput();
    if (!confirmed && dirtyDocuments()) {
        requestPendingSceneAction(
            PendingSceneAction::LoadRenderGraph,
            resolveGraphAssetPath(graphFilePath_.c_str()));
        return;
    }
    StartupLogScope scope(std::string("Load render graph '") + graphFilePath_ + "'");

    render::RenderGraph loadedGraph;
    std::string message;
    const auto path = resolveGraphAssetPath(graphFilePath_.c_str()).lexically_normal();
    std::optional<std::string> sourceText;
    if (!render::loadRenderGraphFromFile(path, loadedGraph, message, &sourceText)) {
        renderGraphStatus_ = message;
        spdlog::warn("[Startup] Render graph load failed: {}", message);
        return;
    }
    environmentFromSample_ = false;
    if (!environmentUserEdited_) {
        if (scene_.hasEnvironmentSettings()) {
            renderWorld_.setEnvironment(scene_.environment());
        } else {
            renderWorld_.setEnvironment(render::EnvironmentSettings{});
        }
    }
    samplePipelineCache_.reset();
    graphDocumentPath_ = path;
    graphNewDocument_ = false;
    graphSaveDialog_ = false;
    std::error_code ec;
    const auto templates = std::filesystem::path(PROJECT_SOURCE_DIR) / "Pipelines" / "Samples";
    if (std::filesystem::equivalent(path.parent_path(), templates, ec)) { sourceText.reset(); }
    graphDocumentText_ = std::move(sourceText);
    renderGraph_ = std::move(loadedGraph);
    initializeLookDevRenderPath();
    viewportCompileFailed_ = false;
    initializeViewportView();
    resetGraphSelection();
    renderHistory_.reset(renderGraph_);
    retireDraft(Document::RenderGraph);
    viewportPreviewValid_ = false;
    historyResources_.invalidateAll();
    copyToBuffer(renderGraph_.firstOutputName(), graphOutputBuffer_, sizeof(graphOutputBuffer_));
    activePreviewOutput_ = renderGraph_.firstOutputName();
    copyToBuffer(activePreviewOutput_, previewOutputBuffer_, sizeof(previewOutputBuffer_));
    renderGraphStatus_ = message;

    const std::string scenePath = firstScenePathFromGraph(renderGraph_);
    if (!scenePath.empty()) {
        sceneFilePath_ = scenePath;
        loadScene();
    }
}

void EditorApplication::loadDroppedScene(const std::filesystem::path& path)
{
    pendingLookDevPreset_.reset();
    requestPendingSceneAction(PendingSceneAction::LoadScene, path);
}

void EditorApplication::loadDroppedRenderGraph(const std::filesystem::path& path)
{
    requestPendingSceneAction(PendingSceneAction::LoadRenderGraph, path);
}

void EditorApplication::chooseSceneFile()
{
    const std::filesystem::path currentPath = resolveSceneAssetPath(sceneFilePath_.c_str());
    std::string dialogError;
    const std::filesystem::path selectedPath = openSceneFileDialog(window_, currentPath, dialogError);
    if (selectedPath.empty()) {
        if (!dialogError.empty()) {
            sceneStatus_ = dialogError;
        }
        return;
    }

    loadDroppedScene(selectedPath);
}

void EditorApplication::chooseEnvironmentFile()
{
    const std::filesystem::path currentEnvironmentPath = renderWorld_.environment().path;
    std::filesystem::path initialPath = currentEnvironmentPath.empty()
        ? std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset"
        : currentEnvironmentPath;
    std::string dialogError;
    const std::filesystem::path selectedPath = openAssetFileDialog(window_, initialPath, AssetFilePurpose::Environment, dialogError);
    if (selectedPath.empty()) {
        if (!dialogError.empty()) {
            renderGraphStatus_ = dialogError;
        }
        return;
    }

    setEnvironmentPath(selectedPath);
}

void EditorApplication::addRecentScenePath(const std::filesystem::path& path)
{
    if (path.empty()) {
        return;
    }
    std::error_code error;
    std::filesystem::path absolutePath = std::filesystem::weakly_canonical(path, error);
    if (error) {
        absolutePath = std::filesystem::absolute(path, error);
    }
    if (error) {
        absolutePath = path;
    }
    recentScenePaths_.erase(
        std::remove_if(
            recentScenePaths_.begin(),
            recentScenePaths_.end(),
            [&](const std::filesystem::path& existing) {
                std::error_code existingError;
                std::filesystem::path normalizedExisting = std::filesystem::weakly_canonical(existing, existingError);
                if (existingError) {
                    normalizedExisting = std::filesystem::absolute(existing, existingError);
                }
                if (existingError) {
                    normalizedExisting = existing;
                }
                return normalizedExisting == absolutePath;
            }),
        recentScenePaths_.end());
    recentScenePaths_.insert(recentScenePaths_.begin(), absolutePath);
    constexpr size_t kMaxRecentScenePaths = 16;
    if (recentScenePaths_.size() > kMaxRecentScenePaths) {
        recentScenePaths_.resize(kMaxRecentScenePaths);
    }
}

void EditorApplication::applyLoadedSceneToRenderGraph(const std::filesystem::path& path)
{
    StartupLogScope scope("Synchronize loaded scene path into RenderGraph");

    const std::string graphScenePath = displayPathForProperty(path);
    if (lookDevComparisonGraph_) {
        for (const auto& source : lookDevComparisonGraph_->nodes()) {
            if (isSceneAwareRenderPass(source)) {
                lookDevComparisonGraph_->setNodeRuntimeProperty(source.id, "path", graphScenePath);
            }
        }
    }
    bool changed = editor::applyStreamSceneOpen(renderGraph_, path, pendingSceneStreamAssetPath_);

    std::vector<uint32_t> sceneNodeIds;
    for (const render::RenderGraphNode& node : renderGraph_.nodes()) {
        if (isSceneAwareRenderPass(node)) {
            sceneNodeIds.push_back(node.id);
        }
    }

    for (const uint32_t nodeId : sceneNodeIds) {
        render::RenderGraphNode* node = renderGraph_.findNode(nodeId);
        if (node == nullptr) {
            continue;
        }
        render::RenderGraphProperties properties = node->runtimeProperties.is_object()
            ? node->runtimeProperties
            : render::RenderGraphProperties::object();
        if (!properties.contains("path") || !properties["path"].is_string() || properties["path"] != graphScenePath) {
            properties["path"] = graphScenePath;
            changed = renderGraph_.setNodeRuntimeProperties(node->id, std::move(properties)) || changed;
        }
    }

    if (!changed) {
        return;
    }

    historyResources_.invalidateAll();
    if (graphExecutor_ != nullptr && graphExecutor_->compiled()) {
        graphExecutor_->syncRuntimeProperties(renderGraph_);
    }
    viewportPreviewValid_ = false;
    viewportPreviewNeedsRender_ = true;
    renderGraphStatus_ = "Synchronized RenderGraph scene path: " + graphScenePath;
}

void EditorApplication::applyLoadedSceneCamera()
{
    StartupLogScope scope("Apply loaded scene camera to RenderGraph");

    if (!scene_.valid() || scene_.cameras().empty()) {
        return;
    }

    const scene::RenderCamera* selectedCamera = nullptr;
    for (const scene::RenderCamera& camera : scene_.cameras()) {
        if (!camera.fallback && camera.visible) {
            selectedCamera = &camera;
            break;
        }
    }
    if (selectedCamera == nullptr) {
        for (const scene::RenderCamera& camera : scene_.cameras()) {
            if (camera.fallback || camera.visible) {
                selectedCamera = &camera;
                break;
            }
        }
        if (selectedCamera == nullptr) {
            return;
        }
    }

    applySceneCamera(*selectedCamera);
}

void EditorApplication::applySceneCamera(const scene::RenderCamera& camera)
{
    constexpr double kPi = 3.14159265358979323846;
    auto cameraProperties = viewportView_.cameraProperties();
    cameraProperties["projection"] =
        camera.type == scene::CameraType::Orthographic ? "orthographic" : "perspective";
    const double yfov = camera.yfov > 0.0 ? camera.yfov : 0.7853981633974483;
    const double radius = std::max(static_cast<double>(scene_.bounds().radius()), 1.0);
    const double znear = std::max(camera.znear, radius * 0.001);
    const double zfar = camera.zfar > znear
        ? camera.zfar
        : std::max(znear + 0.001, radius * 100.0);
    cameraProperties["fovDegrees"] = static_cast<float>(std::clamp(yfov * 180.0 / kPi, 1.0, 179.0));
    cameraProperties["znear"] = static_cast<float>(znear);
    cameraProperties["zfar"] = static_cast<float>(zfar);
    if (camera.type == scene::CameraType::Orthographic) {
        cameraProperties["orthoHeight"] =
            static_cast<float>(std::max(camera.ymag * 2.0, 0.0001));
    }
    storeVec3Property(cameraProperties, "eye", camera.eye);
    storeVec3Property(cameraProperties, "center", camera.center);
    storeVec3Property(cameraProperties, "up", camera.up);

    if (!viewportView_.setCameraProperties(cameraProperties)) { return; }
    viewportView_.cameraCut();
    historyResources_.invalidateAll();
    viewportPreviewNeedsRender_ = true;
    renderGraphStatus_ = "Applied scene camera: " + camera.name;
    syncAutoFocusDoFIfCameraMoved();
}

void EditorApplication::ensureDiscoveredEnvironmentPaths()
{
    if (environmentPathsDiscovered_) { return; }
    environmentPathsDiscovered_ = true;
    const std::filesystem::path projectRoot(PROJECT_SOURCE_DIR);
    const std::array<std::filesystem::path, 4> roots{
        projectRoot / "Asset/LookDev",
        projectRoot / "build/MaterialValidation/WhiteStudio02",
        projectRoot / "Asset/ABeautifulGame",
        projectRoot / "External/RTXCR-Assets/EnvironmentMaps",
    };
    for (const auto& root : roots) {
        std::error_code ec;
        if (!std::filesystem::exists(root, ec)) { continue; }
        for (auto it = std::filesystem::recursive_directory_iterator(
                 root, std::filesystem::directory_options::skip_permission_denied, ec);
             !ec && it != std::filesystem::recursive_directory_iterator();
             it.increment(ec)) {
            if (!it->is_regular_file(ec)) { continue; }
            const auto candidate = it->path();
            if (!isEnvironmentFilePath(candidate)) { continue; }
            std::string lowerName = io::pathUtf8(candidate.filename());
            std::transform(lowerName.begin(), lowerName.end(), lowerName.begin(),
                [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
            if (lowerName.find("colorchart") != std::string::npos) { continue; }
            rememberEnvironmentPath(candidate);
            if (discoveredEnvironmentPaths_.size() >= 32) { return; }
        }
    }
}

void EditorApplication::rememberEnvironmentPath(const std::filesystem::path& path)
{
    if (path.empty()) { return; }
    std::error_code ec;
    const auto normalized = path.is_relative()
        ? (std::filesystem::path(PROJECT_SOURCE_DIR) / path).lexically_normal()
        : path.lexically_normal();
    for (const auto& existing : discoveredEnvironmentPaths_) {
        if (existing == normalized || std::filesystem::equivalent(existing, normalized, ec)) {
            return;
        }
    }
    discoveredEnvironmentPaths_.push_back(normalized);
}

void EditorApplication::drawEnvironmentQuickControls()
{
    ensureDiscoveredEnvironmentPaths();
    const render::EnvironmentSettings currentEnv = renderWorld_.environment();
    const std::string preview = currentEnv.path.empty()
        ? std::string("(Procedural sky)")
        : io::pathUtf8(currentEnv.path.filename());
    if (ImGui::BeginCombo("HDRI Environment", preview.c_str())) {
        if (ImGui::Selectable("(Procedural sky)", currentEnv.path.empty())) {
            clearEnvironmentPath();
        }
        for (const std::filesystem::path& candidate : discoveredEnvironmentPaths_) {
            const std::string label = displayPathForProperty(candidate);
            std::error_code eqError;
            const bool selected = !currentEnv.path.empty() &&
                (candidate == currentEnv.path ||
                    std::filesystem::equivalent(candidate, currentEnv.path, eqError));
            if (ImGui::Selectable(label.c_str(), selected)) {
                setEnvironmentPath(candidate);
            }
        }
        ImGui::EndCombo();
    }
    if (ImGui::Button("Browse HDRI...")) {
        chooseEnvironmentFile();
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(currentEnv.path.empty());
    if (ImGui::Button("Reload HDRI")) {
        reloadEnvironmentMap();
    }
    ImGui::EndDisabled();
}

void EditorApplication::clearEnvironmentPath()
{
    render::EnvironmentSettings environment = renderWorld_.environment();
    environment.path.clear();
    beginEnvironmentEdit();
    renderWorld_.setEnvironment(environment);
    if (scene_.valid()) {
        if (scene_.setEnvironment(environment)) {
            sceneNonTransformDirty_ = true;
            updateSceneDirtyState();
        }
    }
    environmentPathBuffer_.clear();
    environmentPathBufferSynced_.clear();
    environmentUserEdited_ = true;
    environmentFromSample_ = false;
    preserveSampleEnvironmentForNextSceneLoad_ = false;
    viewportPreviewNeedsRender_ = true;
    renderGraphStatus_ = "Cleared HDRI environment (procedural sky active)";
}

void EditorApplication::reloadEnvironmentMap()
{
    if (auto* envSubsystem = subsystemHost_.get<render::EnvironmentLightingSubsystem>()) {
        envSubsystem->reloadEnvironment();
    }
    viewportPreviewNeedsRender_ = true;
    renderGraphStatus_ = "Reloading HDRI environment from disk";
}

void EditorApplication::setEnvironmentPath(const std::filesystem::path& path)
{
    if (path.empty()) {
        renderGraphStatus_ = "Environment path is empty.";
        return;
    }

    std::filesystem::path resolvedPath = path;
    std::error_code ec;
    if (resolvedPath.is_relative() && !std::filesystem::is_regular_file(resolvedPath, ec)) {
        const auto projectCandidate = std::filesystem::path(PROJECT_SOURCE_DIR) / resolvedPath;
        if (std::filesystem::is_regular_file(projectCandidate, ec)) {
            resolvedPath = projectCandidate;
        }
    }

    const render::EnvironmentSettings previous = renderWorld_.environment();
    const bool samePath = !previous.path.empty() &&
        (previous.path == resolvedPath || std::filesystem::equivalent(previous.path, resolvedPath, ec));

    render::EnvironmentSettings environment = previous;
    environment.enabled = true;
    environment.path = resolvedPath;
    if (isEnvironmentFilePath(resolvedPath)) {
        environment.sourceColorSpace = render::kLinearRec709;
        environment.sourceColorSpaceExplicit = true;
    }
    beginEnvironmentEdit();
    if (scene_.valid() && scene_.worldEnvironment().source == environment::EnvironmentSource::PhysicalAtmosphere) {
        auto worldEnv = scene_.worldEnvironment();
        worldEnv.source = environment::EnvironmentSource::HDRI;
        applyWorldEnvironmentEdit(std::move(worldEnv));
    }
    renderWorld_.setEnvironment(environment);
    if (scene_.valid()) {
        if (scene_.setEnvironment(environment)) {
            sceneNonTransformDirty_ = true;
            updateSceneDirtyState();
        }
    }
    if (samePath) {
        if (auto* envSubsystem = subsystemHost_.get<render::EnvironmentLightingSubsystem>()) {
            envSubsystem->reloadEnvironment();
        }
    }
    rememberEnvironmentPath(resolvedPath);
    environmentPathBuffer_ = displayPathForProperty(resolvedPath);
    environmentPathBufferSynced_ = resolvedPath;
    environmentUserEdited_ = true;
    environmentFromSample_ = false;
    preserveSampleEnvironmentForNextSceneLoad_ = false;
    viewportPreviewNeedsRender_ = true;
    renderGraphStatus_ = "Loaded environment: " + displayPathForProperty(resolvedPath);
}

namespace {

// A freshly dropped model has a proposed sidecar path even before one exists.
const std::filesystem::path& lookDevScenePath(const scene::SceneDocument& scene)
{
    return scene.savedDocumentText() ? scene.documentPath() : scene.sourcePath();
}

// Resolve the same material inheritance and rig variants as the scene loader.
// Only collect at scene load time. The frame loop just checks file stamps.
render::Result<editor::CharacterAssetWatch> characterInputs(
    const scene::SceneDocument& scene, const std::filesystem::path& preset, std::string& error)
{
    namespace fs = std::filesystem;
    using Json = nlohmann::json;
    editor::CharacterAssetWatch inputs;
    inputs.setPreset(preset);
    const auto read = [&](const fs::path& file) {
        std::ifstream stream(file, std::ios::binary);
        if (!stream) { throw std::runtime_error("Cannot read " + io::pathUtf8(file)); }
        inputs.add(file);
        return Json::parse(stream);
    };
    const auto addRelative = [&](const Json& obj, const char* key, const fs::path& dir) {
        const auto name = obj.value(key, std::string{});
        if (!name.empty() && !name.starts_with("data:")) { inputs.add(dir / io::pathFromUtf8(name)); }
    };
    try {
        inputs.sceneFile = scene.sourcePath();
        inputs.add(scene.sourcePath());
        for (const auto& source : scene.sources()) {
            inputs.add(source.path);
            if (source.path.extension() == ".gltf") {
                const auto gltf = read(source.path);
                for (auto key : {"buffers", "images"}) {
                    if (gltf.contains(key)) {
                        for (const auto& item : gltf.at(key)) {
                            addRelative(item, "uri", source.path.parent_path());
                        }
                    }
                }
            }
        }
        if (auto result = updateWatchedDocument(scene, inputs, error); !result) {
            return render::makeError(result.error());
        }
        const auto manifest = render::CharacterRigSubsystem::locateRigManifest(scene);
        inputs.rigFile = manifest;
        if (!manifest.empty()) {
            const auto rig = read(manifest);
            if (rig.value("schema", std::string{}) != "Metallic.CharacterRig") {
                throw std::runtime_error("Unexpected rig manifest schema in " + io::pathUtf8(manifest));
            }
            const auto package = manifest.parent_path() / io::pathFromUtf8(rig.at("mcchar").get_ref<const std::string&>());
            const auto character = read(package);
            const auto baseSkin = package.parent_path() / io::pathFromUtf8(character.at("skinBinaryFile").get_ref<const std::string&>());
            inputs.add(baseSkin);
            if (!fs::file_size(baseSkin)) {
                throw std::runtime_error("Empty character skin " + io::pathUtf8(baseSkin));
            }
            addRelative(character, "morphBinaryFile", package.parent_path());
            if (rig.contains("sources")) {
                for (const auto& source : rig.at("sources")) {
                    addRelative(source, "morphBinary", manifest.parent_path());
                    const auto skin = source.value("skinBinary", std::string{});
                    if (skin.empty()) { continue; }
                    const auto path = manifest.parent_path() / skin;
                    inputs.add(path);
                    // The runtime can omit incomplete skin slices. Do not
                    // commit an export in that state over a working rig.
                    const auto bytes = fs::file_size(path);
                    if (!source.contains("meshes")) { continue; }
                    for (const auto& mesh : source.at("meshes")) {
                        const auto fits = [&](const char* start, const char* length) {
                            const auto offset = mesh.at(start).get<uintmax_t>();
                            return offset <= bytes && mesh.at(length).get<uintmax_t>() <= bytes - offset;
                        };
                        if (!fits("jointsByteOffset", "jointsByteLength") ||
                            !fits("weightsByteOffset", "weightsByteLength")) {
                            throw std::runtime_error("Incomplete skin buffer " + io::pathUtf8(path));
                        }
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        error = e.what();
        return render::makeError(render::Error::Failure);
    }
    return inputs;
}

} // namespace

void EditorApplication::drawCharacterAssetWatch()
{
    const bool busy = !scene_.valid() || pendingSceneLoad_.valid() ||
        pendingSceneResourcePreparation_ || pendingSceneAction_ != PendingSceneAction::None;
    ImGui::BeginDisabled(busy);
    bool active = characterWatch_.has_value();
    if (ImGui::Checkbox("Watch character assets", &active)) {
        if (active) {
            std::string error;
            auto inputs = characterInputs(scene_, lookDevFile_, error);
            if (inputs) {
                characterWatch_ = std::move(*inputs);
                if (auto* rig = subsystemHost_.get<render::CharacterRigSubsystem>();
                    !lookDevFile_.empty() && rig && rig->activeAnimationClip()) {
                    characterWatch_->setClip(rig->activeAnimationClip()->filePath);
                }
            } else {
                lookDevPresetStatus_ = "Cannot watch character assets: " + error;
            }
        } else {
            characterWatch_.reset();
        }
    }
    if (characterWatch_) {
        ImGui::SameLine();
        ImGui::TextDisabled("%zu files / F5 reload", characterWatch_->size());
        if (scene_.dirty()) {
            ImGui::TextDisabled("Paused while the scene has unsaved changes.");
        } else if (!busy && characterWatch_->awaitingRetry()) {
            ImGui::TextWrapped("%s", sceneStatus_.c_str());
            ImGui::TextDisabled("Save the corrected file or press F5 to retry.");
        }
    }
    ImGui::EndDisabled();
}

void EditorApplication::pollCharacterAssets()
{
    const bool manual = ImGui::IsKeyPressed(ImGuiKey_F5, false) && !ImGui::GetIO().WantTextInput;
    if (!scene_.valid() || pendingSceneLoad_.valid() || pendingSceneResourcePreparation_ || documentPromptOpen()) {
        return;
    }
    if (scene_.dirty() || inspectorTransformEditing_ || inspectorPropertyEditing_ ||
        gizmoWasUsing_ || ImGuizmo::IsUsingAny()) {
        if (manual) { sceneStatus_ = "Save or discard scene edits before reloading character assets."; }
        return;
    }
    auto changes = characterWatch_->poll(manual);
    changes.assets |= manual;
    if (!changes) { return; }
    std::string error;
    if (!refreshCharacterAssets(characterWatch_->preset(), changes, error)) {
        sceneStatus_ = "Character reload failed: " + error;
        spdlog::warn("[CharacterWatch] {}", sceneStatus_);
    }
}

render::Result<> EditorApplication::refreshCharacterAssets(
    const std::filesystem::path& presetPath, editor::CharacterAssetWatch::Changes changes, std::string& error)
{
    std::optional<render::CharacterLookDevPreset> preset;
    characterWatch_->beginRefresh({changes.assets, changes.preset && presetPath == characterWatch_->preset(),
        changes.dependencies});
    std::error_code ec;
    std::filesystem::path target = characterWatch_->sceneFile;
    if (changes.preset) {
        auto parsed = render::loadCharacterLookDevPresetFile(presetPath, error);
        if (!parsed) { return render::makeError(parsed.error()); }
        preset = std::move(*parsed);
        if (!preset->outfitScenePath.empty()) {
            target = render::resolveLookDevPresetAssetPath(preset->outfitScenePath);
            if (!std::filesystem::is_regular_file(target, ec)) {
                error = "Missing outfit scene " + io::pathUtf8(target);
                return render::makeError(render::Error::InvalidArgument);
            }
            changes.assets |= !std::filesystem::equivalent(target, lookDevScenePath(scene_), ec);
        }
        if (!changes.assets) {
            lookDevFile_ = presetPath;
            characterWatch_->setPreset(lookDevFile_);
            applyLookDevPresetToCurrentScene(*preset);
            spdlog::info("[CharacterWatch] Applied '{}' without reloading geometry", preset->name);
            return {};
        }
    }

    // Use the same staged CPU load and GPU upload as an editor scene switch.
    // Preserve the actual viewport, including free orbit, for asset-only edits.
    const auto previous = scene_.resourceIdentity();
    pendingLookDevPreset_.reset();
    if (preset) { pendingLookDevPreset_.emplace(std::move(*preset), render::LookDevPresetRevision{}); }
    spdlog::info("[CharacterWatch] Reloading '{}'", io::pathUtf8(target));
    beginSceneLoad(target, /*fromSample=*/true);
    if (!pendingSceneLoad_.valid()) {
        pendingLookDevPreset_.reset();
        error = sceneStatus_;
        return render::makeError(render::Error::Failure);
    }
    reloadingPresetPath_ = presetPath;
    if (characterCaptureSession_ &&
        (!waitForPendingSceneLoad(30000) || scene_.resourceIdentity() == previous)) {
        // A failed replacement can leave a perfectly valid old scene. Never
        // acknowledge a capture of the old revision as the requested shot.
        error = sceneStatus_;
        cancelSceneLoad();
        pendingLookDevPreset_.reset();
        return render::makeError(render::Error::Failure);
    }
    return {};
}

void EditorApplication::loadScene(bool fromSample)
{
    if (gpuDrivenScenesOnly_) {
        const char* id = render::gpuDrivenSceneSampleIdForPath(resolveSceneAssetPath(sceneFilePath_.c_str()));
        if (!id) {
            sceneStatus_ = "GPUDrivenSample supports only the MiniZorah, ZorahFull and Forest scene files.";
            return;
        }
        // Switch the entire preset so Full receives its own camera, compact
        // attribute upload and root-page/CLAS budgets, not Mini's old settings.
        loadBuiltInSample(id, true);
        return;
    }
    StartupLogScope scope(std::string("Editor scene load '") + sceneFilePath_ + "'");

    const std::filesystem::path path = resolveSceneAssetPath(sceneFilePath_.c_str());
    if (scene_.dirty()) {
        requestPendingSceneAction(PendingSceneAction::LoadScene, path);
        return;
    }

    if (preserveSampleEnvironmentForNextSceneLoad_) {
        preserveSampleEnvironmentForNextSceneLoad_ = false;
    } else {
        environmentFromSample_ = false;
    }

    if (path.empty()) {
        sceneStatus_ = "Scene path is empty.";
        return;
    }

    beginSceneLoad(path, fromSample);
}

void EditorApplication::beginSceneLoad(const std::filesystem::path& path, bool fromSample)
{
    cancelSceneLoad();
    if (!fromSample) { samplePipelineCache_.reset(); }
    ++sceneLoadGeneration_;
    pendingSceneLoadPath_ = path;
    const auto options = editor::streamSceneLoadOptions(renderGraph_, path, PROJECT_SOURCE_DIR);
    pendingSceneStreamAssetPath_ = options.streamAssetPath;
    pendingSceneLoad_ = sceneLoader_.request(path, options);
    if (!pendingSceneLoad_.valid()) {
        pendingLookDevPreset_.reset();
        sceneStatus_ = "Failed to schedule scene load.";
        return;
    }
    sceneStatus_ = "Loading scene: " + io::pathUtf8(path);
    spdlog::info(
        "[Startup] Scheduled asynchronous editor scene load generation={} path='{}'",
        sceneLoadGeneration_,
        io::pathUtf8(path));
}

void EditorApplication::pollSceneLoad()
{
    if (pendingSceneResourcePreparation_) {
        bool resourcesComplete = false;
        std::string log;
        // During initial startup (before any scene is live), spend a larger slice
        // per frame on GPU texture upload preparation instead of throttling to 2 ms/frame.
        const double pumpBudgetMs = scene_.valid() ? 2.0 : 50.0;
        const render::Result<> result = graphExecutor_->pumpSceneResourcePreparation(*readySceneLoad_, pumpBudgetMs, pendingSceneResourceProgress_, log).transform([&](auto value) { resourcesComplete = std::move(value); });
        if (!result) {
            pendingSceneResourcePreparation_ = false;
            graphExecutor_->cancelSceneResourcePreparation();
            readySceneLoad_.reset();
            pendingSceneLoadPath_.clear();
            if (pendingLookDevPreset_.has_value()) {
                lookDevPresetStatus_ = "Failed to switch outfit scene for preset '" + pendingLookDevPreset_->settings.name + "'.";
                pendingLookDevPreset_.reset();
            }
            sceneStatus_ = log.empty()
                ? "Failed to prepare scene GPU resources."
                : "Failed to prepare scene GPU resources: " + log;
            return;
        }
        if (!resourcesComplete) {
            return;
        }
        pendingSceneResourcePreparation_ = false;
        pendingSceneResourceProgress_.phase = scene::SceneLoadPhase::Finalizing;
        pendingSceneResourceProgress_.fraction = 0.97f;
        finishActiveTransformTransactions();
        if (scene_.dirty()) {
            pendingSceneAction_ = PendingSceneAction::CommitLoadedScene;
            sceneStatus_ = "New scene is ready; resolve unsaved changes before switching.";
            return;
        }
        commitLoadedScene(std::move(readySceneLoad_));
        return;
    }

    if (!pendingSceneLoad_.valid() || !pendingSceneLoad_.complete()) {
        return;
    }

    const scene::SceneLoadProgress progress = pendingSceneLoad_.progress();
    if (progress.status == scene::SceneLoadStatus::Cancelled) {
        sceneStatus_ = "Scene load cancelled.";
        pendingSceneLoad_ = {};
        pendingSceneLoadPath_.clear();
        if (pendingLookDevPreset_.has_value()) {
            lookDevPresetStatus_ = "Preset load cancelled while switching scene.";
            pendingLookDevPreset_.reset();
        }
        return;
    }
    if (progress.status == scene::SceneLoadStatus::Failed) {
        sceneStatus_ = progress.error.empty()
            ? "Failed to load scene."
            : "Failed to load scene: " + progress.error;
        spdlog::warn("[Startup] Scene load failed: {}", sceneStatus_);
        pendingSceneLoad_ = {};
        pendingSceneLoadPath_.clear();
        if (pendingLookDevPreset_.has_value()) {
            lookDevPresetStatus_ = "Failed to load outfit scene for preset '" + pendingLookDevPreset_->settings.name + "'.";
            pendingLookDevPreset_.reset();
        }
        return;
    }
    if (progress.status != scene::SceneLoadStatus::Succeeded) {
        return;
    }

    readySceneLoad_ = pendingSceneLoad_.takeResult();
    if (readySceneLoad_ == nullptr) {
        pendingLookDevPreset_.reset();
        sceneStatus_ = "Scene load completed without a scene result.";
        pendingSceneLoad_ = {};
        pendingSceneLoadPath_.clear();
        return;
    }
    pendingSceneLoad_ = {};

    if (characterWatch_) {
        std::string error;
        const auto& presetPath = reloadingPresetPath_ ? *reloadingPresetPath_ :
            pendingLookDevPreset_ ? pendingLookDevPreset_->revision.path : characterWatch_->preset();
        auto inputs = characterInputs(*readySceneLoad_, presetPath, error);
        const auto& warning = readySceneLoad_->documentWarning();
        // Imported geometry can legitimately invalidate the meshlet cache.
        // Reject newly skipped document bindings, not a successful re-import.
        const bool partialDocument = !warning.empty() && warning != readySceneLoad_->lastLoadResult().warning;
        if (inputs && reloadingPresetPath_ && characterWatch_->sceneFile == inputs->sceneFile &&
            !characterWatch_->rigFile.empty() && inputs->rigFile != characterWatch_->rigFile) {
            error = "Missing active rig manifest " + io::pathUtf8(characterWatch_->rigFile);
        } else if (inputs && scene_.valid() && partialDocument && warning != scene_.documentWarning()) {
            error = warning;
        }
        if (!inputs || !error.empty()) {
            sceneStatus_ = "Rejected character assets: " + error;
            spdlog::warn("[CharacterWatch] {}", sceneStatus_);
            pendingLookDevPreset_.reset();
            preserveCameraForNextSceneLoad_ = false;
            cancelSceneLoad();
            return;
        }
        if (reloadingPresetPath_) { inputs->retainInputStamps(*characterWatch_); }
        pendingCharacterWatch_ = std::move(*inputs);
    }
    if (device_ != nullptr && graphExecutor_ != nullptr) {
        render::RenderGraphProperties properties = render::RenderGraphProperties::object();
        properties["path"] = displayPathForProperty(readySceneLoad_->sourcePath());
        std::string log;
        const render::Result<> result = graphExecutor_->beginSceneResourcePreparation(
            *device_,
            properties,
            *readySceneLoad_,
            log,
            &renderGraph_);
        if (!result) {
            readySceneLoad_.reset();
            pendingSceneLoadPath_.clear();
            pendingLookDevPreset_.reset();
            sceneStatus_ = log.empty()
                ? "Failed to begin scene GPU resource preparation."
                : "Failed to begin scene GPU resource preparation: " + log;
            return;
        }
        pendingSceneResourcePreparation_ = true;
        pendingSceneResourceProgress_ = progress;
        pendingSceneResourceProgress_.status = scene::SceneLoadStatus::Running;
        pendingSceneResourceProgress_.phase = scene::SceneLoadPhase::GPUUpload;
        pendingSceneResourceProgress_.fraction = 0.65f;
        sceneStatus_ = "Preparing scene GPU resources while the current scene remains active.";
        return;
    }
    finishActiveTransformTransactions();
    if (scene_.dirty()) {
        pendingSceneAction_ = PendingSceneAction::CommitLoadedScene;
        sceneStatus_ = "New scene is ready; resolve unsaved changes before switching.";
        return;
    }
    commitLoadedScene(std::move(readySceneLoad_));
}

void EditorApplication::cancelSceneLoad()
{
    recoveringScene_ = false;
    reloadingPresetPath_.reset();
    pendingCharacterWatch_.reset();
    if (pendingSceneLoad_.valid() && !pendingSceneLoad_.complete()) {
        (void)pendingSceneLoad_.cancel();
    }
    pendingSceneLoad_ = {};
    // A completed preparation remains staged while the save prompt is open.
    if ((pendingSceneResourcePreparation_ || pendingSceneAction_ == PendingSceneAction::CommitLoadedScene) &&
        graphExecutor_ != nullptr) {
        graphExecutor_->cancelSceneResourcePreparation();
    }
    pendingSceneResourcePreparation_ = false;
    pendingSceneResourceProgress_ = {};
    readySceneLoad_.reset();
    pendingSceneLoadPath_.clear();
    pendingSceneStreamAssetPath_.clear();
    if (pendingSceneAction_ == PendingSceneAction::CommitLoadedScene) {
        // Saving the scene can supersede the staged reload. Its conflict
        // dialog must not resume a save after that request is gone.
        pendingSceneAction_ = PendingSceneAction::None;
        resumePendingSave_ = false;
    }
}

bool EditorApplication::waitForPendingSceneLoad(uint32_t timeoutMilliseconds)
{
    if (!pendingSceneLoad_.valid() && !pendingSceneResourcePreparation_) {
        return true;
    }
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(timeoutMilliseconds);
    while ((pendingSceneLoad_.valid() || pendingSceneResourcePreparation_) &&
           std::chrono::steady_clock::now() < deadline) {
        pollSceneLoad();
        if (!pendingSceneLoad_.valid() && !pendingSceneResourcePreparation_) {
            return scene_.valid();
        }
        SDL_Delay(1);
    }
    return !pendingSceneLoad_.valid() && !pendingSceneResourcePreparation_ && scene_.valid();
}

void EditorApplication::commitLoadedScene(std::unique_ptr<scene::SceneDocument> loadedScene)
{
    if (loadedScene == nullptr || !loadedScene->valid()) {
        sceneStatus_ = "Cannot commit an invalid loaded scene.";
        return;
    }

    if (graphExecutor_ != nullptr) {
        graphExecutor_->acceptSceneResourcePreparation();
    }
    historyResources_.invalidateAll();
    retireDraft(Document::Scene);
    scene_ = std::move(*loadedScene);
    const bool characterRefresh = reloadingPresetPath_.has_value();
    reloadingPresetPath_.reset();
    if (pendingCharacterWatch_) {
        characterWatch_ = std::move(pendingCharacterWatch_);
        pendingCharacterWatch_.reset();
        lookDevFile_ = characterWatch_->preset();
        spdlog::info("[CharacterWatch] Tracking {} character inputs", characterWatch_->size());
    }
    std::optional<render::CharacterLookDevPreset> deferredPreset;
    if (pendingLookDevPreset_.has_value()) {
        if (!pendingLookDevPreset_->revision.path.empty()) {
            selectLookDevPreset(pendingLookDevPreset_->settings, std::move(pendingLookDevPreset_->revision));
        }
        deferredPreset = std::move(pendingLookDevPreset_->settings);
        pendingLookDevPreset_.reset();
    } else if (initialLookDevPreset_.has_value()) {
        deferredPreset = std::move(initialLookDevPreset_);
        initialLookDevPreset_.reset();
    }

    const bool loadedIsMetric = isCurrentSceneMetricFullBody();
    // M3.3: Optionally preserve selected 3D Groom hairstyle across compatible outfit swaps
    // (skipped when a deferred LookDev preset specifies the exact target hairstyle & dye).
    if (!deferredPreset.has_value()) {
        if (initialHairAppearanceOverride_.has_value()) {
            std::string activateLog;
            (void)subsystemHost_.activate(render::GroomSubsystem::kSubsystemId, activateLog);
            if (auto* groomSub = subsystemHost_.get<render::GroomSubsystem>()) {
                groomSub->setHairAppearanceOverride(*initialHairAppearanceOverride_);
                initialHairAppearanceOverride_.reset();
            }
        }
        const auto isMetricPath = [](const std::filesystem::path& p) -> bool {
            std::string s = io::pathUtf8(p);
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            return s.find("localcharacters") != std::string::npos || s.find("anniefullbody") != std::string::npos;
        };
        if (!selectedHairstyleAssetPath_.empty()) {
            const bool selectedIsMetric = isMetricPath(selectedHairstyleAssetPath_);
            if (wardrobeKeepHairstyleOnSwap_ && selectedIsMetric == loadedIsMetric) {
                for (const auto& inst : scene_.groomInstances()) {
                    if (render::classifyCharacterGroomLayer(inst) == render::CharacterGroomLayerRole::Scalp) {
                        scene::GroomInstance updated = inst;
                        updated.assetPath = selectedHairstyleAssetPath_;
                        if (!selectedHairstyleName_.empty()) {
                            updated.name = selectedHairstyleName_;
                        }
                        updated.visible = true;
                        (void)scene_.Scene::setGroomInstance(std::move(updated));
                        break;
                    }
                }
            } else if (selectedIsMetric != loadedIsMetric) {
                selectedHairstyleAssetPath_.clear();
                selectedHairstyleName_.clear();
            }
        }
        if (initialCharacterRigControls_.has_value()) {
            std::string rigActLog;
            (void)subsystemHost_.activate(render::CharacterRigSubsystem::kSubsystemId, rigActLog);
            if (auto* rig = subsystemHost_.get<render::CharacterRigSubsystem>()) {
                const auto initMc = initialCharacterRigControls_->motionControlMode;
                if (initMc == render::CharacterMotionControlMode::ThirdPersonPlay ||
                    initMc == render::CharacterMotionControlMode::StrafeLockOn) {
                    pendingAutoPlayControl_ = true;
                }
                rig->setControls(*initialCharacterRigControls_);
                if (!initialCharacterRigControls_->animationClipPath.empty()) {
                    const bool wantClip = initialCharacterRigControls_->posePreset == render::CharacterPosePreset::AnimationClip;
                    std::string clipErr;
                    auto clipRes = rig->loadAnimationClip(
                        initialCharacterRigControls_->animationClipPath,
                        wantClip,
                        /*crossFade=*/false,
                        &clipErr);
                    if (!clipRes) {
                        animationClipStatus_ = "Clip load failed: " + (clipErr.empty() ? std::string(render::errorToString(clipRes.error())) : clipErr);
                        spdlog::warn("[CharacterAnim] {}", animationClipStatus_);
                    } else if (const auto* activeClip = rig->activeAnimationClip()) {
                        animationClipStatus_ = "Loaded '" + activeClip->label + "'";
                    }
                }
                initialCharacterRigControls_.reset();
            }
        }
    }
    animationClipsDiscovered_ = false;
    if (hairstylesDiscovered_ && discoveredHairstylesMetric_ != loadedIsMetric) {
        hairstylesDiscovered_ = false;
    }
    renderWorld_.setScene(&scene_);
    renderWorld_.setLighting(scene_.lighting());
    if (graphExecutor_ != nullptr) {
        graphExecutor_->bindRuntimeScene(&scene_);
    }
    if (scene_.realtimeGI() && render::detail::usesSceneRealtimeGI(renderGraph_)) {
        environmentFromSample_ = false;
    }
    if (!environmentUserEdited_ && !environmentFromSample_) {
        if (scene_.hasEnvironmentSettings()) {
            renderWorld_.setEnvironment(scene_.environment());
        } else {
            renderWorld_.setEnvironment(render::EnvironmentSettings{});
        }
    }
    if (!startupEnvironmentPath_.empty()) {
        const std::filesystem::path startupHdri = std::move(startupEnvironmentPath_);
        startupEnvironmentPath_.clear();
        setEnvironmentPath(startupHdri);
    }
    if (!deferredPreset.has_value() && !studioLightingControls_.isDefaultUnmodified()) {
        applyStudioLightingControls();
    }
    pendingSceneLoad_ = {};
    pendingSceneResourcePreparation_ = false;
    pendingSceneResourceProgress_ = {};
    const auto openedPath = std::move(pendingSceneLoadPath_);
    pendingSceneLoadPath_.clear();

    sceneSelection_ = SceneSelection{};
    resetTransformHistory();
    const auto& sourcePath = scene_.sourcePath();
    const auto& scenePath = openedPath.empty() ? sourcePath : openedPath;
    sceneFilePath_ = displayPathForProperty(scenePath);
    if (recoveringScene_) {
        const auto copy = suggestDocumentCopy(localDocumentDirectory() / "recovered" /
            io::pathFromUtf8(editor::draftSourceName(Document::Scene, scenePath)), "", editor::documentExtension(Document::Scene));
        scene_.editAsNewDocument(copy);
        sceneNonTransformDirty_ = true;
        sceneFilePath_ = displayPathForProperty(copy);
        recoveringScene_ = false;
    } else {
        addRecentScenePath(scenePath);
    }
    // A same-path reload still replaces the runtime scene identity and may change
    // resident geometry. Force the preview passes to compile against the new scene
    // even when no RenderGraph property needs to change.
    viewportPreviewValid_ = false;
    viewportPreviewNeedsRender_ = true;
    applyLoadedSceneToRenderGraph(sourcePath);
    pendingSceneStreamAssetPath_.clear();
    if (deferredPreset.has_value()) {
        preserveCameraForNextSceneLoad_ = false;
        applyLookDevPresetToCurrentScene(*deferredPreset);
        lookDevPresetStatus_ = "Loaded preset '" + deferredPreset->name + "'.";
    } else if (characterRefresh || preserveCameraForNextSceneLoad_) {
        preserveCameraForNextSceneLoad_ = false;
    } else {
        applyLoadedSceneCamera();
    }
    // Apply any explicit CLI startup overrides (also allowed to override fields on top of --lookdev-preset).
    if (initialHairAppearanceOverride_.has_value()) {
        std::string activateLog;
        (void)subsystemHost_.activate(render::GroomSubsystem::kSubsystemId, activateLog);
        if (auto* groomSub = subsystemHost_.get<render::GroomSubsystem>()) {
            groomSub->setHairAppearanceOverride(*initialHairAppearanceOverride_);
            initialHairAppearanceOverride_.reset();
        }
    }
    if (initialStudioLightingControls_.has_value()) {
        studioLightingControls_ = *initialStudioLightingControls_;
        initialStudioLightingControls_.reset();
        applyStudioLightingControls();
    }
    if (initialCharacterCameraControls_.has_value()) {
        characterCameraControls_ = *initialCharacterCameraControls_;
        initialCharacterCameraControls_.reset();
        applyCharacterCameraControls(/*cameraCut=*/true);
    }
    if (initialCharacterDoFControls_.has_value()) {
        characterDoFControls_ = *initialCharacterDoFControls_;
        initialCharacterDoFControls_.reset();
        applyCharacterDoFControls(/*forceRender=*/true);
    } else if (characterDoFControls_.enabled) {
        lastAppliedDoFEnabled_ = false;
        applyCharacterDoFControls(/*forceRender=*/false);
    }

    const scene::SceneStats& stats = scene_.stats();
    sceneStatus_ = "Loaded " + io::pathUtf8(scenePath) + " (" + std::to_string(stats.renderNodeCount) +
        " render nodes, " + std::to_string(scene_.nodes().size()) + " scene nodes).";
    if (!scene_.documentWarning().empty()) {
        sceneStatus_ += " Warning: " + scene_.documentWarning();
    }
    spdlog::info(
        "[Startup] Editor scene loaded nodes={} renderNodes={} primitives={} triangles={} images={} textures={}",
        scene_.nodes().size(),
        stats.renderNodeCount,
        stats.primitiveCount,
        stats.triangleCount,
        stats.imageCount,
        stats.textureCount);
}

void EditorApplication::applyStudioLightingControls()
{
    if (!scene_.valid()) {
        return;
    }
    float liftY = 0.0f;
    if (!scene_.sources().empty()) {
        const float ty = scene_.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }
    const scene::EnvironmentSettings baseEnv = scene_.hasEnvironmentSettings()
        ? scene_.environment()
        : renderWorld_.environment();
    scene::LightingSettings evalLighting;
    scene::EnvironmentSettings evalEnv;
    render::evaluateStudioLightingPreset(
        studioLightingControls_,
        scene_.lighting(),
        baseEnv,
        liftY,
        evalLighting,
        evalEnv);
    if (scene::validLightingSettings(evalLighting)) {
        renderWorld_.setLighting(std::move(evalLighting));
    }
    renderWorld_.setEnvironment(std::move(evalEnv));
    viewportPreviewNeedsRender_ = true;
}

void EditorApplication::ensureDiscoveredCharacterPresets()
{
    if (characterPresetsDiscovered_) {
        return;
    }
    discoveredCharacterPresets_ = render::listLocalHighQualityCharacterSamples();
    characterPresetsDiscovered_ = true;
}

void EditorApplication::switchCharacterOutfitScene(const std::filesystem::path& scenePath)
{
    if (scenePath.empty()) {
        return;
    }
    pendingLookDevPreset_.reset();
    std::filesystem::path resolved = scenePath;
    if (resolved.is_relative()) {
        resolved = std::filesystem::path(PROJECT_SOURCE_DIR) / resolved;
    }
    preserveCameraForNextSceneLoad_ = wardrobeKeepCameraOnSwap_;
    if (!wardrobeKeepLightingOnSwap_) {
        studioLightingControls_ = {};
    }
    requestPendingSceneAction(PendingSceneAction::LoadScene, resolved);
}

void EditorApplication::ensureDiscoveredHairstyles()
{
    auto toLower = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        return s;
    };
    auto isMetricPath = [&](const std::filesystem::path& p) -> bool {
        const std::string s = toLower(io::pathUtf8(p));
        return s.find("localcharacters") != std::string::npos || s.find("anniefullbody") != std::string::npos;
    };

    bool wantMetric = isMetricPath(scene_.documentPath()) || isMetricPath(scene_.sourcePath());
    for (const auto& gi : scene_.groomInstances()) {
        if (isMetricPath(gi.assetPath)) {
            wantMetric = true;
            break;
        }
    }
    if (hairstylesDiscovered_ && discoveredHairstylesMetric_ == wantMetric) {
        return;
    }

    discoveredHairstyles_.clear();
    discoveredHairstylesMetric_ = wantMetric;
    hairstylesDiscovered_ = true;

    const std::filesystem::path root = std::filesystem::path(PROJECT_SOURCE_DIR) /
        (wantMetric
            ? "Asset/LookDev/GroomShowcase/LocalCharacters/AnnieFullBody/Grooms"
            : "Asset/LookDev/GroomShowcase/Candidates/SkyrimAnnie/Grooms");
    std::error_code ec;
    if (!std::filesystem::is_directory(root, ec)) {
        return;
    }

    for (const auto& dirEntry : std::filesystem::directory_iterator(root, ec)) {
        if (ec || !dirEntry.is_directory()) {
            continue;
        }
        const std::string dirLow = toLower(io::pathUtf8(dirEntry.path().filename()));
        if (dirLow.find("eyelash") != std::string::npos || dirLow.find("lash") != std::string::npos ||
            dirLow.find("eyebrow") != std::string::npos || dirLow.find("brow") != std::string::npos) {
            continue;
        }
        for (const auto& fileEntry : std::filesystem::directory_iterator(dirEntry.path(), ec)) {
            if (ec || !fileEntry.is_regular_file()) {
                continue;
            }
            const std::string fname = io::pathUtf8(fileEntry.path().filename());
            const std::string fnameLow = toLower(fname);
            if (!fnameLow.ends_with(".strands.json")) {
                continue;
            }
            if (fnameLow.find("eyelash") != std::string::npos || fnameLow.find("lash") != std::string::npos ||
                fnameLow.find("eyebrow") != std::string::npos || fnameLow.find("brow") != std::string::npos) {
                continue;
            }
            std::string displayName = fname.substr(0u, fname.size() - std::string_view(".strands.json").size());
            std::error_code relEc;
            std::filesystem::path relPath = std::filesystem::relative(fileEntry.path(), PROJECT_SOURCE_DIR, relEc);
            if (relEc || relPath.empty()) {
                relPath = fileEntry.path();
            }
            discoveredHairstyles_.push_back(DiscoveredHairstylePreset{
                .name = std::move(displayName),
                .assetPath = std::move(relPath),
                .metricScale = wantMetric,
            });
            break;
        }
    }

    std::sort(discoveredHairstyles_.begin(), discoveredHairstyles_.end(),
        [&](const DiscoveredHairstylePreset& a, const DiscoveredHairstylePreset& b) {
            const bool aWolf = toLower(a.name).find("wolfcut") != std::string::npos;
            const bool bWolf = toLower(b.name).find("wolfcut") != std::string::npos;
            if (aWolf != bWolf) { return aWolf; }
            return a.name < b.name;
        });
}

bool EditorApplication::switchCharacterHairstyle(const std::filesystem::path& assetPath, const std::string& displayName)
{
    if (!scene_.valid() || assetPath.empty()) {
        return false;
    }

    auto isPrimaryScalp = [](const scene::GroomInstance& inst) -> bool {
        std::string combined = inst.name + " " + inst.assetPath.generic_string();
        std::transform(combined.begin(), combined.end(), combined.begin(),
            [](unsigned char c) { return char(std::tolower(c)); });
        return combined.find("eyelash") == std::string::npos &&
            combined.find("lash") == std::string::npos &&
            combined.find("eyebrow") == std::string::npos &&
            combined.find("brow") == std::string::npos;
    };

    const scene::GroomInstance* existingScalp = nullptr;
    uint32_t maxId = 0u;
    for (const auto& inst : scene_.groomInstances()) {
        maxId = std::max(maxId, inst.id);
        if (existingScalp == nullptr && isPrimaryScalp(inst)) {
            existingScalp = &inst;
        }
    }

    scene::GroomInstance updated{};
    if (existingScalp != nullptr) {
        updated = *existingScalp;
        updated.assetPath = assetPath;
        if (!displayName.empty()) {
            updated.name = displayName;
        }
        updated.visible = true;
    } else {
        updated.id = std::max<uint32_t>(1u, maxId + 1u);
        updated.name = displayName.empty() ? io::pathUtf8(assetPath.stem()) : displayName;
        updated.assetPath = assetPath;
        updated.attachedRenderNode = scene_.renderNodes().empty() ? -1 : 0;
        updated.visible = true;
    }

    if (!scene_.Scene::setGroomInstance(std::move(updated))) {
        sceneStatus_ = "Failed to hot-swap 3D Groom hairstyle.";
        return false;
    }

    selectedHairstyleAssetPath_ = assetPath;
    selectedHairstyleName_ = displayName;
    // Recompile preview graph so GroomSimulationPass sizes guide/segment buffers for the new hairstyle.
    viewportPreviewValid_ = false;
    notifyScenePropertiesChanged();
    sceneStatus_ = "Switched 3D Groom hairstyle to " + (displayName.empty() ? io::pathUtf8(assetPath.filename()) : displayName) + ".";
    return true;
}

namespace {

uint32_t pngCrc32(const uint8_t* data, size_t len)
{
    static uint32_t table[256];
    static bool initialized = false;
    if (!initialized) {
        for (uint32_t n = 0; n < 256u; ++n) {
            uint32_t c = n;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
            }
            table[n] = c;
        }
        initialized = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8u);
    }
    return c ^ 0xFFFFFFFFu;
}

void appendBe32(std::vector<uint8_t>& dst, uint32_t v)
{
    dst.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    dst.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void appendPngChunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len)
{
    appendBe32(out, static_cast<uint32_t>(len));
    const size_t typeStart = out.size();
    out.insert(out.end(), type, type + 4);
    if (len > 0u) {
        out.insert(out.end(), data, data + len);
    }
    const uint32_t crc = pngCrc32(out.data() + typeStart, 4u + len);
    appendBe32(out, crc);
}

bool writeRgb8PngFile(
    const std::filesystem::path& path,
    bool createOnly,
    const std::vector<uint8_t>& rgb,
    uint32_t width,
    uint32_t height,
    std::string& outError)
{
    if (width == 0u || height == 0u || rgb.size() < size_t(width) * height * 3u) {
        outError = "Invalid RGB image dimensions for PNG encoding.";
        return false;
    }

    const size_t rowBytes = size_t(width) * 3u;
    const size_t rawSize = size_t(height) * (1u + rowBytes);
    std::vector<uint8_t> raw;
    raw.reserve(rawSize);
    uint32_t adlerA = 1u;
    uint32_t adlerB = 0u;
    constexpr uint32_t kAdlerMod = 65521u;

    for (uint32_t y = 0u; y < height; ++y) {
        raw.push_back(0u); // Filter type 0 (None)
        adlerB = (adlerB + adlerA) % kAdlerMod;
        const uint8_t* srcRow = rgb.data() + size_t(y) * rowBytes;
        raw.insert(raw.end(), srcRow, srcRow + rowBytes);
        for (size_t x = 0u; x < rowBytes; ++x) {
            adlerA += srcRow[x];
            if (adlerA >= kAdlerMod) { adlerA -= kAdlerMod; }
            adlerB += adlerA;
            if (adlerB >= kAdlerMod) { adlerB -= kAdlerMod; }
        }
    }

    // Valid zlib wrapper (CMF=0x78, FLG=0x01) + RFC 1951 stored DEFLATE blocks (max 65535 bytes each).
    std::vector<uint8_t> zlibStream;
    const size_t maxBlock = 65535u;
    const size_t blockCount = (raw.size() + maxBlock - 1u) / maxBlock;
    zlibStream.reserve(2u + raw.size() + blockCount * 5u + 4u);
    zlibStream.push_back(0x78u);
    zlibStream.push_back(0x01u);

    size_t offset = 0u;
    while (offset < raw.size()) {
        const size_t chunk = std::min(maxBlock, raw.size() - offset);
        const bool isFinal = (offset + chunk >= raw.size());
        zlibStream.push_back(isFinal ? 0x01u : 0x00u);
        const uint16_t len16 = static_cast<uint16_t>(chunk);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        zlibStream.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        zlibStream.push_back(static_cast<uint8_t>((len16 >> 8u) & 0xFFu));
        zlibStream.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        zlibStream.push_back(static_cast<uint8_t>((nlen16 >> 8u) & 0xFFu));
        zlibStream.insert(zlibStream.end(), raw.data() + offset, raw.data() + offset + chunk);
        offset += chunk;
    }
    appendBe32(zlibStream, (adlerB << 16u) | adlerA);

    std::vector<uint8_t> png;
    png.reserve(zlibStream.size() + 64u);
    static constexpr uint8_t kSignature[8] = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    png.insert(png.end(), std::begin(kSignature), std::end(kSignature));

    std::vector<uint8_t> ihdr;
    ihdr.reserve(13u);
    appendBe32(ihdr, width);
    appendBe32(ihdr, height);
    ihdr.push_back(8u); // Bit depth 8
    ihdr.push_back(2u); // Color type 2 (Truecolor RGB)
    ihdr.push_back(0u); // Compression method 0
    ihdr.push_back(0u); // Filter method 0
    ihdr.push_back(0u); // Interlace 0
    appendPngChunk(png, "IHDR", ihdr.data(), ihdr.size());
    appendPngChunk(png, "IDAT", zlibStream.data(), zlibStream.size());
    appendPngChunk(png, "IEND", nullptr, 0u);

    const io::DocumentText missing;
    return io::writeDocument(path, {reinterpret_cast<const char*>(png.data()), png.size()},
        outError, createOnly ? &missing : nullptr) == io::DocumentWrite::Saved;
}

float decodeHalfToFloat(uint16_t h)
{
    const int exponent = (h >> 10u) & 31u;
    const int mantissa = h & 1023u;
    float value = std::ldexp(
        exponent != 0 ? (1.0f + static_cast<float>(mantissa) / 1024.0f) : (static_cast<float>(mantissa) / 1024.0f),
        exponent != 0 ? (exponent - 15) : -14);
    if ((h & 0x8000u) != 0u) {
        value = -value;
    }
    return std::isfinite(value) ? value : 0.0f;
}

uint8_t linearToSrgbByte(float linear)
{
    const float c = std::clamp(linear, 0.0f, 1.0f);
    const float srgb = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::clamp(srgb * 255.0f + 0.5f, 0.0f, 255.0f));
}

} // namespace

void EditorApplication::applyCharacterCameraControls(bool cameraCut)
{
    if (!scene_.valid()) {
        return;
    }
    const float liftY = computeCharacterVerticalLiftY();
    const bool isMetricFullBody = isCurrentSceneMetricFullBody();

    if (const auto* rig = subsystemHost_.get<render::CharacterRigSubsystem>();
        rig != nullptr && rig->hasActiveRigForScene(&scene_)) {
        if (cameraCut || !followCamInitialized_) {
            smoothedFollowRootPos_ = rig->liveRootWorldOffset();
            smoothedFollowHeadingDeg_ = rig->liveRootWorldHeadingYawDeg();
            followCamInitialized_ = true;
        }
    } else if (cameraCut) {
        smoothedFollowRootPos_ = float3(0.0f, 0.0f, 0.0f);
        smoothedFollowHeadingDeg_ = 0.0f;
        followCamInitialized_ = false;
    }

    const std::array<double, 3> rootOffset{
        static_cast<double>(smoothedFollowRootPos_.x),
        static_cast<double>(smoothedFollowRootPos_.y),
        static_cast<double>(smoothedFollowRootPos_.z),
    };
    const nlohmann::json cam = render::evaluateCharacterCameraPreset(
        characterCameraControls_,
        liftY,
        isMetricFullBody,
        rootOffset,
        static_cast<double>(smoothedFollowHeadingDeg_));
    applyViewportCameraProperties(
        render::RenderGraphProperties{{"camera", cam}},
        cameraCut ? "Applied character camera preset" : nullptr,
        /*constrainToTerrain=*/false);
    if (cameraCut) {
        viewportView_.cameraCut();
    }
    applyCharacterDoFControls(/*forceRender=*/false);
}

bool EditorApplication::isCurrentSceneMetricFullBody() const
{
    auto isMetricPath = [](const std::filesystem::path& p) -> bool {
        std::string s = io::pathUtf8(p);
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        return s.find("localcharacters") != std::string::npos || s.find("anniefullbody") != std::string::npos;
    };
    if (isMetricPath(scene_.documentPath()) || isMetricPath(scene_.sourcePath())) {
        return true;
    }
    for (const auto& gi : scene_.groomInstances()) {
        if (isMetricPath(gi.assetPath)) {
            return true;
        }
    }
    return false;
}

float EditorApplication::computeCharacterVerticalLiftY() const
{
    float liftY = 0.0f;
    if (!scene_.sources().empty()) {
        const float ty = scene_.sources().front().mountMatrix.a13;
        if (std::isfinite(ty) && ty > 0.0f && ty <= 0.35f) {
            liftY = ty;
        }
    }
    if (const auto* rig = subsystemHost_.get<render::CharacterRigSubsystem>();
        rig != nullptr && rig->hasActiveRigForScene(&scene_)) {
        const float procLift = rig->effectiveVerticalLiftMeters();
        if (std::isfinite(procLift) && procLift > 0.0f) {
            liftY += procLift;
        }
    }
    return std::clamp(liftY, 0.0f, 0.35f);
}

float EditorApplication::computeCharacterAutoFocusDistanceM() const
{
    const auto cam = viewportView_.cameraProperties();
    const float3 eye = readVec3Property3(cam, "eye");
    const float3 center = readVec3Property3(cam, "center");
    const float3 delta = center - eye;
    const float centerDist = std::sqrt(delta.x * delta.x + delta.y * delta.y + delta.z * delta.z);
    if (!std::isfinite(centerDist) || centerDist < 1e-4f) {
        return std::clamp(characterDoFControls_.focusDistanceM, 0.05f, 50.0f);
    }
    const float3 forward = delta * (1.0f / centerDist);

    float3 faceAnchor{};
    bool hasLiveEyeAnchor = false;
    if (const auto* rig = subsystemHost_.get<render::CharacterRigSubsystem>()) {
        render::CharacterEyeAutoFocusResult eyeAf{};
        if (rig->getLiveEyeAutoFocusWorldPos(&scene_, eye, forward, eyeAf)) {
            faceAnchor = eyeAf.anchorWorldPos;
            hasLiveEyeAnchor = true;
        }
    }
    if (!hasLiveEyeAnchor) {
        const bool isMetric = isCurrentSceneMetricFullBody();
        const float liftY = isMetric ? computeCharacterVerticalLiftY() : 0.0f;
        // Static fallback on the posed eye/cornea plane when rig hasn't evaluated yet (frame 0 or rigless portrait).
        faceAnchor = isMetric
            ? float3(0.0f, 1.575f + liftY, 0.080f)
            : float3(0.0f, 0.14f, 0.10f);
    }

    const float3 toFace = faceAnchor - eye;
    const float viewZ = toFace.x * forward.x + toFace.y * forward.y + toFace.z * forward.z;
    const float focusM = (std::isfinite(viewZ) && viewZ > 0.05f) ? viewZ : centerDist;
    return std::clamp(focusM, 0.05f, 50.0f);
}

void EditorApplication::applyCharacterDoFControls(bool forceRender)
{
    render::clampCharacterDoFControls(characterDoFControls_);

    const float computedAutoFocusM = computeCharacterAutoFocusDistanceM();
    lastComputedAutoFocusDistanceM_ = computedAutoFocusM;
    const float effectiveFocusM = characterDoFControls_.autoFocusFace
        ? computedAutoFocusM
        : characterDoFControls_.focusDistanceM;
    const float effectiveFocalMm = std::clamp(characterCameraControls_.focalLengthMm, 16.0f, 200.0f);

    if (!forceRender && !characterDoFControls_.enabled && !lastAppliedDoFEnabled_) {
        return;
    }

    bool anyUpdated = false;
    auto updateGraphDoF = [&](render::RenderGraph& graph) {
        if (auto* dofNode = graph.findNode(render::kDepthOfFieldGraphNodeName)) {
            anyUpdated |= graph.setNodeRuntimeProperty(dofNode->id, "enabled", characterDoFControls_.enabled);
            anyUpdated |= graph.setNodeRuntimeProperty(dofNode->id, "fStop", characterDoFControls_.fStop);
            anyUpdated |= graph.setNodeRuntimeProperty(dofNode->id, "focusDistanceM", effectiveFocusM);
            anyUpdated |= graph.setNodeRuntimeProperty(dofNode->id, "focalLengthMm", effectiveFocalMm);
            anyUpdated |= graph.setNodeRuntimeProperty(dofNode->id, "maxBlurRadiusPx", characterDoFControls_.maxBlurRadiusPx);
            anyUpdated |= graph.setNodeRuntimeProperty(dofNode->id, "bokehHighlightBoost", characterDoFControls_.bokehHighlightBoost);
        }
    };

    updateGraphDoF(renderGraph_);
    if (lookDevComparisonGraph_) {
        updateGraphDoF(*lookDevComparisonGraph_);
    }

    lastAppliedDoFFocusDistanceM_ = effectiveFocusM;
    lastAppliedDoFFocalLengthMm_ = effectiveFocalMm;
    lastAppliedDoFEnabled_ = characterDoFControls_.enabled;

    if (anyUpdated && graphExecutor_ != nullptr && graphExecutor_->compiled()) {
        graphExecutor_->syncRuntimeProperties(renderGraph_);
    }
    if (forceRender || anyUpdated) {
        viewportPreviewNeedsRender_ = true;
    }
}

void EditorApplication::syncAutoFocusDoFIfCameraMoved()
{
    if (!scene_.valid()) {
        return;
    }
    const float autoFocusM = computeCharacterAutoFocusDistanceM();
    lastComputedAutoFocusDistanceM_ = autoFocusM;
    if (!characterDoFControls_.enabled || !characterDoFControls_.autoFocusFace) {
        return;
    }
    if (!lastAppliedDoFEnabled_ ||
        std::abs(autoFocusM - lastAppliedDoFFocusDistanceM_) > 5e-4f ||
        std::abs(characterCameraControls_.focalLengthMm - lastAppliedDoFFocalLengthMm_) > 1e-2f) {
        applyCharacterDoFControls(/*forceRender=*/true);
    }
}

void EditorApplication::ensureDiscoveredLookDevPresets()
{
    if (lookDevPresetsDiscovered_) {
        return;
    }
    discoveredLookDevPresets_ = render::discoverCharacterLookDevPresets(render::defaultLookDevPresetDirectory());
    lookDevPresetsDiscovered_ = true;
}

void EditorApplication::ensureDiscoveredAnimationClips()
{
    if (animationClipsDiscovered_) {
        return;
    }
    std::filesystem::path primaryDir;
    if (const auto* rig = subsystemHost_.get<render::CharacterRigSubsystem>()) {
        primaryDir = rig->animationsSearchDirectory();
    }
    discoveredAnimationClips_ = render::discoverCharacterAnimationClips(primaryDir);
    animationClipsDiscovered_ = true;
}

render::CharacterLookDevPreset EditorApplication::captureCurrentLookDevPreset(
    std::string_view presetName,
    std::string_view notes) const
{
    render::CharacterLookDevPreset preset{};
    preset.schemaVersion = render::kCharacterLookDevPresetSchemaVersion;
    preset.name = std::string(presetName);
    preset.notes = std::string(notes);
    preset.savedTimestamp = render::currentUtcTimestampIso8601();

    preset.outfitScenePath = render::normalizeLookDevAssetPathForPreset(lookDevScenePath(scene_));
    preset.outfitSlotVisibility = render::captureOutfitSlotVisibility(scene_);

    const auto* groomSub = subsystemHost_.get<render::GroomSubsystem>();
    preset.groom = render::captureCharacterGroomState(scene_, groomSub);

    if (const auto* rig = subsystemHost_.get<render::CharacterRigSubsystem>()) {
        preset.rig = render::captureCharacterRigPresetState(*rig);
    }

    preset.lighting = studioLightingControls_;
    preset.camera = characterCameraControls_;
    preset.dof = characterDoFControls_;
    if (preset.dof.autoFocusFace) {
        preset.dof.focusDistanceM = computeCharacterAutoFocusDistanceM();
    }
    render::clampCharacterDoFControls(preset.dof);
    return preset;
}

bool EditorApplication::saveCurrentLookDevPreset(std::string_view presetName, std::string_view notes)
{
    if (!scene_.valid()) {
        lookDevPresetStatus_ = "Load a character scene before saving a LookDev preset.";
        return false;
    }
    const std::filesystem::path dir = render::defaultLookDevPresetDirectory();
    const auto targetPath = !lookDevPresetRevision_.path.empty() && lookDevPresetRevision_.name == presetName
        ? lookDevPresetRevision_.path : render::makeLookDevPresetFilePath(dir, presetName);
    const render::CharacterLookDevPreset preset = captureCurrentLookDevPreset(presetName, notes);

    std::string error;
    const auto res = render::saveCharacterLookDevPresetFile(targetPath, preset, error, &lookDevPresetRevision_);
    if (!res) {
        lookDevPresetStatus_ = error.empty() ? "Failed to save LookDev preset." : ("Save failed: " + error);
        spdlog::warn("[LookDevPreset] {}", lookDevPresetStatus_);
        return false;
    }
    if (characterWatch_) { characterWatch_->acknowledgePreset(targetPath, *lookDevPresetRevision_.contents); }
    lookDevPresetsDiscovered_ = false;
    ensureDiscoveredLookDevPresets();
    lookDevPresetStatus_ = "Saved '" + preset.name + "' -> " + io::pathUtf8(targetPath.filename());
    spdlog::info("[LookDevPreset] Saved preset '{}' to '{}'", preset.name, io::pathUtf8(targetPath));
    return true;
}

void EditorApplication::selectLookDevPreset(
    const render::CharacterLookDevPreset& preset, render::LookDevPresetRevision revision)
{
    lookDevPresetName_ = preset.name;
    lookDevPresetNotes_ = preset.notes;
    lookDevPresetRevision_ = std::move(revision);
    lookDevFile_ = lookDevPresetRevision_.path;
    if (characterWatch_) {
        characterWatch_->setPreset(lookDevFile_);
        characterWatch_->acknowledgePreset(lookDevFile_, *lookDevPresetRevision_.contents);
    }
}

bool EditorApplication::loadLookDevPresetFromFile(const std::filesystem::path& filePath)
{
    std::string error;
    render::LookDevPresetRevision revision;
    auto loaded = render::loadCharacterLookDevPresetFile(filePath, error, &revision);
    if (!loaded) {
        lookDevPresetStatus_ = error.empty() ? "Failed to load LookDev preset." : ("Load failed: " + error);
        spdlog::error("[LookDevPreset] {}", lookDevPresetStatus_);
        return false;
    }
    const auto& preset = *loaded;
    auto sameScenePath = [](const std::filesystem::path& currentDoc, const std::string& presetStoredPath) -> bool {
        if (presetStoredPath.empty()) {
            return true;
        }
        if (currentDoc.empty()) {
            return false;
        }
        const std::filesystem::path target = render::resolveLookDevPresetAssetPath(presetStoredPath);
        std::error_code ec;
        if (std::filesystem::exists(currentDoc, ec) && !ec &&
            std::filesystem::exists(target, ec) && !ec) {
            std::error_code eqEc;
            if (std::filesystem::equivalent(currentDoc, target, eqEc) && !eqEc) {
                return true;
            }
        }
        auto lower = [](std::string s) {
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            return s;
        };
        return lower(render::normalizeLookDevAssetPathForPreset(currentDoc)) ==
            lower(render::normalizeLookDevAssetPathForPreset(target));
    };

    if (!preset.outfitScenePath.empty() &&
        (!scene_.valid() || !sameScenePath(lookDevScenePath(scene_), preset.outfitScenePath))) {
        const std::filesystem::path targetScene = render::resolveLookDevPresetAssetPath(preset.outfitScenePath);
        std::error_code ec;
        if (!std::filesystem::is_regular_file(targetScene, ec)) {
            lookDevPresetStatus_ = "Preset outfit scene not found: " + preset.outfitScenePath;
            spdlog::error("[LookDevPreset] {}", lookDevPresetStatus_);
            return false;
        }
        // Keep the current save target and watched preset until this scene is accepted.
        preserveCameraForNextSceneLoad_ = false;
        lookDevPresetStatus_ = "Switching outfit scene to apply preset '" + preset.name + "'...";
        pendingLookDevPreset_.emplace(std::move(*loaded), std::move(revision));
        requestPendingSceneAction(PendingSceneAction::LoadScene, targetScene);
        return pendingLookDevPreset_.has_value();
    }

    if (!scene_.valid()) {
        lookDevPresetStatus_ = "No scene loaded to apply LookDev preset.";
        return false;
    }
    selectLookDevPreset(preset, std::move(revision));
    applyLookDevPresetToCurrentScene(preset);
    lookDevPresetStatus_ = "Applied preset '" + preset.name + "' (instant, same scene).";
    return true;
}

void EditorApplication::applyLookDevPresetToCurrentScene(const render::CharacterLookDevPreset& preset)
{
    if (!scene_.valid()) {
        return;
    }

    // 1. Modular outfit slot visibility
    const bool slotsChanged = render::applyOutfitSlotVisibility(scene_, preset.outfitSlotVisibility);

    // 2. 3D Groom hairstyle (skip geometry swap if already matching current scalp asset)
    bool groomTopologyChanged = false;
    if (!preset.groom.scalpHairstyleAssetPath.empty()) {
        const std::filesystem::path hsPath = render::resolveLookDevPresetAssetPath(preset.groom.scalpHairstyleAssetPath);
        std::error_code hsEc;
        if (std::filesystem::is_regular_file(hsPath, hsEc)) {
            std::filesystem::path currentScalpPath;
            for (const auto& inst : scene_.groomInstances()) {
                if (render::classifyCharacterGroomLayer(inst) == render::CharacterGroomLayerRole::Scalp) {
                    currentScalpPath = inst.assetPath;
                    break;
                }
            }
            bool sameHair = false;
            if (!currentScalpPath.empty()) {
                const std::filesystem::path resolvedCurrent = currentScalpPath.is_relative()
                    ? (std::filesystem::path(PROJECT_SOURCE_DIR) / currentScalpPath)
                    : currentScalpPath;
                std::error_code eqEc;
                sameHair = (resolvedCurrent.lexically_normal() == hsPath.lexically_normal()) ||
                    (std::filesystem::exists(resolvedCurrent, eqEc) && !eqEc &&
                     std::filesystem::equivalent(resolvedCurrent, hsPath, eqEc) && !eqEc);
            }
            if (!sameHair) {
                std::filesystem::path storedPath = hsPath;
                std::error_code relEc;
                const auto rel = std::filesystem::relative(hsPath, PROJECT_SOURCE_DIR, relEc);
                if (!relEc && !rel.empty() && !rel.is_absolute() && rel.begin()->string() != "..") {
                    storedPath = rel;
                }
                groomTopologyChanged = switchCharacterHairstyle(storedPath, preset.groom.scalpHairstyleName);
            } else {
                selectedHairstyleAssetPath_ = currentScalpPath;
                selectedHairstyleName_ = preset.groom.scalpHairstyleName;
            }
        } else {
            spdlog::warn("[LookDevPreset] Hairstyle asset not found: '{}'", io::pathUtf8(hsPath));
        }
    }
    // Apply per-layer groom visibility AFTER switchCharacterHairstyle so scalpVisible=false is preserved.
    const bool groomVisChanged = render::applyCharacterGroomLayerVisibility(scene_, preset.groom);

    // 3. Zero-reload live hair dye / appearance
    {
        std::string groomActLog;
        (void)subsystemHost_.activate(render::GroomSubsystem::kSubsystemId, groomActLog);
        if (auto* groomSub = subsystemHost_.get<render::GroomSubsystem>()) {
            groomSub->setHairAppearanceOverride(preset.groom.hairAppearance);
        } else {
            initialHairAppearanceOverride_ = preset.groom.hairAppearance;
        }
    }
    if ((slotsChanged || groomVisChanged) && !groomTopologyChanged) {
        notifyScenePropertiesChanged();
    }

    // 4. Character Rig controls, pose, facial expression, gaze & GPU body/facial morph weights
    {
        if (characterWatch_ && !characterWatch_->preset().empty()) {
            characterWatch_->setClip(preset.rig.animationClipPath.empty() ? std::filesystem::path{}
                : render::resolveLookDevPresetAssetPath(preset.rig.animationClipPath));
        }
        std::string rigActLog;
        (void)subsystemHost_.activate(render::CharacterRigSubsystem::kSubsystemId, rigActLog);
        if (auto* rig = subsystemHost_.get<render::CharacterRigSubsystem>()) {
            render::applyCharacterRigPresetState(preset.rig, *rig);
        }
    }

    // 5. Portrait Studio Lighting
    studioLightingControls_ = preset.lighting;
    applyStudioLightingControls();

    // 6. Portrait Camera & Turntable (also computes updated auto-focus target)
    characterCameraControls_ = preset.camera;
    turntableLastTickSeconds_ = 0.0;
    applyCharacterCameraControls(/*cameraCut=*/true);

    // 7. Cinematic Depth of Field
    characterDoFControls_ = preset.dof;
    render::clampCharacterDoFControls(characterDoFControls_);
    lastAppliedDoFEnabled_ = false;
    applyCharacterDoFControls(/*forceRender=*/true);
}

bool EditorApplication::deleteLookDevPresetFile(const std::filesystem::path& filePath)
{
    std::string error;
    const render::Result<> res = render::deleteCharacterLookDevPresetFile(filePath, error);
    if (!res) {
        lookDevPresetStatus_ = error.empty() ? "Failed to delete LookDev preset." : ("Delete failed: " + error);
        spdlog::error("[LookDevPreset] {}", lookDevPresetStatus_);
        return false;
    }
    if (filePath == lookDevPresetRevision_.path) { lookDevPresetRevision_ = {}; }
    lookDevPresetsDiscovered_ = false;
    ensureDiscoveredLookDevPresets();
    lookDevPresetStatus_ = "Deleted preset " + io::pathUtf8(filePath.filename());
    return true;
}

void EditorApplication::tickCharacterTurntable()
{
    if (!scene_.valid()) {
        turntableLastTickSeconds_ = 0.0;
        followCamLastTickSeconds_ = 0.0;
        followCamInitialized_ = false;
        return;
    }

    const double now = ImGui::GetTime();
    bool cameraUpdated = false;

    // 1. M5.4A Damped World Root Motion Follow-Camera (tracks live root XZ & optional heading yaw)
    if (const auto* rig = subsystemHost_.get<render::CharacterRigSubsystem>();
        rig != nullptr && rig->hasActiveRigForScene(&scene_)) {
        const bool wantFollow = characterCameraControls_.followCharacterRoot ||
            characterCameraControls_.followCharacterHeading;
        const float3 liveRoot = rig->liveRootWorldOffset();
        const float liveYaw = rig->liveRootWorldHeadingYawDeg();
        const bool rootMoved = std::hypot(liveRoot.x, liveRoot.z) > 1e-4f ||
            std::hypot(smoothedFollowRootPos_.x, smoothedFollowRootPos_.z) > 1e-4f;
        const bool headingActive = characterCameraControls_.followCharacterHeading &&
            (std::abs(render::wrapAngleDeg180(liveYaw - smoothedFollowHeadingDeg_)) > 0.02f);

        const bool allowFollowNow = characterPlayControlMode_ || (viewportCameraDragButton_ == -1);
        if (wantFollow && (rootMoved || headingActive) && allowFollowNow) {
            if (followCamLastTickSeconds_ <= 0.0 || !followCamInitialized_) {
                smoothedFollowRootPos_ = liveRoot;
                smoothedFollowHeadingDeg_ = liveYaw;
                followCamInitialized_ = true;
                followCamLastTickSeconds_ = now;
                cameraUpdated = true;
            } else {
                const float dtFollow = static_cast<float>(std::clamp(now - followCamLastTickSeconds_, 0.0, 0.1));
                followCamLastTickSeconds_ = now;
                if (dtFollow > 1e-5f) {
                    const float baseTau = std::clamp(characterCameraControls_.followDampingTauSec, 0.0f, 1.0f);
                    const float3 prevPos = smoothedFollowRootPos_;
                    const float prevYaw = smoothedFollowHeadingDeg_;
                    // M6.2.5 SmoothCam-style distance-adaptive XZ follow + separate gentle vertical Y interpolation:
                    // Silky near frame center (1.15x tau) so pivots & curve leans read gracefully in 3D space,
                    // tightening smoothly (down to 0.45x tau) as lag approaches 0.65m so fast runs stay centered!
                    const float lagXZ = std::hypot(
                        liveRoot.x - smoothedFollowRootPos_.x,
                        liveRoot.z - smoothedFollowRootPos_.z);
                    const float lagFrac = std::clamp((lagXZ - 0.08f) / (0.65f - 0.08f), 0.0f, 1.0f);
                    const float lagSmooth = lagFrac * lagFrac * (3.0f - 2.0f * lagFrac);
                    const float effTauXZ = (baseTau <= 1e-4f)
                        ? 0.0f
                        : (characterPlayControlMode_
                            ? (baseTau * (1.15f + (0.45f - 1.15f) * lagSmooth))
                            : baseTau);
                    const float effTauY = (baseTau <= 1e-4f)
                        ? 0.0f
                        : (characterPlayControlMode_ ? std::max(baseTau * 0.92f, 0.14f) : baseTau);
                    const float alphaXZ = (effTauXZ <= 1e-4f) ? 1.0f : (1.0f - std::exp(-dtFollow / effTauXZ));
                    const float alphaY  = (effTauY  <= 1e-4f) ? 1.0f : (1.0f - std::exp(-dtFollow / effTauY));
                    const float alphaYaw = (baseTau <= 1e-4f) ? 1.0f : (1.0f - std::exp(-dtFollow / baseTau));
                    smoothedFollowRootPos_.x += (liveRoot.x - smoothedFollowRootPos_.x) * alphaXZ;
                    smoothedFollowRootPos_.y += (liveRoot.y - smoothedFollowRootPos_.y) * alphaY;
                    smoothedFollowRootPos_.z += (liveRoot.z - smoothedFollowRootPos_.z) * alphaXZ;
                    const float yawErr = render::wrapAngleDeg180(liveYaw - smoothedFollowHeadingDeg_);
                    smoothedFollowHeadingDeg_ = render::wrapAngleDeg180(smoothedFollowHeadingDeg_ + yawErr * alphaYaw);
                    if (length(smoothedFollowRootPos_ - prevPos) > 1e-4f ||
                        std::abs(render::wrapAngleDeg180(smoothedFollowHeadingDeg_ - prevYaw)) > 1e-2f) {
                        cameraUpdated = true;
                    }
                }
            }
        } else {
            followCamLastTickSeconds_ = now;
        }
    }

    // 2. M3.4 360 deg Smooth Turntable
    if (!characterCameraControls_.turntableEnabled) {
        turntableLastTickSeconds_ = 0.0;
        if (cameraUpdated) {
            applyCharacterCameraControls(/*cameraCut=*/false);
            viewportPreviewNeedsRender_ = true;
        }
        return;
    }
    if (characterCameraControls_.turntablePauseOnDrag && viewportCameraDragButton_ != -1) {
        characterCameraControls_.turntableEnabled = false;
        turntableLastTickSeconds_ = 0.0;
        sceneStatus_ = "Turntable paused on manual viewport camera drag.";
        return;
    }

    if (turntableLastTickSeconds_ <= 0.0) {
        turntableLastTickSeconds_ = now;
        if (cameraUpdated) {
            applyCharacterCameraControls(/*cameraCut=*/false);
        }
        viewportPreviewNeedsRender_ = true;
        return;
    }
    const double dt = std::clamp(now - turntableLastTickSeconds_, 0.0, 0.1);
    turntableLastTickSeconds_ = now;
    if (dt <= 0.0 || std::abs(characterCameraControls_.turntableSpeedDegPerSec) < 1e-3f) {
        if (cameraUpdated) {
            applyCharacterCameraControls(/*cameraCut=*/false);
            viewportPreviewNeedsRender_ = true;
        }
        return;
    }

    const float deltaDeg = static_cast<float>(dt) * characterCameraControls_.turntableSpeedDegPerSec;
    characterCameraControls_.orbitAzimuthOffsetDeg = render::wrapAngleDeg180(
        characterCameraControls_.orbitAzimuthOffsetDeg + deltaDeg);
    applyCharacterCameraControls(/*cameraCut=*/false);

    if (characterCameraControls_.turntableSyncLightRig) {
        studioLightingControls_.rigAzimuthOffsetDeg = render::wrapAngleDeg180(
            studioLightingControls_.rigAzimuthOffsetDeg + deltaDeg);
        applyStudioLightingControls();
    }
    viewportPreviewNeedsRender_ = true;
}

std::filesystem::path EditorApplication::buildDefaultCleanSnapshotPath() const
{
    auto dir = snapshotDirectory_.empty() ? std::filesystem::path("Captures") : io::pathFromUtf8(snapshotDirectory_);
    if (dir.is_relative()) {
        dir = std::filesystem::path(PROJECT_SOURCE_DIR) / dir;
    }
    const auto now = std::chrono::system_clock::now();
    const std::time_t nowT = std::chrono::system_clock::to_time_t(now);
    std::tm localTm{};
#if defined(_WIN32)
    localtime_s(&localTm, &nowT);
#else
    localtime_r(&nowT, &localTm);
#endif
    char stamp[32]{};
    std::snprintf(
        stamp,
        sizeof(stamp),
        "%04d%02d%02d_%02d%02d%02d",
        localTm.tm_year + 1900,
        localTm.tm_mon + 1,
        localTm.tm_mday,
        localTm.tm_hour,
        localTm.tm_min,
        localTm.tm_sec);

    std::string sceneStem = scene_.documentPath().empty()
        ? io::pathUtf8(scene_.sourcePath().stem())
        : io::pathUtf8(scene_.documentPath().stem());
    if (sceneStem.ends_with(".metallic_scene")) {
        sceneStem.erase(sceneStem.size() - std::string_view(".metallic_scene").size());
    }
    if (sceneStem.empty()) {
        sceneStem = "Character";
    }
    const std::string presetName = render::characterCameraPresetName(characterCameraControls_.activePreset);
    return dir / io::pathFromUtf8(sceneStem + "_" + presetName + "_" + stamp + ".png");
}

bool EditorApplication::captureCleanViewportSnapshot(
    std::filesystem::path& path, SnapshotTarget target, std::string& outError)
{
    using namespace render;
    outError.clear();
    if (device_ == nullptr || graphicsQueue_ == nullptr || graphExecutor_ == nullptr || !viewportPreviewValid_) {
        outError = "Viewport preview is not ready for snapshot capture.";
        return false;
    }
    if (!frameSubmissions_.wait() || !graphExecutor_->waitForSubmittedWork()) {
        outError = "GPU synchronization failed before snapshot readback.";
        return false;
    }

    const std::string outputName = activePreviewOutput_.empty()
        ? renderGraph_.firstOutputName()
        : activePreviewOutput_;
    RenderGraphResource* output = graphExecutor_->outputResource(outputName);
    if (output == nullptr || output->texture == nullptr) {
        outError = "Active render output texture is unavailable (" + outputName + ").";
        return false;
    }

    Texture& tex = *output->texture;
    const TextureDesc& desc = tex.desc();
    if (desc.width == 0u || desc.height == 0u || desc.type != TextureType::Texture2D) {
        outError = "Active render output is not a valid 2D image.";
        return false;
    }

    uint32_t pixelStride = 0u;
    switch (desc.format) {
    case Format::RGBA8Unorm:
    case Format::RGBA8sRGB:
    case Format::BGRA8Unorm:
    case Format::BGRA8sRGB:
        pixelStride = 4u;
        break;
    case Format::RGBA16Sfloat:
        pixelStride = 8u;
        break;
    case Format::RGBA32Sfloat:
        pixelStride = 16u;
        break;
    default:
        outError = "Unsupported render output texture format for PNG snapshot.";
        return false;
    }

    const size_t totalBytes = size_t(desc.width) * size_t(desc.height) * pixelStride;
    auto readback = device_->createBuffer(BufferDesc{
        .size = totalBytes,
        .usage = BufferUsageBits::TransferDestination,
        .memoryLocation = MemoryLocation::HostReadback,
    });
    auto pool = device_->createCommandPool(*graphicsQueue_);
    auto fence = device_->createFence(false);
    if (!readback || !*readback || !pool || !*pool || !fence || !*fence) {
        outError = "Failed to allocate GPU readback resources.";
        return false;
    }

    auto commands = (*pool)->createCommandBuffer();
    if (!commands || !*commands || !(*commands)->begin()) {
        outError = "Failed to record snapshot readback command buffer.";
        return false;
    }

    TextureBarrierDesc toSrc{
        .texture = &tex,
        .oldLayout = TextureLayout::ShaderRead,
        .newLayout = TextureLayout::TransferSource,
        .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
    };
    if (!(*commands)->synchronize({.textures = {&toSrc, 1}})) {
        outError = "Failed to transition preview output to TransferSource.";
        return false;
    }
    const auto sliceRes = (*readback)->slice();
    if (!sliceRes || !(*commands)->copyTextureToBuffer({
            .texture = &tex,
            .buffer = *sliceRes,
            .bufferRowPitch = desc.width * pixelStride,
            .bufferSlicePitch = static_cast<uint32_t>(totalBytes),
            .width = desc.width,
            .height = desc.height,
        })) {
        outError = "Failed to copy preview texture to host readback buffer.";
        return false;
    }
    TextureBarrierDesc toShaderRead{
        .texture = &tex,
        .oldLayout = TextureLayout::TransferSource,
        .newLayout = TextureLayout::ShaderRead,
        .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
        .after = {PipelineStageBits::FragmentShader, AccessBits::ShaderRead},
    };
    if (!(*commands)->synchronize({.textures = {&toShaderRead, 1}}) || !(*commands)->end()) {
        outError = "Failed to finalize snapshot readback command buffer.";
        return false;
    }

    CommandBuffer* rawCmd = commands->get();
    if (!graphicsQueue_->submit({.commandBuffers = {&rawCmd, 1}, .signalFence = fence->get()}) || !(*fence)->wait()) {
        outError = "Failed to submit or wait on GPU snapshot readback.";
        return false;
    }

    (*readback)->invalidate();
    const auto* mapped = static_cast<const uint8_t*>((*readback)->map());
    if (mapped == nullptr) {
        outError = "Failed to map host readback buffer.";
        return false;
    }

    const size_t pixelCount = size_t(desc.width) * size_t(desc.height);
    std::vector<uint8_t> rgb(pixelCount * 3u);
    const float scRgbScale = (desc.format == Format::RGBA16Sfloat && isHDROutput(displayOutput_.mode))
        ? (80.0f / std::max(displayOutput_.paperWhiteNits, 1.0f))
        : 1.0f;
    const bool isBgra = (desc.format == Format::BGRA8Unorm || desc.format == Format::BGRA8sRGB);

    for (size_t i = 0u; i < pixelCount; ++i) {
        if (desc.format == Format::RGBA16Sfloat) {
            uint16_t h[3]{};
            std::memcpy(h, mapped + i * 8u, 6u);
            rgb[i * 3u + 0u] = linearToSrgbByte(decodeHalfToFloat(h[0]) * scRgbScale);
            rgb[i * 3u + 1u] = linearToSrgbByte(decodeHalfToFloat(h[1]) * scRgbScale);
            rgb[i * 3u + 2u] = linearToSrgbByte(decodeHalfToFloat(h[2]) * scRgbScale);
        } else if (desc.format == Format::RGBA32Sfloat) {
            float f[3]{};
            std::memcpy(f, mapped + i * 16u, 12u);
            rgb[i * 3u + 0u] = linearToSrgbByte(f[0] * scRgbScale);
            rgb[i * 3u + 1u] = linearToSrgbByte(f[1] * scRgbScale);
            rgb[i * 3u + 2u] = linearToSrgbByte(f[2] * scRgbScale);
        } else {
            rgb[i * 3u + 0u] = mapped[i * 4u + (isBgra ? 2u : 0u)];
            rgb[i * 3u + 1u] = mapped[i * 4u + 1u];
            rgb[i * 3u + 2u] = mapped[i * 4u + (isBgra ? 0u : 2u)];
        }
    }
    (*readback)->unmap();

    // Two clicks can share a timestamp. Never replace a previous automatic
    // capture, even if another process claims the suggested name first.
    const bool automatic = target == SnapshotTarget::Automatic;
    if (automatic) { path = suggestDocumentCopy(path, "", ".png"); }
    if (!writeRgb8PngFile(path, automatic, rgb, desc.width, desc.height, outError)) {
        return false;
    }
    lastCleanSnapshotWidth_ = desc.width;
    lastCleanSnapshotHeight_ = desc.height;
    return true;
}

} // namespace metallic
