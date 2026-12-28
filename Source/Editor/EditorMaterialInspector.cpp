#include "Editor/EditorApplication.h"
#include "Runtime/Material/MaterialValueIR.h"

#include "imgui.h"
#include "ImGuizmo.h"

#include <algorithm>
#include <array>
#include <exception>
#include <string>

namespace metallic {

std::vector<int32_t> EditorApplication::selectedMaterialIndices() const
{
    std::vector<int32_t> indices;
    const auto add = [&](int32_t index) {
        if (index >= 0 && static_cast<size_t>(index) < scene_.materials().size() &&
            std::find(indices.begin(), indices.end(), index) == indices.end()) {
            indices.push_back(index);
        }
    };
    if (sceneSelection_.type == SceneSelectionType::Material) {
        add(sceneSelection_.index);
    } else if (sceneSelection_.type == SceneSelectionType::RenderPrimitive) {
        if (const auto* instance = selectedRenderNode()) {
            add(instance->materialIndex);
        } else if (sceneSelection_.index >= 0 &&
            static_cast<size_t>(sceneSelection_.index) < scene_.renderPrimitives().size()) {
            add(scene_.renderPrimitives()[sceneSelection_.index].materialIndex);
        }
    } else if (sceneSelection_.type == SceneSelectionType::Mesh) {
        for (const auto& primitive : scene_.renderPrimitives()) {
            if (primitive.meshIndex == sceneSelection_.index) { add(primitive.materialIndex); }
        }
    } else if (const auto object = selectedSceneObject()) {
        for (const auto& node : scene_.renderNodes()) {
            if (node.object == object.entity()) { add(node.materialIndex); }
        }
    }
    return indices;
}

void EditorApplication::notifySceneMaterialsChanged(bool invalidateAccelerationStructure)
{
    renderWorld_.notifySceneMaterialsChanged();
    historyResources_.invalidateAll();
    historyFrameIndex_ = 0;
    if (graphExecutor_ == nullptr || !graphExecutor_->compiled()) { viewportPreviewValid_ = false; }
    viewportPreviewNeedsRender_ = true;
    (void)invalidateAccelerationStructure; // CLAS geometry remains shared; alpha is evaluated by the material shader.

}

void EditorApplication::drawSelectedMaterialInspector()
{
    const auto materials = selectedMaterialIndices();
    for (const int32_t index : materials) { drawMaterialInspector(index); }
    if (!materials.empty()) { ImGui::Separator(); }
}

const EditorApplication::MaterialProgramControls& EditorApplication::materialProgramControls(
    int32_t materialIndex, const std::string& source)
{
    static const MaterialProgramControls legacy;
    if (source.empty()) { return legacy; }
    // Instance values change during every drag. Only the program text changes
    // the live slots and the surface inputs supported by MaterialValueProgramSet.
    auto& controls = inspectorPrograms_[materialIndex];
    if (controls.source != source) {
        controls = {.source = source};
        try {
            const auto ir = render::MaterialValueIR::parse(source);
            controls.parameterMask = ir.usage().parameterMask;
            // A coverage-only program leaves the standard surface unchanged.
            if (ir.outputs().size() > ir.outputs().count("coverage")) {
                controls.supportsTransmission = !ir.closure() && ir.outputs().contains("attenuationColor");
                controls.supportsDiffuseTransmission = false;
            }
        } catch (const std::exception& e) {
            controls.error = e.what();
        }
    }
    return controls;
}

void EditorApplication::drawMaterialInspector(int32_t materialIndex)
{
    if (materialIndex < 0 || static_cast<size_t>(materialIndex) >= scene_.materials().size()) { return; }
    // A frame-local copy keeps the command's before value stable during editing.
    const scene::RenderMaterial properties = scene_.materials()[materialIndex];
    scene::RenderMaterial edited = properties;
    ImGui::PushID("MaterialInspector");
    ImGui::PushID(materialIndex);
    const std::string title = "Material: " + (properties.name.empty()
        ? std::string("Unnamed") : properties.name) + "###MaterialProperties";
    if (!ImGui::CollapsingHeader(title.c_str(), ImGuiTreeNodeFlags_DefaultOpen)) {
        const auto* active = std::get_if<MaterialEditValue>(&inspectorPropertyStartValue_);
        if (inspectorPropertyEditing_ && active != nullptr && active->materialIndex == materialIndex) {
            finishActiveInspectorPropertyTransaction();
        }
        ImGui::PopID();
        ImGui::PopID();
        return;
    }

    const auto references = std::count_if(scene_.renderNodes().begin(), scene_.renderNodes().end(),
        [materialIndex](const auto& node) { return node.materialIndex == materialIndex; });
    ImGui::TextDisabled("Material %d | %zu primitive instances", materialIndex, static_cast<size_t>(references));
    if (references > 1) { ImGui::TextWrapped("Edits apply to every instance sharing this material."); }

    const bool transformEditing = gizmoWasUsing_ || inspectorTransformEditing_ || ImGuizmo::IsUsingAny();
    const bool componentEditing = inspectorPropertyEditing_ &&
        !std::holds_alternative<MaterialEditValue>(inspectorPropertyStartValue_);
    if (transformEditing || componentEditing) {
        ImGui::TextDisabled("Finish the active transform or component edit to edit this material.");
    }
    bool changed = false;
    bool editDeactivated = false;
    const auto beginEdit = [&]() {
        beginInspectorPropertyEdit(scene::kNullSceneEntity, scene_.sceneGraph().lifetimeRevision(),
            MaterialEditValue{materialIndex, properties});
    };
    const auto trackEdit = [&]() {
        if (ImGui::IsItemActivated()) { beginEdit(); }
        editDeactivated = ImGui::IsItemDeactivated() || editDeactivated;
    };
    const auto scalar = [&](const char* label, float& value, float min, float max, float step = 0.01f) {
        changed = ImGui::DragFloat(label, &value, step, min, max, "%.3f", ImGuiSliderFlags_AlwaysClamp) || changed;
        trackEdit();
    };
    const auto color = [&](const char* label, float3& value, bool hdr = false) {
        float values[3]{value.x, value.y, value.z};
        if (ImGui::ColorEdit3(label, values, ImGuiColorEditFlags_Float | (hdr ? ImGuiColorEditFlags_HDR : 0))) {
            value = float3(values[0], values[1], values[2]);
            changed = true;
        }
        trackEdit();
    };

    const auto& program = materialProgramControls(materialIndex, edited.valueProgram);
    if (!program.error.empty()) { ImGui::TextWrapped("%s", program.error.c_str()); }
    ImGui::BeginDisabled(transformEditing || componentEditing || !program.error.empty());
    // Keyboard input previews immediately, just like dragging. Applying values
    // before focus leaves also preserves transaction order between materials.
    ImGui::PushItemFlag(ImGuiItemFlags_LiveEditOnInputScalar, true);
    ImGui::PushItemWidth(std::max(100.0f, ImGui::GetContentRegionAvail().x * 0.55f));
    ImGui::TextDisabled("Authored colors: linear Rec.709 (converted on upload)");
    if (!edited.valueProgram.empty() && ImGui::CollapsingHeader("Material program parameters", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextWrapped("Graph outputs override their corresponding legacy factors. Edit instance slots below; texture nodes read assigned resources.");
        std::array<const scene::RenderMaterialValueParameterDesc*, scene::kMaterialValueParameterSlots> metaBySlot{};
        for (const auto& entry : edited.valueParameterMetadata) {
            if (entry.slot < scene::kMaterialValueParameterSlots) { metaBySlot[entry.slot] = &entry; }
        }
        bool anyNamedOrActive = false;
        for (uint32_t slot = 0; slot < scene::kMaterialValueParameterSlots; ++slot) {
            const auto* meta = metaBySlot[slot];
            if (meta == nullptr && (program.parameterMask & (1u << slot)) == 0) { continue; }
            anyNamedOrActive = true;
            ImGui::PushID(static_cast<int>(slot));
            const std::string label = (meta != nullptr && !meta->name.empty())
                ? (meta->name + " [" + std::to_string(slot) + "]")
                : ("Parameter " + std::to_string(slot));
            float* slotData = edited.valueParameters.data() + slot * 4;
            if (meta != nullptr && meta->type == "color") {
                changed = ImGui::ColorEdit3(label.c_str(), slotData, ImGuiColorEditFlags_Float) || changed;
            } else if (meta != nullptr && meta->type == "scalar") {
                float scalarValue = slotData[0];
                if (ImGui::DragFloat(label.c_str(), &scalarValue, 0.01f, meta->minimum, meta->maximum, "%.3f", ImGuiSliderFlags_AlwaysClamp)) {
                    slotData[0] = slotData[1] = slotData[2] = slotData[3] = scalarValue;
                    changed = true;
                }
            } else {
                changed = ImGui::DragFloat4(label.c_str(), slotData, 0.005f) || changed;
            }
            trackEdit();
            ImGui::PopID();
        }
        if (!anyNamedOrActive) {
            ImGui::TextDisabled("No active parameter slots in this program.");
        }
        if (ImGui::TreeNode("All parameter slots (0..15)")) {
            for (uint32_t slot = 0; slot < scene::kMaterialValueParameterSlots; ++slot) {
                ImGui::PushID(static_cast<int>(slot) + 100);
                const auto label = "Slot " + std::to_string(slot);
                changed = ImGui::DragFloat4(label.c_str(), edited.valueParameters.data() + slot * 4, 0.005f) || changed;
                trackEdit();
                ImGui::PopID();
            }
            ImGui::TreePop();
        }
    }
    float base[4]{edited.baseColorFactor.x, edited.baseColorFactor.y, edited.baseColorFactor.z, edited.baseColorFactor.w};
    if (ImGui::ColorEdit4("Base color", base, ImGuiColorEditFlags_Float)) {
        edited.baseColorFactor = float4(base[0], base[1], base[2], base[3]);
        changed = true;
    }
    trackEdit();
    scalar("Metallic", edited.metallicFactor, 0.0f, 1.0f);
    scalar("Roughness", edited.roughnessFactor, 0.0f, 1.0f);
    color("Emission", edited.emissiveFactor, true);

    if (ImGui::CollapsingHeader("Surface details")) {
        if (edited.displacementTexture.textureIndex >= 0) {
            scalar("Displacement magnitude", edited.displacementMagnitude, -1000000.0f, 1000000.0f);
            scalar("Displacement center", edited.displacementCenter, 0.0f, 1.0f);
            ImGui::TextWrapped("Enable Material Displacement Tessellation in VBuffer and CLAS Displacement Tessellation on the geometry producer for matching ray-traced surfaces. Magnitude uses world units.");
        }
        scalar("Normal scale", edited.normalTextureScale, -10.0f, 10.0f);
        scalar("Occlusion", edited.occlusionTextureStrength, 0.0f, 1.0f);
        changed = ImGui::InputScalar("Decal receiver mask", ImGuiDataType_U32, &edited.decalReceiverMask,
            nullptr, nullptr, "%08X", ImGuiInputTextFlags_CharsHexadecimal) || changed;
        trackEdit();
        if (ImGui::BeginCombo("Alpha mode", edited.alphaMode.c_str())) {
            for (const char* mode : {"OPAQUE", "MASK", "BLEND"}) {
                if (ImGui::Selectable(mode, edited.alphaMode == mode) && edited.alphaMode != mode) {
                    beginEdit();
                    edited.alphaMode = mode;
                    changed = true;
                    editDeactivated = true;
                }
            }
            ImGui::EndCombo();
        }
        if (edited.alphaMode == "MASK") { scalar("Alpha cutoff", edited.alphaCutoff, 0.0f, 1.0f); }
        if (edited.alphaMode == "BLEND") {
            ImGui::SeparatorText("Thin fabric / hosiery");
            const auto preset = [&](const char* label, float grazing, float denier) {
                if (ImGui::SmallButton(label)) {
                    beginEdit();
                    edited.thinFabricGrazing = grazing;
                    edited.thinFabricDenier = denier;
                    changed = true;
                    editDeactivated = true;
                }
            };
            preset("Auto", 1.0f, 0.0f); ImGui::SameLine();
            preset("White Veil", 0.25f, 0.0f); ImGui::SameLine();
            preset("15D", 0.75f, 15.0f); ImGui::SameLine();
            preset("30D", 1.0f, 30.0f); ImGui::SameLine();
            preset("80D", 1.5f, 80.0f);
            scalar("Grazing opacity", edited.thinFabricGrazing, 0.0f, 4.0f, 0.02f);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Porous-weave grazing Fresnel strength [0..4]. 0 = flat alpha / white veil, 1 = physical default.");
            }
            scalar("Fabric denier (D)", edited.thinFabricDenier, 0.0f, 120.0f, 0.5f);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Explicit hosiery denier [0..120]. 0 = auto from texture alpha; 15D ultra-sheer, 30D classic, 80D dense tights.");
            }
            ImGui::TextDisabled("0 D falls back to the auto porous-weave curve.");
        }
        if (ImGui::Checkbox("Double sided", &edited.doubleSided)) {
            beginEdit();
            changed = true;
            editDeactivated = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Controls raster back-face culling. Ray paths currently trace both faces.");
        }
    }
    if (ImGui::CollapsingHeader("Transmission and volume")) {
        ImGui::BeginDisabled(!program.supportsTransmission);
        scalar("Transmission", edited.transmissionFactor, 0.0f, 1.0f);
        ImGui::EndDisabled();
        if (!program.supportsTransmission) {
            ImGui::TextDisabled("Transmission requires an OpenPBR attenuationColor output.");
        }
        scalar("IOR", edited.ior, 1.0f, 10.0f);
        scalar("Thickness", edited.thicknessFactor, 0.0f, 1000000.0f);
        scalar("Attenuation distance", edited.attenuationDistance, 0.0f, 1000000.0f);
        ImGui::TextDisabled("Distance 0 disables volume attenuation.");
        color("Attenuation color", edited.attenuationColor);
        ImGui::BeginDisabled(!program.supportsDiffuseTransmission);
        scalar("Diffuse transmission", edited.diffuseTransmissionFactor, 0.0f, 1.0f);
        ImGui::EndDisabled();
        if (!program.supportsDiffuseTransmission) {
            ImGui::TextDisabled("Surface programs do not support diffuse transmission.");
        }
        color("Diffuse tint", edited.diffuseTransmissionColor);
    }
    ImGui::PopItemWidth();
    ImGui::PopItemFlag();
    ImGui::EndDisabled();

    if (changed && (!scene::materialPropertiesEqual(properties, edited) || properties.customTextures != edited.customTextures)) {
        beginEdit();
        if (applySceneEditValue(scene::kNullSceneEntity, MaterialEditValue{materialIndex, edited})) {
            sceneStatus_ = "Updated material: " + properties.name;
        } else {
            sceneStatus_ = "Material values must be finite and within their supported ranges.";
        }
    }
    const auto* activeEdit = std::get_if<MaterialEditValue>(&inspectorPropertyStartValue_);
    if (editDeactivated && activeEdit != nullptr && activeEdit->materialIndex == materialIndex) {
        finishActiveInspectorPropertyTransaction();
    }

    if (ImGui::CollapsingHeader("Texture inputs")) {
        ImGui::TextWrapped("Factors multiply the assigned textures. Color values use linear RGB.");
        const auto texture = [&](const char* label, const scene::RenderTextureInfo& info) {
            if (info.textureIndex < 0) { ImGui::TextDisabled("%s: none", label); }
            else { ImGui::Text("%s: texture %d, UV %d", label, info.textureIndex, info.texCoord); }
        };
        texture("Base color", properties.baseColorTexture);
        texture("Metallic / roughness", properties.metallicRoughnessTexture);
        texture("Normal", properties.normalTexture);
        texture("Displacement", properties.displacementTexture);
        texture("Occlusion", properties.occlusionTexture);
        texture("Emission", properties.emissiveTexture);
        texture("Transmission", properties.transmissionTexture);
        texture("Thickness", properties.thicknessTexture);
        texture("Diffuse transmission", properties.diffuseTransmissionTexture);
        texture("Diffuse tint", properties.diffuseTransmissionColorTexture);
        if (ImGui::TreeNode("Custom textures (0..7)")) {
            for (size_t i = 0; i < properties.customTextures.size(); ++i) {
                const auto label = "Custom " + std::to_string(i);
                texture(label.c_str(), properties.customTextures[i]);
            }
            ImGui::TreePop();
        }
    }
    if (ImGui::CollapsingHeader("Feature diagnostics")) {
        const auto show = [&](const char* target, material::FeatureCompileTarget compileTarget) {
            const auto resolved = material::resolveMaterialFeatures(edited, compileTarget);
            ImGui::TextUnformatted(target);
            ImGui::Text("ProgramSignature: %016llx", static_cast<unsigned long long>(resolved.programSignature));
            ImGui::Text("VisibilitySignature: %016llx", static_cast<unsigned long long>(resolved.visibilitySignature));
            ImGui::Text("PipelineSignature: %016llx", static_cast<unsigned long long>(resolved.pipelineSignature));
            ImGui::Text("Metalness: %s -> %s", material::featurePolicyName(edited.featurePolicies.metalness).data(),
                material::featurePolicyName(resolved.metalnessDecision).data());
            ImGui::Text("Transmission: %s -> %s", material::featurePolicyName(edited.featurePolicies.transmission).data(),
                material::featurePolicyName(resolved.transmissionDecision).data());
        };
        show("Deferred compiler", material::FeatureCompileTarget::Deferred);
        show("Ray-hit compiler", material::FeatureCompileTarget::RayHit);
        ImGui::TextWrapped("Semantic signatures; executable keys also include backend, layout and quality settings.");
    }
    ImGui::TextDisabled("Ctrl+Z / Ctrl+Y: undo / redo | Ctrl+S: save scene");
    ImGui::PopID();
    ImGui::PopID();
}

} // namespace metallic
