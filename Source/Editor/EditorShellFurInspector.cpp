#include "Runtime/IO/Utf8Path.h"
#include "Editor/EditorApplication.h"

#include "Runtime/Render/Core/ShellFurParameters.h"
#include "Runtime/Render/Subsystem/ShellFurSubsystem.h"

#include "imgui.h"
#include "imgui_internal.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace metallic {

namespace {

bool isShellFurPassType(std::string_view type)
{
    return type == "ShellFurVisibilityPass" ||
           type == "ShellFurLightingPass" ||
           type == "ShellFurBlendPass";
}

bool isShellFurGeometryPassType(std::string_view type)
{
    return type == "ShellFurVisibilityPass" || type == "ShellFurBlendPass";
}

bool isShellFurBlendPassType(std::string_view type)
{
    return type == "ShellFurBlendPass";
}

struct DebugViewOption {
    const char* label;
    const char* key;
};

constexpr std::array<DebugViewOption, 8> kShellFurDebugViews{{
    {"Shaded", "shaded"},
    {"Shell Height", "shellHeight"},
    {"Hair Tangent", "hairTangent"},
    {"Self-Shadow", "selfShadow"},
    {"Coverage", "coverage"},
    {"LOD Heatmap", "lodHeatmap"},
    {"Fins Only", "finsOnly"},
    {"Overdraw Heatmap", "overdraw"},
}};

const render::RenderGraphProperties* effectivePropertyPtr(
    const render::RenderGraphNode& node,
    const char* key)
{
    if (node.runtimeProperties.is_object()) {
        if (const auto it = node.runtimeProperties.find(key); it != node.runtimeProperties.end()) {
            return &(*it);
        }
    }
    if (node.properties.is_object()) {
        if (const auto it = node.properties.find(key); it != node.properties.end()) {
            return &(*it);
        }
    }
    return nullptr;
}

bool effectiveBoolProperty(const render::RenderGraphNode& node, const char* key, bool fallback)
{
    if (const auto* val = effectivePropertyPtr(node, key); val != nullptr && val->is_boolean()) {
        return val->get<bool>();
    }
    return fallback;
}

float effectiveFloatProperty(const render::RenderGraphNode& node, const char* key, float fallback)
{
    if (const auto* val = effectivePropertyPtr(node, key); val != nullptr && val->is_number()) {
        const float v = val->get<float>();
        return std::isfinite(v) ? v : fallback;
    }
    return fallback;
}

std::string effectiveStringProperty(const render::RenderGraphNode& node, const char* key, std::string_view fallback)
{
    if (const auto* val = effectivePropertyPtr(node, key); val != nullptr && val->is_string()) {
        return val->get<std::string>();
    }
    return std::string(fallback);
}

int32_t selectDefaultFurRenderNode(const scene::SceneDocument& scene, int32_t preferredRenderNode)
{
    const auto& renderNodes = scene.renderNodes();
    const auto& prims = scene.renderPrimitives();
    if (preferredRenderNode >= 0 && static_cast<size_t>(preferredRenderNode) < renderNodes.size()) {
        const auto& rn = renderNodes[static_cast<size_t>(preferredRenderNode)];
        if (rn.visible && rn.renderPrimitiveIndex >= 0 &&
            static_cast<size_t>(rn.renderPrimitiveIndex) < prims.size() &&
            !prims[static_cast<size_t>(rn.renderPrimitiveIndex)].positions.empty()) {
            return preferredRenderNode;
        }
    }

    int32_t bestNode = scene::kInvalidSceneIndex;
    uint64_t bestScore = 0;
    for (size_t i = 0; i < renderNodes.size(); ++i) {
        const auto& rn = renderNodes[i];
        if (!rn.visible || rn.renderPrimitiveIndex < 0 ||
            static_cast<size_t>(rn.renderPrimitiveIndex) >= prims.size()) {
            continue;
        }
        const auto& prim = prims[static_cast<size_t>(rn.renderPrimitiveIndex)];
        if (prim.positions.empty()) { continue; }
        const uint64_t tris = !prim.indices.empty() ? (prim.indices.size() / 3u) : (prim.positions.size() / 3u);
        const uint64_t score = (tris <= 16u) ? tris : (tris + 1000000ull);
        if (score > bestScore) {
            bestScore = score;
            bestNode = static_cast<int32_t>(i);
        }
    }
    return bestNode;
}

std::string formatRenderNodeLabel(const scene::SceneDocument& scene, int32_t renderNodeIndex)
{
    if (renderNodeIndex < 0 || static_cast<size_t>(renderNodeIndex) >= scene.renderNodes().size()) {
        return "<Unattached>";
    }
    const auto& rn = scene.renderNodes()[static_cast<size_t>(renderNodeIndex)];
    std::string primName = "Primitive";
    uint64_t tris = 0;
    if (rn.renderPrimitiveIndex >= 0 &&
        static_cast<size_t>(rn.renderPrimitiveIndex) < scene.renderPrimitives().size()) {
        const auto& prim = scene.renderPrimitives()[static_cast<size_t>(rn.renderPrimitiveIndex)];
        if (!prim.name.empty()) {
            primName = prim.name;
        }
        tris = !prim.indices.empty() ? (prim.indices.size() / 3u) : (prim.positions.size() / 3u);
    }
    return "[" + std::to_string(renderNodeIndex) + "] " + primName +
           " (" + std::to_string(tris) + " tris)";
}

std::filesystem::path resolveInspectorTexturePath(
    const scene::SceneDocument& scene,
    const std::filesystem::path& inputPath)
{
    if (inputPath.empty()) {
        return {};
    }
    std::error_code ec;
    if (inputPath.is_absolute()) {
        return inputPath.lexically_normal();
    }
    const std::filesystem::path baseDir = !scene.documentPath().empty()
        ? scene.documentPath().parent_path()
        : scene.sourcePath().parent_path();
    if (!baseDir.empty()) {
        const std::filesystem::path candidate = (baseDir / inputPath).lexically_normal();
        if (std::filesystem::exists(candidate, ec)) {
            return candidate;
        }
    }
    ec.clear();
    const std::filesystem::path projCandidate = (std::filesystem::path(PROJECT_SOURCE_DIR) / inputPath).lexically_normal();
    if (std::filesystem::exists(projCandidate, ec)) {
        return projCandidate;
    }
    return !baseDir.empty() ? (baseDir / inputPath).lexically_normal() : inputPath.lexically_normal();
}

std::string displayInspectorTexturePath(
    const scene::SceneDocument& scene,
    const std::filesystem::path& storedPath)
{
    if (storedPath.empty()) {
        return {};
    }
    const std::filesystem::path baseDir = !scene.documentPath().empty()
        ? scene.documentPath().parent_path()
        : scene.sourcePath().parent_path();
    std::error_code ec;
    if (!baseDir.empty() && storedPath.is_absolute()) {
        const std::filesystem::path rel = std::filesystem::relative(storedPath, baseDir, ec);
        if (!ec && !rel.empty() && !io::pathUtf8(rel).starts_with("..")) {
            return io::pathUtf8(rel);
        }
    }
    return io::pathUtf8(storedPath);
}

bool furTexturePathExists(const scene::SceneDocument& scene, const std::filesystem::path& path)
{
    if (path.empty()) {
        return true;
    }
    std::error_code ec;
    if (path.is_absolute()) {
        return std::filesystem::exists(path, ec);
    }
    const std::filesystem::path baseDir = !scene.documentPath().empty()
        ? scene.documentPath().parent_path()
        : scene.sourcePath().parent_path();
    if (!baseDir.empty() && std::filesystem::exists((baseDir / path).lexically_normal(), ec)) {
        return true;
    }
    ec.clear();
    if (std::filesystem::exists((std::filesystem::path(PROJECT_SOURCE_DIR) / path).lexically_normal(), ec)) {
        return true;
    }
    ec.clear();
    return std::filesystem::exists(path, ec);
}

bool inputStdString(
    const char* label,
    std::string& value,
    size_t maxBytes = 256,
    ImGuiInputTextFlags flags = ImGuiInputTextFlags_None)
{
    std::vector<char> buf(std::max(maxBytes, value.size() + 32u), '\0');
    std::memcpy(buf.data(), value.data(), std::min(value.size(), buf.size() - 1u));
    if (ImGui::InputText(label, buf.data(), buf.size(), flags)) {
        value = buf.data();
        return true;
    }
    return false;
}

} // namespace

const scene::ShellFurInstance* EditorApplication::findShellFur(uint32_t id) const
{
    const auto& furs = scene_.shellFurInstances();
    const auto it = std::ranges::find(furs, id, &scene::ShellFurInstance::id);
    return it != furs.end() ? &(*it) : nullptr;
}

const scene::ShellFurInstance* EditorApplication::selectedShellFur() const
{
    return sceneSelection_.shellFurId &&
           sceneSelection_.sceneLifetimeRevision == scene_.sceneGraph().lifetimeRevision()
        ? findShellFur(*sceneSelection_.shellFurId)
        : nullptr;
}

bool EditorApplication::hasShellFurRenderPasses() const
{
    for (const auto& node : renderGraph_.nodes()) {
        if (isShellFurPassType(node.type)) {
            return true;
        }
    }
    return false;
}

bool EditorApplication::shellFurPassesUseSceneOverride() const
{
    for (const auto& node : renderGraph_.nodes()) {
        if (isShellFurGeometryPassType(node.type) && effectiveBoolProperty(node, "overrideParameters", true)) {
            return true;
        }
    }
    return false;
}

bool EditorApplication::setShellFurPassProperty(const char* key, render::RenderGraphProperties value)
{
    if (key == nullptr) {
        return false;
    }
    const std::string_view k(key);
    const bool blendOnly =
        k == "hybridCoreBlend" ||
        k == "hybridCoreSplitFraction" ||
        k == "hybridCoreCoverageThreshold" ||
        k == "ssBounceEnabled" ||
        k == "ssBounceStrength" ||
        k == "ssContactAoStrength" ||
        k == "ssBounceRadius";
    const bool geomOnly =
        k == "overrideParameters" ||
        k == "autoAttachPrimaryMesh" ||
        k == "enableAdaptiveLod" ||
        k == "enableNormalConeCull" ||
        k == "enableHzbCull" ||
        k == "useIndirectPreCull" ||
        k == "enableFins" ||
        k == "enableProxySimplification";

    bool updated = false;
    for (const auto& node : renderGraph_.nodes()) {
        const bool match = blendOnly
            ? isShellFurBlendPassType(node.type)
            : (geomOnly ? isShellFurGeometryPassType(node.type) : isShellFurPassType(node.type));
        if (!match) {
            continue;
        }
        if (renderGraph_.setNodeRuntimeProperty(node.id, key, value)) {
            updated = true;
        }
    }
    if (updated) {
        if (graphExecutor_ != nullptr && !renderGraph_.dirty()) {
            graphExecutor_->syncRuntimeProperties(renderGraph_);
        }
        historyResources_.invalidateAll();
        historyFrameIndex_ = 0;
        viewportPreviewNeedsRender_ = true;
    }
    return updated;
}

std::string EditorApplication::activeShellFurDebugView() const
{
    for (const auto& node : renderGraph_.nodes()) {
        if (isShellFurPassType(node.type)) {
            return effectiveStringProperty(node, "debugView", "shaded");
        }
    }
    return "shaded";
}

void EditorApplication::setShellFurDebugView(std::string_view debugView)
{
    if (setShellFurPassProperty("debugView", std::string(debugView))) {
        renderGraphStatus_ = "Shell-Fur Debug View: " + std::string(debugView);
    }
}

void EditorApplication::notifyShellFurChanged()
{
    // Ensure active Shell-Fur passes evaluate SceneDocument instances rather than LookDev pass overrides.
    if (shellFurPassesUseSceneOverride()) {
        setShellFurPassProperty("overrideParameters", false);
        setShellFurPassProperty("autoAttachPrimaryMesh", false);
    }
    renderWorld_.notifySceneChanged(render::RenderChangeBits::InvalidateTemporalHistory);
    historyResources_.invalidateAll();
    historyFrameIndex_ = 0;
    viewportPreviewNeedsRender_ = true;
}

uint32_t EditorApplication::addShellFurInstance(int32_t attachedRenderNode)
{
    if (!scene_.valid()) {
        return 0u;
    }
    const int32_t targetNode = selectDefaultFurRenderNode(scene_, attachedRenderNode);
    if (targetNode < 0) {
        sceneStatus_ = "No valid mesh primitive available to attach Shell Fur.";
        return 0u;
    }

    scene::ShellFurInstance fur;
    fur.id = 1u;
    while (findShellFur(fur.id) != nullptr) {
        ++fur.id;
    }
    fur.name = "ShellFur #" + std::to_string(fur.id);
    fur.attachedRenderNode = targetNode;
    fur.visible = true;

    if (!scene_.setShellFurInstance(fur)) {
        sceneStatus_ = "Failed to add Shell Fur instance.";
        return 0u;
    }

    sceneSelection_ = SceneSelection{
        .type = SceneSelectionType::ShellFur,
        .sceneLifetimeRevision = scene_.sceneGraph().lifetimeRevision(),
        .shellFurId = fur.id,
    };
    sceneNonTransformDirty_ = true;
    updateSceneDirtyState();
    notifyShellFurChanged();
    sceneStatus_ = "Added Shell Fur '" + fur.name + "' on " + formatRenderNodeLabel(scene_, targetNode);
    return fur.id;
}

void EditorApplication::drawSceneShellFur(const scene::ShellFurInstance& fur)
{
    const auto lifetime = scene_.sceneGraph().lifetimeRevision();
    const std::string label = fur.name.empty()
        ? ("ShellFur #" + std::to_string(fur.id))
        : fur.name;
    const bool selected =
        sceneSelection_.sceneLifetimeRevision == lifetime &&
        sceneSelection_.shellFurId == fur.id;
    const ImGuiTreeNodeFlags flags =
        ImGuiTreeNodeFlags_Leaf |
        ImGuiTreeNodeFlags_NoTreePushOnOpen |
        ImGuiTreeNodeFlags_SpanAvailWidth |
        (selected ? ImGuiTreeNodeFlags_Selected : 0);

    ImGui::PushID("SceneShellFur");
    ImGui::PushID(static_cast<int>(fur.id));
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TreeNodeEx("ShellFurRow", flags, "%s", label.c_str());
    if (ImGui::IsItemClicked()) {
        sceneSelection_ = SceneSelection{
            .type = SceneSelectionType::ShellFur,
            .sceneLifetimeRevision = lifetime,
            .shellFurId = fur.id,
        };
    }
    ImGui::TableNextColumn();
    if (fur.visible) {
        ImGui::Text("Fur (%uL)", fur.shellCount);
    } else {
        ImGui::TextDisabled("Fur (hidden)");
    }
    ImGui::PopID();
    ImGui::PopID();
}

void EditorApplication::drawShellFurControls()
{
    ImGui::PushID("SceneShellFurs");
    int32_t preferredNode = scene::kInvalidSceneIndex;
    if (const auto* rn = selectedRenderNode(); rn != nullptr) {
        preferredNode = sceneSelection_.renderNodeIndex;
    } else if (const auto obj = selectedSceneObject(); obj) {
        if (const auto* mesh = obj.tryGetComponent<scene::MeshComponent>();
            mesh != nullptr && !mesh->renderNodeIndices.empty()) {
            preferredNode = mesh->renderNodeIndices.front();
        }
    }

    if (ImGui::Button("Add Shell Fur")) {
        addShellFurInstance(preferredNode);
    }
    if (!scene_.shellFurInstances().empty()) {
        ImGui::SameLine();
        ImGui::BeginDisabled(!scene_.dirty());
        if (ImGui::Button("Save Scene")) {
            saveScene();
        }
        ImGui::EndDisabled();
    }

    if (scene_.shellFurInstances().empty()) {
        ImGui::TextDisabled("No Shell-Fur instances authored in SceneDocument.");
    } else {
        const auto lifetime = scene_.sceneGraph().lifetimeRevision();
        for (size_t i = 0; i < scene_.shellFurInstances().size(); ++i) {
            const auto& fur = scene_.shellFurInstances()[i];
            ImGui::PushID(static_cast<int>(fur.id));
            const bool selected =
                sceneSelection_.sceneLifetimeRevision == lifetime &&
                sceneSelection_.shellFurId == fur.id;
            const std::string label =
                (fur.name.empty() ? ("ShellFur #" + std::to_string(fur.id)) : fur.name) +
                " [" + std::to_string(fur.shellCount) + " shells" +
                (fur.visible ? "]" : ", hidden]");
            if (ImGui::Selectable(label.c_str(), selected)) {
                sceneSelection_ = SceneSelection{
                    .type = SceneSelectionType::ShellFur,
                    .sceneLifetimeRevision = lifetime,
                    .shellFurId = fur.id,
                };
            }
            ImGui::PopID();
        }
    }
    ImGui::PopID();
}

void EditorApplication::drawSelectedNodeShellFurInspector()
{
    if (!scene_.valid()) {
        return;
    }

    std::vector<int32_t> candidateRenderNodes;
    if (sceneSelection_.renderNodeIndex >= 0 &&
        static_cast<size_t>(sceneSelection_.renderNodeIndex) < scene_.renderNodes().size()) {
        candidateRenderNodes.push_back(sceneSelection_.renderNodeIndex);
    } else if (const auto obj = selectedSceneObject(); obj) {
        if (const auto* mesh = obj.tryGetComponent<scene::MeshComponent>(); mesh != nullptr) {
            candidateRenderNodes = mesh->renderNodeIndices;
        }
    } else if (sceneSelection_.type == SceneSelectionType::RenderPrimitive &&
               sceneSelection_.index >= 0) {
        for (size_t i = 0; i < scene_.renderNodes().size(); ++i) {
            if (scene_.renderNodes()[i].renderPrimitiveIndex == sceneSelection_.index) {
                candidateRenderNodes.push_back(static_cast<int32_t>(i));
            }
        }
    } else if (sceneSelection_.type == SceneSelectionType::Mesh && sceneSelection_.meshIndex >= 0) {
        for (size_t i = 0; i < scene_.renderNodes().size(); ++i) {
            const int32_t primIdx = scene_.renderNodes()[i].renderPrimitiveIndex;
            if (primIdx >= 0 && static_cast<size_t>(primIdx) < scene_.renderPrimitives().size() &&
                scene_.renderPrimitives()[static_cast<size_t>(primIdx)].meshIndex == sceneSelection_.meshIndex) {
                candidateRenderNodes.push_back(static_cast<int32_t>(i));
            }
        }
    }

    if (candidateRenderNodes.empty()) {
        return;
    }

    std::vector<uint32_t> attachedFurIds;
    for (const auto& fur : scene_.shellFurInstances()) {
        if (std::find(candidateRenderNodes.begin(), candidateRenderNodes.end(), fur.attachedRenderNode) !=
            candidateRenderNodes.end()) {
            attachedFurIds.push_back(fur.id);
        }
    }

    const std::string header = "Shell Fur (" + std::to_string(attachedFurIds.size()) + ")###SelectedNodeShellFur";
    if (!ImGui::CollapsingHeader(header.c_str(),
            attachedFurIds.empty() ? ImGuiTreeNodeFlags_None : ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }

    if (attachedFurIds.empty()) {
        ImGui::TextDisabled("No Shell Fur attached to this mesh.");
        if (ImGui::Button("Attach Shell Fur to Mesh")) {
            addShellFurInstance(candidateRenderNodes.front());
        }
    } else {
        for (const uint32_t furId : attachedFurIds) {
            const auto* fur = findShellFur(furId);
            if (fur == nullptr) { continue; }
            ImGui::PushID(static_cast<int>(furId));
            if (drawShellFurInspector(*fur)) {
                ImGui::PopID();
                break;
            }
            ImGui::PopID();
            ImGui::Separator();
        }
    }
    ImGui::Separator();
}

bool EditorApplication::drawShellFurInspector(scene::ShellFurInstance fur)
{
    ImGui::PushID("ShellFurInspector");
    ImGui::PushID(static_cast<int>(fur.id));

    const std::string title = fur.name.empty() ? ("Shell Fur #" + std::to_string(fur.id)) : fur.name;
    ImGui::Text("Shell Fur: %s (ID %u)", title.c_str(), fur.id);
    if (!scene_.documentPath().empty()) {
        ImGui::TextDisabled("Document: %s%s",
            io::pathUtf8(scene_.documentPath().filename()).c_str(),
            scene_.dirty() ? " *" : "");
    }

    // Live Save / Remove action bar
    ImGui::BeginDisabled(!scene_.dirty());
    if (ImGui::Button("Save to SceneDocument")) {
        saveScene();
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    const bool removeRequested = ImGui::Button("Remove Shell Fur");

    ImGui::Separator();

    // Real-time Debug View & Pass Integration bar
    if (hasShellFurRenderPasses()) {
        if (shellFurPassesUseSceneOverride()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.78f, 0.28f, 1.0f));
            ImGui::TextWrapped("Active RenderGraph pass has 'overrideParameters=true'. Click below or edit any parameter to switch to SceneDocument-driven fur.");
            ImGui::PopStyleColor();
            if (ImGui::Button("Use SceneDocument Parameters")) {
                setShellFurPassProperty("overrideParameters", false);
                setShellFurPassProperty("autoAttachPrimaryMesh", false);
            }
        }

        const std::string currentDebug = activeShellFurDebugView();
        int currentDebugIdx = 0;
        for (size_t i = 0; i < kShellFurDebugViews.size(); ++i) {
            if (currentDebug == kShellFurDebugViews[i].key) {
                currentDebugIdx = static_cast<int>(i);
                break;
            }
        }
        if (ImGui::BeginCombo("Debug View (Live)", kShellFurDebugViews[static_cast<size_t>(currentDebugIdx)].label)) {
            for (size_t i = 0; i < kShellFurDebugViews.size(); ++i) {
                const bool isSel = (static_cast<int>(i) == currentDebugIdx);
                if (ImGui::Selectable(kShellFurDebugViews[i].label, isSel)) {
                    setShellFurDebugView(kShellFurDebugViews[i].key);
                }
                if (isSel) { ImGui::SetItemDefaultFocus(); }
            }
            ImGui::EndCombo();
        }

        if (graphExecutor_ != nullptr && graphExecutor_->subsystemHost() != nullptr) {
            if (const auto* furSub = graphExecutor_->subsystemHost()->get<render::ShellFurSubsystem>();
                furSub != nullptr && furSub->snapshot().valid()) {
                const auto& snap = furSub->snapshot();
                ImGui::TextDisabled(
                    "GPU Snapshot: %u -> %u tris | %u meshlets | %u fin clusters | %zu maps",
                    snap.sourceTriangleCount,
                    snap.proxyTriangleCount,
                    snap.clusterCount,
                    snap.finClusterCount,
                    snap.textures.size());
                const auto& od = (fur.renderMode == scene::ShellFurRenderMode::ForwardAlphaBlend)
                    ? furSub->lastBlendOverdrawStats()
                    : furSub->lastDeferredOverdrawStats();
                if (od.valid && currentDebug == "overdraw") {
                    const float covPct = od.totalPixels > 0u
                        ? (100.0f * float(od.coveredPixels) / float(od.totalPixels))
                        : 0.0f;
                    ImGui::TextDisabled(
                        "Overdraw: cov %.1f%% | avg %.2fx | P50 %u | P95 %u | P99 %u | max %u",
                        covPct,
                        od.averageOverdraw,
                        od.p50Overdraw,
                        od.p95Overdraw,
                        od.p99Overdraw,
                        od.maxOverdraw);
                }
            }
        }
        ImGui::Separator();
    } else {
        ImGui::TextDisabled("Current RenderGraph has no Shell-Fur pass. Load a Shell-Fur sample graph to preview.");
        ImGui::Separator();
    }

    bool edited = false;

    // Basic Identity & Target Binding
    edited |= inputStdString("Name", fur.name);
    edited |= ImGui::Checkbox("Visible", &fur.visible);

    const std::string currentNodeLabel = formatRenderNodeLabel(scene_, fur.attachedRenderNode);
    if (ImGui::BeginCombo("Attached Mesh", currentNodeLabel.c_str())) {
        for (int32_t i = 0; i < static_cast<int32_t>(scene_.renderNodes().size()); ++i) {
            const std::string itemLabel = formatRenderNodeLabel(scene_, i);
            const bool isSel = (i == fur.attachedRenderNode);
            if (ImGui::Selectable(itemLabel.c_str(), isSel)) {
                fur.attachedRenderNode = i;
                edited = true;
            }
            if (isSel) { ImGui::SetItemDefaultFocus(); }
        }
        ImGui::EndCombo();
    }

    static constexpr const char* kRenderModeLabels[] = {
        "Deferred Stochastic (Early-Z)",
        "Hardware Alpha-Blend (Inner->Outer)",
    };
    int renderModeIdx = (fur.renderMode == scene::ShellFurRenderMode::ForwardAlphaBlend) ? 1 : 0;
    if (ImGui::Combo("Render Mode", &renderModeIdx, kRenderModeLabels, 2)) {
        fur.renderMode = (renderModeIdx == 1)
            ? scene::ShellFurRenderMode::ForwardAlphaBlend
            : scene::ShellFurRenderMode::DeferredStochastic;
        edited = true;
    }

    static constexpr const char* kShadingModelLabels[] = {
        "Kajiya-Kay + Fuzz",
        "RTXCR Far-Field BCSDF",
    };
    int shadingModelIdx = (fur.shadingModel == scene::ShellFurShadingModel::RTXCRFarField) ? 1 : 0;
    if (ImGui::Combo("Shading Model", &shadingModelIdx, kShadingModelLabels, 2)) {
        fur.shadingModel = (shadingModelIdx == 1)
            ? scene::ShellFurShadingModel::RTXCRFarField
            : scene::ShellFurShadingModel::KajiyaKayFuzz;
        edited = true;
    }

    // 1. Shells & Grooming
    if (ImGui::CollapsingHeader("Shells & Grooming", ImGuiTreeNodeFlags_DefaultOpen)) {
        int shellCount = static_cast<int>(fur.shellCount);
        if (ImGui::SliderInt("Shell Count", &shellCount, 1, static_cast<int>(render::kShellFurMaxShellCount))) {
            fur.shellCount = static_cast<uint32_t>(std::clamp(shellCount, 1, static_cast<int>(render::kShellFurMaxShellCount)));
            edited = true;
        }
        edited |= ImGui::SliderFloat("Fur Length (m)", &fur.furLength, 0.002f, 0.25f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Shell Distribution Power", &fur.shellDistributionPower, 0.25f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Strand Density", &fur.strandDensity, 16.0f, 3000.0f, "%.1f", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Strand Radius", &fur.strandRadius, 0.05f, 0.95f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Taper Power", &fur.taperPower, 0.20f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Clump Scale", &fur.clumpScale, 1.0f, 512.0f, "%.1f", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Clump Strength", &fur.clumpStrength, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Curl Amplitude", &fur.curlAmplitude, 0.0f, 0.05f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Curl Frequency", &fur.curlFrequency, 0.0f, 32.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::DragFloat3("Comb Direction", &fur.combDirection.x, 0.02f, -1.0f, 1.0f, "%.2f");
        edited |= ImGui::SliderFloat("Comb Strength", &fur.combStrength, 0.0f, 2.5f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Micro-Parallax Steps", &fur.microParallaxSteps, 0.0f, 4.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
    }

    // 2. Bindless Control Maps
    if (ImGui::CollapsingHeader("Bindless Control Maps", ImGuiTreeNodeFlags_DefaultOpen)) {
        auto drawTextureSlot = [&](const char* slotId, const char* label, const char* hint, std::filesystem::path& texPath) {
            ImGui::PushID(slotId);
            ImGui::TextUnformatted(label);
            ImGui::SameLine();
            ImGui::TextDisabled("(%s)", hint);

            std::string pathStr = displayInspectorTexturePath(scene_, texPath);
            const float buttonClusterWidth = 132.0f * mainScale_;
            ImGui::SetNextItemWidth(std::max(120.0f, ImGui::GetContentRegionAvail().x - buttonClusterWidth));
            if (inputStdString("##Path", pathStr, 512, ImGuiInputTextFlags_EnterReturnsTrue)) {
                const std::filesystem::path resolved = pathStr.empty()
                    ? std::filesystem::path{}
                    : resolveInspectorTexturePath(scene_, io::pathFromUtf8(pathStr));
                if (resolved.empty() || furTexturePathExists(scene_, resolved)) {
                    texPath = resolved;
                    edited = true;
                } else {
                    sceneStatus_ = "Shell-Fur texture not found: " + io::pathUtf8(resolved);
                }
            }
            ImGui::SameLine();
            if (ImGui::Button("Browse...")) {
                const std::filesystem::path picked = browseShellFurTextureFile(texPath);
                if (!picked.empty()) {
                    texPath = resolveInspectorTexturePath(scene_, picked);
                    edited = true;
                }
            }
            ImGui::SameLine();
            ImGui::BeginDisabled(texPath.empty());
            if (ImGui::Button("Clear")) {
                texPath.clear();
                edited = true;
            }
            ImGui::EndDisabled();

            if (!texPath.empty() && !furTexturePathExists(scene_, texPath)) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.45f, 0.35f, 1.0f));
                ImGui::TextWrapped("Missing file: %s", io::pathUtf8(texPath).c_str());
                ImGui::PopStyleColor();
            }
            ImGui::PopID();
        };

        drawTextureSlot("LenDensMap", "Length / Density Map", "RGBA Linear: Len/Dens/Curl/Mask", fur.lengthDensityMap);
        drawTextureSlot("CombFlowMap", "Comb / Flow Map", "RGBA Linear: TangentXY/Str/Grav", fur.combFlowMap);
        drawTextureSlot("ColorTintMap", "Root / Tip Color Map", "RGBA sRGB: Tint/Mask", fur.colorTintMap);
        edited |= ImGui::SliderFloat("Color Map Strength", &fur.colorMapStrength, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    }

    // 3. Color & Shading
    if (ImGui::CollapsingHeader("Color & Shading")) {
        edited |= ImGui::ColorEdit3("Root Color", &fur.rootColor.x, ImGuiColorEditFlags_Float);
        edited |= ImGui::ColorEdit3("Tip Color", &fur.tipColor.x, ImGuiColorEditFlags_Float);
        edited |= ImGui::SliderFloat("Color Curve", &fur.colorCurve, 0.10f, 4.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Color Variation", &fur.colorVariation, 0.0f, 0.8f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Roughness", &fur.roughness, 0.06f, 0.95f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Azimuthal Roughness", &fur.azimuthalRoughness, 0.08f, 0.95f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Root AO", &fur.aoRoot, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("AO Power", &fur.aoPower, 0.2f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Self-Shadow Density", &fur.selfShadowDensity, 0.0f, 8.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Backscatter Strength", &fur.backscatterStrength, 0.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::Separator();
        edited |= ImGui::SliderFloat("Guard Hair Strength", &fur.guardHairStrength, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Guard Hair Freq Ratio", &fur.guardHairDensityRatio, 0.15f, 0.85f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Guard Hair Tip Boost", &fur.guardHairTipBoost, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("UV Derivative AA Filter", &fur.uvFilterStrength, 0.0f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    }

    // 4. Wind & Inertial Lag Physics
    if (ImGui::CollapsingHeader("Wind & Inertial Physics")) {
        edited |= ImGui::DragFloat3("Gravity", &fur.gravity.x, 0.002f, -0.5f, 0.5f, "%.4f");
        edited |= ImGui::DragFloat3("Wind Direction", &fur.windDirection.x, 0.02f, -1.0f, 1.0f, "%.2f");
        edited |= ImGui::SliderFloat("Wind Strength (m)", &fur.windStrength, 0.0f, 0.12f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Wind Frequency (Hz)", &fur.windFrequency, 0.0f, 10.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Wind Turbulence", &fur.windTurbulence, 0.0f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Spring Stiffness", &fur.stiffness, 1.0f, 200.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Spring Damping", &fur.damping, 0.0f, 50.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Inertia Scale", &fur.inertiaScale, 0.0f, 5.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Max Displacement (xLen)", &fur.maxDisplacement, 0.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    }

    // 5. Silhouette Fins, Adaptive LOD & Proxy Meshlet Culling
    if (ImGui::CollapsingHeader("Fins, Adaptive LOD & Proxy Meshlet", ImGuiTreeNodeFlags_DefaultOpen)) {
        edited |= ImGui::Checkbox("Enable Silhouette Fins", &fur.enableFins);
        ImGui::BeginDisabled(!fur.enableFins);
        edited |= ImGui::SliderFloat("Fin Grazing Threshold", &fur.finGrazingThreshold, 0.05f, 0.95f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("Fin Opacity", &fur.finOpacity, 0.0f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();

        ImGui::Separator();
        edited |= ImGui::SliderFloat("LOD Full Quality (px)", &fur.lodFullScreenPixels, 2.0f, 128.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        edited |= ImGui::SliderFloat("LOD Cull Threshold (px)", &fur.lodCullScreenPixels, 0.0f, 16.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);

        ImGui::Separator();
        edited |= ImGui::Checkbox("Enable Proxy Meshlet Simplification", &fur.enableProxySimplification);
        ImGui::BeginDisabled(!fur.enableProxySimplification);
        int targetTris = static_cast<int>(fur.proxyTargetTriangles);
        if (ImGui::SliderInt("Proxy Target Triangles", &targetTris, 256, 200000)) {
            fur.proxyTargetTriangles = static_cast<uint32_t>(std::clamp(targetTris, 64, 500000));
            edited = true;
        }
        edited |= ImGui::SliderFloat("Proxy Max Error", &fur.proxyMaxError, 0.0005f, 0.20f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();

        // Pass-level GPU culling toggles synced in real time
        for (const auto& node : renderGraph_.nodes()) {
            if (!isShellFurGeometryPassType(node.type)) { continue; }
            ImGui::Separator();
            ImGui::TextDisabled("Live Pass Culling (%s)", node.name.c_str());
            bool adaptiveLod = effectiveBoolProperty(node, "enableAdaptiveLod", true);
            if (ImGui::Checkbox("Screen-Space Adaptive Shell LOD", &adaptiveLod)) {
                setShellFurPassProperty("enableAdaptiveLod", adaptiveLod);
            }
            bool ncCull = effectiveBoolProperty(node, "enableNormalConeCull", true);
            if (ImGui::Checkbox("Cluster Normal-Cone Backface Cull", &ncCull)) {
                setShellFurPassProperty("enableNormalConeCull", ncCull);
            }
            bool hzbCull = effectiveBoolProperty(node, "enableHzbCull", true);
            if (ImGui::Checkbox("Current-Frame HZB Occlusion Cull", &hzbCull)) {
                setShellFurPassProperty("enableHzbCull", hzbCull);
            }
            bool indirectPreCull = effectiveBoolProperty(node, "useIndirectPreCull", true);
            if (ImGui::Checkbox("Compute Pre-Cull + Indirect Draw", &indirectPreCull)) {
                setShellFurPassProperty("useIndirectPreCull", indirectPreCull);
            }
            break;
        }

        // Live ShellFurBlendPass Hybrid Core+Tip & SS-FurBounce controls
        for (const auto& node : renderGraph_.nodes()) {
            if (!isShellFurBlendPassType(node.type)) { continue; }
            ImGui::Separator();
            ImGui::TextDisabled("Live Blend & SS-FurBounce (%s)", node.name.c_str());
            bool hybridCore = effectiveBoolProperty(node, "hybridCoreBlend", true);
            if (ImGui::Checkbox("Hybrid Deferred-Core + Alpha-Tip", &hybridCore)) {
                setShellFurPassProperty("hybridCoreBlend", hybridCore);
            }
            ImGui::BeginDisabled(!hybridCore);
            float splitFrac = effectiveFloatProperty(node, "hybridCoreSplitFraction", 0.62f);
            if (ImGui::SliderFloat("Core Shell Fraction", &splitFrac, 0.15f, 0.85f, "%.2f", ImGuiSliderFlags_AlwaysClamp)) {
                setShellFurPassProperty("hybridCoreSplitFraction", splitFrac);
            }
            float covThresh = effectiveFloatProperty(node, "hybridCoreCoverageThreshold", 0.42f);
            if (ImGui::SliderFloat("Core Coverage Threshold", &covThresh, 0.15f, 0.90f, "%.2f", ImGuiSliderFlags_AlwaysClamp)) {
                setShellFurPassProperty("hybridCoreCoverageThreshold", covThresh);
            }
            ImGui::EndDisabled();

            bool ssBounce = effectiveBoolProperty(node, "ssBounceEnabled", true);
            if (ImGui::Checkbox("SS-FurBounce (Color Bounce + Contact AO)", &ssBounce)) {
                setShellFurPassProperty("ssBounceEnabled", ssBounce);
            }
            ImGui::BeginDisabled(!ssBounce);
            float bounceStr = effectiveFloatProperty(node, "ssBounceStrength", 1.0f);
            if (ImGui::SliderFloat("SS Bounce Strength", &bounceStr, 0.0f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp)) {
                setShellFurPassProperty("ssBounceStrength", bounceStr);
            }
            float contactAo = effectiveFloatProperty(node, "ssContactAoStrength", 0.45f);
            if (ImGui::SliderFloat("SS Contact AO Strength", &contactAo, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp)) {
                setShellFurPassProperty("ssContactAoStrength", contactAo);
            }
            float bounceRad = effectiveFloatProperty(node, "ssBounceRadius", 0.45f);
            if (ImGui::SliderFloat("SS Bounce World Radius (m)", &bounceRad, 0.05f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp)) {
                setShellFurPassProperty("ssBounceRadius", bounceRad);
            }
            ImGui::EndDisabled();
            break;
        }
    }

    bool removed = false;
    if (removeRequested) {
        if (scene_.removeShellFurInstance(fur.id)) {
            if (sceneSelection_.shellFurId == fur.id) {
                sceneSelection_ = {};
            }
            sceneNonTransformDirty_ = true;
            updateSceneDirtyState();
            notifyShellFurChanged();
            sceneStatus_ = "Removed Shell Fur '" + title + "'";
            removed = true;
        }
    } else if (edited) {
        if (scene_.setShellFurInstance(fur)) {
            sceneNonTransformDirty_ = true;
            updateSceneDirtyState();
            notifyShellFurChanged();
        } else {
            sceneStatus_ = "Invalid Shell Fur parameter edit rejected.";
        }
    }

    ImGui::PopID();
    ImGui::PopID();
    return removed;
}

bool EditorApplication::runShellFurInspectorSmokeTest()
{
    const auto expect = [](bool condition, const char* message) {
        if (!condition) {
            spdlog::error("[Smoke ShellFur Inspector] {}", message);
        }
        return condition;
    };

    // 1. Load shell-fur-compare-lookdev graph and an isolated temp copy of OpenPbrDefault so saving never touches repo assets.
    const std::filesystem::path tempRoot =
        std::filesystem::temp_directory_path() / "metallic_shell_fur_inspector_smoke";
    std::error_code ec;
    std::filesystem::remove_all(tempRoot, ec);
    std::filesystem::create_directories(tempRoot, ec);
    if (!expect(!ec, "Create isolated temp directory for Shell-Fur inspector smoke test")) {
        return false;
    }

    const std::filesystem::path srcDir = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/LookDev/OpenPbrDefault";
    const std::filesystem::path gltfDst = tempRoot / "OpenPbrDefault.gltf";
    std::filesystem::copy_file(srcDir / "OpenPbrDefault.gltf", gltfDst, std::filesystem::copy_options::overwrite_existing, ec);
    if (!ec) {
        std::filesystem::copy_file(srcDir / "Shaderball.bin", tempRoot / "Shaderball.bin",
            std::filesystem::copy_options::overwrite_existing, ec);
    }
    if (!expect(!ec, "Copy OpenPbrDefault.gltf/.bin into isolated temp directory")) {
        return false;
    }

    // Generate tiny 16x16 PNG control maps (using an existing valid PNG or simple raw copy) — let's write minimal valid PPM/BMP!
    // stbi_load natively supports 24-bit/32-bit uncompressed BMP with zero external encoder dependencies.
    auto writeSolidBmp = [&](const std::filesystem::path& path, uint8_t r, uint8_t g, uint8_t b) -> bool {
        constexpr uint32_t w = 8, h = 8;
        const uint32_t pixelBytes = w * h * 4u;
        const uint32_t fileSize = 54u + pixelBytes;
        std::vector<uint8_t> bmp(fileSize, 0u);
        bmp[0] = 'B'; bmp[1] = 'M';
        std::memcpy(bmp.data() + 2, &fileSize, 4);
        const uint32_t dataOffset = 54u;
        std::memcpy(bmp.data() + 10, &dataOffset, 4);
        const uint32_t headerSize = 40u;
        std::memcpy(bmp.data() + 14, &headerSize, 4);
        std::memcpy(bmp.data() + 18, &w, 4);
        std::memcpy(bmp.data() + 22, &h, 4);
        const uint16_t planes = 1u, bpp = 32u;
        std::memcpy(bmp.data() + 26, &planes, 2);
        std::memcpy(bmp.data() + 28, &bpp, 2);
        std::memcpy(bmp.data() + 34, &pixelBytes, 4);
        for (uint32_t i = 0; i < w * h; ++i) {
            bmp[54u + i * 4u + 0u] = b;
            bmp[54u + i * 4u + 1u] = g;
            bmp[54u + i * 4u + 2u] = r;
            bmp[54u + i * 4u + 3u] = 255u;
        }
        std::FILE* fp = std::fopen(path.string().c_str(), "wb");
        if (fp == nullptr) { return false; }
        const bool ok = std::fwrite(bmp.data(), 1, bmp.size(), fp) == bmp.size();
        std::fclose(fp);
        return ok;
    };
    const std::filesystem::path lenMap = tempRoot / "fur_length_density.bmp";
    const std::filesystem::path combMap = tempRoot / "fur_comb_flow.bmp";
    const std::filesystem::path tintMap = tempRoot / "fur_color_tint.bmp";
    if (!expect(writeSolidBmp(lenMap, 220, 190, 128) &&
                writeSolidBmp(combMap, 192, 128, 220) &&
                writeSolidBmp(tintMap, 210, 150, 90),
                "Write synthetic BMP fur control maps")) {
        return false;
    }

    loadBuiltInSample("shell-fur-compare-lookdev");
    if (!expect(hasShellFurRenderPasses(), "Load shell-fur-compare-lookdev sample graph")) {
        return false;
    }
    auto isolatedDoc = std::make_unique<scene::SceneDocument>();
    if (!expect(isolatedDoc->load(gltfDst), "Load isolated OpenPbrDefault.gltf scene")) {
        return false;
    }
    commitLoadedScene(std::move(isolatedDoc));
    if (!expect(scene_.valid(), "Committed isolated SceneDocument is valid")) {
        return false;
    }
    if (!renderFrame() || !expect(viewportPreviewValid_, "Initial Shell-Fur viewport renders cleanly")) {
        return false;
    }

    // 2. Add a ShellFurInstance via Editor API (mimicking clicking "Add Shell Fur" in Scene Browser / Inspector).
    const uint32_t furId = addShellFurInstance(scene::kInvalidSceneIndex);
    if (!expect(furId != 0u && selectedShellFur() != nullptr, "Add and select primary ShellFurInstance")) {
        return false;
    }
    if (!expect(scene_.dirty(), "Adding ShellFurInstance marks SceneDocument dirty") ||
        !expect(!shellFurPassesUseSceneOverride(), "Adding ShellFurInstance switches passes to SceneDocument-driven mode")) {
        return false;
    }

    // 3. Render real ImGui frames exercising Scene Browser (Graph + List) and Shell-Fur Inspector panel.
    auto drawUiFrame = [&]() {
        auto& io = ImGui::GetIO();
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        drawScenePanel();
        drawInspectorPanel();
        drawRuntimeSettingsPanel();
        ImGui::EndFrame();
    };
    drawUiFrame();

    // 4. Apply full parameter edits covering Shells/FurLength, Bindless Maps, Wind/Spring Physics, and Proxy LOD.
    scene::ShellFurInstance edited = *selectedShellFur();
    edited.name = "HeroEditorCoat";
    edited.shellCount = 28u;
    edited.furLength = 0.055f;
    edited.strandDensity = 210.0f;
    edited.combStrength = 0.62f;
    edited.lengthDensityMap = resolveInspectorTexturePath(scene_, lenMap);
    edited.combFlowMap = resolveInspectorTexturePath(scene_, combMap);
    edited.colorTintMap = resolveInspectorTexturePath(scene_, tintMap);
    edited.colorMapStrength = 0.85f;
    edited.windStrength = 0.022f;
    edited.windFrequency = 2.6f;
    edited.windTurbulence = 0.80f;
    edited.stiffness = 34.0f;
    edited.damping = 7.2f;
    edited.inertiaScale = 1.35f;
    edited.enableFins = true;
    edited.finGrazingThreshold = 0.46f;
    edited.enableProxySimplification = true;
    edited.proxyTargetTriangles = 12000u;
    edited.proxyMaxError = 0.018f;
    edited.guardHairStrength = 0.65f;
    edited.guardHairDensityRatio = 0.40f;
    edited.guardHairTipBoost = 0.42f;
    edited.uvFilterStrength = 1.0f;

    if (!expect(scene_.setShellFurInstance(edited), "Apply full ShellFurInstance edit to SceneDocument")) {
        return false;
    }
    sceneNonTransformDirty_ = true;
    updateSceneDirtyState();
    notifyShellFurChanged();

    // 5. Real-time Debug View switching (including Overdraw) + Live SS-FurBounce / Hybrid Blend pass property sync.
    if (!expect(setShellFurPassProperty("useIndirectPreCull", true), "Toggle useIndirectPreCull live") ||
        !expect(setShellFurPassProperty("hybridCoreBlend", true), "Toggle hybridCoreBlend live") ||
        !expect(setShellFurPassProperty("ssBounceEnabled", true), "Enable ssBounceEnabled live") ||
        !expect(setShellFurPassProperty("ssBounceStrength", 1.25f), "Tune ssBounceStrength live") ||
        !expect(setShellFurPassProperty("ssContactAoStrength", 0.50f), "Tune ssContactAoStrength live") ||
        !expect(setShellFurPassProperty("ssBounceRadius", 0.50f), "Tune ssBounceRadius live")) {
        return false;
    }
    for (const char* viewKey : {"lodHeatmap", "finsOnly", "hairTangent", "overdraw", "shaded"}) {
        setShellFurDebugView(viewKey);
        if (!expect(activeShellFurDebugView() == viewKey, "Debug View switched live on Shell-Fur passes")) {
            return false;
        }
        drawUiFrame();
        if (!renderFrame() || !expect(viewportPreviewValid_, "Viewport rendered cleanly after Debug View switch")) {
            return false;
        }
    }
    if (!expect(setShellFurPassProperty("ssBounceEnabled", false), "Disable ssBounceEnabled live") ||
        !renderFrame() || !expect(viewportPreviewValid_, "Viewport rendered cleanly with SS-FurBounce disabled") ||
        !expect(setShellFurPassProperty("ssBounceEnabled", true), "Re-enable ssBounceEnabled live") ||
        !renderFrame() || !expect(viewportPreviewValid_, "Viewport rendered cleanly with SS-FurBounce re-enabled")) {
        return false;
    }

    // 6. Verify GPU ShellFurSubsystem snapshot reflects Proxy simplification & all 3 Bindless control maps.
    if (graphExecutor_ != nullptr && graphExecutor_->subsystemHost() != nullptr) {
        const auto* furSub = graphExecutor_->subsystemHost()->get<render::ShellFurSubsystem>();
        if (!expect(furSub != nullptr && furSub->snapshot().valid(), "ShellFurSubsystem snapshot is valid on GPU")) {
            return false;
        }
        const auto& snap = furSub->snapshot();
        if (!expect(snap.proxyTriangleCount <= 14000u && snap.proxyTriangleCount < snap.sourceTriangleCount / 4u,
                    "GPU snapshot reflects 12K Proxy simplification")) {
            return false;
        }
        if (!expect(snap.textures.size() == 3u, "GPU snapshot uploaded all 3 Bindless control maps")) {
            return false;
        }
    }

    // 7. Save back to SceneDocument and verify clean round-trip on reload.
    saveScene();
    if (!expect(!scene_.dirty(), "saveScene clears SceneDocument dirty state")) {
        return false;
    }
    const std::filesystem::path savedDocPath = scene_.documentPath();
    if (!expect(!savedDocPath.empty() && std::filesystem::exists(savedDocPath, ec),
                "Saved .metallic_scene.json sidecar exists on disk")) {
        return false;
    }

    scene::SceneDocument reloaded;
    if (!expect(reloaded.load(savedDocPath), "Reload saved SceneDocument from disk")) {
        return false;
    }
    if (!expect(reloaded.shellFurInstances().size() == 1u, "Reloaded SceneDocument contains 1 ShellFurInstance")) {
        return false;
    }
    const auto& rt = reloaded.shellFurInstances().front();
    const bool roundTripOk =
        rt.id == edited.id &&
        rt.name == "HeroEditorCoat" &&
        rt.shellCount == 28u &&
        std::abs(rt.furLength - 0.055f) < 1e-4f &&
        std::abs(rt.strandDensity - 210.0f) < 1e-2f &&
        std::abs(rt.colorMapStrength - 0.85f) < 1e-4f &&
        !rt.lengthDensityMap.empty() &&
        !rt.combFlowMap.empty() &&
        !rt.colorTintMap.empty() &&
        std::abs(rt.windStrength - 0.022f) < 1e-4f &&
        std::abs(rt.stiffness - 34.0f) < 1e-2f &&
        rt.enableProxySimplification == true &&
        rt.proxyTargetTriangles == 12000u &&
        std::abs(rt.proxyMaxError - 0.018f) < 1e-4f &&
        std::abs(rt.guardHairStrength - 0.65f) < 1e-4f &&
        std::abs(rt.guardHairDensityRatio - 0.40f) < 1e-4f &&
        std::abs(rt.guardHairTipBoost - 0.42f) < 1e-4f &&
        std::abs(rt.uvFilterStrength - 1.0f) < 1e-4f;
    if (!expect(roundTripOk, "Reloaded ShellFurInstance matches all saved Inspector edits")) {
        return false;
    }

    // 8. Exercise add + remove lifecycle cleanly.
    const uint32_t secondId = addShellFurInstance(scene::kInvalidSceneIndex);
    if (!expect(secondId != 0u && secondId != furId && scene_.shellFurInstances().size() == 2u,
                "Add second ShellFurInstance")) {
        return false;
    }
    if (!expect(scene_.removeShellFurInstance(secondId) && scene_.shellFurInstances().size() == 1u,
                "Remove second ShellFurInstance")) {
        return false;
    }
    sceneSelection_ = {};
    drawUiFrame();

    std::filesystem::remove_all(tempRoot, ec);
    spdlog::info(
        "[Smoke ShellFur Inspector] passed: edited+saved '{}' (shells={}, len={:.3f}m, proxy={} tris, 3 Bindless maps, 4 live DebugViews)",
        rt.name, rt.shellCount, rt.furLength, rt.proxyTargetTriangles);
    return true;
}

} // namespace metallic
