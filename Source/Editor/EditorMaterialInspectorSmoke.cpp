#include "Editor/EditorApplicationInternal.h"
#include "Runtime/Render/Core/ShaderRegistry.h"

#include "imgui.h"
#include "imgui_internal.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <fstream>

namespace metallic {

bool EditorApplication::runMaterialInspectorSmokeTest()
{
    const auto expect = [](bool condition, const char* message) {
        if (!condition) {
            spdlog::error("[Smoke Material Inspector] {}", message);
        }
        return condition;
    };
    std::error_code pathError;
    const bool isolatedScene = std::filesystem::equivalent(
        scene_.sourcePath().parent_path(), std::filesystem::current_path() / "scene", pathError);
    if (!expect(isolatedScene && !pathError, "Use the CTest runner's isolated scene directory for save testing")) {
        return false;
    }
    if (!expect(scene_.valid() && scene_.materials().size() >= 2, "Scene contains both editable fixture materials") ||
        !renderFrame() || !expect(viewportPreviewValid_, "Comparison viewport renders before editing")) {
        return false;
    }

    // The initial docking layout changes the viewport after the first frame.
    // Let the normal resize debounce finish before measuring material edits.
    for (uint32_t i = 0; i < editor_app_detail::kViewportResizeSettleFrames + 3; ++i) {
        if (!renderFrame()) { return false; }
    }
    if (!expect(viewportTextureWidth_ == pendingViewportPreviewWidth_ &&
            viewportTextureHeight_ == pendingViewportPreviewHeight_, "Viewport settled before editing")) { return false; }

    // Count only warmed interactive frames. Even a shader-cache hit can hide
    // an expensive repeat of pass compilation, so check both layers.
    const auto pipelineStats = render::ShaderRegistry::instance().nativePipelineCacheStats(*device_);
    if (!expect(bool(pipelineStats), "Read initial native pipeline statistics")) { return false; }
    const auto renderEdit = [&]() {
        const auto& stats = graphExecutor_->executionStats();
        const auto graph = stats.graphGeneration;
        const auto execution = stats.executionId;
        if (!renderFrame()) { return false; }
        const auto& next = graphExecutor_->executionStats();
        if (!expect(next.graphGeneration == graph && next.executionId != execution,
                "Parameter edit renders a new frame on the existing graph")) { return false; }
        if (!expect(next.drainReasonMask == 0, "LookDev parameter edit must not drain prior GPU submissions")) { return false; }
        for (const auto& phase : next.preparation) {
            for (const auto& work : phase.cpuWork) {
                if (work.name == "recompiledPasses") {
                    return expect(work.value == 0, "Parameter edit recompiled a render pass");
                }
            }
        }
        return expect(false, "Parameter edit did not refresh scene bindings");
    };
    spdlog::info("[Smoke Material Inspector] Begin parameter edits");
    constexpr int32_t kMaterialIndex = 0;
    const auto resolvesMaterial = [&] {
        const auto indices = selectedMaterialIndices();
        return std::find(indices.begin(), indices.end(), kMaterialIndex) != indices.end();
    };
    sceneSelection_ = SceneSelection{
        .type = SceneSelectionType::Node,
        .object = scene_.objectForNode(0).entity(),
        .sceneLifetimeRevision = scene_.sceneGraph().lifetimeRevision(),
        .index = 0,
        .nodeIndex = 0,
    };
    if (!expect(resolvesMaterial(), "Selecting the shaderball node exposes its material")) {
        return false;
    }
    sceneSelection_ = SceneSelection{.type = SceneSelectionType::Mesh, .index = 0, .meshIndex = 0};
    if (!expect(resolvesMaterial(), "Mesh selection exposes its material")) {
        return false;
    }
    sceneSelection_ = SceneSelection{.type = SceneSelectionType::RenderPrimitive, .index = 0, .primitiveIndex = 0};
    if (!expect(resolvesMaterial(), "Primitive selection exposes its material")) {
        return false;
    }
    sceneSelection_ = SceneSelection{
        .type = SceneSelectionType::Material,
        .sceneLifetimeRevision = scene_.sceneGraph().lifetimeRevision(),
        .index = kMaterialIndex,
    };
    if (!expect(resolvesMaterial(), "Direct material selection exposes its controls")) {
        return false;
    }
    resetTransformHistory();
    const auto before = scene_.materials()[kMaterialIndex];
    const uint64_t historyRevision = historyResources_.invalidationRevision();
    const uint64_t geometryRevision = scene_.geometryTransformRevision();
    const uint64_t resourceIdentity = scene_.resourceIdentity();
    const uint64_t sceneLifetime = scene_.sceneGraph().lifetimeRevision();
    ImRect roughnessRect;
    bool locatedRoughness = false;
    bool locateColorButton = false;
    ImRect colorButtonRect;

    // Use ImGui's existing navigation geometry to find the real control. This
    // avoids depending on font size, the user's saved docking layout, or a
    // production-only test hook. Mouse events stay inside this ImGui context.
    bool inspectFeatures = false;
    std::string featureText;
    bool inspectDecals = false;
    const char* decalButton = nullptr;
    ImRect decalButtonRect;
    const auto inspectorFrame = [&](ImVec2 mouse, bool mouseDown, int32_t locateMaterial = -1,
                                   bool bothMaterials = false, bool ctrl = false, const char* input = nullptr) {
        auto& io = ImGui::GetIO();
        io.AddMousePosEvent(mouse.x, mouse.y);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, mouseDown);
        io.AddKeyEvent(ImGuiMod_Ctrl, ctrl);
        if (input != nullptr) { io.AddInputCharactersUTF8(input); }
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        const auto* viewport = ImGui::GetMainViewport();
        ImGui::SetNextWindowViewport(viewport->ID);
        ImGui::SetNextWindowPos(ImVec2(viewport->WorkPos.x + 20.0f, viewport->WorkPos.y + 20.0f));
        ImGui::SetNextWindowSize(ImVec2(700.0f, 650.0f));
        ImGui::Begin("Material inspector interaction test", nullptr,
            ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoMove);
        auto* window = ImGui::GetCurrentWindow();
        if (locateMaterial >= 0) {
            ImGui::PushID("MaterialInspector");
            ImGui::PushID(locateMaterial);
            if (locateColorButton) { ImGui::PushID("Base color"); }
            const ImGuiID id = ImGui::GetID(locateColorButton ? "##ColorButton" : "Roughness");
            if (locateColorButton) { ImGui::PopID(); }
            ImGui::PopID();
            ImGui::PopID();
            ImGui::FocusWindow(window);
            ImGui::SetNavID(id, ImGuiNavLayer_Main, ImGui::GetCurrentFocusScope(), ImRect());
        }
        if (inspectFeatures) {
            ImGui::PushID("MaterialInspector");
            ImGui::PushID(kMaterialIndex);
            ImGui::GetStateStorage()->SetInt(ImGui::GetID("Feature diagnostics"), 1);
            ImGui::PopID(); ImGui::PopID();
            ImGui::LogToBuffer();
        }
        if (inspectDecals) {
            if (decalButton) {
                ImGui::PushID("SceneDecals");
                if (!scene_.decals().empty()) {
                    ImGui::PushID(static_cast<int>(scene_.decals().back().id));
                    ImGui::GetStateStorage()->SetInt(ImGui::GetID("Projector"), 1);
                    ImGui::PushID("Projector");
                }
                const ImGuiID id = ImGui::GetID(decalButton);
                if (!scene_.decals().empty()) { ImGui::PopID(); ImGui::PopID(); }
                ImGui::PopID();
                ImGui::FocusWindow(window);
                ImGui::SetNavID(id, ImGuiNavLayer_Main, ImGui::GetCurrentFocusScope(), ImRect());
            }
            drawDecalControls();
            if (decalButton && GImGui->NavIdIsAlive) {
                decalButtonRect = ImGui::WindowRectRelToAbs(window, window->NavRectRel[ImGuiNavLayer_Main]);
            }
        } else {
            drawSelectedMaterialInspector();
        }
        if (inspectFeatures) {
            featureText = GImGui->LogBuffer.c_str();
            ImGui::LogFinish();
        }
        if (bothMaterials) { drawMaterialInspector(1); }
        if (locateMaterial >= 0 && GImGui->NavIdIsAlive) {
            const auto rect = ImGui::WindowRectRelToAbs(window, window->NavRectRel[ImGuiNavLayer_Main]);
            if (locateColorButton) {
                colorButtonRect = rect;
            } else {
                roughnessRect = rect;
                locatedRoughness = roughnessRect.GetWidth() > 0.0f && roughnessRect.GetHeight() > 0.0f;
            }
        }
        ImGui::End();
        ImGui::Render();
        ImGui::UpdatePlatformWindows();
    };

    inspectorFrame(ImVec2(-100.0f, -100.0f), false);
    inspectorFrame(ImVec2(-100.0f, -100.0f), false, kMaterialIndex);
    if (!expect(locatedRoughness, "Material selection exposes the Roughness control")) {
        return false;
    }
    const ImVec2 start = roughnessRect.GetCenter();
    // A pair of drag frames verifies continuous input forms one undo command.
    inspectorFrame(start, false);
    inspectorFrame(start, true);
    inspectorFrame(ImVec2(start.x + 30.0f, start.y), true);
    inspectorFrame(ImVec2(start.x + 60.0f, start.y), true);
    inspectorFrame(ImVec2(start.x + 60.0f, start.y), false);
    const auto edited = scene_.materials()[kMaterialIndex];
    if (!expect(std::abs(edited.roughnessFactor - before.roughnessFactor) > 0.0001f,
            "Dragging Roughness changes the authored material") ||
        !expect(!inspectorPropertyEditing_ && transformCommands_.size() == 1 && transformCommandCursor_ == 1,
            "One completed drag creates one undo command") ||
        !expect(scene_.dirty(), "A material edit marks the scene dirty") ||
        !expect(historyResources_.invalidationRevision() > historyRevision,
            "Material edits invalidate temporal accumulation") ||
        !expect(scene_.resourceIdentity() == resourceIdentity &&
                scene_.geometryTransformRevision() == geometryRevision &&
                scene_.sceneGraph().lifetimeRevision() == sceneLifetime,
            "A shading edit preserves scene and geometry identity")) {
        return false;
    }
    if (!renderEdit() || !expect(viewportPreviewValid_, "Both comparison paths render after editing")) {
        return false;
    }

    undoTransform();
    if (!expect(scene_.materials()[kMaterialIndex].roughnessFactor == before.roughnessFactor &&
                !scene_.dirty() && transformCommandCursor_ == 0,
            "Undo restores the original material and clean state")) {
        return false;
    }
    redoTransform();
    if (!expect(scene_.materials()[kMaterialIndex].roughnessFactor == edited.roughnessFactor &&
                scene_.dirty() && transformCommandCursor_ == 1,
            "Redo restores the edited material and dirty state") || !renderEdit()) {
        return false;
    }

    // The CTest runner supplies a private copy of the scene. Never point this
    // smoke at a working asset when testing persistence.
    auto& watch = characterWatch_.emplace();
    watch.sceneFile = scene_.sourcePath();
    watch.add(scene_.sourcePath());
    watch.trackDocument(scene_.documentPath(), scene_.savedDocumentText());
    auto time = editor::CharacterAssetWatch::Clock::now();
    const auto poll = [&] {
        time += std::chrono::milliseconds(251);
        return watch.poll(false, time);
    };
    if (!expect(!poll() && saveScene(), "Save with character asset watch enabled") ||
        !expect(!scene_.dirty() && savedTransformCommandCursor_ == 1 &&
                std::filesystem::is_regular_file(scene_.documentPath()),
            "Save writes the scene sidecar and establishes a clean history point") ||
        !expect(watch.sceneFile == scene_.documentPath() && !poll() && !poll(),
            "Publishing the first sidecar must not schedule a reload") ||
        !expect(saveScene() && !poll() && !poll() && resolvesMaterial() &&
                scene_.resourceIdentity() == resourceIdentity && transformCommands_.size() == 1,
            "Saving unchanged material preserves selection, identity and undo history")) {
        return false;
    }
    scene::SceneDocument reloaded;
    if (!expect(reloaded.load(scene_.sourcePath()) && !reloaded.materials().empty() &&
                reloaded.materials()[kMaterialIndex].roughnessFactor == edited.roughnessFactor,
            "Reload restores the saved material parameter")) {
        return false;
    }
    undoTransform();
    if (!expect(scene_.dirty(), "Undo after saving leaves unsaved material changes")) {
        return false;
    }
    redoTransform();
    if (!expect(!scene_.dirty(), "Redo back to the saved material clears dirty state")) {
        return false;
    }

    // Keep the later panel's text input active, then start a drag in the earlier
    // panel. The old input's deactivation is reported after the new drag begins
    // and must not finish that new material's transaction.
    const auto secondBefore = scene_.materials()[1];
    inspectorFrame(ImVec2(-100.0f, -100.0f), false, -1, true);
    locatedRoughness = false;
    inspectorFrame(ImVec2(-100.0f, -100.0f), false, 1, true);
    if (!expect(locatedRoughness, "The second material panel exposes an independent Roughness control")) {
        return false;
    }
    const ImVec2 secondStart = roughnessRect.GetCenter();
    locatedRoughness = false;
    inspectorFrame(ImVec2(-100.0f, -100.0f), false, 0, true);
    if (!expect(locatedRoughness, "The first material remains available with both panels drawn")) {
        return false;
    }
    const ImVec2 firstStart = roughnessRect.GetCenter();
    inspectorFrame(secondStart, false, -1, true, true);
    inspectorFrame(secondStart, true, -1, true, true);
    inspectorFrame(secondStart, false, -1, true);
    inspectorFrame(secondStart, false, -1, true, false, "0.55");
    inspectorFrame(secondStart, false, -1, true);
    const auto* secondActive = std::get_if<MaterialEditValue>(&inspectorPropertyStartValue_);
    if (!expect(inspectorPropertyEditing_ && secondActive != nullptr && secondActive->materialIndex == 1 &&
                GImGui->TempInputId != 0 && GImGui->ActiveId == GImGui->TempInputId,
            "Ctrl-click starts an active text edit in the second material") ||
        !expect(std::abs(scene_.materials()[1].roughnessFactor - secondBefore.roughnessFactor) > 0.0001f,
            "Typing updates the material while the numeric input remains active")) {
        spdlog::error("[Smoke Material Inspector] Handoff input state: transaction={} material={} activeId={} tempInputId={} roughness={} original={}",
            inspectorPropertyEditing_, secondActive != nullptr ? secondActive->materialIndex : -1,
            GImGui->ActiveId, GImGui->TempInputId, scene_.materials()[1].roughnessFactor, secondBefore.roughnessFactor);
        return false;
    }
    inspectorFrame(firstStart, false, -1, true);
    inspectorFrame(firstStart, true, -1, true);
    const auto* firstActive = std::get_if<MaterialEditValue>(&inspectorPropertyStartValue_);
    if (!expect(inspectorPropertyEditing_ && firstActive != nullptr && firstActive->materialIndex == 0 &&
                transformCommands_.size() == 2,
            "An old panel's deactivation preserves the newly activated material transaction")) {
        return false;
    }
    inspectorFrame(ImVec2(firstStart.x - 20.0f, firstStart.y), true, -1, true);
    inspectorFrame(ImVec2(firstStart.x - 40.0f, firstStart.y), true, -1, true);
    inspectorFrame(ImVec2(firstStart.x - 40.0f, firstStart.y), false, -1, true);
    if (!expect(!inspectorPropertyEditing_ && transformCommands_.size() == 3 && transformCommandCursor_ == 3 &&
                std::abs(scene_.materials()[0].roughnessFactor - edited.roughnessFactor) > 0.0001f,
            "Each material handoff produces exactly one complete undo command")) {
        return false;
    }
    undoTransform();
    if (!expect(scene::materialPropertiesEqual(scene_.materials()[0], edited) &&
                !scene::materialPropertiesEqual(scene_.materials()[1], secondBefore),
            "Undo of the first panel leaves the second panel's edit intact")) {
        return false;
    }
    undoTransform();
    if (!expect(scene::materialPropertiesEqual(scene_.materials()[1], secondBefore) && !scene_.dirty(),
            "Undo of both handoff edits restores the saved materials and clean state")) {
        return false;
    }

    // Open the real Base color popup and move inside the wheel's SV triangle.
    // Use the popup's content origin and the swatch size so this scales with DPI.
    locateColorButton = true;
    inspectorFrame(ImVec2(-100.0f, -100.0f), false, kMaterialIndex);
    locateColorButton = false;
    const float unit = colorButtonRect.GetHeight();
    if (!expect(unit > 0.0f, "Base color swatch is available")) { return false; }
    const auto swatch = colorButtonRect.GetCenter();
    inspectorFrame(swatch, false);
    inspectorFrame(swatch, true);
    inspectorFrame(swatch, false);
    inspectorFrame(swatch, false);
    if (!expect(!GImGui->OpenPopupStack.empty() && GImGui->OpenPopupStack.back().Window,
            "Base color opens the picker")) { return false; }
    const auto origin = GImGui->OpenPopupStack.back().Window->DC.CursorStartPos;
    const ImVec2 center(origin.x + 6.0f * unit, origin.y + 6.5f * unit);
    const ImVec2 end(center.x + unit, center.y);
    const auto colorRevision = scene_.materialRevision();
    const auto cursor = transformCommandCursor_;
    inspectorFrame(center, false);
    inspectorFrame(center, true);
    const auto intermediate = scene_.materials()[kMaterialIndex];
    inspectorFrame(end, true);
    const auto recolored = scene_.materials()[kMaterialIndex];
    if (!expect(!scene::materialPropertiesEqual(edited, intermediate) &&
            !scene::materialPropertiesEqual(intermediate, recolored) &&
            scene_.onlyMaterialParametersChangedSince(colorRevision) && transformCommandCursor_ == cursor,
            "Dragging Base color previews consecutive RGB values before release")) { return false; }
    inspectorFrame(end, false);
    inspectorFrame(start, true);
    inspectorFrame(start, false);
    if (!expect(!inspectorPropertyEditing_ && transformCommandCursor_ == cursor + 1 &&
            scene_.resourceIdentity() == resourceIdentity && scene_.geometryTransformRevision() == geometryRevision,
            "Base color drag produces one command without replacing geometry") || !renderEdit()) { return false; }
    undoTransform();
    if (!expect(scene::materialPropertiesEqual(scene_.materials()[kMaterialIndex], edited) && !scene_.dirty(),
            "Undo restores the saved color")) { return false; }
    redoTransform();
    if (!expect(scene::materialPropertiesEqual(scene_.materials()[kMaterialIndex], recolored) && scene_.dirty(),
            "Redo restores the picked color")) { return false; }
    const auto generation = sceneLoadGeneration_;
    if (!expect(saveScene() && !poll() && !poll() && saveScene() && !poll() && !poll() &&
                !scene_.dirty() && resolvesMaterial() && scene_.resourceIdentity() == resourceIdentity &&
                transformCommandCursor_ == cursor + 1 && sceneLoadGeneration_ == generation,
            "Color save and repeat save keep selection and history without a reload")) { return false; }
    undoTransform();
    if (!expect(scene_.dirty() && scene::materialPropertiesEqual(scene_.materials()[kMaterialIndex], edited),
            "Undo after saving a color restores the previous color")) { return false; }
    redoTransform();
    if (!expect(!scene_.dirty() && scene::materialPropertiesEqual(scene_.materials()[kMaterialIndex], recolored),
            "Redo after saving a color returns to the clean history point")) { return false; }
    undoTransform();
    // A pending export must survive acknowledgment of the editor's own write.
    const auto dependency = scene_.documentPath().parent_path() / "watch-dependency.txt";
    watch.add(dependency);
    {
        std::ofstream stream(dependency, std::ios::app);
        stream << "external edit\n";
        stream.close();
        if (!expect(bool(stream), "Write isolated watch dependency")) { return false; }
    }
    if (!expect(!poll() && saveScene() && poll().assets && !poll(),
            "Coalesced dependency change reported once across a color save")) { return false; }

    // Cross opaque/transmitting and dielectric/conductor boundaries on the
    // comparison graph, including the path tracer, then restore the saved state.
    beginInspectorPropertyEdit(scene::kNullSceneEntity, sceneLifetime, MaterialEditValue{kMaterialIndex, edited});
    for (float t : {0.5f, 1.0f, 0.0f}) {
        auto properties = edited;
        properties.baseColorFactor.w = 0.4f + 0.5f * t;
        properties.metallicFactor = t;
        properties.transmissionFactor = t == 0.5f ? t : 0.0f;
        properties.diffuseTransmissionFactor = t == 0.0f ? 0.4f : 0.0f;
        properties.ior = 1.0f + t;
        properties.doubleSided = t == 1.0f ? !edited.doubleSided : edited.doubleSided;
        properties.valueParameters[0] = t;
        if (!applySceneEditValue(scene::kNullSceneEntity, MaterialEditValue{kMaterialIndex, properties}) ||
            !renderEdit()) { return false; }
    }
    finishActiveInspectorPropertyTransaction();
    undoTransform();
    if (!expect(scene::materialPropertiesEqual(scene_.materials()[kMaterialIndex], edited) && !scene_.dirty(),
            "Mixed factor undo restores the saved material") || !renderEdit()) { return false; }
    // Reject unsupported edits before publishing a new scene revision. Use
    // different programs on the same slot to exercise inspector cache updates.
    const auto priorRevision = scene_.materialRevision();
    auto custom = edited;
    custom.valueProgram = R"({"version":1,"roughness":{"op":"parameter","index":1}})";
    custom.transmissionFactor = 0.5f;
    if (!expect(!applySceneEditValue(scene::kNullSceneEntity, MaterialEditValue{kMaterialIndex, custom}),
            "Surface edits require an attenuationColor output for transmission")) { return false; }
    custom.valueProgram = R"({"version":1,"attenuationColor":{"op":"parameter","index":2}})";
    const auto& volume = materialProgramControls(kMaterialIndex, custom.valueProgram);
    if (!expect(volume.parameterMask == 4u && volume.accepts(custom),
            "OpenPBR transmission remains editable after replacing a program")) { return false; }
    custom.diffuseTransmissionFactor = 0.5f;
    if (!expect(!applySceneEditValue(scene::kNullSceneEntity, MaterialBatchEditValue{{{1, recolored}, {kMaterialIndex, custom}}}) &&
            scene_.materialRevision() == priorRevision && !scene_.dirty(),
            "An unsupported diffuse transmission edit cancels the entire batch before publication")) { return false; }
    custom.valueProgram = R"({"version":1,"coverage":{"op":"parameter","index":3}})";
    custom.alphaMode = "MASK";
    const auto& coverage = materialProgramControls(kMaterialIndex, custom.valueProgram);
    if (!expect(coverage.parameterMask == 8u && coverage.accepts(custom),
            "Coverage-only programs retain both surface transmission controls")) { return false; }
    const auto afterEdits = render::ShaderRegistry::instance().nativePipelineCacheStats(*device_);
    if (!expect(afterEdits && afterEdits->nativeCreateCount == pipelineStats->nativeCreateCount,
            "Parameter edits created a new native pipeline")) { return false; }
    spdlog::info("[Smoke Material Inspector] End parameter edits");

    inspectFeatures = true;
    inspectorFrame(ImVec2(-100.0f, -100.0f), false);
    for (const auto* label : {"ProgramSignature:", "VisibilitySignature:", "PipelineSignature:", "Deferred compiler", "Ray-hit compiler"}) {
        if (!expect(featureText.find(label) != std::string::npos, "Feature diagnostics renders all signatures and compiler targets")) {
            return false;
        }
    }
    spdlog::info("[Smoke Material Inspector] Feature diagnostics:\n{}", featureText);
    inspectFeatures = false;
    inspectDecals = true;
    const auto clickDecalButton = [&](const char* label) {
        decalButton = label;
        decalButtonRect = {};
        inspectorFrame(ImVec2(-100.0f, -100.0f), false);
        decalButton = nullptr;
        if (decalButtonRect.GetWidth() <= 0.0f || decalButtonRect.GetHeight() <= 0.0f) { return false; }
        const auto center = decalButtonRect.GetCenter();
        inspectorFrame(center, false);
        inspectorFrame(center, true);
        inspectorFrame(center, false);
        return true;
    };
    if (!expect(clickDecalButton("Add decal") && scene_.decals().size() == 1 && scene_.dirty(),
            "Adding a projector through the scene browser updates the authored scene") ||
        !expect(clickDecalButton("Remove decal") && scene_.decals().empty(),
            "Removing the projector through its inspector updates the authored scene")) { return false; }

    // Exercise the actual conflict dialogs against a second writer. The first
    // prompt is reached via a pending switch, so Cancel must also abort it.
    auto external = reloaded.materials()[kMaterialIndex];
    external.roughnessFactor = 0.12345f;
    std::string saveMessage;
    if (!expect(reloaded.setMaterialProperties(kMaterialIndex, external) && reloaded.save(saveMessage) &&
                !poll() && poll().assets && !poll(),
            "An external material change still requests exactly one reload")) { return false; }
    const auto activate = [&](const char* title, const char* action) {
        if (!renderFrame()) { return false; }
        auto* modal = ImGui::FindWindowByName(title);
        if (!expect(modal && modal->Active, title)) { return false; }
        ImGui::ActivateItemByID(modal->GetID(action));
        return renderFrame();
    };
    const auto commands = transformCommands_.size();
    requestPendingSceneAction(PendingSceneAction::Clear);
    if (!activate("Unsaved Scene Changes", "Save") || !activate("Scene Changed on Disk", "Cancel") ||
        !expect(scene_.dirty() && !documentPromptOpen() && scene_.resourceIdentity() == resourceIdentity &&
                transformCommands_.size() == commands, "Cancel keeps the current document and its undo stack")) { return false; }
    if (!expect(!saveScene() && scene_.hasSaveConflict(), "Retry detects the same external edit")) { return false; }
    const auto copyPath = editor_app_detail::resolveSceneAssetPath(sceneCopyPath_.c_str());
    scene::SceneDocument copy;
    if (!activate("Scene Changed on Disk", "Save Copy") ||
        !expect(!documentPromptOpen() && scene_.dirty() && copy.load(copyPath) &&
                copy.materials()[kMaterialIndex].roughnessFactor == edited.roughnessFactor &&
                reloaded.load(scene_.documentPath()) && reloaded.materials()[kMaterialIndex].roughnessFactor == 0.12345f,
            "Save Copy keeps both revisions and the dirty editor document")) { return false; }
    if (!expect(!saveScene(), "The original still conflicts") ||
        !activate("Scene Changed on Disk", "Replace Disk Version") ||
        !expect(!documentPromptOpen() && !scene_.dirty() && !poll() && !poll() &&
                transformCommands_.size() == commands && reloaded.load(scene_.documentPath()) &&
                reloaded.materials()[kMaterialIndex].roughnessFactor == edited.roughnessFactor,
            "Confirmed replacement keeps history and does not trigger the watcher")) { return false; }
    external.roughnessFactor = 0.4321f;
    if (!expect(reloaded.setMaterialProperties(kMaterialIndex, external) && reloaded.save(saveMessage) && !poll(),
            "Publish a new external revision after the conflict is resolved")) { return false; }
    const auto changes = poll();
    std::string error;
    if (!expect(changes.assets && refreshCharacterAssets(watch.preset(), changes, error) &&
                waitForPendingSceneLoad(30000) && sceneLoadGeneration_ == generation + 1 &&
                scene_.resourceIdentity() != resourceIdentity &&
                scene_.materials()[kMaterialIndex].roughnessFactor == external.roughnessFactor &&
                !characterWatch_->poll(true) && !characterWatch_->poll(true),
            "One external save reloads once and publishes the external parameter")) { return false; }
    external.roughnessFactor = 0.2468f;
    if (!expect(reloaded.setMaterialProperties(kMaterialIndex, external) && reloaded.save(saveMessage) &&
                scene_.setMaterialProperties(kMaterialIndex, edited) && !saveScene() &&
                scene_.hasSaveConflict(), "Conflict before reloading the disk revision") ||
        !activate("Scene Changed on Disk", "Discard Local and Reload") ||
        !expect(!documentPromptOpen() && !scene_.dirty() && !characterWatch_->poll(true) &&
                scene_.materials()[kMaterialIndex].roughnessFactor == external.roughnessFactor,
            "Explicit reload publishes the disk copy without scheduling a second refresh")) { return false; }
    // The same document can finish loading while a new edit is in progress.
    // Saving at the switch prompt must not then install the pre-save snapshot.
    const auto live = scene_.resourceIdentity();
    beginSceneLoad(scene_.documentPath(), true);
    beginInspectorPropertyEdit(scene::kNullSceneEntity, scene_.sceneGraph().lifetimeRevision(),
        MaterialEditValue{kMaterialIndex, scene_.materials()[kMaterialIndex]});
    if (!applySceneEditValue(scene::kNullSceneEntity, MaterialEditValue{kMaterialIndex, edited})) { return false; }
    finishActiveInspectorPropertyTransaction();
    if (!expect(scene_.dirty() && waitForPendingSceneLoad(30000) &&
                pendingSceneAction_ == PendingSceneAction::CommitLoadedScene && readySceneLoad_ &&
                readySceneLoad_->materials()[kMaterialIndex].roughnessFactor == external.roughnessFactor,
            "A pre-save revision is staged behind the unsaved changes dialog") ||
        !activate("Unsaved Scene Changes", "Save") ||
        !expect(!documentPromptOpen() && !scene_.dirty() && !readySceneLoad_ &&
                scene_.resourceIdentity() == live && scene_.materials()[kMaterialIndex].roughnessFactor == edited.roughnessFactor &&
                reloaded.load(scene_.documentPath()) && reloaded.materials()[kMaterialIndex].roughnessFactor == edited.roughnessFactor,
            "A staged reload cannot replace the just-saved material")) { return false; }
    undoTransform();
    if (!expect(scene_.dirty() && scene_.materials()[kMaterialIndex].roughnessFactor == external.roughnessFactor,
            "The just-saved edit remains undoable after cancelling the stale reload")) { return false; }
    redoTransform();
    if (!expect(!scene_.dirty() && !characterWatch_->poll(true) && !characterWatch_->poll(true) &&
                scene_.materials()[kMaterialIndex].roughnessFactor == edited.roughnessFactor,
            "Redo returns to the saved point without pending self-reloads")) { return false; }
    spdlog::info("[Smoke Material Inspector] Save superseded a staged reload and retained undo/redo");
    // Also save during the CPU phase, when the watcher has already consumed
    // a real dependency change. The new document supersedes the old request,
    // but the dependency must still be delivered exactly once.
    characterWatch_->add(dependency);
    {
        std::ofstream stream(dependency, std::ios::app);
        stream << "another external edit\n";
        stream.close();
        if (!expect(bool(stream), "Write second dependency change")) { return false; }
    }
    const auto inFlight = characterWatch_->poll(true);
    if (!expect(inFlight.assets && refreshCharacterAssets(characterWatch_->preset(), inFlight, error) &&
                pendingSceneLoad_.valid(), "Stage an independent dependency reload")) { return false; }
    undoTransform();
    if (!expect(scene_.dirty() && saveScene() && !pendingSceneLoad_.valid() && !readySceneLoad_ &&
                scene_.resourceIdentity() == live && characterWatch_->poll(true).assets && !characterWatch_->poll(true),
            "Saving during CPU load preserves the independent dependency change exactly once")) { return false; }
    redoTransform();
    if (!expect(scene_.dirty() && saveScene() && !characterWatch_->poll(true) &&
                scene_.materials()[kMaterialIndex].roughnessFactor == edited.roughnessFactor,
            "The original redo chain remains valid after superseding a CPU load")) { return false; }
    spdlog::info("[Smoke Material Inspector] Save during CPU load retained the external dependency change");
    characterWatch_.reset();
    spdlog::info("[Smoke Material Inspector] Local saves kept selection and undo, one external refresh, cancel/copy/replace/reload passed");
    spdlog::info("[Smoke Material Inspector] Passed decal projector add/remove, Base color wheel and Roughness drags, grouped undo/redo, material handoff, dirty state, save/reload and comparison rendering ({} -> {})",
        before.roughnessFactor, edited.roughnessFactor);
    return true;
}

} // namespace metallic
