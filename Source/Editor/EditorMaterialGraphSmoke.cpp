#include "Editor/EditorApplication.h"
#include "Runtime/IO/DocumentFile.h"
#include "Runtime/Render/Material/MaterialValueProgram.h"
#include "imgui.h"
#include "imgui_internal.h"
#include <fstream>
#include <thread>
#include <spdlog/spdlog.h>

namespace metallic {
bool EditorApplication::runDocumentSmokeTest()
{
    namespace fs = std::filesystem;
    auto& mat = materialGraphEditor_;
    const auto root = fs::current_path();
    const auto graphPath = root / u8"材质.materialgraph";
    const auto sourcePath = root / u8"表达式.material.slang";
    const auto renderPath = root / u8"管线.metallic_graph.json";
    const auto originalScene = scene_.documentPath();
    const auto expect = [&](bool condition, const char* message) {
        if (!condition) {
            spdlog::error("[Smoke Documents] {} (focus={} dirty={} pending={} scene={} material={} graph={} draft={})",
                message, editor::documentName(focusedDocument_), dirtyDocuments(), static_cast<int>(pendingSceneAction_),
                sceneStatus_, mat.status(), renderGraphStatus_, draftError_);
        }
        return condition;
    };
    std::error_code ec;
    if (!expect(scene_.valid() && !scene_.materials().empty() &&
            fs::equivalent(scene_.sourcePath().parent_path(), root / "scene", ec) && !ec,
            "Use the isolated document fixture")) { return false; }
    const auto frame = [&] {
        auto profileFrame = profiler_.beginFrame();
        return renderFrame();
    };
    const auto focus = [&](const char* name, const char* child = nullptr) {
        auto* window = ImGui::FindWindowByName(name);
        if (!expect(window && window->Active, name)) { return false; }
        if (child) {
            for (auto* w : ImGui::GetCurrentContext()->Windows) {
                if (w->Active && ImGui::IsWindowChildOf(w, window, false, false) &&
                    std::string_view(w->Name).contains(child)) {
                    ImGui::FocusWindow(w);
                    return true;
                }
            }
            return expect(false, child);
        }
        ImGui::FocusWindow(window);
        return true;
    };
    const auto chord = [&](ImGuiKey key, bool shift = false) {
        auto& io = ImGui::GetIO();
        for (bool down : {true, false}) {
            io.AddKeyEvent(ImGuiMod_Ctrl, down);
            if (shift) { io.AddKeyEvent(ImGuiMod_Shift, down); }
            io.AddKeyEvent(key, down);
            if (!frame()) { return false; }
        }
        return true;
    };
    const auto button = [&](const char* name, const char* label) {
        if (!frame()) { return false; }
        auto* modal = ImGui::FindWindowByName(name);
        if (!expect(modal && modal->Active, name)) { return false; }
        ImGui::ActivateItemByID(modal->GetID(label));
        return frame();
    };
    const auto sceneEdit = [&](float roughness) {
        const auto before = scene_.materials().front();
        auto after = before;
        after.roughnessFactor = roughness;
        if (!applySceneEditValue(scene::kNullSceneEntity, MaterialEditValue{0, after})) { return false; }
        pushSceneEditCommand(scene::kNullSceneEntity, scene_.sceneGraph().lifetimeRevision(),
            MaterialEditValue{0, before}, MaterialEditValue{0, after});
        return true;
    };
    const auto moveNode = [&](float x) {
        const auto& node = renderGraph_.nodes().front();
        renderGraph_.setNodePosition(node.id, x, node.uiY);
        graphEditorPositionsInitialized_ = false;
        recordRenderGraphEdit();
    };
    const auto editAll = [&](float roughness, float x, double color, const char* text) {
        auto graph = mat.graph();
        graph["nodes"][0]["default"] = {color, .2, .3, 1.0};
        mat.replaceGraph(std::move(graph));
        mat.sourceHistory_.record(text);
        mat.restore(true);
        moveNode(x);
        return sceneEdit(roughness) && expect(dirtyDocuments() == editor::kAllDocuments, "Four independent edits");
    };

    const auto publishIdleDrafts = [&] {
        const auto start = std::chrono::steady_clock::now();
        updateDrafts();
        for (const auto& slot : drafts_) {
            if (!expect(slot.path.empty() && slot.due >= start + std::chrono::seconds(2),
                    "Autosave is debounced")) { return false; }
        }
        std::this_thread::sleep_until(drafts_.front().due);
        updateDrafts();
        for (auto& slot : drafts_) {
            if (!expect(slot.pending.valid(), "Queued a draft write")) { return false; }
            slot.pending.wait();
        }
        updateDrafts();
        for (const auto& slot : drafts_) {
            if (!expect(slot.file.version && fs::exists(slot.path), "Auto draft exists")) { return false; }
        }
        return true;
    };

    if (!frame()) { return false; }
    updateDrafts();
    if (const auto* phase = std::getenv("METALLIC_SMOKE_TEST_RECOVER_DOCUMENTS")) {
        const bool automatic = std::string_view(phase) == "automatic";
        if (!expect(recoveries_.size() == (automatic ? 8 : 4) && !dirtyDocuments(),
                "Discover previous drafts without auto-loading")) {
            return false;
        }
        for (auto doc : editor::kDocuments) {
            const auto it = std::ranges::find(recoveries_, doc, &editor::RecoveryEntry::document);
            if (!expect(it != recoveries_.end(), "Each document has its own recovery file")) { return false; }
            recoveryDialog_ = true;
            if (!frame()) { return false; }
            auto* modal = ImGui::FindWindowByName("Recover Drafts");
            auto* list = modal && modal->Active && !modal->DC.ChildWindows.empty()
                ? modal->DC.ChildWindows.front() : nullptr;
            if (!expect(list != nullptr, "Recovery dialog list")) { return false; }
            const auto id = list->GetID(io::pathUtf8(it->path).c_str());
            ImGui::ActivateItemByID(ImHashStr("Restore", 0, id));
            if (!frame() || !expect(!recoveryDialog_, "Restore button routed to requested document")) { return false; }
            if (doc == Document::Scene && !waitForPendingSceneLoad(30000)) { return false; }
            if (!frame() || !expect((dirtyDocuments() & editor::bit(doc)) != 0 &&
                    documentPath(doc).parent_path() == localDocumentDirectory() / "recovered" &&
                    !io::pathUtf8(documentPath(doc).filename()).contains(".autosave-") && !fs::exists(documentPath(doc)),
                    "Open recovery at a detached, unsaved destination")) { return false; }
        }
        if (automatic) {
            if (!expect(dirtyDocuments() == editor::kAllDocuments &&
                    scene_.materials()[0].roughnessFactor == .812f &&
                    mat.graph()["nodes"][0]["default"][0] == .812 &&
                    mat.sourceHistory_.current() == "idle SDK text" && renderGraph_.nodes().front().uiX == 812.0f,
                    "The latest idle drafts precede the older kept drafts and retain all edits")) { return false; }
            spdlog::info("[Smoke Documents] Recovered four automatic drafts without an exit save");
            return true;
        }
        // Restoring a second time may replace just one unsaved document.
        // Neither cancelling that operation nor a bad input may change it.
        const auto draftPath = [&](Document doc) {
            return std::ranges::find(recoveries_, doc, &editor::RecoveryEntry::document)->path;
        };
        mat.sourceHistory_.record("new local text");
        mat.restore(true);
        recoveryDocument_ = Document::MaterialSource;
        requestPendingSceneAction(PendingSceneAction::RecoverDraft, draftPath(recoveryDocument_));
        if (!expect(promptedDocuments() == editor::bit(Document::MaterialSource), "Only SDK text will be replaced") ||
            !button("Unsaved Documents", "Cancel") || !expect(mat.sourceHistory_.current() == "new local text" &&
                dirtyDocuments() == editor::kAllDocuments, "Cancel recovery preserves local text")) { return false; }
        mat.step(true, false);
        const auto bad = root / "malformed.draft.materialgraph";
        { std::ofstream file(bad); file << "{invalid"; }
        recoveryDocument_ = Document::MaterialGraph;
        requestPendingSceneAction(PendingSceneAction::RecoverDraft, bad);
        if (!button("Unsaved Documents", "Discard") ||
            !expect(!draftError_.empty() && mat.graphHistory_.dirty() && mat.graph()["nodes"][0]["default"][0] == .731,
                "Malformed recovery keeps the previous graph and dirty state")) { return false; }
        auto invalidNode = mat.graph();
        invalidNode["nodes"][0]["position"] = {{"x", 1}, {"y", 2}};
        { std::ofstream file(bad); file << invalidNode.dump(); }
        recoverDraft(bad);
        if (!expect(draftError_ == "Invalid node properties" && mat.graph()["nodes"][0]["position"].is_array(),
                "Reject an object in place of the coordinate pair before drawing the material graph")) { return false; }
        invalidNode = mat.graph();
        invalidNode["nodes"][0]["id"] = 0x100000001ULL;
        { std::ofstream file(bad); file << invalidNode.dump(); }
        recoverDraft(bad);
        if (!expect(draftError_ == "Invalid node ID" && mat.graphHistory_.dirty(),
                "Reject a material node ID that would wrap during recovery")) { return false; }
        const auto badView = root / "malformed.draft.metallic_graph.json";
        auto graph = nlohmann::json::parse(render::serializeRenderGraphToString(renderGraph_));
        graph["view"]["temporalJitter"] = "invalid";
        { std::ofstream file(badView); file << graph.dump(); }
        recoveryDocument_ = Document::RenderGraph;
        recoverDraft(badView);
        if (!expect(draftError_ == "Invalid render graph draft view." && renderHistory_.dirty() &&
                renderGraph_.nodes().front().uiX == 731.0f, "Reject invalid view before replacing the render graph")) {
            return false;
        }
        draftError_.clear();
        const auto previousIdentity = scene_.resourceIdentity();
        recoveryDocument_ = Document::Scene;
        recoverDraft(draftPath(recoveryDocument_));
        if (!waitForPendingSceneLoad(30000) ||
            !expect(pendingSceneAction_ == PendingSceneAction::CommitLoadedScene, "Scene recovery waits for confirmation") ||
            !button("Unsaved Scene Changes", "Cancel") ||
            !expect(!readySceneLoad_ && !recoveringScene_ && scene_.resourceIdentity() == previousIdentity,
                "Cancelled scene recovery never installs the staged scene")) { return false; }
        spdlog::info("[Smoke Documents] Cancelled text and staged scene restores, malformed graph protected");
        if (!expect(dirtyDocuments() == editor::kAllDocuments &&
                scene_.materials()[0].roughnessFactor == .731f &&
                mat.graph()["nodes"][0]["default"][0] == .731 &&
                mat.sourceHistory_.current() == "draft SDK text" && renderGraph_.nodes().front().uiX == 731.0f,
                "All recovered content matches the last edits") ||
            !focus("Viewport") || !chord(ImGuiKey_S, true) ||
            !expect(!dirtyDocuments() && !documentPromptOpen(), "Save All after recovery")) { return false; }
        for (auto doc : editor::kDocuments) {
            if (!expect(fs::is_regular_file(documentPath(doc)), "Published local recovery copy")) { return false; }
        }
        spdlog::info("[Smoke Documents] Restored four drafts after restart and saved detached copies");
        // End this process without an Exit/Keep action. The next launch must
        // find these autosaves alongside the four explicitly retained drafts.
        return editAll(.812f, 812, .812, "idle SDK text") && publishIdleDrafts();
    }

    if (!expect(!dirtyDocuments() && recoveries_.empty(), "Clean isolated startup")) { return false; }
    mat.open = renderGraphEditorOpen_ = true;
    mat.path_ = io::pathUtf8(graphPath);
    mat.sourcePath_ = io::pathUtf8(sourcePath);
    if (!frame() || !frame() || !expect(!dirtyDocuments(), "Opening and drawing both graph panels is not an edit") ||
        !expect(writeRenderGraph(renderPath, true), "Create local render graph")) { return false; }
    const auto id = renderGraph_.nodes().front().id;
    const auto startX = renderGraph_.nodes().front().uiX;
    const auto startText = mat.sourceHistory_.current();
    auto materialGraph = mat.graph();
    materialGraph["nodes"][0]["default"] = {.125, .25, .75, 1.0};
    mat.replaceGraph(materialGraph);
    moveNode(412);
    if (!sceneEdit(.431f)) { return false; }
    mat.textMode_ = true;
    if (!frame() || !focus("Material Graph")) { return false; }
    ImGui::ActivateItemByID(mat.sourceInputId_);
    if (!frame() || !expect(ImGui::GetCurrentContext()->ActiveId == mat.sourceInputId_, "SDK text has keyboard focus")) {
        return false;
    }
    ImGui::GetIO().AddInputCharactersUTF8("x");
    if (!frame() || !expect(dirtyDocuments() == editor::kAllDocuments && viewportPreviewValid_ &&
            !renderGraph_.dirty(), "Preview clears compilation only")) { return false; }
    const auto editedText = mat.sourceHistory_.current();
    if (!chord(ImGuiKey_Z) || !expect(mat.source_.data() == startText && !mat.sourceHistory_.dirty() &&
            scene_.dirty() && mat.graphHistory_.dirty() && renderHistory_.dirty(), "Ctrl+Z in active SDK text") ||
        !chord(ImGuiKey_Z, true) || !expect(mat.source_.data() == editedText, "Ctrl+Shift+Z in active SDK text") ||
        !chord(ImGuiKey_S) || !expect(!mat.sourceHistory_.dirty() && fs::exists(sourcePath) &&
            !fs::exists(originalScene) && !fs::exists(graphPath), "SDK-only Ctrl+S")) { return false; }
    ImGui::ClearActiveID();
    mat.textMode_ = false;
    if (!frame() || !focus("Material Graph", "GraphCanvas") || !chord(ImGuiKey_Z) ||
        !expect(!mat.graphHistory_.dirty() && scene_.dirty(), "Material canvas undo") ||
        !chord(ImGuiKey_Z) || !expect(scene_.dirty() && transformCommandCursor_ == 1, "No fallthrough on empty graph history") ||
        !chord(ImGuiKey_Y) || !chord(ImGuiKey_S) ||
        !expect(mat.graph() == materialGraph && fs::exists(graphPath) && !mat.graphHistory_.dirty() &&
            !fs::exists(originalScene), "Material-only redo and save") ||
        !chord(ImGuiKey_Z) || !expect(mat.graphHistory_.dirty(), "Undo past material save") ||
        !chord(ImGuiKey_Y) || !expect(!mat.graphHistory_.dirty(), "Redo to material save")) { return false; }
    if (!focus("Render Graph Editor", "GraphCanvasPanel") || !chord(ImGuiKey_Z) ||
        !expect(!renderHistory_.dirty() && renderGraph_.findNode(id)->uiX == startX && scene_.dirty(),
            "Render canvas undo") ||
        !chord(ImGuiKey_Y) || !chord(ImGuiKey_S) ||
        !expect(!renderHistory_.dirty() && renderGraph_.findNode(id)->uiX == 412 && !fs::exists(originalScene),
            "Render-only redo and save") ||
        !focus("Viewport") || !chord(ImGuiKey_Z) || !expect(!scene_.dirty(), "Viewport undo") ||
        !chord(ImGuiKey_Y) || !chord(ImGuiKey_S) ||
        !expect(!dirtyDocuments() && fs::exists(originalScene), "Scene redo and save")) { return false; }
    spdlog::info("[Smoke Documents] Ctrl+S/Z/Y routed by focus to four histories and saved baselines");

    // The resolution control lives in the viewport, even when the graph
    // window is closed. Camera movement should not enter graph history.
    renderGraphEditorOpen_ = false;
    if (!focus("Viewport") || !button("Viewport", "Render: 1920x1080") ||
        !expect(!GImGui->OpenPopupStack.empty() && GImGui->OpenPopupStack.back().Window,
            "Viewport resolution popup")) { return false; }
    ImGui::ActivateItemByID(GImGui->OpenPopupStack.back().Window->GetID("Auto (Viewport size)"));
    if (!frame() || !expect(viewportView_.adaptiveResolution() &&
            dirtyDocuments() == editor::bit(Document::RenderGraph), "Record changes made outside the render graph window")) {
        return false;
    }
    auto camera = viewportView_.cameraProperties();
    camera["fovDegrees"] = 52.0f;
    if (!viewportView_.setCameraProperties(camera)) { return false; }
    renderGraphEditorOpen_ = true;
    if (!frame() || !focus("Render Graph Editor") || !chord(ImGuiKey_Z) ||
        !expect(!dirtyDocuments() && !viewportView_.adaptiveResolution() &&
            viewportView_.cameraProperties() == camera, "Undo render resolution preserves camera navigation")) { return false; }
    spdlog::info("[Smoke Documents] Viewport resolution tracked with graph closed and undone without rewinding camera");

    // Ordinary property text owns local undo and Delete. A native close can
    // arrive before ImGui signals deactivation, so the final edit must flush.
    const auto startName = renderGraph_.findNode(id)->name;
    selectedGraphNodeId_ = static_cast<int>(id);
    if (!frame() || !focus("Render Graph Editor", "RenderUIPanel")) { return false; }
    const auto nameField = ImGui::GetCurrentContext()->NavWindow->GetID("##NodeName");
    ImGui::ActivateItemByID(nameField);
    if (!frame() || !expect(ImGui::GetActiveID() == nameField, "Render graph name field is active") ||
        !chord(ImGuiKey_A)) { return false; }
    ImGui::GetIO().AddKeyEvent(ImGuiKey_Delete, true);
    if (!frame()) { return false; }
    ImGui::GetIO().AddKeyEvent(ImGuiKey_Delete, false);
    if (!frame() || !expect(renderGraph_.findNode(id) && graphNodeNameBuffer_.empty(), "Delete edits text only") ||
        !chord(ImGuiKey_Z) || !expect(graphNodeNameBuffer_ == startName && !dirtyDocuments(),
            "Native text undo does not undo a graph edit") || !chord(ImGuiKey_A)) { return false; }
    ImGui::GetIO().AddInputCharactersUTF8("RenamedForTest");
    if (!frame() || !expect(renderGraphInput_.has_value(), "Pending node rename")) { return false; }
    requestPendingSceneAction(PendingSceneAction::CloseRender);
    if (!expect(renderHistory_.dirty() && renderGraph_.findNode(id)->name == "RenamedForTest",
            "Close flushes a pending rename before deciding to prompt") ||
        !button("Unsaved Documents", "Cancel") || !expect(renderGraphEditorOpen_, "Cancel keeps graph open") ||
        !focus("Render Graph Editor", "GraphCanvasPanel") || !chord(ImGuiKey_Z) ||
        !expect(!dirtyDocuments() && renderGraph_.findNode(id)->name == startName, "Undo the rename as one command")) {
        return false;
    }
    spdlog::info("[Smoke Documents] Native text undo, Delete, close during rename and graph undo passed");

    using render::LookDevRenderPath;
    setLookDevRenderPath(LookDevRenderPath::DeferredOnly);
    if (!expect(isSinglePathPreview(), "Enter deferred branch")) { return false; }
    moveNode(522);
    const auto branchId = renderGraph_.nodes().front().id;
    setLookDevRenderPath(LookDevRenderPath::Comparison);
    if (!expect(pendingSceneAction_ == PendingSceneAction::ChangeRenderPath && isSinglePathPreview(),
            "Protect edits before dropping a branch") ||
        !button("Unsaved Documents", "Cancel") ||
        !expect(renderHistory_.dirty() && isSinglePathPreview(), "Cancelled path change keeps branch edits")) { return false; }
    setLookDevRenderPath(LookDevRenderPath::Comparison);
    if (!button("Unsaved Documents", "Save") || !expect(graphSaveDialog_, "Branch save requests an export")) {
        return false;
    }
    graphCopyPath_ = io::pathUtf8(root / "branch.metallic_graph.json");
    if (!button("Save Render Graph As", "Export") || !frame() ||
        !expect(!documentPromptOpen() && !isSinglePathPreview() && renderHistory_.dirty() &&
            renderGraph_.findNode(branchId)->uiX == 522 && graphDocumentPath_ == renderPath,
            "Exported branch did not mark the modified full graph saved")) { return false; }
    stepDocument(Document::RenderGraph, false);
    if (!expect(!renderHistory_.dirty() && canStepDocument(Document::RenderGraph, false),
            "Returning to comparison preserves earlier undo history and its save point")) { return false; }
    spdlog::info("[Smoke Documents] Branch export retained full graph save point and undo history");

    if (!editAll(.533f, 533, .533, "saved SDK text")) { return false; }
    requestPendingSceneAction(PendingSceneAction::CloseMaterial);
    if (!expect(promptedDocuments() == editor::kMaterialDocuments, "Only the two material buffers are closing") ||
        !button("Unsaved Documents", "Cancel") ||
        !expect(mat.open && dirtyDocuments() == editor::kAllDocuments, "Cancel preserves both material buffers")) { return false; }
    loadDroppedScene(scene_.sourcePath());
    if (!expect(promptedDocuments() == editor::kAllDocuments, "Source switch lists all dirty documents") ||
        !button("Unsaved Documents", "Cancel") || !expect(!documentPromptOpen(), "Cancel source switch")) { return false; }

    // Saving A when the input already names B must never target the pending load.
    const auto other = root / "other.materialgraph";
    mat.path_ = io::pathUtf8(other);
    requestPendingSceneAction(PendingSceneAction::LoadMaterialGraph, other);
    if (!button("Unsaved Documents", "Save") ||
        !expect(!fs::exists(other) && mat.graphFile_.path == graphPath && !mat.graphHistory_.dirty() &&
            mat.graph()["nodes"][0]["default"][0] == .533, "Save original before failed open preserves buffer")) { return false; }
    auto changed = mat.graph();
    changed["nodes"][0]["default"][0] = .551;
    mat.replaceGraph(changed);
    { std::ofstream external(graphPath, std::ios::binary); external << "external graph"; }
    requestPendingSceneAction(PendingSceneAction::Exit);
    if (!button("Unsaved Documents", "Save All") ||
        !expect(materialSaveDialog_ && running_ && mat.graphHistory_.dirty(), "External edit blocks exit") ||
        !button("Save Material Document As", "Cancel") ||
        !expect(!documentPromptOpen() && running_ && !scene_.dirty() && mat.graphHistory_.dirty() &&
            mat.sourceHistory_.dirty() && renderHistory_.dirty(), "Cancel after partial save retains remaining edits")) { return false; }
    if (!focus("Viewport") || !chord(ImGuiKey_S, true) ||
        !expect(materialSaveDialog_.has_value(), "Save All notices the conflict again")) { return false; }
    const auto safe = root / "safe.materialgraph";
    materialCopyPath_ = io::pathUtf8(safe);
    io::DocumentText disk;
    std::string error;
    if (!button("Save Material Document As", "Save Copy") || !frame() ||
        !expect(!documentPromptOpen() && !dirtyDocuments() && fs::exists(safe) &&
            io::readDocument(graphPath, disk, error) && disk == "external graph",
            "Save All resumes after Save As without overwriting external edits")) { return false; }
    spdlog::info("[Smoke Documents] Protected switches, cancellation, partial save and resume passed");

    // A staged reload asks only about the scene. If resolving a disk conflict
    // cancels the reload, it must not resume as a workspace-wide Save All.
    const auto live = scene_.resourceIdentity();
    beginSceneLoad(originalScene, true);
    if (!editAll(.589f, 589, .589, "unrelated local source") || !waitForPendingSceneLoad(30000) ||
        !expect(pendingSceneAction_ == PendingSceneAction::CommitLoadedScene &&
            promptedDocuments() == editor::bit(Document::Scene), "Staged reload covers only the scene")) { return false; }
    { std::ofstream external(originalScene, std::ios::binary | std::ios::app); external << " "; }
    if (!button("Unsaved Scene Changes", "Save") || !button("Scene Changed on Disk", "Replace Disk Version") ||
        !frame() || !expect(!documentPromptOpen() && !readySceneLoad_ && scene_.resourceIdentity() == live &&
            dirtyDocuments() == (editor::kAllDocuments & ~editor::bit(Document::Scene)) &&
            io::readDocument(sourcePath, disk, error) && disk == "saved SDK text",
            "Resolving a scene conflict must not save unrelated graph or text edits")) { return false; }
    spdlog::info("[Smoke Documents] Replacing a conflicting scene cancelled the staged load without saving unrelated edits");

    // Native document files and auto drafts share the same publication rules.
    // A failed write must leave every buffer live, including already staged ones.
    if (!editAll(.611f, 611, .611, "failed keep")) { return false; }
    auto& blocked = drafts_[static_cast<size_t>(Document::MaterialGraph)];
    blocked.path = safe / "not-a-directory.draft.materialgraph";
    requestPendingSceneAction(PendingSceneAction::Exit);
    if (!button("Unsaved Documents", "Keep Drafts") ||
        !expect(running_ && documentPromptOpen() && dirtyDocuments() == editor::kAllDocuments &&
            !documentError_.empty(), "A failed draft write prevents exit") ||
        !button("Unsaved Documents", "Cancel")) { return false; }
    const auto stale = drafts_[static_cast<size_t>(Document::Scene)].path;
    if (!expect(fs::exists(stale), "First auto draft published before later failure") ||
        !focus("Viewport") || !chord(ImGuiKey_S, true) ||
        !expect(!dirtyDocuments() && !fs::exists(stale) && !documentPromptOpen(),
            "Successful save retires only this session's stale drafts")) { return false; }
    spdlog::info("[Smoke Documents] Failed draft publish blocked exit, successful save removed stale auto drafts");

    if (!editAll(.644f, 644, .644, "closing only material buffers")) { return false; }
    requestPendingSceneAction(PendingSceneAction::CloseMaterial);
    if (!button("Unsaved Documents", "Save All") || !expect(!mat.open &&
            dirtyDocuments() == (editor::bit(Document::Scene) | editor::bit(Document::RenderGraph)),
            "Save on close is scoped to the two material buffers")) { return false; }
    mat.open = true;
    if (!editAll(.688f, 688, .688, "first autosave") || !publishIdleDrafts()) { return false; }
    if (!editAll(.731f, 731, .731, "draft SDK text")) { return false; }
    requestPendingSceneAction(PendingSceneAction::Exit);
    if (!button("Unsaved Documents", "Keep Drafts") || !expect(!running_ && recoveries_.size() == 4,
            "Keep Drafts flushes the most recent edits before exit")) { return false; }
    spdlog::info("[Smoke Documents] Kept four updated drafts on exit");
    return true;
}

bool EditorApplication::runMaterialGraphSmokeTest()
{
    const auto expect = [](bool condition, const char* message) {
        if (!condition) { spdlog::error("[Smoke Material Graph] {}",message); }
        return condition;
    };
    std::error_code pathError;
    if (!expect(std::filesystem::equivalent(scene_.sourcePath().parent_path(),std::filesystem::current_path()/"scene",pathError)
        && !pathError,"Use isolated CTest scene")) { return false; }
    if (!expect(scene_.valid() && !scene_.materials().empty(),"Editable scene required")) { return false; }
    const auto before=scene_.materials()[0];
    sceneSelection_ = SceneSelection{.type=SceneSelectionType::Material,.sceneLifetimeRevision=scene_.sceneGraph().lifetimeRevision(),.index=0};
    materialGraphEditor_.open=true;
    if (!renderFrame() || !expect(viewportPreviewValid_,"Graph canvas and original comparison rendered")) { return false; }
    auto graph=material::defaultMaterialGraph(); graph["nodes"][0]["default"]={.12,.45,.7,1.};
    materialGraphEditor_.replaceGraph(graph);
    // Exercise the actual Apply button with ImGui input, not a production test hook.
    ImRect applyRect;
    const auto graphFrame = [&](ImVec2 mouse, bool down, bool locate = false) {
        auto& io=ImGui::GetIO(); io.AddMousePosEvent(mouse.x,mouse.y);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left,down); io.DeltaTime=1.0f/60.0f;
        ImGui::NewFrame();
        auto* window=ImGui::FindWindowByName("Material Graph");
        if (locate && window) {
            ImGui::FocusWindow(window);
            ImGui::SetNavID(window->GetID("Apply to selected material"),ImGuiNavLayer_Main,window->ID,ImRect());
        }
        ImGui::SetNextWindowPos(ImGui::GetMainViewport()->WorkPos);
        ImGui::SetNextWindowSize({1120,700});
        drawMaterialGraphEditor();
        if (locate && window && GImGui->NavIdIsAlive) { applyRect=ImGui::WindowRectRelToAbs(window,window->NavRectRel[ImGuiNavLayer_Main]); }
        ImGui::Render(); ImGui::UpdatePlatformWindows();
    };
    graphFrame({-100,-100},false);
    graphFrame({-100,-100},false,true);
    if (!expect(applyRect.GetWidth()>0 && applyRect.GetHeight()>0,"Locate real Graph Apply control")) { return false; }
    graphFrame(applyRect.GetCenter(),false); graphFrame(applyRect.GetCenter(),true); graphFrame(applyRect.GetCenter(),false);
    if (!expect(!scene_.materials()[0].valueProgram.empty() && scene_.materials()[0].valueProgram==materialGraphEditor_.compiled().definition.surfaceProgram,"Apply button publishes compiled Graph") ||
        !renderFrame() || !expect(viewportPreviewValid_,"Compiled OpenPBR graph renders")) { return false; }
    const auto after=scene_.materials()[0];
    undoTransform();
    if (!expect(scene::materialPropertiesEqual(scene_.materials()[0],before),"Undo restores original program and parameters")) { return false; }
    redoTransform();
    if (!expect(scene::materialPropertiesEqual(scene_.materials()[0],after),"Redo restores graph program")) { return false; }
    const auto root=std::filesystem::current_path()/"graph";
    if (!expect(materialGraphEditor_.save(root/"Authoring.materialgraph"),"Save graph") ||
        !expect(materialGraphEditor_.load(root/"Authoring.materialgraph"),"Load graph") ||
        !expect(materialGraphEditor_.graph()==graph,"Graph round trip") ||
        !expect(materialGraphEditor_.exportAssets(root/"Authoring.materialdef"),"Export definition and instance")) { return false; }
    auto malformed=graph; malformed["nodes"][0]["default"]={"bad",1,2,3};
    { std::ofstream file(root/"Malformed.materialgraph"); file<<malformed.dump(); }
    if (!expect(!materialGraphEditor_.load(root/"Malformed.materialgraph") && materialGraphEditor_.graph()==graph,"Malformed graph load preserves draft")) { return false; }
    std::string error;
    material::ResolvedMaterialInstance resolved;
    if (!expect(material::MaterialAssetLibrary(root).resolve("asset://Authoring.material",resolved,error),error.c_str()) ||
        !expect(resolved.definition.surfaceProgram==after.valueProgram,"Export uses applied IR") ||
        !expect(scene_.save(error),error.c_str())) { return false; }
    scene::SceneDocument reloaded;
    if (!expect(reloaded.load(scene_.documentPath()),"Reload applied graph scene") ||
        !expect(reloaded.materials()[0].valueProgram==after.valueProgram,"Saved scene preserves graph") ||
        !expect(reloaded.materials()[0].valueParameters==after.valueParameters,"Saved scene preserves instance slots")) { return false; }
    const char* captureDir = std::getenv("METALLIC_SMOKE_TEST_OUTPUT_DIR");
    const auto renderSettled = [&](const char* captureName) -> bool {
        const uint32_t frames = (captureDir && *captureDir) ? 48u : 2u;
        for (uint32_t i = 0; i < frames; ++i) {
            if (!renderFrame()) { return false; }
        }
        if (!expect(viewportPreviewValid_, "Slab graph comparison renders")) { return false; }
        if (captureDir && *captureDir && captureName != nullptr) {
            std::filesystem::create_directories(captureDir);
            if (!exportSmokeMainViewport(std::filesystem::path(captureDir) / captureName)) { return false; }
        }
        return true;
    };
    if (captureDir && *captureDir) {
        materialGraphEditor_.open = false;
        setEnvironmentPath("Asset/LookDev/WhiteStudio02/white_studio_02_4k.exr");
        auto env = renderWorld_.environment();
        env.intensity = 0.924192f;
        env.rotationDegrees = 270.0f;
        renderWorld_.setEnvironment(env);
        auto lighting = renderWorld_.lighting();
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        renderWorld_.setLighting(lighting);
    }
    graph = material::defaultMaterialGraph(true); graph["nodes"][0]["default"] = {.7, .15, .05, 0.};
    materialGraphEditor_.replaceGraph(graph);
    if (!expect(materialGraphEditor_.compile(), materialGraphEditor_.status().c_str()) ||
        !expect(applyMaterialGraph(0, materialGraphEditor_.compiled()), "Apply physical dielectric Slab graph") ||
        !renderSettled("slab_01_dielectric.ppm")) { return false; }
    // Dual-Slab Clearcoat Layer over anisotropic gold with an independent bottom normal basis.
    if (captureDir && *captureDir) {
        auto layered = material::defaultMaterialGraph(true);
        auto coat = material::makeMaterialGraphNode("Slab", 4);
        coat["inputs"]["diffuseAlbedo"] = nlohmann::json::array({0.0, 0.0, 0.0, 0.0});
        coat["inputs"]["f0"] = nlohmann::json::array({0.04, 0.04, 0.04, 0.0});
        coat["inputs"]["f90"] = nlohmann::json::array({1.0, 1.0, 1.0, 0.0});
        coat["inputs"]["roughness"] = 0.06;
        coat["inputs"]["opticalDepth"] = nlohmann::json::array({0.12, 0.04, 0.01, 0.0});
        auto& gold = layered["nodes"][1];
        gold["inputs"]["diffuseAlbedo"] = nlohmann::json::array({0.0, 0.0, 0.0, 0.0});
        gold["inputs"]["f0"] = nlohmann::json::array({1.0, 0.77, 0.34, 0.0});
        gold["inputs"]["f90"] = nlohmann::json::array({1.0, 0.94, 0.82, 0.0});
        gold["inputs"]["roughness"] = 0.32;
        gold["inputs"]["anisotropy"] = 0.72;
        gold["inputs"]["normalTS"] = nlohmann::json::array({0.25, -0.15, 0.9565, 0.0});
        auto layerNode = material::makeMaterialGraphNode("Layer", 5);
        layerNode["inputs"]["a"] = {{"node", 4}};
        layerNode["inputs"]["b"] = {{"node", 2}};
        layered["nodes"].push_back(coat);
        layered["nodes"].push_back(layerNode);
        layered["nodes"][2]["inputs"]["surface"] = {{"node", 5}};
        materialGraphEditor_.replaceGraph(layered);
        if (!expect(materialGraphEditor_.compile(), materialGraphEditor_.status().c_str()) ||
            !expect(applyMaterialGraph(0, materialGraphEditor_.compiled()), "Apply Clearcoat-Gold DualSlab Layer graph") ||
            !renderSettled("slab_02_clearcoat_gold.ppm")) { return false; }
    }
    // Dual-Slab Horizontal Mix: Charlie velvet fuzz + glossy ceramic.
    if (captureDir && *captureDir) {
        auto mixed = material::defaultMaterialGraph(true);
        auto& velvet = mixed["nodes"][1];
        velvet["inputs"]["diffuseAlbedo"] = nlohmann::json::array({0.14, 0.02, 0.07, 0.0});
        velvet["inputs"]["f0"] = nlohmann::json::array({0.02, 0.02, 0.02, 0.0});
        velvet["inputs"]["roughness"] = 0.75;
        velvet["inputs"]["fuzzWeight"] = 0.9;
        velvet["inputs"]["fuzzColor"] = nlohmann::json::array({0.85, 0.35, 0.6, 0.0});
        velvet["inputs"]["fuzzRoughness"] = 0.45;
        auto ceramic = material::makeMaterialGraphNode("Slab", 4);
        ceramic["inputs"]["diffuseAlbedo"] = nlohmann::json::array({0.85, 0.85, 0.82, 0.0});
        ceramic["inputs"]["f0"] = nlohmann::json::array({0.05, 0.05, 0.05, 0.0});
        ceramic["inputs"]["roughness"] = 0.12;
        auto mixNode = material::makeMaterialGraphNode("Mix", 5);
        mixNode["inputs"]["a"] = {{"node", 2}};
        mixNode["inputs"]["b"] = {{"node", 4}};
        mixNode["inputs"]["weight"] = 0.35;
        mixed["nodes"].push_back(ceramic);
        mixed["nodes"].push_back(mixNode);
        mixed["nodes"][2]["inputs"]["surface"] = {{"node", 5}};
        materialGraphEditor_.replaceGraph(mixed);
        if (!expect(materialGraphEditor_.compile(), materialGraphEditor_.status().c_str()) ||
            !expect(applyMaterialGraph(0, materialGraphEditor_.compiled()), "Apply Velvet-Ceramic DualSlab Mix graph") ||
            !renderSettled("slab_03_velvet_mix.ppm")) { return false; }
    }
    // P1 GPU verification: high parameter slots (8 & 12) + custom0 bindless texture + hardware SampleLevel.
    {
        auto p1Graph = material::defaultMaterialGraph(true);
        p1Graph["nodes"][0]["slot"] = 8;
        p1Graph["nodes"][0]["name"] = "Checker Tint";
        p1Graph["nodes"][0]["paramType"] = "color";
        p1Graph["nodes"][0]["default"] = nlohmann::json::array({1.0, 0.72, 0.32, 1.0});
        auto roughParam = material::makeMaterialGraphNode("Parameter", 4);
        roughParam["slot"] = 12;
        roughParam["name"] = "Surface Roughness";
        roughParam["paramType"] = "scalar";
        roughParam["min"] = 0.05;
        roughParam["max"] = 0.95;
        roughParam["default"] = nlohmann::json::array({0.22, 0.22, 0.22, 0.22});
        auto customTex = material::makeMaterialGraphNode("Texture", 5);
        customTex["texture"] = "custom0";
        customTex["footprint"] = "RayCone";
        auto mulNode = material::makeMaterialGraphNode("Math", 6);
        mulNode["operation"] = "multiply";
        mulNode["inputs"]["a"] = {{"node", 1}};
        mulNode["inputs"]["b"] = {{"node", 5}};
        p1Graph["nodes"].push_back(roughParam);
        p1Graph["nodes"].push_back(customTex);
        p1Graph["nodes"].push_back(mulNode);
        p1Graph["nodes"][1]["inputs"]["diffuseAlbedo"] = {{"node", 6}};
        p1Graph["nodes"][1]["inputs"]["roughness"] = {{"node", 4}};
        materialGraphEditor_.replaceGraph(p1Graph);
        if (!expect(materialGraphEditor_.compile(), materialGraphEditor_.status().c_str())) { return false; }
        // Write a 64x64 uncompressed 24-bit TGA checkerboard to exercise asset:// customTexture0 + hardware sampler.
        {
            constexpr uint16_t kSize = 64;
            std::vector<uint8_t> tga(18 + kSize * kSize * 3, 0);
            tga[2] = 2; // uncompressed true-color
            tga[12] = static_cast<uint8_t>(kSize & 0xFF);
            tga[13] = static_cast<uint8_t>((kSize >> 8) & 0xFF);
            tga[14] = static_cast<uint8_t>(kSize & 0xFF);
            tga[15] = static_cast<uint8_t>((kSize >> 8) & 0xFF);
            tga[16] = 24;
            for (uint32_t y = 0; y < kSize; ++y) {
                for (uint32_t x = 0; x < kSize; ++x) {
                    const bool tile = (((x / 8u) + (y / 8u)) & 1u) != 0u;
                    const size_t offset = 18u + (y * kSize + x) * 3u;
                    // TGA stores BGR order: bright white vs deep cyan-blue tile.
                    tga[offset + 0] = tile ? 245u : 220u; // B
                    tga[offset + 1] = tile ? 245u : 120u; // G
                    tga[offset + 2] = tile ? 245u : 35u;  // R
                }
            }
            std::ofstream file(root / "CustomChecker.tga", std::ios::binary | std::ios::trunc);
            file.write(reinterpret_cast<const char*>(tga.data()), static_cast<std::streamsize>(tga.size()));
        }
        const auto p1DefPath = root / "P1Custom.materialdef";
        {
            std::ofstream defFile(p1DefPath, std::ios::binary | std::ios::trunc);
            defFile << material::serializeMaterialDefinition(materialGraphEditor_.compiled().definition);
        }
        material::MaterialInstance p1Inst;
        p1Inst.definition = "asset://P1Custom.materialdef";
        p1Inst.resources["customTexture0"] = {{"uri", "asset://CustomChecker.tga"}, {"colorSpace", "srgb"}};
        material::MaterialAssetLibrary p1Lib(root);
        if (!expect(p1Lib.save("asset://P1Custom.material", p1Inst, error), error.c_str()) ||
            !expect(scene_.setMaterialAsset(0, "asset://P1Custom.material", root, error), error.c_str())) { return false; }
        notifySceneMaterialsChanged(false);
        if (!expect(scene_.materials()[0].customTextures[0].textureIndex >= 0, "customTexture0 bound in scene") ||
            !expect(scene_.materials()[0].valueParameterMetadata.size() == 2u, "Named parameter metadata preserved") ||
            !renderSettled("slab_04_p1_custom_tex.ppm")) { return false; }
    }
    // P2 GPU verification: 3-Slab tree Layer(Clearcoat, Mix(AnisoGold, Velvet, custom0.r)) + per-program cache reuse.
    {
        auto p2Graph = material::defaultMaterialGraph(true);
        auto& gold = p2Graph["nodes"][1];
        gold["inputs"]["diffuseAlbedo"] = nlohmann::json::array({0.0, 0.0, 0.0, 0.0});
        gold["inputs"]["f0"] = nlohmann::json::array({1.0, 0.77, 0.34, 0.0});
        gold["inputs"]["f90"] = nlohmann::json::array({1.0, 0.94, 0.82, 0.0});
        gold["inputs"]["roughness"] = 0.24;
        gold["inputs"]["anisotropy"] = 0.65;
        auto velvet = material::makeMaterialGraphNode("Slab", 4);
        velvet["inputs"]["diffuseAlbedo"] = nlohmann::json::array({0.14, 0.02, 0.09, 0.0});
        velvet["inputs"]["f0"] = nlohmann::json::array({0.02, 0.02, 0.02, 0.0});
        velvet["inputs"]["roughness"] = 0.78;
        velvet["inputs"]["fuzzWeight"] = 0.9;
        velvet["inputs"]["fuzzColor"] = nlohmann::json::array({0.9, 0.38, 0.65, 0.0});
        velvet["inputs"]["fuzzRoughness"] = 0.45;
        auto coat = material::makeMaterialGraphNode("Slab", 5);
        coat["inputs"]["diffuseAlbedo"] = nlohmann::json::array({0.0, 0.0, 0.0, 0.0});
        coat["inputs"]["f0"] = nlohmann::json::array({0.04, 0.04, 0.04, 0.0});
        coat["inputs"]["f90"] = nlohmann::json::array({1.0, 1.0, 1.0, 0.0});
        coat["inputs"]["roughness"] = 0.05;
        coat["inputs"]["opticalDepth"] = nlohmann::json::array({0.08, 0.03, 0.01, 0.0});
        auto maskTex = material::makeMaterialGraphNode("Texture", 6);
        maskTex["texture"] = "custom0";
        maskTex["footprint"] = "RayCone";
        auto maskRed = material::makeMaterialGraphNode("Swizzle", 7);
        maskRed["components"] = "xxxx";
        maskRed["inputs"]["value"] = {{"node", 6}};
        auto mixNode = material::makeMaterialGraphNode("Mix", 8);
        mixNode["inputs"]["a"] = {{"node", 2}};
        mixNode["inputs"]["b"] = {{"node", 4}};
        mixNode["inputs"]["weight"] = {{"node", 7}};
        auto layerNode = material::makeMaterialGraphNode("Layer", 9);
        layerNode["inputs"]["a"] = {{"node", 5}};
        layerNode["inputs"]["b"] = {{"node", 8}};
        p2Graph["nodes"].push_back(velvet);
        p2Graph["nodes"].push_back(coat);
        p2Graph["nodes"].push_back(maskTex);
        p2Graph["nodes"].push_back(maskRed);
        p2Graph["nodes"].push_back(mixNode);
        p2Graph["nodes"].push_back(layerNode);
        p2Graph["nodes"][2]["inputs"]["surface"] = {{"node", 9}};
        materialGraphEditor_.replaceGraph(p2Graph);
        if (!expect(materialGraphEditor_.compile(), materialGraphEditor_.status().c_str()) ||
            !expect(materialGraphEditor_.compiled().reflection["closureRecords"] == 3, "3-Slab reflection count") ||
            !expect(materialGraphEditor_.compiled().reflection["reduced"] == true, "3-Slab marked reduced") ||
            !expect(applyMaterialGraph(0, materialGraphEditor_.compiled()), "Apply 3-Slab Clearcoat over Gold/Velvet Mix") ||
            !renderSettled("slab_05_p2_3slab_tree.ppm")) { return false; }
        // Verify per-program programKey invariance & Deferred closureProgramCache_ reuse by restoring the first Slab graph.
        auto firstSlab = material::defaultMaterialGraph(true);
        firstSlab["nodes"][0]["default"] = {.7, .15, .05, 0.};
        materialGraphEditor_.replaceGraph(firstSlab);
        if (!expect(materialGraphEditor_.compile(), materialGraphEditor_.status().c_str()) ||
            !expect(applyMaterialGraph(0, materialGraphEditor_.compiled()), "Restore first Slab graph for cache hit check") ||
            !renderFrame() || !expect(viewportPreviewValid_, "Cached Slab graph renders cleanly")) { return false; }
    }
    // P3 GPU verification: procedural Noise2D + Smoothstep copper-patina Mix + bidirectional source graph round-trip.
    {
        auto p3Graph = material::defaultMaterialGraph(true);
        auto& copper = p3Graph["nodes"][1];
        copper["inputs"]["diffuseAlbedo"] = nlohmann::json::array({0.0, 0.0, 0.0, 0.0});
        copper["inputs"]["f0"] = nlohmann::json::array({0.95, 0.64, 0.54, 0.0});
        copper["inputs"]["f90"] = nlohmann::json::array({1.0, 0.88, 0.82, 0.0});
        copper["inputs"]["roughness"] = 0.22;
        copper["inputs"]["anisotropy"] = 0.45;
        auto patina = material::makeMaterialGraphNode("Slab", 4);
        patina["inputs"]["diffuseAlbedo"] = nlohmann::json::array({0.14, 0.48, 0.40, 0.0});
        patina["inputs"]["f0"] = nlohmann::json::array({0.03, 0.03, 0.03, 0.0});
        patina["inputs"]["roughness"] = 0.82;
        patina["inputs"]["fuzzWeight"] = 0.35;
        patina["inputs"]["fuzzColor"] = nlohmann::json::array({0.45, 0.72, 0.64, 0.0});
        patina["inputs"]["fuzzRoughness"] = 0.6;
        auto noiseScale = material::makeMaterialGraphNode("Parameter", 5);
        noiseScale["slot"] = 4;
        noiseScale["name"] = "Patina Scale";
        noiseScale["paramType"] = "scalar";
        noiseScale["min"] = 1.0;
        noiseScale["max"] = 32.0;
        noiseScale["default"] = nlohmann::json::array({12.0, 12.0, 12.0, 12.0});
        auto noise = material::makeMaterialGraphNode("Noise2D", 6);
        noise["inputs"]["scale"] = {{"node", 5}};
        auto smooth = material::makeMaterialGraphNode("Math", 7);
        smooth["operation"] = "smoothstep";
        smooth["inputs"]["a"] = 0.35;
        smooth["inputs"]["b"] = 0.65;
        smooth["inputs"]["t"] = {{"node", 6}};
        auto mixNode = material::makeMaterialGraphNode("Mix", 8);
        mixNode["inputs"]["a"] = {{"node", 2}};
        mixNode["inputs"]["b"] = {{"node", 4}};
        mixNode["inputs"]["weight"] = {{"node", 7}};
        p3Graph["nodes"].push_back(patina);
        p3Graph["nodes"].push_back(noiseScale);
        p3Graph["nodes"].push_back(noise);
        p3Graph["nodes"].push_back(smooth);
        p3Graph["nodes"].push_back(mixNode);
        p3Graph["nodes"][2]["inputs"]["surface"] = {{"node", 8}};
        materialGraphEditor_.replaceGraph(p3Graph);
        if (!expect(materialGraphEditor_.compile(), materialGraphEditor_.status().c_str()) ||
            !expect(applyMaterialGraph(0, materialGraphEditor_.compiled()), "Apply P3 procedural Noise2D patina graph") ||
            !expect(!scene_.materials()[0].materialGraphSource.empty(), "Applied material stores source graph") ||
            !expect(materialGraphEditor_.loadFromJson(nlohmann::json::parse(scene_.materials()[0].materialGraphSource), "Material 0"),
                "Bidirectional restore from scene materialGraphSource") ||
            !expect(materialGraphEditor_.graph() == p3Graph, "Restored graph matches authored source") ||
            !renderSettled("slab_06_p3_procedural_patina.ppm")) { return false; }
    }
    graph["nodes"][2]["inputs"]["surface"]={{"node",1}};
    materialGraphEditor_.replaceGraph(graph);
    if (!expect(!materialGraphEditor_.compile(),"Invalid graph fails without replacing live scene") ||
        !renderFrame() || !expect(viewportPreviewValid_,"Last good scene remains renderable")) { return false; }
    spdlog::info("[Smoke Material Graph] Passed canvas draw, real Apply click, OpenPBR/Slab apply, undo/redo, graph/asset/scene round trip, invalid-load and failed-compile recovery");
    return true;
}
} // namespace metallic
