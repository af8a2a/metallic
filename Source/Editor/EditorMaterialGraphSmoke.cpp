#include "Editor/EditorApplication.h"
#include "Runtime/Render/Material/MaterialValueProgram.h"
#include "imgui.h"
#include "imgui_internal.h"
#include <fstream>
#include <spdlog/spdlog.h>

namespace metallic {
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
    graph["nodes"][2]["inputs"]["surface"]={{"node",1}};
    materialGraphEditor_.replaceGraph(graph);
    if (!expect(!materialGraphEditor_.compile(),"Invalid graph fails without replacing live scene") ||
        !renderFrame() || !expect(viewportPreviewValid_,"Last good scene remains renderable")) { return false; }
    spdlog::info("[Smoke Material Graph] Passed canvas draw, real Apply click, OpenPBR/Slab apply, undo/redo, graph/asset/scene round trip, invalid-load and failed-compile recovery");
    return true;
}
} // namespace metallic
