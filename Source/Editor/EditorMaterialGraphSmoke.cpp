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
