#include "Editor/EditorMaterialGraph.h"
#include "Editor/EditorApplication.h"
#include "Runtime/Render/Material/MaterialValueProgram.h"
#include "imgui.h"
#include "imnodes.h"
#include <algorithm>
#include <fstream>
#include <cmath>
#ifdef _WIN32
#include <windows.h>
#endif

namespace metallic {
namespace {
using Json = nlohmann::json;
const material::MaterialGraphNodeDesc& descriptor(const Json& node)
{
    const auto& kinds = material::materialGraphNodes();
    return *std::find_if(kinds.begin(), kinds.end(), [&](const auto& d) { return d.kind == node["kind"].get<std::string>(); });
}
std::vector<std::string> nodeInputNames(const Json& node)
{
    if (node.value("kind", std::string{}) == "CustomClosure") {
        if (const auto registered = render::findCustomSurfaceClosure(node.value("closure", std::string("OrenNayar")))) {
            std::vector<std::string> names;
            names.reserve(registered->inputs.size());
            for (const auto& input : registered->inputs) { names.push_back(input.name); }
            return names;
        }
    }
    return descriptor(node).inputs;
}
Json defaultInputValue(const Json& node, const std::string& inputName)
{
    if (node.value("kind", std::string{}) == "CustomClosure") {
        if (const auto registered = render::findCustomSurfaceClosure(node.value("closure", std::string("OrenNayar")))) {
            for (const auto& input : registered->inputs) {
                if (input.name == inputName) {
                    return input.isScalar
                        ? Json(input.defaultValue[0])
                        : Json::array({input.defaultValue[0], input.defaultValue[1], input.defaultValue[2], input.defaultValue[3]});
                }
            }
        }
    }
    return material::makeMaterialGraphNode(node["kind"].get<std::string>(), node["id"].get<uint32_t>())["inputs"][inputName];
}
bool editValue(const char* label, Json& value)
{
    if (!value.is_number() && !value.is_array()) { ImGui::TextDisabled("%s: input expression", label); return false; }
    if (value.is_array() && value.size() != 4) { return false; }
    float values[4];
    for (int i = 0; i < 4; ++i) { values[i] = value.is_array() ? value[i].get<float>() : value.get<float>(); }
    if (!ImGui::DragFloat4(label, values, .005f, 0, 0, "%.3f")) { return false; }
    value = Json::array({values[0],values[1],values[2],values[3]}); return true;
}
void combo(const char* label, Json& value, std::initializer_list<const char*> options)
{
    const auto current = value.get<std::string>();
    if (ImGui::BeginCombo(label, current.c_str())) {
        for (const auto* option : options) { if (ImGui::Selectable(option, current == option)) { value = option; } }
        ImGui::EndCombo();
    }
}
void writeFile(const std::filesystem::path& path, const std::string& contents)
{
    if (!path.parent_path().empty()) { std::filesystem::create_directories(path.parent_path()); }
    auto temporary = path; temporary += ".tmp";
    std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
    file << contents; file.close();
    if (!file) { throw std::runtime_error("Cannot write " + path.string()); }
#ifdef _WIN32
    if (!MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        throw std::runtime_error("Cannot replace " + path.string());
    }
#else
    std::filesystem::rename(temporary, path);
#endif
}
} // namespace

bool EditorApplication::applyMaterialGraph(int32_t materialIndex, const material::CompiledMaterialFrontend& compiled)
{
    return applyMaterialGraphBatch(std::span<const int32_t>(&materialIndex, 1), compiled);
}

bool EditorApplication::applyMaterialGraphBatch(std::span<const int32_t> materialIndices,
    const material::CompiledMaterialFrontend& compiled)
{
    if (materialIndices.empty()) { return false; }
    finishActiveInspectorPropertyTransaction();
    std::vector<int32_t> uniqueIndices;
    uniqueIndices.reserve(materialIndices.size());
    for (int32_t idx : materialIndices) {
        if (idx < 0 || static_cast<size_t>(idx) >= scene_.materials().size()) {
            sceneStatus_ = "Material Graph: Material[" + std::to_string(idx) + "] is out of range.";
            return false;
        }
        if (std::find(uniqueIndices.begin(), uniqueIndices.end(), idx) == uniqueIndices.end()) {
            uniqueIndices.push_back(idx);
        }
    }
    std::vector<scene::RenderMaterial> candidates(scene_.materials().begin(), scene_.materials().end());
    std::vector<MaterialEditValue> beforeEntries;
    std::vector<MaterialEditValue> afterEntries;
    beforeEntries.reserve(uniqueIndices.size());
    afterEntries.reserve(uniqueIndices.size());
    for (int32_t idx : uniqueIndices) {
        const auto& before = scene_.materials()[idx];
        scene::RenderMaterial after;
        std::string buildError;
        if (!material::buildAppliedMaterialProperties(before, compiled, after, buildError)) {
            sceneStatus_ = "Material Graph rejected Material[" + std::to_string(idx) + "] '" + before.name + "': " + buildError;
            return false;
        }
        candidates[idx] = after;
        beforeEntries.push_back(MaterialEditValue{idx, before});
        afterEntries.push_back(MaterialEditValue{idx, std::move(after)});
    }
    std::string diagnostics;
    if (!render::MaterialValueProgramSet::create(candidates, diagnostics)) {
        sceneStatus_ = "Material Graph: " + diagnostics;
        return false;
    }
    if (uniqueIndices.size() == 1) {
        if (!applySceneEditValue(scene::kNullSceneEntity, afterEntries.front())) {
            sceneStatus_ = "Material Graph rejected: use a lit opaque/MASK/BLEND material without incompatible transmission. " + scene_.documentWarning();
            return false;
        }
        pushSceneEditCommand(scene::kNullSceneEntity, scene_.sceneGraph().lifetimeRevision(),
            beforeEntries.front(), afterEntries.front());
        sceneStatus_ = "Applied Material Graph to " + beforeEntries.front().properties.name + ". Ctrl+Z to undo; Ctrl+S to save scene.";
        return true;
    }
    if (!applySceneEditValue(scene::kNullSceneEntity, MaterialBatchEditValue{afterEntries})) {
        sceneStatus_ = "Material Graph batch apply rejected; zero materials changed. " + scene_.documentWarning();
        return false;
    }
    pushSceneEditCommand(scene::kNullSceneEntity, scene_.sceneGraph().lifetimeRevision(),
        MaterialBatchEditValue{beforeEntries}, MaterialBatchEditValue{afterEntries});
    sceneStatus_ = "Applied Material Graph to " + std::to_string(uniqueIndices.size()) +
        " materials. Ctrl+Z to undo all atomically; Ctrl+S to save scene.";
    return true;
}

void EditorApplication::drawMaterialGraphEditor()
{
    const auto selected = selectedMaterialIndices();
    std::string targetLabel;
    const char* name = nullptr;
    std::string_view targetGraphSource{};
    if (selected.size() == 1) {
        targetLabel = scene_.materials()[selected.front()].name;
        name = targetLabel.c_str();
        targetGraphSource = scene_.materials()[selected.front()].materialGraphSource;
    } else if (selected.size() > 1) {
        targetLabel = std::to_string(selected.size()) + " materials (" +
            scene_.materials()[selected.front()].name + ", ...)";
        name = targetLabel.c_str();
    }
    if (materialGraphEditor_.draw(name, targetGraphSource, selected.size())) {
        applyMaterialGraphBatch(selected, materialGraphEditor_.compiled());
        materialGraphEditor_.setStatus(sceneStatus_);
    }
}

void EditorMaterialGraph::shutdown()
{
    if (context_) { ImNodes::DestroyContext(context_); context_ = nullptr; }
}

void EditorMaterialGraph::replaceGraph(Json graph)
{
    graph_ = std::move(graph); restorePositions_ = true; selected_ = 0; editStart_.reset();
}

bool EditorMaterialGraph::compile()
{
    std::string error;
    Json defaults = Json::object();
    for (const auto& node : graph_["nodes"]) {
        if (node["kind"] == "Parameter") { defaults[std::to_string(node["slot"].get<int>())] = node["default"]; }
    }
    const bool valid = textMode_
        ? material::compileSlangMaterial(source_.data(), defaults, compiled_, error)
        : material::compileMaterialGraph(graph_, compiled_, error);
    status_ = valid ? "Compiled successfully. Apply to preview or export assets." : error;
    return valid;
}

bool EditorMaterialGraph::loadFromJson(const Json& inputGraph, std::string_view label)
{
    try {
        auto graph = inputGraph;
        // Allow incomplete links during authoring, but validate the editor's structural data.
        if (!graph.is_object() || graph.at("type") != "Metallic.MaterialGraph" || graph.at("version") != 1 ||
            !graph.at("nodes").is_array() || !graph.at("output").is_number_integer()) {
            throw std::runtime_error("Invalid graph document");
        }
        if (graph["nodes"].size() > 128) {
            const auto& overflow = graph["nodes"][128];
            std::string detail = "index 128";
            if (overflow.is_object() && overflow.contains("id") && overflow["id"].is_number_integer()) {
                detail += " (node #" + std::to_string(overflow["id"].get<int64_t>()) + ")";
            }
            throw std::runtime_error("MaterialGraph allows at most 128 nodes (got " +
                std::to_string(graph["nodes"].size()) + "; first overflow at " + detail + ")");
        }
        const auto validateValue = [](const Json& value) {
            const auto number = [](const Json& v) { return v.is_number() && std::isfinite(v.get<float>()) && std::abs(v.get<float>()) <= 1e6f; };
            if (number(value)) { return; }
            if (value.is_array() && value.size() == 4 && std::all_of(value.begin(),value.end(),number)) { return; }
            throw std::runtime_error("Expected a finite scalar or float4 literal");
        };
        std::vector<int> ids;
        for (auto& node : graph["nodes"]) {
            const int id = node.at("id").get<int>();
            if (id <= 0 || id > 100000 || std::find(ids.begin(),ids.end(),id) != ids.end()) { throw std::runtime_error("Invalid node ID"); }
            ids.push_back(id);
            auto prototype = material::makeMaterialGraphNode(node.at("kind").get<std::string>(), id);
            if (!node.at("inputs").is_object() || node.at("position").size() != 2) { throw std::runtime_error("Invalid node properties"); }
            for (const auto& coordinate : node["position"]) {
                if (!coordinate.is_number() || !std::isfinite(coordinate.get<float>())) { throw std::runtime_error("Invalid position"); }
            }
            // Every property used by the inspector must have the prototype's shape.
            for (const auto& [key,value] : prototype.items()) {
                if (!node.contains(key)) {
                    if ((node["kind"] == "Parameter" && (key == "name" || key == "paramType" || key == "min" || key == "max")) ||
                        (node["kind"] == "Output" && (key == "alphaMode" || key == "thinFabricGrazing" || key == "thinFabricDenier"))) {
                        node[key] = value;
                    } else {
                        throw std::runtime_error("Missing node property " + key);
                    }
                } else if (value.is_string() && !node[key].is_string()) {
                    throw std::runtime_error("Invalid node property " + key);
                } else if (value.is_number() && !node[key].is_number()) {
                    throw std::runtime_error("Invalid node property " + key);
                }
            }
            if (node["kind"] == "CustomClosure") {
                const auto closureName = node.value("closure", std::string{});
                const auto registered = render::findCustomSurfaceClosure(closureName);
                if (!registered) { throw std::runtime_error("Unknown custom closure '" + closureName + "'"); }
                for (const auto& inputDesc : registered->inputs) {
                    if (!node["inputs"].contains(inputDesc.name)) {
                        node["inputs"][inputDesc.name] = inputDesc.isScalar
                            ? Json(inputDesc.defaultValue[0])
                            : Json::array({inputDesc.defaultValue[0], inputDesc.defaultValue[1], inputDesc.defaultValue[2], inputDesc.defaultValue[3]});
                    }
                    const auto& value = node["inputs"][inputDesc.name];
                    if (!value.is_object()) { validateValue(value); }
                    else if (value.contains("node") && (!value["node"].is_number_integer() || value["node"] < 1 || value["node"] > 100000)) {
                        throw std::runtime_error("Invalid link ID");
                    }
                }
            } else {
                for (const auto& input : descriptor(prototype).inputs) {
                    if (!node["inputs"].contains(input)) {
                        if (node["kind"] == "Slab") {
                            if (input == "diffuseAlbedo" && node["inputs"].contains("reflectance")) {
                                node["inputs"]["diffuseAlbedo"] = node["inputs"]["reflectance"];
                                node["inputs"].erase("reflectance");
                                node["inputs"]["f0"] = Json::array({0., 0., 0., 0.});
                                node["inputs"]["f90"] = Json::array({0., 0., 0., 0.});
                                node["inputs"]["roughness"] = 1.0;
                            } else {
                                node["inputs"][input] = prototype["inputs"][input];
                            }
                        } else if (node["kind"] == "OpenPBR") {
                            node["inputs"][input] = prototype["inputs"][input];
                        } else {
                            throw std::runtime_error("Missing input " + input);
                        }
                    }
                    const auto& value=node["inputs"][input];
                    if (!value.is_object()) { validateValue(value); }
                    else if (value.contains("node") && (!value["node"].is_number_integer() || value["node"] < 1 || value["node"] > 100000)) {
                        throw std::runtime_error("Invalid link ID");
                    }
                }
            }
            if (node["kind"] == "Parameter" && (!node["slot"].is_number_integer() || node["slot"] < 0 || node["slot"] >= static_cast<int>(scene::kMaterialValueParameterSlots))) { throw std::runtime_error("Invalid parameter slot"); }
            if (node["kind"] == "Output") {
                const auto alphaMode = node.value("alphaMode", std::string("auto"));
                if (alphaMode != "auto" && alphaMode != "opaque" && alphaMode != "mask" && alphaMode != "blend") {
                    throw std::runtime_error("Invalid Output alphaMode");
                }
                const float grazing = node.value("thinFabricGrazing", 1.0f);
                const float denier = node.value("thinFabricDenier", 0.0f);
                if (!std::isfinite(grazing) || grazing < 0.0f || grazing > 4.0f ||
                    !std::isfinite(denier) || denier < 0.0f || denier > 120.0f) {
                    throw std::runtime_error("Output thin-fabric grazing/denier out of range");
                }
            }
            if (node["kind"] == "Constant") { validateValue(node["value"]); }
            if (node["kind"] == "Parameter") { validateValue(node["default"]); }
        }
        undo_.push_back(graph_); redo_.clear(); replaceGraph(std::move(graph)); dirty_ = false;
        status_ = "Loaded " + std::string(label); return true;
    } catch (const std::exception& error) { status_ = error.what(); return false; }
}

bool EditorMaterialGraph::load(const std::filesystem::path& path)
{
    try {
        std::ifstream file(path, std::ios::binary);
        if (!file || std::filesystem::file_size(path) > 262144) { throw std::runtime_error("Cannot read graph (256 KiB limit)"); }
        return loadFromJson(Json::parse(file), path.string());
    } catch (const std::exception& error) { status_ = error.what(); return false; }
}

bool EditorMaterialGraph::save(const std::filesystem::path& path)
{
    try { writeFile(path, graph_.dump(2)); dirty_ = false; status_ = "Saved " + path.string(); return true; }
    catch (const std::exception& error) { status_ = error.what(); return false; }
}

bool EditorMaterialGraph::exportAssets(const std::filesystem::path& definitionPath)
{
    if (!compile()) { return false; }
    try {
        material::MaterialInstance instance;
        instance.definition = "asset://" + definitionPath.filename().generic_string();
        auto instancePath = definitionPath; instancePath.replace_extension(".material");
        auto reflectionPath = definitionPath; reflectionPath.replace_extension(".reflection.json");
        writeFile(definitionPath, material::serializeMaterialDefinition(compiled_.definition));
        writeFile(instancePath, material::serializeMaterialInstance(instance));
        writeFile(reflectionPath, compiled_.reflection.dump(2));
        if (textMode_) { auto sourcePath = definitionPath; sourcePath.replace_extension(".material.slang"); writeFile(sourcePath,source_.data()); }
        status_ = "Exported definition, instance and reflection: " + definitionPath.string(); return true;
    } catch (const std::exception& error) { status_ = error.what(); return false; }
}

void EditorMaterialGraph::properties()
{
    auto node = std::find_if(graph_["nodes"].begin(),graph_["nodes"].end(),[&](const auto& n) { return n["id"] == selected_; });
    if (node == graph_["nodes"].end()) { ImGui::TextWrapped("Select a node to edit its inputs. Drag pins to connect nodes."); return; }
    auto& n = *node;
    const auto kind = n["kind"].get<std::string>();
    ImGui::Text("%s #%d", kind.c_str(), selected_);
    if (kind == "Output") {
        if (ImGui::Button("Use as graph output")) { graph_["output"] = selected_; }
        if (!n.contains("alphaMode") || !n["alphaMode"].is_string()) { n["alphaMode"] = "auto"; }
        if (!n.contains("thinFabricGrazing") || !n["thinFabricGrazing"].is_number()) { n["thinFabricGrazing"] = 1.0; }
        if (!n.contains("thinFabricDenier") || !n["thinFabricDenier"].is_number()) { n["thinFabricDenier"] = 0.0; }
        combo("Alpha mode", n["alphaMode"], {"auto", "opaque", "mask", "blend"});
        const bool isBlend = n["alphaMode"] == "blend";
        const auto drawThinFabricControls = [&]() {
            const auto preset = [&](const char* label, float grazing, float denier) {
                if (ImGui::SmallButton(label)) {
                    n["alphaMode"] = "blend";
                    n["thinFabricGrazing"] = grazing;
                    n["thinFabricDenier"] = denier;
                }
            };
            preset("Auto", 1.0f, 0.0f); ImGui::SameLine();
            preset("White Veil", 0.25f, 0.0f); ImGui::SameLine();
            preset("15D", 0.75f, 15.0f); ImGui::SameLine();
            preset("30D", 1.0f, 30.0f); ImGui::SameLine();
            preset("80D", 1.5f, 80.0f);
            float grazing = n["thinFabricGrazing"].get<float>();
            if (ImGui::SliderFloat("Grazing opacity", &grazing, 0.0f, 4.0f, "%.2f")) {
                n["thinFabricGrazing"] = grazing;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Porous-weave grazing Fresnel strength [0..4]. 0 = flat alpha, 1 = physical default.");
            }
            float denier = n["thinFabricDenier"].get<float>();
            if (ImGui::SliderFloat("Fabric denier (D)", &denier, 0.0f, 120.0f, "%.0f D")) {
                n["thinFabricDenier"] = denier;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("0 D = auto from texture alpha. 15D = ultra-sheer, 30D = classic sheer, 80D = dense velvet tights.");
            }
        };
        if (isBlend) {
            ImGui::SeparatorText("Thin Fabric (ALPHA_BLEND)");
            drawThinFabricControls();
        } else if (ImGui::TreeNode("Thin Fabric (ALPHA_BLEND)")) {
            drawThinFabricControls();
            ImGui::TreePop();
        }
    }
    if (kind == "Constant") { editValue("Value", n["value"]); }
    if (kind == "Parameter") {
        int slot = n["slot"].get<int>();
        if (ImGui::SliderInt("Slot", &slot, 0, static_cast<int>(scene::kMaterialValueParameterSlots) - 1)) { n["slot"] = slot; }
        std::array<char, 65> nameBuf{};
        const std::string currentName = n.value("name", std::string{});
        std::copy_n(currentName.begin(), std::min(currentName.size(), nameBuf.size() - 1), nameBuf.begin());
        if (ImGui::InputText("Name", nameBuf.data(), nameBuf.size())) { n["name"] = std::string(nameBuf.data()); }
        if (!n.contains("paramType") || !n["paramType"].is_string()) { n["paramType"] = "vector"; }
        combo("Type", n["paramType"], {"vector", "color", "scalar"});
        const std::string paramType = n["paramType"].get<std::string>();
        if (paramType == "scalar") {
            float minVal = n.value("min", 0.0f);
            float maxVal = n.value("max", 1.0f);
            if (ImGui::DragFloat("Min", &minVal, 0.01f)) { n["min"] = std::min(minVal, maxVal); }
            if (ImGui::DragFloat("Max", &maxVal, 0.01f)) { n["max"] = std::max(minVal, maxVal); }
            float scalarVal = n["default"].is_array() ? n["default"][0].get<float>() : n["default"].get<float>();
            if (ImGui::DragFloat("Default", &scalarVal, 0.01f, n.value("min", 0.0f), n.value("max", 1.0f), "%.3f")) {
                n["default"] = Json::array({scalarVal, scalarVal, scalarVal, scalarVal});
            }
        } else if (paramType == "color") {
            float colorVal[3]{
                n["default"].is_array() ? n["default"][0].get<float>() : n["default"].get<float>(),
                n["default"].is_array() ? n["default"][1].get<float>() : n["default"].get<float>(),
                n["default"].is_array() ? n["default"][2].get<float>() : n["default"].get<float>()};
            if (ImGui::ColorEdit3("Default", colorVal, ImGuiColorEditFlags_Float)) {
                const float alpha = n["default"].is_array() ? n["default"][3].get<float>() : 1.0f;
                n["default"] = Json::array({colorVal[0], colorVal[1], colorVal[2], alpha});
            }
        } else {
            editValue("Default", n["default"]);
        }
        ImGui::TextWrapped("float4 instance input (slots 0..15). Metadata and defaults do not change program identity.");
    }
    if (kind == "Texture") {
        combo("Resource", n["texture"], {"baseColor","metallicRoughness","normal","occlusion","emissive","specular",
            "custom0","custom1","custom2","custom3","custom4","custom5","custom6","custom7"});
        combo("Footprint", n["footprint"], {"RayCone","ExplicitLOD"});
    }
    if (kind == "Swizzle") { combo("Components", n["components"], {"xxxx","yyyy","zzzz","wwww","xyzw","xyzx","xyxy"}); }
    if (kind == "Math") {
        combo("Operation", n["operation"], {
            "add","subtract","multiply","divide","pow","min","max","step","dot","cross","reflect",
            "distance","append","lerp","clamp","smoothstep","select","vec3",
            "sin","cos","sqrt","exp","floor","oneMinus","fract","abs","saturate","normalize","length"});
    }
    if (kind == "CustomClosure") {
        const auto registeredList = render::listCustomSurfaceClosures();
        const std::string currentClosure = n.value("closure", std::string("OrenNayar"));
        if (ImGui::BeginCombo("Closure", currentClosure.c_str())) {
            for (const auto& desc : registeredList) {
                if (ImGui::Selectable(desc.name.c_str(), currentClosure == desc.name)) {
                    n["closure"] = desc.name;
                    Json nextInputs = Json::object();
                    for (const auto& inputDesc : desc.inputs) {
                        nextInputs[inputDesc.name] = inputDesc.isScalar
                            ? Json(inputDesc.defaultValue[0])
                            : Json::array({inputDesc.defaultValue[0], inputDesc.defaultValue[1], inputDesc.defaultValue[2], inputDesc.defaultValue[3]});
                    }
                    n["inputs"] = std::move(nextInputs);
                }
            }
            ImGui::EndCombo();
        }
    }
    for (const auto& input : nodeInputNames(n)) {
        ImGui::PushID(input.c_str());
        auto& value = n["inputs"][input];
        if (value.is_object()) {
            ImGui::TextWrapped("%s: %s", input.c_str(), value.dump().c_str());
            if (ImGui::SmallButton("Disconnect / reset")) { value = defaultInputValue(n, input); }
        } else { editValue(input.c_str(), value); }
        ImGui::PopID();
    }
    if (ImGui::Button("Delete node")) {
        graph_["nodes"].erase(node);
        for (auto& other : graph_["nodes"]) {
            for (auto& [input,value] : other["inputs"].items()) {
                if (value.is_object() && value.value("node",0) == selected_) { value = defaultInputValue(other, input); }
            }
        }
        selected_ = 0;
    }
}

void EditorMaterialGraph::canvas()
{
    auto* previous = ImNodes::GetCurrentContext();
    if (!context_) { context_ = ImNodes::CreateContext(); }
    ImNodes::SetCurrentContext(context_);
    ImNodes::BeginNodeEditor();
    constexpr int kPinStride = 64;
    const unsigned int valuePinColor = IM_COL32(72, 185, 225, 255);
    const unsigned int valuePinHover = IM_COL32(120, 215, 250, 255);
    const unsigned int surfacePinColor = IM_COL32(235, 165, 55, 255);
    const unsigned int surfacePinHover = IM_COL32(255, 200, 100, 255);
    const auto isSurfaceInput = [](const std::string& kind, const std::string& input) {
        return (kind == "Output" && input == "surface") ||
            ((kind == "Mix" || kind == "Layer") && (input == "a" || input == "b"));
    };
    for (const auto& node : graph_["nodes"]) {
        const int id = node["id"];
        if (restorePositions_) { ImNodes::SetNodeGridSpacePos(id, {node["position"][0].get<float>(),node["position"][1].get<float>()}); }
        const auto& desc = descriptor(node);
        ImNodes::BeginNode(id);
        ImNodes::BeginNodeTitleBar();
        if (desc.kind == "Parameter") {
            const std::string paramName = node.value("name", std::string{});
            if (!paramName.empty()) {
                ImGui::Text("Parameter [%d] %s", node.value("slot", 0), paramName.c_str());
            } else {
                ImGui::Text("Parameter [%d] #%d", node.value("slot", 0), id);
            }
        } else if (desc.kind == "Math") {
            ImGui::Text("Math (%s) #%d", node.value("operation", std::string("?")).c_str(), id);
        } else if (desc.kind == "Texture") {
            ImGui::Text("Texture (%s) #%d", node.value("texture", std::string("?")).c_str(), id);
        } else if (desc.kind == "Swizzle") {
            ImGui::Text("Swizzle (.%s) #%d", node.value("components", std::string("xxxx")).c_str(), id);
        } else if (desc.kind == "CustomClosure") {
            ImGui::Text("CustomClosure (%s) #%d", node.value("closure", std::string("OrenNayar")).c_str(), id);
        } else {
            ImGui::Text("%s #%d%s", desc.kind.c_str(), id, graph_["output"] == id ? " [root]" : "");
        }
        ImNodes::EndNodeTitleBar();
        const auto inputs = nodeInputNames(node);
        for (size_t i = 0; i < inputs.size(); ++i) {
            const bool surfPin = isSurfaceInput(desc.kind, inputs[i]);
            ImNodes::PushColorStyle(ImNodesCol_Pin, surfPin ? surfacePinColor : valuePinColor);
            ImNodes::PushColorStyle(ImNodesCol_PinHovered, surfPin ? surfacePinHover : valuePinHover);
            ImNodes::BeginInputAttribute(id * kPinStride + static_cast<int>(i) + 1);
            ImGui::TextUnformatted(inputs[i].c_str()); ImNodes::EndInputAttribute();
            ImNodes::PopColorStyle();
            ImNodes::PopColorStyle();
        }
        if (desc.kind != "Output") {
            ImNodes::PushColorStyle(ImNodesCol_Pin, desc.surface ? surfacePinColor : valuePinColor);
            ImNodes::PushColorStyle(ImNodesCol_PinHovered, desc.surface ? surfacePinHover : valuePinHover);
            ImNodes::BeginOutputAttribute(id * kPinStride); ImGui::TextUnformatted(desc.surface ? "Surface" : "Value (float4)"); ImNodes::EndOutputAttribute();
            ImNodes::PopColorStyle();
            ImNodes::PopColorStyle();
        }
        ImNodes::EndNode();
    }
    for (const auto& node : graph_["nodes"]) {
        const auto inputs = nodeInputNames(node);
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& value = node["inputs"][inputs[i]];
            if (value.is_object() && value.contains("node") && value["node"].is_number_integer()) {
                const int source = value["node"];
                const bool exists = std::any_of(graph_["nodes"].begin(),graph_["nodes"].end(),[&](const auto& n) { return n["id"] == source && n["kind"] != "Output"; });
                const int pin = node["id"].get<int>() * kPinStride + static_cast<int>(i) + 1;
                if (exists) { ImNodes::Link(pin, source * kPinStride, pin); }
            }
        }
    }
    ImNodes::MiniMap(.15f);
    ImNodes::EndNodeEditor();
    if (ImGui::BeginPopupContextWindow("GraphCanvasContext", ImGuiPopupFlags_MouseButtonRight | ImGuiPopupFlags_NoOpenOverItems)) {
        ImGui::TextDisabled("Add node");
        ImGui::Separator();
        const ImVec2 mousePos = ImGui::GetMousePosOnOpeningCurrentPopup();
        const ImVec2 canvasOrigin = ImGui::GetWindowPos();
        const ImVec2 panning = ImNodes::EditorContextGetPanning();
        const float spawnX = mousePos.x - canvasOrigin.x - panning.x;
        const float spawnY = mousePos.y - canvasOrigin.y - panning.y;
        for (const auto& kind : material::materialGraphNodes()) {
            if (graph_["nodes"].size() < 128 && ImGui::MenuItem(kind.kind.c_str())) {
                int id = 1;
                for (const auto& n : graph_["nodes"]) { id = std::max(id, n["id"].get<int>() + 1); }
                if (id <= 100000) {
                    auto created = material::makeMaterialGraphNode(kind.kind, id);
                    created["position"] = {spawnX, spawnY};
                    graph_["nodes"].push_back(std::move(created));
                    selected_ = id;
                    restorePositions_ = true;
                }
            }
        }
        ImGui::EndPopup();
    }
    int start = 0, end = 0;
    if (ImNodes::IsLinkCreated(&start, &end)) {
        if (start % kPinStride != 0) { std::swap(start,end); }
        for (auto& node : graph_["nodes"]) {
            const auto inputs = nodeInputNames(node);
            if (node["id"] == end / kPinStride && end % kPinStride > 0 && size_t(end % kPinStride) <= inputs.size() && start % kPinStride == 0) {
                node["inputs"][inputs[end % kPinStride - 1]] = {{"node",start / kPinStride}};
            }
        }
    }
    const int count = ImNodes::NumSelectedNodes();
    if (count > 0) { std::vector<int> selection(count); ImNodes::GetSelectedNodes(selection.data()); selected_ = selection.front(); }
    for (auto& node : graph_["nodes"]) {
        const auto position = ImNodes::GetNodeGridSpacePos(node["id"].get<int>());
        node["position"] = {position.x,position.y};
    }
    restorePositions_ = false;
    ImNodes::SetCurrentContext(previous);
}

bool EditorMaterialGraph::draw(const char* targetName, std::string_view targetGraphSource, size_t targetCount)
{
    if (!open) { return false; }
    ImGui::SetNextWindowSize({1120,700}, ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Material Graph", &open)) { ImGui::End(); return false; }
    bool apply = false;
    ImGui::InputText("Graph path", path_.data(),path_.size());
    if (ImGui::Button("Save graph")) { save(path_.data()); }
    ImGui::SameLine();
    if (ImGui::Button("Load graph")) { if (dirty_) { ImGui::OpenPopup("Replace unsaved graph?"); } else { load(path_.data()); } }
    ImGui::SameLine();
    ImGui::BeginDisabled(targetGraphSource.empty());
    if (ImGui::Button("Load from material")) {
        try {
            loadFromJson(Json::parse(targetGraphSource), targetName ? targetName : "selected material");
        } catch (const std::exception& err) { status_ = err.what(); }
    }
    ImGui::EndDisabled();
    if (ImGui::BeginPopupModal("Replace unsaved graph?",nullptr,ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextUnformatted("The current graph has unsaved changes.");
        if (ImGui::Button("Load and replace")) { load(path_.data()); ImGui::CloseCurrentPopup(); }
        ImGui::SameLine(); if (ImGui::Button("Cancel")) { ImGui::CloseCurrentPopup(); }
        ImGui::EndPopup();
    }
    ImGui::SameLine();
    if (ImGui::Button("Export assets")) { auto path=std::filesystem::path(path_.data()); path.replace_extension(".materialdef"); exportAssets(path); }
    ImGui::SameLine(); if (ImGui::Button("Compile")) { compile(); }
    ImGui::SameLine(); ImGui::BeginDisabled(targetName == nullptr);
    const char* applyLabel = targetCount > 1
        ? "Apply to selected materials###Apply to selected material"
        : "Apply to selected material";
    if (ImGui::Button(applyLabel) && compile()) { apply = true; }
    ImGui::EndDisabled();
    ImGui::Text("Target: %s%s", targetName ? targetName : "select one or more materials in the Scene Browser", dirty_ ? " | graph modified" : "");
    ImGui::Checkbox("Slang SDK expression profile", &textMode_);
    if (textMode_) {
        ImGui::TextWrapped("Read-only subset: let, float4, Material and SDK functions. No arbitrary Slang modules. Parameter defaults come from graph Parameter nodes.");
        auto sourcePath=std::filesystem::path(path_.data()); sourcePath.replace_extension(".material.slang");
        if (ImGui::Button("Save SDK source")) {
            try { writeFile(sourcePath,source_.data()); status_="Saved "+sourcePath.string(); }
            catch (const std::exception& error) { status_=error.what(); }
        }
        ImGui::SameLine();
        if (ImGui::Button("Load SDK source")) { ImGui::OpenPopup("Replace SDK source?"); }
        if (ImGui::BeginPopupModal("Replace SDK source?",nullptr,ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextWrapped("Replace the text buffer with %s?",sourcePath.string().c_str());
            if (ImGui::Button("Load source")) {
                try {
                    std::ifstream file(sourcePath,std::ios::binary);
                    if (!file || std::filesystem::file_size(sourcePath)>source_.size()-1) { throw std::runtime_error("Cannot read SDK source (16 KiB limit)"); }
                    const std::string source{std::istreambuf_iterator<char>(file),std::istreambuf_iterator<char>()};
                    source_.fill(0); std::copy(source.begin(),source.end(),source_.begin()); status_="Loaded "+sourcePath.string();
                } catch (const std::exception& error) { status_=error.what(); }
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine(); if (ImGui::Button("Cancel")) { ImGui::CloseCurrentPopup(); }
            ImGui::EndPopup();
        }
        ImGui::InputTextMultiline("##SDK",source_.data(),source_.size(),{-1,ImGui::GetContentRegionAvail().y * .65f});
    } else {
        ImGui::BeginDisabled(undo_.empty());
        if (ImGui::Button("Undo graph")) { redo_.push_back(graph_); replaceGraph(undo_.back()); undo_.pop_back(); dirty_=true; }
        ImGui::EndDisabled(); ImGui::SameLine(); ImGui::BeginDisabled(redo_.empty());
        if (ImGui::Button("Redo graph")) { undo_.push_back(graph_); replaceGraph(redo_.back()); redo_.pop_back(); dirty_=true; }
        ImGui::EndDisabled(); ImGui::SameLine();
        const auto before = graph_;
        ImGui::BeginDisabled(graph_["nodes"].size() >= 128);
        if (ImGui::BeginCombo("Add node", "Choose node")) {
            for (const auto& kind : material::materialGraphNodes()) {
                if (ImGui::Selectable(kind.kind.c_str())) {
                    int id = 1; for (const auto& node : graph_["nodes"]) { id = std::max(id,node["id"].get<int>()+1); }
                    if (id <= 100000) { auto node=material::makeMaterialGraphNode(kind.kind,id); node["position"]={120,120}; graph_["nodes"].push_back(node); selected_=id; restorePositions_=true; }
                }
            }
            ImGui::EndCombo();
        }
        ImGui::EndDisabled();
        const float height = std::max(180.0f,ImGui::GetContentRegionAvail().y - 115.0f);
        ImGui::BeginChild("GraphCanvas",{ImGui::GetContentRegionAvail().x * .64f,height},true); canvas(); ImGui::EndChild();
        ImGui::SameLine(); ImGui::BeginChild("NodeProperties",{0,height},true); properties(); ImGui::EndChild();
        if (before != graph_) {
            if (!editStart_) { editStart_=before; }
            redo_.clear(); dirty_=true;
        }
        if (editStart_ && !ImGui::IsMouseDown(ImGuiMouseButton_Left) && !ImGui::IsAnyItemActive()) {
            undo_.push_back(std::move(*editStart_)); editStart_.reset();
            if (undo_.size()>128) { undo_.erase(undo_.begin()); }
        }
    }
    ImGui::TextWrapped("%s", status_.c_str());
    if (ImGui::CollapsingHeader("Last successful compile: resource / feature reflection")) { ImGui::TextWrapped("%s", compiled_.reflection.dump(2).c_str()); }
    ImGui::End(); return apply;
}
} // namespace metallic
