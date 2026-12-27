#include "Editor/EditorMaterialGraph.h"
#include "Editor/EditorApplicationInternal.h"
#include "Runtime/IO/DocumentFile.h"
#include "Runtime/Render/Material/MaterialValueProgram.h"
#include "imgui_internal.h"
#include "imnodes.h"
#include <algorithm>
#include <cmath>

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
    std::string error;
    if (io::writeDocument(path, contents, error) != io::DocumentWrite::Saved) {
        throw std::runtime_error(error);
    }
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
        sceneStatus_ = "Applied Material Graph to " + beforeEntries.front().properties.name + ". Use Undo Scene Edit or Save Scene in the main menu.";
        return true;
    }
    if (!applySceneEditValue(scene::kNullSceneEntity, MaterialBatchEditValue{afterEntries})) {
        sceneStatus_ = "Material Graph batch apply rejected; zero materials changed. " + scene_.documentWarning();
        return false;
    }
    pushSceneEditCommand(scene::kNullSceneEntity, scene_.sceneGraph().lifetimeRevision(),
        MaterialBatchEditValue{beforeEntries}, MaterialBatchEditValue{afterEntries});
    sceneStatus_ = "Applied Material Graph to " + std::to_string(uniqueIndices.size()) +
        " materials. Use Undo Scene Edit for the batch or Save Scene to persist it.";
    return true;
}

void EditorApplication::drawMaterialGraphEditor()
{
    if (!materialGraphEditor_.open) { return; }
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
    auto& editor = materialGraphEditor_;
    using Request = EditorMaterialGraph::Request;
    const auto request = std::exchange(editor.request_, Request::None);
    if (!editor.open) {
        editor.open = true;
        if (!documentPromptOpen()) { requestPendingSceneAction(PendingSceneAction::CloseMaterial); }
        return;
    }
    if (documentPromptOpen()) { return; }
    switch (request) {
    case Request::LoadGraph:
        requestPendingSceneAction(PendingSceneAction::LoadMaterialGraph, editor.targetPath(false, true));
        break;
    case Request::LoadSource:
        requestPendingSceneAction(PendingSceneAction::LoadMaterialSource, editor.targetPath(true, true));
        break;
    case Request::LoadMaterial:
        requestPendingSceneAction(PendingSceneAction::LoadFromMaterial, {}, std::string(targetGraphSource));
        break;
    case Request::SaveGraph: saveDocument(Document::MaterialGraph, true); break;
    case Request::SaveSource: saveDocument(Document::MaterialSource, true); break;
    case Request::None: break;
    }
}

void EditorMaterialGraph::shutdown()
{
    if (context_) { ImNodes::DestroyContext(context_); context_ = nullptr; }
}

void EditorMaterialGraph::replaceGraph(Json graph)
{
    graph_ = std::move(graph);
    graphHistory_.record(graph_);
    restorePositions_ = true;
    selected_ = 0;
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

namespace {
constexpr size_t kGraphBytes = 256 * 1024;

bool validateGraphDocument(Json& graph, std::string& message)
{
    try {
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
            const auto& rawId = node.at("id");
            if (!rawId.is_number_integer() || rawId.get<uint64_t>() > 100000) { throw std::runtime_error("Invalid node ID"); }
            const int id = rawId.get<int>();
            if (id == 0 || std::find(ids.begin(), ids.end(), id) != ids.end()) { throw std::runtime_error("Invalid node ID"); }
            ids.push_back(id);
            auto prototype = material::makeMaterialGraphNode(node.at("kind").get<std::string>(), id);
            if (!node.at("inputs").is_object() || !node.at("position").is_array() || node.at("position").size() != 2) {
                throw std::runtime_error("Invalid node properties");
            }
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
        return true;
    } catch (const std::exception& error) { message = error.what(); return false; }
}

bool readMaterialFile(const std::filesystem::path& path, size_t limit, io::DocumentText& bytes, std::string& status)
{
    std::error_code ec;
    if (std::filesystem::file_size(path, ec) > limit || ec) {
        status = (ec ? "Cannot read " : "File too large: ") + io::pathUtf8(path);
        return false;
    }
    if (!io::readDocument(path, bytes, status)) { return false; }
    if (!bytes || bytes->size() > limit) {
        status = "File disappeared or exceeded the size limit: " + io::pathUtf8(path);
        return false;
    }
    return true;
}
} // namespace

bool EditorMaterialGraph::loadFromJson(const Json& inputGraph, std::string_view label)
{
    auto graph = inputGraph;
    if (!validateGraphDocument(graph, status_)) { return false; }
    graph_ = std::move(graph);
    graphHistory_.reset(graph_);
    graphFile_ = {};
    restorePositions_ = true;
    selected_ = 0;
    status_ = "Loaded " + std::string(label);
    return true;
}

bool EditorMaterialGraph::serializeGraph(std::string& bytes, std::string& error) const
{
    auto graph = graph_;
    if (!validateGraphDocument(graph, error)) { return false; }
    bytes = graph.dump(2);
    if (bytes.size() > kGraphBytes) { error = "Graph exceeds 256 KiB."; return false; }
    return true;
}

bool EditorMaterialGraph::load(const std::filesystem::path& path)
{
    try {
        const auto target = std::filesystem::absolute(path).lexically_normal();
        io::DocumentText bytes;
        if (!readMaterialFile(target, kGraphBytes, bytes, status_) ||
            !loadFromJson(Json::parse(*bytes), io::pathUtf8(path))) { return false; }
        graphFile_ = {target, std::move(bytes)};
        path_ = io::pathUtf8(path);
        return true;
    } catch (const std::exception& error) { status_ = error.what(); return false; }
}

bool EditorMaterialGraph::setSource(const std::string& source)
{
    if (source.size() >= source_.size() || source.find('\0') != std::string::npos) {
        status_ = "SDK text must contain at most 16 KiB and no embedded NUL.";
        return false;
    }
    // Validate UTF-8 with the JSON encoder before changing the live text buffer.
    try { (void)Json(source).dump(); }
    catch (const Json::exception& error) { status_ = error.what(); return false; }
    sourceHistory_.reset(source);
    restore(true);
    return true;
}

bool EditorMaterialGraph::loadSource(const std::filesystem::path& path)
{
    io::DocumentText bytes;
    std::error_code ec;
    const auto target = std::filesystem::absolute(path, ec).lexically_normal();
    if (ec) { status_ = "Cannot resolve SDK path: " + io::pathUtf8(path); return false; }
    if (!readMaterialFile(target, source_.size() - 1, bytes, status_) || !setSource(*bytes)) { return false; }
    sourceFile_ = {target, std::move(bytes)};
    sourcePath_ = io::pathUtf8(path);
    status_ = "Loaded " + sourcePath_;
    return true;
}

std::filesystem::path EditorMaterialGraph::targetPath(bool source, bool useInput) const
{
    const auto& file = source ? sourceFile_ : graphFile_;
    if (!useInput && !file.path.empty()) { return file.path; }
    if (source && !sourcePath_.empty()) { return io::pathFromUtf8(sourcePath_); }
    auto path = io::pathFromUtf8(path_);
    if (source && !path.empty()) { path.replace_extension(".material.slang"); }
    return path;
}

bool EditorMaterialGraph::save(const std::filesystem::path& path)
{
    return saveFile(path, false);
}

bool EditorMaterialGraph::saveFile(const std::filesystem::path& path, bool source, bool exporting)
{
    try {
        const auto name = io::pathUtf8(path);
        const char* suffix = source ? ".material.slang" : ".materialgraph";
        if (!name.ends_with(suffix)) {
            status_ = std::string("Choose a filename ending in ") + suffix;
            return false;
        }
        auto& file = source ? sourceFile_ : graphFile_;
        std::string bytes;
        if (source) { bytes = sourceHistory_.current(); }
        else if (!serializeGraph(bytes, status_)) { return false; }
        const auto target = std::filesystem::absolute(path).lexically_normal();
        const io::DocumentText createOnly;
        const auto& expected = target == file.path ? file.version : createOnly;
        io::DocumentText disk;
        const auto result = io::writeDocument(target, bytes, status_, &expected, &disk);
        if (result != io::DocumentWrite::Saved &&
            !(result == io::DocumentWrite::Conflict && disk && *disk == bytes)) { return false; }
        if (exporting && target != file.path) { return true; }
        file = {target, std::move(bytes)};
        if (source) {
            sourcePath_ = name;
            sourceHistory_.markSaved();
        } else {
            path_ = name;
            graphHistory_.markSaved();
        }
        status_ = "Saved " + name;
        return true;
    } catch (const std::exception& error) { status_ = error.what(); return false; }
}

void EditorMaterialGraph::restore(bool source)
{
    if (source) {
        const auto& text = sourceHistory_.current();
        std::copy(text.begin(), text.end(), source_.begin());
        source_[text.size()] = 0;
        if (sourceInputId_ && ImGui::GetCurrentContext()) {
            if (auto* state = ImGui::GetInputTextState(sourceInputId_)) { state->ReloadUserBufAndKeepSelection(); }
        }
    } else {
        graph_ = graphHistory_.current();
        restorePositions_ = true;
        selected_ = 0;
    }
}

void EditorMaterialGraph::discard(bool source)
{
    if (source) { sourceHistory_.reset(sourceHistory_.saved()); }
    else { graphHistory_.reset(graphHistory_.saved()); }
    restore(source);
}

void EditorMaterialGraph::step(bool source, bool redo)
{
    if (source ? sourceHistory_.step(redo) : graphHistory_.step(redo)) { restore(source); }
}

bool EditorMaterialGraph::exportAssets(const std::filesystem::path& definitionPath)
{
    if (!compile()) { return false; }
    try {
        material::MaterialInstance instance;
        instance.definition = "asset://" + io::pathUtf8(definitionPath.filename());
        auto instancePath = definitionPath; instancePath.replace_extension(".material");
        auto reflectionPath = definitionPath; reflectionPath.replace_extension(".reflection.json");
        writeFile(definitionPath, material::serializeMaterialDefinition(compiled_.definition));
        writeFile(instancePath, material::serializeMaterialInstance(instance));
        writeFile(reflectionPath, compiled_.reflection.dump(2));
        if (textMode_) {
            auto sourcePath = definitionPath;
            sourcePath.replace_extension(".material.slang");
            if (!saveFile(sourcePath, true, true)) { return false; }
        }
        status_ = "Exported definition, instance and reflection: " + io::pathUtf8(definitionPath); return true;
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
        auto& stored = node["position"];
        if (stored[0] != position.x || stored[1] != position.y) { stored = {position.x, position.y}; }
    }
    restorePositions_ = false;
    ImNodes::SetCurrentContext(previous);
}

bool EditorMaterialGraph::draw(const char* targetName, std::string_view targetGraphSource, size_t targetCount)
{
    if (!open) { return false; }
    ImGui::SetNextWindowSize({1120,700}, ImGuiCond_FirstUseEver);
    const bool unsaved = graphHistory_.dirty() || sourceHistory_.dirty();
    if (!ImGui::Begin("Material Graph", &open, unsaved ? ImGuiWindowFlags_UnsavedDocument : 0)) {
        ImGui::End();
        return false;
    }
    bool apply = false;
    editor_app_detail::inputUtf8Text("Graph path", path_);
    if (ImGui::Button("Save graph")) { request_ = Request::SaveGraph; }
    ImGui::SameLine();
    if (ImGui::Button("Load graph")) { request_ = Request::LoadGraph; }
    ImGui::SameLine();
    ImGui::BeginDisabled(targetGraphSource.empty());
    if (ImGui::Button("Load from material")) { request_ = Request::LoadMaterial; }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Export assets")) { auto path=io::pathFromUtf8(path_); path.replace_extension(".materialdef"); exportAssets(path); }
    ImGui::SameLine(); if (ImGui::Button("Compile")) { compile(); }
    ImGui::SameLine(); ImGui::BeginDisabled(targetName == nullptr);
    const char* applyLabel = targetCount > 1
        ? "Apply to selected materials###Apply to selected material"
        : "Apply to selected material";
    if (ImGui::Button(applyLabel) && compile()) { apply = true; }
    ImGui::EndDisabled();
    ImGui::Text("Target: %s%s%s", targetName ? targetName : "select one or more materials in the Scene Browser",
        graphHistory_.dirty() ? " | graph modified" : "", sourceHistory_.dirty() ? " | SDK text modified" : "");
    ImGui::Checkbox("Slang SDK expression profile", &textMode_);
    if (textMode_) {
        ImGui::TextWrapped("Read-only subset: let, float4, Material and SDK functions. No arbitrary Slang modules. Parameter defaults come from graph Parameter nodes.");
        const auto target = io::pathUtf8(targetPath(true, true));
        editor_app_detail::inputUtf8Text("SDK path", sourcePath_, target.c_str());
        if (ImGui::Button("Save SDK source")) { request_ = Request::SaveSource; }
        ImGui::SameLine();
        if (ImGui::Button("Load SDK source")) { request_ = Request::LoadSource; }
        sourceInputId_ = ImGui::GetID("##SDK");
        if (ImGui::InputTextMultiline("##SDK", source_.data(), source_.size(),
                {-1, ImGui::GetContentRegionAvail().y * .65f}, ImGuiInputTextFlags_NoUndoRedo)) {
            sourceHistory_.record(source_.data());
        }
    } else {
        ImGui::BeginDisabled(!graphHistory_.canUndo());
        if (ImGui::Button("Undo graph")) { step(false, false); }
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(!graphHistory_.canRedo());
        if (ImGui::Button("Redo graph")) { step(false, true); }
        ImGui::EndDisabled();
        ImGui::SameLine();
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
        graphHistory_.record(graph_, ImGui::IsMouseDown(ImGuiMouseButton_Left) || ImGui::IsAnyItemActive());
    }
    ImGui::TextWrapped("%s", status_.c_str());
    if (ImGui::CollapsingHeader("Last successful compile: resource / feature reflection")) { ImGui::TextWrapped("%s", compiled_.reflection.dump(2).c_str()); }
    ImGui::End(); return apply;
}
} // namespace metallic
