#pragma once
#include "Editor/EditorDocumentHistory.h"
#include "Runtime/Material/MaterialGraph.h"
#include <array>
#include <optional>

struct ImNodesContext;

namespace metallic {

// Authoring state belongs to the editor. Only compiled IR reaches the scene.
class EditorMaterialGraph
{
public:
    bool open = false;
    bool draw(const char* targetName, std::string_view targetGraphSource = {}, size_t targetCount = 0);
    void shutdown();
    bool compile();
    bool load(const std::filesystem::path& path);
    bool loadFromJson(const nlohmann::json& graph, std::string_view label = "selected material");
    bool save(const std::filesystem::path& path);
    bool exportAssets(const std::filesystem::path& definitionPath);
    void replaceGraph(nlohmann::json graph);
    const nlohmann::json& graph() const { return graph_; }
    const material::CompiledMaterialFrontend& compiled() const { return compiled_; }
    const std::string& status() const { return status_; }
    void setStatus(std::string status) { status_ = std::move(status); }
private:
    friend class EditorApplication;
    enum class Request { None, LoadGraph, LoadSource, LoadMaterial, SaveGraph, SaveSource };
    struct File {
        std::filesystem::path path;
        std::optional<std::string> version;
    };

    std::filesystem::path targetPath(bool source, bool useInput = false) const;
    bool serializeGraph(std::string& bytes, std::string& error) const;
    bool saveFile(const std::filesystem::path& path, bool source, bool exporting = false);
    bool loadSource(const std::filesystem::path& path);
    bool setSource(const std::string& source);
    void restore(bool source);
    void discard(bool source);
    void step(bool source, bool redo);

    nlohmann::json graph_ = material::defaultMaterialGraph();
    material::CompiledMaterialFrontend compiled_;
    ImNodesContext* context_ = nullptr;
    Request request_ = Request::None;
    File graphFile_, sourceFile_;
    std::string path_ = "build/MaterialGraph/Draft.materialgraph";
    std::string sourcePath_;
    std::array<char, 16385> source_{"import MaterialAuthoringSDK;\nMaterial evaluate() {\n    let color = parameter(0);\n    return openPBR(color, 0.0, 0.35);\n}\n"};
    editor::DocumentHistory<nlohmann::json> graphHistory_{graph_};
    editor::DocumentHistory<std::string> sourceHistory_{source_.data()};
    uint32_t sourceInputId_ = 0;
    std::string status_;
    bool textMode_ = false;
    bool restorePositions_ = true;
    int selected_ = 2;
    void canvas();
    void properties();
};
} // namespace metallic
