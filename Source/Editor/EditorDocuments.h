#pragma once

#include "Editor/EditorDocumentHistory.h"
#include "Runtime/Render/RenderGraph/RenderGraphNode.h"
#include <array>
#include <chrono>
#include <filesystem>
#include <future>
#include <optional>
#include <string>

namespace metallic::editor {

enum class Document : uint8_t { Scene, MaterialGraph, MaterialSource, RenderGraph };
constexpr std::array kDocuments{Document::Scene, Document::MaterialGraph, Document::MaterialSource, Document::RenderGraph};

using DocumentMask = unsigned;
constexpr DocumentMask bit(Document document) { return 1u << static_cast<unsigned>(document); }
constexpr DocumentMask kMaterialDocuments = bit(Document::MaterialGraph) | bit(Document::MaterialSource);
constexpr DocumentMask kAllDocuments = bit(Document::Scene) | kMaterialDocuments | bit(Document::RenderGraph);

constexpr const char* documentName(Document document)
{
    constexpr const char* names[] = {"Scene", "Material Graph", "Material SDK Source", "Render Graph"};
    return names[static_cast<size_t>(document)];
}

constexpr const char* documentExtension(Document document)
{
    constexpr const char* extensions[] = {".metallic_scene.json", ".materialgraph", ".material.slang", ".metallic_graph.json"};
    return extensions[static_cast<size_t>(document)];
}

struct AuthoredGraphEqual {
    bool operator()(const render::RenderGraph& a, const render::RenderGraph& b) const;
};

struct DraftWrite {
    std::optional<std::string> version;
    std::string error;
};

struct DraftSlot {
    std::filesystem::path path;
    DraftWrite file;
    std::future<DraftWrite> pending;
    uint64_t revision = 0;
    std::chrono::steady_clock::time_point due;
};

struct RecoveryEntry {
    Document document;
    std::filesystem::path path;
    std::filesystem::file_time_type modified;
};

} // namespace metallic::editor
