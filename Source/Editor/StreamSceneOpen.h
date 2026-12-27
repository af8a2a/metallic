#pragma once

#include "Runtime/IO/Utf8Path.h"
#include "Runtime/Render/RenderGraph/RenderGraphNode.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Scene/SceneLoad.h"

namespace metallic::editor {

inline bool isStreamSceneProducer(const render::RenderGraphNode& node)
{
    return node.type == "VisibilityBufferPass" || node.type == "GPUDrivenStreamAssetPass" ||
        node.type == "ScenePathTracePass" || node.type == "SceneAccelerationStructurePass" ||
        node.type == "SceneRTXDIPass" || node.type == "SceneMaterialVisualizationPass";
}

inline scene::SceneLoadOptions streamSceneLoadOptions(const render::RenderGraph& graph,
    const std::filesystem::path& sourcePath, const std::filesystem::path& projectDirectory)
{
    scene::SceneLoadOptions options;
    for (const auto& node : graph.nodes()) {
        if (!isStreamSceneProducer(node)) { continue; }
        auto properties = node.properties;
        properties.merge_patch(node.runtimeProperties);
        const auto geometrySourcePath = scene::SceneDocument::streamGeometrySource(sourcePath).path;
        if (geometrySourcePath.empty()) { break; }
        options.streamAssetPath = scene::meshletStreamAssetPathFor(geometrySourcePath);
        auto previousSource = io::pathFromUtf8(properties.value("path", ""));
        if (previousSource.is_relative()) { previousSource = projectDirectory / previousSource; }
        const auto previousGeometrySource = scene::SceneDocument::streamGeometrySource(previousSource).path;
        std::error_code error;
        // Reloads preserve explicit cache locations; switches must never reuse
        // the previous scene's cache merely because the graph still names it.
        if (std::filesystem::equivalent(previousGeometrySource, geometrySourcePath, error) && !error) {
            const auto configured = properties.value("streamAssetPath", "");
            if (!configured.empty()) {
                options.streamAssetPath = io::pathFromUtf8(configured);
                if (options.streamAssetPath.is_relative()) {
                    options.streamAssetPath = projectDirectory / options.streamAssetPath;
                }
            }
        }
        break;
    }
    return options;
}

// Commit only after asynchronous metadata/cache validation succeeds.
inline bool applyStreamSceneOpen(render::RenderGraph& graph, const std::filesystem::path& sourcePath,
    const std::filesystem::path& streamAssetPath)
{
    if (streamAssetPath.empty()) { return false; }
    bool changed = false;
    for (const auto& node : graph.nodes()) {
        if (!isStreamSceneProducer(node)) { continue; }
        auto properties = node.runtimeProperties;
        properties["path"] = io::pathUtf8(sourcePath);
        properties["streamAssetPath"] = io::pathUtf8(streamAssetPath);
        properties["sceneBinding"] = "world";
        changed = graph.setNodeRuntimeProperties(node.id, std::move(properties)) || changed;
    }
    return changed;
}

} // namespace metallic::editor
