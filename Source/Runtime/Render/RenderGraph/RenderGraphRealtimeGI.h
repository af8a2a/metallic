#pragma once

#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/RenderGraph/RenderGraphNode.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/scene.h"

#include <algorithm>
#include <array>
#include <unordered_map>

namespace metallic::render::detail {

using RealtimeGIProperties = std::unordered_map<uint32_t, RenderGraphProperties>;
inline constexpr std::array<std::string_view, 7> kRealtimeGIPasses{"GlobalDistanceFieldPages", "SurfaceCache",
    "Radiosity", "ScreenTrace", "Gather", "Temporal", "Reflections"};
// Graphs saved before these passes were enabled can still select scene realtime GI.
inline constexpr std::array<std::string_view, 4> kOptionalRealtimeGIPasses{
    "ScreenProbePlacement", "RadianceCache", "ShortRangeAO", "ReflectionComposite"};

inline bool isRealtimeGIOutput(std::string_view output)
{
    const auto pass = output.substr(0, output.find('.'));
    return output.starts_with("Deferred.lumen") || std::ranges::find(kRealtimeGIPasses, pass) != kRealtimeGIPasses.end() ||
        std::ranges::find(kOptionalRealtimeGIPasses, pass) != kOptionalRealtimeGIPasses.end();
}

inline bool hasSceneRealtimeGIRoute(const RenderGraph& graph)
{
    const auto* deferred = graph.findNode("Deferred");
    return deferred && deferred->properties.contains("sceneRealtimeGI");
}

inline bool usesSceneRealtimeGI(const RenderGraph& graph)
{
    const auto* deferred = graph.findNode("Deferred");
    if (!deferred) { return false; }
    const auto request = deferred->properties.find("sceneRealtimeGI");
    return request != deferred->properties.end() && *request == true;
}

inline bool sceneRealtimeGIAllowsPhysicalAtmosphere(const RenderGraph& graph)
{
    if (const auto* reflections = graph.findNode("Reflections")) {
        const auto allowed = reflections->properties.find("allowPhysicalAtmosphere");
        if (allowed != reflections->properties.end() && *allowed == true) { return true; }
    }
    if (const auto* gather = graph.findNode("Gather"); gather && gather->type == "LumenReSTIRGatherPass") {
        const auto allowed = gather->properties.find("allowPhysicalAtmosphere");
        return allowed != gather->properties.end() && *allowed == true;
    }
    return false;
}

inline uint64_t realtimeGISceneIdentity(const scene::Scene* scene, const RenderWorld& world,
    bool allowPhysicalAtmosphere = false)
{
    const bool lightingSupported = world.worldEnvironment().source == environment::EnvironmentSource::PhysicalAtmosphere
        ? allowPhysicalAtmosphere : !world.environment().enabled;
    return scene && scene->realtimeGI() && lightingSupported ? scene->resourceIdentity() : 0;
}

inline RenderGraphProperties applyRealtimeGIProperties(const RenderGraphNode& node, const RealtimeGIProperties& overrides)
{
    const auto properties = overrides.find(node.id);
    if (properties == overrides.end()) { return node.properties; }
    auto resolved = node.properties;
    resolved.update(properties->second);
    return resolved;
}

inline bool resolveSceneRealtimeGI(RenderGraph& graph, const scene::Scene* scene, RealtimeGIProperties& overrides,
    std::string& log)
{
    const auto* gatherNode = graph.findNode("Gather");
    const bool hardwareReSTIR = gatherNode && gatherNode->type == "LumenReSTIRGatherPass";
    if (hardwareReSTIR) {
        for (std::string_view name : {"SurfaceCache", "Radiosity", "Gather", "Temporal"}) {
            if (!graph.findNode(name)) {
                log = "Scene realtime GI (HWRT ReSTIR) requires pass '" + std::string(name) + "'";
                return false;
            }
        }
    } else {
        for (std::string_view name : kRealtimeGIPasses) {
            if (!graph.findNode(name)) {
                log = "Scene realtime GI requires pass '" + std::string(name) + "'";
                return false;
            }
        }
    }

    if (scene) {
        const auto& gi = *scene->realtimeGI();
        const auto paths = [](const auto& value) {
            auto result = RenderGraphProperties::array();
            for (const auto& path : value) { result.push_back(path.generic_string()); }
            return result;
        };
        if (const auto* gdfNode = graph.findNode("GlobalDistanceFieldPages")) {
            auto& gdf = overrides[gdfNode->id];
            const auto bounds = scene->bounds();
            const auto center = bounds.center();
            gdf = {{"distanceFieldPaths", paths(gi.distanceFieldPaths)},
                {"center", gi.center.value_or(std::array<double, 3>{center.x, center.y, center.z})},
                {"extent", gi.extent.value_or(std::max(bounds.radius(), 1.0f))}};
            if (gi.clipmapCount && !gdfNode->properties.contains("clipmapCount")) {
                gdf["clipmapCount"] = *gi.clipmapCount;
            }
        }
        overrides[graph.findNode("SurfaceCache")->id] = {{"meshCardPaths", paths(gi.meshCardPaths)}};
        if (const auto* reflectionsNode = graph.findNode("Reflections")) {
            const bool hwrtReflections = reflectionsNode->properties.value("hardwareRayTracing", false);
            const bool detail = !hwrtReflections && !gi.detailDistanceFieldPaths.empty();
            if (!hwrtReflections) {
                overrides[reflectionsNode->id] = {{"detailTracing", detail},
                    {"detailDistanceFieldPaths", paths(gi.detailDistanceFieldPaths)}};
            }
            if (!detail) {
                for (const auto& edge : graph.edges()) {
                    if (edge.dstPass == "Reflections" && edge.dstField == "detailDepth") {
                        graph.removeEdge(edge.id);
                        break;
                    }
                }
            }
        }
    } else {
        std::vector<std::string> consumers;
        const std::string_view composedPass = graph.findNode("ReflectionComposite")
            ? "ReflectionComposite"
            : (graph.findNode("Reflections") ? "Reflections" : "Temporal");
        for (const auto& edge : graph.edges()) {
            if (edge.srcPass == composedPass && edge.srcField == "color") {
                consumers.push_back(makeRenderGraphFieldName(edge.dstPass, edge.dstField));
            }
        }
        for (std::string_view name : kRealtimeGIPasses) {
            if (const auto* node = graph.findNode(name)) { graph.removeNode(node->id); }
        }
        for (std::string_view name : kOptionalRealtimeGIPasses) {
            if (const auto* node = graph.findNode(name)) { graph.removeNode(node->id); }
        }
        for (const auto& consumer : consumers) {
            if (!graph.addEdge("Deferred.color", consumer)) {
                log = "Could not connect direct lighting to " + consumer;
                return false;
            }
        }
        overrides[graph.findNode("Deferred")->id] = {{"exportLumenReceivers", false},
            {"exportLumenPreviousPosition", false}, {"exportLumenSpecular", false}, {"exportLumenDiffuseAlbedo", false}};
        if (const auto* exposure = graph.findNode("AutoExposure"); exposure && exposure->properties.contains("publishProbeExposure")) {
            overrides[exposure->id] = {{"publishProbeExposure", false}};
        }
    }

    for (const auto& entry : overrides) {
        const auto* node = graph.findNode(entry.first);
        graph.setNodeProperties(node->id, applyRealtimeGIProperties(*node, overrides));
    }
    return true;
}

} // namespace metallic::render::detail
