#pragma once

#include "Runtime/Render/RenderGraph/RenderGraph.h"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace metallic::render {

// RR also performs super resolution; the default graph uses its Quality mode.
inline constexpr const char* kDefaultPathTracingSampleId = "pathtracing-sample-dlss-rr";

inline constexpr const char* kDefaultEditorSampleId = "sponza-gi-atmosphere";

// The standalone GPUDriven executable defaults to streamed MiniZorah with realtime lighting.
inline constexpr const char* kDefaultGPUDrivenSampleId = "gpu-driven-sample";
inline constexpr const char* kGPUDrivenZorahFullSampleId = "gpu-driven-zorah-full";
inline constexpr const char* kGPUDrivenForestSampleId = "gpu-driven-forest";
inline constexpr bool isGPUDrivenSceneSample(std::string_view id)
{
    return id == kDefaultGPUDrivenSampleId ||
        id == kGPUDrivenZorahFullSampleId ||
        id == kGPUDrivenForestSampleId;
}
inline constexpr const char* kGPUDrivenVisibilitySampleId = "gpu-driven-visibility-buffer";
inline constexpr const char* kVSMSponzaSampleId = "virtual-shadow-map-sponza";
inline constexpr std::string_view kPCGWorldSampleId = "gpu-driven-ancient-rift-valley-4x4-daylight";
inline constexpr const char* kDefaultHighQualityCharacterSampleId = "high-quality-character-annie-wolfcut";

struct RenderSampleEnvironmentDesc {
    bool enabled = true;
    std::string path;
    float intensity = 1.0f;
    float rotationDegrees = 0.0f;
    bool visible = true;
};

struct RenderSampleDesc {
    std::string id;
    std::string name;
    std::string category;
    std::string description;
    std::string scenePath;
    bool loadSceneInEditor = true;
    std::string graphPath;
    std::vector<std::string> scenePathTargets;
    std::optional<RenderSampleEnvironmentDesc> environment;
    std::string previewOutput;
    bool requiresStreamline = false;
};

struct RenderSampleLoadResult {
    RenderSampleDesc desc;
    RenderGraph graph;
    std::filesystem::path graphFilePath;
};

enum class LookDevRenderPath { Comparison, PathTraceOnly, DeferredOnly };

// Accepts the Reference/VBuffer/Deferred LookDev comparison topology only.
bool supportsLookDevRenderPaths(const RenderGraph& graph);
// Derive a standalone graph, preserving camera, material and display settings.
// The source and destination may alias. Failure leaves the destination unchanged.
bool makeLookDevRenderGraph(const RenderGraph& comparison, LookDevRenderPath path,
    RenderGraph& result, std::string& message);

class RenderSample {
public:
    virtual ~RenderSample() = default;

    virtual std::string_view id() const = 0;
    virtual std::string_view name() const = 0;
    virtual std::string_view category() const = 0;
    virtual std::string_view description() const { return {}; }
    virtual std::string scenePath() const = 0;
    virtual bool loadSceneInEditor() const { return true; }
    virtual std::string graphPath() const = 0;
    virtual std::vector<std::string> scenePathTargets() const = 0;
    virtual std::optional<RenderSampleEnvironmentDesc> environment() const
    {
        return std::nullopt;
    }
    virtual std::string previewOutput() const { return {}; }
    virtual bool requiresStreamline() const { return false; }
    virtual bool configureGraph(RenderGraph&, std::string&) const { return true; }

    RenderSampleDesc desc() const;
};

bool loadRenderSample(
    const RenderSample& sample,
    RenderSampleLoadResult& outResult,
    std::string& outMessage);
std::vector<RenderSampleDesc> listBuiltInRenderSamples();
// Local-only reconstructed character scenes discovered on disk (empty when absent, e.g. CI).
std::vector<RenderSampleDesc> listLocalHighQualityCharacterSamples();
// The standalone GPUDriven application exposes these production scenes.
std::vector<RenderSampleDesc> listGPUDrivenSceneSamples();
const char* gpuDrivenSceneSampleIdForPath(const std::filesystem::path& path);
bool loadBuiltInRenderSample(
    std::string_view id,
    RenderSampleLoadResult& outResult,
    std::string& outMessage);
bool queryBuiltInRenderSampleStreamlineRequirement(
    std::string_view id,
    bool& outRequiresStreamline);
bool setRenderSampleScenePath(
    RenderSampleLoadResult& sample,
    std::string scenePath,
    std::string& outMessage);

} // namespace metallic::render
