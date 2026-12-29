#pragma once

#include "Runtime/Render/Core/ComputeResourceEncoder.h"
#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>

namespace metallic::render { class MaterialBindingGeneration; }

namespace metallic::render::builtin_pass {

// Only choices affecting the compiled pass belong here. Camera, ordinary sample
// counts, queue capacity and cache tuning remain per-frame inputs.
struct PathTracePlan {
    enum class Mode { PathTrace, RealtimeLighting, VisibilityDeferred };
    enum class BSDF { Standard, OpenPBR, VkGltf, Simple };
    enum class Traversal { RayQuery, RayPipeline, Invalid };
    enum class Schedule { Fused, SplitPrimaryGuides, Wavefront, RayMaterialQueue };

    // The primary-hit, Groom and diagnostic extensions have identical sizes
    // but different bindings. Keep the layout identity separate from its size.
    enum class Layout { Scene, Realtime, PrimarySplit, Wavefront, RayMaterialQueue, Groom, Diagnostic };
    struct ResourceLayout {
        Layout type;
        uint32_t size;
        ComputeResourceMember groomSegments{};
        ComputeResourceMember groomMaterials{};
    };

    // Graph reflection precedes scene preparation. Execution checks these same
    // normalized properties without probing the world or material tables again.
    struct Options {
        Mode mode = Mode::PathTrace;
        BSDF bsdf = BSDF::Standard;
        Schedule schedule = Schedule::Fused;
        Traversal traversal = Traversal::RayQuery;
        bool exportGuides = false;
        bool singleSampleGuides = false;
        bool sharc = false;
        bool invocationReorder = false;
        bool invocationReorderShadow = true;
        bool inlineComputeRoot = false;
        bool trustedSceneParameters = false;
        bool textureFeedbackWaveRequested = false;
        bool textureFeedbackWaveHistogram = false;
        bool diagnosticVisibilityStream = false;
        uint32_t diagnosticPixelCount = 0;
        std::array<std::array<uint32_t, 2>, 8> diagnosticPixels{};

        bool operator==(const Options&) const = default;
        bool rayPipeline() const { return traversal == Traversal::RayPipeline; }
        bool openPBR() const { return bsdf == BSDF::OpenPBR; }
        bool gltfExperiment() const { return bsdf == BSDF::VkGltf || bsdf == BSDF::Simple; }
        bool splitPrimaryGuides() const { return schedule == Schedule::SplitPrimaryGuides; }
        bool wavefront() const { return schedule == Schedule::Wavefront; }
        bool rayMaterialQueue() const { return schedule == Schedule::RayMaterialQueue; }
        bool pathDiagnostics() const { return diagnosticPixelCount != 0; }
        Result<> validateMaterialTarget(const MaterialBindingGeneration* binding, std::string& log) const;
        Result<bool> useGroom(const scene::Scene* scene, std::string& log) const;
        SceneShaderProgram shaderProgram(bool classified) const;
        ShaderRequest rayPipelineRequest(OpenPBRRayPipelineStage stage, const SceneShaderOptions& shaderOptions,
            std::span<const SlangMacroDefine> defines) const;
    };

    Options options;
    bool textureFeedbackWave = false;
    bool physicalAtmosphere = true;
    bool groomRayTracing = false;
    bool sceneHasFiber = false;
    bool sceneStrictlyOpaque = false;
    bool sceneHasAlphaCoverage = false;

    bool operator==(const PathTracePlan&) const = default;

    ResourceLayout resourceLayout() const;

    // Non-fallible queries for graph metadata before validation.
    static BSDF readBsdf(const RenderGraphProperties& properties, Mode mode);
    static Traversal readBackend(const RenderGraphProperties& properties);
    static bool readExportGuides(const RenderGraphProperties& properties, Mode mode);
    static bool specializesGuideSamples(BSDF bsdf, bool exportGuides);
    static const RenderGraphProperties* readDiagnosticPixels(const RenderGraphProperties& properties);
    static bool readRayMaterialQueue(const RenderGraphProperties& properties);
    static bool readVisibilityStream(const RenderGraphProperties& properties);

    static Result<Options> parse(const RenderGraphProperties& properties, Mode mode,
        uint32_t width, uint32_t height, std::string& log);
    static Result<PathTracePlan> resolve(const Options& options, const RenderGraphCompileContext& context,
        std::string& log);
};

} // namespace metallic::render::builtin_pass
