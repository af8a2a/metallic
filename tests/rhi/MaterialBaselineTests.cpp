#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "ShaderArtifactFixture.h"
#include "MaterialAccumulation.h"
#include "MaterialCaptureContext.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Environment/AtmosphereResources.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/PathTraceShaderPolicy.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Material/MaterialValueProgram.h"
#include "Runtime/Render/Profiling/NsightGraphicsCapture.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Material/MaterialAsset.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/ScreenSpaceShadows.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "../../Shaders/Interop/StreamCLASTessellation.h"
#include "../../Shaders/Interop/ShadowRayCapture.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>

namespace metallic::tests {
namespace {

struct ArtifactReportGuard
{
    std::function<void()> persist;
    ~ArtifactReportGuard()
    {
        if (persist) {
            try { persist(); } catch (...) { /* Preserve the original test failure. */ }
        }
    }
};

bool artifactFailureLog(const std::string& log)
{
    std::string lower = log;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return lower.find("initial material compilation failed") != std::string::npos ||
        lower.find("displaying the error material") != std::string::npos || lower.find("shaderartifactoverride] rejected") != std::string::npos;
}

class ArtifactRecipeDirectoryScope
{
public:
    explicit ArtifactRecipeDirectoryScope(const std::filesystem::path& path)
        : previous_(std::getenv("METALLIC_PIPELINE_RECIPE_DIRECTORY"))
    {
        ShaderArtifactFixture::require(!std::filesystem::exists(path), "Artifact case recipe directory must be fresh");
        std::filesystem::create_directories(path);
        set(path.string());
    }
    ~ArtifactRecipeDirectoryScope() { set(previous_); }
private:
    static void set(const std::string& path)
    {
#ifdef _WIN32
        _putenv_s("METALLIC_PIPELINE_RECIPE_DIRECTORY", path.c_str());
#else
        setenv("METALLIC_PIPELINE_RECIPE_DIRECTORY", path.c_str(), 1);
#endif
    }
    std::string previous_;
};

class PhysicalCloudFinalReceipt final : public render::IRenderDebugObserver
{
public:
    bool requiresResourceReadback() const override { return false; }
    render::GPUAtmosphereParameters parameters{};
    std::array<std::byte, sizeof(render::GPUAtmosphereParameters)> bytes{};
    bool captured = false, valid = true, completed = false;
    uint32_t executions = 0;
    std::string publication;
    void compiled(debug::DebugValue) override
    {
    }
    void beginExecution(render::Device&, debug::DebugEvidenceStamp, render::RenderSubsystemHost*) override
    {
        ++executions;
    }
    void endExecution(bool success) override
    {
        completed = success;
    }
    void boundary(render::CommandBuffer&, std::string_view, uint32_t, std::string_view,
        std::span<const render::DebugResourceBinding> resources, const debug::DebugValue&) override
    {
        for (const auto& binding : resources) {
            if (binding.metadata.value("environmentSource", std::string{}) != "PhysicalAtmosphere" ||
                !binding.id.ends_with(".parameters")) { continue; }
            const auto prefix = binding.id.substr(0, binding.id.size() - std::string_view("parameters").size());
            const bool shadow = std::any_of(resources.begin(), resources.end(), [&](const auto& other) {
                return other.id == prefix + "cloudShadow" && other.texture != nullptr &&
                    other.metadata.value("environmentSource", std::string{}) == "PhysicalAtmosphere";
            });
            if (!shadow || !binding.buffer || binding.offset != 0 || binding.buffer->desc().size != bytes.size() ||
                binding.buffer->desc().memoryLocation != render::MemoryLocation::HostUpload) { valid = false; continue; }
            const void* mapped = binding.buffer->map();
            if (!mapped) { valid = false; continue; }
            decltype(bytes) next;
            std::memcpy(next.data(), mapped, next.size());
            binding.buffer->unmap();
            if (captured && bytes != next) { valid = false; }
            bytes = next; std::memcpy(&parameters, bytes.data(), bytes.size());
            const auto& p = parameters;
            valid &= p.settings[1] > 0.5f && p.cloudLayer[2] > 0.0f && p.cloudLayer[3] > 0.0f &&
                p.cloudOptics[0] > 0.0f && p.cloudOptics[3] > 0.5f;
            captured = true; publication = prefix;
        }
    }
};

class TessellationFinalReceipt final : public render::IRenderDebugObserver
{
public:
    TessellationFinalReceipt(bool captureSizes, bool captureGeometry, bool captureShadowRays)
        : captureSizes_(captureSizes), captureGeometry_(captureGeometry), captureShadowRays_(captureShadowRays) {}
    bool requiresResourceReadback() const override { return false; }
    bool captured = false, completed = false;
    bool afterPassSeen = false, bindingSeen = false;
    bool sizesCaptured = false, boundsCaptured = false, boundsSeen = false;
    bool leavesCaptured = false, verticesCaptured = false;
    bool instancesCaptured = false, tlasInstancesCaptured = false, shadowRaysCaptured = false, shadowParametersCaptured = false;
    uint64_t templatePoolGeneration = 0;
    uint32_t generatedBaseClusterId = 0, instanceCount = 0;
    std::unique_ptr<render::Buffer> buffer, sizesBuffer, boundsBuffer;
    std::unique_ptr<render::Buffer> leavesBuffer, verticesBuffer, tlasInstancesBuffer, shadowRaysBuffer;
    std::vector<render::MeshletStreamGPUInstance> instances;
    render::ScreenSpaceShadowParameters shadowParameters{};
    debug::DebugValue shadowMetadata;
    void compiled(debug::DebugValue) override {}
    void beginExecution(render::Device& device, debug::DebugEvidenceStamp, render::RenderSubsystemHost*) override
    {
        captured = completed = afterPassSeen = bindingSeen = false;
        sizesCaptured = false;
        boundsCaptured = boundsSeen = false;
        leavesCaptured = verticesCaptured = false;
        instancesCaptured = tlasInstancesCaptured = shadowRaysCaptured = shadowParametersCaptured = false;
        instances.clear();
        shadowMetadata = debug::DebugValue::object();
        sizesBuffer.reset();
        boundsBuffer.reset();
        leavesBuffer.reset();
        verticesBuffer.reset();
        tlasInstancesBuffer.reset();
        shadowRaysBuffer.reset();
        device_ = &device;
        auto result = device.createBuffer({.size = 24, .usage = render::BufferUsageBits::TransferDestination,
            .memoryLocation = render::MemoryLocation::HostReadback,
            .queueAccess = render::QueueAccessBits::Graphics | render::QueueAccessBits::Compute});
        buffer = result ? std::move(*result) : nullptr;
    }
    void endExecution(bool success) override { completed = success; }
    void boundary(render::CommandBuffer& commands, std::string_view checkpoint, uint32_t,
        std::string_view pass, std::span<const render::DebugResourceBinding> resources, const debug::DebugValue& values) override
    {
        using namespace render;
        if (captureShadowRays_ && checkpoint == "ShadowRayCapture" && pass == "Shadows") {
            shadowMetadata = values;
            for (const auto& binding : resources) {
                if (binding.id == "shadowParameters") {
                    const void* mapped = binding.buffer->map();
                    if (!mapped) { continue; }
                    std::memcpy(&shadowParameters, mapped, sizeof(shadowParameters));
                    binding.buffer->unmap();
                    shadowParametersCaptured = true;
                } else if (binding.id == "shadowRays") {
                    shadowRaysCaptured = copy(commands, binding, binding.buffer->desc().size, shadowRaysBuffer);
                }
            }
            return;
        }
        if (checkpoint != "AfterPass" || pass != "VBuffer") { return; }
        afterPassSeen = true;
        if (captured || !buffer) { return; }
        for (const auto& binding : resources) {
            if (!binding.buffer) { continue; }
            const bool counts = binding.id.ends_with(".tessellationCounts");
            const bool sizes = captureSizes_ && binding.id.ends_with(".tessellationSizes");
            const bool bounds = captureSizes_ && binding.id.ends_with(".tessellationBounds");
            const bool leaves = captureGeometry_ && binding.id.ends_with(".tessellationLeaves");
            const bool vertices = captureGeometry_ && binding.id.ends_with(".tessellationVertices");
            const bool instanceData = captureGeometry_ && binding.id.ends_with(".tessellationInstanceData");
            const bool tlasInstances = captureGeometry_ && binding.id.ends_with(".tessellationTLASInstances");
            if (instanceData) {
                instanceCount = binding.metadata.at("sceneInstanceCount").get<uint32_t>();
                instances.resize(instanceCount);
                const void* mapped = binding.buffer->map();
                if (!mapped) { continue; }
                std::memcpy(instances.data(), static_cast<const std::byte*>(mapped) + binding.offset,
                    instances.size() * sizeof(instances[0]));
                binding.buffer->unmap();
                instancesCaptured = true;
                continue;
            }
            if (!counts && !sizes && !bounds && !leaves && !vertices && !tlasInstances) { continue; }
            const uint64_t bytes = counts || bounds ? 24 : binding.buffer->desc().size - binding.offset;
            auto& destination = counts ? buffer : bounds ? boundsBuffer : leaves ? leavesBuffer :
                vertices ? verticesBuffer : tlasInstances ? tlasInstancesBuffer : sizesBuffer;
            if (counts) {
                bindingSeen = true;
                templatePoolGeneration = binding.metadata.at("templatePoolGeneration").get<uint64_t>();
                generatedBaseClusterId = binding.metadata.at("generatedBaseClusterId").get<uint32_t>();
            }
            else {
                boundsSeen |= bounds;
            }
            (counts ? captured : bounds ? boundsCaptured : leaves ? leavesCaptured :
                vertices ? verticesCaptured : tlasInstances ? tlasInstancesCaptured : sizesCaptured) =
                copy(commands, binding, bytes, destination);
        }
    }
private:
    bool copy(render::CommandBuffer& commands, const render::DebugResourceBinding& binding, uint64_t bytes,
        std::unique_ptr<render::Buffer>& destination)
    {
        using namespace render;
        if (!destination) {
            auto allocation = device_->createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute});
            if (!allocation) { return false; }
            destination = std::move(*allocation);
        }
        const MemoryBarrierDesc before{
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead | AccessBits::TransferWrite}};
        const MemoryBarrierDesc after{
            .before = {PipelineStageBits::Transfer, AccessBits::TransferRead | AccessBits::TransferWrite},
            .after = {PipelineStageBits::AllCommands | PipelineStageBits::Host,
                AccessBits::MemoryRead | AccessBits::MemoryWrite | AccessBits::HostRead}};
        auto result = commands.synchronize({.memory = {&before, 1}});
        if (result) { result = commands.copyBuffer(*binding.buffer->slice({binding.offset, bytes}), *destination->slice()); }
        if (result) { result = commands.synchronize({.memory = {&after, 1}}); }
        return bool(result);
    }
    bool captureSizes_;
    bool captureGeometry_;
    bool captureShadowRays_;
    render::Device* device_ = nullptr;
};

class MaterialBaselineTest : public RHITest
{
public:
    explicit MaterialBaselineTest(bool assetRoundTrip = false) : assetRoundTrip_(assetRoundTrip)
    {
        name = assetRoundTrip ? "material_asset_phase0_equivalence" : "material_phase0_baseline";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        using Json = nlohmann::json;
        const char* artifactManifest = std::getenv("METALLIC_SHADER_ARTIFACT_MANIFEST");
        const auto* tests = testing::UnitTest::GetInstance();
        const auto selected = tests->test_to_run_count();
        // GTest runs these captures sequentially. Preserve both raw sets when
        // a baseline precedes the asset round trip, including repeated runs.
        static uint32_t baselineOrdinal = 0;
        const auto ordinal = ++baselineOrdinal;
        auto captureRoot = context.outputDirectory;
        if (selected > 1 || ordinal > 1) {
            captureRoot /= std::to_string(ordinal) + "-" + name;
            std::error_code error;
            std::filesystem::create_directories(captureRoot, error);
            if (error) { return RHITestResult::fail("Cannot create baseline directory " + captureRoot.string() + ": " + error.message()); }
        }
        auto executionContext = materialCaptureContext(name);
        executionContext["assetRoundTrip"] = assetRoundTrip_;
        executionContext["baselineOrdinal"] = ordinal;
        Json report = {{"version", 1}, {"validation", context.enableValidation},
            {"executionContext", std::move(executionContext)}, {"cases", Json::array()}};
        bool nsightTraceRequested = false;
        ArtifactReportGuard shaderDebugRestore;
        std::shared_ptr<ShaderArtifactFixture> artifact;
        ShaderArtifactOverrideScope artifactScope;
        std::optional<size_t> artifactCaseIndex;
        uint64_t caseConsumedBefore = 0, caseRejectedBefore = 0;
        const auto syncArtifact = [&]() {
            if (!artifact) { return; }
            report["shader_artifact"] = artifact->evidence();
            if (artifactCaseIndex) {
                auto& row = report["artifact_cases"].at(*artifactCaseIndex);
                row["consumed"] = artifact->consumed() - caseConsumedBefore;
                row["rejected_target"] = artifact->rejected() - caseRejectedBefore;
                row["input_sha256"] = artifact->inputSha256();
                row["input_fnv1a64"] = artifact->inputHash();
            }
        };
        const auto persistReport = [&]() {
            syncArtifact();
            std::ofstream output(captureRoot / "MaterialBaseline.json");
            output << report.dump(2) << '\n';
        };
        ArtifactReportGuard artifactReport;
        if (artifactManifest) {
            report["status"] = "failed";
            report["artifact_manifest"] = artifactManifest;
            report["artifact_cases"] = Json::array();
            artifactReport.persist = persistReport;
        }
        const auto fail = [&](const std::string& message) {
            if (artifactManifest || nsightTraceRequested) {
                report["status"] = "failed";
                report["error"] = message;
                syncArtifact();
                if (artifactCaseIndex) { report["artifact_cases"].at(*artifactCaseIndex)["status"] = "failed"; }
            }
            return RHITestResult::fail(message);
        };
        try {
            if (artifactManifest) {
                artifact = std::make_shared<ShaderArtifactFixture>(artifactManifest);
                const char* capture = std::getenv("METALLIC_PIPELINE_RECIPE_DIRECTORY");
                ShaderArtifactFixture::require(capture && *capture, "Artifact correctness requires METALLIC_PIPELINE_RECIPE_DIRECTORY");
                auto installed = ShaderRegistry::instance().installArtifactOverrideForTesting(artifact);
                if (!installed) { return fail("Cannot install scoped shader artifact override"); }
                artifactScope = std::move(*installed);
                syncArtifact();
            }
            const auto root = std::filesystem::path(PROJECT_SOURCE_DIR);
            const char* requested = std::getenv("METALLIC_MATERIAL_BASELINE_CASES");
            const auto casePath = requested ? std::filesystem::path(requested) : root / "LookDev/MaterialSystem/Cases.json";
            const auto fixtures = casePath.parent_path();
            std::ifstream input(casePath);
            const auto cases = Json::parse(input);
            const bool synchronizationValidation = cases.value("synchronizationValidation", false);
            if (synchronizationValidation && !context.enableValidation) {
                return fail("Synchronization validation requires a correctness run with validation enabled");
            }
            report["synchronizationValidation"] = synchronizationValidation;
            if (artifact) { ShaderArtifactFixture::require(!cases.at("cases").empty(), "Artifact correctness needs at least one case"); }
            const uint32_t frames = cases.at("frames"), warmup = cases.at("warmupFrames"), count = cases.at("timingFrames");
            std::optional<uint32_t> nsightTraceFrame;
            if (cases.contains("nsightTraceFrame")) {
                nsightTraceRequested = true;
                artifactReport.persist = persistReport;
                report["status"] = "failed";
                report["diagnostic"] = true;
                report["performanceEligible"] = false;
                const auto& frame = cases.at("nsightTraceFrame");
                if (!frame.is_number_unsigned() || frame.get<uint64_t>() == 0 || frame.get<uint64_t>() >= warmup ||
                    cases.at("cases").size() != 1 || context.enableValidation || artifact || assetRoundTrip_) {
                    return fail("Nsight trace requires one ordinary case, validation disabled and 0 < nsightTraceFrame < warmupFrames");
                }
                nsightTraceFrame = frame.get<uint32_t>();
                const auto previous = slangShaderDebugMode();
                shaderDebugRestore.persist = [previous]() { setSlangShaderDebugMode(previous); };
                setSlangShaderDebugMode(SlangShaderDebugMode::CaptureSymbols);
                if (slangShaderOptimizationLevel(SlangShaderDesc{}) != SlangShaderOptimizationLevel::O1) {
                    return fail("Nsight trace requires optimized O1 capture symbols");
                }
                report["shaderDebugMode"] = "capture";
                report["shaderOptimization"] = "O1";
            }
            if (!count || frames <= uint64_t(warmup) + count) {
                return fail("Capture must follow the complete timing window");
            }
            const bool anyWaveHistogram = std::any_of(cases.at("cases").begin(), cases.at("cases").end(),
                [](const Json& spec) { return spec.value("captureTextureFeedbackWaveHistogram", false); });
            if (anyWaveHistogram) {
                report["diagnostic"] = true;
                report["performanceEligible"] = false;
            }
            for (const auto& spec : cases.at("cases")) {
                if (artifact) {
                    caseConsumedBefore = artifact->consumed();
                    caseRejectedBefore = artifact->rejected();
                    artifactCaseIndex = report["artifact_cases"].size();
                    report["artifact_cases"].push_back({{"id", spec.at("id")}, {"status", "preparing"}});
                }
                const uint32_t caseFrames = spec.value("frameCount", frames);
                const auto captureFrames = spec.value("captureFrames", std::vector<uint32_t>{});
                std::optional<uint32_t> freezeStreamingFrame;
                const bool freezeResidency = spec.contains("freezeResidencyFrame");
                if (freezeResidency && spec.contains("freezeStreamingFrame")) {
                    return fail("Choose either raster snapshot freeze or source residency freeze");
                }
                const auto freezeProperty = freezeResidency ? "benchmarkFreezeResidency" : "benchmarkFreezeStreaming";
                if (freezeResidency || spec.contains("freezeStreamingFrame")) {
                    const auto& requestedFrame = spec.at(freezeResidency ? "freezeResidencyFrame" : "freezeStreamingFrame");
                    if (!requestedFrame.is_number_unsigned() || requestedFrame.get<uint64_t>() == 0 ||
                        requestedFrame.get<uint64_t>() >= warmup) {
                        return fail("Streaming freeze requires 0 < freeze frame < warmupFrames");
                    }
                    freezeStreamingFrame = requestedFrame.get<uint32_t>();
                }
                const auto freezeStreamingNode = spec.value("freezeStreamingNode", std::string("PathTrace"));
                if (caseFrames <= uint64_t(warmup) + count ||
                    std::any_of(captureFrames.begin(), captureFrames.end(), [&](uint32_t frame) {
                        return frame >= caseFrames || (frame >= warmup && frame < uint64_t(warmup) + count);
                    })) {
                    return fail("Differential captures must be valid frames outside the timing window");
                }
                if (nsightTraceFrame && std::any_of(captureFrames.begin(), captureFrames.end(), [&](uint32_t frame) {
                        return frame == *nsightTraceFrame || frame == *nsightTraceFrame - 1;
                    })) {
                    return fail("Nsight trace frame and preceding frame must not read back images");
                }
                const auto id = spec.at("id").get<std::string>();
                std::unique_ptr<ArtifactRecipeDirectoryScope> caseRecipeScope;
                std::filesystem::path caseRecipeDirectory;
                const char* recipeDirectory = std::getenv("METALLIC_PIPELINE_RECIPE_DIRECTORY");
                if (recipeDirectory && *recipeDirectory) {
                    ShaderArtifactFixture::require(!id.empty() && id != "." && id != ".." &&
                        std::filesystem::path(id).filename() == std::filesystem::path(id), "Recipe case id must be a single path component");
                    caseRecipeDirectory = std::filesystem::path(recipeDirectory) / id;
                    caseRecipeScope = std::make_unique<ArtifactRecipeDirectoryScope>(caseRecipeDirectory);
                    if (artifact) { report["artifact_cases"].at(*artifactCaseIndex)["recipe_directory"] = caseRecipeDirectory.string(); }
                }
                RenderGraph graph;
                std::string log;
                if (!loadRenderGraphFromFile(fixtures / spec.at("graph").get<std::string>(), graph, log)) {
                    return fail(log);
                }
                if (freezeStreamingFrame) {
                    const auto* node = graph.findNode(freezeStreamingNode);
                    if (!node || node->properties.value(freezeProperty, false) ||
                        node->runtimeProperties.value(freezeProperty, false)) {
                        return fail("Streaming freeze needs an initially unfrozen node: " + freezeStreamingNode);
                    }
                }
                const bool captureWaveHistogram = spec.value("captureTextureFeedbackWaveHistogram", false);
                if (captureWaveHistogram) {
                    const auto* pathTrace = graph.findNode("PathTrace");
                    if (!pathTrace ||
                        !pathTrace->properties.value("textureFeedbackWave", false) ||
                        !pathTrace->properties.value("diagnosticTextureFeedbackWaveHistogram", false)) {
                        return fail(id + ": captureTextureFeedbackWaveHistogram requires PathTrace textureFeedbackWave and diagnosticTextureFeedbackWaveHistogram");
                    }
                }
                scene::SceneDocument document;
                RenderView view;
                RenderGraphPreviewRenderer preview;
                if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                    {.initialDecodeTimeoutMilliseconds = kMaterialInitialDecodeTimeoutMilliseconds}, log)) { return fail(log); }
                if (!spec.at("scene").is_null()) {
                    if (!document.load(root / spec.at("scene").get<std::string>()) ||
                        !document.documentWarning().empty()) { return fail("Baseline scene load failed"); }
                    const auto graphJSON = Json::parse(serializeRenderGraphToString(graph));
                    bool explicitCamera = false;
                    for (const auto& node : graphJSON.at("nodes")) {
                        const auto& properties = node.at("properties");
                        if (properties.contains("camera") && properties["camera"].contains("eye") &&
                            properties["camera"].contains("center")) { explicitCamera = true; }
                    }
                    if ((!explicitCamera && (document.cameras().empty() || document.cameras()[0].fallback)) ||
                        (!artifact && !spec.value("manualExposure", false) && document.lighting().autoExposure.enabled)) {
                        return fail("Baseline requires an authored camera and manual exposure");
                    }
                    if (assetRoundTrip_) {
                        const auto assetRoot = captureRoot / "assets" / id;
                        std::filesystem::create_directories(assetRoot);
                        const auto definition = material::defaultOpenPBRDefinition();
                        std::ofstream(assetRoot / "OpenPBR.materialdef") << material::serializeMaterialDefinition(definition);
                        material::MaterialAssetLibrary library(assetRoot);
                        for (size_t index = 0; index < document.materials().size(); ++index) {
                            material::MaterialInstance instance;
                            if (!material::createMaterialInstance(document.materials()[index], "asset://OpenPBR.materialdef", definition,
                                [](auto slot, auto) { return "imported://" + std::string(slot); }, instance, log)) { return fail(log); }
                            const auto uri = "asset://Material" + std::to_string(index) + ".material";
                            if (!library.save(uri, instance, log) || !document.setMaterialAsset(static_cast<int32_t>(index), uri, assetRoot, log)) {
                                return fail(log);
                            }
                        }
                    }
                    if (spec.contains("materialAsset")) {
                        for (size_t index = 0; index < document.materials().size(); ++index) {
                            if (!document.setMaterialAsset(static_cast<int32_t>(index), spec.at("materialAsset").get<std::string>(),
                                root / spec.at("materialRoot").get<std::string>(), log)) { return fail(log); }
                        }
                    }
                    // Explicit benchmark-only instance edits preserve the authored
                    // mesh, OpenPBR surface inputs, textures, lighting and camera.
                    for (const auto& override : spec.value("materialOverrides", Json::array())) {
                        const auto index = override.at("index").get<int32_t>();
                        if (index < 0 || size_t(index) >= document.materials().size()) {
                            return fail("Baseline material override index out of range");
                        }
                        auto material = document.materials()[index];
                        if (override.contains("alphaMode")) { material.alphaMode = override.at("alphaMode").get<std::string>(); }
                        if (override.contains("alphaCutoff")) { material.alphaCutoff = override.at("alphaCutoff").get<float>(); }
                        if (override.contains("valueProgram")) {
                            material.valueProgram = override.at("valueProgram").is_null() ? std::string{} : override.at("valueProgram").dump();
                        }
                        if (override.contains("valueParameters")) {
                            const auto& params = override.at("valueParameters");
                            material.valueParameters = {};
                            for (size_t i = 0; i < std::min(params.size(), material.valueParameters.size()); ++i) {
                                material.valueParameters[i] = params[i].get<float>();
                            }
                        }
                        if (!document.setMaterialProperties(index, material)) {
                            return fail("Baseline material override failed");
                        }
                    }
                    preview.bindRuntimeScene(&document);
                    preview.setEnvironment(document.environment());
                    auto lighting = document.lighting();
                    if (artifact) { lighting.autoExposure.enabled = false; }
                    if (!preview.setLighting(lighting)) { return fail("Invalid baseline lighting"); }
                } else if (spec.contains("environment")) {
                    const auto& env = spec.at("environment");
                    preview.setEnvironment({.enabled = true, .path = (root / env.at("path").get<std::string>()).string(),
                        .intensity = env.at("intensity"), .rotationDegrees = env.at("rotationDegrees"), .visible = true});
                    scene::LightingSettings lighting;
                    lighting.autoExposure.enabled = false;
                    if (!preview.setLighting(lighting)) { return fail("Invalid fiber lighting"); }
                }
                if (artifact && spec.contains("environment")) {
                    const auto& env = spec.at("environment");
                    preview.setEnvironment({.enabled = true, .path = (root / env.at("path").get<std::string>()).string(),
                        .intensity = env.at("intensity"), .rotationDegrees = env.at("rotationDegrees"), .visible = true});
                }
                if (spec.value("manualExposure", false)) {
                    auto lighting = spec.at("scene").is_null() ? scene::LightingSettings{} : document.lighting();
                    lighting.autoExposure.enabled = false;
                    lighting.exposureEV100 = spec.value("exposureEV100", 0.0f);
                    if (!preview.setLighting(lighting)) { return fail("Invalid explicit baseline exposure"); }
                }
                if (spec.contains("lighting")) {
                    const auto& sun = spec.at("lighting").at("sun");
                    const auto direction = sun.at("direction").get<std::array<float, 3>>();
                    const auto color = sun.value("color", std::array<float, 3>{1, 1, 1});
                    environment::WorldEnvironment environment;
                    environment.sun.enabled = true;
                    environment.sun.direction = {direction[0], direction[1], direction[2]};
                    environment.sun.color = {color[0], color[1], color[2]};
                    environment.sun.illuminance = sun.at("illuminance");
                    environment.sun.angularRadius = sun.at("angularRadius");
                    if (!preview.setWorldEnvironment(environment)) { return fail("Invalid explicit baseline sun"); }
                }
                Json viewCamera;
                const bool useView = spec.value("useRenderView", false);
                if (useView) {
                    const auto cameraNode = spec.value("renderViewCameraNode", std::string("PathTrace"));
                    auto* node = graph.findNode(cameraNode);
                    if (!node || !node->properties.contains("camera")) {
                        return fail("Differential RenderView requires an explicit camera: " + cameraNode);
                    }
                    viewCamera = node->properties.at("camera");
                    view.setRenderResolution(spec.at("width"), spec.at("height"));
                    if (!view.setCameraProperties(viewCamera)) { return fail("Invalid RenderView camera"); }
                    node->properties.erase("camera");
                    preview.bindRenderView(&view);
                }
                if (artifact) {
                    ShaderArtifactFixture::require(!spec.at("scene").is_null() && !useView,
                        "Artifact request 146 requires an inspected scene and pass camera (GLOBAL_VIEW=0)");
                    report["artifact_cases"].at(*artifactCaseIndex)["scene_eligibility"] =
                        artifact->inspectScene(document, Json::parse(serializeRenderGraphToString(graph)));
                    artifact->verifyInputsUnchanged();
                }
                if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, synchronizationValidation)) {
                    return fail("Baseline device initialization failed; no baseline produced");
                }
                const uint32_t width = spec.at("width"), height = spec.at("height");
                Json result = spec;
                if (spec.contains("materialOverrides")) {
                    result["resolvedMaterials"] = Json::array();
                    for (const auto& material : document.materials()) {
                        result["resolvedMaterials"].push_back({{"name", material.name}, {"alphaMode", material.alphaMode},
                            {"alphaCutoff", material.alphaCutoff}, {"valueProgram", material.valueProgram},
                            {"valueParameters", material.valueParameters}});
                    }
                }
                result["frameSequence"] = {{"captureFrame", caseFrames - 1}, {"executionIds", Json::array()},
                    {"firstEnvironmentReadyFrame", nullptr}};
                ArtifactReportGuard traceCaseReport;
                if (nsightTraceFrame) {
                    result["sdkTrace"] = {{"frame", *nsightTraceFrame}, {"frames", 1},
                        {"complete", false}, {"artifactVerified", false}};
                    traceCaseReport.persist = [&]() { report["cases"].push_back(result); };
                }
                result["frames"] = Json::array();
                result["warmup"] = Json::array();
                const auto cpuTimingSections = spec.value("cpuTimingSections", std::vector<std::string>{});
                result["environmentTransitions"] = Json::array();
                Json previousEnvironment;
                result["resolvedGraph"] = Json::parse(serializeRenderGraphToString(graph));
                result["captures"] = Json::array();
                const auto captureOutput = [&](const std::string& outputName, uint32_t frame) {
                    const auto& bytes = preview.readbackBytes();
                    if (bytes.empty()) { throw std::runtime_error("Empty differential capture: " + outputName); }
                    const auto filename = id + "-" + std::to_string(frame) + "-" + outputName + ".bin";
                    std::ofstream file(captureRoot / filename, std::ios::binary);
                    file.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
                    if (!file) { throw std::runtime_error("Cannot write differential capture"); }
                    result["captures"].push_back({{"output", outputName}, {"frame", frame}, {"file", filename},
                        {"bytes", bytes.size()}, {"format", static_cast<uint32_t>(preview.readbackFormat())}});
                };
                auto cloudReceipt = spec.value("physicalCloudReceipt", false) ? std::make_unique<PhysicalCloudFinalReceipt>() : nullptr;
                const bool captureShadowRays = spec.value("captureShadowRays", false);
                if (captureShadowRays) {
                    const auto* shadows = graph.findNode("Shadows");
                    const auto outputs = spec.value("captureOutputs", std::vector<std::string>{});
                    if (artifact || nsightTraceFrame || !spec.value("captureTessellationGeometry", false) || !shadows ||
                        shadows->properties.value("sigmaDenoise", true) ||
                        shadows->properties.value("diagnosticSampleFrame", UINT32_MAX) != 0u ||
                        shadows->properties.value("diagnosticCaptureRays", false) ||
                        spec.at("output") != "Deferred.color" || spec.contains("cameraFrames") || spec.contains("guideCameraStep") ||
                        std::find(outputs.begin(), outputs.end(), "Shadows.shadow") == outputs.end()) {
                        return fail("Shadow-ray capture requires final geometry, fixed sample frame 0, SIGMA off, Deferred.color and an ordinary Shadows.shadow capture");
                    }
                }
                Json shadowManifest;
                std::vector<uint8_t> capturedShadowVisibility;
                if (spec.value("captureTessellationGeometry", false) &&
                    (!spec.value("captureTessellationNativeSizes", false) || !spec.value("tessellationReceipt", false))) {
                    return fail("Geometry encoding diagnostics require final tessellation counts and native sizes");
                }
                auto tessellationReceipt = spec.value("tessellationReceipt", false) ?
                    std::make_unique<TessellationFinalReceipt>(spec.value("captureTessellationNativeSizes", false),
                        spec.value("captureTessellationGeometry", false), captureShadowRays) : nullptr;
                if (cloudReceipt && tessellationReceipt) { return fail("Choose one final publication receipt"); }
                std::unique_ptr<AccumulationCountReceipt> accumulation;
                uint32_t primeFrames = 0;
                if (spec.contains("streamingPrimeFrames")) {
                    const auto& requested = spec.at("streamingPrimeFrames");
                    const auto output = spec.at("output").get<std::string>();
                    const auto pass = output.substr(0, output.find('.'));
                    const auto* node = graph.findNode(pass);
                    if (!requested.is_number_unsigned() || requested == 0 || requested.get<uint64_t>() > UINT32_MAX - caseFrames ||
                        output != pass + ".color" || !node || node->type != "ScenePathTracePass" || cloudReceipt || tessellationReceipt ||
                        !node->runtimeProperties.value("accumulate", node->properties.value("accumulate", true)) ||
                        node->runtimeProperties.value("samples", node->properties.at("samples")) != spec.at("samplesPerFrame") ||
                        uint64_t(caseFrames) * spec.at("samplesPerFrame").get<uint32_t>() != spec.at("accumulatedSpp")) {
                        return fail(id + ": streaming priming requires an accumulating PT case with an explicit sample budget");
                    }
                    primeFrames = requested.get<uint32_t>();
                    result["frameSequence"]["streamingPrime"] = primeMaterialStreaming(preview, graph, *node, width, height, primeFrames);
                    accumulation = std::make_unique<AccumulationCountReceipt>(pass);
                }
                for (uint32_t frame = 0; frame < caseFrames; ++frame) {
                    if (freezeStreamingFrame && frame == *freezeStreamingFrame) {
                        const auto* node = graph.findNode(freezeStreamingNode);
                        if (!node || !graph.setNodeRuntimeProperty(node->id, freezeProperty, true)) {
                            return fail("Cannot freeze streaming after priming: " + freezeStreamingNode);
                        }
                        result["streamingFreeze"] = {{"node", freezeStreamingNode}, {"appliedFrame", frame}, {"property", freezeProperty}};
                    }
                    if (spec.contains("cameraFrames")) {
                        for (const auto& change : spec.at("cameraFrames")) {
                            if (change.at("frame") == frame) {
                                const auto* node = graph.findNode(change.at("node").get<std::string>());
                                if (!node) { return fail("Camera sequence node missing"); }
                                if (useView) {
                                    viewCamera = change.at("camera");
                                    if (!view.setCameraProperties(viewCamera)) { return fail("Invalid moving camera"); }
                                    if (change.value("cameraCut", false)) { view.cameraCut(); }
                                } else {
                                    graph.setNodeRuntimeProperty(node->id, "camera", change.at("camera"));
                                }
                            }
                        }
                    }
                    const bool differentialCapture = std::find(captureFrames.begin(), captureFrames.end(), frame) != captureFrames.end();
                    const bool capture = frame + 1 == caseFrames || differentialCapture;
                    preview.setRawReadbackEnabled(capture);
                    const bool proofFrame = (cloudReceipt || tessellationReceipt || accumulation) && frame + 1 == caseFrames;
                    const auto rendered = [&]() {
                        const auto* shadows = captureShadowRays && proofFrame ? graph.findNode("Shadows") : nullptr;
                        if (shadows && !graph.setNodeRuntimeProperty(shadows->id, "diagnosticCaptureRays", true)) {
                            throw std::runtime_error("Cannot enable final shadow-ray capture");
                        }
                        if (proofFrame) {
                            IRenderDebugObserver* observer = accumulation.get();
                            if (cloudReceipt) { observer = cloudReceipt.get(); }
                            if (tessellationReceipt) { observer = tessellationReceipt.get(); }
                            preview.setDebugObserver(observer);
                        }
                        struct Reset
                        {
                            RenderGraphPreviewRenderer& preview;
                            RenderGraph& graph;
                            bool active;
                            std::optional<uint32_t> shadowPass;
                            ~Reset()
                            {
                                if (active) { preview.setDebugObserver(nullptr); }
                                if (shadowPass) { graph.setNodeRuntimeProperty(*shadowPass, "diagnosticCaptureRays", false); }
                            }
                        } reset{preview, graph, proofFrame, shadows ? std::optional<uint32_t>(shadows->id) : std::nullopt};
                        bool traceActive = false;
                        ArtifactReportGuard traceCleanup;
                        if (nsightTraceFrame && frame == *nsightTraceFrame) {
                            traceCleanup.persist = [&]() {
                                if (!traceActive) { return; }
                                // A failed render may return before its normal submission drain.
                                const auto* host = preview.subsystemHost();
                                if (!host || !host->device() || !host->device()->waitIdle()) {
                                    result["sdkTrace"]["cleanupDrainFailed"] = true;
                                }
                                std::string error;
                                if (!profiling::endExternalNsightGpuTrace(error)) {
                                    result["sdkTrace"]["cleanupError"] = error;
                                }
                            };
                            // The preceding non-readback render returned after draining submissions.
                            std::string error;
                            if (!profiling::beginExternalNsightGpuTrace(error)) {
                                result["sdkTrace"]["error"] = error;
                                throw std::runtime_error(error);
                            }
                            traceActive = true;
                        }
                        auto rendered = preview.render(graph, width, height, spec.at("output").get<std::string>(), capture);
                        if (traceActive && rendered) {
                            // Successful preview.render also drains the captured frame before returning.
                            std::string error;
                            if (!profiling::endExternalNsightGpuTrace(error)) {
                                result["sdkTrace"]["error"] = error;
                                throw std::runtime_error(error);
                            }
                            traceActive = false;
                            result["sdkTrace"]["complete"] = true;
                        }
                        return rendered;
                    }();
                    if (!rendered) {
                        return fail(id + ": render failed at frame " + std::to_string(frame) + " (" +
                            resultToString(rendered) + "), last graph log: " + preview.lastLog());
                    }
                    // The executor assigns this frame index to the pass context.
                    // PT uses it for sampleFrame unless the graph pins a diagnostic value.
                    const auto execution = preview.executionStats().executionId;
                    if (accumulation && execution != uint64_t(primeFrames) + frame) {
                        return fail(id + ": frame " + std::to_string(frame) + " has unexpected execution ID " + std::to_string(execution));
                    }
                    result["frameSequence"]["executionIds"].push_back(execution);
                    if (artifactFailureLog(preview.lastLog())) {
                        return fail(id + ": material compilation fallback: " + preview.lastLog());
                    }
                    if (artifact && (artifactFailureLog(preview.lastLog()) || artifact->rejected() != caseRejectedBefore)) {
                        return fail(id + ": rejected artifact request or error-material fallback: " + preview.lastLog());
                    }
                    if (differentialCapture) { captureOutput(spec.at("output"), frame); }
                    const auto* environment = preview.subsystemHost()->get<EnvironmentLightingSubsystem>();
                    if (spec.value("requireEnvironment", true) && !environment) {
                        return fail("Baseline environment subsystem missing");
                    }
                    if (environment) {
                        const auto& snapshot = environment->snapshot();
                        auto& ready = result["frameSequence"]["firstEnvironmentReadyFrame"];
                        if (ready.is_null() && snapshot.status == EnvironmentLightingStatus::Ready && snapshot.mapAvailable) {
                            ready = frame;
                        }
                        Json environmentState = {{"status", static_cast<uint32_t>(snapshot.status)},
                            {"resourceRevision", snapshot.resourceRevision}, {"mapAvailable", snapshot.mapAvailable}};
                        if (environmentState != previousEnvironment) {
                            previousEnvironment = environmentState;
                            environmentState["frame"] = frame;
                            result["environmentTransitions"].push_back(std::move(environmentState));
                        }
                        if (spec.value("requireEnvironment", true) &&
                            (snapshot.status != EnvironmentLightingStatus::Ready || !snapshot.mapAvailable)) {
                            return fail(id + ": environment not ready at frame " + std::to_string(frame) +
                                " (status " + std::to_string(static_cast<uint32_t>(snapshot.status)) +
                                ", mapAvailable " + (snapshot.mapAvailable ? "true" : "false") +
                                ", revision " + std::to_string(snapshot.resourceRevision) + ") " + snapshot.error);
                        }
                    }
                    std::vector<RenderGraphExecutionStats> completed;
                    if (!preview.collectCompletedGpuExecutionStats().transform([&](auto value) { completed = std::move(value); })) {
                        return fail("Baseline timestamp readback failed");
                    }
                    if (frame >= warmup + count) { continue; }
                    if (completed.size() != 1 || !completed[0].gpuTimingAvailable || completed[0].profilingOverflow) {
                        return fail("Missing, ambiguous or overflowed GPU timestamp frame");
                    }
                    const auto& stats = completed[0];
                    Json timing = {{"frame", frame}, {"executionId", stats.executionId}, {"graphMs", stats.gpuMilliseconds},
                        {"warmup", frame < warmup},
                        {"asyncComputeBranches", stats.asyncComputeBranches},
                        {"nodes", Json::array()}, {"streaming", Json::array()}};
                    for (const auto& stream : stats.streaming) {
                        timing["streaming"].push_back({{"passName", stream.passName}, {"assetPath", stream.assetPath},
                            {"diagnosticSourceIdentity", stream.diagnosticSourceIdentity},
                            {"tessellationIdentity", stream.tessellationIdentity},
                            {"originalTopologyHash", stream.originalTopologyHash},
                            {"primitiveMetadataHash", stream.primitiveMetadataHash},
                            {"residentPages", stream.residentPages}, {"textureResidentBytes", stream.textureResidentBytes}});
                    }
                    for (const auto& node : stats.nodes) {
                        Json entry = {{"name", node.name}, {"gpuMs", node.gpuTimingAvailable ? Json(node.gpuMilliseconds) : Json(nullptr)},
                            {"queue", static_cast<uint32_t>(node.queue)},
                            {"sections", Json::array()}};
                        for (const auto& section : node.sections) {
                            entry["sections"].push_back({{"name", section.name}, {"parent", section.parent},
                                {"gpuMs", section.gpuTimingAvailable ? Json(section.gpuMilliseconds) : Json(nullptr)}});
                            if (std::ranges::find(cpuTimingSections, section.name) != cpuTimingSections.end()) {
                                entry["sections"].back()["cpuMs"] = section.cpuMilliseconds;
                            }
                        }
                        timing["nodes"].push_back(std::move(entry));
                    }
                    result[frame < warmup ? "warmup" : "frames"].push_back(std::move(timing));
                }
                if (accumulation) {
                    const float actual = accumulation->read();
                    if (actual != float(caseFrames)) {
                        return fail(id + ": GPU history contains " + std::to_string(actual) +
                            " frames, expected " + std::to_string(caseFrames) + ". Check streaming and history resets.");
                    }
                    result["frameSequence"]["accumulatedFrames"] = uint32_t(actual);
                }
                if (tessellationReceipt) {
                    if (!tessellationReceipt->captured || !tessellationReceipt->completed) {
                        const auto& receipt = *tessellationReceipt;
                        return fail("Missing final production CLAS tessellation count receipt: " + Json{
                            {"readbackAllocated", receipt.buffer != nullptr}, {"afterPassSeen", receipt.afterPassSeen},
                            {"bindingSeen", receipt.bindingSeen}, {"copyRecorded", receipt.captured},
                            {"executionCompleted", receipt.completed}}.dump());
                    }
                    auto& buffer = *tessellationReceipt->buffer;
                    const void* mapped = buffer.map();
                    if (!mapped) { return fail("Cannot map CLAS tessellation receipt"); }
                    buffer.invalidate();
                    std::array<uint32_t, 6> statistics;
                    std::memcpy(statistics.data(), mapped, sizeof(statistics));
                    buffer.unmap();
                    const std::array<uint32_t, 4> counts{statistics[0], statistics[1], statistics[2], statistics[3]};
                    result["tessellationCounts"] = counts;
                    result["templateBoundFallbacks"] = statistics[4];
                    result["templateBoundFallbackObserved"] = statistics[5] != 0;
                    result["templatePoolGeneration"] = tessellationReceipt->templatePoolGeneration;
                    if (counts[0] == 0 || counts[1] == 0 || counts[2] != 0 || counts[3] != 0) {
                        return fail("CLAS tessellation benchmark produced empty or rejected work");
                    }
                    if (spec.value("captureTessellationNativeSizes", false)) {
                        if (!tessellationReceipt->sizesCaptured || !tessellationReceipt->sizesBuffer) {
                            return fail("Missing final native CLAS size receipt");
                        }
                        auto& sizesBuffer = *tessellationReceipt->sizesBuffer;
                        if (uint64_t(counts[0]) * sizeof(uint32_t) > sizesBuffer.desc().size) {
                            return fail("Native CLAS count exceeds size receipt capacity");
                        }
                        const void* sizesMapped = sizesBuffer.map();
                        if (!sizesMapped) { return fail("Cannot map native CLAS size receipt"); }
                        sizesBuffer.invalidate();
                        std::vector<uint32_t> sizes(counts[0]);
                        std::memcpy(sizes.data(), sizesMapped, sizes.size() * sizeof(uint32_t));
                        sizesBuffer.unmap();
                        uint64_t total = 0;
                        for (const auto size : sizes) {
                            if (!size) { return fail("Native CLAS size receipt contains an empty cluster"); }
                            total += size;
                        }
                        const auto file = id + "-CLASSizes.bin";
                        const auto bytes = sizes.size() * sizeof(uint32_t);
                        std::ofstream receipt(captureRoot / file, std::ios::binary);
                        receipt.write(reinterpret_cast<const char*>(sizes.data()), bytes);
                        if (!receipt) { return fail("Cannot write native CLAS size receipt"); }
                        result["nativeCLASSizeReceipt"] = {{"file", file}, {"count", sizes.size()}, {"bytes", bytes},
                            {"totalBytes", total}, {"minBytes", *std::min_element(sizes.begin(), sizes.end())},
                            {"maxBytes", *std::max_element(sizes.begin(), sizes.end())}};
                        if (tessellationReceipt->boundsSeen) {
                            if (!tessellationReceipt->boundsCaptured) { return fail("Missing native template bound receipt"); }
                            auto& bounds = *tessellationReceipt->boundsBuffer;
                            const void* mappedBounds = bounds.map();
                            if (!mappedBounds) { return fail("Cannot map native template bound receipt"); }
                            bounds.invalidate();
                            std::array<float, 6> values;
                            std::memcpy(values.data(), mappedBounds, sizeof(values));
                            bounds.unmap();
                            const auto boundsFile = id + "-CLASBounds.bin";
                            std::ofstream output(captureRoot / boundsFile, std::ios::binary);
                            output.write(reinterpret_cast<const char*>(values.data()), sizeof(values));
                            if (!output) { return fail("Cannot write native template bound receipt"); }
                            result["nativeCLASBoundsReceipt"] = {{"file", boundsFile}, {"bytes", sizeof(values)}, {"values", values}};
                        }
                    }
                    if (spec.value("captureTessellationGeometry", false)) {
                        const auto& receipt = *tessellationReceipt;
                        if (!receipt.leavesCaptured || !receipt.verticesCaptured || !receipt.instancesCaptured || !receipt.tlasInstancesCaptured) {
                            return fail("Missing actual CLAS geometry encoding receipt");
                        }
                        const auto read = [&](Buffer& source, size_t bytes, void* destination) {
                            if (bytes > source.desc().size) { throw std::runtime_error("CLAS geometry receipt exceeds buffer"); }
                            const void* data = source.map();
                            if (!data) { throw std::runtime_error("Cannot map CLAS geometry receipt"); }
                            source.invalidate();
                            std::memcpy(destination, data, bytes);
                            source.unmap();
                        };
                        std::vector<StreamCLASTessellationLeaf> leaves(counts[0]);
                        std::vector<StreamCLASTessellationVertex> vertices(size_t(counts[0]) * METALLIC_TESS_VERTICES_PER_PATCH);
                        read(*receipt.leavesBuffer, leaves.size() * sizeof(leaves[0]), leaves.data());
                        read(*receipt.verticesBuffer, vertices.size() * sizeof(vertices[0]), vertices.data());
                        for (size_t patch = 0; patch < leaves.size(); ++patch) {
                            if (leaves[patch].vertexCount > METALLIC_TESS_VERTICES_PER_PATCH) {
                                return fail("Invalid live vertex count in geometry encoding receipt");
                            }
                            // Do not export uninitialized, unused GPU allocation contents.
                            // Every live vertex word is preserved exactly, including its domain.
                            std::fill(vertices.begin() + patch * METALLIC_TESS_VERTICES_PER_PATCH + leaves[patch].vertexCount,
                                vertices.begin() + (patch + 1) * METALLIC_TESS_VERTICES_PER_PATCH, StreamCLASTessellationVertex{});
                        }
                        std::vector<uint32_t> sizes(counts[0]);
                        read(*receipt.sizesBuffer, sizes.size() * sizeof(sizes[0]), sizes.data());
                        std::vector<RayTracingGPUInstance> tlasInstances(receipt.instanceCount);
                        read(*receipt.tlasInstancesBuffer, tlasInstances.size() * sizeof(tlasInstances[0]), tlasInstances.data());
                        Json geometry = {{"schemaVersion", 1}, {"patchCount", counts[0]},
                            {"verticesPerPatch", METALLIC_TESS_VERTICES_PER_PATCH},
                            {"trianglesPerPatch", METALLIC_TESS_TRIANGLES_PER_PATCH},
                            {"leafStride", sizeof(leaves[0])}, {"vertexStride", sizeof(vertices[0])},
                            {"instanceCount", receipt.instanceCount}, {"instanceStride", sizeof(MeshletStreamGPUInstance)},
                            {"tlasInstanceStride", sizeof(RayTracingGPUInstance)}, {"generatedBaseClusterId", receipt.generatedBaseClusterId},
                            {"unusedVertexSlotsZeroed", true}, {"sha256", Json::object()},
                            {"frame", caseFrames - 1}, {"scope", "final untimed frame; actual live GPU vertices unchanged"}};
                        const auto save = [&](const char* key, const char* suffix, const void* data, size_t bytes) {
                            const auto file = id + suffix;
                            std::ofstream output(captureRoot / file, std::ios::binary);
                            output.write(static_cast<const char*>(data), std::streamsize(bytes));
                            if (!output) { throw std::runtime_error("Cannot write CLAS geometry encoding receipt"); }
                            geometry[key] = file;
                            geometry["sha256"][file] = debug::debugSha256(std::span(static_cast<const uint8_t*>(data), bytes));
                        };
                        save("leavesFile", "-CLASLeaves.bin", leaves.data(), leaves.size() * sizeof(leaves[0]));
                        save("verticesFile", "-CLASVertices.bin", vertices.data(), vertices.size() * sizeof(vertices[0]));
                        save("countsFile", "-CLASCounts.bin", statistics.data(), sizeof(statistics));
                        save("sizesFile", "-CLASGeometrySizes.bin", sizes.data(), sizes.size() * sizeof(sizes[0]));
                        save("instancesFile", "-CLASInstances.bin", receipt.instances.data(), receipt.instances.size() * sizeof(receipt.instances[0]));
                        save("tlasInstancesFile", "-CLASTLASInstances.bin", tlasInstances.data(), tlasInstances.size() * sizeof(tlasInstances[0]));
                        for (const auto& stream : result["frames"].back()["streaming"]) {
                            if (stream.at("passName") == "VBuffer") {
                                geometry["identity"] = Json::parse(stream.at("tessellationIdentity").get<std::string>());
                            }
                        }
                        if (!geometry.contains("identity") || !result.contains("nativeCLASBoundsReceipt")) {
                            return fail("Encoding receipt requires bounded VBuffer identity and actual bounds");
                        }
                        geometry["templateBounds"] = result["nativeCLASBoundsReceipt"]["values"];
                        if (geometry["identity"].at("templatePoolGeneration") != receipt.templatePoolGeneration ||
                            geometry["identity"].at("templateBounds") != geometry["templateBounds"]) {
                            return fail("Final encoding receipt changed its bounded template pool");
                        }
                        const auto file = id + "-Geometry.json";
                        const auto serialized = geometry.dump(2);
                        std::ofstream output(captureRoot / file, std::ios::binary);
                        output.write(serialized.data(), std::streamsize(serialized.size()));
                        if (!output) { return fail("Cannot write CLAS encoding manifest"); }
                        result["nativeCLASGeometryReceipt"] = {{"file", file}, {"patchCount", counts[0]}};
                        if (captureShadowRays) {
                            if (!receipt.shadowRaysCaptured || !receipt.shadowParametersCaptured ||
                                receipt.shadowMetadata.at("width") != width || receipt.shadowMetadata.at("height") != height ||
                                receipt.shadowParameters.shape[1] != 0.0f || receipt.shadowParameters.view.frame[0] != 0u) {
                                return fail("Missing/mismatched final production shadow-ray receipt");
                            }
                            std::vector<ShadowRayCaptureRecord> rays(size_t(width) * height);
                            read(*receipt.shadowRaysBuffer, rays.size() * sizeof(rays[0]), rays.data());
                            uint64_t activeRays = 0, hitRays = 0, proceedCalls = 0, candidates = 0, accepted = 0;
                            capturedShadowVisibility.resize(rays.size());
                            for (size_t pixel = 0; pixel < rays.size(); ++pixel) {
                                const auto& ray = rays[pixel];
                                if (ray.active > 1 || ray.hit > ray.active || !std::isfinite(ray.rawCommittedT) ||
                                    !std::isfinite(ray.shadowDistance) || !std::isfinite(ray.penumbra) ||
                                    ray.visibility != (ray.hit ? 0.0f : 1.0f) ||
                                    (ray.hit && (ray.rawCommittedT < ray.tMin || ray.rawCommittedT > ray.tMax)) ||
                                    (!ray.hit && ray.rawCommittedT != -1.0f)) {
                                    return fail("Invalid captured production shadow ray at pixel " + std::to_string(pixel));
                                }
                                activeRays += ray.active; hitRays += ray.hit; proceedCalls += ray.proceedCalls;
                                candidates += ray.nonOpaqueCandidates; accepted += ray.acceptedCandidates;
                                capturedShadowVisibility[pixel] = ray.visibility == 0.0f ? 0u : 255u;
                            }
                            if (!activeRays || !hitRays || hitRays == activeRays) { return fail("Shadow capture must contain actual hits and misses"); }
                            shadowManifest = {{"schemaVersion", 1}, {"geometryFile", file},
                                {"geometryManifestSha256", debug::debugSha256(serialized)},
                                {"recordStride", sizeof(ShadowRayCaptureRecord)}, {"rayCount", rays.size()},
                                {"width", width}, {"height", height}, {"frame", caseFrames - 1},
                                {"queryFlags", 0}, {"queryMask", 255}, {"activeCount", activeRays}, {"hitCount", hitRays},
                                {"totalProceedCalls", proceedCalls}, {"totalNonOpaqueCandidates", candidates}, {"totalAcceptedCandidates", accepted},
                                {"captureShaderSha256", receipt.shadowMetadata.at("captureShaderSha256")},
                                {"ordinaryShaderSha256", receipt.shadowMetadata.at("ordinaryShaderSha256")},
                                {"shaderMacro", "METALLIC_SHADOW_RAY_CAPTURE=1"}, {"timingInstrumented", true},
                                {"queryCounterScope", "shader-visible calls/candidates, not hardware node/triangle tests"},
                                {"dispatchMetadata", receipt.shadowMetadata}, {"sha256", Json::object()}};
                            const auto saveShadow = [&](const char* key, const char* suffix, const void* data, size_t bytes) {
                                const auto filename = id + suffix;
                                std::ofstream binary(captureRoot / filename, std::ios::binary);
                                binary.write(static_cast<const char*>(data), std::streamsize(bytes));
                                if (!binary) { throw std::runtime_error("Cannot write production shadow-ray receipt"); }
                                shadowManifest[key] = filename;
                                shadowManifest["sha256"][filename] = debug::debugSha256(std::span(static_cast<const uint8_t*>(data), bytes));
                            };
                            saveShadow("recordsFile", "-ShadowRays.bin", rays.data(), rays.size() * sizeof(rays[0]));
                            saveShadow("parametersFile", "-ShadowParameters.bin", &receipt.shadowParameters, sizeof(receipt.shadowParameters));
                            saveShadow("visibilityFile", "-CapturedShadow.r8", capturedShadowVisibility.data(), capturedShadowVisibility.size());
                        }
                    }
                }
                if (cloudReceipt) {
                    const auto* vbuffer = graph.findNode("VBuffer");
                    if (!vbuffer || !cloudReceipt->captured || !cloudReceipt->valid || !cloudReceipt->completed || cloudReceipt->executions != 1) {
                        return fail("Missing/invalid final physical cloud publication receipt");
                    }
                    const auto& camera = vbuffer->properties.at("camera");
                    const auto eye = camera.at("eye").get<std::array<float, 3>>();
                    if (camera.value("projection", std::string{}) != "orthographic" || camera.value("orthoHeight", 0.0f) != 3.0f ||
                        eye != std::array<float,3>{0,2200,4} || camera.at("center") != Json::array({0,2200,0}) ||
                        camera.at("up") != Json::array({0,1,0}) || width != 128 || height != 128 ||
                        !std::equal(eye.begin(), eye.end(), cloudReceipt->parameters.observerWorldTop.begin())) { return fail("Orthographic actual-origin receipt mismatch"); }
                    const auto& p = cloudReceipt->parameters;
                    const double altitude = std::hypot(double(p.observerPlanetBottom[0]), double(p.observerPlanetBottom[1]), double(p.observerPlanetBottom[2])) - p.observerPlanetBottom[3];
                    if (p.observerPlanetBottom[3] != 6360.0f || p.observerWorldTop[3] != 6460.0f ||
                        p.cloudLayer != std::array<float,4>{1.5f,4.0f,1.0f,1.0f} || !(altitude > 2.19 && altitude < 2.21)) { return fail("Camera must be inside active spherical cloud layer"); }
                    const auto file = id + "-physical-parameters.bin";
                    std::ofstream receipt(captureRoot / file, std::ios::binary);
                    receipt.write(reinterpret_cast<const char*>(cloudReceipt->bytes.data()), cloudReceipt->bytes.size());
                    if (!receipt) { return fail("Cannot write physical publication receipt"); }
                    result["physicalCloudReceipt"] = {{"frame", caseFrames - 1}, {"observedTimedFrames", 0}, {"parameterFile", file},
                        {"bytes", cloudReceipt->bytes.size()}, {"memoryLocation", "HostUpload"}, {"environmentSource", "PhysicalAtmosphere"}, {"role", "PhysicalAtmosphere.parameters"},
                        {"publication", cloudReceipt->publication}, {"cloudLayer", cloudReceipt->parameters.cloudLayer},
                        {"cloudOptics", p.cloudOptics}, {"observerWorldTop", p.observerWorldTop}, {"observerPlanetBottom", p.observerPlanetBottom},
                        {"observerAltitudeKm", altitude}, {"resolvedCamera", camera}, {"cornerSampleOrigin", {-1.48828125,2201.48828125,4.0}},
                        {"originBounds", {{"minimum", {-1.48828125,2198.51171875,4.0}}, {"maximum", {1.48828125,2201.48828125,4.0}}}},
                        {"actualOriginCondition", true}, {"projectionProofScope", "resolved graph + actual observer packet + unchanged ScenePathMath; not GPU branch counter"}};
                }
                const auto format = preview.readbackFormat();
                const bool half = format == Format::RGBA16Sfloat;
                if (!half && format != Format::RGBA32Sfloat) { return fail("Baseline must be linear HDR"); }
                const auto& bytes = preview.readbackBytes();
                const size_t expectedBytes = size_t(width) * height * (half ? 8 : 16);
                if (bytes.size() != expectedBytes) {
                    return fail("Truncated HDR capture: " + Json{{"actualBytes", bytes.size()}, {"expectedBytes", expectedBytes},
                        {"format", half ? "RGBA16F" : "RGBA32F"}, {"declaredExtent", {width, height}},
                        {"actualExtent", {preview.width(), preview.height()}}}.dump());
                }
                uint64_t nonfiniteComponents = 0;
                for (size_t i = 0; i < bytes.size(); i += half ? 2 : 4) {
                    if (half) {
                        uint16_t bits; std::memcpy(&bits, bytes.data() + i, 2);
                        if ((bits & 0x7c00u) == 0x7c00u) { ++nonfiniteComponents; }
                    } else {
                        float value; std::memcpy(&value, bytes.data() + i, 4);
                        if (!std::isfinite(value)) { ++nonfiniteComponents; }
                    }
                }
                const auto filename = id + (half ? ".rgba16f" : ".rgba32f");
                std::ofstream raw(captureRoot / filename, std::ios::binary);
                raw.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
                if (!raw) { return fail("Baseline HDR write failed"); }
                result["image"] = filename;
                result["format"] = half ? "RGBA16F" : "RGBA32F";
                result["nonfiniteComponents"] = nonfiniteComponents;
                result["validHDR"] = nonfiniteComponents == 0;
                // Additional guides are captured after the timing window. Every arm
                // executes the same frame sequence; no readback enters timed frames.
                uint32_t captureFrame = caseFrames;
                for (const auto& outputName : spec.value("captureOutputs", std::vector<std::string>{})) {
                    if (spec.contains("guideCameraStep")) {
                        const auto& step = spec.at("guideCameraStep");
                        const auto* node = graph.findNode(step.at("node").get<std::string>());
                        if (!node) { return fail("Guide camera node missing"); }
                        auto camera = useView ? viewCamera : node->properties.at("camera");
                        for (size_t axis = 0; axis < 3; ++axis) {
                            camera["eye"][axis] = camera["eye"][axis].get<float>() + step.at("delta")[axis].get<float>();
                        }
                        if (useView) {
                            viewCamera = camera;
                            if (!view.setCameraProperties(camera)) { return fail("Invalid guide camera"); }
                        } else {
                            graph.setNodeRuntimeProperty(node->id, "camera", camera);
                        }
                    }
                    preview.setRawReadbackEnabled(true);
                    if (const auto rendered = preview.render(graph, width, height, outputName, true); !rendered) {
                        return fail(id + ": " + outputName + " readback failed at frame " + std::to_string(captureFrame) +
                            " (" + resultToString(rendered) + "), last graph log: " + preview.lastLog());
                    }
                    if (artifact && (artifactFailureLog(preview.lastLog()) || artifact->rejected() != caseRejectedBefore)) {
                        return fail(id + ": rejected artifact request or error-material fallback: " + preview.lastLog());
                    }
                    captureOutput(outputName, captureFrame++);
                    if (captureShadowRays && outputName == "Shadows.shadow") {
                        const auto& ordinary = preview.readbackBytes();
                        if (preview.readbackFormat() != Format::R8Unorm || ordinary.size() != capturedShadowVisibility.size() ||
                            !std::equal(ordinary.begin(), ordinary.end(), capturedShadowVisibility.begin(),
                                [](std::byte a, uint8_t b) { return std::to_integer<uint8_t>(a) == b; })) {
                            return fail("Instrumented production shadow visibility differs from the ordinary full image");
                        }
                        shadowManifest["ordinaryVisibilityFile"] = result["captures"].back().at("file");
                        shadowManifest["ordinaryVisibilitySha256"] = debug::debugSha256(std::span(
                            reinterpret_cast<const uint8_t*>(ordinary.data()), ordinary.size()));
                        shadowManifest["ordinaryVisibilityExact"] = true;
                    }
                }
                if (captureShadowRays) {
                    if (!shadowManifest.value("ordinaryVisibilityExact", false)) { return fail("Missing ordinary shadow equivalence image"); }
                    const auto filename = id + "-ShadowRays.json";
                    const auto serialized = shadowManifest.dump(2);
                    std::ofstream manifest(captureRoot / filename, std::ios::binary);
                    manifest.write(serialized.data(), std::streamsize(serialized.size()));
                    if (!manifest) { return fail("Cannot write production shadow-ray manifest"); }
                    result["shadowRayReceipt"] = {{"file", filename}, {"sha256", debug::debugSha256(serialized)},
                        {"recordStride", sizeof(ShadowRayCaptureRecord)}, {"ordinaryVisibilityExact", true},
                        {"activeCount", shadowManifest.at("activeCount")}, {"hitCount", shadowManifest.at("hitCount")}};
                }
                if (artifact) {
                    ShaderArtifactFixture::require(artifact->consumed() > caseConsumedBefore && artifact->rejected() == caseRejectedBefore,
                        "Artifact was not consumed for this case or a target variant was rejected");
                    ShaderArtifactFixture::require(nonfiniteComponents == 0, "Artifact correctness produced nonfinite HDR");
                    artifact->verifyInputsUnchanged();
                    auto& row = report["artifact_cases"].at(*artifactCaseIndex);
                    row["actual_pipeline_recipes"] = artifact->capturedRecipes(caseRecipeDirectory);
                    row["status"] = "passed";
                    syncArtifact();
                }
                if (auto* streamer = preview.subsystemHost() ? preview.subsystemHost()->get<StreamerSubsystem>() : nullptr) {
                    if (auto* device = preview.device()) { (void)device->waitIdle(); }
                    const auto resources = streamer->manager().activePathTraceResources();
                    if (!resources.empty()) {
                        uint32_t logicalTextureCount = 0, ktxImageCount = 0, residentImageCount = 0;
                        uint32_t refinedImages = 0, requestedImages = 0;
                        uint64_t feedbackFrames = 0, feedbackTotalHits = 0, upgrades = 0, downgrades = 0;
                        uint64_t residentAllocationBytes = 0, budgetBytes = 0;
                        bool streamingEnabled = false;
                        TextureFeedbackWaveHistogramStats combinedHist;
                        for (const auto& res : resources) {
                            res->drainCompletedTextureFeedback();
                            const auto ts = res->textureStats();
                            logicalTextureCount += ts.logicalTextureCount;
                            ktxImageCount += ts.ktxImageCount;
                            residentImageCount += ts.residentImageCount;
                            refinedImages += ts.refinedImages;
                            requestedImages += ts.requestedImages;
                            streamingEnabled |= ts.streamingEnabled;
                            feedbackFrames += ts.feedbackFrames;
                            feedbackTotalHits += ts.feedbackTotalHits;
                            upgrades += ts.upgrades;
                            downgrades += ts.downgrades;
                            residentAllocationBytes += ts.residentAllocationBytes;
                            budgetBytes = std::max(budgetBytes, ts.budgetBytes);
                            const auto hist = res->textureFeedbackWaveHistogramStats();
                            if (hist.enabled) {
                                combinedHist.enabled = true;
                                combinedHist.subgroupSize = std::max(combinedHist.subgroupSize, hist.subgroupSize);
                                combinedHist.capturedFrames += hist.capturedFrames;
                                combinedHist.waveCalls += hist.waveCalls;
                                combinedHist.laneCalls += hist.laneCalls;
                                combinedHist.waveIterations += hist.waveIterations;
                                for (size_t b = 0; b < TextureFeedbackWaveHistogramStats::kBucketCount; ++b) {
                                    combinedHist.distinctKeyWaves[b] += hist.distinctKeyWaves[b];
                                    combinedHist.activeLaneWaves[b] += hist.activeLaneWaves[b];
                                }
                            }
                        }
                        result["textureStreaming"] = {
                            {"logicalTextureCount", logicalTextureCount},
                            {"ktxImageCount", ktxImageCount},
                            {"residentImageCount", residentImageCount},
                            {"streamingEnabled", streamingEnabled},
                            {"feedbackFrames", feedbackFrames},
                            {"feedbackTotalHits", feedbackTotalHits},
                            {"upgrades", upgrades},
                            {"downgrades", downgrades},
                            {"refinedImages", refinedImages},
                            {"requestedImages", requestedImages},
                            {"residentAllocationBytes", residentAllocationBytes},
                            {"budgetBytes", budgetBytes},
                        };
                        if (captureWaveHistogram) {
                            if (!combinedHist.enabled || combinedHist.capturedFrames == 0) {
                                return fail(id + ": textureFeedbackWaveHistogram requested but no diagnostic frames were captured");
                            }
                            result["textureFeedbackWaveHistogram"] = {
                                {"enabled", combinedHist.enabled},
                                {"subgroupSize", combinedHist.subgroupSize},
                                {"capturedFrames", combinedHist.capturedFrames},
                                {"waveCalls", combinedHist.waveCalls},
                                {"laneCalls", combinedHist.laneCalls},
                                {"waveIterations", combinedHist.waveIterations},
                                {"distinctKeyWaves", combinedHist.distinctKeyWaves},
                                {"activeLaneWaves", combinedHist.activeLaneWaves},
                            };
                        }
                    } else if (captureWaveHistogram) {
                        return fail(id + ": textureFeedbackWaveHistogram requested but no active ScenePathTraceResources were found");
                    }
                } else if (captureWaveHistogram) {
                    return fail(id + ": textureFeedbackWaveHistogram requested but StreamerSubsystem is unavailable");
                }
                traceCaseReport.persist = {};
                report["cases"].push_back(std::move(result));
                // Keep completed cases and invalid raw images even if a later case fails.
                std::ofstream(captureRoot / "MaterialBaseline.json") << report.dump(2) << '\n';
                if (nonfiniteComponents && cases.value("version", 1) < 2) {
                    return fail("Nonfinite HDR capture");
                }
            }
            std::ofstream output(captureRoot / "MaterialBaseline.json");
            if (artifact || nsightTraceRequested) { report["status"] = "passed"; syncArtifact(); }
            output << report.dump(2) << '\n';
            if (!output) { return fail("Baseline report write failed"); }
            return RHITestResult::pass("Capture complete; per-case validHDR is the baseline quality gate");
        } catch (const std::exception& error) {
            if (!artifactManifest && !nsightTraceRequested) { throw; }
            return fail(std::string("Material baseline artifact/fixture failure: ") + error.what());
        }
    }
private:
    bool assetRoundTrip_ = false;
};
METALLIC_REGISTER_RHI_TEST(MaterialBaselineTest);

class MaterialAssetBaselineTest final : public MaterialBaselineTest
{
public:
    MaterialAssetBaselineTest() : MaterialBaselineTest(true) {}
};
METALLIC_REGISTER_RHI_TEST(MaterialAssetBaselineTest);

uint64_t scaleSweepSpirvFnv1a64(std::span<const uint32_t> spirv)
{
    uint64_t hash = 14695981039346656037ull;
    const auto* bytes = reinterpret_cast<const uint8_t*>(spirv.data());
    const size_t size = spirv.size() * sizeof(uint32_t);
    for (size_t i = 0; i < size; ++i) {
        hash = (hash ^ bytes[i]) * 1099511628211ull;
    }
    return hash;
}

double scaleSweepMedian(std::vector<double> values)
{
    if (values.empty()) { return 0.0; }
    std::sort(values.begin(), values.end());
    const size_t mid = values.size() / 2;
    return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
}

std::string makeScaleSweepValueProgram(uint32_t programIndex)
{
    using Json = nlohmann::json;
    const double fx = 3.0 + 0.37 * double(programIndex);
    const double fy = 5.0 + 0.53 * double(programIndex);
    const double fz = 7.0 + 0.29 * double(programIndex);
    const double phase = 0.13 * double(programIndex + 1);
    const double uFreq = 2.0 + 0.25 * double((programIndex % 17u) + 1u);
    const double vFreq = 3.0 + 0.31 * double((programIndex / 17u) + 1u);
    const double roughScale = 0.05 + 0.002 * double(programIndex);
    const double metalBias = -0.15 + 0.0012 * double(programIndex);
    const Json posWave = {{"op", "sin"}, {"args", Json::array({
        {{"op", "add"}, {"args", Json::array({
            {{"op", "dot"}, {"args", Json::array({{{"op", "position"}}, Json::array({fx, fy, fz, 0.0})})}},
            phase,
        })}},
    })}};
    const Json uvDot = {{"op", "dot"}, {"args", Json::array({{{"op", "uv"}}, Json::array({uFreq, vFreq, 0.0, 0.0})})}};
    Json pattern;
    switch (programIndex & 3u) {
    case 0:
        pattern = {{"op", "saturate"}, {"args", Json::array({
            {{"op", "mul"}, {"args", Json::array({posWave, {{"op", "cos"}, {"args", Json::array({uvDot})}}})}},
        })}};
        break;
    case 1:
        pattern = {{"op", "saturate"}, {"args", Json::array({
            {{"op", "add"}, {"args", Json::array({
                {{"op", "mul"}, {"args", Json::array({0.5, posWave})}},
                {{"op", "mul"}, {"args", Json::array({0.5, {{"op", "fract"}, {"args", Json::array({uvDot})}}})}},
            })}},
        })}};
        break;
    case 2:
        pattern = {{"op", "saturate"}, {"args", Json::array({
            {{"op", "mul"}, {"args", Json::array({
                {{"op", "noise2D"}, {"args", Json::array({{{"op", "uv"}}, Json::array({uFreq, vFreq, 0.0, 0.0})})}},
                {{"op", "add"}, {"args", Json::array({0.5, {{"op", "mul"}, {"args", Json::array({0.5, posWave})}}})}},
            })}},
        })}};
        break;
    default:
        pattern = {{"op", "smoothstep"}, {"args", Json::array({
            0.15,
            0.85,
            {{"op", "abs"}, {"args", Json::array({
                {{"op", "sub"}, {"args", Json::array({posWave, {{"op", "sin"}, {"args", Json::array({uvDot})}}})}},
            })}},
        })}};
        break;
    }
    const Json program = {
        {"version", 1},
        {"baseColor", {{"op", "mix"}, {"args", Json::array({
            {{"op", "parameter"}, {"index", 0}},
            {{"op", "parameter"}, {"index", 1}},
            pattern,
        })}}},
        {"roughness", {{"op", "clamp"}, {"args", Json::array({
            {{"op", "add"}, {"args", Json::array({
                {{"op", "parameter"}, {"index", 2}},
                {{"op", "mul"}, {"args", Json::array({roughScale, {{"op", "fract"}, {"args", Json::array({uvDot})}}})}},
            })}},
            0.08,
            0.92,
        })}}},
        {"metallic", {{"op", "saturate"}, {"args", Json::array({
            {{"op", "add"}, {"args", Json::array({
                {{"op", "parameter"}, {"index", 3}},
                metalBias,
            })}},
        })}}},
    };
    return program.dump();
}

std::vector<scene::RenderMaterial> makeScaleSweepMaterials(uint32_t programCount, uint32_t instanceCount)
{
    const uint32_t materialCount = std::max(programCount, instanceCount);
    std::vector<scene::RenderMaterial> materials(materialCount);
    for (uint32_t m = 0; m < materialCount; ++m) {
        auto& mat = materials[m];
        mat.name = "ScaleMat_" + std::to_string(m);
        mat.alphaMode = "OPAQUE";
        mat.unlit = false;
        mat.transmissionFactor = 0.0f;
        mat.diffuseTransmissionFactor = 0.0f;
        mat.metallicFactor = 0.25f;
        mat.roughnessFactor = 0.40f;
        mat.valueProgram = makeScaleSweepValueProgram(m % programCount);
        const float r0 = 0.10f + 0.70f * float((m * 29u + 7u) % 100u) / 100.0f;
        const float g0 = 0.10f + 0.70f * float((m * 43u + 19u) % 100u) / 100.0f;
        const float b0 = 0.10f + 0.70f * float((m * 61u + 31u) % 100u) / 100.0f;
        const float r1 = 0.15f + 0.75f * float((m * 71u + 11u) % 100u) / 100.0f;
        const float g1 = 0.15f + 0.75f * float((m * 37u + 23u) % 100u) / 100.0f;
        const float b1 = 0.15f + 0.75f * float((m * 53u + 41u) % 100u) / 100.0f;
        const float rough = 0.14f + 0.68f * float((m * 37u) % 100u) / 100.0f;
        const float metal = 0.10f + 0.75f * float((m * 53u) % 100u) / 100.0f;
        mat.valueParameters = {};
        mat.valueParameters[0] = r0; mat.valueParameters[1] = g0; mat.valueParameters[2] = b0; mat.valueParameters[3] = 1.0f;
        mat.valueParameters[4] = r1; mat.valueParameters[5] = g1; mat.valueParameters[6] = b1; mat.valueParameters[7] = 1.0f;
        mat.valueParameters[8] = rough; mat.valueParameters[9] = rough; mat.valueParameters[10] = rough; mat.valueParameters[11] = 0.0f;
        mat.valueParameters[12] = metal; mat.valueParameters[13] = metal; mat.valueParameters[14] = metal; mat.valueParameters[15] = 0.0f;
    }
    return materials;
}

void writeScaleSweepGltf(const std::filesystem::path& gltfPath, uint32_t materialCount, uint32_t instanceCount)
{
    using Json = nlohmann::json;
    std::filesystem::create_directories(gltfPath.parent_path());
    const auto binFilename = gltfPath.stem().string() + ".bin";
    const auto binPath = gltfPath.parent_path() / binFilename;
    const std::array<float, 12> positions = {
        -0.5f, -0.5f, 0.0f,
         0.5f, -0.5f, 0.0f,
         0.5f,  0.5f, 0.0f,
        -0.5f,  0.5f, 0.0f,
    };
    const std::array<float, 12> normals = {
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
    };
    const std::array<float, 8> uvs = {
        0.0f, 0.0f,
        1.0f, 0.0f,
        1.0f, 1.0f,
        0.0f, 1.0f,
    };
    const std::array<uint32_t, 6> indices = {0u, 1u, 2u, 0u, 2u, 3u};
    {
        std::ofstream bin(binPath, std::ios::binary | std::ios::trunc);
        bin.write(reinterpret_cast<const char*>(positions.data()), sizeof(positions));
        bin.write(reinterpret_cast<const char*>(normals.data()), sizeof(normals));
        bin.write(reinterpret_cast<const char*>(uvs.data()), sizeof(uvs));
        bin.write(reinterpret_cast<const char*>(indices.data()), sizeof(indices));
        if (!bin) { throw std::runtime_error("Cannot write scale-sweep glTF binary: " + binPath.string()); }
    }
    Json materials = Json::array();
    for (uint32_t m = 0; m < materialCount; ++m) {
        const float r = 0.2f + 0.6f * float((m * 29u) % 100u) / 100.0f;
        const float g = 0.2f + 0.6f * float((m * 43u) % 100u) / 100.0f;
        const float b = 0.2f + 0.6f * float((m * 61u) % 100u) / 100.0f;
        materials.push_back({
            {"name", "ScaleMat_" + std::to_string(m)},
            {"pbrMetallicRoughness", {
                {"baseColorFactor", {r, g, b, 1.0f}},
                {"metallicFactor", 0.25f},
                {"roughnessFactor", 0.40f},
            }},
        });
    }
    const uint32_t cols = std::max(1u, static_cast<uint32_t>(std::ceil(std::sqrt(double(instanceCount)))));
    const uint32_t rows = (instanceCount + cols - 1u) / cols;
    constexpr double kSpan = 2.2;
    const double cellW = kSpan / double(cols);
    const double cellH = kSpan / double(rows);
    const double sx = cellW * 0.92;
    const double sy = cellH * 0.92;
    Json meshes = Json::array();
    Json nodes = Json::array();
    Json sceneNodes = Json::array();
    for (uint32_t i = 0; i < instanceCount; ++i) {
        const uint32_t r = i / cols;
        const uint32_t c = i % cols;
        const double cx = -0.5 * kSpan + (double(c) + 0.5) * cellW;
        const double cy = 0.5 * kSpan - (double(r) + 0.5) * cellH;
        meshes.push_back({
            {"name", "QuadMesh_" + std::to_string(i)},
            {"primitives", Json::array({{
                {"attributes", {{"POSITION", 0}, {"NORMAL", 1}, {"TEXCOORD_0", 2}}},
                {"indices", 3},
                {"material", i},
            }})},
        });
        nodes.push_back({
            {"name", "ScaleInstance_" + std::to_string(i)},
            {"mesh", i},
            {"translation", {cx, cy, 0.0}},
            {"scale", {sx, sy, 1.0}},
        });
        sceneNodes.push_back(i);
    }
    const uint32_t cameraNodeIndex = instanceCount;
    nodes.push_back({
        {"name", "ScaleSweepCamera"},
        {"camera", 0},
        {"translation", {0.0, 0.0, 3.0}},
    });
    sceneNodes.push_back(cameraNodeIndex);
    const Json gltf = {
        {"asset", {{"version", "2.0"}, {"generator", "Metallic Material Program Scale Sweep"}}},
        {"buffers", Json::array({{{"uri", binFilename}, {"byteLength", 152}}})},
        {"bufferViews", Json::array({
            {{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 48}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", 48}, {"byteLength", 48}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", 96}, {"byteLength", 32}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", 128}, {"byteLength", 24}, {"target", 34963}},
        })},
        {"accessors", Json::array({
            {{"bufferView", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"},
                {"min", {-0.5, -0.5, 0.0}}, {"max", {0.5, 0.5, 0.0}}},
            {{"bufferView", 1}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
            {{"bufferView", 2}, {"componentType", 5126}, {"count", 4}, {"type", "VEC2"}},
            {{"bufferView", 3}, {"componentType", 5125}, {"count", 6}, {"type", "SCALAR"}},
        })},
        {"materials", std::move(materials)},
        {"meshes", std::move(meshes)},
        {"cameras", Json::array({{
            {"name", "ScaleSweepCamera"},
            {"type", "perspective"},
            {"perspective", {{"yfov", 0.7853981633974483}, {"znear", 0.05}, {"zfar", 50.0}}},
        }})},
        {"nodes", std::move(nodes)},
        {"scenes", Json::array({{{"nodes", std::move(sceneNodes)}}})},
        {"scene", 0},
    };
    std::ofstream out(gltfPath, std::ios::trunc);
    out << gltf.dump(2) << '\n';
    if (!out) { throw std::runtime_error("Cannot write scale-sweep glTF: " + gltfPath.string()); }
}

nlohmann::json makeScaleSweepDeferredGraphJson(
    const std::filesystem::path& scenePath,
    uint32_t samples,
    bool materialBinning,
    const std::string& materialBinningMode = "auto",
    const std::string& deviceGeneratedCommands = "auto")
{
    const nlohmann::json camera = {
        {"eye", {0.0, 0.0, 3.0}},
        {"center", {0.0, 0.0, 0.0}},
        {"up", {0.0, 1.0, 0.0}},
        {"fovDegrees", 45.0},
        {"projection", "perspective"},
        {"znear", 0.05},
        {"zfar", 50.0},
    };
    const std::string pathStr = scenePath.generic_string();
    return {
        {"version", 1},
        {"name", "MaterialProgramScaleSweep/Deferred"},
        {"nodes", nlohmann::json::array({
            {
                {"id", 2}, {"name", "VBuffer"}, {"type", "VisibilityBufferPass"},
                {"position", {{"x", 80.0}, {"y", 440.0}}},
                {"properties", {
                    {"path", pathStr}, {"camera", camera},
                    {"visualization", "none"}, {"autoLod", false}, {"lodLevel", 0},
                }},
            },
            {
                {"id", 3}, {"name", "Deferred"}, {"type", "VisibilityBufferDeferredPass"},
                {"position", {{"x", 440.0}, {"y", 440.0}}},
                {"properties", {
                    {"path", pathStr}, {"bsdf", "openpbr"}, {"outputLinear", true},
                    {"samples", samples}, {"materialBinning", materialBinning},
                    {"materialBinningMode", materialBinningMode},
                    {"deviceGeneratedCommands", deviceGeneratedCommands},
                    {"halfPrecision", true}, {"exportUpscalerGuides", false},
                    {"stochasticTextureFiltering", false},
                    {"debugDisableShadows", false}, {"debugDisableTransmission", false},
                    {"debugView", "final"},
                }},
            },
        })},
        {"edges", nlohmann::json::array({
            {{"id", 1}, {"src", "VBuffer.visibility"}, {"dst", "Deferred.visibility"}},
            {{"id", 2}, {"src", "VBuffer.depth"}, {"dst", "Deferred.depth"}},
            {{"id", 3}, {"src", "VBuffer.rasterInfo"}, {"dst", "Deferred.rasterInfo"}},
            {{"id", 4}, {"src", "VBuffer.domain"}, {"dst", "Deferred.domain"}},
        })},
        {"outputs", nlohmann::json::array({"Deferred.color"})},
    };
}

nlohmann::json makeScaleSweepPathTraceGraphJson(const std::filesystem::path& scenePath, uint32_t samples, uint32_t maxDepth)
{
    const nlohmann::json camera = {
        {"eye", {0.0, 0.0, 3.0}},
        {"center", {0.0, 0.0, 0.0}},
        {"up", {0.0, 1.0, 0.0}},
        {"fovDegrees", 45.0},
        {"projection", "perspective"},
        {"znear", 0.05},
        {"zfar", 50.0},
    };
    const std::string pathStr = scenePath.generic_string();
    return {
        {"version", 1},
        {"name", "MaterialProgramScaleSweep/PT"},
        {"nodes", nlohmann::json::array({
            {
                {"id", 1}, {"name", "Reference"}, {"type", "ScenePathTracePass"},
                {"position", {{"x", 80.0}, {"y", 80.0}}},
                {"properties", {
                    {"path", pathStr}, {"camera", camera},
                    {"samples", samples}, {"bsdf", "openpbr"}, {"cacheMode", "off"},
                    {"maxDepth", maxDepth}, {"accumulate", true}, {"outputLinear", true},
                }},
            },
        })},
        {"edges", nlohmann::json::array()},
        {"outputs", nlohmann::json::array({"Reference.color"})},
    };
}

class MaterialProgramScaleBudgetTest final : public RHITest
{
public:
    MaterialProgramScaleBudgetTest()
    {
        name = "material_program_scale_budget";
        type = RHITestType::Resource;
    }

    RHITestResult run(RHITestContext&) override
    {
        std::string diag;
        for (uint32_t programCount : {1u, 16u, 64u, 256u}) {
            for (uint32_t instanceCount : {1u, 100u, 1000u}) {
                const auto materials = makeScaleSweepMaterials(programCount, instanceCount);
                const auto set = render::MaterialValueProgramSet::create(materials, diag);
                if (!set) {
                    return RHITestResult::fail("Scale sweep program set unexpectedly failed for P=" +
                        std::to_string(programCount) + " I=" + std::to_string(instanceCount) + ": " + diag);
                }
                if (set->programCount() != programCount || set->openPBRValueProgramCount() != programCount ||
                    set->instances().size() != std::max(programCount, instanceCount)) {
                    return RHITestResult::fail("Scale sweep counts mismatch for P=" + std::to_string(programCount) +
                        " I=" + std::to_string(instanceCount) + ": got programs=" + std::to_string(set->programCount()));
                }
            }
        }
        {
            const uint32_t overBudget = render::kMaxMaterialValuePrograms + 1u;
            const auto materials = makeScaleSweepMaterials(overBudget, overBudget);
            const auto set = render::MaterialValueProgramSet::create(materials, diag);
            const std::string limitStr = std::to_string(render::kMaxMaterialValuePrograms);
            if (set || diag.find(limitStr) == std::string::npos) {
                return RHITestResult::fail("Over-budget P=" + std::to_string(overBudget) +
                    " was not rejected with " + limitStr + "-program budget diagnostic: " + diag);
            }
        }
        return RHITestResult::pass("1/16/64/256 distinct Value programs x 1/100/1000 instances verified; 4097 rejected at 4096-program budget");
    }
};
METALLIC_REGISTER_RHI_TEST(MaterialProgramScaleBudgetTest);

class MaterialProgramScaleBenchmarkTest final : public RHITest
{
public:
    MaterialProgramScaleBenchmarkTest()
    {
        name = "material_program_scale_benchmark";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        using Json = nlohmann::json;
        using Clock = std::chrono::steady_clock;

        const auto elapsedMs = [](Clock::time_point start) {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        };

        const auto root = std::filesystem::path(PROJECT_SOURCE_DIR);
        std::vector<uint32_t> programCounts = {1u, 16u, 64u, 256u};
        std::vector<uint32_t> instanceCounts = {1u, 100u, 1000u};
        uint32_t width = 512u, height = 512u;
        uint32_t warmupFrames = 16u, timingFrames = 32u;
        uint32_t deferredSamples = 64u;
        uint32_t ptSamples = 4u, ptMaxDepth = 12u;
        bool materialBinning = true;
        std::string materialBinningMode = "auto";
        std::string deviceGeneratedCommands = "auto";
        bool measureColdSlangCompile = true;
        bool skipMonolithicCompilerProbe = false;
        bool measurePathTrace = true;

        if (const char* configPath = std::getenv("METALLIC_MATERIAL_SCALE_SWEEP_CONFIG"); configPath && *configPath) {
            std::ifstream configFile(configPath);
            if (!configFile) {
                return RHITestResult::fail(std::string("Cannot open scale sweep config: ") + configPath);
            }
            const auto cfg = Json::parse(configFile);
            if (cfg.contains("programCounts")) { programCounts = cfg.at("programCounts").get<std::vector<uint32_t>>(); }
            if (cfg.contains("instanceCounts")) { instanceCounts = cfg.at("instanceCounts").get<std::vector<uint32_t>>(); }
            width = cfg.value("width", width);
            height = cfg.value("height", height);
            warmupFrames = cfg.value("warmupFrames", warmupFrames);
            timingFrames = cfg.value("timingFrames", timingFrames);
            deferredSamples = cfg.value("deferredSamples", deferredSamples);
            ptSamples = cfg.value("ptSamples", ptSamples);
            ptMaxDepth = cfg.value("ptMaxDepth", ptMaxDepth);
            materialBinning = cfg.value("materialBinning", materialBinning);
            materialBinningMode = cfg.value("materialBinningMode", materialBinningMode);
            deviceGeneratedCommands = cfg.value("deviceGeneratedCommands", deviceGeneratedCommands);
            measureColdSlangCompile = cfg.value("measureColdSlangCompile", measureColdSlangCompile);
            skipMonolithicCompilerProbe = cfg.value("skipMonolithicCompilerProbe", skipMonolithicCompilerProbe);
            measurePathTrace = cfg.value("measurePathTrace", measurePathTrace);
        }
        if (programCounts.empty() || instanceCounts.empty() || !width || !height || !timingFrames) {
            return RHITestResult::fail("Scale sweep requires non-empty program/instance counts, extent, and timingFrames");
        }

        const auto captureRoot = context.outputDirectory;
        std::error_code dirErr;
        std::filesystem::create_directories(captureRoot / "scenes", dirErr);
        if (dirErr) {
            return RHITestResult::fail("Cannot create scale sweep directory: " + dirErr.message());
        }
        const auto envPath = root / "Asset/LookDev/OpenPBRDefault/san_giuseppe_bridge_split.hdr";
        if (!std::filesystem::exists(envPath)) {
            return RHITestResult::fail("Missing lookdev environment map: " + envPath.string());
        }

        const char* statsEnv = std::getenv("METALLIC_VK_PIPELINE_STATISTICS");
        const char* execDirEnv = std::getenv("METALLIC_VK_PIPELINE_EXECUTABLE_DIRECTORY");
        const bool pipelineStatsRequested = (statsEnv && std::strcmp(statsEnv, "1") == 0) || (execDirEnv && *execDirEnv);

        Json report = {
            {"protocol", "metallic-material-program-scale-v1"},
            {"status", "running"},
            {"validation", context.enableValidation},
            {"pipelineStatisticsRequested", pipelineStatsRequested},
            {"budgetLimit", kMaxMaterialValuePrograms},
            {"config", {
                {"programCounts", programCounts},
                {"instanceCounts", instanceCounts},
                {"width", width},
                {"height", height},
                {"warmupFrames", warmupFrames},
                {"timingFrames", timingFrames},
                {"deferredSamples", deferredSamples},
                {"materialBinning", materialBinning},
                {"materialBinningMode", materialBinningMode},
                {"deviceGeneratedCommands", deviceGeneratedCommands},
                {"measureColdSlangCompile", measureColdSlangCompile},
                {"skipMonolithicCompilerProbe", skipMonolithicCompilerProbe},
                {"measurePathTrace", measurePathTrace},
                {"ptSamples", ptSamples},
                {"ptMaxDepth", ptMaxDepth},
            }},
            {"executionContext", materialCaptureContext(name)},
            {"compilerByProgramCount", Json::object()},
            {"cells", Json::array()},
        };

        const auto persist = [&]() {
            std::ofstream out(captureRoot / "MaterialProgramScaleSweep.json", std::ios::trunc);
            out << report.dump(2) << '\n';
        };
        const auto fail = [&](const std::string& message) {
            report["status"] = "failed";
            report["error"] = message;
            persist();
            return RHITestResult::fail(message);
        };

        std::map<uint32_t, Json> compilerCacheByP;

        try {
            const auto compileProductionVariant = [&](SceneShaderProgram program, const std::filesystem::path& valueDir,
                std::span<const SlangMacroDefine> extraDefines, bool isPathTrace) -> Json {
                SceneShaderOptions options{};
                options.customMaterials = true;
                options.hasRTXCR = METALLIC_HAS_RTXCR != 0;
                options.deferredFloat16 = true;
                options.materialInclude = valueDir.string();
                options.rtxcrInclude = METALLIC_RTXCR_SHADER_INCLUDE_DIR;
                ShaderRequest request = makeSceneShaderRequest(program, options, extraDefines);
                applyPathTraceShaderPolicy(request, PathTraceShaderPolicy{});
                if (isPathTrace) {
                    request.defines.emplace_back("METALLIC_SCENE_HAS_FIBER", "0");
                    request.defines.emplace_back("METALLIC_SCENE_NO_ALPHA_COVERAGE", "1");
                    request.defines.emplace_back("METALLIC_SCENE_STRICT_OPAQUE_SHADOWS", "1");
                    request.defines.emplace_back("METALLIC_PT_OPAQUE_ONLY", "1");
                }
                request.defines.emplace_back("METALLIC_PHYSICAL_ATMOSPHERE", "0");
                const ShaderRequestView view(request);
                SlangShaderCacheOptions cacheOptions{};
                cacheOptions.enableDiskCache = !measureColdSlangCompile;
                cacheOptions.logCacheHitsAtInfo = false;
                std::string diag;
                const auto start = Clock::now();
                auto compiled = compileSlangShaderToSpirv(view.desc(), cacheOptions, diag);
                const double wallMs = elapsedMs(start);
                if (!compiled) {
                    throw std::runtime_error("Cold Slang compile failed for " + request.module + "." + request.entry + ": " + diag);
                }
                const uint64_t spirvBytes = uint64_t(compiled->spirv.size()) * sizeof(uint32_t);
                const uint64_t fnv1a64 = scaleSweepSpirvFnv1a64(compiled->spirv);
                return {
                    {"module", request.module},
                    {"entry", request.entry},
                    {"compileWallMs", wallMs},
                    {"compilerTotalMs", double(compiled->metrics.totalTimeNanoseconds) / 1e6},
                    {"codeGenerationMs", double(compiled->metrics.codeGenerationTimeNanoseconds) / 1e6},
                    {"linkMs", double(compiled->metrics.linkTimeNanoseconds) / 1e6},
                    {"spirvBytes", spirvBytes},
                    {"inputSpirvFnv1a64", fnv1a64},
                    {"cacheHit", compiled->metrics.cacheHit},
                    {"compilerExecuted", compiled->metrics.compilerExecuted},
                };
            };

            const auto runPassTiming = [&](scene::SceneDocument& document, const nlohmann::json& graphJson,
                const std::filesystem::path& graphPath, const std::string& outputTarget,
                const std::string& passNodeName, const std::vector<std::string>& sectionNames) -> Json {
                {
                    std::ofstream gOut(graphPath, std::ios::trunc);
                    gOut << graphJson.dump(2) << '\n';
                    if (!gOut) { throw std::runtime_error("Cannot write scale sweep graph: " + graphPath.string()); }
                }
                RenderGraph graph;
                std::string log;
                if (!loadRenderGraphFromFile(graphPath, graph, log)) {
                    throw std::runtime_error("Failed to load scale sweep graph: " + log);
                }
                RenderGraphPreviewRenderer preview;
                if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                    {.initialDecodeTimeoutMilliseconds = kMaterialInitialDecodeTimeoutMilliseconds}, log)) {
                    throw std::runtime_error("Environment subsystem config failed: " + log);
                }
                preview.bindRuntimeScene(&document);
                preview.setEnvironment({.enabled = true, .path = envPath.string(),
                    .intensity = 1.0f, .rotationDegrees = 0.0f, .visible = true});
                scene::LightingSettings lighting;
                lighting.autoExposure.enabled = false;
                lighting.exposureEV100 = 0.0f;
                if (!preview.setLighting(lighting)) {
                    throw std::runtime_error("Cannot configure scale sweep lighting");
                }
                if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
                    throw std::runtime_error("Failed to initialize preview device for scale sweep");
                }

                const uint32_t totalFrames = warmupFrames + timingFrames + 1u;
                std::vector<double> graphSamples;
                std::vector<double> passSamples;
                std::map<std::string, std::vector<double>> sectionSamples;
                Json timedFrames = Json::array();
                double firstFrameWallMs = 0.0;

                for (uint32_t frame = 0; frame < totalFrames; ++frame) {
                    const bool capture = (frame + 1u == totalFrames);
                    preview.setRawReadbackEnabled(capture);
                    const auto frameStart = Clock::now();
                    const auto rendered = preview.render(graph, width, height, outputTarget, capture);
                    const double frameWallMs = elapsedMs(frameStart);
                    if (frame == 0) { firstFrameWallMs = frameWallMs; }
                    if (!rendered) {
                        throw std::runtime_error("Scale sweep render failed on " + outputTarget + " frame " +
                            std::to_string(frame) + " (" + resultToString(rendered) + "): " + preview.lastLog());
                    }
                    if (artifactFailureLog(preview.lastLog())) {
                        throw std::runtime_error("Scale sweep hit material fallback on " + outputTarget + ": " + preview.lastLog());
                    }
                    std::vector<RenderGraphExecutionStats> completed;
                    if (!preview.collectCompletedGpuExecutionStats().transform([&](auto value) { completed = std::move(value); })) {
                        throw std::runtime_error("Scale sweep GPU timestamp readback failed");
                    }
                    if (frame < warmupFrames || frame >= warmupFrames + timingFrames) { continue; }
                    if (completed.size() != 1 || !completed[0].gpuTimingAvailable || completed[0].profilingOverflow) {
                        throw std::runtime_error("Scale sweep missing or overflowed GPU timestamp frame");
                    }
                    const auto& stats = completed[0];
                    const RenderGraphNodeExecutionStat* passNode = nullptr;
                    for (const auto& node : stats.nodes) {
                        if (node.name == passNodeName) { passNode = &node; break; }
                    }
                    if (!passNode || !passNode->gpuTimingAvailable || !(passNode->gpuMilliseconds > 0.0)) {
                        throw std::runtime_error("Scale sweep missing material pass timing node: " + passNodeName);
                    }
                    graphSamples.push_back(stats.gpuMilliseconds);
                    passSamples.push_back(passNode->gpuMilliseconds);
                    Json row = {
                        {"frame", frame},
                        {"executionId", stats.executionId},
                        {"graphMs", stats.gpuMilliseconds},
                        {"materialPassMs", passNode->gpuMilliseconds},
                        {"sections", Json::object()},
                    };
                    for (const auto& targetSection : sectionNames) {
                        for (const auto& section : passNode->sections) {
                            if (section.name == targetSection && section.gpuTimingAvailable) {
                                row["sections"][targetSection] = section.gpuMilliseconds;
                                sectionSamples[targetSection].push_back(section.gpuMilliseconds);
                                break;
                            }
                        }
                    }
                    timedFrames.push_back(std::move(row));
                }

                // Validate final linear HDR readback is finite and non-black.
                const auto fmt = preview.readbackFormat();
                const bool isHalf = fmt == Format::RGBA16Sfloat;
                if (!isHalf && fmt != Format::RGBA32Sfloat) {
                    throw std::runtime_error("Scale sweep expected linear HDR readback");
                }
                const auto& bytes = preview.readbackBytes();
                const size_t expectedBytes = size_t(width) * height * (isHalf ? 8u : 16u);
                if (bytes.size() != expectedBytes) {
                    throw std::runtime_error("Scale sweep HDR readback byte count mismatch");
                }
                uint64_t nonfinite = 0;
                double maxRgb = 0.0;
                const size_t stride = isHalf ? 2u : 4u;
                for (size_t i = 0; i < bytes.size(); i += stride) {
                    const size_t comp = (i / stride) % 4u;
                    if (isHalf) {
                        uint16_t bits = 0;
                        std::memcpy(&bits, bytes.data() + i, 2);
                        if ((bits & 0x7c00u) == 0x7c00u) {
                            ++nonfinite;
                        } else if (comp < 3u && (bits & 0x7fffu) != 0u) {
                            maxRgb = std::max(maxRgb, 1.0);
                        }
                    } else {
                        float val = 0.0f;
                        std::memcpy(&val, bytes.data() + i, 4);
                        if (!std::isfinite(val)) {
                            ++nonfinite;
                        } else if (comp < 3u) {
                            maxRgb = std::max(maxRgb, double(val));
                        }
                    }
                }
                if (nonfinite != 0 || maxRgb <= 0.0) {
                    throw std::runtime_error("Scale sweep produced invalid or black HDR image on " + outputTarget);
                }

                Json sectionMedians = Json::object();
                for (const auto& [secName, vals] : sectionSamples) {
                    sectionMedians[secName] = scaleSweepMedian(vals);
                }
                return {
                    {"firstFrameWallMs", firstFrameWallMs},
                    {"graphMedianMs", scaleSweepMedian(graphSamples)},
                    {"materialPassMedianMs", scaleSweepMedian(passSamples)},
                    {"sectionMediansMs", std::move(sectionMedians)},
                    {"validHDR", true},
                    {"nonfiniteComponents", nonfinite},
                    {"frames", std::move(timedFrames)},
                };
            };

            for (uint32_t programCount : programCounts) {
                for (uint32_t instanceCount : instanceCounts) {
                    const std::string cellId = "P" + std::to_string(programCount) + "_I" + std::to_string(instanceCount);
                    const uint32_t materialCount = std::max(programCount, instanceCount);
                    const auto materials = makeScaleSweepMaterials(programCount, instanceCount);

                    std::string frontendDiag;
                    const auto frontendStart = Clock::now();
                    const auto programSet = MaterialValueProgramSet::create(materials, frontendDiag);
                    const double frontendMs = elapsedMs(frontendStart);

                    const auto gltfPath = captureRoot / "scenes" / (cellId + ".gltf");
                    writeScaleSweepGltf(gltfPath, materialCount, instanceCount);
                    scene::SceneDocument document;
                    if (!document.load(gltfPath) || !document.documentWarning().empty()) {
                        return fail(cellId + ": scale sweep scene load failed: " + document.documentWarning());
                    }
                    if (document.materials().size() != materialCount) {
                        return fail(cellId + ": expected " + std::to_string(materialCount) +
                            " materials, loaded " + std::to_string(document.materials().size()));
                    }
                    for (uint32_t m = 0; m < materialCount; ++m) {
                        auto mat = document.materials()[m];
                        mat.alphaMode = materials[m].alphaMode;
                        mat.unlit = materials[m].unlit;
                        mat.transmissionFactor = materials[m].transmissionFactor;
                        mat.diffuseTransmissionFactor = materials[m].diffuseTransmissionFactor;
                        mat.valueProgram = materials[m].valueProgram;
                        mat.valueParameters = materials[m].valueParameters;
                        if (!document.setMaterialProperties(static_cast<int32_t>(m), mat)) {
                            return fail(cellId + ": failed to apply material override " + std::to_string(m));
                        }
                    }

                    if (programCount > kMaxMaterialValuePrograms) {
                        if (programSet) {
                            return fail(cellId + ": over-budget program count unexpectedly succeeded");
                        }
                        const std::string limitStr = std::to_string(kMaxMaterialValuePrograms);
                        if (frontendDiag.find(limitStr) == std::string::npos) {
                            return fail(cellId + ": over-budget rejection diagnostic did not report " + limitStr + "-program budget: " + frontendDiag);
                        }
                        // Also verify full renderer path rejects cleanly without fallback.
                        const auto graphPath = captureRoot / "scenes" / (cellId + "-Deferred.json");
                        {
                            std::ofstream gOut(graphPath, std::ios::trunc);
                            gOut << makeScaleSweepDeferredGraphJson(gltfPath, deferredSamples, materialBinning).dump(2) << '\n';
                        }
                        RenderGraph graph;
                        std::string graphLog;
                        if (!loadRenderGraphFromFile(graphPath, graph, graphLog)) {
                            return fail(cellId + ": failed to load rejection check graph: " + graphLog);
                        }
                        RenderGraphPreviewRenderer preview;
                        if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                            {.initialDecodeTimeoutMilliseconds = kMaterialInitialDecodeTimeoutMilliseconds}, graphLog)) {
                            return fail(cellId + ": env config failed: " + graphLog);
                        }
                        preview.bindRuntimeScene(&document);
                        preview.setEnvironment({.enabled = true, .path = envPath.string(),
                            .intensity = 1.0f, .rotationDegrees = 0.0f, .visible = true});
                        scene::LightingSettings lighting;
                        lighting.autoExposure.enabled = false;
                        lighting.exposureEV100 = 0.0f;
                        (void)preview.setLighting(lighting);
                        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
                            return fail(cellId + ": failed to initialize device for over-budget rejection check");
                        }
                        const auto rendered = preview.render(graph, width, height, "Deferred.color", false);
                        if (rendered) {
                            return fail(cellId + ": renderer unexpectedly accepted " + std::to_string(programCount) + " programs");
                        }
                        report["cells"].push_back({
                            {"id", cellId},
                            {"requestedPrograms", programCount},
                            {"requestedInstances", instanceCount},
                            {"compiledPrograms", 0},
                            {"materialInstanceCount", materialCount},
                            {"renderedMeshInstanceCount", instanceCount},
                            {"activeScreenPrograms", 0},
                            {"budgetLimit", kMaxMaterialValuePrograms},
                            {"status", "rejected_over_budget"},
                            {"diagnostic", frontendDiag},
                            {"renderRejected", true},
                            {"renderResult", resultToString(rendered)},
                            {"renderLog", preview.lastLog()},
                            {"frontendBuildMs", frontendMs},
                            {"compiler", nullptr},
                            {"deferred", nullptr},
                            {"pathTrace", nullptr},
                        });
                        persist();
                        continue;
                    }

                    if (!programSet || programSet->programCount() != programCount ||
                        programSet->instances().size() != materialCount) {
                        return fail(cellId + ": MaterialValueProgramSet::create failed or count mismatch: " + frontendDiag);
                    }

                    std::filesystem::path valueDir;
                    std::string writeDiag;
                    if (!programSet->writeInclude(root / ".cache/materials", valueDir, writeDiag)) {
                        return fail(cellId + ": writeInclude failed: " + writeDiag);
                    }

                    if (!skipMonolithicCompilerProbe && !compilerCacheByP.contains(programCount)) {
                        const SlangMacroDefine class3[] = {{"MATERIAL_CLASS", "3"}};
                        const SlangMacroDefine class4[] = {{"MATERIAL_CLASS", "4"}};
                        Json compilerInfo = {
                            {"programSetKey", programSet->key()},
                            {"openPBRValueKey", programSet->openPBRValueKey()},
                            {"generatedSlangBytes", programSet->source().size()},
                            {"deferredClass3", compileProductionVariant(
                                materialBinning ? SceneShaderProgram::DeferredBinned : SceneShaderProgram::Deferred,
                                valueDir, materialBinning ? std::span<const SlangMacroDefine>(class3) : std::span<const SlangMacroDefine>{}, false)},
                            {"deferredClass4", compileProductionVariant(
                                materialBinning ? SceneShaderProgram::DeferredBinned : SceneShaderProgram::Deferred,
                                valueDir, materialBinning ? std::span<const SlangMacroDefine>(class4) : std::span<const SlangMacroDefine>{}, false)},
                        };
                        if (measurePathTrace) {
                            compilerInfo["pathTrace"] = compileProductionVariant(
                                SceneShaderProgram::OpenPBRPathTrace, valueDir, {}, true);
                        }
                        compilerCacheByP[programCount] = compilerInfo;
                        report["compilerByProgramCount"][std::to_string(programCount)] = compilerInfo;
                    } else if (!skipMonolithicCompilerProbe &&
                        compilerCacheByP[programCount].at("programSetKey").get<uint64_t>() != programSet->key()) {
                        return fail(cellId + ": programSetKey drifted across instance counts for P=" + std::to_string(programCount));
                    }

                    Json deferredTiming = runPassTiming(
                        document,
                        makeScaleSweepDeferredGraphJson(
                            gltfPath, deferredSamples, materialBinning, materialBinningMode, deviceGeneratedCommands),
                        captureRoot / "scenes" / (cellId + "-Deferred.json"),
                        "Deferred.color",
                        "Deferred",
                        {"Material classification", "Deferred shading"});

                    Json ptTiming = nullptr;
                    if (measurePathTrace) {
                        ptTiming = runPassTiming(
                            document,
                            makeScaleSweepPathTraceGraphJson(gltfPath, ptSamples, ptMaxDepth),
                            captureRoot / "scenes" / (cellId + "-PT.json"),
                            "Reference.color",
                            "Reference",
                            {"Path trace shading"});
                    }

                    report["cells"].push_back({
                        {"id", cellId},
                        {"requestedPrograms", programCount},
                        {"requestedInstances", instanceCount},
                        {"compiledPrograms", programSet->programCount()},
                        {"materialInstanceCount", programSet->instances().size()},
                        {"materialValueBufferBytes", programSet->inputBytes().size()},
                        {"renderedMeshInstanceCount", instanceCount},
                        {"activeScreenPrograms", std::min(programCount, instanceCount)},
                        {"budgetLimit", kMaxMaterialValuePrograms},
                        {"status", "measured"},
                        {"diagnostic", nullptr},
                        {"frontendBuildMs", frontendMs},
                        {"compiler", compilerCacheByP.contains(programCount) ? compilerCacheByP[programCount] : Json(nullptr)},
                        {"deferred", std::move(deferredTiming)},
                        {"pathTrace", std::move(ptTiming)},
                    });
                    persist();
                }
            }

            report["status"] = "passed";
            persist();
            return RHITestResult::pass("Material program scale sweep complete across 1/16/64/256 programs x 1/100/1000 instances");
        } catch (const std::exception& error) {
            return fail(std::string("Material program scale sweep failed: ") + error.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(MaterialProgramScaleBenchmarkTest);

class MaterialProgramColdParallelCompileTest final : public RHITest
{
public:
    MaterialProgramColdParallelCompileTest()
    {
        name = "material_program_cold_parallel_compile";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kProgramCount = 64u;
        const auto root = std::filesystem::path(PROJECT_SOURCE_DIR);
        const auto envPath = root / "Asset/LookDev/OpenPBRDefault/san_giuseppe_bridge_split.hdr";
        if (!std::filesystem::exists(envPath)) {
            return RHITestResult::fail("Missing lookdev environment map: " + envPath.string());
        }

        const auto materials = makeScaleSweepMaterials(kProgramCount, kProgramCount);
        std::string diag;
        const auto programSet = MaterialValueProgramSet::create(materials, diag);
        if (!programSet || programSet->programCount() != kProgramCount) {
            return RHITestResult::fail("MaterialValueProgramSet::create failed: " + diag);
        }

        const auto testDir = context.outputDirectory / "cold_parallel_compile";
        std::error_code dirErr;
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) {
            return RHITestResult::fail("Cannot create test directory: " + dirErr.message());
        }
        const auto gltfPath = testDir / "ColdP64.gltf";
        writeScaleSweepGltf(gltfPath, kProgramCount, kProgramCount);

        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }
        for (uint32_t m = 0; m < kProgramCount; ++m) {
            auto mat = document.materials()[m];
            mat.alphaMode = materials[m].alphaMode;
            mat.unlit = materials[m].unlit;
            mat.transmissionFactor = materials[m].transmissionFactor;
            mat.diffuseTransmissionFactor = materials[m].diffuseTransmissionFactor;
            mat.valueProgram = materials[m].valueProgram;
            mat.valueParameters = materials[m].valueParameters;
            if (!document.setMaterialProperties(static_cast<int32_t>(m), mat)) {
                return RHITestResult::fail("Failed to apply material override " + std::to_string(m));
            }
        }

        const auto graphPath = testDir / "ColdP64-Deferred.json";
        {
            std::ofstream out(graphPath, std::ios::trunc);
            out << makeScaleSweepDeferredGraphJson(gltfPath, 1u, true, "auto", "auto").dump(2) << '\n';
        }
        RenderGraph graph;
        std::string graphLog;
        if (!loadRenderGraphFromFile(graphPath, graph, graphLog)) {
            return RHITestResult::fail("Failed to load Deferred graph: " + graphLog);
        }

        const auto cacheRoot = root / ".cache/materials";
        // Run two consecutive fresh parallel graph compiles, wiping all prog_*
        // directories before each compile. The second iteration additionally
        // exercises invalidating a warm pooled Slang source epoch during serial
        // prepare() right before VBuffer and Deferred compile in parallel.
        for (uint32_t round = 0; round < 2u; ++round) {
            for (const auto& manifest : programSet->manifests()) {
                std::error_code removeErr;
                std::filesystem::remove_all(cacheRoot / ("prog_" + std::to_string(manifest.programKey)), removeErr);
                if (removeErr) {
                    return RHITestResult::fail("Failed to clear prog cache dir: " + removeErr.message());
                }
            }

            RenderGraphPreviewRenderer preview;
            std::string envLog;
            if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                {.initialDecodeTimeoutMilliseconds = kMaterialInitialDecodeTimeoutMilliseconds}, envLog)) {
                return RHITestResult::fail("Env config failed: " + envLog);
            }
            preview.bindRuntimeScene(&document);
            preview.setEnvironment({.enabled = true, .path = envPath.string(),
                .intensity = 1.0f, .rotationDegrees = 0.0f, .visible = true});
            scene::LightingSettings lighting;
            lighting.autoExposure.enabled = false;
            lighting.exposureEV100 = 0.0f;
            (void)preview.setLighting(lighting);
            if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
                return RHITestResult::fail("Failed to initialize preview renderer (round " + std::to_string(round) + ")");
            }
            const auto rendered = preview.render(graph, 256u, 256u, "Deferred.color", false);
            if (!rendered) {
                return RHITestResult::fail("Cold parallel VBuffer+Deferred compile failed on round " +
                    std::to_string(round) + ": " + preview.lastLog());
            }
            if (preview.lastLog().find("source epoch notification advanced") != std::string::npos) {
                return RHITestResult::fail("Unexpected source epoch invalidation during parallel compile (round " +
                    std::to_string(round) + "): " + preview.lastLog());
            }
            for (const auto& manifest : programSet->manifests()) {
                const auto includePath = cacheRoot / ("prog_" + std::to_string(manifest.programKey)) / "MaterialValueDispatch.slang";
                if (!std::filesystem::exists(includePath)) {
                    return RHITestResult::fail("Expected materialized include missing: " + includePath.string());
                }
            }
        }
        return RHITestResult::pass("Cold parallel VBuffer+Deferred compile succeeded across 2 rounds with 64 freshly materialized prog_* includes");
    }
};
METALLIC_REGISTER_RHI_TEST(MaterialProgramColdParallelCompileTest);

TEST(ShaderArtifactFixture, NoFiberChecksEveryMaterialIncludingUnreferencedEntries)
{
    std::vector<scene::RenderMaterial> materials(3);
    EXPECT_NO_THROW(ShaderArtifactFixture::inspectMaterials(materials, true));
    materials.back().rtxcrHair = true;
    EXPECT_THROW(ShaderArtifactFixture::inspectMaterials(materials, true), std::runtime_error);
    EXPECT_NO_THROW(ShaderArtifactFixture::inspectMaterials(materials, false));
}

TEST(ShaderArtifactFixture, CustomProgramsRejectBothGeneralAndNoFiberArtifacts)
{
    std::vector<scene::RenderMaterial> materials(2);
    materials.back().valueProgram = "uninspected custom material";
    EXPECT_THROW(ShaderArtifactFixture::inspectMaterials(materials, true), std::runtime_error);
    EXPECT_THROW(ShaderArtifactFixture::inspectMaterials(materials, false), std::runtime_error);
}

TEST(ShaderArtifactFixture, LegacyCleanupPolicyRetainsItsExistingIdentity)
{
    using Json = ShaderArtifactFixture::Json;
    const Json artifact = {{"spirv_postprocess", "dead-branches"}, {"tool_version", "SPIRV-Tools fixture"}};
    EXPECT_NO_THROW(ShaderArtifactFixture::validatePostprocessProvenance(artifact));
}

TEST(ShaderArtifactFixture, PreparedSSAKeepsRuntimeNoneAndExactExternalPassHistory)
{
    using Json = ShaderArtifactFixture::Json;
    Json artifact = {{"spirv_postprocess", "none"}, {"tool_version", ""}, {"bytes", 20}, {"sha256", std::string(64, 'a')},
        {"prepared", {{"transform", "external-cleaned"}, {"input_sha256", std::string(64, 'a')}, {"input_bytes", 20},
            {"passes", Json::array()}, {"ancestry_passes", {"--eliminate-dead-branches", "--simplify-instructions"}},
            {"tool_version", "SPIRV-Tools fixture"}, {"provenance_manifest", {{"file", "Producer/Manifest.json"}, {"sha256", std::string(64, 'b')}}}}}};
    EXPECT_NO_THROW(ShaderArtifactFixture::validatePostprocessProvenance(artifact));
    artifact["prepared"]["transform"] = "external-ssa";
    artifact["prepared"]["passes"] = Json::array({"--ssa-rewrite"});
    artifact["sha256"] = std::string(64, 'c');
    EXPECT_NO_THROW(ShaderArtifactFixture::validatePostprocessProvenance(artifact));
    artifact["spirv_postprocess"] = "dead-branches";
    artifact["tool_version"] = "SPIRV-Tools fixture";
    EXPECT_THROW(ShaderArtifactFixture::validatePostprocessProvenance(artifact), std::runtime_error);
}

TEST(ShaderArtifactFixture, PreparedPolicyRejectsMissingIdentityExtraPassesAndFalseControl)
{
    using Json = ShaderArtifactFixture::Json;
    const Json original = {{"spirv_postprocess", "none"}, {"tool_version", ""}, {"bytes", 20}, {"sha256", std::string(64, 'a')},
        {"prepared", {{"transform", "external-cleaned"}, {"input_sha256", std::string(64, 'a')}, {"input_bytes", 20},
            {"passes", Json::array()}, {"ancestry_passes", {"--eliminate-dead-branches", "--simplify-instructions"}},
            {"tool_version", "SPIRV-Tools fixture"}, {"provenance_manifest", {{"file", "Producer/Manifest.json"}, {"sha256", std::string(64, 'b')}}}}}};
    for (const auto& key : {"input_sha256", "input_bytes", "tool_version", "provenance_manifest"}) {
        Json artifact = original;
        artifact["prepared"].erase(key);
        EXPECT_THROW(ShaderArtifactFixture::validatePostprocessProvenance(artifact), std::exception);
    }
    Json artifact = original;
    artifact["prepared"]["passes"] = Json::array({"--ssa-rewrite", "--compact-ids"});
    EXPECT_THROW(ShaderArtifactFixture::validatePostprocessProvenance(artifact), std::runtime_error);
    artifact = original;
    artifact["sha256"] = std::string(64, 'c');
    EXPECT_THROW(ShaderArtifactFixture::validatePostprocessProvenance(artifact), std::runtime_error);
    artifact = original;
    artifact["tool_version"] = "An optimizer was not run by this runtime";
    EXPECT_THROW(ShaderArtifactFixture::validatePostprocessProvenance(artifact), std::runtime_error);
}

} // namespace
} // namespace metallic::tests
