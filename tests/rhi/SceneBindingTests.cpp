#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "RHITest.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderPass/RuntimeSceneBinding.h"
#include "Runtime/Scene/SceneDocument.h"

#include <unordered_map>

namespace metallic::tests {
namespace {
struct SceneProbeState {
    uint32_t prepares = 0;
    uint32_t compiles = 0;
    uint32_t executions = 0;
    bool failConsumer = false;
    std::unordered_map<std::string, uint64_t> identities;
    std::unordered_map<std::string, bool> views;
    std::unordered_map<std::string, bool> dynamicParameters;
    std::unordered_map<std::string, const render::SceneResourceSnapshot*> resources;
    std::unordered_map<std::string, render::RenderGraphProperties> cameras;
};
SceneProbeState probe;

class SceneBindingProbePass final : public render::ComputePass {
public:
    explicit SceneBindingProbePass(bool consumer) : consumer_(consumer) {}
    render::SceneStreamingRequirements sceneResourcesRequired(const render::RenderGraphCompileContext&) const override
    {
        return {.features = render::SceneResourceFeatureBits::Materials | render::SceneResourceFeatureBits::MaterialTextures};
    }

    render::RenderGraphSceneDependency sceneDependency() const override
    {
        return consumer_
            ? render::RenderGraphSceneDependency{.source = render::RenderGraphSceneSource::Input,
                .inputs = {"first", "second", "third"}, .materialParameters = render::MaterialParameterUpdate::Refresh}
            : render::RenderGraphSceneDependency{render::RenderGraphSceneSource::World};
    }
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        if (consumer_) {
            reflection.addBufferInput("first").buffer(16, 4).shaderRead();
            reflection.addBufferInput("second").buffer(16, 4).shaderRead();
            reflection.addBufferInput("third").buffer(16, 4).shaderRead().setOptional();
        }
        reflection.addBufferOutput("value").buffer(16, 4).shaderRead();
        return reflection;
    }
    render::Result<> prepare(const render::RenderGraphCompileContext&, std::string&) override
    {
        ++probe.prepares;
        return {};
    }
    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        ++probe.compiles;
        if (context.runtimeScene == nullptr ||
            render::runtimeSceneForPath(context.runtimeScene, properties().value("path", "")) == nullptr) {
            log = "Probe received an unresolved scene";
            return render::makeError(render::Error::InvalidArgument);
        }
        if (!context.preparedScene || !context.preparedScene->snapshot ||
            context.preparedScene->snapshot->sourceResourceIdentity != context.runtimeScene->resourceIdentity() ||
            context.preparedScene->snapshot->sourceMaterialRevision != context.runtimeScene->materialRevision()) {
            log = "Streamer did not publish the matching scene generation before compile";
            return render::makeError(render::Error::Failure);
        }
        identity_ = context.runtimeScene->resourceIdentity();
        materialRevision_ = context.runtimeScene->materialRevision();
        hasView_ = context.renderView != nullptr;
        dynamicParameters_ = context.dynamicMaterialParameters;
        if (consumer_ && probe.failConsumer) {
            log = "Injected consumer scene preparation failure";
            return render::makeError(render::Error::Failure);
        }
        return {};
    }
    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        ++probe.executions;
        if (hasView_ != (context.viewConstants() != nullptr)) { return render::makeError(render::Error::Failure); }
        probe.views[context.passName()] = hasView_;
        probe.dynamicParameters[context.passName()] = dynamicParameters_;
        if (hasView_) { probe.cameras[context.passName()] = context.properties().at("camera"); }
        if (context.runtimeScene() == nullptr || identity_ != context.runtimeScene()->resourceIdentity() ||
            (materialRevision_ != context.runtimeScene()->materialRevision() &&
                !(consumer_ && context.runtimeScene()->onlyMaterialParametersChangedSince(materialRevision_))) ||
            render::runtimeSceneForPath(context.runtimeScene(), context.properties().value("path", "")) == nullptr) {
            return render::makeError(render::Error::InvalidArgument);
        }
        const auto* prepared = context.preparedScene();
        if (!prepared || !prepared->ready || !prepared->snapshot ||
            prepared->snapshot->sourceResourceIdentity != identity_ ||
            prepared->snapshot->sourceMaterialRevision != context.runtimeScene()->materialRevision()) {
            return render::makeError(render::Error::Failure);
        }
        probe.resources[context.passName()] = prepared->snapshot.get();
        probe.identities[context.passName()] = identity_;
        return {};
    }
private:
    bool consumer_;
    uint64_t identity_ = 0;
    uint64_t materialRevision_ = 0;
    bool hasView_ = false;
    bool dynamicParameters_ = false;
};

class RenderGraphSceneBindingContractTest final : public RHITest {
public:
    RenderGraphSceneBindingContractTest() { name = "render_graph_scene_binding_contract"; type = RHITestType::Rendering; }
    RHITestResult run(RHITestContext& context) override
    {
        render::registerRenderGraphPassType("SceneBindingProbeRoot", "Scene source probe",
            [] { return std::make_unique<SceneBindingProbePass>(false); });
        render::registerRenderGraphPassType("SceneBindingProbeConsumer", "Inherited scene probe",
            [] { return std::make_unique<SceneBindingProbePass>(true); });
        if (render::renderGraphPassSceneDependency("SceneBindingProbeRoot").source != render::RenderGraphSceneSource::World) {
            return RHITestResult::fail("New pass scene dependency was not discoverable without an editor whitelist");
        }
        const auto firstPath = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/LookDev/OpenPBRDefault/OpenPbrDefault.gltf";
        const auto secondPath = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/meet_mat.glb";
        scene::SceneDocument first, second;
        if (!first.load(firstPath) || !second.load(secondPath)) { return RHITestResult::fail("Probe scenes failed to load"); }
        for (bool managedSubmission : {false, true}) {
            probe = {};
            render::RenderGraph graph;
            graph.addNode("SceneBindingProbeRoot", "Root", {{"path", firstPath.string()}});
            graph.addNode("SceneBindingProbeRoot", "Independent", {{"path", secondPath.string()}, {"sceneBinding", "asset"}});
            graph.addNode("SceneBindingProbeRoot", "ViewportAsset", {{"path", secondPath.string()},
                {"sceneBinding", "asset"}, {"viewBinding", "global"}, {"camera", {{"eye", {99, 0, 0}}}}});
            graph.addNode("SceneBindingProbeConsumer", "ViewportConsumer", {});
            graph.addEdge("ViewportAsset.value", "ViewportConsumer.first");
            graph.addEdge("ViewportAsset.value", "ViewportConsumer.second");
            // Exercise both optional contracts in each execution API: this
            // consumer connects the same producer, while Consumer leaves it absent.
            graph.addEdge("ViewportAsset.value", "ViewportConsumer.third");
            graph.markOutput("ViewportConsumer.value");
            graph.addNode("SceneBindingProbeConsumer", "Consumer", {{"path", "deliberately-missing-asset.glb"}});
            graph.addEdge("Root.value", "Consumer.first");
            graph.addEdge("Root.value", "Consumer.second");
            graph.markOutput("Consumer.value");
            graph.markOutput("Independent.value");
            render::RenderView view;
            render::RenderGraphExecutor executor;
            executor.bindRenderView(&view);
            executor.bindRuntimeScene(&first);
            std::string log;
            auto result = executor.compile(context.device, graph, 8, 8, log);
            if (!result) { return RHITestResult::fail("Initial binding: " + log); }
            graph.clearDirty();
            auto* originalOutput = executor.outputResource("Consumer.value");
            const auto* originalBuffer = originalOutput->buffer;
            render::QueueSubmissionTracker submissions;
            render::RenderFrameContext frame;
            std::unique_ptr<render::CommandPool> pool;
            std::unique_ptr<render::CommandBuffer> commands;
            if (!submissions.initialize(context.device, context.graphicsQueue) ||
                !context.device.createCommandPool(context.graphicsQueue).transform([&](auto rhiValue) { pool = std::move(rhiValue); }) || !pool->createCommandBuffer().transform([&](auto rhiValue) { commands = std::move(rhiValue); })) {
                return RHITestResult::fail("Probe command setup failed");
            }
            uint64_t frameIndex = 0;
            const auto renderFrame = [&]() -> render::Result<> {
                if (managedSubmission) {
                    auto status = executor.execute(render::RenderGraphSubmitDesc{.graphicsQueue = &context.graphicsQueue});
                    if (status) { status = executor.waitForSubmittedWork(); }
                    return status;
                }
                auto status = frame.begin(frameIndex++);
                if (status) { status = pool->reset(); }
                if (status) { status = commands->begin(frame.submissionContext()); }
                if (status) { status = executor.execute(*commands); }
                if (status) { status = commands->end(); }
                if (status) {
                    render::CommandBuffer* submitted[] = {commands.get()};
                    status = submissions.submit({.commandBuffers = {submitted, 1}}, frame);
                }
                if (!status) { (void)pool->reset(); frame.cancel(); return status; }
                return frame.wait();
            };
            const auto matches = [&](uint64_t identity) {
                return probe.identities["Root"] == identity && probe.identities["Consumer"] == identity &&
                    probe.identities["Independent"] != identity &&
                    probe.resources["Root"] == probe.resources["Consumer"] &&
                    probe.resources["Root"] != probe.resources["Independent"] &&
                    executor.outputResource("Consumer.value") == originalOutput && originalOutput->buffer == originalBuffer;
            };
            if (!renderFrame() || !matches(first.resourceIdentity())) { return RHITestResult::fail("Initial frame binding mismatch"); }
            if (!probe.dynamicParameters["Root"] || !probe.dynamicParameters["Consumer"] ||
                probe.dynamicParameters["Independent"] || probe.dynamicParameters["ViewportConsumer"]) {
                return RHITestResult::fail("Only world-bound passes should expect live material parameters");
            }
            if (!probe.views["Root"] || !probe.views["Consumer"] || probe.views["Independent"]) {
                return RHITestResult::fail("World and independent asset view bindings");
            }
            if (!probe.views["ViewportAsset"] || !probe.views["ViewportConsumer"] ||
                probe.identities["ViewportAsset"] != probe.identities["Independent"] ||
                probe.identities["ViewportConsumer"] != probe.identities["Independent"]) {
                return RHITestResult::fail("Explicit global view must preserve asset scene ownership and consumer inheritance");
            }
            const uint32_t stableCompiles = probe.compiles;
            auto movedCamera = view.camera();
            movedCamera.eye[0] += 1.f;
            movedCamera.center[0] += .25f;
            if (!view.setCamera(movedCamera) || !renderFrame() || probe.compiles != stableCompiles ||
                probe.cameras["ViewportAsset"] != view.cameraProperties() ||
                probe.cameras["ViewportConsumer"] != view.cameraProperties()) {
                return RHITestResult::fail("Asset and resolve must follow viewport translation/rotation without recompiling");
            }
            if (!renderFrame() || probe.compiles != stableCompiles) { return RHITestResult::fail("Unchanged scene was recompiled"); }
            // Same object and path, new document identity, no graph dirty or rebind call.
            if (!first.load(firstPath) || !renderFrame() || !matches(first.resourceIdentity())) {
                return RHITestResult::fail("Same-address scene replacement was not refreshed automatically");
            }
            auto material = first.materials().front();
            const uint32_t beforeColor = probe.compiles;
            material.baseColorFactor.x *= 0.5f;
            if (!first.setMaterialProperties(0, material) || !renderFrame() || !matches(first.resourceIdentity()) ||
                probe.compiles != beforeColor + 1) {
                return RHITestResult::fail("Color edit must refresh both snapshots and recompile only the default root");
            }
            material.baseColorFactor.w = 0.45f;
            if (!first.setMaterialProperties(0, material)) { return RHITestResult::fail("Alpha edit rejected"); }
            material.roughnessFactor = 0.35f;
            material.metallicFactor = 0.7f;
            material.valueParameters[0] = 0.625f;
            if (!first.setMaterialProperties(0, material) || !renderFrame() || !matches(first.resourceIdentity()) ||
                probe.compiles != beforeColor + 2) {
                return RHITestResult::fail("Alpha, scalar and slot edits must reuse the dynamic consumer");
            }
            material.alphaMode = material.alphaMode == "MASK" ? "OPAQUE" : "MASK";
            if (!first.setMaterialProperties(0, material)) { return RHITestResult::fail("Coverage mode edit rejected"); }
            material.baseColorFactor.x *= 0.5f;
            if (!first.setMaterialProperties(0, material) || !renderFrame() || !matches(first.resourceIdentity()) ||
                probe.compiles != beforeColor + 4) {
                return RHITestResult::fail("RGB after a coverage mode change must not hide the structural update");
            }
            // Fail after the root has prepared the new source. No pass may execute.
            const uint32_t previousExecutions = probe.executions;
            executor.bindRuntimeScene(&second);
            probe.failConsumer = true;
            if (renderFrame() || probe.executions != previousExecutions) {
                return RHITestResult::fail("Partial scene preparation was exposed to a frame");
            }
            // Return to the previous identity: all partially changed resources must
            // be restored, even though its published generation already matches.
            probe.failConsumer = false;
            executor.bindRuntimeScene(&first);
            if (!renderFrame() || !matches(first.resourceIdentity())) { return RHITestResult::fail("Preparation rollback did not restore resources"); }
            executor.bindRuntimeScene(&second);
            if (!renderFrame() || !matches(second.resourceIdentity())) { return RHITestResult::fail("Different-path world replacement failed"); }
            const uint32_t worldCompiles = probe.compiles;
            graph.setNodeRuntimeProperty(graph.findNode("Consumer")->id, "path", "another-missing-asset.glb");
            executor.syncRuntimeProperties(graph);
            if (!renderFrame() || !matches(second.resourceIdentity()) || probe.compiles != worldCompiles) {
                return RHITestResult::fail("Authored consumer path overrode inherited binding");
            }
            if (graph.dirty()) { return RHITestResult::fail("Test unexpectedly relied on graph dirty"); }
            // Reject a mixed producer bundle before any pass prepares GPU resources.
            auto invalid = graph;
            for (const auto edge : invalid.edges()) {
                if (edge.dstPass == "Consumer" && edge.dstField == "second") { invalid.removeEdge(edge.id); break; }
            }
            invalid.addEdge("Independent.value", "Consumer.second");
            render::RenderGraphExecutor rejected;
            rejected.bindRuntimeScene(&first);
            const uint32_t beforeInvalid = probe.compiles;
            const uint32_t beforeInvalidPrepares = probe.prepares;
            result = rejected.compile(context.device, invalid, 8, 8, log);
            if (result || probe.compiles != beforeInvalid || probe.prepares != beforeInvalidPrepares ||
                log.find("same scene producer") == std::string::npos) {
                return RHITestResult::fail("Mixed scene input bundle was not rejected before preparation: " + log);
            }
            auto invalidOptional = graph;
            invalidOptional.addEdge("Independent.value", "Consumer.third");
            render::RenderGraphExecutor rejectedOptional;
            rejectedOptional.bindRuntimeScene(&first);
            log.clear();
            result = rejectedOptional.compile(context.device, invalidOptional, 8, 8, log);
            if (result || probe.compiles != beforeInvalid || probe.prepares != beforeInvalidPrepares ||
                log.find("same scene producer") == std::string::npos) {
                return RHITestResult::fail("Mixed optional scene input was not rejected before preparation: " + log);
            }
            auto missingRequired = graph;
            for (const auto edge : missingRequired.edges()) {
                if (edge.dstPass == "Consumer" && edge.dstField == "first") { missingRequired.removeEdge(edge.id); break; }
            }
            render::RenderGraphExecutor rejectedRequired;
            rejectedRequired.bindRuntimeScene(&first);
            log.clear();
            result = rejectedRequired.compile(context.device, missingRequired, 8, 8, log);
            if (result || probe.compiles != beforeInvalid || probe.prepares != beforeInvalidPrepares) {
                return RHITestResult::fail("Missing required scene input was not rejected before preparation: " + log);
            }
            auto assetView = graph;
            for (const auto edge : graph.edges()) {
                if (edge.dstPass == "Consumer") {
                    assetView.removeEdge(edge.id);
                    assetView.addEdge("Independent.value", "Consumer." + edge.dstField);
                }
            }
            if (!executor.compile(context.device, assetView, 8, 8, log) || !renderFrame() || probe.views["Consumer"]) {
                return RHITestResult::fail("Scene inputs must inherit the independent asset view: " + log);
            }
        }
        return RHITestResult::pass("Both execute APIs: generation refresh, independent asset, optional input ownership, required inputs, stable handles and preparation failure recovery");
    }
};
METALLIC_REGISTER_RHI_TEST(RenderGraphSceneBindingContractTest);
} // namespace
} // namespace metallic::tests
