#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "RHITest.h"
#include "harness/Fixtures.h"
#include "SharedPreviewDevice.h"
#include "Editor/StreamSceneOpen.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/HistoryResources.h"

#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphRealtimeGI.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"

#include <spdlog/spdlog.h>
#include "Runtime/Render/GPUDrivenRaster.h"
#include "Runtime/Render/ImportanceSampling.h"
#include "Runtime/Render/ReGIR.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/SceneDocument.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

#include "RenderGraphTestsInternal.h"

namespace metallic::tests::rg_workflow_tests {
namespace {

using namespace rg_test_detail;

class RenderGraphSceneSwitchRetirementTest : public RHITest {
public:
    RenderGraphSceneSwitchRetirementTest()
    {
        type = RHITestType::Resource;
        name = "render_graph_scene_switch_retirement";
    }
    RHITestResult run(RHITestContext& context) override
    {
        registerTestPass();
        render::RenderGraph graph;
        auto* node = graph.addNode("TestRetainedScenePass", "Scene");
        graph.markOutput("Scene.color");
        {
            render::RenderGraphExecutor executor;
            for (uint32_t scene = 0; scene < 3; ++scene) {
                graph.setNodeProperties(node->id, {{"scene", scene}});
                std::string log;
                auto result = executor.compile(context.device, graph, 32, 32, log);
                if (!result) { return RHITestResult::fail(log); }
                // Leave both queued slots populated. Compile must wait and release
                // these owners before the next scene's compile allocates anything.
                for (uint32_t frame = 0; frame < 2; ++frame) {
                    result = executor.execute(render::RenderGraphSubmitDesc{
                        .graphicsQueue = context.device.getQueue(render::QueueType::Graphics),
                    });
                    if (!result) { return RHITestResult::fail(toString(result)); }
                }
            }
        }
        if (!testRetainedSceneBuffer.expired()) {
            return RHITestResult::fail("Submitted scene owner survived executor destruction");
        }
        return RHITestResult::pass();
    }
};

class RenderGraphResizeReusesCompiledPassesTest : public RHITest {
public:
    RenderGraphResizeReusesCompiledPassesTest()
    {
        type = RHITestType::Resource;
        name = "render_graph_resize_reuses_compiled_passes";
    }

    RHITestResult run(RHITestContext& context) override
    {
        registerTestPass();

        const auto initialBudget = context.device.memoryBudget();
        struct RestoreBudget {
            render::Device& device;
            render::MemoryBudgetPolicy policy;
            ~RestoreBudget() { device.setMemoryBudgetPolicy(policy); }
        } restoreBudget{context.device, initialBudget.policy};
        auto policy = initialBudget.policy;
        policy.enabled = true;
        policy.safetyBytes = 8ull * 1024 * 1024;
        policy.graphReserveBytes = 8ull * 1024 * 1024;
        context.device.setMemoryBudgetPolicy(policy);

        render::RenderGraph graph;
        graph.setName("ResizeReuse");
        render::RenderGraphNode* node = graph.addNode("TestResizeCompilePass", "Resize");
        if (node == nullptr) {
            return RHITestResult::fail("failed to add resize test pass node");
        }
        graph.markOutput("Resize.color");

        uint32_t& compileCount = testResizeCompileCount();
        compileCount = 0;

        render::RenderGraphExecutor executor;
        std::string log;
        render::Result<> result = executor.compile(context.device, graph, 64, 48, log);
        if (!result) {
            return RHITestResult::fail(std::string("initial RenderGraphExecutor::compile returned ") + toString(result) + ": " + log);
        }
        if (compileCount != 1) {
            return RHITestResult::fail(
                std::string("expected one pass compile after initial compile, got ") +
                std::to_string(compileCount));
        }

        const render::RenderGraphResource* output = executor.outputResource("Resize.color");
        if (output == nullptr || output->desc.width != 64 || output->desc.height != 48) {
            return RHITestResult::fail("initial resize test output dimensions are invalid");
        }

        result = executor.compile(context.device, graph, 128, 96, log);
        if (!result) {
            return RHITestResult::fail(std::string("resize RenderGraphExecutor::compile returned ") + toString(result) + ": " + log);
        }
        if (compileCount != 1) {
            return RHITestResult::fail(
                std::string("resize recompiled pass PSO path; compile count is ") +
                std::to_string(compileCount));
        }

        output = executor.outputResource("Resize.color");
        if (output == nullptr || output->desc.width != 128 || output->desc.height != 96) {
            return RHITestResult::fail("resized graph output dimensions were not rebuilt");
        }

        render::RenderGraphProperties properties = render::RenderGraphProperties::object();
        properties["variant"] = 1;
        if (!graph.setNodeProperties(node->id, std::move(properties))) {
            return RHITestResult::fail("failed to update resize test pass static properties");
        }

        result = executor.compile(context.device, graph, 128, 96, log);
        if (!result) {
            return RHITestResult::fail(std::string("static property RenderGraphExecutor::compile returned ") + toString(result) + ": " + log);
        }
        if (compileCount != 2) {
            return RHITestResult::fail(
                std::string("static property change did not force full pass compile; compile count is ") +
                std::to_string(compileCount));
        }

        if (context.device.memoryBudget().reservedBytes != initialBudget.reservedBytes) {
            return RHITestResult::fail("Compile/resize leaked graph budget reservations");
        }
        policy.graphReserveBytes = UINT64_MAX;
        context.device.setMemoryBudgetPolicy(policy);
        result = executor.compile(context.device, graph, 128, 96, log);
        if (!render::hasError(result, render::Error::OutOfMemory) ||
                context.device.memoryBudget().reservedBytes != initialBudget.reservedBytes) {
            return RHITestResult::fail("Failed graph budget preflight did not release reservations");
        }
        policy.graphReserveBytes = 8ull * 1024 * 1024;
        context.device.setMemoryBudgetPolicy(policy);
        result = executor.compile(context.device, graph, 128, 96, log);
        if (!result || context.device.memoryBudget().reservedBytes != initialBudget.reservedBytes) {
            return RHITestResult::fail("Graph could not recover after budget preflight failure: " + log);
        }

        return RHITestResult::pass();
    }
};

class RenderGraphPreviewActualOutputExtentTest : public RHITest {
public:
    RenderGraphPreviewActualOutputExtentTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_preview_actual_output_extent";
    }

    RHITestResult run(RHITestContext&) override
    {
        registerTestPass();

        constexpr uint32_t kRequestedWidth = 320;
        constexpr uint32_t kRequestedHeight = 180;
        constexpr uint32_t kOutputWidth = 80;
        constexpr uint32_t kOutputHeight = 45;

        render::RenderGraphProperties properties = render::RenderGraphProperties::object();
        properties["outputWidth"] = kOutputWidth;
        properties["outputHeight"] = kOutputHeight;

        render::RenderGraph graph;
        graph.setName("PreviewActualOutputExtent");
        render::RenderGraphNode* producer = graph.addNode(
            "TestTextureExtentProducerPass",
            "Producer",
            properties);
        if (producer == nullptr ||
            !graph.markOutput("Producer.color")) {
            return RHITestResult::fail("failed to construct actual-output-extent preview graph");
        }

        render::RenderGraphPreviewRenderer preview;
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false);
        if (!result) {
            return RHITestResult::skip(
                std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        result = preview.render(
            graph,
            kRequestedWidth,
            kRequestedHeight,
            "Producer.color");
        if (!result) {
            return RHITestResult::fail(
                std::string("actual-output-extent preview render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }

        if (preview.width() != kOutputWidth || preview.height() != kOutputHeight) {
            return RHITestResult::fail(
                std::string("preview reported ") +
                std::to_string(preview.width()) +
                "x" +
                std::to_string(preview.height()) +
                " instead of the actual 80x45 output extent");
        }

        constexpr size_t kExpectedPixelCount =
            static_cast<size_t>(kOutputWidth) * static_cast<size_t>(kOutputHeight);
        if (preview.pixels().size() != kExpectedPixelCount) {
            return RHITestResult::fail(
                std::string("preview pixel count was ") +
                std::to_string(preview.pixels().size()) +
                " instead of " +
                std::to_string(kExpectedPixelCount));
        }

        properties["outputRgba16"] = true;
        if (!graph.setNodeProperties(producer->id, std::move(properties))) {
            return RHITestResult::fail("failed to switch preview output to RGBA16F");
        }
        result = preview.render(
            graph,
            kRequestedWidth,
            kRequestedHeight,
            "Producer.color");
        if (!result) {
            return RHITestResult::fail(
                std::string("RGBA16F actual-output-extent preview returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        if (preview.width() != kOutputWidth ||
            preview.height() != kOutputHeight ||
            preview.pixels().size() != kExpectedPixelCount) {
            return RHITestResult::fail("RGBA16F preview did not preserve the actual output extent");
        }

        return RHITestResult::pass();
    }
};

class RenderGraphTextureArrayLayerPropagationTest : public RHITest {
public:
    RenderGraphTextureArrayLayerPropagationTest()
    {
        type = RHITestType::Resource;
        name = "render_graph_texture_array_layer_propagation";
    }

    RHITestResult run(RHITestContext& context) override
    {
        registerTestPass();

        for (const uint32_t inputLayers : {0u, 6u}) {
            render::RenderGraph graph;
            graph.setName("TextureArrayLayerPropagation");
            if (graph.addNode("TestTextureExtentProducerPass", "Producer", {{"outputLayers", 6u}}) == nullptr ||
                graph.addNode("TestTextureExtentConsumerPass", "Consumer", {{"inputLayers", inputLayers}}) == nullptr ||
                !graph.addEdge("Producer.color", "Consumer.input") || !graph.markOutput("Consumer.color")) {
                return RHITestResult::fail("failed to construct texture array propagation graph");
            }

            render::RenderGraphExecutor executor;
            std::string log;
            render::Result<> result = executor.compile(context.device, graph, 32, 24, log);
            if (!result) {
                return RHITestResult::fail("compile rejected a six-layer producer with inputLayers=" +
                    std::to_string(inputLayers) + ": " + toString(result) + ": " + log);
            }
            const render::RenderGraphResource* output = executor.outputResource("Producer.color");
            if (output == nullptr || output->texture == nullptr || output->view == nullptr ||
                output->desc.type != render::TextureType::Texture2D || output->desc.layerCount != 6u ||
                output->texture->desc().layerCount != 6u || output->view->desc().range.baseLayer != 0u ||
                output->view->desc().range.layerCount != 6u) {
                return RHITestResult::fail("six-layer output did not produce a six-layer native texture and view");
            }
            const render::RenderGraphResource* consumerOutput = executor.outputResource("Consumer.color");
            if (consumerOutput == nullptr || consumerOutput->desc.layerCount != 1u) {
                return RHITestResult::fail("array input changed the consumer's default single-layer output");
            }

            testTextureExtentExecutionState() = {};
            result = executor.execute(render::RenderGraphSubmitDesc{.graphicsQueue = &context.graphicsQueue});
            if (!result) {
                return RHITestResult::fail("texture array execute returned " + std::string(toString(result)));
            }
            result = executor.waitForSubmittedWork(5'000'000'000ull);
            if (!result) {
                return RHITestResult::fail("texture array waitForSubmittedWork returned " + std::string(toString(result)));
            }
            const TestTextureExtentExecutionState& state = testTextureExtentExecutionState();
            if (state.producerOutputLayers != 6u || state.producerViewLayers != 6u ||
                state.consumerInputLayers != 6u || state.consumerInputViewLayers != 6u) {
                return RHITestResult::fail("execution did not preserve all six layers in producer and consumer handles");
            }
        }
        return RHITestResult::pass("six layers reach native resources and consumer execution for wildcard and exact inputs");
    }
};

class RenderGraphTextureArrayLayerConstraintTest : public RHITest {
public:
    RenderGraphTextureArrayLayerConstraintTest()
    {
        type = RHITestType::Resource;
        name = "render_graph_texture_array_layer_constraints";
    }

    RHITestResult run(RHITestContext& context) override
    {
        registerTestPass();
        struct InvalidCase {
            const char* name;
            render::RenderGraphProperties producerProperties;
            bool connectSingleLayerConsumer;
        };
        const std::array cases{
            InvalidCase{"single-layer input", {{"outputLayers", 6u}}, true},
            InvalidCase{"zero-layer output", {{"outputLayers", 0u}}, false},
            InvalidCase{"3D array output", {{"outputLayers", 6u}, {"output3D", true}}, false},
            InvalidCase{"array presentation output", {{"outputLayers", 6u}, {"presentationOutput", true}}, false},
        };
        for (const InvalidCase& invalid : cases) {
            render::RenderGraph graph;
            graph.setName("TextureArrayLayerConstraints");
            if (graph.addNode("TestTextureExtentProducerPass", "Producer", invalid.producerProperties) == nullptr) {
                return RHITestResult::fail("failed to create array constraint producer");
            }
            if (invalid.connectSingleLayerConsumer) {
                if (graph.addNode("TestTextureExtentConsumerPass", "Consumer", {{"inputLayers", 1u}}) == nullptr ||
                    !graph.addEdge("Producer.color", "Consumer.input") || !graph.markOutput("Consumer.color")) {
                    return RHITestResult::fail("failed to connect single-layer array constraint consumer");
                }
            } else if (!graph.markOutput("Producer.color")) {
                return RHITestResult::fail("failed to mark array constraint output");
            }

            render::RenderGraphExecutor executor;
            std::string log;
            const render::Result<> result = executor.compile(context.device, graph, 32, 24, log);
            if (result || !render::hasError(result, render::Error::InvalidArgument) || executor.compiled()) {
                return RHITestResult::fail(std::string("compile accepted invalid ") + invalid.name + ": " + log);
            }
        }
        return RHITestResult::pass("rejected incompatible input, zero output, 3D arrays and array presentation");
    }
};

class RenderGraphTextureExtentConstraintPropagationTest : public RHITest {
public:
    RenderGraphTextureExtentConstraintPropagationTest()
    {
        type = RHITestType::Resource;
        name = "render_graph_texture_extent_constraint_propagation";
    }

    RHITestResult run(RHITestContext& context) override
    {
        registerTestPass();

        constexpr uint32_t kGraphWidth = 320;
        constexpr uint32_t kGraphHeight = 180;
        constexpr uint32_t kProducerWidth = 80;
        constexpr uint32_t kProducerHeight = 45;
        constexpr uint32_t kUpdatedProducerWidth = 64;
        constexpr uint32_t kUpdatedProducerHeight = 36;
        constexpr uint32_t kAtlasWidth = 96;
        constexpr uint32_t kAtlasHeight = 72;

        render::RenderGraphProperties consumerProperties = render::RenderGraphProperties::object();
        consumerProperties["inputWidth"] = kProducerWidth;
        consumerProperties["inputHeight"] = kProducerHeight;
        consumerProperties["tileSize"] = 16u;

        render::RenderGraph graph;
        graph.setName("TextureExtentConstraintPropagation");
        render::RenderGraphNode* atlasReader = graph.addNode("TestTextureExtentRelayPass", "AtlasReader");
        render::RenderGraphNode* producer = graph.addNode("TestTextureExtentProducerPass", "Producer",
            {{"atlasWidth", kAtlasWidth}, {"atlasHeight", kAtlasHeight}});
        render::RenderGraphNode* consumer = graph.addNode("TestTextureExtentConsumerPass", "Consumer");
        if (atlasReader == nullptr || producer == nullptr ||
            consumer == nullptr ||
            !graph.addEdge("Producer.color", "Consumer.input") ||
            !graph.addEdge("Producer.atlas", "AtlasReader.input") ||
            !graph.markOutput("AtlasReader.color") ||
            !graph.markOutput("Consumer.color")) {
            return RHITestResult::fail("failed to construct texture extent propagation graph");
        }
        if (!graph.setNodeRuntimeProperties(consumer->id, consumerProperties)) {
            return RHITestResult::fail("failed to set runtime texture extent constraints");
        }

        render::RenderGraphExecutor executor;
        std::string log;
        render::Result<> result = executor.compile(
            context.device,
            graph,
            kGraphWidth,
            kGraphHeight,
            log);
        if (!result) {
            return RHITestResult::fail(
                std::string("RenderGraphExecutor::compile returned ") +
                toString(result) + ": " + log);
        }

        const render::RenderGraphResource* producerOutput = executor.outputResource("Producer.color");
        const render::RenderGraphResource* consumerOutput = executor.outputResource("Consumer.color");
        const auto* volume = executor.outputResource("Consumer.volume");
        if (!volume || volume->desc.width != 5 || volume->desc.height != 3 || volume->desc.depth != 4) {
            return RHITestResult::fail("froxel extent did not round the negotiated 80x45 input up to 5x3 tiles");
        }
        if (producerOutput == nullptr ||
            producerOutput->desc.width != kProducerWidth ||
            producerOutput->desc.height != kProducerHeight) {
            return RHITestResult::fail(
                "explicit consumer input extent did not propagate to the producer resource");
        }
        if (consumerOutput == nullptr ||
            consumerOutput->desc.width != kGraphWidth ||
            consumerOutput->desc.height != kGraphHeight) {
            return RHITestResult::fail(
                "default consumer output did not preserve the global graph extent");
        }

        testTextureExtentExecutionState() = {};
        result = executor.execute(render::RenderGraphSubmitDesc{
            .graphicsQueue = &context.graphicsQueue,
        });
        if (!result) {
            return RHITestResult::fail(
                std::string("RenderGraphExecutor::execute returned ") + toString(result));
        }
        result = executor.waitForSubmittedWork(5'000'000'000ull);
        if (!result) {
            return RHITestResult::fail(
                std::string("RenderGraphExecutor::waitForSubmittedWork returned ") +
                toString(result));
        }

        const TestTextureExtentExecutionState& state = testTextureExtentExecutionState();
        if (state.relayInputWidth != kAtlasWidth || state.relayInputHeight != kAtlasHeight ||
            state.relayContextWidth != kAtlasWidth || state.relayContextHeight != kAtlasHeight) {
            return RHITestResult::fail("independent atlas extent did not reach its downstream reader");
        }
        if (state.producerContextWidth != kProducerWidth ||
            state.producerContextHeight != kProducerHeight ||
            state.producerOutputWidth != kProducerWidth ||
            state.producerOutputHeight != kProducerHeight) {
            return RHITestResult::fail(
                "producer execution context did not use the propagated texture extent");
        }
        if (state.consumerContextWidth != kGraphWidth ||
            state.consumerContextHeight != kGraphHeight ||
            state.consumerInputWidth != kProducerWidth ||
            state.consumerInputHeight != kProducerHeight ||
            state.consumerOutputWidth != kGraphWidth ||
            state.consumerOutputHeight != kGraphHeight) {
            return RHITestResult::fail(
                "consumer execution context or resources did not preserve split input/output extents");
        }

        consumerProperties["inputWidth"] = kUpdatedProducerWidth;
        consumerProperties["inputHeight"] = kUpdatedProducerHeight;
        if (!graph.setNodeRuntimeProperties(consumer->id, std::move(consumerProperties))) {
            return RHITestResult::fail("failed to update runtime texture extent constraints");
        }
        result = executor.compile(context.device, graph, kGraphWidth, kGraphHeight, log);
        if (!result) {
            return RHITestResult::fail(
                std::string("runtime extent RenderGraphExecutor::compile returned ") +
                toString(result) + ": " + log);
        }
        producerOutput = executor.outputResource("Producer.color");
        volume = executor.outputResource("Consumer.volume");
        if (!volume || volume->desc.width != 4 || volume->desc.height != 3) {
            return RHITestResult::fail("froxel extent did not follow the recompiled 64x36 input");
        }
        if (producerOutput == nullptr ||
            producerOutput->desc.width != kUpdatedProducerWidth ||
            producerOutput->desc.height != kUpdatedProducerHeight) {
            return RHITestResult::fail(
                "updated runtime input extent did not rebuild the producer resource");
        }

        testTextureExtentExecutionState() = {};
        result = executor.execute(render::RenderGraphSubmitDesc{
            .graphicsQueue = &context.graphicsQueue,
        });
        if (!result) {
            return RHITestResult::fail(
                std::string("updated extent RenderGraphExecutor::execute returned ") + toString(result));
        }
        result = executor.waitForSubmittedWork(5'000'000'000ull);
        if (!result) {
            return RHITestResult::fail(
                std::string("updated extent waitForSubmittedWork returned ") + toString(result));
        }
        const TestTextureExtentExecutionState& updatedState = testTextureExtentExecutionState();
        if (updatedState.producerContextWidth != kUpdatedProducerWidth ||
            updatedState.producerContextHeight != kUpdatedProducerHeight ||
            updatedState.consumerContextWidth != kGraphWidth ||
            updatedState.consumerContextHeight != kGraphHeight ||
            updatedState.consumerInputWidth != kUpdatedProducerWidth ||
            updatedState.consumerInputHeight != kUpdatedProducerHeight) {
            return RHITestResult::fail(
                "runtime extent rebuild did not update producer/consumer execution dimensions");
        }

        return RHITestResult::pass(
            "propagated and rebuilt runtime input extents while preserving 320x180 output");
    }
};

class RenderGraphTextureExtentConstraintConflictTest : public RHITest {
public:
    RenderGraphTextureExtentConstraintConflictTest()
    {
        type = RHITestType::Resource;
        name = "render_graph_texture_extent_constraint_conflict";
    }

    RHITestResult run(RHITestContext& context) override
    {
        registerTestPass();

        render::RenderGraphProperties firstConsumerProperties =
            render::RenderGraphProperties::object();
        firstConsumerProperties["inputWidth"] = 80u;
        firstConsumerProperties["inputHeight"] = 45u;
        render::RenderGraphProperties secondConsumerProperties =
            render::RenderGraphProperties::object();
        secondConsumerProperties["inputWidth"] = 64u;
        secondConsumerProperties["inputHeight"] = 36u;

        render::RenderGraph graph;
        graph.setName("TextureExtentConstraintConflict");
        if (graph.addNode("TestTextureExtentProducerPass", "Producer") == nullptr ||
            graph.addNode(
                "TestTextureExtentConsumerPass",
                "FirstConsumer",
                firstConsumerProperties) == nullptr ||
            graph.addNode(
                "TestTextureExtentConsumerPass",
                "SecondConsumer",
                secondConsumerProperties) == nullptr ||
            !graph.addEdge("Producer.color", "FirstConsumer.input") ||
            !graph.addEdge("Producer.color", "SecondConsumer.input") ||
            !graph.markOutput("FirstConsumer.color") ||
            !graph.markOutput("SecondConsumer.color")) {
            return RHITestResult::fail("failed to construct conflicting texture extent graph");
        }

        render::RenderGraphExecutor executor;
        std::string log;
        const render::Result<> result = executor.compile(context.device, graph, 320, 180, log);
        if (result ||
            !render::hasError(result, render::Error::InvalidArgument) ||
            executor.compiled()) {
            return RHITestResult::fail(
                "RenderGraph compile accepted conflicting explicit consumer input extents: " + log);
        }

        return RHITestResult::pass(
            "rejected conflicting 80x45 and 64x36 constraints on one producer output");
    }
};

class RenderGraphTextureExtentConstraintMultihopPropagationTest : public RHITest {
public:
    RenderGraphTextureExtentConstraintMultihopPropagationTest()
    {
        type = RHITestType::Resource;
        name = "render_graph_texture_extent_constraint_multihop_propagation";
    }

    RHITestResult run(RHITestContext& context) override
    {
        registerTestPass();

        constexpr uint32_t kGraphWidth = 320;
        constexpr uint32_t kGraphHeight = 180;
        constexpr uint32_t kConstrainedWidth = 80;
        constexpr uint32_t kConstrainedHeight = 45;

        render::RenderGraphProperties consumerProperties =
            render::RenderGraphProperties::object();
        consumerProperties["inputWidth"] = kConstrainedWidth;
        consumerProperties["inputHeight"] = kConstrainedHeight;

        render::RenderGraph graph;
        graph.setName("TextureExtentConstraintMultihopPropagation");
        if (graph.addNode("TestTextureExtentProducerPass", "Producer", {{"viewBinding", "local"}}) == nullptr ||
            graph.addNode("TestTextureExtentRelayPass", "Relay") == nullptr ||
            graph.addNode(
                "TestTextureExtentConsumerPass",
                "Consumer",
                consumerProperties) == nullptr ||
            !graph.addEdge("Producer.color", "Relay.input") ||
            !graph.addEdge("Relay.color", "Consumer.input") ||
            !graph.markOutput("Consumer.color")) {
            return RHITestResult::fail("failed to construct multihop texture extent graph");
        }

        render::RenderGraphExecutor executor;
        std::string log;
        render::Result<> result = executor.compile(
            context.device,
            graph,
            kGraphWidth,
            kGraphHeight,
            log);
        if (!result) {
            return RHITestResult::fail(
                std::string("RenderGraphExecutor::compile returned ") +
                toString(result) + ": " + log);
        }

        const render::RenderGraphResource* producerOutput =
            executor.outputResource("Producer.color");
        const render::RenderGraphResource* relayOutput = executor.outputResource("Relay.color");
        const render::RenderGraphResource* consumerOutput =
            executor.outputResource("Consumer.color");
        if (producerOutput == nullptr ||
            producerOutput->desc.width != kConstrainedWidth ||
            producerOutput->desc.height != kConstrainedHeight ||
            relayOutput == nullptr ||
            relayOutput->desc.width != kConstrainedWidth ||
            relayOutput->desc.height != kConstrainedHeight) {
            return RHITestResult::fail(
                "explicit downstream input extent did not propagate through the relay resources");
        }
        if (consumerOutput == nullptr ||
            consumerOutput->desc.width != kGraphWidth ||
            consumerOutput->desc.height != kGraphHeight) {
            return RHITestResult::fail(
                "multihop consumer output did not preserve the global graph extent");
        }

        testTextureExtentExecutionState() = {};
        result = executor.execute(render::RenderGraphSubmitDesc{
            .graphicsQueue = &context.graphicsQueue,
        });
        if (!result) {
            return RHITestResult::fail(
                std::string("RenderGraphExecutor::execute returned ") + toString(result));
        }
        result = executor.waitForSubmittedWork(5'000'000'000ull);
        if (!result) {
            return RHITestResult::fail(
                std::string("RenderGraphExecutor::waitForSubmittedWork returned ") +
                toString(result));
        }

        const TestTextureExtentExecutionState& state = testTextureExtentExecutionState();
        if (state.producerContextWidth != kConstrainedWidth ||
            state.producerContextHeight != kConstrainedHeight ||
            state.producerOutputWidth != kConstrainedWidth ||
            state.producerOutputHeight != kConstrainedHeight) {
            return RHITestResult::fail(
                "multihop producer resource or execution context has the wrong extent");
        }
        if (state.relayContextWidth != kConstrainedWidth ||
            state.relayContextHeight != kConstrainedHeight ||
            state.relayInputWidth != kConstrainedWidth ||
            state.relayInputHeight != kConstrainedHeight ||
            state.relayOutputWidth != kConstrainedWidth ||
            state.relayOutputHeight != kConstrainedHeight) {
            return RHITestResult::fail(
                "relay input, output, or execution context did not inherit the multihop constraint");
        }
        if (state.consumerContextWidth != kGraphWidth ||
            state.consumerContextHeight != kGraphHeight ||
            state.consumerInputWidth != kConstrainedWidth ||
            state.consumerInputHeight != kConstrainedHeight ||
            state.consumerOutputWidth != kGraphWidth ||
            state.consumerOutputHeight != kGraphHeight) {
            return RHITestResult::fail(
                "multihop consumer did not preserve split input/output execution extents");
        }
        if (state.producerDisplayWidth != kGraphWidth || state.producerDisplayHeight != kGraphHeight ||
            state.relayDisplayWidth != kGraphWidth || state.relayDisplayHeight != kGraphHeight ||
            state.consumerDisplayWidth != kGraphWidth || state.consumerDisplayHeight != kGraphHeight) {
            return RHITestResult::fail(
                "Local and shared-view passes did not retain the graph display extent independently of internal texture sizes");
        }

        return RHITestResult::pass(
            "propagated 80x45 through an implicit relay while preserving 320x180 output and display extent across local/shared views");
    }
};

class RenderGraphTextureExtentConstraintRelayConflictTest : public RHITest {
public:
    RenderGraphTextureExtentConstraintRelayConflictTest()
    {
        type = RHITestType::Resource;
        name = "render_graph_texture_extent_constraint_relay_conflict";
    }

    RHITestResult run(RHITestContext& context) override
    {
        registerTestPass();

        render::RenderGraphProperties producerProperties =
            render::RenderGraphProperties::object();
        producerProperties["outputWidth"] = 80u;
        producerProperties["outputHeight"] = 45u;
        render::RenderGraphProperties relayProperties =
            render::RenderGraphProperties::object();
        relayProperties["outputWidth"] = 320u;
        relayProperties["outputHeight"] = 180u;

        render::RenderGraph graph;
        graph.setName("TextureExtentConstraintRelayConflict");
        if (graph.addNode(
                "TestTextureExtentProducerPass",
                "Producer",
                producerProperties) == nullptr ||
            graph.addNode("TestTextureExtentRelayPass", "Relay", relayProperties) == nullptr ||
            !graph.addEdge("Producer.color", "Relay.input") ||
            !graph.markOutput("Relay.color")) {
            return RHITestResult::fail("failed to construct conflicting relay extent graph");
        }

        render::RenderGraphExecutor executor;
        std::string log;
        const render::Result<> result = executor.compile(context.device, graph, 320, 180, log);
        if (result ||
            !render::hasError(result, render::Error::InvalidArgument) ||
            executor.compiled()) {
            return RHITestResult::fail(
                "RenderGraph compile accepted an implicit relay input that conflicts with its output: " +
                log);
        }

        return RHITestResult::pass(
            "rejected explicit 80x45 producer feeding implicit input of a 320x180 relay");
    }
};

class RenderGraphShaderReloadTransactionTest : public RHITest {
public:
    RenderGraphShaderReloadTransactionTest()
    {
        type = RHITestType::Resource;
        name = "render_graph_shader_reload_transaction";
    }

    RHITestResult run(RHITestContext& context) override
    {
        registerTestPass();

        TestShaderReloadState& state = testShaderReloadState();
        state = {};
        struct StateGuard {
            TestShaderReloadState& state;

            ~StateGuard()
            {
                state.failCompile = false;
                state.changeReflection = false;
            }
        } stateGuard{state};
        const auto wasDestroyed = [&state](uint32_t instanceId) {
            return std::find(
                       state.destroyedInstanceIds.begin(),
                       state.destroyedInstanceIds.end(),
                       instanceId) != state.destroyedInstanceIds.end();
        };

        render::RenderGraph graph;
        graph.setName("ShaderReloadTransaction");
        graph.addNode("TestShaderReloadPass", "Reload");
        if (!graph.markOutput("Reload.color")) {
            return RHITestResult::fail("failed to mark shader reload test output");
        }

        render::RenderGraphExecutor executor;
        std::string log;
        render::Result<> result = executor.compile(context.device, graph, 32, 24, log);
        if (!result || !executor.compiled()) {
            return RHITestResult::fail(
                std::string("initial shader reload graph compile returned ") +
                toString(result) + ": " + log);
        }
        const render::RenderGraphResource* output = executor.outputResource("Reload.color");
        if (output == nullptr || output->desc.width != 32 || output->desc.height != 24) {
            return RHITestResult::fail("initial shader reload output resource is invalid");
        }
        const uint32_t initialInstanceId = state.lastSuccessfulCompileInstanceId;
        if (initialInstanceId == 0) {
            return RHITestResult::fail("initial shader reload pass did not compile");
        }

        result = executor.reloadShaders(log);
        const uint32_t reloadedInstanceId = state.lastSuccessfulCompileInstanceId;
        if (!result || !executor.compiled() || reloadedInstanceId == initialInstanceId ||
            !wasDestroyed(initialInstanceId)) {
            return RHITestResult::fail(
                std::string("successful shader reload did not transactionally replace the pass: ") +
                toString(result) + ": " + log);
        }
        if (executor.outputResource("Reload.color") != output) {
            return RHITestResult::fail("successful shader reload replaced graph resources");
        }

        state.failCompile = true;
        const uint32_t compileCountBeforeFailure = state.compileCount;
        result = executor.reloadShaders(log);
        if (result || !render::hasError(result, render::Error::Failure) ||
            state.compileCount != compileCountBeforeFailure + 1 ||
            state.lastSuccessfulCompileInstanceId != reloadedInstanceId) {
            return RHITestResult::fail(
                "failed shader reload did not preserve the last successful pass state: " + log);
        }
        if (!executor.compiled() || executor.outputResource("Reload.color") != output ||
            wasDestroyed(reloadedInstanceId)) {
            return RHITestResult::fail(
                "failed shader reload invalidated the compiled graph or its output resource");
        }

        state.failCompile = false;
        state.changeReflection = true;
        const uint32_t compileCountBeforeContractChange = state.compileCount;
        result = executor.reloadShaders(log);
        if (result || !render::hasError(result, render::Error::InvalidArgument) ||
            state.compileCount != compileCountBeforeContractChange ||
            log.find("contract changed") == std::string::npos) {
            return RHITestResult::fail(
                "shader reload did not reject a changed render-graph reflection contract: " + log);
        }
        if (!executor.compiled() || executor.outputResource("Reload.color") != output ||
            state.lastSuccessfulCompileInstanceId != reloadedInstanceId ||
            wasDestroyed(reloadedInstanceId)) {
            return RHITestResult::fail(
                "reflection rejection invalidated the last successful shader pass");
        }

        return RHITestResult::pass(
            "validated successful replacement and last-good preservation across shader reload failures");
    }
};

class RenderGraphCopyColorWorkflowTest : public RHITest {
public:
    RenderGraphCopyColorWorkflowTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_copy_color_workflow";
    }

    RHITestResult run(RHITestContext&) override
    {
        render::RenderGraphPreviewRenderer preview;
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false);
        if (!result) {
            return RHITestResult::skip(std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        render::RenderGraph graph;
        graph.setName("CopyColorWorkflow");
        graph.addNode("TriangleRasterPass", "Triangle");
        graph.addNode("CopyColorPass", "Copy");
        graph.addEdge("Triangle.color", "Copy.source");
        graph.markOutput("Copy.color");

        result = preview.render(graph, 128, 96);
        if (!result) {
            return RHITestResult::fail(std::string("RenderGraphPreviewRenderer::render returned ") + toString(result));
        }
        if (countBrightPixels(preview.pixels()) < 128) {
            return RHITestResult::fail("copy color graph produced too few bright pixels");
        }

        graph.markDirty();
        result = preview.render(graph, 80, 80);
        if (!result) {
            return RHITestResult::fail(std::string("RenderGraphPreviewRenderer::render resize returned ") + toString(result));
        }
        if (preview.width() != 80 || preview.height() != 80) {
            return RHITestResult::fail("copy color graph resize did not update output dimensions");
        }
        if (countBrightPixels(preview.pixels()) < 80) {
            return RHITestResult::fail("resized copy color graph produced too few bright pixels");
        }

        return RHITestResult::pass();
    }
};

class RenderGraphBindlessTextureWorkflowTest : public RHITest {
public:
    RenderGraphBindlessTextureWorkflowTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_bindless_texture_workflow";
    }

    RHITestResult run(RHITestContext& context) override
    {
        registerTestPass();

        constexpr uint32_t kWidth = 16;
        constexpr uint32_t kHeight = 16;
        constexpr uint64_t kReadbackByteSize = static_cast<uint64_t>(kWidth) * kHeight * 4ull;

        bench::TestDevice device;
        render::Result<> result = bench::createTestDevice(context, render::DeviceDesc{
                .applicationName = "Metallic RenderGraph Bindless Texture Test",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
            }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(std::string("createDevice returned ") + toString(result));
            }
            return RHITestResult::fail(std::string("createDevice returned ") + toString(result));
        }

        render::Queue* graphicsQueue = device->getQueue(render::QueueType::Graphics);
        if (graphicsQueue == nullptr) {
            return RHITestResult::fail("bindless test device has no graphics queue");
        }

        render::RenderGraphProperties sourceProperties = render::RenderGraphProperties::object();
        sourceProperties["color"] = {0.25f, 0.50f, 0.75f, 1.0f};

        render::RenderGraph graph;
        graph.setName("BindlessTextureWorkflow");
        graph.addNode("ClearColorPass", "Source", sourceProperties);
        graph.addNode("TestBindlessSamplePass", "Sample");
        graph.addEdge("Source.color", "Sample.source");
        graph.markOutput("Sample.color");

        render::RenderGraphExecutor executor;
        std::string log;
        result = executor.compile(*device, graph, kWidth, kHeight, log);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(log);
            }
            return RHITestResult::fail(std::string("RenderGraphExecutor::compile returned ") + toString(result) + ": " + log);
        }

        std::unique_ptr<render::CommandPool> commandPool;
        result = device->createCommandPool(*graphicsQueue).transform([&](auto rhiValue) { commandPool = std::move(rhiValue); });
        if (!result || commandPool == nullptr) {
            return RHITestResult::fail(std::string("createCommandPool returned ") + toString(result));
        }

        std::unique_ptr<render::CommandBuffer> commandBuffer;
        result = commandPool->createCommandBuffer().transform([&](auto rhiValue) { commandBuffer = std::move(rhiValue); });
        if (!result || commandBuffer == nullptr) {
            return RHITestResult::fail(std::string("createCommandBuffer returned ") + toString(result));
        }

        std::unique_ptr<render::Buffer> readbackBuffer;
        result = device->createBuffer(render::BufferDesc{
                .size = kReadbackByteSize,
                .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback,
            }).transform([&](auto rhiValue) { readbackBuffer = std::move(rhiValue); });
        if (!result || readbackBuffer == nullptr) {
            return RHITestResult::fail(std::string("createBuffer(readback) returned ") + toString(result));
        }

        render::RenderFrameContext frame;
        render::QueueSubmissionTracker submissions;
        result = submissions.initialize(*device, *graphicsQueue);
        if (!result) {
            return RHITestResult::fail(std::string("QueueSubmissionTracker::initialize returned ") + toString(result));
        }
        result = frame.begin(0);
        if (!result) {
            return RHITestResult::fail(std::string("RenderFrameContext::begin returned ") + toString(result));
        }
        result = commandBuffer->begin(frame.submissionContext());
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::begin returned ") + toString(result));
        }

        result = executor.execute(*commandBuffer);
        if (!result) {
            return RHITestResult::fail(std::string("RenderGraphExecutor::execute returned ") + toString(result));
        }

        render::RenderGraphResource* output = executor.outputResource("Sample.color");
        if (output == nullptr || output->texture == nullptr) {
            return RHITestResult::fail("bindless graph output resource is missing");
        }

        result = executor.transitionOutput(*commandBuffer, "Sample.color", render::ResourceState::TransferSource);
        if (!result) {
            return RHITestResult::fail(std::string("transitionOutput returned ") + toString(result));
        }
        if (auto commandResult = (readbackBuffer.get())->slice().and_then([&](const auto& bufferSlice) { return commandBuffer->copyTextureToBuffer(render::BufferTextureRegion{
            .texture = output->texture,
            .buffer = bufferSlice,
            .width = kWidth,
            .height = kHeight,
            .depth = 1,
            .mipLevel = 0,
            .baseLayer = 0,
        }); }); !commandResult) { return RHITestResult::fail(render::resultToString(commandResult)); }

        result = commandBuffer->end();
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::end returned ") + toString(result));
        }

        render::CommandBuffer* commandBuffers[] = {commandBuffer.get()};
        render::RecordedBatch batch;
        result = batch.seal(frame, commandBuffers);
        if (!result) {
            return RHITestResult::fail(std::string("RecordedBatch::seal returned ") + toString(result));
        }
        render::SubmissionReceipt receipt;
        result = submissions.submitBatch(batch, {}, frame).transform([&](auto value) { receipt = std::move(value); });
        if (!result || !receipt.accepted()) {
            return RHITestResult::fail(std::string("QueueSubmissionTracker::submitBatch returned ") + toString(result));
        }
        result = frame.finishSubmission();
        if (!result) {
            return RHITestResult::fail(std::string("RenderFrameContext::finishSubmission returned ") + toString(result));
        }
        result = frame.wait(5'000'000'000ull);
        if (!result) {
            return RHITestResult::fail(std::string("RenderFrameContext::wait returned ") + toString(result));
        }

        if (device->capabilities().timestampQueries) {
            std::vector<render::RenderGraphExecutionStats> completedGpuStats;
            result = executor.collectCompletedGpuExecutionStats().transform([&](auto value) { completedGpuStats = std::move(value); });
            if (!result) {
                return RHITestResult::fail(
                    std::string("collectCompletedGpuExecutionStats returned ") + toString(result));
            }
            if (completedGpuStats.size() != 1 ||
                !completedGpuStats[0].gpuTimingAvailable ||
                completedGpuStats[0].nodes.size() != 2 ||
                !std::all_of(
                    completedGpuStats[0].nodes.begin(),
                    completedGpuStats[0].nodes.end(),
                    [](const render::RenderGraphNodeExecutionStat& stat) {
                        return stat.gpuTimingAvailable;
                    })) {
                return RHITestResult::fail("RenderGraph pass GPU timestamps were incomplete");
            }
        }

        readbackBuffer->invalidate();
        void* mapped = readbackBuffer->map();
        if (mapped == nullptr) {
            return RHITestResult::fail("readback buffer did not map");
        }

        std::vector<uint8_t> pixels(static_cast<size_t>(kReadbackByteSize));
        std::memcpy(pixels.data(), mapped, pixels.size());
        readbackBuffer->unmap();

        uint32_t matchedPixelCount = 0;
        for (uint32_t index = 0; index < kWidth * kHeight; ++index) {
            const uint8_t r = pixels[index * 4 + 0];
            const uint8_t g = pixels[index * 4 + 1];
            const uint8_t b = pixels[index * 4 + 2];
            const uint8_t a = pixels[index * 4 + 3];
            if (r >= 48 && r <= 80 && g >= 112 && g <= 144 && b >= 176 && b <= 208 && a >= 240) {
                ++matchedPixelCount;
            }
        }

        if (matchedPixelCount < (kWidth * kHeight) / 2) {
            return RHITestResult::fail(
                std::string("bindless graph sampled too few source pixels: ") +
                std::to_string(matchedPixelCount));
        }

        std::string outputMessage;
        const std::filesystem::path outputPath = context.outputDirectory / "render_graph_bindless_texture_workflow.png";
        if (!saveRgba8Png(outputPath, pixels.data(), kWidth, kHeight, outputMessage)) {
            return RHITestResult::fail(outputMessage);
        }

        (void)device->waitIdle();
        return RHITestResult::pass(std::string("wrote ") + outputPath.string());
    }
};

class RenderGraphBufferWorkflowTest : public RHITest {
public:
    RenderGraphBufferWorkflowTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_buffer_workflow";
    }

    RHITestResult run(RHITestContext& context) override
    {
        constexpr uint64_t kByteSize = 16;
        constexpr std::array<uint32_t, 4> kExpectedWords = {
            0x11223344u,
            0xAABBCCDDu,
            0xDEADBEEFu,
            0xCAFEBABEu,
        };

        bench::TestDevice device;
        render::Result<> result = bench::createTestDevice(context, render::DeviceDesc{
                .applicationName = "Metallic RenderGraph Buffer Workflow Test",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
            }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(std::string("createDevice returned ") + toString(result));
            }
            return RHITestResult::fail(std::string("createDevice returned ") + toString(result));
        }
        if (!device->capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("DeviceCapabilities::bindlessDescriptorHeap is false");
        }

        render::Queue* computeQueue = device->getQueue(render::QueueType::Compute);
        if (computeQueue == nullptr) {
            return RHITestResult::skip("buffer workflow device has no compute queue");
        }

        render::RenderGraph graph;
        graph.setName("BufferWorkflow");
        graph.addNode("RenderGraphBufferWritePass", "Write");
        graph.addNode("RenderGraphBufferCopyPass", "Copy");
        graph.addEdge("Write.data", "Copy.source");
        graph.markOutput("Copy.data");

        render::RenderGraphExecutor executor;
        std::string log;
        result = executor.compile(*device, graph, 1, 1, log);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(log);
            }
            return RHITestResult::fail(std::string("RenderGraphExecutor::compile returned ") + toString(result) + ": " + log);
        }

        result = executor.execute(render::RenderGraphSubmitDesc{
            .computeQueue = computeQueue,
        });
        if (!result) {
            return RHITestResult::fail(std::string("RenderGraphExecutor::execute returned ") + toString(result));
        }

        result = executor.waitForSubmittedWork(5'000'000'000ull);
        if (!result) {
            return RHITestResult::fail(std::string("RenderGraphExecutor::waitForSubmittedWork returned ") + toString(result));
        }

        render::RenderGraphResource* output = executor.outputResource("Copy.data");
        if (output == nullptr ||
            output->type != render::RenderGraphResourceType::Buffer ||
            output->buffer == nullptr ||
            output->bufferDesc.memoryLocation != render::MemoryLocation::HostReadback ||
            output->bufferDesc.size != kByteSize) {
            return RHITestResult::fail("buffer graph output resource is invalid");
        }

        output->buffer->invalidate();
        void* mapped = output->buffer->map();
        if (mapped == nullptr) {
            return RHITestResult::fail("buffer graph output did not map");
        }

        std::array<uint32_t, 4> actualWords{};
        std::memcpy(actualWords.data(), mapped, actualWords.size() * sizeof(uint32_t));
        output->buffer->unmap();

        if (actualWords != kExpectedWords) {
            return RHITestResult::fail("buffer graph output bytes did not match expected pattern");
        }

        (void)device->waitIdle();
        return RHITestResult::pass();
    }
};

class MultiQueueTimedComputePass final : public render::ComputePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }
    render::CPURecordingPolicy cpuRecordingPolicy() const override { return render::CPURecordingPolicy::ParallelJoined; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext& context) const override
    {
        return inner_->reflect(context);
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        return inner_->compile(context, log);
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        auto scope = context.profileScope("Compute buffer write");
        return inner_->execute(context);
    }

private:
    std::unique_ptr<render::RenderGraphPass> inner_ = render::createRenderGraphPass("RenderGraphBufferWritePass");
};

class MultiQueueTimedCopyPass final : public render::RenderGraphPass {
public:
    render::RenderGraphPassKind kind() const override { return render::RenderGraphPassKind::Unsafe; }
    render::QueueType queueType() const override { return render::QueueType::Copy; }
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }
    render::CPURecordingPolicy cpuRecordingPolicy() const override { return render::CPURecordingPolicy::ParallelJoined; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addBufferInput("source", "Compute-written buffer")
            .buffer(16)
            .transferRead();
        reflection.addBufferOutput("data", "Copy-queue readback buffer")
            .buffer(16)
            .transferWrite()
            .transient(render::RenderGraphInitialization::FullOverwrite);
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        auto scope = context.profileScope("Copy buffer readback");
        const render::BufferHandle source = context.inputBuffer("source");
        const render::BufferHandle destination = context.outputBuffer("data");
        if (!source.valid() || !destination.valid()) {
            return render::makeError(render::Error::InvalidArgument);
        }
        auto srcSlice = source.buffer()->slice({0, 16});
        if (!srcSlice) { return render::makeError(srcSlice.error()); }
        auto dstSlice = destination.buffer()->slice({0, 16});
        if (!dstSlice) { return render::makeError(dstSlice.error()); }
        return context.commandBuffer().copyBuffer(*srcSlice, *dstSlice);
    }
};

class RenderGraphMultiQueueSubmitTest : public RHITest {
public:
    RenderGraphMultiQueueSubmitTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_multi_queue_submit";
    }

    RHITestResult run(RHITestContext& context) override
    {
        constexpr uint64_t kByteSize = 16;
        constexpr std::array<uint32_t, 4> kExpectedWords = {
            0x11223344u,
            0xAABBCCDDu,
            0xDEADBEEFu,
            0xCAFEBABEu,
        };

        static const bool registeredCompute = render::registerRenderGraphPassType(
            "MultiQueueTimedComputePass",
            "Timed async compute write pass",
            [] { return std::make_unique<MultiQueueTimedComputePass>(); });
        static const bool registeredCopy = render::registerRenderGraphPassType(
            "MultiQueueTimedCopyPass",
            "Timed copy pass",
            [] { return std::make_unique<MultiQueueTimedCopyPass>(); });
        (void)registeredCompute;
        (void)registeredCopy;

        bench::TestDevice device;
        render::Result<> result = bench::createTestDevice(context, render::DeviceDesc{
                .applicationName = "Metallic RenderGraph Multi Queue Submit Test",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
                .enableAsyncCompute = true,
            }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(std::string("createDevice returned ") + toString(result));
            }
            return RHITestResult::fail(std::string("createDevice returned ") + toString(result));
        }
        if (!device->capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("DeviceCapabilities::bindlessDescriptorHeap is false");
        }

        render::Queue* graphicsQueue = device->getQueue(render::QueueType::Graphics);
        render::Queue* computeQueue = device->getQueue(render::QueueType::Compute);
        render::Queue* copyQueue = device->getQueue(render::QueueType::Copy);
        if (graphicsQueue == nullptr) {
            return RHITestResult::fail("multi queue submit device has no graphics queue");
        }
        if (computeQueue == nullptr) {
            return RHITestResult::skip("multi queue submit device has no compute queue");
        }

        render::RenderGraph graph;
        graph.setName("MultiQueueSubmit");
        graph.addNode("TriangleRasterPass", "Triangle");
        graph.addNode("MultiQueueTimedComputePass", "Write");
        graph.addNode("MultiQueueTimedCopyPass", "Copy");
        graph.addEdge("Write.data", "Copy.source");
        graph.markOutput("Triangle.color");
        graph.markOutput("Copy.data");

        render::RenderGraphExecutor executor;
        std::string log;
        result = executor.compile(*device, graph, 64, 64, log);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(log);
            }
            return RHITestResult::fail(std::string("RenderGraphExecutor::compile returned ") + toString(result) + ": " + log);
        }

        result = executor.execute(render::RenderGraphSubmitDesc{
            .graphicsQueue = graphicsQueue,
            .computeQueue = computeQueue,
            .copyQueue = copyQueue,
        });
        if (!result) {
            return RHITestResult::fail(std::string("RenderGraphExecutor::execute(RenderGraphSubmitDesc) returned ") + toString(result));
        }

        result = executor.waitForSubmittedWork(5'000'000'000ull);
        if (!result) {
            return RHITestResult::fail(std::string("RenderGraphExecutor::waitForSubmittedWork returned ") + toString(result));
        }

        render::RenderGraphResource* output = executor.outputResource("Copy.data");
        if (output == nullptr ||
            output->type != render::RenderGraphResourceType::Buffer ||
            output->buffer == nullptr ||
            output->bufferDesc.memoryLocation != render::MemoryLocation::HostReadback ||
            output->bufferDesc.size != kByteSize) {
            return RHITestResult::fail("multi queue buffer output resource is invalid");
        }

        output->buffer->invalidate();
        void* mapped = output->buffer->map();
        if (mapped == nullptr) {
            return RHITestResult::fail("multi queue buffer graph output did not map");
        }

        std::array<uint32_t, 4> actualWords{};
        std::memcpy(actualWords.data(), mapped, actualWords.size() * sizeof(uint32_t));
        output->buffer->unmap();

        if (actualWords != kExpectedWords) {
            return RHITestResult::fail("multi queue buffer graph output bytes did not match expected pattern");
        }

        if (device->capabilities().timestampQueries && graphicsQueue->timestampValidBits() > 0) {
            std::vector<render::RenderGraphExecutionStats> completed;
            result = executor.collectCompletedGpuExecutionStats()
                .transform([&](auto value) { completed = std::move(value); });
            if (!result) {
                return RHITestResult::fail(std::string("collectCompletedGpuExecutionStats returned ") + toString(result));
            }
            if (completed.size() != 1u) {
                return RHITestResult::fail("expected 1 completed GPU execution stats sample, got " + std::to_string(completed.size()));
            }
            const auto& stats = completed.front();
            if (stats.profilingOverflow || !stats.gpuTimingAvailable || !(stats.gpuMilliseconds > 0.0)) {
                return RHITestResult::fail("frame GPU timing unavailable, non-positive, or overflowed");
            }
            const auto queueIndexFor = [](render::QueueType type) -> uint32_t {
                return type == render::QueueType::Compute ? 1u : type == render::QueueType::Copy ? 2u : 0u;
            };
            const auto queueSupportsTimestamps = [&](render::QueueType type) -> bool {
                render::Queue* selected = type == render::QueueType::Compute
                    ? (computeQueue ? computeQueue : graphicsQueue)
                    : type == render::QueueType::Copy
                        ? (copyQueue ? copyQueue : graphicsQueue)
                        : graphicsQueue;
                return selected != nullptr && selected->timestampValidBits() > 0;
            };
            std::array<uint32_t, 3> expectedIntervals{1u, 0u, 0u}; // Graphics frame interval.
            bool sawComputeNode = false;
            bool sawCopyNode = false;
            for (const auto& node : stats.nodes) {
                const uint32_t q = queueIndexFor(node.queue);
                const bool supports = queueSupportsTimestamps(node.queue);
                if (node.name == "Write") { sawComputeNode = true; }
                if (node.name == "Copy") { sawCopyNode = true; }
                if (supports) {
                    if (!node.gpuTimingAvailable || !(node.gpuMilliseconds > 0.0)) {
                        return RHITestResult::fail("node '" + node.name + "' missing positive GPU timing");
                    }
                    ++expectedIntervals[q];
                    for (const auto& section : node.sections) {
                        if (section.cpuOnly) {
                            if (section.gpuTimingAvailable) {
                                return RHITestResult::fail("CPU-only section unexpectedly reported GPU timing: " + section.name);
                            }
                        } else {
                            if (!section.gpuTimingAvailable || !(section.gpuMilliseconds >= 0.0)) {
                                return RHITestResult::fail("section '" + section.name + "' missing GPU timing");
                            }
                            ++expectedIntervals[q];
                        }
                    }
                }
            }
            if (!sawComputeNode || !sawCopyNode) {
                return RHITestResult::fail("completed GPU timing stats missing Write or Copy node");
            }
            if (stats.gpuTimingIntervalsUsed != expectedIntervals) {
                return RHITestResult::fail(
                    "GPU timing interval count mismatch: actual=[" +
                    std::to_string(stats.gpuTimingIntervalsUsed[0]) + "," +
                    std::to_string(stats.gpuTimingIntervalsUsed[1]) + "," +
                    std::to_string(stats.gpuTimingIntervalsUsed[2]) + "] expected=[" +
                    std::to_string(expectedIntervals[0]) + "," +
                    std::to_string(expectedIntervals[1]) + "," +
                    std::to_string(expectedIntervals[2]) + "]");
            }
        }

        (void)device->waitIdle();
        return RHITestResult::pass();
    }
};

class RenderGraphMultiQueueSubmitTimingOverflowRecoveryTest final : public RHITest {
public:
    RenderGraphMultiQueueSubmitTimingOverflowRecoveryTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_multi_queue_submit_timing_overflow_recovery";
    }

    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        render::Result<> result = bench::createTestDevice(context, render::DeviceDesc{
                .applicationName = "Metallic RenderGraph Timing Overflow Recovery Test",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
                .enableAsyncCompute = true,
            }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(std::string("createDevice returned ") + toString(result));
            }
            return RHITestResult::fail(std::string("createDevice returned ") + toString(result));
        }
        render::Queue* graphicsQueue = device->getQueue(render::QueueType::Graphics);
        if (!graphicsQueue || !device->capabilities().timestampQueries || graphicsQueue->timestampValidBits() == 0) {
            return RHITestResult::skip("Graphics timestamp queries are unsupported on this device");
        }

        render::RenderGraph graph;
        graph.setName("TimingOverflowRecovery");
        graph.addNode("ClearColorPass", "Clear", {{"color", {0.2f, 0.4f, 0.6f, 1.0f}}});
        graph.markOutput("Clear.color");

        render::RenderGraphExecutor executor;
        std::string log;
        result = executor.compile(*device, graph, 32, 32, log);
        if (!result) {
            return RHITestResult::fail("compile failed: " + log);
        }

        render::QueueSubmissionTracker tracker;
        result = tracker.initialize(*device, *graphicsQueue);
        if (!result) { return RHITestResult::fail("QueueSubmissionTracker::initialize failed"); }

        std::unique_ptr<render::CommandPool> pool;
        result = device->createCommandPool(*graphicsQueue)
            .transform([&](auto value) { pool = std::move(value); });
        if (!result) { return RHITestResult::fail("createCommandPool failed"); }

        // Record 4 back-to-back graph executions within one frame submission to
        // deterministically occupy all 3 GPU timing slots and trigger overflow on the 4th.
        render::RenderFrameContext frame(0);
        result = frame.begin(0);
        if (!result) { return RHITestResult::fail("frame.begin failed"); }

        std::array<std::unique_ptr<render::CommandBuffer>, 4> cmds;
        std::array<render::CommandBuffer*, 4> rawCmds{};
        for (uint32_t i = 0; i < 4u; ++i) {
            result = pool->createCommandBuffer().transform([&](auto value) { cmds[i] = std::move(value); });
            if (!result) { return RHITestResult::fail("createCommandBuffer failed"); }
            result = cmds[i]->begin(frame.submissionContext());
            if (!result) { return RHITestResult::fail("cmd.begin failed"); }
            result = executor.execute(*cmds[i]);
            if (!result) { return RHITestResult::fail("executor.execute failed at execution " + std::to_string(i)); }
            const bool overflowed = executor.executionStats().profilingOverflow;
            if (i < 3u && overflowed) {
                return RHITestResult::fail("unexpected profilingOverflow before all 3 timing slots were exhausted");
            }
            if (i == 3u && !overflowed) {
                return RHITestResult::fail("4th concurrent execution did not report profilingOverflow when all 3 GPU timing slots were busy");
            }
            result = cmds[i]->end();
            if (!result) { return RHITestResult::fail("cmd.end failed"); }
            rawCmds[i] = cmds[i].get();
        }

        result = tracker.submit(render::QueueSubmitDesc{.commandBuffers = rawCmds}, frame);
        if (!result) { return RHITestResult::fail("tracker.submit failed"); }
        result = frame.wait(5'000'000'000ull);
        if (!result) { return RHITestResult::fail("frame.wait failed"); }

        std::vector<render::RenderGraphExecutionStats> completed;
        result = executor.collectCompletedGpuExecutionStats()
            .transform([&](auto value) { completed = std::move(value); });
        if (!result) { return RHITestResult::fail("collectCompletedGpuExecutionStats failed after submit"); }
        if (completed.size() != 3u) {
            return RHITestResult::fail("expected 3 resolved timing samples from the 3 busy slots, got " + std::to_string(completed.size()));
        }
        for (const auto& stats : completed) {
            if (!stats.gpuTimingAvailable || !(stats.gpuMilliseconds > 0.0) || stats.profilingOverflow) {
                return RHITestResult::fail("resolved timing slot sample invalid after completion");
            }
        }

        // Recovery: once slots retire, a subsequent self-submitted execution must time cleanly without overflow.
        result = executor.execute(render::RenderGraphSubmitDesc{
            .graphicsQueue = graphicsQueue,
            .computeQueue = device->getQueue(render::QueueType::Compute),
        });
        if (!result) { return RHITestResult::fail("recovery execute failed"); }
        result = executor.waitForSubmittedWork(5'000'000'000ull);
        if (!result) { return RHITestResult::fail("recovery waitForSubmittedWork failed"); }
        if (executor.executionStats().profilingOverflow) {
            return RHITestResult::fail("profilingOverflow persisted after timing slots retired");
        }
        completed.clear();
        result = executor.collectCompletedGpuExecutionStats()
            .transform([&](auto value) { completed = std::move(value); });
        if (!result || completed.size() != 1u ||
            !completed.front().gpuTimingAvailable || !(completed.front().gpuMilliseconds > 0.0)) {
            return RHITestResult::fail("GPU timing did not recover after timing slot exhaustion");
        }

        (void)device->waitIdle();
        return RHITestResult::pass("GPU timing slot exhaustion reported profilingOverflow and recovered cleanly after retirement");
    }
};

class RenderGraphTextureFeedbackEpilogueTest final : public RHITest {
public:
    RenderGraphTextureFeedbackEpilogueTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_texture_feedback_epilogue";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires --rhi-bindless, --rhi-realtime or --rhi-streamline");
        }
        registerTestPass();
        const auto directory = std::filesystem::absolute(context.outputDirectory / "graph-texture-feedback");
        std::filesystem::create_directories(directory);
        // An uncompressed BC4 mip chain keeps this fixture independent of asset
        // caches. Its coarse tail starts at mip 2; only the later pass asks for 0.
        constexpr uint32_t kMipCount = 7;
        constexpr uint32_t kDfdOffset = 80 + kMipCount * 24;
        const std::array<uint8_t, 12> magic{0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a};
        std::vector<uint8_t> texture(kDfdOffset + 28);
        std::copy(magic.begin(), magic.end(), texture.begin());
        const auto put = [&]<typename T>(size_t offset, T value) {
            std::memcpy(texture.data() + offset, &value, sizeof(value));
        };
        put(12, 139u); put(16, 1u); put(20, 64u); put(24, 64u);
        put(36, 1u); put(40, kMipCount); put(48, kDfdOffset); put(52, 28u); put(kDfdOffset, 28u);
        for (uint32_t mip = 0; mip < kMipCount; ++mip) {
            const uint32_t dimension = std::max(64u >> mip, 1u);
            const uint64_t bytes = uint64_t((dimension + 3) / 4) * ((dimension + 3) / 4) * 8;
            const size_t offset = texture.size();
            put(80 + mip * 24, uint64_t(offset));
            put(88 + mip * 24, bytes); put(96 + mip * 24, bytes);
            texture.resize(offset + bytes);
            for (size_t block = offset; block < texture.size(); block += 8) {
                texture[block] = texture[block + 1] = 77;
            }
        }
        {
            std::ofstream output(directory / "texture.ktx2", std::ios::binary);
            output.write(reinterpret_cast<const char*>(texture.data()), texture.size());
        }
        const auto scenePath = directory / "Scene.gltf";
        {
            const float positions[]{0, 0, 0, 1, 0, 0, 0, 1, 0};
            std::ofstream output(directory / "unused.bin", std::ios::binary);
            output.write(reinterpret_cast<const char*>(positions), sizeof(positions));
        }
        {
            std::ofstream output(scenePath);
            output << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
                "buffers":[{"uri":"unused.bin","byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],
                "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
                "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
                "images":[{"uri":"texture.ktx2"}],"textures":[{"source":0}],
                "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}]})";
        }

        for (bool externalCommands : {false, true}) {
            testTextureFeedbackState() = {};
            RenderGraph graph;
            const RenderGraphProperties properties{{"path", scenePath.generic_string()},
                {"materialTextureMaxDimension", 16},
                {"materialTextureRefineDimension", 64}, {"materialTextureBudgetMiB", 8}, {"wantedMip", 2}};
            graph.addNode("TestTextureFeedbackPass", "Coarse", properties);
            auto fineProperties = properties;
            fineProperties["after"] = true;
            fineProperties["wantedMip"] = 0;
            graph.addNode("TestTextureFeedbackPass", "Fine", fineProperties);
            if (!graph.addEdge("Coarse.token", "Fine.previous") || !graph.markOutput("Fine.token")) {
                return RHITestResult::fail("Could not construct shared-feedback graph");
            }
            RenderGraphExecutor executor;
            std::string log;
            auto result = executor.compile(context.device, graph, 16, 16, log);
            if (!result) { return RHITestResult::fail("Texture feedback graph compile: " + log); }
            if (executor.subsystemHost()->get<GPUSceneSubsystem>() != nullptr) {
                return RHITestResult::fail("Feedback regression must exercise a streamer-only graph");
            }
            QueueSubmissionTracker submissions;
            RenderFrameContext frame;
            std::unique_ptr<CommandPool> pool;
            std::unique_ptr<CommandBuffer> commands;
            if (externalCommands) {
                result = submissions.initialize(context.device, context.graphicsQueue);
                if (result) { result = context.device.createCommandPool(context.graphicsQueue).transform([&](auto value) { pool = std::move(value); }); }
                if (result) { result = pool->createCommandBuffer().transform([&](auto value) { commands = std::move(value); }); }
                if (!result) { return RHITestResult::fail("Texture feedback command resources: " + std::string(resultToString(result))); }
            }
            struct Drain {
                Queue& queue;
                RenderFrameContext& frame;
                ~Drain() { frame.cancel(); (void)queue.waitIdle(); }
            } drain{context.graphicsQueue, frame};
            std::shared_ptr<ScenePathTraceResources> resources;
            bool refined = false;
            for (uint32_t iteration = 0; iteration < 300 && !refined; ++iteration) {
                if (externalCommands) {
                    result = frame.wait(5'000'000'000ull);
                    if (result) { result = pool->reset(); }
                    if (result) { result = frame.begin(iteration + 1); }
                    if (result) { result = commands->begin(frame.submissionContext()); }
                    if (result) { result = executor.execute(*commands); }
                    if (result) { result = commands->end(); }
                    CommandBuffer* list[]{commands.get()};
                    if (result) { result = submissions.submit({.commandBuffers = {list, 1}}, frame); }
                    if (result) { result = frame.wait(5'000'000'000ull); }
                } else {
                    result = executor.execute(RenderGraphSubmitDesc{.graphicsQueue = &context.graphicsQueue});
                    if (result) { result = executor.waitForSubmittedWork(5'000'000'000ull); }
                }
                if (!result) { return RHITestResult::fail("Texture feedback graph execute: " + std::string(resultToString(result))); }
                resources = testTextureFeedbackState().resources.lock();
                if (!resources || !testTextureFeedbackState().sharedFeedback || resources->materialTextureFirstMips().size() != 1) {
                    return RHITestResult::fail("Consumers did not share one streamed texture feedback generation");
                }
                if (iteration == 0 && resources->materialTextureFirstMips()[0] != 2) {
                    return RHITestResult::fail("Texture fixture did not start at its coarse tail");
                }
                refined = resources->materialTextureFirstMips()[0] == 0;
                if (!refined) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
            }
            // Streaming publishes one mip at a time, so mip 2 -> 0 requires
            // two accepted physical tail replacements.
            if (!refined || resources->textureStats().feedbackFrames == 0 || resources->textureStats().upgrades != 2) {
                return RHITestResult::fail(std::string(externalCommands ? "External-command" : "Graph-submitted") +
                    " epilogue did not consume the later pass's fine-mip demand: mip=" +
                    std::to_string(resources->materialTextureFirstMips()[0]) + " feedbackFrames=" +
                    std::to_string(resources->textureStats().feedbackFrames) + " upgrades=" +
                    std::to_string(resources->textureStats().upgrades));
            }
        }
        testTextureFeedbackState() = {};
        return RHITestResult::pass("Streamer-only graph joins shared Device feedback consumers and asynchronously refines through both executor entry points");
    }
};

class RenderGraphImageSamplePassPreviewTest : public RHITest {
public:
    RenderGraphImageSamplePassPreviewTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_image_sample_pass_preview";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::RenderGraphPreviewRenderer preview;
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false);
        if (!result) {
            return RHITestResult::skip(std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        render::RenderGraph graph;
        graph.setName("ImageSamplePreview");
        graph.addNode("ImageSamplePass", "Image");
        graph.markOutput("Image.color");

        result = preview.render(graph, 160, 120);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(preview.lastLog());
            }
            return RHITestResult::fail(std::string("RenderGraphPreviewRenderer::render returned ") + toString(result) + ": " + preview.lastLog());
        }

        const uint32_t visiblePixelCount = countVisiblePixels(preview.pixels());
        if (visiblePixelCount < 160 * 120 / 2) {
            return RHITestResult::fail(
                std::string("image sample pass produced too few visible pixels: ") +
                std::to_string(visiblePixelCount));
        }

        std::string outputMessage;
        const std::filesystem::path outputPath = context.outputDirectory / "render_graph_image_sample_pass_preview.png";
        const auto* bytes = reinterpret_cast<const uint8_t*>(preview.pixels().data());
        if (!saveRgba8Png(outputPath, bytes, preview.width(), preview.height(), outputMessage)) {
            return RHITestResult::fail(outputMessage);
        }

        return RHITestResult::pass(std::string("wrote ") + outputPath.string());
    }
};

class RenderGraphMaterialShaderObjectPassSmokeTest : public RHITest {
public:
    RenderGraphMaterialShaderObjectPassSmokeTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_material_shader_object_pass_smoke";
    }

    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        render::Result<> result = bench::createTestDevice(context, render::DeviceDesc{
                .applicationName = "Metallic RenderGraph Shader Object Smoke Test",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
                .enableShaderObject = true,
            }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(std::string("createDevice returned ") + toString(result));
            }
            return RHITestResult::fail(std::string("createDevice returned ") + toString(result));
        }

        render::RenderGraph graph;
        graph.setName("MaterialShaderObjectSmoke");
        graph.addNode(
            "SceneMaterialShaderObjectPass",
            "MaterialScene",
            render::RenderGraphProperties{
                {"path", "Asset/StandfordBunny/scene.gltf"},
                {"debugAlternateShaders", true},
            });
        graph.markOutput("MaterialScene.color");

        render::RenderGraphExecutor executor;
        std::string log;
        result = executor.compile(*device, graph, 128, 96, log);
        const bool hasRequiredCapabilities =
            device->capabilities().shaderObject &&
            device->capabilities().bindlessDescriptorHeap;
        if (!hasRequiredCapabilities) {
            if (!render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::fail(
                    std::string("expected Unsupported without shader-object capabilities, got ") +
                    toString(result) +
                    ": " +
                    log);
            }
            return RHITestResult::pass("SceneMaterialShaderObjectPass reported Unsupported without required capabilities");
        }

        if (!result) {
            return RHITestResult::fail(
                std::string("RenderGraphExecutor::compile returned ") +
                toString(result) +
                ": " +
                log);
        }

        return RHITestResult::pass();
    }
};


METALLIC_REGISTER_RHI_TEST(RenderGraphSceneSwitchRetirementTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphResizeReusesCompiledPassesTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphPreviewActualOutputExtentTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphTextureExtentConstraintPropagationTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphTextureArrayLayerPropagationTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphTextureArrayLayerConstraintTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphTextureExtentConstraintConflictTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphTextureExtentConstraintMultihopPropagationTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphTextureExtentConstraintRelayConflictTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphShaderReloadTransactionTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphCopyColorWorkflowTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphBindlessTextureWorkflowTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphBufferWorkflowTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphMultiQueueSubmitTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphTextureFeedbackEpilogueTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphImageSamplePassPreviewTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphMaterialShaderObjectPassSmokeTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphMultiQueueSubmitTimingOverflowRecoveryTest);

} // namespace
} // namespace metallic::tests::rg_workflow_tests
