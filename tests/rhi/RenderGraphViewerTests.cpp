#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "TestResourceParameters.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "RHITest.h"
#include "harness/Fixtures.h"
#include "RenderGraphViewerTestUI.h"
#include "Editor/EditorRenderGraphViewer.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutionSnapshot.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "imgui.h"
#include "imgui_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <cfloat>

namespace metallic::tests {
namespace {

class RenderGraphViewerCanvasTest final : public RHITest {
public:
    RenderGraphViewerCanvasTest() { type = RHITestType::Command; name = "render_graph_viewer_canvas_navigation"; }
    RHITestResult run(RHITestContext& test) override
    {
        auto* previous = ImGui::GetCurrentContext();
        auto* context = ImGui::CreateContext();
        struct Cleanup {
            ImGuiContext* context;
            ImGuiContext* previous;
            ~Cleanup() { ImGui::DestroyContext(context); ImGui::SetCurrentContext(previous); }
        } cleanup{context, previous};
        try {
            const auto require = [](bool condition, const char* message) {
                if (!condition) { throw std::runtime_error(message); }
            };
            auto& io = ImGui::GetIO();
            io.IniFilename = nullptr; io.LogFilename = nullptr;
            io.DisplaySize = ImVec2(1400, 900); io.DeltaTime = 1.f / 60;
            unsigned char* atlas = nullptr; int atlasWidth = 0, atlasHeight = 0;
            io.Fonts->GetTexDataAsRGBA32(&atlas, &atlasWidth, &atlasHeight);
            io.Fonts->SetTexID(ImTextureID(1));
            auto snapshot = std::make_shared<render::RenderGraphExecutionSnapshot>();
            snapshot->graphName = "Canvas navigation";
            snapshot->graphGeneration = 1; snapshot->executionId = 1;
            snapshot->queues.push_back({.id = 0, .type = render::QueueType::Graphics});
            snapshot->passes.push_back({.id = 42, .name = "Canvas pass", .type = "Fixture", .actualQueueId = 0});
            snapshot->segments.push_back({.id = 7, .passId = 42, .queueId = 0, .recorded = true, .accepted = true});
            editor::RenderGraphExecutionViewer viewer;
            viewer.update(snapshot);
            viewer.setTab(editor::RenderGraphExecutionViewer::Tab::Queues);
            const auto draw = [&] {
                ImGui::NewFrame();
                ImGui::SetNextWindowPos(ImVec2(0, 0));
                ImGui::SetNextWindowSize(io.DisplaySize);
                ImGui::Begin("Canvas test", nullptr, ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoResize);
                viewer.draw();
                ImGui::End();
                ImGui::Render();
            };
            const auto canvas = [&]() -> ImGuiWindow* {
                for (auto* window : context->Windows) {
                    if (window->Active && std::string_view(window->Name).find("QueueTopology") != std::string_view::npos) {
                        return window;
                    }
                }
                throw std::runtime_error("Missing queue canvas");
            };
            const auto nodeBounds = [&] {
                ImRect result(ImVec2(FLT_MAX, FLT_MAX), ImVec2(-FLT_MAX, -FLT_MAX));
                for (const auto& vertex : canvas()->DrawList->VtxBuffer) {
                    if (vertex.col == IM_COL32(44, 48, 57, 255)) { result.Add(vertex.pos); }
                }
                require(result.Min.x < result.Max.x && result.Min.y < result.Max.y, "Missing canvas node geometry");
                return result;
            };
            const auto close = [](float a, float b) { return std::abs(a - b) < 1.0f; };
            const auto same = [&](const ImRect& a, const ImRect& b) {
                return close(a.Min.x, b.Min.x) && close(a.Min.y, b.Min.y) &&
                    close(a.Max.x, b.Max.x) && close(a.Max.y, b.Max.y);
            };
            const auto move = [&](ImVec2 point) { io.AddMousePosEvent(point.x, point.y); draw(); };
            const auto click = [&](ImVec2 point) {
                move(point);
                io.AddMouseButtonEvent(ImGuiMouseButton_Left, true); draw();
                io.AddMouseButtonEvent(ImGuiMouseButton_Left, false); draw();
            };
            const auto toolbarButton = [&](const char* label) {
                auto* host = canvas()->ParentWindow;
                const auto& style = ImGui::GetStyle();
                const float fitWidth = ImGui::CalcTextSize("Fit topology").x + 2 * style.FramePadding.x;
                const bool fit = std::string_view(label) == "Fit topology";
                const float width = ImGui::CalcTextSize(label).x + 2 * style.FramePadding.x;
                // The toolbar sits directly above the one-line canvas navigation hint.
                const ImVec2 point(host->WorkRect.Min.x + (fit ? 0 : fitWidth + style.ItemSpacing.x) + width * .5f,
                    canvas()->Pos.y - style.ItemSpacing.y * 2 - ImGui::GetTextLineHeight() - ImGui::GetFrameHeight() * .5f);
                click(point);
            };
            for (int i = 0; i < 4; ++i) { draw(); }
            const ImRect fitted = nodeBounds();
            require(!canvas()->ScrollbarX && !canvas()->ScrollbarY, "Canvas still relies on scrollbars");
            const ImVec2 anchor(fitted.Min.x + fitted.GetWidth() * .3f, fitted.Min.y + fitted.GetHeight() * .4f);
            move(anchor);
            io.AddMouseWheelEvent(0, 2); draw();
            const ImRect zoomed = nodeBounds();
            const float ratio = zoomed.GetWidth() / fitted.GetWidth();
            require(ratio > 1.05f, "Wheel did not zoom the canvas");
            require(close(zoomed.Min.x, anchor.x + (fitted.Min.x - anchor.x) * ratio) &&
                close(zoomed.Min.y, anchor.y + (fitted.Min.y - anchor.y) * ratio), "Zoom drifted away from the mouse anchor");
            const auto stable = nodeBounds();
            auto next = std::make_shared<render::RenderGraphExecutionSnapshot>(*snapshot);
            ++next->executionId; viewer.update(next); draw();
            require(same(stable, nodeBounds()), "Live capture update reset the canvas view");
            // Entering the canvas and pressing in one input batch must not apply
            // motion accumulated before the drag was captured.
            move(ImVec2(anchor.x - 20, anchor.y - 10));
            io.AddMousePosEvent(anchor.x, anchor.y);
            io.AddMouseButtonEvent(ImGuiMouseButton_Middle, true); draw();
            require(same(stable, nodeBounds()), "Middle press applied motion from before drag capture");
            move(ImVec2(anchor.x + 55, anchor.y + 25));
            const auto panned = nodeBounds();
            require(close(panned.Min.x - zoomed.Min.x, 55) && close(panned.Min.y - zoomed.Min.y, 25),
                "Middle drag did not translate node geometry");
            const ImVec2 outside(canvas()->InnerRect.Max.x + 20, canvas()->InnerRect.Max.y + 20);
            move(outside);
            const auto outsideDrag = nodeBounds();
            require(!same(outsideDrag, panned), "Canvas drag stopped at its boundary");
            io.AddMouseButtonEvent(ImGuiMouseButton_Middle, false); draw();
            move(anchor);
            require(same(outsideDrag, nodeBounds()), "Released middle drag remained active outside the canvas");
            toolbarButton("Fit topology");
            require(same(fitted, nodeBounds()), "Fit topology did not restore the complete view");
            move(anchor); io.AddMouseWheelEvent(0, 1); draw();
            const auto selectable = nodeBounds();
            click(selectable.GetCenter());
            require(viewer.selectedPassId() == 42, "Zoomed node hit test selected the wrong pass");
            toolbarButton("1:1");
            require(std::abs(nodeBounds().GetWidth() - 132) < 2, "1:1 did not restore native node scale");
            // Wheel events outside the canvas must not change the graph camera.
            const auto native = nodeBounds();
            move(ImVec2(io.DisplaySize.x - 30, 50)); io.AddMouseWheelEvent(0, 2); draw();
            require(same(native, nodeBounds()), "Wheel outside the canvas changed graph zoom");
            std::filesystem::create_directories(test.outputDirectory);
            std::string message;
            if (!saveImGuiTestDrawDataPng(*ImGui::GetDrawData(), atlas, atlasWidth, atlasHeight, 1400, 900,
                    test.outputDirectory / "render_graph_canvas_navigation.png", message)) {
                return RHITestResult::fail(message);
            }
            return RHITestResult::pass("Cursor-anchored wheel zoom, captured middle pan, transformed hit testing, live updates and fit/native reset");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(RenderGraphViewerCanvasTest);

class RenderGraphResourceMemoryCanvasTest final : public RHITest {
public:
    RenderGraphResourceMemoryCanvasTest() { type = RHITestType::Command; name = "render_graph_resource_memory_canvas_navigation"; }
    RHITestResult run(RHITestContext& test) override
    {
        auto* previous = ImGui::GetCurrentContext();
        auto* context = ImGui::CreateContext();
        struct Cleanup {
            ImGuiContext* context;
            ImGuiContext* previous;
            ~Cleanup() { ImGui::DestroyContext(context); ImGui::SetCurrentContext(previous); }
        } cleanup{context, previous};
        try {
            const auto require = [](bool condition, const char* message) {
                if (!condition) { throw std::runtime_error(message); }
            };
            auto& io = ImGui::GetIO();
            io.IniFilename = nullptr; io.LogFilename = nullptr;
            io.DisplaySize = ImVec2(1400, 900); io.DeltaTime = 1.f / 60;
            unsigned char* atlas = nullptr; int atlasWidth = 0, atlasHeight = 0;
            io.Fonts->GetTexDataAsRGBA32(&atlas, &atlasWidth, &atlasHeight);
            io.Fonts->SetTexID(ImTextureID(1));
            auto snapshot = std::make_shared<render::RenderGraphExecutionSnapshot>();
            snapshot->graphName = "Resources and memory canvas";
            snapshot->graphGeneration = 1; snapshot->executionId = 1;
            snapshot->passes.push_back({.id = 42, .name = "Write target", .type = "Fixture"});
            snapshot->passes.back().uses.push_back({.resourceId = 22, .writes = true});
            snapshot->passes.push_back({.id = 57, .name = "Read source", .type = "Fixture"});
            snapshot->passes.back().uses.push_back({.resourceId = 11, .reads = true});
            for (uint32_t i = 0; i < 2; ++i) {
                render::RenderGraphExecutionResourceSnapshot resource;
                resource.id = i == 0 ? 11 : 22;
                resource.name = i == 0 ? "Source buffer" : "Target texture";
                resource.type = i == 0 ? render::RenderGraphResourceType::Buffer : render::RenderGraphResourceType::Texture2D;
                resource.memory.known = true;
                resource.memory.memoryBlockId = 100;
                resource.memory.allocationId = resource.id;
                resource.memory.backingAllocationId = resource.id;
                resource.memory.offsetBytes = i * 512;
                resource.memory.sizeBytes = resource.memory.backingSizeBytes = 256;
                snapshot->resources.push_back(resource);
            }
            editor::RenderGraphExecutionViewer viewer;
            viewer.update(snapshot);
            using Tab = editor::RenderGraphExecutionViewer::Tab;
            const auto draw = [&] {
                ImGui::NewFrame();
                ImGui::SetNextWindowPos(ImVec2(0, 0)); ImGui::SetNextWindowSize(io.DisplaySize);
                ImGui::Begin("Resource canvas test", nullptr, ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoResize);
                viewer.draw(); ImGui::End(); ImGui::Render();
            };
            const auto canvas = [&](const char* name) -> ImGuiWindow* {
                for (auto* window : context->Windows) {
                    if (window->Active && std::string_view(window->Name).find(name) != std::string_view::npos) { return window; }
                }
                throw std::runtime_error(std::string("Missing canvas: ") + name);
            };
            const auto bounds = [&](const char* name, ImU32 color) {
                ImRect result(ImVec2(FLT_MAX, FLT_MAX), ImVec2(-FLT_MAX, -FLT_MAX));
                for (const auto& vertex : canvas(name)->DrawList->VtxBuffer) { if (vertex.col == color) { result.Add(vertex.pos); } }
                require(result.GetWidth() > 0 && result.GetHeight() > 0, "Target resource geometry is missing");
                return result;
            };
            const auto close = [](float a, float b) { return std::abs(a - b) < 1.1f; };
            const auto same = [&](const ImRect& a, const ImRect& b) {
                return close(a.Min.x, b.Min.x) && close(a.Min.y, b.Min.y) && close(a.Max.x, b.Max.x) && close(a.Max.y, b.Max.y);
            };
            const auto move = [&](ImVec2 point) { io.AddMousePosEvent(point.x, point.y); draw(); };
            const auto click = [&](ImVec2 point) {
                move(point); io.AddMouseButtonEvent(ImGuiMouseButton_Left, true); draw();
                io.AddMouseButtonEvent(ImGuiMouseButton_Left, false); draw();
            };
            const std::array tabs{Tab::Resources, Tab::Memory};
            const char* names[]{"ResourcePassMatrix", "MemoryBlocks"};
            const char* fitLabels[]{"Fit matrix", "Fit memory"};
            const ImU32 colors[]{IM_COL32(244, 104, 83, 255), IM_COL32(66, 126, 119, 255)};
            std::array<ImRect, 2> retained;
            for (size_t index = 0; index < tabs.size(); ++index) {
                viewer.setTab(tabs[index]);
                io.AddMousePosEvent(-100, -100);
                for (int i = 0; i < 4; ++i) { draw(); }
                const auto fitted = bounds(names[index], colors[index]);
                require(!canvas(names[index])->ScrollbarX && !canvas(names[index])->ScrollbarY, "Resource canvas retained scrollbars");
                const auto anchor = fitted.GetCenter();
                move(anchor); io.AddMouseWheelEvent(0, 2); draw();
                const auto zoomed = bounds(names[index], colors[index]);
                const float ratio = zoomed.GetWidth() / fitted.GetWidth();
                require(ratio > 1.1f, "Resource canvas wheel did not zoom");
                require(close(zoomed.Min.x, anchor.x + (fitted.Min.x - anchor.x) * ratio) &&
                    close(zoomed.Min.y, anchor.y + (fitted.Min.y - anchor.y) * ratio), "Resource zoom lost the mouse anchor");
                io.AddMouseButtonEvent(ImGuiMouseButton_Middle, true); draw();
                move(ImVec2(anchor.x + 27, anchor.y + 19));
                io.AddMouseButtonEvent(ImGuiMouseButton_Middle, false); draw();
                auto panned = bounds(names[index], colors[index]);
                require(close(panned.Min.x - zoomed.Min.x, 27) && close(panned.Min.y - zoomed.Min.y, 19),
                    "Resource middle drag did not translate geometry");
                // Reset selection by selecting the other resource, then click the transformed target.
                if (index == 1) { click(bounds(names[index], IM_COL32(73, 111, 151, 255)).GetCenter()); }
                else { click(bounds(names[index], IM_COL32(157, 203, 73, 255)).GetCenter()); }
                require(viewer.selectedResourceId() == 11, "Source resource selection failed");
                click(panned.GetCenter());
                require(viewer.selectedResourceId() == 22, "Transformed target hit selected the wrong resource");
                if (index == 0) { require(viewer.selectedPassId() == 42, "Transformed matrix cell selected the wrong pass"); }
                auto next = std::make_shared<render::RenderGraphExecutionSnapshot>(*snapshot);
                next->executionId += index + 1; viewer.update(next); draw();
                require(same(panned, bounds(names[index], colors[index])), "Live snapshot reset resource canvas");
                retained[index] = bounds(names[index], colors[index]);
                std::filesystem::create_directories(test.outputDirectory);
                std::string message;
                if (!saveImGuiTestDrawDataPng(*ImGui::GetDrawData(), atlas, atlasWidth, atlasHeight, 1400, 900,
                        test.outputDirectory / (index == 0 ? "render_graph_resource_canvas.png" : "render_graph_memory_canvas.png"), message)) {
                    return RHITestResult::fail(message);
                }
            }
            for (size_t index = 0; index < tabs.size(); ++index) {
                viewer.setTab(tabs[index]); io.AddMousePosEvent(-100, -100); draw(); draw();
                require(same(retained[index], bounds(names[index], colors[index])), "Switching tabs changed resource canvas view");
                auto* child = canvas(names[index]);
                const auto& style = ImGui::GetStyle();
                const ImVec2 fitPoint(child->ParentWindow->WorkRect.Min.x + ImGui::CalcTextSize(fitLabels[index]).x * .5f + style.FramePadding.x,
                    child->Pos.y - style.ItemSpacing.y * 2 - ImGui::GetTextLineHeight() - ImGui::GetFrameHeight() * .5f);
                click(fitPoint);
                require(!same(retained[index], bounds(names[index], colors[index])), "Fit did not reset resource canvas");
            }
            return RHITestResult::pass("Resources and Memory preserve cursor anchors, middle pan, transformed identities, independent tab views and live captures");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(RenderGraphResourceMemoryCanvasTest);

class ViewerComputeFixture final : public render::ComputePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureOutput("color").storageWrite().format = render::Format::RGBA8Unorm;
        return reflection;
    }
    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        render::ShaderCompileResult shader;
        auto result = render::compileSlangShaderToSpirv({.moduleName = "AutoExposureFixture",
            .entryPointName = "autoExposureFixtureMain", .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); });
        if (!result) { log = shader.diagnostics; return result; }
        const render::ComputeResourceBindingDesc binding{.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::AutoExposureFixtureResources, output), .kind = render::ComputeResourceBindingKind::StorageImage};
        return program_.initialize(*context.device, {
            .spirv = shader.spirv,
            .pushConstantSize = 16,
            .bindings = {&binding, 1},
            .requiresRayQuery = false,
            .resourceParameterSize = sizeof(metallic::tests::AutoExposureFixtureResources),
        }, log);
    }
    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        struct Push { uint32_t width, height; float luminance; uint32_t outliers; };
        const Push push{context.width(), context.height(), 0.25f, 0};
        const render::ComputeDispatchBinding binding{.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::AutoExposureFixtureResources, output), .textureView = context.outputTexture("color").view()};
        const std::array uses{render::RenderGraphStageUse{"color", render::RenderGraphResourceAccess::TextureStorageWrite}};
        const std::array stages{render::RenderGraphStage{"Fill pixels", uses,
            [&](render::CommandBuffer& commands) {
                return program_.dispatch({
                    .commandBuffer = &commands,
                    .bindings = {&binding, 1},
                    .pushData = &push,
                    .pushDataSize = sizeof(push),
                    .groupCountX = (push.width + 7) / 8,
                    .groupCountY = (push.height + 7) / 8,
                });
            }}};
        return context.executeStages(stages);
    }
private:
    render::ComputeProgram program_;
};

class ViewerReadbackFixture final : public render::UnsafePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }
    render::QueueType queueType() const override { return render::QueueType::Copy; }
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext& context) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureInput("source").transferRead();
        reflection.addBufferOutput("data").buffer(uint64_t(context.width) * context.height * 4).transferWrite().hostReadback();
        return reflection;
    }
    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        if (auto commandResult = (context.outputBuffer("data").buffer())->slice().and_then([&](const auto& bufferSlice) { return context.commandBuffer().copyTextureToBuffer({.texture = context.inputTexture("source").texture(),
            .buffer = bufferSlice, .width = context.width(), .height = context.height()}); }); !commandResult) { return commandResult; }
        return {};
    }
};

class RenderGraphViewerTest final : public RHITest {
public:
    RenderGraphViewerTest() { type = RHITestType::Rendering; name = "render_graph_execution_viewer"; }
    RHITestResult run(RHITestContext& context) override
    {
        std::unique_ptr<render::Device> device;
        auto result = render::createDevice({.applicationName = "Render graph viewer regression",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true,
            .enableAsyncCompute = true,
            .backendExtensions = metallic::render::vulkan::VulkanDeviceExtensions{
                .preferUnifiedImageLayouts = false,
            },
        }).transform([&](auto value) { device = std::move(value); });
        if (render::hasError(result, render::Error::Unsupported)) { return RHITestResult::skip("bindless device unavailable"); }
        if (!result) { return RHITestResult::fail("viewer device creation failed"); }
        render::registerRenderGraphPassType("ViewerComputeFixture", "Viewer compute fixture",
            [] { return std::make_unique<ViewerComputeFixture>(); });
        render::registerRenderGraphPassType("ViewerReadbackFixture", "Viewer readback fixture",
            [] { return std::make_unique<ViewerReadbackFixture>(); });
        render::RenderGraph graph;
        graph.setName("Execution viewer / real queues");
        graph.addNode("ClearColorPass", "Raster", {{"color", {0.1f, 0.3f, 0.6f, 1.0f}}});
        graph.addNode("ViewerComputeFixture", "Compute");
        graph.addNode("CopyColorPass", "Copy");
        graph.addNode("ViewerReadbackFixture", "Readback");
        graph.addNode("ClearColorPass", "Unused");
        graph.addEdge("Compute.color", "Copy.source");
        graph.addEdge("Copy.color", "Readback.source");
        graph.markOutput("Raster.color");
        graph.markOutput("Readback.data");
        render::RenderGraphExecutor executor;
        if (executor.executionSnapshot()) { return RHITestResult::fail("disabled capture unexpectedly exposed a snapshot"); }
        executor.setExecutionCaptureEnabled(true);
        std::string log;
        if (!executor.compile(*device, graph, 16, 16, log)) { return RHITestResult::fail("viewer graph compile: " + log); }
        auto* graphics = device->getQueue(render::QueueType::Graphics);
        auto* compute = device->getQueue(render::QueueType::Compute);
        auto* copy = device->getQueue(render::QueueType::Copy);
        std::shared_ptr<const render::RenderGraphExecutionSnapshot> recorded;
        std::vector<bool> recordedCompletion;
        const auto execute = [&]() {
            if (!executor.execute({.graphicsQueue = graphics, .computeQueue = compute, .copyQueue = copy,
                .recordingWorkerLimit = 1, .recordingBatchWorkload = 1,
                .submissionMode = render::FrameSubmissionMode::Pipelined})) { return false; }
            recorded = executor.executionSnapshot();
            recordedCompletion.clear();
            if (recorded) {
                for (const auto& segment : recorded->segments) { recordedCompletion.push_back(segment.completed); }
            }
            return executor.waitForSubmittedWork(5'000'000'000ull).has_value();
        };
        if (!execute()) { return RHITestResult::fail("viewer graph execution failed"); }
        const auto first = executor.executionSnapshot();
        if (!first || !first->success || first->passes.size() != 4 || first->resources.size() < 4 ||
            first->status != render::RenderGraphExecutionSnapshotStatus::Submitted) {
            return RHITestResult::fail("viewer did not receive the actual executed graph and resources");
        }
        if (!recorded || first->segments.empty() || first->segments.size() != recordedCompletion.size()) {
            return RHITestResult::fail("viewer omitted submitted segments");
        }
        for (size_t index = 0; index < first->segments.size(); ++index) {
            if (!first->segments[index].completionKnown || !first->segments[index].completed ||
                recorded->segments[index].completed != recordedCompletion[index]) {
                return RHITestResult::fail("viewer completion refresh changed an immutable snapshot or missed GPU completion");
            }
        }
        auto* output = executor.outputResource("Readback.data");
        std::array<uint32_t, 16 * 16> pixels{};
        if (!output || !output->buffer) {
            return RHITestResult::fail("viewer graph readback failed");
        }
        output->buffer->invalidate();
        const void* mapped = output->buffer->map();
        if (!mapped) { return RHITestResult::fail("viewer graph readback map failed"); }
        std::memcpy(pixels.data(), mapped, sizeof(pixels));
        output->buffer->unmap();
        for (uint32_t pixel : pixels) {
            if (pixel != 0xff404040u && pixel != 0xff3f3f3fu) {
                return RHITestResult::fail("viewer fixture did not execute real compute/write/copy/read operations");
            }
        }
        const auto findPass = [&](std::string_view name) -> const render::RenderGraphExecutionPassSnapshot* {
            for (const auto& pass : first->passes) { if (pass.name == name) { return &pass; } }
            return nullptr;
        };
        const auto* computePass = findPass("Compute");
        const auto* rasterPass = findPass("Raster");
        const auto* copyPass = findPass("Copy");
        if (!computePass || !rasterPass || !copyPass || findPass("Unused") || computePass->stages.empty() ||
            computePass->stages.front().name != "Fill pixels" || !computePass->stages.front().recorded) {
            return RHITestResult::fail("viewer snapshot lost culling, executed passes or internal stage declarations");
        }
        if (compute && !compute->sameQueue(*graphics) && computePass->actualQueueId == rasterPass->actualQueueId) {
            return RHITestResult::fail("viewer reported the graphics queue for actual async compute work");
        }
        if (copy && !copy->sameQueue(*graphics) && copyPass->actualQueueId == rasterPass->actualQueueId) {
            return RHITestResult::fail("viewer reported the graphics queue for actual copy work");
        }
        if (copyPass->barriers.empty() || !copyPass->synchronization.calls ||
            !copyPass->synchronization.imageTransitions) {
            return RHITestResult::fail("viewer lost the planned transfer layout barrier or its native encoding statistics");
        }
        bool alias = false, read = false, write = false;
        std::set<uint64_t> allocationIds;
        for (const auto& resource : first->resources) {
            if (!resource.id || !allocationIds.insert(resource.id).second) {
                return RHITestResult::fail("viewer resource list duplicated a canonical allocation");
            }
            if (!resource.memory.known || resource.memory.allocationId != resource.id ||
                !resource.memory.memoryBlockId || !resource.memory.sizeBytes) {
                return RHITestResult::fail("viewer memory data does not describe the actual live allocations");
            }
            if (resource.name == "Compute.color") {
                alias = std::find(resource.aliases.begin(), resource.aliases.end(), "Copy.source") != resource.aliases.end();
                for (const auto& use : computePass->uses) { write |= use.resourceId == resource.id && use.writes; }
                for (const auto& use : copyPass->uses) { read |= use.resourceId == resource.id && use.reads; }
            }
        }
        if (!alias || !read || !write || first->batches.empty()) {
            return RHITestResult::fail("viewer lost input alias, canonical read/write use or queue batches");
        }
        for (const auto& batch : first->batches) {
            if (!batch.accepted) { return RHITestResult::fail("completed viewer graph contains an unaccepted batch"); }
        }
        if (compute && !compute->sameQueue(*graphics) &&
            std::none_of(first->batches.begin(), first->batches.end(), [](const auto& batch) {
                return !batch.waitPredecessors.empty();
            })) {
            return RHITestResult::fail("actual compute-to-copy dependency was missing its cross-queue wait");
        }
        editor::RenderGraphExecutionViewer viewer;
        viewer.setLive(true);
        viewer.update(first);
        viewer.setLive(false);
        if (!execute()) { return RHITestResult::fail("second viewer graph execution failed"); }
        const auto second = executor.executionSnapshot();
        if (!second || second->executionId == first->executionId) { return RHITestResult::fail("viewer snapshot did not advance"); }
        viewer.update(second);
        if (viewer.snapshot() != first) { return RHITestResult::fail("frozen viewer replaced its captured execution"); }
        viewer.requestCapture();
        if (!viewer.wantsCapture()) { return RHITestResult::fail("viewer capture request was lost"); }
        viewer.update(second);
        if (viewer.snapshot() != second || viewer.wantsCapture()) { return RHITestResult::fail("viewer did not consume one requested capture"); }

        std::filesystem::create_directories(context.outputDirectory);
        ViewerUIContext ui(true);
        using Tab = editor::RenderGraphExecutionViewer::Tab;
        std::set<std::string> images;
        const std::array tabs{std::pair{Tab::Resources, "resources"}, std::pair{Tab::Queues, "queues"}, std::pair{Tab::Memory, "memory"}};
        for (const auto& [tab, name] : tabs) {
            const auto path = context.outputDirectory / (std::string("render_graph_viewer_") + name + ".png");
            const auto failure = ui.save(viewer, tab, path);
            if (!failure.empty()) { return RHITestResult::fail(std::string(name) + ": " + failure); }
            std::ifstream file(path, std::ios::binary);
            std::string image((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            if (image.size() < 1024 || !images.insert(std::move(image)).second) {
                return RHITestResult::fail("viewer tabs produced missing or identical screenshots");
            }
        }
        executor.setExecutionCaptureEnabled(false);
        if (!execute()) { return RHITestResult::fail("graph execution with capture disabled failed"); }
        const auto retained = executor.executionSnapshot();
        if (!retained || retained->executionId != second->executionId || viewer.snapshot() != second ||
            first->executionId == second->executionId) {
            return RHITestResult::fail("disabled capture replaced or invalidated the retained viewer snapshot");
        }
        executor.setExecutionCaptureEnabled(true);
        if (!executor.execute({.graphicsQueue = graphics, .computeQueue = graphics, .copyQueue = graphics,
                .recordingWorkerLimit = 1, .recordingBatchWorkload = 1,
                .submissionMode = render::FrameSubmissionMode::Pipelined}) ||
            !executor.waitForSubmittedWork(5'000'000'000ull)) {
            return RHITestResult::fail("viewer unified-queue execution failed");
        }
        const auto unified = executor.executionSnapshot();
        if (!unified || unified->queues.size() != 1 ||
            std::any_of(unified->passes.begin(), unified->passes.end(), [&](const auto& pass) {
                return pass.actualQueueId != unified->queues.front().id;
            }) || std::any_of(unified->batches.begin(), unified->batches.end(), [](const auto& batch) {
                return !batch.waitPredecessors.empty();
            })) {
            return RHITestResult::fail("viewer invented queue lanes or cross-queue waits for a unified queue");
        }
        viewer.requestCapture();
        viewer.update(unified);
        auto failure = ui.save(viewer, Tab::Queues, context.outputDirectory / "render_graph_viewer_queues_unified.png");
        if (!failure.empty()) { return RHITestResult::fail("unified queues: " + failure); }

        // A frozen UI owns only copied diagnostics. Tear down every allocation,
        // submission tracker and the device before asking it to draw again.
        const uint64_t allocation = unified->resources.front().id;
        executor = render::RenderGraphExecutor{};
        device.reset();
        if (viewer.snapshot() != unified || unified->resources.front().id != allocation) {
            return RHITestResult::fail("graph destruction invalidated the frozen execution snapshot");
        }
        failure = ui.save(viewer, Tab::Memory, context.outputDirectory / "render_graph_viewer_memory_frozen.png");
        if (!failure.empty()) { return RHITestResult::fail("frozen graph destruction: " + failure); }
        return RHITestResult::pass("real 16x16 multi/unified queues and frozen teardown; offscreen ImGui PNGs in " + context.outputDirectory.string());
    }
};

METALLIC_REGISTER_RHI_TEST(RenderGraphViewerTest);

class RenderGraphViewerLifecycleAndContractsTest final : public RHITest {
public:
    RenderGraphViewerLifecycleAndContractsTest()
    {
        type = RHITestType::Command;
        name = "render_graph_viewer_lifecycle_and_contracts";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;

        // Verify explicit P4 external domain contracts on GPUSceneSubsystem and key GI/VSM/SDK passes.
        GPUSceneSubsystem gpuScene;
        const auto gpuSceneContract = gpuScene.externalDomainContract();
        if (gpuScene.providerSubsystemId() != GPUSceneSubsystem::kSubsystemId ||
            !gpuSceneContract || gpuSceneContract->ownership != RenderGraphResourceOwnership::ExternallyOwned ||
            !gpuSceneContract->hasUndeclaredImplicitAccesses || gpuSceneContract->conservativeReason.empty()) {
            return RHITestResult::fail("GPUSceneSubsystem missing explicit conservative externalDomainContract()");
        }
        const auto checkPassContract = [](std::unique_ptr<RenderGraphPass> pass,
            RenderGraphResourceOwnership expectedOwnership, const char* label) -> std::string {
            if (!pass) { return std::string("null pass: ") + label; }
            const auto contract = pass->externalDomainContract();
            if (!contract || contract->ownership != expectedOwnership ||
                !contract->hasUndeclaredImplicitAccesses || contract->domainName.empty() ||
                contract->conservativeReason.empty()) {
                return std::string("missing or mismatched externalDomainContract on ") + label;
            }
            return {};
        };
        if (auto err = checkPassContract(builtin_pass::createLumenRadianceCachePass(),
                RenderGraphResourceOwnership::ExternallyOwned, "LumenRadianceCachePass"); !err.empty()) {
            return RHITestResult::fail(err);
        }
        if (auto err = checkPassContract(builtin_pass::createVirtualShadowMapPass(),
                RenderGraphResourceOwnership::ExternallyOwned, "VirtualShadowMapPass"); !err.empty()) {
            return RHITestResult::fail(err);
        }
        if (auto err = checkPassContract(builtin_pass::createVirtualShadowMapLightsPass(),
                RenderGraphResourceOwnership::ExternallyOwned, "VirtualShadowMapLightsPass"); !err.empty()) {
            return RHITestResult::fail(err);
        }
        StreamerSubsystem streamerSub;
        const auto streamerContract = streamerSub.externalDomainContract();
        if (streamerSub.providerSubsystemId() != StreamerSubsystem::kSubsystemId ||
            !streamerContract || streamerContract->ownership != RenderGraphResourceOwnership::ProviderOwned ||
            !streamerContract->hasUndeclaredImplicitAccesses || streamerContract->conservativeReason.empty()) {
            return RHITestResult::fail("StreamerSubsystem missing explicit ProviderOwned conservative externalDomainContract()");
        }
        // Verify LumenRadianceCachePass declares allocatedProbeData history as graph-owned temporal fields!
        {
            auto rcPass = builtin_pass::createLumenRadianceCachePass();
            const auto refl = rcPass->reflect({.width = 64, .height = 64});
            const auto* prevAlloc = refl.findField("previousAllocatedProbeData", RenderGraphFieldVisibility::Input);
            const auto* currAlloc = refl.findField("allocatedProbeData", RenderGraphFieldVisibility::Output);
            if (!prevAlloc || !prevAlloc->isTemporal() || !prevAlloc->temporal.graphOwnedHistory ||
                prevAlloc->temporal.frameOffset != -1 || !currAlloc || !currAlloc->isTemporal() ||
                !currAlloc->temporal.graphOwnedHistory) {
                return RHITestResult::fail("LumenRadianceCachePass did not declare previousAllocatedProbeData/allocatedProbeData as graph-owned temporal history");
            }
        }
        if (auto err = checkPassContract(builtin_pass::createNrdDenoisePass(),
                RenderGraphResourceOwnership::OpaqueSDK, "NRDDenoisePass"); !err.empty()) {
            return RHITestResult::fail(err);
        }
        if (auto err = checkPassContract(builtin_pass::createStreamlineDlssSrPass(),
                RenderGraphResourceOwnership::OpaqueSDK, "StreamlineDLSSSRPass"); !err.empty()) {
            return RHITestResult::fail(err);
        }
        if (auto err = checkPassContract(builtin_pass::createStreamlineDlssRrPass(),
                RenderGraphResourceOwnership::OpaqueSDK, "StreamlineDLSSRRPass"); !err.empty()) {
            return RHITestResult::fail(err);
        }

        // Verify RenderGraphExecutionViewer renders P0-P4 lifecycle, ProviderProducer,
        // version pool, and conservative fallback metadata cleanly across all tabs.
        auto snapshot = std::make_shared<RenderGraphExecutionSnapshot>();
        snapshot->graphName = "LifecycleDiagnostics";
        snapshot->graphGeneration = 3;
        snapshot->executionId = 7;
        snapshot->status = RenderGraphExecutionSnapshotStatus::Submitted;
        snapshot->memoryPolicy = RenderGraphMemoryPolicy::MaximizeOverlap;
        snapshot->maxFramesInFlight = 3;
        snapshot->extraVersionCount = 1;
        snapshot->extraVersionBytes = 4ull * 1024 * 1024;
        snapshot->graphManagedVramBytes = 16ull * 1024 * 1024;
        snapshot->peakManagedVramBytes = 20ull * 1024 * 1024;
        snapshot->providerManagedVramBytes = 6ull * 1024 * 1024;
        snapshot->historyManagedVramBytes = 4ull * 1024 * 1024;
        snapshot->deviceTrackedVramBytes = 48ull * 1024 * 1024;
        snapshot->peakDeviceTrackedVramBytes = 64ull * 1024 * 1024;
        snapshot->driverDeviceVramAvailable = true;
        snapshot->driverDeviceVramBytes = 96ull * 1024 * 1024;
        snapshot->peakDriverDeviceVramBytes = 112ull * 1024 * 1024;
        snapshot->crossFrameResourceScheduled = false;
        snapshot->conservativeFallbackReasons.push_back(
            "Subsystem 'render.gpu-scene' (ExternallyOwned): " + gpuSceneContract->conservativeReason);
        snapshot->queues.push_back({.id = 0, .type = QueueType::Graphics});
        snapshot->queues.push_back({.id = 1, .type = QueueType::Compute});
        snapshot->passes.push_back({.id = 1, .name = "ProducerPass", .type = "Fixture",
            .logicalQueue = QueueType::Compute, .actualQueueId = 1, .recorded = true});
        snapshot->passes.back().uses.push_back({.resourceId = 101, .writes = true});
        snapshot->passes.push_back({.id = 2, .name = "ConsumerPass", .type = "Fixture",
            .logicalQueue = QueueType::Graphics, .actualQueueId = 0, .predecessors = {1}, .recorded = true});
        snapshot->passes.back().uses.push_back({.resourceId = 101, .reads = true});
        snapshot->segments.push_back({.id = 0, .passId = UINT32_MAX, .queueId = 0,
            .role = RenderGraphSegmentRole::ProviderProducer, .debugName = "EnvironmentProvider.PhysicalAtmosphere",
            .recorded = true, .accepted = true});
        snapshot->segments.push_back({.id = 1, .passId = 1, .queueId = 1,
            .role = RenderGraphSegmentRole::Pass, .recorded = true, .accepted = true});
        snapshot->batches.push_back({.id = 0, .queueId = 0, .segmentIds = {0}, .accepted = true});
        snapshot->batches.push_back({.id = 1, .queueId = 1, .segmentIds = {1}, .accepted = true,
            .waitReasons = {"Cross-frame WAR on stage (Compute -> Graphics)"}});

        RenderGraphExecutionResourceSnapshot res;
        res.id = 101;
        res.name = "ProducerPass.stage";
        res.type = RenderGraphResourceType::Buffer;
        res.logicalResourceId = makeLogicalResourceId("render.graph", "ProducerPass.stage").value;
        res.versionId = 7;
        res.contentRevision = 2;
        res.allocationGeneration = 1;
        res.physicalVersionCount = 2;
        res.extraPhysicalVersion = true;
        res.ownership = RenderGraphResourceOwnership::TemporalOwned;
        res.producerName = "ProducerPass";
        res.consumerNames = {"ConsumerPass"};
        res.bufferDesc.size = 4ull * 1024 * 1024;
        res.memory.known = true;
        res.memory.memoryBlockId = 1;
        res.memory.allocationId = 101;
        res.memory.backingAllocationId = 101;
        res.memory.sizeBytes = res.memory.backingSizeBytes = 4ull * 1024 * 1024;
        snapshot->resources.push_back(res);

        editor::RenderGraphExecutionViewer viewer;
        viewer.update(snapshot);
        std::filesystem::create_directories(context.outputDirectory);
        ViewerUIContext ui(true);
        using Tab = editor::RenderGraphExecutionViewer::Tab;
        for (const auto& [tab, tag] : std::array{
                std::pair{Tab::Resources, "lifecycle_resources"},
                std::pair{Tab::Queues, "lifecycle_queues"},
                std::pair{Tab::Memory, "lifecycle_memory"}}) {
            const auto err = ui.save(viewer, tab, context.outputDirectory / (std::string("render_graph_viewer_") + tag + ".png"));
            if (!err.empty()) { return RHITestResult::fail(std::string(tag) + ": " + err); }
        }
        return RHITestResult::pass("P4 externalDomainContracts and RenderGraphExecutionViewer P0-P4 lifecycle diagnostics verified");
    }
};
METALLIC_REGISTER_RHI_TEST(RenderGraphViewerLifecycleAndContractsTest);

class ViewerRealEnvProviderConsumerPass final : public render::ComputePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }
    bool supportsCrossFrameResourceScheduling() const override { return true; }

    std::span<const render::RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{render::EnvironmentLightingSubsystem::kSubsystemId};
        return required;
    }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureOutput("out", "Viewer real provider consumer output")
            .texture2D(16, 16).storageWrite().format = render::Format::RGBA8Unorm;
        return reflection;
    }

    render::Result<> declareResourceRequests(
        const render::RenderGraphResourceRequestContext& context,
        render::RenderGraphResourceRequestBuilder& builder,
        std::string& log) override
    {
        auto* env = context.subsystem<render::EnvironmentLightingSubsystem>();
        if (!env || !context.world()) { return render::makeError(render::Error::InvalidArgument); }
        auto declared = env->declareEnvironmentRequest(context, builder,
            {.environment = render::resolveWorldEnvironment(nullptr, context.world()),
             .observerWorldMetres = {0.0, 2.0, 0.0}, .viewId = context.viewKey(), .needCelestial = true}, log);
        if (!declared) { return render::makeError(declared.error()); }
        return {};
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const auto* set = context.resources<render::EnvironmentResourceSet>();
        if (!set || !set->lighting.valid()) { return render::makeError(render::Error::InvalidArgument); }
        return {};
    }
};

class RenderGraphViewerRealProviderAndMemoryScopesTest final : public RHITest {
public:
    RenderGraphViewerRealProviderAndMemoryScopesTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_viewer_real_provider_and_memory_scopes";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        static const bool registered = registerRenderGraphPassType("ViewerRealEnvProviderConsumerPass",
            "Viewer real environment provider consumer",
            [] { return std::make_unique<ViewerRealEnvProviderConsumerPass>(); });
        (void)registered;

        bench::TestDevice device;
        DeviceDesc desc{
            .applicationName = "Viewer real provider and memory scopes",
            .enableValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true,
            .enableAsyncCompute = true,
        };
        vulkan::deviceExtensions(desc).preferUnifiedImageLayouts = false;
        auto created = bench::createTestDevice(context, desc).transform([&](auto d) { device = std::move(d); });
        if (hasError(created, Error::Unsupported)) {
            return RHITestResult::skip("requires bindless descriptor heap");
        }
        if (!created) { return RHITestResult::fail("createDevice failed"); }
        Queue* graphics = device->getQueue(QueueType::Graphics);
        Queue* compute = device->getQueue(QueueType::Compute);

        RenderWorld world;
        environment::WorldEnvironment env;
        env.source = environment::EnvironmentSource::PhysicalAtmosphere;
        env.sun.enabled = true;
        env.sun.direction = float3(0.0f, -1.0f, 0.0f);
        env.moon.enabled = false;
        world.setWorldEnvironment(env);

        RenderGraph graph;
        graph.setName("ViewerRealProviderScopes");
        graph.addNode("ViewerRealEnvProviderConsumerPass", "EnvConsumer");
        graph.markOutput("EnvConsumer.out");

        RenderGraphExecutor exec;
        exec.bindRenderWorld(&world);
        exec.setExecutionCaptureEnabled(true);
        std::string log;
        if (!exec.compile(*device, graph, 16, 16, log)) {
            return RHITestResult::fail("compile failed: " + log);
        }
        if (!exec.execute({.graphicsQueue = graphics, .computeQueue = compute, .recordingWorkerLimit = 1}) ||
            !exec.waitForSubmittedWork(5'000'000'000ull)) {
            return RHITestResult::fail("Frame 0 execute failed");
        }
        const auto snap = exec.executionSnapshot();
        if (!snap) { return RHITestResult::fail("Missing execution snapshot"); }

        bool foundProducerSegment = false;
        for (const auto& seg : snap->segments) {
            if (seg.role == RenderGraphSegmentRole::ProviderProducer &&
                seg.debugName == "EnvironmentProvider.PhysicalAtmosphere") {
                foundProducerSegment = true;
            }
        }
        if (!foundProducerSegment) {
            return RHITestResult::fail("Captured execution snapshot missing named ProviderProducer segment");
        }

        uint32_t providerResourceCount = 0;
        bool foundEnvConsumer = false;
        for (const auto& res : snap->resources) {
            if (res.ownership == RenderGraphResourceOwnership::ProviderOwned &&
                res.name.find("render.environment.") == 0) {
                ++providerResourceCount;
                if (res.producerName.empty() || res.logicalResourceId == 0 || res.versionId == 0 ||
                    res.memory.backingAllocationId == 0) {
                    return RHITestResult::fail("Provider resource '" + res.name + "' missing producer/version/backing metadata");
                }
                if (std::find(res.consumerNames.begin(), res.consumerNames.end(), "EnvConsumer") != res.consumerNames.end()) {
                    foundEnvConsumer = true;
                }
            }
        }
        if (providerResourceCount < 8 || !foundEnvConsumer) {
            return RHITestResult::fail("Expected >=8 ProviderOwned environment resources with real producer/consumer names, got " +
                std::to_string(providerResourceCount));
        }

        if (snap->graphManagedVramBytes == 0 || snap->peakManagedVramBytes < snap->graphManagedVramBytes ||
            snap->providerManagedVramBytes == 0 ||
            snap->deviceTrackedVramBytes < snap->graphManagedVramBytes ||
            snap->peakDeviceTrackedVramBytes < snap->deviceTrackedVramBytes) {
            return RHITestResult::fail("Separated graph-managed / provider / device-wide VRAM snapshot metrics are inconsistent");
        }

        // Render all 3 viewer tabs from the REAL captured provider snapshot to PNGs!
        editor::RenderGraphExecutionViewer viewer;
        viewer.update(snap);
        std::filesystem::create_directories(context.outputDirectory);
        ViewerUIContext ui(true);
        using Tab = editor::RenderGraphExecutionViewer::Tab;
        for (const auto& [tab, tag] : std::array{
                std::pair{Tab::Resources, "real_provider_resources"},
                std::pair{Tab::Queues, "real_provider_queues"},
                std::pair{Tab::Memory, "real_provider_memory"}}) {
            const auto err = ui.save(viewer, tab, context.outputDirectory / (std::string("render_graph_viewer_") + tag + ".png"));
            if (!err.empty()) { return RHITestResult::fail(std::string(tag) + ": " + err); }
        }
        return RHITestResult::pass("Real ProviderProducer segment names, Provider producer/consumers/version/backing metadata, separated Graph vs Provider vs Device-wide VRAM scopes, and Viewer rendering verified");
    }
};
METALLIC_REGISTER_RHI_TEST(RenderGraphViewerRealProviderAndMemoryScopesTest);

class ViewerSubresourceTexInitPass final : public render::UnsafePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }
    render::QueueType queueType() const override { return render::QueueType::Graphics; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addBufferInput("after", "Optional lifetime predecessor").transferRead().setOptional(true);
        auto& out = reflection.addTextureOutput("tex", "Transient multi-mip/multi-layer texture");
        out.texture2D(64, 64)
            .mips(2)
            .layers(2)
            .transferWrite()
            .transient(render::RenderGraphInitialization::Clear)
            .subresource(0, 1, 0, 2);
        out.format = render::Format::RGBA8Unorm;
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::TextureHandle tex = context.outputTexture("tex");
        if (!tex.valid() || !tex.texture()) { return render::makeError(render::Error::InvalidArgument); }
        const float r0 = static_cast<float>(context.properties().value("r0", 64u)) / 255.0f;
        const float g0 = static_cast<float>(context.properties().value("g0", 128u)) / 255.0f;
        const float r1 = static_cast<float>(context.properties().value("r1", 192u)) / 255.0f;
        const float g1 = static_cast<float>(context.properties().value("g1", 64u)) / 255.0f;
        if (auto r = context.commandBuffer().clearColorTexture(*tex.texture(), render::TextureLayout::TransferDestination,
                render::ColorValue{r0, g0, 32.0f / 255.0f, 1.0f}, {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1}); !r) {
            return r;
        }
        return context.commandBuffer().clearColorTexture(*tex.texture(), render::TextureLayout::TransferDestination,
            render::ColorValue{r1, g1, 96.0f / 255.0f, 1.0f}, {.baseMip = 0, .mipCount = 1, .baseLayer = 1, .layerCount = 1});
    }
};

class ViewerSubresourceTexMip1Pass final : public render::UnsafePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }
    render::QueueType queueType() const override { return render::QueueType::Graphics; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        auto& in = reflection.addTextureInput("tex", "Transient texture mip 1 initializer");
        in.texture2D(64, 64).layers(2).transferWrite().subresource(1, 1, 0, 2);
        in.format = render::Format::RGBA8Unorm;
        reflection.addBufferOutput("done", "Completion ordering token").buffer(16).transferWrite();
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string&) override
    {
        if (!context.device) { return render::makeError(render::Error::InvalidArgument); }
        if (staging_) { return {}; }
        auto r = context.device->createBuffer({
            .size = 16,
            .usage = render::BufferUsageBits::TransferSource,
            .memoryLocation = render::MemoryLocation::HostUpload,
        }).transform([&](auto v) { staging_ = std::move(v); });
        if (!r) { return r; }
        const std::array<uint32_t, 4> token{1u, 2u, 3u, 4u};
        void* mapped = staging_->map();
        if (!mapped) { return render::makeError(render::Error::Failure); }
        std::memcpy(mapped, token.data(), sizeof(token));
        staging_->unmap();
        staging_->flush();
        return {};
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::TextureHandle tex = context.inputTexture("tex");
        const render::BufferHandle done = context.outputBuffer("done");
        if (!tex.valid() || !tex.texture() || !done.valid() || !done.buffer() || !staging_) {
            return render::makeError(render::Error::InvalidArgument);
        }
        const float r2 = static_cast<float>(context.properties().value("r2", 128u)) / 255.0f;
        const float g2 = static_cast<float>(context.properties().value("g2", 192u)) / 255.0f;
        const float r3 = static_cast<float>(context.properties().value("r3", 255u)) / 255.0f;
        const float g3 = static_cast<float>(context.properties().value("g3", 128u)) / 255.0f;
        if (auto r = context.commandBuffer().clearColorTexture(*tex.texture(), render::TextureLayout::TransferDestination,
                render::ColorValue{r2, g2, 160.0f / 255.0f, 1.0f}, {.baseMip = 1, .mipCount = 1, .baseLayer = 0, .layerCount = 1}); !r) {
            return r;
        }
        if (auto r = context.commandBuffer().clearColorTexture(*tex.texture(), render::TextureLayout::TransferDestination,
                render::ColorValue{r3, g3, 224.0f / 255.0f, 1.0f}, {.baseMip = 1, .mipCount = 1, .baseLayer = 1, .layerCount = 1}); !r) {
            return r;
        }
        auto srcSlice = staging_->slice({0, 16});
        auto dstSlice = done.buffer()->slice({0, 16});
        if (!srcSlice) { return render::makeError(srcSlice.error()); }
        if (!dstSlice) { return render::makeError(dstSlice.error()); }
        return context.commandBuffer().copyBuffer(*srcSlice, *dstSlice);
    }

private:
    std::unique_ptr<render::Buffer> staging_;
};

class ViewerSubresourceTexReadbackPass final : public render::UnsafePass {
public:
    static constexpr uint64_t kMip0LayerBytes = 64ull * 64ull * 4ull;
    static constexpr uint64_t kMip1LayerBytes = 32ull * 32ull * 4ull;
    static constexpr uint64_t kTotalBytes = kMip0LayerBytes * 2ull + kMip1LayerBytes * 2ull;

    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }
    render::QueueType queueType() const override { return render::QueueType::Graphics; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        auto& in = reflection.addTextureInput("tex", "Completed multi-mip/multi-layer texture");
        in.texture2D(64, 64).layers(2).transferRead();
        in.format = render::Format::RGBA8Unorm;
        reflection.addBufferInput("done", "Mip 1 completion token").transferRead();
        reflection.addBufferOutput("readback", "All subresources readback").buffer(kTotalBytes).transferWrite().hostReadback();
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::TextureHandle tex = context.inputTexture("tex");
        const render::BufferHandle out = context.outputBuffer("readback");
        if (!tex.valid() || !tex.texture() || !out.valid() || !out.buffer()) {
            return render::makeError(render::Error::InvalidArgument);
        }
        struct CopyPart { uint32_t mip; uint32_t layer; uint32_t dim; uint64_t offset; uint64_t bytes; };
        const std::array parts{
            CopyPart{0, 0, 64, 0, kMip0LayerBytes},
            CopyPart{0, 1, 64, kMip0LayerBytes, kMip0LayerBytes},
            CopyPart{1, 0, 32, kMip0LayerBytes * 2ull, kMip1LayerBytes},
            CopyPart{1, 1, 32, kMip0LayerBytes * 2ull + kMip1LayerBytes, kMip1LayerBytes},
        };
        for (const auto& part : parts) {
            auto slice = out.buffer()->slice({part.offset, part.bytes});
            if (!slice) { return render::makeError(slice.error()); }
            if (auto r = context.commandBuffer().copyTextureToBuffer({
                    .texture = tex.texture(),
                    .buffer = *slice,
                    .width = part.dim,
                    .height = part.dim,
                    .depth = 1,
                    .mipLevel = part.mip,
                    .baseLayer = part.layer,
                    .layerCount = 1,
                }); !r) {
                return r;
            }
        }
        return {};
    }
};

class ViewerSubsliceBufInitPass final : public render::UnsafePass {
public:
    static constexpr uint64_t kBufferBytes = 65536ull;
    static constexpr uint64_t kHalfBytes = 32768ull;

    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }
    render::QueueType queueType() const override { return render::QueueType::Graphics; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addBufferInput("after", "Optional lifetime predecessor").transferRead().setOptional(true);
        reflection.addBufferOutput("buf", "Transient slice-aliased buffer")
            .buffer(kBufferBytes)
            .transferWrite()
            .transient(render::RenderGraphInitialization::FullOverwrite)
            .byteRange(0, kHalfBytes);
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string&) override
    {
        if (!context.device) { return render::makeError(render::Error::InvalidArgument); }
        if (staging_) { return {}; }
        auto r = context.device->createBuffer({
            .size = kHalfBytes,
            .usage = render::BufferUsageBits::TransferSource,
            .memoryLocation = render::MemoryLocation::HostUpload,
        }).transform([&](auto v) { staging_ = std::move(v); });
        if (!r) { return r; }
        const uint32_t word = properties().value("word", 0xAA112233u);
        void* mapped = staging_->map();
        if (!mapped) { return render::makeError(render::Error::Failure); }
        auto* words = static_cast<uint32_t*>(mapped);
        std::fill_n(words, kHalfBytes / sizeof(uint32_t), word);
        staging_->unmap();
        staging_->flush();
        return {};
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::BufferHandle dst = context.outputBuffer("buf");
        if (!dst.valid() || !dst.buffer() || !staging_) { return render::makeError(render::Error::InvalidArgument); }
        auto srcSlice = staging_->slice({0, kHalfBytes});
        auto dstSlice = dst.buffer()->slice({0, kHalfBytes});
        if (!srcSlice) { return render::makeError(srcSlice.error()); }
        if (!dstSlice) { return render::makeError(dstSlice.error()); }
        return context.commandBuffer().copyBuffer(*srcSlice, *dstSlice);
    }

private:
    std::unique_ptr<render::Buffer> staging_;
};

class ViewerSubsliceBufTailPass final : public render::UnsafePass {
public:
    static constexpr uint64_t kBufferBytes = 65536ull;
    static constexpr uint64_t kHalfBytes = 32768ull;

    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }
    render::QueueType queueType() const override { return render::QueueType::Graphics; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addBufferInput("buf", "Transient buffer tail initializer")
            .buffer(kBufferBytes)
            .transferWrite()
            .byteRange(kHalfBytes, kHalfBytes);
        reflection.addBufferOutput("done", "Tail completion token").buffer(16).transferWrite();
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string&) override
    {
        if (!context.device) { return render::makeError(render::Error::InvalidArgument); }
        if (staging_) { return {}; }
        auto r = context.device->createBuffer({
            .size = kHalfBytes,
            .usage = render::BufferUsageBits::TransferSource,
            .memoryLocation = render::MemoryLocation::HostUpload,
        }).transform([&](auto v) { staging_ = std::move(v); });
        if (!r) { return r; }
        const uint32_t word = properties().value("word", 0xAA445566u);
        void* mapped = staging_->map();
        if (!mapped) { return render::makeError(render::Error::Failure); }
        auto* words = static_cast<uint32_t*>(mapped);
        std::fill_n(words, kHalfBytes / sizeof(uint32_t), word);
        staging_->unmap();
        staging_->flush();
        return {};
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::BufferHandle dst = context.inputBuffer("buf");
        const render::BufferHandle done = context.outputBuffer("done");
        if (!dst.valid() || !dst.buffer() || !done.valid() || !done.buffer() || !staging_) {
            return render::makeError(render::Error::InvalidArgument);
        }
        auto srcSlice = staging_->slice({0, kHalfBytes});
        auto dstSlice = dst.buffer()->slice({kHalfBytes, kHalfBytes});
        auto tokSrc = staging_->slice({0, 16});
        auto tokDst = done.buffer()->slice({0, 16});
        if (!srcSlice || !dstSlice || !tokSrc || !tokDst) { return render::makeError(render::Error::InvalidArgument); }
        if (auto r = context.commandBuffer().copyBuffer(*srcSlice, *dstSlice); !r) { return r; }
        return context.commandBuffer().copyBuffer(*tokSrc, *tokDst);
    }

private:
    std::unique_ptr<render::Buffer> staging_;
};

class ViewerSubsliceBufReadbackPass final : public render::UnsafePass {
public:
    static constexpr uint64_t kBufferBytes = 65536ull;

    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }
    render::QueueType queueType() const override { return render::QueueType::Graphics; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addBufferInput("buf", "Completed slice-aliased buffer").buffer(kBufferBytes).transferRead();
        reflection.addBufferInput("done", "Tail completion token").transferRead();
        reflection.addBufferOutput("readback", "Full buffer readback").buffer(kBufferBytes).transferWrite().hostReadback();
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::BufferHandle src = context.inputBuffer("buf");
        const render::BufferHandle dst = context.outputBuffer("readback");
        if (!src.valid() || !src.buffer() || !dst.valid() || !dst.buffer()) {
            return render::makeError(render::Error::InvalidArgument);
        }
        auto srcSlice = src.buffer()->slice({0, kBufferBytes});
        auto dstSlice = dst.buffer()->slice({0, kBufferBytes});
        if (!srcSlice || !dstSlice) { return render::makeError(render::Error::InvalidArgument); }
        return context.commandBuffer().copyBuffer(*srcSlice, *dstSlice);
    }
};

class RenderGraphViewerSubresourceAliasingTest final : public RHITest {
public:
    RenderGraphViewerSubresourceAliasingTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_execution_viewer_subresource_aliasing";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        static const bool r1 = registerRenderGraphPassType("ViewerSubresourceTexInitPass",
            "Viewer subresource texture mip 0 init", [] { return std::make_unique<ViewerSubresourceTexInitPass>(); });
        static const bool r2 = registerRenderGraphPassType("ViewerSubresourceTexMip1Pass",
            "Viewer subresource texture mip 1 init", [] { return std::make_unique<ViewerSubresourceTexMip1Pass>(); });
        static const bool r3 = registerRenderGraphPassType("ViewerSubresourceTexReadbackPass",
            "Viewer subresource texture readback", [] { return std::make_unique<ViewerSubresourceTexReadbackPass>(); });
        static const bool r4 = registerRenderGraphPassType("ViewerSubsliceBufInitPass",
            "Viewer subslice buffer first half init", [] { return std::make_unique<ViewerSubsliceBufInitPass>(); });
        static const bool r5 = registerRenderGraphPassType("ViewerSubsliceBufTailPass",
            "Viewer subslice buffer second half init", [] { return std::make_unique<ViewerSubsliceBufTailPass>(); });
        static const bool r6 = registerRenderGraphPassType("ViewerSubsliceBufReadbackPass",
            "Viewer subslice buffer readback", [] { return std::make_unique<ViewerSubsliceBufReadbackPass>(); });
        (void)r1; (void)r2; (void)r3; (void)r4; (void)r5; (void)r6;

        struct ValidationTracker {
            std::atomic_uint localCount{0};
            std::atomic_uint* harness = nullptr;
        } validation{.harness = context.validationMessageCount};

        DeviceDesc desc{
            .applicationName = "Viewer subresource aliasing memory summary",
            .enableValidation = context.enableValidation,
            .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true,
            .validationSink = {
                .callback = [](void* data, const ValidationMessage& message) noexcept {
                    auto* tracker = static_cast<ValidationTracker*>(data);
                    if (!tracker || !message.messageIdName) { return; }
                    if (std::strstr(message.messageIdName, "VUID-") != nullptr ||
                        std::strstr(message.messageIdName, "SYNC-") != nullptr) {
                        ++tracker->localCount;
                        if (tracker->harness) { ++*tracker->harness; }
                    }
                },
                .context = &validation,
            },
            .enableAsyncCompute = true,
        };
        vulkan::deviceExtensions(desc).preferUnifiedImageLayouts = false;
        std::unique_ptr<Device> device;
        auto created = createDevice(desc).transform([&](auto d) { device = std::move(d); });
        if (hasError(created, Error::Unsupported)) { return RHITestResult::skip("bindless device unavailable"); }
        if (!created) { return RHITestResult::fail("createDevice failed"); }

        RenderGraph graph;
        graph.setName("Execution viewer / subresource aliasing");
        graph.addNode("ViewerSubresourceTexInitPass", "WriteTexA0", {{"r0", 64u}, {"g0", 128u}, {"r1", 192u}, {"g1", 64u}});
        graph.addNode("ViewerSubresourceTexMip1Pass", "WriteTexA1", {{"r2", 128u}, {"g2", 192u}, {"r3", 255u}, {"g3", 128u}});
        graph.addNode("ViewerSubresourceTexReadbackPass", "ReadTexA");
        graph.addNode("ViewerSubresourceTexInitPass", "WriteTexB0", {{"r0", 255u}, {"g0", 64u}, {"r1", 64u}, {"g1", 255u}});
        graph.addNode("ViewerSubresourceTexMip1Pass", "WriteTexB1", {{"r2", 192u}, {"g2", 128u}, {"r3", 128u}, {"g3", 255u}});
        graph.addNode("ViewerSubresourceTexReadbackPass", "ReadTexB");

        graph.addEdge("WriteTexA0.tex", "WriteTexA1.tex");
        graph.addEdge("WriteTexA0.tex", "ReadTexA.tex");
        graph.addEdge("WriteTexA1.done", "ReadTexA.done");
        graph.addEdge("ReadTexA.readback", "WriteTexB0.after");
        graph.addEdge("WriteTexB0.tex", "WriteTexB1.tex");
        graph.addEdge("WriteTexB0.tex", "ReadTexB.tex");
        graph.addEdge("WriteTexB1.done", "ReadTexB.done");

        graph.addNode("ViewerSubsliceBufInitPass", "WriteBufA0", {{"word", 0xAA112233u}});
        graph.addNode("ViewerSubsliceBufTailPass", "WriteBufA1", {{"word", 0xAA445566u}});
        graph.addNode("ViewerSubsliceBufReadbackPass", "ReadBufA");
        graph.addNode("ViewerSubsliceBufInitPass", "WriteBufB0", {{"word", 0xBB112233u}});
        graph.addNode("ViewerSubsliceBufTailPass", "WriteBufB1", {{"word", 0xBB445566u}});
        graph.addNode("ViewerSubsliceBufReadbackPass", "ReadBufB");

        graph.addEdge("WriteBufA0.buf", "WriteBufA1.buf");
        graph.addEdge("WriteBufA0.buf", "ReadBufA.buf");
        graph.addEdge("WriteBufA1.done", "ReadBufA.done");
        graph.addEdge("ReadBufA.readback", "WriteBufB0.after");
        graph.addEdge("WriteBufB0.buf", "WriteBufB1.buf");
        graph.addEdge("WriteBufB0.buf", "ReadBufB.buf");
        graph.addEdge("WriteBufB1.done", "ReadBufB.done");

        graph.markOutput("ReadTexA.readback");
        graph.markOutput("ReadTexB.readback");
        graph.markOutput("ReadBufA.readback");
        graph.markOutput("ReadBufB.readback");

        RenderGraphExecutor executor;
        executor.setExecutionCaptureEnabled(true);
        RenderGraphCompileOptions compileOptions{
            .enableTextureAliasing = true,
            .enableBufferAliasing = true,
        };
        std::string log;
        if (!executor.compile(*device, graph, 64, 64, compileOptions, log)) {
            return RHITestResult::fail("subresource aliasing compile failed: " + log);
        }

        Queue* graphics = device->getQueue(QueueType::Graphics);
        Queue* compute = device->getQueue(QueueType::Compute);
        Queue* copy = device->getQueue(QueueType::Copy);
        if (!executor.execute({.graphicsQueue = graphics, .computeQueue = compute, .copyQueue = copy}) ||
            !executor.waitForSubmittedWork(5'000'000'000ull)) {
            return RHITestResult::fail("subresource aliasing execution failed");
        }

        const auto packRgba8 = [](uint32_t r, uint32_t g, uint32_t b, uint32_t a) -> uint32_t {
            return (r & 0xFFu) | ((g & 0xFFu) << 8) | ((b & 0xFFu) << 16) | ((a & 0xFFu) << 24);
        };
        std::string mismatchDetail;
        const auto verifyTexReadback = [&](std::string_view name, std::array<uint32_t, 4> expected) -> bool {
            auto* res = executor.outputResource(name);
            if (!res || !res->buffer) {
                mismatchDetail = std::string(name) + ": missing readback buffer";
                return false;
            }
            res->buffer->invalidate();
            const void* mapped = res->buffer->map();
            if (!mapped) {
                mismatchDetail = std::string(name) + ": failed to map readback buffer";
                return false;
            }
            const auto* bytes = static_cast<const uint8_t*>(mapped);
            const std::array<uint64_t, 4> offsets{
                0ull,
                ViewerSubresourceTexReadbackPass::kMip0LayerBytes,
                ViewerSubresourceTexReadbackPass::kMip0LayerBytes * 2ull,
                ViewerSubresourceTexReadbackPass::kMip0LayerBytes * 2ull + ViewerSubresourceTexReadbackPass::kMip1LayerBytes,
            };
            const std::array<uint64_t, 4> sizes{
                ViewerSubresourceTexReadbackPass::kMip0LayerBytes,
                ViewerSubresourceTexReadbackPass::kMip0LayerBytes,
                ViewerSubresourceTexReadbackPass::kMip1LayerBytes,
                ViewerSubresourceTexReadbackPass::kMip1LayerBytes,
            };
            bool ok = true;
            for (size_t part = 0; part < 4 && ok; ++part) {
                const auto* pixels = reinterpret_cast<const uint32_t*>(bytes + offsets[part]);
                const size_t count = static_cast<size_t>(sizes[part] / sizeof(uint32_t));
                for (size_t i = 0; i < count; ++i) {
                    if (pixels[i] != expected[part]) {
                        char buf[192]{};
                        std::snprintf(buf, sizeof(buf), "%.*s part=%zu pixel=%zu actual=0x%08X expected=0x%08X",
                            int(name.size()), name.data(), part, i, pixels[i], expected[part]);
                        mismatchDetail = buf;
                        ok = false;
                        break;
                    }
                }
            }
            res->buffer->unmap();
            return ok;
        };
        if (!verifyTexReadback("ReadTexA.readback", {
                packRgba8(64u, 128u, 32u, 255u), packRgba8(192u, 64u, 96u, 255u),
                packRgba8(128u, 192u, 160u, 255u), packRgba8(255u, 128u, 224u, 255u)}) ||
            !verifyTexReadback("ReadTexB.readback", {
                packRgba8(255u, 64u, 32u, 255u), packRgba8(64u, 255u, 96u, 255u),
                packRgba8(192u, 128u, 160u, 255u), packRgba8(128u, 255u, 224u, 255u)})) {
            return RHITestResult::fail("Subresource-aliased texture readback pixel mismatch: " + mismatchDetail);
        }

        const auto verifyBufReadback = [&](std::string_view name, uint32_t loWord, uint32_t hiWord) -> bool {
            auto* res = executor.outputResource(name);
            if (!res || !res->buffer) {
                mismatchDetail = std::string(name) + ": missing readback buffer";
                return false;
            }
            res->buffer->invalidate();
            const void* mapped = res->buffer->map();
            if (!mapped) {
                mismatchDetail = std::string(name) + ": failed to map readback buffer";
                return false;
            }
            const auto* words = static_cast<const uint32_t*>(mapped);
            const size_t halfWords = static_cast<size_t>(ViewerSubsliceBufInitPass::kHalfBytes / sizeof(uint32_t));
            bool ok = true;
            for (size_t i = 0; i < halfWords; ++i) {
                if (words[i] != loWord) {
                    char buf[192]{};
                    std::snprintf(buf, sizeof(buf), "%.*s half=0 word=%zu actual=0x%08X expected=0x%08X",
                        int(name.size()), name.data(), i, words[i], loWord);
                    mismatchDetail = buf;
                    ok = false;
                    break;
                }
                if (words[halfWords + i] != hiWord) {
                    char buf[192]{};
                    std::snprintf(buf, sizeof(buf), "%.*s half=1 word=%zu actual=0x%08X expected=0x%08X",
                        int(name.size()), name.data(), i, words[halfWords + i], hiWord);
                    mismatchDetail = buf;
                    ok = false;
                    break;
                }
            }
            res->buffer->unmap();
            return ok;
        };
        if (!verifyBufReadback("ReadBufA.readback", 0xAA112233u, 0xAA445566u) ||
            !verifyBufReadback("ReadBufB.readback", 0xBB112233u, 0xBB445566u)) {
            return RHITestResult::fail("Subslice-aliased buffer readback word mismatch: " + mismatchDetail);
        }

        const auto snap = executor.executionSnapshot();
        if (!snap || !snap->success) {
            return RHITestResult::fail("Missing or unsuccessful execution snapshot");
        }

        // Verify texture memory summary totals & slot breakdown against ground-truth RHI allocation size.
        const auto& tm = snap->textureMemory;
        auto independentTex = device->textureAllocationSize(TextureDesc{
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::TransferSource | TextureUsageBits::TransferDestination,
            .format = Format::RGBA8Unorm,
            .width = 64,
            .height = 64,
            .depth = 1,
            .mipCount = 2,
            .layerCount = 2,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
        });
        if (!independentTex) { return RHITestResult::fail("textureAllocationSize query failed"); }
        if (!tm.aliasingEnabled || !tm.complete || tm.textureCount != 2 || tm.transientTextureCount != 2 ||
            tm.eligibleTextureCount != 2 || tm.aliasedTextureCount != 2 || tm.aliasSlotCount != 1 ||
            tm.backingAllocationCount != 1 || tm.unknownTextureCount != 0 || tm.slots.size() != 1) {
            return RHITestResult::fail("Unexpected textureMemory summary counts with subresource aliasing");
        }
        const auto& texSlot = tm.slots[0];
        if (!texSlot.complete || texSlot.backingAllocationId == 0 ||
            texSlot.resources.size() != 2 ||
            texSlot.resources[0] != "WriteTexA0.tex" || texSlot.resources[1] != "WriteTexB0.tex" ||
            texSlot.logicalBytes != 2ull * *independentTex ||
            texSlot.backingBytes != tm.backingBytes ||
            texSlot.savedBytes == 0 ||
            texSlot.savedBytes != texSlot.logicalBytes - texSlot.backingBytes ||
            tm.logicalBytes != texSlot.logicalBytes ||
            tm.savedBytes != texSlot.savedBytes ||
            tm.overheadBytes != 0) {
            return RHITestResult::fail("Texture alias slot breakdown failed reconciliation");
        }

        // Verify both aliased textures in snapshot->resources share the exact backingAllocationId.
        uint64_t texABacking = 0;
        uint64_t texBBacking = 0;
        uint64_t bufABacking = 0;
        uint64_t bufBBacking = 0;
        for (const auto& res : snap->resources) {
            if (res.name == "WriteTexA0.tex") { texABacking = res.memory.backingAllocationId; }
            if (res.name == "WriteTexB0.tex") { texBBacking = res.memory.backingAllocationId; }
            if (res.name == "WriteBufA0.buf") { bufABacking = res.memory.backingAllocationId; }
            if (res.name == "WriteBufB0.buf") { bufBBacking = res.memory.backingAllocationId; }
        }
        if (texABacking == 0 || texABacking != texBBacking || texABacking != texSlot.backingAllocationId) {
            return RHITestResult::fail("Aliased multi-mip/layer textures do not share backingAllocationId in snapshot");
        }

        // Verify buffer memory summary totals & slot breakdown.
        const auto& bm = snap->bufferMemory;
        auto independentBuf = device->bufferAllocationSize(BufferDesc{
            .size = ViewerSubsliceBufInitPass::kBufferBytes,
            .usage = BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
        });
        if (!independentBuf) { return RHITestResult::fail("bufferAllocationSize query failed"); }
        if (!bm.aliasingEnabled || !bm.complete || bm.transientBufferCount != 2 ||
            bm.eligibleBufferCount != 2 || bm.aliasedBufferCount != 2 || bm.aliasSlotCount != 1 ||
            bm.unknownBufferCount != 0 || bm.slots.size() != 1) {
            return RHITestResult::fail("Unexpected bufferMemory summary counts with subslice aliasing");
        }
        const auto& bufSlot = bm.slots[0];
        if (!bufSlot.complete || bufSlot.backingAllocationId == 0 ||
            bufSlot.resources.size() != 2 ||
            bufSlot.resources[0] != "WriteBufA0.buf" || bufSlot.resources[1] != "WriteBufB0.buf" ||
            bufSlot.logicalBytes != 2ull * *independentBuf ||
            bufSlot.savedBytes == 0 ||
            bufSlot.savedBytes != bufSlot.logicalBytes - bufSlot.backingBytes ||
            bm.savedBytes != bufSlot.savedBytes ||
            bm.logicalBytes < bm.backingBytes ||
            bm.logicalBytes - bm.backingBytes != bm.savedBytes) {
            return RHITestResult::fail("Buffer alias slot breakdown failed reconciliation");
        }
        if (bufABacking == 0 || bufABacking != bufBBacking || bufABacking != bufSlot.backingAllocationId) {
            return RHITestResult::fail("Aliased subslice buffers do not share backingAllocationId in snapshot");
        }
        if (snap->graphManagedVramBytes != tm.backingBytes + bm.backingBytes) {
            return RHITestResult::fail("graphManagedVramBytes does not equal texture + buffer backing totals");
        }

        // Render Memory / Resources / Queues viewer tabs offscreen to verify UI summary rendering.
        editor::RenderGraphExecutionViewer viewer;
        viewer.update(snap);
        std::filesystem::create_directories(context.outputDirectory);
        ViewerUIContext ui(true);
        using Tab = editor::RenderGraphExecutionViewer::Tab;
        for (const auto& [tab, tag] : std::array{
                std::pair{Tab::Memory, "subresource_aliasing_memory"},
                std::pair{Tab::Resources, "subresource_aliasing_resources"}}) {
            const auto err = ui.save(viewer, tab, context.outputDirectory / (std::string("render_graph_viewer_") + tag + ".png"));
            if (!err.empty()) { return RHITestResult::fail(std::string(tag) + ": " + err); }
        }

        if (!device->waitIdle()) { return RHITestResult::fail("device->waitIdle failed"); }
        if (validation.localCount.load() != 0) {
            return RHITestResult::fail("Validation emitted " + std::to_string(validation.localCount.load()) + " VUIDs/SYNC messages");
        }
        return RHITestResult::pass("Subresource texture and subslice buffer aliasing readbacks, memory summary totals, slot breakdowns, and viewer rendering verified");
    }
};
METALLIC_REGISTER_RHI_TEST(RenderGraphViewerSubresourceAliasingTest);

} // namespace
} // namespace metallic::tests
