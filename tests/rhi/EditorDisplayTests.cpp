#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Render/Core/ImGuiDisplayShaders.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanNative.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenRadianceCacheStats.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Scene/SceneLighting.h"

#include <imgui.h>
#include <backends/imgui_impl_sdl3.h>
#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <thread>
#include <vector>

namespace metallic::tests {
namespace {

class EditorHDRCompositeTest final : public RHITest {
public:
    EditorHDRCompositeTest() { type = RHITestType::Rendering; name = "hdr_editor_imgui_composite"; }
    RHITestResult run(RHITestContext& context) override
    {
        std::unique_ptr<render::Device> ownedDevice;
        render::Device* devicePtr = nullptr;
        auto shared = metallic::tests::acquireSharedPreviewDevice(context.enableValidation, false);
        if (!shared) {
            return RHITestResult::skip(std::string("Bindless preview device unavailable: ") + render::resultToString(shared));
        }
        if (*shared != nullptr) {
            devicePtr = *shared;
        } else {
            auto created = render::createDevice(render::DeviceDesc{
                .applicationName = "EditorHDRCompositeTest",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
            });
            if (!created) {
                return render::hasError(created, render::Error::Unsupported)
                    ? RHITestResult::skip("Bindless descriptor heap is unsupported for HDR ImGui composite")
                    : RHITestResult::fail(std::string("Bindless device creation failed: ") + render::resultToString(created));
            }
            ownedDevice = std::move(*created);
            devicePtr = ownedDevice.get();
        }
        auto& device = *devicePtr;
        auto* graphicsQueuePtr = device.getQueue(render::QueueType::Graphics);
        if (graphicsQueuePtr == nullptr) {
            return RHITestResult::fail("Bindless device has no graphics queue");
        }
        auto& graphicsQueue = *graphicsQueuePtr;
        ImGui::CreateContext();
        struct UIScope {
            render::Device& device;
            render::vulkan::VulkanImGuiBackend display;
            ~UIScope()
            {
                (void)device.waitIdle();
                display.shutdown();
                ImGui::DestroyContext();
            }
        } ui{device};
        auto& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = ImVec2(32, 32);
        io.DeltaTime = 1.0f / 60.0f;
        const render::vulkan::ImGuiDisplayDesc displayDesc{
            .colorFormat = render::Format::RGBA16Sfloat,
            .pqOutputFormat = render::Format::A2B10G10R10UnormPack32};
        if (!ui.display.init(device, graphicsQueue, displayDesc, render::imGuiDisplayShaders())) {
            return RHITestResult::fail("HDR ImGui initialization failed");
        }
        ui.display.shutdown();
        if (!ui.display.init(device, graphicsQueue, displayDesc, render::imGuiDisplayShaders())) {
            return RHITestResult::fail("HDR ImGui cached initialization failed");
        }
        if (!render::ShaderRegistry::instance().flushPipelineCaches(device)) {
            return RHITestResult::fail("HDR ImGui cache flush failed");
        }
        auto cacheStats = render::ShaderRegistry::instance().pipelineCacheStats(device);
        bool editorCacheHit = false;
        bool outputCacheHit = false;
        if (cacheStats) {
            for (const auto& group : *cacheStats) {
                if (group.group.starts_with("ShaderRegistry-EditorDisplay-") && group.cache.hitCount >= 2 &&
                    group.cache.backendDataSize > 0) { editorCacheHit = true; }
                if (group.group.starts_with("ShaderRegistry-EditorOutput-") && group.cache.hitCount >= 1 &&
                    group.cache.backendDataSize > 0) { outputCacheHit = true; }
            }
        }
        if (!editorCacheHit) { return RHITestResult::fail("HDR ImGui bypassed the Registry's persistent native cache"); }
        if (!outputCacheHit) { return RHITestResult::fail("HDR output bypassed the Registry's persistent DR cache"); }
        std::unique_ptr<render::Texture> output, source;
        std::unique_ptr<render::TextureView> outputView, sourceView;
        std::unique_ptr<render::Buffer> readback;
        std::unique_ptr<render::CommandPool> pool;
        std::unique_ptr<render::CommandBuffer> commands;
        std::unique_ptr<render::Fence> fence;
        const render::TextureDesc texture{.usage = render::TextureUsageBits::ColorAttachment |
                render::TextureUsageBits::Sampled | render::TextureUsageBits::TransferSource,
            .format = render::Format::RGBA16Sfloat, .width = 32, .height = 32};
        if (!device.createTexture(texture).transform([&](auto rhiValue) { output = std::move(rhiValue); }) || !device.createTexture(texture).transform([&](auto rhiValue) { source = std::move(rhiValue); }) ||
            !device.createTextureView(*output, {}).transform([&](auto rhiValue) { outputView = std::move(rhiValue); }) || !device.createTextureView(*source, {}).transform([&](auto rhiValue) { sourceView = std::move(rhiValue); }) ||
            !device.createBuffer({.size = 32 * 32 * 8, .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback}).transform([&](auto rhiValue) { readback = std::move(rhiValue); }) ||
            !device.createCommandPool(graphicsQueue).transform([&](auto rhiValue) { pool = std::move(rhiValue); }) || !pool->createCommandBuffer().transform([&](auto rhiValue) { commands = std::move(rhiValue); }) ||
            !device.createFence(false).transform([&](auto rhiValue) { fence = std::move(rhiValue); }) || !commands->begin()) {
            return RHITestResult::fail("HDR ImGui fixture allocation failed");
        }
        render::TextureBarrierDesc barriers[] = {
            {
                .texture = source.get(),
                .oldLayout = render::TextureLayout::Undefined,
                .newLayout = render::TextureLayout::ColorAttachment,
                .before = {},
                .after = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite},
            },
            {
                .texture = output.get(),
                .oldLayout = render::TextureLayout::Undefined,
                .newLayout = render::TextureLayout::ColorAttachment,
                .before = {},
                .after = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite},
            },
        };
        if (auto commandResult = commands->synchronize({.textures = {barriers, 2}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        render::RenderingAttachmentDesc attachment{.view = sourceView.get(), .layout = render::TextureLayout::ColorAttachment,
            .loadOp = render::LoadOp::Clear, .storeOp = render::StoreOp::Store, .clearColor = {12.5f, 5.0f, 1.0f, 1.0f}};
        if (auto commandResult = commands->beginRendering({.renderArea = {0, 0, 32, 32}, .colorAttachments = {&attachment, 1}}); !commandResult) { return RHITestResult::fail(std::string("beginRendering failed: ") + render::resultToString(commandResult)); }
        commands->endRendering();
        render::TextureBarrierDesc readable{
            .texture = source.get(),
            .oldLayout = render::TextureLayout::ColorAttachment,
            .newLayout = render::TextureLayout::ShaderRead,
            .before = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite},
            .after = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead},
        };
        if (auto commandResult = commands->synchronize({.textures = {&readable, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        auto registered = ui.display.addTexture(*sourceView);
        if (!registered) { return RHITestResult::fail("ImGui texture registration failed"); }
        const auto descriptor = *registered;
        // Registration owns the original native view and image, independent of Editor ownership.
        sourceView.reset();
        source.reset();
        if (!ui.display.newFrame()) { return RHITestResult::fail("ImGui NewFrame failed"); }
        ImGui::NewFrame();
        auto* list = ImGui::GetBackgroundDrawList();
        list->AddRectFilled(ImVec2(0, 0), ImVec2(32, 16), IM_COL32_WHITE);
        ui.display.beginScRgbImage(*list, ImGui::GetMainViewport());
        list->AddImage(static_cast<ImTextureID>(descriptor), ImVec2(0, 16), ImVec2(32, 32));
        list->AddCallback(ImDrawCallback_ResetRenderState, nullptr);
        // Verify reset restores UI transfer/brightness after the HDR viewport.
        list->AddRectFilled(ImVec2(24, 24), ImVec2(32, 32), IM_COL32(128, 128, 128, 255));
        list->AddRectFilled(ImVec2(16, 24), ImVec2(24, 32), IM_COL32(255, 255, 255, 128));
        list->AddRectFilled(ImVec2(0, 0), ImVec2(4, 4), IM_COL32_BLACK);
        ImGui::Render();
        attachment.view = outputView.get();
        attachment.clearColor = {0, 0, 0, 1};
        if (auto commandResult = commands->beginRendering({.renderArea = {0, 0, 32, 32}, .colorAttachments = {&attachment, 1}}); !commandResult) { return RHITestResult::fail(std::string("beginRendering failed: ") + render::resultToString(commandResult)); }
        if (!ui.display.render(*commands)) { return RHITestResult::fail("ImGui rendering failed"); }
        // Removal cannot free a descriptor/view still referenced by the recording.
        ui.display.removeTexture(descriptor);
        commands->endRendering();
        render::TextureBarrierDesc toReadback{
            .texture = output.get(),
            .oldLayout = render::TextureLayout::ColorAttachment,
            .newLayout = render::TextureLayout::TransferSource,
            .before = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite},
            .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
        };
        if (auto commandResult = commands->synchronize({.textures = {&toReadback, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = (readback.get())->slice().and_then([&](const auto& bufferSlice) { return commands->copyTextureToBuffer({.texture = output.get(), .buffer = bufferSlice, .width = 32, .height = 32}); }); !commandResult) { return RHITestResult::fail(std::string("copyTextureToBuffer failed: ") + render::resultToString(commandResult)); }
        render::CommandBuffer* command = commands.get();
        if (!commands->end() || !graphicsQueue.submit({
            .commandBuffers = {&command, 1},
            .signalFence = fence.get(),
        }) || !fence->wait()) { return RHITestResult::fail("HDR ImGui submit failed"); }
        readback->invalidate();
        const auto* pixels = static_cast<const uint16_t*>(readback->map());
        if (!pixels) { return RHITestResult::fail("HDR ImGui readback failed"); }
        auto channel = [&](uint32_t x, uint32_t y, uint32_t c) {
            const uint16_t v = pixels[(y * 32 + x) * 4 + c];
            return std::ldexp(float((v & 1023) + 1024), int((v >> 10) & 31) - 25);
        };
        auto near = [](float a, float b) { return std::isfinite(a) && std::abs(a - b) < 0.015f; };
        const bool correct = near(channel(8, 8, 0), 203.0f / 80.0f) &&
            near(channel(8, 24, 0), 12.5f) && near(channel(8, 24, 1), 5.0f) &&
            near(channel(8, 24, 2), 1.0f) && near(channel(8, 24, 3), 1.0f) &&
            near(channel(28, 28, 0), std::pow((128.0f / 255.0f + 0.055f) / 1.055f, 2.4f) * 203.0f / 80.0f);
        readback->unmap();
        if (!correct) { return RHITestResult::fail("ImGui clipped HDR, applied gamma twice, or failed to restore UI brightness"); }

        std::unique_ptr<render::Texture> pq;
        std::unique_ptr<render::TextureView> pqView;
        auto pqDesc = texture;
        pqDesc.format = render::Format::A2B10G10R10UnormPack32;
        if (!device.createTexture(pqDesc).transform([&](auto value) { pq = std::move(value); }) ||
            !device.createTextureView(*pq, {}).transform([&](auto value) { pqView = std::move(value); }) ||
            !pool->reset() || !fence->reset() || !commands->begin()) {
            return RHITestResult::fail("PQ fixture allocation failed");
        }
        const render::TextureBarrierDesc encodeBarriers[] = {
            {.texture = output.get(), .oldLayout = render::TextureLayout::TransferSource,
                .newLayout = render::TextureLayout::ShaderRead,
                .before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                .after = {render::PipelineStageBits::FragmentShader, render::AccessBits::ShaderRead}},
            {.texture = pq.get(), .oldLayout = render::TextureLayout::Undefined,
                .newLayout = render::TextureLayout::ColorAttachment,
                .after = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorWrite}},
        };
        if (!commands->synchronize({.textures = encodeBarriers})) { return RHITestResult::fail("PQ barriers failed"); }
        attachment.view = pqView.get();
        if (!commands->beginRendering({.renderArea = {0, 0, 32, 32}, .colorAttachments = {&attachment, 1}})) {
            return RHITestResult::fail("PQ rendering failed");
        }
        if (!render::encodeEditorHDR10(ui.display, device, *commands, *outputView, 32, 32)) {
            return RHITestResult::fail("PQ encoding failed");
        }
        // The recording's DR lease must keep the source alive through submission.
        outputView.reset();
        output.reset();
        commands->endRendering();
        toReadback.texture = pq.get();
        if (!commands->synchronize({.textures = {&toReadback, 1}})) { return RHITestResult::fail("PQ readback barrier failed"); }
        if (auto commandResult = (readback.get())->slice().and_then([&](const auto& bufferSlice) { return commands->copyTextureToBuffer({.texture = pq.get(), .buffer = bufferSlice, .width = 32, .height = 32}); }); !commandResult) { return RHITestResult::fail(std::string("copyTextureToBuffer failed: ") + render::resultToString(commandResult)); }
        if (!commands->end() || !graphicsQueue.submit({.commandBuffers = {&command, 1},
                .signalFence = fence.get()}) || !fence->wait()) { return RHITestResult::fail("PQ submit failed"); }
        readback->invalidate();
        const auto* packed = static_cast<const uint32_t*>(readback->map());
        if (!packed) { return RHITestResult::fail("PQ readback failed"); }
        // Independent CPU reference in absolute nits, including 10-bit quantization.
        auto pqCode = [](double nits) {
            const double p = std::pow(nits / 10000.0, 2610.0 / 16384.0);
            return int(std::lround(1023.0 * std::pow((3424.0 / 4096.0 + 2413.0 / 128.0 * p) /
                (1.0 + 2392.0 / 128.0 * p), 2523.0 / 32.0)));
        };
        auto check = [&](uint32_t x, uint32_t y, double r, double g, double b) {
            const uint32_t pixel = packed[y * 32 + x];
            const double nits[] = {0.627403896 * r + 0.329283038 * g + 0.043313066 * b,
                0.069097289 * r + 0.919540395 * g + 0.011362316 * b,
                0.016391439 * r + 0.088013308 * g + 0.895595253 * b};
            for (uint32_t c = 0; c < 3; ++c) {
                if (std::abs(int((pixel >> (10 * c)) & 1023) - pqCode(nits[c])) > 1) { return false; }
            }
            return (pixel >> 30) == 3;
        };
        const double alpha = 128.0 / 255.0;
        const bool pqCorrect = check(1, 1, 0, 0, 0) && check(8, 8, 203, 203, 203) &&
            check(8, 24, 1000, 400, 80) &&
            check(20, 28, 203 * alpha + 1000 * (1 - alpha), 203 * alpha + 400 * (1 - alpha),
                203 * alpha + 80 * (1 - alpha));
        readback->unmap();
        return pqCorrect ? RHITestResult::pass("FP16 UI composition, linear alpha blending, BT.2020/PQ and RGB10A2 pixels verified") :
            RHITestResult::fail("HDR10 conversion, absolute luminance or linear UI blending mismatch");
    }
};

METALLIC_REGISTER_RHI_TEST(EditorHDRCompositeTest);

class ImGuiPlatformQueueTest final : public RHITest {
public:
    ImGuiPlatformQueueTest() { type = RHITestType::Rendering; name = "imgui_platform_windows_concurrent_submit"; }
    RHITestResult run(RHITestContext& context) override
    {
        auto* window = SDL_CreateWindow("ImGui queue regression", 64, 64, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN);
        if (!window) { return RHITestResult::fail(SDL_GetError()); }
        ImGui::CreateContext();
        struct Cleanup {
            SDL_Window* window;
            render::vulkan::VulkanImGuiBackend backend;
            bool platform = false;
            ~Cleanup()
            {
                backend.shutdown();
                if (platform) { ImGui_ImplSDL3_Shutdown(); }
                ImGui::DestroyContext();
                SDL_DestroyWindow(window);
            }
        } cleanup{window};
        auto& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;
        io.ConfigViewportsNoAutoMerge = true;
        cleanup.platform = ImGui_ImplSDL3_InitForVulkan(window);
        if (!cleanup.platform || !cleanup.backend.init(context.device, context.graphicsQueue,
                {.colorFormat = render::Format::BGRA8Unorm, .hdr = false}, render::imGuiDisplayShaders())) {
            return RHITestResult::fail("ImGui platform fixture initialization failed");
        }
        std::atomic_uint submits{0};
        std::atomic_bool failed{false};
        std::jthread worker([&](std::stop_token stop) {
            while (!stop.stop_requested()) {
                if (!context.graphicsQueue.submit({})) { failed = true; break; }
                ++submits;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
        bool detached = false;
        for (uint32_t frame = 0; frame < 3; ++frame) {
            SDL_PumpEvents();
            if (!cleanup.backend.newFrame()) { return RHITestResult::fail("ImGui platform NewFrame failed"); }
            ImGui_ImplSDL3_NewFrame();
            ImGui::NewFrame();
            ImGui::SetNextWindowPos(ImVec2(100, 100));
            ImGui::SetNextWindowSize(ImVec2(128, 64));
            ImGui::Begin("Detached queue regression", nullptr, ImGuiWindowFlags_NoSavedSettings);
            ImGui::TextUnformatted("Concurrent RHI submission");
            ImGui::End();
            ImGui::Render();
            if (!cleanup.backend.renderPlatformWindows()) { return RHITestResult::fail("ImGui platform submit/present failed"); }
            detached |= ImGui::GetPlatformIO().Viewports.Size > 1;
        }
        worker.request_stop();
        worker.join();
        if (!context.graphicsQueue.waitIdle() || failed || !submits || !detached) {
            return RHITestResult::fail("Detached viewport or concurrent RHI submissions were not exercised");
        }
        return RHITestResult::pass("Detached viewport submit/present/font upload with concurrent RHI queue submission");
    }
};
METALLIC_REGISTER_RHI_TEST(ImGuiPlatformQueueTest);

class LumenVisualizeVZ1ToVZ4Test final : public RHITest {
public:
    LumenVisualizeVZ1ToVZ4Test() { type = RHITestType::Rendering; name = "lumen_visualize_vz1_vz2_vz4"; }

    RHITestResult run(RHITestContext& context) override
    {
        const auto root = std::filesystem::path(PROJECT_SOURCE_DIR);
        const auto scenePath = root / "Asset/Lumen/CornellBox.metallic_scene.json";
        const auto graphPath = root / "Pipelines/Samples/lumen_cornell_box.metallic_graph.json";
        if (!std::filesystem::exists(scenePath) || !std::filesystem::exists(graphPath)) {
            return RHITestResult::skip("Missing CornellBox scene or lumen_cornell_box graph");
        }

        render::RenderGraphPreviewRenderer preview;
        const auto init = metallic::tests::initializeSharedPreview(preview, context.enableValidation);
        if (render::hasError(init, render::Error::Unsupported)) {
            return RHITestResult::skip("Lumen visualize test requires bindless graphics support");
        }
        if (!init) {
            return RHITestResult::fail(std::string("Shared preview initialization failed: ") + render::resultToString(init));
        }
        const auto& caps = preview.device()->capabilities();
        if (!caps.bindlessDescriptorHeap || !caps.meshShader || !caps.taskShader || !caps.shaderStorageImageExtendedFormats) {
            return RHITestResult::skip("Lumen visualize test requires bindless mesh/task shader and extended storage formats");
        }

        scene::SceneDocument document;
        if (!document.load(scenePath)) {
            return RHITestResult::fail("Failed to load CornellBox scene: " + document.lastLoadResult().error);
        }
        // Give the interior blocks a known emissive signal so cardEmissiveView is cleanly
        // exercised alongside non-emissive walls from the canonical Cornell Box view.
        bool updatedBlockEmissive = false;
        for (size_t matIndex = 0; matIndex < document.materials().size(); ++matIndex) {
            if (document.materials()[matIndex].name == "Neutral Block") {
                auto blockMat = document.materials()[matIndex];
                blockMat.emissiveFactor = float3(0.9f, 0.45f, 0.15f);
                if (!document.setMaterialProperties(static_cast<int32_t>(matIndex), blockMat)) {
                    return RHITestResult::fail("Failed to configure Neutral Block emissive material");
                }
                updatedBlockEmissive = true;
                break;
            }
        }
        if (!updatedBlockEmissive) {
            return RHITestResult::fail("Missing Neutral Block material in CornellBox scene");
        }
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        scene::PunctualLight pointLight;
        pointLight.name = "VZ1 Direct Light";
        pointLight.properties.type = "point";
        pointLight.properties.intensity = 10.0;
        pointLight.properties.intensityUnit = scene::LightUnit::Candela;
        pointLight.properties.range = 10.0;
        pointLight.position = float3(0.0f, 1.75f, 0.0f);
        lighting.lights.push_back(pointLight);
        if (!preview.setLighting(std::move(lighting))) {
            return RHITestResult::fail("Failed to configure direct test light");
        }

        render::RenderGraph graph;
        std::string error;
        if (!render::loadRenderGraphFromFile(graphPath, graph, error)) {
            return RHITestResult::fail("Failed to load lumen_cornell_box graph: " + error);
        }

        constexpr uint32_t kWidth = 192u;
        constexpr uint32_t kHeight = 112u;
        render::RenderView view;
        if (!view.setCameraProperties(graph.viewProperties().at("camera")) ||
            !view.setRenderResolution(kWidth, kHeight)) {
            return RHITestResult::fail("Failed to configure Cornell Box RenderView");
        }
        view.setTemporalJitter(false);
        preview.bindRenderView(&view);

        // 1. Verify backward compatibility with no new optional VZ-1/VZ-4 edges connected.
        graph.markOutput("LumenSceneDebug.scene");
        graph.markOutput("LumenSceneDebug.overview");
        graph.markOutput("LumenProbeDebug.placement");
        graph.markOutput("LumenProbeDebug.probeTraceOverlay");
        if (!preview.render(graph, kWidth, kHeight, "LumenSceneDebug.overview", false)) {
            return RHITestResult::fail("Backward-compatible Lumen visualize render failed: " + preview.lastLog());
        }

        // 2. Wire optional VZ-1 Surface Cache / Radiosity inputs and optional VZ-4 3D trace inputs.
        if (!graph.addEdge("Radiosity.indirectIrradiance", "LumenSceneDebug.cardIndirect") ||
            !graph.addEdge("SurfaceCache.albedo", "LumenSceneDebug.cardAlbedo") ||
            !graph.addEdge("SurfaceCache.directIrradiance", "LumenSceneDebug.cardDirectIrradiance") ||
            !graph.addEdge("SurfaceCache.emissive", "LumenSceneDebug.cardEmissive") ||
            !graph.addEdge("Deferred.lumenPosition", "LumenProbeDebug.position") ||
            !graph.addEdge("Deferred.lumenNormal", "LumenProbeDebug.normal") ||
            !graph.addEdge("VBuffer.depth", "LumenProbeDebug.sceneDepth")) {
            return RHITestResult::fail("Failed to wire optional VZ-1 / VZ-4 edges");
        }
        auto* gatherNode = graph.findNode("Gather");
        auto* probeDebugNode = graph.findNode("LumenProbeDebug");
        if (gatherNode == nullptr || probeDebugNode == nullptr) {
            return RHITestResult::fail("Missing Gather or LumenProbeDebug node in lumen_cornell_box graph");
        }
        auto gatherProps = gatherNode->properties;
        gatherProps["probeTraceReadback"] = {5, 3, 1, 1};
        graph.setNodeProperties(gatherNode->id, std::move(gatherProps));
        if (!graph.addEdge("Gather.probeTraceReadback", "LumenProbeDebug.probeTraceReadback")) {
            return RHITestResult::fail("Failed to wire Gather.probeTraceReadback -> LumenProbeDebug.probeTraceReadback");
        }
        graph.setNodeRuntimeProperty(probeDebugNode->id, "cursorTileX", 5);
        graph.setNodeRuntimeProperty(probeDebugNode->id, "cursorTileY", 3);
        graph.setNodeRuntimeProperty(probeDebugNode->id, "probeTraceReadbackTiles",
            render::RenderGraphProperties::array({5, 3, 1, 1}));
        graph.setNodeRuntimeProperty(probeDebugNode->id, "lockTraces", false);

        for (const char* output : {
                "LumenSceneDebug.geometryNormals",
                "LumenSceneDebug.surfaceCache",
                "LumenSceneDebug.radiosityNumFrames",
                "LumenSceneDebug.cardAlbedoView",
                "LumenSceneDebug.cardDirectView",
                "LumenSceneDebug.cardEmissiveView",
                "Temporal.color",
            }) {
            graph.markOutput(output);
        }

        // Render two frames so Radiosity accumulates > 1 frame.
        if (!preview.render(graph, kWidth, kHeight, "LumenSceneDebug.overview", false) ||
            !preview.render(graph, kWidth, kHeight, "LumenSceneDebug.overview", false)) {
            return RHITestResult::fail("VZ-1/VZ-2/VZ-4 multi-frame render failed: " + preview.lastLog());
        }

        const std::array<std::string_view, 9> readbackNames{
            "LumenSceneDebug.geometryNormals",
            "LumenSceneDebug.radiosityNumFrames",
            "LumenSceneDebug.cardAlbedoView",
            "LumenSceneDebug.cardDirectView",
            "LumenSceneDebug.cardEmissiveView",
            "LumenSceneDebug.overview",
            "LumenProbeDebug.probeTraceOverlay",
            "Temporal.color",
            "LumenSceneDebug.surfaceCache",
        };
        std::vector<std::vector<std::byte>> readbackData;
        std::vector<render::Format> readbackFormats;
        if (auto r = preview.readbackOutputs(readbackNames, readbackData, &readbackFormats); !r) {
            return RHITestResult::fail("readbackOutputs failed: " + std::string(render::resultToString(r)));
        }
        const size_t pixelCount = size_t(kWidth) * kHeight;
        if (readbackData[0].size() != pixelCount * 8u ||
            readbackData[1].size() != pixelCount * 4u ||
            readbackData[2].size() != pixelCount * 4u ||
            readbackData[3].size() != pixelCount * 8u ||
            readbackData[4].size() != pixelCount * 8u ||
            readbackData[5].size() != pixelCount * 4u ||
            readbackData[6].size() != pixelCount * 8u ||
            readbackData[7].size() != pixelCount * 16u ||
            readbackData[8].size() != pixelCount * 8u) {
            return RHITestResult::fail("Unexpected readback extent for VZ-1/VZ-2/VZ-4 outputs (expected " +
                std::to_string(kWidth) + "x" + std::to_string(kHeight) + ", got bytes=" +
                std::to_string(readbackData[0].size()) + ")");
        }

        const auto halfToFloat = [](uint16_t h) -> float {
            const uint32_t exp = (h >> 10u) & 31u;
            const uint32_t mant = h & 1023u;
            const float sign = (h & 0x8000u) ? -1.0f : 1.0f;
            if (exp == 0u) { return sign * float(mant) * 0x1p-24f; }
            if (exp == 31u) { return 0.0f; }
            return sign * std::ldexp(float(mant + 1024u), int(exp) - 25);
        };
        const auto loadRGBA8 = [](const std::vector<std::byte>& bytes, uint32_t x, uint32_t y) -> std::array<float, 4> {
            const size_t base = (size_t(y) * kWidth + x) * 4u;
            return {
                float(std::to_integer<uint8_t>(bytes[base + 0])) / 255.0f,
                float(std::to_integer<uint8_t>(bytes[base + 1])) / 255.0f,
                float(std::to_integer<uint8_t>(bytes[base + 2])) / 255.0f,
                float(std::to_integer<uint8_t>(bytes[base + 3])) / 255.0f,
            };
        };
        const auto loadRGBA16F = [&](const std::vector<std::byte>& bytes, uint32_t x, uint32_t y) -> std::array<float, 4> {
            uint16_t raw[4]{};
            std::memcpy(raw, bytes.data() + (size_t(y) * kWidth + x) * 8u, sizeof(raw));
            return {halfToFloat(raw[0]), halfToFloat(raw[1]), halfToFloat(raw[2]), halfToFloat(raw[3])};
        };
        const auto loadRGBA32F = [](const std::vector<std::byte>& bytes, uint32_t x, uint32_t y) -> std::array<float, 4> {
            float raw[4]{};
            std::memcpy(raw, bytes.data() + (size_t(y) * kWidth + x) * 16u, sizeof(raw));
            return {raw[0], raw[1], raw[2], raw[3]};
        };

        // Check bRayHit sky separation at a missed corner pixel (0, 0).
        const auto skyNormal = loadRGBA16F(readbackData[0], 0u, 0u);
        if (skyNormal[0] != 0.0f || skyNormal[1] != 0.0f || skyNormal[2] != 0.0f) {
            return RHITestResult::fail("Expected corner pixel (0, 0) to miss Cornell Box geometry");
        }
        {
            const auto skyRad = loadRGBA8(readbackData[1], 0u, 0u);
            const auto skyAlb = loadRGBA8(readbackData[2], 0u, 0u);
            const auto skyDir = loadRGBA16F(readbackData[3], 0u, 0u);
            const auto skyEmi = loadRGBA16F(readbackData[4], 0u, 0u);
            const bool skyClean =
                skyRad[0] == 0.0f && skyRad[1] == 0.0f && skyRad[2] == 0.0f &&
                skyAlb[0] == 0.0f && skyAlb[1] == 0.0f && skyAlb[2] == 0.0f &&
                skyDir[0] == 0.0f && skyDir[1] == 0.0f && skyDir[2] == 0.0f &&
                skyEmi[0] == 0.0f && skyEmi[1] == 0.0f && skyEmi[2] == 0.0f;
            if (!skyClean) {
                return RHITestResult::fail("VZ-1 sky separation failed: missed ray received attribute encoding");
            }
        }

        // Check VZ-1 Mode 24 radiosityNumFrames + attribute views have real signal across hits.
        uint32_t radiosityHitPixels = 0u;
        uint32_t albedoHitPixels = 0u;
        uint32_t directHitPixels = 0u;
        uint32_t emissiveHitPixels = 0u;
        uint32_t nonEmissiveAlbedoPixels = 0u;
        for (uint32_t y = 0u; y < kHeight; ++y) {
            for (uint32_t x = 0u; x < kWidth; ++x) {
                const auto rad = loadRGBA8(readbackData[1], x, y);
                if (rad[0] > 0.1f && std::abs(rad[0] - rad[1]) < 0.02f && std::abs(rad[1] - rad[2]) < 0.02f) {
                    ++radiosityHitPixels;
                }
                const auto alb = loadRGBA8(readbackData[2], x, y);
                const bool hasAlbedo = alb[0] + alb[1] + alb[2] > 0.15f;
                if (hasAlbedo) { ++albedoHitPixels; }
                const auto dir = loadRGBA16F(readbackData[3], x, y);
                if (dir[0] + dir[1] + dir[2] > 0.05f) { ++directHitPixels; }
                const auto emi = loadRGBA16F(readbackData[4], x, y);
                const float emiSum = emi[0] + emi[1] + emi[2];
                if (emiSum > 0.1f) { ++emissiveHitPixels; }
                else if (hasAlbedo && emiSum < 0.01f) { ++nonEmissiveAlbedoPixels; }
            }
        }
        if (radiosityHitPixels < 100u || albedoHitPixels < 100u || directHitPixels < 100u ||
            emissiveHitPixels < 20u || nonEmissiveAlbedoPixels < 100u) {
            return RHITestResult::fail("VZ-1 outputs missing expected signal (radiosity=" +
                std::to_string(radiosityHitPixels) + ", albedo=" + std::to_string(albedoHitPixels) +
                ", direct=" + std::to_string(directHitPixels) + ", emissive=" + std::to_string(emissiveHitPixels) +
                ", nonEmissiveAlbedo=" + std::to_string(nonEmissiveAlbedoPixels) + ")");
        }

        // Check VZ-2 3-Tile overview has non-zero content in all 3 horizontal tiles.
        constexpr uint32_t kTileMargin = 4u;
        constexpr uint32_t kTileW = (kWidth - kTileMargin * 4u) / 3u;
        constexpr uint32_t kTileH = (kHeight - kTileMargin * 4u) / 3u;
        for (uint32_t tile = 0u; tile < 3u; ++tile) {
            const uint32_t x0 = tile * kTileW + (tile + 1u) * kTileMargin;
            uint32_t lit = 0u;
            for (uint32_t y = kTileMargin + 4u; y < kTileMargin + kTileH - 4u; ++y) {
                for (uint32_t x = x0 + 4u; x < x0 + kTileW - 4u; ++x) {
                    const auto px = loadRGBA8(readbackData[5], x, y);
                    if (px[0] + px[1] + px[2] > 0.08f) { ++lit; }
                }
            }
            if (lit < 20u) {
                return RHITestResult::fail("VZ-2 3-Tile overview tile " + std::to_string(tile) + " was empty");
            }
        }

        // Check VZ-4 depth-tested 3D probe trace overlay drew rays over Temporal.color.
        const auto countOverlayDiffPixels = [&](const std::vector<std::byte>& overlayBytes,
            const std::vector<std::byte>& sceneBytes) -> uint32_t {
            uint32_t count = 0u;
            for (uint32_t y = 0u; y < kHeight; ++y) {
                for (uint32_t x = 0u; x < kWidth; ++x) {
                    const auto ov = loadRGBA16F(overlayBytes, x, y);
                    const auto sc = loadRGBA32F(sceneBytes, x, y);
                    if (std::abs(ov[0] - sc[0]) + std::abs(ov[1] - sc[1]) + std::abs(ov[2] - sc[2]) > 0.05f) {
                        ++count;
                    }
                }
            }
            return count;
        };
        const uint32_t liveRayPixels = countOverlayDiffPixels(readbackData[6], readbackData[7]);
        if (liveRayPixels < 20u) {
            return RHITestResult::fail("VZ-4 3D probe trace overlay drew too few ray pixels (" +
                std::to_string(liveRayPixels) + ")");
        }

        // Check VZ-4 lockTraces (IsDrawLocked) preserves frozen rays even after moving cursor to an empty sky tile.
        graph.setNodeRuntimeProperty(probeDebugNode->id, "lockTraces", true);
        graph.setNodeRuntimeProperty(probeDebugNode->id, "cursorTileX", 0);
        graph.setNodeRuntimeProperty(probeDebugNode->id, "cursorTileY", 0);
        if (!preview.render(graph, kWidth, kHeight, "LumenSceneDebug.overview", false)) {
            return RHITestResult::fail("VZ-4 locked-frame render failed: " + preview.lastLog());
        }
        std::vector<std::vector<std::byte>> lockedData;
        const std::array<std::string_view, 2> lockedNames{"LumenProbeDebug.probeTraceOverlay", "Temporal.color"};
        if (auto r = preview.readbackOutputs(lockedNames, lockedData); !r) {
            return RHITestResult::fail("VZ-4 locked readbackOutputs failed: " + std::string(render::resultToString(r)));
        }
        const uint32_t lockedRayPixels = countOverlayDiffPixels(lockedData[0], lockedData[1]);
        if (lockedRayPixels < 20u) {
            return RHITestResult::fail("VZ-4 lockTraces did not preserve frozen 3D probe rays (" +
                std::to_string(lockedRayPixels) + ")");
        }

        // Verify VZ-3 RadianceCache stats contract layout compiles and matches expected 8 words.
        render::builtin_pass::LumenRadianceCacheUpdateStats stats{};
        static_assert(sizeof(stats) == 32u);

        return RHITestResult::pass("VZ-1 Mode 24/attributes/sky separation, VZ-2 3-tile overview, and VZ-4 depth-tested/locked 3D probe rays verified");
    }
};
METALLIC_REGISTER_RHI_TEST(LumenVisualizeVZ1ToVZ4Test);

} // namespace
} // namespace metallic::tests
