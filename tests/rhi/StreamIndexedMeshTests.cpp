#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "RHITest.h"
#include "harness/PositionEncodingProbe.h"
#include "json.hpp"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Subsystem/GPUScene.h"
#include "Runtime/Render/VisibilityHybridRasterizer.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <random>

namespace metallic::tests {
namespace {
using namespace render;
#define MESH_REQUIRE(expr) do { const auto checked = (expr); if (!checked) { \
    return RHITestResult::fail(std::string(#expr) + ": " + toString(checked) + " " + log); } } while (false)

// Compare actual depth and full 32-bit visibility attachments against the
// previous duplicated-vertex shader, including its two-workgroup draw order.
class StreamIndexedMeshTest final : public RHITest {
public:
    StreamIndexedMeshTest() { type = RHITestType::Rendering; name = "stream_indexed_mesh_raster_equivalence"; }
    RHITestResult run(RHITestContext& context) override
    {
        std::string log;
        std::unique_ptr<Device> device;
        const auto created = createDevice({.applicationName = "Indexed stream mesh regression",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true,
            // Match VisibilityBufferPass: Slang emits Geometry for fragment SV_PrimitiveID.
            .enableMeshShader = true, .enableGeometryShader = true}).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (hasError(created, Error::Unsupported)) { return RHITestResult::skip("Requires mesh/primitive-ID features and bindless heap"); }
        MESH_REQUIRE(created);
        if (!device->capabilities().shaderBufferInt64Atomics || device->capabilities().subPixelPrecisionBits > 8) {
            return RHITestResult::skip("Requires hybrid raster capabilities");
        }
        constexpr uint32_t width = 97, height = 73, pixels = width * height, capacity = 4, pageBytes = 8192;
        enum Input { Header, Groups, Params, Pages, PageTable, Bindings, Visibility, Records, Instances, Bins, View, Queue, InputCount };
        const uint32_t strides[] = {sizeof(MeshletStreamGPUActiveHeader), sizeof(MeshletStreamGPUActiveGroup),
            sizeof(MeshletStreamGPUParams), 4, sizeof(StreamPageTableEntry), sizeof(MeshletStreamGPURasterBindings),
            4, sizeof(CompactStreamVisibleRecord), sizeof(GPUSceneGPUInstanceRecord), 4, sizeof(ViewConstants)};
        const uint32_t counts[] = {1, 2, 1, pageBytes / 4, 1, 1, 2, capacity, 2, 16 + 9 * capacity + 5, 1};
        std::unique_ptr<BindlessHeap> heap;
        MESH_REQUIRE(device->createBindlessHeap({.maxBuffers = InputCount}).transform([&](auto rhiValue) { heap = std::move(rhiValue); }));
        std::array<BindlessHandle, InputCount> handles;
        for (auto& handle : handles) { MESH_REQUIRE(heap->allocate(metallic::render::BindlessHandleKind::Buffer).transform([&](auto rhiValue) { handle = std::move(rhiValue); })); }
        std::array<std::unique_ptr<Buffer>, Queue> inputs;
        for (size_t i = 0; i < inputs.size(); ++i) {
            MESH_REQUIRE(device->createBuffer({.size = uint64_t(strides[i]) * counts[i], .structureStride = strides[i],
                .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload}).transform([&](auto rhiValue) { inputs[i] = std::move(rhiValue); }));
            MESH_REQUIRE((*inputs[i]).slice().and_then([&](const auto& bufferSlice) { return heap->writeStorageBuffer(handles[i], bufferSlice); }));
        }
        const auto upload = [&](size_t index, const void* data, size_t size) -> Result<> {
            void* mapped = inputs[index]->map();
            if (!mapped) { return makeError(Error::Failure); }
            std::memcpy(mapped, data, size); inputs[index]->flush(); inputs[index]->unmap(); return {};
        };
        VisibilityHybridRasterizer rasterizer;
        MESH_REQUIRE(rasterizer.initialize(*device, width, height, log));
        MESH_REQUIRE((rasterizer.queueBuffer()).slice().and_then([&](const auto& bufferSlice) { return heap->writeStorageBuffer(handles[Queue], bufferSlice); }));
        std::array<std::unique_ptr<ShaderModule>, 4> shaders;
        const char* entries[] = {"referenceStreamMeshMain", "referenceStreamFragmentMain",
            "gpuDrivenStreamAssetMeshMain", "gpuDrivenStreamAssetFragmentMain"};
        const char* capabilities[] = {"spvMeshShadingEXT"};
        const char* paths[] = {PROJECT_SOURCE_DIR "/Shaders"};
        for (size_t i = 0; i < shaders.size(); ++i) {
            ShaderCompileResult compiled;
            const auto result = compileSlangShaderToSpirv({
                .moduleName = i < 2 ? "StreamMeshProbe" : "Features/GPUDriven/GPUDrivenStreamAsset",
                .entryPointName = entries[i],
                .searchPath = i < 2 ? PROJECT_SOURCE_DIR "/tests/rhi/shaders" : paths[0],
                .additionalSearchPaths = {paths, 1},
                .capabilities = {capabilities, 1},
            }, compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); });
            log = compiled.diagnostics; MESH_REQUIRE(result);
            MESH_REQUIRE(device->createShaderModule({.spirv = compiled.spirv}).transform([&](auto rhiValue) { shaders[i] = std::move(rhiValue); }));
        }
        std::array<std::unique_ptr<GraphicsPipeline>, 2> pipelines;
        for (uint32_t indexed = 0; indexed < 2; ++indexed) {
            MESH_REQUIRE(device->createGraphicsPipeline({
                .meshShader = {shaders[indexed * 2].get()},
                .fragmentShader = {shaders[indexed * 2 + 1].get()},
                .colorFormats = {Format::R32Uint}, .colorAttachmentCount = 1,
                .depthStencilFormat = Format::D32Sfloat,
                .rasterization = {.cullMode = CullMode::None, .frontFace = FrontFace::CounterClockwise},
                .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true,
                    .depthCompareOp = CompareOp::GreaterEqual},
                .usesBindlessHeap = true,
            }).transform([&](auto rhiValue) { pipelines[indexed] = std::move(rhiValue); }));
        }
        std::array<std::unique_ptr<Texture>, 2> textures;
        std::array<std::unique_ptr<TextureView>, 2> views;
        std::array<std::unique_ptr<Buffer>, 2> readbacks;
        for (size_t i = 0; i < 2; ++i) {
            const auto format = i == 0 ? Format::R32Uint : Format::D32Sfloat;
            MESH_REQUIRE(device->createTexture({.usage = TextureUsageBits::TransferSource |
                (i == 0 ? TextureUsageBits::ColorAttachment : TextureUsageBits::DepthStencilAttachment),
                .format = format, .width = width, .height = height}).transform([&](auto rhiValue) { textures[i] = std::move(rhiValue); }));
            MESH_REQUIRE(device->createTextureView(*textures[i], {.format = format}).transform([&](auto rhiValue) { views[i] = std::move(rhiValue); }));
            MESH_REQUIRE(device->createBuffer({.size = pixels * 4, .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback}).transform([&](auto rhiValue) { readbacks[i] = std::move(rhiValue); }));
        }
        std::unique_ptr<Buffer> queueReadback;
        MESH_REQUIRE(device->createBuffer({.size = 4, .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback}).transform([&](auto rhiValue) { queueReadback = std::move(rhiValue); }));
        auto* queue = device->getQueue(QueueType::Graphics);
        std::unique_ptr<CommandPool> pool;
        std::unique_ptr<CommandBuffer> commands;
        std::unique_ptr<Fence> fence;
        MESH_REQUIRE(device->createCommandPool(*queue).transform([&](auto rhiValue) { pool = std::move(rhiValue); }));
        MESH_REQUIRE(pool->createCommandBuffer().transform([&](auto rhiValue) { commands = std::move(rhiValue); })); MESH_REQUIRE(device->createFence(false).transform([&](auto rhiValue) { fence = std::move(rhiValue); }));
        bool submitted = false, sawSecondChunk = false, sawHighId = false;
        uint32_t softwareTriangles = 0, comparisons = 0;
        const uint32_t partialCounts[] = {0, 1, 63, 64, 65, 127, 128, 65};
        for (uint32_t test = 0; test < 8; ++test) {
            const bool ortho = (test & 1) != 0, doubleSided = (test & 4) != 0;
            std::vector<uint8_t> page(pageBytes);
            scene::MeshletStreamPayloadHeader h;
            h.clusterCount = 2; h.vertexCount = 256; h.triangleIndexCount = 768;
            h.clusterOffsetBytes = sizeof(h); h.positionOffsetBytes = h.clusterOffsetBytes + 2 * sizeof(scene::MeshletStreamPayloadCluster);
            h.triangleOffsetBytes = h.positionOffsetBytes + h.vertexCount * 16;
            h.payloadByteSize = h.triangleOffsetBytes + h.triangleIndexCount; h.attributeFlags = 1;
            std::memcpy(page.data(), &h, sizeof(h));
            for (uint32_t c = 0; c < 2; ++c) {
                scene::MeshletStreamPayloadCluster cluster;
                cluster.vertexOffset = c * 128; cluster.vertexCount = 128;
                cluster.triangleOffset = c * 384; cluster.triangleCount = c == 0 ? 128 : partialCounts[test];
                cluster.boundingSphere[2] = 2; cluster.boundingSphere[3] = 12; cluster.coneApexCutoff[3] = 1;
                std::memcpy(page.data() + h.clusterOffsetBytes + c * sizeof(cluster), &cluster, sizeof(cluster));
                for (uint32_t v = 0; v < 128; ++v) {
                    const uint32_t grid = v == 127 ? 80 : v % 81;
                    const float p[] = {-.9f + float(grid % 9) * .225f, -.9f + float(grid / 9) * .225f,
                        grid == 0 ? .005f : grid == 8 ? 12.f : 2.f, 1.f};
                    std::memcpy(page.data() + h.positionOffsetBytes + (c * 128 + v) * 16, p, sizeof(p));
                }
                for (uint32_t t = 0; t < 128; ++t) {
                    const uint32_t a = (t / 2 / 8) * 9 + (t / 2 % 8);
                    std::array<uint8_t, 3> tri = t % 2 == 0 ? std::array<uint8_t, 3>{uint8_t(a), uint8_t(a + 1), uint8_t(a + 9)} :
                        std::array<uint8_t, 3>{uint8_t(a + 1), uint8_t(a + 10), uint8_t(a + 9)};
                    if (t % 7 == 0) { std::swap(tri[1], tri[2]); }
                    for (auto& index : tri) { if (index == 80) { index = 127; } }
                    if (t == 5) { tri[0] = 255; } // Existing invalid-index-to-zero fallback.
                    std::memcpy(page.data() + h.triangleOffsetBytes + c * 384 + t * 3, tri.data(), 3);
                }
            }
            MeshletStreamGPUActiveHeader header{.activeGroupCount = 2, .activeGroupCapacity = 2, .maxActiveGroupClusters = 2};
            std::array<MeshletStreamGPUActiveGroup, 2> groups;
            std::array<GPUSceneGPUInstanceRecord, 2> instances;
            for (uint32_t i = 0; i < 2; ++i) {
                groups[i].clusterCount = 2; groups[i].clusterSelectionMask = 3; groups[i].gpuSceneInstanceIndex = i;
                groups[i].world0[0] = groups[i].world1[1] = groups[i].world2[2] = groups[i].world3[3] = 1;
                groups[i].world3[0] = i == 0 ? 0.f : .13f;
                instances[i].identity[3] = doubleSided ? 2 : 0;
            }
            MeshletStreamGPUParams params;
            params.culling.center[2] = 1; params.culling.upProjection[1] = 1; params.culling.upProjection[3] = ortho ? 1.f : 0.f;
            params.culling.viewport[0] = float(width) / height; params.culling.viewport[1] = width; params.culling.viewport[2] = height; params.culling.viewport[3] = 1.57079632679f;
            params.culling.clipOrtho[0] = .1f; params.culling.clipOrtho[1] = 10; params.culling.clipOrtho[2] = 2.4f; params.culling.clipOrtho[3] = 1.f;
            params.pageBufferBytes = pageBytes; params.drawTaskCount = capacity * 2; params.scenePageCount = 1;
            if (test == 7) {
                params.render = params.culling;
                params.render.eye[0] = .1f; params.render.eye[3] = .35f; params.render.center[3] = -.2f;
            }
            const StreamPageTableEntry entry{.deviceOffsetAndState = packStreamPageTableEntry(0, MeshletStreamPageResidencyState::Resident)};
            MeshletStreamGPURasterBindings bindings{.visibleClusterBuffer = handles[Records].shaderIndex,
                .instanceVisibilityBuffer = handles[Visibility].shaderIndex, .visibleRecordBase = kVisibilityMaxRecordCount - capacity,
                .visibleRecordCapacity = capacity, .gpuSceneInstanceBuffer = handles[Instances].shaderIndex,
                .viewConstantsBuffer = handles[View].shaderIndex};
            ViewConstants view{};
            const bool useRender = test == 7;
            view.current = useRender ? params.render : params.culling;
            view.current.eye[3] = 0.f;
            view.current.center[3] = 0.f;
            if (useRender) {
                view.jitter[0] = params.render.eye[3];
                view.jitter[1] = params.render.center[3];
                view.frame[2] = 1u;
            }
            view.previous = view.current;
            populateViewConstantsBases(view);
            const std::array<uint32_t, 2> visibility{test == 7 ? 3u : 1u, test == 7 ? 3u : 1u};
            std::array<uint32_t, 16 + 9 * capacity + 5> bins{};
            bins[0] = capacity; bins[5] = capacity;
            // Deliberately reordered records exercise stable primitive order at equal depth.
            bins[16] = 2; bins[17] = 0; bins[18] = 3; bins[19] = 1;
            MESH_REQUIRE(upload(Header, &header, sizeof(header))); MESH_REQUIRE(upload(Groups, groups.data(), sizeof(groups)));
            MESH_REQUIRE(upload(Params, &params, sizeof(params))); MESH_REQUIRE(upload(Pages, page.data(), page.size()));
            MESH_REQUIRE(upload(PageTable, &entry, sizeof(entry))); MESH_REQUIRE(upload(Bindings, &bindings, sizeof(bindings)));
            MESH_REQUIRE(upload(Visibility, visibility.data(), sizeof(visibility))); MESH_REQUIRE(upload(Instances, instances.data(), sizeof(instances)));
            MESH_REQUIRE(upload(View, &view, sizeof(view)));
            for (uint32_t mode = 0; mode < 4; ++mode) {
                const bool fallback = mode == 3;
                const bool prebinned = mode == 0 || fallback, hybridQueue = mode == 2;
                if (fallback) {
                    // Four record IDs through two candidate slots. Bin 0 holds group masks.
                    bins.fill(0); bins[0] = capacity; bins[5] = 2; bins[13] = 2;
                    bins[14] = 2; bins[15] = 2; bins[16] = bins[17] = 3;
                }
                MESH_REQUIRE(upload(Bins, bins.data(), sizeof(bins)));
                std::array<std::vector<uint32_t>, 2> reference;
                for (uint32_t indexed = 0; indexed < 2; ++indexed) {
                    if (submitted) { MESH_REQUIRE(fence->reset()); MESH_REQUIRE(pool->reset()); }
                    MESH_REQUIRE(commands->begin());
                    const TextureBarrierDesc transitions[] = {
                        {
                            .texture = textures[0].get(),
                            .oldLayout = metallic::render::textureLayoutForResourceState(submitted ? ResourceState::TransferSource : ResourceState::Undefined),
                            .newLayout = TextureLayout::ColorAttachment,
                            .before = metallic::render::resourceSyncScope(submitted ? ResourceState::TransferSource : ResourceState::Undefined, metallic::render::PipelineStageBits::AllCommands),
                            .after = {PipelineStageBits::ColorAttachment, AccessBits::ColorRead | AccessBits::ColorWrite},
                        },
                        {
                            .texture = textures[1].get(),
                            .oldLayout = metallic::render::textureLayoutForResourceState(submitted ? ResourceState::TransferSource : ResourceState::Undefined),
                            .newLayout = TextureLayout::DepthStencilAttachment,
                            .before = metallic::render::resourceSyncScope(submitted ? ResourceState::TransferSource : ResourceState::Undefined, metallic::render::PipelineStageBits::AllCommands),
                            .after = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilRead | AccessBits::DepthStencilWrite},
                        }};
                    if (auto commandResult = commands->synchronize({.textures = {transitions, 2}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
                    if (hybridQueue) { if (auto commandResult = rasterizer.begin(*commands, 8); !commandResult) { return RHITestResult::fail(std::string("begin failed: ") + render::resultToString(commandResult)); } }
                    const RenderingAttachmentDesc color{.view = views[0].get(), .layout = TextureLayout::ColorAttachment,
                        .loadOp = LoadOp::Clear, .storeOp = StoreOp::Store};
                    const RenderingAttachmentDesc depth{.view = views[1].get(), .layout = TextureLayout::DepthStencilAttachment,
                        .loadOp = LoadOp::Clear, .storeOp = StoreOp::Store, .clearDepth = 0.f};
                    if (auto commandResult = commands->beginRendering({
                        .renderArea = {.width = width, .height = height},
                        .colorAttachments = {&color, 1},
                        .depthStencilAttachment = &depth,
                    }); !commandResult) { return RHITestResult::fail(std::string("beginRendering failed: ") + render::resultToString(commandResult)); }
                    if (auto commandResult = commands->setViewport({.width = float(width), .height = float(height), .maxDepth = 1.f}); !commandResult) { return RHITestResult::fail(std::string("setViewport failed: ") + render::resultToString(commandResult)); }
                    commands->setScissor({.width = width, .height = height});
                    if (auto commandResult = commands->bindBindlessHeap(*heap); !commandResult) { return RHITestResult::fail(std::string("bindBindlessHeap failed: ") + render::resultToString(commandResult)); } if (auto commandResult = commands->bindExecution((pipelines[indexed])->execution()); !commandResult) { return RHITestResult::fail(std::string("bindExecution failed: ") + render::resultToString(commandResult)); }
                    MeshletStreamUserPush push{.pageBuffer = handles[Pages].shaderIndex, .activeGroupBuffer = handles[Groups].shaderIndex,
                        .pageTableBuffer = handles[PageTable].shaderIndex, .paramsBuffer = handles[Params].shaderIndex,
                        .activeHeaderBuffer = handles[Header].shaderIndex, .traversalPhase = test == 7 ? 1u : 0u,
                        .rasterBindingsBuffer = handles[Bindings].shaderIndex,
                        .hybridQueueBuffer = hybridQueue ? handles[Queue].shaderIndex : UINT32_MAX,
                        .hybridClusterBuffer = prebinned && (!fallback || indexed != 0) ? handles[Bins].shaderIndex : UINT32_MAX};
                    if (auto commandResult = commands->pushBindlessData(&push, sizeof(push)); !commandResult) { return RHITestResult::fail(std::string("pushBindlessData failed: ") + render::resultToString(commandResult)); }
                    if (auto commandResult = commands->drawMeshTasks(prebinned && indexed ? capacity : capacity * 2); !commandResult) { return RHITestResult::fail(std::string("drawMeshTasks failed: ") + render::resultToString(commandResult)); }
                    commands->endRendering();
                    if (hybridQueue) {
                        MESH_REQUIRE(rasterizer.resolve(*commands, *textures[0], *views[0], *textures[1], *views[1]));
                        const BufferBarrierDesc copy{
                            .buffer = &rasterizer.queueBuffer(),
                            .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
                            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                        };
                        if (auto commandResult = commands->synchronize({.buffers = {&copy, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
                        {
                            auto sourceSlice = (&rasterizer.queueBuffer())->slice({0, 4});
                            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
                            auto destinationSlice = queueReadback.get()->slice({0, 4});
                            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
                            if (auto commandResult = commands->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
                        }
                        const BufferBarrierDesc restore{
                            .buffer = &rasterizer.queueBuffer(),
                            .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                            .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
                        };
                        if (auto commandResult = commands->synchronize({.buffers = {&restore, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
                    }
                    for (size_t i = 0; i < 2; ++i) {
                        const TextureBarrierDesc copy{
                            .texture = textures[i].get(),
                            .oldLayout = transitions[i].newLayout,
                            .newLayout = TextureLayout::TransferSource,
                            .before = transitions[i].after,
                            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                        };
                        if (auto commandResult = commands->synchronize({.textures = {&copy, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
                        if (auto commandResult = (readbacks[i].get())->slice().and_then([&](const auto& bufferSlice) { return commands->copyTextureToBuffer({.texture = textures[i].get(), .buffer = bufferSlice, .width = width, .height = height}); }); !commandResult) { return RHITestResult::fail(std::string("copyTextureToBuffer failed: ") + render::resultToString(commandResult)); }
                    }
                    MESH_REQUIRE(commands->end());
                    CommandBuffer* list[] = {commands.get()};
                    MESH_REQUIRE(queue->submit({.commandBuffers = {list, 1}, .signalFence = fence.get()}));
                    MESH_REQUIRE(fence->wait()); submitted = true;
                    for (size_t attachment = 0; attachment < 2; ++attachment) {
                        readbacks[attachment]->invalidate(); const auto* mapped = static_cast<const uint32_t*>(readbacks[attachment]->map());
                        if (!mapped) { return RHITestResult::fail("Cannot map mesh output"); }
                        std::vector<uint32_t> actual(mapped, mapped + pixels); readbacks[attachment]->unmap();
                        if (indexed == 0) { reference[attachment] = actual; }
                        else if (actual != reference[attachment]) {
                            const auto mismatch = std::mismatch(actual.begin(), actual.end(), reference[attachment].begin()).first - actual.begin();
                            return RHITestResult::fail("Mesh attachment mismatch: case=" + std::to_string(test) + " mode=" + std::to_string(mode) +
                                " attachment=" + std::to_string(attachment) + " pixel=" + std::to_string(mismatch));
                        }
                        if (attachment == 0) {
                            if (std::count_if(actual.begin(), actual.end(), [](uint32_t id) { return id != 0; }) < 100) {
                                return RHITestResult::fail("Insufficient mesh coverage");
                            }
                            for (uint32_t id : actual) { sawSecondChunk |= id != 0 && (id & 127) >= 64; sawHighId |= (id & 0x80000000u) != 0; }
                        }
                    }
                    if (hybridQueue) {
                        queueReadback->invalidate(); const auto* mapped = static_cast<const uint32_t*>(queueReadback->map());
                        if (!mapped || *mapped == 0) { return RHITestResult::fail("Legacy queue was not exercised"); }
                        softwareTriangles += *mapped; queueReadback->unmap();
                    }
                }
                ++comparisons;
            }
        }
        if (!sawSecondChunk || !sawHighId || softwareTriangles == 0) { return RHITestResult::fail("Missing primitive ID or queue coverage"); }
        return RHITestResult::pass(std::to_string(comparisons) +
            " bit-exact HW/overflow/legacy-queue attachment comparisons: indexed vertices, 0/1/63/64/65/127/128 triangles, high IDs, clipping, equal depth, both windings, reversed Z and render jitter");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamIndexedMeshTest);
#undef MESH_REQUIRE

namespace position_test {
using namespace scene;
using namespace positions;
using Json = nlohmann::json;

void checkFixed(PositionProbe& probe, std::span<const ProbeRecord> records, double& maximum)
{
    std::vector<Position> expected(records.size());
    for(size_t i = 0; i < records.size(); ++i) {
        const auto&      record = records[i];
        PackedPosition64 encoded;
        if(!packPosition64(record.original, record.grid, encoded) || encoded.low != record.packed.low
           || encoded.high != record.packed.high || !unpackPosition64(record.packed, record.grid, expected[i])) {
            throw std::runtime_error("Invalid position or mismatched encoding at vertex " + std::to_string(probe.verified + i));
        }
        double squared = 0.0;
        for(size_t axis = 0; axis < 3; ++axis) {
            const double error = double(expected[i][axis]) - record.original[axis];
            squared += error * error;
        }
        const double length = std::sqrt(squared);
        if(length > positionGridErrorBound(record.grid.exponent)) {
            throw std::runtime_error("Grid error bound exceeded at vertex " + std::to_string(probe.verified + i));
        }
        maximum = std::max(maximum, length);
    }
    probe.dispatch(std::as_bytes(records), expected);
}

Json runFixed(PositionProbe& probe)
{
    constexpr auto batchSize = PositionProbe::kBatch;
    std::ifstream  file;
    uint64_t       assetCount = 0;
    const char*    path       = std::getenv("METALLIC_POSITION8_PROBE");
    if(path) {
        file.open(path, std::ios::binary | std::ios::ate);
        if(!file) {
            throw std::runtime_error(std::string("Cannot open position probe: ") + path);
        }
        const std::streamoff bytes = file.tellg();
        file.seekg(0);
        char magic[8];
        file.read(magic, 8);
        file.read(reinterpret_cast<char*>(&assetCount), 8);
        if(!file || bytes < 16 || std::memcmp(magic, "POS8GPU1", 8) || !assetCount || (bytes - 16) % sizeof(ProbeRecord)
           || assetCount != uint64_t(bytes - 16) / sizeof(ProbeRecord)) {
            throw std::runtime_error("Invalid position probe header or byte count");
        }
    }

    std::vector<ProbeRecord> records;
    records.reserve(batchSize);
    auto add = [&](Position p, const PositionGrid& grid) {
        ProbeRecord r{p, grid};
        if(!packPosition64(p, grid, r.packed)) {
            throw std::runtime_error("Synthetic position encode failed");
        }
        records.push_back(r);
    };
    std::mt19937                          random(20260929);
    std::uniform_real_distribution<float> distribution(-7.0f, 7.0f);
    for(uint32_t i = 0; i < batchSize - 4; ++i) {
        add({distribution(random), distribution(random), distribution(random)}, {{-1048576, -1048576, -1048576}, -16});
    }
    for(const int exponent : {-30, 30}) {
        for(const int32_t q : {-kPositionGridIntegerLimit, kPositionGridIntegerLimit}) {
            const float p = std::ldexp(float(q), exponent);
            add({p, p, p}, {{q, q, q}, exponent});
        }
    }
    double maxSyntheticError = 0, maxAssetError = 0;
    checkFixed(probe, records, maxSyntheticError);
    // Asymmetric axis extremes exercise both halves of Y and a partial last group.
    records.clear();
    const float last = float(kPositionLocalMask);
    for(const float y : {0.f, 2047.f, 2048.f, last}) {
        add({last, y, last}, {{0, 0, 0}, 0});
    }
    checkFixed(probe, records, maxSyntheticError);
    const auto syntheticCount = probe.verified;
    for(uint64_t offset = 0; offset < assetCount; offset += batchSize) {
        records.resize(size_t(std::min<uint64_t>(batchSize, assetCount - offset)));
        if(!file.read(reinterpret_cast<char*>(records.data()), records.size() * sizeof(ProbeRecord))) {
            throw std::runtime_error("Truncated position probe records");
        }
        checkFixed(probe, records, maxAssetError);
    }
    return {{"syntheticRecords", syntheticCount},
            {"assetProvided", path != nullptr},
            {"assetRecords", assetCount},
            {"maxSyntheticError", maxSyntheticError},
            {"maxAssetError", maxAssetError}};
}

void appendWords(std::vector<uint32_t>& words, const void* data, size_t bytes)
{
    const size_t first = words.size();
    words.resize(first + bytes / sizeof(uint32_t));
    std::memcpy(words.data() + first, data, bytes);
}

void appendPositionPayload(std::vector<uint32_t>& words, const PositionEncodingClusterPlan& cluster)
{
    const size_t first = words.size();
    appendWords(words, &cluster.grid, sizeof(cluster.grid));
    appendWords(words, cluster.literalMasks.data(), cluster.literalMasks.size() * sizeof(uint32_t));
    appendWords(words, cluster.vertices.data(), cluster.vertices.size() * sizeof(PackedPosition64));
    if(!cluster.literalZ.empty()) {
        appendWords(words, cluster.literalZ.data(), cluster.literalZ.size() * sizeof(uint32_t));
    }
    if((words.size() - first) * sizeof(uint32_t) != cluster.payloadBytes()) {
        throw std::runtime_error("Adaptive position payload size mismatch");
    }
}

// A compact dispatch table precedes the cluster payloads. A row supplies the
// payload word offset, the vertex count and the first vertex in the readback.
void dispatchClusters(PositionProbe& probe, std::span<const PositionEncodingClusterPlan* const> clusters)
{
    std::vector<uint32_t> words(3 * clusters.size());
    std::vector<Position> expected;
    for(size_t i = 0; i < clusters.size(); ++i) {
        const auto&  cluster = *clusters[i];
        const size_t first   = words.size();
        words[i * 3]         = static_cast<uint32_t>(first);
        words[i * 3 + 1]     = static_cast<uint32_t>(cluster.vertices.size());
        words[i * 3 + 2]     = static_cast<uint32_t>(expected.size());
        appendPositionPayload(words, cluster);
        const auto decoded = decode(cluster);
        expected.insert(expected.end(), decoded.begin(), decoded.end());
    }
    probe.dispatch(std::as_bytes(std::span{words}), expected, static_cast<uint32_t>(clusters.size()));
}

Json runAdaptive(PositionProbe& probe, const std::vector<Cluster>& source)
{
    AdaptivePositionEncodingPlan plan;
    std::string                  reason;
    const auto                   borrowed = inputs(source);
    if(!planAdaptivePositionEncoding(borrowed, {}, {.allowLiterals = true}, plan, reason)) {
        throw std::runtime_error("Adaptive admission failed: " + reason);
    }
    const uint64_t                                  first    = probe.verified;
    uint64_t                                        admitted = 0, literals = 0, payload = 0, fp32 = 0;
    size_t                                          batchVertices = 0;
    std::vector<const PositionEncodingClusterPlan*> batch;
    for(size_t i = 0; i < source.size(); ++i) {
        const auto& cluster = plan.clusters[i];
        fp32 += source[i].positions.size() * sizeof(Position);
        if(!cluster.packed) {
            payload += source[i].positions.size() * sizeof(Position);
            continue;
        }
        if(batchVertices + cluster.vertices.size() > PositionProbe::kBatch) {
            dispatchClusters(probe, batch);
            batch.clear();
            batchVertices = 0;
        }
        ++admitted;
        batch.push_back(&cluster);
        batchVertices += cluster.vertices.size();
        literals += cluster.literalZ.size();
        payload += cluster.payloadBytes();
    }
    if(!batch.empty()) {
        dispatchClusters(probe, batch);
    }
    return {{"clusters", source.size()},
            {"admitted", admitted},
            {"fallback", source.size() - admitted},
            {"firstVertex", first},
            {"verified", probe.verified - first},
            {"literals", literals},
            {"fp32Bytes", fp32},
            {"positionPayloadBytes", payload}};
}

}  // namespace position_test

class PositionEncodingTest final : public RHITest
{
  public:
    PositionEncodingTest()
    {
        type = RHITestType::Resource;
        name = "position_encoding_8byte";
    }
    RHITestResult run(RHITestContext& context) override
    {
        if(!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Position decoder probe requires --rhi-bindless");
        }
        try {
            positions::PositionProbe probe(context);
            auto                     report = position_test::runFixed(probe);
            auto patch = position_test::runAdaptive(probe, {positions::makePatch(1, 0), positions::makePatch(2, 1)});
            if(patch.at("admitted") != 2 || patch.at("literals") == 0 || patch.at("verified") != 162) {
                return RHITestResult::fail("Expected two mixed position payloads with literal vertices");
            }
            report["patch"] = std::move(patch);
            if(const char* path = std::getenv("METALLIC_ADAPTIVE_POSITION8_FIXTURE")) {
                report["adaptiveAsset"] = position_test::runAdaptive(probe, positions::readClusters(path));
            }
            probe.finish();
            report.update({{"batches", probe.batches},
                           {"verifiedRecords", probe.verified},
                           {"cpuGpuBitExact", true},
                           {"readbackFnv1a64", probe.hash},
                           {"maxBatchVertices", positions::PositionProbe::kBatch},
                           {"scope", "Compute decoder only. Excludes page layout, acceleration structures and rasterization."}});
            std::ofstream out(context.outputDirectory / "PositionEncoding.json");
            out << report.dump(2);
            out.close();
            if(!out) {
                return RHITestResult::fail("Cannot save position encoding report");
            }
            return RHITestResult::pass(std::to_string(probe.verified) + " position decoder results matched the CPU bit for bit");
        } catch(const std::exception& error) {
            return RHITestResult::fail(error.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(PositionEncodingTest);

namespace position_test {
// Test the physical layout of an isolated position section. Page metadata,
// uploads and allocator rounding outside this section are deliberately excluded.
struct PageTotals
{
    uint64_t pages = 0, indexed = 0, clusters = 0, packed = 0;
    uint64_t vertices = 0, literals = 0, rawBytes = 0, encodedBytes = 0;
};

void checkPage(PositionProbe& probe, std::span<const Cluster> page, std::ofstream& capture, PageTotals& totals)
{
    const uint32_t                            pageId = uint32_t(page.front().id >> 32);
    std::vector<PositionEncodingClusterInput> inputs;
    std::vector<Position>                     original;
    // One group per cluster. In a meshstream, the cluster record already
    // supplies its first vertex and vertex count. The probe passes these
    // separately and excludes them from both representations' byte counts.
    const size_t          start = (1 + 2 * page.size() + 3) & ~size_t(3);
    std::vector<uint32_t> words(start);
    for(size_t i = 0; i < page.size(); ++i) {
        const auto& c = page[i];
        if(uint32_t(c.id) != i || c.space != page.front().space || c.lod != page.front().lod
           || original.size() + c.positions.size() > PositionProbe::kBatch) {
            throw std::runtime_error("Invalid page-local cluster order, metadata or vertex count");
        }
        words[1 + 2 * i] = uint32_t(original.size());
        words[2 + 2 * i] = uint32_t(c.positions.size());
        original.insert(original.end(), c.positions.begin(), c.positions.end());
        inputs.push_back({c.id, c.space, c.lod, c.positions, c.indices});
    }
    // With exact recovery every occurrence keeps its original bits. A page
    // can therefore be measured independently of unseen neighbours and LODs.
    AdaptivePositionEncodingPlan          plan;
    std::string                           reason;
    const AdaptivePositionEncodingOptions options{.maxPositionError = 0., .allowLiterals = true};
    if(!planAdaptivePositionEncoding(inputs, {}, options, plan, reason)) {
        throw std::runtime_error("Exact page admission failed: " + reason);
    }
    const size_t rawWords = (3 * original.size() + 3) & ~size_t(3);
    size_t       packed = 0, literals = 0;
    // Indexed section starts with one tagged word offset per cluster.
    words.resize(start + page.size());
    for(size_t i = 0; i < page.size(); ++i) {
        const auto& cluster = plan.clusters[i];
        words[start + i]    = uint32_t(words.size() - start) * 2u + uint32_t(cluster.packed);
        if(cluster.packed) {
            appendPositionPayload(words, cluster);
            ++packed;
            literals += cluster.literalZ.size();
        } else {
            appendWords(words, inputs[i].positions.data(), inputs[i].positions.size_bytes());
        }
    }
    words.resize((words.size() + 3) & ~size_t(3));
    const bool indexed = words.size() - start < rawWords;
    words[0]           = indexed ? 1u : 0u;
    if(!indexed) {
        words.resize(start);
        appendWords(words, original.data(), original.size() * sizeof(Position));
        words.resize(start + rawWords);
    }
    const uint32_t size = uint32_t(words.size() - start);
    const uint32_t header[]{pageId, uint32_t(page.size()), uint32_t(original.size()), words[0], size};
    capture.write(reinterpret_cast<const char*>(header), sizeof(header));
    capture.write(reinterpret_cast<const char*>(words.data() + start), size * sizeof(uint32_t));
    if(!capture) {
        throw std::runtime_error("Cannot write position section");
    }
    probe.dispatch(std::as_bytes(std::span{words}), original, uint32_t(page.size()));
    ++totals.pages;
    totals.indexed += indexed;
    totals.clusters += page.size();
    if(indexed) {
        totals.packed += packed;
        totals.literals += literals;
    }
    totals.vertices += original.size();
    totals.rawBytes += rawWords * sizeof(uint32_t);
    totals.encodedBytes += size * sizeof(uint32_t);
}

std::vector<Cluster> pageExamples()
{
    auto exact = makePatch(0, 0);
    for(auto& p : exact.positions) {
        p[2] = 0.25f;
    }
    exact.positions[0][0]  = -0.f;
    exact.positions[48][2] = 0.1312345f;
    exact.positions[80][2] = 1400.f;
    Cluster raw{1, 1, 0, {{0.f, 0.f, -0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}}, {0, 1, 2}};
    auto    next = raw;
    next.id      = uint64_t(1) << 32;
    return {std::move(exact), std::move(raw), std::move(next)};
}
}  // namespace position_test

class LosslessPositionPageTest final : public RHITest
{
  public:
    LosslessPositionPageTest()
    {
        type = RHITestType::Resource;
        name = "position_encoding_lossless_pages";
    }
    RHITestResult run(RHITestContext& context) override
    {
        if(!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Position decoder probe requires --rhi-bindless");
        }
        try {
            const char*              path   = std::getenv("METALLIC_ADAPTIVE_POSITION8_FIXTURE");
            const auto               source = path ? positions::readClusters(path) : position_test::pageExamples();
            positions::PositionProbe probe(context, true);
            const auto               directory = context.outputDirectory / "ExactPages";
            std::ofstream            capture(directory / "Sections.bin", std::ios::binary);
            capture.write("POS8PG01", 8);
            position_test::PageTotals totals;
            for(size_t first = 0; first < source.size();) {
                const auto page = source[first].id >> 32;
                if(first && (source[first - 1].id >> 32) >= page) {
                    return RHITestResult::fail("Expected strictly increasing position page IDs");
                }
                size_t end = first + 1;
                while(end < source.size() && source[end].id >> 32 == page) {
                    ++end;
                }
                position_test::checkPage(probe, std::span{source}.subspan(first, end - first), capture, totals);
                first = end;
            }
            capture.close();
            if(!capture) {
                return RHITestResult::fail("Cannot finish position sections");
            }
            probe.finish();
            if(!path && (totals.pages != 2 || totals.indexed != 1 || totals.packed != 1 || totals.literals != 3 || totals.vertices != 87)) {
                return RHITestResult::fail("Expected an indexed page with three literals, a raw cluster and a separate raw page");
            }
            const position_test::Json report{
                {"pages", totals.pages},
                {"indexedPages", totals.indexed},
                {"clusters", totals.clusters},
                {"packedClusters", totals.packed},
                {"vertices", totals.vertices},
                {"literalVertices", totals.literals},
                {"alignedRawBytes", totals.rawBytes},
                {"alignedPositionBytes", totals.encodedBytes},
                {"verifiedRecords", probe.verified},
                {"readbackFnv1a64", probe.hash},
                {"scope", "Decoded FP32 position sections with 16-byte alignment. Excludes page metadata, residency, acceleration structures and rendering."}};
            std::ofstream out(directory / "Report.json");
            out << report.dump(2);
            out.close();
            if(!out) {
                return RHITestResult::fail("Cannot save exact page report");
            }
            return RHITestResult::pass(std::to_string(probe.verified) + " exact page positions matched the source bit for bit");
        } catch(const std::exception& error) {
            return RHITestResult::fail(error.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(LosslessPositionPageTest);
} // namespace
} // namespace metallic::tests
