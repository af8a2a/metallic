#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Subsystem/GPUScene.h"
#include "Runtime/Render/VisibilityHybridRasterizer.h"
#include "json.hpp"
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <optional>
#include <spdlog/spdlog.h>

namespace metallic::tests {
namespace {
using namespace render;
#define GROUP_REQUIRE(expr) do { const auto checked = (expr); if (!checked) { \
    return RHITestResult::fail(std::string(#expr) + ": " + toString(checked)); } } while (false)

class StreamGroupRasterTest final : public RHITest {
public:
    StreamGroupRasterTest() { type = RHITestType::Rendering; name = "stream_group_raster_boundaries"; }
    RHITestResult run(RHITestContext& context) override
    {
        std::unique_ptr<Device> device;
        GROUP_REQUIRE(createDevice({.applicationName = "Stream group raster boundaries",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { device = std::move(value); }));
        const auto& caps = device->capabilities();
        if (!caps.shaderBufferInt64Atomics || caps.subgroupSize != 32 || caps.minSubgroupSize != 32 || caps.maxSubgroupSize != 32) {
            return RHITestResult::skip("Requires fixed wave32 and 64-bit buffer atomics");
        }
        constexpr uint32_t extent = 64, pixelCount = extent * extent, pageBytes = 4096;
        enum Input { Header, Groups, Params, Pages, PageTable, Bindings, Bins, Pixels, Instances, View, Count };
        const uint32_t strides[] = {sizeof(MeshletStreamGPUActiveHeader), sizeof(MeshletStreamGPUActiveGroup),
            sizeof(MeshletStreamGPUParams), 4, sizeof(StreamPageTableEntry), sizeof(MeshletStreamGPURasterBindings),
            4, 8, sizeof(GPUSceneGPUInstanceRecord), sizeof(ViewConstants)};
        const uint32_t counts[] = {1, 1, 1, pageBytes / 4, 1, 1, 21, pixelCount + 16, 1, 1};
        std::unique_ptr<BindlessHeap> heap;
        GROUP_REQUIRE(device->createBindlessHeap({.maxBuffers = Count}).transform([&](auto v) { heap = std::move(v); }));
        std::array<std::unique_ptr<Buffer>, Count> buffers;
        std::array<BindlessHandle, Count> handles;
        for (size_t i=0; i<Count; ++i) {
            GROUP_REQUIRE(device->createBuffer({.size = uint64_t(strides[i])*counts[i], .structureStride = strides[i],
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload}).transform([&](auto v) { buffers[i] = std::move(v); }));
            GROUP_REQUIRE(heap->allocate(metallic::render::BindlessHandleKind::Buffer).transform([&](auto v) { handles[i] = v; }));
            GROUP_REQUIRE((*buffers[i]).slice().and_then([&](const auto& bufferSlice) { return heap->writeStorageBuffer(handles[i], bufferSlice); }));
        }
        const auto upload = [&](size_t index, const void* data, size_t bytes) -> Result<> {
            void* mapped = buffers[index]->map();
            if (!mapped) { return makeError(Error::Failure); }
            std::memcpy(mapped, data, bytes); buffers[index]->flush(); buffers[index]->unmap(); return {};
        };
        std::array<std::unique_ptr<ShaderModule>, 7> shaders;
        std::array<std::unique_ptr<ComputePipeline>, 7> pipelines;
        const char* entries[] = {
            "streamClusterRasterWorkControlMain",
            "streamClusterRasterGroup32Main",
            "streamClusterRasterGroup64Main",
            "streamClusterRasterGroup128Main",
            "streamClusterRasterGroup32MicroMain",
            "streamClusterRasterGroup32ScanlineMain",
            "streamClusterRasterGroup32AdaptiveMain",
        };
        for (size_t i = 0; i < shaders.size(); ++i) {
            ShaderCompileResult compiled;
            auto result = compileSlangShaderToSpirv({
                .moduleName = i ? "Features/GPUDriven/GPUDrivenStreamGroupRaster" : "Features/GPUDriven/GPUDrivenStreamWorkRaster",
                .entryPointName = entries[i], .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, compiled.diagnostics)
                .transform([&](auto v) { compiled = std::move(v); });
            if (!result) { return RHITestResult::fail(compiled.diagnostics); }
            GROUP_REQUIRE(device->createShaderModule({.spirv = compiled.spirv}).transform([&](auto v) { shaders[i] = std::move(v); }));
            GROUP_REQUIRE(device->createComputePipeline({.computeShader = {shaders[i].get()}, .usesBindlessHeap = true,
                .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush)}).transform([&](auto v) { pipelines[i] = std::move(v); }));
        }
        Queue* queue = device->getQueue(QueueType::Graphics);
        std::unique_ptr<CommandPool> pool;
        GROUP_REQUIRE(device->createCommandPool(*queue).transform([&](auto v) { pool = std::move(v); }));
        std::unique_ptr<CommandBuffer> commands;
        GROUP_REQUIRE(pool->createCommandBuffer().transform([&](auto v) { commands = std::move(v); }));
        std::unique_ptr<Fence> fence;
        GROUP_REQUIRE(device->createFence({}).transform([&](auto v) { fence = std::move(v); }));
        std::unique_ptr<Buffer> readback;
        GROUP_REQUIRE(device->createBuffer({.size = buffers[Pixels]->desc().size, .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback}).transform([&](auto v) { readback = std::move(v); }));
        struct Case {
            uint32_t vertices, triangles, selected;
            bool float3, reflected;
            uint32_t fault = 0;
            uint32_t shape = 0; // 0=4x4, 1=1x1 hit, 2=1x1 subpixel miss, 3=2x2, 4=17x17 wide diag, 5=28x5 shallow sliver, 6=5x24 steep sliver, 7=horizontal top-left edge, 8=single-sided winding A, 9=single-sided winding B
            bool twoSided = true;
            int expectCoverage = 1; // 1 = must cover, 0 = must be empty, -1 = match reference only
        };
        std::vector<Case> cases;
        for (uint32_t vertices : {3u,31u,32u,33u,63u,64u,65u,127u,128u}) {
            for (uint32_t triangles : {0u,1u,31u,32u,33u,63u,64u,65u,127u,128u}) {
                cases.push_back({vertices, triangles, triangles ? triangles-1 : 0, false, false, 0, 0, true, triangles ? 1 : 0});
                cases.push_back({vertices, triangles, triangles ? triangles-1 : 0, true, true, 0, 0, true, triangles ? 1 : 0});
            }
        }
        // Isolate every triangle ID, so atomic max cannot hide a missing middle iteration.
        for (uint32_t triangle=0; triangle<128; ++triangle) { cases.push_back({128,128,triangle,true,false,0,0,true,1}); }
        for (uint32_t fault=1; fault<=5; ++fault) { cases.push_back({128,128,127,false,false,fault,0,true,0}); }
        // Shape and edge stress cases targeting SWR2 (1x1 micro) and SWR3 (wide scanline).
        cases.push_back({32, 32, 31, false, false, 0, 1, true, 1});   // 1x1 covered micro-triangle
        cases.push_back({32, 32, 17, false, false, 0, 2, true, 0});   // 1x1 nonempty bbox, zero covered
        cases.push_back({32, 32, 5, false, false, 0, 3, true, 1});    // 2x2 small rect
        cases.push_back({64, 64, 41, false, false, 0, 4, true, 1});   // 17x17 wide diagonal (scanline)
        cases.push_back({64, 64, 63, false, false, 0, 5, true, 1});   // 28x5 shallow sliver (scanline +/- stepX)
        cases.push_back({64, 64, 29, true, true, 0, 5, true, 1});     // reflected 28x5 sliver
        cases.push_back({64, 64, 19, false, false, 0, 6, true, 1});   // 5x24 tall sliver
        cases.push_back({64, 64, 11, false, false, 0, 7, true, 1});   // horizontal top/bottom edge (stepX == 0)
        cases.push_back({32, 32, 7, false, false, 0, 8, false, -1});  // single-sided winding A
        cases.push_back({32, 32, 8, false, false, 0, 9, false, -1});  // single-sided winding B (opposite of A)
        size_t singleSidedCoveredCases = 0;
        bool submitted = false;
        uint32_t index = 0;
        for (const auto& test : cases) {
            scene::MeshletStreamPayloadHeader header;
            header.clusterCount = 1; header.vertexCount = 128; header.triangleIndexCount = 384;
            header.clusterOffsetBytes = sizeof(header);
            header.positionOffsetBytes = header.clusterOffsetBytes + sizeof(scene::MeshletStreamPayloadCluster);
            header.triangleOffsetBytes = header.positionOffsetBytes + 128*(test.float3 ? 12 : 16);
            header.payloadByteSize = header.triangleOffsetBytes + 384; header.attributeFlags = 1;
            header.positionFormat = uint32_t(test.float3 ? scene::MeshletStreamPayloadFormat::Float32x3 : scene::MeshletStreamPayloadFormat::Float32x4);
            scene::MeshletStreamPayloadCluster cluster;
            cluster.vertexCount = test.fault == 1 ? 0 : test.fault == 2 ? 129 : test.vertices;
            cluster.triangleCount = test.fault == 3 ? 129 : test.triangles;
            std::array<uint8_t, pageBytes> page{};
            std::memcpy(page.data(), &header, sizeof(header));
            std::memcpy(page.data()+header.clusterOffsetBytes, &cluster, sizeof(cluster));
            // Selected triangle vertices in view-aligned NDC (camera at origin looking +Z, fov 90, z=1).
            std::array<std::array<float, 3>, 3> triVerts{{
                {-0.0625f, -0.0625f, 1.0f},
                { 0.0625f, -0.0625f, 1.0f},
                {-0.0625f,  0.0625f, 1.0f},
            }};
            if (test.shape == 1) { // 1x1 bbox covering single pixel center (sign-flip invariant)
                triVerts = {{{0.003125f, 0.003125f, 1.0f}, {0.028125f, 0.00625f, 1.01f}, {0.00625f, 0.028125f, 0.99f}}};
            } else if (test.shape == 2) { // 1x1 nonempty bbox missing pixel center (sign-flip invariant)
                triVerts = {{{-0.0125f, -0.0125f, 1.0f}, {0.01875f, -0.0125f, 1.0f}, {-0.0125f, 0.01875f, 1.0f}}};
            } else if (test.shape == 3) { // 2x2 small rect
                triVerts = {{{-0.02f, -0.02f, 1.0f}, {0.04f, -0.01f, 1.05f}, {-0.01f, 0.04f, 0.95f}}};
            } else if (test.shape == 4) { // 17x17 wide diagonal triangle (exercises scanline)
                triVerts = {{{-0.27f, -0.25f, 1.0f}, {0.26f, -0.21f, 1.15f}, {0.19f, 0.28f, 0.85f}}};
            } else if (test.shape == 5) { // 28x5 shallow sliver (wide span, many uncovered bbox pixels)
                triVerts = {{{-0.44f, -0.08f, 1.0f}, {0.44f, -0.02f, 1.2f}, {0.05f, 0.08f, 0.8f}}};
            } else if (test.shape == 6) { // 5x24 tall steep sliver
                triVerts = {{{-0.08f, -0.38f, 1.0f}, {0.08f, -0.04f, 1.1f}, {-0.03f, 0.37f, 0.9f}}};
            } else if (test.shape == 7) { // exact horizontal top & bottom edges (stepX == 0) + wide span
                triVerts = {{{-0.3125f, -0.125f, 1.0f}, {0.3125f, -0.125f, 1.05f}, {0.0f, 0.1875f, 0.95f}}};
            } else if (test.shape == 8) { // single-sided winding A
                triVerts = {{{-0.125f, -0.125f, 1.0f}, {0.125f, -0.125f, 1.0f}, {-0.125f, 0.125f, 1.0f}}};
            } else if (test.shape == 9) { // single-sided winding B (opposite of A)
                triVerts = {{{-0.125f, -0.125f, 1.0f}, {-0.125f, 0.125f, 1.0f}, {0.125f, -0.125f, 1.0f}}};
            }
            for (uint32_t v=0; v<128; ++v) {
                float position[4] = {0,0,1,1};
                if (v == test.vertices-3) { position[0]=triVerts[0][0]; position[1]=triVerts[0][1]; position[2]=triVerts[0][2]; }
                if (v == test.vertices-2) { position[0]=triVerts[1][0]; position[1]=triVerts[1][1]; position[2]=triVerts[1][2]; }
                if (v == test.vertices-1) { position[0]=triVerts[2][0]; position[1]=triVerts[2][1]; position[2]=triVerts[2][2]; }
                std::memcpy(page.data()+header.positionOffsetBytes+v*(test.float3 ? 12 : 16),position,test.float3 ? 12 : 16);
            }
            if (test.triangles) {
                for (uint32_t i=0; i<3; ++i) { page[header.triangleOffsetBytes+test.selected*3+i] = uint8_t(test.vertices-3+i); }
            }
            MeshletStreamGPUActiveHeader active{.activeGroupCount = 1, .activeGroupCapacity = 1, .maxActiveGroupClusters = 1};
            MeshletStreamGPUActiveGroup group;
            group.clusterCount = 1; group.clusterSelectionMask = test.fault == 5 ? 0 : 1; group.gpuSceneInstanceIndex = 0;
            group.world0[0] = test.reflected ? -1.f : 1.f; group.world1[1] = group.world2[2] = group.world3[3] = 1;
            MeshletStreamGPUParams params;
            params.culling.center[2]=1; params.culling.upProjection[1]=1; params.culling.upProjection[3]=1;
            params.culling.viewport[0]=1; params.culling.viewport[1]=params.culling.viewport[2]=extent; params.culling.viewport[3]=1.5707963f;
            params.culling.clipOrtho[0]=.01f; params.culling.clipOrtho[1]=10; params.culling.clipOrtho[2]=2; params.culling.clipOrtho[3]=1.f;
            params.pageBufferBytes=pageBytes; params.drawTaskCount=2; params.scenePageCount=1;
            StreamPageTableEntry table;
            table.deviceOffsetAndState=packStreamPageTableEntry(0,test.fault == 4 ? MeshletStreamPageResidencyState::Unloaded : MeshletStreamPageResidencyState::Resident);
            MeshletStreamGPURasterBindings bindings{.visibleRecordBase=371, .visibleRecordCapacity=1,
                .gpuSceneInstanceBuffer=handles[Instances].shaderIndex,
                .viewConstantsBuffer=handles[View].shaderIndex};
            ViewConstants view{};
            view.current = params.culling;
            view.previous = view.current;
            populateViewConstantsBases(view);
            GPUSceneGPUInstanceRecord instance;
            instance.identity[3] = test.twoSided ? 2u : 0u; // two-sided unless testing single-sided backface rejection
            std::array<uint32_t,21> bins{};
            bins[4]=bins[5]=1; bins[6]=bins[7]=extent; bins[9]=0; // reserved
            bins[10]=caps.subPixelPrecisionBits; bins[11]=handles[Pixels].shaderIndex;
            GROUP_REQUIRE(upload(Header,&active,sizeof(active))); GROUP_REQUIRE(upload(Groups,&group,sizeof(group)));
            GROUP_REQUIRE(upload(Params,&params,sizeof(params))); GROUP_REQUIRE(upload(Pages,page.data(),page.size()));
            GROUP_REQUIRE(upload(PageTable,&table,sizeof(table))); GROUP_REQUIRE(upload(Bindings,&bindings,sizeof(bindings)));
            GROUP_REQUIRE(upload(Instances,&instance,sizeof(instance))); GROUP_REQUIRE(upload(Bins,bins.data(),sizeof(bins)));
            GROUP_REQUIRE(upload(View,&view,sizeof(view)));
            std::vector<uint64_t> reference;
            for (uint32_t variant = 0; variant < pipelines.size(); ++variant) {
                std::vector<uint64_t> pixels(pixelCount+16,0);
                std::fill(pixels.begin()+pixelCount,pixels.end(),0x1234567887654321ull);
                GROUP_REQUIRE(upload(Pixels,pixels.data(),pixels.size()*8));
                if (submitted) { GROUP_REQUIRE(fence->reset()); GROUP_REQUIRE(pool->reset()); }
                GROUP_REQUIRE(commands->begin()); GROUP_REQUIRE(commands->bindBindlessHeap(*heap));
                GROUP_REQUIRE(commands->bindExecution(pipelines[variant]->execution()));
                MeshletStreamUserPush push{.pageBuffer=handles[Pages].shaderIndex, .activeGroupBuffer=handles[Groups].shaderIndex,
                    .pageTableBuffer=handles[PageTable].shaderIndex, .paramsBuffer=handles[Params].shaderIndex,
                    .activeHeaderBuffer=handles[Header].shaderIndex, .traversalPhase=index%2,
                    .rasterBindingsBuffer=handles[Bindings].shaderIndex, .hybridClusterBuffer=handles[Bins].shaderIndex};
                GROUP_REQUIRE(commands->pushBindlessData(&push,sizeof(push)));
                GROUP_REQUIRE(commands->dispatch(2,1,1)); // second group must reject out-of-list work
                BufferBarrierDesc barrier{.buffer=buffers[Pixels].get(),
                    .before={PipelineStageBits::ComputeShader,AccessBits::ShaderWrite},
                    .after={PipelineStageBits::Transfer,AccessBits::TransferRead}};
                GROUP_REQUIRE(commands->synchronize({.buffers={&barrier,1}}));
                auto src=buffers[Pixels]->slice({0,readback->desc().size}); auto dst=readback->slice({0,readback->desc().size});
                if (!src || !dst) { return RHITestResult::fail("Invalid readback slice"); } GROUP_REQUIRE(commands->copyBuffer(*src,*dst));
                GROUP_REQUIRE(commands->end()); CommandBuffer* list[]={commands.get()};
                GROUP_REQUIRE(queue->submit({.commandBuffers={list,1},.signalFence=fence.get()}));
                GROUP_REQUIRE(fence->wait()); submitted=true; readback->invalidate();
                const void* mapped=readback->map();
                if (!mapped) { return RHITestResult::fail("Readback map failed"); }
                std::memcpy(pixels.data(),mapped,pixels.size()*8); readback->unmap();
                const auto covered=std::count_if(pixels.begin(),pixels.begin()+pixelCount,[](uint64_t v){return v!=0;});
                const bool guardOk = std::all_of(pixels.begin()+pixelCount,pixels.end(),[](uint64_t v){return v==0x1234567887654321ull;});
                const bool coverageOk = test.expectCoverage < 0 ? true : ((covered > 0) == (test.expectCoverage != 0 && test.triangles && !test.fault));
                if (!coverageOk || !guardOk) {
                    return RHITestResult::fail("Missing coverage or guard corruption case="+std::to_string(index)+" variant="+entries[variant]);
                }
                if (variant == 0 && test.expectCoverage < 0 && covered > 0) { ++singleSidedCoveredCases; }
                for (size_t i=0; i<pixelCount; ++i) {
                    if (pixels[i] && uint32_t(pixels[i]) != ((372u<<7u)|test.selected)) {
                        return RHITestResult::fail("Unexpected triangle/stable record ID case="+std::to_string(index));
                    }
                }
                if (!variant) { reference=pixels; }
                else if (pixels!=reference) { return RHITestResult::fail("Packed depth/visibility mismatch case="+std::to_string(index)+" variant="+entries[variant]); }
            }
            ++index;
        }
        if (singleSidedCoveredCases != 1) {
            return RHITestResult::fail("Expected exactly 1 of 2 opposite single-sided windings to pass backface cull, got " +
                std::to_string(singleSidedCoveredCases));
        }
        return RHITestResult::pass(std::to_string(cases.size())+" cases x seven entrypoints (WorkControl, Group32/64/128, Group32Micro/Scanline/Adaptive): tail vertices/triangles, isolated triangle IDs, micro/sliver/horizontal/backface shapes, float3/4, reversed Z, reflected transforms, rejected pages and guard pixels; packed output byte-equal");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamGroupRasterTest);

class SwWorkloadCaptureObserver final : public IRenderDebugObserver {
public:
    bool capture = false;
    bool requiresResourceReadback() const override { return false; }
    void compiled(debug::DebugValue) override {}
    void beginExecution(Device& device, debug::DebugEvidenceStamp, RenderSubsystemHost*) override { device_ = &device; }
    void endExecution(bool) override {}
    void boundary(CommandBuffer& commands, std::string_view checkpoint, uint32_t,
        std::string_view pass, std::span<const DebugResourceBinding> resources, const debug::DebugValue& values) override
    {
        if (!capture || pass != "VBuffer" || (checkpoint != "StreamEarlyWorkload" && checkpoint != "StreamLateWorkload")) { return; }
        for (const auto& resource : resources) {
            if (!resource.id.ends_with(".workload") || !resource.buffer) { continue; }
            const uint64_t bytes = std::min<uint64_t>(resource.buffer->desc().size, VisibilityHybridRasterizer::kWorkloadBufferBytes);
            Copy copy;
            copy.phase = std::string(checkpoint);
            copy.shader = values;
            copy.bytes = bytes;
            if (!device_->createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback}).transform([&](auto v) { copy.buffer = std::move(v); })) {
                return;
            }
            BufferBarrierDesc barrier{
                .buffer = resource.buffer,
                .before = resourceSyncScope(resource.state, PipelineStageBits::AllCommands),
                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
            };
            if (!commands.synchronize({.buffers = {&barrier, 1}})) { return; }
            auto src = resource.buffer->slice({0, bytes});
            auto dst = copy.buffer->slice({0, bytes});
            if (!src || !dst || !commands.copyBuffer(*src, *dst)) { return; }
            std::swap(barrier.before, barrier.after);
            if (!commands.synchronize({.buffers = {&barrier, 1}})) { return; }
            copies_.push_back(std::move(copy));
        }
    }

    struct Sample {
        std::string phase;
        debug::DebugValue shader;
        std::array<uint64_t, VisibilityHybridRasterizer::kWorkloadCounterCount> counters{};
    };

    std::vector<Sample> takeSamples()
    {
        std::vector<Sample> out;
        for (auto& copy : copies_) {
            copy.buffer->invalidate();
            const void* mapped = copy.buffer->map();
            if (!mapped) { continue; }
            Sample sample;
            sample.phase = std::move(copy.phase);
            sample.shader = std::move(copy.shader);
            std::memcpy(sample.counters.data(), mapped, std::min<size_t>(copy.bytes, sizeof(sample.counters)));
            copy.buffer->unmap();
            out.push_back(std::move(sample));
        }
        copies_.clear();
        return out;
    }

private:
    struct Copy {
        std::string phase;
        debug::DebugValue shader;
        std::unique_ptr<Buffer> buffer;
        uint64_t bytes = 0;
    };
    Device* device_ = nullptr;
    std::vector<Copy> copies_;
};

class StreamSwRasterFastPathABTest final : public RHITest {
public:
    StreamSwRasterFastPathABTest() { type = RHITestType::Rendering; name = "stream_sw_raster_fastpath_ab"; }
    RHITestResult run(RHITestContext& context) override
    {
        using Json = nlohmann::json;
        RenderGraphPreviewRenderer preview;
        const auto init = initializeSharedPreview(preview, context.enableValidation, false);
        if (hasError(init, Error::Unsupported)) { return RHITestResult::skip("Requires mesh shaders"); }
        if (!init) { return RHITestResult::fail(preview.lastLog()); }
        const auto& caps = preview.device()->capabilities();
        if (!caps.shaderBufferInt64Atomics || caps.subgroupSize != 32 || caps.minSubgroupSize != 32 || caps.maxSubgroupSize != 32) {
            return RHITestResult::skip("Requires fixed wave32 and 64-bit buffer atomics");
        }
        const char* abEnv = std::getenv("METALLIC_RUN_SW_RASTER_AB");
        const bool runTimingAB = abEnv && std::string_view(abEnv) == "1" && !context.enableValidation;

        struct SceneSpec {
            const char* id;
            const char* path;
            uint32_t width, height;
            float maxPixels;
            bool requirePreCooked;
            Json camera;
        };
        const std::vector<SceneSpec> scenes = {
            {"Bunny-max8", "Asset/StandfordBunny/scene.gltf", 640u, 480u, 8.0f, false,
                {{"eye", {-0.0168404f, 0.110154f, 0.22f}}, {"center", {-0.0168404f, 0.110154f, -0.00153695f}},
                 {"up", {0.0f, 1.0f, 0.0f}}, {"fovDegrees", 45.0f}, {"projection", "perspective"}, {"znear", 0.001f}, {"zfar", 10.0f}}},
            {"Bunny-max32", "Asset/StandfordBunny/scene.gltf", 640u, 480u, 32.0f, false,
                {{"eye", {-0.0168404f, 0.110154f, 0.22f}}, {"center", {-0.0168404f, 0.110154f, -0.00153695f}},
                 {"up", {0.0f, 1.0f, 0.0f}}, {"fovDegrees", 45.0f}, {"projection", "perspective"}, {"znear", 0.001f}, {"zfar", 10.0f}}},
            {"ABeautifulGame-max16", "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf", 1280u, 720u, 16.0f, true,
                {{"eye", {0.0f, 0.42f, 1.15f}}, {"center", {0.0f, 0.075f, 0.0f}}, {"up", {0.0f, 1.0f, 0.0f}},
                 {"fovDegrees", 45.0f}, {"projection", "perspective"}, {"znear", 0.001f}, {"zfar", 10000.0f}}},
            {"Sponza-max32", "Asset/Sponza/glTF/Sponza.gltf", 1280u, 720u, 32.0f, false,
                {{"eye", {-3.325359f, 9.545668f, -0.429330f}}, {"center", {31.658249f, -17.904564f, -5.697884f}}, {"up", {0.0f, 1.0f, 0.0f}},
                 {"fovDegrees", 45.0f}, {"projection", "perspective"}, {"znear", 0.018548f}, {"zfar", 1854.789185f}}},
        };
        constexpr std::array<const char*, 4> kVariants = {"off", "micro", "scanline", "adaptive"};
        constexpr std::array<const char*, 64> kCounterNames = {
            "clusters", "triangles", "uniqueVertices", "nonemptyTriangles", "bboxVisits",
            "coveredSamples", "atomicAttempts", "bboxRows", "emptyTriangles", "sumWaveMaxRows", "activeTriangleLanes",
            "launchedTriangleLanes", "bboxArea1To4", "bboxArea5To16", "maxBboxWidth", "invalidClusters",
            "rejectedZeroArea", "rejectedBackface", "rejectedEmptyBounds", "rejectedDegeneratePlane", "nonemptyZeroCovered",
            "bbox1x1Triangles", "bboxSmallRectTriangles", "bboxWideTriangles", "bboxWideVisits", "bboxWideCovered",
            "bboxWidth1", "bboxWidth2", "bboxWidth3To4", "bboxWidth5To8", "bboxWidth9To16", "bboxWidth17To32", "bboxWidth33To64", "bboxWidth65Plus",
            "bboxHeight1", "bboxHeight2", "bboxHeight3To4", "bboxHeight5To8", "bboxHeight9To16", "bboxHeight17To32", "bboxHeight33To64", "bboxHeight65Plus",
            "clusterTri0", "clusterTri1To16", "clusterTri17To32", "clusterTri33To48", "clusterTri49To64",
            "clusterTri65To80", "clusterTri81To96", "clusterTri97To112", "clusterTri113To128",
            "clusterVert0", "clusterVert1To16", "clusterVert17To32", "clusterVert33To48", "clusterVert49To64",
            "clusterVert65To80", "clusterVert81To96", "clusterVert97To112", "clusterVert113To128",
            "clustersVertexCapStarved", "clustersTriangleCapFull", "maxBboxHeight", "bbox1x1ZeroCovered",
        };

        Json report = {{"version", 1}, {"validation", context.enableValidation},
            {"timingAB", runTimingAB}, {"scenes", Json::array()}};

        for (const auto& scene : scenes) {
            const auto sourcePath = std::filesystem::path(PROJECT_SOURCE_DIR) / scene.path;
            if (!std::filesystem::exists(sourcePath)) { continue; }
            if (scene.requirePreCooked && !std::filesystem::exists(std::filesystem::path(sourcePath.string() + ".meshstream.bin"))) {
                continue;
            }
            RenderGraph graph;
            if (!graph.addNode("VisibilityBufferPass", "VBuffer", {
                    {"path", scene.path},
                    {"visualization", "triangle"},
                    {"autoLod", false},
                    {"lodLevel", 0},
                    {"hybridRaster", true},
                    {"clusterPrebin", true},
                    {"asyncSoftwareRaster", false},
                    {"softwareRasterMaxPixels", scene.maxPixels},
                    {"softwareRasterCompileFastPathVariants", true},
                    {"softwareRasterFastPath", "off"},
                    {"softwareRasterWorkload", false},
                    {"camera", scene.camera}}) ||
                !graph.markOutput("VBuffer.visibility") ||
                !graph.markOutput("VBuffer.depth")) {
                return RHITestResult::fail(std::string(scene.id) + ": graph build failed");
            }
            const auto node = graph.findNode("VBuffer")->id;
            const auto settledGeometry = [&]() -> std::optional<uint32_t> {
                const auto& streams = preview.executionStats().streaming;
                const auto stream = std::ranges::find(streams, "VBuffer", &SceneStreamingProfile::passName);
                if (stream == streams.end() || stream->feedbackFrame == UINT64_MAX || stream->gpuLoadRequests ||
                    stream->pendingPages || stream->geometryPendingTasks || stream->geometryPendingPatches) {
                    return std::nullopt;
                }
                return stream->geometryPublicationRevision;
            };
            // Attach the observer BEFORE initial graph compile/priming (capture=false) so
            // enabling capture for Step 1 never triggers a late RenderGraphExecutor recompile
            // that would reset streamRuntime_ back to coarse root clusters while frozen.
            SwWorkloadCaptureObserver observer;
            observer.capture = false;
            struct ObserverGuard {
                RenderGraphPreviewRenderer& p;
                ~ObserverGuard() { p.setDebugObserver(nullptr); }
            } observerGuard{preview};
            preview.setDebugObserver(&observer);

            // Prime streaming & HZB until settled, then freeze the cut for exact A/B parity.
            std::optional<uint32_t> settledRev;
            std::vector<uint32_t> prevVis;
            constexpr uint32_t kMaxPrimeFrames = 48;
            for (uint32_t f = 0; f < kMaxPrimeFrames; ++f) {
                if (!preview.render(graph, scene.width, scene.height, "VBuffer.visibility")) {
                    return RHITestResult::fail(std::string(scene.id) + ": prime render failed: " + preview.lastLog());
                }
                const auto current = settledGeometry();
                if (f >= 4 && current && current == settledRev && preview.pixels() == prevVis) { break; }
                settledRev = current;
                if (current) { prevVis = preview.pixels(); }
            }
            if (!graph.setNodeRuntimeProperty(node, "benchmarkFreezeStreaming", true)) {
                return RHITestResult::fail(std::string(scene.id) + ": freeze failed");
            }
            for (uint32_t f = 0; f < 2; ++f) {
                if (!preview.render(graph, scene.width, scene.height, "VBuffer.visibility")) {
                    return RHITestResult::fail(std::string(scene.id) + ": frozen settle failed: " + preview.lastLog());
                }
            }

            // 1. Capture 64-counter diagnostic SW workload breakdown (never enters timed frames).
            observer.capture = true;
            graph.setNodeRuntimeProperty(node, "softwareRasterWorkload", true);
            if (!preview.render(graph, scene.width, scene.height, "VBuffer.visibility")) {
                return RHITestResult::fail(std::string(scene.id) + ": workload capture failed: " + preview.lastLog());
            }
            if (auto* dev = preview.device()) { (void)dev->waitIdle(); }
            observer.capture = false;
            preview.setDebugObserver(nullptr);
            graph.setNodeRuntimeProperty(node, "softwareRasterWorkload", false);

            const auto samples = observer.takeSamples();
            if (samples.empty()) {
                return RHITestResult::fail(std::string(scene.id) + ": no SW workload samples captured");
            }
            Json workloadJson = Json::object();
            uint64_t totalClusters = 0, totalTriangles = 0;
            for (const auto& s : samples) {
                const auto& c = s.counters;
                totalClusters += c[0];
                totalTriangles += c[1];
                // Mathematical invariants across all 64 counters.
                const uint64_t rejectedSum = c[16] + c[17] + c[18] + c[19];
                if (rejectedSum != c[8] || c[3] + c[8] != c[1]) {
                    return RHITestResult::fail(std::string(scene.id) + " " + s.phase +
                        ": setup rejection sum mismatch (" + std::to_string(rejectedSum) + " vs empty=" +
                        std::to_string(c[8]) + ", nonempty=" + std::to_string(c[3]) + ", total=" + std::to_string(c[1]) + ")");
                }
                uint64_t widthSum = 0, heightSum = 0, triBucketSum = 0, vertBucketSum = 0;
                for (size_t b = 0; b < 8; ++b) { widthSum += c[26 + b]; heightSum += c[34 + b]; }
                for (size_t b = 0; b < 9; ++b) { triBucketSum += c[42 + b]; vertBucketSum += c[51 + b]; }
                if (widthSum != c[3] || heightSum != c[3] || triBucketSum != c[0] || vertBucketSum != c[0]) {
                    return RHITestResult::fail(std::string(scene.id) + " " + s.phase + ": histogram bucket sum mismatch");
                }
                if (c[20] > c[3] || c[63] > c[21] || c[25] > c[24] || c[21] + c[22] + c[23] > c[3]) {
                    return RHITestResult::fail(std::string(scene.id) + " " + s.phase + ": sub-category bound violation");
                }
                Json named = Json::object();
                for (size_t i = 0; i < kCounterNames.size(); ++i) { named[kCounterNames[i]] = c[i]; }
                workloadJson[s.phase] = {{"shader", s.shader}, {"counters", named}};
            }
            if (totalClusters == 0 || totalTriangles == 0) {
                std::string phaseSummary;
                for (const auto& s : samples) {
                    if (!phaseSummary.empty()) { phaseSummary += ", "; }
                    phaseSummary += s.phase + "(clusters=" + std::to_string(s.counters[0]) +
                        ",tris=" + std::to_string(s.counters[1]) + ")";
                }
                return RHITestResult::fail(std::string(scene.id) +
                    ": expected non-zero SW clusters and triangles (totalClusters=" + std::to_string(totalClusters) +
                    ", totalTriangles=" + std::to_string(totalTriangles) + ", phases=[" + phaseSummary + "])");
            }

            // 2. Verify exact byte-for-byte visibility + depth parity across all 4 variants + distinct SPIR-V hashes.
            std::vector<uint32_t> refVis, refDepth;
            Json identities = Json::object();
            std::vector<std::string> seenHashes;
            for (const char* variant : kVariants) {
                graph.setNodeRuntimeProperty(node, "softwareRasterFastPath", std::string(variant));
                if (!preview.render(graph, scene.width, scene.height, "VBuffer.visibility")) {
                    return RHITestResult::fail(std::string(scene.id) + " variant=" + variant + " vis render failed: " + preview.lastLog());
                }
                const auto vis = preview.pixels();
                const auto& streams = preview.executionStats().streaming;
                const auto stream = std::ranges::find(streams, "VBuffer", &SceneStreamingProfile::passName);
                if (stream == streams.end() || stream->softwareRasterIdentity.empty()) {
                    return RHITestResult::fail(std::string(scene.id) + " variant=" + variant + ": missing softwareRasterIdentity");
                }
                const Json ident = Json::parse(stream->softwareRasterIdentity);
                if (ident.at("fastPath") != std::string(variant) || ident.at("groupSize") != 32u ||
                    ident.at("spirvFnv1a64").get<std::string>().empty()) {
                    return RHITestResult::fail(std::string(scene.id) + " variant=" + variant + ": wrong identity " + ident.dump());
                }
                identities[variant] = ident;
                seenHashes.push_back(ident.at("spirvFnv1a64").get<std::string>());
                if (!preview.render(graph, scene.width, scene.height, "VBuffer.depth")) {
                    return RHITestResult::fail(std::string(scene.id) + " variant=" + variant + " depth render failed: " + preview.lastLog());
                }
                const auto depth = preview.pixels();
                if (std::string_view(variant) == "off") {
                    refVis = vis;
                    refDepth = depth;
                    const size_t covered = std::count_if(refVis.begin(), refVis.end(), [](uint32_t v) { return v != 0; });
                    if (covered < 1000) {
                        return RHITestResult::fail(std::string(scene.id) + ": insufficient visibility coverage (" + std::to_string(covered) + ")");
                    }
                } else {
                    if (vis != refVis) {
                        return RHITestResult::fail(std::string(scene.id) + " variant=" + variant + ": visibility output not byte-identical");
                    }
                    if (depth != refDepth) {
                        return RHITestResult::fail(std::string(scene.id) + " variant=" + variant + ": depth output not byte-identical");
                    }
                }
            }
            // All 4 entrypoints must have distinct SPIR-V hashes.
            std::sort(seenHashes.begin(), seenHashes.end());
            if (std::adjacent_find(seenHashes.begin(), seenHashes.end()) != seenHashes.end()) {
                return RHITestResult::fail(std::string(scene.id) + ": candidate fast-path variants did not produce distinct SPIR-V hashes");
            }

            Json sceneJson = {
                {"id", scene.id}, {"path", scene.path}, {"width", scene.width}, {"height", scene.height},
                {"maxPixels", scene.maxPixels}, {"byteExactAcrossVariants", true},
                {"identities", identities}, {"workload", workloadJson},
            };

            // 3. Optional 3-round interleaved timing A/B (only when METALLIC_RUN_SW_RASTER_AB=1 and validation OFF).
            if (runTimingAB) {
                constexpr uint32_t kRounds = 3;
                constexpr uint32_t kWarmup = 16;
                constexpr uint32_t kTimed = 32;
                Json roundsJson = Json::array();
                auto medianOf = [](std::vector<double> v) -> double {
                    if (v.empty()) { return 0.0; }
                    std::sort(v.begin(), v.end());
                    const size_t n = v.size();
                    return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
                };
                // Drain completed stats from prior prime, diagnostic, and parity frames before timing.
                if (auto* dev = preview.device()) { (void)dev->waitIdle(); }
                (void)preview.collectCompletedGpuExecutionStats();
                for (uint32_t r = 0; r < kRounds; ++r) {
                    std::array<const char*, 4> order = kVariants;
                    if (r & 1u) { std::reverse(order.begin(), order.end()); }
                    Json roundRow = {{"round", r}, {"order", order}, {"variants", Json::object()}};
                    for (const char* variant : order) {
                        graph.setNodeRuntimeProperty(node, "softwareRasterFastPath", std::string(variant));
                        std::vector<double> earlySw, lateSw, totalSw, vbufferMs, graphMs;
                        for (uint32_t f = 0; f < kWarmup + kTimed; ++f) {
                            if (!preview.render(graph, scene.width, scene.height, "VBuffer.visibility", false)) {
                                return RHITestResult::fail(std::string(scene.id) + ": timing render failed");
                            }
                            std::vector<RenderGraphExecutionStats> completed;
                            const auto collected = preview.collectCompletedGpuExecutionStats()
                                .transform([&](auto v) { completed = std::move(v); });
                            if (!collected || completed.size() != 1 || !completed[0].gpuTimingAvailable || completed[0].profilingOverflow) {
                                return RHITestResult::fail(std::string(scene.id) + " variant=" + variant + " frame=" + std::to_string(f) +
                                    ": invalid GPU timestamp frame (ok=" + std::to_string(bool(collected)) +
                                    ", count=" + std::to_string(completed.size()) +
                                    ", timingAvail=" + std::to_string(!completed.empty() && completed[0].gpuTimingAvailable) +
                                    ", overflow=" + std::to_string(!completed.empty() && completed[0].profilingOverflow) + ")");
                            }
                            if (f < kWarmup) { continue; }
                            const auto& st = completed[0];
                            double eSw = 0.0, lSw = 0.0, vb = 0.0;
                            for (const auto& n : st.nodes) {
                                if (n.name != "VBuffer") { continue; }
                                if (n.gpuTimingAvailable) { vb = n.gpuMilliseconds; }
                                for (const auto& sec : n.sections) {
                                    if (!sec.gpuTimingAvailable || sec.parent >= n.sections.size()) { continue; }
                                    const auto& parentName = n.sections[sec.parent].name;
                                    if (sec.name == "Software raster" && parentName == "Stream early") { eSw += sec.gpuMilliseconds; }
                                    if (sec.name == "Software raster" && parentName == "Stream late") { lSw += sec.gpuMilliseconds; }
                                }
                            }
                            earlySw.push_back(eSw);
                            lateSw.push_back(lSw);
                            totalSw.push_back(eSw + lSw);
                            vbufferMs.push_back(vb);
                            graphMs.push_back(st.gpuMilliseconds);
                        }
                        roundRow["variants"][variant] = {
                            {"earlySwMs", medianOf(earlySw)},
                            {"lateSwMs", medianOf(lateSw)},
                            {"totalSwMs", medianOf(totalSw)},
                            {"vbufferMs", medianOf(vbufferMs)},
                            {"graphMs", medianOf(graphMs)},
                        };
                    }
                    roundsJson.push_back(std::move(roundRow));
                }
                sceneJson["timingRounds"] = std::move(roundsJson);
                for (const char* variant : {"micro", "scanline", "adaptive"}) {
                    double sumRatio = 0.0;
                    for (uint32_t r = 0; r < kRounds; ++r) {
                        const double a = sceneJson["timingRounds"][r]["variants"]["off"]["totalSwMs"].get<double>();
                        const double b = sceneJson["timingRounds"][r]["variants"][variant]["totalSwMs"].get<double>();
                        sumRatio += (a > 0.0 ? b / a : 1.0);
                    }
                    const double pct = 100.0 * (sumRatio / kRounds - 1.0);
                    spdlog::info("[SwRasterAB] {} variant={} 3-round mean totalSw delta={:+.2f}%", scene.id, variant, pct);
                }
            }
            if (workloadJson.contains("StreamEarlyWorkload")) {
                const auto& c = workloadJson["StreamEarlyWorkload"]["counters"];
                const uint64_t tot = c.at("triangles").get<uint64_t>();
                const uint64_t emp = c.at("emptyTriangles").get<uint64_t>();
                const uint64_t non = c.at("nonemptyTriangles").get<uint64_t>();
                spdlog::info("[SwWorkload] {} Early: clusters={} tris={} rejected={} ({:.1f}%: zero={} back={} emptyBbox={} degen={}) nonempty={} (zeroCov={} 1x1={} 1x1ZeroCov={} smallRect={} wide={} wideVisits={} wideCov={} starvedClusters={})",
                    scene.id, c.at("clusters").get<uint64_t>(), tot, emp, tot ? 100.0 * double(emp) / double(tot) : 0.0,
                    c.at("rejectedZeroArea").get<uint64_t>(), c.at("rejectedBackface").get<uint64_t>(),
                    c.at("rejectedEmptyBounds").get<uint64_t>(), c.at("rejectedDegeneratePlane").get<uint64_t>(),
                    non, c.at("nonemptyZeroCovered").get<uint64_t>(), c.at("bbox1x1Triangles").get<uint64_t>(),
                    c.at("bbox1x1ZeroCovered").get<uint64_t>(), c.at("bboxSmallRectTriangles").get<uint64_t>(),
                    c.at("bboxWideTriangles").get<uint64_t>(), c.at("bboxWideVisits").get<uint64_t>(),
                    c.at("bboxWideCovered").get<uint64_t>(), c.at("clustersVertexCapStarved").get<uint64_t>());
            }
            report["scenes"].push_back(std::move(sceneJson));
        }

        std::filesystem::create_directories(context.outputDirectory);
        std::ofstream out(context.outputDirectory / "SwRasterFastPathAB.json");
        out << report.dump(2) << '\n';
        if (!out) { return RHITestResult::fail("Failed writing SwRasterFastPathAB.json"); }
        return RHITestResult::pass(runTimingAB
            ? "Sponza/Bunny 64-counter attribution, 4-variant byte-exact visibility/depth parity, and 3-round interleaved A/B complete"
            : "Sponza/Bunny 64-counter attribution and 4-variant byte-exact visibility/depth parity verified (set METALLIC_RUN_SW_RASTER_AB=1 with --rhi-no-validation for 3-round GPU timing)");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamSwRasterFastPathABTest);
#undef GROUP_REQUIRE
} // namespace
} // namespace metallic::tests
