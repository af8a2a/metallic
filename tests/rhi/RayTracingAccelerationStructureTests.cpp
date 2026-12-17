#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "RHITest.h"
#include "TestComputeProgram.h"
#include "TestResourceParameters.h"
#include "harness/Fixtures.h"
#include "harness/RayQueryFixture.h"

#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/Streamer/MeshletStreamCLAS.h"
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/Scene.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace metallic::tests {
namespace {

class RayTracingAccelerationStructureBarrierTest : public RHITest {
public:
    RayTracingAccelerationStructureBarrierTest()
    {
        type = RHITestType::Resource;
        name = "ray_tracing_acceleration_structure_barriers";
    }

    RHITestResult run(RHITestContext& context) override
    {
        auto deviceResult = bench::createTestDevice(context, render::DeviceDesc{
            .applicationName = "Metallic AS Barrier Test",
            .enableValidation = context.enableValidation,
            .enableRayTracingAccelerationStructure = true,
            .enableRayQuery = true,
            .enableAsyncCompute = true,
        });
        if (!deviceResult) {
            return render::hasError(deviceResult, render::Error::Unsupported)
                ? RHITestResult::skip("ray tracing acceleration structures unavailable")
                : RHITestResult::fail(std::string("createDevice returned ") + render::resultToString(deviceResult));
        }
        auto device = std::move(*deviceResult);
        auto accelerationStructureResult = device->createRayTracingAccelerationStructure({
            .type = render::RayTracingAccelerationStructureType::TopLevel,
            .size = 4096,
        });
        if (!accelerationStructureResult) {
            return RHITestResult::fail("failed to create AS barrier resource");
        }
        auto accelerationStructure = std::move(*accelerationStructureResult);
        // The compute-queue recording/submission below validates actual queue support.
        if (!accelerationStructure->memoryInfo().allocationId) {
            return RHITestResult::fail("AS allocation metadata is invalid");
        }
        auto* queue = device->getQueue(render::QueueType::Compute);
        if (!queue) { queue = device->getQueue(render::QueueType::Graphics); }
        if (!queue) { return RHITestResult::fail("no AS build queue is available"); }
        auto poolResult = device->createCommandPool(*queue);
        if (!poolResult) { return RHITestResult::fail("failed to create AS barrier command pool"); }
        auto pool = std::move(*poolResult);
        auto commandsResult = pool->createCommandBuffer();
        if (!commandsResult) { return RHITestResult::fail("failed to create AS barrier commands"); }
        auto commands = std::move(*commandsResult);
        if (!commands->begin()) { return RHITestResult::fail("failed to begin AS barrier commands"); }
        const render::AccelerationStructureBarrierDesc invalidBarrier;
        if (!render::hasError(commands->synchronize({.accelerationStructures = std::span(&invalidBarrier, 1)}),
                render::Error::InvalidArgument) || commands->synchronizationStats().calls != 0) {
            return RHITestResult::fail("invalid AS barriers must be rejected before recording");
        }
        const render::AccelerationStructureBarrierDesc barriers[]{
            {.accelerationStructure = accelerationStructure.get(),
                .before = {render::PipelineStageBits::AccelerationStructureBuild, render::AccessBits::AccelerationStructureWrite},
                .after = {render::PipelineStageBits::ComputeShader, render::AccessBits::AccelerationStructureRead}},
            {.accelerationStructure = accelerationStructure.get(),
                .before = {render::PipelineStageBits::AccelerationStructureBuild, render::AccessBits::AccelerationStructureRead},
                .after = {render::PipelineStageBits::ComputeShader, render::AccessBits::AccelerationStructureRead}},
        };
        if (!commands->synchronize({.accelerationStructures = barriers})) {
            return RHITestResult::fail("compute AS build-to-read barriers were rejected");
        }
        const auto stats = commands->synchronizationStats();
        if (stats.calls != 1 || stats.memoryBarriers != 1 || stats.coalescedResources != 2 || stats.imageTransitions != 0) {
            return RHITestResult::fail("AS dependencies were not coalesced into a memory barrier");
        }
        const std::weak_ptr<void> allocation = accelerationStructure->retainAllocation();
        accelerationStructure.reset();
        if (allocation.expired()) { return RHITestResult::fail("AS barrier commands did not retain the allocation"); }
        if (!commands->end()) { return RHITestResult::fail("failed to end AS barrier commands"); }
        commands.reset();
        pool.reset();
        if (!allocation.expired()) { return RHITestResult::fail("cancelled AS barrier recording leaked the allocation"); }
        return RHITestResult::pass("Validated compute AS barriers, allocation metadata, coalescing and retention");
    }
};

class SceneNonGeometryTransformSyncTest final : public RHITest {
public:
    SceneNonGeometryTransformSyncTest()
    {
        type = RHITestType::Resource;
        name = "scene_path_trace_non_geometry_transform_sync";
    }

    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        auto result = bench::createTestDevice(context, {
            .applicationName = "Non-geometry transform sync test",
            .enableValidation = context.enableValidation,
            .enableRayTracingAccelerationStructure = true,
        }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!result) {
            return render::hasError(result, render::Error::Unsupported)
                ? RHITestResult::skip("ray tracing acceleration structures unavailable")
                : RHITestResult::fail(std::string("device creation failed: ") + toString(result));
        }
        auto* queue = device->getQueue(render::QueueType::Graphics);
        auto* accelerationQueue = device->getQueue(render::QueueType::Compute);
        if (queue == nullptr) { return RHITestResult::fail("graphics queue unavailable"); }
        if (accelerationQueue == nullptr) { accelerationQueue = queue; }

        const auto directory = context.outputDirectory / "non-geometry-transform";
        std::filesystem::create_directories(directory);
        const auto path = directory / "scene.gltf";
        {
            const float triangle[] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
            std::ofstream binary(directory / "triangle.bin", std::ios::binary);
            binary.write(reinterpret_cast<const char*>(triangle), sizeof(triangle));
            std::ofstream gltf(path);
            gltf << R"json({
                "asset":{"version":"2.0"},"scene":0,
                "scenes":[{"nodes":[0,1,2]}],
                "nodes":[
                    {"name":"Light only","extensions":{"KHR_lights_punctual":{"light":0}}},
                    {"name":"Camera only","camera":0},
                    {"name":"Light with geometry child","children":[3],"extensions":{"KHR_lights_punctual":{"light":0}}},
                    {"name":"Geometry","mesh":0}
                ],
                "cameras":[{"type":"perspective","perspective":{"yfov":0.8,"znear":0.1}}],
                "extensionsUsed":["KHR_lights_punctual"],
                "extensions":{"KHR_lights_punctual":{"lights":[{"type":"point","intensity":10}]}},
                "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
                "buffers":[{"uri":"triangle.bin","byteLength":36}],
                "bufferViews":[{"buffer":0,"byteLength":36}],
                "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}]
            })json";
        }
        scene::Scene scene;
        if (!scene.load(path)) { return RHITestResult::fail(scene.lastLoadResult().error); }
        render::ScenePathTraceResources resources;
        std::string log;
        result = resources.beginPrepareAsync(*device, *queue, {{"path", path.string()}}, scene, log);
        bool complete = false;
        scene::SceneLoadProgress progress;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (result && !complete && std::chrono::steady_clock::now() < deadline) {
            result = resources.pumpPrepareAsync(10.0, progress, log).transform([&](auto value) { complete = std::move(value); });
            if (!complete) { std::this_thread::yield(); }
        }
        if (!result || !complete || !resources.valid()) {
            return RHITestResult::fail("resource preparation failed: " + log);
        }
        const uint64_t revision = resources.revision();
        auto* const materials = resources.materialBuffer();
        // Simulate consecutive drag updates through the same API as the gizmo.
        for (int step = 0; step < 16; ++step) {
            for (int node : {0, 1}) {
                auto moved = scene.nodes()[node].worldMatrix;
                moved.a03 += 0.1f;
                if (!scene.setObjectWorldMatrix(scene.objectForNode(node).entity(), moved)) {
                    return RHITestResult::fail("non-geometry node edit failed");
                }
                result = resources.syncRuntimeScene(&scene, log);
                if (!result || resources.revision() != revision ||
                    resources.materialBuffer() != materials) {
                    return RHITestResult::fail("light/camera drag rebuilt geometry resources: " + log);
                }
            }
        }
        const float oldMinX = resources.bounds().min.x;
        auto parent = scene.nodes()[2].localMatrix;
        parent.a03 += 3.0f;
        if (!scene.setNodeLocalMatrix(2, parent)) {
            return RHITestResult::fail("light parent edit failed");
        }
        result = resources.syncRuntimeScene(&scene, log);
        if (!result || resources.revision() <= revision || resources.materialBuffer() != materials ||
            std::abs(resources.bounds().min.x - oldMinX - 3.0f) > 1e-5f) {
            return RHITestResult::fail("light parent failed to update its geometry child: " + log);
        }
        return RHITestResult::pass("32 light/camera drag steps reused geometry; geometry-parent move updated streamed instance metadata");
    }
};

METALLIC_REGISTER_RHI_TEST(SceneNonGeometryTransformSyncTest);

class MeshletStreamCLASPoolBuildTest : public RHITest {
public:
    MeshletStreamCLASPoolBuildTest()
    {
        type = RHITestType::Resource;
        name = "meshlet_stream_clas_pool_build";
    }

    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        render::Result<> result = bench::createTestDevice(context, render::DeviceDesc{
                .applicationName = "Metallic Meshlet Stream CLAS Pool Test",
                .enableValidation = context.enableValidation,
                .enableClusterAccelerationStructure = true,
            }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(std::string("createDevice returned ") + toString(result));
            }
            return RHITestResult::fail(std::string("createDevice returned ") + toString(result));
        }
        if (!device->capabilities().clusterAccelerationStructure) {
            return RHITestResult::skip("cluster acceleration structure capability is unavailable");
        }

        render::Queue* graphicsQueue = device->getQueue(render::QueueType::Graphics);
        if (graphicsQueue == nullptr) {
            return RHITestResult::fail("stream CLAS pool test device has no graphics queue");
        }

        const std::filesystem::path scenePath =
            std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/StandfordBunny/scene.gltf";
        scene::Scene loadedScene;
        if (!loadedScene.load(scenePath)) {
            return RHITestResult::fail("failed to load Stanford Bunny scene: " + loadedScene.lastLoadResult().error);
        }
        const std::filesystem::path streamAssetPath =
            context.outputDirectory / "meshlet_stream_clas_pool.meshstream.bin";
        std::string log;
        if (!scene::buildMeshletStreamAsset(
                scene::MeshletStreamAssetBuildDesc{
                    .scene = &loadedScene,
                    .sourcePath = scenePath,
                    .outputPath = streamAssetPath,
                    .compressionMode = scene::MeshletStreamPayloadCompression::ByteRle,
                },
                log)) {
            return RHITestResult::fail("buildMeshletStreamAsset failed: " + log);
        }

        scene::MeshletStreamAsset asset;
        if (!asset.open(streamAssetPath, log)) {
            return RHITestResult::fail("MeshletStreamAsset::open failed: " + log);
        }
        uint32_t pageIndex = UINT32_MAX;
        for (const scene::MeshletStreamGroupInfo& group : asset.groups()) {
            if (group.maxQuadricError == scene::kMeshletStreamTerminalGroupError) {
                pageIndex = group.pageIndex;
                break;
            }
        }
        if (pageIndex == UINT32_MAX) {
            return RHITestResult::fail("streamasset has no fallback page for CLAS pool build");
        }

        std::vector<uint8_t> decodedStorage;
        std::span<const uint8_t> decodedPayload;
        if (!scene::decodeMeshletStreamPayloadForDevice(
                asset.pages()[pageIndex],
                asset.pagePayload(pageIndex),
                decodedStorage,
                decodedPayload,
                log)) {
            return RHITestResult::fail("streamasset fallback page decode failed: " + log);
        }

        std::unique_ptr<render::Buffer> pageBuffer;
        result = device->createBuffer(render::BufferDesc{
                .size = decodedPayload.size(),
                .usage = render::BufferUsageBits::Storage |
                    render::BufferUsageBits::ShaderDeviceAddress |
                    render::BufferUsageBits::AccelerationStructureBuildInput,
                .memoryLocation = render::MemoryLocation::HostUpload,
            }).transform([&](auto rhiValue) { pageBuffer = std::move(rhiValue); });
        if (!result || pageBuffer == nullptr) {
            return RHITestResult::fail(std::string("createBuffer(stream CLAS page) returned ") + toString(result));
        }
        void* mapped = pageBuffer->map();
        if (mapped == nullptr) {
            return RHITestResult::fail("stream CLAS page buffer did not map");
        }
        std::memcpy(mapped, decodedPayload.data(), decodedPayload.size());
        pageBuffer->flush({0, decodedPayload.size()});
        pageBuffer->unmap();

        render::MeshletStreamCLASPool pool;
        result = pool.initialize(
            *device,
            render::MeshletStreamCLASPoolDesc{
                .asset = &asset,
                .maxStorageBytes = 64ull * 1024ull * 1024ull,
                .maxBuildClusters = asset.maxPageClusters(),
                .queuedFrameCount = 2,
            },
            log);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip("MeshletStreamCLASPool::initialize returned Unsupported: " + log);
            }
            return RHITestResult::fail(
                std::string("MeshletStreamCLASPool::initialize returned ") + toString(result) + ": " + log);
        }
        if (pool.stats().trackedPageCount != 0) {
            return RHITestResult::fail("stream CLAS pool eagerly tracked empty scene pages");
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
        std::unique_ptr<render::Fence> fence;
        result = device->createFence(false).transform([&](auto rhiValue) { fence = std::move(rhiValue); });
        if (!result || fence == nullptr) {
            return RHITestResult::fail(std::string("createFence returned ") + toString(result));
        }

        pool.beginFrame();
        render::MeshletStreamCLASPagePlan uploadPlan;
        if (!render::buildMeshletStreamClasPagePlan(asset.pages()[pageIndex], decodedPayload, pageIndex,
                pageIndex * asset.maxPageClusters(), uploadPlan, log)) {
            return RHITestResult::fail("Upload CLAS plan: " + log);
        }
        const render::MeshletStreamCLASPageBuild pageBuild{
            .pageIndex = pageIndex,
            .deviceOffsetBytes = 0,
            .plan = &uploadPlan,
        };
        // The pool journals CPU state changes until the next command batch,
        // including batches with no new builds. Read only after GPU completion.
        const auto publish = [&](std::span<const render::MeshletStreamCLASPageBuild> builds,
                                 bool cancel = false) -> render::Result<> {
            auto recorded = commandPool->reset();
            if (recorded) { recorded = commandBuffer->begin(); }
            if (recorded) { recorded = pool.cmdBuildPages(*commandBuffer, *pageBuffer, builds, log); }
            if (!recorded) { return recorded; }
            const render::BufferBarrierDesc hostRead{
                .buffer = pool.pageTableBuffer(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::Host, render::AccessBits::HostRead},
            };
            recorded = commandBuffer->synchronize({.buffers = {&hostRead, 1}});
            if (recorded) { recorded = commandBuffer->end(); }
            if (!recorded) { return recorded; }
            if (cancel) { return commandPool->reset(); }
            render::CommandBuffer* commands[] = {commandBuffer.get()};
            auto submitted = fence->reset();
            if (submitted) { submitted = graphicsQueue->submit({.commandBuffers = commands, .signalFence = fence.get()}); }
            if (!submitted) { return submitted; }
            return fence->wait(5'000'000'000ull);
        };
        const auto build = std::span(&pageBuild, 1);
        result = publish(build);
        if (!result) {
            return RHITestResult::fail(std::string("Initial CLAS publication failed: ") + toString(result) + " " + log);
        }

        const render::MeshletStreamCLASPoolStats builtStats = pool.stats();
        if (!pool.pageHasClas(pageIndex) ||
            pool.pageClasAddressOffset(pageIndex) == UINT32_MAX ||
            pool.clusterAddress(pageIndex, 0) == 0 ||
            pool.clusterAddressBuffer() == nullptr ||
            pool.pageTableBuffer() == nullptr ||
            pool.pageTableBuffer()->desc().size !=
                static_cast<uint64_t>(asset.pageCount()) *
                    sizeof(render::MeshletStreamCLASPageEntry) ||
            builtStats.builtPageCount != 1 ||
            builtStats.trackedPageCount != 1 ||
            builtStats.builtClusterCount != asset.pages()[pageIndex].clusterCount ||
            builtStats.frameBuiltPageCount != 1 ||
            builtStats.usedStorageBytes == 0 ||
            builtStats.usedStorageBytes > builtStats.storageBytes) {
            return RHITestResult::fail("stream CLAS pool did not retain the built fallback page");
        }
        using State = render::MeshletStreamCLASPageState;
        const auto addressOffset = pool.pageClasAddressOffset(pageIndex);
        const auto published = [&](State state, uint32_t generation) {
            auto& table = *pool.pageTableBuffer();
            const uint64_t offset = uint64_t(pageIndex) * sizeof(render::MeshletStreamCLASPageEntry);
            const auto* data = static_cast<const uint8_t*>(table.map());
            if (!data) { return false; }
            render::MeshletStreamCLASPageEntry entry;
            table.invalidate({offset, sizeof(entry)});
            std::memcpy(&entry, data + offset, sizeof(entry));
            table.unmap();
            const auto expected = state == State::Empty ? render::kInvalidMeshletStreamCLASAddressOffset : addressOffset;
            return render::meshletStreamClasPageAddressOffset(entry) == expected &&
                render::meshletStreamClasPageState(entry) == state && entry.publicationGeneration == generation;
        };
        const auto builtGeneration = uint32_t(builtStats.publicationRevision);
        if (!published(State::Active, builtGeneration)) {
            return RHITestResult::fail("stream CLAS GPU page table did not expose the built page");
        }

        pool.retirePages(std::span(&pageIndex, 1));
        const render::MeshletStreamCLASPoolStats retiringStats = pool.stats();
        if (!pool.pageHasClas(pageIndex) ||
            retiringStats.builtPageCount != 0 ||
            retiringStats.trackedPageCount != 1 ||
            retiringStats.retiringPageCount != 1) {
            return RHITestResult::fail("stream CLAS pool did not defer retired page storage");
        }
        if (!publish({}, true) || !published(State::Active, builtGeneration)) {
            return RHITestResult::fail("Cancelled retirement changed the last submitted CLAS entry");
        }
        if (!publish({}) || !published(State::Retiring, uint32_t(retiringStats.publicationRevision))) {
            return RHITestResult::fail("Empty retry did not publish the retiring CLAS page");
        }
        const auto retainedAddress = pool.clusterAddress(pageIndex, 0);
        result = publish(build);
        if (!result || !published(State::Active, uint32_t(pool.stats().publicationRevision)) ||
            pool.stats().retiringPageCount != 0 || pool.stats().builtPageCount != 1 ||
            pool.stats().totalBuiltPageCount != 1 || pool.clusterAddress(pageIndex, 0) != retainedAddress) {
            return RHITestResult::fail("Retiring CLAS was not republished at its original address");
        }
        pool.retirePages(std::span(&pageIndex, 1));
        if (!publish({}) || !published(State::Retiring, uint32_t(pool.stats().publicationRevision))) {
            return RHITestResult::fail("CLAS retirement was not republished after reactivation");
        }
        pool.beginFrame();
        if (!pool.pageHasClas(pageIndex)) {
            return RHITestResult::fail("stream CLAS pool released a retired page before the queued-frame delay");
        }
        pool.beginFrame();
        if (pool.pageHasClas(pageIndex) ||
            pool.stats().retiringPageCount != 0 ||
            pool.stats().trackedPageCount != 0 ||
            pool.stats().usedStorageBytes != 0) {
            return RHITestResult::fail("stream CLAS pool did not release retired storage after the queued-frame delay");
        }
        if (!publish({}) || !published(State::Empty, uint32_t(pool.stats().publicationRevision))) {
            return RHITestResult::fail("stream CLAS GPU page table did not clear the released page");
        }

        return RHITestResult::pass("Built and retired persistent stream CLAS page storage");
    }
};

struct TrianglesPositionFetchOutput {
    uint32_t hit = 0u;
    uint32_t pad[3]{};
    std::array<float, 4> v0{};
    std::array<float, 4> v1{};
    std::array<float, 4> v2{};
};
static_assert(sizeof(TrianglesPositionFetchOutput) == 64);

class RayTracingTrianglesBlasAndPositionFetchTest final : public RHITest {
public:
    RayTracingTrianglesBlasAndPositionFetchTest()
    {
        type = RHITestType::Resource;
        name = "ray_tracing_triangles_blas_and_position_fetch";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        try {
            const auto checked = []<typename T>(Result<T> result, const char* op) {
                if (!result) {
                    throw std::runtime_error(std::string(op) + ": " + resultToString(result));
                }
                if constexpr (!std::is_void_v<T>) { return std::move(*result); }
            };
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            const auto uploadBytes = [&](Buffer& buf, const void* src, uint64_t bytes) {
                void* mapped = buf.map();
                require(mapped != nullptr, "Host upload map failed");
                std::memcpy(mapped, src, bytes);
                buf.flush({0u, bytes});
                buf.unmap();
            };
            const auto readBytes = [&](Buffer& buf, void* dst, uint64_t bytes) {
                buf.invalidate({0u, bytes});
                const void* mapped = buf.map();
                require(mapped != nullptr, "Host readback map failed");
                std::memcpy(dst, mapped, bytes);
                buf.unmap();
            };

            std::atomic_uint validationErrors = 0u;
            auto created = bench::createTestDevice(context, DeviceDesc{
                .applicationName = "Metallic Triangles BLAS + PositionFetch Test",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
                .enableRayTracingAccelerationStructure = true,
                .enableRayQuery = true,
                .validationSink = {
                    .callback = [](void* data, const ValidationMessage& message) noexcept {
                        if (message.messageIdName && std::strstr(message.messageIdName, "VUID-")) {
                            ++*static_cast<std::atomic_uint*>(data);
                        }
                    },
                    .context = &validationErrors,
                },
            });
            if (hasError(created, Error::Unsupported)) {
                return RHITestResult::skip("VK_KHR_acceleration_structure / VK_KHR_ray_query unavailable");
            }
            auto device = checked(std::move(created), "createDevice");
            require(!device->capabilities().clusterAccelerationStructure,
                "Test device unexpectedly enabled NV CLAS without requesting it");
            auto* queue = device->getQueue(QueueType::Graphics);
            require(queue != nullptr, "Graphics queue unavailable");

            // Contract boundary checks: AllowDataAccess rejected on TopLevel, bad vertex format rejected.
            require(hasError(device->queryRayTracingAccelerationStructureBuildSizes({
                    .type = RayTracingAccelerationStructureType::TopLevel,
                    .flags = RayTracingAccelerationStructureBuildFlags::AllowDataAccess,
                    .instanceCount = 1u,
                }), Error::InvalidArgument),
                "AllowDataAccess on TopLevel size query was not rejected");
            require(hasError(device->createRayTracingAccelerationStructure({
                    .type = RayTracingAccelerationStructureType::TopLevel,
                    .buildFlags = RayTracingAccelerationStructureBuildFlags::AllowDataAccess,
                    .size = 4096u,
                }), Error::InvalidArgument),
                "AllowDataAccess on TopLevel creation was not rejected");
            require(hasError(device->queryRayTracingAccelerationStructureBuildSizes({
                    .type = RayTracingAccelerationStructureType::BottomLevel,
                    .bottomLevelGeometryKind = RayTracingBottomLevelGeometryKind::Triangles,
                    .primitiveCount = 1u,
                    .triangleVertexFormat = Format::D32Sfloat,
                    .triangleMaxVertex = 2u,
                    .triangleIndexType = RayTracingTriangleIndexType::UInt32,
                }), Error::InvalidArgument),
                "Unsupported vertex format on Triangles BLAS size query was not rejected");

            const bool hasPositionFetch = device->capabilities().rayTracingPositionFetch;
            const auto blasFlags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace |
                (hasPositionFetch
                    ? RayTracingAccelerationStructureBuildFlags::AllowDataAccess
                    : RayTracingAccelerationStructureBuildFlags::None);
            const auto rtProps = checked(device->queryRayTracingAccelerationStructureProperties(), "queryRTProps");
            const auto indexedBlasSizes = checked(device->queryRayTracingAccelerationStructureBuildSizes({
                .type = RayTracingAccelerationStructureType::BottomLevel,
                .flags = blasFlags,
                .bottomLevelGeometryKind = RayTracingBottomLevelGeometryKind::Triangles,
                .primitiveCount = 1u,
                .triangleVertexFormat = Format::RGB32Sfloat,
                .triangleMaxVertex = 2u,
                .triangleIndexType = RayTracingTriangleIndexType::UInt32,
                .triangleHasTransform = false,
            }), "queryIndexedTrianglesBlasSizes");
            const auto nonIndexedBlasSizes = checked(device->queryRayTracingAccelerationStructureBuildSizes({
                .type = RayTracingAccelerationStructureType::BottomLevel,
                .flags = blasFlags,
                .bottomLevelGeometryKind = RayTracingBottomLevelGeometryKind::Triangles,
                .primitiveCount = 1u,
                .triangleVertexFormat = Format::RGB32Sfloat,
                .triangleMaxVertex = 2u,
                .triangleIndexType = RayTracingTriangleIndexType::None,
                .triangleHasTransform = true,
            }), "queryNonIndexedTrianglesBlasSizes");
            const auto tlasSizes = checked(device->queryRayTracingAccelerationStructureBuildSizes({
                .type = RayTracingAccelerationStructureType::TopLevel,
                .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                .instanceCount = 1u,
            }), "queryTlasSizes");

            auto makeBuf = [&](uint64_t bytes, MemoryLocation loc) {
                return checked(device->createBuffer({
                    .size = bytes,
                    .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress |
                        BufferUsageBits::AccelerationStructureBuildInput |
                        BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination,
                    .memoryLocation = loc,
                }), "createBuffer");
            };

            // Pack the 3 bench::kRayVertices into 32-byte LumenHWRTTriangleVertex records (stride 32).
            std::array<LumenHWRTTriangleVertex, 3> packedVerts{};
            for (uint32_t i = 0; i < 3u; ++i) {
                packedVerts[i].positionAndU = {
                    bench::kRayVertices[i * 3u + 0u],
                    bench::kRayVertices[i * 3u + 1u],
                    bench::kRayVertices[i * 3u + 2u],
                    float(i) * 0.5f,
                };
                packedVerts[i].normalAndV = {0.0f, 0.0f, -1.0f, 1.0f - float(i) * 0.25f};
            }
            const std::array<uint32_t, 3> indicesData{0u, 1u, 2u};
            const std::array<float, 12> xformMatrix{
                1.0f, 0.0f, 0.0f, 0.25f,
                0.0f, 1.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 1.0f, 0.0f,
            };

            auto vertexBuf = makeBuf(sizeof(packedVerts), MemoryLocation::HostUpload);
            auto indexBuf = makeBuf(sizeof(indicesData), MemoryLocation::HostUpload);
            auto xformBuf = makeBuf(sizeof(xformMatrix), MemoryLocation::HostUpload);
            auto instanceBuf = makeBuf(sizeof(RayTracingGPUInstance), MemoryLocation::HostUpload);
            auto scratchBuf = makeBuf(
                std::max({indexedBlasSizes.buildScratchSize, nonIndexedBlasSizes.buildScratchSize,
                          tlasSizes.buildScratchSize}) + rtProps.scratchAlignment,
                MemoryLocation::Device);
            auto rayOutBuf = makeBuf(sizeof(bench::RayObservations), MemoryLocation::HostReadback);
            auto posFetchOutBuf = makeBuf(sizeof(TrianglesPositionFetchOutput), MemoryLocation::HostReadback);

            uploadBytes(*vertexBuf, packedVerts.data(), sizeof(packedVerts));
            uploadBytes(*indexBuf, indicesData.data(), sizeof(indicesData));
            uploadBytes(*xformBuf, xformMatrix.data(), sizeof(xformMatrix));

            auto indexedBlas = checked(device->createRayTracingAccelerationStructure({
                .type = RayTracingAccelerationStructureType::BottomLevel,
                .buildFlags = blasFlags,
                .size = indexedBlasSizes.accelerationStructureSize,
            }), "createIndexedBlas");
            auto nonIndexedBlas = checked(device->createRayTracingAccelerationStructure({
                .type = RayTracingAccelerationStructureType::BottomLevel,
                .buildFlags = blasFlags,
                .size = nonIndexedBlasSizes.accelerationStructureSize,
            }), "createNonIndexedBlas");
            auto tlas = checked(device->createRayTracingAccelerationStructure({
                .type = RayTracingAccelerationStructureType::TopLevel,
                .buildFlags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                .size = tlasSizes.accelerationStructureSize,
            }), "createTlas");

            std::string log;
            const char* rqCaps[]{"spvRayQueryKHR"};
            const auto probeSpirv = checked(compileSlangShaderToSpirv({
                .moduleName = "UnifiedTopLevelProbe",
                .entryPointName = "unifiedTopLevelMain",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders",
                .capabilities = rqCaps,
            }, log), "compileUnifiedTopLevelProbe");
            const ComputeResourceBindingDesc probeLayout[]{
                {METALLIC_RESOURCE_MEMBER(UnifiedTopLevelProbeResources, scene), ComputeResourceBindingKind::AccelerationStructure},
                {METALLIC_RESOURCE_MEMBER(UnifiedTopLevelProbeResources, output)},
            };
            ComputeProgram probeProgram;
            checked(probeProgram.initialize(*device, {
                .spirv = probeSpirv.spirv,
                .bindings = probeLayout,
                .requiresRayQuery = true,
                .resourceParameterSize = sizeof(UnifiedTopLevelProbeResources),
            }, log), "initProbeProgram");

            ComputeProgram posFetchProgram;
            if (hasPositionFetch) {
                const auto shaderDir = std::filesystem::absolute(context.outputDirectory / "triangles-pos-fetch");
                std::filesystem::create_directories(shaderDir);
                {
                    std::ofstream f(shaderDir / "TrianglesPositionFetchProbe.slang");
                    f << R"slang(module TrianglesPositionFetchProbe;

import Core;
using Metallic;
#include "TestResourceParameters.h"

struct PositionFetchOutput
{
    uint hit, pad0, pad1, pad2;
    float4 v0;
    float4 v1;
    float4 v2;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void trianglesPositionFetchMain(uint3 id : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = float3(0.2f, 0.3f, 0.0f);
    ray.TMin = 0.001f;
    ray.Direction = float3(0.0f, 0.0f, 1.0f);
    ray.TMax = 10.0f;
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(resolveAccelerationStructure(getResourceParameters<UnifiedTopLevelProbeResources>().scene), RAY_FLAG_FORCE_OPAQUE, 1u, ray);
    while (query.Proceed()) {}
    PositionFetchOutput outData = (PositionFetchOutput)0;
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float3 verts[3] = query.CommittedGetIntersectionTriangleVertexPositions();
        outData.hit = 1u;
        outData.v0 = float4(verts[0], 0.0f);
        outData.v1 = float4(verts[1], 0.0f);
        outData.v2 = float4(verts[2], 0.0f);
    }
    resolveBuffer<RWStructuredBuffer<PositionFetchOutput>>(getResourceParameters<UnifiedTopLevelProbeResources>().output)[0] = outData;
}
)slang";
                    require(bool(f), "Failed to write TrianglesPositionFetchProbe.slang");
                }
                const char* pfCaps[]{
                    "spvRayQueryKHR",
                    "SPV_KHR_ray_tracing_position_fetch",
                    "spvRayQueryPositionFetchKHR",
                };
                const char* extraSearchPaths[]{
                    PROJECT_SOURCE_DIR "/tests/rhi/shaders",
                    PROJECT_SOURCE_DIR "/Shaders",
                    PROJECT_SOURCE_DIR "/Shaders/Modules",
                };
                const auto shaderDirStr = shaderDir.string();
                log.clear();
                auto pfSpirvRes = compileSlangShaderToSpirv({
                    .moduleName = "TrianglesPositionFetchProbe",
                    .entryPointName = "trianglesPositionFetchMain",
                    .searchPath = shaderDirStr.c_str(),
                    .additionalSearchPaths = extraSearchPaths,
                    .capabilities = pfCaps,
                }, log);
                require(bool(pfSpirvRes), "compilePositionFetchProbe: " + std::string(resultToString(pfSpirvRes)) + " | " + log);
                const auto pfSpirv = std::move(*pfSpirvRes);
                log.clear();
                auto pfInitRes = posFetchProgram.initialize(*device, {
                    .spirv = pfSpirv.spirv,
                    .bindings = probeLayout,
                    .requiresRayQuery = true,
                    .resourceParameterSize = sizeof(UnifiedTopLevelProbeResources),
                }, log);
                require(bool(pfInitRes), "initPosFetchProgram: " + std::string(resultToString(pfInitRes)) + " | " + log);
            }

            auto commandPool = checked(device->createCommandPool(*queue), "createCommandPool");
            auto commands = checked(commandPool->createCommandBuffer(), "createCommandBuffer");
            auto fence = checked(device->createFence(false), "createFence");
            struct Drain {
                Queue& q;
                ~Drain() { (void)q.waitIdle(); }
            } drain{*queue};

            const auto vertSlice = checked(vertexBuf->slice(), "vertSlice");
            const auto idxSlice = checked(indexBuf->slice(), "idxSlice");
            const auto xformSlice = checked(xformBuf->slice(), "xformSlice");
            const auto instSlice = checked(instanceBuf->slice(), "instSlice");
            const auto scratchSlice = checked(scratchBuf->slice(), "scratchSlice");

            // Pass 1: Boundary rejections + Indexed Triangles BLAS + TLAS + RayQuery + PositionFetch.
            checked(commandPool->reset(), "resetPool1");
            checked(fence->reset(), "resetFence1");
            checked(commands->begin(), "begin1");

            // Invalid stride (< 12 and non-multiple of 4), None with index buffer, UInt32 without index buffer.
            require(hasError(commands->buildRayTracingAccelerationStructure({
                    .destination = indexedBlas.get(),
                    .bottomLevelGeometryKind = RayTracingBottomLevelGeometryKind::Triangles,
                    .primitiveCount = 1u,
                    .scratchBuffer = scratchSlice,
                    .triangleVertexBuffer = vertSlice,
                    .triangleVertexStride = 8u,
                    .triangleMaxVertex = 2u,
                    .triangleVertexFormat = Format::RGB32Sfloat,
                    .triangleIndexBuffer = idxSlice,
                    .triangleIndexType = RayTracingTriangleIndexType::UInt32,
                }), Error::InvalidArgument), "stride < 12 was not rejected");
            require(hasError(commands->buildRayTracingAccelerationStructure({
                    .destination = indexedBlas.get(),
                    .bottomLevelGeometryKind = RayTracingBottomLevelGeometryKind::Triangles,
                    .primitiveCount = 1u,
                    .scratchBuffer = scratchSlice,
                    .triangleVertexBuffer = vertSlice,
                    .triangleVertexStride = 14u,
                    .triangleMaxVertex = 2u,
                    .triangleVertexFormat = Format::RGB32Sfloat,
                    .triangleIndexBuffer = idxSlice,
                    .triangleIndexType = RayTracingTriangleIndexType::UInt32,
                }), Error::InvalidArgument), "misaligned stride was not rejected");
            require(hasError(commands->buildRayTracingAccelerationStructure({
                    .destination = indexedBlas.get(),
                    .bottomLevelGeometryKind = RayTracingBottomLevelGeometryKind::Triangles,
                    .primitiveCount = 1u,
                    .scratchBuffer = scratchSlice,
                    .triangleVertexBuffer = vertSlice,
                    .triangleVertexStride = sizeof(LumenHWRTTriangleVertex),
                    .triangleMaxVertex = 2u,
                    .triangleVertexFormat = Format::RGB32Sfloat,
                    .triangleIndexBuffer = idxSlice,
                    .triangleIndexType = RayTracingTriangleIndexType::None,
                }), Error::InvalidArgument), "IndexType::None with valid indexBuffer was not rejected");
            require(hasError(commands->buildRayTracingAccelerationStructure({
                    .destination = indexedBlas.get(),
                    .bottomLevelGeometryKind = RayTracingBottomLevelGeometryKind::Triangles,
                    .primitiveCount = 1u,
                    .scratchBuffer = scratchSlice,
                    .triangleVertexBuffer = vertSlice,
                    .triangleVertexStride = sizeof(LumenHWRTTriangleVertex),
                    .triangleMaxVertex = 2u,
                    .triangleVertexFormat = Format::RGB32Sfloat,
                    .triangleIndexType = RayTracingTriangleIndexType::UInt32,
                }), Error::InvalidArgument), "IndexType::UInt32 with empty indexBuffer was not rejected");

            checked(commands->buildRayTracingAccelerationStructure({
                .destination = indexedBlas.get(),
                .bottomLevelGeometryKind = RayTracingBottomLevelGeometryKind::Triangles,
                .primitiveCount = 1u,
                .scratchBuffer = scratchSlice,
                .triangleVertexBuffer = vertSlice,
                .triangleVertexStride = sizeof(LumenHWRTTriangleVertex),
                .triangleMaxVertex = 2u,
                .triangleVertexFormat = Format::RGB32Sfloat,
                .triangleIndexBuffer = idxSlice,
                .triangleIndexType = RayTracingTriangleIndexType::UInt32,
            }), "buildIndexedTrianglesBlas");

            RayTracingGPUInstance gpuInst{};
            gpuInst.transform[0][0] = 1.0f;
            gpuInst.transform[1][1] = 1.0f;
            gpuInst.transform[2][2] = 1.0f;
            gpuInst.customIndexAndMask = 37u | (1u << 24u);
            gpuInst.shaderBindingTableRecordOffsetAndFlags =
                uint32_t(RayTracingInstanceFlags::TriangleFacingCullDisable) << 24u;
            gpuInst.accelerationStructureReference = indexedBlas->deviceAddress();
            uploadBytes(*instanceBuf, &gpuInst, sizeof(gpuInst));

            checked(commands->buildRayTracingAccelerationStructure({
                .destination = tlas.get(),
                .instanceBuffer = instSlice,
                .instanceCount = 1u,
                .scratchBuffer = scratchSlice,
            }), "buildIndexedTlas");

            const ComputeDispatchBinding probeBindings[]{
                {.binding = METALLIC_RESOURCE_MEMBER(UnifiedTopLevelProbeResources, scene), .accelerationStructure = tlas.get()},
                {.binding = METALLIC_RESOURCE_MEMBER(UnifiedTopLevelProbeResources, output), .buffer = rayOutBuf.get()},
            };
            checked(probeProgram.dispatch({.commandBuffer = commands.get(), .bindings = probeBindings}), "dispatchProbe1");
            if (hasPositionFetch) {
                const ComputeDispatchBinding pfBindings[]{
                    {.binding = METALLIC_RESOURCE_MEMBER(UnifiedTopLevelProbeResources, scene), .accelerationStructure = tlas.get()},
                    {.binding = METALLIC_RESOURCE_MEMBER(UnifiedTopLevelProbeResources, output), .buffer = posFetchOutBuf.get()},
                };
                checked(posFetchProgram.dispatch({.commandBuffer = commands.get(), .bindings = pfBindings}), "dispatchPosFetch");
            }
            const MemoryBarrierDesc toHost{
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead},
            };
            checked(commands->synchronize({.memory = {&toHost, 1}}), "syncHost1");
            checked(commands->end(), "end1");
            CommandBuffer* submitted1[]{commands.get()};
            checked(queue->submit({.commandBuffers = submitted1, .signalFence = fence.get()}), "submit1");
            checked(fence->wait(5'000'000'000ull), "wait1");

            bench::RayObservations obs1{};
            readBytes(*rayOutBuf, obs1.data(), sizeof(obs1));
            (void)bench::rayOracle(obs1, 0.0f);

            if (hasPositionFetch) {
                TrianglesPositionFetchOutput pf{};
                readBytes(*posFetchOutBuf, &pf, sizeof(pf));
                require(pf.hit == 1u, "PositionFetch probe missed indexed Triangles BLAS");
                const std::array<std::array<float, 4>, 3> fetched{pf.v0, pf.v1, pf.v2};
                for (uint32_t v = 0; v < 3u; ++v) {
                    for (uint32_t c = 0; c < 3u; ++c) {
                        const float expected = bench::kRayVertices[v * 3u + c];
                        require(std::abs(fetched[v][c] - expected) <= 1e-5f,
                            "PositionFetch vertex mismatch at v=" + std::to_string(v) + " c=" + std::to_string(c));
                    }
                }
            }

            // Pass 2: Non-indexed Triangles BLAS + triangleTransformBuffer (+0.25f X translation).
            checked(commandPool->reset(), "resetPool2");
            checked(fence->reset(), "resetFence2");
            checked(commands->begin(), "begin2");
            checked(commands->buildRayTracingAccelerationStructure({
                .destination = nonIndexedBlas.get(),
                .bottomLevelGeometryKind = RayTracingBottomLevelGeometryKind::Triangles,
                .primitiveCount = 1u,
                .scratchBuffer = scratchSlice,
                .triangleVertexBuffer = vertSlice,
                .triangleVertexStride = sizeof(LumenHWRTTriangleVertex),
                .triangleMaxVertex = 2u,
                .triangleVertexFormat = Format::RGB32Sfloat,
                .triangleIndexType = RayTracingTriangleIndexType::None,
                .triangleTransformBuffer = xformSlice,
            }), "buildNonIndexedTrianglesBlas");

            gpuInst.accelerationStructureReference = nonIndexedBlas->deviceAddress();
            uploadBytes(*instanceBuf, &gpuInst, sizeof(gpuInst));
            checked(commands->buildRayTracingAccelerationStructure({
                .destination = tlas.get(),
                .instanceBuffer = instSlice,
                .instanceCount = 1u,
                .scratchBuffer = scratchSlice,
            }), "buildNonIndexedTlas");
            checked(probeProgram.dispatch({.commandBuffer = commands.get(), .bindings = probeBindings}), "dispatchProbe2");
            checked(commands->synchronize({.memory = {&toHost, 1}}), "syncHost2");
            checked(commands->end(), "end2");
            CommandBuffer* submitted2[]{commands.get()};
            checked(queue->submit({.commandBuffers = submitted2, .signalFence = fence.get()}), "submit2");
            checked(fence->wait(5'000'000'000ull), "wait2");

            bench::RayObservations obs2{};
            readBytes(*rayOutBuf, obs2.data(), sizeof(obs2));
            (void)bench::rayOracle(obs2, 0.25f);

            require(validationErrors.load() == 0u,
                "Vulkan validation reported " + std::to_string(validationErrors.load()) + " VUID errors");
            return RHITestResult::pass(hasPositionFetch
                ? "Validated RHI Triangles BLAS (indexed + non-indexed + transform), AllowDataAccess position_fetch, and 0 VUIDs"
                : "Validated RHI Triangles BLAS (indexed + non-indexed + transform) and 0 VUIDs");
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};

struct SceneASStandardTrianglesProbeHit {
    uint32_t hit = 0u;
    uint32_t instanceId = UINT32_MAX;
    float distance = 0.0f;
    uint32_t pad = 0u;
};
static_assert(sizeof(SceneASStandardTrianglesProbeHit) == 16);

struct SceneASStandardTrianglesSnapshot {
    bool viewFound = false;
    bool viewValid = false;
    bool usesStandardTriangles = false;
    bool gpuSceneOpaqueClassified = false;
    bool hasTessellationSidecar = false;
    bool hasGroomInstance = false;
    uint32_t instanceMetaCount = 0u;
    uint32_t triangleGeometryCount = 0u;
    uint64_t vertexBufferBytes = 0u;
    uint64_t indexBufferBytes = 0u;
    std::vector<render::MeshletStreamInstanceMeta> instanceMeta;
    std::vector<render::LumenHWRTTriangleInstanceDesc> geometryTable;
};

SceneASStandardTrianglesSnapshot gStandardTrianglesProbeSnapshot;

class SceneASStandardTrianglesProbePass final : public render::ComputePass {
public:
    std::span<const render::RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{render::GPUSceneSubsystem::kSubsystemId};
        return required;
    }

    render::RenderGraphSceneDependency sceneDependency() const override
    {
        return {.source = render::RenderGraphSceneSource::Input,
                .inputs = {"accelerationStructure"},
                .recompileOnTransform = false};
    }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addAccelerationStructureInput("accelerationStructure").accelerationStructureRead();
        reflection.addBufferOutput("hits")
            .buffer(2u * sizeof(SceneASStandardTrianglesProbeHit), sizeof(SceneASStandardTrianglesProbeHit))
            .storageWrite()
            .hostReadback();
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        using namespace render;
        const std::string shaderDir = properties().value("shaderDir", std::string());
        if (shaderDir.empty()) {
            log = "SceneASStandardTrianglesProbePass requires shaderDir property";
            return makeError(Error::InvalidArgument);
        }
        const char* caps[]{"spvRayQueryKHR"};
        const char* extraSearchPaths[]{
            PROJECT_SOURCE_DIR "/tests/rhi/shaders",
            PROJECT_SOURCE_DIR "/Shaders",
            PROJECT_SOURCE_DIR "/Shaders/Modules",
        };
        auto spirv = compileSlangShaderToSpirv({
            .moduleName = "SceneASTrianglesProbe",
            .entryPointName = "sceneAsTrianglesProbeMain",
            .searchPath = shaderDir.c_str(),
            .additionalSearchPaths = extraSearchPaths,
            .capabilities = caps,
        }, log);
        if (!spirv) { return makeError(spirv.error()); }
        const ComputeResourceBindingDesc layout[]{
            {METALLIC_RESOURCE_MEMBER(UnifiedTopLevelProbeResources, scene), ComputeResourceBindingKind::AccelerationStructure},
            {METALLIC_RESOURCE_MEMBER(UnifiedTopLevelProbeResources, output)},
        };
        return program_.initialize(*context.device, {
            .spirv = spirv->spirv,
            .bindings = layout,
            .requiresRayQuery = true,
            .resourceParameterSize = sizeof(UnifiedTopLevelProbeResources),
        }, log);
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        using namespace render;
        gStandardTrianglesProbeSnapshot = {};
        auto* tlas = context.inputAccelerationStructure("accelerationStructure");
        const auto* gpuScene = context.subsystem<GPUSceneSubsystem>();
        const scene::Scene* scene =
            (context.preparedScene() && context.preparedScene()->sourceScene)
                ? context.preparedScene()->sourceScene
                : (context.world() ? context.world()->scene() : context.runtimeScene());
        if (!tlas || !gpuScene || !scene) {
            return makeError(Error::InvalidArgument);
        }
        const LumenHardwareRayTracingStreamView* view =
            gpuScene->rayTracingStreamForAccelerationStructure(tlas, context.frameIndex(), scene->resourceIdentity());
        if (view != nullptr) {
            gStandardTrianglesProbeSnapshot.viewFound = true;
            gStandardTrianglesProbeSnapshot.viewValid = view->valid();
            gStandardTrianglesProbeSnapshot.usesStandardTriangles = view->usesStandardTriangles;
            gStandardTrianglesProbeSnapshot.gpuSceneOpaqueClassified = view->gpuSceneOpaqueClassified;
            gStandardTrianglesProbeSnapshot.hasTessellationSidecar = view->hasTessellationSidecar;
            gStandardTrianglesProbeSnapshot.hasGroomInstance = view->hasGroomInstance;
            gStandardTrianglesProbeSnapshot.instanceMetaCount = view->instanceMetaCount;
            gStandardTrianglesProbeSnapshot.triangleGeometryCount = view->triangleGeometryCount;
            if (view->triangleVertices) {
                gStandardTrianglesProbeSnapshot.vertexBufferBytes = view->triangleVertices->desc().size;
            }
            if (view->triangleIndices) {
                gStandardTrianglesProbeSnapshot.indexBufferBytes = view->triangleIndices->desc().size;
            }
            if (view->instanceMetaBuffer && view->instanceMetaCount > 0u) {
                const uint64_t bytes = uint64_t(view->instanceMetaCount) * sizeof(MeshletStreamInstanceMeta);
                view->instanceMetaBuffer->invalidate({0u, bytes});
                if (const void* mapped = view->instanceMetaBuffer->map()) {
                    gStandardTrianglesProbeSnapshot.instanceMeta.resize(view->instanceMetaCount);
                    std::memcpy(gStandardTrianglesProbeSnapshot.instanceMeta.data(), mapped, bytes);
                    view->instanceMetaBuffer->unmap();
                }
            }
            if (view->triangleGeometryTable && view->triangleGeometryCount > 0u) {
                const uint64_t bytes = uint64_t(view->triangleGeometryCount) * sizeof(LumenHWRTTriangleInstanceDesc);
                view->triangleGeometryTable->invalidate({0u, bytes});
                if (const void* mapped = view->triangleGeometryTable->map()) {
                    gStandardTrianglesProbeSnapshot.geometryTable.resize(view->triangleGeometryCount);
                    std::memcpy(gStandardTrianglesProbeSnapshot.geometryTable.data(), mapped, bytes);
                    view->triangleGeometryTable->unmap();
                }
            }
        }
        const ComputeDispatchBinding bindings[]{
            {.binding = METALLIC_RESOURCE_MEMBER(UnifiedTopLevelProbeResources, scene), .accelerationStructure = tlas},
            {.binding = METALLIC_RESOURCE_MEMBER(UnifiedTopLevelProbeResources, output), .buffer = context.outputBuffer("hits").buffer()},
        };
        return program_.dispatch({
            .commandBuffer = &context.commandBuffer(),
            .bindings = bindings,
            .groupCountX = 1u,
        });
    }

private:
    render::ComputeProgram program_;
};

class SceneASPassStandardTrianglesBackendTest final : public RHITest {
public:
    SceneASPassStandardTrianglesBackendTest()
    {
        type = RHITestType::Resource;
        name = "scene_as_pass_standard_triangles_backend";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            std::atomic_uint validationErrors = 0u;
            auto created = bench::createTestDevice(context, DeviceDesc{
                .applicationName = "Metallic SceneAS Standard Triangles Backend Test",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
                .enableRayTracingAccelerationStructure = true,
                .enableRayQuery = true,
                .validationSink = {
                    .callback = [](void* data, const ValidationMessage& message) noexcept {
                        if (message.messageIdName && std::strstr(message.messageIdName, "VUID-")) {
                            ++*static_cast<std::atomic_uint*>(data);
                        }
                    },
                    .context = &validationErrors,
                },
            });
            if (hasError(created, Error::Unsupported)) {
                return RHITestResult::skip("VK_KHR_acceleration_structure / VK_KHR_ray_query unavailable");
            }
            if (!created) {
                return RHITestResult::fail(std::string("createDevice failed: ") + resultToString(created));
            }
            auto& device = **created;
            require(!device.capabilities().clusterAccelerationStructure,
                "Test device unexpectedly enabled NV CLAS");

            const auto shaderDir = std::filesystem::absolute(context.outputDirectory / "scene-as-triangles-probe");
            std::filesystem::create_directories(shaderDir);
            {
                std::ofstream f(shaderDir / "SceneASTrianglesProbe.slang");
                f << R"slang(module SceneASTrianglesProbe;

import Core;
using Metallic;
#include "TestResourceParameters.h"

struct ProbeHit
{
    uint hit;
    uint instanceId;
    float distance;
    uint pad;
};

[shader("compute")]
[numthreads(2, 1, 1)]
void sceneAsTrianglesProbeMain(uint3 id : SV_DispatchThreadID)
{
    float originX = id.x == 0u ? 0.0f : 2.0f;
    RayDesc ray;
    ray.Origin = float3(originX, 0.0f, 2.0f);
    ray.TMin = 0.001f;
    ray.Direction = float3(0.0f, 0.0f, -1.0f);
    ray.TMax = 10.0f;
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(resolveAccelerationStructure(getResourceParameters<UnifiedTopLevelProbeResources>().scene), RAY_FLAG_NONE, 0xffu, ray);
    while (query.Proceed()) {}
    ProbeHit res = (ProbeHit)0;
    res.instanceId = 0xffffffffu;
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        res.hit = 1u;
        res.instanceId = query.CommittedInstanceID();
        res.distance = query.CommittedRayT();
    }
    resolveBuffer<RWStructuredBuffer<ProbeHit>>(getResourceParameters<UnifiedTopLevelProbeResources>().output)[id.x] = res;
}
)slang";
                require(bool(f), "Failed to write SceneASTrianglesProbe.slang");
            }

            scene::Scene scene;
            const auto scenePath = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/SingleBounce.gltf";
            require(scene.load(scenePath), "Failed to load SingleBounce.gltf: " + scene.lastLoadResult().error);
            require(scene.renderNodes().size() == 3u && scene.materials().size() == 3u,
                "Expected 3 render nodes and 3 materials in SingleBounce.gltf");

            // Configure distinct material flags: 0 = OPAQUE, 1 = MASK + doubleSided, 2 = BLEND.
            scene::RenderMaterial mat1 = scene.materials()[1];
            mat1.alphaMode = "MASK";
            mat1.doubleSided = true;
            require(scene.setMaterialProperties(1, mat1), "Failed to update material 1");

            scene::RenderMaterial mat2 = scene.materials()[2];
            mat2.alphaMode = "BLEND";
            mat2.doubleSided = false;
            require(scene.setMaterialProperties(2, mat2), "Failed to update material 2");

            static const bool registeredProbe = registerRenderGraphPassType(
                "SceneASStandardTrianglesProbe",
                "Inspects SceneAS Standard Triangles TLAS and GPUScene view",
                [] { return std::make_unique<SceneASStandardTrianglesProbePass>(); });
            (void)registeredProbe;
            registerBuiltInRenderGraphPasses();

            auto buildGraph = [&](const char* backendMode) {
                RenderGraph graph;
                graph.addNode("SceneAccelerationStructurePass", "SceneAS", {
                    {"AsyncComputePreferred", false},
                    {"accelerationStructureBackend", backendMode},
                    {"groomCurveMode", "off"},
                });
                graph.addNode("SceneASStandardTrianglesProbe", "Probe", {
                    {"shaderDir", shaderDir.string()},
                });
                require(graph.addEdge("SceneAS.accelerationStructure", "Probe.accelerationStructure"),
                    "Failed to wire SceneAS -> Probe");
                require(graph.markOutput("Probe.hits"), "Failed to mark Probe.hits output");
                return graph;
            };

            // Negative compile contracts on non-CLAS device.
            {
                RenderGraph badGraph = buildGraph("bogus");
                RenderGraphExecutor badExec;
                badExec.bindRuntimeScene(&scene);
                std::string badLog;
                require(hasError(badExec.compile(device, badGraph, 64, 64, badLog), Error::InvalidArgument),
                    "Invalid accelerationStructureBackend value was not rejected");
            }
            {
                RenderGraph clasGraph = buildGraph("clas");
                RenderGraphExecutor clasExec;
                clasExec.bindRuntimeScene(&scene);
                std::string clasLog;
                require(hasError(clasExec.compile(device, clasGraph, 64, 64, clasLog), Error::Unsupported),
                    "CLAS backend on non-CLAS device was not rejected with Unsupported");
            }

            // Positive end-to-end test: "auto" on non-CLAS device must select standard triangles.
            RenderGraph graph = buildGraph("auto");
            RenderGraphExecutor executor;
            executor.bindRuntimeScene(&scene);
            std::string log;
            auto compileRes = executor.compile(device, graph, 64, 64, log);
            require(bool(compileRes), "Graph compile failed: " + std::string(resultToString(compileRes)) + " " + log);

            auto runAndReadHits = [&]() {
                auto execRes = executor.execute({
                    .graphicsQueue = device.getQueue(QueueType::Graphics),
                    .computeQueue = device.getQueue(QueueType::Compute),
                });
                require(bool(execRes), "Graph execute failed: " + std::string(resultToString(execRes)));
                auto waitRes = executor.waitForSubmittedWork(10'000'000'000ull);
                require(bool(waitRes), "waitForSubmittedWork failed: " + std::string(resultToString(waitRes)));
                auto* outRes = executor.outputResource("Probe.hits");
                require(outRes != nullptr && outRes->buffer != nullptr, "Probe.hits output missing");
                std::array<SceneASStandardTrianglesProbeHit, 2> hits{};
                outRes->buffer->invalidate({0u, sizeof(hits)});
                const void* mapped = outRes->buffer->map();
                require(mapped != nullptr, "Probe.hits map failed");
                std::memcpy(hits.data(), mapped, sizeof(hits));
                outRes->buffer->unmap();
                return hits;
            };

            // Frame 0: initial build, Receiver at X=0.
            const auto hits0 = runAndReadHits();
            const auto& snap0 = gStandardTrianglesProbeSnapshot;
            require(snap0.viewFound && snap0.viewValid && snap0.usesStandardTriangles &&
                snap0.gpuSceneOpaqueClassified && !snap0.hasTessellationSidecar && !snap0.hasGroomInstance,
                "Published LumenHardwareRayTracingStreamView flags invalid on Frame 0");
            require(snap0.instanceMetaCount == 3u && snap0.triangleGeometryCount == 3u,
                "Expected 3 instances in published triangle view");
            require(snap0.vertexBufferBytes == 3ull * 24ull * sizeof(LumenHWRTTriangleVertex),
                "Unexpected triangle vertex buffer byte size");
            require(snap0.indexBufferBytes == 3ull * 36ull * sizeof(uint32_t),
                "Unexpected triangle index buffer byte size");
            require(snap0.instanceMeta.size() == 3u && snap0.geometryTable.size() == 3u,
                "Instance meta / geometry table readback size mismatch");

            for (uint32_t i = 0; i < 3u; ++i) {
                require(snap0.instanceMeta[i].objectId == static_cast<uint32_t>(scene.renderNodes()[i].object),
                    "objectId mismatch for instance " + std::to_string(i));
                require(snap0.geometryTable[i].vertexOffset == i * 24u &&
                    snap0.geometryTable[i].indexOffset == i * 36u &&
                    snap0.geometryTable[i].materialIndex == i &&
                    snap0.geometryTable[i].triangleCount == 12u,
                    "Triangle geometry table mismatch for instance " + std::to_string(i));
            }
            require(snap0.instanceMeta[0].flags == (kMeshletStreamInstanceVisible | kMeshletStreamInstanceCastShadow),
                "Instance 0 (OPAQUE) flags mismatch");
            require(snap0.instanceMeta[1].flags ==
                (kMeshletStreamInstanceVisible | kMeshletStreamInstanceCastShadow |
                 kMeshletStreamInstanceDoubleSided | kMeshletStreamInstanceAlphaMasked),
                "Instance 1 (MASK + doubleSided) flags mismatch");
            require(snap0.instanceMeta[2].flags == (kMeshletStreamInstanceVisible | kMeshletStreamInstanceAlphaBlend),
                "Instance 2 (BLEND) flags mismatch");

            require(hits0[0].hit == 1u && hits0[0].instanceId == 0u && std::abs(hits0[0].distance - 1.68f) < 1e-4f,
                "Frame 0 ray at X=0 failed to hit Receiver front face at t=1.68");
            require(hits0[1].hit == 0u, "Frame 0 ray at X=2 unexpectedly hit");

            // Frame 1: move Receiver (render node 0) to X=+2.0 -> Moving bit must be 1 on node 0 only, TLAS updated.
            float4x4 moved = scene.renderNodes()[0].worldMatrix;
            moved.a03 = 2.0f;
            require(scene.setObjectWorldMatrix(scene.renderNodes()[0].object, moved),
                "Failed to move Receiver render node");
            const auto hits1 = runAndReadHits();
            const auto& snap1 = gStandardTrianglesProbeSnapshot;
            require((snap1.instanceMeta[0].flags & kMeshletStreamInstanceMoving) != 0u,
                "Frame 1 moved instance 0 missing Moving bit");
            require((snap1.instanceMeta[1].flags & kMeshletStreamInstanceMoving) == 0u &&
                (snap1.instanceMeta[2].flags & kMeshletStreamInstanceMoving) == 0u,
                "Frame 1 stationary instances unexpectedly set Moving bit");
            require(hits1[0].hit == 0u, "Frame 1 ray at X=0 should miss moved Receiver");
            require(hits1[1].hit == 1u && hits1[1].instanceId == 0u && std::abs(hits1[1].distance - 1.68f) < 1e-4f,
                "Frame 1 ray at X=2 failed to hit moved Receiver at t=1.68");

            // Frame 2: stationary -> Moving bit must clear to 0 on all nodes, TLAS still hits at X=2.
            const auto hits2 = runAndReadHits();
            const auto& snap2 = gStandardTrianglesProbeSnapshot;
            for (uint32_t i = 0; i < 3u; ++i) {
                require((snap2.instanceMeta[i].flags & kMeshletStreamInstanceMoving) == 0u,
                    "Frame 2 stationary instance " + std::to_string(i) + " retained stale Moving bit");
            }
            require(hits2[0].hit == 0u, "Frame 2 ray at X=0 unexpectedly hit");
            require(hits2[1].hit == 1u && hits2[1].instanceId == 0u && std::abs(hits2[1].distance - 1.68f) < 1e-4f,
                "Frame 2 ray at X=2 failed to hit Receiver");

            require(validationErrors.load() == 0u,
                "Vulkan validation reported " + std::to_string(validationErrors.load()) + " VUID errors");
            return RHITestResult::pass(
                "Validated SceneAccelerationStructurePass Standard Triangles backend on non-CLAS device "
                "(auto selection, material flags, moving 0->1->0, live TLAS transform sync, 0 VUIDs)");
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(RayTracingAccelerationStructureBarrierTest);
METALLIC_REGISTER_RHI_TEST(MeshletStreamCLASPoolBuildTest);
METALLIC_REGISTER_RHI_TEST(RayTracingTrianglesBlasAndPositionFetchTest);
METALLIC_REGISTER_RHI_TEST(SceneASPassStandardTrianglesBackendTest);

} // namespace
} // namespace metallic::tests
