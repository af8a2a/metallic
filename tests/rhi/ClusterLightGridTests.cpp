#include "TestResourceParameters.h"
#include "Runtime/Scene/SceneLighting.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "RHITest.h"

#include "Runtime/Render/ClusterLightGrid.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace metallic::tests {
namespace {

#define GRID_CHECK(condition) \
    do { \
        if (!(condition)) { \
            return RHITestResult::fail(std::string("ClusterLightGrid: ") + #condition); \
        } \
    } while (false)

scene::PunctualLight makeGridLight(
    const char* type, const float3& position, double range)
{
    scene::PunctualLight light;
    light.properties.type = type;
    light.properties.intensity = 100.0;
    light.properties.range = range;
    light.position = position;
    light.direction = float3(0.0f, 0.0f, -1.0f);
    return light;
}

render::ClusterLightGridDesc gridDesc()
{
    render::ClusterLightGridDesc desc;
    desc.width = 128;
    desc.height = 128;
    desc.tileSize = 64;
    desc.depthSliceCount = 4;
    desc.maxLightsPerCell = 8;
    desc.fovRadians = static_cast<float>(std::acos(-1.0) * 0.5);
    desc.zNear = 1.0f;
    desc.zFar = 16.0f;
    return desc;
}

struct GridReadback {
    render::ClusterLightGridSnapshot snapshot;
    std::vector<render::ClusterLightGridCell> cells;
    std::vector<uint32_t> indices;
    std::array<std::array<uint32_t, 4>, 9> lookup{};

    std::vector<uint32_t> cellLights(uint32_t index) const
    {
        if (index >= cells.size()) { return {}; }
        const auto& cell = cells[index];
        if (uint64_t(cell.offset) + cell.count > indices.size()) { return {}; }
        std::vector<uint32_t> result(indices.begin() + cell.offset,
            indices.begin() + cell.offset + cell.count);
        std::sort(result.begin(), result.end());
        return result;
    }
};

class GridHarness {
public:
    explicit GridHarness(RHITestContext& context)
        : enableValidation_(context.enableValidation)
    {
    }

    ~GridHarness()
    {
        if (queue_ != nullptr) { (void)queue_->waitIdle(); }
        host_.shutdown();
    }

    RHITestResult initialize()
    {
        const auto result = render::createDevice({.applicationName = "ClusterLightGrid GPU tests",
            .enableValidation = enableValidation_, .enableBindlessDescriptorHeap = true}).transform([&](auto rhiValue) { device_ = std::move(rhiValue); });
        if (render::hasError(result, render::Error::Unsupported)) {
            return RHITestResult::skip("ClusterLightGrid compute program requires bindless descriptors");
        }
        GRID_CHECK(result);
        queue_ = device_->getQueue(render::QueueType::Graphics);
        GRID_CHECK(queue_ != nullptr);
        GRID_CHECK(host_.initialize(*device_, 2, log_));
        GRID_CHECK(tracker_.initialize(*device_, *queue_));
        GRID_CHECK(device_->createCommandPool(*queue_).transform([&](auto rhiValue) { pool_ = std::move(rhiValue); }));
        GRID_CHECK(pool_->createCommandBuffer().transform([&](auto rhiValue) { commands_ = std::move(rhiValue); }));
        for (uint32_t slot = 0; slot < frames_.size(); ++slot) {
            frames_[slot] = std::make_unique<render::RenderFrameContext>(slot);
        }
        return RHITestResult::pass();
    }

    RHITestResult record(render::ClusterLightGrid& grid, render::GPUScene& scene,
        render::GPUSceneViewId view, uint32_t slot, const render::ClusterLightGridDesc& desc,
        std::span<const render::GPURectLight> rectLights = {})
    {
        GRID_CHECK(slot < frames_.size());
        GRID_CHECK(scene.prepareView(view, slot, {.width = desc.width, .height = desc.height}));
        GRID_CHECK(frames_[slot]->begin(nextFrame_++));
        GRID_CHECK(pool_->reset());
        GRID_CHECK(commands_->begin(frames_[slot]->submissionContext()));
        GRID_CHECK(host_.beginFrame(nextFrame_ - 1, slot, nullptr, log_, frames_[slot].get()));
        auto registry = metallic::render::ResourceRegistry::forDevice(*device_);
        GRID_CHECK(registry);
        const auto before = (*registry)->stats();
        const auto result = grid.record(*device_, *commands_, host_, scene, view, slot, desc, log_, rectLights);
        const auto after = (*registry)->stats();
        // Five full-allocation DR views are registered or reused; values stay inline.
        GRID_CHECK((after.descriptorWrites - before.descriptorWrites) +
            (after.cacheHits - before.cacheHits) == 5);
        GRID_CHECK(after.parameterBytes == before.parameterBytes);
        if (!result) {
            return RHITestResult::fail("ClusterLightGrid record failed: " + log_ + " (" + toString(result) + ")");
        }
        GRID_CHECK(grid.snapshot(scene) != nullptr);
        GRID_CHECK(grid.snapshot(scene)->valid());
        return RHITestResult::pass();
    }

    RHITestResult run(render::ClusterLightGrid& grid, render::GPUScene& scene,
        render::GPUSceneViewId view, uint32_t slot,
        const render::ClusterLightGridDesc& desc, GridReadback& output,
        std::span<const render::GPURectLight> rectLights = {})
    {
        auto result = record(grid, scene, view, slot, desc, rectLights);
        if (!result.passed) { return result; }
        output.snapshot = *grid.snapshot(scene);
        const uint64_t cellBytes = output.snapshot.cellCount() * sizeof(render::ClusterLightGridCell);
        const uint64_t indexBytes = output.snapshot.cellCount() * desc.maxLightsPerCell * sizeof(uint32_t);
        if (!lookupProgram_.valid()) {
            render::ShaderCompileResult shader;
            const auto compiled = render::compileSlangShaderToSpirv({.moduleName = "ClusterLightGridLookupProbe",
                .entryPointName = "clusterLightGridLookupProbeMain",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); });
            if (!compiled) { return RHITestResult::fail("ClusterLightGrid lookup probe: " + shader.diagnostics); }
            const std::array<render::ComputeResourceBindingDesc, 6> bindings{{
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ClusterLightGridLookupProbeResources, parameters)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ClusterLightGridLookupProbeResources, lights)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ClusterLightGridLookupProbeResources, candidates)},
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ClusterLightGridLookupProbeResources, cells)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ClusterLightGridLookupProbeResources, lightIndices)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ClusterLightGridLookupProbeResources, output)}}};
            GRID_CHECK(lookupProgram_.initialize(*device_, {
                .spirv = shader.spirv,
                .bindings = bindings,
                .requiresRayQuery = false,
                .resourceParameterSize = sizeof(metallic::tests::ClusterLightGridLookupProbeResources),
            }, log_));
        }
        std::unique_ptr<render::Buffer> probe;
        GRID_CHECK(device_->createBuffer({.size = sizeof(output.lookup),
            .usage = render::BufferUsageBits::Storage | render::BufferUsageBits::TransferSource,
            .memoryLocation = render::MemoryLocation::Device}).transform([&](auto rhiValue) { probe = std::move(rhiValue); }));
        const render::BufferBarrierDesc probeToWrite{
            .buffer = probe.get(),
            .before = {},
            .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
        };
        if (auto commandResult = commands_->synchronize({.buffers = {&probeToWrite, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        const std::array<render::ComputeDispatchBinding, 6> probeBindings{{
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ClusterLightGridLookupProbeResources, parameters), .buffer = output.snapshot.parameters},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ClusterLightGridLookupProbeResources, lights), .buffer = output.snapshot.lights},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ClusterLightGridLookupProbeResources, candidates), .buffer = output.snapshot.candidates},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ClusterLightGridLookupProbeResources, cells), .buffer = output.snapshot.cells},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ClusterLightGridLookupProbeResources, lightIndices), .buffer = output.snapshot.lightIndices},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ClusterLightGridLookupProbeResources, output), .buffer = probe.get()},
        }};
        GRID_CHECK(lookupProgram_.dispatch({
            .commandBuffer = commands_.get(),
            .bindings = probeBindings,
        }));
        std::unique_ptr<render::Buffer> readback;
        GRID_CHECK(device_->createBuffer({.size = cellBytes + indexBytes + sizeof(output.lookup),
            .usage = render::BufferUsageBits::TransferDestination,
            .memoryLocation = render::MemoryLocation::HostReadback}).transform([&](auto rhiValue) { readback = std::move(rhiValue); }));
        const std::array barriers{
            render::BufferBarrierDesc{
                .buffer = output.snapshot.cells,
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
            },
            render::BufferBarrierDesc{
                .buffer = output.snapshot.lightIndices,
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
            },
            render::BufferBarrierDesc{
                .buffer = probe.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
            },
            render::BufferBarrierDesc{
                .buffer = readback.get(),
                .before = {},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite},
            },
        };
        if (auto commandResult = commands_->synchronize({.buffers = barriers}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        {
            auto sourceSlice = output.snapshot.cells->slice({0, cellBytes});
            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
            auto destinationSlice = readback.get()->slice({0, cellBytes});
            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
            if (auto commandResult = commands_->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
        }
        {
            auto sourceSlice = output.snapshot.lightIndices->slice({0, indexBytes});
            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
            auto destinationSlice = readback.get()->slice({cellBytes, indexBytes});
            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
            if (auto commandResult = commands_->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
        }
        {
            auto sourceSlice = probe.get()->slice({0, sizeof(output.lookup)});
            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
            auto destinationSlice = readback.get()->slice({cellBytes + indexBytes, sizeof(output.lookup)});
            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
            if (auto commandResult = commands_->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
        }
        const std::array restore{
            render::BufferBarrierDesc{
                .buffer = output.snapshot.cells,
                .before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead},
            },
            render::BufferBarrierDesc{
                .buffer = output.snapshot.lightIndices,
                .before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead},
            },
        };
        if (auto commandResult = commands_->synchronize({.buffers = restore}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        GRID_CHECK(commands_->end());
        host_.endFrame();
        render::CommandBuffer* submissions[] = {commands_.get()};
        GRID_CHECK(tracker_.submit({.commandBuffers = {submissions, 1}}, *frames_[slot]));
        GRID_CHECK(frames_[slot]->wait(10'000'000'000ull));
        readback->invalidate();
        const auto* data = static_cast<const uint8_t*>(readback->map());
        GRID_CHECK(data != nullptr);
        output.cells.resize(static_cast<size_t>(output.snapshot.cellCount()));
        output.indices.resize(static_cast<size_t>(indexBytes / sizeof(uint32_t)));
        std::memcpy(output.cells.data(), data, static_cast<size_t>(cellBytes));
        std::memcpy(output.indices.data(), data + cellBytes, static_cast<size_t>(indexBytes));
        std::memcpy(output.lookup.data(), data + cellBytes + indexBytes, sizeof(output.lookup));
        readback->unmap();
        for (size_t cell = 0; cell < output.cells.size(); ++cell) {
            GRID_CHECK(output.cells[cell].offset == cell * desc.maxLightsPerCell);
            GRID_CHECK(output.cells[cell].count <= desc.maxLightsPerCell);
            GRID_CHECK(output.cells[cell].count == std::min(output.cells[cell].totalCount, desc.maxLightsPerCell));
            GRID_CHECK((output.cells[cell].overflow != 0) == (output.cells[cell].totalCount > desc.maxLightsPerCell));
        }
        const auto* visible = scene.visibleLights(view, slot);
        GRID_CHECK(visible != nullptr);
        for (uint32_t query = 0; query < 8; ++query) {
            uint32_t pixelX = query == 5 ? desc.width : 0;
            uint32_t pixelY = query == 6 ? desc.height : 0;
            float depth = desc.zNear;
            if (query == 1) { depth = desc.zFar; }
            if (query == 2) {
                depth = desc.orthoHeight > 0.0f ? (desc.zNear + desc.zFar) * 0.5f
                    : std::sqrt(desc.zNear * desc.zFar);
            }
            if (query == 3) { depth = desc.zNear * 0.5f; }
            if (query == 4) { depth = desc.zFar * 2.0f; }
            if (query == 7) { depth = std::numeric_limits<float>::quiet_NaN(); }
            uint32_t cell = UINT32_MAX;
            const bool inside = render::clusterLightGridCellIndex(output.snapshot.params, pixelX, pixelY, depth, cell);
            const bool fallback = !inside || output.cells[cell].overflow != 0;
            uint32_t expectedMask = 0;
            uint32_t expectedCount = 0;
            if (fallback) {
                for (const auto id : visible->localLights) { expectedMask |= 1u << id.index; }
                expectedCount = static_cast<uint32_t>(visible->localLights.size());
                for (uint32_t id = static_cast<uint32_t>(scene.lights().size());
                    id < scene.lights().size() + rectLights.size(); ++id) {
                    expectedMask |= 1u << id;
                    ++expectedCount;
                }
            } else {
                for (const auto id : output.cellLights(cell)) { expectedMask |= 1u << id; }
                expectedCount = output.cells[cell].count;
            }
            GRID_CHECK(output.lookup[query][0] == (fallback ? 1u : 0u));
            GRID_CHECK(output.lookup[query][1] == expectedCount);
            GRID_CHECK(output.lookup[query][2] == expectedMask);
            GRID_CHECK(output.lookup[query][3] == UINT32_MAX);
        }
        uint32_t globalMask = 0;
        float globalIntensity = 0.0f;
        for (const auto id : visible->unboundedLocalLights) {
            globalMask |= 1u << id.index;
            globalIntensity += scene.light(id)->source.gpu.colorIntensity[3];
        }
        GRID_CHECK(output.lookup[8][0] == visible->unboundedLocalLights.size());
        GRID_CHECK(output.lookup[8][1] == globalMask);
        GRID_CHECK(output.lookup[8][2] == UINT32_MAX);
        GRID_CHECK(output.lookup[8][3] == static_cast<uint32_t>(std::round(globalIntensity)));
        return RHITestResult::pass();
    }

    RHITestResult cancel(uint32_t slot)
    {
        GRID_CHECK(commands_->end());
        host_.endFrame();
        frames_[slot]->cancel();
        return RHITestResult::pass();
    }

    RHITestResult acceptUntracked(render::ClusterLightGrid& grid, render::GPUScene& scene,
        render::GPUSceneViewId view, const render::ClusterLightGridDesc& desc)
    {
        GRID_CHECK(scene.prepareView(view, 0, {.width = desc.width, .height = desc.height}));
        GRID_CHECK(pool_->reset());
        GRID_CHECK(commands_->begin());
        GRID_CHECK(grid.record(*device_, *commands_, host_, scene, view, 0, desc, log_));
        GRID_CHECK(grid.snapshot(scene) != nullptr && grid.snapshot(scene)->valid());
        const auto first = *grid.snapshot(scene);
        GRID_CHECK(commands_->end());
        render::CommandBuffer* firstSubmission[] = {commands_.get()};
        GRID_CHECK(queue_->submit({.commandBuffers = {firstSubmission, 1}}));

        // Recording another legacy command must not overwrite the first one's
        // buffers or descriptor table, even if the first submission is in flight.
        std::unique_ptr<render::CommandBuffer> secondCommands;
        GRID_CHECK(pool_->createCommandBuffer().transform([&](auto rhiValue) { secondCommands = std::move(rhiValue); }));
        GRID_CHECK(scene.prepareView(view, 0, {.width = desc.width, .height = desc.height}));
        GRID_CHECK(secondCommands->begin());
        GRID_CHECK(grid.record(*device_, *secondCommands, host_, scene, view, 0, desc, log_));
        GRID_CHECK(grid.snapshot(scene) != nullptr && grid.snapshot(scene)->valid());
        GRID_CHECK(grid.snapshot(scene)->cells != first.cells);
        GRID_CHECK(grid.snapshot(scene)->parameters != first.parameters);
        GRID_CHECK(secondCommands->end());
        render::CommandBuffer* secondSubmission[] = {secondCommands.get()};
        GRID_CHECK(queue_->submit({.commandBuffers = {secondSubmission, 1}}));
        GRID_CHECK(queue_->waitIdle());
        GRID_CHECK(grid.snapshot(scene) != nullptr);
        secondCommands.reset();

        GRID_CHECK(pool_->reset());
        GRID_CHECK(scene.prepareView(view, 0, {.width = desc.width, .height = desc.height}));
        GRID_CHECK(commands_->begin());
        GRID_CHECK(grid.record(*device_, *commands_, host_, scene, view, 0, desc, log_));
        GRID_CHECK(grid.snapshot(scene) != nullptr);
        GRID_CHECK(commands_->end());
        GRID_CHECK(pool_->reset());
        GRID_CHECK(grid.snapshot(scene) == nullptr);
        return RHITestResult::pass();
    }

    RHITestResult verifyOverlappedDeviceReuse(render::ClusterLightGrid& grid, render::GPUScene& scene,
        render::GPUSceneViewId view, const render::ClusterLightGridDesc& desc)
    {
        std::unique_ptr<render::Semaphore> gate;
        GRID_CHECK(device_->createSemaphore({.initialValue = 0}).transform([&](auto s) { gate = std::move(s); }));
        struct GateGuard {
            render::Semaphore* sem = nullptr;
            render::Queue* queue = nullptr;
            ~GateGuard()
            {
                if (sem != nullptr && sem->currentValue() < 1) { (void)sem->signal(1); }
                if (queue != nullptr) { (void)queue->waitIdle(); }
            }
        } gateGuard{gate.get(), queue_};

        std::unique_ptr<render::CommandPool> secondPool;
        std::unique_ptr<render::CommandBuffer> secondCommands;
        GRID_CHECK(device_->createCommandPool(*queue_).transform([&](auto v) { secondPool = std::move(v); }));
        GRID_CHECK(secondPool->createCommandBuffer().transform([&](auto v) { secondCommands = std::move(v); }));

        const uint64_t cellBytes = sizeof(render::ClusterLightGridCell);
        std::unique_ptr<render::Buffer> readback0, readback1;
        GRID_CHECK(device_->createBuffer({.size = cellBytes,
            .usage = render::BufferUsageBits::TransferDestination,
            .memoryLocation = render::MemoryLocation::HostReadback}).transform([&](auto v) { readback0 = std::move(v); }));
        GRID_CHECK(device_->createBuffer({.size = cellBytes,
            .usage = render::BufferUsageBits::TransferDestination,
            .memoryLocation = render::MemoryLocation::HostReadback}).transform([&](auto v) { readback1 = std::move(v); }));

        auto copyCell0 = [&](render::CommandBuffer& cmd, render::Buffer* cells, render::Buffer* dst) -> RHITestResult {
            const std::array toCopy{
                render::BufferBarrierDesc{
                    .buffer = cells,
                    .before = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead},
                    .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                },
                render::BufferBarrierDesc{
                    .buffer = dst,
                    .before = {},
                    .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite},
                },
            };
            GRID_CHECK(cmd.synchronize({.buffers = toCopy}));
            auto srcSlice = cells->slice({0, cellBytes});
            auto dstSlice = dst->slice({0, cellBytes});
            GRID_CHECK(srcSlice && dstSlice);
            GRID_CHECK(cmd.copyBuffer(*srcSlice, *dstSlice));
            const render::BufferBarrierDesc restore{
                .buffer = cells,
                .before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead},
            };
            GRID_CHECK(cmd.synchronize({.buffers = {&restore, 1}}));
            return RHITestResult::pass();
        };

        // Frame 0 (slot 0): 2 lights, held in flight behind `gate`.
        std::vector<scene::PunctualLight> twoLights(2, makeGridLight("point", float3(0.0f, 0.0f, -5.0f), 1.0));
        GRID_CHECK(scene.syncLights({}, twoLights));
        GRID_CHECK(scene.prepareView(view, 0, {.width = desc.width, .height = desc.height}));
        GRID_CHECK(frames_[0]->begin(nextFrame_++));
        GRID_CHECK(pool_->reset());
        GRID_CHECK(commands_->begin(frames_[0]->submissionContext()));
        GRID_CHECK(host_.beginFrame(nextFrame_ - 1, 0, nullptr, log_, frames_[0].get()));
        GRID_CHECK(grid.record(*device_, *commands_, host_, scene, view, 0, desc, log_));
        GRID_CHECK(grid.snapshot(scene) != nullptr && grid.snapshot(scene)->valid());
        const auto snap0 = *grid.snapshot(scene);
        if (auto copied = copyCell0(*commands_, snap0.cells, readback0.get()); !copied.passed) { return copied; }
        GRID_CHECK(commands_->end());
        host_.endFrame();
        render::CommandBuffer* sub0[] = {commands_.get()};
        const render::SemaphoreSubmitDesc waitGate{
            .semaphore = gate.get(), .value = 1, .stages = render::PipelineStageBits::AllCommands};
        GRID_CHECK(tracker_.submit({
            .waitSemaphores = {&waitGate, 1},
            .commandBuffers = {sub0, 1},
        }, *frames_[0]));
        GRID_CHECK(!frames_[0]->completion().isComplete());

        // Frame 1 (slot 1): 5 lights recorded while Frame 0 is still in flight.
        // Device cells/indices must be shared in-place; HostUpload buffers must stay isolated.
        std::vector<scene::PunctualLight> fiveLights(5, makeGridLight("point", float3(0.0f, 0.0f, -5.0f), 1.0));
        GRID_CHECK(scene.syncLights({}, fiveLights));
        GRID_CHECK(scene.prepareView(view, 1, {.width = desc.width, .height = desc.height}));
        GRID_CHECK(frames_[1]->begin(nextFrame_++));
        GRID_CHECK(secondPool->reset());
        GRID_CHECK(secondCommands->begin(frames_[1]->submissionContext()));
        GRID_CHECK(host_.beginFrame(nextFrame_ - 1, 1, nullptr, log_, frames_[1].get()));
        GRID_CHECK(grid.record(*device_, *secondCommands, host_, scene, view, 1, desc, log_));
        GRID_CHECK(grid.snapshot(scene) != nullptr && grid.snapshot(scene)->valid());
        const auto snap1 = *grid.snapshot(scene);
        GRID_CHECK(snap1.cells == snap0.cells);
        GRID_CHECK(snap1.lightIndices == snap0.lightIndices);
        GRID_CHECK(snap1.parameters != snap0.parameters);
        GRID_CHECK(snap1.lights != snap0.lights);
        GRID_CHECK(snap1.candidates != snap0.candidates);
        if (auto copied = copyCell0(*secondCommands, snap1.cells, readback1.get()); !copied.passed) { return copied; }
        GRID_CHECK(secondCommands->end());
        host_.endFrame();
        render::CommandBuffer* sub1[] = {secondCommands.get()};
        GRID_CHECK(tracker_.submit({.commandBuffers = {sub1, 1}}, *frames_[1]));

        GRID_CHECK(gate->signal(1));
        GRID_CHECK(frames_[0]->wait(10'000'000'000ull));
        GRID_CHECK(frames_[1]->wait(10'000'000'000ull));

        render::ClusterLightGridCell cell0{}, cell1{};
        readback0->invalidate();
        const void* mapped0 = readback0->map();
        GRID_CHECK(mapped0 != nullptr);
        std::memcpy(&cell0, mapped0, sizeof(cell0));
        readback0->unmap();
        readback1->invalidate();
        const void* mapped1 = readback1->map();
        GRID_CHECK(mapped1 != nullptr);
        std::memcpy(&cell1, mapped1, sizeof(cell1));
        readback1->unmap();
        GRID_CHECK(cell0.totalCount == 2u && cell0.count == 2u && cell0.overflow == 0u);
        GRID_CHECK(cell1.totalCount == 5u && cell1.count == 2u && cell1.overflow == 1u);
        return RHITestResult::pass();
    }

    RHITestResult reload(render::ClusterLightGrid& grid, const render::GPUScene& scene)
    {
        GRID_CHECK(grid.snapshot(scene) != nullptr);
        const auto revision = grid.snapshot(scene)->buildRevision;
        std::unique_ptr<render::RenderSubsystemShaderReload> staged;
        GRID_CHECK(grid.prepareShaderReload(*device_, log_).transform([&](auto value) { staged = std::move(value); }));
        GRID_CHECK(staged != nullptr);
        GRID_CHECK(grid.snapshot(scene) != nullptr && grid.snapshot(scene)->buildRevision == revision);
        staged.reset();
        GRID_CHECK(grid.snapshot(scene) != nullptr);
        GRID_CHECK(grid.prepareShaderReload(*device_, log_).transform([&](auto value) { staged = std::move(value); }));
        GRID_CHECK(staged != nullptr);
        staged->commit();
        GRID_CHECK(grid.snapshot(scene) == nullptr);
        return RHITestResult::pass();
    }

private:
    std::unique_ptr<render::Device> device_;
    render::Queue* queue_ = nullptr;
    bool enableValidation_ = false;
    render::RenderSubsystemHost host_;
    render::QueueSubmissionTracker tracker_;
    render::ComputeProgram lookupProgram_;
    std::unique_ptr<render::CommandPool> pool_;
    std::unique_ptr<render::CommandBuffer> commands_;
    std::array<std::unique_ptr<render::RenderFrameContext>, 2> frames_;
    std::string log_;
    uint64_t nextFrame_ = 1;
};

class ClusterLightGridLayoutTest final : public RHITest {
public:
    ClusterLightGridLayoutTest()
    {
        type = RHITestType::Validation;
        name = "cluster_light_grid_layout";
    }

    RHITestResult run(RHITestContext&) override
    {
        auto desc = gridDesc();
        desc.width = 129;
        desc.height = 65;
        desc.aspect = 2.0f;
        render::ClusterLightGridParams params;
        std::string log;
        GRID_CHECK(render::buildClusterLightGridParams(desc, log).transform([&](auto value) { params = std::move(value); }));
        GRID_CHECK((params.grid == std::array<uint32_t, 4>{3, 2, 4, 64}));
        GRID_CHECK((params.viewport == std::array<uint32_t, 4>{129, 65, 8, 0}));
        GRID_CHECK(std::abs(params.upExtent[3] - 1.0f) < 0.00001f);
        GRID_CHECK(std::abs(params.forwardExtent[3] - 2.0f) < 0.00001f);
        for (uint32_t slice = 0; slice <= 4; ++slice) {
            GRID_CHECK(std::abs(render::clusterLightGridSliceDepth(params, slice) - std::exp2(float(slice))) < 0.0001f);
        }
        uint32_t cell = UINT32_MAX;
        GRID_CHECK(render::clusterLightGridCellIndex(params, 0, 0, 1.0f, cell) && cell == 0);
        GRID_CHECK(render::clusterLightGridCellIndex(params, 128, 64, 16.0f, cell) && cell == 23);
        for (uint32_t slice = 0; slice < 4; ++slice) {
            GRID_CHECK(render::clusterLightGridCellIndex(params, 64, 0, std::exp2(float(slice) + 0.5f), cell));
            GRID_CHECK(cell == slice * 6 + 1);
        }
        GRID_CHECK(!render::clusterLightGridCellIndex(params, 129, 0, 4.0f, cell));
        GRID_CHECK(!render::clusterLightGridCellIndex(params, 0, 65, 4.0f, cell));
        GRID_CHECK(!render::clusterLightGridCellIndex(params, 0, 0, 0.99f, cell));
        GRID_CHECK(!render::clusterLightGridCellIndex(params, 0, 0, 16.01f, cell));
        GRID_CHECK(!render::clusterLightGridCellIndex(params, 0, 0, std::numeric_limits<float>::quiet_NaN(), cell));
        GRID_CHECK(!render::clusterLightGridCellIndex(params, 0, 0, std::numeric_limits<float>::infinity(), cell));

        desc.orthoHeight = 4.0f;
        desc.eye = float3(1.0f, 2.0f, 3.0f);
        desc.center = float3(2.0f, 2.0f, 3.0f);
        GRID_CHECK(render::buildClusterLightGridParams(desc, log).transform([&](auto value) { params = std::move(value); }));
        GRID_CHECK(params.viewport[3] == 1);
        GRID_CHECK(params.upExtent[3] == 2.0f && params.forwardExtent[3] == 4.0f);
        GRID_CHECK(params.forwardExtent[0] == 1.0f && params.rightFar[2] == 1.0f);
        for (uint32_t slice = 0; slice <= 4; ++slice) {
            GRID_CHECK(std::abs(render::clusterLightGridSliceDepth(params, slice) - (1.0f + 3.75f * slice)) < 0.0001f);
        }
        for (uint32_t slice = 0; slice < 4; ++slice) {
            GRID_CHECK(render::clusterLightGridCellIndex(params, 0, 64, 1.0f + 3.75f * (slice + 0.5f), cell));
            GRID_CHECK(cell == slice * 6 + 3);
        }
        const auto validDesc = desc;
        auto invalid = [&](auto edit) {
            auto candidate = validDesc;
            edit(candidate);
            return !render::buildClusterLightGridParams(candidate, log).transform([&](auto value) { params = std::move(value); });
        };
        GRID_CHECK(invalid([](auto& d) { d.width = 0; }));
        GRID_CHECK(invalid([](auto& d) { d.height = 0; }));
        GRID_CHECK(invalid([](auto& d) { d.tileSize = 0; }));
        GRID_CHECK(invalid([](auto& d) { d.depthSliceCount = 0; }));
        GRID_CHECK(invalid([](auto& d) { d.maxLightsPerCell = 0; }));
        GRID_CHECK(invalid([](auto& d) { d.zNear = 0.0f; }));
        GRID_CHECK(invalid([](auto& d) { d.zFar = d.zNear; }));
        GRID_CHECK(invalid([](auto& d) { d.aspect = std::numeric_limits<float>::quiet_NaN(); }));
        GRID_CHECK(invalid([](auto& d) { d.center = d.eye; }));
        GRID_CHECK(invalid([](auto& d) { d.up = d.center - d.eye; }));
        GRID_CHECK(invalid([](auto& d) { d.width = UINT32_MAX; d.height = UINT32_MAX; d.tileSize = 1; }));
        return RHITestResult::pass("partial tiles, perspective logarithmic/orthographic linear Z, lookup fallback and invalid limits");
    }
};

class ClusterLightGridGPUCullTest final : public RHITest {
public:
    ClusterLightGridGPUCullTest()
    {
        type = RHITestType::Command;
        name = "cluster_light_grid_gpu_culling";
    }

    RHITestResult run(RHITestContext& context) override
    {
        GridHarness harness(context);
        auto result = harness.initialize();
        if (!result.passed) { return result; }
        render::GPUScene scene;
        scene.setDefaultFrameSlotCount(2);
        const auto view = scene.createView();
        render::ClusterLightGrid grid;
        auto desc = gridDesc();
        std::vector<scene::PunctualLight> lights{
            makeGridLight("point", float3(0.0f, 0.0f, -6.0f), 100.0),
            makeGridLight("point", float3(0.0f), 0.0),
            makeGridLight("point", float3(1000.0f), 0.0),
            makeGridLight("point", float3(-3.0f, 3.0f, -6.0f), 0.2),
            makeGridLight("point", float3(3.0f, -3.0f, -6.0f), 0.2),
            makeGridLight("point", float3(-3.0f, 3.0f, -12.0f), 0.2),
        };
        lights[0].enabled = false;
        GRID_CHECK(scene.syncLights({}, lights));
        GridReadback data;
        result = harness.run(grid, scene, view, 0, desc, data);
        if (!result.passed) { return result; }
        GRID_CHECK((data.snapshot.params.counts == std::array<uint32_t, 4>{3, 6, 2, 6}));
        GRID_CHECK(data.cells.size() == 16);
        for (uint32_t index = 0; index < 16; ++index) {
            const std::vector<uint32_t> expected = index == 8 ? std::vector<uint32_t>{3}
                : index == 11 ? std::vector<uint32_t>{4}
                : index == 12 ? std::vector<uint32_t>{5} : std::vector<uint32_t>{};
            GRID_CHECK(data.cellLights(index) == expected);
            GRID_CHECK(data.cells[index].overflow == 0);
        }

        // Both spots' range spheres overlap the right/top cell. Only the +X
        // cone reaches it; the narrow +Y cone must fail the cone/AABB plane test.
        lights = {
            makeGridLight("point", float3(0.0f), 1.0),
            makeGridLight("spot", float3(-1.0f, 2.0f, -7.0f), 4.0),
            makeGridLight("spot", float3(-1.0f, 2.0f, -7.0f), 4.0),
            makeGridLight("point", float3(1.0f, 2.0f, -7.0f), 0.2),
        };
        lights[0].enabled = false;
        lights[1].direction = float3(1.0f, 0.0f, 0.0f);
        lights[2].direction = float3(0.0f, 1.0f, 0.0f);
        for (size_t index : {size_t(1), size_t(2)}) {
            lights[index].properties.innerConeAngle = 0.0;
            lights[index].properties.outerConeAngle = 0.1;
        }
        GRID_CHECK(scene.syncLights({}, lights));
        GRID_CHECK(grid.snapshot(scene) == nullptr);
        desc.orthoHeight = 8.0f;
        desc.zFar = 17.0f;
        result = harness.run(grid, scene, view, 0, desc, data);
        if (!result.passed) { return result; }
        GRID_CHECK((data.snapshot.params.counts == std::array<uint32_t, 4>{3, 4, 0, 4}));
        GRID_CHECK(data.cellLights(5) == std::vector<uint32_t>({1, 3}));
        GRID_CHECK(scene.prepareView(view, 0, {.width = desc.width, .height = desc.height}));
        GRID_CHECK(grid.snapshot(scene) == nullptr);
        // A light just across a tile edge can illuminate a jittered sample in
        // the neighboring tile. Guard bands must cover it without shifting lookup.
        desc = gridDesc();
        desc.orthoHeight = 4.0f;
        lights = {makeGridLight("point", float3(0.015625f, 1.0f, -2.0f), 0.001)};
        GRID_CHECK(scene.syncLights({}, lights));
        result = harness.run(grid, scene, view, 0, desc, data);
        if (!result.passed) { return result; }
        GRID_CHECK(data.cells[0].count == 0);
        desc.jitterGuardPixels = 1.0f;
        result = harness.run(grid, scene, view, 0, desc, data);
        if (!result.passed) { return result; }
        GRID_CHECK(data.cells[0].count == 1);
        return RHITestResult::pass("GPU light intersections, stable source slots, globals, camera invalidation and temporal jitter guard bands");
    }
};

class ClusterLightGridRectCullTest final : public RHITest {
public:
    ClusterLightGridRectCullTest()
    {
        type = RHITestType::Command;
        name = "cluster_light_grid_rect_culling";
    }

    RHITestResult run(RHITestContext& context) override
    {
        GridHarness harness(context);
        auto result = harness.initialize();
        if (!result.passed) { return result; }
        render::GPUScene scene;
        const auto view = scene.createView();
        render::ClusterLightGrid grid;
        auto desc = gridDesc();
        desc.width = desc.height = 64;
        desc.orthoHeight = 8.0f;
        desc.zFar = 17.0f;
        std::array lights{
            makeGridLight("point", float3(0, 0, -10), 0.25),
            makeGridLight("point", float3(0, 0, -10), 0.25),
            makeGridLight("point", float3(0, 0, -10), 0.0),
        };
        lights[0].enabled = false;
        GRID_CHECK(scene.syncLights({}, lights));
        std::array<scene::RectLight, 3> rects{
            scene::RectLight{.position = {0, 0, -6}, .direction = {0, 0, -1}},
            scene::RectLight{.position = {0, 0, -6}, .direction = {0, 0, 1}, .range = 0.25f},
            scene::RectLight{.position = {20, 0, -6}, .direction = {0, 0, -1}, .width = 100.0f, .range = 0.25f},
        };
        const auto rectRecords = render::buildRectLightRecords(rects);
        GRID_CHECK(rectRecords);
        GridReadback data;
        result = harness.run(grid, scene, view, 0, desc, data, *rectRecords);
        if (!result.passed) { return result; }
        GRID_CHECK((data.snapshot.params.counts == std::array<uint32_t, 4>{4, 3, 1, 6}));
        GRID_CHECK(data.snapshot.rectLights != nullptr && data.snapshot.rectLightCount() == 3);
        GRID_CHECK(data.cellLights(0).empty());
        GRID_CHECK(data.cellLights(1) == std::vector<uint32_t>({3, 4}));
        GRID_CHECK(data.cellLights(2) == std::vector<uint32_t>({1, 3}));
        GRID_CHECK(data.cellLights(3) == std::vector<uint32_t>{3});

        desc.maxLightsPerCell = 1;
        result = harness.run(grid, scene, view, 0, desc, data, *rectRecords);
        if (!result.passed) { return result; }
        GRID_CHECK(data.cells[2].overflow == 1u);
        GRID_CHECK(data.lookup[2][0] == 1u && data.lookup[2][2] == 0x3au);
        GRID_CHECK(data.lookup[8][0] == 1u && data.lookup[8][1] == (1u << 2u));

        rects[0].direction = float3(0, 0, 1);
        rects[1].enabled = false;
        const auto editedRects = render::buildRectLightRecords(rects);
        GRID_CHECK(editedRects);
        result = harness.run(grid, scene, view, 0, desc, data, *editedRects);
        if (!result.passed) { return result; }
        GRID_CHECK(data.snapshot.rectLightCount() == 2);
        GRID_CHECK(data.cellLights(0) == std::vector<uint32_t>{3});
        GRID_CHECK(data.cellLights(1) == std::vector<uint32_t>{3});
        GRID_CHECK(data.cellLights(2) == std::vector<uint32_t>{1});
        GRID_CHECK(data.cellLights(3).empty());
        return RHITestResult::pass("Mixed punctual and Rect Lights preserve source slots, half-space and range culling, and overflow fallback");
    }
};

class ClusterLightGridGPULifecycleTest final : public RHITest {
public:
    ClusterLightGridGPULifecycleTest()
    {
        type = RHITestType::Command;
        name = "cluster_light_grid_gpu_overflow_lifecycle";
    }

    RHITestResult run(RHITestContext& context) override
    {
        GridHarness harness(context);
        auto result = harness.initialize();
        if (!result.passed) { return result; }
        render::GPUScene scene;
        scene.setDefaultFrameSlotCount(2);
        const auto view = scene.createView();
        const auto secondView = scene.createView();
        render::ClusterLightGrid first, otherSlot, otherView;
        auto desc = gridDesc();
        desc.width = desc.height = 64;
        desc.depthSliceCount = 1;
        desc.maxLightsPerCell = 2;
        desc.zFar = 9.0f;
        desc.orthoHeight = 8.0f;
        std::vector<scene::PunctualLight> lights(5,
            makeGridLight("point", float3(0.0f, 0.0f, -5.0f), 1.0));
        lights.push_back(makeGridLight("point", float3(0.0f), 0.0));
        lights.push_back(makeGridLight("point", float3(1000.0f), 0.0));
        GRID_CHECK(scene.syncLights({}, lights));
        result = harness.acceptUntracked(first, scene, view, desc);
        if (!result.passed) { return result; }
        GridReadback firstData, slotData, viewData;
        result = harness.run(first, scene, view, 0, desc, firstData);
        if (!result.passed) { return result; }
        GRID_CHECK((firstData.snapshot.params.counts == std::array<uint32_t, 4>{5, 7, 2, 7}));
        GRID_CHECK(firstData.cells[0].count == 2 && firstData.cells[0].totalCount == 5 && firstData.cells[0].overflow == 1);
        const auto stored = firstData.cellLights(0);
        GRID_CHECK(stored.size() == 2 && stored[0] < stored[1] && stored[1] < 5);
        result = harness.run(otherSlot, scene, view, 1, desc, slotData);
        if (!result.passed) { return result; }
        result = harness.run(otherView, scene, secondView, 0, desc, viewData);
        if (!result.passed) { return result; }
        GRID_CHECK(first.snapshot(scene) != nullptr && otherSlot.snapshot(scene) != nullptr && otherView.snapshot(scene) != nullptr);
        GRID_CHECK(firstData.snapshot.cells != slotData.snapshot.cells && firstData.snapshot.cells != viewData.snapshot.cells);
        GRID_CHECK(slotData.snapshot.cells != viewData.snapshot.cells);
        GRID_CHECK(slotData.snapshot.sourceView == view && slotData.snapshot.frameSlot == 1);
        GRID_CHECK(viewData.snapshot.sourceView == secondView && viewData.snapshot.frameSlot == 0);

        auto largerDesc = desc;
        largerDesc.width = 128;
        result = harness.run(otherSlot, scene, view, 1, largerDesc, slotData);
        if (!result.passed) { return result; }
        GRID_CHECK(slotData.cells.size() == 2);
        const auto* largerCells = slotData.snapshot.cells;
        result = harness.run(otherSlot, scene, view, 1, desc, slotData);
        if (!result.passed) { return result; }
        GRID_CHECK(slotData.cells.size() == 1 && slotData.snapshot.cells == largerCells);
        GRID_CHECK(slotData.cells[0].count == 2 && slotData.cells[0].totalCount == 5);

        const auto* cellsBeforeReload = firstData.snapshot.cells;
        result = harness.reload(first, scene);
        if (!result.passed) { return result; }
        result = harness.run(first, scene, view, 0, desc, firstData);
        if (!result.passed) { return result; }
        GRID_CHECK(firstData.snapshot.cells == cellsBeforeReload);
        GRID_CHECK(firstData.cells[0].totalCount == 5);

        const auto previousRevision = firstData.snapshot.buildRevision;
        result = harness.record(first, scene, view, 0, desc);
        if (!result.passed) { return result; }
        GRID_CHECK(first.snapshot(scene)->buildRevision > previousRevision);
        result = harness.cancel(0);
        if (!result.passed) { return result; }
        GRID_CHECK(first.snapshot(scene) == nullptr);
        GRID_CHECK(otherSlot.snapshot(scene) != nullptr && otherView.snapshot(scene) != nullptr);
        result = harness.run(first, scene, view, 0, desc, firstData);
        if (!result.passed) { return result; }
        GRID_CHECK(firstData.cells[0].totalCount == 5);

        result = harness.verifyOverlappedDeviceReuse(first, scene, view, desc);
        if (!result.passed) { return result; }

        GRID_CHECK(scene.syncLights({}, {}));
        GRID_CHECK(first.snapshot(scene) == nullptr && otherSlot.snapshot(scene) == nullptr && otherView.snapshot(scene) == nullptr);
        result = harness.run(first, scene, view, 0, desc, firstData);
        if (!result.passed) { return result; }
        GRID_CHECK((firstData.snapshot.params.counts == std::array<uint32_t, 4>{0, 0, 0, 0}));
        GRID_CHECK(firstData.cells[0].count == 0 && firstData.cells[0].totalCount == 0 && firstData.cells[0].overflow == 0);
        GRID_CHECK(scene.destroyView(view));
        GRID_CHECK(first.snapshot(scene) == nullptr);
        first.clear();
        GRID_CHECK(first.snapshot(scene) == nullptr);
        return RHITestResult::pass("GPU overflow flag/full-list fallback contract, empty reset, per-view/slot isolation and cancellation recovery");
    }
};

METALLIC_REGISTER_RHI_TEST(ClusterLightGridLayoutTest);
METALLIC_REGISTER_RHI_TEST(ClusterLightGridGPUCullTest);
METALLIC_REGISTER_RHI_TEST(ClusterLightGridRectCullTest);
METALLIC_REGISTER_RHI_TEST(ClusterLightGridGPULifecycleTest);

#undef GRID_CHECK

} // namespace
} // namespace metallic::tests
