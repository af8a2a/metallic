#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Environment/CelestialPhotometry.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenLightingHistory.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include <stdexcept>
#include <string>

#include "RHITest.h"
#include "harness/Fixtures.h"
#include "harness/Fixtures.h"

#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"

#include <array>
#include <cstring>
#include <memory>
#include <string>

namespace metallic::tests {
namespace {

render::TextureDesc makeHistoryTextureDesc(uint32_t width, uint32_t height)
{
    return render::TextureDesc{
        .type = render::TextureType::Texture2D,
        .usage = render::TextureUsageBits::Sampled |
            render::TextureUsageBits::Storage |
            render::TextureUsageBits::TransferSource,
        .format = render::Format::RGBA8Unorm,
        .width = width,
        .height = height,
        .depth = 1,
        .mipCount = 1,
        .layerCount = 1,
        .memoryLocation = render::MemoryLocation::Device,
    };
}

class HistoryTextureLifecycleTest : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"history.texture.lifecycle.contract"}, bench::Layer::Core, "core", "core");
    }

    HistoryTextureLifecycleTest()
    {
        type = RHITestType::Resource;
        name = "history_texture_lifecycle";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::HistoryResourceManager manager;
        render::TextureDesc desc = makeHistoryTextureDesc(16, 16);

        render::Result<> result = manager.ensureTexture("uninitialized", desc);
        if (!render::hasError(result, render::Error::InvalidArgument)) {
            return RHITestResult::fail("ensureTexture succeeded before initialize");
        }

        result = manager.initialize(context.device);
        if (!result) {
            return RHITestResult::fail(std::string("HistoryResourceManager::initialize returned ") + toString(result));
        }

        const uint64_t initialInvalidationRevision = manager.invalidationRevision();
        manager.invalidateAll();
        if (manager.invalidationRevision() == initialInvalidationRevision) {
            return RHITestResult::fail("invalidateAll did not advance the history invalidation revision");
        }

        manager.beginFrame(0);
        result = manager.ensureTexture("color", desc);
        if (!result) {
            return RHITestResult::fail(std::string("ensureTexture returned ") + toString(result));
        }

        render::HistoryTextureRef current = manager.texture("color", render::HistorySlot::Current);
        render::HistoryTextureRef previous = manager.texture("color", render::HistorySlot::Previous);
        if (current.texture == nullptr || current.view == nullptr || current.desc == nullptr) {
            return RHITestResult::fail("current history texture ref is missing handles");
        }
        if (current.valid || previous.valid || manager.hasPrevious("color")) {
            return RHITestResult::fail("new history texture unexpectedly started valid");
        }

        manager.markWritten("color");
        if (!manager.texture("color", render::HistorySlot::Current).valid) {
            return RHITestResult::fail("markWritten did not validate the current texture slot");
        }

        manager.beginFrame(1);
        current = manager.texture("color", render::HistorySlot::Current);
        previous = manager.texture("color", render::HistorySlot::Previous);
        if (current.valid) {
            return RHITestResult::fail("beginFrame left stale current texture data valid");
        }
        if (!previous.valid || !manager.hasPrevious("color")) {
            return RHITestResult::fail("previous texture slot was not valid on the next frame");
        }

        desc.width = 32;
        result = manager.ensureTexture("color", desc);
        if (!result) {
            return RHITestResult::fail(std::string("ensureTexture(resized) returned ") + toString(result));
        }

        current = manager.texture("color", render::HistorySlot::Current);
        previous = manager.texture("color", render::HistorySlot::Previous);
        if (current.texture == nullptr || current.desc == nullptr || current.desc->width != 32) {
            return RHITestResult::fail("resized current texture ref is invalid");
        }
        if (current.valid || previous.valid || manager.hasPrevious("color")) {
            return RHITestResult::fail("texture descriptor change did not invalidate history");
        }

        if (manager.texture("missing", render::HistorySlot::Current).texture != nullptr) {
            return RHITestResult::fail("missing texture returned a handle");
        }

        return RHITestResult::pass();
    }
};

class HistoryVolumeLifecycleTest : public RHITest {
public:
    HistoryVolumeLifecycleTest()
    {
        type = RHITestType::Resource;
        name = "history_volume_lifecycle";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr std::array<float, 4> slices{0.0f, 0.25f, 0.5f, 1.0f};
        TextureDesc desc{.type = TextureType::Texture3D,
            .usage = TextureUsageBits::Storage | TextureUsageBits::Sampled |
                TextureUsageBits::TransferSource | TextureUsageBits::TransferDestination,
            .format = Format::R32Sfloat, .width = 1, .height = 1, .depth = static_cast<uint32_t>(slices.size())};
        HistoryResourceManager manager;
        if (!manager.initialize(context.device) || !manager.ensureTexture("volume", desc)) {
            return RHITestResult::fail("Could not create the history volume and its views");
        }
        auto upload = context.device.createBuffer({.size = sizeof(slices), .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload});
        auto readback = context.device.createBuffer({.size = sizeof(slices), .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback});
        if (!upload || !readback) { return RHITestResult::fail("Could not create volume transfer buffers"); }
        void* mapped = (*upload)->map();
        if (!mapped) { return RHITestResult::fail("Could not map volume upload"); }
        std::memcpy(mapped, slices.data(), sizeof(slices));
        (*upload)->flush();
        (*upload)->unmap();

        manager.beginFrame(0);
        const auto current = manager.texture("volume", HistorySlot::Current);
        {
            bench::GPUCommands write(context.graphicsQueue);
            auto source = (*upload)->slice();
            if (!source || !write.initialize(context.device) ||
                !manager.transitionTexture(*write.commands, "volume", HistorySlot::Current, ResourceState::TransferDestination) ||
                !write.commands->copyBufferToTexture({.texture = current.texture, .buffer = *source,
                    .width = 1, .height = 1, .depth = desc.depth}) ||
                !write.submitAndWait()) {
                return RHITestResult::fail("Could not write distinct values to the history volume slices");
            }
        }
        manager.markWritten("volume");
        manager.beginFrame(1);
        const auto previous = manager.texture("volume", HistorySlot::Previous);
        if (!previous.valid || previous.view != current.view || manager.texture("volume", HistorySlot::Current).valid) {
            return RHITestResult::fail("The submitted volume view was not preserved across frames");
        }
        {
            bench::GPUCommands read(context.graphicsQueue);
            auto destination = (*readback)->slice();
            const BufferBarrierDesc toHost{.buffer = readback->get(),
                .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead}};
            if (!destination || !read.initialize(context.device) ||
                !manager.transitionTexture(*read.commands, "volume", HistorySlot::Previous, ResourceState::TransferSource) ||
                !read.commands->copyTextureToBuffer({.texture = previous.texture, .buffer = *destination,
                    .width = 1, .height = 1, .depth = desc.depth}) ||
                !read.commands->synchronize({.buffers = {&toHost, 1}}) || !read.submitAndWait()) {
                return RHITestResult::fail("Could not read the previous volume slices");
            }
        }
        mapped = (*readback)->map();
        if (!mapped) { return RHITestResult::fail("Could not map volume readback"); }
        (*readback)->invalidate();
        const bool matches = std::memcmp(mapped, slices.data(), sizeof(slices)) == 0;
        (*readback)->unmap();
        if (!matches) { return RHITestResult::fail("Previous volume slice values changed across frames"); }

        desc.depth = 2;
        if (!manager.ensureTexture("volume", desc) || manager.hasPrevious("volume") ||
            manager.texture("volume", HistorySlot::Current).desc->depth != desc.depth) {
            return RHITestResult::fail("Changing only the slice count must invalidate and resize the volume");
        }
        return RHITestResult::pass();
    }
};

class HistoryBufferLifecycleTest : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"history.buffer.lifecycle.contract"}, bench::Layer::Core, "core", "core");
    }

    HistoryBufferLifecycleTest()
    {
        type = RHITestType::Resource;
        name = "history_buffer_lifecycle";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::HistoryResourceManager manager;
        render::Result<> result = manager.initialize(context.device);
        if (!result) {
            return RHITestResult::fail(std::string("HistoryResourceManager::initialize returned ") + toString(result));
        }

        render::BufferDesc desc{
            .size = 64,
            .structureStride = 16,
            .usage = render::BufferUsageBits::Storage | render::BufferUsageBits::TransferSource,
            .memoryLocation = render::MemoryLocation::Device,
        };

        manager.beginFrame(0);
        result = manager.ensureBuffer("moments", desc);
        if (!result) {
            return RHITestResult::fail(std::string("ensureBuffer returned ") + toString(result));
        }

        render::HistoryBufferRef current = manager.buffer("moments", render::HistorySlot::Current);
        render::HistoryBufferRef previous = manager.buffer("moments", render::HistorySlot::Previous);
        if (current.buffer == nullptr || current.desc == nullptr || current.view != nullptr || current.viewDesc != nullptr) {
            return RHITestResult::fail("buffer without view returned invalid ref metadata");
        }
        if (current.valid || previous.valid || manager.hasPrevious("moments")) {
            return RHITestResult::fail("new history buffer unexpectedly started valid");
        }

        manager.markWritten("moments");
        manager.beginFrame(1);
        if (!manager.buffer("moments", render::HistorySlot::Previous).valid ||
            !manager.hasPrevious("moments")) {
            return RHITestResult::fail("previous buffer slot was not valid on the next frame");
        }

        manager.invalidate("moments");
        if (manager.hasPrevious("moments") ||
            manager.buffer("moments", render::HistorySlot::Previous).valid) {
            return RHITestResult::fail("invalidate did not clear buffer history validity");
        }

        manager.markWritten("moments");
        manager.beginFrame(2);
        if (!manager.hasPrevious("moments")) {
            return RHITestResult::fail("buffer was not valid before descriptor change");
        }

        desc.size = 128;
        result = manager.ensureBuffer("moments", desc);
        if (!result) {
            return RHITestResult::fail(std::string("ensureBuffer(resized) returned ") + toString(result));
        }

        current = manager.buffer("moments", render::HistorySlot::Current);
        previous = manager.buffer("moments", render::HistorySlot::Previous);
        if (current.buffer == nullptr || current.desc == nullptr || current.desc->size != 128) {
            return RHITestResult::fail("resized current buffer ref is invalid");
        }
        if (current.valid || previous.valid || manager.hasPrevious("moments")) {
            return RHITestResult::fail("buffer descriptor change did not invalidate history");
        }

        return RHITestResult::pass();
    }
};

class HistoryBufferViewLifecycleTest : public RHITest {
public:
    HistoryBufferViewLifecycleTest()
    {
        type = RHITestType::Resource;
        name = "history_buffer_view_lifecycle";
    }

    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        render::Result<> result = bench::createTestDevice(context, render::DeviceDesc{
                .applicationName = "Metallic History Buffer View Test",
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

        render::HistoryResourceManager manager;
        result = manager.initialize(*device);
        if (!result) {
            return RHITestResult::fail(std::string("HistoryResourceManager::initialize returned ") + toString(result));
        }

        render::BufferDesc desc{
            .size = 64,
            .structureStride = 16,
            .usage = render::BufferUsageBits::Storage,
            .memoryLocation = render::MemoryLocation::Device,
        };
        render::BufferViewDesc viewDesc{
            .type = render::BufferViewType::ReadWriteStructured,
            .range = {.offset = 0, .size = UINT64_MAX},
            .structureStride = 0,
        };

        manager.beginFrame(0);
        result = manager.ensureBuffer("structured", desc, &viewDesc);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(std::string("ensureBuffer(view) returned ") + toString(result));
            }
            return RHITestResult::fail(std::string("ensureBuffer(view) returned ") + toString(result));
        }

        render::HistoryBufferRef current = manager.buffer("structured", render::HistorySlot::Current);
        if (current.buffer == nullptr ||
            current.view == nullptr ||
            current.viewDesc == nullptr ||
            current.viewDesc->range.size != 64 ||
            current.viewDesc->structureStride != 16) {
            return RHITestResult::fail("buffer view ref did not expose normalized view metadata");
        }

        manager.markWritten("structured");
        manager.beginFrame(1);
        if (!manager.buffer("structured", render::HistorySlot::Previous).valid ||
            !manager.hasPrevious("structured")) {
            return RHITestResult::fail("previous buffer view slot was not valid on the next frame");
        }

        result = manager.ensureBuffer("structured", desc, &viewDesc);
        if (!result) {
            return RHITestResult::fail(std::string("ensureBuffer(view repeat) returned ") + toString(result));
        }
        if (!manager.hasPrevious("structured")) {
            return RHITestResult::fail("unchanged normalized buffer view descriptor invalidated history");
        }

        (void)device->waitIdle();
        return RHITestResult::pass();
    }
};

class HistoryResourceTransitionSmokeTest : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"history.transition.rollback.contract"}, bench::Layer::Core, "core", "core");
    }

    HistoryResourceTransitionSmokeTest()
    {
        type = RHITestType::Command;
        name = "history_resource_transition_smoke";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::HistoryResourceManager manager;
        render::Result<> result = manager.initialize(context.device);
        if (!result) {
            return RHITestResult::fail(std::string("HistoryResourceManager::initialize returned ") + toString(result));
        }

        manager.beginFrame(0);
        result = manager.ensureTexture("color", makeHistoryTextureDesc(8, 8));
        if (!result) {
            return RHITestResult::fail(std::string("ensureTexture returned ") + toString(result));
        }

        result = manager.ensureBuffer(
            "historyData",
            render::BufferDesc{
                .size = 64,
                .structureStride = 16,
                .usage = render::BufferUsageBits::Storage | render::BufferUsageBits::TransferSource,
                .memoryLocation = render::MemoryLocation::Device,
            });
        if (!result) {
            return RHITestResult::fail(std::string("ensureBuffer returned ") + toString(result));
        }

        std::unique_ptr<render::CommandPool> commandPool;
        result = context.device.createCommandPool(context.graphicsQueue).transform([&](auto rhiValue) { commandPool = std::move(rhiValue); });
        if (!result || commandPool == nullptr) {
            return RHITestResult::fail(std::string("createCommandPool returned ") + toString(result));
        }

        std::unique_ptr<render::CommandBuffer> commandBuffer;
        result = commandPool->createCommandBuffer().transform([&](auto rhiValue) { commandBuffer = std::move(rhiValue); });
        if (!result || commandBuffer == nullptr) {
            return RHITestResult::fail(std::string("createCommandBuffer returned ") + toString(result));
        }

        std::unique_ptr<render::Fence> fence;
        result = context.device.createFence(false).transform([&](auto rhiValue) { fence = std::move(rhiValue); });
        if (!result || fence == nullptr) {
            return RHITestResult::fail(std::string("createFence returned ") + toString(result));
        }

        // Failed recording must not publish a state that never reached the GPU.
        const auto oldTextureState = manager.texture("color", render::HistorySlot::Current).state;
        if (!render::hasError(manager.transitionTexture(*commandBuffer, "color", render::HistorySlot::Current,
                render::ResourceState::General), render::Error::InvalidArgument) ||
            !render::hasError(manager.transitionBuffer(*commandBuffer, "historyData", render::HistorySlot::Current,
                render::ResourceState::ShaderRead), render::Error::InvalidArgument) ||
            !render::hasError(manager.transitionBuffer(*commandBuffer, "historyData", render::HistorySlot::Current,
                render::ResourceState::ShaderRead), render::Error::InvalidArgument) ||
            manager.texture("color", render::HistorySlot::Current).state != oldTextureState) {
            return RHITestResult::fail("Failed barrier advanced history resource state");
        }

        result = commandBuffer->begin();
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::begin returned ") + toString(result));
        }

        result = manager.transitionTexture(
            *commandBuffer,
            "color",
            render::HistorySlot::Current,
            render::ResourceState::General);
        if (!result) {
            return RHITestResult::fail(std::string("transitionTexture(General) returned ") + toString(result));
        }
        result = manager.transitionTexture(
            *commandBuffer,
            "color",
            render::HistorySlot::Current,
            render::ResourceState::General,
            true);
        if (!result) {
            return RHITestResult::fail(std::string("transitionTexture(force General) returned ") + toString(result));
        }
        result = manager.transitionTexture(
            *commandBuffer,
            "color",
            render::HistorySlot::Current,
            render::ResourceState::ShaderRead);
        if (!result) {
            return RHITestResult::fail(std::string("transitionTexture(ShaderRead) returned ") + toString(result));
        }

        result = manager.transitionBuffer(
            *commandBuffer,
            "historyData",
            render::HistorySlot::Current,
            render::ResourceState::General);
        if (!result) {
            return RHITestResult::fail(std::string("transitionBuffer(General) returned ") + toString(result));
        }
        result = manager.transitionBuffer(
            *commandBuffer,
            "historyData",
            render::HistorySlot::Current,
            render::ResourceState::General,
            true);
        if (!result) {
            return RHITestResult::fail(std::string("transitionBuffer(force General) returned ") + toString(result));
        }
        result = manager.transitionBuffer(
            *commandBuffer,
            "historyData",
            render::HistorySlot::Current,
            render::ResourceState::TransferSource);
        if (!result) {
            return RHITestResult::fail(std::string("transitionBuffer(TransferSource) returned ") + toString(result));
        }

        result = commandBuffer->end();
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::end returned ") + toString(result));
        }

        render::CommandBuffer* commandBuffers[] = {commandBuffer.get()};
        result = context.graphicsQueue.submit(render::QueueSubmitDesc{
            .commandBuffers = {commandBuffers, 1},
            .signalFence = fence.get(),
        });
        if (!result) {
            return RHITestResult::fail(std::string("Queue::submit returned ") + toString(result));
        }

        result = fence->wait(5'000'000'000ull);
        if (!result) {
            return RHITestResult::fail(std::string("Fence::wait returned ") + toString(result));
        }

        result = context.graphicsQueue.waitIdle();
        if (!result) {
            return RHITestResult::fail(std::string("Queue::waitIdle returned ") + toString(result));
        }

        return RHITestResult::pass();
    }
};

class HistoryTexturePlannedStateTest : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"history.plannedState.transaction.contract"}, bench::Layer::Core, "core", "core");
    }

    HistoryTexturePlannedStateTest()
    {
        type = RHITestType::Command;
        name = "history_texture_planned_state_transactions";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        HistoryResourceManager manager;
        std::unique_ptr<CommandPool> pool;
        std::unique_ptr<CommandBuffer> commands;
        std::unique_ptr<Fence> fence;
        if (!manager.initialize(context.device) ||
            !manager.ensureTexture("color", makeHistoryTextureDesc(8, 8)) ||
            !context.device.createCommandPool(context.graphicsQueue).transform(
                [&](auto value) { pool = std::move(value); }) ||
            !pool->createCommandBuffer().transform([&](auto value) { commands = std::move(value); }) ||
            !context.device.createFence(false).transform([&](auto value) { fence = std::move(value); })) {
            return RHITestResult::fail("planned history setup failed");
        }
        const auto record = [&](ResourceState after, bool written) {
            const auto texture = manager.texture("color", HistorySlot::Current);
            const TextureBarrierDesc barrier{
                .texture = texture.texture,
                .oldLayout = metallic::render::textureLayoutForResourceState(texture.state),
                .newLayout = metallic::render::textureLayoutForResourceState(after),
                .before = metallic::render::resourceSyncScope(texture.state, metallic::render::PipelineStageBits::AllCommands),
                .after = metallic::render::resourceSyncScope(after, metallic::render::PipelineStageBits::AllCommands),
                .range = {.mipCount = 1, .layerCount = 1},
            };
            if (auto commandResult = commands->synchronize({.textures = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
            return manager.publishTextureState(*commands, "color", HistorySlot::Current, after, written);
        };
        manager.beginFrame(0);
        if (!commands->begin() || !record(ResourceState::General, true) ||
            !record(ResourceState::ShaderRead, false) || !commands->end()) {
            return RHITestResult::fail("could not record planned history states");
        }
        auto texture = manager.texture("color", HistorySlot::Current);
        if (texture.state != ResourceState::ShaderRead || !texture.valid) {
            return RHITestResult::fail("planned state was not visible to subsequent recordings");
        }
        // Cancellation must address the captured physical slot, after a frame
        // flip, and undo publications in reverse recording order.
        manager.beginFrame(1);
        if (!pool->reset()) { return RHITestResult::fail("planned history cancellation failed"); }
        texture = manager.texture("color", HistorySlot::Previous);
        if (texture.state != ResourceState::Undefined || texture.valid) {
            return RHITestResult::fail("cancel did not restore the original slot layout and invalidate history");
        }
        if (!commands->begin() || !record(ResourceState::General, true) || !commands->end()) {
            return RHITestResult::fail("could not record accepted history state");
        }
        CommandBuffer* submitted[] = {commands.get()};
        if (!context.graphicsQueue.submit({
            .commandBuffers = {submitted, 1},
            .signalFence = fence.get(),
        }) || !fence->wait(5'000'000'000ull) || !pool->reset()) {
            (void)context.graphicsQueue.waitIdle();
            return RHITestResult::fail("accepted history submission failed");
        }
        texture = manager.texture("color", HistorySlot::Current);
        if (texture.state != ResourceState::General || !texture.valid) {
            return RHITestResult::fail("reset rolled back an accepted history publication");
        }
        if (!commands->begin() || !record(ResourceState::ShaderRead, false) ||
            !commands->end() || !pool->reset()) {
            return RHITestResult::fail("could not cancel a history layout update");
        }
        texture = manager.texture("color", HistorySlot::Current);
        if (texture.state != ResourceState::General || texture.valid) {
            return RHITestResult::fail("cancel lost the last accepted layout or retained speculative contents");
        }
        if (!commands->begin() || !record(ResourceState::ShaderRead, true) ||
            !manager.ensureTexture("color", makeHistoryTextureDesc(16, 8)) ||
            !commands->end() || !pool->reset()) {
            return RHITestResult::fail("could not replace pending history storage");
        }
        texture = manager.texture("color", HistorySlot::Current);
        if (texture.state != ResourceState::Undefined || texture.valid || texture.desc->width != 16) {
            return RHITestResult::fail("old transaction modified the replacement history allocation");
        }
        return RHITestResult::pass();
    }
};

class HistoryInvalidationScopesTest : public RHITest {
public:
    HistoryInvalidationScopesTest()
    {
        type = RHITestType::Validation;
        name = "history_invalidation_scopes";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        HistoryResourceManager manager;
        const auto revisions = [&]() {
            return std::array{manager.invalidationRevision(), manager.reprojectionInvalidationRevision(),
                manager.geometryReprojectionInvalidationRevision(), manager.motionReprojectionInvalidationRevision(),
                manager.sunLightingReprojectionInvalidationRevision()};
        };
        auto before = revisions();
        if (!manager.initialize(context.device) || revisions()[0] == before[0] ||
            revisions()[1] == before[1] || revisions()[2] == before[2] ||
            revisions()[3] == before[3] || revisions()[4] == before[4]) {
            return RHITestResult::fail("Initialize must invalidate every history scope");
        }
        if (!manager.ensureBuffer("visibility", {.size = 64, .usage = BufferUsageBits::Storage})) {
            return RHITestResult::fail("Could not create scoped history validity fixture");
        }
        const TextureDesc texture{.type = TextureType::Texture2D, .usage = TextureUsageBits::Sampled,
            .format = Format::R32Sfloat, .width = 4, .height = 4, .depth = 1, .mipCount = 1, .layerCount = 1};
        if (!manager.ensureTexture("screenDepth", texture, {}, true) || !manager.ensureTexture("staticDepth", texture)) {
            return RHITestResult::fail("Could not create motion-retained history fixture");
        }
        uint64_t frameIndex = 0;
        for (const auto reason : {HistoryInvalidationReason::CameraMotion, HistoryInvalidationReason::GeometryMotion,
                HistoryInvalidationReason::LightingChange, HistoryInvalidationReason::SunLightingChange,
                HistoryInvalidationReason::Discontinuity}) {
            manager.beginFrame(frameIndex++);
            manager.markWritten("visibility");
            manager.markWritten("screenDepth");
            manager.markWritten("staticDepth");
            manager.beginFrame(frameIndex++);
            if (!manager.hasPrevious("visibility") || !manager.hasPrevious("screenDepth") || !manager.hasPrevious("staticDepth")) {
                return RHITestResult::fail("Scoped history fixture was not valid");
            }
            before = revisions();
            manager.invalidateAll(reason);
            const auto after = revisions();
            if (after[0] == before[0] || manager.hasPrevious("visibility") || manager.hasPrevious("staticDepth") ||
                manager.hasPrevious("screenDepth") != (reason == HistoryInvalidationReason::GeometryMotion) ||
                (after[1] != before[1]) != (reason != HistoryInvalidationReason::CameraMotion) ||
                (after[2] != before[2]) != (reason == HistoryInvalidationReason::Discontinuity ||
                    reason == HistoryInvalidationReason::GeometryMotion) ||
                (after[3] != before[3]) != (reason == HistoryInvalidationReason::Discontinuity ||
                    reason == HistoryInvalidationReason::LightingChange) ||
                (after[4] != before[4]) != (reason != HistoryInvalidationReason::CameraMotion &&
                    reason != HistoryInvalidationReason::SunLightingChange)) {
                return RHITestResult::fail("Invalidation reason changed an unrelated reprojection scope or retained resource validity");
            }
        }

        RenderWorld world;
        world.setEnvironment({.enabled = false, .visible = false});
        (void)world.consumeChanges();
        RenderSubsystemHost host;
        std::string log;
        if (!host.initialize(context.device, 1, log)) { return RHITestResult::fail(log); }
        host.setWorld(&world);
        const auto lightingOnly = RenderChangeBits::Lighting | RenderChangeBits::InvalidateTemporalHistory;
        const auto motionOnly = RenderChangeBits::Geometry | RenderChangeBits::InvalidateTemporalHistory;
        for (const auto changes : {lightingOnly, motionOnly, lightingOnly | RenderChangeBits::Geometry,
                lightingOnly | RenderChangeBits::Material, lightingOnly | RenderChangeBits::Residency,
                RenderChangeBits::InvalidateTemporalHistory}) {
            before = revisions();
            world.notifySceneChanged(changes);
            if (!host.beginFrame(frameIndex++, 0, &manager, log)) { return RHITestResult::fail(log); }
            host.endFrame();
            const auto after = revisions();
            if (after[0] == before[0] || after[1] == before[1] ||
                (after[2] != before[2]) != (changes != lightingOnly) ||
                (after[3] != before[3]) != (changes != motionOnly) || after[4] == before[4]) {
                return RHITestResult::fail("Subsystem host failed to distinguish motion or lighting from a discontinuity");
            }
        }
        auto environment = world.worldEnvironment();
        environment.sun.enabled = true;
        environment.sun.illuminance = 24.0f;
        before = revisions();
        if (!world.setWorldEnvironment(environment) || !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not publish an isolated Sun change: " + log);
        }
        host.endFrame();
        auto after = revisions();
        if (host.lastChanges() != lightingOnly || after[0] == before[0] || after[1] == before[1] ||
            after[2] != before[2] || after[3] != before[3] || after[4] != before[4]) {
            return RHITestResult::fail("An isolated Sun change must preserve only the reprojectable private scopes");
        }

        environment.sun.illuminance = 48.0f;
        before = after;
        if (!world.setWorldEnvironment(environment) || !world.setLighting(world.lighting()) ||
            !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not publish mixed lighting changes: " + log);
        }
        host.endFrame();
        after = revisions();
        if (after[3] == before[3] || after[4] == before[4]) {
            return RHITestResult::fail("A Sun change must not mask another lighting invalidation");
        }

        // PhysicalAtmosphere sun rotation preserves reprojectable scopes while sea-level transmittance
        // detects horizon crossings (>4x drop) instead of staying stuck on constant TOA irradiance.
        auto physical = environment::WorldEnvironment{};
        physical.source = environment::EnvironmentSource::PhysicalAtmosphere;
        physical.sun.enabled = true;
        physical.sun.direction = environment::celestialDirectionFromElevationAzimuth(33.0f, 285.0f);
        if (!world.setWorldEnvironment(physical) || !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not switch to PhysicalAtmosphere baseline: " + log);
        }
        host.endFrame();
        const float physicalDayIrradiance = world.sunIrradianceMax();
        const uint64_t nonSunBeforePhysicalRotate = world.nonSunLightingRevision();
        if (!(physicalDayIrradiance > 0.0f)) {
            return RHITestResult::fail("PhysicalAtmosphere daylight produced non-positive sea-level irradiance");
        }
        before = revisions();
        physical.sun.direction = environment::celestialDirectionFromElevationAzimuth(38.0f, 290.0f);
        if (!world.setWorldEnvironment(physical) || !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not rotate PhysicalAtmosphere sun: " + log);
        }
        host.endFrame();
        after = revisions();
        const float physicalRotatedIrradiance = world.sunIrradianceMax();
        if (host.lastChanges() != lightingOnly || world.nonSunLightingRevision() != nonSunBeforePhysicalRotate ||
            after[0] == before[0] || after[1] == before[1] ||
            after[2] != before[2] || after[3] != before[3] || after[4] != before[4] ||
            builtin_pass::lumenGlobalSunLightingChanged(physicalDayIrradiance, physicalRotatedIrradiance)) {
            return RHITestResult::fail("PhysicalAtmosphere sun rotation must preserve reprojectable lighting scopes");
        }

        // Moving the physical sun below the horizon drops sea-level irradiance to zero (>4x jump).
        before = after;
        physical.sun.direction = environment::celestialDirectionFromElevationAzimuth(-10.0f, 290.0f);
        if (!world.setWorldEnvironment(physical) || !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not lower PhysicalAtmosphere sun below horizon: " + log);
        }
        host.endFrame();
        after = revisions();
        if (world.nonSunLightingRevision() != nonSunBeforePhysicalRotate ||
            after[2] != before[2] || after[3] != before[3] || after[4] != before[4] ||
            world.sunIrradianceMax() != 0.0f ||
            !builtin_pass::lumenGlobalSunLightingChanged(physicalRotatedIrradiance, world.sunIrradianceMax())) {
            return RHITestResult::fail("PhysicalAtmosphere horizon crossing did not report a sea-level irradiance drop");
        }

        before = after;
        physical.sun.direction = environment::celestialDirectionFromElevationAzimuth(-20.0f, 295.0f);
        if (!world.setWorldEnvironment(physical) || !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not rotate PhysicalAtmosphere sun below horizon: " + log);
        }
        host.endFrame();
        after = revisions();
        if (world.sunIrradianceMax() != 0.0f ||
            builtin_pass::lumenGlobalSunLightingChanged(0.0f, world.sunIrradianceMax()) ||
            after[2] != before[2] || after[3] != before[3] || after[4] != before[4]) {
            return RHITestResult::fail("Moving PhysicalAtmosphere sun while below horizon must not trigger a global jump");
        }

        // Automatic astronomy clock progression without cloud wind also preserves reprojectable scopes.
        physical.astronomy.mode = environment::AstronomyMode::Astronomical;
        physical.time.paused = false;
        physical.time.timeScale = 60.0;
        physical.weather.cloudEnabled = false;
        if (!world.setWorldEnvironment(physical) || !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not configure automatic astronomy baseline: " + log);
        }
        host.endFrame();
        const uint64_t nonSunBeforeClock = world.nonSunLightingRevision();
        before = revisions();
        world.advanceWorldEnvironment(1.0);
        if (!host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not advance automatic astronomy clock: " + log);
        }
        host.endFrame();
        after = revisions();
        if (host.lastChanges() != lightingOnly || world.nonSunLightingRevision() != nonSunBeforeClock ||
            after[2] != before[2] || after[3] != before[3] || after[4] != before[4]) {
            return RHITestResult::fail("Automatic astronomy sun progression must preserve reprojectable scopes");
        }

        // Continuous cloud wind drift (windSpeed > 0) must advance weatherRevision for cloud shadows
        // while keeping environmentRevision, nonSunLightingRevision, and reprojectable scopes intact.
        physical.astronomy.mode = environment::AstronomyMode::Manual;
        physical.time.paused = true;
        physical.weather.cloudEnabled = true;
        physical.weather.cloudCoverage = 0.75f;
        physical.weather.cloudDensity = 1.0f;
        physical.weather.cloudExtinctionPerKm = 448.75f;
        physical.weather.cloudPatternWorldSizeKm = 1.28f;
        physical.weather.windSpeed = 12.0f;
        if (!world.setWorldEnvironment(physical) || !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not stage drifting cloud wind baseline: " + log);
        }
        host.endFrame();
        const uint64_t weatherBeforeWind = world.environmentSnapshot().weatherRevision;
        const uint64_t envBeforeWind = world.environmentRevision();
        const uint64_t nonSunBeforeWind = world.nonSunLightingRevision();
        before = revisions();
        world.advanceWorldEnvironment(1.0 / 60.0);
        if (!host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not advance smooth cloud wind frame: " + log);
        }
        host.endFrame();
        after = revisions();
        if (world.environmentSnapshot().weatherRevision <= weatherBeforeWind ||
            world.environmentRevision() != envBeforeWind ||
            world.nonSunLightingRevision() != nonSunBeforeWind ||
            host.lastChanges() != lightingOnly ||
            after[0] == before[0] || after[1] == before[1] ||
            after[2] != before[2] || after[3] != before[3] || after[4] != before[4]) {
            return RHITestResult::fail("Smooth cloud wind drift must preserve environmentRevision and reprojectable GI history scopes");
        }

        // Combined smooth astronomical clock + drifting cloud wind also preserves reprojectable scopes.
        physical.astronomy.mode = environment::AstronomyMode::Astronomical;
        physical.time.paused = false;
        physical.time.timeScale = 60.0;
        if (!world.setWorldEnvironment(physical) || !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not stage combined astronomy + cloud wind baseline: " + log);
        }
        host.endFrame();
        const uint64_t weatherBeforeCombined = world.environmentSnapshot().weatherRevision;
        const uint64_t celestialBeforeCombined = world.environmentSnapshot().celestialRevision;
        const uint64_t envBeforeCombined = world.environmentRevision();
        const uint64_t nonSunBeforeCombined = world.nonSunLightingRevision();
        before = revisions();
        world.advanceWorldEnvironment(1.0 / 60.0);
        if (!host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not advance combined astronomy + cloud wind frame: " + log);
        }
        host.endFrame();
        after = revisions();
        if (world.environmentSnapshot().weatherRevision <= weatherBeforeCombined ||
            world.environmentSnapshot().celestialRevision <= celestialBeforeCombined ||
            world.environmentRevision() != envBeforeCombined ||
            world.nonSunLightingRevision() != nonSunBeforeCombined ||
            after[2] != before[2] || after[3] != before[3] || after[4] != before[4]) {
            return RHITestResult::fail("Combined smooth sun progression and cloud wind drift must preserve reprojectable scopes");
        }

        // Discontinuous cloud wind teleport (e.g. 600s jump = 7.2 km) must invalidate environmentRevision and history.
        const uint64_t envBeforeWindJump = world.environmentRevision();
        const uint64_t nonSunBeforeWindJump = world.nonSunLightingRevision();
        before = revisions();
        world.advanceWorldEnvironment(600.0);
        if (!host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not advance discontinuous cloud wind jump: " + log);
        }
        host.endFrame();
        after = revisions();
        if (world.environmentRevision() == envBeforeWindJump ||
            world.nonSunLightingRevision() == nonSunBeforeWindJump ||
            after[3] == before[3] || after[4] == before[4]) {
            return RHITestResult::fail("Large discontinuous cloud wind jump must invalidate environmentRevision and non-sun history");
        }

        // Absolute elapsed-time seek (previous == nullptr) must also invalidate environmentRevision and history.
        const uint64_t envBeforeSeek = world.environmentRevision();
        const uint64_t nonSunBeforeSeek = world.nonSunLightingRevision();
        before = revisions();
        if (!world.setEnvironmentElapsedSeconds(0.0) || !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not execute absolute wind seek: " + log);
        }
        host.endFrame();
        after = revisions();
        if (world.environmentRevision() == envBeforeSeek ||
            world.nonSunLightingRevision() == nonSunBeforeSeek ||
            after[3] == before[3] || after[4] == before[4]) {
            return RHITestResult::fail("Absolute cloud wind seek must invalidate environmentRevision and non-sun history");
        }

        // Authored weather edits (e.g. cloudCoverage) still invalidate environmentRevision and history.
        const uint64_t envBeforeWeatherEdit = world.environmentRevision();
        const uint64_t nonSunBeforeWeatherEdit = world.nonSunLightingRevision();
        before = revisions();
        physical.weather.cloudCoverage = 0.45f;
        if (!world.setWorldEnvironment(physical) || !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not apply authored cloud coverage edit: " + log);
        }
        host.endFrame();
        after = revisions();
        if (world.environmentRevision() == envBeforeWeatherEdit ||
            world.nonSunLightingRevision() == nonSunBeforeWeatherEdit ||
            after[3] == before[3] || after[4] == before[4]) {
            return RHITestResult::fail("Authored weather edits must still invalidate environmentRevision and non-sun history");
        }

        // HDRI enabled + Moon enabled still treats Sun direction rotation as a smooth celestial edit.
        world.setEnvironment({.enabled = true, .visible = true});
        auto hdriMoon = environment::WorldEnvironment{};
        hdriMoon.source = environment::EnvironmentSource::HDRI;
        hdriMoon.sun.enabled = true;
        hdriMoon.sun.illuminance = 24.0f;
        hdriMoon.sun.direction = environment::celestialDirectionFromElevationAzimuth(40.0f, 120.0f);
        hdriMoon.moon.enabled = true;
        hdriMoon.moon.illuminance = 0.5f;
        hdriMoon.moon.direction = environment::celestialDirectionFromElevationAzimuth(20.0f, 300.0f);
        if (!world.setWorldEnvironment(hdriMoon) || !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not stage HDRI + Moon baseline: " + log);
        }
        host.endFrame();
        const uint64_t nonSunBeforeHdriRotate = world.nonSunLightingRevision();
        const float hdriIrradianceBefore = world.sunIrradianceMax();
        before = revisions();
        hdriMoon.sun.direction = environment::celestialDirectionFromElevationAzimuth(45.0f, 130.0f);
        if (!world.setWorldEnvironment(hdriMoon) || !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not rotate Sun with HDRI + Moon enabled: " + log);
        }
        host.endFrame();
        after = revisions();
        if (host.lastChanges() != lightingOnly || world.nonSunLightingRevision() != nonSunBeforeHdriRotate ||
            after[2] != before[2] || after[3] != before[3] || after[4] != before[4] ||
            builtin_pass::lumenGlobalSunLightingChanged(hdriIrradianceBefore, world.sunIrradianceMax())) {
            return RHITestResult::fail("HDRI + Moon enabled Sun rotation must preserve reprojectable scopes");
        }

        // Non-celestial world environment changes (fog / atmosphere medium) still invalidate non-sun scopes.
        before = after;
        const uint64_t nonSunBeforeFog = world.nonSunLightingRevision();
        hdriMoon.volumetricFog.density += 0.1f;
        if (!world.setWorldEnvironment(hdriMoon) || !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not edit volumetric fog density: " + log);
        }
        host.endFrame();
        after = revisions();
        if (world.nonSunLightingRevision() == nonSunBeforeFog ||
            after[3] == before[3] || after[4] == before[4]) {
            return RHITestResult::fail("Volumetric fog edits must still invalidate non-sun lighting scopes");
        }

        before = after;
        const uint64_t nonSunBeforeMedium = world.nonSunLightingRevision();
        hdriMoon.atmosphere.mieAnisotropy = 0.5f;
        if (!world.setWorldEnvironment(hdriMoon) || !host.beginFrame(frameIndex++, 0, &manager, log)) {
            return RHITestResult::fail("Could not edit atmosphere medium: " + log);
        }
        host.endFrame();
        after = revisions();
        if (world.nonSunLightingRevision() == nonSunBeforeMedium ||
            after[3] == before[3] || after[4] == before[4]) {
            return RHITestResult::fail("Atmosphere medium edits must still invalidate non-sun lighting scopes");
        }

        before = revisions();
        manager.invalidateAll();
        world.notifySceneChanged(lightingOnly);
        if (!host.beginFrame(frameIndex++, 0, &manager, log)) { return RHITestResult::fail(log); }
        host.endFrame();
        if (manager.geometryReprojectionInvalidationRevision() == before[2]) {
            return RHITestResult::fail("A lighting publication must not mask an explicit history discontinuity in the same frame");
        }
        before = revisions();
        manager.reset();
        if (revisions()[0] == before[0] || revisions()[1] == before[1] || revisions()[2] == before[2] ||
            revisions()[3] == before[3] || revisions()[4] == before[4]) {
            return RHITestResult::fail("Reset must invalidate every history scope");
        }
        before = revisions();
        if (!manager.initialize(context.device) || revisions()[0] == before[0] ||
            revisions()[1] == before[1] || revisions()[2] == before[2] ||
            revisions()[3] == before[3] || revisions()[4] == before[4]) {
            return RHITestResult::fail("Reinitialize must invalidate every history scope");
        }
        return RHITestResult::pass();
    }
};

METALLIC_REGISTER_RHI_TEST(HistoryInvalidationScopesTest);
METALLIC_REGISTER_RHI_TEST(HistoryTexturePlannedStateTest);
METALLIC_REGISTER_RHI_TEST(HistoryTextureLifecycleTest);
METALLIC_REGISTER_RHI_TEST(HistoryVolumeLifecycleTest);
METALLIC_REGISTER_RHI_TEST(HistoryBufferLifecycleTest);
METALLIC_REGISTER_RHI_TEST(HistoryBufferViewLifecycleTest);
METALLIC_REGISTER_RHI_TEST(HistoryResourceTransitionSmokeTest);

} // namespace
} // namespace metallic::tests
