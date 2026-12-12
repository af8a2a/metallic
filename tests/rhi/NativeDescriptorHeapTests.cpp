#include "TestResourceParameters.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "RHITest.h"
#include "harness/Fixtures.h"
#include "Runtime/Render/GAPI/Vulkan/NativeDescriptorHeapSPIRV.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/SlangCompiler.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace metallic::tests {
namespace {

#define NATIVE_REQUIRE(expression) do { \
    const render::Result<> result = (expression); \
    if (!result) { return RHITestResult::fail(std::string(#expression) + ": " + toString(result) + " " + log); } \
} while (false)

bool hasOpaqueDescriptorSizes(std::span<const uint32_t> code)
{
    const render::vulkan::SpirvWalker walker(code);
    if (!walker.valid()) { return true; }
    for (const auto& instruction : walker.instructions()) {
        if (instruction.opcode == 5129u) { return true; } // OpConstantSizeOfEXT
    }
    return false;
}

class NativeDescriptorHeapTest final : public RHITest {
public:
    NativeDescriptorHeapTest()
    {
        type = RHITestType::Rendering;
        name = "native_descriptor_heap_nested_layout";
    }

    RHITestResult run(RHITestContext& context) override
    {
        std::string log;
        std::vector<uint32_t> untouched{0x12345678};
        const std::vector<uint32_t> malformed{0x07230203, 0x10600, 0, 10, 0, 0};
        if (render::vulkan::normalizeNativeDescriptorHeapSpirv(malformed, untouched, log) ||
            untouched != std::vector<uint32_t>{0x12345678}) {
            return RHITestResult::fail("malformed SPIR-V modified output or was accepted");
        }
        std::unique_ptr<render::Device> device;
        auto setup = render::createDevice({.applicationName = "Native descriptor layout regression",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (render::hasError(setup, render::Error::Unsupported)) { return RHITestResult::skip("descriptor heaps unavailable"); }
        NATIVE_REQUIRE(setup);
        if (!device->capabilities().bindlessDescriptorHeap) { return RHITestResult::skip("descriptor heaps unavailable"); }
        const char* rayCapabilities[] = {"spvRayQueryKHR"};
        render::ShaderCompileResult rejected;
        if (render::compileSlangShaderToSpirv({
            .moduleName = "NativeDescriptorHandles",
            .entryPointName = "unsafeNativeAsMain",
            .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders",
            .capabilities = {rayCapabilities, 1},
            .descriptorHeapMode = render::SlangDescriptorHeapMode::Native,
        }, {.enableDiskCache = false}, rejected.diagnostics).transform([&](auto value) { rejected = std::move(value); }) || !rejected.spirv.empty() ||
            rejected.diagnostics.find("resolveDescriptor") == std::string::npos) {
            return RHITestResult::fail("unsafe native AS lowering was not rejected: " + rejected.diagnostics);
        }
        auto& queue = *device->getQueue(render::QueueType::Graphics);
        for (auto mode : {render::SlangDescriptorHeapMode::Mapped, render::SlangDescriptorHeapMode::Native}) {
            render::ShaderCompileResult shader;
            NATIVE_REQUIRE(render::compileSlangShaderToSpirv({
                .moduleName = "NativeDescriptorHandles", .entryPointName = "nestedBufferMain",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders", .descriptorHeapMode = mode,
            }, {.enableDiskCache = false}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); }));
            if (mode == render::SlangDescriptorHeapMode::Native && hasOpaqueDescriptorSizes(shader.spirv)) {
                return RHITestResult::fail("native compiler output still has opaque descriptor-size queries");
            }
            std::vector<uint32_t> normalized;
            if (!render::vulkan::normalizeNativeDescriptorHeapSpirv(shader.spirv, normalized, log) || normalized != shader.spirv) {
                return RHITestResult::fail("normalization is not idempotent: " + log);
            }
            std::filesystem::create_directories(context.outputDirectory / name);
            std::ofstream binary(context.outputDirectory / name /
                (mode == render::SlangDescriptorHeapMode::Native ? "native.spv" : "mapped.spv"), std::ios::binary);
            binary.write(reinterpret_cast<const char*>(shader.spirv.data()), shader.spirv.size() * sizeof(uint32_t));
            render::ComputeProgram program;
            const render::ComputeResourceBindingDesc layout[] = {
                {METALLIC_RESOURCE_MEMBER(NativeDescriptorHandlesResources, records)},
                {METALLIC_RESOURCE_MEMBER(NativeDescriptorHandlesResources, output)}};
            const auto initialized = program.initialize(*device, {
                .spirv = shader.spirv,
                .bindings = {layout, 2},
                .requiresRayQuery = false,
                .resourceParameterSize = sizeof(metallic::tests::NativeDescriptorHandlesResources),
            }, log);
            if (mode == render::SlangDescriptorHeapMode::Native && render::hasError(initialized, render::Error::Unsupported)) {
                return RHITestResult::skip("mapped passed; native requires KHR untyped pointers");
            }
            NATIVE_REQUIRE(initialized);
            if (mode == render::SlangDescriptorHeapMode::Native) {
                auto wrongStrides = render::slangDescriptorHeapShaderStrides();
                wrongStrides.resource = wrongStrides.resource < std::numeric_limits<int32_t>::max()
                    ? wrongStrides.resource + 1u : wrongStrides.resource - 1u;
                render::ShaderCompileResult mismatched;
                NATIVE_REQUIRE(render::compileSlangShaderToSpirv({
                    .moduleName = "NativeDescriptorHandles", .entryPointName = "nestedBufferMain",
                    .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders", .descriptorHeapMode = mode,
                    .descriptorHeapStrides = wrongStrides,
                }, {.enableDiskCache = false}, mismatched.diagnostics).transform([&](auto value) { mismatched = std::move(value); }));
                const auto wrongModule = device->createShaderModule({
                    .spirv = mismatched.spirv, .debugName = "wrong native descriptor stride regression",
                });
                if (!render::hasError(wrongModule, render::Error::InvalidArgument)) {
                    return RHITestResult::fail("native shader compiled for the wrong stride was not rejected");
                }
            }
            std::unique_ptr<render::Buffer> records, output;
            NATIVE_REQUIRE(device->createBuffer({.size = 32u * 96u, .structureStride = 96,
                .usage = render::BufferUsageBits::Storage, .memoryLocation = render::MemoryLocation::Device}).transform([&](auto rhiValue) { records = std::move(rhiValue); }));
            NATIVE_REQUIRE(device->createBuffer({.size = 32u * 200u, .structureStride = 4,
                .usage = render::BufferUsageBits::Storage, .memoryLocation = render::MemoryLocation::HostReadback}).transform([&](auto rhiValue) { output = std::move(rhiValue); }));
            render::QueueSubmissionTracker tracker;
            NATIVE_REQUIRE(tracker.initialize(*device, queue));
            std::unique_ptr<render::CommandPool> pool;
            std::unique_ptr<render::CommandBuffer> commands;
            NATIVE_REQUIRE(device->createCommandPool(queue).transform([&](auto rhiValue) { pool = std::move(rhiValue); }));
            NATIVE_REQUIRE(pool->createCommandBuffer().transform([&](auto rhiValue) { commands = std::move(rhiValue); }));
            render::RenderFrameContext frame;
            struct Drain {
                render::RenderFrameContext& frame;
                render::CommandPool& pool;
                ~Drain()
                {
                    if (frame.completion().isSubmitted()) { (void)frame.wait(); }
                    (void)pool.reset();
                    (void)frame.reset();
                }
            } drain{frame, *pool};
            NATIVE_REQUIRE(frame.begin(0));
            NATIVE_REQUIRE(commands->begin(frame.submissionContext()));
            const render::ComputeDispatchBinding bindings[] = {{.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::NativeDescriptorHandlesResources, records), .buffer = records.get()}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::NativeDescriptorHandlesResources, output), .buffer = output.get()}};
            NATIVE_REQUIRE(program.dispatch({.commandBuffer = commands.get(), .bindings = {bindings, 2}}));
            NATIVE_REQUIRE(commands->end());
            render::CommandBuffer* submitted[] = {commands.get()};
            NATIVE_REQUIRE(tracker.submit({.commandBuffers = {submitted, 1}}, frame));
            NATIVE_REQUIRE(frame.wait(10'000'000'000ull));
            std::array<uint32_t, 1600> values{};
            const void* mapped = output->map();
            if (mapped == nullptr) { return RHITestResult::fail("nested output map failed"); }
            output->invalidate();
            std::memcpy(values.data(), mapped, sizeof(values));
            output->unmap();
            for (uint32_t thread = 0; thread < 32; ++thread) {
                const uint32_t base = ((thread + 1) % 32) * 1000;
                for (uint32_t word = 0; word < 48; ++word) {
                    const uint32_t expected = base + word % 24 + 1;
                    if (values[thread * 50 + word] != expected) {
                        return RHITestResult::fail("nested layout mismatch at thread/word " +
                            std::to_string(thread) + "/" + std::to_string(word));
                    }
                }
                if (values[thread * 50 + 48] != 32 || values[thread * 50 + 49] != 96) {
                    return RHITestResult::fail("untyped runtime array length/stride mismatch");
                }
            }
        }
        return RHITestResult::pass("mapped/native aggregate stores, raw/typed nested reads, arrays and dimensions agree; unsafe AS lowering rejected");
    }
};
METALLIC_REGISTER_RHI_TEST(NativeDescriptorHeapTest);

class FinalDescriptorIndicesTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"binding.lastSlot.heapSwitch.pushData.readback"}, bench::Layer::RHI,
            "binding", "binding", {"readback.bin"}, true);
    }

    FinalDescriptorIndicesTest()
    {
        type = RHITestType::Rendering;
        name = "final_descriptor_indices_heap_switch";
    }

    RHITestResult run(RHITestContext& context) override
    {
        std::string log;
        bench::TestDevice device;
        const auto setup = bench::createTestDevice(context, {.applicationName = "Final descriptor indices",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (render::hasError(setup, render::Error::Unsupported)) { return RHITestResult::skip("descriptor heaps unavailable"); }
        NATIVE_REQUIRE(setup);
        if (!device->capabilities().bindlessDescriptorHeap) { return RHITestResult::skip("descriptor heaps unavailable"); }
        auto& queue = *device->getQueue(render::QueueType::Graphics);
        for (auto mode : {render::SlangDescriptorHeapMode::Mapped, render::SlangDescriptorHeapMode::Native}) {
            render::ShaderCompileResult compiled;
            NATIVE_REQUIRE(render::compileSlangShaderToSpirv({
                .moduleName = "FinalDescriptorIndices", .entryPointName = "main",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders", .descriptorHeapMode = mode,
            }, compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); }));
            if (mode == render::SlangDescriptorHeapMode::Native && hasOpaqueDescriptorSizes(compiled.spirv)) {
                return RHITestResult::fail("native cached compiler output still has opaque descriptor-size queries");
            }
            std::unique_ptr<render::ShaderModule> shader;
            const auto moduleResult = device->createShaderModule({
                .spirv = compiled.spirv,
            }).transform([&](auto rhiValue) { shader = std::move(rhiValue); });
            if (mode == render::SlangDescriptorHeapMode::Native && render::hasError(moduleResult, render::Error::Unsupported)) {
                return RHITestResult::skip("mapped passed; native requires KHR untyped pointers");
            }
            NATIVE_REQUIRE(moduleResult);
            struct Push { uint32_t inputBuffer; uint32_t cookie; };
            static_assert(sizeof(Push) == 8);
            std::unique_ptr<render::ComputePipeline> pipeline;
            NATIVE_REQUIRE(device->createComputePipeline({
                .computeShader = {shader.get(), "main"},
                .usesBindlessHeap = true,
                .bindlessUserPushDataSize = sizeof(Push),
            }).transform([&](auto rhiValue) { pipeline = std::move(rhiValue); }));
            std::array<std::unique_ptr<render::BindlessHeap>, 2> heaps;
            std::array<std::unique_ptr<render::Buffer>, 2> inputs, outputs;
            std::array<render::BindlessHandle, 2> inputHandles, outputHandles;
            for (uint32_t i = 0; i < heaps.size(); ++i) {
                // Different image capacities move the buffer partition. Also skip
                // slot zero so neither a local index nor an implicit slot can pass.
                NATIVE_REQUIRE(device->createBindlessHeap({.maxSampledImages = 3u + i * 10u, .maxBuffers = 3}).transform([&](auto rhiValue) { heaps[i] = std::move(rhiValue); }));
                render::BindlessHandle unused;
                NATIVE_REQUIRE(heaps[i]->allocate(metallic::render::BindlessHandleKind::Buffer).transform([&](auto rhiValue) { unused = std::move(rhiValue); }));
                NATIVE_REQUIRE(heaps[i]->allocate(metallic::render::BindlessHandleKind::Buffer).transform([&](auto rhiValue) { inputHandles[i] = std::move(rhiValue); }));
                NATIVE_REQUIRE(heaps[i]->allocate(metallic::render::BindlessHandleKind::Buffer).transform([&](auto rhiValue) { outputHandles[i] = std::move(rhiValue); }));
                if (inputHandles[i].index == 0 || inputHandles[i].shaderIndex == inputHandles[i].index) {
                    return RHITestResult::fail("test must exercise a nonzero slot and buffer partition");
                }
                NATIVE_REQUIRE(device->createBuffer({.size = 16, .usage = render::BufferUsageBits::Storage,
                    .memoryLocation = render::MemoryLocation::HostUpload}).transform([&](auto rhiValue) { inputs[i] = std::move(rhiValue); }));
                NATIVE_REQUIRE(device->createBuffer({.size = 16, .usage = render::BufferUsageBits::Storage,
                    .memoryLocation = render::MemoryLocation::HostReadback}).transform([&](auto rhiValue) { outputs[i] = std::move(rhiValue); }));
                NATIVE_REQUIRE((*inputs[i]).slice().and_then([&](const auto& bufferSlice) { return heaps[i]->writeStorageBuffer(inputHandles[i], bufferSlice); }));
                NATIVE_REQUIRE((*outputs[i]).slice().and_then([&](const auto& bufferSlice) { return heaps[i]->writeStorageBuffer(outputHandles[i], bufferSlice); }));
                const std::array<uint32_t, 4> data{outputHandles[i].shaderIndex, 17u + i * 13u, 0, 0};
                void* mapped = inputs[i]->map();
                if (mapped == nullptr) { return RHITestResult::fail("input map failed"); }
                std::memcpy(mapped, data.data(), sizeof(data));
                inputs[i]->flush();
                inputs[i]->unmap();
            }
            if (inputHandles[0].shaderIndex == inputHandles[1].shaderIndex) {
                return RHITestResult::fail("test heaps must produce different final indices for the same local slot");
            }
            render::QueueSubmissionTracker tracker;
            NATIVE_REQUIRE(tracker.initialize(*device, queue));
            std::unique_ptr<render::CommandPool> pool;
            std::unique_ptr<render::CommandBuffer> commands;
            NATIVE_REQUIRE(device->createCommandPool(queue).transform([&](auto rhiValue) { pool = std::move(rhiValue); }));
            NATIVE_REQUIRE(pool->createCommandBuffer().transform([&](auto rhiValue) { commands = std::move(rhiValue); }));
            render::RenderFrameContext frame;
            struct Drain {
                render::RenderFrameContext& frame;
                render::CommandPool& pool;
                ~Drain()
                {
                    if (frame.completion().isSubmitted()) { (void)frame.wait(); }
                    (void)pool.reset();
                    (void)frame.reset();
                }
            } drain{frame, *pool};
            NATIVE_REQUIRE(frame.begin(0));
            NATIVE_REQUIRE(commands->begin(frame.submissionContext()));
            for (uint32_t i = 0; i < heaps.size(); ++i) {
                const Push push{inputHandles[i].shaderIndex, 0x12340000u + i};
                if (i == 0) {
                    if (auto commandResult = commands->bindBindlessHeap(*heaps[i]); !commandResult) { return RHITestResult::fail(std::string("bindBindlessHeap failed: ") + render::resultToString(commandResult)); }
                    if (auto commandResult = commands->pushBindlessData(&push, sizeof(push)); !commandResult) { return RHITestResult::fail(std::string("pushBindlessData failed: ") + render::resultToString(commandResult)); }
                    if (auto commandResult = commands->bindExecution((pipeline)->execution()); !commandResult) { return RHITestResult::fail(std::string("bindExecution failed: ") + render::resultToString(commandResult)); }
                } else {
                    // Rebinding the heap must preserve/replay the exact user payload.
                    if (auto commandResult = commands->bindExecution((pipeline)->execution(), &push, sizeof(push)); !commandResult) { return RHITestResult::fail(std::string("bindExecution failed: ") + render::resultToString(commandResult)); }
                    if (auto commandResult = commands->bindBindlessHeap(*heaps[i]); !commandResult) { return RHITestResult::fail(std::string("bindBindlessHeap failed: ") + render::resultToString(commandResult)); }
                }
                if (!render::hasError(commands->pushBindlessData(nullptr, 4), render::Error::InvalidArgument) ||
                    !render::hasError(commands->pushBindlessData(&push, 3), render::Error::InvalidArgument) ||
                    !render::hasError(commands->pushBindlessData(&push, 0xfffffffcu), render::Error::InvalidArgument) ||
                    !render::hasError(commands->bindExecution(pipeline->execution(), &push, 3), render::Error::InvalidArgument)) {
                    return RHITestResult::fail("invalid push data was accepted");
                }
                if (auto commandResult = commands->dispatch(1, 1, 1); !commandResult) { return RHITestResult::fail(std::string("dispatch failed: ") + render::resultToString(commandResult)); }
            }
            NATIVE_REQUIRE(commands->end());
            render::CommandBuffer* submitted[] = {commands.get()};
            NATIVE_REQUIRE(tracker.submit({.commandBuffers = {submitted, 1}}, frame));
            NATIVE_REQUIRE(frame.wait(10'000'000'000ull));
            for (uint32_t i = 0; i < heaps.size(); ++i) {
                std::array<uint32_t, 4> actual{};
                const void* mapped = outputs[i]->map();
                if (mapped == nullptr) { return RHITestResult::fail("output map failed"); }
                outputs[i]->invalidate();
                std::memcpy(actual.data(), mapped, sizeof(actual));
                outputs[i]->unmap();
                const std::array<uint32_t, 4> expected{17u + i * 13u, 0x12340000u + i,
                    inputHandles[i].shaderIndex, outputHandles[i].shaderIndex};
                bench::readbackEvidence(context, "readback.bin", std::span<const uint32_t>(actual));
                if (actual != expected) {
                    return RHITestResult::fail("final index or push ABI mismatch for heap " + std::to_string(i));
                }
            }
        }
        return RHITestResult::pass("mapped/native final indices work across heap layouts, nonzero slots and nested resource indices");
    }
};
METALLIC_REGISTER_RHI_TEST(FinalDescriptorIndicesTest);

class NativeDescriptorAtomicsTest final : public RHITest {
public:
    NativeDescriptorAtomicsTest()
    {
        type = RHITestType::Rendering;
        name = "native_descriptor_heap_mixed_atomics";
    }

    RHITestResult run(RHITestContext& context) override
    {
        std::string log;
        std::unique_ptr<render::Device> device;
        const auto setup = render::createDevice({.applicationName = "Native mixed atomic regression",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (render::hasError(setup, render::Error::Unsupported)) { return RHITestResult::skip("descriptor heaps unavailable"); }
        NATIVE_REQUIRE(setup);
        if (!device->capabilities().bindlessDescriptorHeap) { return RHITestResult::skip("descriptor heaps unavailable"); }
        if (!device->capabilities().shaderBufferInt64Atomics) { return RHITestResult::skip("uint64 buffer atomics unavailable"); }
        auto& queue = *device->getQueue(render::QueueType::Graphics);
        constexpr uint32_t count = 256, base = 8;
        constexpr uint64_t canary = 0xa55aa55aa55aa55aull;
        for (auto mode : {render::SlangDescriptorHeapMode::Mapped, render::SlangDescriptorHeapMode::Native}) {
            render::ShaderCompileResult compiled;
            NATIVE_REQUIRE(render::compileSlangShaderToSpirv({.moduleName = "NativeDescriptorAtomics", .entryPointName = "main",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders", .descriptorHeapMode = mode}, {.enableDiskCache = false}, compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); }));
            if (mode == render::SlangDescriptorHeapMode::Native && hasOpaqueDescriptorSizes(compiled.spirv)) {
                return RHITestResult::fail("native atomic compiler output still has opaque descriptor-size queries");
            }
            std::vector<uint32_t> normalized;
            if (!render::vulkan::normalizeNativeDescriptorHeapSpirv(compiled.spirv, normalized, log) || normalized != compiled.spirv) {
                return RHITestResult::fail("mixed atomic normalization is not idempotent: " + log);
            }
            std::filesystem::create_directories(context.outputDirectory / name);
            std::ofstream binary(context.outputDirectory / name /
                (mode == render::SlangDescriptorHeapMode::Native ? "native.spv" : "mapped.spv"), std::ios::binary);
            binary.write(reinterpret_cast<const char*>(compiled.spirv.data()), compiled.spirv.size() * sizeof(uint32_t));
            std::unique_ptr<render::ShaderModule> shader;
            const auto module = device->createShaderModule({
                .spirv = compiled.spirv,
            }).transform([&](auto rhiValue) { shader = std::move(rhiValue); });
            if (mode == render::SlangDescriptorHeapMode::Native && render::hasError(module, render::Error::Unsupported)) {
                return RHITestResult::skip("mapped passed; native requires KHR untyped pointers");
            }
            NATIVE_REQUIRE(module);
            struct Push { uint32_t atomics, counters, records, count, base; };
            static_assert(sizeof(Push) == 20);
            std::unique_ptr<render::ComputePipeline> pipeline;
            NATIVE_REQUIRE(device->createComputePipeline({
                .computeShader = {shader.get(), "main"},
                .usesBindlessHeap = true,
                .bindlessUserPushDataSize = sizeof(Push),
            }).transform([&](auto rhiValue) { pipeline = std::move(rhiValue); }));
            std::unique_ptr<render::BindlessHeap> heap;
            NATIVE_REQUIRE(device->createBindlessHeap({.maxSampledImages = 7, .maxBuffers = 8}).transform([&](auto rhiValue) { heap = std::move(rhiValue); }));
            render::BindlessHandle unused;
            NATIVE_REQUIRE(heap->allocate(metallic::render::BindlessHandleKind::Buffer).transform([&](auto rhiValue) { unused = std::move(rhiValue); }));
            std::array<render::BindlessHandle, 3> handles;
            std::array<std::unique_ptr<render::Buffer>, 3> buffers;
            const std::array<uint64_t, 3> sizes{1024 * 8, 16, count * 96};
            const std::array<uint32_t, 3> strides{8, 4, 96};
            for (uint32_t i = 0; i < buffers.size(); ++i) {
                NATIVE_REQUIRE(heap->allocate(metallic::render::BindlessHandleKind::Buffer).transform([&](auto rhiValue) { handles[i] = std::move(rhiValue); }));
                NATIVE_REQUIRE(device->createBuffer({.size = sizes[i], .structureStride = strides[i],
                    .usage = render::BufferUsageBits::Storage,
                    .memoryLocation = i == 2 ? render::MemoryLocation::HostUpload : render::MemoryLocation::HostReadback}).transform([&](auto rhiValue) { buffers[i] = std::move(rhiValue); }));
                NATIVE_REQUIRE((*buffers[i]).slice().and_then([&](const auto& bufferSlice) { return heap->writeStorageBuffer(handles[i], bufferSlice); }));
                if (handles[i].index == 0 || handles[i].index == handles[i].shaderIndex) {
                    return RHITestResult::fail("atomic test requires nonzero final descriptor indices");
                }
            }
            std::array<uint64_t, 1024> values;
            values.fill(canary);
            values[base] = values[base + 1] = values[base + 3] = 0;
            values[base + 2] = UINT64_MAX;
            std::array<uint32_t, 4> counters{};
            std::vector<uint32_t> records(count * 24);
            for (uint32_t i = 0; i < records.size(); ++i) { records[i] = (i / 24) * 1000 + i % 24 + 1; }
            const std::array<const void*, 3> initial{values.data(), counters.data(), records.data()};
            for (uint32_t i = 0; i < buffers.size(); ++i) {
                void* mapped = buffers[i]->map();
                if (!mapped) { return RHITestResult::fail("atomic input map failed"); }
                std::memcpy(mapped, initial[i], sizes[i]);
                buffers[i]->flush();
                buffers[i]->unmap();
            }
            render::QueueSubmissionTracker tracker;
            NATIVE_REQUIRE(tracker.initialize(*device, queue));
            std::unique_ptr<render::CommandPool> pool;
            std::unique_ptr<render::CommandBuffer> commands;
            NATIVE_REQUIRE(device->createCommandPool(queue).transform([&](auto rhiValue) { pool = std::move(rhiValue); }));
            NATIVE_REQUIRE(pool->createCommandBuffer().transform([&](auto rhiValue) { commands = std::move(rhiValue); }));
            render::RenderFrameContext frame;
            struct Drain {
                render::RenderFrameContext& frame;
                render::CommandPool& pool;
                ~Drain()
                {
                    if (frame.completion().isSubmitted()) { (void)frame.wait(); }
                    (void)pool.reset();
                    (void)frame.reset();
                }
            } drain{frame, *pool};
            NATIVE_REQUIRE(frame.begin(0));
            NATIVE_REQUIRE(commands->begin(frame.submissionContext()));
            const render::BufferBarrierDesc barriers[] = {
                {
                    .buffer = buffers[0].get(),
                    .before = {},
                    .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                },
                {
                    .buffer = buffers[1].get(),
                    .before = {},
                    .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                },
                {.buffer = buffers[2].get(), .before = {}, .after = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead}}};
            if (auto commandResult = commands->synchronize({.buffers = {barriers, 3}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
            const Push push{handles[0].shaderIndex, handles[1].shaderIndex, handles[2].shaderIndex, count, base};
            if (auto commandResult = commands->bindBindlessHeap(*heap); !commandResult) { return RHITestResult::fail(std::string("bindBindlessHeap failed: ") + render::resultToString(commandResult)); }
            if (auto commandResult = commands->bindExecution((pipeline)->execution(), &push, sizeof(push)); !commandResult) { return RHITestResult::fail(std::string("bindExecution failed: ") + render::resultToString(commandResult)); }
            if (auto commandResult = commands->dispatch(count / 64, 1, 1); !commandResult) { return RHITestResult::fail(std::string("dispatch failed: ") + render::resultToString(commandResult)); }
            NATIVE_REQUIRE(commands->end());
            render::CommandBuffer* submitted[] = {commands.get()};
            NATIVE_REQUIRE(tracker.submit({.commandBuffers = {submitted, 1}}, frame));
            NATIVE_REQUIRE(frame.wait(10'000'000'000ull));
            const std::array<void*, 2> destination{values.data(), counters.data()};
            for (uint32_t i = 0; i < destination.size(); ++i) {
                const void* mapped = buffers[i]->map();
                if (!mapped) { return RHITestResult::fail("atomic output map failed"); }
                buffers[i]->invalidate();
                std::memcpy(destination[i], mapped, sizes[i]);
                buffers[i]->unmap();
            }
            if (counters != std::array<uint32_t, 4>{count, 0, 0, 0} ||
                values[base] != uint64_t(count) * 0x100000001ull ||
                values[base + 1] != ((uint64_t(count) << 32) | 0xf00dull) ||
                values[base + 2] != 0x10000f00dull || values[base + 3] != 0xfeed00000000beefull) {
                return RHITestResult::fail("mixed atomic totals, uint64 dimensions or CPU-authored nested layout mismatch");
            }
            auto first = values.begin() + base + 8;
            std::sort(first, first + count);
            std::sort(first + count, first + 2 * count);
            for (uint32_t i = 0; i < count; ++i) {
                if (first[i] != uint64_t(i) * 0x100000001ull || first[count + i] != i) {
                    return RHITestResult::fail("atomic return values are not a complete unique sequence");
                }
            }
            uint32_t compareExchangeWinners = 0;
            for (uint32_t i = 0; i < count; ++i) {
                const uint64_t previous = first[2 * count + i];
                compareExchangeWinners += previous == 0;
                if (previous != 0 && previous != 0xfeed00000000beefull) {
                    return RHITestResult::fail("compare-exchange returned a torn or unexpected value");
                }
            }
            if (compareExchangeWinners != 1) { return RHITestResult::fail("compare-exchange must have exactly one winner"); }
            for (uint32_t i = 0; i < values.size(); ++i) {
                if ((i < base || (i >= base + 4 && i < base + 8) || i >= base + 8 + 3 * count) && values[i] != canary) {
                    return RHITestResult::fail("atomic buffer guard overwritten at " + std::to_string(i));
                }
            }
        }
        return RHITestResult::pass("mapped/native uint32 + uint64 Add/Min/Max/CAS, return values, guards, dimensions and CPU-authored nested reads agree");
    }
};
METALLIC_REGISTER_RHI_TEST(NativeDescriptorAtomicsTest);

class MeshImageReadbackTest final : public RHITest {
    struct Image {
        uint32_t width, height;
        std::vector<uint32_t> pixels;
        std::unique_ptr<render::Texture> texture;
        std::unique_ptr<render::TextureView> view;

        float expectedHeight(uint32_t index) const
        {
            const auto red = [&](uint32_t i) { return float(pixels[i] & 255u) / 255.0f; };
            // At UV zero the repeat seam is halfway between all four corners.
            float h = index ? red(index) : 0.25f * (red(0) + red(width - 1) +
                red(width * (height - 1)) + red(width * height - 1));
            return (h - 0.5f) * 0.4f;
        }
    };
    struct Pixel { uint32_t width, height, rgba; float displacement; };
    struct Push { uint32_t table, output, sizes[2], base, selection; };
    static_assert(sizeof(Pixel) == 16 && sizeof(Push) == 24);

    static bool hasImageReads(std::span<const uint32_t> words, bool native)
    {
        // Catch a mode override or optimized-away probe even when the two
        // resulting binaries would both agree on all pixel values.
        enum : uint32_t {
            Capability = 17, Decorate = 71, ImageFetch = 95, ImageQuerySizeLod = 103,
            BuiltIn = 11, ResourceHeapEXT = 5123, DescriptorHeapEXT = 5128,
        };
        const render::vulkan::SpirvWalker walker(words);
        if (!walker.valid()) { return false; }
        bool heap = false, resource = false, fetch = false, query = false;
        for (const auto& op : walker.instructions()) {
            if (op.opcode == Capability && op.wordCount == 2) {
                heap |= words[op.offset + 1] == DescriptorHeapEXT;
            }
            if (op.opcode == Decorate && op.wordCount == 4 && words[op.offset + 2] == BuiltIn) {
                resource |= words[op.offset + 3] == ResourceHeapEXT;
            }
            fetch |= op.opcode == ImageFetch;
            query |= op.opcode == ImageQuerySizeLod;
        }
        return fetch && query && heap == native && resource == native;
    }

    static RHITestResult upload(render::Device& device, Image& image)
    {
        using namespace render;
        std::string log;
        for (uint32_t y = 0; y < image.height; ++y) {
            for (uint32_t x = 0; x < image.width; ++x) {
                const uint32_t red = (17 * x + 31 * y + image.width) & 255u;
                image.pixels.push_back(red | (x << 8) | (y << 16) | ((255u - red) << 24));
            }
        }
        const auto bytes = image.pixels.size() * sizeof(uint32_t);
        std::unique_ptr<Buffer> staging;
        NATIVE_REQUIRE(device.createBuffer({.size = bytes, .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload}).transform([&](auto value) { staging = std::move(value); }));
        void* data = staging->map();
        if (!data) { return RHITestResult::fail("Height image upload map failed"); }
        std::memcpy(data, image.pixels.data(), bytes);
        staging->flush();
        staging->unmap();
        NATIVE_REQUIRE(device.createTexture({.usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination,
            .format = Format::RGBA8Unorm, .width = image.width, .height = image.height})
            .transform([&](auto value) { image.texture = std::move(value); }));
        NATIVE_REQUIRE(device.createTextureView(*image.texture, {.format = Format::RGBA8Unorm})
            .transform([&](auto value) { image.view = std::move(value); }));

        bench::GPUCommands transfer(*device.getQueue(QueueType::Graphics));
        NATIVE_REQUIRE(transfer.initialize(device));
        const TextureBarrierDesc destination{.texture = image.texture.get(),
            .newLayout = TextureLayout::TransferDestination,
            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
        NATIVE_REQUIRE(transfer.commands->synchronize({.textures = {&destination, 1}}));
        NATIVE_REQUIRE(staging->slice().and_then([&](const auto& slice) {
            return transfer.commands->copyBufferToTexture({.texture = image.texture.get(), .buffer = slice,
                .width = image.width, .height = image.height});
        }));
        const TextureBarrierDesc sampled{.texture = image.texture.get(),
            .oldLayout = TextureLayout::TransferDestination, .newLayout = TextureLayout::ShaderRead,
            .before = destination.after,
            .after = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization, AccessBits::ShaderRead}};
        NATIVE_REQUIRE(transfer.commands->synchronize({.textures = {&sampled, 1}}));
        NATIVE_REQUIRE(transfer.submitAndWait());
        return RHITestResult::pass();
    }

    static RHITestResult checkLayout(render::Device& device, render::ComputePipeline& compute,
        render::GraphicsPipeline& mesh, const std::array<Image, 2>& images, uint32_t capacity, uint32_t swap,
        const std::filesystem::path& output, std::ofstream& report, uint32_t& tableIndex)
    {
        using namespace render;
        std::string log;
        std::unique_ptr<BindlessHeap> heap;
        NATIVE_REQUIRE(device.createBindlessHeap({.maxSampledImages = capacity, .maxBuffers = 2})
            .transform([&](auto value) { heap = std::move(value); }));
        // Exercise the production table lookup and final shader indices. Both
        // sizes visit both slots independently of the buffer partition.
        std::array<uint32_t, 16 + 2 * 16> table{};
        table[1] = 2;
        Push push{};
        uint32_t count = 0;
        for (uint32_t slot = 0; slot < 2; ++slot) {
            const auto& image = images[slot ^ swap];
            BindlessHandle handle;
            NATIVE_REQUIRE(heap->allocate(BindlessHandleKind::SampledImage).transform([&](auto value) { handle = value; }));
            if (handle.shaderIndex != slot) { return RHITestResult::fail("Expected image shader indices 0 and 1"); }
            NATIVE_REQUIRE(heap->writeSampledImage(handle, *image.view));
            auto* record = table.data() + 16 + 16 * slot;
            record[0] = handle.shaderIndex;
            record[1] = std::bit_cast<uint32_t>(0.4f);
            record[2] = std::bit_cast<uint32_t>(0.5f);
            record[3] = 1;
            record[4] = record[9] = std::bit_cast<uint32_t>(1.0f);
            push.sizes[slot] = image.width | (image.height << 16);
            count += image.width * image.height;
        }
        // Four disjoint spans per heap: each stage reads both slots first
        // uniformly, then with alternating descriptor indices in one wave.
        std::vector<Pixel> pixels(4 * count);
        const auto bytes = pixels.size() * sizeof(Pixel);
        std::unique_ptr<Buffer> input, readback;
        NATIVE_REQUIRE(device.createBuffer({.size = sizeof(table), .structureStride = 4,
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload})
            .transform([&](auto value) { input = std::move(value); }));
        NATIVE_REQUIRE(device.createBuffer({.size = bytes, .structureStride = sizeof(Pixel),
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostReadback})
            .transform([&](auto value) { readback = std::move(value); }));
        void* data = input->map();
        if (!data) { return RHITestResult::fail("Height material table map failed"); }
        std::memcpy(data, table.data(), sizeof(table));
        input->flush();
        input->unmap();
        data = readback->map();
        if (!data) { return RHITestResult::fail("Height readback initialization failed"); }
        std::memset(data, 0xcd, bytes);
        readback->flush();
        readback->unmap();
        auto bindBuffer = [&](Buffer& buffer, uint32_t& index) -> Result<> {
            auto handle = heap->allocate(BindlessHandleKind::Buffer);
            if (!handle) { return std::unexpected(handle.error()); }
            index = handle->shaderIndex;
            return buffer.slice().and_then([&](const auto& slice) { return heap->writeStorageBuffer(*handle, slice); });
        };
        NATIVE_REQUIRE(bindBuffer(*input, push.table));
        NATIVE_REQUIRE(bindBuffer(*readback, push.output));

        tableIndex = push.table;

        // The RHI requires a render target. No primitives are emitted, so all
        // observed values come directly from mesh-stage storage writes.
        std::unique_ptr<Texture> target;
        std::unique_ptr<TextureView> targetView;
        NATIVE_REQUIRE(device.createTexture({.usage = TextureUsageBits::ColorAttachment, .format = Format::R32Uint})
            .transform([&](auto value) { target = std::move(value); }));
        NATIVE_REQUIRE(device.createTextureView(*target, {.format = Format::R32Uint})
            .transform([&](auto value) { targetView = std::move(value); }));
        bench::GPUCommands recording(*device.getQueue(QueueType::Graphics));
        NATIVE_REQUIRE(recording.initialize(device));
        auto& commands = *recording.commands;
        NATIVE_REQUIRE(commands.bindBindlessHeap(*heap));
        for (uint32_t stage = 0; stage < 2; ++stage) {
            if (stage) {
                const TextureBarrierDesc colorWrite{.texture = target.get(), .newLayout = TextureLayout::ColorAttachment,
                    .after = {PipelineStageBits::ColorAttachment, AccessBits::ColorWrite}};
                NATIVE_REQUIRE(commands.synchronize({.textures = {&colorWrite, 1}}));
                const RenderingAttachmentDesc color{.view = targetView.get(), .loadOp = LoadOp::Clear};
                NATIVE_REQUIRE(commands.beginRendering({.renderArea = {.width = 1, .height = 1}, .colorAttachments = {&color, 1}}));
                NATIVE_REQUIRE(commands.setViewport({.width = 1.f, .height = 1.f, .maxDepth = 1.f}));
                commands.setScissor({.width = 1, .height = 1});
                NATIVE_REQUIRE(commands.bindExecution(mesh.execution()));
            } else {
                NATIVE_REQUIRE(commands.bindExecution(compute.execution()));
            }
            for (uint32_t selection = 0; selection < 3; ++selection) {
                const bool mixed = selection == 2;
                const auto& image = images[(selection & 1u) ^ swap];
                const auto lanes = mixed ? 2 * std::max(images[0].pixels.size(), images[1].pixels.size()) : image.pixels.size();
                const auto groups = static_cast<uint32_t>((lanes + 63) / 64);
                push.selection = selection;
                push.base = count * (stage * 2 + uint32_t(mixed));
                NATIVE_REQUIRE(commands.pushBindlessData(&push, sizeof(push)));
                NATIVE_REQUIRE(stage ? commands.drawMeshTasks(groups) : commands.dispatch(groups, 1, 1));
            }
            if (stage) { commands.endRendering(); }
        }
        const BufferBarrierDesc hostRead{.buffer = readback.get(),
            .before = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::Host, AccessBits::HostRead}};
        NATIVE_REQUIRE(commands.synchronize({.buffers = {&hostRead, 1}}));
        NATIVE_REQUIRE(recording.submitAndWait());
        data = readback->map();
        if (!data) { return RHITestResult::fail("Height readback map failed"); }
        readback->invalidate();
        std::memcpy(pixels.data(), data, bytes);
        readback->unmap();
        std::ofstream binary(output, std::ios::binary);
        binary.write(reinterpret_cast<const char*>(pixels.data()), bytes);
        binary.close();
        if (!binary) { return RHITestResult::fail("Cannot write " + output.string()); }

        for (uint32_t span = 0; span < 4; ++span) {
            const auto stage = span < 2 ? "compute" : "mesh";
            uint32_t offset = span * count;
            for (uint32_t slot = 0; slot < 2; ++slot) {
                const auto& image = images[slot ^ swap];
                float maxError = 0.0f;
                for (uint32_t i = 0; i < image.pixels.size(); ++i) {
                    const auto& actual = pixels[offset++];
                    const float error = std::abs(actual.displacement - image.expectedHeight(i));
                    if (actual.width != image.width || actual.height != image.height || actual.rgba != image.pixels[i] ||
                        !std::isfinite(error) || error > 1e-5f) {
                        return RHITestResult::fail(output.filename().string() + " " + stage + " mixed=" +
                            std::to_string(span % 2) + " slot=" + std::to_string(slot) + " texel=" + std::to_string(i) +
                            " expected " + std::to_string(image.width) + "x" + std::to_string(image.height) +
                            " rgba=" + std::to_string(image.pixels[i]) + " got " + std::to_string(actual.width) +
                            "x" + std::to_string(actual.height) + " rgba=" + std::to_string(actual.rgba) +
                            " height error=" + std::to_string(error));
                    }
                    maxError = std::max(maxError, error);
                }
                report << output.filename().string() << ',' << stage << ',' << span % 2 << ',' << capacity << ','
                       << push.table << ',' << push.output << ',' << slot << ',' << image.width << ',' << image.height
                       << ',' << image.pixels.size() << ',' << maxError << '\n';
            }
        }
        return RHITestResult::pass();
    }

public:
    MeshImageReadbackTest() { type = RHITestType::Rendering; name = "mesh_image_descriptor_readback"; }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        std::string log;
        bench::TestDevice device;
        auto setup = bench::createTestDevice(context, {.applicationName = "Mesh image descriptor readback",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true, .enableMeshShader = true})
            .transform([&](auto value) { device = std::move(value); });
        if (hasError(setup, Error::Unsupported)) { return RHITestResult::skip("Requires mesh shaders and descriptor heaps"); }
        NATIVE_REQUIRE(setup);
        if (!device->capabilities().meshShader || !device->capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires mesh shaders and descriptor heaps");
        }

        const auto root = context.outputDirectory / name;
        std::error_code error;
        std::filesystem::create_directories(root, error);
        if (error) { return RHITestResult::fail(error.message()); }
        std::ofstream report(root / "readback.csv");
        if (!report) { return RHITestResult::fail("Cannot create image readback report"); }
        report << "file,stage,mixed,image_capacity,table_descriptor,output_descriptor,image_descriptor,width,height,texels,max_height_error\n";
        std::array<Image, 2> images{{{65, 65}, {17, 9}}};
        for (auto& image : images) {
            const auto result = upload(*device, image);
            if (!result.passed) { return result; }
        }
        for (const auto mode : {SlangDescriptorHeapMode::Mapped, SlangDescriptorHeapMode::Native}) {
            const std::string label = mode == SlangDescriptorHeapMode::Mapped ? "mapped" : "native";
            std::array<std::unique_ptr<ShaderModule>, 3> shaders;
            constexpr const char* entries[]{"probeCompute", "probeMesh", "probeFragment"};
            constexpr const char* capabilities[]{"spvMeshShadingEXT"};
            constexpr SlangMacroDefine defines[]{{"GPU_DRIVEN_AMPLIFICATION_WAVE_OPS", "0"}};
            for (size_t i = 0; i < shaders.size(); ++i) {
                ShaderCompileResult compiled;
                NATIVE_REQUIRE(compileSlangShaderToSpirv({.moduleName = "MeshImageReadback", .entryPointName = entries[i],
                    .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders", .capabilities = capabilities,
                    .macroDefines = defines, .descriptorHeapMode = mode},
                    {.enableDiskCache = false}, log).transform([&](auto value) { compiled = std::move(value); }));
                const bool native = mode == SlangDescriptorHeapMode::Native;
                if (i < 2 && !hasImageReads(compiled.spirv, native)) {
                    return RHITestResult::fail("Missing image reads or unexpected descriptor mode in " + label + "-" + entries[i]);
                }
                if (native && hasOpaqueDescriptorSizes(compiled.spirv)) {
                    return RHITestResult::fail("Unresolved descriptor sizes in " + std::string(entries[i]));
                }
                const auto path = root / (label + "-" + entries[i] + ".spv");
                std::ofstream binary(path, std::ios::binary);
                binary.write(reinterpret_cast<const char*>(compiled.spirv.data()), compiled.spirv.size() * sizeof(uint32_t));
                binary.close();
                if (!binary) { return RHITestResult::fail("Cannot write " + path.string()); }
                auto module = device->createShaderModule({.spirv = compiled.spirv});
                if (hasError(module, Error::Unsupported)) { return RHITestResult::skip("Unsupported descriptor shader module: " + label); }
                if (!module) { return RHITestResult::fail(resultToString(module)); }
                shaders[i] = std::move(*module);
            }
            std::unique_ptr<ComputePipeline> compute;
            std::unique_ptr<GraphicsPipeline> mesh;
            NATIVE_REQUIRE(device->createComputePipeline({.computeShader = {shaders[0].get()}, .usesBindlessHeap = true,
                .bindlessUserPushDataSize = sizeof(Push)}).transform([&](auto value) { compute = std::move(value); }));
            NATIVE_REQUIRE(device->createGraphicsPipeline({.meshShader = {shaders[1].get()},
                .fragmentShader = {shaders[2].get()}, .colorFormats = {Format::R32Uint},
                .colorAttachmentCount = 1, .usesBindlessHeap = true})
                .transform([&](auto value) { mesh = std::move(value); }));
            for (uint32_t swap : {0u, 1u}) {
                uint32_t firstTable = 0;
                for (uint32_t capacity : {2u, 13u}) {
                    const auto output = root / (label + "-" + std::to_string(capacity) + "-" + std::to_string(swap) + ".bin");
                    uint32_t tableIndex = 0;
                    const auto result = checkLayout(*device, *compute, *mesh, images, capacity, swap, output, report, tableIndex);
                    if (!result.passed) { return result; }
                    if (capacity == 2) { firstTable = tableIndex; }
                    else if (firstTable == tableIndex) { return RHITestResult::fail("Buffer partition did not move"); }
                }
            }
        }
        report.close();
        if (!report) { return RHITestResult::fail("Cannot write image readback report"); }
        return RHITestResult::pass("Mapped/native mesh and compute agree with CPU dimensions, RGBA8 and tessellation displacements");
    }
};
METALLIC_REGISTER_RHI_TEST(MeshImageReadbackTest);

#undef NATIVE_REQUIRE
} // namespace
} // namespace metallic::tests
