#include "TestResourceParameters.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "RHITest.h"
#include "harness/Fixtures.h"
#include "Runtime/Render/MaterialBinning.h"
#include "Runtime/Render/Subsystem/GPUScene.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Material/MaterialExecutable.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <bit>
#include <cmath>
#include <fstream>

namespace metallic::tests {
namespace {

constexpr uint32_t kBinCount = render::kMaterialClassCount;
constexpr uint32_t kProbeHeader = kBinCount * 5 + 2;
constexpr uint64_t kProbeABI = 0x4d42505200000003ull;
struct MaterialProbeParams {
    render::GPUBufferSpan bins, tiles, arguments, output;
    uint32_t width, height, binCount, bin;
};
static_assert(sizeof(MaterialProbeParams) == 64);

class MaterialBinningProbePass final : public render::UnsafePass {
public:
    explicit MaterialBinningProbePass(bool fixture, bool typed = false, uint32_t materialCount = 257,
        bool validVisibility = false)
        : fixture_(fixture), typed_(typed), materialCount_(materialCount), validVisibility_(validVisibility) {}

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext& context) const override
    {
        render::RenderPassReflection reflection;
        if (fixture_) {
            reflection.addTextureOutput("visibility").storageReadWrite().format = render::Format::R32Uint;
            reflection.addBufferOutput("records").buffer((materialCount_ + 3) * 4, 4).storageReadWrite();
            reflection.addBufferOutput("groups").buffer((materialCount_ + 3) * 112, 112).storageReadWrite();
            reflection.addBufferOutput("instances").buffer((materialCount_ + 3) * 160, 160).storageReadWrite();
            reflection.addBufferOutput("materials").buffer(materialCount_ * sizeof(render::GPUSceneGPUMaterialRecord), sizeof(render::GPUSceneGPUMaterialRecord)).storageReadWrite();
            reflection.addBufferOutput("shadingMaterials").buffer(materialCount_ * sizeof(render::SceneMaterialData), sizeof(render::SceneMaterialData)).storageReadWrite();
        } else {
            reflection.addTextureInput("visibility").sampledRead();
            for (const char* name : {"records", "groups", "instances", "materials", "shadingMaterials"}) {
                reflection.addBufferInput(name).shaderRead();
            }
            reflection.addBufferOutput("data").buffer(
                (uint64_t(context.width) * context.height * 3 + kProbeHeader) * 4, 4).storageReadWrite();
        }
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        device_ = context.device;
        if (typed_) {
            const char* entries[] = {"materialReadbackResetMain", "materialIndirectProbeMain", "materialIndirectProbeMain"};
            for (uint32_t i = 0; i < kernels_.size(); ++i) {
                const render::SlangMacroDefine defines[] = {{"PROBE_TYPED", "1"}, {"PROBE_ALTERNATE", "1"}};
                render::ShaderCompileResult shader;
                auto result = render::compileSlangShaderToSpirv({
                    .moduleName = "MaterialBinningProbe",
                    .entryPointName = entries[i],
                    .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders",
                    .macroDefines = {defines, i == 2 ? 2u : 1u},
                }, shader.diagnostics).transform([&](auto value) { shader = std::move(value); });
                if (!result) { log = shader.diagnostics; return result; }
                result = kernels_[i].initialize(*device_, {.spirv = shader.spirv,
                    .parameters = render::parameterAbi<MaterialProbeParams>(kProbeABI)}, log);
                if (!result) { return result; }
            }
            return {};
        }
        const render::ComputeResourceBindingDesc layout[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, visibility), .kind = render::ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, records)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, instances)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, materials)},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, shadingMaterials)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, groups)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, bins)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, tiles)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, arguments)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, output)}};
        const char* entries[] = {fixture_ ? "materialFixtureMain" : "materialReadbackResetMain",
            "materialIndirectProbeMain", "materialIndirectProbeMain"};
        for (uint32_t i = 0; i < (fixture_ ? 1u : 3u); ++i) {
            const std::string materialCount = std::to_string(materialCount_);
            const render::SlangMacroDefine alternate[] = {{"PROBE_MATERIAL_COUNT", materialCount.c_str()},
                {"PROBE_VALID_VISIBILITY", validVisibility_ ? "1" : "0"}, {"PROBE_ALTERNATE", "1"}};
            render::ShaderCompileResult shader;
            auto result = render::compileSlangShaderToSpirv({
                .moduleName = "MaterialBinningProbe",
                .entryPointName = entries[i],
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders",
                .macroDefines = {alternate, i == 2 ? 3u : 2u},
            }, shader.diagnostics).transform([&](auto value) { shader = std::move(value); });
            if (!result) { log = shader.diagnostics; return result; }
            result = programs_[i].initialize(*device_, {
                .spirv = shader.spirv,
                .pushConstantSize = 16,
                .bindings = {fixture_ ? layout : layout + 6, fixture_ ? 6u : 4u},
                .requiresRayQuery = false,
                .resourceParameterSize = sizeof(metallic::tests::MaterialBinningProbeResources),
            }, log);
            if (!result) { return result; }
            if (!fixture_ && i == 0) {
                // Constant layout, rather than obsolete table counts, defines ABI compatibility.
                result = incompatibleProgram_.initialize(*device_, {
                    .spirv = shader.spirv, .pushConstantSize = 20,
                    .bindings = {layout + 6, 4}, .requiresRayQuery = false,
                    .resourceParameterSize = sizeof(metallic::tests::MaterialBinningProbeResources),
                }, log);
                if (!result) { return result; }
            }
        }
        return {};
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        auto& commands = context.commandBuffer();
        uint32_t push[] = {context.width(), context.height(), kBinCount, static_cast<uint32_t>(context.frameIndex() % 4)};
        const uint32_t pixels = push[0] * push[1];
        const uint32_t fixtureGroups = (std::max(pixels, materialCount_ + 3) + 63) / 64;
        const uint32_t readbackGroups = (std::max(pixels, kBinCount) + 63) / 64;
        if (fixture_) {
            const render::ComputeDispatchBinding bindings[] = {
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, visibility), .textureView = context.outputTexture("visibility").view()},
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, records), .buffer = context.outputBuffer("records").buffer()},
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, instances), .buffer = context.outputBuffer("instances").buffer()},
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, materials), .buffer = context.outputBuffer("materials").buffer()},
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, shadingMaterials), .buffer = context.outputBuffer("shadingMaterials").buffer()},
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, groups), .buffer = context.outputBuffer("groups").buffer()}};
            return programs_[0].dispatch({
                .commandBuffer = &commands,
                .bindings = {bindings, 6},
                .pushData = push,
                .pushDataSize = sizeof(push),
                .groupCountX = std::min(fixtureGroups, 65535u),
                .groupCountY = (fixtureGroups + 65534) / 65535,
            });
        }
        render::MaterialBinningResult bins;
        std::string log;
        auto* shadingMaterials = context.inputBuffer("shadingMaterials").buffer();
        auto result = binning_.record(*device_, commands, {
            .visibility = context.inputTexture("visibility").view(),
            .streamRecords = context.inputBuffer("records").buffer(), .streamGroups = context.inputBuffer("groups").buffer(),
            .instances = context.inputBuffer("instances").buffer(),
            .materials = context.inputBuffer("materials").buffer(),
            .shadingMaterials = shadingMaterials,
            .shadingMaterialCount = uint32_t(shadingMaterials->desc().size / sizeof(render::SceneMaterialData)),
            .width = push[0], .height = push[1]}, log).transform([&](auto value) { bins = std::move(value); });
        if (!result) { return result; }
        if (typed_) { return executeTyped(context, bins, push, readbackGroups); }
        // Invalid inputs must fail before recording vkCmdDispatchIndirect2KHR.
        for (uint64_t offset : {uint64_t(1), bins.arguments->desc().size - 4, UINT64_MAX}) {
            if (!render::hasError((*bins.arguments).slice({offset, 12}).and_then([&](const auto& bufferSlice) { return commands.dispatchIndirect(bufferSlice); }), render::Error::InvalidArgument)) {
                return render::makeError(render::Error::Failure);
            }
        }
        if (!render::hasError((*bins.bins).slice({0, 12}).and_then([&](const auto& bufferSlice) { return commands.dispatchIndirect(bufferSlice); }), render::Error::InvalidArgument)) {
            return render::makeError(render::Error::Failure);
        }
        // Read argument bytes as shader data, then restore their indirect state.
        render::BufferBarrierDesc argumentBarrier{
            .buffer = bins.arguments,
            .before = {render::PipelineStageBits::DrawIndirect, render::AccessBits::IndirectRead},
            .after = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead},
        };
        if (auto commandResult = commands.synchronize({.buffers = {&argumentBarrier, 1}}); !commandResult) { return commandResult; }
        const render::ComputeDispatchBinding bindings[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, bins), .buffer = bins.bins}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, tiles), .buffer = bins.tiles},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, arguments), .buffer = bins.arguments}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, output), .buffer = context.outputBuffer("data").buffer()}};
        render::ComputeDispatchDesc dispatch{
            .commandBuffer = &commands,
            .bindings = {bindings, 4},
            .pushData = push,
            .pushDataSize = sizeof(push),
            .groupCountX = std::min(readbackGroups, 65535u),
            .groupCountY = (readbackGroups + 65534) / 65535,
        };
        result = programs_[0].dispatch(dispatch);
        if (!result) { return result; }
        std::swap(argumentBarrier.before, argumentBarrier.after);
        if (auto commandResult = commands.synchronize({.buffers = {&argumentBarrier, 1}}); !commandResult) { return commandResult; }
        render::BufferBarrierDesc outputBarrier{
            .buffer = context.outputBuffer("data").buffer(),
            .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
            .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
        };
        dispatch.indirectArguments = bins.arguments;
        // Reject an incompatible permutation before descriptor writes or GPU work.
        const render::TestComputeIndirectDispatch incompatible[] = {{.pushData = push, .program = &incompatibleProgram_}};
        if (!render::hasError(programs_[1].dispatchIndirectBatch(dispatch, incompatible), render::Error::InvalidArgument)) {
            return render::makeError(render::Error::Failure);
        }
        if ((context.frameIndex() & 1u) != 0) {
            std::vector<std::array<uint32_t, 4>> pushes(bins.binCount);
            std::vector<render::TestComputeIndirectDispatch> items(bins.binCount);
            for (uint32_t bin = 0; bin < bins.binCount; ++bin) {
                pushes[bin] = {push[0], push[1], push[2], bin};
                items[bin] = {.pushData = pushes[bin].data(), .argumentOffset = uint64_t(bin) * 12,
                    .program = (bin & 1u) != 0 ? &programs_[2] : nullptr};
            }
            if (auto commandResult = commands.synchronize({.buffers = {&outputBarrier, 1}}); !commandResult) { return commandResult; }
            return programs_[1].dispatchIndirectBatch(dispatch, items, {.buffers = {&outputBarrier, 1}});
        }
        for (uint32_t bin = 0; bin < bins.binCount; ++bin) {
            if (auto commandResult = commands.synchronize({.buffers = {&outputBarrier, 1}}); !commandResult) { return commandResult; }
            push[3] = bin;
            dispatch.indirectOffset = uint64_t(bin) * 12;
            result = programs_[1].dispatch(dispatch);
            if (!result) { return result; }
        }
        return {};
    }

private:
    render::Result<> executeTyped(render::RenderGraphExecutionContext& context,
        const render::MaterialBinningResult& bins, const uint32_t* push, uint32_t groups)
    {
        auto& commands = context.commandBuffer();
        std::shared_ptr<render::ResourceRegistry> registry;
        auto result = metallic::render::ResourceRegistry::forDevice(*device_).transform([&](auto rhiValue) { registry = std::move(rhiValue); });
        if (!result) { return result; }
        const auto before = registry->stats();
        render::ParameterWriter writer(*device_, *metallic::render::RenderFrameContext::from(commands), *registry);
        MaterialProbeParams params{writer.bufferSpan(bins.bins, 8, 8), writer.bufferSpan(bins.tiles, 8, 8),
            writer.bufferSpan(bins.arguments, 4, 4), writer.bufferSpan(context.outputBuffer("data").buffer(), 4, 4),
            push[0], push[1], push[2], push[3]};
        // Producer buffers reuse their descriptors; the output may register once.
        const auto after = registry->stats();
        if (after.descriptorWrites - before.descriptorWrites > 1 ||
            after.cacheHits - before.cacheHits < 3) { return render::makeError(render::Error::Failure); }
        render::EncodedParameters encoded;
        result = writer.encode(params, kProbeABI).transform([&](auto value) { encoded = std::move(value); });
        if (!result) { return result; }
        render::BufferBarrierDesc argumentBarrier{
            .buffer = bins.arguments,
            .before = {render::PipelineStageBits::DrawIndirect, render::AccessBits::IndirectRead},
            .after = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead},
        };
        if (auto commandResult = commands.synchronize({.buffers = {&argumentBarrier, 1}}); !commandResult) { return commandResult; }
        result = kernels_[0].dispatch(commands, encoded, std::min(groups, 65535u), (groups + 65534) / 65535);
        if (!result) { return result; }
        std::swap(argumentBarrier.before, argumentBarrier.after);
        if (auto commandResult = commands.synchronize({.buffers = {&argumentBarrier, 1}}); !commandResult) { return commandResult; }
        for (uint64_t offset : {uint64_t(1), bins.arguments->desc().size - 4, UINT64_MAX}) {
            if (!render::hasError((*bins.arguments).slice({offset, 12}).and_then([&](const auto& bufferSlice) { return kernels_[1].dispatchIndirect(commands, encoded, bufferSlice); }),
                render::Error::InvalidArgument)) { return render::makeError(render::Error::Failure); }
        }
        render::EncodedParameters wrongAbi;
        result = writer.encode(params, kProbeABI + 1).transform([&](auto value) { wrongAbi = std::move(value); });
        if (!result) { return result; }
        if (!render::hasError((*bins.arguments).slice({0, 12}).and_then([&](const auto& bufferSlice) { return kernels_[1].dispatchIndirect(commands, wrongAbi, bufferSlice); }),
            render::Error::InvalidArgument)) { return render::makeError(render::Error::Failure); }
        render::BufferBarrierDesc outputBarrier{
            .buffer = context.outputBuffer("data").buffer(),
            .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
            .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
        };
        for (uint32_t bin = 0; bin < bins.binCount; ++bin) {
            params.bin = bin;
            result = writer.encode(params, kProbeABI).transform([&](auto value) { encoded = std::move(value); });
            if (!result) { return result; }
            if (auto commandResult = commands.synchronize({.buffers = {&outputBarrier, 1}}); !commandResult) { return commandResult; }
            const size_t permutation = (context.frameIndex() & 1u) && (bin & 1u) ? 2 : 1;
            result = (*bins.arguments).slice({uint64_t(bin) * 12, 12}).and_then([&](const auto& bufferSlice) { return kernels_[permutation].dispatchIndirect(commands, encoded, bufferSlice); });
            if (!result) { return result; }
        }
        return {};
    }
    bool fixture_;
    bool typed_;
    uint32_t materialCount_;
    bool validVisibility_;
    render::Device* device_ = nullptr;
    std::array<render::ComputeProgram, 3> programs_;
    render::ComputeProgram incompatibleProgram_;
    std::array<render::ComputeKernel, 3> kernels_;
    render::MaterialBinning binning_;
};

// Keep millions of per-pixel atomics in device memory. Marking Probe.data as
// an output makes the graph allocate HostReadback memory (PCIe atomics).
// Copy once after all consumers, preserving the exact coverage assertions.
class MaterialBinningReadbackPass final : public render::ComputePass {
public:
    explicit MaterialBinningReadbackPass(uint32_t binCount = kBinCount) : binCount_(binCount) {}
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext& context) const override
    {
        const auto bytes = (uint64_t(context.width) * context.height * 3 + binCount_ * 5 + 2) * 4;
        render::RenderPassReflection reflection;
        reflection.addBufferInput("source").buffer(bytes, 4).transferRead();
        reflection.addBufferOutput("data").buffer(bytes, 4).transferWrite().hostReadback();
        return reflection;
    }
    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        auto source = context.inputBuffer("source").buffer()->slice();
        auto destination = context.outputBuffer("data").buffer()->slice();
        if (!source) { return std::unexpected(source.error()); }
        if (!destination) { return std::unexpected(destination.error()); }
        return context.commandBuffer().copyBuffer(*source, *destination);
    }
private:
    uint32_t binCount_;
};

class MaterialBinningTest : public RHITest {
public:
    explicit MaterialBinningTest(bool typed = false) : typed_(typed)
    {
        type = RHITestType::Rendering;
        name = typed ? "material_binning_typed_indirect_coverage" : "material_binning_indirect_coverage";
    }

    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        auto result = bench::createTestDevice(context, {.applicationName = "Material binning probe",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (render::hasError(result, render::Error::Unsupported)) { return RHITestResult::skip("Requires bindless descriptors"); }
        if (!result) { return RHITestResult::fail("Device creation failed"); }
        if (!device->capabilities().computeSubgroupBallotArithmetic || device->capabilities().subgroupSize != 32) {
            return RHITestResult::skip("Requires native wave32 with subgroup ballot and arithmetic");
        }
        render::registerRenderGraphPassType("MaterialBinFixture", "Fixture",
            [] { return std::make_unique<MaterialBinningProbePass>(true); });
        render::registerRenderGraphPassType("MaterialBinProbe", "Probe",
            [typed = typed_] { return std::make_unique<MaterialBinningProbePass>(false, typed); });
        render::registerRenderGraphPassType("MaterialBinReadback", "Readback",
            [] { return std::make_unique<MaterialBinningReadbackPass>(); });
        render::RenderGraph graph;
        graph.addNode("MaterialBinFixture", "Fixture");
        graph.addNode("MaterialBinProbe", "Probe");
        for (const char* field : {"visibility", "records", "groups", "instances", "materials", "shadingMaterials"}) {
            graph.addEdge(std::string("Fixture.") + field, std::string("Probe.") + field);
        }
        graph.addNode("MaterialBinReadback", "Readback");
        graph.addEdge("Probe.data", "Readback.source");
        graph.markOutput("Readback.data");
        render::RenderGraphExecutor executor;
        std::string log;
        for (auto extent : {std::array<uint32_t, 2>{63, 37}, {17, 9}, {1, 1}, {8, 4}, {193, 157}, {4097, 1025}}) {
            const auto [width, height] = extent;
            if (!executor.compile(*device, graph, width, height, log)) { return RHITestResult::fail(log); }
            // Repeat without recompiling: pooled scratch must reset counts each frame.
            for (uint32_t frame = 0; frame < 3; ++frame) {
                result = executor.execute({.graphicsQueue = device->getQueue(render::QueueType::Graphics)});
                if (!result) { return RHITestResult::fail(std::string("Binning dispatch: ") + toString(result)); }
                result = executor.waitForSubmittedWork(5'000'000'000ull);
                if (!result) {
                    return RHITestResult::fail("Binning wait " + std::to_string(width) + "x" +
                        std::to_string(height) + " frame=" + std::to_string(frame) + ": " + toString(result));
                }
                auto* buffer = executor.outputResource("Readback.data")->buffer;
                buffer->invalidate();
                void* mapped = buffer->map();
                if (mapped == nullptr) { return RHITestResult::fail("Binning readback failed"); }
                std::vector<uint32_t> values(buffer->desc().size / 4);
                std::memcpy(values.data(), mapped, buffer->desc().size);
                buffer->unmap();
                if (values[kProbeHeader - 1] != 0) { return RHITestResult::fail("Invalid tile index, empty task mask or out-of-bounds active lane"); }
                const uint32_t phase = values[kProbeHeader - 2];
                const uint32_t columns = (width + 7) / 8, rows = (height + 3) / 4;
                std::vector<uint32_t> tileClasses(columns * rows, 0);
                for (uint32_t pixel = 0; pixel < width * height; ++pixel) {
                    const uint32_t kind = width > 4096 ? 0 : pixel % 262;
                    const uint32_t source = (((kind * 17) % 257) * 73) % 257;
                    uint32_t expected = kind < 257 && width != 8 ? 1 + (source + phase) % 4 : 0;
                    if (expected != 0 && (source == 1 || source == 2)) { expected = 3; }
                    const uint32_t offset = kProbeHeader + pixel * 3;
                    if (values[offset] != expected || values[offset + 1] != 1 || values[offset + 2] != 32u + (((phase & 1u) != 0 && (expected & 1u) != 0) ? 100u : 0u)) {
                        return RHITestResult::fail("Pixel missing, duplicated, non-wave32 or in wrong feature class: " + std::to_string(pixel) +
                            " expectedClass=" + std::to_string(expected) + " actualClass=" + std::to_string(values[offset]) +
                            " writes=" + std::to_string(values[offset + 1]) + " wave=" + std::to_string(values[offset + 2]));
                    }
                    tileClasses[(pixel / width / 4) * columns + (pixel % width / 8)] |= 1u << expected;
                }
                for (uint32_t bin = 0; bin < kBinCount; ++bin) {
                    uint32_t expectedTasks = 0;
                    for (uint32_t classes : tileClasses) { expectedTasks += (classes & (1u << bin)) != 0; }
                    const uint32_t offset = values[bin * 5], count = values[bin * 5 + 1];
                    if (offset != bin * columns * rows || count != expectedTasks ||
                        values[bin * 5 + 2] != std::min(count, 65535u) ||
                        values[bin * 5 + 3] != (count + 65534) / 65535 || values[bin * 5 + 4] != 1) {
                        return RHITestResult::fail("Invalid tile list, duplicate class tasks or indirect groups");
                    }
                }
            }
        }
        return RHITestResult::pass("257 materials in five feature classes; exact wave32 tile masks, edges, background, texture conservatism, feature edits, resize/reuse and 2D indirect coverage");
    }
private:
    bool typed_;
};

METALLIC_REGISTER_RHI_TEST(MaterialBinningTest);
class TypedMaterialBinningTest final : public MaterialBinningTest {
public:
    TypedMaterialBinningTest() : MaterialBinningTest(true) {}
};
METALLIC_REGISTER_RHI_TEST(TypedMaterialBinningTest);

struct ProgramBinExecutables
{
    std::vector<render::ComputeProgram> programs;
    render::ComputeProgram reset;
    std::vector<std::shared_ptr<const render::MaterialExecutableArtifact>> artifacts;
};

class ProgramBinningProbePass final : public render::UnsafePass
{
public:
    ProgramBinningProbePass(uint32_t count, bool sparse, std::shared_ptr<ProgramBinExecutables> executables,
        bool trustVisibilityHits = false)
        : count_(count), sparse_(sparse), trustVisibilityHits_(trustVisibilityHits),
          executables_(std::move(executables)) {}
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext& context) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureInput("visibility").sampledRead();
        for (const char* name : {"records", "groups", "instances", "materials", "shadingMaterials"}) {
            reflection.addBufferInput(name).shaderRead();
        }
        reflection.addBufferOutput("data").buffer(
            (uint64_t(context.width) * context.height * 3 + count_ * 5 + 2) * 4, 4).storageReadWrite();
        return reflection;
    }
    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        using namespace render;
        device_ = context.device;
        if (executables_->reset.valid()) { return {}; }
        const ComputeResourceBindingDesc bindings[] = {{.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, bins)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, tiles)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, arguments)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, output)}};
        const ResourceComputeKernelDesc layout{.pushConstantSize = 16, .bindings = bindings, .requiresRayQuery = false,
            .resourceParameterSize = sizeof(metallic::tests::MaterialBinningProbeResources)};
        executables_->programs.resize(count_);
        for (uint32_t program = 0; program <= count_; ++program) {
            const std::string binCount = std::to_string(count_), slot = std::to_string(program % count_);
            const SlangMacroDefine defines[] = {{"PROBE_BIN_COUNT", binCount.c_str()}, {"PROBE_STATIC_PROGRAM", slot.c_str()}};
            const SlangShaderDesc source{.moduleName = "ProgramBinningProbe",
                .entryPointName = program == count_ ? "materialReadbackResetMain" : "materialIndirectProbeMain",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders", .macroDefines = defines};
            std::shared_ptr<const MaterialExecutableArtifact> artifact;
            auto& target = program == count_ ? executables_->reset : executables_->programs[program];
            auto result = compileMaterialExecutable(*device_, source, layout, target, artifact, log);
            if (!result) { return result; }
            executables_->artifacts.push_back(std::move(artifact));
        }
        return {};
    }
    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        using namespace render;
        auto& commands = context.commandBuffer();
        const uint32_t phase = uint32_t(context.frameIndex() % 4);
        // Mapping changes are instance data. They never compile/create a Program.
        auto* shadingMaterials = context.inputBuffer("shadingMaterials").buffer();
        std::vector<uint32_t> mapping(shadingMaterials->desc().size / sizeof(SceneMaterialData));
        for (uint32_t i = 0; i < mapping.size(); ++i) {
            mapping[i] = count_ == 5 ? (i == 1 || i == 2 ? 3 : 1 + (i + phase) % 4) : 1 + (i + phase) % (count_ - 1);
        }
        MaterialBinningResult bins;
        std::string log;
        if (sparse_ && context.frameIndex() == 0) {
            auto invalid = mapping;
            invalid[0] = count_;
            auto rejected = binning_.record(*device_, commands, {
                .visibility = context.inputTexture("visibility").view(), .streamRecords = context.inputBuffer("records").buffer(), .streamGroups = context.inputBuffer("groups").buffer(),
                .instances = context.inputBuffer("instances").buffer(), .materials = context.inputBuffer("materials").buffer(),
                .shadingMaterials = shadingMaterials, .shadingMaterialCount = uint32_t(mapping.size()),
                .width = context.width(), .height = context.height(), .materialProgramBins = invalid, .programBinCount = count_}, log);
            if (!hasError(rejected, Error::InvalidArgument)) { return makeError(Error::Failure); }
        }
        {
            auto timing = context.profileScope("Program classification");
            auto result = binning_.record(*device_, commands, {
                .visibility = context.inputTexture("visibility").view(), .streamRecords = context.inputBuffer("records").buffer(), .streamGroups = context.inputBuffer("groups").buffer(),
                .instances = context.inputBuffer("instances").buffer(), .materials = context.inputBuffer("materials").buffer(),
                .shadingMaterials = shadingMaterials, .shadingMaterialCount = uint32_t(mapping.size()),
                .width = context.width(), .height = context.height(),
                .materialProgramBins = sparse_ ? std::span<const uint32_t>(mapping) : std::span<const uint32_t>{},
                .programBinCount = sparse_ ? count_ : 0,
                .trustVisibilityHits = trustVisibilityHits_}, log);
            if (!result) { return makeError(result.error()); }
            bins = *result;
        }
        uint32_t push[]{context.width(), context.height(), count_, phase};
        const ComputeDispatchBinding bindings[] = {{.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, bins), .buffer = bins.bins}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, tiles), .buffer = bins.tiles},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, arguments), .buffer = bins.arguments}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, output), .buffer = context.outputBuffer("data").buffer()}};
        BufferBarrierDesc argumentBarrier{.buffer = bins.arguments,
            .before = {PipelineStageBits::DrawIndirect, AccessBits::IndirectRead},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
        auto result = commands.synchronize({.buffers = {&argumentBarrier, 1}});
        if (!result) { return result; }
        const uint32_t resetGroups = (std::max(push[0] * push[1], count_) + 63) / 64;
        result = executables_->reset.dispatch({.commandBuffer = &commands, .bindings = bindings, .pushData = push,
            .pushDataSize = sizeof(push), .groupCountX = std::min(resetGroups, 65535u),
            .groupCountY = (resetGroups + 65534) / 65535});
        if (!result) { return result; }
        std::swap(argumentBarrier.before, argumentBarrier.after);
        result = commands.synchronize({.buffers = {&argumentBarrier, 1}});
        if (!result) { return result; }
        const BufferBarrierDesc outputBarrier{.buffer = context.outputBuffer("data").buffer(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
        result = commands.synchronize({.buffers = {&outputBarrier, 1}});
        if (!result) { return result; }
        std::vector<std::array<uint32_t, 4>> constants(count_);
        std::vector<TestComputeIndirectDispatch> dispatches(count_);
        for (uint32_t bin = 0; bin < count_; ++bin) {
            constants[bin] = {push[0], push[1], count_, bin};
            dispatches[bin] = {.pushData = constants[bin].data(), .argumentOffset = uint64_t(bin) * 12,
                .program = &executables_->programs[bin]};
        }
        return executables_->programs[0].dispatchIndirectBatch({.commandBuffer = &commands, .bindings = bindings,
            .pushDataSize = sizeof(push), .indirectArguments = bins.arguments}, dispatches);
    }
private:
    uint32_t count_;
    bool sparse_;
    bool trustVisibilityHits_ = false;
    std::shared_ptr<ProgramBinExecutables> executables_;
    render::Device* device_ = nullptr;
    render::MaterialBinning binning_;
};

class ProgramBinningTest final : public RHITest
{
public:
    ProgramBinningTest() { type = RHITestType::Rendering; name = "material_program_binning_sparse"; }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        auto created = bench::createTestDevice(context, {.applicationName = "Sparse Program binning", .enableValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true});
        if (!created) { return RHITestResult::fail("Program binning device failed"); }
        auto device = std::move(*created);
        if (!device->capabilities().computeSubgroupBallotArithmetic || device->capabilities().subgroupSize != 32) {
            return RHITestResult::skip("Requires native wave32");
        }
        std::filesystem::create_directories(context.outputDirectory);
        std::ofstream report(context.outputDirectory / "ProgramBinning.txt");
        auto many = std::make_shared<ProgramBinExecutables>(), five = std::make_shared<ProgramBinExecutables>();
        for (uint32_t mode = 0; mode < 3; ++mode) {
            const uint32_t bins = mode == 0 ? 49 : 5, header = bins * 5 + 2;
            const bool sparse = mode != 1;
            auto executables = mode == 0 ? many : five;
            const std::weak_ptr<ProgramBinExecutables> weakExecutables = executables;
            registerRenderGraphPassType("ProgramBinProbe", "Program probe", [=] {
                return std::make_unique<ProgramBinningProbePass>(bins, sparse, weakExecutables.lock()); });
            registerRenderGraphPassType("ProgramBinReadback", "Program readback", [=] {
                return std::make_unique<MaterialBinningReadbackPass>(bins); });
            registerRenderGraphPassType("ProgramBinFixture", "Program fixture", [] {
                return std::make_unique<MaterialBinningProbePass>(true); });
            RenderGraph graph;
            graph.addNode("ProgramBinFixture", "Fixture"); graph.addNode("ProgramBinProbe", "Probe");
            for (const char* field : {"visibility", "records", "groups", "instances", "materials", "shadingMaterials"}) {
                graph.addEdge(std::string("Fixture.") + field, std::string("Probe.") + field);
            }
            graph.addNode("ProgramBinReadback", "Readback"); graph.addEdge("Probe.data", "Readback.source");
            graph.markOutput("Readback.data");
            // Identical 5-program workloads are measured on both paths; the
            // 49-program case additionally checks growth, tails and 2D dispatch.
            for (auto extent : {std::array<uint32_t, 3>{1, 1, 257}, {8, 4, 257}, {17, 9, 257},
                    {512, 256, 257}, {513, 257, 4097}, {4097, 1025, 4097}}) {
                const auto [width, height, materials] = extent;
                registerRenderGraphPassType("ProgramBinFixture", "Program fixture", [=] {
                    return std::make_unique<MaterialBinningProbePass>(true, false, materials); });
                RenderGraphExecutor executor;
                std::string log;
                if (!executor.compile(*device, graph, width, height, log)) { return RHITestResult::fail(log); }
                const auto builds = materialProgramCacheStats().pipelineBuilds;
                for (uint32_t frame = 0; frame < 8; ++frame) {
                    auto result = executor.execute({.graphicsQueue = device->getQueue(QueueType::Graphics)});
                    if (!result || !executor.waitForSubmittedWork(5'000'000'000ull)) { return RHITestResult::fail("Program binning execution failed"); }
                    if (materialProgramCacheStats().pipelineBuilds != builds) { return RHITestResult::fail("Instance edit created a pipeline"); }
                    auto* buffer = executor.outputResource("Readback.data")->buffer;
                    buffer->invalidate();
                    const auto* data = static_cast<const uint32_t*>(buffer->map());
                    if (!data) { return RHITestResult::fail("Program readback mapping failed"); }
                    std::vector<uint32_t> values(data, data + buffer->desc().size / 4);
                    buffer->unmap();
                    if (values[header - 1] != 0) { return RHITestResult::fail("Invalid sparse task/mask"); }
                    const uint32_t phase = values[header - 2], columns = (width + 7) / 8, rows = (height + 3) / 4;
                    std::vector<uint64_t> tilePrograms(columns * rows, 0);
                    for (uint32_t pixel = 0; pixel < width * height; ++pixel) {
                        const uint32_t kind = width > 4096 ? 0 : pixel % (materials + 5);
                        const uint32_t source = (((kind * 17) % materials) * 73) % materials;
                        uint32_t expected = kind < materials && width != 8 ? 1 + (source + phase) % (bins - 1) : 0;
                        if (bins == 5 && expected && (source == 1 || source == 2)) { expected = 3; }
                        const uint32_t offset = header + pixel * 3;
                        const float albedo = float(expected) / 64 * (float(1 + pixel % 11) / 11);
                        const float radiance = albedo * (0.25f + (expected % 2 == 0 ? 1 / 3.14159265358979323846f : 0));
                        if (values[offset] != expected || values[offset + 1] != 1 ||
                            !std::isfinite(std::bit_cast<float>(values[offset + 2])) ||
                            std::abs(std::bit_cast<float>(values[offset + 2]) - radiance) > 2e-6f) {
                            return RHITestResult::fail("Program/mask/fused lighting mismatch pixel=" + std::to_string(pixel) +
                                " expected=" + std::to_string(expected) + " actual=" + std::to_string(values[offset]) +
                                " writes=" + std::to_string(values[offset + 1]));
                        }
                        tilePrograms[(pixel / width / 4) * columns + (pixel % width / 8)] |= uint64_t(1) << expected;
                    }
                    uint32_t end = 0;
                    for (uint32_t bin = 0; bin < bins; ++bin) {
                        uint32_t expectedTasks = 0;
                        for (auto mask : tilePrograms) { expectedTasks += (mask & (uint64_t(1) << bin)) != 0; }
                        const uint32_t count = values[bin * 5 + 1];
                        // Fixed and single-pass sparse bins both address bin * tileCount.
                        const bool compact = sparse && bins > kMaterialBinSinglePassMaxBins;
                        if (values[bin * 5] != (compact ? end : bin * columns * rows) || count != expectedTasks ||
                            values[bin * 5 + 2] != std::min(count, 65535u) || values[bin * 5 + 3] != (count + 65534) / 65535 ||
                            values[bin * 5 + 4] != 1) { return RHITestResult::fail("Sparse offsets/counts/indirect arguments mismatch"); }
                        end += count;
                    }
                    if (mode == 0 && width == 512 && frame == 0) {
                        std::vector<uint8_t> image(width * height * 4);
                        for (uint32_t pixel = 0; pixel < width * height; ++pixel) {
                            const float value = std::bit_cast<float>(values[header + pixel * 3 + 2]);
                            const uint8_t display = uint8_t(std::lround(255 * std::pow(std::clamp(value, 0.0f, 1.0f), 1 / 2.2f)));
                            for (uint32_t c = 0; c < 3; ++c) { image[pixel * 4 + c] = display; }
                            image[pixel * 4 + 3] = 255;
                        }
                        if (!saveRgba8Png(context.outputDirectory / "ProgramLighting.png", image.data(), width, height, log)) {
                            return RHITestResult::fail(log);
                        }
                    }
                    auto completed = executor.collectCompletedGpuExecutionStats();
                    if (!completed || completed->empty()) { return RHITestResult::fail("GPU timestamps were not collected"); }
                    for (const auto& node : completed->back().nodes) {
                        for (const auto& section : node.sections) {
                            if (section.name == "Program classification" && frame >= 2) {
                                if (!section.gpuTimingAvailable) { return RHITestResult::fail("GPU binning timestamps unavailable"); }
                                report << "bins=" << bins << " sparse=" << sparse << " width=" << width << " height=" << height
                                    << " instances=" << materials << " frame=" << frame << " tasks=" << end
                                    << " gpuMs=" << section.gpuMilliseconds << '\n';
                            }
                        }
                    }
                }
            }
        }
        if (many->artifacts.size() != 50 || five->artifacts.size() != 6) { return RHITestResult::fail("Per-instance Program growth"); }
        return RHITestResult::pass("48 static Surface Programs plus background; sparse mixed tiles shade once; 257/4097 instances share executables; fixed-five A/B timings recorded");
    }
};
METALLIC_REGISTER_RHI_TEST(ProgramBinningTest);

class TwoBinProgramBinningTest final : public RHITest
{
public:
    TwoBinProgramBinningTest() { type = RHITestType::Rendering; name = "material_program_binning_single_foreground"; }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        auto created = bench::createTestDevice(context, {.applicationName = "Two-bin program binning",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true});
        if (!created) { return RHITestResult::fail("Two-bin program binning device failed"); }
        auto device = std::move(*created);
        if (!device->capabilities().computeSubgroupBallotArithmetic || device->capabilities().subgroupSize != 32) {
            return RHITestResult::skip("Requires native wave32");
        }

        constexpr uint32_t kMaterials = 257;
        auto runCase = [&](uint32_t bins, bool trust, uint32_t width, uint32_t height,
                           uint32_t totalFrames, uint32_t verifyFrames, std::vector<double>* outSamples,
                           bool validVisibility = false, std::vector<std::vector<uint32_t>>* outReadbacks = nullptr) -> RHITestResult {
            auto executables = std::make_shared<ProgramBinExecutables>();
            std::weak_ptr<ProgramBinExecutables> weakExecutables = executables;
            registerRenderGraphPassType("ProgramBinFixture", "Program fixture", [=] {
                return std::make_unique<MaterialBinningProbePass>(true, false, kMaterials, validVisibility);
            });
            registerRenderGraphPassType("ProgramBinProbe", "Program probe", [=] {
                return std::make_unique<ProgramBinningProbePass>(bins, true, weakExecutables.lock(), trust);
            });
            registerRenderGraphPassType("ProgramBinReadback", "Program readback", [=] {
                return std::make_unique<MaterialBinningReadbackPass>(bins);
            });
            RenderGraph graph;
            graph.addNode("ProgramBinFixture", "Fixture");
            graph.addNode("ProgramBinProbe", "Probe");
            for (const char* field : {"visibility", "records", "groups", "instances", "materials", "shadingMaterials"}) {
                graph.addEdge(std::string("Fixture.") + field, std::string("Probe.") + field);
            }
            graph.addNode("ProgramBinReadback", "Readback");
            graph.addEdge("Probe.data", "Readback.source");
            graph.markOutput("Readback.data");

            RenderGraphExecutor executor;
            std::string log;
            if (!executor.compile(*device, graph, width, height, log)) { return RHITestResult::fail(log); }
            const auto builds = materialProgramCacheStats().pipelineBuilds;
            const uint32_t header = bins * 5 + 2;
            const uint32_t columns = (width + 7) / 8;
            const uint32_t rows = (height + 3) / 4;
            for (uint32_t frame = 0; frame < totalFrames; ++frame) {
                auto execResult = executor.execute({.graphicsQueue = device->getQueue(QueueType::Graphics)});
                if (!execResult || !executor.waitForSubmittedWork(5'000'000'000ull)) {
                    return RHITestResult::fail("Two-bin program binning execution failed");
                }
                if (frame < verifyFrames) {
                    auto* buffer = executor.outputResource("Readback.data")->buffer;
                    buffer->invalidate();
                    const auto* data = static_cast<const uint32_t*>(buffer->map());
                    if (!data) { return RHITestResult::fail("Two-bin readback mapping failed"); }
                    std::vector<uint32_t> values(data, data + buffer->desc().size / 4);
                    buffer->unmap();
                    if (values[header - 1] != 0) { return RHITestResult::fail("Invalid two-bin task/mask"); }
                    const uint32_t phase = values[header - 2];
                    std::vector<uint64_t> tilePrograms(size_t(columns) * rows, 0);
                    for (uint32_t pixel = 0; pixel < width * height; ++pixel) {
                        const uint32_t kind = validVisibility
                            ? ((pixel + phase) % 5 == 4 ? kMaterials : pixel % kMaterials)
                            : (width > 4096 ? 0 : pixel % (kMaterials + 5));
                        const uint32_t source = (((kind * 17) % kMaterials) * 73) % kMaterials;
                        uint32_t expected = 0;
                        if (bins == 2) {
                            const bool isFg = trust && !validVisibility ? (kind != kMaterials) : (kind < kMaterials);
                            expected = (isFg && width != 8) ? 1u : 0u;
                        } else {
                            expected = (kind < kMaterials && width != 8) ? 1u + (source + phase) % (bins - 1) : 0u;
                            if (bins == 5 && expected != 0u && (source == 1u || source == 2u)) { expected = 3u; }
                        }
                        const uint32_t offset = header + pixel * 3;
                        const float albedo = float(expected) / 64 * (float(1 + pixel % 11) / 11);
                        const float radiance = albedo * (0.25f + (expected % 2 == 0 ? 1 / 3.14159265358979323846f : 0));
                        const float actualRadiance = std::bit_cast<float>(values[offset + 2]);
                        if (values[offset] != expected || values[offset + 1] != 1 ||
                            !std::isfinite(actualRadiance) || std::abs(actualRadiance - radiance) > 2e-6f) {
                            return RHITestResult::fail("Two-bin program mismatch pixel=" + std::to_string(pixel) +
                                " bins=" + std::to_string(bins) + " trust=" + std::to_string(trust ? 1 : 0) +
                                " expected=" + std::to_string(expected) + " actual=" + std::to_string(values[offset]));
                        }
                        tilePrograms[(pixel / width / 4) * columns + (pixel % width / 8)] |= uint64_t(1) << expected;
                    }
                    uint32_t end = 0;
                    const bool directOffsets = bins <= kMaterialBinSinglePassMaxBins;
                    for (uint32_t bin = 0; bin < bins; ++bin) {
                        uint32_t expectedTasks = 0;
                        for (auto mask : tilePrograms) { expectedTasks += (mask & (uint64_t(1) << bin)) != 0; }
                        const uint32_t offset = values[bin * 5];
                        const uint32_t count = values[bin * 5 + 1];
                        const uint32_t expectedOffset = directOffsets ? bin * columns * rows : end;
                        if (offset != expectedOffset || count != expectedTasks ||
                            values[bin * 5 + 2] != std::min(count, 65535u) ||
                            values[bin * 5 + 3] != (count + 65534) / 65535 ||
                            values[bin * 5 + 4] != 1) {
                            return RHITestResult::fail("Two-bin offsets/counts/indirect arguments mismatch");
                        }
                        end += count;
                    }
                    if (bins == 2 && width == 8 && values[1 * 5 + 1] != 0) {
                        return RHITestResult::fail("Empty foreground bin should emit zero tasks");
                    }
                    if (outReadbacks != nullptr) { outReadbacks->push_back(std::move(values)); }
                }
                if (outSamples != nullptr) {
                    auto completed = executor.collectCompletedGpuExecutionStats();
                    if (!completed || completed->empty()) { return RHITestResult::fail("GPU timestamps were not collected"); }
                    for (const auto& node : completed->back().nodes) {
                        for (const auto& section : node.sections) {
                            if (section.name == "Program classification" && frame >= 4) {
                                if (!section.gpuTimingAvailable) { return RHITestResult::fail("GPU binning timestamps unavailable"); }
                                outSamples->push_back(section.gpuMilliseconds);
                            }
                        }
                    }
                }
            }
            if (materialProgramCacheStats().pipelineBuilds != builds) {
                return RHITestResult::fail("Two-bin binning triggered unexpected shader rebuild");
            }
            return RHITestResult::pass();
        };

        for (const bool trust : {false, true}) {
            for (const auto extent : {std::array<uint32_t, 2>{1, 1}, {8, 4}, {17, 9}, {512, 256}, {4097, 1025}}) {
                auto status = runCase(2, trust, extent[0], extent[1], 4, 4, nullptr);
                if (!status.passed) { return status; }
            }
        }

        // Malformed visibility intentionally differs between validated and trusted
        // modes above. Valid producer data must have identical coverage and dispatch.
        for (const auto extent : {std::array<uint32_t, 2>{1, 1}, {8, 4}, {17, 9}, {33, 17}}) {
            std::array<std::vector<std::vector<uint32_t>>, 2> readbacks;
            for (uint32_t mode = 0; mode < readbacks.size(); ++mode) {
                auto status = runCase(2, mode != 0, extent[0], extent[1], 4, 4, nullptr, true, &readbacks[mode]);
                if (!status.passed) { return status; }
            }
            // Task allocation order is unspecified. The readback checks every
            // pixel's unique bin/mask coverage and each bin's count/offset/arguments.
            if (readbacks[0] != readbacks[1]) {
                return RHITestResult::fail("Valid single-foreground coverage or indirect dispatch differs between modes 2 and 3");
            }
        }
        // The trust flag must not collapse multiple foreground programs into bin 1.
        // Retain malformed IDs here as well: multi-program classification validates them.
        std::array<std::vector<std::vector<uint32_t>>, 2> multipleProgramReadbacks;
        for (uint32_t mode = 0; mode < multipleProgramReadbacks.size(); ++mode) {
            auto status = runCase(5, mode != 0, 17, 17, 4, 4, nullptr, false, &multipleProgramReadbacks[mode]);
            if (!status.passed) { return status; }
        }
        if (multipleProgramReadbacks[0] != multipleProgramReadbacks[1]) {
            return RHITestResult::fail("Trust flag changed multi-program classification or indirect dispatch");
        }

        std::ofstream report(context.outputDirectory / "ProgramBinningTwoBin.txt");
        for (const auto extent : {std::array<uint32_t, 2>{512, 256}, {4097, 1025}}) {
            struct BenchMode { uint32_t bins; bool trust; const char* label; };
            for (const auto mode : {BenchMode{5, false, "mode5_sparse_single_pass"},
                    BenchMode{2, false, "mode2_two_bin_validated"}, BenchMode{2, true, "mode3_two_bin_trusted"}}) {
                std::vector<double> samples;
                auto status = runCase(mode.bins, mode.trust, extent[0], extent[1], 24, 2, &samples);
                if (!status.passed) { return status; }
                if (samples.empty()) { return RHITestResult::fail("Missing GPU classification timing samples"); }
                std::sort(samples.begin(), samples.end());
                double sum = 0.0;
                for (double s : samples) { sum += s; }
                report << "extent=" << extent[0] << "x" << extent[1]
                    << " mode=" << mode.label
                    << " bins=" << mode.bins
                    << " trust=" << (mode.trust ? 1 : 0)
                    << " samples=" << samples.size()
                    << " medianMs=" << samples[samples.size() / 2]
                    << " meanMs=" << (sum / double(samples.size())) << "\n";
            }
        }
        return RHITestResult::pass("Single-foreground validated/trusted coverage, exact valid-input A/B, multi-program fallback, and indirect bounds across edge/oversize extents");
    }
};
METALLIC_REGISTER_RHI_TEST(TwoBinProgramBinningTest);

class DynamicDualModeBinningProbePass final : public render::UnsafePass {
public:
    DynamicDualModeBinningProbePass(uint32_t binCount, render::MaterialBinningMode mode, bool expectPixelMode,
        uint32_t capacity)
        : binCount_(binCount), mode_(mode), expectPixelMode_(expectPixelMode), capacity_(capacity) {}

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext& context) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureInput("visibility").sampledRead();
        for (const char* name : {"records", "groups", "instances", "materials", "shadingMaterials"}) {
            reflection.addBufferInput(name).shaderRead();
        }
        reflection.addBufferOutput("data").buffer(
            (uint64_t(context.width) * context.height * 3 + binCount_ * 5 + 2) * 4, 4).storageReadWrite();
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        using namespace render;
        device_ = context.device;
        const ComputeResourceBindingDesc bindings[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, bins)},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, tiles)},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, arguments)},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, output)},
        };
        const std::string binCountStr = std::to_string(binCount_);
        const char* entries[] = {"materialReadbackResetMain", "materialIndirectProbeMain"};
        const SlangMacroDefine defines[] = {
            {"PROBE_BIN_COUNT", binCountStr.c_str()},
            {"PROBE_PIXEL_MODE", expectPixelMode_ ? "1" : "0"},
        };
        for (uint32_t i = 0; i < 2u; ++i) {
            ShaderCompileResult shader;
            auto result = compileSlangShaderToSpirv({
                .moduleName = "MaterialBinningProbe",
                .entryPointName = entries[i],
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders",
                .macroDefines = defines,
            }, shader.diagnostics).transform([&](auto value) { shader = std::move(value); });
            if (!result) { log = shader.diagnostics; return result; }
            result = programs_[i].initialize(*device_, {
                .spirv = shader.spirv,
                .pushConstantSize = 16,
                .bindings = bindings,
                .requiresRayQuery = false,
                .resourceParameterSize = sizeof(metallic::tests::MaterialBinningProbeResources),
            }, log);
            if (!result) { return result; }
        }
        return {};
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        using namespace render;
        auto& commands = context.commandBuffer();
        const uint32_t phase = uint32_t(context.frameIndex() % 4);
        auto* shadingMaterials = context.inputBuffer("shadingMaterials").buffer();
        const uint32_t matCount = uint32_t(shadingMaterials->desc().size / sizeof(SceneMaterialData));
        std::vector<uint32_t> mapping(matCount);
        for (uint32_t i = 0; i < matCount; ++i) {
            mapping[i] = 1u + (i + phase) % (binCount_ - 1u);
        }
        MaterialBinningResult bins;
        std::string log;
        {
            auto timing = context.profileScope("Dual-mode classification");
            auto result = binning_.record(*device_, commands, {
                .visibility = context.inputTexture("visibility").view(),
                .streamRecords = context.inputBuffer("records").buffer(),
                .streamGroups = context.inputBuffer("groups").buffer(),
                .instances = context.inputBuffer("instances").buffer(),
                .materials = context.inputBuffer("materials").buffer(),
                .shadingMaterials = shadingMaterials,
                .shadingMaterialCount = matCount,
                .width = context.width(),
                .height = context.height(),
                .materialProgramBins = mapping,
                .programBinCount = binCount_,
                .programBinCapacity = capacity_,
                .mode = mode_,
            }, log);
            if (!result) { return makeError(result.error()); }
            bins = *result;
        }
        if (bins.pixelMode != expectPixelMode_ || bins.binCount != binCount_ ||
            bins.binCapacity != (capacity_ ? capacity_ : binCount_)) { return makeError(Error::Failure); }
        uint32_t push[]{context.width(), context.height(), binCount_, phase};
        const ComputeDispatchBinding bindings[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, bins), .buffer = bins.bins},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, tiles), .buffer = bins.tiles},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, arguments), .buffer = bins.arguments},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, output), .buffer = context.outputBuffer("data").buffer()},
        };
        BufferBarrierDesc argumentBarrier{
            .buffer = bins.arguments,
            .before = {PipelineStageBits::DrawIndirect, AccessBits::IndirectRead},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
        };
        if (auto r = commands.synchronize({.buffers = {&argumentBarrier, 1}}); !r) { return r; }
        const uint32_t resetGroups = (std::max(push[0] * push[1], binCount_) + 63u) / 64u;
        if (auto r = programs_[0].dispatch({.commandBuffer = &commands, .bindings = bindings, .pushData = push,
                .pushDataSize = sizeof(push), .groupCountX = std::min(resetGroups, 65535u),
                .groupCountY = (resetGroups + 65534u) / 65535u}); !r) { return r; }
        std::swap(argumentBarrier.before, argumentBarrier.after);
        if (auto r = commands.synchronize({.buffers = {&argumentBarrier, 1}}); !r) { return r; }
        const BufferBarrierDesc outputBarrier{
            .buffer = context.outputBuffer("data").buffer(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        };
        if (auto r = commands.synchronize({.buffers = {&outputBarrier, 1}}); !r) { return r; }
        std::vector<std::array<uint32_t, 4>> constants(binCount_);
        std::vector<TestComputeIndirectDispatch> dispatches(binCount_);
        for (uint32_t bin = 0; bin < binCount_; ++bin) {
            constants[bin] = {push[0], push[1], binCount_, bin};
            dispatches[bin] = {.pushData = constants[bin].data(), .argumentOffset = uint64_t(bin) * 12, .program = nullptr};
        }
        return programs_[1].dispatchIndirectBatch({.commandBuffer = &commands, .bindings = bindings,
            .pushDataSize = sizeof(push), .indirectArguments = bins.arguments}, dispatches);
    }

private:
    uint32_t binCount_;
    render::MaterialBinningMode mode_;
    bool expectPixelMode_;
    uint32_t capacity_;
    render::Device* device_ = nullptr;
    std::array<render::ComputeProgram, 2> programs_;
    render::MaterialBinning binning_;
};

class DynamicDualModeBinningTest final : public RHITest {
public:
    DynamicDualModeBinningTest() { type = RHITestType::Rendering; name = "material_program_binning_dynamic_dual_mode"; }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        auto created = bench::createTestDevice(context, {.applicationName = "Dynamic dual-mode binning",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true});
        if (hasError(created, Error::Unsupported)) { return RHITestResult::skip("Requires bindless descriptors"); }
        if (!created) { return RHITestResult::fail("Dynamic dual-mode binning device failed"); }
        auto device = std::move(*created);
        if (!device->capabilities().computeSubgroupBallotArithmetic || device->capabilities().subgroupSize != 32) {
            return RHITestResult::skip("Requires native wave32");
        }

        struct CaseDesc {
            uint32_t bins;
            uint32_t materials;
            MaterialBinningMode mode;
            bool expectPixelMode;
            const char* label;
            uint32_t capacity = 0;
            bool directOffsets = false;
        };
        // Covers <=64 Auto->Tile, >64 Auto->Pixel, explicit Tile/Pixel at 128 bins,
        // and 520 bins crossing both the 64-bin legacy limit and the 512-bin LDS limit.
        const CaseDesc cases[] = {
            // An edit can merge two programs while retaining the original
            // sparse, two-pass or pixel kernel. Only active bins may be emitted.
            {2u, 257u, MaterialBinningMode::Auto, false, "editable_2_of_3_tile", 3u, true},
            {8u, 257u, MaterialBinningMode::Auto, false, "editable_8_of_9_tile", 9u},
            {64u, 257u, MaterialBinningMode::Auto, true, "editable_64_of_65_pixel", 65u},
            {64u, 257u, MaterialBinningMode::Auto, false, "auto_64_tile"},
            {65u, 257u, MaterialBinningMode::Auto, true, "auto_65_pixel"},
            {128u, 521u, MaterialBinningMode::Tile, false, "tile_128"},
            {128u, 521u, MaterialBinningMode::ScalarizedPixel, true, "pixel_128"},
            {520u, 1031u, MaterialBinningMode::Tile, false, "tile_520_overflow_lds"},
            {520u, 1031u, MaterialBinningMode::ScalarizedPixel, true, "pixel_520_overflow_lds"},
        };
        for (const auto& c : cases) {
            registerRenderGraphPassType("DualBinFixture", "Dual fixture", [m = c.materials] {
                return std::make_unique<MaterialBinningProbePass>(true, false, m);
            });
            registerRenderGraphPassType("DualBinProbe", "Dual probe", [c] {
                return std::make_unique<DynamicDualModeBinningProbePass>(c.bins, c.mode, c.expectPixelMode, c.capacity);
            });
            registerRenderGraphPassType("DualBinReadback", "Dual readback", [b = c.bins] {
                return std::make_unique<MaterialBinningReadbackPass>(b);
            });
            RenderGraph graph;
            graph.addNode("DualBinFixture", "Fixture");
            graph.addNode("DualBinProbe", "Probe");
            for (const char* field : {"visibility", "records", "groups", "instances", "materials", "shadingMaterials"}) {
                graph.addEdge(std::string("Fixture.") + field, std::string("Probe.") + field);
            }
            graph.addNode("DualBinReadback", "Readback");
            graph.addEdge("Probe.data", "Readback.source");
            graph.markOutput("Readback.data");

            for (const auto extent : {std::array<uint32_t, 2>{1, 1}, {8, 4}, {17, 9}, {193, 157}}) {
                const auto [width, height] = extent;
                RenderGraphExecutor executor;
                std::string log;
                if (!executor.compile(*device, graph, width, height, log)) { return RHITestResult::fail(std::string(c.label) + ": " + log); }
                const uint32_t header = c.bins * 5u + 2u;
                const uint32_t columns = (width + 7u) / 8u;
                const uint32_t rows = (height + 3u) / 4u;
                for (uint32_t frame = 0; frame < 3u; ++frame) {
                    auto execResult = executor.execute({.graphicsQueue = device->getQueue(QueueType::Graphics)});
                    if (!execResult || !executor.waitForSubmittedWork(5'000'000'000ull)) {
                        return RHITestResult::fail(std::string(c.label) + ": execution failed");
                    }
                    auto* buffer = executor.outputResource("Readback.data")->buffer;
                    buffer->invalidate();
                    const auto* data = static_cast<const uint32_t*>(buffer->map());
                    if (!data) { return RHITestResult::fail("Readback mapping failed"); }
                    std::vector<uint32_t> values(data, data + buffer->desc().size / 4);
                    buffer->unmap();
                    if (values[header - 1] != 0u) {
                        return RHITestResult::fail(std::string(c.label) + ": invalid task/pixel bounds detected");
                    }
                    const uint32_t phase = values[header - 2];
                    std::vector<uint32_t> expectedCounts(c.bins, 0u);
                    for (uint32_t pixel = 0; pixel < width * height; ++pixel) {
                        const uint32_t kind = pixel % (c.materials + 5u);
                        const uint32_t source = (((kind * 17u) % c.materials) * 73u) % c.materials;
                        const uint32_t expected = (kind < c.materials && width != 8u) ? 1u + (source + phase) % (c.bins - 1u) : 0u;
                        const uint32_t offset = header + pixel * 3u;
                        if (values[offset] != expected || values[offset + 1u] != 1u || values[offset + 2u] != 32u) {
                            return RHITestResult::fail(std::string(c.label) + " pixel=" + std::to_string(pixel) +
                                " expected=" + std::to_string(expected) + " actual=" + std::to_string(values[offset]) +
                                " writes=" + std::to_string(values[offset + 1u]));
                        }
                        if (c.expectPixelMode) {
                            ++expectedCounts[expected];
                        }
                    }
                    if (!c.expectPixelMode) {
                        std::vector<std::vector<uint32_t>> tileBins(size_t(columns) * rows);
                        for (uint32_t pixel = 0; pixel < width * height; ++pixel) {
                            const uint32_t kind = pixel % (c.materials + 5u);
                            const uint32_t source = (((kind * 17u) % c.materials) * 73u) % c.materials;
                            const uint32_t expected = (kind < c.materials && width != 8u) ? 1u + (source + phase) % (c.bins - 1u) : 0u;
                            const uint32_t tile = (pixel / width / 4u) * columns + (pixel % width / 8u);
                            auto& list = tileBins[tile];
                            if (std::find(list.begin(), list.end(), expected) == list.end()) {
                                list.push_back(expected);
                                ++expectedCounts[expected];
                            }
                        }
                    }
                    uint32_t runningOffset = 0u;
                    for (uint32_t bin = 0; bin < c.bins; ++bin) {
                        const uint32_t actualOffset = values[bin * 5u];
                        const uint32_t actualCount = values[bin * 5u + 1u];
                        const uint32_t expectedGroups = c.expectPixelMode ? (expectedCounts[bin] + 31u) / 32u : expectedCounts[bin];
                        const uint32_t expectedOffset = c.directOffsets ? bin * columns * rows : runningOffset;
                        if (actualOffset != expectedOffset || actualCount != expectedCounts[bin] ||
                            values[bin * 5u + 2u] != std::min(expectedGroups, 65535u) ||
                            values[bin * 5u + 3u] != (expectedGroups + 65534u) / 65535u ||
                            values[bin * 5u + 4u] != 1u) {
                            return RHITestResult::fail(std::string(c.label) + " bin=" + std::to_string(bin) +
                                " offset/count/args mismatch: actualCount=" + std::to_string(actualCount) +
                                " expectedCount=" + std::to_string(expectedCounts[bin]));
                        }
                        runningOffset += actualCount;
                    }
                }
            }
        }
        return RHITestResult::pass("Dynamic 64/65/128/520-bin dual-mode Tile & ScalarizedPixel classification, parallel prefix sum, LDS overflow (>512) and indirect dispatch verified");
    }
};
METALLIC_REGISTER_RHI_TEST(DynamicDualModeBinningTest);

class MaterialBinningDGCProbePass final : public render::UnsafePass {
public:
    MaterialBinningDGCProbePass(uint32_t binCount, uint32_t uniquePipelineCount,
        render::MaterialBinningMode mode, bool useDgc)
        : binCount_(binCount), uniquePipelineCount_(uniquePipelineCount), mode_(mode), useDgc_(useDgc) {}

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext& context) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureInput("visibility").sampledRead();
        for (const char* name : {"records", "groups", "instances", "materials", "shadingMaterials"}) {
            reflection.addBufferInput(name).shaderRead();
        }
        reflection.addBufferOutput("data").buffer(
            (uint64_t(context.width) * context.height * 3 + binCount_ * 5 + 2) * 4, 4).storageReadWrite();
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        using namespace render;
        device_ = context.device;
        const ComputeResourceBindingDesc bindings[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, bins)},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, tiles)},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, arguments)},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, output)},
        };
        const std::string binCountStr = std::to_string(binCount_);
        const bool pixelMode = mode_ == MaterialBinningMode::ScalarizedPixel ||
            (mode_ == MaterialBinningMode::Auto && binCount_ > kMaterialBinPixelModeAutoThreshold);
        const SlangMacroDefine resetDefines[] = {
            {"PROBE_BIN_COUNT", binCountStr.c_str()},
            {"PROBE_PIXEL_MODE", pixelMode ? "1" : "0"},
        };
        ShaderCompileResult resetShader;
        if (auto r = compileSlangShaderToSpirv({
                .moduleName = "MaterialBinningProbe",
                .entryPointName = "materialReadbackResetMain",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders",
                .macroDefines = resetDefines,
            }, resetShader.diagnostics).transform([&](auto v) { resetShader = std::move(v); }); !r) {
            log = resetShader.diagnostics;
            return r;
        }
        if (auto r = initializeResourceKernel(*device_, {
                .spirv = resetShader.spirv,
                .pushConstantSize = 16,
                .bindings = bindings,
                .requiresRayQuery = false,
                .resourceParameterSize = sizeof(metallic::tests::MaterialBinningProbeResources),
                .rootTransport = ParameterTransport::DescriptorBuffer,
            }, resetKernel_, resetEncoder_, log); !r) { return r; }

        shadeKernels_.resize(uniquePipelineCount_);
        shadeEncoders_.resize(uniquePipelineCount_);
        for (uint32_t p = 0; p < uniquePipelineCount_; ++p) {
            const SlangMacroDefine shadeDefines[] = {
                {"PROBE_BIN_COUNT", binCountStr.c_str()},
                {"PROBE_PIXEL_MODE", pixelMode ? "1" : "0"},
                {"PROBE_ALTERNATE", (p & 1u) != 0u ? "1" : "0"},
            };
            ShaderCompileResult shader;
            if (auto r = compileSlangShaderToSpirv({
                    .moduleName = "MaterialBinningProbe",
                    .entryPointName = "materialIndirectProbeMain",
                    .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders",
                    .macroDefines = shadeDefines,
                }, shader.diagnostics).transform([&](auto v) { shader = std::move(v); }); !r) {
                log = shader.diagnostics;
                return r;
            }
            if (auto r = initializeResourceKernel(*device_, {
                    .spirv = shader.spirv,
                    .pushConstantSize = 16,
                    .bindings = bindings,
                    .requiresRayQuery = false,
                    .resourceParameterSize = sizeof(metallic::tests::MaterialBinningProbeResources),
                    .rootTransport = ParameterTransport::DescriptorBuffer,
                    .indirectBindable = useDgc_,
                }, shadeKernels_[p], shadeEncoders_[p], log); !r) { return r; }
        }
        return {};
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        using namespace render;
        auto& commands = context.commandBuffer();
        const uint32_t phase = uint32_t(context.frameIndex() % 4);
        auto* shadingMaterials = context.inputBuffer("shadingMaterials").buffer();
        const uint32_t matCount = uint32_t(shadingMaterials->desc().size / sizeof(SceneMaterialData));
        // Leave half the bins intentionally empty to exercise GPU empty-bin compaction.
        const uint32_t activeBins = std::max<uint32_t>(2u, binCount_ / 2u);
        std::vector<uint32_t> mapping(matCount);
        for (uint32_t i = 0; i < matCount; ++i) {
            mapping[i] = 1u + ((i + phase) % (activeBins - 1u)) * 2u;
            if (mapping[i] >= binCount_) { mapping[i] = binCount_ - 1u; }
        }
        MaterialBinningResult bins;
        std::string log;
        auto binRes = binning_.record(*device_, commands, {
            .visibility = context.inputTexture("visibility").view(),
            .streamRecords = context.inputBuffer("records").buffer(),
            .streamGroups = context.inputBuffer("groups").buffer(),
            .instances = context.inputBuffer("instances").buffer(),
            .materials = context.inputBuffer("materials").buffer(),
            .shadingMaterials = shadingMaterials,
            .shadingMaterialCount = matCount,
            .width = context.width(),
            .height = context.height(),
            .materialProgramBins = mapping,
            .programBinCount = binCount_,
            .mode = mode_,
        }, log);
        if (!binRes) { return makeError(binRes.error()); }
        bins = *binRes;

        uint32_t push[]{context.width(), context.height(), binCount_, phase};
        const ComputeDispatchBinding bindings[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, bins), .buffer = bins.bins},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, tiles), .buffer = bins.tiles},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, arguments), .buffer = bins.arguments},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::MaterialBinningProbeResources, output), .buffer = context.outputBuffer("data").buffer()},
        };
        BufferBarrierDesc argumentBarrier{
            .buffer = bins.arguments,
            .before = {PipelineStageBits::DrawIndirect, AccessBits::IndirectRead},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
        };
        if (auto r = commands.synchronize({.buffers = {&argumentBarrier, 1}}); !r) { return r; }
        const uint32_t resetGroups = (std::max(push[0] * push[1], binCount_) + 63u) / 64u;
        if (auto r = dispatchResources(resetKernel_, resetEncoder_, {
                .commandBuffer = &commands, .bindings = bindings, .pushData = push, .pushDataSize = sizeof(push),
                .groupCountX = std::min(resetGroups, 65535u), .groupCountY = (resetGroups + 65534u) / 65535u}); !r) {
            return r;
        }
        const BufferBarrierDesc outputBarrier{
            .buffer = context.outputBuffer("data").buffer(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        };
        if (auto r = commands.synchronize({.buffers = {&outputBarrier, 1}}); !r) { return r; }
        if (!useDgc_) {
            std::swap(argumentBarrier.before, argumentBarrier.after);
            if (auto r = commands.synchronize({.buffers = {&argumentBarrier, 1}}); !r) { return r; }
        }
        std::vector<std::array<uint32_t, 4>> constants(binCount_);
        std::vector<ComputeIndirectDispatch> dispatches(binCount_);
        for (uint32_t bin = 0; bin < binCount_; ++bin) {
            constants[bin] = {push[0], push[1], binCount_, bin};
            const uint32_t pipeIdx = bin % uniquePipelineCount_;
            dispatches[bin] = {
                .pushData = constants[bin].data(),
                .argumentOffset = uint64_t(bin) * 12,
                .kernel = &shadeKernels_[pipeIdx],
                .encoder = &shadeEncoders_[pipeIdx],
            };
        }
        const ComputeDispatchDesc dispatchDesc{
            .commandBuffer = &commands,
            .bindings = bindings,
            .pushDataSize = sizeof(push),
            .indirectArguments = bins.arguments,
        };
        if (useDgc_) {
            return binning_.dispatchGenerated(*device_, commands, shadeKernels_[0], shadeEncoders_[0],
                dispatchDesc, dispatches, log);
        }
        return dispatchResources(shadeKernels_[0], shadeEncoders_[0], dispatchDesc, dispatches);
    }

private:
    uint32_t binCount_;
    uint32_t uniquePipelineCount_;
    render::MaterialBinningMode mode_;
    bool useDgc_;
    render::Device* device_ = nullptr;
    render::ComputeKernel resetKernel_;
    render::ComputeResourceEncoder resetEncoder_;
    std::vector<render::ComputeKernel> shadeKernels_;
    std::vector<render::ComputeResourceEncoder> shadeEncoders_;
    render::MaterialBinning binning_;
};

class MaterialBinningDGCTest final : public RHITest {
public:
    MaterialBinningDGCTest() { type = RHITestType::Rendering; name = "material_program_binning_dgc_dispatch"; }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        auto created = bench::createTestDevice(context, {.applicationName = "Material binning DGC",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true,
            .enableDeviceGeneratedCommands = true});
        if (hasError(created, Error::Unsupported)) { return RHITestResult::skip("Requires bindless descriptors"); }
        if (!created) { return RHITestResult::fail("DGC binning device failed"); }
        auto device = std::move(*created);
        if (!device->capabilities().computeSubgroupBallotArithmetic || device->capabilities().subgroupSize != 32) {
            return RHITestResult::skip("Requires native wave32");
        }
        if (!MaterialBinning::supportsDeviceGeneratedCommands(*device)) {
            return RHITestResult::skip("Requires VK_EXT_device_generated_commands compute pipeline binding");
        }

        // Verify Auto / On / Off DGC policy contract across boundary bin counts.
        static_assert(kMaterialBinDGCAutoThreshold == 32u);
        if (shouldUseMaterialBinningDGC(128u, MaterialDGCMode::Auto, false) ||
            shouldUseMaterialBinningDGC(128u, MaterialDGCMode::On, false) ||
            shouldUseMaterialBinningDGC(1u, MaterialDGCMode::On, true) ||
            shouldUseMaterialBinningDGC(0u, MaterialDGCMode::Auto, true) ||
            shouldUseMaterialBinningDGC(2u, MaterialDGCMode::Off, true) ||
            shouldUseMaterialBinningDGC(32u, MaterialDGCMode::Off, true) ||
            shouldUseMaterialBinningDGC(128u, MaterialDGCMode::Off, true) ||
            shouldUseMaterialBinningDGC(2u, MaterialDGCMode::Auto, true) ||
            shouldUseMaterialBinningDGC(16u, MaterialDGCMode::Auto, true) ||
            shouldUseMaterialBinningDGC(kMaterialBinDGCAutoThreshold - 1u, MaterialDGCMode::Auto, true) ||
            !shouldUseMaterialBinningDGC(kMaterialBinDGCAutoThreshold, MaterialDGCMode::Auto, true) ||
            !shouldUseMaterialBinningDGC(128u, MaterialDGCMode::Auto, true) ||
            !shouldUseMaterialBinningDGC(2u, MaterialDGCMode::On, true) ||
            !shouldUseMaterialBinningDGC(3u, MaterialDGCMode::On, true)) {
            return RHITestResult::fail("MaterialDGCMode Auto/On/Off threshold policy mismatch");
        }

        constexpr uint32_t kMaterials = 257;
        struct PolicyCase {
            uint32_t bins;
            MaterialBinningMode binMode;
            MaterialDGCMode dgcMode;
        };
        const PolicyCase cases[] = {
            {5u, MaterialBinningMode::Tile, MaterialDGCMode::On},
            {kMaterialBinDGCAutoThreshold - 1u, MaterialBinningMode::Tile, MaterialDGCMode::Auto},
            {kMaterialBinDGCAutoThreshold, MaterialBinningMode::Tile, MaterialDGCMode::Auto},
            {128u, MaterialBinningMode::Tile, MaterialDGCMode::Auto},
            {128u, MaterialBinningMode::ScalarizedPixel, MaterialDGCMode::Auto},
            {64u, MaterialBinningMode::Tile, MaterialDGCMode::Off},
        };
        for (const auto& c : cases) {
            const uint32_t kBins = c.bins;
            constexpr uint32_t kPipelines = 4;
            const bool resolvedDgc = shouldUseMaterialBinningDGC(kBins, c.dgcMode, true);
            std::array<std::vector<uint32_t>, 2> readbacks;
            for (uint32_t arm = 0; arm < 2u; ++arm) {
                const bool useDgc = arm == 1u ? resolvedDgc : false;
                registerRenderGraphPassType("DGCBinFixture", "DGC fixture", [=] {
                    return std::make_unique<MaterialBinningProbePass>(true, false, kMaterials);
                });
                registerRenderGraphPassType("DGCBinProbe", "DGC probe", [=] {
                    return std::make_unique<MaterialBinningDGCProbePass>(kBins, kPipelines, c.binMode, useDgc);
                });
                registerRenderGraphPassType("DGCBinReadback", "DGC readback", [=] {
                    return std::make_unique<MaterialBinningReadbackPass>(kBins);
                });
                RenderGraph graph;
                graph.addNode("DGCBinFixture", "Fixture");
                graph.addNode("DGCBinProbe", "Probe");
                for (const char* field : {"visibility", "records", "groups", "instances", "materials", "shadingMaterials"}) {
                    graph.addEdge(std::string("Fixture.") + field, std::string("Probe.") + field);
                }
                graph.addNode("DGCBinReadback", "Readback");
                graph.addEdge("Probe.data", "Readback.source");
                graph.markOutput("Readback.data");

                RenderGraphExecutor executor;
                std::string log;
                if (!executor.compile(*device, graph, 193, 157, log)) { return RHITestResult::fail(log); }
                for (uint32_t frame = 0; frame < 4u; ++frame) {
                    auto exec = executor.execute({.graphicsQueue = device->getQueue(QueueType::Graphics)});
                    if (!exec || !executor.waitForSubmittedWork(5'000'000'000ull)) {
                        return RHITestResult::fail(std::string(useDgc ? "DGC" : "Loop") + " execution failed");
                    }
                    if (frame == 3u) {
                        auto* buffer = executor.outputResource("Readback.data")->buffer;
                        buffer->invalidate();
                        const auto* data = static_cast<const uint32_t*>(buffer->map());
                        if (!data) { return RHITestResult::fail("DGC readback map failed"); }
                        readbacks[arm].assign(data, data + buffer->desc().size / 4);
                        buffer->unmap();
                    }
                }
            }
            if (readbacks[0] != readbacks[1]) {
                return RHITestResult::fail("DGC policy readback differed from indirect dispatch batch for bins=" + std::to_string(kBins));
            }
            const uint32_t header = kBins * 5u + 2u;
            if (readbacks[1][header - 1u] != 0u) {
                return RHITestResult::fail("DGC dispatch recorded out-of-bounds pixel/tile error");
            }
            for (uint32_t pixel = 0; pixel < 193u * 157u; ++pixel) {
                const uint32_t offset = header + pixel * 3u;
                const uint32_t bin = readbacks[1][offset];
                const uint32_t writes = readbacks[1][offset + 1u];
                const uint32_t tag = readbacks[1][offset + 2u];
                const uint32_t expectedTag = ((bin % kPipelines) & 1u) != 0u ? 132u : 32u;
                if (bin >= kBins || writes != 1u || tag != expectedTag) {
                    return RHITestResult::fail("DGC pipeline switching/shading mismatch at pixel=" + std::to_string(pixel));
                }
            }
        }
        return RHITestResult::pass("MaterialDGCMode Auto(>=32)/On/Off policy and 5/31/32/64/128-bin DGC ExecutionSet + Preprocess/Execute match indirect loop bit-for-bit in Tile & ScalarizedPixel modes");
    }
};
METALLIC_REGISTER_RHI_TEST(MaterialBinningDGCTest);

} // namespace
} // namespace metallic::tests
