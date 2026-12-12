#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "../../Shaders/Interop/MeshletStreamBLAS.h"
#include "TestResourceParameters.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "RHITest.h"
#include "harness/Fixtures.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanNative.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/PostProcessParameters.h"
#include "Runtime/Render/Core/LightingKernelParameters.h"
#include "Runtime/Render/Core/RTXDIPostProcessParameters.h"
#include "Runtime/Render/Core/PathTraceStageParameters.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Core/NamedComputeParameters.h"
#include "Runtime/Render/Material/SceneMaterialData.h"
#include "Runtime/Render/Environment/CelestialLighting.h"
#include "Runtime/Render/Environment/AtmosphereKernelParameters.h"

#include <array>
#include <bit>
#include <cstring>
#include <thread>
#include <map>
#include <cstdlib>
#include <filesystem>

namespace metallic::tests {
namespace {

#define REG_REQUIRE(expression) do { \
    const render::Result<> result = (expression); \
    if (!result) { return RHITestResult::fail(std::string(#expression) + ": " + toString(result)); } \
} while (false)
#define REG_CHECK(expression) do { \
    if (!(expression)) { return RHITestResult::fail(#expression); } \
} while (false)

constexpr uint64_t kABI = 0x5245475000000001ull;
struct ProbeParams {
    render::ShaderBuffer source, output;
    uint32_t add, index;
};
static_assert(sizeof(ProbeParams) == 16 && offsetof(ProbeParams, add) == 8);

render::Result<> makeBuffer(render::Device& device, std::unique_ptr<render::Buffer>& buffer, uint32_t value = 0)
{
    auto result = device.createBuffer({.size = 64, .structureStride = 4,
        .usage = render::BufferUsageBits::Storage | render::BufferUsageBits::Indirect,
        .memoryLocation = render::MemoryLocation::HostReadback,
        .queueAccess = render::QueueAccessBits::Graphics | render::QueueAccessBits::Compute}).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
    if (!result) { return result; }
    void* mapped = buffer->map();
    if (!mapped) { return render::makeError(render::Error::Failure); }
    std::memset(mapped, 0, 64);
    std::memcpy(mapped, &value, 4);
    buffer->flush();
    buffer->unmap();
    return {};
}

render::Result<> validateShaderSpan(render::Device& device, const render::BufferSlice& slice,
    uint32_t stride, uint32_t alignment)
{
    auto registry = render::ResourceRegistry::forDevice(device);
    if (!registry) { return render::makeError(registry.error()); }
    render::ParameterWriter writer(device, **registry);
    (void)writer.bufferSpan(slice, stride, alignment);
    return writer.status();
}

struct Commands {
    render::RenderFrameContext frame;
    std::unique_ptr<render::CommandPool> pool;
    std::unique_ptr<render::CommandBuffer> commands;
    ~Commands()
    {
        if (frame.completion().isSubmitted()) { (void)frame.wait(); }
        if (pool) { (void)pool->reset(); }
        (void)frame.reset();
    }
    render::Result<> initialize(render::Device& device, render::Queue& queue)
    {
        auto result = device.createCommandPool(queue).transform([&](auto rhiValue) { pool = std::move(rhiValue); });
        return result ? pool->createCommandBuffer().transform([&](auto rhiValue) { commands = std::move(rhiValue); }) : result;
    }
    render::Result<> begin(uint64_t index)
    {
        auto result = frame.begin(index);
        if (result) { result = pool->reset(); }
        return result ? commands->begin(frame.submissionContext()) : result;
    }
    render::Result<> submit(render::QueueSubmissionTracker& tracker, render::Semaphore& gate)
    {
        auto result = commands->end();
        if (!result) { return result; }
        render::CommandBuffer* buffers[] = {commands.get()};
        render::SemaphoreSubmitDesc wait{.semaphore = &gate, .value = 1};
        return tracker.submit({
            .waitSemaphores = {&wait, 1},
            .commandBuffers = {buffers, 1},
        }, frame);
    }
};

struct Drain {
    render::Queue& queue;
    render::Semaphore& gate;
    ~Drain()
    {
        if (gate.currentValue() < 1) { (void)gate.signal(1); }
        (void)queue.waitIdle();
    }
};

render::Result<> makeKernel(render::Device& device, render::ComputeKernel& kernel, std::string& log,
    render::SlangDescriptorHeapMode mode = render::SlangDescriptorHeapMode::Default,
    render::ParameterTransport transport = render::ParameterTransport::DescriptorBuffer)
{
    const render::SlangMacroDefine defines[] = {{"INLINE_PARAMETERS", transport == render::ParameterTransport::InlinePush ? "1" : "0"}};
    render::ShaderCompileResult shader;
    auto result = render::compileSlangShaderToSpirv({.moduleName = "RegistryProbe",
        .entryPointName = "registryProbeMain", .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders",
        .macroDefines = defines, .descriptorHeapMode = mode}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); });
    if (!result) { log = shader.diagnostics; return result; }
    for (size_t word = 5; word < shader.spirv.size();) {
        const uint32_t count = shader.spirv[word] >> 16, opcode = shader.spirv[word] & 0xffff;
        if (!count || count > shader.spirv.size() - word ||
            (opcode == 17 && count == 2 && shader.spirv[word + 1] == 5347)) {
            log = "Ordinary resource/parameter access must not require PhysicalStorageBufferAddresses";
            return render::makeError(render::Error::Failure);
        }
        word += count;
    }
    return kernel.initialize(device, {.spirv = shader.spirv, .parameters = render::parameterAbi<ProbeParams>(kABI, transport)}, log);
}

// Inspect emitted layout, including fields unused by a particular entry point.
// Sharing declarations alone cannot detect a CPU/Slang packing disagreement.
class PostProcessParameterLayoutTest : public RHITest {
public:
    PostProcessParameterLayoutTest() { type = RHITestType::Resource; name = "post_process_parameter_spirv_layout"; }
    uint32_t category = 0;
    RHITestResult run(RHITestContext&) override
    {
        using namespace render;
#define FIELD(Type, Member) uint32_t(offsetof(Type, Member))
        struct Layout {
            const char* name;
            std::vector<uint32_t> offsets;
        };
        const Layout layouts[] = {
            {"Metallic.FinalBlitParams", {FIELD(FinalBlitParams, output), FIELD(FinalBlitParams, source),
                FIELD(FinalBlitParams, lut), FIELD(FinalBlitParams, lutSampler), FIELD(FinalBlitParams, display), FIELD(FinalBlitParams, padding)}},
            {"Metallic.SliderDebugParams", {FIELD(SliderDebugParams, sourceA), FIELD(SliderDebugParams, sourceB),
                FIELD(SliderDebugParams, output), FIELD(SliderDebugParams, display), FIELD(SliderDebugParams, padding)}},
            {"Metallic.AutoExposureParams", {FIELD(AutoExposureParams, source), FIELD(AutoExposureParams, output),
                FIELD(AutoExposureParams, histogram), FIELD(AutoExposureParams, history), FIELD(AutoExposureParams, exposure),
                FIELD(AutoExposureParams, display), FIELD(AutoExposureParams, savedProbeExposure)}},
            {"Metallic.ColorGradingLUTParams", {FIELD(ColorGradingLUTParams, output), FIELD(ColorGradingLUTParams, custom0),
                FIELD(ColorGradingLUTParams, custom1), FIELD(ColorGradingLUTParams, custom2), FIELD(ColorGradingLUTParams, custom3),
                FIELD(ColorGradingLUTParams, reach), FIELD(ColorGradingLUTParams, gamut), FIELD(ColorGradingLUTParams, gammaTable),
                FIELD(ColorGradingLUTParams, sampler), FIELD(ColorGradingLUTParams, padding0), FIELD(ColorGradingLUTParams, padding1),
                FIELD(ColorGradingLUTParams, padding2),
                FIELD(ColorGradingLUTParams, display)}},
            {"Metallic.ClusterLightGridBuildParams", {FIELD(ClusterLightGridBuildParams, grid), FIELD(ClusterLightGridBuildParams, lights),
                FIELD(ClusterLightGridBuildParams, candidates), FIELD(ClusterLightGridBuildParams, cells), FIELD(ClusterLightGridBuildParams, indices)}},
            {"Metallic.LightGridDebugParams", {FIELD(LightGridDebugParams, grid), FIELD(LightGridDebugParams, cells),
                FIELD(LightGridDebugParams, output), FIELD(LightGridDebugParams, settings)}},
            {"Metallic.PrepareLightsPdfParams", {FIELD(PrepareLightsPdfParams, environment), FIELD(PrepareLightsPdfParams, sourceMip),
                FIELD(PrepareLightsPdfParams, destinationMip), FIELD(PrepareLightsPdfParams, lights),
                FIELD(PrepareLightsPdfParams, settings), FIELD(PrepareLightsPdfParams, rectLights)}},
            {"Metallic.BuildReGIRParams", {FIELD(BuildReGIRParams, localLightPdf), FIELD(BuildReGIRParams, output),
                FIELD(BuildReGIRParams, lights), FIELD(BuildReGIRParams, padding0), FIELD(BuildReGIRParams, settings),
                FIELD(BuildReGIRParams, rectLights)}},
            {"Metallic.EnvironmentLightingPrecomputeParams", {FIELD(EnvironmentLightingPrecomputeParams, radiance),
                FIELD(EnvironmentLightingPrecomputeParams, partials), FIELD(EnvironmentLightingPrecomputeParams, coefficients),
                FIELD(EnvironmentLightingPrecomputeParams, specular), FIELD(EnvironmentLightingPrecomputeParams, settings)}},
            {"Metallic.RTXDIConfidenceParams", {FIELD(RTXDIConfidenceParams, noisyDiffuse), FIELD(RTXDIConfidenceParams, noisySpecular),
                FIELD(RTXDIConfidenceParams, baseColorMetalness), FIELD(RTXDIConfidenceParams, motionVectors),
                FIELD(RTXDIConfidenceParams, previousLuminance), FIELD(RTXDIConfidenceParams, currentLuminance),
                FIELD(RTXDIConfidenceParams, gradientA), FIELD(RTXDIConfidenceParams, gradientB),
                FIELD(RTXDIConfidenceParams, previousDiffuseConfidence), FIELD(RTXDIConfidenceParams, previousSpecularConfidence),
                FIELD(RTXDIConfidenceParams, diffuseConfidence), FIELD(RTXDIConfidenceParams, specularConfidence),
                FIELD(RTXDIConfidenceParams, currentDiffuseConfidence), FIELD(RTXDIConfidenceParams, currentSpecularConfidence),
                FIELD(RTXDIConfidenceParams, emissive), FIELD(RTXDIConfidenceParams, settings)}},
            {"Metallic.RTXDICompositeParams", {FIELD(RTXDICompositeParams, denoisedDiffuse), FIELD(RTXDICompositeParams, denoisedSpecular),
                FIELD(RTXDICompositeParams, baseColorMetalness), FIELD(RTXDICompositeParams, emissive),
                FIELD(RTXDICompositeParams, output), FIELD(RTXDICompositeParams, settings)}},
            {"Metallic.SharcMaintenanceParams", {FIELD(SharcMaintenanceParams, hashEntries), FIELD(SharcMaintenanceParams, accumulation),
                FIELD(SharcMaintenanceParams, resolved), FIELD(SharcMaintenanceParams, geometryChanges),
                FIELD(SharcMaintenanceParams, settings)}},
        };
#undef FIELD
        struct Program { const char* module; const char* entry; uint32_t layout; };
        const Program programs[] = {
            {"Features/PostProcess/FinalBlit", "finalBlitMain", 0},
            {"Features/PostProcess/FinalBlit", "finalBlitUvMain", 0},
            {"Features/Debug/SliderDebug", "sliderDebugMain", 1},
            {"Features/Debug/SliderDebug", "sliderDebugOverlayMain", 1},
            {"Features/PostProcess/AutoExposure", "autoExposureHistogramMain", 2},
            {"Features/PostProcess/AutoExposure", "autoExposureReducePartialMain", 2},
            {"Features/PostProcess/AutoExposure", "autoExposureReduceMain", 2},
            {"Features/PostProcess/AutoExposure", "autoExposureApplyMain", 2},
            {"Features/PostProcess/ColorGradingLUT", "composeColorGradingLUT", 3},
            {"Features/Lighting/ClusterLightGrid", "clusterLightGridMain", 4},
            {"Features/Debug/LightGridDebug", "lightGridDebugMain", 5},
            {"Features/Lighting/PrepareLightsPdf", "prepareLightsPdfMain", 6},
            {"Features/Lighting/BuildReGIR", "buildReGIRMain", 7},
            {"Features/Environment/EnvironmentLightingPrecompute", "environmentLightingPrecomputeMain", 8},
            {"Features/ReSTIR/RTXDIConfidence", "rtxdiConfidenceMain", 9},
            {"Features/ReSTIR/RTXDIComposite", "rtxdiCompositeMain", 10},
            {"Features/PathTracing/SceneSharcMaintenance", "sharcClearMain", 11},
            {"Features/PathTracing/SceneSharcMaintenance", "sharcResolveMain", 11},
        };
        for (auto mode : {SlangDescriptorHeapMode::Mapped, SlangDescriptorHeapMode::Native}) {
            for (const auto& program : programs) {
                if ((program.layout >= 11 ? 3u : program.layout >= 9 ? 2u : program.layout >= 4 ? 1u : 0u) != category) { continue; }
                const SlangMacroDefine defines[] = {{"FINAL_USE_LUT", "1"}};
                std::string log;
                auto shader = compileSlangShaderToSpirv({.moduleName = program.module, .entryPointName = program.entry,
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = defines, .descriptorHeapMode = mode}, log);
                if (!shader) { return RHITestResult::fail(log); }
                // Raw Load<T> removes storage decorations from the value type.
                // Keep compiling the real LUT entry above; use the exact shared
                // type in a storage-layout probe, plus the LUT pixel GPU test.
                if (program.layout == 3) {
                    shader = compileSlangShaderToSpirv({.moduleName = "ColorGradingParameterLayout",
                        .entryPointName = "main", .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders",
                        .descriptorHeapMode = mode}, log);
                    if (!shader) { return RHITestResult::fail(log); }
                }
                const auto& layout = layouts[program.layout];
                std::vector<uint32_t> ids;
                std::map<uint32_t, std::map<uint32_t, uint32_t>> offsets;
                const auto& words = shader->spirv;
                for (size_t i = 5; i < words.size();) {
                    const uint32_t count = words[i] >> 16, opcode = words[i] & 0xffff;
                    REG_CHECK(count && count <= words.size() - i);
                    if (opcode == 5 && count >= 3) { // OpName
                        const char* bytes = reinterpret_cast<const char*>(&words[i + 2]);
                        const size_t capacity = (count - 2) * sizeof(uint32_t);
                        const void* terminator = std::memchr(bytes, 0, capacity);
                        REG_CHECK(terminator);
                        const std::string_view name(bytes, static_cast<const char*>(terminator) - bytes);
                        if (name == layout.name || name.starts_with(std::string(layout.name) + "_")) {
                            ids.push_back(words[i + 1]);
                        }
                    } else if (opcode == 72 && count == 5 && words[i + 3] == 35) { // OpMemberDecorate Offset
                        offsets[words[i + 1]][words[i + 2]] = words[i + 4];
                    }
                    i += count;
                }
                bool matched = false;
                for (const auto id : ids) {
                    const auto& members = offsets[id];
                    if (members.size() != layout.offsets.size()) { continue; }
                    bool correct = true;
                    for (uint32_t i = 0; i < layout.offsets.size(); ++i) {
                        const auto member = members.find(i);
                        correct &= member != members.end() && member->second == layout.offsets[i];
                    }
                    matched |= correct;
                }
                if (!matched) { return RHITestResult::fail(std::string(program.entry) + ": C++/SPIR-V parameter offsets disagree"); }
                bool sharedHeader = false;
                for (const auto& dependency : shader->dependencies) {
                    sharedHeader |= dependency.ends_with(category == 3 ? "PathTraceStageParameters.h" : category == 2 ? "RTXDIPostProcessParameters.h" : category == 1 ? "LightingKernelParameters.h" : "PostProcessParameters.h");
                }
                REG_CHECK(sharedHeader); // Layout edits must invalidate the shader cache.
            }
        }
        return RHITestResult::pass("Mapped/native offsets and shared header cache dependency");
    }
};
METALLIC_REGISTER_RHI_TEST(PostProcessParameterLayoutTest);

class LightingParameterLayoutTest final : public PostProcessParameterLayoutTest {
public:
    LightingParameterLayoutTest() { category = 1; name = "lighting_parameter_spirv_layout"; }
};
METALLIC_REGISTER_RHI_TEST(LightingParameterLayoutTest);

class RTXDIParameterLayoutTest final : public PostProcessParameterLayoutTest {
public:
    RTXDIParameterLayoutTest() { category = 2; name = "rtxdi_parameter_spirv_layout"; }
};
METALLIC_REGISTER_RHI_TEST(RTXDIParameterLayoutTest);

class PathTraceStageParameterLayoutTest final : public PostProcessParameterLayoutTest {
public:
    PathTraceStageParameterLayoutTest() { category = 3; name = "path_trace_stage_parameter_spirv_layout"; }
};
METALLIC_REGISTER_RHI_TEST(PathTraceStageParameterLayoutTest);

class SharcTypedMaintenanceTest final : public RHITest {
public:
    SharcTypedMaintenanceTest() { type = RHITestType::Resource; name = "sharc_typed_maintenance_bounds_and_eviction"; }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        bench::TestDevice device;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "SHaRC typed stages",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}, true)
            .transform([&](auto value) { device = std::move(value); }));
        auto& queue = *device->getQueue(QueueType::Graphics);
        auto registry = metallic::render::ResourceRegistry::forDevice(*device);
        REG_CHECK(registry);
        QueueSubmissionTracker tracker;
        REG_REQUIRE(tracker.initialize(*device, queue));
        // No legacy cacheParams buffer is provided. The inline entry count and
        // stale threshold must control both kernels, including the tail lanes.
        for (uint32_t testCase = 0; testCase < 5; ++testCase) {
            const bool clear = testCase == 0 || testCase >= 3;
            ComputeKernel kernel;
            std::string log;
            auto shader = compileSlangShaderToSpirv({.moduleName = "Features/PathTracing/SceneSharcMaintenance",
                .entryPointName = clear ? "sharcClearMain" : "sharcResolveMain",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, log);
            if (!shader) { return RHITestResult::fail(log); }
            REG_REQUIRE(kernel.initialize(*device, {.spirv = shader->spirv,
                .parameters = parameterAbi<SharcMaintenanceParams>(kSharcMaintenanceABI, ParameterTransport::InlinePush)}, log));
            std::array<std::unique_ptr<Buffer>, 3> buffers;
            std::array<std::vector<uint32_t>, 3> initial;
            for (uint32_t b = 0; b < 3; ++b) {
                const uint32_t words = b == 0 ? 2 : 4;
                initial[b].resize(32 * words, clear ? 0xffffffffu : 0u);
                if (!clear) {
                    for (uint32_t entry = 0; entry < 32; ++entry) {
                        if (b == 0) { initial[b][entry * words] = 1; }
                        // SharcPackedData.sampleData: seven stale frames.
                        if (b == 2) { initial[b][entry * words + 2] = 7u << 16; }
                    }
                }
                REG_REQUIRE(device->createBuffer({.size = initial[b].size() * sizeof(uint32_t),
                    .structureStride = words * sizeof(uint32_t), .usage = BufferUsageBits::Storage,
                    .memoryLocation = MemoryLocation::HostReadback})
                    .transform([&](auto value) { buffers[b] = std::move(value); }));
                void* mapped = buffers[b]->map();
                REG_CHECK(mapped);
                std::memcpy(mapped, initial[b].data(), initial[b].size() * sizeof(uint32_t));
                buffers[b]->flush();
                buffers[b]->unmap();
            }
            Commands recording;
            std::unique_ptr<Buffer> geometryChanges;
            REG_REQUIRE(device->createBuffer({.size = 24 * sizeof(uint32_t),
                .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload})
                .transform([&](auto value) { geometryChanges = std::move(value); }));
            auto* changed = static_cast<uint32_t*>(geometryChanges->map());
            REG_CHECK(changed);
            std::fill_n(changed, 24, 0u);
            changed[METALLIC_STREAM_BLAS_SEMANTIC_CHANGE_WORD] = testCase == 3 ? 1u : 0u;
            // Rebuilding/repacking identical geometry must preserve SHaRC.
            // Only the final TLAS semantic publication signal invalidates it.
            if (testCase == 4) { changed[1] = changed[16] = changed[23] = 1u; }
            geometryChanges->flush();
            geometryChanges->unmap();
            REG_REQUIRE(recording.initialize(*device, queue));
            REG_REQUIRE(recording.begin(testCase));
            {
                ParameterWriter writer(*device, **registry, &recording.frame);
                SharcMaintenanceParams params{};
                params.hashEntries = writer.buffer(buffers[0].get());
                params.accumulation = writer.buffer(buffers[1].get());
                params.resolved = writer.buffer(buffers[2].get());
                params.geometryChanges = writer.buffer(geometryChanges.get());
                params.settings.forceClear = testCase == 0;
                params.settings.entriesNum = 17;
                params.settings.sceneScale = 1.0f;
                params.settings.accumulationFrameNum = 20;
                params.settings.staleFrameNumMax = testCase == 1 ? 8 : 9;
                auto encoded = writer.encode(params, kSharcMaintenanceABI, ParameterTransport::InlinePush);
                REG_CHECK(encoded);
                REG_REQUIRE(kernel.dispatch(*recording.commands, *encoded, 1));
            }
            const MemoryBarrierDesc hostRead{{PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                {PipelineStageBits::Host, AccessBits::HostRead}};
            REG_REQUIRE(recording.commands->synchronize({.memory = {&hostRead, 1}}));
            std::unique_ptr<Semaphore> gate;
            REG_REQUIRE(device->createSemaphore().transform([&](auto value) { gate = std::move(value); }));
            Drain drain{queue, *gate};
            REG_REQUIRE(recording.submit(tracker, *gate));
            kernel.clear(); // Submission owns the pipeline and immutable parameters.
            REG_REQUIRE(gate->signal(1));
            REG_REQUIRE(recording.frame.wait(5'000'000'000ull));
            for (uint32_t b = 0; b < 3; ++b) {
                const uint32_t words = b == 0 ? 2 : 4;
                auto expected = initial[b];
                for (uint32_t entry = 0; entry < 17; ++entry) {
                    if (testCase == 4) { continue; }
                    if (clear || testCase == 1) {
                        for (uint32_t word = 0; word < words; ++word) { expected[entry * words + word] = 0; }
                    } else if (b == 2) { expected[entry * words + 2] = (8u << 16) | 1u; }
                }
                buffers[b]->invalidate();
                void* mapped = buffers[b]->map();
                REG_CHECK(mapped);
                const bool equal = std::memcmp(mapped, expected.data(), expected.size() * sizeof(uint32_t)) == 0;
                buffers[b]->unmap();
                REG_CHECK(equal);
            }
        }
        REG_CHECK((*registry)->stats().parameterBytes == 0);
        return RHITestResult::pass("Clear/resolve respect bounds and stale thresholds; semantic cut changes clear cache while AS rebuild/publication alone preserves it");
    }
};
METALLIC_REGISTER_RHI_TEST(SharcTypedMaintenanceTest);

class RegistryIdentityTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"registry.identity.capacity.contract", "registry.descriptor.recycle.contract"}, bench::Layer::Core, "binding", "binding");
    }

    RegistryIdentityTest() { type = RHITestType::Resource; name = "registry_identity_capacity_and_views"; }
    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Registry identity", .enableValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true}).transform([&](auto rhiValue) { device = std::move(rhiValue); }));
        render::ResourceRegistry registry;
        REG_REQUIRE(registry.initialize(*device, {.maxSamplers = 2, .maxSampledImages = 3,
            .maxStorageImages = 1, .maxBuffers = 2}));
        std::unique_ptr<render::Buffer> a, b, c;
        REG_REQUIRE(makeBuffer(*device, a));
        REG_REQUIRE(makeBuffer(*device, b));
        REG_REQUIRE(makeBuffer(*device, c));
        render::ResourceLease aLease, bLease, duplicate, cLease;
        REG_REQUIRE(registry.storageBuffer(*a).transform([&](auto value) { aLease = std::move(value); }));
        REG_REQUIRE(registry.storageBuffer(*b).transform([&](auto value) { bLease = std::move(value); }));
        REG_REQUIRE(registry.storageBuffer(*b).transform([&](auto value) { duplicate = std::move(value); }));
        REG_CHECK(bLease.shaderValue() == duplicate.shaderValue());
        REG_CHECK(registry.stats().descriptorWrites == 2 && registry.stats().cacheHits == 1);
        std::weak_ptr<void> oldAllocation = a->retainAllocation();
        a.reset();
        REG_CHECK(!oldAllocation.expired());
        const auto exhausted = registry.storageBuffer(*c);
        REG_CHECK(render::hasError(exhausted, render::Error::OutOfMemory));
        REG_CHECK(!exhausted.has_value());
        const auto releasedIndex = aLease.shaderValue();
        aLease = {};
        REG_CHECK(oldAllocation.expired());
        REG_REQUIRE(registry.storageBuffer(*c).transform([&](auto value) { cLease = std::move(value); }));
        REG_CHECK(cLease.shaderValue() == releasedIndex);
        REG_CHECK(registry.stats().liveDescriptors == 2);

        std::unique_ptr<render::Texture> texture;
        std::unique_ptr<render::TextureView> first, second;
        REG_REQUIRE(device->createTexture({.usage = render::TextureUsageBits::Sampled | render::TextureUsageBits::Storage,
            .format = render::Format::RGBA8Unorm}).transform([&](auto rhiValue) { texture = std::move(rhiValue); }));
        REG_REQUIRE(device->createTextureView(*texture, {}).transform([&](auto rhiValue) { first = std::move(rhiValue); }));
        REG_REQUIRE(device->createTextureView(*texture, {.format = render::Format::RGBA8Unorm}).transform([&](auto rhiValue) { second = std::move(rhiValue); }));
        render::ResourceLease imageA, imageB, generalImage, storageImage;
        bool written = false;
        REG_REQUIRE(registry.sampledImage(*first, render::TextureLayout::ShaderRead, &written).transform([&](auto value) { imageA = std::move(value); }));
        REG_CHECK(written);
        REG_REQUIRE(registry.sampledImage(*second, render::TextureLayout::ShaderRead, &written).transform([&](auto value) { imageB = std::move(value); }));
        REG_CHECK(!written);
        REG_CHECK(imageA.shaderValue() == imageB.shaderValue());
        REG_REQUIRE(registry.sampledImage(*second, render::TextureLayout::General).transform([&](auto value) { generalImage = std::move(value); }));
        REG_CHECK(generalImage.shaderValue() != imageA.shaderValue());
        REG_REQUIRE(registry.storageImage(*second).transform([&](auto value) { storageImage = std::move(value); }));
        REG_CHECK(storageImage.kind() == render::ShaderResourceKind::StorageImage);
        // A one-layer array remains a different shader resource type from 2D.
        // Both views must retain distinct descriptor cache identities.
        std::unique_ptr<render::TextureView> arrayView;
        REG_REQUIRE(device->createTextureView(*texture, {.forceArray = true})
            .transform([&](auto value) { arrayView = std::move(value); }));
        render::ResourceLease arrayImage;
        REG_REQUIRE(registry.sampledImage(*arrayView, render::TextureLayout::ShaderRead)
            .transform([&](auto value) { arrayImage = std::move(value); }));
        REG_CHECK(arrayImage.shaderValue() != imageA.shaderValue());
        REG_CHECK(!render::vulkan::hasNativeImageView(*first) && !render::vulkan::hasNativeImageView(*second));
        std::weak_ptr<void> textureAllocation = first->retainTexture();
        texture.reset(); first.reset(); second.reset(); arrayView.reset();
        REG_CHECK(!textureAllocation.expired());
        imageA = {}; imageB = {}; generalImage = {}; storageImage = {}; arrayImage = {};
        REG_CHECK(textureAllocation.expired());
        registry.collect();
        REG_CHECK(registry.stats().liveDescriptors == 2);
        render::ResourceLease samplerA, samplerB;
        REG_REQUIRE(registry.sampler({}).transform([&](auto value) { samplerA = std::move(value); }));
        REG_REQUIRE(registry.sampler({}).transform([&](auto value) { samplerB = std::move(value); }));
        REG_CHECK(samplerA.shaderValue() == samplerB.shaderValue());

        render::ResourceRegistry other;
        REG_REQUIRE(other.initialize(*device, {.maxSamplers = 1, .maxSampledImages = 1,
            .maxStorageImages = 1, .maxBuffers = 1}));
        REG_CHECK(registry.owns(bLease) && !other.owns(bLease) && !registry.owns({}));
        render::RenderFrameContext frame;
        REG_REQUIRE(frame.begin(0));
        render::ParameterWriter writer(*device, frame, other);
        REG_CHECK(render::hasError(writer.use(bLease), render::Error::InvalidArgument));
        const auto invalid = writer.encode(ProbeParams{}, kABI);
        REG_CHECK(render::hasError(invalid, render::Error::InvalidArgument));
        render::ParameterWriter exhaustedRoot(*device, frame, registry);
        REG_CHECK(render::hasError(exhaustedRoot.encode(ProbeParams{}, kABI), render::Error::OutOfMemory));
        render::ParameterWriter staleWriter(*device, frame, registry);
        const auto encoded = staleWriter.encode(ProbeParams{}, kABI, render::ParameterTransport::InlinePush);
        REG_CHECK(encoded && encoded->valid());
        frame.cancel();
        REG_REQUIRE(frame.begin(1));
        const auto stale = staleWriter.encode(ProbeParams{}, kABI, render::ParameterTransport::InlinePush);
        REG_CHECK(render::hasError(stale, render::Error::InvalidArgument));
        REG_CHECK(encoded->valid()); // A failed encode cannot overwrite an earlier packet.
        frame.cancel();
        return RHITestResult::pass();
    }
};

class RegistrySubmissionTest : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"parameters.submission.lifetime.readback"}, bench::Layer::Core, "binding", "binding", {"readback.bin"});
    }

    explicit RegistrySubmissionTest(render::ParameterTransport transport = render::ParameterTransport::DescriptorBuffer)
        : transport_(transport)
    {
        type = RHITestType::Command;
        name = transport == render::ParameterTransport::InlinePush
            ? "registry_inline_submission_lifetime" : "registry_typed_submission_lifetime";
    }
    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Registry lifetime", .enableValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true}, true).transform([&](auto rhiValue) { device = std::move(rhiValue); }));
        auto& queue = *device->getQueue(render::QueueType::Graphics);
        std::shared_ptr<render::ResourceRegistry> registry, sameRegistry;
        REG_REQUIRE(metallic::render::ResourceRegistry::forDevice(*device).transform([&](auto rhiValue) { registry = std::move(rhiValue); }));
        REG_REQUIRE(metallic::render::ResourceRegistry::forDevice(*device).transform([&](auto rhiValue) { sameRegistry = std::move(rhiValue); }));
        REG_CHECK(registry == sameRegistry);
        render::ComputeKernel firstKernel, secondKernel;
        std::string log;
        REG_REQUIRE(makeKernel(*device, firstKernel, log, render::SlangDescriptorHeapMode::Default, transport_));
        REG_REQUIRE(makeKernel(*device, secondKernel, log, render::SlangDescriptorHeapMode::Default, transport_));
        std::unique_ptr<render::Buffer> source, output;
        REG_REQUIRE(makeBuffer(*device, source, 11));
        REG_REQUIRE(makeBuffer(*device, output));
        std::weak_ptr<void> oldAllocation = source->retainAllocation();
        render::QueueSubmissionTracker tracker;
        REG_REQUIRE(tracker.initialize(*device, queue));
        Commands first, second;
        REG_REQUIRE(first.initialize(*device, queue));
        REG_REQUIRE(second.initialize(*device, queue));
        std::unique_ptr<render::Semaphore> gate;
        REG_REQUIRE(device->createSemaphore().transform([&](auto rhiValue) { gate = std::move(rhiValue); }));
        Drain drain{queue, *gate};
        REG_REQUIRE(first.begin(0));
        render::EncodedParameters stale;
        {
            render::ParameterWriter writer(*device, first.frame, *registry);
            ProbeParams params{writer.buffer(source.get()), writer.buffer(output.get()), 100, 0};
            render::EncodedParameters encoded;
            REG_REQUIRE(writer.encode(params, kABI, transport_).transform([&](auto value) { encoded = std::move(value); }));
            if (transport_ == render::ParameterTransport::InlinePush) {
                REG_CHECK(encoded.root().count == 0 && encoded.inlineData().size() == sizeof(params));
                REG_CHECK(registry->stats().parameterBytes == 0 && registry->stats().parameterCapacity == 0);
            }
            stale = encoded;
            REG_REQUIRE(firstKernel.dispatch(*first.commands, encoded, 1));
            params.add = 200; params.index = 1;
            REG_REQUIRE(writer.encode(params, kABI, transport_).transform([&](auto value) { encoded = std::move(value); }));
            render::BufferBarrierDesc barrier{
                .buffer = output.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
            };
            if (auto commandResult = first.commands->synchronize({.buffers = {&barrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
            REG_REQUIRE(secondKernel.dispatch(*first.commands, encoded, 1));
            // Force the parameter arena to grow without moving already encoded roots.
            std::array<uint32_t, 17000> burst{};
            render::EncodedParameters oversized;
            REG_REQUIRE(writer.encode(burst, kABI + 2).transform([&](auto value) { oversized = std::move(value); }));
            REG_CHECK(oversized.root() != stale.root());
            params.add = 999; // Encoded packets must not reference this mutable CPU struct.
            render::EncodedParameters wrong;
            REG_REQUIRE(writer.encode(params, kABI + 1, transport_).transform([&](auto value) { wrong = std::move(value); }));
            REG_CHECK(render::hasError(firstKernel.dispatch(*first.commands, wrong, 1), render::Error::InvalidArgument));
        }
        source.reset();
        REG_REQUIRE(makeBuffer(*device, source, 22));
        REG_REQUIRE(first.submit(tracker, *gate));
        REG_CHECK(!first.frame.completion().isComplete());
        REG_CHECK(!oldAllocation.expired());
        REG_CHECK(render::hasError(firstKernel.dispatch(*first.commands, stale, 1), render::Error::InvalidArgument));
        REG_REQUIRE(second.begin(1));
        REG_CHECK(render::hasError(secondKernel.dispatch(*second.commands, stale, 1), render::Error::InvalidArgument));
        {
            render::ParameterWriter writer(*device, second.frame, *registry);
            ProbeParams params{writer.buffer(source.get()), writer.buffer(output.get()), 300, 2};
            render::EncodedParameters encoded;
            REG_REQUIRE(writer.encode(params, kABI, transport_).transform([&](auto value) { encoded = std::move(value); }));
            REG_CHECK(transport_ == render::ParameterTransport::InlinePush || encoded.root() != stale.root());
            REG_REQUIRE(secondKernel.dispatch(*second.commands, encoded, 1));
        }
        REG_REQUIRE(second.submit(tracker, *gate));
        firstKernel.clear(); secondKernel.clear(); stale = {};
        REG_CHECK(!oldAllocation.expired());
        REG_REQUIRE(gate->signal(1));
        REG_REQUIRE(second.frame.wait(5'000'000'000ull));
        output->invalidate();
        std::array<uint32_t, 3> values{};
        void* mapped = output->map();
        REG_CHECK(mapped != nullptr);
        std::memcpy(values.data(), mapped, sizeof(values));
        bench::readbackEvidence(context, "readback.bin", std::span<const uint32_t>(values));
        output->unmap();
        REG_CHECK((values == std::array<uint32_t, 3>{111, 211, 322}));
        REG_REQUIRE(first.pool->reset());
        REG_REQUIRE(first.frame.reset());
        REG_CHECK(oldAllocation.expired());
        REG_REQUIRE(second.pool->reset());
        REG_REQUIRE(second.frame.reset());
        registry->collect();
        // Completed frame arenas retain one descriptor per backing chunk.
        const uint64_t arenaDescriptors = transport_ == render::ParameterTransport::InlinePush ? 1 : 3;
        REG_CHECK(registry->stats().liveDescriptors == 2 + arenaDescriptors);
        const uint64_t capacity = registry->stats().parameterCapacity;

        REG_REQUIRE(makeKernel(*device, firstKernel, log, render::SlangDescriptorHeapMode::Default, transport_));
        REG_REQUIRE(first.begin(2));
        std::weak_ptr<void> cancelledAllocation = source->retainAllocation();
        render::EncodedParameters cancelled;
        {
            render::ParameterWriter writer(*device, first.frame, *registry);
            ProbeParams params{writer.buffer(source.get()), writer.buffer(output.get()), 1, 0};
            render::EncodedParameters encoded;
            REG_REQUIRE(writer.encode(params, kABI, transport_).transform([&](auto value) { encoded = std::move(value); }));
            REG_REQUIRE(firstKernel.dispatch(*first.commands, encoded, 1));
            cancelled = encoded;
        }
        source.reset();
        REG_CHECK(!cancelledAllocation.expired());
        REG_REQUIRE(first.commands->end());
        // A frame can still be recording while this command buffer has ended.
        REG_CHECK(render::hasError(firstKernel.dispatch(*first.commands, cancelled, 1), render::Error::InvalidArgument));
        cancelled = {};
        REG_REQUIRE(first.pool->reset());
        first.frame.cancel();
        REG_CHECK(cancelledAllocation.expired());
        REG_CHECK(registry->stats().parameterCapacity == capacity);
        registry->collect();
        REG_CHECK(registry->stats().liveDescriptors == 1 + arenaDescriptors);
        return RHITestResult::pass();
    }
private:
    render::ParameterTransport transport_;
};

class RegistryInlineSubmissionTest final : public RegistrySubmissionTest {
public:
    RegistryInlineSubmissionTest() : RegistrySubmissionTest(render::ParameterTransport::InlinePush) {}
};

METALLIC_REGISTER_RHI_TEST(RegistryIdentityTest);
METALLIC_REGISTER_RHI_TEST(RegistrySubmissionTest);
METALLIC_REGISTER_RHI_TEST(RegistryInlineSubmissionTest);

class ResourceABIProbeTest final : public RHITest {
public:
    ResourceABIProbeTest() { type = RHITestType::Resource; name = "resource_abi_spans_nonuniform_and_lifetime"; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"resources.abi32.spans.nonuniform.lifetime"}, bench::Layer::Core,
            "binding", "binding", {"readback.bin"});
    }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        struct Record { uint32_t first, values[3]; };
        struct Params { GPUBufferSpan sources[2], records, output; };
        static_assert(sizeof(Params) == 48 && offsetof(Params, output) == 36);
        constexpr uint64_t abi = 0x44525350414e0001ull;
        std::atomic_uint validationErrors{0};
        bench::TestDevice device;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "DR resource ABI",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true,
            .validationSink = {[](void* target, const ValidationMessage& message) noexcept {
                // Loader manifest failures are GENERAL environment messages;
                // count API validation errors generated by this workload.
                if ((message.severity == render::ValidationSeverity::Error) &&
                    (render::hasFlag(message.type, render::ValidationCategory::Validation))) {
                    ++*static_cast<std::atomic_uint*>(target);
                }
            }, &validationErrors}})
            .transform([&](auto value) { device = std::move(value); }));
        ResourceRegistry registry;
        REG_REQUIRE(registry.initialize(*device));
        std::unique_ptr<Buffer> sources[2], output;
        for (uint32_t i = 0; i < 2; ++i) {
            REG_REQUIRE(makeBuffer(*device, sources[i]));
            auto* mapped = static_cast<uint32_t*>(sources[i]->map());
            REG_CHECK(mapped != nullptr);
            for (uint32_t j = 0; j < 16; ++j) { mapped[j] = 10 + i * 90 + j; }
            sources[i]->flush(); sources[i]->unmap();
        }
        REG_REQUIRE(makeBuffer(*device, output));
        auto* mapped = static_cast<uint32_t*>(output->map());
        REG_CHECK(mapped != nullptr);
        for (uint32_t i = 0; i < 16; ++i) { mapped[i] = 0xdeadbeefu; }
        output->flush(); output->unmap();
        // Bad ranges fail before allocating descriptors, and cannot publish a packet.
        for (const auto range : {BufferRange{0, 0}, BufferRange{1, 4}, BufferRange{60, 8}, BufferRange{0, 6}}) {
            ParameterWriter invalid(*device, registry);
            (void)invalid.bufferSpan<uint32_t>(sources[0].get(), range);
            REG_CHECK(hasError(invalid.status(), Error::InvalidArgument));
            REG_CHECK(hasError(invalid.encode(Params{}, abi), Error::InvalidArgument));
        }
        REG_CHECK(registry.stats().descriptorWrites == 0);
        ShaderCompileResult shader;
        REG_REQUIRE(compileSlangShaderToSpirv({.moduleName = "ResourceABIProbe",
            .entryPointName = "resourceABIProbeMain", .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"},
            shader.diagnostics).transform([&](auto value) { shader = std::move(value); }));
        ComputeKernel kernel;
        std::string log;
        REG_REQUIRE(kernel.initialize(*device, {.spirv = shader.spirv,
            .parameters = parameterAbi<Params>(abi, ParameterTransport::InlinePush)}, log));
        std::weak_ptr<void> allocation = sources[0]->retainAllocation();
        {
            bench::GPUCommands gpu(*device->getQueue(QueueType::Graphics));
            REG_REQUIRE(gpu.initialize(*device));
            {
                ParameterWriter writer(*device, registry);
                Params params{{writer.bufferSpan<uint32_t>(sources[0].get(), {4, 16}),
                    writer.bufferSpan<uint32_t>(sources[1].get(), {20, 16})},
                    writer.bufferSpan<Record>(sources[0].get(), {16, 16}),
                    writer.bufferSpan<uint32_t>(output.get(), {4, 40})};
                REG_CHECK(params.sources[0].resource.index == params.records.resource.index);
                REG_CHECK(params.sources[0].resource.index != params.sources[1].resource.index);
                REG_CHECK(registry.stats().descriptorWrites == 3);
                auto encoded = writer.encode(params, abi, ParameterTransport::InlinePush);
                REG_CHECK(encoded.has_value());
                REG_REQUIRE(kernel.dispatch(*gpu.commands, *encoded, 1));
            }
            sources[0].reset(); sources[1].reset(); kernel.clear();
            REG_CHECK(!allocation.expired());
            REG_REQUIRE(gpu.submitAndWait());
            output->invalidate();
            auto* values = static_cast<uint32_t*>(output->map());
            REG_CHECK(values != nullptr);
            std::array<uint32_t, 16> actual{};
            std::memcpy(actual.data(), values, sizeof(actual)); output->unmap();
            bench::readbackEvidence(context, "readback.bin", std::span<const uint32_t>(actual));
            const std::array<uint32_t, 10> expected{11, 105, 12, 106, 13, 107, 14, 108, 0, 31};
            REG_CHECK(std::equal(expected.begin(), expected.end(), actual.begin() + 1));
            REG_CHECK(actual[0] == 0xdeadbeefu);
            for (uint32_t i = 11; i < 16; ++i) { REG_CHECK(actual[i] == 0xdeadbeefu); }
        }
        REG_CHECK(allocation.expired());
        registry.collect();
        REG_CHECK(registry.stats().liveDescriptors == 1);
        REG_CHECK(validationErrors == 0);
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(ResourceABIProbeTest);

class RegistryPipelinedParametersTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"parameters.pipelined.append.readback"}, bench::Layer::Core, "binding", "binding", {"readback.bin"});
    }

    RegistryPipelinedParametersTest() { type = RHITestType::Command; name = "registry_pipelined_parameter_append"; }
    RHITestResult run(RHITestContext& context) override
    {
        for (auto mode : {render::SlangDescriptorHeapMode::Mapped, render::SlangDescriptorHeapMode::Native}) {
            bench::TestDevice device;
            REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Pipelined parameters", .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true}).transform([&](auto value) { device = std::move(value); }));
            auto& queue = *device->getQueue(render::QueueType::Graphics);
            std::shared_ptr<render::ResourceRegistry> registry;
            REG_REQUIRE(metallic::render::ResourceRegistry::forDevice(*device).transform([&](auto value) { registry = std::move(value); }));
            render::ComputeKernel kernel;
            std::string log;
            REG_REQUIRE(makeKernel(*device, kernel, log, mode));
            std::unique_ptr<render::Buffer> source, output;
            REG_REQUIRE(makeBuffer(*device, source, 11));
            REG_REQUIRE(makeBuffer(*device, output));
            render::RenderFrameContext frame;
            std::array<render::CommandRecordingContext, 3> recordings;
            render::QueueSubmissionTracker tracker;
            std::unique_ptr<render::Semaphore> gate;
            REG_REQUIRE(device->createSemaphore().transform([&](auto value) { gate = std::move(value); }));
            Drain drain{queue, *gate};
            REG_REQUIRE(tracker.initialize(*device, queue));
            REG_REQUIRE(frame.begin(0, UINT64_MAX, render::FrameSubmissionMode::Pipelined));
            render::ParameterWriter writer(*device, frame, *registry);
            ProbeParams params{writer.buffer(source.get()), writer.buffer(output.get()), 0, 0};
            std::array<render::EncodedParameters, 3> packets;
            for (uint32_t i = 0; i < 3; ++i) {
                // Iteration 1 appends while batch 0 is pending behind a gate;
                // iteration 2 appends after prior batches complete, frame open.
                params.add = (i + 1) * 100;
                params.index = i;
                REG_REQUIRE(writer.encode(params, kABI).transform([&](auto value) { packets[i] = std::move(value); }));
                if (i) { REG_CHECK(packets[i].root().resource == packets[i - 1].root().resource &&
                    packets[i].root().byteOffset > packets[i - 1].root().byteOffset); }
                REG_REQUIRE(recordings[i].initialize(*device, queue));
                render::CommandBuffer* commands = nullptr;
                REG_REQUIRE(recordings[i].prepare(frame).transform([&](auto value) { commands = value; }));
                REG_REQUIRE(recordings[i].record([&]() -> render::Result<> {
                    render::BufferBarrierDesc barrier{
                        .buffer = output.get(),
                        .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                        .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                    };
                    if (auto commandResult = commands->synchronize({.buffers = {&barrier, 1}}); !commandResult) { return commandResult; }
                    auto result = kernel.dispatch(*commands, packets[i], 1);
                    // Re-read the very first packet after additional uploads.
                    if (result && i == 2) {
                        if (auto commandResult = commands->synchronize({.buffers = {&barrier, 1}}); !commandResult) { return commandResult; }
                        result = kernel.dispatch(*commands, packets[0], 1);
                    }
                    return result ? commands->end() : result;
                }));
                render::RecordedBatch batch;
                REG_REQUIRE(batch.seal(frame, {&commands, 1}));
                render::SemaphoreSubmitDesc wait{.semaphore = gate.get(), .value = 1};
                render::SubmissionReceipt receipt;
                REG_REQUIRE(tracker.submitBatch(batch, {
                    .waitSemaphores = {i == 0 ? &wait : nullptr, i == 0 ? 1u : 0u},
                }, frame).transform([&](auto value) { receipt = std::move(value); }));
                REG_CHECK(receipt.accepted() && frame.recording() && !frame.completion().isSubmitted());
                if (i == 0) { REG_CHECK(!receipt.completion().isComplete()); }
                if (i == 1) {
                    REG_REQUIRE(gate->signal(1));
                    REG_REQUIRE(receipt.completion().wait(5'000'000'000ull));
                    REG_CHECK(!frame.completion().isComplete());
                }
            }
            REG_REQUIRE(frame.sealRecording());
            render::EncodedParameters rejected;
            REG_CHECK(!writer.encode(params, kABI).transform([&](auto value) { rejected = std::move(value); }));
            REG_REQUIRE(frame.finishSubmission());
            REG_REQUIRE(frame.wait(5'000'000'000ull));
            output->invalidate();
            auto* mapped = output->map();
            REG_CHECK(mapped);
            std::array<uint32_t, 3> values;
            std::memcpy(values.data(), mapped, sizeof(values));
            bench::readbackEvidence(context, "readback.bin", std::span<const uint32_t>(values));
            output->unmap();
            REG_CHECK((values == std::array<uint32_t, 3>{111, 211, 311}));
        }
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(RegistryPipelinedParametersTest);

class RegistryPartialSubmissionTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        auto metadata = bench::gpuMetadata({"parameters.partialSubmission.retention.contract"}, bench::Layer::Core, "async", "sync");
        metadata.requirements.queues.push_back(render::QueueType::Copy);
        return metadata;
    }

    RegistryPartialSubmissionTest() { type = RHITestType::Command; name = "registry_partial_multi_queue_retention"; }
    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Registry partial submission",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}).transform([&](auto rhiValue) { device = std::move(rhiValue); }));
        auto& graphics = *device->getQueue(render::QueueType::Graphics);
        auto* copy = device->getQueue(render::QueueType::Copy);
        if (!copy) { return RHITestResult::skip("Requires a copy queue"); }
        std::shared_ptr<render::ResourceRegistry> registry;
        REG_REQUIRE(metallic::render::ResourceRegistry::forDevice(*device).transform([&](auto rhiValue) { registry = std::move(rhiValue); }));
        render::ComputeKernel kernel;
        std::string log;
        REG_REQUIRE(makeKernel(*device, kernel, log));
        std::unique_ptr<render::Buffer> source, output;
        REG_REQUIRE(makeBuffer(*device, source, 17));
        REG_REQUIRE(makeBuffer(*device, output));
        std::weak_ptr<void> allocation = source->retainAllocation();
        auto owner = std::make_shared<uint32_t>(19);
        std::weak_ptr<void> transitiveOwner = owner;
        render::QueueSubmissionTracker graphicsTracker, copyTracker;
        REG_REQUIRE(graphicsTracker.initialize(*device, graphics));
        REG_REQUIRE(copyTracker.initialize(*device, *copy));
        Commands recording;
        REG_REQUIRE(recording.initialize(*device, graphics));
        std::unique_ptr<render::Semaphore> gate;
        REG_REQUIRE(device->createSemaphore().transform([&](auto rhiValue) { gate = std::move(rhiValue); }));
        Drain drain{*copy, *gate};
        REG_REQUIRE(recording.begin(0));
        {
            render::ParameterWriter writer(*device, recording.frame, *registry);
            writer.retain(owner);
            ProbeParams params{writer.buffer(source.get()), writer.buffer(output.get()), 1, 0};
            render::EncodedParameters encoded;
            REG_REQUIRE(writer.encode(params, kABI).transform([&](auto value) { encoded = std::move(value); }));
            REG_REQUIRE(kernel.dispatch(*recording.commands, encoded, 1));
        }
        REG_REQUIRE(recording.commands->end());
        source.reset(); owner.reset(); kernel.clear();
        render::CommandBuffer* buffers[] = {recording.commands.get()};
        render::GPUCompletionPoint graphicsDone, copyDone, rejected;
        REG_REQUIRE(graphicsTracker.submitSegment({.commandBuffers = {buffers, 1}}, recording.frame).transform([&](auto value) { graphicsDone = std::move(value); }));
        render::SemaphoreSubmitDesc wait{.semaphore = gate.get(), .value = 1};
        REG_REQUIRE(copyTracker.submitSegment({.waitSemaphores = {&wait, 1}}, recording.frame).transform([&](auto value) { copyDone = std::move(value); }));
        REG_CHECK(!copyTracker.submitSegment({.commandBuffers = std::array<render::CommandBuffer*, 1>{nullptr}}, recording.frame).transform([&](auto value) { rejected = std::move(value); }));
        recording.frame.cancel(); // Must seal accepted segments, not release their packets.
        REG_REQUIRE(graphicsDone.wait(5'000'000'000ull));
        registry->collect();
        REG_CHECK(!recording.frame.completion().isComplete() && !copyDone.isComplete());
        REG_CHECK(!allocation.expired() && !transitiveOwner.expired());
        REG_REQUIRE(gate->signal(1));
        REG_REQUIRE(recording.frame.wait(5'000'000'000ull));
        REG_REQUIRE(recording.pool->reset());
        REG_REQUIRE(recording.frame.reset());
        REG_CHECK(allocation.expired() && transitiveOwner.expired());
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(RegistryPartialSubmissionTest);

class RegistryTextureSubmissionTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"binding.texture.array.lifetime.readback"}, bench::Layer::Core, "binding", "binding", {"readback.bin"});
    }

    RegistryTextureSubmissionTest() { type = RHITestType::Rendering; name = "registry_texture_array_submission_lifetime"; }
    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Registry texture array",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}, true).transform([&](auto rhiValue) { device = std::move(rhiValue); }));
        auto& queue = *device->getQueue(render::QueueType::Graphics);
        std::shared_ptr<render::ResourceRegistry> registry;
        REG_REQUIRE(metallic::render::ResourceRegistry::forDevice(*device).transform([&](auto rhiValue) { registry = std::move(rhiValue); }));
        struct Params { render::ShaderStorageImage image; render::GPUBufferSpan samples; render::ShaderBuffer output; };
        static_assert(sizeof(Params) == 20);
        const char* entries[] = {"registryTextureWriteMain", "registryTextureReadMain"};
        std::array<render::ComputeKernel, 2> kernels;
        std::string log;
        for (size_t i = 0; i < kernels.size(); ++i) {
            render::ShaderCompileResult shader;
            REG_REQUIRE(render::compileSlangShaderToSpirv({.moduleName = "RegistryTextureProbe",
                .entryPointName = entries[i], .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); }));
            REG_REQUIRE(kernels[i].initialize(*device, {.spirv = shader.spirv,
                .parameters = render::parameterAbi<Params>(kABI + 3)}, log));
        }
        std::unique_ptr<render::Texture> image;
        std::unique_ptr<render::TextureView> view;
        std::unique_ptr<render::Buffer> output;
        REG_REQUIRE(makeBuffer(*device, output));
        REG_REQUIRE(device->createTexture({.usage = render::TextureUsageBits::Sampled | render::TextureUsageBits::Storage,
            .format = render::Format::R32Uint}).transform([&](auto rhiValue) { image = std::move(rhiValue); }));
        REG_REQUIRE(device->createTextureView(*image, {}).transform([&](auto rhiValue) { view = std::move(rhiValue); }));
        std::weak_ptr<void> allocation = view->retainTexture();
        render::QueueSubmissionTracker tracker;
        REG_REQUIRE(tracker.initialize(*device, queue));
        Commands recording;
        REG_REQUIRE(recording.initialize(*device, queue));
        std::unique_ptr<render::Semaphore> gate;
        REG_REQUIRE(device->createSemaphore().transform([&](auto rhiValue) { gate = std::move(rhiValue); }));
        Drain drain{queue, *gate};
        REG_REQUIRE(recording.begin(0));
        {
            render::ParameterWriter writer(*device, recording.frame, *registry);
            const std::array<render::TextureView*, 3> views{view.get(), view.get(), view.get()};
            Params params{writer.storageImage(view.get()), writer.sampledImages(views), writer.buffer(output.get())};
            render::EncodedParameters encoded;
            REG_REQUIRE(writer.encode(params, kABI + 3).transform([&](auto value) { encoded = std::move(value); }));
            REG_CHECK(registry->stats().descriptorWrites == 4); // storage image, sampled image, output, array upload
            render::TextureBarrierDesc barrier{
                .texture = image.get(),
                .oldLayout = render::TextureLayout::Undefined,
                .newLayout = render::TextureLayout::General,
                .before = {},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
            };
            if (auto commandResult = recording.commands->synchronize({.textures = {&barrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
            REG_REQUIRE(kernels[0].dispatch(*recording.commands, encoded, 1));
            barrier.oldLayout = render::TextureLayout::General; barrier.before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite}; barrier.newLayout = render::TextureLayout::ShaderRead; barrier.after = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead};
            if (auto commandResult = recording.commands->synchronize({.textures = {&barrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
            REG_REQUIRE(kernels[1].dispatch(*recording.commands, encoded, 1));
        }
        image.reset(); view.reset();
        REG_CHECK(!allocation.expired());
        REG_REQUIRE(recording.submit(tracker, *gate));
        kernels = {};
        REG_REQUIRE(gate->signal(1));
        REG_REQUIRE(recording.frame.wait(5'000'000'000ull));
        output->invalidate();
        void* mapped = output->map();
        REG_CHECK(mapped != nullptr);
        std::array<uint32_t, 3> values;
        std::memcpy(values.data(), mapped, sizeof(values));
        bench::readbackEvidence(context, "readback.bin", std::span<const uint32_t>(values));
        output->unmap();
        REG_CHECK((values == std::array<uint32_t, 3>{1001, 1001, 1001}));
        REG_REQUIRE(recording.pool->reset());
        REG_REQUIRE(recording.frame.reset());
        REG_CHECK(allocation.expired());
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(RegistryTextureSubmissionTest);
// Range composition and provenance are checked through the production DR encoder.
class BufferSliceValidationTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"bufferSlice.range.provenance.contract"}, bench::Layer::Core, "binding", "binding");
    }

    BufferSliceValidationTest() { type = RHITestType::Resource; name = "buffer_slice_range_and_provenance"; }
    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device, other;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Buffer slice ranges",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}, true).transform([&](auto rhiValue) { device = std::move(rhiValue); }));
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Buffer slice foreign source",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}, true).transform([&](auto rhiValue) { other = std::move(rhiValue); }));
        std::unique_ptr<render::Buffer> buffer;
        REG_REQUIRE(makeBuffer(*device, buffer));
        render::BufferSlice parent, child, invalid, empty;
        REG_REQUIRE(buffer->slice({16, 32}).transform([&](auto rhiValue) { parent = std::move(rhiValue); }));
        REG_REQUIRE(parent.subslice({8, 8}).transform([&](auto rhiValue) { child = std::move(rhiValue); }));
        REG_CHECK(child.offset() == 24 && child.size() == 8);
        REG_CHECK(child.deviceAddress() == buffer->deviceAddress() + 24);
        REG_CHECK(child.deviceIdentity() == device->identity());
        REG_CHECK(child.allocationIdentity() == buffer->retainAllocation().get());
        REG_REQUIRE(validateShaderSpan(*device, child, 4, 4));
        REG_CHECK(render::hasError(validateShaderSpan(*other, child, 4, 4), render::Error::InvalidArgument));
        REG_REQUIRE(parent.subslice({32}).transform([&](auto value) { empty = std::move(value); }));
        REG_CHECK(empty.valid() && empty.size() == 0);
        REG_CHECK(!validateShaderSpan(*device, empty, 4, 4));
        for (uint64_t offset : {uint64_t(33), UINT64_MAX}) {
            const auto rejected = parent.subslice({offset});
            REG_CHECK(render::hasError(rejected, render::Error::InvalidArgument));
            REG_CHECK(parent.offset() == 16 && parent.size() == 32);
        }
        REG_CHECK(render::hasError(parent.subslice({0, 33}), render::Error::InvalidArgument));
        REG_CHECK(render::hasError(parent.subslice({31, UINT64_MAX - 1}), render::Error::InvalidArgument));
        REG_REQUIRE(parent.subslice({1, 8}).transform([&](auto rhiValue) { invalid = std::move(rhiValue); }));
        REG_CHECK(!validateShaderSpan(*device, invalid, 4, 4));
        REG_REQUIRE(parent.subslice({0, 12}).transform([&](auto rhiValue) { invalid = std::move(rhiValue); }));
        REG_CHECK(!validateShaderSpan(*device, invalid, 8, 4));
        REG_CHECK(!validateShaderSpan(*device, child, 0, 4));
        REG_CHECK(!validateShaderSpan(*device, child, 4, 0));
        REG_CHECK(!validateShaderSpan(*device, child, 4, 3));
        REG_CHECK(!validateShaderSpan(*device, child, 3, 4));
        REG_CHECK(!child.validate(device->identity(), render::BufferUsageBits::Storage | render::BufferUsageBits::TransferSource));
        REG_REQUIRE(parent.subslice({8, 8}).transform([&](auto rhiValue) { parent = std::move(rhiValue); }));
        REG_CHECK(parent.offset() == child.offset() && parent.size() == child.size());

        std::weak_ptr<void> allocation = buffer->retainAllocation();
        const auto address = child.deviceAddress();
        render::Buffer moved = std::move(*buffer);
        REG_CHECK(!buffer->retainAllocation());
        REG_REQUIRE(makeBuffer(*device, buffer, 99));
        moved = {};
        REG_CHECK(!allocation.expired() && child.deviceAddress() == address);
        parent = {}; invalid = {}; empty = {};
        std::shared_ptr<render::ResourceRegistry> registry;
        REG_REQUIRE(metallic::render::ResourceRegistry::forDevice(*device).transform([&](auto rhiValue) { registry = std::move(rhiValue); }));
        render::RenderFrameContext frame;
        REG_REQUIRE(frame.begin(0));
        render::EncodedParameters packet;
        {
            render::ParameterWriter invalidWriter(*other, frame, *registry);
            invalidWriter.bufferSpan<uint32_t>(child);
            REG_CHECK(!invalidWriter.status());
            REG_CHECK(!invalidWriter.encode(render::GPUBufferSpan{}, kABI + 4).transform([&](auto value) { packet = std::move(value); }) && !packet.valid());
            render::ParameterWriter writer(*device, frame, *registry);
            const auto data = writer.bufferSpan<uint32_t>(child);
            REG_CHECK(data.resource.index != UINT32_MAX && data.count == 2 && data.byteOffset == 24);
            REG_REQUIRE(writer.encode(data, kABI + 4).transform([&](auto value) { packet = std::move(value); }));
        }
        child = {};
        REG_CHECK(!allocation.expired());
        packet = {};
        frame.cancel();
        REG_REQUIRE(frame.reset());
        REG_CHECK(allocation.expired());
        REG_CHECK(registry->stats().descriptorWrites == 2);
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(BufferSliceValidationTest);

class BufferSliceSubmissionTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"bufferSlice.dr.copy.indirect.readback"}, bench::Layer::Core, "binding", "binding", {"readback.bin"});
    }

    BufferSliceSubmissionTest() { type = RHITestType::Rendering; name = "buffer_slice_dr_copy_compute_indirect_lifetime"; }
    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Buffer slice data chain",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}, true).transform([&](auto rhiValue) { device = std::move(rhiValue); }));
        auto& queue = *device->getQueue(render::QueueType::Graphics);
        std::shared_ptr<render::ResourceRegistry> registry;
        REG_REQUIRE(metallic::render::ResourceRegistry::forDevice(*device).transform([&](auto rhiValue) { registry = std::move(rhiValue); }));
        struct Params { render::GPUBufferSpan source, output, arguments; uint32_t add; };
        static_assert(sizeof(Params) == 40 && offsetof(Params, add) == 36);
        std::array<render::ComputeKernel, 2> kernels;
        const char* entries[] = {"dataProduceMain", "dataIndirectMain"};
        std::string log;
        for (size_t i = 0; i < kernels.size(); ++i) {
            render::ShaderCompileResult shader;
            auto result = render::compileSlangShaderToSpirv({.moduleName = "DataSliceProbe",
                .entryPointName = entries[i], .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); });
            if (!result) { return RHITestResult::fail(shader.diagnostics); }
            REG_REQUIRE(kernels[i].initialize(*device, {.spirv = shader.spirv,
                .parameters = render::parameterAbi<Params>(kABI + 5)}, log));
        }
        render::ShaderCompileResult shader;
        REG_REQUIRE(render::compileSlangShaderToSpirv({.moduleName = "DataSliceProbe",
            .entryPointName = "dataAdapterMain", .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); }));
        render::ComputeProgram adapter;
        const render::ComputeResourceBindingDesc layout{.binding = METALLIC_DATA_MEMBER(metallic::tests::DataSliceProbeResources, output),
            .kind = render::ComputeResourceBindingKind::DataBuffer, .dataStride = 4, .dataAlignment = 4};
        REG_REQUIRE(adapter.initialize(*device, {
            .spirv = shader.spirv,
            .bindings = {&layout, 1},
            .requiresRayQuery = false,
            .resourceParameterSize = sizeof(metallic::tests::DataSliceProbeResources),
        }, log));
        std::unique_ptr<render::Buffer> source, work, output;
        REG_REQUIRE(device->createBuffer({.size = 64, .usage = render::BufferUsageBits::TransferSource,
            .memoryLocation = render::MemoryLocation::HostUpload}).transform([&](auto rhiValue) { source = std::move(rhiValue); }));
        REG_REQUIRE(device->createBuffer({.size = 64, .usage = render::BufferUsageBits::Storage |
            render::BufferUsageBits::TransferDestination | render::BufferUsageBits::Indirect}).transform([&](auto rhiValue) { work = std::move(rhiValue); }));
        REG_REQUIRE(device->createBuffer({.size = 64, .usage = render::BufferUsageBits::Storage |
            render::BufferUsageBits::TransferSource | render::BufferUsageBits::TransferDestination,
            .memoryLocation = render::MemoryLocation::HostReadback}).transform([&](auto rhiValue) { output = std::move(rhiValue); }));
        auto* sourceWords = static_cast<uint32_t*>(source->map());
        REG_CHECK(sourceWords);
        for (uint32_t i = 0; i < 16; ++i) { sourceWords[i] = 100 + i; }
        source->flush(); source->unmap();
        auto* outputWords = static_cast<uint32_t*>(output->map());
        REG_CHECK(outputWords);
        for (uint32_t i = 0; i < 16; ++i) { outputWords[i] = 0xdeadbeef; }
        output->flush(); output->unmap();
        std::weak_ptr<void> sourceAllocation = source->retainAllocation(), workAllocation = work->retainAllocation();
        render::QueueSubmissionTracker tracker;
        REG_REQUIRE(tracker.initialize(*device, queue));
        Commands recording;
        REG_REQUIRE(recording.initialize(*device, queue));
        std::unique_ptr<render::Semaphore> gate;
        REG_REQUIRE(device->createSemaphore().transform([&](auto rhiValue) { gate = std::move(rhiValue); }));
        Drain drain{queue, *gate};
        REG_REQUIRE(recording.begin(0));
        {
            render::BufferSlice from, data, to, arguments, invalid;
            REG_REQUIRE(source->slice({8, 16}).transform([&](auto rhiValue) { from = std::move(rhiValue); }));
            REG_REQUIRE(work->slice({16, 16}).transform([&](auto rhiValue) { data = std::move(rhiValue); }));
            REG_REQUIRE(work->slice({48, 12}).transform([&](auto rhiValue) { arguments = std::move(rhiValue); }));
            REG_REQUIRE(output->slice({20, 16}).transform([&](auto rhiValue) { to = std::move(rhiValue); }));
            // Transfer-only memory is not a shader data buffer.
            REG_CHECK(!validateShaderSpan(*device, from, 4, 4));
            REG_REQUIRE(to.subslice({0, 12}).transform([&](auto rhiValue) { invalid = std::move(rhiValue); }));
            REG_CHECK(!recording.commands->copyBuffer(from, invalid));
            REG_CHECK(!recording.commands->copyBuffer(to, to));
            REG_CHECK(!recording.commands->dispatchIndirect(to));
            REG_REQUIRE(arguments.subslice({1, 8}).transform([&](auto rhiValue) { invalid = std::move(rhiValue); }));
            REG_CHECK(!recording.commands->dispatchIndirect(invalid));
            render::BufferBarrierDesc workBarrier{
                .buffer = work.get(),
                .before = {},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite},
            };
            if (auto commandResult = recording.commands->synchronize({.buffers = {&workBarrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
            REG_REQUIRE(recording.commands->copyBuffer(from, data));
            workBarrier.before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite}; workBarrier.after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite};
            if (auto commandResult = recording.commands->synchronize({.buffers = {&workBarrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
            render::BufferBarrierDesc outputBarrier{
                .buffer = output.get(),
                .before = {},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
            };
            if (auto commandResult = recording.commands->synchronize({.buffers = {&outputBarrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
            render::ParameterWriter writer(*device, recording.frame, *registry);
            const Params params{writer.bufferSpan<uint32_t>(data), writer.bufferSpan<uint32_t>(to),
                writer.bufferSpan<uint32_t>(arguments), 7};
            render::EncodedParameters encoded;
            REG_REQUIRE(writer.encode(params, kABI + 5).transform([&](auto value) { encoded = std::move(value); }));
            REG_REQUIRE(kernels[0].dispatch(*recording.commands, encoded, 1));
            outputBarrier.before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite};
            workBarrier.before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite}; workBarrier.after = {render::PipelineStageBits::DrawIndirect, render::AccessBits::IndirectRead};
            const render::BufferBarrierDesc barriers[] = {outputBarrier, workBarrier};
            if (auto commandResult = recording.commands->synchronize({.buffers = {barriers, 2}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
            REG_REQUIRE(kernels[1].dispatchIndirect(*recording.commands, encoded, arguments));
            if (auto commandResult = recording.commands->synchronize({.buffers = {&outputBarrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
            render::ComputeDispatchBinding binding{.binding = METALLIC_DATA_MEMBER(metallic::tests::DataSliceProbeResources, output), .data = to};
            render::ComputeDispatchDesc dispatch{.commandBuffer = recording.commands.get(), .bindings = {&binding, 1}};
            binding.range.offset = 4;
            REG_CHECK(render::hasError(adapter.dispatch(dispatch), render::Error::InvalidArgument));
            binding.range.offset = 0;
            REG_REQUIRE(adapter.dispatch(dispatch));
        }
        source.reset(); work.reset();
        REG_CHECK(!sourceAllocation.expired() && !workAllocation.expired());
        REG_CHECK(registry->stats().descriptorWrites == 3 && registry->stats().liveDescriptors == 3);
        REG_REQUIRE(recording.submit(tracker, *gate));
        kernels = {}; adapter.clear();
        REG_CHECK(!recording.frame.completion().isComplete());
        REG_CHECK(!sourceAllocation.expired() && !workAllocation.expired());
        REG_REQUIRE(gate->signal(1));
        REG_REQUIRE(recording.frame.wait(5'000'000'000ull));
        output->invalidate();
        outputWords = static_cast<uint32_t*>(output->map());
        REG_CHECK(outputWords);
        std::array<uint32_t, 16> values;
        std::memcpy(values.data(), outputWords, sizeof(values));
        bench::readbackEvidence(context, "readback.bin", std::span<const uint32_t>(values));
        output->unmap();
        for (uint32_t i = 0; i < values.size(); ++i) {
            const auto expected = i >= 5 && i < 9 ? 221 + (i - 5) * 2 : 0xdeadbeef;
            REG_CHECK(values[i] == expected);
        }
        REG_REQUIRE(recording.pool->reset());
        REG_REQUIRE(recording.frame.reset());
        REG_CHECK(sourceAllocation.expired() && workAllocation.expired());
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(BufferSliceSubmissionTest);

class ResourceRangeContractTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"resource.range.shaderInput.contract"}, bench::Layer::RHI, "binding", "binding");
    }

    ResourceRangeContractTest() { type = RHITestType::Resource; name = "resource_range_and_shader_input_contract"; }
    RHITestResult run(RHITestContext& context) override
    {
        using render::BufferRange;
        using render::Error;
        const auto tail = BufferRange{16}.resolve(64);
        REG_CHECK(tail && tail->offset == 16 && tail->size == 48);
        const auto end = BufferRange{64}.resolve(64);
        REG_CHECK(end && end->size == 0);
        REG_CHECK(render::hasError(BufferRange{65, 0}.resolve(64), Error::InvalidArgument));
        REG_CHECK(render::hasError(BufferRange{16, UINT64_MAX - 1}.resolve(64), Error::InvalidArgument));
        REG_CHECK(render::hasError(BufferRange{UINT64_MAX - 2, 4}.resolve(UINT64_MAX), Error::InvalidArgument));

        auto& device = context.device;
        std::unique_ptr<render::Buffer> buffer;
        REG_REQUIRE(makeBuffer(device, buffer));
        auto slice = buffer->slice({16, 32});
        REG_CHECK(slice && slice->offset() == 16 && slice->size() == 32);
        auto sub = slice->subslice({8});
        REG_CHECK(sub && sub->offset() == 24 && sub->size() == 24);
        const auto empty = slice->subslice({32});
        REG_CHECK(empty && empty->size() == 0);
        REG_CHECK(render::hasError(slice->subslice({31, 2}), Error::InvalidArgument));
        REG_CHECK(render::hasError(buffer->slice({UINT64_MAX, 1}), Error::InvalidArgument));
        if (device.capabilities().bindlessDescriptorHeap) {
            auto view = device.createBufferView(*buffer, {.range = {16}});
            REG_CHECK(view && (*view)->desc().range == *tail);
            REG_CHECK(render::hasError(device.createBufferView(*buffer, {.range = {64}}), Error::InvalidArgument));
            REG_CHECK(render::hasError(device.createBufferView(*buffer, {.range = {16, UINT64_MAX - 1}}), Error::InvalidArgument));
        }

        auto texture = device.createTexture({.usage = render::TextureUsageBits::Sampled,
            .format = render::Format::RGBA8Unorm, .width = 8, .height = 8, .mipCount = 3, .layerCount = 2});
        REG_CHECK(texture);
        const render::TextureSubresourceRange range{1, 2, 1, 1};
        REG_CHECK(range.valid(3, 2));
        auto view = device.createTextureView(**texture, {.range = range});
        REG_CHECK(view && (*view)->desc().range.baseMip == 1 && (*view)->desc().range.layerCount == 1);
        for (const auto invalid : std::array<render::TextureSubresourceRange, 5>{{
                 {3, 1, 0, 1}, {0, 0, 0, 1}, {1, UINT32_MAX, 0, 1}, {0, 1, 2, 1}, {0, 1, 1, UINT32_MAX}}}) {
            REG_CHECK(!invalid.valid(3, 2));
            REG_CHECK(render::hasError(device.createTextureView(**texture, {.range = invalid}), Error::InvalidArgument));
        }
        auto volume = device.createTexture({.type = render::TextureType::Texture3D,
            .usage = render::TextureUsageBits::Sampled, .format = render::Format::RGBA8Unorm,
            .width = 2, .height = 2, .depth = 2});
        REG_CHECK(volume);
        REG_CHECK(render::hasError(device.createTextureView(**volume, {.forceArray = true}), Error::InvalidArgument));
        Commands recording;
        REG_REQUIRE(recording.initialize(device, context.graphicsQueue));
        REG_REQUIRE(recording.begin(0));
        render::RenderingAttachmentDesc attachment{.view = view->get()};
        REG_CHECK(render::hasError(recording.commands->beginRendering({.layerCount = 0}), Error::InvalidArgument));
        REG_CHECK(render::hasError(recording.commands->beginRendering({.colorAttachments = {&attachment, 1},
            .layerCount = 2}), Error::InvalidArgument));
        REG_CHECK(render::hasError(recording.commands->beginRendering({.depthStencilAttachment = &attachment,
            .layerCount = 2}), Error::InvalidArgument));
        REG_REQUIRE(recording.commands->end());
        recording.frame.cancel();

        // Word spans cannot represent misaligned byte lengths. Malformed word streams
        // must still be rejected before reaching Vulkan or the OMM transformer.
        const std::array<uint32_t, 4> truncated{0x07230203u};
        const std::array<uint32_t, 5> badMagic{};
        const std::array<uint32_t, 6> badInstruction{0x07230203u, 0x00010600u, 0, 1, 0, 0};
        REG_CHECK(render::hasError(device.createShaderModule({}), Error::InvalidArgument));
        REG_CHECK(render::hasError(device.createShaderModule({.spirv = truncated}), Error::InvalidArgument));
        REG_CHECK(render::hasError(device.createShaderModule({.spirv = badMagic}), Error::InvalidArgument));
        REG_CHECK(render::hasError(device.createShaderModule({.spirv = badInstruction}), Error::InvalidArgument));
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(ResourceRangeContractTest);

#ifdef VK_EXT_mesh_shader
struct MeshIndirectEncodingCapture {
    inline static MeshIndirectEncodingCapture* active = nullptr;
    PFN_vkCmdDrawMeshTasksIndirect2EXT& entry;
    PFN_vkCmdDrawMeshTasksIndirect2EXT original;
    uint32_t calls = 0;
    VkDrawIndirect2InfoKHR info{};

    explicit MeshIndirectEncodingCapture(render::Device& device)
        : entry(const_cast<VolkDeviceTable*>(render::vulkan::nativeDevice(device).functions)->vkCmdDrawMeshTasksIndirect2EXT),
          original(entry)
    {
        active = this;
        entry = capture;
    }
    ~MeshIndirectEncodingCapture()
    {
        entry = original;
        active = nullptr;
    }
    static VKAPI_ATTR void VKAPI_CALL capture(VkCommandBuffer, const VkDrawIndirect2InfoKHR* info)
    {
        ++active->calls;
        active->info = *info;
    }
};

class MeshIndirectBatchContractTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"mesh.indirect.batch.encoding", "mesh.indirect.batch.lifetime"},
            bench::Layer::RHI, "core", "binding");
    }

    MeshIndirectBatchContractTest() { type = RHITestType::Command; name = "mesh_indirect_batch_contract"; }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        bench::TestDevice device;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Mesh indirect batch contract",
            .enableValidation = context.enableValidation, .enableMeshShader = true})
            .transform([&](auto value) { device = std::move(value); }));
        if (!device->capabilities().meshShader) { return RHITestResult::skip("Requires mesh shaders"); }
        const auto& caps = device->capabilities();
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(vulkan::nativeDevice(*device).physicalDevice, &properties);
        REG_CHECK(caps.maxDrawIndirectCount == (caps.multiDrawIndirect ? properties.limits.maxDrawIndirectCount : 1u));
        Commands recording;
        REG_REQUIRE(recording.initialize(*device, *device->getQueue(QueueType::Graphics)));
        REG_CHECK(hasError(recording.commands->drawMeshTasksIndirect({}, 0), Error::InvalidArgument));
        REG_REQUIRE(recording.begin(0));
        MeshIndirectEncodingCapture capture(*device);
        REG_REQUIRE(recording.commands->drawMeshTasksIndirect({}, 0));
        REG_CHECK(capture.calls == 0);
        std::weak_ptr<void> allocation;
        {
            std::unique_ptr<Buffer> buffer;
            REG_REQUIRE(makeBuffer(*device, buffer));
            auto full = buffer->slice();
            auto small = buffer->slice({0, 11});
            auto unaligned = buffer->slice({2, 36});
            auto two = buffer->slice({4, 24});
            REG_CHECK(full && small && unaligned && two);
            REG_CHECK(hasError(recording.commands->drawMeshTasksIndirect({}, 1), Error::InvalidArgument));
            REG_CHECK(hasError(recording.commands->drawMeshTasksIndirect(*small), Error::InvalidArgument));
            REG_CHECK(hasError(recording.commands->drawMeshTasksIndirect(*unaligned), Error::InvalidArgument));
            REG_CHECK(hasError(recording.commands->drawMeshTasksIndirect(*two, 3), Error::InvalidArgument));
            // A 32-bit count multiplied by 12 must not wrap into this short range.
            REG_CHECK(hasError(recording.commands->drawMeshTasksIndirect(*full, UINT32_MAX), Error::InvalidArgument));
            if (caps.maxDrawIndirectCount < UINT32_MAX) {
                REG_CHECK(hasError(recording.commands->drawMeshTasksIndirect(*full, caps.maxDrawIndirectCount + 1), Error::InvalidArgument));
            }
            auto noIndirect = device->createBuffer({.size = 64, .usage = BufferUsageBits::Storage});
            REG_CHECK(noIndirect);
            auto invalidUsage = (*noIndirect)->slice();
            REG_CHECK(invalidUsage);
            REG_CHECK(hasError(recording.commands->drawMeshTasksIndirect(*invalidUsage), Error::InvalidArgument));
            std::unique_ptr<Buffer> foreignBuffer;
            REG_REQUIRE(makeBuffer(context.device, foreignBuffer));
            auto foreign = foreignBuffer->slice();
            REG_CHECK(foreign);
            REG_CHECK(hasError(recording.commands->drawMeshTasksIndirect(*foreign), Error::InvalidArgument));
            REG_CHECK(capture.calls == 0);

            const uint32_t count = caps.multiDrawIndirect ? std::min(3u, caps.maxDrawIndirectCount) : 1u;
            auto selected = buffer->slice({16, uint64_t(count) * 12});
            REG_CHECK(selected);
            REG_REQUIRE(recording.commands->drawMeshTasksIndirect(*selected, count));
            REG_CHECK(capture.calls == 1 && capture.info.sType == VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR);
            REG_CHECK(capture.info.drawCount == count && capture.info.addressRange.address == selected->deviceAddress());
            REG_CHECK(capture.info.addressRange.size == uint64_t(count) * 12 && capture.info.addressRange.stride == 12);
            REG_REQUIRE(recording.commands->drawMeshTasksIndirect(*full));
            REG_CHECK(capture.calls == 2 && capture.info.drawCount == 1 && capture.info.addressRange.size == 12);
            allocation = buffer->retainAllocation();
        }
        REG_CHECK(!allocation.expired()); // Recording retained the whole native allocation.
        REG_REQUIRE(recording.commands->end());
        recording.frame.cancel();
        REG_REQUIRE(recording.pool->reset());
        REG_REQUIRE(recording.frame.reset());
        REG_CHECK(allocation.expired());
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(MeshIndirectBatchContractTest);
#endif


class SynchronizationScopesTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"synchronization.atomic.validation.contract"}, bench::Layer::RHI, "core", "sync");
    }

    SynchronizationScopesTest() { type = RHITestType::Command; name = "synchronization_scopes_batch_and_validation"; }
    RHITestResult run(RHITestContext& context) override
    {
        using S = render::PipelineStageBits;
        using A = render::AccessBits;
        auto& device = context.device;
        Commands recording;
        REG_REQUIRE(recording.initialize(device, context.graphicsQueue));
        REG_REQUIRE(recording.begin(0));
        auto& command = *recording.commands;
        std::array<std::unique_ptr<render::Buffer>, 3> buffers;
        std::array<render::BufferBarrierDesc, 3> barriers;
        for (uint32_t i = 0; i < buffers.size(); ++i) {
            REG_REQUIRE(makeBuffer(device, buffers[i]));
            barriers[i] = {
                .buffer = buffers[i].get(),
                .before = {S::ComputeShader, A::ShaderWrite},
                .after = {S::ComputeShader, A::ShaderRead},
            };
        }
        REG_REQUIRE(command.synchronize({.buffers = {barriers.data(), 3}}));
        auto stats = command.synchronizationStats();
        REG_CHECK(stats.calls == 1 && stats.memoryBarriers == 1 && stats.coalescedResources == 3 && stats.imageTransitions == 0);
        for (auto& barrier : barriers) { barrier.before.access = A::ShaderRead; }
        REG_REQUIRE(command.synchronize({.buffers = {barriers.data(), 3}}));
        REG_CHECK(command.synchronizationStats().calls == 2); // Explicit read/read scopes still order execution.
        std::array<render::MemoryBarrierDesc, 2> memory{{
            {{S::ComputeShader, A::ShaderWrite}, {S::DrawIndirect, A::IndirectRead}},
            {{S::Transfer, A::TransferWrite}, {S::ComputeShader, A::ShaderRead}},
        }};
        REG_REQUIRE(command.synchronize({.memory = {memory.data(), 2}}));
        REG_CHECK(command.synchronizationStats().memoryBarriers == 4); // Keep distinct stage pairs.
        const std::array<render::SyncScope, 5> invalid{{
            {S::Transfer, A::ShaderWrite}, {S::ComputeShader, A::IndirectRead},
            {S::None, A::MemoryRead}, {static_cast<S>(1ull << 63), A::None}, {S::Transfer, static_cast<A>(1ull << 63)},
        }};
        for (const auto scope : invalid) {
            memory[1].after = scope;
            REG_CHECK(render::hasError(command.synchronize({.memory = {memory.data(), 2}}), render::Error::InvalidArgument));
            REG_CHECK(command.synchronizationStats().calls == 3); // Validation is atomic.
        }
        barriers[0].range.offset = 64;
        REG_CHECK(render::hasError(command.synchronize({.buffers = {barriers.data(), 3}}), render::Error::InvalidArgument));
        const render::MemoryBarrierDesc conversion{
            .before = {S::Transfer | S::CooperativeVectorConversion, A::TransferWrite | A::MemoryWrite},
            .after = {S::ComputeShader, A::ShaderRead}};
        const auto converted = command.synchronize({.memory = {&conversion, 1}});
        if (device.capabilities().cooperativeVector) {
            REG_REQUIRE(converted); // Exercise the real Vulkan recording/validation entry point.
        } else {
            REG_CHECK(render::hasError(converted, render::Error::InvalidArgument));
        }
        REG_REQUIRE(command.end());
        REG_CHECK(render::hasError(command.synchronize({}), render::Error::InvalidArgument));
        recording.frame.cancel();
        REG_REQUIRE(recording.begin(1));
        REG_CHECK(command.synchronizationStats().calls == 0);
        recording.frame.cancel();
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(SynchronizationScopesTest);

// Capture encoding without submitting work. Restore this device's entry point even on
// an assertion failure; these tests execute serially in the RHI test process.
struct BarrierEncodingCapture {
    inline static BarrierEncodingCapture* active = nullptr;
    PFN_vkCmdPipelineBarrier2& entry;
    PFN_vkCmdPipelineBarrier2 original;
    uint32_t calls = 0;
    std::vector<VkMemoryBarrier2> memory;
    std::vector<VkImageMemoryBarrier2> images;
    explicit BarrierEncodingCapture(render::Device& device)
        : entry(const_cast<VolkDeviceTable*>(render::vulkan::nativeDevice(device).functions)->vkCmdPipelineBarrier2),
          original(entry)
    {
        active = this;
        entry = capture;
    }
    ~BarrierEncodingCapture()
    {
        entry = original;
        active = nullptr;
    }
    static VKAPI_ATTR void VKAPI_CALL capture(VkCommandBuffer, const VkDependencyInfo* dependency)
    {
        ++active->calls;
        active->memory.clear();
        active->images.clear();
        for (uint32_t i = 0; i < dependency->memoryBarrierCount; ++i) {
            active->memory.push_back(dependency->pMemoryBarriers[i]);
        }
        for (uint32_t i = 0; i < dependency->imageMemoryBarrierCount; ++i) {
            active->images.push_back(dependency->pImageMemoryBarriers[i]);
        }
    }
};

class SynchronizationEncodingTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"synchronization.explicitScopes.encoding"}, bench::Layer::RHI, "core", "sync");
    }

    SynchronizationEncodingTest() { type = RHITestType::Command; name = "synchronization_explicit_scopes_and_layouts"; }
    RHITestResult run(RHITestContext& context) override
    {
        using S = render::PipelineStageBits;
        using A = render::AccessBits;
        using L = render::TextureLayout;
        Commands recording;
        REG_REQUIRE(recording.initialize(context.device, context.graphicsQueue));
        REG_REQUIRE(recording.begin(0));
        auto& command = *recording.commands;
        auto texture = context.device.createTexture({.usage = render::TextureUsageBits::Storage | render::TextureUsageBits::Sampled,
            .format = render::Format::RGBA8Unorm, .width = 4, .height = 4});
        REG_CHECK(texture);
        std::unique_ptr<render::Buffer> buffer;
        REG_REQUIRE(makeBuffer(context.device, buffer));
        BarrierEncodingCapture capture(context.device);

        render::TextureBarrierDesc image{.texture = texture->get(), .oldLayout = L::General, .newLayout = L::General};
        render::BufferBarrierDesc bytes{.buffer = buffer.get()};
        REG_REQUIRE(command.synchronize({.textures = {&image, 1}, .buffers = {&bytes, 1}}));
        REG_CHECK(capture.calls == 0); // General layout must not invent accesses.

        image.oldLayout = L::Undefined;
        image.after = {S::ComputeShader, A::ShaderWrite};
        REG_REQUIRE(command.synchronize({.textures = {&image, 1}}));
        REG_CHECK(capture.calls == 1 && capture.images.size() == 1);
        REG_CHECK(capture.images[0].srcStageMask == VK_PIPELINE_STAGE_2_NONE && capture.images[0].srcAccessMask == 0);
        REG_CHECK(capture.images[0].dstStageMask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT &&
            capture.images[0].dstAccessMask == VK_ACCESS_2_SHADER_WRITE_BIT);

        // A semaphore-covered producer needs an empty source scope even when
        // its old layout is defined. Unified layouts must preserve that scope.
        image.oldLayout = L::General;
        image.newLayout = L::ShaderRead;
        image.after = {S::ComputeShader, A::ShaderRead};
        REG_REQUIRE(command.synchronize({.textures = {&image, 1}}));
        if (metallic::render::vulkan::deviceCapabilities(context.device).unifiedImageLayouts) {
            REG_CHECK(capture.memory.size() == 1 && capture.images.empty());
            REG_CHECK(capture.memory[0].srcStageMask == 0 && capture.memory[0].srcAccessMask == 0);
        } else {
            REG_CHECK(capture.images.size() == 1 && capture.memory.empty());
            REG_CHECK(capture.images[0].srcStageMask == 0 && capture.images[0].srcAccessMask == 0);
            REG_CHECK(capture.images[0].newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }

        image.oldLayout = image.newLayout;
        image.before = bytes.before = {S::ComputeShader, A::None};
        image.after = bytes.after = {S::FragmentShader, A::None};
        REG_REQUIRE(command.synchronize({.textures = {&image, 1}, .buffers = {&bytes, 1}}));
        REG_CHECK(capture.memory.size() == 1 && capture.images.empty());
        REG_CHECK(capture.memory[0].srcStageMask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT &&
            capture.memory[0].dstStageMask == VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
        REG_CHECK(capture.memory[0].srcAccessMask == 0 && capture.memory[0].dstAccessMask == 0);
        const auto beforeInvalid = capture.calls;
        bytes.after = {S::None, A::ShaderRead};
        REG_CHECK(render::hasError(command.synchronize({
            .textures = {&image, 1},
            .buffers = {&bytes, 1},
        }), render::Error::InvalidArgument));
        image.newLayout = static_cast<L>(255);
        REG_CHECK(render::hasError(command.synchronize({.textures = {&image, 1}}), render::Error::InvalidArgument));
        image.newLayout = L::Undefined;
        REG_CHECK(render::hasError(command.synchronize({.textures = {&image, 1}}), render::Error::InvalidArgument));
        REG_CHECK(capture.calls == beforeInvalid);
        // NTC combines ordinary copies and cooperative-vector matrix conversions.
        // Exercise the production capability bridge as well as the rule-table encoding.
        const render::MemoryBarrierDesc conversion{
            .before = {S::Transfer | S::CooperativeVectorConversion, A::TransferWrite | A::MemoryWrite},
            .after = {S::ComputeShader, A::ShaderRead}};
        const auto converted = command.synchronize({.memory = {&conversion, 1}});
        if (context.device.capabilities().cooperativeVector) {
            REG_REQUIRE(converted);
            REG_CHECK(capture.calls == beforeInvalid + 1 && capture.memory.size() == 1 && capture.images.empty());
            REG_CHECK(capture.memory[0].srcStageMask ==
                (VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_CONVERT_COOPERATIVE_VECTOR_MATRIX_BIT_NV));
            REG_CHECK(capture.memory[0].srcAccessMask == (VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT));
            REG_CHECK(capture.memory[0].dstStageMask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT &&
                capture.memory[0].dstAccessMask == VK_ACCESS_2_SHADER_READ_BIT);
        } else {
            REG_CHECK(render::hasError(converted, render::Error::InvalidArgument));
            REG_CHECK(capture.calls == beforeInvalid);
        }
        REG_REQUIRE(command.end());
        recording.frame.cancel();
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(SynchronizationEncodingTest);

class PreparedExecutionViewsTest final : public RHITest {
public:
    PreparedExecutionViewsTest() { type = RHITestType::Rendering; name = "prepared_execution_lazy_views_layout_policy"; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::comparisonMetadata({"layouts.optimal.unified.preparedViews.draw.copy"}, bench::Layer::RHI,
            "core", {"core-unified", "unifiedLayouts", bench::Capability::UnifiedLayouts});
    }
    RHITestResult run(RHITestContext& context) override
    {
        constexpr uint32_t extent = 32, bytes = extent * extent * 4;
        std::array<uint8_t, bytes> reference{};
        bool unifiedTested = false;
        std::vector<uint8_t> observations;
        const auto variants = context.deviceDesc ? std::vector<bool>{metallic::render::vulkan::deviceExtensions(*context.deviceDesc).preferUnifiedImageLayouts} : std::vector<bool>{false, true};
        for (bool preferUnified : variants) {
            std::atomic_uint errors{0};
            bench::TestDevice device;
            REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Prepared execution lifetime", .enableValidation = context.enableValidation,
                .validationSink = {[](void* target, const render::ValidationMessage& message) noexcept {
                    if ((message.severity == render::ValidationSeverity::Error) &&
                        (render::hasFlag(message.type, render::ValidationCategory::Validation))) {
                        ++*static_cast<std::atomic_uint*>(target);
                    }
                }, &errors}, .backendExtensions = metallic::render::vulkan::VulkanDeviceExtensions{.preferUnifiedImageLayouts = preferUnified}}).transform([&](auto value) { device = std::move(value); }));
            const bool unified = metallic::render::vulkan::deviceCapabilities(*device).unifiedImageLayouts;
            REG_CHECK(preferUnified || !unified);
            unifiedTested |= unified;
            auto& queue = *device->getQueue(render::QueueType::Graphics);
            std::array<render::ShaderCompileResult, 2> compiled;
            std::array<std::unique_ptr<render::ShaderModule>, 2> modules;
            const char* entries[] = {"triangleVertexMain", "triangleFragmentMain"};
            for (uint32_t i = 0; i < modules.size(); ++i) {
                REG_REQUIRE(render::compileSlangShaderToSpirv({.moduleName = "Features/Samples/Triangle",
                    .entryPointName = entries[i], .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, compiled[i].diagnostics).transform([&](auto value) { compiled[i] = std::move(value); }));
                REG_REQUIRE(device->createShaderModule({
                    .spirv = compiled[i].spirv,
                }).transform([&](auto value) { modules[i] = std::move(value); }));
            }
            auto foreignDevice = bench::createTestDevice(context, {.enableValidation = context.enableValidation}, true);
            REG_CHECK(foreignDevice);
            auto foreign = foreignDevice->get()->createShaderModule({.spirv = compiled[0].spirv});
            REG_CHECK(foreign);
            const render::ShaderStageDesc fragment{modules[1].get()};
            REG_CHECK(render::hasError(device->createGraphicsPipeline({.vertexShader = {foreign->get()},
                .fragmentShader = fragment}), render::Error::InvalidArgument));
            REG_CHECK(render::hasError(device->createGraphicsShaderObjectProgram({.vertexShader = {foreign->get()},
                .fragmentShader = fragment}), render::Error::InvalidArgument));
            REG_CHECK(render::hasError(device->createComputePipeline({.computeShader = {foreign->get()}}), render::Error::InvalidArgument));
            for (const char* entry : std::array<const char*, 2>{nullptr, ""}) {
                REG_CHECK(render::hasError(device->createGraphicsPipeline({.vertexShader = {modules[0].get(), entry},
                    .fragmentShader = fragment}), render::Error::InvalidArgument));
                REG_CHECK(render::hasError(device->createGraphicsShaderObjectProgram({.vertexShader = {modules[0].get(), entry},
                    .fragmentShader = fragment}), render::Error::InvalidArgument));
                REG_CHECK(render::hasError(device->createComputePipeline({.computeShader = {modules[0].get(), entry}}), render::Error::InvalidArgument));
            }
            compiled = {}; // Both executable forms must use the module's owned words.
            std::unique_ptr<render::GraphicsPipeline> pipeline;
            REG_REQUIRE(device->createGraphicsPipeline({
                .vertexShader = {modules[0].get()},
                .fragmentShader = {modules[1].get()},
                .colorFormats = {render::Format::RGBA8Unorm}, .colorAttachmentCount = 1,
            }).transform([&](auto value) { pipeline = std::move(value); }));
            std::unique_ptr<render::GraphicsShaderObjectProgram> program;
            REG_REQUIRE(device->createGraphicsShaderObjectProgram({.vertexShader = {modules[0].get()}, .fragmentShader = {modules[1].get()}}).transform([&](auto value) { program = std::move(value); }));
            std::array<render::PreparedExecution, 3> executions{pipeline->execution(), program->execution(), pipeline->execution()};
            auto invalidState = program->execution({.colorAttachmentCount = 9});
            // Snapshots survive hot replacement of all source objects before recording.
            pipeline.reset(); program.reset(); modules = {};
            render::QueueSubmissionTracker tracker;
            REG_REQUIRE(tracker.initialize(*device, queue));
            Commands recording;
            REG_REQUIRE(recording.initialize(*device, queue));
            std::unique_ptr<render::Semaphore> gate;
            REG_REQUIRE(device->createSemaphore().transform([&](auto value) { gate = std::move(value); }));
            Drain drain{queue, *gate};
            REG_REQUIRE(recording.begin(0));
            auto& command = *recording.commands;
            REG_CHECK(render::hasError(command.bindExecution({}), render::Error::InvalidArgument));
            REG_CHECK(render::hasError(command.bindExecution(invalidState), render::Error::InvalidArgument));
            invalidState = {};
            std::array<std::unique_ptr<render::Buffer>, 3> readbacks;
            std::array<std::weak_ptr<void>, 3> allocations;
            for (uint32_t i = 0; i < executions.size(); ++i) {
                std::unique_ptr<render::Texture> texture;
                REG_REQUIRE(device->createTexture({.usage = render::TextureUsageBits::ColorAttachment | render::TextureUsageBits::TransferSource,
                    .format = render::Format::RGBA8Unorm, .width = extent, .height = extent}).transform([&](auto value) { texture = std::move(value); }));
                std::unique_ptr<render::TextureView> view;
                REG_REQUIRE(device->createTextureView(*texture, {}).transform([&](auto value) { view = std::move(value); }));
                REG_CHECK(!render::vulkan::hasNativeImageView(*view));
                REG_CHECK(render::hasError(device->createTextureView(*texture, {.range = {.baseMip = 1}}).transform([](auto) {}), render::Error::InvalidArgument));
                REG_CHECK(render::vulkan::nativeImageLayout(*view, render::TextureLayout::ColorAttachment) ==
                    (unified ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL));
                REG_CHECK(!render::vulkan::hasNativeImageView(*view));
                allocations[i] = view->retainTexture();
                REG_REQUIRE(device->createBuffer({.size = bytes, .usage = render::BufferUsageBits::TransferDestination,
                    .memoryLocation = render::MemoryLocation::HostReadback}).transform([&](auto value) { readbacks[i] = std::move(value); }));
                render::TextureBarrierDesc barrier{
                    .texture = texture.get(),
                    .oldLayout = render::TextureLayout::Undefined,
                    .newLayout = render::TextureLayout::ColorAttachment,
                    .before = {},
                    .after = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite},
                };
                REG_REQUIRE(command.synchronize({.textures = {&barrier, 1}}));
                render::RenderingAttachmentDesc attachment{.view = view.get(), .layout = render::TextureLayout::ColorAttachment,
                    .loadOp = render::LoadOp::Clear, .clearColor = {0, 0, 0, 1}};
                REG_REQUIRE(command.beginRendering({.renderArea = {0, 0, extent, extent}, .colorAttachments = {&attachment, 1}}));
                REG_CHECK(render::vulkan::hasNativeImageView(*view));
                REG_REQUIRE(command.bindExecution(executions[i]));
                REG_REQUIRE(command.setViewport({0, 0, float(extent), float(extent), 0, 1}));
                command.setScissor({0, 0, extent, extent});
                // Prime the cache, overwrite Vulkan state, then request identical RHI state.
                // Omitting scope invalidation leaves a 1x1 viewport/scissor and breaks readback.
                auto externalRecord = [&]() -> render::Result<> {
                    render::vulkan::ExternalCommandScope scope(command);
                    const auto native = scope.imageView(*view);
                    if (!native) { return render::makeError(native.error()); }
                    const auto same = scope.imageView(*view);
                    if (!same || *native != *same) { return render::makeError(render::Error::InvalidArgument); }
                    const VkViewport tiny{0, 0, 1, 1, 0, 1};
                    const VkRect2D tinyRect{{0, 0}, {1, 1}};
                    scope.functions().vkCmdSetViewportWithCountEXT(scope.commandBuffer(), 1, &tiny);
                    scope.functions().vkCmdSetScissorWithCountEXT(scope.commandBuffer(), 1, &tinyRect);
                    return i == 1 ? render::makeError(render::Error::Failure) : render::Result<>{};
                };
                const auto externalResult = externalRecord();
                REG_CHECK(i == 1 ? render::hasError(externalResult, render::Error::Failure) : bool(externalResult));
                REG_REQUIRE(command.bindExecution(executions[i]));
                REG_REQUIRE(command.setViewport({0, 0, float(extent), float(extent), 0, 1}));
                command.setScissor({0, 0, extent, extent});
                REG_REQUIRE(command.draw(3));
                command.endRendering();
                barrier.oldLayout = render::TextureLayout::ColorAttachment; barrier.before = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite};
                barrier.newLayout = render::TextureLayout::TransferSource; barrier.after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead};
                REG_REQUIRE(command.synchronize({.textures = {&barrier, 1}}));
                REG_REQUIRE((readbacks[i].get())->slice().and_then([&](const auto& bufferSlice) { return command.copyTextureToBuffer({.texture = texture.get(), .buffer = bufferSlice, .width = extent, .height = extent}); }));
                view.reset(); texture.reset();
                REG_CHECK(!allocations[i].expired());
            }
            const auto stats = command.synchronizationStats();
            REG_CHECK(stats.imageTransitions == (unified ? 3 : 6));
            REG_CHECK(stats.memoryBarriers == (unified ? 3 : 0));
            executions = {}; // Only recorded commands now own the native programs.
            REG_REQUIRE(recording.submit(tracker, *gate));
            REG_CHECK(!recording.frame.completion().isComplete());
            REG_REQUIRE(gate->signal(1));
            REG_REQUIRE(recording.frame.wait(5'000'000'000ull));
            for (uint32_t i = 0; i < readbacks.size(); ++i) {
                readbacks[i]->invalidate();
                const auto* pixels = static_cast<const uint8_t*>(readbacks[i]->map());
                REG_CHECK(pixels && pixels[(extent / 2 * extent + extent / 2) * 4] > 0);
                if ((!preferUnified || context.evidence) && i == 0) { std::memcpy(reference.data(), pixels, bytes); }
                bench::readbackEvidence(context, "readback.bin", std::span<const uint8_t>(pixels, bytes));
                observations.insert(observations.end(), pixels, pixels + bytes);
                const bool same = std::memcmp(reference.data(), pixels, bytes) == 0;
                readbacks[i]->unmap();
                REG_CHECK(same);
            }
            REG_REQUIRE(recording.pool->reset());
            REG_REQUIRE(recording.frame.reset());
            for (const auto& allocation : allocations) { REG_CHECK(allocation.expired()); }
            // Cancellation also releases an exported native view without submitting it.
            REG_REQUIRE(recording.begin(1));
            std::weak_ptr<void> cancelled;
            {
                auto texture = device->createTexture({.usage = render::TextureUsageBits::ColorAttachment, .format = render::Format::RGBA8Unorm});
                REG_CHECK(texture);
                auto view = device->createTextureView(**texture, {});
                REG_CHECK(view);
                cancelled = (*view)->retainTexture();
                render::vulkan::ExternalCommandScope scope(command);
                auto native = scope.imageView(**view);
                REG_CHECK(native && *native != VK_NULL_HANDLE);
            }
            REG_CHECK(!cancelled.expired());
            recording.frame.cancel();
            REG_REQUIRE(recording.pool->reset());
            REG_REQUIRE(recording.frame.reset());
            REG_CHECK(cancelled.expired());
            REG_CHECK(errors.load() == 0);
        }
        bench::comparisonEvidence(context, {{"extent", extent}, {"draws", 3}}, observations,
            context.deviceDesc && metallic::render::vulkan::deviceExtensions(*context.deviceDesc).preferUnifiedImageLayouts);
        if (context.evidence) { return RHITestResult::pass("prepared views and three readbacks passed; parent compares layout policies"); }
        return RHITestResult::pass(unifiedTested ? "GENERAL and optimal layouts produced identical PSO/shader-object readback" :
            "Optimal-layout fallback passed; unified image layouts unavailable on this device");
    }
};
METALLIC_REGISTER_RHI_TEST(PreparedExecutionViewsTest);

class ParallelRegistryTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"parameters.parallel.readback"}, bench::Layer::Core, "binding", "binding", {"readback.bin"});
    }

    ParallelRegistryTest() { type = RHITestType::Command; name = "parallel_registry_packets"; }
    RHITestResult run(RHITestContext& context) override
    {
        for (auto mode : {render::SlangDescriptorHeapMode::Mapped, render::SlangDescriptorHeapMode::Native}) {
            auto result = runMode(context, mode);
            if (!result.passed) { return result; }
        }
        return RHITestResult::pass("Four concurrent writers sharing a registry and kernel in mapped/native modes");
    }
private:
    static RHITestResult runMode(RHITestContext& context, render::SlangDescriptorHeapMode mode)
    {
        bench::TestDevice device;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Parallel registry", .enableValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true}).transform([&](auto value) { device = std::move(value); }));
        auto& queue = *device->getQueue(render::QueueType::Graphics);
        std::shared_ptr<render::ResourceRegistry> registry;
        REG_REQUIRE(metallic::render::ResourceRegistry::forDevice(*device).transform([&](auto value) { registry = std::move(value); }));
        render::ComputeKernel kernel;
        std::string log;
        REG_REQUIRE(makeKernel(*device, kernel, log, mode));
        std::unique_ptr<render::Buffer> source, output;
        REG_REQUIRE(makeBuffer(*device, source, 73));
        REG_REQUIRE(makeBuffer(*device, output));
        std::weak_ptr<void> allocation = source->retainAllocation();
        render::RenderFrameContext frame;
        std::array<render::CommandRecordingContext, 4> contexts;
        std::array<render::CommandBuffer*, 4> commands{};
        std::array<render::Result<>, 4> results;
        render::QueueSubmissionTracker tracker;
        REG_REQUIRE(tracker.initialize(*device, queue));
        REG_REQUIRE(frame.begin(0));
        for (uint32_t i = 0; i < contexts.size(); ++i) {
            REG_REQUIRE(contexts[i].initialize(*device, queue));
            REG_REQUIRE(contexts[i].prepare(frame).transform([&](auto value) { commands[i] = value; }));
        }
        std::vector<std::jthread> workers;
        for (uint32_t i = 0; i < contexts.size(); ++i) {
            workers.emplace_back([&, i] {
                results[i] = contexts[i].record([&]() -> render::Result<> {
                    render::ParameterWriter writer(*device, frame, *registry);
                    ProbeParams params{writer.buffer(source.get()), writer.buffer(output.get()), i, i};
                    render::EncodedParameters encoded;
                    auto result = writer.encode(params, kABI).transform([&](auto value) { encoded = std::move(value); });
                    if (result) { result = kernel.dispatch(*commands[i], encoded, 1); }
                    return result ? commands[i]->end() : result;
                });
            });
        }
        workers.clear(); // jthread joins every local resource/parameter writer.
        for (const auto& recorded : results) { REG_REQUIRE(recorded); }
        source.reset();
        kernel.clear();
        REG_CHECK(!allocation.expired());
        REG_REQUIRE(tracker.submit({.commandBuffers = commands}, frame));
        REG_REQUIRE(frame.wait(5'000'000'000ull));
        output->invalidate();
        auto* mapped = output->map();
        REG_CHECK(mapped != nullptr);
        std::array<uint32_t, 4> actual{};
        std::memcpy(actual.data(), mapped, sizeof(actual));
        bench::readbackEvidence(context, "readback.bin", std::span<const uint32_t>(actual));
        output->unmap();
        REG_CHECK((actual == std::array<uint32_t, 4>{73, 74, 75, 76}));
        for (auto& recording : contexts) { REG_REQUIRE(recording.reset()); }
        REG_REQUIRE(frame.reset());
        registry->collect();
        REG_CHECK(allocation.expired());
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(ParallelRegistryTest);

class PreparedDispatchParallelTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"compute.prepared.parallel.lifetime.readback"}, bench::Layer::Core, "binding", "binding", {"readback.bin"}, true);
    }

    PreparedDispatchParallelTest() { type = RHITestType::Rendering; name = "prepared_dispatch_parallel_snapshot_lifetime"; }
    RHITestResult run(RHITestContext& context) override
    {
        for (const auto mode : {render::SlangDescriptorHeapMode::Mapped, render::SlangDescriptorHeapMode::Native}) {
            bench::TestDevice device;
            REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Prepared dispatch snapshot",
                .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}).transform([&](auto value) { device = std::move(value); }));
            auto& queue = *device->getQueue(render::QueueType::Graphics);
            render::ShaderCompileResult shader;
            REG_REQUIRE(render::compileSlangShaderToSpirv({.moduleName = "FrameResourceProbe", .entryPointName = "copyValue",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders", .descriptorHeapMode = mode}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); }));
            render::ComputeProgram programs[2];
            render::ComputeResourceBindingDesc layout[] = {
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::FrameCopyProbeResources, input), .kind = render::ComputeResourceBindingKind::StorageBuffer},
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::FrameCopyProbeResources, output), .kind = render::ComputeResourceBindingKind::StorageBuffer}};
            std::string log;
            for (auto& program : programs) {
                REG_REQUIRE(program.initialize(*device, {
                    .spirv = shader.spirv,
                    .pushConstantSize = 4,
                    .bindings = {layout, 2},
                    .requiresRayQuery = false,
                    .resourceParameterSize = sizeof(metallic::tests::FrameCopyProbeResources),
                }, log));
                std::swap(layout[0], layout[1]);
            }
            std::unique_ptr<render::Buffer> input, output, arguments;
            REG_REQUIRE(makeBuffer(*device, input, 137));
            REG_REQUIRE(makeBuffer(*device, output));
            REG_REQUIRE(makeBuffer(*device, arguments, 1));
            auto* counts = static_cast<uint32_t*>(arguments->map());
            REG_CHECK(counts);
            for (uint32_t i = 0; i < 6; ++i) { counts[i] = 1; }
            arguments->flush(); arguments->unmap();
            std::weak_ptr<void> inputLife = input->retainAllocation(), argumentLife = arguments->retainAllocation();
            render::RenderFrameContext frame;
            render::CommandRecordingContext contexts[2];
            render::QueueSubmissionTracker tracker;
            REG_REQUIRE(tracker.initialize(*device, queue));
            std::unique_ptr<render::Semaphore> gate;
            REG_REQUIRE(device->createSemaphore().transform([&](auto value) { gate = std::move(value); }));
            Drain drain{queue, *gate};
            REG_REQUIRE(frame.begin(0));
            render::PreparedComputeDispatch packets[2];
            render::Result<> outcomes[2];
            uint32_t indices[] = {0, 1, 2};
            const render::ComputeDispatchBinding bindings[] = {{.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::FrameCopyProbeResources, input), .buffer = input.get()}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::FrameCopyProbeResources, output), .buffer = output.get()}};
            std::jthread first([&] {
                outcomes[0] = programs[0].prepareDispatch(frame, {
                    .bindings = {bindings, 2},
                    .pushData = &indices[0],
                    .pushDataSize = 4,
                }).transform([&](auto value) { packets[0] = std::move(value); });
            });
            std::jthread second([&] {
                const render::TestComputeIndirectDispatch items[] = {
                    {.pushData = &indices[1]}, {.pushData = &indices[2], .argumentOffset = 12, .program = &programs[1]}};
                outcomes[1] = programs[0].prepareIndirectBatch(frame, {
                    .bindings = {bindings, 2},
                    .pushDataSize = 4,
                    .indirectArguments = arguments.get(),
                }, items).transform([&](auto value) { packets[1] = std::move(value); });
            });
            first.join(); second.join();
            for (const auto& outcome : outcomes) { REG_REQUIRE(outcome); }
            const auto failed = programs[0].prepareDispatch(frame, {
                .bindings = {bindings, 2},
                .pushData = &indices[0],
                .pushDataSize = 3,
            });
            REG_CHECK(render::hasError(failed, render::Error::InvalidArgument) && packets[0].valid());
            // Preparation owns constant bytes, permutations, descriptors and argument ranges.
            indices[0] = indices[1] = indices[2] = 15;
            input.reset(); arguments.reset(); programs[0].clear(); programs[1].clear();
            REG_CHECK(!inputLife.expired() && !argumentLife.expired());
            render::CommandBuffer* commands[2]{};
            for (uint32_t i = 0; i < 2; ++i) {
                REG_REQUIRE(contexts[i].initialize(*device, queue));
                REG_REQUIRE(contexts[i].prepare(frame).transform([&](auto value) { commands[i] = value; }));
            }
            const render::BufferBarrierDesc barrier{
                .buffer = output.get(),
                .before = {},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
            };
            if (auto commandResult = commands[0]->synchronize({.buffers = {&barrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
            std::jthread recordA([&] { outcomes[0] = contexts[0].record([&]() -> render::Result<> {
                auto recorded = packets[0].record(*commands[0]); return recorded ? commands[0]->end() : recorded; }); });
            std::jthread recordB([&] { outcomes[1] = contexts[1].record([&]() -> render::Result<> {
                auto recorded = packets[1].record(*commands[1]); return recorded ? commands[1]->end() : recorded; }); });
            recordA.join(); recordB.join();
            for (const auto& outcome : outcomes) { REG_REQUIRE(outcome); }
            auto stale = packets[0];
            packets[0] = {}; packets[1] = {};
            const render::SemaphoreSubmitDesc wait{.semaphore = gate.get(), .value = 1};
            REG_REQUIRE(tracker.submit({
                .waitSemaphores = {&wait, 1},
                .commandBuffers = {commands, 2},
            }, frame));
            REG_CHECK(!inputLife.expired() && !argumentLife.expired());
            REG_REQUIRE(gate->signal(1)); REG_REQUIRE(frame.wait());
            output->invalidate();
            auto* values = static_cast<uint32_t*>(output->map());
            REG_CHECK(values);
            bench::readbackEvidence(context, "readback.bin", std::span<const uint32_t>(values, 16));
            const bool correct = values[0] == 137 && values[1] == 137 && values[2] == 137 && values[15] == 0;
            output->unmap(); REG_CHECK(correct);
            for (auto& recording : contexts) { REG_REQUIRE(recording.reset()); }
            REG_REQUIRE(frame.reset()); REG_REQUIRE(frame.begin(1));
            REG_REQUIRE(contexts[0].prepare(frame).transform([&](auto value) { commands[0] = value; }));
            REG_CHECK(!stale.record(*commands[0]));
            stale = {};
            REG_CHECK(inputLife.expired() && argumentLife.expired());
            frame.cancel();
            REG_REQUIRE(contexts[0].reset()); REG_REQUIRE(frame.reset());
        }
        return RHITestResult::pass("Mapped/native: concurrent preparation and recording, frozen constants, indirect permutations, lifetime and stale generation");
    }
};
METALLIC_REGISTER_RHI_TEST(PreparedDispatchParallelTest);

// Standalone packets own their parameter storage; a batch can be prepared and
// recorded after the writer, source wrappers and kernel wrappers are destroyed.
class KernelPreparedDispatchTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"compute.prepared.direct.indirectBatch.readback", "compute.abi.staleTail.contract"}, bench::Layer::Core, "binding", "binding", {"readback.bin"}, true);
    }

    KernelPreparedDispatchTest() { type = RHITestType::Rendering; name = "compute_kernel_prepared_standalone_batch"; }
    RHITestResult run(RHITestContext& context) override
    {
        for (const auto transport : {render::ParameterTransport::DescriptorBuffer, render::ParameterTransport::InlinePush}) {
            for (const auto mode : {render::SlangDescriptorHeapMode::Mapped, render::SlangDescriptorHeapMode::Native}) {
                bench::TestDevice device;
                REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Kernel prepared dispatch",
                    .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
                    .transform([&](auto value) { device = std::move(value); }));
                auto registry = metallic::render::ResourceRegistry::forDevice(*device);
                REG_CHECK(registry);
                auto& queue = *device->getQueue(render::QueueType::Graphics);
                std::unique_ptr<render::Buffer> input, output, arguments;
                REG_REQUIRE(makeBuffer(*device, input, 9));
                REG_REQUIRE(makeBuffer(*device, output));
                REG_REQUIRE(makeBuffer(*device, arguments));
                auto* counts = static_cast<uint32_t*>(arguments->map());
                REG_CHECK(counts);
                for (uint32_t i = 0; i < 6; ++i) { counts[i] = 1; }
                arguments->flush(); arguments->unmap();
                std::weak_ptr<void> inputLife = input->retainAllocation(), argumentLife = arguments->retainAllocation();
                Commands recording;
                REG_REQUIRE(recording.initialize(*device, queue));
                std::unique_ptr<render::Semaphore> gate;
                REG_REQUIRE(device->createSemaphore().transform([&](auto value) { gate = std::move(value); }));
                Drain drain{queue, *gate};
                REG_REQUIRE(recording.commands->begin()); // Deliberately no frame.
                render::PreparedComputeDispatch direct, batch, rejected;
                {
                    render::ComputeKernel kernels[2];
                    std::string log;
                    for (auto& kernel : kernels) { REG_REQUIRE(makeKernel(*device, kernel, log, mode, transport)); }
                    render::ParameterWriter writer(*device, **registry);
                    ProbeParams params{writer.buffer(input.get()), writer.buffer(output.get()), 1, 0};
                    auto first = writer.encode(params, kABI, transport);
                    REG_CHECK(first);
                    REG_CHECK(first->inlineData().empty() == (transport == render::ParameterTransport::DescriptorBuffer));
                    const auto before = (*registry)->stats().parameterBytes;
                    const auto wrongTransport = transport == render::ParameterTransport::InlinePush
                        ? render::ParameterTransport::DescriptorBuffer : render::ParameterTransport::InlinePush;
                    auto mismatch = writer.encode(params, kABI, wrongTransport);
                    REG_CHECK(mismatch && !kernels[0].prepareDispatch(*mismatch, 1));
                    if (transport == render::ParameterTransport::DescriptorBuffer) {
                        REG_CHECK((*registry)->stats().parameterBytes == before);
                    }
                    REG_REQUIRE(kernels[0].prepareDispatch(*first, 1).transform([&](auto value) { direct = std::move(value); }));
                    REG_CHECK(!kernels[0].prepareDispatch(*first, 0));
                    auto wrongAbi = writer.encode(params, kABI + 1, transport);
                    REG_CHECK(wrongAbi && !kernels[0].prepareDispatch(*wrongAbi, 1));
                    REG_CHECK(!kernels[0].prepareIndirectBatch({}));
                    render::ComputeIndirectParameters items[2];
                    for (uint32_t i = 0; i < 2; ++i) {
                        params.add = i + 2; params.index = i + 1;
                        REG_REQUIRE(writer.encode(params, kABI, transport).transform([&](auto value) { items[i].parameters = std::move(value); }));
                        REG_REQUIRE(arguments->slice({12 * i, 12}).transform([&](auto value) { items[i].arguments = std::move(value); }));
                        items[i].kernel = &kernels[i];
                    }
                    REG_REQUIRE(kernels[0].prepareIndirectBatch(items).transform([&](auto value) { batch = std::move(value); }));
                    auto saved = items[1].arguments;
                    items[1].arguments = {};
                    REG_CHECK(!kernels[0].prepareIndirectBatch(items));
                    items[1].arguments = saved;
                    params.add = 999; params.index = 15;
                    REG_REQUIRE(writer.encode(params, kABI, transport).transform([&](auto value) { items[0].parameters = std::move(value); }));
                    render::RenderFrameContext frame;
                    REG_REQUIRE(frame.begin(0));
                    render::ParameterWriter scopedWriter(*device, frame, **registry);
                    const ProbeParams scoped{scopedWriter.buffer(input.get()), scopedWriter.buffer(output.get()), 999, 15};
                    REG_REQUIRE(scopedWriter.encode(scoped, kABI, transport).transform([&](auto value) { items[1].parameters = std::move(value); }));
                    REG_REQUIRE(kernels[0].prepareIndirectBatch(items).transform([&](auto value) { rejected = std::move(value); }));
                    frame.cancel();
                }
                input.reset(); arguments.reset();
                REG_CHECK(!inputLife.expired() && !argumentLife.expired());
                // No prefix of a batch may execute when a later parameter packet is stale.
                REG_CHECK(render::hasError(rejected.record(*recording.commands), render::Error::InvalidArgument));
                rejected = {};
                REG_REQUIRE(direct.record(*recording.commands));
                REG_REQUIRE(batch.record(*recording.commands));
                direct = {}; batch = {};
                REG_REQUIRE(recording.commands->end());
                render::CommandBuffer* submitted[] = {recording.commands.get()};
                REG_REQUIRE(queue.submit({.commandBuffers = submitted}));
                REG_REQUIRE(queue.waitIdle());
                output->invalidate();
                const auto* actual = static_cast<const uint32_t*>(output->map());
                REG_CHECK(actual);
                bench::readbackEvidence(context, "readback.bin", std::span<const uint32_t>(actual, 16));
                const bool correct = actual[0] == 10 && actual[1] == 11 && actual[2] == 12 && actual[15] == 0;
                output->unmap();
                REG_CHECK(correct);
                REG_REQUIRE(recording.pool->reset());
                REG_REQUIRE(recording.commands->begin()); // Reuse releases the submitted command snapshot.
                REG_REQUIRE(recording.commands->end());
                REG_CHECK(inputLife.expired() && argumentLife.expired());
            }
        }
        return RHITestResult::pass("BDA/inline, mapped/native: standalone storage, direct/batch execution, ABI checks, stale-tail rejection and retained allocations");
    }
};
METALLIC_REGISTER_RHI_TEST(KernelPreparedDispatchTest);

// Exercise the common prepared resource-table path in mapped and native modes.
// Two writes to the same word require a memory-only dependency between dispatches.
class BatchMemoryBarrierTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"compute.batch.memoryBarrier.readback", "compute.batch.error.contract"}, bench::Layer::Core, "binding", "sync", {"readback.bin"}, true);
    }

    BatchMemoryBarrierTest() { type = RHITestType::Rendering; name = "compute_batch_memory_barrier_and_error_propagation"; }
    RHITestResult run(RHITestContext& context) override
    {
        for (uint32_t path = 0; path < 2; ++path) {
            bench::TestDevice device;
            REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Batch barriers",
                .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
                .transform([&](auto value) { device = std::move(value); }));
            auto& queue = *device->getQueue(render::QueueType::Graphics);
            render::ShaderCompileResult shader;
            REG_REQUIRE(render::compileSlangShaderToSpirv({
                .moduleName = "BatchBarrierProbe",
                .entryPointName = "batchBarrierMain",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders",
                .descriptorHeapMode = path == 1 ? render::SlangDescriptorHeapMode::Native : render::SlangDescriptorHeapMode::Mapped,
            }, shader.diagnostics).transform([&](auto value) { shader = std::move(value); }));
            const render::ComputeResourceBindingDesc layout{.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::BatchBarrierProbeResources, output), .kind = render::ComputeResourceBindingKind::StorageBuffer};
            render::ComputeProgram program;
            std::string log;
            REG_REQUIRE(program.initialize(*device, {
                .spirv = shader.spirv,
                .bindings = {&layout, 1},
                .requiresRayQuery = false,
                .resourceParameterSize = sizeof(metallic::tests::BatchBarrierProbeResources),
            }, log));
            std::unique_ptr<render::Buffer> output, arguments;
            REG_REQUIRE(makeBuffer(*device, output));
            REG_REQUIRE(makeBuffer(*device, arguments));
            auto* counts = static_cast<uint32_t*>(arguments->map());
            REG_CHECK(counts);
            for (uint32_t i = 0; i < 6; ++i) { counts[i] = 1; }
            arguments->flush(); arguments->unmap();
            Commands recording;
            REG_REQUIRE(recording.initialize(*device, queue));
            render::QueueSubmissionTracker tracker;
            REG_REQUIRE(tracker.initialize(*device, queue));
            std::unique_ptr<render::Semaphore> gate;
            REG_REQUIRE(device->createSemaphore({.initialValue = 1}).transform([&](auto value) { gate = std::move(value); }));
            Drain drain{queue, *gate};
            const render::ComputeDispatchBinding binding{.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::BatchBarrierProbeResources, output), .buffer = output.get()};
            const render::TestComputeIndirectDispatch items[] = {{.argumentOffset = 0}, {.argumentOffset = 12}};
            render::MemoryBarrierDesc memory{
                .before = {render::PipelineStageBits::ComputeShader, render::AccessBits::ShaderWrite},
                .after = {render::PipelineStageBits::ComputeShader, render::AccessBits::ShaderRead | render::AccessBits::ShaderWrite}};
            const render::BarrierDesc barrier{.memory = {&memory, 1}};
            REG_REQUIRE(recording.begin(0));
            render::ComputeDispatchDesc dispatch{
                .commandBuffer = recording.commands.get(),
                .bindings = {&binding, 1},
                .indirectArguments = arguments.get(),
            };
            REG_REQUIRE(program.dispatchIndirectBatch(dispatch, items, barrier));
            REG_CHECK(recording.commands->synchronizationStats().memoryBarriers == 1);
            REG_REQUIRE(recording.submit(tracker, *gate));
            REG_REQUIRE(recording.frame.wait());
            output->invalidate();
            const auto* value = static_cast<const uint32_t*>(output->map());
            REG_CHECK(value);
            const auto actual = *value;
            bench::readbackEvidence(context, "readback.bin", std::span<const uint32_t>(value, 16));
            output->unmap();
            REG_CHECK(actual == 2);

            REG_REQUIRE(recording.begin(1));
            memory.after = {render::PipelineStageBits::Transfer, render::AccessBits::ShaderRead};
            REG_CHECK(render::hasError(program.dispatchIndirectBatch(dispatch, items, barrier), render::Error::InvalidArgument));
            REG_CHECK(recording.commands->synchronizationStats().calls == 0);
            recording.frame.cancel(); // Discard the first dispatch of the rejected batch.
        }
        return RHITestResult::pass("Prepared mapped/native: memory-only ordering and barrier errors");
    }
};
METALLIC_REGISTER_RHI_TEST(BatchMemoryBarrierTest);

// Member manifests validate their bounds and retain slice/root storage.
class ResourceMemberParametersTest final : public RHITest {
public:
    ResourceMemberParametersTest() { type = RHITestType::Resource; name = "resource_member_parameters_and_lifetime"; }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        auto& device = context.device;
        ShaderCompileResult shader;
        REG_REQUIRE(compileSlangShaderToSpirv({.moduleName = "NamedResourceProbe", .entryPointName = "main",
            .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, shader.diagnostics)
            .transform([&](auto value) { shader = std::move(value); }));
        static_assert(!std::is_constructible_v<ComputeResourceMember, uint32_t>);
        static_assert(!std::is_convertible_v<uint32_t, ComputeResourceMember>);
        constexpr auto inputMember = METALLIC_DATA_MEMBER(NamedResourceProbeResources, input);
        constexpr auto outputMember = METALLIC_RESOURCE_MEMBER(NamedResourceProbeResources, output);
        ComputeResourceBindingDesc members[] = {
            {.binding = inputMember, .kind = ComputeResourceBindingKind::DataBuffer, .dataStride = 4, .dataAlignment = 4},
            {.binding = outputMember, .kind = ComputeResourceBindingKind::StorageBuffer}};
        ComputeProgram program;
        std::string log;
        ResourceComputeKernelDesc description{.spirv = shader.spirv, .pushConstantSize = 4,
            .bindings = members, .requiresRayQuery = false, .resourceParameterSize = sizeof(NamedResourceProbeResources)};
        auto missingLayout = description;
        missingLayout.resourceParameterSize = {};
        REG_CHECK(hasError(program.initialize(device, missingLayout, log), Error::InvalidArgument));
        REG_CHECK(log.find("resource parameter size") != std::string::npos);
        members[1].binding = {};
        REG_CHECK(hasError(program.initialize(device, description, log), Error::InvalidArgument));
        members[1].binding = outputMember;
        members[1].kind = ComputeResourceBindingKind::SampledImage;
        REG_CHECK(hasError(program.initialize(device, description, log), Error::InvalidArgument));
        members[1].kind = ComputeResourceBindingKind::StorageBuffer;
        members[1].descriptorCount = 2;
        REG_CHECK(hasError(program.initialize(device, description, log), Error::InvalidArgument));
        members[1].descriptorCount = 1;
        description.resourceParameterSize = 8;
        REG_CHECK(hasError(program.initialize(device, description, log), Error::InvalidArgument));
        description.resourceParameterSize = sizeof(NamedResourceProbeResources);
        // A different shared shape must not alias bytes occupied by the data span.
        members[1].binding = METALLIC_RESOURCE_MEMBER(FrameCopyProbeResources, output);
        REG_CHECK(hasError(program.initialize(device, description, log), Error::InvalidArgument));
        REG_CHECK(log.find("Overlapping") != std::string::npos);
        members[1].binding = outputMember;
        REG_REQUIRE(program.initialize(device, description, log));
        // Caller metadata is borrowed only during initialization.
        members[0].dataStride = 8;
        std::unique_ptr<Buffer> input, output;
        REG_REQUIRE(makeBuffer(device, input));
        REG_REQUIRE(makeBuffer(device, output));
        auto* source = static_cast<uint32_t*>(input->map());
        REG_CHECK(source);
        source[1] = 40;
        input->flush(); input->unmap();
        auto slice = input->slice({4, 4});
        REG_CHECK(slice.has_value());
        Commands recording;
        REG_REQUIRE(recording.initialize(device, context.graphicsQueue));
        REG_REQUIRE(recording.begin(0));
        ComputeDispatchBinding resources[] = {
            {.binding = outputMember, .buffer = output.get()}, {.binding = inputMember, .data = *slice}};
        const uint32_t add = 2;
        auto prepared = program.prepareDispatch(recording.frame, {.bindings = resources,
            .pushData = &add, .pushDataSize = sizeof(add)});
        REG_CHECK(prepared.has_value());
        input.reset(); slice = BufferSlice{};
        resources[1].data = {}; // The prepared packet is now the only source allocation owner.
        REG_REQUIRE(prepared->record(*recording.commands));
        QueueSubmissionTracker tracker;
        REG_REQUIRE(tracker.initialize(device, context.graphicsQueue));
        std::unique_ptr<Semaphore> gate;
        REG_REQUIRE(device.createSemaphore({.initialValue = 1}).transform([&](auto value) { gate = std::move(value); }));
        Drain drain{context.graphicsQueue, *gate};
        REG_REQUIRE(recording.submit(tracker, *gate));
        REG_REQUIRE(recording.frame.wait());
        output->invalidate();
        const auto* values = static_cast<const uint32_t*>(output->map());
        REG_CHECK(values);
        const uint32_t actual = values[0], guard = values[1];
        bench::readbackEvidence(context, "named-resources.bin", std::span<const uint32_t>(values, 16));
        output->unmap();
        REG_CHECK(actual == 42 && guard == 0);
        return RHITestResult::pass("Strong member identities, validated bounds, bounded slice and retained packet");
    }
};
METALLIC_REGISTER_RHI_TEST(ResourceMemberParametersTest);

class ResourceParameterFieldTest final : public RHITest {
public:
    ResourceParameterFieldTest() { type = RHITestType::Resource; name = "named_resource_field_views_and_bounds"; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"compute.named.fields.bounds"}, bench::Layer::Core, "binding", "binding",
            {"resource-field-readback.bin"});
    }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        bench::TestDevice fixture;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Named resource field views",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { fixture = std::move(value); }));
        auto& device = *fixture;
        auto& queue = *device.getQueue(QueueType::Graphics);
        constexpr uint64_t kFieldABI = 0x4649454c44530001ull;
        constexpr uint64_t kShortRootABI = 0x4649454c44530002ull;
        using ShortRoot = std::array<uint32_t, sizeof(NamedComputeParameters) / sizeof(uint32_t) - 1>;
        static_assert(sizeof(NamedComputeParameters) == 24 && sizeof(ShortRoot) == 20);
        constexpr std::array<uint32_t, 64> kFieldOffsets{
            8, 12, 20, 200, 40, 44, 48, 52, 56, 60, 64, 300, 304, 308,
            sizeof(SceneResourceParameters) - sizeof(uint32_t), UINT32_MAX, UINT32_MAX, UINT32_MAX,
            kSceneSceneOffset, kSceneSceneOffset + 4,
            kSceneMaterialSamplerOffset, kSceneMaterialTexturesOffset, kSceneMaterialTexturesOffset + 4, kSceneMaterialTexturesOffset + 8,
            kSceneOpenPBRLUTsOffset, kSceneOpenPBRLUTsOffset + 4, kSceneOpenPBRLUTsOffset + 8,
            kSceneOpenPBRLUTsOffset + 12, kSceneOpenPBRLUTsOffset + 16, kSceneOpenPBRLUTsOffset + 20, kSceneOpenPBRLUTsOffset + 24,
            kSceneRayStreamHeaderOffset, kSceneRayStreamInstancesOffset, kSceneRayStreamPageTableOffset, kSceneRayStreamPagesOffset,
            kSceneLightsOffset, kSceneLightsPdfOffset,
            kSceneEnvironmentOffset, kSceneEnvironmentOffset + 4, kSceneEnvironmentOffset + 8, kSceneEnvironmentOffset + 12,
            kSceneEnvironmentOffset + 16, kSceneEnvironmentOffset + 20, kSceneEnvironmentOffset + 24,
            kSceneMaterialsOffset, kSceneMaterialValuesOffset, kSceneMaterialTexturesOffset, kSceneMaterialTexturesOffset + 4,
            kSceneMaterialTexturesOffset + 8, kSceneMaterialSamplerOffset,
            kSceneRayStreamHeaderOffset, kSceneRayStreamInstancesOffset, kSceneRayStreamPageTableOffset, kSceneRayStreamPagesOffset,
            kSceneLightsOffset, kSceneLightsPdfOffset, kSceneReGIRGridOffset, kSceneEnvironmentMapOffset, kSceneEnvironmentPdfOffset,
            kSceneRayStreamChangesOffset, kSceneStreamPageCountOffset, kSceneTextureSamplingMetadataOffset, kSceneTextureDemandMipOffset, kSceneTextureDemandHitsOffset};
        std::unique_ptr<Buffer> output;
        REG_REQUIRE(device.createBuffer({.size = kFieldOffsets.size() * sizeof(uint32_t), .structureStride = 4, .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::HostReadback, .queueAccess = QueueAccessBits::Graphics})
            .transform([&](auto value) { output = std::move(value); }));
        Commands recording;
        REG_REQUIRE(recording.initialize(device, queue));
        QueueSubmissionTracker tracker;
        REG_REQUIRE(tracker.initialize(device, queue));
        std::unique_ptr<Semaphore> gate;
        REG_REQUIRE(device.createSemaphore({.initialValue = 1}).transform([&](auto value) { gate = std::move(value); }));
        Drain drain{queue, *gate};
        std::vector<uint32_t> evidence;
        uint32_t frame = 0;
        for (auto mode : {SlangDescriptorHeapMode::Mapped, SlangDescriptorHeapMode::Native}) {
            ShaderCompileResult shader;
            REG_REQUIRE(compileSlangShaderToSpirv({.moduleName = "ResourceParameterFieldProbe", .entryPointName = "main",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders", .descriptorHeapMode = mode}, shader.diagnostics)
                .transform([&](auto value) { shader = std::move(value); }));
            ComputeKernel kernel;
            std::string log;
            REG_REQUIRE(kernel.initialize(device, {.spirv = shader.spirv,
                .parameters = parameterAbi<NamedComputeParameters>(kFieldABI)}, log));
            ComputeKernel shortRootKernel;
            REG_REQUIRE(shortRootKernel.initialize(device, {.spirv = shader.spirv,
                .parameters = parameterAbi<ShortRoot>(kShortRootABI)}, log));
            for (uint32_t variant = 0; variant < 4; ++variant) {
                // Arbitrary identities are read back, never resolved. All-ones
                // also verifies that optional-resource sentinels survive slicing.
                std::array<uint32_t, sizeof(SceneResourceParameters) / sizeof(uint32_t)> packet;
                for (uint32_t i = 0; i < packet.size(); ++i) { packet[i] = variant == 2 ? UINT32_MAX : 1000 + i; }
                static_assert(sizeof(packet) == sizeof(SceneResourceParameters));
                REG_REQUIRE(recording.begin(frame++));
                auto registry = ResourceRegistry::forDevice(device);
                REG_CHECK(registry);
                ParameterWriter writer(device, **registry, &recording.frame);
                const auto outputHandle = writer.buffer(output.get());
                std::array<uint32_t, sizeof(SceneResourceParameters) / sizeof(uint32_t) - 1> shortPacket{};
                std::copy_n(packet.begin(), shortPacket.size(), shortPacket.begin());
                auto encoded = variant == 1 ? encodeNamedParameters(writer, shortPacket, outputHandle, kFieldABI) :
                    encodeNamedParameters(writer, packet, outputHandle, kFieldABI);
                REG_CHECK(encoded);
                if (variant == 3) {
                    // The resource span is complete, but the outer root omits
                    // the final constants-count word. No read of a field may
                    // proceed merely because its own resource span is valid.
                    NamedComputeParameters root;
                    root.resources = writer.dataSpan(packet.data(), sizeof(packet), 4, alignof(decltype(packet)));
                    root.constants = writer.dataSpan(&outputHandle, sizeof(outputHandle), 4, alignof(decltype(outputHandle)));
                    ShortRoot shortRoot;
                    std::memcpy(shortRoot.data(), &root, sizeof(shortRoot));
                    encoded = writer.encode(shortRoot, kShortRootABI);
                    REG_CHECK(encoded && encoded->root().count == shortRoot.size());
                }
                auto prepared = (variant == 3 ? shortRootKernel : kernel).prepareDispatch(*encoded, 1);
                REG_CHECK(prepared);
                REG_REQUIRE(prepared->record(*recording.commands));
                REG_REQUIRE(recording.submit(tracker, *gate));
                REG_REQUIRE(recording.frame.wait());
                output->invalidate();
                const auto* mapped = static_cast<const uint32_t*>(output->map());
                REG_CHECK(mapped);
                std::array<uint32_t, kFieldOffsets.size()> actual;
                std::copy_n(mapped, actual.size(), actual.begin());
                output->unmap();
                evidence.insert(evidence.end(), actual.begin(), actual.end());
                for (uint32_t i = 0; i < kFieldOffsets.size(); ++i) {
                    const auto offset = kFieldOffsets[i];
                    REG_CHECK(actual[i] == (variant == 1 || variant == 3 || offset == UINT32_MAX ? 0 : packet[offset / 4]));
                }
            }
        }
        bench::readbackEvidence(context, "resource-field-readback.bin", std::span<const uint32_t>(evidence));
        return RHITestResult::pass("Mapped/native scene views, 64-bit identities and single fields preserve offsets, sentinels and packet/root bounds");
    }
};
METALLIC_REGISTER_RHI_TEST(ResourceParameterFieldTest);

class SceneMaterialReadOverlayTest final : public RHITest {
public:
    SceneMaterialReadOverlayTest() { type = RHITestType::Resource; name = "scene_material_read_overlay_layout"; }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        const char* requested = std::getenv("METALLIC_MATERIAL_READ_OVERLAY");
        if (requested == nullptr || requested[0] == '\0') {
            return RHITestResult::skip("Set METALLIC_MATERIAL_READ_OVERLAY to the frozen candidate Shaders directory");
        }
        const auto root = std::filesystem::path(requested).lexically_normal();
        if (!root.is_absolute() || !std::filesystem::is_regular_file(root / "Modules/SceneSurfaceMaterialReads.slang")) {
            return RHITestResult::fail("The complete frozen material-read overlay is required");
        }
        // Undefined missing/truncated records are deliberately not read. The
        // experiment retains the original complete-record/valid-index contract.
        static_assert(sizeof(SceneMaterialData) == 736);
        static_assert(offsetof(SceneMaterialData, terrainLayerBinding) == 720);
        static_assert(offsetof(SceneMaterialData, baseColor) + 12 == 12);
        static_assert(offsetof(SceneMaterialData, params) + 8 == 40);
        static_assert(offsetof(SceneMaterialData, attenuationColor) + 12 == 92);
        static_assert(offsetof(SceneMaterialData, textureParams) + 8 == 56);
        static_assert(offsetof(SceneMaterialData, rtxcrHairBaseColor) == 112);
        static_assert(offsetof(SceneMaterialData, baseColorTexture) == 176);
        constexpr uint32_t kWords = 36;
        constexpr uint64_t kReadABI = 0x4d41545245414401ull;
        // Two ordinary records and a separate pair indexed by the tagged groom hits.
        constexpr uint32_t kPerBuffer = 2;
        std::array<SceneMaterialData, kPerBuffer * 2> records;
        std::array<uint32_t, kWords * kPerBuffer * 2> expected;
        for (uint32_t i = 0; i < records.size(); ++i) {
            auto& data = records[i];
            data.textureParams[2] = i == 0 ? 1.0f : 2.0f;
            data.textureParams[3] = float((i + 2) % 3);
            data.baseColor[3] = 0.125f + 0.25f * i;
            data.params[2] = 0.125f * (i + 1);
            data.attenuationColor[3] = float(i & 1u);
            data.terrainLayerBinding[1] = kPerBuffer;
            float* groups[]{data.rtxcrHairBaseColor, data.rtxcrHairParams0,
                data.rtxcrHairParams1, data.rtxcrHairDiffuseTint};
            for (uint32_t group = 0; group < 4; ++group) {
                for (uint32_t channel = 0; channel < 4; ++channel) {
                    groups[group][channel] = float(10 + i * 32 + group * 4 + channel);
                }
            }
            auto& texture = data.baseColorTexture;
            texture.textureIndex = i == 0 ? UINT32_MAX : 1337 + i;
            texture.texCoord = i & 1u;
            texture.sourceLodTerm = std::bit_cast<float>(0x12345678u + i);
            texture.sourceMipCount = 0x87654321u - i;
            for (uint32_t channel = 0; channel < 4; ++channel) {
                texture.transform0[channel] = float(100 + i * 16 + channel);
                texture.transform1[channel] = float(104 + i * 16 + channel);
            }
            auto* words = expected.data() + i * kWords;
            words[0] = std::bit_cast<uint32_t>(data.textureParams[2]);
            words[1] = std::bit_cast<uint32_t>(data.textureParams[3]);
            words[2] = i == 0 ? 0u : 1u;
            std::memcpy(words + 3, data.rtxcrHairBaseColor, 64);
            words[19] = std::bit_cast<uint32_t>(data.baseColor[3]);
            words[20] = std::bit_cast<uint32_t>(data.params[2]);
            words[21] = words[1];
            words[22] = i & 1u;
            std::memcpy(words + 23, &texture, sizeof(texture));
            words[35] = words[0];
        }
        bench::TestDevice fixture;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Scene material read overlay layout",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { fixture = std::move(value); }));
        auto& device = *fixture;
        auto& queue = *device.getQueue(QueueType::Graphics);
        std::array<std::unique_ptr<Buffer>, 2> inputs;
        std::unique_ptr<Buffer> output;
        constexpr auto bufferBytes = kPerBuffer * sizeof(SceneMaterialData);
        for (size_t i = 0; i < inputs.size(); ++i) {
            REG_REQUIRE(device.createBuffer({.size = bufferBytes, .structureStride = sizeof(SceneMaterialData),
                .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload,
                .queueAccess = QueueAccessBits::Graphics}).transform([&](auto value) { inputs[i] = std::move(value); }));
            void* data = inputs[i]->map();
            REG_CHECK(data);
            std::memcpy(data, records.data() + i * kPerBuffer, bufferBytes);
            inputs[i]->flush();
            inputs[i]->unmap();
        }
        REG_REQUIRE(device.createBuffer({.size = sizeof(expected) * 2, .structureStride = 4,
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostReadback,
            .queueAccess = QueueAccessBits::Graphics}).transform([&](auto value) { output = std::move(value); }));
        const std::string source = root.string();
        const std::string modules = (root / "Modules").string();
        const std::string interop = (root / "Interop").string();
        const std::string vendor = (root.parent_path() / "External/RTXCR-Material/shaders/include").string();
        const char* searches[]{PROJECT_SOURCE_DIR "/tests/rhi/shaders", modules.c_str(), interop.c_str(), vendor.c_str()};
        constexpr SlangMacroDefine definitions[]{{"METALLIC_CUSTOM_MATERIALS", "0"}, {"METALLIC_HAS_RTXCR", "1"},
            {"METALLIC_GROOM_RAY_TRACING", "1"}};
        const char* capabilities[]{"spvRayQueryKHR"};
        for (auto mode : {SlangDescriptorHeapMode::Mapped, SlangDescriptorHeapMode::Native}) {
            // Reuse the allocation, but never let an unwritten lane pass on the previous dispatch's bytes.
            void* initial = output->map();
            REG_CHECK(initial);
            std::memset(initial, 0xcd, sizeof(expected) * 2);
            output->flush();
            output->unmap();
            ShaderCompileResult shader;
            REG_REQUIRE(compileSlangShaderToSpirv({.moduleName = "SceneMaterialReadProbe", .entryPointName = "main",
                .searchPath = source.c_str(), .additionalSearchPaths = searches, .capabilities = capabilities,
                .macroDefines = definitions, .descriptorHeapMode = mode}, shader.diagnostics)
                .transform([&](auto value) { shader = std::move(value); }));
            ComputeKernel kernel;
            std::string log;
            REG_REQUIRE(kernel.initialize(device, {.spirv = shader.spirv,
                .parameters = parameterAbi<NamedComputeParameters>(kReadABI)}, log));
            Commands recording;
            REG_REQUIRE(recording.initialize(device, queue));
            REG_REQUIRE(recording.begin(0));
            auto registry = ResourceRegistry::forDevice(device);
            REG_CHECK(registry);
            ParameterWriter writer(device, **registry, &recording.frame);
            SceneGroomResourceParameters packet{};
            packet.scene.materials = writer.buffer(inputs[0].get());
            packet.groomMaterials = writer.buffer(inputs[1].get());
            const auto outputHandle = writer.buffer(output.get());
            auto encoded = encodeNamedParameters(writer, packet, outputHandle, kReadABI);
            REG_CHECK(encoded);
            auto prepared = kernel.prepareDispatch(*encoded, kPerBuffer * 2);
            REG_CHECK(prepared);
            REG_REQUIRE(prepared->record(*recording.commands));
            QueueSubmissionTracker tracker;
            REG_REQUIRE(tracker.initialize(device, queue));
            std::unique_ptr<Semaphore> gate;
            REG_REQUIRE(device.createSemaphore({.initialValue = 1}).transform([&](auto value) { gate = std::move(value); }));
            Drain drain{queue, *gate};
            REG_REQUIRE(recording.submit(tracker, *gate));
            REG_REQUIRE(recording.frame.wait());
            output->invalidate();
            const auto* actual = static_cast<const uint32_t*>(output->map());
            REG_CHECK(actual);
            const auto wordCount = expected.size() * 2;
            size_t mismatch = 0;
            while (mismatch < wordCount && actual[mismatch] == expected[mismatch % expected.size()]) { ++mismatch; }
            bench::readbackEvidence(context, mode == SlangDescriptorHeapMode::Mapped ?
                "material-read-mapped.bin" : "material-read-native.bin", std::span<const uint32_t>(actual, wordCount));
            output->unmap();
            if (mismatch < wordCount) {
                return RHITestResult::fail(std::string(mode == SlangDescriptorHeapMode::Mapped ? "Mapped" : "Native") +
                    (mismatch < expected.size() ? " original" : " candidate") +
                    " material " + std::to_string(mismatch % expected.size() / kWords) +
                    " word " + std::to_string(mismatch % kWords) + " differs from CPU record");
            }
        }
        return RHITestResult::pass("Mapped/native ordinary and tagged groom reads match full records and CPU fields at 736-byte stride");
    }
};
METALLIC_REGISTER_RHI_TEST(SceneMaterialReadOverlayTest);

class TypedNamedKernelTest final : public RHITest {
public:
    TypedNamedKernelTest() { type = RHITestType::Resource; name = "typed_named_kernel_parameters_and_lifetime"; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"compute.typed.named.lifetime"}, bench::Layer::Core, "binding", "binding",
            {"typed-named-readback.bin"});
    }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        bench::TestDevice fixture;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Typed named kernel",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { fixture = std::move(value); }));
        auto& device = *fixture;
        auto& queue = *device.getQueue(QueueType::Graphics);
        constexpr uint64_t kABI = 0x544e414d45445001ull;
        struct Resources { ShaderBuffer output; GPUBufferSpan input; };
        static_assert(sizeof(Resources) == 16 && offsetof(Resources, input) == 4);
        std::vector<uint32_t> evidence;
        for (auto mode : {SlangDescriptorHeapMode::Mapped, SlangDescriptorHeapMode::Native}) {
            ShaderCompileResult shader;
            REG_REQUIRE(compileSlangShaderToSpirv({.moduleName = "NamedResourceProbe", .entryPointName = "main",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders", .descriptorHeapMode = mode}, shader.diagnostics)
                .transform([&](auto value) { shader = std::move(value); }));
            ComputeKernel kernel;
            std::string log;
            REG_REQUIRE(kernel.initialize(device, {.spirv = shader.spirv,
                .parameters = parameterAbi<NamedComputeParameters>(kABI)}, log));
            std::unique_ptr<Buffer> input, output;
            REG_REQUIRE(makeBuffer(device, input, 40));
            REG_REQUIRE(makeBuffer(device, output));
            Commands recording;
            REG_REQUIRE(recording.initialize(device, queue));
            REG_REQUIRE(recording.begin(0));
            PreparedComputeDispatch prepared;
            {
                auto registry = ResourceRegistry::forDevice(device);
                REG_CHECK(registry);
                ParameterWriter writer(device, **registry, &recording.frame);
                auto slice = input->slice({0, 4});
                REG_CHECK(slice);
                const Resources resources{writer.buffer(output.get()), writer.bufferSpan<uint32_t>(*slice)};
                const uint32_t add = 2;
                auto wrong = encodeNamedParameters(writer, resources, add, kABI + 1);
                REG_CHECK(wrong && hasError(kernel.prepareDispatch(*wrong, 1), Error::InvalidArgument));
                auto encoded = encodeNamedParameters(writer, resources, add, kABI);
                REG_CHECK(encoded);
                REG_REQUIRE(kernel.prepareDispatch(*encoded, 1).transform([&](auto value) { prepared = std::move(value); }));
            }
            input.reset();
            kernel.clear();
            REG_REQUIRE(prepared.record(*recording.commands));
            QueueSubmissionTracker tracker;
            REG_REQUIRE(tracker.initialize(device, queue));
            std::unique_ptr<Semaphore> gate;
            REG_REQUIRE(device.createSemaphore({.initialValue = 1}).transform([&](auto value) { gate = std::move(value); }));
            Drain drain{queue, *gate};
            REG_REQUIRE(recording.submit(tracker, *gate));
            REG_REQUIRE(recording.frame.wait());
            output->invalidate();
            const auto* values = static_cast<const uint32_t*>(output->map());
            REG_CHECK(values);
            evidence.insert(evidence.end(), values, values + 2);
            output->unmap();
            REG_CHECK(evidence[evidence.size() - 2] == 42 && evidence.back() == 0);
        }
        bench::readbackEvidence(context, "typed-named-readback.bin", std::span<const uint32_t>(evidence));
        return RHITestResult::pass("Mapped/native typed named packets preserve shader ABI, bounds and allocation/executable lifetime");
    }
};
METALLIC_REGISTER_RHI_TEST(TypedNamedKernelTest);

class OptionalNamedResourceParametersTest final : public RHITest {
public:
    OptionalNamedResourceParametersTest()
    {
        type = RHITestType::Resource;
        name = "named_optional_resource_sentinel_and_required_contract";
    }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"compute.named.optional.sentinel", "compute.named.required.validation"},
            bench::Layer::Core, "binding", "binding", {"optional-resource-readback.bin"});
    }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        bench::TestDevice fixture;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Optional named resource contract",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { fixture = std::move(value); }));
        auto& device = *fixture;
        auto* queue = device.getQueue(QueueType::Graphics);
        REG_CHECK(queue != nullptr);
        const ComputeResourceBindingDesc bindings[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(OptionalNamedResourceProbeResources, output), .kind = ComputeResourceBindingKind::StorageBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(OptionalNamedResourceProbeResources, input), .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true}};
        const ComputeResourceBindingDesc requiredBindings[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(OptionalNamedResourceProbeResources, output), .kind = ComputeResourceBindingKind::StorageBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(OptionalNamedResourceProbeResources, input), .kind = ComputeResourceBindingKind::StorageBuffer}};
        std::unique_ptr<Buffer> input, output;
        REG_REQUIRE(makeBuffer(device, input, 42));
        REG_REQUIRE(makeBuffer(device, output));
        Commands recording;
        REG_REQUIRE(recording.initialize(device, *queue));
        QueueSubmissionTracker tracker;
        REG_REQUIRE(tracker.initialize(device, *queue));
        std::unique_ptr<Semaphore> gate;
        REG_REQUIRE(device.createSemaphore({.initialValue = 1}).transform([&](auto value) { gate = std::move(value); }));
        Drain drain{*queue, *gate};
        std::vector<uint32_t> evidence;
        uint32_t frame = 0;
        for (auto mode : {SlangDescriptorHeapMode::Mapped, SlangDescriptorHeapMode::Native}) {
            ShaderCompileResult shader;
            REG_REQUIRE(compileSlangShaderToSpirv({.moduleName = "OptionalNamedResourceProbe", .entryPointName = "main",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders", .descriptorHeapMode = mode}, shader.diagnostics)
                .transform([&](auto value) { shader = std::move(value); }));
            ComputeProgram program, required;
            std::string log;
            REG_REQUIRE(program.initialize(device, {.spirv = shader.spirv, .bindings = bindings,
                .requiresRayQuery = false, .resourceParameterSize = sizeof(OptionalNamedResourceProbeResources)}, log));
            REG_REQUIRE(required.initialize(device, {.spirv = shader.spirv, .bindings = requiredBindings,
                .requiresRayQuery = false, .resourceParameterSize = sizeof(OptionalNamedResourceProbeResources)}, log));
            REG_CHECK(program.kernel.parameterABI() != required.kernel.parameterABI());
            ComputeResourceEncoder equivalent;
            REG_REQUIRE(equivalent.initialize(device, {.bindings = bindings,
                .requiresRayQuery = false, .resourceParameterSize = sizeof(OptionalNamedResourceProbeResources)}, log));
            REG_CHECK(equivalent.parameterABI() == program.kernel.parameterABI());
            const auto previousABI = program.kernel.parameterABI();
            REG_CHECK(hasError(initializeResourceKernel(device, {.bindings = bindings,
                .requiresRayQuery = false, .resourceParameterSize = sizeof(OptionalNamedResourceProbeResources)},
                program.kernel, program.encoder, log), Error::InvalidArgument));
            REG_CHECK(program.valid() && program.kernel.parameterABI() == previousABI &&
                program.encoder.parameterABI() == previousABI);
            // Reuse one program first with the optional input, then without it:
            // omission must clear the previous handle rather than reuse a packet tail.
            for (uint32_t present = 1; present <= 2; ++present) {
                REG_REQUIRE(recording.begin(frame++));
                const ComputeDispatchBinding outputOnly{.binding = METALLIC_RESOURCE_MEMBER(OptionalNamedResourceProbeResources, output), .buffer = output.get()};
                const ComputeDispatchBinding inputOnly{.binding = METALLIC_RESOURCE_MEMBER(OptionalNamedResourceProbeResources, input), .buffer = input.get()};
                // A compatible-looking two-span root cannot pair a kernel with
                // another encoder's required/optional resource contract.
                REG_CHECK(hasError(prepareResourceDispatch(required.kernel, program.encoder, &recording.frame,
                    {.bindings = {&outputOnly, 1}}), Error::InvalidArgument));
                const ComputeIndirectDispatch mismatchedPair{.kernel = &required.kernel, .encoder = &program.encoder};
                REG_CHECK(hasError(prepareResourceDispatch(program.kernel, program.encoder, &recording.frame,
                    {.bindings = {&outputOnly, 1}, .indirectArguments = input.get()}, {&mismatchedPair, 1}), Error::InvalidArgument));
                REG_CHECK(hasError(program.prepareDispatch(recording.frame, {.bindings = {&inputOnly, 1}}), Error::InvalidArgument));
                REG_CHECK(hasError(required.prepareDispatch(recording.frame, {.bindings = {&outputOnly, 1}}), Error::InvalidArgument));
                // Batch substitution must retain the optional/required policy,
                // even when the two programs share the same wire field layout.
                const TestComputeIndirectDispatch incompatible{.program = &required};
                REG_CHECK(hasError(program.prepareIndirectBatch(recording.frame,
                    {.bindings = {&outputOnly, 1}, .indirectArguments = input.get()}, {&incompatible, 1}), Error::InvalidArgument));
                const ComputeDispatchBinding invalidOptional[] = {outputOnly, {.binding = METALLIC_RESOURCE_MEMBER(OptionalNamedResourceProbeResources, input)}};
                REG_CHECK(hasError(program.prepareDispatch(recording.frame, {.bindings = invalidOptional}), Error::InvalidArgument));
                const ComputeDispatchBinding complete[] = {outputOnly, inputOnly};
                auto dispatch = program.prepareDispatch(recording.frame,
                    {.bindings = present == 1 ? std::span<const ComputeDispatchBinding>{complete} :
                        std::span<const ComputeDispatchBinding>{&outputOnly, 1}});
                REG_CHECK(dispatch.has_value());
                REG_REQUIRE(dispatch->record(*recording.commands));
                REG_REQUIRE(recording.submit(tracker, *gate));
                REG_REQUIRE(recording.frame.wait());
                output->invalidate();
                const auto* values = static_cast<const uint32_t*>(output->map());
                REG_CHECK(values != nullptr);
                std::array<uint32_t, 3> actual{values[0], values[1], values[2]};
                output->unmap();
                evidence.insert(evidence.end(), actual.begin(), actual.end());
                if (present == 1) {
                    REG_CHECK(actual[0] != UINT32_MAX && actual[1] == 42 && actual[2] == 1);
                } else {
                    REG_CHECK(actual[0] == UINT32_MAX && actual[1] == 0 && actual[2] == 0);
                }
            }
        }
        bench::readbackEvidence(context, "optional-resource-readback.bin", std::span<const uint32_t>(evidence));
        return RHITestResult::pass("Mapped/native optional omission keeps invalid sentinel; required omissions and invalid present inputs reject");
    }
};
METALLIC_REGISTER_RHI_TEST(OptionalNamedResourceParametersTest);

class CelestialResourceParametersTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"environment.celestial.fixed.slots.abi"}, bench::Layer::Core,
            "binding", "binding", {"celestial-slots-0.bin", "celestial-slots-1.bin",
                "celestial-slots-2.bin", "celestial-slots-3.bin"});
    }
    CelestialResourceParametersTest()
    {
        type = RHITestType::Resource;
        name = "celestial_fixed_slots_named_environment_abi";
    }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        bench::TestDevice fixture;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Celestial named environment ABI",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { fixture = std::move(value); }));
        auto& device = *fixture;
        auto* queue = device.getQueue(QueueType::Graphics);
        REG_CHECK(queue != nullptr);
        ShaderCompileResult shader;
        REG_REQUIRE(compileSlangShaderToSpirv({.moduleName = "CelestialLightingProbe", .entryPointName = "main",
            .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, shader.diagnostics)
            .transform([&](auto value) { shader = std::move(value); }));
        const ComputeResourceBindingDesc bindings[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, environment.celestialLights), .kind = ComputeResourceBindingKind::StorageBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, probeOutput), .kind = ComputeResourceBindingKind::StorageBuffer}};
        ComputeProgram program;
        std::string log;
        const auto initialized = program.initialize(device, {.spirv = shader.spirv, .bindings = bindings,
            .requiresRayQuery = false, .resourceParameterSize = sizeof(render::SceneResourceParameters)}, log);
        if (!initialized) { return RHITestResult::fail(log + ": " + toString(initialized)); }
        std::unique_ptr<Buffer> celestial, output;
        const auto create = [&](std::unique_ptr<Buffer>& buffer, uint32_t size, uint32_t stride) {
            return device.createBuffer({.size = size, .structureStride = stride,
                .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostReadback,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute})
                .transform([&](auto value) { buffer = std::move(value); });
        };
        REG_REQUIRE(create(celestial, sizeof(GPUCelestialLightRecords), sizeof(GPUCelestialLight)));
        REG_REQUIRE(create(output, 128, 16));
        GPUCelestialLightRecords records{};
        records[0] = {.direction = {0.0f, -1.0f, 0.0f}, .angularRadius = 0.00465f,
            .irradiance = {10.0f, 20.0f, 30.0f}, .diskRadiance = {1.0f, 2.0f, 3.0f}, .shadowImportance = 4.0f};
        records[1] = {.direction = {-1.0f, 0.0f, 0.0f}, .angularRadius = 0.006f,
            .irradiance = {2.0f, 3.0f, 5.0f}, .diskRadiance = {6.0f, 7.0f, 8.0f}, .shadowImportance = 9.0f};
        Commands recording;
        REG_REQUIRE(recording.initialize(device, *queue));
        QueueSubmissionTracker tracker;
        REG_REQUIRE(tracker.initialize(device, *queue));
        std::unique_ptr<Semaphore> gate;
        REG_REQUIRE(device.createSemaphore({.initialValue = 1}).transform([&](auto value) { gate = std::move(value); }));
        Drain drain{*queue, *gate};
        const ComputeDispatchBinding resources[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, environment.celestialLights), .buffer = celestial.get()}, {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, probeOutput), .buffer = output.get()}};
        for (uint32_t enabledMask = 0; enabledMask < 4; ++enabledMask) {
            for (uint32_t slot = 0; slot < 2; ++slot) {
                records[slot].flags = (enabledMask & (1u << slot)) != 0 ? 3u : 0u;
            }
            void* mapped = celestial->map();
            REG_CHECK(mapped != nullptr);
            std::memcpy(mapped, records.data(), sizeof(records));
            celestial->flush(); celestial->unmap();
            REG_REQUIRE(recording.begin(enabledMask));
            REG_REQUIRE(program.dispatch({.commandBuffer = recording.commands.get(), .bindings = resources}));
            REG_REQUIRE(recording.submit(tracker, *gate));
            REG_REQUIRE(recording.frame.wait());
            output->invalidate();
            const auto* values = static_cast<const float*>(output->map());
            REG_CHECK(values != nullptr);
            std::array<float, 32> actual{};
            std::memcpy(actual.data(), values, sizeof(actual));
            output->unmap();
            for (uint32_t slot = 0; slot < 2; ++slot) {
                const auto& expected = records[slot];
                const size_t base = slot * 12;
                for (size_t channel = 0; channel < 3; ++channel) {
                    REG_CHECK(actual[base + channel] == -expected.direction[channel]);
                    REG_CHECK(actual[base + 4 + channel] == expected.irradiance[channel]);
                    REG_CHECK(actual[base + 8 + channel] == expected.diskRadiance[channel]);
                    float sum = 0;
                    for (const auto& record : records) { if (record.flags != 0) { sum += record.irradiance[channel]; } }
                    REG_CHECK(actual[24 + channel] == sum);
                }
                REG_CHECK(actual[base + 3] == expected.angularRadius);
                REG_CHECK(std::bit_cast<uint32_t>(actual[base + 7]) == expected.flags);
                REG_CHECK(actual[base + 11] == expected.shadowImportance);
                REG_CHECK(std::bit_cast<uint32_t>(actual[28 + slot]) == (kCelestialLightSourceTag | slot));
                REG_CHECK(actual[30 + slot] == (expected.flags != 0 ? 1.0f : 0.0f));
            }
            bench::readbackEvidence(context, "celestial-slots-" + std::to_string(enabledMask) + ".bin", std::span<const float>(actual));
        }
        return RHITestResult::pass("Nested environment handle, 48-byte fixed Sun/Moon slots, independent enable states and source tags");
    }
};
METALLIC_REGISTER_RHI_TEST(CelestialResourceParametersTest);

class AtmosphereResourceParametersTest final : public RHITest {
public:
    AtmosphereResourceParametersTest()
    {
        type = RHITestType::Resource;
        name = "atmosphere_named_resources_and_parameter_abi";
    }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"environment.atmosphere.named.resources.abi"}, bench::Layer::Core,
            "binding", "binding", {"atmosphere-resources.bin"});
    }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        bench::TestDevice fixture;
        REG_REQUIRE(bench::createTestDevice(context, {.applicationName = "Atmosphere named resource ABI",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { fixture = std::move(value); }));
        auto& device = *fixture;
        auto* queue = device.getQueue(QueueType::Graphics);
        REG_CHECK(queue != nullptr);
        ShaderCompileResult shader;
        REG_REQUIRE(compileSlangShaderToSpirv({.moduleName = "AtmosphereNamedResourceProbe", .entryPointName = "main",
            .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, shader.diagnostics)
            .transform([&](auto value) { shader = std::move(value); }));
        const ComputeResourceBindingDesc bindings[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, environment.atmosphereParameters), .kind = ComputeResourceBindingKind::StorageBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, environment.transmittance), .kind = ComputeResourceBindingKind::SampledImage},
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, environment.multiScattering), .kind = ComputeResourceBindingKind::SampledImage},
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, environment.skyView), .kind = ComputeResourceBindingKind::SampledImage},
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, environment.aerialPerspective), .kind = ComputeResourceBindingKind::StorageBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, environment.cloudShadow), .kind = ComputeResourceBindingKind::SampledImage},
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, probeOutput), .kind = ComputeResourceBindingKind::StorageBuffer}};
        ComputeProgram program;
        std::string log;
        REG_REQUIRE(program.initialize(device, {.spirv = shader.spirv, .bindings = bindings,
            .requiresRayQuery = false, .resourceParameterSize = sizeof(render::SceneResourceParameters)}, log));
        std::unique_ptr<Buffer> parameters, aerial, output;
        const auto create = [&](std::unique_ptr<Buffer>& buffer, uint32_t size, uint32_t stride) {
            return device.createBuffer({.size = size, .structureStride = stride,
                .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostReadback,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute})
                .transform([&](auto value) { buffer = std::move(value); });
        };
        REG_REQUIRE(create(parameters, sizeof(GPUAtmosphereParameters), sizeof(GPUAtmosphereParameters)));
        REG_REQUIRE(create(aerial, 32, 16));
        constexpr size_t parameterFloats = sizeof(GPUAtmosphereParameters) / sizeof(float);
        constexpr size_t aerialOffset = parameterFloats + 4 * 4;
        std::array<float, aerialOffset + 8> actual;
        REG_REQUIRE(create(output, sizeof(actual), 16));
        std::array<float, parameterFloats> expectedParameters;
        for (size_t i = 0; i < expectedParameters.size(); ++i) { expectedParameters[i] = float(i + 1); }
        const std::array<float, 8> expectedAerial{1, 2, 3, 4, 5, 6, 7, 8};
        const auto upload = [&](Buffer& buffer, const auto& data) {
            void* mapped = buffer.map();
            if (!mapped) { return false; }
            std::memcpy(mapped, data.data(), sizeof(data));
            buffer.flush(); buffer.unmap();
            return true;
        };
        REG_CHECK(upload(*parameters, expectedParameters));
        REG_CHECK(upload(*aerial, expectedAerial));
        std::array<std::unique_ptr<Texture>, 4> images;
        std::array<std::unique_ptr<TextureView>, 4> views;
        std::array<TextureBarrierDesc, 4> barriers;
        for (uint32_t i = 0; i < images.size(); ++i) {
            REG_REQUIRE(device.createTexture({.usage = TextureUsageBits::Sampled,
                .format = Format::RGBA32Sfloat, .width = i * 2 + 2, .height = i * 2 + 3})
                .transform([&](auto value) { images[i] = std::move(value); }));
            REG_REQUIRE(device.createTextureView(*images[i], {})
                .transform([&](auto value) { views[i] = std::move(value); }));
            barriers[i] = {.texture = images[i].get(), .oldLayout = TextureLayout::Undefined,
                .newLayout = TextureLayout::ShaderRead, .before = {},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
        }
        Commands recording;
        REG_REQUIRE(recording.initialize(device, *queue));
        QueueSubmissionTracker tracker;
        REG_REQUIRE(tracker.initialize(device, *queue));
        std::unique_ptr<Semaphore> gate;
        REG_REQUIRE(device.createSemaphore({.initialValue = 1}).transform([&](auto value) { gate = std::move(value); }));
        Drain drain{*queue, *gate};
        REG_REQUIRE(recording.begin(0));
        REG_REQUIRE(recording.commands->synchronize({.textures = barriers}));
        const ComputeDispatchBinding resources[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, environment.atmosphereParameters), .buffer = parameters.get()}, {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, environment.transmittance), .textureView = views[0].get()},
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, environment.multiScattering), .textureView = views[1].get()}, {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, environment.skyView), .textureView = views[2].get()},
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, environment.aerialPerspective), .buffer = aerial.get()},
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, environment.cloudShadow), .textureView = views[3].get()},
            {.binding = METALLIC_RESOURCE_MEMBER(render::SceneResourceParameters, probeOutput), .buffer = output.get()}};
        REG_REQUIRE(program.dispatch({.commandBuffer = recording.commands.get(), .bindings = resources}));
        REG_REQUIRE(recording.submit(tracker, *gate));
        REG_REQUIRE(recording.frame.wait());
        output->invalidate();
        const auto* values = static_cast<const float*>(output->map());
        REG_CHECK(values != nullptr);
        std::memcpy(actual.data(), values, sizeof(actual));
        output->unmap();
        for (size_t i = 0; i < expectedParameters.size(); ++i) { REG_CHECK(actual[i] == expectedParameters[i]); }
        for (size_t i = 0; i < 4; ++i) {
            REG_CHECK(actual[parameterFloats + i * 4] == float(i * 2 + 2));
            REG_CHECK(actual[parameterFloats + i * 4 + 1] == float(i * 2 + 3));
        }
        for (size_t i = 0; i < 8; ++i) {
            REG_CHECK(actual[aerialOffset + i] == expectedAerial[i]);
        }
        bench::readbackEvidence(context, "atmosphere-resources.bin", std::span<const float>(actual));
        return RHITestResult::pass("Atmosphere parameter ABI including cloud shape handles, LUTs, cloud shadow and aerial perspective");
    }
};
METALLIC_REGISTER_RHI_TEST(AtmosphereResourceParametersTest);

class RegistryBufferViewTest final : public RHITest {
public:
    RegistryBufferViewTest() { type = RHITestType::Resource; name = "registry_shared_heap_buffer_views_and_recording_lifetime"; }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        auto registry = ResourceRegistry::forDevice(context.device);
        REG_CHECK(registry);
        auto buffer = context.device.createBuffer({.size = 1024,
            .usage = BufferUsageBits::Storage | BufferUsageBits::Constant});
        REG_CHECK(buffer);
        auto fullView = context.device.createBufferView(**buffer, {.type = BufferViewType::Raw});
        auto rangeView = context.device.createBufferView(**buffer,
            {.type = BufferViewType::Raw, .range = {.offset = 256, .size = 256}});
        auto constantView = context.device.createBufferView(**buffer,
            {.type = BufferViewType::Constant, .range = {.offset = 256, .size = 256}});
        REG_CHECK(fullView && rangeView && constantView);
        auto full = (*registry)->bufferView(**fullView);
        auto storage = (*registry)->storageBuffer(**buffer);
        auto range = (*registry)->bufferView(**rangeView);
        auto sameRange = (*registry)->bufferView(**rangeView);
        auto constant = (*registry)->bufferView(**constantView);
        REG_CHECK(full && storage && range && sameRange && constant);
        REG_CHECK(full->shaderIndex() == storage->shaderIndex());
        REG_CHECK(range->shaderIndex() == sameRange->shaderIndex());
        REG_CHECK(range->shaderIndex() != full->shaderIndex());
        REG_CHECK(constant->shaderIndex() != range->shaderIndex());
        REG_CHECK(range->descriptorHandle().valid());
        REG_CHECK((*rangeView)->slice().offset() == 256 && (*rangeView)->slice().size() == 256);
        BufferView empty;
        REG_CHECK(!(*registry)->bufferView(empty));
        std::weak_ptr<void> allocation = (*buffer)->retainAllocation();
        auto* queue = context.device.getQueue(QueueType::Graphics);
        REG_CHECK(queue);
        auto pool = context.device.createCommandPool(*queue);
        REG_CHECK(pool);
        auto commands = (*pool)->createCommandBuffer();
        REG_CHECK(commands);
        REG_REQUIRE((*commands)->begin());
        REG_REQUIRE((*registry)->bind(**commands, std::array{*full, *range, *constant}));
        REG_REQUIRE((*commands)->end());
        full = ResourceLease{}; storage = ResourceLease{}; range = ResourceLease{};
        sameRange = ResourceLease{}; constant = ResourceLease{};
        fullView->reset(); rangeView->reset(); constantView->reset(); buffer->reset();
        (*registry)->collect();
        REG_CHECK(!allocation.expired()); // Recording owns leases even after wrappers are gone.
        REG_REQUIRE((*pool)->reset());
        (*registry)->collect();
        REG_CHECK(allocation.expired());
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(RegistryBufferViewTest);

class RegistryDeviceLifetimeTest final : public RHITest {
public:
    RegistryDeviceLifetimeTest()
    {
        type = RHITestType::Command;
        name = "registry_per_device_state_lifetime";
    }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"registry.device.state.lifetime"}, bench::Layer::Core, "binding", "binding");
    }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        DeviceDesc desc{.applicationName = "Registry device lifetime", .enableValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true};
        if (context.deviceDesc) { desc = *context.deviceDesc; }
        auto created = createDevice(desc);
        REG_CHECK(created);
        std::weak_ptr<ResourceRegistry> weak;
        {
            Device device = std::move(**created);
            std::array<std::shared_ptr<ResourceRegistry>, 8> registries;
            std::vector<std::jthread> workers;
            for (size_t i = 0; i < registries.size(); ++i) {
                workers.emplace_back([&, i] {
                    auto registry = ResourceRegistry::forDevice(device);
                    if (registry) { registries[i] = std::move(*registry); }
                });
            }
            workers.clear();
            REG_CHECK(registries.front());
            for (auto& registry : registries) { REG_CHECK(registry == registries.front()); }
            weak = registries.front();
            registries.fill(nullptr);
            REG_CHECK(!weak.expired()); // Device keeps the singleton even without clients.
            Device moved = std::move(device);
            auto registry = ResourceRegistry::forDevice(moved);
            REG_CHECK(registry && *registry == weak.lock());
            auto other = ResourceRegistry::forDevice(context.device);
            REG_CHECK(other && *other != *registry);
            registry->reset();
            // Move assignment must release attached services before the old VkDevice.
            moved = Device{};
            REG_CHECK(weak.expired());
        }
        REG_CHECK(hasError(ResourceRegistry::forDevice(**created), Error::InvalidArgument));
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(RegistryDeviceLifetimeTest);

#undef REG_REQUIRE
#undef REG_CHECK
} // namespace
} // namespace metallic::tests
