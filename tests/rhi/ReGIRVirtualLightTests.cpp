#include "TestResourceParameters.h"
#include "Runtime/Scene/SceneLighting.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Render/Core/ColorSpace.h"

#include "Runtime/Render/ImportanceSampling.h"
#include "Runtime/Render/ReGIR.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/SceneLightResources.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Core/SlangCompiler.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <numbers>

namespace metallic::tests {
namespace {

#define REGIR_CHECK(condition) \
    do { \
        if (!(condition)) { \
            return RHITestResult::fail(std::string("ReGIR virtual lights: ") + #condition + "; " + log_); \
        } \
    } while (false)

constexpr uint32_t kProbeSampleCount = 65'536;
constexpr uint32_t kProbeLightCapacity = 16;
constexpr uint32_t kReservoirSlots = 4'096;
using ProbeRecord = std::array<float, 4>;

struct ReGIRProbePush {
    float position[3] = {};
    uint32_t sampleCount = kProbeSampleCount;
    uint32_t seedOffset = 0;
    uint32_t padding[3] = {};
};
static_assert(sizeof(ReGIRProbePush) == 32);

struct ReGIRProbeResult {
    std::array<double, 3> mean{};
    std::array<float, 3> exact{};
    std::array<uint32_t, kProbeLightCapacity> selected{};
    std::array<float, kProbeLightCapacity> power{};
    std::array<float, kProbeLightCapacity> pdfWeight{};
    uint32_t nullSamples = 0;
    float rootWeight = 0;
};

float cpuLightPower(const render::GPUPunctualLight& light)
{
    const float luminance = light.colorIntensity[3] * render::color::luminance(
        {light.colorIntensity[0], light.colorIntensity[1], light.colorIntensity[2]});
    if (light.directionType[3] != 1.0f && light.directionType[3] != 2.0f) { return 0.0f; }
    const float solidAngle = light.directionType[3] < 1.5f ? 4.0f * std::numbers::pi_v<float>
        : 2.0f * std::numbers::pi_v<float> *
            ((1.0f - light.spot[0]) + (light.spot[0] - light.spot[1]) / 3.0f);
    return luminance * solidAngle;
}

class ReGIRProbeHarness {
public:
    ~ReGIRProbeHarness()
    {
        if (queue_ != nullptr) { (void)queue_->waitIdle(); }
    }

    RHITestResult initialize(bool validation)
    {
        const auto result = render::createDevice({.applicationName = "ReGIR virtual-light tests",
            .enableValidation = validation, .enableBindlessDescriptorHeap = true}).transform([&](auto rhiValue) { device_ = std::move(rhiValue); });
        if (render::hasError(result, render::Error::Unsupported)) {
            return RHITestResult::skip("ReGIR tests require bindless compute support");
        }
        REGIR_CHECK(result);
        queue_ = device_->getQueue(render::QueueType::Graphics);
        REGIR_CHECK(queue_ != nullptr);
        REGIR_CHECK(device_->createCommandPool(*queue_).transform([&](auto rhiValue) { pool_ = std::move(rhiValue); }));
        REGIR_CHECK(pool_->createCommandBuffer().transform([&](auto rhiValue) { commands_ = std::move(rhiValue); }));
        REGIR_CHECK(pdfCompute_.initialize(*device_, log_));
        REGIR_CHECK(pdf_.initialize(*device_, 4, 4, "ReGIR test power PDF", log_));
        REGIR_CHECK(selector_.initialize(*device_, log_));
        REGIR_CHECK(selector_.ensureGrid(*device_, 1, kReservoirSlots, log_));
        REGIR_CHECK(device_->createTexture({.usage = render::TextureUsageBits::Sampled,
            .format = render::Format::R32Sfloat, .width = 1, .height = 1}).transform([&](auto rhiValue) { dummyEnvironment_ = std::move(rhiValue); }));
        REGIR_CHECK(device_->createTextureView(*dummyEnvironment_, {}).transform([&](auto rhiValue) { dummyEnvironmentView_ = std::move(rhiValue); }));
        render::ShaderCompileResult shader;
        const auto compiled = render::compileSlangShaderToSpirv({.moduleName = "ReGIRVirtualLightProbe",
            .entryPointName = "reGIRVirtualLightProbeMain",
            .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); });
        if (!compiled) { return RHITestResult::fail(shader.diagnostics); }
        const std::array<render::ComputeResourceBindingDesc, 4> bindings{{
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ReGIRVirtualLightProbeResources, output)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ReGIRVirtualLightProbeResources, lights)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ReGIRVirtualLightProbeResources, lightAlias)},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ReGIRVirtualLightProbeResources, lightsPdf), .kind = render::ComputeResourceBindingKind::SampledImage},
        }};
        REGIR_CHECK(program_.initialize(*device_, {
            .spirv = shader.spirv,
            .pushConstantSize = sizeof(ReGIRProbePush),
            .bindings = bindings,
            .requiresRayQuery = false,
            .resourceParameterSize = sizeof(metallic::tests::ReGIRVirtualLightProbeResources),
        }, log_));
        return RHITestResult::pass();
    }

    // Every call replaces the physical-light upload and rebuilds both GPU
    // distributions, matching the edit/deletion path used by the render passes.
    RHITestResult run(const std::vector<render::GPUPunctualLight>& lights,
        const std::array<float, 3>& position, ReGIRProbeResult& output,
        bool halfEmptyReservoir = false, bool invalidGridHeader = false,
        const scene::LightingSettings* cancelledWrapperSettings = nullptr)
    {
        REGIR_CHECK(!lights.empty() && lights.size() <= kProbeLightCapacity + 1);
        render::RenderSubsystemHost samplingHost;
        render::RenderFrameContext samplingFrame;
        render::QueueSubmissionTracker samplingSubmissions;
        render::SceneLightResources wrappedLights;
        struct HostScope {
            render::RenderSubsystemHost& host;
            ~HostScope() { host.shutdown(); }
        } hostScope{samplingHost};
        REGIR_CHECK(pool_->reset());
        if (cancelledWrapperSettings != nullptr) {
            REGIR_CHECK(samplingHost.initialize(*device_, 1, log_));
            REGIR_CHECK(samplingSubmissions.initialize(*device_, *queue_));
            REGIR_CHECK(samplingFrame.begin(frameIndex_));
            REGIR_CHECK(commands_->begin(samplingFrame.submissionContext()));
            REGIR_CHECK(samplingHost.beginFrame(frameIndex_, 0, nullptr, log_, &samplingFrame));
        } else {
            REGIR_CHECK(commands_->begin());
        }
        std::unique_ptr<render::Buffer> lightBuffer;
        REGIR_CHECK(device_->createBuffer({.size = lights.size() * sizeof(render::GPUPunctualLight),
            .usage = render::BufferUsageBits::Storage,
            .memoryLocation = render::MemoryLocation::HostUpload}).transform([&](auto rhiValue) { lightBuffer = std::move(rhiValue); }));
        void* mapped = lightBuffer->map();
        REGIR_CHECK(mapped != nullptr);
        std::memcpy(mapped, lights.data(), lights.size() * sizeof(render::GPUPunctualLight));
        lightBuffer->flush();
        lightBuffer->unmap();
        commands_->hostWriteBarrier();
        if (frameIndex_ == 0) {
            const render::TextureBarrierDesc barrier{
                .texture = dummyEnvironment_.get(),
                .oldLayout = render::TextureLayout::Undefined,
                .newLayout = render::TextureLayout::ShaderRead,
                .before = {},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead},
            };
            if (auto commandResult = commands_->synchronize({.textures = {&barrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        }
        const auto lightCount = static_cast<uint32_t>(lights.size() - 1);
        render::ReGIRBuildParameters parameters;
        parameters.lightCount = lightCount;
        parameters.buildSamples = 32;
        parameters.frameIndex = frameIndex_++;
        parameters.sceneRadius = 1.0f;
        parameters.samplingJitter = 0.0f;
        if (cancelledWrapperSettings != nullptr) {
            REGIR_CHECK(wrappedLights.update(*device_, *commands_, samplingHost,
                nullptr, *cancelledWrapperSettings));
            REGIR_CHECK(wrappedLights.buildSampling(*device_, *commands_, samplingHost,
                parameters, 1, kReservoirSlots, true, log_));
            auto* abandonedPdf = wrappedLights.lightPdfView();
            auto* abandonedGrid = wrappedLights.reGIRBuffer();
            REGIR_CHECK(abandonedPdf != nullptr && abandonedGrid != nullptr);
            // No queue submission occurs here: texture transitions and ReGIR
            // writes exist only in the abandoned command recording.
            REGIR_CHECK(commands_->end());
            samplingHost.endFrame();
            samplingFrame.cancel();
            REGIR_CHECK(samplingFrame.completion().isCancelled());
            REGIR_CHECK(pool_->reset());
            REGIR_CHECK(samplingFrame.begin(frameIndex_));
            REGIR_CHECK(commands_->begin(samplingFrame.submissionContext()));
            REGIR_CHECK(samplingHost.beginFrame(frameIndex_, 0, nullptr, log_, &samplingFrame));
            if (parameters.frameIndex == 0) {
                const render::TextureBarrierDesc retryBarrier{
                    .texture = dummyEnvironment_.get(),
                    .oldLayout = render::TextureLayout::Undefined,
                    .newLayout = render::TextureLayout::ShaderRead,
                    .before = {},
                    .after = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead},
                };
                if (auto commandResult = commands_->synchronize({.textures = {&retryBarrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
            }
            REGIR_CHECK(wrappedLights.update(*device_, *commands_, samplingHost,
                nullptr, *cancelledWrapperSettings));
            REGIR_CHECK(wrappedLights.buildSampling(*device_, *commands_, samplingHost,
                parameters, 1, kReservoirSlots, true, log_));
            REGIR_CHECK(wrappedLights.lightPdfView() != abandonedPdf);
            REGIR_CHECK(wrappedLights.reGIRBuffer() != abandonedGrid);
        } else {
            auto registry = metallic::render::ResourceRegistry::forDevice(*device_);
            REGIR_CHECK(registry);
            const auto before = (*registry)->stats();
            REGIR_CHECK(pdf_.mipView(pdf_.mipCount()) == nullptr);
            REGIR_CHECK(pdfCompute_.buildLocalLights(*commands_, pdf_,
                *lightBuffer, lightCount));
            REGIR_CHECK(selector_.build(*commands_, *pdf_.view(), *lightBuffer, parameters));
            // Neither PDF mip reduction nor ReGIR uploads a parameter/handle table.
            const auto after = (*registry)->stats();
            REGIR_CHECK(after.parameterBytes == before.parameterBytes);
            REGIR_CHECK(after.descriptorWrites - before.descriptorWrites <= pdf_.mipCount() + 3u);
        }

        std::unique_ptr<render::Buffer> syntheticGrid;
        if (halfEmptyReservoir || invalidGridHeader) {
            std::vector<std::array<uint32_t, 4>> slots(kReservoirSlots + render::kReGIRHeaderRecordCount);
            slots[0] = {1, 1, 1, kReservoirSlots};
            slots[1] = {0, 0, 0, std::bit_cast<uint32_t>(2.0f)};
            slots[2] = {invalidGridHeader ? 0u : 0x52454749u, kReservoirSlots, 0, frameIndex_};
            for (uint32_t i = 0; i < kReservoirSlots; ++i) {
                // A zero-weight proposal is retained as null mass. Retrying
                // through the global PDF doubles the estimator's expectation.
                slots[i + render::kReGIRHeaderRecordCount] = (i & 1u) == 0
                    ? std::array<uint32_t, 4>{0, std::bit_cast<uint32_t>(2.0f), 0, 0}
                    : std::array<uint32_t, 4>{UINT32_MAX, 0, 0, 0};
            }
            REGIR_CHECK(device_->createBuffer({.size = slots.size() * sizeof(slots[0]),
                .usage = render::BufferUsageBits::Storage,
                .memoryLocation = render::MemoryLocation::HostUpload}).transform([&](auto rhiValue) { syntheticGrid = std::move(rhiValue); }));
            mapped = syntheticGrid->map();
            REGIR_CHECK(mapped != nullptr);
            std::memcpy(mapped, slots.data(), slots.size() * sizeof(slots[0]));
            syntheticGrid->flush();
            syntheticGrid->unmap();
            commands_->hostWriteBarrier();
        }

        constexpr uint64_t outputBytes = (kProbeSampleCount + 2 + kProbeLightCapacity) * sizeof(ProbeRecord);
        std::unique_ptr<render::Buffer> probe;
        std::unique_ptr<render::Buffer> readback;
        REGIR_CHECK(device_->createBuffer({.size = outputBytes,
            .usage = render::BufferUsageBits::Storage | render::BufferUsageBits::TransferSource,
            .memoryLocation = render::MemoryLocation::Device}).transform([&](auto rhiValue) { probe = std::move(rhiValue); }));
        REGIR_CHECK(device_->createBuffer({.size = outputBytes,
            .usage = render::BufferUsageBits::TransferDestination,
            .memoryLocation = render::MemoryLocation::HostReadback}).transform([&](auto rhiValue) { readback = std::move(rhiValue); }));
        const render::BufferBarrierDesc outputBarrier{
            .buffer = probe.get(),
            .before = {},
            .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
        };
        if (auto commandResult = commands_->synchronize({.buffers = {&outputBarrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        render::TextureView* pdfViews[] = {
            cancelledWrapperSettings != nullptr ? wrappedLights.lightPdfView() : pdf_.view()};
        const std::array<render::ComputeDispatchBinding, 4> bindings{{
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ReGIRVirtualLightProbeResources, output), .buffer = probe.get()},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ReGIRVirtualLightProbeResources, lights), .buffer = cancelledWrapperSettings != nullptr ? wrappedLights.buffer() : lightBuffer.get()},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ReGIRVirtualLightProbeResources, lightAlias), .buffer = cancelledWrapperSettings != nullptr ? wrappedLights.reGIRBuffer()
                : (syntheticGrid ? syntheticGrid.get() : selector_.buffer())},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::ReGIRVirtualLightProbeResources, lightsPdf), .textureViews = {pdfViews, 1}},
        }};
        ReGIRProbePush push;
        std::copy(position.begin(), position.end(), push.position);
        push.seedOffset = frameIndex_;
        REGIR_CHECK(program_.dispatch({
            .commandBuffer = commands_.get(),
            .bindings = bindings,
            .pushData = &push,
            .pushDataSize = sizeof(push),
            .groupCountX = kProbeSampleCount / 256,
        }));
        const std::array transferBarriers{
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
        if (auto commandResult = commands_->synchronize({
            .buffers = transferBarriers,
        }); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        {
            auto sourceSlice = probe.get()->slice({0, outputBytes});
            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
            auto destinationSlice = readback.get()->slice({0, outputBytes});
            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
            if (auto commandResult = commands_->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
        }
        REGIR_CHECK(commands_->end());
        render::CommandBuffer* submissions[] = {commands_.get()};
        if (cancelledWrapperSettings != nullptr) {
            samplingHost.endFrame();
            REGIR_CHECK(samplingSubmissions.submit({.commandBuffers = {submissions, 1}}, samplingFrame));
            REGIR_CHECK(samplingFrame.wait(10'000'000'000ull));
        } else {
            REGIR_CHECK(queue_->submit({.commandBuffers = {submissions, 1}}));
        }
        REGIR_CHECK(queue_->waitIdle());
        readback->invalidate();
        const auto* data = static_cast<const ProbeRecord*>(readback->map());
        REGIR_CHECK(data != nullptr);
        output = {};
        bool finite = true;
        bool indicesValid = true;
        for (uint32_t i = 0; i < kProbeSampleCount; ++i) {
            for (size_t channel = 0; channel < 3; ++channel) {
                finite &= std::isfinite(data[i][channel]) && data[i][channel] >= 0.0f;
                output.mean[channel] += double(data[i][channel]) / kProbeSampleCount;
            }
            const uint32_t selected = std::bit_cast<uint32_t>(data[i][3]);
            if (selected == UINT32_MAX) { ++output.nullSamples; }
            else if (selected < lightCount) { ++output.selected[selected]; }
            else { indicesValid = false; }
        }
        for (size_t channel = 0; channel < 3; ++channel) {
            output.exact[channel] = data[kProbeSampleCount][channel];
        }
        output.rootWeight = data[kProbeSampleCount + 1][0];
        for (uint32_t i = 0; i < kProbeLightCapacity; ++i) {
            output.power[i] = data[kProbeSampleCount + 2 + i][0];
            output.pdfWeight[i] = data[kProbeSampleCount + 2 + i][1];
        }
        readback->unmap();
        REGIR_CHECK(finite && indicesValid);
        for (uint32_t i = 0; i < kProbeLightCapacity; ++i) {
            const float expected = i < lightCount ? cpuLightPower(lights[i + 1]) : 0.0f;
            const float tolerance = std::max(0.00001f, std::abs(expected) * 0.0001f);
            REGIR_CHECK(std::abs(output.power[i] - expected) <= tolerance);
            REGIR_CHECK(std::abs(output.pdfWeight[i] - expected) <= tolerance);
        }
        // The estimator is validated in the fixture's authored Rec.709 basis.
        // Power/PDF and per-sample finite checks above stay in the working basis.
        const auto mean = render::color::toLinearRec709({float(output.mean[0]), float(output.mean[1]), float(output.mean[2])});
        output.mean = {mean[0], mean[1], mean[2]};
        output.exact = render::color::toLinearRec709(output.exact);
        return RHITestResult::pass();
    }

private:
    // Device must outlive every program, resource and command object.
    std::unique_ptr<render::Device> device_;
    render::Queue* queue_ = nullptr;
    std::unique_ptr<render::CommandPool> pool_;
    std::unique_ptr<render::CommandBuffer> commands_;
    render::ImportancePdfCompute pdfCompute_;
    render::ImportancePdfTexture pdf_;
    render::ReGIRLightSelector selector_;
    render::ComputeProgram program_;
    std::unique_ptr<render::Texture> dummyEnvironment_;
    std::unique_ptr<render::TextureView> dummyEnvironmentView_;
    std::string log_;
    uint32_t frameIndex_ = 0;
};

scene::LightingSettings mixedVirtualLights()
{
    scene::LightingSettings settings;
    for (const char* type : {"point", "spot", "point"}) {
        scene::PunctualLight light;
        light.properties.type = type;
        light.position = float3(0, 0, 3);
        light.direction = float3(0, 0, -1);
        const size_t index = settings.lights.size();
        light.properties.color = index == 0 ? float3(1, 0, 0)
            : (index == 1 ? float3(0, 1, 0) : float3(0, 0, 1));
        light.properties.intensity = index == 2 ? 9.0 : 3.0;
        light.properties.intensityUnit = scene::LightUnit::Candela;
        settings.lights.push_back(light);
    }
    return settings;
}

std::vector<render::GPUPunctualLight> withInactiveSlot(const scene::LightingSettings& settings)
{
    auto records = render::buildPunctualLightRecords(nullptr, settings);
    records.insert(records.begin() + 1, render::GPUPunctualLight{});
    records[0].positionRange[0] = static_cast<float>(records.size() - 1);
    return records;
}

RHITestResult expectEstimator(const ReGIRProbeResult& result, const char* phase, double tolerance = 0.12)
{
    for (size_t channel = 0; channel < 3; ++channel) {
        if (std::abs(result.mean[channel] - result.exact[channel]) >
            std::max(0.00001, std::abs(double(result.exact[channel])) * tolerance)) {
            return RHITestResult::fail(std::string(phase) + " channel " + std::to_string(channel) +
                ": estimate=" + std::to_string(result.mean[channel]) +
                ", exact=" + std::to_string(result.exact[channel]));
        }
    }
    return RHITestResult::pass();
}

class ReGIRVirtualLightGPUTest final : public RHITest {
public:
    ReGIRVirtualLightGPUTest()
    {
        type = RHITestType::Rendering;
        name = "regir_virtual_lights_gpu_power_edit_delete";
    }

    RHITestResult run(RHITestContext& context) override
    {
        ReGIRProbeHarness harness;
        auto status = harness.initialize(context.enableValidation);
        if (!status.passed) { return status; }
        auto settings = mixedVirtualLights();
        ReGIRProbeResult inside;
        status = harness.run(withInactiveSlot(settings), {0, 0, 0}, inside);
        if (!status.passed) { return status; }
        status = expectEstimator(inside, "inside grid");
        if (!status.passed) { return status; }
        if (inside.selected[0] != 0 || inside.selected[1] == 0 || inside.selected[2] == 0 ||
            inside.selected[3] == 0 || std::abs(inside.exact[0] - 1.0f / 3.0f) > 0.0001f ||
            std::abs(inside.exact[1] - 1.0f / 3.0f) > 0.0001f || std::abs(inside.exact[2] - 1.0f) > 0.0001f) {
            return RHITestResult::fail("ReGIR omitted a physical light type or sampled an inactive source slot");
        }
        ReGIRProbeResult outside;
        status = harness.run(withInactiveSlot(settings), {0, 0, 1.25f}, outside);
        if (!status.passed) { return status; }
        status = expectEstimator(outside, "outside-grid power-PDF fallback");
        if (!status.passed) { return status; }
        settings.lights[0].properties.intensity *= 2.0;
        settings.lights[1].direction = float3(0, 0, 1);
        ReGIRProbeResult edited;
        status = harness.run(withInactiveSlot(settings), {0, 0, 0}, edited);
        if (!status.passed) { return status; }
        status = expectEstimator(edited, "light edit");
        if (!status.passed) { return status; }
        if (std::abs(edited.exact[0] - 2.0f * inside.exact[0]) > 0.0001f || std::abs(edited.exact[1]) > 0.00001f ||
            std::abs(edited.power[1] - 2.0f * inside.power[1]) > 0.0001f) {
            return RHITestResult::fail("point intensity or spot orientation did not refresh GPU sampling");
        }
        settings.lights.erase(settings.lights.begin());
        settings.lights[0].enabled = false;
        ReGIRProbeResult removed;
        status = harness.run(withInactiveSlot(settings), {0, 0, 0}, removed);
        if (!status.passed) { return status; }
        status = expectEstimator(removed, "delete and disable");
        if (!status.passed) { return status; }
        if (std::abs(removed.exact[0]) > 0.00001f || std::abs(removed.exact[1]) > 0.00001f || std::abs(removed.exact[2] - 1.0f) > 0.0001f ||
            removed.selected[1] != kProbeSampleCount) {
            return RHITestResult::fail("removed light remained in a reused ReGIR/PDF resource");
        }
        settings.lights.clear();
        ReGIRProbeResult empty;
        status = harness.run(render::buildPunctualLightRecords(nullptr, settings), {0, 0, 0}, empty);
        if (!status.passed) { return status; }
        if (empty.nullSamples != kProbeSampleCount || empty.rootWeight != 0.0f ||
            empty.mean != std::array<double, 3>{}) {
            return RHITestResult::fail("zero-light build retained stale ReGIR candidates or PDF mass");
        }
        // A non-empty source table can also carry no emitted power.
        status = harness.run(withInactiveSlot(settings), {0, 0, 0}, empty);
        if (!status.passed) { return status; }
        if (empty.mean != std::array<double, 3>{} || empty.rootWeight != 0.0f) {
            return RHITestResult::fail("all-zero source table produced illumination");
        }
        return RHITestResult::pass("GPU point/spot power, ReGIR and global-PDF estimates, inactive slots and edits/deletion");
    }
};

class ReGIRNullReservoirGPUTest final : public RHITest {
public:
    ReGIRNullReservoirGPUTest()
    {
        type = RHITestType::Rendering;
        name = "regir_virtual_lights_null_reservoir_mass";
    }

    RHITestResult run(RHITestContext& context) override
    {
        ReGIRProbeHarness harness;
        auto status = harness.initialize(context.enableValidation);
        if (!status.passed) { return status; }
        auto settings = mixedVirtualLights();
        settings.lights.erase(settings.lights.begin(), settings.lights.begin() + 2);
        const auto records = render::buildPunctualLightRecords(nullptr, settings);
        ReGIRProbeResult probe;
        status = harness.run(records, {0, 0, 0}, probe, true);
        if (!status.passed) { return status; }
        status = expectEstimator(probe, "half-empty reservoirs", 0.03);
        if (!status.passed) { return status; }
        if (probe.nullSamples < kProbeSampleCount * 45 / 100 ||
            probe.nullSamples > kProbeSampleCount * 55 / 100) {
            return RHITestResult::fail("empty ReGIR slot must remain a null sample, not retry the global PDF");
        }
        for (const bool invalidHeader : {false, true}) {
            status = harness.run(records, invalidHeader ? std::array<float, 3>{0, 0, 0}
                : std::array<float, 3>{0, 0, 2}, probe, true, invalidHeader);
            if (!status.passed) { return status; }
            status = expectEstimator(probe, "global fallback", 0.00001);
            if (!status.passed) { return status; }
            if (probe.nullSamples != 0 || probe.selected[0] != kProbeSampleCount) {
                return RHITestResult::fail("outside/invalid grid did not fall back to the live physical-light PDF");
            }
        }
        return RHITestResult::pass("null RIS probability mass is retained; outside/invalid grid uses global PDF");
    }
};

class ReGIRCancelledSamplingRetryTest final : public RHITest {
public:
    ReGIRCancelledSamplingRetryTest()
    {
        type = RHITestType::Rendering;
        name = "regir_virtual_lights_cancelled_sampling_retry";
    }

    RHITestResult run(RHITestContext& context) override
    {
        ReGIRProbeHarness harness;
        auto status = harness.initialize(context.enableValidation);
        if (!status.passed) { return status; }
        const auto settings = mixedVirtualLights();
        ReGIRProbeResult probe;
        status = harness.run(render::buildPunctualLightRecords(nullptr, settings),
            {0, 0, 0}, probe, false, false, &settings);
        if (!status.passed) { return status; }
        status = expectEstimator(probe, "cancelled wrapper sampling retry");
        if (!status.passed) { return status; }
        if (probe.selected[0] == 0 || probe.selected[1] == 0 || probe.selected[2] == 0 ||
            std::abs(probe.exact[0] - 1.0f / 3.0f) > 0.0001f ||
            std::abs(probe.exact[1] - 1.0f / 3.0f) > 0.0001f || std::abs(probe.exact[2] - 1.0f) > 0.0001f) {
            return RHITestResult::fail("cancelled sampling retry lost live physical-light power");
        }
        return RHITestResult::pass("unsubmitted first build cancelled; replacement PDF/ReGIR retry read back correctly");
    }
};

std::array<uint64_t, 3> rgbEnergy(const render::RenderGraphPreviewRenderer& preview)
{
    std::array<uint64_t, 3> energy{};
    const auto& bytes = preview.readbackBytes();
    for (size_t pixel = 0; pixel < preview.pixels().size(); ++pixel) {
        std::array<float, 4> rgba{};
        std::memcpy(rgba.data(), bytes.data() + pixel * sizeof(rgba), sizeof(rgba));
        const auto rgb = render::color::toLinearRec709({rgba[0], rgba[1], rgba[2]});
        for (size_t channel = 0; channel < 3; ++channel) {
            energy[channel] += uint64_t(std::clamp(rgb[channel], 0.0f, 1.0f) * 255.0f + 0.5f);
        }
    }
    return energy;
}

RHITestResult renderVirtualLightLifecycle(RHITestContext& context, const char* renderer)
{
    render::RenderGraphPreviewRenderer preview;
    auto result = metallic::tests::initializeSharedPreview(preview, context.enableValidation, true);
    if (render::hasError(result, render::Error::Unsupported)) {
        return RHITestResult::skip("virtual-light transport tests require ray query");
    }
    if (!result) { return RHITestResult::fail("virtual-light preview initialization failed"); }
    preview.setRawReadbackEnabled(true);
    preview.setEnvironment({.enabled = false, .visible = false});
    const bool rtxdi = std::string_view(renderer) == "rtxdi";
    render::RenderGraphProperties properties{
        {"path", "Asset/meet_mat.glb"}, {"maxDepth", 1}, {"samples", 4}, {"accumulate", true},
        {"bsdf", renderer}, {"lightSource", "scene"},
        {"temporalReuse", true}, {"spatialReuse", true}, {"environmentSamples", 0},
        {"regirEnabled", true}, {"regirGridSize", 4}, {"regirLightsPerCell", 8},
        {"regirBuildSamples", 8}, {"initialSamples", 8},
        {"camera", {{"eye", {0.0, 0.25, 3.0}}, {"center", {0.0, 0.15, 0.0}}}},
    };
    render::RenderGraph graph;
    graph.addNode(rtxdi ? "SceneRTXDIPass" : "ScenePathTracePass", "Lighting", properties);
    graph.markOutput("Lighting.color");
    auto renderFrames = [&]() -> RHITestResult {
        // The second frame consumes temporal reservoirs / accumulated history.
        for (uint32_t frame = 0; frame < 2; ++frame) {
            const auto rendered = preview.render(graph, 64, 64);
            if (!rendered) {
                if (render::hasError(rendered, render::Error::Unsupported)) {
                    return RHITestResult::skip(preview.lastLog());
                }
                return RHITestResult::fail(std::string(renderer) + ": " + preview.lastLog());
            }
        }
        return RHITestResult::pass();
    };
    auto status = renderFrames();
    if (!status.passed) { return status; }
    const auto dark = preview.pixels();
    const auto darkEnergy = rgbEnergy(preview);
    scene::LightingSettings settings;
    settings.exposureEV100 = 8;
    environment::WorldEnvironment environment;
    environment.sun = {.direction = float3(0.0f, -0.2f, -1.0f), .color = float3(1, 0, 0),
        .illuminance = 1000.0f, .enabled = true};
    if (!preview.setLighting(settings) || !preview.setWorldEnvironment(environment)) {
        return RHITestResult::fail("invalid celestial fixture");
    }
    status = renderFrames();
    if (!status.passed) { return status; }
    auto litEnergy = rgbEnergy(preview);
    if (litEnergy[0] < darkEnergy[0] + 1024 || litEnergy[1] > darkEnergy[1] + 1024 ||
        litEnergy[2] > darkEnergy[2] + 1024) {
        return RHITestResult::fail(std::string(renderer) + " did not transport the red Sun light");
    }
    environment.sun.color = float3(0, 0, 1);
    if (!preview.setWorldEnvironment(environment)) { return RHITestResult::fail("invalid celestial color edit fixture"); }
    status = renderFrames();
    if (!status.passed) { return status; }
    litEnergy = rgbEnergy(preview);
    if (litEnergy[2] < darkEnergy[2] + 1024 || litEnergy[0] > darkEnergy[0] + 1024) {
        return RHITestResult::fail(std::string(renderer) + " retained stale red-light history after a blue edit");
    }
    environment.sun.enabled = false;
    if (!preview.setWorldEnvironment(environment)) { return RHITestResult::fail("could not disable Sun"); }
    auto& light = settings.lights.emplace_back();
    for (const char* localType : {"point", "spot"}) {
        light.properties.type = localType;
        light.properties.intensityUnit = scene::LightUnit::Candela;
        light.properties.intensity = 4000;
        light.properties.range = 10;
        light.properties.color = float3(0, 1, 0);
        light.position = float3(0.0f, 0.25f, 3.0f);
        light.direction = float3(0, 0, -1);
        if (!preview.setLighting(settings)) { return RHITestResult::fail("invalid local-light fixture"); }
        status = renderFrames();
        if (!status.passed) { return status; }
        litEnergy = rgbEnergy(preview);
        if (litEnergy[1] < darkEnergy[1] + 1024 || litEnergy[0] > darkEnergy[0] + 1024 ||
            litEnergy[2] > darkEnergy[2] + 1024) {
            return RHITestResult::fail(std::string(renderer) + " did not transport the green scene " + localType);
        }
    }
    std::string outputMessage;
    if (!saveRgba8Png(context.outputDirectory / (std::string("regir-virtual-") + renderer + ".png"),
            reinterpret_cast<const uint8_t*>(preview.pixels().data()), 64, 64, outputMessage)) {
        return RHITestResult::fail(outputMessage);
    }
    settings.lights.clear();
    settings.exposureEV100 = 0;
    if (!preview.setLighting(settings)) { return RHITestResult::fail("could not delete virtual lights"); }
    status = renderFrames();
    if (!status.passed) { return status; }
    if (preview.pixels() != dark) {
        return RHITestResult::fail(std::string(renderer) + " retained illumination after deleting all virtual lights");
    }
    return RHITestResult::pass(std::string(renderer) + ": celestial/point/spot RGB transport and edit/delete history invalidation");
}

class ReGIRStandardPathTraceLightsTest final : public RHITest {
public:
    ReGIRStandardPathTraceLightsTest()
    {
        type = RHITestType::Rendering;
        name = "regir_virtual_lights_standard_path_trace_render";
    }
    RHITestResult run(RHITestContext& context) override
    {
        return renderVirtualLightLifecycle(context, "standard");
    }
};

class ReGIROpenPBRPathTraceLightsTest final : public RHITest {
public:
    ReGIROpenPBRPathTraceLightsTest()
    {
        type = RHITestType::Rendering;
        name = "regir_virtual_lights_openpbr_path_trace_render";
    }
    RHITestResult run(RHITestContext& context) override
    {
        return renderVirtualLightLifecycle(context, "openpbr");
    }
};

class ReGIRRTXDIVirtualLightsTest final : public RHITest {
public:
    ReGIRRTXDIVirtualLightsTest()
    {
        type = RHITestType::Rendering;
        name = "regir_virtual_lights_rtxdi_temporal_render";
    }
    RHITestResult run(RHITestContext& context) override
    {
        return renderVirtualLightLifecycle(context, "rtxdi");
    }
};

METALLIC_REGISTER_RHI_TEST(ReGIRVirtualLightGPUTest);
METALLIC_REGISTER_RHI_TEST(ReGIRNullReservoirGPUTest);
METALLIC_REGISTER_RHI_TEST(ReGIRCancelledSamplingRetryTest);
METALLIC_REGISTER_RHI_TEST(ReGIRStandardPathTraceLightsTest);
METALLIC_REGISTER_RHI_TEST(ReGIROpenPBRPathTraceLightsTest);
METALLIC_REGISTER_RHI_TEST(ReGIRRTXDIVirtualLightsTest);

#undef REGIR_CHECK

} // namespace
} // namespace metallic::tests
