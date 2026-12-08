#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/GroomSimulationParameters.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace metallic::render::builtin_pass {
namespace {

constexpr uint32_t kDefaultGuidePointCapacity = 16384u;
constexpr uint32_t kDefaultSimSegmentCapacity = 65536u;

float simClampFloat(const RenderGraphProperties& p, const char* key, float fallback, float lo, float hi)
{
    const float v = p.value(key, fallback);
    return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
}

void readSimFloat3(const RenderGraphProperties& p, const char* key, std::array<float, 3> fallback, float (&out)[3])
{
    if (p.contains(key) && p.at(key).is_array() && p.at(key).size() == 3u) {
        bool ok = true;
        float vals[3]{};
        for (size_t i = 0; i < 3u; ++i) {
            if (!p.at(key).at(i).is_number()) {
                ok = false;
                break;
            }
            vals[i] = p.at(key).at(i).get<float>();
            if (!std::isfinite(vals[i])) {
                ok = false;
                break;
            }
        }
        if (ok) {
            out[0] = vals[0];
            out[1] = vals[1];
            out[2] = vals[2];
            return;
        }
    }
    out[0] = fallback[0];
    out[1] = fallback[1];
    out[2] = fallback[2];
}

uint32_t parseColliders(const RenderGraphProperties& p, GroomSimColliderCapsule (&out)[kGroomMaxColliders])
{
    uint32_t count = 0u;
    if (!p.contains("colliders") || !p.at("colliders").is_array()) {
        return 0u;
    }
    for (const auto& item : p.at("colliders")) {
        if (count >= kGroomMaxColliders || !item.is_object()) {
            break;
        }
        GroomSimColliderCapsule cap{};
        float p0[3]{0.0f, 0.0f, 0.0f};
        float p1[3]{0.0f, 0.0f, 0.0f};
        float r0 = 0.0f;
        float r1 = 0.0f;
        if (item.contains("center")) {
            readSimFloat3(item, "center", {0.0f, 0.0f, 0.0f}, p0);
            p1[0] = p0[0];
            p1[1] = p0[1];
            p1[2] = p0[2];
            r0 = std::max(item.value("radius", 0.0f), 0.0f);
            r1 = r0;
        }
        else {
            readSimFloat3(item, "p0", {0.0f, 0.0f, 0.0f}, p0);
            readSimFloat3(item, "p1", {p0[0], p0[1], p0[2]}, p1);
            r0 = std::max(item.value("r0", item.value("radius", 0.0f)), 0.0f);
            r1 = std::max(item.value("r1", r0), 0.0f);
        }
        if (!std::isfinite(r0) || !std::isfinite(r1) || (r0 <= 0.0f && r1 <= 0.0f)) {
            continue;
        }
        cap.p0Radius[0] = p0[0];
        cap.p0Radius[1] = p0[1];
        cap.p0Radius[2] = p0[2];
        cap.p0Radius[3] = r0;
        cap.p1Radius[0] = p1[0];
        cap.p1Radius[1] = p1[1];
        cap.p1Radius[2] = p1[2];
        cap.p1Radius[3] = r1;
        out[count++] = cap;
    }
    return count;
}

class GroomSimulateGuidesPass final : public RenderGraphPass
{
public:
    RenderGraphPassKind kind() const override { return RenderGraphPassKind::Unsafe; }

    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{GroomSubsystem::kSubsystemId};
        return required;
    }

    RenderPassReflection reflect(const RenderGraphCompileContext& context) const override
    {
        RenderPassReflection r;
        const scene::Scene* scene =
            context.renderWorld != nullptr ? context.renderWorld->scene() : context.runtimeScene;
        const uint32_t requested = uint32_t(std::clamp(
            properties().value("maxGuidePoints", int(kDefaultGuidePointCapacity)),
            1024,
            int(scene::kMaxStrandSegments)));
        const uint32_t scenePoints = GroomSubsystem::peekSceneGuidePointCount(scene);
        const uint32_t ptCap = std::clamp(std::max(requested, scenePoints), 1024u, scene::kMaxStrandSegments);

        r.addBufferOutput("guideState", "Double-buffered simulated Guide Curve particle state (currPos, prevPos, velocity)")
            .buffer(uint64_t(ptCap) * sizeof(GroomSimGuideState), 16u)
            .transferWrite()
            .stageAccess(RenderGraphResourceAccess::BufferStorageRead);
        return r;
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            runtimeIntSetting("substeps", "XPBD Substeps", 4, 1, 16),
            runtimeIntSetting("constraintIters", "Constraint Iterations", 2, 1, 8),
            runtimeFloatSetting("deltaTime", "Fixed Delta Time (s)", 1.0f / 60.0f, 0.001f, 0.05f),
            runtimeFloat3Setting("gravity", "Gravity (m/s^2)", {0.0f, -9.81f, 0.0f}),
            runtimeFloat3Setting("wind", "Wind Acceleration (m/s^2)", {0.0f, 0.0f, 0.0f}),
            runtimeFloatSetting("windTurbulence", "Wind Turbulence", 0.35f, 0.0f, 2.0f),
            runtimeFloatSetting("damping", "Velocity Damping (1/s)", 2.5f, 0.0f, 20.0f),
            runtimeFloatSetting("stretchCompliance", "Stretch Compliance", 0.0f, 0.0f, 0.01f),
            runtimeFloatSetting("bendCompliance", "Bend Compliance", 0.0005f, 0.0f, 0.1f),
            runtimeFloatSetting("rootStiffness", "Root Shape Stiffness", 12.0f, 0.0f, 60.0f),
            runtimeFloatSetting("collisionMargin", "Collider Margin (m)", 0.004f, 0.0f, 0.05f),
            runtimeFloatSetting("friction", "Collider Friction", 0.35f, 0.0f, 1.0f),
            runtimeFloatSetting("maxSpeed", "Max Particle Speed (m/s)", 6.0f, 0.5f, 30.0f),
            runtimeIntSetting("resetSerial", "Reset Simulation Serial", 0, 0, 1000000),
        };
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        device_ = context.device;
        if (!device_) {
            return makeError(Error::InvalidArgument);
        }
        return ShaderRegistry::instance().getComputeKernel(
            *device_,
            {.moduleName = "Features/Strands/GroomSimulation",
             .entryPointName = "groomSimulateGuidesMain",
             .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<GroomSimulateGuidesParams>(kGroomSimulateGuidesABI),
             .debugName = "GroomSimulateGuides"},
            simKernel_,
            log);
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto outGuideState = context.outputBuffer("guideState");
        if (!outGuideState.valid()) {
            return makeError(Error::InvalidArgument);
        }
        const auto* groomSub = context.subsystem<GroomSubsystem>();
        if (groomSub == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        const GroomSnapshot& snap = groomSub->snapshot();
        if (!snap.hasSimulationData()) {
            return {};
        }

        const uint64_t requiredBytes = uint64_t(snap.guidePointCount) * sizeof(GroomSimGuideState);
        if (outGuideState.desc().size < requiredBytes) {
            return makeError(Error::InvalidArgument);
        }

        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) {
            return makeError(registry.error());
        }
        CommandBuffer& commands = context.commandBuffer();

        const int resetSerial = context.properties().value("resetSerial", 0);
        bool needReset = !persistentState_ ||
            persistentPointCapacity_ < snap.guidePointCount ||
            lastTopologyRevision_ != snap.guideTopologyRevision ||
            lastResetSerial_ != resetSerial;

        if (!persistentState_ || persistentPointCapacity_ < snap.guidePointCount) {
            const uint32_t newCap = std::max(snap.guidePointCount, 4096u);
            auto bufRes = device_->createBuffer(BufferDesc{
                .size = uint64_t(newCap) * sizeof(GroomSimGuideState),
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource |
                    BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::Device,
            });
            if (!bufRes || !*bufRes) {
                return makeError(bufRes ? Error::Failure : bufRes.error());
            }
            if (persistentState_ && context.subsystems() != nullptr) {
                context.subsystems()->retire(persistentState_);
            }
            persistentState_ = std::shared_ptr<Buffer>(std::move(*bufRes));
            persistentPointCapacity_ = newCap;
            needReset = true;
        }

        if (auto r = commands.retainResource(persistentState_); !r) { return r; }
        if (auto r = commands.retainResource(snap.guideCurvesBuffer); !r) { return r; }
        if (auto r = commands.retainResource(snap.guideRestPointsBuffer); !r) { return r; }

        if (needReset) {
            simTime_ = 0.0f;
        }

        const float dt = simClampFloat(context.properties(), "deltaTime", 1.0f / 60.0f, 0.001f, 0.05f);
        float gravity[3]{0.0f, -9.81f, 0.0f};
        float wind[3]{0.0f, 0.0f, 0.0f};
        readSimFloat3(context.properties(), "gravity", {0.0f, -9.81f, 0.0f}, gravity);
        readSimFloat3(context.properties(), "wind", {0.0f, 0.0f, 0.0f}, wind);

        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
        GroomSimulateGuidesParams p{};
        p.guideCurves = writer.bufferSpan<GroomSimGuideCurve>(snap.guideCurvesBuffer.get());
        p.guideRestPoints = writer.bufferSpan<GroomSimGuidePoint>(snap.guideRestPointsBuffer.get());
        p.guideState = writer.bufferSpan<GroomSimGuideState>(persistentState_.get());
        p.guideCount = snap.guideCount;
        p.substeps = uint32_t(std::clamp(context.properties().value("substeps", 4), 1, 16));
        p.constraintIters = uint32_t(std::clamp(context.properties().value("constraintIters", 2), 1, 8));
        p.resetState = needReset ? 1u : 0u;
        p.colliderCount = parseColliders(context.properties(), p.colliders);
        p.gravityDt[0] = gravity[0];
        p.gravityDt[1] = gravity[1];
        p.gravityDt[2] = gravity[2];
        p.gravityDt[3] = dt;
        p.windParams[0] = wind[0];
        p.windParams[1] = wind[1];
        p.windParams[2] = wind[2];
        p.windParams[3] = simClampFloat(context.properties(), "windTurbulence", 0.35f, 0.0f, 2.0f);
        p.simParams0[0] = simClampFloat(context.properties(), "damping", 2.5f, 0.0f, 20.0f);
        p.simParams0[1] = simClampFloat(context.properties(), "stretchCompliance", 0.0f, 0.0f, 0.01f);
        p.simParams0[2] = simClampFloat(context.properties(), "bendCompliance", 0.0005f, 0.0f, 0.1f);
        p.simParams0[3] = simClampFloat(context.properties(), "rootStiffness", 12.0f, 0.0f, 60.0f);
        p.simParams1[0] = simTime_;
        p.simParams1[1] = simClampFloat(context.properties(), "collisionMargin", 0.004f, 0.0f, 0.05f);
        p.simParams1[2] = simClampFloat(context.properties(), "friction", 0.35f, 0.0f, 1.0f);
        p.simParams1[3] = simClampFloat(context.properties(), "maxSpeed", 6.0f, 0.5f, 30.0f);

        auto encoded = writer.encode(p, kGroomSimulateGuidesABI);
        if (!encoded) {
            return makeError(encoded.error());
        }

        // Order prior frame's copyBuffer read / compute write before this frame's in-place XPBD step.
        const MemoryBarrierDesc preSim{
            .before = {PipelineStageBits::Transfer | PipelineStageBits::ComputeShader,
                       AccessBits::TransferRead | AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        };
        if (auto r = commands.synchronize({.memory = {&preSim, 1}}); !r) {
            return r;
        }

        // 1 workgroup (32 threads) per Guide Curve using zero-spill groupshared XPBD solver.
        const uint32_t groups = snap.guideCount;
        {
            auto scope = context.profileScope(commands, "GroomSimulateGuides");
            if (auto r = simKernel_.dispatch(commands, *encoded, groups, 1u, 1u); !r) {
                return r;
            }
        }

        const MemoryBarrierDesc postSimToCopy{
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
        };
        if (auto r = commands.synchronize({.memory = {&postSimToCopy, 1}}); !r) {
            return r;
        }

        const auto srcSlice = persistentState_->slice({0u, requiredBytes});
        const auto dstSlice = outGuideState.buffer()->slice({0u, requiredBytes});
        if (!srcSlice || !dstSlice) {
            return makeError(Error::InvalidArgument);
        }
        if (auto r = commands.copyBuffer(*srcSlice, *dstSlice); !r) {
            return r;
        }

        if (!needReset) {
            simTime_ += dt;
        }
        lastTopologyRevision_ = snap.guideTopologyRevision;
        lastResetSerial_ = resetSerial;
        return {};
    }

private:
    Device* device_ = nullptr;
    ComputeKernel simKernel_;
    std::shared_ptr<Buffer> persistentState_;
    uint32_t persistentPointCapacity_ = 0;
    uint64_t lastTopologyRevision_ = 0;
    int lastResetSerial_ = 0;
    float simTime_ = 0.0f;
};

class GroomInterpolateStrandsPass final : public ComputePass
{
public:
    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{GroomSubsystem::kSubsystemId};
        return required;
    }

    RenderPassReflection reflect(const RenderGraphCompileContext& context) const override
    {
        RenderPassReflection r;
        const scene::Scene* scene =
            context.renderWorld != nullptr ? context.renderWorld->scene() : context.runtimeScene;
        const uint32_t requested = uint32_t(std::clamp(
            properties().value("maxSegments", int(kDefaultSimSegmentCapacity)),
            4096,
            int(scene::kMaxStrandSegments)));
        const uint32_t sceneCount = GroomSubsystem::peekSceneSegmentCount(scene);
        const uint32_t segCap = std::clamp(std::max(requested, sceneCount), 4096u, scene::kMaxStrandSegments);

        r.addBufferInput("guideState", "Simulated Guide Curve states from GroomSimulateGuidesPass").storageRead();
        r.addBufferOutput("segments", "Deformed Hot+Cold strand segments with true previousA/previousB motion")
            .buffer(uint64_t(segCap) * kStrandSegmentTotalStride, 16u)
            .storageWrite()
            .transient(RenderGraphInitialization::FullOverwrite);
        return r;
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            runtimeFloatSetting("clumpScale", "Guide Clumping Scale", 1.0f, 0.0f, 1.0f),
        };
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        device_ = context.device;
        if (!device_) {
            return makeError(Error::InvalidArgument);
        }
        return ShaderRegistry::instance().getComputeKernel(
            *device_,
            {.moduleName = "Features/Strands/GroomSimulation",
             .entryPointName = "groomInterpolateStrandsMain",
             .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<GroomInterpolateStrandsParams>(kGroomInterpolateStrandsABI),
             .debugName = "GroomInterpolateStrands"},
            interpKernel_,
            log);
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto inGuideState = context.inputBuffer("guideState");
        auto outSegments = context.outputBuffer("segments");
        if (!inGuideState.valid() || !outSegments.valid()) {
            return makeError(Error::InvalidArgument);
        }
        const auto* groomSub = context.subsystem<GroomSubsystem>();
        if (groomSub == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        const GroomSnapshot& snap = groomSub->snapshot();
        if (!snap.valid() || snap.segmentCount == 0u) {
            return {};
        }

        if (outSegments.desc().size < kStrandSegmentTotalStride ||
            (outSegments.desc().size % kStrandSegmentTotalStride) != 0u) {
            return makeError(Error::InvalidArgument);
        }
        const uint64_t outSegCap = outSegments.desc().size / kStrandSegmentTotalStride;
        if (outSegCap < snap.segmentCount) {
            return makeError(Error::InvalidArgument);
        }
        const uint64_t outHotBytes = outSegCap * sizeof(StrandSegmentHot);
        const uint64_t outColdBytes = outSegCap * sizeof(StrandSegmentCold);

        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) {
            return makeError(registry.error());
        }
        CommandBuffer& commands = context.commandBuffer();
        if (auto r = commands.retainResource(snap.segmentsBuffer); !r) { return r; }
        if (snap.hasSimulationData()) {
            if (auto r = commands.retainResource(snap.guideCurvesBuffer); !r) { return r; }
            if (auto r = commands.retainResource(snap.guideRestPointsBuffer); !r) { return r; }
            if (auto r = commands.retainResource(snap.segmentBindingsBuffer); !r) { return r; }
        }

        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
        GroomInterpolateStrandsParams p{};
        p.restHot = writer.bufferSpan<StrandSegmentHot>(snap.segmentsBuffer.get(), BufferRange{0u, snap.hotRegionBytes});
        p.restCold = writer.bufferSpan<StrandSegmentCold>(
            snap.segmentsBuffer.get(), BufferRange{snap.hotRegionBytes, snap.coldRegionBytes});
        p.outHot = writer.bufferSpan<StrandSegmentHot>(outSegments.buffer(), BufferRange{0u, outHotBytes});
        p.outCold = writer.bufferSpan<StrandSegmentCold>(outSegments.buffer(), BufferRange{outHotBytes, outColdBytes});
        p.segmentCount = snap.segmentCount;
        p.guideCount = snap.hasSimulationData() ? snap.guideCount : 0u;
        if (snap.hasSimulationData()) {
            p.guideCurves = writer.bufferSpan<GroomSimGuideCurve>(snap.guideCurvesBuffer.get());
            p.guideRestPoints = writer.bufferSpan<GroomSimGuidePoint>(snap.guideRestPointsBuffer.get());
            p.guideState = writer.bufferSpan<GroomSimGuideState>(inGuideState.buffer());
            p.segmentBindings = writer.bufferSpan<GroomSimSegmentBinding>(snap.segmentBindingsBuffer.get());
        }
        p.interpParams[0] = simClampFloat(context.properties(), "clumpScale", 1.0f, 0.0f, 1.0f);
        p.interpParams[1] = 1.0f;

        auto encoded = writer.encode(p, kGroomInterpolateStrandsABI);
        if (!encoded) {
            return makeError(encoded.error());
        }

        const uint32_t groups = (snap.segmentCount + 63u) / 64u;
        using Access = RenderGraphResourceAccess;
        const RenderGraphStageUse uses[] = {
            {"guideState", Access::BufferStorageRead},
            {"segments", Access::BufferStorageWrite},
        };
        const RenderGraphStage stages[] = {
            {"GroomInterpolateStrands",
             uses,
             [&](CommandBuffer& cmd) {
                 auto scope = context.profileScope(cmd, "GroomInterpolateStrands");
                 return interpKernel_.dispatch(cmd, *encoded, groups, 1u, 1u);
             }},
        };
        return context.executeComputeStages(stages);
    }

private:
    Device* device_ = nullptr;
    ComputeKernel interpKernel_;
};

} // namespace

std::unique_ptr<RenderGraphPass> createGroomSimulateGuidesPass()
{
    return std::make_unique<GroomSimulateGuidesPass>();
}

std::unique_ptr<RenderGraphPass> createGroomInterpolateStrandsPass()
{
    return std::make_unique<GroomInterpolateStrandsPass>();
}

} // namespace metallic::render::builtin_pass
