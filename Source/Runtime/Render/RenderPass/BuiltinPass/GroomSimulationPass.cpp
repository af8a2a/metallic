#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/GroomSimulationParameters.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/Subsystem/CharacterRigSubsystem.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace metallic::render::builtin_pass {
namespace {

constexpr uint32_t kDefaultGuidePointCapacity = 16384u;
constexpr uint32_t kDefaultSimSegmentCapacity = 65536u;
constexpr uint32_t kDefaultScalpVertexCapacity = 32768u;
constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;

struct GroomPassRestEntry
{
    const Buffer* buffer = nullptr;
    const Device* device = nullptr;
    uint64_t frameIndex = 0;
    uint64_t geometryRevision = 0;
    uint64_t guideTopologyRevision = 0;
    bool atRest = false;
};

std::mutex& groomPassRestMutex()
{
    static std::mutex mutex;
    return mutex;
}

std::vector<GroomPassRestEntry>& groomPassRestEntries()
{
    static std::vector<GroomPassRestEntry> entries;
    return entries;
}

void publishGroomBufferRestState(
    const Buffer* buffer,
    const Device* device,
    uint64_t frameIndex,
    uint64_t geometryRevision,
    uint64_t guideTopologyRevision,
    bool atRest)
{
    if (buffer == nullptr || device == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(groomPassRestMutex());
    auto& entries = groomPassRestEntries();
    for (auto& entry : entries) {
        if (entry.buffer == buffer && entry.device == device) {
            entry.frameIndex = frameIndex;
            entry.geometryRevision = geometryRevision;
            entry.guideTopologyRevision = guideTopologyRevision;
            entry.atRest = atRest;
            return;
        }
    }
    if (entries.size() >= 64u) {
        entries.erase(entries.begin());
    }
    entries.push_back({buffer, device, frameIndex, geometryRevision, guideTopologyRevision, atRest});
}

bool queryGroomBufferAtRest(
    const Buffer* buffer,
    const Device* device,
    uint64_t frameIndex,
    uint64_t geometryRevision,
    uint64_t guideTopologyRevision)
{
    if (buffer == nullptr || device == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(groomPassRestMutex());
    for (const auto& entry : groomPassRestEntries()) {
        if (entry.buffer == buffer &&
            entry.device == device &&
            entry.frameIndex == frameIndex &&
            entry.geometryRevision == geometryRevision &&
            entry.guideTopologyRevision == guideTopologyRevision) {
            return entry.atRest;
        }
    }
    return false;
}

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

uint32_t parseColliders(
    const RenderGraphProperties& p,
    const GroomSnapshot& snap,
    const CharacterRigSubsystem* rigSub,
    const scene::Scene* scene,
    GroomSimColliderCapsule (&out)[kGroomMaxColliders])
{
    uint32_t count = 0u;
    if (p.contains("colliders") && p.at("colliders").is_array()) {
        for (const auto& item : p.at("colliders")) {
            if (count >= kGroomMaxColliders || !item.is_object()) {
                break;
            }
            GroomSimColliderCapsule cap{};
            if (item.contains("radii") || item.value("type", std::string{}) == "ellipsoid") {
                float center[3]{0.0f, 0.0f, 0.0f};
                float radii[3]{0.0f, 0.0f, 0.0f};
                readSimFloat3(item, "center", {0.0f, 0.0f, 0.0f}, center);
                readSimFloat3(item, "radii", {0.0f, 0.0f, 0.0f}, radii);
                if (!std::isfinite(radii[0]) || !std::isfinite(radii[1]) || !std::isfinite(radii[2]) ||
                    radii[0] <= 0.0f || radii[1] <= 0.0f || radii[2] <= 0.0f) {
                    continue;
                }
                cap.p0Radius[0] = center[0];
                cap.p0Radius[1] = center[1];
                cap.p0Radius[2] = center[2];
                cap.p0Radius[3] = -1.0f;
                cap.p1Radius[0] = radii[0];
                cap.p1Radius[1] = radii[1];
                cap.p1Radius[2] = radii[2];
                cap.p1Radius[3] = 0.0f;
                out[count++] = cap;
                continue;
            }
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
    }
    if (p.value("autoHeadColliders", true) && snap.autoColliderCount > 0u) {
        const uint32_t autoCount = std::min(snap.autoColliderCount, kGroomMaxColliders);
        if (rigSub != nullptr && rigSub->hasActiveRigForScene(scene)) {
            GroomSimColliderCapsule transformed[kGroomMaxColliders]{};
            const uint32_t xCount = rigSub->transformGroomAutoColliders(
                scene,
                std::span<const GroomSimColliderCapsule>(snap.autoColliders.data(), autoCount),
                transformed);
            for (uint32_t i = 0u; i < xCount && count < kGroomMaxColliders; ++i) {
                out[count++] = transformed[i];
            }
        } else {
            for (uint32_t i = 0u; i < autoCount && count < kGroomMaxColliders; ++i) {
                out[count++] = snap.autoColliders[i];
            }
        }
    }
    return count;
}

class GroomDeformScalpPass final : public RenderGraphPass
{
public:
    RenderGraphPassKind kind() const override { return RenderGraphPassKind::Unsafe; }

    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{
            GroomSubsystem::kSubsystemId,
            CharacterRigSubsystem::kSubsystemId,
        };
        return required;
    }

    RenderPassReflection reflect(const RenderGraphCompileContext& context) const override
    {
        RenderPassReflection r;
        const scene::Scene* scene =
            context.renderWorld != nullptr ? context.renderWorld->scene() : context.runtimeScene;
        const uint32_t requested = uint32_t(std::clamp(
            properties().value("maxScalpVertices", int(kDefaultScalpVertexCapacity)),
            1024,
            1048576));
        const uint32_t sceneVerts = GroomSubsystem::peekSceneScalpVertexCount(scene);
        const uint32_t vertCap = std::clamp(std::max(requested, sceneVerts), 1024u, 1048576u);

        r.addBufferOutput("scalpVertices", "Double-buffered deformed world-space scalp mesh vertices (curr + prev)")
            .buffer(uint64_t(vertCap) * 2ull * sizeof(float[4]), 16u)
            .transferWrite()
            .stageAccess(RenderGraphResourceAccess::BufferStorageRead);
        return r;
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            runtimeBoolSetting("deformEnabled", "Enable GPU Scalp Deformation", false),
            runtimeFloatSetting("headYawDeg", "Head Yaw (deg)", 0.0f, -60.0f, 60.0f),
            runtimeFloatSetting("headPitchDeg", "Head Pitch (deg)", 0.0f, -35.0f, 35.0f),
            runtimeFloatSetting("headRollDeg", "Head Roll (deg)", 0.0f, -35.0f, 35.0f),
            runtimeFloatSetting("yawAmplitudeDeg", "Oscillation Yaw Amp (deg)", 0.0f, 0.0f, 45.0f),
            runtimeFloatSetting("pitchAmplitudeDeg", "Oscillation Pitch Amp (deg)", 0.0f, 0.0f, 25.0f),
            runtimeFloatSetting("rollAmplitudeDeg", "Oscillation Roll Amp (deg)", 0.0f, 0.0f, 25.0f),
            runtimeFloatSetting("motionSpeed", "Oscillation Speed (rad/s)", 1.5f, 0.0f, 8.0f),
            runtimeFloatSetting("scalpBulge", "Non-Rigid Scalp Bulge (m)", 0.0f, -0.05f, 0.05f),
            runtimeFloatSetting("deltaTime", "Fixed Delta Time (s)", 1.0f / 60.0f, 0.001f, 0.05f),
            runtimeIntSetting("resetSerial", "Reset Scalp Serial", 0, 0, 1000000),
        };
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (device_ != context.device) {
            device_ = context.device;
            scalpAtRest_ = false;
            lastCopiedOutScalp_ = nullptr;
        }
        if (!device_) {
            return makeError(Error::InvalidArgument);
        }
        return ShaderRegistry::instance().getComputeKernel(
            *device_,
            {.moduleName = "Features/Strands/GroomSimulation",
             .entryPointName = "groomDeformScalpMain",
             .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<GroomDeformScalpParams>(kGroomDeformScalpABI),
             .debugName = "GroomDeformScalp"},
            deformKernel_,
            log);
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto outScalp = context.outputBuffer("scalpVertices");
        if (!outScalp.valid()) {
            return makeError(Error::InvalidArgument);
        }
        const auto* groomSub = context.subsystem<GroomSubsystem>();
        if (groomSub == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        const GroomSnapshot& snap = groomSub->snapshot();
        if (!snap.hasScalpDeformData()) {
            return {};
        }

        const uint64_t requiredBytes = uint64_t(snap.scalpVertexCount) * 2ull * sizeof(float[4]);
        if (outScalp.desc().size < requiredBytes) {
            return makeError(Error::InvalidArgument);
        }

        CommandBuffer& commands = context.commandBuffer();

        // Zero-readback GPU bridge: if CharacterRigSubsystem published skinned Head world vertices
        // in recordPreGraph, forward them directly to GroomSimulateGuides & GroomInterpolateStrands!
        // Note: GroomSubsystem concatenates one Head scalp block per bound GroomInstance
        // (e.g., Hair + Eyelashes + Eyebrows => snap.scalpVertexCount == 3 * rigScalpVerts).
        const scene::Scene* scene =
            context.world() != nullptr ? context.world()->scene() : context.runtimeScene();
        if (const auto* rigSub = context.subsystem<CharacterRigSubsystem>();
            rigSub != nullptr && rigSub->hasActiveRigForScene(scene)) {
            uint32_t rigScalpVerts = 0u;
            if (Buffer* rigScalpBuf = rigSub->groomScalpCurrPrevBuffer(scene, rigScalpVerts);
                rigScalpBuf != nullptr && rigScalpVerts > 0u &&
                snap.scalpVertexCount >= rigScalpVerts &&
                (snap.scalpVertexCount % rigScalpVerts) == 0u) {
                const uint32_t copies = snap.scalpVertexCount / rigScalpVerts;
                const uint64_t chunkBytes = uint64_t(rigScalpVerts) * sizeof(float[4]);
                const uint64_t prevDstBase = uint64_t(snap.scalpVertexCount) * sizeof(float[4]);
                const auto srcCurr = rigScalpBuf->slice({0u, chunkBytes});
                const auto srcPrev = rigScalpBuf->slice({chunkBytes, chunkBytes});
                if (!srcCurr || !srcPrev) {
                    return makeError(Error::InvalidArgument);
                }
                for (uint32_t c = 0u; c < copies; ++c) {
                    const auto dstCurr = outScalp.buffer()->slice({uint64_t(c) * chunkBytes, chunkBytes});
                    const auto dstPrev = outScalp.buffer()->slice({prevDstBase + uint64_t(c) * chunkBytes, chunkBytes});
                    if (!dstCurr || !dstPrev) {
                        return makeError(Error::InvalidArgument);
                    }
                    if (auto r = commands.copyBuffer(*srcCurr, *dstCurr); !r) { return r; }
                    if (auto r = commands.copyBuffer(*srcPrev, *dstPrev); !r) { return r; }
                }
                scalpAtRest_ = false;
                lastCopiedOutScalp_ = nullptr;
                publishGroomBufferRestState(
                    outScalp.buffer(), device_, context.frameIndex(), snap.geometryRevision, 0u, false);
                return {};
            }
        }

        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) {
            return makeError(registry.error());
        }

        const int resetSerial = context.properties().value("resetSerial", 0);
        bool needReset = !persistentScalp_ ||
            persistentVertCap_ < snap.scalpVertexCount ||
            lastGeometryRevision_ != snap.geometryRevision ||
            lastResetSerial_ != resetSerial;

        if (!persistentScalp_ || persistentVertCap_ < snap.scalpVertexCount) {
            const uint32_t newCap = std::max(snap.scalpVertexCount, 4096u);
            auto bufRes = device_->createBuffer(BufferDesc{
                .size = uint64_t(newCap) * 2ull * sizeof(float[4]),
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource |
                    BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::Device,
            });
            if (!bufRes || !*bufRes) {
                return makeError(bufRes ? Error::Failure : bufRes.error());
            }
            if (persistentScalp_ && context.subsystems() != nullptr) {
                context.subsystems()->retire(persistentScalp_);
            }
            persistentScalp_ = std::shared_ptr<Buffer>(std::move(*bufRes));
            persistentVertCap_ = newCap;
            needReset = true;
        }

        if (auto r = commands.retainResource(persistentScalp_); !r) { return r; }
        if (auto r = commands.retainResource(snap.scalpRestVerticesBuffer); !r) { return r; }

        if (needReset) {
            simTime_ = 0.0f;
        }

        const bool deformEnabled = context.properties().value("deformEnabled", false);
        const bool scalpActiveThisFrame = deformEnabled || (!needReset && wasDeformedPrevFrame_);
        if (!needReset && !scalpActiveThisFrame && scalpAtRest_) {
            if (outScalp.buffer() != lastCopiedOutScalp_) {
                const auto srcSlice = persistentScalp_->slice({0u, requiredBytes});
                const auto dstSlice = outScalp.buffer()->slice({0u, requiredBytes});
                if (!srcSlice || !dstSlice) {
                    return makeError(Error::InvalidArgument);
                }
                if (auto r = commands.copyBuffer(*srcSlice, *dstSlice); !r) {
                    return r;
                }
                lastCopiedOutScalp_ = outScalp.buffer();
            }
            publishGroomBufferRestState(
                outScalp.buffer(), device_, context.frameIndex(), snap.geometryRevision, 0u, true);
            return {};
        }

        const float dt = simClampFloat(context.properties(), "deltaTime", 1.0f / 60.0f, 0.001f, 0.05f);
        float pivot[3]{0.0f, 0.12f, 0.0f};
        readSimFloat3(context.properties(), "pivot", {0.0f, 0.12f, 0.0f}, pivot);

        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
        GroomDeformScalpParams p{};
        p.restVertices = writer.bufferSpan<float[4]>(snap.scalpRestVerticesBuffer.get());
        p.outVertices = writer.bufferSpan<float[4]>(persistentScalp_.get());
        p.vertexCount = snap.scalpVertexCount;
        p.deformEnabled = deformEnabled ? 1u : 0u;
        p.resetState = needReset ? 1u : 0u;
        p.pad0 = scalpActiveThisFrame ? 1u : 0u;
        p.pivotYaw[0] = pivot[0];
        p.pivotYaw[1] = pivot[1];
        p.pivotYaw[2] = pivot[2];
        p.pivotYaw[3] = simClampFloat(context.properties(), "headYawDeg", 0.0f, -90.0f, 90.0f) * kDegToRad;
        p.pitchRollBulgeT[0] = simClampFloat(context.properties(), "headPitchDeg", 0.0f, -60.0f, 60.0f) * kDegToRad;
        p.pitchRollBulgeT[1] = simClampFloat(context.properties(), "headRollDeg", 0.0f, -60.0f, 60.0f) * kDegToRad;
        p.pitchRollBulgeT[2] = simClampFloat(context.properties(), "scalpBulge", 0.0f, -0.1f, 0.1f);
        p.pitchRollBulgeT[3] = simTime_;
        p.motionAmpSpeed[0] = simClampFloat(context.properties(), "yawAmplitudeDeg", 0.0f, 0.0f, 60.0f) * kDegToRad;
        p.motionAmpSpeed[1] = simClampFloat(context.properties(), "pitchAmplitudeDeg", 0.0f, 0.0f, 45.0f) * kDegToRad;
        p.motionAmpSpeed[2] = simClampFloat(context.properties(), "rollAmplitudeDeg", 0.0f, 0.0f, 45.0f) * kDegToRad;
        p.motionAmpSpeed[3] = simClampFloat(context.properties(), "motionSpeed", 1.5f, 0.0f, 12.0f);

        auto encoded = writer.encode(p, kGroomDeformScalpABI);
        if (!encoded) {
            return makeError(encoded.error());
        }

        const uint32_t groups = (snap.scalpVertexCount + 63u) / 64u;
        {
            auto scope = context.profileScope(commands, "GroomDeformScalp");
            if (auto r = deformKernel_.dispatch(commands, *encoded, groups, 1u, 1u); !r) {
                return r;
            }
        }
        const MemoryBarrierDesc computeToTransfer{
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
        };
        if (auto r = commands.synchronize({.memory = {&computeToTransfer, 1}}); !r) {
            return r;
        }
        const auto srcSlice = persistentScalp_->slice({0u, requiredBytes});
        const auto dstSlice = outScalp.buffer()->slice({0u, requiredBytes});
        if (!srcSlice || !dstSlice) {
            return makeError(Error::InvalidArgument);
        }
        if (auto r = commands.copyBuffer(*srcSlice, *dstSlice); !r) {
            return r;
        }

        if (!needReset && deformEnabled) {
            simTime_ += dt;
        }
        wasDeformedPrevFrame_ = deformEnabled;
        scalpAtRest_ = !scalpActiveThisFrame;
        lastCopiedOutScalp_ = outScalp.buffer();
        lastGeometryRevision_ = snap.geometryRevision;
        lastResetSerial_ = resetSerial;
        publishGroomBufferRestState(
            outScalp.buffer(), device_, context.frameIndex(), snap.geometryRevision, 0u, scalpAtRest_);
        return {};
    }

private:
    Device* device_ = nullptr;
    ComputeKernel deformKernel_;
    std::shared_ptr<Buffer> persistentScalp_;
    uint32_t persistentVertCap_ = 0;
    uint64_t lastGeometryRevision_ = 0;
    int lastResetSerial_ = 0;
    float simTime_ = 0.0f;
    bool wasDeformedPrevFrame_ = false;
    bool scalpAtRest_ = false;
    const Buffer* lastCopiedOutScalp_ = nullptr;
};

class GroomSimulateGuidesPass final : public RenderGraphPass
{
public:
    RenderGraphPassKind kind() const override { return RenderGraphPassKind::Unsafe; }

    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{
            GroomSubsystem::kSubsystemId,
            CharacterRigSubsystem::kSubsystemId,
        };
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

        r.addBufferInput("scalpVertices", "Optional double-buffered deformed scalp mesh vertices from GroomDeformScalpPass")
            .storageRead()
            .setOptional();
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
            runtimeBoolSetting("autoHeadColliders", "Auto Head/Neck Colliders", true),
            runtimeFloatSetting("collisionMargin", "Collider Margin (m)", 0.008f, 0.0f, 0.05f),
            runtimeFloatSetting("friction", "Collider Friction", 0.45f, 0.0f, 1.0f),
            runtimeFloatSetting("maxSpeed", "Max Particle Speed (m/s)", 6.0f, 0.5f, 30.0f),
            runtimeIntSetting("resetSerial", "Reset Simulation Serial", 0, 0, 1000000),
        };
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (device_ != context.device) {
            device_ = context.device;
            guidesAtRest_ = false;
            lastCopiedOutGuideState_ = nullptr;
        }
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

        auto inScalpVerts = context.inputBuffer("scalpVertices");
        const bool hasScalpDeformInput = inScalpVerts.valid() && snap.hasScalpDeformData() &&
            snap.guideScalpBindingsBuffer != nullptr &&
            inScalpVerts.desc().size >= uint64_t(snap.scalpVertexCount) * sizeof(float[4]);
        const scene::Scene* scene =
            context.world() != nullptr ? context.world()->scene() : context.runtimeScene();
        const auto* rigSub = context.subsystem<CharacterRigSubsystem>();

        GroomSimulateGuidesParams p{};
        p.colliderCount = parseColliders(context.properties(), snap, rigSub, scene, p.colliders);

        const bool geomChanged = lastGeometryRevision_ != snap.geometryRevision;
        if (geomChanged) {
            guidesAtRest_ = false;
        }
        const bool scalpAtRest = !hasScalpDeformInput ||
            queryGroomBufferAtRest(inScalpVerts.buffer(), device_, context.frameIndex(), snap.geometryRevision, 0u);
        const bool zeroGravity =
            (gravity[0] * gravity[0] + gravity[1] * gravity[1] + gravity[2] * gravity[2]) <= 1e-12f;
        const bool zeroWind = (wind[0] * wind[0] + wind[1] * wind[1] + wind[2] * wind[2]) <= 1e-12f;
        const bool noExternalForces = scalpAtRest && zeroGravity && zeroWind && p.colliderCount == 0u;
        if (!needReset && !geomChanged && guidesAtRest_ && noExternalForces) {
            if (outGuideState.buffer() != lastCopiedOutGuideState_) {
                const auto srcSlice = persistentState_->slice({0u, requiredBytes});
                const auto dstSlice = outGuideState.buffer()->slice({0u, requiredBytes});
                if (!srcSlice || !dstSlice) {
                    return makeError(Error::InvalidArgument);
                }
                if (auto r = commands.copyBuffer(*srcSlice, *dstSlice); !r) {
                    return r;
                }
                lastCopiedOutGuideState_ = outGuideState.buffer();
            }
            simTime_ += dt;
            publishGroomBufferRestState(
                outGuideState.buffer(), device_, context.frameIndex(), snap.geometryRevision, snap.guideTopologyRevision,
                true);
            return {};
        }

        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
        p.guideCurves = writer.bufferSpan<GroomSimGuideCurve>(snap.guideCurvesBuffer.get());
        p.guideRestPoints = writer.bufferSpan<GroomSimGuidePoint>(snap.guideRestPointsBuffer.get());
        p.guideState = writer.bufferSpan<GroomSimGuideState>(persistentState_.get());
        if (hasScalpDeformInput) {
            if (auto r = commands.retainResource(snap.guideScalpBindingsBuffer); !r) { return r; }
            if (auto r = commands.retainResource(snap.scalpIndicesBuffer); !r) { return r; }
            p.guideScalpBindings = writer.bufferSpan<GroomSimScalpBinding>(snap.guideScalpBindingsBuffer.get());
            p.scalpIndices = writer.bufferSpan<uint32_t>(snap.scalpIndicesBuffer.get());
            p.scalpVertices = writer.bufferSpan<float[4]>(inScalpVerts.buffer());
            p.hasScalpDeform = 1u;
            p.scalpVertexCount = snap.scalpVertexCount;
        }
        p.guideCount = snap.guideCount;
        p.substeps = uint32_t(std::clamp(context.properties().value("substeps", 4), 1, 16));
        p.constraintIters = uint32_t(std::clamp(context.properties().value("constraintIters", 2), 1, 8));
        p.resetState = needReset ? 1u : 0u;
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
        p.simParams1[1] = simClampFloat(context.properties(), "collisionMargin", 0.008f, 0.0f, 0.05f);
        p.simParams1[2] = simClampFloat(context.properties(), "friction", 0.45f, 0.0f, 1.0f);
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
        guidesAtRest_ = needReset && scalpAtRest;
        lastGeometryRevision_ = snap.geometryRevision;
        lastTopologyRevision_ = snap.guideTopologyRevision;
        lastResetSerial_ = resetSerial;
        lastCopiedOutGuideState_ = outGuideState.buffer();
        publishGroomBufferRestState(
            outGuideState.buffer(), device_, context.frameIndex(), snap.geometryRevision, snap.guideTopologyRevision,
            guidesAtRest_);
        return {};
    }

private:
    Device* device_ = nullptr;
    ComputeKernel simKernel_;
    std::shared_ptr<Buffer> persistentState_;
    uint32_t persistentPointCapacity_ = 0;
    uint64_t lastGeometryRevision_ = 0;
    uint64_t lastTopologyRevision_ = 0;
    int lastResetSerial_ = 0;
    float simTime_ = 0.0f;
    bool guidesAtRest_ = false;
    const Buffer* lastCopiedOutGuideState_ = nullptr;
};

class GroomInterpolateStrandsPass final : public ComputePass
{
public:
    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{
            GroomSubsystem::kSubsystemId,
            CharacterRigSubsystem::kSubsystemId,
        };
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
        r.addBufferInput("scalpVertices", "Optional double-buffered deformed scalp mesh vertices from GroomDeformScalpPass")
            .storageRead()
            .setOptional();
        r.addBufferOutput("segments", "Deformed Hot+Cold strand segments with true previousA/previousB motion")
            .buffer(uint64_t(segCap) * kStrandSegmentTotalStride, 16u)
            .storageWrite();
        return r;
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            runtimeFloatSetting("clumpScale", "Guide Clumping Scale", 1.0f, 0.0f, 1.0f),
            runtimeBoolSetting("autoHeadColliders", "Auto Head/Neck Colliders", true),
            runtimeFloatSetting("collisionMargin", "Strand Collider Margin (m)", 0.006f, 0.0f, 0.05f),
        };
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (device_ != context.device) {
            device_ = context.device;
            lastWasStaticRest_ = false;
            lastOutSegmentsBuffer_ = nullptr;
        }
        if (!device_) {
            return makeError(Error::InvalidArgument);
        }
        if (auto r = ShaderRegistry::instance().getComputeKernel(
                *device_,
                {.moduleName = "Features/Strands/GroomSimulation",
                 .entryPointName = "groomPrepareGuideDispMain",
                 .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = parameterAbi<GroomPrepareGuideDispParams>(kGroomPrepareGuideDispABI),
                 .debugName = "GroomPrepareGuideDisp"},
                prepareGuideDispKernel_,
                log);
            !r) {
            return r;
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

        auto inScalpVerts = context.inputBuffer("scalpVertices");
        const bool hasSim = snap.hasSimulationData();
        const bool useScalpDeform = inScalpVerts.valid() && snap.hasScalpDeformData() &&
            inScalpVerts.desc().size >= uint64_t(snap.scalpVertexCount) * 2ull * sizeof(float[4]);
        const bool useGuideScalpDeform = useScalpDeform && hasSim && snap.guideScalpBindingsBuffer != nullptr;
        const float clumpScale = simClampFloat(context.properties(), "clumpScale", 1.0f, 0.0f, 1.0f);
        const float collisionMargin = simClampFloat(context.properties(), "collisionMargin", 0.006f, 0.0f, 0.05f);
        const scene::Scene* scene =
            context.world() != nullptr ? context.world()->scene() : context.runtimeScene();
        const auto* rigSub = context.subsystem<CharacterRigSubsystem>();

        GroomInterpolateStrandsParams p{};
        p.colliderCount = parseColliders(context.properties(), snap, rigSub, scene, p.colliders);

        const bool scalpAtRest = !useScalpDeform ||
            queryGroomBufferAtRest(inScalpVerts.buffer(), device_, context.frameIndex(), snap.geometryRevision, 0u);
        const bool guidesAtRest = !hasSim ||
            queryGroomBufferAtRest(
                inGuideState.buffer(), device_, context.frameIndex(), snap.geometryRevision, snap.guideTopologyRevision);
        const bool isStaticRest = scalpAtRest && guidesAtRest && p.colliderCount == 0u;
        if (isStaticRest &&
            lastWasStaticRest_ &&
            outSegments.buffer() == lastOutSegmentsBuffer_ &&
            lastGeometryRevision_ == snap.geometryRevision &&
            lastGuideTopologyRevision_ == snap.guideTopologyRevision &&
            std::abs(clumpScale - lastClumpScale_) <= 1e-6f) {
            return {};
        }

        if (useScalpDeform) {
            if (useGuideScalpDeform) {
                if (auto r = commands.retainResource(snap.guideScalpBindingsBuffer); !r) { return r; }
            }
            if (auto r = commands.retainResource(snap.segmentBindingsBuffer); !r) { return r; }
            if (auto r = commands.retainResource(snap.strandScalpBindingsBuffer); !r) { return r; }
            if (auto r = commands.retainResource(snap.scalpIndicesBuffer); !r) { return r; }
        }

        if (hasSim) {
            if (!guideDispBuffer_ || guideDispCapacity_ < snap.guidePointCount) {
                const uint32_t newCap = std::max(snap.guidePointCount, 4096u);
                auto bufRes = device_->createBuffer(BufferDesc{
                    .size = uint64_t(newCap) * 2ull * sizeof(GroomSimGuideDisp),
                    .usage = BufferUsageBits::Storage,
                    .memoryLocation = MemoryLocation::Device,
                });
                if (!bufRes || !*bufRes) {
                    return makeError(bufRes ? Error::Failure : bufRes.error());
                }
                if (guideDispBuffer_ && context.subsystems() != nullptr) {
                    context.subsystems()->retire(guideDispBuffer_);
                }
                guideDispBuffer_ = std::shared_ptr<Buffer>(std::move(*bufRes));
                guideDispCapacity_ = newCap;
            }
            if (auto r = commands.retainResource(guideDispBuffer_); !r) { return r; }
        }

        std::optional<EncodedParameters> prepEncoded;
        if (hasSim) {
            ParameterWriter prepWriter(*device_, **registry, RenderFrameContext::from(commands));
            GroomPrepareGuideDispParams gp{};
            gp.guideCurves = prepWriter.bufferSpan<GroomSimGuideCurve>(snap.guideCurvesBuffer.get());
            gp.guideRestPoints = prepWriter.bufferSpan<GroomSimGuidePoint>(snap.guideRestPointsBuffer.get());
            gp.guideState = prepWriter.bufferSpan<GroomSimGuideState>(inGuideState.buffer());
            if (useGuideScalpDeform) {
                gp.guideScalpBindings = prepWriter.bufferSpan<GroomSimScalpBinding>(snap.guideScalpBindingsBuffer.get());
                gp.scalpIndices = prepWriter.bufferSpan<uint32_t>(snap.scalpIndicesBuffer.get());
                gp.scalpVertices = prepWriter.bufferSpan<float[4]>(inScalpVerts.buffer());
                gp.hasScalpDeform = 1u;
                gp.scalpVertexCount = snap.scalpVertexCount;
            }
            gp.outGuideDisp = prepWriter.bufferSpan<GroomSimGuideDisp>(guideDispBuffer_.get());
            gp.guideCount = snap.guideCount;
            gp.guidePointCount = snap.guidePointCount;
            auto encodedPrep = prepWriter.encode(gp, kGroomPrepareGuideDispABI);
            if (!encodedPrep) {
                return makeError(encodedPrep.error());
            }
            prepEncoded = std::move(*encodedPrep);
        }

        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
        p.restHot = writer.bufferSpan<StrandSegmentHot>(snap.segmentsBuffer.get(), BufferRange{0u, snap.hotRegionBytes});
        p.restCold = writer.bufferSpan<StrandSegmentCold>(
            snap.segmentsBuffer.get(), BufferRange{snap.hotRegionBytes, snap.coldRegionBytes});
        p.outHot = writer.bufferSpan<StrandSegmentHot>(outSegments.buffer(), BufferRange{0u, outHotBytes});
        p.outCold = writer.bufferSpan<StrandSegmentCold>(outSegments.buffer(), BufferRange{outHotBytes, outColdBytes});
        p.segmentCount = snap.segmentCount;
        p.guideCount = hasSim ? snap.guideCount : 0u;
        if (hasSim) {
            p.guideCurves = writer.bufferSpan<GroomSimGuideCurve>(snap.guideCurvesBuffer.get());
            p.guideDisp = writer.bufferSpan<GroomSimGuideDisp>(guideDispBuffer_.get());
            p.segmentBindings = writer.bufferSpan<GroomSimSegmentBinding>(snap.segmentBindingsBuffer.get());
        } else if (useScalpDeform) {
            p.segmentBindings = writer.bufferSpan<GroomSimSegmentBinding>(snap.segmentBindingsBuffer.get());
        }
        if (useScalpDeform) {
            p.strandScalpBindings = writer.bufferSpan<GroomSimScalpBinding>(snap.strandScalpBindingsBuffer.get());
            p.scalpIndices = writer.bufferSpan<uint32_t>(snap.scalpIndicesBuffer.get());
            p.scalpVertices = writer.bufferSpan<float[4]>(inScalpVerts.buffer());
            p.hasScalpDeform = 1u;
            p.scalpVertexCount = snap.scalpVertexCount;
        }
        p.interpParams[0] = clumpScale;
        p.interpParams[1] = 1.0f;
        p.interpParams[2] = collisionMargin;
        p.guidePointCount = hasSim ? snap.guidePointCount : 0u;

        auto encoded = writer.encode(p, kGroomInterpolateStrandsABI);
        if (!encoded) {
            return makeError(encoded.error());
        }

        const uint32_t groups = (snap.segmentCount + 127u) / 128u;
        using Access = RenderGraphResourceAccess;
        std::array<RenderGraphStageUse, 3> uses{{
            {"guideState", Access::BufferStorageRead},
            {"segments", Access::BufferStorageWrite},
            {"scalpVertices", Access::BufferStorageRead},
        }};
        const std::span<const RenderGraphStageUse> activeUses(uses.data(), inScalpVerts.valid() ? 3u : 2u);
        const RenderGraphStage stages[] = {
            {"GroomInterpolateStrands",
             activeUses,
             [&](CommandBuffer& cmd) -> Result<> {
                 if (prepEncoded) {
                     auto prepScope = context.profileScope(cmd, "GroomPrepareGuideDisp");
                     if (auto r = prepareGuideDispKernel_.dispatch(cmd, *prepEncoded, snap.guideCount, 1u, 1u); !r) {
                         return r;
                     }
                     const MemoryBarrierDesc dispBarrier{
                         .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                         .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
                     };
                     if (auto r = cmd.synchronize({.memory = {&dispBarrier, 1}}); !r) {
                         return r;
                     }
                 }
                 auto scope = context.profileScope(cmd, "GroomInterpolateStrands");
                 return interpKernel_.dispatch(cmd, *encoded, groups, 1u, 1u);
             }},
        };
        if (auto r = context.executeComputeStages(stages); !r) {
            return r;
        }
        lastOutSegmentsBuffer_ = outSegments.buffer();
        lastGeometryRevision_ = snap.geometryRevision;
        lastGuideTopologyRevision_ = snap.guideTopologyRevision;
        lastClumpScale_ = clumpScale;
        lastWasStaticRest_ = isStaticRest;
        return {};
    }

private:
    Device* device_ = nullptr;
    ComputeKernel prepareGuideDispKernel_;
    ComputeKernel interpKernel_;
    std::shared_ptr<Buffer> guideDispBuffer_;
    uint32_t guideDispCapacity_ = 0;
    const Buffer* lastOutSegmentsBuffer_ = nullptr;
    uint64_t lastGeometryRevision_ = 0;
    uint64_t lastGuideTopologyRevision_ = 0;
    float lastClumpScale_ = 0.0f;
    bool lastWasStaticRest_ = false;
};

} // namespace

std::unique_ptr<RenderGraphPass> createGroomDeformScalpPass()
{
    return std::make_unique<GroomDeformScalpPass>();
}

std::unique_ptr<RenderGraphPass> createGroomSimulateGuidesPass()
{
    return std::make_unique<GroomSimulateGuidesPass>();
}

std::unique_ptr<RenderGraphPass> createGroomInterpolateStrandsPass()
{
    return std::make_unique<GroomInterpolateStrandsPass>();
}

} // namespace metallic::render::builtin_pass
