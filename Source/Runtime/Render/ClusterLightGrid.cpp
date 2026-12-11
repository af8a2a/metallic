#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/LightingKernelParameters.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/ClusterLightGrid.h"
#include "Runtime/Render/Core/SlangCompiler.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace metallic::render {
namespace {

constexpr uint64_t kMaxGridBytes = 256ull * 1024 * 1024;
constexpr float kClusterLightKindRect = 3.0f;

bool finiteVector(const float3& value)
{
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

float3 safeNormalize(const float3& value, const float3& fallback)
{
    const float lengthSquared = dot(value, value);
    return lengthSquared > 1e-8f ? value / std::sqrt(lengthSquared) : fallback;
}

Result<> compileClusterLightGridProgram(std::vector<uint32_t>& spirv, std::string& log)
{
    ShaderCompileResult shader;
    Result<> result = ShaderRegistry::instance().getShader({.moduleName = "Features/Lighting/ClusterLightGrid",
        .entryPointName = "clusterLightGridMain", .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); });
    if (!result) { log = shader.diagnostics; return result; }
    spirv = std::move(shader.spirv);
    return {};
}

Result<> initializeClusterLightGridProgram(Device& device, ComputeKernel& program,
    const std::vector<uint32_t>& spirv, std::string& log)
{
    return program.initialize(device, {
        .spirv = spirv,
        .parameters = parameterAbi<ClusterLightGridBuildParams>(kClusterLightGridBuildABI, ParameterTransport::InlinePush),
        .debugName = "Cluster light grid",
    }, log);
}

} // namespace

Result<ClusterLightGridParams> buildClusterLightGridParams(const ClusterLightGridDesc& desc, std::string& log)
{
    ClusterLightGridParams params{};
    params = {};
    if (desc.width == 0 || desc.height == 0 || desc.tileSize == 0 || desc.tileSize > 4096 ||
        desc.depthSliceCount == 0 || desc.depthSliceCount > 256 ||
        desc.maxLightsPerCell == 0 || desc.maxLightsPerCell > 1024 ||
        !finiteVector(desc.eye) || !finiteVector(desc.center) || !finiteVector(desc.up) ||
        !std::isfinite(desc.aspect) || desc.aspect <= 0.0f ||
        !std::isfinite(desc.fovRadians) || desc.fovRadians <= 0.0f || desc.fovRadians >= 3.141592654f ||
        !std::isfinite(desc.zNear) || !std::isfinite(desc.zFar) ||
        desc.zNear <= 0.0f || desc.zFar <= desc.zNear ||
        !std::isfinite(desc.orthoHeight) || desc.orthoHeight < 0.0f ||
        !std::isfinite(desc.jitterGuardPixels) || desc.jitterGuardPixels < 0.0f || desc.jitterGuardPixels > 2.0f) {
        log = "ClusterLightGrid requires a finite camera, positive viewport and bounded grid configuration";
        return makeError(Error::InvalidArgument);
    }
    const uint64_t gridX = (uint64_t(desc.width) + desc.tileSize - 1) / desc.tileSize;
    const uint64_t gridY = (uint64_t(desc.height) + desc.tileSize - 1) / desc.tileSize;
    // Each dispatch dimension fits Vulkan's portable minimum workgroup limit.
    if (gridX > 65535 || gridY > 65535) {
        log = "ClusterLightGrid dispatch dimensions exceed the portable workgroup limit";
        return makeError(Error::InvalidArgument);
    }
    const uint64_t cells = gridX * gridY * desc.depthSliceCount;
    const uint64_t bytes = cells * (sizeof(ClusterLightGridCell) +
        uint64_t(desc.maxLightsPerCell) * sizeof(uint32_t));
    if (bytes > kMaxGridBytes || cells * desc.maxLightsPerCell > UINT32_MAX) {
        log = "ClusterLightGrid exceeds the 256 MiB per-view/frame-slot grid budget";
        return makeError(Error::InvalidArgument);
    }
    const float3 forwardDelta = desc.center - desc.eye;
    if (!finiteVector(forwardDelta) || !std::isfinite(dot(forwardDelta, forwardDelta)) ||
        dot(forwardDelta, forwardDelta) <= 1e-8f || !std::isfinite(dot(desc.up, desc.up)) ||
        dot(desc.up, desc.up) <= 1e-8f) {
        log = "ClusterLightGrid camera direction and up vector must be non-degenerate";
        return makeError(Error::InvalidArgument);
    }
    const float3 forward = safeNormalize(forwardDelta, float3(0.0f, 0.0f, -1.0f));
    const float3 sourceUp = safeNormalize(desc.up, float3(0.0f, 1.0f, 0.0f));
    if (dot(cross(forward, sourceUp), cross(forward, sourceUp)) <= 1e-8f) {
        log = "ClusterLightGrid camera up vector must not be parallel to its direction";
        return makeError(Error::InvalidArgument);
    }
    const float3 right = safeNormalize(cross(forward, sourceUp), float3(1.0f, 0.0f, 0.0f));
    const float3 up = safeNormalize(cross(right, forward), float3(0.0f, 1.0f, 0.0f));
    if (!finiteVector(forward) || !finiteVector(right) || !finiteVector(up) ||
        dot(forward, forward) < 0.5f || dot(right, right) < 0.5f || dot(up, up) < 0.5f) {
        log = "ClusterLightGrid camera basis is not representable";
        return makeError(Error::InvalidArgument);
    }
    const bool orthographic = desc.orthoHeight > 0.0f;
    const float extentY = orthographic ? std::max(desc.orthoHeight * 0.5f, 0.0001f)
        : std::tan(std::clamp(desc.fovRadians, 0.017453292f, 3.12413936f) * 0.5f);
    const float extentX = extentY * std::max(desc.aspect, 0.001f);
    const float zScale = orthographic ? desc.depthSliceCount / (desc.zFar - desc.zNear)
        : static_cast<float>(double(desc.depthSliceCount) /
            std::log2(double(desc.zFar) / desc.zNear));
    const float zB = orthographic ? 0.0f : 1.0f / desc.zNear;
    if (!std::isfinite(extentX) || !std::isfinite(extentY) ||
        !std::isfinite(zScale) || zScale <= 0.0f || !std::isfinite(zB) ||
        !std::isfinite(desc.zFar * extentX) || !std::isfinite(desc.zFar * extentY) ||
        (!orthographic && !std::isfinite(desc.zFar * zB))) {
        log = "ClusterLightGrid projection or depth distribution exceeds float precision";
        return makeError(Error::InvalidArgument);
    }
    params.grid = {static_cast<uint32_t>(gridX), static_cast<uint32_t>(gridY),
        desc.depthSliceCount, desc.tileSize};
    params.viewport = {desc.width, desc.height, desc.maxLightsPerCell, orthographic ? 1u : 0u};
    params.eyeNear = {desc.eye.x, desc.eye.y, desc.eye.z, desc.zNear};
    params.rightFar = {right.x, right.y, right.z, desc.zFar};
    params.upExtent = {up.x, up.y, up.z, extentY};
    params.forwardExtent = {forward.x, forward.y, forward.z, extentX};
    params.zParams = {zB, 0.0f, zScale, desc.jitterGuardPixels};
    return params;
}

float clusterLightGridSliceDepth(const ClusterLightGridParams& params, uint32_t slice)
{
    if (slice == 0) { return params.eyeNear[3]; }
    if (slice >= params.grid[2]) { return params.rightFar[3]; }
    if (params.viewport[3] != 0) {
        return params.eyeNear[3] + slice / params.zParams[2];
    }
    return (std::exp2(slice / params.zParams[2]) - params.zParams[1]) / params.zParams[0];
}

bool clusterLightGridCellIndex(const ClusterLightGridParams& params,
    uint32_t pixelX, uint32_t pixelY, float viewDepth, uint32_t& cellIndex)
{
    cellIndex = UINT32_MAX;
    if (params.grid[0] == 0 || params.grid[1] == 0 || params.grid[2] == 0 || params.grid[3] == 0 ||
        pixelX >= params.viewport[0] || pixelY >= params.viewport[1] || !std::isfinite(viewDepth) ||
        viewDepth < params.eyeNear[3] || viewDepth > params.rightFar[3]) {
        return false;
    }
    const float z = params.viewport[3] != 0
        ? (viewDepth - params.eyeNear[3]) * params.zParams[2]
        : std::log2(viewDepth * params.zParams[0] + params.zParams[1]) * params.zParams[2];
    if (!std::isfinite(z)) { return false; }
    const uint32_t slice = static_cast<uint32_t>(std::clamp(z, 0.0f, float(params.grid[2] - 1)));
    cellIndex = (slice * params.grid[1] + pixelY / params.grid[3]) * params.grid[0] +
        pixelX / params.grid[3];
    return true;
}

uint64_t ClusterLightGridSnapshot::cellCount() const
{
    return uint64_t(params.grid[0]) * params.grid[1] * params.grid[2];
}

bool ClusterLightGridSnapshot::valid() const
{
    return parameters != nullptr && lights != nullptr && (rectLightCount() == 0 || rectLights != nullptr) &&
        candidates != nullptr &&
        cells != nullptr && lightIndices != nullptr && sourceView.valid() &&
        sourceLightGeneration != 0 && sourceLightRevision != 0 && sourcePrepareCount != 0 &&
        buildRevision != 0 && cellCount() != 0;
}

struct ClusterLightGrid::Resources {
    std::array<std::shared_ptr<Buffer>, 6> buffers;
    std::shared_ptr<IESProfilePublication> iesProfiles;
    GPUCompletionPoint completion;
    bool cancelled = false;
    bool emptyGridReady = false;
    uint64_t emptyCellCount = 0;
    uint32_t emptyMaxLightsPerCell = 0;
};

class ClusterLightGrid::Publication final : public SubmissionTransaction {
public:
    explicit Publication(std::shared_ptr<Resources> resources)
        : SubmissionTransaction([]() {}, [resources]() {
            resources->cancelled = true;
            resources->emptyGridReady = false;
        })
        , resources_(std::move(resources))
    {
    }

private:
    // Unlike callback captures (released at submit), this ownership survives
    // submission until CommandBuffer resets its submission state. Construct as
    // shared_ptr<Publication> so the control block destroys the derived object.
    std::shared_ptr<Resources> resources_;
};

class ClusterLightGrid::ShaderReload final : public RenderSubsystemShaderReload {
public:
    ShaderReload(ClusterLightGrid& owner, ComputeKernel program, std::vector<uint32_t> spirv)
        : owner_(owner), program_(std::move(program)), spirv_(std::move(spirv))
    {
    }

    void commit() noexcept override
    {
        if (committed_) { return; }
        // Prepared dispatch retains the old executable on both recording paths;
        // replacement needs no device-wide idle or buffer retirement.
        owner_.program_ = std::move(program_);
        owner_.programSpirv_ = std::move(spirv_);
        owner_.snapshot_ = {};
        committed_ = true;
    }

private:
    ClusterLightGrid& owner_;
    ComputeKernel program_;
    std::vector<uint32_t> spirv_;
    bool committed_ = false;
};

Result<> ClusterLightGrid::record(Device& device, CommandBuffer& commands, RenderSubsystemHost& host,
    const GPUScene& scene, GPUSceneViewId view, uint32_t frameSlot,
    const ClusterLightGridDesc& desc, std::string& log, std::span<const GPURectLight> rectLights)
{
    RenderFrameContext* frame = metallic::render::RenderFrameContext::from(commands);
    if (frame != nullptr && !frame->recording()) {
        log = "ClusterLightGrid received an inactive RenderFrameContext";
        return makeError(Error::InvalidArgument);
    }
    if (publication_ != nullptr && !publication_->resolved()) {
        log = "ClusterLightGrid previous recording must be submitted or cancelled before rebuilding";
        return makeError(Error::InvalidArgument);
    }
    snapshot_ = {};
    const auto* visible = scene.visibleDrawSet(view, frameSlot);
    const auto* visibleLights = scene.visibleLights(view, frameSlot);
    if (visible == nullptr || visibleLights == nullptr) {
        log = "ClusterLightGrid requires current prepared light candidates for the View/frame slot";
        return makeError(Error::InvalidArgument);
    }
    ClusterLightGridParams params;
    Result<> result = buildClusterLightGridParams(desc, log).transform([&](auto value) { params = std::move(value); });
    if (!result) { return result; }
    const size_t punctualSlotCount = scene.lights().size();
    const size_t gridSlotCount = punctualSlotCount + rectLights.size();
    if (gridSlotCount * sizeof(GPUPunctualLight) + rectLights.size_bytes() > kMaxGridBytes) {
        log = "ClusterLightGrid source light upload exceeds its buffer budget";
        return makeError(Error::InvalidArgument);
    }
    params.counts = {static_cast<uint32_t>(visibleLights->localLights.size() + rectLights.size()),
        static_cast<uint32_t>(punctualSlotCount),
        static_cast<uint32_t>(visibleLights->unboundedLocalLights.size()),
        static_cast<uint32_t>(gridSlotCount)};
    std::vector<GPUPunctualLight> lightData;
    lightData.reserve(std::max(gridSlotCount, size_t(1)));
    std::vector<IESProfileAssignment> assignments;
    for (const auto& record : scene.lights()) {
        if (record.source.iesProfile) { assignments.push_back({lightData.size(), record.source.iesProfile}); }
        lightData.push_back(record.source.gpu);
    }
    auto profiles = publishIESProfiles(device, commands, lightData, assignments);
    if (!profiles) { log = "ClusterLightGrid IES profile publication failed"; return makeError(profiles.error()); }
    std::vector<uint32_t> candidates;
    candidates.reserve(std::max(size_t(params.counts[0]) + params.counts[2], size_t(1)));
    const auto append = [&](std::span<const GPUSceneLightId> ids) {
        for (auto id : ids) { candidates.push_back(id.index); }
    };
    append(visibleLights->localLights);
    // Rect sources use the common position/range and direction/type fields for culling.
    // Infinite-range rects still have an emission half-space to test per cell.
    for (const auto& rect : rectLights) {
        candidates.push_back(static_cast<uint32_t>(lightData.size()));
        lightData.push_back({
            .positionRange = {rect.positionRange[0], rect.positionRange[1], rect.positionRange[2], rect.positionRange[3]},
            .directionType = {rect.direction[0], rect.direction[1], rect.direction[2], kClusterLightKindRect},
        });
    }
    append(visibleLights->unboundedLocalLights);
    if (lightData.empty()) { lightData.emplace_back(); }
    if (candidates.empty()) { candidates.push_back(0); }

    if (programSpirv_.empty()) {
        result = compileClusterLightGridProgram(programSpirv_, log);
        if (!result) { return result; }
    }
    if (!program_.valid()) {
        result = initializeClusterLightGridProgram(device, program_, programSpirv_, log);
        if (!result) { return result; }
    }
    const uint64_t cellCount = uint64_t(params.grid[0]) * params.grid[1] * params.grid[2];
    const std::array<uint64_t, 6> sizes{sizeof(params), lightData.size() * sizeof(GPUPunctualLight),
        candidates.size() * sizeof(uint32_t), cellCount * sizeof(ClusterLightGridCell),
        cellCount * desc.maxLightsPerCell * sizeof(uint32_t), rectLights.size_bytes()};
    const std::array<const void*, 6> uploads{&params, lightData.data(), candidates.data(),
        nullptr, nullptr, rectLights.data()};
    // In overlapped recording the newest snapshot is normally still in flight.
    // Reuse an older completed slot instead of allocating a whole grid per frame.
    const auto reusable = [&](const std::shared_ptr<Resources>& candidate) {
        if (!frame || !candidate || candidate->cancelled || !candidate->completion.valid() ||
            !candidate->completion.isComplete()) { return false; }
        for (size_t index = 0; index < sizes.size(); ++index) {
            if (sizes[index] != 0 && (!candidate->buffers[index] ||
                candidate->buffers[index]->desc().size < sizes[index])) { return false; }
        }
        return true;
    };
    auto next = reusable(resources_) ? resources_ : std::shared_ptr<Resources>{};
    if (!next && frame) {
        const auto slot = std::find_if(resourcePool_.begin(), resourcePool_.end(), reusable);
        if (slot != resourcePool_.end()) { next = *slot; }
    }
    const bool reuse = next != nullptr;
    if (!next) { next = std::make_shared<Resources>(); }
    for (size_t index = 0; index < sizes.size(); ++index) {
        if (sizes[index] == 0) { continue; }
        const void* data = uploads[index];
        if (!reuse) {
            std::unique_ptr<Buffer> buffer;
            result = device.createBuffer({.size = sizes[index],
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
                .memoryLocation = data != nullptr ? MemoryLocation::HostUpload : MemoryLocation::Device}).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
            if (!result) { log = "ClusterLightGrid buffer allocation failed"; return result; }
            next->buffers[index] = std::move(buffer);
        }
        if (data != nullptr) {
            void* mapped = next->buffers[index]->map();
            if (mapped == nullptr) { log = "ClusterLightGrid upload mapping failed"; return makeError(Error::Failure); }
            std::memcpy(mapped, data, static_cast<size_t>(sizes[index]));
            next->buffers[index]->flush({0, sizes[index]});
            next->buffers[index]->unmap();
        }
    }
    next->iesProfiles = std::move(*profiles);
    if (frame != nullptr) {
        next->completion = frame->completion();
        frame->retain(next);
    }
    next->cancelled = false;
    auto publication = std::make_shared<Publication>(next);
    result = commands.addSubmissionTransaction(publication);
    if (!result) { return result; }
    commands.hostWriteBarrier();
    const bool skipEmptyDispatch = params.counts[0] == 0 && reuse && next->emptyGridReady &&
        next->emptyCellCount == cellCount && next->emptyMaxLightsPerCell == desc.maxLightsPerCell;
    if (!skipEmptyDispatch) {
        const ResourceState previousState = reuse ? ResourceState::ShaderRead : ResourceState::Undefined;
        const std::array<BufferBarrierDesc, 2> toWrite{{
            {
                .buffer = next->buffers[3].get(),
                .before = resourceSyncScope(previousState, PipelineStageBits::AllCommands),
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            },
            {
                .buffer = next->buffers[4].get(),
                .before = resourceSyncScope(previousState, PipelineStageBits::AllCommands),
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            }}};
        if (auto commandResult = commands.synchronize({.buffers = toWrite}); !commandResult) { return commandResult; }
        auto registry = metallic::render::ResourceRegistry::forDevice(device);
        if (!registry) { return makeError(registry.error()); }
        ParameterWriter writer(device, **registry, frame);
        const ClusterLightGridBuildParams arguments{
            .grid = writer.bufferSpan(next->buffers[0].get(), sizeof(ClusterLightGridParams), alignof(ClusterLightGridParams)),
            .lights = writer.bufferSpan(next->buffers[1].get(), sizeof(GPUPunctualLight), 16),
            .candidates = writer.bufferSpan(next->buffers[2].get(), sizeof(uint32_t), alignof(uint32_t)),
            .cells = writer.bufferSpan(next->buffers[3].get(), sizeof(ClusterLightGridCell), alignof(ClusterLightGridCell)),
            .indices = writer.bufferSpan(next->buffers[4].get(), sizeof(uint32_t), alignof(uint32_t)),
        };
        auto encoded = writer.encode(arguments, kClusterLightGridBuildABI, ParameterTransport::InlinePush);
        if (!encoded) { return makeError(encoded.error()); }
        result = program_.dispatch(commands, *encoded, params.grid[0], params.grid[1], params.grid[2]);
        if (!result) {
            publication->cancel();
            log = "ClusterLightGrid compute dispatch failed";
            return result;
        }
        const std::array<BufferBarrierDesc, 2> toRead{{
            {
                .buffer = next->buffers[3].get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
            },
            {
                .buffer = next->buffers[4].get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
            }}};
        if (auto commandResult = commands.synchronize({.buffers = toRead}); !commandResult) { return commandResult; }
        next->emptyGridReady = params.counts[0] == 0;
        next->emptyCellCount = cellCount;
        next->emptyMaxLightsPerCell = desc.maxLightsPerCell;
    }
    if (frame && !reuse) {
        std::erase_if(resourcePool_, [&](const auto& candidate) {
            return candidate->completion.isComplete() && !reusable(candidate);
        });
        resourcePool_.push_back(next);
    }
    if (resources_ != next && (!frame || !resources_ || !resources_->completion.valid())) { host.retire(resources_); }
    resources_ = std::move(next);
    publication_ = std::move(publication);
    snapshot_ = {.parameters = resources_->buffers[0].get(), .lights = resources_->buffers[1].get(),
        .rectLights = rectLights.empty() ? nullptr : resources_->buffers[5].get(),
        .candidates = resources_->buffers[2].get(), .cells = resources_->buffers[3].get(),
        .lightIndices = resources_->buffers[4].get(), .iesProfiles = resources_->iesProfiles,
        .params = params, .sourceView = view, .frameSlot = frameSlot,
        .sourceLightGeneration = scene.drawSet().lightGeneration,
        .sourceLightRevision = scene.drawSet().lightRevision,
        .sourcePrepareCount = visible->stats.prepareCount, .buildRevision = nextBuildRevision_++};
    if (nextBuildRevision_ == 0) { nextBuildRevision_ = 1; }
    return {};
}

const ClusterLightGridSnapshot* ClusterLightGrid::snapshot(const GPUScene& scene) const
{
    if (!snapshot_.valid() || resources_ == nullptr || resources_->cancelled) { return nullptr; }
    const auto* visible = scene.visibleDrawSet(snapshot_.sourceView, snapshot_.frameSlot);
    return visible != nullptr && visible->stats.prepareCount == snapshot_.sourcePrepareCount &&
        visible->lights.validFor(snapshot_.sourceLightGeneration, snapshot_.sourceLightRevision) &&
        scene.drawSet().lightGeneration == snapshot_.sourceLightGeneration &&
        scene.drawSet().lightRevision == snapshot_.sourceLightRevision ? &snapshot_ : nullptr;
}

Result<std::unique_ptr<RenderSubsystemShaderReload>> ClusterLightGrid::prepareShaderReload(
    Device& device,
    std::string& log)
{
    std::unique_ptr<RenderSubsystemShaderReload> outReload{};
    outReload.reset();
    std::vector<uint32_t> nextSpirv;
    Result<> result = compileClusterLightGridProgram(nextSpirv, log);
    if (!result) { return makeError(result.error()); }
    ComputeKernel nextProgram;
    result = initializeClusterLightGridProgram(device, nextProgram, nextSpirv, log);
    if (!result) { return makeError(result.error()); }
    outReload = std::make_unique<ShaderReload>(*this, std::move(nextProgram), std::move(nextSpirv));
    return outReload;
}

void ClusterLightGrid::clear(RenderSubsystemHost* host)
{
    if (host != nullptr) { for (auto& resource : resourcePool_) { host->retire(resource); } }
    resourcePool_.clear();
    if (host != nullptr) { host->retire(resources_); }
    resources_.reset();
    publication_.reset();
    snapshot_ = {};
    program_.clear();
    programSpirv_.clear();
}

} // namespace metallic::render
