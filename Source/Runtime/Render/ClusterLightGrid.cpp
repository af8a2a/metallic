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

struct ClusterLightGrid::UploadResources {
    // 0: params, 1: lights, 2: candidates, 3: rectLights (optional)
    std::array<std::shared_ptr<Buffer>, 4> buffers;
    std::shared_ptr<IESProfilePublication> iesProfiles;
    GPUCompletionPoint completion;
    bool cancelled = false;
};

struct ClusterLightGrid::DeviceStorage {
    std::shared_ptr<Buffer> cells;
    std::shared_ptr<Buffer> lightIndices;
    GPUCompletionPoint lastAcceptedCompletion;
    bool tracked = false;
    bool initialized = false;
    bool emptyGridReady = false;
    uint64_t emptyCellCount = 0;
    uint32_t emptyMaxLightsPerCell = 0;
};

class ClusterLightGrid::Publication final : public SubmissionTransaction {
public:
    Publication(
        std::shared_ptr<UploadResources> upload,
        std::shared_ptr<DeviceStorage> device,
        GPUCompletionPoint completion,
        bool tracked,
        bool previousInitialized)
        : SubmissionTransaction(
            [device, completion, tracked]() {
                if (tracked && device && completion.valid()) {
                    device->lastAcceptedCompletion = completion;
                }
            },
            [upload, device, previousInitialized]() {
                if (upload) { upload->cancelled = true; }
                if (device) {
                    device->initialized = previousInitialized;
                    device->emptyGridReady = false;
                }
            })
        , upload_(std::move(upload))
        , device_(std::move(device))
    {
    }

private:
    // Unlike callback captures (released at submit), this ownership survives
    // submission until CommandBuffer resets its submission state. Construct as
    // shared_ptr<Publication> so the control block destroys the derived object.
    std::shared_ptr<UploadResources> upload_;
    std::shared_ptr<DeviceStorage> device_;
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
    const std::array<uint64_t, 4> uploadSizes{
        sizeof(params),
        lightData.size() * sizeof(GPUPunctualLight),
        candidates.size() * sizeof(uint32_t),
        rectLights.size_bytes(),
    };
    const std::array<const void*, 4> uploads{
        &params,
        lightData.data(),
        candidates.data(),
        rectLights.data(),
    };
    const uint64_t cellBytes = cellCount * sizeof(ClusterLightGridCell);
    const uint64_t indexBytes = cellCount * desc.maxLightsPerCell * sizeof(uint32_t);

    // HostUpload parameter/light/candidate buffers stay isolated per in-flight frame
    // so CPU writes never race with an active GPU read.
    const auto uploadReusable = [&](const std::shared_ptr<UploadResources>& candidate) {
        if (!frame || !candidate || candidate->cancelled || !candidate->completion.valid() ||
            !candidate->completion.isComplete()) { return false; }
        for (size_t index = 0; index < uploadSizes.size(); ++index) {
            if (uploadSizes[index] != 0 && (!candidate->buffers[index] ||
                candidate->buffers[index]->desc().size < uploadSizes[index])) { return false; }
        }
        return true;
    };
    auto nextUpload = uploadReusable(uploadResources_) ? uploadResources_ : std::shared_ptr<UploadResources>{};
    if (!nextUpload && frame) {
        const auto slot = std::find_if(uploadPool_.begin(), uploadPool_.end(), uploadReusable);
        if (slot != uploadPool_.end()) { nextUpload = *slot; }
    }
    const bool reuseUpload = nextUpload != nullptr;
    if (!nextUpload) { nextUpload = std::make_shared<UploadResources>(); }
    for (size_t index = 0; index < uploadSizes.size(); ++index) {
        if (uploadSizes[index] == 0) { continue; }
        if (!reuseUpload) {
            std::unique_ptr<Buffer> buffer;
            result = device.createBuffer({.size = uploadSizes[index],
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload}).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
            if (!result) { log = "ClusterLightGrid upload buffer allocation failed"; return result; }
            nextUpload->buffers[index] = std::move(buffer);
        }
        void* mapped = nextUpload->buffers[index]->map();
        if (mapped == nullptr) { log = "ClusterLightGrid upload mapping failed"; return makeError(Error::Failure); }
        std::memcpy(mapped, uploads[index], static_cast<size_t>(uploadSizes[index]));
        nextUpload->buffers[index]->flush({0, uploadSizes[index]});
        nextUpload->buffers[index]->unmap();
    }
    nextUpload->iesProfiles = std::move(*profiles);
    nextUpload->cancelled = false;

    // Device-only cell and light-index storage uses a single GPU-ordered backing
    // across tracked frames; cross-frame execution order is enforced via
    // addCommandDependency + pre-write barriers instead of per-frame duplication.
    const bool reuseDevice = frame != nullptr && deviceStorage_ != nullptr && deviceStorage_->tracked &&
        deviceStorage_->cells != nullptr && deviceStorage_->cells->desc().size >= cellBytes &&
        deviceStorage_->lightIndices != nullptr && deviceStorage_->lightIndices->desc().size >= indexBytes;
    std::shared_ptr<DeviceStorage> nextDevice = reuseDevice ? deviceStorage_ : std::make_shared<DeviceStorage>();
    if (!reuseDevice) {
        nextDevice->tracked = frame != nullptr;
        std::unique_ptr<Buffer> cellsBuffer;
        result = device.createBuffer({.size = cellBytes,
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::Device}).transform([&](auto rhiValue) { cellsBuffer = std::move(rhiValue); });
        if (!result) { log = "ClusterLightGrid cell buffer allocation failed"; return result; }
        std::unique_ptr<Buffer> indicesBuffer;
        result = device.createBuffer({.size = indexBytes,
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::Device}).transform([&](auto rhiValue) { indicesBuffer = std::move(rhiValue); });
        if (!result) { log = "ClusterLightGrid index buffer allocation failed"; return result; }
        nextDevice->cells = std::move(cellsBuffer);
        nextDevice->lightIndices = std::move(indicesBuffer);
    }

    const GPUCompletionPoint currentCompletion = frame != nullptr ? frame->completion() : GPUCompletionPoint{};
    if (reuseDevice && nextDevice->lastAcceptedCompletion.valid() &&
        nextDevice->lastAcceptedCompletion.isSubmitted() &&
        !nextDevice->lastAcceptedCompletion.isCancelled() &&
        !nextDevice->lastAcceptedCompletion.isComplete() &&
        !nextDevice->lastAcceptedCompletion.sameSubmission(currentCompletion)) {
        result = addCommandDependency(commands, nextDevice->lastAcceptedCompletion);
        if (!result) { return result; }
    }
    if (frame != nullptr) {
        nextUpload->completion = currentCompletion;
        frame->retain(nextUpload);
        frame->retain(nextDevice);
    }
    const bool deviceWasInitialized = nextDevice->initialized;
    auto publication = std::make_shared<Publication>(
        nextUpload, nextDevice, currentCompletion, frame != nullptr, deviceWasInitialized);
    result = commands.addSubmissionTransaction(publication);
    if (!result) { return result; }
    commands.hostWriteBarrier();
    const bool skipEmptyDispatch = frame != nullptr && reuseDevice && deviceWasInitialized &&
        params.counts[0] == 0 && nextDevice->emptyGridReady &&
        nextDevice->emptyCellCount == cellCount && nextDevice->emptyMaxLightsPerCell == desc.maxLightsPerCell;
    if (!skipEmptyDispatch) {
        const SyncScope previousScope = deviceWasInitialized
            ? SyncScope{PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}
            : SyncScope{};
        const std::array<BufferBarrierDesc, 2> toWrite{{
            {
                .buffer = nextDevice->cells.get(),
                .before = previousScope,
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            },
            {
                .buffer = nextDevice->lightIndices.get(),
                .before = previousScope,
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            }}};
        if (auto commandResult = commands.synchronize({.buffers = toWrite}); !commandResult) { return commandResult; }
        auto registry = metallic::render::ResourceRegistry::forDevice(device);
        if (!registry) { return makeError(registry.error()); }
        ParameterWriter writer(device, **registry, frame);
        const ClusterLightGridBuildParams arguments{
            .grid = writer.bufferSpan(nextUpload->buffers[0].get(), sizeof(ClusterLightGridParams), alignof(ClusterLightGridParams)),
            .lights = writer.bufferSpan(nextUpload->buffers[1].get(), sizeof(GPUPunctualLight), 16),
            .candidates = writer.bufferSpan(nextUpload->buffers[2].get(), sizeof(uint32_t), alignof(uint32_t)),
            .cells = writer.bufferSpan(nextDevice->cells.get(), sizeof(ClusterLightGridCell), alignof(ClusterLightGridCell)),
            .indices = writer.bufferSpan(nextDevice->lightIndices.get(), sizeof(uint32_t), alignof(uint32_t)),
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
                .buffer = nextDevice->cells.get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
            },
            {
                .buffer = nextDevice->lightIndices.get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
            }}};
        if (auto commandResult = commands.synchronize({.buffers = toRead}); !commandResult) { return commandResult; }
        nextDevice->initialized = true;
        nextDevice->emptyGridReady = params.counts[0] == 0;
        nextDevice->emptyCellCount = cellCount;
        nextDevice->emptyMaxLightsPerCell = desc.maxLightsPerCell;
    }
    if (frame && !reuseUpload) {
        std::erase_if(uploadPool_, [&](const auto& candidate) {
            return candidate->completion.isComplete() && !uploadReusable(candidate);
        });
        uploadPool_.push_back(nextUpload);
    }
    if (uploadResources_ != nextUpload && (!frame || !uploadResources_ || !uploadResources_->completion.valid())) {
        host.retire(uploadResources_);
    }
    if (deviceStorage_ != nextDevice && deviceStorage_ != nullptr &&
        (!frame || !deviceStorage_->tracked || !deviceStorage_->lastAcceptedCompletion.valid())) {
        host.retire(deviceStorage_);
    }
    uploadResources_ = std::move(nextUpload);
    deviceStorage_ = std::move(nextDevice);
    publication_ = std::move(publication);
    snapshot_ = {.parameters = uploadResources_->buffers[0].get(), .lights = uploadResources_->buffers[1].get(),
        .rectLights = rectLights.empty() ? nullptr : uploadResources_->buffers[3].get(),
        .candidates = uploadResources_->buffers[2].get(), .cells = deviceStorage_->cells.get(),
        .lightIndices = deviceStorage_->lightIndices.get(), .iesProfiles = uploadResources_->iesProfiles,
        .params = params, .sourceView = view, .frameSlot = frameSlot,
        .sourceLightGeneration = scene.drawSet().lightGeneration,
        .sourceLightRevision = scene.drawSet().lightRevision,
        .sourcePrepareCount = visible->stats.prepareCount, .buildRevision = nextBuildRevision_++};
    if (nextBuildRevision_ == 0) { nextBuildRevision_ = 1; }
    return {};
}

const ClusterLightGridSnapshot* ClusterLightGrid::snapshot(const GPUScene& scene) const
{
    if (!snapshot_.valid() || uploadResources_ == nullptr || uploadResources_->cancelled || deviceStorage_ == nullptr) {
        return nullptr;
    }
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
    if (host != nullptr) { for (auto& resource : uploadPool_) { host->retire(resource); } }
    uploadPool_.clear();
    if (host != nullptr) { host->retire(uploadResources_); }
    uploadResources_.reset();
    if (host != nullptr) { host->retire(deviceStorage_); }
    deviceStorage_.reset();
    publication_.reset();
    snapshot_ = {};
    program_.clear();
    programSpirv_.clear();
}

} // namespace metallic::render
