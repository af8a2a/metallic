#include "Runtime/Render/Shadow/VirtualShadowMapsInternal.h"
#include "Runtime/Render/Shadow/StreamVoxelVSMRasterizer.h"
#include "Runtime/Render/Shadow/VirtualShadowMapCacheDiagnostics.h"
#include "Runtime/Render/Shadow/VirtualShadowMapLODInterop.h"
#include "Runtime/Render/Shadow/VirtualShadowMapPhysicalPoolInterop.h"
#include "Runtime/Render/Shadow/VirtualShadowMapProfiling.h"
#include "Runtime/Render/Core/ShaderHotReloadCapture.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/Material/MaterialValueProgram.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Debug/DebugHash.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <thread>
#include <unordered_set>
#include <vector>

namespace metallic::render {

using namespace virtual_shadow_map_detail;

Result<> VirtualShadowMapPhysicalPool::Impl::recordViewMark(CommandBuffer& commands, ResourceRegistry& registry,
    ShadowPush common, uint32_t jobTable, std::span<const VirtualShadowMapFaceRequest> faces,
    const VirtualShadowMapSettings& settings, const ClusterLightGridSnapshot* grid, const ViewConstants& view,
    int localFilterMode, bool includeCelestial, bool hasPointLights, std::string& log, CPUProfileRecorder* profiler)
{
    CPUProfileScope scope(profiler, "Record VSM view mark");
    VirtualShadowMapProjectionGrid gridData{};
    gridData.diagnostics = UINT32_MAX;
    if (!device->capabilities().computeSubgroupBallotArithmetic) { grid = nullptr; }
    // The public shared-pool path also accepts arbitrary face order and faces
    // without a GPUScene identity. Those callers traverse the same jobs directly.
    for (uint32_t first = 0; grid && first < faces.size();) {
        const uint32_t slot = faces[first].sourceSlot;
        if (slot >= std::size(gridData.jobs) || gridData.jobs[slot].count != 0u) {
            grid = nullptr;
            break;
        }
        uint32_t end = first + 1;
        while (end < faces.size() && faces[end].sourceSlot == slot) { ++end; }
        if (includeCelestial || slot >= 2u) {
            setGridJobs(gridData, slot, first, end - first);
        }
        first = end;
    }
    const bool celestial = includeCelestial || grid == nullptr;
    const MarkPermutation permutation{std::countr_zero(settings.pageSize), grid != nullptr,
        settings.cacheEnabled && settings.cacheLayering && settings.filter == VirtualShadowMapFilter::SMRT, settings.collectGPUWork,
        celestial, hasPointLights, localFilterMode};
    if (!viewMark || viewMark->permutation != permutation) {
        const auto shift = std::to_string(permutation.pageShift);
        const auto localFilterModeDefine = std::to_string(permutation.localFilterMode);
        const std::array macros{SlangMacroDefine{"VSM_VIEW_MARK", "1"}, SlangMacroDefine{"VSM_LOCAL_MARK", "1"},
            SlangMacroDefine{"VSM_MARK_PAGE_SHIFT", shift.c_str()}, SlangMacroDefine{"VSM_MARK_CACHE_LEVELS", "12"},
            SlangMacroDefine{"VSM_RECEIVER_MASK", permutation.receiverMask ? "1" : "0"},
            SlangMacroDefine{"VSM_WORKLOAD_DIAGNOSTICS", permutation.gpuWork ? "1" : "0"},
            SlangMacroDefine{"VSM_LIGHT_GRID_PROJECTION", permutation.lightGrid ? "1" : "0"},
            SlangMacroDefine{"VSM_VIEW_MARK_LOCAL_FILTERED", permutation.localFilterMode != 0 ? "1" : "0"},
            SlangMacroDefine{"VSM_VIEW_MARK_LOCAL_FILTER_MODE", localFilterModeDefine.c_str()},
            SlangMacroDefine{"VSM_VIEW_MARK_CELESTIAL", permutation.celestial ? "1" : "0"},
            SlangMacroDefine{"VSM_VIEW_MARK_HAS_POINT_LIGHTS", permutation.hasPointLights ? "1" : "0"},
            SlangMacroDefine{"VSM_SHARED_PHYSICAL_POOL", "1"}};
        auto& shaders = ShaderRegistry::instance();
        auto shader = shaders.getShader({.moduleName = "Features/VirtualShadowMaps/VSMMark",
            .entryPointName = "vsmMarkViewMain", .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = macros}, log);
        if (!shader) { return std::unexpected(shader.error()); }
        auto module = shaders.getShaderModule(*device, {.spirv = shader->spirv, .debugName = "vsmMarkViewMain"});
        if (!module) { return std::unexpected(module.error()); }
        auto pipeline = shaders.getComputePipeline(*device, {.computeShader = {module->get()},
            .usesBindlessHeap = true, .bindlessUserPushDataSize = sizeof(ShadowPush)});
        if (!pipeline) { return std::unexpected(pipeline.error()); }
        viewMark = std::make_shared<MarkPipeline>(MarkPipeline{permutation, std::move(*module), std::move(*pipeline)});
    }
    recording->pipelineOwners.push_back(viewMark);
    common.geometry = jobTable;
    common.triangleCount = uint32_t(faces.size());
    common.arguments = UINT32_MAX;
    if (grid) {
        if (auto r = bindLightGrid(registry, recording->leases, *grid, gridData); !r) { return r; }
        if (!recording->markGrid) {
            auto buffer = device->createBuffer({.size = sizeof(gridData), .structureStride = sizeof(gridData),
                .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload});
            if (!buffer) { return std::unexpected(buffer.error()); }
            recording->markGrid = std::move(*buffer);
        }
        auto* mapped = recording->markGrid->map();
        if (!mapped) { return makeError(Error::Failure); }
        std::memcpy(mapped, &gridData, sizeof(gridData));
        recording->markGrid->flush(); recording->markGrid->unmap();
        if (auto r = bindGridBuffer(registry, recording->leases, *recording->markGrid, common.arguments); !r) { return r; }
        if (auto r = registry.bind(commands, recording->leases); !r) { return r; }
        commands.hostWriteBarrier();
    }
    if (auto r = commands.bindExecution(viewMark->pipeline->execution(), &common, sizeof(common)); !r) { return r; }
    if (auto r = commands.dispatch((uint32_t(view.current.viewport[1]) + 7u) / 8u,
        (uint32_t(view.current.viewport[2]) + 7u) / 8u); !r) { return r; }
    scope.work("markDispatches", 1);
    scope.work("faces", faces.size());
    scope.work("lightGrid", grid != nullptr);
    return {};
}

Result<std::vector<VirtualShadowMapResult>> VirtualShadowMaps::recordShared(VirtualShadowMapPhysicalPool& physicalPool,
    Device& device, CommandBuffer& commands, TextureView& depth, const ViewConstants& view,
    std::span<const VirtualShadowMapFaceRequest> faces, const VirtualShadowMapCasterResources& casters,
    std::span<const scene::RenderMaterial> materials, std::span<TextureView* const> alphaTextures,
    const VirtualShadowMapSettings& inputSettings, uint32_t capacity, bool demandDriven,
    std::string& log, CPUProfileRecorder* profiler, RenderGraphExecutionContext* gpuProfiler,
    const VirtualShadowMapReceiverResources* receiver, const ClusterLightGridSnapshot* markGrid,
    VirtualShadowMapRasterFeedback* rasterFeedback, RenderGraphExecutionContext* coarseRasterProfiler,
    RenderGraphExecutionContext* fineRasterProfiler)
{
    auto* context = RenderFrameContext::from(commands);
    if (!context || !context->recording() || faces.empty() || faces.size() > 384 ||
        capacity < faces.size() || capacity > 262144 || !validProjectionSettings(inputSettings)) {
        log += "Shared VSM requires a recording frame, valid settings and enough physical pages for every face.\n";
        return makeError(Error::InvalidArgument);
    }
    if (!device.capabilities().meshShader || !device.capabilities().shaderOutputLayer) {
        log += "Shared VSM requires mesh shaders with layered rendering support.\n";
        return makeError(Error::Unsupported);
    }
    std::unordered_set<VirtualShadowMaps*> uniqueFaces;
    for (const auto& face : faces) {
        if (!face.shadow || !face.light.enabled || !uniqueFaces.insert(face.shadow).second) {
            log += "Shared VSM faces must be enabled, unique cache objects.\n";
            return makeError(Error::InvalidArgument);
        }
    }
    if (!physicalPool.impl_ || physicalPool.impl_->device != &device) {
        physicalPool.impl_ = std::make_unique<VirtualShadowMapPhysicalPool::Impl>();
        physicalPool.impl_->device = &device;
    }
    auto& pool = *physicalPool.impl_;
    if (pool.pending) {
        if (pool.pending->submission->cancelled() || pool.pending->completion.isCancelled()) { pool.pending.reset(); }
        else if (pool.pending->submission->resolved() && pool.pending->completion.isSubmitted()) { pool.committed = std::move(pool.pending); }
        else {
            log += "Previous shared VSM recording must be submitted or cancelled.\n";
            return makeError(Error::InvalidArgument);
        }
    }
    auto registryResult = ResourceRegistry::forDevice(device);
    if (!registryResult) { return std::unexpected(registryResult.error()); }
    auto registry = *registryResult;
    const bool layered = inputSettings.cacheEnabled && inputSettings.cacheLayering;
    std::shared_ptr<SharedShadowPoolStorage> storage = pool.committed ? pool.committed->storage : nullptr;
    const bool reuseStorage = storage && storage->capacity == capacity && storage->pageSize == inputSettings.pageSize &&
        bool(storage->staticAtlas) == layered;
    if (pool.committed) {
        if (auto r = addCommandDependency(commands, pool.committed->completion); !r) { return std::unexpected(r.error()); }
    }
    if (!reuseStorage) {
        storage = std::make_shared<SharedShadowPoolStorage>();
        storage->device = &device; storage->capacity = capacity; storage->pageSize = inputSettings.pageSize;
        storage->pagesX = capacity > 4096 ? 64u : std::min(64u, std::bit_ceil(uint32_t(std::ceil(std::sqrt(float(capacity))))));
        storage->pagesY = capacity > 4096 ? 64u : (capacity + storage->pagesX - 1u) / storage->pagesX;
        storage->layers = (capacity + 4095u) / 4096u;
        auto createAtlas = [&]() -> Result<std::shared_ptr<ShadowAtlas>> {
            auto texture = device.createTexture({.usage = TextureUsageBits::Sampled | TextureUsageBits::TransferSource |
                TextureUsageBits::DepthStencilAttachment, .format = Format::D32Sfloat,
                .width = storage->pagesX * storage->pageSize, .height = storage->pagesY * storage->pageSize,
                .layerCount = storage->layers});
            if (!texture) { return std::unexpected(texture.error()); }
            auto atlasView = device.createTextureView(**texture, {.format = Format::D32Sfloat,
                .range = {0, 1, 0, storage->layers}, .forceArray = true});
            if (!atlasView) { return std::unexpected(atlasView.error()); }
            return std::make_shared<ShadowAtlas>(ShadowAtlas{std::move(*texture), std::move(*atlasView)});
        };
        auto atlas = createAtlas();
        if (!atlas) { return std::unexpected(atlas.error()); }
        storage->atlas = *atlas;
        if (layered) {
            atlas = createAtlas();
            if (!atlas) { return std::unexpected(atlas.error()); }
            storage->staticAtlas = *atlas;
            const uint32_t wordsPerPage = std::max(1u, (storage->pageSize * storage->pageSize - 1u) / 3u);
            std::vector<uint32_t> bankHandles;
            for (uint32_t first = 0; first < capacity; first += 4096u) {
                auto bank = device.createBuffer({.size = uint64_t(std::min(4096u, capacity - first)) * wordsPerPage * 4u,
                    .structureStride = 4, .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::Device});
                if (!bank) { return std::unexpected(bank.error()); }
                auto lease = registry->storageBuffer(**bank);
                if (!lease) { return std::unexpected(lease.error()); }
                bankHandles.push_back(lease->shaderIndex()); storage->leases.push_back(*lease);
                storage->hzbBanks.push_back(std::move(*bank));
            }
            auto table = device.createBuffer({.size = bankHandles.size() * sizeof(uint32_t), .structureStride = 4,
                .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload});
            if (!table) { return std::unexpected(table.error()); }
            auto* mapped = (*table)->map();
            if (!mapped) { return makeError(Error::Failure); }
            std::memcpy(mapped, bankHandles.data(), bankHandles.size() * sizeof(uint32_t));
            (*table)->flush(); (*table)->unmap();
            storage->hzbTable = std::move(*table);
        }
    }
    pool.recording.reset();
    std::erase_if(pool.frames, [&](const auto& candidate) {
        return candidate.use_count() == 1 && candidate->completion.isComplete() && candidate->storage != storage;
    });
    for (auto& candidate : pool.frames) {
        if (candidate.use_count() == 1 && candidate->completion.isComplete()) {
            pool.recording = candidate;
            break;
        }
    }
    if (!pool.recording) {
        pool.recording = std::make_shared<SharedShadowPoolFrame>();
        pool.frames.push_back(pool.recording);
    }
    auto recording = pool.recording;
    recording->storage = storage; recording->leases.clear(); recording->pipelineOwners.clear();
    recording->lodPageRequestsCopied = false;
    recording->lodPageRequestsDispatched = false;
    recording->lodPageRequestsSource = nullptr;
    if (inputSettings.cacheEnabled) {
        recording->casters = pool.committed && casters.owner && pool.committed->casterOwner.lock() == casters.owner
            ? pool.committed->casters : std::make_shared<const std::vector<VirtualShadowMapCasterState>>(casters.states);
        recording->casterOwner = casters.owner;
    } else {
        recording->casters.reset();
        recording->casterOwner.reset();
    }
    recording->completion = context->completion();
    recording->submission = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
    recording->receiverCamera = view.current;
    recording->receiverCutSerial = view.frame[3];
    recording->faceCount = uint32_t(faces.size()); recording->frameIndex = uint32_t(context->frameIndex());
    recording->allocationSerial = reuseStorage ? pool.committed->allocationSerial + 1u : 1u;
    CPUProfileScope frameBuffers(profiler, "Acquire shared VSM frame buffers");
    uint32_t sharedFrameBufferCreates = 0;
    auto acquire = [&](std::shared_ptr<Buffer>& buffer, uint64_t size, uint32_t stride, MemoryLocation location,
        BufferUsageBits extraUsage = BufferUsageBits::None) -> Result<> {
        if (!buffer || buffer->desc().size < size || buffer->desc().structureStride != stride ||
            (extraUsage != BufferUsageBits::None && !hasFlag(buffer->desc().usage, extraUsage))) {
            auto created = device.createBuffer({.size = size, .structureStride = stride,
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource | extraUsage, .memoryLocation = location});
            if (!created) { return std::unexpected(created.error()); }
            buffer = std::move(*created);
            ++sharedFrameBufferCreates;
        }
        return {};
    };
    auto settings = inputSettings;
    settings.unifiedMark = settings.unifiedMark && faces.size() > 1 && !settings.collectReceiverCoverage;
    settings.compactShadowViews = settings.compactShadowViews && settings.batchBuildRaster &&
        device.capabilities().computeSubgroupBallotArithmetic;
    if (settings.skipCleanDirectBuild) {
        // LightsPass takes its receiver from VBuffer; only this pool's committed
        // frame describes the receiver that populated its cache. Jitter is separate.
        const bool stationary = reuseStorage && pool.committed->receiverCutSerial == view.frame[3] &&
            std::memcmp(&view.current, &pool.committed->receiverCamera, sizeof(view.current)) == 0;
        frameBuffers.work("stationaryReceiver", stationary);
        settings.skipCleanDirectBuild = stationary && settings.batchBuildRaster && !settings.compactShadowViews &&
            !layered && settings.cacheEnabled && !settings.forceRedraw;
    }
    settings.physicalPageCount = capacity;
    const uint32_t metadataQuads = vsmSharedPoolTotalMetadataQuads(uint32_t(faces.size()), capacity) +
        (settings.skipCleanDirectBuild ? 2u : 0u);
    // metadata is device-only and ordered across frames by the committed pool
    // dependency; history ping-pongs across two slots so the current frame never
    // aliases committed->history.
    if (auto r = acquire(storage->metadata, uint64_t(metadataQuads) * 16u,
        16, MemoryLocation::Device, BufferUsageBits::Indirect); !r) { return std::unexpected(r.error()); }
    recording->metadata = storage->metadata;
    const Buffer* previousHistoryBuffer = reuseStorage ? pool.committed->history.get() : nullptr;
    auto& historySlot = storage->historySlots[0].get() == previousHistoryBuffer
        ? storage->historySlots[1] : storage->historySlots[0];
    if (auto r = acquire(historySlot, uint64_t(capacity) * 16u, 8, MemoryLocation::Device); !r) { return std::unexpected(r.error()); }
    recording->history = historySlot;
    if (auto r = acquire(recording->jobs, faces.size() * sizeof(ShadowPush), sizeof(ShadowPush), MemoryLocation::HostUpload); !r) { return std::unexpected(r.error()); }
    frameBuffers.work("sharedFrameBufferCreates", sharedFrameBufferCreates);
    frameBuffers.end();
    const char* entries[]{"vsmSharedPoolPrepareMain", "vsmSharedPoolPhysicalMain", "vsmSharedPoolPublishMain",
        "vsmBatchPrepareMain", "vsmSharedPoolAllocateMain", "vsmSharedPoolCountMain",
        "vsmSharedPoolAdmitMain", "vsmSharedPoolAssignMain", "vsmSharedPoolAdmitMain", "vsmSharedPoolAssignMain"};
    const bool useBatchedCount = settings.unifiedMark;
    const bool useBatchedAdmit = !layered && !settings.collectGPUWork;
    const bool useBatchedAssign = !settings.collectGPUWork;
    for (size_t index = 0; index < 10u; ++index) {
        if (index == 3u && !inputSettings.batchBuildRaster) { continue; }
        if (index == 4u && !settings.unifiedMark) { continue; }
        if (index == 5u && !useBatchedCount) { continue; }
        if (index == 6u && (!useBatchedAdmit || settings.compactShadowViews)) { continue; }
        if (index == 7u && (!useBatchedAssign || settings.compactShadowViews)) { continue; }
        if (index == 8u && (!useBatchedAdmit || !settings.compactShadowViews)) { continue; }
        if (index == 9u && (!useBatchedAssign || !settings.compactShadowViews)) { continue; }
        if (!pool.pipelines[index]) {
            std::vector<SlangMacroDefine> macros{{"VSM_SHARED_PHYSICAL_POOL", "1"}};
            if (index >= 6u) { macros.push_back({"VSM_CLUSTER_PAGE_BITSET", "1"}); }
            if (index >= 8u) { macros.push_back({"VSM_COMPACT_SHADOW_VIEWS", "1"}); }
            auto shader = ShaderRegistry::instance().getShader({.moduleName = "Features/VirtualShadowMaps/VSMPageAlloc",
                .entryPointName = entries[index], .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = macros}, log);
            if (!shader) { return std::unexpected(shader.error()); }
            auto module = ShaderRegistry::instance().getShaderModule(device, {.spirv = shader->spirv, .debugName = entries[index]});
            if (!module) { return std::unexpected(module.error()); }
            const uint32_t pushSize = index == 2u ? sizeof(VirtualShadowMapPhysicalPoolPublishPush) :
                index == 3u ? sizeof(VirtualShadowMapBatchPreparePush) : sizeof(VirtualShadowMapPhysicalPoolPush);
            auto pipeline = ShaderRegistry::instance().getComputePipeline(device, {.computeShader = {module->get()},
                .usesBindlessHeap = true, .bindlessUserPushDataSize = pushSize});
            if (!pipeline) { return std::unexpected(pipeline.error()); }
            pool.shaders[index] = std::move(*module); pool.pipelines[index] = std::move(*pipeline);
        }
        recording->pipelineOwners.push_back(pool.shaders[index]);
        recording->pipelineOwners.push_back(pool.pipelines[index]);
    }
    if (auto r = commands.retainResource(recording); !r) { return std::unexpected(r.error()); }
    if (auto r = commands.addSubmissionTransaction(recording->submission); !r) { return std::unexpected(r.error()); }
    // Publish pending now: any failure still leaves a transaction that must be
    // cancelled with the failed recording, never a partially usable pool state.
    pool.pending = recording;
    std::vector<VirtualShadowMapResult> results;
    std::vector<std::shared_ptr<State>> states;
    results.reserve(faces.size());
    states.reserve(faces.size());
    auto& previousReady = pool.barriers;
    previousReady.clear();
    for (const auto& bank : storage->hzbBanks) {
        previousReady.push_back({.buffer = bank.get(), .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}});
    }
    if (reuseStorage) {
        previousReady.push_back({.buffer = pool.committed->history.get(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}});
    }
    if (!previousReady.empty()) {
        if (auto r = commands.synchronize({.buffers = previousReady}); !r) { return std::unexpected(r.error()); }
    }
    CasterChangeContext casterChanges;
    auto faceSettings = settings;
    const bool batchReset = settings.unifiedMark;
    for (uint32_t index = 0; index < faces.size(); ++index) {
        const auto& face = faces[index];
        faceSettings.resolutionLodBias = settings.resolutionLodBias + face.additionalResolutionLodBias;
        auto result = face.shadow->recordInternal(device, commands, depth, view, face.light, casters,
            materials, alphaTextures, faceSettings, log, true, &face.output, profiler, gpuProfiler, receiver, &physicalPool, index,
            &casterChanges, rasterFeedback, face.trackWorldSnapshot, batchReset);
        if (!result) { return std::unexpected(result.error()); }
        results.push_back(*result); states.push_back(face.shadow->state_);
    }
    uint32_t directBuildGroups = 0u;
    if (settings.skipCleanDirectBuild) {
        // The pool emits one shared X/Y grid. Leave mixed PSO bins, compact
        // traversal and static merge work on their normal dispatch paths.
        const auto& first = *states.front();
        for (const auto& state : states) {
            if (!state->previous || state->push.dirtyBoundsCount || (state->push.cacheMode & kVSMCacheRestoreInactive) ||
                !state->push.enabled || !state->batch.buildGroups || state->programs->compactBuild ||
                state->batch.mergeStatic || state->programs->compute[3]->psoHash() != first.programs->compute[3]->psoHash()) {
                directBuildGroups = 0u;
                break;
            }
            directBuildGroups = std::max(directBuildGroups, state->batch.buildGroups);
        }
        settings.skipCleanDirectBuild = directBuildGroups != 0u;
    }
    auto* jobs = static_cast<ShadowPush*>(recording->jobs->map());
    if (!jobs) { return makeError(Error::Failure); }
    for (size_t index = 0; index < states.size(); ++index) { jobs[index] = makeMarkShadowPush(states[index]->push); }
    if (settings.unifiedMark && settings.pointLightFaceSelection) {
        for (size_t first = 0; first + 6 <= faces.size(); ++first) {
            if (jobs[first].projectionFace != 0u || jobs[first].lightType != uint32_t(VirtualShadowMapLightType::PointFace)) { continue; }
            const auto& light = faces[first];
            uint32_t face = 0;
            for (; face < 6; ++face) {
                const auto& candidate = faces[first + face];
                const auto& job = jobs[first + face];
                if (job.lightType != uint32_t(VirtualShadowMapLightType::PointFace) || job.projectionFace != face ||
                    job.filterMode != uint32_t(VirtualShadowMapFilter::Hard) ||
                    candidate.sourceSlot != light.sourceSlot || candidate.light.position != light.light.position) { break; }
            }
            // PCF/SMRT Mark must still request pages for samples on neighboring faces.
            if (face == 6) { jobs[first].projectionFlags |= kVSMPointGroupFirst; }
        }
    }
    recording->jobs->flush(); recording->jobs->unmap();
    VirtualShadowMapPhysicalPoolPush push{};
    push.faceCount = uint32_t(faces.size()); push.capacity = capacity;
    push.demandDriven = demandDriven; push.frameIndex = recording->frameIndex; push.previousHistory = UINT32_MAX;
    push.allocationSerialLow = uint32_t(recording->allocationSerial);
    push.allocationSerialHigh = uint32_t(recording->allocationSerial >> 32u);
    push.preserveDormant = settings.cacheEnabled && settings.maxLightCacheAge != 0;
    push.directBuildGroups = directBuildGroups;
    auto bindBuffer = [&](Buffer& buffer, uint32_t& handle) -> Result<> {
        auto lease = registry->storageBuffer(buffer);
        if (!lease) { return std::unexpected(lease.error()); }
        handle = lease->shaderIndex(); recording->leases.push_back(*lease);
        return {};
    };
    if (auto r = bindBuffer(*recording->jobs, push.jobs); !r) { return std::unexpected(r.error()); }
    if (auto r = bindBuffer(*recording->metadata, push.metadata); !r) { return std::unexpected(r.error()); }
    if (auto r = bindBuffer(*recording->history, push.history); !r) { return std::unexpected(r.error()); }
    if (reuseStorage) {
        if (auto r = bindBuffer(*pool.committed->history, push.previousHistory); !r) { return std::unexpected(r.error()); }
    }
    if (auto r = registry->bind(commands, recording->leases); !r) { return std::unexpected(r.error()); }
    if (batchReset) {
        auto resetGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM reset") : RenderGraphExecutionContext::ProfileScope{};
        auto resetSubGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM reset prepare") : RenderGraphExecutionContext::ProfileScope{};
        commands.hostWriteBarrier();
        pool.barriers.clear();
        pool.barriers.push_back({.buffer = recording->metadata.get(),
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
        pool.barriers.push_back({.buffer = recording->history.get(),
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
        constexpr std::array<size_t, 5> deviceSlots{1, 3, 4, 7, 9};
        for (const auto& state : states) {
            if (!state->pendingReset.valid) { continue; }
            for (size_t slot : deviceSlots) {
                pool.barriers.push_back({.buffer = state->resources->buffers[slot].get(),
                    .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
            }
            if (state->resources->coarseRasterQueue) {
                pool.barriers.push_back({.buffer = state->resources->coarseRasterQueue.get(),
                    .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
            }
            if (state->resources->hierarchyHZBQueue) {
                pool.barriers.push_back({.buffer = state->resources->hierarchyHZBQueue.get(),
                    .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
            }
            if (state->pendingReset.staticPageHZB) {
                pool.barriers.push_back({.buffer = state->resources->staticHZB.get(),
                    .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}});
                pool.barriers.push_back({.buffer = state->resources->staticHZBJobs.get(),
                    .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}});
            }
            if (state->pendingReset.reuse && state->pendingReset.previousPages) {
                pool.barriers.push_back({.buffer = state->pendingReset.previousPages,
                    .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}});
            }
        }
        if (!pool.barriers.empty()) {
            if (auto r = commands.synchronize({.buffers = pool.barriers}); !r) { return std::unexpected(r.error()); }
        }
        bool anyBounds = false;
        for (const auto& state : states) {
            if (state->pendingReset.valid && state->pendingReset.rectangleCapacity != 0) {
                anyBounds = true;
                if (auto r = commands.bindExecution(state->programs->compute[15]->execution(), &state->push, sizeof(ShadowPush)); !r) {
                    return std::unexpected(r.error());
                }
                if (auto r = commands.dispatch(state->pendingReset.remapLevelCount, state->pendingReset.boundsLayers); !r) {
                    return std::unexpected(r.error());
                }
            }
        }
        if (anyBounds) {
            pool.barriers.clear();
            for (const auto& state : states) {
                if (state->pendingReset.valid && state->pendingReset.rectangleCapacity != 0) {
                    pool.barriers.push_back({.buffer = state->resources->buffers[8].get(),
                        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
                }
            }
            if (auto r = commands.synchronize({.buffers = pool.barriers}); !r) { return std::unexpected(r.error()); }
        }
        resetSubGpu.next("VSM reset dispatch");
        bool canBatchReset = !states.empty() && !layered && !settings.collectGPUWork;
        uint32_t maxResetGroups = 0u;
        const auto& firstProg = *states.front()->programs;
        const VirtualShadowMapPhysicalPool::Impl::ResetPermutation resetPerm{
            .clusterPageRaster = firstProg.clusterPageRaster,
            .dirtyPageHierarchy = firstProg.dirtyPageHierarchy,
            .compactBuild = firstProg.compactBuild,
            .instanceBuild = firstProg.instanceBuild};
        for (const auto& state : states) {
            const auto& prog = *state->programs;
            if (!state->pendingReset.valid || prog.gpuLOD || prog.staticPageHZB || prog.twoPassHZB ||
                prog.receiverMask || prog.pageWindowRaster ||
                prog.clusterPageRaster != resetPerm.clusterPageRaster ||
                prog.dirtyPageHierarchy != resetPerm.dirtyPageHierarchy ||
                prog.compactBuild != resetPerm.compactBuild ||
                prog.instanceBuild != resetPerm.instanceBuild) {
                canBatchReset = false;
                break;
            }
            maxResetGroups = std::max(maxResetGroups, state->pendingReset.resetGroups);
        }
        if (canBatchReset && maxResetGroups != 0u) {
            if (!pool.batchedReset || pool.batchedReset->permutation != resetPerm) {
                std::vector<SlangMacroDefine> macros{{"VSM_SHARED_PHYSICAL_POOL", "1"}, {"VSM_CLUSTER_PAGE_BITSET", "1"}};
                if (resetPerm.clusterPageRaster) { macros.push_back({"VSM_CLUSTER_PAGE_RASTER", "1"}); }
                if (resetPerm.dirtyPageHierarchy) { macros.push_back({"VSM_DIRTY_PAGE_HIERARCHY", "1"}); }
                if (resetPerm.compactBuild) { macros.push_back({"VSM_COMPACT_BUILD", "1"}); }
                if (resetPerm.instanceBuild) { macros.push_back({"VSM_INSTANCE_BUILD", "1"}); }
                auto shader = ShaderRegistry::instance().getShader({.moduleName = "Features/VirtualShadowMaps/VSMPageAlloc",
                    .entryPointName = "vsmSharedPoolResetMain", .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                    .macroDefines = macros}, log);
                if (!shader) { return std::unexpected(shader.error()); }
                auto module = ShaderRegistry::instance().getShaderModule(device, {.spirv = shader->spirv, .debugName = "vsmSharedPoolResetMain"});
                if (!module) { return std::unexpected(module.error()); }
                auto pipeline = ShaderRegistry::instance().getComputePipeline(device, {.computeShader = {module->get()},
                    .usesBindlessHeap = true, .bindlessUserPushDataSize = sizeof(VirtualShadowMapPhysicalPoolPush)});
                if (!pipeline) { return std::unexpected(pipeline.error()); }
                pool.batchedReset = std::make_shared<VirtualShadowMapPhysicalPool::Impl::ResetPipeline>(
                    VirtualShadowMapPhysicalPool::Impl::ResetPipeline{resetPerm, std::move(*module), std::move(*pipeline)});
            }
            recording->pipelineOwners.push_back(pool.batchedReset->shader);
            recording->pipelineOwners.push_back(pool.batchedReset->pipeline);
            if (auto r = commands.bindExecution(pool.batchedReset->pipeline->execution(), &push, sizeof(push)); !r) {
                return std::unexpected(r.error());
            }
            if (auto r = commands.dispatch(maxResetGroups, push.faceCount); !r) {
                return std::unexpected(r.error());
            }
        } else {
            for (const auto& state : states) {
                if (!state->pendingReset.valid) { continue; }
                if (auto r = commands.bindExecution(state->programs->compute[0]->execution(), &state->push, sizeof(ShadowPush)); !r) {
                    return std::unexpected(r.error());
                }
                if (auto r = commands.dispatch(state->pendingReset.resetGroups); !r) {
                    return std::unexpected(r.error());
                }
            }
        }
        resetSubGpu.next("VSM reset publish");
        pool.barriers.clear();
        for (const auto& state : states) {
            if (!state->pendingReset.valid) { continue; }
            for (size_t slot : {1u, 4u, 7u, 9u}) {
                pool.barriers.push_back({.buffer = state->resources->buffers[slot].get(),
                    .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
            }
            if (state->pendingReset.groupedFineRaster) {
                pool.barriers.push_back({.buffer = state->resources->buffers[3].get(),
                    .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
            }
        }
        if (!pool.barriers.empty()) {
            if (auto r = commands.synchronize({.buffers = pool.barriers}); !r) { return std::unexpected(r.error()); }
        }
    }
    const auto preparePublishBarriers = [&](std::vector<BufferBarrierDesc>& barriers, bool activeViews, bool computeOnly) {
        barriers.clear();
        barriers.reserve(2 + states.size() * (activeViews ? 4 : 3));
        const SyncScope before = computeOnly ?
            SyncScope{PipelineStageBits::ComputeShader, AccessBits::ShaderWrite} :
            SyncScope{PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite};
        auto append = [&](Buffer* buffer) { barriers.push_back({.buffer = buffer,
            .before = before,
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}}); };
        append(recording->metadata.get()); append(recording->history.get());
        for (const auto& state : states) {
            for (size_t index : {1u, 4u, 9u}) { append(state->resources->buffers[index].get()); }
            if (activeViews) { append(state->resources->cacheDiagnostics.get()); }
            if (state->resources->coarseRasterQueue) { append(state->resources->coarseRasterQueue.get()); }
            if (state->resources->hierarchyHZBQueue) { append(state->resources->hierarchyHZBQueue.get()); }
        }
    };
    auto publishSubset = [&](bool includeMetadata, bool includeHistory, bool includePages, bool includeStats,
        bool includeOwners, bool includeActiveViews = false, bool includeCoarseQueue = false,
        bool includeDirectBuildIndirect = false) -> Result<> {
        pool.barriers.clear();
        const SyncScope before{PipelineStageBits::ComputeShader, AccessBits::ShaderWrite};
        const SyncScope after{PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite};
        auto append = [&](Buffer* buffer) {
            pool.barriers.push_back({.buffer = buffer, .before = before, .after = after});
        };
        if (includeMetadata) { append(recording->metadata.get()); }
        if (includeHistory) { append(recording->history.get()); }
        for (const auto& state : states) {
            if (includePages) { append(state->resources->buffers[1].get()); }
            if (includeStats) { append(state->resources->buffers[4].get()); }
            if (includeOwners) { append(state->resources->buffers[9].get()); }
            if (includeActiveViews) { append(state->resources->cacheDiagnostics.get()); }
            if (includeCoarseQueue && state->resources->coarseRasterQueue) { append(state->resources->coarseRasterQueue.get()); }
        }
        if (includeDirectBuildIndirect) {
            pool.barriers.push_back({.buffer = recording->metadata.get(),
                .before = before,
                .after = {PipelineStageBits::DrawIndirect, AccessBits::IndirectRead},
                .range = {uint64_t(vsmSharedPoolDirectBuildArgumentQuad(push.faceCount, capacity, false)) * 16u, 32u}});
        }
        return pool.barriers.empty() ? Result<>{} : commands.synchronize({.buffers = pool.barriers});
    };
    if (!batchReset) {
        preparePublishBarriers(pool.barriers, false, false);
        commands.hostWriteBarrier();
        if (auto r = commands.synchronize({.buffers = pool.barriers}); !r) { return std::unexpected(r.error()); }
    }
    uint32_t maxAllocationBlocks = 0u;
    for (const auto& state : states) {
        maxAllocationBlocks = std::max(maxAllocationBlocks, (state->push.totalPages + 255u) / 256u);
    }
    auto dispatchGlobal = [&](size_t pipeline, uint32_t groupsX = 1u, uint32_t groupsY = 1u) -> Result<> {
        if (auto r = commands.bindExecution(pool.pipelines[pipeline]->execution(), &push, sizeof(push)); !r) { return r; }
        return commands.dispatch(groupsX, groupsY);
    };
    auto dispatchPerFace = [&](size_t pipeline, bool singleGroup = false) -> Result<> {
        for (const auto& state : states) {
            if (auto r = commands.bindExecution(state->programs->compute[pipeline]->execution(), &state->push, sizeof(ShadowPush)); !r) { return r; }
            if (auto r = commands.dispatch(singleGroup ? 1u : (state->push.totalPages + 255u) / 256u); !r) { return r; }
        }
        return {};
    };
    if (settings.unifiedMark) {
        CPUProfileScope markCPU(profiler, "Record VSM marking commands");
        auto markGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM view mark") : RenderGraphExecutionContext::ProfileScope{};
        if (std::ranges::any_of(states, [](const auto& state) { return state->push.clipmapCount != 0; })) {
            int localFilterMode = 0;
            bool anyCelestialOrDirectional = false;
            bool hasPointLights = false;
            for (size_t i = 0; i < states.size(); ++i) {
                const auto& state = states[i];
                if (faces[i].sourceSlot < 2u || state->push.lightType == 0u) {
                    if (state->push.clipmapCount != 0u && state->push.enabled != 0u) {
                        anyCelestialOrDirectional = true;
                    }
                } else {
                    if (state->push.lightType == 2u) { hasPointLights = true; }
                    if (state->push.filterMode == 2u) {
                        localFilterMode = 2;
                    } else if ((state->push.filterMode == 1u || state->push.filterMode == 3u) && localFilterMode == 0) {
                        localFilterMode = 1;
                    }
                }
            }
            const bool localFiltered = localFilterMode != 0;
            bool splitCelestialMark = !settings.collectGPUWork && markGrid != nullptr && !localFiltered &&
                device.capabilities().computeSubgroupBallotArithmetic && !layered;
            if (splitCelestialMark) {
                std::array<bool, 64> seenSlot{};
                bool anyCelestial = false;
                for (uint32_t first = 0; first < faces.size();) {
                    const uint32_t slot = faces[first].sourceSlot;
                    if (slot >= seenSlot.size() || seenSlot[slot]) { splitCelestialMark = false; break; }
                    seenSlot[slot] = true;
                    uint32_t end = first + 1u;
                    while (end < faces.size() && faces[end].sourceSlot == slot) { ++end; }
                    if (slot < 2u) {
                        for (uint32_t i = first; i < end; ++i) {
                            if (states[i]->push.lightType != 0u) { splitCelestialMark = false; break; }
                            if (states[i]->push.clipmapCount != 0u && states[i]->push.enabled != 0u) { anyCelestial = true; }
                        }
                    }
                    first = end;
                }
                splitCelestialMark &= anyCelestial;
            }
            if (splitCelestialMark) {
                const bool anyLocalMark = std::ranges::any_of(states, [&](const auto& state) {
                    const size_t i = size_t(&state - states.data());
                    return faces[i].sourceSlot >= 2u && state->push.clipmapCount != 0u && state->push.enabled != 0u;
                });
                // Dispatch local-only hard view mark first (uploads grid + hostWriteBarrier),
                // then immediately dispatch dedicated directional vsmMarkMain with zero barrier
                // between them so both overlap concurrently on disjoint per-face page buffers.
                if (anyLocalMark) {
                    if (auto r = pool.recordViewMark(commands, *registry, makeMarkShadowPush(states.front()->push), push.jobs, faces, settings,
                        markGrid, view, localFilterMode, false, hasPointLights, log, profiler); !r) { return std::unexpected(r.error()); }
                }
                const uint32_t groupsX = (uint32_t(view.current.viewport[1]) + 7u) / 8u;
                const uint32_t groupsY = (uint32_t(view.current.viewport[2]) + 7u) / 8u;
                for (size_t i = 0; i < states.size(); ++i) {
                    const auto& state = states[i];
                    if (faces[i].sourceSlot >= 2u || state->push.clipmapCount == 0u || state->push.enabled == 0u) { continue; }
                    const ShadowPush markPush = makeMarkShadowPush(state->push);
                    if (auto r = commands.bindExecution(state->programs->compute[1]->execution(), &markPush, sizeof(ShadowPush)); !r) {
                        return std::unexpected(r.error());
                    }
                    if (auto r = commands.dispatch(groupsX, groupsY); !r) { return std::unexpected(r.error()); }
                }
            } else {
                if (auto r = pool.recordViewMark(commands, *registry, makeMarkShadowPush(states.front()->push), push.jobs, faces, settings,
                    markGrid, view, localFilterMode, anyCelestialOrDirectional, hasPointLights, log, profiler); !r) { return std::unexpected(r.error()); }
            }
            if (auto r = publishSubset(false, false, true, settings.collectGPUWork, layered); !r) { return std::unexpected(r.error()); }
        }
        markCPU.end();
        markGpu.next("VSM allocator count");
        if (auto r = dispatchGlobal(5, maxAllocationBlocks, push.faceCount); !r) { return std::unexpected(r.error()); }
        if (auto r = publishSubset(false, false, false, false, true); !r) { return std::unexpected(r.error()); }
        markGpu.next("VSM allocator allocate");
        if (auto r = dispatchGlobal(4, push.faceCount); !r) { return std::unexpected(r.error()); }
        if (auto r = publishSubset(false, false, false, true, false); !r) { return std::unexpected(r.error()); }
    }
    auto allocationGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM shared physical pool") : RenderGraphExecutionContext::ProfileScope{};
    if (auto r = dispatchGlobal(0); !r) { return std::unexpected(r.error()); }
    if (auto r = publishSubset(true, false, false, false, true); !r) { return std::unexpected(r.error()); }
    if (useBatchedAdmit) {
        if (auto r = dispatchGlobal(settings.compactShadowViews ? 8u : 6u, maxAllocationBlocks, push.faceCount); !r) {
            return std::unexpected(r.error());
        }
    } else {
        if (auto r = dispatchPerFace(7); !r) { return std::unexpected(r.error()); }
    }
    if (auto r = publishSubset(true, false, true, true, true); !r) { return std::unexpected(r.error()); }
    if (auto r = dispatchGlobal(1); !r) { return std::unexpected(r.error()); }
    if (auto r = publishSubset(true, false, false, false, true, false, false, settings.skipCleanDirectBuild); !r) {
        return std::unexpected(r.error());
    }
    CPUProfileScope assignmentCPU(profiler, "Publish VSM page assignments");
    assignmentCPU.work("gatedDirectBuildBarriers", settings.skipCleanDirectBuild ? 1u : 0u);
    if (useBatchedAssign) {
        if (auto r = dispatchGlobal(settings.compactShadowViews ? 9u : 7u, maxAllocationBlocks, push.faceCount); !r) {
            return std::unexpected(r.error());
        }
    } else {
        if (auto r = dispatchPerFace(9); !r) { return std::unexpected(r.error()); }
    }
    const bool anyCoarseQueue = std::ranges::any_of(states, [](const auto& s) { return bool(s->resources->coarseRasterQueue); });
    if (auto r = publishSubset(true, true, true, true, true, settings.compactShadowViews || anyCoarseQueue, true); !r) {
        return std::unexpected(r.error());
    }
    assignmentCPU.end();
    allocationGpu.end();
    pool.barriers.clear();
    pool.activeViewBarriers.clear();
    if (!reuseStorage) {
        for (const auto& atlas : {storage->atlas, storage->staticAtlas}) {
            if (!atlas) { continue; }
            const TextureBarrierDesc begin{.texture = atlas->texture.get(), .oldLayout = TextureLayout::Undefined,
                .newLayout = TextureLayout::DepthStencilAttachment,
                .after = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilWrite}, .range = {0, 1, 0, storage->layers}};
            if (auto r = commands.synchronize({.textures = {&begin, 1}}); !r) { return std::unexpected(r.error()); }
            const RenderingAttachmentDesc attachment{.view = atlas->view.get(), .layout = TextureLayout::DepthStencilAttachment,
                .loadOp = LoadOp::Clear, .storeOp = StoreOp::Store, .clearDepth = 0};
            if (auto r = commands.beginRendering({.renderArea = {.width = atlas->texture->desc().width, .height = atlas->texture->desc().height},
                .depthStencilAttachment = &attachment, .layerCount = storage->layers}); !r) { return std::unexpected(r.error()); }
            commands.endRendering();
            const TextureBarrierDesc ready{.texture = atlas->texture.get(), .oldLayout = TextureLayout::DepthStencilAttachment,
                .newLayout = TextureLayout::ShaderRead, .before = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilWrite},
                .after = {PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader, AccessBits::ShaderRead}, .range = {0, 1, 0, storage->layers}};
            if (auto r = commands.synchronize({.textures = {&ready, 1}}); !r) { return std::unexpected(r.error()); }
        }
    }
    if (settings.batchBuildRaster) {
        if (auto r = recordBatched(physicalPool, commands, states, settings, log, profiler, gpuProfiler,
            rasterFeedback, coarseRasterProfiler, fineRasterProfiler); !r) {
            return std::unexpected(r.error());
        }
    } else {
        for (const auto& state : states) {
            if (auto r = state->finish(); !r) { return std::unexpected(r.error()); }
        }
    }
    for (const auto& state : states) { state->finish = {}; }
    if (casters.gpuLOD && casters.gpuLOD->stream) {
        if (auto r = casters.gpuLOD->stream->cmdCollectShadowPageRequests(commands,
            *casters.gpuLOD->pageRequests, casters.gpuLOD->pageCount); !r) { return std::unexpected(r.error()); }
    }
    pool.recording.reset();
    return results;
}

Result<> VirtualShadowMaps::recordBatched(VirtualShadowMapPhysicalPool& physicalPool, CommandBuffer& commands,
    std::span<const std::shared_ptr<State>> states, const VirtualShadowMapSettings& settings,
    std::string& log, CPUProfileRecorder* profiler, RenderGraphExecutionContext* gpuProfiler,
    VirtualShadowMapRasterFeedback* rasterFeedback, RenderGraphExecutionContext* coarseRasterProfiler,
    RenderGraphExecutionContext* fineRasterProfiler)
{
    auto& pool = *physicalPool.impl_;
    auto& frame = *pool.recording;
    auto& storage = *frame.storage;
    auto& first = *states.front();
    const bool layered = bool(storage.staticAtlas);
    CPUProfileScope total(profiler, "Record VSM build and raster batches");
    CPUProfileScope phase(profiler, "Group VSM batch jobs");
    uint64_t computeDispatches = 0, prepareDispatches = 0, meshDraws = 0, renderingPasses = 0;
    uint64_t computeBins = 0, rasterBins = 0;
    auto& scratch = pool.batchScratch;
    auto& [hierarchy, initialBuild, indirectBuild, finalize, propagate, hzb, dynamicCull,
        prepareHierarchyHZB, hierarchyHistory, resetHierarchyPost, retestHierarchy, buildHierarchyPost,
        finalizeHierarchyPost, drawHierarchyPost, propagateHierarchyPost, coarseWork] = scratch.stages;
    auto& [raster, classify, historyHZB, currentHZB, retest, postRaster] = scratch.layerStages;
    struct ClearScratch
    {
        ShadowBatchRecordingScratch& batch;
        std::vector<BufferBarrierDesc>& barriers;
        ~ClearScratch() { batch.clear(); barriers.clear(); }
    } clearScratch{scratch, pool.barriers};

    size_t jobCount = 0;
    const auto add = [&](ShadowBatchStage& stage, auto& pipeline, const ShadowPush& push, uint32_t upperBound,
        uint32_t countBuffer = UINT32_MAX, uint32_t countWord = 0) {
        if (!upperBound) { return; }
        auto& bin = stage.bin(pipeline);
        bin.jobs.emplace_back(push, countBuffer, countWord, upperBound, 0u);
        ++jobCount;
        bin.upperBound = std::max(bin.upperBound, upperBound);
        bin.indirect |= countBuffer != UINT32_MAX;
    };
    bool hasCompact = false, hasInstance = false;
    const State* hybrid = nullptr;
    for (const auto& state : states) {
        const auto& programs = *state->programs;
        if (!hybrid && programs.clusterHybridRaster) { hybrid = state.get(); }
        const auto& work = state->batch;
        auto push = state->push;
        push.workBase = 0;
        const bool hierarchyRetest = programs.hierarchyHZB && (push.cacheMode & 1u) && push.enabled;
        hasCompact |= programs.compactBuild;
        hasInstance |= programs.instanceBuild;
        if (programs.dirtyPageHierarchy) { add(hierarchy, *programs.compute[12], push, work.hierarchyGroups); }
        if (push.enabled && work.buildGroups) {
            add(initialBuild, *programs.compute[programs.compactBuild ? 10 : 3], push, work.buildGroups);
            if (programs.compactBuild) {
                for (uint32_t batch = 0; batch < work.compactBatches; ++batch) {
                    push.workBase = batch * kDrawBatchSize;
                    add(indirectBuild, *programs.compute[3], push, kDrawBatchSize, push.arguments,
                        (push.batchCount + push.coarseBatchCount + batch) * 3u);
                    if (hierarchyRetest) {
                        add(buildHierarchyPost, *programs.compute[3], push, kDrawBatchSize, push.arguments,
                            (push.batchCount + push.coarseBatchCount + batch) * 3u);
                    }
                }
            }
        }
        push.workBase = 0;
        const bool packedCoarseRaster = bool(state->resources->coarseRasterQueue);
        if (packedCoarseRaster) {
            constexpr uint32_t slotsPerGroup = kVSMCoarseRasterSlotsPerTicket * 64u;
            const uint32_t groups = uint32_t((uint64_t(push.triangleCount) + slotsPerGroup - 1u) / slotsPerGroup);
            add(coarseWork, *programs.buildCoarseWork, push, groups, push.sampleReserved, kVSMCoarseRasterDispatchGroups);
        }
        const uint32_t pageGroups = (push.totalPages + 63u) / 64u;
        const auto& finalizePipeline = packedCoarseRaster ? *programs.packedCoarseFinalize : *programs.compute[4];
        add(finalize, finalizePipeline, push, (std::max(push.totalPages, push.batchCount + push.coarseBatchCount) + 63u) / 64u);
        if (push.clipmapCount != 0) {
            add(hierarchyRetest ? propagateHierarchyPost : propagate, *programs.compute[11], push, pageGroups);
        }
        if (hierarchyRetest) {
            add(prepareHierarchyHZB, *programs.prepareHierarchyHZB, push, pageGroups);
            add(resetHierarchyPost, *programs.resetHierarchyPost, push, (work.compactBatches + 63u) / 64u);
            add(finalizeHierarchyPost, *programs.finalizeHierarchyPost, push, (std::max(push.totalPages, push.batchCount) + 63u) / 64u);
            const uint32_t maxPages = std::min(push.totalPages - 1u, push.physicalPageCount);
            const uint32_t pageBatches = (maxPages + kDrawBatchSize - 1u) / kDrawBatchSize;
            const uint32_t retestOffset = work.hybridDrawOffset + 6u * push.batchCount + 2u * pageBatches;
            for (uint32_t batch = 0; batch < work.hierarchyHZBBatches; ++batch) {
                push.workBase = batch * kDrawBatchSize;
                add(retestHierarchy, *programs.retestHierarchyHZB, push, kDrawBatchSize, push.arguments,
                    (retestOffset + batch) * 3u);
            }
        }
        if (programs.staticPageHZB) {
            add(hzb, *programs.compute[13], push, push.physicalPageCount, work.hzbJobs, 0);
        }
        for (uint32_t batch = 0; batch < work.visibilityBatches; ++batch) {
            push.geometry = work.dynamicGeometry;
            push.workBase = batch * kDrawBatchSize;
            add(dynamicCull, *programs.compute[14], push, kDrawBatchSize, work.hzbJobs,
                6u + push.physicalPageCount + batch * 3u);
        }
        if (!push.enabled) { continue; }
        for (uint32_t layer = 0; layer < (layered ? 2u : 1u); ++layer) {
            const bool staticPass = layered && layer == 0;
            push = state->push;
            push.geometry = layered ? (staticPass ? work.staticGeometry : work.dynamicGeometry) : push.geometry;
            const uint32_t rasterLayer = staticPass ? 2u : (work.visibilityBatches ? 4u : 0u);
            const uint32_t drawOffset = work.mergeStatic && !staticPass ? work.mergeDrawOffset : 0u;
            push.rasterCoarse = rasterLayer | 1u;
            auto& coarsePipeline = packedCoarseRaster ? *programs.packedCoarseRaster : *programs.raster;
            for (uint32_t batch = 0; batch < push.coarseBatchCount; ++batch) {
                push.workBase = batch * kDrawBatchSize;
                add(raster[layer], coarsePipeline, push, kDrawBatchSize, push.arguments,
                    (drawOffset + push.batchCount + batch) * 3u);
            }
            push.rasterCoarse = rasterLayer;
            auto& finePipeline = programs.packedRaster ? *programs.packedRaster : *programs.raster;
            const bool classifyFine = programs.clusterHybridRaster || programs.twoPassHZB;
            const uint32_t fineDrawOffset = classifyFine ?
                work.hybridDrawOffset + (staticPass ? push.batchCount : 0u) : drawOffset;
            const bool retestHistory = programs.twoPassHZB && (push.cacheMode & 1u);
            if (retestHistory) {
                const uint32_t maxPages = std::min(push.totalPages - 1u, push.physicalPageCount);
                const uint32_t pageBatches = (maxPages + kDrawBatchSize - 1u) / kDrawBatchSize;
                const uint32_t hzbOffset = work.hybridDrawOffset + 6u * push.batchCount + (staticPass ? pageBatches : 0u);
                for (uint32_t batch = 0; batch < pageBatches; ++batch) {
                    push.workBase = batch * kDrawBatchSize;
                    const uint32_t groups = std::min(kDrawBatchSize, maxPages - push.workBase);
                    add(hierarchyRetest ? hierarchyHistory : historyHZB[layer], *programs.buildRasterHZB, push, groups,
                        push.arguments, (hzbOffset + batch) * 3u);
                    auto current = push;
                    current.rasterCoarse |= 8u;
                    add(currentHZB[layer], *programs.buildRasterHZB, current, groups, push.arguments, (hzbOffset + batch) * 3u);
                }
            }
            for (uint32_t batch = 0; batch < push.batchCount; ++batch) {
                push.workBase = batch * kDrawBatchSize;
                add(raster[layer], finePipeline, push, kDrawBatchSize, push.arguments, (fineDrawOffset + batch) * 3u);
                if (classifyFine) {
                    add(classify[layer], *programs.hybridRaster, push, kDrawBatchSize,
                        push.arguments, (drawOffset + batch) * 3u);
                }
                if (retestHistory) {
                    add(retest[layer], *programs.retestRasterHZB, push, kDrawBatchSize, push.arguments,
                        (fineDrawOffset + 2u * push.batchCount + batch) * 3u);
                    add(postRaster[layer], finePipeline, push, kDrawBatchSize, push.arguments,
                        (fineDrawOffset + 4u * push.batchCount + batch) * 3u);
                }
                if (hierarchyRetest) {
                    auto recovered = push;
                    recovered.rasterCoarse |= kVSMHierarchyHZBPostRaster;
                    add(drawHierarchyPost, finePipeline, recovered, kDrawBatchSize, push.arguments, batch * 3u);
                }
            }
        }
    }
    phase.next("Write VSM batch job table");
    auto acquire = [&](std::shared_ptr<Buffer>& buffer, uint64_t size, uint32_t stride, MemoryLocation memory) -> Result<> {
        if (!buffer || buffer->desc().size < size) {
            auto created = pool.device->createBuffer({.size = size, .structureStride = stride,
                .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect, .memoryLocation = memory});
            if (!created) { return std::unexpected(created.error()); }
            buffer = std::move(*created);
        }
        return {};
    };
    const size_t jobBytes = jobCount * sizeof(ShadowBatchJob);
    if (auto r = acquire(frame.batchJobs, jobBytes, sizeof(ShadowBatchJob), MemoryLocation::HostUpload); !r) { return r; }
    auto* mapped = static_cast<uint8_t*>(frame.batchJobs->map());
    if (!mapped) { log += "Unable to map VSM batch jobs.\n"; return makeError(Error::Failure); }
    size_t firstJob = 0;
    uint32_t argumentWords = 0;
    auto appendStage = [&](ShadowBatchStage& stage, bool mesh, bool compactRows = false) {
        for (auto& bin : stage.bins()) {
            bin.firstJob = uint32_t(firstJob);
            bin.argumentWord = argumentWords;
            bin.compactRows = compactRows;
            std::memcpy(mapped + firstJob * sizeof(ShadowBatchJob), bin.jobs.data(), bin.jobs.size() * sizeof(ShadowBatchJob));
            firstJob += bin.jobs.size();
            const uint32_t rows = uint32_t(bin.jobs.size());
            if (mesh) { argumentWords += rows * 3u; }
            else if (bin.indirect || compactRows) {
                const uint32_t xBlocks = (bin.upperBound + kDrawBatchSize - 1u) / kDrawBatchSize;
                const uint32_t yBlocks = (rows + kDrawBatchSize - 1u) / kDrawBatchSize;
                argumentWords += xBlocks * (yBlocks * 3u + (compactRows ? rows : 0u));
            }
        }
    };
    for (auto* stage : {&hierarchy, &finalize, &propagate, &hzb, &dynamicCull, &coarseWork,
             &prepareHierarchyHZB, &hierarchyHistory, &resetHierarchyPost,
             &finalizeHierarchyPost, &propagateHierarchyPost}) { appendStage(*stage, false); }
    for (auto* stage : {&initialBuild, &indirectBuild, &retestHierarchy, &buildHierarchyPost}) {
        appendStage(*stage, false, settings.compactShadowViews);
    }
    for (auto& stage : raster) { appendStage(stage, true); }
    for (auto& stage : postRaster) { appendStage(stage, true); }
    appendStage(drawHierarchyPost, true);
    for (auto* stages : {&classify, &historyHZB, &currentHZB, &retest}) {
        for (auto& stage : *stages) { appendStage(stage, false); }
    }
    assert(firstJob == jobCount);
    frame.batchJobs->flush(); frame.batchJobs->unmap();
    phase.work("jobBytes", jobBytes);
    if (argumentWords) {
        if (auto r = acquire(frame.storage->batchArguments, uint64_t(argumentWords) * 4u, 4, MemoryLocation::Device); !r) { return r; }
        frame.batchArguments = frame.storage->batchArguments;
    }
    auto jobLease = first.registry->storageBuffer(*frame.batchJobs);
    if (!jobLease) { return std::unexpected(jobLease.error()); }
    frame.leases.push_back(*jobLease);
    uint32_t argumentHandle = UINT32_MAX;
    if (argumentWords) {
        auto lease = first.registry->storageBuffer(*frame.batchArguments);
        if (!lease) { return std::unexpected(lease.error()); }
        argumentHandle = lease->shaderIndex(); frame.leases.push_back(*lease);
        const BufferBarrierDesc ready{.buffer = frame.batchArguments.get(),
            .before = {PipelineStageBits::ComputeShader | PipelineStageBits::DrawIndirect,
                AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::IndirectRead},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}};
        if (auto r = commands.synchronize({.buffers = {&ready, 1}}); !r) { return r; }
    }
    if (auto r = first.registry->bind(commands, frame.leases); !r) { return r; }
    commands.hostWriteBarrier();
    phase.next("Record VSM batch build commands");
    auto& barriers = pool.barriers;
    const auto buffersReady = [&](std::initializer_list<size_t> indices, bool diagnostics, bool hzbJobs,
        PipelineStageBits stages = PipelineStageBits::ComputeShader,
        AccessBits access = AccessBits::ShaderRead | AccessBits::ShaderWrite, bool coarseQueue = false,
        SyncScope before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}) -> Result<> {
        barriers.clear();
        auto append = [&](Buffer* buffer) {
            barriers.push_back({.buffer = buffer, .before = before,
                .after = {stages, access}});
        };
        for (const auto& state : states) {
            for (auto index : indices) { append(state->resources->buffers[index].get()); }
            if (diagnostics) { append(state->resources->cacheDiagnostics.get()); }
            if (hzbJobs && state->resources->staticHZBJobs) { append(state->resources->staticHZBJobs.get()); }
            if (coarseQueue && state->resources->coarseRasterQueue) { append(state->resources->coarseRasterQueue.get()); }
        }
        return commands.synchronize({.buffers = barriers});
    };
    auto banksReady = [&]() -> Result<> {
        barriers.clear();
        for (const auto& bank : storage.hzbBanks) {
            barriers.push_back({.buffer = bank.get(), .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
        }
        return barriers.empty() ? Result<>{} : commands.synchronize({.buffers = barriers});
    };
    auto prepare = [&](const ShadowBatchBin& bin, uint32_t groupBase, uint32_t outputWord, bool mesh,
        uint32_t firstRow, uint32_t rowCount, bool collectBuildRows = false,
        std::vector<BufferBarrierDesc>* deferredBarriers = nullptr) -> Result<> {
        const VirtualShadowMapBatchPreparePush push{jobLease->shaderIndex(), bin.firstJob + firstRow, rowCount,
            argumentHandle, outputWord, groupBase, mesh ? 1u : bin.compactRows ? kVSMBatchCompactBuild : 0u,
            collectBuildRows};
        if (auto r = commands.bindExecution(pool.pipelines[3]->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatch(1); !r) { return r; }
        ++prepareDispatches;
        // Each bin writes a disjoint argument slice. Publish only that range;
        // later preparations never overwrite a draw already in the command stream.
        const uint32_t outputWords = mesh ? rowCount * 3u : 3u + (bin.compactRows ? rowCount : 0u);
        const BufferBarrierDesc ready{.buffer = frame.batchArguments.get(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = bin.compactRows ? SyncScope{PipelineStageBits::DrawIndirect | PipelineStageBits::ComputeShader,
                AccessBits::IndirectRead | AccessBits::ShaderRead} : SyncScope{PipelineStageBits::DrawIndirect, AccessBits::IndirectRead},
            .range = {uint64_t(outputWord) * 4u, uint64_t(outputWords) * 4u}};
        if (deferredBarriers) {
            deferredBarriers->push_back(ready);
            return {};
        }
        return commands.synchronize({.buffers = {&ready, 1}});
    };
    auto prepareStage = [&](const ShadowBatchStage& stage, bool collectBuildRows, bool skipCleanDirect) -> Result<> {
        if (skipCleanDirect) { return {}; }
        for (const auto& bin : stage.bins()) {
            if (!bin.indirect && !bin.compactRows) { continue; }
            uint32_t argument = bin.argumentWord;
            for (uint32_t row = 0; row < bin.jobs.size(); row += kDrawBatchSize) {
                const uint32_t rows = std::min(kDrawBatchSize, uint32_t(bin.jobs.size()) - row);
                for (uint32_t base = 0; base < bin.upperBound; base += kDrawBatchSize) {
                    if (auto r = prepare(bin, base, argument, false, row, rows, collectBuildRows, &barriers); !r) { return r; }
                    argument += 3u + (bin.compactRows ? rows : 0u);
                }
            }
        }
        return {};
    };
    auto dispatchStage = [&](const ShadowBatchStage& stage, bool skipCleanDirect) -> Result<> {
        for (const auto& bin : stage.bins()) {
            ++computeBins;
            uint32_t argument = bin.argumentWord;
            for (uint32_t row = 0; row < bin.jobs.size(); row += kDrawBatchSize) {
                const uint32_t rows = std::min(kDrawBatchSize, uint32_t(bin.jobs.size()) - row);
                for (uint32_t base = 0; base < bin.upperBound; base += kDrawBatchSize) {
                    auto push = first.push;
                    push.physicalPool = jobLease->shaderIndex(); push.poolFace = bin.firstJob + row; push.workBase = base;
                    if (skipCleanDirect) {
                        const bool last = bin.upperBound - base <= kDrawBatchSize;
                        const uint32_t quad = vsmSharedPoolDirectBuildArgumentQuad(frame.faceCount, storage.capacity, last);
                        auto args = frame.metadata->slice({uint64_t(quad) * 16u, 12u});
                        if (!args) { return std::unexpected(args.error()); }
                        if (auto r = commands.bindExecution(bin.execution, &push, sizeof(push)); !r) { return r; }
                        if (auto r = commands.dispatchIndirect(*args); !r) { return r; }
                    } else if (bin.indirect || bin.compactRows) {
                        if (bin.compactRows) {
                            push.rasterCoarse |= kVSMBatchCompactRows;
                            push.arguments = argumentHandle;
                            push.geometry = argument + 3u;
                        }
                        if (auto r = commands.bindExecution(bin.execution, &push, sizeof(push)); !r) { return r; }
                        auto args = frame.batchArguments->slice({uint64_t(argument) * 4u, 12});
                        if (!args) { return std::unexpected(args.error()); }
                        if (auto r = commands.dispatchIndirect(*args); !r) { return r; }
                        argument += 3u + (bin.compactRows ? rows : 0u);
                    } else {
                        if (auto r = commands.bindExecution(bin.execution, &push, sizeof(push)); !r) { return r; }
                        if (auto r = commands.dispatch(std::min(kDrawBatchSize, bin.upperBound - base), rows); !r) { return r; }
                    }
                    ++computeDispatches;
                }
            }
        }
        return {};
    };
    auto compute = [&](const ShadowBatchStage& stage) -> Result<> {
        const bool collectBuildRows = &stage == &initialBuild && settings.collectGPUWork;
        const bool skipCleanDirect = settings.skipCleanDirectBuild && &stage == &initialBuild;
        barriers.clear();
        if (auto r = prepareStage(stage, collectBuildRows, skipCleanDirect); !r) { return r; }
        if (!barriers.empty()) {
            if (auto r = commands.synchronize({.buffers = barriers}); !r) { return r; }
        }
        return dispatchStage(stage, skipCleanDirect);
    };
    auto buildRasterHZB = [&](const ShadowBatchStage& stage) -> Result<> {
        BufferBarrierDesc pyramid{.buffer = storage.rasterHZB.get(),
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}};
        if (auto r = commands.synchronize({.buffers = {&pyramid, 1}}); !r) { return r; }
        if (auto r = buffersReady({4}, true, false); !r) { return r; }
        if (auto r = compute(stage); !r) { return r; }
        pyramid.before = pyramid.after;
        pyramid.after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead};
        return commands.synchronize({.buffers = {&pyramid, 1}});
    };
    constexpr SyncScope computeWrite{PipelineStageBits::ComputeShader, AccessBits::ShaderWrite};
    if (first.streamCandidateJob.valid()) {
        std::vector<VirtualShadowMapStreamCandidateFaceGate> faceGates;
        faceGates.reserve(states.size());
        for (const auto& st : states) {
            if (!st->push.enabled || st->push.triangleCount == 0u) { continue; }
            const bool faceLayered = (st->push.cacheMode & 16u) != 0u;
            faceGates.push_back({
                .statisticsHandle = faceLayered ? UINT32_MAX : st->push.statistics,
                .pagesHandle = st->push.pages,
                .coarsePage = st->push.totalPages - 1u,
                .dirtyBitMask = faceLayered ? (2u | 8u) : 2u});
        }
        if (!faceGates.empty()) {
            if (auto r = recordVirtualShadowMapStreamCandidateJob(
                    commands, *first.registry, first.streamCandidateJob, faceGates, gpuProfiler); !r) {
                return r;
            }
            if (auto r = first.registry->bind(commands, frame.leases); !r) { return r; }
        }
    }
    auto gpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM build") : RenderGraphExecutionContext::ProfileScope{};
    if (!hierarchy.empty()) {
        auto scope = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM build page hierarchy") : RenderGraphExecutionContext::ProfileScope{};
        if (auto r = compute(hierarchy); !r) { return r; }
        if (auto r = buffersReady({9}, false, false, PipelineStageBits::ComputeShader,
                AccessBits::ShaderRead | AccessBits::ShaderWrite, false, computeWrite); !r) { return r; }
    }
    if (!hierarchyHistory.empty()) {
        auto scope = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM hierarchy history HZB") : RenderGraphExecutionContext::ProfileScope{};
        if (auto r = compute(prepareHierarchyHZB); !r) { return r; }
        if (auto r = buffersReady({3, 7}, true, false, PipelineStageBits::ComputeShader,
                AccessBits::ShaderRead | AccessBits::ShaderWrite, false, computeWrite); !r) { return r; }
        if (auto r = buildRasterHZB(hierarchyHistory); !r) { return r; }
    }
    auto buildGpu = gpuProfiler && settings.profileBuildSubstages ? gpuProfiler->profileScope(commands,
        hasInstance ? "VSM build instance cull" : hasCompact ? "VSM build compact" : "VSM build direct") : RenderGraphExecutionContext::ProfileScope{};
    const auto beforeInitialBuild = computeDispatches;
    if (auto r = compute(initialBuild); !r) { return r; }
    if (!hasCompact && !settings.compactShadowViews) {
        const auto dispatches = computeDispatches - beforeInitialBuild;
        total.work("directBuildDispatches", settings.skipCleanDirectBuild ? 0u : dispatches);
        total.work("gatedDirectBuildDispatches", settings.skipCleanDirectBuild ? dispatches : 0u);
    }
    if (hasCompact) {
        buildGpu.next("VSM build compact sync");
        if (auto r = buffersReady({9, 4, 7}, false, false, PipelineStageBits::ComputeShader,
                AccessBits::ShaderRead | AccessBits::ShaderWrite, false, computeWrite); !r) { return r; }
        buildGpu.next("VSM build indirect");
        // coarseWork reads only cacheDiagnostics (published before VSM build) and writes
        // coarseRasterQueue; batch its prepare/dispatch with indirectBuild so they overlap
        // without extra intermediate barriers.
        if (!coarseWork.empty()) {
            barriers.clear();
            if (auto r = prepareStage(indirectBuild, false, false); !r) { return r; }
            if (auto r = prepareStage(coarseWork, false, false); !r) { return r; }
            if (!barriers.empty()) {
                if (auto r = commands.synchronize({.buffers = barriers}); !r) { return r; }
            }
            if (auto r = dispatchStage(indirectBuild, false); !r) { return r; }
            if (auto r = dispatchStage(coarseWork, false); !r) { return r; }
        } else {
            if (auto r = compute(indirectBuild); !r) { return r; }
        }
    } else if (!coarseWork.empty()) {
        buildGpu.next("VSM build coarse work");
        if (auto r = compute(coarseWork); !r) { return r; }
    }
    buildGpu.next("VSM build finalize sync");
    if (auto r = buffersReady({3, 4}, false, true,
            !coarseWork.empty() ? (PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization) : PipelineStageBits::ComputeShader,
            AccessBits::ShaderRead | AccessBits::ShaderWrite, !coarseWork.empty(), computeWrite); !r) { return r; }
    buildGpu.next("VSM build finalize");
    if (auto r = compute(finalize); !r) { return r; }
    const bool anyVsmVoxels = std::ranges::any_of(states, [](const auto& s) {
        return s->push.enabled && (s->useVoxelSwRaster || s->voxelRasterizer) && s->voxelCasters.valid();
    });
    const bool overlapRasterPrepare = !layered && !hybrid && !anyVsmVoxels && classify[0].empty() && historyHZB[0].empty() && !rasterFeedback;
    if (auto r = buffersReady(overlapRasterPrepare ? std::initializer_list<size_t>{1, 7} : std::initializer_list<size_t>{1},
            false, true, PipelineStageBits::ComputeShader,
            AccessBits::ShaderRead | AccessBits::ShaderWrite, false, computeWrite); !r) { return r; }
    {
        auto scope = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM propagate mappings") : RenderGraphExecutionContext::ProfileScope{};
        if (auto r = compute(propagate); !r) { return r; }
        barriers.clear();
        if (overlapRasterPrepare) {
            // Mesh draw arguments were finalized before propagate; prepare them in
            // parallel with propagate and publish everything in one barrier before rendering.
            for (const auto& bin : raster[0].bins()) {
                if (auto r = prepare(bin, 0, bin.argumentWord, true, 0, uint32_t(bin.jobs.size()), false, &barriers); !r) { return r; }
            }
        }
    }
    buildGpu.next("VSM build finalize publish");
    for (const auto& state : states) {
        for (size_t index : {3u, 1u, 9u, 4u, 7u}) {
            barriers.push_back({.buffer = state->resources->buffers[index].get(), .before = computeWrite,
                .after = {PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader | PipelineStageBits::ComputeShader,
                    AccessBits::ShaderRead | AccessBits::ShaderWrite}});
        }
        barriers.push_back({.buffer = state->resources->cacheDiagnostics.get(), .before = computeWrite,
            .after = {PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader | PipelineStageBits::ComputeShader,
                AccessBits::ShaderRead | AccessBits::ShaderWrite}});
        if (state->resources->staticHZBJobs) {
            barriers.push_back({.buffer = state->resources->staticHZBJobs.get(), .before = computeWrite,
                .after = {PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader | PipelineStageBits::ComputeShader,
                    AccessBits::ShaderRead | AccessBits::ShaderWrite}});
        }
    }
    barriers.push_back({.buffer = frame.metadata.get(), .before = computeWrite,
        .after = {PipelineStageBits::PreRasterization | PipelineStageBits::ComputeShader | PipelineStageBits::DrawIndirect,
            AccessBits::ShaderRead | AccessBits::IndirectRead}});
    if (!overlapRasterPrepare) {
        if (auto r = commands.synchronize({.buffers = barriers}); !r) { return r; }
    }
    buildGpu.end(); gpu.end();
    phase.next("Record VSM batch raster commands");
    const uint32_t clearBatches = vsmSharedPoolClearBatches(storage.capacity);
    const uint32_t faceCount = frame.faceCount;
    // The clear list spans all faces; the software depth buffer belongs to the pool.
    const auto& clearState = hybrid ? *hybrid : first;
    gpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM raster") : RenderGraphExecutionContext::ProfileScope{};
    if (rasterFeedback) {
        if (auto r = rasterFeedback->timestamp(commands); !r) { return r; }
    }
    for (uint32_t layer = 0; layer < (layered ? 2u : 1u); ++layer) {
        const bool staticPass = layered && layer == 0;
        auto layerGpu = gpuProfiler && layered ? gpuProfiler->profileScope(commands,
            staticPass ? "VSM static raster" : "VSM dynamic raster and restore") : RenderGraphExecutionContext::ProfileScope{};
        auto rasterGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM raster prepare") : RenderGraphExecutionContext::ProfileScope{};
        if (!historyHZB[layer].empty()) {
            rasterGpu.next("VSM history page HZB");
            if (auto r = buildRasterHZB(historyHZB[layer]); !r) { return r; }
        }
        BufferBarrierDesc scratch{.buffer = storage.hybridDepth.get(),
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}};
        if (hybrid) {
            rasterGpu.next("VSM cluster software raster");
            if (auto r = commands.synchronize({.buffers = {&scratch, 1}}); !r) { return r; }
            auto clearPush = hybrid->push;
            clearPush.rasterCoarse = staticPass ? 2u : 0u;
            for (uint32_t batch = 0; batch < clearBatches; ++batch) {
                clearPush.workBase = batch * kDrawBatchSize;
                if (auto r = commands.bindExecution(hybrid->programs->hybridClear->execution(), &clearPush, sizeof(clearPush)); !r) { return r; }
                const uint64_t argOffset = uint64_t(vsmSharedPoolClearArgumentQuad(faceCount, storage.capacity, staticPass ? 1u : 0u, batch)) * 16u;
                auto args = frame.metadata->slice({argOffset, 12u});
                if (!args) { return std::unexpected(args.error()); }
                if (auto r = commands.dispatchIndirect(*args); !r) { return r; }
                ++computeDispatches;
            }
            scratch.before = scratch.after;
            scratch.after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite};
            if (auto r = commands.synchronize({.buffers = {&scratch, 1}}); !r) { return r; }
        }
        if (!classify[layer].empty()) {
            if (!hybrid) { rasterGpu.next("VSM main cluster HZB cull"); }
            if (auto r = buffersReady({3, 4, 7}, true, false); !r) { return r; }
            if (auto r = compute(classify[layer]); !r) { return r; }
            if (hybrid) {
                scratch.before = scratch.after;
                scratch.after = {PipelineStageBits::FragmentShader, AccessBits::ShaderRead};
                if (auto r = commands.synchronize({.buffers = {&scratch, 1}}); !r) { return r; }
            }
            if (auto r = buffersReady({3, 4, 7}, true, false,
                PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader,
                AccessBits::ShaderRead | AccessBits::ShaderWrite); !r) { return r; }
            rasterGpu.next("VSM raster prepare");
        }
        std::vector<StreamVoxelVSMInputs> layerVoxelInputs(states.size());
        std::vector<uint8_t> layerVoxelActive(states.size(), 0u);
        if (anyVsmVoxels) {
            bool ranAnyVoxelBuild = false;
            const bool anySwVoxels = std::ranges::any_of(states, [](const auto& s) {
                return s->push.enabled && s->useVoxelSwRaster && s->voxelCasters.valid();
            });
            rasterGpu.next(anySwVoxels ? "VSM SW Nanite Voxel DDA" : "VSM build Nanite Voxel quads");
            for (size_t stateIdx = 0u; stateIdx < states.size(); ++stateIdx) {
                auto& st = *states[stateIdx];
                if (!st.push.enabled || !st.voxelCasters.valid() || (!st.useVoxelSwRaster && !st.voxelRasterizer)) { continue; }
                const uint32_t paddedAxis = std::bit_ceil(std::max(1u, st.push.virtualPagesPerAxis));
                const uint32_t voxPageHierarchyLevelWords = 4u + (paddedAxis * paddedAxis - 1u) / 3u;
                const uint32_t voxPageHierarchyOffset = st.push.physicalPageCount * 2u + st.push.totalPages +
                    (st.push.totalPages + 255u) / 256u + (st.push.totalPages + 31u) / 32u +
                    (st.programs->receiverMask ? st.push.totalPages * 2u : 0u);
                if (st.useVoxelSwRaster) {
                    std::string voxSwLog;
                    if (auto r = recordVSMVoxelSwBuildAndRaster(
                            commands, *st.registry, st.voxelSwLeases, st.programs->voxelSw,
                            st.voxelCasters,
                            st.resources->buffers[5].get(),
                            st.resources->buffers[1].get(),
                            !staticPass ? st.resources->buffers[4].get() : nullptr,
                            (st.programs->dirtyPageHierarchy && !staticPass) ? st.resources->buffers[9].get() : nullptr,
                            *st.resources->swVoxelDepth,
                            *st.resources->swVoxelBin1x1,
                            *st.resources->swVoxelBinMulti,
                            *st.resources->swVoxelViewBases,
                            *st.resources->swVoxelTouchedPages,
                            *st.resources->swVoxelIndirect,
                            voxPageHierarchyOffset, voxPageHierarchyLevelWords,
                            st.push.clipmapCount, st.push.virtualPagesPerAxis,
                            st.push.physicalPagesX, st.push.physicalPagesY, st.push.physicalPageCount,
                            st.push.pageSize, st.push.totalPages, staticPass ? 8u : 2u, true,
                            st.voxelSwLastPush, computeDispatches, voxSwLog); !r) {
                        spdlog::error("[VirtualShadowMaps] Batched VSM SW Voxel build/DDA failed: {}", voxSwLog);
                        return r;
                    }
                    layerVoxelActive[stateIdx] = 2u;
                    ranAnyVoxelBuild = true;
                } else {
                    layerVoxelInputs[stateIdx] = StreamVoxelVSMInputs{
                        .voxels = st.voxelCasters,
                        .projections = st.resources->buffers[5].get(),
                        .pages = st.resources->buffers[1].get(),
                        .statistics = !staticPass ? st.resources->buffers[4].get() : nullptr,
                        .owners = (st.programs->dirtyPageHierarchy && !staticPass) ? st.resources->buffers[9].get() : nullptr,
                        .pageHierarchyOffset = voxPageHierarchyOffset,
                        .pageHierarchyLevelWords = voxPageHierarchyLevelWords,
                        .clipmapCount = st.push.clipmapCount,
                        .virtualPagesPerAxis = st.push.virtualPagesPerAxis,
                        .physicalPagesX = st.push.physicalPagesX,
                        .physicalPagesY = st.push.physicalPagesY,
                        .physicalPageCount = st.push.physicalPageCount,
                        .pageSize = st.push.pageSize,
                        .totalPages = st.push.totalPages,
                        .dirtyBitMask = staticPass ? 8u : 2u,
                        .sharedPhysicalPool = true,
                    };
                    std::string voxBuildLog;
                    if (auto r = st.voxelRasterizer->recordBuildWork(commands, layerVoxelInputs[stateIdx], voxBuildLog); !r) {
                        spdlog::error("[VirtualShadowMaps] Batched VSM Voxel build work failed: {}", voxBuildLog);
                        return r;
                    }
                    layerVoxelActive[stateIdx] = 1u;
                    ranAnyVoxelBuild = true;
                    ++computeDispatches;
                }
            }
            if (ranAnyVoxelBuild) {
                if (auto r = first.registry->bind(commands, frame.leases); !r) { return r; }
            }
            rasterGpu.next("VSM raster prepare");
        }
        const auto draw = [&](const ShadowBatchStage& stage, bool mainPass) -> Result<> {
            const bool prePrepared = overlapRasterPrepare && mainPass && layer == 0u;
            if (!prePrepared) {
                barriers.clear();
                for (const auto& bin : stage.bins()) {
                    if (auto r = prepare(bin, 0, bin.argumentWord, true, 0, uint32_t(bin.jobs.size()), false, &barriers); !r) { return r; }
                }
            }
            auto& atlas = staticPass ? *storage.staticAtlas : *storage.atlas;
            const TextureBarrierDesc begin{.texture = atlas.texture.get(), .oldLayout = TextureLayout::ShaderRead,
                .newLayout = TextureLayout::DepthStencilAttachment,
                .before = {PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader, AccessBits::ShaderRead},
                .after = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilRead | AccessBits::DepthStencilWrite},
                .range = {0, 1, 0, storage.layers}};
            if (auto r = commands.synchronize({.textures = {&begin, 1}, .buffers = barriers}); !r) { return r; }
            const Rect area{.width = storage.pagesX * storage.pageSize, .height = storage.pagesY * storage.pageSize};
            const RenderingAttachmentDesc attachment{.view = atlas.view.get(), .layout = TextureLayout::DepthStencilAttachment,
                .loadOp = LoadOp::Load, .storeOp = StoreOp::Store};
            if (auto r = commands.beginRendering({.renderArea = area, .depthStencilAttachment = &attachment, .layerCount = storage.layers}); !r) { return r; }
            ++renderingPasses;
            if (auto r = commands.setViewport({.width = float(area.width), .height = float(area.height), .maxDepth = 1}); !r) { return r; }
            commands.setScissor(area);
            auto common = clearState.push;
            if (mainPass) {
                rasterGpu.next("VSM raster clear and restore");
                common.rasterCoarse = staticPass ? 2u : 0u;
                for (uint32_t batch = 0; batch < clearBatches; ++batch) {
                    common.workBase = batch * kDrawBatchSize;
                    if (auto r = commands.bindExecution(clearState.programs->clear->execution(), &common, sizeof(common)); !r) { return r; }
                    const uint64_t argOffset = uint64_t(vsmSharedPoolClearArgumentQuad(faceCount, storage.capacity, staticPass ? 1u : 0u, batch)) * 16u;
                    auto args = frame.metadata->slice({argOffset, 12u});
                    if (!args) { return std::unexpected(args.error()); }
                    if (auto r = commands.drawMeshTasksIndirect(*args); !r) { return r; }
                    ++meshDraws;
                }
            }
            rasterGpu.next(mainPass ? "VSM raster coarse and fine batches" : "VSM post raster fine batches");
            common.physicalPool = jobLease->shaderIndex();
            for (const auto& bin : stage.bins()) {
                ++rasterBins;
                // Scalar coarse and fine jobs can share a PSO bin. The packed
                // coarse and cluster/page fine pipelines each have their own.
                const auto& face = bin.jobs.front().push;
                const bool coarse = (face.rasterCoarse & 1u) != 0u;
                auto* drawProfiler = coarse ? coarseRasterProfiler : fineRasterProfiler;
                if (drawProfiler) {
                    const auto& state = *states[face.poolFace];
                    if (!(coarse ? bool(state.resources->coarseRasterQueue) : state.programs->clusterPageRaster)) { drawProfiler = nullptr; }
                }
                const uint32_t limit = pool.device->capabilities().maxDrawIndirectCount;
                for (uint32_t start = 0; start < bin.jobs.size();) {
                    const uint32_t count = std::min(limit, uint32_t(bin.jobs.size()) - start);
                    common.poolFace = bin.firstJob + start;
                    if (auto r = commands.bindExecution(bin.execution, &common, sizeof(common)); !r) { return r; }
                    auto args = frame.batchArguments->slice({uint64_t(bin.argumentWord + start * 3u) * 4u, uint64_t(count) * 12u});
                    if (!args) { return std::unexpected(args.error()); }
                    auto drawGpu = drawProfiler ? drawProfiler->profileScope(commands,
                        coarse ? "VSM packed coarse raster draw" : "VSM packed fine raster draw") :
                        RenderGraphExecutionContext::ProfileScope{};
                    if (auto r = commands.drawMeshTasksIndirect(*args, count); !r) { return r; }
                    ++meshDraws; start += count;
                }
            }
            if (mainPass && anyVsmVoxels) {
                bool drewAnyVoxels = false;
                const bool anySwMerge = std::ranges::any_of(layerVoxelActive, [](uint8_t v) { return v == 2u; });
                rasterGpu.next(anySwMerge ? "VSM merge SW Nanite Voxels" : "VSM raster Nanite Voxels");
                for (size_t stateIdx = 0u; stateIdx < states.size(); ++stateIdx) {
                    if (layerVoxelActive[stateIdx] == 0u) { continue; }
                    if (layerVoxelActive[stateIdx] == 2u) {
                        const auto& st = *states[stateIdx];
                        std::string voxMergeLog;
                        if (auto r = recordVSMVoxelSwMerge(
                                commands, *st.registry, st.voxelSwLeases, *st.programs->voxelSw,
                                st.voxelSwLastPush, *st.resources->swVoxelIndirect, meshDraws, voxMergeLog); !r) {
                            spdlog::error("[VirtualShadowMaps] Batched VSM SW Voxel merge failed: {}", voxMergeLog);
                            return r;
                        }
                        drewAnyVoxels = true;
                    } else {
                        std::string voxDrawLog;
                        if (auto r = states[stateIdx]->voxelRasterizer->recordDraw(commands, layerVoxelInputs[stateIdx], voxDrawLog); !r) {
                            spdlog::error("[VirtualShadowMaps] Batched VSM Voxel draw failed: {}", voxDrawLog);
                            return r;
                        }
                        drewAnyVoxels = true;
                        ++meshDraws;
                    }
                }
                if (drewAnyVoxels) {
                    if (auto r = first.registry->bind(commands, frame.leases); !r) { return r; }
                }
            }
            commands.endRendering();
            rasterGpu.next("VSM raster publish");
            const TextureBarrierDesc ready{.texture = atlas.texture.get(), .oldLayout = TextureLayout::DepthStencilAttachment,
                .newLayout = TextureLayout::ShaderRead, .before = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilWrite},
                .after = {PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader, AccessBits::ShaderRead},
                .range = {0, 1, 0, storage.layers}};
            return commands.synchronize({.textures = {&ready, 1}});
        };
        if (auto r = draw(raster[layer], true); !r) { return r; }
        if (!retest[layer].empty()) {
            rasterGpu.next("VSM current page HZB");
            if (auto r = buildRasterHZB(currentHZB[layer]); !r) { return r; }
            rasterGpu.next("VSM post cluster HZB retest");
            if (auto r = buffersReady({3, 4, 7}, true, false); !r) { return r; }
            if (auto r = compute(retest[layer]); !r) { return r; }
            if (auto r = buffersReady({3, 4, 7}, true, false,
                PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader,
                AccessBits::ShaderRead | AccessBits::ShaderWrite); !r) { return r; }
            if (auto r = draw(postRaster[layer], false); !r) { return r; }
        }
        if (!retestHierarchy.empty()) {
            rasterGpu.next("VSM hierarchy post retest");
            barriers.clear();
            for (const auto& state : states) {
                if (const auto& queue = state->resources->hierarchyHZBQueue) {
                    barriers.push_back({.buffer = queue.get(),
                        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}});
                }
            }
            if (auto r = commands.synchronize({.buffers = barriers}); !r) { return r; }
            if (auto r = buffersReady({3, 4, 7, 9}, true, false); !r) { return r; }
            if (auto r = compute(resetHierarchyPost); !r) { return r; }
            if (auto r = buffersReady({7, 9}, true, false); !r) { return r; }
            if (auto r = compute(retestHierarchy); !r) { return r; }
            if (auto r = buffersReady({4, 7, 9}, true, false); !r) { return r; }
            rasterGpu.next("VSM hierarchy post build");
            if (auto r = compute(buildHierarchyPost); !r) { return r; }
            if (auto r = buffersReady({3, 4, 7}, false, false); !r) { return r; }
            if (auto r = compute(finalizeHierarchyPost); !r) { return r; }
            if (auto r = buffersReady({1, 3, 7}, true, false,
                PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader,
                AccessBits::ShaderRead | AccessBits::ShaderWrite); !r) { return r; }
            if (auto r = draw(drawHierarchyPost, false); !r) { return r; }
            rasterGpu.next("VSM hierarchy post propagate mappings");
            if (auto r = compute(propagateHierarchyPost); !r) { return r; }
            if (auto r = buffersReady({1}, false, false, PipelineStageBits::ComputeShader | PipelineStageBits::Transfer,
                AccessBits::ShaderRead | AccessBits::TransferRead); !r) { return r; }
        }
        rasterGpu.end(); layerGpu.end();
        if (staticPass) {
            if (auto r = buffersReady({4}, true, true); !r) { return r; }
            if (auto r = banksReady(); !r) { return r; }
            {
                auto scope = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM static page HZB") : RenderGraphExecutionContext::ProfileScope{};
                if (auto r = compute(hzb); !r) { return r; }
            }
            if (auto r = banksReady(); !r) { return r; }
            if (auto r = buffersReady({4}, true, false); !r) { return r; }
            barriers.clear();
            for (const auto& state : states) {
                if (state->batch.visibilityBatches) {
                    barriers.push_back({.buffer = state->resources->clusterVisibility.get(),
                        .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}});
                }
            }
            if (!barriers.empty()) {
                if (auto r = commands.synchronize({.buffers = barriers}); !r) { return r; }
                auto scope = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM dynamic cluster HZB cull") : RenderGraphExecutionContext::ProfileScope{};
                if (auto r = compute(dynamicCull); !r) { return r; }
                for (auto& mask : barriers) {
                    mask.before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite};
                    mask.after = {PipelineStageBits::PreRasterization | PipelineStageBits::ComputeShader, AccessBits::ShaderRead};
                }
                if (auto r = commands.synchronize({.buffers = barriers}); !r) { return r; }
            }
            if (auto r = buffersReady({4}, true, false,
                PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader,
                AccessBits::ShaderRead | AccessBits::ShaderWrite); !r) { return r; }
        }
    }
    if (rasterFeedback) {
        if (auto r = rasterFeedback->timestamp(commands); !r) { return r; }
    }
    {
        auto scope = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM raster diagnostics publish") : RenderGraphExecutionContext::ProfileScope{};
        if (auto r = buffersReady({4}, true, false, PipelineStageBits::ComputeShader | PipelineStageBits::Transfer,
            AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::TransferRead); !r) { return r; }
    }
    total.work("faces", states.size()); total.work("computeDispatches", computeDispatches);
    total.work("prepareDispatches", prepareDispatches); total.work("meshDraws", meshDraws);
    total.work("renderingPasses", renderingPasses); total.work("computeBins", computeBins); total.work("rasterBins", rasterBins);
    return {};
}

Result<> VirtualShadowMapPhysicalPool::publishAllocations(CommandBuffer& commands, Buffer& lights,
    Buffer& budgetDiagnostics, std::span<const uint32_t> publicationFaces, std::string& log)
{
    if (!impl_ || !impl_->pending || publicationFaces.size() != impl_->pending->faceCount) {
        log += "VSM allocation publication must match the recorded shared faces.\n";
        return makeError(Error::InvalidArgument);
    }
    auto frame = impl_->pending;
    auto registryResult = ResourceRegistry::forDevice(*impl_->device);
    if (!registryResult) { return std::unexpected(registryResult.error()); }
    auto registry = *registryResult;
    const uint64_t bytes = publicationFaces.size_bytes();
    if (!frame->publicationFaces || frame->publicationFaces->desc().size < bytes) {
        auto buffer = impl_->device->createBuffer({.size = bytes, .structureStride = 4,
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload});
        if (!buffer) { return std::unexpected(buffer.error()); }
        frame->publicationFaces = std::move(*buffer);
    }
    auto* mapped = frame->publicationFaces->map();
    if (!mapped) { return makeError(Error::Failure); }
    std::memcpy(mapped, publicationFaces.data(), bytes);
    frame->publicationFaces->flush(); frame->publicationFaces->unmap();
    VirtualShadowMapPhysicalPoolPublishPush push{};
    push.faceCount = frame->faceCount; push.frameIndex = frame->frameIndex;
    Buffer* buffers[]{frame->jobs.get(), frame->metadata.get(), frame->publicationFaces.get(), &lights, &budgetDiagnostics};
    uint32_t* handles[]{&push.jobs, &push.metadata, &push.publicationFaces, &push.lights, &push.budgetDiagnostics};
    std::vector<ResourceLease> leases;
    for (size_t index = 0; index < std::size(buffers); ++index) {
        auto lease = registry->storageBuffer(*buffers[index]);
        if (!lease) { return std::unexpected(lease.error()); }
        *handles[index] = lease->shaderIndex(); leases.push_back(*lease);
    }
    if (auto r = commands.retainResource(frame); !r) { return r; }
    if (auto r = registry->bind(commands, leases); !r) { return r; }
    commands.hostWriteBarrier();
    const BufferBarrierDesc before[]{
        {.buffer = frame->metadata.get(), .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}},
        {.buffer = &lights, .before = {PipelineStageBits::Transfer | PipelineStageBits::ComputeShader, AccessBits::TransferWrite | AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}},
        {.buffer = &budgetDiagnostics, .before = {PipelineStageBits::Transfer | PipelineStageBits::ComputeShader, AccessBits::TransferWrite | AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}}};
    if (auto r = commands.synchronize({.buffers = before}); !r) { return r; }
    if (auto r = commands.bindExecution(impl_->pipelines[2]->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1); !r) { return r; }
    const BufferBarrierDesc after[]{
        {.buffer = &lights, .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader | PipelineStageBits::Transfer,
                AccessBits::ShaderRead | AccessBits::TransferRead}},
        {.buffer = &budgetDiagnostics, .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader | PipelineStageBits::Transfer,
                AccessBits::ShaderRead | AccessBits::TransferRead}}};
    return commands.synchronize({.buffers = after});
}

VirtualShadowMapMemoryUsage VirtualShadowMapPhysicalPool::memoryUsage() const
{
    VirtualShadowMapMemoryUsage usage;
    if (!impl_) { return usage; }
    std::unordered_set<const Texture*> textures;
    std::unordered_set<const Buffer*> buffers;
    auto addBuffer = [&](const std::shared_ptr<Buffer>& buffer) {
        if (buffer && buffers.insert(buffer.get()).second) { usage.bufferBytes += buffer->desc().size; }
    };
    for (const auto& frame : impl_->frames) {
        if (frame->storage) {
            const auto& storage = *frame->storage;
            for (const auto& atlas : {storage.atlas, storage.staticAtlas}) {
                if (!atlas || !textures.insert(atlas->texture.get()).second) { continue; }
                const auto& desc = atlas->texture->desc();
                const uint64_t bytes = uint64_t(desc.width) * desc.height * desc.layerCount * 4;
                usage.atlasBytes += bytes;
                if (atlas == storage.staticAtlas) { usage.staticAtlasBytes += bytes; }
                usage.allocatedAtlasPages += uint64_t(desc.width / storage.pageSize) * (desc.height / storage.pageSize) * desc.layerCount;
            }
            for (const auto& bank : storage.hzbBanks) { addBuffer(bank); }
            addBuffer(storage.hzbTable);
            addBuffer(storage.hybridDepth);
            addBuffer(storage.rasterHZB);
            addBuffer(storage.swVoxelDepth);
            addBuffer(storage.swVoxelBin1x1);
            addBuffer(storage.swVoxelBinMulti);
            addBuffer(storage.swVoxelViewBases);
            addBuffer(storage.metadata);
            addBuffer(storage.batchArguments);
            for (const auto& history : storage.historySlots) { addBuffer(history); }
        }
        addBuffer(frame->metadata); addBuffer(frame->history); addBuffer(frame->jobs); addBuffer(frame->publicationFaces);
        addBuffer(frame->batchJobs); addBuffer(frame->batchArguments); addBuffer(frame->markGrid);
    }
    return usage;
}


} // namespace metallic::render
