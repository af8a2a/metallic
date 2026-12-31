#include "Runtime/Render/Shadow/VirtualShadowMapsInternal.h"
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

VirtualShadowMapWorldFace VirtualShadowMaps::publishWorldFace(RenderFrameContext& frame) const
{
    const auto& push = state_->push;
    if (!push.enabled) { return {}; }
    frame.retain(state_);
    const uint64_t snapshotToken = state_->next ? state_->next->worldSnapshotToken : 0;
    const uint64_t previousSnapshotToken = state_->previousWorldSnapshotToken;
    return {push.atlas, push.pages, push.projections, push.statistics, push.physicalPagesX,
        push.clipmapCount, push.pageSize, state_->resources->physicalPoolStorage ? push.physicalPagesY : 0u,
        state_->programs->receiverMask ? push.totalPages * 32u : 0u, push.sampleReserved,
        uint32_t(snapshotToken), uint32_t(snapshotToken >> 32u),
        uint32_t(previousSnapshotToken), uint32_t(previousSnapshotToken >> 32u)};
}

Result<> VirtualShadowMaps::preparePointFaces(CommandBuffer& commands,
    std::span<const VirtualShadowMapResult> pointFaces, std::string& log)
{
    auto& state = *state_;
    auto& push = state.push;
    if (!pointFaces.empty()) {
        if (pointFaces.size() != 6) {
            log += "Point VSM projection requires all six ordered faces.\n";
            return makeError(Error::InvalidArgument);
        }
        std::array<ShadowFace, 6> faces{};
        std::vector<BufferBarrierDesc> ready;
        for (size_t index = 0; index < faces.size(); ++index) {
            const auto& result = pointFaces[index];
            if (auto r = commands.retainResource(result.resourceOwner); !r) { return r; }
            auto atlas = state.registry->sampledImage(*result.atlasView);
            auto pages = state.registry->storageBuffer(*result.pageTable);
            auto projections = state.registry->storageBuffer(*result.projections);
            auto statistics = state.registry->storageBuffer(*result.statistics);
            if (!atlas) { return std::unexpected(atlas.error()); }
            if (!pages) { return std::unexpected(pages.error()); }
            if (!projections) { return std::unexpected(projections.error()); }
            if (!statistics) { return std::unexpected(statistics.error()); }
            state.leases.insert(state.leases.end(), {*atlas, *pages, *projections, *statistics});
            faces[index] = {atlas->shaderIndex(), pages->shaderIndex(), projections->shaderIndex(), statistics->shaderIndex(),
                result.physicalPagesX, result.clipmapCount, result.pageSize, 0};
            ready.push_back({.buffer = result.statistics,
                .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
        }
        if (auto r = commands.synchronize({.buffers = ready}); !r) { return r; }
        auto* frame = RenderFrameContext::from(commands);
        auto table = state.pool->buffer(10, {.size = sizeof(faces), .structureStride = sizeof(ShadowFace),
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload},
            commands, frame && frame->recording() ? frame->completion() : GPUCompletionPoint{},
            VirtualShadowMaps::ResourcePool::ReuseMode::HostComplete);
        if (!table) { return std::unexpected(table.error()); }
        state.resources->pointFaces = std::move(*table);
        void* mapped = state.resources->pointFaces->map();
        if (!mapped) { return makeError(Error::Failure); }
        std::memcpy(mapped, faces.data(), sizeof(faces));
        state.resources->pointFaces->flush(); state.resources->pointFaces->unmap();
        auto lease = state.registry->storageBuffer(*state.resources->pointFaces);
        if (!lease) { return std::unexpected(lease.error()); }
        push.pointFaces = lease->shaderIndex(); state.leases.push_back(*lease);
        commands.hostWriteBarrier();
    }
    return {};
}

Result<> VirtualShadowMaps::project(CommandBuffer& commands,
    std::span<const VirtualShadowMapResult> pointFaces, std::string& log, CPUProfileRecorder* profiler,
    RenderGraphExecutionContext* gpuProfiler)
{
    CPUProfileScope total(profiler, "VSM face project");
    total.work("pointFaces", pointFaces.size());
    if (!state_ || !state_->projectionPending) {
        log += "VSM project requires a recorded, unresolved face.\n";
        return makeError(Error::InvalidArgument);
    }
    auto& state = *state_;
    auto& push = state.push;
    total.work("lightType", push.lightType);
    total.work("face", push.projectionFace);
    total.work("triangles", push.triangleCount);
    total.work("totalPages", push.totalPages);
    if (push.lightType == uint32_t(VirtualShadowMapLightType::PointFace) &&
        push.filterMode != uint32_t(VirtualShadowMapFilter::Hard) && pointFaces.size() != 6) {
        log += "Filtered point VSM projection requires all six ordered faces.\n";
        return makeError(Error::InvalidArgument);
    }
    CPUProfileScope phase(profiler, "Prepare VSM point face table");
    const auto poolBefore = state.pool->stats;
    if (auto r = preparePointFaces(commands, pointFaces, log); !r) { return r; }
    phase.work("bufferCreates", state.pool->stats.bufferCreates - poolBefore.bufferCreates);
    phase.work("bufferReuses", state.pool->stats.bufferReuses - poolBefore.bufferReuses);
    phase.work("bufferEvictions", state.pool->stats.bufferEvictions - poolBefore.bufferEvictions);
    phase.end();
    total.work("pointTables", pointFaces.empty() ? 0u : 1u);
    total.work("leases", state.leases.size());
    return projectPrepared(commands, profiler, gpuProfiler);
}

Result<> VirtualShadowMaps::projectPrepared(CommandBuffer& commands, CPUProfileRecorder* profiler,
    RenderGraphExecutionContext* gpuProfiler)
{
    auto& state = *state_;
    auto& push = state.push;
    if (auto r = commands.retainResource(state_); !r) { return r; }
    CPUProfileScope phase(profiler, "Bind VSM projection resources");
    if (auto r = state.registry->bind(commands, state.leases); !r) { return r; }
    phase.next("Record VSM projection barriers and dispatch");
    auto gpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM projection") : RenderGraphExecutionContext::ProfileScope{};
    auto projectionGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM projection prepare") : RenderGraphExecutionContext::ProfileScope{};
    if (state.externalOutput) {
        // Point faces share one layer. Canonical ownership makes their writes
        // disjoint, while the explicit dependency also satisfies whole-view
        // synchronization validation and orders any prior initialization.
        std::vector<TextureBarrierDesc> sharedReady;
        for (size_t index = 0; index < state.outputTextures.size(); ++index) {
            if (!state.outputTextures[index]) { continue; }
            sharedReady.push_back({.texture = state.outputTextures[index], .oldLayout = TextureLayout::General, .newLayout = TextureLayout::General,
                .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}, .range = state.resources->views[index + 1]->desc().range});
        }
        if (auto r = commands.synchronize({.textures = sharedReady}); !r) { return r; }
    }
    const TextureBarrierDesc outputBegin[]{
        {.texture = state.resources->textures[1].get(), .oldLayout = TextureLayout::Undefined, .newLayout = TextureLayout::General,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}},
        {.texture = state.resources->textures[2].get(), .oldLayout = TextureLayout::Undefined, .newLayout = TextureLayout::General,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}}};
    if (!state.externalOutput) {
        if (auto r = commands.synchronize({.textures = outputBegin}); !r) { return r; }
    }
    projectionGpu.next("VSM projection dispatch");
    commands.beginDebugLabel({.name = "VSM: receiver projection"});
    if (auto r = commands.bindExecution(state.programs->compute[5]->execution(), &push, sizeof(push)); !r) { return r; }
    const auto& desc = state.outputTextures[0]->desc();
    if (auto r = commands.dispatch((desc.width + 7) / 8, (desc.height + 7) / 8); !r) { return r; }
    commands.endDebugLabel();
    projectionGpu.next("VSM projection publish");
    const TextureBarrierDesc outputEnd[]{
        {.texture = state.resources->textures[1].get(), .oldLayout = TextureLayout::General, .newLayout = TextureLayout::ShaderRead,
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead}},
        {.texture = state.resources->textures[2].get(), .oldLayout = TextureLayout::General, .newLayout = TextureLayout::ShaderRead,
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead}}};
    const BufferBarrierDesc statisticsReady{.buffer = state.resources->buffers[4].get(),
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead}};
    if (auto r = commands.synchronize({.textures = state.externalOutput ? std::span<const TextureBarrierDesc>{} : std::span<const TextureBarrierDesc>{outputEnd},
        .buffers = {&statisticsReady, 1}}); !r) { return r; }
    state.projectionPending = false;
    return {};
}

Result<> VirtualShadowMaps::projectShared(CommandBuffer& commands,
    std::span<const VirtualShadowMapProjectionGroup> groups, std::string& log,
    CPUProfileRecorder* profiler, RenderGraphExecutionContext* gpuProfiler,
    const VirtualShadowMapProjectionGridResources* grid)
{
    CPUProfileScope total(profiler, "VSM shared projection");
    uint32_t faceCount = 0;
    for (const auto& group : groups) {
        assert(group.faceCount == 1 || group.faceCount == 6);
        faceCount += group.faceCount;
        for (uint32_t face = 0; face < group.faceCount; ++face) {
            const auto& state = group.faces[face]->state_;
            if (!state || !state->projectionPending) {
                log += "VSM shared projection requires recorded, unresolved faces.\n";
                return makeError(Error::InvalidArgument);
            }
        }
    }
    total.work("faces", faceCount);
    total.work("lights", groups.size());
    if (faceCount <= 1) {
        total.work("pointTables", 0);
        total.work("onePass", 0);
        total.work("dispatches", faceCount);
        return faceCount == 0 ? Result<>{} : groups.front().faces[0]->project(commands, {}, log, profiler, gpuProfiler);
    }

    // Grouped projection statistics retain the original per-face kernel: the
    // combined one-pass permutation does not preserve receiver ownership.
    const auto& programs = *groups.front().faces[0]->state_->programs;
    const bool onePass = !programs.optimizeProjectionStatistics &&
        programs.device->capabilities().computeSubgroupBallotArithmetic;
    total.work("onePass", onePass);
    total.work("dispatches", onePass ? 1u : faceCount);
    uint32_t pointTables = 0;
    for (const auto& group : groups) {
        if (group.filteredPoint) {
            CPUProfileScope phase(profiler, "Prepare VSM shared point table");
            auto& owner = *group.faces[0];
            const auto poolBefore = owner.state_->pool->stats;
            if (auto r = owner.preparePointFaces(commands, {group.results.data(), group.faceCount}, log); !r) { return r; }
            ++pointTables;
            const auto& poolAfter = owner.state_->pool->stats;
            phase.work("bufferCreates", poolAfter.bufferCreates - poolBefore.bufferCreates);
            phase.work("bufferReuses", poolAfter.bufferReuses - poolBefore.bufferReuses);
            phase.work("bufferEvictions", poolAfter.bufferEvictions - poolBefore.bufferEvictions);
            for (uint32_t face = 1; face < group.faceCount; ++face) {
                group.faces[face]->state_->push.pointFaces = owner.state_->push.pointFaces;
            }
        }
        // The first face owns the table and cross-face leases. The GPU batch
        // retains/binds all states together; fallback keeps the original kernel.
        if (!onePass) {
            for (uint32_t face = 0; face < group.faceCount; ++face) {
                if (auto r = group.faces[face]->projectPrepared(commands, profiler, gpuProfiler); !r) { return r; }
            }
        }
    }
    total.work("pointTables", pointTables);
    if (onePass) { return projectOnePassPrepared(commands, groups, faceCount, log, profiler, gpuProfiler, grid); }
    return {};
}

Result<> VirtualShadowMaps::projectOnePassPrepared(CommandBuffer& commands,
    std::span<const VirtualShadowMapProjectionGroup> groups, uint32_t faceCount, std::string& log,
    CPUProfileRecorder* profiler, RenderGraphExecutionContext* gpuProfiler,
    const VirtualShadowMapProjectionGridResources* grid)
{
    auto& first = *groups.front().faces[0]->state_;
    auto& programs = *first.programs;
    auto& device = *programs.device;
    const bool lightGrid = grid && grid->grid;
    const uint32_t variant = lightGrid ? 1u : 0u;
    const int pageShift = std::has_single_bit(first.push.pageSize) ? int(std::countr_zero(first.push.pageSize)) : -1;
    bool anyLocalFiltered = false;
    int localFilterMode = -2;
    int dirFilterMode = -2;
    uint32_t celestialDirectionalCount = 0u, localGroupCount = 0u;
    for (const auto& group : groups) {
        bool isCelestialDir = group.faceCount == 1u && group.lightIndex < 2u &&
            group.faces[0]->state_->push.lightType == 0u;
        if (isCelestialDir) { ++celestialDirectionalCount; }
        else { ++localGroupCount; }
        for (uint32_t face = 0; face < group.faceCount; ++face) {
            const auto& p = group.faces[face]->state_->push;
            if (p.lightType == 0u) {
                if (dirFilterMode == -2) { dirFilterMode = int(p.filterMode); }
                else if (dirFilterMode != int(p.filterMode)) { dirFilterMode = -1; }
            } else {
                if (p.filterMode != 0u) { anyLocalFiltered = true; }
                const int effectiveLocalMode = p.filterMode == 3u ? 1 : int(p.filterMode);
                if (localFilterMode == -2) { localFilterMode = effectiveLocalMode; }
                else if (localFilterMode != effectiveLocalMode) {
                    // Preserve PCF-without-SMRT (mode 1) when mixing Hard and PCF/PCSS locals.
                    if ((localFilterMode == 0 || localFilterMode == 1) && (effectiveLocalMode == 0 || effectiveLocalMode == 1)) {
                        localFilterMode = 1;
                    } else {
                        localFilterMode = -1;
                    }
                }
            }
        }
    }
    const bool hasAnyDirectional = dirFilterMode != -2;
    if (dirFilterMode == -2) { dirFilterMode = 0; }
    if (localFilterMode == -2) { localFilterMode = 0; }
    // When celestial directional lights use SMRT/PCF and local lights are Hard,
    // split them into two overlapped dispatches (dedicated directional vsmProjectMain
    // + local-only vsmProjectOnePassMain) with zero barrier between them. Each kernel
    // keeps its register footprint minimal and writes disjoint shadow layers/stats.
    const bool splitCelestialLocal = !programs.collectGPUWork && lightGrid && !anyLocalFiltered &&
        dirFilterMode > 0 && celestialDirectionalCount > 0u && localGroupCount > 0u;
    const int effectiveOnePassDirMode = (splitCelestialLocal || (!hasAnyDirectional && lightGrid)) ? -3 : dirFilterMode;
    if (programs.onePassPageShift != pageShift || programs.onePassLocalFiltered != anyLocalFiltered ||
        programs.onePassLocalFilterMode != localFilterMode ||
        programs.onePassDirFilterMode != effectiveOnePassDirMode) {
        programs.onePassPageShift = pageShift;
        programs.onePassLocalFiltered = anyLocalFiltered;
        programs.onePassLocalFilterMode = localFilterMode;
        programs.onePassDirFilterMode = effectiveOnePassDirMode;
        programs.onePassShaders = {};
        programs.onePassComputes = {};
        programs.onePassDirComputeFilterMode = -2;
        programs.onePassDirShader.reset();
        programs.onePassDirCompute.reset();
    }
    if (splitCelestialLocal && (!programs.onePassDirCompute || programs.onePassDirComputeFilterMode != dirFilterMode)) {
        const std::string pageShiftDefine = std::to_string(pageShift);
        const std::string dirFilterModeDefine = std::to_string(dirFilterMode);
        const std::array dirMacros{SlangMacroDefine{"VSM_DIRECTIONAL_PROJECTION", "1"},
            SlangMacroDefine{"VSM_SHARED_PHYSICAL_POOL", programs.sharedPhysicalPool ? "1" : "0"},
            SlangMacroDefine{"VSM_PROJECTION_PAGE_SHIFT", pageShiftDefine.c_str()},
            SlangMacroDefine{"VSM_PROJECTION_FILTER_MODE", dirFilterModeDefine.c_str()},
            SlangMacroDefine{"VSM_ADAPTIVE_RAY_COUNT", programs.adaptiveRayCount ? "1" : "0"},
            SlangMacroDefine{"VSM_WORKLOAD_DIAGNOSTICS", "0"},
            SlangMacroDefine{"VSM_OPTIMIZE_PROJECTION_STATISTICS", "1"},
            SlangMacroDefine{"VSM_REFINED_RECEIVER", programs.refinedReceiver ? "1" : "0"}};
        auto shader = ShaderRegistry::instance().getShader({.moduleName = "Features/VirtualShadowMaps/VSMProject",
            .entryPointName = "vsmProjectMain", .searchPath = PROJECT_SOURCE_DIR "/Shaders",
            .macroDefines = dirMacros}, log);
        if (!shader) { return std::unexpected(shader.error()); }
        auto module = ShaderRegistry::instance().getShaderModule(device,
            {.spirv = shader->spirv, .debugName = "vsmProjectDirectionalSplitMain"});
        if (!module) { return std::unexpected(module.error()); }
        auto pipeline = ShaderRegistry::instance().getComputePipeline(device,
            {.computeShader = {module->get()}, .usesBindlessHeap = true, .bindlessUserPushDataSize = sizeof(ShadowPush)});
        if (!pipeline) { return std::unexpected(pipeline.error()); }
        programs.onePassDirComputeFilterMode = dirFilterMode;
        programs.onePassDirShader = std::move(*module);
        programs.onePassDirCompute = std::move(*pipeline);
    }
    CPUProfileScope phase(profiler, "Prepare VSM one-pass pipeline");
    if (!programs.onePassComputes[variant]) {
        const std::string pageShiftDefine = std::to_string(pageShift);
        const std::string localFilterModeDefine = std::to_string(localFilterMode);
        const std::string dirFilterModeDefine = std::to_string(effectiveOnePassDirMode);
        const std::array macros{SlangMacroDefine{"VSM_ONE_PASS_PROJECTION", "1"},
            SlangMacroDefine{"VSM_SHARED_PHYSICAL_POOL", programs.sharedPhysicalPool ? "1" : "0"},
            SlangMacroDefine{"VSM_LIGHT_GRID_PROJECTION", lightGrid ? "1" : "0"},
            SlangMacroDefine{"VSM_PROJECTION_PAGE_SHIFT", pageShiftDefine.c_str()},
            SlangMacroDefine{"VSM_ONE_PASS_LOCAL_FILTERED", anyLocalFiltered ? "1" : "0"},
            SlangMacroDefine{"VSM_ONE_PASS_LOCAL_FILTER_MODE", localFilterModeDefine.c_str()},
            SlangMacroDefine{"VSM_ONE_PASS_DIR_FILTER_MODE", dirFilterModeDefine.c_str()},
            SlangMacroDefine{"VSM_ADAPTIVE_RAY_COUNT", programs.adaptiveRayCount ? "1" : "0"},
            SlangMacroDefine{"VSM_LOCAL_SMRT_STATE_REUSE", programs.localSMRTStateReuse ? "1" : "0"},
            SlangMacroDefine{"VSM_WORKLOAD_DIAGNOSTICS", programs.collectGPUWork ? "1" : "0"},
            SlangMacroDefine{"VSM_OPTIMIZE_PROJECTION_STATISTICS", programs.groupProjectionStatistics ? "1" : "0"},
            SlangMacroDefine{"VSM_REFINED_RECEIVER", programs.refinedReceiver ? "1" : "0"}};
        auto shader = ShaderRegistry::instance().getShader({.moduleName = "Features/VirtualShadowMaps/VSMProject",
            .entryPointName = "vsmProjectOnePassMain", .searchPath = PROJECT_SOURCE_DIR "/Shaders",
            .macroDefines = macros}, log);
        if (!shader) { return std::unexpected(shader.error()); }
        auto module = ShaderRegistry::instance().getShaderModule(device,
            {.spirv = shader->spirv, .debugName = "vsmProjectOnePassMain"});
        if (!module) { return std::unexpected(module.error()); }
        auto pipeline = ShaderRegistry::instance().getComputePipeline(device,
            {.computeShader = {module->get()}, .usesBindlessHeap = true, .bindlessUserPushDataSize = sizeof(ShadowPush)});
        if (!pipeline) { return std::unexpected(pipeline.error()); }
        programs.onePassShaders[variant] = std::move(*module);
        programs.onePassComputes[variant] = std::move(*pipeline);
        const auto bytes = std::span(reinterpret_cast<const uint8_t*>(shader->spirv.data()), shader->spirv.size() * sizeof(uint32_t));
        spdlog::info("[VSMMappingShader] entry=vsmProjectOnePassMain propagatedMapping={} spirvSHA256={}",
            true, debug::debugSha256(bytes));
        spdlog::info("[VSMOnePassShader] entry=vsmProjectOnePassMain spirvSHA256={} work={} projectionStatistics={} refinedReceiver={} lightGrid={} adaptiveRayCount={}",
            debug::debugSha256(bytes), programs.collectGPUWork, programs.groupProjectionStatistics, programs.refinedReceiver, lightGrid, programs.adaptiveRayCount);
    }

    phase.next("Upload VSM projection jobs");
    std::vector<ShadowProjectionJob> jobs;
    jobs.reserve(faceCount);
    std::vector<const ShadowPush*> splitDirectionalPushes;
    const bool gridContext = lightGrid || (grid && grid->diagnostics);
    VirtualShadowMapProjectionGrid gridData{};
    gridData.parameters = gridData.cells = gridData.lightIndices = gridData.candidates = UINT32_MAX;
    gridData.diagnostics = UINT32_MAX;
    ShadowPush push = first.push;
    const auto& outputDesc = first.outputTextures[0]->desc();
    // LightsPass records every job with the same view/depth and filter settings.
    // Effective filtering, ownership, phase and light-specific inputs remain in
    // each job; all other projection inputs keep their push-constant storage.
    for (const auto& group : groups) {
        const auto& base = *group.faces[0]->state_;
        if (splitCelestialLocal && group.faceCount == 1u && group.lightIndex < 2u && base.push.lightType == 0u) {
            splitDirectionalPushes.push_back(&base.push);
            continue;
        }
        bool selectPointFace = group.faceCount == 6 && base.pointLightFaceSelection;
        for (uint32_t face = 0; selectPointFace && face < group.faceCount; ++face) {
            const auto& state = *group.faces[face]->state_;
            selectPointFace = state.push.lightType == uint32_t(VirtualShadowMapLightType::PointFace) &&
                state.push.projectionFace == face && state.projectionOrigin == base.projectionOrigin;
        }
        if (gridContext) {
            // LightsPass validates the complete publication domain before
            // admission: two celestial slots plus at most 62 local sources.
            assert(group.lightIndex < std::size(gridData.jobs));
            setGridJobs(gridData, group.lightIndex, uint32_t(jobs.size()), group.faceCount);
        }
        for (uint32_t face = 0; face < group.faceCount; ++face) {
            const auto& state = *group.faces[face]->state_;
            const auto& p = state.push;
            assert(state.registry == first.registry && state.programs->device == &device);
            // Every recorded face receives the same immutable raster view.
            // Sharing receiver reconstruction is valid even though its per-face
            // descriptor handles differ.
            assert(std::memcmp(&state.receiverView, &first.receiverView, sizeof(ViewConstants)) == 0);
            assert(state.programs->collectGPUWork == programs.collectGPUWork &&
                state.programs->optimizeProjectionStatistics == programs.optimizeProjectionStatistics &&
                state.programs->adaptiveRayCount == programs.adaptiveRayCount &&
                state.programs->localSMRTStateReuse == programs.localSMRTStateReuse &&
                state.programs->refinedReceiver == programs.refinedReceiver);
            assert(p.depth == push.depth && p.pageSize == push.pageSize && p.virtualPagesPerAxis == push.virtualPagesPerAxis && p.pcfRadius == push.pcfRadius &&
                p.rayLength == push.rayLength && p.rayLengthScale == push.rayLengthScale && p.maxRayAngle == push.maxRayAngle &&
                p.rayCount == push.rayCount && p.samplesPerRay == push.samplesPerRay && ((p.receiverLOD ^ push.receiverLOD) & 1u) == 0u);
            assert(state.outputTextures[0]->desc().width == outputDesc.width &&
                state.outputTextures[0]->desc().height == outputDesc.height);
            jobs.push_back({p.pages, p.statistics, p.projections, p.atlas,
                p.filterMode, p.shadow, p.debug, p.physicalPagesX,
                p.clipmapCount, p.enabled, p.lightType, p.projectionFace,
                p.pointFaces, p.projectionFlags | (face == 0 && selectPointFace ? kVSMPointGroupFirst : 0u), p.samplePhase,
                p.lightRange, p.sourceRadius, p.angularRadius, p.lodScreenRayLength, p.receiverGeometry, p.receiverLOD});
        }
    }
    auto* frame = RenderFrameContext::from(commands);
    auto table = first.pool->buffer(11, {.size = jobs.size() * sizeof(ShadowProjectionJob),
        .structureStride = sizeof(ShadowProjectionJob), .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload},
        commands, frame && frame->recording() ? frame->completion() : GPUCompletionPoint{},
        VirtualShadowMaps::ResourcePool::ReuseMode::HostComplete);
    if (!table) { return std::unexpected(table.error()); }
    first.resources->projectionJobs = std::move(*table);
    void* mapped = first.resources->projectionJobs->map();
    if (!mapped) { return makeError(Error::Failure); }
    std::memcpy(mapped, jobs.data(), jobs.size() * sizeof(ShadowProjectionJob));
    first.resources->projectionJobs->flush();
    first.resources->projectionJobs->unmap();
    auto lease = first.registry->storageBuffer(*first.resources->projectionJobs);
    if (!lease) { return std::unexpected(lease.error()); }
    first.leases.push_back(*lease);
    // These fields are unused by the original projection helpers.
    push.geometry = lease->shaderIndex();
    push.triangleCount = uint32_t(jobs.size());
    push.arguments = UINT32_MAX;
    if (gridContext) {
        if (lightGrid) {
            if (auto r = bindLightGrid(*first.registry, first.leases, *grid->grid, gridData); !r) { return r; }
        }
        if (grid->diagnostics) {
            if (auto r = bindGridBuffer(*first.registry, first.leases, *grid->diagnostics, gridData.diagnostics); !r) { return r; }
        }
        auto context = first.pool->buffer(14, {.size = sizeof(gridData), .structureStride = sizeof(gridData),
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload},
            commands, frame && frame->recording() ? frame->completion() : GPUCompletionPoint{},
            VirtualShadowMaps::ResourcePool::ReuseMode::HostComplete);
        if (!context) { return std::unexpected(context.error()); }
        first.resources->projectionGrid = std::move(*context);
        void* destination = first.resources->projectionGrid->map();
        if (!destination) { return makeError(Error::Failure); }
        std::memcpy(destination, &gridData, sizeof(gridData));
        first.resources->projectionGrid->flush();
        first.resources->projectionGrid->unmap();
        if (auto r = bindGridBuffer(*first.registry, first.leases, *first.resources->projectionGrid, push.arguments); !r) { return r; }
    }
    commands.hostWriteBarrier();
    phase.work("lightGrid", lightGrid);
    phase.work("jobs", faceCount);
    phase.work("jobBytes", jobs.size() * sizeof(ShadowProjectionJob));

    phase.next("Bind VSM one-pass resources");
    std::vector<ResourceLease> leases;
    std::vector<TextureBarrierDesc> outputBegin, outputEnd;
    std::vector<BufferBarrierDesc> statisticsBegin, statisticsEnd;
    std::unordered_set<Texture*> outputs;
    std::unordered_set<Buffer*> statistics;
    for (const auto& group : groups) {
        for (uint32_t face = 0; face < group.faceCount; ++face) {
            const auto& stateOwner = group.faces[face]->state_;
            const auto& state = *stateOwner;
            if (auto r = commands.retainResource(stateOwner); !r) { return r; }
            leases.insert(leases.end(), state.leases.begin(), state.leases.end());
            for (auto* texture : state.outputTextures) {
                if (!texture || !outputs.insert(texture).second) { continue; }
                // Graph-owned output arrays are already wholly General. One
                // dependency covers all face views, including compact aliases.
                const TextureSubresourceRange range{0u, texture->desc().mipCount, 0u, texture->desc().layerCount};
                outputBegin.push_back({.texture = texture,
                    .oldLayout = state.externalOutput ? TextureLayout::General : TextureLayout::Undefined,
                    .newLayout = TextureLayout::General,
                    .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}, .range = range});
                if (!state.externalOutput) {
                    outputEnd.push_back({.texture = texture, .oldLayout = TextureLayout::General, .newLayout = TextureLayout::ShaderRead,
                        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead}, .range = range});
                }
            }
            auto* buffer = state.resources->buffers[4].get();
            if (statistics.insert(buffer).second) {
                statisticsBegin.push_back({.buffer = buffer,
                    .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
                statisticsEnd.push_back({.buffer = buffer,
                    .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead}});
            }
        }
    }
    if (auto r = first.registry->bind(commands, leases); !r) { return r; }
    phase.next("Dispatch VSM one-pass projection");
    auto gpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM one-pass projection") : RenderGraphExecutionContext::ProfileScope{};
    auto projectionGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM projection prepare") : RenderGraphExecutionContext::ProfileScope{};
    if (auto r = commands.synchronize({.textures = outputBegin, .buffers = statisticsBegin}); !r) { return r; }
    projectionGpu.next("VSM projection dispatch");
    const uint32_t groupsX = (outputDesc.width + 7u) / 8u;
    const uint32_t groupsY = (outputDesc.height + 7u) / 8u;
    commands.beginDebugLabel({.name = "VSM: one-pass receiver projection"});
    for (const ShadowPush* dirPush : splitDirectionalPushes) {
        if (auto r = commands.bindExecution(programs.onePassDirCompute->execution(), dirPush, sizeof(ShadowPush)); !r) { return r; }
        if (auto r = commands.dispatch(groupsX, groupsY); !r) { return r; }
    }
    if (!jobs.empty()) {
        if (auto r = commands.bindExecution(programs.onePassComputes[variant]->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatch(groupsX, groupsY); !r) { return r; }
    }
    commands.endDebugLabel();
    projectionGpu.next("VSM projection publish");
    if (auto r = commands.synchronize({.textures = outputEnd, .buffers = statisticsEnd}); !r) { return r; }
    for (const auto& group : groups) {
        for (uint32_t face = 0; face < group.faceCount; ++face) { group.faces[face]->state_->projectionPending = false; }
    }
    return {};
}


} // namespace metallic::render
