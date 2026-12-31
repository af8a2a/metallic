#include "Runtime/Render/Shadow/VirtualShadowMapsInternal.h"
#include "Runtime/Render/Shadow/VirtualShadowMapCacheDiagnostics.h"
#include "Runtime/Render/Shadow/VirtualShadowMapLODInterop.h"
#include "Runtime/Render/Shadow/VirtualShadowMapPhysicalPoolInterop.h"
#include "Runtime/Render/Shadow/VirtualShadowMapProfiling.h"
#include "Runtime/Render/Shadow/StreamVoxelVSMRasterizer.h"
#include "Runtime/Render/Shadow/StreamPatchVSMRasterizer.h"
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

namespace virtual_shadow_map_detail {

Result<> ensureVSMVoxelSwPipelines(Device& device, bool sharedPhysicalPool,
    std::shared_ptr<VSMVoxelSwPipelines>& target, std::string& log)
{
    if (target && target->device == &device && target->sharedPhysicalPool == sharedPhysicalPool &&
        target->build && target->clear && target->raster1x1 && target->rasterMulti && target->merge) {
        return {};
    }
    auto created = std::make_shared<VSMVoxelSwPipelines>();
    created->device = &device;
    created->sharedPhysicalPool = sharedPhysicalPool;

    const std::vector<SlangMacroDefine> macros{
        {"VSM_SHARED_PHYSICAL_POOL", sharedPhysicalPool ? "1" : "0"}};
    auto compileEntry = [&](const char* entry, ShaderCompileResult& out) -> Result<> {
        return ShaderRegistry::instance().getShader({
            .moduleName = "Features/VirtualShadowMaps/StreamVoxelVSM",
            .entryPointName = entry,
            .searchPath = PROJECT_SOURCE_DIR "/Shaders",
            .macroDefines = macros,
        }, out.diagnostics).transform([&](auto value) { out = std::move(value); });
    };

    ShaderCompileResult buildSpv, clearSpv, r1x1Spv, rMultiSpv, mergeMsSpv, mergeFsSpv;
    if (auto r = compileEntry("vsmVoxelSwBuildMain", buildSpv); !r) { log = buildSpv.diagnostics; return r; }
    if (auto r = compileEntry("vsmVoxelSwClearMain", clearSpv); !r) { log = clearSpv.diagnostics; return r; }
    if (auto r = compileEntry("vsmVoxelSwRaster1x1Main", r1x1Spv); !r) { log = r1x1Spv.diagnostics; return r; }
    if (auto r = compileEntry("vsmVoxelSwRasterMultiMain", rMultiSpv); !r) { log = rMultiSpv.diagnostics; return r; }
    if (auto r = compileEntry("vsmVoxelSwMergeMeshMain", mergeMsSpv); !r) { log = mergeMsSpv.diagnostics; return r; }
    if (auto r = compileEntry("vsmVoxelSwMergeFragMain", mergeFsSpv); !r) { log = mergeFsSpv.diagnostics; return r; }

    auto makeCompute = [&](const ShaderCompileResult& spv, const char* debugName,
        std::unique_ptr<ShaderModule>& mod, std::unique_ptr<ComputePipeline>& pipe) -> Result<> {
        auto m = ShaderRegistry::instance().getShaderModule(device, {.spirv = spv.spirv, .debugName = debugName});
        if (!m) { return std::unexpected(m.error()); }
        mod = std::move(*m);
        auto p = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {mod.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(StreamVoxelVSMSwPush),
        });
        if (!p) { return std::unexpected(p.error()); }
        pipe = std::move(*p);
        return {};
    };

    if (auto r = makeCompute(buildSpv, "StreamVoxelVSM.vsmVoxelSwBuildMain", created->buildShader, created->build); !r) {
        log = "VSM SW Voxel build pipeline creation failed"; return r;
    }
    if (auto r = makeCompute(clearSpv, "StreamVoxelVSM.vsmVoxelSwClearMain", created->clearShader, created->clear); !r) {
        log = "VSM SW Voxel clear pipeline creation failed"; return r;
    }
    if (auto r = makeCompute(r1x1Spv, "StreamVoxelVSM.vsmVoxelSwRaster1x1Main", created->raster1x1Shader, created->raster1x1); !r) {
        log = "VSM SW Voxel 1x1 raster pipeline creation failed"; return r;
    }
    if (auto r = makeCompute(rMultiSpv, "StreamVoxelVSM.vsmVoxelSwRasterMultiMain", created->rasterMultiShader, created->rasterMulti); !r) {
        log = "VSM SW Voxel multi raster pipeline creation failed"; return r;
    }

    auto ms = ShaderRegistry::instance().getShaderModule(device, {.spirv = mergeMsSpv.spirv, .debugName = "StreamVoxelVSM.vsmVoxelSwMergeMeshMain"});
    if (!ms) { log = "VSM SW Voxel merge mesh shader module failed"; return std::unexpected(ms.error()); }
    created->mergeMeshShader = std::move(*ms);
    auto fs = ShaderRegistry::instance().getShaderModule(device, {.spirv = mergeFsSpv.spirv, .debugName = "StreamVoxelVSM.vsmVoxelSwMergeFragMain"});
    if (!fs) { log = "VSM SW Voxel merge fragment shader module failed"; return std::unexpected(fs.error()); }
    created->mergeFragShader = std::move(*fs);

    auto mergePipe = ShaderRegistry::instance().getGraphicsPipeline(device, {
        .meshShader = {created->mergeMeshShader.get(), "main"},
        .fragmentShader = {created->mergeFragShader.get(), "main"},
        .depthStencilFormat = Format::D32Sfloat,
        .rasterization = {.cullMode = CullMode::None},
        .depthStencil = {
            .depthTestEnable = true,
            .depthWriteEnable = true,
            .depthCompareOp = CompareOp::GreaterEqual,
        },
        .usesBindlessHeap = true,
    });
    if (!mergePipe) { log = "VSM SW Voxel merge graphics pipeline creation failed"; return std::unexpected(mergePipe.error()); }
    created->merge = std::move(*mergePipe);

    target = std::move(created);
    return {};
}

Result<> recordVSMVoxelSwBuildAndRaster(
    CommandBuffer& commands,
    ResourceRegistry& registry,
    std::vector<ResourceLease>& leases,
    const std::shared_ptr<VSMVoxelSwPipelines>& pipelines,
    const VirtualShadowMapVoxelCasters& voxels,
    Buffer* projections,
    Buffer* pages,
    Buffer* statistics,
    Buffer* owners,
    Buffer& swDepth,
    Buffer& swBin1x1,
    Buffer& swBinMulti,
    Buffer& swViewBases,
    Buffer& swTouchedPages,
    Buffer& swIndirect,
    uint32_t pageHierarchyOffset,
    uint32_t pageHierarchyLevelWords,
    uint32_t clipmapCount,
    uint32_t virtualPagesPerAxis,
    uint32_t physicalPagesX,
    uint32_t physicalPagesY,
    uint32_t physicalPageCount,
    uint32_t pageSize,
    uint32_t totalPages,
    uint32_t dirtyBitMask,
    bool sharedPhysicalPool,
    StreamVoxelVSMSwPush& outPush,
    uint64_t& computeDispatches,
    std::string& log)
{
    if (!pipelines || !pipelines->build || !voxels.valid() || projections == nullptr || pages == nullptr) {
        return {};
    }

    leases.clear();
    auto bindBuf = [&](Buffer* buf, uint32_t& outHandle) -> Result<> {
        if (buf == nullptr) { outHandle = UINT32_MAX; return {}; }
        auto lease = registry.storageBuffer(*buf);
        if (!lease) { return std::unexpected(lease.error()); }
        outHandle = lease->shaderIndex();
        leases.push_back(std::move(*lease));
        return {};
    };

    StreamVoxelVSMSwPush push{};
    if (auto r = bindBuf(voxels.clusters, push.clustersBuffer); !r) { return r; }
    if (auto r = bindBuf(voxels.bricks, push.bricksBuffer); !r) { return r; }
    if (auto r = bindBuf(voxels.instances, push.instancesBuffer); !r) { return r; }
    if (auto r = bindBuf(voxels.dynamicInstances, push.dynamicInstancesBuffer); !r) { return r; }
    if (auto r = bindBuf(voxels.stats, push.voxelStatsBuffer); !r) { return r; }
    if (auto r = bindBuf(voxels.assemblies, push.assembliesBuffer); !r) { return r; }
    if (auto r = bindBuf(voxels.assemblyInstances, push.assemblyInstancesBuffer); !r) { return r; }
    if (auto r = bindBuf(projections, push.projectionsBuffer); !r) { return r; }
    if (auto r = bindBuf(pages, push.pagesBuffer); !r) { return r; }
    if (auto r = bindBuf(statistics, push.statisticsBuffer); !r) { return r; }
    if (auto r = bindBuf(owners, push.ownersBuffer); !r) { return r; }
    if (auto r = bindBuf(&swDepth, push.swDepthBuffer); !r) { return r; }
    if (auto r = bindBuf(&swBin1x1, push.swBin1x1Buffer); !r) { return r; }
    if (auto r = bindBuf(&swBinMulti, push.swBinMultiBuffer); !r) { return r; }
    if (auto r = bindBuf(&swViewBases, push.swViewBasesBuffer); !r) { return r; }
    if (auto r = bindBuf(&swTouchedPages, push.swTouchedPagesBuffer); !r) { return r; }
    if (auto r = bindBuf(&swIndirect, push.swIndirectBuffer); !r) { return r; }

    push.pageHierarchyOffset = owners != nullptr ? pageHierarchyOffset : 0u;
    push.pageHierarchyLevelWords = owners != nullptr ? pageHierarchyLevelWords : 0u;
    push.clusterCount = voxels.clusterCount;
    push.brickCount = voxels.brickCount;
    push.staticInstanceCount = voxels.staticInstanceCount;
    push.dynamicInstanceCapacity = voxels.dynamicInstanceCapacity;
    push.assemblyCount = voxels.assemblyCount;
    push.assemblyInstanceCount = voxels.assemblyInstanceCount;
    push.totalPages = totalPages;
    const uint32_t baseConfig =
        (clipmapCount & 0xffu) |
        ((virtualPagesPerAxis & 0xffu) << 8u) |
        ((pageSize & 0xffu) << 16u) |
        ((dirtyBitMask & 0xfu) << 24u) |
        (sharedPhysicalPool ? 0x80000000u : 0u);
    push.packedConfig = baseConfig;
    push.packedPhysGrid = (physicalPagesX & 0xffffu) | ((physicalPagesY & 0xffffu) << 16u);
    push.physicalPageCount = physicalPageCount;
    push.bin1x1Capacity = kVSMVoxelSwBin1x1Capacity;
    push.binMultiCapacity = kVSMVoxelSwBinMultiCapacity;
    push.viewBasisCapacity = kVSMVoxelSwViewBasisCapacity;
    outPush = push;

    auto* frameCtx = RenderFrameContext::from(commands);
    if (frameCtx != nullptr) { frameCtx->retain(pipelines); }
    if (auto r = commands.retainResource(pipelines); !r) { return r; }
    for (Buffer* buf : {voxels.clusters, voxels.bricks, voxels.instances,
             voxels.dynamicInstances, voxels.stats, voxels.assemblies,
             voxels.assemblyInstances, projections, pages, statistics, owners,
             &swDepth, &swBin1x1, &swBinMulti, &swViewBases, &swTouchedPages, &swIndirect}) {
        if (buf == nullptr) { continue; }
        auto alloc = buf->retainAllocation();
        if (frameCtx != nullptr) { frameCtx->retain(alloc); }
        if (auto r = commands.retainResource(std::move(alloc)); !r) { return r; }
    }
    if (auto r = registry.bind(commands, leases); !r) {
        log = "VSM SW Voxel: failed to bind compute descriptor leases";
        return r;
    }

    commands.hostWriteBarrier();
    const BufferBarrierDesc reuseBarriers[]{
        {.buffer = &swBin1x1,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}},
        {.buffer = &swBinMulti,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}},
        {.buffer = &swViewBases,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}},
        {.buffer = &swTouchedPages,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}},
        {.buffer = &swIndirect,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}},
    };
    if (auto r = commands.synchronize({.buffers = reuseBarriers}); !r) { return r; }

    // Phase 0: Clear swIndirect counters and touchedPageBits.
    const uint32_t bitWords = (physicalPageCount + 31u) >> 5u;
    const uint32_t phase0Groups = std::max(1u, (bitWords + 63u) >> 6u);
    push.packedConfig = baseConfig | (0u << 28u);
    if (auto r = commands.bindExecution(pipelines->build->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(phase0Groups, 1u, 1u); !r) { return r; }
    ++computeDispatches;

    const BufferBarrierDesc phase0Ready[]{
        {.buffer = &swTouchedPages,
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}},
        {.buffer = &swIndirect,
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader | PipelineStageBits::DrawIndirect,
                AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::IndirectRead}},
    };
    if (auto r = commands.synchronize({.buffers = phase0Ready}); !r) { return r; }

    // Phase 1: Explicit StreamVoxelInstance[] dirty-page brick binning (GPU-gated to 0 WGs on clean frames).
    if (push.staticInstanceCount > 0u && push.instancesBuffer != UINT32_MAX) {
        push.packedConfig = baseConfig | (1u << 28u);
        if (auto r = commands.bindExecution(pipelines->build->execution(), &push, sizeof(push)); !r) { return r; }
        auto phase1Args = swIndirect.slice({80u, 12u});
        if (!phase1Args) { return std::unexpected(phase1Args.error()); }
        if (auto r = commands.dispatchIndirect(*phase1Args); !r) { return r; }
        ++computeDispatches;
    }

    // Phase 2: Voxel-backed Nanite Assemblies (or dynamic proxy fallback), GPU-gated to 0 WGs on clean frames.
    if ((push.assemblyInstanceCount > 0u && push.assembliesBuffer != UINT32_MAX &&
         push.assemblyInstancesBuffer != UINT32_MAX) ||
        (voxels.hasAssemblyProxies && push.dynamicInstancesBuffer != UINT32_MAX &&
         push.voxelStatsBuffer != UINT32_MAX && push.dynamicInstanceCapacity > 0u)) {
        push.packedConfig = baseConfig | (2u << 28u);
        if (auto r = commands.bindExecution(pipelines->build->execution(), &push, sizeof(push)); !r) { return r; }
        auto phase2Args = swIndirect.slice({96u, 12u});
        if (!phase2Args) { return std::unexpected(phase2Args.error()); }
        if (auto r = commands.dispatchIndirect(*phase2Args); !r) { return r; }
        ++computeDispatches;
    }

    // Phase 3: Compact touchedPages list and finalize all 4 indirect command structs.
    if (auto r = commands.synchronize({.buffers = phase0Ready}); !r) { return r; }
    push.packedConfig = baseConfig | (3u << 28u);
    if (auto r = commands.bindExecution(pipelines->build->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    ++computeDispatches;

    // Publish binned work, compacted touched pages, and indirect args; synchronize swDepth for clear.
    const BufferBarrierDesc preClearBarriers[]{
        {.buffer = &swBin1x1,
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}},
        {.buffer = &swBinMulti,
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}},
        {.buffer = &swViewBases,
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}},
        {.buffer = &swTouchedPages,
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization, AccessBits::ShaderRead}},
        {.buffer = &swIndirect,
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader | PipelineStageBits::DrawIndirect | PipelineStageBits::PreRasterization,
                AccessBits::ShaderRead | AccessBits::IndirectRead}},
        {.buffer = &swDepth,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}},
    };
    if (auto r = commands.synchronize({.buffers = preClearBarriers}); !r) { return r; }

    // Stage 2: Clear atomic uint32 swDepth ONLY for touched physical pages (0 WGs on clean frames).
    push.packedConfig = baseConfig;
    if (auto r = commands.bindExecution(pipelines->clear->execution(), &push, sizeof(push)); !r) { return r; }
    auto clearArgs = swIndirect.slice({0u, 12u});
    if (!clearArgs) { return std::unexpected(clearArgs.error()); }
    if (auto r = commands.dispatchIndirect(*clearArgs); !r) { return r; }
    ++computeDispatches;

    const BufferBarrierDesc clearReady{
        .buffer = &swDepth,
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
    };
    if (auto r = commands.synchronize({.buffers = {&clearReady, 1}}); !r) { return r; }

    // Stage 3: Concurrent 1x1 + Dual-Wave32 Multi-texel brick DDA (commutative InterlockedMax).
    if (auto r = commands.bindExecution(pipelines->raster1x1->execution(), &push, sizeof(push)); !r) { return r; }
    auto args1x1 = swIndirect.slice({16u, 12u});
    if (!args1x1) { return std::unexpected(args1x1.error()); }
    if (auto r = commands.dispatchIndirect(*args1x1); !r) { return r; }
    ++computeDispatches;

    if (auto r = commands.bindExecution(pipelines->rasterMulti->execution(), &push, sizeof(push)); !r) { return r; }
    auto argsMulti = swIndirect.slice({32u, 12u});
    if (!argsMulti) { return std::unexpected(argsMulti.error()); }
    if (auto r = commands.dispatchIndirect(*argsMulti); !r) { return r; }
    ++computeDispatches;

    // Publish swDepth for the D32Sfloat merge fragment shader inside beginRendering.
    const BufferBarrierDesc publishMerge{
        .buffer = &swDepth,
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::FragmentShader, AccessBits::ShaderRead},
    };
    return commands.synchronize({.buffers = {&publishMerge, 1}});
}

Result<> recordVSMVoxelSwMerge(
    CommandBuffer& commands,
    ResourceRegistry& registry,
    const std::vector<ResourceLease>& leases,
    const VSMVoxelSwPipelines& pipelines,
    const StreamVoxelVSMSwPush& push,
    Buffer& swIndirect,
    uint64_t& meshDraws,
    std::string& log)
{
    if (!pipelines.merge) { return {}; }
    if (auto r = registry.bind(commands, leases); !r) {
        log = "VSM SW Voxel: failed to bind merge descriptor leases";
        return r;
    }
    if (auto r = commands.bindExecution(pipelines.merge->execution(), &push, sizeof(push)); !r) { return r; }
    auto mergeArgs = swIndirect.slice({48u, 12u});
    if (!mergeArgs) { return std::unexpected(mergeArgs.error()); }
    if (auto r = commands.drawMeshTasksIndirect(*mergeArgs); !r) { return r; }
    ++meshDraws;
    return {};
}

} // namespace virtual_shadow_map_detail

Result<VirtualShadowMapResult> VirtualShadowMaps::recordInternal(Device& device, CommandBuffer& commands,
    TextureView& depth, const ViewConstants& view, const VirtualShadowMapLight& inputLight,
    const VirtualShadowMapCasterResources& casters, std::span<const scene::RenderMaterial> materials,
    std::span<TextureView* const> alphaTextures, const VirtualShadowMapSettings& requestedSettings, std::string& log, bool deferProjection,
    const VirtualShadowMapProjectionTarget* output, CPUProfileRecorder* profiler, RenderGraphExecutionContext* gpuProfiler,
    const VirtualShadowMapReceiverResources* receiver, VirtualShadowMapPhysicalPool* physicalPool, uint32_t poolFace,
    CasterChangeContext* casterChangeContext, VirtualShadowMapRasterFeedback* rasterFeedback, bool trackWorldSnapshot,
    bool deferReset)
{
    const bool sharedPhysicalPool = physicalPool != nullptr;
    const bool compactShadowViews = sharedPhysicalPool && requestedSettings.compactShadowViews;
    const auto poolFrame = sharedPhysicalPool ? physicalPool->impl_->recording : nullptr;
    auto settings = requestedSettings;
    const bool gpuLOD = bool(casters.gpuLOD);
    CPUProfileScope total(profiler, "VSM face record");
    total.work("lightType", uint32_t(inputLight.type));
    total.work("face", inputLight.face);
    total.work("casters", casters.states.size());
    total.work("triangles", casters.triangleCapacity);
    CPUProfileScope phase(profiler, "Validate VSM inputs");
    if (!device.capabilities().meshShader) { return makeError(Error::Unsupported); }
    // Scene geometry uses material slot zero when no material was authored,
    // matching the renderer's ordinary default-material publication.
    static const scene::RenderMaterial defaultMaterial;
    if (materials.empty()) { materials = {&defaultMaterial, 1}; }
    total.work("materials", materials.size());
    if (!validProjectionSettings(settings) || settings.physicalPageCount == 0 || settings.physicalPageCount > (sharedPhysicalPool ? 262144u : 4096u) ||
        settings.maxWorkItems == 0 || settings.maxWorkItems > 4 * 1024 * 1024 ||
        uint32_t(settings.filter) > uint32_t(VirtualShadowMapFilter::PCSS) ||
        !std::isfinite(settings.pcfRadius) || settings.pcfRadius < 0 || settings.pcfRadius > 8 ||
        settings.smrtRayCount == 0 || settings.smrtRayCount > 32 ||
        settings.smrtSamplesPerRay == 0 || settings.smrtSamplesPerRay > 64 ||
        !std::isfinite(settings.smrtMaxRayLength) || settings.smrtMaxRayLength <= 0 || settings.smrtMaxRayLength > 10000 ||
        !std::isfinite(settings.smrtRayLengthScale) || settings.smrtRayLengthScale < 0 || settings.smrtRayLengthScale > 1000 ||
        !std::isfinite(settings.smrtMaxRayAngle) || settings.smrtMaxRayAngle < 0.001f || settings.smrtMaxRayAngle > 0.35f ||
        (!alphaTextures.empty() && alphaTextures.size() != materials.size()) ||
        view.current.viewport[1] < 1 || view.current.viewport[2] < 1 ||
        (view.current.clipOrtho[3] != 0 && view.current.clipOrtho[3] != 1)) {
        log += "Invalid VSM settings, material bindings or receiver depth convention.\n";
        return makeError(Error::InvalidArgument);
    }
    auto light = inputLight;
    if (auto valid = validateProjectionLight(light, log); !valid) { return std::unexpected(valid.error()); }
    const bool directional = light.type == VirtualShadowMapLightType::Directional;
    settings.continuousDirectionalBasis &= directional;
    const bool singlePage = useDistantLightSinglePage(view, light, settings);
    if (singlePage) { settings.clipmapCount = 0; }
    const auto& caps = device.capabilities();
    const bool clusterHybridRaster = !singlePage && settings.clusterHybridRaster && caps.computeSubgroupBallotArithmetic &&
        caps.subPixelPrecisionBits >= 1 && caps.subPixelPrecisionBits <= 8 && !casters.displacedGeometry;
    settings.clusterHybridRaster = clusterHybridRaster;
    const bool hierarchyHZB = settings.hierarchyHZB && sharedPhysicalPool && settings.batchBuildRaster &&
        settings.cacheEnabled && !settings.cacheLayering && directional &&
        casters.hierarchyRootCount != 0u && caps.computeSubgroupBallotArithmetic && !casters.displacedGeometry;
    settings.hierarchyHZB = hierarchyHZB;
    const bool twoPassHZB = !singlePage && (settings.twoPassHZB || hierarchyHZB) &&
        caps.computeSubgroupBallotArithmetic && !casters.displacedGeometry;
    settings.twoPassHZB = twoPassHZB;
    const bool classifyFine = clusterHybridRaster || twoPassHZB;
    const bool enabled = settings.enabled && light.enabled;
    if (settings.collectReceiverCoverage && (!directional || !enabled || !settings.collectGPUWork ||
        settings.filter != VirtualShadowMapFilter::SMRT || settings.smrtRayCount != 2)) {
        log = "Receiver coverage diagnostics require enabled directional SMRT with two rays, ray-page marking and GPU work counters";
        return makeError(Error::InvalidArgument);
    }
    const bool adaptiveRayCount = device.capabilities().computeSubgroupBallotArithmetic;
    const uint32_t markCacheLevels = directional ? settings.clipmapCount : 12u;
    // validProjectionSettings guarantees a nonzero power-of-two page size, at most 128.
    const int markPageShift = directional ? std::countr_zero(settings.pageSize) : -1;
    const bool instanceBuild = !singlePage && (settings.instanceBuild || hierarchyHZB) && casters.instanceTable != UINT32_MAX;
    const bool compactBuild = !singlePage && (settings.compactBuild || instanceBuild);
    // Keep scalar rasterization for nonbinary grids: window rasterization at
    // 127 pages per axis changed D32 values after clipmap scrolling.
    // A uint4 header, one uint4 per window and four per admitted triangle.
    // Keep the bindless view inside Vulkan's guaranteed storage-buffer range.
    const uint64_t windowBytes = 16u + uint64_t(settings.maxWorkItems) * 16u +
        uint64_t(std::min(casters.triangleCapacity, settings.maxWorkItems)) * 64u;
    const bool pageWindowRaster = !classifyFine && directional && settings.pageWindowRaster &&
        std::has_single_bit(settings.virtualPagesPerAxis) && windowBytes <= (128ull << 20);
    const bool hardwareClusterRaster = !singlePage && !settings.pageWindowRaster && caps.computeSubgroupBallotArithmetic;
    const bool packedRasterWork = hardwareClusterRaster && !classifyFine && settings.packedRasterWork;
    const uint32_t coarseTickets = uint32_t((uint64_t(casters.triangleCapacity) + kVSMCoarseRasterSlotsPerTicket - 1u) /
        kVSMCoarseRasterSlotsPerTicket);
    const uint64_t coarseQueueBytes = (uint64_t(coarseTickets) + 1u) * sizeof(uint32_t);
    const bool supportsPackedCoarseRaster = settings.packedCoarseRaster && directional && sharedPhysicalPool &&
        settings.batchBuildRaster && (!settings.cacheEnabled || !settings.cacheLayering) && !classifyFine &&
        caps.computeSubgroupBallotArithmetic && !casters.displacedGeometry;
    const bool requestPackedCoarseRaster = supportsPackedCoarseRaster && enabled &&
        coarseTickets != 0u && coarseQueueBytes <= (128ull << 20);
    const bool clusterPageRaster = classifyFine || (hardwareClusterRaster && (settings.clusterPageRaster || packedRasterWork));
    const bool groupedFineRaster = pageWindowRaster || clusterPageRaster;
    const bool fineTicketLOD = settings.fineTicketLOD && gpuLOD && directional && packedRasterWork && !settings.cacheLayering;
    // Orthographic packed mesh groups replace software page clipping with four
    // hardware clip distances; the declared outputs then hold 16 unclipped triangles.
    const bool packedHardwareClip = settings.packedHardwareClip && directional && caps.shaderClipDistance;
    const bool streamCandidateCache = settings.streamCandidateCache && casters.hasStreamCandidateCache &&
        casters.streamed && !casters.displacedGeometry;
    const bool singleScanStreamLOD = settings.singleScanStreamLOD && gpuLOD && casters.streamed;
    const bool parallelStreamLOD = singleScanStreamLOD && settings.parallelStreamLOD && caps.computeSubgroupBallotArithmetic;
    static_assert((1u << kVSMLODStreamClusterShift) % 64u == 0u);
    const bool directBuildGroupLOD = settings.directBuildGroupLOD && gpuLOD && casters.streamed &&
        packedRasterWork && !settings.cacheLayering;
    const bool dirtyPageHierarchy = !singlePage && (settings.dirtyPageHierarchy || instanceBuild);
    if (light.type == VirtualShadowMapLightType::PointFace && settings.filter != VirtualShadowMapFilter::Hard && !deferProjection) {
        log += "Filtered point VSM requires six deferred faces before project().\n";
        return makeError(Error::InvalidArgument);
    }
    const auto direction = light.direction;
    for (size_t index = 0; index < materials.size(); ++index) {
        const auto& material = materials[index];
        if ((material.alphaMode != "OPAQUE" && material.alphaMode != "MASK" && material.alphaMode != "BLEND") ||
            (!alphaTextures.empty() && alphaTextures[index] && material.baseColorTexture.texCoord != 0)) {
            log += "VSM supports opaque/MASK/BLEND caster Coverage with UV0 alpha textures.\n";
            return makeError(Error::Unsupported);
        }
    }
    phase.next("Prepare VSM material programs");
    const auto coverage = MaterialValueProgramSet::create(materials, log);
    if (!coverage) { return makeError(Error::InvalidArgument); }
    phase.next("Promote VSM cache and prepare state");
    auto* frame = RenderFrameContext::from(commands);
    if (settings.cacheEnabled && (!frame || !frame->recording())) {
        log += "Persistent VSM requires a recording RenderFrameContext.\n";
        return makeError(Error::InvalidArgument);
    }
    const uint32_t cancelledCount = uint32_t(resolvePendingCache());
    if (pending_) {
        log += "Previous VSM recording must be submitted or cancelled before recording again.\n";
        return makeError(Error::InvalidArgument);
    }
    if (!settings.cacheEnabled) { cache_.reset(); }
    phase.next("Replace VSM recording state");
    // Commands and returned results retain their backing independently. Release
    // the coordinator's old snapshot before choosing an idle resource slot.
    state_.reset();
    if (!pool_ || pool_->device != &device) {
        pool_ = std::make_shared<ResourcePool>();
        pool_->device = &device;
    }
    const auto poolBefore = pool_->stats;
    const auto completion = frame && frame->recording() ? frame->completion() : GPUCompletionPoint{};
    phase.next("Prepare VSM recording resources");
    auto state = std::make_shared<State>();
    state->receiverView = view;
    state->projectionOrigin = light.position;
    state->pointLightFaceSelection = settings.pointLightFaceSelection;
    state->pool = pool_;
    auto registry = ResourceRegistry::forDevice(device);
    if (!registry) { return std::unexpected(registry.error()); }
    state->registry = *registry;
    uint32_t coarseQueueHandle = UINT32_MAX;
    if (requestPackedCoarseRaster) {
        auto queue = pool_->buffer(ResourcePool::kCoarseRasterQueue, {.size = coarseQueueBytes,
            .structureStride = sizeof(uint32_t), .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::Device},
            commands, completion, ResourcePool::ReuseMode::DeviceSequential);
        auto lease = queue.and_then([&](const auto& buffer) { return state->registry->storageBuffer(*buffer); });
        if (lease) {
            state->resources->coarseRasterQueue = std::move(*queue);
            coarseQueueHandle = lease->shaderIndex();
            state->leases.push_back(*lease);
        } else if (lease.error() != Error::OutOfMemory) {
            return std::unexpected(lease.error());
        }
    }
    const bool packedCoarseRaster = coarseQueueHandle != UINT32_MAX;
    const bool coarseInteriorClip = supportsPackedCoarseRaster && settings.coarseInteriorClip;
    static_assert((1u << kVSMLODStreamClusterShift) % kVSMCoarseRasterSlotsPerTicket == 0u);
    const bool coarseTicketLOD = settings.coarseTicketLOD && supportsPackedCoarseRaster && gpuLOD && casters.streamed && !settings.cacheLayering;
    auto& push = state->push;
    push.receiverGeometry = UINT32_MAX;
    push.physicalPool = UINT32_MAX;
    push.poolFace = poolFace;
    if (sharedPhysicalPool) {
        auto lease = state->registry->storageBuffer(*poolFrame->metadata);
        if (!lease) { return std::unexpected(lease.error()); }
        push.physicalPool = lease->shaderIndex();
        state->leases.push_back(*lease);
        state->resources->physicalPoolStorage = poolFrame->storage;
        state->leases.insert(state->leases.end(), poolFrame->storage->leases.begin(), poolFrame->storage->leases.end());
    }
    state->externalOutput = output != nullptr;
    push.projectionFlags = (output && output->sharedPointLayer ? kVSMSharedPointLayer : 0u) |
        (settings.collectProjectionStatistics ? 0u : kVSMProjectionSkipStatistics) |
        (directional ? packProjectionQualityFlags(settings.normalBias, settings.contactShadowLength) : 0u);
    push.triangleCount = casters.triangleCapacity;
    push.clipmapCount = settings.clipmapCount;
    push.virtualPagesPerAxis = settings.virtualPagesPerAxis;
    push.physicalPagesX = static_cast<uint32_t>(std::ceil(std::sqrt(float(settings.physicalPageCount))));
    push.physicalPagesY = (settings.physicalPageCount + push.physicalPagesX - 1) / push.physicalPagesX;
    if (sharedPhysicalPool) {
        push.physicalPagesX = poolFrame->storage->pagesX;
        push.physicalPagesY = poolFrame->storage->pagesY;
    }
    push.physicalPageCount = settings.physicalPageCount;
    push.pageSize = settings.pageSize;
    push.workCapacity = singlePage ? 0u : settings.maxWorkItems;
    push.batchCount = (push.workCapacity + kDrawBatchSize - 1) / kDrawBatchSize;
    const uint32_t coarseDrawCapacity = packedCoarseRaster ? coarseTickets : casters.triangleCapacity;
    push.coarseBatchCount = uint32_t((uint64_t(coarseDrawCapacity) + kDrawBatchSize - 1u) / kDrawBatchSize);
    push.cancelledCount = cancelledCount;
    push.lightRange = light.range;
    push.lightType = uint32_t(light.type);
    push.projectionFace = light.face;
    push.filterMode = uint32_t(settings.filter);
    if (settings.filter == VirtualShadowMapFilter::SMRT && (directional ? light.angularRadius == 0 : light.sourceRadius == 0)) {
        push.filterMode = uint32_t(VirtualShadowMapFilter::Hard);
    }
    if (settings.filter == VirtualShadowMapFilter::PCF && settings.pcfRadius == 0) {
        push.filterMode = uint32_t(VirtualShadowMapFilter::Hard);
    }
    push.pointFaces = UINT32_MAX;
    if (settings.filter == VirtualShadowMapFilter::PCSS) {
        push.pcfRadius = settings.pcssMaxRadiusTexels;
        push.rayLength = settings.pcssRadiusScale;
        push.rayLengthScale = settings.pcssBlockerConeBias;
        push.maxRayAngle = settings.pcssMinRadiusTexels;
        push.rayCount = settings.pcssBlockerSamples;
        push.samplesPerRay = settings.pcssFilterSamples;
    } else {
        push.pcfRadius = settings.pcfRadius;
        push.rayLength = settings.smrtMaxRayLength;
        push.rayLengthScale = settings.smrtRayLengthScale;
        push.maxRayAngle = settings.smrtMaxRayAngle;
        push.rayCount = settings.smrtRayCount;
        push.samplesPerRay = settings.smrtSamplesPerRay;
    }
    const bool temporalDither = (settings.smrtTemporalSampling && push.filterMode == 2u) ||
        (directional && view.frame[2] != 0u &&
         (push.filterMode == uint32_t(VirtualShadowMapFilter::PCSS) ||
          (push.filterMode != 2u && settings.contactShadowLength > 0.0f)));
    push.samplePhase = temporalDither ? (view.frame[0] & 63u) + 1u : 0u;
    push.sourceRadius = light.sourceRadius;
    push.angularRadius = light.angularRadius;
    // A nonnegative float needs 31 bits. The low bit retains the footprint flag,
    // preserving the original push word for zero bias.
    push.receiverLOD = (std::bit_cast<uint32_t>(settings.resolutionLodBias) << 1u) | uint32_t(settings.receiverFootprint);
    push.lodScreenRayLength = settings.shadowLOD && settings.shadowLODSmartBias && directional && push.filterMode == 0u ?
        settings.shadowLODScreenRayLength : 0.f;
    push.enabled = enabled;
    push.totalPages = settings.clipmapCount * settings.virtualPagesPerAxis * settings.virtualPagesPerAxis + 1;
    total.work("totalPages", push.totalPages);
    state->leases = casters.leases;
    auto geometry = state->registry->storageBuffer(*casters.parameters);
    if (!geometry) { return std::unexpected(geometry.error()); }
    push.geometry = geometry->shaderIndex(); state->leases.push_back(*geometry);
    phase.next("Prepare VSM projections and dirty bounds");
    const float farExtent = directional ? 0.f : localFarExtent(casters.bounds, light);
    const float farMargin = std::max({.01f, light.nearPlane, settings.shadowBias * 2});
    float farPlane = std::max(light.nearPlane * 2, farExtent * (settings.cacheEnabled ? 1.25f : 1.05f) + farMargin);
    if (!directional && !std::isfinite(farPlane)) {
        log += "VSM local projection exceeds the finite depth range.\n";
        return makeError(Error::InvalidArgument);
    }
    auto projections = directional ? makeProjections(casters.bounds, view, direction, settings) :
        makeLocalProjections(light, farPlane, settings);
    // A local coarse page uses the level-zero frustum for changed-bound tests.
    const uint32_t remapLevelCount = std::max(1u, settings.clipmapCount);
    std::vector<std::array<int64_t, 2>> origins(remapLevelCount, {0, 0});
    if (directional) {
        for (uint32_t level = 0; level < remapLevelCount; ++level) {
            const auto& origin = projections[level].originNear;
            origins[level] = {int64_t(origin[0]), int64_t(origin[1])};
        }
    }
    const bool layered = settings.cacheEnabled && settings.cacheLayering;
    const bool staticPageHZB = layered && directional;
    const bool receiverMask = layered && directional &&
        push.filterMode == uint32_t(VirtualShadowMapFilter::SMRT);
    std::array<uint32_t, kVSMMinInstanceTexelsBits + 1> cacheDiagnostics{};
    cacheDiagnostics[kVSMCoarseRasterQueue] = coarseQueueHandle;
    cacheDiagnostics[kVSMMinInstanceTexelsBits] = std::bit_cast<uint32_t>(std::max(settings.minInstanceTexels, 0.0f));
    cacheDiagnostics[50] = UINT32_MAX;
    cacheDiagnostics[kVSMCacheInstanceTable] = casters.instanceTable;
    cacheDiagnostics[kVSMCacheInstanceCount] = static_cast<uint32_t>(casters.states.size());
    auto& reasons = cacheDiagnostics[kVSMCacheReasons];
    if (!settings.cacheEnabled) { reasons |= kVSMCacheReasonCacheDisabled; }
    if (!cache_) { reasons |= kVSMCacheReasonCold; }
    if (settings.forceRedraw) { reasons |= kVSMCacheReasonForceRedraw; }
    if (cache_) {
        if (cache_->device != &device) { reasons |= kVSMCacheReasonDevice; }
        if (!compatibleLight(cache_->light, light) || cache_->enabled != enabled) { reasons |= kVSMCacheReasonLight; }
        if (!compatibleSettings(cache_->settings, settings) || cache_->receiverMask != receiverMask) { reasons |= kVSMCacheReasonSettings; }
        if (cache_->sceneIdentity != casters.sceneIdentity) { reasons |= kVSMCacheReasonScene; }
        if (cache_->geometryRevision != casters.geometryRevision) { reasons |= kVSMCacheReasonGeometryPublication; }
        if (cache_->texturePublicationRevision != casters.texturePublicationRevision) { reasons |= kVSMCacheReasonTexturePublication; }
        if (cache_->tessellationKey != casters.tessellationKey) { reasons |= kVSMCacheReasonTessellation; }
        if (cache_->settings.cacheLayering != settings.cacheLayering) { reasons |= kVSMCacheReasonLayerMode; }
        if (bool(cache_->lodSelection) != gpuLOD) { reasons |= kVSMCacheReasonSettings; }
    }
    bool reuse = cache_ && cache_->receiverMask == receiverMask && cache_->settings.cacheLayering == settings.cacheLayering && cache_->device == &device && compatibleLight(cache_->light, light) && cache_->enabled == enabled &&
        compatibleSettings(cache_->settings, settings) && cache_->sceneIdentity == casters.sceneIdentity &&
        cache_->dependencyKey == casters.dependencyKey &&
        bool(cache_->lodSelection) == gpuLOD;
    bool inactiveSnapshot = false;
    if (reuse && sharedPhysicalPool) {
        const auto& previous = physicalPool->impl_->committed;
        const bool latest = previous && cache_->poolSerial == previous->allocationSerial;
        const bool recent = frame->frameIndex() - cache_->recordedFrame <= uint64_t(settings.maxLightCacheAge) + 1u;
        reuse = cache_->physicalPoolStorage.lock() == poolFrame->storage && (settings.maxLightCacheAge ? recent : latest);
        inactiveSnapshot = !latest;
    } else if (reuse) {
        reuse = cache_->poolSerial == 0;
    }
    const bool compatibleCache = reuse;
    if (reuse && directional && casters.bounds.valid) {
        const auto [low, high] = projectedBounds(casters.bounds, cache_->projections.back());
        const float xyMargin = 2.f / settings.pageSize;
        const float zMargin = cache_->projections.back().metric[2];
        reuse = low[0] > -1 + xyMargin && high[0] < 1 - xyMargin &&
            low[1] > -1 + xyMargin && high[1] < 1 - xyMargin && low[2] > zMargin && high[2] < 1 - zMargin;
    } else if (reuse && !directional) {
        reuse = farExtent + farMargin <= cache_->farPlane;
    }
    if (compatibleCache && !reuse) { reasons |= kVSMCacheReasonProjectionRange; }
    const bool restoreInactive = reuse && inactiveSnapshot;
    if (restoreInactive) {
        auto assignmentLease = state->registry->storageBuffer(*physicalPool->impl_->committed->history);
        if (!assignmentLease) { return std::unexpected(assignmentLease.error()); }
        cacheDiagnostics[kVSMCachePreviousSlotAssignments] = assignmentLease->shaderIndex();
        cacheDiagnostics[kVSMCachePoolSerialLow] = uint32_t(cache_->poolSerial);
        cacheDiagnostics[kVSMCachePoolSerialHigh] = uint32_t(cache_->poolSerial >> 32u);
        state->leases.push_back(*assignmentLease);
    }
    const uint64_t cacheFrame = reuse ? cache_->cacheFrame + 1u : 1u;
    std::span<const scene::Bounds> dirtyBounds;
    std::vector<scene::Bounds> staticDirtyBounds, mergeBounds;
    CasterChangeContext localChanges;
    size_t comparedCasterStates = 0;
    bool reusedCasterChanges = false;
    std::vector<Cache::DynamicCaster> dynamic;
    std::vector<uint64_t> dynamicCasters, demotedCasters;
    std::vector<std::array<uint32_t, 2>> mergeTriangleRanges;
    // A retained resident cut owns immutable geometry, authored keys and bounds.
    // A different upload (including a changed cut) must compare both snapshots.
    const bool unchangedCasters = reuse && casters.owner && cache_->casterOwner.lock() == casters.owner;
    const auto trackDynamic = [&](size_t index, uint64_t lastChanged) {
        const auto& caster = casters.states[index];
        if (settings.framesStaticThreshold != 0 && cacheFrame - lastChanged >= settings.framesStaticThreshold) {
            demotedCasters.push_back(caster.id);
            mergeBounds.push_back(caster.bounds);
            mergeTriangleRanges.push_back({caster.triangleFirst, caster.triangleCount});
        } else {
            dynamic.push_back({index, lastChanged});
            dynamicCasters.push_back(caster.id);
        }
    };
    if (reuse) {
        if (!directional) {
            projections = cache_->projections;
            farPlane = cache_->farPlane;
        }
        for (size_t index = 0; index < projections.size(); ++index) {
            projections[index].rowZ = cache_->projections[index].rowZ;
            projections[index].metric[2] = cache_->projections[index].metric[2];
        }
        projections.back() = cache_->projections.back();
        if (unchangedCasters) {
            for (const auto& caster : cache_->dynamic) { trackDynamic(caster.index, caster.lastChanged); }
        } else {
            auto& diffs = casterChangeContext ? casterChangeContext->diffs : localChanges.diffs;
            const auto [found, inserted] = diffs.try_emplace(cache_->casters.get(), *cache_->casters, casters.states, layered);
            const auto& diff = found->second;
            reusedCasterChanges = !inserted;
            comparedCasterStates = inserted ? casters.states.size() : 0;
            dirtyBounds = diff.dirtyBounds;
            const auto& previous = *cache_->casters;
            size_t dynamicIndex = 0;
            // Unchanged dynamic casters still age and may have shifted indices.
            // Interleave them with sparse edits to keep layer IDs sorted.
            const auto retainDynamicBefore = [&](size_t limit) {
                while (dynamicIndex < cache_->dynamic.size() && cache_->dynamic[dynamicIndex].index < limit) {
                    const auto& caster = cache_->dynamic[dynamicIndex++];
                    trackDynamic(diff.currentForPrevious[caster.index], caster.lastChanged);
                }
            };
            for (const auto& change : diff.changes) {
                if (change.previous == CasterChangeContext::kMissingCaster) {
                    ++cacheDiagnostics[kVSMCacheAddedCasters];
                    if (layered) { staticDirtyBounds.push_back(casters.states[change.current].bounds); }
                    continue;
                }
                retainDynamicBefore(change.previous);
                const bool wasDynamic = dynamicIndex < cache_->dynamic.size() &&
                    cache_->dynamic[dynamicIndex].index == change.previous;
                uint64_t lastChanged = wasDynamic ? cache_->dynamic[dynamicIndex++].lastChanged : 0u;
                const auto& old = previous[change.previous];
                if (change.current == CasterChangeContext::kMissingCaster) {
                    ++cacheDiagnostics[kVSMCacheRemovedCasters];
                    if (layered && !wasDynamic) { staticDirtyBounds.push_back(old.bounds); }
                    continue;
                }
                if (change.texture) { reasons |= kVSMCacheReasonTexturePublication; }
                if (change.tessellation) { reasons |= kVSMCacheReasonTessellation; }
                cacheDiagnostics[kVSMCacheLODChangedCasters] += change.lod;
                if (change.content) {
                    ++cacheDiagnostics[kVSMCacheChangedCasters];
                    cacheDiagnostics[kVSMCacheTransformChanges] += change.transform;
                    cacheDiagnostics[kVSMCacheMaterialChanges] += change.material;
                    if (layered && lastChanged == 0) {
                        staticDirtyBounds.push_back(old.bounds);
                        ++cacheDiagnostics[kVSMCachePromotedCasters];
                    }
                    if (layered) { lastChanged = cacheFrame; }
                } else {
                    if (layered && lastChanged == 0) {
                        staticDirtyBounds.push_back(old.bounds);
                        staticDirtyBounds.push_back(casters.states[change.current].bounds);
                    }
                    if (lastChanged != 0) { lastChanged = cacheFrame; }
                }
                if (lastChanged != 0) { trackDynamic(change.current, lastChanged); }
            }
            retainDynamicBefore(previous.size());
        }
        state->previous = cache_;
        if (auto r = addCommandDependency(commands, cache_->completion); !r) { return std::unexpected(r.error()); }
        auto lease = state->registry->storageBuffer(*cache_->pages);
        if (!lease) { return std::unexpected(lease.error()); }
        push.previousPages = lease->shaderIndex(); state->leases.push_back(*lease);
    }
    const bool mergeStatic = !demotedCasters.empty() && !settings.forceRedraw;
    const bool trackWorldMapping = trackWorldSnapshot && enabled && directional && sharedPhysicalPool &&
        settings.cacheEnabled && !layered && !receiverMask && !hierarchyHZB;
    // Reuse keeps the same pool storage. Its latest submitted snapshot owns the
    // preceding physical pages, and Finalize can compare ordinal-for-ordinal.
    if (trackWorldMapping && reuse && !inactiveSnapshot && !settings.forceRedraw && cache_->worldSnapshotToken != 0 &&
        std::memcmp(projections.data(), cache_->projections.data(), projections.size() * sizeof(ShadowProjection)) == 0) {
        state->previousWorldSnapshotToken = cache_->worldSnapshotToken;
    }
    push.cacheMode = (reuse ? 1u : 8u) | (settings.cacheEnabled ? 2u : 0u) | (settings.forceRedraw ? 4u : 0u) |
        (layered ? 16u : 0u) | (mergeStatic ? 32u : 0u) | (restoreInactive ? kVSMCacheRestoreInactive : 0u) |
        (state->previousWorldSnapshotToken != 0 ? kVSMCompareWorldMapping : 0u);
    push.cacheEpoch = reuse ? cache_->epoch : (cache_ ? cache_->epoch + 1 : 1);
    push.dirtyBoundsCount = static_cast<uint32_t>(dirtyBounds.size());
    total.work("reuse", reuse);
    phase.work("comparedCasterStates", comparedCasterStates);
    phase.work("reusedCasterChanges", reusedCasterChanges);
    phase.work("dirtyBounds", dirtyBounds.size());
    phase.work("demotedCasters", demotedCasters.size());
    phase.next("Build VSM page remapping");
    // Upload each changed world bound once per layer. The GPU emits compact
    // per-level rectangle lists into a disjoint, uninitialized buffer tail.
    std::vector<std::array<uint32_t, 4>> pageChanges;
    std::vector<uint32_t> rectangleHeaders;
    uint64_t rectangleCapacity = 0;
    const auto appendRemap = [&](std::span<const scene::Bounds> changedBounds) {
        const uint32_t base = uint32_t(pageChanges.size());
        pageChanges.resize(pageChanges.size() + remapLevelCount + 1);
        const auto boundBase = uint32_t(pageChanges.size());
        pageChanges[base + remapLevelCount] = {boundBase, uint32_t(changedBounds.size()), 0u, 0u};
        for (const auto& bound : changedBounds) {
            pageChanges.push_back({std::bit_cast<uint32_t>(bound.min.x), std::bit_cast<uint32_t>(bound.min.y),
                std::bit_cast<uint32_t>(bound.min.z), uint32_t(bound.valid)});
            pageChanges.push_back({std::bit_cast<uint32_t>(bound.max.x), std::bit_cast<uint32_t>(bound.max.y),
                std::bit_cast<uint32_t>(bound.max.z), 0u});
        }
        if (reuse) {
            for (uint32_t level = 0; level < remapLevelCount; ++level) {
                const int64_t axis = projections[level].page[1];
                const auto dx = origins[level][0] - cache_->origins[level][0];
                const auto dy = origins[level][1] - cache_->origins[level][1];
                const auto offsetX = int32_t(std::clamp(dx, -axis, axis));
                const auto offsetY = int32_t(std::clamp(dy, -axis, axis));
                pageChanges[base + level] = {uint32_t(offsetX), uint32_t(offsetY), 0u, 0u};
                if (changedBounds.empty() || std::abs(offsetX) == axis || std::abs(offsetY) == axis || settings.forceRedraw) { continue; }
                rectangleHeaders.push_back(base + level);
                pageChanges[base + level][2] = uint32_t(rectangleCapacity);
                rectangleCapacity += changedBounds.size();
            }
        }
        return base;
    };
    appendRemap(dirtyBounds);
    const uint32_t staticRemapBase = layered ? appendRemap(staticDirtyBounds) : 0u;
    if (mergeStatic) { cacheDiagnostics[kVSMCacheMergeRemap] = appendRemap(mergeBounds); }
    cacheDiagnostics[kVSMCacheLayered] = layered;
    cacheDiagnostics[kVSMCacheReused] = reuse;
    cacheDiagnostics[kVSMCacheDirtyBounds] = uint32_t(dirtyBounds.size());
    cacheDiagnostics[kVSMCacheStaticDirtyBounds] = layered ? uint32_t(staticDirtyBounds.size()) : 0u;
    cacheDiagnostics[kVSMCacheCancelledRecordings] = cancelledCount;
    cacheDiagnostics[kVSMCacheRasterWorkAvailable] = layered && settings.collectGPUWork;
    cacheDiagnostics[kVSMCacheDynamicCasters] = uint32_t(dynamicCasters.size());
    cacheDiagnostics[kVSMCacheStaticCasters] = uint32_t(casters.states.size() - dynamicCasters.size());
    cacheDiagnostics[35] = uint32_t(staticDirtyBounds.size());
    cacheDiagnostics[36] = staticRemapBase;
    cacheDiagnostics[39] = pageChanges[remapLevelCount][0];
    if (mergeStatic) {
        // Build and coarse raster use original 64-slot cluster identities. Distinct
        // casters can share a cluster, including under the selected shadow LOD.
        std::ranges::sort(mergeTriangleRanges);
        const size_t base = pageChanges.size();
        for (const auto& [first, count] : mergeTriangleRanges) {
            const uint32_t end = first + count;
            for (uint32_t triangle = first; triangle < end;) {
                const uint32_t lane = triangle & 63u;
                const uint32_t clusterFirst = triangle - lane;
                const uint32_t length = std::min(64u - lane, end - triangle);
                const uint64_t mask = (UINT64_MAX >> (64u - length)) << lane;
                if (pageChanges.size() == base || pageChanges.back()[0] != clusterFirst) {
                    pageChanges.push_back({clusterFirst, 0u, 0u, 0u});
                }
                pageChanges.back()[1] |= uint32_t(mask);
                pageChanges.back()[2] |= uint32_t(mask >> 32u);
                triangle += length;
            }
        }
        cacheDiagnostics[kVSMCacheMergeClustersBase] = uint32_t(base);
        cacheDiagnostics[kVSMCacheMergeClusterCount] = uint32_t(pageChanges.size() - base);
    }
    if (rectangleCapacity + pageChanges.size() > UINT32_MAX) {
        log += "VSM invalidation rectangle capacity exceeds the GPU address range.\n";
        return makeError(Error::InvalidArgument);
    }
    for (const auto header : rectangleHeaders) { pageChanges[header][2] += uint32_t(pageChanges.size()); }
    const uint64_t remapUploadBytes = pageChanges.size() * sizeof(pageChanges[0]);
    phase.work("remapBytes", remapUploadBytes);
    phase.work("denseRemapBytes", uint64_t(push.totalPages) * 8);
    phase.work("remapLevels", settings.clipmapCount);
    phase.work("rectangleCapacity", rectangleCapacity);
    phase.next("Prepare VSM materials and alpha leases");
    std::vector<ShadowMaterial> gpuMaterials;
    for (size_t index = 0; index < materials.size(); ++index) {
        const auto& material = materials[index];
        uint32_t alpha = UINT32_MAX;
        if (!alphaTextures.empty() && alphaTextures[index]) {
            auto lease = state->registry->sampledImage(*alphaTextures[index]);
            if (!lease) { return std::unexpected(lease.error()); }
            alpha = lease->shaderIndex(); state->leases.push_back(*lease);
        }
        const auto& transform = material.baseColorTexture.uvTransform;
        const float alphaModeCode = material.alphaMode == "BLEND" ? 2.f : (material.alphaMode == "MASK" ? 1.f : 0.f);
        gpuMaterials.push_back({{material.baseColorFactor.w, material.alphaCutoff, alphaModeCode, material.thinFabricDenier},
            {alpha, material.doubleSided ? 1u : 0u, 0, 0},
            {transform[0], transform[1], transform[2], 0}, {transform[3], transform[4], transform[5], 0}});
    }
    const uint32_t allocationBlocks = (push.totalPages + 255u) / 256u;
    const uint64_t allocationWords = uint64_t(push.physicalPageCount) * 2 + push.totalPages + allocationBlocks;
    // Append after owner/rank/block/candidate scratch. No allocation reader
    // aliases these words while Admit and Assign publish the dirty-page mask.
    const uint32_t clusterPageBitsetWords = (push.totalPages + 31u) / 32u;
    const uint32_t receiverMaskWords = receiverMask ? push.totalPages * 2u : 0u;
    const uint32_t hierarchyAxis = std::bit_ceil(push.virtualPagesPerAxis);
    const uint32_t hierarchyWords = dirtyPageHierarchy ?
        push.clipmapCount * (4u + (hierarchyAxis * hierarchyAxis - 1u) / 3u) : 0u;
    const uint32_t clusterCapacity = push.triangleCount / 64u + (push.triangleCount % 64u != 0u ? 1u : 0u);
    const uint32_t visibilityBatches = staticPageHZB && enabled &&
        cacheDiagnostics[kVSMCacheDynamicCasters] && cacheDiagnostics[kVSMCacheStaticCasters] ?
        (clusterCapacity + kDrawBatchSize - 1u) / kDrawBatchSize : 0u;
    // Splitting an original cluster at each instance boundary adds at most one
    // ticket per boundary. Every ticket owns at least one distinct triangle slot.
    const uint64_t candidateCapacity = instanceBuild ?
        std::min<uint64_t>(push.triangleCount, uint64_t(clusterCapacity) + casters.states.size()) : clusterCapacity;
    const uint32_t compactBatches = compactBuild ? static_cast<uint32_t>((candidateCapacity + kDrawBatchSize - 1) / kDrawBatchSize) : 0u;
    const uint64_t compactWords = compactBuild ? 1u + candidateCapacity * 2u : 0u;
    const uint64_t compactArgumentOffset = uint64_t(push.batchCount + push.coarseBatchCount) * 12u;
    const uint32_t mergeDrawOffset = push.batchCount + push.coarseBatchCount + compactBatches;
    const uint32_t clearDrawOffset = mergeDrawOffset + (mergeStatic ? push.batchCount + push.coarseBatchCount : 0u);
    const uint32_t hybridDrawOffset = clearDrawOffset + uint32_t(clusterPageRaster);
    cacheDiagnostics[kVSMCacheMergeDrawOffset] = mergeDrawOffset;
    // The original range is the allocator/cache ownership table. Projection
    // mappings are rebuilt into a disjoint tail after Finalize publishes validity.
    const uint64_t validReceiverMaskBytes = receiverMask ? ((uint64_t(push.totalPages) + 1u) / 2u) * 16u : 0u;
    // uint2(physicalSlot, lastRequestedFrame) in oldest-first order. Place this at
    // the end of the actual pooled page buffer; cached and current sizes can differ.
    const uint64_t physicalHistoryBytes = settings.cacheEnabled && !sharedPhysicalPool ? ((push.physicalPageCount + 1u) / 2u) * 16u : 0u;
    // Both layers reuse the compact HW list. Hybrid entries also store their
    // lane mask. History-occluded tickets use a separate single-word list.
    const uint32_t indexLists = uint32_t(classifyFine) + uint32_t(clusterHybridRaster) + uint32_t(twoPassHZB);
    const uint32_t maxHZBPages = twoPassHZB ? std::min(push.totalPages - 1u, push.physicalPageCount) : 0u;
    const uint32_t hzbPageBatches = (maxHZBPages + kDrawBatchSize - 1u) / kDrawBatchSize;
    const uint32_t instanceCount = cacheDiagnostics[kVSMCacheInstanceCount];
    const uint32_t hierarchyHZBBatches = hierarchyHZB ? (instanceCount + kDrawBatchSize - 1u) / kDrawBatchSize : 0u;
    const uint64_t indexWords = uint64_t(push.workCapacity) * indexLists + 2u * maxHZBPages;
    const uint64_t indexBytes = ((indexWords + 3u) / 4u) * 16u;
    const uint64_t workBytes = pageWindowRaster ? windowBytes :
        clusterPageRaster ? (uint64_t(push.workCapacity) + 1u) * 16u + indexBytes : uint64_t(std::max(push.workCapacity, 1u)) * 8u;
    const uint32_t argumentBatches = hybridDrawOffset + (twoPassHZB ? 6u : clusterHybridRaster ? 2u : 0u) * push.batchCount +
        2u * hzbPageBatches + hierarchyHZBBatches;
    const uint64_t sizes[]{gpuMaterials.size() * sizeof(ShadowMaterial), uint64_t(push.totalPages) * 32u + validReceiverMaskBytes + physicalHistoryBytes,
        coverage->inputBytes().size(), workBytes, 128 + (settings.collectGPUWork ?
            kVirtualShadowMapWorkloadSize + kVirtualShadowMapBuildDiagnosticSize : 0u) +
            (settings.collectReceiverCoverage ? uint64_t(view.current.viewport[1]) * uint64_t(view.current.viewport[2]) *
                kVSMReceiverCoverageRecordWords * sizeof(uint32_t) : 0u),
        projections.size() * sizeof(ShadowProjection), sizeof(ViewConstants),
        uint64_t(std::max(1u, argumentBatches)) * 12u,
        remapUploadBytes + rectangleCapacity * sizeof(pageChanges[0]), (allocationWords + clusterPageBitsetWords + receiverMaskWords + hierarchyWords + compactWords) * sizeof(uint32_t)};
    const uint32_t strides[]{64, 16, 4, groupedFineRaster ? 16u : 8u, 4, 112, sizeof(ViewConstants), 4, 16, 4};
    const void* data[]{gpuMaterials.data(), nullptr, coverage->inputBytes().data(), nullptr, nullptr, projections.data(), &view, nullptr,
        pageChanges.data(), nullptr};
    uint32_t* indices[]{&push.materials, &push.pages, &push.coverageInputs, &push.workItems,
        &push.statistics, &push.projections, &push.view, &push.arguments, &push.reuse, &push.owners};
    phase.next("Prepare VSM buffers");
    constexpr const char* bufferPhases[]{"Create VSM buffers", "Upload VSM buffers", "Acquire VSM buffer descriptors"};
    CPUProfileRecorder bufferProfile;
    uint64_t bufferBytes = 0, hostUploadBytes = 0, hostUploadBuffers = 0;
    for (size_t index = 0; index < state->resources->buffers.size(); ++index) {
        bufferBytes += sizes[index];
        const uint64_t uploadBytes = index == 8 ? remapUploadBytes : sizes[index];
        if (data[index]) { hostUploadBytes += uploadBytes; ++hostUploadBuffers; }
        CPUProfileScope bufferPhase(profiler ? &bufferProfile : nullptr, bufferPhases[0]);
        const auto reuseMode = data[index] ? ResourcePool::ReuseMode::HostComplete :
            index == 1 ? ResourcePool::ReuseMode::DevicePingPong : ResourcePool::ReuseMode::DeviceSequential;
        const Buffer* exclude = index == 1 && reuse ? cache_->pages.get() : nullptr;
        auto buffer = pool_->buffer(index, {.size = sizes[index], .structureStride = strides[index],
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource |
                (index == 7 ? BufferUsageBits::Indirect : BufferUsageBits::None),
            .memoryLocation = data[index] ? MemoryLocation::HostUpload : MemoryLocation::Device},
            commands, completion, reuseMode, exclude);
        if (!buffer) { return std::unexpected(buffer.error()); }
        state->resources->buffers[index] = std::move(*buffer);
        bufferPhase.next(bufferPhases[1]);
        if (data[index]) {
            void* mapped = state->resources->buffers[index]->map();
            if (!mapped) { return makeError(Error::Failure); }
            std::memcpy(mapped, data[index], uploadBytes);
            state->resources->buffers[index]->flush({0, uploadBytes}); state->resources->buffers[index]->unmap();
        }
        bufferPhase.next(bufferPhases[2]);
        auto lease = state->registry->storageBuffer(*state->resources->buffers[index]);
        if (!lease) { return std::unexpected(lease.error()); }
        *indices[index] = lease->shaderIndex(); state->leases.push_back(*lease);
    }
    if (profiler) {
        // Each buffer records the same three ordered phases. Publish their
        // sums so multiple light faces fit the graph's CPU section capacity.
        // Thread diagnostics belong to the enclosing uninterrupted scope.
        std::array<double, 3> milliseconds{};
        for (size_t index = 0; index < bufferProfile.sections.size(); ++index) {
            milliseconds[index % milliseconds.size()] += bufferProfile.sections[index].cpuMilliseconds;
        }
        for (size_t index = 0; index < milliseconds.size(); ++index) {
            profiler->sections.push_back({.name = bufferPhases[index], .parent = profiler->parent,
                .cpuMilliseconds = milliseconds[index], .cpuOnly = true});
        }
    }
    phase.work("buffers", state->resources->buffers.size());
    phase.work("bufferBytes", bufferBytes);
    phase.work("hostUploadBuffers", hostUploadBuffers);
    phase.work("hostUploadBytes", hostUploadBytes);
    phase.work("deviceBuffers", state->resources->buffers.size() - hostUploadBuffers);
    phase.work("deviceBytes", bufferBytes - hostUploadBytes);
    phase.work("uploadBytes", hostUploadBytes);
    phase.work("bufferCreates", pool_->stats.bufferCreates - poolBefore.bufferCreates);
    phase.work("bufferReuses", pool_->stats.bufferReuses - poolBefore.bufferReuses);
    phase.work("bufferEvictions", pool_->stats.bufferEvictions - poolBefore.bufferEvictions);
    total.work("bufferBytes", bufferBytes);
    phase.next("Prepare VSM textures and descriptors");
    const uint32_t width = static_cast<uint32_t>(view.current.viewport[1]), height = static_cast<uint32_t>(view.current.viewport[2]);
    const Format formats[]{Format::D32Sfloat, Format::R8Unorm, Format::RGBA8Unorm};
    uint32_t* textureIndices[]{&push.atlas, &push.shadow, &push.debug};
    for (size_t index = 0; index < 3; ++index) {
        const uint32_t textureWidth = index == 0 ? push.physicalPagesX * push.pageSize : width;
        const uint32_t textureHeight = index == 0 ? push.physicalPagesY * push.pageSize : height;
        // Cache hits bypass texture acquisition. Still retire obsolete extents
        // once their GPU work and readers finish, so shrinking a page budget
        // does not retain the previous large atlas indefinitely.
        pool_->pruneObsoleteTextures(index, [&](const auto& entry) {
            const auto& desc = entry.resource.texture->desc();
            return (index != 0 && output) || desc.width != textureWidth || desc.height != textureHeight;
        });
        if (index != 0 && output) {
            auto* target = index == 1 ? output->shadow : output->debug;
            if (index == 2 && !target) {
                pool_->externalViews[1].reset();
                push.debug = UINT32_MAX;
                continue;
            }
            if (!target || target->desc().format != formats[index] || target->desc().width != width ||
                target->desc().height != height || output->layer >= target->desc().layerCount ||
                !hasFlag(target->desc().usage, TextureUsageBits::Storage)) {
                log += "VSM projection target must be a matching storage texture layer.\n";
                return makeError(Error::InvalidArgument);
            }
            state->outputTextures[index - 1] = target;
            auto& cached = pool_->externalViews[index - 1];
            if (!cached || cached->retainTexture() != target->retainAllocation() || cached->desc().range.baseLayer != output->layer) {
                auto textureView = device.createTextureView(*target, {.format = formats[index], .range = {.baseLayer = output->layer}});
                if (!textureView) { return std::unexpected(textureView.error()); }
                cached = std::move(*textureView);
                ++pool_->stats.viewCreates;
            }
            state->resources->views[index] = cached;
        } else if (index == 0 && sharedPhysicalPool) {
            state->resources->textures[index] = poolFrame->storage->atlas->texture;
            state->resources->views[index] = poolFrame->storage->atlas->view;
        } else if (index == 0 && reuse) {
            state->resources->textures[index] = cache_->atlas->texture;
            state->resources->views[index] = cache_->atlas->view;
        } else {
            auto texture = pool_->texture(index, {.usage = TextureUsageBits::Sampled | TextureUsageBits::TransferSource |
                (index == 0 ? TextureUsageBits::DepthStencilAttachment : TextureUsageBits::Storage),
                .format = formats[index], .width = textureWidth, .height = textureHeight}, commands, completion, push.pageSize);
            if (!texture) { return std::unexpected(texture.error()); }
            state->resources->textures[index] = std::move(texture->texture);
            state->resources->views[index] = std::move(texture->view);
        }
        if (index != 0 && !output) { state->outputTextures[index - 1] = state->resources->textures[index].get(); }
        auto lease = index == 0 ? state->registry->sampledImage(*state->resources->views[index]) : state->registry->storageImage(*state->resources->views[index]);
        if (!lease) { return std::unexpected(lease.error()); }
        *textureIndices[index] = lease->shaderIndex(); state->leases.push_back(*lease);
    }
    // Static atlases obey the same completion/reader retirement rule as the composite atlas.
    // Run this on cache hits and after disabling layering, not only on pool acquisition.
    pool_->pruneObsoleteTextures(3, [&](const auto& entry) {
        const auto& desc = entry.resource.texture->desc();
        return !layered || desc.width != push.physicalPagesX * push.pageSize ||
            desc.height != push.physicalPagesY * push.pageSize;
    });
    if (layered) {
        if (sharedPhysicalPool) {
            state->resources->staticAtlas = poolFrame->storage->staticAtlas;
        } else if (reuse) {
            state->resources->staticAtlas = cache_->staticAtlas;
        } else {
            auto atlas = pool_->texture(3, {.usage = TextureUsageBits::Sampled | TextureUsageBits::TransferSource |
                TextureUsageBits::DepthStencilAttachment, .format = Format::D32Sfloat,
                .width = push.physicalPagesX * push.pageSize, .height = push.physicalPagesY * push.pageSize}, commands, completion, push.pageSize);
            if (!atlas) { return std::unexpected(atlas.error()); }
            state->resources->staticAtlas = std::make_shared<ShadowAtlas>(std::move(*atlas));
        }
        auto atlasLease = state->registry->sampledImage(*state->resources->staticAtlas->view);
        if (!atlasLease) { return std::unexpected(atlasLease.error()); }
        cacheDiagnostics[32] = atlasLease->shaderIndex(); state->leases.push_back(*atlasLease);
        CPUProfileScope layerProfile(profiler, "Prepare VSM caster layers");
        std::array<uint64_t, 2> layerCreates{}, layerUploads{};
        for (size_t group = 0; group < (mergeStatic ? 2u : 1u); ++group) {
            const bool merge = group == 1;
            const size_t firstSlot = ResourcePool::kCasterLayerBufferFirst + group * VirtualShadowMapCasterLayerBindings::kBufferCount;
            const auto acquireUpload = [&](size_t index, const BufferDesc& desc) {
                const auto before = pool_->stats.bufferCreates;
                auto buffer = pool_->buffer(firstSlot + index, desc, commands, completion, ResourcePool::ReuseMode::HostComplete);
                layerCreates[index != 0] += pool_->stats.bufferCreates - before;
                ++layerUploads[index != 0];
                return buffer;
            };
            auto bindings = pool_->casterLayerCaches[group].prepare(*state->registry, casters,
                merge ? demotedCasters : dynamicCasters, merge, acquireUpload);
            if (!bindings) { return std::unexpected(bindings.error()); }
            const auto& leases = (*bindings)->leases;
            cacheDiagnostics[merge ? kVSMCacheMergeGeometry : 33u] = leases[1].shaderIndex();
            if (!merge) { cacheDiagnostics[34] = leases[2].shaderIndex(); }
            state->leases.insert(state->leases.end(), leases.begin(), leases.begin() + (merge ? 2 : 3));
            state->resources->casterLayers[group] = std::move(*bindings);
        }
        if (!mergeStatic) { pool_->casterLayerCaches[1] = {}; }
        layerProfile.work("casterLayerMaskCreates", layerCreates[0]);
        layerProfile.work("casterLayerParameterCreates", layerCreates[1]);
        layerProfile.work("casterLayerMaskUploads", layerUploads[0]);
        layerProfile.work("casterLayerParameterUploads", layerUploads[1]);
    } else {
        pool_->casterLayerCaches = {};
    }
    if (staticPageHZB) {
        if (sharedPhysicalPool) {
            state->resources->staticHZB = poolFrame->storage->hzbTable;
        } else if (reuse) {
            // Compatible layered directional snapshots always own the pyramid;
            // it is allocated before the cache snapshot is published.
            state->resources->staticHZB = cache_->staticHZB;
        } else {
            const uint32_t wordsPerPage = std::max(1u, (push.pageSize * push.pageSize - 1u) / 3u);
            auto pyramid = device.createBuffer({.size = uint64_t(push.physicalPageCount) * wordsPerPage * sizeof(float),
                .structureStride = sizeof(float), .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::Device});
            if (!pyramid) { return std::unexpected(pyramid.error()); }
            state->resources->staticHZB = std::move(*pyramid);
        }
        // Finalize writes the HZB job count/list. Propagate publishes its 2D
        // dispatch, followed by disjoint cluster-visibility indirect arguments.
        auto jobs = pool_->buffer(15, {.size = uint64_t(6u + push.physicalPageCount + visibilityBatches * 3u) * sizeof(uint32_t), .structureStride = 4,
            .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect, .memoryLocation = MemoryLocation::Device},
            commands, completion, ResourcePool::ReuseMode::DeviceSequential);
        if (!jobs) { return std::unexpected(jobs.error()); }
        state->resources->staticHZBJobs = *jobs;
        auto pyramidLease = state->registry->storageBuffer(*state->resources->staticHZB);
        if (!pyramidLease) { return std::unexpected(pyramidLease.error()); }
        auto jobsLease = state->registry->storageBuffer(**jobs);
        if (!jobsLease) { return std::unexpected(jobsLease.error()); }
        cacheDiagnostics[37] = pyramidLease->shaderIndex(); state->leases.push_back(*pyramidLease);
        cacheDiagnostics[38] = jobsLease->shaderIndex(); state->leases.push_back(*jobsLease);
        cacheDiagnostics[40] = UINT32_MAX;
        if (visibilityBatches) {
            auto masks = pool_->buffer(16, {.size = uint64_t(clusterCapacity) * sizeof(uint32_t), .structureStride = 4,
                .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::Device},
                commands, completion, ResourcePool::ReuseMode::DeviceSequential);
            if (!masks) { return std::unexpected(masks.error()); }
            state->resources->clusterVisibility = *masks;
            auto maskLease = state->registry->storageBuffer(**masks);
            if (!maskLease) { return std::unexpected(maskLease.error()); }
            cacheDiagnostics[40] = maskLease->shaderIndex(); state->leases.push_back(*maskLease);
        }
    }
    bool reuseLODSelection = false;
    bool packedViewLOD = false;
    uint32_t lodDispatchInstances = 0u;
    const uint32_t currentPageTableSerial = gpuLOD ? casters.gpuLOD->pageTableMutationSerial : 0u;
    const bool currentRequestsEnabled = gpuLOD && casters.gpuLOD->context.requestsEnabled != 0u;
    if (gpuLOD) {
        state->resources->gpuLOD = casters.gpuLOD;
        auto context = casters.gpuLOD->context;
        context.viewCount = push.clipmapCount + 1;
        context.maxErrorTexels = settings.shadowLODErrorTexels;
        context.maxWorldError = 0.5f * settings.shadowBias;
        context.worldErrorTexels = directional ? settings.shadowLODWorldErrorTexels : 0.f;
        context.fineWorldErrorTexels = directional ? settings.shadowLODFineWorldErrorTexels : 0.f;
        const bool collectLODStats = settings.collectLODStatistics;
        packedViewLOD = !collectLODStats && parallelStreamLOD && singleScanStreamLOD &&
            casters.gpuLOD->maxGroupCount <= 32u && context.viewCount <= 32u && caps.subgroupSize >= 32u;
        context.packedViewMask = packedViewLOD ? 1u : 0u;
        context.previousValid = reuse && cache_->lodSelection &&
            cache_->lodLayoutKey == casters.gpuLOD->layoutKey &&
            cache_->lodPackedViewMask == packedViewLOD;
        context.previous = UINT32_MAX;
        const bool projectionsUnchanged = reuse &&
            cache_->projections.size() == projections.size() &&
            std::memcmp(cache_->projections.data(), projections.data(),
                projections.size() * sizeof(ShadowProjection)) == 0;
        context.alwaysSelectedClusterBase = casters.gpuLOD->dynamicClusterCount;
        lodDispatchInstances = (!collectLODStats && context.previousValid)
            ? casters.gpuLOD->dynamicInstanceCount : context.instanceCount;
        context.dispatchInstanceCount = lodDispatchInstances;
        reuseLODSelection = context.previousValid && unchangedCasters && projectionsUnchanged &&
            (!collectLODStats || cache_->lodStatistics) &&
            cache_->lodPageTableSerial == currentPageTableSerial &&
            cache_->lodRequestsEnabled == currentRequestsEnabled &&
            cache_->settings.shadowLODErrorTexels == settings.shadowLODErrorTexels &&
            cache_->settings.shadowLODWorldErrorTexels == settings.shadowLODWorldErrorTexels &&
            cache_->settings.shadowLODFineWorldErrorTexels == settings.shadowLODFineWorldErrorTexels &&
            (!currentRequestsEnabled || !casters.gpuLOD->stream ||
                (cache_->lodPageRequests && cache_->lodPageCount == casters.gpuLOD->pageCount &&
                 (!sharedPhysicalPool ||
                  (!poolFrame->lodPageRequestsDispatched &&
                   (!poolFrame->lodPageRequestsCopied || poolFrame->lodPageRequestsSource == cache_->lodPageRequests)))));
        state->resources->lodSelectionReused = reuseLODSelection;
        if (reuseLODSelection && currentRequestsEnabled && casters.gpuLOD->stream) {
            state->resources->lodPageRequestsOwner = cache_->lodPageRequestsOwner;
            state->resources->lodPageRequests = cache_->lodPageRequests;
            state->resources->lodPageCount = cache_->lodPageCount;
        }
        auto acquireLOD = [&](size_t slot, uint64_t words, std::shared_ptr<Buffer>& target,
            uint32_t& handle, bool upload = false, uint32_t stride = sizeof(uint32_t), const Buffer* exclude = nullptr,
            bool transferDst = false) -> Result<> {
            const auto mode = upload ? ResourcePool::ReuseMode::HostComplete :
                (slot == 19 || slot == 21) ? ResourcePool::ReuseMode::DevicePingPong : ResourcePool::ReuseMode::DeviceSequential;
            const BufferUsageBits usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource |
                (transferDst ? BufferUsageBits::TransferDestination : BufferUsageBits::None);
            auto buffer = pool_->buffer(slot, {.size = std::max<uint64_t>(words, 1) * sizeof(uint32_t), .structureStride = stride,
                .usage = usage,
                .memoryLocation = upload ? MemoryLocation::HostUpload : MemoryLocation::Device},
                commands, completion, mode, exclude);
            if (!buffer) { return std::unexpected(buffer.error()); }
            target = *buffer;
            auto lease = state->registry->storageBuffer(*target);
            if (!lease) { return std::unexpected(lease.error()); }
            handle = lease->shaderIndex(); state->leases.push_back(*lease);
            return {};
        };
        const uint64_t lodChangeBaseWords = uint64_t(context.viewCount) * context.instanceCount;
        const uint64_t lodChangeSummaryWords = uint64_t(context.viewCount) + 1u;
        const uint64_t lodChangeCompactWords = uint64_t(context.viewCount) * kVirtualShadowMapLODCompactChangedPerView;
        const uint64_t lodChangeTotalWords = lodChangeBaseWords + lodChangeSummaryWords + lodChangeCompactWords;
        const uint64_t lodStatisticsWords = uint64_t(context.viewCount) * kVirtualShadowMapLODStatisticsWords;
        if (reuseLODSelection) {
            state->resources->lodSelection = cache_->lodSelection;
            auto selLease = state->registry->storageBuffer(*state->resources->lodSelection);
            if (!selLease) { return std::unexpected(selLease.error()); }
            context.selected = selLease->shaderIndex(); state->leases.push_back(*selLease);

            if (collectLODStats) {
                state->resources->lodStatistics = cache_->lodStatistics;
                auto statLease = state->registry->storageBuffer(*state->resources->lodStatistics);
                if (!statLease) { return std::unexpected(statLease.error()); }
                context.statistics = statLease->shaderIndex(); state->leases.push_back(*statLease);
            } else {
                context.statistics = UINT32_MAX;
            }

            if (cache_->lodZeroChanges &&
                cache_->lodZeroChanges->desc().size >= std::max<uint64_t>(lodChangeTotalWords, 1) * sizeof(uint32_t)) {
                state->resources->lodChanges = cache_->lodZeroChanges;
                auto chgLease = state->registry->storageBuffer(*state->resources->lodChanges);
                if (!chgLease) { return std::unexpected(chgLease.error()); }
                context.changed = chgLease->shaderIndex(); state->leases.push_back(*chgLease);
            } else {
                // One-time read-only zeroed change table kept outside slot 20 so Device lodChanges never aliases it.
                auto zeroBuf = device.createBuffer({.size = std::max<uint64_t>(lodChangeTotalWords, 1) * sizeof(uint32_t),
                    .structureStride = sizeof(uint32_t),
                    .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
                    .memoryLocation = MemoryLocation::HostUpload});
                if (!zeroBuf) { return std::unexpected(zeroBuf.error()); }
                void* zeroData = (*zeroBuf)->map();
                if (!zeroData) { return makeError(Error::Failure); }
                std::memset(zeroData, 0, size_t(std::max<uint64_t>(lodChangeTotalWords, 1) * sizeof(uint32_t)));
                (*zeroBuf)->flush(); (*zeroBuf)->unmap();
                state->resources->lodChanges = std::move(*zeroBuf);
                auto chgLease = state->registry->storageBuffer(*state->resources->lodChanges);
                if (!chgLease) { return std::unexpected(chgLease.error()); }
                context.changed = chgLease->shaderIndex(); state->leases.push_back(*chgLease);
            }
        } else {
            if (auto r = acquireLOD(18, uint64_t(context.viewCount) * context.groupStateCount,
                state->resources->lodGroupStates, context.groupStates); !r) { return std::unexpected(r.error()); }
            const uint64_t lodSelectionWords = packedViewLOD
                ? uint64_t(context.clusterCount)
                : uint64_t(context.viewCount) * context.clusterCount;
            if (auto r = acquireLOD(19, lodSelectionWords,
                state->resources->lodSelection, context.selected, false, sizeof(uint32_t),
                context.previousValid ? cache_->lodSelection.get() : nullptr); !r) { return std::unexpected(r.error()); }
            // Keep lodChanges and lodStatistics in Device VRAM so vsmLODSelectMain
            // atomics never cross PCIe to HostUpload memory.
            if (auto r = acquireLOD(20, lodChangeTotalWords,
                state->resources->lodChanges, context.changed, false, sizeof(uint32_t), nullptr, true); !r) {
                return std::unexpected(r.error());
            }
            if (collectLODStats) {
                if (auto r = acquireLOD(21, lodStatisticsWords,
                    state->resources->lodStatistics, context.statistics, false, sizeof(uint32_t),
                    reuse && cache_->lodStatistics ? cache_->lodStatistics.get() : nullptr, true); !r) {
                    return std::unexpected(r.error());
                }
            } else {
                context.statistics = UINT32_MAX;
            }
            const uint64_t initWords = (collectLODStats ? lodStatisticsWords : 0u) + lodChangeSummaryWords;
            auto staging = pool_->buffer(ResourcePool::kLODInitStaging, {
                .size = std::max<uint64_t>(initWords, 1) * sizeof(uint32_t),
                .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload},
                commands, completion, ResourcePool::ReuseMode::HostComplete);
            if (!staging) { return std::unexpected(staging.error()); }
            state->resources->lodInitStaging = std::move(*staging);
            auto* initData = static_cast<uint32_t*>(state->resources->lodInitStaging->map());
            if (!initData) { return makeError(Error::Failure); }
            std::fill_n(initData, size_t(initWords), 0u);
            if (collectLODStats) {
                for (uint32_t viewIndex = 0; viewIndex < context.viewCount; ++viewIndex) {
                    auto* row = initData + viewIndex * kVirtualShadowMapLODStatisticsWords;
                    row[0] = 3; row[1] = 1; row[2] = 1;
                }
            }
            state->resources->lodInitStaging->flush(); state->resources->lodInitStaging->unmap();
            if (context.previousValid) {
                auto lease = state->registry->storageBuffer(*cache_->lodSelection);
                if (!lease) { return std::unexpected(lease.error()); }
                context.previous = lease->shaderIndex(); state->leases.push_back(*lease);
            }
        }
        if (auto r = acquireLOD(17, sizeof(context) / sizeof(uint32_t),
            state->resources->lodContext, cacheDiagnostics[50], true, sizeof(context)); !r) { return std::unexpected(r.error()); }
        auto* contextData = state->resources->lodContext->map();
        if (!contextData) { return makeError(Error::Failure); }
        std::memcpy(contextData, &context, sizeof(context));
        state->resources->lodContext->flush(); state->resources->lodContext->unmap();
    }
    if (clusterHybridRaster) {
        const uint32_t pageCount = hybridScratchPageCount(push.physicalPageCount, push.pageSize);
        const BufferDesc desc{.size = uint64_t(pageCount) * push.pageSize * push.pageSize * sizeof(uint32_t),
            .structureStride = sizeof(uint32_t), .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::Device};
        if (sharedPhysicalPool) {
            // The pool submission dependency also orders reuse of its scratch across frames.
            auto& scratch = poolFrame->storage->hybridDepth;
            if (!scratch) {
                auto buffer = device.createBuffer(desc);
                if (!buffer) { return std::unexpected(buffer.error()); }
                scratch = std::move(*buffer);
            }
            state->resources->hybridDepth = scratch;
        } else {
            auto scratch = pool_->buffer(22, desc, commands, completion, ResourcePool::ReuseMode::DeviceSequential);
            if (!scratch) { return std::unexpected(scratch.error()); }
            state->resources->hybridDepth = std::move(*scratch);
        }
        auto lease = state->registry->storageBuffer(*state->resources->hybridDepth);
        if (!lease) { return std::unexpected(lease.error()); }
        state->leases.push_back(*lease);
        cacheDiagnostics[kVSMHybridDepth] = lease->shaderIndex();
        cacheDiagnostics[kVSMHybridPageCount] = pageCount;
        cacheDiagnostics[kVSMHybridSubpixelBits] = caps.subPixelPrecisionBits;
    }
    cacheDiagnostics[kVSMHybridDrawOffset] = hybridDrawOffset;
    if (twoPassHZB) {
        const BufferDesc desc{.size = uint64_t(push.physicalPageCount) * kVSMRasterHZBWordsPerSlot * sizeof(float),
            .structureStride = sizeof(float), .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::Device};
        if (sharedPhysicalPool) {
            auto& pyramid = poolFrame->storage->rasterHZB;
            if (!pyramid) {
                auto buffer = device.createBuffer(desc);
                if (!buffer) { return std::unexpected(buffer.error()); }
                pyramid = std::move(*buffer);
            }
            state->resources->rasterHZB = pyramid;
        } else {
            auto pyramid = pool_->buffer(23, desc, commands, completion, ResourcePool::ReuseMode::DeviceSequential);
            if (!pyramid) { return std::unexpected(pyramid.error()); }
            state->resources->rasterHZB = std::move(*pyramid);
        }
        auto lease = state->registry->storageBuffer(*state->resources->rasterHZB);
        if (!lease) { return std::unexpected(lease.error()); }
        cacheDiagnostics[kVSMRasterHZB] = lease->shaderIndex();
        state->leases.push_back(*lease);
    }
    if (hierarchyHZB) {
        auto queue = pool_->buffer(24, {.size = uint64_t(instanceCount) * sizeof(uint32_t),
            .structureStride = sizeof(uint32_t), .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::Device},
            commands, completion, ResourcePool::ReuseMode::DeviceSequential);
        if (!queue) { return std::unexpected(queue.error()); }
        state->resources->hierarchyHZBQueue = std::move(*queue);
        auto lease = state->registry->storageBuffer(*state->resources->hierarchyHZBQueue);
        if (!lease) { return std::unexpected(lease.error()); }
        state->leases.push_back(*lease);
        cacheDiagnostics[kVSMHierarchyHZBQueue] = lease->shaderIndex();
        cacheDiagnostics[kVSMHierarchyHZBNodes] = casters.hierarchyNodes;
        cacheDiagnostics[kVSMHierarchyHZBRootCount] = casters.hierarchyRootCount;
    }
    auto diagnostics = pool_->buffer(12, {.size = sizeof(cacheDiagnostics), .structureStride = 4,
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload}, commands, completion, ResourcePool::ReuseMode::HostComplete);
    if (!diagnostics) { return std::unexpected(diagnostics.error()); }
    state->resources->cacheDiagnostics = *diagnostics;
    void* diagnosticData = (*diagnostics)->map();
    if (!diagnosticData) { return makeError(Error::Failure); }
    std::memcpy(diagnosticData, cacheDiagnostics.data(), sizeof(cacheDiagnostics));
    (*diagnostics)->flush(); (*diagnostics)->unmap();
    auto diagnosticLease = state->registry->storageBuffer(**diagnostics);
    if (!diagnosticLease) { return std::unexpected(diagnosticLease.error()); }
    push.sampleReserved = diagnosticLease->shaderIndex(); state->leases.push_back(*diagnosticLease);
    auto depthLease = state->registry->sampledImage(depth);
    if (!depthLease) { return std::unexpected(depthLease.error()); }
    push.depth = depthLease->shaderIndex(); state->leases.push_back(*depthLease);
    // A view supplies the same receiver resources for every light, including
    // lights that do not use the directional bias, so one-pass jobs share a permutation.
    if (receiver) {
        ShadowReceiverGeometry receiverData{};
        const auto& stream = *receiver->stream;
        auto visibilityLease = state->registry->sampledImage(*receiver->visibility);
        if (!visibilityLease) { return std::unexpected(visibilityLease.error()); }
        receiverData.visibility = visibilityLease->shaderIndex();
        state->leases.push_back(*visibilityLease);
        const std::array receiverBuffers{stream.visibleClusterBuffer, stream.activeGroupBuffer,
            stream.pageBuffer, stream.pageTableBuffer, stream.paramsBuffer};
        const std::array receiverIndices{&receiverData.records, &receiverData.groups,
            &receiverData.pages, &receiverData.pageTable, &receiverData.params};
        for (size_t index = 0; index < receiverBuffers.size(); ++index) {
            auto lease = state->registry->storageBuffer(*receiverBuffers[index]);
            if (!lease) { return std::unexpected(lease.error()); }
            *receiverIndices[index] = lease->shaderIndex();
            state->leases.push_back(*lease);
        }
        receiverData.recordCapacity = stream.visibleRecordCapacity;
        if (stream.skinning.valid()) {
            const std::array skinBuffers{
                stream.skinning.instances, stream.skinning.bones,
                stream.skinning.weights, stream.skinning.pageTable};
            const std::array skinIndices{
                &receiverData.skinInstances, &receiverData.skinBones,
                &receiverData.skinWeights, &receiverData.skinPageTable};
            for (size_t index = 0; index < skinBuffers.size(); ++index) {
                if (skinBuffers[index] == nullptr) { continue; }
                auto lease = state->registry->storageBuffer(*skinBuffers[index]);
                if (!lease) { return std::unexpected(lease.error()); }
                *skinIndices[index] = lease->shaderIndex();
                state->leases.push_back(*lease);
            }
        }
        auto table = pool_->buffer(13, {.size = sizeof(receiverData), .structureStride = sizeof(receiverData),
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload},
            commands, completion, ResourcePool::ReuseMode::HostComplete);
        if (!table) { return std::unexpected(table.error()); }
        state->resources->receiverGeometry = std::move(*table);
        void* mapped = state->resources->receiverGeometry->map();
        if (!mapped) { return makeError(Error::Failure); }
        std::memcpy(mapped, &receiverData, sizeof(receiverData));
        state->resources->receiverGeometry->flush();
        state->resources->receiverGeometry->unmap();
        auto lease = state->registry->storageBuffer(*state->resources->receiverGeometry);
        if (!lease) { return std::unexpected(lease.error()); }
        push.receiverGeometry = lease->shaderIndex();
        state->leases.push_back(*lease);
    }
    const bool refinedReceiver = push.receiverGeometry != UINT32_MAX;
    if (settings.shadowLODSmartBias && !refinedReceiver) {
        // Missing optional primary geometry must not enable the unrefined correction.
        push.lodScreenRayLength = 0.f;
    }
    auto sampler = state->registry->sampler({});
    if (!sampler) { return std::unexpected(sampler.error()); }
    push.sampler = sampler->shaderIndex(); state->leases.push_back(*sampler);
    phase.work("textureCreates", pool_->stats.textureCreates - poolBefore.textureCreates);
    phase.work("textureReuses", pool_->stats.textureReuses - poolBefore.textureReuses);
    phase.work("textureEvictions", pool_->stats.textureEvictions - poolBefore.textureEvictions);
    phase.work("viewCreates", pool_->stats.viewCreates - poolBefore.viewCreates);
    phase.next("Prepare VSM pipeline cache");
    // Grouped filtered permutations change boundary taps; keep regular PCF/SMRT counters.
    // The requested flag still selects per-face projection for the statistics control.
    const bool groupProjectionStatistics = settings.optimizeProjectionStatistics &&
        push.filterMode == uint32_t(VirtualShadowMapFilter::Hard);
    // The queue can disappear when streamed casters leave the view. Prepare
    // both Finalize variants with the shared programs before the first draw.
    auto& cachedPrograms = programs_;
    const bool programMiss = !cachedPrograms || cachedPrograms->device != &device ||
        cachedPrograms->coverageKey != coverage->coverageKey() ||
        cachedPrograms->collectGPUWork != settings.collectGPUWork ||
        cachedPrograms->collectReceiverCoverage != settings.collectReceiverCoverage ||
        cachedPrograms->optimizeProjectionStatistics != settings.optimizeProjectionStatistics ||
        cachedPrograms->groupProjectionStatistics != groupProjectionStatistics ||
        cachedPrograms->directional != directional ||
        cachedPrograms->projectionFilterMode != push.filterMode ||
        cachedPrograms->adaptiveRayCount != adaptiveRayCount ||
        cachedPrograms->localSMRTStateReuse != settings.localSMRTStateReuse ||
        cachedPrograms->markCacheLevels != markCacheLevels || cachedPrograms->markPageShift != markPageShift ||
        cachedPrograms->compactBuild != compactBuild || cachedPrograms->instanceBuild != instanceBuild ||
        cachedPrograms->clusterPageRaster != clusterPageRaster || cachedPrograms->packedRasterWork != packedRasterWork ||
        bool(cachedPrograms->packedCoarseRaster) != supportsPackedCoarseRaster ||
        cachedPrograms->coarseInteriorClip != coarseInteriorClip || cachedPrograms->coarseTicketLOD != coarseTicketLOD ||
        cachedPrograms->fineTicketLOD != fineTicketLOD || cachedPrograms->packedHardwareClip != packedHardwareClip ||
        cachedPrograms->streamCandidateCache != streamCandidateCache ||
        cachedPrograms->singleScanStreamLOD != singleScanStreamLOD || cachedPrograms->parallelStreamLOD != parallelStreamLOD ||
        cachedPrograms->directBuildGroupLOD != directBuildGroupLOD ||
        cachedPrograms->pageWindowRaster != pageWindowRaster || cachedPrograms->clusterHybridRaster != clusterHybridRaster ||
        cachedPrograms->twoPassHZB != twoPassHZB ||
        cachedPrograms->hierarchyHZB != hierarchyHZB ||
        cachedPrograms->dirtyPageHierarchy != dirtyPageHierarchy ||
        cachedPrograms->receiverMask != receiverMask ||
        cachedPrograms->staticPageHZB != staticPageHZB ||
        cachedPrograms->refinedReceiver != refinedReceiver || cachedPrograms->sharedPhysicalPool != sharedPhysicalPool ||
        cachedPrograms->batchBuildRaster != (sharedPhysicalPool && settings.batchBuildRaster) ||
        cachedPrograms->compactShadowViews != compactShadowViews || cachedPrograms->gpuLOD != gpuLOD;
    phase.work("cacheMiss", programMiss);
    phase.work("packedCoarseRaster", packedCoarseRaster);
    if (programMiss) {
        std::filesystem::path generatedDirectory;
        if (!coverage->writeCoverageInclude(PROJECT_SOURCE_DIR "/.cache/materials", generatedDirectory, log)) {
            return makeError(Error::Failure);
        }
        auto programs = std::make_shared<Programs>();
        programs->device = &device;
        programs->coverageKey = coverage->coverageKey();
        programs->collectGPUWork = settings.collectGPUWork;
        programs->collectReceiverCoverage = settings.collectReceiverCoverage;
        programs->optimizeProjectionStatistics = settings.optimizeProjectionStatistics;
        programs->groupProjectionStatistics = groupProjectionStatistics;
        programs->directional = directional;
        programs->projectionFilterMode = push.filterMode;
        programs->adaptiveRayCount = adaptiveRayCount;
        programs->localSMRTStateReuse = settings.localSMRTStateReuse;
        programs->markCacheLevels = markCacheLevels;
        programs->markPageShift = markPageShift;
        programs->compactBuild = compactBuild;
        programs->clusterPageRaster = clusterPageRaster;
        programs->packedRasterWork = packedRasterWork;
        programs->coarseInteriorClip = coarseInteriorClip;
        programs->coarseTicketLOD = coarseTicketLOD;
        programs->fineTicketLOD = fineTicketLOD;
        programs->packedHardwareClip = packedHardwareClip;
        programs->streamCandidateCache = streamCandidateCache;
        programs->singleScanStreamLOD = singleScanStreamLOD;
        programs->parallelStreamLOD = parallelStreamLOD;
        programs->directBuildGroupLOD = directBuildGroupLOD;
        programs->clusterHybridRaster = clusterHybridRaster;
        programs->twoPassHZB = twoPassHZB;
        programs->hierarchyHZB = hierarchyHZB;
        programs->pageWindowRaster = pageWindowRaster;
        programs->instanceBuild = instanceBuild;
        programs->dirtyPageHierarchy = dirtyPageHierarchy;
        programs->receiverMask = receiverMask;
        programs->staticPageHZB = staticPageHZB;
        programs->refinedReceiver = refinedReceiver;
        programs->sharedPhysicalPool = sharedPhysicalPool;
        programs->batchBuildRaster = sharedPhysicalPool && settings.batchBuildRaster;
        programs->compactShadowViews = compactShadowViews;
        programs->gpuLOD = gpuLOD;
        const char* entries[]{"vsmResetMain", "vsmMarkMain", "vsmAllocateMain", "vsmBuildMain", "vsmFinalizeMain", "vsmProjectMain",
            "vsmRasterMeshMain", "vsmDepthFragmentMain", "vsmClearMeshMain", "vsmClearFragmentMain",
            "vsmCountMain", "vsmAdmitMain", "vsmPhysicalMain", "vsmAssignMain", "vsmCompactMain", "vsmPropagateMappingMain",
            "vsmBuildPageHierarchyMain", "vsmBuildStaticPageHZBMain", "vsmCullDynamicClustersHZBMain", "vsmProjectChangedBoundsMain",
            pageWindowRaster ? "vsmRasterWindowMeshMain" : "vsmRasterPackedMeshMain", "vsmLODSelectMain",
            "vsmHybridClearMain", "vsmHybridRasterMain", "vsmBuildRasterHZBMain", "vsmRetestRasterHZBMain",
            "vsmPrepareHierarchyHZBMain", "vsmResetHierarchyPostMain", "vsmRetestHierarchyHZBMain", "vsmFinalizeHierarchyPostMain"};
        const auto generated = generatedDirectory.string();
        const std::array coveragePaths{generated.c_str()};
        const std::array meshCapabilities{"spvMeshShadingEXT"};
        const char* customCoverageVal = coverage->coverageProgramCount() ? "1" : "0";
        const char* sharedPoolVal = sharedPhysicalPool ? "1" : "0";
        const char* gpuLodVal = gpuLOD ? "1" : "0";
        const char* workloadDiagVal = settings.collectGPUWork ? "1" : "0";
        const char* optProjStatsVal = groupProjectionStatistics ? "1" : "0";
        const char* localMarkVal = !directional ? "1" : "0";
        const char* receiverMaskVal = receiverMask ? "1" : "0";
        const std::string markCacheLevelsDefine = std::to_string(markCacheLevels);
        const std::string markPageShiftDefine = std::to_string(markPageShift);
        const std::string projectionFilterModeDefine = std::to_string(push.filterMode);
        auto cacheSaveDeferral = ShaderRegistry::instance().deferPipelineCacheSaves(device);
        SlangShaderValidationScope shaderValidationScope;
        enum class VSMShaderKind : uint8_t { Standard, PackedCoarseFinalize, CoarseWork, CoarseRaster };
        struct VSMShaderJob {
            VSMShaderKind kind = VSMShaderKind::Standard;
            size_t index = 0;
            const char* moduleName = nullptr;
            const char* entryPoint = nullptr;
            const char* debugName = nullptr;
            bool depthFragmentEntry = false;
            bool meshEntry = false;
            std::vector<SlangMacroDefine> macros;
            std::unique_ptr<ShaderModule>* targetModule = nullptr;
            Result<ShaderCompileResult> compiled = makeError(Error::Failure);
            std::unique_ptr<ShaderModule> module;
            std::string diagnostics;
        };
        std::vector<VSMShaderJob> shaderJobs;
        shaderJobs.reserve(programs->shaders.size() + 3u);
        std::array<bool, 30> activeEntries{};
        for (size_t index = 0; index < programs->shaders.size(); ++index) {
            if (index == 14 && !compactBuild) { continue; }
            if (index == 16 && !dirtyPageHierarchy) { continue; }
            if (index == 17 && !staticPageHZB) { continue; }
            if (index == 18 && !staticPageHZB) { continue; }
            if (index == 20 && !groupedFineRaster) { continue; }
            if (index == 21 && !gpuLOD) { continue; }
            if (index == 22 && !clusterHybridRaster) { continue; }
            if (index == 23 && !classifyFine) { continue; }
            if (index >= 24 && !twoPassHZB) { continue; }
            if (index >= 26 && !hierarchyHZB) { continue; }
            activeEntries[index] = true;
            const bool buildEntry = index == 3 || index == 14;
            const bool compactEntry = index == 0 || buildEntry || index >= 26;
            const bool depthFragmentEntry = index == 7;
            const bool meshEntry = index == 6 || index == 8 || index == 20;
            // The clear fragment restores static depth from the target array layer.
            const bool usesSharedPool = !depthFragmentEntry && index != 21;
            const bool usesGpuLod = index == 0 || index == 3 || index == 6 || index == 14 || index == 18 ||
                index == 20 || index == 21 || index == 23 || index == 25;
            const bool usesWorkloadDiag = virtualShadowMapUsesWorkloadDiagnostics(entries[index]);
            const bool usesReceiverMask = index == 0 || index == 1 || index == 2 || index == 3 || index == 4 ||
                (index >= 10 && index <= 14) || index == 16 || index >= 26;
            const bool usesClusterBitset = index == 0 || index == 2 || (index >= 10 && index <= 13);
            std::vector<SlangMacroDefine> entryMacros;
            if (depthFragmentEntry) {
                entryMacros.push_back({"METALLIC_CUSTOM_COVERAGE", customCoverageVal});
            } else {
                if (usesSharedPool) { entryMacros.push_back({"VSM_SHARED_PHYSICAL_POOL", sharedPoolVal}); }
                if (usesGpuLod) { entryMacros.push_back({"VSM_GPU_LOD", gpuLodVal}); }
                if (usesWorkloadDiag) { entryMacros.push_back({"VSM_WORKLOAD_DIAGNOSTICS", workloadDiagVal}); }
                if (index == 5) { entryMacros.push_back({"VSM_OPTIMIZE_PROJECTION_STATISTICS", optProjStatsVal}); }
                if (index == 1) { entryMacros.push_back({"VSM_LOCAL_MARK", localMarkVal}); }
                if (usesReceiverMask) { entryMacros.push_back({"VSM_RECEIVER_MASK", receiverMaskVal}); }
                if (usesClusterBitset) { entryMacros.push_back({"VSM_CLUSTER_PAGE_BITSET", "1"}); }
            }
            if (compactShadowViews && (buildEntry || index == 11 || index == 13 || index == 28)) {
                entryMacros.push_back({"VSM_COMPACT_SHADOW_VIEWS", "1"});
            }
            if (programs->batchBuildRaster && (buildEntry || index == 4 || index == 6 || index == 8 ||
                index == 15 || index == 16 || index == 17 || index == 18 || index == 20 || index >= 22)) {
                entryMacros.push_back({"VSM_BATCHED_BUILD_RASTER", "1"});
            }
            if (staticPageHZB && (index == 0 || buildEntry || index == 4 || index == 15 || index == 17 || index == 18 || index == 19)) {
                entryMacros.push_back({"VSM_STATIC_PAGE_HZB", "1"});
            }
            if (staticPageHZB && (index == 4 || index == 6 || index == 18 || index == 20 || index == 23)) {
                entryMacros.push_back({"VSM_CLUSTER_HZB", "1"});
            }
            if (groupedFineRaster && (index == 0 || index == 3 || index == 4 || index == 20 || index == 23)) {
                entryMacros.push_back({pageWindowRaster ? "VSM_PAGE_WINDOW_RASTER" : "VSM_CLUSTER_PAGE_RASTER", "1"});
            }
            if (packedRasterWork && (index == 3 || index == 4)) {
                entryMacros.push_back({"VSM_PACKED_RASTER_WORK", "1"});
            }
            if (directBuildGroupLOD && index == 3) { entryMacros.push_back({"VSM_DIRECT_BUILD_GROUP_LOD", "1"}); }
            if (fineTicketLOD && index == 20) { entryMacros.push_back({"VSM_FINE_TICKET_LOD", "1"}); }
            if (packedHardwareClip && packedRasterWork && index == 20) { entryMacros.push_back({"VSM_PACKED_HARDWARE_CLIP", "1"}); }
            if (streamCandidateCache && (index == 3 || index == 6 || index == 14 || index == 18 ||
                index == 20 || index == 23 || index == 25)) {
                entryMacros.push_back({"VSM_STREAM_CANDIDATE_CACHE", "1"});
            }
            if (singleScanStreamLOD && index == 21) { entryMacros.push_back({"VSM_SINGLE_SCAN_STREAM_LOD", "1"}); }
            if (parallelStreamLOD && index == 21) { entryMacros.push_back({"VSM_PARALLEL_STREAM_LOD", "1"}); }
            if (clusterHybridRaster && (index == 4 || index == 9 || index == 20 || (index >= 22 && index <= 26))) {
                entryMacros.push_back({"VSM_CLUSTER_HYBRID_RASTER", "1"});
            }
            if (twoPassHZB && (index == 0 || index == 4 || index == 20 || index >= 23)) {
                entryMacros.push_back({"VSM_TWO_PASS_HZB", "1"});
            }
            if (hierarchyHZB && (index == 4 || index == 14 || index == 20 || index == 24 || index >= 26)) {
                entryMacros.push_back({"VSM_HIERARCHY_HZB", "1"});
                if (index == 14) { entryMacros.push_back({"VSM_TWO_PASS_HZB", "1"}); }
            }
            if (dirtyPageHierarchy && (compactEntry || index == 16)) {
                entryMacros.push_back({"VSM_DIRTY_PAGE_HIERARCHY", "1"});
            }
            if (index == 1 && settings.collectReceiverCoverage) {
                entryMacros.push_back({"VSM_RECEIVER_COVERAGE_DIAGNOSTICS", "1"});
            }
            if (index == 1) {
                entryMacros.push_back({"VSM_DIRECTIONAL_MARK", directional ? "1" : "0"});
                entryMacros.push_back({"VSM_MARK_CACHE_LEVELS", markCacheLevelsDefine.c_str()});
                entryMacros.push_back({"VSM_MARK_PAGE_SHIFT", markPageShiftDefine.c_str()});
            }
            if (index == 5) {
                entryMacros.push_back({"VSM_REFINED_RECEIVER", refinedReceiver ? "1" : "0"});
                entryMacros.push_back({"VSM_DIRECTIONAL_PROJECTION", directional ? "1" : "0"});
                entryMacros.push_back({"VSM_PROJECTION_FILTER_MODE", projectionFilterModeDefine.c_str()});
                // Programs already keys directional page sizes through markPageShift.
                entryMacros.push_back({"VSM_PROJECTION_PAGE_SHIFT", markPageShiftDefine.c_str()});
                entryMacros.push_back({"VSM_ADAPTIVE_RAY_COUNT", adaptiveRayCount ? "1" : "0"});
                if (!directional && programs->localSMRTStateReuse) {
                    entryMacros.push_back({"VSM_LOCAL_SMRT_STATE_REUSE", "1"});
                }
            }
            if (buildEntry) { entryMacros.push_back({"VSM_DIRECTIONAL_BUILD", directional ? "1" : "0"}); }
            if (instanceBuild && compactEntry) { entryMacros.push_back({"VSM_INSTANCE_BUILD", "1"}); }
            if (compactEntry) { entryMacros.push_back({"VSM_COMPACT_BUILD", compactBuild ? "1" : "0"}); }
            if (index == 4 && supportsPackedCoarseRaster) {
                auto packedMacros = entryMacros;
                packedMacros.push_back({"VSM_PACKED_COARSE_RASTER", "1"});
                shaderJobs.push_back(VSMShaderJob{
                    .kind = VSMShaderKind::PackedCoarseFinalize,
                    .index = index,
                    .moduleName = virtualShadowMapStageModule(entries[index]),
                    .entryPoint = entries[index],
                    .debugName = entries[index],
                    .depthFragmentEntry = false,
                    .meshEntry = false,
                    .macros = std::move(packedMacros),
                    .targetModule = &programs->packedCoarseFinalizeShader,
                });
            }
            shaderJobs.push_back(VSMShaderJob{
                .kind = VSMShaderKind::Standard,
                .index = index,
                .moduleName = virtualShadowMapStageModule(entries[index]),
                .entryPoint = entries[index],
                .debugName = entries[index],
                .depthFragmentEntry = depthFragmentEntry,
                .meshEntry = meshEntry,
                .macros = std::move(entryMacros),
                .targetModule = &programs->shaders[index],
            });
        }
        if (supportsPackedCoarseRaster) {
            std::vector<SlangMacroDefine> coarseWorkMacros{
                {"VSM_SHARED_PHYSICAL_POOL", sharedPoolVal},
                {"VSM_GPU_LOD", gpuLodVal},
                {"VSM_WORKLOAD_DIAGNOSTICS", workloadDiagVal},
                {"VSM_RECEIVER_MASK", receiverMaskVal},
                {"VSM_BATCHED_BUILD_RASTER", "1"},
                {"VSM_PACKED_COARSE_RASTER", "1"},
            };
            if (streamCandidateCache) { coarseWorkMacros.push_back({"VSM_STREAM_CANDIDATE_CACHE", "1"}); }
            shaderJobs.push_back(VSMShaderJob{
                .kind = VSMShaderKind::CoarseWork,
                .moduleName = "Features/VirtualShadowMaps/VSMBuild",
                .entryPoint = "vsmBuildCoarseWorkMain",
                .debugName = "VSMBuildCoarseWork",
                .meshEntry = false,
                .macros = std::move(coarseWorkMacros),
                .targetModule = &programs->coarseWorkShader,
            });
            std::vector<SlangMacroDefine> coarseRasterMacros{
                {"VSM_SHARED_PHYSICAL_POOL", sharedPoolVal},
                {"VSM_GPU_LOD", gpuLodVal},
                {"VSM_WORKLOAD_DIAGNOSTICS", workloadDiagVal},
                {"VSM_BATCHED_BUILD_RASTER", "1"},
                {"VSM_PACKED_COARSE_RASTER", "1"},
            };
            if (streamCandidateCache) { coarseRasterMacros.push_back({"VSM_STREAM_CANDIDATE_CACHE", "1"}); }
            coarseRasterMacros.push_back({"VSM_COARSE_INTERIOR_CLIP", coarseInteriorClip ? "1" : "0"});
            if (coarseTicketLOD) { coarseRasterMacros.push_back({"VSM_COARSE_TICKET_LOD", "1"}); }
            if (packedHardwareClip) { coarseRasterMacros.push_back({"VSM_PACKED_HARDWARE_CLIP", "1"}); }
            shaderJobs.push_back(VSMShaderJob{
                .kind = VSMShaderKind::CoarseRaster,
                .moduleName = "Features/VirtualShadowMaps/VSMRaster",
                .entryPoint = "vsmRasterPackedMeshMain",
                .debugName = "VSMPackedCoarseRaster",
                .meshEntry = true,
                .macros = std::move(coarseRasterMacros),
                .targetModule = &programs->coarseRasterShader,
            });
        }

        const size_t hardwareThreads = std::max<size_t>(1, std::thread::hardware_concurrency());
        const size_t maxWorkers = std::clamp<size_t>(hardwareThreads, 1, 8);
        auto* inheritedDependencyTracker = ScopedShaderDependencyCapture::current();
        const auto* inheritedPreparedShaders = ScopedPreparedHotReloadShaders::current();
        {
            const auto runShaderJob = [&](VSMShaderJob& job) {
                SlangShaderValidationScope::ThreadBinding validationBinding(shaderValidationScope);
                ScopedPreparedHotReloadShaders preparedScope(inheritedPreparedShaders);
                ScopedShaderDependencyCapture dependencyScope(inheritedDependencyTracker);
                SlangShaderDesc shaderDesc{
                    .moduleName = job.moduleName,
                    .entryPointName = job.entryPoint,
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                    .additionalSearchPaths = job.depthFragmentEntry ? std::span<const char* const>(coveragePaths) : std::span<const char* const>{},
                    .capabilities = job.meshEntry ? std::span<const char* const>(meshCapabilities) : std::span<const char* const>{},
                    .macroDefines = job.macros,
                };
                job.compiled = ShaderRegistry::instance().getShader(shaderDesc, job.diagnostics);
                if (!job.compiled) { return; }
                auto module = ShaderRegistry::instance().getShaderModule(device, {.spirv = job.compiled->spirv, .debugName = job.debugName});
                if (!module) {
                    job.compiled = makeError(module.error());
                    return;
                }
                job.module = std::move(*module);
            };
            const size_t shaderWorkers = std::min(maxWorkers, shaderJobs.size());
            if (shaderWorkers > 1) {
                std::atomic<size_t> nextJob{0};
                std::vector<std::jthread> workers;
                workers.reserve(shaderWorkers);
                for (size_t worker = 0; worker < shaderWorkers; ++worker) {
                    workers.emplace_back([&] {
                        for (;;) {
                            const size_t slot = nextJob.fetch_add(1, std::memory_order_relaxed);
                            if (slot >= shaderJobs.size()) { return; }
                            runShaderJob(shaderJobs[slot]);
                        }
                    });
                }
            } else {
                for (auto& job : shaderJobs) { runShaderJob(job); }
            }
        }
        for (auto& job : shaderJobs) {
            if (!job.diagnostics.empty()) { log += job.diagnostics; }
            if (!job.compiled) { return std::unexpected(job.compiled.error()); }
            *job.targetModule = std::move(job.module);
            const auto& spirv = job.compiled->spirv;
            if (job.kind == VSMShaderKind::Standard) {
                const size_t index = job.index;
                const bool buildEntry = index == 3 || index == 14;
                const bool compactEntry = index == 0 || buildEntry || index >= 26;
                if (index == 16) {
                    const auto bytes = std::span(reinterpret_cast<const uint8_t*>(spirv.data()), spirv.size() * sizeof(uint32_t));
                    spdlog::info("[VSMHierarchyShader] entry={} spirvSHA256={} receiverMask={}", entries[index], debug::debugSha256(bytes), receiverMask);
                }
                if (receiverMask && (index == 0 || index == 4 || index == 11 || index == 13)) {
                    const auto bytes = std::span(reinterpret_cast<const uint8_t*>(spirv.data()), spirv.size() * sizeof(uint32_t));
                    spdlog::info("[VSMReceiverMaskShader] entry={} persistentCoverage=true propagatedMapping={} spirvSHA256={}",
                        entries[index], true, debug::debugSha256(bytes));
                }
                if (index == 5 || index == 15) {
                    const auto bytes = std::span(reinterpret_cast<const uint8_t*>(spirv.data()), spirv.size() * sizeof(uint32_t));
                    spdlog::info("[VSMMappingShader] entry={} propagatedMapping={} spirvSHA256={}",
                        entries[index], true, debug::debugSha256(bytes));
                }
                if (index == 1 || index == 3 || index == 5 || index == 6 || index == 7 || index == 14) {
                    const auto bytes = std::span(reinterpret_cast<const uint8_t*>(spirv.data()), spirv.size() * sizeof(uint32_t));
                    spdlog::info("[VSMShader] entry={} spirvSHA256={} optimizeMark={} clusterCull={} clusterPageBitset={} work={} markSamples={} lightType={} trianglePageBitset={} projectionStatistics={} directionalBuild={} compactBuild={} directionalMark={} refinedReceiver={} markCacheLevels={} markRayPages={} directionalProjection={} markPageShift={} projectionPageShift={} adaptiveRayCount={} dirtyPageHierarchy={} receiverMask={} aggregateReceiverMask={} directBuildGroupLOD={} streamCandidateCache={}", entries[index],
                        debug::debugSha256(bytes), true,
                        true, true, settings.collectGPUWork, !directional, uint32_t(light.type), true, groupProjectionStatistics, buildEntry && directional, compactEntry && compactBuild, index == 1 && directional, index == 5 && refinedReceiver, index == 1 ? markCacheLevels : 12u, index == 1 && directional, index == 5 && directional, index == 1 ? markPageShift : -1, index == 5 ? markPageShift : -1, index == 5 && adaptiveRayCount, dirtyPageHierarchy && compactEntry, receiverMask, index == 1 && receiverMask, index == 3 && directBuildGroupLOD, streamCandidateCache && (index == 3 || index == 6 || index == 14));
                }
                if (index == 20) {
                    const auto bytes = std::as_bytes(std::span(spirv));
                    spdlog::info("[VSMPackedRasterShader] entry={} spirvSHA256={} packedHardwareClip={} streamCandidateCache={}", entries[index],
                        debug::debugSha256({reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()}), packedHardwareClip && packedRasterWork, streamCandidateCache);
                }
                if (index == 21) {
                    const auto bytes = std::as_bytes(std::span(spirv));
                    spdlog::info("[VSMLODShader] entry={} spirvSHA256={} singleScanStreamLOD={} parallelStreamLOD={}", entries[index],
                        debug::debugSha256({reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()}), singleScanStreamLOD, parallelStreamLOD);
                }
            } else if (job.kind == VSMShaderKind::CoarseWork || job.kind == VSMShaderKind::CoarseRaster) {
                const auto bytes = std::span(reinterpret_cast<const uint8_t*>(spirv.data()), spirv.size() * sizeof(uint32_t));
                spdlog::info("[VSMCoarseRasterShader] entry={} spirvSHA256={} coarseRasterTicketLOD={} packedHardwareClip={} streamCandidateCache={}", job.entryPoint, debug::debugSha256(bytes), coarseTicketLOD, packedHardwareClip, streamCandidateCache);
            }
        }

        struct VSMPipelineJob {
            bool isGraphics = false;
            ComputePipelineDesc computeDesc{};
            GraphicsPipelineDesc graphicsDesc{};
            std::unique_ptr<ComputePipeline>* computeTarget = nullptr;
            std::unique_ptr<GraphicsPipeline>* graphicsTarget = nullptr;
            Result<std::unique_ptr<ComputePipeline>> computeResult = makeError(Error::Failure);
            Result<std::unique_ptr<GraphicsPipeline>> graphicsResult = makeError(Error::Failure);
        };
        std::vector<VSMPipelineJob> pipelineJobs;
        pipelineJobs.reserve(32);

        // Schedule the heaviest cold-PSO shaders first (LPT) so build/raster/projection
        // compile concurrently right from the start of the parallel wave.
        const auto addComputeJob = [&](ShaderModule* shader, std::unique_ptr<ComputePipeline>* target) {
            pipelineJobs.push_back(VSMPipelineJob{
                .isGraphics = false,
                .computeDesc = {.computeShader = {shader}, .usesBindlessHeap = true, .bindlessUserPushDataSize = sizeof(ShadowPush)},
                .computeTarget = target,
            });
        };
        if (activeEntries[3]) { addComputeJob(programs->shaders[3].get(), &programs->compute[3]); }
        GraphicsPipelineDesc rasterDesc{.meshShader = {programs->shaders[6].get()},
            .fragmentShader = {programs->shaders[7].get()}, .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::GreaterEqual}, .usesBindlessHeap = true};
        pipelineJobs.push_back(VSMPipelineJob{.isGraphics = true, .graphicsDesc = rasterDesc, .graphicsTarget = &programs->raster});
        if (groupedFineRaster) {
            auto packedDesc = rasterDesc;
            packedDesc.meshShader = {programs->shaders[20].get()};
            pipelineJobs.push_back(VSMPipelineJob{.isGraphics = true, .graphicsDesc = packedDesc, .graphicsTarget = &programs->packedRaster});
        }
        if (supportsPackedCoarseRaster) {
            auto coarseDesc = rasterDesc;
            coarseDesc.meshShader = {programs->coarseRasterShader.get()};
            pipelineJobs.push_back(VSMPipelineJob{.isGraphics = true, .graphicsDesc = coarseDesc, .graphicsTarget = &programs->packedCoarseRaster});
            addComputeJob(programs->coarseWorkShader.get(), &programs->buildCoarseWork);
            addComputeJob(programs->packedCoarseFinalizeShader.get(), &programs->packedCoarseFinalize);
        }
        if (activeEntries[5]) { addComputeJob(programs->shaders[5].get(), &programs->compute[5]); }
        for (size_t index = 0; index < programs->shaders.size(); ++index) {
            if (!activeEntries[index] || index == 3 || index == 5) { continue; }
            if (index < 6 || (index >= 10 && index < 20)) {
                addComputeJob(programs->shaders[index].get(), &programs->compute[index < 6 ? index : index - 4]);
            } else if (index >= 21) {
                const std::array destinations{&programs->selectLOD, &programs->hybridClear, &programs->hybridRaster,
                    &programs->buildRasterHZB, &programs->retestRasterHZB,
                    &programs->prepareHierarchyHZB, &programs->resetHierarchyPost, &programs->retestHierarchyHZB,
                    &programs->finalizeHierarchyPost};
                addComputeJob(programs->shaders[index].get(), destinations[index - 21]);
            }
        }
        pipelineJobs.push_back(VSMPipelineJob{
            .isGraphics = true,
            .graphicsDesc = {.meshShader = {programs->shaders[8].get()},
                .fragmentShader = {programs->shaders[9].get()},
                .depthStencilFormat = Format::D32Sfloat, .rasterization = {.cullMode = CullMode::None},
                .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::Always}, .usesBindlessHeap = true},
            .graphicsTarget = &programs->clear,
        });

        {
            const auto runPipelineJob = [&](VSMPipelineJob& job) {
                if (job.isGraphics) {
                    job.graphicsResult = ShaderRegistry::instance().getGraphicsPipeline(device, job.graphicsDesc);
                } else {
                    job.computeResult = ShaderRegistry::instance().getComputePipeline(device, job.computeDesc);
                }
            };
            const size_t pipelineWorkers = std::min(maxWorkers, pipelineJobs.size());
            if (pipelineWorkers > 1) {
                std::atomic<size_t> nextJob{0};
                std::vector<std::jthread> workers;
                workers.reserve(pipelineWorkers);
                for (size_t worker = 0; worker < pipelineWorkers; ++worker) {
                    workers.emplace_back([&] {
                        for (;;) {
                            const size_t slot = nextJob.fetch_add(1, std::memory_order_relaxed);
                            if (slot >= pipelineJobs.size()) { return; }
                            runPipelineJob(pipelineJobs[slot]);
                        }
                    });
                }
            } else {
                for (auto& job : pipelineJobs) { runPipelineJob(job); }
            }
        }
        for (auto& job : pipelineJobs) {
            if (job.isGraphics) {
                if (!job.graphicsResult) { return std::unexpected(job.graphicsResult.error()); }
                *job.graphicsTarget = std::move(*job.graphicsResult);
            } else {
                if (!job.computeResult) { return std::unexpected(job.computeResult.error()); }
                *job.computeTarget = std::move(*job.computeResult);
            }
        }
        cachedPrograms = std::move(programs);
    }
    // Every submitted frame keeps its exact pipelines alive across a Coverage
    // edit. Cache snapshots own only the atlas and page table, never prior frame
    // State objects, so retaining a previous snapshot cannot form a frame chain.
    phase.next("Retain and bind VSM resources");
    total.work("leases", state->leases.size());
    state->programs = cachedPrograms;
    if (auto result = commands.retainResource(state); !result) { return std::unexpected(result.error()); }
    if (auto result = state->registry->bind(commands, state->leases); !result) { return std::unexpected(result.error()); }
    auto dispatch = [&](size_t pipeline, uint32_t x, uint32_t y = 1) -> Result<> {
        if (auto result = commands.bindExecution(state->programs->compute[pipeline]->execution(), &push, sizeof(push)); !result) { return result; }
        return commands.dispatch(x, y);
    };
    auto barrier = [&](std::initializer_list<size_t> buffers, PipelineStageBits stages = PipelineStageBits::ComputeShader,
        AccessBits access = AccessBits::ShaderRead | AccessBits::ShaderWrite) -> Result<> {
        std::vector<BufferBarrierDesc> barriers;
        for (auto index : buffers) {
            barriers.push_back({.buffer = state->resources->buffers[index].get(), .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {stages, access}});
        }
        return commands.synchronize({.buffers = barriers});
    };
    phase.next("Record VSM demand and build commands");
    if (gpuLOD) {
        if (reuseLODSelection) {
            commands.hostWriteBarrier();
            if (currentRequestsEnabled && casters.gpuLOD->stream &&
                state->resources->lodPageRequests && casters.gpuLOD->pageRequests &&
                state->resources->lodPageRequests != casters.gpuLOD->pageRequests &&
                (!sharedPhysicalPool || !poolFrame->lodPageRequestsCopied)) {
                const uint64_t reqBytes = uint64_t(casters.gpuLOD->pageCount) * sizeof(uint32_t);
                if (reqBytes != 0) {
                    if (auto r = commands.retainResource(state->resources->lodPageRequestsOwner); !r) {
                        return std::unexpected(r.error());
                    }
                    const std::array reqCopyPre{
                        BufferBarrierDesc{.buffer = state->resources->lodPageRequests,
                            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
                            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                            .range = {0, reqBytes}},
                        BufferBarrierDesc{.buffer = casters.gpuLOD->pageRequests,
                            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                            .range = {0, reqBytes}},
                    };
                    if (auto r = commands.synchronize({.buffers = reqCopyPre}); !r) { return std::unexpected(r.error()); }
                    auto srcReq = state->resources->lodPageRequests->slice({0, reqBytes});
                    auto dstReq = casters.gpuLOD->pageRequests->slice({0, reqBytes});
                    if (!srcReq || !dstReq) { return makeError(Error::Failure); }
                    if (auto r = commands.copyBuffer(*srcReq, *dstReq); !r) { return std::unexpected(r.error()); }
                    const BufferBarrierDesc reqCopyPost{.buffer = casters.gpuLOD->pageRequests,
                        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                        .after = {PipelineStageBits::ComputeShader | PipelineStageBits::Transfer,
                            AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::TransferRead},
                        .range = {0, reqBytes}};
                    if (auto r = commands.synchronize({.buffers = {&reqCopyPost, 1}}); !r) { return std::unexpected(r.error()); }
                }
                if (sharedPhysicalPool) {
                    poolFrame->lodPageRequestsCopied = true;
                    poolFrame->lodPageRequestsSource = state->resources->lodPageRequests;
                }
            }
            std::vector<BufferBarrierDesc> lodReady;
            lodReady.push_back({.buffer = state->resources->lodSelection.get(),
                .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
                .after = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization | PipelineStageBits::Transfer,
                    AccessBits::ShaderRead | AccessBits::TransferRead}});
            if (state->resources->lodStatistics) {
                lodReady.push_back({.buffer = state->resources->lodStatistics.get(),
                    .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
                    .after = {PipelineStageBits::ComputeShader | PipelineStageBits::Transfer,
                        AccessBits::ShaderRead | AccessBits::TransferRead}});
            }
            if (auto r = commands.synchronize({.buffers = lodReady}); !r) { return std::unexpected(r.error()); }
        } else {
            if (sharedPhysicalPool && currentRequestsEnabled && casters.gpuLOD->stream) {
                poolFrame->lodPageRequestsDispatched = true;
            }
            auto lodGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM per-view hierarchy LOD") : RenderGraphExecutionContext::ProfileScope{};
            commands.hostWriteBarrier();
            const uint32_t lodViewCount = push.clipmapCount + 1u;
            const bool hasLODStats = state->resources->lodStatistics != nullptr;
            const uint64_t lodStatsBytes = hasLODStats ? uint64_t(lodViewCount) * kVirtualShadowMapLODStatisticsWords * sizeof(uint32_t) : 0u;
            const uint64_t lodChangeBaseBytes = uint64_t(lodViewCount) * casters.gpuLOD->context.instanceCount * sizeof(uint32_t);
            const uint64_t lodChangeSummaryBytes = uint64_t(lodViewCount + 1u) * sizeof(uint32_t);
            std::vector<BufferBarrierDesc> initToTransfer;
            if (hasLODStats) {
                initToTransfer.push_back({.buffer = state->resources->lodStatistics.get(),
                    .before = {PipelineStageBits::ComputeShader | PipelineStageBits::Transfer,
                        AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::TransferRead | AccessBits::TransferWrite},
                    .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                    .range = {0, lodStatsBytes}});
            }
            initToTransfer.push_back({.buffer = state->resources->lodChanges.get(),
                .before = {PipelineStageBits::ComputeShader | PipelineStageBits::Transfer,
                    AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::TransferRead | AccessBits::TransferWrite},
                .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .range = {lodChangeBaseBytes, lodChangeSummaryBytes}});
            if (auto r = commands.synchronize({.buffers = initToTransfer}); !r) { return std::unexpected(r.error()); }
            if (hasLODStats) {
                auto srcStats = state->resources->lodInitStaging->slice({0, lodStatsBytes});
                auto dstStats = state->resources->lodStatistics->slice({0, lodStatsBytes});
                if (!srcStats || !dstStats) { return makeError(Error::Failure); }
                if (auto r = commands.copyBuffer(*srcStats, *dstStats); !r) { return std::unexpected(r.error()); }
            }
            auto srcSummary = state->resources->lodInitStaging->slice({lodStatsBytes, lodChangeSummaryBytes});
            auto dstSummary = state->resources->lodChanges->slice({lodChangeBaseBytes, lodChangeSummaryBytes});
            if (!srcSummary || !dstSummary) { return makeError(Error::Failure); }
            if (auto r = commands.copyBuffer(*srcSummary, *dstSummary); !r) { return std::unexpected(r.error()); }

            std::vector<BufferBarrierDesc> lodReady;
            lodReady.push_back({.buffer = state->resources->lodGroupStates.get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
            lodReady.push_back({.buffer = state->resources->lodSelection.get(),
                .before = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization | PipelineStageBits::Transfer,
                    AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::TransferRead},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
            lodReady.push_back({.buffer = state->resources->lodChanges.get(),
                .before = {PipelineStageBits::Transfer | PipelineStageBits::ComputeShader,
                    AccessBits::TransferWrite | AccessBits::ShaderRead | AccessBits::ShaderWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
            if (hasLODStats) {
                lodReady.push_back({.buffer = state->resources->lodStatistics.get(),
                    .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
            }
            if (reuse && cache_->lodSelection) {
                lodReady.push_back({.buffer = cache_->lodSelection.get(),
                    .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}});
            }
            if (auto r = commands.synchronize({.buffers = lodReady}); !r) { return std::unexpected(r.error()); }
            const uint32_t lodBatchStep = parallelStreamLOD ? kDrawBatchSize : (kDrawBatchSize * 64u);
            const uint32_t lodDispatchViews = packedViewLOD ? 1u : (push.clipmapCount + 1u);
            for (uint32_t base = 0; base < lodDispatchInstances; base += lodBatchStep) {
                auto lodPush = push; lodPush.workBase = base;
                const uint32_t batchCount = std::min(lodBatchStep, lodDispatchInstances - base);
                const uint32_t groupsX = parallelStreamLOD ? batchCount : ((batchCount + 63u) / 64u);
                if (auto r = commands.bindExecution(state->programs->selectLOD->execution(), &lodPush, sizeof(lodPush)); !r) { return std::unexpected(r.error()); }
                if (auto r = commands.dispatch(groupsX, lodDispatchViews); !r) { return std::unexpected(r.error()); }
            }
            lodReady.clear();
            for (const auto& buffer : {state->resources->lodSelection, state->resources->lodChanges, state->resources->lodStatistics}) {
                if (!buffer) { continue; }
                lodReady.push_back({.buffer = buffer.get(), .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization | PipelineStageBits::Transfer,
                        AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::TransferRead}});
            }
            if (auto r = commands.synchronize({.buffers = lodReady}); !r) { return std::unexpected(r.error()); }
        }
    }
    // Reset writes diagnostics at statistics[32 + id.x], independently of the public 32 words.
    const uint32_t statisticsResetThreads = settings.collectGPUWork ?
        (kVirtualShadowMapWorkloadSize + kVirtualShadowMapBuildDiagnosticSize) / sizeof(uint32_t) : 32u;
    const uint32_t resetGroups = (std::max({push.totalPages, push.physicalPageCount, statisticsResetThreads, hierarchyWords, receiverMaskWords,
        gpuLOD ? casters.gpuLOD->context.instanceCount : 0u,
        (push.batchCount + push.coarseBatchCount + compactBatches) * 3}) + 63) / 64;
    if (deferReset && sharedPhysicalPool && settings.unifiedMark) {
        state->pendingReset = {.valid = true, .groupedFineRaster = groupedFineRaster, .staticPageHZB = staticPageHZB,
            .reuse = reuse, .rectangleCapacity = uint32_t(rectangleCapacity), .remapLevelCount = remapLevelCount,
            .boundsLayers = mergeStatic ? 3u : layered ? 2u : 1u, .resetGroups = resetGroups,
            .previousPages = reuse ? cache_->pages.get() : nullptr};
    } else {
    auto gpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM reset") : RenderGraphExecutionContext::ProfileScope{};
    auto resetGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM reset prepare") : RenderGraphExecutionContext::ProfileScope{};
    commands.hostWriteBarrier();
    std::vector<BufferBarrierDesc> recycledReady;
    recycledReady.reserve(7);
    constexpr std::array<size_t, 5> deviceSlots{1, 3, 4, 7, 9};
    for (size_t slot : deviceSlots) {
        recycledReady.push_back({.buffer = state->resources->buffers[slot].get(),
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
    }
    if (state->resources->coarseRasterQueue) {
        recycledReady.push_back({.buffer = state->resources->coarseRasterQueue.get(),
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
    }
    if (state->resources->hierarchyHZBQueue) {
        recycledReady.push_back({.buffer = state->resources->hierarchyHZBQueue.get(),
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
    }
    if (auto r = commands.synchronize({.buffers = recycledReady}); !r) { return std::unexpected(r.error()); }
    if (staticPageHZB) {
        const BufferBarrierDesc ready[]{
            {.buffer = state->resources->staticHZB.get(), .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}},
            {.buffer = state->resources->staticHZBJobs.get(), .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}}};
        if (auto r = commands.synchronize({.buffers = ready}); !r) { return std::unexpected(r.error()); }
    }
    if (reuse) {
        const BufferBarrierDesc previousReady{.buffer = cache_->pages.get(),
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite}, .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
        if (auto r = commands.synchronize({.buffers = {&previousReady, 1}}); !r) { return std::unexpected(r.error()); }
    }
    if (!gpuProfiler) { commands.beginDebugLabel({.name = "VSM: demand and cache allocation"}); }
    if (rectangleCapacity != 0) {
        resetGpu.next("VSM project changed caster bounds");
        if (auto r = dispatch(15, remapLevelCount, mergeStatic ? 3u : layered ? 2u : 1u); !r) { return std::unexpected(r.error()); }
        if (auto r = barrier({8}); !r) { return std::unexpected(r.error()); }
    }
    resetGpu.next("VSM reset dispatch");
    if (auto r = dispatch(0, resetGroups); !r) { return std::unexpected(r.error()); }
    resetGpu.next("VSM reset publish");
    if (auto r = barrier(groupedFineRaster ? std::initializer_list<size_t>{1, 3, 4, 7, 9} :
        std::initializer_list<size_t>{1, 4, 7, 9}); !r) { return std::unexpected(r.error()); }
    resetGpu.end();
    if (!sharedPhysicalPool || !settings.unifiedMark) {
        CPUProfileScope markCPU(profiler, "Record VSM marking commands");
        gpu.next("VSM mark");
        auto markGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM mark dispatch") : RenderGraphExecutionContext::ProfileScope{};
        if (!singlePage) {
            const ShadowPush markPush = makeMarkShadowPush(push);
            if (auto r = commands.bindExecution(state->programs->compute[1]->execution(), &markPush, sizeof(markPush)); !r) {
                return std::unexpected(r.error());
            }
            if (auto r = commands.dispatch((width + 7) / 8, (height + 7) / 8); !r) { return std::unexpected(r.error()); }
        }
        markGpu.next("VSM mark publish");
        if (receiverMask) {
            if (auto r = barrier({9}); !r) { return std::unexpected(r.error()); }
        }
        if (auto r = barrier(settings.collectGPUWork ? std::initializer_list<size_t>{1, 4} : std::initializer_list<size_t>{1});
            !r) { return std::unexpected(r.error()); }
        markGpu.end();
        markCPU.end();
        gpu.next("VSM allocator");
        // Each allocator child includes its publication dependency. Keep the
        // aggregate names stable for existing stage reports; never sum parent + child.
        auto allocatorGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM allocator count") : RenderGraphExecutionContext::ProfileScope{};
        if (auto r = dispatch(6, allocationBlocks); !r) { return std::unexpected(r.error()); }
        if (auto r = barrier({4, 9}); !r) { return std::unexpected(r.error()); }
        allocatorGpu.next("VSM allocator allocate");
        if (auto r = dispatch(2, 1); !r) { return std::unexpected(r.error()); }
        if (auto r = barrier({4, 9}); !r) { return std::unexpected(r.error()); }
        if (!sharedPhysicalPool) {
            allocatorGpu.next("VSM allocator admit");
            if (auto r = dispatch(7, allocationBlocks); !r) { return std::unexpected(r.error()); }
            if (auto r = barrier({1, 4, 9}); !r) { return std::unexpected(r.error()); }
            allocatorGpu.next("VSM allocator physical");
            if (auto r = dispatch(8, 1); !r) { return std::unexpected(r.error()); }
            if (auto r = barrier({1, 4, 9}); !r) { return std::unexpected(r.error()); }
            allocatorGpu.next("VSM allocator assign");
            if (auto r = dispatch(9, allocationBlocks); !r) { return std::unexpected(r.error()); }
            if (auto r = barrier({1, 9}); !r) { return std::unexpected(r.error()); }
        }
        allocatorGpu.end();
    }
    gpu.end();
    if (!gpuProfiler) { commands.endDebugLabel(); }
    }
    // Store values, never references to this record() stack. State owns the
    // callback and commands retain State until completion; the raw self pointer
    // avoids a shared_ptr cycle. Shared allocation resolves before it is called.
    state->batch = {.hierarchyGroups = (clusterPageBitsetWords + 63u) / 64u,
        .buildGroups = singlePage ? 0u : hierarchyHZB && reuse ? casters.hierarchyRootCount :
            instanceBuild ? std::max(instanceCount, cacheDiagnostics[kVSMCacheMergeClusterCount]) : clusterCapacity,
        .compactBatches = compactBatches, .hierarchyHZBBatches = hierarchyHZBBatches,
        .visibilityBatches = visibilityBatches, .mergeDrawOffset = mergeDrawOffset,
        .hybridDrawOffset = hybridDrawOffset,
        .staticGeometry = cacheDiagnostics[33], .dynamicGeometry = cacheDiagnostics[34], .hzbJobs = cacheDiagnostics[38],
        .mergeStatic = mergeStatic};
    const VirtualShadowMapVoxelCasters voxelCasters = casters.voxelCasters;
    std::shared_ptr<StreamVoxelVSMRasterizer> voxelRasterizer;
    if (enabled && voxelCasters.valid()) {
        const uint32_t swScratchCapacity = std::min(kVSMVoxelSwMaxPhysicalPages,
            vsmVoxelSwScratchPageCount(push.physicalPageCount, push.pageSize));
        const bool canUseVoxelSwRaster = caps.computeSubgroupBallotArithmetic &&
            caps.computeSubgroupShuffle &&
            caps.subgroupSize == 32u &&
            push.physicalPageCount <= swScratchCapacity &&
            voxelCasters.brickCount < (1u << 24u);
        if (canUseVoxelSwRaster) {
            std::string swInitLog;
            if (auto r = ensureVSMVoxelSwPipelines(device, sharedPhysicalPool, state->programs->voxelSw, swInitLog); !r) {
                log = "VSM SW Nanite Voxel rasterizer initialize failed: " + swInitLog;
                return std::unexpected(r.error());
            }
            const BufferDesc swDepthDesc{
                .size = uint64_t(push.physicalPageCount) * push.pageSize * push.pageSize * sizeof(uint32_t),
                .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::Device,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute};
            const BufferDesc swBin1x1Desc{
                .size = uint64_t(kVSMVoxelSwBin1x1Capacity) * 16u,
                .structureStride = 16u,
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::Device,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute};
            const BufferDesc swBinMultiDesc{
                .size = uint64_t(kVSMVoxelSwBinMultiCapacity) * 16u,
                .structureStride = 16u,
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::Device,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute};
            const BufferDesc swViewBasesDesc{
                .size = uint64_t(kVSMVoxelSwViewBasisCapacity) * 64u,
                .structureStride = 64u,
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::Device,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute};
            const uint32_t bitWords = (push.physicalPageCount + 31u) >> 5u;
            const BufferDesc swTouchedDesc{
                .size = uint64_t(bitWords + push.physicalPageCount) * sizeof(uint32_t),
                .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::Device,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute};
            const BufferDesc swIndirectDesc{
                .size = 32u * sizeof(uint32_t),
                .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect | BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::Device,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute};

            if (sharedPhysicalPool) {
                auto acquireSharedSw = [&](std::shared_ptr<Buffer>& slot, const BufferDesc& desc) -> Result<> {
                    if (!slot || slot->desc().size < desc.size) {
                        auto created = device.createBuffer(desc);
                        if (!created) { return std::unexpected(created.error()); }
                        slot = std::move(*created);
                    }
                    return {};
                };
                if (auto r = acquireSharedSw(poolFrame->storage->swVoxelDepth, swDepthDesc); !r) { return std::unexpected(r.error()); }
                if (auto r = acquireSharedSw(poolFrame->storage->swVoxelBin1x1, swBin1x1Desc); !r) { return std::unexpected(r.error()); }
                if (auto r = acquireSharedSw(poolFrame->storage->swVoxelBinMulti, swBinMultiDesc); !r) { return std::unexpected(r.error()); }
                if (auto r = acquireSharedSw(poolFrame->storage->swVoxelViewBases, swViewBasesDesc); !r) { return std::unexpected(r.error()); }
                state->resources->swVoxelDepth = poolFrame->storage->swVoxelDepth;
                state->resources->swVoxelBin1x1 = poolFrame->storage->swVoxelBin1x1;
                state->resources->swVoxelBinMulti = poolFrame->storage->swVoxelBinMulti;
                state->resources->swVoxelViewBases = poolFrame->storage->swVoxelViewBases;
            } else {
                auto dBuf = pool_->buffer(ResourcePool::kVoxelSwDepth, swDepthDesc, commands, completion, ResourcePool::ReuseMode::DeviceSequential);
                if (!dBuf) { return std::unexpected(dBuf.error()); }
                auto b1Buf = pool_->buffer(ResourcePool::kVoxelSwBin1x1, swBin1x1Desc, commands, completion, ResourcePool::ReuseMode::DeviceSequential);
                if (!b1Buf) { return std::unexpected(b1Buf.error()); }
                auto bmBuf = pool_->buffer(ResourcePool::kVoxelSwBinMulti, swBinMultiDesc, commands, completion, ResourcePool::ReuseMode::DeviceSequential);
                if (!bmBuf) { return std::unexpected(bmBuf.error()); }
                auto vbBuf = pool_->buffer(ResourcePool::kVoxelSwViewBases, swViewBasesDesc, commands, completion, ResourcePool::ReuseMode::DeviceSequential);
                if (!vbBuf) { return std::unexpected(vbBuf.error()); }
                state->resources->swVoxelDepth = std::move(*dBuf);
                state->resources->swVoxelBin1x1 = std::move(*b1Buf);
                state->resources->swVoxelBinMulti = std::move(*bmBuf);
                state->resources->swVoxelViewBases = std::move(*vbBuf);
            }
            auto tpBuf = pool_->buffer(ResourcePool::kVoxelSwTouchedPages, swTouchedDesc, commands, completion, ResourcePool::ReuseMode::DeviceSequential);
            if (!tpBuf) { return std::unexpected(tpBuf.error()); }
            auto indBuf = pool_->buffer(ResourcePool::kVoxelSwIndirect, swIndirectDesc, commands, completion, ResourcePool::ReuseMode::DeviceSequential);
            if (!indBuf) { return std::unexpected(indBuf.error()); }
            state->resources->swVoxelTouchedPages = std::move(*tpBuf);
            state->resources->swVoxelIndirect = std::move(*indBuf);
            state->useVoxelSwRaster = true;
            state->voxelCasters = voxelCasters;
        } else {
            if (!voxelRasterizer_ || voxelRasterizerSharedPool_ != sharedPhysicalPool) {
                auto created = std::make_shared<StreamVoxelVSMRasterizer>();
                std::string voxInitLog;
                if (auto r = created->initialize(device, state->registry, sharedPhysicalPool, 524288u, voxInitLog); !r) {
                    log = "VSM Nanite Voxel rasterizer initialize failed: " + voxInitLog;
                    return std::unexpected(r.error());
                }
                voxelRasterizer_ = std::move(created);
                voxelRasterizerSharedPool_ = sharedPhysicalPool;
            }
            voxelRasterizer = voxelRasterizer_;
            if (auto* frameCtx = RenderFrameContext::from(commands)) {
                frameCtx->retain(voxelRasterizer);
            }
            state->voxelRasterizer = voxelRasterizer;
            state->voxelCasters = voxelCasters;
        }
    }
    const VirtualShadowMapAdaptivePatchCasters adaptivePatchCasters = casters.adaptivePatchCasters;
    std::shared_ptr<StreamPatchVSMRasterizer> patchShadowRasterizer;
    if (enabled && adaptivePatchCasters.valid()) {
        if (!patchShadowRasterizer_ || patchShadowRasterizerSharedPool_ != sharedPhysicalPool) {
            auto created = std::make_shared<StreamPatchVSMRasterizer>();
            std::string patchInitLog;
            if (auto r = created->initialize(device, state->registry, sharedPhysicalPool, 65535u, patchInitLog); !r) {
                log = "VSM Adaptive Patch shadow rasterizer initialize failed: " + patchInitLog;
                return std::unexpected(r.error());
            }
            patchShadowRasterizer_ = std::move(created);
            patchShadowRasterizerSharedPool_ = sharedPhysicalPool;
        }
        patchShadowRasterizer = patchShadowRasterizer_;
        if (auto* frameCtx = RenderFrameContext::from(commands)) {
            frameCtx->retain(patchShadowRasterizer);
        }
    }
    state->streamCandidateJob = casters.streamCandidateJob;
    state->finish = [=, state = state.get(), &commands]() -> Result<> {
        auto& push = state->push;
        CPUProfileScope totals(profiler, "Record VSM build and raster");
        CPUProfileScope phase(profiler, "Record VSM build stages");
        uint64_t computeDispatches = 0, meshDraws = 0, renderingPasses = 0;
        auto gpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM build") : RenderGraphExecutionContext::ProfileScope{};
        if (!gpuProfiler) { commands.beginDebugLabel({.name = "VSM: build"}); }
        auto dispatch = [&](size_t pipeline, uint32_t x, uint32_t y = 1) -> Result<> {
            if (auto r = commands.bindExecution(state->programs->compute[pipeline]->execution(), &push, sizeof(push)); !r) { return r; }
            if (auto r = commands.dispatch(x, y); !r) { return r; }
            ++computeDispatches;
            return {};
        };
        auto barrier = [&](std::initializer_list<size_t> buffers, PipelineStageBits stages = PipelineStageBits::ComputeShader,
            AccessBits access = AccessBits::ShaderRead | AccessBits::ShaderWrite) -> Result<> {
            std::vector<BufferBarrierDesc> barriers;
            for (auto index : buffers) {
                barriers.push_back({.buffer = state->resources->buffers[index].get(), .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {stages, access}});
            }
            return commands.synchronize({.buffers = barriers});
        };

        auto syncSharedHZB = [&]() -> Result<> {
            if (!sharedPhysicalPool) { return {}; }
            std::vector<BufferBarrierDesc> barriers;
            for (const auto& bank : state->resources->physicalPoolStorage->hzbBanks) {
                barriers.push_back({.buffer = bank.get(), .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
            }
            return commands.synchronize({.buffers = barriers});
        };
        if (dirtyPageHierarchy) {
            auto hierarchyGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM build page hierarchy") :
                RenderGraphExecutionContext::ProfileScope{};
            if (!gpuProfiler) { commands.beginDebugLabel({.name = "VSM: build page hierarchy"}); }
            if (auto r = dispatch(12, (clusterPageBitsetWords + 63u) / 64u); !r) { return std::unexpected(r.error()); }
            if (auto r = barrier({9}); !r) { return std::unexpected(r.error()); }
            if (!gpuProfiler) { commands.endDebugLabel(); }
        }
        auto buildGpu = gpuProfiler && settings.profileBuildSubstages ?
            gpuProfiler->profileScope(commands, instanceBuild ? "VSM build instance cull" : compactBuild ? "VSM build compact" : "VSM build direct") :
            RenderGraphExecutionContext::ProfileScope{};
        const bool buildTriangles = !singlePage && push.triangleCount && enabled;
        if (buildTriangles && state->streamCandidateJob.valid()) {
            const VirtualShadowMapStreamCandidateFaceGate faceGate{
                .statisticsHandle = layered ? UINT32_MAX : push.statistics,
                .pagesHandle = push.pages,
                .coarsePage = push.totalPages - 1u,
                .dirtyBitMask = layered ? (2u | 8u) : 2u};
            if (auto r = recordVirtualShadowMapStreamCandidateJob(
                    commands, *state->registry, state->streamCandidateJob, {&faceGate, 1}, gpuProfiler); !r) {
                return std::unexpected(r.error());
            }
            if (auto r = state->registry->bind(commands, state->leases); !r) {
                return std::unexpected(r.error());
            }
        }
        if (buildTriangles) {
            // A merge-only frame can directly select its short cluster list on GPU.
            const uint32_t groups = instanceBuild ? std::max(cacheDiagnostics[kVSMCacheInstanceCount],
                cacheDiagnostics[kVSMCacheMergeClusterCount]) : clusterCapacity;
            for (uint32_t base = 0; base < groups;) {
                push.workBase = instanceBuild ? base : base * 64u;
                const uint32_t count = std::min(groups - base, kDrawBatchSize);
                if (auto r = dispatch(compactBuild ? 10 : 3, count); !r) { return std::unexpected(r.error()); }
                base += count;
                if (base < groups) {
                    if (auto r = barrier(compactBuild ? std::initializer_list<size_t>{4, 7, 9} : std::initializer_list<size_t>{3, 4});
                        !r) { return std::unexpected(r.error()); }
                }
            }
        }
        if (compactBuild) {
            buildGpu.next("VSM build compact sync");
            if (buildTriangles) {
                // Both consumers share the compute-write source scope, so one
                // publication dependency can cover shader and indirect reads.
                if (auto r = barrier({9, 4, 7}, PipelineStageBits::ComputeShader | PipelineStageBits::DrawIndirect,
                        AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::IndirectRead);
                    !r) { return std::unexpected(r.error()); }
            }
            buildGpu.next("VSM build indirect");
            if (buildTriangles) {
                for (uint32_t batch = 0; batch < compactBatches; ++batch) {
                    push.workBase = batch * kDrawBatchSize;
                    if (auto r = commands.bindExecution(state->programs->compute[3]->execution(), &push, sizeof(push));
                        !r) { return std::unexpected(r.error()); }
                    auto arguments = state->resources->buffers[7]->slice({compactArgumentOffset + uint64_t(batch) * 12u, 12});
                    if (!arguments) { return std::unexpected(arguments.error()); }
                    if (auto r = commands.dispatchIndirect(*arguments); !r) { return std::unexpected(r.error()); }
                    ++computeDispatches;
                    if (batch + 1 < compactBatches) {
                        if (auto r = barrier({3, 4}); !r) { return std::unexpected(r.error()); }
                    }
                }
                // Finalize's draw arguments are disjoint from these compact dispatch arguments.
            }
        }
        buildGpu.next("VSM build finalize sync");
        if (auto r = barrier(groupedFineRaster ? std::initializer_list<size_t>{3, 4} :
            std::initializer_list<size_t>{4}); !r) { return std::unexpected(r.error()); }
        buildGpu.next("VSM build finalize");
        if (staticPageHZB) {
            const BufferBarrierDesc jobsReady{.buffer = state->resources->staticHZBJobs.get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
            if (auto r = commands.synchronize({.buffers = {&jobsReady, 1}}); !r) { return std::unexpected(r.error()); }
        }
        if (auto r = dispatch(4, (std::max(push.totalPages, push.batchCount + push.coarseBatchCount) + 63) / 64); !r) { return std::unexpected(r.error()); }
        if (!singlePage) {
            // Finalize may invalidate fine pages on work overflow. Read only its
            // completed ownership entries; no propagation thread consumes the tail.
            if (auto r = barrier({1}); !r) { return std::unexpected(r.error()); }
            if (staticPageHZB) {
                const BufferBarrierDesc jobsReady{.buffer = state->resources->staticHZBJobs.get(),
                    .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
                if (auto r = commands.synchronize({.buffers = {&jobsReady, 1}}); !r) { return std::unexpected(r.error()); }
            }
            auto mappingGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM propagate mappings") : RenderGraphExecutionContext::ProfileScope{};
            if (auto r = dispatch(11, (push.totalPages + 63u) / 64u); !r) { return std::unexpected(r.error()); }
        }
        buildGpu.next("VSM build finalize publish");
        if (auto r = barrier({3, 1, 9}, PipelineStageBits::PreRasterization | PipelineStageBits::ComputeShader, AccessBits::ShaderRead); !r) { return std::unexpected(r.error()); }
        if (auto r = barrier({7}, PipelineStageBits::DrawIndirect, AccessBits::IndirectRead); !r) { return std::unexpected(r.error()); }
        const auto rasterStages = classifyFine ? PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization :
            PipelineStageBits::PreRasterization;
        if (auto r = barrier({4}, settings.collectGPUWork ? rasterStages : PipelineStageBits::ComputeShader);
            !r) { return std::unexpected(r.error()); }
        buildGpu.end();
        if (!gpuProfiler) { commands.endDebugLabel(); }
        gpu.next("VSM raster");
        phase.next("Record VSM raster commands");
        if (rasterFeedback) {
            if (auto r = rasterFeedback->timestamp(commands); !r) { return r; }
        }
        phase.work("coarseBatches", push.coarseBatchCount);
        phase.work("fineBatches", push.batchCount);
        const uint32_t fullGeometry = push.geometry;
        const BufferBarrierDesc diagnosticReady{.buffer = state->resources->cacheDiagnostics.get(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {rasterStages | PipelineStageBits::FragmentShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
        if (auto r = commands.synchronize({.buffers = {&diagnosticReady, 1}}); !r) { return std::unexpected(r.error()); }
        // Cache compatibility includes enabled state. A previously disabled face
        // already owns cleared, shader-readable atlases. Cold faces still clear them.
        const uint32_t rasterLayers = reuse && !enabled ? 0u : (layered ? 2u : 1u);
        phase.work("recordedRasterLayers", rasterLayers);
        for (uint32_t layer = 0; layer < rasterLayers; ++layer) {
            const bool staticPass = layered && layer == 0;
            auto layerGpu = gpuProfiler && layered ? gpuProfiler->profileScope(commands,
                staticPass ? "VSM static raster" : "VSM dynamic raster and restore") : RenderGraphExecutionContext::ProfileScope{};
            auto rasterGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM raster prepare") : RenderGraphExecutionContext::ProfileScope{};
            auto* rasterTexture = staticPass ? state->resources->staticAtlas->texture.get() : state->resources->textures[0].get();
            auto* rasterView = staticPass ? state->resources->staticAtlas->view.get() : state->resources->views[0].get();
            push.geometry = layered ? cacheDiagnostics[33 + layer] : fullGeometry;
            const uint32_t rasterLayer = staticPass ? 2u : (visibilityBatches ? 4u : 0u);
            const uint32_t drawOffset = mergeStatic && !staticPass ? mergeDrawOffset : 0u;
            const uint32_t mainFineOffset = classifyFine ?
                hybridDrawOffset + (staticPass ? push.batchCount : 0u) : drawOffset;
            const bool retestHistory = twoPassHZB && reuse && enabled;
            const auto dispatchBatches = [&](ComputePipeline& pipeline, uint32_t count, uint32_t offset) -> Result<> {
                for (uint32_t batch = 0; batch < count; ++batch) {
                    push.workBase = batch * kDrawBatchSize;
                    if (auto r = commands.bindExecution(pipeline.execution(), &push, sizeof(push)); !r) { return r; }
                    auto args = state->resources->buffers[7]->slice({uint64_t(offset + batch) * 12u, 12});
                    if (!args) { return std::unexpected(args.error()); }
                    if (auto r = commands.dispatchIndirect(*args); !r) { return r; }
                    ++computeDispatches;
                }
                return {};
            };
            // The same queue is consumed by mesh draws and then reused by the
            // post classifier and by the following layer. Arguments are read by
            // DrawIndirect while classifiers append to disjoint argument slices.
            const auto syncTicketBuffers = [&]() -> Result<> {
                const SyncScope before{PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite};
                const SyncScope shaders{PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader,
                    AccessBits::ShaderRead | AccessBits::ShaderWrite};
                const BufferBarrierDesc buffers[]{
                    {.buffer = state->resources->buffers[3].get(), .before = before, .after = shaders},
                    {.buffer = state->resources->buffers[4].get(), .before = before, .after = shaders},
                    {.buffer = state->resources->cacheDiagnostics.get(), .before = before, .after = shaders},
                    {.buffer = state->resources->buffers[7].get(), .before = before,
                        .after = {PipelineStageBits::ComputeShader | PipelineStageBits::DrawIndirect,
                            AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::IndirectRead}}};
                return commands.synchronize({.buffers = buffers});
            };
            const auto buildRasterHZB = [&](bool current) -> Result<> {
                rasterGpu.next(current ? "VSM current page HZB" : "VSM history page HZB");
                BufferBarrierDesc hzb{.buffer = state->resources->rasterHZB.get(),
                    .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}};
                if (auto r = commands.synchronize({.buffers = {&hzb, 1}}); !r) { return r; }
                const uint32_t maxPages = std::min(push.totalPages - 1u, push.physicalPageCount);
                const uint32_t pageBatches = (maxPages + kDrawBatchSize - 1u) / kDrawBatchSize;
                const uint32_t pageOffset = hybridDrawOffset + 6u * push.batchCount + (staticPass ? pageBatches : 0u);
                push.rasterCoarse = rasterLayer | (current ? 8u : 0u);
                if (auto r = dispatchBatches(*state->programs->buildRasterHZB, pageBatches, pageOffset); !r) { return r; }
                push.rasterCoarse = rasterLayer;
                hzb.before = hzb.after;
                hzb.after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead};
                return commands.synchronize({.buffers = {&hzb, 1}});
            };
            push.rasterCoarse = rasterLayer;
            if (classifyFine && enabled) {
                if (auto r = syncTicketBuffers(); !r) { return r; }
                if (retestHistory) {
                    if (auto r = buildRasterHZB(false); !r) { return r; }
                }
                BufferBarrierDesc scratch{.buffer = state->resources->hybridDepth.get(),
                    .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}};
                if (clusterHybridRaster) {
                    rasterGpu.next("VSM software cluster raster");
                    if (auto r = commands.synchronize({.buffers = {&scratch, 1}}); !r) { return r; }
                    if (clusterPageRaster && !sharedPhysicalPool && push.physicalPageCount <= kDrawBatchSize) {
                        push.workBase = 0;
                        if (auto r = commands.bindExecution(state->programs->hybridClear->execution(), &push, sizeof(push)); !r) { return r; }
                        auto args = state->resources->buffers[7]->slice({uint64_t(clearDrawOffset) * 12, 12});
                        if (!args) { return std::unexpected(args.error()); }
                        if (auto r = commands.dispatchIndirect(*args); !r) { return r; }
                        ++computeDispatches;
                    } else {
                        const uint32_t scratchPages = hybridScratchPageCount(push.physicalPageCount, push.pageSize);
                        for (uint32_t base = 0; base < scratchPages; base += kDrawBatchSize) {
                            push.workBase = base;
                            if (auto r = commands.bindExecution(state->programs->hybridClear->execution(), &push, sizeof(push)); !r) { return r; }
                            if (auto r = commands.dispatch(std::min(scratchPages - base, kDrawBatchSize)); !r) { return r; }
                            ++computeDispatches;
                        }
                    }
                    scratch.before = scratch.after;
                    scratch.after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite};
                    if (auto r = commands.synchronize({.buffers = {&scratch, 1}}); !r) { return r; }
                } else { rasterGpu.next("VSM main cluster HZB cull"); }
                if (auto r = dispatchBatches(*state->programs->hybridRaster, push.batchCount, drawOffset); !r) { return r; }
                if (clusterHybridRaster) {
                    scratch.before = scratch.after;
                    scratch.after = {PipelineStageBits::FragmentShader, AccessBits::ShaderRead};
                    if (auto r = commands.synchronize({.buffers = {&scratch, 1}}); !r) { return r; }
                }
                if (auto r = syncTicketBuffers(); !r) { return r; }
            }
            StreamVoxelVSMInputs voxelVsmInputs{};
            const bool renderVsmVoxelsSw = enabled && state->useVoxelSwRaster && voxelCasters.valid();
            const bool renderVsmVoxelsHw = enabled && !renderVsmVoxelsSw && voxelRasterizer && voxelCasters.valid();
            if (renderVsmVoxelsSw || renderVsmVoxelsHw) {
                const uint32_t paddedAxis = std::bit_ceil(std::max(1u, push.virtualPagesPerAxis));
                const uint32_t voxPageHierarchyLevelWords = 4u + (paddedAxis * paddedAxis - 1u) / 3u;
                const uint32_t voxPageHierarchyOffset = push.physicalPageCount * 2u + push.totalPages +
                    (push.totalPages + 255u) / 256u + (push.totalPages + 31u) / 32u +
                    (receiverMask ? push.totalPages * 2u : 0u);
                if (renderVsmVoxelsSw) {
                    rasterGpu.next("VSM SW Nanite Voxel DDA");
                    std::string voxSwLog;
                    if (auto r = recordVSMVoxelSwBuildAndRaster(
                            commands, *state->registry, state->voxelSwLeases, state->programs->voxelSw,
                            voxelCasters,
                            state->resources->buffers[5].get(),
                            state->resources->buffers[1].get(),
                            !staticPass ? state->resources->buffers[4].get() : nullptr,
                            (dirtyPageHierarchy && !staticPass) ? state->resources->buffers[9].get() : nullptr,
                            *state->resources->swVoxelDepth,
                            *state->resources->swVoxelBin1x1,
                            *state->resources->swVoxelBinMulti,
                            *state->resources->swVoxelViewBases,
                            *state->resources->swVoxelTouchedPages,
                            *state->resources->swVoxelIndirect,
                            voxPageHierarchyOffset, voxPageHierarchyLevelWords,
                            push.clipmapCount, push.virtualPagesPerAxis,
                            push.physicalPagesX, push.physicalPagesY, push.physicalPageCount,
                            push.pageSize, push.totalPages, staticPass ? 8u : 2u, sharedPhysicalPool,
                            state->voxelSwLastPush, computeDispatches, voxSwLog); !r) {
                        spdlog::error("[VirtualShadowMaps] VSM SW Voxel build/DDA failed: {}", voxSwLog);
                        return std::unexpected(r.error());
                    }
                    if (auto r = state->registry->bind(commands, state->leases); !r) {
                        return std::unexpected(r.error());
                    }
                } else {
                    voxelVsmInputs = StreamVoxelVSMInputs{
                        .voxels = voxelCasters,
                        .projections = state->resources->buffers[5].get(),
                        .pages = state->resources->buffers[1].get(),
                        .statistics = !staticPass ? state->resources->buffers[4].get() : nullptr,
                        .owners = (dirtyPageHierarchy && !staticPass) ? state->resources->buffers[9].get() : nullptr,
                        .pageHierarchyOffset = voxPageHierarchyOffset,
                        .pageHierarchyLevelWords = voxPageHierarchyLevelWords,
                        .clipmapCount = push.clipmapCount,
                        .virtualPagesPerAxis = push.virtualPagesPerAxis,
                        .physicalPagesX = push.physicalPagesX,
                        .physicalPagesY = push.physicalPagesY,
                        .physicalPageCount = push.physicalPageCount,
                        .pageSize = push.pageSize,
                        .totalPages = push.totalPages,
                        .dirtyBitMask = staticPass ? 8u : 2u,
                        .sharedPhysicalPool = sharedPhysicalPool,
                    };
                    rasterGpu.next("VSM build Nanite Voxel quads");
                    std::string voxBuildLog;
                    if (auto r = voxelRasterizer->recordBuildWork(commands, voxelVsmInputs, voxBuildLog); !r) {
                        spdlog::error("[VirtualShadowMaps] VSM Voxel build work failed: {}", voxBuildLog);
                        return std::unexpected(r.error());
                    }
                    if (auto r = state->registry->bind(commands, state->leases); !r) {
                        return std::unexpected(r.error());
                    }
                    ++computeDispatches;
                }
            }
            StreamPatchVSMInputs patchVsmInputs{};
            const bool renderVsmPatches = enabled && !staticPass && patchShadowRasterizer && adaptivePatchCasters.valid();
            if (renderVsmPatches) {
                patchVsmInputs = StreamPatchVSMInputs{
                    .patches = adaptivePatchCasters,
                    .projections = state->resources->buffers[5].get(),
                    .pages = state->resources->buffers[1].get(),
                    .clipmapCount = push.clipmapCount,
                    .physicalPagesX = push.physicalPagesX,
                    .physicalPagesY = push.physicalPagesY,
                    .physicalPageCount = push.physicalPageCount,
                    .pageSize = push.pageSize,
                    .totalPages = push.totalPages,
                    .dirtyBitMask = 2u | 8u,
                    .sharedPhysicalPool = sharedPhysicalPool,
                };
                rasterGpu.next("VSM build Adaptive Patch shadows");
                std::string patchBuildLog;
                if (auto r = patchShadowRasterizer->recordBuildWork(commands, patchVsmInputs, patchBuildLog); !r) {
                    spdlog::error("[VirtualShadowMaps] VSM Adaptive Patch build work failed: {}", patchBuildLog);
                    return std::unexpected(r.error());
                }
                if (auto r = state->registry->bind(commands, state->leases); !r) {
                    return std::unexpected(r.error());
                }
                ++computeDispatches;
            }
            const auto draw = [&](bool mainPass) -> Result<> {
                const bool loadDepth = !mainPass || reuse || sharedPhysicalPool;
                const TextureBarrierDesc depthBegin{.texture = rasterTexture, .oldLayout = loadDepth ? TextureLayout::ShaderRead : TextureLayout::Undefined,
                    .newLayout = TextureLayout::DepthStencilAttachment,
                    .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                    .after = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilRead | AccessBits::DepthStencilWrite},
                    .range = {0, 1, 0, rasterTexture->desc().layerCount}};
                if (auto r = commands.synchronize({.textures = {&depthBegin, 1}}); !r) { return std::unexpected(r.error()); }
                const Rect area{.width = push.physicalPagesX * push.pageSize, .height = push.physicalPagesY * push.pageSize};
                const RenderingAttachmentDesc attachment{.view = rasterView, .layout = TextureLayout::DepthStencilAttachment,
                    .loadOp = loadDepth ? LoadOp::Load : LoadOp::Clear, .storeOp = StoreOp::Store, .clearDepth = 0};
                if (!gpuProfiler) { commands.beginDebugLabel({.name = mainPass ? "VSM: dirty coarse and fine depth" : "VSM: recovered fine depth"}); }
                if (auto r = commands.beginRendering({.renderArea = area, .depthStencilAttachment = &attachment, .layerCount = rasterTexture->desc().layerCount}); !r) { return std::unexpected(r.error()); }
                ++renderingPasses;
                if (auto r = commands.setViewport({.width = float(area.width), .height = float(area.height), .maxDepth = 1}); !r) { return std::unexpected(r.error()); }
                commands.setScissor(area);
                if (enabled && mainPass) {
                    rasterGpu.next("VSM raster clear and restore");
                    if (clusterHybridRaster || reuse || sharedPhysicalPool || (layered && !staticPass)) {
                        push.rasterCoarse = staticPass ? 2u : 0u;
                        push.workBase = 0;
                        if (auto r = commands.bindExecution(state->programs->clear->execution(), &push, sizeof(push)); !r) { return std::unexpected(r.error()); }
                        if (clusterPageRaster && !sharedPhysicalPool) {
                            auto args = state->resources->buffers[7]->slice({uint64_t(clearDrawOffset) * 12, 12});
                            if (!args) { return std::unexpected(args.error()); }
                            if (auto r = commands.drawMeshTasksIndirect(*args); !r) { return std::unexpected(r.error()); }
                            ++meshDraws;
                        } else {
                            for (uint32_t base = 0; base < push.physicalPageCount; base += kDrawBatchSize) {
                                push.workBase = base;
                                if (auto r = commands.bindExecution(state->programs->clear->execution(), &push, sizeof(push)); !r) { return std::unexpected(r.error()); }
                                if (auto r = commands.drawMeshTasks(std::min(kDrawBatchSize, push.physicalPageCount - base)); !r) { return std::unexpected(r.error()); }
                                ++meshDraws;
                            }
                        }
                    }
                    rasterGpu.next("VSM raster coarse");
                    push.rasterCoarse = rasterLayer | 1u;
                    for (uint32_t batch = 0; batch < push.coarseBatchCount; ++batch) {
                        push.workBase = batch * kDrawBatchSize;
                        if (auto r = commands.bindExecution(state->programs->raster->execution(), &push, sizeof(push)); !r) { return std::unexpected(r.error()); }
                        auto args = state->resources->buffers[7]->slice({uint64_t(drawOffset + push.batchCount + batch) * 12, 12});
                        if (!args) { return std::unexpected(args.error()); }
                        if (auto r = commands.drawMeshTasksIndirect(*args); !r) { return std::unexpected(r.error()); }
                        ++meshDraws;
                    }
                }
                if (enabled) {
                    rasterGpu.next(mainPass ? "VSM raster fine" : "VSM post raster fine");
                    push.rasterCoarse = rasterLayer;
                    const auto& fineRaster = groupedFineRaster ? state->programs->packedRaster : state->programs->raster;
                    const uint32_t fineDrawOffset = mainPass ? mainFineOffset : mainFineOffset + 4u * push.batchCount;
                    for (uint32_t batch = 0; batch < push.batchCount; ++batch) {
                        push.workBase = batch * kDrawBatchSize;
                        if (auto r = commands.bindExecution(fineRaster->execution(), &push, sizeof(push)); !r) { return std::unexpected(r.error()); }
                        auto args = state->resources->buffers[7]->slice({uint64_t(fineDrawOffset + batch) * 12, 12});
                        if (!args) { return std::unexpected(args.error()); }
                        if (auto r = commands.drawMeshTasksIndirect(*args); !r) { return std::unexpected(r.error()); }
                        ++meshDraws;
                    }
                }
                if (mainPass && (renderVsmVoxelsSw || renderVsmVoxelsHw)) {
                    if (renderVsmVoxelsSw) {
                        rasterGpu.next("VSM merge SW Nanite Voxels");
                        std::string voxMergeLog;
                        if (auto r = recordVSMVoxelSwMerge(
                                commands, *state->registry, state->voxelSwLeases, *state->programs->voxelSw,
                                state->voxelSwLastPush, *state->resources->swVoxelIndirect, meshDraws, voxMergeLog); !r) {
                            spdlog::error("[VirtualShadowMaps] VSM SW Voxel merge failed: {}", voxMergeLog);
                            return std::unexpected(r.error());
                        }
                        if (auto r = state->registry->bind(commands, state->leases); !r) {
                            return std::unexpected(r.error());
                        }
                    } else {
                        rasterGpu.next("VSM raster Nanite Voxels");
                        std::string voxDrawLog;
                        if (auto r = voxelRasterizer->recordDraw(commands, voxelVsmInputs, voxDrawLog); !r) {
                            spdlog::error("[VirtualShadowMaps] VSM Voxel draw failed: {}", voxDrawLog);
                            return std::unexpected(r.error());
                        }
                        ++meshDraws;
                    }
                }
                if (mainPass && renderVsmPatches) {
                    rasterGpu.next("VSM raster Adaptive Displaced Patches");
                    std::string patchDrawLog;
                    if (auto r = patchShadowRasterizer->recordDraw(commands, patchVsmInputs, patchDrawLog); !r) {
                        spdlog::error("[VirtualShadowMaps] VSM Adaptive Patch draw failed: {}", patchDrawLog);
                        return std::unexpected(r.error());
                    }
                    ++meshDraws;
                }
                rasterGpu.next("VSM raster publish");
                commands.endRendering();
                if (!gpuProfiler) { commands.endDebugLabel(); }
                const TextureBarrierDesc atlasReady{.texture = rasterTexture,
                    .oldLayout = TextureLayout::DepthStencilAttachment, .newLayout = TextureLayout::ShaderRead,
                    .before = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilWrite},
                    .after = {PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader, AccessBits::ShaderRead},
                    .range = {0, 1, 0, rasterTexture->desc().layerCount}};
                return commands.synchronize({.textures = {&atlasReady, 1}});
            };
            if (auto r = draw(true); !r) { return r; }
            if (retestHistory) {
                if (auto r = syncTicketBuffers(); !r) { return r; }
                if (auto r = buildRasterHZB(true); !r) { return r; }
                rasterGpu.next("VSM post cluster HZB retest");
                if (auto r = dispatchBatches(*state->programs->retestRasterHZB, push.batchCount,
                    mainFineOffset + 2u * push.batchCount); !r) { return r; }
                if (auto r = syncTicketBuffers(); !r) { return r; }
                if (auto r = draw(false); !r) { return r; }
            }
            rasterGpu.end();
            layerGpu.end();
            if (staticPass && staticPageHZB) {
                auto hzbGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM static page HZB") : RenderGraphExecutionContext::ProfileScope{};
                if (!gpuProfiler) { commands.beginDebugLabel({.name = "VSM static page HZB"}); }
                // Reset and Build have finished querying the old pyramid. All static
                // depth writes are available via atlasReady, including clears.
                const BufferBarrierDesc ready[]{
                    {.buffer = state->resources->staticHZB.get(), .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}},
                    {.buffer = state->resources->staticHZBJobs.get(), .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::ComputeShader | PipelineStageBits::DrawIndirect, AccessBits::ShaderRead | AccessBits::IndirectRead}},
                    {.buffer = state->resources->cacheDiagnostics.get(), .before = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}}};
                if (auto r = commands.synchronize({.buffers = ready}); !r) { return std::unexpected(r.error()); }
                if (auto r = syncSharedHZB(); !r) { return r; }
                auto args = state->resources->staticHZBJobs->slice({uint64_t(3u + push.physicalPageCount) * sizeof(uint32_t), 12});
                if (!args) { return std::unexpected(args.error()); }
                if (auto r = commands.bindExecution(state->programs->compute[13]->execution(), &push, sizeof(push)); !r) { return std::unexpected(r.error()); }
                if (auto r = commands.dispatchIndirect(*args); !r) { return std::unexpected(r.error()); }
                ++computeDispatches;
                if (auto r = syncSharedHZB(); !r) { return r; }
                if (!gpuProfiler) { commands.endDebugLabel(); }
            }
            if (staticPass && visibilityBatches) {
                auto cullGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM dynamic cluster HZB cull") : RenderGraphExecutionContext::ProfileScope{};
                if (!gpuProfiler) { commands.beginDebugLabel({.name = "VSM dynamic cluster HZB cull"}); }
                std::vector<BufferBarrierDesc> cullReady{
                    {.buffer = state->resources->staticHZB.get(), .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}},
                    {.buffer = state->resources->clusterVisibility.get(), .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}},
                    {.buffer = state->resources->cacheDiagnostics.get(), .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}}};
                if (settings.collectGPUWork) {
                    cullReady.push_back({.buffer = state->resources->buffers[4].get(),
                        .before = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization, AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
                }
                if (auto r = commands.synchronize({.buffers = cullReady}); !r) { return std::unexpected(r.error()); }
                push.geometry = cacheDiagnostics[34]; // The dynamic caster layer preserves the original cluster indices.
                for (uint32_t batch = 0; batch < visibilityBatches; ++batch) {
                    push.workBase = batch * kDrawBatchSize;
                    if (auto r = commands.bindExecution(state->programs->compute[14]->execution(), &push, sizeof(push)); !r) { return std::unexpected(r.error()); }
                    auto args = state->resources->staticHZBJobs->slice({uint64_t(6u + push.physicalPageCount + batch * 3u) * sizeof(uint32_t), 12});
                    if (!args) { return std::unexpected(args.error()); }
                    if (auto r = commands.dispatchIndirect(*args); !r) { return std::unexpected(r.error()); }
                    ++computeDispatches;
                }
                const BufferBarrierDesc masksReady{.buffer = state->resources->clusterVisibility.get(),
                    .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {rasterStages, AccessBits::ShaderRead}};
                if (auto r = commands.synchronize({.buffers = {&masksReady, 1}}); !r) { return std::unexpected(r.error()); }
                if (!gpuProfiler) { commands.endDebugLabel(); }
            }
            if (layered && staticPass) {
                std::vector<BufferBarrierDesc> layerReady{{.buffer = state->resources->cacheDiagnostics.get(),
                    .before = {PipelineStageBits::PreRasterization | PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {rasterStages | PipelineStageBits::FragmentShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}}};
                if (settings.collectGPUWork) {
                    layerReady.push_back({.buffer = state->resources->buffers[4].get(),
                        .before = {PipelineStageBits::PreRasterization | PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .after = {rasterStages, AccessBits::ShaderRead | AccessBits::ShaderWrite}});
                }
                if (auto r = commands.synchronize({.buffers = layerReady}); !r) { return std::unexpected(r.error()); }
            }
        }
        if (rasterFeedback) {
            if (auto r = rasterFeedback->timestamp(commands); !r) { return r; }
        }
        push.geometry = fullGeometry;
        push.rasterCoarse = 0;
        auto diagnosticGpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM raster diagnostics publish") : RenderGraphExecutionContext::ProfileScope{};
        const BufferBarrierDesc diagnosticPublished{.buffer = state->resources->cacheDiagnostics.get(),
            .before = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader | PipelineStageBits::Transfer,
                AccessBits::ShaderRead | AccessBits::TransferRead}};
        if (auto r = commands.synchronize({.buffers = {&diagnosticPublished, 1}}); !r) { return std::unexpected(r.error()); }
        if (settings.collectGPUWork) {
            const BufferBarrierDesc workReady{.buffer = state->resources->buffers[4].get(),
                .before = {PipelineStageBits::PreRasterization | PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::ComputeShader | PipelineStageBits::Transfer,
                    AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::TransferRead}};
            if (auto r = commands.synchronize({.buffers = {&workReady, 1}}); !r) { return std::unexpected(r.error()); }
        }
        diagnosticGpu.end();
        gpu.end();
        totals.work("faces", 1); totals.work("computeDispatches", computeDispatches);
        totals.work("prepareDispatches", 0); totals.work("meshDraws", meshDraws);
        totals.work("renderingPasses", renderingPasses);
        totals.work("computeBins", 0); totals.work("rasterBins", 0);
        return {};
    };

    if (!sharedPhysicalPool) {
        if (auto r = state->finish(); !r) { return std::unexpected(r.error()); }
        state->finish = {};
        if (gpuLOD && casters.gpuLOD->stream) {
            if (auto r = casters.gpuLOD->stream->cmdCollectShadowPageRequests(commands,
                *casters.gpuLOD->pageRequests, casters.gpuLOD->pageCount); !r) { return std::unexpected(r.error()); }
        }
    }
    phase.next("Prepare VSM cache snapshot");
    if (settings.cacheEnabled) {
        auto next = std::make_shared<Cache>();
        next->device = &device;
        if (sharedPhysicalPool) {
            next->physicalPoolStorage = poolFrame->storage;
            next->poolSerial = poolFrame->allocationSerial;
        } else {
            next->atlas = std::make_shared<ShadowAtlas>(ShadowAtlas{state->resources->textures[0], state->resources->views[0]});
            next->staticAtlas = state->resources->staticAtlas;
            next->staticHZB = state->resources->staticHZB;
        }
        next->pages = state->resources->buffers[1]; next->projections = std::move(projections); next->origins = origins;
        next->lodSelection = state->resources->lodSelection;
        next->lodStatistics = state->resources->lodStatistics;
        next->lodZeroChanges = reuseLODSelection ? state->resources->lodChanges :
            (reuse && cache_->lodZeroChanges ? cache_->lodZeroChanges : nullptr);
        next->lodPageRequestsOwner = gpuLOD ? casters.gpuLOD->owner : nullptr;
        next->lodPageRequests = gpuLOD ? casters.gpuLOD->pageRequests : nullptr;
        next->lodPageTableSerial = currentPageTableSerial;
        next->lodPageCount = gpuLOD ? casters.gpuLOD->pageCount : 0u;
        next->lodRequestsEnabled = currentRequestsEnabled;
        next->lodPackedViewMask = packedViewLOD;
        next->lodLayoutKey = gpuLOD ? casters.gpuLOD->layoutKey : 0;
        next->casterOwner = casters.owner;
        next->casters = sharedPhysicalPool ? poolFrame->casters : unchangedCasters ? cache_->casters :
            std::make_shared<const std::vector<VirtualShadowMapCasterState>>(casters.states);
        next->settings = settings; next->light = light; next->farPlane = farPlane;
        next->receiverMask = receiverMask;
        next->sceneIdentity = casters.sceneIdentity;
        next->dynamic = std::move(dynamic); next->cacheFrame = cacheFrame;
        next->recordedFrame = frame->frameIndex();
        if (trackWorldMapping) { next->worldSnapshotToken = nextWorldShadowSnapshotToken.fetch_add(1, std::memory_order_relaxed); }
        next->geometryRevision = casters.geometryRevision; next->texturePublicationRevision = casters.texturePublicationRevision;
        next->tessellationKey = casters.tessellationKey;
        next->dependencyKey = casters.dependencyKey; next->epoch = push.cacheEpoch; next->enabled = enabled;
        next->completion = frame->completion();
        next->submission = sharedPhysicalPool ? poolFrame->submission : std::make_shared<SubmissionTransaction>(nullptr, nullptr);
        if (auto r = sharedPhysicalPool ? Result<>{} : commands.addSubmissionTransaction(next->submission); !r) { return std::unexpected(r.error()); }
        state->next = next;
        pending_ = std::move(next);
    }
    phase.next("Publish VSM recording state");
    state_ = state;
    phase.next("Project VSM immediately");
    if (!deferProjection) {
        if (auto r = project(commands, {}, log, profiler, gpuProfiler); !r) { return std::unexpected(r.error()); }
    }
    phase.next("Finish VSM record");
    return VirtualShadowMapResult{state->outputTextures[0], state->resources->views[1].get(), state->outputTextures[1], state->resources->views[2].get(),
        state->resources->buffers[4].get(), state->resources->textures[0].get(), state->resources->views[0].get(), state->resources->buffers[1].get(), state->resources->buffers[5].get(), push.physicalPagesX, push.clipmapCount, push.pageSize,
        state->resources, state->resources->cacheDiagnostics.get(),
        receiverMask ? state->resources->buffers[9].get() : nullptr,
        (allocationWords + clusterPageBitsetWords) * sizeof(uint32_t),
        state->resources->lodSelection.get(), state->resources->lodStatistics.get(), state->resources->lodChanges.get(),
        gpuLOD ? casters.gpuLOD->context.clusterCount : 0, gpuLOD ? casters.gpuLOD->context.instanceCount : 0,
        packedRasterWork ? state->resources->buffers[3].get() : nullptr, packedRasterWork ? push.workCapacity : 0u};
}


} // namespace metallic::render
