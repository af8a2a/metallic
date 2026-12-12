#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Debug/LumenProbeTraceReadback.h"

#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#include "Runtime/Render/Shadow/VirtualShadowMapWorld.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/ScreenSpaceShadows.h"
#include "../../../../Shaders/Interop/ShadowRayCapture.h"
#include "../../../../Shaders/Interop/StreamCLASTessellation.h"

namespace metallic::render {
using debug::DebugFieldDesc;
using debug::DebugTypeDesc;
using debug::DebugValue;

std::unordered_map<std::string, DebugTypeDesc> renderDebugLayouts()
{
    std::unordered_map<std::string, DebugTypeDesc> result;
    auto add = [&](DebugTypeDesc type) { result.emplace(type.name, std::move(type)); };
    add({"u32", 4, {{"value", "u32", 0}}});
    add({"i32", 4, {{"value", "i32", 0}}});
    add({"u64", 8, {{"value", "u64", 0}}});
    add({"f32", 4, {{"value", "f32", 0}}});
    for (const auto& [name, scalar] : {std::pair{"float", "f32"}, {"uint", "u32"}, {"int", "i32"}}) {
        for (uint32_t count = 2; count <= 4; ++count) {
            DebugTypeDesc type{std::string(name) + std::to_string(count), count * 4};
            for (uint32_t i = 0; i < count; ++i) {
                type.fields.push_back({std::string(1, "xyzw"[i]), scalar, i * 4});
            }
            add(std::move(type));
        }
    }
    // AutoExposure.slang stores one float4 in this order through RWBufferSpan<float4>.
    // This semantic view is checked against the actual GPU pass by the inspector smoke.
    add({"AutoExposureState", 16, {{"multiplier", "f32", 0}, {"adaptedEV100", "f32", 4},
        {"targetEV100", "f32", 8}, {"luminance", "f32", 12}}});
    using ProbeTrace = LumenProbeTraceReadbackRecord;
    add({kLumenProbeTraceReadbackLayout, sizeof(ProbeTrace), {
        {"screenEnd", "f32", offsetof(ProbeTrace, screenEnd)},
        {"detailEnd", "f32", offsetof(ProbeTrace, detailEnd)},
        {"gdfMin", "f32", offsetof(ProbeTrace, gdfMin)},
        {"gdfMax", "f32", offsetof(ProbeTrace, gdfMax)},
        {"wrcRadiance", "f32", offsetof(ProbeTrace, wrcRadiance), 3},
        {"gdfHitDistance", "f32", offsetof(ProbeTrace, gdfHitDistance)},
        {"gdfClassification", "u32", offsetof(ProbeTrace, gdfClassification)},
        {"gdfHitClipmap", "u32", offsetof(ProbeTrace, gdfHitClipmap)},
        {"gdfSteps", "u32", offsetof(ProbeTrace, gdfSteps)},
        {"flags", "u32", offsetof(ProbeTrace, flags)},
        {"receiverValid", "u32", offsetof(ProbeTrace, flags), 1, 0, 1},
        {"screenInvoked", "u32", offsetof(ProbeTrace, flags), 1, 1, 1},
        {"screenAccepted", "u32", offsetof(ProbeTrace, flags), 1, 2, 1},
        {"detailInvoked", "u32", offsetof(ProbeTrace, flags), 1, 3, 1},
        {"detailAccepted", "u32", offsetof(ProbeTrace, flags), 1, 4, 1},
        {"gdfInvoked", "u32", offsetof(ProbeTrace, flags), 1, 5, 1},
        {"wrcCovered", "u32", offsetof(ProbeTrace, flags), 1, 6, 1},
        {"wrcSampled", "u32", offsetof(ProbeTrace, flags), 1, 7, 1},
        {"gdfPrefixInvoked", "u32", offsetof(ProbeTrace, flags), 1, 8, 1},
        {"gdfPrefixAccepted", "u32", offsetof(ProbeTrace, flags), 1, 9, 1},
        {"gdfPrefixClassification", "u32", offsetof(ProbeTrace, flags), 1, 10, 4},
        {"gdfPrefixRecedingRejected", "u32", offsetof(ProbeTrace, flags), 1, 14, 1},
        {"gdfPrefixMeshSDFInvoked", "u32", offsetof(ProbeTrace, flags), 1, 15, 1},
        {"gdfPrefixMeshSDFConfirmed", "u32", offsetof(ProbeTrace, flags), 1, 16, 1},
        {"gdfPrefixMeshSDFInconclusive", "u32", offsetof(ProbeTrace, flags), 1, 17, 1}}});
    add({"R8", 1, {{"r", "u8", 0}}});
    add({"R16", 2, {{"r", "u16", 0}}});
    add({"RGBA8", 4, {{"r", "u8", 0}, {"g", "u8", 1}, {"b", "u8", 2}, {"a", "u8", 3}}});
    add({"BGRA8", 4, {{"b", "u8", 0}, {"g", "u8", 1}, {"r", "u8", 2}, {"a", "u8", 3}}});
    add({"B10G11R11_UFLOAT_PACK32", 4, {{"packed", "u32", 0}}});
    add({"RGBA16F", 8, {{"r", "f16", 0}, {"g", "f16", 2}, {"b", "f16", 4}, {"a", "f16", 6}}});
    add({"RGBA32F", 16, {{"r", "f32", 0}, {"g", "f32", 4}, {"b", "f32", 8}, {"a", "f32", 12}}});
    add({"R16F", 2, {{"r", "f16", 0}}});
    add({"RG16F", 4, {{"r", "f16", 0}, {"g", "f16", 2}}});
    add({"RG32F", 8, {{"r", "f32", 0}, {"g", "f32", 4}}});
    add({"RG32U", 8, {{"r", "u32", 0}, {"g", "u32", 4}}});
    add({"RGBA32U", 16, {{"r", "u32", 0}, {"g", "u32", 4}, {"b", "u32", 8}, {"a", "u32", 12}}});
    add({"RG32I", 8, {{"r", "i32", 0}, {"g", "i32", 4}}});
    add({"RGBA32I", 16, {{"r", "i32", 0}, {"g", "i32", 4}, {"b", "i32", 8}, {"a", "i32", 12}}});
#define DEBUG_FIELD(T, F) DebugFieldDesc{#F, "u32", static_cast<uint32_t>(offsetof(T, F))}
    using Ray = ShadowRayCaptureRecord;
    add({"ShadowRayCaptureRecord", sizeof(Ray), {
        {"origin", "f32", offsetof(Ray, originX), 3}, {"tMin", "f32", offsetof(Ray, tMin)},
        {"direction", "f32", offsetof(Ray, directionX), 3}, {"tMax", "f32", offsetof(Ray, tMax)},
        DEBUG_FIELD(Ray, active), DEBUG_FIELD(Ray, hit), DEBUG_FIELD(Ray, proceedCalls), DEBUG_FIELD(Ray, nonOpaqueCandidates),
        {"rawCommittedT", "f32", offsetof(Ray, rawCommittedT)}, {"shadowDistance", "f32", offsetof(Ray, shadowDistance)},
        {"penumbra", "f32", offsetof(Ray, penumbra)}, {"visibility", "f32", offsetof(Ray, visibility)},
        DEBUG_FIELD(Ray, instanceId), DEBUG_FIELD(Ray, clusterId), DEBUG_FIELD(Ray, primitiveId), DEBUG_FIELD(Ray, acceptedCandidates)}});
    using Shadow = ScreenSpaceShadowParameters;
    add({"ScreenSpaceShadowParameters", sizeof(Shadow), {
        {"viewWords", "u32", offsetof(Shadow, view), sizeof(ViewConstants) / 4},
        {"lightWords", "u32", offsetof(Shadow, light), sizeof(GPUPunctualLight) / 4},
        {"trace", "f32", offsetof(Shadow, trace), 4}, {"control", "u32", offsetof(Shadow, control), 4},
        {"shape", "f32", offsetof(Shadow, shape), 4}}});
    using WorldFace = VirtualShadowMapWorldFace;
    add({"VirtualShadowMapWorldFace", sizeof(WorldFace), {
        DEBUG_FIELD(WorldFace, atlas), DEBUG_FIELD(WorldFace, pages), DEBUG_FIELD(WorldFace, projections),
        DEBUG_FIELD(WorldFace, statistics), DEBUG_FIELD(WorldFace, physicalPagesX), DEBUG_FIELD(WorldFace, clipmapCount),
        DEBUG_FIELD(WorldFace, pageSize), DEBUG_FIELD(WorldFace, physicalPagesY),
        DEBUG_FIELD(WorldFace, validReceiverMaskByteOffset), DEBUG_FIELD(WorldFace, cacheDiagnostics),
        DEBUG_FIELD(WorldFace, snapshotTokenLow), DEBUG_FIELD(WorldFace, snapshotTokenHigh),
        DEBUG_FIELD(WorldFace, previousSnapshotTokenLow), DEBUG_FIELD(WorldFace, previousSnapshotTokenHigh)}});
    add({"MeshletLODSelectionHeader", 16, {{"count", "u32", 0}, {"capacity", "u32", 4},
        {"candidateCount", "u32", 8}, {"overflow", "u32", 12}}});
    add({"MeshletLODSelection", sizeof(MeshletLODSelection), {
        DEBUG_FIELD(MeshletLODSelection, instanceIndex), DEBUG_FIELD(MeshletLODSelection, clusterIndex),
        DEBUG_FIELD(MeshletLODSelection, recordIndex), DEBUG_FIELD(MeshletLODSelection, geometryIndex)}});
    add({"MeshletLODGroupRecord", sizeof(MeshletLODGroupRecord), {
        {"sphere", "f32", offsetof(MeshletLODGroupRecord, sphere), 4},
        {"error", "f32", offsetof(MeshletLODGroupRecord, error)},
        DEBUG_FIELD(MeshletLODGroupRecord, level), DEBUG_FIELD(MeshletLODGroupRecord, flags)}});
    add({"CompactStreamVisibleRecord", sizeof(CompactStreamVisibleRecord), {
        {"packed", "u32", 0}, {"clusterIndex", "u32", 0, 1, 0, 5},
        {"groupIndexPlusOne", "u32", 0, 1, 5, 25}, {"rasterFlags", "u32", 0, 1, 30, 2}}});
    static_assert(sizeof(VisibleClusterRecord) == 16 && offsetof(VisibleClusterRecord, flags) == 12);
    add({"VisibleClusterRecord", sizeof(VisibleClusterRecord), {
        DEBUG_FIELD(VisibleClusterRecord, clusterIndex), DEBUG_FIELD(VisibleClusterRecord, instanceIndex),
        DEBUG_FIELD(VisibleClusterRecord, dataIndex), DEBUG_FIELD(VisibleClusterRecord, flags),
        {"source", "u32", offsetof(VisibleClusterRecord, flags), 1, 28, 2, 1, {{"1", "StreamPage"}}},
        {"drawBucket", "u32", offsetof(VisibleClusterRecord, flags), 1, 0, 4}}});
    static_assert(sizeof(StreamRequestBufferHeader) == 64);
    add({"StreamRequestBufferHeader", sizeof(StreamRequestBufferHeader), {
        DEBUG_FIELD(StreamRequestBufferHeader, maxLoadRequests), DEBUG_FIELD(StreamRequestBufferHeader, maxUnloadRequests),
        DEBUG_FIELD(StreamRequestBufferHeader, loadCounter), DEBUG_FIELD(StreamRequestBufferHeader, unloadCounter),
        DEBUG_FIELD(StreamRequestBufferHeader, frameIndex), DEBUG_FIELD(StreamRequestBufferHeader, loadOverflowCounter),
        DEBUG_FIELD(StreamRequestBufferHeader, unloadOverflowCounter), DEBUG_FIELD(StreamRequestBufferHeader, invalidPageCounter),
        DEBUG_FIELD(StreamRequestBufferHeader, lastLoadOverflowFrame), DEBUG_FIELD(StreamRequestBufferHeader, lastUnloadOverflowFrame),
        DEBUG_FIELD(StreamRequestBufferHeader, lastInvalidPageFrame),
        DEBUG_FIELD(StreamRequestBufferHeader, loadPriorityOffset), DEBUG_FIELD(StreamRequestBufferHeader, priorityTableOffset),
        DEBUG_FIELD(StreamRequestBufferHeader, prefetchRequestLimit), DEBUG_FIELD(StreamRequestBufferHeader, prefetchRequestCounter),
        DEBUG_FIELD(StreamRequestBufferHeader, prefetchDroppedCounter)}});
    static_assert(sizeof(StreamPageTableEntry) == 8);
    add({"StreamPageTableEntry", sizeof(StreamPageTableEntry), {
        DEBUG_FIELD(StreamPageTableEntry, deviceOffsetAndState), DEBUG_FIELD(StreamPageTableEntry, lastRequestFrame),
        {"state", "u32", offsetof(StreamPageTableEntry, deviceOffsetAndState), 1, 0, 3, 1,
            {{"0", "Unloaded"}, {"1", "PendingUpload"}, {"2", "Resident"}, {"3", "LockedFallback"}, {"4", "PendingUnload"}}},
        {"deviceOffset", "u32", offsetof(StreamPageTableEntry, deviceOffsetAndState), 1, 3, 29, 8}}});
    static_assert(sizeof(MeshletStreamGPUActiveHeader) == 32);
    add({"MeshletStreamGPUActiveHeader", sizeof(MeshletStreamGPUActiveHeader), {
        DEBUG_FIELD(MeshletStreamGPUActiveHeader, activeGroupCount), DEBUG_FIELD(MeshletStreamGPUActiveHeader, activeGroupCapacity),
        DEBUG_FIELD(MeshletStreamGPUActiveHeader, maxActiveGroupClusters), DEBUG_FIELD(MeshletStreamGPUActiveHeader, overflowCount),
        DEBUG_FIELD(MeshletStreamGPUActiveHeader, frameIndex),
        {"terminalFallback", "u32", offsetof(MeshletStreamGPUActiveHeader, padding0)},
        {"invalidCapacity", "u32", offsetof(MeshletStreamGPUActiveHeader, padding1)}}});
    static_assert(sizeof(MeshletStreamGPUActiveGroup) == 112 && offsetof(MeshletStreamGPUActiveGroup, world0) == 48);
    add({"MeshletStreamGPUActiveGroup", sizeof(MeshletStreamGPUActiveGroup), {
        DEBUG_FIELD(MeshletStreamGPUActiveGroup, pageDeviceOffsetBytes), DEBUG_FIELD(MeshletStreamGPUActiveGroup, pageIndex),
        DEBUG_FIELD(MeshletStreamGPUActiveGroup, clusterCount), DEBUG_FIELD(MeshletStreamGPUActiveGroup, primitiveIndex),
        DEBUG_FIELD(MeshletStreamGPUActiveGroup, lodLevel), DEBUG_FIELD(MeshletStreamGPUActiveGroup, materialIndex),
        DEBUG_FIELD(MeshletStreamGPUActiveGroup, clusterSelectionMask), DEBUG_FIELD(MeshletStreamGPUActiveGroup, flags),
        DEBUG_FIELD(MeshletStreamGPUActiveGroup, instanceIndex), DEBUG_FIELD(MeshletStreamGPUActiveGroup, gpuSceneInstanceIndex),
        {"world", "f32", offsetof(MeshletStreamGPUActiveGroup, world0), 16}}});
    add({"StreamCLASTessellationLeaf", sizeof(StreamCLASTessellationLeaf), {
        DEBUG_FIELD(StreamCLASTessellationLeaf, instanceIndex), DEBUG_FIELD(StreamCLASTessellationLeaf, pageIndex),
        DEBUG_FIELD(StreamCLASTessellationLeaf, clusterIndex), DEBUG_FIELD(StreamCLASTessellationLeaf, sourceTriangle),
        DEBUG_FIELD(StreamCLASTessellationLeaf, patch0), DEBUG_FIELD(StreamCLASTessellationLeaf, patch1),
        DEBUG_FIELD(StreamCLASTessellationLeaf, patch2), DEBUG_FIELD(StreamCLASTessellationLeaf, rates),
        DEBUG_FIELD(StreamCLASTessellationLeaf, vertexCount), DEBUG_FIELD(StreamCLASTessellationLeaf, triangleCount)}});
    add({"StreamCLASTessellationVertex", sizeof(StreamCLASTessellationVertex), {
        {"x", "f32", offsetof(StreamCLASTessellationVertex, x)},
        {"y", "f32", offsetof(StreamCLASTessellationVertex, y)},
        {"z", "f32", offsetof(StreamCLASTessellationVertex, z)},
        {"sourceU", "f32", offsetof(StreamCLASTessellationVertex, sourceU)},
        {"sourceV", "f32", offsetof(StreamCLASTessellationVertex, sourceV)}}});
    static_assert(sizeof(GPUSceneGPUGeometryRecord) == 96 && offsetof(GPUSceneGPUGeometryRecord, payload) == 32);
    add({"GPUSceneGPUGeometryRecord", sizeof(GPUSceneGPUGeometryRecord), {
        {"source", "u32", offsetof(GPUSceneGPUGeometryRecord, source), 4},
        {"counts", "u32", offsetof(GPUSceneGPUGeometryRecord, counts), 4},
        {"payload", "u32", offsetof(GPUSceneGPUGeometryRecord, payload), 4},
        {"meshletPayload", "u32", offsetof(GPUSceneGPUGeometryRecord, meshletPayload), 4},
        {"bounds", "f32", offsetof(GPUSceneGPUGeometryRecord, localBoundingSphere), 4},
        {"identity", "u32", offsetof(GPUSceneGPUGeometryRecord, identity), 4}}});
    add({"GPUSceneGPUInstanceRecord", sizeof(GPUSceneGPUInstanceRecord), {
        {"world", "f32", offsetof(GPUSceneGPUInstanceRecord, worldMatrix), 16},
        {"previousWorld", "f32", offsetof(GPUSceneGPUInstanceRecord, previousWorldMatrix), 16},
        {"bounds", "f32", offsetof(GPUSceneGPUInstanceRecord, localBoundingSphere), 4},
        {"identity", "u32", offsetof(GPUSceneGPUInstanceRecord, identity), 4}}});
    add({"GPUSceneGPUMeshletRecord", sizeof(GPUSceneGPUMeshletRecord), {
        {"ranges", "u32", offsetof(GPUSceneGPUMeshletRecord, ranges), 4},
        {"lod", "u32", offsetof(GPUSceneGPUMeshletRecord, lod), 4},
        {"bounds", "f32", offsetof(GPUSceneGPUMeshletRecord, boundingSphere), 4}}});
#undef DEBUG_FIELD
    return result;
}

void gpuDrivenDebugCheckpoint(RenderGraphExecutionContext& context, std::string_view checkpoint,
    GPUSceneSubsystem* gpuScene, GPUSceneViewId view, uint32_t frameSlot, MeshletStreamRuntime* streaming, uint32_t phase, uint64_t streamVisibleRecordBase)
{
    if (!context.debugEnabled()) { return; }
    std::vector<DebugResourceBinding> bindings;
    DebugValue values = DebugValue::object();
    if (gpuScene) {
        const auto& globals = gpuScene->globalBufferViews();
        const auto global = [&](std::string name, const GPUSceneBufferView& buffer, std::string layout) {
            if (!buffer.validFor(globals.drawSetGeneration, globals.drawSetRevision)) { return; }
            bindings.push_back({.id = "gpuScene." + context.passName() + "." + name,
                .buffer = buffer.buffer, .state = ResourceState::ShaderRead, .offset = buffer.offset, .size = buffer.size,
                .layout = std::move(layout), .allocation = buffer.generation,
                .metadata = {{"drawSetGeneration", buffer.generation}, {"drawSetRevision", buffer.revision}, {"owner", "GPUScene global upload"}}});
        };
        global("instances", globals.instances, "GPUSceneGPUInstanceRecord");
        global("geometries", globals.geometries, "GPUSceneGPUGeometryRecord");
        global("drawInstanceIds", globals.drawInstanceIds, "u32");
        GPUSceneViewGPUResourcesView resources;
        if (phase < kGPUSceneCullPhaseCount && gpuScene->viewGpuResources(view, frameSlot, resources) && resources.frameSlotInitialized) {
            const auto add = [&](std::string name, const GPUSceneBufferView& buffer, std::string layout = "u32") {
                if (!buffer.buffer) { return; }
                bindings.push_back({.id = "gpuScene." + context.passName() + "." + name,
                    .buffer = buffer.buffer, .state = ResourceState::General, .offset = buffer.offset, .size = buffer.size,
                    .layout = std::move(layout), .allocation = resources.allocationId,
                    .metadata = {{"view", view.index}, {"viewGeneration", view.generation}, {"frameSlot", frameSlot},
                        {"drawSetGeneration", buffer.generation}, {"drawSetRevision", buffer.revision}, {"phase", phase},
                        {"validity", "Capacity is not live count; counter/list describe the last instance-cull dispatch at this boundary"}}});
            };
            add("instanceVisibility", resources.instanceVisibilityStates);
            add("visibleInstanceIds", resources.visibleInstanceIds);
            add("visibleInstanceCounter", resources.visibleInstanceCounter);
            const size_t unproducedBegin = bindings.size();
            add("visibleMeshletIds", resources.phases[phase].visibleMeshletIds);
            // Each bucket publishes explicit packed worklist and indirect offsets.
            DebugValue buckets = DebugValue::array();
            for (size_t i = 0; i < resources.phases[phase].buckets.size(); ++i) {
                const auto& bucket = resources.phases[phase].buckets[i];
                add("bucket" + std::to_string(i) + ".indirect", bucket.indirectArguments);
                add("bucket" + std::to_string(i) + ".overflow", bucket.overflow);
                buckets.push_back({{"index", i}, {"offset", bucket.visibleMeshletOffset}, {"capacity", bucket.visibleMeshletCapacity}});
            }
            // These two passes use recordInstanceCull, not recordCull. The view
            // allocates meshlet worklists but these paths do not populate them.
            for (size_t i = unproducedBegin; i < bindings.size(); ++i) {
                bindings[i].metadata["captureSupported"] = false;
                bindings[i].metadata["reason"] = "This pass uses instance culling; meshlet worklists and bucket indirect arguments are not produced";
            }
            values["gpuSceneView"] = {{"id", view.index}, {"generation", view.generation}, {"allocation", resources.allocationId},
                {"frameSlot", frameSlot}, {"phase", phase}, {"buckets", buckets}};
        }
    }
    if (streaming && streaming->ready()) {
        streaming->appendDebugBindings(bindings, "streaming." + context.passName() + ".");
        for (auto& binding : bindings) {
            if (binding.layout == "CompactStreamVisibleRecord" && binding.id.starts_with("streaming.")) {
                binding.metadata["captureSupported"] = checkpoint == "AfterPass" && phase < kGPUSceneCullPhaseCount;
                binding.metadata["visibleRecordBase"] = streamVisibleRecordBase;
                binding.metadata["reason"] = "CompactStreamVisibleRecord is written during drawing; capture at AfterPass and validate sparse slots using visibility pixels";
                binding.metadata["validity"] = "Sparse storage; capacity is not a live record count";
            }
        }
        // Local resource inspection needs producer identity, not the CPU page
        // table and telemetry rebuilt at each culling/raster checkpoint.
        values["streaming"] = {{"instances", DebugValue::array({context.detailedDebugSnapshots()
            ? streaming->debugSnapshot(context.properties().value("debugStreamingPages", true))
            : streaming->debugCaptureProvenance()})}};
        values["streaming"]["instances"][0]["pass"] = context.passName();
    }
    for (auto& binding : bindings) {
        if (binding.id.starts_with("gpuScene.")) {
            binding.metadata["subsystem"] = std::string(GPUSceneSubsystem::kSubsystemId);
            binding.metadata["resourceName"] = binding.id.substr(9);
        } else if (binding.id.starts_with("streaming.")) {
            binding.metadata["subsystem"] = "render.streamer";
            binding.metadata["resourceName"] = binding.id.substr(10);
        }
    }
    context.debugCheckpoint(checkpoint, bindings, values);
}

} // namespace metallic::render
