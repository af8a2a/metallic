#pragma once

#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/StreamSkinningParameters.h"
#include "Runtime/Render/Core/StreamAssemblyParameters.h"
#include "Runtime/Render/Core/StreamVoxelParameters.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Core/RenderFrameContext.h"

#include <unordered_set>

#include "Runtime/Render/GPUDrivenRaster.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/MeshletLOD.h"
#include "Runtime/Render/Streamer/MeshletStreamCLAS.h"
#include "Runtime/Render/Streamer/StreamCLASTessellation.h"
#include "Runtime/Render/Streamer/StreamCLASSkinning.h"
#include "Runtime/Render/Streamer/StreamAssemblyExpander.h"
#include "Runtime/Render/Streamer/StreamAssemblyRayShadow.h"
#include "Runtime/Render/Streamer/StreamRecomputeTangents.h"
#include "Runtime/Render/Streamer/StreamPatchSplitter.h"
#include "Runtime/Render/Streamer/StreamPatchDiceRasterizer.h"
#include "Runtime/Render/Streamer/StreamVoxelRasterizer.h"
#include "Runtime/Render/Streamer/StreamVoxelRayTracing.h"
#include "Runtime/Render/Streamer/MeshletStreamBLASAllocator.h"
#include "Runtime/Render/Streamer/MeshletStreamResidency.h"
#include "Runtime/Render/Streamer/MeshletStreamPrefetch.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/Scene.h"
#include "../../../../Shaders/Interop/MeshletStreamBLAS.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>
#include <json.hpp>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

namespace metallic::render {

class MeshletStreamCLASPool;
class MeshletStreamRuntime;
class ScenePathTraceResources;
struct StreamSceneReadiness {
    uint32_t requiredPages = 0;
    uint32_t completedPages = 0;
    bool ready = true;
    float fraction() const { return requiredPages ? float(completedPages) / float(requiredPages) : 0.f; }
};

// Explicit per-batch ceilings for initial geometry/metadata loading so each
// recording+submit stays bounded on the main thread rather than relying on
// unbounded single-batch stalls.
struct MeshletStreamInitialLoadBatchLimits {
    uint32_t maxPagesPerBatch = 1024;
    uint64_t maxUploadBytesPerBatch = 64ull * 1024ull * 1024ull;
    uint64_t maxMetadataBytesPerBatch = 64ull * 1024ull * 1024ull;

    static constexpr MeshletStreamInitialLoadBatchLimits interactive() noexcept
    {
        return {
            .maxPagesPerBatch = 32,
            .maxUploadBytesPerBatch = 8ull * 1024ull * 1024ull,
            .maxMetadataBytesPerBatch = 8ull * 1024ull * 1024ull,
        };
    }

    constexpr bool valid() const noexcept
    {
        return maxPagesPerBatch != 0 && maxUploadBytesPerBatch != 0 &&
            maxMetadataBytesPerBatch >= 4 && (maxMetadataBytesPerBatch % 4u) == 0;
    }
};
struct DebugResourceBinding;
namespace profiling { struct WorkControlReplayBinding; }

inline constexpr const char* kMeshletStreamShaderSearchPath = PROJECT_SOURCE_DIR "/Shaders";
inline constexpr const char* kMeshletStreamShaderModuleName = "Features/GPUDriven/GPUDrivenStreamAsset";
inline constexpr const char* kMeshletStreamMeshEntryPoint = "gpuDrivenStreamAssetMeshMain";
inline constexpr const char* kMeshletStreamFragmentEntryPoint = "gpuDrivenStreamAssetFragmentMain";
inline constexpr const char* kMeshletStreamDeferredEntryPoint = "gpuDrivenStreamAssetDeferredMain";
inline constexpr const char* kMeshletStreamCompositeVertexEntryPoint =
    "gpuDrivenStreamAssetCompositeVertexMain";
inline constexpr const char* kMeshletStreamCompositeFragmentEntryPoint =
    "gpuDrivenStreamAssetCompositeFragmentMain";
inline constexpr const char* kMeshletStreamCullResetEntryPoint =
    "gpuDrivenStreamAssetCullResetMain";
inline constexpr const char* kMeshletStreamInstanceCullEntryPoint =
    "gpuDrivenStreamAssetInstanceCullMain";
inline constexpr const char* kMeshletStreamHZBEntryPoint =
    "gpuDrivenStreamAssetHzbMain";
inline constexpr const char* kMeshletStreamPageTableInitEntryPoint = "gpuDrivenStreamAssetInitializePageTableMain";
inline constexpr const char* kMeshletStreamUpdateEntryPoint = "gpuDrivenStreamAssetApplyUpdatesMain";
inline constexpr const char* kMeshletStreamTraversalEntryPoint = "gpuDrivenStreamAssetTraversalMain";
inline constexpr const char* kMeshletStreamActiveBuildEntryPoint = "gpuDrivenStreamAssetBuildActiveMain";
inline constexpr const char* kMeshletStreamCooperativeBuildEntryPoint = "streamCooperativeLodMain";
inline constexpr const char* kMeshletStreamCooperativeBuild32EntryPoint = "streamCooperativeLod32Main";
inline constexpr const char* kMeshletStreamDemandEntryPoint = "streamDistributedDemandMain";
inline constexpr const char* kMeshletStreamBLASInputEntryPoint = "gpuDrivenStreamAssetBuildBlasInputMain";
inline constexpr const char* kMeshletStreamTLASInputEntryPoint = "gpuDrivenStreamAssetBuildTlasInputMain";

inline constexpr uint32_t kMeshletStreamDebugPage = 0;
inline constexpr uint32_t kMeshletStreamDebugLOD = 1;
inline constexpr uint32_t kMeshletStreamDebugPrimitive = 2;
inline constexpr uint32_t kMeshletStreamDebugInstance = 3;
inline constexpr uint32_t kMeshletStreamDebugMeshlet = 4;
inline constexpr uint32_t kMeshletStreamDebugShaded = 5;
inline constexpr uint32_t kMeshletStreamNoDebugLODOverride = UINT32_MAX;
inline constexpr uint32_t kMeshletStreamInvalidClusterIndex = UINT32_MAX;
inline constexpr uint32_t kMeshletStreamUnloadClusterIndex = UINT32_MAX - 1u;
inline constexpr uint32_t kMeshletStreamDefaultMaxGPUPageRequests = 65536;
inline constexpr uint32_t kMeshletStreamActiveGroupResident = 1u << 0;
inline constexpr uint32_t kMeshletStreamActiveGroupLoadRequest = 1u << 1;
inline constexpr uint32_t kMeshletStreamActiveGroupUnloadRequest = 1u << 2;
inline constexpr uint32_t kMeshletStreamTraversalLoadPhase = 0;
inline constexpr uint32_t kMeshletStreamTraversalUnloadPhase = 1;
inline constexpr uint32_t kMeshletStreamActiveBuildResetPhase = 0;
inline constexpr uint32_t kMeshletStreamActiveBuildBuildPhase = 1;
inline constexpr uint32_t kMeshletStreamActiveBuildFinalizePhase = 2;
inline constexpr uint32_t kMeshletStreamActiveBuildSeedPhase = 3;
inline constexpr uint32_t kMeshletStreamActiveBuildRunPhase = 4;
inline constexpr uint32_t kMeshletStreamActiveBuildFrontierPhase = 5;
inline constexpr uint32_t kMeshletStreamActiveBuildPrefixPhase = 6;
inline constexpr uint32_t kMeshletStreamActiveBuildEmitPhase = 7;
inline constexpr uint32_t kMeshletStreamActiveBuildInitializeLODStatePhase = 8;
inline constexpr uint32_t kMeshletStreamActiveBuildPrefetchPhase = 9;
inline constexpr uint32_t kMeshletStreamActiveBuildClearPhase = 10;
inline constexpr uint32_t kMeshletStreamActiveBuildMaskPhase = 11;
inline constexpr uint32_t kMeshletStreamActiveBuildDemandResetPhase = 12;
inline constexpr uint32_t kMeshletStreamActiveBuildDemandPhase = 13;
inline constexpr uint32_t kMeshletStreamActiveBuildPersistentFrontierPhase = 14;
inline constexpr uint32_t kMeshletStreamActiveBuildPersistentFrontierTilesPhase = 15;
inline constexpr uint32_t kMeshletStreamActiveBuildPersistentFrontierCompactPhase = 16;
inline constexpr uint32_t kMeshletStreamDemandStatsWords = 32;
inline constexpr uint32_t kMeshletStreamFrontierTailHeaderWords = 64;
inline constexpr uint32_t kMeshletStreamFrontierTailInstanceWords = 8;
inline constexpr uint32_t kMeshletStreamFrontierQueueHeaderWords = 16;
inline constexpr uint32_t kMeshletStreamFrontierHeavyGroupThreshold = 256;
inline constexpr uint32_t kMeshletStreamPersistentFrontierWorkers = 256;
inline constexpr uint32_t kMeshletStreamBLASInputResetPhase = 0;
inline constexpr uint32_t kMeshletStreamBLASInputCountPhase = 1;
inline constexpr uint32_t kMeshletStreamBLASInputSetupPhase = 2;
inline constexpr uint32_t kMeshletStreamBLASInputInsertPhase = 3;
inline constexpr uint32_t kMeshletStreamBLASInputPrefixPhase = 6;
inline constexpr uint32_t kMeshletStreamBLASInputBlockPrefixPhase = 7;
inline constexpr uint32_t kMeshletStreamBLASInstanceFallback = 1u << 0;
inline constexpr uint32_t kMeshletStreamBLASInstanceDynamic = 1u << 1;
inline constexpr uint32_t kMeshletStreamBLASInstanceOverflow = 1u << 2;
inline constexpr uint32_t kMeshletStreamDefaultMaxActiveGroups = 262144;
inline constexpr uint32_t kMeshletStreamDefaultMaxRasterCandidates = 8u * 1024u * 1024u;
inline constexpr uint32_t kMeshletStreamDefaultTraversalWorkers = 1024;
inline constexpr uint32_t kMeshletStreamDefaultTraversalWorkItems = 1048576;
inline constexpr uint32_t kMeshletStreamDefaultMaxBLASBuilds = 65536;
inline constexpr uint32_t kMeshletStreamTriangleChunkSize = 64;
inline constexpr uint32_t kMeshletStreamTriangleChunkCount = 2;
inline constexpr uint32_t kMeshletStreamMaxActiveGroupClusters = 32;
inline constexpr uint32_t kMeshletStreamMaxTraversalWorkers = 65535u * 64u;
inline constexpr uint32_t kMeshletStreamMaxTraversalWorkItems = 16777216;

static_assert(
    static_cast<uint64_t>(kMeshletStreamDefaultMaxActiveGroups) *
        kMeshletStreamMaxActiveGroupClusters <=
    kVisibilityMaxRecordCount);

struct MeshletStreamGPUActiveHeader {
    uint32_t activeGroupCount = 0;
    uint32_t activeGroupCapacity = 0;
    uint32_t maxActiveGroupClusters = 0;
    uint32_t overflowCount = 0;
    uint32_t frameIndex = 0;
    uint32_t padding0 = 0;
    uint32_t padding1 = 0;
    uint32_t padding2 = 0;
};

struct MeshletStreamGPUActiveGroup {
    uint32_t pageDeviceOffsetBytes = kInvalidStreamDeviceOffsetBytes;
    uint32_t pageIndex = 0;
    uint32_t clusterCount = 0;
    uint32_t primitiveIndex = 0;
    uint32_t lodLevel = 0;
    uint32_t materialIndex = 0;
    uint32_t clusterSelectionMask = 0;
    uint32_t flags = 0;
    uint32_t instanceIndex = 0;
    uint32_t gpuSceneInstanceIndex = kMeshletStreamInvalidClusterIndex;
    uint32_t padding1 = 0;
    uint32_t padding2 = 0;
    float world0[4] = {};
    float world1[4] = {};
    float world2[4] = {};
    float world3[4] = {};
};

struct MeshletStreamGPUInstance {
    uint32_t primitiveIndex = 0;
    uint32_t materialIndex = 0;
    uint32_t visible = 0;
    uint32_t gpuSceneInstanceIndex = kMeshletStreamInvalidClusterIndex;
    float world0[4] = {};
    float world1[4] = {};
    float world2[4] = {};
    float world3[4] = {};
    float boundsCenterRadius[4] = {};
};

struct MeshletStreamGPUPrimitive {
    uint32_t lodLevelOffset = 0;
    uint32_t lodLevelCount = 0;
    uint32_t pageOffset = 0;
    uint32_t pageCount = 0;
    uint32_t fallbackPageOffset = 0;
    uint32_t fallbackPageCount = 0;
    uint32_t groupOffset = 0;
    uint32_t groupCount = 0;
    uint32_t fallbackGroupOffset = 0;
    uint32_t fallbackGroupCount = 0;
    uint32_t materialIndex = 0;
    uint32_t nodeOffset = 0;
    uint32_t nodeCount = 0;
    // Word offset in resident LOD topology and count of preorder BVH nodes.
    uint32_t lodBvhOffset = 0;
    uint32_t lodBvhNodeCount = 0;
    uint32_t lodTileOffset = UINT32_MAX;
};

struct MeshletStreamGPULODLevel {
    uint32_t pageOffset = 0;
    uint32_t pageCount = 0;
    uint32_t lodLevel = 0;
    uint32_t clusterCount = 0;
    float minBoundingSphereRadius = 0.0f;
    float minMaxQuadricError = 0.0f;
    uint32_t padding0 = 0;
    uint32_t padding1 = 0;
};

struct MeshletStreamGPUGroup {
    uint32_t primitiveIndex = 0;
    uint32_t pageIndex = 0;
    uint32_t lodLevel = 0;
    uint32_t clusterCount = 0;
    float boundsCenterRadius[4] = {};
    float maxQuadricError = 0.0f;
    uint32_t clusterRefinedOffset = 0;
    uint32_t flags = 0;
    uint32_t parentOffset = 0;
    uint32_t parentCount = 0;
    MeshletLODRefinementBounds refinementBounds;
};

struct MeshletStreamGPUNode {
    uint32_t primitiveIndex = 0;
    uint32_t childOffset = 0;
    uint32_t childCount = 0;
    uint32_t groupIndex = kMeshletStreamInvalidClusterIndex;
    float boundsCenterRadius[4] = {};
    float maxQuadricError = 0.0f;
    uint32_t lodLevel = 0;
    uint32_t padding0 = 0;
    uint32_t padding1 = 0;
};

struct MeshletStreamGPUDrawIndirect {
    uint32_t groupCountX = 0;
    uint32_t groupCountY = 1;
    uint32_t groupCountZ = 1;
};
// Entry 0: ordinary 64-triangle chunks. Entry 1: recursive tessellation tasks.
inline constexpr uint32_t kMeshletStreamDrawIndirectCommandCount = 2;

struct MeshletStreamGPUTraversalHeader {
    uint32_t readCounter = 0;
    uint32_t writeCounter = 0;
    uint32_t taskCounter = 0;
    uint32_t overflowCount = 0;
    uint32_t frameIndex = 0;
    uint32_t padding0 = 0;
    uint32_t padding1 = 0;
    uint32_t padding2 = 0;
};

struct MeshletStreamGPUTraversalWorkItem {
    uint32_t instanceIndex = 0;
    uint32_t nodeIndex = 0;
    uint32_t readyFrame = 0;
    uint32_t padding0 = 0;
};

struct MeshletStreamGPUBLASHeader {
    uint32_t clusterReferenceCount = 0;
    uint32_t blasBuildCount = 0;
    uint32_t clusterReferenceCapacity = 0;
    uint32_t overflowCount = 0;
    uint32_t frameIndex = 0;
    uint32_t padding0 = 0;
    uint32_t padding1 = 0;
    uint32_t semanticChangeCount = 0;
    uint32_t requestedClusterReferences = 0;
    uint32_t requestedInstances = 0;
    uint32_t referenceBudgetRejected = 0;
    uint32_t buildBudgetRejected = 0;
    uint32_t oversizedInstances = 0;
    uint32_t missingClasInstances = 0;
    uint32_t invalidGroups = 0;
    uint32_t liveClusterReferences = 0;
    uint32_t dirtyInstances = 0;
    uint32_t reusedInstances = 0;
    uint32_t storageRejected = 0;
    uint32_t arenaUsedBytes = 0;
    uint32_t arenaRepack = 0;
    uint32_t arenaBase = 0;
    uint32_t admittedInstances = 0;
    uint32_t publicationInvalidated = 0;
    uint32_t representationCount = 0;
    uint32_t sharingInstanceCount = 0;
    uint32_t mergedInstanceCount = 0;
    uint32_t cachedInstanceCount = 0;
    uint32_t representationGroupCount = 0;
    uint32_t representationGroupOverflow = 0;
    uint32_t cacheDependencyInvalidations = 0;
    uint32_t representationPadding = 0;
    uint32_t tessGeometryAddressLow = 0;
    uint32_t tessGeometryAddressHigh = 0;
    uint32_t tessPatchCount = 0;
    uint32_t tessRejectedInstances = 0;
    uint32_t skinGeometryAddressLow = 0;
    uint32_t skinGeometryAddressHigh = 0;
    uint32_t skinClusterCount = 0;
    uint32_t skinInstanceCount = 0;
    uint32_t voxelGeometryAddressLow = 0;
    uint32_t voxelGeometryAddressHigh = 0;
    uint32_t voxelInstanceCount = 0;
    uint32_t voxelBrickCount = 0;
};

struct MeshletStreamGPUInstanceBLAS {
    uint32_t clusterReferenceOffset = 0;
    uint32_t clusterReferenceCapacity = 0;
    uint32_t selectedClusterCount = 0;
    uint32_t insertedClusterCount = 0;
    uint32_t blasBuildIndex = kMeshletStreamInvalidClusterIndex;
    uint32_t flags = 0;
    uint32_t firstGroup = UINT32_MAX;
    uint32_t groupCount = 0;
    uint32_t previousFirstGroup = 0;
    uint32_t previousGroupCount = 0;
    uint32_t storageOffset = 0;
    uint32_t storageCapacity = 0;
    uint32_t allocationPrefix = 0;
    uint32_t packedPrefix = 0;
    uint32_t buildPrefix = 0;
    uint32_t cachedValid = 0;
};

struct MeshletStreamGPUBLASBuildInfo {
    uint32_t clusterReferencesCount = 0;
    uint32_t clusterReferencesStride = sizeof(uint64_t);
    uint32_t clusterReferencesAddressLow = 0;
    uint32_t clusterReferencesAddressHigh = 0;
};

// RT cuts are independent of raster instances. A record owns one complete
// primitive cut; the three slots are merged, shared and discrete cached cuts.
inline constexpr uint32_t kMeshletStreamRTRepresentationsPerPrimitive = 3;
struct MeshletStreamGPURTRepresentationGroup {
    uint32_t pageIndex = 0;
    uint32_t clusterMask = 0;
    uint32_t clusterCount = 0;
    uint32_t representationIndex = 0;
};

struct MeshletStreamGPURTRepresentationLODMetadata {
    float boundsCenterRadius[4] = {};
    float errorAndPadding[4] = {};
};

// Demand metadata, independent of owner identity, cached cuts and admission.
// Stored after the instance records in rtRepresentationState, one per owner.
// Positive float bits preserve ordering for GPU atomic max/min. Error key zero
// means no consumers; otherwise asfloat(key - 1) is the estimated terminal
// fallback error in render pixels (including an eligible, exact zero error).
struct MeshletStreamGPURTRepresentationImportance {
    uint32_t fallbackErrorKey = 0;
    uint32_t nearestSurfaceDistanceBits = 0x7f7fffffu;
    uint32_t maxCoverageBits = 0;
    uint32_t consumerCount = 0;
    uint32_t frustumVisibleConsumerCount = 0;
    uint32_t offscreenConsumerCount = 0;
};
inline constexpr uint32_t kMeshletStreamRTImportanceWords = 6;
// changed/reused/current first changed owner*3+word, then retained last mismatch:
// previous/current key, GPU frame, owner*3+word.
inline constexpr uint32_t kMeshletStreamRTPriorityControlWords = 7;
static_assert(sizeof(MeshletStreamGPURTRepresentationImportance) ==
    kMeshletStreamRTImportanceWords * sizeof(uint32_t));

inline constexpr uint32_t kMeshletStreamParamEnableGpuLodSelection = 1u << 0u;
inline constexpr uint32_t kMeshletStreamParamEnableGpuUnloadRequests = 1u << 1u;
inline constexpr uint32_t kMeshletStreamParamEnableLodTransitionTelemetry = 1u << 2u;
inline constexpr uint32_t kMeshletStreamParamEnableTerminalMaskDiagnostics = 1u << 3u;
inline constexpr uint32_t kMeshletStreamParamSplitFrontier = 1u << 4u;
inline constexpr uint32_t kMeshletStreamParamEnableFrontierTailDiagnostics = 1u << 5u;
inline constexpr uint32_t kMeshletStreamParamPersistentFrontierQueue = 1u << 6u;

struct alignas(16) MeshletStreamGPUParams {
    ViewCameraConstants culling;
    float clearColor[4] = {};
    uint32_t debugColorMode = kMeshletStreamDebugPage;
    uint32_t pageBufferBytes = 0;
    uint32_t flags = kMeshletStreamParamEnableGpuLodSelection | kMeshletStreamParamEnableGpuUnloadRequests;
    uint32_t frameIndex = 0;
    ViewCameraConstants previous;
    // render.eye[3] / render.center[3] carry pixel jitterX / jitterY when render.viewport[1] > 0.
    ViewCameraConstants render;
    float prefetchParams[4] = {}; // Frustum expansion, LOD error scale, enabled, forecast pose valid.
    float prefetchEye[4] = {};
    float prefetchCenter[4] = {};
    float prefetchUp[4] = {};
    uint32_t drawTaskCount = 0;
    uint32_t activeGroupCount = 0;
    uint32_t maxActiveGroupClusters = 0;
    uint32_t sceneInstanceCount = 0;
    uint32_t scenePrimitiveCount = 0;
    uint32_t sceneLodLevelCount = 0;
    uint32_t scenePageCount = 0;
    uint32_t selectedLodLevel = kMeshletStreamNoDebugLODOverride;
    uint32_t sceneGroupCount = 0;
    uint32_t maxPrimitiveGroupCount = 0;
    uint32_t sceneNodeCount = 0;
    uint32_t traversalWorkerCount = 0;
    uint32_t traversalWorkCapacity = 0;
    uint32_t blasClusterReferenceCapacity = 0;
    float lodPixelError = 1.5f; // Resolved internal render-pixel threshold (GPU ABI).
    uint32_t lodTopologyBuffer = UINT32_MAX;
    uint32_t lodStateBuffer = UINT32_MAX;
    uint32_t lodInstanceOffsetsOffset = 0;
    uint32_t demandBuffer = UINT32_MAX;
    uint32_t demandTaskOffset = 0; // Tile root indices in LOD topology, grouped by instance.
    uint32_t demandInstanceOffsetsOffset = 0; // Group/tile bit bases and task start/count per instance.
    uint32_t demandStatsBuffer = UINT32_MAX;
    uint32_t maxBlasClustersPerBuild = 0;
    uint32_t blasStorageAddressLow = 0;
    uint32_t blasStorageAddressHigh = 0;
    uint32_t gpuSceneInstanceBufferIndexPlusOne = 0;
    float previousLodPixelError = 1.5f;
    // RT selection may replace an ancestor only after the finer CLAS is published.
    uint32_t rayClasPageTableBuffer = UINT32_MAX;
    float rtOffscreenErrorScale = 2.0f;
    float rtLodHysteresis = 0.2f;
    // Bits 0/1: RT policy and visible raster quality.
    uint32_t rtLodFlags = 0;
    uint32_t rtLodPolicyRevision = 1;
    uint32_t rtLodFrameToken = 0;
    uint32_t rtRepresentationBuffer = UINT32_MAX;
    uint32_t rtRepresentationGroupBuffer = UINT32_MAX;
    uint32_t rtRepresentationHeaderBuffer = UINT32_MAX;
    uint32_t rtRepresentationStateBuffer = UINT32_MAX;
    uint32_t rtRepresentationMetadataBuffer = UINT32_MAX;
    uint32_t rtRepresentationCount = 0;
    uint32_t rtRepresentationGroupCapacity = 0;
    uint32_t rtRepresentationCacheBuffer = UINT32_MAX;
    uint32_t frontierTailBuffer = UINT32_MAX;
    uint32_t frontierQueueBuffer = UINT32_MAX;
    uint32_t frontierQueueCapacity = 0;
};

struct MeshletStreamGPURasterBindings {
    uint32_t visibleClusterBuffer = 0;
    uint32_t instanceVisibilityBuffer = 0;
    uint32_t hzbBuffer0 = 0;
    uint32_t hzbBuffer1 = 0;
    uint32_t depthImage = 0;
    uint32_t visibilityImage = 0;
    uint32_t deferredColorBuffer = 0;
    uint32_t visibleInstanceIdsBuffer = 0;
    // Stream records keep a local storage index while visibility IDs address
    // the common resident + stream record namespace.
    uint32_t visibleRecordBase = 0;
    uint32_t visibleRecordCapacity = 0;
    uint32_t hzbMipCount = 0;
    uint32_t hzbValid = 0;
    uint32_t cullingFlags = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t visibleInstanceCounterBuffer = 0;
    uint32_t gpuSceneInstanceBuffer = UINT32_MAX;
    uint32_t tessellationBuffer = UINT32_MAX;
    float displacementBound = 0.0f;
    uint32_t classificationFlags = 0; // bit 0: disable metadata fast classification
    uint32_t materialBuffer = UINT32_MAX;
    uint32_t materialTextureRemapBuffer = UINT32_MAX;
    uint32_t materialTextureCount = 0;
    uint32_t coverageInputs = UINT32_MAX;
    uint32_t candidateInstanceIdsBuffer = UINT32_MAX;
    uint32_t candidateInstanceCount = 0;
    uint32_t instanceVisibilityResetCount = 0;
    uint32_t viewConstantsBuffer = UINT32_MAX;
    uint32_t oitHeadBuffer = UINT32_MAX;
    uint32_t oitNodeBuffer = UINT32_MAX;
    uint32_t oitNodeCapacity = 0;
    uint32_t oitHeadCapacity = 0;
    uint32_t skinInstancesBuffer = UINT32_MAX;
    uint32_t skinBonesBuffer = UINT32_MAX;
    uint32_t skinWeightsBuffer = UINT32_MAX;
    uint32_t skinPageTableBuffer = UINT32_MAX;
};

// Full scene geometry for an independent shadow view. This deliberately omits
// the camera's active cut and visible records. The publisher supplies ownership.
struct MeshletStreamShadowGeometryView {
    Buffer* instanceBuffer = nullptr;
    Buffer* pageBuffer = nullptr;
    Buffer* pageTableBuffer = nullptr;
    const scene::MeshletStreamAsset* asset = nullptr;
    uint32_t pageBufferBytes = 0;
    // Full instance mapping published by syncRuntimeScene, including composed
    // scene rebasing. Valid for this same-frame borrowed view.
    std::span<const uint32_t> runtimeRenderNodeIndices;
    uint64_t runtimeRenderNodeRevision = 0;
    // Empty in the default mode. Otherwise this is indexed by cooked instance.
    std::span<const uint8_t> publishedRegionInstances;
    uint64_t publishedRegionRevision = 0;
    // Ordinary refined-page streaming does not change this token.
    uint64_t geometryRevision = 0;
    // Advances whenever a GPU page table entry referenced by triangle shadow
    // casters is initialized or patched (ignores voxel-backed assembly pages).
    uint32_t pageTableMutationSerial = 0;
    // Advances whenever instanceBuffer is rewritten (transforms, visibility, materials).
    uint64_t instanceStateRevision = 0;
    StreamSkinningBindingView skinning{};
    uint64_t skinningRevision = 0;
    StreamAssemblyBindingView assembly{};
    uint64_t assemblyRevision = 0;
    StreamVoxelBindingView voxel{};
    Buffer* voxelDynamicInstancesBuffer = nullptr;
    Buffer* voxelStatsBuffer = nullptr;
    uint64_t voxelRevision = 0;
    std::shared_ptr<MeshletStreamRuntime> owner;

    bool valid() const
    {
        return instanceBuffer && pageBuffer && pageTableBuffer && asset && owner;
    }
};

// Non-owning resources required by a unified deferred consumer. The stream
// runtime retains ownership; a consumer registers these buffers in its own
// bindless heap so one deferred dispatch can decode both resident and streamed
// visibility IDs.
struct MeshletStreamDeferredGPUResourcesView {
    Buffer* instanceBuffer = nullptr;
    Buffer* pageBuffer = nullptr;
    Buffer* activeGroupBuffer = nullptr;
    Buffer* pageTableBuffer = nullptr;
    Buffer* activeHeaderBuffer = nullptr;
    Buffer* paramsBuffer = nullptr;
    Buffer* visibleClusterBuffer = nullptr;
    uint32_t visibleRecordCapacity = 0;
    RayTracingAccelerationStructure* accelerationStructure = nullptr;
    Buffer* shadingChangeBuffer = nullptr;
    StreamSkinningBindingView skinning{};
    Buffer* assemblyTransformsBuffer = nullptr;
    StreamVoxelBindingView voxel{};
    Buffer* voxelVisibleBricksBuffer = nullptr;
    Buffer* voxelDynamicInstancesBuffer = nullptr;
    Buffer* recomputeClusterOffsetsBuffer = nullptr;
    Buffer* recomputeNormalsBuffer = nullptr;

    bool valid() const
    {
        return pageBuffer != nullptr &&
            activeGroupBuffer != nullptr &&
            pageTableBuffer != nullptr &&
            activeHeaderBuffer != nullptr &&
            paramsBuffer != nullptr &&
            visibleClusterBuffer != nullptr &&
            visibleRecordCapacity != 0;
    }
};

enum MeshletStreamInstanceMetaFlags : uint32_t {
    kMeshletStreamInstanceDoubleSided = 1u << 0,
    kMeshletStreamInstanceAlphaMasked = 1u << 1,
    kMeshletStreamInstanceAlphaBlend  = 1u << 2,
    kMeshletStreamInstanceVisible     = 1u << 3,
    kMeshletStreamInstanceCastShadow  = 1u << 4,
    kMeshletStreamInstanceMoving      = 1u << 5,
};

// Semantic 8-bit TLAS instance visibility mask shared across CLAS, Standard Triangle BLAS,
// Groom TLAS instances, and Lumen inline RayQuery passes. All non-Lumen callers pass 0xffu,
// so any visible instance with a non-zero semantic mask remains visible to non-Lumen passes.
enum MeshletStreamTLASMask : uint32_t {
    kMeshletStreamTLASMaskOpaque      = 1u << 0, // 0x01: visible opaque mesh (!AlphaMasked && !AlphaBlend)
    kMeshletStreamTLASMaskAlphaMasked = 1u << 1, // 0x02: visible alpha-masked mesh (alphaMode == MASK)
    kMeshletStreamTLASMaskAlphaBlend  = 1u << 2, // 0x04: visible alpha-blend mesh (alphaMode == BLEND)
    kMeshletStreamTLASMaskCastShadow  = 1u << 3, // 0x08: visible shadow-casting mesh (visible && !AlphaBlend)
    kMeshletStreamTLASMaskGroom       = 1u << 4, // 0x10: hair groom curve BLAS instance
    kMeshletStreamTLASMaskDoubleSided = 1u << 5, // 0x20: visible double-sided mesh
};

struct MeshletStreamInstanceMeta {
    uint32_t objectId = UINT32_MAX;
    uint32_t flags = 0;
};
static_assert(sizeof(MeshletStreamInstanceMeta) == 8);

struct MeshletStreamRayTracingView {
    MeshletStreamDeferredGPUResourcesView stream;
    Buffer* instanceMetaBuffer = nullptr;
    uint32_t instanceMetaCount = 0;
    bool gpuSceneOpaqueClassified = false;
    bool hasTessellationSidecar = false;
    bool hasSkinningSidecar = false;
    bool hasVoxelSidecar = false;
    bool hasGroomInstance = false;

    bool valid() const
    {
        return stream.pageBuffer != nullptr &&
            stream.pageTableBuffer != nullptr &&
            instanceMetaBuffer != nullptr &&
            instanceMetaCount != 0;
    }
};

struct MeshletStreamUserPush {
    uint32_t pageBuffer = 0;
    uint32_t activeGroupBuffer = 0;
    uint32_t pageTableBuffer = 0;
    uint32_t paramsBuffer = 0;
    uint32_t requestBuffer = 0;
    uint32_t residentPageBuffer = 0;
    uint32_t updateBuffer = 0;
    uint32_t activeHeaderBuffer = 0;
    uint32_t instanceBuffer = 0;
    uint32_t primitiveBuffer = 0;
    uint32_t lodLevelBuffer = 0;
    uint32_t groupBuffer = 0;
    uint32_t nodeBuffer = 0;
    uint32_t drawIndirectBuffer = 0;
    uint32_t traversalHeaderBuffer = 0;
    uint32_t traversalWorkBuffer = 0;
    uint32_t clasAddressBuffer = 0;
    uint32_t clasPageTableBuffer = 0;
    uint32_t blasHeaderBuffer = 0;
    uint32_t instanceBlasBuffer = 0;
    uint32_t blasBuildInfoBuffer = 0;
    uint32_t blasClusterReferenceBuffer = 0;
    uint32_t fallbackBlasAddressBuffer = 0;
    uint32_t dynamicBlasAddressBuffer = 0;
    uint32_t tlasInstanceBuffer = 0;
    uint32_t traversalPhase = kMeshletStreamTraversalLoadPhase;
    uint32_t activeBuildPhase = kMeshletStreamActiveBuildBuildPhase;
    uint32_t rasterBindingsBuffer = UINT32_MAX;
    uint32_t hybridQueueBuffer = UINT32_MAX;
    uint32_t hybridClusterBuffer = UINT32_MAX;
    uint32_t clasPublicationRevision = 0;
    float tessellationEdgePixels = 8.0f;
    uint32_t tessellationMaxFactor = 4;
    uint32_t tessellationMaxSplitDepth = 2;
    uint32_t pageTableMutationSerial = 1;
};

static_assert(sizeof(MeshletStreamGPUActiveHeader) == 32);
static_assert(sizeof(MeshletStreamGPUActiveGroup) == 112);
static_assert(sizeof(MeshletStreamGPUInstance) == 96);
static_assert(sizeof(MeshletStreamGPUPrimitive) == 64);
static_assert(sizeof(MeshletStreamGPULODLevel) == 32);
static_assert(sizeof(MeshletStreamGPUGroup) == 76);
static_assert(sizeof(MeshletStreamGPUNode) == 48);
static_assert(sizeof(MeshletStreamGPUDrawIndirect) == 12);
static_assert(sizeof(MeshletStreamGPUTraversalHeader) == 32);
static_assert(sizeof(MeshletStreamGPUTraversalWorkItem) == 16);
static_assert(sizeof(MeshletStreamGPUBLASHeader) == 176);
static_assert(offsetof(MeshletStreamGPUBLASHeader, semanticChangeCount) ==
    METALLIC_STREAM_BLAS_SEMANTIC_CHANGE_WORD * sizeof(uint32_t));
static_assert(sizeof(MeshletStreamGPUInstanceBLAS) == 64);
static_assert(sizeof(MeshletStreamGPUBLASBuildInfo) == 16);
static_assert(sizeof(StreamPageTableEntry) == 8);
static_assert(sizeof(MeshletStreamGPUParams) == 512);
static_assert(sizeof(MeshletStreamGPURTRepresentationGroup) == 16);
static_assert(sizeof(MeshletStreamGPURTRepresentationLODMetadata) == 32);
// VisibilityStreamDecode.slang reads the pool capacity from the immutable frame params.
static_assert(offsetof(MeshletStreamGPUParams, pageBufferBytes) == 100);
static_assert(offsetof(MeshletStreamGPUParams, previous) == 112);
static_assert(offsetof(MeshletStreamGPUParams, render) == 192);
static_assert(offsetof(MeshletStreamGPUParams, prefetchEye) == 288);
static_assert(offsetof(MeshletStreamGPUParams, gpuSceneInstanceBufferIndexPlusOne) == 436);
static_assert(offsetof(MeshletStreamGPUParams, rtRepresentationCacheBuffer) == 496);
static_assert(offsetof(MeshletStreamGPUParams, frontierTailBuffer) == 500);
static_assert(offsetof(MeshletStreamGPUParams, frontierQueueBuffer) == 504);
static_assert(offsetof(MeshletStreamGPUParams, frontierQueueCapacity) == 508);
static_assert(sizeof(MeshletStreamGPURasterBindings) == 144);
static_assert(sizeof(MeshletStreamUserPush) == 140);

struct MeshletStreamRegionRange {
    uint32_t firstInstance = 0;
    uint32_t instanceCount = 0;
    bool operator==(const MeshletStreamRegionRange&) const = default;
};

struct MeshletStreamRuntimeDesc {
    std::filesystem::path sourcePath;
    std::filesystem::path streamAssetPath;
    bool autoBuildStreamAsset = false;
    uint64_t maxResidentBytes = 0;
    uint32_t maxResidentPages = 4096;
    uint32_t maxLockedFallbackPages = 1024;
    uint32_t maxPageUploadsPerFrame = 64;
    uint64_t maxUploadBytesPerFrame = 8ull * 1024ull * 1024ull; // Zero disables the byte limit.
    uint32_t maxGpuPageRequests = kMeshletStreamDefaultMaxGPUPageRequests;
    uint32_t maxGpuPageUnloadRequests = kMeshletStreamDefaultMaxGPUPageRequests;
    uint32_t maxActiveGroups = kMeshletStreamDefaultMaxActiveGroups;
    // Candidate/bin scratch is independent of the padded visibility record namespace.
    // Zero restores legacy sizing. The resolved capacity also covers per-group masks.
    uint32_t maxRasterCandidates = kMeshletStreamDefaultMaxRasterCandidates;
    uint32_t maxTraversalWorkers = kMeshletStreamDefaultTraversalWorkers;
    uint32_t maxTraversalWorkItems = kMeshletStreamDefaultTraversalWorkItems;
    uint32_t pageLoadConcurrency = 2;
    uint32_t maxPageLoadsInFlight = 128;
    uint32_t queuedFrameCount = 3;
    bool enableClusterRtx = false;
    bool asyncComputePreferred = true;
    bool asyncFeedbackReadback = false;
    bool enableClas = false; // Build resident CLAS independently of per-frame BLAS/TLAS.
    bool compactClas = false;
    uint32_t coldPageRetentionFrames = 0; // Zero preserves budget-only eviction.
    bool adaptivePageRetention = true; // Bounded headroom/cache retention when cold reclaim is enabled.
    uint64_t maxClasBytes = 512ull * 1024ull * 1024ull;
    uint64_t startClasBytes = 0;
    uint64_t growClasBytes = 64ull * 1024ull * 1024ull;
    uint32_t clasEmptyChunkRetentionFrames = 0;
    uint64_t persistentClasGrowBytes = 0;
    uint32_t maxClasBuildClusters = 0;
    uint32_t maxBlasClusterReferences = 0;
    uint64_t maxBlasBytes = 512ull * 1024ull * 1024ull;
    // Separate hard cap for dirty implicit build output. Both arenas are charged
    // to device memory; this cap does not reduce the selected RT cut on failure.
    uint64_t maxBlasStagingBytes = 512ull * 1024ull * 1024ull;
    uint32_t maxBlasBuilds = kMeshletStreamDefaultMaxBLASBuilds;
    uint64_t maxFallbackBlasBytes = 512ull * 1024ull * 1024ull;
    bool screenSpacePagePriority = true;
    bool viewDrivenPageDemand = true;
    bool distributedPageDemand = true; // Ordered safe cut consumes the independent demand bitmap.
    uint32_t distributedDemandMinGroups = 65536; // Zero forces distribution; otherwise use completed request feedback.
    bool measurePageLatency = true;
    bool lowLatencyRequests = true;
    bool completionDrivenUploads = true;
    bool enableGpuDecompression = false; // Opt-in GPU-ready assets; unsupported devices decode on CPU.
    uint64_t gpuDecompressionMinBatchBytes = 1024 * 1024;
    bool prefetchPages = true;
    bool predictivePrefetch = true;
    bool enableLodTransitionTelemetry = false; // Optional per-instance/group history allocation.
    uint32_t rasterMaterialTextureCapacity = 0;
    bool compactShadingAttributes = false;
    // RenderGraph factories enable this by default; raw descriptors keep the
    // existing direct-call initialization contract. Upload immutable groups/topology
    // once through the initial loader. Direct
    // callers must pump it (metadataOnly preserves lazy roots) before cmdBeginFrame.
    bool deviceImmutableMetadata = false;
    // The subsystem drains a dedicated root-loading queue after scene/pass
    // replacement, before graph recording. Direct callers may use the loader.
    bool initialLoad = true;
    std::vector<MeshletStreamRegionRange> regions;
    std::vector<uint32_t> initialRegions;

    bool operator==(const MeshletStreamRuntimeDesc&) const = default;
};

struct MeshletStreamCameraDesc {
    float3 eye{0.0f, 0.0f, 0.0f};
    float3 center{0.0f, 0.0f, -1.0f};
    float3 up{0.0f, 1.0f, 0.0f};
    float fovDegrees = 60.0f;
    float znear = 0.1f;
    float zfar = 1000.0f;
    bool orthographic = false;
    float orthoHeight = 10.0f;
};

struct MeshletStreamFrameDesc {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t displayHeight = 0; // Final viewport height; zero uses the render height.
    uint32_t selectedLodLevel = kMeshletStreamNoDebugLODOverride;
    bool enableGpuLodSelection = true;
    float lodPixelError = 1.5f; // Display viewport pixels, before lodBias.
    float lodBias = 0.0f;
    float rtOffscreenErrorScale = 2.0f; // Multiplies the RT pixel budget outside the primary frustum.
    float rtLodHysteresis = 0.2f; // Refine at T; coarsen below T * (1 - hysteresis).
    bool preserveRasterLod = false; // Shared raster/RT cuts preserve visible raster projection quality.
    bool terminalMaskDiagnostics = false; // Untimed ready/eligible/query counters only.
    bool frontierTailDiagnostics = false; // Opt-in per-instance frontier tail & histogram stats.
    bool persistentFrontierQueue = false; // Opt-in cross-instance persistent frontier queue A/B candidate (default off).
    uint32_t debugColorMode = kMeshletStreamDebugPage;
    MeshletStreamCameraDesc camera;
    MeshletStreamCameraDesc renderCamera;
    bool useSeparateRenderCamera = false;
    float jitterX = 0.0f;
    float jitterY = 0.0f;
    // Diagnostic raster A/B: retain the last published GPU cut and page mappings.
    bool freezeRasterSnapshot = false;
    // Diagnostic source freeze retains geometry/CLAS/raster cut, but rebuilds RT policy and AS.
    bool freezeSourceResidency = false;
    // Measure demand against frozen source mappings while still evaluating cuts.
    bool benchmarkDemandTraversal = false;
    // Allow quiescent static-cut reuse and smooth moving-frame RT/BLAS hysteresis
    // skipping. RenderGraph callers enable this; raw direct callers default false
    // to preserve per-frame GPU traversal and RT LOD history token inspection.
    bool allowTemporalCutReuse = false;
    // Emit procedural Nanite Voxel AABB instances into the TLAS. RenderGraph sets
    // this false when every active downstream TLAS consumer is triangle-only
    // (e.g. RayTracedShadowPass / VolumetricFogPass), shrinking TLAS build & trace cost.
    bool includeVoxelRayTracingInTlas = true;
    uint32_t diagnosticBlasResetEpoch = 0;
    uint32_t diagnosticBlasStorageBytes = 0;
    StreamCLASTessellationSettings rtTessellation;
};

// RT tokens identify recorded traversals independently of the request-frame
// encoding. Only accepted GPU clears publish initialization; generation guards
// keep an older submission/cancellation from undoing a newer invalidation.
struct MeshletStreamLODHistoryState {
    uint32_t frameToken = 0;
    uint64_t generation = 0;
    bool initialized = false;

    void invalidate()
    {
        initialized = false;
        ++generation;
    }

    uint32_t advanceFrameToken()
    {
        if (++frameToken == 0u) {
            frameToken = 1u;
            invalidate();
        }
        return frameToken;
    }

    uint64_t beginInitialization()
    {
        invalidate();
        return generation;
    }

    void finishInitialization(uint64_t recordedGeneration, bool accepted)
    {
        if (recordedGeneration == generation) { initialized = accepted; }
    }
};

class MeshletStreamRuntime {
public:
    MeshletStreamRuntime();
    ~MeshletStreamRuntime();

    MeshletStreamRuntime(const MeshletStreamRuntime&) = delete;
    MeshletStreamRuntime& operator=(const MeshletStreamRuntime&) = delete;

    MeshletStreamRuntime(MeshletStreamRuntime&&) noexcept = delete;
    MeshletStreamRuntime& operator=(MeshletStreamRuntime&&) noexcept = delete;

    // The optional caller-owned cache is used only during initialization.
    // Its owner handles persistence; no cache pointer survives this call.
    Result<> initialize(Device& device, const MeshletStreamRuntimeDesc& desc, std::string& log,
        PipelineCache* pipelineCache = nullptr);
    bool immutableMetadataReady() const;
    uint64_t immutableMetadataUploadedBytes() const;
    uint64_t immutableMetadataTotalBytes() const;
    Result<> syncRuntimeScene(const scene::Scene& scene, std::string& log);
    // Call before synchronizing scene instances and recording this runtime's
    // geometry consumers. The requested selection may need several frames.
    Result<> updateRegionSelection(std::span<const uint32_t> wantedRegions, std::string& log);
    std::span<const uint32_t> publishedRegions() const { return publishedRegions_; }
    Result<> syncRuntimeScene(
        const scene::Scene& scene,
        std::span<const uint32_t> runtimeRenderNodeIndices,
        std::string& log,
        CPUProfileScope* profile = nullptr,
        CommandBuffer* commandBuffer = nullptr,
        uint64_t mappingRevision = 0);
    Result<> syncInstanceMeta(
        const scene::Scene& scene,
        std::span<const uint32_t> runtimeRenderNodeIndices,
        uint64_t frameIndex,
        std::string& log);
    struct DynamicInstanceTransformOverride {
        uint32_t renderNodeIndex = 0u;
        float4x4 worldMatrix = float4x4::Identity();
        bool visible = true;
    };
    Result<> updateDynamicInstanceTransforms(
        std::span<const DynamicInstanceTransformOverride> overrides,
        CommandBuffer* commandBuffer = nullptr);
    Result<> syncGPUSceneInstanceMapping(
        std::span<const uint32_t> mapping,
        CPUProfileScope* profile = nullptr,
        CommandBuffer* commandBuffer = nullptr,
        uint64_t mappingRevision = 0);
    // GPUScene publishes this table for shader reads before stream TLAS generation.
    // Pass nullptr when no GPUScene instance buffer is published to clear the binding.
    Result<> bindGPUSceneInstances(Buffer* instances);
    Result<> configureTessellation(Device& device, const scene::Scene& scene,
        const ScenePathTraceResources& resources, const StreamCLASTessellationSettings& settings,
        std::string& log);
    void reset();

    bool ready() const;
    // Complete fallback coverage, including RT fallback resources when used.
    // Resource initialization alone does not make a scene presentable.
    StreamSceneReadiness sceneReadiness() const;
    // Cached for the root resource lifetime; loading progress refreshes per frame.
    bool sceneReady() const { return sceneReadiness().ready; }
    bool tlasReady() const { return tlasBuilt_; }
    // CPU scene-content token (reset, transforms and visibility). Physical CLAS
    // publication and delayed GPU feedback do not change it. Same-frame cut
    // invalidation comes from shadingChangeBuffer() after traversal.
    uint64_t shadingRevision() const;
    Buffer* shadingChangeBuffer() const { return blasHeaderBuffer_.get(); }
    bool topLevelBuildPending() const { return topLevelBuildPending_; }
    RayTracingAccelerationStructure* accelerationStructure() const;
    Buffer* tlasInstanceBuffer() const { return tlasInstanceBuffer_.get(); }
    uint32_t tlasInstanceCount() const { return activeTlasInstanceCount(); }

    // Frame submissions share persistent CLAS/BLAS/TLAS storage and must be
    // ordered after all consumers of the preceding frame. RenderGraphExecutor
    // supplies that completion dependency; direct callers provide equivalent
    // queue ordering (including any asynchronous ray consumers).
    Result<> cmdBeginFrame(CommandBuffer& commandBuffer, Streamer& streamer, const MeshletStreamFrameDesc& frame,
        const std::function<Result<>()>& flushUploads = {});
    // Diagnostic harness only: all preceding submissions/readers must be drained,
    // and no other command buffer may be recording against this runtime.
    Result<> resetDiagnosticBLAS(uint32_t storageBytes);
    // Record one bounded root-only batch in a dedicated, completion-tracked
    // submission. Drain it before another batch or any normal graph recording.
    Result<> cmdLoadInitialResources(CommandBuffer& commandBuffer, Streamer& streamer,
        const std::function<Result<>()>& flushUploads = {},
        const MeshletStreamInitialLoadBatchLimits& limits = {});
    // CPU-only, non-blocking maintenance for the next recorded frame. A caller
    // may invoke this before pacing; cmdBeginFrame remains the fallback owner.
    void prepareMaintenance(CPUProfileRecorder* profiler = nullptr, bool allowLegacyReadback = false);
    const CPUProfileRecorder& beginFrameCpuProfile() const { return beginFrameCpuProfile_; }
    using TraversalCheckpoint = std::function<void(std::string_view)>;
    Result<> cmdPreTraversal(CommandBuffer& commandBuffer, const MeshletStreamFrameDesc& frame,
        const TraversalCheckpoint& checkpoint = {}, bool deferTopLevelBuild = false);
    // The traversal producer must precede this sequence. Its input, scratch and
    // AS accesses are synchronized by the shared RenderGraph access planner.
    Result<> cmdBuildTopLevelAccelerationStructure(CommandBuffer& commandBuffer,
        const TraversalCheckpoint& checkpoint = {});
    Result<> cmdExpandAssembliesLate(CommandBuffer& commandBuffer, bool publishDrawIndirect = false);
    Result<> cmdPostTraversal(CommandBuffer& commandBuffer);
    // The coordinator invokes this only after accepting the graphics batch
    // that produced the feedback. The readback has its own GPU completion.
    using RequestReadbackSubmission = std::function<Result<>(const GPUCompletionPoint&)>;
    Result<> cmdEndFrame(CommandBuffer& commandBuffer, RequestReadbackSubmission* submitReadback = nullptr);

    ResourceRegistry* resourceRegistry() const { return registry_.get(); }
    BindlessHeap* bindlessHeap() const { return registry_ ? registry_->heap() : nullptr; }
    MeshletStreamUserPush userPush() const;
    Result<> updateRasterBindings(const MeshletStreamGPURasterBindings& bindings);
    Result<> cmdPrepareVisibility(CommandBuffer& commandBuffer);
    Result<> cmdPrepareDeferred(CommandBuffer& commandBuffer);
    MeshletStreamDeferredGPUResourcesView deferredGpuResources() const;
    MeshletStreamRayTracingView rayTracingStreamView(bool hasGroomInstance = false) const;
    MeshletStreamShadowGeometryView shadowGeometryResources() const;
    // Consume after the frame's page publication, including after cmdEndFrame.
    // Does not change the primary view's traversal/cut or issue stream requests.
    Result<> cmdPrepareShadowGeometry(CommandBuffer& commandBuffer);
    // Restrict shadow-triangle page mutation tracking to the exact pages
    // referenced by active VSM triangle candidates (excluding unused MASK LODs).
    void setShadowObservedPageMask(std::shared_ptr<const std::vector<uint8_t>> pageMask);
    struct ShadowPageRequests { uint32_t requestedPages = 0, blockedPages = 0; };
    // Touch selected pages and enqueue missing refinements without borrowing
    // the primary-view cut. Accepted requests are not necessarily resident.
    ShadowPageRequests requestShadowPages(std::span<const uint32_t> pageIndices);
    bool shadowPageRequestsEnabled() const { return !sourceResidencyFrozen_ && !rasterSnapshotFrozen_; }
    uint64_t frozenRasterEpoch() const { return rasterSnapshotFrozen_ ? rasterFreezeEpoch_ : 0; }
    // One compute-written uint per asset page: wanted missing or selected pages
    // are nonzero. Feedback only drives later IO/touch, never CPU cut selection.
    // Each recording has its own completion ticket, including multiple passes
    // in one frame. Frozen residency neither records nor consumes feedback.
    Result<> cmdCollectShadowPageRequests(CommandBuffer& commandBuffer, Buffer& flags, uint32_t pageCount);
    uint32_t frameIndex() const { return frameIndex_; }
    uint32_t visibleClusterCapacity() const;
    uint32_t activeGroupCapacity() const { return maxActiveGroups_; }
    uint32_t rasterCandidateCapacity() const { return rasterCandidateCapacity_; }
    uint32_t rasterInstanceCandidateCount() const { return static_cast<uint32_t>(rasterInstanceCandidates_.size()); }
    uint32_t drawTaskCount() const;
    [[nodiscard]] Result<> cmdDrawMeshTasks(CommandBuffer& commandBuffer, bool tessellation = false) const;
    const scene::Bounds& bounds() const { return drawBounds_; }
    const scene::MeshletStreamAsset& asset() const { return asset_; }
    const MeshletStreamResidencyManager& residency() const { return residency_; }
    Buffer* pageBuffer() const { return pageBuffer_.get(); }
    Buffer* pageTableBuffer() const { return pageTableBuffer_.get(); }
    Buffer* frontierTailBuffer() const { return frontierTailBuffer_.get(); }
    Buffer* frontierQueueBuffer() const { return frontierQueueBuffer_.get(); }
    Result<> cmdBeginDynamicPageWrite(CommandBuffer& commandBuffer);
    Result<> cmdEndDynamicPageWrite(CommandBuffer& commandBuffer,
        std::span<const uint32_t> deformedPages, bool geometryChanged,
        float dynamicBoundsMargin = 0.0f);
    void setStreamSkinningView(const StreamSkinningBindingView& view)
    {
        const bool changed =
            view.instances != streamSkinningView_.instances ||
            view.bones != streamSkinningView_.bones ||
            view.weights != streamSkinningView_.weights ||
            view.pageTable != streamSkinningView_.pageTable ||
            view.revision != streamSkinningView_.revision ||
            view.maxBoundsPadding != streamSkinningView_.maxBoundsPadding;
        streamSkinningView_ = view;
        if (changed) {
            ++streamSkinningRevision_;
        }
    }
    const StreamSkinningBindingView& streamSkinningView() const { return streamSkinningView_; }
    uint64_t streamSkinningRevision() const { return streamSkinningRevision_; }
    void setStreamAssemblyView(const StreamAssemblyBindingView& view);
    const StreamAssemblyBindingView& streamAssemblyView() const { return streamAssemblyView_; }
    uint64_t streamAssemblyRevision() const { return streamAssemblyRevision_; }
    uint32_t activeTlasInstanceCount() const;
    Buffer* assemblyStatsBuffer() const
    {
        return assemblyExpander_ ? assemblyExpander_->statsBuffer() : nullptr;
    }
    void setStreamVoxelView(const StreamVoxelBindingView& view);
    const StreamVoxelBindingView& streamVoxelView() const { return streamVoxelView_; }
    uint64_t streamVoxelRevision() const { return streamVoxelRevision_; }
    Buffer* voxelStatsBuffer() const
    {
        return voxelRasterizer_ ? voxelRasterizer_->statsBuffer() : nullptr;
    }
    uint64_t voxelBlasBuildCount() const
    {
        return voxelRayTracing_ ? voxelRayTracing_->blasBuildCount() : 0ull;
    }
    Result<> cmdRasterizeVoxels(
        CommandBuffer& commandBuffer,
        Buffer& pixelBuffer,
        Buffer* viewConstantsBuffer,
        uint32_t width,
        uint32_t height,
        Buffer* hzbBuffer = nullptr,
        uint32_t hzbMipCount = 0u);
    Result<> cmdRecomputeTangents(CommandBuffer& commandBuffer);
    Buffer* recomputeTangentsStateBuffer() const
    {
        return recomputeTangents_ ? recomputeTangents_->stateBuffer() : nullptr;
    }
    Result<> cmdSplitAdaptivePatches(
        CommandBuffer& commandBuffer,
        const StreamPatchSplitInputs& overrides);
    Buffer* patchSplitStatsBuffer() const
    {
        return patchSplitter_ ? patchSplitter_->statsBuffer() : nullptr;
    }
    Buffer* patchSplitVisibleLeavesBuffer() const
    {
        return patchSplitter_ ? patchSplitter_->visibleLeavesBuffer() : nullptr;
    }
    Buffer* patchSplitOccludedBuffer() const
    {
        return patchSplitter_ ? patchSplitter_->occludedPatchesBuffer() : nullptr;
    }
    Result<> cmdRasterizeAdaptivePatches(
        CommandBuffer& commandBuffer,
        const StreamPatchDiceInputs& overrides);
    Buffer* patchDiceStatsBuffer() const
    {
        return patchDiceRasterizer_ ? patchDiceRasterizer_->statsBuffer() : nullptr;
    }
    void setDebugReadbackEnabled(bool enabled) { debugReadbackEnabled_ = enabled; }
    void setSceneMaterialRevision(uint64_t revision);
    bool quiescentCutReused() const { return currentFrameQuiescentCutReused_; }
    void appendDebugBindings(std::vector<DebugResourceBinding>& bindings, const std::string& prefix) const;
    void appendReplayBindings(std::vector<profiling::WorkControlReplayBinding>& bindings) const;
    nlohmann::json debugCaptureProvenance() const;
    nlohmann::json debugSnapshot(bool includePages = true) const;
    SceneStreamingProfile profilingStats() const;
    MeshletStreamCLASPool* clasPool() const { return clasPool_.get(); }

private:
    Result<> beginUploadBatch(CommandBuffer& commandBuffer, Streamer& streamer,
        const MeshletStreamFrameDesc& frame, const std::function<Result<>()>& flushUploads, bool initialLoad,
        const MeshletStreamInitialLoadBatchLimits& limits = {});
    Result<> cmdBuildPendingClas(CommandBuffer& commandBuffer, const TraversalCheckpoint& checkpoint = {});
    struct SceneReadinessCache {
        StreamSceneReadiness value{.ready = false};
        bool valid = false;
        bool rootsInvalidated = false;
        uint64_t scans = 0;
    };
    // Callbacks retain only this generation's state, never the runtime itself.
    std::shared_ptr<SceneReadinessCache> sceneReadinessCache_ = std::make_shared<SceneReadinessCache>();
    CPUProfileRecorder beginFrameCpuProfile_;
    bool maintenancePrepared_ = false;
    bool rasterSnapshotFrozen_ = false;
    uint64_t rasterFreezeEpoch_ = 0;
    bool sourceResidencyFrozen_ = false;
    uint32_t diagnosticBlasResetEpoch_ = 0;
    std::shared_ptr<bool> blasCacheInitialized_ = std::make_shared<bool>(false);
    struct FrameUploads {
        std::unique_ptr<Buffer> params, raster, clear, instanceCandidates, fallbackView;
        ResourceLease paramsHandle, rasterHandle, instanceCandidatesHandle, fallbackViewHandle;
        GPUCompletionPoint completion;
    };
    std::vector<FrameUploads> frameUploads_;
    uint32_t currentUploadSlot_ = 0;
    struct FallbackBLASPrimitive {
        uint32_t primitiveIndex = 0;
        uint32_t referenceCount = 0;
        uint64_t referenceOffset = 0;
        uint64_t storageOffset = 0;
        bool built = false;
        std::shared_ptr<SubmissionTransaction> buildTransaction;
        bool recorded() const { return built && buildTransaction && !buildTransaction->cancelled(); }
        bool submitted() const { return recorded() && buildTransaction->resolved(); }
    };

    struct ResidentPageFrame {
        std::unique_ptr<Buffer> buffer;
        ResourceLease handle;
    };

    class UpdatePass;
    class TraversalPass;
    class ActiveBuildPass;
    class BLASInputPass;
    class GPUBLASAllocator;
    struct FallbackBLASBuild;
    class GPUFallbackPass;
    class TLASInputPass;

    uint32_t computeMaxActiveGroups(uint32_t capacity) const;
    uint32_t computeMaxPrimitiveGroups() const;
    Result<> initializeSceneMetadataBuffers(Device& device, std::string& log);
    Result<> initializeRegions(const MeshletStreamRuntimeDesc& desc, std::string& log);
    uint64_t collectRegionTerminalPages(std::span<const uint32_t> regions, std::vector<uint32_t>& pages) const;
    void updatePublishedRegionInstances();
    void updateRegionPageAdmission();
    void retireExcludedRegionPages();
    Result<> uploadImmutableMetadata(CommandBuffer& commandBuffer, uint64_t maxMetadataBytes = UINT64_MAX);
    Result<> prepareImmutableMetadataRead(CommandBuffer& commandBuffer) const;

    void advancePageTableMutationSerial(bool mutatesShadowTrianglePage = true);
    void rebuildShadowTrianglePageMask();
    Result<> initializePageTableIfNeeded(CommandBuffer& commandBuffer);
    Result<> applyPageTablePatches(CommandBuffer& commandBuffer);
    Result<> clearRequestBuffer(CommandBuffer& commandBuffer);
    PipelineStageBits streamShaderStages(const CommandBuffer& commands) const;
    Result<> dispatchTraversal(CommandBuffer& commandBuffer, uint32_t threadCount, uint32_t traversalPhase,
        SyncScope trailingConsumer = {
            PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization,
            AccessBits::ShaderRead | AccessBits::ShaderWrite});
    Result<> buildActiveTable(CommandBuffer& commandBuffer, const TraversalCheckpoint& checkpoint);
    Result<> buildBlasInputs(CommandBuffer& commandBuffer, const TraversalCheckpoint& checkpoint);
    Result<> cmdBuildBlas(CommandBuffer& commandBuffer, const TraversalCheckpoint& checkpoint);
    Result<> dispatchBlasPhase(CommandBuffer& commandBuffer, uint32_t phase, uint32_t threadCount,
        bool publicationWrapped = false, uint32_t sortParameters = 0);
    Result<> createFallbackBuildWorkspace(Device& device, std::string& log);
    std::shared_ptr<SubmissionTransaction> fallbackBuildPublication(size_t primitiveCount);
    Result<> cmdBuildFallbackBlas(CommandBuffer& commandBuffer);
    Result<> buildTlasInstances(CommandBuffer& commandBuffer);
    Result<> cmdBuildTlas(CommandBuffer& commandBuffer);
    Result<> cmdBuildTessellation(CommandBuffer& commandBuffer, const MeshletStreamFrameDesc& frame,
        const TraversalCheckpoint& checkpoint);
    Result<> cmdBuildSkinnedClas(CommandBuffer& commandBuffer);
    Result<> cmdExpandAssemblies(CommandBuffer& commandBuffer);
    Result<> ensureVoxelRasterizer();
    Result<> ensureTlasCapacity(uint32_t requiredInstances);
    Result<> cmdBuildAssemblyExpandedInstances(CommandBuffer& commandBuffer);
    Result<> cmdEmitAssemblyTlasInstances(CommandBuffer& commandBuffer);
    struct RequestReadback;
    Result<> copyRequestBufferForReadback(CommandBuffer& commandBuffer, RequestReadbackSubmission* submitReadback);
    Result<> recordRequestReadbackCopies(CommandBuffer& commandBuffer, Buffer& readback);
    Result<> submitRequestReadback(RequestReadback& slot, const GPUCompletionPoint& producer);
    Result<> updateParamsBuffer(const MeshletStreamFrameDesc& frame);
    Result<> ensureFrontierDiagnosticBuffers(const MeshletStreamFrameDesc& frame);
    Result<> transitionPageBufferForTraversal(CommandBuffer& commandBuffer);
    void consumeGpuRequestReadback(CPUProfileRecorder* profiler, bool allowLegacyReadback, bool consumeResidency = true);
    void consumeShadowPageRequests(CPUProfileRecorder* profiler);

    Device* device_ = nullptr;
    scene::MeshletStreamAsset asset_;
    MeshletStreamResidencyManager residency_;
    scene::Bounds drawBounds_;
    uint64_t shadowGeometryRevision_ = 0;
    uint64_t sceneTransformRevision_ = 0;
    uint64_t sceneVisibilityRevision_ = 0;
    uint64_t sceneResourceIdentity_ = 0;
    std::shared_ptr<SubmissionTransaction> instanceUpload_;
    std::vector<uint32_t> runtimeRenderNodeIndices_;
    uint64_t runtimeRenderNodeRevision_ = 0;
    uint64_t runtimeRenderNodeMappingRevision_ = 0;
    std::vector<uint32_t> gpuSceneInstanceMapping_;
    uint64_t gpuSceneMappingRevision_ = 0;
    const Buffer* boundGpuSceneInstances_ = nullptr;
    std::weak_ptr<void> boundGpuSceneInstancesAllocation_;
    std::vector<uint32_t> rasterInstanceCandidates_;
    std::unique_ptr<Buffer> pageBuffer_;
    std::unique_ptr<Buffer> activeGroupBuffer_;
    std::unique_ptr<Buffer> activeHeaderBuffer_;
    std::unique_ptr<Buffer> pageTableBuffer_;
    std::unique_ptr<Buffer> requestBuffer_;
    struct RequestReadbackRecording {
        RenderFrameContext frame;
        CommandRecordingContext commands;
    };
    struct RequestReadback {
        std::unique_ptr<Buffer> buffer;
        GPUCompletionPoint completion;
        std::shared_ptr<SubmissionTransaction> submission;
        std::unique_ptr<RequestReadbackRecording> copyRecording;
        uint32_t frame = 0;
    };
    std::vector<RequestReadback> requestReadbacks_;
    Queue* requestCopyQueue_ = nullptr;
    QueueSubmissionTracker requestCopyTracker_;
    GPUCompletionPoint requestCopyCompletion_;
    struct ShadowRequestReadback {
        std::unique_ptr<Buffer> buffer;
        GPUCompletionPoint completion;
        std::shared_ptr<SubmissionTransaction> submission;
    };
    std::vector<ShadowRequestReadback> shadowRequestReadbacks_;
    uint32_t consumedRequestFrame_ = 0;
    std::unique_ptr<Buffer> requestClearBuffer_;
    std::unique_ptr<Buffer> paramsBuffer_;
    std::unique_ptr<Buffer> visibleClusterBuffer_;
    std::unique_ptr<Buffer> rasterBindingsBuffer_;
    std::unique_ptr<Buffer> fallbackViewConstantsBuffer_;
    std::vector<ResidentPageFrame> residentPageFrames_;
    std::vector<std::unique_ptr<Buffer>> instanceMetaBuffers_;
    uint32_t instanceMetaSlot_ = 0;
    uint32_t instanceMetaCount_ = 0;
    uint64_t instanceMetaSceneIdentity_ = 0;
    uint64_t instanceMetaStructuralRevision_ = 0;
    uint64_t instanceMetaContentRevision_ = 0;
    uint64_t instanceMetaTransformRevision_ = 0;
    uint64_t instanceMetaVisibilityRevision_ = 0;
    uint64_t instanceMetaRegionRevision_ = 0;
    uint64_t instanceMetaAssemblyRevision_ = 0;
    uint32_t instanceMetaAssemblySlotCount_ = 0;
    uint64_t instanceMetaLastFrameIndex_ = UINT64_MAX;
    bool instanceMetaValid_ = false;
    bool instanceMetaHadMoving_ = false;
    std::vector<uint64_t> instanceMetaTransformRevisions_;
    Result<> uploadInstanceBuffer(
        std::span<const MeshletStreamGPUInstance> gpuInstances,
        CommandBuffer* commandBuffer,
        std::string& log);
    std::vector<MeshletStreamGPUInstance> cpuInstances_;
    std::unique_ptr<Buffer> instanceBuffer_;
    std::unique_ptr<Buffer> rasterInstanceCandidatesBuffer_;
    std::unique_ptr<Buffer> primitiveBuffer_;
    std::unique_ptr<Buffer> lodLevelBuffer_;
    std::unique_ptr<Buffer> groupBuffer_;
    std::unique_ptr<Buffer> lodTopologyBuffer_;
    struct ImmutableMetadataUpload {
        std::vector<std::byte> groups;
        std::vector<std::byte> topology;
        std::shared_ptr<Buffer> staging;
        std::shared_ptr<SubmissionTransaction> submission;
        GPUCompletionPoint completion;
        uint64_t totalBytes = 0;
        uint64_t submittedBytes = 0;
        uint64_t stagingPeakBytes = 0;
        uint64_t stagingAllocatedBytes = 0;
        uint32_t uploadBatches = 0;
        bool completed = false;
    };
    std::shared_ptr<ImmutableMetadataUpload> immutableMetadataUpload_;
    bool deviceImmutableMetadata_ = false;
    std::unique_ptr<Buffer> lodStateBuffer_;
    std::unique_ptr<Buffer> demandBuffer_;
    std::unique_ptr<Buffer> frontierTailBuffer_;
    std::unique_ptr<Buffer> frontierQueueBuffer_;
    std::unique_ptr<Buffer> nodeBuffer_;
    std::unique_ptr<Buffer> drawIndirectBuffer_;
    std::unique_ptr<Buffer> traversalHeaderBuffer_;
    std::unique_ptr<Buffer> traversalWorkBuffer_;
    std::unique_ptr<Buffer> blasHeaderBuffer_;
    std::unique_ptr<Buffer> instanceBlasBuffer_;
    std::unique_ptr<Buffer> rtRepresentationBuffer_;
    std::unique_ptr<Buffer> rtRepresentationGroupBuffer_;
    std::unique_ptr<Buffer> rtRepresentationHeaderBuffer_;
    std::unique_ptr<Buffer> rtRepresentationStateBuffer_;
    std::unique_ptr<Buffer> rtRepresentationCacheBuffer_;
    std::unique_ptr<Buffer> rtRepresentationMetadataBuffer_;
    std::unique_ptr<Buffer> blasBuildInfoBuffer_;
    std::unique_ptr<Buffer> blasClusterReferenceBuffer_;
    std::unique_ptr<Buffer> blasStorageBuffer_;
    std::unique_ptr<Buffer> blasScratchBuffer_;
    std::unique_ptr<Buffer> blasAddressBuffer_;
    std::unique_ptr<Buffer> blasSizeBuffer_;
    std::shared_ptr<FallbackBLASBuild> fallbackBuild_;
    std::unique_ptr<Buffer> fallbackBlasStorageBuffer_;
    std::unique_ptr<Buffer> fallbackBlasAddressBuffer_;
    std::unique_ptr<GPUFallbackPass> gpuFallbackPass_;
    std::unique_ptr<Buffer> tlasInstanceBuffer_;
    std::unique_ptr<Buffer> tlasScratchBuffer_;
    std::unique_ptr<RayTracingAccelerationStructure> tlas_;
    std::shared_ptr<ResourceRegistry> registry_;
    std::unique_ptr<UpdatePass> updatePass_;
    std::unique_ptr<TraversalPass> traversalPass_;
    std::unique_ptr<ActiveBuildPass> activeBuildPass_;
    std::unique_ptr<BLASInputPass> blasInputPass_;
    std::unique_ptr<GPUBLASAllocator> gpuBlasAllocator_;
    std::unique_ptr<TLASInputPass> tlasInputPass_;
    std::unique_ptr<MeshletStreamCLASPool> clasPool_;
    std::shared_ptr<StreamCLASTessellation> tessellation_;
    std::shared_ptr<StreamCLASSkinning> clasSkinning_;
    std::shared_ptr<StreamAssemblyExpander> assemblyExpander_;
    std::shared_ptr<StreamAssemblyRayShadow> assemblyRayShadow_;
    std::shared_ptr<StreamVoxelRasterizer> voxelRasterizer_;
    std::shared_ptr<StreamVoxelRayTracing> voxelRayTracing_;
    std::shared_ptr<StreamRecomputeTangents> recomputeTangents_;
    std::shared_ptr<StreamPatchSplitter> patchSplitter_;
    std::shared_ptr<StreamPatchDiceRasterizer> patchDiceRasterizer_;
    uint32_t tlasInstanceCapacity_ = 0;
    std::vector<std::unique_ptr<Buffer>> retiredTlasBuffers_;
    std::vector<std::unique_ptr<RayTracingAccelerationStructure>> retiredTlas_;
    std::vector<ResourceLease> retiredTlasLeases_;
    std::unordered_map<uint32_t, MeshletStreamCLASPagePlan> pendingClasPlans_;
    std::unordered_map<uint32_t, MeshletStreamCLASPagePlan> dynamicClasPlanCache_;
    std::vector<uint32_t> pendingDynamicClasPages_;
    bool hasDynamicGeometry_ = false;
    float dynamicDisplacementBound_ = 0.0f;
    bool pendingDynamicBlasRebuild_ = false;
    bool pendingDynamicFallbackBlasRebuild_ = false;
    std::deque<uint32_t> pendingClasPages_;
    std::unordered_set<uint32_t> queuedClasPages_;
    uint32_t maxClasBuildClusters_ = 0;
    uint32_t coldPageRetentionFrames_ = 0;
    bool adaptivePageRetention_ = false;
    uint64_t geometryReclaimReserveBytes_ = 0;
    uint64_t geometryDemandReserveBytes_ = 0;
    uint64_t minPrefetchPageBytes_ = 0;
    bool clusterRtxEnabled_ = false;
    MeshletStreamGPUBLASHeader recentBlasHeader_;
    std::array<uint32_t, kBLASAllocatorStateWords> recentBlasAllocatorState_{};
    ResourceLease pageHandle_;
    ResourceLease activeGroupHandle_;
    ResourceLease activeHeaderHandle_;
    ResourceLease pageTableHandle_;
    ResourceLease paramsHandle_;
    ResourceLease visibleClusterHandle_;
    ResourceLease rasterBindingsHandle_;
    ResourceLease fallbackViewConstantsHandle_;
    ResourceLease requestHandle_;
    ResourceLease instanceHandle_;
    ResourceLease rasterInstanceCandidatesHandle_;
    ResourceLease gpuSceneInstanceHandle_;
    ResourceLease primitiveHandle_;
    ResourceLease lodLevelHandle_;
    ResourceLease groupHandle_;
    ResourceLease lodTopologyHandle_;
    ResourceLease lodStateHandle_;
    ResourceLease demandHandle_;
    ResourceLease frontierTailHandle_;
    ResourceLease frontierQueueHandle_;
    ResourceState frontierTailBufferState_ = ResourceState::Undefined;
    ResourceState frontierQueueBufferState_ = ResourceState::Undefined;
    uint32_t frontierQueueCapacity_ = 0;
    uint32_t demandTaskOffset_ = 0;
    uint32_t demandTaskCount_ = 0;
    uint64_t originalTopologyHash_ = 0;
    uint64_t primitiveMetadataHash_ = 0;
    uint32_t demandInstanceOffsetsOffset_ = 0;
    ResourceState demandBufferState_ = ResourceState::Undefined;
    uint32_t lodInstanceOffsetsOffset_ = 0;
    ResourceState lodStateBufferState_ = ResourceState::Undefined;
    std::shared_ptr<MeshletStreamLODHistoryState> lodHistoryState_ = std::make_shared<MeshletStreamLODHistoryState>();
    uint64_t rtLodHistoryBytes_ = 0;
    uint32_t rtLodPolicyRevision_ = 1;
    float rtLodDisplayPixelError_ = 1.5f;
    ResourceLease nodeHandle_;
    ResourceLease drawIndirectHandle_;
    ResourceLease traversalHeaderHandle_;
    ResourceLease traversalWorkHandle_;
    ResourceLease clasAddressHandle_;
    ResourceLease clasPageTableHandle_;
    ResourceLease blasHeaderHandle_;
    ResourceLease instanceBlasHandle_;
    ResourceLease rtRepresentationHandle_;
    ResourceLease rtRepresentationGroupHandle_;
    ResourceLease rtRepresentationHeaderHandle_;
    ResourceLease rtRepresentationStateHandle_;
    ResourceLease rtRepresentationCacheHandle_;
    ResourceLease rtRepresentationMetadataHandle_;
    ResourceLease blasBuildInfoHandle_;
    ResourceLease blasClusterReferenceHandle_;
    ResourceLease fallbackBlasAddressHandle_;
    ResourceLease dynamicBlasAddressHandle_;
    ResourceLease tlasInstanceHandle_;
    ResourceState pageBufferState_ = ResourceState::Undefined;
    ResourceState activeGroupBufferState_ = ResourceState::Undefined;
    ResourceState activeHeaderBufferState_ = ResourceState::Undefined;
    ResourceState pageTableState_ = ResourceState::Undefined;
    ResourceState requestBufferState_ = ResourceState::Undefined;
    ResourceState visibleClusterBufferState_ = ResourceState::Undefined;
    ResourceState drawIndirectBufferState_ = ResourceState::Undefined;
    ResourceState traversalHeaderBufferState_ = ResourceState::Undefined;
    ResourceState traversalWorkBufferState_ = ResourceState::Undefined;
    ResourceState blasHeaderBufferState_ = ResourceState::Undefined;
    ResourceState instanceBlasBufferState_ = ResourceState::Undefined;
    ResourceState rtRepresentationBufferState_ = ResourceState::Undefined;
    ResourceState rtRepresentationGroupBufferState_ = ResourceState::Undefined;
    ResourceState rtRepresentationHeaderBufferState_ = ResourceState::Undefined;
    ResourceState rtRepresentationStateBufferState_ = ResourceState::Undefined;
    ResourceState rtRepresentationCacheBufferState_ = ResourceState::Undefined;
    ResourceState blasBuildInfoBufferState_ = ResourceState::Undefined;
    ResourceState blasClusterReferenceBufferState_ = ResourceState::Undefined;
    ResourceState tlasInstanceBufferState_ = ResourceState::Undefined;
    std::shared_ptr<bool> pageTableInitialized_ = std::make_shared<bool>(false);
    uint32_t pageTableMutationSerial_ = 1;
    uint32_t shadowTrianglePageTableMutationSerial_ = 1;
    std::vector<uint8_t> shadowTrianglePageMask_;
    std::shared_ptr<const std::vector<uint8_t>> shadowObservedPageMask_;
    uint32_t currentFrameOrderedUploadCount_ = 0;
    bool requestReadbackValid_ = false;
    uint32_t frameIndex_ = 0;
    bool debugReadbackEnabled_ = false;
    uint64_t debugGeneration_ = 0;
    uint32_t debugRequestSourceFrame_ = 0;
    bool debugRequestSourceKnown_ = false;
    uint32_t maxResidentPages_ = 0;
    uint32_t maxPageUploadsPerFrame_ = 0;
    uint64_t maxUploadBytesPerFrame_ = 0;
    uint32_t maxGpuPageRequests_ = 0;
    bool screenSpacePagePriority_ = false;
    bool viewDrivenPageDemand_ = false;
    bool distributedPageDemand_ = false;
    StreamSkinningBindingView streamSkinningView_{};
    uint64_t streamSkinningRevision_ = 0;
    StreamAssemblyBindingView streamAssemblyView_{};
    uint64_t streamAssemblyRevision_ = 0;
    StreamVoxelBindingView streamVoxelView_{};
    uint64_t streamVoxelRevision_ = 0;
    bool includeVoxelRayTracingInTlas_ = true;
    struct QuiescentCutState {
        struct Signature {
            std::array<float, 4> eye{};
            std::array<float, 4> center{};
            std::array<float, 4> upProjection{};
            std::array<float, 4> viewport{};
            std::array<float, 4> clipOrtho{};
            float lodPixelError = 0.0f;
            float displacementBound = 0.0f;
            uint32_t enableGpuLodSelection = 0;
            uint32_t selectedLodLevel = 0;
            uint32_t cullingFlags = 0;
            uint32_t hzbValid = 0;
            uint32_t rtLodPolicyRevision = 0;
            uint64_t sceneTransformRevision = 0;
            uint64_t sceneVisibilityRevision = 0;
            uint64_t pageTableMutationSerial = 0;
            uint64_t clasPublicationRevision = 0;
            uint32_t clasBuiltPageCount = 0;
            uint32_t clasRetiringPageCount = 0;
            uint32_t clasTrackedPageCount = 0;
            uint64_t streamAssemblyRevision = 0;
            uint64_t streamVoxelRevision = 0;
            uint64_t shadingStateRevision = 0;
            uint64_t sceneMaterialRevision = 0;
            uint64_t instanceMetaContentRevision = 0;
            uint32_t gpuSceneInstanceHandle = UINT32_MAX;
            uint32_t includeVoxelRayTracingInTlas = 1;
            bool operator==(const Signature&) const = default;
        };
        bool valid = false;
        uint64_t builtFrame = 0;
        uint32_t stableFrames = 0;
        Signature signature{};
        // P1-3: RT/BLAS hysteresis cache for smooth zero-change moving frames.
        bool rtCutValid = false;
        uint64_t rtCutBuiltFrame = 0;
        uint32_t rtCutSkippedFrames = 0;
        Signature rtCutSignature{};

        void invalidateRasterOnly()
        {
            valid = false;
            stableFrames = 0;
        }

        void invalidate()
        {
            valid = false;
            stableFrames = 0;
            rtCutValid = false;
            rtCutSkippedFrames = 0;
        }
    };
    std::shared_ptr<QuiescentCutState> quiescentCutState_ = std::make_shared<QuiescentCutState>();
    struct AssemblyRayShadowCache {
        bool expandedValid = false;
        bool tlasValid = false;
        uint64_t assemblyRevision = 0;
        uint64_t shadingRevision = 0;
        uint64_t materialRevision = 0;
        uint64_t contentRevision = 0;
        uint32_t slotCount = 0;
        uint32_t tlasCapacity = 0;
        const Buffer* tlasBuffer = nullptr;
        uint32_t gpuSceneHandle = UINT32_MAX;
    };
    std::shared_ptr<AssemblyRayShadowCache> assemblyRayShadowCache_ = std::make_shared<AssemblyRayShadowCache>();
    std::unique_ptr<Buffer> rtIndirectArgsBuffer_;
    ResourceLease rtIndirectArgsHandle_;
    ResourceState rtIndirectArgsBufferState_ = ResourceState::Undefined;
    bool hasValidRasterBindings_ = false;
    bool currentSlotRasterBindingsValid_ = false;
    MeshletStreamGPURasterBindings lastValidRasterBindings_{};
    uint32_t lastRasterWidth_ = 0;
    uint32_t lastRasterHeight_ = 0;
    uint32_t lastRasterHzbValid_ = 0;
    uint64_t sceneMaterialRevision_ = 0;
    std::shared_ptr<uint64_t> compactTraversalVisRevision_ = std::make_shared<uint64_t>(UINT64_MAX);
    std::shared_ptr<uint64_t> compactRtVisRevision_ = std::make_shared<uint64_t>(UINT64_MAX);
    std::shared_ptr<uint64_t> compactTlasVisRevision_ = std::make_shared<uint64_t>(UINT64_MAX);
    uint32_t lastRasterCullingFlags_ = 0;
    float lastRasterDisplacementBound_ = 0.0f;
    uint64_t lastConsumedFeedbackFrame_ = 0;
    uint32_t lastConsumedLoadCounter_ = UINT32_MAX;
    uint32_t lastConsumedLoadOverflowCounter_ = UINT32_MAX;
    bool lastConsumedUnloadComplete_ = false;
    bool currentFrameQuiescentCutReused_ = false;
    bool currentFrameDistributedDemand_ = true;
    bool currentFrameFrontierWave32_ = false;
    bool currentFrameFrontierTailDiagnostics_ = false;
    bool currentFramePersistentFrontierQueue_ = false;
    uint32_t distributedDemandMinGroups_ = 65536;
    uint32_t recentDemandGroupTests_ = UINT32_MAX;
    std::array<uint32_t, kMeshletStreamDemandStatsWords> recentDemandStats_{};
    uint64_t lodTransitionHistoryBytes_ = 0;
    uint32_t recentPrefetchGpuLimit_ = 0, recentPrefetchGpuRequests_ = 0, recentPrefetchGpuDropped_ = 0;
    bool prefetchPages_ = false;
    bool predictivePrefetch_ = true;
    bool lodTransitionTelemetry_ = false;
    MeshletStreamPrefetchPredictor prefetchPredictor_;
    MeshletStreamPrefetchResult prefetchForecast_;
    uint64_t previousPrefetchTime_ = 0;
    bool currentFramePrefetch_ = false;
    uint32_t recentGpuRequestCount_ = 0;
    uint32_t maxGpuPageUnloadRequests_ = 0;
    uint32_t maxUpdatePatches_ = 0;
    uint32_t residentPageCapacity_ = 0;
    uint32_t currentResidentPageCount_ = 0;
    uint64_t maxResidentBytes_ = 0;
    std::vector<uint32_t> lockedFallbackPages_;
    std::vector<uint32_t> regionForInstance_;
    std::vector<uint8_t> publishedRegionInstances_;
    std::vector<uint8_t> regionPageAdmission_;
    std::vector<uint32_t> wantedRegions_, publishedRegions_;
    std::vector<uint32_t> wantedTerminalPages_, pinnedRegionPages_, retiringRegionPages_;
    std::vector<uint32_t> allRegionTerminalPages_;
    uint32_t regionCount_ = 0, maxLockedRegionPages_ = 0;
    uint64_t regionPublicationRevision_ = 0;
    bool regionVisibilityDirty_ = false;
    uint32_t maxActiveGroups_ = 0;
    uint32_t rasterCandidateCapacity_ = 0;
    uint32_t maxActiveGroupClusters_ = 0;
    uint32_t maxPrimitiveGroupCount_ = 0;
    uint32_t traversalWorkerCount_ = 0;
    uint32_t traversalWorkCapacity_ = 0;
    uint32_t blasClusterReferenceCapacity_ = 0;
    uint32_t blasBuildCapacity_ = 0;
    uint32_t maxBlasClustersPerBuild_ = 0;
    bool blasRepresentationsEnabled_ = false;
    uint32_t diagnosticBlasStorageBytes_ = 0;
    uint32_t rtRepresentationCount_ = 0;
    uint32_t rtRepresentationGroupCapacity_ = 0;
    uint32_t rtRepresentationStateWordCount_ = 0;
    std::shared_ptr<uint32_t> blasPublicationEpoch_ = std::make_shared<uint32_t>(0);
    ResourceState blasAddressBufferState_ = ResourceState::Undefined;
    uint64_t blasClusterReferenceAddress_ = 0;
    uint64_t shadingStateRevision_ = 0;
    bool tlasBuilt_ = false;
    bool topLevelBuildPending_ = false;
    std::vector<FallbackBLASPrimitive> fallbackBlasPrimitives_;
    uint32_t currentFrameUploadCount_ = 0;
    MeshletStreamGPUParams previousFrameParams_;
    bool previousFrameParamsValid_ = false;
};

} // namespace metallic::render
