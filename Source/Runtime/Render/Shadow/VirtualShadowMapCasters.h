#pragma once

#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Shadow/StreamPatchVSMRasterizer.h"
#include "Runtime/Render/Shadow/VirtualShadowMapLOD.h"
#include "Runtime/Render/Shadow/VirtualShadowMapLODInterop.h"
#include "Runtime/Scene/Scene.h"

#include <functional>

namespace metallic::render {

struct CPUProfileRecorder;
class RenderGraphExecutionContext;

struct MeshletStreamShadowGeometryView;
class MeshletStreamRuntime;
struct VirtualShadowMapLODMetadataCache;

struct VirtualShadowMapGPUHierarchy
{
    VirtualShadowMapLODContextGPU context{};
    std::shared_ptr<void> owner;
    std::vector<ResourceLease> leases;
    // Immutable groups, parents, nodes, metrics, instances, clusters, triangle map.
    std::array<Buffer*, 7> metadataBuffers{};
    Buffer* pageRequests = nullptr;
    std::shared_ptr<MeshletStreamRuntime> stream;
    uint32_t pageCount = 0;
    uint32_t pageTableMutationSerial = 0;
    uint32_t dynamicInstanceCount = 0;
    uint32_t dynamicClusterCount = 0;
    uint32_t maxGroupCount = 0;
    uint64_t layoutKey = 0;
};

// Matches the fine-work compute group. Stream candidates retain their native
// 128-triangle cluster; its bounds serve two adjacent groups.
inline constexpr uint32_t kVirtualShadowMapCasterClusterSize = 64;

struct VirtualShadowMapMaterialTextureRevisions
{
    uint64_t alpha = 0, height = 0;
    bool operator==(const VirtualShadowMapMaterialTextureRevisions&) const = default;
};

struct VirtualShadowMapCasterSettings
{
    bool tessellationEnabled = false; // Must match the receiver producer's explicit mode.
    // Independent shadow-domain subdivision. Uses the raster displacement
    // evaluator, but does not borrow the primary camera's visible patch list.
    uint32_t tessellationFactor = 4;
    // Uniform dyadic patch splits, independent of the primary camera. Depth 2
    // emits sixteen times as many microtriangles as depth 0 at the same factor.
    uint32_t subdivisionDepth = 0;
    bool adaptivePatchShadows = false;
    uint32_t adaptiveShadowMaxSplitDepth = 4;
    float adaptiveShadowTexels = 4.0f;
    // Empty or one published height view per material, already in ShaderRead.
    std::span<TextureView* const> displacementTextures;
    // Immutable physical image/mip publication, including alpha and height.
    // Zero is appropriate only when no shadow material samples a texture.
    uint64_t texturePublicationRevision = 0;
    bool instanceBuild = false;
    bool hierarchyHZB = false;
    bool shadowLODAllowMask = false; // Allow MASK casters to use cooked GPU shadow LOD instead of forcing base geometry.
    // One entry per material when individual image publications are available.
    // Direct producers with only a global revision leave this empty.
    std::span<const VirtualShadowMapMaterialTextureRevisions> materialTextureRevisions;
};

struct VirtualShadowMapCasterState
{
    // Load and composition assign a new scene identity before renumbering render nodes.
    uint64_t id = 0;
    scene::Bounds bounds;
    uint64_t contentKey = 0;
    uint64_t transformKey = 0;
    uint64_t materialKey = 0;
    // Sampled image and displaced surface changes invalidate cached depth
    // without classifying an authored static caster as moving.
    uint64_t textureKey = 0;
    uint64_t tessellationKey = 0;
    // Independent of whether tessellation currently runs. Compare authored
    // height inputs only when either snapshot actually displaces the surface.
    uint64_t displacementMaterialKey = 0;
    // Independent of authored content: a cut change invalidates depth without
    // classifying an otherwise static caster as moving. Zero is the base cut.
    uint64_t lodKey = 0;
    // Complete contiguous geometry slot range, including displaced expansion
    // and the streamed terminal clusters' 128-slot padding.
    uint32_t triangleFirst = 0;
    uint32_t triangleCount = 0;
};

struct VirtualShadowMapShadowLODDiagnostics
{
    uint32_t selectedClusters = 0;
    uint32_t selectedTriangleSlots = 0; // Stream clusters have 128 padded slots.
    uint32_t requestedPages = 0;
    uint32_t blockedPages = 0;
    uint32_t fallbackCasters = 0;
    uint32_t protectedCasters = 0; // MASK and displaced retain their base geometry.
    uint32_t testedGroups = 0;
    uint32_t metricGroups = 0;
    uint32_t hierarchyNodes = 0;
    uint32_t prunedGroups = 0;
    uint32_t metadataBuilds = 0;
    uint32_t metadataCacheHits = 0;
    uint32_t topologyGroups = 0;
    bool reusedResidentCut = false;
    std::vector<uint32_t> selectedLevels;
    // (render node, primitive-local group, local cluster), including base cuts.
    std::vector<std::array<uint32_t, 3>> selectedClusterIDs;
};

struct VirtualShadowMapVoxelCasters
{
    Buffer* clusters = nullptr;
    Buffer* bricks = nullptr;
    Buffer* instances = nullptr;
    Buffer* dynamicInstances = nullptr;
    Buffer* stats = nullptr;
    Buffer* assemblies = nullptr;
    Buffer* assemblyInstances = nullptr;
    uint32_t clusterCount = 0;
    uint32_t brickCount = 0;
    uint32_t staticInstanceCount = 0;
    uint32_t dynamicInstanceCapacity = 0;
    uint32_t assemblyCount = 0;
    uint32_t assemblyInstanceCount = 0;
    bool hasAssemblyProxies = false;
    uint64_t revision = 0;

    bool valid() const
    {
        return clusters != nullptr && bricks != nullptr &&
            clusterCount > 0u && brickCount > 0u &&
            ((instances != nullptr && staticInstanceCount > 0u) ||
             (assemblies != nullptr && assemblyInstances != nullptr && assemblyCount > 0u && assemblyInstanceCount > 0u) ||
             (hasAssemblyProxies && dynamicInstances != nullptr && stats != nullptr && dynamicInstanceCapacity > 0u));
    }
};

struct VirtualShadowMapStreamCandidateFaceGate
{
    uint32_t statisticsHandle = UINT32_MAX;
    uint32_t pagesHandle = UINT32_MAX;
    uint32_t coarsePage = 0u;
    uint32_t dirtyBitMask = 2u;
};

struct VirtualShadowMapStreamCandidateJob
{
    ComputePipeline* gatePipeline = nullptr;
    ComputePipeline* preparePipeline = nullptr;
    Buffer* bounds = nullptr;
    Buffer* locators = nullptr;
    Buffer* stateBuffer = nullptr;
    uint32_t sourceParamsHandle = UINT32_MAX;
    uint32_t boundsHandle = UINT32_MAX;
    uint32_t locatorsHandle = UINT32_MAX;
    uint32_t stateHandle = UINT32_MAX;
    uint32_t candidateCount = 0u;
    uint32_t requiredSerial = 0u;
    std::shared_ptr<void> retainer;
    std::vector<ResourceLease> leases;

    bool valid() const
    {
        return gatePipeline != nullptr && preparePipeline != nullptr &&
            bounds != nullptr && locators != nullptr && stateBuffer != nullptr &&
            candidateCount != 0u && requiredSerial != 0u;
    }
};

Result<> recordVirtualShadowMapStreamCandidateJob(
    CommandBuffer& commands,
    ResourceRegistry& registry,
    const VirtualShadowMapStreamCandidateJob& job,
    std::span<const VirtualShadowMapStreamCandidateFaceGate> faces,
    RenderGraphExecutionContext* gpuProfiler = nullptr);

struct VirtualShadowMapCasterResources
{
    Buffer* parameters = nullptr;
    uint32_t triangleCapacity = 0;
    uint32_t instanceTable = UINT32_MAX;
    // The root of work item i is at i * kVSMHierarchyHZBTreeStride.
    uint32_t hierarchyNodes = UINT32_MAX;
    uint32_t hierarchyRootCount = 0;
    scene::Bounds bounds;
    std::vector<ResourceLease> leases;
    std::shared_ptr<void> owner;
    bool streamed = false;
    bool displacedGeometry = false;
    bool hasStreamCandidateCache = false;
    uint64_t sceneIdentity = 0;
    uint64_t structuralRevision = 0;
    // Immutable terminal geometry and shadow material texture publication.
    uint64_t dependencyKey = 0;
    uint64_t geometryRevision = 0;
    uint64_t texturePublicationRevision = 0;
    uint64_t tessellationKey = 0;
    VirtualShadowMapShadowLODDiagnostics shadowLOD;
    // CPU-only immutable primitive topology, shared across base upload snapshots.
    std::shared_ptr<VirtualShadowMapLODMetadataCache> lodMetadata;
    std::shared_ptr<VirtualShadowMapGPUHierarchy> gpuLOD;
    // Exact asset pages referenced by streamed shadow triangle candidates.
    std::shared_ptr<const std::vector<uint8_t>> observedStreamPages;
    // Optional GPU-gated stream candidate cache update executed right before VSM build.
    VirtualShadowMapStreamCandidateJob streamCandidateJob;
    VirtualShadowMapVoxelCasters voxelCasters;
    VirtualShadowMapAdaptivePatchCasters adaptivePatchCasters;
    // Sorted by id. Hidden/deleted casters are absent so the cache can invalidate
    // their previous bounds when comparing committed snapshots.
    std::vector<VirtualShadowMapCasterState> states;
};

// Captures the complete scene, independent of primary-view visibility. Resident
// scenes upload world-space triangles and conservative 64-slot cluster bounds;
// streamed scenes decode the complete locked terminal cut through the shared
// page pool. Uploads are immutable and retained by this recording. No shadow
// cache or stream traversal is performed.
Result<VirtualShadowMapCasterResources> prepareVirtualShadowMapCasters(
    Device& device, CommandBuffer& commands, const scene::Scene& scene,
    const MeshletStreamShadowGeometryView* stream, std::string& log,
    const VirtualShadowMapCasterSettings& settings = {});

// Selects a shared conservative cut for all admitted light projections. The
// source snapshot owns immutable authored keys and complete caster bounds.
// Zero error forces finest available geometry; streaming can retain a complete
// resident ancestor cut while requesting refinement for later frames.
// maxWorldError limits replacement error independently of projected XY size.
// Runtime passes reserve half the existing shadow bias for this geometry budget.
Result<VirtualShadowMapCasterResources> prepareVirtualShadowMapShadowLOD(
    Device& device, CommandBuffer& commands, const scene::Scene& scene,
    const MeshletStreamShadowGeometryView* stream, const VirtualShadowMapCasterResources& base,
    const VirtualShadowMapCasterSettings& settings,
    std::span<const VirtualShadowMapLODProjection> projections, float maxErrorTexels, std::string& log,
    float maxWorldError = std::numeric_limits<float>::max());

// Publishes every hierarchy candidate once. GPU selection is independent for
// each shadow view; no projection-dependent cut is chosen or read back here.
Result<VirtualShadowMapCasterResources> prepareVirtualShadowMapGPUShadowLOD(
    Device& device, CommandBuffer& commands, const scene::Scene& scene,
    const MeshletStreamShadowGeometryView* stream, const VirtualShadowMapCasterResources& base,
    const VirtualShadowMapCasterSettings& settings, std::string& log, CPUProfileRecorder* profiler = nullptr);

struct VirtualShadowMapCasterLayerBindings
{
    // A mask followed by static and dynamic parameters, or by merge parameters alone.
    static constexpr size_t kBufferCount = 3;
    std::array<std::shared_ptr<Buffer>, kBufferCount> buffers;
    std::array<ResourceLease, kBufferCount> leases;
    std::shared_ptr<void> sourceOwner;
};

// An immutable mask is keyed by triangle slots. Parameters additionally depend
// on the source publication, which owns their referenced geometry buffers.
class VirtualShadowMapCasterLayerCache
{
public:
    using AcquireBuffer = std::function<Result<std::shared_ptr<Buffer>>(size_t, const BufferDesc&)>;
    Result<std::shared_ptr<const VirtualShadowMapCasterLayerBindings>> prepare(
        ResourceRegistry& registry, const VirtualShadowMapCasterResources& source,
        std::span<const uint64_t> dynamicCasterIds, bool merge, const AcquireBuffer& acquireBuffer);

private:
    uint32_t triangleCapacity_ = 0;
    std::vector<std::array<uint32_t, 2>> ranges_;
    std::shared_ptr<const VirtualShadowMapCasterLayerBindings> bindings_;
};

// Pass-owned resident uploads, independent of the view and frame. The cache
// must be destroyed before its device, like the pass's other GPU resources.
// Streamed GPU LOD snapshots reuse immutable uploads. Residency synchronization
// and writable page feedback belong to each recording.
class VirtualShadowMapCasterCache
{
public:
    Result<VirtualShadowMapCasterResources> prepare(
        Device& device, CommandBuffer& commands, const scene::Scene& scene,
        const MeshletStreamShadowGeometryView* stream, std::string& log,
        const VirtualShadowMapCasterSettings& settings = {});
    // Select from the snapshot just returned by prepare, with the same caster settings.
    Result<VirtualShadowMapCasterResources> prepareShadowLOD(
        Device& device, CommandBuffer& commands, const scene::Scene& scene,
        const MeshletStreamShadowGeometryView* stream, const VirtualShadowMapCasterResources& base,
        const VirtualShadowMapCasterSettings& settings, std::span<const VirtualShadowMapLODProjection> projections,
        float maxErrorTexels, std::string& log, float maxWorldError);
    Result<VirtualShadowMapCasterResources> prepareGPUShadowLOD(
        Device& device, CommandBuffer& commands, const scene::Scene& scene,
        const MeshletStreamShadowGeometryView* stream, const VirtualShadowMapCasterResources& base,
        const VirtualShadowMapCasterSettings& settings, std::string& log, CPUProfileRecorder* profiler = nullptr);
    struct PageRequestPool;
    Result<> prepareStreamCandidateCache(
        Device& device, CommandBuffer& commands, const MeshletStreamShadowGeometryView& stream,
        VirtualShadowMapCasterResources& casters, std::string& log, RenderGraphExecutionContext* gpuProfiler = nullptr);

private:
    struct Resident;
    struct StreamedBase;
    struct StreamedHierarchy;
    struct StreamCandidateCache;
    std::shared_ptr<Resident> resident_;
    std::shared_ptr<StreamedBase> streamedBase_;
    std::shared_ptr<StreamedHierarchy> streamedHierarchy_;
    std::shared_ptr<StreamCandidateCache> streamCandidateCache_;
    std::shared_ptr<PageRequestPool> pageRequestPool_;
    std::shared_ptr<VirtualShadowMapLODMetadataCache> lodMetadata_;
};

} // namespace metallic::render
