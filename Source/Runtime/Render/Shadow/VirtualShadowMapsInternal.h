#pragma once

#include "Runtime/Render/Shadow/VirtualShadowMaps.h"
#include "Runtime/Render/Shadow/VirtualShadowMapBatchInterop.h"
#include "Runtime/Render/Shadow/VirtualShadowMapCasters.h"
#include "Runtime/Render/Shadow/VirtualShadowMapPhysicalPoolInterop.h"
#include "Runtime/Render/Shadow/VirtualShadowMapProjectionGrid.h"
#include "Runtime/Render/ClusterLightGrid.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Scene/Scene.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace metallic::render {

namespace virtual_shadow_map_detail {

constexpr uint32_t kDrawBatchSize = kVSMDrawBatchSize;
constexpr uint32_t kVirtualShadowMapLODCompactChangedPerView = 256u;
inline std::atomic<uint64_t> nextWorldShadowSnapshotToken{1};

uint32_t hybridScratchPageCount(uint32_t physicalPages, uint32_t pageSize);
uint32_t vsmVoxelSwScratchPageCount(uint32_t physicalPages, uint32_t pageSize);

inline uint32_t packProjectionQualityFlags(float normalBias, float contactShadowLength)
{
    const uint32_t nb = normalBias > 0.0f
        ? std::min(4095u, static_cast<uint32_t>(std::lround(std::clamp(normalBias, 0.0f, 8.0f) * (4095.0f / 8.0f))))
        : 0u;
    const uint32_t cs = contactShadowLength > 0.0f
        ? std::min(65535u, static_cast<uint32_t>(std::lround(std::clamp(contactShadowLength, 0.0f, 1.0f) * 65535.0f)))
        : 0u;
    return (nb << 4u) | (cs << 16u);
}

inline ShadowPush makeMarkShadowPush(const ShadowPush& push)
{
    ShadowPush mark = push;
    const float normalBiasTexels = (mark.lightType == uint32_t(VirtualShadowMapLightType::Directional) &&
        ((mark.projectionFlags >> 4u) & 0xfffu) != 0u)
        ? float((mark.projectionFlags >> 4u) & 0xfffu) * (8.0f / 4095.0f)
        : 0.0f;
    if (mark.filterMode == uint32_t(VirtualShadowMapFilter::PCSS)) {
        mark.filterMode = uint32_t(VirtualShadowMapFilter::PCF);
        if (mark.lightType == uint32_t(VirtualShadowMapLightType::Directional)) {
            // Directional PCSS scales its max kernel up to 2x across outer clipmap bounds (LevelTexelScale).
            mark.pcfRadius = std::min(mark.pcfRadius * 2.0f, 32.0f) + normalBiasTexels;
        } else {
            mark.pcfRadius = std::min(mark.pcfRadius, 2.0f);
        }
    } else if (mark.filterMode == uint32_t(VirtualShadowMapFilter::PCF) && normalBiasTexels > 0.0f) {
        mark.pcfRadius += normalBiasTexels;
    }
    return mark;
}

constexpr uint32_t kVSMVoxelSwBin1x1Capacity = 524288u;
constexpr uint32_t kVSMVoxelSwBinMultiCapacity = 524288u;
constexpr uint32_t kVSMVoxelSwViewBasisCapacity = 65536u;
constexpr uint32_t kVSMVoxelSwMaxPhysicalPages = 16384u;

struct StreamVoxelVSMSwPush
{
    uint32_t clustersBuffer = UINT32_MAX;
    uint32_t bricksBuffer = UINT32_MAX;
    uint32_t instancesBuffer = UINT32_MAX;
    uint32_t dynamicInstancesBuffer = UINT32_MAX;
    uint32_t voxelStatsBuffer = UINT32_MAX;
    uint32_t assembliesBuffer = UINT32_MAX;
    uint32_t assemblyInstancesBuffer = UINT32_MAX;
    uint32_t projectionsBuffer = UINT32_MAX;
    uint32_t pagesBuffer = UINT32_MAX;
    uint32_t statisticsBuffer = UINT32_MAX;
    uint32_t ownersBuffer = UINT32_MAX;
    uint32_t pageHierarchyOffset = 0u;
    uint32_t pageHierarchyLevelWords = 0u;
    uint32_t swDepthBuffer = UINT32_MAX;
    uint32_t swBin1x1Buffer = UINT32_MAX;
    uint32_t swBinMultiBuffer = UINT32_MAX;
    uint32_t swViewBasesBuffer = UINT32_MAX;
    uint32_t swTouchedPagesBuffer = UINT32_MAX;
    uint32_t swIndirectBuffer = UINT32_MAX;
    uint32_t clusterCount = 0u;
    uint32_t brickCount = 0u;
    uint32_t staticInstanceCount = 0u;
    uint32_t dynamicInstanceCapacity = 0u;
    uint32_t assemblyCount = 0u;
    uint32_t assemblyInstanceCount = 0u;
    uint32_t totalPages = 0u;
    uint32_t packedConfig = 0u;
    uint32_t packedPhysGrid = 0u;
    uint32_t physicalPageCount = 0u;
    uint32_t bin1x1Capacity = 0u;
    uint32_t binMultiCapacity = 0u;
    uint32_t viewBasisCapacity = 0u;
};
static_assert(sizeof(StreamVoxelVSMSwPush) == 128);

struct VSMVoxelSwPipelines
{
    Device* device = nullptr;
    bool sharedPhysicalPool = false;
    std::unique_ptr<ShaderModule> buildShader, clearShader, raster1x1Shader, rasterMultiShader;
    std::unique_ptr<ShaderModule> mergeMeshShader, mergeFragShader;
    std::unique_ptr<ComputePipeline> build, clear, raster1x1, rasterMulti;
    std::unique_ptr<GraphicsPipeline> merge;
};

Result<> ensureVSMVoxelSwPipelines(Device& device, bool sharedPhysicalPool,
    std::shared_ptr<VSMVoxelSwPipelines>& target, std::string& log);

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
    std::string& log);

Result<> recordVSMVoxelSwMerge(
    CommandBuffer& commands,
    ResourceRegistry& registry,
    const std::vector<ResourceLease>& leases,
    const VSMVoxelSwPipelines& pipelines,
    const StreamVoxelVSMSwPush& push,
    Buffer& swIndirect,
    uint64_t& meshDraws,
    std::string& log);

struct ShadowProjectionJob
{
    uint32_t pages, statistics, projections, atlas;
    uint32_t filterMode, shadow, debug, physicalPagesX;
    uint32_t clipmapCount, enabled, lightType, projectionFace;
    uint32_t pointFaces, projectionFlags, samplePhase;
    float lightRange, sourceRadius, angularRadius, lodScreenRayLength;
    uint32_t receiverGeometry, receiverLOD;
};
static_assert(sizeof(ShadowProjectionJob) == 84);

struct ShadowReceiverGeometry
{
    uint32_t visibility, records, groups, pages;
    uint32_t pageTable, params, recordCapacity, flags;
    uint32_t skinInstances = UINT32_MAX, skinBones = UINT32_MAX;
    uint32_t skinWeights = UINT32_MAX, skinPageTable = UINT32_MAX;
};
static_assert(sizeof(ShadowReceiverGeometry) == 48);

struct ShadowFace
{
    uint32_t atlas, pages, projections, statistics;
    uint32_t physicalPagesX, clipmapCount, pageSize, reserved;
};
static_assert(sizeof(ShadowFace) == 32);

struct ShadowProjection
{
    std::array<float, 4> rowX, rowY, rowZ, rowW, metric;
    std::array<uint32_t, 4> page;
    std::array<float, 4> originNear;
};
static_assert(sizeof(ShadowProjection) == 112);

struct ShadowMaterial
{
    std::array<float, 4> alpha;
    std::array<uint32_t, 4> resources;
    std::array<float, 4> uvX, uvY;
};
static_assert(sizeof(ShadowMaterial) == 64);

using Vector = std::array<float, 3>;
float dot(const Vector& a, const Vector& b);
Vector cross(const Vector& a, const Vector& b);
Vector normalized(Vector value);
bool validProjectionSettings(const VirtualShadowMapSettings& settings);
Result<> validateProjectionLight(const VirtualShadowMapLight& light, std::string& log);
std::vector<ShadowProjection> makeProjections(const scene::Bounds& bounds, const ViewConstants& view,
    Vector direction, const VirtualShadowMapSettings& settings);
std::pair<Vector, Vector> projectedBounds(const scene::Bounds& bounds, const ShadowProjection& projection);
float localFarExtent(const scene::Bounds& bounds, const VirtualShadowMapLight& light);
bool useDistantLightSinglePage(const ViewConstants& view, const VirtualShadowMapLight& light,
    const VirtualShadowMapSettings& settings);
std::vector<ShadowProjection> makeLocalProjections(const VirtualShadowMapLight& light,
    float farPlane, const VirtualShadowMapSettings& settings);
bool compatibleLight(const VirtualShadowMapLight& a, const VirtualShadowMapLight& b);
bool compatibleSettings(const VirtualShadowMapSettings& a, const VirtualShadowMapSettings& b);

struct ShadowAtlas
{
    std::shared_ptr<Texture> texture;
    std::shared_ptr<TextureView> view;
};

struct SharedShadowPoolStorage
{
    Device* device = nullptr;
    uint32_t capacity = 0, pageSize = 0, pagesX = 0, pagesY = 0, layers = 0;
    std::shared_ptr<ShadowAtlas> atlas, staticAtlas;
    std::vector<std::shared_ptr<Buffer>> hzbBanks;
    std::shared_ptr<Buffer> hzbTable;
    std::shared_ptr<Buffer> hybridDepth, rasterHZB;
    std::shared_ptr<Buffer> swVoxelDepth, swVoxelBin1x1, swVoxelBinMulti, swVoxelViewBases;
    std::shared_ptr<Buffer> metadata, batchArguments;
    std::array<std::shared_ptr<Buffer>, 2> historySlots;
    std::vector<ResourceLease> leases;
};

struct SharedShadowPoolFrame
{
    std::shared_ptr<SharedShadowPoolStorage> storage;
    std::shared_ptr<const std::vector<VirtualShadowMapCasterState>> casters;
    std::weak_ptr<void> casterOwner;
    std::shared_ptr<Buffer> metadata, history, jobs;
    std::shared_ptr<Buffer> batchJobs, batchArguments;
    std::shared_ptr<Buffer> publicationFaces;
    std::shared_ptr<Buffer> markGrid;
    std::vector<std::shared_ptr<void>> pipelineOwners;
    std::vector<ResourceLease> leases;
    std::shared_ptr<SubmissionTransaction> submission;
    GPUCompletionPoint completion;
    ViewCameraConstants receiverCamera{};
    uint32_t receiverCutSerial = 0;
    uint32_t faceCount = 0, frameIndex = 0;
    uint64_t allocationSerial = 0;
    bool lodPageRequestsCopied = false;
    bool lodPageRequestsDispatched = false;
    Buffer* lodPageRequestsSource = nullptr;
};

struct ShadowBatchBin
{
    uint64_t pipelineHash = 0;
    PreparedExecution execution;
    std::vector<ShadowBatchJob> jobs;
    uint32_t firstJob = 0, argumentWord = 0, upperBound = 0;
    bool indirect = false;
    bool compactRows = false;
};

class ShadowBatchStage
{
public:
    bool empty() const { return activeCount_ == 0; }
    std::span<ShadowBatchBin> bins() { return std::span(bins_).first(activeCount_); }
    std::span<const ShadowBatchBin> bins() const { return std::span(bins_).first(activeCount_); }

    ShadowBatchBin& bin(const auto& pipeline)
    {
        const uint64_t pipelineHash = pipeline.psoHash();
        const auto active = bins();
        const auto found = std::ranges::lower_bound(active, pipelineHash, {}, &ShadowBatchBin::pipelineHash);
        if (found != active.end() && found->pipelineHash == pipelineHash) { return *found; }
        const size_t index = found - active.begin();
        if (activeCount_ == bins_.size()) { bins_.emplace_back(); }
        bins_[activeCount_].pipelineHash = pipelineHash;
        bins_[activeCount_].execution = pipeline.execution();
        // Keep PSO traversal sorted as new bins enter the active prefix.
        std::rotate(bins_.begin() + index, bins_.begin() + activeCount_, bins_.begin() + activeCount_ + 1);
        ++activeCount_;
        return bins_[index];
    }

    void clear()
    {
        for (auto& bin : bins()) {
            bin.execution = {};
            bin.jobs.clear();
            bin.upperBound = 0;
            bin.indirect = false;
        }
        activeCount_ = 0;
    }

private:
    std::vector<ShadowBatchBin> bins_;
    size_t activeCount_ = 0;
};

struct ShadowBatchRecordingScratch
{
    std::array<ShadowBatchStage, 16> stages;
    std::array<std::array<ShadowBatchStage, 2>, 6> layerStages;

    void clear()
    {
        for (auto& stage : stages) { stage.clear(); }
        for (auto& group : layerStages) {
            for (auto& stage : group) { stage.clear(); }
        }
    }
};

void setGridJobs(VirtualShadowMapProjectionGrid& grid, uint32_t slot, uint32_t first, uint32_t count);
Result<> bindGridBuffer(ResourceRegistry& registry, std::vector<ResourceLease>& leases, Buffer& buffer, uint32_t& index);
Result<> bindLightGrid(ResourceRegistry& registry, std::vector<ResourceLease>& leases,
    const ClusterLightGridSnapshot& snapshot, VirtualShadowMapProjectionGrid& grid);

} // namespace virtual_shadow_map_detail

struct VirtualShadowMaps::CasterChangeContext
{
    static constexpr size_t kMissingCaster = std::numeric_limits<size_t>::max();
    struct Change
    {
        size_t previous, current;
        bool content = false, transform = false, material = false;
        bool lod = false, texture = false, tessellation = false;
    };
    struct Diff
    {
        std::vector<Change> changes;
        std::vector<scene::Bounds> dirtyBounds;
        std::vector<size_t> currentForPrevious;

        Diff(std::span<const VirtualShadowMapCasterState> previous, std::span<const VirtualShadowMapCasterState> current,
            bool layered)
        {
            if (layered) { currentForPrevious.resize(previous.size(), kMissingCaster); }
            size_t oldIndex = 0, newIndex = 0;
            while (oldIndex < previous.size() || newIndex < current.size()) {
                if (newIndex == current.size() || (oldIndex < previous.size() && previous[oldIndex].id < current[newIndex].id)) {
                    dirtyBounds.push_back(previous[oldIndex].bounds);
                    changes.push_back({oldIndex++, kMissingCaster});
                    continue;
                }
                if (oldIndex == previous.size() || current[newIndex].id < previous[oldIndex].id) {
                    dirtyBounds.push_back(current[newIndex].bounds);
                    changes.push_back({kMissingCaster, newIndex++});
                    continue;
                }
                const auto& old = previous[oldIndex];
                const auto& next = current[newIndex];
                if (layered) { currentForPrevious[oldIndex] = newIndex; }
                const bool displacement = (old.tessellationKey != 0 || next.tessellationKey != 0) &&
                    old.displacementMaterialKey != next.displacementMaterialKey;
                const bool content = old.contentKey != next.contentKey || displacement;
                const bool lod = old.lodKey != next.lodKey;
                const bool texture = old.textureKey != next.textureKey;
                const bool tessellation = old.tessellationKey != next.tessellationKey;
                if (content || lod || texture || tessellation) {
                    changes.push_back({oldIndex, newIndex, content, old.transformKey != next.transformKey,
                        old.materialKey != next.materialKey || displacement, lod, texture, tessellation});
                    dirtyBounds.push_back(old.bounds);
                    dirtyBounds.push_back(next.bounds);
                }
                ++oldIndex;
                ++newIndex;
            }
        }
    };
    std::unordered_map<const std::vector<VirtualShadowMapCasterState>*, Diff> diffs;
};

struct VirtualShadowMapPhysicalPool::Impl
{
    struct MarkPermutation
    {
        int pageShift;
        bool lightGrid, receiverMask, gpuWork, celestial, hasPointLights;
        int localFilterMode;
        bool operator==(const MarkPermutation&) const = default;
    };
    struct MarkPipeline
    {
        MarkPermutation permutation;
        std::unique_ptr<ShaderModule> shader;
        std::unique_ptr<ComputePipeline> pipeline;
    };
    struct ResetPermutation
    {
        bool clusterPageRaster, dirtyPageHierarchy, compactBuild, instanceBuild;
        bool operator==(const ResetPermutation&) const = default;
    };
    struct ResetPipeline
    {
        ResetPermutation permutation;
        std::shared_ptr<ShaderModule> shader;
        std::shared_ptr<ComputePipeline> pipeline;
    };
    Device* device = nullptr;
    std::shared_ptr<virtual_shadow_map_detail::SharedShadowPoolFrame> committed, pending, recording;
    std::array<std::shared_ptr<ShaderModule>, 10> shaders;
    std::array<std::shared_ptr<ComputePipeline>, 10> pipelines;
    std::shared_ptr<ResetPipeline> batchedReset;
    std::vector<std::shared_ptr<virtual_shadow_map_detail::SharedShadowPoolFrame>> frames;
    std::shared_ptr<MarkPipeline> viewMark;
    virtual_shadow_map_detail::ShadowBatchRecordingScratch batchScratch;
    std::vector<BufferBarrierDesc> barriers, activeViewBarriers;
    Result<> recordViewMark(CommandBuffer& commands, ResourceRegistry& registry, ShadowPush common, uint32_t jobTable,
        std::span<const VirtualShadowMapFaceRequest> faces, const VirtualShadowMapSettings& settings,
        const ClusterLightGridSnapshot* grid, const ViewConstants& view, int localFilterMode, bool includeCelestial,
        bool hasPointLights, std::string& log, CPUProfileRecorder* profiler);
};

struct VirtualShadowMaps::Programs
{
    Device* device = nullptr;
    uint64_t coverageKey = 0;
    bool collectReceiverCoverage = false;
    bool collectGPUWork = false;
    bool optimizeProjectionStatistics = false;
    bool groupProjectionStatistics = false;
    bool directional = false;
    uint32_t projectionFilterMode = UINT32_MAX;
    bool adaptiveRayCount = false;
    bool localSMRTStateReuse = false;
    uint32_t markCacheLevels = 12;
    int markPageShift = -1;
    bool compactBuild = false;
    bool pageWindowRaster = false;
    bool clusterPageRaster = false;
    bool packedRasterWork = false;
    bool coarseInteriorClip = false;
    bool coarseTicketLOD = false;
    bool fineTicketLOD = false;
    bool packedHardwareClip = false;
    bool streamCandidateCache = false;
    bool singleScanStreamLOD = false;
    bool parallelStreamLOD = false;
    bool directBuildGroupLOD = false;
    bool clusterHybridRaster = false;
    bool twoPassHZB = false;
    bool hierarchyHZB = false;
    bool instanceBuild = false;
    bool dirtyPageHierarchy = false;
    bool receiverMask = false;
    bool staticPageHZB = false;
    bool refinedReceiver = false;
    bool sharedPhysicalPool = false;
    bool batchBuildRaster = false;
    bool compactShadowViews = false;
    bool gpuLOD = false;
    std::array<std::unique_ptr<ShaderModule>, 30> shaders;
    std::array<std::unique_ptr<ComputePipeline>, 16> compute;
    std::unique_ptr<ComputePipeline> selectLOD;
    std::unique_ptr<ComputePipeline> hybridClear, hybridRaster;
    std::unique_ptr<ComputePipeline> buildRasterHZB, retestRasterHZB;
    std::unique_ptr<ComputePipeline> prepareHierarchyHZB, resetHierarchyPost, retestHierarchyHZB, finalizeHierarchyPost;
    int onePassPageShift = -1;
    bool onePassLocalFiltered = false;
    int onePassLocalFilterMode = -2;
    int onePassDirFilterMode = -2;
    std::array<std::unique_ptr<ShaderModule>, 2> onePassShaders;
    std::array<std::unique_ptr<ComputePipeline>, 2> onePassComputes;
    int onePassDirComputeFilterMode = -2;
    std::unique_ptr<ShaderModule> onePassDirShader;
    std::unique_ptr<ComputePipeline> onePassDirCompute;
    std::unique_ptr<GraphicsPipeline> raster;
    std::unique_ptr<GraphicsPipeline> packedRaster;
    std::unique_ptr<ShaderModule> coarseWorkShader, coarseRasterShader, packedCoarseFinalizeShader;
    std::unique_ptr<ComputePipeline> buildCoarseWork, packedCoarseFinalize;
    std::unique_ptr<GraphicsPipeline> packedCoarseRaster;
    std::unique_ptr<GraphicsPipeline> clear;
    std::shared_ptr<virtual_shadow_map_detail::VSMVoxelSwPipelines> voxelSw;
};

struct VirtualShadowMaps::Cache
{
    Device* device = nullptr;
    std::shared_ptr<virtual_shadow_map_detail::ShadowAtlas> atlas;
    std::shared_ptr<virtual_shadow_map_detail::ShadowAtlas> staticAtlas;
    std::shared_ptr<Buffer> staticHZB;
    struct DynamicCaster { size_t index; uint64_t lastChanged; };
    std::vector<DynamicCaster> dynamic; // Sorted indices into this submitted snapshot.
    uint64_t cacheFrame = 0, recordedFrame = 0;
    uint64_t worldSnapshotToken = 0;
    std::shared_ptr<Buffer> pages;
    std::shared_ptr<Buffer> lodSelection;
    std::shared_ptr<Buffer> lodStatistics;
    std::shared_ptr<Buffer> lodZeroChanges;
    std::shared_ptr<void> lodPageRequestsOwner;
    Buffer* lodPageRequests = nullptr;
    uint32_t lodPageTableSerial = 0;
    uint32_t lodPageCount = 0;
    bool lodRequestsEnabled = false;
    bool lodPackedViewMask = false;
    uint64_t lodLayoutKey = 0;
    std::vector<virtual_shadow_map_detail::ShadowProjection> projections;
    std::vector<std::array<int64_t, 2>> origins;
    std::weak_ptr<void> casterOwner;
    std::shared_ptr<const std::vector<VirtualShadowMapCasterState>> casters;
    VirtualShadowMapSettings settings;
    VirtualShadowMapLight light;
    float farPlane = 0;
    uint64_t sceneIdentity = 0, dependencyKey = 0;
    uint64_t geometryRevision = 0, texturePublicationRevision = 0, tessellationKey = 0;
    uint32_t epoch = 0;
    bool enabled = false;
    bool receiverMask = false;
    GPUCompletionPoint completion;
    std::shared_ptr<SubmissionTransaction> submission;
    std::weak_ptr<virtual_shadow_map_detail::SharedShadowPoolStorage> physicalPoolStorage;
    uint64_t poolSerial = 0;
};

struct VirtualShadowMaps::ResourcePool
{
    static constexpr size_t kCasterLayerBufferFirst = 25;
    static constexpr size_t kCoarseRasterQueue = kCasterLayerBufferFirst + 2 * VirtualShadowMapCasterLayerBindings::kBufferCount;
    static constexpr size_t kLODInitStaging = kCoarseRasterQueue + 1;
    static constexpr size_t kVoxelSwDepth = kLODInitStaging + 1;
    static constexpr size_t kVoxelSwBin1x1 = kVoxelSwDepth + 1;
    static constexpr size_t kVoxelSwBinMulti = kVoxelSwBin1x1 + 1;
    static constexpr size_t kVoxelSwViewBases = kVoxelSwBinMulti + 1;
    static constexpr size_t kVoxelSwTouchedPages = kVoxelSwViewBases + 1;
    static constexpr size_t kVoxelSwIndirect = kVoxelSwTouchedPages + 1;
    static constexpr size_t kBufferSlotCount = kVoxelSwIndirect + 1;
    enum class ReuseMode : uint8_t
    {
        // Host-visible uploads must wait for GPU completion before CPU overwrite.
        HostComplete,
        // Device-only intermediates reuse a single backing in GPU queue order.
        // Callers that need readback must copy within the producing command buffer
        // rather than reading a retained Device buffer after a later frame overwrites it.
        DeviceSequential,
        // Temporal ping-pong device buffers (pages, lodSelection) keep two slots
        // so the current frame never aliases the previous-frame cache input.
        DevicePingPong,
    };
    struct BufferEntry
    {
        std::shared_ptr<Buffer> buffer;
        GPUCompletionPoint completion;
        GPUCompletionPoint previousCompletion;
        std::shared_ptr<SubmissionTransaction> submission;
    };
    struct TextureEntry
    {
        virtual_shadow_map_detail::ShadowAtlas resource;
        GPUCompletionPoint completion;
        GPUCompletionPoint previousCompletion;
        std::shared_ptr<SubmissionTransaction> submission;
        uint32_t pageSize = 0;
    };
    Device* device = nullptr;
    std::array<std::vector<BufferEntry>, kBufferSlotCount> buffers;
    std::array<std::vector<TextureEntry>, 4> textures;
    std::array<std::shared_ptr<TextureView>, 2> externalViews;
    std::array<VirtualShadowMapCasterLayerCache, 2> casterLayerCaches;
    VirtualShadowMapResourcePoolStats stats;
    GPUCompletionPoint lastAcceptedCompletion;
    GPUCompletionPoint activeCompletion;
    std::shared_ptr<SubmissionTransaction> activeSubmission;
    bool dependencyAdded = false;

    static bool isIdleForEviction(const GPUCompletionPoint& completion, const std::shared_ptr<SubmissionTransaction>& submission, long useCount)
    {
        return !submission && useCount == 1 && (!completion.valid() || completion.isComplete());
    }

    static bool isSubmittedUnfinished(const GPUCompletionPoint& completion, const GPUCompletionPoint& current)
    {
        return completion.valid() && completion.isSubmitted() && !completion.isCancelled() && !completion.sameSubmission(current);
    }

    void resolveActiveSubmission()
    {
        if (!activeSubmission) { return; }
        const bool cancelled = activeSubmission->cancelled() || activeCompletion.isCancelled();
        const bool submitted = !cancelled && activeSubmission->resolved() && activeCompletion.isSubmitted();
        if (!cancelled && !submitted) { return; }
        auto resolve = [&](auto& entry) {
            if (entry.submission != activeSubmission) { return; }
            if (cancelled) { entry.completion = entry.previousCompletion; }
            entry.previousCompletion = {};
            entry.submission.reset();
        };
        for (auto& slot : buffers) {
            for (auto& entry : slot) { resolve(entry); }
        }
        for (auto& slot : textures) {
            for (auto& entry : slot) { resolve(entry); }
        }
        if (submitted) { lastAcceptedCompletion = activeCompletion; }
        activeSubmission.reset();
        activeCompletion = {};
        dependencyAdded = false;
    }

    Result<> ensureRecording(CommandBuffer& commands, const GPUCompletionPoint& completion)
    {
        resolveActiveSubmission();
        if (!completion.valid()) { return {}; }
        if (activeSubmission && activeCompletion.sameSubmission(completion)) { return {}; }
        if (activeSubmission) { return {}; }
        auto transaction = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
        if (auto r = commands.addSubmissionTransaction(transaction); !r) { return r; }
        activeSubmission = std::move(transaction);
        activeCompletion = completion;
        dependencyAdded = false;
        return {};
    }

    Result<> ensureOrderDependency(CommandBuffer& commands, const GPUCompletionPoint& entryCompletion, const GPUCompletionPoint& current)
    {
        if (!dependencyAdded && isSubmittedUnfinished(lastAcceptedCompletion, current)) {
            if (auto r = addCommandDependency(commands, lastAcceptedCompletion); !r) { return r; }
            dependencyAdded = true;
        }
        if (isSubmittedUnfinished(entryCompletion, current) &&
            (!lastAcceptedCompletion.valid() || !entryCompletion.sameSubmission(lastAcceptedCompletion))) {
            if (auto r = addCommandDependency(commands, entryCompletion); !r) { return r; }
        }
        return {};
    }

    template <typename Predicate>
    void pruneObsoleteTextures(size_t slot, Predicate&& isObsolete)
    {
        resolveActiveSubmission();
        std::erase_if(textures[slot], [&](const TextureEntry& entry) {
            if (!isObsolete(entry) || !isIdleForEviction(entry.completion, entry.submission, entry.resource.texture.use_count())) {
                return false;
            }
            ++stats.textureEvictions;
            return true;
        });
    }

    Result<std::shared_ptr<Buffer>> buffer(size_t slot, const BufferDesc& desc, CommandBuffer& commands,
        const GPUCompletionPoint& completion, ReuseMode mode = ReuseMode::HostComplete, const Buffer* exclude = nullptr)
    {
        if (auto r = ensureRecording(commands, completion); !r) { return std::unexpected(r.error()); }
        const bool trackInPool = completion.valid() && activeSubmission && activeCompletion.sameSubmission(completion);
        const bool deviceReuse = mode != ReuseMode::HostComplete && desc.memoryLocation == MemoryLocation::Device;
        BufferEntry* vacant = nullptr;
        if (trackInPool) {
            size_t chosenIndex = SIZE_MAX;
            for (size_t index = 0; index < buffers[slot].size(); ++index) {
                auto& entry = buffers[slot][index];
                if (entry.submission) { continue; }
                const auto& existing = entry.buffer->desc();
                const bool compatible = existing.size >= desc.size && existing.structureStride == desc.structureStride &&
                    existing.usage == desc.usage && existing.memoryLocation == desc.memoryLocation;
                if (deviceReuse) {
                    if (entry.buffer.get() == exclude) { continue; }
                    if (compatible) {
                        chosenIndex = index;
                        break;
                    }
                    if (!vacant && isIdleForEviction(entry.completion, entry.submission, entry.buffer.use_count())) {
                        vacant = &entry;
                    }
                } else {
                    // Host uploads require GPU completion and sole wrapper ownership
                    // before CPU writes may overwrite the mapped memory.
                    if (!isIdleForEviction(entry.completion, entry.submission, entry.buffer.use_count())) { continue; }
                    if (compatible) {
                        chosenIndex = index;
                        break;
                    }
                    if (!vacant) { vacant = &entry; }
                }
            }
            if (chosenIndex != SIZE_MAX) {
                auto& chosen = buffers[slot][chosenIndex];
                if (deviceReuse) {
                    if (auto r = ensureOrderDependency(commands, chosen.completion, completion); !r) {
                        return std::unexpected(r.error());
                    }
                }
                chosen.previousCompletion = chosen.completion;
                chosen.completion = completion;
                chosen.submission = activeSubmission;
                std::shared_ptr<Buffer> result = chosen.buffer;
                ++stats.bufferReuses;
                if (deviceReuse) {
                    // Evict any obsolete idle buffers left behind by prior capacity changes.
                    const Buffer* keep = result.get();
                    std::erase_if(buffers[slot], [&](const BufferEntry& entry) {
                        if (entry.buffer.get() == keep || entry.buffer.get() == exclude) { return false; }
                        const bool oversizedDiscard = mode == ReuseMode::DeviceSequential ||
                            entry.buffer->desc().size < desc.size;
                        if (!oversizedDiscard || !isIdleForEviction(entry.completion, entry.submission, entry.buffer.use_count())) {
                            return false;
                        }
                        ++stats.bufferEvictions;
                        return true;
                    });
                }
                return result;
            }
        }
        if (vacant) { vacant->buffer.reset(); ++stats.bufferEvictions; }
        auto created = device->createBuffer(desc);
        if (!created) {
            if (vacant) {
                std::erase_if(buffers[slot], [](const auto& entry) { return !entry.buffer; });
            }
            return std::unexpected(created.error());
        }
        ++stats.bufferCreates;
        std::shared_ptr<Buffer> result = std::move(*created);
        if (trackInPool) {
            BufferEntry next{result, completion, {}, activeSubmission};
            if (vacant) { *vacant = std::move(next); }
            else { buffers[slot].push_back(std::move(next)); }
        }
        return result;
    }

    Result<virtual_shadow_map_detail::ShadowAtlas> texture(size_t slot, const TextureDesc& desc, CommandBuffer& commands,
        const GPUCompletionPoint& completion, uint32_t pageSize, const Texture* exclude = nullptr)
    {
        if (auto r = ensureRecording(commands, completion); !r) { return std::unexpected(r.error()); }
        const bool trackInPool = completion.valid() && activeSubmission && activeCompletion.sameSubmission(completion);
        TextureEntry* vacant = nullptr;
        if (trackInPool) {
            size_t chosenIndex = SIZE_MAX;
            for (size_t index = 0; index < textures[slot].size(); ++index) {
                auto& entry = textures[slot][index];
                if (entry.submission || entry.resource.texture.get() == exclude) { continue; }
                const auto& existing = entry.resource.texture->desc();
                const bool compatible = existing.width == desc.width && existing.height == desc.height &&
                    existing.format == desc.format && existing.usage == desc.usage;
                if (compatible) {
                    chosenIndex = index;
                    break;
                }
                if (!vacant && isIdleForEviction(entry.completion, entry.submission, entry.resource.texture.use_count())) {
                    vacant = &entry;
                }
            }
            if (chosenIndex != SIZE_MAX) {
                auto& chosen = textures[slot][chosenIndex];
                if (auto r = ensureOrderDependency(commands, chosen.completion, completion); !r) {
                    return std::unexpected(r.error());
                }
                chosen.previousCompletion = chosen.completion;
                chosen.completion = completion;
                chosen.submission = activeSubmission;
                chosen.pageSize = pageSize;
                auto result = chosen.resource;
                ++stats.textureReuses;
                const Texture* keep = result.texture.get();
                std::erase_if(textures[slot], [&](const TextureEntry& entry) {
                    if (entry.resource.texture.get() == keep || entry.resource.texture.get() == exclude) { return false; }
                    if (!isIdleForEviction(entry.completion, entry.submission, entry.resource.texture.use_count())) {
                        return false;
                    }
                    ++stats.textureEvictions;
                    return true;
                });
                return result;
            }
        }
        if (vacant) { vacant->resource = {}; ++stats.textureEvictions; }
        auto created = device->createTexture(desc);
        if (!created) {
            if (vacant) {
                std::erase_if(textures[slot], [](const auto& entry) { return !entry.resource.texture; });
            }
            return std::unexpected(created.error());
        }
        ++stats.textureCreates;
        auto view = device->createTextureView(**created, {.format = desc.format});
        if (!view) {
            if (vacant) {
                std::erase_if(textures[slot], [](const auto& entry) { return !entry.resource.texture; });
            }
            return std::unexpected(view.error());
        }
        ++stats.viewCreates;
        virtual_shadow_map_detail::ShadowAtlas result{std::move(*created), std::move(*view)};
        if (trackInPool) {
            TextureEntry next{result, completion, {}, activeSubmission, pageSize};
            if (vacant) { *vacant = std::move(next); }
            else { textures[slot].push_back(std::move(next)); }
        }
        return result;
    }
};

struct VirtualShadowMaps::State
{
    // Backing owners contain no State/cache links. Results and projection
    // commands may retain these across faces without forming frame chains.
    struct Resources
    {
        // materials, page table, coverage, work, statistics, projections, view, indirect, reuse, owners.
        std::array<std::shared_ptr<Buffer>, 10> buffers;
        std::shared_ptr<Buffer> pointFaces;
        std::shared_ptr<Buffer> projectionJobs;
        std::shared_ptr<Buffer> projectionGrid;
        std::shared_ptr<Buffer> receiverGeometry;
        std::shared_ptr<Buffer> cacheDiagnostics;
        std::shared_ptr<Buffer> coarseRasterQueue;
        std::shared_ptr<Buffer> hybridDepth, rasterHZB, hierarchyHZBQueue;
        std::shared_ptr<Buffer> swVoxelDepth, swVoxelBin1x1, swVoxelBinMulti, swVoxelViewBases;
        std::shared_ptr<Buffer> swVoxelTouchedPages, swVoxelIndirect;
        std::shared_ptr<virtual_shadow_map_detail::ShadowAtlas> staticAtlas;
        std::shared_ptr<Buffer> staticHZB, staticHZBJobs, clusterVisibility;
        std::shared_ptr<Buffer> lodContext, lodGroupStates, lodSelection, lodChanges, lodStatistics, lodInitStaging;
        std::shared_ptr<void> lodPageRequestsOwner;
        Buffer* lodPageRequests = nullptr;
        uint32_t lodPageCount = 0;
        bool lodSelectionReused = false;
        std::shared_ptr<VirtualShadowMapGPUHierarchy> gpuLOD;
        std::shared_ptr<virtual_shadow_map_detail::SharedShadowPoolStorage> physicalPoolStorage;
        std::array<std::shared_ptr<const VirtualShadowMapCasterLayerBindings>, 2> casterLayers;
        std::array<std::shared_ptr<Texture>, 3> textures; // atlas, shadow, debug
        std::array<std::shared_ptr<TextureView>, 3> views;
    };
    std::shared_ptr<Resources> resources = std::make_shared<Resources>();
    std::shared_ptr<ResourcePool> pool;
    ShadowPush push{};
    ViewConstants receiverView{};
    std::array<float, 3> projectionOrigin{};
    bool pointLightFaceSelection = false;
    std::shared_ptr<ResourceRegistry> registry;
    std::shared_ptr<Programs> programs;
    std::vector<ResourceLease> leases;
    std::array<Texture*, 2> outputTextures{};
    bool externalOutput = false;
    std::shared_ptr<Cache> previous;
    std::shared_ptr<Cache> next;
    uint64_t previousWorldSnapshotToken = 0;
    bool projectionPending = true;
    struct BatchWork
    {
        uint32_t hierarchyGroups = 0, buildGroups = 0, compactBatches = 0;
        uint32_t hierarchyHZBBatches = 0;
        uint32_t visibilityBatches = 0, mergeDrawOffset = 0, hybridDrawOffset = 0;
        uint32_t staticGeometry = 0, dynamicGeometry = 0, hzbJobs = UINT32_MAX;
        bool mergeStatic = false;
    } batch;
    struct PendingReset
    {
        bool valid = false, groupedFineRaster = false, staticPageHZB = false, reuse = false;
        uint32_t rectangleCapacity = 0, remapLevelCount = 0, boundsLayers = 0, resetGroups = 0;
        Buffer* previousPages = nullptr;
    } pendingReset;
    std::shared_ptr<StreamVoxelVSMRasterizer> voxelRasterizer;
    bool useVoxelSwRaster = false;
    virtual_shadow_map_detail::StreamVoxelVSMSwPush voxelSwLastPush{};
    std::vector<ResourceLease> voxelSwLeases;
    VirtualShadowMapVoxelCasters voxelCasters;
    VirtualShadowMapStreamCandidateJob streamCandidateJob;
    std::function<Result<>()> finish;
};

} // namespace metallic::render
