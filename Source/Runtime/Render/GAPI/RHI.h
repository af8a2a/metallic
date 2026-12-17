#pragma once

#include "Runtime/Render/GAPI/RHITypes.h"
#include "Runtime/Render/GAPI/ShaderSpecialization.h"
#include "Runtime/Render/GAPI/ShaderTarget.h"
#include "../../../../Shaders/Interop/ClusterAccelerationStructure.h"

#include "RHIHandle.h"

#include <functional>
#include <array>
#include <any>

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <vector>
#include <span>

namespace metallic::render {

struct DeviceMemoryBudget {
    std::vector<MemoryHeapBudget> heaps;
    std::array<MemoryDomainBudget, size_t(MemoryBudgetDomain::Count)> domains{};
    // Simultaneous RHI allocation totals and lifetime highs. Excludes external
    // SDK/driver allocations and VMA block slack; independent domain highs do
    // not establish the simultaneous total.
    uint64_t trackedAllocationBytes = 0, trackedDeviceLocalBytes = 0;
    uint64_t peakTrackedAllocationBytes = 0, peakTrackedDeviceLocalBytes = 0;
    MemoryBudgetPolicy policy;
    uint32_t primaryDeviceLocalHeap = UINT32_MAX;
    bool driverBudget = false;
    uint64_t reservedBytes = 0, deniedAllocations = 0;
    uint64_t availableBytes = 0;
};
namespace detail { struct MemoryBudgetState; }
// A promise for not-yet-created resources. Release before spending it; live
// allocations are already included in heap usage. Safe to outlive the device.
class MemoryBudgetReservation {
public:
    MemoryBudgetReservation() = default;
    ~MemoryBudgetReservation();
    MemoryBudgetReservation(MemoryBudgetReservation&&) noexcept;
    MemoryBudgetReservation& operator=(MemoryBudgetReservation&&) noexcept;
    MemoryBudgetReservation(const MemoryBudgetReservation&) = delete;
    MemoryBudgetReservation& operator=(const MemoryBudgetReservation&) = delete;
    void reset();
    explicit operator bool() const { return bytes_ != 0; }
private:
    std::shared_ptr<detail::MemoryBudgetState> state_;
    uint64_t bytes_ = 0;
    friend class Device;
};

struct DeviceDesc {
    const char* applicationName = "Metallic";
    bool enableValidation = false;
    // Adds synchronization checks and requires validation plus layer settings support.
    bool enableSynchronizationValidation = false;
    bool enableBindlessDescriptorHeap = false;
    // Required for every device, including tests and pipeline-only workloads.
    // createDevice rejects false to prevent cross-feature pipeline-cache reuse.
    bool enableShaderObject = true;
    bool enableMeshShader = false;
    bool enableTaskShader = false;
    bool enableTaskShaderSubgroupBallot = false;
    bool enableGeometryShader = false;
    bool enableSubgroupSizeControl = false;
    bool enableComputeFullSubgroups = false;
    // Soft device-selection preference; pipelines opt in separately.
    uint32_t preferredTaskSubgroupSize = 0;
    bool enableRayTracingAccelerationStructure = false;
    // Ray queries require CLAS; unsupported devices fail creation.
    bool enableRayQuery = false;
    // Optional independent RT-pipeline path; unavailable devices retain compute support.
    bool enableRayTracingPipeline = false;
    // Optional VK_EXT_ray_tracing_invocation_reorder; implies RT-pipeline support.
    bool enableRayTracingInvocationReorder = false;
    bool enableClusterAccelerationStructure = false;
    bool enablePartitionedAccelerationStructure = false;
    ValidationSink validationSink;
    // Optional separate compute queue; legacy callers keep their universal queue.
    bool enableAsyncCompute = false;
    // Optional: unsupported devices keep ordinary command recording.
    bool enableDeviceGeneratedCommands = true;
    MemoryBudgetPolicy memoryBudget;
    bool enableStreamline = false;
    bool enableAftermath = false;
    // Opt-in native binary export/import experiments; independent of .pso caches.
    bool enablePipelineBinary = false;
    // Optional backend-owned configuration value. Copies own independent options;
    // each backend validates the payload type before initialization. Empty uses defaults.
    std::any backendExtensions;
};

struct SwapchainDesc {
    WindowHandle window;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t imageCount = 3;
    uint32_t framesInFlight = 2;
    Format format = Format::BGRA8sRGB;
    bool vsync = true;
    DisplayOutputMode outputMode = DisplayOutputMode::SDR;
    bool allowSdrFallback = true;
    float peakNits = 1000.0f;
};

struct ClusterAccelerationStructureProperties {
    uint64_t clusterStorageAlignment = 0;
    uint64_t bottomLevelStorageAlignment = 0;
    uint64_t scratchAlignment = 0;
    uint64_t triangleBuildInfoSize = 0;
    uint64_t bottomLevelBuildInfoSize = 0;
    uint64_t templateStorageAlignment = 0;
    uint64_t templateBoundsAlignment = 0;
};

struct ClusterAccelerationStructureBuildSizes {
    uint64_t accelerationStructureSize = 0;
    uint64_t updateScratchSize = 0;
    uint64_t buildScratchSize = 0;
};

enum class ClusterAccelerationStructureTriangleOperation : uint8_t {
    Build,
    BuildTemplate,
    InstantiateTemplate,
};

struct ClusterAccelerationStructureTriangleBuildSizesDesc {
    uint32_t maxClusterTriangleCount = 0;
    uint32_t maxClusterVertexCount = 0;
    uint32_t maxClusterUniqueGeometryCount = 1;
    uint32_t maxGeometryIndexValue = 0;
    uint32_t minPositionTruncateBitCount = 0;
    uint32_t maxTotalTriangleCount = 0;
    uint32_t maxTotalVertexCount = 0;
    Format vertexFormat = Format::RGB32Sfloat;
    uint32_t maxAccelerationStructureCount = 1;
    ClusterAccelerationStructureTriangleOperation operation = ClusterAccelerationStructureTriangleOperation::Build;
    // Triangle operations support None, PreferFastTrace, or PreferFastBuild.
    RayTracingAccelerationStructureBuildFlags flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace;
};

enum class ClusterAccelerationStructureIndexFormat : uint8_t {
    Uint8,
    Uint16,
    Uint32,
};

struct ClusterAccelerationStructureTriangleBuildInfo {
    uint32_t clusterId = 0;
    uint32_t triangleCount = 0;
    uint32_t vertexCount = 0;
    uint32_t positionTruncateBitCount = 0;
    uint32_t geometryIndex = 0;
    ClusterAccelerationStructureIndexFormat indexFormat =
        ClusterAccelerationStructureIndexFormat::Uint8;
    uint16_t indexBufferStride = 1;
    uint16_t vertexBufferStride = 0;
    BufferSlice indexBuffer;
    BufferSlice vertexBuffer;
    BufferSlice destinationBuffer;
    bool opaque = true;
};

struct ClusterAccelerationStructureTriangleBuildDesc {
    std::span<const ClusterAccelerationStructureTriangleBuildInfo> clusters;
    uint32_t maxClusterTriangleCount = 0;
    uint32_t maxClusterVertexCount = 0;
    uint32_t maxClusterUniqueGeometryCount = 1;
    uint32_t maxGeometryIndexValue = 0;
    uint32_t minPositionTruncateBitCount = 0;
    Format vertexFormat = Format::RGB32Sfloat;
    BufferSlice scratchBuffer;
    BufferSlice buildInfoBuffer;
    BufferSlice destinationAddressBuffer;
    // Optional GPU output: one uint32_t actual encoded size per cluster.
    BufferSlice destinationSizeBuffer;
};

enum class ClusterAccelerationStructureDestinationMode : uint8_t {
    Implicit,
    Explicit,
};

// GPU producers guarantee count <= limits.maxAccelerationStructureCount,
// per-record/aggregate counts within limits, and valid aligned geometry
// addresses inside geometryBuffers. All referenced inputs remain alive until
// command completion. A zero GPU count is valid empty work.
// limits.operation selects the matching shared record and size-query operation;
// template records use 72 bytes, instantiation records use 32 bytes. Producers
// supply the corresponding buildInfoStride. Template indices are copied into
// the template; their source buffers need only survive the template build.
// Optional bounds must use templateBoundsAlignment and contain every future
// instantiation. Instantiated cluster IDs and geometry indices include their
// template values plus the record offsets and must remain in the native limits.
struct ClusterAccelerationStructureTriangleIndirectBuildDesc {
    ClusterAccelerationStructureTriangleBuildSizesDesc limits;
    BufferSlice buildInfoBuffer;
    uint64_t buildInfoStride = sizeof(ClusterAccelerationStructureTriangleIndirectBuildInfo);
    // Optional uint32 count; an absent slice builds the configured maximum.
    BufferSlice buildInfoCountBuffer;
    BufferSlice destinationStorageBuffer;
    BufferSlice destinationAddressBuffer;
    uint64_t destinationAddressStride = sizeof(uint64_t);
    BufferSlice destinationSizeBuffer;
    uint64_t destinationSizeStride = sizeof(uint32_t);
    BufferSlice scratchBuffer;
    std::span<const BufferSlice> geometryBuffers;
    // Required for InstantiateTemplate; retains every referenced template.
    // Dynamic vertex buffers belong in geometryBuffers. A zero vertex address
    // is allowed only when the template was built with stored vertex data.
    BufferSlice templateStorageBuffer;
};

enum class ClusterAccelerationStructureObjectType : uint8_t {
    TriangleCluster,
    BottomLevel,
};

// The source slice size is the encoded object size; destination must cover it.
struct ClusterAccelerationStructureMoveInfo {
    BufferSlice sourceBuffer;
    BufferSlice destinationBuffer;
};

// Non-overlapping copies, with driver relocation of the objects' contents.
struct ClusterAccelerationStructureMoveDesc {
    std::span<const ClusterAccelerationStructureMoveInfo> objects;
    BufferSlice sourceAddressBuffer;
    BufferSlice destinationAddressBuffer;
    BufferSlice scratchBuffer;
    ClusterAccelerationStructureObjectType objectType = ClusterAccelerationStructureObjectType::TriangleCluster;
};

// GPU-produced, non-overlapping moves. The producer guarantees that every
// address has the object type's alignment and every encoded object fits the
// retained storage slices. Source objects remain valid after the copy.
struct ClusterAccelerationStructureIndirectMoveDesc {
    uint32_t maxObjectCount = 0;
    uint64_t maxMovedBytes = 0;
    BufferSlice sourceAddressBuffer;
    BufferSlice destinationAddressBuffer;
    BufferSlice objectCountBuffer;
    BufferSlice scratchBuffer;
    BufferSlice sourceStorageBuffer;
    BufferSlice destinationStorageBuffer;
    ClusterAccelerationStructureObjectType objectType = ClusterAccelerationStructureObjectType::TriangleCluster;
    // The retained storage windows may overlap, but the GPU producer guarantees
    // every destination object is disjoint from every source and destination
    // object in this command. Vulkan noMoveOverlap remains true.
    bool allowAliasedStorage = false;
};

struct RayTracingAccelerationStructureBuildInputs {
    RayTracingAccelerationStructureType type =
        RayTracingAccelerationStructureType::TopLevel;
    RayTracingAccelerationStructureBuildFlags flags =
        RayTracingAccelerationStructureBuildFlags::PreferFastTrace;
    uint32_t instanceCount = 0;
    RayTracingBottomLevelGeometryKind bottomLevelGeometryKind =
        RayTracingBottomLevelGeometryKind::Aabbs;
    uint32_t primitiveCount = 0;
    bool lssChainedEndCaps = false;
    // Standard triangle BLAS size-query inputs (bottomLevelGeometryKind == Triangles):
    Format triangleVertexFormat = Format::RGB32Sfloat;
    uint32_t triangleMaxVertex = 0;
    RayTracingTriangleIndexType triangleIndexType = RayTracingTriangleIndexType::None;
    bool triangleHasTransform = false;
};

struct RayTracingAccelerationStructureBuildSizes {
    uint64_t accelerationStructureSize = 0;
    uint64_t buildScratchSize = 0;
    uint64_t updateScratchSize = 0;
};

struct RayTracingInstanceDesc {
    float transform[3][4] = {
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f},
    };
    // Storage slice of a BLAS assembled by buildClusterAccelerationStructureBottomLevels.
    BufferSlice clusterBottomLevel;
    uint32_t customIndex = 0;
    uint32_t shaderBindingTableRecordOffset = 0;
    uint8_t mask = 0xff;
    RayTracingInstanceFlags flags = RayTracingInstanceFlags::TriangleFacingCullDisable;
};

// GPU-writable instance record consumed by top-level acceleration-structure
// builds. The packed fields use 24 low bits for the index/record offset and
// 8 high bits for the mask/flags respectively.
struct RayTracingGPUInstance {
    float transform[3][4] = {
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f},
    };
    uint32_t customIndexAndMask = 0;
    uint32_t shaderBindingTableRecordOffsetAndFlags = 0;
    uint64_t accelerationStructureReference = 0;
};

static_assert(sizeof(RayTracingGPUInstance) == 64);

// Build commands retain all supplied slice allocations through submission completion.
// Scratch alignment is applied within the supplied slice, consuming its leading padding.
struct RayTracingAccelerationStructureBuildDesc {
    class RayTracingAccelerationStructure* destination = nullptr;
    class RayTracingAccelerationStructure* source = nullptr;
    RayTracingAccelerationStructureBuildMode mode =
        RayTracingAccelerationStructureBuildMode::Build;
    BufferSlice instanceBuffer;
    uint32_t instanceCount = 0;
    RayTracingBottomLevelGeometryKind bottomLevelGeometryKind =
        RayTracingBottomLevelGeometryKind::Aabbs;
    uint32_t primitiveCount = 0;
    BufferSlice aabbBuffer;
    uint32_t aabbStride = 24;
    BufferSlice lssVertexBuffer;
    uint32_t lssVertexStride = 16;
    uint32_t lssRadiusOffset = 12;
    bool lssChainedEndCaps = false;
    bool geometryOpaque = true;
    BufferSlice scratchBuffer;
    // RenderGraph declares the AS write and synchronizes subsequent consumers.
    // Standalone builds retain the legacy post-build dependency by default.
    bool graphManagedSynchronization = false;
    // Standard triangle BLAS build inputs (bottomLevelGeometryKind == Triangles):
    BufferSlice triangleVertexBuffer;
    uint32_t triangleVertexStride = 12;
    uint32_t triangleMaxVertex = 0;
    Format triangleVertexFormat = Format::RGB32Sfloat;
    BufferSlice triangleIndexBuffer;
    RayTracingTriangleIndexType triangleIndexType = RayTracingTriangleIndexType::None;
    BufferSlice triangleTransformBuffer;
    uint32_t triangleFirstVertex = 0;
};

struct ClusterAccelerationStructureBottomLevelBuildSizesDesc {
    RayTracingAccelerationStructureBuildFlags flags =
        RayTracingAccelerationStructureBuildFlags::PreferFastTrace;
    uint32_t maxClusterCountPerAccelerationStructure = 0;
    uint32_t maxTotalClusterCount = 0;
    uint32_t maxAccelerationStructureCount = 1;
};

// GPU-writable input record for one cluster-based bottom-level acceleration
// structure. clusterReferencesAddress points to an array of CLAS addresses.
struct ClusterAccelerationStructureBottomLevelBuildInfo {
    uint32_t clusterReferencesCount = 0;
    uint32_t clusterReferencesStride = sizeof(uint64_t);
    uint64_t clusterReferencesAddress = 0;
};

static_assert(sizeof(ClusterAccelerationStructureBottomLevelBuildInfo) == 16);

struct ClusterAccelerationStructureBottomLevelBuildDesc {
    RayTracingAccelerationStructureBuildFlags flags =
        RayTracingAccelerationStructureBuildFlags::PreferFastTrace;
    ClusterAccelerationStructureDestinationMode destinationMode =
        ClusterAccelerationStructureDestinationMode::Implicit;
    uint32_t maxClusterCountPerAccelerationStructure = 0;
    uint32_t maxTotalClusterCount = 0;
    uint32_t maxAccelerationStructureCount = 1;
    BufferSlice buildInfoBuffer;
    uint64_t buildInfoStride = sizeof(ClusterAccelerationStructureBottomLevelBuildInfo);
    BufferSlice buildInfoCountBuffer;
    BufferSlice destinationStorageBuffer;
    BufferSlice destinationAddressBuffer;
    uint64_t destinationAddressStride = sizeof(uint64_t);
    BufferSlice destinationSizeBuffer;
    uint64_t destinationSizeStride = sizeof(uint32_t);
    BufferSlice scratchBuffer;
};

struct PartitionedAccelerationStructureBuildInputs {
    RayTracingAccelerationStructureBuildFlags flags =
        RayTracingAccelerationStructureBuildFlags::PreferFastTrace;
    uint32_t instanceCount = 0;
    uint32_t partitionCount = 1;
    uint32_t maxInstancePerPartitionCount = 0;
    uint32_t maxInstanceInGlobalPartitionCount = 0;
    uint32_t maxOperationCount = 1;
    bool allowInstanceUpdate = false;
    bool allowPartitionTranslation = false;
};

struct PartitionedAccelerationStructureBuildSizes {
    uint64_t accelerationStructureSize = 0;
    uint64_t updateScratchSize = 0;
    uint64_t buildScratchSize = 0;
    uint64_t operationInfoSize = 0;
    uint64_t operationCountSize = 0;
    uint64_t instanceWriteInfoSize = 0;
    uint64_t instanceUpdateInfoSize = 0;
    uint64_t partitionWriteInfoSize = 0;
};

struct PartitionedAccelerationStructureDesc {
    // Selects the Partitioned TopLevel backend at creation. Keep its capacity
    // and operation-storage requirements separate from the Standard descriptor.
    PartitionedAccelerationStructureBuildInputs inputs;
    PartitionedAccelerationStructureBuildSizes sizes;
};

struct PartitionedAccelerationStructureInstanceDesc {
    float transform[3][4] = {
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f},
    };
    // Storage slice of a BLAS assembled by buildClusterAccelerationStructureBottomLevels.
    BufferSlice clusterBottomLevel;
    uint32_t instanceIndex = 0;
    uint32_t partitionIndex = 0;
    uint32_t customIndex = 0;
    uint32_t shaderBindingTableRecordOffset = 0;
    uint8_t mask = 0xff;
    RayTracingInstanceFlags flags = RayTracingInstanceFlags::TriangleFacingCullDisable;
};

struct PartitionedAccelerationStructureBuildDesc {
    class RayTracingAccelerationStructure* destination = nullptr;
    BufferSlice instanceBuffer;
    uint32_t instanceCount = 0;
    BufferSlice scratchBuffer;
    bool graphManagedSynchronization = false;
};

struct RenderingAttachmentDesc {
    class TextureView* view = nullptr;
    TextureLayout layout = TextureLayout::ColorAttachment;
    LoadOp loadOp = LoadOp::Load;
    StoreOp storeOp = StoreOp::Store;
    ColorValue clearColor;
    float clearDepth = 0.0f;
    uint32_t clearStencil = 0;
};

struct RenderingDesc {
    Rect renderArea;
    std::span<const RenderingAttachmentDesc> colorAttachments;
    const RenderingAttachmentDesc* depthStencilAttachment = nullptr;
    uint32_t layerCount = 1;
};

struct SemaphoreSubmitDesc {
    class Semaphore* semaphore = nullptr;
    uint64_t value = 0;
    PipelineStageBits stages = PipelineStageBits::AllCommands;
};

struct SwapchainSemaphoreSubmitDesc {
    class SwapchainSemaphore* semaphore = nullptr;
    PipelineStageBits stages = PipelineStageBits::AllCommands;
};

struct QueueSubmitDesc {
    std::span<const SemaphoreSubmitDesc> waitSemaphores;
    std::span<const SwapchainSemaphoreSubmitDesc> waitSwapchainSemaphores;
    std::span<class CommandBuffer* const> commandBuffers;
    std::span<const SemaphoreSubmitDesc> signalSemaphores;
    std::span<const SwapchainSemaphoreSubmitDesc> signalSwapchainSemaphores;
    class Fence* signalFence = nullptr;
};

// SPIR-V is supplied in words and copied during creation. The input may then be released.
struct ShaderModuleDesc {
    std::span<const uint32_t> spirv;
    const char* debugName = nullptr;
};

// Stages borrow their module only for creation; executables own backend state.
struct ShaderStageDesc {
    class ShaderModule* module = nullptr;
    const char* entryPoint = "main";
    // Borrowed synchronously during creation; caches/recipes own canonical copies.
    std::span<const ShaderSpecializationConstant> specializationConstants;
};

struct GraphicsPipelineDesc {
    ShaderStageDesc vertexShader;
    ShaderStageDesc taskShader;
    ShaderStageDesc meshShader;
    ShaderStageDesc fragmentShader;
    uint32_t taskRequiredSubgroupSize = 0;
    // Full-subgroup mode is accepted only with a fixed required subgroup size.
    bool taskRequireFullSubgroups = false;
    static constexpr uint32_t kMaxColorAttachments = kMaxGraphicsColorAttachments;
    // Only the first colorAttachmentCount entries participate in creation and hashing.
    std::array<Format, kMaxColorAttachments> colorFormats{};
    uint32_t colorAttachmentCount = 0;
    Format depthStencilFormat = Format::Unknown;
    PrimitiveTopology topology = PrimitiveTopology::TriangleList;
    RasterizationState rasterization;
    DepthStencilState depthStencil;
    ColorBlendState colorBlend;
    bool usesBindlessHeap = false;
    class PipelineCache* pipelineCache = nullptr;
    // Required for membership in a DGC indirect execution set.
    bool indirectBindable = false;
    // Experimental driver creation policy; part of the PSO identity.
    bool disableOptimization = false;
    // Fail with Error::PipelineCompileRequired instead of invoking driver compilation on cache miss.
    bool failOnCompileRequired = false;
};

struct ComputePipelineDesc {
    ShaderStageDesc computeShader;
    bool usesBindlessHeap = false;
    uint32_t bindlessUserPushDataSize = 0;
    class PipelineCache* pipelineCache = nullptr;
    // Required for membership in a DGC indirect execution set.
    bool indirectBindable = false;
    bool disableOptimization = false;
    // Fail with Error::PipelineCompileRequired instead of invoking driver compilation on cache miss.
    bool failOnCompileRequired = false;
    ComputePipelineBackend backend = ComputePipelineBackend::Pipeline;
    // Shader-object and pipeline-binary paths never fill a VkPipelineCache.
    // This directory opts into their separate native binary persistence.
    const char* nativeBinaryCacheDirectory = nullptr;
};

// Fixed triangle path: groups 0/1/2 are ray generation / miss / triangle hit.
// TraceRay uses hit offset 0, hit stride 0 and miss index 0. All four stages
// are required; only rayGenerationShader supports specialization constants.
// The pipeline owns its immutable shader binding table.
struct RayTracingPipelineDesc {
    ShaderStageDesc rayGenerationShader;
    ShaderStageDesc missShader;
    ShaderStageDesc closestHitShader;
    ShaderStageDesc anyHitShader;
    bool usesBindlessHeap = false;
    uint32_t bindlessUserPushDataSize = 0;
    class PipelineCache* pipelineCache = nullptr;
    uint32_t maxRecursionDepth = 1;
    bool clusterAccelerationStructure = true;
    // Shader uses SPV_EXT_shader_invocation_reorder; requires the enabled device feature.
    bool enableInvocationReorder = false;
    bool disableOptimization = false;
};

struct GraphicsShaderObjectProgramDesc {
    ShaderStageDesc vertexShader;
    ShaderStageDesc fragmentShader;
    bool usesBindlessHeap = false;
    uint32_t bindlessUserPushDataSize = 0;
    // Required for membership in a DGC indirect execution set.
    bool indirectBindable = false;
    // Optional backend binary persistence. Registry supplies its default
    // directory; direct RHI callers opt in explicitly. Borrowed for creation.
    const char* binaryCacheDirectory = nullptr;
};

struct TextureCopyDesc {
    class Texture* source = nullptr;
    class Texture* destination = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t sourceMipLevel = 0;
    uint32_t sourceBaseLayer = 0;
    uint32_t destinationMipLevel = 0;
    uint32_t destinationBaseLayer = 0;
    uint32_t layerCount = 1;
};

// Slice sizes are the compressed input size and exact decoded output size.
struct BufferDecompressionDesc {
    BufferSlice source;
    BufferSlice destination;
};

namespace detail {
struct DeviceImpl;
struct QueueImpl;
struct SwapchainImpl;
struct CommandPoolImpl;
struct CommandBufferImpl;
struct CommandSubmissionState;
struct FenceImpl;
struct TimestampQueryPoolImpl;
struct RayTracingAccelerationStructureCompactionQueryPoolImpl;
struct SemaphoreImpl;
struct SwapchainSemaphoreImpl;
struct BufferImpl;
struct BufferAddressCommandAccess;
struct BufferViewImpl;
struct RayTracingAccelerationStructureImpl;
struct TextureImpl;
struct TextureViewImpl;
struct ShaderModuleImpl;
struct PipelineCacheImpl;
struct GraphicsPipelineImpl;
struct ComputePipelineImpl;
struct RayTracingPipelineImpl;
struct GraphicsShaderObjectProgramImpl;
struct BindlessHeapImpl;
struct VulkanNativeAccess;
} // namespace detail

class Queue {
    METALLIC_RHI_HANDLE(Queue, unique_ptr,
        friend class Device;
        friend class Swapchain;
        friend class CommandPool;
        friend class CommandBuffer;
        friend struct detail::DeviceImpl;
        friend struct detail::VulkanNativeAccess;
    )

    Result<> submit(const QueueSubmitDesc& desc);
    // For owners that seal recordings and attach GPU completion tracking.
    Result<> submitTracked(const QueueSubmitDesc& desc);
    Result<> waitIdle();
    QueueType type() const;
    bool sameQueue(const Queue& other) const;
    bool sameQueueFamily(const Queue& other) const;
    uint32_t queueFamilyIdentity() const;
    uint32_t timestampValidBits() const;
    // Optional and non-blocking: Unsupported leaves ordinary timestamp timing usable.
    [[nodiscard]] Result<GPUClockCalibration> calibrateTimestamps() const;

private:
    Result<> submitImpl(const QueueSubmitDesc& desc, bool tracked);
};

class Fence {
    METALLIC_RHI_HANDLE(Fence, unique_ptr,
        friend class Device;
        friend class Queue;
        friend struct detail::DeviceImpl;
    )

    Result<> wait(uint64_t timeoutNanoseconds = UINT64_MAX);
    Result<> reset();
    bool isSignaled() const;
};

class Semaphore {
    METALLIC_RHI_HANDLE(Semaphore, unique_ptr,
        friend class Device;
        friend class Queue;
        friend class Swapchain;
        friend struct detail::DeviceImpl;
        friend struct detail::VulkanNativeAccess;
    )

    Result<> wait(uint64_t value, uint64_t timeoutNanoseconds = UINT64_MAX);
    // Host-to-GPU timeline synchronization; also used to gate in-flight lifetime tests.
    Result<> signal(uint64_t value);
    uint64_t currentValue() const;
};

class SwapchainSemaphore {
    METALLIC_RHI_HANDLE(SwapchainSemaphore, unique_ptr,
        friend class Device;
        friend class Queue;
        friend class Swapchain;
        friend struct detail::DeviceImpl;
        friend struct detail::VulkanNativeAccess;
    )

};

// Value-only allocation diagnostics: taking a snapshot does not retain GPU memory.
struct BufferTextureRegion {
    class Texture* texture = nullptr;
    BufferSlice buffer;
    uint32_t bufferRowPitch = 0;
    uint32_t bufferSlicePitch = 0;
    int32_t textureOffsetX = 0;
    int32_t textureOffsetY = 0;
    int32_t textureOffsetZ = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t mipLevel = 0;
    uint32_t baseLayer = 0;
    uint32_t layerCount = 1;
};

class Buffer {
    METALLIC_RHI_HANDLE(Buffer, shared_ptr,
        friend class Device;
        friend class CommandBuffer;
        friend class BufferView;
        friend class BindlessHeap;
        friend struct detail::DeviceImpl;
        friend struct detail::BufferAddressCommandAccess;
        friend struct detail::VulkanNativeAccess;
    )

    const BufferDesc& desc() const;
    ResourceMemoryInfo memoryInfo() const;
    uint64_t deviceAddress() const;
    // Zero for ordinary buffers. Committed bytes are accepted binds; commands
    // must call commitSparseBuffer even when reusing the current committed range.
    uint64_t sparseCommittedBytes() const;
    uint64_t sparseBlockAlignment() const;
    [[nodiscard]] Result<BufferSlice> slice(BufferRange range = {}) const;
    // Retains this allocation, not the movable public wrapper. Device must outlive it.
    std::shared_ptr<void> retainAllocation() const;
    const void* deviceIdentity() const;
    // Independent host writes must not share a non-coherent flush atom.
    uint64_t hostWriteAlignment() const;
    void* map();
    void unmap();
    void flush(BufferRange range = {});
    void invalidate(BufferRange range = {});
};

class BufferView {
    METALLIC_RHI_HANDLE(BufferView, unique_ptr,
        friend class Device;
        friend class BindlessHeap;
        friend struct detail::DeviceImpl;
        friend struct detail::VulkanNativeAccess;
    )

    const BufferViewDesc& desc() const;
    BufferSlice slice() const;
};

class TimestampQueryPool {
    METALLIC_RHI_HANDLE(TimestampQueryPool, unique_ptr,
        friend class Device;
        friend class CommandBuffer;
    )

    const TimestampQueryPoolDesc& desc() const;
    // All submitted work using this range must be complete. Externally synchronize
    // host resets and result reads for the same range.
    Result<> reset(uint32_t firstQuery, uint32_t queryCount);
    Result<> readResults(
        uint32_t firstQuery,
        std::span<TimestampQueryResult> outResults) const;
    double durationMilliseconds(uint64_t beginTimestamp, uint64_t endTimestamp) const;
};

class RayTracingAccelerationStructureCompactionQueryPool {
    METALLIC_RHI_HANDLE(RayTracingAccelerationStructureCompactionQueryPool, unique_ptr,
        friend class Device;
        friend class CommandBuffer;
    )

    const RayTracingAccelerationStructureCompactionQueryPoolDesc& desc() const;
    Result<> readResults(
        uint32_t firstQuery,
        std::span<uint64_t> outCompactedSizes) const;
};

class RayTracingAccelerationStructure {
    METALLIC_RHI_HANDLE(RayTracingAccelerationStructure, shared_ptr,
        friend class Device;
        friend class CommandBuffer;
        friend class BindlessHeap;
        friend struct detail::DeviceImpl;
        friend struct detail::VulkanNativeAccess;
    )

    const RayTracingAccelerationStructureDesc& desc() const;
    ResourceMemoryInfo memoryInfo() const;
    bool valid() const;
    uint64_t deviceAddress() const;
    std::shared_ptr<void> retainAllocation() const;
    const void* deviceIdentity() const;
};

class Texture {
    METALLIC_RHI_HANDLE(Texture, shared_ptr,
        friend class Device;
        friend class Swapchain;
        friend class CommandBuffer;
        friend class TextureView;
        friend class BindlessHeap;
        friend struct detail::DeviceImpl;
        friend struct detail::SwapchainImpl;
        friend struct detail::VulkanNativeAccess;
    )

    const TextureDesc& desc() const;
    uint64_t allocationSize() const;
    ResourceMemoryInfo memoryInfo() const;
    // Owns the image allocation; borrowed swapchain images return empty.
    std::shared_ptr<void> retainAllocation() const;
    const void* deviceIdentity() const;
};

class TextureView {
    METALLIC_RHI_HANDLE(TextureView, shared_ptr,
        friend class Device;
        friend class CommandBuffer;
        friend class BindlessHeap;
        friend struct detail::DeviceImpl;
        friend struct detail::VulkanNativeAccess;
    )

    const TextureViewDesc& desc() const;
    // Semantic shader views are cheap. Materialize only for attachments/interop.
    // Owns the image allocation, not this view. Borrowed swapchain images return empty.
    std::shared_ptr<void> retainTexture() const;
    const void* deviceIdentity() const;
};

class ShaderModule {
    METALLIC_RHI_HANDLE(ShaderModule, unique_ptr,
        friend class Device;
        friend struct detail::DeviceImpl;
        friend struct detail::VulkanNativeAccess;
    )

    // Length-prefixed device SPIR-V identity used by pipeline caches.
    uint64_t contentHash() const;
    // Raw input SPIR-V FNV-1a, before backend rewriting, for diagnostic file matching.
    uint64_t inputSpirvHash() const;
};

class PipelineCache {
    METALLIC_RHI_HANDLE(PipelineCache, unique_ptr,
        friend class Device;
        friend struct detail::DeviceImpl;
        friend struct detail::VulkanNativeAccess;
    )

    PipelineCacheStats stats() const;
    // Persists pending cache changes. This is a no-op when no new PSO hash was
    // recorded since loading or the previous save.
    Result<> save();
    // Merge native cache data and known PSO identities; destination creation
    // counters remain unchanged. Quiesce creation/save/merge on participating
    // caches for this call; all sources must be distinct from this cache and
    // belong to the same device. Empty input is a no-op.
    Result<> merge(std::span<PipelineCache* const> sources);
};

// Immutable snapshot of already-created executable code. Copies keep native
// objects alive across reload/retirement; no lookup or PSO creation at bind time.
class PreparedExecution {
public:
    bool valid() const { return compute_ || graphics_ || shaders_ || rayTracing_; }
    ExecutionKind kind() const { return rayTracing_ ? ExecutionKind::RayTracing : compute_ ? ExecutionKind::Compute : ExecutionKind::Raster; }
    const void* deviceIdentity() const;
private:
    std::shared_ptr<detail::ComputePipelineImpl> compute_;
    std::shared_ptr<detail::GraphicsPipelineImpl> graphics_;
    std::shared_ptr<detail::GraphicsShaderObjectProgramImpl> shaders_;
    std::shared_ptr<detail::RayTracingPipelineImpl> rayTracing_;
    RasterExecutionState raster_;
    friend class ComputePipeline;
    friend class RayTracingPipeline;
    friend class GraphicsPipeline;
    friend class GraphicsShaderObjectProgram;
    friend class CommandBuffer;
};

class GraphicsPipeline {
    METALLIC_RHI_HANDLE(GraphicsPipeline, shared_ptr,
        friend class Device;
        friend class ShaderRegistry;
        friend class CommandBuffer;
        friend struct detail::DeviceImpl;
        friend struct detail::VulkanNativeAccess;
    )

    // pipelineCacheHit reports the original native creation's exact PSO
    // hash-table hit, including when this wrapper reuses that native object.
    // The backend may still perform implementation-defined validation when creating the PSO.
    uint64_t psoHash() const;
    bool pipelineCacheHit() const;
    PipelineCreationStats creationStats() const;

    PreparedExecution execution() const;

private:
    explicit GraphicsPipeline(std::shared_ptr<detail::GraphicsPipelineImpl> impl);
    std::optional<PipelineCreationStats> acquisitionStats_;
};

class ComputePipeline {
    METALLIC_RHI_HANDLE(ComputePipeline, shared_ptr,
        friend class Device;
        friend class ShaderRegistry;
        friend class CommandBuffer;
        friend struct detail::DeviceImpl;
        friend struct detail::VulkanNativeAccess;
    )

    // pipelineCacheHit reports the original native creation's exact PSO
    // hash-table hit, including when this wrapper reuses that native object.
    // The backend may still perform implementation-defined validation when creating the PSO.
    uint64_t psoHash() const;
    bool pipelineCacheHit() const;
    PipelineCreationStats creationStats() const;

    PreparedExecution execution() const;

private:
    explicit ComputePipeline(std::shared_ptr<detail::ComputePipelineImpl> impl);
    std::optional<PipelineCreationStats> acquisitionStats_;
};

class RayTracingPipeline {
    METALLIC_RHI_HANDLE(RayTracingPipeline, shared_ptr,
        friend class Device;
        friend class ShaderRegistry;
        friend class CommandBuffer;
        friend struct detail::DeviceImpl;
    )

    uint64_t psoHash() const;
    bool pipelineCacheHit() const;
    PipelineCreationStats creationStats() const;
    PreparedExecution execution() const;

private:
    explicit RayTracingPipeline(std::shared_ptr<detail::RayTracingPipelineImpl> impl);
    std::optional<PipelineCreationStats> acquisitionStats_;
};

class GraphicsShaderObjectProgram {
    METALLIC_RHI_HANDLE(GraphicsShaderObjectProgram, shared_ptr,
        friend class Device;
        friend class CommandBuffer;
        friend struct detail::DeviceImpl;
        friend struct detail::VulkanNativeAccess;
    )

    ShaderObjectCacheStats cacheStats() const;
    const char* binaryCacheFilePath() const;
    PreparedExecution execution(const RasterExecutionState& state = {}) const;
};

// A live heap supports concurrent allocate/release and writes to distinct slots.
// Callers serialize writes/release of the same slot, release each handle once,
// and wait for GPU users before overwriting or recycling their descriptors.
// Heap moves/destruction require exclusive access; Device and input resources
// must remain alive and unchanged during calls. Internal locks protect CPU state
// and descriptor flushes, not GPU execution or resource lifetime.
class BindlessHeap {
    METALLIC_RHI_HANDLE(BindlessHeap, unique_ptr,
        friend class Device;
        friend class CommandBuffer;
        friend struct detail::DeviceImpl;
    )

    const BindlessHeapDesc& desc() const;

    [[nodiscard]] Result<BindlessHandle> allocate(BindlessHandleKind kind);
    void release(BindlessHandle handle);
    Result<> writeSampler(BindlessHandle handle, const SamplerDesc& sampler);
    Result<> writeSampledImage(BindlessHandle handle, TextureView& view, TextureLayout layout = TextureLayout::ShaderRead);
    Result<> writeStorageImage(BindlessHandle handle, TextureView& view);
    Result<> writeBufferView(BindlessHandle handle, BufferView& view);
    Result<> writeConstantBuffer(BindlessHandle handle, Buffer& buffer);
    // Writes the complete backing allocation, even when only a slice owner remains.
    Result<> writeStorageBuffer(BindlessHandle handle, const BufferSlice& buffer);
    Result<> writeAccelerationStructure(
        BindlessHandle handle,
        RayTracingAccelerationStructure& accelerationStructure);

private:
    struct BindlessSamplerWrite {
        BindlessHandle handle;
        SamplerDesc sampler;
    };

    struct BindlessImageWrite {
        BindlessHandle handle;
        TextureView* view = nullptr;
        TextureLayout layout = TextureLayout::ShaderRead;
    };
    Result<> writeSamplers(std::span<const BindlessSamplerWrite> writes);
    Result<> writeImages(std::span<const BindlessImageWrite> writes);
};

class SubmissionTransaction;
class CommandSubmissionContext;

// Exclusive queue-family ownership transfer barriers. Source and destination
// queues must belong to distinct queue families on the same device, and the
// resource must have exclusive queue sharing mode.
// Release barriers record on sourceQueue with an empty after scope; acquire
// barriers record on destinationQueue with an empty before scope.
struct TextureQueueOwnershipBarrierDesc {
    Texture* texture = nullptr;
    TextureLayout oldLayout = TextureLayout::Undefined;
    TextureLayout newLayout = TextureLayout::Undefined;
    Queue* sourceQueue = nullptr;
    Queue* destinationQueue = nullptr;
    SyncScope before;
    SyncScope after;
    TextureSubresourceRange range;
};

struct BufferQueueOwnershipBarrierDesc {
    BufferSlice buffer;
    Queue* sourceQueue = nullptr;
    Queue* destinationQueue = nullptr;
    SyncScope before;
    SyncScope after;
};

struct QueueOwnershipBarrierDesc {
    std::span<const TextureQueueOwnershipBarrierDesc> textures;
    std::span<const BufferQueueOwnershipBarrierDesc> buffers;
};


class CommandBuffer {
    METALLIC_RHI_HANDLE(CommandBuffer, unique_ptr,
        friend class CommandPool;
        friend class Queue;
        friend struct detail::CommandPoolImpl;
        friend struct detail::VulkanNativeAccess;
    )

    Result<> begin(std::shared_ptr<CommandSubmissionContext> context = {});
    const std::shared_ptr<CommandSubmissionContext>& submissionContext() const { return submissionContext_; }
    const std::shared_ptr<detail::CommandSubmissionState>& submissionState() const { return submission_; }
    bool recording() const { return recording_; }
    QueueAccessBits queueCapabilities() const;
    const void* deviceIdentity() const;
    // Queue::submit merges these waits and the command buffer retains their
    // timeline lifetimes until its next recording. Call while recording.
    Result<> addDependency(std::span<const SemaphoreSubmitDesc> waits, std::shared_ptr<const void> lifetime = {});
    // Inspect after the recording owner has joined; begin() invalidates this view.
    std::span<const SemaphoreSubmitDesc> dependencyWaits() const { return dependencyWaits_; }
    Result<> addSubmissionTransaction(std::shared_ptr<SubmissionTransaction> transaction);
    // Local while recording. Queue acceptance transfers ownership to the
    // submission context; standalone callers retain until command reset.
    Result<> retainResource(std::shared_ptr<void> resource);
    Result<> end();
    void beginDebugLabel(const DebugLabelDesc& desc);
    void endDebugLabel();
    // Reset on a graphics/compute queue, including pools written by another queue.
    // The caller must order that queue after the reset before writing timestamps.
    Result<> resetTimestampQueries(
        TimestampQueryPool& queryPool,
        uint32_t firstQuery,
        uint32_t queryCount);
    Result<> writeTimestamp(
        TimestampQueryPool& queryPool,
        uint32_t queryIndex,
        PipelineStageBits stage);
    Result<> resetRayTracingAccelerationStructureCompactionQueries(
        RayTracingAccelerationStructureCompactionQueryPool& queryPool,
        uint32_t firstQuery,
        uint32_t queryCount);
    Result<> writeRayTracingAccelerationStructureCompactedSize(
        RayTracingAccelerationStructureCompactionQueryPool& queryPool,
        uint32_t queryIndex,
        RayTracingAccelerationStructure& accelerationStructure);
    // One dependency boundary; compatible resource barriers are coalesced.
    [[nodiscard]] Result<> synchronize(const BarrierDesc& desc);
    // Exclusive queue-family ownership release or acquire boundary; never coalesced.
    [[nodiscard]] Result<> synchronizeQueueOwnership(const QueueOwnershipBarrierDesc& desc);
    SynchronizationStats synchronizationStats() const;
    void hostWriteBarrier();
    [[nodiscard]] Result<> copyBuffer(const BufferSlice& source, const BufferSlice& destination);
    Result<> decompressBuffers(std::span<const BufferDecompressionDesc> regions);
    Result<> validateDecompressionBuffers(std::span<const BufferDecompressionDesc> regions) const;
    [[nodiscard]] Result<> copyTexture(const TextureCopyDesc& desc);
    [[nodiscard]] Result<> copyTextureToBuffer(const BufferTextureRegion& desc);
    [[nodiscard]] Result<> copyBufferToTexture(const BufferTextureRegion& desc);
    // Copy multiple regions (e.g., all mip levels of one image) in a single
    // command. Every region must target the same Texture on this device.
    [[nodiscard]] Result<> copyBufferToTextureRegions(std::span<const BufferTextureRegion> regions);
    [[nodiscard]] Result<> clearColorTexture(Texture& texture, TextureLayout layout, const ColorValue& color = {});
    [[nodiscard]] Result<> clearColorTexture(Texture& texture, TextureLayout layout, const ColorValue& color,
        const TextureSubresourceRange& range);
    Result<> beginRendering(const RenderingDesc& desc);
    // Native SDK consumers retain the view itself as well as its image.
    Result<> useNativeTextureView(TextureView& view);
    void clearColorAttachment(uint32_t attachmentIndex, const ColorValue& color, const Rect& rect);
    void clearDepthAttachment(float depth, const Rect& rect);
    void endRendering();
    [[nodiscard]] Result<> setViewport(const Viewport& viewport);
    void setScissor(const Rect& scissor);
    [[nodiscard]] Result<> bindExecution(const PreparedExecution& execution);
    [[nodiscard]] Result<> bindExecution(const PreparedExecution& execution, const void* pushData, uint32_t byteSize);
    [[nodiscard]] Result<> bindBindlessHeap(BindlessHeap& heap);
    // Upload the caller's shader parameter ABI at byte zero, without a heap header.
    [[nodiscard]] Result<> pushBindlessData(const void* data, uint32_t byteSize);
    // Record compute-only instrumentation, restoring the compute pipeline,
    // descriptor heap and shared push data before returning. No rendering scope.
    Result<> recordIsolatedCompute(const std::function<Result<>()>& record);
    // Direct draw/dispatch calls require active recording and a compatible queue first.
    // A zero vertex/instance count or group dimension then succeeds without recording work,
    // even when the optional mesh feature is unavailable. Non-empty unsupported work returns Unsupported.
    // This no-op rule does not apply to zero-sized copy regions or AS build descriptions.
    [[nodiscard]] Result<> draw(uint32_t vertexCount, uint32_t instanceCount = 1, uint32_t firstVertex = 0, uint32_t firstInstance = 0);
    [[nodiscard]] Result<> drawIndirect(const BufferSlice& arguments);
    // Direct mesh dispatch for CPU-known counts; distinct from GPU-generated indirect draws.
    [[nodiscard]] Result<> drawMeshTasks(uint32_t groupCountX, uint32_t groupCountY = 1, uint32_t groupCountZ = 1);
    // Tightly packed 12-byte mesh dispatch commands; zero draws is a no-op.
    // Counts above DeviceCapabilities::maxDrawIndirectCount are invalid.
    [[nodiscard]] Result<> drawMeshTasksIndirect(const BufferSlice& arguments, uint32_t drawCount = 1);
    [[nodiscard]] Result<> dispatch(uint32_t groupCountX, uint32_t groupCountY = 1, uint32_t groupCountZ = 1);
    // Uses the immutable SBT retained by the currently bound RT execution.
    [[nodiscard]] Result<> traceRays(uint32_t width, uint32_t height, uint32_t depth = 1);
    // Three GPU-written uint32 group counts; offset is 4-byte aligned.
    [[nodiscard]] Result<> dispatchIndirect(const BufferSlice& arguments);
    Result<> buildClusterAccelerationStructureTriangles(
        const ClusterAccelerationStructureTriangleBuildDesc& desc);
    Result<> buildClusterAccelerationStructureTrianglesIndirect(
        const ClusterAccelerationStructureTriangleIndirectBuildDesc& desc);
    Result<> moveClusterAccelerationStructures(const ClusterAccelerationStructureMoveDesc& desc);
    Result<> moveClusterAccelerationStructuresIndirect(const ClusterAccelerationStructureIndirectMoveDesc& desc);
    // Append physical backing and attach its GPU timeline dependency. Accepted
    // bindings survive cancellation; no existing addresses or bindings change.
    Result<> commitSparseBuffer(Buffer& buffer, uint64_t targetBytes);
    Result<> buildClusterAccelerationStructureBottomLevels(
        const ClusterAccelerationStructureBottomLevelBuildDesc& desc);
    Result<> buildPartitionedAccelerationStructure(
        const PartitionedAccelerationStructureBuildDesc& desc);
    Result<> buildRayTracingAccelerationStructure(
        const RayTracingAccelerationStructureBuildDesc& desc);
    Result<> compactRayTracingAccelerationStructure(
        RayTracingAccelerationStructure& source,
        RayTracingAccelerationStructure& destination);

private:
    enum class BufferTextureCopyDirection { ToBuffer, ToTexture };
    Result<> copyBufferTexture(const BufferTextureRegion& region, BufferTextureCopyDirection direction);
    void setGraphicsShaderObjectState();
    void setDepthStencilState(const DepthStencilState& state);
    Result<> bindExecutionImpl(const PreparedExecution& execution, const void* data, uint32_t byteSize, bool replaceData);

    std::shared_ptr<CommandSubmissionContext> submissionContext_;
    std::shared_ptr<detail::CommandSubmissionState> submission_;
    std::vector<SemaphoreSubmitDesc> dependencyWaits_;
    std::vector<std::shared_ptr<const void>> dependencyLifetimes_;
    bool recording_ = false;
};

class CommandPool {
    METALLIC_RHI_HANDLE(CommandPool, unique_ptr,
        friend class Device;
        friend struct detail::DeviceImpl;
        friend struct detail::VulkanNativeAccess;
    )

    Result<> reset();
    [[nodiscard]] Result<std::unique_ptr<CommandBuffer>> createCommandBuffer();
};

class Swapchain {
    METALLIC_RHI_HANDLE(Swapchain, unique_ptr,
        friend class Device;
        friend struct detail::DeviceImpl;
        friend struct detail::VulkanNativeAccess;
    )

    uint32_t imageCount() const;
    uint32_t width() const;
    uint32_t height() const;
    Format format() const;
    // The negotiated mode, including any SDR fallback.
    DisplayOutputMode outputMode() const;
    Texture* texture(uint32_t imageIndex);
    [[nodiscard]] Result<uint32_t> acquireNextImage(SwapchainSemaphore& semaphore);
    Result<> present(Queue& queue, uint32_t imageIndex, SwapchainSemaphore& waitSemaphore);
};


class Device {
    METALLIC_RHI_HANDLE(Device, unique_ptr,
        friend Result<std::unique_ptr<Device>> createDevice(const DeviceDesc& desc);
        friend class CommandBuffer;
        friend class ShaderRegistry;
        friend struct detail::VulkanNativeAccess;
    )

    const DeviceCapabilities& capabilities() const;
    // Exact enabled-device ABI for native descriptor-heap shader compilation.
    // Zero strides when the descriptor heap is not enabled.
    DescriptorHeapShaderStrides descriptorHeapShaderStrides() const;
    const void* identity() const;
    // Owner-defined per-device state. Factory runs once under a lock and must
    // not recursively request shared state. Released before native teardown;
    // external references and their resources must not outlive Device.
    [[nodiscard]] Result<std::shared_ptr<void>> sharedState(
        const void* key, const std::function<Result<std::shared_ptr<void>>()>& factory);
    DeviceMemoryBudget memoryBudget() const;
    void setMemoryBudgetPolicy(const MemoryBudgetPolicy& policy);
    [[nodiscard]] Result<MemoryBudgetReservation> reserveMemoryBudget(uint64_t bytes);
    void logMemoryBudget(const char* phase) const;
    Queue* getQueue(QueueType type, uint32_t index = 0);
    Result<> waitIdle();
    [[nodiscard]] Result<std::unique_ptr<Swapchain>> createSwapchain(const SwapchainDesc& desc);
    [[nodiscard]] Result<std::unique_ptr<CommandPool>> createCommandPool(Queue& queue);
    [[nodiscard]] Result<std::unique_ptr<Fence>> createFence(bool signaled);
    [[nodiscard]] Result<std::unique_ptr<TimestampQueryPool>> createTimestampQueryPool(Queue& queue,
        const TimestampQueryPoolDesc& desc);
    [[nodiscard]] Result<std::unique_ptr<RayTracingAccelerationStructureCompactionQueryPool>> createRayTracingAccelerationStructureCompactionQueryPool(const RayTracingAccelerationStructureCompactionQueryPoolDesc& desc);
    [[nodiscard]] Result<std::unique_ptr<Semaphore>> createSemaphore(const SemaphoreDesc& desc);
    [[nodiscard]] Result<std::unique_ptr<Semaphore>> createSemaphore();
    [[nodiscard]] Result<std::unique_ptr<SwapchainSemaphore>> createSwapchainSemaphore();
    [[nodiscard]] Result<std::unique_ptr<Buffer>> createBuffer(const BufferDesc& desc);
    // Reserves virtual addresses without charging physical memory. Device-local only.
    [[nodiscard]] Result<std::unique_ptr<Buffer>> createSparseBuffer(const BufferDesc& desc);
    [[nodiscard]] Result<uint64_t> bufferAllocationSize(const BufferDesc& desc);
    [[nodiscard]] Result<BufferAllocationRequirements> bufferAliasAllocationRequirements(const BufferDesc& desc);
    // Creates independent Device buffers at offset zero in one shared allocation,
    // accounted once in their common memory domain. The caller must order alias
    // uses and initialize every buffer after each handoff. Only Other and
    // FrameResources domains are supported; host buffers and acceleration-
    // structure/decompression usages are unsupported. Device must
    // outlive buffers, views, and retained commands. Failure returns no partial group.
    [[nodiscard]] Result<std::vector<std::unique_ptr<Buffer>>> createAliasedBuffers(std::span<const BufferDesc> descriptions);
    [[nodiscard]] Result<RayTracingAccelerationStructureProperties> queryRayTracingAccelerationStructureProperties() const;
    [[nodiscard]] Result<RayTracingAccelerationStructureBuildSizes> queryRayTracingAccelerationStructureBuildSizes(const RayTracingAccelerationStructureBuildInputs& inputs) const;
    [[nodiscard]] Result<std::unique_ptr<RayTracingAccelerationStructure>> createRayTracingAccelerationStructure(const RayTracingAccelerationStructureDesc& desc);
    [[nodiscard]] Result<std::unique_ptr<RayTracingAccelerationStructure>> createRayTracingAccelerationStructure(const PartitionedAccelerationStructureDesc& desc);
    [[nodiscard]] Result<std::unique_ptr<Buffer>> createRayTracingInstanceBuffer(std::span<const RayTracingInstanceDesc> instances);
    Result<> writeRayTracingInstances(
        Buffer& buffer,
        std::span<const RayTracingInstanceDesc> instances);
    [[nodiscard]] Result<std::unique_ptr<BufferView>> createBufferView(Buffer& buffer, const BufferViewDesc& desc);
    [[nodiscard]] Result<std::unique_ptr<Texture>> createTexture(const TextureDesc& desc);
    [[nodiscard]] Result<uint64_t> textureAllocationSize(const TextureDesc& desc);
    [[nodiscard]] Result<TextureAllocationRequirements> textureAliasAllocationRequirements(const TextureDesc& desc);
    // Creates independent Device Texture2D color images at offset zero in one
    // shared allocation, accounted once as FrameResources. The caller must order
    // alias uses and initialize each image after every handoff. Device must outlive
    // the images, views, and retained commands. Failure returns no partial group.
    [[nodiscard]] Result<std::vector<std::unique_ptr<Texture>>> createAliasedTextures(std::span<const TextureDesc> descriptions);
    [[nodiscard]] Result<std::unique_ptr<TextureView>> createTextureView(Texture& texture, const TextureViewDesc& desc);
    [[nodiscard]] Result<std::unique_ptr<ShaderModule>> createShaderModule(const ShaderModuleDesc& desc);
    [[nodiscard]] Result<std::unique_ptr<PipelineCache>> createPipelineCache(const PipelineCacheDesc& desc);
    // Optional per-call feedback is reset before validation and populated after
    // native creation, including native failures; callers own distinct outputs.
    [[nodiscard]] Result<std::unique_ptr<GraphicsPipeline>> createGraphicsPipeline(
        const GraphicsPipelineDesc& desc, PipelineCreationStats* creationStats = nullptr);
    [[nodiscard]] Result<std::unique_ptr<ComputePipeline>> createComputePipeline(
        const ComputePipelineDesc& desc, PipelineCreationStats* creationStats = nullptr);
    [[nodiscard]] Result<std::unique_ptr<RayTracingPipeline>> createRayTracingPipeline(
        const RayTracingPipelineDesc& desc, PipelineCreationStats* creationStats = nullptr);
    [[nodiscard]] Result<std::unique_ptr<GraphicsShaderObjectProgram>> createGraphicsShaderObjectProgram(const GraphicsShaderObjectProgramDesc& desc);
    [[nodiscard]] Result<std::unique_ptr<BindlessHeap>> createBindlessHeap(const BindlessHeapDesc& desc);
    [[nodiscard]] Result<ClusterAccelerationStructureProperties> queryClusterAccelerationStructureProperties() const;
    [[nodiscard]] Result<ClusterAccelerationStructureBuildSizes> queryClusterAccelerationStructureTriangleBuildSizes(
        const ClusterAccelerationStructureTriangleBuildSizesDesc& desc,
        ClusterAccelerationStructureDestinationMode destinationMode = ClusterAccelerationStructureDestinationMode::Explicit) const;
    // MOVE_OBJECTS reports its required scratch bytes in updateScratchSize.
    [[nodiscard]] Result<ClusterAccelerationStructureBuildSizes> queryClusterAccelerationStructureMoveSizes(
        uint32_t maxCount, uint64_t maxBytes,
        ClusterAccelerationStructureObjectType objectType = ClusterAccelerationStructureObjectType::TriangleCluster) const;
    [[nodiscard]] Result<ClusterAccelerationStructureBuildSizes> queryClusterAccelerationStructureBottomLevelBuildSizes(const ClusterAccelerationStructureBottomLevelBuildSizesDesc& desc) const;
    [[nodiscard]] Result<PartitionedAccelerationStructureBuildSizes> queryPartitionedAccelerationStructureBuildSizes(const PartitionedAccelerationStructureBuildInputs& inputs) const;
    [[nodiscard]] Result<std::unique_ptr<Buffer>> createPartitionedAccelerationStructureInstanceBuffer(std::span<const PartitionedAccelerationStructureInstanceDesc> instances);

private:
    bool validShaderStage(const ShaderStageDesc& stage) const;
    // Registry reuse must apply the same checks as native creation before
    // looking up a PSO; matching bytecode never authorizes cross-device stages.
    Result<> validateGraphicsPipelineDesc(const GraphicsPipelineDesc& desc) const;
    Result<> validateComputePipelineDesc(const ComputePipelineDesc& desc) const;
    Result<> validateRayTracingPipelineDesc(const RayTracingPipelineDesc& desc) const;
    static Result<std::unique_ptr<Buffer>> createBuffer(detail::DeviceImpl* implementation, const BufferDesc& desc);
};

[[nodiscard]] Result<std::unique_ptr<Device>> createDevice(const DeviceDesc& desc);
} // namespace metallic::render
