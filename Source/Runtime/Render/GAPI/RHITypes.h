#pragma once

// Lightweight RHI vocabulary: enums, flags, POD descriptors, and opaque handle
// forward declarations. Headers that only name RHI types or pass pointers/refs
// should include this header instead of the full RHI.h interface.
#include "Runtime/Render/GAPI/RHIResult.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>

namespace metallic::render {

namespace detail {
struct BufferImpl;
struct BufferAddressCommandAccess;
}

class BindlessHeap;
class Buffer;
class BufferView;
class CommandBuffer;
class CommandPool;
class CommandSubmissionContext;
class ComputePipeline;
class Device;
class Fence;
class GraphicsPipeline;
class GraphicsShaderObjectProgram;
class MemoryBudgetReservation;
class PipelineCache;
class PreparedExecution;
class Queue;
class RayTracingAccelerationStructure;
class RayTracingAccelerationStructureCompactionQueryPool;
class RayTracingPipeline;
class Semaphore;
class ShaderModule;
class SubmissionTransaction;
class Swapchain;
class SwapchainSemaphore;
class Texture;
class TextureView;
class TimestampQueryPool;

struct BufferTextureRegion;
struct ComputePipelineDesc;
struct DeviceDesc;
struct DeviceMemoryBudget;
struct GraphicsPipelineDesc;
struct GraphicsShaderObjectProgramDesc;
struct QueueSubmitDesc;
struct RayTracingPipelineDesc;
struct RenderingAttachmentDesc;
struct RenderingDesc;
struct SemaphoreSubmitDesc;
struct ShaderModuleDesc;
struct ShaderStageDesc;
struct SwapchainDesc;
struct SwapchainSemaphoreSubmitDesc;
struct TextureCopyDesc;

enum class WindowSystem : uint8_t {
    SDL3,
};

struct WindowHandle {
    WindowSystem system = WindowSystem::SDL3;
    void* nativeWindow = nullptr;
};

enum class Format : uint16_t {
    Unknown,
    R8Unorm,
    R8Snorm,
    R8Uint,
    R8Sint,
    RG8Unorm,
    RG8Snorm,
    RG8Uint,
    RG8Sint,
    BGRA8Unorm,
    BGRA8sRGB,
    RGBA8Unorm,
    RGBA8Snorm,
    RGBA8sRGB,
    RGBA8Uint,
    RGBA8Sint,
    R16Unorm,
    R16Snorm,
    R16Uint,
    R16Sint,
    R16Sfloat,
    RG16Unorm,
    RG16Snorm,
    RG16Uint,
    RG16Sint,
    RG16Sfloat,
    RGBA16Unorm,
    RGBA16Snorm,
    RGBA16Uint,
    RGBA16Sint,
    RGBA16Sfloat,
    R32Uint,
    R32Sint,
    R32Sfloat,
    RG32Uint,
    RG32Sint,
    RG32Sfloat,
    RGB32Uint,
    RGB32Sint,
    RGB32Sfloat,
    RGBA32Uint,
    RGBA32Sint,
    RGBA32Sfloat,
    A2B10G10R10UnormPack32,
    A2R10G10B10UintPack32,
    B10G11R11UfloatPack32,
    E5B9G9R9UfloatPack32,
    D32Sfloat,
    BGRA4Unorm,
    BC4Unorm,
    BC5Unorm,
    BC7Unorm,
    BC7sRGB,
    BC1Unorm,
    BC3Unorm,
    BC1sRGB,
};

enum class QueueType : uint8_t {
    Graphics,
    Compute,
    Copy,
};

enum class MemoryLocation : uint8_t {
    Device,
    HostUpload,
    HostReadback,
    // CPU reads and writes the same staging allocation before GPU transfer.
    HostCached,
};

enum class PipelineStageBits : uint64_t {
    None = 0,
    TopOfPipe = 1ull << 0,
    DrawIndirect = 1ull << 1,
    VertexShader = 1ull << 2,
    FragmentShader = 1ull << 3,
    ComputeShader = 1ull << 4,
    ColorAttachment = 1ull << 5,
    Transfer = 1ull << 6,
    BottomOfPipe = 1ull << 7,
    AllCommands = 1ull << 8,
    DepthStencil = 1ull << 9,
    PreRasterization = 1ull << 10,
    AccelerationStructureBuild = 1ull << 11,
    RayTracingShader = 1ull << 12,
    MemoryDecompression = 1ull << 13,
    Host = 1ull << 14,
    // Matrix layout/type conversion; use MemoryRead/MemoryWrite access scopes.
    CooperativeVectorConversion = 1ull << 15,
};

// Access semantics are independent of image layout policy.
enum class AccessBits : uint64_t {
    None = 0,
    ShaderRead = 1ull << 0, ShaderWrite = 1ull << 1, UniformRead = 1ull << 2,
    IndirectRead = 1ull << 3, TransferRead = 1ull << 4, TransferWrite = 1ull << 5,
    ColorRead = 1ull << 6, ColorWrite = 1ull << 7,
    DepthStencilRead = 1ull << 8, DepthStencilWrite = 1ull << 9,
    AccelerationStructureRead = 1ull << 10, AccelerationStructureWrite = 1ull << 11,
    DecompressionRead = 1ull << 12, DecompressionWrite = 1ull << 13,
    DescriptorRead = 1ull << 14, HostRead = 1ull << 15, HostWrite = 1ull << 16,
    MemoryRead = 1ull << 17, MemoryWrite = 1ull << 18,
};

constexpr AccessBits operator|(AccessBits lhs, AccessBits rhs)
{
    return static_cast<AccessBits>(static_cast<uint64_t>(lhs) | static_cast<uint64_t>(rhs));
}

// Exact execution/access scope. None means empty, never inferred from a layout.
// Nonempty stages with AccessBits::None express an execution-only dependency.
struct SyncScope {
    PipelineStageBits stages = PipelineStageBits::None;
    AccessBits access = AccessBits::None;
};

struct MemoryBarrierDesc {
    SyncScope before;
    SyncScope after;
};

struct SynchronizationStats {
    uint64_t calls = 0;
    uint64_t memoryBarriers = 0;
    uint64_t imageTransitions = 0;
    uint64_t coalescedResources = 0;
};

enum class BufferUsageBits : uint32_t {
    None = 0,
    Vertex = 1u << 0,
    Index = 1u << 1,
    Constant = 1u << 2,
    Storage = 1u << 3,
    TransferSource = 1u << 4,
    TransferDestination = 1u << 5,
    ShaderDeviceAddress = 1u << 6,
    AccelerationStructureBuildInput = 1u << 7,
    AccelerationStructureStorage = 1u << 8,
    Indirect = 1u << 9,
    MemoryDecompression = 1u << 10,
    ShaderBindingTable = 1u << 11,
};

enum class TextureUsageBits : uint32_t {
    None = 0,
    Sampled = 1u << 0,
    Storage = 1u << 1,
    ColorAttachment = 1u << 2,
    DepthStencilAttachment = 1u << 3,
    TransferSource = 1u << 4,
    TransferDestination = 1u << 5,
    Present = 1u << 6,
};

enum class TextureType : uint8_t {
    Texture1D,
    Texture2D,
    Texture3D,
};

enum class LoadOp : uint8_t {
    Load,
    Clear,
    DontCare,
};

enum class StoreOp : uint8_t {
    Store,
    DontCare,
};

enum class QueueAccessBits : uint8_t {
    None = 0,
    Graphics = 1u << 0,
    Compute = 1u << 1,
    Copy = 1u << 2,
};

enum class CompareOp : uint8_t {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
};

enum class PrimitiveTopology : uint8_t {
    TriangleList,
};

enum class CullMode : uint8_t {
    None,
    Front,
    Back,
};

enum class FrontFace : uint8_t {
    CounterClockwise,
    Clockwise,
};

enum class BlendFactor : uint8_t {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    DstColor,
    OneMinusDstColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    ConstantColor,
    OneMinusConstantColor,
    ConstantAlpha,
    OneMinusConstantAlpha,
    SrcAlphaSaturate,
};

enum class BlendOp : uint8_t {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
};

enum class ColorWriteMaskBits : uint8_t {
    None = 0,
    R = 1u << 0,
    G = 1u << 1,
    B = 1u << 2,
    A = 1u << 3,
    RGB = R | G | B,
    All = R | G | B | A,
};

constexpr ColorWriteMaskBits operator|(ColorWriteMaskBits lhs, ColorWriteMaskBits rhs)
{
    return static_cast<ColorWriteMaskBits>(
        static_cast<uint8_t>(lhs) | static_cast<uint8_t>(rhs));
}

constexpr ColorWriteMaskBits operator&(ColorWriteMaskBits lhs, ColorWriteMaskBits rhs)
{
    return static_cast<ColorWriteMaskBits>(
        static_cast<uint8_t>(lhs) & static_cast<uint8_t>(rhs));
}

constexpr bool hasFlag(ColorWriteMaskBits value, ColorWriteMaskBits flag)
{
    return (static_cast<uint8_t>(value) & static_cast<uint8_t>(flag)) != 0;
}

constexpr PipelineStageBits operator|(PipelineStageBits lhs, PipelineStageBits rhs)
{
    return static_cast<PipelineStageBits>(
        static_cast<uint64_t>(lhs) | static_cast<uint64_t>(rhs));
}

constexpr BufferUsageBits operator|(BufferUsageBits lhs, BufferUsageBits rhs)
{
    return static_cast<BufferUsageBits>(
        static_cast<uint32_t>(lhs) | static_cast<uint32_t>(rhs));
}

constexpr TextureUsageBits operator|(TextureUsageBits lhs, TextureUsageBits rhs)
{
    return static_cast<TextureUsageBits>(
        static_cast<uint32_t>(lhs) | static_cast<uint32_t>(rhs));
}

constexpr QueueAccessBits operator|(QueueAccessBits lhs, QueueAccessBits rhs)
{
    return static_cast<QueueAccessBits>(
        static_cast<uint8_t>(lhs) | static_cast<uint8_t>(rhs));
}

constexpr bool hasFlag(BufferUsageBits value, BufferUsageBits flag)
{
    return (static_cast<uint32_t>(value) & static_cast<uint32_t>(flag)) != 0;
}

constexpr bool hasFlag(TextureUsageBits value, TextureUsageBits flag)
{
    return (static_cast<uint32_t>(value) & static_cast<uint32_t>(flag)) != 0;
}

constexpr bool hasFlag(QueueAccessBits value, QueueAccessBits flag)
{
    return (static_cast<uint8_t>(value) & static_cast<uint8_t>(flag)) != 0;
}

struct ColorValue {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float a = 1.0f;
};

struct Rect {
    int32_t x = 0;
    int32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct Viewport {
    float x = 0.0f;
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
    float minDepth = 0.0f;
    float maxDepth = 1.0f;
};

struct DebugLabelDesc {
    const char* name = nullptr;
    ColorValue color{0.35f, 0.55f, 1.0f, 1.0f};
};

struct TimestampQueryPoolDesc {
    uint32_t queryCount = 0;
};

struct TimestampQueryResult {
    uint64_t value = 0;
    bool available = false;
};

// A simultaneous device/host clock sample. Host time is QPC on Windows and
// CLOCK_MONOTONIC_RAW on Linux, converted to nanoseconds (not wall-clock time).
struct GPUClockCalibration {
    uint64_t gpuTimestamp = 0;
    uint64_t cpuNanoseconds = 0;
    uint64_t maxDeviationNanoseconds = 0;
};

struct RayTracingAccelerationStructureCompactionQueryPoolDesc {
    uint32_t queryCount = 0;
};

// Backend-independent diagnostic values; numeric encodings are not native API bits.
enum class ValidationSeverity : uint8_t {
    Unknown, Verbose, Info, Warning, Error,
};

enum class ValidationCategory : uint8_t {
    None = 0,
    General = 1 << 0,
    Validation = 1 << 1,
    Performance = 1 << 2,
    ResourceBinding = 1 << 3,
    Unknown = 1 << 4,
};

constexpr ValidationCategory operator|(ValidationCategory lhs, ValidationCategory rhs)
{
    return static_cast<ValidationCategory>(static_cast<uint8_t>(lhs) | static_cast<uint8_t>(rhs));
}

constexpr bool hasFlag(ValidationCategory value, ValidationCategory flags)
{
    return (static_cast<uint8_t>(value) & static_cast<uint8_t>(flags)) != 0;
}

enum class ValidationObjectType : uint8_t {
    Unknown, Instance, Adapter, Device, Queue, CommandBuffer, Semaphore, Fence,
    DeviceMemory, Buffer, BufferView, Texture, TextureView, Sampler, ShaderModule,
    Pipeline, PipelineCache, PipelineLayout, DescriptorHeap, QueryPool, CommandPool,
    Surface, Swapchain, AccelerationStructure,
};

struct ValidationObject {
    uint64_t handle = 0;
    ValidationObjectType type = ValidationObjectType::Unknown;
    const char* name = nullptr;
};

struct ValidationMessage {
    ValidationSeverity severity = ValidationSeverity::Unknown;
    ValidationCategory type = ValidationCategory::None;
    int32_t messageId = 0;
    const char* messageIdName = nullptr;
    const char* message = nullptr;
    std::span<const ValidationObject> objects;
};

struct ValidationSink {
    // Called from arbitrary validation threads. Data is borrowed for the call.
    void (*callback)(void*, const ValidationMessage&) noexcept = nullptr;
    void* context = nullptr;
};

enum class MemoryBudgetDomain : uint8_t {
    Other, Geometry, CLAS, CLASScratch, RayTracing, MaterialTextures, FrameResources, Upload, Count
};

struct MemoryBudgetPolicy {
    bool enabled = false;
    uint64_t safetyBytes = 256ull * 1024 * 1024;
    uint64_t graphReserveBytes = 256ull * 1024 * 1024;
    uint64_t externalFeatureReserveBytes = 512ull * 1024 * 1024;
    // Planning allowance for driver/OS overhead of each dedicated material
    // image, in addition to its Vulkan memory requirement. Not a heap guarantee.
    uint64_t materialImageOverheadBytes = 64ull * 1024;
    // Optional per-device-local-heap ceiling, also useful for reproducible pressure tests.
    uint64_t deviceLocalHeapLimitBytes = 0;
};

struct MemoryHeapBudget {
    uint64_t sizeBytes = 0, budgetBytes = 0, usageBytes = 0;
    uint64_t blockBytes = 0, allocationBytes = 0;
    uint32_t blockCount = 0, allocationCount = 0;
    bool deviceLocal = false;
};

struct MemoryDomainBudget {
    uint64_t allocationBytes = 0, peakAllocationBytes = 0;
    uint64_t deviceLocalBytes = 0, allocationCount = 0;
};

inline constexpr uint32_t kMaxGraphicsColorAttachments = 8;

struct DeviceCapabilities {
    // Append-only sparse buffers on the graphics queue; ordinary buffers remain available.
    bool sparseBuffers = false;
    bool shaderStorageImageExtendedFormats = false;
    bool memoryDecompression = false;
    bool deviceGeneratedCommands = false;
    bool dynamicGeneratedPipelineLayout = false;
    bool independentCopyQueue = false;
    bool independentComputeQueue = false;
    bool bindlessDescriptorHeap = false;
    bool shaderObject = false;
    bool meshShader = false;
    bool shaderOutputLayer = false;
    bool multiDrawIndirect = false;
    uint32_t maxDrawIndirectCount = 1;
    bool taskShader = false;
    bool geometryShader = false;
    bool subgroupSizeControl = false;
    bool computeFullSubgroups = false;
    bool computeSubgroupBallotArithmetic = false;
    bool computeSubgroupShuffle = false;
    bool shaderMaximalReconvergence = false;
    bool taskShaderSubgroupBallot = false;
    bool taskShaderSubgroupSizeControl = false;
    uint32_t subgroupSize = 0;
    uint32_t minSubgroupSize = 0;
    uint32_t maxSubgroupSize = 0;
    uint32_t maxComputeWorkgroupSubgroups = 0;
    bool rayTracingAccelerationStructure = false;
    bool rayQuery = false;
    bool rayTracingPipeline = false;
    bool rayTracingInvocationReorder = false;
    bool rayTracingLinearSweptSpheres = false;
    bool rayTracingPositionFetch = false;
    // Device hint only: extension support does not guarantee actual reordering.
    bool rayTracingInvocationReorderReorderingHint = false;
    bool clusterAccelerationStructure = false;
    bool partitionedAccelerationStructure = false;
    bool shaderBufferInt64Atomics = false;
    uint32_t subPixelPrecisionBits = 0;
    bool shaderIntegerDotProduct = false;
    bool shaderImageGatherExtended = false;
    bool shaderClipDistance = false;
    bool cooperativeVector = false;
    bool cooperativeVectorTraining = false;
    bool timestampQueries = false;
    double timestampPeriodNanoseconds = 0.0;
    uint64_t bufferCopyOffsetAlignment = 1;
    uint64_t textureUploadBufferOffsetAlignment = 1;
    uint64_t textureUploadRowPitchAlignment = 1;
    uint64_t textureUploadSlicePitchAlignment = 1;
    uint64_t constantBufferOffsetAlignment = 1;
    uint32_t maxBindlessSamplers = 0;
    uint32_t maxBindlessSampledImages = 0;
    uint32_t maxBindlessBuffers = 0;
    bool textureCompressionBC = false;
    bool pipelineCreationCacheControl = false;
    bool independentBlend = false;
};

struct BufferDesc {
    uint64_t size = 0;
    uint32_t structureStride = 0;
    BufferUsageBits usage = BufferUsageBits::None;
    MemoryLocation memoryLocation = MemoryLocation::Device;
    QueueAccessBits queueAccess = QueueAccessBits::Graphics;
    MemoryBudgetDomain memoryDomain = MemoryBudgetDomain::Other;
};

// Native requirements for the descriptor used by createAliasedBuffers().
struct BufferAllocationRequirements {
    uint64_t sizeBytes = 0;
    uint64_t alignmentBytes = 0;
    uint32_t memoryTypeBits = 0;
    bool requiresDedicatedAllocation = false;
};

enum class BufferViewType : uint8_t {
    Constant,
    Structured,
    Raw,
    ReadWriteStructured,
    ReadWriteRaw,
};

// Byte range relative to a buffer or slice. UINT64_MAX selects the remainder.
struct BufferRange {
    uint64_t offset = 0;
    uint64_t size = UINT64_MAX;
    bool operator==(const BufferRange&) const = default;

    [[nodiscard]] Result<BufferRange> resolve(uint64_t totalSize) const
    {
        if (offset > totalSize || (size != UINT64_MAX && size > totalSize - offset)) {
            return makeError(Error::InvalidArgument);
        }
        return BufferRange{offset, size == UINT64_MAX ? totalSize - offset : size};
    }
};

struct ResourceMemoryInfo;

// CPU range with allocation provenance. It owns the native allocation, not the
// movable Buffer wrapper; no constructor accepts an arbitrary GPU address.
// Device must outlive all slices and GPU work. Ownership does not imply synchronization.
class BufferSlice {
public:
    bool valid() const { return allocation_ != nullptr; }
    uint64_t offset() const { return offset_; }
    uint64_t size() const { return size_; }
    const BufferDesc& allocationDesc() const;
    // Describes the complete backing allocation; offset()/size() describe this slice.
    ResourceMemoryInfo memoryInfo() const;
    const void* allocationIdentity() const { return allocation_.get(); }
    const void* deviceIdentity() const;
    uint64_t deviceAddress() const;
    std::shared_ptr<void> retainAllocation() const;
    // UINT64_MAX takes the remainder; failure returns an error. Empty CPU slices are valid.
    // Preserve allocation ownership when composing ranges (also used by AS scratch alignment).
    [[nodiscard]] Result<BufferSlice> subslice(BufferRange range = {}) const;
    // Requires a nonempty addressed range, all usage bits, and absolute alignment.
    [[nodiscard]] Result<> validate(const void* device, BufferUsageBits usage, uint64_t alignment = 1,
        uint64_t minimumSize = 1) const;
private:
    std::shared_ptr<detail::BufferImpl> allocation_;
    uint64_t offset_ = 0;
    uint64_t size_ = 0;
    friend class Buffer;
    friend class BufferView;
    friend class BindlessHeap;
    friend struct detail::BufferAddressCommandAccess;
};

struct TextureSubresourceRange {
    uint32_t baseMip = 0;
    uint32_t mipCount = 1;
    uint32_t baseLayer = 0;
    uint32_t layerCount = 1;

    [[nodiscard]] bool valid(uint32_t totalMips, uint32_t totalLayers) const
    {
        return mipCount != 0 && layerCount != 0 && baseMip < totalMips && baseLayer < totalLayers &&
            mipCount <= totalMips - baseMip && layerCount <= totalLayers - baseLayer;
    }
};

struct BufferViewDesc {
    BufferViewType type = BufferViewType::Raw;
    BufferRange range;
    uint32_t structureStride = 0;
};

struct TextureDesc {
    TextureType type = TextureType::Texture2D;
    TextureUsageBits usage = TextureUsageBits::None;
    Format format = Format::Unknown;
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;
    uint32_t mipCount = 1;
    uint32_t layerCount = 1;
    MemoryLocation memoryLocation = MemoryLocation::Device;
    QueueAccessBits queueAccess = QueueAccessBits::Graphics;
    MemoryBudgetDomain memoryDomain = MemoryBudgetDomain::Other;
};

// Native requirements for the same descriptor used by createAliasedTextures().
// They describe an alias-capable image, not the ordinary dedicated image path.
struct TextureAllocationRequirements {
    uint64_t sizeBytes = 0;
    uint64_t alignmentBytes = 0;
    uint32_t memoryTypeBits = 0;
    bool requiresDedicatedAllocation = false;
    bool prefersDedicatedAllocation = false;
};

struct TextureViewDesc {
    Format format = Format::Unknown;
    TextureSubresourceRange range;
    // Values mirror the portable component selection, independent of Vulkan.
    enum class Component : uint8_t { Identity, Zero, One, R, G, B, A };
    std::array<Component, 4> swizzle{};
    bool forceArray = false; // Preserve an array shader type for a single-layer 1D/2D view.
};

enum class DisplayOutputMode : uint8_t {
    SDR_sRGB,
    HDR_scRGB,
    HDR10_PQ,
    // Source compatibility for existing integrations.
    SDR = SDR_sRGB,
    HDRscRGB = HDR_scRGB,
};

constexpr bool isHDROutput(DisplayOutputMode mode)
{
    return mode == DisplayOutputMode::HDR_scRGB || mode == DisplayOutputMode::HDR10_PQ;
}

constexpr const char* displayOutputName(DisplayOutputMode mode)
{
    switch (mode) {
    case DisplayOutputMode::SDR_sRGB: return "SDR_sRGB";
    case DisplayOutputMode::HDR_scRGB: return "HDR_scRGB";
    case DisplayOutputMode::HDR10_PQ: return "HDR10_PQ";
    default: return "Unknown";
    }
}

enum class TextureLayout : uint8_t {
    Undefined,
    Present,
    ColorAttachment,
    DepthStencilAttachment,
    ShaderRead,
    TransferSource,
    TransferDestination,
    General,
};

struct TextureBarrierDesc {
    class Texture* texture = nullptr;
    TextureLayout oldLayout = TextureLayout::Undefined;
    TextureLayout newLayout = TextureLayout::Undefined;
    SyncScope before;
    SyncScope after;
    TextureSubresourceRange range;
};

struct BufferBarrierDesc {
    class Buffer* buffer = nullptr;
    SyncScope before;
    SyncScope after;
    BufferRange range;
};

struct AccelerationStructureBarrierDesc {
    class RayTracingAccelerationStructure* accelerationStructure = nullptr;
    SyncScope before;
    SyncScope after;
};

struct BarrierDesc {
    // Resources remain explicit for layout transitions and graph dependency tracking.
    std::span<const TextureBarrierDesc> textures;
    std::span<const BufferBarrierDesc> buffers;
    std::span<const MemoryBarrierDesc> memory;
    std::span<const AccelerationStructureBarrierDesc> accelerationStructures;
};

struct SemaphoreDesc {
    uint64_t initialValue = 0;
};

enum class RayTracingAccelerationStructureBuildFlags : uint8_t {
    None = 0,
    PreferFastTrace = 1u << 0,
    PreferFastBuild = 1u << 1,
    AllowUpdate = 1u << 2,
    AllowCompaction = 1u << 3,
    AllowDataAccess = 1u << 4,
};

constexpr RayTracingAccelerationStructureBuildFlags operator|(
    RayTracingAccelerationStructureBuildFlags lhs,
    RayTracingAccelerationStructureBuildFlags rhs)
{
    return static_cast<RayTracingAccelerationStructureBuildFlags>(
        static_cast<uint8_t>(lhs) | static_cast<uint8_t>(rhs));
}

constexpr bool hasFlag(
    RayTracingAccelerationStructureBuildFlags value,
    RayTracingAccelerationStructureBuildFlags flag)
{
    return (static_cast<uint8_t>(value) & static_cast<uint8_t>(flag)) != 0;
}

enum class RayTracingAccelerationStructureType : uint8_t {
    TopLevel,
    BottomLevel,
};

enum class RayTracingAccelerationStructureBuildMode : uint8_t {
    Build,
    Update,
};

enum class RayTracingInstanceFlags : uint8_t {
    None = 0,
    TriangleFacingCullDisable = 1u << 0,
    TriangleFrontCounterClockwise = 1u << 1,
    ForceOpaque = 1u << 2,
    ForceNonOpaque = 1u << 3,
};

constexpr RayTracingInstanceFlags operator|(
    RayTracingInstanceFlags lhs,
    RayTracingInstanceFlags rhs)
{
    return static_cast<RayTracingInstanceFlags>(
        static_cast<uint8_t>(lhs) | static_cast<uint8_t>(rhs));
}

constexpr bool hasFlag(RayTracingInstanceFlags value, RayTracingInstanceFlags flag)
{
    return (static_cast<uint8_t>(value) & static_cast<uint8_t>(flag)) != 0;
}

struct RayTracingAccelerationStructureProperties {
    uint64_t scratchAlignment = 1;
    uint64_t instanceBufferAlignment = 16;
    uint64_t instanceRecordSize = 0;
};

enum class RayTracingBottomLevelGeometryKind : uint8_t {
    Aabbs,
    LinearSweptSpheres,
    Triangles,
};

enum class RayTracingTriangleIndexType : uint8_t {
    None,
    UInt16,
    UInt32,
};

// Both backends expose a traceable TopLevel resource and the same shader address ABI.
enum class RayTracingTopLevelBackend : uint8_t {
    Standard,
    Partitioned,
};

struct RayTracingAccelerationStructureDesc {
    RayTracingAccelerationStructureType type =
        RayTracingAccelerationStructureType::TopLevel;
    RayTracingAccelerationStructureBuildFlags buildFlags =
        RayTracingAccelerationStructureBuildFlags::PreferFastTrace;
    uint64_t size = 0;
    // Partitioned resources use the PartitionedAccelerationStructureDesc overload
    // of createRayTracingAccelerationStructure; this creation descriptor is Standard-only.
    RayTracingTopLevelBackend topLevelBackend = RayTracingTopLevelBackend::Standard;
};

struct DepthStencilState {
    bool depthTestEnable = false;
    bool depthWriteEnable = false;
    CompareOp depthCompareOp = CompareOp::GreaterEqual;
};

struct RasterizationState {
    CullMode cullMode = CullMode::None;
    FrontFace frontFace = FrontFace::CounterClockwise;
};

struct ColorBlendAttachmentState {
    bool blendEnable = false;
    BlendFactor srcColorBlendFactor = BlendFactor::One;
    BlendFactor dstColorBlendFactor = BlendFactor::Zero;
    BlendOp colorBlendOp = BlendOp::Add;
    BlendFactor srcAlphaBlendFactor = BlendFactor::One;
    BlendFactor dstAlphaBlendFactor = BlendFactor::Zero;
    BlendOp alphaBlendOp = BlendOp::Add;
    ColorWriteMaskBits colorWriteMask = ColorWriteMaskBits::All;

    bool operator==(const ColorBlendAttachmentState&) const = default;

    static constexpr ColorBlendAttachmentState disabled() noexcept
    {
        return {};
    }

    static constexpr ColorBlendAttachmentState alphaBlend() noexcept
    {
        return {
            .blendEnable = true,
            .srcColorBlendFactor = BlendFactor::SrcAlpha,
            .dstColorBlendFactor = BlendFactor::OneMinusSrcAlpha,
            .colorBlendOp = BlendOp::Add,
            .srcAlphaBlendFactor = BlendFactor::One,
            .dstAlphaBlendFactor = BlendFactor::OneMinusSrcAlpha,
            .alphaBlendOp = BlendOp::Add,
            .colorWriteMask = ColorWriteMaskBits::All,
        };
    }

    static constexpr ColorBlendAttachmentState premultipliedAlphaBlend() noexcept
    {
        return {
            .blendEnable = true,
            .srcColorBlendFactor = BlendFactor::One,
            .dstColorBlendFactor = BlendFactor::OneMinusSrcAlpha,
            .colorBlendOp = BlendOp::Add,
            .srcAlphaBlendFactor = BlendFactor::One,
            .dstAlphaBlendFactor = BlendFactor::OneMinusSrcAlpha,
            .alphaBlendOp = BlendOp::Add,
            .colorWriteMask = ColorWriteMaskBits::All,
        };
    }

    static constexpr ColorBlendAttachmentState additive() noexcept
    {
        return {
            .blendEnable = true,
            .srcColorBlendFactor = BlendFactor::One,
            .dstColorBlendFactor = BlendFactor::One,
            .colorBlendOp = BlendOp::Add,
            .srcAlphaBlendFactor = BlendFactor::One,
            .dstAlphaBlendFactor = BlendFactor::One,
            .alphaBlendOp = BlendOp::Add,
            .colorWriteMask = ColorWriteMaskBits::All,
        };
    }
};

struct ColorBlendState {
    static constexpr uint32_t kMaxAttachments = 8;
    std::array<ColorBlendAttachmentState, kMaxAttachments> attachments{};
    std::array<float, 4> blendConstants{0.0f, 0.0f, 0.0f, 0.0f};

    bool operator==(const ColorBlendState&) const = default;
};

enum class PipelineCacheLoadStatus : uint8_t {
    NotFound,
    Loaded,
    Invalid,
    Incompatible,
};

struct PipelineCacheDesc {
    // Persistent caches use the backend-neutral .pso container. A null or empty
    // path creates an in-memory cache.
    const char* filePath = nullptr;
    bool saveOnDestroy = true;
    // Benchmark A/B control: hold the application metadata lock across native
    // creation, reproducing a broad-lock baseline. Default creation overlaps.
    bool serializeCreation = false;
    // Enables VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT when
    // DeviceCapabilities::pipelineCreationCacheControl is available, removing
    // driver-internal locking on private/single-owner caches.
    bool externallySynchronized = false;
};

// Immutable feedback for one pipeline acquisition; unlike cache-wide last* fields,
// this remains attributable to its caller during concurrent creation.
enum class ComputePipelineBackend : uint8_t { Pipeline, ShaderObject, PipelineBinary };

struct PipelineCreationStats {
    uint64_t nativeCreateTimeNanoseconds = 0;
    uint64_t driverDurationNanoseconds = 0; // Undefined feedback is represented by zero.
    // Application metadata-lock acquisition waits, including the broad-lock
    // baseline when PipelineCacheDesc::serializeCreation is enabled.
    uint64_t cacheLockWaitTimeNanoseconds = 0;
    bool feedbackValid = false;
    bool nativeCacheHit = false; // Meaningful only when feedbackValid is true.
    // Registry reuse skips native creation. Wait covers an existing same-key
    // creation task and remains separate from driver-cache metadata-lock waits.
    uint64_t singleFlightWaitTimeNanoseconds = 0;
    bool nativeObjectReused = false;
    ComputePipelineBackend computeBackend = ComputePipelineBackend::Pipeline;
    bool nativeBinaryCacheHit = false;
    bool nativeBinaryPersisted = false;
    bool nativeBinaryDriverRejected = false;
    uint64_t nativeBinaryDataSize = 0;
    // Binary handle import/export and disk work are excluded from nativeCreateTime.
    uint64_t nativeBinaryImportTimeNanoseconds = 0;
    uint64_t nativeBinaryExportTimeNanoseconds = 0;
};

struct PipelineCacheStats {
    PipelineCacheLoadStatus loadStatus = PipelineCacheLoadStatus::NotFound;
    // Known cached identities from loading, saving, or merging another cache.
    uint64_t storedPsoCount = 0;
    uint64_t sessionPsoCount = 0;
    uint64_t hitCount = 0;
    uint64_t missCount = 0;
    uint64_t backendDataSize = 0;
    // These counters report driver feedback, independently of hash-table hits.
    // A native miss does not by itself prove that shader compilation occurred.
    uint64_t nativeHitCount = 0;
    uint64_t nativeMissCount = 0;
    uint64_t unknownFeedbackCount = 0;
    uint64_t lastNativeCreateTimeNanoseconds = 0;
    uint64_t lastDriverDurationNanoseconds = 0; // Zero when feedback is invalid.
    uint64_t lastCacheLockWaitTimeNanoseconds = 0;
    // Successful creation may update backend data even for a known PSO hash.
    // A save commits its snapshot; concurrent newer revisions remain pending.
    uint64_t dirtyRevision = 0;
    uint64_t persistedRevision = 0;
    uint64_t saveCount = 0;
    uint64_t saveFailureCount = 0;
    uint64_t lastExtractTimeNanoseconds = 0;
    uint64_t lastWriteTimeNanoseconds = 0;
    uint64_t lastSaveTimeNanoseconds = 0;
    bool saveInProgress = false;
};

struct ShaderObjectCacheStats {
    PipelineCacheLoadStatus loadStatus = PipelineCacheLoadStatus::NotFound;
    uint64_t programHash = 0;
    uint64_t binaryDataSize = 0;
    // Time inside vkCreateShadersEXT only, including any failed binary attempt.
    uint64_t creationTimeNanoseconds = 0;
    // True only after the driver successfully creates both stages from BINARY.
    bool binaryCacheHit = false;
    bool persisted = false;
    bool driverRejected = false;
};

struct BindlessHeapDesc {
    uint32_t maxSamplers = 0;
    uint32_t maxSampledImages = 0;
    uint32_t maxStorageImages = 0;
    uint32_t maxBuffers = 0;
};

enum class BindlessHandleKind : uint8_t {
    Invalid,
    Sampler,
    SampledImage,
    StorageImage,
    Buffer,
    AccelerationStructure,
};

struct BindlessHandle {
    BindlessHandleKind kind = BindlessHandleKind::Invalid;
    // Allocator-local slot; only use for descriptor writes and release.
    uint32_t index = UINT32_MAX;
    // Final typed descriptor index in the owning heap, ready for shader parameters.
    // This is not a byte offset or an index that can be shared across heaps.
    // AS parameters currently use the separate address resolver ABI.
    uint32_t shaderIndex = UINT32_MAX;

    bool valid() const { return kind != BindlessHandleKind::Invalid && index != UINT32_MAX; }
};

enum class SamplerFilter : uint8_t {
    Nearest,
    Linear,
};

enum class SamplerAddressMode : uint8_t {
    Repeat,
    MirroredRepeat,
    ClampToEdge,
    ClampToBorder,
};

struct SamplerDesc {
    SamplerFilter minFilter = SamplerFilter::Linear;
    SamplerFilter magFilter = SamplerFilter::Linear;
    SamplerFilter mipFilter = SamplerFilter::Nearest;
    SamplerAddressMode addressU = SamplerAddressMode::ClampToEdge;
    SamplerAddressMode addressV = SamplerAddressMode::ClampToEdge;
    SamplerAddressMode addressW = SamplerAddressMode::ClampToEdge;
    float minLod = 0.0f;
    float maxLod = 1000.0f;
};

// allocationId identifies one resource allocation generation for this process.
// backingAllocationId identifies the physical allocation owner. Distinct alias
// images have distinct allocationIds and share one backingAllocationId.
// memoryBlockId is an opaque native-memory token, comparable only within one
// device's live snapshot; a freed block's token can later be reused. Equal blocks
// with disjoint ranges are suballocations, not memory aliases. Borrowed images
// have an allocationId but unknown backing (known == false).
struct ResourceMemoryInfo {
    uint64_t allocationId = 0;
    uint64_t backingAllocationId = 0;
    uint64_t backingSizeBytes = 0;
    uint64_t memoryBlockId = 0;
    uint64_t offsetBytes = 0;
    uint64_t sizeBytes = 0;
    uint32_t memoryTypeIndex = UINT32_MAX;
    uint32_t heapIndex = UINT32_MAX;
    bool known = false;
};

struct RasterExecutionState {
    RasterizationState rasterization;
    DepthStencilState depthStencil;
    ColorBlendState colorBlend;
    uint32_t colorAttachmentCount = 1;
};

enum class ExecutionKind : uint8_t { Compute, Raster, RayTracing };

} // namespace metallic::render
