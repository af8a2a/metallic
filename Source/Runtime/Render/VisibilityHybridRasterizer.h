#pragma once

#include "Runtime/Render/Core/ResourceRegistry.h"
#include <array>
#include <string>

namespace metallic::render {

struct MeshletStreamUserPush;

// GPU cluster classification/compaction, micropolygon rasterization and depth
// resolve, with the triangle-queue path retained for runtime comparisons.
class VisibilityHybridRasterizer {
public:
    Result<> initialize(Device& device, uint32_t width, uint32_t height, std::string& log,
        uint32_t capacity = 262144, uint32_t clusterCapacity = 1);
    // Extent changes within the pixel allocation preserve buffers, bindings and GPU states.
    // Previously recorded commands already contain their own push-constant extent.
    bool supportsRenderExtent(uint32_t width, uint32_t height) const;
    Result<> setRenderExtent(uint32_t width, uint32_t height);
    [[nodiscard]] Result<> begin(CommandBuffer& commands, float maxPixels);
    Result<> resolve(CommandBuffer& commands, Texture& visibilityTexture, TextureView& visibility,
        Texture& depthTexture, TextureView& depth, bool softwareRasterized = false);
    // Synchronizes pixelBuffer (ComputeWrite -> FragmentRead) before an unconditional
    // Early merge inside a caller-managed render pass (LoadOp::DontCare).
    Result<> prepareUnconditionalResolve(CommandBuffer& commands);
    // Draws the unconditional fullscreen SW+Voxel merge (CompareOp::Always, no discard,
    // writes visibility=0/depth=0 for empty pixels) into an already-begun render pass.
    Result<> drawUnconditionalResolve(CommandBuffer& commands);
    Result<> beginClusters(CommandBuffer& commands, float maxPixels,
        uint32_t producerPixelBuffer, uint32_t inputCount, bool stream, bool compact = false, bool tessellation = false,
        bool skipEmptyLateRaster = false, bool splitHardware = false, bool dualWave32 = false);
    // beginClusters and the producer heap/bindings must be ready first.
    Result<> prepareStreamClusterCandidates(CommandBuffer& commands, ComputePipeline& pipeline,
        MeshletStreamUserPush push, uint32_t maxActiveGroups = 0);
    // Batch metadata culling, then dispatch geometry classification only for
    // survivors. Both kernels share the producer's bindless heap.
    Result<> cullStreamClusters(CommandBuffer& commands, ComputePipeline& pipeline,
        MeshletStreamUserPush push, bool skipFinalize = false);
    Buffer& candidateArguments() const { return *candidateArguments_; }
    Result<> finishClusterBins(CommandBuffer& commands);
    Buffer& workloadBuffer() const { return *workloadBuffer_; }
    Buffer& clusterBuffer() const { return *clusterBuffer_; }
    Buffer& clusterArguments() const { return *clusterArguments_; }
    uint32_t clusterCapacity() const { return push_.clusterCapacity; }
    static constexpr uint32_t kDispatchWidth = 65535;
    static constexpr uint32_t kHardwareBin = 0;
    static constexpr uint32_t kHardwareAlphaBin = 1;
    static constexpr uint32_t kHardwareTwoSidedBin = 2;
    static constexpr uint32_t kSoftwareDualArgsSlot = 3;
    static constexpr uint32_t kSoftwareBin = 4;
    static constexpr uint32_t kWorkloadCounterCount = 64;
    static constexpr uint64_t kWorkloadBufferBytes = uint64_t(kWorkloadCounterCount) * sizeof(uint64_t);
    static constexpr uint32_t kCandidateBuildArgumentsOffset = 24;
    static constexpr uint32_t kCandidateScatterArgumentsOffset = 36;
    static constexpr uint32_t kCullFinalizeArgumentsOffset = 48;
    static constexpr uint32_t kLateHzbArgumentsOffset = (5 * 3 + 3 + 4) * sizeof(uint32_t);
    static constexpr uint32_t kOverflowHardwareArgsOffset = kLateHzbArgumentsOffset + 3 * sizeof(uint32_t);
    Buffer& queueBuffer() const { return *buffers_[0]; }
    Buffer& pixelBuffer() const { return *buffers_[1]; }
    uint32_t width() const { return push_.width; }
    uint32_t height() const { return push_.height; }
    static constexpr uint32_t pipelineUserPushDataSize() { return sizeof(Push); }

private:
    Result<> clearSoftwareBuffers(CommandBuffer& commands, bool emitPreBarrier = true, bool emitPostBarrier = true);
    [[nodiscard]] Result<> prepareClusterCandidates(CommandBuffer& commands);
    struct Push {
        uint32_t queueBuffer = 0;
        uint32_t pixelBuffer = 0;
        uint32_t argumentsBuffer = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t capacity = 0;
        float maxPixels = 8.0f;
        uint32_t skipEmptyLateRaster = 0;
        uint32_t subpixelBits = 8;
        uint32_t clusterBuffer = 0;
        uint32_t clusterArgumentsBuffer = 0;
        uint32_t clusterCapacity = 1;
        uint32_t producerPixelBuffer = 0;
        uint32_t inputClusterCount = 0;
        uint32_t streamMode = 0;
    } push_;
    std::array<std::unique_ptr<Buffer>, 3> buffers_;
    std::shared_ptr<ResourceRegistry> registry_;
    std::array<ResourceLease, 5> resources_;
    std::array<std::unique_ptr<ShaderModule>, 5> shaders_;
    std::array<std::unique_ptr<ComputePipeline>, 3> compute_;
    std::unique_ptr<GraphicsPipeline> resolve_;
    std::unique_ptr<GraphicsPipeline> resolveUnconditional_;
    std::unique_ptr<Buffer> workloadBuffer_;
    std::unique_ptr<Buffer> clusterBuffer_;
    std::unique_ptr<Buffer> clusterArguments_;
    std::unique_ptr<Buffer> candidateArguments_;
    bool compactCandidates_ = false;
    std::array<std::unique_ptr<ShaderModule>, 4> clusterShaders_;
    std::array<std::unique_ptr<ComputePipeline>, 4> clusterPipelines_;
    bool clusterInitialized_ = false;
    bool initialized_ = false;
    bool deferredSoftwareClearBarrier_ = false;
};

} // namespace metallic::render
