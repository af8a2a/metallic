#pragma once

#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Streamer/Ktx2Texture.h"
#include "Runtime/Render/Streamer/TextureStreamingResources.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#include "Runtime/Scene/Scene.h"

#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/Material/MaterialRuntime.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace metallic::render {

struct SceneTextureStats {
    TextureUploadProfile lastUpload;
    uint32_t logicalTextureCount = 0, ktxImageCount = 0, mimeMismatchCount = 0;
    uint32_t residentImageCount = 0, selectedMaxDimension = 0;
    uint32_t maskImageCount = 0, maskMaxDimension = 0;
    uint64_t budgetBytes = 0, plannedPayloadBytes = 0, plannedAllocationBytes = 0;
    uint64_t residentPayloadBytes = 0, residentAllocationBytes = 0, peakStagingBytes = 0;
    uint64_t configuredBudgetBytes = 0, sharedAvailableBytes = 0;
    uint64_t plannedHeapOverheadBytes = 0;
    bool streamingEnabled = false;
    uint32_t refinedImages = 0, requestedImages = 0, pendingImages = 0;
    uint64_t upgrades = 0, downgrades = 0, budgetDeferrals = 0, feedbackFrames = 0;
    uint64_t feedbackTotalHits = 0;
    uint64_t pendingAllocationBytes = 0, retiredAllocationBytes = 0, peakLiveAllocationBytes = 0;
    uint64_t streamingUploadBytes = 0, maxRequestLatencyFrames = 0;
};

struct TextureFeedbackWaveHistogramStats {
    static constexpr uint32_t kBucketCount = 64u;
    static constexpr uint32_t kWordCount = 4u + 2u * kBucketCount;
    bool enabled = false;
    uint32_t subgroupSize = 0;
    uint64_t capturedFrames = 0;
    uint64_t waveCalls = 0;
    uint64_t laneCalls = 0;
    uint64_t waveIterations = 0;
    std::array<uint64_t, kBucketCount> distinctKeyWaves{};
    std::array<uint64_t, kBucketCount> activeLaneWaves{};
};

struct SceneTextureLoadTiming {
    std::string path;
    double totalMs = 0, openMs = 0, readMs = 0, decodeMs = 0;
    double imageCreateMs = 0, stagingMs = 0, copyMs = 0, flushMs = 0;
};

struct SceneUploadStats {
    uint64_t submittedBatches = 0;
    uint64_t completedBatches = 0;
    uint64_t submittedBytes = 0;
    uint64_t submittedRegions = 0;
    uint64_t textureCopyCommands = 0;
    uint64_t textureCopyRegions = 0;
    uint64_t barrierCommands = 0;
    uint32_t inFlightBatches = 0;
    uint32_t peakInFlightBatches = 0;
    uint32_t createdBatchSlots = 0;
    uint64_t reusedBatches = 0;
    uint32_t configuredBatchRegionLimit = 128;
    uint64_t configuredBatchByteLimit = 64ull * 1024ull * 1024ull;
    bool mergedMipCopies = true;
    Ktx2ReadStats ktx;
    Ktx2PrefetchStats prefetch;
    double decodeWaitMs = 0;
    double textureHeaderMs = 0, texturePlanMs = 0, textureBuildMs = 0;
    double imageCreateMs = 0, stagingMs = 0, stagingCopyMs = 0, stagingFlushMs = 0;
    double commandSetupMs = 0, recordMs = 0, copySubmitMs = 0, acquireSubmitMs = 0;
    double backpressureMs = 0, finalWaitMs = 0, textureWallMs = 0;
    double firstBatchSubmitToReadyMs = 0, maxPumpStepMs = 0;
    // Host-observed latency from successful submit to the first completion poll.
    // Includes scheduling/polling delay; these are NOT GPU execution timestamps.
    double copyCompletionObservedMs = 0, acquireCompletionObservedMs = 0;
    double copyCompletionP50Ms = 0, copyCompletionP95Ms = 0;
    double acquireCompletionP50Ms = 0, acquireCompletionP95Ms = 0;
    double maxCopyCompletionObservedMs = 0, maxAcquireCompletionObservedMs = 0;
    uint64_t copyCompletionSamples = 0, acquireCompletionSamples = 0;
    std::vector<SceneTextureLoadTiming> slowestTextures;
};

struct ComputeSampledImageSnapshot;

class ScenePathTraceResources final {
public:
    ScenePathTraceResources();
    ~ScenePathTraceResources();

    ScenePathTraceResources(ScenePathTraceResources&&) noexcept;
    ScenePathTraceResources& operator=(ScenePathTraceResources&&) noexcept;

    ScenePathTraceResources(const ScenePathTraceResources&) = default;
    ScenePathTraceResources& operator=(const ScenePathTraceResources&) = default;

    Result<> prepare(
        Device& device,
        Queue& graphicsQueue,
        const RenderGraphProperties& properties,
        const scene::Scene* runtimeScene,
        std::string& log);
    Result<> beginPrepareAsync(
        Device& device,
        Queue& graphicsQueue,
        const RenderGraphProperties& properties,
        const scene::Scene& runtimeScene,
        std::string& log);
    [[nodiscard]] Result<bool> pumpPrepareAsync(
        double budgetMilliseconds,
        scene::SceneLoadProgress& progress,
        std::string& log);
    bool preparing() const;
    Result<> syncRuntimeScene(const scene::Scene* runtimeScene, std::string& log,
        MaterialBufferAllocator materialAllocator = nullptr);
    Result<> uploadMaterialTextures(CommandBuffer& commandBuffer);
    // Called before consumers with a frame context; repeat calls in the same
    // frame share one seed and demand buffer. Never waits for
    // feedback or decode. Immutable sampling metadata and two demand arrays cover
    // every material texture slot, including non-streaming textures. Metadata
    // remains valid when demand is disabled, including publication freezes.
    // freezePublication also pauses the 150 ms texture mip reveal transition.
    // captureDemand, when supplied, reports whether the successfully prepared
    // buffer accepts demand this frame. Sampling metadata is independent of it.
    Result<> beginTextureStreaming(
        CommandBuffer& commands,
        uint64_t frameIndex,
        TextureFeedbackResources& feedback,
        CPUProfileRecorder* profiler = nullptr,
        bool freezePublication = false,
        bool* captureDemand = nullptr);
    // Record once after every consumer of this frame's texture feedback. Demand
    // is accumulated in Device memory and copied asynchronously to HostReadback;
    // beginTextureStreaming consumes only completed, accepted readback commands.
    Result<> endTextureStreaming(
        CommandBuffer& commands,
        uint64_t frameIndex,
        CPUProfileRecorder* profiler = nullptr);
    bool textureUploadsReady() const;
    bool gpuWorkComplete();
    SceneUploadStats uploadStats() const;
    SceneTextureStats textureStats() const;
    TextureFeedbackWaveHistogramStats textureFeedbackWaveHistogramStats() const;
    void drainCompletedTextureFeedback();
    std::span<const uint32_t> logicalTextureIndices() const;
    SceneMaterialData::TextureInfo decalTextureInfo(int32_t logicalTexture, TextureColorMetadata colorMetadata,
        std::span<uint32_t, 2> sourceExtent) const;

    void clear();
    bool valid() const;
    uint64_t revision() const;

    const scene::Bounds& bounds() const;
    Buffer* materialBuffer() const;
    // Same published generation as materialBuffer(); no mutable parameter access.
    std::shared_ptr<const MaterialGeneration> materialGeneration() const;
    std::shared_ptr<MaterialBindingGeneration> materialBinding() const;
    const std::vector<TextureView*>& materialTextureViews() const;
    uint32_t materialTextureCount() const;
    std::shared_ptr<const ComputeSampledImageSnapshot> materialTextureSnapshot() const;
    // Changes on every immutable physical image/mip publication, including
    // reloads. Direct texture consumers do not depend on sampling-floor fades.
    uint64_t materialTexturePublicationRevision() const;
    // Source-image indexed KTX tail selection; non-KTX entries are zero.
    const std::vector<uint32_t>& materialTextureFirstMips() const;
    // Same-process identity for a publication-frozen diagnostic, including exact sampling metadata.
    std::string diagnosticTextureResidencyIdentity(uint64_t frameIndex) const;
    // Address-free published texture evidence. Caller requests this only in an
    // untimed diagnostic snapshot; immutable source files are verified separately.
    std::string diagnosticTextureSemanticIdentity(uint64_t frameIndex) const;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace metallic::render
