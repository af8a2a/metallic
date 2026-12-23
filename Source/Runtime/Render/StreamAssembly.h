#pragma once

#include "Runtime/Render/Core/StreamAssemblyParameters.h"
#include "Runtime/Render/Core/StreamSkinningParameters.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace metallic::scene {
class MeshletStreamAsset;
}

namespace metallic::render {

// ============================================================================
// StreamAssemblyRuntime — Nanite-style Hierarchical Part Instancing Manager
// ============================================================================
// Manages shared Assembly descriptors, per-part local transforms & rigid bone
// influences, and a 3-slot ring buffer of top-level Assembly instances.
// Reuses StreamSkinningRuntime's bone palette buffer (or an optional standalone
// bone ring) so rigid-skinned foliage branches / modular parts share exact
// skeleton palettes with zero per-vertex weight overhead.
class StreamAssemblyRuntime {
public:
    static constexpr uint32_t kRingSlots = 3u;

    StreamAssemblyRuntime() = default;
    ~StreamAssemblyRuntime() = default;

    StreamAssemblyRuntime(const StreamAssemblyRuntime&) = delete;
    StreamAssemblyRuntime& operator=(const StreamAssemblyRuntime&) = delete;

    // Uploads immutable Assembly descriptors, shared Part placements, and optional multi-bone influences.
    Result<> setDefinitions(
        Device& device,
        std::span<const StreamAssemblyDescriptor> assemblies,
        std::span<const StreamAssemblyPartPlacement> parts,
        std::span<const StreamAssemblyBoneInfluence> boneInfluences,
        std::string& log);

    // One-shot loader that hydrates baked Nanite Assemblies directly from a cooked .meshstream.bin
    // and maps templateInstanceIndex -> live GPUScene instance index.
    Result<> loadFromAsset(
        Device& device,
        const scene::MeshletStreamAsset& asset,
        std::span<const uint32_t> gpuSceneInstanceMapping,
        std::string& log);

    // Refreshes templateGpuSceneInstanceIndex when GPUScene instance mapping changes (no-op if unchanged).
    Result<> updateTemplateGpuSceneMapping(
        std::span<const uint32_t> gpuSceneInstanceMapping,
        std::string& log);

    // Allocates the 3-slot host-upload ring buffer for top-level Assembly instances.
    Result<> initializeInstances(
        Device& device,
        uint32_t maxInstances,
        std::string& log);

    // Advances the instance ring slot and copies current transforms -> previous transforms
    // for exact temporal Motion Vectors across frames.
    void beginFrame(bool resetHistory = false);

    // Updates a single top-level Assembly instance (column-major world0..3 basis).
    Result<> setInstance(
        uint32_t slot,
        uint32_t assemblyIndex,
        uint32_t templateInstanceIndex,
        uint32_t templateGpuSceneInstanceIndex,
        const float (&world0)[4],
        const float (&world1)[4],
        const float (&world2)[4],
        const float (&world3)[4],
        bool visible = true);

    // Attaches skeletal bone palette slice (from StreamSkinningRuntime) to an Assembly instance.
    Result<> setInstanceSkinning(
        uint32_t slot,
        uint32_t boneCount,
        uint32_t currBoneOffset,
        uint32_t prevBoneOffset);

    // Attaches procedural wind sway parameters to an Assembly instance.
    Result<> setInstanceWind(
        uint32_t slot,
        float windPhase,
        float prevWindPhase,
        float windStrength);

    // Binds the shared StreamSkinningBone buffer used by skinned Assembly parts.
    void setSkinBonesBuffer(Buffer* bonesBuffer, uint32_t boneCount);

    // Flushes the current ring slot of StreamAssemblyInstance headers to GPU-visible memory.
    Result<> upload(std::string& log);

    StreamAssemblyBindingView bindingView() const;
    bool initialized() const { return maxInstances_ > 0u && assemblyCount_ > 0u && partCount_ > 0u; }
    uint32_t activeInstanceCount() const { return activeInstanceCount_; }
    uint64_t revision() const { return uploadRevision_; }

    void clear();

private:
    Result<> rebuildSlotTable(std::string& log);

    Device* device_ = nullptr;
    std::unique_ptr<Buffer> assembliesBuffer_;
    std::unique_ptr<Buffer> partsBuffer_;
    std::unique_ptr<Buffer> boneInfluencesBuffer_;
    std::unique_ptr<Buffer> slotsBuffer_;
    std::array<std::unique_ptr<Buffer>, kRingSlots> instancesRing_{};
    Buffer* skinBonesBuffer_ = nullptr;
    uint32_t skinBoneCount_ = 0u;

    uint32_t assemblyCount_ = 0u;
    uint32_t partCount_ = 0u;
    uint32_t boneInfluenceCount_ = 0u;
    uint32_t maxInstances_ = 0u;
    uint32_t activeInstanceCount_ = 0u;
    uint32_t slotCount_ = 0u;
    uint32_t slotCapacity_ = 0u;
    uint32_t ringSlot_ = 0u;
    bool hasPreviousFrame_ = false;
    uint64_t uploadRevision_ = 0u;
    uint64_t topologyRevision_ = 0u;

    std::vector<StreamAssemblyDescriptor> cpuAssemblies_;
    std::vector<StreamAssemblyPartPlacement> cpuParts_;
    std::vector<StreamAssemblyInstance> cpuInstances_;
    std::vector<StreamAssemblyInstanceSlot> cpuSlots_;
    std::vector<StreamAssemblyShadowSlot> cpuShadowSlots_;
    std::vector<uint8_t> hadPreviousMask_;
};

// Helper: build a 3x4 row-major affine matrix from translation + axis-angle + uniform scale.
void makeStreamAssemblyPartTransform(
    float tx, float ty, float tz,
    float axisX, float axisY, float axisZ,
    float angleRadians,
    float scale,
    float (&outRow0)[4],
    float (&outRow1)[4],
    float (&outRow2)[4]);

} // namespace metallic::render
