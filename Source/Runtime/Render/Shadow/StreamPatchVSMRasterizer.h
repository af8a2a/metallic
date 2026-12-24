#pragma once

#include "Runtime/Render/Core/StreamSkinningParameters.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "../../../../Shaders/Interop/StreamPatchSplit.h"

#include <cstdint>
#include <memory>
#include <string>

namespace metallic::render {

class ResourceRegistry;

struct VirtualShadowMapAdaptivePatchCasters {
    Buffer* candidates = nullptr;
    Buffer* instances = nullptr;
    Buffer* pages = nullptr;
    Buffer* pageTable = nullptr;
    Buffer* tessellation = nullptr;
    StreamSkinningBindingView skinning{};
    uint32_t candidateCount = 0u;
    uint32_t pageWordCount = 0u;
    uint32_t maxSplitDepth = 4u;
    uint32_t maxFactor = 8u;
    float targetShadowTexels = 4.0f;

    bool valid() const noexcept
    {
        return candidates != nullptr && instances != nullptr && pages != nullptr &&
            pageTable != nullptr && tessellation != nullptr &&
            candidateCount > 0u && pageWordCount > 0u;
    }
};

struct StreamPatchVSMInputs {
    VirtualShadowMapAdaptivePatchCasters patches;
    Buffer* projections = nullptr;
    Buffer* pages = nullptr;
    uint32_t clipmapCount = 0u;
    uint32_t physicalPagesX = 0u;
    uint32_t physicalPagesY = 0u;
    uint32_t physicalPageCount = 0u;
    uint32_t pageSize = 0u;
    uint32_t totalPages = 0u;
    uint32_t dirtyBitMask = 2u; // bit 1 = dynamic dirty, bit 3 = static dirty
    bool sharedPhysicalPool = false;
};

// GPU Adaptive Displaced Patch shadow caster for VirtualShadowMaps (Option 6 Phase 3).
// Stage 1 (recordBuildWork, Compute): runs per-patch Cone Displacement Bounds +
//   dirty-page culling + texel-adaptive dyadic splitting into StreamPatchVSMWorkItem.
// Stage 2 (recordDraw, Mesh+Fragment): merges displaced depth directly into VSM's
//   active D32_SFLOAT physical atlas via hardware CompareOp::GreaterEqual.
class StreamPatchVSMRasterizer {
public:
    StreamPatchVSMRasterizer();
    ~StreamPatchVSMRasterizer();

    StreamPatchVSMRasterizer(const StreamPatchVSMRasterizer&) = delete;
    StreamPatchVSMRasterizer& operator=(const StreamPatchVSMRasterizer&) = delete;

    Result<> initialize(
        Device& device,
        std::shared_ptr<ResourceRegistry> registry,
        bool sharedPhysicalPool,
        uint32_t maxWorkItems,
        std::string& log);

    Result<> recordBuildWork(
        CommandBuffer& commands,
        const StreamPatchVSMInputs& inputs,
        std::string& log);

    Result<> recordDraw(
        CommandBuffer& commands,
        const StreamPatchVSMInputs& inputs,
        std::string& log);

    Buffer* statsBuffer() const;
    Buffer* drawIndirectBuffer() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
