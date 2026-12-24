#pragma once

#include "Runtime/Render/Core/StreamSkinningParameters.h"
#include "Runtime/Render/GAPI/RHITypes.h"
#include "../../../../Shaders/Interop/StreamPatchSplit.h"

#include <cstdint>
#include <memory>
#include <string>

namespace metallic::render {

class Buffer;
class CommandBuffer;
class Device;
class ResourceRegistry;
class Texture;
class TextureView;

struct StreamPatchDiceInputs {
    Buffer* visibleRecords = nullptr;
    Buffer* activeGroups = nullptr;
    Buffer* pageBuffer = nullptr;
    Buffer* pageTable = nullptr;
    Buffer* streamParams = nullptr;
    Buffer* gpuSceneInstances = nullptr;
    Buffer* tessellationBuffer = nullptr;
    Buffer* viewConstants = nullptr;
    Buffer* visibleLeaves = nullptr;
    Buffer* splitStats = nullptr;
    Texture* visibilityTexture = nullptr;
    TextureView* visibilityView = nullptr;
    Texture* domainTexture = nullptr;
    TextureView* domainView = nullptr;
    Texture* colorTexture = nullptr;
    TextureView* colorView = nullptr;
    Texture* depthTexture = nullptr;
    TextureView* depthView = nullptr;
    StreamSkinningBindingView skinning{};
    uint32_t leafCapacity = 0u;
    uint32_t width = 0u;
    uint32_t height = 0u;
    bool latePass = false;
};

// Phase 2 Hybrid Micropoly Dice Rasterizer:
// Consumes StreamVisibleLeafPatch emitted by StreamPatchSplitter and executes:
//   - SW Micropoly Compute Dice (cooperative LDS + 64-bit atomic Z-buffer)
//   - HW Mesh Hybrid (direct drawMeshTasksIndirect, zero Task Shader)
//   - Fullscreen SW Analytical Resolve (exact perspective barycentrics + normal + SV_Depth merge)
class StreamPatchDiceRasterizer {
public:
    StreamPatchDiceRasterizer();
    ~StreamPatchDiceRasterizer();

    Result<> initialize(
        Device& device,
        std::shared_ptr<ResourceRegistry> registry,
        uint32_t leafCapacity,
        std::string& log);

    Result<> recordRasterize(
        CommandBuffer& commands,
        const StreamPatchDiceInputs& inputs,
        std::string& log);

    Buffer* statsBuffer() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
