#pragma once

#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/ComputeResourceEncoder.h"
#include "Runtime/Render/Core/RenderFrameContext.h"

#include <array>
#include <vector>

namespace metallic::render {

inline constexpr uint32_t kMaterialClassCount = 5;
inline constexpr uint32_t kMaxMaterialProgramBins = 8192;
inline constexpr uint32_t kMaterialBinSinglePassMaxBins = 8;
inline constexpr uint32_t kMaterialBinPixelModeAutoThreshold = 64;
inline constexpr uint32_t kMaterialBinDGCAutoThreshold = 32;
inline constexpr uint32_t kMaterialTileWidth = 8;
inline constexpr uint32_t kMaterialTileHeight = 4;

enum class MaterialBinningMode : uint32_t {
    Auto = 0,            // 8x4 tile mode for <=64 bins; scalarized pixel compaction for >64 sparse bins.
    Tile = 1,            // Force 8x4 wave-tile binning.
    ScalarizedPixel = 2, // Force wave-scalarized pixel compaction (sparse >2 bins).
};

enum class MaterialDGCMode : uint32_t {
    Auto = 0, // Enable DGC when binCount >= kMaterialBinDGCAutoThreshold; smaller counts use indirect loop.
    On = 1,   // Always enable DGC when binCount >= 2 and device supports it.
    Off = 2,  // Always use ordinary indirect dispatch batches.
};

constexpr bool shouldUseMaterialBinningDGC(
    uint32_t binCount,
    MaterialDGCMode mode,
    bool deviceSupported) noexcept
{
    if (!deviceSupported || binCount < 2u || mode == MaterialDGCMode::Off) { return false; }
    if (mode == MaterialDGCMode::On) { return true; }
    return binCount >= kMaterialBinDGCAutoThreshold;
}

struct MaterialBinningDesc {
    TextureView* visibility = nullptr;
    Buffer* streamRecords = nullptr;
    Buffer* streamGroups = nullptr;
    Buffer* voxelVisibleBricks = nullptr;
    Buffer* instances = nullptr;
    Buffer* materials = nullptr;
    Buffer* shadingMaterials = nullptr;
    uint32_t shadingMaterialCount = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    // Dense active executable slots; slot zero is the background program.
    // Indexed by source MaterialInstance, never by visibility/mesh instance.
    // Empty selects the retained fixed-five-class baseline.
    std::span<const uint32_t> materialProgramBins;
    uint32_t programBinCount = 0;
    // Editable scenes select kernels and size scratch for a stable upper bound.
    // Only programBinCount active slots are exposed to shaders and dispatched.
    uint32_t programBinCapacity = 0;
    bool trustVisibilityHits = false;
    bool splitVoxelBins = false;
    MaterialBinningMode mode = MaterialBinningMode::Auto;
};

struct MaterialBinningResult {
    Buffer* bins = nullptr; // uint2 {offset, count}: tile offset/count in tile mode, pixel offset/count in pixel mode
    Buffer* tiles = nullptr; // Tile mode: uint2 {tileIndex, laneMask}; Pixel mode: uint32 packed (x | (y << 16))
    Buffer* arguments = nullptr; // three uint32 dispatch counts per bin
    uint32_t binCount = 0;
    uint32_t binCapacity = 0;
    bool pixelMode = false;
};

// Sparse Program classification with separate masks for mixed tiles and
// scalarized pixel compaction for high program counts.
// Native wave32 is required; scratch storage is retained until frame completion.
class MaterialBinning {
public:
    static bool supportsDeviceGeneratedCommands(Device& device);

    [[nodiscard]] Result<MaterialBinningResult> record(
        Device& device,
        CommandBuffer& commands,
        const MaterialBinningDesc& desc,
        std::string& log);

    // Collapses a multi-program indirect compute batch into a single GPU-compacted
    // VK_EXT_device_generated_commands ExecutionSet + Preprocess + Execute call.
    // Returns Error::Unsupported when DGC compute pipeline binding is unavailable
    // or any kernel is not indirectBindable, allowing clean fallback to indirect loops.
    [[nodiscard]] Result<> dispatchGenerated(
        Device& device,
        CommandBuffer& commands,
        const ComputeKernel& primaryKernel,
        const ComputeResourceEncoder& primaryEncoder,
        const ComputeDispatchDesc& desc,
        std::span<const ComputeIndirectDispatch> dispatches,
        std::string& log);

    void clear();

private:
    struct Allocation;
    struct DGCFrameSlot;
    ComputeKernel resetProgram_;
    // 0: tile count (mode 1), 1: scalarized pixel count (mode 4),
    // 2: scalarized pixel count + voxel/triangle split (mode 7),
    // 3: scalarized pixel count + trusted 3-bin voxel/triangle split (mode 8).
    std::array<ComputeKernel, 4> countPrograms_;
    ComputeKernel allocateProgram_;
    // 0: fixed 5-class, 1: two-pass sparse tile (>8 bins), 2: single foreground validated (2 bins),
    // 3: single foreground trusted (2 bins), 4: two-pass scalarized pixel (>64 bins),
    // 5: single-pass sparse tile (3..8 bins), 6: single-pass 3-way sparse tile voxel/triangle/mixed split (1+3*fg <= 8).
    std::array<ComputeKernel, 7> classifyPrograms_;
    // 0: tile arguments (1 group/tile), 1: scalarized pixel arguments (ceil(pixels/32) groups).
    std::array<ComputeKernel, 2> argumentsPrograms_;
    ComputeKernel dgcBuildProgram_;
    std::vector<std::shared_ptr<Allocation>> allocations_;
    std::vector<std::shared_ptr<DGCFrameSlot>> dgcSlots_;
};

} // namespace metallic::render
