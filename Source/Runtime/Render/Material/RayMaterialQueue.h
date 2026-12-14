#pragma once
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Material/MaterialRuntime.h"
#include <array>
#include <string>

namespace metallic::render {
// Executable slots are dense, generation-local IDs for FULL program keys.
// Parameter offsets/values and closure family never participate in grouping.
struct RayMaterialProgramTable
{
    std::vector<MaterialProgramKey> programs;
    std::vector<uint32_t> materialPrograms;
};
RayMaterialProgramTable buildRayMaterialProgramTable(std::span<const MaterialProgramKey> keys);

struct RayMaterialHitKey
{
    uint32_t materialIndex, pathIndex, generationLo, generationHi;
};
struct RayMaterialBin
{
    uint32_t offset, count, attempted, overflow;
};
// Frame-level diagnostic summary aggregated across every RayMaterialQueue::classify()
// dispatch within a frame. Any nonzero invalid/stale/overflow count marks the frame
// failed without emitting partial output so callers fail + diagnose or retry a full frame.
struct RayMaterialQueueFrameStatus
{
    uint32_t misses = 0;
    uint32_t invalid = 0;
    uint32_t stale = 0;
    uint32_t overflow = 0;
    uint32_t totalAccepted = 0;
    uint32_t maxAttempted = 0;
    uint32_t capacity = 0;
    uint32_t firstErrorBounce = 0xffffffffu;
    uint32_t generationLo = 0;
    uint32_t generationHi = 0;
    uint32_t executed = 0;
    uint32_t validatedByHost = 0;
};
// status: misses, invalid material/program, stale generation, dropped capacity.
// indices point back to original hit records: scattering/RNG state is not copied
// into slot order. A consumer must reject/retry work if any error count is nonzero.
struct RayMaterialQueueParameters
{
    GPUBufferSpan hits, materialPrograms, bins, indices, cursors, status;
    uint32_t hitCount, materialCount, programCount, capacity, generationLo, generationHi;
};
inline constexpr uint64_t kRayMaterialQueueABI = 0x5241594d41540001ull;
static_assert(sizeof(RayMaterialHitKey) == 16 && sizeof(RayMaterialBin) == 16);
static_assert(sizeof(RayMaterialQueueFrameStatus) == 48);
static_assert(sizeof(RayMaterialQueueParameters) == 96);

Result<> validateRayMaterialQueueStatus(const RayMaterialQueueFrameStatus& status, uint64_t generation,
                                        std::string& diagnostic);
Result<> readAndValidateRayMaterialQueueStatus(Buffer& statusBuffer, RayMaterialQueueFrameStatus& outStatus,
                                               std::string& diagnostic, bool markValidated = true);

// Bounded ray-hit classifier primitive consumed by ScenePathTracePass when
// rayMaterialQueue=true (default false; ordinary renderer policy is unchanged).
// Caller owns all graph/frame buffers and retains the matching material generation
// until completion. Encode/classify only after hit producers have finished.
class RayMaterialQueue
{
public:
    Result<> initialize(Device& device, std::string& log);
    bool valid() const;
    void clear();
    Result<> classify(CommandBuffer& commands, ParameterWriter& writer, Buffer& hits, Buffer& materialPrograms,
                      Buffer& bins, Buffer& indices, Buffer& cursors, Buffer& status, uint32_t hitCount,
                      uint32_t materialCount, uint32_t programCount, uint32_t capacity, uint64_t generation);

private:
    std::array<ComputeKernel, 4> kernels_;
};
} // namespace metallic::render
