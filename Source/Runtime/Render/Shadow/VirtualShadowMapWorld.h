#pragma once

#ifdef __cplusplus
#include <cstdint>
namespace metallic::render {
#define VSM_WORLD_PUBLIC
#else
#define VSM_WORLD_PUBLIC public
#endif

// Six canonical faces per source slot. Slots 0/1 are celestial, followed by
// the GPUScene local light slots. A zero pageSize denotes an unpublished face.
VSM_WORLD_PUBLIC struct VirtualShadowMapWorldFace
{
    uint32_t atlas, pages, projections, statistics;
    uint32_t physicalPagesX, clipmapCount, pageSize, physicalPagesY;
    uint32_t validReceiverMaskByteOffset; // Zero for complete pages, otherwise the fine-page 8x8 subtile masks.
    uint32_t cacheDiagnostics;
    uint32_t snapshotTokenLow, snapshotTokenHigh;
    uint32_t previousSnapshotTokenLow, previousSnapshotTokenHigh; // Zero when this recording cannot certify reuse.
};

// Private diagnostic word set when the sampled mapping or composite depth may have changed.
VSM_WORLD_PUBLIC static const uint32_t kVSMWorldMappingChanged = 46u;

#ifdef __cplusplus
static_assert(sizeof(VirtualShadowMapWorldFace) == 56);
} // namespace metallic::render
#endif
#undef VSM_WORLD_PUBLIC
