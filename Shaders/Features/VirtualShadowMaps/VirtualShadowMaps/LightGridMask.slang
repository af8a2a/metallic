// Shared VSM light-grid helper included by VsmMark, VsmProject, and VirtualShadowMaps.

#include "PermutationDefaults.slang"

#if VSM_LIGHT_GRID_PROJECTION
uint2 vsmGridLocalLightMask(uint2 pixel, float linearDepth, bool valid,
    StructuredBuffer<VirtualShadowMapProjectionGrid> contexts, out uint candidatesCount, out uint fallback)
{
    uint2 mask = uint2(0u);
    candidatesCount = 0u;
    fallback = 0u;
    if (!valid) { return mask; }
    // Read only the 6 uniform header words directly from the buffer instead of
    // copying the 544-byte VirtualShadowMapProjectionGrid (including jobs[64])
    // onto each thread's local stack / register file.
    uint paramsHandle = contexts[0].parameters;
    uint cellsHandle = contexts[0].cells;
    uint indicesHandle = contexts[0].lightIndices;
    uint candidatesHandle = contexts[0].candidates;
    uint2 admitted = uint2(contexts[0].admittedLow, contexts[0].admittedHigh);
    ClusterLightGridParams grid = resolveUniform(ResourceHandle<StructuredBuffer<ClusterLightGridParams>>(paramsHandle))[0];
    StructuredBuffer<ClusterLightGridCell> cells = resolveUniform(ResourceHandle<StructuredBuffer<ClusterLightGridCell>>(cellsHandle));
    StructuredBuffer<uint> indices = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(indicesHandle));
    StructuredBuffer<uint> candidates = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(candidatesHandle));
    ClusterLightGridLookup lookup = clusterLightGridLookup(grid, cells, pixel, linearDepth);
    fallback = lookup.fallback;
    uint count = lookup.count + clusterLightGridGlobalLightCount(grid);
    for (uint i = 0u; i < count; ++i) {
        uint source = i < lookup.count ? clusterLightGridLocalLightIndex(lookup, indices, candidates, i) :
            clusterLightGridGlobalLightIndex(grid, candidates, i - lookup.count);
        // Only punctual source slots map to VSM jobs (up to 62 plus Sun/Moon).
        if (source >= grid.counts.y) { continue; }
        ++candidatesCount;
        mask[source >> 5u] |= 1u << (source & 31u);
    }
    return mask & admitted;
}
#endif
