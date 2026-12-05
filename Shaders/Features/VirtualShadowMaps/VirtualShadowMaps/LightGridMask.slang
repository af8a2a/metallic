// Shared VSM light-grid helper included by VsmMark, VsmProject, and VirtualShadowMaps.

#ifndef VSM_LIGHT_GRID_PROJECTION
#define VSM_LIGHT_GRID_PROJECTION 0
#endif

#if VSM_LIGHT_GRID_PROJECTION
uint2 vsmGridLocalLightMask(uint2 pixel, float linearDepth, bool valid,
    VirtualShadowMapProjectionGrid context, out uint candidatesCount, out uint fallback)
{
    uint2 mask = uint2(0u);
    candidatesCount = 0u;
    fallback = 0u;
    if (!valid) { return mask; }
    ClusterLightGridParams grid = resolveUniform(ResourceHandle<StructuredBuffer<ClusterLightGridParams>>(context.parameters))[0];
    StructuredBuffer<ClusterLightGridCell> cells = resolveUniform(ResourceHandle<StructuredBuffer<ClusterLightGridCell>>(context.cells));
    StructuredBuffer<uint> indices = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.lightIndices));
    StructuredBuffer<uint> candidates = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(context.candidates));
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
    return mask & uint2(context.admittedLow, context.admittedHigh);
}
#endif
