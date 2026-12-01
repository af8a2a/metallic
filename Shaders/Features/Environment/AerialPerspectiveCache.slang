module AerialPerspectiveCache;

import Atmosphere;
import VirtualShadowMapWorld;
using Metallic;
using Metallic.Shadow;

// The first three words are VkDispatchIndirectCommand. The remaining words
// describe the LUT and the last consumed VSM snapshot of each celestial light.
[shader("compute")]
[numthreads(1, 1, 1)]
void aerialPerspectiveCacheMain(uniform AerialPerspectiveCacheParams params)
{
    RWByteAddressBuffer state = resolveUniform(ResourceHandle<RWByteAddressBuffer>(params.state));
    uint lightMask = params.groupsAndLightMask.w;
    bool reuse = false;
    uint4 cachedShadows = uint4(0u);
    if (params.hasHistory != 0u) {
        reuse = state.Load(12u) == lightMask && all(state.Load4(16u) == params.environmentAndOutput);
        if (reuse) { cachedShadows = state.Load4(32u); }
    }

    uint4 currentShadows = uint4(0u);
    bool cacheable = true;
    WorldShadowFaces faces;
    faces.index = params.worldShadowFaces;
    [unroll]
    for (uint slot = 0u; slot < 2u; ++slot) {
        if ((lightMask & (1u << slot)) == 0u) { continue; }
        VirtualShadowMapWorldFace face = getDirectionalWorldShadowFace(faces, slot);
        uint2 token = uint2(face.snapshotTokenLow, face.snapshotTokenHigh);
        currentShadows[slot * 2u] = token.x;
        currentShadows[slot * 2u + 1u] = token.y;
        uint2 cachedToken = uint2(cachedShadows[slot * 2u], cachedShadows[slot * 2u + 1u]);
        if (face.pageSize == 0u) {
            reuse = reuse && all(cachedToken == 0u);
            continue;
        }

        let statistics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(face.statistics));
        if (all(token == 0u) || statistics[5u] != 0u) {
            cacheable = false;
            reuse = false;
            continue;
        }
        if (reuse && any(token != cachedToken)) {
            uint2 previous = uint2(face.previousSnapshotTokenLow, face.previousSnapshotTokenHigh);
            reuse = any(previous != 0u) && all(previous == cachedToken);
            if (reuse) {
                let diagnostics = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(face.cacheDiagnostics));
                reuse = diagnostics[kVSMWorldMappingChanged] == 0u;
            }
        }
    }

    state.Store3(0u, reuse ? uint3(0u) : params.groupsAndLightMask.xyz);
    state.Store(12u, cacheable ? lightMask : 0xffffffffu);
    state.Store4(16u, params.environmentAndOutput);
    state.Store4(32u, currentShadows);
}
