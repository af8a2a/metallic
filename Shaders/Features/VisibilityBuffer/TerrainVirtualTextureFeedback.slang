#language slang 2026
module TerrainVirtualTextureFeedback;

import Core;

using Metallic;

static const uint kTerrainVTFeedbackGroupSize = 128u;
static const uint kTerrainVTFeedbackPageCount = 32u * 32u;

groupshared uint terrainVTFeedbackEntryCount;

// One group compacts the directly addressed page-count buckets to a count
// header followed by unique (page, count) records, as in Unreal VT feedback.
[shader("compute")]
[numthreads(kTerrainVTFeedbackGroupSize, 1, 1)]
void terrainVirtualTextureFeedbackCompactMain(uint lane : SV_GroupIndex)
{
    let counts = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(
        kSceneTerrainVTFeedbackOffset));
    let output = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWByteAddressBuffer>>(
        kSceneTerrainVTFeedbackReadbackOffset));
    if (lane == 0u) { terrainVTFeedbackEntryCount = 0u; }
    GroupMemoryBarrierWithGroupSync();

    for (uint page = lane; page < kTerrainVTFeedbackPageCount; page += kTerrainVTFeedbackGroupSize) {
        uint count = counts.Load(page * sizeof(uint));
        if (count != 0u) {
            uint entryIndex;
            InterlockedAdd(terrainVTFeedbackEntryCount, 1u, entryIndex);
            output.Store2((entryIndex + 1u) * sizeof(uint2), uint2(page, count));
        }
    }

    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        output.Store2(0u, uint2(terrainVTFeedbackEntryCount, 0u));
    }
}
