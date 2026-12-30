#language slang 2026
module VirtualShadowMapStreamCandidates;

import ShaderCore;
import VirtualShadowMapGeometry;

using Metallic;
using Metallic.Shadow;

struct StreamCandidatePreparePush
{
    uint geometry, outBounds, outLocators, candidateCount, candidateBase;
};

struct StreamCandidateGatePush
{
    uint stateBuffer;      // RWStructuredBuffer<uint>: [0..2]=VkDispatchIndirectCommand, [3]=preparedSerial
    uint statisticsBuffer; // StructuredBuffer<uint> (0xffffffffu => unconditionally dirty)
    uint pagesBuffer;      // StructuredBuffer<uint4>
    uint coarsePage;
    uint dirtyBitMask;
    uint requiredSerial;
    uint groupsX;
    uint resetArgs;        // 1 on first face in batch, 0 on subsequent faces
};

[shader("compute")]
[numthreads(1, 1, 1)]
void vsmGateStreamCandidatesMain(uniform StreamCandidateGatePush push)
{
    RWStructuredBuffer<uint> state =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.stateBuffer));
    if (push.resetArgs != 0u) {
        state[0] = 0u;
        state[1] = 1u;
        state[2] = 1u;
    }
    if (state[3] == push.requiredSerial) { return; }
    bool dirty = push.statisticsBuffer == 0xffffffffu;
    if (!dirty) {
        StructuredBuffer<uint> stats =
            resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.statisticsBuffer));
        if (stats[16] != 0u) {
            dirty = true;
        } else if (push.pagesBuffer != 0xffffffffu) {
            StructuredBuffer<uint4> pages =
                resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(push.pagesBuffer));
            uint4 entry = pages[push.coarsePage];
            if ((entry.y & 2u) != 0u && (entry.w & push.dirtyBitMask) != 0u) {
                dirty = true;
            }
        }
    }
    if (dirty) {
        state[0] = push.groupsX;
        state[1] = 1u;
        state[2] = 1u;
        state[3] = push.requiredSerial;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void vsmPrepareStreamCandidatesMain(uint3 id : SV_DispatchThreadID, uniform StreamCandidatePreparePush push)
{
    uint candidateIndex = push.candidateBase + id.x;
    if (candidateIndex >= push.candidateCount) { return; }
    RWStructuredBuffer<VirtualShadowMapCasterClusterBounds> outBounds =
        resolveUniform(ResourceHandle<RWStructuredBuffer<VirtualShadowMapCasterClusterBounds>>(push.outBounds));
    RWStructuredBuffer<VirtualShadowMapStreamTriangleLocator> outLocators =
        resolveUniform(ResourceHandle<RWStructuredBuffer<VirtualShadowMapStreamTriangleLocator>>(push.outLocators));
    prepareVirtualShadowMapStreamCandidate(push.geometry, candidateIndex, outBounds, outLocators);
}
