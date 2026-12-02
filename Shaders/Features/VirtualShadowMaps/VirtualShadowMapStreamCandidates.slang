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
