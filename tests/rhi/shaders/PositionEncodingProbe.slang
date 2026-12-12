#language slang 2026
module PositionEncodingProbe;

import ShaderCore;
import PositionEncoding;
using Metallic;

struct ProbePush
{
    uint source;
    uint destination;
    uint count;
    uint adaptive;
};

void storePosition(RWStructuredBuffer<uint> target, uint vertex, float3 value)
{
    uint base = vertex * 3u;
    target[base] = asuint(value.x);
    target[base + 1u] = asuint(value.y);
    target[base + 2u] = asuint(value.z);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void decodePositions(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID,
    uint lane : SV_GroupIndex, uniform ProbePush push)
{
    let words = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.source));
    let target = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.destination));
    if (push.adaptive == 2u) {
        if (group.x >= push.count) { return; }
        uint first = words[1u + 2u * group.x];
        uint count = words[2u + 2u * group.x];
        uint section = (1u + 2u * push.count + 3u) & ~3u;
        for (uint i = lane; i < count; i += 64u) {
            float3 result = decodePositionSection(words, section, words[0] != 0u, group.x, first, count, i);
            storePosition(target, first + i, result);
        }
    } else if (push.adaptive == 1u) {
        // One group per admitted cluster. Only the probe needs this dispatch table.
        if (group.x >= push.count) { return; }
        uint row = group.x * 3u;
        uint base = words[row];
        uint count = words[row + 1u];
        uint start = words[row + 2u];
        for (uint i = lane; i < count; i += 64u) {
            storePosition(target, start + i, decodeAdaptivePosition(words, base, count, i));
        }
    } else {
        // POS8GPU1 stores source XYZ, the grid, then the encoded pair.
        if (id.x >= push.count) { return; }
        uint base = id.x * 9u;
        int3 origin = asint(uint3(words[base + 3u], words[base + 4u], words[base + 5u]));
        uint2 packed = uint2(words[base + 7u], words[base + 8u]);
        storePosition(target, id.x, decodePosition64(packed, origin, asint(words[base + 6u])));
    }
}
