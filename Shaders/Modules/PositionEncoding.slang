#language slang 2026
module PositionEncoding;

namespace Metallic {
// Experimental counterpart of Scene/PositionEncoding.h. Grid validity is a
// CPU admission contract: signed sums within +/-2^24, exponent in [-30,30].
// Consumers must share this decode for raster/RT input and inflate error bounds.
public float3 decodePosition64(uint2 packed, int3 origin, int exponent)
{
    uint3 local = uint3(packed.x & 0x1fffffu,
        ((packed.x >> 21) | (packed.y << 11)) & 0x1fffffu,
        (packed.y >> 10) & 0x1fffffu);
    int3 global = origin + int3(local);
    return float3(global) * exp2(float(exponent));
}

// Experimental literal-grid layout. The CPU has admitted the cluster and
// checked the vertex count, grid and all masks before dispatch. Offsets are
// measured in 32-bit words. The compact Z stream follows all vertex pairs.
public float3 decodeAdaptivePosition(StructuredBuffer<uint> words, uint base, uint count, uint vertex)
{
    uint masks = base + 4u;
    uint pairs = masks + ((count + 31u) >> 5u);
    uint first = pairs + vertex * 2u;
    uint2 packed = uint2(words[first], words[first + 1u]);
    uint word = vertex >> 5u;
    uint bit = 1u << (vertex & 31u);
    uint mask = words[masks + word];
    if ((mask & bit) != 0u) {
        uint rank = countbits(mask & (bit - 1u));
        for (uint i = 0u; i < word; ++i) { rank += countbits(words[masks + i]); }
        return asfloat(uint3(packed, words[pairs + count * 2u + rank]));
    }
    int3 origin = asint(uint3(words[base], words[base + 1u], words[base + 2u]));
    return decodePosition64(packed, origin, asint(words[base + 3u]));
}

// Test layout for complete, bit-exact position sections. An indexed page
// begins with cluster-local offsets in words, tagged in bit zero. Raw pages
// have no table. Their first vertex comes from the cluster record.
public float3 decodePositionSection(StructuredBuffer<uint> words, uint section, bool indexed,
    uint cluster, uint firstVertex, uint count, uint vertex)
{
    uint base = section + firstVertex * 3u;
    if (indexed) {
        uint entry = words[section + cluster];
        base = section + (entry >> 1u);
        if ((entry & 1u) != 0u) {
            return decodeAdaptivePosition(words, base, count, vertex);
        }
    }
    uint xyz = base + vertex * 3u;
    return asfloat(uint3(words[xyz], words[xyz + 1u], words[xyz + 2u]));
}
} // namespace Metallic
