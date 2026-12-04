#language slang 2026
module TerrainCliffNoise;

// The 3D Cycles Noise Texture fBm used by the Ancient Rift Valley preview.
// Adapted from Blender v4.5.3: intern/cycles/{util/hash.h,kernel/svm/{noise,fractal_noise,noisetex}.h}.
// See Shaders/Licenses/BlenderCycles.txt for attribution and license terms.
namespace Metallic.TerrainCliff
{
internal uint rotateLeft(uint value, uint bits)
{
    return (value << bits) | (value >> (32u - bits));
}

internal uint hashFinal(uint a, uint b, uint c)
{
    c ^= b;
    c -= rotateLeft(b, 14u);
    a ^= c;
    a -= rotateLeft(c, 11u);
    b ^= a;
    b -= rotateLeft(a, 25u);
    c ^= b;
    c -= rotateLeft(b, 16u);
    a ^= c;
    a -= rotateLeft(c, 4u);
    b ^= a;
    b -= rotateLeft(a, 14u);
    c ^= b;
    c -= rotateLeft(b, 24u);
    return c;
}

// Exact precomputed values of randomFloat3Offset(3.0) and randomFloat3Offset(4.0).
internal static const float3 kCliffNoiseOffset3 = float3(165.445278f, 162.768214f, 193.408404f);
internal static const float3 kCliffNoiseOffset4 = float3(155.580915f, 177.154631f, 138.140035f);

internal float3 fade3(float3 t)
{
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

internal float grad3(uint hash, float x, float y, float z)
{
    uint h = hash & 15u;
    float u = h < 8u ? x : y;
    float vt = ((h == 12u) || (h == 14u)) ? x : z;
    float v = h < 4u ? y : vt;
    return ((h & 1u) != 0u ? -u : u) + ((h & 2u) != 0u ? -v : v);
}

internal float triMix(float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7,
    float x, float y, float z)
{
    return lerp(
        lerp(lerp(v0, v1, x), lerp(v2, v3, x), y),
        lerp(lerp(v4, v5, x), lerp(v6, v7, x), y),
        z);
}

internal float perlin3D(float3 p)
{
    if (any(abs(p) >= float3(100000.0))) {
        const float3 precisionCorrection = 0.5 * float3(abs(p) >= float3(1000000.0));
        p = fmod(p, float3(100000.0)) + precisionCorrection;
    }
    float3 cell = floor(p);
    uint3 lattice = asuint(int3(cell));
    const uint initial = 0xdeadbeefu + (3u << 2u) + 13u;
    uint x0 = initial + lattice.x;
    uint y0 = initial + lattice.y;
    uint z0 = initial + lattice.z;
    uint x1 = x0 + 1u;
    uint y1 = y0 + 1u;
    uint z1 = z0 + 1u;
    float3 f = p - cell;
    float fx = f.x;
    float fy = f.y;
    float fz = f.z;
    float fx1 = fx - 1.0;
    float fy1 = fy - 1.0;
    float fz1 = fz - 1.0;
    float3 w = fade3(f);
    return triMix(grad3(hashFinal(x0, y0, z0), fx, fy, fz),
        grad3(hashFinal(x1, y0, z0), fx1, fy, fz),
        grad3(hashFinal(x0, y1, z0), fx, fy1, fz),
        grad3(hashFinal(x1, y1, z0), fx1, fy1, fz),
        grad3(hashFinal(x0, y0, z1), fx, fy, fz1),
        grad3(hashFinal(x1, y0, z1), fx1, fy, fz1),
        grad3(hashFinal(x0, y1, z1), fx, fy1, fz1),
        grad3(hashFinal(x1, y1, z1), fx1, fy1, fz1),
        w.x, w.y, w.z);
}

internal float normalizedFbm(float3 p, uint detail, float roughness, float invMaxAmp)
{
    float fscale = 1.0f;
    float amp = 1.0f;
    float sum = 0.0f;
    for (uint i = 0u; i <= detail; ++i) {
        sum += perlin3D(fscale * p) * amp;
        amp *= roughness;
        fscale *= 2.0f;
    }
    return sum * (0.4910f * invMaxAmp) + 0.5f;
}

internal float3 noiseColor(float3 p)
{
    const float invMaxAmp3 = 1.0f / (1.0f + 0.63f + 0.63f * 0.63f);
    const float3 offsets[3] = {float3(0.0f), kCliffNoiseOffset3, kCliffNoiseOffset4};
    float3 result = float3(0.0f);
    [loop]
    for (uint ch = 0u; ch < 3u; ++ch) {
        result[ch] = normalizedFbm(p + offsets[ch], 2u, 0.63f, invMaxAmp3);
    }
    return result;
}

public float4 cliffPhaseAndTint(float3 position)
{
    const float invMaxAmp3 = 1.0f / (1.0f + 0.63f + 0.63f * 0.63f);
    const float invMaxAmp4 = 1.0f / 1.875f;
    const float3 offsets[3] = {float3(0.0f), kCliffNoiseOffset3, kCliffNoiseOffset4};
    float3 phase = float3(0.0f);
    float tint = 0.71f;
    [loop]
    for (uint task = 0u; task < 7u; ++task) {
        const bool isTint = task == 6u;
        const uint band = task / 3u;
        const uint ch = task - band * 3u;
        const float scale = isTint ? 0.023f : (band == 0u ? 0.032f : 0.093f);
        const float3 offset = isTint ? float3(0.0f) : offsets[ch];
        const float val = normalizedFbm(position * scale + offset,
            isTint ? 3u : 2u, isTint ? 0.5f : 0.63f, isTint ? invMaxAmp4 : invMaxAmp3);
        if (isTint) {
            tint = 0.71f + 0.59f * val;
        } else {
            phase[ch] += (val - 0.5f) * (band == 0u ? 1.15f : 0.42f);
        }
    }
    return float4(phase, tint);
}

public float3 cliffTexturePhase(float3 position)
{
    const float scales[2] = {0.032f, 0.093f};
    const float weights[2] = {1.15f, 0.42f};
    float3 phase = float3(0.0f);
    [loop]
    for (uint band = 0u; band < 2u; ++band) {
        phase += (noiseColor(position * scales[band]) - 0.5f) * weights[band];
    }
    return phase;
}

public float cliffTint(float3 position)
{
    const float invMaxAmp4 = 1.0f / 1.875f;
    return 0.71f + 0.59f * normalizedFbm(position * 0.023f, 3u, 0.5f, invMaxAmp4);
}
} // namespace Metallic.TerrainCliff
