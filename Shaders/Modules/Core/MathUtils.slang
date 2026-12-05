#language slang 2026
implementing ShaderCore;

namespace Metallic
{

public struct SceneTransform
{
    public float4 world0;
    public float4 world1;
    public float4 world2;
    public float4 world3;
};

public float3 safeNormalize(float3 value, float3 fallback)
{
    float lengthSquared = dot(value, value);
    return lengthSquared > 0.00000001 ? value * rsqrt(lengthSquared) : fallback;
}

public uint hash(uint value)
{
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    value ^= value >> 16;
    return value;
}

public float3 debugHashColor(uint value)
{
    uint h = hash(value);
    float3 color = float3(
        float(h & 255u),
        float((h >> 8) & 255u),
        float((h >> 16) & 255u)) / 255.0;
    return lerp(float3(0.16, 0.20, 0.26), color, 0.82);
}

} // namespace Metallic
