#language slang 2026
implementing LightingCore;

namespace Metallic.Lighting
{
public static const uint kEnvironmentFilterWidth = 256u;
public static const uint kEnvironmentFilterHeight = 128u;
public static const uint kEnvironmentFilterLayers = 8u;

public float2 environmentFilterUv(float3 direction)
{
    return float2(atan2(direction.z, direction.x) / 6.28318530718 + 0.5,
        acos(clamp(direction.y, -1.0, 1.0)) / 3.14159265359);
}

// One rounding for 2*pi*u - pi in the path tracer and the diffuse SH integral.
// A rounded intermediate product changes the longitude at some texel centers.
public float environmentLongitudeFromU(float u)
{
    const float pi = 3.14159265358979323846;
    return fma(u, 2.0 * pi, -pi);
}

// Keep the existing sampling grid for the fixed 256 x 128 specular prefilter.
public float3 environmentFilterDirection(float2 uv)
{
    float theta = uv.y * 3.14159265359;
    float phi = (uv.x - 0.5) * 6.28318530718;
    return float3(cos(phi) * sin(theta), cos(theta), sin(phi) * sin(theta));
}

internal int2 environmentFilterTexel(int2 pixel, int2 size)
{
    return int2((pixel.x % size.x + size.x) % size.x, clamp(pixel.y, 0, size.y - 1));
}

public struct EnvironmentFilterSourceInfo
{
    public uint width;
    public uint height;
    public uint levels;
    public float fHeight;
    public float latitudeStep;
    public float constSolidAngle;
    public float maxMip;
};

public EnvironmentFilterSourceInfo environmentFilterSourceInfo(Texture2D<float4> source)
{
    EnvironmentFilterSourceInfo info;
    source.GetDimensions(0, info.width, info.height, info.levels);
    info.fHeight = float(info.height);
    info.latitudeStep = 3.14159265359 / info.fHeight;
    info.constSolidAngle = (6.28318530718 / float(info.width)) * 2.0 * sin(0.5 * info.latitudeStep);
    info.maxMip = float(max(info.levels, 1u) - 1u);
    return info;
}

public float environmentFilterSourceMipLevel(EnvironmentFilterSourceInfo info, float uvY, float sampleSolidAngle)
{
    // A lat-long texel covers less solid angle near the poles. Using the local
    // row area avoids undersampling bright polar texels and keeps wrap continuity.
    float row = min(floor(uvY * info.fHeight), info.fHeight - 1.0);
    float texelSolidAngle = info.constSolidAngle * sin((row + 0.5) * info.latitudeStep);
    // Overlap adjacent quadrature footprints by one mip to suppress residual
    // aliasing from sub-texel HDR emitters at this finite sample count.
    return clamp(0.5 * log2(max(4.0 * sampleSolidAngle / max(texelSolidAngle, 1e-12), 1.0)), 0.0, info.maxMip);
}

public float3 environmentFilterSourceMipUv(
    Texture2D<float4> source,
    float2 uv,
    uint mipWidth,
    uint mipHeight,
    uint mip)
{
    float2 texel = uv * float2(mipWidth, mipHeight) - 0.5;
    int2 p = int2(floor(texel)), size = int2(mipWidth, mipHeight);
    float2 f = frac(texel);
    return lerp(lerp(source.Load(int3(environmentFilterTexel(p, size), mip)).rgb,
                     source.Load(int3(environmentFilterTexel(p + int2(1, 0), size), mip)).rgb, f.x),
                lerp(source.Load(int3(environmentFilterTexel(p + int2(0, 1), size), mip)).rgb,
                     source.Load(int3(environmentFilterTexel(p + int2(1, 1), size), mip)).rgb, f.x), f.y);
}

public float3 environmentFilterSourceMip(Texture2D<float4> source, float3 direction, uint mip)
{
    uint width, height, levels;
    source.GetDimensions(mip, width, height, levels);
    return environmentFilterSourceMipUv(source, environmentFilterUv(direction), width, height, mip);
}

public float3 environmentFilterSource(
    Texture2D<float4> source,
    EnvironmentFilterSourceInfo info,
    float3 direction,
    float sampleSolidAngle)
{
    float2 uv = environmentFilterUv(direction);
    float mip = environmentFilterSourceMipLevel(info, uv.y, sampleSolidAngle);
    uint lo = uint(floor(mip));
    uint hi = min(lo + 1u, max(info.levels, 1u) - 1u);
    float3 loValue = environmentFilterSourceMipUv(
        source, uv, max(info.width >> lo, 1u), max(info.height >> lo, 1u), lo);
    if (hi == lo) { return loValue; }
    float3 hiValue = environmentFilterSourceMipUv(
        source, uv, max(info.width >> hi, 1u), max(info.height >> hi, 1u), hi);
    return lerp(loValue, hiValue, frac(mip));
}

public float3 environmentFilterSource(Texture2D<float4> source, float3 direction, float sampleSolidAngle)
{
    return environmentFilterSource(source, environmentFilterSourceInfo(source), direction, sampleSolidAngle);
}

public float3 environmentFilterSourceHardware(
    Texture2D<float4> source,
    SamplerState linearSampler,
    EnvironmentFilterSourceInfo info,
    float3 direction,
    float sampleSolidAngle)
{
    float2 uv = environmentFilterUv(direction);
    float mip = environmentFilterSourceMipLevel(info, uv.y, sampleSolidAngle);
    return source.SampleLevel(linearSampler, uv, mip).rgb;
}

public float3 environmentFilterLayer(StructuredBuffer<float4> source, float3 direction, uint layer)
{
    int2 size = int2(kEnvironmentFilterWidth, kEnvironmentFilterHeight);
    float2 texel = environmentFilterUv(direction) * float2(size) - 0.5;
    int2 p = int2(floor(texel));
    float2 f = frac(texel);
    uint base = layer * kEnvironmentFilterWidth * kEnvironmentFilterHeight;
    int2 a = environmentFilterTexel(p, size), b = environmentFilterTexel(p + int2(1, 0), size);
    int2 c = environmentFilterTexel(p + int2(0, 1), size), d = environmentFilterTexel(p + 1, size);
    return lerp(lerp(source[base + a.y * size.x + a.x].rgb, source[base + b.y * size.x + b.x].rgb, f.x),
                lerp(source[base + c.y * size.x + c.x].rgb, source[base + d.y * size.x + d.x].rgb, f.x), f.y);
}

public float3 environmentFilterLayer(Texture2DArray<float4> source, SamplerState samplerState, float2 uv, uint layer)
{
    // Layers have identical dimensions; roughness interpolation stays explicit.
    // The publication sampler repeats longitude and clamps latitude at the poles.
    return source.SampleLevel(samplerState, float3(uv, float(layer)), 0.0).rgb;
}
} // namespace Metallic.Lighting
