#language slang 2026
module AlphaCoverage;

// Fast wrap index avoiding signed 32-bit IDIV on power-of-2 textures (99.9% of GPU assets).
internal int alphaWrapCoord(int c, uint dim)
{
    if ((dim & (dim - 1u)) == 0u) {
        return int(uint(c) & (dim - 1u));
    }
    int d = int(dim);
    return (c % d + d) % d;
}

// Deterministic coverage at the finest resident mip; shared by raster and RT.
public float4 sampleBaseColorCoverage(Texture2D<float4> texture, float2 uv, uint mip = 0u)
{
    uint width = 1u;
    uint height = 1u;
    uint mipCount;
    texture.GetDimensions(mip, width, height, mipCount);
    float2 texel = frac(uv) * float2(width, height) - 0.5;
    int2 baseTexel = int2(floor(texel));
    float2 fraction = frac(texel);
    int x0 = alphaWrapCoord(baseTexel.x, width);
    int y0 = alphaWrapCoord(baseTexel.y, height);
    int x1 = alphaWrapCoord(x0 + 1, width);
    int y1 = alphaWrapCoord(y0 + 1, height);
    float4 v00 = texture.Load(int3(x0, y0, mip));
    float4 v10 = texture.Load(int3(x1, y0, mip));
    float4 v01 = texture.Load(int3(x0, y1, mip));
    float4 v11 = texture.Load(int3(x1, y1, mip));
    return lerp(lerp(v00, v10, fraction.x), lerp(v01, v11, fraction.x), fraction.y);
}

// Zero-IDIV (for Po2) alpha-only coverage bilinear fetch (4x fewer VGPRs/FMAs than RGBA).
public float sampleAlphaCoverage(Texture2D<float4> texture, float2 uv, uint mip = 0u)
{
    uint width = 1u;
    uint height = 1u;
    uint mipCount;
    texture.GetDimensions(mip, width, height, mipCount);
    float2 texel = frac(uv) * float2(width, height) - 0.5;
    int2 baseTexel = int2(floor(texel));
    float2 fraction = frac(texel);
    int x0 = alphaWrapCoord(baseTexel.x, width);
    int y0 = alphaWrapCoord(baseTexel.y, height);
    int x1 = alphaWrapCoord(x0 + 1, width);
    int y1 = alphaWrapCoord(y0 + 1, height);
    float a00 = texture.Load(int3(x0, y0, mip)).a;
    float a10 = texture.Load(int3(x1, y0, mip)).a;
    float a01 = texture.Load(int3(x0, y1, mip)).a;
    float a11 = texture.Load(int3(x1, y1, mip)).a;
    return lerp(lerp(a00, a10, fraction.x), lerp(a01, a11, fraction.x), fraction.y);
}

