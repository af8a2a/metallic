#language slang 2026
module SimpleVolumetricCloud;

import ShaderCore;

namespace Metallic.Clouds
{
public static const float kCloudCameraFadeKm = 0.5f;
public static const float kCloudNoiseTextureSize = 128.0f;
public static const float3 kCloudWarpScale = float3(60.0f, 60.0f, 75.0f);
static const float3 kCloudBodyScale = float3(4.167f, 4.444f, 9.091f);

public float3 simpleCloudFinestFrequency(float2 warpSettings)
{
    // At zero fine strength the green body has finer features than the coarse red warp.
    return warpSettings.x == 1.0f ? kCloudBodyScale : kCloudWarpScale * (1.0f + warpSettings.y);
}

// Nubis Cubed, Sampling Density: mix the two billow bands over the dimensional
// profile, then remap the remaining density above the erosion threshold.
public float erodeCloudBillows(Texture3D<float4> volume, SamplerState samplerState,
    float body, float3 fieldKm, float2 textureOffset, float2 detailSampling, float sampleSpanKm)
{
    float3 detailUV = fieldKm / detailSampling.x + float3(textureOffset, 0.0f);
    // Noise mip 0 spans 128 texels across one independently authored world-space period.
    float mip = log2(max(1.0f, sampleSpanKm * kCloudNoiseTextureSize / detailSampling.x));
    float4 noise = volume.SampleLevel(samplerState, detailUV, mip);
    float billow = lerp(noise.b * 0.3f, noise.a * 0.3f, pow(body, 0.25f));
    float erosion = billow * detailSampling.y;
    return saturate((body - erosion) / (1.0f - erosion));
}

float2 simpleCloudPatternProfile(uint4 resources, SamplerState wrapSampler, float2 skyUV, float h)
{
    let patternTexture = resolveUniform(ResourceHandle<Texture2D<float4>>(resources.x));
    let profileTexture = resolveUniform(ResourceHandle<Texture2D<float4>>(resources.y));
    float3 pattern = patternTexture.SampleLevel(wrapSampler, skyUV - 0.5f, 0.0f).rgb;
    float maxPattern = max(max(pattern.r, pattern.g), pattern.b);
    // VolumetricCloud.usf skips the material evaluation when conservative density X is zero.
    if (maxPattern <= 0.0f) { return 0.0f; }

    float3 profiles;
    profiles.r = profileTexture.SampleLevel(wrapSampler, float2(h, pattern.r), 0.0f).r;
    profiles.g = profileTexture.SampleLevel(wrapSampler, float2(h, pattern.g), 0.0f).g;
    profiles.b = profileTexture.SampleLevel(wrapSampler, float2(h, pattern.b), 0.0f).b;
    return float2(maxPattern, max(max(profiles.r, profiles.g), profiles.b) - 0.5f);
}

float3 simpleCloudDistortion(float h)
{
    float xy = h * (1.0f - 0.05f) + 0.05f;
    float z = abs(xy - 0.5f) * 2.0f;
    return float3(xy, xy, z * z);
}

float3 simpleCloudWarpedUV(Texture3D<float4> noise, SamplerState wrapSampler,
    float3 bodyUV, float3 warpUV, float3 distortion, float3 wind, float2 warpSettings)
{
    float red;
    if (all(warpSettings == 0.0f)) {
        red = noise.SampleLevel(wrapSampler, warpUV, 0.0f).r;
    } else {
        // Keep the 4^3 mip of the 128^3 volume in place. Rescale only the residual
        // above that band so changing the grain does not translate entire billows.
        const float bodyWarpMip = 5.0f;
        float coarse = noise.SampleLevel(wrapSampler, warpUV, bodyWarpMip).r;
        red = coarse;
        if (warpSettings.x < 1.0f) {
            float3 fineUV = warpUV;
            float fineBase = coarse;
            if (warpSettings.y != 0.0f) {
                // Wind wraps by whole periods, independent of the authored detail scale.
                fineUV = (warpUV + 6.0f * wind) * (1.0f + warpSettings.y) - 6.0f * wind;
                fineBase = noise.SampleLevel(wrapSampler, fineUV, bodyWarpMip).r;
            }
            float fine = noise.SampleLevel(wrapSampler, fineUV, 0.0f).r;
            red += (1.0f - warpSettings.x) * (fine - fineBase);
        }
    }
    float warp = (red - 0.8f) * 0.08f;
    return bodyUV + distortion * warp;
}

float simpleCloudBodyNoise(Texture3D<float4> noise, SamplerState wrapSampler, float3 uv, float globalCoverage)
{
    return ((noise.SampleLevel(wrapSampler, uv, 0.0f).g - 0.5f) + globalCoverage) * 0.8f;
}

// m_SimpleVolumetricCloud_Inst, UE 5.7.4. StormClouds=0, UseNoise3=false,
// CloudPerTypeScale.rgb=CloudType.rgb=1, CloudTypeMask.rgb=0, placement=0.
// Global coverage and density, wind, position and layer height are supplied by the host.
public float4 simpleCloudConservativeDensity(uint4 resources, float3 skyTexScale, float h,
    float3 wind, float globalCoverage, float3 fieldKm, float2 seedOffset, float4 detailSampling, float sampleSpanKm)
{
    let wrapSampler = resolveUniform(SamplerHandle(resources.w));
    float2 shape = simpleCloudPatternProfile(resources, wrapSampler, skyTexScale.xy, h);
    if (shape.x <= 0.0f) { return 0.0f; }
    let noiseTexture = resolveUniform(ResourceHandle<Texture3D<float4>>(resources.z));

    float3 uvNoise1 = kCloudBodyScale * skyTexScale + 7.0f * wind;
    if (detailSampling.x == 0.0f) {
        // The reference UE material warps its body coordinates with the finer red noise.
        float3 uvNoise2 = kCloudWarpScale * skyTexScale + -6.0f * wind;
        uvNoise1 = simpleCloudWarpedUV(noiseTexture, wrapSampler, uvNoise1, uvNoise2, simpleCloudDistortion(h),
            wind, detailSampling.yz);
    }
    float noise1 = simpleCloudBodyNoise(noiseTexture, wrapSampler, uvNoise1, globalCoverage);
    if (detailSampling.x == 0.0f) { return float4(shape.xx, shape.y, noise1); }

    float body = saturate(shape.y + noise1);
    if (body > 0.0f && detailSampling.y > 0.0f) {
        body = erodeCloudBillows(noiseTexture, wrapSampler, body, fieldKm, seedOffset - detailSampling.zw,
            detailSampling.xy, sampleSpanKm);
    }
    return float4(shape.xx, body, 0.0f);
}

public float simpleCloudPixelExtinction(uint4 resources, float3 skyTexScale, float h, float3 wind,
    float globalCoverage, float globalDensityPerMetre, float cameraDistanceKm, float3 diagonalA, float3 diagonalB,
    float2 warpSettings)
{
    let wrapSampler = resolveUniform(SamplerHandle(resources.w));
    float2 shape = simpleCloudPatternProfile(resources, wrapSampler, skyTexScale.xy, h);
    if (shape.x <= 0.0f) { return 0.0f; }
    let noise = resolveUniform(ResourceHandle<Texture3D<float4>>(resources.z));
    float3 bodyUV = kCloudBodyScale * skyTexScale + 7.0f * wind;
    float3 warpUV = kCloudWarpScale * skyTexScale + -6.0f * wind;
    float3 distortion = simpleCloudDistortion(h);
    // Sample the composed red-to-green field and clamp extinction at each quadrature point.
    float extinction = 0.0f;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        float3 offset = i < 2u ? diagonalA : diagonalB;
        if ((i & 1u) != 0u) { offset = -offset; }
        float3 uv = simpleCloudWarpedUV(noise, wrapSampler, bodyUV + kCloudBodyScale * offset,
            warpUV + kCloudWarpScale * offset, distortion, wind, warpSettings);
        float bodyNoise = simpleCloudBodyNoise(noise, wrapSampler, uv, globalCoverage);
        extinction += simpleCloudExtinction(float4(shape.xx, shape.y, bodyNoise), globalDensityPerMetre, cameraDistanceKm);
    }
    return 0.25f * extinction;
}

public float simpleCloudExtinction(float4 conservative, float globalDensityPerMetre, float cameraDistanceKm)
{
    // SubsurfaceColor / Extinction. The caller applies If_1's layer-height test.
    float weightedProfile = conservative.y * (conservative.z + conservative.w);
    float cameraFade = saturate(cameraDistanceKm * (1.0f / kCloudCameraFadeKm));
    return saturate((weightedProfile * globalDensityPerMetre) * cameraFade);
}
} // namespace Metallic.Clouds
