#language slang 2026
module SimpleVolumetricCloud;

import ShaderCore;

namespace Metallic.Clouds
{
public static const float kCloudCameraFadeKm = 0.5f;

// Nubis Cubed, Sampling Density: mix the two billow bands over the dimensional
// profile, then remap the remaining density above the erosion threshold.
public float erodeCloudBillows(Texture3D<float4> volume, SamplerState samplerState,
    float body, float3 fieldKm, float2 seedOffset, float4 detailSampling, float sampleSpanKm)
{
    float3 detailUV = fieldKm / detailSampling.x + float3(seedOffset - detailSampling.zw, 0.0f);
    // Noise mip 0 spans 128 texels across one independently authored world-space period.
    float mip = log2(max(1.0f, sampleSpanKm * 128.0f / detailSampling.x));
    float4 noise = volume.SampleLevel(samplerState, detailUV, mip);
    float billow = lerp(noise.b * 0.3f, noise.a * 0.3f, pow(body, 0.25f));
    float erosion = billow * detailSampling.y;
    return saturate((body - erosion) / (1.0f - erosion));
}

// m_SimpleVolumetricCloud_Inst, UE 5.7.4. StormClouds=0, UseNoise3=false,
// CloudPerTypeScale.rgb=CloudType.rgb=1, CloudTypeMask.rgb=0, placement=0.
// Global coverage and density, wind, position and layer height are supplied by the host.
public float4 simpleCloudConservativeDensity(uint4 resources, float3 skyTexScale, float h,
    float3 wind, float globalCoverage, float3 fieldKm, float2 seedOffset, float4 detailSampling, float sampleSpanKm)
{
    let patternTexture = resolveUniform(ResourceHandle<Texture2D<float4>>(resources.x));
    let profileTexture = resolveUniform(ResourceHandle<Texture2D<float4>>(resources.y));
    let noiseTexture = resolveUniform(ResourceHandle<Texture3D<float4>>(resources.z));
    let wrapSampler = resolveUniform(SamplerHandle(resources.w));

    float3 pattern = patternTexture.SampleLevel(wrapSampler, skyTexScale.xy - 0.5f, 0.0f).rgb;
    float maxPattern = max(max(pattern.r, pattern.g), pattern.b);
    // VolumetricCloud.usf skips the material evaluation when conservative density X is zero.
    if (maxPattern <= 0.0f) { return 0.0f; }

    float3 profiles;
    profiles.r = profileTexture.SampleLevel(wrapSampler, float2(h, pattern.r), 0.0f).r;
    profiles.g = profileTexture.SampleLevel(wrapSampler, float2(h, pattern.g), 0.0f).g;
    profiles.b = profileTexture.SampleLevel(wrapSampler, float2(h, pattern.b), 0.0f).b;
    float profile = max(max(profiles.r, profiles.g), profiles.b) - 0.5f;

    float3 uvNoise1 = float3(4.167f, 4.444f, 9.091f) * skyTexScale + 7.0f * wind;
    if (detailSampling.x == 0.0f) {
        // The reference UE material warps its body coordinates with the finer red noise.
        float3 uvNoise2 = float3(60.0f, 60.0f, 75.0f) * skyTexScale + -6.0f * wind;
        float noise2 = (noiseTexture.SampleLevel(wrapSampler, uvNoise2, 0.0f).r - 0.8f) * 0.08f;
        float distortionXY = h * (1.0f - 0.05f) + 0.05f;
        float distortionZ = abs(distortionXY - 0.5f) * 2.0f;
        float3 distortion = float3(distortionXY, distortionXY, distortionZ * distortionZ);
        uvNoise1 += distortion * noise2;
    }
    float noise1 = ((noiseTexture.SampleLevel(wrapSampler, uvNoise1, 0.0f).g - 0.5f) + globalCoverage) * 0.8f;
    if (detailSampling.x == 0.0f) { return float4(maxPattern, maxPattern, profile, noise1); }

    float body = saturate(profile + noise1);
    if (body > 0.0f && detailSampling.y > 0.0f) {
        body = erodeCloudBillows(noiseTexture, wrapSampler, body, fieldKm, seedOffset, detailSampling, sampleSpanKm);
    }
    return float4(maxPattern, maxPattern, body, 0.0f);
}

public float simpleCloudExtinction(float4 conservative, float globalDensityPerMetre, float cameraDistanceKm)
{
    // SubsurfaceColor / Extinction. The caller applies If_1's layer-height test.
    float weightedProfile = conservative.y * (conservative.z + conservative.w);
    float cameraFade = saturate(cameraDistanceKm * (1.0f / kCloudCameraFadeKm));
    return saturate((weightedProfile * globalDensityPerMetre) * cameraFade);
}
} // namespace Metallic.Clouds
