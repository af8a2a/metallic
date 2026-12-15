module LumenSky;

import ShaderCore;
import Lighting;
using Metallic;

namespace Metallic.Lumen
{
public struct LumenSkyParameters
{
    ResourceHandle<Texture2D<float4>> radiance;
    SamplerHandle sampler;
    float rotationRadians;
    float intensity;
};

// UE6 LumenTracingCommon.ush:47-67: prefiltered skylight sampling with
// SkylightPrefilterMipBias = 1.0f; 4096.0f preserves mip 0 sharpness.
public static const float kLumenDefaultSkylightPrefilterResolution = 4096.0f;
static const float kLumenSkylightPrefilterMipBias = 1.0f;
static const float kLumenSkyPi = 3.14159265359f;

public float3 sampleLumenSky(LumenSkyParameters sky, float3 worldDirection, float prefilterResolution)
{
    if (sky.intensity <= 0.0f) { return 0.0f; }
    float sine, cosine;
    sincos(sky.rotationRadians, sine, cosine);
    float3 localDirection = float3(cosine * worldDirection.x - sine * worldDirection.z, worldDirection.y,
        sine * worldDirection.x + cosine * worldDirection.z);
    if (sky.radiance.index == 0xffffffffu) {
        return Metallic.Lighting::proceduralEnvironmentLocalRadiance(localDirection) * sky.intensity;
    }
    Texture2D<float4> radiance = resolveUniform(sky.radiance);
    float2 uv = Metallic.Lighting::environmentFilterUv(localDirection);
    float mipLevel = 0.0f;
    if (prefilterResolution < kLumenDefaultSkylightPrefilterResolution) {
        uint width, height, mipCount;
        radiance.GetDimensions(0u, width, height, mipCount);
        if (mipCount > 1u && width > 0u && height > 0u) {
            float maxMip = float(mipCount - 1u);
            float clampedResolution = max(prefilterResolution, 1e-5f);
            float probeSolidAngle = (4.0f * kLumenSkyPi) / (clampedResolution * clampedResolution);
            float sinTheta = max(sin(clamp(uv.y, 0.001f, 0.999f) * kLumenSkyPi), 0.05f);
            float texelSolidAngle = (2.0f * kLumenSkyPi / float(width)) * (kLumenSkyPi / float(height)) * sinTheta;
            mipLevel = clamp(0.5f * log2(max(probeSolidAngle / max(texelSolidAngle, 1e-12f), 1.0f)) -
                kLumenSkylightPrefilterMipBias, 0.0f, maxMip);
        }
    }
    return radiance.SampleLevel(resolveUniform(sky.sampler), uv, mipLevel).rgb * sky.intensity;
}

public float3 sampleLumenSky(LumenSkyParameters sky, float3 worldDirection)
{
    return sampleLumenSky(sky, worldDirection, kLumenDefaultSkylightPrefilterResolution);
}
} // namespace Metallic.Lumen
