#language slang 2026
module MaterialValueTextureSampling;

import Material;
import MaterialTextureDecode;
import WorkingColor;
import ScenePathMath;
import StreamTextureSampling;

namespace Metallic
{
using Metallic.Material;

public float textureTransformLodBias(MaterialTextureInfo textureInfo)
{
    float determinant =
        textureInfo.transform0.x * textureInfo.transform1.y -
        textureInfo.transform0.y * textureInfo.transform1.x;
    return 0.5 * Metallic.ScenePath.safeLog2(abs(determinant));
}

public float4 sampleMaterialValueTextureResource(Texture2D<float4> texture,
    SamplerState sampler, StructuredBuffer<TextureSamplingMetadata> metadata,
    MaterialTextureInfo info, float2 uv, uint policy, float4 dxLod, float4 dy,
    float normalizedRayLod, bool linearColor)
{
    uint2 dimensions; uint mipCount;
    texture.GetDimensions(0u, dimensions.x, dimensions.y, mipCount);
    const float maxLod = float(max(mipCount, 1u) - 1u);
    const float floorLod = streamTextureSamplingFloor(metadata, info.textureIndex);
    float2 transformed = transformMaterialUv(info, uv);
    float4 sample;
    if (policy == 1u) {
        float2 ddxUv = float2(dot(info.transform0.xy, dxLod.xy), dot(info.transform1.xy, dxLod.xy));
        float2 ddyUv = float2(dot(info.transform0.xy, dy.xy), dot(info.transform1.xy, dy.xy));
        float2 dxTexel = ddxUv * float2(dimensions);
        float2 dyTexel = ddyUv * float2(dimensions);
        float gradLod = 0.5 * log2(max(max(dot(dxTexel, dxTexel), dot(dyTexel, dyTexel)), 1e-20));
        if (gradLod < floorLod) {
            sample = texture.SampleLevel(sampler, transformed, clamp(floorLod, 0.0, maxLod));
        } else {
            sample = texture.SampleGrad(sampler, transformed, ddxUv, ddyUv);
        }
    } else {
        float lod = dxLod.x;
        if (policy == 2u) {
            lod = normalizedRayLod + 0.5 * log2(float(max(dimensions.x, 1u)) * float(max(dimensions.y, 1u))) + textureTransformLodBias(info) + dxLod.x;
        }
        lod = clamp(max(lod, floorLod), 0.0, maxLod);
        sample = texture.SampleLevel(sampler, transformed, lod);
    }
    sample = decodeMaterialTextureSample(sample, info.transform0.w);
    // IR v1 arithmetic retains its original untyped Rec.709 sample semantics.
    // Explicitly tagged wide-gamut linear colors enter that authoring basis.
    if ((uint(info.transform0.w) & 4u) == 0u && (linearColor || ((uint(info.transform0.w) >> 3u) & 3u) != 0u)) {
        sample.rgb = Metallic.WorkingColor::toLinearRec709(materialTextureColor(sample.rgb, info.transform0.w));
    }
    return sample;
}
} // namespace Metallic
