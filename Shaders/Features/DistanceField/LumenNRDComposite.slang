module LumenNRDComposite;

import ShaderCore;
import ParameterRoot;
import NRDEncoding;

using Metallic;
using Metallic.Interop.NRDEncoding;

typealias DiffuseTexture = _Texture<float4, __Shape2D, 0, 0, 0, 1, 0, 0, 2>;
typealias FullPrecisionTexture = _Texture<float4, __Shape2D, 0, 0, 0, 1, 0, 0, 1>;

struct LumenNRDCompositeParams
{
    ResourceHandle<Texture2D<float4>> denoisedDiffuse;
    ResourceHandle<Texture2D<float4>> denoisedSpecular;
    ResourceHandle<Texture2D<float4>> position;
    ResourceHandle<Texture2D<float4>> diffuse;
    ResourceHandle<Texture2D<float4>> directColor;
    ResourceHandle<DiffuseTexture> indirectDiffuse;
    ResourceHandle<DiffuseTexture> roughSpecular;
    ResourceHandle<FullPrecisionTexture> color;
    uint width;
    uint height;
    uint flags;
    uint padding;
};

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenNrdCompositeMain(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    LumenNRDCompositeParams params = getParameters<LumenNRDCompositeParams>();
    uint2 pixel = dispatchThreadId.xy;
    if (pixel.x >= params.width || pixel.y >= params.height) {
        return;
    }

    int3 texel = int3(int2(pixel), 0);
    float4 position = resolveUniform(params.position).Load(texel);
    float4 directColor = resolveUniform(params.directColor).Load(texel);
    bool isGeometry = position.w > 0.0f;

    float3 indirectDiffuseRgb = float3(0.0f);
    float3 roughSpecularRgb = float3(0.0f);
    if (isGeometry) {
        // RELAX_BackEnd_UnpackRadiance is identity under Metallic's NRD_RADIANCE_ENCODING_NONE.
        float3 diffRad = decodeNrdRadiance(resolveUniform(params.denoisedDiffuse).Load(texel).rgb);
        diffRad = select(isfinite(diffRad), max(diffRad, 0.0f), float3(0.0f));
        float3 diffuseAlbedo = resolveUniform(params.diffuse).Load(texel).rgb;
        diffuseAlbedo = select(isfinite(diffuseAlbedo), max(diffuseAlbedo, 0.0f), float3(0.0f));
        indirectDiffuseRgb = diffRad * diffuseAlbedo;
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
        float3 specRad = decodeNrdRadiance(resolveUniform(params.denoisedSpecular).Load(texel).rgb);
        roughSpecularRgb = select(isfinite(specRad), max(specRad, 0.0f), float3(0.0f));
#endif
    }

    resolveUniform(params.indirectDiffuse)[pixel] = isGeometry
        ? float4(indirectDiffuseRgb, 1.0f)
        : float4(0.0f);
#if defined(METALLIC_LUMEN_ROUGH_SPECULAR)
    resolveUniform(params.roughSpecular)[pixel] = isGeometry
        ? float4(roughSpecularRgb, 0.0f)
        : float4(0.0f);
#endif
    resolveUniform(params.color)[pixel] = isGeometry
        ? float4(directColor.rgb + indirectDiffuseRgb, directColor.a)
        : directColor;
}
