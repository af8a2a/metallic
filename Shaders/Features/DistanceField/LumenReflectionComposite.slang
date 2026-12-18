module LumenReflectionComposite;

import ShaderCore;
import ParameterRoot;
import LumenReflectionSampling;

using Metallic;
using Metallic.Lumen;

struct LumenReflectionCompositeParams
{
    ResourceHandle<Texture2D<float4>> sceneColor, specular, bilateralReflections, position, roughSpecular;
    ResourceHandle<RWTexture2D<float4>> color;
    uint width, height;
    float maxRoughness;
    float hdrPreExposure;
};

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReflectionCompositeMain(uint3 thread : SV_DispatchThreadID)
{
    LumenReflectionCompositeParams params = getParameters<LumenReflectionCompositeParams>();
    uint2 pixel = thread.xy;
    if (any(pixel >= uint2(params.width, params.height))) { return; }

    const float4 sceneColor = resolveUniform(params.sceneColor).Load(int3(pixel, 0));
    float3 lighting = 0.0f;
#if defined(METALLIC_LUMEN_REFLECTION_ROUGH_SPECULAR)
    // UE 5.7.4 DiffuseIndirectComposite.usf, default opaque non-clear-coat Lumen composition.
    const float4 specular = resolveUniform(params.specular).Load(int3(pixel, 0));
    if (any(specular.xyz > 0.0f) && resolveUniform(params.position).Load(int3(pixel, 0)).w > 0.0f) {
        const float fadeAlpha = reflectionRoughnessFade(params.maxRoughness, specular.w);
        if (fadeAlpha < 1.0f) {
            lighting = resolveUniform(params.roughSpecular).Load(int3(pixel, 0)).rgb * (1.0f - fadeAlpha);
        }
        // Resolved dedicated lighting is invalid wherever no dedicated ray was generated.
        if (fadeAlpha > 0.0f) {
            const float4 reflection = resolveUniform(params.bilateralReflections).Load(int3(pixel, 0));
            if (reflection.a > 0.0f) { lighting += reflection.rgb * fadeAlpha; }
        }
        lighting *= specular.xyz;
    }
#else
    const float4 reflection = resolveUniform(params.bilateralReflections).Load(int3(pixel, 0));
    // UE 5.7.4 ReflectionEnvironmentPixelShader.usf, standalone Lumen
    // reflection composite. The supported permutation has no sky or probe fallback.
    if (reflection.a > 0.0f) {
        const float3 specular = resolveUniform(params.specular).Load(int3(pixel, 0)).xyz;
        lighting = reflection.rgb * reflection.a;
        lighting *= specular;
    }
#endif
#if defined(METALLIC_LUMEN_PRE_EXPOSED_HDR)
    resolveUniform(params.color)[pixel] = float4(
        min(sceneColor.rgb - min(-(lighting * params.hdrPreExposure), 0.0f), float3(65000.0f)),
        sceneColor.a);
#else
    resolveUniform(params.color)[pixel] = float4(sceneColor.rgb - min(-lighting, 0.0f), sceneColor.a);
#endif
}
