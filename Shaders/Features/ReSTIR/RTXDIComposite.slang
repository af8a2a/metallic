module RTXDIComposite;

#include "../../../Source/Runtime/Render/Core/RTXDIPostProcessParameters.h"

[[vk::push_constant]] ConstantBuffer<RTXDICompositeParams> gParams;

import ShaderCore;
import NRDEncoding;
using Metallic;
using Metallic.Interop.NRDEncoding;

#define gDenoisedDiffuse resolveUniform(gParams.denoisedDiffuse)

#define gDenoisedSpecular resolveUniform(gParams.denoisedSpecular)

#define gBaseColorMetalness resolveUniform(gParams.baseColorMetalness)

#define gEmissive resolveUniform(gParams.emissive)

#define gOutput resolveUniform(gParams.output)

float3 toneMap(float3 color, float exposure)
{
    color = 1.0 - exp(-max(Metallic.WorkingColor::toLinearRec709(color), 0.0) * exposure);
    return pow(saturate(color), 1.0 / 2.2);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void rtxdiCompositeMain(
    uint3 dispatchThreadId : SV_DispatchThreadID)
{
    RTXDICompositePush push = gParams.settings;
    uint2 pixel = dispatchThreadId.xy;
    if (pixel.x >= push.width || pixel.y >= push.height) {
        return;
    }

    float4 baseColorMetalness = gBaseColorMetalness[pixel];
    float3 baseColor = saturate(baseColorMetalness.rgb);
    float metalness = saturate(baseColorMetalness.a);
    float3 diffuseAlbedo = baseColor * (1.0 - metalness);
    float3 specularF0 = lerp(float3(0.04, 0.04, 0.04), baseColor, metalness);
    float4 emissive = gEmissive[pixel];
    // SceneRTXDI stores unscaled HDR emission/scattering in RGB and the inverse
    // NRD pre-exposure in alpha. HDRI retains alpha=1 for its existing contract.
    float inversePreExposure = max(emissive.a, 1.0);
    float3 color = decodeNrdRadiance(gDenoisedDiffuse[pixel].rgb) * diffuseAlbedo * inversePreExposure;
    color += decodeNrdRadiance(gDenoisedSpecular[pixel].rgb) * specularF0 * inversePreExposure;
    color += emissive.rgb;
    gOutput[pixel] = float4(push.outputLinear != 0u ? color : toneMap(color, push.exposure), 1.0);
}
