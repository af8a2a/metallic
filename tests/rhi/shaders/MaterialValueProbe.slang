module MaterialValueProbe;

import Core;
using Metallic;
import Material;
import OpenPBRMaterialParameters;
using Metallic.Material;
import SceneSurface;
using Metallic.SceneSurface;

[shader("compute")]
[numthreads(4, 1, 1)]
void materialValueProbeMain(uint3 id : SV_DispatchThreadID)
{
    MaterialValueInstance instance = resolveBuffer<StructuredBuffer<MaterialValueInstance>>(getResourceParameters<SceneResourceParameters>().materialValues)[id.x];
    RWStructuredBuffer<uint> output = resolveBuffer<RWStructuredBuffer<uint>>(getResourceParameters<SceneResourceParameters>().probeOutput);
    // Write fields in ABI order, independently of their offsets in the input.
    // Keep the integer fields lossless, including the unbound texture sentinel.
    uint cursor = id.x * (sizeof(MaterialValueInstance) / sizeof(uint) + 8u);
    output[cursor++] = instance.programId;
    output[cursor++] = instance.coverageOffset;
    output[cursor++] = instance.coverageCount;
    output[cursor++] = instance.coverageFlags;
    for (uint p = 0; p < sizeof(instance.parameters) / sizeof(float4); ++p) {
        for (uint c = 0; c < 4; ++c) { output[cursor++] = asuint(instance.parameters[p][c]); }
    }
    for (uint t = 0; t < sizeof(instance.customTextureIndices) / sizeof(uint); ++t) {
        output[cursor++] = instance.customTextureIndices[t];
    }
    for (uint t = 0; t < sizeof(instance.customTextureFlags) / sizeof(uint); ++t) {
        output[cursor++] = instance.customTextureFlags[t];
    }
    OpenPBRMaterialParameters input = {};
    input.baseColor = float4(0.2, 0.3, 0.4, 0.75);
    input.params = float4(0.1, 0.2, 0.3, 0.4);
    OpenPBRMaterialParameters result = evaluateMaterialValue(id.x, float3(0.25, 0.5, 0.75), float3(0, 1, 0), float2(0.5, 0.25), input);
    for (uint c = 0; c < 4; ++c) { output[cursor++] = asuint(result.baseColor[c]); }
    for (uint c = 0; c < 4; ++c) { output[cursor++] = asuint(result.params[c]); }
}
