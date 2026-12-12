// Shared VSM stage implementation unit included by VsmDepthFragment and VirtualShadowMaps.

[shader("fragment")]
void vsmDepthFragmentMain(ShadowRasterVertex input, bool frontFace : SV_IsFrontFace, uniform ShadowPush push)
{
    StructuredBuffer<ShadowMaterial> materials = resolveUniform(ResourceHandle<StructuredBuffer<ShadowMaterial>>(push.materials));
    ShadowMaterial material = materials[input.materialIndex];
    if (!frontFace && material.resources.y == 0u) { discard; }
    if (material.alpha.z < 0.5) { return; }
    CoverageContext context;
    context.uv = input.uv;
    context.baseAlpha = material.alpha.x;
    context.cutoff = material.alpha.y;
    context.alphaMode = material.alpha.z;
    CoverageProgram program;
    program.inputs = resolveUniform(ResourceHandle<ByteAddressBuffer>(push.coverageInputs));
    MaterialInstanceRef instance = coverageInstanceRef(input.materialIndex);
    if (program.usesBaseAlpha(instance) && material.resources.x != 0xffffffffu) {
        Texture2D<float4> texture = resolveNonUniform(ResourceHandle<Texture2D<float4>>(material.resources.x));
        SamplerState sampler = resolveUniform(SamplerHandle(push.sampler));
        float3 uv = float3(input.uv, 1.0);
        float2 textureUV = float2(dot(material.uvX.xyz, uv), dot(material.uvY.xyz, uv));
        context.baseAlpha *= texture.Sample(sampler, textureUV).a;
    }
    CoverageResult coverage = program.evaluateCoverage(context, instance);
    if (context.alphaMode > 1.5) {
        float shadowOpacity = material.alpha.w > 0.0
            ? grazingThinFabricOpacity(coverage.opacity, 1.0, 0.0, 1.0, material.alpha.w)
            : coverage.opacity;
        uint layerSeed = (input.materialIndex << 1u) | (frontFace ? 1u : 0u);
        if (!coverageFromOpacityStochastic(context, shadowOpacity, uint2(input.position.xy), 0u, layerSeed).accepted) { discard; }
    } else if (!coverage.accepted) {
        discard;
    }
}
