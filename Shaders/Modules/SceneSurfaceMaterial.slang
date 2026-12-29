#language slang 2026
module SceneSurfaceMaterial;

import ScenePathTypes;
import MaterialProgram;
import RTXCRMaterialParameters;
import OpenPBR;
import OpenPBRClosure;
import WorkingColor;
#if METALLIC_CUSTOM_MATERIALS
import SlabClosure;
#endif

namespace Metallic
{
using Metallic.Material;
using Metallic.OpenPBR;

// Renderer diagnostics and environment approximations are independent of the
// scattering model. These values never stand in for a model's resolved closure.
public struct SceneSurfaceSummary
{
    public float3 baseColor;
    public float3 albedo;
    public float3 diffuseColor;
    public float3 specularReflectance;
    public float3 guideSpecularReflectance;
    public float3 dielectricReflectance;
    public float3 transmissionColor;
    public float conductorFraction;
    public float diffuseWeight;
    public float surfaceTransmission;
    public float roughness;
    public float ior;
    public float transmissionWeight;
    // Fraction passing through a thin covered texel in alpha compositing.
    // Kept separate from refractive transmission in the surface closure.
    public float layerTransmittance;
    public float occlusion;
    public float coatWeight;
    public float coatRoughness;
    public float coatIOR;
    public float3 coatNormal;
    public float fuzzWeight;
    public float3 fuzzColor;
    public float fuzzRoughness;
    public float subsurfaceWeight;
    public float3 subsurfaceColor;
    public float subsurfaceRadius;
    public bool unlit;
    public bool numericalEnvironment;
};

public struct EvaluatedSurfaceFrame
{
    public float3 normal;
    public float4 tangent;
    public float3 bitangent;
};

public interface ISceneSurfaceMaterialProgram : ISurfaceMaterialProgram
{
    public void applyEvaluatedFrame(inout HitInfo hit);
    public uint evaluatedSeed();
    public float4 sampledNormal();
    public SceneSurfaceSummary surfaceSummary();
};

// Fiber guides are bounded diagnostic approximations, independent of Surface
// scattering. They use the same parameter limits as the native Fiber adapter.
public SceneSurfaceSummary summarizeFiberGuides(RTXCRHairMaterialParameters parameters)
{
    let guides = fiberGuideParameters(parameters);
    SceneSurfaceSummary summary = (SceneSurfaceSummary)0;
    summary.baseColor = guides.albedo;
    summary.albedo = guides.albedo;
    summary.roughness = guides.roughness;
    summary.ior = guides.ior;
    summary.guideSpecularReflectance = guides.specularReflectance;
    summary.occlusion = 1.0;
    return summary;
}

public SceneSurfaceSummary summarizeOpenPBRSurface<TContext : IOpenPBRContext>(OpenPBRClosure<TContext> closure, bool unlit)
{
    let inputs = closure.inputs;
    SceneSurfaceSummary summary = (SceneSurfaceSummary)0;
    summary.baseColor = inputs.base_color;
    float metalness = saturate(inputs.base_metalness);
    summary.albedo = saturate(inputs.base_color) * (1.0 - metalness);
    summary.diffuseColor = inputs.base_color * inputs.base_weight * (1.0 - metalness) *
        (1.0 - inputs.transmission_weight);
    summary.ior = max(inputs.specular_ior, 1.0);
    float dielectricF0 = (summary.ior - 1.0) / (summary.ior + 1.0);
    summary.dielectricReflectance = dielectricF0 * dielectricF0 * inputs.specular_color * inputs.specular_weight;
    summary.conductorFraction = metalness;
    summary.diffuseWeight = inputs.base_weight;
    summary.surfaceTransmission = inputs.transmission_weight;
    summary.specularReflectance = lerp(summary.dielectricReflectance, inputs.base_color, metalness);
    summary.guideSpecularReflectance = lerp(dielectricF0 * dielectricF0 * saturate(inputs.specular_color),
        saturate(inputs.base_color), metalness);
    summary.transmissionWeight = inputs.transmission_weight * (1.0 - metalness);
    summary.transmissionColor = inputs.transmission_color;
    summary.roughness = inputs.specular_roughness;
    summary.occlusion = closure.occlusion;
    summary.coatWeight = saturate(inputs.coat_weight);
    summary.coatRoughness = clamp(inputs.coat_roughness, 0.005, 1.0);
    summary.coatIOR = max(inputs.coat_ior, 1.0);
    summary.coatNormal = inputs.geometry_coat_basis.n;
    summary.fuzzWeight = saturate(inputs.fuzz_weight);
    summary.fuzzColor = saturate(inputs.fuzz_color);
    summary.fuzzRoughness = clamp(inputs.fuzz_roughness, 0.05, 1.0);
    summary.subsurfaceWeight = saturate(closure.realtimeSubsurfaceWeight);
    summary.subsurfaceColor = saturate(closure.realtimeSubsurfaceColor);
    summary.subsurfaceRadius = max(closure.realtimeSubsurfaceRadius, 0.0);
    summary.unlit = unlit;
    // Real-time subsurface materials use analytical split-sum coat + fuzz + chromatic wrap IBL
    // for noise-free portrait skin/eye performance without altering non-SSS showcase paths.
    summary.numericalEnvironment = (summary.subsurfaceWeight <= 0.0) &&
        (inputs.coat_weight > 0.0 || inputs.fuzz_weight > 0.0 ||
         inputs.specular_roughness_anisotropy > 0.0);
    return summary;
}

#if METALLIC_CUSTOM_MATERIALS
public SceneSurfaceSummary summarizeSlabSurface(SlabMaterialInputs inputs)
{
    SceneSurfaceSummary summary = (SceneSurfaceSummary)0;
    float3 diffA = inputs.first.diffuseRoughness.rgb;
    float3 f0A = inputs.first.f0Anisotropy.rgb;
    float roughA = inputs.first.diffuseRoughness.w;
    float3 diff = diffA;
    float3 spec = f0A;
    float rough = roughA;
    if (inputs.control.x == 1.0) {
        float w = saturate(inputs.control.y);
        diff = lerp(diffA, inputs.second.diffuseRoughness.rgb, w);
        spec = lerp(f0A, inputs.second.f0Anisotropy.rgb, w);
        rough = lerp(roughA, inputs.second.diffuseRoughness.w, w);
    } else if (inputs.control.x == 2.0) {
        float3 topReflect = saturate(f0A + diffA * (1.0 - f0A));
        float3 transmission = 1.0 - topReflect;
        float3 atten = transmission * transmission * exp(-2.0 * inputs.first.opticalDepthFuzzRoughness.rgb);
        if (inputs.control.w > 0.0) { atten /= inputs.control.w * inputs.control.w; }
        diff = diffA + atten * inputs.second.diffuseRoughness.rgb;
        spec = saturate(f0A + atten * inputs.second.f0Anisotropy.rgb);
        rough = any(f0A > float3(0)) ? roughA : inputs.second.diffuseRoughness.w;
    }
    if (inputs.first.fuzzColor.w == float(kSlabCustomKernelGF2Toon)) {
        // The GF2 Slab uses f0/f90 for toon colors. Lumen and the
        // environment integrator need the actual metal/dielectric split.
        float metalness = inputs.first.f90FuzzWeight.w;
        summary.diffuseColor = diffA * (1.0 - metalness);
        summary.diffuseWeight = 1.0;
        summary.dielectricReflectance = float3(0.04);
        summary.specularReflectance = lerp(summary.dielectricReflectance, diffA, metalness);
        summary.guideSpecularReflectance = summary.specularReflectance;
        summary.baseColor = diffA;
        summary.albedo = summary.diffuseColor;
        summary.conductorFraction = metalness;
        summary.roughness = roughA;
        summary.ior = 1.5;
        summary.occlusion = 1.0;
        return summary;
    }
    bool isStylizedToon = (inputs.control.x == 0.0) &&
        (inputs.first.fuzzColor.w >= 1.5 && inputs.first.fuzzColor.w <= 2.5);
    if (isStylizedToon) {
        float3 baseCol = saturate(inputs.first.diffuseRoughness.rgb);
        float3 shadowTint = saturate(inputs.first.f0Anisotropy.rgb);
        float mode = inputs.first.f0Anisotropy.w;
        // Tint Lumen GI diffuse albedo gently toward shadowTint so indirect bounce
        // inherits clean pastel anime shadow color instead of muddy neutral grey.
        float giShadowBlend = mode < 0.0 ? 0.50 : (mode > 0.92 ? 0.45 : 0.62);
        float3 toonGiAlbedo = saturate(baseCol * lerp(shadowTint, float3(1.0), giShadowBlend));
        float3 envSpec = mode > 0.92
            ? saturate(lerp(float3(0.08), baseCol * 0.48, 0.55))
            : float3(0.03);
        summary.diffuseColor = toonGiAlbedo;
        summary.specularReflectance = envSpec;
        summary.guideSpecularReflectance = envSpec;
        summary.dielectricReflectance = envSpec;
        summary.baseColor = toonGiAlbedo;
        summary.albedo = toonGiAlbedo;
        summary.conductorFraction = mode > 0.92 && mode <= 0.965 ? 0.45 : 0.0;
        summary.diffuseWeight = 1.0;
        summary.roughness = mode > 0.92
            ? clamp(inputs.first.diffuseRoughness.w * 0.72, 0.10, 0.42)
            : saturate(inputs.first.diffuseRoughness.w);
        summary.ior = 1.45;
        summary.occlusion = 1.0;
        summary.fuzzWeight = saturate(inputs.first.f90FuzzWeight.w * 0.42);
        summary.fuzzColor = saturate(inputs.first.fuzzColor.rgb);
        summary.fuzzRoughness = saturate(inputs.first.opticalDepthFuzzRoughness.w);
        // Let Lumen GI (Gather -> Temporal -> SkinSSS) fuse soft indirect lighting cleanly!
        summary.numericalEnvironment = false;
        return summary;
    }
    summary.diffuseColor = saturate(diff);
    summary.specularReflectance = saturate(spec);
    summary.guideSpecularReflectance = summary.specularReflectance;
    summary.dielectricReflectance = summary.specularReflectance;
    summary.baseColor = saturate(max(summary.diffuseColor, summary.specularReflectance));
    summary.albedo = summary.diffuseColor;
    float diffLuma = Metallic.WorkingColor::luminance(summary.diffuseColor);
    float specLuma = Metallic.WorkingColor::luminance(summary.specularReflectance);
    summary.conductorFraction = (inputs.control.w == 0.0 && diffLuma < 0.01 && specLuma > 0.1) ? 1.0 : 0.0;
    summary.diffuseWeight = diffLuma > 0.0 ? 1.0 : 0.0;
    summary.roughness = saturate(rough);
    summary.ior = inputs.control.w > 0.0 ? inputs.control.w : (specLuma > 0.0 ? 1.5 : 1.0);
    summary.occlusion = 1.0;
    summary.numericalEnvironment = true;
    return summary;
}
#endif

} // namespace Metallic
