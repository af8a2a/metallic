#language slang 2026
implementing Material;
import MaterialProgram;
#if METALLIC_CUSTOM_COVERAGE
import MaterialCoverageGenerated;
#endif

namespace Metallic.Material
{
public struct MaterialCoverageParameters
{
    public float baseAlpha;
    public float cutoff;
    public float alphaMode;
    public bool hasProgram;
    public MaterialTextureInfo baseColorTexture;
};

public MaterialCoverageParameters sceneMaterialCoverageParameters(SceneMaterialData data)
{
    MaterialCoverageParameters result;
    result.baseAlpha = data.baseColor.a;
    result.cutoff = data.params.z;
    result.alphaMode = data.textureParams.w;
    result.hasProgram = data.attenuationColor.w > 0.5;
    result.baseColorTexture = data.baseColorTexture;
    return result;
}

public struct CoverageContext
{
    public float2 uv;
    public float baseAlpha;
    public float cutoff;
    public float alphaMode;
};

public struct CoverageResult
{
    public float opacity;
    public bool accepted;
};

public interface ICoverageEvaluator
{
    CoverageResult evaluateCoverage(CoverageContext context, MaterialInstanceRef instance);
};

public MaterialInstanceRef coverageInstanceRef(uint materialIndex)
{
    MaterialInstanceRef result;
    result.parameterOffset = materialIndex * 336u;
    result.resourceOffset = result.parameterOffset;
    return result;
}

public CoverageResult coverageFromOpacity(CoverageContext context, float opacity)
{
    CoverageResult result;
    result.opacity = saturate(opacity);
    result.accepted = context.alphaMode < 0.5 || (context.alphaMode > 1.5
        ? result.opacity > 0.0 : result.opacity >= saturate(context.cutoff));
    return result;
}

// High-frequency spatial blue-noise-like stratification (Interleaved Gradient Noise)
// paired with a 1D golden-ratio (R1) temporal sequence and per-layer lattice shift so
// stacked ALPHA_BLEND layers (e.g. chiffon skirt over sheer stockings over skin)
// remain mutually independent and converge to exact Porter-Duff compositing under DLAA/NR.
public float stochasticCoverageThreshold(uint2 pixel, uint frameIndex, uint layerSeed)
{
    uint h = layerSeed * 1664525u + 1013904223u;
    h ^= (h >> 16u);
    h *= 2246822519u;
    float2 layerShift = float2(float(h & 255u), float((h >> 8u) & 255u)) * float2(0.7548776662, 0.5698402910);
    float2 p = float2(pixel) + layerShift;
    float ign = frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
    uint t = frameIndex & 63u;
    return frac(ign + float(t) * 0.61803398875);
}

// Physically motivated porous-weave grazing Fresnel opacity for single-pass
// real-time ALPHA_BLEND thin fabrics (15D-120D sheer nylon stockings, chiffon
// veils, lace). Porous cylindrical yarn meshes preserve open transmittance at
// near-normal incidence (keeping multi-layer floating chiffon airy and leg
// centers warm) while micro-filament self-occlusion thickens rapidly across
// the oblique silhouette band (theta > 50 deg, |N.V| < 0.65) into a velvety
// dark contour. Preserves exact 0.0 (cutout) and 1.0 (opaque embroidery)
// boundaries and leaves wispy < 0.15 fringes feathery.
// grazingStrength=1.0, denier=0.0 falls back to the auto physical porous curve;
// grazingStrength=0.0 disables grazing thickening (flat alpha / sheer veil);
// denier>0 scales translucent-weave optical depth relative to a 30D reference
// while preserving opaque embroidery motifs (>= 0.92).
public float grazingThinFabricOpacity(
    float baseOpacity,
    float absNoV,
    float linearAlbedoLuma,
    float grazingStrength = 1.0,
    float denier = 0.0)
{
    float a0 = saturate(baseOpacity);
    if (a0 <= 0.0 || a0 >= 0.999) { return a0; }
    float mu = saturate(absNoV);
    float g = clamp(grazingStrength, 0.0, 4.0);
    float d = clamp(denier, 0.0, 120.0);
    float absorptance = saturate(1.0 - sqrt(max(linearAlbedoLuma, 0.0)) * 1.4);
    float denierBody = smoothstep(0.15, 0.35, a0);
    float darkFabric = absorptance * denierBody;
    float denierRatio = d > 0.0 ? pow(d / 30.0, 0.78) : 1.0;
    float sheerBand = 1.0 - smoothstep(0.75, 0.92, a0);
    float bodyMask = denierBody * sheerBand;
    float baseScale = (1.0 + 0.10 * darkFabric * min(g, 1.0)) * (1.0 + (denierRatio - 1.0) * bodyMask);
    float grazingFresnel = pow(max(1.0 - mu, 0.0), 2.6);
    float grazingAdd = g * (1.20 + 3.00 * darkFabric) * grazingFresnel *
        (1.0 + (min(denierRatio, 2.0) - 1.0) * 0.35 * bodyMask);
    float opticalDepthScale = max(baseScale + grazingAdd, 0.0);
    return saturate(1.0 - pow(max(1.0 - a0, 1.0e-5), opticalDepthScale));
}

public CoverageResult coverageFromOpacityStochastic(
    CoverageContext context, float opacity, uint2 pixel, uint frameIndex, uint layerSeed)
{
    CoverageResult result;
    result.opacity = saturate(opacity);
    if (context.alphaMode < 0.5) {
        result.accepted = true;
    } else if (context.alphaMode > 1.5) {
        if (result.opacity <= 0.0) {
            result.accepted = false;
        } else if (result.opacity >= 0.999) {
            result.accepted = true;
        } else {
            float threshold = stochasticCoverageThreshold(pixel, frameIndex, layerSeed);
            result.accepted = result.opacity > threshold;
        }
    } else {
        result.accepted = result.opacity >= saturate(context.cutoff);
    }
    return result;
}

// Independent Coverage backend. No Surface/Closure evaluation, normals, lighting
// resources, derivatives or pass-local clocks enter this program.
public struct CoverageProgram : ICoverageEvaluator
{
    public ByteAddressBuffer inputs;

    public bool usesBaseAlpha(MaterialInstanceRef instance)
    {
        uint4 header = inputs.Load4(instance.parameterOffset);
        return header.z == 0u || (header.w & 1u) != 0u;
    }

    public CoverageResult evaluateCoverage(CoverageContext context, MaterialInstanceRef instance)
    {
        if (context.alphaMode < 0.5) { return coverageFromOpacity(context, 1.0); }
        uint4 header = inputs.Load4(instance.parameterOffset);
        if (header.z == 0u) { return coverageFromOpacity(context, context.baseAlpha); }
#if METALLIC_CUSTOM_COVERAGE
        return coverageFromOpacity(context, Metallic.MaterialCoverage.evaluateGeneratedCoverage(
            inputs, header.y, instance.parameterOffset, context.uv, context.baseAlpha));
#else
        return coverageFromOpacity(context, context.baseAlpha);
#endif
    }
};
} // namespace Metallic.Material
