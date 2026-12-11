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
