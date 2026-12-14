#language slang 2026
module RTXCRFiber;
import RTXCRHair;
import FiberMaterial;
import MaterialProgram;

namespace Metallic.Material
{


public interface IRTXCRHairParameterProvider
{
    [mutating] public Metallic.RTXCR.HairMaterialData load(MaterialInstanceRef instance);
};

public struct RTXCRChiangPreparedClosure : IPreparedFiberClosure
{
    public Metallic.RTXCR.HairMaterialInteraction interaction;
    public float3x3 frame;
    public float3 woLocal;
    public bool valid;

    public float3 evalProjected(float3 wiWS)
    {
        return valid ? Metallic.RTXCR.hairChiangBSDFEval(interaction, mul(frame, wiWS), woLocal) : float3(0);
    }

    public FiberSample sampleWeighted(float4 random)
    {
        FiberSample result = (FiberSample)0;
        if (!valid) { return result; }
        float2 u[2] = { random.xy, random.zw };
        float3 wi, numerator;
        float density;
        uint eventType;
        if (!Metallic.RTXCR.sampleChiangBSDF(interaction, woLocal, u, wi, density, numerator, eventType)) { return result; }
        result.wiWS = mul(transpose(frame), wi);
        result.pdf = density;
        result.weight = max(numerator, float3(0)) / max(density, 0.000001);
        result.eventType = eventType;
        return result;
    }
};

public struct RTXCRChiangClosure : IFiberClosure
{
    public typealias Prepared = RTXCRChiangPreparedClosure;
    public Metallic.RTXCR.HairMaterialData parameters;
    public float3 normalWS;
    public float3 tangentWS;
    public float crossSectionOffset;
    public bool hasCrossSectionOffset;

    public Prepared prepare(float3 woWS, TransportMode mode)
    {
        Metallic.RTXCR.HairInteractionSurface surface;
        surface.shadingNormal = normalWS;
        surface.tangent = tangentWS;
        surface.incidentRayDirection = woWS;
        Prepared result;
        result.frame = float3x3(tangentWS, cross(normalWS, tangentWS), normalWS);
        result.woLocal = mul(result.frame, woWS);
        // Match the original camera-path implementation. Importance transport
        // is explicitly unsupported, rather than silently using Surface rules.
        float3 transverseView = woWS - dot(woWS, tangentWS) * tangentWS;
        // Exactly axial views have no azimuthal frame. Reject this measure-zero
        // case before upstream normalize(0); never propagate NaNs to lighting.
        result.valid = mode == TransportMode.Radiance && dot(transverseView, transverseView) > 1e-12;
        result.interaction = (Metallic.RTXCR.HairMaterialInteraction)0;
        if (result.valid) { result.interaction = Metallic.RTXCR.createHairMaterialInteraction(parameters, surface); }
        if (result.valid && hasCrossSectionOffset) {
            result.interaction.h = clamp(crossSectionOffset, -1.0, 1.0);
            result.interaction.gammaI = asin(result.interaction.h);
        }
        return result;
    }
};

public struct RTXCRChiangMaterialProgram<TParameters : IRTXCRHairParameterProvider> : IFiberMaterialProgram
{
    public typealias Closure = RTXCRChiangClosure;
    public TParameters parameters;

    [mutating]
    public FiberMaterialResult<Closure> evaluate(FiberMaterialContext context, MaterialInstanceRef instance)
    {
        FiberMaterialResult<Closure> result;
        result.closure.parameters = parameters.load(instance);
        result.closure.normalWS = context.normalWS;
        result.closure.tangentWS = context.tangentWS;
        result.closure.crossSectionOffset = context.crossSectionOffset;
        result.closure.hasCrossSectionOffset = (context.flags & kFiberHasCrossSectionOffset) != 0u;
        result.emission = 0;
        return result;
    }
};

public struct RTXCRFarFieldMaterialData
{
    public Metallic.RTXCR.HairMaterialData base;
    public float3 diffuseReflectionTint;
    public float diffuseReflectionWeight;
};

public interface IRTXCRFarFieldParameterProvider
{
    [mutating] public RTXCRFarFieldMaterialData load(MaterialInstanceRef instance);
};

internal float farFieldDecorrelatedUniform(float4 random, uint salt)
{
    uint state = asuint(random.x) ^ (asuint(random.y) * 0x9e3779b9u) ^
        (asuint(random.z) * 0x85ebca6bu) ^ (asuint(random.w) * 0xc2b2ae35u) ^ salt;
    state ^= state >> 16;
    state *= 0x7feb352du;
    state ^= state >> 15;
    state *= 0x846ca68bu;
    state ^= state >> 16;
    return (float(state >> 8) + 0.5) * (1.0 / 16777216.0);
}

public struct RTXCRFarFieldPreparedClosure : IPreparedFiberClosure
{
    public Metallic.RTXCR.HairInteractionSurface surface;
    public Metallic.RTXCR.HairMaterialInteractionBCSDF interaction;
    public float crossSectionOffset;
    public bool hasCrossSectionOffset;
    public bool valid;

    public float3 evalProjected(float3 wiWS)
    {
        if (!valid) { return float3(0.0); }
        float3 transverseIn = wiWS - dot(wiWS, surface.tangent) * surface.tangent;
        if (dot(transverseIn, transverseIn) <= 1e-12) { return float3(0.0); }
        float3 bsdf, bsdfDiffuse;
        float pdf;
        Metallic.RTXCR.hairFarFieldBCSDFEval(surface, interaction, wiWS, surface.incidentRayDirection, bsdf, bsdfDiffuse, pdf);
        float3 total = max(bsdf + bsdfDiffuse, float3(0.0));
        return (any(isnan(total)) || any(isinf(total))) ? float3(0.0) : total;
    }

    public FiberSample sampleWeighted(float4 random)
    {
        FiberSample result = (FiberSample)0;
        if (!valid) { return result; }
        float h = hasCrossSectionOffset
            ? clamp(crossSectionOffset, -1.0, 1.0)
            : (farFieldDecorrelatedUniform(random, 0x243f6a88u) * 2.0 - 1.0);
        float lobeRandom = farFieldDecorrelatedUniform(random, 0x85a308d3u);
        float2 u[2] = {
            float2(clamp(random.x, 1e-6, 0.999999), random.y),
            float2(clamp(random.z, 1e-6, 0.999999), random.w)
        };
        float3 wi, bsdf, bsdfDiffuse;
        float density;
        if (!Metallic.RTXCR.sampleFarFieldBCSDF(surface, interaction, surface.incidentRayDirection,
                h, lobeRandom, u, wi, bsdf, bsdfDiffuse, density)) {
            return result;
        }
        float wiLen2 = dot(wi, wi);
        if (!isfinite(density) || density <= 1e-6 || !isfinite(wiLen2) || wiLen2 <= 1e-12 ||
            any(isnan(bsdf)) || any(isinf(bsdf)) || any(isnan(bsdfDiffuse)) || any(isinf(bsdfDiffuse))) {
            return result;
        }
        float3 total = max(bsdf + bsdfDiffuse, float3(0.0));
        result.wiWS = wi * rsqrt(wiLen2);
        result.pdf = density;
        result.weight = total / max(density, 1e-6);
        result.eventType = 0u;
        return result;
    }
};

public struct RTXCRFarFieldClosure : IFiberClosure
{
    public typealias Prepared = RTXCRFarFieldPreparedClosure;
    public RTXCRFarFieldMaterialData parameters;
    public float3 normalWS;
    public float3 tangentWS;
    public float crossSectionOffset;
    public bool hasCrossSectionOffset;

    public Prepared prepare(float3 woWS, TransportMode mode)
    {
        Prepared result = (Prepared)0;
        float3 transverseView = woWS - dot(woWS, tangentWS) * tangentWS;
        float transverseLen2 = dot(transverseView, transverseView);
        result.valid = mode == TransportMode.Radiance && transverseLen2 > 1e-12;
        result.crossSectionOffset = crossSectionOffset;
        result.hasCrossSectionOffset = hasCrossSectionOffset;
        if (result.valid) {
            // Far Field BCSDF sampling measures azimuthal angle phi around wo's
            // projection onto the plane perpendicular to the hair tangent.
            result.surface.shadingNormal = transverseView * rsqrt(transverseLen2);
            result.surface.tangent = tangentWS;
            result.surface.incidentRayDirection = woWS;
            result.interaction = Metallic.RTXCR.createHairMaterialInteractionBCSDF(
                parameters.base,
                parameters.diffuseReflectionTint,
                parameters.diffuseReflectionWeight,
                parameters.base.longitudinalRoughness);
        }
        return result;
    }
};

public struct RTXCRFarFieldMaterialProgram<TParameters : IRTXCRFarFieldParameterProvider> : IFiberMaterialProgram
{
    public typealias Closure = RTXCRFarFieldClosure;
    public TParameters parameters;

    [mutating]
    public FiberMaterialResult<Closure> evaluate(FiberMaterialContext context, MaterialInstanceRef instance)
    {
        FiberMaterialResult<Closure> result;
        result.closure.parameters = parameters.load(instance);
        result.closure.normalWS = context.normalWS;
        result.closure.tangentWS = context.tangentWS;
        result.closure.crossSectionOffset = context.crossSectionOffset;
        result.closure.hasCrossSectionOffset = (context.flags & kFiberHasCrossSectionOffset) != 0u;
        result.emission = 0;
        return result;
    }
};
} // namespace Metallic.Material
