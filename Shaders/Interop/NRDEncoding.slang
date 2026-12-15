#language slang 2026
module NRDEncoding;
import WorkingColor;

#ifndef METALLIC_NRD_COLOR_SPACE_WORKING
#define METALLIC_NRD_COLOR_SPACE_WORKING 1
#endif

// Canonical owner of NRD's frontend headers. Denoiser passes have their own
// program-local macro permutations and never import this encoding module.
#define NRD_HEADER_ONLY
#include "Denoising/NRD.hlsli"

namespace Metallic.Interop.NRDEncoding
{
public static const float kNRDFP16Max = NRD_FP16_MAX;

public float4 packNrdNormalRoughness(float3 normal, float roughness, float materialId)
{
    return NRD_FrontEnd_PackNormalAndRoughness(normal, roughness, materialId);
}

// Explicit NRD radiance transport adapters:
// - WorkingSpace passthrough (METALLIC_NRD_COLOR_SPACE_WORKING == 1): keeps
//   non-negative scene-linear AP1 radiance intact through RGBA16F RELAX/REBLUR
//   without Rec.709 negative-component sanitization clipping.
// - LinearRec709Adapter (METALLIC_NRD_COLOR_SPACE_WORKING == 0): converts to
//   linear Rec.709 for vendor compatibility comparison; AP1 radiance outside
//   Rec.709 has negative Rec.709 channels clamped to 0 by frontend sanitization.
public float3 encodeNrdRadianceWorking(float3 workingRadiance)
{
    return workingRadiance;
}

public float3 decodeNrdRadianceWorking(float3 nrdRadiance)
{
    return nrdRadiance;
}

public float3 encodeNrdRadianceRec709(float3 workingRadiance)
{
    return Metallic.WorkingColor::toLinearRec709(workingRadiance);
}

public float3 decodeNrdRadianceRec709(float3 nrdRadiance)
{
    return Metallic.WorkingColor::fromLinearRec709(nrdRadiance);
}

public float3 encodeNrdRadiance(float3 workingRadiance)
{
#if METALLIC_NRD_COLOR_SPACE_WORKING
    return encodeNrdRadianceWorking(workingRadiance);
#else
    return encodeNrdRadianceRec709(workingRadiance);
#endif
}

public float3 decodeNrdRadiance(float3 nrdRadiance)
{
#if METALLIC_NRD_COLOR_SPACE_WORKING
    return decodeNrdRadianceWorking(nrdRadiance);
#else
    return decodeNrdRadianceRec709(nrdRadiance);
#endif
}

public float4 packNrdRadianceHitDistanceWorking(float3 radiance, float hitDistance, bool sanitize)
{
    return RELAX_FrontEnd_PackRadianceAndHitDist(encodeNrdRadianceWorking(radiance), hitDistance, sanitize);
}

public float4 packNrdRadianceHitDistanceRec709(float3 radiance, float hitDistance, bool sanitize)
{
    return RELAX_FrontEnd_PackRadianceAndHitDist(encodeNrdRadianceRec709(radiance), hitDistance, sanitize);
}

public float4 packNrdRadianceHitDistance(float3 radiance, float hitDistance, bool sanitize)
{
    return RELAX_FrontEnd_PackRadianceAndHitDist(encodeNrdRadiance(radiance), hitDistance, sanitize);
}

public float packNrdPenumbra(float hitDistance, float tanAngularRadius)
{
    return SIGMA_FrontEnd_PackPenumbra(hitDistance, tanAngularRadius);
}

public float packNrdPenumbra(float hitDistance, float lightDistance, float lightDiameter)
{
    return SIGMA_FrontEnd_PackPenumbra(hitDistance, lightDistance, lightDiameter);
}
} // namespace Metallic.Interop.NRDEncoding
