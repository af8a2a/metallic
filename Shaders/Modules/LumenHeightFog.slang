module LumenHeightFog;

namespace Metallic.Lumen
{

// Reference: UE6 LumenTracingCommon.ush:161-182 and HeightFogCommon.ush:221-427.
// Metallic world coordinates are meters, Y-up; fog densities/falloffs use UE cm^-1 scale.
public static const float kLumenHeightFogMissDistanceCm = 1e13f;
static const float kLumenHeightFogFalloffEpsilon = 0.01f;
static const float kLumenHeightFogLn2 = 0.69314718056f;
static const float kLumenHeightFogPi = 3.14159265358979323846f;

public struct LumenHeightFogParams
{
    public float4 layer0;         // {densityCm, heightFalloffCm, heightCm, startDistanceCm}
    public float4 layer1;         // {secondDensityCm, secondHeightFalloffCm, secondHeightCm, phaseG}
    public float4 albedoAndFlags; // {albedo.rgb, enabled (1.0 when active)}
    public float4 emissive;       // {emissive.rgb, 0} in scene working color space
    public float4 lightDirection; // {toSunDir.xyz, directionalScatteringIntensity}
    public float4 lightColor;     // {sunIrradiance.rgb, 0} in scene working color space
};

float preComputeLumenFogOriginFactor(float originHeightCm, float fogHeightCm, float fogFalloffCm, float fogDensityCm)
{
    if (fogDensityCm <= 0.0f) { return 0.0f; }
    const float collapsedPower = clamp(-fogFalloffCm * (originHeightCm - fogHeightCm), -125.0f, 126.0f);
    return fogDensityCm * exp2(collapsedPower);
}

float calculateLumenFogLineIntegralShared(float fogHeightFalloffCm, float rayDirectionYCm, float rayOriginTerms)
{
    if (rayOriginTerms <= 0.0f) { return 0.0f; }
    const float falloff = clamp(fogHeightFalloffCm * rayDirectionYCm, -127.0f, 1e20f);
    if (abs(falloff) > kLumenHeightFogFalloffEpsilon) {
        return rayOriginTerms * ((1.0f - exp2(-falloff)) / falloff);
    }
    const float lineIntegralTaylor =
        kLumenHeightFogLn2 - (0.5f * kLumenHeightFogLn2 * kLumenHeightFogLn2) * falloff;
    return rayOriginTerms * lineIntegralTaylor;
}

float lumenHeightFogPhaseFunction(float g, float cosTheta)
{
    const float numer = 1.0f - g * g;
    const float denom = max(1.0f + g * g + 2.0f * g * cosTheta, 1e-6f);
    return numer / (4.0f * kLumenHeightFogPi * denom * sqrt(denom));
}

// Analytical dual-layer exponential height fog along a traced ray.
// rayOrigin and hitDistance are in Metallic world meters (Y-up); returns float4(inscattering, transmittance).
public float4 evaluateLumenHeightFog(LumenHeightFogParams fog, float3 rayOrigin, float3 rayDir, float hitDistance,
    bool isHit)
{
    if (fog.albedoAndFlags.w <= 0.0f || (fog.layer0.x <= 0.0f && fog.layer1.x <= 0.0f)) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    // UE6 LumenTracingCommon.ush:165-167: on ray miss do not depend on HitPosDistance
    // (which can be limited by MaxTraceDistance); fog at 1e13 cm to match sky height fog.
    const float fogDistanceCm = isHit ? max(hitDistance * 100.0f, 0.0f) : kLumenHeightFogMissDistanceCm;
    const float startDistanceCm = max(fog.layer0.w, 0.0f);
    if (fogDistanceCm <= startDistanceCm) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    const float dirLenSq = dot(rayDir, rayDir);
    const float3 dir = dirLenSq > 1e-12f ? rayDir * rsqrt(dirLenSq) : float3(0.0f, 1.0f, 0.0f);
    const float originYCm = rayOrigin.y * 100.0f + dir.y * startDistanceCm;
    const float rayLengthCm = fogDistanceCm - startDistanceCm;
    const float rayDirectionYCm = dir.y * rayLengthCm;

    const float rayOriginTerms0 = preComputeLumenFogOriginFactor(originYCm, fog.layer0.z, fog.layer0.y, fog.layer0.x);
    const float rayOriginTerms1 = preComputeLumenFogOriginFactor(originYCm, fog.layer1.z, fog.layer1.y, fog.layer1.x);
    const float lineIntegralShared =
        calculateLumenFogLineIntegralShared(fog.layer0.y, rayDirectionYCm, rayOriginTerms0) +
        calculateLumenFogLineIntegralShared(fog.layer1.y, rayDirectionYCm, rayOriginTerms1);
    const float exponentialHeightLineIntegral = lineIntegralShared * rayLengthCm;
    const float transmittance = exponentialHeightLineIntegral >= 80.0f
        ? 0.0f : saturate(exp2(-max(exponentialHeightLineIntegral, 0.0f)));

    float3 inscatteringColor = fog.emissive.rgb;
    if (fog.lightDirection.w > 0.0f) {
        const float cosTheta = dot(-dir, fog.lightDirection.xyz);
        const float phase = lumenHeightFogPhaseFunction(fog.layer1.w, cosTheta);
        inscatteringColor += (fog.lightColor.rgb * fog.lightDirection.w) * phase * fog.albedoAndFlags.rgb;
    }

    const float3 inscattering = inscatteringColor * (1.0f - transmittance);
    return float4(inscattering, transmittance);
}

public float3 applyLumenHeightFog(float3 radiance, LumenHeightFogParams fog, float3 rayOrigin, float3 rayDir,
    float hitDistance, bool isHit)
{
    const float4 fogEval = evaluateLumenHeightFog(fog, rayOrigin, rayDir, hitDistance, isHit);
    return radiance * fogEval.a + fogEval.rgb;
}

} // namespace Metallic.Lumen
