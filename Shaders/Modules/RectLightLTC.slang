#language slang 2026
module RectLightLTC;

// Copyright (c) 2017 Eric Heitz, Jonathan Dupuy, Stephen Hill and David Neubelt.
// Real-Time Polygonal-Light Shading with Linearly Transformed Cosines, SIGGRAPH 2016.
// Horizon-clipped quad from selfshadow/ltc_code, webgl/shaders/ltc/ltc_quad.fs.
// See Shaders/Licenses/PolygonalLightLTC.txt.

import ShaderCore;

namespace Metallic.Lighting
{
float3 rectLightOrthonormalTangent(float3 normal)
{
    // Duff et al., "Building an Orthonormal Basis, Revisited" (JCGT 2017);
    // bit-identical to openPBRMakeBasis(normal).t without importing Modules/OpenPBR/*.
    const float nzSign = normal.z < 0.0f ? -1.0f : 1.0f;
    const float a = -1.0f / (nzSign + normal.z);
    const float b = normal.x * normal.y * a;
    return float3(b, nzSign + normal.y * normal.y * a, -normal.y);
}

public struct GPURectLight
{
    public float4 positionRange;
    public float4 direction;
    public float4 halfWidth;
    public float4 halfHeight;
    public float4 radiance;
};

static const float kRectLightPi = 3.1415926535897932f;

public float rectLightArea(GPURectLight light)
{
    return (2.0f * length(light.halfWidth.xyz)) * (2.0f * length(light.halfHeight.xyz));
}

public float rectLightPower(GPURectLight light)
{
    return rectLightArea(light) * kRectLightPi * Metallic.WorkingColor::luminance(light.radiance.rgb);
}

float3 integrateEdgeVector(float3 v1, float3 v2)
{
    float x = dot(v1, v2);
    float y = abs(x);

    float a = 0.8543985 + (0.4965155 + 0.0145206*y)*y;
    float b = 3.4175940 + (4.1616724 + y)*y;
    float v = a / b;

    float theta_sintheta = (x > 0.0) ? v : 0.5*rsqrt(max(1.0 - x*x, 1e-7)) - v;

    return cross(v1, v2)*theta_sintheta;
}

float integrateEdge(float3 v1, float3 v2)
{
    return integrateEdgeVector(v1, v2).z;
}

void clipQuadToHorizon(inout float3 L[5], out int n)
{
    // detect clipping config
    int config = 0;
    if (L[0].z > 0.0) config += 1;
    if (L[1].z > 0.0) config += 2;
    if (L[2].z > 0.0) config += 4;
    if (L[3].z > 0.0) config += 8;

    // clip
    n = 0;

    if (config == 0) {
        // clip all
    } else if (config == 1) { // V1 clip V2 V3 V4
        n = 3;
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
        L[2] = -L[3].z * L[0] + L[0].z * L[3];
    } else if (config == 2) { // V2 clip V1 V3 V4
        n = 3;
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
    } else if (config == 3) { // V1 V2 clip V3 V4
        n = 4;
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
        L[3] = -L[3].z * L[0] + L[0].z * L[3];
    } else if (config == 4) { // V3 clip V1 V2 V4
        n = 3;
        L[0] = -L[3].z * L[2] + L[2].z * L[3];
        L[1] = -L[1].z * L[2] + L[2].z * L[1];
    } else if (config == 5) { // V1 V3 clip V2 V4; impossible
        n = 0;
    } else if (config == 6) { // V2 V3 clip V1 V4
        n = 4;
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
        L[3] = -L[3].z * L[2] + L[2].z * L[3];
    } else if (config == 7) { // V1 V2 V3 clip V4
        n = 5;
        L[4] = -L[3].z * L[0] + L[0].z * L[3];
        L[3] = -L[3].z * L[2] + L[2].z * L[3];
    } else if (config == 8) { // V4 clip V1 V2 V3
        n = 3;
        L[0] = -L[0].z * L[3] + L[3].z * L[0];
        L[1] = -L[2].z * L[3] + L[3].z * L[2];
        L[2] =  L[3];
    } else if (config == 9) { // V1 V4 clip V2 V3
        n = 4;
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
        L[2] = -L[2].z * L[3] + L[3].z * L[2];
    } else if (config == 10) { // V2 V4 clip V1 V3; impossible
        n = 0;
    } else if (config == 11) { // V1 V2 V4 clip V3
        n = 5;
        L[4] = L[3];
        L[3] = -L[2].z * L[3] + L[3].z * L[2];
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
    } else if (config == 12) { // V3 V4 clip V1 V2
        n = 4;
        L[1] = -L[1].z * L[2] + L[2].z * L[1];
        L[0] = -L[0].z * L[3] + L[3].z * L[0];
    } else if (config == 13) { // V1 V3 V4 clip V2
        n = 5;
        L[4] = L[3];
        L[3] = L[2];
        L[2] = -L[1].z * L[2] + L[2].z * L[1];
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
    } else if (config == 14) { // V2 V3 V4 clip V1
        n = 5;
        L[4] = -L[0].z * L[3] + L[3].z * L[0];
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
    } else if (config == 15) { // V1 V2 V3 V4
        n = 4;
    }

    if (n == 3) { L[3] = L[0]; }
    if (n == 4) { L[4] = L[0]; }
}

float evaluateLTCTransformed(float3 L0, float3 L1, float3 L2, float3 L3)
{
    if (L0.z <= 0.0 && L1.z <= 0.0 && L2.z <= 0.0 && L3.z <= 0.0) {
        return 0.0;
    }
    float3 L[5];
    L[0] = L0;
    L[1] = L1;
    L[2] = L2;
    L[3] = L3;
    L[4] = float3(0.0);

    int n;
    clipQuadToHorizon(L, n);
    if (n == 0) { return 0.0; }

    L[0] = normalize(L[0]);
    L[1] = normalize(L[1]);
    L[2] = normalize(L[2]);
    L[3] = normalize(L[3]);

    float sum = 0.0;
    sum += integrateEdge(L[0], L[1]);
    sum += integrateEdge(L[1], L[2]);
    sum += integrateEdge(L[2], L[3]);
    if (n >= 4) {
        L[4] = normalize(L[4]);
        sum += integrateEdge(L[3], L[4]);
    }
    if (n == 5) { sum += integrateEdge(L[4], L[0]); }
    return max(0.0, sum);
}

// Sparse LTC inverse matrix multiply for M_inv = [m00 0 m02; 0 1 0; m20 0 m22] (4 FMAs vs 9 + 27-FMA matmul).
float3 applySparseLTCInverse(float3x3 Minv, float3 p)
{
    return float3(
        Minv[0][0] * p.x + Minv[0][2] * p.z,
        p.y,
        Minv[2][0] * p.x + Minv[2][2] * p.z);
}

float evaluateLTC(float3x3 basis, float3x3 Minv, float3 points[4])
{
    // points are already relative to the receiver. Slang vectors initialize matrix rows.
    Minv = mul(Minv, basis);
    return evaluateLTCTransformed(
        mul(Minv, points[0]),
        mul(Minv, points[1]),
        mul(Minv, points[2]),
        mul(Minv, points[3]));
}

// Pre-Integrated Penner/Jimenez chromatic wrap diffuse (energy-conserving per channel).
// Human dermis mean-free-path ratio (R > G > B) softens the terminator with warm scatter.
public float3 evaluateSkinChromaticWrap(float NoL, float radius, float3 scatterColor)
{
    float r = clamp(radius, 0.0, 2.0);
    float3 scatterWidth = r * float3(0.42, 0.16, 0.07);
    float3 invDenom = 1.0 / ((1.0 + scatterWidth) * (1.0 + scatterWidth));
    float3 wrapped = saturate((NoL + scatterWidth) * invDenom);
    float terminator = saturate(1.0 - abs(NoL - 0.06) * 2.1);
    float3 warmTint = lerp(float3(1.0), scatterColor * 1.45, 0.42);
    return max(lerp(wrapped, wrapped * warmTint, terminator * saturate(r)), float3(0.0));
}

public struct RectLightLTCReceiver
{
    public float3x3 basis;
    public float3x3 inverseTransform;
    public float3 specularScale;
    public float3 diffuseColor;
    public float3 normal;
    public float ndotv;
    public float coatWeight;
    public float baseUnderCoat;
    public bool separateCoatBasis;
    public float3x3 coatBasis;
    public float3x3 coatInverseTransform;
    public float3 coatSpecularScale;
    public float fuzzWeight;
    public float3 fuzzColor;
    public float fuzzRoughness;
    public float subsurfaceWeight;
    public float3 subsurfaceColor;
    public float subsurfaceRadius;
};

public RectLightLTCReceiver prepareRectLightLTCLayered(float3 N, float3 V, float3 diffuseColor,
    float3 specularColor, float roughness,
    float coatWeight, float coatRoughness, float coatIOR,
    float fuzzWeight, float3 fuzzColor, float fuzzRoughness,
    float subsurfaceWeight, float3 subsurfaceColor, float subsurfaceRadius,
    Texture2D<float4> matrixLUT, Texture2D<float4> amplitudeLUT, SamplerState samplerState,
    float3 coatNormal = float3(0.0))
{
    float ndotv = saturate(dot(N, V));
    float2 uv = float2(roughness, sqrt(1.0 - ndotv));
    uv = uv * (63.0 / 64.0) + (0.5 / 64.0);
    float4 t1 = matrixLUT.SampleLevel(samplerState, uv, 0);
    float4 t2 = amplitudeLUT.SampleLevel(samplerState, uv, 0);

    RectLightLTCReceiver result = (RectLightLTCReceiver)0;
    // Transpose the constructor's column arrangement from the GLSL reference.
    result.inverseTransform = float3x3(
        float3(t1.x, 0, t1.z),
        float3(   0, 1,    0),
        float3(t1.y, 0, t1.w));
    result.specularScale = specularColor * t2.x + (1.0 - specularColor) * t2.y;
    result.diffuseColor = diffuseColor;
    result.normal = N;
    result.ndotv = ndotv;
    result.coatWeight = saturate(coatWeight);
    result.baseUnderCoat = 1.0;
    result.separateCoatBasis = false;

    float3 T1 = V - N * dot(V, N);
    T1 = dot(T1, T1) > 1e-12 ? normalize(T1) : rectLightOrthonormalTangent(N);
    float3 T2 = cross(N, T1);
    result.basis = float3x3(T1, T2, N);
    result.coatBasis = result.basis;

    if (result.coatWeight > 0.0) {
        float3 coatN = dot(coatNormal, coatNormal) > 0.5 ? normalize(coatNormal) : N;
        float coatNdotV = saturate(dot(coatN, V));
        float2 uvCoat = float2(clamp(coatRoughness, 0.01, 1.0), sqrt(1.0 - coatNdotV));
        uvCoat = uvCoat * (63.0 / 64.0) + (0.5 / 64.0);
        float4 c1 = matrixLUT.SampleLevel(samplerState, uvCoat, 0);
        float4 c2 = amplitudeLUT.SampleLevel(samplerState, uvCoat, 0);
        result.coatInverseTransform = float3x3(
            float3(c1.x, 0, c1.z),
            float3(   0, 1,    0),
            float3(c1.y, 0, c1.w));
        float ior = max(coatIOR, 1.0);
        float f0 = (ior - 1.0) / (ior + 1.0);
        f0 *= f0;
        result.coatSpecularScale = (float3(f0) * c2.x + float3(1.0 - f0) * c2.y) * result.coatWeight;
        float fresnel = f0 + (1.0 - f0) * pow(1.0 - coatNdotV, 5.0);
        result.baseUnderCoat = 1.0 - result.coatWeight * fresnel;
        if (dot(N, coatN) < 0.9995) {
            float3 cT1 = V - coatN * dot(V, coatN);
            cT1 = dot(cT1, cT1) > 1e-12 ? normalize(cT1) : rectLightOrthonormalTangent(coatN);
            float3 cT2 = cross(coatN, cT1);
            result.coatBasis = float3x3(cT1, cT2, coatN);
            result.separateCoatBasis = true;
        }
    }

    result.fuzzWeight = saturate(fuzzWeight);
    result.fuzzColor = fuzzColor;
    result.fuzzRoughness = clamp(fuzzRoughness, 0.05, 1.0);
    result.subsurfaceWeight = saturate(subsurfaceWeight);
    result.subsurfaceColor = subsurfaceColor;
    result.subsurfaceRadius = max(subsurfaceRadius, 0.0);
    return result;
}

public RectLightLTCReceiver prepareRectLightLTC(float3 N, float3 V, float3 diffuseColor,
    float3 specularColor, float roughness, Texture2D<float4> matrixLUT,
    Texture2D<float4> amplitudeLUT, SamplerState samplerState)
{
    return prepareRectLightLTCLayered(N, V, diffuseColor, specularColor, roughness,
        0.0, 0.03, 1.5, 0.0, float3(1.0), 0.5, 0.0, float3(1.0), 0.0,
        matrixLUT, amplitudeLUT, samplerState);
}

public float rectLightAttenuation(GPURectLight light, float3 center)
{
    // The emitter faces away from the normal of its LTC winding.
    if (dot(center, light.direction.xyz) >= 0.0) { return 0.0; }
    if (light.positionRange.w > 0.0) {
        float ratio = length(center) / light.positionRange.w;
        return saturate(1.0 - ratio * ratio * ratio * ratio);
    }
    return 1.0;
}

static const float3x3 kRectLTCIdentity = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);

void makeRectLightCorners(GPURectLight light, float3 center, out float3 points[4])
{
    float3 ex = light.halfWidth.xyz;
    float3 ey = light.halfHeight.xyz;
    points[0] = center - ex - ey;
    points[1] = center + ex - ey;
    points[2] = center + ex + ey;
    points[3] = center - ex + ey;
}

public float3x3 rectLightLambertBasis(float3 normal)
{
    float3 tangent = rectLightOrthonormalTangent(normal);
    return float3x3(tangent, cross(normal, tangent), normal);
}

public float3 evaluateRectLightDiffuseIrradiance(GPURectLight light, float3 position, float3x3 basis)
{
    float3 center = light.positionRange.xyz - position;
    float attenuation = rectLightAttenuation(light, center);
    if (attenuation == 0.0) { return float3(0.0); }
    float3 points[4];
    makeRectLightCorners(light, center, points);
    // The reference integrates cosine / pi. Surface Cache stores incident irradiance.
    float irradiance = 3.1415926535897932f * evaluateLTC(basis, kRectLTCIdentity, points);
    return light.radiance.rgb * irradiance * attenuation;
}

public void evaluateRectLightLTCSplit(RectLightLTCReceiver receiver, GPURectLight light,
    float3 center, float attenuation, out float3 outDiffuse, out float3 outSpecular)
{
    float3 points[4];
    makeRectLightCorners(light, center, points);
    // Transform corners into tangent basis ONCE and reuse across diffuse, specular, and coat LTC lobes.
    float3 Lb0 = mul(receiver.basis, points[0]);
    float3 Lb1 = mul(receiver.basis, points[1]);
    float3 Lb2 = mul(receiver.basis, points[2]);
    float3 Lb3 = mul(receiver.basis, points[3]);

    float diff = evaluateLTCTransformed(Lb0, Lb1, Lb2, Lb3);
    float3 spec = evaluateLTCTransformed(
        applySparseLTCInverse(receiver.inverseTransform, Lb0),
        applySparseLTCInverse(receiver.inverseTransform, Lb1),
        applySparseLTCInverse(receiver.inverseTransform, Lb2),
        applySparseLTCInverse(receiver.inverseTransform, Lb3)) * receiver.specularScale;
    float3 diffRGB = float3(diff);
    float3 fuzz = float3(0.0);

    if (receiver.subsurfaceWeight > 0.0 || receiver.fuzzWeight > 0.0) {
        float dist2 = max(dot(center, center), 1e-6);
        float3 lightDir = center * rsqrt(dist2);
        float NoL = dot(receiver.normal, lightDir);
        float emitterCos = max(dot(-lightDir, light.direction.xyz), 0.0);
        float area = rectLightArea(light);
        float solidAngleApprox = (area * emitterCos) / max(dist2 + area / kRectLightPi, 1e-4) / kRectLightPi;
        float effectiveFlux = lerp(solidAngleApprox, diff / max(NoL, 0.22), smoothstep(0.10, 0.35, NoL));
        if (receiver.subsurfaceWeight > 0.0) {
            float3 wrapDiff = effectiveFlux * evaluateSkinChromaticWrap(NoL, receiver.subsurfaceRadius, receiver.subsurfaceColor);
            diffRGB = lerp(diffRGB, wrapDiff, receiver.subsurfaceWeight);
        }
        if (receiver.fuzzWeight > 0.0) {
            float fuzzPower = lerp(2.2, 4.0, 1.0 - receiver.fuzzRoughness);
            float fuzzRim = pow(1.0 - receiver.ndotv, fuzzPower);
            float fuzzWrap = saturate((NoL + 0.35) / 1.35);
            fuzz = receiver.fuzzColor * (receiver.fuzzWeight * fuzzRim * fuzzWrap * effectiveFlux * 0.35);
        }
    }

    float3 coatSpec = float3(0.0);
    if (receiver.coatWeight > 0.0) {
        float3 Lc0 = receiver.separateCoatBasis ? mul(receiver.coatBasis, points[0]) : Lb0;
        float3 Lc1 = receiver.separateCoatBasis ? mul(receiver.coatBasis, points[1]) : Lb1;
        float3 Lc2 = receiver.separateCoatBasis ? mul(receiver.coatBasis, points[2]) : Lb2;
        float3 Lc3 = receiver.separateCoatBasis ? mul(receiver.coatBasis, points[3]) : Lb3;
        coatSpec = evaluateLTCTransformed(
            applySparseLTCInverse(receiver.coatInverseTransform, Lc0),
            applySparseLTCInverse(receiver.coatInverseTransform, Lc1),
            applySparseLTCInverse(receiver.coatInverseTransform, Lc2),
            applySparseLTCInverse(receiver.coatInverseTransform, Lc3)) * receiver.coatSpecularScale;
    }

    float3 lightCol = light.radiance.rgb * attenuation;
    outDiffuse = lightCol * (receiver.baseUnderCoat * receiver.diffuseColor * diffRGB);
    outSpecular = lightCol * (coatSpec + receiver.baseUnderCoat * spec + fuzz);
}

public float3 evaluateRectLightLTC(RectLightLTCReceiver receiver, GPURectLight light,
    float3 center, float attenuation)
{
    float3 diffuse;
    float3 specular;
    evaluateRectLightLTCSplit(receiver, light, center, attenuation, diffuse, specular);
    return diffuse + specular;
}

} // namespace Metallic.Lighting
