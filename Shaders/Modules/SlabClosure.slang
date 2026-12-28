#language slang 2026
module SlabClosure;

import MaterialProgram;
import WorkingColor;
import GF2Toon;

namespace Metallic.Material
{
internal static const float kSlabPi = 3.14159265358979323846;
internal static const float kSlabMinAlpha = 0.002;
public static const uint kSlabCustomKernelNone = 0u;
public static const uint kSlabCustomKernelOrenNayar = 1u;
public static const uint kSlabCustomKernelStylizedToon = 2u;
public static const uint kSlabCustomKernelGF2Toon = 3u;

// 9x9 GGX height-correlated split-sum (A, B), indexed by (sqrt(roughness), sqrt(sqrt(mu))).
internal static const float2 kSlabGgxAb[81] = {
    float2(0.04653f,0.94309f), float2(0.04458f,0.93078f), float2(0.03283f,0.87915f), float2(0.09813f,0.89589f), float2(0.27665f,0.72282f), float2(0.56317f,0.43672f), float2(0.85070f,0.14926f), float2(0.98785f,0.01214f), float2(1.00000f,0.00000f),
    float2(0.04653f,0.94309f), float2(0.04458f,0.93078f), float2(0.03283f,0.87915f), float2(0.09813f,0.89589f), float2(0.27665f,0.72282f), float2(0.56317f,0.43672f), float2(0.85070f,0.14926f), float2(0.98785f,0.01214f), float2(1.00000f,0.00000f),
    float2(0.07963f,0.91501f), float2(0.07802f,0.90907f), float2(0.05727f,0.83479f), float2(0.10450f,0.87232f), float2(0.27849f,0.71934f), float2(0.56356f,0.43610f), float2(0.85068f,0.14923f), float2(0.98780f,0.01216f), float2(0.99997f,0.00000f),
    float2(0.25406f,0.74487f), float2(0.25332f,0.74406f), float2(0.23662f,0.72469f), float2(0.21107f,0.68066f), float2(0.31135f,0.63690f), float2(0.57020f,0.41954f), float2(0.84958f,0.14801f), float2(0.98670f,0.01247f), float2(0.99960f,0.00000f),
    float2(0.48959f,0.51003f), float2(0.48928f,0.50980f), float2(0.48184f,0.50436f), float2(0.45827f,0.48156f), float2(0.45705f,0.43163f), float2(0.59818f,0.32691f), float2(0.83812f,0.13595f), float2(0.97729f,0.01374f), float2(0.99568f,0.00000f),
    float2(0.70448f,0.29526f), float2(0.70426f,0.29513f), float2(0.69988f,0.29211f), float2(0.68604f,0.27952f), float2(0.66671f,0.24745f), float2(0.68552f,0.18674f), float2(0.80142f,0.09378f), float2(0.92954f,0.01439f), float2(0.97084f,0.00001f),
    float2(0.84677f,0.15289f), float2(0.84645f,0.15279f), float2(0.84064f,0.15062f), float2(0.82385f,0.14228f), float2(0.79537f,0.12283f), float2(0.76589f,0.08948f), float2(0.76368f,0.04647f), float2(0.80801f,0.01029f), float2(0.86350f,0.00004f),
    float2(0.91987f,0.07957f), float2(0.91928f,0.07948f), float2(0.90895f,0.07757f), float2(0.87925f,0.07129f), float2(0.82696f,0.05854f), float2(0.75811f,0.03981f), float2(0.68626f,0.01955f), float2(0.62921f,0.00486f), float2(0.60437f,0.00005f),
    float2(0.95156f,0.04752f), float2(0.95057f,0.04740f), float2(0.93299f,0.04532f), float2(0.88252f,0.03951f), float2(0.79323f,0.02969f), float2(0.67352f,0.01795f), float2(0.54114f,0.00778f), float2(0.41465f,0.00184f), float2(0.30682f,0.00003f)
};
internal static const float2 kSlabGgxAvgAb[9] = {
    float2(0.94597f,0.05399f), float2(0.94597f,0.05399f), float2(0.94599f,0.05389f), float2(0.94600f,0.05205f), float2(0.94186f,0.04458f), float2(0.91307f,0.03060f), float2(0.82061f,0.01639f), float2(0.63598f,0.00731f), float2(0.40783f,0.00304f)
};
// 9x9 Estevez-Kulla Charlie microfiber sheen directional albedo E_fuzz(mu, roughness).
internal static const float kSlabCharlieE[81] = {
    0.00000f, 0.00000f, 0.00000f, 0.00015f, 0.00424f, 0.02250f, 0.00819f, 0.00020f, 0.00000f,
    0.00000f, 0.00000f, 0.00000f, 0.00015f, 0.00424f, 0.02250f, 0.00819f, 0.00020f, 0.00000f,
    0.00000f, 0.00000f, 0.00000f, 0.00015f, 0.00424f, 0.02250f, 0.00819f, 0.00020f, 0.00000f,
    0.00000f, 0.00000f, 0.00000f, 0.00015f, 0.00424f, 0.02250f, 0.00819f, 0.00020f, 0.00000f,
    0.00000f, 0.00000f, 0.00000f, 0.00019f, 0.00596f, 0.04830f, 0.04576f, 0.00852f, 0.00001f,
    0.00000f, 0.00000f, 0.00000f, 0.00027f, 0.00856f, 0.07537f, 0.09919f, 0.03904f, 0.00207f,
    0.00000f, 0.00000f, 0.00001f, 0.00048f, 0.01393f, 0.11360f, 0.16063f, 0.08779f, 0.01777f,
    0.00000f, 0.00000f, 0.00001f, 0.00094f, 0.02400f, 0.16774f, 0.22595f, 0.14237f, 0.05201f,
    0.00000f, 0.00000f, 0.00002f, 0.00134f, 0.03174f, 0.20231f, 0.26414f, 0.17993f, 0.08845f
};

// Matches MaterialSlabRecord (80 bytes, 5 x float4).
public struct SlabRecord
{
    public float4 diffuseRoughness;         // xyz: diffuseAlbedo [0,1], w: roughness [0,1]
    public float4 f0Anisotropy;             // xyz: f0 [0,1], w: anisotropy [-1,1]
    public float4 f90FuzzWeight;            // xyz: f90 [0,1], w: fuzzWeight [0,1]
    public float4 opticalDepthFuzzRoughness; // xyz: opticalDepth [0,1e6], w: fuzzRoughness [0,1]
    public float4 fuzzColor;                // xyz: fuzzColor [0,1], w: audited custom closure kernel ID
};

// The same parameterization as MaterialClosureIR.cpp. Absorption is per mm in working RGB.
public SlabRecord makeDielectricSlab(float ior, float roughness, float thickness, float3 absorption)
{
    SlabRecord slab = (SlabRecord)0;
    float r = (ior - 1.0) / (ior + 1.0);
    slab.diffuseRoughness = float4(0, 0, 0, roughness);
    slab.f0Anisotropy = float4(float3(r * r), 0);
    slab.f90FuzzWeight = float4(float3(ior > 1.0 ? 1.0 : 0.0), 0);
    slab.opticalDepthFuzzRoughness = float4(absorption * thickness, 0.5);
    slab.fuzzColor = float4(1, 1, 1, 0);
    return slab;
}

// Matches MaterialClosurePacket (208 bytes, 13 x float4). Only MaterialProgram's source loads resources.
public struct SlabMaterialInputs
{
    public SlabRecord first;
    public SlabRecord second;
    public float4 firstNormalTS;  // xyz: tangent-space normal, w: 1 if explicit
    public float4 secondNormalTS; // xyz: tangent-space normal, w: 1 if explicit
    public float4 control;        // x: 0=single, 1=mix, 2=layer; y: mix weight; z: normalBasisMask, w: coat IOR (0 for ordinary Slabs)
};

// Intermediate branch state used when folding bounded N-Slab subtrees (3..4 Slabs) into DualSlabClosure.
public struct SlabBranchState
{
    public SlabRecord slab;
    public float4 normalTS;
};

internal float4 slabNormalizeTS(float3 n)
{
    return float4(dot(n, n) > 1e-20 ? normalize(n) : float3(0, 0, 1), 1.0);
}

public SlabBranchState slabReduceMix(SlabBranchState a, SlabBranchState b, float weight)
{
    float w = saturate(weight);
    float invW = 1.0 - w;
    SlabBranchState outState = (SlabBranchState)0;
    float rA = a.slab.diffuseRoughness.w;
    float rB = b.slab.diffuseRoughness.w;
    outState.slab.diffuseRoughness = float4(
        saturate(lerp(a.slab.diffuseRoughness.rgb, b.slab.diffuseRoughness.rgb, w)),
        saturate(sqrt(max(rA * rA * invW + rB * rB * w, 0.0))));
    outState.slab.f0Anisotropy = float4(
        saturate(lerp(a.slab.f0Anisotropy.rgb, b.slab.f0Anisotropy.rgb, w)),
        clamp(lerp(a.slab.f0Anisotropy.w, b.slab.f0Anisotropy.w, w), -1.0, 1.0));
    float fwA = invW * a.slab.f90FuzzWeight.w;
    float fwB = w * b.slab.f90FuzzWeight.w;
    float fwSum = fwA + fwB;
    float fShare = fwSum > 1e-5 ? fwB / fwSum : w;
    outState.slab.f90FuzzWeight = float4(
        saturate(lerp(a.slab.f90FuzzWeight.rgb, b.slab.f90FuzzWeight.rgb, w)),
        saturate(fwSum));
    outState.slab.opticalDepthFuzzRoughness = float4(
        clamp(lerp(a.slab.opticalDepthFuzzRoughness.rgb, b.slab.opticalDepthFuzzRoughness.rgb, w), 0.0, 1e6),
        saturate(lerp(a.slab.opticalDepthFuzzRoughness.w, b.slab.opticalDepthFuzzRoughness.w, fShare)));
    float reducedKernel = abs(a.slab.fuzzColor.w - b.slab.fuzzColor.w) < 0.5 ? a.slab.fuzzColor.w : 0.0;
    outState.slab.fuzzColor = float4(
        saturate(lerp(a.slab.fuzzColor.rgb, b.slab.fuzzColor.rgb, fShare)), reducedKernel);
    if (a.normalTS.w > 0.5 || b.normalTS.w > 0.5) {
        float3 na = a.normalTS.w > 0.5 ? a.normalTS.xyz : float3(0, 0, 1);
        float3 nb = b.normalTS.w > 0.5 ? b.normalTS.xyz : float3(0, 0, 1);
        outState.normalTS = slabNormalizeTS(lerp(na, nb, w));
    } else {
        outState.normalTS = float4(0, 0, 1, 0);
    }
    return outState;
}

public SlabBranchState slabReduceLayer(SlabBranchState top, SlabBranchState bottom)
{
    SlabBranchState outState = (SlabBranchState)0;
    float3 T = exp(-clamp(top.slab.opticalDepthFuzzRoughness.rgb, 0.0, 1e6));
    float3 twoWayT = T * T;
    float3 tTop = saturate(1.0 - top.slab.f0Anisotropy.rgb);
    float3 att2 = tTop * tTop * twoWayT;
    float topSpec = slabLuminance(top.slab.f0Anisotropy.rgb);
    float botSpec = slabLuminance(att2 * bottom.slab.f0Anisotropy.rgb);
    float specSum = topSpec + botSpec;
    float botShare = specSum > 1e-5 ? botSpec / specSum : 0.5;
    float rTop = top.slab.diffuseRoughness.w;
    float rBot = bottom.slab.diffuseRoughness.w;
    outState.slab.diffuseRoughness = float4(
        saturate(top.slab.diffuseRoughness.rgb + tTop * twoWayT * bottom.slab.diffuseRoughness.rgb),
        saturate(sqrt(max(rTop * rTop * (1.0 - botShare) + rBot * rBot * botShare, 0.0))));
    outState.slab.f0Anisotropy = float4(
        saturate(top.slab.f0Anisotropy.rgb + att2 * bottom.slab.f0Anisotropy.rgb),
        clamp(lerp(top.slab.f0Anisotropy.w, bottom.slab.f0Anisotropy.w, botShare), -1.0, 1.0));
    float fwTop = top.slab.f90FuzzWeight.w;
    float fwBotAtt = (1.0 - fwTop) * bottom.slab.f90FuzzWeight.w;
    float fwSum = saturate(fwTop + fwBotAtt);
    float fShare = fwSum > 1e-5 ? fwBotAtt / fwSum : 0.0;
    outState.slab.f90FuzzWeight = float4(
        saturate(max(top.slab.f90FuzzWeight.rgb, tTop * twoWayT * bottom.slab.f90FuzzWeight.rgb)),
        fwSum);
    outState.slab.opticalDepthFuzzRoughness = float4(
        clamp(top.slab.opticalDepthFuzzRoughness.rgb + bottom.slab.opticalDepthFuzzRoughness.rgb, 0.0, 1e6),
        saturate(lerp(top.slab.opticalDepthFuzzRoughness.w, bottom.slab.opticalDepthFuzzRoughness.w, fShare)));
    float reducedKernel = abs(top.slab.fuzzColor.w - bottom.slab.fuzzColor.w) < 0.5 ? top.slab.fuzzColor.w : 0.0;
    outState.slab.fuzzColor = float4(
        saturate(lerp(top.slab.fuzzColor.rgb, bottom.slab.fuzzColor.rgb, fShare)), reducedKernel);
    if (top.normalTS.w > 0.5 && bottom.normalTS.w > 0.5) {
        outState.normalTS = slabNormalizeTS(lerp(top.normalTS.xyz, bottom.normalTS.xyz, botShare));
    } else if (top.normalTS.w > 0.5) {
        outState.normalTS = top.normalTS;
    } else if (bottom.normalTS.w > 0.5) {
        outState.normalTS = bottom.normalTS;
    } else {
        outState.normalTS = float4(0, 0, 1, 0);
    }
    return outState;
}

public interface ISlabMaterialSource
{
    public SlabMaterialInputs evaluateInputs(SurfaceMaterialContext context, MaterialInstanceRef instance);
};

internal float4 resolveSlabNormal(SurfaceMaterialContext context)
{
    float3 normal = context.shadingNormalWS;
    if (dot(normal, normal) < 1e-20) { normal = context.geometryNormalWS; }
    if (dot(normal, normal) < 1e-20) { normal = float3(0, 0, 1); }
    return float4(normalize(normal), 0);
}

internal float4 resolveSlabTangent(SurfaceMaterialContext context, float3 normalWS)
{
    float3 tangent = context.tangentWS.xyz;
    tangent -= normalWS * dot(tangent, normalWS);
    if (dot(tangent, tangent) < 1e-12) {
        float3 axis = abs(normalWS.z) < 0.999 ? float3(0, 0, 1) : float3(0, 1, 0);
        tangent = cross(axis, normalWS);
    }
    return float4(normalize(tangent), context.tangentWS.w >= 0.0 ? 1.0 : -1.0);
}

internal float3 applySlabNormalTS(float4 normalTS, float3 baseNormalWS, float4 tangentWS)
{
    if (normalTS.w <= 0.5) { return baseNormalWS; }
    float3 t = tangentWS.xyz - baseNormalWS * dot(tangentWS.xyz, baseNormalWS);
    if (dot(t, t) < 1e-12) {
        float3 axis = abs(baseNormalWS.z) < 0.999 ? float3(0, 0, 1) : float3(0, 1, 0);
        t = cross(axis, baseNormalWS);
    }
    t = normalize(t);
    float3 b = cross(baseNormalWS, t) * (tangentWS.w < 0.0 ? -1.0 : 1.0);
    float3 n = t * normalTS.x + b * normalTS.y + baseNormalWS * normalTS.z;
    if (dot(n, n) < 1e-12) { return baseNormalWS; }
    return normalize(n);
}

internal float slabLuminance(float3 c)
{
    return Metallic.WorkingColor::luminance(max(c, float3(0)));
}

internal float2 slabLookupGgxAb(float roughness, float mu)
{
    float fu = sqrt(saturate(roughness)) * 8.0;
    float fv = sqrt(sqrt(saturate(mu))) * 8.0;
    uint iu0 = min(uint(floor(fu)), 7u);
    uint iv0 = min(uint(floor(fv)), 7u);
    float tu = saturate(fu - float(iu0));
    float tv = saturate(fv - float(iv0));
    float2 c00 = kSlabGgxAb[iu0 * 9u + iv0];
    float2 c01 = kSlabGgxAb[iu0 * 9u + iv0 + 1u];
    float2 c10 = kSlabGgxAb[(iu0 + 1u) * 9u + iv0];
    float2 c11 = kSlabGgxAb[(iu0 + 1u) * 9u + iv0 + 1u];
    return lerp(lerp(c00, c01, tv), lerp(c10, c11, tv), tu);
}

internal float2 slabLookupGgxAvgAb(float roughness)
{
    float fu = sqrt(saturate(roughness)) * 8.0;
    uint iu0 = min(uint(floor(fu)), 7u);
    float tu = saturate(fu - float(iu0));
    return lerp(kSlabGgxAvgAb[iu0], kSlabGgxAvgAb[iu0 + 1u], tu);
}

internal float slabLookupCharlieE(float roughness, float mu)
{
    float fu = sqrt(saturate(roughness)) * 8.0;
    float fv = sqrt(sqrt(saturate(mu))) * 8.0;
    uint iu0 = min(uint(floor(fu)), 7u);
    uint iv0 = min(uint(floor(fv)), 7u);
    float tu = saturate(fu - float(iu0));
    float tv = saturate(fv - float(iv0));
    float c00 = kSlabCharlieE[iu0 * 9u + iv0];
    float c01 = kSlabCharlieE[iu0 * 9u + iv0 + 1u];
    float c10 = kSlabCharlieE[(iu0 + 1u) * 9u + iv0];
    float c11 = kSlabCharlieE[(iu0 + 1u) * 9u + iv0 + 1u];
    return lerp(lerp(c00, c01, tv), lerp(c10, c11, tv), tu);
}

// Fujii (2012) improved qualitative Oren-Nayar rough diffuse factor.
// Strictly reciprocal in (wi, wo), exact 1.0 at roughness = 0 (Lambertian limit),
// and energy-conserving with directional albedo in [A, 1] <= 1.
internal float slabOrenNayarFactor(float3 wiLocal, float3 woLocal, float roughness)
{
    float sigma = saturate(roughness);
    float a = rcp(1.0 + (0.5 - 2.0 / (3.0 * kSlabPi)) * sigma);
    float b = sigma * a;
    float muI = max(wiLocal.z, 1e-6);
    float muO = max(woLocal.z, 1e-6);
    float s = dot(wiLocal, woLocal) - muI * muO;
    float t = s > 0.0 ? max(muI, muO) : 1.0;
    return max(a + b * (s / max(t, 1e-6)), 0.0);
}

internal float slabOrenNayarDirectionalScale(float mu, float roughness)
{
    float sigma = saturate(roughness);
    float a = rcp(1.0 + (0.5 - 2.0 / (3.0 * kSlabPi)) * sigma);
    return saturate(lerp(1.0, a, saturate(mu)));
}

internal float slabCharlieL(float x, float r)
{
    float rInv = (1.0 - r) * (1.0 - r);
    float a = lerp(21.5473, 25.3245, rInv);
    float b = lerp(3.82987, 3.32435, rInv);
    float c = lerp(0.19823, 0.16801, rInv);
    float d = lerp(-1.97760, -1.27393, rInv);
    float e = lerp(-4.32054, -4.85967, rInv);
    return a / (1.0 + b * pow(max(x, 1e-6), c)) + d * x + e;
}

internal float slabCharlieLambda(float mu, float alpha)
{
    float x = clamp(mu, 1e-5, 1.0);
    float l = x < 0.5
        ? exp(slabCharlieL(x, alpha))
        : exp(2.0 * slabCharlieL(0.5, alpha) - slabCharlieL(1.0 - x, alpha));
    float p = 1.0 + 2.0 * pow(1.0 - x, 8.0);
    return pow(l, p);
}

internal float slabGgxLambda(float3 w, float ax, float ay)
{
    float wz2 = max(w.z * w.z, 1e-12);
    float tan2 = (ax * ax * w.x * w.x + ay * ay * w.y * w.y) / wz2;
    return 0.5 * (-1.0 + sqrt(1.0 + tan2));
}

internal float slabGgxD(float3 h, float ax, float ay)
{
    float hx = h.x / ax;
    float hy = h.y / ay;
    float denom = hx * hx + hy * hy + h.z * h.z;
    return rcp(max(kSlabPi * ax * ay * denom * denom, 1e-20));
}

// Heitz 2018 anisotropic GGX VNDF sampling in local space.
internal float3 slabSampleGgxVndf(float3 woLocal, float ax, float ay, float2 u)
{
    float3 vh = normalize(float3(ax * woLocal.x, ay * woLocal.y, max(woLocal.z, 1e-6)));
    float lensq = vh.x * vh.x + vh.y * vh.y;
    float3 t1 = lensq > 1e-12 ? float3(-vh.y, vh.x, 0.0) * rsqrt(lensq) : float3(1.0, 0.0, 0.0);
    float3 t2 = cross(vh, t1);
    float r = sqrt(clamp(u.x, 0.0, 0.99999994));
    float phi = 2.0 * kSlabPi * u.y;
    float p1 = r * cos(phi);
    float p2 = r * sin(phi);
    float s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * p2;
    float3 nh = p1 * t1 + p2 * t2 + sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0)) * vh;
    return normalize(float3(ax * nh.x, ay * nh.y, max(nh.z, 0.0)));
}

internal float3 slabSampleCosineHemisphere(float2 u)
{
    float r2 = clamp(u.x, 0.0, 0.99999994);
    float phi = 2.0 * kSlabPi * u.y;
    float r = sqrt(r2);
    return float3(r * cos(phi), r * sin(phi), sqrt(max(1.0 - r2, 0.0)));
}

// Unpolarized Fresnel from air into a parallel dielectric. Factoring eta^2 - 1
// preserves the transmitted angle near index match at grazing incidence.
internal float slabCoatFresnel(float mu, float eta, out float muT)
{
    if (eta == 1.0) { muT = mu; return 0.0; }
    float q = sqrt((eta - 1.0) * (eta + 1.0) + mu * mu);
    muT = q / eta;
    float rs = (mu - q) / (mu + q);
    float rp = (eta * eta * mu - q) / (eta * eta * mu + q);
    return 0.5 * (rs * rs + rp * rp);
}

// One factor per direction. Together these include the 1 / eta^2 solid-angle
// conversion for the diffuse substrate and Beer absorption on both refracted paths.
internal float3 slabCoatTransmission(float mu, float eta, float3 tau, out float reflectance)
{
    float muT;
    reflectance = slabCoatFresnel(mu, eta, muT);
    return ((1.0 - reflectance) / eta) * exp(-tau / muT);
}

public struct PreparedSingleSlab
{
    public float3 normalWS;
    public float3 tangentWS;
    public float3 bitangentWS;
    public float3 woLocal;
    public float3 diffuse;
    public float3 f0;
    public float3 f90;
    public float3 fMs;
    public float3 tSubO;
    public float3 tAvg;
    public float3 fuzzColor;
    public float3 eTotalO;
    public float roughness;
    public float ax;
    public float ay;
    public float lambdaO;
    public float eSsO;
    public float eAvg;
    public float fuzzWeight;
    public float fuzzRoughness;
    public float fuzzAlpha;
    public float fuzzLambdaO;
    public float tFuzzO;
    public float pSpec;
    public float stylizedMode;
    public float3 toonParams;    // x: rampThreshold, y: rampSmoothness, z: specularWeight
    public float3 faceSdf;       // x: sdfPosX (+X right key), y: sdfNegX (-X left key), z: effective sdfWeight
    public float3 headForwardWS; // Live world-space head forward unit vector (for Face SDF)
    public float3 headRightWS;   // Live world-space head right (+X / viewer-right) unit vector (for Face SDF)
    public float auxParam0;      // Per-texel ORM.b (hair zigzag angel-ring shift / detail mask, default 0.5)
    public uint customKernel;
    public bool hasSpec;
    public bool hasDiff;
    public bool hasFuzz;
    public bool valid;

    public float3 toLocal(float3 w)
    {
        return float3(dot(tangentWS, w), dot(bitangentWS, w), dot(normalWS, w));
    }

    public float3 toWorld(float3 w)
    {
        return tangentWS * w.x + bitangentWS * w.y + normalWS * w.z;
    }

    public float3 specularDirectionalAlbedo(float mu)
    {
        if (!hasSpec) { return float3(0); }
        float2 ab = slabLookupGgxAb(roughness, mu);
        float eSs = clamp(ab.x + ab.y, 0.0, 1.0);
        return saturate(f0 * ab.x + f90 * ab.y + fMs * (1.0 - eSs));
    }

    public float3 directionalAlbedo(float mu)
    {
        float3 eSpec = specularDirectionalAlbedo(mu);
        float diffScale = customKernel == kSlabCustomKernelOrenNayar ? slabOrenNayarDirectionalScale(mu, roughness) : 1.0;
        float3 eSlab = eSpec + diffuse * diffScale * saturate(1.0 - eSpec);
        if (!hasFuzz) { return saturate(eSlab); }
        float eFuzz = slabLookupCharlieE(fuzzRoughness, mu);
        float tFuzz = saturate(1.0 - fuzzWeight * eFuzz);
        return saturate(fuzzWeight * fuzzColor * eFuzz + tFuzz * eSlab);
    }

    // Stylized PBR-Toon projected lighting response f(wo, wi) * projected_ramp(NdotL).
    // Supports:
    //   - 2-band & 3-band soft cel ramp (stylizedMode >= 0) with warm chromatic terminator band
    //   - Real-time view-driven anisotropic Kajiya-Kay dual-band Anime Hair Angel-Ring (stylizedMode < 0)
    //   - Light-aware grazing Fresnel rim light (back-rim & silhouette pop)
    //   - Back-hemisphere diffuse roll-off so studio back-rim lights never wash out front shadows
    public float3 evalStylizedToonProjected(float3 wiWS)
    {
        if (!valid) { return float3(0); }
        float3 woWS = toWorld(woLocal);
        float ndl = dot(normalWS, wiWS);
        float ndv = saturate(woLocal.z);

        float3 baseAlbedo = diffuse;
        float3 shadowTint = f0;
        float3 termTint = f90;
        float3 rimCol = fuzzColor;
        float rampThreshold = saturate(toonParams.x);
        float rampSoft = clamp(toonParams.y, 0.015, 0.50);
        float specWeight = clamp(toonParams.z, 0.0, 2.0);
        float rimStr = saturate(fuzzWeight);
        float rimExp = lerp(1.6, 5.5, saturate(fuzzRoughness));

        // 1. Controllable 2-band / 3-band Cel Ramp with optional Live-Head-Basis Face SDF override
        float rampCenter = lerp(-0.35, 0.65, rampThreshold);
        float litBand = smoothstep(rampCenter - rampSoft, rampCenter + rampSoft, ndl);
        float bandWeight = litBand;
        if (stylizedMode > 0.5) {
            float midCenter = rampCenter - 0.32;
            float midBand = smoothstep(midCenter - rampSoft * 1.15, midCenter + rampSoft * 1.15, ndl);
            float threeBandMix = saturate((stylizedMode - 0.5) * 2.0);
            bandWeight = lerp(litBand, 0.42 * midBand + 0.58 * litBand, threeBandMix);
        }

        // Roll off diffuse smoothly on back hemisphere so back-rim lights only add crisp rim
        // while Lumen GI cleanly owns deep ambient shadow fill.
        float hemiMask = smoothstep(-0.32, 0.08, ndl);
        float litGrad = saturate(ndl);

        if (faceSdf.z > 1e-4) {
            float lFwd = dot(wiWS, headForwardWS);
            float lRight = dot(wiWS, headRightWS);
            float horizLen = sqrt(lFwd * lFwd + lRight * lRight);
            float horizGate = smoothstep(0.10, 0.35, horizLen);
            float sdfW = saturate(faceSdf.z) * horizGate;
            if (sdfW > 1e-4) {
                float cosAz = clamp(lFwd / max(horizLen, 1e-5), -1.0, 1.0);
                float sinAz = lRight / max(horizLen, 1e-5);
                // Exact linear azimuth threshold in [0..1]: 0 deg front -> 0.0, 90 deg side -> 0.5, 180 deg back -> 1.0
                float angleThresh = acos(cosAz) / kSlabPi;
                // Smooth mirror selection across center plane: +X right light -> sdfPosX, -X left light -> sdfNegX
                float rightSelect = smoothstep(-0.035, 0.035, sinAz);
                float sdfVal = lerp(faceSdf.y, faceSdf.x, rightSelect);
                float sdfSoft = clamp(rampSoft * 0.20, 0.012, 0.080);
                float sdfLit = smoothstep(angleThresh - sdfSoft, angleThresh + sdfSoft, sdfVal);

                litBand = lerp(litBand, sdfLit, sdfW);
                bandWeight = lerp(bandWeight, sdfLit, sdfW);

                // Keep SDF-lit side immune to raw eye-socket/nose-crease normal dips,
                // while cleanly rolling shadowed & pure-backlit (180 deg) direct radiance to zero.
                float shadowFloor = 0.18 * smoothstep(-0.92, -0.10, lFwd);
                float litFade = smoothstep(-0.995, -0.82, lFwd);
                float sdfHemi = lerp(shadowFloor, litFade, sdfLit);
                hemiMask = lerp(hemiMask, sdfHemi, sdfW);
                litGrad = lerp(litGrad, 0.55 + 0.45 * saturate(lFwd), sdfW);
            }
        }

        float3 shadowCol = baseAlbedo * shadowTint;
        float3 litCol = baseAlbedo * (0.86 + 0.14 * litGrad);

        // Anime Metallic Horizon-Band Contrast (stylizedMode in (0.92, 0.965])
        if (stylizedMode > 0.92 && stylizedMode <= 0.965) {
            float3 reflDir = reflect(-woWS, normalWS);
            float horizonBand = smoothstep(-0.20, 0.18, reflDir.y);
            float chromeStripe = 0.62 + 0.38 * smoothstep(0.14, 0.48, abs(reflDir.y - 0.12));
            shadowCol *= 0.72;
            litCol = baseAlbedo * ((0.88 + 0.42 * horizonBand) * chromeStripe);
        } else if (stylizedMode > 0.965 && stylizedMode <= 0.975) {
            // Holographic Iridescent Prism Gem (Image-2 cyan-ice / orchid-pink / periwinkle-violet star facets)
            float3 vUp = abs(woWS.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
            float3 vRight = normalize(cross(vUp, woWS));
            float3 vOrthoUp = cross(woWS, vRight);
            float fx = dot(normalWS, vRight);
            float fy = dot(normalWS, vOrthoUp);
            float3 prismCyan   = float3(0.56, 0.85, 1.00);
            float3 prismPink   = float3(0.98, 0.66, 0.96);
            float3 prismViolet = float3(0.64, 0.56, 0.99);
            float3 prismIce    = float3(0.92, 0.97, 1.00);
            float lrMix = smoothstep(-0.22, 0.22, fx);
            float udMix = smoothstep(-0.22, 0.22, fy);
            float3 topCol = lerp(prismCyan, prismPink, lrMix);
            float3 botCol = lerp(prismCyan * 0.76 + prismViolet * 0.34, prismViolet * 0.66 + prismPink * 0.42, lrMix);
            float3 prismCol = lerp(botCol, topCol, udMix);
            prismCol = lerp(prismCol, prismIce, smoothstep(0.50, 0.96, 1.0 - ndv) * 0.28);
            shadowCol = prismCol * shadowTint * 0.98;
            litCol = prismCol * (0.74 + 0.24 * litGrad);
        } else if (stylizedMode > 0.975) {
            // Faceted Anime Gem / Pearl: rich jewel-depth shadow + bright top plane
            shadowCol *= 0.80;
            litCol = baseAlbedo * (0.94 + 0.18 * litGrad);
        }

        float3 toonDiffuse = lerp(shadowCol, litCol, bandWeight);

        // 2. Warm / Chromatic Terminator Band peaking strictly along the lit-shadow boundary
        float termBell = 4.0 * litBand * (1.0 - litBand);
        float termStrength = (stylizedMode >= 0.0 && stylizedMode <= 0.5)
            ? (stylizedMode * 2.0)
            : (stylizedMode < 0.0 ? 0.62 : (stylizedMode > 0.92 ? 0.42 : 0.58));
        float3 termBoost = float3(0.58) + 0.92 * termTint;
        toonDiffuse = lerp(toonDiffuse, toonDiffuse * termBoost, saturate(termBell * termStrength * 0.68));

        float3 outRadiance = toonDiffuse * (hemiMask * 0.78 / kSlabPi);

        // 2B. Stylized Anime Skin Chromatic Subsurface Scattering (SSS — Head & Body Skin only):
        //     Injects living hemoglobin red-coral wrap scatter strictly in the shadow/terminator,
        //     curved cheek/jaw grazing zones, and backlit translucency — never blowing out the lit front center!
        bool isToonSkin = (faceSdf.z > 1e-4) || (stylizedMode >= 0.35 && stylizedMode <= 0.50);
        if (isToonSkin) {
            // Terminator & shadow-side chromatic hemoglobin wrap (zero flat washout on front-lit nose!)
            float sssWrap = smoothstep(-0.46, 0.48, ndl) * (1.0 - 0.82 * litBand);
            // Soft rosy translucent cheek/jawline grazing bloom (peaks gently on curved sides, 0 at dead center)
            float cheekGrazing = pow(1.0 - ndv, 2.05) * smoothstep(-0.32, 0.48, ndl);
            float backTrans = smoothstep(-0.65, 0.35, dot(-woWS, wiWS)) * pow(1.0 - ndv, 2.15);
            // Hemoglobin SSS tint: high-R coral-strawberry glow (matches Image-2 skin shadow [0.94, 0.65, 0.71])
            float3 sssBlood = lerp(float3(1.00, 0.42, 0.46), termTint, 0.45);
            float3 sssRosy  = float3(1.00, 0.68, 0.66);
            float3 sssBounce = baseAlbedo * sssBlood * (sssWrap * 0.28 + cheekGrazing * 0.16)
                             + baseAlbedo * sssRosy * (backTrans * 0.14);
            // Subtle warm rosy undertone on lit skin so ACES never drains skin into cool beige
            float3 rosyLit = float3(1.025, 0.992, 0.988);
            outRadiance = outRadiance * rosyLit + sssBounce / kSlabPi;
        }

        // 3. Stylized Specular Archetypes:
        //    - stylizedMode < 0.0        : Real-Time View-Driven Zigzag Dual-Band Anime Hair Angel-Ring
        //    - stylizedMode in [0, 0.50] : Soft Cel Skin Specular
        //    - stylizedMode in (0.50,0.78]: Anisotropic Cross-Weave Silk / Satin Sheen
        //    - stylizedMode in (0.78,0.92]: Plush Charlie-Inspired Royal Velvet Microfiber Bloom
        //    - stylizedMode in (0.92,0.965]: Stepped Anime Metallic Razor Cutout ("高光切边")
        //    - stylizedMode > 0.965      : Faceted Anime Gem / Pearl Internal Caustic + Diamond Cutout
        float3 hSum = wiWS + woWS;
        float hLen2 = dot(hSum, hSum);
        if (specWeight > 1e-4 && hLen2 > 1e-12) {
            float3 h = hSum * rsqrt(hLen2);
            if (stylizedMode < 0.0) {
                // Crisp Cel-Cut Real-Time View-Driven Anime Angel-Ring (Image-2 / Hoyoverse style):
                // Uses sharp multi-scale zigzag flame-tooth shift contour in auxParam0 (ORM.b) to carve
                // gleaming ice-white brushstroke flame-petals + thin upper sparkle flecks across bangs,
                // crown, and braided buns that glide naturally as the camera orbits!
                float angelStrength = saturate(-stylizedMode);
                float3 hairDir = bitangentWS;
                float toothShift = (auxParam0 - 0.5) * 0.26;
                float flameMask = smoothstep(0.22, 0.84, auxParam0);
                float shift1 = -0.32 + 0.16 * ndv + toothShift;
                float shift2 = -0.54 + 0.14 * ndv + toothShift * 0.72;
                float3 t1 = normalize(hairDir + normalWS * shift1);
                float3 t2 = normalize(hairDir + normalWS * shift2);
                float th1 = dot(t1, h);
                float th2 = dot(t2, h);
                float sinTH1 = sqrt(max(1.0 - th1 * th1, 0.0));
                float sinTH2 = sqrt(max(1.0 - th2 * th2, 0.0));

                // Tight compact anime halo band (~12-16% height) preserving rich periwinkle crown & pink tips
                float exp1 = lerp(240.0, 118.0, roughness);
                float exp2 = lerp(340.0, 175.0, roughness);
                float rawRing1 = pow(sinTH1, exp1);
                float rawRing2 = pow(sinTH2, exp2);

                // Crisp cel-shaded flame-petal cutout + soft lavender halo fringe + dainty upper sparkle flecks
                float ring1Soft  = smoothstep(0.22, 0.44, rawRing1 * (0.76 + 0.36 * flameMask));
                float ring1Crisp = smoothstep(0.48, 0.60, rawRing1 * (0.72 + 0.52 * flameMask));
                float ring2Fleck = smoothstep(0.58, 0.70, rawRing2 * (0.62 + 0.68 * flameMask));
                float litGate = smoothstep(-0.04, 0.26, ndl) * smoothstep(0.18, 0.44, ndv);

                float eCore  = ring1Crisp * 0.46 * specWeight * angelStrength * litGate;
                float eSoft  = ring1Soft  * 0.16 * specWeight * angelStrength * litGate;
                float eFleck = ring2Fleck * 0.24 * specWeight * angelStrength * litGate;
                float3 iceLilac = float3(0.96, 0.93, 1.00);
                float3 haloTint = lerp(baseAlbedo * 0.45 + float3(0.55, 0.54, 0.98), rimCol, 0.45);
                float3 ringTotal = iceLilac * (eCore / (1.0 + 0.48 * eCore))
                                 + haloTint * (eSoft / (1.0 + 0.60 * eSoft))
                                 + iceLilac * (eFleck / (1.0 + 0.55 * eFleck));

                // Subtle airy backlit lavender-pink edge scatter along flowing hair tips
                float backScatter = smoothstep(-0.72, 0.36, dot(-woWS, wiWS)) * pow(1.0 - ndv, 2.2);
                float3 tipGlow = lerp(baseAlbedo, termTint, 0.55) * (backScatter * 0.14 * angelStrength);
                outRadiance += (ringTotal + tipGlow) / kSlabPi;
            } else if (stylizedMode > 0.965 && stylizedMode <= 0.975) {
                // Holographic Iridescent Prism Gem: internal cyan/pink dispersion + razor white star ridge glint
                float ndh = saturate(dot(normalWS, h));
                float oppLight = saturate(dot(normalWS, -wiWS) * 0.55 + 0.45);
                float3 reflDir = reflect(-woWS, normalWS);
                float dispPhase = saturate(0.5 + 0.85 * dot(reflDir, normalize(wiWS + float3(0.20, 0.40, 0.0))));
                float3 dispTint = lerp(float3(0.30, 0.90, 1.00), float3(1.00, 0.52, 0.94), dispPhase);
                float internalStep = smoothstep(0.18, 0.64, oppLight * (0.55 + 0.45 * (1.0 - ndv)));
                float specExp = lerp(165.0, 28.0, roughness);
                float rawSpec = pow(ndh, specExp);
                float razorFacet = smoothstep(0.48, 0.58, rawSpec) * 0.95;
                float starPin = smoothstep(0.80, 0.86, pow(ndh, specExp * 2.2)) * 0.88;
                float litGate = smoothstep(-0.20, 0.16, ndl);
                float3 prismGlow = dispTint * (internalStep * 0.58 * specWeight);
                float3 prismSpec = lerp(float3(1.0), rimCol, 0.25) * ((razorFacet + starPin) * specWeight * litGate * 0.82);
                float3 gemTotal = prismGlow + prismSpec;
                gemTotal = gemTotal / (float3(1.0) + 0.30 * gemTotal);
                outRadiance += gemTotal / kSlabPi;
            } else if (stylizedMode > 0.975) {
                // Faceted Anime Gem / Pearl: opposite-facet internal caustic glow + diamond-hard specular cutout
                float ndh = saturate(dot(normalWS, h));
                float oppLight = saturate(dot(normalWS, -wiWS) * 0.60 + 0.40);
                float internalGlow = pow(oppLight, 2.0) * (0.45 + 0.55 * pow(1.0 - ndv, 1.35));
                float internalStep = lerp(internalGlow, smoothstep(0.24, 0.64, internalGlow), 0.55);
                float specExp = lerp(180.0, 32.0, roughness);
                float rawSpec = pow(ndh, specExp);
                float razorFacet = smoothstep(0.56, 0.64, rawSpec) * 0.92;
                float starPin = smoothstep(0.84, 0.89, pow(ndh, specExp * 2.4)) * 0.80;
                float litGate = smoothstep(-0.15, 0.18, ndl);
                float3 jewelInner = termTint * (internalStep * 0.48 * specWeight);
                float3 jewelSpec = lerp(float3(1.0), rimCol, 0.35) * ((razorFacet + starPin) * specWeight * litGate * 0.72);
                float3 gemTotal = jewelInner + jewelSpec;
                gemTotal = gemTotal / (float3(1.0) + 0.32 * gemTotal);
                outRadiance += gemTotal / kSlabPi;
            } else if (stylizedMode > 0.92) {
                // Stylized Anime Metal: 2-tier razor-sharp stepped specular edge cutout ("刀切高光")
                float ndh = saturate(dot(normalWS, h));
                float specExp = lerp(140.0, 22.0, roughness);
                float rawSpec = pow(ndh, specExp);
                float midSheen = smoothstep(0.18, 0.30, rawSpec) * 0.36;
                float razorCut = smoothstep(0.54, 0.62, rawSpec) * 0.85;
                float glintPin = smoothstep(0.82, 0.88, pow(ndh, specExp * 2.2)) * 0.65;
                float litGate = smoothstep(-0.08, 0.22, ndl);
                float3 goldMidCol = lerp(baseAlbedo, rimCol, 0.45);
                float3 goldBladeCol = lerp(float3(1.0, 0.97, 0.86), rimCol, 0.30);
                float3 metalSpec = (goldMidCol * midSheen + goldBladeCol * (razorCut + glintPin)) * (specWeight * litGate * 0.58);
                metalSpec = metalSpec / (float3(1.0) + 0.35 * metalSpec);
                outRadiance += metalSpec / kSlabPi;
            } else if (stylizedMode > 0.78) {
                // Plush Royal Velvet / Velour: Charlie-inspired grazing microfiber sheen gated to lit folds
                float ndh = saturate(dot(normalWS, h));
                float sinH = sqrt(max(1.0 - ndh * ndh, 0.0));
                float velvetInv = pow(sinH, lerp(3.2, 1.6, roughness)) * pow(1.0 - ndv, 1.35);
                float napLobe = pow(ndh, lerp(28.0, 8.0, roughness)) * 0.32;
                float plushBand = smoothstep(0.20, 0.56, velvetInv) * 0.58 + smoothstep(0.32, 0.66, napLobe) * 0.22;
                float litGate = litBand * smoothstep(0.06, 0.38, ndl);
                float3 velvetCol = lerp(baseAlbedo * 0.45 + termTint * 0.55, rimCol, 0.58);
                float3 velvetSpec = velvetCol * (plushBand * specWeight * litGate * 0.62);
                velvetSpec = velvetSpec / (float3(1.0) + 0.45 * velvetSpec);
                outRadiance += velvetSpec / kSlabPi;
            } else if (stylizedMode > 0.50) {
                // Anisotropic Silk / Satin: cross-weave stretched ribbon + crisp shimmering glint core
                float ht = dot(tangentWS, h);
                float hb = dot(bitangentWS, h);
                float ndh = saturate(dot(normalWS, h));
                float anisoAmt = saturate((stylizedMode - 0.50) / 0.28);
                float rBase = max(roughness, 0.14);
                float aT = max(rBase * lerp(0.85, 0.34, anisoAmt), 0.06);
                float aB = max(rBase * lerp(1.10, 1.65, anisoAmt), 0.14);
                float invDenom = rcp(max(ndh * ndh, 0.06));
                float anisoExp = -(ht * ht / (aT * aT) + hb * hb / (aB * aB)) * invDenom * 0.32;
                float anisoLobe = exp(max(anisoExp, -20.0)) * saturate(ndh * 2.2);
                float broadSheen = smoothstep(0.14, 0.48, anisoLobe) * 0.24;
                float crispGlint = smoothstep(0.62, 0.80, anisoLobe) * 0.42;
                float litGate = (0.20 + 0.80 * litBand) * smoothstep(0.02, 0.28, ndl);
                float3 silkEdgeCol = lerp(termTint, rimCol, 0.62);
                float3 silkCoreCol = lerp(float3(1.0), rimCol, 0.35);
                float3 silkSpec = (silkEdgeCol * broadSheen + silkCoreCol * crispGlint) * (specWeight * litGate * 0.48);
                silkSpec = silkSpec / (float3(1.0) + 0.45 * silkSpec);
                outRadiance += silkSpec / kSlabPi;
            } else {
                float ndh = saturate(dot(normalWS, h));
                float specExp = lerp(110.0, 10.0, roughness);
                float rawSpec = pow(ndh, specExp);
                float celSpec = lerp(rawSpec, smoothstep(0.30, 0.58, rawSpec), 0.65);
                float litGate = litBand * saturate(ndl * 2.5);
                float3 specTint = lerp(float3(1.0), rimCol, 0.65);
                outRadiance += specTint * (celSpec * specWeight * litGate * 0.30 / kSlabPi);
            }
        }

        // 4. Light-Aware Stylized Grazing Rim Light (pops strongly under back/side rim lights)
        if (rimStr > 1e-4) {
            float rawRim = pow(1.0 - ndv, rimExp);
            float crispRim = lerp(rawRim, smoothstep(0.20, 0.58, rawRim), 0.58);
            float backAlignment = saturate(dot(-woWS, wiWS) * 0.5 + 0.5);
            float rimGate = smoothstep(-0.85, 0.35, ndl) * (0.35 + 0.65 * backAlignment);
            outRadiance += rimCol * (crispRim * rimStr * rimGate * 0.52 / kSlabPi);
        }

        return max(outRadiance, float3(0));
    }

    public float3 evalGF2Projected(float3 wiWS, bool keyLight, out float3 inShadow)
    {
        // The scene material source has already sampled the directional
        // maps. Secondary lights use Vivid's wrapped local-light response.
        float3 L = toLocal(wiWS);
        float metalness = fuzzWeight;
        float3 reflectance = lerp(float3(0.04), diffuse, metalness);
        float3 specular = Metallic.GF2::specular(woLocal, L, reflectance, roughness, stylizedMode,
            fuzzRoughness, toonParams.x, fuzzColor * (toonParams.y * (1.0 - metalness)));
        if (keyLight) {
            inShadow = f90 + specular * auxParam0;
            return f0 + specular;
        }
        inShadow = float3(0);
        float3 kD = Metallic.GF2::diffuseEnergy(reflectance, roughness, saturate(woLocal.z), metalness);
        float wrap = toonParams.z;
        float wrapped = saturate((L.z + wrap) / (1.0 + wrap));
        float3 local = diffuse * kD * ((1.0 - metalness) * wrapped / kSlabPi);
        return local + specular;
    }

    public float3 evalBrdf(float3 wiWS, out float pdf, out uint flags, float coatIOR = 0.0)
    {
        pdf = 0.0;
        flags = 0u;
        if (!valid) { return float3(0); }
        float3 wiLocal = toLocal(wiWS);
        float muI = wiLocal.z;
        float muO = woLocal.z;
        if (muI <= 0.0 || muO <= 0.0) { return float3(0); }
        if (customKernel == kSlabCustomKernelGF2Toon) {
            flags = kBSDFReflection | kBSDFDiffuse | kBSDFGlossy;
            pdf = muI / kSlabPi;
            float3 unused;
            return evalGF2Projected(wiWS, false, unused) / max(muI, 0.08);
        }
        if (customKernel == kSlabCustomKernelStylizedToon) {
            flags = kBSDFReflection | kBSDFDiffuse | (toonParams.z > 1e-4 ? kBSDFGlossy : 0u);
            pdf = muI / kSlabPi;
            return evalStylizedToonProjected(wiWS) / max(muI, 0.08);
        }

        float3 fSlab = float3(0);
        float pdfSpec = 0.0;
        float pdfDiff = muI / kSlabPi;

        if (hasSpec) {
            float3 hSum = wiLocal + woLocal;
            float hLen2 = dot(hSum, hSum);
            if (hLen2 > 1e-12) {
                float3 h = hSum * rsqrt(hLen2);
                if (h.z > 0.0) {
                    float u = saturate(dot(woLocal, h));
                    float oneMinusU = 1.0 - u;
                    float fc = oneMinusU * oneMinusU;
                    fc = fc * fc * oneMinusU;
                    float3 fresnel = f0 + (f90 - f0) * fc;
                    if (coatIOR > 0.0) {
                        float muT;
                        // For unit vectors, |wi + wo| / 2 equals dot(wo, h). Use its
                        // symmetric form near index match, where Fresnel is steep.
                        fresnel = float3(slabCoatFresnel(min(0.5 * sqrt(hLen2), 1.0), coatIOR, muT));
                    }
                    float d = slabGgxD(h, ax, ay);
                    float lambdaI = slabGgxLambda(wiLocal, ax, ay);
                    float g2 = rcp(1.0 + lambdaI + lambdaO);
                    fSlab += fresnel * (d * g2 / max(4.0 * muI * muO, 1e-12));
                    float g1O = rcp(1.0 + lambdaO);
                    pdfSpec = d * g1O / max(4.0 * muO, 1e-12);
                }
            }
            // The dielectric interface models single GGX scattering. The substrate
            // has its own transmitted path, not the ordinary Slab compensation LUT.
            if (coatIOR > 0.0) {
                flags = kBSDFReflection | kBSDFGlossy;
                pdf = pdfSpec;
                return fSlab;
            }
            float2 abI = slabLookupGgxAb(roughness, muI);
            float eSsI = clamp(abI.x + abI.y, 0.0, 1.0);
            if (eAvg < 0.9999) {
                fSlab += fMs * ((1.0 - eSsI) * (1.0 - eSsO) / max(kSlabPi * (1.0 - eAvg), 1e-4));
            }
            if (hasDiff) {
                float3 eSpecI = saturate(f0 * abI.x + f90 * abI.y + fMs * (1.0 - eSsI));
                float3 tSubI = saturate(1.0 - eSpecI);
                float diffMod = customKernel == kSlabCustomKernelOrenNayar ? slabOrenNayarFactor(wiLocal, woLocal, roughness) : 1.0;
                fSlab += (diffuse / kSlabPi) * diffMod * (tSubI * tSubO / max(tAvg, float3(1e-4)));
            }
            flags |= kBSDFReflection | kBSDFGlossy;
            if (hasDiff) { flags |= kBSDFDiffuse; }
        } else if (hasDiff) {
            float diffMod = customKernel == kSlabCustomKernelOrenNayar ? slabOrenNayarFactor(wiLocal, woLocal, roughness) : 1.0;
            fSlab = (diffuse / kSlabPi) * diffMod;
            flags |= kBSDFReflection | kBSDFDiffuse;
        }

        if (hasFuzz) {
            float3 hSum = wiLocal + woLocal;
            float hLen2 = dot(hSum, hSum);
            float3 fFuzz = float3(0);
            if (hLen2 > 1e-12) {
                float3 h = hSum * rsqrt(hLen2);
                float sin2H = max(1.0 - h.z * h.z, 1e-6);
                float invR = rcp(fuzzAlpha);
                float dCharlie = (2.0 + invR) * pow(sin2H, 0.5 * invR) / (2.0 * kSlabPi);
                float lambdaI = slabCharlieLambda(muI, fuzzAlpha);
                float gCharlie = rcp(1.0 + lambdaI + fuzzLambdaO);
                fFuzz = fuzzColor * (fuzzWeight * dCharlie * gCharlie / max(4.0 * muI * muO, 1e-12));
            }
            float eFuzzI = slabLookupCharlieE(fuzzRoughness, muI);
            float tFuzzI = saturate(1.0 - fuzzWeight * eFuzzI);
            fSlab = fFuzz + (tFuzzI * tFuzzO) * fSlab;
            flags |= kBSDFReflection | kBSDFDiffuse;
        }

        if (flags == 0u) { flags = kBSDFReflection | kBSDFDiffuse; }
        pdf = lerp(pdfDiff, pdfSpec, pSpec);
        return fSlab;
    }

    public float3 sampleDirection(float3 random)
    {
        if (hasSpec && (pSpec >= 1.0 || random.z < pSpec)) {
            float3 h = slabSampleGgxVndf(woLocal, ax, ay, random.xy);
            float3 wiLocal = reflect(-woLocal, h);
            // The VNDF also samples reflections below this slab's horizon.
            // They carry zero throughput, including when the other slab is visible.
            return wiLocal.z > 0.0 ? normalize(toWorld(wiLocal)) : float3(0);
        }
        return normalize(toWorld(slabSampleCosineHemisphere(random.xy)));
    }
};

// Compact, NaN-free bit-packing for StylizedToon Face SDF inside SingleSlabClosure.normal.w (keeps 112B/224B ABI).
public float packStylizedFaceSdf(float sdfPosX, float sdfNegX, float sdfWeight)
{
    float w = saturate(sdfWeight);
    if (w <= 1e-4) { return 0.0; }
    uint l10 = uint(round(saturate(sdfPosX) * 1023.0)) & 0x3ffu;
    uint r10 = uint(round(saturate(sdfNegX) * 1023.0)) & 0x3ffu;
    uint w8  = clamp(uint(round(w * 255.0)), 1u, 255u) & 0xffu;
    // Top nibble 0x3 guarantees positive normal IEEE-754 float (exponent in [96..127]), zero NaN/Inf/denorm.
    uint bits = 0x30000000u | (w8 << 20u) | (r10 << 10u) | l10;
    return asfloat(bits);
}

internal bool unpackStylizedFaceSdf(float packed, out float sdfPosX, out float sdfNegX, out float sdfWeight)
{
    uint bits = asuint(packed);
    if ((bits & 0xf0000000u) != 0x30000000u) {
        sdfPosX = 0.0;
        sdfNegX = 0.0;
        sdfWeight = 0.0;
        return false;
    }
    sdfPosX   = float(bits & 0x3ffu) * (1.0 / 1023.0);
    sdfNegX   = float((bits >> 10u) & 0x3ffu) * (1.0 / 1023.0);
    sdfWeight = float((bits >> 20u) & 0xffu) * (1.0 / 255.0);
    return sdfWeight > 1e-4;
}

// Lossless full-float32 orthonormal (headForwardWS, headRightWS) packing into float4(forwardWS, rollAngle).
public float4 packStylizedHeadBasis(float3 headForwardWS, float3 headRightWS)
{
    float3 fwd = dot(headForwardWS, headForwardWS) > 1e-12 ? normalize(headForwardWS) : float3(0.0, 0.0, 1.0);
    float3 refUp = abs(fwd.y) < 0.995 ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, -1.0);
    float3 refRight = normalize(cross(refUp, fwd));
    float3 refOrthoUp = cross(fwd, refRight);
    float3 rightOrtho = headRightWS - fwd * dot(headRightWS, fwd);
    float3 rightN = dot(rightOrtho, rightOrtho) > 1e-12 ? normalize(rightOrtho) : refRight;
    float roll = atan2(dot(rightN, refOrthoUp), dot(rightN, refRight));
    return float4(fwd, roll);
}

internal void unpackStylizedHeadBasis(float4 packed, out float3 headForwardWS, out float3 headRightWS)
{
    float3 fwd = dot(packed.xyz, packed.xyz) > 1e-12 ? normalize(packed.xyz) : float3(0.0, 0.0, 1.0);
    float3 refUp = abs(fwd.y) < 0.995 ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, -1.0);
    float3 refRight = normalize(cross(refUp, fwd));
    float3 refOrthoUp = cross(fwd, refRight);
    headForwardWS = fwd;
    headRightWS = normalize(refRight * cos(packed.w) + refOrthoUp * sin(packed.w));
}

// NaN-free bit-packing for non-FaceSDF StylizedToon per-texel aux params (ORM.b hair shift / detail) in normal.w.
// Top nibble 0x4 guarantees IEEE-754 positive normal float (exponent in [128..143]), keeping tangent untouched!
public float packStylizedAuxParam(float aux0, float aux1)
{
    uint a12 = uint(round(saturate(aux0) * 4095.0)) & 0xfffu;
    uint b12 = uint(round(saturate(aux1) * 4095.0)) & 0xfffu;
    uint bits = 0x40000000u | (b12 << 12u) | a12;
    return asfloat(bits);
}

internal bool unpackStylizedAuxParam(float packed, out float aux0, out float aux1)
{
    uint bits = asuint(packed);
    if ((bits & 0xf0000000u) != 0x40000000u) {
        aux0 = 0.5;
        aux1 = 0.0;
        return false;
    }
    aux0 = float(bits & 0xfffu) * (1.0 / 4095.0);
    aux1 = float((bits >> 12u) & 0xfffu) * (1.0 / 4095.0);
    return true;
}

internal PreparedSingleSlab prepareSingleSlab(SlabRecord slab, float4 normalAndAux, float4 tangentWS, float3 woWS, float coatIOR = 0.0)
{
    PreparedSingleSlab p = (PreparedSingleSlab)0;
    uint customKernel = uint(round(max(slab.fuzzColor.w, 0.0)));
    float sdfPosX = 0.0, sdfNegX = 0.0, sdfWeight = 0.0;
    bool hasFaceSdf = (customKernel == kSlabCustomKernelStylizedToon) &&
        unpackStylizedFaceSdf(normalAndAux.w, sdfPosX, sdfNegX, sdfWeight);
    float aux0 = 0.5, aux1 = 0.0;
    if (!hasFaceSdf && customKernel == kSlabCustomKernelStylizedToon) {
        unpackStylizedAuxParam(normalAndAux.w, aux0, aux1);
    }

    float3 normalWS = normalAndAux.xyz;
    float3 n = dot(normalWS, normalWS) > 1e-12 ? normalize(normalWS) : float3(0, 0, 1);
    float4 geomTangent = hasFaceSdf ? float4(0, 0, 0, 1) : tangentWS;
    float3 t = geomTangent.xyz - n * dot(geomTangent.xyz, n);
    if (dot(t, t) < 1e-12) {
        float3 axis = abs(n.z) < 0.999 ? float3(0, 0, 1) : float3(0, 1, 0);
        t = cross(axis, n);
    }
    t = normalize(t);
    float3 b = cross(n, t) * (geomTangent.w < 0.0 ? -1.0 : 1.0);

    p.normalWS = n;
    p.tangentWS = t;
    p.bitangentWS = b;
    p.woLocal = float3(dot(t, woWS), dot(b, woWS), dot(n, woWS));
    if (p.woLocal.z <= 0.0) { return p; }
    p.valid = true;

    p.diffuse = saturate(slab.diffuseRoughness.xyz);
    p.roughness = saturate(slab.diffuseRoughness.w);
    p.f0 = saturate(slab.f0Anisotropy.xyz);
    p.f90 = saturate(slab.f90FuzzWeight.xyz);
    p.fuzzWeight = saturate(slab.f90FuzzWeight.w);
    p.fuzzRoughness = saturate(slab.opticalDepthFuzzRoughness.w);
    p.fuzzColor = saturate(slab.fuzzColor.xyz);
    p.customKernel = customKernel;
    p.stylizedMode = clamp(slab.f0Anisotropy.w, -1.0, 1.0);
    p.toonParams = max(slab.opticalDepthFuzzRoughness.xyz, float3(0.0));
    p.auxParam0 = aux0;
    if (hasFaceSdf) {
        p.faceSdf = float3(sdfPosX, sdfNegX, sdfWeight);
        unpackStylizedHeadBasis(tangentWS, p.headForwardWS, p.headRightWS);
    } else {
        p.faceSdf = float3(0.0);
        p.headForwardWS = float3(0.0, 0.0, 1.0);
        p.headRightWS = float3(1.0, 0.0, 0.0);
    }

    if (customKernel == kSlabCustomKernelGF2Toon) {
        // Lit and shaded responses are linear HDR quantities.
        p.f0 = slab.f0Anisotropy.rgb;
        p.f90 = slab.f90FuzzWeight.rgb;
        p.auxParam0 = normalAndAux.w;
    }
    if (customKernel == kSlabCustomKernelStylizedToon || customKernel == kSlabCustomKernelGF2Toon) {
        p.hasDiff = true;
        p.hasSpec = false;
        p.hasFuzz = false;
        p.tSubO = float3(1.0);
        p.tAvg = float3(1.0);
        p.tFuzzO = 1.0;
        p.eTotalO = saturate(p.diffuse);
        p.pSpec = 0.0;
        return p;
    }

    p.hasDiff = any(p.diffuse > float3(0));
    p.hasSpec = any(p.f0 > float3(0)) || any(p.f90 > float3(0));
    p.hasFuzz = p.fuzzWeight > 0.0 && any(p.fuzzColor > float3(0));

    float alpha = max(p.roughness * p.roughness, kSlabMinAlpha);
    float aniso = clamp(slab.f0Anisotropy.w, -0.99, 0.99);
    float aspect = sqrt(1.0 - 0.9 * abs(aniso));
    if (aniso >= 0.0) {
        p.ax = max(alpha / aspect, kSlabMinAlpha);
        p.ay = max(alpha * aspect, kSlabMinAlpha);
    } else {
        p.ax = max(alpha * aspect, kSlabMinAlpha);
        p.ay = max(alpha / aspect, kSlabMinAlpha);
    }

    if (coatIOR > 0.0) {
        float reflectance;
        p.tSubO = slabCoatTransmission(p.woLocal.z, coatIOR, slab.opticalDepthFuzzRoughness.xyz, reflectance);
        p.eTotalO = float3(reflectance);
        p.lambdaO = slabGgxLambda(p.woLocal, p.ax, p.ay);
        p.pSpec = p.hasSpec ? 1.0 : 0.0;
        return p;
    }

    float3 eSpecO = float3(0);
    if (p.hasSpec) {
        p.lambdaO = slabGgxLambda(p.woLocal, p.ax, p.ay);
        float2 abO = slabLookupGgxAb(p.roughness, p.woLocal.z);
        float2 abAvg = slabLookupGgxAvgAb(p.roughness);
        p.eSsO = clamp(abO.x + abO.y, 0.0, 1.0);
        p.eAvg = clamp(abAvg.x + abAvg.y, 0.0, 1.0);
        float3 fAvg = (20.0 / 21.0) * p.f0 + (1.0 / 21.0) * p.f90;
        p.fMs = (fAvg * fAvg * p.eAvg) / max(float3(1.0) - fAvg * (1.0 - p.eAvg), float3(1e-4));
        eSpecO = saturate(p.f0 * abO.x + p.f90 * abO.y + p.fMs * (1.0 - p.eSsO));
        float3 eSpecAvg = saturate(p.f0 * abAvg.x + p.f90 * abAvg.y + p.fMs * (1.0 - p.eAvg));
        p.tSubO = saturate(1.0 - eSpecO);
        p.tAvg = saturate(1.0 - eSpecAvg);
    } else {
        p.tSubO = float3(1.0);
        p.tAvg = float3(1.0);
    }

    float diffScaleO = p.customKernel == kSlabCustomKernelOrenNayar ? slabOrenNayarDirectionalScale(p.woLocal.z, p.roughness) : 1.0;
    float3 eSlabO = eSpecO + p.diffuse * diffScaleO * p.tSubO;
    if (p.hasFuzz) {
        p.fuzzAlpha = max(p.fuzzRoughness * p.fuzzRoughness, 0.02);
        p.fuzzLambdaO = slabCharlieLambda(p.woLocal.z, p.fuzzAlpha);
        float eFuzzO = slabLookupCharlieE(p.fuzzRoughness, p.woLocal.z);
        p.tFuzzO = saturate(1.0 - p.fuzzWeight * eFuzzO);
        p.eTotalO = saturate(p.fuzzWeight * p.fuzzColor * eFuzzO + p.tFuzzO * eSlabO);
    } else {
        p.tFuzzO = 1.0;
        p.eTotalO = saturate(eSlabO);
    }

    if (!p.hasSpec) {
        p.pSpec = 0.0;
    } else if (!p.hasDiff && !p.hasFuzz) {
        p.pSpec = 1.0;
    } else {
        float wSpec = slabLuminance(eSpecO);
        float wDiff = slabLuminance(p.diffuse * diffScaleO * p.tSubO) + (p.hasFuzz ? p.fuzzWeight * slabLuminance(p.fuzzColor) * (1.0 - p.tFuzzO) : 0.0);
        p.pSpec = clamp(wSpec / max(wSpec + wDiff, 1e-6), 0.1, 0.9);
    }
    return p;
}

public struct SlabPreparedClosure : IPreparedSurfaceClosure
{
    public PreparedSingleSlab top;
    public PreparedSingleSlab bottom;
    public float3 opticalDepth;
    public float3 primaryNormalWS;
    public uint operation;
    public float weight;
    public float pFirst;
    public float coatIOR;

    public float3 shadingNormal() { return primaryNormalWS; }

    public override float3 evalProjected(float3 wiWS)
    {
        float3 unused;
        return evalDirectProjected(wiWS, false, unused);
    }

    public override float3 evalDirectProjected(float3 wiWS, bool keyLight, out float3 inShadow)
    {
        inShadow = float3(0);
        if (operation == 0u) {
            if (!top.valid) { return float3(0); }
            if (top.customKernel == kSlabCustomKernelGF2Toon) {
                return top.evalGF2Projected(wiWS, keyLight, inShadow);
            }
            if (top.customKernel == kSlabCustomKernelStylizedToon) {
                return top.evalStylizedToonProjected(wiWS);
            }
            return eval(wiWS).f * abs(dot(primaryNormalWS, wiWS));
        }
        if (top.customKernel == kSlabCustomKernelStylizedToon || bottom.customKernel == kSlabCustomKernelStylizedToon) {
            float3 fA = top.valid
                ? (top.customKernel == kSlabCustomKernelStylizedToon
                    ? top.evalStylizedToonProjected(wiWS)
                    : eval(wiWS).f * abs(dot(top.normalWS, wiWS)))
                : float3(0);
            float3 fB = bottom.valid
                ? (bottom.customKernel == kSlabCustomKernelStylizedToon
                    ? bottom.evalStylizedToonProjected(wiWS)
                    : eval(wiWS).f * abs(dot(bottom.normalWS, wiWS)))
                : float3(0);
            return operation == 1u ? lerp(fA, fB, weight) : max(fA, fB);
        }
        return eval(wiWS).f * abs(dot(primaryNormalWS, wiWS));
    }

    public BSDFEval eval(float3 wiWS)
    {
        BSDFEval result = (BSDFEval)0;
        if (operation == 0u) {
            if (!top.valid) { return result; }
            float pdf;
            uint flags;
            result.f = top.evalBrdf(wiWS, pdf, flags);
            result.pdf = pdf;
            result.flags = flags;
            return result;
        }

        float pdfA = 0.0, pdfB = 0.0;
        uint flagsA = 0u, flagsB = 0u;
        float3 fA = top.evalBrdf(wiWS, pdfA, flagsA, coatIOR);
        float3 fB = bottom.evalBrdf(wiWS, pdfB, flagsB);
        if (pdfA <= 0.0 && pdfB <= 0.0) { return result; }

        if (operation == 1u) {
            // Horizontal Mix of scattering functions (supports distinct normals).
            result.f = (1.0 - weight) * fA + weight * fB;
        } else if (coatIOR > 0.0) {
            // Both leaves share an oriented normal. Only the first round trip is modeled.
            float reflectance;
            float3 tI = slabCoatTransmission(dot(top.normalWS, wiWS), coatIOR, opticalDepth, reflectance);
            result.f = fA + tI * top.tSubO * fB;
        } else if (operation == 2u) {
            // Vertical Layer: top BSDF + symmetric transmission through top directional albedo and medium optical depth.
            float muITop = dot(top.normalWS, wiWS);
            float muOTop = top.woLocal.z;
            if (muITop > 0.0 && muOTop > 0.0) {
                float3 tTopI = saturate(1.0 - top.directionalAlbedo(muITop));
                float3 tTopO = saturate(1.0 - top.eTotalO);
                float pathLength = rcp(max(muITop, 1e-6)) + rcp(max(muOTop, 1e-6));
                float3 medium = exp(-opticalDepth * pathLength);
                result.f = fA + (tTopI * tTopO * medium) * fB;
            } else {
                result.f = fA;
            }
        }
        result.pdf = pFirst * pdfA + (1.0 - pFirst) * pdfB;
        result.flags = flagsA | flagsB;
        if (result.flags == 0u) { result.flags = kBSDFReflection | kBSDFDiffuse; }
        return result;
    }

    public BSDFSample sample(float3 random)
    {
        BSDFSample result = (BSDFSample)0;
        bool anyValid = top.valid || (operation != 0u && bottom.valid);
        if (!anyValid) { return result; }

        float3 wiWS;
        if (operation == 0u || !bottom.valid) {
            wiWS = top.sampleDirection(random);
        } else if (!top.valid) {
            wiWS = bottom.sampleDirection(random);
        } else if (pFirst >= 1.0 || random.z < pFirst) {
            float remappedZ = saturate(random.z / pFirst);
            wiWS = top.sampleDirection(float3(random.x, random.y, remappedZ));
        } else {
            float denom = 1.0 - pFirst;
            float remappedZ = saturate((random.z - pFirst) / denom);
            wiWS = bottom.sampleDirection(float3(random.x, random.y, remappedZ));
        }

        let value = eval(wiWS);
        result.wiWS = wiWS;
        result.f = value.f;
        result.pdf = value.pdf;
        result.flags = value.flags;
        result.eta = 1.0;
        return result;
    }
};

// 112 bytes: SlabRecord (80) + normal (16) + tangent (16).
public struct SingleSlabClosure : ISurfaceClosure
{
    public typealias Prepared = SlabPreparedClosure;
    public SlabRecord slab;
    public float4 normal;
    public float4 tangent;

    public Prepared prepare(float3 woWS, TransportMode mode)
    {
        Prepared result = (Prepared)0;
        result.top = prepareSingleSlab(slab, normal, tangent, woWS);
        result.primaryNormalWS = result.top.normalWS;
        result.operation = 0u;
        result.pFirst = 1.0;
        return result;
    }
};

// 224 bytes: 2x SlabRecord (160) + firstNormal (16) + secondNormal (16) + tangent (16) + control (16).
public struct DualSlabClosure : ISurfaceClosure
{
    public typealias Prepared = SlabPreparedClosure;
    public SlabRecord first;
    public SlabRecord second;
    public float4 firstNormal;
    public float4 secondNormal;
    public float4 tangent;
    public float4 control;

    public Prepared prepare(float3 woWS, TransportMode mode)
    {
        Prepared result = (Prepared)0;
        result.coatIOR = control.w;
        result.top = prepareSingleSlab(first, firstNormal, tangent, woWS, result.coatIOR);
        result.operation = uint(control.x);
        if (result.operation == 0u) {
            result.primaryNormalWS = result.top.normalWS;
            result.pFirst = 1.0;
            return result;
        }
        result.bottom = prepareSingleSlab(second, secondNormal, tangent, woWS);
        result.opticalDepth = max(first.opticalDepthFuzzRoughness.xyz, float3(0));
        result.weight = saturate(control.y);

        if (result.operation == 1u) {
            float3 blendNormal = (1.0 - result.weight) * result.top.normalWS + result.weight * result.bottom.normalWS;
            result.primaryNormalWS = dot(blendNormal, blendNormal) > 1e-12 ? normalize(blendNormal) : result.top.normalWS;
            if (!result.top.valid) { result.pFirst = 0.0; }
            else if (!result.bottom.valid) { result.pFirst = 1.0; }
            else { result.pFirst = 1.0 - result.weight; }
        } else if (result.operation == 2u) {
            result.primaryNormalWS = result.top.normalWS;
            if (!result.top.valid) {
                result.pFirst = 0.0;
            } else if (!result.bottom.valid) {
                result.pFirst = 1.0;
            } else if (result.coatIOR > 0.0) {
                float wTop = result.top.eTotalO.x;
                float3 t = result.top.tSubO;
                float wBase = slabLuminance(result.bottom.diffuse * t * t);
                // A fixed minimum specular probability wastes samples as eta approaches one.
                // These proposals share a hemisphere, including at the zero-weight endpoints.
                if (!result.top.hasSpec) { result.pFirst = 0.0; }
                else if (!result.bottom.hasDiff) { result.pFirst = 1.0; }
                else { result.pFirst = wTop / (wTop + wBase); }
            } else {
                float wTop = slabLuminance(result.top.eTotalO);
                float3 tTop = saturate(1.0 - result.top.eTotalO);
                float3 approxMed = exp(-result.opticalDepth * (2.0 / max(result.top.woLocal.z, 0.1)));
                float wBot = slabLuminance(tTop * approxMed * result.bottom.eTotalO);
                if (wTop <= 1e-6 && wBot <= 1e-6) { result.pFirst = 0.5; }
                else if (wTop <= 1e-6) { result.pFirst = 0.0; }
                else if (wBot <= 1e-6) { result.pFirst = 1.0; }
                else { result.pFirst = clamp(wTop / (wTop + wBot), 0.1, 0.9); }
            }
        } else {
            result.primaryNormalWS = result.top.normalWS;
            result.pFirst = 1.0;
        }
        return result;
    }
};

public struct SingleSlabMaterialProgram<TSource : ISlabMaterialSource> : ISurfaceMaterialProgram
{
    public typealias Closure = SingleSlabClosure;
    public TSource source;
    public SurfaceMaterialResult<Closure> evaluate(SurfaceMaterialContext context, MaterialInstanceRef instance)
    {
        let inputs = source.evaluateInputs(context, instance);
        SurfaceMaterialResult<Closure> result = (SurfaceMaterialResult<Closure>)0;
        let baseNormal = resolveSlabNormal(context);
        let tangent = resolveSlabTangent(context, baseNormal.xyz);
        result.closure.slab = inputs.first;
        result.closure.normal = float4(applySlabNormalTS(inputs.firstNormalTS, baseNormal.xyz, tangent), 0);
        result.closure.tangent = tangent;
        return result;
    }
};

public struct DualSlabMaterialProgram<TSource : ISlabMaterialSource> : ISurfaceMaterialProgram
{
    public typealias Closure = DualSlabClosure;
    public TSource source;
    public SurfaceMaterialResult<Closure> evaluate(SurfaceMaterialContext context, MaterialInstanceRef instance)
    {
        let inputs = source.evaluateInputs(context, instance);
        SurfaceMaterialResult<Closure> result = (SurfaceMaterialResult<Closure>)0;
        let baseNormal = resolveSlabNormal(context);
        let tangent = resolveSlabTangent(context, baseNormal.xyz);
        result.closure.first = inputs.first;
        result.closure.second = inputs.second;
        result.closure.firstNormal = float4(applySlabNormalTS(inputs.firstNormalTS, baseNormal.xyz, tangent), 0);
        result.closure.secondNormal = float4(applySlabNormalTS(inputs.secondNormalTS, baseNormal.xyz, tangent), 0);
        result.closure.tangent = tangent;
        result.closure.control = inputs.control;
        return result;
    }
};
} // namespace Metallic.Material
